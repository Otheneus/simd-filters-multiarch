// SPDX-License-Identifier: MIT
// RISC-V Vector (RVV 1.0) implementations, written vector-length agnostic: every loop asks
// vsetvl how many lanes the hardware gives it, so the same binary runs on VLEN = 128 ... 65536
// and the last partial vector needs no scalar tail. LMUL = 2 (two registers per value) gives
// 8 floats per operation at VLEN = 128. Arithmetic mirrors the AVX2/NEON code: vfmacc is a
// single-rounding fused multiply-add, vfsqrt is correctly rounded.
// This translation unit is compiled with -march=rv64gcv; it is only *called* when AT_HWCAP
// reports 'V', so the library still runs on RISC-V CPUs without the vector extension.
#include <riscv_vector.h>

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "common.hpp"
#include "sif/filters.hpp"

namespace sif::rvv {

using detail::clampi;

void gaussian_blur(const Image& src, Image& dst, float sigma, bool threaded) {
    const int w = src.width, h = src.height;
    const std::vector<float> k = detail::cast_vec<float>(gaussian_kernel(sigma));
    const int r = static_cast<int>(k.size() / 2);
    const int taps = 2 * r + 1;
    Image& tmp = detail::workspace<float>(w, h);
    detail::ensure_size(dst, w, h);
    const float* in = src.data();
    float* t = tmp.data();
    float* out = dst.data();
    (void)threaded;

#pragma omp parallel if (threaded)
    {
        std::vector<float> pad(static_cast<std::size_t>(w) + 2 * r, 0.0f);
#pragma omp for schedule(dynamic, 8)
        for (int y = 0; y < h; ++y) {
            const float* row = in + static_cast<std::size_t>(y) * w;
            for (int i = 0; i < r; ++i) pad[i] = row[0];
            std::memcpy(pad.data() + r, row, sizeof(float) * w);
            for (int i = 0; i < r; ++i) pad[r + w + i] = row[w - 1];
            float* o = t + static_cast<std::size_t>(y) * w;
            const float* p = pad.data();
            for (int x = 0; x < w;) {
                const size_t vl = __riscv_vsetvl_e32m2(static_cast<size_t>(w - x));
                vfloat32m2_t acc = __riscv_vfmv_v_f_f32m2(0.0f, vl);
                for (int i = 0; i < taps; ++i)
                    acc = __riscv_vfmacc_vf_f32m2(acc, k[i], __riscv_vle32_v_f32m2(p + x + i, vl), vl);
                __riscv_vse32_v_f32m2(o + x, acc, vl);
                x += static_cast<int>(vl);
            }
        }
        std::vector<const float*> rows(taps);
#pragma omp for schedule(dynamic, 8)
        for (int y = 0; y < h; ++y) {
            for (int i = 0; i < taps; ++i) rows[i] = t + static_cast<std::size_t>(clampi(y + i - r, 0, h - 1)) * w;
            float* o = out + static_cast<std::size_t>(y) * w;
            for (int x = 0; x < w;) {
                const size_t vl = __riscv_vsetvl_e32m2(static_cast<size_t>(w - x));
                vfloat32m2_t acc = __riscv_vfmv_v_f_f32m2(0.0f, vl);
                for (int i = 0; i < taps; ++i)
                    acc = __riscv_vfmacc_vf_f32m2(acc, k[i], __riscv_vle32_v_f32m2(rows[i] + x, vl), vl);
                __riscv_vse32_v_f32m2(o + x, acc, vl);
                x += static_cast<int>(vl);
            }
        }
    }
}

namespace {
inline float sobel_px(const float* a, const float* b, const float* c, int x, int w) {
    const int xl = clampi(x - 1, 0, w - 1), xr = clampi(x + 1, 0, w - 1);
    const float gx = (a[xr] + (b[xr] + b[xr]) + c[xr]) - (a[xl] + (b[xl] + b[xl]) + c[xl]);
    const float gy = (c[xl] + (c[x] + c[x]) + c[xr]) - (a[xl] + (a[x] + a[x]) + a[xr]);
    return std::sqrt(std::fma(gx, gx, gy * gy));
}
}  // namespace

void sobel(const Image& src, Image& dst, bool threaded) {
    const int w = src.width, h = src.height;
    detail::ensure_size(dst, w, h);
    const float* in = src.data();
    float* out = dst.data();
    (void)threaded;

#pragma omp parallel for schedule(dynamic, 8) if (threaded)
    for (int y = 0; y < h; ++y) {
        const float* a = in + static_cast<std::size_t>(clampi(y - 1, 0, h - 1)) * w;
        const float* b = in + static_cast<std::size_t>(y) * w;
        const float* c = in + static_cast<std::size_t>(clampi(y + 1, 0, h - 1)) * w;
        float* o = out + static_cast<std::size_t>(y) * w;
        if (w < 3) {
            for (int x = 0; x < w; ++x) o[x] = sobel_px(a, b, c, x, w);
            continue;
        }
        o[0] = sobel_px(a, b, c, 0, w);
        // Interior columns 1 .. w-2 have both neighbours in range: one VLA loop covers them all.
        for (int x = 1; x < w - 1;) {
            const size_t vl = __riscv_vsetvl_e32m2(static_cast<size_t>(w - 1 - x));
            const vfloat32m2_t al = __riscv_vle32_v_f32m2(a + x - 1, vl), am = __riscv_vle32_v_f32m2(a + x, vl),
                               ar = __riscv_vle32_v_f32m2(a + x + 1, vl);
            const vfloat32m2_t bl = __riscv_vle32_v_f32m2(b + x - 1, vl), br = __riscv_vle32_v_f32m2(b + x + 1, vl);
            const vfloat32m2_t cl = __riscv_vle32_v_f32m2(c + x - 1, vl), cm = __riscv_vle32_v_f32m2(c + x, vl),
                               cr = __riscv_vle32_v_f32m2(c + x + 1, vl);
            const vfloat32m2_t gx = __riscv_vfsub_vv_f32m2(
                __riscv_vfadd_vv_f32m2(__riscv_vfadd_vv_f32m2(ar, __riscv_vfadd_vv_f32m2(br, br, vl), vl), cr, vl),
                __riscv_vfadd_vv_f32m2(__riscv_vfadd_vv_f32m2(al, __riscv_vfadd_vv_f32m2(bl, bl, vl), vl), cl, vl), vl);
            const vfloat32m2_t gy = __riscv_vfsub_vv_f32m2(
                __riscv_vfadd_vv_f32m2(__riscv_vfadd_vv_f32m2(cl, __riscv_vfadd_vv_f32m2(cm, cm, vl), vl), cr, vl),
                __riscv_vfadd_vv_f32m2(__riscv_vfadd_vv_f32m2(al, __riscv_vfadd_vv_f32m2(am, am, vl), vl), ar, vl), vl);
            const vfloat32m2_t sq = __riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(gy, gy, vl), gx, gx, vl);
            __riscv_vse32_v_f32m2(o + x, __riscv_vfsqrt_v_f32m2(sq, vl), vl);
            x += static_cast<int>(vl);
        }
        o[w - 1] = sobel_px(a, b, c, w - 1, w);
    }
}

void resize_bilinear(const Image& src, Image& dst, int ow, int oh, bool threaded) {
    if (ow <= 0 || oh <= 0) throw std::invalid_argument("resize: output size must be positive");
    const auto ax = detail::make_resize_axis<float>(src.width, ow);
    const auto ay = detail::make_resize_axis<float>(src.height, oh);
    detail::ensure_size(dst, ow, oh);
    const float* in = src.data();
    float* out = dst.data();
    const int iw = src.width;
    (void)threaded;

    // Byte offsets for the indexed (gather) loads of the horizontal step.
    std::vector<uint32_t> off0(ow), off1(ow);
    for (int x = 0; x < ow; ++x) {
        off0[x] = static_cast<uint32_t>(ax.i0[x]) * 4u;
        off1[x] = static_cast<uint32_t>(ax.i1[x]) * 4u;
    }

#pragma omp parallel if (threaded)
    {
        std::vector<float> vrow(static_cast<std::size_t>(iw));
        float* v = vrow.data();
#pragma omp for schedule(dynamic, 8)
        for (int y = 0; y < oh; ++y) {
            const float* r0 = in + static_cast<std::size_t>(ay.i0[y]) * iw;
            const float* r1 = in + static_cast<std::size_t>(ay.i1[y]) * iw;
            const float fy = ay.frac[y];
            for (int x = 0; x < iw;) {
                const size_t vl = __riscv_vsetvl_e32m2(static_cast<size_t>(iw - x));
                const vfloat32m2_t a = __riscv_vle32_v_f32m2(r0 + x, vl), b = __riscv_vle32_v_f32m2(r1 + x, vl);
                // vfmacc.vf: a + fy * (b - a), one rounding
                __riscv_vse32_v_f32m2(v + x, __riscv_vfmacc_vf_f32m2(a, fy, __riscv_vfsub_vv_f32m2(b, a, vl), vl), vl);
                x += static_cast<int>(vl);
            }
            float* o = out + static_cast<std::size_t>(y) * ow;
            for (int x = 0; x < ow;) {
                const size_t vl = __riscv_vsetvl_e32m2(static_cast<size_t>(ow - x));
                const vfloat32m2_t a = __riscv_vluxei32_v_f32m2(v, __riscv_vle32_v_u32m2(off0.data() + x, vl), vl);
                const vfloat32m2_t b = __riscv_vluxei32_v_f32m2(v, __riscv_vle32_v_u32m2(off1.data() + x, vl), vl);
                const vfloat32m2_t fx = __riscv_vle32_v_f32m2(ax.frac.data() + x, vl);
                __riscv_vse32_v_f32m2(o + x, __riscv_vfmacc_vv_f32m2(a, fx, __riscv_vfsub_vv_f32m2(b, a, vl), vl), vl);
                x += static_cast<int>(vl);
            }
        }
    }
}

Image gaussian_blur(const Image& src, float sigma, bool threaded) { Image d; gaussian_blur(src, d, sigma, threaded); return d; }
Image sobel(const Image& src, bool threaded) { Image d; sobel(src, d, threaded); return d; }
Image resize_bilinear(const Image& src, int ow, int oh, bool threaded) { Image d; resize_bilinear(src, d, ow, oh, threaded); return d; }

}  // namespace sif::rvv
