// SPDX-License-Identifier: MIT
// AArch64 NEON implementations. They follow the AVX2 code operation for operation: one fused
// multiply-add per Gaussian tap in the same tap order, the same Sobel sums, an IEEE sqrt
// (FSQRT is correctly rounded) and the same vertical-then-horizontal lerp for resize. NEON
// vectors hold 4 floats, so the main loops process two vectors (8 pixels) per iteration to keep
// both FMA pipes busy. Tails use std::fma, which compiles to FMADD: one rounding, like the lanes.
#include <arm_neon.h>

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "common.hpp"
#include "sif/filters.hpp"

namespace sif::neon {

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
        std::vector<float> pad(static_cast<std::size_t>(w) + 2 * r + 8, 0.0f);
#pragma omp for schedule(dynamic, 8)
        for (int y = 0; y < h; ++y) {
            const float* row = in + static_cast<std::size_t>(y) * w;
            for (int i = 0; i < r; ++i) pad[i] = row[0];
            std::memcpy(pad.data() + r, row, sizeof(float) * w);
            for (int i = 0; i < r; ++i) pad[r + w + i] = row[w - 1];
            float* o = t + static_cast<std::size_t>(y) * w;
            const float* p = pad.data();
            int x = 0;
            for (; x + 8 <= w; x += 8) {
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                for (int i = 0; i < taps; ++i) {
                    const float32x4_t kv = vdupq_n_f32(k[i]);
                    a0 = vfmaq_f32(a0, kv, vld1q_f32(p + x + i));
                    a1 = vfmaq_f32(a1, kv, vld1q_f32(p + x + i + 4));
                }
                vst1q_f32(o + x, a0);
                vst1q_f32(o + x + 4, a1);
            }
            for (; x + 4 <= w; x += 4) {
                float32x4_t a0 = vdupq_n_f32(0.0f);
                for (int i = 0; i < taps; ++i) a0 = vfmaq_f32(a0, vdupq_n_f32(k[i]), vld1q_f32(p + x + i));
                vst1q_f32(o + x, a0);
            }
            for (; x < w; ++x) {
                float acc = 0.0f;
                for (int i = 0; i < taps; ++i) acc = std::fma(k[i], p[x + i], acc);
                o[x] = acc;
            }
        }
        std::vector<const float*> rows(taps);
#pragma omp for schedule(dynamic, 8)
        for (int y = 0; y < h; ++y) {
            for (int i = 0; i < taps; ++i) rows[i] = t + static_cast<std::size_t>(clampi(y + i - r, 0, h - 1)) * w;
            float* o = out + static_cast<std::size_t>(y) * w;
            int x = 0;
            for (; x + 8 <= w; x += 8) {
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                for (int i = 0; i < taps; ++i) {
                    const float32x4_t kv = vdupq_n_f32(k[i]);
                    a0 = vfmaq_f32(a0, kv, vld1q_f32(rows[i] + x));
                    a1 = vfmaq_f32(a1, kv, vld1q_f32(rows[i] + x + 4));
                }
                vst1q_f32(o + x, a0);
                vst1q_f32(o + x + 4, a1);
            }
            for (; x + 4 <= w; x += 4) {
                float32x4_t a0 = vdupq_n_f32(0.0f);
                for (int i = 0; i < taps; ++i) a0 = vfmaq_f32(a0, vdupq_n_f32(k[i]), vld1q_f32(rows[i] + x));
                vst1q_f32(o + x, a0);
            }
            for (; x < w; ++x) {
                float acc = 0.0f;
                for (int i = 0; i < taps; ++i) acc = std::fma(k[i], rows[i][x], acc);
                o[x] = acc;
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

inline float32x4_t sobel4(const float* a, const float* b, const float* c, int x) {
    const float32x4_t al = vld1q_f32(a + x - 1), am = vld1q_f32(a + x), ar = vld1q_f32(a + x + 1);
    const float32x4_t bl = vld1q_f32(b + x - 1), br = vld1q_f32(b + x + 1);
    const float32x4_t cl = vld1q_f32(c + x - 1), cm = vld1q_f32(c + x), cr = vld1q_f32(c + x + 1);
    const float32x4_t gx = vsubq_f32(vaddq_f32(vaddq_f32(ar, vaddq_f32(br, br)), cr),
                                     vaddq_f32(vaddq_f32(al, vaddq_f32(bl, bl)), cl));
    const float32x4_t gy = vsubq_f32(vaddq_f32(vaddq_f32(cl, vaddq_f32(cm, cm)), cr),
                                     vaddq_f32(vaddq_f32(al, vaddq_f32(am, am)), ar));
    return vsqrtq_f32(vfmaq_f32(vmulq_f32(gy, gy), gx, gx));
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
        if (w < 6) {
            for (int x = 0; x < w; ++x) o[x] = sobel_px(a, b, c, x, w);
            continue;
        }
        o[0] = sobel_px(a, b, c, 0, w);
        int x = 1;
        // Vector body needs columns x-1 .. x+4 in range, i.e. x + 4 <= w - 1.
        for (; x + 8 <= w - 1; x += 8) {
            vst1q_f32(o + x, sobel4(a, b, c, x));
            vst1q_f32(o + x + 4, sobel4(a, b, c, x + 4));
        }
        for (; x + 4 <= w - 1; x += 4) vst1q_f32(o + x, sobel4(a, b, c, x));
        for (; x < w; ++x) o[x] = sobel_px(a, b, c, x, w);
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

    // Same two-step scheme as AVX2: vertical lerp into a row buffer, then horizontal lerp.
    // NEON has no gather, so the horizontal step loads its 2x4 samples lane by lane.
#pragma omp parallel if (threaded)
    {
        std::vector<float> vrow(static_cast<std::size_t>(iw));
        float* v = vrow.data();
#pragma omp for schedule(dynamic, 8)
        for (int y = 0; y < oh; ++y) {
            const float* r0 = in + static_cast<std::size_t>(ay.i0[y]) * iw;
            const float* r1 = in + static_cast<std::size_t>(ay.i1[y]) * iw;
            const float fy = ay.frac[y];
            const float32x4_t vfy = vdupq_n_f32(fy);
            int x = 0;
            for (; x + 4 <= iw; x += 4) {
                const float32x4_t a = vld1q_f32(r0 + x), b = vld1q_f32(r1 + x);
                vst1q_f32(v + x, vfmaq_f32(a, vfy, vsubq_f32(b, a)));
            }
            for (; x < iw; ++x) v[x] = std::fma(fy, r1[x] - r0[x], r0[x]);

            float* o = out + static_cast<std::size_t>(y) * ow;
            const int* i0 = ax.i0.data();
            const int* i1 = ax.i1.data();
            x = 0;
            for (; x + 4 <= ow; x += 4) {
                float32x4_t a = vdupq_n_f32(0.0f), b = vdupq_n_f32(0.0f);
                a = vsetq_lane_f32(v[i0[x + 0]], a, 0); b = vsetq_lane_f32(v[i1[x + 0]], b, 0);
                a = vsetq_lane_f32(v[i0[x + 1]], a, 1); b = vsetq_lane_f32(v[i1[x + 1]], b, 1);
                a = vsetq_lane_f32(v[i0[x + 2]], a, 2); b = vsetq_lane_f32(v[i1[x + 2]], b, 2);
                a = vsetq_lane_f32(v[i0[x + 3]], a, 3); b = vsetq_lane_f32(v[i1[x + 3]], b, 3);
                vst1q_f32(o + x, vfmaq_f32(a, vld1q_f32(ax.frac.data() + x), vsubq_f32(b, a)));
            }
            for (; x < ow; ++x) {
                const float a = v[i0[x]], b = v[i1[x]];
                o[x] = std::fma(ax.frac[x], b - a, a);
            }
        }
    }
}

Image gaussian_blur(const Image& src, float sigma, bool threaded) { Image d; gaussian_blur(src, d, sigma, threaded); return d; }
Image sobel(const Image& src, bool threaded) { Image d; sobel(src, d, threaded); return d; }
Image resize_bilinear(const Image& src, int ow, int oh, bool threaded) { Image d; resize_bilinear(src, d, ow, oh, threaded); return d; }

}  // namespace sif::neon
