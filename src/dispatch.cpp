// SPDX-License-Identifier: MIT
// Backend selection. Which SIMD backends exist is decided at compile time per architecture
// (SIF_BUILD_AVX2 / SIF_BUILD_NEON / SIF_BUILD_RVV); whether the running CPU can execute them is
// decided once at run time (cpuid on x86, AT_HWCAP on Linux/AArch64 and Linux/RISC-V).
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "sif/filters.hpp"

#if defined(__linux__) && (defined(__aarch64__) || defined(__riscv))
#include <sys/auxv.h>
#endif
#if defined(__linux__) && defined(__aarch64__)
#include <asm/hwcap.h>
#endif

namespace sif {

namespace {

struct CpuCaps {
    bool avx2_fma = false;
    bool neon = false;
    bool rvv = false;
    std::string text;
};

CpuCaps detect() {
    CpuCaps c;
#if defined(__x86_64__) || defined(__i386__)
    __builtin_cpu_init();
    c.avx2_fma = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    c.text = std::string("x86-64:") + (__builtin_cpu_supports("avx2") ? " avx2" : "") +
             (__builtin_cpu_supports("fma") ? " fma" : "") + (__builtin_cpu_supports("avx512f") ? " avx512f" : "");
#elif defined(__aarch64__)
#if defined(__linux__)
    c.neon = (getauxval(AT_HWCAP) & HWCAP_ASIMD) != 0;
#else
    c.neon = true;  // Advanced SIMD is mandatory in ARMv8-A
#endif
    c.text = std::string("aarch64:") + (c.neon ? " asimd" : "");
#elif defined(__riscv) && defined(__linux__)
    // The kernel reports single-letter extensions as bits of AT_HWCAP ('V' = bit 21). It only sets
    // the bit when the hart supports RVV 1.0 *and* the kernel enabled vector state for user space.
    const unsigned long hw = getauxval(AT_HWCAP);
    c.rvv = (hw & (1UL << ('V' - 'A'))) != 0;
    c.text = "riscv64: rv64";
    for (char e = 'A'; e <= 'Z'; ++e)
        if (hw & (1UL << (e - 'A'))) c.text += static_cast<char>(std::tolower(e));
#else
    c.text = "generic";
#endif
    return c;
}

const CpuCaps& caps() {
    static const CpuCaps c = detect();
    return c;
}

constexpr Backend kConcrete[] = {Backend::Scalar, Backend::AVX2, Backend::AVX2_OMP, Backend::CUDA,
                                 Backend::NEON,   Backend::NEON_OMP, Backend::RVV,  Backend::RVV_OMP};

constexpr bool have_openmp() {
#ifdef SIF_HAVE_OPENMP
    return true;
#else
    return false;
#endif
}

Backend parse_backend(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char ch) { return std::tolower(ch); });
    std::replace(s.begin(), s.end(), '+', '_');
    for (Backend b : kConcrete) {
        std::string n = backend_name(b);
        std::transform(n.begin(), n.end(), n.begin(), [](unsigned char ch) { return std::tolower(ch); });
        std::replace(n.begin(), n.end(), '+', '_');
        if (n == s || (b == Backend::Scalar && s == "scalar")) return b;
    }
    return Backend::Auto;
}

Backend detect_best() {
    if (const char* env = std::getenv("SIF_BACKEND")) {
        const Backend b = parse_backend(env);
        if (b != Backend::Auto && backend_available(b)) return b;
    }
    // Fastest first. CUDA is never picked automatically: for single images the PCIe transfer
    // dominates (see the upstream benchmark), so it must be requested explicitly.
    for (Backend b : {Backend::AVX2_OMP, Backend::NEON_OMP, Backend::RVV_OMP, Backend::AVX2, Backend::NEON, Backend::RVV})
        if (backend_available(b)) return b;
    return Backend::Scalar;
}

Backend resolve(Backend b) {
    if (b == Backend::Auto) return best_backend();
    if (!backend_available(b)) throw std::runtime_error(std::string("backend not available: ") + backend_name(b));
    return b;
}

}  // namespace

const char* backend_name(Backend b) {
    switch (b) {
        case Backend::Scalar: return "plain C++";
        case Backend::AVX2: return "AVX2";
        case Backend::AVX2_OMP: return "AVX2+OpenMP";
        case Backend::CUDA: return "CUDA";
        case Backend::NEON: return "NEON";
        case Backend::NEON_OMP: return "NEON+OpenMP";
        case Backend::RVV: return "RVV";
        case Backend::RVV_OMP: return "RVV+OpenMP";
        case Backend::Auto: return "auto";
    }
    return "?";
}

bool backend_available(Backend b) {
    switch (b) {
        case Backend::Scalar:
        case Backend::Auto: return true;
#ifdef SIF_BUILD_AVX2
        case Backend::AVX2: return caps().avx2_fma;
        case Backend::AVX2_OMP: return have_openmp() && caps().avx2_fma;
#endif
#ifdef SIF_BUILD_NEON
        case Backend::NEON: return caps().neon;
        case Backend::NEON_OMP: return have_openmp() && caps().neon;
#endif
#ifdef SIF_BUILD_RVV
        case Backend::RVV: return caps().rvv;
        case Backend::RVV_OMP: return have_openmp() && caps().rvv;
#endif
        case Backend::CUDA: return cuda::available();
        default: return false;
    }
}

std::vector<Backend> available_backends() {
    std::vector<Backend> v;
    for (Backend b : kConcrete)
        if (backend_available(b)) v.push_back(b);
    return v;
}

Backend best_backend() {
    static const Backend b = detect_best();
    return b;
}

std::string cpu_features() { return caps().text; }

void gaussian_blur(const Image& src, Image& dst, float sigma, Backend backend) {
    switch (resolve(backend)) {
        case Backend::AVX2: return avx2::gaussian_blur(src, dst, sigma, false);
        case Backend::AVX2_OMP: return avx2::gaussian_blur(src, dst, sigma, true);
        case Backend::NEON: return neon::gaussian_blur(src, dst, sigma, false);
        case Backend::NEON_OMP: return neon::gaussian_blur(src, dst, sigma, true);
        case Backend::RVV: return rvv::gaussian_blur(src, dst, sigma, false);
        case Backend::RVV_OMP: return rvv::gaussian_blur(src, dst, sigma, true);
        case Backend::CUDA: dst = cuda::gaussian_blur(src, sigma); return;
        default: return scalar::gaussian_blur(src, dst, sigma);
    }
}

void sobel(const Image& src, Image& dst, Backend backend) {
    switch (resolve(backend)) {
        case Backend::AVX2: return avx2::sobel(src, dst, false);
        case Backend::AVX2_OMP: return avx2::sobel(src, dst, true);
        case Backend::NEON: return neon::sobel(src, dst, false);
        case Backend::NEON_OMP: return neon::sobel(src, dst, true);
        case Backend::RVV: return rvv::sobel(src, dst, false);
        case Backend::RVV_OMP: return rvv::sobel(src, dst, true);
        case Backend::CUDA: dst = cuda::sobel(src); return;
        default: return scalar::sobel(src, dst);
    }
}

void resize_bilinear(const Image& src, Image& dst, int ow, int oh, Backend backend) {
    switch (resolve(backend)) {
        case Backend::AVX2: return avx2::resize_bilinear(src, dst, ow, oh, false);
        case Backend::AVX2_OMP: return avx2::resize_bilinear(src, dst, ow, oh, true);
        case Backend::NEON: return neon::resize_bilinear(src, dst, ow, oh, false);
        case Backend::NEON_OMP: return neon::resize_bilinear(src, dst, ow, oh, true);
        case Backend::RVV: return rvv::resize_bilinear(src, dst, ow, oh, false);
        case Backend::RVV_OMP: return rvv::resize_bilinear(src, dst, ow, oh, true);
        case Backend::CUDA: dst = cuda::resize_bilinear(src, ow, oh); return;
        default: return scalar::resize_bilinear(src, dst, ow, oh);
    }
}

Image gaussian_blur(const Image& src, float sigma, Backend b) { Image d; gaussian_blur(src, d, sigma, b); return d; }
Image sobel(const Image& src, Backend b) { Image d; sobel(src, d, b); return d; }
Image resize_bilinear(const Image& src, int ow, int oh, Backend b) { Image d; resize_bilinear(src, d, ow, oh, b); return d; }

}  // namespace sif
