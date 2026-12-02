// SPDX-License-Identifier: MIT
// Placeholders for SIMD backends that do not exist on the target architecture, so the library
// exports the same symbols everywhere. backend_available() reports them as missing; they are only
// reached by code that calls e.g. sif::neon:: directly on an x86 build.
#include <stdexcept>
#include <string>

#include "sif/filters.hpp"

#define SIF_STUB_ISA(ns, isa)                                                                         \
    namespace sif::ns {                                                                               \
    [[noreturn]] static void unavailable() {                                                          \
        throw std::runtime_error("sif: the " isa " backend is not available on this architecture");   \
    }                                                                                                 \
    Image gaussian_blur(const Image&, float, bool) { unavailable(); }                                 \
    Image sobel(const Image&, bool) { unavailable(); }                                                \
    Image resize_bilinear(const Image&, int, int, bool) { unavailable(); }                            \
    void gaussian_blur(const Image&, Image&, float, bool) { unavailable(); }                          \
    void sobel(const Image&, Image&, bool) { unavailable(); }                                         \
    void resize_bilinear(const Image&, Image&, int, int, bool) { unavailable(); }                     \
    }

#ifndef SIF_BUILD_AVX2
SIF_STUB_ISA(avx2, "AVX2")
#endif
#ifndef SIF_BUILD_NEON
SIF_STUB_ISA(neon, "NEON")
#endif
#ifndef SIF_BUILD_RVV
SIF_STUB_ISA(rvv, "RVV")
#endif
