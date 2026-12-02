// SPDX-License-Identifier: MIT
// Prints a bit-exact fingerprint (FNV-1a 64 over the raw float bits) of every filter's output for
// every CPU backend available here, on a fixed input. CI runs it on amd64, arm64 and riscv64 and
// compares the lines: equal hashes mean bit-identical results across architectures.
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "sif/filters.hpp"

using namespace sif;

static std::uint64_t fnv1a(const Image& img) {
    std::uint64_t h = 1469598103934665603ULL;
    for (float f : img.px) {
        std::uint32_t u;
        std::memcpy(&u, &f, 4);
        for (int i = 0; i < 4; ++i) { h ^= (u >> (8 * i)) & 0xffu; h *= 1099511628211ULL; }
    }
    return h;
}

int main() {
    const Image img = make_test_image(509, 251);  // odd sizes: vector tails and borders
    std::printf("# cpu: %s, auto: %s\n", cpu_features().c_str(), backend_name(best_backend()));
    for (Backend b : available_backends()) {
        if (b == Backend::CUDA) continue;
        std::printf("%-12s gaussian=%016llx sobel=%016llx resize=%016llx\n", backend_name(b),
                    (unsigned long long)fnv1a(gaussian_blur(img, 2.0f, b)), (unsigned long long)fnv1a(sobel(img, b)),
                    (unsigned long long)fnv1a(resize_bilinear(img, 777, 333, b)));
    }
    return 0;
}
