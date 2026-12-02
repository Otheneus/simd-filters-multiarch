// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <cctype>
#include <cmath>
#include <iostream>
#include <numeric>
#include <tuple>

#include "sif/filters.hpp"
#include "sif/metrics.hpp"

using namespace sif;

namespace {

// Odd sizes on purpose: they exercise vector tails, borders and tiny images.
const std::vector<std::pair<int, int>> kSizes = {{1, 1}, {2, 3}, {7, 5}, {9, 9}, {16, 8},
                                                 {17, 13}, {64, 31}, {101, 77}, {256, 129}};

std::vector<Backend> optimized_backends() {
    std::vector<Backend> v;
    for (Backend b : available_backends())
        if (b != Backend::Scalar) v.push_back(b);
    return v;
}

double max_abs_diff(const Image& a, const Image& b) { return compare(a, b).max_abs; }

}  // namespace

// --------------------------------------------------------------------------------- kernel / metrics

TEST(GaussianKernel, NormalisedAndSymmetric) {
    for (float sigma : {0.3f, 1.0f, 2.5f, 7.0f}) {
        auto k = gaussian_kernel(sigma);
        EXPECT_EQ(static_cast<int>(k.size()), 2 * gaussian_radius(sigma) + 1);
        EXPECT_NEAR(std::accumulate(k.begin(), k.end(), 0.0), 1.0, 1e-12);
        for (std::size_t i = 0; i < k.size() / 2; ++i) EXPECT_DOUBLE_EQ(k[i], k[k.size() - 1 - i]);
        for (std::size_t i = 0; i < k.size() / 2; ++i) EXPECT_LT(k[i], k[i + 1]);
    }
}

TEST(GaussianKernel, RejectsNonPositiveSigma) {
    EXPECT_THROW(gaussian_kernel(0.0f), std::invalid_argument);
    EXPECT_THROW(gaussian_kernel(-1.0f), std::invalid_argument);
}

TEST(Metrics, IdenticalImagesGiveInfinitePsnr) {
    Image a = make_noise_image(13, 7);
    auto s = compare(a, a);
    EXPECT_EQ(s.max_abs, 0.0);
    EXPECT_TRUE(std::isinf(s.psnr_db));
}

TEST(Metrics, KnownError) {
    Image ref(4, 1), test(4, 1);
    ref.px = {0.f, 1.f, 0.f, 1.f};  // peak = 1
    test.px = {0.1f, 1.f, 0.f, 1.f};
    auto s = compare(test, ref);
    EXPECT_NEAR(s.max_abs, 0.1, 1e-6);
    EXPECT_NEAR(s.mse, 0.01 / 4, 1e-8);
    EXPECT_NEAR(s.psnr_db, 10 * std::log10(1.0 / (0.01 / 4)), 1e-4);
}

// --------------------------------------------------------------------------------- analytic properties

class AllBackends : public ::testing::TestWithParam<Backend> {
protected:
    void SetUp() override {
        if (!backend_available(GetParam())) GTEST_SKIP() << backend_name(GetParam()) << " not available";
    }
};

TEST_P(AllBackends, GaussianOfConstantIsConstant) {
    Image img(37, 21, 0.625f);
    Image out = gaussian_blur(img, 1.7f, GetParam());
    for (float v : out.px) EXPECT_NEAR(v, 0.625f, 1e-6f);
}

TEST_P(AllBackends, GaussianPreservesMeanAwayFromBorders) {
    // An impulse far from the border should spread out but keep (almost) unit mass.
    Image img(64, 64, 0.0f);
    img.at(32, 32) = 1.0f;
    Image out = gaussian_blur(img, 2.0f, GetParam());
    double sum = std::accumulate(out.px.begin(), out.px.end(), 0.0);
    EXPECT_NEAR(sum, 1.0, 1e-5);
    EXPECT_GT(out.at(32, 32), out.at(33, 32));
    EXPECT_FLOAT_EQ(out.at(31, 32), out.at(33, 32));  // symmetry
}

TEST_P(AllBackends, SobelOfConstantIsZero) {
    Image img(29, 11, 0.3f);
    Image out = sobel(img, GetParam());
    for (float v : out.px) EXPECT_EQ(v, 0.0f);
}

TEST_P(AllBackends, SobelVerticalStepEdge) {
    // Left half 0, right half 1: |gx| = 4 on the two columns adjacent to the edge, 0 elsewhere.
    const int w = 40, h = 12;
    Image img(w, h, 0.0f);
    for (int y = 0; y < h; ++y)
        for (int x = w / 2; x < w; ++x) img.at(x, y) = 1.0f;
    Image out = sobel(img, GetParam());
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const float expected = (x == w / 2 - 1 || x == w / 2) ? 4.0f : 0.0f;
            EXPECT_FLOAT_EQ(out.at(x, y), expected) << "x=" << x << " y=" << y;
        }
}

TEST_P(AllBackends, SobelDiagonalRampMagnitude) {
    // f(x, y) = 0.01*(x + y): gx = gy = 8 * 0.01 in the interior, so |g| = 0.08 * sqrt(2).
    Image img(50, 30);
    for (int y = 0; y < img.height; ++y)
        for (int x = 0; x < img.width; ++x) img.at(x, y) = 0.01f * (x + y);
    Image out = sobel(img, GetParam());
    for (int y = 1; y < img.height - 1; ++y)
        for (int x = 1; x < img.width - 1; ++x) EXPECT_NEAR(out.at(x, y), 0.08f * std::sqrt(2.0f), 1e-5f);
}

TEST_P(AllBackends, ResizeSameSizeIsIdentity) {
    Image img = make_noise_image(45, 23, 7);
    Image out = resize_bilinear(img, 45, 23, GetParam());
    EXPECT_EQ(max_abs_diff(out, img), 0.0);
}

TEST_P(AllBackends, ResizeOfLinearRampIsExactInInterior) {
    // Bilinear interpolation reproduces affine functions exactly (up to rounding).
    Image img(32, 20);
    for (int y = 0; y < img.height; ++y)
        for (int x = 0; x < img.width; ++x) img.at(x, y) = 0.02f * x + 0.03f * y;
    Image out = resize_bilinear(img, 77, 51, GetParam());
    const double sx = 32.0 / 77, sy = 20.0 / 51;
    for (int y = 0; y < out.height; ++y)
        for (int x = 0; x < out.width; ++x) {
            const double fx = (x + 0.5) * sx - 0.5, fy = (y + 0.5) * sy - 0.5;
            if (fx < 0 || fy < 0 || fx > 31 || fy > 19) continue;  // clamped border region
            EXPECT_NEAR(out.at(x, y), 0.02 * fx + 0.03 * fy, 2e-6) << x << "," << y;
        }
}

TEST_P(AllBackends, ResizeDownscaleByTwoAveragesPairs) {
    // Exact 2x downscale with pixel-centre alignment samples exactly between source pixels.
    Image img = make_noise_image(16, 10, 3);
    Image out = resize_bilinear(img, 8, 5, GetParam());
    for (int y = 0; y < 5; ++y)
        for (int x = 0; x < 8; ++x) {
            const float e = 0.25f * (img.at(2 * x, 2 * y) + img.at(2 * x + 1, 2 * y) + img.at(2 * x, 2 * y + 1) +
                                     img.at(2 * x + 1, 2 * y + 1));
            EXPECT_NEAR(out.at(x, y), e, 1e-6f);
        }
}

TEST_P(AllBackends, ResizeRejectsBadSize) {
    Image img(4, 4, 0.f);
    EXPECT_ANY_THROW(resize_bilinear(img, 0, 4, GetParam()));
}

INSTANTIATE_TEST_SUITE_P(Backends, AllBackends,
                         ::testing::Values(Backend::Scalar, Backend::AVX2, Backend::AVX2_OMP, Backend::CUDA,
                                           Backend::NEON, Backend::NEON_OMP, Backend::RVV, Backend::RVV_OMP,
                                           Backend::Auto),
                         [](const auto& info) {
                             std::string n = backend_name(info.param);
                             for (char& c : n)
                                 if (!std::isalnum(static_cast<unsigned char>(c))) c = '_';
                             return n;
                         });

// --------------------------------------------------------------------------------- cross-backend agreement

TEST(CrossBackend, GaussianMatchesScalar) {
    for (auto [w, h] : kSizes)
        for (float sigma : {0.5f, 1.5f, 4.0f}) {
            Image img = make_test_image(w, h);
            Image ref = scalar::gaussian_blur(img, sigma);
            for (Backend b : optimized_backends())
                EXPECT_LT(max_abs_diff(gaussian_blur(img, sigma, b), ref), 1e-6)
                    << backend_name(b) << " " << w << "x" << h << " sigma=" << sigma;
        }
}

TEST(CrossBackend, SobelMatchesScalar) {
    for (auto [w, h] : kSizes) {
        Image img = make_test_image(w, h);
        Image ref = scalar::sobel(img);
        for (Backend b : optimized_backends())
            EXPECT_LT(max_abs_diff(sobel(img, b), ref), 2e-6) << backend_name(b) << " " << w << "x" << h;
    }
}

TEST(CrossBackend, ResizeMatchesScalar) {
    for (auto [w, h] : kSizes)
        for (auto [ow, oh] : std::vector<std::pair<int, int>>{{1, 1}, {w * 2, h * 2}, {(w + 1) / 2, (h + 2) / 3}, {37, 19}}) {
            Image img = make_test_image(w, h);
            Image ref = scalar::resize_bilinear(img, ow, oh);
            for (Backend b : optimized_backends())
                EXPECT_LT(max_abs_diff(resize_bilinear(img, ow, oh, b), ref), 1e-6)
                    << backend_name(b) << " " << w << "x" << h << " -> " << ow << "x" << oh;
        }
}

TEST(CrossBackend, TwoUlpRule) {
    // Every optimised backend stays within 2 float ULPs (at the image's scale) of plain C++,
    // on every architecture, for every size including vector tails and tiny images.
    for (auto [w, h] : kSizes) {
        const Image img = make_test_image(w, h);
        const Image g = scalar::gaussian_blur(img, 2.0f), s = scalar::sobel(img),
                    r = scalar::resize_bilinear(img, w * 3 / 2 + 1, h * 3 / 2 + 1);
        for (Backend b : optimized_backends()) {
            if (b == Backend::CUDA) continue;  // CUDA is checked separately (texture path is approximate)
            EXPECT_LE(compare(gaussian_blur(img, 2.0f, b), g).max_ulp, 2.0) << backend_name(b) << " " << w << "x" << h;
            EXPECT_LE(compare(sobel(img, b), s).max_ulp, 2.0) << backend_name(b) << " " << w << "x" << h;
            EXPECT_LE(compare(resize_bilinear(img, r.width, r.height, b), r).max_ulp, 2.0)
                << backend_name(b) << " " << w << "x" << h;
        }
    }
}

TEST(CrossBackend, SingleAndMultiThreadedAreBitIdentical) {
    const Image img = make_test_image(513, 257);
    int checked = 0;
    for (auto [st, mt] : {std::pair{Backend::AVX2, Backend::AVX2_OMP}, std::pair{Backend::NEON, Backend::NEON_OMP},
                          std::pair{Backend::RVV, Backend::RVV_OMP}}) {
        if (!backend_available(mt)) continue;
        ++checked;
        EXPECT_EQ(max_abs_diff(gaussian_blur(img, 2.f, st), gaussian_blur(img, 2.f, mt)), 0.0) << backend_name(st);
        EXPECT_EQ(max_abs_diff(sobel(img, st), sobel(img, mt)), 0.0) << backend_name(st);
        EXPECT_EQ(max_abs_diff(resize_bilinear(img, 700, 300, st), resize_bilinear(img, 700, 300, mt)), 0.0)
            << backend_name(st);
    }
    if (checked == 0) GTEST_SKIP() << "no threaded SIMD backend on this CPU";
}

TEST(Dispatch, AutoPicksAnAvailableCpuBackendAndUsesIt) {
    const Backend best = best_backend();
    EXPECT_NE(best, Backend::Auto);
    EXPECT_NE(best, Backend::CUDA);
    EXPECT_TRUE(backend_available(best));
    // If the CPU has any SIMD backend, Auto must not fall back to plain C++.
    if (optimized_backends().size() > (backend_available(Backend::CUDA) ? 1u : 0u)) EXPECT_NE(best, Backend::Scalar);
    const Image img = make_test_image(97, 61);
    EXPECT_EQ(max_abs_diff(gaussian_blur(img, 1.5f), gaussian_blur(img, 1.5f, best)), 0.0);
    std::cout << "[ info     ] cpu: " << cpu_features() << ", auto -> " << backend_name(best) << '\n';
}

TEST(Dispatch, UnavailableBackendThrows) {
    const Image img(8, 8, 0.5f);
    for (Backend b : {Backend::AVX2, Backend::NEON, Backend::RVV, Backend::CUDA})
        if (!backend_available(b)) EXPECT_THROW(sobel(img, b), std::runtime_error) << backend_name(b);
}

TEST(CrossBackend, FloatScalarCloseToDoubleReference) {
    Image img = make_test_image(200, 150);
    ImageD imgd = convert<double>(img);
    EXPECT_LT(compare(scalar::gaussian_blur(img, 2.f), scalar::gaussian_blur(imgd, 2.f)).max_abs, 1e-6);
    EXPECT_LT(compare(scalar::sobel(img), scalar::sobel(imgd)).max_abs, 2e-6);
    EXPECT_LT(compare(scalar::resize_bilinear(img, 333, 99), scalar::resize_bilinear(imgd, 333, 99)).max_abs, 1e-6);
}

TEST(Cuda, ExplicitFmaKernelsAreBitIdenticalToAvx2) {
    if (!backend_available(Backend::CUDA) || !backend_available(Backend::AVX2)) GTEST_SKIP();
    // Same weights, same summation order, same single-rounding FMAs => same bits.
    Image img = make_test_image(301, 203);
    EXPECT_EQ(max_abs_diff(cuda::gaussian_blur(img, 2.f), avx2::gaussian_blur(img, 2.f, false)), 0.0);
    EXPECT_EQ(max_abs_diff(cuda::sobel(img), avx2::sobel(img, false)), 0.0);
    EXPECT_EQ(max_abs_diff(cuda::resize_bilinear(img, 555, 111), avx2::resize_bilinear(img, 555, 111, false)), 0.0);
}

TEST(Cuda, TextureResizeIsApproximate) {
    if (!backend_available(Backend::CUDA)) GTEST_SKIP() << "CUDA not available";
    Image img = make_test_image(128, 96);
    Image ref = scalar::resize_bilinear(img, 300, 200);
    auto s = compare(cuda::resize_bilinear_texture(img, 300, 200), ref);
    // Hardware filtering uses 8-bit fractional weights: error is bounded but far above FP32 rounding.
    EXPECT_LT(s.max_abs, 1.0 / 128);
    EXPECT_GT(s.psnr_db, 50.0);
}
