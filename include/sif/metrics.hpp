// SPDX-License-Identifier: MIT
#pragma once

#include "sif/image.hpp"

namespace sif {

struct ErrorStats {
    double max_abs = 0.0;  ///< max |test - ref|
    double mean_abs = 0.0; ///< mean |test - ref|
    double mse = 0.0;      ///< mean squared error
    double psnr_db = 0.0;  ///< 10*log10(peak^2 / mse); +inf when the images are identical
    double peak = 0.0;     ///< dynamic range of the reference image (max - min) used for PSNR
    /// max |test - ref| / ulp(max(|ref|, 1)): error in float ULPs at the image's scale. Values are
    /// nominally in [0, 1], so near-zero pixels are measured against ulp(1.0) = 2^-23 rather than
    /// their own (tiny) ULP. The project's accuracy rule is max_ulp <= 2.
    double max_ulp = 0.0;
};

/// Compare `test` against `ref` (accumulated in double). Images must have identical dimensions.
template <typename A, typename B>
ErrorStats compare(const ImageT<A>& test, const ImageT<B>& ref);

}  // namespace sif
