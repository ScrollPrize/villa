#pragma once
#include "common/staged.hpp"
#include "vc_tomography/sino.hpp"

namespace vc_tomography::detail {

// The rows the backprojector interpolates. For B-splines take the coefficients
// after oversampling. Scratch holds nr * nx * os values when either is needed.
inline const float* fbp_rows([[maybe_unused]] Device device, const float* row, float* scratch, int nr, int nx, int os, int degree) {
    if (os > 1) {
        VC_TOMOGRAPHY_ON(device, upsample_rows, row, scratch, nr, nx, os);
        row = scratch;
    }
    if (degree) {
        VC_TOMOGRAPHY_ON(device, bspline_prefilter, row, scratch, nr, nx * os, degree);
        row = scratch;
    }
    return row;
}

}  // namespace vc_tomography::detail
