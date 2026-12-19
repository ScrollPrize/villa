#pragma once
#include "common/hd_math.hpp"

namespace vc_tomography::projection::kernel {
// The inverse variance of a difference of independent samples. The caller
// excludes pairs crossing a row boundary. Either endpoint can mask a pair.
HR_HD double measurement_weight(const float* weights, std::size_t i, int lag) {
    const double a = weights ? weights[i] : 1.;
    if (!lag) return a;
    const double b = weights ? weights[i+lag] : 1.;
    return a && b ? 1. / (1./a + 1./b) : 0.;
}
}  // namespace vc_tomography::projection::kernel
