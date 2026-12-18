#pragma once
#include "common/hd_math.hpp"
#include <cstddef>

namespace vc_tomography::projection::kernel::background {
// The columns of each output stencil are contiguous on the input
// lattice. Tap-major coefficients coalesce neighbouring output samples.
struct Stencil {
    const float* weights;
    const int* first;
    int taps, length;
    HR_HD float sum(const float* row, int j, int stride) const {
        const auto* w = weights + j;
        row += std::size_t(first[j]) * stride;
        float value = 0;
        for (int k = 0; k < taps; ++k)
            value = hd::fma(w[std::size_t(k) * length], row[std::size_t(k) * stride], value);
        return value;
    }
};

// Combine heights before either transverse expansion. Either end can
// fall outside the registered stack, where its contribution is zero.
struct FilterZ {
    const float *a, *b;
    float wa, wb;
    float* out;
    HR_HD void operator()(std::size_t i) const {
        const float v = a ? hd::mul(a[i], wa) : 0.f;
        out[i] = b ? hd::fma(b[i], wb, v) : v;
    }
};
struct FilterX {
    Stencil x;
    const float* src;
    float* out;
    int width;
    HR_HD void operator()(std::size_t i) const {
        out[i] = x.sum(src + (i / x.length) * width, int(i % x.length), 1);
    }
};
struct FilterY {
    Stencil prior, update;
    const float *p, *u;
    float* out;
    int width;
    bool add;
    const float* subtract = nullptr;
    HR_HD void operator()(std::size_t i) const {
        const int y = int(i / width), x = int(i % width);
        const float a = prior.sum(p + x, y, width);
        const float b = u ? update.sum(u + x, y, width) : 0.f;
        float result = hd::add(a, b);
        if (subtract) result = hd::sub(result, subtract[i]);
        out[i] = add ? hd::add(out[i], result) : result;
    }
};
}  // namespace vc_tomography::projection::kernel::background
