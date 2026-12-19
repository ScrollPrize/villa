#pragma once
#include <cstddef>
#include "hd_math.hpp"

namespace vc_tomography::response {

struct Gather {
    const float* input;
    float* window;
    int full_width, start, width;
    HR_HD void operator()(std::size_t i) const {
        window[i] = input[(i / width) * full_width + start + i % width];
    }
};

struct Blend {
    const float *window, *weight;
    float* output;
    int full_width, start, width;
    HR_HD void add(float& dst, float value, int col) const {
        if (weight[col] != 0) dst = hd::add(dst, hd::mul(weight[col], value));
    }
    HR_HD void operator()(std::size_t i) const {
        const int col = int(i % width);
        const auto j = (i / width) * full_width + start + col;
        add(output[j], window[i], col);
    }
};
}  // namespace vc_tomography::response

namespace vc_tomography::cpu {
void filter_columns(response::Gather, std::size_t rows);
void filter_columns(response::Blend, std::size_t rows);
}
#ifdef VC_TOMOGRAPHY_WITH_CUDA
namespace vc_tomography::cuda {
void filter_columns(response::Gather, std::size_t rows);
void filter_columns(response::Blend, std::size_t rows);
}
#endif
