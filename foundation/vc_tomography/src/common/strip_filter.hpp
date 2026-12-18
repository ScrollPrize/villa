#pragma once
#include <cstddef>
#include <cstdint>
#include "flatfield_core.hpp"
#include "sino_core.hpp"

namespace vc_tomography::flatfield_core {

struct NormalizeStrip {
    const std::uint16_t* raw;
    const std::int32_t* row0;
    const float *dark, *gain, *scale;
    float* out;
    int width, count;
    HR_HD void operator()(std::size_t i) const {
        const std::size_t frame = i / count;
        const std::size_t pixel = std::size_t(row0[frame]) * width + i % count;
        const float v = transmission(raw[i], dark[pixel], gain[pixel], 1.e-6f);
        out[i] = scale ? hd::mul(v, scale[frame]) : v;
    }
};

struct LogStrip {
    const float *src, *offset;
    float* out;
    int width, count, margin;
    float level;
    HR_HD void operator()(std::size_t i) const {
        const std::size_t frame = i / count;
        const auto pixel = i + (2 * frame + 1) * margin;
        // Preserve invalid intensities as non-finite output.
        float v = hd::sub(sino_core::minus_log(src[pixel], 0.f, INFINITY), level);
        if (offset) v = hd::sub(v, offset[frame * width + i % width]);
        out[i] = v;
    }
};
}  // namespace vc_tomography::flatfield_core

namespace vc_tomography::cpu {
void filter_strip(flatfield_core::NormalizeStrip, std::size_t);
void filter_strip(flatfield_core::LogStrip, std::size_t);
}
#ifdef VC_TOMOGRAPHY_WITH_CUDA
namespace vc_tomography::cuda {
void filter_strip(flatfield_core::NormalizeStrip, std::size_t);
void filter_strip(flatfield_core::LogStrip, std::size_t);
}
#endif
