#pragma once
// One flat-field corrected sample, shared by the CPU and CUDA kernels.
#include <cmath>

#include "hd_math.hpp"

namespace vc_tomography::flatfield_core {

// Calibration stores gain = flat - dark directly. Avoid reconstructing
// the flat, which can round away part of the calibrated gain.
HR_HD float transmission(float raw, float dark, float gain, float threshold) {
    const float v = hd::div(hd::sub(raw, dark), gain);
    return v >= threshold ? v : threshold;  // false for NaN
}

// (raw - dark) / (flat - dark), held at or above `threshold`; NaN (0/0, a pixel without signal) becomes `threshold`.
// With take_log, the line integral -log of that.
HR_HD float value(float raw, float dark, float flat, float threshold, bool take_log) {
    const float v = transmission(raw, dark, hd::sub(flat, dark), threshold);
#if defined(__CUDA_ARCH__)
    return take_log ? -logf(v) : v;
#else
    return take_log ? -std::log(v) : v;
#endif
}

}  // namespace vc_tomography::flatfield_core
