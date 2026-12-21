#pragma once

#include <algorithm>
#include <cmath>
#include <span>

namespace vc_tomography::calibration {

// Distances between stored indices can span several nominal exposure periods.
inline double exposure_periods(double angle_difference, int per_turn) {
    return std::max(1.0, std::round(std::fabs(angle_difference) * per_turn / 360.0));
}

// Convert a physical time offset to a fractional stored index. Continue the
// first or last measured velocity when the shutter crosses a stretch boundary.
inline double offset_frame(std::span<const double> angles, int per_turn, double frame, double periods) {
    if (periods == 0 || angles.size() < 2 || per_turn <= 0) return frame + periods;
    const auto last = static_cast<long>(angles.size()) - 2;
    long i = std::clamp(static_cast<long>(std::floor(frame)), 0L, last);
    double width = exposure_periods(angles[i + 1] - angles[i], per_turn);
    double t = (frame - i) * width + periods;
    while (t < 0 && i > 0) {
        --i;
        width = exposure_periods(angles[i + 1] - angles[i], per_turn);
        t += width;
    }
    while (t > width && i < last) {
        t -= width;
        ++i;
        width = exposure_periods(angles[i + 1] - angles[i], per_turn);
    }
    return i + t / width;
}

}  // namespace vc_tomography::calibration
