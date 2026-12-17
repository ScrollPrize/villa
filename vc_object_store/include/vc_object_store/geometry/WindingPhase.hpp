#pragma once
// The winding phase of a point around an axis, on the host and in CUDA code.
#include <cmath>

#ifdef __CUDACC__
#define VC_WINDING_PHASE_FN __host__ __device__ inline
#else
#define VC_WINDING_PHASE_FN inline
#endif

namespace vc::geometry {

// The fraction of a turn, [0, 1), from the ray at `angle` to the offset (dx, dy) from the axis, counter-clockwise
// (the atan2 direction).
VC_WINDING_PHASE_FN double turnPhase(double dx, double dy, double angle)
{
    constexpr double tau = 6.283185307179586476925286766559;
    double phase = fmod(atan2(dy, dx) - angle, tau);
    if (phase < 0) phase += tau;
    if (phase == 0) phase = 0;  // Python remainder has positive zero for positive tau.
    return phase / tau;
}
// The same in the winding's own direction: handedness +1 counts counter-clockwise, -1 clockwise.
VC_WINDING_PHASE_FN double windingTurnPhase(double dx, double dy, double angle, int handedness)
{
    const double phase = turnPhase(dx, dy, angle);
    return handedness > 0 ? phase : 1 - phase;
}

}  // namespace vc::geometry
