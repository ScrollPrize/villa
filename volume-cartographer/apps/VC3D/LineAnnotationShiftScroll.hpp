#pragma once

#include "FiberLineGeometry.hpp"
#include "vc/lasagna/LineViewBuilder.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include <opencv2/core.hpp>

namespace vc3d::line_annotation {

constexpr double kDefaultBottomCrossSliceLineStep = 10.0;
constexpr double kMinBottomCrossSliceLineStep = 0.25;
constexpr double kBottomCrossSliceLineStepFactor = 1.5;
// Legacy snap threshold in line positions (vertex indices); the current cut
// uses the arclength threshold below, this one remains for callers without an
// arclength map (intersection inspection follow slices).
constexpr double kControlPointSnapLinePositionThreshold = 0.25;

// One wheel notch of every Shift+wheel gesture in the Line Annotation panes
// moves the viewer's Z-scroll sensitivity in base voxels, the same distance a
// notch moves a plane in the ordinary viewers: along the line and straight
// ahead in the current cut, and along the normal in the side cut. The setting
// is used as it is (0.5 is half a voxel); nothing is rounded.
//
// Along-line motion is measured in base-voxel arclength, not vertex indices:
// the dense line is 4 vx per vertex in trace spans and ~32 vx in
// cspline/Lasagna spans, so index steps moved 8x faster in one than the other.
// Space snaps onto a control within a quarter of a strip column.
constexpr double kControlPointSnapArclengthBaseVoxels =
    vc::lasagna::kLineViewAlongSamplingDistanceBaseVoxels * 0.25;

// True when `cumulativeArclengths` can map positions of a line with
// `linePointCount` points (one entry per vertex, at least two).
inline bool lineArclengthsUsable(const std::vector<double>& cumulativeArclengths,
                                 size_t linePointCount)
{
    return cumulativeArclengths.size() == linePointCount && linePointCount >= 2 &&
           std::isfinite(cumulativeArclengths.back()) && cumulativeArclengths.back() > 0.0;
}

// The map on its own: at least two finite, increasing-to-positive entries.
inline bool lineArclengthsUsable(const std::vector<double>& cumulativeArclengths)
{
    return lineArclengthsUsable(cumulativeArclengths, cumulativeArclengths.size());
}

// Base voxels per wheel notch for a Z-scroll sensitivity; one voxel when the
// sensitivity is not a positive number.
inline double shiftScrollStepVoxels(double zScrollSensitivity)
{
    return std::isfinite(zScrollSensitivity) && zScrollSensitivity > 0.0 ? zScrollSensitivity : 1.0;
}

// Index-based step, for a line without a usable arclength map: `stepSize`
// line positions per notch.
inline double shiftedLinePosition(double currentPosition,
                                  int scrollSteps,
                                  double stepSize,
                                  int linePointCount)
{
    if (linePointCount <= 0) {
        return currentPosition;
    }
    const double maxLinePosition = static_cast<double>(linePointCount - 1);
    const double delta = static_cast<double>(scrollSteps) * shiftScrollStepVoxels(stepSize);
    return std::clamp(currentPosition + delta, 0.0, maxLinePosition);
}

// Arclength-based sibling of shiftedLinePosition: each notch moves
// `voxelsPerNotch` base voxels along the optimized polyline.
// Without a usable arclength map it falls back to the index-based step.
inline double shiftedLinePositionByArclength(double currentPosition,
                                             int scrollSteps,
                                             double voxelsPerNotch,
                                             const std::vector<double>& cumulativeArclengths)
{
    const int linePointCount = static_cast<int>(cumulativeArclengths.size());
    if (!lineArclengthsUsable(cumulativeArclengths)) {
        return shiftedLinePosition(currentPosition, scrollSteps, voxelsPerNotch, linePointCount);
    }
    const double maxLinePosition = static_cast<double>(linePointCount - 1);
    const double deltaBaseVoxels = static_cast<double>(scrollSteps) *
                                   shiftScrollStepVoxels(voxelsPerNotch);
    const double currentArclength = vc3d::fiber_line::arclengthAtLinePosition(
        cumulativeArclengths, std::clamp(currentPosition, 0.0, maxLinePosition));
    const double targetArclength = std::clamp(
        currentArclength + deltaBaseVoxels, 0.0, cumulativeArclengths.back());
    return std::clamp(vc3d::fiber_line::linePositionAtArclength(cumulativeArclengths, targetArclength),
                      0.0,
                      maxLinePosition);
}

// Translates a cut plane origin `distanceVx` voxels along `planeNormal`
// (any length, sign preserved). Returns the origin unchanged on degenerate
// input.
inline cv::Vec3f planeOriginShiftedAlongNormal(const cv::Vec3f& currentOrigin,
                                               const cv::Vec3f& planeNormal,
                                               double distanceVx)
{
    const float n = cv::norm(planeNormal);
    if (!std::isfinite(currentOrigin[0]) ||
        !std::isfinite(currentOrigin[1]) ||
        !std::isfinite(currentOrigin[2]) ||
        !std::isfinite(planeNormal[0]) ||
        !std::isfinite(planeNormal[1]) ||
        !std::isfinite(planeNormal[2]) ||
        !std::isfinite(distanceVx) ||
        n <= 1.0e-6f) {
        return currentOrigin;
    }
    return currentOrigin + planeNormal * (static_cast<float>(distanceVx) / n);
}

// Side-cut Shift+wheel: one notch moves the plane `voxelsPerNotch` base voxels
// along its normal.
inline cv::Vec3f shiftedPlaneOriginAlongNormal(const cv::Vec3f& currentOrigin,
                                               const cv::Vec3f& planeNormal,
                                               int scrollSteps,
                                               double voxelsPerNotch)
{
    return planeOriginShiftedAlongNormal(
        currentOrigin,
        planeNormal,
        static_cast<double>(scrollSteps) * shiftScrollStepVoxels(voxelsPerNotch));
}

// Sign of the straight-ahead translation along the current cut's plane normal.
// The normal is the DISPLAY tangent (geometric tangent times the per-fiber
// display sign) and may be manually rotated, so it can point toward decreasing
// line position; `ahead` is the raw toward-increasing-position tangent at the
// marker. Once a gesture is under way (`gestureActive`) the sign chosen at its
// first notch is kept: the plane slides along a fixed normal while the marker
// walks a model line that may curve past a quarter turn, and a sign recomputed
// per wheel event would make the plane's travel depend on how the notches were
// batched (two +1 events vs one +2) and reverse mid-gesture.
inline double straightAheadDirection(const cv::Vec3f& planeNormal,
                                     const cv::Vec3f& ahead,
                                     bool gestureActive,
                                     double lockedDirection)
{
    if (gestureActive && (lockedDirection == 1.0 || lockedDirection == -1.0)) {
        return lockedDirection;
    }
    return planeNormal.dot(ahead) < 0.0f ? -1.0 : 1.0;
}

// Current-cut Ctrl+Shift+wheel ("straight ahead"): the plane travels the
// arclength the current-position marker actually advanced between
// `fromPosition` and `toPosition` (signed, so a notch clamped at a line end
// moves the plane only as far as the marker got), which keeps the two
// coincident on a straight stretch of a correct model. Without a usable
// arclength map the marker does not move (the dialog passes an empty map and
// shiftedLinePositionByArclength returns the position unchanged), and neither
// does the plane: 0.
inline double straightAheadDistanceForShiftScroll(double fromPosition,
                                                  double toPosition,
                                                  const std::vector<double>& cumulativeArclengths)
{
    if (!lineArclengthsUsable(cumulativeArclengths)) {
        return 0.0;
    }
    return vc3d::fiber_line::arclengthAtLinePosition(cumulativeArclengths, toPosition) -
           vc3d::fiber_line::arclengthAtLinePosition(cumulativeArclengths, fromPosition);
}

inline double bottomCrossSliceLinePosition(double centerPosition,
                                           int slot,
                                           int bottomCount,
                                           int linePointCount,
                                           double lineStep = kDefaultBottomCrossSliceLineStep)
{
    if (linePointCount <= 0 || bottomCount <= 0) {
        return 0.0;
    }
    const double maxLinePosition = static_cast<double>(linePointCount - 1);
    lineStep = std::max(kMinBottomCrossSliceLineStep, lineStep);
    const double centerOffset = static_cast<double>(slot - bottomCount / 2) * lineStep;
    return std::clamp(centerPosition + centerOffset, 0.0, maxLinePosition);
}

inline double adjustedBottomCrossSliceLineStep(double currentLineStep,
                                               int scrollSteps,
                                               int linePointCount)
{
    currentLineStep = std::max(kMinBottomCrossSliceLineStep, currentLineStep);
    if (scrollSteps == 0) {
        return currentLineStep;
    }
    const double maxLineStep = std::max(kMinBottomCrossSliceLineStep,
                                        static_cast<double>(std::max(1, linePointCount - 1)));
    const double scale = std::pow(kBottomCrossSliceLineStepFactor, static_cast<double>(scrollSteps));
    return std::clamp(currentLineStep * scale, kMinBottomCrossSliceLineStep, maxLineStep);
}

template <typename LinePositionRange>
inline double snappedControlPointLinePosition(double position,
                                              const LinePositionRange& controlLinePositions,
                                              double threshold = kControlPointSnapLinePositionThreshold)
{
    double bestPosition = position;
    double bestDistance = std::numeric_limits<double>::infinity();
    for (const double controlLinePosition : controlLinePositions) {
        if (!std::isfinite(controlLinePosition)) {
            continue;
        }
        const double distance = std::abs(controlLinePosition - position);
        if (distance < bestDistance) {
            bestDistance = distance;
            bestPosition = controlLinePosition;
        }
    }
    return bestDistance <= threshold ? bestPosition : position;
}

// Arclength-based sibling of snappedControlPointLinePosition: snaps when the
// nearest control is within `thresholdBaseVoxels` along the optimized
// polyline. Without a usable arclength map it falls back to the index-based
// quarter-position threshold.
template <typename LinePositionRange>
inline double snappedControlPointLinePositionByArclength(
    double position,
    const LinePositionRange& controlLinePositions,
    const std::vector<double>& cumulativeArclengths,
    double thresholdBaseVoxels = kControlPointSnapArclengthBaseVoxels)
{
    if (!lineArclengthsUsable(cumulativeArclengths) || !std::isfinite(position)) {
        return snappedControlPointLinePosition(position, controlLinePositions);
    }
    const double targetArclength =
        vc3d::fiber_line::arclengthAtLinePosition(cumulativeArclengths, position);
    double bestPosition = position;
    double bestDistance = std::numeric_limits<double>::infinity();
    for (const double controlLinePosition : controlLinePositions) {
        if (!std::isfinite(controlLinePosition)) {
            continue;
        }
        const double distance = std::abs(
            vc3d::fiber_line::arclengthAtLinePosition(cumulativeArclengths, controlLinePosition) -
            targetArclength);
        if (distance < bestDistance) {
            bestDistance = distance;
            bestPosition = controlLinePosition;
        }
    }
    return bestDistance <= thresholdBaseVoxels ? bestPosition : position;
}

} // namespace vc3d::line_annotation
