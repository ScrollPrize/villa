#pragma once

#include "vc/lasagna/LineModel.hpp"

#include <memory>
#include <functional>
#include <string>
#include <cstdint>
#include <vector>

class PlaneSurface;
class QuadSurface;

namespace vc::lasagna {

// Along-strip resampling target and declared along-line grid density. Also the
// control-point collapse radius in VC3D (LineAnnotationController), which keeps
// every control span at least this long so no span is ever shorter than one
// strip column (the #1484 strip model: a span shorter than the target is drawn
// as one full column and would be stretched).
inline constexpr double kLineViewAlongSamplingDistanceBaseVoxels = 8.0;
// Cross-row spacing of the fixed seven-row ribbons (192 base voxels first to
// last row). Independent of the along-strip target; along <= cross.
inline constexpr double kLineViewCrossRowSpacingBaseVoxels = 32.0;
inline constexpr int kLineViewCrossSampleCount = 7;

struct LineViewConfig {
    // Derived ribbons retain every annotation control point and subdivide the
    // chord-arclength domain between adjacent controls as closely as possible to
    // this spacing. Ordinary QuadSurface interpolation uses this support grid;
    // there is no render-time curve evaluation. The declared scale uses this target, so
    // a shorter control-point span occupies one full display interval.
    double targetSpacingBaseVoxels = kLineViewAlongSamplingDistanceBaseVoxels;
    // Fractional indices into LineModel::points. Line endpoints are always
    // retained as additional supports. Empty retains every line point for
    // callers that do not have separate annotation-control metadata.
    std::vector<double> controlPointLinePositions;
    // Optional per-line-point oriented sheet normals, indexed like
    // LineModel::points (entries may be NaN/zero where unavailable).
    // When non-empty and size-matched, one global sign flip is applied so the
    // frame mesh normals AND the display up vectors agree with these on a
    // cosine-weighted majority. Empty/mismatched/all-invalid -> legacy signs.
    std::vector<cv::Vec3f> orientedPointNormals;
    // Display-only replacements for sampled normals, fed through the ordinary
    // resampling, alignment and smoothing pipeline. Never use for optimization.
    // Size-matched input controls both ribbons and the cut-plane up vectors.
    std::vector<cv::Vec3f> displayPointNormals;
    // Build one PlaneSurface per line point into lineZSlices. VC3D's line
    // annotation only consumes lineUpVectors, so it opts out - a 2000-point
    // fiber otherwise allocates 2000 shared_ptr planes per view rebuild for
    // nothing. Defaults on for the existing consumers/tests.
    bool buildLineZSlices = true;
    // Line positions (LineModel point-index coordinate) whose display normal
    // was set by hand. The strip shows exactly that normal there: the roll
    // smoothing along the line holds those rows and smooths around them.
    // They must also be control point positions (controlPointLinePositions),
    // which is what gives them a strip column of their own.
    std::vector<double> pinnedNormalLinePositions;
};

// Maps the original LineModel point-index coordinate to the ribbon grid and
// back. Each configured annotation control point and each line endpoint is a
// grid support, with span-local subdivisions between supports. Fractional
// original positions interpolate within an optimized-line segment. Consecutive
// duplicate line points share one arclength; inversion at that arclength
// returns the first point in the duplicate run.
struct LineStripPositionMap {
    std::vector<double> originalArclengths;
    std::vector<double> stripGridArclengths;
    double totalArclength = 0.0;
    // Fixed target spacing used for the QuadSurface's scalar grid-density
    // metadata. Exact source mapping uses stripGridArclengths.
    double stripGridSpacingBaseVoxels = 0.0;
    size_t stripGridColumnCount = 0;
    // Revision of the line this map was built from, stamped by the owner that
    // tracks revisions (VC3D's line annotation session); 0 when unknown.
    // Consumers that place controls by arc length require the control's
    // revision to match, since arc lengths of one line mean nothing on
    // another.
    uint64_t lineRevision = 0;

    [[nodiscard]] bool valid() const;
    [[nodiscard]] double originalPositionToStripGridColumn(double originalPosition) const;
    [[nodiscard]] double stripGridColumnToOriginalPosition(double stripGridColumn) const;
};

struct LineViewSurfaces {
    std::shared_ptr<QuadSurface> lineSurface;
    std::shared_ptr<QuadSurface> lineSideSlice;
    std::vector<std::shared_ptr<PlaneSurface>> lineZSlices;
    std::vector<cv::Vec3f> lineUpVectors;
    LineStripPositionMap stripPositionMap;
};

struct LineViewFrameIssue {
    size_t index = 0;
    double rollDeltaRadians = 0.0;
    double normalContinuityDot = 1.0;
    double sideContinuityDot = 1.0;
    double sampledAxisContinuityDot = 1.0;
    double meshToSampledAxisDot = 1.0;
    double displayUpRollDeltaRadians = 0.0;
    double displayUpContinuityDot = 1.0;
    std::string reason;
};

struct LineViewFrameDiagnostics {
    size_t frameCount = 0;
    double maxAbsRollDeltaRadians = 0.0;
    double minNormalContinuityDot = 1.0;
    double minSideContinuityDot = 1.0;
    double minSampledAxisContinuityDot = 1.0;
    double minMeshToSampledAxisDot = 1.0;
    double maxAbsDisplayUpRollDeltaRadians = 0.0;
    double minDisplayUpContinuityDot = 1.0;
    std::vector<LineViewFrameIssue> issues;
};

// The same sampled line and central anchor used when opening a stored fiber
// in Line Annotation. Batches Lasagna reads; never changes the source points.
LineModel lineModelFromSampledPoints(const std::vector<cv::Vec3d>& points,
                                    const NormalSampler* sampler);

std::vector<cv::Vec3f> orientedLineNormals(
    const LineModel&, const std::function<cv::Vec3f(const cv::Vec3f&)>& centerReference = {});

LineViewSurfaces buildLineViewSurfaces(const LineModel& line,
                                       const LineViewConfig& config = {});

// Stretches of several lines shown as one: the views of each part's line
// points [firstPoint, lastPoint], end to end in the order given, with
// `gapBaseVoxels` of blank strip between two parts. Nothing is rebuilt: the
// strips are the parts' own columns, and the gap's columns hold no surface.
//   - Point `i` of part `k` is point `partOffsets[k] + i - firstPoint` of the
//     joined line; lineUpVectors and stripPositionMap are indexed like that.
//   - A position between the last point of one part and the first of the next
//     lies in the gap: it belongs to neither line.
// The parts need both ribbons, of the same rows and scale.
struct LineViewPart {
    const LineViewSurfaces* views = nullptr;
    size_t firstPoint = 0, lastPoint = 0;
};
struct JoinedLineViews {
    LineViewSurfaces views;
    std::vector<size_t> partOffsets;
};
JoinedLineViews joinLineViewParts(const std::vector<LineViewPart>& parts, double gapBaseVoxels);

// Display-only frame for an already traced curve without sampled sheet normals.
// Reuses the ribbon builder's parallel transport; positions are copied exactly.
// The resulting normals describe a viewing frame, not a measured sheet field,
// and must not be used as optimization evidence.
LineModel lineModelForInspection(const std::vector<cv::Vec3d>& points);

LineViewFrameDiagnostics diagnoseLineViewFrames(const LineModel& line,
                                                const LineViewConfig& config = {});

} // namespace vc::lasagna
