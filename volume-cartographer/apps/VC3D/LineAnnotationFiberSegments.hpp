#pragma once
#include "LineAnnotationPolylineIndices.hpp"

#include <cstddef>
#include <atomic>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json_fwd.hpp>
#include <opencv2/core/types.hpp>

#include "vc/fiber_tracer/FiberTrace.hpp"
#include "vc/lasagna/LineOptimizer.hpp"
#include "vc/core/util/Rect3D.hpp"

namespace vc3d::line_annotation
{

enum class FiberOptimizationMode {
    Lasagna,
    NativeFiberTrace3d,
};

inline constexpr FiberOptimizationMode kDefaultNewFiberOptimizationMode =
    FiberOptimizationMode::NativeFiberTrace3d;

[[nodiscard]] bool shouldRunNativeSeedTrace(
    FiberOptimizationMode mode,
    bool hasSelectedFiberInferenceDataset,
    size_t attachedFiberInferenceDatasetCount) noexcept;

enum class SegmentInterpolationGoal {
    Global,
    Cspline,
    Lasagna,
    Trace,
};

enum class SegmentInterpolationMode {
    Cspline,
    Lasagna,
    Trace,
};

[[nodiscard]] std::string segmentInterpolationGoalToString(SegmentInterpolationGoal goal);
[[nodiscard]] SegmentInterpolationGoal segmentInterpolationGoalFromString(const std::string& value);
[[nodiscard]] std::string segmentInterpolationModeToString(SegmentInterpolationMode mode);
[[nodiscard]] SegmentInterpolationMode segmentInterpolationModeFromString(const std::string& value);
[[nodiscard]] char segmentInterpolationModeMarker(SegmentInterpolationMode mode) noexcept;
// Shortest control-point span (straight endpoint distance, base voxels) each
// fiber-model regime is attempted on under the Global goal; shorter spans are
// cubic splines. Native trace: kMinimumTraceSteps tracer steps (48 vx with the
// default 4 vx step), enough room for the beam to correct while the
// span-bounded endpoint acceptance still has to be earned. Lasagna:
// kMinimumLasagnaSegments Ceres segments of the line discretization (~63 vx
// with the default ~31.6 vx segment); below that Lasagna is a spline with
// solver cost. The two regimes are independent; no ordering is required.
inline constexpr int kMinimumTraceSteps = 12;
inline constexpr int kMinimumLasagnaSegments = 2;

struct SegmentInterpolationCutoffs {
    double traceMinimumSpanBaseVoxels = 0.0;
    double lasagnaMinimumSpanBaseVoxels = 0.0;
};

// Derives both cutoffs from the request's tracer and Lasagna configs; throws
// std::invalid_argument when either is not finite and positive. Precondition:
// lasagnaConfig.segmentLength > 0 (LineOptimizationConfig defaults to 16 and
// the controller's request builder sets it from initialLineDiscretization) and
// traceConfig.stepVoxels > 0 (validated by the tracer as well).
[[nodiscard]] SegmentInterpolationCutoffs segmentInterpolationCutoffs(
    const vc::fiber_tracer::FiberTraceConfig& traceConfig,
    const vc::lasagna::LineOptimizationConfig& lasagnaConfig,
    double traceToBaseScale);

// Global goal: the global mode's regime when the span reaches that regime's
// cutoff, else Cspline. Explicit goals are returned as-is regardless of span.
[[nodiscard]] SegmentInterpolationMode resolveSegmentInterpolationMode(
    SegmentInterpolationGoal goal,
    FiberOptimizationMode globalMode,
    double endpointDistanceBaseVoxels,
    const SegmentInterpolationCutoffs& cutoffs);

[[nodiscard]] std::string fiberOptimizationModeToString(FiberOptimizationMode mode);
[[nodiscard]] FiberOptimizationMode fiberOptimizationModeFromString(const std::string& value);

struct FiberTraceSegmentMetadata {
    enum class Outcome {
        AcceptedNative,
        LasagnaFallback,
    };

    static constexpr int MetadataVersion = 3;
    static constexpr int TracerVersion = 2;

    SegmentInterpolationGoal interpGoal = SegmentInterpolationGoal::Global;
    SegmentInterpolationMode interpMode = SegmentInterpolationMode::Lasagna;
    std::optional<double> metric;
    std::string message;
    Outcome outcome = Outcome::AcceptedNative;
    std::string normalManifestLocation;
    std::string fiberManifestLocation;
    double traceToBaseScale = 1.0;
    vc::fiber_tracer::FiberTraceConfig config;
    std::optional<double> meetingErrorBaseVoxels;
    std::optional<double> meetingErrorRatio;
    std::string meetingSource;
    std::string failureCode;
    std::string failureDetail;
    std::string lasagnaFailureCode;
    std::string lasagnaFailureDetail;
    // Span tags (format version 4): sorted, unique strings that describe the
    // span itself rather than the trace that produced it, e.g. kGapSpanTag.
    // Serialized as "tags", omitted when empty. Survive a re-solve like
    // interpGoal does (the tracer rebuilds the descriptor and copies them
    // back); a span tag never encodes a value, only its presence.
    std::vector<std::string> tags;
};

[[nodiscard]] bool isAcceptedNativeTrace(const FiberTraceSegmentMetadata& metadata) noexcept;
[[nodiscard]] bool isAcceptedNativeTrace(
    const std::optional<FiberTraceSegmentMetadata>& metadata) noexcept;

[[nodiscard]] FiberTraceSegmentMetadata fiberTraceSegmentMetadataForResult(
    std::string normalManifestLocation,
    std::string fiberManifestLocation,
    double traceToBaseScale,
    const vc::fiber_tracer::FiberTraceConfig& config,
    const vc::fiber_tracer::FiberTraceSegmentResult& result);

[[nodiscard]] FiberTraceSegmentMetadata fiberTraceSegmentMetadataForException(
    std::string normalManifestLocation,
    std::string fiberManifestLocation,
    double traceToBaseScale,
    const vc::fiber_tracer::FiberTraceConfig& config,
    std::string detail);

struct LineControlPoint : vc::lasagna::LineControlPoint {
    int64_t storeId = -1;
    std::optional<cv::Vec3d> direction;
    std::optional<cv::Vec3d> displayNormal;
    std::string displayNormalSource = "unknown";
    std::optional<FiberTraceSegmentMetadata> segmentToNext;
    // Per-control-point tags (see kKollesisTerminationTag). Sorted, unique,
    // non-empty; they belong to the point itself and travel with it through
    // every edit, unlike segmentToNext which belongs to the span.
    std::vector<std::string> tags;
    // Session-lifetime identity of this control, assigned by the controller
    // the first time the control is published (0 until then) and carried
    // through every edit with the struct, so views can tell "the same
    // control" across publishes without comparing points or indices.
    // Mutable: assigned lazily from the const publish path. Not persisted.
    mutable uint64_t identity = 0;

    LineControlPoint() = default;
    LineControlPoint(double linePositionValue, cv::Vec3d volumePointValue, bool isSeedValue, int optimizedIndexValue)
    {
        linePosition = linePositionValue;
        volumePoint = volumePointValue;
        isSeed = isSeedValue;
        optimizedIndex = optimizedIndexValue;
    }
    explicit LineControlPoint(const vc::lasagna::LineControlPoint& value) : vc::lasagna::LineControlPoint(value) {}
};

inline bool isNormalPoint(const LineControlPoint& control)
{
    for (const auto& tag : control.tags)
        if (tag == "normal_point") return true;
    return false;
}

inline void clearControlPointCorrections(LineControlPoint& control)
{
    control.direction.reset();
    control.displayNormal.reset();
    control.displayNormalSource = "unknown";
}

struct ControlPointCollapseResult {
    std::vector<LineControlPoint> controlPoints;
    std::vector<size_t> oldToNewIndices;
    std::vector<size_t> collapsedOldIndices;
    std::vector<size_t> dirtySegmentIndices;
    size_t replacementIndex = std::numeric_limits<size_t>::max();

    [[nodiscard]] bool replacedExisting() const noexcept
    {
        return !collapsedOldIndices.empty();
    }
};

[[nodiscard]] ControlPointCollapseResult collapseControlPointsAtClick(
    const std::vector<LineControlPoint>& controls,
    std::vector<size_t> collapsedIndices,
    double clickedLinePosition,
    const cv::Vec3d& clickedPoint);

// Removes one control. Deleting the final control deletes the span that ended
// at it, whose descriptor lives on the new final control: clearing it
// restores the v3 final-CP contract.
void eraseControlPoint(std::vector<LineControlPoint>& controls, size_t index);

struct PreparedControlPointEdit {
    std::vector<cv::Vec3d> linePoints;
    std::vector<LineControlPoint> controlPointsBeforeLineUpdate;
    std::vector<LineControlPoint> controlPoints;
    std::vector<size_t> oldToNewIndices;
    std::vector<size_t> collapsedOldIndices;
    std::vector<size_t> dirtySegmentIndices;
    size_t replacementIndex = std::numeric_limits<size_t>::max();
    bool lineReconstructed = false;
    // See LineControlPointUpdateResult::replacedStart/replacedCount: the
    // half-open linePoints range this edit rebuilt (-1/0 when unknown -
    // treat the whole line as new). Only the geometric prepare fills it.
    int replacedStart = -1;
    int replacedCount = 0;
};

[[nodiscard]] PreparedControlPointEdit prepareAutomaticControlPointEdit(
    const std::vector<cv::Vec3d>& linePoints,
    const std::vector<LineControlPoint>& controls,
    std::vector<size_t> collapsedIndices,
    double clickedLinePosition,
    const cv::Vec3d& clickedPoint,
    const vc::lasagna::NormalSampler& sampler,
    const vc::lasagna::LineOptimizationConfig& config);

// The interactive counterpart of prepareAutomaticControlPointEdit: identical
// collapse/metadata bookkeeping, but the clicked spans are rebuilt by the
// purely geometric line update (delta-blended resample through the control
// points, no solver, no volume access), so it runs in microseconds on the
// GUI thread. The result is provisional display geometry; the asynchronous
// fiber-mode re-optimization that follows replaces it with solved spans.
[[nodiscard]] PreparedControlPointEdit prepareGeometricControlPointEdit(
    const std::vector<cv::Vec3d>& linePoints,
    const std::vector<LineControlPoint>& controls,
    std::vector<size_t> collapsedIndices,
    double clickedLinePosition,
    const cv::Vec3d& clickedPoint,
    double segmentLength);

[[nodiscard]] cv::Vec3d lineTangentAtPosition(
    const std::vector<cv::Vec3d>& linePoints,
    double linePosition);

struct StoredControlPoint : cv::Vec3d {
    int64_t storeId = -1;
    std::optional<cv::Vec3d> direction;
    std::optional<cv::Vec3d> displayNormal;
    std::string displayNormalSource = "unknown";
    std::optional<FiberTraceSegmentMetadata> segmentToNext;
    // Serialized as the control point's optional "tags" array; omitted when
    // empty so untagged fibers are written exactly as before.
    std::vector<std::string> tags;
    // The identity of the session control this one was snapshot from
    // (LineControlPoint::identity; 0 when it was not taken from a session):
    // which live control a saved one is, once the save returns. Not persisted.
    uint64_t sessionIdentity = 0;

    StoredControlPoint() = default;
    explicit StoredControlPoint(const cv::Vec3d& position) : cv::Vec3d(position) {}
};

// Ordinary free-form fiber tag carrying the human review verdict.
// A toolbar interpolation-mode switch strips it on the save after a
// successful re-optimization; nothing else touches it programmatically.
inline constexpr const char* kReviewedTag = "reviewed";

// Per-control-point tag: the point marks where the fiber terminates at a
// kollesis (sheet join). Set from the control point context menu; rendered
// pale yellow in the line annotation views and the Fiber Map.
inline constexpr const char* kKollesisTerminationTag = "kollesis_termination";
// A normal point of the approval window: a control point of the session only,
// never of the fiber. It carries a normal and changes no geometry
// (docs/fiber_approval_workflow.md).
inline constexpr const char* kNormalPointTag = "normal_point";

// Per-control-point tag: the point sits at the edge of a break in the papyrus.
// Any control point may carry it. A span whose two endpoints (neighbours in
// line order) both carry it is a gap span; VC3D records that on the span
// itself as kGapSpanTag (see syncGapSpanTags) and everything that shows or
// enforces a gap reads the span tag, never the pair of points. A point
// carries either this tag or kKollesisTerminationTag, never both.
inline constexpr const char* kBreakTag = "break";

// Span tag (FiberTraceSegmentMetadata::tags): the span bridges a gap in the
// papyrus. Written by VC3D exactly when both endpoint controls carry
// kBreakTag, kept in step by syncGapSpanTags after every edit and healed on
// load, so a reader of the file learns the gap from the span alone. A gap
// span draws as a dotted amber line, is closed to control point placement
// until a break is removed, and takes the cubic-spline goal when it forms.
inline constexpr const char* kGapSpanTag = "gap";

// Span tag: the span follows the fiber correctly, but the papyrus there is
// damaged, so the section is worth knowing about later. Set from the span
// menu; changes nothing about the points, the goal or the geometry. Drawn as
// alternating amber and red dashes. Never on a gap span (a gap wins: making
// a span a gap clears this tag).
inline constexpr const char* kDamagedSpanTag = "damaged";

// The vc3d_fiber format version VC3D writes. Version 4 is version 3 plus the
// optional span `tags` array; a version-3 span carrying tags is rejected so
// the version is a true signal of what a file may contain.
inline constexpr int kFiberFormatVersion = 4;

// Sorted-unique tag list helpers shared by the stored and session control
// point types. controlPointTagsFromJson rejects anything but an array of
// strings; blank entries are dropped.
[[nodiscard]] bool hasControlPointTag(const std::vector<std::string>& tags,
                                      std::string_view tag) noexcept;
// Returns true when the list changed.
bool setControlPointTag(std::vector<std::string>& tags, std::string_view tag, bool enabled);
[[nodiscard]] std::vector<std::string> mergedControlPointTags(
    const std::vector<std::string>& lhs, const std::vector<std::string>& rhs);
[[nodiscard]] std::vector<std::string> controlPointTagsFromJson(const nlohmann::json& json);
// True when tags carry both kKollesisTerminationTag and kBreakTag. The two are
// mutually exclusive on a point: a toggle that would add the second, and a
// click collapse whose tag union would combine them, are refused.
[[nodiscard]] bool controlPointTagsConflict(const std::vector<std::string>& tags) noexcept;

// The gap spans of a session's controls: consecutive controls IN LINE-POSITION
// ORDER (the order the overlays, the placement gate and the goal owner rule
// all use; a session's vector can be out of line order after a reopen) that
// both carry kBreakTag. Each pair is (index of the lower-position control,
// index of the other); the first is the span's owner for interpolation-goal
// purposes, as handleGeneratedSegmentInterpolationGoal picks it. Controls
// without a finite line position take no part.
[[nodiscard]] std::vector<std::pair<size_t, size_t>> gapSpansForControls(
    const std::vector<LineControlPoint>& controls);

// Puts kGapSpanTag on exactly the spans whose two endpoints carry kBreakTag
// and removes it everywhere else, so the span tags always agree with the
// point tags in anything VC3D holds or writes. The session overload pairs
// neighbours in line order (gapSpansForControls) and reports the owners whose
// gap formed or dissolved so the caller can apply the goal policy; a span
// owner without a descriptor gets the default Lasagna one. The stored overload
// pairs by index (stored controls are in line order by contract) and returns
// whether anything changed.
struct GapSpanSync {
    std::vector<size_t> formed;
    std::vector<size_t> dissolved;
    [[nodiscard]] bool changed() const noexcept { return !formed.empty() || !dissolved.empty(); }
};
GapSpanSync syncGapSpanTags(std::vector<LineControlPoint>& controls);
bool syncGapSpanTags(std::vector<StoredControlPoint>& controls);
// syncGapSpanTags plus the gap goal policy: a span whose gap formed takes
// the cubic-spline goal, one whose gap dissolved while still cspline returns
// to global (any other goal is left alone). Applied by every structural edit
// before its re-solve, and by the tag persist together with the break tag
// (the controller then re-solves the spans whose goals actually changed
// through startCommittedGoalSolve). The returned sync names the TAG
// transitions; a formed gap whose goal was already cspline is a transition
// without a goal change.
GapSpanSync applyGapSpanPolicy(std::vector<LineControlPoint>& controls);
// The same for stored controls (a merge's or split's result, held in memory
// before it is saved): pairs by index, returns whether anything changed.
bool applyGapSpanPolicy(std::vector<StoredControlPoint>& controls);
// Whether the span owned by `control` is a gap span (carries kGapSpanTag).
[[nodiscard]] bool spanIsGap(const std::optional<FiberTraceSegmentMetadata>& metadata) noexcept;
[[nodiscard]] bool spanIsDamaged(const std::optional<FiberTraceSegmentMetadata>& metadata) noexcept;
// Sets or clears a span tag on the span descriptor. Never creates a
// descriptor (a control without one owns no span). Returns whether it changed.
bool setSpanTag(std::optional<FiberTraceSegmentMetadata>& metadata, std::string_view tag, bool enabled);

// Which open tails are drawn as a short straight ray instead of the global
// mode's extrapolation. A side is a ray when its end control (first / last in
// LINE-POSITION order; a single control is both ends) carries
// kKollesisTerminationTag, or carries kBreakTag and is a LONE break: the one
// span it touches is not a gap span (the gap is read from the SPAN tag,
// spanIsGap, never inferred from the pair of point tags). A break that closes
// a gap is the far edge of the damage, so the fiber continues past it with
// the ordinary extrapolation.
struct OpenTailPolicy {
    bool headRay = false;
    bool tailRay = false;
    [[nodiscard]] bool any() const noexcept { return headRay || tailRay; }
    bool operator==(const OpenTailPolicy&) const = default;
};
// Session controls: line-position order (controls without a finite line
// position take no part, as in gapSpansForControls). Read-only.
[[nodiscard]] OpenTailPolicy openTailPolicyForControls(const std::vector<LineControlPoint>& controls);
// Stored controls are in line order by contract: index order.
[[nodiscard]] OpenTailPolicy openTailPolicyForControls(const std::vector<StoredControlPoint>& controls);
// Exactly one control and both its sides are rays: such a request traces no
// tail, so the trace inputs (inference dataset, prediction field, trace
// normal sampler) are not needed for it.
[[nodiscard]] bool singleControlRayOnly(const std::vector<LineControlPoint>& controls);

// The solver's span index (rank in line-position order) of each owner in
// `owners` that has a successor in that order; owners without one (the last
// control, non-finite positions, out-of-range indices) are dropped. Session
// vectors can be out of line order after a reopen, which is why dirty spans
// are named by rank, never by vector index.
[[nodiscard]] std::vector<size_t> lineOrderSpanRanks(const std::vector<LineControlPoint>& controls,
                                                     const std::vector<size_t>& owners);

// Placement beyond a lone end break: when `prepared` is a pure append
// (prepend) with no collapse whose new last (first) control attaches to a
// control that was a lone end BREAK in `previousControls` (the pre-edit
// session list), the new control is to be tagged kBreakTag as well, so the
// span between them becomes a gap span. Returns the index in
// prepared.controlPoints to tag, or nullopt. Kollesis ends never qualify
// (placement beyond them is refused before prepare runs).
[[nodiscard]] std::optional<size_t> appendedControlToTagAsBreak(
    const std::vector<LineControlPoint>& previousControls,
    const PreparedControlPointEdit& prepared);

// Nearest line vertex to `target`; among equally near candidates (a line
// that revisits its own coordinates) `tie` picks the first or the last, so
// a head control resolves to its first visit and a tail control to its last.
// Throws std::invalid_argument on an empty line.
enum class NearestTie { First, Last };
[[nodiscard]] size_t nearestLineIndex(const std::vector<cv::Vec3d>& points,
                                      const cv::Vec3d& target,
                                      NearestTie tie);

// The sample positions of a straight ray from `endpoint` along `direction`
// (normalised inside): k*spacing for k = 1..n, n = max(1, ceil(distance /
// spacing)), the last clamped to exactly `distance`, so a ray always has at
// least one point beyond the endpoint. Throws std::invalid_argument on a
// non-positive or non-finite distance / spacing or a degenerate direction.
[[nodiscard]] std::vector<cv::Vec3d> rayTailPoints(const cv::Vec3d& endpoint,
                                                   const cv::Vec3d& direction,
                                                   double distance,
                                                   double spacing);

// Replaces the open tails of `line` on the policy's ray sides with straight
// rays; the other side(s) and every point in [firstControl, lastControl]
// (the exact line indices of the outer control vertices) are kept as they
// are. The ray direction is the annotated control direction when given
// (negated on the head side, as the tracer does), else the line's own end
// tangent (endpoint minus its inward neighbour). Ray points take
// sampledNormal from `sampler` when one is given. Returns the index shift
// applied to every retained point (newIndex = oldIndex + shift), like the
// solver's replaceOpenTails. Throws std::invalid_argument on bad indices
// or a line too short to give a tangent.
int replaceRayTails(vc::lasagna::LineModel& line,
                    int firstControl,
                    int lastControl,
                    OpenTailPolicy policy,
                    const std::optional<cv::Vec3d>& headDirection,
                    const std::optional<cv::Vec3d>& tailDirection,
                    double distance,
                    double spacing,
                    const vc::lasagna::NormalSampler* sampler);

// Mirroring a control-point edit (a tag toggle) into a peer session that
// holds its own copies of the same fiber: the edit is applied to the control
// nearest `editedPoint` in `live` and in each present rollback snapshot, then
// applyGapSpanPolicy (span tags AND the gap goal policy) runs on every list
// the edit changed, so a peer's descriptors agree with the initiating
// session's. The outcome tells the caller what to invalidate: whether the
// live list's tail policy changed, which gap span TAGS formed or dissolved
// there (a transition that changes the goal unless it already was the
// policy's), and whether a snapshot's tail policy or goals changed (a later
// rollback must not restore it as optimized).
// The control of `controls` that stands for the one at `point`: the NEAREST
// within the position tolerance (pointsApproximatelyEqual), so an exact twin
// wins over a distinct visit that merely passes within tolerance (a line
// that revisits its own coordinates). Null when none.
[[nodiscard]] LineControlPoint* nearestControlAtPoint(std::vector<LineControlPoint>& controls,
                                                      const cv::Vec3d& point);
[[nodiscard]] const LineControlPoint* nearestControlAtPoint(
    const std::vector<LineControlPoint>& controls, const cv::Vec3d& point);

struct MirroredControlEditOutcome {
    bool changed = false;
    bool livePolicyChanged = false;
    GapSpanSync liveSync;
    bool snapshotChanged = false;
};
MirroredControlEditOutcome applyMirroredControlPointEdit(
    std::vector<LineControlPoint>& live,
    std::vector<LineControlPoint>* beforeModeChange,
    std::vector<LineControlPoint>* collapseRollback,
    const cv::Vec3d& editedPoint,
    const std::function<bool(LineControlPoint&)>& edit);

enum class FiberTraceState {
    Legacy,       // no prediction-traced spans in the stored geometry
    Predictions,  // traced spans, fiber-global mode native_fiber_trace3d
    Mixed,        // traced spans under a lasagna-global fiber
};

[[nodiscard]] bool hasAcceptedTraceSpan(
    const std::vector<LineControlPoint>& controls) noexcept;
[[nodiscard]] bool hasAcceptedTraceSpan(
    const std::vector<StoredControlPoint>& controls) noexcept;

[[nodiscard]] FiberTraceState deriveTraceState(
    FiberOptimizationMode mode,
    const std::vector<StoredControlPoint>& controls) noexcept;

struct FiberExtrapolationFallbackDiagnostic {
    enum class Side {
        Left,
        Right,
    };

    Side side = Side::Left;
    std::string reason;
    size_t tracePointCount = 0;
    bool fromException = false;
};

struct FiberModeOptimizationRequest {
    std::vector<LineControlPoint> controlPoints;
    std::vector<cv::Vec3d> linePointsBase;
    const vc::fiber_tracer::FiberPredictionSource* predictions = nullptr;
    const vc::lasagna::NormalSampler* baseNormalSampler = nullptr;
    const vc::lasagna::NormalSampler* traceNormalSampler = nullptr;
    vc::lasagna::LineOptimizationConfig lasagnaConfig;
    vc::fiber_tracer::FiberTraceConfig traceConfig;
    std::string normalManifestLocation;
    std::string fiberManifestLocation;
    double traceToBaseScale = 1.0;
    double extrapolationDistanceBaseVoxels = 0.0;
    // Length of the straight ray drawn past a lone end break or a kollesis
    // termination instead of the mode's extrapolation (OpenTailPolicy), in
    // base voxels. Finite and > 0.
    double breakExtrapolationDistanceBaseVoxels = 400.0;
    FiberOptimizationMode globalMode = FiberOptimizationMode::NativeFiberTrace3d;
    std::optional<std::vector<size_t>> dirtySegments;
    bool globalGoalsOnly = false;
    bool retraceAll = false;
    // Ordinary line annotation retains open geometry outside the controls.
    // Spiral 2D annotation uses the controls as inclusive bounds.
    bool retainOpenTails = true;
    // Cspline-only annotation (LineAnnotationCsplineOnly.hpp): no normal
    // sampler is required, every attempted span is Cspline (spans outside
    // dirtySegments / globalGoalsOnly keep their geometry) and both open
    // tails are rays.
    bool csplineOnly = false;
    // CT + model session: no Lasagna initialization, normal field or fallback.
    // The builder supplies measured model/CT normals after geometry is complete.
    std::function<vc::lasagna::LineModel(const std::vector<cv::Vec3d>&)> modelLineBuilder;
    std::function<void(const FiberExtrapolationFallbackDiagnostic&)>
        extrapolationFallbackCallback;
    // Optional tracing backend replacing the native prediction-field tracer
    // (predictions + traceNormalSampler) for open-tail extrapolation and Trace
    // spans, with the native result types, in trace coordinates. Line
    // Annotation's fiber-follow model sets both. history: the current line in
    // travel order, ending at the trace start; direction: outward.
    std::function<vc::fiber_tracer::FiberTraceOneWayResult(
        const std::vector<cv::Vec3d>& history, const cv::Vec3d& direction, double distance)>
        externalExtrapolation;
    std::function<vc::fiber_tracer::FiberTraceSegmentResult(
        const vc::fiber_tracer::FiberTraceSegmentRequest& request)>
        externalSegment;
    // Cooperative cancellation (see LineOptimizationConfig::cancelFlag):
    // when set and it becomes true, optimizeFiberWithNativeFallback throws
    // vc::lasagna::LineOptimizationCancelled at the next checkpoint instead
    // of demoting spans or completing. The pointee must outlive the call.
    const std::atomic<bool>* cancelFlag = nullptr;
};

struct FiberModeOptimizationResult {
    std::vector<LineControlPoint> controlPoints;
    vc::lasagna::LineOptimizationResult optimization;
    int nativeSegments = 0;
    int lasagnaFallbackSegments = 0;
    // Global-goal spans whose trace was attempted and not accepted, and that
    // are too short for the Lasagna fallback: they went straight to cspline.
    int csplineFallbackSegments = 0;
    int nativeExtrapolations = 0;
    int lasagnaFallbackExtrapolations = 0;
    // Open tails drawn as straight rays (OpenTailPolicy sides).
    int rayExtrapolations = 0;
};

[[nodiscard]] FiberModeOptimizationResult optimizeFiberWithNativeFallback(
    FiberModeOptimizationRequest request);

[[nodiscard]] nlohmann::json fiberTraceSegmentMetadataToJson(const FiberTraceSegmentMetadata& metadata);
// Only the current fiber transfer format (version 4) is accepted.
[[nodiscard]] FiberTraceSegmentMetadata fiberTraceSegmentMetadataFromJson(const nlohmann::json& json,
                                                                          int fiberVersion = kFiberFormatVersion);
[[nodiscard]] nlohmann::json storedControlPointToJson(const StoredControlPoint& control);
[[nodiscard]] StoredControlPoint storedControlPointFromJson(const nlohmann::json& json, int fiberVersion);

void validateStoredControlPoints(const std::vector<StoredControlPoint>& controls);

// The exact-membership scan: every control must be an exact member (1e-8) of
// linePoints, in strictly increasing line order. Returns each control's line
// index, or nullopt on the first violation. Split/merge planning and the
// save-path geometry guard share this single implementation.

// The controlled span of a fiber: linePoints from the first control's line
// index to the last control's (inclusive), mapped with the ordered scan above.
// Empty when there are no controls or the scan fails (no controlled span), a
// single point for one control. Used to hide other fibers' extrapolated tails
// in the line annotation views.
[[nodiscard]] std::vector<cv::Vec3d> linePointsBetweenOuterControlPoints(
    const std::vector<cv::Vec3d>& linePoints,
    const std::vector<cv::Vec3d>& controlPoints);

// Keep the complete path between the outer controls, but shorten open tails
// near focusBounds. One outside sample per tail is retained as bounded
// overshoot. Control indices and the display anchor are rebased in place.
// Throws when controls are not an exact ordered subset of line.points.
bool constrainLineOpenTailsToBounds(
    vc::lasagna::LineModel& line,
    std::vector<LineControlPoint>& controls,
    const Rect3D& focusBounds);

// Publish a superseded solve by span merge (render-job model: edits no
// longer cancel the in-flight solve, and its landing must not be discarded
// wholesale). The merged line keeps the CURRENT session's controls — their
// identity, branches, and goals are authoritative — and adopts the solved
// geometry for every span the edits did not touch: span i adopts solved
// span j iff controlMap[j] == i && controlMap[j+1] == i+1 (no control was
// inserted or collapsed inside), i is not in editedSpans, and the solved
// span's endpoint controls sit exactly (1e-8, the loader tolerance) on the
// current controls. The head/tail extrapolations are adopted only when the
// outer controls are unchanged and no solver-input config changed mid-solve.
// Pieces are copied as whole LinePoints — positions AND normals — from
// either line; the helper is pure (no sampler, no I/O, deterministic).
// Inputs and output are validated against the exact-ordered-subset contract;
// a violation anywhere returns mergeable == false and the caller falls back
// to the discard-and-redispatch path.
struct MergedSupersededSolve {
    bool mergeable = false;
    vc::lasagna::LineModel line;
    std::vector<LineControlPoint> controls;
    // Current-numbering spans whose geometry was adopted from the solve.
    std::vector<size_t> adoptedSpans;
    // Solved spans NOT adopted but expressible in the current numbering —
    // the caller folds them back into the pending union so their coverage
    // is not silently dropped. Spans that straddle inserted controls or
    // collapsed away need nothing here: the edits that reshaped them already
    // recorded their own pending spans.
    std::vector<size_t> rejectedSolvedSpans;
};

// The click path's provisional splice: replaces the dense line's
// [replacedStart, replacedStart + replacedCount) range with the given points,
// deriving the range's normals WITHOUT any volume access (the review-directed
// contract: provisional geometry reuses/interpolates normals; authoritative
// resampling belongs to the background solve). Prefix/suffix points carry the
// previous model's LinePoints positionally. The replaced range re-indexes the
// OLD replaced range's authoritative normals proportionally; a pure insertion
// (no old points in the range) blends the nearest valid boundary normals,
// hemisphere-aligned first (the LineViewBuilder display-interpolation
// convention). Non-spliceable ranges fall back to 3D-nearest normal transfer.
// The display anchor prefers carried/re-indexed normals over blended ones,
// and a blended anchor must not be parallel to the local tangent. Throws when
// `previous` is empty (nothing to interpolate from) or no anchor exists.
[[nodiscard]] vc::lasagna::LineModel spliceLineModelWithInterpolatedNormals(
    const vc::lasagna::LineModel& previous,
    const std::vector<cv::Vec3d>& points,
    int replacedStart,
    int replacedCount);

[[nodiscard]] MergedSupersededSolve mergeSupersededSolveResult(
    const vc::lasagna::LineModel& currentLine,
    const std::vector<LineControlPoint>& currentControls,
    const vc::lasagna::LineModel& solvedLine,
    const std::vector<LineControlPoint>& solvedControls,
    const std::vector<size_t>& controlMap,
    const std::vector<size_t>& editedSpans,
    bool configChanged);

[[nodiscard]] std::vector<cv::Vec3d> storedControlPointPositions(const std::vector<StoredControlPoint>& controls);
[[nodiscard]] std::vector<vc::lasagna::LineControlPoint> optimizerControlPoints(const std::vector<LineControlPoint>& controls);
[[nodiscard]] std::vector<LineControlPoint> mergeOptimizerControlPoints(
    std::vector<vc::lasagna::LineControlPoint> optimized, const std::vector<LineControlPoint>& original);
void invalidateSegmentsAdjacentToControl(std::vector<LineControlPoint>& controls, size_t controlIndex);
void invalidateSegmentSplitByInsertedControl(std::vector<LineControlPoint>& controls, size_t insertedIndex);

// Where to cut a fiber's stored geometry between adjacent control points a
// and a+1: the prefix keeps [0..a] and the suffix [a+1..end], and the dense
// line points of the removed a->a+1 span belong to neither half.
struct FiberSplitPlan {
    size_t splitAfterControlIndex = 0;  // a
    size_t prefixControlCount = 0;      // a+1 control points: [0..a]
    size_t prefixLineCount = 0;         // line points [0..lineIndex(a)]
    size_t suffixControlBegin = 0;      // a+1
    size_t suffixLineBegin = 0;         // lineIndex(a+1)
};

// Returns nullopt when splitAfterControlIndex is out of range, either half
// would keep fewer than 2 control points, or the control points are not an
// ordered subset of linePoints under the exact-membership tolerance
// (orderedControlPointLineIndices).
[[nodiscard]] std::optional<FiberSplitPlan> computeFiberSplitPlan(
    const std::vector<cv::Vec3d>& controlPoints,
    const std::vector<cv::Vec3d>& linePoints,
    size_t splitAfterControlIndex);

// Post-split home of a stored control index: {inSuffix, remappedIndex}.
// Prefix indices are unchanged; suffix indices shift down by
// suffixControlBegin. nullopt for negative indices.
[[nodiscard]] std::optional<std::pair<bool, int>> remappedSplitControlPointIndex(
    const FiberSplitPlan& plan, int controlPointIndex);

// Reversed stored geometry. Each span descriptor moves with its span:
// reversed CP j carries original CP (n-2-j)'s segmentToNext, and the new
// final CP has none (v3 contract).
[[nodiscard]] std::vector<StoredControlPoint> reversedStoredControlPoints(
    const std::vector<StoredControlPoint>& controls);

// End-to-end concatenation of two fibers whose inputs are pre-oriented so
// `a` ends at the join and `b` starts at it.
struct FiberMergeGeometry {
    std::vector<StoredControlPoint> controlPoints;  // a + b
    std::vector<cv::Vec3d> linePoints;   // a.line[0..idx(a.last)] + b.line[idx(b.first)..]
    size_t joinControlIndex = 0;         // a.controlPoints.size() - 1
};

// Slices both extrapolated tails at the boundary CPs via the same exact
// ordered-subset scan as computeFiberSplitPlan (raw concatenation leaves
// tail points between the join CPs and breaks the optimizer's strict
// line-order mapping), and synthesizes the join span's descriptor on a's
// last CP so in-memory consumers that dereference every non-final
// descriptor keep working. nullopt when either side has fewer than 2
// control points or fails the ordered scan.
[[nodiscard]] std::optional<FiberMergeGeometry> computeFiberMergeGeometry(
    const std::vector<StoredControlPoint>& aControls,
    const std::vector<cv::Vec3d>& aLine,
    const std::vector<StoredControlPoint>& bControls,
    const std::vector<cv::Vec3d>& bLine);

}  // namespace vc3d::line_annotation
