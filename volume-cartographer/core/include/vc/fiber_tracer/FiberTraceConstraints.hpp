#pragma once
#include <map>

#include "vc/fiber_tracer/FiberletCropTrace.hpp"
#include "vc/fiber_tracer/PolylineGeometry.hpp"

#include <cstddef>
#include <filesystem>
#include <functional>
#include <limits>
#include <stdexcept>
#include <exception>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <opencv2/core/types.hpp>

namespace vc::fiber_tracer
{

struct LasagnaNormalAlignmentField;

enum class FiberTraceParallelCorrespondence {
    Distance,
    PerpendicularGrid,
};

// Execution window only. Original curves, arc grids and scientific endpoints
// are retained. Halo encounters supply refinement/deduplication context; only
// final A attachments in the half-open core are emitted.
struct FiberTraceConstraintWindow {
    cv::Vec3d minimum, maximum;
    double halo = 1024.;
};

struct FiberTraceConstraintConfig {
    double resampleSpacingBaseVoxels = 32.0;
    double targetPieceLengthBaseVoxels = 512.0;
    double pieceOverlapBaseVoxels = 128.0;
    double maximumDistanceBaseVoxels = 128.0;
    double tangentWindowBaseVoxels = 32.0;
    FiberTraceParallelCorrespondence parallelCorrespondence =
        FiberTraceParallelCorrespondence::Distance;
    double phaseRefinementStepFraction = 0.05;
    double phaseRefinementLimitFraction = 0.05;
    double correspondenceGridStepFraction = 0.05;
    double correspondenceGridLimitFraction = 0.25;
    double correspondenceGridStepWeight = 1.0;
    double correspondenceGridPerpendicularWeight = 1.0;
    double correspondenceGridDirectionWeight = 0.0;
    double correspondenceGridLengthWeight = 0.0;
    bool collectParallelCorrespondenceDiagnostics = false;
    double windingIntegrationStepBaseVoxels = 8.0;
    // When false no winding sampler is consulted: accepted constraints keep
    // NaN winding distances (the signed delta stays unset) and the
    // winding-based rejections do not apply. For evidence whose consumers
    // only need geometry and normals (enclosures, manual scaffolds).
    bool measureWindingDistances = true;
    double maximumWindingDistance = 1.5;
    bool enforceMaximumWindingDistance = true;
    bool preserveInputLinesAsPieces = false;
    bool localEvents = false;
    // Keep certified local events on whole source curves. Unlike
    // preserveInputLinesAsPieces, this does not relax endpoint certification.
    bool localKeepWholeFibers = false;
    // Measure on old overlapping pieces, then transfer unchanged observations
    // to nonoverlapping orthogonal-midpoint pieces.
    bool legacyFinePieces = false;
    double orthogonalProbeSpan = 0.0;
    double orthogonalProbeBlend = 1.0;
    bool orthogonalProbeConsensus = false;
    // Opt-in ablations separate measurements from piece layout.
    bool localOverlapPieces = false;
    bool localScorerOnly = false;
    bool binaryOrientationScore = false;
    // Validation of sampled evidence only; geometric refinement never depends
    // on measured winding categories, signs or prediction validity.
    std::optional<bool> certifyWinding;
    std::optional<bool> closestParallelEstimator;
    bool localNormalizeEvidence = true;
    bool localOnePerPair = false;
    bool localReplicateOverlap = false;
    bool localIncludeParallel = true;
    // Seed only from the samples of each partner piece that are local distance
    // minima along it (per query sample). Keeps the perpendicular encounters
    // (crossing searches) at a fraction of the candidates; parallel events are
    // seeded per sample pair and are thinned, so ordinary extraction keeps false.
    bool localMinimumSeeds = false;
    // Whole input prefix queried only against the suffix. Zero disables this
    // native bipartite mode; unlike arbitrary callbacks it stays parallel.
    std::size_t crossQueryPrefix = 0;
    double localMinimumPieceLengthBaseVoxels = 0.0;
    double localSpacingBaseVoxels = 64.0;
    double localTangentSpanBaseVoxels = 16.0;
    double localParallelSpanBaseVoxels = 64.0;
    double localReciprocalToleranceBaseVoxels = 8.0;
    bool localParallelReciprocal = false;
    // Recenter each perpendicular projection window on the current arc point.
    // False reproduces historical seed-fixed refinement for saved benchmarks.
    bool localMovingProjectionWindows = true;
    std::size_t localPerpendicularProjectionIterations = 16;
    // Parallel needs every tangent pair within this angle, perpendicular every
    // pair beyond 90 minus it; 45 splits all crossings into the two kinds
    // (none dropped by angle), smaller values drop the band between.
    double localAngularToleranceDegrees = 30.0;
    // One parallel event per this much arc along fibre A per fibre pair, in arc
    // order from the pair's first event (so every pair keeps one). 0 keeps all.
    double localParallelSpacingBaseVoxels = 0.0;
    double localDistanceTolerance = 0.25;
    std::size_t localRefinementRounds = 2;
    // Optional arc boundaries per input trace; geometry/continuity is preserved.
    std::vector<std::vector<double>> extraPieceCutsBaseVoxels;
    std::size_t parallelThreads = 0;
    // Coarse CPU/output batch target and maximum spatial measurement batch.
    std::size_t candidateBatchSize = 65536;
    // Scheduling only: spatially group complete scoring jobs for chunk reuse.
    // Zero retains source order for performance comparisons; no math changes.
    double scoringRegionBaseVoxels = 4096.;
    std::optional<FiberTraceConstraintWindow> spatialWindow;
    // Experimental geometry scheduling: complete pair-owned hash shards run
    // scoring/refinement/deduplication/normalization independently. Requires
    // the unsigned whole-fiber geometry handoff; scientific rules unchanged.
    bool pairOwnedGeometry = false;
    // Asked between blocks of every phase, from worker threads: true takes
    // the extraction back with FiberTraceCancelled. It must be cheap,
    // thread-safe and must not throw.
    std::function<bool()> cancelled;
    // The caller's trace-pair filter answers from the pair alone and is
    // thread-safe, so the search keeps its workers. Without this a filtered
    // search runs serially, because an arbitrary filter may depend on the
    // order its callbacks arrive in.
    bool parallelPairFilter = false;
};

struct FiberTraceConstraintPiece {
    std::size_t traceIndex = 0;
    std::size_t pieceIndex = 0;
    double beginArcBaseVoxels = 0.0;
    double endArcBaseVoxels = 0.0;
    std::vector<double> sampleArcsBaseVoxels;
    std::vector<cv::Vec3d> samplePointsBaseXYZ;
    double windingDefectCostMultiplier = 1.0;
    double windingDefectLengthMeasure = 0.0;
    double windingDefectLengthBlend = 0.0;
};

struct FiberTraceConstraint {
    std::size_t pieceA = 0;
    std::size_t pieceB = 0;
    double arcABaseVoxels = 0.0;
    double arcBBaseVoxels = 0.0;
    cv::Vec3d pointABaseXYZ{0.0, 0.0, 0.0};
    cv::Vec3d pointBBaseXYZ{0.0, 0.0, 0.0};
    double closestDistanceBaseVoxels = 0.0;
    double parallelScore = 0.0;
    double perpendicularScore = 0.0;
    double windingDistance = 0.0;
    bool hardContinuity = false;
    bool artificialTileSeam = false; // Equality when active, never a physical break penalty.
    // Reference evidence may not opt out during conditioned benchmark solves.
    bool allowMeasurementDisable = true;
    double evidenceWeight = 1.0;
    bool localEvent = false;
    int localOrientation = 1;
    // Immutable source-trace support used for certification; never clipped by cuts.
    double supportABegin = 0.0, supportAEnd = 0.0;
    double supportBBegin = 0.0, supportBEnd = 0.0;
    std::optional<double> signedWindingDelta;
    std::optional<double> perpendicularNormalAlignment;
    std::optional<std::size_t> windingNormalComponent;
    double parallelWindingDistance = 0.0;
    std::optional<double> signedParallelWindingDelta;
    std::optional<double> parallelNormalAlignment;
    std::size_t parallelCorrespondenceSamples = 0;
    double parallelMeanAdvanceResidualFraction = 0.0;
    double parallelMeanConnectorTangentAbsDot = 0.0;
    double parallelMeanConnectorLengthChangeFraction = 0.0;
    double parallelMeanConnectorDirectionChange = 0.0;
    double parallelLimitHitFraction = 0.0;
    // Acute angle between the two fibres' tangents at the event (degrees,
    // 0-90; centred over the tangent span); NaN when not measured.
    double crossingAngleDegrees = std::numeric_limits<double>::quiet_NaN();
};

struct FiberTraceConstraintReport {
    // Mutually exclusive first failure; winding overlap counts are conditional
    // on reaching certification, not independent ablations of all candidates.
    std::map<std::string,std::size_t> localFailureChecks;
    // Initial certified relation; seed failures remain unclassified.
    std::map<std::string,std::map<std::string,std::size_t>> localOutcomesByRelation;
    std::map<std::string,std::size_t> localWindingFailureOverlap;
    std::size_t localWindingChecksEvaluated = 0;
    std::size_t localDeduplicatedCandidates = 0;
    std::size_t localPerpendicularReciprocalEvaluated = 0;
    std::size_t localPerpendicularReciprocalWindowFailures = 0;
    std::size_t localPerpendicularReciprocalEndpointFailures = 0;
    std::size_t localRejectedConsistency = 0;
    std::size_t localRejectedSupport = 0;
    // Extraction-stage counts, before optional external/component owner filtering.
    std::size_t localCertifiedEvents = 0;
    std::size_t localRetainedCertifiedEvents = 0;
    std::size_t localRefinedCandidates = 0;
    std::size_t localMidpointCuts = 0;
    std::size_t localTransitionCuts = 0;
    std::size_t localParallelOmitted = 0;
    std::vector<FiberTraceConstraintPiece> pieces;
    std::vector<FiberTraceConstraint> constraints;
    std::size_t inputTraces = 0;
    std::size_t skippedDegenerateTraces = 0;
    std::size_t resampledPoints = 0;
    std::size_t spatialHits = 0;
    std::size_t measuredCandidates = 0;
    std::size_t scoringBatches = 0;
    std::size_t maximumBatchCandidates = 0;
    std::size_t scoringRegions = 0;
    std::size_t windingBatches = 0;
    std::size_t windingRegions = 0;
    std::size_t maximumWindingBatchCandidates = 0;
    std::size_t rejectedTangents = 0;
    std::size_t rejectedWinding = 0;
    std::size_t rejectedWindingCutoff = 0;
    std::size_t hardConstraints = 0;
    std::size_t signedWindingConstraints = 0;
    std::size_t skippedSignedWindingConstraints = 0;
    double prepareSeconds = 0.0;
    double searchSeconds = 0.0;
    // Sum of worker durations for overlapping sub-stages, not elapsed wall time.
    double orientationScoreSeconds = 0.0;
    double windingScoreSeconds = 0.0;
    double scoreSeconds = 0.0;
};

void orientFiberTraceConstraintWindings(
    FiberTraceConstraintReport& report,
    const LasagnaNormalAlignmentField& alignedNormals);

// Partition shared arc coverage equally among covering pieces, once per source.
[[nodiscard]] std::vector<double> partitionFiberTracePieceLengths(
    std::span<const FiberTraceConstraintPiece> pieces);

struct FiberTraceConstraintGraphStats {
    std::size_t traces = 0;
    std::size_t crossTraceConstraints = 0;
    std::size_t isolatedTraces = 0;
    std::size_t connectedComponents = 0;
    std::size_t minimumDegree = 0;
    double meanDegree = 0.0;
    double medianDegree = 0.0;
    std::size_t maximumDegree = 0;
};

struct FiberTraceConstraintPruningReport {
    std::size_t maximumConstraintsPerTrace = 0;
    std::size_t inputTotalConstraints = 0;
    std::size_t retainedTotalConstraints = 0;
    std::size_t hardConstraints = 0;
    std::size_t rejectedZeroStrength = 0;
    std::size_t rejectedNotMutual = 0;
    std::size_t recoveryCandidates = 0;
    std::size_t expectedRecoveryBridges = 0;
    std::size_t recoveryBridges = 0;
    std::size_t capRespectingRecoveryBridges = 0;
    std::size_t fallbackOverflowBridges = 0;
    std::size_t tracesAboveTargetDegree = 0;
    FiberTraceConstraintGraphStats before;
    FiberTraceConstraintGraphStats mutual;
    FiberTraceConstraintGraphStats after;
};

struct FiberTraceConstraintPruningResult {
    std::vector<FiberTraceConstraint> constraints;
    FiberTraceConstraintPruningReport report;
};

struct FiberTraceConstraintSubsetResult {
    FiberTraceConstraintReport report;
    std::vector<std::size_t> retainedPieceIndices;
    std::vector<std::size_t> retainedTraceIndices;
    std::vector<std::size_t> retainedConstraintIndices;
};

// References occupy a prefix of pieces and have distinct source trace IDs.
// A null cutoff retains all pieces; otherwise orthogonal reference measurements
// seed whole ordinary source traces (no transitive graph expansion).
[[nodiscard]] FiberTraceConstraintSubsetResult selectFiberTraceReferenceNeighborhood(
    const FiberTraceConstraintReport& report, std::size_t referencePieces,
    std::optional<double> maximumWindings, double measurementScale);

using FiberTraceWindingDistance = std::function<double(
    const cv::Vec3d& aBaseXYZ,
    const cv::Vec3d& bBaseXYZ,
    double stepBaseVoxels)>;

// Winding callbacks can be invoked concurrently by independent pair workers.
// Batch callbacks receive the requested inner parallelism (one in the pool).
using FiberTraceWindingDistanceBatch = std::function<std::vector<double>(
    const std::vector<std::pair<cv::Vec3d, cv::Vec3d>>& connectorsBaseXYZ,
    double stepBaseVoxels,
    int parallelThreads)>;

using FiberTraceConstraintTracePairFilter = std::function<bool(std::size_t traceA, std::size_t traceB)>;

struct FiberTraceConstraintObjPaths {
    std::filesystem::path perpendicularSameWinding;
    std::filesystem::path perpendicularSeparateWinding;
    std::filesystem::path parallelSameWinding;
    std::filesystem::path parallelSeparateWinding;
};

struct FiberTraceConstraintObjReport {
    FiberTraceConstraintObjPaths paths;
    std::size_t perpendicularSameWinding = 0;
    std::size_t perpendicularSeparateWinding = 0;
    std::size_t parallelSameWinding = 0;
    std::size_t parallelSeparateWinding = 0;
};

// Observational only. Callbacks may arrive from query workers and must be
// thread-safe; they must not throw or modify extraction inputs.
struct FiberTraceConstraintProgress {
    std::string_view phase;
    std::size_t completed = 0;
    std::size_t total = 0;
    std::size_t candidates = 0;
};
// Thrown by the extraction when the caller's `cancelled` predicate returned
// true. Nothing is reported: the caller asked for the work back.
class FiberTraceCancelled : public std::runtime_error {
public:
    FiberTraceCancelled() : std::runtime_error("fiber trace constraints: cancelled") {}
};

using FiberTraceConstraintProgressCallback =
    std::function<void(const FiberTraceConstraintProgress&)>;

// Optional whole-fiber export hooks. Prepared is called once before scoring;
// finalized batches have deterministic job IDs but may arrive concurrently and
// out of order. Spans are borrowed only for the call. A blocking consumer applies
// backpressure; exceptions abort extraction. Unsupported splitting/filtering
// modes reject before invoking either hook, rather than exporting provisional data.
struct FiberTraceConstraintStream {
    std::function<void(std::span<const FiberTraceConstraintPiece>)> prepared;
    std::function<void(std::size_t worker,std::size_t job,std::span<const FiberTraceConstraint>)> batch;
    // Must not throw; unblock all consumers/producers immediately on failure.
    std::function<void(std::exception_ptr)> failed;
    // Synchronous geometry-to-spatial handoff. The driver partitions these
    // finalized encounter positions, then calls measure on disjoint index sets
    // from its workers (one call per worker at a time). All calls must finish
    // before the driver returns; spans and the callable are borrowed. The
    // returned extraction report has counts but no materialized constraints.
    // Whole-fiber mode only.
    // Evidence support is normalized BEFORE sampling, so invalid predictions
    // discard observations without changing neighboring geometric support.
    using Measure = std::function<std::vector<FiberTraceConstraint>(
        std::span<const std::size_t>, std::size_t worker)>;
    std::function<void(std::span<const FiberTraceConstraintPiece>,
        std::span<const cv::Vec3d>, const Measure&)> geometryReady;
    // Optional synchronous observer of normalized geometry, before ANY volume
    // measurement. Borrowed pointers, valid only during this call. Diagnostics
    // must not modify records. Also enables geometry-only benchmark checks.
    std::function<void(std::span<const FiberTraceConstraint* const>)> inspectGeometry;
};

[[nodiscard]] FiberTraceConstraintReport extractFiberTraceConstraints(
    const std::vector<FiberletCropTraceLine>& lines,
    const FiberTraceConstraintConfig& config,
    const FiberTraceWindingDistance& windingDistance,
    const FiberTraceWindingDistanceBatch& windingDistanceBatch = {},
    const FiberTraceConstraintTracePairFilter& tracePairFilter = {},
    const LasagnaNormalAlignmentField* alignedNormals = nullptr,
    const FiberTraceConstraintProgressCallback& progress = {});

[[nodiscard]] FiberTraceConstraintReport extractFiberTraceConstraints(
    const std::vector<FiberletCropTraceLine>& lines,
    const FiberTraceConstraintConfig& config,
    const FiberTraceWindingDistance& windingDistance,
    const FiberTraceWindingDistanceBatch& windingDistanceBatch,
    const FiberTraceConstraintTracePairFilter& tracePairFilter,
    const LasagnaNormalAlignmentField* alignedNormals,
    const FiberTraceConstraintProgressCallback& progress,
    const FiberTraceConstraintStream& stream);

[[nodiscard]] double dominantFiberTraceConstraintWindingDistance(
    const FiberTraceConstraint& constraint) noexcept;

// Reassign certified source-arc events to existing pieces without changing any
// measurement/support/weight. Missing owners (removed intervals) are counted;
// an event in a gap is never assigned to the next piece. Continuations are not
// accepted here: create them after remapping. Shared by extraction and reference
// cross-readout so split geometry is never used to re-certify measurements.
[[nodiscard]] std::vector<FiberTraceConstraint> remapCertifiedFiberTraceEvents(
    std::span<const FiberTraceConstraint> events,
    std::span<const FiberTraceConstraintPiece> sourcePieces,
    std::span<const FiberTraceConstraintPiece> targetPieces,
    std::size_t& missingOwners, bool replicateOverlap = false);

struct FiberTraceOrderedCrossSourceConstraint {
    std::size_t constraintIndex = 0;
    std::size_t ownerSource = 0;
    std::size_t targetSource = 0;
    bool perpendicularDominant = false;
};

[[nodiscard]] std::vector<FiberTraceOrderedCrossSourceConstraint>
orderMeasuredCrossSourceFiberTraceConstraints(
    const FiberTraceConstraintReport& report,
    const std::vector<std::size_t>& sourceIdsByTrace);

[[nodiscard]] std::vector<FiberletCropTraceLine>
makeFiberTraceConstraintPieceLines(
    const std::vector<FiberletCropTraceLine>& sourceLines,
    const FiberTraceConstraintReport& constraints);

[[nodiscard]] FiberTraceConstraintSubsetResult subsetFiberTraceConstraintReport(
    const FiberTraceConstraintReport& constraints, std::span<const std::size_t> retainedPieceIndices);

[[nodiscard]] FiberTraceConstraintPruningResult
pruneFiberTraceConstraintsByStrength(
    const FiberTraceConstraintReport& constraints,
    double maximumDistanceBaseVoxels,
    std::size_t maximumConstraintsPerTrace);

[[nodiscard]] FiberTraceConstraintObjPaths fiberTraceConstraintObjPaths(
    const std::filesystem::path& outputBase);

[[nodiscard]] FiberTraceConstraintObjReport writeFiberTraceConstraintObjs(
    const FiberTraceConstraintReport& report,
    const std::filesystem::path& outputBase);

// The local-event refinement of one stated encounter: seeded at two arcs, as
// the extraction refines and certifies a candidate it found itself (`config`
// with localEvents). This is how a relation asserted from outside - an
// annotation link - is brought to the position and the acceptance rules of the
// extracted crossings. `failure` names the check that rejected it.
struct FiberCrossingRefinement {
    bool accepted = false;
    std::string failure;
    bool parallel = false; // the geometry's verdict; meaningful once a relation was found
    double arcA = 0, arcB = 0, distance = 0;
};
[[nodiscard]] FiberCrossingRefinement refineFiberCrossing(const PolylineArcGeometry& a, const PolylineArcGeometry& b,
    double arcA, double arcB, const FiberTraceConstraintConfig& config);

}  // namespace vc::fiber_tracer
