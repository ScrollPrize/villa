#pragma once
// Scaffold solve runs as extension rows of the store they were solved in.
//
// A run is one solve: its settings, the winding and component of every fiber,
// its metrics, and the ranked residuals with the cycle pieces they accuse.
// The rows live in the scaffold store itself (`ext_fiber_graph_solve_*`), so
// a solve needs no result store and the fiber map, the command line and
// Python all read the same ranking.
//
// Nothing here opens or writes a store: the rows are built here and the
// caller submits them (VC3D through its checked request, the CLI through its
// own transaction). Reading goes through any StoreReader.
#include "vc/fiber_graph/ScaffoldConstraints.hpp"
#include "vc/fiber_graph/ScaffoldUv.hpp"
#include "vc/fiber_graph/ScaffoldWindingSolve.hpp"
#include "vc_object_store/objects/FiberGraphSolveExtension.hpp"

#include <map>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace vc::fiber_graph {

struct ScaffoldRunRecord {
    // Caller-minted run UUID; the rows of one solve share it.
    std::string runUuid;
    // The store state that was solved, recorded as the run's input.
    objects::ExtensionSource input;
    std::string stage = "winding";
    // When the run was made, Unix seconds UTC, 0 when unstated. The caller
    // states it: the store records commits, not when a solve was computed.
    std::int64_t createdAtUnix = 0;
};

struct ScaffoldRunRows {
    // In creation order; a writer creates each table before appending to it.
    std::vector<objects::ExtensionTable> tables;
    std::vector<std::pair<std::string, std::vector<objects::ExtensionRow>>> rows;
};

// What a run did beyond the links: the normals it solved, the signs those
// decided and the measured crossings it assembled. Every member is optional;
// a links-only run passes none and the rows record only the link settings.
struct ScaffoldRunStages {
    const ScaffoldNormalOptions* normalOptions = nullptr;
    const ScaffoldNormalReport* normals = nullptr;
    // Per fiber, the stored normals row the run used (ScaffoldNormals::cacheRows).
    // A run that solved normals references every one of them: a fiber whose
    // normals have no stored row fails the rows, since nothing could later say
    // which normals the run's stretches are about.
    std::span<const std::string> normalRows;
    const ScaffoldEventOptions* eventOptions = nullptr;
    const ScaffoldEventReport* events = nullptr;
    const ScaffoldMeasuredOptions* measuredOptions = nullptr;
    const ScaffoldMeasuredReport* measured = nullptr;
    const ScaffoldSignOptions* signOptions = nullptr;
    const ScaffoldSignResult* signs = nullptr;
    const ScaffoldApprovalReport* approvals = nullptr;
    // The facing of the stretches approved for normals (scaffoldFaceApprovedNormals).
    const ScaffoldFacingReport* facing = nullptr;
    // The normal flips the map links accuse (scaffoldLinkNormalFlips), over
    // the solve's own constraints.
    const std::vector<ScaffoldNormalFlip>* flips = nullptr;
    const ScaffoldNormalFlipReport* flipReport = nullptr;
    // The perpendicular crossings the run assembled (scaffoldMeasuredConstraints).
    const std::vector<ScaffoldCrossing>* crossings = nullptr;
    // The events the measured constraints and crossings index
    // (ScaffoldConstraint::event): the rows name each by its crossing.
    std::span<const ScaffoldEvent> eventList;
    // The UV layout solved at the run's windings (ScaffoldUv.hpp): its
    // fibers' lines are the run's position rows (final layer), its widths the
    // run's width rows.
    const ScaffoldUvLayout* uv = nullptr;
};

// A normal flip suspect is stored beside the residuals, as a row of this kind
// after them: fiber_a the suspected fiber and arc_a the disagreeing link's
// anchor on it, fiber_b / arc_b the link's other fiber, edge_uuid the link,
// `residual` and `weight` the suspected fiber's disagreeing and agreeing
// links, and one piece row for the stretch to look at.
inline constexpr std::int64_t kScaffoldNormalFlipRowKind = 16;
// A perpendicular crossing of the run, stored after the flips: the two
// fibers and anchors, `target` the separation the measurement rounds to in
// half windings (0 for none), `residual` the measured separation in turns
// (-1 for none), and `weight` two flags: 1 when the normals state which fiber
// lies outside (a sign constraint), 2 when the crossing states a separation. It is what the approval window lists; the state a reviewer gave it
// is the constraint approval row, not this.
inline constexpr std::int64_t kScaffoldCrossingRowKind = 18;
// A continuation link of the run, stored after the crossings: fiber_a and
// fiber_b the fiber, arc_a and arc_b the place it may break at, `weight` the
// link's weight and `residual` the windings the solve broke it by (0: held).
// A broken one is also among the violated constraints, as kind
// ScaffoldConstraintKind::Continuation.
inline constexpr std::int64_t kScaffoldContinuationRowKind = 19;

// The rows of one solve. `method` names the backend the result came from.
ScaffoldRunRows scaffoldSolveRunRows(const ScaffoldGraph&, const ScaffoldSolveResult&, const ScaffoldSolveOptions&,
                                     const ScaffoldRunRecord&, const ScaffoldRunStages& = {});

struct ScaffoldStoredRun {
    std::string runUuid, stage, method, settingsJson;
    // Read out of the settings, for the columns the docks show: when the run
    // was made (Unix seconds UTC, 0 when the run recorded none), which
    // normals it used ("geometry", "fused" or "neighbours") and which sign backend
    // ("irls", "ceres", or empty for a run that solved no signs).
    std::int64_t createdAtUnix = 0;
    std::string normalSource, signBackend;
    // The store state the run read, as it recorded it (role "input_0"). A run
    // whose generation or commit sequence is behind the store's own was
    // computed from an annotation that has changed since.
    objects::ExtensionSource input;
    // Metric rows of the run, by name (scope "all").
    std::map<std::string, double> metrics;
    std::map<std::string, std::int64_t> counts;
    std::int64_t fibers = 0, residuals = 0;
};

// Every solve run recorded in the store, newest commit last. `stage` filters
// (empty: all stages). A store without the tables yields nothing.
std::vector<ScaffoldStoredRun> readScaffoldRuns(const objects::StoreReader&, const std::string& stage = "winding");

struct ScaffoldStoredPiece {
    std::string fiberUuid;
    double arcFrom = 0, arcTo = 0, score = 0;
    std::optional<std::int64_t> controlFrom, controlTo;
};
struct ScaffoldStoredResidual {
    std::int64_t index = 0, kind = 0, target = 0;
    // `crossing`: the measured crossing the row is about (ScaffoldEvent::crossing),
    // empty for a link or a continuation.
    std::string fiberA, fiberB, edgeUuid, crossing;
    double arcA = 0, arcB = 0, weight = 0, residual = 0, cyclePieceLength = 0;
    std::optional<std::int64_t> cycleHops, redundancy;
    std::vector<ScaffoldStoredPiece> pieces;
};

// The ranked residuals of one run, in stored order (worst cost first).
std::vector<ScaffoldStoredResidual> readScaffoldResiduals(const objects::StoreReader&, const std::string& runUuid);
// The run's normal flip suspects (kScaffoldNormalFlipRowKind), in stored order.
std::vector<ScaffoldStoredResidual> readScaffoldNormalFlips(const objects::StoreReader&, const std::string& runUuid);
// The run's continuation links (kScaffoldContinuationRowKind).
struct ScaffoldStoredContinuation {
    std::string fiber;
    double arc = 0, weight = 0;
    // Windings the solve broke the link by; 0 where it held.
    double residual = 0;
};
std::vector<ScaffoldStoredContinuation> readScaffoldContinuations(const objects::StoreReader&,
                                                                  const std::string& runUuid);
// The run's perpendicular crossings (kScaffoldCrossingRowKind).
struct ScaffoldStoredCrossing {
    std::string crossing; // ScaffoldEvent::crossing
    std::string fiberA, fiberB;
    double arcA = 0, arcB = 0;
    double distance = 0; // turns; NaN when none was measured
    std::int64_t estimateHalves = 0;
    bool signKnown = false, separation = false;
};
std::vector<ScaffoldStoredCrossing> readScaffoldCrossings(const objects::StoreReader&, const std::string& runUuid);
// Every constraint the run was asked to satisfy (ext_fiber_graph_solve_run_constraints),
// in the solve's order, with what the run made of it: what an analysis of the
// run's relations reads instead of assembling them again. Empty for a run
// saved before the table existed.
struct ScaffoldStoredConstraint {
    std::int64_t index = 0, kind = 0; // ScaffoldConstraintKind
    std::string fiberA, fiberB, edgeUuid;
    double arcA = 0, arcB = 0;
    std::int64_t step = 0, target = 0;
    double weight = 0;
    double residual = 0; // windings the solve left of it; 0: satisfied
    // The solve's part of each end, and the winding it gave that part.
    std::int64_t nodeA = 0, nodeB = 0, windingA = 0, windingB = 0;
    // The crossing it was measured at (ScaffoldEvent::crossing); empty for a
    // link or a continuation.
    std::string crossing;
    double distance = 0; // measured turns; NaN when none was measured
};
std::vector<ScaffoldStoredConstraint> readScaffoldConstraints(const objects::StoreReader&,
                                                              const std::string& runUuid);
// The cycles whose relations contradict each other (scaffoldContradictoryCycles),
// from a run's stored constraints. The cycles' constraints are indices into
// `constraints`, their pieces' fibers indices into `fibers` (filled here, the
// UUIDs in order of first appearance).
std::vector<ScaffoldCycle> scaffoldContradictoryCycles(std::span<const ScaffoldStoredConstraint> constraints,
                                                       const ScaffoldCycleOptions&, std::size_t workers,
                                                       ScaffoldCycleReport&, std::vector<std::string>& fibers);

// The strip normals a run used for one fiber (XYZ per annotated line point),
// by the run's own reference to its normals row - never a search among a
// fiber's rows. Throws std::runtime_error with the reason when the run
// references none, the row is gone, or it does not cover exactly
// `linePoints` points (the fiber was edited since).
std::vector<double> readScaffoldRunFiberNormals(const objects::StoreReader&, const std::string& runUuid,
                                                const std::string& fiberUuid, std::size_t linePoints);

// Per-fiber windings of one run, by fiber UUID.
struct ScaffoldStoredWinding {
    std::int64_t winding = 0, component = 0;
    std::optional<std::int64_t> family, normalSign;
};
std::map<std::string, ScaffoldStoredWinding> readScaffoldWindings(const objects::StoreReader&,
                                                                  const std::string& runUuid);

// The UV layout of one run: per fiber UUID its line on the unrolled sheet
// (ascending arcs along the fiber from its line start, and U, V in voxels at
// each), and the width of every winding by the run's winding number. Empty
// for a run that solved none.
struct ScaffoldStoredUv {
    struct Line {
        std::vector<double> arc, u, v;
        bool operator==(const Line&) const = default;
    };
    std::map<std::string, Line> lines;
    std::map<std::int64_t, double> widths;
    [[nodiscard]] bool empty() const { return lines.empty(); }
};
ScaffoldStoredUv readScaffoldUv(const objects::StoreReader&, const std::string& runUuid);

} // namespace vc::fiber_graph
