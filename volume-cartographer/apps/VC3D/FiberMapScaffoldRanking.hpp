#pragma once
// What the Fiber Map's approval dock ranks, and in which order.
//
// A winding solve records, for every constraint it could not satisfy, the
// shortest cycle the violation lies on and the fiber stretches that cycle
// runs along (vc/fiber_graph, ext_fiber_graph_solve_residuals). This header
// turns those rows into the dock's two kinds of row and defines the orders it
// offers. It is deliberately free of Qt and of the store: the ordering is
// testable on its own.
#include "vc/fiber_graph/ScaffoldSolveRuns.hpp"


#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace vc3d::fiber_map
{

// One accused stretch of a fiber: the arcs it spans, the controls bracketing
// it, and the share of the violated costs it carries.
struct ScaffoldRankedPiece {
    std::string fiberUuid;
    double arcFrom = 0, arcTo = 0, score = 0;
    std::optional<std::int64_t> controlFrom, controlTo;
    // The shortest cycle any accusing constraint lies on; -1 when none does.
    std::int64_t cycleHops = -1;
    // How many violated constraints accuse this stretch.
    std::int64_t constraints = 0;
    // The numbered cycles this stretch lies on (scaffoldCycleNumbers),
    // ascending; empty when no accusing constraint had one.
    std::vector<std::int64_t> cycles;
};

// One entry per distinct stretch, summing the shares the violated constraints
// gave it, highest score first.
[[nodiscard]] std::vector<ScaffoldRankedPiece> rankScaffoldPieces(
    const std::vector<vc::fiber_graph::ScaffoldStoredResidual>& residuals);

// A number per cycle, so the dock can say which rows are about the same loop.
// A run stores a cycle as the stretches it runs along, so two residuals are
// on the same cycle when they name the same stretches; the cycles are
// numbered from 1 in the order the residuals appear (worst first), and a
// residual that no cycle localizes gets 0. Indexed by residual order.
[[nodiscard]] std::vector<std::int64_t> scaffoldCycleNumbers(
    const std::vector<vc::fiber_graph::ScaffoldStoredResidual>& residuals);

// How the approval table is ordered.
enum class ScaffoldApprovalOrder {
    // The highest cost per voxel of fiber first: where a look at a short
    // piece settles the most. A constraint's cost is spread over its cycle's
    // stretches; a segment states the densest stretch it was built from.
    Density,
    // The shortest loop first, then the shorter stretch: the most specific
    // suspects, which is where a correction is cheapest to judge.
    Cycle,
    // The most expensive violation first, ties by the shorter cycle and
    // stretch.
    Cost,
    // Cost per constraint of the cycle: an expensive violation on a short
    // loop outranks the same cost spread over a long one.
    Joint,
};

// The sort keys of one row, whether it is a violated constraint or a stretch.
struct ScaffoldApprovalRow {
    double cost = 0;
    // Constraints of the shortest cycle the row lies on; <= 0 when no cycle
    // localizes it, which sorts last under every order.
    std::int64_t cycle = -1;
    // The stretch's length, or the cycle's total stretch length for a
    // constraint (voxels).
    double length = 0;
    // Cost per voxel: a segment's densest accusation, a constraint's cost
    // over its cycle's stretch length. 0 when no length says.
    double density = 0;
};
[[nodiscard]] bool scaffoldApprovalRowBefore(const ScaffoldApprovalRow& x, const ScaffoldApprovalRow& y,
                                             ScaffoldApprovalOrder order);

// What two solves disagree about.
//
// A winding is gauged per component and per run (minimum 0), so comparing the
// stored numbers one by one would count a gauge shift - or a different
// component partition - as every fiber having moved. The comparison is
// therefore relative: fibers that are in the same component here *and* in the
// same component there move together, and the ones counted are those whose
// offset between the two runs differs from the offset most of their group
// shares. That is exactly "which fibers moved against their neighbours".
struct ScaffoldRunDiff {
    // Fibers both runs placed, and the ones only one of them did.
    std::int64_t shared = 0, onlyFirst = 0, onlySecond = 0;
    // Shared fibers that moved relative to their group, and shared fibers
    // whose normal sign differs (counted only where both runs state one).
    std::int64_t winding = 0, sign = 0;
    // The (component here, component there) groups the comparison was made
    // in, and the shared fibers whose normal sign both runs state.
    std::int64_t groups = 0, signStated = 0;
};
[[nodiscard]] ScaffoldRunDiff scaffoldRunDiff(
    const std::map<std::string, vc::fiber_graph::ScaffoldStoredWinding>& first,
    const std::map<std::string, vc::fiber_graph::ScaffoldStoredWinding>& second);

// Per fiber, which spans a current approved stretch of its approval layer
// covers, by aspect
// (0 geometry, 1 normals). Spans are indexed by their lower control point.
struct ScaffoldApprovalSpans {
    std::vector<std::int64_t> controlIds;
    std::array<std::vector<std::uint8_t>, 2> approved;
    // Arc length of each control point along the fiber's line points
    // (voxels), so an anchor arc can be mapped to the span covering it. Same
    // length as controlIds; empty for a fiber with fewer than two controls.
    std::vector<double> controlArcs;
    // The approved stretches themselves, per aspect, as arc ranges: their
    // ends are arbitrary positions of the line, not control points.
    std::array<std::vector<std::pair<double, double>>, 2> approvedArcs;
    // Arcs where broken geometry splits the fiber into parts.
    std::vector<double> splitArcs;
    // The stretches marked broken (geometry or normals), as arc ranges.
    std::vector<std::pair<double, double>> brokenArcs;
};

// The span of a fiber covering an anchor, with its approval states. `known`
// is false when the fiber's controls could not place the arc, which is not
// the same as a span that is simply unapproved.
struct ScaffoldAnchorSpan {
    bool known = false;
    std::int64_t span = -1, controlFrom = -1, controlTo = -1;
    bool geometryApproved = false, normalsApproved = false;
};

// The stretches of fiber the dock asks to be looked at for their geometry.
//
// A stretch says something to a solve only where it reaches from one
// constraint to another, so the stretches are the ones the cycles of the
// violated constraints run along: each from the constraint where the cycle
// enters the fiber to the one where it leaves it.
//   1. A violated constraint's cost is split over the stretches of its
//      shortest cycle in proportion to 1 / length. A stretch whose geometry
//      is approved from end to end takes no share - it cannot be the error -
//      so the cost gathers on what is left, and a cycle with one unapproved
//      stretch puts all of it there.
//   2. Stretches of one fiber that overlap, or lie within `joinVx` of each
//      other, are one stretch (their shares add up) while the whole stays
//      within `maxSegmentVx`: one look then covers several constraints.
//   3. Ends are constraint positions, not control points. A stretch outside
//      the fiber's control points, or on a fiber whose controls are unknown,
//      stays a row without control positions.
struct ScaffoldSegmentOptions {
    double maxSegmentVx = 2000.0;
    double joinVx = 300.0;
};

struct ScaffoldSegment {
    std::string fiberUuid;
    double arcFrom = 0, arcTo = 0;
    // The ends as control positions: 3.0 is control point 3, 3.42 is 42 % of
    // the way from it to control point 4. -1 when the stretch is not placed.
    double controlFrom = -1, controlTo = -1;
    // The summed shares of every constraint accusing the stretch, and that
    // cost per voxel of it.
    double cost = 0, density = 0;
    std::int64_t cycleHops = -1;
    std::int64_t constraints = 0;
    std::vector<std::int64_t> cycles;
    double length() const { return arcTo - arcFrom; }
};

// Where an arc lies among a fiber's control points, as a control position
// (see ScaffoldSegment); -1 without at least two control arcs. Arcs before
// the first or past the last control clamp to them.
[[nodiscard]] double scaffoldControlPosition(const std::vector<double>& controlArcs, double arc);

// The accused stretches, densest first. `fibers` gives the control arcs and
// the approved geometry of the fibers that have any.
[[nodiscard]] std::vector<ScaffoldSegment> scaffoldApprovalSegments(
    const std::vector<vc::fiber_graph::ScaffoldStoredResidual>& residuals,
    const std::map<std::string, ScaffoldApprovalSpans>& fibers, const ScaffoldSegmentOptions& options = {});

// One raw constraint of a run - what a crossing measured, a map link states,
// an enclosure bounds or a continuation link holds - with what the solve made
// of it. The solve expands a raw constraint into several constraints: a
// crossing into its sign bound and its separation, a fractional separation
// into the two whole windings around it, each with its share of the weight.
// A stored constraint names its source (ScaffoldStoredConstraint::crossing for
// a crossing or an enclosure, edgeUuid for a link), so they are one here again.
enum class ScaffoldSourceKind { Crossing, Link, Enclosure, Continuation };
struct ScaffoldSourceConstraint {
    ScaffoldSourceKind kind = ScaffoldSourceKind::Crossing;
    // The crossing (ScaffoldEvent::crossing) of a crossing or an enclosure.
    std::string crossing;
    std::string fiberA, fiberB;
    double arcA = 0, arcB = 0;
    // weight x residual summed over its constraints the solve left violated,
    // and the part of it its winding steps (not its sign bound) cost.
    double cost = 0, windingCost = 0;
    // What it states - a winding step (a separation, a link, an enclosure, a
    // continuation) and/or a sign bound - and which of them the solve broke.
    bool winding = false, sign = false;
    bool windingViolated = false, signViolated = false;
};
// Every raw constraint of a run's constraints, in the order their first
// constraint appears.
[[nodiscard]] std::vector<ScaffoldSourceConstraint> scaffoldSources(
    const std::vector<vc::fiber_graph::ScaffoldStoredConstraint>& constraints);
// The ones the solve left violated (a cost above zero).
[[nodiscard]] std::vector<ScaffoldSourceConstraint> scaffoldViolatedSources(
    const std::vector<vc::fiber_graph::ScaffoldStoredConstraint>& constraints);

// Without the crossings a reviewer has given a neighbour state
// (ext_fiber_constraint_approval, `approved` the crossings): a crossing that
// is decided asks for no look, so its cost is not counted anywhere.
[[nodiscard]] std::vector<ScaffoldSourceConstraint> scaffoldUnreviewedSources(
    std::vector<ScaffoldSourceConstraint> violated, const std::set<std::string>& approved);

// The stretches a stored run asks to be approved: what the approval dock
// lists as "violated stretches" and iterative annotation walks through
// (vc::fiber_graph::scaffoldStretches). Derived from the raw constraints the
// run left violated, its crossings and what is approved now, on the fibers
// the run solved that have at least two controls. A stretch that is done -
// its geometry approved, and its normals too where a sign bound on it is
// violated - costs nothing. Highest cost first.
struct ScaffoldListedStretch {
    std::string fiberUuid;
    // The other fiber of the stretch's worst violation; empty when that is
    // not a solved fiber.
    std::string otherUuid;
    double arcFrom = 0, arcTo = 0;
    // Summed cost of the violated constraints on it, and cost per voxel.
    double cost = 0, density = 0;
};
[[nodiscard]] std::vector<ScaffoldListedStretch> scaffoldListedStretches(
    const std::vector<ScaffoldSourceConstraint>& violated,
    const std::vector<vc::fiber_graph::ScaffoldStoredCrossing>& crossings,
    const std::map<std::string, vc::fiber_graph::ScaffoldStoredWinding>& windings,
    const std::map<std::string, ScaffoldApprovalSpans>& approvals);

// The separation of each crossing as a run solved it (turns; 0.5 is a direct
// neighbour, 1.5 one sheet over), reconstructed from the run's stored
// constraints of that crossing:
// - the step the solve realized, winding_b - winding_a of a separation
//   constraint;
// - the fractional target the measurement asserted, the lower target plus the
//   upper one's share of the two split weights;
// - the direction the step moves with the separation, the side of the
//   crossing's sign bound (at least: +1, at most: -1).
// solved = max(measured, 0.5) + side * (realized - fractional target), a
// measurement below a direct neighbour asserting one. A crossing without a
// separation constraint or a sign bound has none.
[[nodiscard]] std::map<std::string, double> scaffoldSolvedSeparations(
    const std::vector<vc::fiber_graph::ScaffoldStoredConstraint>& constraints);

// Whether a range of a fiber is approved from end to end, per aspect (0
// geometry, 1 normals), by the approved stretches of its layer.
[[nodiscard]] std::array<bool, 2> scaffoldRangeApproved(const ScaffoldApprovalSpans&, double arcFrom, double arcTo);

// Whether a raw constraint is anchored on a stretch of a fiber.
[[nodiscard]] bool scaffoldSourceOn(const ScaffoldSourceConstraint&, const std::string& fiberUuid, double arcFrom,
                                    double arcTo);


// A stretch of one fiber, as arcs of a run: what iterative annotation skips.
struct ScaffoldStretchRange {
    std::string fiberUuid;
    double arcFrom = 0, arcTo = 0;
    bool operator==(const ScaffoldStretchRange&) const = default;
};

// What a run's raw constraints add up to, per statement: how many state a
// sign bound, a winding step (crossing separation, link, enclosure) or a
// continuation link, and how many of those the solve left violated - a
// crossing a reviewer decided (`reviewed`) counts as not violated. A crossing
// states both a sign bound and a separation and counts under both. `cost` is
// the summed cost of the violated ones.
struct ScaffoldViolationCounts {
    double cost = 0;
    std::int64_t sign = 0, winding = 0, continuation = 0;
    std::int64_t signTotal = 0, windingTotal = 0, continuationTotal = 0;
};
// Over all of them, or over those anchored on `on`.
[[nodiscard]] ScaffoldViolationCounts scaffoldViolationCounts(const std::vector<ScaffoldSourceConstraint>& all,
                                                              const std::set<std::string>& reviewed,
                                                              const std::optional<ScaffoldStretchRange>& on = std::nullopt);

// What iterative annotation opens next: the listed stretch with the highest
// cost per voxel that does not overlap `skip` (same fiber, overlapping arcs),
// and the violated raw constraints on it that are marked: the most expensive
// one and every one costing at least half of it. Continuation links lie on
// the fiber itself and are never among them. nullopt when no stretch is left.
struct ScaffoldIterativePick {
    ScaffoldListedStretch stretch;
    // Most expensive first.
    std::vector<ScaffoldSourceConstraint> marked;
};
[[nodiscard]] std::optional<ScaffoldIterativePick> scaffoldIterativePick(
    const std::vector<ScaffoldListedStretch>& stretches, const std::vector<ScaffoldSourceConstraint>& violated,
    const std::optional<ScaffoldStretchRange>& skip);

// What a selected row asks the map to show: the control ranges to draw - a
// stretch, or the two pieces a constraint's anchors lie on - and the fibers
// they are on. A row always names stretches: there is no whole-fiber form of
// it. Where a row's stretch cannot be stated, `errors` says why for each one,
// and the map shows that instead of drawing anything.
struct ScaffoldHighlight {
    struct Span {
        std::string fiberUuid;
        // The control points bracketing the range, and - for a segment whose
        // ends are not on control points - the exact control positions to
        // draw between (-1: draw the bracketing range).
        std::int64_t controlFrom = -1, controlTo = -1;
        double positionFrom = -1, positionTo = -1;
    };
    std::vector<std::string> fiberUuids;
    std::vector<Span> spans;
    // The part of `spans` the row itself is about, when it is drawn within
    // something larger (a stretch or a relation of a cycle, drawn with the
    // whole cycle): what the view is brought to. Empty: all of `spans`.
    std::vector<Span> focus;
    std::vector<std::string> errors;
    // Nothing selected: the map clears its highlight.
    [[nodiscard]] bool empty() const { return fiberUuids.empty() && spans.empty() && errors.empty(); }
};

// A cycle the dock asks to open for approval as a whole: its stretches in
// the order the cycle runs, as arc ranges of the selected solve, and its
// relations as the solve states them.
struct ScaffoldCycleOpen {
    struct Stretch {
        std::string fiberUuid;
        double arcFrom = 0, arcTo = 0;
    };
    struct Relation {
        std::string fiberA, fiberB;
        double arcA = 0, arcB = 0;
        // A map link rather than a crossing of the solve.
        bool link = false;
        // The crossing it is (ScaffoldEvent::crossing); empty for a link.
        std::string crossing;
    };
    std::vector<Stretch> stretches;
    std::vector<Relation> relations;
};

} // namespace vc3d::fiber_map
