#pragma once
// Integer winding assignment for a loaded scaffold, and the residual analysis
// the approval workflow ranks by.
//
// Every constraint asserts an integer winding step between two fibers at two
// anchor positions. The whole-fiber step adds the seam and connector
// transport, exactly as the automatic measured constraints do:
//
//     target = step + connector(x_a, x_b) - turns_b(arc_b) + turns_a(arc_a)
//
// The solve minimizes sum_e weight_e * |k_b - k_a - target_e| exactly, as a
// capacitated minimum-cost circulation (LEMON), one connected component at a
// time with its own gauge (minimum winding 0). a sign constraint enters the
// same sum with a one-sided term: weight_e * max(0, target_e - (k_b - k_a))
// for "at least", and the mirror for "at most".
//
// A violated constraint alone does not say which annotation is wrong: the
// winding is overdetermined only along cycles. For each violated constraint
// the analysis therefore finds the shortest cycle through it over satisfied
// constraints, the fiber stretches ("pieces") that cycle runs along, and how
// many edge-disjoint alternatives exist. That is what the approval dock
// orders by: smallest cycle first, then cost.
#include "vc/fiber_graph/CrossingPlanes.hpp"
#include "vc/fiber_graph/ScaffoldGraph.hpp"
#include "vc/fiber_graph/ScaffoldRunMonitor.hpp"
#include "vc_object_store/geometry/FiberWindingFlow.hpp"

#include <array>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace vc::fiber_graph {

// Aggregated L1 arc as the flow solver takes it (a < b). `side` 0 is an
// equation; +1 a lower bound (k_b - k_a at least the target), -1 an upper
// bound, each costing only when violated (geometry::windingArcResidual).
struct WindingArc {
    std::int64_t a = 0, b = 0, target = 0;
    double weight = 0;
    int side = 0;
};

// The arcs of `nodes` nodes a solve can place relative to each other: two-sided arcs join their nodes, and a
// group tied to the others only by one-sided (sign) arcs joins them when it is bounded from both sides; bounded
// from one side only it stays a component of its own. The one-sided arcs between components are left out and
// counted in `detached`.
std::vector<WindingArc> placeableWindingArcs(std::size_t nodes, const std::vector<WindingArc>& arcs, std::size_t& detached);

// Perpendicular and Parallel: one encounter of two fibers, the geometry's own
// verdict - a measured crossing with its rounded winding separation, or an
// annotation link refined onto the same encounter (`ScaffoldConstraint::link`
// names the source; the link's step replaces the measurement). Enclosure: the
// exact H->V step the signed order of a pair's perpendicular crossings bounds
// from both sides (ScaffoldConstraints.hpp). SignAtLeast and SignAtMost:
// the bound one signed perpendicular crossing alone states - the step
// k_b - k_a is at least, or at most, the target. a sign constraint costs
// only when the solve breaks the bound; it is not an equation.
// Continuation: two neighbouring parts of one fiber lie on the same winding
// (`a` and `b` are that fiber, the two arcs the place where it may break).
enum class ScaffoldConstraintKind : int {
    Perpendicular = 1, Parallel = 2, Enclosure = 3, SignAtLeast = 4, SignAtMost = 5, Continuation = 6
};
inline constexpr std::size_t kScaffoldConstraintKinds = 7;

const char* scaffoldConstraintKindName(ScaffoldConstraintKind);
// 0 for an equation, +1 for SignAtLeast, -1 for SignAtMost.
int scaffoldConstraintSide(ScaffoldConstraintKind);

// One asserted winding relation, before aggregation, with the anchors it was
// asserted at: the residual analysis needs them to name the pieces a cycle
// runs along.
struct ScaffoldConstraint {
    ScaffoldConstraintKind kind = ScaffoldConstraintKind::Perpendicular;
    // The source: an index into ScaffoldGraph::links for a map link (manual
    // or automatic), -1 for a relation the extraction found itself.
    std::int64_t link = -1;
    std::int64_t a = 0, b = 0;      // fiber indices, a < b
    double arcA = 0, arcB = 0;      // anchor arc lengths on a and b
    std::int64_t step = 0;          // the anchor-level assertion (0, or +-1 adjacent)
    std::int64_t target = 0;        // the whole-fiber step
    double weight = 0;
    // The crossing a measured constraint came from (an index into the event
    // list it was assembled from), -1 for a manual link.
    std::int64_t event = -1;
    // The measured separation in turns; NaN for a manual link and for a
    // relation no sampler measured.
    double windingDistance = std::numeric_limits<double>::quiet_NaN();
};

struct ScaffoldLinkArcOptions {
    // Off solves on the measured constraints alone: the annotation's links
    // assert nothing, which is a run against the crossings only. Empty
    // approval states remain an error, so a misconfigured state list cannot
    // silently become a linkless run.
    bool useLinks = true;
    // Record approval states to use. A pending link is an annotator's link
    // nobody reviewed yet, and most of a scaffold's links are: it counts.
    std::vector<std::string> approvalStates{"approved", "pending"};
    bool includeAuto = false;
    // Use the manual (not automatic) links; off with includeAuto: the automatic links alone.
    bool includeManual = true;
    // Anchors farther than this from their fiber polyline fail the run: a
    // coordinate-frame guard, not a tolerance to widen silently.
    double maxAnchorDistance = 5.0;
    // A manual link is the annotator's statement: it outweighs a measured
    // crossing (equation at most 1, sign 3).
    double weight = 100.0;
    // A link is refined onto the encounter of its two fibers with the
    // crossing extraction's own refinement and acceptance rules (angle
    // tolerance, fiber support on both sides), seeded at its anchors. A manual
    // link without such an encounter is taken where it was placed; an
    // automatic one asserts nothing. This is the farthest the two refined
    // points may lie apart, in voxels.
    double refineMaximumDistance = 512.0;
    // A measured relation of two parallel fibers within this arc distance of
    // a refined link of the pair, on both fibers, is the same encounter: the
    // link is kept and the measured relation is dropped. (Crossings of
    // perpendicular fibers go by ScaffoldEncounterOptions.)
    double deduplicateArc = 64.0;
};

// One encounter, one relation. Two perpendicular fibers of one sheet lie a
// sheet apart and bend to pass each other, so the closest approach in space
// ties at several places: the extraction finds the encounter more than once,
// and a link's refinement may settle on yet another of them.
struct ScaffoldEncounterOptions {
    // Off keeps every crossing found and drops only a measured crossing
    // within `ScaffoldLinkArcOptions::deduplicateArc` of a link.
    bool merge = true;
    // Crossings of one fiber pair within this arc distance of each other on
    // both fibers - chained - are one encounter, in voxels.
    double arc = 500.0;
    // An encounter found more than once is located again from each of its
    // crossings by a plane per fiber (CrossingPlanes.hpp); they agree when
    // all arrive within this many voxels of each other on both fibers.
    double agreement = 5.0;
    CrossingPlaneOptions planes;
};

struct ScaffoldEncounterReport {
    // Encounters found more than once; those whose crossings agreed on one
    // place; those that did not.
    std::int64_t repeated = 0, agreed = 0, ambiguous = 0;
    // Measured crossings dropped because another measured crossing of their
    // encounter stands for it (those dropped for a link are in the link
    // report).
    std::int64_t droppedCrossings = 0;
    // The farthest a kept relation's anchors were moved, in voxels.
    double maxShift = 0;
    // The encounters that did not agree: the fibers and the arcs of every
    // crossing found, and whether a link is among them (the link then stands
    // where its refinement put it and the measured crossings are dropped;
    // without a link every crossing is kept).
    struct Ambiguous {
        std::int64_t a = 0, b = 0;
        std::vector<double> arcA, arcB;
        bool link = false;
    };
    std::vector<Ambiguous> ambiguousEncounters;
};

struct ScaffoldLinkReport {
    std::int64_t links = 0, used = 0, ordinary = 0, adjacent = 0, skippedApprovalState = 0, skippedAutomatic = 0, skippedManual = 0,
                 skippedEndpoint = 0, skippedSelfLink = 0, skippedAdjacentSameFamily = 0, skippedMissingAnchor = 0,
                 skippedUntagged = 0;
    double maxAnchorDistance = 0;
    // Manual links the refinement found no encounter for, used at their own
    // anchors (among `used`).
    std::int64_t asPlaced = 0;
    // Automatic links the refinement rejected, by the rule that rejected them: the two
    // fibers do not meet at the angle their families state (or at no clear
    // angle), a fiber ends too close to the encounter to certify it, the
    // refined points lie farther apart than the limit, or another
    // consistency check of the extraction.
    std::int64_t skippedAngle = 0, skippedEndSupport = 0, skippedDistance = 0, skippedConsistency = 0;
    // Links with an anchor on a tail (past the fiber's first or last control
    // point), and links whose anchor or refined point lies on a gap span or
    // too close to one: neither is fiber, so the link asserts nothing.
    std::int64_t skippedTail = 0, skippedGap = 0;
    // The largest arc distance a refinement moved an anchor, in voxels.
    double maxRefinementShift = 0;
    // Measured relations dropped because a refined link states the same
    // encounter, and the links that had one.
    std::int64_t deduplicatedCrossings = 0, linksWithCrossing = 0;
};

// W_b - W_a asserted by an adjacent link, or nullopt when the pair is not one
// H and one V (an annotation error that constrains nothing).
std::optional<std::int64_t> adjacentStep(ScaffoldFamily a, ScaffoldFamily b);

// The map-link constraints of a scaffold, each refined onto the encounter of
// its two fibers; a link the refinement rejects asserts nothing and is
// counted. Throws std::invalid_argument when an anchor lies farther than
// `maxAnchorDistance` from its polyline.
std::vector<ScaffoldConstraint> scaffoldLinkConstraints(const ScaffoldGraph&, const ScaffoldGeometry&,
                                                        const ScaffoldLinkArcOptions&, ScaffoldLinkReport&);

// One fiber's polyline as the plane crossing reads it.
CrossingPlaneLine scaffoldCrossingLine(const ScaffoldGraph&, const ScaffoldGeometry&, std::size_t fiber);

// Sum the weights of identical (a, b, target) relations.
std::vector<WindingArc> aggregateWindingArcs(std::vector<WindingArc>);

// One fiber stretch a cycle runs along: the fiber between the two constraints
// that enter and leave it.
struct ScaffoldPiece {
    std::int64_t fiber = 0;
    double arcFrom = 0, arcTo = 0;
    // The constraints bounding the stretch (indices into
    // ScaffoldSolveResult::constraints).
    std::int64_t constraintFrom = -1, constraintTo = -1;
    // The controls bracketing [arcFrom, arcTo] outward: the stretch covers
    // the spans [controlFrom, controlTo - 1], and a piece opened between
    // these two controls contains it. -1 for a fiber without controls.
    std::int64_t controlFrom = -1, controlTo = -1;
    double length() const { return std::abs(arcTo - arcFrom); }
};

// Fill a piece's controlFrom / controlTo from its arcs.
void scaffoldPieceControls(const ScaffoldGraph&, const ScaffoldGeometry&, ScaffoldPiece&);

// The fiber stretches a cycle runs along, in cycle order: the cycle is the
// constraint `closing` from its fiber a to its fiber b, and `path` the
// constraints that lead from a back to b. The control ranges are left unset
// (scaffoldPieceControls).
std::vector<ScaffoldPiece> scaffoldCyclePieces(std::span<const ScaffoldConstraint> constraints, std::int64_t closing,
                                               std::span<const std::int64_t> path);

// Cycles whose relations contradict each other, whatever a solve makes of
// them: an analysis of a solve's relations, run after it. The relations read
// are the ones stated at a crossing itself:
//   - a sign constraint: the step is at least, or at most, its target;
//   - a direct neighbour: a measured separation below
//     `directMaximumDistance`, whose step is its target (the same winding or
//     the next one, by which fiber lies outside);
//   - a map link (the same statement, made by an annotator).
// Measured separations of fibers farther apart are left out.
//
// Around a cycle the steps add up to zero. Each relation bounds its step from
// below in one direction (an equation in both), so a cycle is contradictory
// when the bounds along it add up to more than zero: by that many windings,
// its `violation`.
//
// What the search optimizes is where a look settles the most: the cost the
// solve pays along the whole cycle - every relation of it the solve broke and
// every continuation link it broke on the cycle's stretches - per voxel of
// those stretches. Every contradictory cycle holds a relation the solve
// broke; for each of those the search walks every cycle through it of at most
// `maxHops` relations that passes no fiber and no crossing twice, and keeps
// the contradictory one with the highest such density. The relations of one
// crossing (its sign and its separation) say nothing about each other, and
// cycles through the same crossings are one.
// Which cycles the search lists.
enum class ScaffoldCycleGoal {
    // The contradictory cycles of all the relations read.
    Contradictory,
    // Cycles of relations that state one winding: equations whose step at the
    // anchors is zero and bounds that admit a step of zero. Such a cycle
    // cannot contradict itself, so every one the solve pays on is listed: a
    // flat patch the solve could not keep flat.
    StatedFlat,
    // Contradictory cycles the solve laid flat: across each of their
    // relations the solve's windings at the two anchors are the same. (A
    // stretch of fiber between two of them is not checked for going around.)
    SolvedFlat,
};

struct ScaffoldCycleOptions {
    ScaffoldCycleGoal goal = ScaffoldCycleGoal::Contradictory;
    // Every cycle up to this many relations is walked: on a scaffold of
    // some hundred fibers 6 takes about a second, 8 does not finish.
    std::int64_t maxHops = 6;
    double directMaximumDistance = 1.0; // turns
    bool links = true;
    // Every relation counts as this many voxels of cycle beside its
    // stretches: a contradiction between two relations at one place has a
    // finite density, and of two cycles of equal stretch the one with fewer
    // relations is the denser.
    double relationLength = 100.0;
    // Relations one search may try before it gives up and keeps the best
    // cycle it has (counted in the report).
    std::int64_t maxSteps = 20'000'000;
};

struct ScaffoldCycle {
    // In cycle order: pieces[i] is the fiber stretch between constraints[i]
    // and the next one (the last piece closes to constraints[0]).
    std::vector<std::int64_t> constraints;
    std::vector<ScaffoldPiece> pieces;
    std::int64_t violation = 0;
    // The smallest weight among its relations and the continuation links on
    // its stretches, and violation * weight: the least any solve pays for it.
    double weight = 0, cost = 0;
    // What the solve pays on its relations and on those continuation links.
    double solvedCost = 0;
    double length = 0; // of its stretches, voxels
    // solvedCost per voxel of the stretches and the relations' own length
    // (ScaffoldCycleOptions::relationLength): what the search maximized.
    double density = 0;
};

struct ScaffoldCycleReport {
    // Relations the search read, by what they are.
    std::int64_t signs = 0, direct = 0, links = 0;
    // Broken relations a cycle was searched from, and the cycles kept.
    std::int64_t searched = 0, cycles = 0;
    // Searches that gave up at ScaffoldCycleOptions::maxSteps.
    std::int64_t truncated = 0;
    double seconds = 0;
};

// Whether the cycle search reads a constraint at all (its goal may leave out
// more of them).
bool scaffoldCycleRelation(const ScaffoldConstraint&, const ScaffoldCycleOptions&);

// `constraints` name fibers, the continuation links among them (a == b, arcB
// the place the fiber may break). `nodeA` / `nodeB`: the solve's part each
// end lies on; the parts a continuation link ties together are one node of
// a cycle, so only broken geometry separates a fiber. `windingA` /
// `windingB`: the winding the solve gave those parts. Highest density first,
// ties by fewer relations and shorter stretches.
std::vector<ScaffoldCycle> scaffoldContradictoryCycles(std::span<const ScaffoldConstraint> constraints,
                                                       std::span<const std::int64_t> nodeA,
                                                       std::span<const std::int64_t> nodeB, std::size_t nodes,
                                                       std::span<const std::int64_t> windingA,
                                                       std::span<const std::int64_t> windingB,
                                                       const ScaffoldCycleOptions&, std::size_t workers,
                                                       ScaffoldCycleReport&);
struct ScaffoldSolveResult;
// The cycles of a solve as it stands in memory.
std::vector<ScaffoldCycle> scaffoldContradictoryCycles(const ScaffoldSolveResult&, const ScaffoldCycleOptions&,
                                                       std::size_t workers, ScaffoldCycleReport&);

struct ScaffoldResidual {
    std::int64_t constraint = 0;
    double residual = 0; // |k_b - k_a - target| in windings; for a sign constraint, how far past its bound
    double cost = 0;     // weight * residual
    // Hops of the shortest cycle through this constraint over satisfied
    // constraints, -1 when the two fibers are not otherwise connected (the
    // violation is then not localized by any cycle).
    std::int64_t cycleHops = -1;
    double cyclePieceLength = 0;
    // Edge-disjoint alternative paths found, up to the option's cap.
    std::int64_t redundancy = 0;
    // cost / cycleHops: the per-hop suspicion the dock can order by.
    double joint = 0;
    std::vector<ScaffoldPiece> pieces;
};

struct ScaffoldPieceScore {
    ScaffoldPiece piece;
    // Sum over the violated constraints whose shortest cycle runs along this
    // piece of their cost, split by 1/length over equally short cycles.
    double score = 0;
    std::int64_t cycleHops = -1;
    std::int64_t constraints = 0;
};

// A fiber is not one node of the solve: it may break where nobody approved it.
// It is cut at the ends of its approved stretches (an approved stretch is one
// node, never cut) and, in the fiber between them, about every `intervalVx`,
// each of those cuts moved to the middle between the two constraints around
// it. Every cut is a continuation link: the two parts lie on the same winding,
// at `weight`. Broken geometry cuts a fiber without a link, as before.
struct ScaffoldContinuationOptions {
    bool enabled = true;
    double weight = 10.0;
    double intervalVx = 2000.0;
};

// Approved ranges of one fiber as the stretches use them: sorted, ranges that
// overlap by more than a voxel are one, ranges that only touch stay two.
std::vector<std::pair<double, double>> scaffoldMergeApprovedRanges(std::vector<std::pair<double, double>>);
// The arc ranges of a loaded fiber approved for geometry or for normals, merged.
std::vector<std::pair<double, double>> scaffoldApprovedArcRanges(const ScaffoldGraph&, const ScaffoldGeometry&,
                                                                 std::size_t fiber);
// Where one fiber's continuation links lie, ascending: the ends of its
// approved ranges and the regular cuts between them. `hardCuts` are the arcs
// broken geometry splits it at, `anchors` the arcs its constraints are
// anchored at (ascending).
std::vector<double> scaffoldContinuationArcs(double length, std::span<const double> hardCuts,
                                             std::span<const std::pair<double, double>> approved,
                                             std::span<const double> anchors, double intervalVx);

struct ScaffoldSolveOptions {
    ScaffoldLinkArcOptions links;
    ScaffoldEncounterOptions encounters;
    geometry::WindingFlowOptions flow;
    ScaffoldContinuationOptions continuation;
    // Cap on the edge-disjoint alternative paths counted per violated
    // constraint.
    std::int64_t maxAlternativePaths = 4;
    std::size_t workers = 1;
    // Optional progress and cancellation (ScaffoldRunMonitor.hpp): the solve
    // stops between components and between the cycle searches of the
    // residual analysis.
    ScaffoldRunMonitor* monitor = nullptr;
};

struct ScaffoldSolveResult {
    std::vector<ScaffoldConstraint> constraints;
    // Constraints per kind, indexed by ScaffoldConstraintKind (map links
    // included), and how many of them came from a map link.
    std::array<std::int64_t, kScaffoldConstraintKinds> constraintsByKind{};
    std::int64_t linkConstraints = 0;
    std::vector<WindingArc> arcs; // aggregated, as solved
    std::vector<std::int64_t> winding, component; // per fiber; unconstrained fibers get their own component
    std::int64_t components = 0, isolatedFibers = 0;
    // One-sided (sign) arcs left out between components: a group tied to the others only by sign constraints
    // from one side is not placed by them and solves as a component of its own (placeableArcs).
    std::size_t detachedSignArcs = 0;
    // A fiber is solved as its parts: the stretches of arc between its
    // broken geometry and its continuation links, each with a winding of its
    // own. `winding` and `component` hold the longest part; the parts of
    // every fiber that has more than one are listed here. Components and
    // isolated fibers count parts.
    struct Part {
        std::int64_t fiber = 0;
        double arcFrom = 0, arcTo = 0;
        std::int64_t winding = 0, component = 0;
        bool main = false;
        // A continuation link ties this part to the one before it.
        bool continues = false;
    };
    std::vector<Part> parts;
    // Fibers broken geometry splits, continuation links, and those of them
    // the solve broke.
    std::int64_t splitFibers = 0, continuationLinks = 0, brokenContinuations = 0;
    std::vector<ScaffoldResidual> residuals; // violated constraints, worst cost first
    std::vector<ScaffoldPieceScore> pieces;  // highest score first
    // Per constraint: what the solve left of it, in windings (0: satisfied),
    // the node of each of its two ends among the solve's parts, and the
    // winding the solve gave each of those nodes.
    std::vector<double> constraintResidual;
    std::vector<std::int64_t> constraintNodeA, constraintNodeB, constraintWindingA, constraintWindingB;
    std::int64_t nodes = 0;
    double objective = 0, maxResidual = 0;
    std::int64_t violatedConstraints = 0, violatedArcs = 0;
    geometry::WindingFlowQuantization quantization;
    double seconds = 0;
    ScaffoldLinkReport linkReport;
    ScaffoldEncounterReport encounterReport;
};

// Throws std::runtime_error when the library was built without LEMON.
// `measured` holds the constraints of the measured crossings
// (ScaffoldConstraints.hpp), which the solve treats exactly like the links:
// same aggregation, same residual analysis. Nothing is held rigid: an
// approval makes a constraint heavier, never exact.
ScaffoldSolveResult solveScaffoldWinding(const ScaffoldGraph&, const ScaffoldGeometry&,
                                         const ScaffoldSolveOptions& = {},
                                         std::span<const ScaffoldConstraint> measured = {});

} // namespace vc::fiber_graph
