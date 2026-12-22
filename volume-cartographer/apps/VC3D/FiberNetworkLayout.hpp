#pragma once

#include <QPointF>
#include <QString>

#include <opencv2/core/matx.hpp>

#include <cstdint>
#include <algorithm>
#include <map>
#include <set>
#include <tuple>
#include <string>
#include <utility>
#include <functional>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "FiberWindingSolver.hpp"

// Extrinsic unroll of manually linked H/V fiber networks about the scroll
// umbilicus, ported from the fiber_network_unroll.py review script.
//
//     x = unwrapped angle about the umbilicus * the network's median radius
//     y = z
//
// Everything here is in voxels of the frame the fibers are annotated in, input
// and output alike: the layout never learns the voxel size and so cannot get it
// wrong. Turning a voxel count into a physical length is the caller's business,
// and only when it actually knows the voxel size. The tuning lengths in
// LayoutParams are voxels too; their defaults are documented below.
//
// Each fiber's unwrapped angle carries its own arbitrary multiple of 2*pi, so
// the offsets are made mutually consistent by walking the link graph and
// snapping each fiber to the nearest whole turn of an already-placed
// neighbour (best-agreeing link first). Crossings then coincide and loops
// close by construction: there is no solver and no accumulated drift. A link
// whose endpoints still disagree by a large fraction of a turn afterwards was
// annotated on the wrong winding and is reported as suspect.
namespace vc3d::fiber_map
{

struct InputLink {
    int controlPointIndex = -1;
    uint64_t branchFiberId = 0;
    int branchControlPointIndex = -1;
    // The annotation keeps this in sync on both reciprocal refs; the layout
    // ORs the two sides on dedup anyway.
    bool pending = false;
    // The endpoints are one winding apart, the V fiber's inside the H
    // fiber's (FiberBranchRef::adjacent). The solver gets the one-turn
    // offset instead of an equality. A pair that is not one H and one V has
    // no inside: such a link is an annotation error (PlacedLink::
    // adjacentUnpaired), reported suspect and given no constraint. ORed on
    // dedup like pending.
    bool adjacent = false;
    // An unreviewed automatic link (FiberBranchRef::autoLink). ORed on dedup
    // under `pending && !adjacent`.
    bool autoLink = false;
    // The store edge this link is, when it has one: how a saved solve names
    // the relation it did or did not satisfy (FollowedSolve). Last so the
    // positional initialisers of the existing callers keep their meaning.
    std::string edgeUuid;
};

struct InputFiber {
    uint64_t id = 0;
    // Stable identity, carried through so callers can act on a placed fiber
    // after the runtime ids have been reassigned.
    std::string fileName;
    // The store's identity of this geometry: the object, its version, and
    // the frame it was read in. When stated, this IS the fiber's cache
    // identity - the store versions its objects, so nothing is hashed. Only
    // a fiber that was never stored (version 0) is identified by its content.
    std::string uuid;
    std::int64_t version = 0;
    std::string frame;
    QString label;
    char hvTag = '?';
    std::vector<cv::Vec3d> controlPoints;
    std::vector<cv::Vec3d> linePoints;
    // Per control-point-span "was fiber-model traced"; anything else is only
    // an interpolation. Empty or mismatched renders as a single traced run.
    std::vector<bool> tracedSegments;
    // Per control point: tagged kollesis_termination. Read at solve time
    // (a V fiber linked to two tagged H fibers is on a kollesis), never by
    // the cached detection, so it is not part of the cache keys; empty or
    // mismatched means no tags.
    std::vector<bool> kollesisTerminations;
    // Per control point: tagged break (the points get a dotted rim). Display
    // only; read when the placed fiber is built from the fresh input, so not
    // part of the cache keys. Empty or mismatched means no tags.
    std::vector<bool> breaks;
    // Per control-point span: the span descriptor carries the gap span tag
    // (drawn as a dotted amber run). Display only, same rules; empty or
    // mismatched means no gaps.
    std::vector<bool> gapSegments;
    // Per control-point span: the damaged span tag (alternating amber and
    // red dashes). Display only, same rules.
    std::vector<bool> damagedSegments;
    // Raw directed refs; the layout dedupes reciprocal pairs.
    std::vector<InputLink> links;
};

// Every length here is in voxels. The defaults are what these lengths' physical
// intents come to at 2.4 µm/voxel (the resolution of the open-data scrolls), and
// they exist for the one case in which no better answer exists: a project whose
// voxel size is unknown. A caller that knows the voxel size is expected to
// convert each physical intent itself, which reproduces the geometry these
// numbers were chosen for at any resolution. The intent is named in each
// comment; the number after it is that intent at 2.4 µm.
struct LayoutParams {
    int minFibers = 3;
    int maxNetworks = 3;
    double suspectTurns = 0.25;
    // Gaussian arclength sigma for de-bumping the drawn fibers; 0 disables
    // smoothing. Intent: 1.2 mm.
    double smoothVx = 500.0;
    // Uniform arclength resampling step of the drawn geometry. Intent: 0.025 cm.
    double resampleStepVx = 104.0;
    // Minimum padding around a network: room for a few rows of label chips.
    // Intent: 2.2 cm across, 1.6 cm up.
    double minPadXVx = 9167.0;
    double minPadYVx = 6667.0;
    // Grid the panel starts snap to, which is also the winding-label interval.
    // Intent: 5 cm.
    double panelTickVx = 20833.0;
    // Smallest gap left between two panels. Intent: 1 cm.
    double minGapVx = 4167.0;
};

// One styling run of a fiber, in voxels with +y = +z. Exactly one of the
// three styles applies: gap (both endpoint controls tagged break) outranks
// traced / interpolated. The points carry the layout's own geometry, with the
// one-sample overlap past each bounding control that lets neighbouring runs
// join visually; the gap heat map seeds from these, so they are the same
// whether or not any break is tagged. Drawing a gap exactly is the drawer's
// job: see displayRunPoints.
struct Run {
    bool traced = true;
    bool gap = false;
    // The damaged span tag; never together with gap (the gap wins).
    bool damaged = false;
    // The controls (indices into PlacedFiber::controlPoints) bounding the
    // run's spans; -1 when the run is the whole fiber without span flags.
    int firstControl = -1;
    int lastControl = -1;
    std::vector<QPointF> points;
    // Parallel to points: each drawn sample's raw unrolled arclength (the
    // parameterisation buildFiberGeometry resampled on; see
    // unrolledLineArclengths), so a point on the drawn curve can be mapped
    // back to a position on the fiber's source line points.
    std::vector<double> arclengths;
    // Original annotation-frame positions at the same arclength samples.
    // Display-only, never used by the winding/layout solve.
    std::vector<cv::Vec3d> worldPoints;
};

// One fiber of a run's UV layout: ascending arcs along the fiber, in voxels
// from the start of its annotated line, and the position on the unrolled
// sheet at each (U along the sheet, V the height, both voxels). The fiber is
// straight between two of them and carries on straight past the ends.
struct UvLine {
    std::vector<double> arc, u, v;
    [[nodiscard]] bool empty() const { return arc.empty(); }
    bool operator==(const UvLine&) const = default;
};

struct PlacedFiber {
    uint64_t id = 0;
    std::string fileName;
    QString label;
    char hvTag = '?';
    std::vector<Run> runs;
    // Control-point positions read off the smoothed geometry, so they land
    // exactly on the drawn curve.
    std::vector<QPointF> controlPoints;
    // Parallel to controlPoints: the point carries the kollesis_termination
    // tag (copied from the input; always sized to controlPoints).
    std::vector<bool> kollesisTerminations;
    // Parallel to controlPoints: the point carries the break tag (same rule).
    std::vector<bool> breaks;
    // Parallel to controlPoints: each control's raw unrolled arclength (what
    // controlPoints were read off the curve at).
    std::vector<double> controlArclength;
    // The unroll this fiber was drawn with (x = (thetaScale * theta +
    // offsetRad) * rRef), kept so unrolledLineArclengths can reproduce the
    // raw arclength of its source line points exactly.
    double thetaScale = 1.0;
    double offsetRad = 0.0;
    // Drawn from a run's UV layout instead (FollowedSolve::uvLines): the
    // layout's line of this fiber, and the source line point its arcs count
    // from. Empty for a fiber drawn by the unroll above.
    UvLine uvLine;
    std::size_t uvLineStart = 0;
    std::vector<cv::Vec3d> controlWorldPoints;
};

// The points to DRAW for fiber.runs[runIndex]: the run's own points, except
// that a gap or damaged run, and any run next to one, ends exactly at the
// shared control's position on the curve instead of one sample past it, so
// the dashes cover their span and nothing else and no solid stroke runs on
// underneath them. Runs away from every gap or damaged span are unchanged.
[[nodiscard]] std::vector<QPointF> displayRunPoints(const PlacedFiber& fiber,
                                                    std::size_t runIndex);
[[nodiscard]] std::vector<cv::Vec3d> displayRunWorldPoints(const PlacedFiber& fiber,
                                                        std::size_t runIndex);

struct PlacedLink {
    uint64_t fiberA = 0;
    int cpA = -1;
    uint64_t fiberB = 0;
    int cpB = -1;
    QPointF a;
    QPointF b;
    // |dTheta| / 2pi after placement.
    double turnErr = 0.0;
    bool suspect = false;
    // True when either input ref of the deduped pair still awaits review.
    bool pending = false;
    // An adjacent-winding link (InputLink::adjacent): turnErr is measured
    // against the one-turn offset, and the map draws the endpoints as
    // triangles.
    bool adjacent = false;
    // An adjacent link between fibers that are not one H and one V: the
    // error the map flags for it (always suspect; it constrained nothing).
    bool adjacentUnpaired = false;
    // The pair's two refs state different kinds (one adjacent, one explicitly
    // ordinary): the annotation is inconsistent between the two files. Always
    // suspect, constrains nothing; the sync merge arbitrates.
    bool adjacentDisagrees = false;
    // An unreviewed automatic link (InputLink::autoLink, ORed on dedup):
    // drawn with dashed endpoint markers in the pending colours.
    bool autoLink = false;
    // The followed solve did not use this link (FollowedSolve): it carries no
    // constraint in this layout and is not suspect for it.
    bool notFollowed = false;
    // The store edge, when the link has one (InputLink::edgeUuid).
    std::string edgeUuid;
};

struct WindingMark {
    double xVx = 0.0;
    int number = 0;
};

struct PlacedNetwork {
    // 0-based index into the size-sorted list of networks with >= minFibers.
    int networkIndex = 0;
    double rRefVx = 0.0;
    double x0Vx = 0.0;
    double x1Vx = 0.0;
    std::vector<PlacedFiber> fibers;
    std::vector<PlacedLink> links;
    // Continuous numbering across panels.
    std::vector<WindingMark> windings;
};

struct Result {
    // Ordered inner -> outer by median umbilicus radius, panel offsets applied.
    std::vector<PlacedNetwork> networks;
    double widthVx = 0.0;
    double yMinVx = 0.0;
    double yMaxVx = 0.0;
    // Networks with >= minFibers, before the top-N cut.
    int qualifyingNetworkCount = 0;
    int suspectLinkCount = 0;
};

// umbilicusCenters are dense volume-frame centers (x, y, z), one per z slice;
// an empty list means the network cannot be unrolled and yields an empty
// result.
//
// This per-network unroll has no winding dimension - x is angle at one
// reference radius - so every link, adjacent or not, is an angular tie here
// and InputLink::adjacent only rides through to PlacedLink (and marks an
// unpaired one suspect). The winding semantics of adjacent links live in
// buildGlobalLayout, which is what the Fiber Map draws.
[[nodiscard]] Result buildLayout(const std::vector<InputFiber>& fibers,
                                 const std::vector<cv::Vec3f>& umbilicusCenters,
                                 const LayoutParams& params);

// ---------------------------------------------------------------------------
// The global map: every fiber on one unrolled plane, each at the winding the
// solver inferred for it, x = (s*theta + 2*pi*k) * rRef, y = z. Voxels
// throughout, like buildLayout.

// Follow a saved solve rather than this build's own link evidence. The links
// that solve did not use are drawn but not followed; the ones it used and
// could not satisfy are followed by nobody and marked suspect, which is what
// the solve said about them. Both sets are store edge UUIDs; empty sets mean
// the map uses every link it has, as it always did.
struct FollowedSolve {
    std::set<std::string> unusedLinkUuids;
    std::set<std::string> violatedLinkUuids;
    // The run's own answer, by fiber id: the winding it assigned and the
    // component it gauged it in. With these the map is laid out FROM the
    // solve - every covered fiber is drawn at that winding, the fibers the
    // run did not cover are not drawn at all, and no crossing detection and
    // no winding solve run. Empty: the map solves the windings itself.
    struct Winding {
        std::int64_t turns = 0;
        std::int64_t component = -1;
        bool operator==(const Winding&) const = default;
    };
    std::map<std::uint64_t, Winding> windings;
    // The winding sense the run was solved in (+1 / -1), 0 when it stated
    // none. A map placed from the run is drawn in that sense: deciding it
    // again from the geometry would cost two trial builds and could
    // disagree with the windings being drawn.
    int chirality = 0;
    // The angle of the seam the run counted its windings from
    // (geometry::WindingSeam), which the map converts to its own angle.
    double seamAngle = 0.0;
    // The run's UV layout, when it solved one: every fiber it laid out by
    // id, and the width in voxels of every winding by the run's winding
    // number (U = 0 is the lower border of the first). With these the map
    // draws the run on the layout - x = U, y = V - instead of unrolling each
    // fiber by its angle; the fibers the layout does not cover are not drawn.
    std::map<std::uint64_t, UvLine> uvLines;
    std::map<std::int64_t, double> uvWidths;
    [[nodiscard]] bool empty() const
    {
        return unusedLinkUuids.empty() && violatedLinkUuids.empty() && windings.empty();
    }
    // Whether the solve places the fibers (rather than only marking links).
    [[nodiscard]] bool places() const { return !windings.empty(); }
    // Whether it places them by its UV layout.
    [[nodiscard]] bool placesByUv() const { return places() && !uvLines.empty(); }
};

struct GlobalLayoutParams {
    // One link-suspicion threshold: this value also overrides
    // solver.linkSuspectTurns inside buildGlobalLayout, so the confidence a
    // link solves with and the suspicion it is reported with can never
    // disagree.
    double suspectTurns = 0.25;
    // Same intents as the LayoutParams entries of the same names.
    double smoothVx = 500.0;
    double resampleStepVx = 104.0;
    double minPadXVx = 9167.0;
    double minPadYVx = 6667.0;
    winding::SolverParams solver;
    FollowedSolve followed;
    // The umbilicus' store identity (object, version, frame it was read in).
    // When stated it IS the umbilicus' cache identity; an umbilicus that was
    // never stored (version 0) is identified by its points.
    std::string umbilicusUuid;
    std::int64_t umbilicusVersion = 0;
    std::string umbilicusFrame;
    // Progress and cancellation of one build. `progress` is called as the
    // build walks its pairs and fibers; `cancelled` is asked in the same
    // places and stops the build with GlobalLayoutCancelled. Neither is part
    // of the content digest: they do not change what is built.
    std::function<void(std::string_view stage, std::int64_t done, std::int64_t total)> progress;
    std::function<bool()> cancelled;
};

// Thrown by buildGlobalLayout when `params.cancelled` returned true: the
// caller asked for the build back, and nothing was produced.
class GlobalLayoutCancelled : public std::runtime_error {
public:
    GlobalLayoutCancelled() : std::runtime_error("fiber map layout: cancelled") {}
};

// How a fiber's component got its absolute winding; mirrors the solver's
// ComponentAnchor so the UI never implies winding knowledge the solve does
// not have.
enum class GlobalAnchor { Primary, Radius, AmbiguousRadius, Unresolved };

struct GlobalFiberMeta {
    GlobalAnchor anchor = GlobalAnchor::Unresolved;
    bool linked = false;
    bool sheetDriftSuspect = false;
    // A V fiber the annotator has linked to kollesis-tagged H ends on both
    // sides: its seam encounters read as same winding or inward.
    bool onKollesis = false;
    // W range over the fiber; a multi-turn H fiber has no single winding.
    double windingLo = 0.0;
    double windingHi = 0.0;
    // Linked-network membership: fibers connected through manual links share
    // an id, numbered by network size descending (0 = largest, ties by first
    // fiber label). -1 for fibers with no valid links.
    int networkId = -1;
    // Fibers in this fiber's network (1 for unlinked fibers).
    int networkSize = 1;
};

struct GlobalPlacedFiber {
    PlacedFiber fiber;
    GlobalFiberMeta meta;
};

// Every H-vs-V crossing event the solver resolved (one per crossing of the
// two polylines, apex touches included and flagged), positioned on the drawn
// H polyline (y = +z, like every placed coordinate here), with what it read
// and what became of the representative that stood for it: the inspection
// record behind the map's markers. Ids are the runtime fiber ids of the build.
struct CrossingEvent {
    QPointF posVx;
    uint64_t hFiberId = 0;
    uint64_t vFiberId = 0;
    long long n = 0;
    winding::CrossingKind kind = winding::CrossingKind::Inside;
    winding::CrossingStatus status = winding::CrossingStatus::Used;
    double deltaR = 0.0;
    double transversality = 0.0;
    bool tangential = false;
    bool touch = false;
    // Read as a kollesis seam encounter (same winding or inward).
    bool kollesis = false;
    // ... from the solve contradiction on a certified kollesis V rather than
    // from a tag on this H fiber (see winding::Crossing::kollesisInferred).
    bool kollesisInferred = false;
    int orientation = 0;
    int mergedCount = 1;
    double confidence = 0.0;
    double violationTurns = 0.0;
    // Index into GlobalResult::crossingGroups, or -1.
    long long groupId = -1;
};

// A pair's crossings on one translate and run of V branches read together
// (see winding::CrossingGroup; vBranch is the run's first limb); members
// index GlobalResult::crossingEvents.
struct CrossingGroupRecord {
    uint64_t hFiberId = 0;
    uint64_t vFiberId = 0;
    long long n = 0;
    std::size_t vBranch = 0;
    std::vector<std::size_t> members;
    int multiplicity = 0;
    int insideCount = 0;
    int orientationSum = 0;
    int insideOrientationSum = 0;
    bool mixedSigns = false;
    bool coverageGap = false;
    bool unresolved = false;
    bool onCurtain = false;
    bool traversalCovered = false;
    // A seam encounter lies on the translate: no verdict (incomplete count).
    bool seamed = false;
    double minAbsDeltaR = 0.0;
    double meanTransversality = 0.0;
    bool hasVerdict = false;
    winding::CrossingKind verdict = winding::CrossingKind::Inside;
    double confidence = 0.0;
    winding::CrossingStatus status = winding::CrossingStatus::Used;
    double violationTurns = 0.0;
};

// A declared winding error, marked on the map: a dropped crossing the final
// map still violates, or every member of such a traversal group. Group
// members share a groupId; they are one conflict drawn at each place the
// pair met, not independent errors.
struct CrossingMark {
    QPointF posVx;
    uint64_t hFiberId = 0;
    uint64_t vFiberId = 0;
    long long n = 0;
    winding::CrossingKind kind = winding::CrossingKind::Inside;
    double deltaR = 0.0;
    double violationTurns = 0.0;
    // Index into GlobalResult::crossingEvents.
    std::size_t eventIndex = 0;
    // Index into GlobalResult::crossingGroups when the error is a group's, else -1.
    long long groupId = -1;
    bool kollesis = false;
};

// A fiber that could not be placed: no geometry, no umbilicus to unroll
// about, or geometry too degenerate to draw. Listed so "every fiber" stays
// honest.
enum class UnplacedReason {
    NoGeometry,    // no control points or no line
    NoUmbilicus,   // nothing to unroll about
    NotInSolve,    // the followed solve assigned it no winding
    NotOnUvLayout, // the followed solve's UV layout does not hold it
    NotDrawable,   // its geometry gives no finite run to draw
};

struct UnplacedFiber {
    uint64_t id = 0;
    std::string fileName;
    QString label;
    char hvTag = '?';
    UnplacedReason reason = UnplacedReason::NotDrawable;
};

// How a layout's winding sense was settled. The sense is a property of the
// scroll, not of the annotation, and a handful of fibers' geometry is a poor
// witness to it (a fiber drifting in z over a turn compares radii at
// different heights, and one one-turn fiber can tip a close vote), so unless
// the caller states it both senses are solved and the map that contradicts
// itself less is kept.
enum class ChiralityBasis {
    // The caller set SolverParams::chiralityOverride.
    Override,
    // Both senses were solved on the geometry alone (links left out); this
    // one had fewer crossing contradictions by the margin of
    // chiralityComparisonDecisive.
    Comparison,
    // Both senses were solved on the geometry alone and their crossing
    // contradictions were within that margin (or nothing was solvable);
    // the data's vote decided.
    Vote,
};

// Whether `fewer` crossing contradictions against `more` in the other sense
// is a mirrored map rather than noise. The counts are independent ones -
// dropped crossings and group conflicts, from a solve with the links left
// out - not the rings drawn for them (one group conflict rings at every
// member) and not links.
//
// A wrong sense contradicts every ordering between different turns (a V
// fiber that crosses an H fiber's first turn on one side and its second on
// the other), so it shows as a multiple of the true sense's count, not as
// a handful more; the true sense contradicts only where the sheet is not a
// spiral (folds, seams). Links stay out of the decision: a link to the wrong
// turn of an H fiber is a contradiction in the true sense and none in the
// mirror, so a few of them, or several on one fiber, would decide for the
// mirror. So the other sense must show more than twice the crossing
// contradictions, and at least three more. A map with no ordering between
// turns at all cannot be decided this way, and is not.
[[nodiscard]] inline bool chiralityComparisonDecisive(int fewer, int more)
{
    return more > 2 * fewer && more - fewer >= 3;
}

struct GlobalResult {
    // Ordered by (label, fileName, id), every placeable fiber of the input;
    // fileName before the runtime id so the order survives id reassignment
    // across package loads.
    std::vector<GlobalPlacedFiber> fibers;
    std::vector<PlacedLink> links;
    // One mark per integer winding across the padded extent.
    std::vector<WindingMark> windings;
    std::vector<CrossingMark> suspectCrossings;
    // Every crossing and every traversal group of the solve, for inspection.
    std::vector<CrossingEvent> crossingEvents;
    std::vector<CrossingGroupRecord> crossingGroups;
    std::vector<UnplacedFiber> unplaced;
    double rRefVx = 0.0;
    double x0Vx = 0.0;
    double x1Vx = 0.0;
    double yMinVx = 0.0;
    double yMaxVx = 0.0;
    // The winding sense the map is laid out in (+1: the winding grows with
    // theta = atan2(dy, dx) about the umbilicus, -1: against it) and how it
    // was settled. chiralityVote and chiralityNetVotes are what the data's
    // own vote (winding::tallyChirality) said whichever way the map went;
    // comparedChiralityErrors and rejectedChiralityErrors are the crossing
    // contradictions (dropped crossings + group conflicts, links left out:
    // the figures chiralityComparisonDecisive compared) of this sense and
    // of the other, -1 when the senses were never compared.
    int chirality = 1;
    ChiralityBasis chiralityBasis = ChiralityBasis::Vote;
    int chiralityVote = 1;
    int chiralityNetVotes = 0;
    int comparedChiralityErrors = -1;
    int rejectedChiralityErrors = -1;
    int islandCount = 0;
    int unresolvedCount = 0;
    int tieCount = 0;
    int suspectLinkCount = 0;
    // Declared winding errors: dropped constraints the final map still
    // violates. droppedCrossingCount counts individual crossings,
    // declaredGroupCount traversal groups (each one conflict);
    // traversalGroupCount is the groups that took a verdict.
    int droppedCrossingCount = 0;
    int declaredGroupCount = 0;
    int traversalGroupCount = 0;
    // Owner-segment pairs the detector could not intersect (exactly
    // parallel); their translates take no group verdict.
    int unresolvedIntersectionCount = 0;
    // Events read as kollesis seam encounters.
    int kollesisCrossingCount = 0;
    int kollesisInferredCount = 0;
    // Geometry the solver refused to learn from: angularly ill-conditioned
    // or wild segments, and tangential contacts. Nonzero values say the map
    // may be underconstrained for a reason the fibers themselves can't show.
    int gatedSegmentCount = 0;
    int tangentialCount = 0;
    // The sheet model, for distances along the sheet rather than along the
    // map: the fibers' umbilicus radius fitted as a straight line in the
    // winding coordinate, r(W) = sheetRadius0Vx + sheetPitchVx * W. That is
    // an Archimedean spiral, which a scroll is to first order, and it costs
    // one pass over samples the solve already holds. Fitted over the samples
    // of anchored, drawable fibers; when they span too little winding to fix
    // a slope, or the fit is not a sensible spiral (radius or pitch not
    // positive), the model falls back to r0 = rRefVx, pitch = 0, and sheet
    // distance degrades to the map's own arclength at rRef. See SheetModel.
    double sheetRadius0Vx = 0.0;
    double sheetPitchVx = 0.0;
    // Phase timings (milliseconds), for the rebuild's one-line profile.
    double prepMs = 0.0;
    // Of prepMs: the content hashing that keys the per-fiber cache.
    double prepHashMs = 0.0;
    double detectMs = 0.0;
    double solveMs = 0.0;
    double geometryMs = 0.0;
    // Between prep and the solve: the traces, links, networks and seam
    // evidence; and after the geometry: links, events, marks and padding.
    double tracesMs = 0.0;
    double assembleMs = 0.0;
    // Before prep (ordering, umbilicus interpolation), and the whole body up
    // to the return - what a caller measures beyond it is teardown.
    double setupMs = 0.0;
    double bodyMs = 0.0;
};

// Distance along the sheet as a function of map position. The map's x is
// theta * rRef, arclength at one reference radius, which understates the
// outer windings and overstates the inner ones; with the radius modelled as
// r(W) = radius0 + pitch * W the distance from winding 0 to winding W is the
// integral of r over the angle, 2*pi*(radius0*W + pitch*W^2/2). All voxels.
struct SheetModel {
    double rRefVx = 0.0;
    double radius0Vx = 0.0;
    double pitchVx = 0.0;
};

// Sheet distance (voxels, signed) from winding 0 to the sheet position drawn at
// scene x. Monotonic wherever the modelled radius is positive.
[[nodiscard]] double sheetDistanceVx(const SheetModel& model, double xVx);
// Inverse of sheetDistanceVx: the scene x at which the sheet distance reads
// distanceVx. NaN when no such position exists (the modelled radius would have
// to be negative there) or the model is degenerate (rRef or radius0 not
// positive).
[[nodiscard]] double sheetXForDistanceVx(const SheetModel& model, double distanceVx);
// The map x below which the modelled radius is negative and sheet distance
// has no meaning: -infinity without a pitch or for a degenerate model.
[[nodiscard]] double sheetDomainFloorXVx(const SheetModel& model);
// The Fiber Map draws its scene with x scaled by sheet distance, so that a
// centimetre of sheet is the same width on every winding: this is that
// scaling. It is sheetDistanceVx wherever the modelled radius is positive;
// below the domain floor the map's own arclength takes over at the floor's
// distance, so the mapping is monotone for every map x of the data's
// magnitude (the quadratic overflows only for |x| far beyond any volume) and
// every fiber has exactly one scene position. Identity for a degenerate
// model (rRef or radius0 not positive).
[[nodiscard]] double sheetDistanceMonotoneVx(const SheetModel& model, double xVx);
// Inverse of sheetDistanceMonotoneVx, to rounding: on the domain and on the
// continuation the round trip is exact to a few ulps; at the floor itself
// the quadratic is flat, so a distance within rounding of the floor's maps
// back to within about 1e-8 relative of the floor's x.
[[nodiscard]] double sheetXForDistanceMonotoneVx(const SheetModel& model, double distanceVx);
// The sheet model a result carries.
[[nodiscard]] SheetModel sheetModelOf(const GlobalResult& result);

// 128-bit content digest (two independent FNV-1a lanes over raw bytes).
// Collisions are the design's one stated deviation from literal exactness:
// ~2^-64 per comparison, with Full rebuild as the recovery path.
struct ContentDigest {
    uint64_t a = 0;
    uint64_t b = 0;
    bool operator==(const ContentDigest& other) const
    {
        return a == other.a && b == other.b;
    }
    bool operator!=(const ContentDigest& other) const { return !(*this == other); }
};

// Memoization for buildGlobalLayout, keyed on content digests of exactly what
// each cached artifact consumes - never on anyone's generation counters:
//
//   prep slot  (per fileName):  H(fiber geometry fields, umbilicus)
//   pair slot  (per H,V pair and winding sense):
//                               H(prepKey_H, prepKey_V, chirality,
//                                 detection params)
//
// Fiber identity across builds is the stored fileName; runtime ids are
// reassigned per load. Links are deliberately NOT part of the fiber digest:
// no cached artifact consumes them (they are re-collected fresh each build),
// so a link edit invalidates nothing here. One replaceable slot per key;
// slots for fileNames absent from the current snapshot are swept after every
// successful build, so memory is bounded by the current fiber set. Entries
// are pure key -> value memoizations, so a build that throws mid-way leaves
// only valid entries behind.
//
// The cached build is identical to an uncached one in every SEMANTIC field
// BY CONSTRUCTION: the fresh path runs the same per-pair detection function
// and the same shard assembly, so a cache hit substitutes an equal value
// into an identical computation. The phase timing fields are telemetry and
// necessarily differ; digestGlobalResult() defines the semantic field set.
class GlobalLayoutCache;

// With params.solver.chiralityOverride == 0 the winding sense is decided on
// the geometry alone: both senses are solved with the links left out, the
// one with decisively fewer crossing contradictions is taken
// (chiralityComparisonDecisive), the data's vote deciding otherwise, and
// the map is then built in that sense with the links
// (GlobalResult::chiralityBasis). That is three solves, and two detections
// with a cache (the third build finds its sense's shards there; without
// one, three); a caller that knows the scroll's sense (the open-data
// catalog states it, see OpenDataVolumeOrientation.hpp) sets the override
// and pays for one of each.
[[nodiscard]] GlobalResult buildGlobalLayout(
    const std::vector<InputFiber>& fibers,
    const std::vector<cv::Vec3f>& umbilicusCenters,
    const GlobalLayoutParams& params,
    GlobalLayoutCache* cache = nullptr);

class GlobalLayoutCache {
public:
    void clear();

    // When a build decides the winding sense itself, the fiber counts are
    // the first sense's run's (the later runs find every preparation
    // already there) and the pair counts the kept sense's deciding run's:
    // pair shards are keyed by sense and are link-free, so each sense's
    // counts stand alone, and the run that detected for the kept map is
    // reported (the final, linked solve of that sense reuses them all).
    struct Stats {
        bool used = false;
        int fibersReused = 0;
        int fibersRecomputed = 0;
        int pairsReused = 0;
        int pairsRecomputed = 0;
    };
    [[nodiscard]] const Stats& lastStats() const { return _stats; }
    // The cached detection shards in (H file, V file, winding sense) order,
    // for tests of the contract that a cached shard is the fresh one bit for
    // bit.
    [[nodiscard]] std::vector<const winding::PairDetections*> cachedDetections() const;

private:
    friend GlobalResult buildGlobalLayout(const std::vector<InputFiber>&,
                                          const std::vector<cv::Vec3f>&,
                                          const GlobalLayoutParams&,
                                          GlobalLayoutCache*);
    struct PrepSlot {
        ContentDigest key;
        std::vector<double> thetaLine;
        std::vector<double> radius;
        std::vector<std::size_t> controlLineIndex;
    };
    struct PairSlot {
        ContentDigest key;
        winding::PairDetections detection;
    };
    std::map<std::string, PrepSlot> _prep;
    // One slot per (H file, V file, winding sense): the two senses of one
    // pair are different detections, and a build that solves both must
    // leave both behind or every later build recomputes one of them.
    std::map<std::tuple<std::string, std::string, int>, PairSlot> _pairs;
    Stats _stats;
};

// (buildGlobalLayout is declared above the cache class: cache may be nullptr
// for today's uncached behavior, and duplicate fileNames in the input disable
// the cache for that build, logged - fileName is the slot identity and must
// be unique.)

// Digest of everything a layout was built from (fiber contents, umbilicus,
// params) and of everything it produced. Full rebuild compares the output
// digest against the last Update's when the inputs digest matches - a
// memoization bug cannot hide.
[[nodiscard]] ContentDigest digestGlobalInputs(
    const std::vector<InputFiber>& fibers,
    const std::vector<cv::Vec3f>& umbilicusCenters,
    const GlobalLayoutParams& params);
[[nodiscard]] ContentDigest digestGlobalResult(const GlobalResult& result);

// The review state of one link endpoint (a control point of a fiber), from
// EVERY link of the inputs - the layout drops links to fibers it cannot
// place, the markers must not. pending wins over approved; autoPending only
// when every pending link on the point is automatic (a human pending link
// outranks); sameHv is the same-orientation warning of the winning state
// (both tags known and equal); adjacent = any adjacent link (triangle).
struct EndpointReview {
    bool linked = false;
    bool pending = false;
    bool autoPending = false;
    bool anyAuto = false;
    bool sameHv = false;
    bool adjacent = false;
};
struct EndpointKey {
    uint64_t fiberId = 0;
    int controlIndex = -1;
    bool operator<(const EndpointKey& other) const
    {
        return fiberId != other.fiberId ? fiberId < other.fiberId
                                        : controlIndex < other.controlIndex;
    }
};
[[nodiscard]] std::map<EndpointKey, EndpointReview> aggregateEndpointReviews(
    const std::vector<InputFiber>& fibers);

// The raw unrolled arclength of a fiber's source line points - the same
// array buildFiberGeometry resamples on (bitwise: same umbilicus
// interpolation, atan2, unwrapping, unroll and cumulative sum). thetaScale,
// offsetRad and rRefVx are the fiber's PlacedFiber values and
// GlobalResult::rRefVx; umbilicusCenters are the ones the layout was built
// with. Lets a drawn point (Run::arclengths) be inverted to a source line
// position without the layout retaining per-point data.
[[nodiscard]] std::vector<double> unrolledLineArclengths(
    const std::vector<cv::Vec3d>& linePoints,
    const std::vector<cv::Vec3f>& umbilicusCenters,
    double thetaScale,
    double offsetRad,
    double rRefVx);
// The same for a placed fiber, however it was drawn: by the unroll above, or
// on a run's UV layout (PlacedFiber::uvLine).
[[nodiscard]] std::vector<double> unrolledLineArclengths(
    const std::vector<cv::Vec3d>& linePoints,
    const std::vector<cv::Vec3f>& umbilicusCenters,
    const PlacedFiber& placed,
    double rRefVx);

} // namespace vc3d::fiber_map
