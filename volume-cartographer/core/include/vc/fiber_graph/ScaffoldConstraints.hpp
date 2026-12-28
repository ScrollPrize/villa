#pragma once
// Measured winding evidence for a scaffold: the crossings of its annotated
// fibers, the whole-fiber normal signs those crossings decide, and the integer
// winding relations they assert.
//
// The manual links of ScaffoldWindingSolve.hpp are one kind of constraint; a
// crossing of two fibers is another. Two H fibers (or two V fibers) that run
// side by side are a *parallel* relation, an H and a V fiber that cross are a
// *perpendicular* one, and the signed order of a perpendicular crossing - which
// of the two lies further out - also bounds the H->V step of the pair exactly,
// the *enclosure* relation. All three are assembled exactly as the automatic
// pipeline assembles them (vc_object_store/geometry/FiberWindingGraph.hpp:
// windingEventRelation), so a scaffold run and a traced run speak one language.
//
// The geometry comes from the scaffold's own polylines
// (extractFiberTraceConstraints with preserveInputLinesAsPieces), the normals
// from ScaffoldNormals, and the winding separation along a connector from a
// sampler the caller supplies - VC3D the package's Lasagna normal dataset, the
// CLI a dataset it opens. A relation without a measured separation is kept: it
// still witnesses an enclosure.
#include "vc/fiber_graph/ScaffoldNormals.hpp"
#include "vc/fiber_graph/ScaffoldRunMonitor.hpp"
#include "vc/fiber_graph/ScaffoldWindingSolve.hpp"
#include "vc/fiber_tracer/FiberNormalSign.hpp"
#include "vc/fiber_tracer/FiberRibbonCrossings.hpp"
#include "vc/fiber_tracer/FiberTraceConstraints.hpp"
#include "vc_object_store/geometry/FiberWindingGraph.hpp"

#include <cstdint>
#include <functional>
#include <optional>
#include <limits>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace vc::fiber_graph {

// One measured crossing of two scaffold fibers, in the fibers' own normal
// gauges (the whole-fiber signs are applied later, by the assembly).
struct ScaffoldEvent {
    // The crossing's identity (FiberScaffoldCrossingRow::crossingUuid): given
    // when the pair is extracted and kept while the cache serves the pair.
    // What a run's constraints name the crossing by.
    std::string crossing;
    std::int64_t a = 0, b = 0; // fiber indices in graph order
    double arcA = 0, arcB = 0;
    geometry::Point pointA{}, pointB{};
    geometry::Point normalA{}, normalB{};
    bool validA = false, validB = false, validConnector = false;
    // The geometry's own verdict: the two fibers run side by side.
    bool parallel = false;
    // Separation along the connector in turns; NaN when none was measured.
    double distance = std::numeric_limits<double>::quiet_NaN();
    double closestDistance = 0; // voxels between the two anchors
    // A classifier's "farther" (geometry::WindingEvent::farther): the measured separation, floored at its class.
    bool farther = false;
    double parallelScore = 0, perpendicularScore = 0;
    // What the two fibers' normal surfaces find about a perpendicular
    // crossing (vc/fiber_tracer/FiberRibbonCrossings.hpp), in the form the
    // traced volume's extraction stores with its constraints.
    std::uint8_t crossingFindings = 0;
    double crossingAlternative = 0;
};

struct ScaffoldEventOptions {
    double resampleSpacing = 32.0;
    double maximumDistance = 128.0;
    double tangentWindow = 32.0;
    // Accept crossings near a fiber's ends, which the automatic pipeline
    // certifies against the trace's own endpoint support. A hand-drawn fiber
    // ends where the annotator stopped, so relaxing it keeps the crossings
    // there; off is the automatic extraction's own mode and the one a traced
    // run compares against.
    bool relaxEndpointCertification = false;
    // Measure the winding separation of every accepted crossing. Off keeps
    // the relations with a NaN separation: enclosure evidence only.
    bool measureWindingDistances = true;
    double windingIntegrationStep = 8.0;
    // Reject a crossing whose measured separation exceeds this many turns.
    // Off by default, as in the automatic extraction: a sparse scaffold has
    // real crossings several windings apart, and a rejected one is evidence
    // thrown away rather than a bad measurement caught.
    double maximumWindingDistance = 1.5;
    bool enforceMaximumWindingDistance = false;
    // Follow every perpendicular crossing through its two fibers' normal
    // surfaces and record what is found (ScaffoldEvent::crossingFindings),
    // with the traced volume's own surface and matching parameters.
    bool crossingFindings = true;
    fiber_tracer::FiberRibbonOptions crossingSurface = [] {
        fiber_tracer::FiberRibbonOptions surface;
        surface.halfHeight = 512.0;
        surface.maxTangentCosine = 1.0;
        return surface;
    }();
    fiber_tracer::FiberCrossingFilterOptions crossingFilter;
    double crossingEncounterArcGap = 3000.0;
    // Arc spacing of the strip normals the surfaces are built from, voxels.
    double crossingSampleSpacing = 16.0;
    std::size_t workers = 0; // 0: the extractor's own default
    // Two fiber sets in one graph: the fibers [0, crossQueryPrefix) are
    // searched only against the others, never among themselves or the others
    // among themselves (the extractor's bipartite mode). Zero: every pair.
    std::size_t crossQueryPrefix = 0;
    // The normal of a fiber at an arc, replacing the ScaffoldNormals lookup:
    // for a graph whose fibers take their normals from more than one source.
    // Events extracted this way are not cached.
    std::function<std::optional<geometry::Point>(std::size_t fiber, double arc)> normalAt;
    // Optional progress and cancellation. The extraction itself is one call
    // into the tracer, so a run can be taken back before and after it, not
    // during it.
    ScaffoldRunMonitor* monitor = nullptr;
    // Reuse: a pair whose two fibers and parameters are already cached is not
    // extracted again (the search skips it), and what this run extracted is
    // written into `sink` for the caller to commit.
    const class ScaffoldCache* cache = nullptr;
    struct ScaffoldCacheSink* sink = nullptr;
};

struct ScaffoldEventReport {
    // Pairs whose crossings came from the cache, and the events they
    // contributed; pairs this run extracted and wrote back.
    std::int64_t reusedPairs = 0, reusedEvents = 0, cachedPairs = 0;
    std::int64_t lines = 0, shortLines = 0, resampledPoints = 0;
    std::int64_t events = 0, perpendicular = 0, parallel = 0;
    std::int64_t withoutNormals = 0, withDistance = 0;
    std::int64_t rejectedTangents = 0, rejectedWinding = 0, rejectedWindingCutoff = 0;
    // Crossings dropped because one of their two points lies on a gap span
    // or too close to one to be certified.
    std::int64_t rejectedGap = 0;
    // Perpendicular crossings followed through the normal surfaces, and those
    // with a finding beyond the single matching passage.
    std::int64_t crossingsAsked = 0, crossingsWithFindings = 0;
    double seconds = 0;
};

// Winding separations along connectors, in turns. Required when
// `measureWindingDistances` is set: the library substitutes no guess.
using ScaffoldWindingDistances = fiber_tracer::FiberTraceWindingDistanceBatch;

// The crossings of a scaffold. Throws std::invalid_argument when a separation
// was asked for and no sampler was given.
std::vector<ScaffoldEvent> scaffoldEvents(const ScaffoldGraph&, const ScaffoldGeometry&, const ScaffoldNormals&,
                                          const ScaffoldEventOptions&, const ScaffoldWindingDistances&,
                                          ScaffoldEventReport&);

struct ScaffoldSignOptions {
    fiber_tracer::FiberSignOptions sign;
    // Decide the gauge of the fibers no anchor fixed, from the perpendicular
    // crossings. Off leaves them at their geometry gauge, which only means
    // something when every fiber carries an anchor.
    bool solve = true;
    // Leave out the crossings the shared rule drops while no signs exist
    // (vc_object_store geometry/FiberCrossingFilter.hpp: nothing left, mixed).
    bool crossingFilter = true;
    // Optional progress and cancellation, checked before the solve starts.
    ScaffoldRunMonitor* monitor = nullptr;
};

struct ScaffoldSignResult {
    // Crossings the shared crossing rule left out of the sign solve.
    std::int64_t crossingFiltered = 0;
    // Per fiber: the multiplier that turns its gauge normal into the inward
    // one, the winding assembly's `normalSign` column.
    std::vector<std::int64_t> sign;
    // Per fiber: what decided that sign.
    std::vector<ScaffoldSignSource> source;
    fiber_tracer::FiberSignResult solve;
    std::int64_t events = 0, fixed = 0, decided = 0, flipped = 0, undecided = 0;
    // Anchored fibers whose sign the crossings would have flipped: the
    // anchors held, but the evidence disagreed with them.
    std::int64_t fixedDisagreements = 0;
    bool solved = false;
};

// The whole-fiber normal signs of a scaffold: the anchored fibers keep their
// gauge, the rest are decided by the crossings (vc/fiber_tracer/FiberNormalSign.hpp).
ScaffoldSignResult scaffoldNormalSigns(const ScaffoldGraph&, const ScaffoldNormals&, std::span<const ScaffoldEvent>,
                                       const ScaffoldSignOptions& = {});

// How a fractional measured separation becomes integer constraints. Both
// modes exist in the Python reference stage, so both are kept here.
enum class ScaffoldSeparationMode {
    // The automatic stage's rule: the two integers around the measurement,
    // weighted 1 - fraction and fraction. Faithful to the measurement, but
    // the two halves assert different windings on one pair, so one of them is
    // always violated.
    Split,
    // One constraint at the nearer integer with the event's whole weight (a
    // separation of exactly one half rounds down, the tie the split's own
    // weights make). What the scaffold workflow uses: a fractional winding
    // is not something an annotation can be edited to satisfy, and a split
    // pair would be reported as a two-constraint cycle over a zero-length
    // stretch.
    Rounded,
};

struct ScaffoldMeasuredOptions {
    // Experiment: the learned cost of a perpendicular crossing's steps
    // (vc_object_store geometry/FiberWindingGraph.hpp), stated with all its
    // terms under either separation mode.
    std::shared_ptr<const geometry::WindingStepCostTable> stepCosts;
    // Experiment: scale and offset of the measured separation per class.
    geometry::WindingDistanceCalibration calibrationVOutside, calibrationHOutside;
    bool calibrateFartherOnly = false;  // geometry::WindingConstraintOptions::calibrateFartherOnly
    // Experiment: WindingConstraintOptions::fartherApartFactor; under Split only.
    double fartherApartFactor = 1.0;
    ScaffoldSeparationMode separations = ScaffoldSeparationMode::Split;
    // Per-type weights, the names the automatic winding stage uses. A zero
    // weight omits that type's arcs; enclosures are derived from the signed
    // perpendicular events whatever the perpendicular weight is.
    double perpendicularWeight = 1.0, parallelWeight = 0.0, enclosureWeight = 0.0;
    // The local sign every signed perpendicular crossing states on its own: the
    // V fiber lies outside the H fiber there, or inside, which bounds the
    // pair's H->V step from one side (the bound an enclosure needs from both).
    // Each becomes a sign constraint of this weight, costing only when the
    // solve breaks it; zero states none. It needs no winding separation.
    // The defaults - perpendicular 1, sign 3, parallel and enclosure 0 -
    // are the scaffold workflow's.
    double signWeight = 3.0;
    // The confidence of one crossing, exactly as the sign stage weights it
    // (fiber_tracer::fiberSignEventWeight: |dot|^power of its two normal axes
    // times the winding-distance factor, min(1, 1/d^2) by default). It scales
    // the perpendicular, parallel and sign weight of that crossing, so an
    // oblique or far crossing still counts but gives way to the clean near
    // ones. An enclosure is a statement about a pair and keeps its weight.
    bool crossingConfidence = true;
    fiber_tracer::FiberSignOptions confidence{};
    // Pass every perpendicular crossing through the shared rule under the
    // solved signs before it states a constraint (the traced volume's
    // winding stage does the same with `crossing_filter`).
    bool crossingFilter = true;
    // Half a winding between an H and a V fiber of the same sheet pair, and
    // the scale the measured separations are read in.
    double perpendicularOffset = 0.5, windingScale = 1.0;
    bool enclosures = true;
};

// One perpendicular crossing of a run: what was measured and what the crossing
// states in this run.
struct ScaffoldCrossing {
    std::int64_t event = 0; // an index into the events given
    std::int64_t a = 0, b = 0;
    double arcA = 0, arcB = 0;
    // The measured separation in turns; NaN when none was measured.
    double distance = std::numeric_limits<double>::quiet_NaN();
    // The separation the measurement rounds to, in half windings: 1 a direct
    // neighbour (0.5), 3 one sheet over (1.5), and so on; 0 without a
    // measurement. Unsigned: it does not say which fiber lies outside.
    std::int64_t estimateHalves = 0;
    // The two normals state which fiber lies outside. Without it a
    // separation cannot be stated as a winding step.
    bool signKnown = false;
    // The crossing states a separation in this run (not only a sign bound).
    bool separation = false;
};

// The separation a measurement rounds to, in half windings (see
// ScaffoldCrossing::estimateHalves); 0 for no measurement.
std::int64_t scaffoldCrossingEstimateHalves(double distance, const ScaffoldMeasuredOptions&);

struct ScaffoldMeasuredReport {
    std::int64_t events = 0, used = 0, expanded = 0, withoutDistance = 0;
    // Crossings the shared crossing rule took out (ScaffoldMeasuredOptions::crossingFilter).
    std::int64_t crossingFiltered = 0;
    // Crossings whose separation was fractional: split into two constraints
    // under Split, rounded to the nearer integer under Rounded.
    std::int64_t fractional = 0;
    std::int64_t perpendicular = 0, parallel = 0;
    // sign constraints stated (ScaffoldMeasuredOptions::signWeight).
    std::int64_t signConstraints = 0;
    std::int64_t skippedInvalid = 0, skippedUntagged = 0, skippedSelf = 0, skippedFamilyMismatch = 0;
    std::int64_t enclosurePairs = 0, enclosureArcs = 0, enclosureOneSided = 0, enclosureContradictory = 0,
                 enclosureNonunique = 0;
};

// The measured constraints of a scaffold, one per asserted relation (a
// fractional separation asserts the two integers around it, with the
// weight split between them). `normalSign` holds one +-1 per fiber.
// `crossings` receives the perpendicular crossings that passed the crossing
// rule, in event order.
std::vector<ScaffoldConstraint> scaffoldMeasuredConstraints(const ScaffoldGraph&, const ScaffoldGeometry&,
                                                           std::span<const ScaffoldEvent>,
                                                           std::span<const std::int64_t> normalSign,
                                                           const ScaffoldMeasuredOptions&, ScaffoldMeasuredReport&,
                                                           std::vector<ScaffoldCrossing>* crossings = nullptr);

// What one crossing states before any calibration, for a readout that fits
// one: whether it states a relation at all, whether the crossing rule took it
// out, the signed order of its two fibers (a -> b, 0 when the normals state
// none), familyB - familyA, the whole-fiber transport of the a -> b step
// (target = anchor step + transport) and the evidence its weights carry.
struct ScaffoldEventReadout {
    bool states = false, filtered = false, hasTransport = false;
    int sign = 0, familyDelta = 0;
    std::int64_t transport = 0;
    double evidence = 0;
};
std::vector<ScaffoldEventReadout> scaffoldEventReadouts(const ScaffoldGraph&, const ScaffoldGeometry&,
                                                        std::span<const ScaffoldEvent>,
                                                        std::span<const std::int64_t> normalSign,
                                                        const ScaffoldMeasuredOptions&);

// Replaces the measured separations (turns) by the ones `distances` names by
// crossing identity, e.g. a classifier's: what the traced volume's
// distance_override does for the rows of its constraint graph. A crossing it
// does not name keeps no separation (NaN: no distance constraint, its sign
// still counts), so a solve never mixes two sources of separations - except
// one in `farther` (classed farther): it keeps its measured separation, floored
// at its class. The
// fiber outside still comes from the normals. Returns the crossings replaced;
// throws std::invalid_argument for a distance that is not finite and >= 0.
std::size_t overrideScaffoldEventDistances(std::span<ScaffoldEvent>,
                                           const std::unordered_map<std::string, double>& distances,
                                           const std::unordered_set<std::string>& farther = {});

// A map link states which of its two fibers lies inside the other (an
// ordinary H-V link: the V fiber outside the H fiber; an adjacent one: inside;
// a same-family link: side by side, normals alike). The solved fiber normals
// state the same order at the link's encounter. Where the two disagree, one of
// the two fibers' normals points the wrong way there: a flip somewhere along
// it. One entry per disagreeing link and fiber, with the stretch the flip has
// to lie on - from the nearest link of that fiber whose order agrees to the
// disagreeing one.
struct ScaffoldNormalFlip {
    std::int64_t constraint = 0; // the disagreeing link, an index into the constraints given
    std::int64_t fiber = 0, other = 0;
    double arc = 0, otherArc = 0;
    // This fiber's other links: how many agree and disagree with its normal
    // (the disagreeing one included).
    std::int64_t agreeing = 0, disagreeing = 0;
    // The stretch to look at; the fiber's covering span around the anchor
    // when none of its links agrees (then nothing brackets the flip).
    ScaffoldPiece piece;
    bool bracketed = false;
};
struct ScaffoldNormalFlipReport {
    // Links compared, and those whose order the normals could not state (no
    // normal, or a connector nearly along the sheet).
    std::int64_t checked = 0, agreed = 0, disagreed = 0, undetermined = 0;
    // Of the disagreeing links: those whose two normals face each other
    // across the connector, which is a flip whatever the link states.
    std::int64_t opposed = 0;
};
// `constraints` are a solve's; only its map links are compared. Ordered with
// the bracketed stretches first, the shortest before the longer.
std::vector<ScaffoldNormalFlip> scaffoldLinkNormalFlips(const ScaffoldGraph&, const ScaffoldGeometry&,
                                                        const ScaffoldNormals&, std::span<const std::int64_t> normalSign,
                                                        std::span<const ScaffoldConstraint> constraints,
                                                        ScaffoldNormalFlipReport&);

} // namespace vc::fiber_graph
