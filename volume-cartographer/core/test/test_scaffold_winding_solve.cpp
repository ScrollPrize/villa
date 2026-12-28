// Scaffold winding solve: link assembly, exact LEMON solve, approved-subgraph
// contraction and the residual cycle analysis.
//
// The graphs here are built by hand rather than read from a store: the fibers
// sit in the +x/+y quadrant so no polyline crosses the seam ray, every turn
// and connector transport is 0, and a link's whole-fiber target is therefore
// exactly the step it asserts. That keeps the expected windings readable.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "vc/fiber_graph/ScaffoldRunMonitor.hpp"
#include "vc/fiber_graph/ScaffoldSolveRuns.hpp"
#include "vc/fiber_graph/ScaffoldWindingSolve.hpp"

#include <vc_object_store/Uuid.hpp>
#include <vc_object_store/objects/ObjectStore.hpp>
#include <vc_object_store/objects/StoreReader.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <filesystem>
#include <string>

using namespace vc::fiber_graph;

namespace
{

struct Builder {
    ScaffoldGraph graph;

    Builder()
    {
        graph.handedness = 1;
        graph.volume = "test-volume";
        graph.umbilicus = {{0., 0., -50.}, {0., 0., 50.}};
        graph.offsets.push_back(0);
    }

    // The point of a fiber at `height`: its arc is height + 195.
    static vc::geometry::Point at(ScaffoldFamily family, double x, double height)
    {
        return family == ScaffoldFamily::Vertical ? vc::geometry::Point{x, 10., height}
                                                  : vc::geometry::Point{x, 5. + height, 5.};
    }

    std::size_t fiber(ScaffoldFamily family, double x)
    {
        ScaffoldFiber entry;
        entry.uuid = vc::objects::util::newUuid();
        entry.family = family;
        entry.pointFirst = graph.offsets.back();
        // 400 voxels of straight line, long enough on both sides of a link
        // for the refinement to certify it: a V fiber runs along z, an H fiber
        // along y, and both pass (x, 10, 5) at arc 200, so an H and a V fiber
        // cross there at a right angle and two of one family run side by side.
        std::vector<vc::geometry::Point> points;
        for (int i = 0; i <= 80; ++i) points.push_back(at(family, x, 5. * i - 195.));
        entry.pointCount = std::int64_t(points.size());
        for (const auto& point : points) graph.linePoints.insert(graph.linePoints.end(), point.begin(), point.end());
        entry.content.controlIds = {1, 2, 3};
        entry.content.controlPoints = {points[0], points[40], points[80]};
        entry.content.controlLineIndex = {0, 40, 80};
        entry.content.annotations.assign(3, nlohmann::json::object());
        graph.offsets.push_back(entry.pointFirst + entry.pointCount);
        graph.index.emplace(entry.uuid, graph.fibers.size());
        graph.fibers.push_back(std::move(entry));
        return graph.fibers.size() - 1;
    }

    // The whole fiber approved for geometry: the condition a link or a
    // measured constraint has to meet to be held rigid.
    void approveGeometry(std::size_t fiber)
    {
        auto& entry = graph.fibers[fiber];
        entry.approval.approvedGeometry = {{0., double(entry.pointCount - 1)}};
    }

    // Anchors on the polylines at height `height`, so their projection
    // distance is zero.
    void link(std::size_t a, std::size_t b, bool adjacent = false, const std::string& state = "approved",
              double heightA = 5., double heightB = 5., bool automatic = false)
    {
        ScaffoldLink entry;
        entry.uuid = vc::objects::util::newUuid();
        entry.a = std::int64_t(a);
        entry.b = std::int64_t(b);
        entry.aUuid = graph.fibers[a].uuid;
        entry.bUuid = graph.fibers[b].uuid;
        entry.adjacent = adjacent;
        entry.autoLink = automatic;
        entry.approvalState = state;
        entry.anchorA = at(graph.fibers[a].family, graph.fibers[a].content.controlPoints.front()[0], heightA);
        entry.anchorB = at(graph.fibers[b].family, graph.fibers[b].content.controlPoints.front()[0], heightB);
        graph.links.push_back(std::move(entry));
    }
};

ScaffoldSolveOptions pendingAndApproved()
{
    ScaffoldSolveOptions options;
    options.links.approvalStates = {"approved", "pending"};
    return options;
}

} // namespace

TEST_CASE("an adjacent link asserts one winding between an H and a V fiber")
{
    CHECK(adjacentStep(ScaffoldFamily::Horizontal, ScaffoldFamily::Vertical) == -1);
    CHECK(adjacentStep(ScaffoldFamily::Vertical, ScaffoldFamily::Horizontal) == 1);
    CHECK_FALSE(adjacentStep(ScaffoldFamily::Horizontal, ScaffoldFamily::Horizontal).has_value());
    CHECK_FALSE(adjacentStep(ScaffoldFamily::Vertical, ScaffoldFamily::Vertical).has_value());
}

TEST_CASE("identical relations are aggregated into one arc")
{
    const auto arcs = aggregateWindingArcs({{0, 1, 0, 1.}, {0, 2, 1, 2.}, {0, 1, 0, 0.5}, {0, 1, 1, 3.}});
    REQUIRE(arcs.size() == 3);
    CHECK(arcs[0].a == 0);
    CHECK(arcs[0].b == 1);
    CHECK(arcs[0].target == 0);
    CHECK(arcs[0].weight == doctest::Approx(1.5));
    CHECK(arcs[1].target == 1);
    CHECK(arcs[1].weight == doctest::Approx(3.));
    CHECK(arcs[2].b == 2);
    CHECK(arcs[2].weight == doctest::Approx(2.));
}

TEST_CASE("link anchors project onto their polyline")
{
    Builder builder;
    builder.fiber(ScaffoldFamily::Horizontal, 100.);
    const ScaffoldGeometry geometry(builder.graph);
    const auto on = geometry.project(0, Builder::at(ScaffoldFamily::Horizontal, 100., 2.5));
    CHECK(on.arc == doctest::Approx(197.5));
    CHECK(on.distance == doctest::Approx(0.));
    const auto beside = geometry.project(0, Builder::at(ScaffoldFamily::Horizontal, 103., 7.));
    CHECK(beside.arc == doctest::Approx(202.));
    CHECK(beside.distance == doctest::Approx(3.));
    CHECK(geometry.controlArc(0, 2) == doctest::Approx(400.));
}

TEST_CASE("a consistent scaffold is solved exactly")
{
    Builder builder;
    const auto h = builder.fiber(ScaffoldFamily::Horizontal, 100.);
    const auto v = builder.fiber(ScaffoldFamily::Vertical, 110.);
    const auto other = builder.fiber(ScaffoldFamily::Horizontal, 120.);
    builder.link(h, other);              // same winding
    builder.link(h, v, /*adjacent=*/true); // the V fiber one winding inside
    const ScaffoldGeometry geometry(builder.graph);
    const auto result = solveScaffoldWinding(builder.graph, geometry);
    CHECK(result.linkReport.used == 2);
    CHECK(result.linkReport.ordinary == 1);
    CHECK(result.linkReport.adjacent == 1);
    CHECK(result.linkReport.maxAnchorDistance == doctest::Approx(0.));
    CHECK(result.arcs.size() == 2);
    CHECK(result.objective == doctest::Approx(0.));
    CHECK(result.maxResidual == doctest::Approx(0.));
    CHECK(result.violatedConstraints == 0);
    CHECK(result.components == 1);
    CHECK(result.residuals.empty());
    // The gauge is the component's minimum: the inner V fiber is winding 0.
    CHECK(result.winding[v] == 0);
    CHECK(result.winding[h] == 1);
    CHECK(result.winding[other] == 1);
}

TEST_CASE("a group tied by sign constraints from one side only is a component of its own")
{
    using vc::fiber_graph::WindingArc;
    // 0-1 one group (an equation). 2 is bounded from below and from above by it: placed with it.
    // 3 is bounded from below only, and 4 only from above: nothing fixes them.
    const std::vector<WindingArc> arcs{{0, 1, 1, 1., 0},
                                       {0, 2, 1, 1., 1},  {1, 2, 3, 1., -1},
                                       {1, 3, 2, 1., 1},
                                       {0, 4, -2, 1., -1}};
    std::size_t detached = 0;
    const auto kept = vc::fiber_graph::placeableWindingArcs(5, arcs, detached);
    CHECK(kept.size() == 3);
    CHECK(detached == 2);
    for (const auto& arc : kept) CHECK((arc.b == 1 || arc.b == 2));
}

TEST_CASE("a fiber without links keeps its own component and gauge")
{
    Builder builder;
    const auto a = builder.fiber(ScaffoldFamily::Horizontal, 100.);
    const auto b = builder.fiber(ScaffoldFamily::Horizontal, 110.);
    const auto alone = builder.fiber(ScaffoldFamily::Vertical, 120.);
    builder.link(a, b);
    const ScaffoldGeometry geometry(builder.graph);
    const auto result = solveScaffoldWinding(builder.graph, geometry);
    CHECK(result.components == 2);
    CHECK(result.isolatedFibers == 1);
    CHECK(result.winding[alone] == 0);
    CHECK(result.component[a] == result.component[b]);
    CHECK(result.component[alone] != result.component[a]);
}

TEST_CASE("a frustrated triangle names the cycle its violation lies on")
{
    Builder builder;
    const auto h = builder.fiber(ScaffoldFamily::Horizontal, 100.);
    const auto middle = builder.fiber(ScaffoldFamily::Horizontal, 110.);
    const auto v = builder.fiber(ScaffoldFamily::Vertical, 120.);
    builder.link(h, middle, false, "approved", 2., 2.);
    builder.link(middle, v, false, "approved", 8., 8.);
    builder.link(h, v, true, "approved", 5., 5.); // contradicts the two above
    const ScaffoldGeometry geometry(builder.graph);
    ScaffoldSolveOptions options;
    const auto result = solveScaffoldWinding(builder.graph, geometry, options);
    CHECK(result.linkReport.used == 3);
    CHECK(result.objective == doctest::Approx(100.));
    CHECK(result.maxResidual == doctest::Approx(1.));
    CHECK(result.violatedConstraints == 1);
    CHECK(result.violatedArcs == 1);
    REQUIRE(result.residuals.size() == 1);
    const auto& residual = result.residuals.front();
    CHECK(residual.residual == doctest::Approx(1.));
    CHECK(residual.cost == doctest::Approx(100.));
    // The cycle is the triangle: three constraints, one stretch per fiber.
    CHECK(residual.cycleHops == 3);
    CHECK(residual.redundancy == 1);
    CHECK(residual.joint == doctest::Approx(100. / 3.));
    REQUIRE(residual.pieces.size() == 3);
    std::vector<std::int64_t> fibers;
    for (const auto& piece : residual.pieces) fibers.push_back(piece.fiber);
    std::sort(fibers.begin(), fibers.end());
    CHECK(fibers == std::vector<std::int64_t>{std::int64_t(h), std::int64_t(middle), std::int64_t(v)});
    // Each stretch is bracketed by the controls a piece would be opened at.
    for (const auto& piece : residual.pieces) {
        REQUIRE(piece.controlFrom >= 0);
        CHECK(piece.controlTo > piece.controlFrom);
        CHECK(geometry.controlArc(std::size_t(piece.fiber), std::size_t(piece.controlFrom)) <=
              std::min(piece.arcFrom, piece.arcTo) + 1e-9);
        CHECK(geometry.controlArc(std::size_t(piece.fiber), std::size_t(piece.controlTo)) >=
              std::max(piece.arcFrom, piece.arcTo) - 1e-9);
    }
    // Every stretch is accused, and the cost is distributed over them once.
    double score = 0;
    for (const auto& piece : result.pieces) score += piece.score;
    CHECK(score == doctest::Approx(residual.cost));
    CHECK(result.pieces.size() == 3);
    for (const auto& piece : result.pieces) CHECK(piece.cycleHops == 3);
}

TEST_CASE("a monitor reports the solve's stages and takes the run back")
{
    Builder builder;
    const auto h = builder.fiber(ScaffoldFamily::Horizontal, 100.);
    const auto middle = builder.fiber(ScaffoldFamily::Horizontal, 110.);
    const auto v = builder.fiber(ScaffoldFamily::Vertical, 120.);
    builder.link(h, middle, false, "approved", 2., 2.);
    builder.link(middle, v, false, "approved", 8., 8.);
    builder.link(h, v, true, "approved", 5., 5.);
    const ScaffoldGeometry geometry(builder.graph);
    ScaffoldRunMonitor monitor;
    ScaffoldSolveOptions options;
    options.monitor = &monitor;
    const auto result = solveScaffoldWinding(builder.graph, geometry, options);
    CHECK(result.violatedConstraints == 1);
    // The last stage a run passes through is the residual analysis, and it
    // counted off exactly the violated constraints it searched cycles for.
    const auto progress = monitor.progress();
    CHECK(progress.stage == "residual cycles");
    CHECK(progress.total == 1);
    CHECK(progress.done == 1);

    // Cancelled before it starts: nothing is solved, and the stage it died in
    // says so rather than reporting a failure.
    monitor.cancel();
    CHECK(monitor.cancelled());
    CHECK_THROWS_AS(solveScaffoldWinding(builder.graph, geometry, options), ScaffoldCancelled);
}

TEST_CASE("the shortest cycle wins over a longer one")
{
    Builder builder;
    const auto a = builder.fiber(ScaffoldFamily::Horizontal, 100.);
    const auto b = builder.fiber(ScaffoldFamily::Vertical, 110.);
    const auto c = builder.fiber(ScaffoldFamily::Horizontal, 120.);
    const auto d = builder.fiber(ScaffoldFamily::Vertical, 130.);
    const auto e = builder.fiber(ScaffoldFamily::Horizontal, 140.);
    // A->B violated by the adjacent assertion, with two edge-disjoint
    // two-hop alternatives (A-C-B, A-E-B) and a longer one through D.
    builder.link(a, c);
    builder.link(c, b);
    builder.link(a, e);
    builder.link(e, b);
    builder.link(c, d);
    builder.link(d, b);
    builder.link(a, b, true);
    const ScaffoldGeometry geometry(builder.graph);
    ScaffoldSolveOptions options;
    const auto result = solveScaffoldWinding(builder.graph, geometry, options);
    REQUIRE(result.residuals.size() == 1);
    const auto& residual = result.residuals.front();
    CHECK(result.constraints[std::size_t(residual.constraint)].step == -1);
    CHECK(residual.cycleHops == 3);
    CHECK(residual.pieces.size() == 3);
    // Two edge-disjoint alternatives exist between A and B.
    CHECK(residual.redundancy == 2);
}

TEST_CASE("nothing is held rigid: approved links are ordinary constraints")
{
    Builder builder;
    const auto a = builder.fiber(ScaffoldFamily::Horizontal, 100.);
    const auto b = builder.fiber(ScaffoldFamily::Vertical, 110.);
    builder.link(a, b, false, "approved");
    builder.link(a, b, true, "approved"); // the same pair, one winding apart
    builder.approveGeometry(a);
    builder.approveGeometry(b);
    const ScaffoldGeometry geometry(builder.graph);
    // Two approved links that contradict each other cost one winding; the
    // run does not stop.
    const auto result = solveScaffoldWinding(builder.graph, geometry);
    CHECK(result.objective == doctest::Approx(100.));
    CHECK(result.residuals.size() == 1);
}

TEST_CASE("continuation links: a fiber may break between its approved stretches and at regular intervals")
{
    // The cuts: both ends of an approved range, and the rest about every
    // interval, each moved to the middle between the constraints around it.
    const std::vector<std::pair<double, double>> approved{{1000., 1500.}};
    const std::vector<double> anchors{100., 3400., 3700., 5200.};
    const auto cuts = scaffoldContinuationArcs(6000., {}, approved, anchors, 2000.);
    // 0-1000 is one piece; 1500-6000 (4500 vx) is three of 1500: nominal
    // 3000 has no constraint after 1500 before it and stays, nominal 4500
    // moves between the constraints at 3700 and 5200.
    REQUIRE(cuts.size() == 4);
    CHECK(cuts[0] == doctest::Approx(1000.));
    CHECK(cuts[1] == doctest::Approx(1500.));
    CHECK(cuts[2] == doctest::Approx(3000.));
    CHECK(cuts[3] == doctest::Approx(4450.));
    // An approved range is never cut, however long.
    CHECK(scaffoldContinuationArcs(6000., {}, std::vector<std::pair<double, double>>{{0., 6000.}}, {}, 2000.).empty());

    Builder builder;
    const auto a = builder.fiber(ScaffoldFamily::Horizontal, 100.);
    const auto b = builder.fiber(ScaffoldFamily::Vertical, 110.);
    // Crossings of one pair that disagree by one winding, three against one
    // at each end of `a`, with an approved stretch of `a` between them.
    std::vector<ScaffoldConstraint> measured;
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t copy = 0; copy < 3; ++copy) {
            ScaffoldConstraint constraint;
            constraint.kind = ScaffoldConstraintKind::Perpendicular;
            constraint.a = std::int64_t(a);
            constraint.b = std::int64_t(b);
            constraint.arcA = i == 0 ? 50. : 350.;
            constraint.arcB = 200.;
            constraint.target = std::int64_t(i);
            constraint.weight = 1.;
            measured.push_back(constraint);
        }
    builder.graph.fibers[a].approval.approvedGeometry = {{30., 50.}}; // arc 150 to 250
    const ScaffoldGeometry geometry(builder.graph);
    ScaffoldSolveOptions options;
    options.links.useLinks = false;
    {
        // Weak links: `a` breaks at one end of its approved stretch rather
        // than leave three crossings violated.
        options.continuation.weight = 1.;
        const auto result = solveScaffoldWinding(builder.graph, geometry, options, measured);
        CHECK(result.continuationLinks == 2);
        CHECK(result.brokenContinuations == 1);
        CHECK(result.objective == doctest::Approx(1.));
        REQUIRE(result.parts.size() == 3);
        CHECK(result.parts[1].continues);
        CHECK(std::abs(result.parts[2].winding - result.parts[0].winding) == 1);
        REQUIRE(result.residuals.size() == 1);
        const auto& broken = result.constraints[std::size_t(result.residuals.front().constraint)];
        CHECK(broken.kind == ScaffoldConstraintKind::Continuation);
        CHECK(broken.a == broken.b);
    }
    {
        // Strong links: the fiber stays whole and the crossings pay.
        options.continuation.weight = 10.;
        const auto result = solveScaffoldWinding(builder.graph, geometry, options, measured);
        CHECK(result.brokenContinuations == 0);
        CHECK(result.objective == doctest::Approx(3.));
        for (const auto& part : result.parts) CHECK(part.winding == result.parts.front().winding);
    }
    {
        options.continuation.enabled = false;
        const auto result = solveScaffoldWinding(builder.graph, geometry, options, measured);
        CHECK(result.continuationLinks == 0);
        CHECK(result.parts.empty());
    }
}

TEST_CASE("links are filtered by approval state, automation and family")
{
    Builder builder;
    const auto a = builder.fiber(ScaffoldFamily::Horizontal, 100.);
    const auto b = builder.fiber(ScaffoldFamily::Horizontal, 110.);
    const auto c = builder.fiber(ScaffoldFamily::Vertical, 120.);
    builder.link(a, b, false, "approved");
    builder.link(a, c, false, "rejected");
    builder.link(b, c, false, "approved", 5., 5., /*automatic=*/true);
    builder.link(a, b, true, "approved"); // adjacent between two H fibers
    const ScaffoldGeometry geometry(builder.graph);
    ScaffoldLinkReport report;
    const auto constraints = scaffoldLinkConstraints(builder.graph, geometry, ScaffoldLinkArcOptions{}, report);
    CHECK(report.links == 4);
    CHECK(report.used == 1);
    CHECK(report.skippedApprovalState == 1);
    CHECK(report.skippedAutomatic == 1);
    CHECK(report.skippedAdjacentSameFamily == 1);
    REQUIRE(constraints.size() == 1);
    CHECK(constraints.front().target == 0);

    ScaffoldLinkArcOptions withAuto;
    withAuto.approvalStates = {"approved", "pending"};
    withAuto.includeAuto = true;
    const auto more = scaffoldLinkConstraints(builder.graph, geometry, withAuto, report);
    CHECK(report.used == 2);
    CHECK(report.skippedAutomatic == 0);
    CHECK(more.size() == 2);
}

TEST_CASE("a link is refined onto the encounter of its two fibers")
{
    Builder builder;
    const auto h = builder.fiber(ScaffoldFamily::Horizontal, 100.);
    const auto v = builder.fiber(ScaffoldFamily::Vertical, 110.);
    const auto other = builder.fiber(ScaffoldFamily::Horizontal, 120.);
    // Anchors 30 voxels along both fibers from where they cross.
    builder.link(h, v, false, "approved", 35., 35.);
    // Side by side: the first fiber's anchor stays, the second is projected.
    builder.link(h, other, false, "approved", 35., 60.);
    const ScaffoldGeometry geometry(builder.graph);
    ScaffoldLinkReport report;
    const auto constraints = scaffoldLinkConstraints(builder.graph, geometry, ScaffoldLinkArcOptions{}, report);
    REQUIRE(constraints.size() == 2);
    CHECK(constraints[0].kind == ScaffoldConstraintKind::Perpendicular);
    CHECK(constraints[0].link == 0);
    CHECK(constraints[0].arcA == doctest::Approx(200.));
    CHECK(constraints[0].arcB == doctest::Approx(200.));
    CHECK(constraints[1].kind == ScaffoldConstraintKind::Parallel);
    CHECK(constraints[1].arcA == doctest::Approx(230.));
    CHECK(constraints[1].arcB == doctest::Approx(230.));
    CHECK(report.maxRefinementShift == doctest::Approx(30.));
}

TEST_CASE("a manual link without an encounter is taken where it was placed, an automatic one asserts nothing")
{
    for (const bool automatic : {false, true}) {
        Builder builder;
        const auto h = builder.fiber(ScaffoldFamily::Horizontal, 100.);
        const auto other = builder.fiber(ScaffoldFamily::Horizontal, 110.);
        const auto v = builder.fiber(ScaffoldFamily::Vertical, 120.);
        const auto far = builder.fiber(ScaffoldFamily::Horizontal, 700.);
        // At the fibers' first points: nothing on one side to certify it.
        builder.link(h, other, false, "approved", -195., -195., automatic);
        // Tagged as two H fibers, but they cross at a right angle.
        builder.graph.fibers[v].family = ScaffoldFamily::Horizontal;
        builder.link(h, v, false, "approved", 5., 5., automatic);
        // Side by side, 600 voxels apart.
        builder.link(h, far, false, "approved", 5., 5., automatic);
        const ScaffoldGeometry geometry(builder.graph);
        ScaffoldLinkArcOptions options;
        options.includeAuto = true;
        ScaffoldLinkReport report;
        const auto constraints = scaffoldLinkConstraints(builder.graph, geometry, options, report);
        if (automatic) {
            CHECK(constraints.empty());
            CHECK(report.used == 0);
            CHECK(report.asPlaced == 0);
            CHECK(report.skippedEndSupport == 1);
            CHECK(report.skippedAngle == 1);
            CHECK(report.skippedDistance == 1);
        } else {
            // Each at its own anchors, of the kind its families state.
            REQUIRE(constraints.size() == 3);
            CHECK(report.used == 3);
            CHECK(report.asPlaced == 3);
            CHECK(report.skippedEndSupport + report.skippedAngle + report.skippedDistance == 0);
            for (const auto& constraint : constraints) CHECK(constraint.kind == ScaffoldConstraintKind::Parallel);
            CHECK(constraints[0].arcA == doctest::Approx(geometry.project(h, *builder.graph.links[0].anchorA).arc));
            CHECK(constraints[0].arcB == doctest::Approx(geometry.project(other, *builder.graph.links[0].anchorB).arc));
        }
    }
}

TEST_CASE("a link on a tail or on a gap span asserts nothing")
{
    Builder builder;
    const auto h = builder.fiber(ScaffoldFamily::Horizontal, 100.);
    const auto v = builder.fiber(ScaffoldFamily::Vertical, 110.);
    const auto other = builder.fiber(ScaffoldFamily::Horizontal, 120.);
    // The V fiber's anchor 95 voxels past its last control point: on a tail.
    // It is ignored, not reported as a frame error.
    builder.link(h, v, false, "approved", 5., 300.);
    // The second half of `other` is a gap span: its last two controls are
    // tagged break. A link there, and one too close to it, assert nothing.
    auto& annotations = builder.graph.fibers[other].content.annotations;
    annotations[1] = {{"tags", {"break"}}, {"segment_to_next", {{"tags", {"gap"}}}}};
    annotations[2] = {{"tags", {"break"}}};
    builder.link(h, other, false, "approved", 60., 60.);  // arc 255, inside the gap
    builder.link(h, other, false, "approved", -30., -30.); // arc 165, 35 voxels before it
    builder.link(h, other, false, "approved", -90., -90.); // arc 105, clear of it
    const ScaffoldGeometry geometry(builder.graph);
    REQUIRE(geometry.gaps(other).size() == 1);
    CHECK(geometry.gaps(other).front().first == doctest::Approx(200.));
    CHECK(geometry.gaps(other).front().second == doctest::Approx(400.));
    CHECK(geometry.nearGap(other, 165., kScaffoldParallelSupport));
    CHECK_FALSE(geometry.nearGap(other, 105., kScaffoldParallelSupport));
    ScaffoldLinkReport report;
    const auto constraints = scaffoldLinkConstraints(builder.graph, geometry, ScaffoldLinkArcOptions{}, report);
    CHECK(report.skippedTail == 1);
    CHECK(report.skippedGap == 2);
    REQUIRE(constraints.size() == 1);
    CHECK(constraints.front().arcB == doctest::Approx(105.));
    CHECK(report.used == 1);
}

TEST_CASE("a sign constraint bounds the step from one side and costs only when broken")
{
    Builder builder;
    const auto a = builder.fiber(ScaffoldFamily::Horizontal, 100.);
    const auto b = builder.fiber(ScaffoldFamily::Vertical, 110.);
    const ScaffoldGeometry geometry(builder.graph);
    ScaffoldSolveOptions options;
    options.links.useLinks = false;
    options.links.approvalStates.clear();
    // A measured crossing says the step is 0; a sign constraint of weight 10
    // says something about it.
    const auto solve = [&](ScaffoldConstraintKind kind, std::int64_t bound) {
        ScaffoldConstraint measured, oneSided;
        measured.kind = ScaffoldConstraintKind::Perpendicular;
        measured.a = oneSided.a = std::int64_t(a);
        measured.b = oneSided.b = std::int64_t(b);
        measured.target = 0;
        measured.weight = 1.;
        oneSided.kind = kind;
        oneSided.target = bound;
        oneSided.weight = 10.;
        const std::vector<ScaffoldConstraint> constraints{measured, oneSided};
        return solveScaffoldWinding(builder.graph, geometry, options, constraints);
    };
    {
        // At least 1: the bound outweighs the crossing, which is the one violated.
        const auto result = solve(ScaffoldConstraintKind::SignAtLeast, 1);
        CHECK(result.winding[b] - result.winding[a] == 1);
        CHECK(result.objective == doctest::Approx(1.));
        REQUIRE(result.residuals.size() == 1);
        CHECK(result.constraints[std::size_t(result.residuals.front().constraint)].kind ==
              ScaffoldConstraintKind::Perpendicular);
        CHECK(result.constraintsByKind[std::size_t(ScaffoldConstraintKind::SignAtLeast)] == 1);
    }
    {
        // At least -3: the crossing's step already keeps it, at no cost.
        const auto result = solve(ScaffoldConstraintKind::SignAtLeast, -3);
        CHECK(result.winding[b] - result.winding[a] == 0);
        CHECK(result.objective == doctest::Approx(0.));
        CHECK(result.violatedConstraints == 0);
    }
    {
        // At most -2: the mirror.
        const auto result = solve(ScaffoldConstraintKind::SignAtMost, -2);
        CHECK(result.winding[b] - result.winding[a] == -2);
        CHECK(result.objective == doctest::Approx(2.));
    }
    {
        // A bound alone fixes nothing: the two fibers stay apart, each its own component.
        ScaffoldConstraint oneSided;
        oneSided.kind = ScaffoldConstraintKind::SignAtMost;
        oneSided.a = std::int64_t(a);
        oneSided.b = std::int64_t(b);
        oneSided.target = 4;
        oneSided.weight = 10.;
        const std::vector<ScaffoldConstraint> constraints{oneSided};
        const auto result = solveScaffoldWinding(builder.graph, geometry, options, constraints);
        CHECK(result.components == 2);
        CHECK(result.detachedSignArcs == 1);
        CHECK(result.component[a] != result.component[b]);
    }
}

TEST_CASE("contradictory cycles are found among signs and direct neighbours, whatever the solve does")
{
    Builder builder;
    const auto a = builder.fiber(ScaffoldFamily::Horizontal, 100.);
    const auto b = builder.fiber(ScaffoldFamily::Vertical, 110.);
    const auto c = builder.fiber(ScaffoldFamily::Horizontal, 120.);
    const ScaffoldGeometry geometry(builder.graph);
    ScaffoldSolveOptions options;
    options.links.useLinks = false;
    options.links.approvalStates.clear();
    const auto relation = [](ScaffoldConstraintKind kind, std::size_t from, std::size_t to, std::int64_t target,
                             double weight, double distance, std::int64_t event) {
        ScaffoldConstraint constraint;
        constraint.kind = kind;
        constraint.a = std::int64_t(from);
        constraint.b = std::int64_t(to);
        constraint.arcA = 100. + 20. * double(event);
        constraint.arcB = 150. + 20. * double(event);
        constraint.target = target;
        constraint.weight = weight;
        constraint.windingDistance = distance;
        constraint.event = event;
        return constraint;
    };
    // a and b, b and c are direct neighbours on one winding; a sign says c
    // lies at least a winding outside a. A separation of 2.5 turns between a
    // and c says they are on one winding: it is not a direct neighbour.
    std::vector<ScaffoldConstraint> measured{
        relation(ScaffoldConstraintKind::Perpendicular, a, b, 0, 1., 0.5, 0),
        relation(ScaffoldConstraintKind::Perpendicular, b, c, 0, 2., 0.5, 1),
        relation(ScaffoldConstraintKind::SignAtLeast, a, c, 1, 3., 2.5, 2),
        relation(ScaffoldConstraintKind::Perpendicular, a, c, 0, 0.5, 2.5, 2),
    };
    ScaffoldCycleOptions search;
    ScaffoldCycleReport report;
    {
        const auto result = solveScaffoldWinding(builder.graph, geometry, options, measured);
        const auto cycles = scaffoldContradictoryCycles(result, search, 1, report);
        CHECK(report.signs == 1);
        CHECK(report.direct == 2);
        CHECK(report.links == 0);
        REQUIRE(cycles.size() == 1);
        const auto& cycle = cycles.front();
        CHECK(cycle.violation == 1);
        CHECK(cycle.weight == doctest::Approx(1.));
        CHECK(cycle.cost == doctest::Approx(1.));
        // The solve pays for it on one of its relations.
        CHECK(cycle.solvedCost >= cycle.cost);
        auto members = cycle.constraints;
        std::sort(members.begin(), members.end());
        CHECK(members == std::vector<std::int64_t>{0, 1, 2});
        REQUIRE(cycle.pieces.size() == 3);
        // Each stretch lies between the two relations around it, on a fiber
        // both name.
        for (std::size_t i = 0; i < 3; ++i) {
            const auto& piece = cycle.pieces[i];
            CHECK(piece.constraintFrom == cycle.constraints[i]);
            CHECK(piece.constraintTo == cycle.constraints[(i + 1) % 3]);
            const auto& before = result.constraints[std::size_t(piece.constraintFrom)];
            CHECK((piece.fiber == before.a || piece.fiber == before.b));
        }
    }
    {
        // A bound the two neighbours keep: nothing contradicts.
        measured[2].target = 0;
        const auto result = solveScaffoldWinding(builder.graph, geometry, options, measured);
        CHECK(scaffoldContradictoryCycles(result, search, 1, report).empty());
    }
    {
        // Two windings out: the cycle is off by two, and a cycle longer than
        // the limit is not looked for.
        measured[2].target = 2;
        const auto result = solveScaffoldWinding(builder.graph, geometry, options, measured);
        auto cycles = scaffoldContradictoryCycles(result, search, 1, report);
        REQUIRE(cycles.size() == 1);
        CHECK(cycles.front().violation == 2);
        CHECK(cycles.front().cost == doctest::Approx(2.));
        search.maxHops = 2;
        CHECK(scaffoldContradictoryCycles(result, search, 1, report).empty());
    }
}

TEST_CASE("flat cycles: as the relations state them, and as the solve laid them out")
{
    Builder builder;
    const auto a = builder.fiber(ScaffoldFamily::Horizontal, 100.);
    const auto b = builder.fiber(ScaffoldFamily::Vertical, 110.);
    const auto c = builder.fiber(ScaffoldFamily::Horizontal, 120.);
    const ScaffoldGeometry geometry(builder.graph);
    ScaffoldSolveOptions options;
    options.links.useLinks = false;
    options.links.approvalStates.clear();
    // The relations below are stated as they are: two of one fiber pair are
    // not one encounter to be merged.
    options.encounters.merge = false;
    const auto relation = [](ScaffoldConstraintKind kind, std::size_t from, std::size_t to, std::int64_t target,
                             double weight, std::int64_t event) {
        ScaffoldConstraint constraint;
        constraint.kind = kind;
        constraint.a = std::int64_t(from);
        constraint.b = std::int64_t(to);
        constraint.arcA = 100. + 20. * double(event);
        constraint.arcB = 150. + 20. * double(event);
        constraint.step = constraint.target = target;
        constraint.weight = weight;
        constraint.windingDistance = 0.5;
        constraint.event = event;
        return constraint;
    };
    ScaffoldCycleReport report;
    {
        // Three direct neighbours, two on one winding and one a winding out:
        // the cycle is contradictory, and the solve breaks the lightest.
        const std::vector<ScaffoldConstraint> measured{
            relation(ScaffoldConstraintKind::Perpendicular, a, b, 0, 2., 0),
            relation(ScaffoldConstraintKind::Perpendicular, b, c, 0, 2., 1),
            relation(ScaffoldConstraintKind::Perpendicular, a, c, 1, 1., 2),
        };
        const auto result = solveScaffoldWinding(builder.graph, geometry, options, measured);
        REQUIRE(result.constraintResidual[2] == doctest::Approx(1.));
        ScaffoldCycleOptions search;
        CHECK(scaffoldContradictoryCycles(result, search, 1, report).size() == 1);
        // One relation states a step: the cycle is not stated flat.
        search.goal = ScaffoldCycleGoal::StatedFlat;
        CHECK(scaffoldContradictoryCycles(result, search, 1, report).empty());
        CHECK(report.direct == 2);
        // The solve put all three on one winding: it laid the cycle flat.
        search.goal = ScaffoldCycleGoal::SolvedFlat;
        const auto flat = scaffoldContradictoryCycles(result, search, 1, report);
        REQUIRE(flat.size() == 1);
        CHECK(flat.front().violation == 1);
        CHECK(flat.front().solvedCost == doctest::Approx(1.));
    }
    {
        // Three relations that all state one winding, and a heavy bound from
        // elsewhere that a and b are a winding apart: the solve breaks the
        // flat triangle, which is listed although it cannot contradict itself.
        const std::vector<ScaffoldConstraint> measured{
            relation(ScaffoldConstraintKind::Perpendicular, a, b, 0, 1., 0),
            relation(ScaffoldConstraintKind::Perpendicular, b, c, 0, 2., 1),
            relation(ScaffoldConstraintKind::Perpendicular, a, c, 0, 2., 2),
            relation(ScaffoldConstraintKind::SignAtLeast, a, b, 1, 50., 3),
        };
        const auto result = solveScaffoldWinding(builder.graph, geometry, options, measured);
        ScaffoldCycleOptions search;
        search.goal = ScaffoldCycleGoal::StatedFlat;
        const auto flat = scaffoldContradictoryCycles(result, search, 1, report);
        // The bound admits no step of zero: it is not among the flat relations.
        CHECK(report.signs == 0);
        CHECK(report.direct == 3);
        REQUIRE(flat.size() == 1);
        CHECK(flat.front().constraints.size() == 3);
        CHECK(flat.front().solvedCost > 0);
        // The solve moved a fiber a winding out, so it did not lay it flat.
        search.goal = ScaffoldCycleGoal::SolvedFlat;
        CHECK(scaffoldContradictoryCycles(result, search, 1, report).empty());
    }
}

TEST_CASE("broken geometry splits a fiber: its parts take their own winding")
{
    Builder builder;
    const auto a = builder.fiber(ScaffoldFamily::Horizontal, 100.);
    const auto b = builder.fiber(ScaffoldFamily::Vertical, 110.);
    // Two crossings of the same pair that disagree by one winding: `a` left
    // its sheet somewhere between them.
    std::vector<ScaffoldConstraint> measured(2);
    for (std::size_t i = 0; i < 2; ++i) {
        measured[i].kind = ScaffoldConstraintKind::Perpendicular;
        measured[i].a = std::int64_t(a);
        measured[i].b = std::int64_t(b);
        measured[i].arcA = i == 0 ? 50. : 350.;
        measured[i].arcB = 200.;
        measured[i].target = std::int64_t(i);
        measured[i].weight = 1.;
    }
    ScaffoldSolveOptions options;
    options.links.useLinks = false;
    {
        const ScaffoldGeometry geometry(builder.graph);
        const auto whole = solveScaffoldWinding(builder.graph, geometry, options, measured);
        CHECK(whole.objective == doctest::Approx(1.));
        CHECK(whole.parts.empty());
    }
    // Line points 30 to 50 (arc 150 to 250) are marked broken.
    builder.graph.fibers[a].approval.brokenGeometry = {{30., 50.}};
    const ScaffoldGeometry geometry(builder.graph);
    CHECK(geometry.nearGap(a, 200., 0.));
    CHECK_FALSE(geometry.nearGap(a, 100., 0.));
    const auto result = solveScaffoldWinding(builder.graph, geometry, options, measured);
    CHECK(result.objective == doctest::Approx(0.));
    CHECK(result.splitFibers == 1);
    REQUIRE(result.parts.size() == 2);
    REQUIRE(result.winding.size() == 2);
    CHECK(result.parts[0].arcTo == doctest::Approx(200.));
    // The part at the second crossing lies one winding from the first.
    CHECK(std::abs(result.parts[1].winding - result.parts[0].winding) == 1);
    CHECK(result.parts[0].main != result.parts[1].main);
    const auto& main = result.parts[0].main ? result.parts[0] : result.parts[1];
    CHECK(result.winding[a] == main.winding);
    CHECK(result.violatedConstraints == 0);
}

TEST_CASE("links switched off solve on the measured constraints alone")
{
    Builder builder;
    const auto a = builder.fiber(ScaffoldFamily::Horizontal, 100.);
    const auto b = builder.fiber(ScaffoldFamily::Vertical, 110.);
    // The link says the same winding, the measured crossing says one apart:
    // with the links off only the measurement is asserted, so the run is
    // exact and reads no link at all.
    builder.link(a, b);
    ScaffoldConstraint constraint;
    constraint.kind = ScaffoldConstraintKind::Perpendicular;
    constraint.a = std::int64_t(a);
    constraint.b = std::int64_t(b);
    constraint.target = 1;
    constraint.weight = 2.;
    const ScaffoldGeometry geometry(builder.graph);
    ScaffoldSolveOptions options;
    options.links.useLinks = false;
    options.links.approvalStates.clear();
    const std::vector<ScaffoldConstraint> measured{constraint};
    const auto result = solveScaffoldWinding(builder.graph, geometry, options, measured);
    CHECK(result.linkReport.links == 0);
    CHECK(result.linkReport.used == 0);
    REQUIRE(result.constraints.size() == 1);
    CHECK(result.constraints.front().kind == ScaffoldConstraintKind::Perpendicular);
    CHECK(result.objective == doctest::Approx(0.));
    CHECK(result.violatedConstraints == 0);
    CHECK(result.components == 1);
    CHECK(result.winding[b] - result.winding[a] == 1);
    // The same options with the links on are the misconfiguration the guard
    // still refuses: no approval state is not a linkless run.
    options.links.useLinks = true;
    CHECK_THROWS_AS(solveScaffoldWinding(builder.graph, geometry, options, measured), std::invalid_argument);
}

TEST_CASE("a link's anchors are read in the frame the run is solved in")
{
    // The loader maps a fiber's geometry into the run's volume and must map
    // the links' anchors with it. This is that rule at the arithmetic the
    // loader applies: an anchor scaled like its fiber projects onto the
    // polyline, an unscaled one lands a whole volume away.
    Builder builder;
    const auto a = builder.fiber(ScaffoldFamily::Horizontal, 100.);
    const auto b = builder.fiber(ScaffoldFamily::Vertical, 110.);
    builder.link(a, b);
    const ScaffoldGeometry geometry(builder.graph);
    CHECK(solveScaffoldWinding(builder.graph, geometry).linkReport.maxAnchorDistance == doctest::Approx(0.));

    // The same scaffold read at half the scale: with the anchors left in the
    // stored frame the guard refuses the run, which is what an unmapped
    // anchor looks like.
    auto stale = builder.graph;
    for (auto& point : stale.linePoints) point *= 0.5;
    for (auto& fiber : stale.fibers)
        for (auto& control : fiber.content.controlPoints)
            for (auto& value : control) value *= 0.5;
    const ScaffoldGeometry staleGeometry(stale);
    CHECK_THROWS_AS(solveScaffoldWinding(stale, staleGeometry), std::invalid_argument);

    // Mapped with the fibers, as loadScaffoldGraph now does, it is exact again.
    auto mapped = stale;
    for (auto& link : mapped.links) {
        for (auto* anchor : {&link.anchorA, &link.anchorB})
            if (*anchor)
                for (auto& value : **anchor) value *= 0.5;
    }
    const ScaffoldGeometry mappedGeometry(mapped);
    CHECK(solveScaffoldWinding(mapped, mappedGeometry).linkReport.maxAnchorDistance == doctest::Approx(0.));
}

TEST_CASE("an anchor off its polyline fails the run")
{
    Builder builder;
    const auto a = builder.fiber(ScaffoldFamily::Horizontal, 100.);
    const auto b = builder.fiber(ScaffoldFamily::Horizontal, 110.);
    builder.link(a, b);
    builder.graph.links.back().anchorB = vc::geometry::Point{200., 10., 5.}; // 90 voxels off the fiber at x = 110
    const ScaffoldGeometry geometry(builder.graph);
    ScaffoldLinkReport report;
    CHECK_THROWS_AS(scaffoldLinkConstraints(builder.graph, geometry, ScaffoldLinkArcOptions{}, report),
                    std::invalid_argument);
}

TEST_CASE("a link without anchors constrains nothing")
{
    Builder builder;
    const auto a = builder.fiber(ScaffoldFamily::Horizontal, 100.);
    const auto b = builder.fiber(ScaffoldFamily::Horizontal, 110.);
    builder.link(a, b);
    builder.graph.links.back().anchorA.reset();
    const ScaffoldGeometry geometry(builder.graph);
    ScaffoldLinkReport report;
    const auto constraints = scaffoldLinkConstraints(builder.graph, geometry, ScaffoldLinkArcOptions{}, report);
    CHECK(constraints.empty());
    CHECK(report.skippedMissingAnchor == 1);
    CHECK_THROWS_AS(solveScaffoldWinding(builder.graph, geometry), std::invalid_argument);
}

TEST_CASE("a solve round-trips through the store's extension tables")
{
    namespace fs = std::filesystem;
    using namespace vc::objects;
    Builder builder;
    const auto h = builder.fiber(ScaffoldFamily::Horizontal, 100.);
    const auto middle = builder.fiber(ScaffoldFamily::Horizontal, 110.);
    const auto v = builder.fiber(ScaffoldFamily::Vertical, 120.);
    builder.link(h, middle, false, "approved", 2., 2.);
    builder.link(middle, v, false, "approved", 8., 8.);
    builder.link(h, v, true, "approved", 5., 5.);
    const ScaffoldGeometry geometry(builder.graph);
    ScaffoldSolveOptions options;
    const auto result = solveScaffoldWinding(builder.graph, geometry, options);
    REQUIRE(result.residuals.size() == 1);

    ScaffoldRunRecord record;
    record.runUuid = util::newUuid();
    record.input = {util::newUuid(), util::newUuid(), 7};
    // A UV layout of the run: two fibers' lines and three windings' widths.
    ScaffoldUvLayout layout;
    layout.lines = {{std::int64_t(h), {0., 40., 90.}, {1000., 1040., 1089.5}, {500., 502., 498.}},
                    {std::int64_t(v), {0., 60.}, {1045., 1044.}, {470., 530.}}};
    layout.firstWinding = -2;
    layout.widths = {900., 950., 1010.};
    layout.sameWinding = 1;
    layout.maxMismatch = layout.meanMismatch = 3.5;
    ScaffoldRunStages stages;
    stages.uv = &layout;
    const auto rows = scaffoldSolveRunRows(builder.graph, result, options, record, stages);
    CHECK(rows.tables.size() == rows.rows.size());

    const fs::path dir = fs::temp_directory_path() / ("vc-scaffold-run-" + util::newUuid());
    fs::create_directories(dir);
    const auto path = dir / "objects.vcobj";
    OpenOptions write;
    write.author = "scaffold-run-test";
    {
        auto store = ObjectStore::create(path, write);
        auto txn = store.write();
        for (const auto& table : rows.tables) store.createExtensionTable(txn, table);
        for (const auto& [table, values] : rows.rows) store.appendExtensionRows(txn, table, values);
        txn.commit();
    }
    OpenOptions read;
    read.readOnly = true;
    auto store = ObjectStore::open(path, read);
    const auto txn = store.read();
    const LocalStoreReader reader(store, txn);

    const auto runs = readScaffoldRuns(reader);
    REQUIRE(runs.size() == 1);
    CHECK(runs.front().runUuid == record.runUuid);
    CHECK(runs.front().stage == "winding");
    CHECK(runs.front().method == "scaffold_lemon_network_simplex");
    CHECK(runs.front().counts.at("fibers") == 3);
    CHECK(runs.front().counts.at("violated_constraints") == 1);
    CHECK(runs.front().metrics.at("weighted_l1") == doctest::Approx(result.objective));
    CHECK(runs.front().residuals == 1);
    CHECK(runs.front().settingsJson.find("\"continuation_links\":true") != std::string::npos);
    // The store state the run read comes back, so a dock can tell a run that
    // is behind the store from a current one.
    CHECK(runs.front().input == record.input);

    const auto stored = readScaffoldResiduals(reader, record.runUuid);
    REQUIRE(stored.size() == 1);
    CHECK(stored.front().residual == doctest::Approx(1.));
    CHECK(stored.front().cycleHops.value_or(0) == 3);
    CHECK(stored.front().redundancy.value_or(0) == 1);
    REQUIRE(stored.front().pieces.size() == 3);
    double score = 0;
    for (const auto& piece : stored.front().pieces) {
        CHECK(piece.arcFrom <= piece.arcTo);
        CHECK(builder.graph.indexOf(piece.fiberUuid).has_value());
        score += piece.score;
    }
    CHECK(score == doctest::Approx(stored.front().residual * result.constraints.front().weight));

    // Every constraint comes back with what the solve made of it, and the
    // contradictory triangle is found from the stored rows as from the solve.
    const auto constraints = readScaffoldConstraints(reader, record.runUuid);
    REQUIRE(constraints.size() == result.constraints.size());
    double left = 0;
    for (std::size_t i = 0; i < constraints.size(); ++i) {
        const auto& constraint = result.constraints[i];
        CHECK(constraints[i].index == std::int64_t(i));
        CHECK(constraints[i].kind == std::int64_t(constraint.kind));
        CHECK(constraints[i].step == constraint.step);
        CHECK(constraints[i].target == constraint.target);
        CHECK(constraints[i].weight == doctest::Approx(constraint.weight));
        CHECK(constraints[i].fiberA == builder.graph.fibers[std::size_t(constraint.a)].uuid);
        CHECK(constraints[i].arcB == doctest::Approx(constraint.arcB));
        CHECK(constraints[i].edgeUuid.empty() == (constraint.link < 0));
        CHECK(std::isnan(constraints[i].distance));
        CHECK(constraints[i].crossing.empty());
        CHECK(constraints[i].nodeA == result.constraintNodeA[i]);
        // The stored windings state the residual: the step the solve realized
        // against the target.
        CHECK(std::abs(double(constraints[i].windingB - constraints[i].windingA - constraints[i].target)) ==
              doctest::Approx(constraints[i].residual));
        left += constraints[i].residual;
    }
    CHECK(left == doctest::Approx(1.));
    ScaffoldCycleReport fromSolve, fromStore;
    const auto cycles = scaffoldContradictoryCycles(result, {}, 1, fromSolve);
    std::vector<std::string> cycleFibers;
    const auto storedCycles = scaffoldContradictoryCycles(constraints, {}, 1, fromStore, cycleFibers);
    REQUIRE(cycles.size() == 1);
    REQUIRE(storedCycles.size() == 1);
    CHECK(fromSolve.links == 3);
    CHECK(fromStore.links == 3);
    CHECK(cycleFibers.size() == 3);
    CHECK(storedCycles.front().constraints == cycles.front().constraints);
    CHECK(storedCycles.front().violation == 1);
    CHECK(storedCycles.front().cost == doctest::Approx(100.));
    CHECK(storedCycles.front().solvedCost == doctest::Approx(100.));
    REQUIRE(storedCycles.front().pieces.size() == 3);
    for (std::size_t i = 0; i < 3; ++i) {
        const auto& piece = storedCycles.front().pieces[i];
        CHECK(cycleFibers[std::size_t(piece.fiber)] ==
              builder.graph.fibers[std::size_t(cycles.front().pieces[i].fiber)].uuid);
        CHECK(piece.arcFrom == doctest::Approx(cycles.front().pieces[i].arcFrom));
    }

    const auto windings = readScaffoldWindings(reader, record.runUuid);
    REQUIRE(windings.size() == 3);
    for (std::size_t i = 0; i < builder.graph.fibers.size(); ++i) {
        const auto& entry = windings.at(builder.graph.fibers[i].uuid);
        CHECK(entry.winding == result.winding[i]);
        CHECK(entry.component == result.component[i]);
        CHECK(entry.family.value_or(-1) == std::int64_t(builder.graph.fibers[i].family));
    }
    CHECK(readScaffoldResiduals(reader, util::newUuid()).empty());

    const auto uv = readScaffoldUv(reader, record.runUuid);
    REQUIRE(uv.lines.size() == 2);
    const auto& line = uv.lines.at(builder.graph.fibers[h].uuid);
    CHECK(line.arc == layout.lines[0].arc);
    CHECK(line.u == layout.lines[0].u);
    CHECK(line.v == layout.lines[0].v);
    CHECK(uv.lines.at(builder.graph.fibers[v].uuid).v == layout.lines[1].v);
    REQUIRE(uv.widths.size() == 3);
    CHECK(uv.widths.at(-2) == 900.);
    CHECK(uv.widths.at(0) == 1010.);
    CHECK(runs.front().counts.at("uv_fibers") == 2);
    CHECK(runs.front().metrics.at("uv_max_mismatch") == doctest::Approx(3.5));
    CHECK(readScaffoldUv(reader, util::newUuid()).empty());
    std::error_code ignored;
    fs::remove_all(dir, ignored);
}
