#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "vc/fiber_tracer/FiberUvSolve.hpp"

#include <cmath>

using namespace vc::fiber_tracer;

namespace
{

// Three windings of 1000 voxels and three fibers: an H fiber along winding 1
// at height 500, and two V fibers crossing it. `shift` moves the measured
// turn fraction of the second V fiber away from where its crossing puts it.
FiberUvProblem crossingProblem(const double shift)
{
    FiberUvProblem problem;
    problem.initialWidth = {1000.0, 1000.0, 1000.0, 1000.0};
    problem.family = {0, 1, 1};
    problem.winding = {1, 1, 1};
    problem.phase = {0.2, 0.5, 0.8 + shift};
    problem.z = {500.0, 300.0, 100.0};
    // H at arc 300 is at U = 1500 (winding 1, fraction 0.5); at arc 600 at
    // U = 1800. The V fibers reach height 500 at arc 200 and 400.
    problem.a = {0, 0};
    problem.b = {1, 2};
    problem.arcA = {300.0, 600.0};
    problem.arcB = {200.0, 400.0};
    problem.parallel = {0, 0};
    problem.target = {0, 0};
    for (std::int64_t fiber = 0; fiber < 3; ++fiber)
        for (const double arc : {0.0, 600.0}) {
            problem.sampleOwner.push_back(fiber);
            problem.sampleArc.push_back(arc);
            const bool horizontal = problem.family[std::size_t(fiber)] == 0;
            problem.samplePhase.push_back(problem.phase[std::size_t(fiber)] + (horizontal ? arc / 1000.0 : 0.0));
            problem.sampleZ.push_back(problem.z[std::size_t(fiber)] + (horizontal ? 0.0 : arc));
        }
    return problem;
}

} // namespace

TEST_CASE("A layout that already meets every crossing is left where it is")
{
    for (const auto backend : {FiberUvBackend::GaussNewton, FiberUvBackend::Ceres}) {
        FiberUvOptions options;
        options.backend = backend;
        const auto result = solveFiberUv(crossingProblem(0.0), options);
        CHECK(result.initial.total() < 1e-12);
        CHECK(result.final.total() < 1e-12);
        CHECK(result.u[0] == doctest::Approx(1200.0));
        CHECK(result.u[1] == doctest::Approx(1500.0));
        CHECK(result.v[1] == doctest::Approx(300.0));
        // The H fiber as laid out: from its arc 0 to its far end, at one height.
        REQUIRE(result.lineU[0].size() == 2);
        CHECK(result.lineU[0][0] == doctest::Approx(1200.0));
        CHECK(result.lineU[0][1] == doctest::Approx(1800.0));
        CHECK(result.lineV[0][1] == doctest::Approx(500.0));
        CHECK(result.eventAtU[0] == doctest::Approx(1500.0));
        for (std::size_t e = 0; e < 2; ++e) {
            CHECK(std::abs(result.eventU[e]) < 1e-6);
            CHECK(std::abs(result.eventV[e]) < 1e-6);
        }
    }
}

TEST_CASE("Both backends bring a displaced fiber to its crossing and reach the same objective")
{
    FiberUvOptions options;
    options.backend = FiberUvBackend::GaussNewton;
    const auto problem = crossingProblem(0.1);
    const auto gaussNewton = solveFiberUv(problem, options);
    options.backend = FiberUvBackend::Ceres;
    const auto ceres = solveFiberUv(problem, options);
    // The fiber starts 100 voxels from its crossing.
    CHECK(gaussNewton.initial.meeting > 0.1);
    CHECK(gaussNewton.initial.total() == doctest::Approx(ceres.initial.total()));
    for (const auto* result : {&gaussNewton, &ceres}) {
        CHECK(result->final.total() < 1e-3 * result->initial.total());
        // The weak priors keep it a little short of the crossing.
        CHECK(std::abs(result->eventU[1]) < 5.0);
        CHECK(result->widths.size() == 4);
    }
    CHECK(gaussNewton.final.total() == doctest::Approx(ceres.final.total()).epsilon(1e-3));
    CHECK(gaussNewton.eventU[1] == doctest::Approx(ceres.eventU[1]).epsilon(1e-2));
}

TEST_CASE("A problem without a crossing inside one winding is refused")
{
    auto problem = crossingProblem(0.0);
    problem.target = {1, 1};
    CHECK_THROWS_AS(solveFiberUv(problem, FiberUvOptions{}), std::invalid_argument);
}

TEST_CASE("A contact known to a range costs nothing between its crossings")
{
    // The first V fiber meets the H fiber twice: at U 1500 and height 500
    // with its arc 200, and at U 1600 with its arc 260. Its measured place,
    // U 1550 and height 270 at arc 0, lies between the two.
    auto problem = crossingProblem(0.0);
    problem.phase[1] = 0.55;
    problem.z[1] = 270.0;
    for (const std::size_t s : {std::size_t(2), std::size_t(3)}) {
        problem.samplePhase[s] = 0.55;
        problem.sampleZ[s] = 270.0 + problem.sampleArc[s];
    }
    problem.a.push_back(0);
    problem.b.push_back(1);
    problem.arcA.push_back(400.0);
    problem.arcB.push_back(260.0);
    problem.parallel.push_back(0);
    problem.target.push_back(0);
    FiberUvOptions options;
    options.backend = FiberUvBackend::Ceres;
    const auto each = solveFiberUv(problem, options);
    CHECK(each.final.meeting > 1e-3);

    problem.group = {0, -1, 0};
    const auto ranged = solveFiberUv(problem, options);
    CHECK(ranged.final.total() < 1e-12);
    CHECK(ranged.u[1] == doctest::Approx(1550.0));
    CHECK(ranged.v[1] == doctest::Approx(270.0));
    CHECK(ranged.eventU[0] * ranged.eventU[2] < 0.0);
    CHECK(ranged.eventV[0] * ranged.eventV[2] < 0.0);

    // Outside the range the nearest crossing pulls: measured at U 1700.
    problem.phase[1] = 0.7;
    problem.samplePhase[2] = problem.samplePhase[3] = 0.7;
    const auto outside = solveFiberUv(problem, options);
    CHECK(outside.u[1] - outside.u[0] == doctest::Approx(400.0).epsilon(0.01));

    options.backend = FiberUvBackend::GaussNewton;
    CHECK_THROWS_AS(solveFiberUv(problem, options), std::invalid_argument);
}
