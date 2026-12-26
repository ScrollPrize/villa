#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "vc/fiber_graph/CrossingPlanes.hpp"

#include <cmath>
#include <vector>

using namespace vc::fiber_graph;
using vc::geometry::Point;

namespace
{

struct Line {
    std::vector<Point> points;
    std::vector<double> arcs;
    mutable std::vector<double> xyz;
    CrossingPlaneLine view() const
    {
        xyz.clear();
        for (const auto& point : points) xyz.insert(xyz.end(), point.begin(), point.end());
        return {xyz, arcs};
    }
    double arcNear(const Point& p) const
    {
        std::size_t best = 0;
        double least = 1e300;
        for (std::size_t k = 0; k < points.size(); ++k) {
            const double d = std::hypot(points[k][0] - p[0], points[k][1] - p[1], points[k][2] - p[2]);
            if (d < least) {
                least = d;
                best = k;
            }
        }
        return arcs[best];
    }
};

template <typename F> Line lineOf(F&& point)
{
    Line line;
    for (int k = -1000; k <= 1000; ++k) {
        line.points.push_back(point(double(k)));
        const auto n = line.points.size();
        line.arcs.push_back(n == 1 ? 0.0
                                   : line.arcs.back() + std::hypot(line.points[n - 1][0] - line.points[n - 2][0],
                                                                   line.points[n - 1][1] - line.points[n - 2][1],
                                                                   line.points[n - 1][2] - line.points[n - 2][2]));
    }
    return line;
}

// The sheet is the plane y = const. The H fiber runs along x below the sheet
// and dips away from the V fiber; the V fiber runs along z above it and
// bulges away. Both bends are offset from the crossing at x = 0, z = 0, so
// the closest approach in space is not there.
double bump(const double s, const double centre) { return 30.0 * std::exp(-0.5 * (s - centre) * (s - centre) / (60.0 * 60.0)); }
const Line horizontal = lineOf([](const double s) { return Point{s, -20.0 - bump(s, 50.0), 0.0}; });
const Line vertical = lineOf([](const double s) { return Point{0.0, 20.0 + bump(s, -40.0), s}; });

} // namespace

TEST_CASE("Two fibers bending around each other cross where they do seen along the sheet normal")
{
    for (const double startH : {-120.0, 0.0, 150.0})
        for (const double startV : {-150.0, 60.0}) {
            const auto found = crossingByFiberPlanes(horizontal.view(), vertical.view(),
                                                     horizontal.arcNear({startH, -20.0, 0.0}),
                                                     vertical.arcNear({0.0, 20.0, startV}));
            CHECK(found.converged);
            CHECK(std::abs(found.pointA[0]) < 1.0);
            CHECK(std::abs(found.pointB[2]) < 1.0);
            CHECK(std::abs(std::abs(found.sheetNormal[1]) - 1.0) < 1e-3);
            CHECK(found.gap > 40.0);
            CHECK(found.lateral < 1.0);
            CHECK(found.planeAngle > 89.0);
            CHECK(found.missA == 0.0);
            CHECK(found.missB == 0.0);
        }
}

TEST_CASE("A fiber ending short of the other's plane takes its end, and the distance left is reported")
{
    // A straight H fiber that stops 15 voxels before the V fiber's plane x = 0.
    Line ending;
    for (int k = -1000; k <= -15; ++k) {
        ending.points.push_back({double(k), -20.0, 0.0});
        ending.arcs.push_back(double(k + 1000));
    }
    const auto found = crossingByFiberPlanes(ending.view(), vertical.view(), ending.arcs.back() - 40.0,
                                             vertical.arcNear({0.0, 20.0, 30.0}));
    CHECK(found.converged);
    CHECK(found.arcA == doctest::Approx(ending.arcs.back()));
    CHECK(found.missA == doctest::Approx(15.0).epsilon(0.05));
    CHECK(found.missB == 0.0);
    CHECK(std::abs(found.pointB[2]) < 2.0);
}
