#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "vc/core/util/InterpolatedSurfaceIndex.hpp"
#include "vc/core/util/QuadSurface.hpp"
#include "vc/core/util/SurfaceQuerySet.hpp"

#include <cmath>
#include <limits>
#include <memory>
#include <random>
#include <vector>

namespace {

// A 10-voxel grid, flat but for one strongly lifted vertex: next to it the bicubic
// patches that coord() samples bulge well away from the cells' triangles.
cv::Mat_<cv::Vec3f> warpedGrid()
{
    cv::Mat_<cv::Vec3f> points(8, 8);
    for (int r = 0; r < points.rows; ++r)
        for (int c = 0; c < points.cols; ++c) points(r, c) = {10.f * c, 10.f * r, 100.f};
    points(3, 3)[2] = 125.f;
    points(3, 4)[2] = 88.f;
    points(4, 3) += cv::Vec3f(6.f, -4.f, 8.f);
    return points;
}

struct Truth {
    float distance = std::numeric_limits<float>::infinity();
    cv::Vec3f point;
};

// Dense sampling of coord() over every valid cell: an upper bound on the true
// nearest distance, within a small fraction of a voxel of it.
Truth bruteForce(QuadSurface& surface, const cv::Vec3f& q)
{
    const auto* points = surface.rawPointsPtr();
    Truth best;
    constexpr int n = 80;
    for (int r = 0; r + 1 < points->rows; ++r)
        for (int c = 0; c + 1 < points->cols; ++c) {
            if (!surface.isQuadValid(r, c)) continue;
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < n; ++i) {
                    const cv::Vec3f ptr = surface.gridToPtr({c + (i + 0.5f) / n, r + (j + 0.5f) / n});
                    const cv::Vec3f p = surface.coord(ptr);
                    if (p == cv::Vec3f(-1, -1, -1)) continue;
                    const float d = static_cast<float>(cv::norm(p - q));
                    if (d < best.distance) best = {d, p};
                }
        }
    return best;
}

void checkConsistent(QuadSurface& surface, const InterpolatedSurfaceIndex::Hit& hit, const cv::Vec3f& q)
{
    // The point the caller uses is coord(ptr), and the distance is measured to it.
    const cv::Vec3f sampled = surface.coord(hit.ptr);
    CHECK(sampled == hit.point);
    CHECK(sampled != cv::Vec3f(-1, -1, -1));
    CHECK(std::abs(static_cast<float>(cv::norm(sampled - q)) - hit.distance) < 1e-4f);
}

}  // namespace

TEST_CASE("nearest point is measured on the interpolated surface, not on the triangles")
{
    auto surface = std::make_shared<QuadSurface>(warpedGrid(), cv::Vec2f(1, 1));
    InterpolatedSurfaceIndex index(*surface);
    REQUIRE(index.patchCount() == 49);
    SurfaceQuerySet triangles;
    triangles.rebuild({surface});

    std::mt19937 rng(1914);
    std::uniform_real_distribution<float> cell(1.0f, 6.0f), offset(-3.0f, 3.0f);
    int disagreeing = 0;
    for (int k = 0; k < 150; ++k) {
        const cv::Vec3f on = surface->coord(surface->gridToPtr({cell(rng), cell(rng)}));
        REQUIRE(on != cv::Vec3f(-1, -1, -1));
        const cv::Vec3f q = on + cv::Vec3f(offset(rng), offset(rng), offset(rng));
        const Truth truth = bruteForce(*surface, q);
        const auto hit = index.nearest(q, 250.0f);
        REQUIRE(hit);
        checkConsistent(*surface, *hit, q);
        CHECK(hit->distance <= truth.distance + 0.05f);
        CHECK(hit->distance >= truth.distance - 0.2f);

        SurfaceQuerySet::PointQuery query{q, 250.0f, {surface}};
        const auto tri = triangles.locate(query);
        REQUIRE(tri);
        const float sampledAtTriangleHit = static_cast<float>(cv::norm(surface->coord(tri->ptr) - q));
        if (std::abs(tri->distance - truth.distance) > 1.0f || sampledAtTriangleHit > truth.distance + 1.0f)
            ++disagreeing;
    }
    // The case the index exists for: the triangle lookup is off by more than a voxel.
    CHECK(disagreeing >= 10);
}

TEST_CASE("cells next to holes keep their hits, and the cutoff uses the returned point")
{
    auto points = warpedGrid();
    for (int r = 4; r < 8; ++r)
        for (int c = 5; c < 8; ++c) points(r, c) = {-1.f, -1.f, -1.f};
    points(0, 0) = {-1.f, -1.f, -1.f};
    auto surface = std::make_shared<QuadSurface>(points, cv::Vec2f(1, 1));
    InterpolatedSurfaceIndex index(*surface);

    std::mt19937 rng(7);
    std::uniform_real_distribution<float> along(0.0f, 1.0f), offset(-2.0f, 2.0f);
    for (int k = 0; k < 60; ++k) {
        // On the cells that border the hole, up to their shared edge with it.
        const int row = 3 + int(along(rng) * 4.0f) % 4;
        const cv::Vec2f grid(3.0f + along(rng), std::min(row + along(rng), 6.999f));
        const cv::Vec3f on = surface->coord(surface->gridToPtr(grid));
        if (on == cv::Vec3f(-1, -1, -1)) continue;
        const cv::Vec3f q = on + cv::Vec3f(offset(rng), offset(rng), offset(rng));
        const Truth truth = bruteForce(*surface, q);
        const auto hit = index.nearest(q, 250.0f);
        REQUIRE(hit);
        checkConsistent(*surface, *hit, q);
        CHECK(hit->distance <= truth.distance + 0.05f);
    }

    // A point on the far edge of a cell whose neighbour is a hole.
    const cv::Vec3f edge = surface->coord(surface->gridToPtr({3.999f, 5.5f}));
    REQUIRE(edge != cv::Vec3f(-1, -1, -1));
    const auto hit = index.nearest(edge + cv::Vec3f(0.5f, 0, 0), 4.0f);
    REQUIRE(hit);
    checkConsistent(*surface, *hit, edge + cv::Vec3f(0.5f, 0, 0));
    CHECK(hit->distance < 0.6f);
}

TEST_CASE("max_distance: inclusive cutoff, none when not positive")
{
    cv::Mat_<cv::Vec3f> flat(4, 4);
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) flat(r, c) = {10.f * c, 10.f * r, 100.f};
    QuadSurface surface(flat, {1, 1});
    InterpolatedSurfaceIndex index(surface);
    const cv::Vec3f q(15.f, 15.f, 110.f);
    CHECK_FALSE(index.nearest(q, 9.5f));
    REQUIRE(index.nearest(q, 10.5f));
    CHECK(index.nearest(q, 10.5f)->distance == doctest::Approx(10.0f).epsilon(1e-4));
    // As on main: no cutoff when max_distance <= 0, however far the point is.
    const cv::Vec3f far(15.f, 15.f, 5100.f);
    REQUIRE(index.nearest(far, 0.0f));
    CHECK(index.nearest(far, 0.0f)->distance == doctest::Approx(5000.0f).epsilon(1e-4));
    REQUIRE(index.nearest(far, -1.0f));
    CHECK_FALSE(index.nearest(far, 250.0f));
}

TEST_CASE("bilinear surfaces are searched the same way")
{
    auto surface = std::make_shared<QuadSurface>(warpedGrid(), cv::Vec2f(1, 1));
    surface->setInterpolation(vcr::grid::Interpolation::Linear);
    InterpolatedSurfaceIndex index(*surface);
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> cell(1.0f, 6.0f), offset(-3.0f, 3.0f);
    for (int k = 0; k < 40; ++k) {
        const cv::Vec3f on = surface->coord(surface->gridToPtr({cell(rng), cell(rng)}));
        const cv::Vec3f q = on + cv::Vec3f(offset(rng), offset(rng), offset(rng));
        const auto hit = index.nearest(q, 250.0f);
        REQUIRE(hit);
        checkConsistent(*surface, *hit, q);
        CHECK(hit->distance <= bruteForce(*surface, q).distance + 0.05f);
    }
}
