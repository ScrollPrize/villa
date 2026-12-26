#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "vc/core/util/InterpolatedSurfaceIndex.hpp"
#include "vc/core/util/QuadSurface.hpp"
#include "vc/core/util/SurfaceQuerySet.hpp"

#include <algorithm>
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
// `cells` limits the search to those cells (by default all of them).
Truth bruteForce(QuadSurface& surface, const cv::Vec3f& q, cv::Rect cells = {})
{
    const auto* points = surface.rawPointsPtr();
    if (cells.empty()) cells = {0, 0, points->cols - 1, points->rows - 1};
    Truth best;
    constexpr int n = 80;
    for (int r = cells.y; r < cells.y + cells.height; ++r)
        for (int c = cells.x; c < cells.x + cells.width; ++c) {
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

namespace {

cv::Mat_<cv::Vec3f> planarGrid(int rows, int cols, float spacing)
{
    cv::Mat_<cv::Vec3f> points(rows, cols);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) points(r, c) = {spacing * c, spacing * r, 100.f};
    return points;
}

// The nearest point of a plane z = 100 restricted to the closed union of the valid cells
// (the supremum coord() approaches; at a hole's edge it is approached, not reached).
float planarTruth(const cv::Mat_<cv::Vec3f>& points, float spacing, const cv::Vec3f& q)
{
    float best = std::numeric_limits<float>::infinity();
    const auto valid = [&](int r, int c) { return points(r, c) != cv::Vec3f(-1, -1, -1); };
    for (int r = 0; r + 1 < points.rows; ++r)
        for (int c = 0; c + 1 < points.cols; ++c) {
            if (!valid(r, c) || !valid(r, c + 1) || !valid(r + 1, c) || !valid(r + 1, c + 1)) continue;
            const float x = std::clamp(q[0], spacing * c, spacing * (c + 1));
            const float y = std::clamp(q[1], spacing * r, spacing * (r + 1));
            best = std::min(best, static_cast<float>(cv::norm(cv::Vec3f(x, y, 100.f) - q)));
        }
    return best;
}

}  // namespace

TEST_CASE("a planar 3x3 grid with one missing corner: hits at the hole's corner and edges")
{
    // coord() reads the cell at floor(position): at the far edge or corner of a cell, that
    // is the neighbour. Where the neighbour is the hole, the returned point must still be
    // one coord() samples, and as near as coord() can get to the limit point.
    constexpr float spacing = 20.f;
    for (const cv::Point missing : {cv::Point(0, 0), cv::Point(2, 0), cv::Point(0, 2), cv::Point(2, 2)}) {
        CAPTURE(missing);
        auto points = planarGrid(3, 3, spacing);
        points(missing.y, missing.x) = {-1.f, -1.f, -1.f};
        QuadSurface surface(points, {1, 1});
        InterpolatedSurfaceIndex index(surface);
        REQUIRE(index.patchCount() == 3);
        // Above every vertex, at heights up to just under the cutoff, and beside the hole.
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                for (const cv::Vec3f offset : {cv::Vec3f(0, 0, 0.01f), cv::Vec3f(0, 0, 1.f), cv::Vec3f(0, 0, 3.99f),
                                               cv::Vec3f(1.5f, 1.5f, 0.5f), cv::Vec3f(-1.5f, 1.5f, 0.5f),
                                               cv::Vec3f(1.5f, -1.5f, 0.5f), cv::Vec3f(2.5f, 2.5f, 0.8f)}) {
                    const cv::Vec3f q = cv::Vec3f(spacing * c, spacing * r, 100.f) + offset;
                    CAPTURE(q);
                    const float truth = planarTruth(points, spacing, q);
                    const auto hit = index.nearest(q, 4.0f);
                    if (truth > 3.995f) continue;
                    REQUIRE(hit);
                    checkConsistent(surface, *hit, q);
                    CHECK(hit->distance <= truth + 1e-3f);
                    CHECK(hit->distance >= truth - 1e-3f);
                }
    }
}

TEST_CASE("a stretched cell's corner beside a hole stays within the cutoff")
{
    // As on PHerc1447 z_dbg_gen_00320 near (5110.5, 3127.4, 11286.7): the corner vertex is
    // part of one valid cell only, and that cell is hundreds of voxels wide, so any fixed
    // inset from the corner moves the sample by voxels.
    for (const float spacing : {400.f, 20.f}) {
        CAPTURE(spacing);
        auto points = planarGrid(3, 3, spacing);
        points(0, 2) = points(2, 0) = points(2, 2) = {-1.f, -1.f, -1.f};
        QuadSurface surface(points, {1, 1});
        InterpolatedSurfaceIndex index(surface);
        REQUIRE(index.patchCount() == 1);
        const cv::Vec3f corner(spacing, spacing, 100.f);
        const cv::Vec3f q = corner + cv::Vec3f(2.5f, 2.5f, 0.8f);
        const float truth = static_cast<float>(cv::norm(q - corner));  // 3.625
        const auto hit = index.nearest(q, 4.0f);
        REQUIRE(hit);
        checkConsistent(surface, *hit, q);
        CHECK(hit->distance <= truth + 1e-3f);
    }
}

TEST_CASE("pointers far from the grid's origin: the retry checks the sample, not the grid position")
{
    // gridToPtr() subtracts the grid's centre; with many columns the pointer of a cell
    // near column 0 is large, and grid positions a few floats inside a cell round back to
    // its edge in coord(). A retry that stops where the position looks inside the cell
    // reads the hole there.
    constexpr float spacing = 20.f;
    auto points = planarGrid(4, 4000, spacing);
    for (int r = 2; r < 4; ++r)
        for (int c = 6; c < 9; ++c) points(r, c) = {-1.f, -1.f, -1.f};
    QuadSurface surface(points, {1, 1});
    InterpolatedSurfaceIndex index(surface);
    std::vector<cv::Vec3f> queries;
    for (const float d : {0.f, 0.25f, 1.f, 2.f}) {
        for (const float y : {25.f, 30.f, 40.6f, 50.f}) queries.push_back({spacing * 5 + d, y, 100.5f});
        for (const float x : {110.f, 130.f, 150.f, 170.f}) queries.push_back({x, spacing + d, 100.5f});
    }
    for (const cv::Vec3f& q : queries) {
        CAPTURE(q);
        const float truth = planarTruth(points, spacing, q);
        REQUIRE(truth < 3.0f);
        const auto hit = index.nearest(q, 4.0f);
        REQUIRE(hit);
        checkConsistent(surface, *hit, q);
        // the pointer's own resolution here: ~1e-4 of a cell, 2e-3 voxels
        CHECK(hit->distance <= truth + 1e-2f);
    }
}

TEST_CASE("wide and tall grids: cells beside holes keep their patches, and the fit uses the sampled positions")
{
    // From column (or row) 16384 on, a float has 1/512 of a cell of resolution, so a
    // fitting position 1/1024 short of a cell's far edge rounds onto that edge and
    // reads the next cell. Where that cell is a hole the valid cell was dropped, and
    // elsewhere the net was fitted to the wrong positions. A 3x3 block of curved,
    // valid cells with holes all around, near the origin and far out on each axis.
    constexpr float spacing = 20.f;
    for (const int far : {16, 16384, 40000}) {
        for (const bool alongRows : {false, true}) {
            CAPTURE(far);
            CAPTURE(alongRows);
            const int c0 = alongRows ? 1 : far - 1, r0 = alongRows ? far - 1 : 1;
            cv::Mat_<cv::Vec3f> points(r0 + 5, c0 + 5, cv::Vec3f(-1.f, -1.f, -1.f));
            for (int r = r0; r < r0 + 4; ++r)
                for (int c = c0; c < c0 + 4; ++c) {
                    const float x = float(c - c0), y = float(r - r0);
                    points(r, c) = {spacing * x, spacing * y, 100.f + 3.f * (x - 1.5f) * (x - 1.5f) - 2.f * x * y};
                }
            QuadSurface surface(points, {1, 1});
            InterpolatedSurfaceIndex index(surface);
            REQUIRE(index.patchCount() == 9);
            int checked = 0;
            for (int j = 0; j < 3; ++j)
                for (int i = 0; i < 3; ++i)
                    for (const cv::Vec2f uv : {cv::Vec2f(0.5f, 0.5f), cv::Vec2f(0.97f, 0.5f), cv::Vec2f(0.5f, 0.97f),
                                               cv::Vec2f(0.99f, 0.99f), cv::Vec2f(0.3f, 0.8f)}) {
                        const cv::Vec3f on =
                            surface.coord(surface.gridToPtr({float(c0 + i) + uv[0], float(r0 + j) + uv[1]}));
                        REQUIRE(on != cv::Vec3f(-1, -1, -1));
                        const cv::Vec3f q = on + cv::Vec3f(0.3f, -0.2f, 1.5f);
                        CAPTURE(q);
                        const Truth truth = bruteForce(surface, q, {c0, r0, 3, 3});  // the only valid cells
                        const auto hit = index.nearest(q, 4.0f);
                        REQUIRE(hit);
                        checkConsistent(surface, *hit, q);
                        // A net fitted at the nominal offsets instead of the sampled ones is up
                        // to 8e-4 voxel off here at 40000; the sampled offsets give 0.
                        CHECK(hit->distance <= truth.distance + 2e-4f);
                        ++checked;
                    }
            CHECK(checked == 45);
        }
    }
}
