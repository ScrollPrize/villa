#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include <vc_reader/tifxyz.hpp>
#include "../src/InpaintRimConsensus.hpp"
#include "../src/InpaintReference.hpp"

namespace {
struct Fill {
    static constexpr int size = 27;
    static constexpr int mid = size / 2;
    cv::Mat_<cv::Vec3f> points;
    cv::Mat_<uchar> filled;
    cv::Mat_<float> distance;

    explicit Fill(int radius = 2)
        : points(size, size), filled(size, size, uchar(0)), distance(size, size, 0.f)
    {
        for (int y = 0; y < size; ++y) {
            for (int x = 0; x < size; ++x) {
                const bool inside = std::abs(y - mid) <= radius && std::abs(x - mid) <= radius;
                points(y, x) = {float(x) * 20, float(y) * 20, inside ? 112.f : 100.f};
                filled(y, x) = inside ? 255 : 0;
                distance(y, x) = inside ? 5.f : 0.f;
            }
        }
    }
    size_t repair() { return vc::tracer::repairInpaintFromRim(points, filled, distance, 1.f); }
};
} // namespace

TEST_CASE("Inpaint rim consensus uses the initial fill and preserves its rim")
{
    Fill f;
    const auto before = f.points.clone();
    CHECK(f.repair() == 25);
    for (int y = 0; y < f.size; ++y)
        for (int x = 0; x < f.size; ++x)
            if (!f.filled(y, x))
                CHECK(f.points(y, x) == before(y, x));
    // Four agreeing rim pairs and no local prediction support. The move
    // saturates at four voxels even though the fill is twelve voxels high.
    CHECK(f.points(f.mid, f.mid)[2] == 108.f);
}

TEST_CASE("Inpaint rim consensus abstains when the prediction supports the fill")
{
    Fill f;
    f.distance.setTo(1.f);
    CHECK(f.repair() == 0);
}

TEST_CASE("Inpaint rim consensus keeps filled vertices valid on tifxyz reload")
{
    for (int axis : {0, 1}) {
        Fill f;
        for (int y = 0; y < f.size; ++y) {
            for (int x = 0; x < f.size; ++x) {
                const int radius = std::max(std::abs(x - f.mid), std::abs(y - f.mid));
                auto& p = f.points(y, x);
                p[2] = 100.f + 20.f * y;
                p[1 - axis] = 100.f + 20.f * x;
                p[axis] = radius <= 2 ? 0.25f : radius == 3 ? 1.f : 3.f;
            }
        }
        // All four curves give -2 at the centre. The half-step to -0.875
        // would invalidate it. The 16 moves closer to the rim are safe.
        CHECK(f.repair() == 16);
        CHECK(f.points(f.mid, f.mid)[axis] == 0.25f);
        for (const auto& p : f.points)
            CHECK(vcr::tifxyz::vertexValid(p.val));
    }
}

TEST_CASE("Inpaint rim consensus abstains when two rims disagree or lack a tangent")
{
    Fill f;
    for (int dx : {-4, -3, 3, 4})
        f.points(f.mid, f.mid + dx)[2] = 120.f;
    f.repair();
    CHECK(f.points(f.mid, f.mid)[2] == 112.f);
    Fill missing;
    missing.points(f.mid, f.mid + 4) = {-1.f, -1.f, -1.f};
    missing.repair();
    CHECK(missing.points(f.mid, f.mid)[2] == 112.f);
}

TEST_CASE("Inpaint rim consensus avoids long extrapolations and open runs")
{
    Fill large(8);
    CHECK(large.repair() == 0);
    Fill open;
    for (int x = open.mid; x < open.size; ++x)
        open.filled(open.mid, x) = 255;
    open.repair();
    CHECK(open.points(open.mid, open.mid)[2] == 112.f);
}

TEST_CASE("Inpaint rim consensus bounds the simultaneous change of triangle normals")
{
    cv::Mat_<cv::Vec3f> grid(4, 4, cv::Vec3f(-1, -1, -1));
    const cv::Point a(1,1), b(2,1), c(1,2);
    grid(a) = {0, 0, 10};
    grid(b) = {3, 0, 10};
    grid(c) = {0, 3, 10};
    // Either update alone has positive orientation. Together they reverse it.
    using vc::tracer::preservesRimOrientation;
    CHECK_FALSE(preservesRimOrientation(grid, b, {1, 2, 10}));
    CHECK_FALSE(preservesRimOrientation(grid, c, {2, 1, 10}));
    CHECK_FALSE(preservesRimOrientation(grid, b, {2, 0, 10}));
    CHECK(preservesRimOrientation(grid, b, {2.1f, 0, 10}));
    CHECK(preservesRimOrientation(grid, b, {3, 0, 14}));
    grid(c) = {1, 0, 10};
    CHECK_FALSE(preservesRimOrientation(grid, a, {0, 0, 11}));
}

TEST_CASE("Reference Inpaint preserves the traced rim, damps depth and handles reversed grids")
{
    Fill f;
    // At the edge of the filled area the normal tilts, so use a smaller
    // displacement there than the eight-voxel limit tested at the centre.
    for (auto& p : f.points) p[2] = std::min(p[2], 106.f);
    f.points(f.mid, f.mid)[2] = 108.f;
    const auto original = f.points.clone();
    cv::Mat_<cv::Vec3f> ref = f.points.clone();
    for (auto& p : ref) p[2] = 100.f;
    cv::flip(ref, ref, 1);
    const auto result = vc::tracer::repairInpaintFromReference(f.points, f.filled, ref);
    CHECK(result.accepted == 1);
    CHECK(result.moved == 25);
    CHECK(result.skipped == 0);
    for (int y = 0; y < f.size; ++y)
        for (int x = 0; x < f.size; ++x) {
            if (!f.filled(y,x)) CHECK(f.points(y,x) == original(y,x));
            CHECK(f.points(y,x)[2] >= 100.f);
        }
    CHECK(f.points(f.mid, f.mid) == cv::Vec3f(20*f.mid, 20*f.mid, 102));
    for (auto& p : ref) p[2] = 100.f;
    const auto again = vc::tracer::repairInpaintFromReference(f.points, f.filled, ref);
    CHECK(again.accepted == 1);
    CHECK(f.points(f.mid, f.mid)[2] == 100.5f);
}

TEST_CASE("Reference Inpaint leaves the entire hole alone when a match is unsafe")
{
    Fill f;
    for (auto& p : f.points) p[2] = std::min(p[2], 106.f);
    cv::Mat_<cv::Vec3f> ref = f.points.clone();
    for (auto& p : ref) p[2] = 100.f;
    const auto original = f.points.clone();
    const auto reject = [&](const cv::Mat_<cv::Vec3f>& mesh) {
        const auto result = vc::tracer::repairInpaintFromReference(f.points, f.filled, mesh);
        CHECK(result.accepted == 0);
        CHECK(result.skipped == 1);
        CHECK(result.moved == 0);
        CHECK(cv::norm(original, f.points, cv::NORM_INF) == 0);
    };
    auto missing = ref.clone();
    missing(f.mid+1, f.mid+1) = {-1,-1,-1};
    reject(missing);
    auto wrong = ref.clone();
    for (auto& p : wrong) p[2] += 6.f;
    reject(wrong);
    // Two distinct layers, and two different grid locations at the same depth.
    cv::Mat_<cv::Vec3f> sheets;
    cv::vconcat(ref, wrong, sheets);
    reject(sheets);
    cv::vconcat(ref, ref, sheets);
    reject(sheets);
    cv::Mat_<cv::Vec3f> invalid = ref.clone();
    for (auto& p : invalid) p[0] = std::numeric_limits<float>::infinity();
    reject(invalid);
}

TEST_CASE("Both reference diagonals must agree and hits on shared edges count once")
{
    using vc::tracer::inpaint_reference::Ray;
    Ray r{{0,0}, {0,0,10}, {0,0,1}};
    r.hits[0].add(1, {1,1}, 1, 1);
    r.hits[0].add(1, {1,1}, 1, 1);
    CHECK_FALSE(r.usable());
    r.hits[1].add(3, {1,1}, 1, 1);
    CHECK(r.usable());
    r.hits[1].depth = 3.01;
    CHECK_FALSE(r.usable());
    r.hits[1].depth = 3;
    r.hits[1].add(3, {1,1}, .8, 1);
    CHECK_FALSE(r.usable());
}

TEST_CASE("A rejected component cannot cancel a different valid repair")
{
    Fill f(0);
    f.points(f.mid,f.mid)[2] = 108.f;
    f.filled(6,6) = 255;
    auto ref = f.points.clone();
    for (auto& p : ref) p[2] = 100.f;
    ref(6,6) = {-1,-1,-1};
    auto result = vc::tracer::repairInpaintFromReference(f.points, f.filled, ref);
    CHECK(result.accepted == 1);
    CHECK(result.skipped == 1);
    CHECK(result.moved == 1);
    CHECK(f.points(6,6)[2] == 100.f);
    CHECK(f.points(f.mid,f.mid)[2] == 102.f);
}

TEST_CASE("A separate fragment inside a reference gap cannot borrow its rim")
{
    Fill f(0);
    for (auto& p : f.points) p[2] = 100.f;
    cv::Mat_<cv::Vec3f> ref(f.size + 4, f.size, cv::Vec3f(-1,-1,-1));
    f.points.copyTo(ref.rowRange(0,f.size));
    ref(f.mid,f.mid) = {-1,-1,-1};
    // No ray is ambiguous. Only the centre ray hits this disconnected island.
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            ref(f.size + 1 + i,j) = {float(f.mid*20 + 4*(j-1)), float(f.mid*20 + 4*(i-1)), 106.f};
    const auto report = vc::tracer::repairInpaintFromReference(f.points, f.filled, ref);
    CHECK(report.skipped == 1);
    CHECK(report.moved == 0);
    CHECK(f.points(f.mid,f.mid)[2] == 100.f);
}

TEST_CASE("One large depth disagreement defers the whole reference repair")
{
    Fill f;
    for (auto& p : f.points) p[2] = std::min(p[2], 106.f);
    f.points(f.mid, f.mid)[2] = 108.01f;
    const auto original = f.points.clone();
    auto other = f.points.clone();
    for (auto& p : other) p[2] = 100.f;
    const auto result = vc::tracer::repairInpaintFromReference(f.points, f.filled, other);
    CHECK(result.skipped == 1);
    CHECK(result.largeDisagreements == 1);
    REQUIRE(result.regions.size() == 1);
    CHECK(result.regions.front().decision == vc::tracer::InpaintTransfer::Region::LargeDisagreement);
    CHECK(result.regions.front().bounds == cv::Rect(f.mid-2, f.mid-2, 5, 5));
    CHECK(result.moved == 0);
    CHECK(cv::norm(original, f.points, cv::NORM_INF) == 0);
}
