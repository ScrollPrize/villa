// The fiber cache on a synthetic scroll: an Archimedean spiral around a vertical umbilicus, H fibers along the
// spiral at constant z, V fibers along z a few voxels outside the sheet. The device copy is checked when
// VC_TEST_CUDA_DEVICE names a CUDA device.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "vc/fiber_graph/FiberCacheBuild.hpp"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <numbers>
#include <unistd.h>

using namespace vc::fiber_graph;
using vc::fiber_tracer::FiberStripSample;
using vc::geometry::FiberCacheView;

namespace {

constexpr double kAxisX = 1000., kAxisY = 1000., kInner = 100., kPitch = 40., kSeamAngle = -std::numbers::pi / 2;
constexpr double kVOffset = 3.;  // V fibers lie this far outside their sheet

// The spiral sheet at coil c (winding + phase, handedness +1): angle seam + 2 pi c, radius inner + pitch c.
cv::Vec3d spiral(double c, double z, double extra = 0.)
{
    const double angle = kSeamAngle + 2 * std::numbers::pi * c, r = kInner + kPitch * c + extra;
    return {kAxisX + r * std::cos(angle), kAxisY + r * std::sin(angle), z};
}
// Inward unit normal there (toward the axis, perpendicular to the sheet).
cv::Vec3d inward(double c)
{
    const double angle = kSeamAngle + 2 * std::numbers::pi * c, r = kInner + kPitch * c;
    // Tangent of the spiral d/dc, normal is it turned toward the axis.
    const cv::Vec3d tangent{kPitch * std::cos(angle) - 2 * std::numbers::pi * r * std::sin(angle),
                            kPitch * std::sin(angle) + 2 * std::numbers::pi * r * std::cos(angle), 0.};
    cv::Vec3d n{tangent[1], -tangent[0], 0.};
    n /= cv::norm(n);
    const cv::Vec3d toAxis{-std::cos(angle), -std::sin(angle), 0.};
    return n.dot(toAxis) > 0 ? n : -n;
}
// The coil of a point near the spiral: its phase from the angle, its winding from the radius.
double coilOf(const float p[3], double extra = 0.)
{
    double phase = std::fmod(std::atan2(p[1] - kAxisY, p[0] - kAxisX) - kSeamAngle, 2 * std::numbers::pi) / (2 * std::numbers::pi);
    if (phase < 0) phase += 1;
    const double r = std::hypot(p[0] - kAxisX, p[1] - kAxisY) - extra;
    return std::round((r - kInner) / kPitch - phase) + phase;
}

std::vector<FiberCacheFiber> scroll()
{
    std::vector<FiberCacheFiber> fibers;
    // H: from coil c0 over 2.5 turns at several heights; samples every ~8 voxels of arc.
    for (const double z : {40., 300., 700.})
        for (const double c0 : {0.3, 2.6, 5.1}) {
            FiberCacheFiber f;
            f.family = 0;
            f.winding = int64_t(std::floor(c0));
            double arc = 0.;
            cv::Vec3d previous = spiral(c0, z);
            for (double c = c0; c < c0 + 2.5; c += 8. / (2 * std::numbers::pi * (kInner + kPitch * c))) {
                const auto p = spiral(c, z);
                arc += cv::norm(p - previous);
                previous = p;
                f.samples.push_back({arc, p, inward(c), {0., 0., 0.}});
            }
            fibers.push_back(std::move(f));
        }
    // V: vertical at a few coils, from z 0 to 900, kVOffset outside the sheet.
    for (const double c : {1.25, 3.6, 6.4}) {
        FiberCacheFiber f;
        f.family = 1;
        f.winding = int64_t(std::floor(c));
        for (double z = 0.; z <= 900.; z += 8.) f.samples.push_back({z, spiral(c, z, kVOffset), inward(c), {0., 0., 0.}});
        fibers.push_back(std::move(f));
    }
    return fibers;
}

vc::geometry::WindingSeam seam()
{
    const std::vector<vc::geometry::Point> axis{{kAxisX, kAxisY, -100.}, {kAxisX, kAxisY, 2000.}};
    return vc::geometry::WindingSeam(axis, kSeamAngle, 1);
}

FiberCacheView view(const vc::geometry::FiberCacheArrays& a)
{
    FiberCacheView v;
    v.blocks = a.blocks.data(); v.blockCount = int64_t(a.blocks.size());
    v.hXyz = a.hXyz.data(); v.hNormal = a.hNormal.data(); v.hWinding = a.hWinding.data(); v.hCount = int64_t(a.hWinding.size());
    v.vXyz = a.vXyz.data(); v.vNormal = a.vNormal.data(); v.vWinding = a.vWinding.data(); v.vLift = a.vLift.data();
    v.vCount = int64_t(a.vWinding.size());
    v.hFiber = a.hFiber.data(); v.vFiber = a.vFiber.data();
    return v;
}

}  // namespace

TEST_CASE("windings, seam sides, umbilicus blocks, lift and precision")
{
    const auto fibers = scroll();
    FiberCacheBuildOptions options;
    options.spacing = 8.;
    options.liftReach = 20.;
    options.workers = 4;
    nlohmann::json report;
    const auto arrays = buildFiberCacheArrays(fibers, seam(), options, &report);
    const auto v = view(arrays);
    REQUIRE(v.hCount > 1000);
    REQUIRE(v.vCount > 200);
    CHECK(report["umbilicus_blocks_dropped"].get<int>() > 0);
    CHECK(report["seam_blocks"].get<int>() > 0);
    CHECK(report["points_in_umbilicus_blocks"]["h"].get<int>() > 0);

    int64_t seamEntries = 0, checked = 0;
    double worstNormal = 0.;
    for (int64_t b = 0; b < v.blockCount; ++b) {
        const auto& block = v.blocks[b];
        // The umbilicus (x = y = 1000) is in blocks ix = iy = 3: none is kept.
        CHECK_FALSE((block.ix == 3 && block.iy == 3));
        // The seam runs from the axis toward -y: blocks ix = 3, iy < 3 are split.
        const bool seamBlock = block.ix == 3 && block.iy < 3;
        CHECK((block.side != 0) == seamBlock);
        seamEntries += block.side != 0;
        const auto checkPoint = [&](const uint16_t* xyz, const int16_t* normals, const int16_t* winding, int64_t i, double extra) {
            float p[3], n[3];
            FiberCacheView::position(block, xyz, i, p);
            FiberCacheView::normal(normals, i, n);
            const double c = coilOf(p, extra);
            const double phase = c - std::floor(c);
            if (block.side == 1) CHECK(phase < .5 + 1e-3);
            if (block.side == 2) CHECK(phase > .5 - 1e-3);
            // The winding is the coil's integer part (away from the seam itself, where rounding may put it either side).
            if (phase > 1e-3 && phase < 1 - 1e-3) { CHECK(winding[i] == int64_t(std::floor(c))); ++checked; }
            const auto expected = inward(c);
            worstNormal = std::max(worstNormal, cv::norm(cv::Vec3d(n[0], n[1], n[2]) - expected));
        };
        for (int64_t i = block.hFirst; i < block.hFirst + block.hCount; ++i) checkPoint(v.hXyz, v.hNormal, v.hWinding, i, 0.);
        for (int64_t i = block.vFirst; i < block.vFirst + block.vCount; ++i) checkPoint(v.vXyz, v.vNormal, v.vWinding, i, kVOffset);
    }
    CHECK(seamEntries > 0);
    CHECK(checked > (v.hCount + v.vCount) * 9 / 10);
    // The samples' own normals; the encoding adds 1e-4.
    CHECK(worstNormal < 0.02);

    // V points lie kVOffset outside their sheet: where an H fiber of their winding crosses the ribbon, the lift
    // (along the inward normal) is +kVOffset.
    int64_t lifted = 0;
    for (int64_t i = 0; i < v.vCount; ++i) {
        if (v.vLift[i] == vc::geometry::kFiberCacheNoLift) continue;
        ++lifted;
        CHECK(std::abs(v.vLift[i] * options.liftUnit - kVOffset) < 0.2);
    }
    CHECK(lifted > v.vCount / 2);
}

TEST_CASE("positions round-trip to 1/512 voxel")
{
    FiberCacheFiber f;
    f.family = 0;
    for (int i = 0; i <= 200; ++i) {
        const double t = i * 4.;
        f.samples.push_back({t * std::sqrt(1.25), {1300. + t, 1700. + 0.5 * t, 523.37}, {0., 0., 1.}, {0., 0., 0.}});
    }
    FiberCacheBuildOptions options;
    options.spacing = 3.;
    options.workers = 2;
    const std::vector<FiberCacheFiber> fibers{f};
    const auto arrays = buildFiberCacheArrays(fibers, seam(), options);
    const auto v = view(arrays);
    REQUIRE(v.hCount > 100);
    for (int64_t b = 0; b < v.blockCount; ++b)
        for (int64_t i = v.blocks[b].hFirst; i < v.blocks[b].hFirst + v.blocks[b].hCount; ++i) {
            float p[3];
            FiberCacheView::position(v.blocks[b], v.hXyz, i, p);
            // On the line: y - 1700 = (x - 1300) / 2, z constant.
            CHECK(std::abs((p[1] - 1700.) - 0.5 * (p[0] - 1300.)) < 1.5 / 512);
            CHECK(std::abs(p[2] - 523.37) < 1. / 512 + 1e-3);
        }
}

TEST_CASE("spacing keeps the samples nearest arc targets centred on the middle")
{
    // A straight H fiber, samples every 4 voxels over 400, and one of 40 voxels.
    const auto line = [](double length) {
        FiberCacheFiber f;
        f.family = 0;
        for (double t = 0.; t <= length + 1e-9; t += 4.) f.samples.push_back({t, {1300. + t, 1700., 523.}, {0., 1., 0.}, {0., 0., 0.}});
        return f;
    };
    FiberCacheBuildOptions options;
    options.spacing = 64.;
    options.workers = 2;
    const auto positions = [&](const FiberCacheFiber& f) {
        const auto arrays = buildFiberCacheArrays(std::vector<FiberCacheFiber>{f}, seam(), options);
        const auto v = view(arrays);
        std::vector<double> x;
        for (int64_t b = 0; b < v.blockCount; ++b)
            for (int64_t i = v.blocks[b].hFirst; i < v.blocks[b].hFirst + v.blocks[b].hCount; ++i) {
                float p[3];
                FiberCacheView::position(v.blocks[b], v.hXyz, i, p);
                x.push_back(p[0] - 1300.);
            }
        std::sort(x.begin(), x.end());
        return x;
    };
    // Middle 200; targets 200 + 64 k within [0, 400]: 8 .. 392, nearest samples 8, 72, ..., 392.
    const auto x = positions(line(400.));
    REQUIRE(x.size() == 7);
    for (std::size_t k = 0; k < x.size(); ++k) CHECK(std::abs(x[k] - (8. + 64. * double(k))) < 1e-2);
    // Shorter than the spacing: the middle sample alone.
    const auto y = positions(line(40.));
    REQUIRE(y.size() == 1);
    CHECK(std::abs(y[0] - 20.) < 1e-2);
}

TEST_CASE("every point carries its fiber's index")
{
    const auto fibers = scroll();
    FiberCacheBuildOptions options;
    options.spacing = 8.;
    options.liftReach = 20.;
    options.workers = 2;
    const auto arrays = buildFiberCacheArrays(fibers, seam(), options);
    const auto v = view(arrays);
    REQUIRE(v.hCount > 0);
    for (int vertical = 0; vertical < 2; ++vertical)
        for (int64_t b = 0; b < v.blockCount; ++b) {
            const auto& block = v.blocks[b];
            const int64_t first = vertical ? block.vFirst : block.hFirst, count = vertical ? block.vCount : block.hCount;
            for (int64_t i = first; i < first + count; ++i) {
                const int32_t f = (vertical ? v.vFiber : v.hFiber)[i];
                REQUIRE(f >= 0);
                REQUIRE(std::size_t(f) < fibers.size());
                CHECK(fibers[std::size_t(f)].family == vertical);
            }
        }
}

TEST_CASE("z range keeps only the slab")
{
    const auto fibers = scroll();
    FiberCacheBuildOptions options;
    options.spacing = 8.;
    options.liftReach = 20.;
    options.zRange = std::array<double, 2>{250., 350.};
    options.workers = 4;
    const auto arrays = buildFiberCacheArrays(fibers, seam(), options);
    const auto v = view(arrays);
    REQUIRE(v.hCount > 0);
    REQUIRE(v.vCount > 0);
    for (int64_t b = 0; b < v.blockCount; ++b) {
        for (int64_t i = v.blocks[b].hFirst; i < v.blocks[b].hFirst + v.blocks[b].hCount; ++i) {
            float p[3];
            FiberCacheView::position(v.blocks[b], v.hXyz, i, p);
            CHECK((p[2] >= 250. - 1e-3 && p[2] < 350.));
        }
    }
}

TEST_CASE("file round trip, and the device copy")
{
    const auto fibers = scroll();
    FiberCacheBuildOptions options;
    options.spacing = 8.;
    options.liftReach = 20.;
    options.workers = 4;
    const auto arrays = buildFiberCacheArrays(fibers, seam(), options);
    const auto path = std::filesystem::temp_directory_path() / ("test_fiber_cache_" + std::to_string(::getpid()) + ".vcfc");
    vc::geometry::writeFiberCache(path, arrays, options.spacing, options.liftUnit, "key text", "{}");
    const auto info = vc::geometry::readFiberCacheInfo(path);
    REQUIRE(info);
    CHECK(info->key == "key text");
    CHECK(info->hCount == int64_t(arrays.hWinding.size()));
    CHECK(info->payloadOffset % vc::geometry::kFiberCachePayloadAlign == 0);
    for (const auto offset : info->offsets) CHECK(offset % vc::geometry::kFiberCacheArrayAlign == 0);
    const auto host = vc::geometry::readFiberCache(path, 3);
    const auto expected = vc::geometry::fiberCacheChecksum(view(arrays));
    CHECK(vc::geometry::fiberCacheChecksum(host.view()) == expected);
    CHECK(expected.hPoints == int64_t(arrays.hWinding.size()));
    if (const char* device = std::getenv("VC_TEST_CUDA_DEVICE")) {
        const vc::geometry::FiberCacheDevice loaded(path, std::atoi(device), 3);
        CHECK(vc::geometry::fiberCacheChecksum(loaded) == expected);
    }
    std::filesystem::remove(path);
    CHECK_FALSE(vc::geometry::readFiberCacheInfo(path));
}
