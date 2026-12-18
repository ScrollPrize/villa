#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include "vc/core/util/SurfaceLocator.hpp"
#include "vc/core/util/SurfaceQuerySet.hpp"
#include "vc/core/util/QuadSurface.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <utility>
#include <vector>

namespace {

// A rolled sheet with holes: several windings, so a query has more than one
// layer to choose from, and vertices that are not part of the surface.
cv::Mat_<cv::Vec3f> rolledSheet(int rows, int cols)
{
    cv::Mat_<cv::Vec3f> points(rows, cols);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) {
            const float angle = 0.05f * float(c);
            const float radius = 40.f + 0.6f * float(c);
            points(r, c) = {radius * std::cos(angle), radius * std::sin(angle), 4.f * float(r)};
        }
    if (rows > 5)
        for (int c = 30; c < std::min(40, cols); ++c) points(5, c) = {-1.f, -1.f, -1.f};
    if (rows > 9 && cols > 70) points(9, 70) = {std::numeric_limits<float>::quiet_NaN(), 0.f, 0.f};
    return points;
}

// What a locator must return: the answer of an index built for this one query.
std::optional<SurfaceLocator::Hit> rebuiltLocate(const std::shared_ptr<QuadSurface>& surface, const cv::Vec3f& point,
                                                 float tolerance)
{
    SurfaceQuerySet index;
    index.rebuild({surface});
    const auto hit = index.locate({point, tolerance, {}});
    if (!hit) return {};
    return SurfaceLocator::Hit{hit->ptr, hit->distance};
}

// Seeded queries near the sheet and far from it: the cache must answer each as a fresh index does.
void checkSameAsRebuilt(SurfaceLocatorCache& cache, const std::shared_ptr<QuadSurface>& surface)
{
    const auto& grid = *std::as_const(*surface).rawPointsPtr();
    std::mt19937 rng(7);
    int hits = 0;
    for (int i = 0; i < 200; ++i) {
        const int r = int(rng() % unsigned(grid.rows));
        const int c = int(rng() % unsigned(grid.cols));
        const float d = float(rng() % 400) / 100.f - 2.f;
        const cv::Vec3f point = i % 4 == 3 ? cv::Vec3f(900, d, d) : grid(r, c) + cv::Vec3f(d, -d, 0.5f * d);
        const auto kept = cache.locate(*surface, {point}, 3.f).front();
        const auto rebuilt = rebuiltLocate(surface, point, 3.f);
        REQUIRE(kept.has_value() == rebuilt.has_value());
        if (!kept) continue;
        ++hits;
        CHECK(kept->ptr == rebuilt->ptr);
        CHECK(kept->distance == rebuilt->distance);
    }
    CHECK(hits > 100);
}

} // namespace

TEST_CASE("a kept index answers as a rebuilt one, and is rebuilt only after an edit") {
    auto surface = std::make_shared<QuadSurface>(rolledSheet(20, 200), cv::Vec2f(0.5f, 0.25f));
    SurfaceLocatorCache cache;
    checkSameAsRebuilt(cache, surface);
    CHECK(cache.builds() == 1);
    CHECK(cache.comparisons() == 0);

    // Read through the const accessor: nothing to check.
    (void)std::as_const(*surface).rawPointsPtr();
    (void)cache.locatorFor(*surface);
    CHECK(cache.comparisons() == 0);
    // Handed out to be edited and left alone: one comparison, no rebuild.
    (void)surface->rawPointsPtr();
    for (int i = 0; i < 5; ++i) (void)cache.locatorFor(*surface);
    CHECK(cache.comparisons() == 1);
    CHECK(cache.builds() == 1);
    // Edited: rebuilt once.
    (*surface->rawPointsPtr())(10, 100)[2] += 40.f;
    checkSameAsRebuilt(cache, surface);
    CHECK(cache.builds() == 2);
    // The origin is read per query and needs no new index.
    surface->shiftSurfaceOrigin({3, 4});
    checkSameAsRebuilt(cache, surface);
    CHECK(cache.builds() == 2);
}

TEST_CASE("coord() and the locator follow an edit through each writable accessor") {
    const auto lift = [](int which, QuadSurface& surface) {
        if (which == 0) {
            for (auto& p : surface.pointsForStorage()) p[2] = 30.f;
        } else if (which == 1) {
            for (auto&& [row, col, p] : surface.validPoints()) p[2] = 30.f;
        } else if (which == 2) {
            for (auto&& [col, row, p00, p01, p10, p11] : surface.validQuads()) p00[2] = p01[2] = p10[2] = p11[2] = 30.f;
        } else {
            for (auto& p : *surface.rawPointsPtr()) p[2] = 30.f;
        }
    };
    for (int which = 0; which < 4; ++which) {
        cv::Mat_<cv::Vec3f> plane(9, 9);
        for (int row = 0; row < 9; ++row)
            for (int col = 0; col < 9; ++col) plane(row, col) = cv::Vec3f(float(col), float(row), 8.f);
        QuadSurface surface(plane, cv::Vec2f(1, 1));
        SurfaceLocatorCache cache;
        const auto before = cache.locate(surface, {cv::Vec3f(4, 4, 8)}, 0.5f).front();
        REQUIRE(before);
        CHECK(surface.coord(before->ptr)[2] == doctest::Approx(8.f));
        lift(which, surface);
        CHECK(!cache.locate(surface, {cv::Vec3f(4, 4, 8)}, 0.5f).front());
        const auto after = cache.locate(surface, {cv::Vec3f(4, 4, 30)}, 0.5f).front();
        REQUIRE(after);
        CHECK(surface.coord(after->ptr)[2] == doctest::Approx(30.f));
    }
}

TEST_CASE("bad input gets nothing; a changed scale or a new surface at an old address gets a new index") {
    auto surface = std::make_shared<QuadSurface>(rolledSheet(12, 90), cv::Vec2f(1, 1));
    const cv::Vec3f onSheet = (*std::as_const(*surface).rawPointsPtr())(3, 20);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    SurfaceLocatorCache cache;
    const auto hits = cache.locate(*surface, {onSheet, {nan, 0, 0}, {5000, 5000, 5000}}, 3.f);
    CHECK(hits[0]);
    CHECK_FALSE(hits[1]);
    CHECK_FALSE(hits[2]);
    for (const float tolerance : {-1.f, nan, std::numeric_limits<float>::infinity()})
        CHECK_FALSE(cache.locate(*surface, {onSheet}, tolerance).front());
    CHECK(cache.locate(*surface, {}, 3.f).empty());
    CHECK(cache.builds() == 1);

    surface->_scale = {0.5f, 0.5f};  // a public member: the stamp does not move
    checkSameAsRebuilt(cache, surface);
    CHECK(cache.builds() == 2);

    std::optional<QuadSurface> slot;
    slot.emplace(rolledSheet(6, 40), cv::Vec2f(1, 1));
    const auto first = slot->pointsStamp();
    (void)cache.locatorFor(*slot);
    slot.emplace(rolledSheet(6, 40), cv::Vec2f(1, 1));
    CHECK(slot->pointsStamp() != first);
}

TEST_CASE("the cache keeps the surfaces used most recently and lets go of idle ones") {
    std::vector<std::shared_ptr<QuadSurface>> surfaces;
    for (int i = 0; i < 4; ++i)
        surfaces.push_back(std::make_shared<QuadSurface>(rolledSheet(6, 40), cv::Vec2f(1, 1)));
    const std::size_t roomForThree = 3 * 6 * 40;
    {
        // One surface too many, all in use: A B C D, twice. None is rebuilt.
        SurfaceLocatorCache busy(roomForThree, std::chrono::hours(1));
        for (int round = 0; round < 2; ++round)
            for (const int i : {0, 1, 2, 3}) CHECK(busy.locatorFor(*surfaces[i])->indexes(*surfaces[i]));
        CHECK(busy.builds() == 4);
        CHECK(busy.size() == 4);
        // The same with slow builds: every reading of the clock is 600 ms later.
        auto time = SurfaceLocatorCache::Clock::time_point{};
        SurfaceLocatorCache slow(roomForThree, std::chrono::seconds(2),
                                 [&] { return time += std::chrono::milliseconds(600); });
        for (int round = 0; round < 2; ++round)
            for (const int i : {0, 1, 2, 3}) (void)slow.locatorFor(*surfaces[i]);
        CHECK(slow.builds() == 4);
        // After a pause, with a status tick and a surface without points in between, still none is rebuilt.
        time += std::chrono::seconds(5);
        slow.dropIdle(std::chrono::hours(1));
        (void)slow.locatorFor(QuadSurface(cv::Mat_<cv::Vec3f>(), cv::Vec2f(1, 1)));
        CHECK(slow.size() == 4);
        for (const int i : {0, 1, 2, 3}) (void)slow.locatorFor(*surfaces[i]);
        CHECK(slow.builds() == 5);  // the four, and the empty one
        // Nor after a pause and an edit of one of them: that one alone is rebuilt.
        time += std::chrono::seconds(5);
        (*surfaces[0]->rawPointsPtr())(0, 0)[2] += 1.f;
        for (const int i : {0, 1, 2, 3}) (void)slow.locatorFor(*surfaces[i]);
        CHECK(slow.builds() == 6);
        // A new surface after a pause lets go of the two used longest ago.
        time += std::chrono::seconds(5);
        (void)slow.locatorFor(QuadSurface(rolledSheet(6, 40), cv::Vec2f(1, 1)));
        CHECK(slow.size() == 3);
        (void)slow.locatorFor(*surfaces[2]);
        (void)slow.locatorFor(*surfaces[3]);
        CHECK(slow.builds() == 7);
        // The budget counts vertices: a surface as large as three lets go of three of four.
        QuadSurface large(rolledSheet(18, 40), cv::Vec2f(1, 1));
        SurfaceLocatorCache sized(4 * 6 * 40, std::chrono::seconds(0));
        for (const int i : {0, 1, 2, 3}) (void)sized.locatorFor(*surfaces[i]);
        CHECK(sized.size() == 4);
        (void)sized.locatorFor(large);
        CHECK(sized.size() == 2);
        (void)sized.locatorFor(*surfaces[3]);
        CHECK(sized.builds() == 5);
        // A surface larger than the whole budget is still kept when nothing else is.
        SurfaceLocatorCache small(10);
        (void)small.locatorFor(*surfaces[0]);
        (void)small.locatorFor(*surfaces[0]);
        CHECK(small.builds() == 1);
    }
    // None in use: A B C A D lets go of B, not A.
    SurfaceLocatorCache cache(roomForThree, std::chrono::seconds(0));
    for (const int i : {0, 1, 2, 0, 3}) (void)cache.locatorFor(*surfaces[i]);
    CHECK(cache.size() == 3);
    CHECK(cache.builds() == 4);
    (void)cache.locatorFor(*surfaces[0]);
    CHECK(cache.builds() == 4);
    (void)cache.locatorFor(*surfaces[1]);
    CHECK(cache.builds() == 5);

    const auto held = cache.locatorFor(*surfaces[0]);
    cache.dropIdle(std::chrono::hours(1));
    CHECK(cache.size() == 3);
    cache.dropIdle(std::chrono::seconds(0));
    CHECK(cache.size() == 0);
    CHECK(held->indexes(*surfaces[0]));  // one handed out stays usable
}

// Not a check: timings for one query on a rolled sheet of VC_SURFACE_LOCATOR_BENCH
// columns (a fifth as many rows), against an index rebuilt for each query.
TEST_CASE("benchmark") {
    const char* requested = std::getenv("VC_SURFACE_LOCATOR_BENCH");
    if (!requested) return;
    const int cols = std::atoi(requested);
    if (cols < 10) {
        std::printf("VC_SURFACE_LOCATOR_BENCH: give the sheet's columns, at least 10\n");
        return;
    }
    const int rows = std::max(2, cols / 5);
    auto surface = std::make_shared<QuadSurface>(rolledSheet(rows, cols), cv::Vec2f(1, 1));
    const cv::Vec3f point = (*surface->rawPointsPtr())(rows / 2, cols / 2) + cv::Vec3f(0.3f, 0.2f, 0.1f);
    // Milliseconds of each of `repeats` runs: lowest, median, highest.
    struct Spread { double min, median, max; };
    const auto time = [](int repeats, const auto& work) {
        std::vector<double> ms;
        for (int i = 0; i < repeats; ++i) {
            const auto start = std::chrono::steady_clock::now();
            work();
            ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        }
        std::sort(ms.begin(), ms.end());
        return Spread{ms.front(), ms[ms.size() / 2], ms.back()};
    };
    std::optional<SurfaceLocator::Hit> rebuilt, kept;
    const Spread before = time(5, [&] { rebuilt = rebuiltLocate(surface, point, 4.f); });
    SurfaceLocatorCache cache;
    const Spread first = time(1, [&] { kept = cache.locate(*surface, {point}, 4.f).front(); });
    const Spread after = time(25, [&] { kept = cache.locate(*surface, {point}, 4.f).front(); });
    // The points handed out and left unedited before each query: the grid is compared.
    const Spread compared = time(25, [&] {
        (void)surface->rawPointsPtr();
        kept = cache.locate(*surface, {point}, 4.f).front();
    });
    REQUIRE(rebuilt);
    REQUIRE(kept);
    CHECK(kept->ptr == rebuilt->ptr);
    CHECK(cache.builds() == 1);
    std::printf("BENCH %d x %d vertices (%.0f MB), ms as min/median/max\n"
                "  one query, index rebuilt for it (n=5):  %.2f / %.2f / %.2f\n"
                "  one query, kept index, first (n=1):     %.2f\n"
                "  one query, kept index (n=25):           %.4f / %.4f / %.4f\n"
                "  same, after the points were handed out: %.3f / %.3f / %.3f\n",
                rows, cols, double(rows) * cols * 12 / 1.0e6, before.min, before.median, before.max, first.median,
                after.min, after.median, after.max, compared.min, compared.median, compared.max);
}
