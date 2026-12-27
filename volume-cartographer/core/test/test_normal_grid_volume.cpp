// Coverage for core/src/NormalGridVolume.cpp's store handling and failure paths.
// Streaming success paths are in test_normal_grid_stream.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "vc/core/util/NormalGridVolume.hpp"
#include "vc/core/util/GridStore.hpp"

#include <opencv2/core.hpp>

#include <atomic>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 33))
#include <malloc.h>   // mallinfo2: what the bucket indices really took from the heap
#define VC_TEST_HAVE_MALLINFO2 1
#endif

namespace fs = std::filesystem;
using vc::core::util::NormalGridVolume;

namespace {

fs::path tmpDir(const std::string& tag)
{
    std::mt19937_64 rng(std::random_device{}());
    auto p = fs::temp_directory_path() /
             ("vc_ngv_" + tag + "_" + std::to_string(rng()));
    fs::create_directories(p);
    return p;
}

fs::path makeEmptyNgvDir(const std::string& tag, int sparseVolume = 4)
{
    auto d = tmpDir(tag);
    fs::create_directories(d / "xy");
    fs::create_directories(d / "xz");
    fs::create_directories(d / "yz");
    std::ofstream f(d / "metadata.json");
    f << "{\"sparse-volume\":" << sparseVolume << "}";
    return d;
}

fs::path makeMultiscaleNgvDir(const std::string& tag, int minLevel, int maxLevel)
{
    auto d = tmpDir(tag);
    std::ofstream f(d / "metadata.json");
    f << "{\"format\":\"normal-grid-multiscale\",\"min-level\":" << minLevel
      << ",\"max-level\":" << maxLevel
      << ",\"source-metadata\":{\"sparse-volume\":4,\"spiral-step\":20.0}}";
    return d;
}

struct CerrCapture {
    std::ostringstream buffer;
    std::streambuf* previous;
    CerrCapture() : previous(std::cerr.rdbuf(buffer.rdbuf())) {}
    ~CerrCapture() { std::cerr.rdbuf(previous); }
};

int constructAtLevel(const fs::path& d, int level, std::string& warning)
{
    CerrCapture capture;
    NormalGridVolume v(d.string(), level);
    warning = capture.buffer.str();
    return v.level();
}

} // namespace

TEST_CASE("Single-scale store: a nonzero level warns and falls back to level 0")
{
    auto d = makeEmptyNgvDir("single_scale_level");
    std::string warning;
    CHECK(constructAtLevel(d, 2, warning) == 0);
    CHECK(warning.find("normal_grid_level=2 ignored") != std::string::npos);
    CHECK(warning.find(d.string()) != std::string::npos);
    CHECK(warning.find("single-scale") != std::string::npos);
    CHECK(warning.find("vc_gen_normalgrids pyramid") != std::string::npos);
    CHECK(constructAtLevel(d, 0, warning) == 0);
    CHECK(warning.empty());
    fs::remove_all(d);
}

TEST_CASE("Multiscale store: an out-of-range level warns and is clamped")
{
    auto d = makeMultiscaleNgvDir("multiscale_level", 0, 1);
    std::string warning;
    CHECK(constructAtLevel(d, 3, warning) == 1);
    CHECK(warning.find("normal_grid_level=3 is outside the levels 0..1") != std::string::npos);
    CHECK(warning.find("using level 1") != std::string::npos);
    CHECK(constructAtLevel(d, 1, warning) == 1);
    CHECK(warning.empty());
    fs::remove_all(d);
    auto lo = makeMultiscaleNgvDir("multiscale_level_lo", 1, 2);
    CHECK(constructAtLevel(lo, 0, warning) == 1);
    CHECK(warning.find("normal_grid_level=0 is outside the levels 1..2") != std::string::npos);
    CHECK(warning.find("using level 1") != std::string::npos);
    fs::remove_all(lo);
}

TEST_CASE("Constructor: missing metadata.json throws")
{
    auto d = tmpDir("missing_meta");
    fs::create_directories(d / "xy");
    fs::create_directories(d / "xz");
    fs::create_directories(d / "yz");
    // No metadata.json.
    auto make = [d]() { NormalGridVolume v(d.string()); (void)v; };
    CHECK_THROWS(make());
    fs::remove_all(d);
}

TEST_CASE("Constructor: remote marker whose fetch fails throws a clean, "
          "informative error instead of the generic 'Cannot open'")
{
    // Regression for the normal-grid remote-streaming crash: the constructor
    // used to ignore ensure_local_file()'s return value and call
    // nlohmann::json::parse(std::ifstream()) unconditionally, so a failed metadata fetch surfaced
    // as an uncaught std::runtime_error("Cannot open: <path>") that crashed
    // vc_grow_seg_from_seed. It must now throw an intentional error that names
    // the remote source. The marker points at a port that refuses connections
    // so the fetch fails fast without touching external network.
    // The marker directory is the URL's place under a cache root.
    auto d = tmpDir("remote_fetch_fail") / "http" / "127.0.0.1:1" / "nonexistent-normal-grids";
    fs::create_directories(d);
    {
        std::ofstream f(d / "normal-grids-remote.json");
        f << "{\"url\": \"http://127.0.0.1:1/nonexistent-normal-grids\"}";
    }
    std::string msg;
    bool threw = false;
    try {
        NormalGridVolume v(d.string());
        (void)v;
    } catch (const std::exception& e) {
        threw = true;
        msg = e.what();
    }
    CHECK(threw);
    CHECK(msg.find("Failed to fetch remote normal-grid") != std::string::npos);
    CHECK(msg.find("127.0.0.1:1") != std::string::npos);
    CHECK(msg.find("Cannot open") == std::string::npos);
    fs::remove_all(d.parent_path().parent_path().parent_path());
}

TEST_CASE("Constructor + metadata accessor")
{
    auto d = makeEmptyNgvDir("meta_access", 8);
    NormalGridVolume v(d.string());
    CHECK(v.metadata().is_object());
    CHECK(v.metadata()["sparse-volume"].get<int64_t>() == 8);
    fs::remove_all(d);
}

TEST_CASE("get_grid: missing slice returns nullptr; cache miss is recorded")
{
    auto d = makeEmptyNgvDir("get_grid");
    NormalGridVolume v(d.string());
    auto g = v.get_grid(/*plane_idx=*/0, /*slice_idx=*/0);
    CHECK(g == nullptr);
    auto stats = v.cacheStats();
    CHECK(stats.gridMisses >= 1);
    // Repeated lookup hits the negative-result cache.
    auto g2 = v.get_grid(0, 0);
    CHECK(g2 == nullptr);
    auto stats2 = v.cacheStats();
    CHECK(stats2.gridHits >= 1);
    fs::remove_all(d);
}

TEST_CASE("query: empty store returns nullopt for all planes")
{
    auto d = makeEmptyNgvDir("query");
    NormalGridVolume v(d.string());
    CHECK_FALSE(v.query(cv::Point3f(0, 0, 0), 0).has_value());
    CHECK_FALSE(v.query(cv::Point3f(0, 0, 0), 1).has_value());
    CHECK_FALSE(v.query(cv::Point3f(0, 0, 0), 2).has_value());
    // Bad plane index is also nullopt.
    CHECK_FALSE(v.query(cv::Point3f(0, 0, 0), 99).has_value());
    fs::remove_all(d);
}

TEST_CASE("query_nearest: empty store returns null for all planes")
{
    auto d = makeEmptyNgvDir("query_nearest");
    NormalGridVolume v(d.string());
    CHECK(v.query_nearest(cv::Point3f(0, 0, 0), 0) == nullptr);
    CHECK(v.query_nearest(cv::Point3f(0, 0, 0), 1) == nullptr);
    CHECK(v.query_nearest(cv::Point3f(0, 0, 0), 2) == nullptr);
    CHECK(v.query_nearest(cv::Point3f(0, 0, 0), 99) == nullptr);
    fs::remove_all(d);
}

TEST_CASE("resetCacheStats zeros hit/miss counters")
{
    auto d = makeEmptyNgvDir("reset");
    NormalGridVolume v(d.string());
    (void)v.get_grid(0, 0);
    auto before = v.cacheStats();
    CHECK(before.gridMisses >= 1);
    v.resetCacheStats();
    auto after = v.cacheStats();
    CHECK(after.gridHits == 0);
    CHECK(after.gridMisses == 0);
    fs::remove_all(d);
}

TEST_CASE("Move construction / assignment")
{
    auto d = makeEmptyNgvDir("move");
    NormalGridVolume a(d.string());
    NormalGridVolume b(std::move(a));
    CHECK(b.metadata().is_object());
    NormalGridVolume c = makeEmptyNgvDir("moveasn").string()
                            != "" ? NormalGridVolume(d.string()) : NormalGridVolume(d.string());
    (void)c;
    fs::remove_all(d);
}

TEST_CASE("get_grid with a real (committed) GridStore file is read back")
{
    auto d = makeEmptyNgvDir("with_grid");
    // Drop a real GridStore at xy/000000.grid (slice 0 on XY plane).
    {
        vc::core::util::GridStore gs(cv::Rect(0, 0, 100, 100), 10);
        gs.add({cv::Point(0, 0), cv::Point(5, 5), cv::Point(10, 10)});
        gs.save((d / "xy" / "000000.grid").string());
    }
    NormalGridVolume v(d.string());
    auto g = v.get_grid(0, 0);
    REQUIRE(g != nullptr);
    CHECK(g->numSegments() >= 1);
    // A second lookup hits the cache.
    auto stats_before = v.cacheStats();
    auto g2 = v.get_grid(0, 0);
    CHECK(g2 != nullptr);
    auto stats_after = v.cacheStats();
    CHECK(stats_after.gridHits > stats_before.gridHits);
    fs::remove_all(d);
}

TEST_CASE("sheetSupportDistance: distance to the nearest predicted sheet line, capped")
{
    auto d = makeEmptyNgvDir("support", /*sparseVolume=*/1);
    {
        // One sheet line along y = 105 in the XY slice at z = 10.
        vc::core::util::GridStore gs(cv::Rect(0, 0, 256, 256), 16);
        gs.add({cv::Point(70, 105), cv::Point(112, 105), cv::Point(160, 105)});
        gs.save((d / "xy" / "000010.grid").string());
    }
    NormalGridVolume v(d.string());
    cv::Mat_<cv::Vec3f> points(1, 5, cv::Vec3f(-1.f, -1.f, -1.f));
    points(0, 0) = {100.f, 105.f, 10.f};  // on the line
    points(0, 1) = {100.f, 110.f, 10.f};  // 5 voxels off it
    points(0, 2) = {100.f, 140.f, 10.f};  // beyond max_dist
    points(0, 3) = {100.f, 105.f, 10.f};  // masked out
    // points(0, 4) stays invalid
    cv::Mat_<uchar> mask(1, 5, static_cast<uchar>(1));
    mask(0, 3) = 0;
    const cv::Mat_<float> dist = vc::core::util::sheetSupportDistance(points, v, 16.f, mask);
    CHECK(dist(0, 0) == doctest::Approx(0.f));
    CHECK(dist(0, 1) == doctest::Approx(5.f));
    CHECK(dist(0, 2) == 16.f);
    CHECK(dist(0, 3) == 16.f);
    CHECK(dist(0, 4) == 16.f);
    fs::remove_all(d);
}

TEST_CASE("sheetSupportDistance: a coarse store's slice offset counts")
{
    // Slices every 8 voxels: a cell at z = 11 reads the slice at z = 8.
    auto d = makeEmptyNgvDir("support_offset", /*sparseVolume=*/8);
    {
        vc::core::util::GridStore gs(cv::Rect(0, 0, 256, 256), 16);
        // Sampled every 4 pixels, as the predicted paths are (a store indexes paths by their vertices).
        std::vector<cv::Point> line;
        for (int x = 70; x <= 160; x += 4) line.emplace_back(x, 105);
        gs.add(line);
        gs.save((d / "xy" / "000008.grid").string());
    }
    NormalGridVolume v(d.string());
    CHECK(v.sliceSpacing() == 8);
    cv::Mat_<cv::Vec3f> points(1, 2, cv::Vec3f(-1.f, -1.f, -1.f));
    points(0, 0) = {100.f, 105.f, 8.f};   // in the slice, on the line
    points(0, 1) = {100.f, 105.f, 11.f};  // above the line, 3 voxels off the slice
    const cv::Mat_<float> dist = vc::core::util::sheetSupportDistance(points, v, 16.f);
    CHECK(dist(0, 0) == doctest::Approx(0.f));
    CHECK(dist(0, 1) == doctest::Approx(3.f));
    fs::remove_all(d);
}

TEST_CASE("sheetSupportDistance: a sheet on a neighbouring slice counts")
{
    auto d = makeEmptyNgvDir("support_neighbour", /*sparseVolume=*/1);
    {
        vc::core::util::GridStore gs(cv::Rect(0, 0, 256, 256), 16);
        gs.add({cv::Point(70, 105), cv::Point(112, 105), cv::Point(160, 105)});
        gs.save((d / "xy" / "000011.grid").string());
    }
    // Farther than that sheet, so it cannot change the distance.
    std::ofstream(d / "xy" / "000009.grid") << "truncated";
    NormalGridVolume v(d.string());
    // Nearest to the empty slice z = 10, 0.75 voxels from the sheet on z = 11.
    cv::Mat_<cv::Vec3f> points(1, 1, cv::Vec3f(100.f, 105.f, 10.25f));
    std::string error;
    const cv::Mat_<float> dist = vc::core::util::sheetSupportDistance(points, v, 16.f, {}, &error);
    CHECK(dist(0, 0) == doctest::Approx(0.75f));
    CHECK(error.empty());
    fs::remove_all(d);
}

TEST_CASE("sheetSupportDistance: a short search radius still finds a sheet just across a pixel edge")
{
    auto d = makeEmptyNgvDir("support_window", /*sparseVolume=*/1);
    {
        // XZ slice y = 105: a sheet 0.55 voxels from the cell.
        vc::core::util::GridStore xz(cv::Rect(0, 0, 256, 256), 16);
        xz.add({cv::Point(101, 10), cv::Point(101, 11)});
        xz.save((d / "xz" / "000105.grid").string());
        // YZ slice x = 100: a sheet through the cell's projection, 0.45 voxels
        // away (the cell's offset from the slice). Only a window under one pixel
        // wide can beat 0.55, which a truncated integer window loses.
        vc::core::util::GridStore yz(cv::Rect(0, 0, 256, 256), 16);
        yz.add({cv::Point(105, 10), cv::Point(105, 11)});
        yz.save((d / "yz" / "000100.grid").string());
    }
    NormalGridVolume v(d.string());
    cv::Mat_<cv::Vec3f> points(1, 1, cv::Vec3f(100.45f, 105.f, 10.f));
    const cv::Mat_<float> dist = vc::core::util::sheetSupportDistance(points, v, 16.f);
    CHECK(dist(0, 0) == doctest::Approx(0.45f));
    fs::remove_all(d);
}

TEST_CASE("sheetSupportDistance: an unreadable slice is reported, not taken as no sheet")
{
    auto d = makeEmptyNgvDir("support_unreadable", /*sparseVolume=*/1);
    {
        std::ofstream broken(d / "xy" / "000010.grid", std::ios::binary);
        broken << "not a grid";
    }
    NormalGridVolume v(d.string());
    cv::Mat_<cv::Vec3f> points(4, 4, cv::Vec3f(100.f, 105.f, 10.f));
    std::string error;
    (void)vc::core::util::sheetSupportDistance(points, v, 16.f, {}, &error);
    CHECK(!error.empty());
    CHECK_THROWS(vc::core::util::sheetSupportDistance(points, v, 16.f));
    fs::remove_all(d);
}

// Writes `n` small xy slices (slice i is file i.grid) into a fresh directory.
static fs::path makeSlices(const std::string& tag, int n)
{
    auto d = makeEmptyNgvDir(tag, /*sparseVolume=*/1);
    for (int i = 0; i < n; ++i) {
        vc::core::util::GridStore gs(cv::Rect(0, 0, 100, 100), 10);
        gs.add({cv::Point(0, 0), cv::Point(i % 50, 5), cv::Point(10, 10)});
        char name[64];
        snprintf(name, sizeof(name), "%06d.grid", i);
        gs.save((d / "xy" / name).string());
    }
    return d;
}

// Sets an environment variable for one scope. The cache reads its limits when
// the NormalGridVolume is constructed, so construct the volume inside the scope.
struct ScopedEnv {
    std::string name;
    ScopedEnv(const char* n, const std::string& v) : name(n) { setenv(n, v.c_str(), 1); }
    ~ScopedEnv() { unsetenv(name.c_str()); }
};

TEST_CASE("Default mode (no env): the byte budget is on and lifts the 512-entry cap")
{
    unsetenv("VC_GRID_CACHE_BYTES");
    unsetenv("VC_GRID_CACHE_ENTRIES");
    const int kSlices = 700;
    auto d = makeSlices("default_mode", kSlices);
    NormalGridVolume v(d.string());
    for (int i = 0; i < kSlices; ++i) REQUIRE(v.get_grid(0, i) != nullptr);
    CHECK(v.cacheStats().liveGridEntries == kSlices);   // 700 > 512: all resident
    v.resetCacheStats();
    for (int i = 0; i < kSlices; ++i) REQUIRE(v.get_grid(0, i) != nullptr);
    CHECK(v.cacheStats().gridMisses == 0);
    fs::remove_all(d);
}

TEST_CASE("VC_GRID_CACHE_BYTES=0: the budget is off and the cache holds 512 entries, as before")
{
    // 0 must restore the historical behaviour: an entry cap of exactly 512.
    unsetenv("VC_GRID_CACHE_ENTRIES");
    ScopedEnv off("VC_GRID_CACHE_BYTES", "0");
    const int kSlices = 700;
    auto d = makeSlices("budget_off", kSlices);
    NormalGridVolume v(d.string());
    for (int i = 0; i < kSlices; ++i) {
        auto g = v.get_grid(0, i);
        REQUIRE(g != nullptr);
        CHECK(g->numSegments() >= 1);
    }
    CHECK(v.cacheStats().liveGridEntries == 512);
    // 188 of the 700 slices are no longer cached. Which ones is up to the
    // randomised eviction (the oldest entry survives 188 evictions about once
    // in 40 runs), so read every slice again: at least those 188 miss, every
    // read is still valid, and the cap holds.
    v.resetCacheStats();
    for (int i = 0; i < kSlices; ++i) {
        auto g = v.get_grid(0, i);
        REQUIRE(g != nullptr);
        CHECK(g->numSegments() >= 1);
    }
    CHECK(v.cacheStats().gridMisses >= static_cast<uint64_t>(kSlices - 512));
    CHECK(v.cacheStats().liveGridEntries == 512);
    fs::remove_all(d);
}

TEST_CASE("Default mode: the built-in budget never holds fewer slices than the old cap did")
{
    // 300 slices padded to 8 MiB each are charged 2.4 GiB, more than the 2 GiB
    // default. With the built-in budget all of them must stay resident, since
    // 300 is within the 512 entries the cache always kept. The same budget
    // given explicitly is taken at its word and evicts. (The padding is a
    // hole at the end of each file: it takes no disk space and is never read.)
    unsetenv("VC_GRID_CACHE_BYTES");
    unsetenv("VC_GRID_CACHE_ENTRIES");
    const int kSlices = 300;
    auto d = makeSlices("budget_floor", kSlices);
    for (int i = 0; i < kSlices; ++i) {
        char name[64];
        snprintf(name, sizeof(name), "%06d.grid", i);
        fs::resize_file(d / "xy" / name, 8ull << 20);
    }

    {
        NormalGridVolume v(d.string());
        for (int i = 0; i < kSlices; ++i) REQUIRE(v.get_grid(0, i) != nullptr);
        CHECK(v.cacheStats().liveGridEntries == kSlices);
        v.resetCacheStats();
        for (int i = 0; i < kSlices; ++i) {
            auto g = v.get_grid(0, i);
            REQUIRE(g != nullptr);
            CHECK(g->numSegments() >= 1);       // a padded file still reads
        }
        CHECK(v.cacheStats().gridMisses == 0);
    }
    {
        ScopedEnv b("VC_GRID_CACHE_BYTES", std::to_string(2ull << 30));
        NormalGridVolume v(d.string());
        for (int i = 0; i < kSlices; ++i) REQUIRE(v.get_grid(0, i) != nullptr);
        CHECK(v.cacheStats().liveGridEntries < kSlices);
    }
    fs::remove_all(d);
}

TEST_CASE("Byte budget: a large budget lifts the 512-entry cap")
{
    const int kSlices = 700;
    auto d = makeSlices("bytes_lifts_cap", kSlices);
    ScopedEnv b("VC_GRID_CACHE_BYTES", std::to_string(1ull << 30));
    NormalGridVolume v(d.string());
    for (int i = 0; i < kSlices; ++i) REQUIRE(v.get_grid(0, i) != nullptr);
    CHECK(v.cacheStats().liveGridEntries == kSlices);   // 700 > 512: all resident
    v.resetCacheStats();
    for (int i = 0; i < kSlices; ++i) REQUIRE(v.get_grid(0, i) != nullptr);
    CHECK(v.cacheStats().gridMisses == 0);
    fs::remove_all(d);
}

TEST_CASE("Explicit VC_GRID_CACHE_ENTRIES: the cap holds, and an evicted slice reloads")
{
    // Evicting is only ever a timing decision -- the .grid files are
    // immutable -- so every read must return the same content either way.
    const int kSlices = 700;
    auto d = makeSlices("evict", kSlices);
    ScopedEnv cap("VC_GRID_CACHE_ENTRIES", "64");

    NormalGridVolume v(d.string());
    for (int i = 0; i < kSlices; ++i) {
        auto g = v.get_grid(0, i);
        REQUIRE(g != nullptr);
        CHECK(g->numSegments() >= 1);
    }
    auto stats = v.cacheStats();
    CHECK(stats.liveGridEntries <= 64);
    CHECK(stats.liveGridEntries > 0);

    // Slice 0 was inserted first, so it is long gone. Reading it again must
    // still produce a valid store, and must not disturb the cap.
    auto again = v.get_grid(0, 0);
    REQUIRE(again != nullptr);
    CHECK(again->numSegments() >= 1);
    CHECK(v.cacheStats().liveGridEntries <= 64);

    fs::remove_all(d);
}

TEST_CASE("Byte budget: bytes, not entries, bound the cache")
{
    const int kSlices = 300;
    auto d = makeSlices("bytes", kSlices);
    const uint64_t one_file = fs::file_size(d / "xy" / "000000.grid");

    SUBCASE("a small byte budget evicts down to roughly budget / file size")
    {
        // Every store is charged at least its mapped file, so a budget of 40
        // files can hold at most 40 stores.
        ScopedEnv b("VC_GRID_CACHE_BYTES", std::to_string(40 * one_file));
        NormalGridVolume v(d.string());
        for (int i = 0; i < kSlices; ++i) REQUIRE(v.get_grid(0, i) != nullptr);
        const auto live = v.cacheStats().liveGridEntries;
        CHECK(live <= 40);
        CHECK(live >= 2);
    }

    SUBCASE("a small working set stays fully resident under a generous budget")
    {
        ScopedEnv big("VC_GRID_CACHE_BYTES", std::to_string(1ull << 30));
        NormalGridVolume v(d.string());
        for (int i = 0; i < kSlices; ++i) REQUIRE(v.get_grid(0, i) != nullptr);
        CHECK(v.cacheStats().liveGridEntries == kSlices);
        v.resetCacheStats();
        for (int i = 0; i < kSlices; ++i) REQUIRE(v.get_grid(0, i) != nullptr);
        const auto st = v.cacheStats();
        CHECK(st.gridMisses == 0);          // no reopen: one construction per slice
        CHECK(st.gridHits == kSlices);
    }
    fs::remove_all(d);
}

TEST_CASE("Byte budget: growth of a store's decoded cache after insertion is "
          "re-counted even when nothing new is inserted")
{
    // A store's decoded-polyline cache grows on use, after it was charged. If
    // the running total were only refreshed on insertions, a fully resident
    // working set would drift past the budget forever.
    const int kSlices = 200;
    auto d = makeSlices("drift", kSlices);

    // Measure what one store is charged before and after it decodes its paths.
    size_t before = 0, after = 0;
    {
        NormalGridVolume probe(d.string());
        auto g = probe.get_grid(0, 0);
        REQUIRE(g != nullptr);
        before = g->residentBytes();
        (void)g->get_all();
        after = g->residentBytes();
    }
    REQUIRE(after > before);   // otherwise this test cannot see the drift

    // A budget that fits every store at its INSERTION charge but not once
    // they have all decoded.
    const size_t budget = kSlices * before + (kSlices * (after - before)) / 2;
    ScopedEnv b("VC_GRID_CACHE_BYTES", std::to_string(budget));
    NormalGridVolume v(d.string());
    std::vector<std::shared_ptr<const vc::core::util::GridStore>> held;
    for (int i = 0; i < kSlices; ++i) {
        auto g = v.get_grid(0, i);
        REQUIRE(g != nullptr);
        held.push_back(g);
    }
    CHECK(v.cacheStats().liveGridEntries == kSlices);   // fits, for now
    v.resetCacheStats();

    for (auto& g : held) (void)g->get_all();            // every store decodes
    // Reads only: no NEW slice is ever requested from here on, so the only way
    // a read can miss is if the budget evicted something. 3 x 65536 reads
    // guarantee the periodic re-count fires at least twice.
    for (int i = 0; i < 3 * 65536; ++i) REQUIRE(v.get_grid(0, i % kSlices) != nullptr);

    // With the drift ignored this is 0: everything stays resident and every
    // read hits. With it re-counted, the budget evicts, and evicted slices are
    // re-read from disk.
    CHECK(v.cacheStats().gridMisses > 0);
    fs::remove_all(d);
}

TEST_CASE("Byte budget: concurrent readers get the slice they asked for while the budget evicts")
{
    // The budget is on by default, so it has to hold up under the tracer's
    // threads: readers decode slices while a budget smaller than the working
    // set keeps evicting, and the hit-path re-count takes the exclusive lock
    // in between. Run under ThreadSanitizer this is also the race check.
    const int kSlices = 300;
    const int kThreads = 8;
    const int kReadsPerThread = 20000;   // 160,000 reads, mostly hits: the re-count fires at least twice
    auto d = makeSlices("concurrent", kSlices);
    const uint64_t one_file = fs::file_size(d / "xy" / "000000.grid");

    // What each slice holds, read once on one thread.
    std::vector<std::vector<cv::Point>> expected(kSlices);
    {
        ScopedEnv off("VC_GRID_CACHE_BYTES", "0");
        NormalGridVolume ref(d.string());
        for (int i = 0; i < kSlices; ++i) {
            auto g = ref.get_grid(0, i);
            REQUIRE(g != nullptr);
            auto paths = g->get_all();
            REQUIRE(paths.size() == 1);
            expected[i] = *paths[0];
        }
    }

    ScopedEnv b("VC_GRID_CACHE_BYTES", std::to_string(250 * one_file));
    NormalGridVolume v(d.string());
    std::atomic<int> wrong{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            std::mt19937 rng(1234 + t);
            std::uniform_int_distribution<int> pick(0, kSlices - 1);
            for (int n = 0; n < kReadsPerThread; ++n) {
                const int i = pick(rng);
                auto g = v.get_grid(0, i);
                if (!g) {
                    ++wrong;
                    continue;
                }
                auto paths = g->get_all();
                if (paths.size() != 1 || *paths[0] != expected[i]) {
                    ++wrong;
                }
            }
        });
    }
    for (auto& th : threads) th.join();

    CHECK(wrong.load() == 0);
    const auto st = v.cacheStats();
    CHECK(st.gridMisses > static_cast<uint64_t>(kSlices));   // the budget did evict
    CHECK(st.liveGridEntries <= 250);
    fs::remove_all(d);
}

// Writes `n` xy slices of side x side buckets (cell size 8) that hold one short
// path in their first bucket and nothing else: almost all of the file is the
// bucket index, and a query away from the first bucket decodes no polyline.
static fs::path makeBucketSlices(const std::string& tag, int n, int side)
{
    auto d = makeEmptyNgvDir(tag, /*sparseVolume=*/1);
    for (int i = 0; i < n; ++i) {
        vc::core::util::GridStore gs(cv::Rect(0, 0, side * 8, side * 8), 8);
        gs.add({cv::Point(0, 0), cv::Point(3, 3)});
        char name[64];
        snprintf(name, sizeof(name), "%06d.grid", i);
        gs.save((d / "xy" / name).string());
    }
    return d;
}

TEST_CASE("Byte budget: v3 bucket indices are read directly from mmap with zero heap charge")
{
    // GridStore v3 stores bucket index ranges and flat path offsets in the
    // mapping, so querying sparse/empty buckets allocates nothing on the heap
    // and adds nothing to residentBytes().
    const int kSide = 512;                                  // 262,144 buckets
    auto d = makeBucketSlices("bucket_charge", 1, kSide);
    const size_t file = fs::file_size(d / "xy" / "000000.grid");

    NormalGridVolume v(d.string());
    auto g = v.get_grid(0, 0);
    REQUIRE(g != nullptr);
    const size_t before = g->residentBytes();
    CHECK(before == file);                                  // nothing decoded yet
    CHECK(g->cacheStats().bucketIndexEntries == 0);
    CHECK(g->cacheStats().bucketIndexBytes == 0);

    // Every bucket except the first row, through the query the tracer uses.
    // The only path lies in the first row, so no polyline is decoded.
    vc::core::util::GridStore::QueryScratch scratch;
    size_t seen = 0;
#ifdef VC_TEST_HAVE_MALLINFO2
    const auto mi_before = mallinfo2();
    const size_t heap_before = mi_before.uordblks + mi_before.hblkhd;   // in use, small and mmapped
#endif
    g->forEach(cv::Rect(0, 8, kSide * 8, (kSide - 1) * 8), scratch,
               [&](const std::shared_ptr<std::vector<cv::Point>>&) { ++seen; });
#ifdef VC_TEST_HAVE_MALLINFO2
    const auto mi_after = mallinfo2();
    const size_t heap_after = mi_after.uordblks + mi_after.hblkhd;
#endif
    CHECK(seen == 0);

    const auto st = g->cacheStats();
    CHECK(st.bucketIndexEntries == 0);
    CHECK(st.bucketIndexBytes == 0);
    CHECK(st.decodedPathBytes == 0);
    CHECK(g->residentBytes() == before);

#ifdef VC_TEST_HAVE_MALLINFO2
    const size_t visited = static_cast<size_t>(kSide) * (kSide - 1);
    const size_t heap = heap_after > heap_before ? heap_after - heap_before : 0;
    MESSAGE("v3 bucket scan of a " << file << "-byte file: " << visited
            << " buckets, charged " << st.bucketIndexBytes
            << " bytes, heap grew by " << heap << " bytes");
    CHECK(heap < visited * 16);
#endif

    // A second pass over the same buckets allocates and charges nothing more.
    g->forEach(cv::Rect(0, 8, kSide * 8, (kSide - 1) * 8), scratch,
               [&](const std::shared_ptr<std::vector<cv::Point>>&) { ++seen; });
    CHECK(g->residentBytes() == before);
    fs::remove_all(d);
}

TEST_CASE("Byte budget: v3 sparse bucket scans add zero charge and trigger no evictions")
{
    // With direct mmap reads on v3, visiting empty buckets across many sparse
    // slices adds zero bytes to residentBytes(), so a budget that fits the
    // mapped files keeps all slices resident without evicting.
    const int kSlices = 60;
    const int kSide = 128;                                  // 16,384 buckets per slice
    auto d = makeBucketSlices("bucket_drift", kSlices, kSide);
    const cv::Rect away(0, 8, kSide * 8, (kSide - 1) * 8);  // every bucket but the first row
    const size_t one_file = fs::file_size(d / "xy" / "000000.grid");

    // Fits every store as inserted with modest headroom for metadata/overhead.
    const size_t budget = kSlices * one_file + (kSlices * one_file) / 2;
    ScopedEnv b("VC_GRID_CACHE_BYTES", std::to_string(budget));
    NormalGridVolume v(d.string());
    std::vector<std::shared_ptr<const vc::core::util::GridStore>> held;
    for (int i = 0; i < kSlices; ++i) {
        auto g = v.get_grid(0, i);
        REQUIRE(g != nullptr);
        held.push_back(g);
    }
    CHECK(v.cacheStats().liveGridEntries == kSlices);
    v.resetCacheStats();

    vc::core::util::GridStore::QueryScratch scratch;
    for (auto& g : held) {
        g->forEach(away, scratch, [](const std::shared_ptr<std::vector<cv::Point>>&) {});
        CHECK(g->residentBytes() == one_file);
    }
    const auto grown = v.cacheStats();
    CHECK(grown.decodedPathBytes == 0);
    CHECK(grown.bucketIndexBytes == 0);
    CHECK(grown.bucketIndexEntries == 0);

    // Periodic re-count fires at least twice; nothing grew, so nothing evicts.
    for (int i = 0; i < 3 * 65536; ++i) REQUIRE(v.get_grid(0, i % kSlices) != nullptr);
    CHECK(v.cacheStats().gridMisses == 0);
    CHECK(v.cacheStats().liveGridEntries == kSlices);
    fs::remove_all(d);
}

TEST_CASE("Byte budget: legacy v2 bucket indices are still cached and charged")
{
    auto putBE = [](std::vector<uint8_t>& out, uint32_t v) {
        out.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
        out.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
        out.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
        out.push_back(static_cast<uint8_t>(v & 0xFF));
    };

    // Build a minimal valid v2 file: 16 buckets (4x4, cell_size=8), one 2-point
    // path in bucket 0, 15 empty buckets.
    auto d = makeEmptyNgvDir("legacy_v2_buckets", /*sparseVolume=*/1);
    const uint32_t kSide = 4;
    const uint32_t kBuckets = kSide * kSide;
    const uint32_t header_size = 13 * 4;
    std::vector<uint8_t> buckets;
    putBE(buckets, 1u); // bucket 0: 1 path
    putBE(buckets, 0u); // offset 0
    for (uint32_t i = 1; i < kBuckets; ++i) {
        putBE(buckets, 0u); // empty bucket
    }
    std::vector<uint8_t> paths;
    putBE(paths, 0u); // start.x
    putBE(paths, 0u); // start.y
    putBE(paths, 2u); // 2 int8 delta bytes (1 segment)
    paths.push_back(3);
    paths.push_back(3);

    const uint32_t buckets_off = header_size;
    const uint32_t paths_off = buckets_off + static_cast<uint32_t>(buckets.size());
    const uint32_t meta_off = paths_off + static_cast<uint32_t>(paths.size());

    std::vector<uint8_t> file;
    putBE(file, 0x56434753u); // "VCGS"
    putBE(file, 2u);          // version 2
    putBE(file, 0u); putBE(file, 0u);
    putBE(file, kSide * 8u); putBE(file, kSide * 8u);
    putBE(file, 8u);          // cell_size
    putBE(file, kBuckets);
    putBE(file, 1u);          // num_paths
    putBE(file, buckets_off);
    putBE(file, paths_off);
    putBE(file, meta_off);
    putBE(file, 0u);          // json_meta_size
    file.insert(file.end(), buckets.begin(), buckets.end());
    file.insert(file.end(), paths.begin(), paths.end());

    const auto p = d / "xy" / "000000.grid";
    {
        std::ofstream out(p, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(file.data()),
                  static_cast<std::streamsize>(file.size()));
    }

    NormalGridVolume v(d.string());
    auto g = v.get_grid(0, 0);
    REQUIRE(g != nullptr);
    const size_t before = g->residentBytes();
    vc::core::util::GridStore::QueryScratch scratch;
    size_t seen = 0;
    g->forEach(cv::Rect(0, 8, kSide * 8, (kSide - 1) * 8), scratch,
               [&](const std::shared_ptr<std::vector<cv::Point>>&) { ++seen; });
    CHECK(seen == 0);
    const auto st = g->cacheStats();
    CHECK(st.bucketIndexEntries == kSide * (kSide - 1));
    CHECK(st.bucketIndexBytes > 0);
    CHECK(g->residentBytes() - before == st.bucketIndexBytes);

    // Path in bucket 0 still decodes accurately.
    auto hit = g->get(cv::Rect(0, 0, 8, 8));
    REQUIRE(hit.size() == 1);
    REQUIRE(hit[0]->size() == 2);
    CHECK((*hit[0])[0] == cv::Point(0, 0));
    CHECK((*hit[0])[1] == cv::Point(3, 3));
    fs::remove_all(d);
}
