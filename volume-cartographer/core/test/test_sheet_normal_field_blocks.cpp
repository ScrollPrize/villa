#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "vc/core/util/SheetNormalField.hpp"

#include <vc_reader/array.hpp>
#include <vc_reader/native/sheet_normal/normal.hpp>

#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <future>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

// SheetNormalField filters cached blocks of the global 3-voxel lattice and
// assembles patches from them. These tests compare it bit for bit with the
// unblocked per-patch filter (vcr::sheet_normal::CpuWorkspace / cpu()).

namespace
{
namespace sn = vcr::sheet_normal;
constexpr int kShape = 150; // ZYX extent of the synthetic volume
constexpr int B = SheetNormalField::kGradientBlockSites;

// Tilted sheets with deterministic hash noise, so the tensor has a clear
// normal almost everywhere inside the volume.
uint8_t voxel(int x, int y, int z)
{
    std::uint32_t h = std::uint32_t(x) * 73856093u ^ std::uint32_t(y) * 19349663u ^ std::uint32_t(z) * 83492791u;
    h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15;
    const double phase = (0.8 * x + 0.35 * y + 0.5 * z + 4.0 * std::sin(0.05 * y)) / 9.0;
    const double v = 128.0 + 90.0 * std::sin(2 * M_PI * phase) + double(int(h % 41) - 20);
    return uint8_t(std::clamp(v, 0.0, 255.0));
}

struct Source {
    std::atomic<int> computes{0};
    std::atomic<bool> fail{false};
    std::shared_future<void> gate;  // when valid, chunk computes wait on it
    std::chrono::milliseconds delay{0};
};

std::shared_ptr<vcr::Array> syntheticVolume(const std::string& identity, std::shared_ptr<Source> source,
                                            bool memoryCache = true)
{
    vcr::ArraySpec spec;
    spec.identity = identity;
    spec.shape = {kShape, kShape, kShape};
    spec.chunks = {32, 32, 32};
    spec.itemsize = 1;
    spec.fill = {0};
    spec.threads = 0;
    spec.compute = [source](const vcr::Index& chunk, std::uint8_t* out) {
        ++source->computes;
        if (source->gate.valid()) source->gate.wait();
        if (source->delay.count()) std::this_thread::sleep_for(source->delay);
        if (source->fail) throw std::runtime_error("synthetic read failure");
        for (int z = 0; z < 32; ++z) for (int y = 0; y < 32; ++y) for (int x = 0; x < 32; ++x)
            out[(z * 32 + y) * 32 + x] = voxel(int(chunk[2]) * 32 + x, int(chunk[1]) * 32 + y, int(chunk[0]) * 32 + z);
        return true;
    };
    return std::make_shared<vcr::Array>(spec, memoryCache ? std::make_shared<vcr::MemoryCache>(256ULL << 20)
                                                          : std::shared_ptr<vcr::MemoryCache>{});
}

std::array<int, 3> latticeOf(const cv::Vec3f& w)
{
    return {int(std::lround(w[0] / 3.0f)) * 3, int(std::lround(w[1] / 3.0f)) * 3, int(std::lround(w[2] / 3.0f)) * 3};
}

// The unblocked reference: the 109^3 cube around the lattice point, filtered on its own.
std::array<float, 4> reference(vcr::Array& volume, const cv::Vec3f& w, bool continuous)
{
    const auto lattice = latticeOf(w);
    std::vector<uint8_t> cube(std::size_t(sn::width) * sn::width * sn::width);
    volume.read_many({{lattice[2] - 54, lattice[1] - 54, lattice[0] - 54}}, {{sn::width, sn::width, sn::width}},
                     {cube.data()});
    const float center[4] = {48.0f + (continuous ? w[0] - lattice[0] : 0.0f),
                             48.0f + (continuous ? w[1] - lattice[1] : 0.0f),
                             48.0f + (continuous ? w[2] - lattice[2] : 0.0f), 1.0f};
    std::array<float, 4> out{};
    if (!continuous) {
        sn::cpu(cube.data(), center, out.data(), 1);
    } else {
        // Continuous centers can lie below 48 (lround), which cpu() rejects; the
        // field evaluates them on the prepared patch directly.
        sn::CpuWorkspace workspace;
        sn::CpuPatch patch;
        workspace.prepare(cube.data(), patch);
        patch.evaluate(center, out.data());
    }
    return out;
}

std::uint32_t bits(float v)
{
    std::uint32_t b;
    std::memcpy(&b, &v, sizeof b);
    return b;
}

// True when the field's answer has the same raw bits as the reference's.
bool sameBits(const std::optional<cv::Vec3f>& got, const std::array<float, 4>& want)
{
    if (!(want[3] > 0.0f)) return !got.has_value();
    if (!got) return false;
    for (int j = 0; j < 3; ++j)
        if (bits((*got)[j]) != bits(want[j])) return false;
    return true;
}

constexpr int floorDiv(int a, int b) { return a / b - ((a % b != 0) && ((a < 0) != (b < 0))); }

// Distinct gradient blocks the patches of these lattice points cover.
std::size_t uniqueBlocks(const std::vector<cv::Vec3f>& points)
{
    std::set<std::array<int, 3>> blocks;
    for (const auto& w : points) {
        const auto lattice = latticeOf(w);
        std::array<int, 3> lo{}, hi{};
        for (int a = 0; a < 3; ++a) {
            lo[a] = floorDiv(lattice[a] / 3 - 16, B);
            hi[a] = floorDiv(lattice[a] / 3 + 16, B);
        }
        for (int z = lo[2]; z <= hi[2]; ++z) for (int y = lo[1]; y <= hi[1]; ++y) for (int x = lo[0]; x <= hi[0]; ++x)
            blocks.insert({x, y, z});
    }
    return blocks.size();
}

std::vector<cv::Vec3f> parityPoints()
{
    return {
        // interior, on and off the lattice
        {75.f, 75.f, 75.f}, {76.2f, 73.9f, 77.4f}, {88.6f, 61.1f, 70.2f}, {64.5f, 90.f, 81.3f},
        // patch crosses the far volume faces
        {140.f, 75.f, 75.f}, {75.f, 147.3f, 120.8f}, {131.7f, 129.2f, 148.9f},
        // patch starts before the origin (negative start; negative lattice sites)
        {10.f, 75.f, 75.f}, {1.4f, 2.6f, 0.2f}, {40.1f, 20.7f, 53.9f},
        // queries outside the volume (negative lattice points and blocks)
        {-4.4f, 30.f, 60.f}, {-61.f, -40.2f, -7.9f}, {170.f, 75.f, -20.f},
        // far outside: only fill, so no normal
        {600.f, 600.f, 600.f},
    };
}
} // namespace

TEST_CASE("blocked gradients give bit-identical normals to unblocked patches")
{
    auto source = std::make_shared<Source>();
    auto volume = syntheticVolume("sheet-normal-blocks-parity", source);
    for (bool continuous : {false, true}) {
        SheetNormalField field(volume);
        int valid = 0, checked = 0;
        auto check = [&](const cv::Vec3f& w) {
            const auto want = reference(*volume, w, continuous);
            const auto got = field.normalAt(w, continuous);
            CHECK_MESSAGE(sameBits(got, want), "point " << w << " continuous " << continuous);
            valid += want[3] > 0.0f;
            ++checked;
        };
        for (const auto& w : parityPoints()) check(w);
        // Every lattice offset within one 3-voxel cell and block boundaries in each axis.
        for (int i = 0; i < 27; ++i)
            check({3.f * B * 2 + float(i % 3) * 1.1f - 1.4f, 3.f * B * 3 + float((i / 3) % 3) * 1.2f - 1.3f,
                   3.f * B + float(i / 9) - 1.f});
        // Repeated queries come from the caches and stay identical.
        for (const auto& w : parityPoints()) check(w);
        CHECK(valid > checked / 2);
        // The near-origin query yields a usable normal, so the negative-start path is exercised.
        CHECK(field.normalAt({10.f, 75.f, 75.f}, continuous).has_value());
    }
}

TEST_CASE("offline normals require only the chunks of the requested patch")
{
    auto volume = syntheticVolume("sheet-normal-blocks-offline", std::make_shared<Source>());
    const cv::Vec3f point(60.f, 75.f, 90.f);
    const auto want = reference(*volume, point, false);
    auto spec = volume->spec();
    spec.offline = true;
    SheetNormalField field(std::make_shared<vcr::Array>(spec, volume->memory_cache()));

    CHECK(sameBits(field.normalAt(point), want));
    CHECK_THROWS_AS(field.normalAt({60.f, 75.f, 84.f}), vcr::CacheMiss);
}

TEST_CASE("concurrent workers read each uncached block once")
{
    auto source = std::make_shared<Source>();
    source->delay = std::chrono::milliseconds(2);  // widen the window in which workers overlap
    auto volume = syntheticVolume("sheet-normal-blocks-flight", source, /*memoryCache=*/false);
    // The same voxels without the delay, for the references.
    auto referenceVolume = syntheticVolume("sheet-normal-blocks-flight-reference", std::make_shared<Source>());
    std::vector<cv::Vec3f> points;
    for (int i = 0; i < 6; ++i) points.push_back({60.f + 5.f * i, 70.f + 2.f * i, 80.f - 4.f * i});
    for (bool continuous : {false, true}) {
        std::vector<std::array<float, 4>> want;
        for (const auto& w : points) want.push_back(reference(*referenceVolume, w, continuous));
        SheetNormalField field(volume);
        constexpr int kThreads = 8;
        std::barrier start(kThreads);
        std::vector<std::vector<std::optional<cv::Vec3f>>> results(kThreads);
        std::vector<std::thread> threads;
        for (int t = 0; t < kThreads; ++t) {
            threads.emplace_back([&, t] {
                start.arrive_and_wait();
                for (std::size_t i = 0; i < points.size(); ++i)
                    results[t].push_back(field.normalAt(points[(i + t) % points.size()], continuous));
            });
        }
        for (auto& thread : threads) thread.join();
        const auto stats = field.cacheStats();
        // One read per distinct block, not one per worker (8x) or per patch.
        CHECK(stats.blockReads == uniqueBlocks(points));
        CHECK(stats.cachedBlocks == uniqueBlocks(points));
        for (int t = 0; t < kThreads; ++t)
            for (std::size_t i = 0; i < points.size(); ++i)
                CHECK(sameBits(results[t][i], want[(i + t) % points.size()]));
    }
}

TEST_CASE("a failed block read wakes every waiting worker and is retried")
{
    auto source = std::make_shared<Source>();
    std::promise<void> release;
    source->gate = release.get_future().share();
    source->fail = true;
    auto volume = syntheticVolume("sheet-normal-blocks-failure", source, /*memoryCache=*/false);
    SheetNormalField field(volume);
    const cv::Vec3f w(75.f, 75.f, 75.f);
    constexpr int kThreads = 8;
    std::vector<std::future<bool>> workers;
    for (int t = 0; t < kThreads; ++t)
        workers.push_back(std::async(std::launch::async, [&] {
            try {
                field.normalAt(w, true);
            } catch (const std::runtime_error&) {
                return true;
            }
            return false;
        }));
    // Let every worker reach the in-flight block (or the chunk) before failing it.
    while (source->computes.load() == 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    release.set_value();
    for (auto& worker : workers) {
        REQUIRE(worker.wait_for(std::chrono::seconds(30)) == std::future_status::ready);
        CHECK(worker.get());
    }
    // No in-flight entry survives the failure: the next query reads again and succeeds.
    source->fail = false;
    CHECK(sameBits(field.normalAt(w, true), reference(*volume, w, true)));
}

TEST_CASE("the block cache stays within its budget and refills evicted blocks")
{
    auto source = std::make_shared<Source>();
    auto volume = syntheticVolume("sheet-normal-blocks-evict", source);
    constexpr std::size_t kBlockBytes = 7ULL * B * B * B * sizeof(float);
    const std::vector<cv::Vec3f> points{{60.f, 60.f, 60.f}, {120.f, 120.f, 120.f}, {60.f, 60.f, 60.f}};
    // Room for one patch's blocks and a few more, not for both distinct patches'.
    const std::size_t budgetBlocks = uniqueBlocks({points[0]}) + 3;
    REQUIRE(uniqueBlocks({points[0], points[1]}) > budgetBlocks);
    SheetNormalField::Options options;
    options.blockCacheBytes = budgetBlocks * kBlockBytes;
    options.patchCacheBytes = 0;
    SheetNormalField field(volume, options);
    std::size_t reads = 0;
    for (const auto& w : points) {
        CHECK(sameBits(field.normalAt(w, true), reference(*volume, w, true)));
        const auto stats = field.cacheStats();
        CHECK(stats.cachedBlockBytes <= options.blockCacheBytes);
        CHECK(stats.cachedBlocks <= budgetBlocks);
        CHECK(stats.cachedPatches == 0);
        CHECK(stats.blockReads > reads);  // evicted blocks are read again
        reads = stats.blockReads;
    }

    // A budget below one block caches nothing and still answers exactly.
    options.blockCacheBytes = kBlockBytes - 1;
    SheetNormalField uncached(volume, options);
    for (const auto& w : points) CHECK(sameBits(uncached.normalAt(w, false), reference(*volume, w, false)));
    CHECK(uncached.cacheStats().cachedBlocks == 0);
}
