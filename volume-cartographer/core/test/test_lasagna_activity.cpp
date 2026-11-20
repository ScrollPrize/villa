// Read activity of Lasagna data: a dataset opened with an ActivityMeter
// (LasagnaDatasetOpenOptions::activity) reports the chunk reads of every
// array later opened from it, and the whole-array download loop reports only
// its chunk requests.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "vc/lasagna/ArrayObjectDownload.hpp"
#include "vc/lasagna/Dataset.hpp"
#include "vc/lasagna/LasagnaNormalSampler.hpp"

#include <vc_reader/zarr_write.hpp>

#include <atomic>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <future>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct TempDir {
    fs::path path;
    TempDir()
    {
        std::mt19937_64 rng(std::random_device{}());
        path = fs::temp_directory_path() / ("vc_lasagna_activity_" + std::to_string(rng()));
        fs::create_directories(path);
    }
    ~TempDir() { std::error_code ec; fs::remove_all(path, ec); }
};

// A local packed dataset whose one chunk holds a +X normal everywhere.
fs::path writeDataset(const fs::path& dir)
{
    vcr::zarr::CreateOptions options;
    options.shape = {3, 2, 2, 2};
    options.chunks = {3, 2, 2, 2};
    options.compressor = "";
    options.fillValue = 0.0;
    auto writer = vcr::zarr::Writer::create(dir / "pred.zarr", options);
    std::vector<uint8_t> payload(3 * 2 * 2 * 2, 128);
    std::fill(payload.begin(), payload.begin() + 16, 255);
    writer.writeChunk(vcr::Index(4, 0), payload.data(), payload.size());
    const auto manifest = dir / "dataset.lasagna.json";
    std::ofstream(manifest) << R"({
        "version": 2,
        "packed_channel_view": true,
        "source_to_base": 1.0,
        "grad_mag_encode_scale": 255.0,
        "grad_mag_factor": 1.0,
        "groups": {"pred": {"zarr": "pred.zarr", "scaledown": 0, "channels": ["grad_mag", "nx", "ny"]}}
    })";
    return manifest;
}

}  // namespace

TEST_CASE("A dataset's meter sees the reads of the samplers built from it, and keeps them")
{
    const TempDir dir;
    const auto manifestPath = writeDataset(dir.path);
    const auto meter = std::make_shared<vcr::ActivityMeter>();
    vc::lasagna::LasagnaDatasetOpenOptions options;
    options.activity = meter;
    const auto dataset = vc::lasagna::LasagnaDataset::open(manifestPath, options);
    CHECK(dataset.manifest().activity == meter);
    CHECK(meter->disk_completed == 0);  // opening reads no chunk
    {
        const vc::lasagna::LasagnaNormalSampler sampler(dataset);
        CHECK(sampler.sampleNormal({0.5, 0.5, 0.5}).valid);
    }
    const auto afterFirst = meter->disk_completed.load();
    CHECK(afterFirst > 0);
    CHECK(meter->disk_active == 0);
    CHECK(meter->network_started == 0);

    // A derived dataset (how VC3D makes rescaled and fibre-normal datasets)
    // reports into the same meter and reads through the same caches: a fresh
    // sampler finds the chunk in memory and reads nothing.
    const auto derived = dataset.atWorkingScale(1.0);
    CHECK(derived.manifest().activity == meter);
    {
        const vc::lasagna::LasagnaNormalSampler sampler(derived);
        CHECK(sampler.sampleNormal({0.5, 0.5, 0.5}).valid);
    }
    CHECK(meter->disk_completed == afterFirst);
    // Through caches of its own it reads the chunk again, into that meter.
    const auto cold = derived.withDetachedCaches(vc::VolumeCaches::detached(std::size_t(1) << 20));
    {
        const vc::lasagna::LasagnaNormalSampler sampler(cold);
        CHECK(sampler.sampleNormal({0.5, 0.5, 0.5}).valid);
    }
    CHECK(meter->disk_completed > afterFirst);
    CHECK(meter->disk_active == 0);

    // Opened without a meter: the same reads, reported nowhere.
    const auto before = meter->disk_completed.load();
    const auto plain = vc::lasagna::LasagnaDataset::open(manifestPath);
    CHECK(plain.manifest().activity == nullptr);
    CHECK(vc::lasagna::LasagnaNormalSampler(plain).sampleNormal({0.5, 0.5, 0.5}).valid);
    CHECK(meter->disk_completed == before);
}

TEST_CASE("Zarr metadata objects are told from chunks and shards")
{
    using vc::lasagna::isZarrMetadataObject;
    for (const char* name : {".zarray", ".zattrs", ".zgroup", ".zmetadata", "zarr.json", "2/.zarray", "a/b/zarr.json"})
        CHECK(isZarrMetadataObject(name));
    for (const char* name : {"0.0.0", "0/0/0", "c/0/0/0", "2/1.2.3", "zarr.json.bak", "x.zarray"})
        CHECK_FALSE(isZarrMetadataObject(name));
}

TEST_CASE("The array download loop reports chunk requests only, while they are in flight")
{
    using Body = std::vector<std::uint8_t>;
    vcr::ActivityMeter meter;
    std::mutex keptMutex;
    std::set<std::string> kept;
    const auto keep = [&](const std::string& relative, const Body&) {
        // Storing an object is never network activity.
        CHECK(meter.network_active == 0);
        std::lock_guard lock(keptMutex);
        kept.insert(relative);
    };

    SUBCASE("metadata objects alone leave the meter untouched")
    {
        const std::vector<std::string> objects{".zarray", ".zattrs", "zarr.json"};
        CHECK(vc::lasagna::downloadArrayObjects(
            objects, 1, [](const std::string&, Body& body) { body = {1}; return true; }, keep, &meter));
        CHECK(kept.size() == 3);
        CHECK(meter.network_started == 0);
        CHECK(meter.network_active == 0);
    }

    SUBCASE("every object is downloaded; only chunks and shards are counted")
    {
        const std::vector<std::string> objects{".zarray", "0.0.0", "0.0.1", ".zattrs", "0.0.2"};
        std::atomic<std::size_t> reported{0};
        CHECK(vc::lasagna::downloadArrayObjects(
            objects, 1,
            [&](const std::string& relative, Body& body) {
                CHECK(meter.network_active == (vc::lasagna::isZarrMetadataObject(relative) ? 0 : 1));
                body = {1};
                return true;
            },
            keep, &meter, [&](std::size_t done) { reported = done; }));
        CHECK(kept.size() == objects.size());
        CHECK(reported == objects.size());
        CHECK(meter.network_started == 3);
        CHECK(meter.network_active == 0);
    }

    SUBCASE("a request in flight is visible until it returns")
    {
        std::mutex mutex;
        std::condition_variable changed;
        bool entered = false, release = false;
        auto finished = std::async(std::launch::async, [&] {
            return vc::lasagna::downloadArrayObjects(
                {"0.0.0"}, 1,
                [&](const std::string&, Body& body) {
                    std::unique_lock lock(mutex);
                    entered = true;
                    changed.notify_all();
                    changed.wait(lock, [&] { return release; });
                    body = {1};
                    return true;
                },
                keep, &meter);
        });
        {
            std::unique_lock lock(mutex);
            changed.wait(lock, [&] { return entered; });
            CHECK(meter.network_active == 1);
            CHECK(meter.network_started == 1);
            release = true;
            changed.notify_all();
        }
        CHECK(finished.get());
        CHECK(meter.network_active == 0);
    }

    SUBCASE("a failed or missing object propagates and leaves nothing in flight")
    {
        CHECK_THROWS_AS(vc::lasagna::downloadArrayObjects(
                            {"0.0.0"}, 2,
                            [](const std::string&, Body&) -> bool { throw std::runtime_error("connection reset"); },
                            keep, &meter),
                        std::runtime_error);
        CHECK(meter.network_active == 0);
        CHECK_THROWS_AS(vc::lasagna::downloadArrayObjects(
                            {"0.0.1"}, 1, [](const std::string&, Body&) { return false; }, keep, &meter),
                        std::runtime_error);
        CHECK(meter.network_active == 0);
        CHECK(meter.network_started == 2);
        CHECK(kept.empty());
    }

    SUBCASE("cancellation stops the loop with nothing in flight")
    {
        std::atomic<bool> cancel{false};
        const std::vector<std::string> objects{"0.0.0", "0.0.1", "0.0.2"};
        const bool completed = vc::lasagna::downloadArrayObjects(
            objects, 1,
            [&](const std::string&, Body& body) {
                cancel = true;  // during the first request
                body = {1};
                return true;
            },
            keep, &meter, {}, [&] { return cancel.load(); });
        CHECK_FALSE(completed);
        CHECK(kept.size() == 1);
        CHECK(meter.network_started == 1);
        CHECK(meter.network_active == 0);
    }

    SUBCASE("no meter, same downloads")
    {
        CHECK(vc::lasagna::downloadArrayObjects(
            {"0.0.0", ".zarray"}, 2, [](const std::string&, Body& body) { body = {1}; return true; }, keep, nullptr));
        CHECK(kept.size() == 2);
    }
}
