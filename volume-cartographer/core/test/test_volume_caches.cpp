// The cache contract of volume data: every reader of every volume and dataset
// reads through the caches of the process.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "vc/core/types/Volume.hpp"
#include "vc/core/util/RemoteCacheSettings.hpp"
#include "vc/lasagna/ChannelSampler.hpp"
#include "vc/lasagna/Dataset.hpp"
#include "vc/lasagna/LasagnaNormalSampler.hpp"

#include <vc_reader/array.hpp>
#include <vc_reader/cache.hpp>
#include <vc_reader/zarr.hpp>
#include <vc_reader/zarr_write.hpp>

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct TempDir {
    fs::path path;
    explicit TempDir(const std::string& tag)
    {
        std::mt19937_64 rng(std::random_device{}());
        path = fs::temp_directory_path() / ("vc_volume_caches_" + tag + "_" + std::to_string(rng()));
        fs::create_directories(path);
    }
    ~TempDir() { std::error_code ec; fs::remove_all(path, ec); }
};

// A 16^3 uint8 array in eight 8^3 chunks, every voxel `value`.
void writeConstant(const fs::path& path, std::uint8_t value)
{
    const vcr::zarr::CreateOptions options{.shape = {16, 16, 16}, .chunks = {8, 8, 8}, .compressor = ""};
    vcr::zarr::Writer::create(path, options);
    const std::vector<std::uint8_t> voxels(16 * 16 * 16, value);
    vcr::zarr::Writer::open(path).writeRegion({0, 0, 0}, {16, 16, 16}, voxels.data());
}

// A Lasagna normal dataset (nx, ny, grad_mag: one array each) with normal +x.
fs::path writeNormalDataset(const fs::path& dir)
{
    writeConstant(dir / "grad_mag.zarr", 255);
    writeConstant(dir / "nx.zarr", 255);
    writeConstant(dir / "ny.zarr", 128);
    const auto manifest = dir / "dataset.lasagna.json";
    std::ofstream(manifest) << R"({
        "version": 2, "source_to_base": 1.0, "base_shape_zyx": [16, 16, 16],
        "grad_mag_encode_scale": 255.0, "grad_mag_factor": 1.0,
        "groups": {
            "grad_mag_group": {"zarr": "grad_mag.zarr", "scaledown": 0, "channels": ["grad_mag"]},
            "nx_group": {"zarr": "nx.zarr", "scaledown": 0, "channels": ["nx"]},
            "ny_group": {"zarr": "ny.zarr", "scaledown": 0, "channels": ["ny"]}
        }
    })";
    return manifest;
}

// Points in three of the eight chunks of each array.
const std::vector<cv::Vec3f> kPoints{{2, 2, 2}, {3, 5, 4}, {12, 3, 2}, {12, 12, 12}, {13, 11, 12}};

std::vector<vc::lasagna::LasagnaNormalSampler::FloatNormalSample> sample(
    const vc::lasagna::LasagnaNormalSampler& sampler, double scale = 1.0)
{
    std::vector<cv::Vec3f> points;
    for (const auto& point : kPoints)
        points.push_back(point * float(1.0 / scale));
    std::vector<vc::lasagna::LasagnaNormalSampler::FloatNormalSample> values;
    (void)sampler.sampleNormalBatch(points, 1, values);
    REQUIRE(values.size() == kPoints.size());
    for (const auto& value : values) {
        REQUIRE(value.valid);
        CHECK(value.normal[0] == doctest::Approx(1.0));
    }
    return values;
}

// What a memory cache has been asked for and holds.
struct CacheUse {
    std::uint64_t misses = 0;
    std::size_t chunks = 0, bytes = 0;
    bool operator==(const CacheUse&) const = default;
};

CacheUse useOf(const std::shared_ptr<vcr::MemoryCache>& cache)
{
    REQUIRE(cache->wait_for_maintenance());
    return {cache->misses(), cache->size(), cache->nbytes()};
}

std::uint64_t memoryHits(const vc::lasagna::LasagnaNormalSampler& sampler)
{
    std::uint64_t hits = 0;
    std::set<const vcr::Array*> seen;
    for (const auto& binding : sampler.regionChannels())
        if (seen.insert(binding.array.get()).second)
            hits += binding.array->stats().memory_hits.load();
    return hits;
}

} // namespace

// First in the file: nothing may have created the process memory cache yet.
TEST_CASE("a dataset reads through the process caches, created on the first read")
{
    const TempDir dir("process");
    vcr::cache::configureProcessCaches({.memoryBytes = std::size_t(8) << 20});

    const auto dataset = vc::lasagna::LasagnaDataset::open(writeNormalDataset(dir.path));
    // Opening and checking a dataset reads metadata only.
    CHECK_NOTHROW(vc::lasagna::validateLasagnaNormalDatasetStructure(dataset));
    CHECK_FALSE(vcr::cache::processMemoryCacheCreated());

    const vc::lasagna::LasagnaNormalSampler sampler(dataset);
    REQUIRE(vcr::cache::processMemoryCacheCreated());
    const auto memory = vcr::cache::processMemoryCache();
    CHECK(memory->max_bytes() == std::size_t(8) << 20);
    for (const auto& binding : sampler.regionChannels())
        CHECK(binding.array->memory_cache() == memory);
    (void)sample(sampler);
    CHECK(useOf(memory).chunks > 0);

    // Channel arrays opened directly go through the same cache.
    const auto* group = dataset.manifest().groupForChannel("nx");
    REQUIRE(group != nullptr);
    CHECK(vc::lasagna::openLasagnaGroupArray(dataset, *group).array->memory_cache() == memory);
    CHECK(vc::lasagna::openLasagnaGroupArrayUncached(dataset, *group).array->memory_cache() == nullptr);

    // The process has one budget: setting another resizes the one cache.
    vcr::cache::configureProcessCaches({.memoryBytes = std::size_t(16) << 20});
    CHECK(vcr::cache::processMemoryCache() == memory);
    CHECK(memory->max_bytes() == std::size_t(16) << 20);
}

TEST_CASE("readers of one dataset share the cache: the second reads no chunk the first read")
{
    const TempDir dir("shared");
    const auto dataset = vc::lasagna::LasagnaDataset::open(writeNormalDataset(dir.path));
    const auto memory = vcr::cache::processMemoryCache();

    const vc::lasagna::LasagnaNormalSampler first(dataset);
    const auto expected = sample(first);
    const auto afterFirst = useOf(memory);

    // A sampler built afterwards opens the arrays again and finds every chunk
    // in the cache: nothing new is looked up in vain, read or stored.
    const vc::lasagna::LasagnaNormalSampler second(dataset);
    const auto values = sample(second);
    CHECK(useOf(memory) == afterFirst);
    CHECK(memoryHits(second) > 0);
    for (std::size_t i = 0; i < values.size(); ++i)
        CHECK(values[i].normal == expected[i].normal);

    // So do channel bindings made beside the samplers.
    vc::lasagna::LasagnaGroupArrays arrays(dataset);
    const auto nx = vc::lasagna::bindLasagnaChannel(arrays, "nx");
    CHECK(nx.array->memory_cache() == memory);
    for (const auto& point : kPoints)
        CHECK(vc::lasagna::sampleLasagnaChannel(nx, cv::Vec3d(point)).value() == 255);
    CHECK(useOf(memory) == afterFirst);

    // And other views of the same data: another working scale, a changed
    // manifest, a copy.
    const auto scaled = dataset.atWorkingScale(2.0);
    CHECK(scaled.manifest().workingToBaseScale == 2.0);
    const vc::lasagna::LasagnaNormalSampler scaledSampler(scaled);
    (void)sample(scaledSampler, 2.0);
    CHECK(useOf(memory) == afterFirst);
    CHECK(memoryHits(scaledSampler) > 0);
    auto manifest = dataset.manifest();
    manifest.raw["note"] = "another view";
    const vc::lasagna::LasagnaDataset copy{vc::lasagna::LasagnaDataset(std::move(manifest))};
    const vc::lasagna::LasagnaNormalSampler copySampler(copy);
    (void)sample(copySampler);
    CHECK(useOf(memory) == afterFirst);
    CHECK_THROWS(dataset.atWorkingScale(0.0));
}

TEST_CASE("a volume opened from a path reads through the process caches")
{
    const TempDir dir("volume");
    const auto root = dir.path / "volume.zarr";
    const vcr::zarr::CreateOptions levelZero{.shape = {16, 16, 16}, .chunks = {8, 8, 8}, .compressor = "", .overwrite = true};
    vcr::zarr::Writer::create(root / "0", levelZero);
    vcr::zarr::createPyramidLevels(root, levelZero, {.levels = 1});
    vcr::zarr::createGroup(root, nlohmann::json{{"multiscales", nlohmann::json::array({vcr::zarr::omeMultiscales({.levels = 1})})}});
    std::vector<std::uint8_t> voxels(16 * 16 * 16);
    for (std::size_t i = 0; i < voxels.size(); ++i) voxels[i] = std::uint8_t(i % 251);
    vcr::zarr::Writer::open(root / "0").writeRegion({0, 0, 0}, {16, 16, 16}, voxels.data());

    const auto volume = Volume::New(root);
    REQUIRE(volume);
    const auto memory = vcr::cache::processMemoryCache();
    CHECK(volume->sourceOpenOptions().memoryCache == memory);
    CHECK(volume->uncachedSourceOpenOptions().memoryCache == nullptr);
    CHECK(volume->remoteCacheRoot().empty());

    // Two readers that each open the level: the second finds the chunks the
    // first decoded.
    const auto read = [&](const vcr::zarr::OpenedArray& level) {
        std::vector<std::uint8_t> out(16 * 16 * 16);
        level.array->read_many({vcr::Index{0, 0, 0}}, {vcr::Index{16, 16, 16}}, {out.data()});
        CHECK(out == voxels);
    };
    const auto first = vcr::zarr::openPyramidLevel(volume->sourceLocation(), 0, volume->sourceOpenOptions());
    read(first);
    const auto afterFirst = useOf(memory);
    const auto second = vcr::zarr::openPyramidLevel(volume->sourceLocation(), 0, volume->sourceOpenOptions());
    CHECK(second.array->memory_cache() == first.array->memory_cache());
    read(second);
    CHECK(useOf(memory) == afterFirst);
    CHECK(second.array->stats().memory_hits.load() > 0);
}

TEST_CASE("remote sources are cached under the directory the process was given last")
{
    const TempDir dir("roots");
    const auto rootOf = [&](const char* name) { return fs::absolute(dir.path / name).lexically_normal(); };
    vcr::cache::configureProcessCaches({.diskRoot = dir.path / "first"});
    CHECK(vc::settings::remoteCachePath() == rootOf("first"));

    // Remote reads always have a disk cache: their options carry the root and
    // the shared memory cache; the uncached options keep the disk cache.
    const auto options = vc::settings::volumeOpenOptions(true);
    CHECK(options.cacheDirs == std::vector<std::string>{rootOf("first").string()});
    CHECK(options.memoryCache == vcr::cache::processMemoryCache());
    const auto uncached = vc::settings::uncachedVolumeOpenOptions(true);
    CHECK(uncached.cacheDirs == std::vector<std::string>{rootOf("first").string()});
    CHECK(uncached.memoryCache == nullptr);
    CHECK(vc::settings::volumeOpenOptions(false).cacheDirs.empty());

    vcr::cache::configureProcessCaches({.diskRoot = dir.path / "second"});
    CHECK(vc::settings::volumeOpenOptions(true).cacheDirs == std::vector<std::string>{rootOf("second").string()});
}
