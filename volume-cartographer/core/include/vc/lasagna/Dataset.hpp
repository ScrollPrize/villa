#pragma once

#include <vc_reader/native/reader_types.hpp>
#include "vc/core/util/VolumeCaches.hpp"
#include "vc/lasagna/Manifest.hpp"

#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace vcr::zarr { struct OpenedArray; }

namespace vc::lasagna {

inline constexpr const char* kLasagnaRemoteMarker = "lasagna-remote.json";

// The remote marker of a local copy's manifest: beside a sidecar manifest, and
// beside the Zarr store that embeds a compact one. `manifest` is the manifest
// file or the store's directory. nullopt without a marker naming it.
struct LasagnaRemoteCopy {
    std::filesystem::path marker;
    std::filesystem::path manifestFile;  // relative to the artifact
};
[[nodiscard]] std::optional<LasagnaRemoteCopy> lasagnaRemoteCopy(const std::filesystem::path& manifest);
// The location a manifest file is attached and reopened by: a compact
// manifest's Zarr store, else the file itself.
[[nodiscard]] std::filesystem::path lasagnaDatasetPath(const std::filesystem::path& manifestFile);

struct LasagnaDatasetOpenOptions {
    double workingToBaseScale = 1.0;
    bool refreshManifest = false;  // read a remote manifest again even when it is cached
    // False forces anonymous S3 access for both the manifest and its groups.
    bool discoverAwsCredentials = true;
    // Reports the chunk reads of every array later opened from this dataset
    // (samplers, prediction fields, copies of its manifest). The opener knows
    // what the dataset is being read as; it is fixed for the dataset's life.
    std::shared_ptr<vcr::ActivityMeter> activity;
    // =====================================================================
    // WARNING: LEAVE UNSET. Unset, the dataset is linked to the process
    // caches (vc::VolumeCaches::process()) and shares its memory cache and
    // remote disk cache with every other reader of this process.
    // Set (only vc::VolumeCaches::detached() makes a value), the dataset
    // reads through caches of its own: nothing the process already decoded
    // is reused, and a remote manifest and its chunks are cached under the
    // detached root. Only for tests that count reads and benchmarks of cold
    // reads.
    // =====================================================================
    std::shared_ptr<vc::VolumeCaches> detachedCaches;
};

struct MaterializedLasagnaManifest {
    std::filesystem::path path;
    std::string location;  // where requests went: the location as given, query kept, no slash ending its path
    bool cacheHit = false;
};

// A remote manifest fetched whole into vc_reader's file cache under
// `remoteCacheRoot` (at the location's place there, under the root's byte limit
// and free-space floor); a cached copy is used unless `refreshManifest`. A
// local location is returned as it is. LasagnaDataset::openLocation uses the
// remote cache root of the dataset's caches.
[[nodiscard]] MaterializedLasagnaManifest materializeLasagnaManifest(
    const std::string& manifestLocation, const std::filesystem::path& remoteCacheRoot,
    bool refreshManifest = false, bool discoverAwsCredentials = true);
[[nodiscard]] std::string lasagnaGroupSourceLocation(
    const LasagnaChannelGroup& group);

// For a local copy of a remote dataset's manifest (opened beside its
// lasagna-remote.json marker), fetch the provenance record the manifest names
// (its "provenance" file, e.g. inference.json) beside it unless already
// there, as the dataset's identity reads it; nothing for any other manifest.
// The fetcher, empty by default, replaces the download in tests: it writes
// the object at `location` to `temporary`.
using LasagnaFileFetcher =
    std::function<void(const std::string& location, const std::filesystem::path& temporary)>;
void cacheLasagnaProvenance(const LasagnaDatasetManifest& manifest,
                            const LasagnaFileFetcher& fetcher = {});

// An opened Lasagna dataset: its manifest and the cache infrastructure every
// read of its channel arrays goes through. The caches are linked when the
// dataset is constructed (the process caches, created on first use) and are
// the only ones its readers can use: LasagnaGroupArrays, LasagnaNormalSampler,
// FiberPredictionField and openLasagnaGroupArray take the dataset and have no
// cache parameters. Copies and derived datasets keep the caches.
class LasagnaDataset {
public:
    // A dataset of a manifest built in memory, linked to the process caches.
    explicit LasagnaDataset(LasagnaDatasetManifest manifest);

    static LasagnaDataset open(
        const std::filesystem::path& manifestPath,
        LasagnaDatasetOpenOptions options = {});
    static LasagnaDataset openLocation(
        const std::string& manifestLocation,
        LasagnaDatasetOpenOptions options = {});

    [[nodiscard]] const LasagnaDatasetManifest& manifest() const noexcept;
    [[nodiscard]] bool hasNormalSource() const noexcept;

    // The caches this dataset's arrays are read through.
    [[nodiscard]] const std::shared_ptr<vc::VolumeCaches>& caches() const noexcept { return caches_; }

    // Another view of this dataset's data (another working scale, renamed
    // channels, a subset of groups): `manifest` read through this dataset's
    // caches. Every dataset made from another one is made here.
    [[nodiscard]] LasagnaDataset derived(LasagnaDatasetManifest manifest) const;
    // This dataset in another working space (LasagnaDatasetManifest::
    // workingToBaseScale), through the same caches.
    [[nodiscard]] LasagnaDataset atWorkingScale(double workingToBaseScale) const;

    // =====================================================================
    // WARNING: DETACHES FROM THE SHARED CACHES.
    // This dataset read through `detached` (vc::VolumeCaches::detached())
    // instead of the caches it was opened with: nothing the process already
    // decoded is reused. Only for tests that count reads and benchmarks of
    // cold reads; application and tool code never calls this.
    // =====================================================================
    [[nodiscard]] LasagnaDataset withDetachedCaches(std::shared_ptr<vc::VolumeCaches> detached) const;

private:
    LasagnaDataset(LasagnaDatasetManifest manifest, std::shared_ptr<vc::VolumeCaches> caches);

    LasagnaDatasetManifest manifest_;
    std::shared_ptr<vc::VolumeCaches> caches_;
};

// A channel group's Zarr array opened through vc_reader and the dataset's
// caches: its decoded chunks are held in the shared memory cache, and a remote
// group's chunks are cached on disk under the caches' remote cache root.
// `group` is a group of dataset.manifest(), whose activity meter receives
// the array's chunk reads.
[[nodiscard]] vcr::zarr::OpenedArray openLasagnaGroupArray(
    const LasagnaDataset& dataset, const LasagnaChannelGroup& group,
    std::size_t readerThreads=0);
// The same array without a memory cache, for reads whose chunks must not be
// kept: one pass over every chunk, or the source of a computed array whose
// results are cached instead. A remote group keeps its disk cache.
[[nodiscard]] vcr::zarr::OpenedArray openLasagnaGroupArrayUncached(
    const LasagnaDataset& dataset, const LasagnaChannelGroup& group);

// Select predicted sheet normals while preserving the compound channel layout.
[[nodiscard]] LasagnaDataset fiberSheetNormalDataset(const LasagnaDataset& prediction);

// The directory cacheLasagnaChannelArray keeps a remote group's Zarr array
// in, byte for byte; nullopt for a local group. It sits under
// `remoteCacheRoot` (the remote cache root of the dataset's caches), apart
// from the vc_reader cache of the same array (whose chunks may be stored
// decoded).
[[nodiscard]] std::optional<std::filesystem::path> lasagnaChannelArrayCacheDirectory(
    const std::filesystem::path& remoteCacheRoot, const LasagnaChannelGroup& group);

struct LasagnaArrayCacheProgress {
    std::size_t done = 0;
    std::size_t total = 0;
};

// Fetch every object of a remote group's Zarr array (an S3 listing of it)
// byte for byte, so lasagnaChannelArrayCacheDirectory reads as a complete
// local directory Zarr. The objects are written outside the cache budget's
// accounting, so its eviction cannot take them while this process runs. A
// marker there records the objects; a later call that finds them all still
// cached fetches nothing, and one that finds some evicted fetches those again.
// Returns false when `cancelled` stops it; throws when an object cannot be
// listed, fetched or kept. `progress` is called from worker threads.
// `activity` sees the chunk and shard downloads (not metadata objects, not the
// writes): see downloadArrayObjects.
bool cacheLasagnaChannelArray(
    const std::filesystem::path& remoteCacheRoot,
    const LasagnaChannelGroup& group,
    const std::function<void(const LasagnaArrayCacheProgress&)>& progress = {},
    const std::function<bool()>& cancelled = {},
    std::shared_ptr<vcr::ActivityMeter> activity = {});

} // namespace vc::lasagna
