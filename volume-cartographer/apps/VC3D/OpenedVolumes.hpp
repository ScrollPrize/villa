#pragma once

#include <vc_reader/affine.hpp>
#include <vc_reader/grid.hpp>
#include "DataActivity.hpp"

#include <vc_reader/zarr.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

class Volume;

namespace vcr::reader_cuda { class Reader; class Pool; }

// The pyramid levels of volumes that VC3D's tools sample, each opened once and
// shared. Their decoded chunks are held in the process memory cache
// (vc::VolumeCaches::process()), which every volume and Lasagna dataset the
// application opens is linked to from its construction; CState sets its budget
// from the RAM cache setting before the first volume is read.
class OpenedVolumes {
public:
    struct Level {
        std::shared_ptr<vcr::zarr::OpenedArray> array;  // the opened physical level
        vcr::zarr::LevelPlacement working;              // placement of the volume's working level 0
        // World points (the project's reference voxels, XYZ) to the volume's
        // working level-0 voxels: the volume's world placement.
        vcr::catalog::Affine fromWorld;
        // Samples the level on the GPU, when the settings turn GPU viewer sampling on
        // and the level is uint8; null otherwise. Every viewer samples through it.
        std::shared_ptr<vcr::reader_cuda::Reader> cuda;
        std::optional<std::int64_t> channel;

        // The level for vcr::grid: world points to its indices, with `cuda`
        // (this level's reader, or null to sample on the CPU).
        vcr::grid::Level grid(vcr::reader_cuda::Reader* cuda) const;
        // The array index (ZYX) of a world point (XYZ).
        std::array<double, 3> index(const std::array<double, 3>& world) const;
    };

    // Where each volume (by id) lies in the world: world points to its working
    // level-0 voxels. A volume without an entry lies at the identity. Levels
    // handed out afterwards carry the new placements.
    void setWorldPlacements(std::map<std::string, vcr::catalog::Affine> placements);

    // gpuCacheBytes > 0 samples on the GPU, keeping up to that many bytes resident in
    // one device cache that every level of every volume shares, as the memory cache
    // (builds with CUDA, when a device is present).
    explicit OpenedVolumes(std::size_t gpuCacheBytes = 0);

    // Working level `level` of `volume` (physical level level + baseScaleLevel()),
    // opened on first use. Map world points to the level's indices with
    // Level::grid or Level::index. Thread-safe.
    Level level(const Volume& volume, int level);

    // What a volume's pyramid holds, from its metadata alone. Working levels: index
    // level + baseScaleLevel() of the physical pyramid; finer physical levels are not
    // listed. Read once per volume. Thread-safe; throws when the metadata cannot be read.
    struct Pyramid {
        std::vector<int> levels;  // the present working levels, ascending
        std::string dtype;        // NumPy typestr: |u1, <u2, <f4, ...

        int count() const { return levels.empty() ? 0 : levels.back() + 1; }
        bool has(int level) const { return std::binary_search(levels.begin(), levels.end(), level); }
    };
    const Pyramid& pyramid(const Volume& volume);

    struct CacheStats {
        std::size_t bytes = 0, capacity = 0;
    };
    // The decoded bytes the process memory cache holds, and its limit.
    CacheStats cacheStats() const { return {cache_->nbytes(), cache_->max_bytes()}; }
    struct TransferStats {
        std::uint64_t chunks = 0, bytes = 0;
        std::uint64_t offlineMisses = 0;  // chunks offline reads lacked (remote_offline "fill")
    };
    TransferStats transferStats();

    // With remote_offline "fill": per opened physical level, the chunk-grid indices that
    // no cache held (read as fill). Levels without misses are left out.
    struct OfflineMisses {
        std::string location;
        int level = 0;  // physical pyramid level
        std::vector<std::vector<std::int64_t>> chunks;
    };
    std::vector<OfflineMisses> offlineMisses();

    // Which data stream each project volume belongs to (by Volume::id()); a
    // volume not listed is raw. A level is opened with its stream's activity
    // meter, so a volume whose stream changes is opened anew on its next use
    // while current holders keep their arrays. Published from the GUI thread
    // whenever the project's volumes, their tags or its datasets change; read
    // under this object's own lock, so workers never touch project state.
    void setVolumeStreams(std::shared_ptr<const vc3d::VolumeStreams> streams);

private:
    std::shared_ptr<vcr::zarr::OpenedArray> open(const Volume& volume, int physical);

    std::mutex mutex_;
    std::shared_ptr<vcr::MemoryCache> cache_;  // the process memory cache
    std::size_t gpuCacheBytes_ = 0;
    std::shared_ptr<vcr::reader_cuda::Pool> gpuPool_;  // before readers_: they release into it
    std::shared_ptr<const vc3d::VolumeStreams> streams_;
    struct LevelKey {
        std::string location;
        int level = 0;  // physical pyramid level
        vc3d::DataStream stream = vc3d::DataStream::Raw;
        auto operator<=>(const LevelKey&) const = default;
    };
    std::map<LevelKey, std::shared_ptr<vcr::zarr::OpenedArray>> levels_;
    std::map<std::pair<const vcr::Array*, std::optional<std::int64_t>>, std::shared_ptr<vcr::reader_cuda::Reader>> readers_;
    std::map<std::string, vcr::catalog::Affine> placements_;  // by volume id
    std::map<std::pair<std::string, int>, Pyramid> pyramids_;  // (location, working base): levels are renumbered from the base
};
