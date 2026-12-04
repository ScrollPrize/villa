#include "OpenedVolumes.hpp"

#include "vc/core/types/Volume.hpp"
#include "vc/core/util/CudaSampling.hpp"
#include "vc/core/util/Logging.hpp"

#include <vc_reader/array.hpp>
#include <vc_reader/cuda_available.hpp>

OpenedVolumes::OpenedVolumes(std::size_t gpuCacheBytes)
    : cache_(vc::VolumeCaches::process()->memory())
    , gpuCacheBytes_(vcr::cuda::available() ? gpuCacheBytes : 0)
{
    if (gpuCacheBytes && !gpuCacheBytes_)
        Logger()->warn("GPU viewer sampling is on, but there is no CUDA device: sampling on the CPU");
    gpuPool_ = vc::cuda::makePool(gpuCacheBytes_);
}

OpenedVolumes::TransferStats OpenedVolumes::transferStats()
{
    std::lock_guard lock(mutex_);
    TransferStats result;
    for (const auto& [key, level] : levels_) {
        if (!level) continue;
        const auto& stats = level->array->stats();
        result.chunks += stats.remote_fetches.load();
        result.bytes += stats.remote_bytes.load();
        result.offlineMisses += stats.offline_misses.load();
    }
    return result;
}

std::vector<OpenedVolumes::OfflineMisses> OpenedVolumes::offlineMisses()
{
    std::lock_guard lock(mutex_);
    std::vector<OfflineMisses> result;
    for (const auto& [key, level] : levels_) {
        if (!level) continue;
        auto chunks = level->array->offline_misses();
        if (chunks.empty()) continue;
        // One record per physical level: arrays of one level that differ only
        // by stream each recorded their own misses.
        const auto same = std::find_if(result.begin(), result.end(), [&](const OfflineMisses& r) {
            return r.location == key.location && r.level == key.level;
        });
        if (same == result.end()) {
            result.push_back({key.location, key.level, std::move(chunks)});
            continue;
        }
        same->chunks.insert(same->chunks.end(), chunks.begin(), chunks.end());
        std::sort(same->chunks.begin(), same->chunks.end());
        same->chunks.erase(std::unique(same->chunks.begin(), same->chunks.end()), same->chunks.end());
    }
    return result;
}

void OpenedVolumes::setVolumeStreams(std::shared_ptr<const vc3d::VolumeStreams> streams)
{
    std::lock_guard lock(mutex_);
    streams_ = std::move(streams);
}

std::shared_ptr<vcr::zarr::OpenedArray> OpenedVolumes::open(const Volume& volume, int physical)
{
    vc3d::DataStream stream = vc3d::DataStream::Raw;
    if (streams_) {
        if (const auto found = streams_->find(volume.id()); found != streams_->end())
            stream = found->second;
    }
    auto& opened = levels_[{volume.sourceLocation(), physical, stream}];
    if (!opened) {
        auto options = volume.sourceOpenOptions();
        options.activity = vc3d::dataActivity().meter(stream);
        opened = std::make_shared<vcr::zarr::OpenedArray>(
            vcr::zarr::openPyramidLevel(volume.sourceLocation(), physical, options));
    }
    return opened;
}

OpenedVolumes::Level OpenedVolumes::level(const Volume& volume, int level)
{
    std::lock_guard lock(mutex_);
    const int base = volume.baseScaleLevel();
    auto opened = open(volume, base + level);
    const auto channel = opened->meta.shape.size() == 4
        ? std::optional<std::int64_t>(volume.channel().value_or(0)) : std::nullopt;
    std::shared_ptr<vcr::reader_cuda::Reader> reader;
    if (gpuCacheBytes_ && opened->meta.dtype == "|u1" &&
        (opened->meta.shape.size() == 3 || opened->meta.shape.size() == 4)) {
        auto& shared = readers_[{opened->array.get(), channel}];
        if (!shared)
            shared = vc::cuda::makeReader(*opened->array, opened->meta.type, gpuPool_, channel);
        reader = shared;
    }
    // Level zero is a coordinate frame, not necessarily a stored array: compact
    // predictions often start at /2. A nonzero working base is a retained level.
    const auto working = base == 0 ? vcr::zarr::LevelPlacement{} : open(volume, base)->placement;
    const auto placed = placements_.find(volume.id());
    return {opened, working, placed == placements_.end() ? vcr::catalog::Affine{} : placed->second,
            std::move(reader), channel};
}

void OpenedVolumes::setWorldPlacements(std::map<std::string, vcr::catalog::Affine> placements)
{
    std::lock_guard lock(mutex_);
    placements_ = std::move(placements);
}

vcr::grid::Level OpenedVolumes::Level::grid(vcr::reader_cuda::Reader* reader) const
{
    // index (ZYX) = scale * working (ZYX) + offset, with working = fromWorld * world (XYZ).
    const auto map = array->placement.indexMapFrom(working);
    std::array<double, 12> worldToIndex;
    for (int axis = 0; axis < 3; ++axis) {
        for (int column = 0; column < 4; ++column)
            worldToIndex[std::size_t(4 * axis + column)] = map.scale[std::size_t(axis)] * fromWorld(2 - axis, column);
        worldToIndex[std::size_t(4 * axis + 3)] += map.offset[std::size_t(axis)];
    }
    auto level = vcr::grid::levelFromMap(*array->array, array->meta.type, worldToIndex);
    level.cuda = reader;
    level.channel = channel;
    return level;
}

std::array<double, 3> OpenedVolumes::Level::index(const std::array<double, 3>& world) const
{
    const auto voxel = fromWorld.apply(world);
    std::array<double, 3> out;
    for (int axis = 0; axis < 3; ++axis)
        out[std::size_t(axis)] = array->placement.fromLevel0(axis, working.toLevel0(axis, voxel[std::size_t(2 - axis)]));
    return out;
}

const OpenedVolumes::Pyramid& OpenedVolumes::pyramid(const Volume& volume)
{
    std::lock_guard lock(mutex_);
    // Two working bases of one source describe different working pyramids, so the
    // description is kept per base; the opened physical arrays are shared regardless.
    const std::pair<std::string, int> key{volume.sourceLocation(), volume.baseScaleLevel()};
    if (const auto found = pyramids_.find(key); found != pyramids_.end())
        return found->second;
    Pyramid result;
    for (const auto& level : vcr::zarr::pyramidLevels(key.first, volume.uncachedSourceOpenOptions())) {
        if (level.level >= key.second)
            result.levels.push_back(level.level - key.second);
        result.dtype = level.meta.dtype;
    }
    return pyramids_.emplace(key, std::move(result)).first->second;
}
