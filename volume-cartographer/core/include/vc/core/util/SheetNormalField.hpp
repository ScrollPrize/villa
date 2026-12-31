#pragma once

#include <opencv2/core.hpp>

#include <array>
#include <atomic>
#include <cstddef>
#include <map>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>

namespace vcr { class Array; }
namespace vcr::sheet_normal { struct CpuPatch; }

// CT sheet normals at world points, from the anisotropic structure tensor in
// vc_reader (sheet_normals, recipe ct-anisotropic-1-24-4-grid3-r48-v4).
// Legacy queries are rounded to a 3-voxel lattice and cached. Substep and
// streamline queries evaluate at their actual position. Thread-safe.
//
// A patch's filtered gradients at each of its 33^3 sites depend only on the
// 13^3 voxels around that site of the global 3-voxel lattice, so neighbouring
// patches share almost all of them. The field filters cubic blocks of
// kGradientBlockSites^3 lattice sites once, caches them (bounded, least recently
// used), and assembles each patch from the blocks it covers. Concurrent
// requests for one uncached block read and filter it once. Every gradient, the
// patch magnitude floor, and so every normal, are bit-identical to filtering
// each patch's 109^3 voxel cube on its own (vcr::sheet_normal::CpuWorkspace).
class SheetNormalField
{
public:
    // Lattice sites per axis of one cached gradient block.
    static constexpr int kGradientBlockSites = 16;

    struct Options {
        // Filtered gradient blocks, excluding container/allocation overhead.
        std::size_t blockCacheBytes = 384ULL * 1024 * 1024;
        // Assembled patches kept for continuous queries.
        std::size_t patchCacheBytes = 128ULL * 1024 * 1024;
    };

    // `volume`: the uint8 CT array whose indices (x, y, z) are the world coordinates.
    explicit SheetNormalField(std::shared_ptr<vcr::Array> volume);
    SheetNormalField(std::shared_ptr<vcr::Array> volume, Options options);
    ~SheetNormalField();

    // Unit normal (unsigned) at the lattice point nearest `world`, or nothing
    // where the tensor is flat or ambiguous or the volume has no support.
    // continuous=true evaluates tensor weights at the exact world point,
    // without rounding the query; filtered patches are cached, not normals. The patch and gradient
    // sampling lattice stay fixed within each 3-voxel cache cell.
    std::optional<cv::Vec3f> normalAt(const cv::Vec3f& world, bool continuous = false);

    // Underlying 3D uint8 volume used for normal estimation (shared with FoldBridge walks).
    [[nodiscard]] std::shared_ptr<vcr::Array> volume() const noexcept { return _volume; }

    struct CacheStats {
        std::size_t blockReads = 0;     // volume reads (one per filtered block)
        std::size_t cachedBlocks = 0;
        std::size_t cachedBlockBytes = 0;
        std::size_t cachedPatches = 0;
    };
    [[nodiscard]] CacheStats cacheStats() const;

private:
    struct GradientBlocks;
    std::shared_ptr<const vcr::sheet_normal::CpuPatch> preparePatch(const std::array<int, 3>& lattice);

    std::shared_ptr<vcr::Array> _volume;
    mutable std::mutex _mutex;
    std::map<std::array<int, 3>, std::optional<cv::Vec3f>> _cache;
    // Options::patchCacheBytes of assembled patch data, excluding container/allocation overhead.
    // Queries hold shared references, so evicted patches still in use may
    // temporarily exceed that budget without invalidating worker evaluations.
    std::map<std::array<int, 3>, std::shared_ptr<const vcr::sheet_normal::CpuPatch>> _patchCache;
    std::deque<std::array<int, 3>> _patchOrder;
    std::size_t _patchCacheCapacity = 0;
    std::unique_ptr<GradientBlocks> _blocks;
};
