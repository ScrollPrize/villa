#include "vc/core/util/SheetNormalField.hpp"

#include <vc_reader/array.hpp>
#include <vc_reader/native/lru.hpp>
#include <vc_reader/native/single_flight.hpp>

// Header-only CPU implementation shared with vc_reader's Python sheet_normals.
#include <vc_reader/native/sheet_normal/normal.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
namespace sn = vcr::sheet_normal;

constexpr int kSites = sn::sites;      // 33 lattice sites per patch axis
constexpr int kHalfSites = kSites / 2; // patch sites run from lattice/3 - 16 to + 16
// CpuPatch owns six gradient arrays, each with `count` floats.
constexpr std::size_t kPatchBytes = sizeof(sn::CpuPatch) + 6ULL * sn::count * sizeof(float);

// A cubic block of B^3 sites of the global 3-voxel lattice. Site (gx, gy, gz)
// filters the 13^3 voxels starting at (3gx - 6, 3gy - 6, 3gz - 6), exactly as
// patch site (xx, yy, zz) of the patch at lattice point 3l does with
// g = l - 16 + xx: the patch cube starts at 3l - 54 = 3(l - 16) - 6.
constexpr int B = SheetNormalField::kGradientBlockSites;
constexpr int kBlockSites = B * B * B;
constexpr int W = 3 * (B - 1) + 13; // input voxels per block axis
static_assert(B >= 1);
constexpr std::size_t kBlockBytes = 7ULL * kBlockSites * sizeof(float);

struct GradientBlock {
    // Six gradient channels, then the magnitude of channels 3..5, each ZYX with x fastest.
    std::unique_ptr<float[]> data = std::make_unique_for_overwrite<float[]>(7ULL * kBlockSites);
    const float* channel(int c) const { return data.get() + std::size_t(c) * kBlockSites; }
};
using BlockPtr = std::shared_ptr<const GradientBlock>;

constexpr int floorDiv(int a, int b) { return a / b - ((a % b != 0) && ((a < 0) != (b < 0))); }

// Filters one block with the passes and per-element summation order of
// CpuWorkspace::prepare(): every gradient is computed from the same voxels by the
// same sequence of float operations, so it is bit-identical to the patch value.
struct BlockWorkspace {
    sn::Kernels k;
    std::unique_ptr<uint8_t[]> image = std::make_unique_for_overwrite<uint8_t[]>(std::size_t(W) * W * W);
    std::unique_ptr<float[]> z = std::make_unique_for_overwrite<float[]>(4ULL * B * W * W);
    std::unique_ptr<float[]> y = std::make_unique_for_overwrite<float[]>(6ULL * B * B * W);

    void filter(GradientBlock& block)
    {
        const uint8_t* src = image.get();
        float* g = block.data.get();
        constexpr int plane = W * W, chunk = 64;
        constexpr std::size_t zcount = std::size_t(B) * plane, ycount = std::size_t(B) * B * W;
        for (int zz = 0; zz < B; ++zz) for (int i0 = 0; i0 < plane; i0 += chunk) {
            const int n = std::min(chunk, plane - i0);
            float acc[4][chunk]{};
            float scaled[chunk];
            for (int j = 0; j < 13; ++j) {
                const uint8_t* row = src + (3 * zz + j) * plane + i0;
                for (int i = 0; i < n; ++i) scaled[i] = float(row[i]) * (1.f / 255.f);
                for (int c = 0; c < 4; ++c) {
                    const float w = k.taps[c][j];
                    if (w == 0.f) continue;
                    for (int i = 0; i < n; ++i) acc[c][i] += w * scaled[i];
                }
            }
            for (int c = 0; c < 4; ++c) std::copy_n(acc[c], n, z.get() + c * zcount + zz * plane + i0);
        }
        for (int c = 0; c < 6; ++c) for (int zz = 0; zz < B; ++zz) for (int yy = 0; yy < B; ++yy) {
            const int scale = c / 3, axis = c % 3, zc = 2 * scale + (axis == 2), yc = 2 * scale + (axis == 1);
            float* dst = y.get() + c * ycount + (zz * B + yy) * W;
            std::fill_n(dst, W, 0.f);
            for (int j = 0; j < 13; ++j) {
                const float w = k.taps[yc][j];
                if (w == 0.f) continue;
                const float* row = z.get() + zc * zcount + (zz * W + 3 * yy + j) * W;
                for (int xx = 0; xx < W; ++xx) dst[xx] += w * row[xx];
            }
        }
        for (int c = 0; c < 6; ++c) for (int i = 0; i < kBlockSites; ++i) {
            const int xc = 2 * (c / 3) + (c % 3 == 0), x = i % B, row = i / B;
            float value = 0;
            for (int j = 0; j < 13; ++j) value += k.taps[xc][j] * y[c * ycount + row * W + 3 * x + j];
            g[c * kBlockSites + i] = value;
        }
        for (int i = 0; i < kBlockSites; ++i)
            g[6 * kBlockSites + i] = sn::magnitude(g[3 * kBlockSites + i], g[4 * kBlockSites + i], g[5 * kBlockSites + i]);
    }
};

using BlockKey = std::array<int, 3>; // XYZ block index

std::string keyString(const BlockKey& key)
{
    return std::to_string(key[0]) + ',' + std::to_string(key[1]) + ',' + std::to_string(key[2]);
}

} // namespace

// Bounded LRU of filtered blocks plus one producer per uncached block.
struct SheetNormalField::GradientBlocks {
    explicit GradientBlocks(std::size_t bytes) : lru(bytes) {}
    mutable std::mutex mutex;
    vcr::Lru<BlockPtr> lru; // keyed by keyString
    vcr::SingleFlight<BlockPtr> flights;
    std::atomic<std::size_t> reads{0};

    BlockPtr cached(const std::string& key)
    {
        std::lock_guard lock(mutex);
        const BlockPtr* found = lru.get(key);
        return found ? *found : nullptr;
    }

    // The block at `key`, read and filtered by exactly one of the threads asking
    // for it while it is uncached. The others wait for that thread's result,
    // including its exception (vcr::SingleFlight removes the in-flight entry and
    // wakes them on success, failure or abandonment).
    BlockPtr get(vcr::Array& volume, const BlockKey& key)
    {
        const std::string name = keyString(key);
        if (auto block = cached(name)) return block;
        auto claim = flights.acquire(name);
        return claim.resolve([&]() -> BlockPtr {
            // A producer that finished after the lookup above stored its block
            // before releasing the key, so it is found here and not read again.
            if (auto block = cached(name)) return block;
            thread_local BlockWorkspace workspace;
            const vcr::Index start{3 * (B * key[2]) - 6, 3 * (B * key[1]) - 6, 3 * (B * key[0]) - 6};
            ++reads;
            volume.read_many({start}, {{W, W, W}}, {workspace.image.get()});
            auto block = std::make_shared<GradientBlock>();
            workspace.filter(*block);
            BlockPtr result = std::move(block);
            std::lock_guard lock(mutex);
            lru.put(name, result, kBlockBytes);
            return result;
        });
    }
};

SheetNormalField::SheetNormalField(std::shared_ptr<vcr::Array> volume)
    : SheetNormalField(std::move(volume), Options{})
{
}

SheetNormalField::SheetNormalField(std::shared_ptr<vcr::Array> volume, Options options)
    : _volume(std::move(volume)),
      _patchCacheCapacity(options.patchCacheBytes / kPatchBytes),
      _blocks(std::make_unique<GradientBlocks>(options.blockCacheBytes))
{
    if (_volume && (_volume->ndim() != 3 || _volume->itemsize() != 1))
        throw std::invalid_argument("sheet normals read a three-dimensional uint8 volume");
}

SheetNormalField::~SheetNormalField() = default;

SheetNormalField::CacheStats SheetNormalField::cacheStats() const
{
    CacheStats stats;
    stats.blockReads = _blocks->reads.load();
    {
        std::lock_guard lock(_blocks->mutex);
        stats.cachedBlocks = _blocks->lru.size();
        stats.cachedBlockBytes = _blocks->lru.bytes();
    }
    std::lock_guard lock(_mutex);
    stats.cachedPatches = _patchCache.size();
    return stats;
}

std::shared_ptr<const vcr::sheet_normal::CpuPatch> SheetNormalField::preparePatch(const std::array<int, 3>& lattice)
{
    std::array<int, 3> first{}, firstBlock{}, blocks{};
    for (int axis = 0; axis < 3; ++axis) {
        first[axis] = lattice[axis] / 3 - kHalfSites;
        firstBlock[axis] = floorDiv(first[axis], B);
        blocks[axis] = floorDiv(first[axis] + kSites - 1, B) - firstBlock[axis] + 1;
    }
    constexpr int kMaxBlocks = (kSites + 2 * B - 2) / B; // per axis
    std::array<BlockPtr, kMaxBlocks * kMaxBlocks * kMaxBlocks> covering;
    auto patch = std::make_shared<sn::CpuPatch>();
    try {
        for (int bz = 0; bz < blocks[2]; ++bz) for (int by = 0; by < blocks[1]; ++by) for (int bx = 0; bx < blocks[0]; ++bx)
            covering[(bz * kMaxBlocks + by) * kMaxBlocks + bx] =
                _blocks->get(*_volume, {firstBlock[0] + bx, firstBlock[1] + by, firstBlock[2] + bz});
    } catch (const vcr::CacheMiss&) {
        // A block can require uncached chunks outside the requested patch.
        constexpr int width = sn::width, half = width / 2;
        const vcr::Index start{lattice[2] - half, lattice[1] - half, lattice[0] - half};
        auto image = std::make_unique_for_overwrite<uint8_t[]>(width * width * width);
        _volume->read_many({start}, {{width, width, width}}, {image.get()});
        sn::CpuWorkspace{}.prepare(image.get(), *patch);
        return patch;
    }

    thread_local std::vector<float> mags(sn::count);
    float* gradients = patch->gradients.get();
    for (int zz = 0; zz < kSites; ++zz) {
        const int gz = first[2] + zz, bz = floorDiv(gz, B), sz = gz - bz * B;
        for (int yy = 0; yy < kSites; ++yy) {
            const int gy = first[1] + yy, by = floorDiv(gy, B), sy = gy - by * B;
            const int row = (zz * kSites + yy) * kSites;
            for (int xx = 0; xx < kSites;) {
                const int gx = first[0] + xx, bx = floorDiv(gx, B), sx = gx - bx * B;
                const int n = std::min(B - sx, kSites - xx);
                const GradientBlock& block = *covering[((bz - firstBlock[2]) * kMaxBlocks + by - firstBlock[1]) *
                                                           kMaxBlocks + bx - firstBlock[0]];
                const int offset = (sz * B + sy) * B + sx;
                for (int c = 0; c < 6; ++c)
                    std::memcpy(gradients + c * sn::count + row + xx, block.channel(c) + offset, n * sizeof(float));
                std::memcpy(mags.data() + row + xx, block.channel(6) + offset, n * sizeof(float));
                xx += n;
            }
        }
    }
    std::nth_element(mags.begin(), mags.begin() + sn::count / 2, mags.end());
    patch->floor = std::max(mags[sn::count / 2], 1e-8f);
    return patch;
}

std::optional<cv::Vec3f> SheetNormalField::normalAt(const cv::Vec3f& world, bool continuous)
{
    if (!_volume || !std::isfinite(world[0]) || !std::isfinite(world[1]) || !std::isfinite(world[2])) {
        return std::nullopt;
    }
    const std::array<int, 3> lattice{static_cast<int>(std::lround(world[0] / 3.0f)) * 3,
                                     static_cast<int>(std::lround(world[1] / 3.0f)) * 3,
                                     static_cast<int>(std::lround(world[2] / 3.0f)) * 3};
    if (!continuous) {
        std::lock_guard<std::mutex> lock(_mutex);
        if (auto it = _cache.find(lattice); it != _cache.end()) {
            return it->second;
        }
    }

    std::shared_ptr<const vcr::sheet_normal::CpuPatch> patch;
    if (continuous) {
        std::lock_guard lock(_mutex);
        if (auto it = _patchCache.find(lattice); it != _patchCache.end()) {
            patch = it->second;
        }
    }
    std::optional<cv::Vec3f> result;
    if (!patch) {
        patch = preparePatch(lattice);
        if (continuous && _patchCacheCapacity > 0) {
            std::lock_guard lock(_mutex);
            // Two workers may prepare the same patch concurrently. Keep
            // only one copy in the bounded cache; their values are identical.
            if (_patchCache.emplace(lattice, patch).second) {
                _patchOrder.push_back(lattice);
                if (_patchOrder.size() > _patchCacheCapacity) {
                    _patchCache.erase(_patchOrder.front());
                    _patchOrder.pop_front();
                }
            }
        }
    }
    if (patch) {
        // Patch voxel 54 is estimator coordinate 48 (gradient grid starts at 6).
        const float center[4] = {
            48.0f + (continuous ? world[0] - lattice[0] : 0.0f),
            48.0f + (continuous ? world[1] - lattice[1] : 0.0f),
            48.0f + (continuous ? world[2] - lattice[2] : 0.0f), 1.0f};
        float out[4] = {};
        patch->evaluate(center, out);
        if (out[3] > 0.0f) result = cv::Vec3f(out[0], out[1], out[2]);
    }

    if (!continuous) {
        std::lock_guard<std::mutex> lock(_mutex);
        _cache[lattice] = result;
    }
    return result;
}
