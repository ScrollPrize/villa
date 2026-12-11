#pragma once
// The fiber cache: the traced fibers with their solved windings, laid out so a
// solve copies them to the GPU in one go and uses them there as they are.
//
// Points are sorted into blocks of kFiberCacheBlockSize^3 voxels (origin at
// voxel 0). A block the winding seam passes through is two entries, one per
// side of the seam; within an entry every point's integer winding is
// unambiguous. Blocks that contain the umbilicus itself are left out.
//
// Per point, H and V fibers in separate arrays (structure of arrays):
//   xyz      3 x uint16  offset from the block origin, kFiberCachePositionScale units per voxel
//   normal   3 x int16   unit vector x 32767, signed inward (the winding rises against it)
//   winding  int16       integer winding of the sheet the point is on
//   lift     int16       V only: distance along the normal to the H layer of its winding,
//                        liftUnit voxels per unit; kFiberCacheNoLift where none was measured
//   fiber    int32       the point's fiber: its index in the build (one per fiber, in every block)
// Points are a fiber's samples nearest every `interval` voxels of arc, centred on
// its middle (a fiber shorter than that keeps its middle sample alone), so each
// stands for about the same arc and none carries a weight; within an entry they
// are in fiber order.
//
// File: a fixed header page (magic, version, counts, array offsets, then the
// key and provenance texts), and from kFiberCachePayloadAlign on the payload:
// the block table and the arrays, each aligned to kFiberCacheArrayAlign. The
// payload is copied to the device as one buffer.
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <numbers>
#include <optional>
#include <string>
#include <vector>

#if defined(__CUDACC__)
#define VC_FIBER_CACHE_HD __host__ __device__
#else
#define VC_FIBER_CACHE_HD
#endif

namespace vc::geometry {

inline constexpr int32_t kFiberCacheBlockSize = 256;
inline constexpr int32_t kFiberCachePositionScale = 256;
inline constexpr int16_t kFiberCacheNoLift = std::numeric_limits<int16_t>::min();
// The seam ray's angle around the umbilicus that cache windings are counted at.
inline constexpr double kFiberCacheSeamAngle = -std::numbers::pi / 2;
inline constexpr uint32_t kFiberCacheVersion = 2;
// The payload's arrays: blocks, hXyz, hNormal, hWinding, vXyz, vNormal, vWinding, vLift, hFiber, vFiber.
inline constexpr std::size_t kFiberCacheArrayCount = 10;
inline constexpr std::size_t kFiberCachePayloadAlign = 4096, kFiberCacheArrayAlign = 256;

// Which part of a block an entry holds: the whole block, or one side of the
// seam: Past (seam phase in [0, 1/2): just past the seam in the atan2
// direction) or Before (phase in [1/2, 1)).
enum class FiberCacheSide : int32_t { Whole = 0, Past = 1, Before = 2 };

struct FiberCacheBlock {
    int32_t ix = 0, iy = 0, iz = 0;
    int32_t side = 0;  // FiberCacheSide
    int64_t hFirst = 0, hCount = 0, vFirst = 0, vCount = 0;
};
static_assert(sizeof(FiberCacheBlock) == 48);

// The arrays of a loaded cache, on the host or on a device (trivially copyable:
// pass it to a kernel by value).
struct FiberCacheView {
    const FiberCacheBlock* blocks = nullptr;
    int64_t blockCount = 0;
    const uint16_t* hXyz = nullptr;
    const int16_t* hNormal = nullptr;
    const int16_t* hWinding = nullptr;
    int64_t hCount = 0;
    const uint16_t* vXyz = nullptr;
    const int16_t* vNormal = nullptr;
    const int16_t* vWinding = nullptr;
    const int16_t* vLift = nullptr;
    int64_t vCount = 0;
    const int32_t* hFiber = nullptr;
    const int32_t* vFiber = nullptr;
    float liftUnit = 0.f;

    // Volume position of point i (xyz of the family's array) of `block`.
    VC_FIBER_CACHE_HD static void position(const FiberCacheBlock& block, const uint16_t* xyz, int64_t i, float out[3])
    {
        constexpr float unit = 1.f / float(kFiberCachePositionScale);
        out[0] = float(block.ix * kFiberCacheBlockSize) + unit * float(xyz[3 * i]);
        out[1] = float(block.iy * kFiberCacheBlockSize) + unit * float(xyz[3 * i + 1]);
        out[2] = float(block.iz * kFiberCacheBlockSize) + unit * float(xyz[3 * i + 2]);
    }
    VC_FIBER_CACHE_HD static void normal(const int16_t* normals, int64_t i, float out[3])
    {
        constexpr float unit = 1.f / 32767.f;
        for (int a = 0; a < 3; ++a) out[a] = unit * float(normals[3 * i + a]);
    }
};

// What a cache file states besides its arrays.
struct FiberCacheInfo {
    double interval = 0.;   // arc between a fiber's points, voxels (the build's spacing)
    double liftUnit = 0.;   // voxels per lift unit
    int64_t blockCount = 0, hCount = 0, vCount = 0;
    // The inputs and parameters the cache was built from, as compared to decide reuse.
    std::string key;
    // What the build found (runs read, handedness, counts, timings): for reports only.
    std::string provenance;
    // Payload layout: byte offsets from the payload start, and its size.
    std::array<uint64_t, kFiberCacheArrayCount + 1> offsets{};  // the arrays' (kFiberCacheArrayCount), then the end
    uint64_t payloadOffset = 0;         // in the file
};

// Owned arrays, as a build produces them.
struct FiberCacheArrays {
    std::vector<FiberCacheBlock> blocks;
    std::vector<uint16_t> hXyz;
    std::vector<int16_t> hNormal, hWinding;
    std::vector<uint16_t> vXyz;
    std::vector<int16_t> vNormal, vWinding, vLift;
    std::vector<int32_t> hFiber, vFiber;
};

// Writes atomically (a temporary file renamed into place).
void writeFiberCache(const std::filesystem::path&, const FiberCacheArrays&, double interval, double liftUnit,
                     const std::string& key, const std::string& provenance);
// The header of a cache file; nullopt when there is none or it is not a cache of this version.
std::optional<FiberCacheInfo> readFiberCacheInfo(const std::filesystem::path&);

// A cache in host memory: the payload as one buffer and a view into it.
struct FiberCacheHost {
    FiberCacheInfo info;
    std::vector<std::byte> payload;
    [[nodiscard]] FiberCacheView view() const;
};
FiberCacheHost readFiberCache(const std::filesystem::path&, std::size_t workers = 8);

// A cache on a CUDA device: the payload as one device buffer and a view into it.
// Loaded through pinned staging buffers, reads overlapping the copies.
class FiberCacheDevice {
public:
    struct Timings { double header = 0., allocate = 0., transfer = 0., total = 0.; };
    FiberCacheDevice(const std::filesystem::path&, int device, std::size_t workers = 8);
    FiberCacheDevice(FiberCacheDevice&&) noexcept;
    FiberCacheDevice& operator=(FiberCacheDevice&&) noexcept;
    FiberCacheDevice(const FiberCacheDevice&) = delete;
    FiberCacheDevice& operator=(const FiberCacheDevice&) = delete;
    ~FiberCacheDevice();
    [[nodiscard]] const FiberCacheInfo& info() const { return info_; }
    [[nodiscard]] const FiberCacheView& view() const { return view_; }  // device pointers
    [[nodiscard]] int device() const { return device_; }
    [[nodiscard]] const Timings& timings() const { return timings_; }

private:
    FiberCacheInfo info_;
    FiberCacheView view_;
    void* memory_ = nullptr;
    int device_ = -1;
    Timings timings_;
};

// Exact integer sums over every point, for checking that two copies of a cache
// agree: per family the absolute position (in position units, block origin
// included), the encoded normal, the winding (and lift) and the point count.
// On the host, or with a kernel on the device a FiberCacheDevice lives on.
struct FiberCacheChecksum {
    std::array<int64_t, 3> hPosition{}, vPosition{}, hNormal{}, vNormal{};
    int64_t hWinding = 0, vWinding = 0, vLift = 0, hPoints = 0, vPoints = 0;
    bool operator==(const FiberCacheChecksum&) const = default;
};
FiberCacheChecksum fiberCacheChecksum(const FiberCacheView& hostView);
FiberCacheChecksum fiberCacheChecksum(const FiberCacheDevice&);

}  // namespace vc::geometry
