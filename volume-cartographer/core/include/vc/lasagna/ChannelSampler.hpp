#pragma once

#include "vc/lasagna/Dataset.hpp"
#include "vc/lasagna/LineModel.hpp"

#include <vc_reader/array.hpp>
#include <vc_reader/zarr_array_meta.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <stdexcept>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <opencv2/core/types.hpp>

namespace vcr { class Array; }

namespace vc::lasagna { class LasagnaChunkInventory; }

namespace vcr::reader_cuda { class Reader; }

namespace vc::lasagna {

// Encoded byte channels may also be stored as float32 integer values.
inline uint8_t encodedLasagnaByteValue(double value)
{
    if(!std::isfinite(value)||value<0||value>255)
        throw std::runtime_error("invalid packed encoded byte value");
    return static_cast<uint8_t>(std::lround(value));
}

// The channel-group arrays of one dataset, each opened once through vc_reader
// (openLasagnaGroupArray) with the dataset's caches: their decoded chunks are
// held in the memory cache every reader of the dataset shares. There is no
// other cache to give it. Channels of one packed group share its array.
// Bindings name groups of the dataset's manifest, so the dataset outlives the
// bindings made here.
struct LasagnaGroupArrays {
    explicit LasagnaGroupArrays(const LasagnaDataset& dataset, bool channelCache = false)
        : dataset(&dataset), caches(dataset.caches()), channelCache(channelCache) {}
    // Arrays opened without a memory cache (openLasagnaGroupArrayUncached),
    // for bindings that are only inspected (shape, chunks, spacing, dtype) or
    // read once in one pass: checking a dataset creates no cache, and a
    // one-off region read does not displace what samplers hold. Reads through
    // such bindings keep nothing in memory; samplers never use this.
    [[nodiscard]] static LasagnaGroupArrays uncached(const LasagnaDataset& dataset)
    {
        LasagnaGroupArrays arrays(dataset);
        arrays.memoryCached = false;
        return arrays;
    }
    const LasagnaDataset* dataset;                 // read when a channel is bound
    std::shared_ptr<vc::VolumeCaches> caches;      // the dataset's
    bool memoryCached = true;
    bool channelCache = false;
    std::size_t readerThreads=0;
    // The opened level of each group, whole: its cache layers (and a VC3D layer's lease)
    // live as long as any binding shares its array.
    std::map<const LasagnaChannelGroup*, std::shared_ptr<vcr::zarr::OpenedArray>> arrays;
};

// One channel of a dataset in working coordinates: working point p (xyz) lies
// at channel voxel p / spacing.
struct LasagnaChannelBinding {
    const LasagnaChannelGroup* group = nullptr;  // in the manifest it was bound from
    size_t channelIndex = 0;
    // The group array: (Z,Y,X), or (C,Z,Y,X) holding every channel of the group.
    std::shared_ptr<vcr::Array> array;
    // With a tool's --cuda: the 3-D uint8 group's GPU reader, kept for the process.
    vcr::reader_cuda::Reader* cuda = nullptr;
    bool packed = false;
    bool float32 = false;  // stored as float32; otherwise uint8
    // A validity binding of a dataset whose validity_channel is "chunks": it reads
    // 255 at every voxel whose chunk (of `array`, the channel chunk holding
    // channelIndex) is stored and 0 elsewhere, through `inventory`. It shares the
    // grid of the binding it was derived from and never has a GPU reader.
    bool chunkValidity = false;
    std::shared_ptr<LasagnaChunkInventory> inventory;
    std::array<size_t, 3> shapeZYX{0, 0, 0};
    std::array<size_t, 3> chunksZYX{0, 0, 0};
    double spacing = 1.0;
};

// Which chunks of an array are stored, asked once per chunk and remembered;
// thread-safe. Packed arrays are addressed by their channel chunk and spatial
// chunk; a chunk the array's caches and source do not hold is not stored.
class LasagnaChunkInventory {
public:
    LasagnaChunkInventory(std::shared_ptr<vcr::Array> array, size_t channelIndex);
    ~LasagnaChunkInventory();
    // Whether the chunk holding voxel (x, y, z) of the spatial grid is stored.
    [[nodiscard]] bool storedAt(int64_t x, int64_t y, int64_t z);
    // Whether spatial chunk (cx, cy, cz) is stored.
    [[nodiscard]] bool storedChunk(int64_t cx, int64_t cy, int64_t cz);
    // Asks for every one of these spatial chunks that is not known yet, all
    // at once on the array's own readers. Asking is what fetches a remote
    // chunk, so a batch that would otherwise pull its chunks in one after
    // another - each a round trip to the source - pulls them in together.
    // Chunks outside the grid and repeated ones are fine; afterwards
    // storedChunk() and storedAt() answer from memory.
    void resolveChunks(std::vector<std::array<int64_t, 3>> chunksXYZ);
    [[nodiscard]] const std::array<int64_t, 3>& chunkShapeXYZ() const noexcept { return chunkXYZ_; }
private:
    struct State;
    std::unique_ptr<State> state_;
    std::array<int64_t, 3> chunkXYZ_{1, 1, 1};
};

// A channel of the arrays' dataset.
[[nodiscard]] LasagnaChannelBinding bindLasagnaChannel(
    LasagnaGroupArrays& arrays,
    std::string_view channel,
    bool allowFloat32 = false);

// The dataset's validity: its validity channel (on its own grid), or, with
// validity_channel "chunks", a chunk-validity binding over `lattice`'s array and
// grid. Throws when the manifest declares no validity.
[[nodiscard]] LasagnaChannelBinding bindLasagnaValidity(
    LasagnaGroupArrays& arrays,
    const LasagnaChannelBinding& lattice);

// The validity bytes (255 stored, 0 not stored or outside the grid) of every voxel
// of the box [originXYZ, originXYZ + shapeXYZ), [z][y][x], for a chunk-validity binding.
void readLasagnaChunkValidityBox(
    const LasagnaChannelBinding& binding,
    const std::array<int64_t, 3>& originXYZ,
    const std::array<int64_t, 3>& shapeXYZ,
    std::vector<uint8_t>& out);

[[nodiscard]] std::vector<LasagnaChannelBinding> bindLasagnaEmbeddingChannels(
    LasagnaGroupArrays& arrays, const LasagnaChannelBinding& lattice);

[[nodiscard]] bool sameLasagnaSamplingGrid(
    const LasagnaChannelBinding& a,
    const LasagnaChannelBinding& b);

// Trilinear cubes. A point's cube is the voxel below it (floor of p / spacing)
// and the seven above; corner k adds (k & 1, k >> 1 & 1, k >> 2) to (x, y, z),
// clamped to the last voxel. Points that are not finite or lie outside
// [0, n - 1] on an axis have none. CPU bindings sharing a packed array are read
// together; chunks that are not stored read as the fill value. A chunk-validity
// binding reads 255/0 corners from chunk existence.

// Byte channels (uint8, or float32 holding integers in [0, 255]) in float
// geometry (p / float(spacing)), for the tracer's hot paths. All bindings must
// share one sampling grid.
struct LasagnaCornerBatch {
    std::vector<std::vector<std::array<uint8_t, 8>>> values;  // [binding][point]
    std::vector<cv::Vec3f> fractionsXYZ;
    std::vector<uint8_t> valid;
};

// The values of `bindings` (which share one sampling grid) at every voxel of the box
// [originXYZ, originXYZ + shapeXYZ) of that grid, interleaved as [z][y][x][binding]
// bytes (a float32 channel as its byte values): one region read per binding. Throws when
// the box leaves the grid.
void readLasagnaChannelBox(
    const std::vector<const LasagnaChannelBinding*>& bindings,
    const std::array<int64_t, 3>& originXYZ,
    const std::array<int64_t, 3>& shapeXYZ,
    std::vector<uint8_t>& interleaved);

using LasagnaCornerPointVisitor = void (*)(
    void* context,
    size_t pointIndex,
    const cv::Vec3f& fractionXYZ,
    bool valid,
    std::span<const std::array<uint8_t, 8>> volumeCorners);

void sampleLasagnaChannelCornerBatch(
    const std::vector<const LasagnaChannelBinding*>& bindings,
    const std::vector<cv::Vec3f>& volumePoints,
    LasagnaCornerBatch& samples);

// Calls `visitor` for every point (concurrently on up to parallelThreads threads).
void visitLasagnaChannelCorners(
    const std::vector<const LasagnaChannelBinding*>& bindings,
    const std::vector<cv::Vec3f>& volumePoints,
    void* visitorContext,
    LasagnaCornerPointVisitor visitor,
    int parallelThreads,
    LasagnaCornerBatch& scratch);

// Any channel in double geometry (p / spacing).
struct LasagnaCubes {
    std::vector<std::array<double, 8>> values;
    std::vector<cv::Vec3d> fractionsXYZ;
    std::vector<uint8_t> valid;
};

void readLasagnaCubes(
    const LasagnaChannelBinding& binding,
    std::span<const cv::Vec3d> volumePoints,
    LasagnaCubes& cubes);


// Compact-normal (nx, ny byte) cubes to their weighted principal axis; corners
// whose `validity` value is zero are left out. nullopt when no corner counts.
[[nodiscard]] std::optional<cv::Vec3d> lasagnaCompactAxisCube(
    const std::array<double, 8>& nx,
    const std::array<double, 8>& ny,
    const cv::Vec3d& fractionXYZ,
    const std::array<double, 8>* validity = nullptr);

[[nodiscard]] std::optional<double> sampleLasagnaChannel(
    const LasagnaChannelBinding& binding,
    const cv::Vec3d& volumePoint);

[[nodiscard]] std::optional<cv::Vec3d> sampleLasagnaCompactAxisTensor(
    const LasagnaChannelBinding& nxBinding,
    const LasagnaChannelBinding& nyBinding,
    const cv::Vec3d& volumePoint, const LasagnaChannelBinding* validity = nullptr);

// Interpolate each component before optional L2 normalization; empty denotes
// invalid (or normalized zero). With normalize=false retain physical
// scalar/vector units, including valid zero. With `validity`, corners whose
// validity value is zero are left out of each component's interpolation.
void sampleLasagnaVectorBatch(const std::vector<LasagnaChannelBinding>& channels,
    const std::vector<cv::Vec3f>& points, std::vector<std::vector<float>>& vectors,
    bool normalize = true, const LasagnaChannelBinding* validity = nullptr);

[[nodiscard]] double decodeCompactNormalComponent(double raw);
// Storage-independent interpolation, also used by owned dense ROIs.
[[nodiscard]] std::optional<cv::Vec3d> interpolateLasagnaCompactTensorCorners(
    const std::array<uint8_t,8>& nx, const std::array<uint8_t,8>& ny,
    const cv::Vec3d& fraction, const std::array<uint8_t,8>& mask);
// Shared scalar stages; separate entrypoints also allow profiling actual tensor
// accumulation versus principal-axis solving, without timers in the hot loop.
struct LasagnaCompactTensor {
    double t00=0,t01=0,t02=0,t11=0,t12=0,t22=0;
    cv::Vec3d hint{0,0,0};
    double totalWeight=0;
};
[[nodiscard]] LasagnaCompactTensor accumulateLasagnaCompactTensorCorners(
    const std::array<uint8_t,8>& nx,const std::array<uint8_t,8>& ny,
    const cv::Vec3d& fraction,const std::array<uint8_t,8>& mask);
[[nodiscard]] std::optional<cv::Vec3d> finalizeLasagnaCompactTensor(const LasagnaCompactTensor&);
[[nodiscard]] cv::Vec3d decodeCompactNormalFromRaw(double rawNx, double rawNy);
[[nodiscard]] std::optional<std::array<uint8_t, 2>>
encodeCompactNormalToRaw(const cv::Vec3d& normal);
[[nodiscard]] cv::Vec3d principalCompactTensorAxis(
    const cv::Matx33d& tensor,
    const cv::Vec3d& hint);

[[nodiscard]] std::array<float, 8> validLasagnaCornerWeights(
    const std::array<float, 8>& weights, const std::array<uint8_t, 8>& validity);

[[nodiscard]] cv::Vec3f interpolateLasagnaCompactAxisCorners(
    const std::array<uint8_t, 8>& nx,
    const std::array<uint8_t, 8>& ny,
    const std::array<float, 8>& weights,
    const cv::Vec3f& hint = {0.0f, 0.0f, 0.0f}, bool vectorized = false);

} // namespace vc::lasagna
