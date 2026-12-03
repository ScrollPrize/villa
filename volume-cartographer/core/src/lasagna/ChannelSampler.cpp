#include <vc_reader/sampling.hpp>
#include <vc_reader/compact_normal.hpp>
#include "vc/lasagna/ChannelSampler.hpp"
#include "vc/core/util/CudaSampling.hpp"
#include "vc/core/util/PortableTensor.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>

#include <opencv2/core.hpp>
#include "vc_reader/array.hpp"
#include "vc_reader/zarr.hpp"
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace vc::lasagna {
namespace {

constexpr double kEpsilon = 1.0e-12;
constexpr float kFloatEpsilon = 1.0e-6f;

[[nodiscard]] double length(const cv::Vec3d& v)
{
    return std::sqrt(v.dot(v));
}

[[nodiscard]] cv::Vec3d normalizedOrZero(const cv::Vec3d& v)
{
    const double len = length(v);
    if (!(len > kEpsilon) || !std::isfinite(len)) {
        return {0.0, 0.0, 0.0};
    }
    return v / len;
}

struct DecodedCompactNormal {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    bool valid = false;
};

[[nodiscard]] const std::array<DecodedCompactNormal, 256 * 256>&
decodedCompactNormalTable()
{
    static const auto table = [] {
        std::array<DecodedCompactNormal, 256 * 256> out{};
        for (size_t rawNx = 0; rawNx < 256; ++rawNx) {
            for (size_t rawNy = 0; rawNy < 256; ++rawNy) {
                double nx = decodeCompactNormalComponent(static_cast<double>(rawNx));
                double ny = decodeCompactNormalComponent(static_cast<double>(rawNy));
                const double nzSq = std::max(0.0, 1.0 - nx * nx - ny * ny);
                double nz = std::sqrt(nzSq);
                const double normalLength = std::sqrt(nx * nx + ny * ny + nz * nz);
                auto& entry = out[(rawNx << 8) | rawNy];
                if (!(normalLength > kEpsilon) || !std::isfinite(normalLength)) {
                    continue;
                }
                const double invLength = 1.0 / normalLength;
                entry.x = nx * invLength;
                entry.y = ny * invLength;
                entry.z = nz * invLength;
                entry.valid = true;
            }
        }
        return out;
    }();
    return table;
}

[[nodiscard]] cv::Vec3d fallbackPrincipalAxis(
    double a00,
    double a11,
    double a22)
{
    int axis = 0;
    double value = a00;
    if (a11 > value) {
        axis = 1;
        value = a11;
    }
    if (a22 > value) {
        axis = 2;
    }
    cv::Vec3d result{0.0, 0.0, 0.0};
    result[axis] = 1.0;
    return result;
}

[[nodiscard]] cv::Vec3d principalCompactTensorAxisFromComponents(
    double a00,
    double a01,
    double a02,
    double a11,
    double a12,
    double a22,
    const cv::Vec3d& hint)
{
    if (!std::isfinite(a00) || !std::isfinite(a01) || !std::isfinite(a02) ||
        !std::isfinite(a11) || !std::isfinite(a12) || !std::isfinite(a22)) {
        return {0.0, 0.0, 0.0};
    }

    cv::Vec3d axis{0.0, 0.0, 0.0};
    const double offDiagonal = a01 * a01 + a02 * a02 + a12 * a12;
    if (offDiagonal <= kEpsilon) {
        axis = fallbackPrincipalAxis(a00, a11, a22);
    } else {
        const double q = (a00 + a11 + a22) / 3.0;
        const double b00 = a00 - q;
        const double b11 = a11 - q;
        const double b22 = a22 - q;
        const double p2 = b00 * b00 + b11 * b11 + b22 * b22 + 2.0 * offDiagonal;
        const double p = std::sqrt(std::max(0.0, p2 / 6.0));
        if (p <= kEpsilon) {
            axis = fallbackPrincipalAxis(a00, a11, a22);
        } else {
            const double invP = 1.0 / p;
            const double c00 = b00 * invP;
            const double c01 = a01 * invP;
            const double c02 = a02 * invP;
            const double c11 = b11 * invP;
            const double c12 = a12 * invP;
            const double c22 = b22 * invP;
            const double detC =
                c00 * (c11 * c22 - c12 * c12) -
                c01 * (c01 * c22 - c12 * c02) +
                c02 * (c01 * c12 - c11 * c02);
            const double r = std::clamp(0.5 * detC, -1.0, 1.0);
            const double phi = std::acos(r) / 3.0;
            const double lambda = q + 2.0 * p * std::cos(phi);
            const cv::Vec3d row0{a00 - lambda, a01, a02};
            const cv::Vec3d row1{a01, a11 - lambda, a12};
            const cv::Vec3d row2{a02, a12, a22 - lambda};
            const std::array<cv::Vec3d, 3> candidates = {
                row0.cross(row1),
                row0.cross(row2),
                row1.cross(row2),
            };
            double bestNorm2 = -1.0;
            for (const auto& candidate : candidates) {
                const double norm2 = candidate.dot(candidate);
                if (norm2 > bestNorm2) {
                    bestNorm2 = norm2;
                    axis = candidate;
                }
            }
            if (!(bestNorm2 > kEpsilon * kEpsilon)) {
                axis = fallbackPrincipalAxis(a00, a11, a22);
            }
        }
    }
    if (length(axis) <= kEpsilon) {
        axis = fallbackPrincipalAxis(a00, a11, a22);
    }
    axis = normalizedOrZero(axis);
    if (length(axis) <= kEpsilon) {
        return {0.0, 0.0, 0.0};
    }
    const cv::Vec3d normalizedHint = normalizedOrZero(hint);
    if (length(normalizedHint) > kEpsilon) {
        if (axis.dot(normalizedHint) < 0.0) {
            axis *= -1.0;
        }
    } else if (axis[2] < 0.0) {
        axis *= -1.0;
    }
    return axis;
}

using vc::lasagna::encodedLasagnaByteValue;

// The distinct cubes (lower corners x, y, z) of a batch and each point's cube:
// nearby candidate points share few cubes, which are read once.
struct DistinctCubes {
    std::vector<std::array<int64_t, 3>> lower;
    std::vector<uint32_t> of;  // per point: its cube in `lower`
    void add(int64_t x, int64_t y, int64_t z)
    {
        if (2 * (lower.size() + 1) > slots.size()) {
            slots.assign(std::max<size_t>(64, 4 * slots.size()), kEmpty);
            for (uint32_t i = 0; i < lower.size(); ++i)
                slotOf(key(lower[i][0], lower[i][1], lower[i][2])) = i;
        }
        uint32_t& slot = slotOf(key(x, y, z));
        if (slot == kEmpty) {
            slot = uint32_t(lower.size());
            lower.push_back({x, y, z});
        }
        of.push_back(slot);
    }

private:
    static constexpr uint32_t kEmpty = UINT32_MAX;
    std::vector<uint32_t> slots;
    // Voxel indices fit 21 bits per axis.
    static uint64_t key(int64_t x, int64_t y, int64_t z) { return uint64_t(z) << 42 | uint64_t(y) << 21 | uint64_t(x); }
    uint32_t& slotOf(uint64_t k)
    {
        const size_t mask = slots.size() - 1;
        for (size_t i = (k * 0x9e3779b97f4a7c15ull) >> 20 & mask;; i = (i + 1) & mask) {
            const uint32_t at = slots[i];
            if (at == kEmpty)
                return slots[i];
            const auto& l = lower[at];
            if (key(l[0], l[1], l[2]) == k)
                return slots[i];
        }
    }
};

// Point p of a corner read: corner p % 8 of cube p / 8 in voxel coordinates,
// (z, y, x) or (c, z, y, x) for packed groups, the upper corners clamped to the
// last voxel (a vcr coordinate provider; no coordinate buffer).
struct CornerCoordinates {
    using value_type = int64_t;
    const std::vector<std::array<int64_t, 3>>* lower;
    std::array<int64_t, 3> last;  // x, y, z
    int64_t channel = -1;         // packed groups: the channel index
    int64_t base(size_t) const { return 0; }
    const int64_t* operator()(size_t p, int64_t* c) const
    {
        const auto& l = (*lower)[p >> 3];
        const size_t k = p & 7;
        int64_t* zyx = c;
        if (channel >= 0) *zyx++ = channel;
        zyx[0] = std::min(l[2] + int64_t(k >> 2), last[2]);
        zyx[1] = std::min(l[1] + int64_t((k >> 1) & 1), last[1]);
        zyx[2] = std::min(l[0] + int64_t(k & 1), last[0]);
        return c;
    }
    void prefetch(size_t) const {}
};

// Interleave requested channels at each spatial corner so the reader's chunk
// planner sees them together, including when it splits a large point batch.
struct ChannelCornerCoordinates {
    using value_type = int64_t;
    static constexpr size_t kDimensions = 4;
    CornerCoordinates spatial;
    const std::vector<int64_t>* channels;
    int64_t base(size_t) const { return 0; }
    const int64_t* operator()(size_t p, int64_t* c) const
    {
        c[0] = (*channels)[p % channels->size()];
        spatial(p / channels->size(), c + 1);
        return c;
    }
    void prefetch(size_t) const {}
};

// Spatial corners on the selected scalar GPU reader; false on a GPU failure.
inline bool readCornersOnDevice(const LasagnaChannelBinding& binding, const CornerCoordinates& coords, size_t n,
                                uint8_t* out)
{
    std::vector<int64_t> zyx(3 * n);
    auto spatial = coords;
    spatial.channel = -1;
    for (size_t p = 0; p < n; ++p)
        spatial(p, zyx.data() + 3 * p);
    try {
        vc::cuda::readVoxels(*binding.cuda, zyx.data(), n, out);
    } catch (const std::runtime_error&) {
        return false;
    }
    return true;
}

// The eight corners of each cube (corner k at cube * 8 + k), read with one
// Array::sample_nearest_coordinates call, or on the GPU with a tool's --cuda.
template <class T>
void readCorners(const LasagnaChannelBinding& binding,
                 const std::vector<std::array<int64_t, 3>>& lower, std::vector<T>& out)
{
    const CornerCoordinates coords{&lower,
        {int64_t(binding.shapeZYX[2]) - 1, int64_t(binding.shapeZYX[1]) - 1, int64_t(binding.shapeZYX[0]) - 1},
        binding.packed ? int64_t(binding.channelIndex) : -1};
    const size_t n = lower.size() * 8;
    out.resize(n);
    if (binding.chunkValidity) {
        if (!binding.inventory)
            throw std::logic_error("chunk-validity binding without a chunk inventory");
        int64_t xyz[4];
        // Every chunk the batch touches is asked for first, together: the
        // per-corner lookups below then answer from memory instead of each
        // new chunk being one more round trip to the source.
        {
            const auto& chunk = binding.inventory->chunkShapeXYZ();
            std::vector<std::array<int64_t, 3>> touched;
            std::array<int64_t, 3> last{-1, -1, -1};
            for (size_t p = 0; p < n; ++p) {
                const int64_t* zyx = coords(p, xyz);
                if (coords.channel >= 0) ++zyx;
                if (zyx[0] < 0 || zyx[1] < 0 || zyx[2] < 0) continue;
                const std::array<int64_t, 3> at{zyx[2] / chunk[0], zyx[1] / chunk[1], zyx[0] / chunk[2]};
                if (at == last) continue;  // neighbouring corners share a chunk
                touched.push_back(at);
                last = at;
            }
            binding.inventory->resolveChunks(std::move(touched));
        }
        for (size_t p = 0; p < n; ++p) {
            const int64_t* zyx = coords(p, xyz);
            if (coords.channel >= 0) ++zyx;
            out[p] = binding.inventory->storedAt(zyx[2], zyx[1], zyx[0]) ? T(255) : T(0);
        }
        return;
    }
    if (binding.float32) {
        std::vector<float> values(n);
        binding.array->sample_nearest_coordinates(coords, n, reinterpret_cast<uint8_t*>(values.data()));
        for (size_t i = 0; i < n; ++i)
            out[i] = std::is_same_v<T, uint8_t> ? T(encodedLasagnaByteValue(values[i])) : T(values[i]);
    } else {
        std::vector<uint8_t> values(n);
        if (!(binding.cuda && readCornersOnDevice(binding, coords, n, values.data())))
            binding.array->sample_nearest_coordinates(coords, n, values.data());
        std::copy(values.begin(), values.end(), out.begin());
    }
}

template <class Real>
[[nodiscard]] bool insideGrid(const LasagnaChannelBinding& binding, Real x, Real y, Real z)
{
    return std::isfinite(x) && std::isfinite(y) && std::isfinite(z) && x >= 0 && y >= 0 && z >= 0 &&
           x <= static_cast<Real>(binding.shapeZYX[2] - 1) && y <= static_cast<Real>(binding.shapeZYX[1] - 1) &&
           z <= static_cast<Real>(binding.shapeZYX[0] - 1);
}

using vc::core::portable::normalizedFloatOrZero;

struct DecodedCompactNormalFloat {
    // Two padding lanes permit one vector load, no overread into the next entry.
    std::array<float, 8> tensor{};
    bool valid = false;
};

[[nodiscard]] const std::array<DecodedCompactNormalFloat, 256 * 256>&
decodedCompactNormalFloatTable()
{
    static const auto table = [] {
        std::array<DecodedCompactNormalFloat, 256 * 256> out{};
        for (size_t rawNx = 0; rawNx < 256; ++rawNx) {
            for (size_t rawNy = 0; rawNy < 256; ++rawNy) {
                const float x =
                    (static_cast<float>(rawNx) - 128.0f) / 127.0f;
                const float y =
                    (static_cast<float>(rawNy) - 128.0f) / 127.0f;
                const float z = std::sqrt(std::max(
                    0.0f, 1.0f - x * x - y * y));
                auto& decoded = out[(rawNx << 8) | rawNy];
                const cv::Vec3f axis = normalizedFloatOrZero(cv::Vec3f{x, y, z});
                decoded.valid = axis.dot(axis) >
                    kFloatEpsilon * kFloatEpsilon;
                if (decoded.valid) {
                    decoded.tensor = {
                        axis[0] * axis[0],
                        axis[0] * axis[1],
                        axis[0] * axis[2],
                        axis[1] * axis[1],
                        axis[1] * axis[2],
                        axis[2] * axis[2]};
                }
            }
        }
        return out;
    }();
    return table;
}

using vc::core::portable::principalFloatTensorAxis;

} // namespace

LasagnaChannelBinding bindLasagnaChannel(
    LasagnaGroupArrays& arrays, std::string_view channel, bool allowFloat32)
{
    const LasagnaDatasetManifest& manifest = arrays.dataset->manifest();
    const LasagnaChannelGroup* group = manifest.groupForChannel(channel);
    if (group == nullptr) {
        throw std::runtime_error("Lasagna dataset missing required channel '" + std::string(channel) + "'");
    }
    const auto channelIndex = group->channelIndex(channel);
    if (!channelIndex.has_value()) {
        throw std::runtime_error("Internal Lasagna channel lookup failure");
    }
    auto& opened = arrays.arrays[group];
    if (!opened)
        opened = std::make_shared<vcr::zarr::OpenedArray>(arrays.memoryCached
            ? openLasagnaGroupArray(*arrays.dataset, *group, arrays.readerThreads)
            : openLasagnaGroupArrayUncached(*arrays.dataset, *group));
    const auto& meta = opened->meta;
    LasagnaChannelBinding binding;
    binding.group = group;
    binding.channelIndex = *channelIndex;
    binding.array = std::shared_ptr<vcr::Array>(opened, opened->array.get());  // shares the whole opened level
    binding.spacing = static_cast<double>(group->scaleFactor()) *
                      manifest.sourceToBase / manifest.workingToBaseScale;
    binding.float32 = meta.dtype == "<f4";
    if (binding.float32 ? !(allowFloat32 || meta.shape.size() == 4) : meta.dtype != "|u1")
        throw std::runtime_error("Lasagna channel '" + std::string(channel) + "' must be uint8");
    binding.packed = meta.shape.size() == 4 && meta.chunks.size() == 4;
    if ((binding.packed && manifest.version != 3 && !manifest.raw.value("packed_channel_view", false)) ||
        (!binding.packed && (meta.shape.size() != 3 || meta.chunks.size() != 3)) ||
        (binding.packed && size_t(meta.shape[0]) != group->channels.size())) {
        throw std::runtime_error("Lasagna channel '" + std::string(channel) +
                                 "' must reference a 3D (Z,Y,X) zarr");
    }
    const size_t first = binding.packed ? 1 : 0;
    for (size_t axis = 0; axis < 3; ++axis) {
        binding.shapeZYX[axis] = size_t(meta.shape[first + axis]);
        binding.chunksZYX[axis] = size_t(meta.chunks[first + axis]);
    }
    if (binding.spacing <= 0.0 || !std::isfinite(binding.spacing)) {
        throw std::runtime_error("Lasagna channel '" + std::string(channel) + "' has invalid spacing");
    }
    if (binding.shapeZYX[0] == 0 || binding.shapeZYX[1] == 0 || binding.shapeZYX[2] == 0 ||
        binding.chunksZYX[0] == 0 || binding.chunksZYX[1] == 0 || binding.chunksZYX[2] == 0) {
        throw std::runtime_error("Lasagna channel '" + std::string(channel) + "' has empty zarr shape/chunks");
    }
    if (binding.packed && arrays.channelCache)
        binding.array->request_channel_cache({int64_t(binding.channelIndex)});
    binding.cuda = vc::cuda::toolReader(*opened,
        binding.packed ? std::optional<std::int64_t>(binding.channelIndex) : std::nullopt);
    return binding;
}

struct LasagnaChunkInventory::State {
    std::shared_ptr<vcr::Array> array;
    vcr::Index prefix;  // packed arrays: the channel chunk index
    std::array<int64_t, 3> gridXYZ{1, 1, 1};
    std::shared_mutex mutex;
    std::unordered_map<uint64_t, bool> stored;
};

LasagnaChunkInventory::LasagnaChunkInventory(std::shared_ptr<vcr::Array> array, size_t channelIndex)
    : state_(std::make_unique<State>())
{
    if (!array)
        throw std::invalid_argument("chunk inventory requires an array");
    const auto& spec = array->spec();
    const size_t rank = spec.shape.size();
    if (rank != 3 && rank != 4)
        throw std::invalid_argument("chunk inventory requires a (Z,Y,X) or (C,Z,Y,X) array");
    const size_t first = rank - 3;
    if (rank == 4) {
        if (spec.chunks[0] <= 0)
            throw std::invalid_argument("packed array has an empty channel chunk");
        state_->prefix = {int64_t(channelIndex) / spec.chunks[0]};
    }
    const auto& grid = array->chunk_grid();
    for (size_t axis = 0; axis < 3; ++axis) {
        chunkXYZ_[2 - axis] = spec.chunks[first + axis];
        state_->gridXYZ[2 - axis] = grid[first + axis];
    }
    state_->array = std::move(array);
}

LasagnaChunkInventory::~LasagnaChunkInventory() = default;

bool LasagnaChunkInventory::storedChunk(int64_t cx, int64_t cy, int64_t cz)
{
    auto& s = *state_;
    if (cx < 0 || cy < 0 || cz < 0 || cx >= s.gridXYZ[0] || cy >= s.gridXYZ[1] || cz >= s.gridXYZ[2])
        return false;
    const uint64_t key = (uint64_t(cz) << 42) | (uint64_t(cy) << 21) | uint64_t(cx);
    {
        std::shared_lock lock(s.mutex);
        if (const auto it = s.stored.find(key); it != s.stored.end())
            return it->second;
    }
    vcr::Index index = s.prefix;
    index.insert(index.end(), {cz, cy, cx});
    // A chunk the caches and the source do not hold reads as fill: not stored.
    const bool stored = bool(s.array->chunk(index));
    std::unique_lock lock(s.mutex);
    s.stored.emplace(key, stored);
    return stored;
}

void LasagnaChunkInventory::resolveChunks(std::vector<std::array<int64_t, 3>> chunksXYZ)
{
    auto& s = *state_;
    std::sort(chunksXYZ.begin(), chunksXYZ.end());
    chunksXYZ.erase(std::unique(chunksXYZ.begin(), chunksXYZ.end()), chunksXYZ.end());
    const auto keyOf = [](const std::array<int64_t, 3>& c) {
        return (uint64_t(c[2]) << 42) | (uint64_t(c[1]) << 21) | uint64_t(c[0]);
    };
    std::vector<std::array<int64_t, 3>> unknown;
    {
        std::shared_lock lock(s.mutex);
        for (const auto& c : chunksXYZ) {
            if (c[0] < 0 || c[1] < 0 || c[2] < 0 || c[0] >= s.gridXYZ[0] || c[1] >= s.gridXYZ[1] ||
                c[2] >= s.gridXYZ[2])
                continue;
            if (s.stored.find(keyOf(c)) == s.stored.end()) unknown.push_back(c);
        }
    }
    if (unknown.size() < 2) return;  // one chunk is storedChunk()'s own job
    // The array's pool is the reader's configured parallelism (and, for a
    // remote source, its connections); the caller takes part, so this is
    // safe from inside that pool too.
    std::vector<uint8_t> stored(unknown.size(), 0);
    s.array->parallel_for(unknown.size(), [&](std::size_t i) {
        vcr::Index index = s.prefix;
        index.insert(index.end(), {unknown[i][2], unknown[i][1], unknown[i][0]});
        stored[i] = s.array->chunk(index) ? 1 : 0;
    });
    std::unique_lock lock(s.mutex);
    for (std::size_t i = 0; i < unknown.size(); ++i) s.stored.emplace(keyOf(unknown[i]), stored[i] != 0);
}

bool LasagnaChunkInventory::storedAt(int64_t x, int64_t y, int64_t z)
{
    if (x < 0 || y < 0 || z < 0)
        return false;
    return storedChunk(x / chunkXYZ_[0], y / chunkXYZ_[1], z / chunkXYZ_[2]);
}

LasagnaChannelBinding bindLasagnaValidity(
    LasagnaGroupArrays& arrays,
    const LasagnaChannelBinding& lattice)
{
    const LasagnaDatasetManifest& manifest = arrays.dataset->manifest();
    if (manifest.validityChannel.empty())
        throw std::runtime_error("Lasagna dataset declares no validity channel");
    // A validity channel may lie on its own grid (Lasagna grad_mag at another
    // scaledown); callers that need one grid check sameLasagnaSamplingGrid.
    if (!manifest.validityByChunks())
        return bindLasagnaChannel(arrays, manifest.validityChannel);
    LasagnaChannelBinding binding = lattice;
    binding.cuda = nullptr;
    binding.float32 = false;
    binding.chunkValidity = true;
    binding.inventory = std::make_shared<LasagnaChunkInventory>(lattice.array, lattice.channelIndex);
    return binding;
}

void readLasagnaChunkValidityBox(
    const LasagnaChannelBinding& binding,
    const std::array<int64_t, 3>& originXYZ,
    const std::array<int64_t, 3>& shapeXYZ,
    std::vector<uint8_t>& out)
{
    if (!binding.chunkValidity || !binding.inventory)
        throw std::invalid_argument("chunk validity box requires a chunk-validity binding");
    for (int axis = 0; axis < 3; ++axis)
        if (shapeXYZ[axis] <= 0)
            throw std::invalid_argument("chunk validity box must have positive shape");
    const size_t voxels = size_t(shapeXYZ[0]) * size_t(shapeXYZ[1]) * size_t(shapeXYZ[2]);
    out.assign(voxels, uint8_t{0});
    const auto& chunk = binding.inventory->chunkShapeXYZ();
    const std::array<int64_t, 3> last{int64_t(binding.shapeZYX[2]), int64_t(binding.shapeZYX[1]), int64_t(binding.shapeZYX[0])};
    // Fill chunk by chunk: one inventory query per chunk the box touches,
    // all of them asked for together first.
    const auto floorDiv = [](int64_t v, int64_t c) { return v >= 0 ? v / c : -((-v + c - 1) / c); };
    {
        std::vector<std::array<int64_t, 3>> touched;
        for (int64_t cz = floorDiv(originXYZ[2], chunk[2]); cz * chunk[2] < originXYZ[2] + shapeXYZ[2]; ++cz)
            for (int64_t cy = floorDiv(originXYZ[1], chunk[1]); cy * chunk[1] < originXYZ[1] + shapeXYZ[1]; ++cy)
                for (int64_t cx = floorDiv(originXYZ[0], chunk[0]); cx * chunk[0] < originXYZ[0] + shapeXYZ[0]; ++cx)
                    touched.push_back({cx, cy, cz});
        binding.inventory->resolveChunks(std::move(touched));
    }
    for (int64_t cz = floorDiv(originXYZ[2], chunk[2]); cz * chunk[2] < originXYZ[2] + shapeXYZ[2]; ++cz)
        for (int64_t cy = floorDiv(originXYZ[1], chunk[1]); cy * chunk[1] < originXYZ[1] + shapeXYZ[1]; ++cy)
            for (int64_t cx = floorDiv(originXYZ[0], chunk[0]); cx * chunk[0] < originXYZ[0] + shapeXYZ[0]; ++cx) {
                if (cx < 0 || cy < 0 || cz < 0 || !binding.inventory->storedChunk(cx, cy, cz))
                    continue;
                const int64_t x0 = std::max(originXYZ[0], cx * chunk[0]);
                const int64_t x1 = std::min({originXYZ[0] + shapeXYZ[0], (cx + 1) * chunk[0], last[0]});
                const int64_t y0 = std::max(originXYZ[1], cy * chunk[1]);
                const int64_t y1 = std::min({originXYZ[1] + shapeXYZ[1], (cy + 1) * chunk[1], last[1]});
                const int64_t z0 = std::max(originXYZ[2], cz * chunk[2]);
                const int64_t z1 = std::min({originXYZ[2] + shapeXYZ[2], (cz + 1) * chunk[2], last[2]});
                for (int64_t z = z0; z < z1; ++z)
                    for (int64_t y = y0; y < y1; ++y) {
                        if (x1 <= x0) continue;
                        auto* row = out.data() + (size_t(z - originXYZ[2]) * size_t(shapeXYZ[1]) + size_t(y - originXYZ[1])) * size_t(shapeXYZ[0]);
                        std::fill(row + (x0 - originXYZ[0]), row + (x1 - originXYZ[0]), uint8_t{255});
                    }
            }
}

std::vector<LasagnaChannelBinding> bindLasagnaEmbeddingChannels(
    LasagnaGroupArrays& arrays, const LasagnaChannelBinding& lattice)
{
    const LasagnaDatasetManifest& manifest = arrays.dataset->manifest();
    size_t count = 0;
    for (const auto& group : manifest.groups)
        for (const auto& channel : group.channels)
            if (channel.starts_with("embedding_")) ++count;
    if (count == 0 || count > 256)
        throw std::runtime_error("embedding tracing requires 1..256 contiguous embedding_NNN channels");
    std::vector<LasagnaChannelBinding> bindings;
    for (size_t i = 0; i < count; ++i) {
        const auto digits = std::to_string(i);
        auto binding = bindLasagnaChannel(arrays, "embedding_" + std::string(3-digits.size(), '0') + digits, true);
        if (!binding.float32 || binding.spacing != lattice.spacing || binding.shapeZYX != lattice.shapeZYX)
            throw std::runtime_error("embedding channels must be float32 on the prediction lattice");
        bindings.push_back(std::move(binding));
    }
    return bindings;
}

bool sameLasagnaSamplingGrid(
    const LasagnaChannelBinding& a,
    const LasagnaChannelBinding& b)
{
    const double spacingTolerance =
        1.0e-12 * std::max({1.0, std::abs(a.spacing), std::abs(b.spacing)});
    // One grid is one shape and spacing; how each channel is chunked does not change where
    // its voxels lie, so differently chunked channels still group.
    return a.shapeZYX == b.shapeZYX &&
           std::abs(a.spacing - b.spacing) <= spacingTolerance;
}

void sampleLasagnaChannelCornerBatch(
    const std::vector<const LasagnaChannelBinding*>& bindings,
    const std::vector<cv::Vec3f>& volumePoints,
    LasagnaCornerBatch& samples)
{
    samples.values.assign(bindings.size(), std::vector<std::array<uint8_t, 8>>(volumePoints.size()));
    samples.fractionsXYZ.assign(volumePoints.size(), cv::Vec3f{0.0f, 0.0f, 0.0f});
    samples.valid.assign(volumePoints.size(), uint8_t{0});
    if (bindings.empty() || volumePoints.empty())
        return;
    for (const auto* binding : bindings) {
        if (binding == nullptr || !sameLasagnaSamplingGrid(*bindings.front(), *binding))
            throw std::invalid_argument("grouped corner samplers must share one spatial grid");
    }
    const auto& grid = *bindings.front();
    const float spacing = static_cast<float>(grid.spacing);
    DistinctCubes cubes;
    std::vector<size_t> points;
    points.reserve(volumePoints.size());
    for (size_t index = 0; index < volumePoints.size(); ++index) {
        const cv::Vec3f point = volumePoints[index] / spacing;
        if (!insideGrid(grid, point[0], point[1], point[2]))
            continue;
        const cv::Vec3f base{std::floor(point[0]), std::floor(point[1]), std::floor(point[2])};
        samples.fractionsXYZ[index] = point - base;
        samples.valid[index] = 1;
        cubes.add(int64_t(base[0]), int64_t(base[1]), int64_t(base[2]));
        points.push_back(index);
    }
    std::vector<uint8_t> values;
    std::vector<bool> read(bindings.size(), false);
    for (size_t b = 0; b < bindings.size(); ++b) {
        if (read[b]) continue;
        const auto& binding = *bindings[b];
        if (binding.packed && !binding.cuda && !binding.chunkValidity) {
            std::vector<size_t> group;
            std::vector<int64_t> channels;
            for (size_t j = b; j < bindings.size(); ++j) {
                if (!read[j] && !bindings[j]->cuda && !bindings[j]->chunkValidity && bindings[j]->array == binding.array) {
                    group.push_back(j);
                    channels.push_back(int64_t(bindings[j]->channelIndex));
                    read[j] = true;
                }
            }
            const ChannelCornerCoordinates coords{{&cubes.lower,
                {int64_t(binding.shapeZYX[2])-1, int64_t(binding.shapeZYX[1])-1,
                 int64_t(binding.shapeZYX[0])-1}, -1}, &channels};
            const size_t count = cubes.lower.size() * 8 * group.size();
            values.resize(count);
            if (binding.float32) {
                std::vector<float> floats(count);
                binding.array->sample_nearest_coordinates(coords, count,
                    reinterpret_cast<uint8_t*>(floats.data()));
                for (size_t i = 0; i < count; ++i) values[i] = encodedLasagnaByteValue(floats[i]);
            } else {
                binding.array->sample_nearest_coordinates(coords, count, values.data());
            }
            for (size_t j = 0; j < group.size(); ++j)
                for (size_t i = 0; i < points.size(); ++i)
                    for (size_t k = 0; k < 8; ++k)
                        samples.values[group[j]][points[i]][k] =
                            values[(size_t(cubes.of[i]) * 8 + k) * group.size() + j];
            continue;
        }
        read[b] = true;
        readCorners(*bindings[b], cubes.lower, values);
        auto& out = samples.values[b];
        for (size_t i = 0; i < points.size(); ++i)
            std::copy_n(values.begin() + std::ptrdiff_t(cubes.of[i]) * 8, 8, out[points[i]].begin());
    }
}

void readLasagnaChannelBox(
    const std::vector<const LasagnaChannelBinding*>& bindings,
    const std::array<int64_t, 3>& originXYZ,
    const std::array<int64_t, 3>& shapeXYZ,
    std::vector<uint8_t>& interleaved)
{
    interleaved.clear();
    if (bindings.empty())
        return;
    for (const auto* binding : bindings) {
        if (binding == nullptr || !sameLasagnaSamplingGrid(*bindings.front(), *binding))
            throw std::invalid_argument("grouped box reads must share one spatial grid");
    }
    for (int axis = 0; axis < 3; ++axis)
        if (originXYZ[axis] < 0 || shapeXYZ[axis] <= 0 ||
            originXYZ[axis] + shapeXYZ[axis] > int64_t(bindings.front()->shapeZYX[2 - axis]))
            throw std::out_of_range("Lasagna channel box leaves the sampling grid");
    const size_t voxels = size_t(shapeXYZ[0]) * size_t(shapeXYZ[1]) * size_t(shapeXYZ[2]);
    interleaved.resize(voxels * bindings.size());
    std::vector<uint8_t> bytes;
    std::vector<float> floats;
    for (size_t b = 0; b < bindings.size(); ++b) {
        const auto& binding = *bindings[b];
        if (binding.chunkValidity) {
            readLasagnaChunkValidityBox(binding, originXYZ, shapeXYZ, bytes);
            for (size_t i = 0; i < voxels; ++i)
                interleaved[i * bindings.size() + b] = bytes[i];
            continue;
        }
        vcr::Index start{originXYZ[2], originXYZ[1], originXYZ[0]};
        vcr::Index size{shapeXYZ[2], shapeXYZ[1], shapeXYZ[0]};
        if (binding.packed) {
            start.insert(start.begin(), int64_t(binding.channelIndex));
            size.insert(size.begin(), 1);
        }
        if (binding.float32) {
            floats.resize(voxels);
            binding.array->read_many({start}, {size}, {reinterpret_cast<uint8_t*>(floats.data())}, vcr::Array::Bounds::Strict);
            for (size_t i = 0; i < voxels; ++i)
                interleaved[i * bindings.size() + b] = encodedLasagnaByteValue(floats[i]);
        } else {
            bytes.resize(voxels);
            binding.array->read_many({start}, {size}, {bytes.data()}, vcr::Array::Bounds::Strict);
            for (size_t i = 0; i < voxels; ++i)
                interleaved[i * bindings.size() + b] = bytes[i];
        }
    }
}

void visitLasagnaChannelCorners(
    const std::vector<const LasagnaChannelBinding*>& bindings,
    const std::vector<cv::Vec3f>& volumePoints,
    void* visitorContext,
    LasagnaCornerPointVisitor visitor,
    int parallelThreads,
    LasagnaCornerBatch& scratch)
{
    sampleLasagnaChannelCornerBatch(bindings, volumePoints, scratch);
    const auto visit = [&](size_t point, std::vector<std::array<uint8_t, 8>>& corners) {
        for (size_t b = 0; b < bindings.size(); ++b)
            corners[b] = scratch.values[b][point];
        visitor(visitorContext, point, scratch.fractionsXYZ[point], scratch.valid[point] != 0, corners);
    };
    const auto count = static_cast<std::ptrdiff_t>(volumePoints.size());
    const int workers = std::clamp(parallelThreads, 1, int(std::max<std::ptrdiff_t>(1, count)));
#ifdef _OPENMP
    if (workers > 1) {
        #pragma omp parallel num_threads(workers)
        {
            std::vector<std::array<uint8_t, 8>> corners(bindings.size());
            #pragma omp for schedule(static)
            for (std::ptrdiff_t point = 0; point < count; ++point)
                visit(size_t(point), corners);
        }
        return;
    }
#endif
    std::vector<std::array<uint8_t, 8>> corners(bindings.size());
    for (std::ptrdiff_t point = 0; point < count; ++point)
        visit(size_t(point), corners);
}

void readLasagnaCubes(
    const LasagnaChannelBinding& binding,
    std::span<const cv::Vec3d> volumePoints,
    LasagnaCubes& cubes)
{
    cubes.values.assign(volumePoints.size(), {});
    cubes.fractionsXYZ.assign(volumePoints.size(), cv::Vec3d{0.0, 0.0, 0.0});
    cubes.valid.assign(volumePoints.size(), uint8_t{0});
    DistinctCubes distinct;
    std::vector<size_t> points;
    for (size_t index = 0; index < volumePoints.size(); ++index) {
        const cv::Vec3d point = volumePoints[index] / binding.spacing;
        if (!insideGrid(binding, point[0], point[1], point[2]))
            continue;
        const cv::Vec3d base{std::floor(point[0]), std::floor(point[1]), std::floor(point[2])};
        cubes.fractionsXYZ[index] = point - base;
        cubes.valid[index] = 1;
        distinct.add(int64_t(base[0]), int64_t(base[1]), int64_t(base[2]));
        points.push_back(index);
    }
    std::vector<double> values;
    readCorners(binding, distinct.lower, values);
    for (size_t i = 0; i < points.size(); ++i)
        std::copy_n(values.begin() + std::ptrdiff_t(distinct.of[i]) * 8, 8, cubes.values[points[i]].begin());
}


namespace {
template<class Value, class Skip>
LasagnaCompactTensor accumulateCompactTensor(
    const std::array<Value, 8>& nxValues, const std::array<Value, 8>& nyValues,
    const cv::Vec3d& fraction, Skip skip)
{
    const auto& normalTable = decodedCompactNormalTable();
    LasagnaCompactTensor tensor;
    auto& [t00, t01, t02, t11, t12, t22, hint, totalWeight] = tensor;
    for (size_t k = 0; k < 8; ++k) {
        const double weight = vcr::sampling::cornerWeight(k, fraction.val);
        if (weight <= 0.0 || skip(k))
            continue;
        const auto& decoded =
            normalTable[(static_cast<size_t>(encodedLasagnaByteValue(nxValues[k])) << 8) |
                        static_cast<size_t>(encodedLasagnaByteValue(nyValues[k]))];
        if (!decoded.valid)
            continue;
        const double nx = decoded.x;
        const double ny = decoded.y;
        const double nz = decoded.z;
        t00 += weight * nx * nx;
        t01 += weight * nx * ny;
        t02 += weight * nx * nz;
        t11 += weight * ny * ny;
        t12 += weight * ny * nz;
        t22 += weight * nz * nz;
        hint += cv::Vec3d{nx, ny, nz} * weight;
        totalWeight += weight;
    }
    return tensor;
}
} // namespace

std::optional<cv::Vec3d> finalizeLasagnaCompactTensor(const LasagnaCompactTensor& tensor)
{
    const auto& [t00, t01, t02, t11, t12, t22, hint, totalWeight] = tensor;
    if (totalWeight <= kEpsilon) {
        return std::nullopt;
    }
    const cv::Vec3d normal = principalCompactTensorAxisFromComponents(
        t00, t01, t02, t11, t12, t22, hint);
    if (length(normal) <= kEpsilon) {
        return std::nullopt;
    }
    return normal;
}

std::optional<cv::Vec3d> lasagnaCompactAxisCube(
    const std::array<double, 8>& nxValues,
    const std::array<double, 8>& nyValues,
    const cv::Vec3d& fraction,
    const std::array<double, 8>* validity)
{
    return finalizeLasagnaCompactTensor(accumulateCompactTensor(nxValues, nyValues, fraction,
        [&](size_t k) { return validity && encodedLasagnaByteValue((*validity)[k]) == 0; }));
}

LasagnaCompactTensor accumulateLasagnaCompactTensorCorners(
    const std::array<uint8_t, 8>& nxValues, const std::array<uint8_t, 8>& nyValues,
    const cv::Vec3d& fraction, const std::array<uint8_t, 8>& mask)
{
    return accumulateCompactTensor(nxValues, nyValues, fraction, [&](size_t k) { return mask[k] == 0; });
}

std::optional<cv::Vec3d> interpolateLasagnaCompactTensorCorners(
    const std::array<uint8_t, 8>& nxValues, const std::array<uint8_t, 8>& nyValues,
    const cv::Vec3d& fraction, const std::array<uint8_t, 8>& mask)
{
    return finalizeLasagnaCompactTensor(accumulateLasagnaCompactTensorCorners(nxValues, nyValues, fraction, mask));
}

std::optional<double> sampleLasagnaChannel(
    const LasagnaChannelBinding& binding,
    const cv::Vec3d& volumePoint)
{
    const cv::Vec3d point = volumePoint / binding.spacing;
    if (!insideGrid(binding, point[0], point[1], point[2]))
        return std::nullopt;
    if (binding.chunkValidity) {
        LasagnaCubes cubes;
        readLasagnaCubes(binding, std::span(&volumePoint, 1), cubes);
        return vcr::sampling::trilinear(cubes.values[0], cubes.fractionsXYZ[0]);
    }
    double coordinates[4];
    double* zyx = coordinates;
    if (binding.packed) *zyx++ = double(binding.channelIndex);
    zyx[0] = point[2];
    zyx[1] = point[1];
    zyx[2] = point[0];
    double value = 0.0;
    if (binding.cuda) {
        float single = 0.0f;
        vc::cuda::sampleLinear(*binding.array, vcr::ElementType{'u', 1, false}, binding.cuda, zyx, 1, &single);
        return double(single);
    }
    binding.array->sample_linear(coordinates, 1,
        binding.float32 ? vcr::ElementType{'f', 4, false} : vcr::ElementType{'u', 1, false}, true, &value);
    return value;
}

std::optional<cv::Vec3d> sampleLasagnaCompactAxisTensor(
    const LasagnaChannelBinding& nxBinding,
    const LasagnaChannelBinding& nyBinding,
    const cv::Vec3d& volumePoint, const LasagnaChannelBinding* validity)
{
    if (validity && (!sameLasagnaSamplingGrid(nxBinding, *validity) || !sameLasagnaSamplingGrid(nyBinding, *validity)))
        throw std::invalid_argument("validity must share axis sampling grid");
    LasagnaCubes nx, ny, mask;
    readLasagnaCubes(nxBinding, std::span(&volumePoint, 1), nx);
    readLasagnaCubes(nyBinding, std::span(&volumePoint, 1), ny);
    if (!nx.valid[0] || !ny.valid[0])
        return std::nullopt;
    if (validity) {
        readLasagnaCubes(*validity, std::span(&volumePoint, 1), mask);
        if (!mask.valid[0])
            return std::nullopt;
    }
    return lasagnaCompactAxisCube(nx.values[0], ny.values[0], nx.fractionsXYZ[0],
                                  validity ? &mask.values[0] : nullptr);
}

void sampleLasagnaVectorBatch(const std::vector<LasagnaChannelBinding>& channels,
    const std::vector<cv::Vec3f>& points, std::vector<std::vector<float>>& vectors, bool normalize,
    const LasagnaChannelBinding* validity)
{
    if (channels.empty()) throw std::invalid_argument("vector sampling requires channels");
    if (validity)
        for (const auto& c : channels)
            if (c.spacing != validity->spacing || c.shapeZYX != validity->shapeZYX)
                throw std::invalid_argument("validity must share scalar sampling lattice");
    const std::vector<cv::Vec3d> volumePoints(points.begin(), points.end());
    LasagnaCubes mask;
    if (validity) readLasagnaCubes(*validity, volumePoints, mask);
    std::vector<LasagnaCubes> cubes(channels.size());
    for (size_t c = 0; c < channels.size(); ++c)
        readLasagnaCubes(channels[c], volumePoints, cubes[c]);
    vectors.assign(points.size(), {});
    for (size_t i = 0; i < points.size(); ++i) {
        auto& vector = vectors[i];
        if (validity && !mask.valid[i]) continue;
        const bool masked = validity && std::any_of(mask.values[i].begin(), mask.values[i].end(),
                                                    [](double v) { return encodedLasagnaByteValue(v) == 0; });
        double norm2 = 0;
        for (size_t c = 0; c < channels.size(); ++c) {
            if (!cubes[c].valid[i]) { vector.clear(); break; }
            const auto& values = cubes[c].values[i];
            const auto& f = cubes[c].fractionsXYZ[i];
            std::optional<double> value = vcr::sampling::trilinear(values, f.val);
            if (masked) {
                std::array<uint8_t, 8> valid{};
                for (size_t k = 0; k < 8; ++k) valid[k] = encodedLasagnaByteValue(mask.values[i][k]) != 0;
                double sampled;
                value = vcr::sampling::maskedTrilinear(values, valid, f.val, sampled, vcr::sampling::Accumulation::Weighted)
                    ? std::optional<double>(sampled) : std::nullopt;
            }
            if (!value || !std::isfinite(*value)) { vector.clear(); break; }
            vector.push_back(static_cast<float>(*value));
            norm2 += *value * *value;
        }
        if (vector.size() != channels.size() || !std::isfinite(norm2) || (normalize && norm2 <= 1e-16)) vector.clear();
        else if (normalize) for (auto& v : vector) v /= static_cast<float>(std::sqrt(norm2));
    }
}

std::array<float, 8> validLasagnaCornerWeights(
    const std::array<float, 8>& weights, const std::array<uint8_t, 8>& validity)
{
    auto result=weights;
    for (size_t i=0;i<8;++i) if (!validity[i]) result[i]=0;
    return result; // Tensor eigenvector is scale invariant; do not perturb all-valid weights.
}

cv::Vec3f interpolateLasagnaCompactAxisCorners(
    const std::array<uint8_t, 8>& nx,
    const std::array<uint8_t, 8>& ny,
    const std::array<float, 8>& weights,
    const cv::Vec3f& hint, bool vectorized)
{
    float a00 = 0.0f;
    float a01 = 0.0f;
    float a02 = 0.0f;
    float a11 = 0.0f;
    float a12 = 0.0f;
    float a22 = 0.0f;
    const auto& normalTable = decodedCompactNormalFloatTable();
#if defined(__AVX2__) && defined(__FMA__)
    if (vectorized) {
        // Each lane retains the scalar corner order and fused rounding exactly.
        __m256 tensor=_mm256_setzero_ps();
        for(size_t corner=0;corner<weights.size();++corner) {
            const auto& decoded=normalTable[(size_t(nx[corner])<<8)|size_t(ny[corner])];
            if(decoded.valid)
                tensor=_mm256_fmadd_ps(_mm256_set1_ps(weights[corner]),_mm256_loadu_ps(decoded.tensor.data()),tensor);
        }
        alignas(32) float values[8];_mm256_store_ps(values,tensor);
        if(!(values[0]+values[3]+values[5]>0.f)) return {0.f,0.f,0.f};
        return principalFloatTensorAxis(values[0],values[1],values[2],values[3],values[4],values[5],hint);
    }
#else
    (void)vectorized; // Portable scalar reference on builds without AVX2/FMA.
#endif
    for (size_t corner = 0; corner < weights.size(); ++corner) {
        const auto& decoded = normalTable[
            (static_cast<size_t>(nx[corner]) << 8) |
            static_cast<size_t>(ny[corner])];
        if (!decoded.valid)
            continue;
        const float weight = weights[corner];
        a00 = std::fma(weight, decoded.tensor[0], a00);
        a01 = std::fma(weight, decoded.tensor[1], a01);
        a02 = std::fma(weight, decoded.tensor[2], a02);
        a11 = std::fma(weight, decoded.tensor[3], a11);
        a12 = std::fma(weight, decoded.tensor[4], a12);
        a22 = std::fma(weight, decoded.tensor[5], a22);
    }
    if (!(a00 + a11 + a22 > 0.0f))
        return {0.0f, 0.0f, 0.0f};
    return principalFloatTensorAxis(a00, a01, a02, a11, a12, a22, hint);
}

double decodeCompactNormalComponent(double raw)
{
    return (raw - 128.0) / 127.0;
}

cv::Vec3d decodeCompactNormalFromRaw(double rawNx, double rawNy)
{
    const auto normal=vcr::normal::decodeCompactAxis(rawNx,rawNy);
    return {normal[0],normal[1],normal[2]};
}

std::optional<std::array<uint8_t, 2>>
encodeCompactNormalToRaw(const cv::Vec3d& input)
{
    return vcr::normal::encodeCompactAxis({input[0],input[1],input[2]});
}

cv::Vec3d principalCompactTensorAxis(const cv::Matx33d& tensor, const cv::Vec3d& hint)
{
    auto fallbackTensorAxis = [](const cv::Matx33d& t) {
        int axis = 0;
        double value = t(0, 0);
        if (t(1, 1) > value) {
            axis = 1;
            value = t(1, 1);
        }
        if (t(2, 2) > value) {
            axis = 2;
        }
        cv::Vec3d result{0.0, 0.0, 0.0};
        result[axis] = 1.0;
        return result;
    };

    bool finiteTensor = true;
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            finiteTensor = finiteTensor && std::isfinite(tensor(row, col));
        }
    }
    if (!finiteTensor) {
        return {0.0, 0.0, 0.0};
    }

    cv::Vec3d axis{0.0, 0.0, 0.0};

    const double a00 = tensor(0, 0);
    const double a01 = 0.5 * (tensor(0, 1) + tensor(1, 0));
    const double a02 = 0.5 * (tensor(0, 2) + tensor(2, 0));
    const double a11 = tensor(1, 1);
    const double a12 = 0.5 * (tensor(1, 2) + tensor(2, 1));
    const double a22 = tensor(2, 2);
    const double offDiagonal = a01 * a01 + a02 * a02 + a12 * a12;
    if (offDiagonal <= kEpsilon) {
        axis = fallbackTensorAxis(tensor);
    } else {
        const double q = (a00 + a11 + a22) / 3.0;
        const double b00 = a00 - q;
        const double b11 = a11 - q;
        const double b22 = a22 - q;
        const double p2 = b00 * b00 + b11 * b11 + b22 * b22 + 2.0 * offDiagonal;
        const double p = std::sqrt(std::max(0.0, p2 / 6.0));
        if (p <= kEpsilon) {
            axis = fallbackTensorAxis(tensor);
        } else {
            const double invP = 1.0 / p;
            const double c00 = b00 * invP;
            const double c01 = a01 * invP;
            const double c02 = a02 * invP;
            const double c11 = b11 * invP;
            const double c12 = a12 * invP;
            const double c22 = b22 * invP;
            const double detC =
                c00 * (c11 * c22 - c12 * c12) -
                c01 * (c01 * c22 - c12 * c02) +
                c02 * (c01 * c12 - c11 * c02);
            const double r = std::clamp(0.5 * detC, -1.0, 1.0);
            const double phi = std::acos(r) / 3.0;
            const double lambda = q + 2.0 * p * std::cos(phi);
            const cv::Vec3d row0{a00 - lambda, a01, a02};
            const cv::Vec3d row1{a01, a11 - lambda, a12};
            const cv::Vec3d row2{a02, a12, a22 - lambda};
            const std::array<cv::Vec3d, 3> candidates = {
                row0.cross(row1),
                row0.cross(row2),
                row1.cross(row2),
            };
            double bestNorm2 = -1.0;
            for (const auto& candidate : candidates) {
                const double norm2 = candidate.dot(candidate);
                if (norm2 > bestNorm2) {
                    bestNorm2 = norm2;
                    axis = candidate;
                }
            }
            if (!(bestNorm2 > kEpsilon * kEpsilon)) {
                axis = fallbackTensorAxis(tensor);
            }
        }
    }
    if (length(axis) <= kEpsilon) {
        axis = fallbackTensorAxis(tensor);
    }
    axis = normalizedOrZero(axis);
    if (length(axis) <= kEpsilon) {
        return {0.0, 0.0, 0.0};
    }
    const cv::Vec3d normalizedHint = normalizedOrZero(hint);
    if (length(normalizedHint) > kEpsilon) {
        if (axis.dot(normalizedHint) < 0.0) {
            axis *= -1.0;
        }
    } else if (axis[2] < 0.0) {
        axis *= -1.0;
    }
    return axis;
}

} // namespace vc::lasagna
