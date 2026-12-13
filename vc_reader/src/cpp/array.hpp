// C++ read path for one Zarr array: plan, then resolve every chunk through
// the memory cache, the disk layers (in their own formats) and the remote, and
// copy into the caller's output buffers.
#pragma once

#include "chunk_io.hpp"
#include "output.hpp"
#include "sampling_math.hpp"
#include "dense_affine.hpp"
#include "codecs.hpp"
#include "disk_cache.hpp"
#include "http.hpp"
#include "memory_cache.hpp"
#include "channel_policy.hpp"
#include "channel_decode.hpp"
#include "thread_pool.hpp"
#include "write_behind.hpp"
#include "zarr_storage.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <functional>
#include <limits>
#include <cstring>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace vcr {

// Coordinate providers let point arrays and procedural grids share the sampler.
template <class T>
struct PointCoordinates {
    using value_type = T;
    const T* data;
    std::size_t ndim;
    std::int64_t base(std::size_t) const { return 0; }
    const T* operator()(std::size_t p, T*) const { return data + p * ndim; }
    void prefetch(std::size_t p) const {
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(data + p * ndim);
#endif
    }
};

// A regular 3-D output grid in source-array coordinates. No voxel-sized
// coordinate buffer: each point is reconstructed in the chosen scalar type.
template<class Real>
struct BasicAffineCoordinates {
    using value_type = Real;
    std::int64_t base(std::size_t) const { return 0; }
    std::array<std::size_t, 3> shape;
    std::array<Real, 3> origin;
    std::array<Real, 9> axes;  // row major: columns are output-axis steps

    const Real* operator()(std::size_t p, Real* c) const {
        const auto x = p % shape[2];
        p /= shape[2];
        const auto y = p % shape[1], z = p / shape[1];
        for (std::size_t i = 0; i < 3; ++i) {
            if constexpr (std::is_same_v<Real,float>) c[i]=sampling::affine(origin[i],axes.data()+3*i,float(z),float(y),float(x));
            else c[i] = origin[i] + axes[3*i] * z + axes[3*i+1] * y + axes[3*i+2] * x;
        }
        return c;
    }
    void prefetch(std::size_t) const {}
};

using AffineCoordinates = BasicAffineCoordinates<double>;

// Float32 CT paths: global location is integer, arithmetic local.
template<class Coordinates>
struct RebasedCoordinates : Coordinates {
    std::array<std::int64_t, 3> offset{};
    std::int64_t base(std::size_t axis) const { return offset[axis]; }
};
using FloatAffine = RebasedCoordinates<BasicAffineCoordinates<float>>;

// A scalar view of CZYX coordinates. The integer channel never participates in
// interpolation; spatial coordinates retain their original precision/origin.
template<class Coordinates>
struct ChannelCoordinates {
    using value_type = typename Coordinates::value_type;
    static constexpr std::size_t kDimensions = 4;
    const Coordinates& spatial;
    std::int64_t channel;
    std::int64_t base(std::size_t axis) const {
        return axis ? spatial.base(axis - 1) : channel;
    }
    const value_type* operator()(std::size_t p, value_type* out) const {
        value_type scratch[3];
        const auto* xyz = spatial(p, scratch);
        out[0] = std::is_integral_v<value_type> ? value_type(channel) : value_type(0);
        std::copy_n(xyz, 3, out + 1);
        return out;
    }
    void prefetch(std::size_t p) const { spatial.prefetch(p); }
};

// An integer origin for (n, 3) points to be sampled in local float32 coordinates: the
// floor of their low corner. nullopt when they span too far for that to keep local
// rounding below 1/4096 voxel, independent of point order. Non-finite points do not count.
template <class T>
std::optional<std::array<std::int64_t, 3>> pointOrigin(const T* points, std::size_t n)
{
    T low[3] = {INFINITY, INFINITY, INFINITY}, high[3] = {-INFINITY, -INFINITY, -INFINITY};
    for (std::size_t i = 0; i < n; ++i, points += 3) {
        if (!std::isfinite(points[0]) || !std::isfinite(points[1]) || !std::isfinite(points[2]))
            continue;
        for (int a = 0; a < 3; ++a) {
            low[a] = std::min(low[a], points[a]);
            high[a] = std::max(high[a], points[a]);
        }
    }
    std::array<std::int64_t, 3> base{0, 0, 0};
    if (std::isfinite(low[0]))
        for (int a = 0; a < 3; ++a) {
            base[a] = static_cast<std::int64_t>(std::clamp(std::floor(double(low[a])), 0., double(1LL << 30)));
            if (double(low[a]) - base[a] < -4096 || double(high[a]) - base[a] > 4096)
                return std::nullopt;
        }
    return base;
}

// Points as float32 relative to an integer origin, the form the float32 CT paths take.
// `dispersed`: they span too far to share one (see pointOrigin), and `local` is empty:
// sample their own coordinates in float64. A given origin is used as it is.
struct LocalPoints {
    std::vector<float> local;
    std::array<std::int64_t, 3> base{0, 0, 0};
    bool dispersed = false;
};
inline std::array<std::int64_t, 3> checkedCoordinateOrigin(const Index& origin)
{
    if (origin.size() != 3)
        throw std::invalid_argument("coordinate_origin must have three integers in [0, 2**30]");
    for (const auto v : origin)
        if (v < 0 || v > (1LL << 30))
            throw std::invalid_argument("coordinate_origin must have three integers in [0, 2**30]");
    return {origin[0], origin[1], origin[2]};
}
template <class T>
LocalPoints localPoints(const T* points, std::size_t n, const std::optional<Index>& origin = std::nullopt)
{
    LocalPoints out;
    if (origin) {
        out.base = checkedCoordinateOrigin(*origin);
        out.local.resize(3 * n);
        for (std::size_t i = 0; i < 3 * n; ++i)
            out.local[i] = static_cast<float>(points[i]);
        return out;
    }
    const auto base = pointOrigin(points, n);
    if (!base) {
        out.dispersed = true;
        return out;
    }
    out.base = *base;
    out.local.resize(3 * n);
    for (std::size_t i = 0; i < 3 * n; ++i)
        out.local[i] = static_cast<float>(points[i] - static_cast<T>(out.base[i % 3]));
    return out;
}

// A crop shape the float32 CT paths accept.
inline std::array<std::int64_t, 3> checkedCropShape(const Index& shape)
{
    std::int64_t count = 1;
    bool ok = shape.size() == 3;
    if (ok)
        for (const auto n : shape) {
            ok &= n >= 0 && n <= (1LL << 24);
            if (ok && n && count > std::numeric_limits<std::int64_t>::max() / 4 / n)
                ok = false;
            else if (ok)
                count *= n;
        }
    if (!ok)
        throw std::invalid_argument("shape must have three nonnegative dimensions <= 2**24");
    return {shape[0], shape[1], shape[2]};
}

// An oriented crop's first sample as float32 relative to an integer origin: the floor of
// the sample (clamped to the volume's range), or the given origin.
struct LocalOrigin {
    std::array<std::int64_t, 3> base{0, 0, 0};
    std::array<float, 3> origin{0, 0, 0};
};
template <class T>
LocalOrigin localOrigin(const T* origin, const std::optional<Index>& coordinateOrigin = std::nullopt)
{
    LocalOrigin out;
    for (int a = 0; a < 3; ++a)
        if (!std::isfinite(origin[a]))
            throw std::invalid_argument("origin and axes must be finite with shapes (3,) and (3, 3)");
    if (coordinateOrigin) {
        out.base = checkedCoordinateOrigin(*coordinateOrigin);
        for (int a = 0; a < 3; ++a)
            out.origin[a] = static_cast<float>(origin[a]);
    } else {
        for (int a = 0; a < 3; ++a) {
            out.base[a] = static_cast<std::int64_t>(std::clamp(std::floor(double(origin[a])), 0., double(1LL << 30)));
            out.origin[a] = static_cast<float>(origin[a] - static_cast<T>(out.base[a]));
        }
    }
    for (const float v : out.origin)
        if (!std::isfinite(v))
            throw std::invalid_argument("origin overflows float32");
    return out;
}

// Linear chunk index -> dense id, for grouping point reads by chunk (open addressing).
class ChunkIds {
public:
    // The id of `key` (>= 0); if absent, inserts it with id `fresh` and returns that.
    std::uint32_t find_or_insert(std::int64_t key, std::uint32_t fresh)
    {
        if (2 * (size_ + 1) > keys_.size())
            grow();
        const std::size_t mask = keys_.size() - 1;
        for (std::size_t i = slot(key);; i = (i + 1) & mask) {
            if (keys_[i] == key)
                return ids_[i];
            if (keys_[i] == kEmpty) {
                keys_[i] = key;
                ids_[i] = fresh;
                ++size_;
                return fresh;
            }
        }
    }

private:
    static constexpr std::int64_t kEmpty = -1;

    std::size_t slot(std::int64_t key) const
    {
        return static_cast<std::size_t>((static_cast<std::uint64_t>(key) * 0x9E3779B97F4A7C15ull) >> shift_);
    }

    void grow()
    {
        std::vector<std::int64_t> keys = std::move(keys_);
        std::vector<std::uint32_t> ids = std::move(ids_);
        const std::size_t capacity = std::max<std::size_t>(64, 2 * keys.size());
        keys_.assign(capacity, kEmpty);
        ids_.assign(capacity, 0);
        shift_ = 64 - std::countr_zero(capacity);
        const std::size_t mask = capacity - 1;
        for (std::size_t j = 0; j < keys.size(); ++j) {
            if (keys[j] == kEmpty)
                continue;
            std::size_t i = slot(keys[j]);
            while (keys_[i] != kEmpty)
                i = (i + 1) & mask;
            keys_[i] = keys[j];
            ids_[i] = ids[j];
        }
    }

    std::vector<std::int64_t> keys_;
    std::vector<std::uint32_t> ids_;
    std::size_t size_ = 0;
    int shift_ = 64;
};

// One directory holding chunk files of the array, in one format.
struct LayerSpec {
    // "array": the array itself (a local store; an absent chunk is not stored).
    // "decoded": vc_reader / vesuvius decoded cache (<key>.missing markers).
    std::string kind;
    std::string root;
    std::string codec;       // how this layer stores chunks: "" (raw), "blosc", "vc-delta3d"
    bool allow_lossy = false;
};

// Fills `out` (one decoded chunk, C order, padding included at the array edge)
// with the chunk at a chunk-grid index; returns false when the whole chunk is the
// fill value. Called concurrently for distinct chunks, at most once per chunk at a time.
using ChunkCompute = std::function<bool(const Index& chunk, std::uint8_t* out)>;

struct ArraySpec {
    Index shape, chunks;
    std::size_t itemsize = 1;
    std::vector<std::uint8_t> fill;  // one element's bytes
    std::string separator = ".";
    std::string identity;            // memory-cache namespace
    std::string channel_identity;    // source identity, independent of cache encoding/quality
    std::vector<LayerSpec> layers;
    int write_layer = -1;            // index into layers, or -1
    std::string remote_url;          // "" for a purely local array
    std::shared_ptr<ActivityMeter> activity;  // reports this array's reads (vc_reader/activity.hpp); may be null
    std::string remote_codec;
    std::string source_root, source_prefix;  // v3 physical objects; cache keys stay logical
    Index shard_chunks;
    bool shard_index_end = true, shard_index_crc = false;
    bool offline = false;            // never fetch: a chunk in no layer raises CacheMiss
    // Offline: a chunk in no layer reads as fill instead, is remembered as absent in the
    // memory cache, and is recorded (Array::offline_misses), so a caller can complete a
    // read and learn every chunk the caches lacked.
    bool offline_fill = false;
    std::string read_mode = "slab";  // raw local chunks: "slab" (pread rows) or "mmap"
    bool hint = false;               // queue readahead for every piece before reading
    std::size_t threads = 16;
    std::size_t writer_threads = 4;                    // background disk-cache writes
    std::size_t max_pending_write_bytes = 1ull << 30;  // beyond this much unwritten data, writes are dropped
    std::shared_ptr<DiskCache> disk_cache;
    HttpOptions http;
    ChunkCompute compute;            // the chunk source of a computed array (no remote or store)
    // Every read runs on its calling thread alone (threads must be 0) and fetches or
    // computes a missing chunk itself, never waiting for another read of the same
    // chunk: for sources bound to the reader's thread.
    bool caller_thread_only = false;
};

struct Stats {
    std::atomic<std::uint64_t> channel_read_bytes{0}, channel_decoded_bytes{0};
    std::atomic<std::uint64_t> memory_hits{0}, pending_hits{0}, disk_hits{0}, remote_fetches{0},
        remote_missing{0}, remote_bytes{0}, write_errors{0}, computed{0},
        corrupt{0},          // chunks that did not decode (skipped; see Array::last_corrupt_chunk)
        offline_misses{0},   // distinct chunks an offline_fill array read as fill (in no layer)
        dropped_writes{0};   // cache writes skipped because the write queue was over budget
};

class Array {
public:
    Array(ArraySpec spec, std::shared_ptr<MemoryCache> cache)
        : spec_(std::move(spec)), cache_(std::move(cache)), pool_(sharedPool(spec_.threads)), maps_(8192),
          channel_policy_(ChannelPolicy::for_array(spec_.channel_identity.empty() ? spec_.identity : spec_.channel_identity))
    {
        const std::size_t nd = spec_.shape.size();
        if (nd == 0 || spec_.chunks.size() != nd)
            throw std::invalid_argument("shape and chunks must have the same, nonzero rank");
        if (spec_.fill.size() != spec_.itemsize)
            throw std::invalid_argument("fill must be one element");
        chunk_strides_ = c_strides(spec_.chunks, spec_.itemsize);
        chunk_bytes_ = static_cast<std::size_t>(chunk_strides_[0] * spec_.chunks[0]);
        grid_.resize(nd);
        chunk_shift_.resize(nd, -1);
        for (std::size_t i = 0; i < nd; ++i) {
            grid_[i] = (spec_.shape[i] + spec_.chunks[i] - 1) / spec_.chunks[i];
            const auto c = static_cast<std::uint64_t>(spec_.chunks[i]);
            if (std::has_single_bit(c))
                chunk_shift_[i] = std::countr_zero(c);
        }
        for (auto& l : spec_.layers)
            codecs_.push_back(parse_chunk_codec(l.codec));
        remote_codec_ = parse_chunk_codec(spec_.remote_codec);
        if (!spec_.remote_url.empty() && !spec_.offline)
            http_ = httpClient(spec_.http);
        if (!spec_.source_root.empty() && !spec_.offline)
            source_ = std::make_unique<ZarrStorage>(spec_.source_root, spec_.source_prefix, spec_.separator,
                spec_.shard_chunks, spec_.shard_index_end, spec_.shard_index_crc, chunk_bytes_, http_.get(),
                stats_.remote_fetches, stats_.remote_bytes, spec_.activity.get());
        if (spec_.compute && (!spec_.remote_url.empty() || !spec_.source_root.empty()))
            throw std::invalid_argument("a computed array has no remote or stored source");
        if (spec_.caller_thread_only && spec_.threads != 0)
            throw std::invalid_argument("a caller-thread-only array has no workers");
        if (spec_.write_layer >= 0 && codecs_.at(spec_.write_layer) == Codec::Delta3d && nd != 3)
            throw std::invalid_argument("Delta3D caches hold 3-D chunks only");
        if (spec_.write_layer >= 0)
            writes_ = std::make_unique<WriteBehind>(spec_.writer_threads, spec_.max_pending_write_bytes);
    }

    // Waits for every queued disk-cache write.
    std::size_t threads() const { return spec_.threads; }

    void flush()
    {
        if (writes_)
            writes_->flush();
    }

    std::size_t pending_writes() { return writes_ ? writes_->outstanding() : 0; }

    // While one is alive, a full write queue makes reads wait instead of dropping
    // the cache write: for callers (prefill) whose point is the chunks on disk.
    class KeepWrites {
    public:
        explicit KeepWrites(Array& array) : array_(array) { ++array_.keep_writes_; }
        ~KeepWrites() { --array_.keep_writes_; }
        KeepWrites(const KeepWrites&) = delete;
        KeepWrites& operator=(const KeepWrites&) = delete;

    private:
        Array& array_;
    };
    std::size_t ndim() const noexcept { return spec_.shape.size(); }
    const ArraySpec& spec() const noexcept { return spec_; }
    const std::shared_ptr<MemoryCache>& memory_cache() const noexcept { return cache_; }
    // Leading axis contains channels; requests accumulate across all live readers
    // with this array identity. Ordinary readers keep whole-chunk behavior until
    // one caller opts in. No encoded cache or second decoded budget is created.
    void request_channel_cache(const Index& channels)
    {
        if (ndim() < 2) throw std::invalid_argument("channel caching requires a leading channel axis");
        std::lock_guard lock(channel_policy_->mutex);
        for (auto c : channels)
            if (c < 0 || c >= spec_.shape[0]) throw std::out_of_range("cache channel outside array");
        const auto previous_count=channel_policy_->relevant.size();
        channel_policy_->relevant.insert(channels.begin(), channels.end());
        if (previous_count==channel_policy_->relevant.size() &&
            channel_policy_->enabled.load(std::memory_order_relaxed)) return;
        auto registration=std::make_unique<const ChannelPolicy::Channels>(
            channel_policy_->relevant.begin(),channel_policy_->relevant.end());
        const auto* published=registration.get();
        channel_policy_->registrations.push_back(std::move(registration));
        channel_policy_->registration.store(published,std::memory_order_release);
        channel_policy_->enabled.store(true, std::memory_order_release);
    }
    bool channel_cache_enabled() const noexcept { return channel_policy_->enabled.load(std::memory_order_acquire); }
    Index cache_channels() const
    {
        const auto* registration=channel_policy_->registration.load(std::memory_order_acquire);
        return registration ? *registration : Index{};
    }
    void parallel_for(std::size_t n, const std::function<void(std::size_t)>& fn) { pool_->parallel_for(n,fn); }
    std::size_t itemsize() const noexcept { return spec_.itemsize; }

    enum class Bounds { Fill, Strict };

    // Reads every region into its C-order output buffer: element t of region r on axis i
    // is source index starts[r][i] + t * steps[r][i] (steps: empty, or one positive step
    // per axis for each region; unit steps otherwise). Only chunks holding a sampled
    // index are read. Parts outside the array, and chunks that are not stored, read as
    // fill. A null output only brings the region's chunks into the caches (nothing is copied).
    // `stream`: raw local chunks missing from the memory cache are copied straight
    // into the outputs without being read whole and inserted (callers with their
    // own cache, e.g. the CUDA reader). Memory-cache hits are still used.
    // `cancel`: once set, no further chunk is started and the read throws Cancelled
    // (chunks already started finish; outputs are then partly written). `complete`,
    // when given, is set per region before returning or throwing: 1 when the region's
    // output was written in full (always 1 for regions with a null output).
    void read_many(const std::vector<Index>& starts, const std::vector<Index>& sizes,
                   const std::vector<std::uint8_t*>& outs, const BoxOutput* output = nullptr,
                   bool stream = false, const std::atomic<bool>* cancel = nullptr,
                   std::vector<std::uint8_t>* complete = nullptr, const std::vector<Index>& steps = {})
    {
        read_many(starts, sizes, outs, Bounds::Fill, output, stream, cancel, complete, steps);
    }

    // Strict reads reject nonempty regions outside the array before touching
    // any output. Missing chunks still read as fill. Empty regions are no-ops.
    void read_many(const std::vector<Index>& starts, const std::vector<Index>& sizes,
                   const std::vector<std::uint8_t*>& outs, Bounds bounds,
                   const BoxOutput* output = nullptr, bool stream = false,
                   const std::atomic<bool>* cancel = nullptr, std::vector<std::uint8_t>* complete = nullptr,
                   const std::vector<Index>& steps = {})
    {
        const std::size_t nd = spec_.shape.size();
        if (starts.size() != sizes.size() || starts.size() != outs.size())
            throw std::invalid_argument("region starts, sizes and outputs must have equal counts");
        if (!steps.empty() && steps.size() != starts.size())
            throw std::invalid_argument("steps must be empty or match the regions");
        if (bounds == Bounds::Strict) {
            for (std::size_t r = 0; r < starts.size(); ++r) {
                const auto& start = starts[r];
                const auto& size = sizes[r];
                if (std::find(size.begin(), size.end(), 0) != size.end())
                    continue;
                if (start.size() != nd || size.size() != nd)
                    throw std::invalid_argument("region rank does not match the array");
                for (std::size_t i = 0; i < nd; ++i) {
                    // Invalid steps are rejected below; check them here as unit steps.
                    const std::int64_t st = steps.empty() || steps[r].size() != nd || steps[r][i] <= 0 ? 1 : steps[r][i];
                    if (start[i] < 0 || size[i] < 0 || start[i] >= spec_.shape[i] ||
                        size[i] - 1 > (spec_.shape[i] - 1 - start[i]) / st)
                        throw std::out_of_range("region outside the array: " + spec_.identity);
                }
            }
        }
        std::vector<Index> out_strides(starts.size());
        std::map<std::int64_t, std::size_t> slot;  // linear chunk index -> work item (ordered: locality)
        std::vector<Work> work;
        // Per axis: the chunks holding sampled indices, the first output index each supplies,
        // how many, and the first sampled index inside the chunk.
        struct Span { std::int64_t chunk, t0, count, src_lo; };
        std::vector<std::vector<Span>> spans(nd);
        for (std::size_t r = 0; r < starts.size(); ++r) {
            const Index& start = starts[r];
            const Index& size = sizes[r];
            if (bounds == Bounds::Strict && std::find(size.begin(), size.end(), 0) != size.end())
                continue;
            if (start.size() != nd || size.size() != nd)
                throw std::invalid_argument("region rank does not match the array");
            const Index step = steps.empty() ? Index(nd, 1) : steps[r];
            if (step.size() != nd || std::any_of(step.begin(), step.end(), [](std::int64_t v) { return v <= 0; }))
                throw std::invalid_argument("steps must hold one positive step per axis");
            const bool unit = std::all_of(step.begin(), step.end(), [](std::int64_t v) { return v == 1; });
            out_strides[r] = c_strides(size, output ? output->itemsize : spec_.itemsize);
            if (std::any_of(size.begin(), size.end(), [](std::int64_t n) { return n <= 0; }))
                continue;  // nothing to read or fill
            bool empty = false, clipped = false;
            for (std::size_t i = 0; i < nd && !empty; ++i) {
                // Output indices t whose source index lies inside the array.
                const std::int64_t s0 = start[i], st = step[i], n = spec_.shape[i];
                std::int64_t t_lo = s0 >= 0 ? 0 : (-s0 + st - 1) / st;
                std::int64_t t_hi = s0 > n - 1 ? -1 : std::min(size[i] - 1, (n - 1 - s0) / st);
                empty |= t_hi < t_lo;
                clipped |= t_lo != 0 || t_hi != size[i] - 1;
                spans[i].clear();
                for (std::int64_t t = t_lo; t <= t_hi;) {
                    const std::int64_t v = s0 + t * st, c = v / spec_.chunks[i], base = c * spec_.chunks[i];
                    const std::int64_t t_end = std::min(t_hi, (base + spec_.chunks[i] - 1 - s0) / st);
                    spans[i].push_back(Span{c, t, t_end - t + 1, v - base});
                    t = t_end + 1;
                }
            }
            if ((empty || clipped) && outs[r])  // outside the array reads as fill; the inside is overwritten below
                fill_box(outs[r], out_strides[r], size, output ? output->fill : spec_.fill);
            if (empty)
                continue;
            std::vector<std::size_t> k(nd, 0);
            for (;;) {
                std::int64_t linear = 0;
                Piece p;
                p.region = r;
                p.src_lo.resize(nd);
                p.extent.resize(nd);
                if (!unit)
                    p.step = step;
                Index dst_lo(nd), idx(nd);
                for (std::size_t i = 0; i < nd; ++i) {
                    const Span& sp = spans[i][k[i]];
                    idx[i] = sp.chunk;
                    linear = linear * grid_[i] + sp.chunk;
                    p.src_lo[i] = sp.src_lo;
                    p.extent[i] = sp.count;
                    dst_lo[i] = sp.t0;
                }
                auto [it, fresh] = slot.emplace(linear, work.size());
                if (fresh)
                    work.push_back(Work{idx, {}, {}});
                if (outs[r]) {
                    p.dst = outs[r] + offset_of(dst_lo, out_strides[r]);
                    work[it->second].pieces.push_back(std::move(p));
                }
                std::size_t ax = nd;
                while (ax-- > 0) {
                    if (++k[ax] < spans[ax].size())
                        break;
                    k[ax] = 0;
                }
                if (ax == static_cast<std::size_t>(-1))
                    break;
            }
        }
        std::vector<Work> ordered;  // chunk order: locality
        ordered.reserve(work.size());
        for (auto& [linear, i] : slot)
            ordered.push_back(std::move(work[i]));
        if (complete)
            complete->assign(starts.size(), 1);
        std::vector<std::uint8_t> resolved;
        try {
            run(ordered, out_strides, nullptr, output, stream, cancel, complete ? &resolved : nullptr);
        } catch (const Cancelled&) {
            for (std::size_t w = 0; complete && w < ordered.size(); ++w)
                if (!resolved[w])
                    for (const auto& piece : ordered[w].pieces)
                        (*complete)[piece.region] = 0;
            throw;
        }
    }

    void read_many_float(const std::vector<Index>& starts, const std::vector<Index>& sizes,
                         const std::vector<std::uint8_t*>& outs, const ElementType& type, bool out64,
                         const std::vector<Index>& steps = {})
    {
        auto output = out64 ? BoxOutput::make<double>(type, spec_.fill) : BoxOutput::make<float>(type, spec_.fill);
        read_many(starts, sizes, outs, Bounds::Fill, &output, false, nullptr, nullptr, steps);
    }

    // Reads the elements at `n` points into `out` (one element each, in order).
    // `coords` holds each point's indices, C order. Points outside the array read as fill.
    void read_points(const std::int64_t* coords, std::size_t n, std::uint8_t* out)
    {
        if (ndim() == 3)
            read_points_as<3>(PointCoordinates{coords, ndim()}, n, out);
        else
            read_points_as<0>(PointCoordinates{coords, ndim()}, n, out);
    }

    // Element nearest to each real-valued point (voxel i at coordinate i, ties up),
    // written as stored. Points outside the array, and non-finite ones, read as fill.
    void sample_nearest(const double* coords, std::size_t n, std::uint8_t* out)
    {
        if (ndim() == 3)
            read_points_as<3>(PointCoordinates{coords, ndim()}, n, out);
        else
            read_points_as<0>(PointCoordinates{coords, ndim()}, n, out);
    }

    // N-linear interpolation at real-valued points (voxel i at coordinate i): the weighted
    // sum of the 2^k neighbouring elements, k being the axes on which the point is not
    // on the grid. Neighbours outside the array read as fill. Non-finite points give NaN.
    // Computed in double; `out` holds float (out64 false) or double values.
    void sample_linear(const double* coords, std::size_t n, const ElementType& type, bool out64, void* out)
    {
        sample_linear_coordinates(PointCoordinates{coords, ndim()}, n, type, out64, out);
    }

    // sample_nearest and sample_linear from the caches alone: the memory cache, queued
    // cache writes and the disk caches (decoded, VC3D mirror and Delta3D layers), never
    // the array's source (a remote fetch, a read of its own local store, a computation),
    // so they never wait on the network or on the store's filesystem. A point that needs
    // a chunk only the source can supply gets missing[p] = 1 and its output is left as it
    // was; every other point is sampled as by the blocking call, with missing[p] = 0
    // (points outside the array read as fill without any chunk).
    void sample_nearest_cached(const double* coords, std::size_t n, std::uint8_t* out, std::uint8_t* missing)
    {
        if (ndim() == 3)
            read_points_as<3>(PointCoordinates{coords, ndim()}, n, out, missing);
        else
            read_points_as<0>(PointCoordinates{coords, ndim()}, n, out, missing);
    }

    void sample_linear_cached(const double* coords, std::size_t n, const ElementType& type, bool out64, void* out,
                              std::uint8_t* missing)
    {
        sample_linear_coordinates(PointCoordinates{coords, ndim()}, n, type, out64, out, missing);
    }

    // sample_nearest for any coordinate provider (see PointCoordinates); with `missing`,
    // from the caches alone like sample_nearest_cached.
    template <class Coordinates>
    void sample_nearest_coordinates(const Coordinates& coords, std::size_t n, std::uint8_t* out,
                                    std::uint8_t* missing = nullptr)
    {
        if constexpr (requires { Coordinates::kDimensions; }) {
            if (ndim() != Coordinates::kDimensions)
                throw std::invalid_argument("coordinate provider rank does not match array");
            read_points_as<Coordinates::kDimensions>(coords, n, out, missing);
        } else if (ndim() == 3)
            read_points_as<3>(coords, n, out, missing);
        else
            read_points_as<0>(coords, n, out, missing);
    }

    void read_affine(const AffineCoordinates& grid, std::size_t n, int order,
                     const ElementType& type, bool out64, std::uint8_t* out,
                     bool float_output = false)
    {
        if (ndim() != 3)
            throw std::invalid_argument("affine reads require a 3-D source array");
        const bool same_float = type.kind == 'f' && !type.swap && type.itemsize == (out64 ? 8 : 4);
        if (order == 0 && float_output && !same_float) {
            if (n > std::numeric_limits<std::size_t>::max() / spec_.itemsize)
                throw std::invalid_argument("nearest crop is too large");
            std::vector<std::uint8_t> raw(n * spec_.itemsize);
            read_points_as<3>(grid, n, raw.data());
            auto convert = out64 ? BoxOutput::make<double>(type, spec_.fill) : BoxOutput::make<float>(type, spec_.fill);
            if (n) convert.copy(raw.data(), {static_cast<std::int64_t>(spec_.itemsize)}, out,
                                {static_cast<std::int64_t>(convert.itemsize)}, {static_cast<std::int64_t>(n)});
        } else if (order == 0) {
            read_points_as<3>(grid, n, out);
        } else {
            sample_linear_coordinates(grid, n, type, out64, out);
        }
    }

    template <class Coordinates>
    void sample_linear_coordinates(const Coordinates& coords, std::size_t n, const ElementType& type,
                                   bool out64, void* out, std::uint8_t* missing = nullptr)
    {
        if (spec_.shape.size() > kMaxSampleDims)
            throw std::invalid_argument("sample() supports at most 16 dimensions");
        // The element loads, chosen once: native-order numbers inline, the rest through `type`.
        const auto dispatch = [&](auto load) {
            if constexpr (requires { Coordinates::kDimensions; }) {
                if (ndim() != Coordinates::kDimensions)
                    throw std::invalid_argument("coordinate provider rank does not match array");
                sample_linear_as<Coordinates::kDimensions>(coords, n, type, out64, out, load, missing);
            } else if (ndim() == 3)
                sample_linear_as<3>(coords, n, type, out64, out, load, missing);
            else
                sample_linear_as<0>(coords, n, type, out64, out, load, missing);
        };
        type.visit_load([&](auto load) {
            dispatch([load](const std::uint8_t* p) { return static_cast<double>(load(p)); });
        });
    }

    // A policy supplies its scalar arithmetic type, component offsets, cell
    // axes, interpolation and final store. It runs in the same chunk traversal
    // as sample_linear: direct from resident chunks, scratch only for splits.
    template <class Coordinates, class Policy>
    void sample_interpolated_coordinates(const Coordinates& coords, std::size_t n,
        const ElementType& type, const Policy& policy, std::uint8_t* missing = nullptr)
    {
        diagnostics::Scope planning(diagnostics::Planning);
        static_assert(Policy::custom && Policy::components>0);
        if (ndim()>kMaxSampleDims) throw std::invalid_argument("sample() supports at most 16 dimensions");
        for(std::size_t c=0;c<Policy::components;++c)
            for(std::size_t a=0;a<ndim();++a)
                if(policy.offset(c,a)<0 || policy.offset(c,a)>=spec_.shape[a])
                    throw std::invalid_argument("interpolation component offset outside array");
        type.visit_load([&](auto load) {
            const auto scalar=[load](const std::uint8_t* p){return static_cast<typename Policy::real_type>(load(p));};
            if constexpr(requires {Coordinates::kDimensions;}) {
                if(ndim()!=Coordinates::kDimensions)throw std::invalid_argument("coordinate provider rank does not match array");
                sample_linear_as<Coordinates::kDimensions>(coords,n,type,false,nullptr,scalar,missing,policy);
            } else sample_linear_as<0>(coords,n,type,false,nullptr,scalar,missing,policy);
        });
    }

    // Float32 uint8 CT entry: select a dense workspace only when its volume is
    // bounded relative to the requested samples; otherwise plan direct chunks.
    template<class Coordinates>
    void sample_u8_float32(const Coordinates& coords, std::size_t n, int order, void* out,
                          std::optional<std::int64_t> channel = std::nullopt) {
        if (ndim() != (channel ? 4 : 3) || spec_.itemsize != 1 ||
            (channel && (*channel < 0 || *channel >= spec_.shape[0])))
            throw std::invalid_argument("float32 sampling requires uint8 ZYX or a valid CZYX channel");
        if (channel) {
            const ChannelCoordinates selected{coords, *channel};
            if (order == 0) read_points_as<4>(selected,n,static_cast<std::uint8_t*>(out));
            else if (order == 1)
                sample_linear_as<4>(selected,n,ElementType{'u',1,false},false,out,
                                   [](const std::uint8_t* at) { return float(*at); });
            else throw std::invalid_argument("order must be 0 or 1");
            return;
        }
        if (order == 0) read_points_as<3>(coords,n,static_cast<std::uint8_t*>(out));
        else if (order == 1) {
            if constexpr (std::is_same_v<Coordinates,FloatAffine>) {
                sampling::DenseAffineBlock block;
                if (block.plan(coords,n)) {
                    std::vector<std::uint8_t> raw(block.count);
                    bool resident=true;
                    try {
                        read_many({Index(block.start.begin(),block.start.end())},
                                  {Index(block.size.begin(),block.size.end())},{raw.data()});
                    } catch (const CacheMiss&) {
                        // An offline cache may contain the sampled chunks but
                        // not every chunk in the enclosing box.
                        resident=false;
                    }
                    if (resident) {
                        block.sample(coords,raw.data(),static_cast<float*>(out),
                            [&](std::size_t count,const auto& fn) {
                                if (pool_->size()==1) for (std::size_t z=0;z<count;++z) fn(z);
                                else pool_->parallel_for(count,fn);
                            });
                        return;
                    }
                }
            }
            sample_linear_as<3>(coords,n,ElementType{'u',1,false},false,out,
                               [](const std::uint8_t* at) { return float(*at); });
        }
        else throw std::invalid_argument("order must be 0 or 1");
    }

    // The chunk at a chunk-grid index, decoded: nullptr when it is not stored (it
    // reads as fill). Consults the memory cache, queued cache writes, the disk layers
    // and the remote like region reads, and caches what it fetches. Offline arrays
    // raise CacheMiss for a chunk in no layer.
    ChunkPtr chunk(const Index& idx)
    {
        check_chunk_index(idx);
        if(channel_policy_->enabled.load(std::memory_order_acquire))
            return selected_span(idx,all_channels(),false).second;
        return full_span(idx,false).second;
    }

    // Copy a full decoded chunk, including stored padding at the array edge, or
    // materialize fill when absent. The destination must hold exactly one chunk.
    // Returns whether the chunk was stored. Like chunk(), uses configured caches.
    bool read_chunk(const Index& idx, std::uint8_t* out, std::size_t size)
    {
        if (size != chunk_bytes_)
            throw std::invalid_argument("destination size does not match the chunk");
        const auto data = chunk(idx);
        if (data)
            std::memcpy(out, data->data(), size);
        else
            fill_elements(out, size / spec_.itemsize, spec_.fill);
        return bool(data);
    }

    // The chunk at a chunk-grid index from the caches alone: the memory cache, queued
    // cache writes and the disk caches, never the array's source (its remote, its own
    // local store, a computation), so it never waits on the network or the store's
    // filesystem. (true, chunk or nullptr when it is not stored) when a cache holds it,
    // (false, nullptr) when only the source can supply it. A chunk read from a disk
    // cache enters the memory cache.
    std::pair<bool, ChunkPtr> cached_chunk(const Index& idx)
    {
        check_chunk_index(idx);
        if(channel_policy_->enabled.load(std::memory_order_acquire))
            return selected_span(idx,all_channels(),true);
        return full_span(idx,true);
    }

    // Whether fetching chunks may touch the network (a remote source that is not offline).
    bool remote() const noexcept { return http_ != nullptr; }
    const Index& chunk_grid() const noexcept { return grid_; }
    std::size_t chunk_bytes() const noexcept { return chunk_bytes_; }

    const Stats& stats() const noexcept { return stats_; }
    std::size_t shard_index_bytes() const noexcept { return source_ ? source_->live_index_bytes() : 0; }
    std::size_t peak_shard_index_bytes() const noexcept { return source_ ? source_->peak_index_bytes() : 0; }
    // offline_fill: the chunk-grid indices read as fill because no layer held them,
    // sorted, each once.
    std::vector<Index> offline_misses() const
    {
        std::lock_guard lock(miss_mutex_);
        return {misses_.begin(), misses_.end()};
    }
    std::string last_write_error()
    {
        std::lock_guard lock(error_mutex_);
        return last_write_error_;
    }
    // A corrupt chunk (wrong size, undecodable) is skipped: a disk cache's copy is
    // ignored and the next layer or the source is read; the source's own reads as not
    // stored (fill). Each is counted in Stats::corrupt; this is the latest one's error.
    std::string last_corrupt_chunk()
    {
        std::lock_guard lock(error_mutex_);
        return last_corrupt_;
    }

private:
    static constexpr std::size_t kPointBatch = std::size_t{1} << 20;  // points per plan: bounds its memory
    static constexpr std::size_t kPlanGrain = std::size_t{1} << 14;   // points per planning segment, at least
    static constexpr std::size_t kMaxSampleDims = 16;
    // Tags of sample_linear's neighbour reads for points whose neighbours span chunks:
    // the flag, the planning segment, and the neighbour's slot within that segment.
    static constexpr std::uint64_t kSplit = std::uint64_t{1} << 63;
    static constexpr int kSegmentShift = 40;
    static constexpr std::uint64_t kSlotMask = (std::uint64_t{1} << kSegmentShift) - 1;

    struct Piece {
        std::size_t region = 0;
        Index src_lo, extent;
        Index step;  // source step per axis; empty: unit steps
        std::uint8_t* dst = nullptr;
    };
    // Built in place, field by field: a temporary copied into a vector costs store-forwarding
    // stalls, and resizing a vector of these leaves them uninitialized.
    struct Point {
        std::int64_t src;   // byte offset in the chunk
        std::uint64_t tag;  // which output the element is for: the PointOp's business
        Point() {}
    };
    // Consecutive points [first, first + count) that one chunk answers alone (see plan_points).
    struct Run {
        std::uint64_t first, count;
        std::int64_t lo, hi;  // the lowest and highest byte offset in the chunk the points read from
    };
    // Points per run: shorter runs are planned as single points (recomputing a point costs
    // more than reading its planned offset); longer ones are cut, so runs can be shared out.
    static constexpr std::uint64_t kRunMin = 8, kRunMax = std::uint64_t{1} << 12;

    // Everything one chunk supplies: boxes (read_many) or single elements (point reads).
    struct Work {
        Index idx;
        std::vector<Piece> pieces;
        std::span<const Point> points;
        std::span<const Run> runs;

        bool has_points() const noexcept { return !points.empty() || !runs.empty(); }
    };
    // What a point read does with a chunk's points and runs once the chunk is resolved.
    struct PointOp {
        std::int64_t reach = 0;  // bytes each point reads from its offset on
        // `data` holds the chunk's bytes from byte offset `origin` on.
        std::function<void(const std::uint8_t* data, std::int64_t origin, const Work&)> read;
        // Multi-component policies can address separately cached channel planes
        // without assembling/copying them into a contiguous temporary chunk.
        std::function<void(const std::vector<ChunkPtr>&,const Work&)> read_channels;
        std::function<void(const Work&)> fill;  // the chunk is not stored
        // Set for reads from the caches alone: only the source could supply the chunk.
        std::function<void(const Work&)> miss;
        std::function<void(const Work&, std::set<std::size_t>&)> channels;
    };

    using FlightClaim = SingleFlight<std::shared_ptr<const ChunkLoad>>::Claim;

    // Resolves every chunk in parallel, in the order given. Once `cancel` is set, no
    // further chunk is started and Cancelled is thrown; `resolved` (when given) then
    // marks the chunks resolved before it. A read of several chunks of a remote sharded
    // store reads each shard's payloads from one shard revision. Without `cancel`, its
    // chunks run in groups of ZarrStorage::max_batch_chunks (see run_batched).
    void run(std::vector<Work>& work, const std::vector<Index>& out_strides, const PointOp* op,
             const BoxOutput* output = nullptr, bool stream = false, const std::atomic<bool>* cancel = nullptr,
             std::vector<std::uint8_t>* resolved = nullptr)
    {
        diagnostics::SchedulerStageScope stage(diagnostics::SchedulerStage::Resolve);
        diagnostics::Scope chunkBatch(diagnostics::ChunkBatch);
        const auto cancelled = [cancel] { return cancel && cancel->load(std::memory_order_acquire); };
        if (spec_.hint && (!cache_ || stream))
            pool_->parallel_for(work.size(), [&](std::size_t i) {
                if (!cancelled())
                    hint(work[i]);
            });
        std::optional<ZarrStorage::ReadSession> session;
        if (source_ && source_->is_remote_sharded() &&
            (work.size() > 1 || channel_policy_->enabled.load(std::memory_order_acquire)))
            session.emplace();
        if (session && !cancel && !stream && (!op || !op->miss) && work.size() > 1 && source_->can_batch() &&
            chunk_bytes_ <= ZarrStorage::max_merged_bytes && !spec_.caller_thread_only &&
            !channel_policy_->enabled.load(std::memory_order_acquire)) {
            run_batched(work, out_strides, op, output, *session);
            return;
        }
        ZarrStorage::ReadSession* const read_session = session ? &*session : nullptr;
        if (!cancel) {
            pool_->parallel_for(work.size(), [&](std::size_t i) {
                resolve(work[i], out_strides, op, output, stream, read_session);
            });
            return;
        }
        std::vector<std::uint8_t> local;
        auto& done = resolved ? *resolved : local;
        done.assign(work.size(), 0);
        pool_->parallel_for(work.size(), [&](std::size_t i) {
            if (cancelled())
                return;
            resolve(work[i], out_strides, op, output, stream, read_session);
            done[i] = 1;
        });
        if (std::find(done.begin(), done.end(), 0) != done.end())
            throw Cancelled("read cancelled");
    }

    std::size_t plan_segments(std::size_t n) const
    {
        return std::clamp<std::size_t>(n / kPlanGrain, 1, 4 * (pool_->size() + 1));
    }

    // Point planning only divides nonnegative voxel indices. Common power-of-two
    // chunk sizes need a shift; arbitrary chunk shapes keep exact integer division.
    std::int64_t chunk_index(std::int64_t voxel, std::size_t axis) const
    {
        return chunk_shift_[axis] >= 0 ? voxel >> chunk_shift_[axis] : voxel / spec_.chunks[axis];
    }

    // Groups point reads by chunk. The n points are split into plan_segments(n) contiguous
    // ranges, each planned in order on one thread: locate(segment, p, scratch, emitter) reports
    // what point p reads (scratch: room for nd indices; index: nd indices inside the array):
    //  - emitter.point(index, tag): the point is answered from the chunk holding `index` alone,
    //    and the PointOp can recompute everything it needs from the point's number, `tag`;
    //  - emitter(index, tag): one element the point needs.
    // Consecutive points answered from one chunk become a Run, which stores no per-point data;
    // the other elements become Points (byte offset and tag). Returns one Work per chunk, in
    // chunk order, whose points and runs (in emission order) are stored in `points` and `runs`.
    template <std::size_t N = 0, class Locate>
    std::vector<Work> plan_points(std::size_t n, std::vector<Point>& points, std::vector<Run>& runs, Locate&& locate)
    {
        diagnostics::SchedulerStageScope stage(diagnostics::SchedulerStage::Planning);
        const std::size_t nd = N ? N : spec_.shape.size();
        const std::size_t segs = plan_segments(n);
        struct Entry {
            std::int64_t src;
            std::uint64_t tag;
            std::uint32_t id;
            Entry(std::int64_t src, std::uint64_t tag, std::uint32_t id) : src(src), tag(tag), id(id) {}
        };
        struct RunEntry {
            Run run;
            std::uint32_t id;
            RunEntry(const Run& run, std::uint32_t id) : run(run), id(id) {}
        };
        struct Segment {
            ChunkIds ids;
            std::vector<std::int64_t> linear;  // local id -> linear chunk index
            std::vector<std::size_t> next;     // local id -> element count; later its next slot in `points`
            std::vector<std::size_t> next_run; // local id -> run count; later its next slot in `runs`
            std::vector<Entry> entries;
            std::vector<RunEntry> run_entries;
        };
        struct Emit {
            const Array& a;
            Segment& g;
            std::int64_t last = -1;  // the last chunk looked up, and its local id
            std::uint32_t id = 0;
            Run run{0, 0, 0, 0};  // the open run, of chunk run_id with first element run_base
            std::uint32_t run_id = 0;
            Index run_base;
            std::int64_t run_src[kRunMin];  // the offsets of its first points

            // The local id of the chunk holding `c`; returns c's byte offset in it. base: the
            // chunk's first element, or null.
            std::int64_t find(const std::int64_t* c, std::uint32_t& cid, std::int64_t* base)
            {
                std::int64_t linear = 0, offset = 0;
                for (std::size_t i = 0; i < (N ? N : a.grid_.size()); ++i) {
                    const std::int64_t q = a.chunk_index(c[i], i);
                    const std::int64_t r = c[i] - q * a.spec_.chunks[i];
                    linear = linear * a.grid_[i] + q;
                    offset += r * a.chunk_strides_[i];
                    if (base)
                        base[i] = c[i] - r;
                }
                if (linear != last) {  // runs of points in one chunk skip the lookup
                    last = linear;
                    id = g.ids.find_or_insert(linear, static_cast<std::uint32_t>(g.linear.size()));
                    if (id == g.linear.size()) {
                        g.linear.push_back(linear);
                        g.next.push_back(0);
                        g.next_run.push_back(0);
                    }
                }
                cid = id;
                return offset;
            }
            void element(std::int64_t src, std::uint64_t tag, std::uint32_t cid)
            {
                ++g.next[cid];
                g.entries.emplace_back(src, tag, cid);
            }
            void operator()(const std::int64_t* c, std::uint64_t tag)
            {
                std::uint32_t cid;
                const std::int64_t src = find(c, cid, nullptr);
                element(src, tag, cid);
            }
            void point(const std::int64_t* c, std::uint64_t tag)
            {
                if (run.count && tag == run.first + run.count && run.count < kRunMax) {
                    bool inside = true;  // in the run's chunk: no division or lookup
                    std::int64_t src = 0;
                    for (std::size_t i = 0; i < (N ? N : run_base.size()); ++i) {
                        const std::int64_t d = c[i] - run_base[i];
                        inside &= d >= 0 && d < a.spec_.chunks[i];
                        src += d * a.chunk_strides_[i];
                    }
                    if (inside) {
                        if (run.count < kRunMin)
                            run_src[run.count] = src;
                        ++run.count;
                        run.lo = std::min(run.lo, src);
                        run.hi = std::max(run.hi, src);
                        return;
                    }
                }
                close();
                const std::int64_t src = find(c, run_id, run_base.data());
                run = Run{tag, 1, src, src};
                run_src[0] = src;
            }
            void close()
            {
                if (run.count < kRunMin) {
                    for (std::uint64_t j = 0; j < run.count; ++j)
                        element(run_src[j], run.first + j, run_id);
                } else {
                    ++g.next_run[run_id];
                    g.run_entries.emplace_back(run, run_id);
                }
                run.count = 0;
            }
        };
        std::vector<Segment> seg(segs);
        pool_->parallel_for(segs, [&](std::size_t s) {
            Segment& g = seg[s];
            const std::size_t p0 = n * s / segs, p1 = n * (s + 1) / segs;
            g.entries.reserve(p1 - p0);
            Index scratch(nd);
            Emit emitter{*this, g};
            emitter.run_base.resize(nd);
            for (std::size_t p = p0; p < p1; ++p)
                locate(s, p, scratch.data(), emitter);
            emitter.close();
        });
        // Chunks in order; within a chunk, each segment's elements after the earlier segments'.
        // Every segment's chunks get a dense id (in order of appearance), then their rank.
        ChunkIds all;
        std::vector<std::int64_t> seen;  // dense id -> linear chunk index
        std::vector<std::vector<std::uint32_t>> global(segs);
        for (std::size_t s = 0; s < segs; ++s) {
            const Segment& g = seg[s];
            global[s].resize(g.linear.size());
            for (std::size_t id = 0; id < g.linear.size(); ++id) {
                const auto fresh = static_cast<std::uint32_t>(seen.size());
                global[s][id] = all.find_or_insert(g.linear[id], fresh);
                if (global[s][id] == fresh)
                    seen.push_back(g.linear[id]);
            }
        }
        std::vector<std::uint32_t> order(seen.size()), rank(seen.size());
        std::iota(order.begin(), order.end(), 0u);
        std::sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) { return seen[a] < seen[b]; });
        std::vector<std::int64_t> chunks(seen.size());
        for (std::size_t c = 0; c < order.size(); ++c) {
            chunks[c] = seen[order[c]];
            rank[order[c]] = static_cast<std::uint32_t>(c);
        }
        // Counting sort of the elements and of the runs by chunk.
        std::vector<std::size_t> start(chunks.size() + 1, 0), run_start(chunks.size() + 1, 0);
        for (std::size_t s = 0; s < segs; ++s) {
            const Segment& g = seg[s];
            for (std::size_t id = 0; id < g.linear.size(); ++id) {
                global[s][id] = rank[global[s][id]];
                start[global[s][id] + 1] += g.next[id];
                run_start[global[s][id] + 1] += g.next_run[id];
            }
        }
        for (std::size_t c = 0; c < chunks.size(); ++c) {
            start[c + 1] += start[c];
            run_start[c + 1] += run_start[c];
        }
        std::vector<std::size_t> cursor(start.begin(), start.end() - 1);
        std::vector<std::size_t> run_cursor(run_start.begin(), run_start.end() - 1);
        for (std::size_t s = 0; s < segs; ++s) {
            Segment& g = seg[s];
            for (std::size_t id = 0; id < g.linear.size(); ++id) {
                const std::size_t count = g.next[id], run_count = g.next_run[id];
                g.next[id] = cursor[global[s][id]];
                cursor[global[s][id]] += count;
                g.next_run[id] = run_cursor[global[s][id]];
                run_cursor[global[s][id]] += run_count;
            }
        }
        points.resize(start.back());
        runs.resize(run_start.back());
        pool_->parallel_for(segs, [&](std::size_t s) {
            Segment& g = seg[s];
            for (const Entry& e : g.entries) {
                Point& pt = points[g.next[e.id]++];
                pt.src = e.src;
                pt.tag = e.tag;
            }
            for (const RunEntry& e : g.run_entries)
                runs[g.next_run[e.id]++] = e.run;
        });
        std::vector<Work> work(chunks.size());
        for (std::size_t c = 0; c < chunks.size(); ++c) {
            Work& w = work[c];
            w.idx.resize(nd);
            std::int64_t linear = chunks[c];
            for (std::size_t i = nd; i-- > 0;) {
                w.idx[i] = linear % grid_[i];
                linear /= grid_[i];
            }
            w.points = std::span<const Point>(points.data() + start[c], start[c + 1] - start[c]);
            w.runs = std::span<const Run>(runs.data() + run_start[c], run_start[c + 1] - run_start[c]);
        }
        return work;
    }

    // Runs fn over `pts` in parts, in parallel when there are many (one chunk holding most
    // of a batch's points would otherwise leave the other threads idle).
    template <class Fn>
    void for_points(std::span<const Point> pts, Fn&& fn)
    {
        diagnostics::SchedulerStageScope stage(diagnostics::SchedulerStage::Interpolation);
        const std::size_t parts = pts.size() / kPlanGrain;
        if (parts < 2) {
            fn(pts);
            return;
        }
        pool_->parallel_for(parts, [&](std::size_t i) {
            const std::size_t a = pts.size() * i / parts, b = pts.size() * (i + 1) / parts;
            fn(pts.subspan(a, b - a));
        });
    }

    // for_points for runs: parts of about equal point counts, cut between runs.
    template <class Fn>
    void for_runs(std::span<const Run> runs, Fn&& fn)
    {
        diagnostics::SchedulerStageScope stage(diagnostics::SchedulerStage::Interpolation);
        std::uint64_t total = 0;
        for (const Run& r : runs)
            total += r.count;
        const std::uint64_t parts = total / kPlanGrain;
        if (parts < 2) {
            fn(runs);
            return;
        }
        std::vector<std::size_t> cut{0};
        std::uint64_t sum = 0;
        for (std::size_t i = 0; i + 1 < runs.size(); ++i) {
            sum += runs[i].count;
            if (sum * parts >= total * cut.size())
                cut.push_back(i + 1);
        }
        cut.push_back(runs.size());
        pool_->parallel_for(cut.size() - 1, [&](std::size_t i) { fn(runs.subspan(cut[i], cut[i + 1] - cut[i])); });
    }

    // Byte offset of the element at `idx` in the chunk whose first element is `base`.
    template <std::size_t N = 0>
    std::int64_t offset_in(const std::int64_t* idx, const std::int64_t* base) const
    {
        std::int64_t src = 0;
        for (std::size_t i = 0; i < (N ? N : chunk_strides_.size()); ++i)
            src += (idx[i] - base[i]) * chunk_strides_[i];
        return src;
    }

    Index chunk_base(const Work& w) const
    {
        Index base(w.idx.size());
        for (std::size_t i = 0; i < base.size(); ++i)
            base[i] = w.idx[i] * spec_.chunks[i];
        return base;
    }

    template <std::size_t K>
    static void copy_points(const std::uint8_t* data, std::int64_t origin, std::span<const Point> pts,
                            std::uint8_t* out)
    {
        for (const Point& pt : pts)
            std::memcpy(out + pt.tag * K, data + (pt.src - origin), K);
    }

    // Reads one element per located point into out[tag] (see plan_points for `locate`, which
    // only emits elements here: planning a point costs less than recomputing it).
    template <std::size_t N, class Locate>
    void gather_points(std::size_t n, std::uint8_t* out, std::uint8_t* missing, Locate&& locate)
    {
        std::vector<Point> points;
        std::vector<Run> runs;
        auto work = plan_points<N>(n, points, runs, locate);
        const std::size_t isz = spec_.itemsize;
        PointOp op;
        op.reach = static_cast<std::int64_t>(isz);
        op.read = [&](const std::uint8_t* data, std::int64_t origin, const Work& w) {
            for_points(w.points, [&](std::span<const Point> part) {
                switch (isz) {
                case 1: return copy_points<1>(data, origin, part, out);
                case 2: return copy_points<2>(data, origin, part, out);
                case 4: return copy_points<4>(data, origin, part, out);
                case 8: return copy_points<8>(data, origin, part, out);
                default:
                    for (const Point& pt : part)
                        std::memcpy(out + pt.tag * isz, data + (pt.src - origin), isz);
                }
            });
        };
        op.fill = [&](const Work& w) {
            for (const Point& pt : w.points)
                std::memcpy(out + pt.tag * isz, spec_.fill.data(), isz);
        };
        if (missing)
            op.miss = [&](const Work& w) {
                for (const Point& pt : w.points)
                    missing[pt.tag] = 1;
                for (const Run& r : w.runs)
                    std::fill_n(missing + r.first, r.count, std::uint8_t{1});
            };
        run(work, {}, &op);
    }

    // Keep the common 3-D loop bounds visible to the compiler, sharing the same
    // planner and bounds/rounding rules with the arbitrary-rank path.
    template <std::size_t N, class Coordinates>
    void read_points_as(const Coordinates& coords, std::size_t n, std::uint8_t* out, std::uint8_t* missing = nullptr)
    {
        using Coord = typename Coordinates::value_type;
        const std::size_t nd = N ? N : ndim();
        if (missing)
            std::fill_n(missing, n, std::uint8_t{0});
        for (std::size_t b0 = 0; b0 < n; b0 += kPointBatch) {
            const std::size_t m = std::min(kPointBatch, n - b0);
            gather_points<N>(m, out, missing, [&](std::size_t, std::size_t p, std::int64_t* idx, auto& emitter) {
                Coord scratch[N ? N : kMaxSampleDims];
                const Coord* c = coords(b0 + p, scratch);
                const std::int64_t* at;
                if constexpr (std::is_floating_point_v<Coord>) {
                    for (std::size_t i = 0; i < nd; ++i) {
                        const auto base = coords.base(i);
                        if (!(c[i] > Coord(-1-base) && c[i] < Coord(spec_.shape[i]-base)+Coord(1))) {
                            idx[i] = -1;
                        } else if constexpr (std::is_same_v<Coord,float>) {
                            const float low = std::floor(c[i]), f = c[i]-low;
                            const auto integer = base+static_cast<std::int64_t>(low);
                            idx[i] = integer+nearest_rounds_up(f);
                        } else idx[i] = base+nearest_index(c[i]);
                    }
                    at = idx;
                } else {
                    at = c;
                }
                bool inside = true;
                for (std::size_t i = 0; i < nd; ++i)
                    inside &= at[i] >= 0 && at[i] < spec_.shape[i];
                if (inside)
                    emitter(at, b0 + p);
                else
                    std::memcpy(out + (b0 + p) * spec_.itemsize, spec_.fill.data(), spec_.itemsize);
            });
        }
    }

    // A point's grid cell: the corner below it, its fractional offsets, and the axes on
    // which it is off the grid.
    template <std::size_t N, class Real = double>
    using Cell = sampling::Cell<N ? N : kMaxSampleDims, Real>;

    template <std::size_t N, class Real, class Coordinates, class Coord>
    static void cell_of(const Coord* c, std::size_t nd, Cell<N,Real>& cell, const Coordinates& coords)
    {
        sampling::cellOf(c, N ? N : nd, cell, [&](std::size_t a) { return coords.base(a); });
    }

    // sample_linear with element loads `load`. A point whose neighbours all lie in one chunk
    // is interpolated from that chunk while it is resolved. The other ("split") points read
    // their neighbours into `raw` (neighbour j of a split point at slot first + j of its
    // planning segment) and are interpolated after.
    template <std::size_t N, class Load, class Coordinates, class Policy = sampling::LinearInterpolation>
    void sample_linear_as(const Coordinates& coords, std::size_t n, const ElementType& type, bool out64, void* out,
                          Load load, std::uint8_t* missing = nullptr, const Policy& policy = {})
    {
        using Coord = typename Coordinates::value_type;
        using Real = decltype(load(static_cast<const std::uint8_t*>(nullptr)));
        const std::size_t nd = N ? N : spec_.shape.size();
        const std::size_t isz = spec_.itemsize;
        const Real fill = static_cast<Real>(type.load(spec_.fill.data()));
        const auto store = [&](std::size_t p, auto v) {
            if constexpr(Policy::custom) policy.store(p,v);
            else if (out64)
                static_cast<double*>(out)[p] = v;
            else
                static_cast<float*>(out)[p] = static_cast<float>(v);
        };
        constexpr auto components=Policy::components;
        const auto offset=[&](std::size_t c,std::size_t a)->std::int64_t {
            if constexpr(Policy::custom)return policy.offset(c,a);
            else return 0;
        };
        std::array<std::int64_t,components> componentBytes{};
        for(std::size_t c=0;c<components;++c)
            for(std::size_t a=0;a<nd;++a)componentBytes[c]+=offset(c,a)*chunk_strides_[a];
        const auto cellAt=[&](const Coord* c,Cell<N,Real>& cell) {
            cell_of<N>(c,nd,cell,coords);
            if constexpr(Policy::custom)policy.prepare_cell(cell);
        };
        const auto interpolate=[&](const auto& cell,auto&& read,std::size_t p) {
            if constexpr(Policy::custom) {
                if constexpr(requires { policy.evaluate(cell,read,p); })return policy.evaluate(cell,read,p);
                else return policy.evaluate(cell,read);
            }
            else return sampling::interpolate(cell,[&](std::size_t corner){return read(corner,0);});
        };
        struct Split {
            std::size_t p;
            std::uint64_t first;
        };
        struct Splits {
            std::vector<Split> points;
            std::uint64_t slotCount = 0;
        };
        std::int64_t reach = static_cast<std::int64_t>(isz);  // the far corner of a cell, from its near one
        for (std::size_t i = 0; i < nd; ++i)
            reach += chunk_strides_[i];
        reach+=*std::max_element(componentBytes.begin(),componentBytes.end());
        std::vector<Splits> split;
        std::vector<std::uint64_t> base;  // segment -> its first slot in raw
        std::vector<std::uint8_t> raw;
        std::vector<std::uint8_t> raw_missing;  // cache-only reads: split neighbours only the source has
        std::vector<Point> points;
        std::vector<Run> runs;
        if (missing)
            std::fill_n(missing, n, std::uint8_t{0});
        // A point whose neighbours all lie in the chunk at `at`'s; `at` is the near corner.
        const auto value = [&](const Cell<N,Real>& cell, std::int64_t src,auto&& element,std::size_t p) {
            if constexpr(Policy::custom) {
                return interpolate(cell,[&](std::size_t corner,std::size_t c){
                    auto displacement=componentBytes[c];
                    for(std::size_t a=0;a<cell.k;++a)
                        if(corner>>a&1)displacement+=chunk_strides_[cell.axes[a]];
                    return load(element(src+displacement));
                },p);
            } else {
            const auto* at=element(src);
            if (nd == 3 && cell.k == 3)
                return sampling::trilinear(cell.frac, at, chunk_strides_.data(), load);
            return sampling::interpolate(cell, [&](std::size_t corner) {
                std::int64_t offset = 0;
                for (std::size_t a = 0; a < cell.k; ++a)
                    if (corner >> a & 1)
                        offset += chunk_strides_[cell.axes[a]];
                return load(at + offset);
            });
            }
        };
        for (std::size_t b0 = 0; b0 < n; b0 += kPointBatch) {
            const std::size_t m = std::min(kPointBatch, n - b0);
            split.assign(plan_segments(m), Splits{});
            auto work = plan_points<N>(m, points, runs, [&](std::size_t s, std::size_t p, std::int64_t* idx, auto& emitter) {
                Coord scratch[N ? N : kMaxSampleDims];
                const Coord* c = coords(b0 + p, scratch);
                bool finite = true, outside = false;
                for (std::size_t i = 0; i < nd; ++i) {
                    finite &= std::isfinite(c[i]);
                    outside |= !(c[i] > Coord(-1-coords.base(i)) && c[i] < Coord(spec_.shape[i]-coords.base(i)));
                    if constexpr(Policy::custom && Policy::clamp_boundary)
                        outside |= !(c[i]>=Coord(-coords.base(i)) && c[i]<=Coord(spec_.shape[i]-1-coords.base(i)));
                }
                if (!finite || outside) {  // no neighbour inside the array
                    if constexpr(Policy::custom)policy.outside(b0+p);
                    else store(b0 + p, finite ? fill : std::numeric_limits<Real>::quiet_NaN());
                    return;
                }
                Cell<N,Real> cell;
                cellAt(c,cell);
                bool whole = true;  // every neighbour inside the array and in the near corner's chunk
                for (std::size_t i = 0; i < nd; ++i)
                    whole &= cell.lo[i] >= 0;
                for (std::size_t a = 0; a < cell.k; ++a) {
                    const std::size_t i = cell.axes[a];
                    const auto rem = chunk_shift_[i] >= 0
                                         ? cell.lo[i] & (spec_.chunks[i] - 1)
                                         : cell.lo[i] % spec_.chunks[i];
                    whole &= cell.lo[i] + 1 < spec_.shape[i] && rem + 1 < spec_.chunks[i];
                }
                if constexpr(Policy::custom)for(std::size_t c=0;c<components;++c)for(std::size_t a=0;a<nd;++a) {
                    const auto index=cell.lo[a]+offset(c,a);
                    bool interpolated=false;
                    for(std::size_t k=0;k<cell.k;++k)interpolated|=cell.axes[k]==a;
                    const auto last=index+std::int64_t(interpolated);
                    whole &= index>=0 && last<spec_.shape[a] &&
                        chunk_index(index,a)==chunk_index(cell.lo[a],a) && chunk_index(last,a)==chunk_index(cell.lo[a],a);
                }
                if (whole) {
                    emitter.point(cell.lo, b0 + p);
                    return;
                }
                Splits& sp = split[s];
                const std::uint64_t first = sp.slotCount;
                const std::size_t count = std::size_t{1} << cell.k;
                sp.points.push_back(Split{b0 + p, first});
                sp.slotCount += count*components;
                for (std::size_t corner = 0; corner < count; ++corner) {
                  for(std::size_t c=0;c<components;++c) {
                    bool inside = true;
                    for (std::size_t i = 0; i < nd; ++i)
                        idx[i] = cell.lo[i];
                    for (std::size_t a = 0; a < cell.k; ++a)
                        idx[cell.axes[a]] += corner >> a & 1;
                    for(std::size_t a=0;a<nd;++a) {
                        idx[a]+=offset(c,a);
                        if constexpr(Policy::custom && Policy::clamp_boundary)
                            idx[a]=std::clamp(idx[a],std::int64_t(0),spec_.shape[a]-1);
                    }
                    for (std::size_t i = 0; i < nd; ++i)
                        inside &= idx[i] >= 0 && idx[i] < spec_.shape[i];
                    if (inside)  // outside neighbours keep raw's fill
                        emitter(idx, kSplit | std::uint64_t{s} << kSegmentShift | (first + corner*components+c));
                  }
                }
            });
            base.assign(split.size(), 0);
            std::uint64_t slotCount = 0;
            for (std::size_t s = 0; s < split.size(); ++s) {
                base[s] = slotCount;
                slotCount += split[s].slotCount;
            }
            raw.resize(slotCount * isz);
            fill_elements(raw.data(), slotCount, spec_.fill);
            PointOp op;
            op.reach = reach;
            if (channel_policy_->enabled.load(std::memory_order_acquire))
                op.channels = [&](const Work& w, std::set<std::size_t>& selected) {
                const auto add = [&](std::uint64_t p) {
                    Cell<N,Real> cell;
                    Coord coordinate[N ? N : kMaxSampleDims];
                    cellAt(coords(p,coordinate),cell);
                    const auto c = std::size_t(cell.lo[0] % spec_.chunks[0]);
                    for(std::size_t component=0;component<components;++component)
                        selected.insert(c+std::size_t(offset(component,0)));
                    for (std::size_t a=0; a<cell.k; ++a)
                        if (cell.axes[a] == 0)
                            for(std::size_t component=0;component<components;++component)
                                selected.insert(c+std::size_t(offset(component,0))+1);
                };
                for (const auto& p : w.points)
                    if (p.tag & kSplit) selected.insert(std::size_t(p.src)/std::size_t(chunk_strides_[0]));
                    else add(p.tag);
                for (const auto& r : w.runs)
                    for (auto p=r.first; p<r.first+r.count; ++p) add(p);
            };
            const auto readWork = [&](const Work& w,auto&& element) {
                for_points(w.points, [&](std::span<const Point> part) {
                    Cell<N,Real> cell;
                    Coord coordinate[N ? N : kMaxSampleDims];
                    for (std::size_t j = 0; j < part.size(); ++j) {
#if defined(__GNUC__) || defined(__clang__)
                        // Chunk grouping makes the voxel reads local, but random
                        // points still gather coordinates and four voxel rows.
                        if constexpr (N == 3 && !Policy::custom) {
                            if (j + 8 < part.size()) {
                                const Point& next = part[j + 8];
                                if (!(next.tag & kSplit)) {
                                    coords.prefetch(next.tag);
                                    const auto* at = element(next.src);
                                    __builtin_prefetch(at);
                                    if (next.src + reach <= static_cast<std::int64_t>(chunk_bytes_)) {
                                        __builtin_prefetch(at + chunk_strides_[0]);
                                        __builtin_prefetch(at + chunk_strides_[1]);
                                        __builtin_prefetch(at + chunk_strides_[0] + chunk_strides_[1]);
                                    }
                                }
                            }
                        }
#endif
                        const Point& pt = part[j];
                        if (pt.tag & kSplit) {
                            const std::uint64_t slot = base[(pt.tag & ~kSplit) >> kSegmentShift] + (pt.tag & kSlotMask);
                            std::memcpy(raw.data() + slot * isz, element(pt.src), isz);
                            continue;
                        }
                        cellAt(coords(pt.tag, coordinate),cell);
                        store(pt.tag, value(cell,pt.src,element,pt.tag));
                    }
                });
                if (w.runs.empty())
                    return;
                const Index chunk = chunk_base(w);
                for_runs(w.runs, [&](std::span<const Run> part) {
                    Cell<N,Real> cell;
                    Coord coordinate[N ? N : kMaxSampleDims];
                    for (const Run& r : part)
                        for (std::uint64_t p = r.first; p < r.first + r.count; ++p) {
                            cellAt(coords(p, coordinate),cell);
                            store(p, value(cell,offset_in<N>(cell.lo, chunk.data()),element,p));
                        }
                });
            };
            op.read=[&](const std::uint8_t* data,std::int64_t origin,const Work& w) {
                readWork(w,[&](std::int64_t src){return data+(src-origin);});
            };
            if constexpr(Policy::custom)op.read_channels=[&](const auto& planes,const Work& w) {
                const auto plane=std::size_t(chunk_strides_[0]);
                readWork(w,[&](std::int64_t src)->const std::uint8_t* {
                    const auto channel=std::size_t(src)/plane;
                    return planes[channel]?planes[channel]->data()+std::size_t(src)%plane:spec_.fill.data();
                });
            };
            op.fill = [&](const Work& w) {
                Cell<N,Real> cell;
                Coord coordinate[N ? N : kMaxSampleDims];
                for (const Point& pt : w.points) {
                    if (pt.tag & kSplit)
                        continue;  // its raw slot holds fill already
                    cellAt(coords(pt.tag, coordinate),cell);
                    store(pt.tag, interpolate(cell, [&](std::size_t,std::size_t) { return fill; },pt.tag));
                }
                for (const Run& r : w.runs)
                    for (std::uint64_t p = r.first; p < r.first + r.count; ++p) {
                        cellAt(coords(p, coordinate),cell);
                        store(p, interpolate(cell, [&](std::size_t,std::size_t) { return fill; },p));
                    }
            };
            if (missing) {
                raw_missing.assign(slotCount, 0);
                op.miss = [&](const Work& w) {
                    for (const Point& pt : w.points) {
                        if (pt.tag & kSplit)
                            raw_missing[base[(pt.tag & ~kSplit) >> kSegmentShift] + (pt.tag & kSlotMask)] = 1;
                        else
                            missing[pt.tag] = 1;
                    }
                    for (const Run& r : w.runs)
                        std::fill_n(missing + r.first, r.count, std::uint8_t{1});
                };
            }
            run(work, {}, &op);
            diagnostics::SchedulerStageScope splitStage(diagnostics::SchedulerStage::Interpolation);
            pool_->parallel_for(split.size(), [&](std::size_t s) {
                Cell<N,Real> cell;
                Coord coordinate[N ? N : kMaxSampleDims];
                for (const Split& sp : split[s].points) {
                    if (missing) {
                        cellAt(coords(sp.p, coordinate),cell);
                        const auto* flags = raw_missing.data() + base[s] + sp.first;
                        if (std::any_of(flags, flags + (std::size_t{1} << cell.k)*components, [](std::uint8_t f) { return f; })) {
                            missing[sp.p] = 1;
                            continue;
                        }
                    }
                    const std::uint8_t* at = raw.data() + (base[s] + sp.first) * isz;
                    cellAt(coords(sp.p, coordinate),cell);
                    store(sp.p, interpolate(cell, [&](std::size_t corner,std::size_t c) { return load(at + (corner*components+c) * isz); },sp.p));
                }
            });
        }
    }

    enum class Found { Copied, Missing, NotCached };

    std::vector<std::size_t> all_channels() const
    {
        std::vector<std::size_t> out(std::size_t(spec_.chunks[0]));
        std::iota(out.begin(), out.end(), 0);
        return out;
    }

    std::shared_ptr<const ChunkLoad> chunk_result(bool available,ChunkPtr whole=nullptr,ShardRevision rev={}) {
        auto result=std::make_shared<ChunkLoad>();result->available=available;
        result->complete=true;result->whole=std::move(whole);result->cache=cache_;
        result->shard_revision=std::move(rev);return result;
    }

    // Called only by the producer for this exact physical/cache-quality key.
    std::shared_ptr<const ChunkLoad> selected_now(const Index& idx,const std::string& k,
        const std::string& ck,std::size_t plane,const std::vector<std::size_t>& missing,bool cached_only,
        ZarrStorage::ReadSession* session=nullptr)
    {
        std::vector<std::size_t> relevant;
        {
            std::lock_guard lock(channel_policy_->mutex);
            const auto base = idx[0]*spec_.chunks[0];
            for (auto c : channel_policy_->relevant)
                if (c >= base && c < base+spec_.chunks[0]) relevant.push_back(std::size_t(c-base));
        }
        std::optional<ChannelDecodeResult> decoded;
        const auto split = [&](const ChunkPtr& whole) {
            ChannelDecodeResult out;
            auto keep = missing;
            keep.insert(keep.end(), relevant.begin(), relevant.end());
            std::sort(keep.begin(), keep.end());
            keep.erase(std::unique(keep.begin(), keep.end()), keep.end());
            for (auto c : keep) out.channels.push_back({c, whole ?
                std::make_shared<const Chunk>(whole->begin()+c*plane, whole->begin()+(c+1)*plane) : nullptr});
            return out;
        };
        // A caller may enable channel caching after a full chunk was cached.
        if (cache_) {
            auto whole = cache_->get(ck);
            if (whole.first) { decoded = split(whole.second); cache_->erase(ck); ++stats_.memory_hits; }
        }
        if (!decoded && writes_) {
            auto pending = writes_->pending(k);
            if (pending.first) { decoded = split(pending.second); ++stats_.pending_hits; }
        }
        bool skipped_store = false;
        for (std::size_t li = 0; !decoded && li < spec_.layers.size(); ++li) {
            const auto& layer = spec_.layers[li];
            if (cached_only && layer.kind == "array") { skipped_store = true; continue; }
            const DiskActivity disk(spec_.activity.get());  // this layer's local read only
            const auto path = layer.root+"/"+k;
            File file = [&]{diagnostics::Scope io(diagnostics::Io);return File::open_read(path);}();
            if (!file) {
                if (layer.kind == "array" || exists(marker_path(layer,k))) decoded = split(nullptr);
                continue;
            }
            try {
                platform::FileStat st;
                const auto statResult=[&]{diagnostics::SourceElapsed elapsed(diagnostics::SchedulerMetric::FileStat);
                    return platform::fstat(file.fd(),st);}();
                if (statResult)
                    throw std::system_error(errno,std::generic_category(),"stat "+path);
                if (codecs_[li] == Codec::Delta3d && !layer.allow_lossy) {
                    // Preserve the existing lossless-cache eligibility check.
                    auto whole = read_layer_chunk(li,k);
                    if (whole) decoded = split(*whole);
                } else decoded = decode_channels(codecs_[li],chunk_bytes_,plane,missing,relevant,
                    std::size_t(st.size),[&](auto off, auto size, auto* dst) {
                        pread_exact(file.fd(),dst,size,std::int64_t(off),path);
                    });
                if (decoded) disk_hit();
            } catch (const std::system_error&) {
                throw;
            } catch (const std::exception& error) {
                corrupt(path,error);
                if (layer.kind == "array") decoded = split(nullptr);
            }
        }
        if (!decoded && cached_only && (skipped_store || http_ || source_ || spec_.compute || spec_.offline))
            return chunk_result(false);
        if (!decoded && spec_.offline) {
            if (!spec_.offline_fill) throw CacheMiss("chunk "+k+" of "+spec_.identity+" is not cached (offline)");
            offline_miss(idx);
            decoded = split(nullptr);
        }
        ShardRevision fetched_rev;
        if (!decoded) {
            if (spec_.compute) decoded = split(compute_now(idx,k));
            else if (source_ || http_) {
                // Whole-source requests retain the ordinary persistent cache
                // behavior. Partial requests must never publish an incomplete
                // compressed chunk under a full-chunk disk-cache key.
                const bool random_access = remote_codec_ == Codec::Raw || remote_codec_ == Codec::Blosc;
                if (!random_access || missing.size() == std::size_t(spec_.chunks[0]))
                    decoded = split(fetch_now(k, session, &fetched_rev));
                else try {
                    if (source_) {
                        // A source without a client is a local store: a disk read.
                        const DiskActivity disk(http_ ? nullptr : spec_.activity.get());
                        decoded = source_->read_channels(k,remote_codec_,chunk_bytes_,plane,missing,relevant,session,&fetched_rev);
                    } else {
                        ZarrStorage remote(spec_.remote_url,"",spec_.separator,{},true,false,chunk_bytes_,
                                           http_.get(),stats_.remote_fetches,stats_.remote_bytes,spec_.activity.get());
                        decoded = remote.read_channels(k,remote_codec_,chunk_bytes_,plane,missing,relevant);
                    }
                    if (!decoded) {
                        ++stats_.remote_missing;
                        queue_write(k,nullptr,64,[this,k] { store_missing(k); });
                    }
                    else if (!http_) disk_hit();
                } catch (const ChannelDecodeError& error) {
                    corrupt((source_ ? spec_.source_root : spec_.remote_url)+"/"+k,error);
                    decoded = split(nullptr);
                }
            }
            if (!decoded) decoded = split(nullptr);
        }
        for (auto& c : decoded->channels) {
            if (cache_ && (c.bytes || !spec_.offline)) cache_->put(ck+"|channel="+std::to_string(c.index),c.bytes);
        }
        stats_.channel_read_bytes += decoded->bytesRead;
        stats_.channel_decoded_bytes += decoded->bytesDecoded;

        auto result=std::make_shared<ChunkLoad>();result->cache=cache_;
        result->channels=std::move(decoded->channels);
        result->shard_revision=std::move(fetched_rev);return result;
    }
    // The result spans first..last requested channel. Gaps are not read/decoded
    // and are never addressed by the work that requested this span. A single
    // channel returns its cache buffer directly, with no assembly/copy.
    std::pair<bool, ChunkPtr> selected_span(const Index& idx,
        const std::vector<std::size_t>& requested, bool cached_only,
        std::vector<ChunkPtr>* planes = nullptr,const std::shared_ptr<const ChunkLoad>& seed = {},
        ZarrStorage::ReadSession* session = nullptr)
    {
        const auto plane=std::size_t(chunk_strides_[0]);
        const auto k=key(idx),ck=spec_.identity+"|"+k;
        const auto channel_key=[&](auto c){return ck+"|channel="+std::to_string(c);};
        std::vector<ChunkPtr> channels(std::size_t(spec_.chunks[0]));
        std::vector<bool> supplied(channels.size(),false);
        if(seed)for(const auto& c:seed->channels){channels[c.index]=c.bytes;supplied[c.index]=true;}
        std::vector<std::size_t> missing;
        for(auto c:requested) {
            if(supplied[c])continue;
            auto entry=cache_?cache_->get(channel_key(c)):std::pair<bool,ChunkPtr>{false,{}};
            if(entry.first)channels[c]=std::move(entry.second);else missing.push_back(c);
        }
        if(missing.empty())++stats_.memory_hits;
        while(!missing.empty()) {
            const auto produce=[&]()->std::shared_ptr<const ChunkLoad> {
                if(cache_) {
                    std::vector<std::size_t> still_missing;
                    for(auto c:missing) {
                        auto entry=cache_->get(channel_key(c));
                        if(entry.first)channels[c]=std::move(entry.second);else still_missing.push_back(c);
                    }
                    missing=std::move(still_missing);
                }
                if(missing.empty()) {
                    ++stats_.memory_hits;
                    auto result=std::make_shared<ChunkLoad>();result->cache=cache_;
                    for(auto c:requested)result->channels.push_back({c,channels[c]});
                    return result;
                }
                return selected_now(idx,k,ck,plane,missing,cached_only,session);
            };
            std::shared_ptr<const ChunkLoad> loaded;
            if(spec_.caller_thread_only)loaded=produce();
            else {
                auto claim=channel_policy_->reads.acquire(flight_key(ck));
                if(cached_only&&!claim.owner())return {false,nullptr};
                loaded=claim.resolve(produce);
            }
            if(!loaded->available) {
                if(cached_only)return {false,nullptr};
                continue; // A cache-only producer could not consult the source.
            }
            if(session&&loaded->shard_revision.valid)  // a payload this read joined
                session->verify_or_bind_committed(loaded->shard_revision);
            if(loaded->complete) {
                for(auto c:missing) {
                    channels[c]=loaded->whole?std::make_shared<const Chunk>(
                        loaded->whole->begin()+c*plane,loaded->whole->begin()+(c+1)*plane):nullptr;
                    if(cache_&&(channels[c]||!spec_.offline))cache_->put(channel_key(c),channels[c]);
                }
                if(cache_)cache_->erase(ck);
                missing.clear();
            } else {
                for(const auto& c:loaded->channels) {
                    channels[c.index]=c.bytes;
                    if(cache_&&cache_.get()!=loaded->cache.get()&&(c.bytes||!spec_.offline))cache_->put(channel_key(c.index),c.bytes);
                }
                std::erase_if(missing,[&](auto c){
                    return std::any_of(loaded->channels.begin(),loaded->channels.end(),
                        [&](const auto& value){return value.index==c;});
                });
            }
        }
        if (planes) {
            ChunkPtr present;
            for (auto c : requested) if (channels[c]) { present = channels[c]; break; }
            *planes = std::move(channels);
            return {true,std::move(present)};
        }
        if (std::all_of(requested.begin(),requested.end(),[&](auto c) { return !channels[c]; }))
            return {true,nullptr};
        if (requested.size() == 1) return {true,channels[requested.front()]};
        auto span = std::make_shared<Chunk>((requested.back()-requested.front()+1)*plane);
        for (auto c : requested) {
            auto* dst = span->data()+(c-requested.front())*plane;
            if (channels[c]) std::memcpy(dst,channels[c]->data(),plane);
            else fill_elements(dst,plane/spec_.itemsize,spec_.fill);
        }
        return {true,std::move(span)};
    }

    void check_chunk_index(const Index& idx) const
    {
        if (idx.size() != grid_.size())
            throw std::invalid_argument("chunk index rank does not match the array");
        for (std::size_t i = 0; i < idx.size(); ++i)
            if (idx[i] < 0 || idx[i] >= grid_[i])
                throw std::out_of_range("chunk index outside the array");
    }

    std::string key(const Index& idx) const { return chunkKey(idx, spec_.separator); }

    std::string marker_path(const LayerSpec& l, const std::string& k) const
    {
        if (l.kind == "decoded")
            return l.root + "/" + k + ".missing";
        return {};
    }

    // Byte range of a piece inside the chunk file: first..last element touched.
    std::pair<std::int64_t, std::int64_t> span_of(const Piece& p) const
    {
        Index last(p.extent.size());
        for (std::size_t i = 0; i < last.size(); ++i)
            last[i] = p.src_lo[i] + (p.extent[i] - 1) * (p.step.empty() ? 1 : p.step[i]);
        const std::int64_t first = offset_of(p.src_lo, chunk_strides_);
        return {first, offset_of(last, chunk_strides_) + static_cast<std::int64_t>(spec_.itemsize) - first};
    }

    std::pair<std::int64_t, std::int64_t> point_span(const Work& w, const PointOp& op) const
    {
        std::int64_t lo = INT64_MAX, hi = 0;
        for (const auto& pt : w.points) {
            lo = std::min(lo, pt.src);
            hi = std::max(hi, pt.src);
        }
        for (const auto& r : w.runs) {
            lo = std::min(lo, r.lo);
            hi = std::max(hi, r.hi);
        }
        hi = std::min(hi + op.reach, static_cast<std::int64_t>(chunk_bytes_));
        return {lo, hi - lo};
    }

    void hint(const Work& w)
    {
        if (spec_.layers.empty() || codecs_[0] != Codec::Raw || spec_.read_mode != "slab" || w.pieces.empty())
            return;
        File f = File::open_read(spec_.layers[0].root + "/" + key(w.idx));
        if (!f)
            return;
        std::int64_t lo = INT64_MAX, hi = 0;
        for (const auto& p : w.pieces) {
            auto [first, len] = span_of(p);
            lo = std::min(lo, first);
            hi = std::max(hi, first + len);
        }
        hint_willneed(f.fd(), lo, hi - lo);
    }

    void copy_piece(const std::uint8_t* src, const Piece& p, const std::vector<Index>& strides,
                    const BoxOutput* output)
    {
        if (!p.step.empty()) {
            Index ss(chunk_strides_.size());
            for (std::size_t i = 0; i < ss.size(); ++i)
                ss[i] = chunk_strides_[i] * p.step[i];
            if (output)
                output->copy_stepped(src, ss, ss.back(), p.dst, strides[p.region], p.extent);
            else
                copy_strided_box(src, ss, ss.back(), p.dst, strides[p.region], p.extent, spec_.itemsize);
            return;
        }
        if (output) {
            output->copy(src, chunk_strides_, p.dst, strides[p.region], p.extent);
        } else {
            copy_box(src, chunk_strides_, p.dst, strides[p.region], p.extent, spec_.itemsize);
        }
    }

    void apply(const ChunkPtr& chunk, const Work& w, const std::vector<Index>& out_strides, const PointOp* op, const BoxOutput* output)
    {
        if (!chunk) {
            fill_pieces(w, out_strides, op, output);
            return;
        }
        for (const auto& p : w.pieces)
            copy_piece(chunk->data() + offset_of(p.src_lo, chunk_strides_), p, out_strides, output);
        if (w.has_points())
            op->read(chunk->data(), 0, w);
    }

    void fill_pieces(const Work& w, const std::vector<Index>& out_strides, const PointOp* op, const BoxOutput* output)
    {
        for (const auto& p : w.pieces)
            fill_box(p.dst, out_strides[p.region], p.extent, output ? output->fill : spec_.fill);
        if (w.has_points())
            op->fill(w);
    }

    // Reads the pieces of a raw (uncompressed) chunk file straight into the outputs.
    Found read_raw_pieces(const std::string& path, const Work& w, const std::vector<Index>& out_strides,
                          const PointOp* op, const BoxOutput* output)
    {
        if (spec_.read_mode == "mmap") {
            bool fresh;
            auto m = maps_.get(path, fresh);
            if (!m)
                return Found::NotCached;
            if (m->size != chunk_bytes_)
                throw std::runtime_error(path + ": chunk file has the wrong size");
            const auto advise = [&](std::int64_t first, std::int64_t len) {
                platform::advise_willneed(m->data, first, len);
            };
            // Many pieces of one chunk (sub-chunk blocks) share one hint over their
            // span unless it would advise much more than the pieces themselves.
            std::int64_t lo = INT64_MAX, hi = 0, total = 0;
            for (const auto& p : w.pieces) {
                auto [first, len] = span_of(p);
                lo = std::min(lo, first);
                hi = std::max(hi, first + len);
                total += len;
            }
            if (!w.pieces.empty() && hi - lo <= 2 * total)
                advise(lo, hi - lo);
            else
                for (const auto& p : w.pieces) {
                    auto [first, len] = span_of(p);
                    advise(first, len);
                }
            if (fresh && w.has_points()) {
                auto [first, len] = point_span(w, *op);
                advise(first, len);
            }
            for (const auto& p : w.pieces)
                copy_piece(m->data + offset_of(p.src_lo, chunk_strides_), p, out_strides, output);
            if (w.has_points())
                op->read(m->data, 0, w);
            return Found::Copied;
        }
        File f = File::open_read(path);
        if (!f)
            return Found::NotCached;
        thread_local std::vector<std::uint8_t> scratch;
        if (scratch.size() < chunk_bytes_)
            scratch.resize(chunk_bytes_);
        std::int64_t lo = INT64_MAX, hi = 0, total = 0;
        for (const auto& p : w.pieces) {
            auto [first, len] = span_of(p);
            lo = std::min(lo, first);
            hi = std::max(hi, first + len);
            total += len;
        }
        if (w.pieces.size() > 1 && hi - lo <= total) {  // overlapping spans (sub-chunk blocks): one read
            pread_exact(f.fd(), scratch.data(), static_cast<std::size_t>(hi - lo), lo, path);
            for (const auto& p : w.pieces)
                copy_piece(scratch.data() + (span_of(p).first - lo), p, out_strides, output);
        } else
            for (const auto& p : w.pieces) {
                auto [first, len] = span_of(p);
                pread_exact(f.fd(), scratch.data(), static_cast<std::size_t>(len), first, path);
                copy_piece(scratch.data(), p, out_strides, output);
            }
        if (w.has_points()) {  // one read of the span the points touch
            auto [lo, len] = point_span(w, *op);
            pread_exact(f.fd(), scratch.data(), static_cast<std::size_t>(len), lo, path);
            op->read(scratch.data(), lo, w);
        }
        return Found::Copied;
    }

    // A layer's whole chunk, decoded. nullopt: not in this layer.
    std::optional<ChunkPtr> read_layer_chunk(std::size_t li, const std::string& k)
    {
        const LayerSpec& l = spec_.layers[li];
        File f = File::open_read(l.root + "/" + k);
        if (!f) {
            if (l.kind == "array" || exists(marker_path(l, k)))
                return ChunkPtr{};
            return std::nullopt;
        }
        auto data = read_whole(f.fd(), l.root + "/" + k);
        try {
            if (codecs_[li] == Codec::Delta3d && !l.allow_lossy && !delta3d_lossless(data.data(), data.size()))
                return std::nullopt;  // quantized: not the source's values
            if (codecs_[li] == Codec::Raw) {
                check_raw_size(data.size(), chunk_bytes_);
                return std::make_shared<const Chunk>(std::move(data));
            }
            auto chunk = std::make_shared<Chunk>(Chunk::Overwrite{},chunk_bytes_);
            decode(codecs_[li], data.data(), data.size(), chunk->data(), chunk_bytes_);
            return ChunkPtr(std::move(chunk));
        } catch (const std::exception& error) {
            corrupt(l.root + "/" + k, error);
            return skip_corrupt(l);
        }
    }

    // A corrupt chunk of a layer: the store's own reads as not stored; a cache's is ignored.
    static std::optional<ChunkPtr> skip_corrupt(const LayerSpec& l)
    {
        return l.kind == "array" ? std::optional<ChunkPtr>(ChunkPtr{}) : std::nullopt;
    }

    void corrupt(const std::string& where, const std::exception& error)
    {
        ++stats_.corrupt;
        std::lock_guard lock(error_mutex_);
        last_corrupt_ = where + ": " + error.what();
    }

    void resolve(const Work& w, const std::vector<Index>& out_strides, const PointOp* op, const BoxOutput* output,
                 bool stream = false, ZarrStorage::ReadSession* session = nullptr)
    {
        if (channel_policy_->enabled.load(std::memory_order_acquire)) {
            std::set<std::size_t> needed;
            const auto plane = std::size_t(chunk_strides_[0]);
            const auto add = [&](std::int64_t lo, std::int64_t end) {
                end = std::min(end, static_cast<std::int64_t>(chunk_bytes_));
                for (auto c = std::size_t(lo)/plane; c < (std::size_t(end)+plane-1)/plane; ++c)
                    needed.insert(c);
            };
            for (const auto& p : w.pieces)
                for (auto c = p.src_lo[0]; c < p.src_lo[0]+p.extent[0]; ++c) needed.insert(c);
            if (op && op->channels) op->channels(w,needed);
            else if (op) {
                for (const auto& p : w.points) add(p.src, p.src+op->reach);
                for (const auto& r : w.runs) add(r.lo, r.hi+op->reach);
            }
            if (needed.empty()) {
                // A null-output region is an explicit full-chunk prefill.
                selected_span(w.idx,all_channels(),false,nullptr,{},session);
                return;
            }
            const std::vector<std::size_t> channels(needed.begin(), needed.end());
            const bool sparse=op && op->read_channels && w.pieces.empty();
            const bool direct = sparse || !w.has_points() || (op && op->reach == std::int64_t(spec_.itemsize) && w.runs.empty());
            std::vector<ChunkPtr> planes;
            auto [found, data] = selected_span(w.idx, channels, op && bool(op->miss), direct ? &planes : nullptr, {}, session);
            if (!found) { op->miss(w); return; }
            if (!data) { fill_pieces(w, out_strides, op, output); return; }
            if(sparse){op->read_channels(planes,w);return;}
            if (direct) {
                // Region copies can address each cached plane directly. Point
                // gathers group only their small index list, never copy planes.
                for (const auto& p : w.pieces)
                    for (auto c=p.src_lo[0]; c<p.src_lo[0]+p.extent[0]; ++c) {
                        auto part = p;
                        part.src_lo[0] = 0;
                        part.extent[0] = 1;
                        part.dst += (c-p.src_lo[0])*out_strides[p.region][0];
                        if (planes[c]) copy_piece(planes[c]->data()+offset_of(part.src_lo,chunk_strides_),
                                                  part,out_strides,output);
                        else fill_box(part.dst,out_strides[p.region],part.extent,output ? output->fill : spec_.fill);
                    }
                if (w.has_points()) {
                    std::vector<Point> group;
                    group.reserve(w.points.size());
                    for (auto c : channels) {
                        group.clear();
                        for (const auto& p : w.points) if (std::size_t(p.src)/plane == c) group.push_back(p);
                        Work part{w.idx,{},group,{}};
                        if (planes[c]) op->read(planes[c]->data(),std::int64_t(c*plane),part);
                        else op->fill(part);
                    }
                }
                return;
            }
            const auto origin = std::int64_t(channels.front()*plane);
            for (const auto& p : w.pieces)
                copy_piece(data->data()+offset_of(p.src_lo, chunk_strides_)-origin, p, out_strides, output);
            if (w.has_points()) op->read(data->data(), origin, w);
            return;
        }
        const std::string k = key(w.idx);
        const std::string ck = spec_.identity + "|" + k;
        const bool cached_only=op&&bool(op->miss);
        if (serve_local(w, k, ck, cached_only, stream, out_strides, op, output))
            return;
        const auto [found,chunk]=full_span(w.idx,cached_only,session);
        if(!found){op->miss(w);return;}
        apply(chunk,w,out_strides,op,output);
    }

    // The lookups `resolve` makes before the shared per-key producer. True when the
    // chunk was served.
    bool serve_local(const Work& w, const std::string& k, const std::string& ck, bool cached_only, bool stream,
                     const std::vector<Index>& out_strides, const PointOp* op, const BoxOutput* output)
    {
        if (stream&&cache_) {
            auto [found, chunk] = cache_->get(ck);
            if (found) {
                ++stats_.memory_hits;
                apply(chunk, w, out_strides, op, output);
                return true;
            }
        }
        if ((!cache_||stream)&&writes_) {  // fetched, but its cache file is not written yet
            auto [found, chunk] = writes_->pending(k);
            if (found) {
                ++stats_.pending_hits;
                apply(chunk, w, out_strides, op, output);
                return true;
            }
        }
        // Explicit uncached raw streaming keeps bounded range I/O: there is no
        // decoder or whole chunk to coalesce, and no full allocation is needed.
        if(!cache_||stream)for(std::size_t li=0;li<spec_.layers.size();++li) {
            const auto& l=spec_.layers[li];
            if(cached_only&&l.kind=="array")continue;
            if(codecs_[li]!=Codec::Raw)break;
            {
                Found found;
                try {
                    const DiskActivity disk(spec_.activity.get());
                    found = read_raw_pieces(l.root + "/" + k, w, out_strides, op, output);
                } catch (const std::runtime_error& error) {  // the wrong size: corrupt
                    corrupt(l.root + "/" + k, error);
                    if (l.kind == "array") {
                        fill_pieces(w, out_strides, op, output);
                        return true;
                    }
                    continue;
                }
                if (found == Found::Copied) {
                    disk_hit();
                    return true;
                }
                if (l.kind == "array" || exists(marker_path(l, k))) {
                    fill_pieces(w, out_strides, op, output);
                    return true;
                }
                continue;
            }
        }
        return false;
    }

    // A chunk of a batched read, from its lookup to its result.
    struct BatchSlot {
        std::string key;
        std::optional<FlightClaim> claim;  // owned: this read loads it; otherwise joined
        std::exception_ptr error;
        bool left = false;  // left to a later group of the read
    };

    static void fail_slot(BatchSlot& slot, std::exception_ptr error)
    {
        slot.error = error;
        if (slot.claim && slot.claim->owner()) {
            try {
                slot.claim->resolve([&]() -> std::shared_ptr<const ChunkLoad> { std::rethrow_exception(error); });
            } catch (...) {}
        }
        slot.claim.reset();
    }

    // Leaves a chunk this read claimed to a later group, unclaimed: a reader that joined the
    // claim loads the chunk itself.
    void leave(BatchSlot& slot)
    {
        slot.left = true;
        slot.claim->resolve([&] { return chunk_result(false); });
        slot.claim.reset();
    }

    // Orders each shard's payload requests after the read's cache lookups of that shard. A
    // later group can find a chunk that another reader cached after this read's earlier
    // ranges were accepted, and the cached bytes carry no revision. So before a group
    // requests a shard, it waits for the groups that are looking that shard up at the time;
    // lookups send no request and wait for no other reader. For the groups that have not
    // started, the first group to settle the shard keeps one of its misses (the shard's
    // tail), and the shard's last group requests it after its own requests: the tail's
    // If-Match then checks the read's shard revision after every cache hit the read serves
    // from that shard, as a per-chunk read's later requests do. A reader without caches
    // serves no cache hit, so its groups neither wait nor keep a tail.
    struct BatchTails {
        struct Span { std::size_t group; bool looked_up = false; };
        struct Shard { std::vector<Span> spans; std::size_t pending = 0; std::optional<std::size_t> tail; };
        // A group's misses to request now, the tails earlier groups left to it, and the shards
        // whose misses it requests while other groups of the read have not looked them up.
        struct Part { std::vector<std::size_t> own, tails, exposed; };
        bool ordered = true;
        std::mutex mutex;
        std::condition_variable settled;
        std::size_t started = 0;  // groups start in read order: every group below this has
        std::unordered_map<std::string, std::size_t> ids;
        std::vector<Shard> shards;
        std::vector<std::string> paths;  // by shard
        std::vector<std::size_t> shard_of, inner_of;  // by item

        // Items are added in read order, so a shard's spans are in group order.
        void add(std::size_t group, std::string path, std::size_t inner)
        {
            const auto [it, added] = ids.try_emplace(path, shards.size());
            if (added) {
                shards.emplace_back();
                paths.push_back(std::move(path));
            }
            auto& shard = shards[it->second];
            if (shard.spans.empty() || shard.spans.back().group != group) {
                shard.spans.push_back({group});
                ++shard.pending;
            }
            shard_of.push_back(it->second);
            inner_of.push_back(inner);
        }

        void start(std::size_t group)
        {
            std::lock_guard lock(mutex);
            started = std::max(started, group + 1);
        }

        // Called once by each group after its lookups, with the items it owns. `keep` gets the
        // tail the group keeps, before any later group can take it.
        Part settle(std::size_t group, std::size_t first, std::size_t last, const std::vector<std::size_t>& owned,
                    const std::function<void(std::size_t)>& keep)
        {
            std::vector<std::size_t> touched;
            for (auto i = first; i < last; ++i)
                if (std::find(touched.begin(), touched.end(), shard_of[i]) == touched.end())
                    touched.push_back(shard_of[i]);
            std::vector<std::vector<std::size_t>> misses(touched.size());
            for (const auto i : owned)
                misses[static_cast<std::size_t>(std::find(touched.begin(), touched.end(), shard_of[i]) -
                                                touched.begin())].push_back(i);
            std::unique_lock lock(mutex);
            for (const auto s : touched)
                mark(shards[s], group);
            settled.notify_all();
            if (!ordered)
                return {owned, {}};
            settled.wait(lock, [&] {
                for (std::size_t t = 0; t < touched.size(); ++t)
                    if (!misses[t].empty())
                        for (const auto& span : shards[touched[t]].spans)
                            if (!span.looked_up && span.group < started)
                                return false;
                return true;
            });
            Part part;
            for (std::size_t t = 0; t < touched.size(); ++t) {
                auto& shard = shards[touched[t]];
                auto& own = misses[t];
                if (!shard.pending) {
                    if (shard.tail) part.tails.push_back(*std::exchange(shard.tail, std::nullopt));
                } else if (!own.empty() && !shard.tail) {
                    // The last miss by inner position, so the rest still share one range.
                    const auto tail = std::max_element(own.begin(), own.end(),
                        [&](std::size_t a, std::size_t b) { return inner_of[a] < inner_of[b]; });
                    keep(*tail);
                    shard.tail = *tail;
                    own.erase(tail);
                }
                if (shard.pending && !own.empty())
                    part.exposed.push_back(touched[t]);
                part.own.insert(part.own.end(), own.begin(), own.end());
            }
            return part;
        }

        // A group that fails no longer holds up the groups waiting for its lookups.
        void abandon(std::size_t group)
        {
            std::lock_guard lock(mutex);
            for (auto& shard : shards)
                mark(shard, group);
            settled.notify_all();
        }

        static void mark(Shard& shard, std::size_t group)
        {
            for (auto& span : shard.spans)
                if (span.group == group && !span.looked_up) {
                    span.looked_up = true;
                    --shard.pending;
                }
        }
    };

    // A batched read: chunks in groups of at most ZarrStorage::max_batch_chunks, in read
    // order. Groups run concurrently on the pool, as single chunks do in `resolve`, so a
    // chunk is never looked up later than it would be there. Each chunk is looked up exactly
    // as `resolve` does, up to the source request. Each group then reads the misses it owns
    // with coalesced ranges under the read's session, in the order BatchTails sets, and after
    // them the tails other groups left to it. A claim is held only from the chunk's lookup
    // through its own request: a tail kept for a later group is released while it waits and
    // claimed again for its request. Only after every group has sent its requests does the
    // read wait for chunks another reader is loading, so waits between groups and readers
    // never form a cycle.
    //
    // A cached chunk carries no revision. A per-chunk read serves a cache hit only before the
    // later requests that would fail on a changed shard; a group that requests a shard while
    // other groups of the read have not looked it up yet (an exposed request) fetches chunks a
    // per-chunk read would request after those lookups. So for each shard the read orders its
    // cache hits against its requests: a hit served after an exposed request and not followed
    // by a request that the shard answered with a payload is checked, once, by a conditional
    // one-byte range under the read's pinned index (ZarrStorage::check_shard). An absent
    // entry sends no request and checks nothing. The tail is looked up before the last
    // group's own request, and again under its claim, so a compatible cached tail is served
    // without a request. The first uncached payload each exposed request fetches from a shard
    // is published only once the shard is known unchanged for the read (no check needed, or a
    // check that passed): when the read finds the shard changed, that chunk stays out of the
    // caches so the crop the read leaves stays incomplete offline (except when another reader
    // already cached every candidate chunk or caches the withheld slot after selection). The
    // rest of the fetched chunks are published as they arrive.
    void run_batched(std::vector<Work>& work, const std::vector<Index>& out_strides, const PointOp* op,
                     const BoxOutput* output, ZarrStorage::ReadSession& session)
    {
        constexpr auto group = ZarrStorage::max_batch_chunks;
        BatchTails tails;
        tails.ordered = cache_ || writes_ || !spec_.layers.empty();
        for (std::size_t i = 0; i < work.size(); ++i) {
            auto [path, inner] = source_->locate_chunk(work[i].idx);
            session.plan_position(path, inner);
            tails.add(i / group, std::move(path), inner);
        }
        std::vector<BatchSlot> chunks(work.size());
        // Per shard: the order of the read's cache hits and answered requests, and the
        // chunks withheld from publication until the shard is known unchanged.
        struct ShardCheck {
            std::uint64_t last_hit = 0, last_payload = 0;
            bool exposed = false;
            std::vector<std::size_t> withheld;  // items
        };
        struct Withheld { ChunkPtr chunk, payload; };
        std::mutex check_mutex;
        std::uint64_t check_seq = 0;
        std::vector<ShardCheck> checks(tails.shards.size());
        std::vector<Withheld> withheld(work.size());
        const auto note_hit = [&](std::size_t i) {
            std::lock_guard lock(check_mutex);
            checks[tails.shard_of[i]].last_hit = ++check_seq;
        };
        const auto publish = [&](std::size_t i) {
            const auto k = chunks[i].key;
            const auto chunk = withheld[i].chunk, payload = withheld[i].payload;
            const std::size_t bytes = chunk->size() + (payload == chunk ? 0 : payload->size());
            queue_write(k, chunk, bytes, [this, k, chunk, payload] { store(k, *chunk, *payload); });
            if (cache_) cache_->put(spec_.identity + "|" + k, chunk);
        };
        // Requests one batch of a group's chunks in coalesced ranges. `left`: chunks other
        // groups left to this one. They are claimed again, unless another reader loads them
        // then, and looked up again under the claim. `exposed`: the shards this request reads
        // before other groups of the read have looked them up.
        const auto request = [&](const std::vector<std::size_t>& part, bool left,
                                 const std::vector<std::size_t>& exposed) {
            if (part.empty())
                return;
            std::vector<std::size_t> sent;
            try {
                std::vector<std::string> keys;
                for (const auto i : part) {
                    if (left)
                        if (auto claim = channel_policy_->reads.acquire(flight_key(spec_.identity + "|" + chunks[i].key));
                            claim.owner()) {
                            const auto ck = spec_.identity + "|" + chunks[i].key;
                            bool skipped_store = false;
                            auto value = cached_chunk(work[i].idx, chunks[i].key, ck);
                            if (!value)
                                value = disk_chunk(chunks[i].key, ck, false, skipped_store);
                            if (value) {
                                const auto loaded = claim.resolve([&] { return chunk_result(true, *value); });
                                apply(loaded->whole, work[i], out_strides, op, output);
                                note_hit(i);
                                continue;
                            }
                            chunks[i].claim.emplace(std::move(claim));
                        }
                    keys.push_back(chunks[i].key);
                    sent.push_back(i);
                }
                if (keys.empty())
                    return;
                std::uint64_t send;
                {
                    std::lock_guard lock(check_mutex);
                    send = ++check_seq;
                }
                std::vector<std::size_t> holding;  // exposed shards whose withheld chunk is taken
                source_->read_batch(keys, *pool_, [&](std::size_t j, ZarrStorage::BatchChunkResult result) {
                    const auto i = sent[j];
                    auto& slot = chunks[i];
                    if (result.error) {
                        fail_slot(slot, result.error);
                        return;
                    }
                    try {
                        const auto s = tails.shard_of[i];
                        const bool is_exposed = std::find(exposed.begin(), exposed.end(), s) != exposed.end();
                        if (result.found) {
                            std::lock_guard lock(check_mutex);
                            checks[s].last_payload = std::max(checks[s].last_payload, send);
                            if (is_exposed)
                                checks[s].exposed = true;
                        }
                        const auto produce = [&] {
                            ChunkPtr payload;
                            auto chunk = fetched(slot.key, std::move(result.body), result.found,
                                                 result.found ? &payload : nullptr);
                            bool hold = false;
                            if (chunk && is_exposed) {
                                bool need_hold = false;
                                {
                                    std::lock_guard lock(check_mutex);
                                    need_hold = std::find(holding.begin(), holding.end(), s) == holding.end();
                                }
                                if (need_hold && !cached_anywhere(slot.key)) {
                                    std::lock_guard lock(check_mutex);
                                    if (std::find(holding.begin(), holding.end(), s) == holding.end()) {
                                        holding.push_back(s);
                                        checks[s].withheld.push_back(i);
                                        hold = true;
                                    }
                                }
                            }
                            if (hold) {
                                withheld[i] = {chunk, payload};
                            } else {
                                if (chunk) {
                                    const std::size_t bytes = chunk->size() + (payload == chunk ? 0 : payload->size());
                                    queue_write(slot.key, chunk, bytes,
                                                [this, k = slot.key, chunk, payload] { store(k, *chunk, *payload); });
                                }
                                if (cache_) cache_->put(spec_.identity + "|" + slot.key, chunk);
                            }
                            return chunk_result(true, std::move(chunk), std::move(result.revision));
                        };
                        const auto loaded = slot.claim ? slot.claim->resolve(produce) : produce();
                        slot.claim.reset();
                        apply(loaded->whole, work[i], out_strides, op, output);
                    } catch (...) {
                        fail_slot(slot, std::current_exception());
                    }
                }, &session);
            } catch (...) {
                const auto error = std::current_exception();
                for (const auto i : sent)
                    fail_slot(chunks[i], error);
            }
        };
        pool_->parallel_for((work.size() + group - 1) / group, [&](std::size_t g) {
            tails.start(g);
            const auto first = g * group, last = std::min(work.size(), first + group);
            BatchTails::Part part;
            try {
                pool_->parallel_for(last - first, [&](std::size_t j) {
                    auto& slot = chunks[first + j];
                    const auto& w = work[first + j];
                    try {
                        slot.key = key(w.idx);
                        const auto ck = spec_.identity + "|" + slot.key;
                        if (serve_local(w, slot.key, ck, false, false, out_strides, op, output)) {
                            note_hit(first + j);
                            return;
                        }
                        if (auto value = cached_chunk(w.idx, slot.key, ck)) {
                            apply(*value, w, out_strides, op, output);
                            note_hit(first + j);
                            return;
                        }
                        auto& claim = slot.claim.emplace(channel_policy_->reads.acquire(flight_key(ck)));
                        if (!claim.owner())
                            return;  // another reader is loading it
                        bool skipped_store = false;
                        auto value = cached_chunk(w.idx, slot.key, ck);
                        if (!value)
                            value = disk_chunk(slot.key, ck, false, skipped_store);
                        if (!value)
                            return;  // read below
                        const auto loaded = claim.resolve([&] { return chunk_result(true, *value); });
                        slot.claim.reset();
                        apply(loaded->whole, w, out_strides, op, output);
                        note_hit(first + j);
                    } catch (...) {
                        fail_slot(slot, std::current_exception());
                    }
                });
                std::vector<std::size_t> owned;
                for (auto i = first; i < last; ++i)
                    if (chunks[i].claim && chunks[i].claim->owner())
                        owned.push_back(i);
                part = tails.settle(g, first, last, owned, [&](std::size_t i) { leave(chunks[i]); });
            } catch (...) {
                // The groups waiting for this one's lookups go on; its error is the read's.
                const auto error = std::current_exception();
                for (auto i = first; i < last; ++i)
                    if (!chunks[i].left) fail_slot(chunks[i], error);
                tails.abandon(g);
                return;
            }
            // The tails left to this group are looked up, in every cache layer, before its own
            // request, so that request also orders any tail hit.
            std::vector<std::size_t> left;
            for (const auto i : part.tails) {
                auto& slot = chunks[i];
                const auto& w = work[i];
                try {
                    const auto ck = spec_.identity + "|" + slot.key;
                    if (serve_local(w, slot.key, ck, false, false, out_strides, op, output)) {
                        note_hit(i);
                        continue;
                    }
                    bool skipped_store = false;
                    auto value = cached_chunk(w.idx, slot.key, ck);
                    if (!value)
                        value = disk_chunk(slot.key, ck, false, skipped_store);
                    if (value) {
                        apply(*value, w, out_strides, op, output);
                        note_hit(i);
                        continue;
                    }
                } catch (...) {
                    fail_slot(slot, std::current_exception());
                    continue;
                }
                left.push_back(i);
            }
            request(part.own, false, part.exposed);
            request(left, true, {});
        });
        if (std::any_of(chunks.begin(), chunks.end(), [](const BatchSlot& slot) { return bool(slot.claim); })) {
            pool_->parallel_for(work.size(), [&](std::size_t i) {
                auto& slot = chunks[i];
                if (!slot.claim)
                    return;
                try {
                    bool revisioned = false;
                    const auto [found, chunk] = full_span(work[i].idx, false, &session, std::move(slot.claim), &revisioned);
                    slot.claim.reset();
                    if (!revisioned)  // a fill with no revision: a cache hit
                        note_hit(i);
                    if (found)
                        apply(chunk, work[i], out_strides, op, output);
                } catch (...) {
                    slot.claim.reset();
                    slot.error = std::current_exception();
                }
            });
        }
        // Checks each shard that needs it, then publishes the withheld chunks of every shard
        // not known to have changed. A failed read sends no check: the withheld chunks of a
        // shard that needed one stay unpublished.
        const auto changed_error = [](const std::exception_ptr& error) {
            try {
                std::rethrow_exception(error);
            } catch (const HttpRangeChanged&) {
                return true;
            } catch (...) {
                return false;
            }
        };
        const bool failed = std::any_of(chunks.begin(), chunks.end(), [](const BatchSlot& slot) { return bool(slot.error); });
        std::exception_ptr check_error;
        for (std::size_t s = 0; s < checks.size(); ++s) {
            auto& check = checks[s];
            if (!check.exposed && check.withheld.empty())
                continue;
            bool changed = false;
            for (std::size_t i = 0; i < chunks.size() && !changed; ++i)
                changed = tails.shard_of[i] == s && chunks[i].error && changed_error(chunks[i].error);
            if (!changed && check.exposed && check.last_hit > check.last_payload) {
                if (failed) {
                    changed = true;  // not checked
                } else {
                    // The withheld chunk is the byte to check, unless another reader cached it
                    // meanwhile: then the index region's first byte.
                    std::optional<std::size_t> inner;
                    for (const auto i : check.withheld)
                        if (!cached_anywhere(chunks[i].key)) {
                            inner = tails.inner_of[i];
                            break;
                        }
                    try {
                        source_->check_shard(tails.paths[s], inner, session);
                    } catch (...) {
                        changed = true;
                        if (!check_error)
                            check_error = std::current_exception();
                    }
                }
            }
            if (!changed)
                for (const auto i : check.withheld)
                    publish(i);
        }
        for (const auto& slot : chunks)
            if (slot.error) std::rethrow_exception(slot.error);
        if (check_error)
            std::rethrow_exception(check_error);
    }

    // Whether any cache this reader shares holds chunk `k`: memory, a queued write, or a file
    // or missing marker in a disk layer.
    bool cached_anywhere(const std::string& k)
    {
        if (cache_ && cache_->get(spec_.identity + "|" + k).first)
            return true;
        if (writes_ && writes_->pending(k).first)
            return true;
        for (const auto& l : spec_.layers)
            if (exists(l.root + "/" + k) || exists(marker_path(l, k)))
                return true;
        return false;
    }

    // An offline miss is reader-local evidence, never shared source absence.
    void offline_miss(const Index& idx)
    {
        std::lock_guard lock(miss_mutex_);
        if (misses_.insert(idx).second)
            ++stats_.offline_misses;
    }

    // A chunk this reader already holds: memory cache, offline miss or queued write.
    std::optional<ChunkPtr> cached_chunk(const Index& idx,const std::string& k,const std::string& ck)
    {
        if(cache_) {
            auto entry=cache_->get(ck);
            if(entry.first){++stats_.memory_hits;return entry.second;}
        }
        if(spec_.offline){
            std::lock_guard lock(miss_mutex_);
            if(misses_.contains(idx))return ChunkPtr{};
        }
        if(writes_) {
            auto entry=writes_->pending(k);
            if(entry.first){++stats_.pending_hits;return entry.second;}
        }
        return std::nullopt;
    }

    // A chunk from the first disk layer that holds it, also put in the memory cache.
    std::optional<ChunkPtr> disk_chunk(const std::string& k,const std::string& ck,bool cached_only,bool& skipped_store)
    {
        for(std::size_t li=0;li<spec_.layers.size();++li) {
            if(cached_only&&spec_.layers[li].kind=="array"){skipped_store=true;continue;}
            if(auto value=[&]{const DiskActivity disk(spec_.activity.get());return read_layer_chunk(li,k);}()) {
                disk_hit();
                if(cache_)cache_->put(ck,*value);
                return value;
            }
        }
        return std::nullopt;
    }

    // All whole-chunk loads, including local decoded layers, share the same
    // per-key producer as selected-plane loads. Hot hits bypass coordination.
    // `joined` is a claim on another reader's load of this chunk, taken by run_batched.
    // `revisioned`: set when the chunk returned is a payload with a known shard revision.
    std::pair<bool,ChunkPtr> full_span(const Index& idx,bool cached_only,ZarrStorage::ReadSession* session=nullptr,
                                       std::optional<FlightClaim> joined={},bool* revisioned=nullptr)
    {
        const auto k=key(idx),ck=spec_.identity+"|"+k;
        if(revisioned)*revisioned=false;
        if(!joined)if(auto value=cached_chunk(idx,k,ck))return {true,*value};
        for(;;) {
            const auto produce=[&]()->std::shared_ptr<const ChunkLoad> {
                if(auto value=cached_chunk(idx,k,ck))return chunk_result(true,*value);
                bool skipped_store=false;
                if(auto value=disk_chunk(k,ck,cached_only,skipped_store))return chunk_result(true,*value);
                if(cached_only&&(skipped_store||http_||source_||spec_.compute||spec_.offline))
                    return chunk_result(false);
                if(spec_.offline) {
                    if(spec_.offline_fill){offline_miss(idx);return chunk_result(true);}
                    throw CacheMiss("chunk "+k+" of "+spec_.identity+" is not in the disk cache (offline)");
                }
                if(!http_&&!source_&&!spec_.compute)return chunk_result(true);
                ShardRevision fetched_rev;
                auto value=spec_.compute?compute_now(idx,k):fetch_now(k,session,&fetched_rev);
                if(cache_)cache_->put(ck,value);
                return chunk_result(true,std::move(value),std::move(fetched_rev));
            };
            std::shared_ptr<const ChunkLoad> loaded;
            if(spec_.caller_thread_only)loaded=produce();
            else {
                auto claim=joined?std::move(*joined):channel_policy_->reads.acquire(flight_key(ck));
                joined.reset();
                if(cached_only&&!claim.owner())return {false,nullptr};
                // A joined load's error is this read's error. A fill that reached the caches
                // while that load ran has no known revision, so it is not used instead.
                loaded=claim.resolve(produce);
            }
            if(!loaded->available) {
                if(cached_only)return {false,nullptr};
                continue;
            }
            if(session&&loaded->shard_revision.valid)  // a payload this read joined
                session->verify_or_bind_committed(loaded->shard_revision);
            if(revisioned)*revisioned=loaded->complete&&loaded->shard_revision.valid;
            if(!loaded->complete) {
                // Channel selection was enabled during an earlier whole read.
                // Reuse the selected result and request only the missing planes.
                if(cache_&&cache_.get()!=loaded->cache.get())
                    for(const auto& c:loaded->channels)if(c.bytes||!spec_.offline)cache_->put(ck+"|channel="+std::to_string(c.index),c.bytes);
                return selected_span(idx,all_channels(),cached_only,nullptr,loaded,session);
            }
            if(cache_&&cache_.get()!=loaded->cache.get()&&(loaded->whole||!spec_.offline))cache_->put(ck,loaded->whole);
            return {true,loaded->whole};
        }
    }

    // A chunk came from a local file (a cache layer or a local store).
    void disk_hit()
    {
        ++stats_.disk_hits;
        if (auto* meter = spec_.activity.get()) ++meter->disk_completed;
    }

    ChunkPtr fetch_now(const std::string& k, ZarrStorage::ReadSession* session = nullptr,
                       ShardRevision* out_revision = nullptr)
    {
        std::vector<std::uint8_t> body;
        bool found;
        if (source_) {
            // A source without a client is a local store: a disk read. A remote
            // one accounts for its own requests.
            const DiskActivity disk(http_ ? nullptr : spec_.activity.get());
            found = source_->read(k, body, out_revision, session);
            if (!http_ && found) disk_hit();
        } else {
            ++stats_.remote_fetches;
            const NetworkActivity net(spec_.activity.get());
            found = http_->get(joinLocation(spec_.remote_url, k), body, chunk_bytes_);
            stats_.remote_bytes += body.size();
        }
        return fetched(k, std::move(body), found);
    }

    // A fetched chunk, decoded (null: not stored), with its cache write queued. With
    // `unqueued_payload`, a stored chunk's write is not queued: the caller publishes the
    // chunk and this payload itself.
    ChunkPtr fetched(const std::string& k, std::vector<std::uint8_t> body, bool found,
                     ChunkPtr* unqueued_payload = nullptr)
    {
        if (!found) {
            ++stats_.remote_missing;
            queue_write(k, nullptr, 64, [this, k] { store_missing(k); });
            return nullptr;
        }
        ChunkPtr chunk;
        ChunkPtr payload;
        try {
            if (remote_codec_ == Codec::Raw) {
                if (body.size() != chunk_bytes_)
                    throw std::runtime_error("body is not one chunk");
                chunk = std::make_shared<const Chunk>(std::move(body));
                payload = chunk;  // the stored bytes are the decoded chunk
            } else {
                auto decoded = std::make_shared<Chunk>(Chunk::Overwrite{},chunk_bytes_);
                decode(remote_codec_, body.data(), body.size(), decoded->data(), chunk_bytes_);
                chunk = std::move(decoded);
                payload = std::make_shared<const Chunk>(std::move(body));
            }
        } catch (const std::exception& error) {  // reads as not stored; nothing is cached on disk
            corrupt((source_ ? spec_.source_root : spec_.remote_url) + "/" + k, error);
            return nullptr;
        }
        if (unqueued_payload) {
            *unqueued_payload = std::move(payload);
            return chunk;
        }
        // The read returns now; the cache file is written (and encoded) in the background.
        const std::size_t bytes = chunk->size() + (payload == chunk ? 0 : payload->size());
        queue_write(k, chunk, bytes, [this, k, chunk, payload] { store(k, *chunk, *payload); });
        return chunk;
    }

    ChunkPtr compute_now(const Index& idx, const std::string& k)
    {
        auto chunk = std::make_shared<Chunk>(chunk_bytes_);
        ++stats_.computed;
        if (!spec_.compute(idx, chunk->data())) {
            queue_write(k, nullptr, 64, [this, k] { store_missing(k); });
            return nullptr;
        }
        ChunkPtr out = std::move(chunk);
        queue_write(k, out, out->size(), [this, k, out] { store(k, *out, *out); });
        return out;
    }

    // Writes a fetched chunk to the write layer in that layer's format. A cache another
    // tool compressed some other way only gets read: raw bytes would corrupt it.
    void store(const std::string& k, const Chunk& decoded, const Chunk& payload)
    {
        if (write_disabled_.load())
            return;
        const LayerSpec& l = spec_.layers[spec_.write_layer];
        try {
            const std::string path = l.root + "/" + k;
            if (codecs_[spec_.write_layer] == Codec::Delta3d) {  // compressed decoded cache
                const std::array<int, 3> shape{static_cast<int>(spec_.chunks[0]), static_cast<int>(spec_.chunks[1]),
                                               static_cast<int>(spec_.chunks[2])};
                auto enc = encode_delta3d(decoded.data(), decoded.size(), shape, spec_.itemsize);
                store_bytes(path, enc.data(), enc.size());
            } else if (codecs_[spec_.write_layer] == Codec::Raw) {
                store_bytes(path, decoded.data(), decoded.size());
            }
        } catch (const std::exception& e) {
            write_failed(e.what());
        }
    }

    void store_bytes(const std::string& path, const std::uint8_t* data, std::size_t size)
    {
        if (spec_.disk_cache)
            spec_.disk_cache->write(path, data, size);
        else
            atomic_write(path, data, size);
    }

    void store_missing(const std::string& k)
    {
        if (write_disabled_.load())
            return;
        const std::string path = marker_path(spec_.layers[spec_.write_layer], k);
        if (path.empty())
            return;
        try {
            atomic_write(path, nullptr, 0);
        } catch (const std::exception& e) {
            write_failed(e.what());
        }
    }

    // Queues a background cache write; over the byte budget it is dropped (the
    // chunk stays memory-only) unless a KeepWrites is alive.
    void queue_write(const std::string& k, ChunkPtr visible, std::size_t bytes, std::function<void()> write)
    {
        if (!writes_ || write_disabled_.load())
            return;
        if (!writes_->submit(k, std::move(visible), bytes, std::move(write), keep_writes_.load() > 0))
            ++stats_.dropped_writes;
    }

    void write_failed(const char* what)
    {
        ++stats_.write_errors;
        write_disabled_ = true;
        std::lock_guard lock(error_mutex_);
        last_write_error_ = what;
    }

    ArraySpec spec_;
    std::shared_ptr<ChannelPolicy> channel_policy_;
    // Offline misses/fills describe this reader's cache layers, not the source.
    // Never broadcast them to an online reader or a different offline cache.
    std::string flight_key(const std::string& key) const {
        return spec_.offline ? key+"|offline:"+std::to_string(reinterpret_cast<std::uintptr_t>(this)) : key;
    }
    std::shared_ptr<MemoryCache> cache_;
    std::shared_ptr<ThreadPool> pool_;  // shared with arrays asking for as many workers
    MapCache maps_;
    std::shared_ptr<HttpClient> http_;
    std::vector<ChunkCodec> codecs_;
    ChunkCodec remote_codec_;
    Index chunk_strides_, grid_;
    std::vector<int> chunk_shift_;
    std::size_t chunk_bytes_ = 0;
    Stats stats_;
    std::unique_ptr<ZarrStorage> source_;
    std::atomic<bool> write_disabled_{false};
    std::atomic<int> keep_writes_{0};
    std::mutex error_mutex_;
    std::string last_write_error_, last_corrupt_;
    mutable std::mutex miss_mutex_;
    std::set<Index> misses_;  // offline_fill
    // Last member: destroyed first, so queued writes finish while everything they use still exists.
    std::unique_ptr<WriteBehind> writes_;
};

}  // namespace vcr
