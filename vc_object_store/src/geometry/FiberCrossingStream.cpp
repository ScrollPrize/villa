#include "vc_object_store/geometry/FiberCrossingStream.hpp"
#include "vc_object_store/ParallelFor.hpp"
#include "FiberTokenGeometry.hpp"
#ifdef VC_OBJECT_STORE_HAS_CUDA
#include "FiberCrossingPoolsCuda.hpp"
#endif

#include <vc_reader/array.hpp>
#include <vc_reader/zarr.hpp>

#include <algorithm>
#include <atomic>
#include <memory>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <thread>
#include <cstring>
#include <future>
#include <numeric>
#include <stdexcept>

namespace vc::geometry {
using namespace token_detail;

namespace {
struct Slab {int64_t z0 = 0, z1 = 0; std::size_t begin = 0, end = 0;};  // token rows; positions in stream order
// Allocates without value-initialising: a slab buffer is fully overwritten by its copy and read (missing chunks
// read as the fill value), so zero-filling tens of gigabytes first on one thread would be wasted; the pages are
// first touched by the reader threads instead.
template<class T>struct Uninitialised : std::allocator<T> {
    template<class U>struct rebind {using other = Uninitialised<U>;};
    Uninitialised() = default;
    template<class U>Uninitialised(const Uninitialised<U>&) noexcept {}
    template<class U>void construct(U* p) noexcept {::new (static_cast<void*>(p)) U;}
    template<class U, class... A>void construct(U* p, A&&... a) {::new (static_cast<void*>(p)) U(std::forward<A>(a)...);}
};
struct Buffer {std::vector<int8_t, Uninitialised<int8_t>> values; std::vector<float, Uninitialised<float>> scale;};
struct BrickRange {std::array<int64_t, 3> origin{}, extent{}; std::size_t begin = 0, end = 0;};  // stream positions
}  // namespace

struct FiberCrossingStream::Impl {
    FiberCrossingSet set;
    std::variant<FiberTokenPools, FiberTokenCrops> features;
    FiberCrossingStreamOptions options;
    Placement at;
    int64_t patch = 1, side = 1;
    vcr::zarr::OpenedArray tokens, scales;
    std::vector<int64_t> order;                    // crossings in stream order
    std::vector<std::array<int64_t, 3>> first;     // their window starts (ZYX tokens)
    std::vector<Slab> slabs;
    std::vector<BrickRange> bricks;
    std::size_t brick = 0;                         // the next brick
    std::size_t brickEnd = 0;                      // the current brick's end position
    std::array<double, 4> seconds{};               // bricks, geometry, device, the device waiting for work
#ifdef VC_OBJECT_STORE_HAS_CUDA
    // With a device, a producer thread walks the bricks and prepares their batches ahead of the device: the
    // work waits in a short queue, so the device is only idle when the CPU cannot keep up.
    struct Work {
        enum class Kind {Brick, Batch, End, Error} kind = Kind::End;
        int slot = 0;                               // brick: its host buffers
        std::array<int64_t, 3> extent{};
        FiberCrossingPoolsCuda::Batch batch;
        std::exception_ptr error;
    };
    std::unique_ptr<FiberCrossingPoolsCuda> device;
    std::thread producer;
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<Work> queue;
    bool slotFree[2] = {true, true};                // a brick's host buffers until it is uploaded
    bool stop = false, finished = false;
    std::size_t returned = 0;                       // crossings handed to the caller
#endif
    std::size_t slab = 0, position = 0;            // current slab (once loaded) and stream position
    bool loaded = false;
    Buffer current, spare;
    std::future<Buffer> pending;

    // Slab k into `b`. The rows slab `k - 1` (in `previous`, when given) already holds are copied, only the
    // rest is read: consecutive slabs share the window rows past each slab's first `step` rows.
    void load(std::size_t k, Buffer& b, const Buffer* previous) const
    {
        const auto& shape = tokens.meta.shape;
        const auto& s = slabs[k];
        const auto plane = std::size_t(shape[1] * shape[2]), channels = std::size_t(shape[3]);
        const auto cells = std::size_t(s.z1 - s.z0) * plane;
        b.values.resize(cells * channels);
        b.scale.resize(cells);
        int64_t from = s.z0;
        if (previous && k > 0 && slabs[k - 1].z1 > s.z0 && slabs[k - 1].z0 <= s.z0) {
            const auto& p = slabs[k - 1];
            const auto rows = std::size_t(std::min(p.z1, s.z1) - s.z0), skip = std::size_t(s.z0 - p.z0);
            // Row by row on the reader threads: one copy of the shared rows is gigabytes per slab.
            vc::objects::parallelFor(rows, options.readerThreads, [&](std::size_t r) {
                std::memcpy(b.values.data() + r * plane * channels,
                            previous->values.data() + (skip + r) * plane * channels, plane * channels);
                std::memcpy(b.scale.data() + r * plane, previous->scale.data() + (skip + r) * plane,
                            plane * sizeof(float));
            });
            from = s.z0 + int64_t(rows);
        }
        if (from >= s.z1) return;
        const auto at = std::size_t(from - s.z0) * plane;
        tokens.array->read_many({vcr::Index{from, 0, 0, 0}}, {vcr::Index{s.z1 - from, shape[1], shape[2], shape[3]}},
                                {reinterpret_cast<std::uint8_t*>(b.values.data() + at * channels)});
        scales.array->read_many_float({vcr::Index{from, 0, 0}}, {vcr::Index{s.z1 - from, shape[1], shape[2]}},
                                      {reinterpret_cast<std::uint8_t*>(b.scale.data() + at)}, scales.meta.type, false);
    }

    // The current slab holds the next crossing (reading the following one meanwhile); false at the end.
    bool ready()
    {
        while (!loaded || position >= slabs[slab].end) {
            const std::size_t k = loaded ? slab + 1 : 0;
            if (k >= slabs.size()) return false;
            if (pending.valid()) {
                auto next = pending.get();
                spare = std::move(current);
                current = std::move(next);
            } else {
                load(k, current, nullptr);
            }
            slab = k;
            position = slabs[k].begin;
            loaded = true;
            if (k + 1 < slabs.size())
                // `current` stays slab k until this load has returned (the next ready() waits for it first).
                pending = std::async(std::launch::async, [this, k, b = std::move(spare)]() mutable {
                    load(k + 1, b, &current);
                    return std::move(b);
                });
        }
        return true;
    }

    TokenBlock block() const
    {
        const auto& shape = tokens.meta.shape;
        const auto& s = slabs[slab];
        return TokenBlock{current.values.data(), current.scale.data(), {s.z0, 0, 0}, {s.z1 - s.z0, shape[1], shape[2]},
                          shape[3]};
    }
};

FiberCrossingStream::FiberCrossingStream(const std::string& embedding, FiberCrossingSet set,
                                         std::vector<int64_t> crossings,
                                         std::variant<FiberTokenPools, FiberTokenCrops> features,
                                         const FiberCrossingStreamOptions& options)
    : impl_(std::make_unique<Impl>())
{
    const std::size_t n = set.inner.size();
    if (set.outer.size() != n || set.anchorInner.size() != 3 * n || set.anchorOuter.size() != 3 * n)
        throw std::invalid_argument("crossing columns differ in length");
    if (set.fiberOffset.empty() || set.fiberXyz.size() != 3 * std::size_t(set.fiberOffset.back()))
        throw std::invalid_argument("packed fiber columns differ");
    if (options.workers < 1) throw std::invalid_argument("invalid crossing stream options");
    const std::size_t workers = options.workers;
    // Every check and every per-crossing step below runs on `workers` threads in fixed chunks.
    constexpr std::size_t kChunk = 1 << 20;
    const auto chunked = [&](std::size_t count, const auto& work) {
        vc::objects::parallelFor((count + kChunk - 1) / kChunk, workers, [&](std::size_t c) {
            const std::size_t end = std::min(count, (c + 1) * kChunk);
            for (std::size_t i = c * kChunk; i < end; ++i) work(i);
        });
    };
    const auto fibers = int64_t(set.fiberOffset.size()) - 1;
    chunked(n, [&](std::size_t i) {
        if (set.inner[i] < 0 || set.inner[i] >= fibers || set.outer[i] < 0 || set.outer[i] >= fibers)
            throw std::invalid_argument("crossing names a fiber outside the packed fibers");
    });
    {
        std::unique_ptr<std::atomic<uint8_t>[]> seen(new std::atomic<uint8_t>[n]);
        chunked(n, [&](std::size_t i) { seen[i].store(0, std::memory_order_relaxed); });
        chunked(crossings.size(), [&](std::size_t j) {
            const auto c = crossings[j];
            if (c < 0 || std::size_t(c) >= n) throw std::invalid_argument("crossing index out of range");
            if (seen[std::size_t(c)].exchange(1, std::memory_order_relaxed))
                throw std::invalid_argument("a crossing is streamed twice");
        });
    }
    if (!(options.levelScale > 0) || options.workers < 1 || options.readerThreads < 1 || options.slabChunkRows < 1)
        throw std::invalid_argument("invalid crossing stream options");
    if (const auto* pools = std::get_if<FiberTokenPools>(&features)) {
        if (pools->window < 1 || !(pools->reach > 0) || pools->masks.empty())
            throw std::invalid_argument("invalid token pools");
        for (const auto& mask : pools->masks)
            if (!(mask.sigmaTokens > 0) || !(mask.t >= 0 && mask.t <= 1))
                throw std::invalid_argument("invalid token pooling mask");
    } else {
        const auto& crops = std::get<FiberTokenCrops>(features);
        if (crops.crop < 1 || !(crops.sigmaTokens > 0)) throw std::invalid_argument("invalid token crops");
    }
    auto& im = *impl_;
    im.set = std::move(set);
    im.features = std::move(features);
    im.options = options;
    im.at = Placement{options.levelScale, options.levelOffset};
    im.patch = embeddingPatch(embedding);
    // Every token is read once, in whole slabs: no memory cache.
    vcr::zarr::OpenOptions open;
    open.threads = options.readerThreads;
    im.tokens = vcr::zarr::openArray(embedding + "/tokens", open);
    im.scales = vcr::zarr::openArray(embedding + "/tokens_scale", open);
    const auto& shape = im.tokens.meta.shape;
    if (shape.size() != 4 || im.tokens.meta.dtype != "|i1") throw std::invalid_argument("tokens must be int8 ZYXC");
    if (im.scales.meta.shape != vcr::Index(shape.begin(), shape.begin() + 3))
        throw std::invalid_argument("tokens_scale must match the token grid");
    const bool pooled = std::holds_alternative<FiberTokenPools>(im.features);
    im.side = pooled ? std::get<FiberTokenPools>(im.features).window : std::get<FiberTokenCrops>(im.features).crop;
    for (int k = 0; k < 3; ++k)
        if (shape[k] < im.side) throw std::invalid_argument("the token grid is smaller than the window");

    // Window starts: pools centred on the inner anchor, crops on the anchors' midpoint.
    std::vector<std::array<int64_t, 3>> first(crossings.size());
    chunked(crossings.size(), [&](std::size_t j) {
        const auto i = std::size_t(crossings[j]);
        auto centre = im.at.level(&im.set.anchorInner[3 * i]);
        if (!pooled) {
            const auto b = im.at.level(&im.set.anchorOuter[3 * i]);
            for (int k = 0; k < 3; ++k) centre[k] = (centre[k] + b[k]) / 2;
        }
        first[j] = windowStart(centre, im.patch, im.side, shape);
    });
    // Stream order: by window start, ties by position in `crossings` (the order a stable sort gives), sorted in
    // parallel (distinct keys: the same order as one sort).
    struct Key {std::array<int64_t, 3> first; std::size_t j;};
    const auto less = [](const Key& a, const Key& b) { return a.first != b.first ? a.first < b.first : a.j < b.j; };
    std::vector<std::vector<Key>> parts((crossings.size() + kChunk - 1) / kChunk);
    vc::objects::parallelFor(parts.size(), workers, [&](std::size_t c) {
        const std::size_t begin = c * kChunk, end = std::min(crossings.size(), begin + kChunk);
        parts[c].reserve(end - begin);
        for (std::size_t j = begin; j < end; ++j) parts[c].push_back({first[j], j});
    });
    std::vector<std::vector<Key>*> pointers;
    for (auto& part : parts) pointers.push_back(&part);
    const auto sorted = vc::objects::parallelSortedConcat(pointers, less, workers);
    im.order.resize(sorted.size());
    im.first.resize(sorted.size());
    chunked(sorted.size(), [&](std::size_t j) {
        im.order[j] = crossings[sorted[j].j];
        im.first[j] = sorted[j].first;
    });
    // A slab holds whole chunk rows of tokens: the windows starting in its first `step` rows.
    const int64_t chunkRows = im.tokens.meta.chunks[0], step = int64_t(options.slabChunkRows) * chunkRows;
    for (std::size_t at = 0; at < im.order.size();) {
        Slab s;
        s.z0 = im.first[at][0] / chunkRows * chunkRows;
        s.z1 = std::min(shape[0], s.z0 + step + im.side);
        s.begin = at;
        while (at < im.order.size() && im.first[at][0] < s.z0 + step) ++at;
        s.end = at;
        im.slabs.push_back(s);
    }
    if (options.cudaDevice >= 0) {
        if (!pooled || !options.brick) throw std::invalid_argument("a CUDA device pools crossings in bricks");
#ifdef VC_OBJECT_STORE_HAS_CUDA
        im.device = std::make_unique<FiberCrossingPoolsCuda>(options.cudaDevice);
#else
        throw std::invalid_argument("vc_object_store was built without CUDA (VC_OBJECT_STORE_WITH_CUDA)");
#endif
        // Within a slab, the crossings of one brick of the plane follow each other.
        const auto step = int64_t(options.brick);
        const auto key = [&](std::size_t j) { return std::array<int64_t, 2>{im.first[j][1] / step, im.first[j][2] / step}; };
        // Slabs are independent: each sorts its own range and collects its own bricks, in parallel.
        std::vector<std::vector<BrickRange>> slabBricks(im.slabs.size());
        vc::objects::parallelFor(im.slabs.size(), workers, [&](std::size_t si) {
            const auto& s = im.slabs[si];
            auto& bricks = slabBricks[si];
            std::vector<std::size_t> at(s.end - s.begin);
            std::iota(at.begin(), at.end(), s.begin);
            std::stable_sort(at.begin(), at.end(), [&](std::size_t a, std::size_t b) { return key(a) < key(b); });
            const std::vector<int64_t> order(im.order.begin() + s.begin, im.order.begin() + s.end);
            const std::vector<std::array<int64_t, 3>> starts(im.first.begin() + s.begin, im.first.begin() + s.end);
            for (std::size_t j = 0; j < at.size(); ++j) {
                im.order[s.begin + j] = order[at[j] - s.begin];
                im.first[s.begin + j] = starts[at[j] - s.begin];
            }
            for (std::size_t j = s.begin; j < s.end;) {
                BrickRange b;
                b.begin = j;
                auto lo = im.first[j], hi = im.first[j];
                for (; j < s.end && key(j) == key(b.begin); ++j)
                    for (int k = 0; k < 3; ++k) {
                        lo[k] = std::min(lo[k], im.first[j][k]);
                        hi[k] = std::max(hi[k], im.first[j][k]);
                    }
                b.end = j;
                b.origin = lo;
                for (int k = 0; k < 3; ++k) b.extent[k] = hi[k] - lo[k] + im.side;
                bricks.push_back(b);
            }
        });
        for (auto& bricks : slabBricks) im.bricks.insert(im.bricks.end(), bricks.begin(), bricks.end());
    }
}

FiberCrossingStream::~FiberCrossingStream()
{
    if (!impl_) return;
#ifdef VC_OBJECT_STORE_HAS_CUDA
    if (impl_->producer.joinable()) {
        {
            std::lock_guard lock(impl_->mutex);
            impl_->stop = true;
        }
        impl_->changed.notify_all();
        impl_->producer.join();
    }
#endif
    if (impl_->pending.valid()) impl_->pending.wait();
}

bool FiberCrossingStream::nextBrick(std::span<int8_t> tokens, std::span<float> scale, FiberCrossingBrick& brick)
{
    auto& im = *impl_;
    if (im.brick >= im.bricks.size()) return false;
    const auto& b = im.bricks[im.brick];
    const auto channels = std::size_t(this->channels());
    const auto cells = std::size_t(b.extent[0] * b.extent[1] * b.extent[2]);
    if (tokens.size() < cells * channels || scale.size() < cells) throw std::invalid_argument("a brick buffer is too small");
    // The brick's crossings are the next of its slab.
    im.position = b.begin;
    if (!im.ready()) throw std::logic_error("a brick lies beyond the last slab");
    im.position = b.begin;
    const auto block = im.block();
    const auto run = std::size_t(b.extent[2]);
    vc::objects::parallelFor(std::size_t(b.extent[0] * b.extent[1]), im.options.workers, [&](std::size_t row) {
        const int64_t z = int64_t(row) / b.extent[1], y = int64_t(row) % b.extent[1];
        const auto cell = block.cell(b.origin[0] + z, b.origin[1] + y, b.origin[2]);
        std::memcpy(tokens.data() + row * run * channels, block.values + cell * channels, run * channels);
        std::memcpy(scale.data() + row * run, block.scale + cell, run * sizeof(float));
    });
    brick.origin = b.origin;
    brick.extent = b.extent;
    brick.crossings = b.end - b.begin;
    im.brickEnd = b.end;
    ++im.brick;
    return true;
}

FiberCrossingGeometry FiberCrossingStream::nextGeometry(std::size_t count)
{
    auto& im = *impl_;
    const auto* spec = std::get_if<FiberTokenPools>(&im.features);
    if (!spec || !im.brick) throw std::logic_error("geometry is of the current brick's crossings");
    const auto& origin = im.bricks[im.brick - 1].origin;
    const std::size_t from = im.position, n = std::min(count, im.brickEnd - from), masks = spec->masks.size();
    // The first mask on the same fiber, connector or point: its segments are the mask's too.
    std::vector<std::size_t> source(masks);
    for (std::size_t m = 0; m < masks; ++m)
        for (source[m] = 0; source[m] < m; ++source[m]) {
            const auto& x = spec->masks[source[m]];
            const auto& y = spec->masks[m];
            if (x.kind == y.kind && (x.kind != FiberTokenMask::Kind::ConnectorPoint || x.t == y.t)) break;
        }
    FiberCrossingGeometry g;
    g.crossing.resize(n);
    g.first.resize(n * 3);
    g.box.resize(n * masks * 6);
    g.range.resize(n * masks * 2);
    std::vector<std::vector<float>> segments(n);
    vc::objects::parallelFor(n, im.options.workers, [&](std::size_t j) {
        const auto i = std::size_t(im.order[from + j]);
        const auto& first = im.first[from + j];
        g.crossing[j] = int64_t(i);
        for (int k = 0; k < 3; ++k) g.first[3 * j + k] = int32_t(first[k] - origin[k]);
        auto& own = segments[j];
        for (std::size_t m = 0; m < masks; ++m) {
            const auto shape = maskShape(im.set, i, first, spec->window, im.patch, spec->masks[m], spec->reach, im.at);
            for (int k = 0; k < 3; ++k) {
                g.box[(j * masks + m) * 6 + k] = int32_t(shape.lo[k]);
                g.box[(j * masks + m) * 6 + 3 + k] = int32_t(shape.n[k]);
            }
            auto* range = &g.range[(j * masks + m) * 2];
            if (source[m] < m) {  // relative to the crossing's own segments, shifted below
                range[0] = g.range[(j * masks + source[m]) * 2];
                range[1] = g.range[(j * masks + source[m]) * 2 + 1];
                continue;
            }
            range[0] = int64_t(own.size() / 6);
            for (const auto& s : shape.segments)
                for (const auto& p : {s.a, s.b})
                    for (int k = 0; k < 3; ++k) own.push_back(float(p[k]));
            range[1] = int64_t(own.size() / 6);
        }
    });
    std::vector<int64_t> start(n + 1, 0);
    for (std::size_t j = 0; j < n; ++j) start[j + 1] = start[j] + int64_t(segments[j].size() / 6);
    g.segment.resize(std::size_t(start[n]) * 6);
    vc::objects::parallelFor(n, im.options.workers, [&](std::size_t j) {
        std::copy(segments[j].begin(), segments[j].end(), g.segment.begin() + start[j] * 6);
        for (std::size_t m = 0; m < masks * 2; ++m) g.range[j * masks * 2 + m] += start[j];
    });
    im.position += n;
    return g;
}

std::array<double, 4> FiberCrossingStream::deviceSeconds() const { return impl_->seconds; }
int64_t FiberCrossingStream::channels() const { return impl_->tokens.meta.shape[3]; }
std::size_t FiberCrossingStream::size() const { return impl_->order.size(); }
std::size_t FiberCrossingStream::remaining() const
{
#ifdef VC_OBJECT_STORE_HAS_CUDA
    if (impl_->device) return impl_->order.size() - impl_->returned;
#endif
    return impl_->order.size() - (impl_->loaded ? impl_->position : 0);
}

std::size_t FiberCrossingStream::nextPools(std::span<int64_t> crossing, std::span<float> pools)
{
    auto& im = *impl_;
    const auto* spec = std::get_if<FiberTokenPools>(&im.features);
    if (!spec) throw std::logic_error("this stream has crops, not pools");
    const auto channels = std::size_t(this->channels()), per = spec->masks.size() * channels;
    if (pools.size() < crossing.size() * per) throw std::invalid_argument("the pool buffer is too small");
    if (crossing.empty()) return 0;
#ifdef VC_OBJECT_STORE_HAS_CUDA
    if (im.device) {
        using Clock = std::chrono::steady_clock;
        const auto seconds = [](Clock::time_point from) { return std::chrono::duration<double>(Clock::now() - from).count(); };
        if (!im.producer.joinable()) {
            // Bricks and batches of `batch` crossings, in stream order, until the end or an error.
            im.producer = std::thread([this, &im, spec, channels, batch = crossing.size(), seconds] {
                using Kind = Impl::Work::Kind;
                const auto push = [&](Impl::Work work) {
                    std::unique_lock lock(im.mutex);
                    im.changed.wait(lock, [&] { return im.stop || im.queue.size() < 3; });
                    if (im.stop) return false;
                    im.queue.push_back(std::move(work));
                    im.changed.notify_all();
                    return true;
                };
                try {
                    std::vector<float> sigma;
                    for (const auto& mask : spec->masks) sigma.push_back(float(mask.sigmaTokens));
                    for (std::size_t b = 0; b < im.bricks.size(); ++b) {
                        Impl::Work work;
                        work.kind = Kind::Brick;
                        work.slot = int(b % 2);
                        {
                            std::unique_lock lock(im.mutex);
                            im.changed.wait(lock, [&] { return im.stop || im.slotFree[work.slot]; });
                            if (im.stop) return;
                            im.slotFree[work.slot] = false;
                        }
                        const auto& extent = im.bricks[b].extent;
                        const auto cells = std::size_t(extent[0] * extent[1] * extent[2]);
                        auto started = Clock::now();
                        FiberCrossingBrick brick;
                        nextBrick(im.device->tokens(work.slot, cells, channels), im.device->scale(work.slot, cells), brick);
                        work.extent = brick.extent;
                        im.seconds[0] += seconds(started);
                        if (!push(std::move(work))) return;
                        while (im.position < im.brickEnd) {
                            started = Clock::now();
                            Impl::Work next;
                            next.kind = Kind::Batch;
                            next.batch = FiberCrossingPoolsCuda::prepare(nextGeometry(batch), sigma, im.patch, float(spec->reach));
                            im.seconds[1] += seconds(started);
                            if (!push(std::move(next))) return;
                        }
                    }
                    push({});
                } catch (...) {
                    Impl::Work failed;
                    failed.kind = Kind::Error;
                    failed.error = std::current_exception();
                    push(std::move(failed));
                }
            });
        }
        while (!im.finished) {
            Impl::Work work;
            {
                const auto started = Clock::now();
                std::unique_lock lock(im.mutex);
                im.changed.wait(lock, [&] { return !im.queue.empty(); });
                work = std::move(im.queue.front());
                im.queue.pop_front();
                im.changed.notify_all();
                im.seconds[3] += seconds(started);
            }
            using Kind = Impl::Work::Kind;
            const auto started = Clock::now();
            if (work.kind == Kind::Error) {
                im.finished = true;
                std::rethrow_exception(work.error);
            } else if (work.kind == Kind::End) {
                im.finished = true;
            } else if (work.kind == Kind::Brick) {
                im.device->upload(work.slot, work.extent, channels);
                {
                    std::lock_guard lock(im.mutex);
                    im.slotFree[work.slot] = true;
                }
                im.changed.notify_all();
                im.seconds[2] += seconds(started);
            } else {
                const auto& ids = work.batch.geometry.crossing;
                if (ids.size() > crossing.size()) throw std::invalid_argument("a later batch is smaller than the first");
                im.device->pool(work.batch, im.patch, float(spec->reach), pools);
                std::copy(ids.begin(), ids.end(), crossing.begin());
                im.seconds[2] += seconds(started);
                im.returned += ids.size();
                return ids.size();
            }
        }
        return 0;
    }
#endif
    if (!im.ready()) return 0;
    const std::size_t count = std::min(crossing.size(), im.slabs[im.slab].end - im.position), from = im.position;
    const auto block = im.block();
    vc::objects::parallelFor(count, im.options.workers, [&](std::size_t j) {
        thread_local PoolScratch scratch;
        const auto i = std::size_t(im.order[from + j]);
        crossing[j] = int64_t(i);
        poolCrossing(im.set, i, im.first[from + j], spec->window, im.patch, spec->masks, spec->reach, im.at, block,
                     pools.data() + j * per, scratch);
    });
    im.position += count;
    return count;
}

std::size_t FiberCrossingStream::nextCrops(std::span<int64_t> crossing, std::span<int8_t> tokens,
                                           std::span<float> scale, std::span<float> geometry)
{
    auto& im = *impl_;
    const auto* spec = std::get_if<FiberTokenCrops>(&im.features);
    if (!spec) throw std::logic_error("this stream has pools, not crops");
    const int64_t crop = spec->crop;
    const auto channels = std::size_t(this->channels()), cells = std::size_t(crop * crop * crop);
    if (tokens.size() < crossing.size() * cells * channels || scale.size() < crossing.size() * cells
        || geometry.size() < crossing.size() * cells * 6)
        throw std::invalid_argument("a crop buffer is too small");
    if (crossing.empty() || !im.ready()) return 0;
    const std::size_t count = std::min(crossing.size(), im.slabs[im.slab].end - im.position), from = im.position;
    const auto block = im.block();
    vc::objects::parallelFor(count, im.options.workers, [&](std::size_t j) {
        const auto i = std::size_t(im.order[from + j]);
        const auto& f = im.first[from + j];
        crossing[j] = int64_t(i);
        int8_t* t = tokens.data() + j * cells * channels;
        float* s = scale.data() + j * cells;
        for (int64_t z = 0; z < crop; ++z)
            for (int64_t y = 0; y < crop; ++y) {
                const auto cell = block.cell(f[0] + z, f[1] + y, f[2]);
                const auto row = std::size_t((z * crop + y) * crop);
                std::memcpy(t + row * channels, block.values + cell * channels, std::size_t(crop) * channels);
                std::memcpy(s + row, block.scale + cell, std::size_t(crop) * sizeof(float));
            }
        cropGeometry(im.set, i, f, crop, im.patch, spec->sigmaTokens, im.at, geometry.data() + j * cells * 6);
    });
    im.position += count;
    return count;
}

}  // namespace vc::geometry
