#include "vc_object_store/geometry/FiberCrossingStream.hpp"
#include "vc_object_store/ParallelFor.hpp"
#include "FiberTokenGeometry.hpp"

#include <vc_reader/array.hpp>
#include <vc_reader/zarr.hpp>

#include <algorithm>
#include <cstring>
#include <future>
#include <numeric>
#include <stdexcept>

namespace vc::geometry {
using namespace token_detail;

namespace {
struct Slab {int64_t z0 = 0, z1 = 0; std::size_t begin = 0, end = 0;};  // token rows; positions in stream order
struct Buffer {std::vector<int8_t> values; std::vector<float> scale;};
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
    std::size_t slab = 0, position = 0;            // current slab (once loaded) and stream position
    bool loaded = false;
    Buffer current, spare;
    std::future<Buffer> pending;

    void load(std::size_t k, Buffer& b) const
    {
        const auto& shape = tokens.meta.shape;
        const auto& s = slabs[k];
        const auto cells = std::size_t((s.z1 - s.z0) * shape[1] * shape[2]);
        b.values.resize(cells * std::size_t(shape[3]));
        b.scale.resize(cells);
        tokens.array->read_many({vcr::Index{s.z0, 0, 0, 0}}, {vcr::Index{s.z1 - s.z0, shape[1], shape[2], shape[3]}},
                                {reinterpret_cast<std::uint8_t*>(b.values.data())});
        scales.array->read_many_float({vcr::Index{s.z0, 0, 0}}, {vcr::Index{s.z1 - s.z0, shape[1], shape[2]}},
                                      {reinterpret_cast<std::uint8_t*>(b.scale.data())}, scales.meta.type, false);
    }

    // The current slab holds the next crossing (reading the following one meanwhile); false at the end.
    bool ready()
    {
        while (!loaded || position >= slabs[slab].end) {
            const std::size_t k = loaded ? slab + 1 : 0;
            if (k >= slabs.size()) return false;
            if (pending.valid()) {
                spare = std::move(current);
                current = pending.get();
            } else {
                load(k, current);
            }
            slab = k;
            position = slabs[k].begin;
            loaded = true;
            if (k + 1 < slabs.size())
                pending = std::async(std::launch::async, [this, k, b = std::move(spare)]() mutable {
                    load(k + 1, b);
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
    const auto fibers = int64_t(set.fiberOffset.size()) - 1;
    for (std::size_t i = 0; i < n; ++i)
        if (set.inner[i] < 0 || set.inner[i] >= fibers || set.outer[i] < 0 || set.outer[i] >= fibers)
            throw std::invalid_argument("crossing names a fiber outside the packed fibers");
    std::vector<bool> seen(n, false);
    for (const auto c : crossings) {
        if (c < 0 || std::size_t(c) >= n) throw std::invalid_argument("crossing index out of range");
        if (seen[std::size_t(c)]) throw std::invalid_argument("a crossing is streamed twice");
        seen[std::size_t(c)] = true;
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
    for (std::size_t j = 0; j < crossings.size(); ++j) {
        const auto i = std::size_t(crossings[j]);
        auto centre = im.at.level(&im.set.anchorInner[3 * i]);
        if (!pooled) {
            const auto b = im.at.level(&im.set.anchorOuter[3 * i]);
            for (int k = 0; k < 3; ++k) centre[k] = (centre[k] + b[k]) / 2;
        }
        first[j] = windowStart(centre, im.patch, im.side, shape);
    }
    std::vector<std::size_t> sorted(crossings.size());
    std::iota(sorted.begin(), sorted.end(), std::size_t(0));
    std::stable_sort(sorted.begin(), sorted.end(), [&](std::size_t a, std::size_t b) { return first[a] < first[b]; });
    im.order.resize(sorted.size());
    im.first.resize(sorted.size());
    for (std::size_t j = 0; j < sorted.size(); ++j) {
        im.order[j] = crossings[sorted[j]];
        im.first[j] = first[sorted[j]];
    }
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
}

FiberCrossingStream::~FiberCrossingStream()
{
    if (impl_ && impl_->pending.valid()) impl_->pending.wait();
}

int64_t FiberCrossingStream::channels() const { return impl_->tokens.meta.shape[3]; }
std::size_t FiberCrossingStream::size() const { return impl_->order.size(); }
std::size_t FiberCrossingStream::remaining() const
{
    return impl_->order.size() - (impl_->loaded ? impl_->position : 0);
}

std::size_t FiberCrossingStream::nextPools(std::span<int64_t> crossing, std::span<float> pools)
{
    auto& im = *impl_;
    const auto* spec = std::get_if<FiberTokenPools>(&im.features);
    if (!spec) throw std::logic_error("this stream has crops, not pools");
    const auto channels = std::size_t(this->channels()), per = spec->masks.size() * channels;
    if (pools.size() < crossing.size() * per) throw std::invalid_argument("the pool buffer is too small");
    if (crossing.empty() || !im.ready()) return 0;
    const std::size_t count = std::min(crossing.size(), im.slabs[im.slab].end - im.position), from = im.position;
    const auto block = im.block();
    vc::objects::parallelFor(count, im.options.workers, [&](std::size_t j) {
        thread_local std::vector<double> d2;
        thread_local std::vector<float> sum;
        const auto i = std::size_t(im.order[from + j]);
        crossing[j] = int64_t(i);
        poolCrossing(im.set, i, im.first[from + j], spec->window, im.patch, spec->masks, spec->reach, im.at, block,
                     pools.data() + j * per, d2, sum);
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
