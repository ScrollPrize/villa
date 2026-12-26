#include "vc_object_store/geometry/FiberCrossingSampler.hpp"
#include "vc_object_store/ParallelFor.hpp"
#include "FiberTokenGeometry.hpp"

#include <vc_reader/array.hpp>
#include <vc_reader/cache.hpp>
#include <vc_reader/zarr.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <optional>
#include <stdexcept>

namespace vc::geometry {
using namespace token_detail;

struct FiberCrossingSampler::Impl {
    FiberCrossingSet set;
    double s = 1, o = 0;
    int64_t patch = 1;
    std::size_t workers = 1;
    vcr::zarr::OpenedArray tokens, scales;
    std::optional<vcr::zarr::OpenedArray> dense;
};

FiberCrossingSampler::FiberCrossingSampler(const std::string& embedding, FiberCrossingSet set, double levelScale,
                                           double levelOffset, std::size_t workers, std::size_t readerThreads,
                                           double memoryFraction)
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
    if (!(levelScale > 0) || workers < 1 || readerThreads < 1)
        throw std::invalid_argument("invalid crossing sampler options");
    auto& im = *impl_;
    im.set = std::move(set);
    im.s = levelScale;
    im.o = levelOffset;
    im.workers = workers;
    im.patch = embeddingPatch(embedding);
    vcr::cache::ProcessCacheSettings caches;
    caches.memoryAvailableFraction = memoryFraction;
    vcr::cache::configureProcessCaches(caches);
    vcr::zarr::OpenOptions open;
    open.memoryCache = vcr::cache::processMemoryCache();
    open.threads = readerThreads;
    im.tokens = vcr::zarr::openArray(embedding + "/tokens", open);
    im.scales = vcr::zarr::openArray(embedding + "/tokens_scale", open);
    if (im.tokens.meta.shape.size() != 4 || im.tokens.meta.dtype != "|i1")
        throw std::invalid_argument("tokens must be int8 ZYXC");
    if (std::filesystem::exists(embedding + "/dense")) {
        im.dense = vcr::zarr::openArray(embedding + "/dense", open);
        if (im.dense->meta.shape.size() != 4 || im.dense->meta.dtype != "|i1")
            throw std::invalid_argument("dense must be int8 ZYXC");
    }
}

FiberCrossingSampler::~FiberCrossingSampler() = default;

std::size_t FiberCrossingSampler::size() const { return impl_->set.inner.size(); }

TokenCropBatch FiberCrossingSampler::tokenCrops(std::span<const int64_t> crossings, int64_t crop,
                                                double sigmaTokens) const
{
    const auto& im = *impl_;
    const auto& shape = im.tokens.meta.shape;
    if (crop < 1 || !(sigmaTokens > 0)) throw std::invalid_argument("invalid token crop options");
    for (int k = 0; k < 3; ++k)
        if (shape[k] < crop) throw std::invalid_argument("the token grid is smaller than the crop");
    for (auto c : crossings)
        if (c < 0 || std::size_t(c) >= size()) throw std::invalid_argument("crossing index out of range");
    const int64_t channels = shape[3], P = im.patch;
    const auto cells = std::size_t(crop * crop * crop);
    TokenCropBatch out;
    out.channels = channels;
    out.tokens.resize(crossings.size() * cells * std::size_t(channels));
    out.scale.resize(crossings.size() * cells);
    out.geometry.resize(crossings.size() * cells * 6);
    const Placement at{im.s, im.o};
    vc::objects::parallelFor(crossings.size(), im.workers, [&](std::size_t b) {
        const auto i = std::size_t(crossings[b]);
        auto mid = at.level(&im.set.anchorInner[3 * i]);
        const auto outer = at.level(&im.set.anchorOuter[3 * i]);
        for (int k = 0; k < 3; ++k) mid[k] = (mid[k] + outer[k]) / 2;
        const auto first = windowStart(mid, P, crop, shape);
        im.tokens.array->read_many({vcr::Index{first[0], first[1], first[2], 0}}, {vcr::Index{crop, crop, crop, channels}},
                                   {reinterpret_cast<std::uint8_t*>(out.tokens.data() + b * cells * std::size_t(channels))});
        im.scales.array->read_many_float({vcr::Index{first[0], first[1], first[2]}}, {vcr::Index{crop, crop, crop}},
                                         {reinterpret_cast<std::uint8_t*>(out.scale.data() + b * cells)},
                                         im.scales.meta.type, false);
        cropGeometry(im.set, i, first, crop, P, sigmaTokens, at, out.geometry.data() + b * cells * 6);
    });
    return out;
}

DenseRayBatch FiberCrossingSampler::denseRays(std::span<const int64_t> crossings, int64_t samples, double from,
                                              double to) const
{
    const auto& im = *impl_;
    if (!im.dense) throw std::runtime_error("the embedding has no dense array");
    if (samples < 2 || !std::isfinite(from) || !std::isfinite(to)) throw std::invalid_argument("invalid dense ray options");
    for (auto c : crossings)
        if (c < 0 || std::size_t(c) >= size()) throw std::invalid_argument("crossing index out of range");
    const auto& shape = im.dense->meta.shape;
    const int64_t channels = shape[3];
    DenseRayBatch out;
    out.channels = channels;
    out.values.resize(crossings.size() * std::size_t(samples * channels));
    vc::objects::parallelFor(crossings.size(), im.workers, [&](std::size_t b) {
        const auto i = std::size_t(crossings[b]);
        const Placement at{im.s, im.o};
        const auto a = at.level(&im.set.anchorInner[3 * i]), bb = at.level(&im.set.anchorOuter[3 * i]);
        std::vector<int64_t> coords(std::size_t(samples * channels * 4));
        for (int64_t k = 0; k < samples; ++k) {
            const double t = from + (to - from) * double(k) / double(samples - 1);
            std::array<int64_t, 3> zyx{};
            for (int d = 0; d < 3; ++d)
                zyx[d] = std::clamp<int64_t>(int64_t(std::llround(a[2 - d] + t * (bb[2 - d] - a[2 - d]))), 0, shape[d] - 1);
            for (int64_t c = 0; c < channels; ++c) {
                auto* q = &coords[std::size_t((k * channels + c) * 4)];
                q[0] = zyx[0]; q[1] = zyx[1]; q[2] = zyx[2]; q[3] = c;
            }
        }
        im.dense->array->read_points(coords.data(), std::size_t(samples * channels),
                                     reinterpret_cast<std::uint8_t*>(out.values.data() + b * std::size_t(samples * channels)));
    });
    return out;
}

}  // namespace vc::geometry
