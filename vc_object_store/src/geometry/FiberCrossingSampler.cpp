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

    // Level-0 XYZ -> level voxel XYZ.
    std::array<double, 3> level(const double* xyz) const
    {
        return {(xyz[0] - o) / s, (xyz[1] - o) / s, (xyz[2] - o) / s};
    }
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
    const double sigma = sigmaTokens * P, half = (P - 1) / 2.0;
    vc::objects::parallelFor(crossings.size(), im.workers, [&](std::size_t b) {
        const auto i = std::size_t(crossings[b]);
        const double* A = &im.set.anchorInner[3 * i];
        const double* B = &im.set.anchorOuter[3 * i];
        const auto a = im.level(A), bb = im.level(B);
        std::array<double, 3> mid{};  // level voxel XYZ
        for (int k = 0; k < 3; ++k) mid[k] = (a[k] + bb[k]) / 2;
        std::array<int64_t, 3> first{};  // ZYX tokens
        for (int k = 0; k < 3; ++k)
            first[k] = std::clamp<int64_t>(int64_t(std::floor(mid[2 - k] / P)) - crop / 2, 0, shape[k] - crop);
        im.tokens.array->read_many({vcr::Index{first[0], first[1], first[2], 0}}, {vcr::Index{crop, crop, crop, channels}},
                                   {reinterpret_cast<std::uint8_t*>(out.tokens.data() + b * cells * std::size_t(channels))});
        im.scales.array->read_many_float({vcr::Index{first[0], first[1], first[2]}}, {vcr::Index{crop, crop, crop}},
                                         {reinterpret_cast<std::uint8_t*>(out.scale.data() + b * cells)},
                                         im.scales.meta.type, false);
        // Window ZYX voxels (relative to the crop's first token).
        const auto local = [&](const double* xyz) {
            const auto v = im.level(xyz);
            return Vec{v[2] - double(first[0] * P), v[1] - double(first[1] * P), v[0] - double(first[2] * P)};
        };
        const double size = double(crop * P), ball = size * std::sqrt(3.0) / 2 + 8;
        const Vec centre{size / 2, size / 2, size / 2};
        const std::array<std::vector<Segment>, 3> lines{
            windowPolyline(im.set.fiberOffset, im.set.fiberXyz, im.set.inner[i], local, centre, ball),
            windowPolyline(im.set.fiberOffset, im.set.fiberXyz, im.set.outer[i], local, centre, ball),
            std::vector<Segment>{{local(A), local(B)}}};
        // Crossing frame (window ZYX): z along the connector, x along the inner fiber at its anchor.
        const Vec la = local(A), lb = local(B);
        Vec ez{lb[0] - la[0], lb[1] - la[1], lb[2] - la[2]};
        const double nz = std::sqrt(ez[0] * ez[0] + ez[1] * ez[1] + ez[2] * ez[2]);
        if (!(nz > 1e-9)) throw std::runtime_error("crossing " + std::to_string(i) + ": anchors coincide");
        for (auto& v : ez) v /= nz;
        const Segment* nearest = nullptr;
        double best = std::numeric_limits<double>::infinity();
        for (const auto& seg : lines[0])
            if (const double d2 = distance2(la, seg); d2 < best) {best = d2; nearest = &seg;}
        if (!nearest) throw std::runtime_error("crossing " + std::to_string(i) + ": inner fiber outside its crop");
        Vec ex{nearest->b[0] - nearest->a[0], nearest->b[1] - nearest->a[1], nearest->b[2] - nearest->a[2]};
        const double along = ex[0] * ez[0] + ex[1] * ez[1] + ex[2] * ez[2];
        for (int k = 0; k < 3; ++k) ex[k] -= along * ez[k];
        const double nx = std::sqrt(ex[0] * ex[0] + ex[1] * ex[1] + ex[2] * ex[2]);
        if (!(nx > 1e-9)) throw std::runtime_error("crossing " + std::to_string(i) + ": inner fiber along the connector");
        for (auto& v : ex) v /= nx;
        const Vec ey{ez[1] * ex[2] - ez[2] * ex[1], ez[2] * ex[0] - ez[0] * ex[2], ez[0] * ex[1] - ez[1] * ex[0]};
        const Vec m{(la[0] + lb[0]) / 2, (la[1] + lb[1]) / 2, (la[2] + lb[2]) / 2};
        float* g = out.geometry.data() + b * cells * 6;
        for (int64_t z = 0; z < crop; ++z)
            for (int64_t y = 0; y < crop; ++y)
                for (int64_t x = 0; x < crop; ++x, g += 6) {
                    const Vec p{z * P + half, y * P + half, x * P + half};
                    for (int l = 0; l < 3; ++l) {
                        double d2 = std::numeric_limits<double>::infinity();
                        for (const auto& seg : lines[l]) d2 = std::min(d2, distance2(p, seg));
                        g[l] = float(std::exp(-d2 / (2 * sigma * sigma)));
                    }
                    const Vec r{p[0] - m[0], p[1] - m[1], p[2] - m[2]};
                    g[3] = float((r[0] * ex[0] + r[1] * ex[1] + r[2] * ex[2]) / P);
                    g[4] = float((r[0] * ey[0] + r[1] * ey[1] + r[2] * ey[2]) / P);
                    g[5] = float((r[0] * ez[0] + r[1] * ez[1] + r[2] * ez[2]) / P);
                }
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
        const auto a = im.level(&im.set.anchorInner[3 * i]), bb = im.level(&im.set.anchorOuter[3 * i]);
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
