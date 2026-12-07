#include "vc_object_store/geometry/FiberTokenPooling.hpp"
#include "vc_object_store/ParallelFor.hpp"
#include "FiberTokenGeometry.hpp"

#include <vc_reader/array.hpp>
#include <vc_reader/zarr.hpp>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <tuple>

namespace vc::geometry {
namespace {
using namespace token_detail;

struct Mask {std::vector<int64_t> token; std::vector<double> weight;};

// The Gaussian of the distance from every token centre within `reach` of the segments, summing to 1.
Mask gaussianMask(const std::vector<Segment>& segments, int64_t grid, int64_t patch, double sigma, double reach)
{
    const double half = (patch - 1) / 2.0, limit2 = reach * reach;
    std::vector<double> d2(std::size_t(grid * grid * grid), std::numeric_limits<double>::infinity());
    for (const auto& s : segments) {
        std::array<int64_t, 3> lo{}, hi{};
        for (int k = 0; k < 3; ++k) {
            lo[k] = std::max<int64_t>(0, int64_t(std::floor((std::min(s.a[k], s.b[k]) - reach - half) / patch)));
            hi[k] = std::min<int64_t>(grid - 1, int64_t(std::ceil((std::max(s.a[k], s.b[k]) + reach - half) / patch)));
        }
        for (int64_t z = lo[0]; z <= hi[0]; ++z)
            for (int64_t y = lo[1]; y <= hi[1]; ++y)
                for (int64_t x = lo[2]; x <= hi[2]; ++x) {
                    auto& best = d2[std::size_t((z * grid + y) * grid + x)];
                    best = std::min(best, distance2({z * patch + half, y * patch + half, x * patch + half}, s));
                }
    }
    Mask mask;
    double sum = 0;
    for (std::size_t t = 0; t < d2.size(); ++t)
        if (d2[t] <= limit2) {
            const double w = std::exp(-d2[t] / (2 * sigma * sigma));
            mask.token.push_back(int64_t(t));
            mask.weight.push_back(w);
            sum += w;
        }
    for (auto& w : mask.weight) w /= sum;
    return mask;
}

}  // namespace

FiberTokenPoolingResult poolFiberTokens(const std::string& embedding, const FiberTokenPoolingInput& in,
                                        const FiberTokenPoolingOptions& options)
{
    const std::size_t n = in.inner.size();
    if (in.outer.size() != n || in.anchorInner.size() != 3 * n || in.anchorOuter.size() != 3 * n)
        throw std::invalid_argument("crossing columns differ in length");
    if (in.fiberOffset.empty() || in.fiberXyz.size() != 3 * std::size_t(in.fiberOffset.back()))
        throw std::invalid_argument("packed fiber columns differ");
    const auto fibers = int64_t(in.fiberOffset.size()) - 1;
    for (std::size_t i = 0; i < n; ++i)
        if (in.inner[i] < 0 || in.inner[i] >= fibers || in.outer[i] < 0 || in.outer[i] >= fibers)
            throw std::invalid_argument("crossing names a fiber outside the packed fibers");
    if (options.window < 1 || !(options.reach > 0) || !(options.levelScale > 0) || options.workers < 1
        || options.readerThreads < 1 || options.slabChunkRows < 1 || options.masks.empty())
        throw std::invalid_argument("invalid token pooling options");
    for (const auto& mask : options.masks)
        if (!(mask.sigmaTokens > 0) || !(mask.t >= 0 && mask.t <= 1))
            throw std::invalid_argument("invalid token pooling mask");

    const int64_t patch = embeddingPatch(embedding);
    // Every token is read once, in whole slabs: no memory cache.
    vcr::zarr::OpenOptions open;
    open.threads = options.readerThreads;
    auto tokens = vcr::zarr::openArray(embedding + "/tokens", open);
    auto scales = vcr::zarr::openArray(embedding + "/tokens_scale", open);
    const auto& shape = tokens.meta.shape;
    if (shape.size() != 4 || tokens.meta.dtype != "|i1")
        throw std::invalid_argument("tokens must be int8 ZYXC");
    if (scales.meta.shape != vcr::Index(shape.begin(), shape.begin() + 3))
        throw std::invalid_argument("tokens_scale must match the token grid");
    const int64_t grid = options.window, channels = shape[3], size = grid * patch;
    for (int k = 0; k < 3; ++k)
        if (shape[k] < grid) throw std::invalid_argument("the token grid is smaller than the window");
    const std::size_t poolCount = options.masks.size();
    const double s = options.levelScale, o = options.levelOffset;

    // Window start per crossing (ZYX tokens), then in z order.
    std::vector<std::array<int64_t, 3>> first(n);
    for (std::size_t i = 0; i < n; ++i)
        for (int k = 0; k < 3; ++k) {
            const double level = (in.anchorInner[3 * i + (2 - k)] - o) / s;
            const auto centre = int64_t(std::floor(level / patch));
            first[i][k] = std::clamp<int64_t>(centre - grid / 2, 0, shape[k] - grid);
        }
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), std::size_t(0));
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return first[a][0] < first[b][0]; });

    FiberTokenPoolingResult result;
    result.channels = channels;
    result.features.assign(n * poolCount * std::size_t(channels), 0.f);
    const double ball = size * std::sqrt(3.0) / 2 + 8, centre = size / 2.0;
    // A slab holds whole chunk rows of tokens: the windows starting in its first `step` rows.
    const int64_t chunkRows = tokens.meta.chunks[0], step = int64_t(options.slabChunkRows) * chunkRows;
    const int64_t planeY = shape[1], planeX = shape[2];
    const auto plane = std::size_t(planeY * planeX);
    std::vector<int8_t> values;
    std::vector<float> scale;
    for (std::size_t at = 0; at < n;) {
        const int64_t slab = first[order[at]][0] / chunkRows * chunkRows;
        const int64_t slabEnd = std::min(shape[0], slab + step + grid);
        std::size_t end = at;
        while (end < n && first[order[end]][0] < slab + step) ++end;
        values.resize(std::size_t(slabEnd - slab) * plane * std::size_t(channels));
        scale.resize(std::size_t(slabEnd - slab) * plane);
        tokens.array->read_many({vcr::Index{slab, 0, 0, 0}}, {vcr::Index{slabEnd - slab, planeY, planeX, channels}},
                                {reinterpret_cast<std::uint8_t*>(values.data())});
        scales.array->read_many_float({vcr::Index{slab, 0, 0}}, {vcr::Index{slabEnd - slab, planeY, planeX}},
                                      {reinterpret_cast<std::uint8_t*>(scale.data())}, scales.meta.type, false);
    vc::objects::parallelFor(end - at, options.workers, [&](std::size_t j) {
        const std::size_t i = order[at + j];
        const auto local = [&](const double* xyz) {
            return Vec{(xyz[2] - o) / s - double(first[i][0] * patch), (xyz[1] - o) / s - double(first[i][1] * patch),
                       (xyz[0] - o) / s - double(first[i][2] * patch)};
        };
        const auto polyline = [&](int64_t fiber) {
            return windowPolyline(in.fiberOffset, in.fiberXyz, fiber, local, Vec{centre, centre, centre}, ball);
        };
        const Vec a = local(&in.anchorInner[3 * i]), b = local(&in.anchorOuter[3 * i]);
        std::optional<std::vector<Segment>> innerLine, outerLine;
        const auto segmentsOf = [&](const FiberTokenMask& spec) -> std::vector<Segment> {
            using Kind = FiberTokenMask::Kind;
            switch (spec.kind) {
            case Kind::Inner: if (!innerLine) innerLine = polyline(in.inner[i]); return *innerLine;
            case Kind::Outer: if (!outerLine) outerLine = polyline(in.outer[i]); return *outerLine;
            case Kind::Connector: return {{a, b}};
            case Kind::ConnectorPoint: {
                Vec p{};
                for (int k = 0; k < 3; ++k) p[k] = a[k] + spec.t * (b[k] - a[k]);
                return {{p, p}};
            }
            }
            throw std::logic_error("unknown token mask kind");
        };
        for (std::size_t m = 0; m < poolCount; ++m) {
            const double sigma = options.masks[m].sigmaTokens * patch;
            const auto mask = gaussianMask(segmentsOf(options.masks[m]), grid, patch, sigma, options.reach * sigma);
            if (mask.token.empty())
                throw std::runtime_error("crossing " + std::to_string(i) + ": a mask has no token in its window");
            std::vector<double> sum(std::size_t(channels), 0.0);
            for (std::size_t e = 0; e < mask.token.size(); ++e) {
                const auto t = mask.token[e];
                const auto cell = std::size_t(((first[i][0] + t / (grid * grid) - slab) * planeY + first[i][1] + t / grid % grid)
                                                  * planeX + first[i][2] + t % grid);
                const double w = mask.weight[e] * scale[cell];
                const int8_t* q = values.data() + cell * std::size_t(channels);
                for (int64_t c = 0; c < channels; ++c) sum[std::size_t(c)] += w * q[c];
            }
            float* out = result.features.data() + (i * poolCount + m) * std::size_t(channels);
            for (int64_t c = 0; c < channels; ++c) out[c] = float(sum[std::size_t(c)]);
        }
    });
        at = end;
    }
    return result;
}

}  // namespace vc::geometry
