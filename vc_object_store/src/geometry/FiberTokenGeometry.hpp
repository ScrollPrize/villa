#pragma once
// Geometry shared by the native crossing sampler and stream (private to vc_object_store): token windows,
// pooled token features and the geometric channels of token crops.
#include "vc_object_store/geometry/FiberCrossingSampler.hpp"
#include "vc_object_store/geometry/FiberCrossingStream.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace vc::geometry::token_detail {
using Vec = std::array<double, 3>;  // ZYX, window voxels
struct Segment {Vec a, b;};

inline double distance2(const Vec& p, const Segment& s)
{
    Vec ab{}, ap{};
    double abab = 0, apab = 0;
    for (int k = 0; k < 3; ++k) {
        ab[k] = s.b[k] - s.a[k];
        ap[k] = p[k] - s.a[k];
        abab += ab[k] * ab[k];
        apab += ap[k] * ab[k];
    }
    const double t = abab > 1e-12 ? std::clamp(apab / abab, 0.0, 1.0) : 0.0;
    double d2 = 0;
    for (int k = 0; k < 3; ++k) {
        const double d = ap[k] - t * ab[k];
        d2 += d * d;
    }
    return d2;
}


// The token step of a dinovol-embeddings/1 zarr (isotropic, grid at the origin).
inline int64_t embeddingPatch(const std::string& embedding)
{
    std::ifstream in(embedding + "/.zattrs");
    if (!in) throw std::runtime_error("cannot read " + embedding + "/.zattrs");
    const auto attrs = nlohmann::json::parse(in);
    if (attrs.value("format", "") != "dinovol-embeddings/1")
        throw std::invalid_argument("not a dinovol-embeddings/1 zarr: " + embedding);
    const auto& spec = attrs.at("outputs").at("tokens");
    const auto step = spec.at("step_zyx").get<std::array<int64_t, 3>>();
    const auto origin = spec.at("origin_zyx").get<std::array<int64_t, 3>>();
    if (step[0] != step[1] || step[0] != step[2] || step[0] < 1 || origin != std::array<int64_t, 3>{0, 0, 0})
        throw std::invalid_argument("expected an isotropic token grid at the origin");
    return step[0];
}

// A fiber's segments with an end within `ball` of `centre`, mapped by `local` (level-0 XYZ -> window ZYX).
template<class Local>
std::vector<Segment> windowPolyline(std::span<const int64_t> offset, std::span<const float> xyz, int64_t fiber,
                                    const Local& local, const Vec& centre, double ball)
{
    const auto inside = [&](const Vec& p) {
        double d2 = 0;
        for (int k = 0; k < 3; ++k) d2 += (p[k] - centre[k]) * (p[k] - centre[k]);
        return d2 <= ball * ball;
    };
    std::vector<Segment> out;
    Vec previous{};
    for (int64_t p = offset[fiber]; p < offset[fiber + 1]; ++p) {
        const double q3[3] = {xyz[3 * p], xyz[3 * p + 1], xyz[3 * p + 2]};
        const Vec q = local(q3);
        if (p > offset[fiber] && (inside(previous) || inside(q))) out.push_back({previous, q});
        previous = q;
    }
    return out;
}

// Level-0 XYZ -> level voxel XYZ (level0 = s * index + o).
struct Placement {
    double s = 1, o = 0;
    std::array<double, 3> level(const double* xyz) const { return {(xyz[0] - o) / s, (xyz[1] - o) / s, (xyz[2] - o) / s}; }
};

// The first token (ZYX) of the `side`-token window holding level voxel XYZ `at` at its centre, clamped into `shape`.
template<class Shape>
std::array<int64_t, 3> windowStart(const std::array<double, 3>& at, int64_t patch, int64_t side, const Shape& shape)
{
    std::array<int64_t, 3> first{};
    for (int k = 0; k < 3; ++k)
        first[k] = std::clamp<int64_t>(int64_t(std::floor(at[2 - k] / patch)) - side / 2, 0, int64_t(shape[k]) - side);
    return first;
}

// A box of the token grid in memory: int8 vectors (C-order ZYXC) and their scales (ZYX).
struct TokenBlock {
    const int8_t* values = nullptr;
    const float* scale = nullptr;
    std::array<int64_t, 3> origin{}, extent{};  // ZYX tokens
    int64_t channels = 0;
    std::size_t cell(int64_t z, int64_t y, int64_t x) const
    {
        return std::size_t(((z - origin[0]) * extent[1] + (y - origin[1])) * extent[2] + (x - origin[2]));
    }
};

// Window ZYX voxels (relative to the token `first`) of a level-0 XYZ point.
inline Vec windowLocal(const Placement& at, const std::array<int64_t, 3>& first, int64_t patch, const double* xyz)
{
    const auto v = at.level(xyz);
    return Vec{v[2] - double(first[0] * patch), v[1] - double(first[1] * patch), v[0] - double(first[2] * patch)};
}

// The pooled vectors (masks x channels) of crossing `i` in its `window` (first token `first`), from `block`:
// per mask the token vectors weighted by the mask's Gaussian of the token centre's distance to its segments
// (tokens beyond `reach` sigmas get none), the weights summing to 1. `d2` is scratch.
inline void poolCrossing(const FiberCrossingSet& set, std::size_t i, const std::array<int64_t, 3>& first,
                         int64_t window, int64_t patch, std::span<const FiberTokenMask> masks, double reach,
                         const Placement& at, const TokenBlock& block, float* out, std::vector<double>& d2,
                         std::vector<float>& sum)
{
    const double size = double(window * patch), ball = size * std::sqrt(3.0) / 2 + 8, half = (patch - 1) / 2.0;
    const Vec centre{size / 2, size / 2, size / 2};
    const auto local = [&](const double* xyz) { return windowLocal(at, first, patch, xyz); };
    const Vec a = local(&set.anchorInner[3 * i]), b = local(&set.anchorOuter[3 * i]);
    std::optional<std::vector<Segment>> innerLine, outerLine;
    const auto segmentsOf = [&](const FiberTokenMask& spec) -> std::vector<Segment> {
        using Kind = FiberTokenMask::Kind;
        switch (spec.kind) {
        case Kind::Inner:
            if (!innerLine) innerLine = windowPolyline(set.fiberOffset, set.fiberXyz, set.inner[i], local, centre, ball);
            return *innerLine;
        case Kind::Outer:
            if (!outerLine) outerLine = windowPolyline(set.fiberOffset, set.fiberXyz, set.outer[i], local, centre, ball);
            return *outerLine;
        case Kind::Connector: return {{a, b}};
        case Kind::ConnectorPoint: {
            Vec p{};
            for (int k = 0; k < 3; ++k) p[k] = a[k] + spec.t * (b[k] - a[k]);
            return {{p, p}};
        }
        }
        throw std::logic_error("unknown token mask kind");
    };
    const auto channels = std::size_t(block.channels);
    sum.resize(channels);
    for (std::size_t m = 0; m < masks.size(); ++m) {
        const double sigma = masks[m].sigmaTokens * patch, limit2 = (reach * sigma) * (reach * sigma);
        // Squared distance of every token centre in the segments' boxes (+ reach) to the nearest segment.
        std::array<int64_t, 3> lo{window, window, window}, hi{-1, -1, -1};
        const auto segments = segmentsOf(masks[m]);
        for (const auto& s : segments)
            for (int k = 0; k < 3; ++k) {
                lo[k] = std::min(lo[k], std::max<int64_t>(0, int64_t(std::floor((std::min(s.a[k], s.b[k]) - reach * sigma - half) / patch))));
                hi[k] = std::max(hi[k], std::min<int64_t>(window - 1, int64_t(std::ceil((std::max(s.a[k], s.b[k]) + reach * sigma - half) / patch))));
            }
        const std::array<int64_t, 3> n{hi[0] - lo[0] + 1, hi[1] - lo[1] + 1, hi[2] - lo[2] + 1};
        if (n[0] < 1 || n[1] < 1 || n[2] < 1)
            throw std::runtime_error("crossing " + std::to_string(i) + ": a mask has no token in its window");
        d2.assign(std::size_t(n[0] * n[1] * n[2]), std::numeric_limits<double>::infinity());
        for (const auto& s : segments) {
            std::array<int64_t, 3> slo{}, shi{};
            for (int k = 0; k < 3; ++k) {
                slo[k] = std::max(lo[k], int64_t(std::floor((std::min(s.a[k], s.b[k]) - reach * sigma - half) / patch)));
                shi[k] = std::min(hi[k], int64_t(std::ceil((std::max(s.a[k], s.b[k]) + reach * sigma - half) / patch)));
            }
            for (int64_t z = slo[0]; z <= shi[0]; ++z)
                for (int64_t y = slo[1]; y <= shi[1]; ++y)
                    for (int64_t x = slo[2]; x <= shi[2]; ++x) {
                        auto& best = d2[std::size_t(((z - lo[0]) * n[1] + y - lo[1]) * n[2] + x - lo[2])];
                        best = std::min(best, distance2({z * patch + half, y * patch + half, x * patch + half}, s));
                    }
        }
        double total = 0;
        for (const double d : d2)
            if (d <= limit2) total += std::exp(-d / (2 * sigma * sigma));
        if (!(total > 0)) throw std::runtime_error("crossing " + std::to_string(i) + ": a mask has no token in its window");
        std::fill(sum.begin(), sum.end(), 0.f);
        for (int64_t z = 0; z < n[0]; ++z)
            for (int64_t y = 0; y < n[1]; ++y)
                for (int64_t x = 0; x < n[2]; ++x) {
                    const double d = d2[std::size_t((z * n[1] + y) * n[2] + x)];
                    if (!(d <= limit2)) continue;
                    const auto cell = block.cell(first[0] + lo[0] + z, first[1] + lo[1] + y, first[2] + lo[2] + x);
                    const float w = float(std::exp(-d / (2 * sigma * sigma)) / total * block.scale[cell]);
                    const int8_t* q = block.values + cell * channels;
                    for (std::size_t c = 0; c < channels; ++c) sum[c] += w * float(q[c]);
                }
        std::copy(sum.begin(), sum.end(), out + m * channels);
    }
}

// The geometric channels (crop^3 x 6) of crossing `i`'s token crop starting at token `first`: per token the
// Gaussian (sigma in tokens) of its centre's distance to the inner fiber, the outer fiber and the connector,
// and its position in the crossing frame (in tokens from the anchors' midpoint): along the inner fiber's
// direction at its anchor (orthogonalized to the connector), across both, along the connector.
inline void cropGeometry(const FiberCrossingSet& set, std::size_t i, const std::array<int64_t, 3>& first, int64_t crop,
                         int64_t patch, double sigmaTokens, const Placement& at, float* g)
{
    const double* A = &set.anchorInner[3 * i];
    const double* B = &set.anchorOuter[3 * i];
    const auto local = [&](const double* xyz) { return windowLocal(at, first, patch, xyz); };
    const double size = double(crop * patch), ball = size * std::sqrt(3.0) / 2 + 8, sigma = sigmaTokens * patch;
    const double half = (patch - 1) / 2.0;
    const Vec centre{size / 2, size / 2, size / 2};
    const std::array<std::vector<Segment>, 3> lines{
        windowPolyline(set.fiberOffset, set.fiberXyz, set.inner[i], local, centre, ball),
        windowPolyline(set.fiberOffset, set.fiberXyz, set.outer[i], local, centre, ball),
        std::vector<Segment>{{local(A), local(B)}}};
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
    for (int64_t z = 0; z < crop; ++z)
        for (int64_t y = 0; y < crop; ++y)
            for (int64_t x = 0; x < crop; ++x, g += 6) {
                const Vec p{z * patch + half, y * patch + half, x * patch + half};
                for (int l = 0; l < 3; ++l) {
                    double d2 = std::numeric_limits<double>::infinity();
                    for (const auto& seg : lines[l]) d2 = std::min(d2, distance2(p, seg));
                    g[l] = float(std::exp(-d2 / (2 * sigma * sigma)));
                }
                const Vec r{p[0] - m[0], p[1] - m[1], p[2] - m[2]};
                g[3] = float((r[0] * ex[0] + r[1] * ex[1] + r[2] * ex[2]) / patch);
                g[4] = float((r[0] * ey[0] + r[1] * ey[1] + r[2] * ey[2]) / patch);
                g[5] = float((r[0] * ez[0] + r[1] * ez[1] + r[2] * ez[2]) / patch);
            }
}

}  // namespace vc::geometry::token_detail
