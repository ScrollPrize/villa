#pragma once
// Geometry shared by the native token pooler and sampler (private to vc_object_store).
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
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

}  // namespace vc::geometry::token_detail
