// vc_tifxyz_half_thickness: the half_in / half_out channels (spiral-fitting export) of a tifxyz holding several
// turns, from its geometry alone. Step 1: ray seeds between neighbouring turns, their gates and the in/out side.
//
// Config (JSON):
//   input          tifxyz folder (read only)
//   out            output folder (created)
//   window         optional [row, column, rows, columns] of the grid to work on
//   seed_stride    seed every n-th vertex in rows and columns (8)
//   max_reach      longest ray, voxels (400)
//   own_radius     hits within this many grid cells (rows and columns) of the ray's vertex are its own sheet (8)
//   hash_cell      edge of the triangle hash cells, voxels (2 x vertex spacing)
//   angle_max      largest angle between the two normals of a kept pair, degrees (30)
//   back_radius    the ray back from the hit must land within this many grid cells of the vertex (4)
//   band_columns   columns per tile of the offset estimate (64)
//   band_rows      rows per tile of the offset estimate (64)
//   offset_tol     largest grid offset from the band's median offset, cells, rows and columns (16)
//   band_share     a tile counts when its median column offset has its side's overall sign and lies within this share
//                  of the side's overall median (0.25); the pairs of other bands are not kept
//   device         CUDA device of the pairing solve (required)
//   pairing        SheetPairingOptions: stride, levels, steps, tolerance, check_every, rate, side, normal, smooth, fold, fold_floor, inverse
//   min_gap        full gaps below this many voxels are unreliable (touching / crossing sheets) (4)
//   inverse_tol    pairs whose inverse misses by more than this many cells are unreliable (8)
//   unreliable_dilate  unreliable areas grow by this many cells (4)
//   smooth_cells   sigma of the blur of the total gap and the split, cells (2)
//   ratio_decay    distance from two-sided data over which the split returns to 1:1, cells (64)
//   workers        threads (32)
//
// Writes <out>/surface (x/y/z/mask as read, half_in.tif, half_out.tif: float32 voxels, -1 at invalid vertices; unreliable.tif: uint8 bits, see below),
// <out>/offsets_<rows>x<cols>.f32 (4 float32 per vertex: +n column, row, -n column, row offsets of the solved pairing,
// NaN at invalid vertices), seeds_<n>.f32 and report.json.
#include <vc_object_store/ParallelFor.hpp>
#include <vc_object_store/geometry/SheetPairing.hpp>
#include <vc_reader/distance_transform.hpp>
#include <vc_reader/grid.hpp>
#include <vc_reader/tifxyz.hpp>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Json = nlohmann::json;
using V3 = std::array<float, 3>;

V3 sub(const V3& a, const V3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
V3 add(const V3& a, const V3& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
V3 mul(const V3& a, float s) { return {a[0] * s, a[1] * s, a[2] * s}; }
float dot(const V3& a, const V3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
V3 cross(const V3& a, const V3& b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
bool finite(const V3& a) { return std::isfinite(a[0]) && std::isfinite(a[1]) && std::isfinite(a[2]); }

// The grid's quads, each two triangles, in a uniform hash of cells (built with vc_object_store's parallel sort);
// rays walk the cells (Amanatides-Woo).
struct TriangleHash {
    int64_t rows = 0, cols = 0;
    const std::vector<float>* xyz = nullptr;
    const std::vector<uint8_t>* valid = nullptr;
    float cell = 32;
    std::vector<uint64_t> keys;  // sorted cell keys, one per (cell, quad)
    std::vector<uint32_t> quads;  // quad index r * (cols - 1) + c beside each key

    static uint64_t key(int64_t i, int64_t j, int64_t k) { return (uint64_t(i & 0x1fffff) << 42) | (uint64_t(j & 0x1fffff) << 21) | uint64_t(k & 0x1fffff); }
    V3 at(int64_t r, int64_t c) const { const auto n = std::size_t(3 * (r * cols + c)); return {(*xyz)[n], (*xyz)[n + 1], (*xyz)[n + 2]}; }
    bool ok(int64_t r, int64_t c) const { return (*valid)[std::size_t(r * cols + c)] != 0; }

    void build(std::size_t workers)
    {
        const int64_t qc = cols - 1, nq = (rows - 1) * qc;
        if (nq > int64_t(std::numeric_limits<uint32_t>::max())) throw std::runtime_error("grid too large for the triangle hash");
        std::vector<std::vector<std::pair<uint64_t, uint32_t>>> parts(workers);
        vc::objects::parallelFor(workers, workers, [&](std::size_t w) {
            auto& mine = parts[w];
            for (int64_t q = int64_t(w); q < nq; q += int64_t(workers)) {
                const int64_t r = q / qc, c = q % qc;
                if (!ok(r, c) || !ok(r + 1, c) || !ok(r, c + 1) || !ok(r + 1, c + 1)) continue;
                V3 lo{1e30f, 1e30f, 1e30f}, hi{-1e30f, -1e30f, -1e30f};
                for (const auto& p : {at(r, c), at(r + 1, c), at(r, c + 1), at(r + 1, c + 1)})
                    for (int d = 0; d < 3; ++d) { lo[d] = std::min(lo[d], p[d]); hi[d] = std::max(hi[d], p[d]); }
                for (int64_t i = int64_t(std::floor(lo[0] / cell)); i <= int64_t(std::floor(hi[0] / cell)); ++i)
                    for (int64_t j = int64_t(std::floor(lo[1] / cell)); j <= int64_t(std::floor(hi[1] / cell)); ++j)
                        for (int64_t k = int64_t(std::floor(lo[2] / cell)); k <= int64_t(std::floor(hi[2] / cell)); ++k) mine.emplace_back(key(i, j, k), uint32_t(q));
            }
        });
        std::vector<std::vector<std::pair<uint64_t, uint32_t>>*> pointers;
        for (auto& p : parts) pointers.push_back(&p);
        const auto all = vc::objects::parallelSortedConcat(pointers, std::less<std::pair<uint64_t, uint32_t>>{}, workers);
        keys.resize(all.size()); quads.resize(all.size());
        vc::objects::parallelFor(workers, workers, [&](std::size_t w) {
            for (std::size_t n = w; n < all.size(); n += workers) { keys[n] = all[n].first; quads[n] = all[n].second; }
        });
    }

    // Möller-Trumbore; t along the unit direction, (u, v) barycentric of b and c.
    static bool triangle(const V3& o, const V3& d, const V3& a, const V3& b, const V3& c, float& t, float& u, float& v)
    {
        const V3 e1 = sub(b, a), e2 = sub(c, a), p = cross(d, e2);
        const float det = dot(e1, p);
        if (std::abs(det) < 1e-12f) return false;
        const float inv = 1 / det;
        const V3 s = sub(o, a);
        u = dot(s, p) * inv;
        if (u < 0 || u > 1) return false;
        const V3 q = cross(s, e1);
        v = dot(d, q) * inv;
        if (v < 0 || u + v > 1) return false;
        t = dot(e2, q) * inv;
        return true;
    }

    struct Hit { float t = -1; float c = 0, r = 0; };
    // The first hit along o + t d, 0 < t <= reach, that is not within `own` grid cells of (ownR, ownC).
    Hit cast(const V3& o, const V3& d, float reach, int64_t ownR, int64_t ownC, int64_t own) const
    {
        const int64_t qc = cols - 1;
        std::array<int64_t, 3> idx{}, step{};
        std::array<float, 3> tMax{}, tDelta{};
        for (int a = 0; a < 3; ++a) {
            idx[a] = int64_t(std::floor(o[a] / cell));
            if (d[a] > 0) { step[a] = 1; tMax[a] = (float(idx[a] + 1) * cell - o[a]) / d[a]; tDelta[a] = cell / d[a]; }
            else if (d[a] < 0) { step[a] = -1; tMax[a] = (float(idx[a]) * cell - o[a]) / d[a]; tDelta[a] = -cell / d[a]; }
            else { step[a] = 0; tMax[a] = std::numeric_limits<float>::infinity(); tDelta[a] = tMax[a]; }
        }
        float tCell = 0;
        while (tCell <= reach) {
            Hit best;
            const uint64_t k = key(idx[0], idx[1], idx[2]);
            auto it = std::lower_bound(keys.begin(), keys.end(), k);
            for (auto n = std::size_t(it - keys.begin()); n < keys.size() && keys[n] == k; ++n) {
                const int64_t q = quads[n], r = q / qc, c = q % qc;
                if (std::abs(r - ownR) <= own && std::abs(c - ownC) <= own) continue;
                const V3 p00 = at(r, c), p01 = at(r, c + 1), p10 = at(r + 1, c), p11 = at(r + 1, c + 1);
                float t, u, v;
                if (triangle(o, d, p00, p01, p10, t, u, v) && t > 0 && t <= reach && (best.t < 0 || t < best.t)) best = {t, float(c) + u, float(r) + v};
                if (triangle(o, d, p11, p10, p01, t, u, v) && t > 0 && t <= reach && (best.t < 0 || t < best.t)) best = {t, float(c + 1) - u, float(r + 1) - v};
            }
            const float tExit = std::min({tMax[0], tMax[1], tMax[2]});
            // A hit counts once the walk has passed it: a nearer one may lie in a later cell only if beyond this cell's exit.
            if (best.t >= 0 && best.t <= tExit) return best;
            const int a = tMax[0] < tMax[1] ? (tMax[0] < tMax[2] ? 0 : 2) : (tMax[1] < tMax[2] ? 1 : 2);
            idx[a] += step[a]; tCell = tMax[a]; tMax[a] += tDelta[a];
        }
        return {};
    }
};

// Push-pull fill of a field of `k` channels: values with weight > 0 kept, the others from the weighted pyramid
// (2 x 2 pulls, bilinear pushes), so every entry gets a value as long as one has a weight.
void pushPull(std::vector<float>& values, std::vector<float> weights, int64_t rows, int64_t cols, int k, std::size_t workers)
{
    if (rows <= 1 && cols <= 1) return;
    const int64_t hr = (rows + 1) / 2, hc = (cols + 1) / 2;
    std::vector<float> cv(std::size_t(hr * hc * k), 0.f), cw(std::size_t(hr * hc), 0.f);
    vc::objects::parallelFor(std::size_t(hr), workers, [&](std::size_t y) {
        for (int64_t r = 2 * int64_t(y); r < std::min(rows, 2 * int64_t(y) + 2); ++r)
            for (int64_t c = 0; c < cols; ++c) {
                const float wt = weights[std::size_t(r * cols + c)];
                if (!(wt > 0)) continue;
                const auto o = y * std::size_t(hc) + std::size_t(c / 2);
                cw[o] += wt;
                for (int q = 0; q < k; ++q) cv[o * std::size_t(k) + std::size_t(q)] += wt * values[std::size_t((r * cols + c) * k + q)];
            }
        for (std::size_t o = y * std::size_t(hc); o < (y + 1) * std::size_t(hc); ++o)
            if (cw[o] > 0) for (int q = 0; q < k; ++q) cv[o * std::size_t(k) + std::size_t(q)] /= cw[o];
    });
    pushPull(cv, cw, hr, hc, k, workers);
    vc::objects::parallelFor(std::size_t(rows), workers, [&](std::size_t rr) {
        const auto r = int64_t(rr);
        for (int64_t c = 0; c < cols; ++c) {
            const float wt = std::min(1.f, weights[std::size_t(r * cols + c)] > 0 ? weights[std::size_t(r * cols + c)] : 0.f);
            if (wt >= 1) continue;
            const float y = std::clamp((float(r) - .5f) / 2, 0.f, float(hr - 1)), x = std::clamp((float(c) - .5f) / 2, 0.f, float(hc - 1));
            const int64_t y0 = std::min<int64_t>(int64_t(y), std::max<int64_t>(hr - 2, 0)), x0 = std::min<int64_t>(int64_t(x), std::max<int64_t>(hc - 2, 0));
            const int64_t y1 = std::min(y0 + 1, hr - 1), x1 = std::min(x0 + 1, hc - 1);
            const float fy = y - float(y0), fx = x - float(x0);
            for (int q = 0; q < k; ++q) {
                const auto at = [&](int64_t yy, int64_t xx) { return cv[std::size_t((yy * hc + xx) * k + q)]; };
                const float up = (1 - fy) * ((1 - fx) * at(y0, x0) + fx * at(y0, x1)) + fy * ((1 - fx) * at(y1, x0) + fx * at(y1, x1));
                float& v = values[std::size_t((r * cols + c) * k + q)];
                v = wt > 0 ? wt * v + (1 - wt) * up : up;
            }
        }
    });
}

double quantile(std::vector<double> v, double q)
{
    if (v.empty()) return std::nan("");
    const auto k = std::size_t(std::clamp(q, 0., 1.) * double(v.size() - 1));
    std::nth_element(v.begin(), v.begin() + std::ptrdiff_t(k), v.end());
    return v[k];
}

int run(const Json& cfg)
{
    const auto started = std::chrono::steady_clock::now();
    const auto tell = [&](const std::string& what) { std::cerr << "[" << int64_t(std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()) << " s] " << what << std::endl; };
    const std::filesystem::path out = cfg.at("out").get<std::string>();
    std::filesystem::create_directories(out);
    const std::size_t workers = cfg.value("workers", std::size_t{32});

    // The grid is held whole in memory anyway: no cap on the decode scratch (stitched grids are single-strip TIFFs).
    vcr::sources::SourceReader::Settings readSettings;
    readSettings.maxDecodeBytes = std::numeric_limits<std::size_t>::max();
    vcr::tifxyz::Reader reader(cfg.at("input").get<std::string>(), true, readSettings);
    const auto metadata = reader.metadata();
    if (std::abs(metadata.scale[0] - metadata.scale[1]) > 1e-9 * metadata.scale[0]) throw std::runtime_error("the grid's row and column scales differ");
    const double spacing = 1 / metadata.scale[0];  // voxels between neighbouring vertices
    const auto shape = reader.shape();
    std::array<int64_t, 4> window{0, 0, shape[0], shape[1]};
    if (cfg.contains("window")) window = cfg.at("window").get<std::array<int64_t, 4>>();
    auto coords = reader.window(window);
    const int64_t rows = coords.rows, cols = coords.cols;
    vcr::tifxyz::Surface surface(rows, cols, std::move(coords.xyz), std::move(coords.valid), metadata);
    tell("read " + std::to_string(rows) + " x " + std::to_string(cols) + " vertices at " + std::to_string(spacing) + " voxels");

    // Normals at the vertices.
    std::vector<float> uv(std::size_t(2 * rows * cols)), pos(std::size_t(3 * rows * cols)), nrm(std::size_t(3 * rows * cols));
    for (int64_t r = 0; r < rows; ++r) for (int64_t c = 0; c < cols; ++c) { uv[std::size_t(2 * (r * cols + c))] = float(c); uv[std::size_t(2 * (r * cols + c) + 1)] = float(r); }
    vc::objects::parallelFor(std::size_t(rows), workers, [&](std::size_t r) {
        surface.pointsAt(&uv[2 * r * std::size_t(cols)], std::size_t(cols), vcr::grid::Interpolation::Bicubic, &pos[3 * r * std::size_t(cols)], &nrm[3 * r * std::size_t(cols)]);
    });
    const auto& valid = surface.valid();
    const auto P = [&](int64_t r, int64_t c) { const auto n = std::size_t(3 * (r * cols + c)); return V3{surface.xyz()[n], surface.xyz()[n + 1], surface.xyz()[n + 2]}; };
    const auto N = [&](int64_t r, int64_t c) { const auto n = std::size_t(3 * (r * cols + c)); return V3{nrm[n], nrm[n + 1], nrm[n + 2]}; };
    // Normal at a real grid position: bilinear blend of the four vertex normals, renormalised.
    const auto Nat = [&](float c, float r) {
        const int64_t c0 = std::clamp<int64_t>(int64_t(std::floor(c)), 0, cols - 2), r0 = std::clamp<int64_t>(int64_t(std::floor(r)), 0, rows - 2);
        const float fc = c - float(c0), fr = r - float(r0);
        V3 n = add(add(mul(N(r0, c0), (1 - fc) * (1 - fr)), mul(N(r0, c0 + 1), fc * (1 - fr))), add(mul(N(r0 + 1, c0), (1 - fc) * fr), mul(N(r0 + 1, c0 + 1), fc * fr)));
        const float l = std::sqrt(dot(n, n));
        return l > 0 ? mul(n, 1 / l) : V3{NAN, NAN, NAN};
    };

    TriangleHash hash;
    hash.rows = rows; hash.cols = cols; hash.xyz = &surface.xyz(); hash.valid = &valid;
    hash.cell = float(cfg.value("hash_cell", 2 * spacing));
    hash.build(workers);
    tell("triangle hash: " + std::to_string(hash.keys.size()) + " cell entries");

    const int64_t stride = cfg.value("seed_stride", int64_t{8}), own = cfg.value("own_radius", int64_t{8}), back = cfg.value("back_radius", int64_t{4});
    const float reach = float(cfg.value("max_reach", 400.)), cosMax = float(std::cos(cfg.value("angle_max", 30.) * M_PI / 180));
    const int64_t band = cfg.value("band_columns", int64_t{64}), bandRows = cfg.value("band_rows", int64_t{64});
    const int64_t rowTiles = (rows + bandRows - 1) / bandRows;
    // The offset estimate's tile of grid position (column, row).
    const auto tileOf = [&](float c, float r) { return (int64_t(c) / band) * rowTiles + int64_t(r) / bandRows; };
    const double tol = cfg.value("offset_tol", 16.);

    struct Seed { float c, r, side, qc, qr, dist, angle, flags, centreSign; };
    enum : int { Hit = 1, Angle = 2, Back = 4, Offset = 8 };
    std::vector<int64_t> at;
    for (int64_t r = 0; r < rows; r += stride) for (int64_t c = 0; c < cols; c += stride)
        if (valid[std::size_t(r * cols + c)] && finite(N(r, c))) at.push_back(r * cols + c);
    std::vector<Seed> seeds(2 * at.size());
    vc::objects::parallelFor(at.size(), workers, [&](std::size_t k) {
        const int64_t r = at[k] / cols, c = at[k] % cols;
        const V3 p = P(r, c), n = N(r, c);
        for (int s = 0; s < 2; ++s) {
            const float side = s ? -1.f : 1.f;
            Seed& out = seeds[2 * k + std::size_t(s)];
            out = {float(c), float(r), side, NAN, NAN, NAN, NAN, 0, 0};
            const V3 d = mul(n, side);
            const auto hit = hash.cast(p, d, reach, r, c, own);
            if (hit.t < 0) continue;
            int flags = Hit;
            out.qc = hit.c; out.qr = hit.r; out.dist = hit.t;
            const V3 q = add(p, mul(d, hit.t)), nq = Nat(hit.c, hit.r);
            const float cosine = std::abs(dot(n, nq));
            out.angle = float(std::acos(std::clamp(cosine, 0.f, 1.f)) * 180 / M_PI);
            if (cosine >= cosMax) flags |= Angle;
            const V3 bd = dot(nq, d) > 0 ? mul(nq, -1) : nq;
            const auto backHit = hash.cast(q, bd, reach, int64_t(std::lround(hit.r)), int64_t(std::lround(hit.c)), own);
            if (backHit.t >= 0 && std::abs(backHit.r - float(r)) <= float(back) && std::abs(backHit.c - float(c)) <= float(back)) flags |= Back;
            out.flags = float(flags);
        }
    });
    tell("cast " + std::to_string(seeds.size()) + " rays from " + std::to_string(at.size()) + " seed vertices");

    // Offset gate: per side and tile, the median grid offset of the pairs that passed the angle and back gates.
    std::map<std::pair<int, int64_t>, std::pair<std::vector<double>, std::vector<double>>> bandOffsets;
    for (const auto& s : seeds) if (int(s.flags) & Angle && int(s.flags) & Back) {
        auto& o = bandOffsets[{int(s.side), tileOf(s.c, s.r)}];
        o.first.push_back(s.qc - s.c); o.second.push_back(s.qr - s.r);
    }
    std::map<std::pair<int, int64_t>, std::array<double, 2>> median;
    for (auto& [k, o] : bandOffsets) median[k] = {quantile(o.first, .5), quantile(o.second, .5)};
    // The sides' overall median column offsets (one turn length, signed); bands far from it are dropped.
    const double share = cfg.value("band_share", .25);
    std::map<int, double> overall;
    for (const int sd : {1, -1}) {
        std::vector<double> all;
        for (const auto& [k, o] : bandOffsets) if (k.first == sd) all.insert(all.end(), o.first.begin(), o.first.end());
        overall[sd] = quantile(all, .5);
    }
    int64_t bandsDropped = 0;
    for (auto it = median.begin(); it != median.end();) {
        const double g = overall[it->first.first], m = it->second[0];
        if (!(m * g > 0) || std::abs(m - g) > share * std::abs(g)) { it = median.erase(it); ++bandsDropped; } else ++it;
    }
    for (auto& s : seeds) if (int(s.flags) & Angle && int(s.flags) & Back) {
        const auto found = median.find({int(s.side), tileOf(s.c, s.r)});
        if (found == median.end()) continue;
        const auto& m = found->second;
        if (std::abs(s.qc - s.c - m[0]) <= tol && std::abs(s.qr - s.r - m[1]) <= tol) s.flags = float(int(s.flags) | Offset);
    }

    // In/out cue of the kept pairs: the centre of the vertex's turn, as the centroid of the valid vertices of its row
    // within half a turn length to either side (turn length: the tile's median column offset, both sides averaged);
    // +1 when it lies along +n. Left 0 when the turn does not fit into the grid or fewer than half its vertices are valid.
    std::vector<double> rowSum(std::size_t(rows * (cols + 1) * 3), 0.);
    std::vector<int64_t> rowCount(std::size_t(rows * (cols + 1)), 0);
    vc::objects::parallelFor(std::size_t(rows), workers, [&](std::size_t r) {
        for (int64_t c = 0; c < cols; ++c) {
            const auto o = r * std::size_t(cols + 1) + std::size_t(c);
            const bool ok = valid[r * std::size_t(cols) + std::size_t(c)] != 0;
            rowCount[o + 1] = rowCount[o] + (ok ? 1 : 0);
            const V3 p = ok ? P(int64_t(r), c) : V3{0, 0, 0};
            for (int d = 0; d < 3; ++d) rowSum[3 * (o + 1) + std::size_t(d)] = rowSum[3 * o + std::size_t(d)] + p[d];
        }
    });
    for (auto& s : seeds) {
        if ((int(s.flags) & 15) != 15) continue;
        const int64_t b = tileOf(s.c, s.r);
        const auto plus = median.find({1, b}), minus = median.find({-1, b});
        double length = 0; int counted = 0;
        if (plus == median.end() && minus == median.end()) continue;
        if (plus != median.end()) { length += std::abs(plus->second[0]); ++counted; }
        if (minus != median.end()) { length += std::abs(minus->second[0]); ++counted; }
        const auto half = int64_t(std::llround(length / counted / 2)), c = int64_t(s.c), r = int64_t(s.r);
        if (c - half < 0 || c + half >= cols) continue;
        const auto o0 = std::size_t(r * (cols + 1) + c - half), o1 = std::size_t(r * (cols + 1) + c + half + 1);
        const int64_t n = rowCount[o1] - rowCount[o0];
        if (2 * n < 2 * half + 1) continue;
        V3 centre{};
        for (int d = 0; d < 3; ++d) centre[d] = float((rowSum[3 * o1 + std::size_t(d)] - rowSum[3 * o0 + std::size_t(d)]) / double(n));
        const float along = dot(sub(centre, P(r, c)), N(r, c));
        s.centreSign = along > 0 ? 1.f : along < 0 ? -1.f : 0.f;
    }

    // Report: per side, the share of rays passing each gate in turn, and of the kept pairs the distance, angle and offsets.
    Json report{{"rows", rows}, {"columns", cols}, {"window", window}, {"spacing_voxels", spacing}, {"seed_vertices", at.size()},
                {"overall_median_column_offset_plus_minus", {overall[1], overall[-1]}}, {"bands_dropped", bandsDropped}, {"bands_kept", median.size()}};
    std::array<int64_t, 2> towards{}, cued{};  // per side (+n, -n): kept pairs with a turn-centre cue, of them towards the centre
    for (int sideIndex = 0; sideIndex < 2; ++sideIndex) {
        const float side = sideIndex ? -1.f : 1.f;
        int64_t rays = 0, hit = 0, angle = 0, backOk = 0, kept = 0;
        std::vector<double> dist, ang, dc, dr;
        for (const auto& s : seeds) {
            if (s.side != side) continue;
            ++rays;
            const int f = int(s.flags);
            if (!(f & Hit)) continue;
            ++hit;
            if (!(f & Angle)) continue;
            ++angle;
            if (!(f & Back)) continue;
            ++backOk;
            if (!(f & Offset)) continue;
            ++kept;
            dist.push_back(s.dist); ang.push_back(s.angle); dc.push_back(s.qc - s.c); dr.push_back(s.qr - s.r);
            // The turn's centre on this side: this side is inward here.
            if (s.centreSign != 0) { ++cued[std::size_t(sideIndex)]; if (s.centreSign * side > 0) ++towards[std::size_t(sideIndex)]; }
        }
        const auto pct = [&](int64_t n) { return rays ? 100. * double(n) / double(rays) : 0.; };
        const auto q3 = [](const std::vector<double>& v) { return Json{quantile(v, .01), quantile(v, .5), quantile(v, .99)}; };
        report[side > 0 ? "plus_normal" : "minus_normal"] = {
            {"rays", rays}, {"hit_percent", pct(hit)}, {"angle_ok_percent", pct(angle)}, {"back_ok_percent", pct(backOk)}, {"offset_ok_kept_percent", pct(kept)},
            {"kept_distance_voxels_p1_median_p99", q3(dist)}, {"kept_angle_degrees_p1_median_p99", q3(ang)},
            {"kept_column_offset_cells_p1_median_p99", q3(dc)}, {"kept_row_offset_cells_p1_median_p99", q3(dr)}};
    }
    // In/out: per normal side, the share of its kept pairs whose ray goes towards the turn's centre.
    const auto cueShare = [&](std::size_t k) { return cued[k] ? 100. * double(towards[k]) / double(cued[k]) : std::nan(""); };
    report["inward"] = {{"plus_normal_towards_turn_centre_percent", cueShare(0)}, {"minus_normal_towards_turn_centre_percent", cueShare(1)},
                        {"kept_pairs_with_cue_plus_minus", cued}, {"inward_side", cueShare(0) > cueShare(1) ? "+normal" : "-normal"}};
    tell("report: " + report.dump());

    // seeds_<n>.f32: n records of 9 float32: column, row, side (+1/-1 along the normal), hit column, hit row,
    // distance (voxels), angle between the normals (degrees), gate flags (1 hit, 2 angle, 4 back, 8 offset),
    // turn-centre sign (+1: the turn's centre along +normal, 0 not known). Grid positions are in the window.
    std::ofstream(out / ("seeds_" + std::to_string(seeds.size()) + ".f32"), std::ios::binary).write(reinterpret_cast<const char*>(seeds.data()), std::streamsize(seeds.size() * sizeof(Seed)));

    // Start values: per side, the kept seeds' offsets on the seed lattice, push-pull filled, bilinear to every vertex.
    const int64_t sr = (rows + stride - 1) / stride, sc = (cols + stride - 1) / stride;
    std::array<std::vector<float>, 2> offsets;
    for (int side = 0; side < 2; ++side) {
        std::vector<float> lv(std::size_t(2 * sr * sc), 0.f), lw(std::size_t(sr * sc), 0.f);
        for (const auto& sd : seeds) {
            if ((int(sd.flags) & 15) != 15 || (sd.side > 0) != (side == 0)) continue;
            const auto o = std::size_t((int64_t(sd.r) / stride) * sc + int64_t(sd.c) / stride);
            lv[2 * o] = sd.qc - sd.c; lv[2 * o + 1] = sd.qr - sd.r; lw[o] = 1;
        }
        if (std::count(lw.begin(), lw.end(), 1.f) == 0) throw std::runtime_error(std::string("no kept seeds on the ") + (side ? "-" : "+") + "normal side");
        pushPull(lv, lw, sr, sc, 2, workers);
        auto& full = offsets[std::size_t(side)];
        full.assign(std::size_t(2 * rows * cols), 0.f);
        vc::objects::parallelFor(std::size_t(rows), workers, [&](std::size_t r) {
            for (int64_t c = 0; c < cols; ++c) {
                const float y = std::min(float(r) / float(stride), float(sr - 1)), x = std::min(float(c) / float(stride), float(sc - 1));
                const int64_t y0 = std::min<int64_t>(int64_t(y), std::max<int64_t>(sr - 2, 0)), x0 = std::min<int64_t>(int64_t(x), std::max<int64_t>(sc - 2, 0));
                const int64_t y1 = std::min(y0 + 1, sr - 1), x1 = std::min(x0 + 1, sc - 1);
                const float fy = y - float(y0), fx = x - float(x0);
                for (int q = 0; q < 2; ++q) {
                    const auto at = [&](int64_t yy, int64_t xx) { return lv[std::size_t(2 * (yy * sc + xx) + q)]; };
                    full[2 * (r * std::size_t(cols) + std::size_t(c)) + std::size_t(q)] = (1 - fy) * ((1 - fx) * at(y0, x0) + fx * at(y0, x1)) + fy * ((1 - fx) * at(y1, x0) + fx * at(y1, x1));
                }
            }
        });
    }
    tell("start offsets filled from the kept seeds");

    // The pairing solve.
    vc::geometry::SheetPairingOptions po;
    po.device = cfg.at("device").get<int>();
    const Json pc = cfg.value("pairing", Json::object());
    po.levels = pc.value("levels", po.levels); po.steps = pc.value("steps", po.steps); po.rate = pc.value("rate", po.rate);
    po.side = pc.value("side", po.side); po.normal = pc.value("normal", po.normal); po.smooth = pc.value("smooth", po.smooth);
    po.fold = pc.value("fold", po.fold); po.foldFloor = pc.value("fold_floor", po.foldFloor); po.inverse = pc.value("inverse", po.inverse);
    po.stride = pc.value("stride", po.stride); po.tolerance = pc.value("tolerance", po.tolerance); po.checkEvery = pc.value("check_every", po.checkEvery);
    po.tell = tell;
    std::vector<float> unitNormals(nrm.size());
    for (std::size_t i = 0; i < valid.size(); ++i)
        for (int d = 0; d < 3; ++d) unitNormals[3 * i + std::size_t(d)] = valid[i] && std::isfinite(nrm[3 * i + std::size_t(d)]) ? nrm[3 * i + std::size_t(d)] : 0.f;
    std::vector<uint8_t> solvable(valid.size());
    for (std::size_t i = 0; i < valid.size(); ++i) solvable[i] = valid[i] && finite(V3{nrm[3 * i], nrm[3 * i + 1], nrm[3 * i + 2]}) ? 1 : 0;
    const auto solveReport = [&](const vc::geometry::SheetPairingReport& solved) {
        Json steps = Json::array();
        for (const auto& st : solved.steps)
            steps.push_back({{"step", st.step}, {"side", st.side}, {"normal", st.normal}, {"smooth", st.smooth}, {"fold", st.fold}, {"inverse", st.inverse},
                             {"paired_plus_minus_percent", {100 * st.paired[0], 100 * st.paired[1]}}});
        return Json{{"steps", steps}, {"seconds", solved.seconds}, {"stopped_at_step", solved.stoppedAt}};
    };
    const std::size_t nv = valid.size();
    double validCount = 0;
    for (const auto v : solvable) validCount += v;
    const auto pctOf = [&](double k) { return validCount > 0 ? 100 * k / validCount : 0.; };

    // Measuring the solved pairs. Per side and vertex: the half thickness h = n_P . (Q - P) / 2 and why it is not
    // used: NoPartner (partner cell not valid, or Q not on that side), or unreliable (sheets touching or crossing):
    // Gap (full gap below min_gap voxels), Turn (column offset off the side's overall turn length by more than
    // band_share of it), Inverse (|d_s(u) + d_-s(u + d_s(u))| above inverse_tol cells), Fold (det(I + grad d) below fold_floor).
    enum : uint8_t { NoPartner = 1, Gap = 2, Turn = 4, Inverse = 8, Fold = 16 };
    const double minGap = cfg.value("min_gap", 4.), inverseTol = cfg.value("inverse_tol", 8.);
    const int64_t dilate = cfg.value("unreliable_dilate", int64_t{4});
    struct Measured { std::array<std::vector<float>, 2> h; std::array<std::vector<uint8_t>, 2> why; };
    const auto measure = [&]() {
        Measured m;
        for (int side = 0; side < 2; ++side) {
            const float sign = side ? -1.f : 1.f;
            auto& h = m.h[std::size_t(side)]; auto& why = m.why[std::size_t(side)];
            h.assign(nv, 0.f); why.assign(nv, 0);
            const auto& d = offsets[std::size_t(side)];
            const auto& other = offsets[std::size_t(1 - side)];
            const double turn = overall[side ? -1 : 1];
            std::vector<float> xy(2 * nv), q(3 * nv);
            for (std::size_t i = 0; i < nv; ++i) { xy[2 * i] = float(int64_t(i) % cols) + d[2 * i]; xy[2 * i + 1] = float(int64_t(i) / cols) + d[2 * i + 1]; }
            vc::objects::parallelFor(std::size_t(rows), workers, [&](std::size_t r) {
                const std::size_t o = r * std::size_t(cols);
                surface.pointsAt(&xy[2 * o], std::size_t(cols), vcr::grid::Interpolation::Linear, &q[3 * o]);
                for (std::size_t i = o; i < o + std::size_t(cols); ++i) {
                    if (!solvable[i]) continue;
                    const int64_t c = int64_t(i - o);
                    const V3 qq{q[3 * i], q[3 * i + 1], q[3 * i + 2]};
                    const float along = finite(qq) ? dot(sub(qq, P(int64_t(r), c)), N(int64_t(r), c)) * sign : 0.f;
                    if (!(along > 0)) { why[i] = NoPartner; continue; }
                    h[i] = along / 2;
                    uint8_t bad = 0;
                    if (along < minGap) bad |= Gap;
                    if (!(d[2 * i] * turn > 0) || std::abs(d[2 * i] - turn) > share * std::abs(turn)) bad |= Turn;
                    // The other side's offset at the partner, bilinear over valid vertices.
                    const float x = xy[2 * i], y = xy[2 * i + 1];
                    const int64_t x0 = std::clamp<int64_t>(int64_t(std::floor(x)), 0, cols - 2), y0 = std::clamp<int64_t>(int64_t(std::floor(y)), 0, rows - 2);
                    const float fx = x - float(x0), fy = y - float(y0);
                    const auto at = [&](int64_t yy, int64_t xx, int k) { return other[std::size_t(2 * (yy * cols + xx) + k)]; };
                    float back[2];
                    for (int k = 0; k < 2; ++k) back[k] = (1 - fy) * ((1 - fx) * at(y0, x0, k) + fx * at(y0, x0 + 1, k)) + fy * ((1 - fx) * at(y0 + 1, x0, k) + fx * at(y0 + 1, x0 + 1, k));
                    if (std::hypot(d[2 * i] + back[0], d[2 * i + 1] + back[1]) > inverseTol) bad |= Inverse;
                    if (c + 1 < cols && int64_t(r) + 1 < rows && solvable[i + 1] && solvable[i + std::size_t(cols)]) {
                        const float a = 1 + d[2 * (i + 1)] - d[2 * i], b = d[2 * (i + std::size_t(cols))] - d[2 * i];
                        const float cc = d[2 * (i + 1) + 1] - d[2 * i + 1], e = 1 + d[2 * (i + std::size_t(cols)) + 1] - d[2 * i + 1];
                        if (a * e - b * cc < float(po.foldFloor)) bad |= Fold;
                    }
                    why[i] = bad;
                }
            });
        }
        return m;
    };
    // Unreliable (any reason but NoPartner), dilated by `dilate` cells (square window).
    const auto unreliable = [&](const std::vector<uint8_t>& why) {
        std::vector<uint8_t> a(nv), b(nv, 0);
        for (std::size_t i = 0; i < nv; ++i) a[i] = (why[i] & ~NoPartner) ? 1 : 0;
        vc::objects::parallelFor(std::size_t(rows), workers, [&](std::size_t r) {
            int64_t count = 0;
            const std::size_t o = r * std::size_t(cols);
            for (int64_t c = 0; c < std::min(cols, dilate); ++c) count += a[o + std::size_t(c)];
            for (int64_t c = 0; c < cols; ++c) {
                if (c + dilate < cols) count += a[o + std::size_t(c + dilate)];
                if (c - dilate - 1 >= 0) count -= a[o + std::size_t(c - dilate - 1)];
                b[o + std::size_t(c)] = count > 0;
            }
        });
        vc::objects::parallelFor(std::size_t(cols), workers, [&](std::size_t c) {
            int64_t count = 0;
            for (int64_t r = 0; r < std::min(rows, dilate); ++r) count += b[std::size_t(r * cols) + c];
            for (int64_t r = 0; r < rows; ++r) {
                if (r + dilate < rows) count += b[std::size_t((r + dilate) * cols) + c];
                if (r - dilate - 1 >= 0) count -= b[std::size_t((r - dilate - 1) * cols) + c];
                a[std::size_t(r * cols) + c] = count > 0;
            }
        });
        return a;
    };
    const auto measureReport = [&](const Measured& m) {
        Json j;
        for (int side = 0; side < 2; ++side) {
            const auto& why = m.why[std::size_t(side)];
            const auto dil = unreliable(why);
            double partnerless = 0, gap = 0, turnOff = 0, inv = 0, fold = 0, anyBad = 0, dilated = 0, used = 0;
            for (std::size_t i = 0; i < nv; ++i) {
                if (!solvable[i]) continue;
                const uint8_t w = why[i];
                partnerless += (w & NoPartner) != 0; gap += (w & Gap) != 0; turnOff += (w & Turn) != 0; inv += (w & Inverse) != 0; fold += (w & Fold) != 0;
                anyBad += (w & ~NoPartner) != 0; dilated += dil[i]; used += !(w & NoPartner) && !dil[i];
            }
            j[side ? "minus_normal" : "plus_normal"] = {{"no_partner_percent", pctOf(partnerless)}, {"gap_below_min_percent", pctOf(gap)}, {"off_turn_percent", pctOf(turnOff)},
                {"inverse_off_percent", pctOf(inv)}, {"fold_percent", pctOf(fold)}, {"unreliable_percent", pctOf(anyBad)}, {"unreliable_dilated_percent", pctOf(dilated)},
                {"measured_used_percent", pctOf(used)}};
        }
        return j;
    };

    vc::geometry::SheetPairingReport solved;
    const auto startOffsets = offsets;
    vc::geometry::solveSheetPairing(rows, cols, surface.xyz(), unitNormals, solvable, offsets, po, &solved);
    report["pairing"] = solveReport(solved);
    tell("pairing solved in " + std::to_string(solved.seconds) + " s");
    auto measured = measure();
    report["support_first_solve"] = measureReport(measured);
    tell("support after the first solve: " + report["support_first_solve"].dump());
    // Second solve: no data terms where the pairs are unreliable (dilated); the offsets there follow the smoothness.
    {
        std::vector<uint8_t> noData(nv, 0);
        for (int side = 0; side < 2; ++side) {
            const auto dil = unreliable(measured.why[std::size_t(side)]);
            for (std::size_t i = 0; i < nv; ++i) if (dil[i]) noData[i] |= uint8_t(1 << side);
        }
        vc::geometry::SheetPairingReport again;
        vc::geometry::solveSheetPairing(rows, cols, surface.xyz(), unitNormals, solvable, offsets, po, &again, noData);
        report["pairing_without_unreliable"] = solveReport(again);
        tell("pairing without the unreliable pairs solved in " + std::to_string(again.seconds) + " s");
    }
    measured = measure();
    report["support"] = measureReport(measured);
    tell("support: " + report["support"].dump());

    // Thicknesses as the total gap T = h_in + h_out and the split rho = h_in / T. Data: T where a side is used (both:
    // their sum, one: twice its h), rho where both are. Each blurred (normalised Gaussian, sigma smooth_cells), filled
    // by push-pull where no data reaches; rho then returns to 1/2 with the distance d (cells) from its data:
    // rho = 1/2 + (rho - 1/2) exp(-d / ratio_decay).
    const bool plusIsIn = report["inward"]["inward_side"] == "+normal";
    const std::size_t inSide = plusIsIn ? 0 : 1, outSide = 1 - inSide;
    std::array<std::vector<uint8_t>, 2> used;
    for (int side = 0; side < 2; ++side) {
        const auto dil = unreliable(measured.why[std::size_t(side)]);
        used[std::size_t(side)].assign(nv, 0);
        for (std::size_t i = 0; i < nv; ++i) used[std::size_t(side)][i] = solvable[i] && !(measured.why[std::size_t(side)][i] & NoPartner) && !dil[i];
    }
    std::vector<float> T(nv, 0.f), Tw(nv, 0.f), rho(nv, 0.f), rw(nv, 0.f);
    for (std::size_t i = 0; i < nv; ++i) {
        const bool a = used[inSide][i], b = used[outSide][i];
        const float hi = measured.h[inSide][i], ho = measured.h[outSide][i];
        if (a && b) { T[i] = hi + ho; Tw[i] = 1; rho[i] = hi / (hi + ho); rw[i] = 1; }
        else if (a) { T[i] = 2 * hi; Tw[i] = 1; }
        else if (b) { T[i] = 2 * ho; Tw[i] = 1; }
    }
    const double sigma = cfg.value("smooth_cells", 2.), decay = cfg.value("ratio_decay", 64.);
    const auto blurFill = [&](std::vector<float>& v, const std::vector<float>& w) {
        const int64_t rad = int64_t(std::ceil(3 * sigma));
        std::vector<float> kern(std::size_t(2 * rad + 1));
        for (int64_t k = -rad; k <= rad; ++k) kern[std::size_t(k + rad)] = sigma > 0 ? float(std::exp(-double(k * k) / (2 * sigma * sigma))) : (k == 0 ? 1.f : 0.f);
        std::vector<float> num(nv), den(nv), num2(nv), den2(nv);
        for (std::size_t i = 0; i < nv; ++i) { num[i] = v[i] * w[i]; den[i] = w[i]; }
        vc::objects::parallelFor(std::size_t(rows), workers, [&](std::size_t r) {
            for (int64_t c = 0; c < cols; ++c) {
                float a = 0, b = 0;
                for (int64_t k = -rad; k <= rad; ++k) {
                    const int64_t cc = c + k;
                    if (cc < 0 || cc >= cols) continue;
                    const std::size_t j = r * std::size_t(cols) + std::size_t(cc);
                    a += kern[std::size_t(k + rad)] * num[j]; b += kern[std::size_t(k + rad)] * den[j];
                }
                num2[r * std::size_t(cols) + std::size_t(c)] = a; den2[r * std::size_t(cols) + std::size_t(c)] = b;
            }
        });
        vc::objects::parallelFor(std::size_t(cols), workers, [&](std::size_t c) {
            for (int64_t r = 0; r < rows; ++r) {
                float a = 0, b = 0;
                for (int64_t k = -rad; k <= rad; ++k) {
                    const int64_t rr = r + k;
                    if (rr < 0 || rr >= rows) continue;
                    const std::size_t j = std::size_t(rr * cols) + c;
                    a += kern[std::size_t(k + rad)] * num2[j]; b += kern[std::size_t(k + rad)] * den2[j];
                }
                num[std::size_t(r * cols) + c] = a; den[std::size_t(r * cols) + c] = b;
            }
        });
        // Where the blur reaches data (more than 1 % of a full kernel's weight), its normalised value; elsewhere push-pull.
        const float full = [&] { float t = 0; for (const float k : kern) t += k; return t * t; }();
        std::vector<float> fw(nv, 0.f);
        for (std::size_t i = 0; i < nv; ++i) if (den[i] > .01f * full) { v[i] = num[i] / den[i]; fw[i] = 1; }
        pushPull(v, fw, rows, cols, 1, workers);
    };
    blurFill(T, Tw);
    blurFill(rho, rw);
    {
        // Manhattan distance (cells, vc_reader; saturates at 255) to the nearest rho datum.
        std::vector<uint8_t> foreground(nv), manhattan(nv);
        for (std::size_t i = 0; i < nv; ++i) foreground[i] = rw[i] > 0 ? 0 : 1;
        vcr::distance::manhattan(foreground.data(), manhattan.data(), {std::size_t(rows), std::size_t(cols)});
        std::vector<float> dist(nv);
        for (std::size_t i = 0; i < nv; ++i) dist[i] = float(manhattan[i]);
        for (std::size_t i = 0; i < nv; ++i) rho[i] = 0.5f + (rho[i] - 0.5f) * float(std::exp(-double(dist[i]) / decay));
    }
    std::vector<float> halfIn(nv), halfOut(nv);
    std::vector<uint8_t> mask(nv, 0);
    for (std::size_t i = 0; i < nv; ++i) {
        if (!solvable[i]) { halfIn[i] = halfOut[i] = -1; continue; }
        halfIn[i] = rho[i] * T[i]; halfOut[i] = (1 - rho[i]) * T[i];
        const auto dilIn = measured.why[inSide][i], dilOut = measured.why[outSide][i];
        mask[i] = uint8_t(((dilIn & ~NoPartner) ? 1 : 0) | ((dilOut & ~NoPartner) ? 2 : 0) | ((dilIn & NoPartner) ? 4 : 0) | ((dilOut & NoPartner) ? 8 : 0));
    }
    {
        const auto q3 = [&](const std::vector<float>& f) { std::vector<double> v; for (std::size_t i = 0; i < nv; ++i) if (solvable[i]) v.push_back(f[i]); return Json{quantile(v, .01), quantile(v, .5), quantile(v, .99)}; };
        double both = 0, one = 0;
        for (std::size_t i = 0; i < nv; ++i) { both += rw[i] > 0; one += Tw[i] > 0 && !(rw[i] > 0); }
        report["half_thickness"] = {{"inward_normal_side", plusIsIn ? "+n" : "-n"}, {"both_sides_used_percent", pctOf(both)}, {"one_side_used_percent", pctOf(one)},
                                    {"total_gap_voxels_p1_median_p99", q3(T)}, {"split_in_share_p1_median_p99", q3(rho)},
                                    {"half_in_voxels_p1_median_p99", q3(halfIn)}, {"half_out_voxels_p1_median_p99", q3(halfOut)}};
        tell("half thicknesses: " + report["half_thickness"].dump());
    }
    (void)startOffsets;

    {
        std::vector<float> raw(std::size_t(4 * rows * cols));
        for (std::size_t i = 0; i < valid.size(); ++i)
            for (int s2 = 0; s2 < 2; ++s2) for (int q = 0; q < 2; ++q) raw[4 * i + std::size_t(2 * s2 + q)] = solvable[i] ? offsets[std::size_t(s2)][2 * i + std::size_t(q)] : NAN;
        std::ofstream(out / ("offsets_" + std::to_string(rows) + "x" + std::to_string(cols) + ".f32"), std::ios::binary).write(reinterpret_cast<const char*>(raw.data()), std::streamsize(raw.size() * sizeof(float)));
    }
    // unreliable.tif: bit 1 in side unreliable (touching / crossing / off turn / fold, before dilation), bit 2 out side
    // unreliable, bit 4 in side without partner, bit 8 out side without partner.
    vcr::tifxyz::WriteOptions wo;
    wo.channels = {{"half_in", halfIn.data(), "<f4", rows, cols, 1}, {"half_out", halfOut.data(), "<f4", rows, cols, 1}, {"unreliable", mask.data(), "|u1", rows, cols, 1}};
    wo.overwrite = true;
    vcr::tifxyz::write(out / "surface", surface, wo);
    tell("written " + (out / "surface").string());
    std::ofstream(out / "report.json") << report.dump(1) << "\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc != 2) { std::cerr << "usage: vc_tifxyz_half_thickness <config.json>\n"; return 2; }
    try {
        std::ifstream in(argv[1]);
        if (!in) throw std::runtime_error(std::string("cannot read ") + argv[1]);
        return run(Json::parse(in));
    } catch (const std::exception& e) {
        std::cerr << "vc_tifxyz_half_thickness: " << e.what() << std::endl;
        return 1;
    }
}
