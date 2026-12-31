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
//   hash_block     the triangle hash lists blocks of this many quads per edge (4)
//   hash_cell      edge of the triangle hash cells, voxels (hash_block x vertex spacing)
//   angle_max      largest angle between the two normals of a kept pair, degrees (30)
//   back_radius    the ray back from the hit must land within this many grid cells of the vertex (4)
//   band_columns   columns per tile of the offset estimate (64)
//   band_rows      rows per tile of the offset estimate (64)
//   offset_tol     largest grid offset from the band's median offset, cells, rows and columns (16)
//   band_share     a tile counts when its median column offset has its side's overall sign and lies within this share
//                  of the side's overall median (0.25); the pairs of other bands are not kept
//   device         CUDA device of the pairing solve (required)
//   band_vertices  the whole pipeline runs in column bands of at most this many vertices, halos included (500000000)
//   band_halo      columns read either side of a band's core; partner reach plus tile_margin must fit (6144)
//   tile_vertices  GPU work in column tiles of at most this many vertices, halos included (500000000)
//   tile_margin    columns of a tile past its partner reach, and of the blend between solve tiles (512)
//   pairing        SheetPairingOptions: stride, levels, steps, tolerance, check_every, rate, side, normal, smooth, fold, fold_floor, inverse
//   min_gap        full gaps below this many voxels are unreliable (touching / crossing sheets) (4)
//   inverse_tol    pairs whose inverse misses by more than this many cells are unreliable (8)
//   unreliable_dilate  unreliable areas grow by this many cells (4)
//   outlier_factor h more than this factor above or below its local (16 x 16 cell) median is not used (3)
//   sideways_max   pairs whose partner lies off the normal line by more than this times the full gap are unreliable (0.5)
//   smooth_cells   sigma of the blur of the total gap and the split, cells (2)
//   ratio_decay    distance from two-sided data over which the split returns to 1:1, cells (64)
//   workers        threads (32)
//   write_offsets  also write the solved offsets (false)
//
// Writes <out>/surface (x/y/z/mask as read, half_in.tif, half_out.tif: float32 voxels, -1 at invalid vertices; unreliable.tif: uint8 bits, see below),
// (several bands: band<k>_ prefixed per band files) <out>/offsets_<rows>x<cols>.f32 (4 float32 per vertex: +n column, row, -n column, row offsets of the solved pairing,
// NaN at invalid vertices; only with write_offsets: true), seeds_<n>.f32 and report.json.
#include <vc_object_store/ParallelFor.hpp>
#include <vc_object_store/geometry/GridNormals.hpp>
#include <vc_object_store/geometry/SheetPairing.hpp>
#include <vc_reader/distance_transform.hpp>
#include <vc_reader/tifxyz.hpp>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <tuple>
#include <filesystem>
#include <functional>
#include <future>
#include <optional>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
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

// The grid's quads, each two triangles, in blocks of block x block quads in a uniform hash of cells (built with vc_object_store's parallel sort);
// rays walk the cells (Amanatides-Woo).
struct TriangleHash {
    int64_t rows = 0, cols = 0;
    const std::vector<float>* xyz = nullptr;
    const std::vector<uint8_t>* valid = nullptr;
    float cell = 64;
    int64_t block = 4;  // quads per block edge: the hash lists blocks of block x block quads
    std::vector<std::pair<uint64_t, uint32_t>> entries;  // sorted (cell key, block index)

    static uint64_t key(int64_t i, int64_t j, int64_t k) { return (uint64_t(i & 0x1fffff) << 42) | (uint64_t(j & 0x1fffff) << 21) | uint64_t(k & 0x1fffff); }
    V3 at(int64_t r, int64_t c) const { const auto n = std::size_t(3 * (r * cols + c)); return {(*xyz)[n], (*xyz)[n + 1], (*xyz)[n + 2]}; }
    bool ok(int64_t r, int64_t c) const { return (*valid)[std::size_t(r * cols + c)] != 0; }
    bool quad(int64_t r, int64_t c) const { return ok(r, c) && ok(r + 1, c) && ok(r, c + 1) && ok(r + 1, c + 1); }

    void build(std::size_t workers, const std::function<void(const std::string&)>& tell)
    {
        const auto started = std::chrono::steady_clock::now();
        const auto since = [&] { return std::to_string(std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()); };
        const int64_t bc = (cols - 1 + block - 1) / block, nb = ((rows - 1 + block - 1) / block) * bc;
        if (nb > int64_t(std::numeric_limits<uint32_t>::max())) throw std::runtime_error("grid too large for the triangle hash");
        std::vector<std::vector<std::pair<uint64_t, uint32_t>>> parts(workers);
        vc::objects::parallelFor(workers, workers, [&](std::size_t w) {
            auto& mine = parts[w];
            for (int64_t q = int64_t(w); q < nb; q += int64_t(workers)) {
                V3 lo{1e30f, 1e30f, 1e30f}, hi{-1e30f, -1e30f, -1e30f};
                bool any = false;
                for (int64_t r = (q / bc) * block; r < std::min(rows - 1, (q / bc + 1) * block); ++r)
                    for (int64_t c = (q % bc) * block; c < std::min(cols - 1, (q % bc + 1) * block); ++c) {
                        if (!quad(r, c)) continue;
                        any = true;
                        for (const auto& p : {at(r, c), at(r + 1, c), at(r, c + 1), at(r + 1, c + 1)})
                            for (int d = 0; d < 3; ++d) { lo[d] = std::min(lo[d], p[d]); hi[d] = std::max(hi[d], p[d]); }
                    }
                if (!any) continue;
                for (int64_t i = int64_t(std::floor(lo[0] / cell)); i <= int64_t(std::floor(hi[0] / cell)); ++i)
                    for (int64_t j = int64_t(std::floor(lo[1] / cell)); j <= int64_t(std::floor(hi[1] / cell)); ++j)
                        for (int64_t k = int64_t(std::floor(lo[2] / cell)); k <= int64_t(std::floor(hi[2] / cell)); ++k) mine.emplace_back(key(i, j, k), uint32_t(q));
            }
        });
        tell("triangle hash: entries listed after " + since() + " s");
        std::vector<std::vector<std::pair<uint64_t, uint32_t>>*> pointers;
        for (auto& p : parts) pointers.push_back(&p);
        entries = vc::objects::parallelSortedConcat(pointers, std::less<std::pair<uint64_t, uint32_t>>{}, workers);
        tell("triangle hash: sorted after " + since() + " s");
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
        const int64_t bc = (cols - 1 + block - 1) / block;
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
            auto it = std::lower_bound(entries.begin(), entries.end(), std::pair<uint64_t, uint32_t>{k, 0});
            for (; it != entries.end() && it->first == k; ++it) {
                const int64_t b = it->second;
                for (int64_t r = (b / bc) * block; r < std::min(rows - 1, (b / bc + 1) * block); ++r)
                    for (int64_t c = (b % bc) * block; c < std::min(cols - 1, (b % bc + 1) * block); ++c) {
                        if ((std::abs(r - ownR) <= own && std::abs(c - ownC) <= own) || !quad(r, c)) continue;
                        const V3 p00 = at(r, c), p01 = at(r, c + 1), p10 = at(r + 1, c), p11 = at(r + 1, c + 1);
                        float t, u, v;
                        if (triangle(o, d, p00, p01, p10, t, u, v) && t > 0 && t <= reach && (best.t < 0 || t < best.t)) best = {t, float(c) + u, float(r) + v};
                        if (triangle(o, d, p11, p10, p01, t, u, v) && t > 0 && t <= reach && (best.t < 0 || t < best.t)) best = {t, float(c + 1) - u, float(r + 1) - v};
                    }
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

// Columns [a, b) of a rows x cols grid with k values per vertex.
template<class T> std::vector<T> columnsOf(const std::vector<T>& full, int64_t rows, int64_t cols, int k, int64_t a, int64_t b, std::size_t workers)
{
    const int64_t w = b - a;
    std::vector<T> part(std::size_t(rows * w * k));
    vc::objects::parallelFor(std::size_t(rows), workers, [&](std::size_t r) {
        std::copy_n(full.begin() + std::ptrdiff_t((int64_t(r) * cols + a) * k), w * k, part.begin() + std::ptrdiff_t(int64_t(r) * w * k));
    });
    return part;
}
// Columns [from, to) of `part` (columns [a, a + width) of the grid) into the grid.
template<class T> void putColumns(std::vector<T>& full, const std::vector<T>& part, int64_t rows, int64_t cols, int k, int64_t a, int64_t width, int64_t from, int64_t to, std::size_t workers)
{
    vc::objects::parallelFor(std::size_t(rows), workers, [&](std::size_t r) {
        std::copy_n(part.begin() + std::ptrdiff_t((int64_t(r) * width + from - a) * k), (to - from) * k, full.begin() + std::ptrdiff_t((int64_t(r) * cols + from) * k));
    });
}

// A tile's view of whole-grid arrays: the arrays themselves when the tile is the whole grid, else copies of its
// columns, held here.
struct TileArrays {
    int64_t rows, cols, a, b;
    std::size_t workers;
    std::deque<std::vector<float>> floats;
    std::deque<std::vector<uint8_t>> bytes;
    bool whole() const { return a == 0 && b == cols; }
    const std::vector<float>& of(const std::vector<float>& full, int k) { return whole() ? full : floats.emplace_back(columnsOf(full, rows, cols, k, a, b, workers)); }
    const std::vector<uint8_t>& of(const std::vector<uint8_t>& full, int k) { return whole() ? full : bytes.emplace_back(columnsOf(full, rows, cols, k, a, b, workers)); }
};

double quantile(std::vector<double> v, double q)
{
    if (v.empty()) return std::nan("");
    const auto k = std::size_t(std::clamp(q, 0., 1.) * double(v.size() - 1));
    std::nth_element(v.begin(), v.begin() + std::ptrdiff_t(k), v.end());
    return v[k];
}

// A band's output: its grid and channels (rows of `pitch` vertices) whose columns [core, core + width) go to column
// `at` of the output.
struct BandColumns {
    int64_t at = 0, width = 0, core = 0, pitch = 0;
    std::unique_ptr<vcr::tifxyz::Surface> surface;
    std::vector<float> halfIn, halfOut;
    std::vector<uint8_t> mask;
};
// One column band: `coords`, the grid's `window` (the band's core columns [core0, core1) of it and their halo), the
// whole pipeline on it; the core's columns (at column `at0` of the output) are returned. `gpuStarts` runs once, as the
// GPU work begins (the host is free then). Files of the band are named with `prefix`. A partner reach (columns) above
// `maxReach` throws: the halo would not hold the core's partners.
struct BandResult { Json report; std::string inward; BandColumns columns; };
BandResult processBand(const Json& cfg, vcr::tifxyz::Coordinates coords, const vcr::tifxyz::Metadata& metadata, double spacing,
                       const std::array<int64_t, 4>& window, int64_t core0, int64_t core1, double maxReach, int64_t at0,
                       const std::function<void()>& gpuStarts, const std::string& prefix, const std::function<void(const std::string&)>& tell)
{
    const std::filesystem::path out = cfg.at("out").get<std::string>();
    const std::size_t workers = cfg.value("workers", std::size_t{32});
    const int64_t rows = coords.rows, cols = coords.cols;
    auto owned = std::make_unique<vcr::tifxyz::Surface>(rows, cols, std::move(coords.xyz), std::move(coords.valid), metadata);
    auto& surface = *owned;
    tell("read " + std::to_string(rows) + " x " + std::to_string(cols) + " vertices at " + std::to_string(spacing) + " voxels");

    const auto& valid = surface.valid();
    const auto P = [&](int64_t r, int64_t c) { const auto n = std::size_t(3 * (r * cols + c)); return V3{surface.xyz()[n], surface.xyz()[n + 1], surface.xyz()[n + 2]}; };
    // Vertex normals on the fly (vc::geometry::gridNormal, as the device computes them); NaN where a vertex has none.
    const auto N = [&](int64_t r, int64_t c) { V3 n{NAN, NAN, NAN}; vc::geometry::gridNormal(surface.xyz().data(), valid.data(), rows, cols, r, c, n.data()); return n; };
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
    hash.block = cfg.value("hash_block", hash.block);
    hash.cell = float(cfg.value("hash_cell", double(hash.block) * spacing));
    if (hash.block < 1 || !(hash.cell > 0)) throw std::runtime_error("hash_block must be at least 1, hash_cell positive");
    hash.build(workers, tell);
    tell("triangle hash: " + std::to_string(hash.entries.size()) + " cell entries");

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
    {
        std::vector<std::pair<const std::pair<int, int64_t>, std::pair<std::vector<double>, std::vector<double>>>*> entries;
        for (auto& e : bandOffsets) entries.push_back(&e);
        std::vector<std::array<double, 2>> medians(entries.size());
        vc::objects::parallelFor(entries.size(), workers, [&](std::size_t k) { medians[k] = {quantile(entries[k]->second.first, .5), quantile(entries[k]->second.second, .5)}; });
        for (std::size_t k = 0; k < entries.size(); ++k) median[entries[k]->first] = medians[k];
    }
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
    vc::objects::parallelFor(seeds.size(), workers, [&](std::size_t k) {
        auto& s = seeds[k];
        if (!(int(s.flags) & Angle && int(s.flags) & Back)) return;
        const auto found = median.find({int(s.side), tileOf(s.c, s.r)});
        if (found == median.end()) return;
        const auto& m = found->second;
        if (std::abs(s.qc - s.c - m[0]) <= tol && std::abs(s.qr - s.r - m[1]) <= tol) s.flags = float(int(s.flags) | Offset);
    });
    tell("offset gate");

    // Crossing seeds: a ray whose first hit lies on the other neighbouring turn (column offset of the other side's turn,
    // within band_share of it): that turn crosses this sheet there. The seed's stride x stride block is crossed (both sides).
    std::vector<uint8_t> crossed(std::size_t(rows * cols), 0);
    int64_t crossingSeeds = 0, hitSeeds = 0;
    for (const auto& sd : seeds) {
        if (!(int(sd.flags) & Hit)) continue;
        ++hitSeeds;
        const double other = overall[-int(sd.side)], off = sd.qc - sd.c;
        if (!(off * other > 0) || std::abs(off - other) > share * std::abs(other)) continue;
        ++crossingSeeds;
        const int64_t r = int64_t(sd.r), c = int64_t(sd.c);
        for (int64_t rr = std::max<int64_t>(0, r - stride / 2); rr < std::min(rows, r + (stride + 1) / 2); ++rr)
            for (int64_t cc = std::max<int64_t>(0, c - stride / 2); cc < std::min(cols, c + (stride + 1) / 2); ++cc) crossed[std::size_t(rr * cols + cc)] = 1;
    }

    // In/out cue of the kept pairs: the centre of the vertex's turn, as the centroid of the valid vertices of its row
    // within half a turn length to either side (turn length: the tile's median column offset, both sides averaged);
    // +1 when it lies along +n. Left 0 when the turn does not fit into the grid or fewer than half its vertices are valid.
    // Prefix sums along the seed rows (every stride-th row).
    const int64_t seedRows = (rows + stride - 1) / stride;
    std::vector<double> rowSum(std::size_t(seedRows * (cols + 1) * 3), 0.);
    std::vector<int64_t> rowCount(std::size_t(seedRows * (cols + 1)), 0);
    vc::objects::parallelFor(std::size_t(seedRows), workers, [&](std::size_t sr) {
        const std::size_t r = sr * std::size_t(stride);
        for (int64_t c = 0; c < cols; ++c) {
            const auto o = sr * std::size_t(cols + 1) + std::size_t(c);
            const bool ok = valid[r * std::size_t(cols) + std::size_t(c)] != 0;
            rowCount[o + 1] = rowCount[o] + (ok ? 1 : 0);
            const V3 p = ok ? P(int64_t(r), c) : V3{0, 0, 0};
            for (int d = 0; d < 3; ++d) rowSum[3 * (o + 1) + std::size_t(d)] = rowSum[3 * o + std::size_t(d)] + p[d];
        }
    });
    vc::objects::parallelFor(seeds.size(), workers, [&](std::size_t k) {
        auto& s = seeds[k];
        if ((int(s.flags) & 15) != 15) return;
        const int64_t b = tileOf(s.c, s.r);
        const auto plus = median.find({1, b}), minus = median.find({-1, b});
        double length = 0; int counted = 0;
        if (plus == median.end() && minus == median.end()) return;
        if (plus != median.end()) { length += std::abs(plus->second[0]); ++counted; }
        if (minus != median.end()) { length += std::abs(minus->second[0]); ++counted; }
        const auto half = int64_t(std::llround(length / counted / 2)), c = int64_t(s.c), r = int64_t(s.r);
        if (c - half < 0 || c + half >= cols) return;
        const auto o0 = std::size_t((r / stride) * (cols + 1) + c - half), o1 = std::size_t((r / stride) * (cols + 1) + c + half + 1);
        const int64_t n = rowCount[o1] - rowCount[o0];
        if (2 * n < 2 * half + 1) return;
        V3 centre{};
        for (int d = 0; d < 3; ++d) centre[d] = float((rowSum[3 * o1 + std::size_t(d)] - rowSum[3 * o0 + std::size_t(d)]) / double(n));
        const float along = dot(sub(centre, P(r, c)), N(r, c));
        s.centreSign = along > 0 ? 1.f : along < 0 ? -1.f : 0.f;
    });
    tell("turn-centre cue");

    // Report: per side, the share of rays passing each gate in turn, and of the kept pairs the distance, angle and offsets.
    Json report{{"rows", rows}, {"columns", cols}, {"window", window}, {"spacing_voxels", spacing}, {"seed_vertices", at.size()},
                {"overall_median_column_offset_plus_minus", {overall[1], overall[-1]}}, {"bands_dropped", bandsDropped}, {"bands_kept", median.size()},
                {"crossing_rays_of_hits_percent", hitSeeds > 0 ? 100. * double(crossingSeeds) / double(hitSeeds) : 0.}};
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
    std::ofstream(out / (prefix + "seeds_" + std::to_string(seeds.size()) + ".f32"), std::ios::binary).write(reinterpret_cast<const char*>(seeds.data()), std::streamsize(seeds.size() * sizeof(Seed)));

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
    po.workers = workers;
    // Solved and measured: the vertices with a normal.
    std::vector<uint8_t> solvable(valid.size());
    vc::objects::parallelFor(std::size_t(rows), workers, [&](std::size_t r) {
        for (int64_t c = 0; c < cols; ++c) solvable[r * std::size_t(cols) + std::size_t(c)] = finite(N(int64_t(r), c)) ? 1 : 0;
    });
    const auto solveReport = [&](const vc::geometry::SheetPairingReport& solved) {
        Json steps = Json::array();
        for (const auto& st : solved.steps)
            steps.push_back({{"step", st.step}, {"side", st.side}, {"normal", st.normal}, {"smooth", st.smooth}, {"fold", st.fold}, {"inverse", st.inverse},
                             {"paired_plus_minus_percent", {100 * st.paired[0], 100 * st.paired[1]}}});
        return Json{{"steps", steps}, {"seconds", solved.seconds}, {"stopped_at_step", solved.stoppedAt}};
    };
    tell("solvable vertices");
    const std::size_t nv = valid.size();
    double validCount = 0;
    {
        std::vector<double> perRow(static_cast<std::size_t>(rows), 0.);
        vc::objects::parallelFor(std::size_t(rows), workers, [&](std::size_t r) {
            double n = 0;
            for (std::size_t i = r * std::size_t(cols); i < (r + 1) * std::size_t(cols); ++i) n += solvable[i];
            perRow[r] = n;
        });
        for (const double v : perRow) validCount += v;
    }
    const auto pctOf = [&](double k) { return validCount > 0 ? 100 * k / validCount : 0.; };

    // Measuring the solved pairs on the device (vc::geometry::measureSheetPairs): per side and vertex the half
    // thickness and why it is not used: NoPartner, or unreliable (sheets touching or crossing) for Gap (full gap
    // below min_gap voxels), Turn (column offset off the side's overall turn length by more than band_share of it),
    // Inverse (inverse_tol cells), Fold (fold_floor), Crossing (the partner sees the vertex on the wrong side of its own
    // normal, or a crossing seed ray's block), Sideways (partner off the normal line by more than sideways_max times
    // the full gap); unreliable dilated by unreliable_dilate cells.
    using vc::geometry::NoPartner;
    vc::geometry::SheetMeasureOptions mo;
    mo.device = po.device;
    mo.minGap = cfg.value("min_gap", mo.minGap); mo.inverseTol = cfg.value("inverse_tol", mo.inverseTol);
    mo.foldFloor = po.foldFloor; mo.turnShare = share; mo.turn = {overall[1], overall[-1]};
    mo.dilate = cfg.value("unreliable_dilate", mo.dilate);
    mo.sidewaysMax = cfg.value("sideways_max", mo.sidewaysMax);
    // Per side: the share of the solvable vertices per reason, in parallel over rows.
    const auto measureReport = [&](const vc::geometry::SheetMeasure& m) {
        Json j;
        for (int side = 0; side < 2; ++side) {
            const auto& why = m.why[std::size_t(side)];
            const auto& dil = m.dilated[std::size_t(side)];
            std::vector<std::array<double, 10>> perRow(static_cast<std::size_t>(rows));
            vc::objects::parallelFor(std::size_t(rows), workers, [&](std::size_t r) {
                std::array<double, 10> t{};  // local: neighbouring rows' tallies share cache lines
                for (std::size_t i = r * std::size_t(cols); i < (r + 1) * std::size_t(cols); ++i) {
                    if (!solvable[i]) continue;
                    const uint8_t w = why[i];
                    t[0] += (w & NoPartner) != 0; t[1] += (w & vc::geometry::Gap) != 0; t[2] += (w & vc::geometry::Turn) != 0; t[3] += (w & vc::geometry::Inverse) != 0;
                    t[4] += (w & vc::geometry::Fold) != 0; t[8] += (w & vc::geometry::Crossing) != 0; t[9] += (w & vc::geometry::Sideways) != 0; t[5] += (w & ~NoPartner) != 0; t[6] += dil[i]; t[7] += !(w & NoPartner) && !dil[i];
                }
                perRow[r] = t;
            });
            std::array<double, 10> t{};
            for (const auto& row : perRow) for (int k = 0; k < 10; ++k) t[std::size_t(k)] += row[std::size_t(k)];
            j[side ? "minus_normal" : "plus_normal"] = {{"no_partner_percent", pctOf(t[0])}, {"gap_below_min_percent", pctOf(t[1])}, {"off_turn_percent", pctOf(t[2])},
                {"inverse_off_percent", pctOf(t[3])}, {"fold_percent", pctOf(t[4])}, {"crossing_percent", pctOf(t[8])}, {"sideways_percent", pctOf(t[9])}, {"unreliable_percent", pctOf(t[5])}, {"unreliable_dilated_percent", pctOf(t[6])},
                {"measured_used_percent", pctOf(t[7])}};
        }
        return j;
    };

    // GPU tiles: column ranges [a, b) around cores [c0, c1) (cores aligned to the solve's coarsest unknown cells);
    // a grid within tile_vertices is one tile. Solve and measure tiles reach a partner's reach (the start offsets'
    // largest column offset) plus tile_margin beyond their cores; neighbouring solve tiles are blended linearly over
    // tile_margin columns around their seam. Measure and blur are per vertex / local, their tiles exact.
    const int64_t tileVertices = cfg.value("tile_vertices", int64_t{500000000}), margin = cfg.value("tile_margin", int64_t{512});
    if (margin < 2) throw std::runtime_error("tile_margin must be at least 2 columns");
    struct Tile { int64_t a, b, c0, c1; };
    const int64_t align = int64_t(po.stride) << (po.levels - 1);
    const auto tilesFor = [&](int64_t halo) {
        if (cols * rows <= tileVertices) return std::vector<Tile>{{0, cols, 0, cols}};
        const int64_t core = (tileVertices / rows - 2 * halo) / align * align;
        if (core < align) throw std::runtime_error("tile_vertices " + std::to_string(tileVertices) + " too small for " + std::to_string(rows) + " rows and a reach of " + std::to_string(halo) + " columns");
        std::vector<Tile> t;
        for (int64_t c0 = 0; c0 < cols; c0 += core) {
            const int64_t c1 = std::min(cols, c0 + core);
            t.push_back({std::max<int64_t>(0, (c0 - halo) / align * align), std::min(cols, c1 + halo), c0, c1});
        }
        return t;
    };
    float partnerReach = 0;
    for (const auto& side : offsets) {
        std::vector<float> most(std::size_t(rows), 0.f);
        vc::objects::parallelFor(std::size_t(rows), workers, [&](std::size_t r) {
            float m = 0;
            for (int64_t c = 0; c < cols; ++c) m = std::max(m, std::abs(side[2 * (r * std::size_t(cols) + std::size_t(c))]));
            most[r] = m;
        });
        for (const float m : most) partnerReach = std::max(partnerReach, m);
    }
    if (partnerReach > maxReach)
        throw std::runtime_error("partner reach " + std::to_string(partnerReach) + " columns does not fit band_halo less tile_margin (" + std::to_string(maxReach) + ")");
    const int64_t halo = int64_t(std::ceil(partnerReach)) + margin;
    const auto pairTiles = tilesFor(halo + mo.dilate);
    report["tiles"] = {{"tile_vertices", tileVertices}, {"reach_columns", partnerReach}, {"halo_columns", halo + mo.dilate}, {"count", pairTiles.size()}};
    tell("GPU tiles: " + std::to_string(pairTiles.size()) + " (partner reach " + std::to_string(partnerReach) + " columns)");
    const auto solveTiled = [&](const std::vector<uint8_t>& noData, const std::string& what) {
        Json out = Json::array();
        for (std::size_t k = 0; k < pairTiles.size(); ++k) {
            const auto& t = pairTiles[k];
            const int64_t w = t.b - t.a;
            TileArrays at{rows, cols, t.a, t.b, workers, {}, {}};
            std::array<std::vector<float>, 2> copied;
            if (!at.whole()) copied = {columnsOf(offsets[0], rows, cols, 2, t.a, t.b, workers), columnsOf(offsets[1], rows, cols, 2, t.a, t.b, workers)};
            auto& part = at.whole() ? offsets : copied;
            vc::geometry::SheetPairingReport solvedTile;
            vc::geometry::solveSheetPairing(rows, w, at.of(surface.xyz(), 3), at.of(valid, 1), at.of(solvable, 1), part, po, &solvedTile, noData.empty() ? noData : at.of(noData, 1));
            // Written (tiles only): the core and half the margin past it; the band of half a margin either side of the
            // seam with the previous tile blended linearly.
            const int64_t half = margin / 2, from = k ? t.c0 - half : 0, to = k + 1 < pairTiles.size() ? t.c1 + half : cols;
            for (int s = 0; s < 2 && !at.whole(); ++s) {
                auto& full = offsets[std::size_t(s)];
                if (k) {
                    vc::objects::parallelFor(std::size_t(rows), workers, [&](std::size_t r) {
                        for (int64_t c = from; c < t.c0 + half; ++c) {
                            const float u = (float(c - from) + .5f) / float(2 * half);
                            for (int q = 0; q < 2; ++q) {
                                float& v = full[2 * (r * std::size_t(cols) + std::size_t(c)) + std::size_t(q)];
                                v = (1 - u) * v + u * part[std::size_t(s)][2 * (r * std::size_t(w) + std::size_t(c - t.a)) + std::size_t(q)];
                            }
                        }
                    });
                }
                putColumns(full, part[std::size_t(s)], rows, cols, 2, t.a, w, k ? t.c0 + half : 0, to, workers);
            }
            Json j = solveReport(solvedTile);
            j["columns"] = {t.a, t.b};
            out.push_back(j);
            tell(what + " tile " + std::to_string(k + 1) + "/" + std::to_string(pairTiles.size()) + " solved in " + std::to_string(solvedTile.seconds) + " s");
        }
        return out;
    };
    const auto measure = [&]() {
        vc::geometry::SheetMeasure m;
        for (const auto& t : pairTiles) {
            const int64_t w = t.b - t.a;
            TileArrays at{rows, cols, t.a, t.b, workers, {}, {}};
            std::array<std::vector<float>, 2> copied;
            if (!at.whole()) copied = {columnsOf(offsets[0], rows, cols, 2, t.a, t.b, workers), columnsOf(offsets[1], rows, cols, 2, t.a, t.b, workers)};
            auto part = vc::geometry::measureSheetPairs(rows, w, at.of(surface.xyz(), 3), at.of(solvable, 1), at.of(valid, 1), at.whole() ? offsets : copied, at.of(crossed, 1), mo);
            if (at.whole()) return part;
            for (std::size_t s = 0; s < 2; ++s) {
                m.h[s].resize(nv); m.why[s].resize(nv); m.dilated[s].resize(nv);
                putColumns(m.h[s], part.h[s], rows, cols, 1, t.a, w, t.c0, t.c1, workers);
                putColumns(m.why[s], part.why[s], rows, cols, 1, t.a, w, t.c0, t.c1, workers);
                putColumns(m.dilated[s], part.dilated[s], rows, cols, 1, t.a, w, t.c0, t.c1, workers);
            }
        }
        return m;
    };

    gpuStarts();
    report["pairing"] = solveTiled({}, "pairing");
    auto measured = measure();
    report["support_first_solve"] = measureReport(measured);
    tell("support after the first solve: " + report["support_first_solve"].dump());
    // Second solve: no data terms where the pairs are unreliable (dilated); the offsets there follow the smoothness.
    {
        std::vector<uint8_t> noData(nv, 0);
        vc::objects::parallelFor(std::size_t(rows), workers, [&](std::size_t r) {
            for (std::size_t i = r * std::size_t(cols); i < (r + 1) * std::size_t(cols); ++i)
                noData[i] = uint8_t((measured.dilated[0][i] ? 1 : 0) | (measured.dilated[1][i] ? 2 : 0));
        });
        report["pairing_without_unreliable"] = solveTiled(noData, "pairing without the unreliable pairs");
    }
    measured = measure();
    report["support"] = measureReport(measured);
    tell("support: " + report["support"].dump());

    // Thicknesses: total gap T = h_in + h_out and split rho = h_in / T, blurred on the device in tiles
    // (vc::geometry::blurHalfThickness, smooth_cells), push-pull filled where the blur reaches no data, rho back to
    // 1/2 over ratio_decay cells from its data.
    const bool plusIsIn = report["inward"]["inward_side"] == "+normal";
    const std::size_t inSide = plusIsIn ? 0 : 1, outSide = 1 - inSide;
    std::array<std::vector<uint8_t>, 2> used{std::vector<uint8_t>(nv), std::vector<uint8_t>(nv)};
    std::vector<uint8_t> noRatio(nv);  // 0 where both sides are used (rho data), for its distance
    vc::objects::parallelFor(std::size_t(rows), workers, [&](std::size_t r) {
        for (std::size_t i = r * std::size_t(cols); i < (r + 1) * std::size_t(cols); ++i)
            for (std::size_t side = 0; side < 2; ++side) used[side][i] = solvable[i] && !(measured.why[side][i] & NoPartner) && !measured.dilated[side][i];
    });
    // Outliers: a side's h more than outlier_factor above or below its local median (medians of 16 x 16 cell blocks
    // with at least 16 used values, bilinear between block centres) is not used.
    const double outlierFactor = cfg.value("outlier_factor", 3.);
    if (!(outlierFactor > 1)) throw std::runtime_error("outlier_factor must be above 1");
    std::array<std::vector<uint8_t>, 2> outlier{std::vector<uint8_t>(nv, 0), std::vector<uint8_t>(nv, 0)}, bend{std::vector<uint8_t>(nv, 0), std::vector<uint8_t>(nv, 0)};
    {
        constexpr int64_t B = 16;
        const int64_t br = (rows + B - 1) / B, bc = (cols + B - 1) / B;
        for (std::size_t side = 0; side < 2; ++side) {
            std::vector<float> med(std::size_t(br * bc), NAN);
            vc::objects::parallelFor(std::size_t(br), workers, [&](std::size_t y) {
                std::vector<float> v;
                for (int64_t x = 0; x < bc; ++x) {
                    v.clear();
                    for (int64_t r = int64_t(y) * B; r < std::min(rows, int64_t(y + 1) * B); ++r)
                        for (int64_t c = x * B; c < std::min(cols, (x + 1) * B); ++c) {
                            const auto i = std::size_t(r * cols + c);
                            if (used[side][i]) v.push_back(measured.h[side][i]);
                        }
                    if (int64_t(v.size()) < B) continue;
                    std::nth_element(v.begin(), v.begin() + std::ptrdiff_t(v.size() / 2), v.end());
                    med[y * std::size_t(bc) + std::size_t(x)] = v[v.size() / 2];
                }
            });
            vc::objects::parallelFor(std::size_t(rows), workers, [&](std::size_t r) {
                const float fy = (float(r) + .5f) / float(B) - .5f;
                const int64_t y0 = std::clamp<int64_t>(int64_t(std::floor(fy)), 0, std::max<int64_t>(0, br - 2)), y1 = std::min(br - 1, y0 + 1);
                const float wy = std::clamp(fy - float(y0), 0.f, 1.f);
                for (int64_t c = 0; c < cols; ++c) {
                    const auto i = r * std::size_t(cols) + std::size_t(c);
                    if (!used[side][i]) continue;
                    const float fx = (float(c) + .5f) / float(B) - .5f;
                    const int64_t x0 = std::clamp<int64_t>(int64_t(std::floor(fx)), 0, std::max<int64_t>(0, bc - 2)), x1 = std::min(bc - 1, x0 + 1);
                    const float wx = std::clamp(fx - float(x0), 0.f, 1.f);
                    float sum = 0, weight = 0;
                    for (const auto& [yy, xx, ww] : {std::tuple{y0, x0, (1 - wy) * (1 - wx)}, std::tuple{y0, x1, (1 - wy) * wx}, std::tuple{y1, x0, wy * (1 - wx)}, std::tuple{y1, x1, wy * wx}}) {
                        const float m = med[std::size_t(yy * bc + xx)];
                        if (std::isfinite(m) && ww > 0) { sum += ww * m; weight += ww; }
                    }
                    if (!(weight > 0)) continue;
                    const double ref = sum / weight, h = measured.h[side][i];
                    if (h > outlierFactor * ref || h * outlierFactor < ref) { outlier[side][i] = 1; used[side][i] = 0; }
                }
            });
        }
    }
    vc::geometry::HalfThicknessBlurOptions ho;
    ho.device = po.device; ho.inSide = int(inSide);
    ho.sigma = cfg.value("smooth_cells", ho.sigma);
    const double decay = cfg.value("ratio_decay", 64.);
    if (!(decay > 0)) throw std::runtime_error("ratio_decay must be positive");
    std::vector<float> T, rho;
    // T and rho from the used half thicknesses.
    const auto thicknessFields = [&]() {
        auto mark = std::chrono::steady_clock::now();
        std::string parts;
        const auto lap = [&](const char* what) {
            const auto now = std::chrono::steady_clock::now();
            parts += std::string(parts.empty() ? "" : ", ") + what + " " + std::to_string(std::chrono::duration<double>(now - mark).count()).substr(0, 5) + " s";
            mark = now;
        };
        std::vector<float> Tfilled, rhoFilled;
        T.clear(); rho.clear();
        vc::objects::parallelFor(std::size_t(rows), workers, [&](std::size_t r) {
            for (std::size_t i = r * std::size_t(cols); i < (r + 1) * std::size_t(cols); ++i) noRatio[i] = used[0][i] && used[1][i] ? 0 : 1;
        });
        const auto blurTiles = tilesFor(int64_t(std::ceil(3 * ho.sigma)));
        // One tile: blur and push-pull fill on the device; tiles: blurred per tile, filled on the host.
        ho.fill = blurTiles.size() == 1;
        for (const auto& t : blurTiles) {
            const int64_t w = t.b - t.a;
            TileArrays at{rows, cols, t.a, t.b, workers, {}, {}};
            if (at.whole()) { vc::geometry::blurHalfThickness(rows, cols, measured.h, used, ho, T, Tfilled, rho, rhoFilled); break; }
            if (T.empty()) { T.resize(nv); Tfilled.resize(nv); rho.resize(nv); rhoFilled.resize(nv); }
            std::vector<float> pT, pTf, pR, pRf;
            vc::geometry::blurHalfThickness(rows, w, {at.of(measured.h[0], 1), at.of(measured.h[1], 1)}, {at.of(used[0], 1), at.of(used[1], 1)}, ho, pT, pTf, pR, pRf);
            putColumns(T, pT, rows, cols, 1, t.a, w, t.c0, t.c1, workers); putColumns(Tfilled, pTf, rows, cols, 1, t.a, w, t.c0, t.c1, workers);
            putColumns(rho, pR, rows, cols, 1, t.a, w, t.c0, t.c1, workers); putColumns(rhoFilled, pRf, rows, cols, 1, t.a, w, t.c0, t.c1, workers);
        }
        lap(ho.fill ? "blur and fill" : "blur");
        if (!ho.fill) {
            pushPull(T, std::move(Tfilled), rows, cols, 1, workers);
            pushPull(rho, std::move(rhoFilled), rows, cols, 1, workers);
            lap("push-pull");
        }
        // Manhattan distance (cells, vc_reader; saturates at 255) to the nearest rho datum.
        std::vector<uint8_t> ratioDistance(nv);
        vcr::distance::manhattan(noRatio.data(), ratioDistance.data(), {std::size_t(rows), std::size_t(cols)});
        lap("distance");
        vc::objects::parallelFor(std::size_t(rows), workers, [&](std::size_t r) {
            for (std::size_t i = r * std::size_t(cols); i < (r + 1) * std::size_t(cols); ++i)
                rho[i] = 0.5f + (rho[i] - 0.5f) * float(std::exp(-double(ratioDistance[i]) / decay));
        });
        lap("decay");
        tell("T and rho parts: " + parts);
    };
    tell("outliers checked");
    thicknessFields();
    tell("T and rho");
    // Bends: where a mid-surface M = P + h n_side (h = rho T or (1 - rho) T) folds, its cell area against the sheet's
    // below fold_floor (forward differences), the side's pairs within unreliable_dilate cells are not used; T and rho
    // once more without them.
    {
        // The vertex normals of rows r and r + 1, computed once per row pair.
        const auto mid = [&](std::size_t k, int64_t r, int64_t c, const V3& n) {
            const auto i = std::size_t(r * cols + c);
            const float h = k == inSide ? rho[i] * T[i] : -(1 - rho[i]) * T[i];
            return add(P(r, c), mul(plusIsIn ? n : mul(n, -1), h));
        };
        std::array<std::vector<uint8_t>, 2> folded{std::vector<uint8_t>(nv, 0), std::vector<uint8_t>(nv, 0)};
        vc::objects::parallelFor(std::size_t(std::max<int64_t>(0, rows - 1)), workers, [&](std::size_t rr) {
            const auto r = int64_t(rr);
            std::vector<V3> here(static_cast<std::size_t>(cols)), below(static_cast<std::size_t>(cols));
            for (int64_t c = 0; c < cols; ++c) { here[std::size_t(c)] = N(r, c); below[std::size_t(c)] = N(r + 1, c); }
            for (int64_t c = 0; c + 1 < cols; ++c) {
                const auto i = std::size_t(r * cols + c);
                if (!solvable[i] || !solvable[i + 1] || !solvable[i + std::size_t(cols)]) continue;
                const V3 n = here[std::size_t(c)];
                if (!finite(n)) continue;
                const float area = dot(cross(sub(P(r, c + 1), P(r, c)), sub(P(r + 1, c), P(r, c))), n);
                if (!(std::abs(area) > 0)) continue;
                for (std::size_t k = 0; k < 2; ++k) {
                    const V3 m = mid(k, r, c, n);
                    const float ratio = dot(cross(sub(mid(k, r, c + 1, here[std::size_t(c + 1)]), m), sub(mid(k, r + 1, c, below[std::size_t(c)]), m)), n) / area;
                    if (ratio < float(po.foldFloor)) folded[k][i] = 1;
                }
            }
        });
        // Square dilation by unreliable_dilate cells (rows, then columns).
        const int64_t rad = mo.dilate;
        bool any = false;
        for (std::size_t k = 0; k < 2; ++k) {
            std::vector<uint8_t> tmp(nv, 0);
            vc::objects::parallelFor(std::size_t(rows), workers, [&](std::size_t r) {
                for (int64_t c = 0; c < cols; ++c)
                    for (int64_t q = std::max<int64_t>(0, c - rad); q <= std::min(cols - 1, c + rad); ++q)
                        if (folded[k][r * std::size_t(cols) + std::size_t(q)]) { tmp[r * std::size_t(cols) + std::size_t(c)] = 1; break; }
            });
            vc::objects::parallelFor(std::size_t(rows), workers, [&](std::size_t r) {
                for (int64_t c = 0; c < cols; ++c) {
                    const auto i = r * std::size_t(cols) + std::size_t(c);
                    for (int64_t q = std::max<int64_t>(0, int64_t(r) - rad); q <= std::min(rows - 1, int64_t(r) + rad); ++q)
                        if (tmp[std::size_t(q) * std::size_t(cols) + std::size_t(c)]) { bend[k][i] = folded[k][i] ? 1 : 2; break; }
                }
            });
            // The mid-surface on side k: in side (k == inSide) is the pairs of side inSide.
            std::atomic<bool> dropped{false};
            vc::objects::parallelFor(std::size_t(rows), workers, [&](std::size_t r) {
                bool here = false;
                for (std::size_t i = r * std::size_t(cols); i < (r + 1) * std::size_t(cols); ++i) if (bend[k][i] && used[k][i]) { used[k][i] = 0; here = true; }
                if (here) dropped = true;
            });
            any = any || dropped;
        }
        tell("mid-surface folds checked");
        if (any) { thicknessFields(); tell("T and rho without the folds"); }
    }
    std::vector<float> halfIn(nv), halfOut(nv);
    std::vector<uint8_t> mask(nv, 0);
    std::vector<std::array<double, 2>> usedRows(static_cast<std::size_t>(rows));
    vc::objects::parallelFor(std::size_t(rows), workers, [&](std::size_t r) {
        std::array<double, 2> u{0, 0};
        for (std::size_t i = r * std::size_t(cols); i < (r + 1) * std::size_t(cols); ++i) {
            if (!solvable[i]) { halfIn[i] = halfOut[i] = -1; continue; }
            halfIn[i] = rho[i] * T[i]; halfOut[i] = (1 - rho[i]) * T[i];
            const auto whyIn = measured.why[inSide][i], whyOut = measured.why[outSide][i];
            mask[i] = uint8_t(((whyIn & ~NoPartner) ? 1 : 0) | ((whyOut & ~NoPartner) ? 2 : 0) | ((whyIn & NoPartner) ? 4 : 0) | ((whyOut & NoPartner) ? 8 : 0) |
                             (((whyIn | whyOut) & vc::geometry::Crossing) ? 16 : 0) |
                             (((whyIn | whyOut) & vc::geometry::Sideways) ? 32 : 0) | ((outlier[0][i] | outlier[1][i]) ? 64 : 0) |
                             ((bend[0][i] == 1 || bend[1][i] == 1) ? 128 : 0));
            const bool a = used[inSide][i], b = used[outSide][i];
            u[0] += a && b; u[1] += a != b;
        }
        usedRows[r] = u;
    });
    {
        tell("half thicknesses and mask");
        // p1, median, p99 over the solvable vertices.
        const std::array<const std::vector<float>*, 4> fields{&T, &rho, &halfIn, &halfOut};
        std::array<Json, 4> q3;
        for (std::size_t f = 0; f < 4; ++f) {
            const auto& field = *fields[f];
            const auto q = vc::objects::parallelQuantiles(nv, [&](std::size_t i) { return field[i]; }, [&](std::size_t i) { return solvable[i] != 0; }, {.01, .5, .99}, workers);
            q3[f] = std::isnan(q[0]) ? Json{nullptr, nullptr, nullptr} : Json{q[0], q[1], q[2]};
        }
        double both = 0, one = 0;
        for (const auto& u : usedRows) { both += u[0]; one += u[1]; }
        double outliers[2] = {0, 0}, bends[2] = {0, 0};
        {
            std::vector<std::array<double, 4>> perRow(static_cast<std::size_t>(rows));
            vc::objects::parallelFor(std::size_t(rows), workers, [&](std::size_t r) {
                std::array<double, 4> t{0, 0, 0, 0};
                for (std::size_t i = r * std::size_t(cols); i < (r + 1) * std::size_t(cols); ++i)
                    for (std::size_t k = 0; k < 2; ++k) { t[k] += outlier[k][i]; t[2 + k] += bend[k][i] == 1; }
                perRow[r] = t;
            });
            for (const auto& t : perRow) { outliers[0] += t[0]; outliers[1] += t[1]; bends[0] += t[2]; bends[1] += t[3]; }
        }
        report["half_thickness"] = {{"inward_normal_side", plusIsIn ? "+n" : "-n"}, {"outlier_percent_plus_minus", {pctOf(outliers[0]), pctOf(outliers[1])}},
                                    {"mid_surface_fold_percent_plus_minus", {pctOf(bends[0]), pctOf(bends[1])}}, {"both_sides_used_percent", pctOf(both)}, {"one_side_used_percent", pctOf(one)},
                                    {"total_gap_voxels_p1_median_p99", q3[0]}, {"split_in_share_p1_median_p99", q3[1]},
                                    {"half_in_voxels_p1_median_p99", q3[2]}, {"half_out_voxels_p1_median_p99", q3[3]}};
        tell("half thicknesses: " + report["half_thickness"].dump());
    }

    if (cfg.value("write_offsets", false)) {
        std::vector<float> raw(std::size_t(4 * rows * cols));
        vc::objects::parallelFor(std::size_t(rows), workers, [&](std::size_t r) {
            for (std::size_t i = r * std::size_t(cols); i < (r + 1) * std::size_t(cols); ++i)
                for (int s2 = 0; s2 < 2; ++s2) for (int q = 0; q < 2; ++q) raw[4 * i + std::size_t(2 * s2 + q)] = solvable[i] ? offsets[std::size_t(s2)][2 * i + std::size_t(q)] : NAN;
        });
        std::ofstream(out / (prefix + "offsets_" + std::to_string(rows) + "x" + std::to_string(cols) + ".f32"), std::ios::binary).write(reinterpret_cast<const char*>(raw.data()), std::streamsize(raw.size() * sizeof(float)));
    }
    // unreliable.tif: bit 1 in side unreliable (touching / crossing / off turn / fold, before dilation), bit 2 out side
    // unreliable, bit 4 in side without partner, bit 8 out side without partner, bit 16 sheets crossing (either side),
    // bit 32 partner off the normal (either side), bit 64 h outlier against its local median (either side), bit 128 a
    // mid-surface folds there (either side, before dilation).
    BandColumns columns{at0, core1 - core0, core0, cols, std::move(owned), std::move(halfIn), std::move(halfOut), std::move(mask)};
    report["core_columns"] = {core0, core1};
    return {report, report["inward"]["inward_side"].get<std::string>(), std::move(columns)};
}

int run(const Json& cfg)
{
    const auto started = std::chrono::steady_clock::now();
    const std::function<void(const std::string&)> tell = [&](const std::string& what) {
        std::cerr << "[" << int64_t(std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()) << " s] " << what << std::endl;
    };
    const std::filesystem::path out = cfg.at("out").get<std::string>();
    std::filesystem::create_directories(out);

    // Bands hold at most band_vertices: no cap on the decode scratch beyond them (stitched grids may be single-strip TIFFs).
    vcr::sources::SourceReader::Settings readSettings;
    readSettings.maxDecodeBytes = std::numeric_limits<std::size_t>::max();
    vcr::tifxyz::Reader reader(cfg.at("input").get<std::string>(), true, readSettings);
    const auto metadata = reader.metadata();
    if (std::abs(metadata.scale[0] - metadata.scale[1]) > 1e-9 * metadata.scale[0]) throw std::runtime_error("the grid's row and column scales differ");
    const double spacing = 1 / metadata.scale[0];  // voxels between neighbouring vertices
    const auto shape = reader.shape();
    std::array<int64_t, 4> region{0, 0, shape[0], shape[1]};
    if (cfg.contains("window")) region = cfg.at("window").get<std::array<int64_t, 4>>();
    const int64_t rows = region[2], cols = region[3];

    // unreliable.tif: bit 1 in side unreliable (touching / crossing / off turn / fold, before dilation), bit 2 out side
    // unreliable, bit 4 in side without partner, bit 8 out side without partner, bit 16 sheets crossing (either side),
    // bit 32 partner off the normal (either side), bit 64 h outlier against its local median (either side), bit 128 a
    // mid-surface folds there (either side, before dilation).
    vcr::tifxyz::WriteOptions wo;
    wo.overwrite = true;
    wo.compression = "none";  // as the spiral fit writes its channels; faster to write and read
    vcr::tifxyz::BandWriter writer(out / "surface", rows, cols, metadata,
                                   {{"half_in", nullptr, "<f4", rows, cols, 1}, {"half_out", nullptr, "<f4", rows, cols, 1}, {"unreliable", nullptr, "|u1", rows, cols, 1}}, wo);

    // Column bands: cores of whole output tiles, each read with band_halo columns either side; a region within
    // band_vertices is one band.
    const int64_t bandVertices = cfg.value("band_vertices", int64_t{500000000}), bandHalo = cfg.value("band_halo", int64_t{6144});
    const int64_t margin = cfg.value("tile_margin", int64_t{512});
    std::vector<std::pair<int64_t, int64_t>> cores;
    if (rows * cols <= bandVertices) {
        cores = {{0, cols}};
    } else {
        const int64_t T = writer.tile(), core = (bandVertices / rows - 2 * bandHalo) / T * T;
        if (core < T) throw std::runtime_error("band_vertices " + std::to_string(bandVertices) + " too small for " + std::to_string(rows) + " rows and band_halo " + std::to_string(bandHalo));
        for (int64_t c0 = 0; c0 < cols; c0 += core) cores.push_back({c0, std::min(cols, c0 + core)});
    }
    const bool one = cores.size() == 1;
    // Band k reads columns [a, b): its core and the halo.
    const auto readRange = [&](std::size_t k) {
        const auto [c0, c1] = cores[k];
        return std::pair<int64_t, int64_t>{one ? 0 : std::max<int64_t>(0, c0 - bandHalo), one ? cols : std::min(cols, c1 + bandHalo)};
    };
    const auto read = [&](std::size_t k) {
        const auto [a, b] = readRange(k);
        auto coords = reader.window({region[0], region[1] + a, rows, b - a});
        tell("read band " + std::to_string(k + 1) + ": " + std::to_string(coords.rows) + " x " + std::to_string(coords.cols) + " vertices");
        return coords;
    };
    const auto write = [&](const BandColumns& c) {
        const auto o = std::size_t(c.core);
        writer.writeColumns(c.at, c.width, c.surface->xyz().data() + 3 * o, c.surface->valid().data() + o,
                            {c.halfIn.data() + o, c.halfOut.data() + o, c.mask.data() + o}, c.pitch);
        tell("written columns " + std::to_string(c.at) + " to " + std::to_string(c.at + c.width));
    };
    // While a band's GPU work runs, one background task writes the band before and reads the band after it.
    Json bands = Json::array();
    std::string inward;
    std::optional<BandColumns> pending;
    std::future<vcr::tifxyz::Coordinates> io;
    vcr::tifxyz::Coordinates coords = read(0);
    for (std::size_t k = 0; k < cores.size(); ++k) {
        const auto [c0, c1] = cores[k];
        const auto [a, b] = readRange(k);
        tell("band " + std::to_string(k + 1) + "/" + std::to_string(cores.size()) + ": columns " + std::to_string(c0) + " to " + std::to_string(c1) + " (read " + std::to_string(a) + " to " + std::to_string(b) + ")");
        bool started = false;
        const std::function<void()> gpuStarts = [&] {
            if (started) return;
            started = true;
            io = std::async(std::launch::async, [&, k, before = std::move(pending)]() {
                if (before) write(*before);
                return k + 1 < cores.size() ? read(k + 1) : vcr::tifxyz::Coordinates{};
            });
            pending.reset();
        };
        auto result = processBand(cfg, std::move(coords), metadata, spacing, {region[0], region[1] + a, rows, b - a}, c0 - a, c1 - a,
                                  one ? std::numeric_limits<double>::infinity() : double(bandHalo - margin), c0, gpuStarts,
                                  one ? std::string() : "band" + std::to_string(k) + "_", tell);
        if (k && result.inward != inward) throw std::runtime_error("band " + std::to_string(k) + " finds the inward side " + result.inward + ", the bands before " + inward);
        inward = result.inward;
        bands.push_back(result.report);
        if (!started) throw std::logic_error("band without GPU work");
        tell("band " + std::to_string(k + 1) + " done");
        coords = io.get();
        tell("background write and read done");
        pending = std::move(result.columns);
    }
    write(*pending);
    writer.finish();
    tell("written " + (out / "surface").string());
    std::ofstream(out / "report.json") << Json{{"window", region}, {"inward_side", inward}, {"bands", bands}}.dump(1) << "\n";
    // Everything is written: leave without freeing.
    std::cout.flush();
    std::cerr.flush();
    std::_Exit(0);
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
