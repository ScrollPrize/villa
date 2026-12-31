#pragma once
#include "../ops/labels.hpp"
#include <vc_reader/thinning.hpp>
#include <vc_reader/components.hpp>
#include "spatial.hpp"
#include "../shared/component_traversal.hpp"

namespace vcr::transforms {
using Footprint = std::vector<std::array<int, 3>>;
// Offsets within radius of the centre: Euclidean (ball), L1 (cross) or Chebyshev (cube).
inline Footprint norm_footprint(std::size_t dim, double radius, MorphFootprint shape) {
    require(std::isfinite(radius) && radius >= 0 && radius <= 63, "morphology radius must be in [0, 63]");
    int r = int(std::ceil(radius)); Grid g(Shape(dim, 2 * r + 1)); Footprint result;
    for (std::size_t i = 0; i < g.size; ++i) {
        std::array<int, 3> q{}; double dist = 0;
        for (std::size_t a = 0; a < dim; ++a) {
            q[a] = int(g.coord(i, a)) - r; const double m = std::abs(q[a]);
            dist = shape == MorphFootprint::Ball ? dist + m * m : shape == MorphFootprint::Cross ? dist + m : std::max(dist, m);
        }
        if (dist <= (shape == MorphFootprint::Ball ? radius * radius : radius)) result.push_back(q);
    }
    return result;
}
inline Footprint ball(std::size_t dim, double radius) { return norm_footprint(dim, radius, MorphFootprint::Ball); }
// The unit cross (the centre and its 2*dim face neighbours), one pass: each output is the OR
// (dilation) or AND (erosion) of the same neighbours morphology_mask's offsets read, with
// `outside` beyond the grid, written once instead of through a padded copy.
inline bool unit_cross(const Footprint& footprint, std::size_t dim) {
    if (footprint.size() != 2 * dim + 1) return false;
    for (const auto& q : footprint) {
        int norm = 0; for (std::size_t a = 0; a < dim; ++a) norm += std::abs(q[a]);
        for (std::size_t a = dim; a < 3; ++a) if (q[a]) return false;
        if (norm > 1) return false;
    }
    return true;
}
VCR_TARGET_CLONES inline void cross_mask(std::vector<std::uint8_t>& values, const Grid& g, bool dilate, bool outside) {
    const auto d = g.shape.size(), nz = d == 3 ? g.shape[0] : 1, ny = g.shape[d - 2], nx = g.shape.back();
    std::vector<std::uint8_t> result(values.size());
    const std::vector<std::uint8_t> border(nx, std::uint8_t(outside));
    const std::uint8_t edge = std::uint8_t(outside);
    for (std::size_t z = 0; z < nz; ++z) for (std::size_t y = 0; y < ny; ++y) {
        const std::size_t row = (z * ny + y) * nx;
        const std::uint8_t* __restrict c = values.data() + row;
        const std::uint8_t* __restrict n = y ? c - nx : border.data();
        const std::uint8_t* __restrict s = y + 1 < ny ? c + nx : border.data();
        const std::uint8_t* __restrict f = d == 3 && z ? c - ny * nx : border.data();
        const std::uint8_t* __restrict k = d == 3 && z + 1 < nz ? c + ny * nx : border.data();
        std::uint8_t* __restrict out = result.data() + row;
        const auto at = [&](std::size_t x, std::uint8_t left, std::uint8_t right) {
            // morphology_mask starts from 0 (dilation) or 1 (erosion) and combines the neighbours.
            std::uint8_t r = dilate ? std::uint8_t(c[x] | left | right | n[x] | s[x]) : std::uint8_t(1 & c[x] & left & right & n[x] & s[x]);
            if (d == 3) r = dilate ? std::uint8_t(r | f[x] | k[x]) : std::uint8_t(r & f[x] & k[x]);
            return r;
        };
        if (nx == 1) { out[0] = at(0, edge, edge); continue; }
        out[0] = at(0, edge, c[1]);
        if (dilate) {
            if (d == 3) for (std::size_t x = 1; x + 1 < nx; ++x) out[x] = std::uint8_t(c[x] | c[x - 1] | c[x + 1] | n[x] | s[x] | f[x] | k[x]);
            else for (std::size_t x = 1; x + 1 < nx; ++x) out[x] = std::uint8_t(c[x] | c[x - 1] | c[x + 1] | n[x] | s[x]);
        } else {
            if (d == 3) for (std::size_t x = 1; x + 1 < nx; ++x) out[x] = std::uint8_t(1 & c[x] & c[x - 1] & c[x + 1] & n[x] & s[x] & f[x] & k[x]);
            else for (std::size_t x = 1; x + 1 < nx; ++x) out[x] = std::uint8_t(1 & c[x] & c[x - 1] & c[x + 1] & n[x] & s[x]);
        }
        out[nx - 1] = at(nx - 1, c[nx - 2], edge);
    }
    values.swap(result);
}
// Dilates (or erodes) a 0/1 mask by each footprint of `passes` in turn, in place.
// One padded copy is reused; its border keeps `outside` throughout.
inline void morphology_mask(std::vector<std::uint8_t>& values, const Grid& g, const std::vector<Footprint>& passes, bool dilate, bool outside = false) {
    const auto d = g.shape.size();
    if (std::all_of(passes.begin(), passes.end(), [&](const Footprint& f) { return unit_cross(f, d); })) {
        for (std::size_t i = 0; i < passes.size(); ++i) cross_mask(values, g, dilate, outside);
        return;
    }
    Shape padding(d, 0), padded_shape = g.shape;
    for (const auto& footprint : passes) for (const auto& offset : footprint) for (std::size_t a = 0; a < d; ++a)
        padding[a] = std::max(padding[a], std::size_t(std::abs(offset[a])));
    for (std::size_t a = 0; a < d; ++a) padded_shape[a] += 2 * padding[a];
    Grid padded(padded_shape);
    // Reused across calls (batches of small masks): only the padding must hold `outside`,
    // and every interior row is overwritten before each pass reads it.
    thread_local std::vector<std::uint8_t> mask;
    mask.assign(padded.size, outside);
    const auto nz = d == 3 ? g.shape[0] : 1, ny = g.shape[d - 2], nx = g.shape.back();
    std::size_t origin = 0;
    for (std::size_t a = 0; a < d; ++a) origin += padding[a] * padded.stride[a];
    auto row_start = [&](std::size_t z, std::size_t y) { return origin + (d == 3 ? z * padded.stride[0] : 0) + y * padded.stride[d - 2]; };
    std::vector<std::ptrdiff_t> offsets;
    for (const auto& footprint : passes) {
        offsets.clear();
        for (const auto& offset : footprint) {
            std::ptrdiff_t step = 0;
            for (std::size_t a = 0; a < d; ++a) step += (dilate ? -offset[a] : offset[a]) * std::ptrdiff_t(padded.stride[a]);
            offsets.push_back(step);
        }
        for (std::size_t z = 0; z < nz; ++z) for (std::size_t y = 0; y < ny; ++y)
            std::copy_n(values.data() + (z * ny + y) * nx, nx, mask.data() + row_start(z, y));
        for (std::size_t z = 0; z < nz; ++z) for (std::size_t y = 0; y < ny; ++y) {
            const std::uint8_t* __restrict row = mask.data() + row_start(z, y);
            std::uint8_t* __restrict result_row = values.data() + (z * ny + y) * nx;
            // Small footprints benefit from contiguous, vectorizable boolean
            // operations. Large footprints retain early termination per voxel.
            if (offsets.size() <= 32) {
                std::fill_n(result_row, nx, std::uint8_t(!dilate));
                for (auto offset : offsets) {
                    const std::uint8_t* __restrict neighbor = row + offset;
                    if (dilate) for (std::size_t x = 0; x < nx; ++x) result_row[x] |= neighbor[x];
                    else for (std::size_t x = 0; x < nx; ++x) result_row[x] &= neighbor[x];
                }
                continue;
            }
            for (std::size_t x = 0; x < nx; ++x) {
                bool result = !dilate;
                for (auto offset : offsets) {
                    bool value = row[std::ptrdiff_t(x) + offset];
                    if (dilate ? value : !value) { result = dilate; break; }
                }
                result_row[x] = result;
            }
        }
    }
}
inline std::vector<double> morphology(const std::vector<double>& input, const Grid& g, const Footprint& footprint, bool dilate, bool outside = false) {
    std::vector<std::uint8_t> mask(input.size());
    for (std::size_t i = 0; i < mask.size(); ++i) mask[i] = input[i] != 0;
    morphology_mask(mask, g, {footprint}, dilate, outside);
    return std::vector<double>(mask.begin(), mask.end());
}
// Each stage applies `passes` in sequence: dilation (or erosion) by their Minkowski sum.
inline std::vector<double> morphology(const std::vector<double>& v, const Grid& g, const std::vector<Footprint>& passes, Morph op, bool neutral_border = false) {
    std::vector<std::uint8_t> mask(v.size());
    for (std::size_t i = 0; i < mask.size(); ++i) mask[i] = v[i] != 0;
    if (op == Morph::Dilate || op == Morph::Close) morphology_mask(mask, g, passes, true);
    if (op != Morph::Dilate) morphology_mask(mask, g, passes, false, neutral_border);
    if (op == Morph::Open) morphology_mask(mask, g, passes, true);
    return std::vector<double>(mask.begin(), mask.end());
}
inline std::vector<double> morphology(std::vector<double> v, const Grid& g, const Footprint& footprint, Morph op, bool neutral_border = false) {
    return morphology(std::move(v), g, std::vector<Footprint>{footprint}, op, neutral_border);
}
// Repeated 3D cross used by the existing closing transform. Each cell of the
// 3x3x3 six-connected footprint expands to a size^3 block.
inline Footprint repeated_cross(std::size_t dim, double size) {
    require(dim == 3 && size >= 1 && size <= 21 && std::floor(size) == size,
            "repeated_cross requires 3D and an integer radius in [1, 21]");
    int n = int(size), width = 3 * n; Footprint result;
    for (int z = 0; z < width; ++z) for (int y = 0; y < width; ++y) for (int x = 0; x < width; ++x)
        if (std::abs(z / n - 1) + std::abs(y / n - 1) + std::abs(x / n - 1) <= 1)
            result.push_back({z - width / 2, y - width / 2, x - width / 2});
    return result;
}

inline Footprint morphology_footprint(std::size_t dim, double radius, MorphFootprint shape) {
    return shape == MorphFootprint::RepeatedCross ? repeated_cross(dim, radius) : norm_footprint(dim, radius, shape);
}
// Footprints whose sequential application equals morphology_footprint: the unit
// cross floor(radius) times, or a cube as one segment per axis. Between two
// voxels of the array there is a chain of unit steps inside its box, so
// clipping to the array between passes is exact for either border.
inline std::vector<Footprint> morphology_passes(std::size_t dim, double radius, MorphFootprint shape) {
    if (shape == MorphFootprint::Ball || shape == MorphFootprint::RepeatedCross) return {morphology_footprint(dim, radius, shape)};
    require(std::isfinite(radius) && radius >= 0 && radius <= 63, "morphology radius must be in [0, 63]");
    const int r = int(std::floor(radius));
    if (r == 0) return {Footprint{{0, 0, 0}}};
    if (shape == MorphFootprint::Cross) return std::vector<Footprint>(std::size_t(r), norm_footprint(dim, 1, shape));
    std::vector<Footprint> passes(dim);
    for (std::size_t a = 0; a < dim; ++a) for (int k = -r; k <= r; ++k) { std::array<int, 3> q{}; q[a] = k; passes[a].push_back(q); }
    return passes;
}

// Morphology on bit-packed rows, for footprints larger than the unit cross. Each
// x row is stored as 64-voxel words, and a footprint is split into chords: runs of
// consecutive x offsets that share one (z, y) offset. Every run is reduced along x
// once per input slice with word shifts; an output row is then the OR (dilation)
// or AND (erosion) of one reduced row per chord: 81 row reads for a radius-5 ball,
// where the byte loop reads 515 voxels per voxel. Results equal that byte loop.
namespace morphology_detail {
using Word = std::uint64_t;
constexpr Word ones = ~Word(0);

// Bit x % 64 of word x / 64 of each row holds voxel x. The bits past nx in a
// row's last word hold the border value, so word-wide reads past the end of the
// row see `outside`.
struct BitMask {
    std::size_t nz = 0, ny = 0, nx = 0, words = 0;
    std::vector<Word> bits;
    BitMask(std::size_t z, std::size_t y, std::size_t x) : nz(z), ny(y), nx(x), words((x + 63) / 64), bits(z * y * words) {}
    Word tail() const { return nx % 64 ? ones << nx % 64 : 0; }
    Word* row(std::size_t z, std::size_t y) { return bits.data() + (z * ny + y) * words; }
    const Word* row(std::size_t z, std::size_t y) const { return bits.data() + (z * ny + y) * words; }
};
// Eight mask bytes to eight bits (byte i to bit i, any nonzero byte set).
inline Word pack8(const std::uint8_t* p) {
    if constexpr (std::endian::native == std::endian::little) {
        Word v; std::memcpy(&v, p, 8);
        v |= v >> 4; v |= v >> 2; v |= v >> 1;
        return ((v & 0x0101010101010101ull) * 0x0102040810204080ull) >> 56;
    } else {
        Word v = 0;
        for (int i = 0; i < 8; ++i) v |= Word(p[i] != 0) << i;
        return v;
    }
}
inline void pack_rows(const std::uint8_t* mask, BitMask& m, bool outside) {
    const std::size_t full = m.nx / 64;
    for (std::size_t r = 0; r < m.nz * m.ny; ++r) {
        const std::uint8_t* src = mask + r * m.nx;
        Word* dst = m.bits.data() + r * m.words;
        for (std::size_t w = 0; w < full; ++w) {
            Word v = 0;
            for (int b = 0; b < 8; ++b) v |= pack8(src + 64 * w + 8 * b) << (8 * b);
            dst[w] = v;
        }
        if (m.nx % 64) {
            Word v = outside ? m.tail() : 0;
            for (std::size_t x = 64 * full; x < m.nx; ++x) v |= Word(src[x] != 0) << (x % 64);
            dst[full] = v;
        }
    }
}
inline void set_tail_outside(BitMask& m, bool outside) {
    const Word tail = m.tail();
    if (!tail) return;
    for (std::size_t r = 0; r < m.nz * m.ny; ++r) {
        Word& w = m.bits[r * m.words + m.words - 1];
        w = outside ? w | tail : w & ~tail;
    }
}
inline void unpack_rows(const BitMask& m, std::uint8_t* mask) {
    // Byte i of spread[b] is bit i of b.
    static constexpr auto spread = [] {
        std::array<Word, 256> t{};
        for (unsigned b = 0; b < 256; ++b) for (int i = 0; i < 8; ++i) t[b] |= Word((b >> i) & 1) << (8 * i);
        return t;
    }();
    for (std::size_t r = 0; r < m.nz * m.ny; ++r) {
        const Word* src = m.bits.data() + r * m.words;
        std::uint8_t* dst = mask + r * m.nx;
        std::size_t x = 0;
        if constexpr (std::endian::native == std::endian::little)
            for (; x + 8 <= m.nx; x += 8) std::memcpy(dst + x, &spread[(src[x / 64] >> (x % 64)) & 0xff], 8);
        for (; x < m.nx; ++x) dst[x] = std::uint8_t((src[x / 64] >> (x % 64)) & 1);
    }
}

struct Run { int lo, hi; };  // x offsets lo..hi
struct Chord { int dz, dy; std::size_t run; };
// A footprint as chords reading input (z + dz, y + dy, x + lo..x + hi). Dilation
// reads the reflected footprint, as morphology_mask does.
struct Chords {
    std::vector<Chord> chords;
    std::vector<Run> runs;
    int reach_z = 0;
    Chords(const Footprint& footprint, std::size_t dim, bool dilate) {
        const int sign = dilate ? -1 : 1;
        std::vector<std::array<int, 3>> q;
        for (const auto& o : footprint)
            q.push_back(dim == 3 ? std::array<int, 3>{sign * o[0], sign * o[1], sign * o[2]} : std::array<int, 3>{0, sign * o[0], sign * o[1]});
        std::sort(q.begin(), q.end());
        q.erase(std::unique(q.begin(), q.end()), q.end());
        for (std::size_t i = 0, j; i < q.size(); i = j + 1) {
            for (j = i; j + 1 < q.size() && q[j + 1][0] == q[i][0] && q[j + 1][1] == q[i][1] && q[j + 1][2] == q[j][2] + 1; ++j) {}
            std::size_t run = 0;
            while (run < runs.size() && (runs[run].lo != q[i][2] || runs[run].hi != q[j][2])) ++run;
            if (run == runs.size()) runs.push_back({q[i][2], q[j][2]});
            chords.push_back({q[i][0], q[i][1], run});
            reach_z = std::max(reach_z, std::abs(q[i][0]));
        }
        // Rows nearest the centre first: they settle most output rows, which then stop early.
        std::stable_sort(chords.begin(), chords.end(), [](const Chord& a, const Chord& b) {
            return a.dz * a.dz + a.dy * a.dy < b.dz * b.dz + b.dy * b.dy;
        });
    }
};
template<bool Dilate> inline Word join(Word a, Word b) { return Dilate ? a | b : a & b; }
// Bits [at, at + 64) of a row, for at >= 0 (reads the word after when unaligned).
inline Word bits_at(const Word* row, std::size_t at) {
    const std::size_t w = at / 64, s = at % 64;
    return s ? (row[w] >> s) | (row[w + 1] << (64 - s)) : row[w];
}

// Reduces input rows over each run: out[run][y] bit x = OP of in[y] bits x+lo..x+hi.
// A row is padded with `halo` words of `outside` on each side, and level k of the
// table holds OP over 2^k consecutive bits starting at each position; a run is the
// OP of two (possibly overlapping) level entries. The halo exceeds every offset and
// level step, so no read leaves the padded row and every entry read is exact.
template<bool Dilate> struct RunReducer {
    const std::vector<Run>& runs;
    std::size_t words, halo, padded;
    int levels = 0;
    Word pad;
    std::vector<Word> table;
    RunReducer(const std::vector<Run>& r, std::size_t w, bool outside) : runs(r), words(w), pad(outside ? ones : 0) {
        int reach = 0, longest = 1;
        for (const auto& run : runs) { reach = std::max({reach, std::abs(run.lo), std::abs(run.hi)}); longest = std::max(longest, run.hi - run.lo + 1); }
        levels = std::bit_width(unsigned(longest));
        halo = std::size_t(reach + longest) / 64 + 2;
        padded = words + 2 * halo;
        table.resize(std::size_t(levels) * padded);
    }
    void reduce(const Word* in, std::size_t ny, Word* out) {
        const std::size_t plane = ny * words;
        for (std::size_t y = 0; y < ny; ++y) {
            Word* level = table.data();
            std::fill_n(level, halo, pad);
            std::copy_n(in + y * words, words, level + halo);
            std::fill_n(level + halo + words, halo, pad);
            for (int k = 1; k < levels; ++k) {
                const Word* prev = level; level += padded;
                const std::size_t step = std::size_t(1) << (k - 1), end = padded - step / 64 - 1;
                for (std::size_t w = 0; w < end; ++w) level[w] = join<Dilate>(prev[w], bits_at(prev + w, step));
                std::fill(level + end, level + padded, pad);
            }
            for (std::size_t r = 0; r < runs.size(); ++r) {
                const int length = runs[r].hi - runs[r].lo + 1, k = std::bit_width(unsigned(length)) - 1;
                const Word* row = table.data() + std::size_t(k) * padded;
                const std::size_t first = 64 * halo + runs[r].lo, second = 64 * halo + runs[r].hi + 1 - (std::size_t(1) << k);
                Word* dst = out + r * plane + y * words;
                if (first == second) for (std::size_t w = 0; w < words; ++w) dst[w] = bits_at(row, first + 64 * w);
                else for (std::size_t w = 0; w < words; ++w) dst[w] = join<Dilate>(bits_at(row, first + 64 * w), bits_at(row, second + 64 * w));
            }
        }
    }
};

// One footprint pass, `outside` beyond the grid; the output's tail bits hold `outside`.
template<bool Dilate> inline void pass(const BitMask& in, BitMask& out, const Chords& f, bool outside) {
    const std::size_t nz = in.nz, ny = in.ny, words = in.words, plane = ny * words;
    const std::size_t slice = f.runs.size() * plane, ring = std::size_t(2 * f.reach_z + 1);
    const Word pad = outside ? ones : 0, tail = in.tail(), keep = ~tail;
    // A chord reading outside the grid makes the result `outside` when that value
    // decides the operation (dilating with outside = 1, eroding with outside = 0),
    // and otherwise leaves it unchanged.
    const bool border_decides = Dilate == outside;
    RunReducer<Dilate> reducer(f.runs, words, outside);
    std::vector<Word> reduced(ring * slice);
    std::vector<std::ptrdiff_t> reduced_z(ring, -1);
    std::vector<std::pair<const Word*, int>> rows;  // per chord in range: its reduced plane and dy
    for (std::size_t z = 0; z < nz; ++z) {
        const std::ptrdiff_t lo = std::max<std::ptrdiff_t>(0, std::ptrdiff_t(z) - f.reach_z);
        const std::ptrdiff_t hi = std::min<std::ptrdiff_t>(std::ptrdiff_t(nz) - 1, std::ptrdiff_t(z) + f.reach_z);
        for (std::ptrdiff_t zz = lo; zz <= hi; ++zz) if (reduced_z[std::size_t(zz) % ring] != zz) {
            reducer.reduce(in.row(std::size_t(zz), 0), ny, reduced.data() + std::size_t(zz) % ring * slice);
            reduced_z[std::size_t(zz) % ring] = zz;
        }
        rows.clear();
        bool decided = false;
        for (const auto& c : f.chords) {
            const std::ptrdiff_t zz = std::ptrdiff_t(z) + c.dz;
            if (zz < 0 || zz >= std::ptrdiff_t(nz)) { decided |= border_decides; continue; }
            rows.emplace_back(reduced.data() + std::size_t(zz) % ring * slice + c.run * plane, c.dy);
        }
        if (decided) { std::fill_n(out.row(z, 0), plane, pad); continue; }
        for (std::size_t y = 0; y < ny; ++y) {
            Word* dst = out.row(z, y);
            std::fill_n(dst, words, Dilate ? Word(0) : ones);
            for (const auto& [src, dy] : rows) {
                const std::ptrdiff_t yy = std::ptrdiff_t(y) + dy;
                if (yy < 0 || yy >= std::ptrdiff_t(ny)) {
                    if (border_decides) { std::fill_n(dst, words, pad); break; }
                    continue;
                }
                const Word* row = src + std::size_t(yy) * words;
                // Stop once every voxel of the row is set (dilation) or clear (erosion).
                Word settled = Dilate ? ones : 0;
                for (std::size_t w = 0; w + 1 < words; ++w) {
                    dst[w] = join<Dilate>(dst[w], row[w]);
                    settled = Dilate ? settled & dst[w] : settled | dst[w];
                }
                dst[words - 1] = join<Dilate>(dst[words - 1], row[words - 1]);
                settled = Dilate ? settled & (dst[words - 1] | tail) : settled | (dst[words - 1] & keep);
                if (settled == (Dilate ? ones : 0)) break;
            }
            dst[words - 1] = (dst[words - 1] & keep) | (pad & tail);
        }
    }
}

// Whether morphology_mask should use the packed passes: not for the unit cross
// (cross_mask), nor for small grids or short passes (such as radius 1-3 cube
// segments), where packing costs more than it saves.
inline bool packed(const Grid& g, const std::vector<Footprint>& passes) {
    const auto d = g.shape.size();
    if (d < 2 || d > 3 || std::all_of(passes.begin(), passes.end(), [&](const Footprint& f) { return unit_cross(f, d); })) return false;
    std::size_t largest = 0;
    for (const auto& f : passes) largest = std::max(largest, f.size());
    return (largest > 7 && g.size >= 262144) || (largest > 32 && g.size >= 4096);
}
// morphology_mask by footprint shape on packed rows, packed once for every stage.
inline void morphology(std::vector<std::uint8_t>& mask, const Grid& g, const std::vector<Footprint>& passes, Morph op, bool neutral_border) {
    const auto d = g.shape.size();
    BitMask a(d == 3 ? g.shape[0] : 1, g.shape[d - 2], g.shape.back()), b = a;
    const bool erode_first = op == Morph::Erode || op == Morph::Open;
    pack_rows(mask.data(), a, erode_first && neutral_border);
    auto stage = [&](bool dilate, bool outside) {
        set_tail_outside(a, outside);
        for (const auto& footprint : passes) {
            const Chords f(footprint, d, dilate);
            if (dilate) pass<true>(a, b, f, outside); else pass<false>(a, b, f, outside);
            std::swap(a, b);
        }
    };
    if (op == Morph::Dilate || op == Morph::Close) stage(true, false);
    if (op != Morph::Dilate) stage(false, neutral_border);
    if (op == Morph::Open) stage(true, false);
    unpack_rows(a, mask.data());
}
} // namespace morphology_detail

// Dilate, erode, open or close a 0/1 mask in place by a footprint shape.
inline void morphology_mask(std::vector<std::uint8_t>& mask, const Grid& g, MorphFootprint shape, double radius, Morph op, bool neutral_border) {
    const auto passes = morphology_passes(g.shape.size(), radius, shape);
    if (morphology_detail::packed(g, passes)) return morphology_detail::morphology(mask, g, passes, op, neutral_border);
    if (op == Morph::Dilate || op == Morph::Close) morphology_mask(mask, g, passes, true);
    if (op != Morph::Dilate) morphology_mask(mask, g, passes, false, neutral_border);
    if (op == Morph::Open) morphology_mask(mask, g, passes, true);
}

inline std::vector<std::size_t> selected_channels(std::vector<std::size_t> channels, std::size_t count, Random* r = nullptr) {
    if (channels.empty()) { channels.resize(count); std::iota(channels.begin(), channels.end(), 0); }
    for (auto c : channels) require(c < count, "channel out of bounds");
    if (r) for (std::size_t i = channels.size(); i > 1; --i) std::swap(channels[i - 1], channels[r->index(i)]);
    return channels;
}
inline bool selected_label(const std::string& key, const Field& f, const std::vector<std::string>& on) {
    return on.empty() ? f.target.role == Role::Label : std::find(on.begin(), on.end(), key) != on.end();
}
inline Parameters sample(const Morphology& t, const Sample& s, Random& r) {
    Parameters p;
    for (const auto& [key, f] : s) if (selected_label(key, f, t.on))
        for (std::size_t c = 0; c < f.array.shape[0]; ++c) p.channels.push_back({key, c, {draw(t.radius, r)}});
    return p;
}
// The channel maximum as std::max_element finds it on doubles, and the v > 0 mask.
// Separate restrict-qualified loops: the label and mask buffers never alias.
template<class T> VCR_TARGET_CLONES double binary_input(const T* __restrict values, std::uint8_t* __restrict mask, std::size_t n) {
    double maximum = double(values[0]);
    if constexpr (std::is_integral_v<T>) {
        // Integers have no NaN or signed zero, and conversion to double is
        // monotone: the native maximum gives the same double, vectorized.
        T high = values[0];
        for (std::size_t i = 0; i < n; ++i) { const T v = values[i]; high = high < v ? v : high; mask[i] = v > 0; }
        maximum = double(high);
    } else for (std::size_t i = 0; i < n; ++i) {
        const double v = double(values[i]);
        if (maximum < v) maximum = v;
        mask[i] = v > 0;
    }
    return maximum;
}
template<class T> VCR_TARGET_CLONES void binary_output(const std::uint8_t* __restrict mask, T* __restrict values, std::size_t n, T set, T unset) {
    for (std::size_t i = 0; i < n; ++i) values[i] = mask[i] ? set : unset;
}
inline void apply(const Morphology& t, Sample& s, const Parameters& p) {
    for (const auto& c : p.channels) {
        auto& a = s.at(c.key).array; const Grid g(a.spatial());
        a.data();
        a.typed([&](const auto* data) {
            using T = std::remove_cv_t<std::remove_pointer_t<decltype(data)>>;
            auto* values = const_cast<T*>(data) + c.channel * g.size;
            std::vector<std::uint8_t> mask(g.size);
            const double maximum = binary_input(values, mask.data(), g.size);
            morphology_mask(mask, g, t.footprint, c.values[0], t.operation, t.neutral_border);
            // Binary results can only restore zero or the original channel maximum,
            // both already representable in this dtype; keep the double product
            // (including -0).
            binary_output(mask.data(), values, g.size, static_cast<T>(1. * maximum), static_cast<T>(0. * maximum));
        });
    }
}
inline Parameters sample(const RandomBinaryOperator& t, const Sample& s, Random& r) {
    const auto& a = s.at(t.on).array; Parameters p;
    for (auto c : selected_channels(t.channels, a.shape[0], &r)) if (r.chance(t.p_channel))
        p.channels.push_back({t.on, c, {draw(t.radius, r), double(static_cast<int>(t.operations[r.index(t.operations.size())]))}});
    return p;
}
// Each planned channel becomes its 0/1 morphology result; voxels it gains are
// cleared in the other selected channels.
inline void apply(const RandomBinaryOperator& t, Sample& s, const Parameters& p) {
    auto& a = s.at(t.on).array; const auto n = product(a.spatial());
    const auto channels = selected_channels(t.channels, a.shape[0]);
    if (p.channels.empty()) return;
    a.require_exact_values();
    a.data();
    std::vector<std::uint8_t> original(n), result(n);
    a.typed([&](const auto* data) {
        using T = std::remove_cv_t<std::remove_pointer_t<decltype(data)>>;
        auto* values = const_cast<T*>(data);
        for (const auto& c : p.channels) {
            require(c.channel < a.shape[0], "channel out of bounds");
            const Grid g(a.spatial());
            T* own = values + c.channel * n;
            for (std::size_t i = 0; i < n; ++i) original[i] = own[i] != 0;
            result = original;
            morphology_mask(result, g, MorphFootprint::Ball, c.values[0], static_cast<Morph>(int(c.values[1])), false);
            for (auto other : channels) if (other != c.channel) {
                T* cleared = values + other * n;
                for (std::size_t i = 0; i < n; ++i) if (result[i] && !original[i]) cleared[i] = T(0);
            }
            for (std::size_t i = 0; i < n; ++i) own[i] = T(result[i]);
        }
    });
}
inline std::vector<std::vector<std::size_t>> connected_components(const std::vector<double>& input, const Grid& g, bool full) {
    std::vector<std::uint8_t> visited(g.size);
    std::vector<std::size_t> queue(g.size),offsets(g.size+1);
    const auto count=component_detail::components(input.data(),component_detail::GridView(g),full,visited.data(),queue.data(),offsets.data());
    std::vector<std::vector<std::size_t>> result; result.reserve(count);
    for(std::size_t c=0;c<count;++c)result.emplace_back(queue.begin()+offsets[c],queue.begin()+offsets[c+1]);
    return result;
}

inline void remove_component(Array& a, const ChannelPlan& p) {
    auto n = product(a.spatial());
    for (auto i : p.indices) { a.set(p.channel * n + i, 0); if (p.values[0] >= 0) a.set(std::size_t(p.values[0]) * n + i, 1); }
}
inline Parameters sample(const RemoveComponents& t, const Sample& s, Random& r) {
    probability(t.max_fraction); auto a = s.at(t.on).array; Grid g(a.spatial()); Parameters p;
    auto channels = selected_channels(t.channels, a.shape[0], &r);
    for (auto c : channels) if (r.chance(t.p_channel)) {
        auto components = connected_components(a.channel(c), g, t.full_connectivity);
        components.erase(std::remove_if(components.begin(), components.end(), [&](const auto& v) { return v.size() >= g.size * t.max_fraction; }), components.end());
        if (components.empty()) continue;
        ChannelPlan plan{t.on, c, {-1}}; plan.indices = components[r.index(components.size())];
        if (r.chance(t.p_fill) && channels.size() > 1) { auto others = channels; others.erase(std::remove(others.begin(), others.end(), c), others.end()); plan.values[0] = double(others[r.index(others.size())]); }
        remove_component(a, plan); p.channels.push_back(std::move(plan));
    }
    return p;
}
inline void apply(const RemoveComponents& t, Sample& s, const Parameters& p) { for (const auto& c : p.channels) remove_component(s.at(t.on).array, c); }
inline Parameters sample(const ReplaceLabel&, const Sample&, Random&) { return {}; }
inline void apply(const ReplaceLabel& t, Sample& s, const Parameters&) {
    auto& a = s.at(t.on).array; auto n = product(a.spatial());
    a.require_exact_values();
    require(std::isfinite(t.value) && std::abs(t.value) <= 9007199254740991. &&
            std::isfinite(t.replacement) && std::abs(t.replacement) <= 9007199254740991., "label value out of exact range");
    for (auto c : selected_channels(t.channels, a.shape[0])) for (std::size_t i = 0; i < n; ++i) if (a.get(c * n + i) == t.value) a.set(c * n + i, t.replacement);
}
inline Array regions(const Array& input, std::size_t channel, const std::vector<std::vector<double>>& labels) {
    input.require_exact_values();
    for (const auto& group : labels) for (auto value : group)
        require(std::isfinite(value) && std::abs(value) <= 9007199254740991., "label value out of exact range");
    require(channel < input.shape[0] && !labels.empty(), "invalid region channel or empty label groups");
    Shape shape = input.shape; shape[0] = labels.size(); auto out = Array::uninitialized(shape, 'b', 1); auto n = product(input.spatial());
    auto* dest = static_cast<std::uint8_t*>(out.data());
    input.typed([&](const auto* src) {
        for (std::size_t c = 0; c < labels.size(); ++c) {
            if (labels[c].size() == 1) {
                const auto label = labels[c][0];
                for (std::size_t i = 0; i < n; ++i) dest[c * n + i] = double(src[channel * n + i]) == label;
            } else for (std::size_t i = 0; i < n; ++i)
                dest[c * n + i] = std::find(labels[c].begin(), labels[c].end(), double(src[channel * n + i])) != labels[c].end();
        }
    });
    return out;
}
inline Parameters sample(const Regions&, const Sample&, Random&) { return {}; }
inline void apply(const Regions& t, Sample& s, const Parameters&) {
    const auto& source = s.at(t.on);
    Field out{regions(source.array, t.channel, t.labels), source.target, t.on, source.pyramid}; out.target.role = Role::Label;
    s[t.output.empty() ? t.on : t.output] = std::move(out);
}
inline Parameters sample(const OneHot&, const Sample&, Random&) { return {}; }
inline void apply(const OneHot& t, Sample& s, const Parameters&) {
    const auto& source = s.at(t.on); std::vector<std::vector<double>> labels; for (auto v : t.labels) labels.push_back({v});
    auto encoded = regions(source.array, t.channel, labels); auto n = product(encoded.spatial());
    if (!t.append_to.empty()) {
        auto& image = s.at(t.append_to).array; require(image.spatial() == encoded.spatial(), "one-hot image grid mismatch");
        auto shape = image.shape; shape[0] += encoded.shape[0]; auto combined = Array::uninitialized(shape, image.kind, image.bytes);
        const auto count = image.size(), encoded_count = encoded.size();
        std::memcpy(combined.data(), std::as_const(image).data(), count * image.bytes);
        const auto* bits = static_cast<const std::uint8_t*>(std::as_const(encoded).data());
        combined.typed([&](const auto* data) {
            using T = std::remove_cv_t<std::remove_pointer_t<decltype(data)>>;
            auto* dest = const_cast<T*>(data) + count;
            for (std::size_t i = 0; i < encoded_count; ++i) dest[i] = static_cast<T>(bits[i]);
        });
        image = std::move(combined);
    } else { Field out{std::move(encoded), source.target, t.on, source.pyramid}; out.target.role = Role::Label; s[t.output] = std::move(out); }
    if (t.remove_source) {
        auto& a = s.at(t.on).array;
        if (a.shape[0] == 1) s.erase(t.on);
        else { auto shape = a.shape; --shape[0]; Array remaining(shape, a.kind, a.bytes); std::size_t c_out = 0;
            for (std::size_t c = 0; c < a.shape[0]; ++c) if (c != t.channel) { for (std::size_t i = 0; i < n; ++i) remaining.copy_element(c_out * n + i, a, c * n + i); ++c_out; } a = std::move(remaining); }
    }
}
inline Parameters sample(const MaskImage&, const Sample&, Random&) { return {}; }
inline void apply(const MaskImage& t, Sample& s, const Parameters&) {
    auto& image = s.at(t.on).array; const auto& mask = s.at(t.mask).array; auto n = product(image.spatial());
    require(image.spatial() == mask.spatial() && t.mask_channel < mask.shape[0], "invalid image mask");
    for (auto c : selected_channels(t.channels, image.shape[0])) for (std::size_t i = 0; i < n; ++i) if (mask.get(t.mask_channel * n + i) < 0) image.set(c * n + i, t.fill);
}
inline Parameters sample(const DeepSupervision&, const Sample&, Random&) { return {}; }
inline void apply(const DeepSupervision& t, Sample& s, const Parameters&) {
    auto out = s.at(t.on); require(!t.scales.empty(), "deep supervision requires scales");
    for (auto scale : t.scales) {
        auto shape = out.array.spatial(); if (scale.size() == 1) scale.resize(shape.size(), scale[0]); require(scale.size() == shape.size(), "invalid deep-supervision scale dimensions");
        for (std::size_t a = 0; a < shape.size(); ++a) { require(std::isfinite(scale[a]) && scale[a] > 0 && scale[a] <= 1, "deep-supervision scales must be in (0, 1]"); shape[a] = std::max<std::size_t>(1, std::size_t(round_half_even(shape[a] * scale[a]))); }
        out.pyramid.push_back(resize_array(out.array, shape, true));
    }
    out.source = t.on; s[t.output.empty() ? t.on : t.output] = std::move(out);
}
inline Parameters sample(const ToPseudo2D&, const Sample& s, Random&) {
    require(sample_shape(s).size() == 3, "ToPseudo2D requires 3D input"); Parameters p;
    for (const auto& [name, f] : s) { require(!sparse(f.target.role) && !directional(f.target.role) && f.target.role != Role::CoordinateField, "pseudo-2D supports scalar arrays only"); p.channels.push_back({name, f.array.shape[0], {double(f.array.shape[1])}}); }
    return p;
}
inline void apply(const ToPseudo2D&, Sample& s, const Parameters& p) {
    for (const auto& c : p.channels) { auto& f = s.at(c.key); auto& shape = f.array.shape; shape[0] *= shape[1]; shape.erase(shape.begin() + 1); f.source = c.key + "\x1f" + std::to_string(c.channel); }
}
inline Parameters sample(const FromPseudo2D&, const Sample& s, Random&) {
    Parameters p;
    for (const auto& [name, f] : s) {
        auto pos = f.source.find('\x1f'); require(pos != std::string::npos, "FromPseudo2D must follow ToPseudo2D in the same pipeline");
        auto channels = std::stoull(f.source.substr(pos + 1)); require(channels && f.array.shape[0] % channels == 0, "pseudo-2D channel count changed"); p.channels.push_back({name, channels});
    }
    return p;
}
inline void apply(const FromPseudo2D&, Sample& s, const Parameters& p) {
    for (const auto& c : p.channels) { auto& f = s.at(c.key); auto& shape = f.array.shape; auto depth = shape[0] / c.channel; shape[0] = c.channel; shape.insert(shape.begin() + 1, depth); f.source.clear(); }
}
inline Parameters sample(const ConnectedComponents&, const Sample&, Random&) { return {}; }
inline int component_connectivity(const ConnectedComponents& t, std::size_t dim) { return t.connectivity ? t.connectivity : dim == 3 ? 26 : 8; }
inline Parameters sample(const RidgeTrace&, const Sample&, Random&) { return {}; }
template<class T> inline void apply_label_analysis(const T& t, Sample& s) {
    std::vector<std::pair<std::string,Field>> outputs;
    for(const auto& [name,f]:s)if(selected_label(name,f,t.on)) {
        const auto& a=f.array;const auto shape=a.spatial();const auto n=product(shape);
        constexpr bool components=std::is_same_v<T,ConnectedComponents>;
        Field out{Array::uninitialized(a.shape,components?'i':'u',components?4:1),Target{Role::Label},name};
        std::vector<std::uint8_t> mask(n);
        for(std::size_t c=0;c<a.shape[0];++c) {
            a.typed([&](const auto* values){for(std::size_t i=0;i<n;++i)mask[i]=values[c*n+i]!=0;});
            if constexpr(components) vcr::components::label(mask.data(),shape,component_connectivity(t,shape.size()),static_cast<std::int32_t*>(out.array.data())+c*n,1);
            else {
                const auto h=shape[shape.size()-2],w=shape.back();thinning::Scratch scratch;
                for(std::size_t z=0;z<n;z+=h*w) thinning::trace(mask.data()+z,h,w,static_cast<std::uint8_t*>(out.array.data())+c*n+z,nullptr,scratch);
            }
        }
        outputs.emplace_back(name+t.suffix,std::move(out));
    }
    for(auto& [name,f]:outputs){require(!s.count(name),"derived label field already exists");s.emplace(name,std::move(f));}
}
inline void apply(const ConnectedComponents& t,Sample& s,const Parameters&) {apply_label_analysis(t,s);}
inline void apply(const RidgeTrace& t,Sample& s,const Parameters&) {apply_label_analysis(t,s);}
inline Parameters sample(const MedialSurface&, const Sample&, Random&) { return {}; }
inline void apply(const MedialSurface& t, Sample& s, const Parameters&) {
    std::vector<std::pair<std::string, Field>> outputs;
    for (const auto& [name, f] : s) if (selected_label(name, f, t.on)) {
        const auto& a = f.array; auto shape = a.spatial(); auto d = shape.size(); Grid grid(shape); auto footprint = ball(d, 1);
        Field out{Array(a.shape), Target{Role::Scalar}, name}; auto h = shape[d - 2], w = shape[d - 1];
        for (std::size_t c = 0; c < a.shape[0]; ++c) {
            auto values = a.channel(c); for (auto& v : values) if (t.ignore.count(name) && v == t.ignore.at(name)) v = 0;
            std::vector<std::uint8_t> binary(values.size());
            for (std::size_t i=0;i<values.size();++i) binary[i]=values[i]>0;
            thinning::skeleton(binary.data(),binary.data(),h,w,grid.size/(h*w),t.method,t.preserve_border);
            std::vector<double> skeleton(binary.size());
            for (std::size_t i=0;i<binary.size();++i) skeleton[i]=binary[i]!=0;
            if (t.tube) { skeleton = morphology(skeleton, grid, footprint, true); skeleton = morphology(skeleton, grid, footprint, true); }
            if (t.open) skeleton = morphology(skeleton, grid, footprint, Morph::Open, true);
            if (t.close) skeleton = morphology(skeleton, grid, footprint, Morph::Close, true);
            for (std::size_t i = 0; i < grid.size; ++i) skeleton[i] *= values[i]; out.array.channel(c, skeleton);
        }
        outputs.emplace_back(name + t.suffix, std::move(out));
    }
    for (auto& [name, f] : outputs) { require(!s.count(name), "derived skeleton field already exists"); s.emplace(name, std::move(f)); }
}
} // namespace vcr::transforms
