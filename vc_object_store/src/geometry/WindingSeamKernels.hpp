#pragma once
// The seam of two surfaces of one sheet that share a part of it at different places of their grids (stitchWindingSurfaces,
// geometry/WindingSlab.hpp):
// - the shift: at every point of the first surface's strip (its last columns) the place of the same point of the sheet
//   on the second one's grid, less its own. Solved in scale space: on lattices of nodes from many points apart down to
//   every point, each from the one before (linear between nodes). On each, rounds of: every node's least squares
//   shift for the points around it (the second surface taken as flat around each point's place on it, so only the
//   part of the distance along that surface counts), then sweeps toward the least of the distances to those shifts
//   plus `smooth` times the squared second differences of the shift over the nodes. The second differences are in
//   points, so the same smoothness holds on every lattice: a shift may change over a long way as the surfaces ask,
//   and over a short way only as far as that weight lets it. Nodes without points of both follow those beside them.
// - the share: how much of the second surface the joined one takes at every sample. Per row a smooth step from 0 to 1
//   around a column (the seam line) over a width, the line and the widths being those of the least added slope: the
//   sum over neighbouring samples of (apart^2 + floor^2) times their difference in share squared, `apart` being how
//   far the two surfaces are from each other there. For a row alone that is the mean squared distance in the step's
//   band over the band's width: a band grows while what it takes in is not much farther apart than what it has, so
//   it is wide in an even part and ends before a part where the two disagree, whatever the level of either. `floor`
//   is the seam's median distance. Found over all lines and widths at once (dynamic programming down the rows).
// The shift: passes over the nodes for a backend (geometry/WindingFieldKernels.hpp: HostBackend, CudaBackend).
#include "geometry/WindingFieldKernels.hpp"

namespace vc::geometry::winding_field {

struct SeamGrid { int64_t rows = 0, columns = 0; };
// A surface: three numbers per point, `valid` 1 at a placed one.
struct SeamSamples {
    SeamGrid grid; const float* xyz; const uint8_t* valid;
    // The point at a place between the grid's points; false where a point it is between is not placed or off the grid.
    VC_WINDING_FIELD_FN bool at(double row, double column, double* out) const {
        if (!(row >= 0) || !(column >= 0) || row > double(grid.rows - 1) || column > double(grid.columns - 1)) return false;
        const int64_t r = row >= double(grid.rows - 1) ? grid.rows - 2 : int64_t(row), c = column >= double(grid.columns - 1) ? grid.columns - 2 : int64_t(column);
        const double fr = row - double(r), fc = column - double(c);
        out[0] = out[1] = out[2] = 0;
        for (int corner = 0; corner < 4; ++corner) {
            const double weight = (corner & 2 ? fr : 1 - fr) * (corner & 1 ? fc : 1 - fc);
            if (weight == 0) continue;
            const int64_t n = (r + (corner >> 1)) * grid.columns + c + (corner & 1);
            if (!valid[n]) return false;
            for (int k = 0; k < 3; ++k) out[k] += weight * double(xyz[3*n + k]);
        }
        return true;
    }
};
// The nodes of a shift (two numbers per node: rows, columns; in points), `spacing` points of the strip apart; beyond
// them as at their edge.
template<class T> struct SeamNodesOf {
    SeamGrid grid; double spacing; const T* shift;
    VC_WINDING_FIELD_FN void at(double row, double column, double* out) const {
        const double atRow = fmin(fmax(row / spacing, 0.), double(grid.rows - 1)), atColumn = fmin(fmax(column / spacing, 0.), double(grid.columns - 1));
        const int64_t r = atRow >= double(grid.rows - 1) ? grid.rows - 2 : int64_t(atRow), c = atColumn >= double(grid.columns - 1) ? grid.columns - 2 : int64_t(atColumn);
        const double fr = atRow - double(r), fc = atColumn - double(c);
        for (int k = 0; k < 2; ++k)
            out[k] = (1 - fr) * ((1 - fc) * shift[2*(r * grid.columns + c) + k] + fc * shift[2*(r * grid.columns + c + 1) + k]) +
                     fr * ((1 - fc) * shift[2*((r + 1) * grid.columns + c) + k] + fc * shift[2*((r + 1) * grid.columns + c + 1) + k]);
    }
};
using SeamNodes = SeamNodesOf<double>;
inline SeamGrid seamNodeGrid(SeamGrid strip, int64_t spacing) { return {std::max<int64_t>(2, (strip.rows + spacing - 2) / spacing + 1), std::max<int64_t>(2, (strip.columns + spacing - 2) / spacing + 1)}; }

// A seam's strip: the first surface's columns from `origin` on (`strip`: its rows, those columns); `ahead`: the
// second surface's column of the strip's column 0 without a shift.
struct SeamStrip { SeamGrid strip; int64_t origin = 0; double ahead = 0; };

// A node's least squares fit to the strip's points around it (every `stride`-th, each weighing as near the node as it
// is): five numbers, the fit's matrix (the mean over the points of the second surface's two grid directions times
// each other: 00, 01, 11) and the shift it is least at. All zero without points placed in both.
struct SeamStep {
    SeamSamples a, b; SeamStrip seam; SeamNodes nodes; int64_t stride; double* fit;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        const int64_t R = n / nodes.grid.columns, C = n % nodes.grid.columns, reach = int64_t(nodes.spacing);
        double h00 = 0, h01 = 0, h11 = 0, g0 = 0, g1 = 0, total = 0;
        for (int64_t i = R * reach - reach + stride; i < R * reach + reach; i += stride) for (int64_t j = C * reach - reach + stride; j < C * reach + reach; j += stride) {
            if (i < 0 || j < 0 || i >= seam.strip.rows || j >= seam.strip.columns) continue;
            const int64_t point = i * a.grid.columns + seam.origin + j;
            if (!a.valid[point]) continue;
            const double near = (1 - fabs(double(i - R * reach)) / nodes.spacing) * (1 - fabs(double(j - C * reach)) / nodes.spacing);
            double s[2], at[3], up[3], down[3], before[3], after[3];
            nodes.at(double(i), double(j), s);
            const double row = double(i) + s[0], column = double(j) + seam.ahead + s[1], span = double(stride);
            if (!b.at(row, column, at) || !b.at(row - span, column, up) || !b.at(row + span, column, down) || !b.at(row, column - span, before) || !b.at(row, column + span, after)) continue;
            double uu = 0, uv = 0, vv = 0, ue = 0, ve = 0;
            for (int k = 0; k < 3; ++k) {
                const double u = (down[k] - up[k]) / (2 * span), v = (after[k] - before[k]) / (2 * span), e = double(a.xyz[3*point + k]) - at[k];
                uu += u * u; uv += u * v; vv += v * v; ue += u * e; ve += v * e;
            }
            h00 += near * uu; h01 += near * uv; h11 += near * vv; g0 += near * ue; g1 += near * ve; total += near;
        }
        double* out = fit + 5*n;
        out[0] = out[1] = out[2] = out[3] = out[4] = 0;
        if (!(total > 0)) return;
        h00 /= total; h01 /= total; h11 /= total; g0 /= total; g1 /= total;
        const double ridge = 1e-6 * (h00 + h11) + 1e-30, det = (h00 + ridge) * (h11 + ridge) - h01 * h01;
        out[0] = h00; out[1] = h01; out[2] = h11;
        out[3] = nodes.shift[2*n] + (g0 * (h11 + ridge) - g1 * h01) / det;
        out[4] = nodes.shift[2*n + 1] + (g1 * (h00 + ridge) - g0 * h01) / det;
    }
};
// One sweep: every node half the way to where, with the nodes around it as they are, the sum of its fit's distance
// (SeamStep) and `smooth` times the squared second differences of the shift over the nodes (along the rows, along
// the columns, and twice the mixed one) is least.
struct SeamRelax {
    SeamGrid grid; const double* fit; const double* shift; double smooth; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        const int64_t R = n / grid.columns, C = n % grid.columns;
        double slope[2] = {0, 0}, own = 0;
        for (int way = 0; way < 2; ++way) {
            const int64_t at = way ? C : R, count = way ? grid.columns : grid.rows, next = way ? 1 : grid.columns;
            for (int64_t m = at - 1; m <= at + 1; ++m) {
                if (m - 1 < 0 || m + 1 >= count) continue;
                const int64_t centre = n + (m - at) * next;
                const double part = m == at ? -2. : 1.;
                for (int k = 0; k < 2; ++k) slope[k] += part * (shift[2*(centre - next) + k] - 2 * shift[2*centre + k] + shift[2*(centre + next) + k]);
                own += part * part;
            }
        }
        for (int dr = -1; dr <= 0; ++dr) for (int dc = -1; dc <= 0; ++dc) {
            if (R + dr < 0 || R + dr + 1 >= grid.rows || C + dc < 0 || C + dc + 1 >= grid.columns) continue;
            const int64_t corner = n + dr * grid.columns + dc;
            const double part = dr == dc ? 1. : -1.;
            for (int k = 0; k < 2; ++k) slope[k] += 2 * part * (shift[2*(corner + grid.columns + 1) + k] - shift[2*(corner + grid.columns) + k] - shift[2*(corner + 1) + k] + shift[2*corner + k]);
            own += 2;
        }
        const double* f = fit + 5*n;
        const double d0 = shift[2*n] - f[3], d1 = shift[2*n + 1] - f[4];
        const double g0 = f[0] * d0 + f[1] * d1 + smooth * slope[0], g1 = f[1] * d0 + f[2] * d1 + smooth * slope[1];
        const double m00 = f[0] + smooth * own, m11 = f[2] + smooth * own, det = m00 * m11 - f[1] * f[1];
        out[2*n] = shift[2*n]; out[2*n + 1] = shift[2*n + 1];
        if (!(det > 0)) return;
        out[2*n] -= .5 * (g0 * m11 - g1 * f[1]) / det; out[2*n + 1] -= .5 * (g1 * m00 - g0 * f[1]) / det;
    }
};
// A finer lattice's nodes from a coarser one's.
struct SeamFiner {
    SeamNodes coarse; SeamGrid fine; double spacing; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { coarse.at(double(n / fine.columns) * spacing, double(n % fine.columns) * spacing, out + 2*n); }
};
// How far the two surfaces are apart at every `stride`-th point of the strip (`grid`: those samples; voxels); -1:
// only the first is placed there, -2: only the second, -3: neither.
struct SeamApart {
    SeamSamples a, b; SeamStrip seam; SeamNodes nodes; SeamGrid grid; int64_t stride; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        const int64_t i = n / grid.columns * stride, j = n % grid.columns * stride, point = i * a.grid.columns + seam.origin + j;
        double s[2], at[3];
        nodes.at(double(i), double(j), s);
        const bool second = b.at(double(i) + s[0], double(j) + seam.ahead + s[1], at);
        if (!a.valid[point]) { out[n] = second ? -2 : -3; return; }
        if (!second) { out[n] = -1; return; }
        double sum = 0;
        for (int k = 0; k < 3; ++k) sum += (double(a.xyz[3*point + k]) - at[k]) * (double(a.xyz[3*point + k]) - at[k]);
        out[n] = sqrt(sum);
    }
};

// `levels` lattices, the coarsest 2^(levels - 1) points apart and the finest every point, of `rounds` rounds of
// `sweeps` sweeps; `smooth`: the weight of the squared second differences (per point, of a shift in points) against
// the squared distances.
struct SeamOptions { int levels = 8, rounds = 3, sweeps = 4; double smooth = 0; };
// The shift at the strip's points (two numbers per point); then, on every `stride`-th point of the strip: `apart`
// (SeamApart), the shift all points share (`plain`: the median over the samples placed in both, to whole points), the
// shared part's first sample column (from the second surface's first column on), and the share.
struct SeamOutcome { std::vector<double> shift, apart, share; double plain[2] = {0, 0}; int64_t from = 0; };

template<class B> SeamOutcome fitSeam(B& backend, const SeamSamples& a, const SeamSamples& b, const SeamStrip& seam, const SeamOptions& options)
{
    typename B::template Array<double> shift;
    SeamNodes nodes{};
    for (int level = options.levels - 1; level >= 0; --level) {
        const int64_t spacing = int64_t(1) << level;
        const SeamGrid grid = seamNodeGrid(seam.strip, spacing);
        const int64_t count = grid.rows * grid.columns;
        auto finer = backend.template array<double>(2 * count);
        if (level + 1 < options.levels) backend.each(count, SeamFiner{nodes, grid, double(spacing), finer.data()});
        shift = std::move(finer);
        auto fit = backend.template array<double>(5 * count);
        auto moved = backend.template array<double>(2 * count);
        nodes = SeamNodes{grid, double(spacing), shift.data()};
        // The second differences over the nodes are those over points times the spacing squared, and a node stands for
        // spacing squared points; the fit's matrix is a mean over points.
        const double smooth = options.smooth / double(spacing * spacing * spacing * spacing);
        for (int round = 0; round < options.rounds; ++round) {
            backend.each(count, SeamStep{a, b, seam, nodes, std::max<int64_t>(1, spacing / 2), fit.data()});
            for (int sweep = 0; sweep < options.sweeps; sweep += 2) {
                backend.each(count, SeamRelax{grid, fit.data(), shift.data(), smooth, moved.data()});
                backend.each(count, SeamRelax{grid, fit.data(), moved.data(), smooth, shift.data()});
            }
        }
    }
    SeamOutcome out;
    backend.download(shift, out.shift);
    return out;
}

// `out.apart`, the shift all points share and the shared part's first sample column.
inline void seamShared(const SeamSamples& a, const SeamSamples& b, const SeamStrip& seam, SeamGrid samples, int64_t stride, SeamOutcome& out)
{
    out.apart.resize(size_t(samples.rows * samples.columns));
    const SeamNodes nodes{seam.strip, 1., out.shift.data()};
    const SeamApart apart{a, b, seam, nodes, samples, stride, out.apart.data()};
    for (int64_t n = 0; n < samples.rows * samples.columns; ++n) apart(n);
    for (int k = 0; k < 2; ++k) {
        std::vector<double> with;
        for (int64_t n = 0; n < samples.rows * samples.columns; ++n) if (out.apart[size_t(n)] >= 0)
            with.push_back(out.shift[size_t(2 * (n / samples.columns * stride * seam.strip.columns + n % samples.columns * stride) + k)]);
        if (with.empty()) throw std::runtime_error("the surfaces of a seam share no placed points");
        std::nth_element(with.begin(), with.begin() + ptrdiff_t(with.size() / 2), with.end());
        out.plain[k] = std::round(with[with.size() / 2]);
    }
    out.from = std::clamp<int64_t>(int64_t(std::ceil((-seam.ahead - out.plain[1]) / double(stride))), 0, samples.columns - 3);
}

// The share from `out.apart`: per row a line column c and a half width h (samples), the share a smooth step over
// [c - h, c + h] within the shared part. The band lies on samples placed in both surfaces only: a surface is not
// blended where it is not, and what one surface alone has does not move the line (the stitched surface has a point
// wherever the surface whose the sample is has one). A row's cost: the added slope along the row. From row to row the
// line moves a column at most and the width to the next of its values, at the slope that adds along the columns (the
// row's cost times the squared move, a seventh of that for the width: a smooth step's). The rows from the first to
// the last with room for a band take part: one of them without room, or that the line cannot reach, is an error;
// the rows before and after have the line of the nearest.
inline void seamShare(SeamGrid grid, SeamOutcome& out)
{
    const int64_t R = grid.rows, C = grid.columns, from = out.from;
    const auto& apart = out.apart;
    std::vector<double> both;
    for (const double e : apart) if (e >= 0) both.push_back(e);
    double floor = 1;
    if (!both.empty()) { std::nth_element(both.begin(), both.begin() + ptrdiff_t(both.size() / 2), both.end()); floor = std::max(both[both.size() / 2], 1e-3); }
    const double floor2 = floor * floor, never = std::numeric_limits<double>::infinity();
    static constexpr int64_t widths[] = {1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 128};
    constexpr int64_t W = int64_t(sizeof(widths) / sizeof(widths[0]));
    const auto step = [](double t) { t = std::clamp(t, 0., 1.); return t * t * (3 - 2 * t); };
    const int64_t states = C * W;
    std::vector<float> own(size_t(R * states));
    std::vector<int8_t> came(size_t(R * states), 4);
    std::vector<double> cost(size_t(C) + 1);
    std::vector<int64_t> placed(size_t(C) + 1);
    int64_t first = -1, last = -1;
    for (int64_t r = 0; r < R; ++r) {
        const double* e = apart.data() + r * C;
        placed[0] = 0;
        for (int64_t j = 0; j < C; ++j) { cost[size_t(j)] = (e[j] > 0 ? e[j] * e[j] : 0.) + floor2; placed[size_t(j + 1)] = placed[size_t(j)] + (e[j] >= 0); }
        bool room = false;
        for (int64_t c = 0; c < C; ++c) for (int64_t w = 0; w < W; ++w) {
            const int64_t h = widths[w];
            double sum = never;
            if (c - h >= from && c + h <= C - 1 && placed[size_t(c + h + 1)] - placed[size_t(c - h)] == 2 * h + 1) {
                sum = 0;
                double at = 0;
                for (int64_t j = c - h; j < c + h; ++j) {
                    const double after = step(double(j + 1 - c + h) / double(2 * h));
                    sum += .5 * (cost[size_t(j)] + cost[size_t(j + 1)]) * (after - at) * (after - at);
                    at = after;
                }
                room = true;
            }
            own[size_t(r * states + c * W + w)] = float(sum);
        }
        if (room) { if (first < 0) first = r; last = r; }
    }
    if (first < 0) throw std::runtime_error("no row of the shared part has room for a band placed in both surfaces");
    std::vector<double> total(size_t(states), 0.), reached(total.size());
    for (int64_t s = 0; s < states; ++s) total[size_t(s)] = double(own[size_t(first * states + s)]);
    for (int64_t r = first + 1; r <= last; ++r) {
        bool any = false;
        for (int64_t c = 0; c < C; ++c) for (int64_t w = 0; w < W; ++w) {
            const double here = double(own[size_t(r * states + c * W + w)]);
            double least = never; int8_t by = 4;
            if (here < never) for (int dc = -1; dc <= 1; ++dc) for (int dw = -1; dw <= 1; ++dw) {
                if (c + dc < 0 || c + dc >= C || w + dw < 0 || w + dw >= W) continue;
                const int64_t s = (c + dc) * W + w + dw;
                const double before = double(own[size_t((r - 1) * states + s)]), widened = double(widths[w] - widths[w + dw]);
                if (!(total[size_t(s)] < never)) continue;
                const double sum = total[size_t(s)] + .5 * (before + here) * (double(dc * dc) + widened * widened / 7);
                if (sum < least) { least = sum; by = int8_t((dc + 1) * 3 + dw + 1); }
            }
            reached[size_t(c * W + w)] = here + least; came[size_t(r * states + c * W + w)] = by;
            any = any || here + least < never;
        }
        if (!any) throw std::runtime_error("sample row " + std::to_string(r) + " of the shared part (rows " + std::to_string(first) + " to " + std::to_string(last) +
                                           " have a band) has no band placed in both surfaces that the line reaches");
        total.swap(reached);
    }
    int64_t s = int64_t(std::min_element(total.begin(), total.end()) - total.begin());
    out.share.assign(size_t(R * C), 0.);
    for (int64_t r = last; r >= first; --r) {
        const int64_t c = s / W, w = s % W, h = widths[w];
        for (int64_t j = 0; j < C; ++j) out.share[size_t(r * C + j)] = step(double(j - c + h) / double(2 * h));
        const int by = came[size_t(r * states + s)];
        s = (c + by / 3 - 1) * W + w + by % 3 - 1;
    }
    for (int64_t r = 0; r < R; ++r) if (r < first || r > last)
        std::copy_n(out.share.begin() + ptrdiff_t((r < first ? first : last) * C), C, out.share.begin() + ptrdiff_t(r * C));
}

}
