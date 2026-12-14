#pragma once
// The seam of two surfaces of one sheet that share a part of it at different places of their grids (stitchWindingSurfaces,
// geometry/WindingSlab.hpp):
// - the shift: at every point of the first surface's strip (its last columns) the place of the same point of the sheet
//   on the second one's grid, less its own. The least of one energy over the strip's points: the squared distance of
//   every point placed in the first surface to the second surface at its shifted place (every such point, up to the
//   surfaces' edges), and the shift's squared first and second differences between neighbouring points, so that it
//   changes over `smooth` points and more as the surfaces ask, over less only smoothly, and goes on evenly from the
//   points beside it where the surfaces say nothing (at their edges, in their gaps). The shift is a pyramid of grids,
//   all scales unknowns of one descent (geometry/WindingPyramidKernels.hpp).
// - the share: how much of the second surface the joined one takes at every sample. Per row a smooth step from 0 to 1
//   around a column (the seam line) over a width, the line and the widths being those of the least added slope: the
//   sum over neighbouring samples of (apart^2 + floor^2) times their difference in share squared, `apart` being how
//   far the two surfaces are from each other there. For a row alone that is the mean squared distance in the step's
//   band over the band's width: a band grows while what it takes in is not much farther apart than what it has, so
//   it is wide in an even part and ends before a part where the two disagree, whatever the level of either. `floor`
//   is the seam's median distance. Found over all lines and widths at once (dynamic programming down the rows).
// The shift: passes over the nodes for a backend (geometry/WindingFieldKernels.hpp: HostBackend, CudaBackend).
#include "geometry/WindingPyramidKernels.hpp"

namespace vc::geometry::winding_field {

struct SeamGrid { int64_t rows = 0, columns = 0; };
// A surface: three numbers per point, `valid` 1 at a placed one.
struct SeamSamples {
    SeamGrid grid; const float* xyz; const uint8_t* valid;
    // The point at a place between the grid's points; false where a point it is between is not placed or off the grid.
    // `alongRows`, `alongColumns`: how the point changes per row and per column there (then all four points around
    // the place must be placed).
    VC_WINDING_FIELD_FN bool at(double row, double column, double* out, double* alongRows = nullptr, double* alongColumns = nullptr) const {
        if (!(row >= 0) || !(column >= 0) || row > double(grid.rows - 1) || column > double(grid.columns - 1)) return false;
        const int64_t r = row >= double(grid.rows - 1) ? grid.rows - 2 : int64_t(row), c = column >= double(grid.columns - 1) ? grid.columns - 2 : int64_t(column);
        const double fr = row - double(r), fc = column - double(c);
        out[0] = out[1] = out[2] = 0;
        if (alongRows) for (int k = 0; k < 3; ++k) alongRows[k] = alongColumns[k] = 0;
        for (int corner = 0; corner < 4; ++corner) {
            const double weight = (corner & 2 ? fr : 1 - fr) * (corner & 1 ? fc : 1 - fc);
            if (weight == 0 && !alongRows) continue;
            const int64_t n = (r + (corner >> 1)) * grid.columns + c + (corner & 1);
            if (!valid[n]) return false;
            for (int k = 0; k < 3; ++k) {
                out[k] += weight * double(xyz[3*n + k]);
                if (!alongRows) continue;
                alongRows[k] += (corner & 2 ? 1. : -1.) * (corner & 1 ? fc : 1 - fc) * double(xyz[3*n + k]);
                alongColumns[k] += (corner & 1 ? 1. : -1.) * (corner & 2 ? fr : 1 - fr) * double(xyz[3*n + k]);
            }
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

// The slope of the sum of a shift's squared second differences over a grid's points (along the rows, along the
// columns, and twice the mixed one) at point n, halved, added to `slope`.
VC_WINDING_FIELD_FN void seamBend(SeamGrid grid, const double* shift, int64_t n, double* slope) {
    const int64_t R = n / grid.columns, C = n % grid.columns;
    for (int way = 0; way < 2; ++way) {
        const int64_t at = way ? C : R, count = way ? grid.columns : grid.rows, next = way ? 1 : grid.columns;
        for (int64_t m = at - 1; m <= at + 1; ++m) {
            if (m - 1 < 0 || m + 1 >= count) continue;
            const int64_t centre = n + (m - at) * next;
            const double part = m == at ? -2. : 1.;
            for (int k = 0; k < 2; ++k) slope[k] += part * (shift[2*(centre - next) + k] - 2 * shift[2*centre + k] + shift[2*(centre + next) + k]);
        }
    }
    for (int dr = -1; dr <= 0; ++dr) for (int dc = -1; dc <= 0; ++dc) {
        if (R + dr < 0 || R + dr + 1 >= grid.rows || C + dc < 0 || C + dc + 1 >= grid.columns) continue;
        const int64_t corner = n + dr * grid.columns + dc;
        const double part = dr == dc ? 1. : -1.;
        for (int k = 0; k < 2; ++k) slope[k] += 2 * part * (shift[2*(corner + grid.columns + 1) + k] - shift[2*(corner + grid.columns) + k] - shift[2*(corner + 1) + k] + shift[2*corner + k]);
    }
}
// The slope of a seam's energy at the strip's points (`shift`: two numbers per point): of the squared distance (in
// steps) of every point placed in the first surface to the second surface at its shifted place, where that lies
// between placed points; of `first` times the shift's squared differences between neighbouring points; of `second`
// times its squared second differences (seamBend).
struct SeamSlope {
    SeamSamples a, b; SeamStrip seam; const double* shift; double step, first, second; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        const SeamGrid g = seam.strip;
        const int64_t i = n / g.columns, j = n % g.columns, point = i * a.grid.columns + seam.origin + j;
        double slope[2] = {0, 0};
        seamBend(g, shift, n, slope);
        slope[0] *= 2 * second; slope[1] *= 2 * second;
        const int64_t beside[4] = {i > 0 ? n - g.columns : -1, i + 1 < g.rows ? n + g.columns : -1, j > 0 ? n - 1 : -1, j + 1 < g.columns ? n + 1 : -1};
        for (int m = 0; m < 4; ++m) if (beside[m] >= 0) for (int k = 0; k < 2; ++k) slope[k] += 2 * first * (shift[2*n + k] - shift[2*beside[m] + k]);
        double at[3], rows[3], columns[3];
        if (a.valid[point] && b.at(double(i) + shift[2*n], double(j) + seam.ahead + shift[2*n + 1], at, rows, columns))
            for (int k = 0; k < 3; ++k) {
                const double e = 2 * (at[k] - double(a.xyz[3*point + k])) / (step * step);
                slope[0] += e * rows[k]; slope[1] += e * columns[k];
            }
        out[2*n] = slope[0]; out[2*n + 1] = slope[1];
    }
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

// `steps` steps of the descent at `rate` points a step on the finest grid (a coarser grid's step is as much longer as
// its nodes are farther apart, 64 times at most); `smooth`: the shift's first differences weigh smooth^2 and its
// second differences smooth^4 against the squared distances in steps (`step`: voxels), so a wave of the shift
// 2 pi smooth points long is held as much as it is fitted.
struct SeamOptions { int steps = 300; double rate = .02, smooth = 16, step = 1; };
// The shift at the strip's points (two numbers per point); then, on every `stride`-th point of the strip: `apart`
// (SeamApart), the shift all points share (`plain`: the median over the samples placed in both, to whole points), the
// shared part's first sample column (from the second surface's first column on), and the share.
struct SeamOutcome { std::vector<double> shift, apart, share; double plain[2] = {0, 0}; int64_t from = 0; };

template<class B> SeamOutcome fitSeam(B& backend, const SeamSamples& a, const SeamSamples& b, const SeamStrip& seam, const SeamOptions& options)
{
    Pyramid<B> shift(backend, {FlattenGrid{seam.strip.rows, seam.strip.columns}}, 1);
    shift.integrate(0);
    const double first = options.smooth * options.smooth, second = first * first;
    shift.descend(0, options.steps, options.rate, true, [&] { backend.each(shift[0].nodes, SeamSlope{a, b, seam, shift[0].places.data(), options.step, first, second, shift[0].slope.data()}); }, 64);
    SeamOutcome out;
    backend.download(shift[0].places, out.shift);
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
