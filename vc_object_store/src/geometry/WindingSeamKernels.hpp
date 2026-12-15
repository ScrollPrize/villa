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
    // How much of the surface is there around a place: 2 every point up to `reach` points from it (none of them off
    // the grid), 1 some of them, 0 none.
    VC_WINDING_FIELD_FN int level(double row, double column, int64_t reach) const {
        const int64_t r0 = int64_t(floor(row)) - reach, r1 = int64_t(ceil(row)) + reach, c0 = int64_t(floor(column)) - reach, c1 = int64_t(ceil(column)) + reach;
        bool all = r0 >= 0 && c0 >= 0 && r1 < grid.rows && c1 < grid.columns, any = false;
        for (int64_t r = r0 < 0 ? 0 : r0; r <= r1 && r < grid.rows; ++r) for (int64_t c = c0 < 0 ? 0 : c0; c <= c1 && c < grid.columns; ++c) {
            if (valid[r * grid.columns + c]) any = true; else all = false;
        }
        return all ? 2 : any ? 1 : 0;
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
// At every `stride`-th point of the strip (`grid`: those samples): how far the two surfaces are apart (voxels) where
// both are wholly there around it (SeamSamples::level, up to `stride` points: the next samples); else -1: the first
// alone can stand there (the second is not wholly there, the first wholly, or partly without any of the second), -2:
// the second alone likewise, -3: neither is there, -4: both are there partly only (an end of each).
struct SeamApart {
    SeamSamples a, b; SeamStrip seam; SeamNodes nodes; SeamGrid grid; int64_t stride; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        const int64_t i = n / grid.columns * stride, j = n % grid.columns * stride, point = i * a.grid.columns + seam.origin + j;
        double s[2], at[3];
        nodes.at(double(i), double(j), s);
        const double place[2] = {double(i) + s[0], double(j) + seam.ahead + s[1]};
        const int first = a.level(double(i), double(seam.origin + j), stride), second = b.level(place[0], place[1], stride);
        if (first < 2 || second < 2 || !b.at(place[0], place[1], at)) { out[n] = first == 1 && second == 1 ? -4 : second < 2 && first > 0 ? -1 : first < 2 && second > 0 ? -2 : -3; return; }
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
// shared part's first sample column (from the second surface's first column on), the share, the samples without
// room for the share's margin (seamShare), the samples cut for it (1; they are -3 in `apart`), and the samples at
// which the stitched surface ends at the samples' side (`ends`: 1 in the first column where the first surface has
// nothing, in the last where the second has nothing: no surface goes on beyond).
struct SeamOutcome { std::vector<double> shift, apart, share; double plain[2] = {0, 0}; int64_t from = 0, tight = 0, tightRows[2] = {-1, -1}; std::vector<uint8_t> cut, ends; };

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

// `out.apart`, `out.ends`, the shift all points share and the shared part's first sample column.
inline void seamShared(const SeamSamples& a, const SeamSamples& b, const SeamStrip& seam, SeamGrid samples, int64_t stride, SeamOutcome& out)
{
    out.apart.resize(size_t(samples.rows * samples.columns));
    const SeamNodes nodes{seam.strip, 1., out.shift.data()};
    const SeamApart apart{a, b, seam, nodes, samples, stride, out.apart.data()};
    for (int64_t n = 0; n < samples.rows * samples.columns; ++n) apart(n);
    out.ends.assign(out.apart.size(), 0);
    for (int64_t i = 0; i < samples.rows; ++i) {
        const int64_t j = (samples.columns - 1) * stride;
        double s[2];
        nodes.at(double(i * stride), double(j), s);
        out.ends[size_t(i * samples.columns)] = a.level(double(i * stride), double(seam.origin), stride) == 0;
        out.ends[size_t((i + 1) * samples.columns - 1)] = b.level(double(i * stride) + s[0], double(j) + seam.ahead + s[1], stride) == 0;
    }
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

// Samples around a sample only one surface has within which the other's share is gone (seamShare).
constexpr int64_t seamMargin = 2;
// What the share is held at, per sample, from `out.apart` (SeamApart): 0 at every sample at which the first surface
// alone can stand and the samples up to seamMargin around; 1 at every one of the second's and those around; -1
// elsewhere. A sample within the margin of both kinds, or with an end of each surface around it, has no room for a
// surface's share to be gone before its points end: it is not held, and listed in `tight`.
inline std::vector<int8_t> seamHeld(SeamGrid grid, const SeamOutcome& out, std::vector<int64_t>& tight)
{
    const int64_t R = grid.rows, C = grid.columns, N = R * C;
    const auto& apart = out.apart;
    // What a sample is by itself: 0 the first surface's alone, 1 the second's alone, -1 neither.
    std::vector<int8_t> kind(size_t(N), -1), fixed(size_t(N), -1);
    for (int64_t n = 0; n < N; ++n) {
        if (apart[size_t(n)] == -1) kind[size_t(n)] = 0;
        else if (apart[size_t(n)] == -2) kind[size_t(n)] = 1;
    }
    // Within the margin of a sample of either kind.
    std::vector<uint8_t> near[2] = {std::vector<uint8_t>(size_t(N), 0), std::vector<uint8_t>(size_t(N), 0)}, along(static_cast<size_t>(N));
    for (int which = 0; which < 2; ++which) {
        for (int64_t n = 0; n < N; ++n) {
            const int64_t i = n / C, j = n % C;
            along[size_t(n)] = 0;
            for (int64_t m = std::max<int64_t>(0, j - seamMargin); m <= std::min(C - 1, j + seamMargin); ++m) along[size_t(n)] |= kind[size_t(i * C + m)] == which;
        }
        for (int64_t n = 0; n < N; ++n) {
            const int64_t i = n / C, j = n % C;
            for (int64_t m = std::max<int64_t>(0, i - seamMargin); m <= std::min(R - 1, i + seamMargin); ++m) near[which][size_t(n)] |= along[size_t(m * C + j)];
        }
    }
    tight.clear();
    for (int64_t n = 0; n < N; ++n) {
        const bool zero = near[0][size_t(n)], one = near[1][size_t(n)];
        if (kind[size_t(n)] >= 0) fixed[size_t(n)] = kind[size_t(n)];
        else if (zero != one) fixed[size_t(n)] = one ? 1 : 0;
        else if (zero || apart[size_t(n)] == -4) tight.push_back(n);
    }
    return fixed;
}
// The no-room samples (`tight`, seamHeld) that do not lie at an end of the surfaces: from which, over the samples
// neither surface has and those within the margin of a no-room one (what a cut around them takes), neither the
// first or the last sample row is reached nor a sample at the samples' side at which the stitched surface ends
// (`out.ends`; elsewhere a side is no end: the other surface goes on there). A cut there would be a hole.
inline std::vector<int64_t> seamTightInside(SeamGrid grid, const SeamOutcome& out, const std::vector<int64_t>& tight)
{
    const int64_t R = grid.rows, C = grid.columns, N = R * C;
    std::vector<uint8_t> open(size_t(N), 0), seen(size_t(N), 0);
    for (int64_t n = 0; n < N; ++n) open[size_t(n)] = out.apart[size_t(n)] == -3;
    for (const int64_t n : tight)
        for (int64_t i = std::max<int64_t>(0, n / C - seamMargin); i <= std::min(R - 1, n / C + seamMargin); ++i)
            for (int64_t j = std::max<int64_t>(0, n % C - seamMargin); j <= std::min(C - 1, n % C + seamMargin); ++j) open[size_t(i * C + j)] = 1;
    std::vector<int64_t> front;
    for (int64_t n = 0; n < N; ++n) if (open[size_t(n)] && (n / C == 0 || n / C == R - 1 || out.ends[size_t(n)])) { seen[size_t(n)] = 1; front.push_back(n); }
    while (!front.empty()) {
        const int64_t n = front.back(); front.pop_back();
        for (int di = -1; di <= 1; ++di) for (int dj = -1; dj <= 1; ++dj) {
            const int64_t i = n / C + di, j = n % C + dj;
            if (i < 0 || i >= R || j < 0 || j >= C || !open[size_t(i * C + j)] || seen[size_t(i * C + j)]) continue;
            seen[size_t(i * C + j)] = 1; front.push_back(i * C + j);
        }
    }
    std::vector<int64_t> inside;
    for (const int64_t n : tight) if (!seen[size_t(n)]) inside.push_back(n);
    return inside;
}
// The share from `out.apart`: the field over the samples that adds the least slope to the stitched surface - the sum
// over neighbouring samples of (apart^2 + floor^2) (share difference)^2, `floor` the median distance of the samples
// placed in both - held as seamHeld says; then a smooth step of it. So a surface's share is gone a margin before its
// points end, in every direction, and the two blend over all they share. The samples without room for that are left
// to the field and counted (`tight`; `tightRows`: the first and last sample row with one).
inline void seamShare(SeamGrid grid, SeamOutcome& out)
{
    const int64_t R = grid.rows, C = grid.columns, N = R * C;
    const auto& apart = out.apart;
    std::vector<double> both;
    for (const double e : apart) if (e >= 0) both.push_back(e);
    double floor = 1;
    if (!both.empty()) { std::nth_element(both.begin(), both.begin() + ptrdiff_t(both.size() / 2), both.end()); floor = std::max(both[both.size() / 2], 1e-3); }
    std::vector<int64_t> tight;
    const std::vector<int8_t> fixed = seamHeld(grid, out, tight);
    out.tight = int64_t(tight.size()); out.tightRows[0] = tight.empty() ? -1 : tight.front() / C; out.tightRows[1] = tight.empty() ? -1 : tight.back() / C;
    int64_t held[2] = {0, 0};
    for (int64_t n = 0; n < N; ++n) if (fixed[size_t(n)] >= 0) ++held[fixed[size_t(n)]];
    if (!held[0] || !held[1]) throw std::runtime_error("the shared part has no sample of only one surface on one of its sides");
    // The field: conjugate gradients on the free samples, the held ones' values on the right side.
    std::vector<double> cost(static_cast<size_t>(N)), x(static_cast<size_t>(N)), r(size_t(N), 0.), z(size_t(N), 0.), p(size_t(N), 0.), q(static_cast<size_t>(N)), diagonal(size_t(N), 0.);
    for (int64_t n = 0; n < N; ++n) {
        cost[size_t(n)] = (apart[size_t(n)] > 0 ? apart[size_t(n)] * apart[size_t(n)] : 0.) + floor * floor;
        x[size_t(n)] = fixed[size_t(n)] >= 0 ? double(fixed[size_t(n)]) : std::clamp(double(n % C - out.from) / double(std::max<int64_t>(1, C - 1 - out.from)), 0., 1.);
    }
    // out = the energy's slope at the free samples for the values v (halved), nothing at the held ones.
    const auto slope = [&](const std::vector<double>& v, std::vector<double>& to) {
        for (int64_t n = 0; n < N; ++n) {
            to[size_t(n)] = 0;
            if (fixed[size_t(n)] >= 0) continue;
            const int64_t i = n / C, j = n % C;
            const int64_t beside[4] = {i > 0 ? n - C : -1, i + 1 < R ? n + C : -1, j > 0 ? n - 1 : -1, j + 1 < C ? n + 1 : -1};
            for (const int64_t m : beside) if (m >= 0) to[size_t(n)] += .5 * (cost[size_t(n)] + cost[size_t(m)]) * (v[size_t(n)] - v[size_t(m)]);
        }
    };
    for (int64_t n = 0; n < N; ++n) {
        const int64_t i = n / C, j = n % C;
        const int64_t beside[4] = {i > 0 ? n - C : -1, i + 1 < R ? n + C : -1, j > 0 ? n - 1 : -1, j + 1 < C ? n + 1 : -1};
        for (const int64_t m : beside) if (m >= 0) diagonal[size_t(n)] += .5 * (cost[size_t(n)] + cost[size_t(m)]);
    }
    slope(x, r);
    double left = 0;
    for (int64_t n = 0; n < N; ++n) { r[size_t(n)] = -r[size_t(n)]; z[size_t(n)] = r[size_t(n)] / diagonal[size_t(n)]; p[size_t(n)] = z[size_t(n)]; left += r[size_t(n)] * z[size_t(n)]; }
    const double enough = 1e-14 * left;
    for (int pass = 0; pass < 20000 && left > enough && left > 0; ++pass) {
        slope(p, q);
        double along2 = 0;
        for (int64_t n = 0; n < N; ++n) along2 += p[size_t(n)] * q[size_t(n)];
        if (!(along2 > 0)) break;
        const double by = left / along2;
        double next = 0;
        for (int64_t n = 0; n < N; ++n) { x[size_t(n)] += by * p[size_t(n)]; r[size_t(n)] -= by * q[size_t(n)]; z[size_t(n)] = r[size_t(n)] / diagonal[size_t(n)]; next += r[size_t(n)] * z[size_t(n)]; }
        for (int64_t n = 0; n < N; ++n) p[size_t(n)] = z[size_t(n)] + next / left * p[size_t(n)];
        left = next;
    }
    out.share.resize(size_t(N));
    for (int64_t n = 0; n < N; ++n) { const double t = std::clamp(x[size_t(n)], 0., 1.); out.share[size_t(n)] = t * t * (3 - 2 * t); }
}

}
