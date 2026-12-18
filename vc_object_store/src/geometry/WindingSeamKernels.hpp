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

#include <queue>
#include <unordered_map>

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
// nothing, in the last where the second has nothing: no surface goes on beyond). `line`: the seam line's points
// (sample row, sample column, half width in samples each); `cost`: its cost after the search and after the descent.
struct SeamOutcome { std::vector<double> shift, apart, share; double plain[2] = {0, 0}; int64_t from = 0, tight = 0, tightRows[2] = {-1, -1}; std::vector<uint8_t> cut, ends; std::vector<double> line; double cost[2] = {0, 0}; };

template<class B> SeamOutcome fitSeam(B& backend, const SeamSamples& a, const SeamSamples& b, const SeamStrip& seam, const SeamOptions& options)
{
    Pyramid<B> shift(backend, std::vector<FlattenGrid>{{seam.strip.rows, seam.strip.columns}}, 1);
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

// The version of the seams' results (fitSeam, seamShared, seamShare and what they take) in the seam cache
// (WindingStitchOptions::seamCache): raised with every change of what they compute, so that no older result is read.
constexpr std::uint64_t seamCacheVersion = 1;
// Of the lines alone (seamShare and the room kept for the next seam, seamKeepAway): raised with every change of
// those, so that the fits stay read.
constexpr std::uint64_t seamLineVersion = 2;
// Samples around a sample only one surface has within which the other's share is gone (seamShare).
constexpr int64_t seamMargin = 2;
// The seam line (seamShare; local/seam_line_task.md has the design). Half widths in samples.
// An end part of the line is cut off where its band costs more than one of this half width at the median distance.
constexpr int64_t seamCutHalf = 8;
// After the search and the descent each end of the line is taken back along the line, sample by sample, while a unit
// of its band there costs more than this many times the median unit of the line's bands (farther apart or narrower
// than the seam's usual band): up to the first sample that does not, so never past a good part of the line.
constexpr double seamCutWorse = 2;
// The usual band, at the median distance: what the costs of a turn and of a change of the width are counted in.
constexpr int64_t seamUsualHalf = 32;
constexpr int64_t seamWidest = 128;
// The search's nodes are on every seamPace-th sample; a step is 2 seamPace samples down or across.
constexpr int64_t seamPace = 4;
// How fast the band's half width may change along the line: samples of half width a sample of the line.
constexpr double seamWidthSlope = .5;
// How much more than a band of half width 1 a place of the line without room for a band costs.
constexpr double seamNoRoom = 1000;
// A change of direction (one of 16) costs this many samples of the usual band's length, a change of the width to
// the next value seamWiden of them; a cut toward a side, and a sample of the shared area's border left on the wrong
// side, seamSideCut times a cut toward the top or the bottom.
constexpr double seamTurn = 16, seamWiden = 4, seamSideCut = 4;
// The 16 directions (rows, columns), each a whole number of samples: a step of the search is seamPace of them.
constexpr int seamWays[16][2] = {{2, 0}, {2, 1}, {2, 2}, {1, 2}, {0, 2}, {-1, 2}, {-2, 2}, {-2, 1}, {-2, 0}, {-2, -1}, {-2, -2}, {-1, -2}, {0, -2}, {1, -2}, {2, -2}, {2, -1}};
// The half widths the search knows.
constexpr int64_t seamHalves[] = {2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128};
constexpr int64_t seamHalvesCount = int64_t(sizeof(seamHalves) / sizeof(seamHalves[0]));

// What a turn of the search (one of its 16 directions) adds for the band drawn around the corner beyond both
// cross-sections: a sector of that angle and half width `half`, each sample at the cross-section's mean as a
// cross-section counts it ((apart^2 + floor^2) * 0.3 / half^2), from that cross-section's cost per unit of length
// (`cost`: mean * 0.6 / half).
inline double seamFan(double cost, double half) { return cost * half / .6 * .5 * (3.141592653589793 / 8) * .3; }
// The samples of a seam as the line sees them, and a band's cross-section on them.
struct SeamGround {
    int64_t R = 0, C = 0; const double* apart = nullptr; double floor2 = 1;
    // Per sample: how far the nearest sample is that only one surface has or that is an end of each (the columns
    // before the first and after the last are such), samples (seamClear).
    const float* clear = nullptr;
    // What is at a sample: 0 nothing (also above and below the samples), 1 both surfaces, 2 the first alone, 3 the
    // second alone, 4 an end of each; before the first column the first surface goes on alone, after the last the
    // second.
    int at(int64_t i, int64_t j) const
    {
        if (i < 0 || i >= R) return 0;
        if (j < 0) return 2;
        if (j >= C) return 3;
        const double e = apart[i * C + j];
        return e >= 0 ? 1 : e == -1 ? 2 : e == -2 ? 3 : e == -4 ? 4 : 0;
    }
    // Out from (row, column) to both sides along the unit vector (nr, nc), `reach` samples: per distance the summed
    // apart^2 + floor^2 and the number of the samples placed in both, and the number of samples with a point of the
    // first and of the second surface, the middle sample included.
    struct Across { double sum[seamWidest + seamMargin + 1], both[seamWidest + seamMargin + 1]; int32_t first[seamWidest + seamMargin + 1], second[seamWidest + seamMargin + 1]; };
    void across(double row, double column, double nr, double nc, int64_t reach, Across& out) const
    {
        double sum = 0, both = 0; int32_t first = 0, second = 0;
        for (int64_t x = 0; x <= reach; ++x) {
            for (int side = x ? -1 : 1; side <= 1; side += 2) {
                const int64_t i = int64_t(std::floor(row + double(side * x) * nr + .5)), j = int64_t(std::floor(column + double(side * x) * nc + .5));
                const int what = at(i, j);
                if (what == 1) { const double e = apart[i * C + j]; sum += e * e + floor2; both += 1; }
                first += what == 1 || what == 2 || what == 4; second += what == 1 || what == 3 || what == 4;
            }
            out.sum[x] = sum; out.both[x] = both; out.first[x] = first; out.second[x] = second;
        }
    }
    // What a unit of the line's length costs at (row, column) with a band of half width `half` across (nr, nc): the
    // mean of apart^2 + floor^2 over the band times the slope of the share's step (0.6 / half width). The band is as
    // wide as the place is clear with the margin (`got`: that half width: the band drawn around the place then keeps
    // the margin from every sample of one surface alone, in every direction); without room for a half width of 1,
    // or off the samples placed in both, seamNoRoom times what a band of half width 1 costs and more (no band there:
    // the surfaces' samples meet unblended, to be avoided wherever the line can go elsewhere).
    double band(double row, double column, double nr, double nc, double half, double* got = nullptr) const
    {
        Across a;
        const int64_t reach = std::min<int64_t>(int64_t(std::ceil(half)) + seamMargin, seamWidest + seamMargin);
        across(row, column, nr, nc, reach, a);
        const bool on = at(int64_t(std::floor(row + .5)), int64_t(std::floor(column + .5))) == 1;
        const double fits = on ? std::min(half, double(clear[int64_t(std::floor(row + .5)) * C + int64_t(std::floor(column + .5))]) - double(seamMargin)) : 0.;
        if (got) *got = std::max(fits, 0.);
        if (fits < 1) return seamNoRoom * (a.both[0] > 0 ? a.sum[0] : 100 * floor2) * .6 * (2 - std::max(fits, 0.) + (on ? 0. : 8.));
        const int64_t whole = int64_t(fits);
        return a.sum[whole] / a.both[whole] * .6 / fits;
    }
};

// Per sample of a seam the distance (samples) of the nearest sample that only one surface has or that is an end of
// each; the columns before the first and after the last count as such. Exact (the squared distances' lower envelope
// along the rows, then along the columns).
inline std::vector<float> seamClear(int64_t R, int64_t C, const double* apart)
{
    const int64_t W = C + 2;
    const double far = double(R + W) * double(R + W);
    std::vector<double> d(size_t(R * W), far);
    for (int64_t i = 0; i < R; ++i) for (int64_t j = 0; j < W; ++j) {
        const double e = j == 0 || j == W - 1 ? -1 : apart[i * C + j - 1];
        if (e == -1 || e == -2 || e == -4) d[size_t(i * W + j)] = 0;
    }
    // One line of the transform: g[q] = min over p of f[p] + (q - p)^2.
    std::vector<double> f, g; std::vector<int64_t> v; std::vector<double> z;
    const auto line = [&](int64_t n) {
        v.assign(size_t(n), 0); z.assign(size_t(n) + 1, 0); g.resize(size_t(n));
        int64_t k = 0;
        z[0] = -far; z[1] = far;
        for (int64_t q = 1; q < n; ++q) {
            double s;
            while ((s = ((f[size_t(q)] + double(q * q)) - (f[size_t(v[size_t(k)])] + double(v[size_t(k)] * v[size_t(k)]))) / double(2 * q - 2 * v[size_t(k)])) <= z[size_t(k)]) --k;
            ++k; v[size_t(k)] = q; z[size_t(k)] = s; z[size_t(k) + 1] = far;
        }
        k = 0;
        for (int64_t q = 0; q < n; ++q) {
            while (z[size_t(k) + 1] < double(q)) ++k;
            g[size_t(q)] = double((q - v[size_t(k)]) * (q - v[size_t(k)])) + f[size_t(v[size_t(k)])];
        }
    };
    f.resize(size_t(W));
    for (int64_t i = 0; i < R; ++i) { for (int64_t j = 0; j < W; ++j) f[size_t(j)] = d[size_t(i * W + j)]; line(W); for (int64_t j = 0; j < W; ++j) d[size_t(i * W + j)] = g[size_t(j)]; }
    f.resize(size_t(R));
    std::vector<float> out(size_t(R * C));
    for (int64_t j = 1; j + 1 < W; ++j) { for (int64_t i = 0; i < R; ++i) f[size_t(i)] = d[size_t(i * W + j)]; line(R); for (int64_t i = 0; i < R; ++i) out[size_t(i * C + j - 1)] = float(std::sqrt(g[size_t(i)])); }
    return out;
}

// Sample rows `first` to `last` of a seam drawn, a sample a letter: `.` neither surface, `#` cut, `a` the first alone,
// `b` the second alone, `x` an end of each; both: `0` the first's, `1` the second's, `~` blended.
inline std::string seamDrawn(SeamGrid grid, const SeamOutcome& out, int64_t first, int64_t last)
{
    std::string drawn;
    for (int64_t i = std::max<int64_t>(0, first); i <= std::min(grid.rows - 1, last); ++i) {
        drawn += "\n  row " + std::to_string(i) + ": ";
        for (int64_t j = 0; j < grid.columns; ++j) {
            const size_t n = size_t(i * grid.columns + j);
            const double e = out.apart[n], share = out.share[n];
            drawn += out.cut[n] ? '#' : e == -3 ? '.' : e == -1 ? 'a' : e == -2 ? 'b' : e == -4 ? 'x' : share <= 0 ? '0' : share >= 1 ? '1' : '~';
        }
    }
    return drawn;
}
// What the stitched surface takes at a sample (by the share, as flattenSections reads it): 0 nothing (neither
// surface, an end of each, or one surface alone on the other's side or in the band), 1 the first's, 2 the second's,
// 3 both blended.
inline int seamOwner(const SeamOutcome& out, size_t n)
{
    const double e = out.apart[n], share = out.share[n];
    if (e == -3 || e == -4) return 0;
    if (e == -1) return share <= 0 ? 1 : 0;
    if (e == -2) return share >= 1 ? 2 : 0;
    return share <= 0 ? 1 : share >= 1 ? 2 : 3;
}
// The cut samples (`tight`: seamShare's) that do not lie at an end of the surfaces: from which, over the samples
// the stitched surface takes nothing at (seamOwner), those within the margin of a cut one, neither the first or the last
// sample row is reached nor a sample at the samples' side at which the stitched surface ends (`out.ends`;
// elsewhere a side is no end: the other surface goes on there). A cut there would be a hole.
inline std::vector<int64_t> seamTightInside(SeamGrid grid, const SeamOutcome& out, const std::vector<int64_t>& tight)
{
    const int64_t R = grid.rows, C = grid.columns, N = R * C;
    std::vector<uint8_t> open(size_t(N), 0), seen(size_t(N), 0);
    for (int64_t n = 0; n < N; ++n) open[size_t(n)] = !seamOwner(out, size_t(n));
    for (const int64_t n : tight)
        for (int64_t i = std::max<int64_t>(0, n / C - seamMargin); i <= std::min(R - 1, n / C + seamMargin); ++i)
            for (int64_t j = std::max<int64_t>(0, n % C - seamMargin); j <= std::min(C - 1, n % C + seamMargin); ++j) open[size_t(i * C + j)] = 1;
    std::vector<int64_t> front;
    for (int64_t n = 0; n < N; ++n) if (n / C == 0 || n / C == R - 1 || out.ends[size_t(n)]) { seen[size_t(n)] = 1; front.push_back(n); }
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
// The eight samples around a sample, in turn.
constexpr int seamAround[8][2] = {{0, -1}, {-1, -1}, {-1, 0}, {-1, 1}, {0, 1}, {1, 1}, {1, 0}, {1, -1}};
// The parts of a seam's samples placed in both surfaces that hang together (`part`: a part's number per sample, -1
// elsewhere); returns the first sample of the largest (-1: none).
inline int64_t seamLargestPart(SeamGrid grid, const double* apart, std::vector<int32_t>& part)
{
    const int64_t R = grid.rows, C = grid.columns, N = R * C;
    part.assign(size_t(N), -1);
    int64_t start = -1, most = 0; int32_t parts = 0;
    std::vector<int64_t> front;
    for (int64_t n = 0; n < N; ++n) if (apart[size_t(n)] >= 0 && part[size_t(n)] < 0) {
        int64_t size = 0;
        part[size_t(n)] = parts; front.assign(1, n);
        while (!front.empty()) {
            const int64_t m = front.back(); front.pop_back(); ++size;
            for (const auto& d : seamAround) {
                const int64_t i = m / C + d[0], j = m % C + d[1];
                if (i < 0 || i >= R || j < 0 || j >= C || !(apart[size_t(i * C + j)] >= 0) || part[size_t(i * C + j)] >= 0) continue;
                part[size_t(i * C + j)] = parts; front.push_back(i * C + j);
            }
        }
        if (size > most) { most = size; start = n; }
        ++parts;
    }
    return start;
}
// The four steps down or across.
constexpr int64_t seamSteps4[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
// The room a seam keeps for the next one, on that seam's first surface: per sample of the surface (every `stride`-th
// point, `keep`'s grid, its column 0 at point column `from`) how far the nearest sample of the next seam's shared
// part is (`sampled`, its grid; its column 0 at point column `origin`; `apart`: its fit's, seamShared; the largest
// part that hangs together, the one its line is searched on), by a path over the surface's placed samples (steps of
// `stride` points down or across: Manhattan); points. Not reached: infinity. The seam search (stitchWindingSurfaces:
// seamGap), the part of a section held for its next seam and the check that the two seams' parts do not meet
// (flattenSections) all measure by this (flatKept).
inline std::vector<float> seamKeepAway(const SeamSamples& on, SeamGrid keep, int64_t from, int64_t stride, SeamGrid sampled, int64_t origin, const double* apart)
{
    const int64_t N = keep.rows * keep.columns;
    std::vector<float> to(size_t(N), std::numeric_limits<float>::infinity());
    std::vector<int32_t> part;
    const int64_t largest = seamLargestPart(sampled, apart, part);
    if (largest < 0) return to;
    std::vector<int64_t> front;
    for (int64_t i = 0; i < sampled.rows; ++i) for (int64_t j = 0; j < sampled.columns; ++j) {
        if (part[size_t(i * sampled.columns + j)] != part[size_t(largest)]) continue;
        const int64_t c = (origin + j * stride - from) / stride;
        if (i >= keep.rows || c < 0 || c >= keep.columns) continue;
        to[size_t(i * keep.columns + c)] = 0; front.push_back(i * keep.columns + c);
    }
    const auto placed = [&](int64_t i, int64_t c) { return on.valid[size_t(i * stride * on.grid.columns + from + c * stride)] != 0; };
    for (size_t q = 0; q < front.size(); ++q) {
        const int64_t n = front[q], i = n / keep.columns, c = n % keep.columns;
        const float next = to[size_t(n)] + float(stride);
        for (const auto& d : seamSteps4) {
            const int64_t a = i + d[0], b = c + d[1];
            if (a < 0 || a >= keep.rows || b < 0 || b >= keep.columns || !(next < to[size_t(a * keep.columns + b)]) || !placed(a, b)) continue;
            to[size_t(a * keep.columns + b)] = next; front.push_back(a * keep.columns + b);
        }
    }
    return to;
}

// The share from `out.apart`: a seam line, its width, and what is cut for it (`out.cut`; -3 in `out.apart` then).
// The first surface is taken on the line's one side, the second on its other. Across the line the two are blended
// in a band: the share is a smooth step by a sample's distance to the line over the line's half width there; nothing
// beyond the band on the first surface's side, all beyond it on the second's.
// The line, its half widths and its ends are those that cost least together:
// - a unit of the line's length: SeamGround::band (the slope the band adds: less the wider it is and the nearer the
//   surfaces are in it; the band is across the line, on samples placed in both with the margin to anything else);
// - a change of direction and a change of the width along the line (seamTurn, seamWiden);
// - at each end what is cut: beyond its end the line goes on straight as a cut as wide as the band (with the
//   margin) while both surfaces have points there, and one sample at least where anything is; a unit of its length
//   costs a band of half width seamCutHalf at the median distance (seamSideCut times that toward a side). And what
//   the end leaves on the wrong side: the border of the samples placed in both has a part where the first surface
//   goes on alone and one where the second does; the line starts between the two at one side and ends between them
//   at the other, or pays seamSideCut for every border sample of the one kind in the other's part.
// Found by a search (Dijkstra) over (sample, direction, half width) on every seamPace-th sample, 16 directions and
// seamHalves, a step turning by one direction and changing the width to the next value at most, its cost taken at
// every sample along it; then the points of that route are moved and their widths changed by a descent on the same
// cost (with the line's bending for the turns), the ends staying where the search put them; then the ends are
// taken back while their band is worse than the line's usual one (seamCutWorse), the cut going on straight from there.
// After the line: of two neighbouring samples that are one surface's and the other's without a blend, one is cut. A
// cut that does not reach an end of the surfaces (seamTightInside) is an error (not with `holes`), as is no line at all.
inline void seamShare(SeamGrid grid, SeamOutcome& out, bool holes = false)
{
    const int64_t R = grid.rows, C = grid.columns, N = R * C, W = seamHalvesCount;
    auto& apart = out.apart;
    std::vector<double> both;
    for (const double e : apart) if (e >= 0) both.push_back(e);
    double floor = 1;
    if (!both.empty()) { std::nth_element(both.begin(), both.begin() + ptrdiff_t(both.size() / 2), both.end()); floor = std::max(both[both.size() / 2], 1e-3); }
    const std::vector<float> clear = seamClear(R, C, apart.data());
    const SeamGround ground{R, C, apart.data(), floor * floor, clear.data()};
    const double never = std::numeric_limits<double>::infinity();
    // A cut's measure: what a band costs on the average shared sample (apart^2 + floor^2), so that a cut weighs
    // against the bands there are, outliers included, not against the best ground. Turns and width changes are
    // measured on the median distance (`usual`).
    double ground2 = ground.floor2;
    for (const double e : both) ground2 += e * e / double(std::max<size_t>(1, both.size()));
    const double usual = 2 * ground.floor2 * .6 / double(seamUsualHalf), cutting = ground2 * .6 / double(seamCutHalf);
    const auto fail = [&](const std::string& what, int64_t row) {
        out.share.assign(size_t(N), 0.); out.cut.assign(size_t(N), 0);
        throw std::runtime_error(what + " (. neither surface, # cut, a first alone, b second alone, x an end of each, 0 the first's, 1 the second's, ~ blended):" + seamDrawn(grid, out, row - 8, row + 8));
    };
    // Per sample, line direction (two opposite ones are one) and half width: what a unit of the line's length costs
    // (never: no room), and whether the first (1) and the second surface (2) have points across the band and its
    // margin.
    std::vector<float> costs(size_t(N * 8 * W), std::numeric_limits<float>::infinity());
    std::vector<uint8_t> points(size_t(N * 8 * W), 0);
    double normal[8][2], length[16];
    for (int t = 0; t < 16; ++t) length[t] = std::hypot(double(seamWays[t][0]), double(seamWays[t][1]));
    for (int o = 0; o < 8; ++o) { normal[o][0] = -double(seamWays[o][1]) / length[o]; normal[o][1] = double(seamWays[o][0]) / length[o]; }
    for (int64_t n = 0; n < N; ++n) for (int o = 0; o < 8; ++o) {
        SeamGround::Across a;
        ground.across(double(n / C), double(n % C), normal[o][0], normal[o][1], seamWidest + seamMargin, a);
        for (int64_t w = 0; w < W; ++w) {
            const int64_t h = seamHalves[w];
            points[size_t((n * 8 + o) * W + w)] = uint8_t((a.first[h + seamMargin] > 0) | ((a.second[h + seamMargin] > 0) << 1));
            if (apart[size_t(n)] >= 0 && clear[size_t(n)] >= float(h + seamMargin)) costs[size_t((n * 8 + o) * W + w)] = float(a.sum[h] / a.both[h] * .6 / double(h));
        }
    }
    // The border of the samples placed in both (of the largest part of them that hangs together), once around: from
    // its top left sample along the top, down the far side, back along the bottom and up the near side.
    const auto& around = seamAround;
    std::vector<int32_t> part;
    const int64_t start = seamLargestPart(grid, apart.data(), part);
    if (start < 0) fail("the two surfaces share no sample", 0);
    const auto inside = [&](int64_t i, int64_t j) { return i >= 0 && i < R && j >= 0 && j < C && part[size_t(i * C + j)] == part[size_t(start)]; };
    std::vector<int64_t> border{start};
    for (int64_t at = start, back = 0, turns = 0; turns < 8 * N; ++turns) {
        int found = -1;
        for (int k = 1; k <= 8 && found < 0; ++k) if (inside(at / C + around[(back + k) % 8][0], at % C + around[(back + k) % 8][1])) found = int((back + k) % 8);
        if (found < 0) break;
        const int64_t before[2] = {at / C + around[(found + 7) % 8][0], at % C + around[(found + 7) % 8][1]};
        at = (at / C + around[found][0]) * C + at % C + around[found][1];
        for (int k = 0; k < 8; ++k) if (at / C + around[k][0] == before[0] && at % C + around[k][1] == before[1]) back = k;
        if (at == start && back == 0) break;
        border.push_back(at);
    }
    // A border sample's kind: 1 the first surface goes on alone next to it, 2 the second, 3 both.
    const int64_t B = int64_t(border.size());
    std::vector<uint8_t> kind(static_cast<size_t>(B), 0);
    for (int64_t q = 0; q < B; ++q) for (const auto& d : around) {
        const int what = ground.at(border[size_t(q)] / C + d[0], border[size_t(q)] % C + d[1]);
        kind[size_t(q)] |= uint8_t(what == 2 ? 1 : what == 3 ? 2 : 0);
    }
    {   // Counted from the middle of the first surface's part: the border sample of its kind farthest from the second's.
        std::vector<int64_t> far(size_t(B), B);
        for (int pass = 0; pass < 2; ++pass) for (int64_t k = 0, run = B; k < 2 * B; ++k) {
            const int64_t q = pass ? (2 * B - 1 - k) % B : k % B;
            run = kind[size_t(q)] & 2 ? 0 : std::min(B, run + 1);
            far[size_t(q)] = std::min(far[size_t(q)], run);
        }
        int64_t origin = 0, most = -1;
        for (int64_t q = 0; q < B; ++q) if ((kind[size_t(q)] & 1) && far[size_t(q)] > most) { most = far[size_t(q)]; origin = q; }
        std::rotate(border.begin(), border.begin() + ptrdiff_t(origin), border.end());
        std::rotate(kind.begin(), kind.begin() + ptrdiff_t(origin), kind.end());
    }
    // What an end at a border sample leaves on the wrong side, as the line's start and as its end, and every
    // sample's nearest border sample.
    std::vector<double> starts(static_cast<size_t>(B)), stops(static_cast<size_t>(B));
    std::vector<int32_t> nearby(size_t(N), -1);
    {
        int64_t firsts = 0, seconds = 0, first = 0, second = 0;
        for (int64_t q = 0; q < B; ++q) { firsts += kind[size_t(q)] & 1; seconds += (kind[size_t(q)] >> 1) & 1; }
        std::vector<int64_t> front;
        for (int64_t q = 0; q < B; ++q) {
            first += kind[size_t(q)] & 1; second += (kind[size_t(q)] >> 1) & 1;
            starts[size_t(q)] = cutting * seamSideCut * double(second + firsts - first); stops[size_t(q)] = cutting * seamSideCut * double(first - firsts + seconds - second + firsts);
            if (nearby[size_t(border[size_t(q)])] < 0) { nearby[size_t(border[size_t(q)])] = int32_t(q); front.push_back(border[size_t(q)]); }
        }
        for (size_t k = 0; k < front.size(); ++k) for (const auto& d : around) {
            const int64_t i = front[k] / C + d[0], j = front[k] % C + d[1];
            if (i < 0 || i >= R || j < 0 || j >= C || nearby[size_t(i * C + j)] >= 0) continue;
            nearby[size_t(i * C + j)] = nearby[size_t(front[k])]; front.push_back(i * C + j);
        }
    }
    // Per sample, direction and half width: how many of the direction's shortest whole steps on from it both
    // surfaces have points across the band (what a cut from an end before it goes through).
    int ahead[16][2];
    for (int t = 0; t < 16; ++t) { const int most = std::max(std::abs(seamWays[t][0]), std::abs(seamWays[t][1])), least = std::min(std::abs(seamWays[t][0]), std::abs(seamWays[t][1])); const int by = least == 1 ? 1 : most; ahead[t][0] = seamWays[t][0] / by; ahead[t][1] = seamWays[t][1] / by; }
    std::vector<uint16_t> runs(size_t(N * 16 * W), 0);
    for (int t = 0; t < 16; ++t) for (int64_t k = 0; k < N; ++k) {
        const int64_t n = ahead[t][0] > 0 || (!ahead[t][0] && ahead[t][1] > 0) ? N - 1 - k : k, i = n / C + ahead[t][0], j = n % C + ahead[t][1];
        for (int64_t w = 0; w < W; ++w) if (points[size_t((n * 8 + t % 8) * W + w)] == 3)
            runs[size_t((n * 16 + t) * W + w)] = uint16_t(std::min<int64_t>(65535, 1 + (i >= 0 && i < R && j >= 0 && j < C ? int64_t(runs[size_t(((i * C + j) * 16 + t) * W + w)]) : 0)));
    }
    // What an end of the line at sample n costs, the line going on in direction t beyond it: the cut, and what it
    // leaves on the wrong side (`as`: 0 the line's start, 1 its end).
    const auto ending = [&](int64_t n, int t, int64_t w, int as) {
        int64_t i = n / C + ahead[t][0], j = n % C + ahead[t][1], steps = 0;
        if (i >= 0 && i < R && j >= 0 && j < C && points[size_t(((i * C + j) * 8 + t % 8) * W + w)]) {
            steps = 1;
            const int64_t i1 = i + ahead[t][0], j1 = j + ahead[t][1];
            if (i1 >= 0 && i1 < R && j1 >= 0 && j1 < C) steps += runs[size_t(((i1 * C + j1) * 16 + t) * W + w)];
        }
        i = std::clamp<int64_t>(n / C + (steps + 1) * ahead[t][0], 0, R - 1); j = std::clamp<int64_t>(n % C + (steps + 1) * ahead[t][1], 0, C - 1);
        const int32_t q = nearby[size_t(i * C + j)];
        return cutting * double(steps) * std::hypot(double(ahead[t][0]), double(ahead[t][1])) * (std::abs(ahead[t][0]) < std::abs(ahead[t][1]) ? seamSideCut : 1.) + (as ? stops : starts)[size_t(q)];
    };
    // The search. A state: ((lattice row, lattice column), direction, width).
    struct Point { double row, column, half; };
    std::vector<Point> line;
    {
        const int64_t LR = (R - 1) / seamPace + 1, LC = (C - 1) / seamPace + 1, S = LR * LC * 16 * W;
        std::vector<double> total(size_t(S), never);
        std::vector<int32_t> came(size_t(S), -1);
        std::priority_queue<std::pair<double, int32_t>, std::vector<std::pair<double, int32_t>>, std::greater<>> queue;
        for (int64_t s = 0; s < S; ++s) {
            const int64_t w = s % W, n = (s / W / 16 / LC) * seamPace * C + (s / W / 16 % LC) * seamPace; const int t = int(s / W % 16);
            if (!(costs[size_t((n * 8 + t % 8) * W + w)] < never)) continue;
            total[size_t(s)] = ending(n, (t + 8) % 16, w, 0); queue.push({total[size_t(s)], int32_t(s)});
        }
        double least = never; int32_t last = -1;
        while (!queue.empty()) {
            const auto [sum, s] = queue.top(); queue.pop();
            if (sum > total[size_t(s)]) continue;
            if (!(sum < least)) break;
            const int64_t w = s % W, li = s / W / 16 / LC, lj = s / W / 16 % LC, n = li * seamPace * C + lj * seamPace; const int t = int(s / W % 16);
            if (const double all = sum + ending(n, t, w, 1); all < least) { least = all; last = s; }
            for (int turn = -1; turn <= 1; ++turn) {
                const int to = (t + turn + 16) % 16;
                const int64_t i = li + seamWays[to][0], j = lj + seamWays[to][1];
                if (i < 0 || i >= LR || j < 0 || j >= LC) continue;
                // The step's samples: 2 seamPace of them, half a direction apart.
                double halves[3][2]; bool fits[3] = {true, true, true};
                for (int widen = -1; widen <= 1; ++widen) {
                    halves[widen + 1][0] = halves[widen + 1][1] = 0;
                    const int64_t v = w + widen;
                    if (v < 0 || v >= W) { fits[widen + 1] = false; continue; }
                    for (int64_t m = 1; m <= 2 * seamPace; ++m) {
                        const int64_t at = int64_t(std::floor(double(n / C) + .5 * double(m * seamWays[to][0]) + .5)) * C + int64_t(std::floor(double(n % C) + .5 * double(m * seamWays[to][1]) + .5));
                        halves[widen + 1][m > seamPace] += double(costs[size_t((at * 8 + to % 8) * W + v)]) * .5 * length[to];
                    }
                }
                // A turn's fan: the band drawn around the corner beyond both cross-sections, a sector of the turn's angle
                // and the half width (seamFan), at the cross-section's mean there.
                const double fan = turn ? seamFan(double(costs[size_t((n * 8 + to % 8) * W + w)]), double(seamHalves[w])) : 0.;
                for (int widen = -1; widen <= 1; ++widen) {
                    if (!fits[widen + 1]) continue;
                    const double step = sum + halves[1][0] + halves[widen + 1][1] + fan + (turn ? seamTurn * usual : 0.) + (widen ? seamWiden * usual : 0.);
                    const int64_t next = ((i * LC + j) * 16 + to) * W + w + widen;
                    if (step < total[size_t(next)]) { total[size_t(next)] = step; came[size_t(next)] = s; queue.push({step, int32_t(next)}); }
                }
            }
        }
        if (last < 0) fail("no seam line fits the samples the two surfaces share", R / 2);
        for (int32_t s = last; s >= 0; s = came[size_t(s)]) line.push_back({double(s / W / 16 / LC * seamPace), double(s / W / 16 % LC * seamPace), double(seamHalves[s % W])});
        std::reverse(line.begin(), line.end());
        // A start or an end alone has its direction from the state: keep a second point one step back so that the
        // line has a direction there.
        if (line.size() == 1) { const int t = int(last / W % 16); line.insert(line.begin(), {line[0].row - double(seamPace * seamWays[t][0]), line[0].column - double(seamPace * seamWays[t][1]), line[0].half}); }
        out.cost[0] = least;
    }
    // The band as it is blended: the line as points half a sample apart (`Dense`: each the middle of a half-sample
    // part of a piece, `from` to `to` along it), each with the half width used there: the line's own, as far as the
    // place has room for it (SeamGround::band), and changing along the line by at most seamWidthSlope a sample
    // (lowered where it would change faster). The cost, the ends taken back and the share all take this one band.
    struct Dense { double row, column, tr, tc, half, length; int64_t piece; double from, to; };
    const auto denseOf = [&](const std::vector<Point>& of, int64_t from, int64_t to) {
        std::vector<Dense> out;
        for (int64_t k = std::max<int64_t>(0, from); k < std::min<int64_t>(int64_t(of.size()) - 1, to); ++k) {
            const Point& a = of[size_t(k)]; const Point& b = of[size_t(k + 1)];
            const double dr = b.row - a.row, dc = b.column - a.column, far = std::hypot(dr, dc);
            if (!(far > 1e-9)) continue;
            const int64_t steps = std::max<int64_t>(1, int64_t(std::ceil(2 * far)));
            for (int64_t m = 0; m < steps; ++m) {
                const double at = (double(m) + .5) / double(steps);
                Dense d{a.row + at * dr, a.column + at * dc, dr / far, dc / far, 0, far / double(steps), k, double(m) / double(steps), double(m + 1) / double(steps)};
                ground.band(d.row, d.column, -d.tc, d.tr, a.half + at * (b.half - a.half), &d.half);
                out.push_back(d);
            }
        }
        const auto apartAlong = [&](size_t m) { return std::hypot(out[m].row - out[m - 1].row, out[m].column - out[m - 1].column); };
        for (size_t m = 1; m < out.size(); ++m) out[m].half = std::min(out[m].half, out[m - 1].half + seamWidthSlope * apartAlong(m));
        for (size_t m = out.size(); m-- > 1;) out[m - 1].half = std::min(out[m - 1].half, out[m].half + seamWidthSlope * apartAlong(m));
        return out;
    };
    // The descent on the points between the ends and on their half widths (the ends keep their place and their half
    // width: the cuts beyond them are as the search priced them).
    int64_t P = int64_t(line.size());
    const auto bend = [&](const std::vector<Point>& of, int64_t k) {
        if (k < 1 || k + 1 >= P) return 0.;
        const double r = of[size_t(k - 1)].row - 2 * of[size_t(k)].row + of[size_t(k + 1)].row, c = of[size_t(k - 1)].column - 2 * of[size_t(k)].column + of[size_t(k + 1)].column;
        const double before = std::hypot(of[size_t(k)].row - of[size_t(k - 1)].row, of[size_t(k)].column - of[size_t(k - 1)].column), after = std::hypot(of[size_t(k + 1)].row - of[size_t(k)].row, of[size_t(k + 1)].column - of[size_t(k)].column);
        return usual * seamTurn / 16 * (r * r + c * c) + usual * (after - before) * (after - before);
    };
    // The band drawn around corner k beyond both pieces' cross-sections (the samples nearer the corner than its half
    // width h, past the first piece's end and before the second's start): each sample as a cross-section counts it,
    // (apart^2 + floor^2) * 0.3 / h^2 (a piece's cross-sections give each sample of its band that), and one that is
    // not placed in both as a band without room does.
    const auto corner = [&](const std::vector<Point>& of, int64_t k, double h) {
        if (k < 1 || k + 1 >= P) return 0.;
        const Point& a = of[size_t(k - 1)]; const Point& v = of[size_t(k)]; const Point& b = of[size_t(k + 1)];
        const double l0 = std::hypot(v.row - a.row, v.column - a.column), l1 = std::hypot(b.row - v.row, b.column - v.column);
        if (!(l0 > 1e-9) || !(l1 > 1e-9) || !(h > 0)) return 0.;
        const double r0 = (v.row - a.row) / l0, c0 = (v.column - a.column) / l0, r1 = (b.row - v.row) / l1, c1 = (b.column - v.column) / l1;
        double sum = 0;
        for (int64_t i = int64_t(std::floor(v.row - h)); i <= int64_t(std::ceil(v.row + h)); ++i)
            for (int64_t j = int64_t(std::floor(v.column - h)); j <= int64_t(std::ceil(v.column + h)); ++j) {
                const double dr = double(i) - v.row, dc = double(j) - v.column;
                if (dr * dr + dc * dc >= h * h || dr * r0 + dc * c0 <= 0 || dr * r1 + dc * c1 >= 0) continue;
                const int what = ground.at(i, j);
                const double e = what == 1 ? apart[size_t(i * C + j)] : 0.;
                sum += (what == 1 ? e * e + ground.floor2 : 100 * ground.floor2) * .3 / (h * h);
            }
        return sum;
    };
    // The pieces `a` to `b` (before) widened by `ahead` samples of the line on both sides (within P - 1 pieces).
    const auto widened = [&](const std::vector<Point>& of, int64_t a, int64_t b, double ahead) {
        a = std::max<int64_t>(0, a); b = std::min(P - 1, b);
        for (double l = 0; a > 0 && l < ahead; --a) l += std::hypot(of[size_t(a)].row - of[size_t(a - 1)].row, of[size_t(a)].column - of[size_t(a - 1)].column);
        for (double l = 0; b < P - 1 && l < ahead; ++b) l += std::hypot(of[size_t(b + 1)].row - of[size_t(b)].row, of[size_t(b + 1)].column - of[size_t(b)].column);
        return std::array<int64_t, 2>{a, b};
    };
    // What pieces `a` to `b` (before) cost: their band as blended (its half widths from `ahead` samples of the line
    // more on both sides, as far as the slope limit carries a change), per unit of length (SeamGround::band), their
    // corners' fans at the half width there, and their change of the line's own half width.
    const auto cost = [&](const std::vector<Point>& of, int64_t a, int64_t b, double ahead) {
        const auto [lo, hi] = widened(of, a, b, ahead);
        const std::vector<Dense> d = denseOf(of, lo, hi);
        double sum = 0;
        for (size_t m = 0; m < d.size(); ++m) {
            if (d[m].piece < a || d[m].piece >= b) continue;
            sum += ground.band(d[m].row, d[m].column, -d[m].tc, d[m].tr, d[m].half) * d[m].length;
            if (m > 0 && d[m - 1].piece + 1 == d[m].piece && d[m - 1].piece >= a) sum += corner(of, d[m].piece, std::min(d[m - 1].half, d[m].half));
        }
        for (int64_t k = std::max<int64_t>(0, a); k < std::min(P - 1, b); ++k)
            sum += seamWiden * usual * 6.25 * std::pow((of[size_t(k + 1)].half - of[size_t(k)].half) / (.5 * (of[size_t(k)].half + of[size_t(k + 1)].half)), 2);
        return sum;
    };
    // The points of the band of the two pieces at point k without room for it (a half width under 1).
    const auto roomless = [&](const std::vector<Point>& of, int64_t k) {
        int64_t count = 0;
        for (const Dense& d : denseOf(of, k - 1, k + 1)) count += !(d.half >= 1);
        return count;
    };
    const auto near = [&](const std::vector<Point>& of, int64_t k, double ahead) {
        double sum = 0;
        for (int64_t m = std::max<int64_t>(0, k - 1); m <= std::min(P - 1, k + 1); ++m) sum += bend(of, m);
        const auto [a, b] = widened(of, k - 1, k + 1, ahead);
        return sum + cost(of, a, b, ahead);
    };
    const auto whole = [&](const std::vector<Point>& of) {
        double sum = 0;
        for (int64_t k = 0; k < P; ++k) sum += bend(of, k);
        return sum + cost(of, 0, P - 1, 0);
    };
    {
        std::vector<Point> at = line, best = line;
        std::vector<double> slope(size_t(3 * P)), mean(size_t(3 * P), 0.), spread(size_t(3 * P), 0.);
        const double started = whole(line);
        double least = started;
        for (int step = 1; step <= 120; ++step) {
            // How far along the line a change of a point's band can carry (the slope limit from the widest).
            double widest = 0;
            for (const Point& p : at) widest = std::max(widest, p.half);
            const double ahead = (widest + 1) / seamWidthSlope + 1;
            for (int64_t k = 0; k < P; ++k) for (int x = 0; x < 3; ++x) {
                slope[size_t(3 * k + x)] = 0;
                if (k == 0 || k == P - 1) continue;
                Point& p = at[size_t(k)];
                double& value = x == 0 ? p.row : x == 1 ? p.column : p.half;
                const double kept = value;
                value = kept + 1; const double up = near(at, k, ahead);
                value = kept - 1; const double down = near(at, k, ahead);
                value = kept;
                slope[size_t(3 * k + x)] = .5 * (up - down);
            }
            for (int64_t k = 0; k < P; ++k) {
                // A move that leaves more of the band of the point's pieces without room (a half width under 1 there:
                // no band, the two surfaces' samples meeting unblended) is not taken: such a line is no seam.
                const Point kept = at[size_t(k)];
                const int64_t before = k > 0 && k + 1 < P ? roomless(at, k) : 0;
                for (int x = 0; x < 3; ++x) {
                    const size_t u = size_t(3 * k + x);
                    mean[u] = .9 * mean[u] + .1 * slope[u]; spread[u] = .999 * spread[u] + .001 * slope[u] * slope[u];
                    const double move = .25 * (mean[u] / (1 - std::pow(.9, step))) / (std::sqrt(spread[u] / (1 - std::pow(.999, step))) + 1e-12 * usual);
                    Point& p = at[size_t(k)];
                    if (x == 0) p.row -= move; else if (x == 1) p.column -= move; else p.half = std::clamp(p.half - 4 * move, 1., double(seamWidest));
                }
                if (k > 0 && k + 1 < P && roomless(at, k) > before) at[size_t(k)] = kept;
            }
            if (step % 10 == 0) if (const double now = whole(at); now < least) { least = now; best = at; }
        }
        line = best;
        out.cost[1] = out.cost[0] - started + least;
    }
    {   // The ends taken back (seamCutWorse), by the band as blended.
        const std::vector<Dense> along = denseOf(line, 0, P - 1);
        if (along.size() > 2) {
            std::vector<double> costs(along.size());
            for (size_t m = 0; m < along.size(); ++m) costs[m] = ground.band(along[m].row, along[m].column, -along[m].tc, along[m].tr, along[m].half);
            std::vector<double> sorted = costs;
            std::nth_element(sorted.begin(), sorted.begin() + ptrdiff_t(sorted.size() / 2), sorted.end());
            const double most = seamCutWorse * sorted[sorted.size() / 2];
            size_t first = 0, last = along.size() - 1;
            while (first < last && costs[first] > most) ++first;
            while (last > first && costs[last] > most) --last;
            if (first > 0 || last + 1 < along.size()) {
                const auto point = [&](int64_t k, double at) { const Point& a = line[size_t(k)]; const Point& b = line[size_t(k + 1)]; return Point{a.row + at * (b.row - a.row), a.column + at * (b.column - a.column), a.half + at * (b.half - a.half)}; };
                std::vector<Point> kept{point(along[first].piece, along[first].from)};
                for (int64_t k = along[first].piece + 1; k <= along[last].piece; ++k) kept.push_back(line[size_t(k)]);
                kept.push_back(point(along[last].piece, along[last].to));
                line = std::move(kept);
                P = int64_t(line.size());
            }
        }
    }
    // The band as blended; then every sample's side (by the nearest point of the line gone on straight beyond its
    // ends) and, in the band, its distance.
    const std::vector<Dense> dense = denseOf(line, 0, P - 1);
    if (dense.size() < 2) fail("the seam line has no length", int64_t(line[0].row));
    out.line.clear();
    for (const Point& p : line) out.line.insert(out.line.end(), {p.row, p.column, p.half});
    std::vector<uint8_t> second(size_t(N), 0);
    {
        // The line's pieces and, beyond its ends, straight on to past the samples.
        std::vector<Dense> ends{dense.front(), dense.back()};
        for (int64_t n = 0; n < N; ++n) {
            const double row = double(n / C), column = double(n % C);
            double least = never, side = 0, nearAlong = 0;
            int64_t nearPiece = -1;
            const auto piece = [&](double r0, double c0, double r1, double c1, int64_t k) {
                const double dr = r1 - r0, dc = c1 - c0, along = std::clamp(((row - r0) * dr + (column - c0) * dc) / (dr * dr + dc * dc), 0., 1.);
                const double away = std::hypot(row - r0 - along * dr, column - c0 - along * dc);
                if (away < least) { least = away; side = dr * (column - c0) - dc * (row - r0); nearPiece = k; nearAlong = along; }
            };
            for (int64_t k = 0; k + 1 < P; ++k) piece(line[size_t(k)].row, line[size_t(k)].column, line[size_t(k + 1)].row, line[size_t(k + 1)].column, k);
            const double far = double(R + C);
            piece(ends[0].row - far * ends[0].tr, ends[0].column - far * ends[0].tc, ends[0].row, ends[0].column, -1);
            piece(ends[1].row, ends[1].column, ends[1].row + far * ends[1].tr, ends[1].column + far * ends[1].tc, -1);
            // Nearest to a corner of the line (a point two of its pieces share): the corner's side, by the sum of the
            // two pieces' unit normals. One piece's side alone splits what lies beyond a sharp corner in two, and the
            // half on its wrong side would be a finger of the other surface's samples out from the corner.
            if (const int64_t v = nearPiece < 0 ? -1 : nearAlong <= 0 ? nearPiece : nearAlong >= 1 ? nearPiece + 1 : -1; v > 0 && v + 1 < P) {
                const Point& a = line[size_t(v - 1)]; const Point& b = line[size_t(v)]; const Point& c = line[size_t(v + 1)];
                const double l0 = std::hypot(b.row - a.row, b.column - a.column), l1 = std::hypot(c.row - b.row, c.column - b.column);
                if (l0 > 1e-9 && l1 > 1e-9) {
                    const double nr = -(b.column - a.column) / l0 - (c.column - b.column) / l1, nc = (b.row - a.row) / l0 + (c.row - b.row) / l1;
                    if (std::hypot(nr, nc) > 1e-9) side = nr * (row - b.row) + nc * (column - b.column);
                }
            }
            second[size_t(n)] = side >= 0;
        }
    }
    const auto step = [](double t) { t = std::clamp(t, 0., 1.); return t * t * (3 - 2 * t); };
    std::vector<float> away(size_t(N), std::numeric_limits<float>::infinity()), half(size_t(N), 0.f);
    // A sample is of its nearest point of the line: in the band where it is nearer than that point's half width (as
    // the cost has the band: across the line at every point, not around the wider points beside it).
    double widest = 0;
    for (const Dense& d : dense) widest = std::max(widest, d.half);
    for (size_t k = 0; k < dense.size(); ++k) {
        const Dense& d = dense[k];
        const int64_t reach = int64_t(widest) + 2;
        for (int64_t i = std::max<int64_t>(0, int64_t(d.row) - reach); i <= std::min(R - 1, int64_t(d.row) + reach + 1); ++i)
            for (int64_t j = std::max<int64_t>(0, int64_t(d.column) - reach); j <= std::min(C - 1, int64_t(d.column) + reach + 1); ++j) {
                const double far = std::hypot(double(i) - d.row, double(j) - d.column);
                // The band ends at the line's ends, straight across: beside each end (within the band's reach of it),
                // not behind the end's whole plane, which the line itself may come back to elsewhere.
                const auto beyond = [&](const Dense& end, double way) {
                    return std::hypot(double(i) - end.row, double(j) - end.column) <= double(reach) + 1 &&
                           way * ((double(i) - end.row) * end.tr + (double(j) - end.column) * end.tc) > .25;
                };
                if (beyond(dense.front(), -1) || beyond(dense.back(), 1)) continue;
                if (far < double(away[size_t(i * C + j)])) { away[size_t(i * C + j)] = float(far); half[size_t(i * C + j)] = float(d.half); }
            }
    }
    out.share.assign(size_t(N), 0.); out.cut.assign(size_t(N), 0);
    for (int64_t n = 0; n < N; ++n) if (!(half[size_t(n)] >= 1) || !(away[size_t(n)] < half[size_t(n)])) half[size_t(n)] = 0;
    for (int64_t n = 0; n < N; ++n)
        out.share[size_t(n)] = half[size_t(n)] > 0 ? step(.5 * ((second[size_t(n)] ? 1. : -1.) * double(away[size_t(n)]) / double(half[size_t(n)]) + 1)) : second[size_t(n)] ? 1. : 0.;
    // The cuts beyond the two ends: as wide as the band there with the margin, one sample on at least where
    // anything is, and on while both surfaces have points across.
    for (int end = 0; end < 2; ++end) {
        const Dense& d = end ? dense.back() : dense.front();
        const double way = end ? 1 : -1, wide = d.half + double(seamMargin);
        for (int64_t k = 1; k < R + C; ++k) {
            std::vector<int64_t> across;
            bool first = false, here = false, other = false;
            for (double on = double(k); on < double(k) + .75; on += .5) for (double x = -wide; x <= wide; x += .5) {
                const int64_t i = int64_t(std::floor(d.row + way * on * d.tr - x * d.tc + .5)), j = int64_t(std::floor(d.column + way * on * d.tc + x * d.tr + .5));
                if (i < 0 || i >= R || j < 0 || j >= C) continue;
                here = true;
                const int what = ground.at(i, j);
                if (!what) continue;
                across.push_back(i * C + j); first = first || what != 3; other = other || what != 2;
            }
            if (!here || (k > 1 && !(first && other))) break;
            for (const int64_t n : across) if (!(half[size_t(n)] > 0)) out.cut[size_t(n)] = 1;
        }
    }
    // Of two neighbours of which the stitched surface takes one from the first surface and the other from the
    // second, or one blended and the other from one surface alone (seamOwner): the one only one surface has, else
    // the second's.
    const auto owner = [&](int64_t n) { return out.cut[size_t(n)] ? 0 : seamOwner(out, size_t(n)); };
    for (int64_t n = 0; n < N; ++n) for (int k = 4; k < 8; ++k) {
        const int64_t i = n / C + around[k][0], j = n % C + around[k][1], m = i * C + j;
        if (i < 0 || i >= R || j < 0 || j >= C) continue;
        const int a = owner(n), b = owner(m);
        if (!a || !b || a == b || (a == 3 && apart[size_t(m)] >= 0) || (b == 3 && apart[size_t(n)] >= 0)) continue;
        out.cut[size_t(!(apart[size_t(n)] >= 0) ? n : !(apart[size_t(m)] >= 0) ? m : a == 2 ? n : m)] = 1;
    }
    std::vector<int64_t> cut;
    for (int64_t n = 0; n < N; ++n) if (out.cut[size_t(n)]) cut.push_back(n);
    if (const std::vector<int64_t> within = seamTightInside(grid, out, cut); !holes && !within.empty())
        throw std::runtime_error("the seam line cuts " + std::to_string(within.size()) + " samples away from the surfaces' ends (a hole); the first at sample row " + std::to_string(within[0] / C) + ", column " + std::to_string(within[0] % C) +
                                 " (. neither surface, # cut, a first alone, b second alone, x an end of each, 0 the first's, 1 the second's, ~ blended):" + seamDrawn(grid, out, within[0] / C - 8, within[0] / C + 8));
    for (const int64_t n : cut) apart[size_t(n)] = -3;
}

}
