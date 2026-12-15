#pragma once
// Stitched sections flattened (stitchWindingSurfaces, geometry/WindingSlab.hpp).
// - The sections' maps put all sections on one flat grid, the frame. A section's map: for the nodes of a grid over its
//   part of the frame (its window) the place (row, column) on the section's own grid; between the nodes linear. It is
//   the section's affine map and a correction, fitted so that
//   - in the band where the stitched surface goes from one section to the next (and only there: elsewhere in the part
//     they share the two surfaces may disagree, and the seam's shift with them) the first one's place moved by the
//     seam's shift is the second one's place at the same point of the frame,
//   - in the middle of the section the map is the affine one,
//   - between neighbouring nodes the section's rows and columns (under its metric) are as long as the frame's.
//   The frame is thus nearly flat, and the sections agree on it where the surface goes from one to the next.
// - The output's map: where on the frame a point of the flat output is: the point itself and a move, fitted so that
//   the output's points (every point, not only the nodes) are a step apart on the stitched surface.
// - Corrections and moves are each a pyramid of grids (geometry/WindingPyramidKernels.hpp), all unknowns of one
//   descent. The corrections' finer grids come into use one by one; the moves' are all in use at once.
// - The stitched surface at a point of the frame (FlatMaps::point): every section read at its own map's place; of
//   the section whose the point is (after the band of the seam before, up to the end of the band of the seam
//   after); in a band, where the two sections' maps are tied, of both by the seam's share.
// - Two points of the output next to each other that are read from different sections, neither a blend of the two,
//   are not joined: the output's map leaves the pair out, and of the two points
//   one is left out of the output, so that no quad of it spans the gap (flatJoined, flatUnjoined).
// Passes over the nodes for a backend (geometry/WindingFieldKernels.hpp: HostBackend, CudaBackend).
#include "geometry/WindingSeamKernels.hpp"

#include <chrono>
#include <functional>
#include <string>

namespace vc::geometry::winding_field {

// A section: its points; its affine map (the place on its grid of a flat point: `back` times the point and
// `backAt`); its metric (rows x rows, rows x columns, columns x columns: the squared flat length of a step along its
// grid); its window (the flat point of its maps' node (0, 0), the flat rows and columns they span). Its seam with the
// next section: the shift at its points from column `origin` on (rows, columns: where on the next the same point of
// the sheet is, less the place itself and `first` columns); per `stride`-th point from `origin` on the next one's
// share of the stitched surface, and how much the two meet there (`meet`: 4 share (1 - share) where the two are less
// than a step apart, else nothing).
struct FlatSection {
    SeamSamples on;
    double back[2][2] = {{1, 0}, {0, 1}}, backAt[2] = {0, 0};
    double metric[3] = {1, 0, 1};
    int64_t low[2] = {0, 0}; SeamGrid window{};
    SeamNodesOf<float> shift{}; int64_t origin = 0, first = 0;
    SeamGrid samples{}; int64_t stride = 1; const float* share = nullptr; const float* meet = nullptr;
    // A value per sample at a place of this section (beyond the samples as at their edge).
    VC_WINDING_FIELD_FN double sampled(const float* of, const double* at) const {
        const double i = fmin(fmax(at[0] / double(stride), 0.), double(samples.rows - 1)), j = fmin(fmax((at[1] - double(origin)) / double(stride), 0.), double(samples.columns - 1));
        const int64_t i0 = i >= double(samples.rows - 1) ? samples.rows - 2 : int64_t(i), j0 = j >= double(samples.columns - 1) ? samples.columns - 2 : int64_t(j);
        const double fi = i - double(i0), fj = j - double(j0);
        const float* w = of + i0 * samples.columns + j0;
        return (1 - fi) * ((1 - fj) * double(w[0]) + fj * double(w[1])) + fi * ((1 - fj) * double(w[samples.columns]) + fj * double(w[samples.columns + 1]));
    }
    // The next section's place of the point of the sheet at a place of this one.
    VC_WINDING_FIELD_FN void next(const double* at, double* to) const {
        double s[2];
        shift.at(at[0], at[1] - double(origin), s);
        to[0] = at[0] + s[0]; to[1] = at[1] - double(first) + s[1];
    }
    // Back: the place whose next is `to`. First the shift taken at the place found so far, a few times (close where
    // the shift changes little with the place); then Newton steps on next(at) = to (the shift turns with the place
    // where the two sections' grids are turned against each other), the shift's slope from the places half a point to
    // either side, each step kept only if it brings next(at) nearer to `to` (where the shift folds there is no such
    // place, and the nearest found stands). Returns how far next(at) is from `to` (points).
    VC_WINDING_FIELD_FN double before(const double* to, double* at) const {
        double s[2] = {0, 0};
        for (int pass = 0; pass < 5; ++pass) {
            at[0] = to[0] - s[0]; at[1] = to[1] + double(first) - s[1];
            if (pass < 4) shift.at(at[0], at[1] - double(origin), s);
        }
        double here[2];
        next(at, here);
        double off[2] = {here[0] - to[0], here[1] - to[1]}, far = off[0] * off[0] + off[1] * off[1];
        for (int pass = 0; pass < 8 && far > 1e-18; ++pass) {
            double lie[2][2];
            for (int axis = 0; axis < 2; ++axis) {
                double high[2] = {at[0], at[1]}, low[2] = {at[0], at[1]}, above[2], below[2];
                high[axis] += .5; low[axis] -= .5;
                next(high, above); next(low, below);
                lie[0][axis] = above[0] - below[0]; lie[1][axis] = above[1] - below[1];
            }
            const double det = lie[0][0] * lie[1][1] - lie[0][1] * lie[1][0];
            if (!(fabs(det) > 1e-9)) break;
            const double tried[2] = {at[0] - (lie[1][1] * off[0] - lie[0][1] * off[1]) / det, at[1] - (lie[0][0] * off[1] - lie[1][0] * off[0]) / det};
            next(tried, here);
            const double now[2] = {here[0] - to[0], here[1] - to[1]}, nearer = now[0] * now[0] + now[1] * now[1];
            if (!(nearer < far)) break;
            at[0] = tried[0]; at[1] = tried[1]; off[0] = now[0]; off[1] = now[1]; far = nearer;
        }
        return sqrt(far);
    }
    // Whether the samples around a place of this section are all ones at which the two sections' maps are tied.
    VC_WINDING_FIELD_FN bool tied(const double* at) const {
        const double i = fmin(fmax(at[0] / double(stride), 0.), double(samples.rows - 1)), j = fmin(fmax((at[1] - double(origin)) / double(stride), 0.), double(samples.columns - 1));
        const int64_t i0 = i >= double(samples.rows - 1) ? samples.rows - 2 : int64_t(i), j0 = j >= double(samples.columns - 1) ? samples.columns - 2 : int64_t(j);
        const float* w = meet + i0 * samples.columns + j0;
        return w[0] > 0 && w[1] > 0 && w[samples.columns] > 0 && w[samples.columns + 1] > 0;
    }
};

// What a point of the stitched surface is read from, as a number from 1 on (0: no point): of section k alone 1 + 2k,
// of k and k + 1 in their seam's band 2 + 2k (over 254 again from 1: only neighbours are compared). Joined: two
// points with a section in common.
VC_WINDING_FIELD_FN bool flatJoined(uint8_t a, uint8_t b) {
    if (!a || !b) return false;
    int apart = a > b ? a - b : b - a;
    if (apart > 127) apart = 254 - apart;
    return apart <= 1 || (apart == 2 && !(a & 1));
}

// All sections' maps on one level: the corrections at its nodes (`spacing` flat points apart). `tie`: the weight of
// the seams' and the pins' energy against the lengths'.
struct FlatMaps {
    const FlatSection* sections; const FlatPart* parts; int64_t count; const double* places; double spacing, tie;
    VC_WINDING_FIELD_FN void affine(const FlatSection& s, const double* flat, double* uv) const {
        for (int x = 0; x < 2; ++x) uv[x] = s.back[x][0] * flat[0] + s.back[x][1] * flat[1] + s.backAt[x];
    }
    // Section k's place at its node (r, c), and the node's flat point.
    VC_WINDING_FIELD_FN void node(int64_t k, int64_t r, int64_t c, double* uv, double* flat) const {
        flat[0] = double(sections[k].low[0]) + double(r) * spacing; flat[1] = double(sections[k].low[1]) + double(c) * spacing;
        affine(sections[k], flat, uv);
        const double* own = places + 2 * (parts[k].first + r * parts[k].grid.columns + c);
        uv[0] += own[0]; uv[1] += own[1];
    }
    // Section k's place at a flat point; false outside its window.
    VC_WINDING_FIELD_FN bool at(int64_t k, const double* flat, double* uv) const {
        const FlattenGrid g = parts[k].grid;
        const double i = (flat[0] - double(sections[k].low[0])) / spacing, j = (flat[1] - double(sections[k].low[1])) / spacing;
        if (!(i >= 0) || !(j >= 0) || i > double(g.rows - 1) || j > double(g.columns - 1)) return false;
        const int64_t r = i >= double(g.rows - 1) ? g.rows - 2 : int64_t(i), c = j >= double(g.columns - 1) ? g.columns - 2 : int64_t(j);
        const double fr = i - double(r), fc = j - double(c);
        const double* own = places + 2 * (parts[k].first + r * g.columns + c);
        affine(sections[k], flat, uv);
        for (int x = 0; x < 2; ++x) uv[x] += (1 - fr) * ((1 - fc) * own[x] + fc * own[2 + x]) + fr * ((1 - fc) * own[2 * g.columns + x] + fc * own[2 * g.columns + 2 + x]);
        return true;
    }
    // The energy of section k's own grid at its node (r, c) (`uv`: its place there): over the nodes next to it along
    // a row, a column or a diagonal, the squared difference of the pair's squared length on the section's grid (under
    // its metric) and on the flat grid, in units of the spacing. Adds `weight` of its slope at the node's place.
    VC_WINDING_FIELD_FN double grid(int64_t k, int64_t r, int64_t c, const double* uv, double weight, double* slope) const {
        const FlattenGrid g = parts[k].grid;
        const double* m = sections[k].metric;
        double total = 0;
        for (int dr = -1; dr <= 1; ++dr) for (int dc = -1; dc <= 1; ++dc) {
            if ((!dr && !dc) || r + dr < 0 || r + dr >= g.rows || c + dc < 0 || c + dc >= g.columns) continue;
            double other[2], flat[2];
            node(k, r + dr, c + dc, other, flat);
            const double du = (uv[0] - other[0]) / spacing, dv = (uv[1] - other[1]) / spacing;
            const double off = m[0] * du * du + 2 * m[1] * du * dv + m[2] * dv * dv - double(dr * dr + dc * dc);
            total += off * off;
            slope[0] += weight * 4 * off * (m[0] * du + m[1] * dv) / spacing; slope[1] += weight * 4 * off * (m[1] * du + m[2] * dv) / spacing;
        }
        return total;
    }
    // The seams' energy at a flat point of section k (`uv`: its place there): in the band of the seam after, how far
    // its place moved by the seam's shift is from the next section's place at that point; in the band of the seam
    // before, how far its place moved back is from the section before's; squared, in units of the spacing, times
    // how much the two meet there. Adds its slope at the place. `told`, of the seam after: the squared distance in
    // grid points times the meeting, and the meeting.
    VC_WINDING_FIELD_FN void meet(int64_t k, const double* flat, const double* uv, double* slope, double* told) const {
        double theirs[2], moved[2];
        if (k + 1 < count) {
            const FlatSection& s = sections[k];
            const double weight = s.sampled(s.meet, uv);
            if (weight > 0 && at(k + 1, flat, theirs)) {
                s.next(uv, moved);
                for (int x = 0; x < 2; ++x) { slope[x] += tie * 2 * weight * (moved[x] - theirs[x]) / (spacing * spacing); told[0] += weight * (moved[x] - theirs[x]) * (moved[x] - theirs[x]); }
                told[1] += weight;
            }
        }
        if (k > 0) {
            const FlatSection& s = sections[k - 1];
            s.before(uv, moved);
            const double weight = s.sampled(s.meet, moved);
            if (weight > 0 && at(k - 1, flat, theirs)) for (int x = 0; x < 2; ++x) slope[x] += tie * 2 * weight * (moved[x] - theirs[x]) / (spacing * spacing);
        }
    }
    // The pin's slope at section k's node at a flat point (`uv`: its place there): in the middle quarter of the
    // window's columns the place is to be the affine map's (most at the middle column), as heavy as the seams.
    VC_WINDING_FIELD_FN void pin(int64_t k, const double* flat, const double* uv, double* slope) const {
        const double weight = 1 - 4 * fabs(2 * (flat[1] - double(sections[k].low[1])) / double(sections[k].window.columns - 1) - 1);
        if (!(weight > 0)) return;
        double plain[2];
        affine(sections[k], flat, plain);
        for (int x = 0; x < 2; ++x) slope[x] += tie * 2 * weight * (uv[x] - plain[x]) / (spacing * spacing);
    }
    // The stitched surface's point at a flat point. Every section is read at its own map's place of the point.
    // - Where the point lies between samples of a seam at all of which the two sections' maps are tied (meet): the
    //   two sections' points by the seam's share; no point if one of the two has none there.
    // - Elsewhere: the point of the section whose the place is (of a seam's two: the one with the larger share); if
    //   it has none there, the other's of the seam after, else the section before's.
    // False where it has none. `source`: what it is read from (flatJoined).
    VC_WINDING_FIELD_FN bool point(const double* flat, double* out, uint8_t* source = nullptr) const {
        int64_t k = 0;
        for (int64_t high = count - 1; k < high;) {
            const int64_t mid = (k + high + 1) / 2;
            if (double(sections[mid].low[1]) <= flat[1]) k = mid; else high = mid - 1;
        }
        double uv[2], theirs[2], p[3], q[3];
        int came = 0;
        for (int step = 0; step < 16; ++step) {
            if (!at(k, flat, uv)) {
                if (flat[1] < double(sections[k].low[1]) && k > 0 && came <= 0) { --k; came = -1; continue; }
                if (flat[1] > double(sections[k].low[1]) && k + 1 < count && came >= 0) { ++k; came = 1; continue; }
                return false;
            }
            double before[2];
            if (k > 0) sections[k - 1].before(uv, before);
            if (k > 0 && came <= 0 && sections[k - 1].sampled(sections[k - 1].share, before) < 1) { --k; came = -1; continue; }
            const double share = k + 1 < count ? sections[k].sampled(sections[k].share, uv) : 0.;
            if (share >= 1 && came >= 0 && k + 1 < count) { ++k; came = 1; continue; }
            const bool both = share > 0 && at(k + 1, flat, theirs);
            const bool tied = both && sections[k].tied(uv);
            const bool inA = sections[k].on.at(uv[0], uv[1], p), inB = both && sections[k + 1].on.at(theirs[0], theirs[1], q);
            int64_t of = k; double mixed = 0;
            if (tied) {
                if (!inA || !inB) return false;
                mixed = share;
                for (int x = 0; x < 3; ++x) out[x] = (1 - share) * p[x] + share * q[x];
            } else {
                const bool second = both && share >= .5;
                if (second ? inB : inA) of = second ? k + 1 : k;
                else if (second ? inA : inB) of = second ? k : k + 1;
                else if (k > 0 && at(k - 1, flat, theirs) && sections[k - 1].on.at(theirs[0], theirs[1], p)) of = k - 1;
                else return false;
                for (int x = 0; x < 3; ++x) out[x] = of == k + 1 ? q[x] : p[x];
            }
            if (source) *source = uint8_t(1 + (2 * of + (mixed > 0 ? 1 : 0)) % 254);
            return true;
        }
        return false;
    }
};

// The slope of the sections' own grids' energy, of the seams' and of the pins' at a level's nodes.
struct FlatSpans {
    FlatMaps maps; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        const int64_t k = flatPart(maps.parts, maps.count, n), local = n - maps.parts[k].first, r = local / maps.parts[k].grid.columns, c = local % maps.parts[k].grid.columns;
        double uv[2], flat[2], told[2] = {0, 0};
        maps.node(k, r, c, uv, flat);
        out[2*n] = out[2*n + 1] = 0;
        maps.grid(k, r, c, uv, 1., out + 2*n);
        maps.meet(k, flat, uv, out + 2*n, told);
        maps.pin(k, flat, uv, out + 2*n);
    }
};
// Node n's part of: the grids' energy (`what` 0), the seams' squared distance times the meeting (1), the meeting (2).
struct FlatSpansEnergy {
    FlatMaps maps; int what;
    VC_WINDING_FIELD_FN double operator()(int64_t n) const {
        const int64_t k = flatPart(maps.parts, maps.count, n), local = n - maps.parts[k].first, r = local / maps.parts[k].grid.columns, c = local % maps.parts[k].grid.columns;
        double uv[2], flat[2], slope[2] = {0, 0}, told[2] = {0, 0};
        maps.node(k, r, c, uv, flat);
        if (!what) return maps.grid(k, r, c, uv, 1., slope);
        maps.meet(k, flat, uv, slope, told);
        return told[what - 1];
    }
};

// The most flat points between the nodes of the finest grids.
constexpr int64_t flatCell = 4;
// The output's map: where on the frame a point of the output is: the point and a move, given at the nodes of a grid
// over the output (`spacing` points apart), between them linear.
struct FlatFrame {
    FlattenGrid grid; const double* moves; double spacing;
    VC_WINDING_FIELD_FN void at(const double* point, double* to) const {
        const double i = fmin(fmax(point[0] / spacing, 0.), double(grid.rows - 1)), j = fmin(fmax(point[1] / spacing, 0.), double(grid.columns - 1));
        const int64_t r = i >= double(grid.rows - 1) ? grid.rows - 2 : int64_t(i), c = j >= double(grid.columns - 1) ? grid.columns - 2 : int64_t(j);
        const double fr = i - double(r), fc = j - double(c);
        const double* m = moves + 2 * (r * grid.columns + c);
        for (int x = 0; x < 2; ++x) to[x] = point[x] + (1 - fr) * ((1 - fc) * m[x] + fc * m[2 + x]) + fr * ((1 - fc) * m[2 * grid.columns + x] + fc * m[2 * grid.columns + 2 + x]);
    }
};
// Of every `cell`-th point of the output (`lattice`: those) with a point of the stitched surface: its row (`axis` 0)
// or column among them (`sign` -1: less that), else more than any.
struct FlatPlaced {
    FlatMaps maps; FlatFrame frame; SeamGrid lattice; int64_t cell; int axis; double sign;
    VC_WINDING_FIELD_FN double operator()(int64_t n) const {
        const double point[2] = {double(n / lattice.columns * cell), double(n % lattice.columns * cell)};
        double flat[2], p[3];
        frame.at(point, flat);
        return maps.point(flat, p) ? sign * double(axis ? n % lattice.columns : n / lattice.columns) : 1e300;
    }
};
// The output's points from `first` on (row by row, of `window` rows and columns of the output from row `low[0]`,
// column `low[1]` on): the stitched surface at them; `valid`: what each is read from (flatJoined), 0 where there is none.
struct FlatRead {
    FlatMaps maps; FlatFrame frame; SeamGrid window; int64_t low[2]; int64_t first; float* xyz; uint8_t* valid;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        const double point[2] = {double(low[0] + (first + n) / window.columns), double(low[1] + (first + n) % window.columns)};
        double flat[2], p[3];
        frame.at(point, flat);
        uint8_t source = 0;
        valid[n] = maps.point(flat, p, &source) ? source : 0;
        for (int k = 0; k < 3; ++k) xyz[3*n + k] = valid[n] ? float(p[k]) : 0.f;
    }
};
// The slope at the nodes of the output's map of the sheet's energy (`xyz`, `valid`: the stitched surface at the
// output's points, `flat` rows and columns): over every pair of points next to each other along a row, a column or a
// diagonal and joined (flatJoined), the squared difference of their squared distance on the surface, in steps, and on
// the output; every pair with a point between the node and its neighbours takes part, and a point moves on the surface as the points beside
// it lie.
struct FlatSurface {
    FlatFrame frame; SeamGrid flat; const float* xyz; const uint8_t* valid; double step; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        constexpr int64_t most = 2 * flatCell + 1;
        const FlattenGrid g = frame.grid;
        const int64_t cell = int64_t(frame.spacing), side = 2 * cell + 1, R = n / g.columns, C = n % g.columns;
        out[2*n] = out[2*n + 1] = 0;
        float x[most * most * 3]; uint8_t placed[most * most];
        for (int64_t a = 0; a < side; ++a) for (int64_t b = 0; b < side; ++b) {
            const int64_t at = a * side + b, r = R * cell + a - cell, c = C * cell + b - cell;
            placed[at] = r >= 0 && r < flat.rows && c >= 0 && c < flat.columns ? valid[r * flat.columns + c] : 0;
            if (placed[at]) for (int i = 0; i < 3; ++i) x[3*at + i] = xyz[3*(r * flat.columns + c) + i];
        }
        double pointSlope[2] = {0, 0};
        const int ways[4][2] = {{0, 1}, {1, 0}, {1, 1}, {1, -1}};
        for (int64_t a = 0; a < side; ++a) for (int64_t b = 0; b < side; ++b) {
            if (!placed[a * side + b]) continue;
            for (int way = 0; way < 4; ++way) {
                const int64_t a2 = a + ways[way][0], b2 = b + ways[way][1];
                if (a2 >= side || b2 < 0 || b2 >= side || !flatJoined(placed[a * side + b], placed[a2 * side + b2])) continue;
                const int64_t ends[2][2] = {{a, b}, {a2, b2}};
                double apart[3], length = 0;
                for (int i = 0; i < 3; ++i) { apart[i] = double(x[3*(a * side + b) + i]) - double(x[3*(a2 * side + b2) + i]); length += apart[i] * apart[i]; }
                const double off = length / (step * step) - double(ways[way][0] * ways[way][0] + ways[way][1] * ways[way][1]);
                for (int end = 0; end < 2; ++end) {
                    const int64_t i = ends[end][0], j = ends[end][1];
                    // How much of the node's move the point takes.
                    const double weight = (1 - fabs(double(i - cell)) / double(cell)) * (1 - fabs(double(j - cell)) / double(cell));
                    if (!(weight > 0)) continue;
                    // The surface along the output's rows and columns at the point: from the points beside it.
                    for (int axis = 0; axis < 2; ++axis) {
                        const int64_t next = axis ? 1 : side, at = i * side + j;
                        const bool after = flatJoined(placed[at], placed[at + next]), before = flatJoined(placed[at], placed[at - next]);
                        if (!after && !before) continue;
                        const int64_t high = after ? at + next : at, low = before ? at - next : at;
                        double along = 0;
                        for (int m = 0; m < 3; ++m) along += apart[m] * (double(x[3*high + m]) - double(x[3*low + m])) / double(after && before ? 2 : 1);
                        pointSlope[axis] += (end ? -1. : 1.) * 4 * off * weight * along / (step * step);
                    }
                }
            }
        }
        // A move on the frame as a move on the output: by how the map lies around the node.
        double lie[2][2];
        for (int axis = 0; axis < 2; ++axis) {
            const int64_t at = axis ? C : R, count = axis ? g.columns : g.rows;
            const int64_t high = at + 1 < count ? at + 1 : at, low = at > 0 ? at - 1 : at;
            const double* above = frame.moves + 2 * ((axis ? R : high) * g.columns + (axis ? high : C));
            const double* below = frame.moves + 2 * ((axis ? R : low) * g.columns + (axis ? low : C));
            for (int i = 0; i < 2; ++i) lie[i][axis] = (i == axis ? 1. : 0.) + (above[i] - below[i]) / (double(high - low) * frame.spacing);
        }
        const double det = lie[0][0] * lie[1][1] - lie[0][1] * lie[1][0];
        if (!(fabs(det) > 1e-12)) return;
        // slope = transpose(inverse(lie)) * pointSlope.
        out[2*n] = (lie[1][1] * pointSlope[0] - lie[1][0] * pointSlope[1]) / det;
        out[2*n + 1] = (lie[0][0] * pointSlope[1] - lie[0][1] * pointSlope[0]) / det;
    }
};
// Of the output's points from a node of its map up to the next nodes, and the points after each along its row and
// its column that are joined (flatJoined): `count` false: the sum of the squared differences of their distances on the stitched surface, in
// steps, from 1; true: how many such pairs.
struct FlatSurfaceEnergy {
    FlatFrame frame; SeamGrid flat; const float* xyz; const uint8_t* valid; double step; bool count;
    VC_WINDING_FIELD_FN double operator()(int64_t n) const {
        const int64_t cell = int64_t(frame.spacing), R = n / frame.grid.columns, C = n % frame.grid.columns;
        double total = 0;
        for (int64_t a = 0; a < cell; ++a) for (int64_t b = 0; b < cell; ++b) for (int way = 0; way < 2; ++way) {
            const int64_t r = R * cell + a, c = C * cell + b, r2 = r + (way ? 1 : 0), c2 = c + (way ? 0 : 1);
            if (r2 >= flat.rows || c2 >= flat.columns || !flatJoined(valid[r * flat.columns + c], valid[r2 * flat.columns + c2])) continue;
            const float* p = xyz + 3 * (r * flat.columns + c); const float* q = xyz + 3 * (r2 * flat.columns + c2);
            double length = 0;
            for (int i = 0; i < 3; ++i) length += (double(p[i]) - double(q[i])) * (double(p[i]) - double(q[i]));
            const double off = sqrt(length) / step - 1;
            total += count ? 1. : off * off;
        }
        return total;
    }
};

// `cell`: points between the nodes of the finest grids (at most flatCell); `start`: between those of the grids the
// sections' maps' first stage has in use. `spanSteps`: Adam steps of every stage of the sections' maps,
// `surfaceSteps`: of the output's map. `rate`, `surfaceRate` (the sections' maps', the output's map's): an unknown's step in
// node spacings of its grid at most (coming in over a stage's first tenth, then less from step to step, nothing at
// its last). `step`: voxels between the flat
// output's points. `tie`: FlatMaps'.
struct FlatOptions { int64_t cell = 4, start = 128; int spanSteps = 100, surfaceSteps = 200; double rate = .002, surfaceRate = .001, step = 1, tie = 100; };
// A stage: points between the nodes of the finest grids in use, those nodes; `surface`: the output's map (else the
// sections' maps). Before and after: `off`, the root mean square of, for the sections' maps, the pairs' squared
// lengths off the frame's (in squared spacings), for the output's, the lengths between the output's points off a step
// (in steps); `apart`, of how far neighbouring sections' places are from each other in the seams' bands (grid points;
// the output's map does not change it). `unjoined`, of the output's map: the output's points left out (flatUnjoined).
struct FlatStage { int64_t spacing = 0, nodes = 0, unjoined = 0; bool surface = false; int steps = 0; double off[2] = {0, 0}, apart[2] = {0, 0}, seconds = 0; };

// Of what the output's points are read from (`source`, of `grid`; flatJoined): for every two points next to each other
// (along a row, a column or a diagonal) that are not joined, one is left out, so that no quad has such a pair: the
// one with fewer joined points around it, of two with as many the later section's. Then 1 at every point left.
// Returns how many were left out.
inline int64_t flatUnjoined(SeamGrid grid, std::vector<uint8_t>& source)
{
    const auto around = [&](int64_t r, int64_t c, const auto& each) {
        for (int dr = -1; dr <= 1; ++dr) for (int dc = -1; dc <= 1; ++dc) {
            const int64_t r2 = r + dr, c2 = c + dc;
            if ((dr || dc) && r2 >= 0 && r2 < grid.rows && c2 >= 0 && c2 < grid.columns && source[size_t(r2 * grid.columns + c2)]) each(r2, c2);
        }
    };
    const auto joined = [&](int64_t r, int64_t c) {
        int count = 0;
        around(r, c, [&](int64_t r2, int64_t c2) { count += flatJoined(source[size_t(r * grid.columns + c)], source[size_t(r2 * grid.columns + c2)]); });
        return count;
    };
    std::vector<int64_t> out;
    for (int64_t r = 0; r < grid.rows; ++r) for (int64_t c = 0; c < grid.columns; ++c) {
        const uint8_t own = source[size_t(r * grid.columns + c)];
        if (!own) continue;
        bool leave = false;
        around(r, c, [&](int64_t r2, int64_t c2) {
            const uint8_t other = source[size_t(r2 * grid.columns + c2)];
            if (leave || flatJoined(own, other)) return;
            const int mine = joined(r, c), theirs = joined(r2, c2);
            // The later section's: the larger number, but for the numbers' turn-over past 254.
            leave = mine < theirs || (mine == theirs && ((own > other) != ((own > other ? own - other : other - own) > 127)));
        });
        if (leave) out.push_back(r * grid.columns + c);
    }
    for (const int64_t n : out) source[size_t(n)] = 0;
    for (uint8_t& v : source) v = v ? 1 : 0;
    return int64_t(out.size());
}

// The maps solved and the output read: `sections` on the backend, with their windows; `flat`, the frame's rows and
// columns. `xyz`, `valid`: the output, the part with points of the stitched surface (to the next `cell`-th point),
// less the points left out between sections that do not overlap (flatUnjoined; how many: the last stage's `unjoined`);
// returns its rows and columns.
template<class B> SeamGrid flattenSections(B& backend, const FlatSection* sections, const std::vector<FlatSection>& known, SeamGrid flat, const FlatOptions& options,
                                           std::vector<FlatStage>& stages, const std::function<void(const std::string&)>& tell, std::vector<float>& xyz, std::vector<uint8_t>& valid)
{
    if (options.cell < 1 || options.cell > flatCell) throw std::invalid_argument("flattenSections: the finest grids' nodes are not 1 to 4 points apart");
    const int64_t count = int64_t(known.size());
    const auto done = [&](FlatStage& here, std::chrono::steady_clock::time_point began) {
        here.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
        stages.push_back(here);
        if (tell) tell(std::string("flatten: ") + (here.surface ? "output's map" : "sections' maps") + ", nodes " + std::to_string(here.spacing) + " points apart, " + std::to_string(here.steps) + " steps, lengths off " +
                       std::to_string(here.off[0]) + " -> " + std::to_string(here.off[1]) + ", sections apart in the bands " + std::to_string(here.apart[0]) + " -> " + std::to_string(here.apart[1]) + " points, " + std::to_string(here.seconds) + " s");
    };

    // The sections' maps.
    std::vector<FlattenGrid> windows;
    for (const FlatSection& s : known) { const SeamGrid finest = seamNodeGrid(s.window, options.cell); windows.push_back({finest.rows, finest.columns}); }
    Pyramid<B> levels(backend, windows, options.cell);
    int level = 0;
    while ((options.cell << level) < options.start && level + 1 < int(levels.size())) ++level;
    double apart = 0;
    for (int stage = level; stage >= 0; --stage) {
        auto& top = levels[size_t(stage)];
        const double spacing = double(options.cell << stage);
        const auto began = std::chrono::steady_clock::now();
        const FlatMaps maps{sections, top.parts.data(), count, top.places.data(), spacing, options.tie};
        FlatStage here;
        here.spacing = int64_t(spacing); here.nodes = top.nodes; here.steps = options.spanSteps;
        const auto told = [&](int at) {
            here.off[at] = std::sqrt(backend.sum(top.nodes, FlatSpansEnergy{maps, 0}) / double(8 * top.nodes));
            here.apart[at] = std::sqrt(backend.sum(top.nodes, FlatSpansEnergy{maps, 1}) / std::max(1e-30, backend.sum(top.nodes, FlatSpansEnergy{maps, 2})));
        };
        levels.integrate(size_t(stage));
        told(0);
        levels.descend(size_t(stage), here.steps, options.rate, true, [&] { backend.each(top.nodes, FlatSpans{maps, top.slope.data()}); });
        told(1);
        apart = here.apart[1];
        done(here, began);
    }
    const FlatMaps maps{sections, levels[0].parts.data(), count, levels[0].places.data(), double(options.cell), options.tie};

    // The output's map.
    const SeamGrid nodes = seamNodeGrid(flat, options.cell);
    Pyramid<B> moves(backend, {FlattenGrid{nodes.rows, nodes.columns}}, options.cell);
    const FlatFrame frame{{nodes.rows, nodes.columns}, moves[0].places.data(), double(options.cell)};
    {
        const auto began = std::chrono::steady_clock::now();
        const int64_t points = flat.rows * flat.columns;
        auto sheet = backend.template array<float>(3 * points);
        auto sheetValid = backend.template array<uint8_t>(points);
        const auto read = [&] { backend.each(points, FlatRead{maps, frame, flat, {0, 0}, 0, sheet.data(), sheetValid.data()}); };
        const auto off = [&] {
            read();
            return std::sqrt(backend.sum(moves[0].nodes, FlatSurfaceEnergy{frame, flat, sheet.data(), sheetValid.data(), options.step, false}) /
                             std::max(1e-30, backend.sum(moves[0].nodes, FlatSurfaceEnergy{frame, flat, sheet.data(), sheetValid.data(), options.step, true})));
        };
        FlatStage here;
        here.spacing = options.cell; here.nodes = moves[0].nodes; here.surface = true; here.steps = options.surfaceSteps; here.apart[0] = here.apart[1] = apart;
        moves.integrate(0);
        here.off[0] = off();
        moves.descend(0, here.steps, options.surfaceRate, false, [&] { read(); backend.each(moves[0].nodes, FlatSurface{frame, flat, sheet.data(), sheetValid.data(), options.step, moves[0].slope.data()}); });
        here.off[1] = off();
        done(here, began);
    }
    // The output: from the `cell`-th point before the first with a point to the one after the last.
    const SeamGrid lattice{(flat.rows - 1) / options.cell + 1, (flat.columns - 1) / options.cell + 1};
    SeamGrid window; int64_t low[2];
    for (int axis = 0; axis < 2; ++axis) {
        const int64_t some = lattice.rows * lattice.columns, most = axis ? flat.columns : flat.rows;
        const double first = backend.least(some, FlatPlaced{maps, frame, lattice, options.cell, axis, 1.}), last = -backend.least(some, FlatPlaced{maps, frame, lattice, options.cell, axis, -1.});
        if (!(first <= last)) throw std::runtime_error("flattenSections: the maps have no point of the surfaces");
        low[axis] = std::max<int64_t>(0, (int64_t(first) - 1) * options.cell);
        (axis ? window.columns : window.rows) = std::min(most, (int64_t(last) + 1) * options.cell + 1) - low[axis];
    }
    const int64_t points = window.rows * window.columns, chunk = std::min<int64_t>(points, int64_t(1) << 26);
    xyz.resize(size_t(3 * points)); valid.resize(size_t(points));
    auto part = backend.template array<float>(3 * chunk);
    auto partValid = backend.template array<uint8_t>(chunk);
    for (int64_t first = 0; first < points; first += chunk) {
        const int64_t here = std::min(chunk, points - first);
        backend.each(here, FlatRead{maps, frame, window, {low[0], low[1]}, first, part.data(), partValid.data()});
        backend.fetch(part, size_t(3 * here), xyz.data() + 3 * first); backend.fetch(partValid, size_t(here), valid.data() + first);
    }
    stages.back().unjoined = flatUnjoined(window, valid);
    if (tell) tell("flatten: " + std::to_string(stages.back().unjoined) + " points left out between sections that do not overlap");
    return window;
}

}
