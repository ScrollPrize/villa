#pragma once
// Stitched sections flattened (stitchWindingSurfaces, geometry/WindingSlab.hpp).
// - The sections' maps put all sections on one flat grid, the frame. A section's map: for the nodes of a grid over its
//   part of the frame (its window) the place (row, column) on the section's own grid; between the nodes linear. It is
//   the section's affine map and, in the half towards the section before, a correction (FlatMaps::at):
//   - in the part shared with the section before (where that one's affine place lies on its seam's strip, the
//     seam's share is neither nothing nor all this section's and the two meet: where both are read) the map
//     IS the one before's affine map moved by the seam's shift: the seam alone says which points of the two are the
//     same. The correction there is what that differs by from the affine map. (In a cell of the map's nodes that
//     this part covers only partly the map goes between the cell's nodes as elsewhere: FlatMaps::place);
//   - beyond that part the correction is fitted (FlatFit): the frame's quads between the nodes keep their shape
//     on the section's grid (under its metric). The fit starts from the affine map and pulls the nodes of the
//     part shared to the seam's places ever more, so that no quad is closed or turned over on the way; and the
//     map's step changes little from node to node (FlatFit::smooth), so that what the seam's places are off the
//     affine map by comes in as a stretch that grows and goes over many nodes;
//   - from the middle column on (and in all of the first section) the map is the affine one: it is what the seam
//     with the next section goes from.
//   The sections agree exactly where two of them are read in a cell wholly in the part shared; in a cell it covers
//   partly (the share there is nearly nothing or nearly all) by what the map between the nodes is off the seam's.
// - The output's map: where on the frame a point of the flat output is: the point itself and a move, fitted so that
//   the output's points (every point, not only the nodes) are a step apart on the stitched surface.
// - The corrections' fit and the moves are each a pyramid of grids (geometry/WindingPyramidKernels.hpp), all
//   unknowns of one descent.
// - The stitched surface at a point of the frame (FlatMaps::point): every section read at its own map's place; of
//   the section whose the point is where the seams' shares are nothing or all, of both by the seam's share where it
//   is between; no point where a section read has none, or where a seam is cut.
// - Two points of the output next to each other that are read from different sections, neither a blend of the two,
//   are not joined: the output's map leaves the pair out, and of the two points
//   one is left out of the output, so that no quad of it spans the gap (flatJoined, flatUnjoined).
// Passes over the nodes for a backend (geometry/WindingFieldKernels.hpp: HostBackend, CudaBackend).
#include "geometry/WindingSeamKernels.hpp"

#include <chrono>
#include <fstream>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>

namespace vc::geometry::winding_field {

// A section: its points; its affine map (the place on its grid of a flat point: `back` times the point and
// `backAt`); its metric (rows x rows, rows x columns, columns x columns: the squared flat length of a step along its
// grid); its window (the flat point of its maps' node (0, 0), the flat rows and columns they span). Its seam with the
// next section: the shift at its points from column `origin` on (rows, columns: where on the next the same point of
// the sheet is, less the place itself and `first` columns); per `stride`-th point from `origin` on the next one's
// share of the stitched surface, and how much the two meet there (`meet`: 4 share (1 - share) where both are wholly
// there, SeamApart, else nothing), and where the seam is cut (`cut`: 1 at a sample without room for the share's margin and those
// around it, WindingSlab.cpp).
struct FlatSection {
    SeamSamples on;
    double back[2][2] = {{1, 0}, {0, 1}}, backAt[2] = {0, 0};
    double metric[3] = {1, 0, 1};
    int64_t low[2] = {0, 0}; SeamGrid window{};
    SeamNodesOf<float> shift{}; int64_t origin = 0, first = 0;
    SeamGrid samples{}; int64_t stride = 1; const float* share = nullptr; const float* meet = nullptr; const float* cut = nullptr;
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
    // The first of the four samples around a place of this section (beyond the samples: those at their edge).
    VC_WINDING_FIELD_FN int64_t around(const double* at) const {
        const double i = fmin(fmax(at[0] / double(stride), 0.), double(samples.rows - 1)), j = fmin(fmax((at[1] - double(origin)) / double(stride), 0.), double(samples.columns - 1));
        return (i >= double(samples.rows - 1) ? samples.rows - 2 : int64_t(i)) * samples.columns + (j >= double(samples.columns - 1) ? samples.columns - 2 : int64_t(j));
    }
    // The next section's share at a place of this section: before the samples' columns nothing, after them all.
    VC_WINDING_FIELD_FN double shared(const double* at) const {
        return at[1] < double(origin) ? 0. : at[1] > double(origin + (samples.columns - 1) * stride) ? 1. : sampled(share, at);
    }
    // Whether a place of this section, among the samples, has a cut sample around it: the stitched surface has no
    // point there.
    VC_WINDING_FIELD_FN bool gone(const double* at) const {
        if (!(at[0] >= 0) || !(at[1] >= double(origin)) || at[0] > double((samples.rows - 1) * stride) || at[1] > double(origin + (samples.columns - 1) * stride)) return false;
        const float* w = cut + around(at);
        return w[0] > 0 || w[1] > 0 || w[samples.columns] > 0 || w[samples.columns + 1] > 0;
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

// All sections' maps: the corrections at the nodes of the sections' grids over their windows (`parts`; `spacing` flat
// points apart, two numbers per node). `shared`: 1 at the nodes in the part shared with the section before (onSeam).
struct FlatMaps {
    const FlatSection* sections; const FlatPart* parts; int64_t count; const double* places; double spacing; const uint8_t* shared = nullptr;
    VC_WINDING_FIELD_FN void affine(const FlatSection& s, const double* flat, double* uv) const {
        for (int x = 0; x < 2; ++x) uv[x] = s.back[x][0] * flat[0] + s.back[x][1] * flat[1] + s.backAt[x];
    }
    // Whether a flat point is in the part section k shares with the section before (that one's affine place of it
    // lies on its seam's strip, the seam is not cut, the share there is neither nothing nor all section k's and the
    // two meet (FlatSection::meet: beyond the seam line's ends the share steps from nothing to all between two
    // samples, where one section alone has points and the seam says nothing): only there both sections are read.
    // And section k's place of it there: that place moved by the seam's shift.
    VC_WINDING_FIELD_FN bool onSeam(int64_t k, const double* flat, double* uv) const {
        if (k < 1) return false;
        const FlatSection& a = sections[k - 1];
        double theirs[2];
        affine(a, flat, theirs);
        if (!(theirs[0] >= 0) || !(theirs[1] >= double(a.origin)) || theirs[0] > double(a.on.grid.rows - 1) || theirs[1] > double(a.on.grid.columns - 1) || a.gone(theirs)) return false;
        const double share = a.shared(theirs);
        if (!(share > 0) || !(share < 1) || !(a.sampled(a.meet, theirs) > 0)) return false;
        a.next(theirs, uv);
        return true;
    }
    // Section k's place at a flat point of its window: the seam's (onSeam) where all four nodes around the point are
    // in the part shared with the section before; elsewhere its affine place and the correction between the nodes
    // around (those in the part shared are at the seam's places: where that part ends inside a cell the map goes
    // from the seam's to the fitted one between the cell's nodes, without a jump).
    VC_WINDING_FIELD_FN void place(int64_t k, const double* flat, double* uv) const {
        const FlatSection& s = sections[k];
        const FlattenGrid g = parts[k].grid;
        const double i = fmin(fmax((flat[0] - double(s.low[0])) / spacing, 0.), double(g.rows - 1)), j = fmin(fmax((flat[1] - double(s.low[1])) / spacing, 0.), double(g.columns - 1));
        const int64_t r = i >= double(g.rows - 1) ? g.rows - 2 : int64_t(i), c = j >= double(g.columns - 1) ? g.columns - 2 : int64_t(j);
        const uint8_t* in = shared + parts[k].first + r * g.columns + c;
        if (in[0] && in[1] && in[g.columns] && in[g.columns + 1] && onSeam(k, flat, uv)) return;
        affine(s, flat, uv);
        const double fr = i - double(r), fc = j - double(c);
        const double* m = places + 2 * (parts[k].first + r * g.columns + c);
        for (int x = 0; x < 2; ++x) uv[x] += (1 - fr) * ((1 - fc) * m[x] + fc * m[2 + x]) + fr * ((1 - fc) * m[2 * g.columns + x] + fc * m[2 * g.columns + 2 + x]);
    }
    // Section k's place at a flat point; false outside its window.
    VC_WINDING_FIELD_FN bool at(int64_t k, const double* flat, double* uv) const {
        const FlatSection& s = sections[k];
        if (!(flat[0] >= double(s.low[0])) || !(flat[1] >= double(s.low[1])) || flat[0] > double(s.low[0] + s.window.rows - 1) || flat[1] > double(s.low[1] + s.window.columns - 1)) return false;
        place(k, flat, uv);
        return true;
    }
    // The stitched surface's point at a flat point. Every section is read at its map's place of the point (at), and
    // which is read is the seams' share alone: where the next section's share is nothing, this section's point;
    // where it is between, the two sections' points by it; where it is all, the next section's (as its own). No point
    // where a section read has none: the share is gone before a section ends (seamShare), so nothing else stands in.
    // No point where a seam is cut (FlatSection::gone). False where it has none. `source`: what it is read from
    // (flatJoined).
    VC_WINDING_FIELD_FN bool point(const double* flat, double* out, uint8_t* source = nullptr, double* told = nullptr) const {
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
            if (k > 0) affine(sections[k - 1], flat, before);
            if (k > 0 && came <= 0 && sections[k - 1].shared(before) < 1) { --k; came = -1; continue; }
            const double share = k + 1 < count ? sections[k].shared(uv) : 0.;
            if (share >= 1 && came >= 0 && k + 1 < count) { ++k; came = 1; continue; }
            if ((k + 1 < count && sections[k].gone(uv)) || (k > 0 && sections[k - 1].gone(before))) return false;
            const bool mixed = share > 0;
            const bool inA = sections[k].on.at(uv[0], uv[1], p), inB = mixed && at(k + 1, flat, theirs) && sections[k + 1].on.at(theirs[0], theirs[1], q);
            if (told) {   // TEMPORARY READ-OUT
                told[0] = double(k); told[1] = share; told[4] = inA; told[5] = inB;
                if (inA && inB) told[7] = sqrt((p[0] - q[0]) * (p[0] - q[0]) + (p[1] - q[1]) * (p[1] - q[1]) + (p[2] - q[2]) * (p[2] - q[2]));
            }
            if (!inA || (mixed && !inB)) return false;
            for (int x = 0; x < 3; ++x) out[x] = mixed ? (1 - share) * p[x] + share * q[x] : p[x];
            if (source) *source = uint8_t(1 + (2 * k + (mixed ? 1 : 0)) % 254);
            if (told) { told[9] = double(k); told[10] = mixed ? share : 0.; told[11] = 1; }
            return true;
        }
        return false;
    }
};

// What a node of the sections' grids is held at (three numbers: the correction, and 2, 1 or 0): in the part shared
// with the section before (2) at what the seam's place differs by from the affine one; from the window's middle
// column on, and in all of the first section (1), at nothing; 0: not held.
struct FlatHeld {
    FlatMaps maps; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        const int64_t k = flatPart(maps.parts, maps.count, n), local = n - maps.parts[k].first, r = local / maps.parts[k].grid.columns, c = local % maps.parts[k].grid.columns;
        const FlatSection& s = maps.sections[k];
        const double flat[2] = {double(s.low[0]) + double(r) * maps.spacing, double(s.low[1]) + double(c) * maps.spacing};
        double uv[2], seam[2];
        maps.affine(s, flat, uv);
        const bool on = maps.onSeam(k, flat, seam);
        out[3*n] = on ? seam[0] - uv[0] : 0.; out[3*n + 1] = on ? seam[1] - uv[1] : 0.;
        out[3*n + 2] = on ? 2. : k < 1 || !(double(c) * maps.spacing < .5 * double(s.window.columns - 1)) ? 1. : 0.;
    }
};
// The sections' maps: the weight the nodes of the part shared are pulled to the seam's places with, at the start and
// at the end of the pull; how far (points of the section's grid) the pull may leave a node from its place before it
// is held there; how often the fit is tried.
constexpr double flatPull[2] = {1e-6, 1e5}, flatNear = .01;
constexpr int flatTries = 4;

// The symmetric Dirichlet energy of a corner: of the map between its true shape (`t`: the squared length of its first
// edge, the product of the two, the squared length of its second) and the shape its three positions (`x` the
// corner's, `y` and `z` its first and second edges' ends) have under the metric `m` of their space (of two rows, a
// row and a column, two columns): the sum of the map's squared stretches and of their inverses (4: the same shape;
// without bound as the corner closes). -1: no true shape, or a corner closed or turned over (`turned` true). Adds
// its slope at position `role` (0 x, 1 y, 2 z; -1: none).
VC_WINDING_FIELD_FN double flatCorner(const double* x, const double* y, const double* z, const double* m, const double* t, int role, double* slope, bool* turned) {
    *turned = false;
    const double p[2] = {y[0] - x[0], y[1] - x[1]}, q[2] = {z[0] - x[0], z[1] - x[1]};
    const double mp[2] = {m[0] * p[0] + m[1] * p[1], m[1] * p[0] + m[2] * p[1]}, mq[2] = {m[0] * q[0] + m[1] * q[1], m[1] * q[0] + m[2] * q[1]};
    const double e = p[0] * mp[0] + p[1] * mp[1], h = p[0] * mq[0] + p[1] * mq[1], w = q[0] * mq[0] + q[1] * mq[1], size = t[0] * t[2] - t[1] * t[1];
    if (!(size > 0)) return -1;
    const double trace = (e * t[2] - 2 * h * t[1] + w * t[0]) / size, area = (e * w - h * h) / size;
    if (!(q[0] * p[1] - q[1] * p[0] > 0) || !(area > 1e-12)) { *turned = true; return -1; }
    if (role >= 0) {
        const double with = 1 + 1 / area, less = trace / (area * area);
        for (int i = 0; i < 2; ++i) {
            const double toP = with * (2 * t[2] * mp[i] - 2 * t[1] * mq[i]) / size - less * (2 * w * mp[i] - 2 * h * mq[i]) / size;
            const double toQ = with * (2 * t[0] * mq[i] - 2 * t[1] * mp[i]) / size - less * (2 * e * mq[i] - 2 * h * mp[i]) / size;
            slope[i] += role == 1 ? toP : role == 2 ? toQ : -toP - toQ;
        }
    }
    return trace * (1 + 1 / area);
}
// The nodes of a quad (its first, the next along the row, the next along the column, across) that each of its four
// corners is of: the corner's, its first edge's end, its second edge's end. Corner 0 is the quad's first node with
// the edges to the next node along the row and to the next along the column; 1 the node across with the edges back
// along the row and back along the column; 2 the node next along the row with the edges on along the column and back
// along the row; 3 the node next along the column with the edges back along the column and on along the row.
VC_WINDING_FIELD_FN int flatCornerNode(int which, int i) { return (which == 0 ? 0x210 : which == 1 ? 0x123 : which == 2 ? 0x031 : 0x302) >> (4 * i) & 15; }
// A fit of positions (two numbers) at the nodes of grids (`parts`) to shapes: at each of a quad's four corners the
// two edges of the quad that meet there have a true shape (`Shapes::shape`: the squared length of the first edge, the
// product of the two, the squared length of the second; false where there is no such corner) that the nodes'
// positions should have under the metric of their space (`Shapes::metric`: of two rows, a row and a column, two
// columns; the corners: flatCornerNode). A corner's energy is flatCorner's (without bound as the corner closes, so
// none turns over while the steps are small). A node's position is `base` and, where not held
// (`rule`: 1 held or 0, then 1 pulled or 0), what the descent moved it by (`moved`); a pulled node is pulled to
// `ref` with `pull` times the squared distance under the metric. `smooth`: the weight of how much the positions'
// step changes from one node to the next: of every three nodes next to each other along a row or a column (not all
// held or pulled: where they are pulled to is not the fit's) the squared length, under the metric, of the middle one's position twice less the two others' (the step from
// the first to the middle less the one from the middle to the last), so that a stretch comes in over many nodes and
// does not start at once where the held nodes end.
template<class Shapes> struct FlatFit {
    Shapes shapes; const FlatPart* parts; int64_t count; const double* base; const double* moved; const double* rule; const double* ref; double pull, smooth;
    // What three nodes' positions bend by: the first's and the last's less twice the middle's. False where all three
    // are held or pulled.
    VC_WINDING_FIELD_FN bool bend(int64_t first, int64_t middle, int64_t last, double* by) const {
        const auto given = [&](int64_t n) { return rule[2*n] > 0 || rule[2*n + 1] > 0; };
        if (given(first) && given(middle) && given(last)) return false;
        double a[2], b[2], c[2];
        position(first, a); position(middle, b); position(last, c);
        by[0] = a[0] - 2 * b[0] + c[0]; by[1] = a[1] - 2 * b[1] + c[1];
        return true;
    }
    VC_WINDING_FIELD_FN void position(int64_t n, double* x) const { for (int i = 0; i < 2; ++i) x[i] = base[2*n + i] + (rule[2*n] > 0 ? 0. : moved[2*n + i]); }
    // The nodes of corner `which` of section k's quad (r, c): the corner's, its first edge's, its second edge's.
    VC_WINDING_FIELD_FN void nodes(int64_t k, int64_t r, int64_t c, int which, int64_t* of) const {
        const int64_t columns = parts[k].grid.columns, n = parts[k].first + r * columns + c, quad[4] = {n, n + 1, n + columns, n + columns + 1};
        for (int i = 0; i < 3; ++i) of[i] = quad[flatCornerNode(which, i)];
    }
    // The energy of corner `which` of section k's quad (r, c), or -1: no such corner, or all its nodes held, or one
    // closed or turned over (`turned` true). Adds its slope at its node `role` (0 to 2 as nodes lists them; -1: none).
    VC_WINDING_FIELD_FN double corner(int64_t k, int64_t r, int64_t c, int which, int role, double* slope, bool* turned) const {
        const FlattenGrid g = parts[k].grid;
        *turned = false;
        double t[3];
        int64_t of[3];
        if (r < 0 || c < 0 || r + 1 >= g.rows || c + 1 >= g.columns || !shapes.shape(k, r, c, which, t)) return -1;
        nodes(k, r, c, which, of);
        if (rule[2 * of[0]] > 0 && rule[2 * of[1]] > 0 && rule[2 * of[2]] > 0) return -1;
        double x[2], y[2], z[2];
        position(of[0], x); position(of[1], y); position(of[2], z);
        return flatCorner(x, y, z, shapes.metric(k), t, role, slope, turned);
    }
};
// The slope of a fit's energy at its nodes (nothing at those held).
template<class Shapes> struct FlatFitSlope {
    FlatFit<Shapes> fit; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        const int64_t k = flatPart(fit.parts, fit.count, n), local = n - fit.parts[k].first, r = local / fit.parts[k].grid.columns, c = local % fit.parts[k].grid.columns;
        out[2*n] = out[2*n + 1] = 0;
        if (fit.rule[2*n] > 0) return;
        double slope[2] = {0, 0}, x[2];
        // The node's part in each corner of the four quads it is a node of (as their first, next along the row, next
        // along the column, across): -1 none.
        const int roles[4][4] = {{0, -1, 2, 1}, {1, 2, 0, -1}, {2, 1, -1, 0}, {-1, 0, 1, 2}};
        for (int as = 0; as < 4; ++as) for (int which = 0; which < 4; ++which) {
            bool turned;
            if (roles[as][which] >= 0) fit.corner(k, r - as / 2, c - as % 2, which, roles[as][which], slope, &turned);
        }
        fit.position(n, x);
        const double* m = fit.shapes.metric(k);
        // The node's part in the threes it is of along its column (axis 0) and its row: their middle node is `on` on.
        if (fit.smooth > 0) for (int axis = 0; axis < 2; ++axis) for (int on = -1; on <= 1; ++on) {
            const int64_t at = (axis ? c : r) + on, by = axis ? 1 : fit.parts[k].grid.columns, middle = n + on * by;
            if (at < 1 || at + 1 >= (axis ? fit.parts[k].grid.columns : fit.parts[k].grid.rows)) continue;
            double bend[2];
            if (!fit.bend(middle - by, middle, middle + by, bend)) continue;
            const double weight = fit.smooth * (on ? 2. : -4.);
            slope[0] += weight * (m[0] * bend[0] + m[1] * bend[1]); slope[1] += weight * (m[1] * bend[0] + m[2] * bend[1]);
        }
        const double off[2] = {x[0] - fit.ref[2*n], x[1] - fit.ref[2*n + 1]}, pull = fit.pull * fit.rule[2*n + 1];
        out[2*n] = slope[0] + 2 * pull * (m[0] * off[0] + m[1] * off[1]); out[2*n + 1] = slope[1] + 2 * pull * (m[1] * off[0] + m[2] * off[1]);
    }
};
// Of the corners (not all of whose nodes are held) of the quad a node is the first of: `what` 0 their energies over 4
// (the same shape: nothing) where under 1 over, 1 how many there are, 2 how many are 1 over or more, 3 how many are
// closed or turned over. 4: the node's pull. 5, 6: the square of what the descent moved the node by, and 1, where not held.
// 7: 1 where the node is pulled and more than flatNear from where it is pulled to. 8: the squares of what the threes
// the node is the middle of bend by (FlatFit::bend), under the metric.
template<class Shapes> struct FlatFitEnergy {
    FlatFit<Shapes> fit; int what;
    VC_WINDING_FIELD_FN double operator()(int64_t n) const {
        const int64_t k = flatPart(fit.parts, fit.count, n), local = n - fit.parts[k].first, r = local / fit.parts[k].grid.columns, c = local % fit.parts[k].grid.columns;
        double total = 0, none[2];
        if (what == 8) {
            const double* m = fit.shapes.metric(k);
            for (int axis = 0; axis < 2; ++axis) {
                const int64_t at = axis ? c : r, by = axis ? 1 : fit.parts[k].grid.columns;
                if (at < 1 || at + 1 >= (axis ? fit.parts[k].grid.columns : fit.parts[k].grid.rows)) continue;
                double bend[2];
                if (!fit.bend(n - by, n, n + by, bend)) continue;
                total += m[0] * bend[0] * bend[0] + 2 * m[1] * bend[0] * bend[1] + m[2] * bend[1] * bend[1];
            }
            return total;
        }
        if (what >= 4) {
            if (fit.rule[2*n] > 0) return 0;
            if (what == 5) return fit.moved[2*n] * fit.moved[2*n] + fit.moved[2*n + 1] * fit.moved[2*n + 1];
            if (what == 6) return 1;
            const double* m = fit.shapes.metric(k);
            fit.position(n, none);
            const double off[2] = {none[0] - fit.ref[2*n], none[1] - fit.ref[2*n + 1]};
            if (what == 7) return fit.rule[2*n + 1] > 0 && off[0] * off[0] + off[1] * off[1] > flatNear * flatNear ? 1. : 0.;
            return fit.pull * fit.rule[2*n + 1] * (m[0] * off[0] * off[0] + 2 * m[1] * off[0] * off[1] + m[2] * off[1] * off[1]);
        }
        for (int which = 0; which < 4; ++which) {
            bool turned;
            const double energy = fit.corner(k, r, c, which, -1, none, &turned);
            total += what == 3 ? (turned ? 1. : 0.) : energy < 0 ? 0. : what == 1 ? 1. : what == 0 ? (energy - 4 < 1 ? energy - 4 : 0.) : (energy - 4 < 1 ? 0. : 1.);
        }
        return total;
    }
};
// A node's number where FlatFitEnergy's `what` is over nothing (the least: the first such), else more than any.
template<class Shapes> struct FlatFitWhere {
    FlatFit<Shapes> fit; int what;
    VC_WINDING_FIELD_FN double operator()(int64_t n) const { return FlatFitEnergy<Shapes>{fit, what}(n) > 0 ? double(n) : 1e300; }
};
// Less the squared distance of a pulled node from where it is pulled to (nothing at the others): the least is the
// farthest's.
template<class Shapes> struct FlatFitFar {
    FlatFit<Shapes> fit;
    VC_WINDING_FIELD_FN double operator()(int64_t n) const {
        if (!(fit.rule[2*n + 1] > 0)) return 0;
        double x[2];
        fit.position(n, x);
        return -((x[0] - fit.ref[2*n]) * (x[0] - fit.ref[2*n]) + (x[1] - fit.ref[2*n + 1]) * (x[1] - fit.ref[2*n + 1]));
    }
};
// A node's number where the quad it is the first of has a corner, all its nodes pulled, that is closed or turned over
// where they are pulled to (the least: the first such); else more than any.
template<class Shapes> struct FlatFitSeamTurned {
    FlatFit<Shapes> fit;
    VC_WINDING_FIELD_FN double operator()(int64_t n) const {
        const int64_t k = flatPart(fit.parts, fit.count, n), local = n - fit.parts[k].first, r = local / fit.parts[k].grid.columns, c = local % fit.parts[k].grid.columns;
        if (r + 1 >= fit.parts[k].grid.rows || c + 1 >= fit.parts[k].grid.columns) return 1e300;
        for (int which = 0; which < 4; ++which) {
            double t[3], none[2];
            int64_t of[3];
            bool turned;
            fit.nodes(k, r, c, which, of);
            if (!(fit.rule[2 * of[0] + 1] > 0) || !(fit.rule[2 * of[1] + 1] > 0) || !(fit.rule[2 * of[2] + 1] > 0) || !fit.shapes.shape(k, r, c, which, t)) continue;
            flatCorner(fit.ref + 2 * of[0], fit.ref + 2 * of[1], fit.ref + 2 * of[2], fit.shapes.metric(k), t, -1, none, &turned);
            if (turned) return double(n);
        }
        return 1e300;
    }
};
// The fitted positions less `ref`.
template<class Shapes> struct FlatFitOff {
    FlatFit<Shapes> fit; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        double x[2];
        fit.position(n, x);
        out[2*n] = x[0] - fit.ref[2*n]; out[2*n + 1] = x[1] - fit.ref[2*n + 1];
    }
};
// The sections' maps' shapes: the frame's quads between the nodes (`spacing` flat points a side), on the sections'
// own grids under their metrics.
struct FlatFrameShapes {
    const FlatSection* sections; double spacing;
    VC_WINDING_FIELD_FN bool shape(int64_t, int64_t, int64_t, int, double* t) const { t[0] = t[2] = spacing * spacing; t[1] = 0; return true; }
    VC_WINDING_FIELD_FN const double* metric(int64_t k) const { return sections[k].metric; }
};

// A check of the sections' maps as the stitched surface is read through them: of the corners of the quad a node of
// section k's grid is the first of, where section k is read at all (the share of it at the node is over nothing; not
// the first section, whose map is the affine one), six numbers: how many corners have all their nodes in the part
// shared with the section before (the seam's map), how many of those are off (turned over, or their energy 1 or more
// over 4: stretched by about 1.6 or more), how many turned over; and the same of the other corners (the fitted
// part).
struct FlatMapCheck {
    FlatMaps maps; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        const int64_t k = flatPart(maps.parts, maps.count, n), local = n - maps.parts[k].first, r = local / maps.parts[k].grid.columns, c = local % maps.parts[k].grid.columns;
        for (int i = 0; i < 6; ++i) out[6*n + i] = 0;
        if (k < 1 || r + 1 >= maps.parts[k].grid.rows || c + 1 >= maps.parts[k].grid.columns) return;
        const FlatSection& s = maps.sections[k];
        double uv[4][2], theirs[2], none[2];
        bool seam[4];
        for (int i = 0; i < 4; ++i) {
            const double flat[2] = {double(s.low[0]) + double(r + i / 2) * maps.spacing, double(s.low[1]) + double(c + i % 2) * maps.spacing};
            if (!i) { maps.affine(maps.sections[k - 1], flat, theirs); if (!(maps.sections[k - 1].shared(theirs) > 0)) return; }
            seam[i] = maps.onSeam(k, flat, none);
            maps.place(k, flat, uv[i]);
        }
        const double t[3] = {maps.spacing * maps.spacing, 0, maps.spacing * maps.spacing};
        for (int which = 0; which < 4; ++which) {
            const int a = flatCornerNode(which, 0), b = flatCornerNode(which, 1), d = flatCornerNode(which, 2), part = seam[a] && seam[b] && seam[d] ? 0 : 3;
            bool turned;
            const double energy = flatCorner(uv[a], uv[b], uv[d], s.metric, t, -1, none, &turned);
            out[6*n + part] += 1;
            if (turned || energy - 4 >= 1) out[6*n + part + 1] += 1;
            if (turned) out[6*n + part + 2] += 1;
        }
    }
};
// FlatMapCheck's numbers of a section's map: `corners`, `off`, `turned` of the seam's part and of the fitted part;
// where the corners off are: rows and columns of the output as it is before the output's map moves it (-1: none).
struct FlatMapChecked { int64_t corners[2] = {0, 0}, off[2] = {0, 0}, turned[2] = {0, 0}, rows[2] = {-1, -1}, columns[2] = {-1, -1}; };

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
// TEMPORARY READ-OUT: what the lookup finds at the output's points of a window (12 numbers each, -1: not set).
struct FlatTold {
    FlatMaps maps; FlatFrame frame; int64_t low[2]; int64_t columns; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        const double point[2] = {double(low[0] + n / columns), double(low[1] + n % columns)};
        double flat[2], p[3];
        for (int i = 0; i < 12; ++i) out[12*n + i] = -1;
        out[12*n + 11] = 0;
        frame.at(point, flat);
        maps.point(flat, p, nullptr, out + 12*n);
    }
};
// TEMPORARY READ-OUT: section `k` alone through its map at the output's points of a window: its point and 1, or
// zeros where the map's place is not in its window or it has no point there; then the map's place and the affine one.
struct FlatWarped {
    FlatMaps maps; FlatFrame frame; int64_t low[2]; int64_t columns; int64_t k; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        const double point[2] = {double(low[0] + n / columns), double(low[1] + n % columns)};
        double flat[2], uv[2], p[3];
        frame.at(point, flat);
        const bool has = maps.at(k, flat, uv) && maps.sections[k].on.at(uv[0], uv[1], p);
        for (int i = 0; i < 3; ++i) out[8*n + i] = has ? p[i] : 0.;
        out[8*n + 3] = has ? 1. : 0.;
        double plain[2] = {0, 0}, seam[2] = {0, 0};
        maps.affine(maps.sections[k], flat, plain);
        out[8*n + 4] = uv[0]; out[8*n + 5] = uv[1]; out[8*n + 6] = plain[0]; out[8*n + 7] = plain[1];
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
                if (!(length > 1e-12)) continue;
                const double off = sqrt(length) / step - sqrt(double(ways[way][0] * ways[way][0] + ways[way][1] * ways[way][1]));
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
                        pointSlope[axis] += (end ? -1. : 1.) * 2 * off * weight * along / (sqrt(length) * step);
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

// TEMPORARY CHECK: the energy FlatSurface descends, summed over the output's points.
struct CheckPairs {
    SeamGrid flat; const float* xyz; const uint8_t* valid; double step;
    VC_WINDING_FIELD_FN double operator()(int64_t n) const {
        const int64_t r = n / flat.columns, c = n % flat.columns;
        if (!valid[n]) return 0;
        const int ways[4][2] = {{0, 1}, {1, 0}, {1, 1}, {1, -1}};
        double total = 0;
        for (int way = 0; way < 4; ++way) {
            const int64_t r2 = r + ways[way][0], c2 = c + ways[way][1];
            if (r2 >= flat.rows || c2 < 0 || c2 >= flat.columns || !flatJoined(valid[n], valid[r2 * flat.columns + c2])) continue;
            double length = 0;
            for (int i = 0; i < 3; ++i) { const double d = double(xyz[3*n + i]) - double(xyz[3*(r2 * flat.columns + c2) + i]); length += d * d; }
            const double off = sqrt(length) / step - sqrt(double(ways[way][0] * ways[way][0] + ways[way][1] * ways[way][1]));
            total += off * off;
        }
        return total;
    }
};
struct CheckSum { const double* in; VC_WINDING_FIELD_FN double operator()(int64_t n) const { return fabs(in[n]); } };
struct CheckAdd { const double* in; double* out; double by; VC_WINDING_FIELD_FN void operator()(int64_t n) const { out[n] += by * (in[n] > 0 ? 1. : in[n] < 0 ? -1. : 0.); } };

// `cell`: points between the nodes of the finest grids (at most flatCell); `start`: between those of the grids the
// sections' maps' first stage has in use. `spanSteps`: Adam steps of the sections' maps' pull at the first try,
// `surfaceSteps`: of the output's map. `rate`, `surfaceRate` (the sections' maps', the output's map's): an unknown's step in
// node spacings of its grid at most (coming in over a stage's first tenth, then less from step to step, nothing at
// its last). `step`: voxels between the flat
// output's points. `smooth`: the sections' maps' weight of the change of their step from node to node
// (FlatFit::smooth). `workers`: threads of the sections' maps' setting up. `start`: not in use.
struct FlatOptions { int64_t cell = 4, start = 128; int spanSteps = 800, surfaceSteps = 200; double rate = .01, surfaceRate = .001, step = 1, smooth = 100; int workers = 1; };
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
// returns its rows and columns. `checked`: per section, the check of its map (FlatMapCheck); a map with corners off
// is told as a warning, one with corners closed or turned over is an error.
template<class B> SeamGrid flattenSections(B& backend, const FlatSection* sections, const std::vector<FlatSection>& known, SeamGrid flat, const FlatOptions& options,
                                           std::vector<FlatStage>& stages, std::vector<FlatMapChecked>& checked, const std::function<void(const std::string&)>& tell, std::vector<float>& xyz, std::vector<uint8_t>& valid)
{
    if (options.cell < 1 || options.cell > flatCell) throw std::invalid_argument("flattenSections: the finest grids' nodes are not 1 to 4 points apart");
    const int64_t count = int64_t(known.size());
    const auto done = [&](FlatStage& here, std::chrono::steady_clock::time_point began) {
        here.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
        stages.push_back(here);
        if (tell) tell(std::string("flatten: ") + (here.surface ? "output's map" : "sections' maps") + ", nodes " + std::to_string(here.spacing) + " points apart, " + std::to_string(here.steps) + " steps, lengths off " +
                       std::to_string(here.off[0]) + " -> " + std::to_string(here.off[1]) + ", sections apart in the bands " + std::to_string(here.apart[0]) + " -> " + std::to_string(here.apart[1]) + " points, " + std::to_string(here.seconds) + " s");
    };

    // The sections' maps (FlatFit, all grids at once). Held at the affine map: the nodes from a window's middle
    // column on, and the first section's. The nodes in the part shared with the section before start at the affine
    // map too (no corner is closed at the start, and none closes while the steps are small) and are pulled to the
    // seam's places, with a weight that grows from flatPull[0] to flatPull[1] over the first four fifths of the
    // steps; then they are held at those places for a quarter as many steps more. A corner that closes or turns over,
    // or a pulled node left more than flatNear points from its place: again from the affine map with twice the steps
    // and, for a corner, half the rate; flatTries times, then an error. The seam's places themselves closed or
    // turned over: an error at once (no map has them).
    std::vector<FlattenGrid> windows; std::vector<FlatPart> grids; int64_t total = 0;
    for (const FlatSection& s : known) { const SeamGrid finest = seamNodeGrid(s.window, options.cell); windows.push_back({finest.rows, finest.columns}); grids.push_back({total, windows.back()}); total += finest.rows * finest.columns; }
    const auto parts = backend.upload(grids);
    auto places = backend.template array<double>(2 * total);
    std::vector<uint8_t> inSeam(size_t(total), 0);
    {
        const auto began = std::chrono::steady_clock::now();
        std::vector<double> ref(size_t(2 * total), 0.), target(size_t(2 * total), 0.), rule(size_t(2 * total), 0.), ruleHeld(size_t(2 * total), 0.), at(size_t(3 * total));
        {
            const auto none = backend.upload(ref);
            auto held = backend.template array<double>(3 * total);
            backend.each(total, FlatHeld{FlatMaps{sections, parts.data(), count, none.data(), double(options.cell)}, held.data()});
            backend.fetch(held, at.size(), at.data());
        }
        objects::parallelFor(size_t(count), size_t(std::max(1, options.workers)), [&](size_t k) {
            const FlatSection& s = known[k];
            const FlattenGrid g = grids[k].grid;
            for (int64_t r = 0; r < g.rows; ++r) for (int64_t c = 0; c < g.columns; ++c) {
                const size_t n = size_t(grids[k].first + r * g.columns + c);
                const double flat[2] = {double(s.low[0] + r * options.cell), double(s.low[1] + c * options.cell)};
                const bool seam = at[3*n + 2] > 1;
                inSeam[n] = seam;
                for (int x = 0; x < 2; ++x) { ref[2*n + x] = s.back[x][0] * flat[0] + s.back[x][1] * flat[1] + s.backAt[x]; target[2*n + x] = ref[2*n + x] + (seam ? at[3*n + x] : 0.); }
                rule[2*n] = at[3*n + 2] > 0 && !seam ? 1. : 0.; ruleHeld[2*n] = at[3*n + 2] > 0 ? 1. : 0.;
                rule[2*n + 1] = ruleHeld[2*n + 1] = seam ? 1. : 0.;
            }
        });
        const auto affine = backend.upload(ref); const auto to = backend.upload(target); const auto rules = backend.upload(rule); const auto rulesHeld = backend.upload(ruleHeld);
        // The pulled fit: from the affine map, pulled to the seam's places. The held one: the seam's nodes at their places.
        FlatFit<FlatFrameShapes> pulled{{sections, double(options.cell)}, parts.data(), count, affine.data(), nullptr, rules.data(), to.data(), 0., options.smooth};
        FlatFit<FlatFrameShapes> fit{{sections, double(options.cell)}, parts.data(), count, to.data(), nullptr, rulesHeld.data(), affine.data(), 0., options.smooth};
        if (const double first = backend.least(total, FlatFitSeamTurned<FlatFrameShapes>{pulled}); first < double(total)) {
            const int64_t n = int64_t(first), k = flatPart(grids.data(), count, n), local = n - grids[size_t(k)].first;
            throw std::runtime_error("flattenSections: the seam's places of section " + std::to_string(k) + " (in order) are closed or turned over: no map has them; first at frame row " +
                                     std::to_string(known[size_t(k)].low[0] + local / grids[size_t(k)].grid.columns * options.cell) + ", column " + std::to_string(known[size_t(k)].low[1] + local % grids[size_t(k)].grid.columns * options.cell));
        }
        int steps = std::max(5, options.spanSteps); double rate = options.rate;
        for (int tried = 1;; ++tried) {
            Pyramid<B> levels(backend, windows, options.cell);
            pulled.moved = fit.moved = levels[0].places.data();
            levels.hold(rules.data(), 2);
            levels.integrate(0);
            const auto sum = [&](const FlatFit<FlatFrameShapes>& of, int what) { return backend.sum(total, FlatFitEnergy<FlatFrameShapes>{of, what}); };
            const auto closed = [&](const FlatFit<FlatFrameShapes>& of) { return [&](int done) { return done % 10 == 0 && sum(of, 3) > 0; }; };
            std::string why; bool corner = false;
            // Where FlatFitEnergy's `what` is over nothing first, and at how many nodes.
            const auto where = [&](const FlatFit<FlatFrameShapes>& of, int what) {
                const int64_t n = int64_t(backend.least(total, FlatFitWhere<FlatFrameShapes>{of, what})), k = flatPart(grids.data(), count, n), local = n - grids[size_t(k)].first;
                return " (at " + std::to_string(int64_t(sum(of, what))) + " nodes, the first in section " + std::to_string(k) + " (in order) at frame row " + std::to_string(known[size_t(k)].low[0] + local / grids[size_t(k)].grid.columns * options.cell) +
                       ", column " + std::to_string(known[size_t(k)].low[1] + local % grids[size_t(k)].grid.columns * options.cell) + ")";
            };
            const int ramp = steps * 4 / 5, after = std::max(5, steps / 4);
            int step = 0;
            int done = levels.descend(0, steps, rate, true, [&] {
                pulled.pull = flatPull[0] * std::pow(flatPull[1] / flatPull[0], std::min(1., double(step++) / double(ramp)));
                backend.each(total, FlatFitSlope<FlatFrameShapes>{pulled, levels[0].slope.data()});
            }, 1e300, closed(pulled));
            double far = 0;
            if (done < steps || sum(pulled, 3) > 0) { corner = true; why = "a corner closed or turned over by step " + std::to_string(done) + " of the pull" + where(pulled, 3); }
            else if (far = std::sqrt(-backend.least(total, FlatFitFar<FlatFrameShapes>{pulled})); far > flatNear) why = "the pull left a node " + std::to_string(far) + " points from the seam's place" + where(pulled, 7);
            if (why.empty()) {
                levels.hold(rulesHeld.data(), 2);
                if (sum(fit, 3) > 0) { corner = true; why = "a corner closed or turned over as the seam's nodes were held" + where(fit, 3); }
                else if (done = levels.descend(0, after, rate, true, [&] { backend.each(total, FlatFitSlope<FlatFrameShapes>{fit, levels[0].slope.data()}); }, 1e300, closed(fit)); done < after || sum(fit, 3) > 0) { corner = true; why = "a corner closed or turned over by step " + std::to_string(done) + " with the seam's nodes held" + where(fit, 3); }
            }
            const std::string with = std::to_string(steps) + " steps, rate " + std::to_string(rate);
            if (why.empty()) {
                backend.each(total, FlatFitOff<FlatFrameShapes>{fit, places.data()});
                const double corners = sum(fit, 1);
                if (tell) tell("flatten: sections' maps, nodes " + std::to_string(options.cell) + " points apart, " + std::to_string(total) + " nodes, try " + std::to_string(tried) + ": " + with + " of the pull (left the seam's nodes " + std::to_string(far) + " points off at most), " + std::to_string(after) +
                               " held; shapes off " + std::to_string(sum(fit, 0) / std::max(1., corners)) + " a corner (of " + std::to_string(int64_t(corners)) + " with a node not held; " + std::to_string(int64_t(sum(fit, 2))) + " off by 1 or more, none closed or turned over), steps' changes " + std::to_string(std::sqrt(sum(fit, 8) / std::max(1., 2 * sum(fit, 6)))) + " points (root mean square), nodes moved " +
                               std::to_string(std::sqrt(sum(fit, 5) / std::max(1., sum(fit, 6)))) + " points (root mean square) from the affine map, " + std::to_string(std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count()) + " s");
                break;
            }
            if (tried >= flatTries) throw std::runtime_error("flattenSections: the sections' maps were not found in " + std::to_string(flatTries) + " tries; the last (" + with + "): " + why);
            if (tell) tell("flatten: sections' maps, try " + std::to_string(tried) + " (" + with + "): " + why + "; again with twice the steps" + (corner ? " and half the rate" : ""));
            steps *= 2; if (corner) rate *= .5;
        }
    }
    const double apart = 0;
    const auto shared = backend.upload(inSeam);
    const FlatMaps maps{sections, parts.data(), count, places.data(), double(options.cell), shared.data()};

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
        const auto check = [&](const std::string& when) {   // TEMPORARY CHECK: the slope against the energy
            const auto energy = [&] { moves.integrate(0); read(); return backend.sum(points, CheckPairs{flat, sheet.data(), sheetValid.data(), options.step}); };
            const double e0 = energy();
            backend.each(moves[0].nodes, FlatSurface{frame, flat, sheet.data(), sheetValid.data(), options.step, moves[0].slope.data()});
            const int64_t parts = int64_t(moves[0].host.size());
            for (size_t l = 1; l < moves.size(); ++l) backend.each(moves[l].nodes, FlattenRestrict{moves[l - 1].parts.data(), moves[l].parts.data(), parts, moves[l - 1].slope.data(), moves[l].slope.data()});
            if (tell) tell("check " + when + ": energy " + std::to_string(e0));
            for (size_t l = 0; l < moves.size(); ++l) {
                const double says = backend.sum(2 * moves[l].nodes, CheckSum{moves[l].slope.data()});
                std::string line = "check " + when + ", level " + std::to_string(l) + ": slope says " + std::to_string(says) + ", energy says";
                for (double size : {.0003, .003, .03}) {
                    const double by = size * double(options.cell << l);
                    backend.each(2 * moves[l].nodes, CheckAdd{moves[l].slope.data(), moves[l].own.data(), by});
                    const double up = energy();
                    backend.each(2 * moves[l].nodes, CheckAdd{moves[l].slope.data(), moves[l].own.data(), -2 * by});
                    const double down = energy();
                    backend.each(2 * moves[l].nodes, CheckAdd{moves[l].slope.data(), moves[l].own.data(), by});
                    line += " " + std::to_string((up - down) / (2 * by)) + " (step " + std::to_string(size) + " spacings; down the slope " + std::to_string(down - e0) + ")";
                }
                if (tell) tell(line);
            }
            moves.integrate(0);
        };
        check("before");
        moves.descend(0, here.steps, options.surfaceRate, false, [&] { read(); backend.each(moves[0].nodes, FlatSurface{frame, flat, sheet.data(), sheetValid.data(), options.step, moves[0].slope.data()}); });
        check("after");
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
    {
        auto found = backend.template array<double>(6 * total);
        backend.each(total, FlatMapCheck{maps, found.data()});
        std::vector<double> host(size_t(6 * total));
        backend.fetch(found, host.size(), host.data());
        checked.assign(size_t(count), FlatMapChecked{});
        for (int64_t k = 1; k < count; ++k) {
            FlatMapChecked& here = checked[size_t(k)];
            const FlattenGrid g = grids[size_t(k)].grid;
            for (int64_t r = 0; r < g.rows; ++r) for (int64_t c = 0; c < g.columns; ++c) {
                const double* of = host.data() + 6 * (grids[size_t(k)].first + r * g.columns + c);
                for (int part = 0; part < 2; ++part) { here.corners[part] += int64_t(of[3 * part]); here.off[part] += int64_t(of[3 * part + 1]); here.turned[part] += int64_t(of[3 * part + 2]); }
                if (!(of[1] + of[4] > 0)) continue;
                const int64_t row = known[size_t(k)].low[0] + r * options.cell - low[0], column = known[size_t(k)].low[1] + c * options.cell - low[1];
                here.rows[0] = here.rows[0] < 0 ? row : std::min(here.rows[0], row); here.rows[1] = std::max(here.rows[1], row);
                here.columns[0] = here.columns[0] < 0 ? column : std::min(here.columns[0], column); here.columns[1] = std::max(here.columns[1], column);
            }
            if (here.turned[0] + here.turned[1] > 0)
                throw std::runtime_error("flattenSections: the map of section " + std::to_string(k) + " (in order) has corners closed or turned over where it is read: seam's part " + std::to_string(here.turned[0]) + ", fitted part " + std::to_string(here.turned[1]) +
                                         "; output rows " + std::to_string(here.rows[0]) + " to " + std::to_string(here.rows[1]) + ", columns " + std::to_string(here.columns[0]) + " to " + std::to_string(here.columns[1]) + " (before the output's map)");
            if (tell && here.off[0] + here.off[1] > 0)
                tell("WARNING: the map of section " + std::to_string(k) + " (in order) is off where it is read: seam's part " + std::to_string(here.off[0]) + " of " + std::to_string(here.corners[0]) + " corners, fitted part " + std::to_string(here.off[1]) + " of " + std::to_string(here.corners[1]) + "; output rows " +
                     std::to_string(here.rows[0]) + " to " + std::to_string(here.rows[1]) + ", columns " + std::to_string(here.columns[0]) + " to " + std::to_string(here.columns[1]) + " (before the output's map)");
        }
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
    if (const char* path = std::getenv("FLAT_TOLD")) {   // TEMPORARY READ-OUT: FLAT_TOLD_AT = row,column,rows,columns of the written output
        long long at[4] = {0, 0, 100, 100};
        if (const char* where = std::getenv("FLAT_TOLD_AT")) std::sscanf(where, "%lld,%lld,%lld,%lld", at, at + 1, at + 2, at + 3);
        auto told = backend.template array<double>(12 * at[2] * at[3]);
        backend.each(at[2] * at[3], FlatTold{maps, frame, {low[0] + int64_t(at[0]), low[1] + int64_t(at[1])}, int64_t(at[3]), told.data()});
        std::vector<double> host(size_t(12 * at[2] * at[3]));
        backend.fetch(told, host.size(), host.data());
        std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(host.data()), std::streamsize(host.size() * sizeof(double)));
    }
    if (const char* path = std::getenv("FLAT_WARPED")) {   // TEMPORARY READ-OUT: <path>_<k>.f64 per section, FLAT_TOLD_AT's window
        long long at[4] = {0, 0, 100, 100};
        if (const char* where = std::getenv("FLAT_TOLD_AT")) std::sscanf(where, "%lld,%lld,%lld,%lld", at, at + 1, at + 2, at + 3);
        auto warped = backend.template array<double>(8 * at[2] * at[3]);
        std::vector<double> host(size_t(8 * at[2] * at[3]));
        for (int64_t k = 0; k < count; ++k) {
            backend.each(at[2] * at[3], FlatWarped{maps, frame, {low[0] + int64_t(at[0]), low[1] + int64_t(at[1])}, int64_t(at[3]), k, warped.data()});
            backend.fetch(warped, host.size(), host.data());
            std::ofstream(std::string(path) + "_" + std::to_string(k) + ".f64", std::ios::binary).write(reinterpret_cast<const char*>(host.data()), std::streamsize(host.size() * sizeof(double)));
        }
    }
    stages.back().unjoined = flatUnjoined(window, valid);
    if (tell) tell("flatten: " + std::to_string(stages.back().unjoined) + " points left out between sections that do not overlap");
    return window;
}

}
