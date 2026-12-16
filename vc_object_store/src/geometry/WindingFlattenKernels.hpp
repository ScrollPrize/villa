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
// - The output's map (FlatSheetShapes): where on the flat output every point of the frame with a point of the
//   stitched surface lies, fitted so that the frame's triangles have on the output the shape they have on the stitched
//   surface, in steps. The output is read through it backwards; its size comes out of the map.
// - The corrections' fit and the moves are each a pyramid of grids (geometry/WindingPyramidKernels.hpp), all
//   unknowns of one descent.
// - The stitched surface at a point of the frame (FlatMaps::point): every section read at its own map's place; of
//   the section whose the point is where the seams' shares are nothing or all, of both by the seam's share where it
//   is between; no point where a section read has none, or where a seam is cut.
// - Two points next to each other that are read from different sections, neither a blend of the two, are not
//   joined: the output's map has no triangle with such a pair, and of two such points of the output
//   one is left out of it, so that no quad of it spans the gap (flatJoined, flatUnjoined).
// Passes over the nodes for a backend (geometry/WindingFieldKernels.hpp: HostBackend, CudaBackend).
#include "geometry/WindingSeamKernels.hpp"

#include <chrono>
#include <functional>
#include <memory>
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
            if (k > 0) affine(sections[k - 1], flat, before);
            if (k > 0 && came <= 0 && sections[k - 1].shared(before) < 1) { --k; came = -1; continue; }
            const double share = k + 1 < count ? sections[k].shared(uv) : 0.;
            if (share >= 1 && came >= 0 && k + 1 < count) { ++k; came = 1; continue; }
            if ((k + 1 < count && sections[k].gone(uv)) || (k > 0 && sections[k - 1].gone(before))) return false;
            const bool mixed = share > 0;
            const bool inA = sections[k].on.at(uv[0], uv[1], p), inB = mixed && at(k + 1, flat, theirs) && sections[k + 1].on.at(theirs[0], theirs[1], q);
            if (!inA || (mixed && !inB)) return false;
            for (int x = 0; x < 3; ++x) out[x] = mixed ? (1 - share) * p[x] + share * q[x] : p[x];
            if (source) *source = uint8_t(1 + (2 * k + (mixed ? 1 : 0)) % 254);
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
// where the corners off are: rows and columns of the frame (-1: none).
struct FlatMapChecked { int64_t corners[2] = {0, 0}, off[2] = {0, 0}, turned[2] = {0, 0}, rows[2] = {-1, -1}, columns[2] = {-1, -1}; };

// The most flat points between the nodes of the finest grids.
constexpr int64_t flatCell = 4;
// The frame's points (`columns` a row): the stitched surface at them; `valid`: what each is read from (flatJoined), 0
// where there is none.
struct FlatRead {
    FlatMaps maps; int64_t columns; float* xyz; uint8_t* valid;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        const double flat[2] = {double(n / columns), double(n % columns)};
        double p[3];
        uint8_t source = 0;
        valid[n] = maps.point(flat, p, &source) ? source : 0;
        for (int k = 0; k < 3; ++k) xyz[3*n + k] = valid[n] ? float(p[k]) : 0.f;
    }
};
// The output's map: the unknowns are where on the output every point of the frame
// with a point of the stitched surface lies (rows and columns of the output, from the frame's own). It is a FlatFit
// over the frame's grid: a corner's true shape is the one of its three points on the stitched surface, in steps
// (none where the three are not joined: flatJoined), the positions' metric the plain one. The set of nodes and of
// corners is the same at every step, a node at the surface's end only has fewer corners; the output has no size
// while the fit runs.
struct FlatSheetShapes {
    SeamGrid flat; const float* xyz; const uint8_t* valid; double step; double plain[3];
    VC_WINDING_FIELD_FN bool shape(int64_t, int64_t r, int64_t c, int which, double* t) const {
        const int64_t n = r * flat.columns + c, quad[4] = {n, n + 1, n + flat.columns, n + flat.columns + 1};
        int64_t of[3];
        for (int i = 0; i < 3; ++i) of[i] = quad[flatCornerNode(which, i)];
        if (!flatJoined(valid[of[0]], valid[of[1]]) || !flatJoined(valid[of[0]], valid[of[2]]) || !flatJoined(valid[of[1]], valid[of[2]])) return false;
        t[0] = t[1] = t[2] = 0;
        for (int i = 0; i < 3; ++i) {
            const double p = (double(xyz[3*of[1] + i]) - double(xyz[3*of[0] + i])) / step, q = (double(xyz[3*of[2] + i]) - double(xyz[3*of[0] + i])) / step;
            t[0] += p * p; t[1] += p * q; t[2] += q * q;
        }
        return true;
    }
    VC_WINDING_FIELD_FN const double* metric(int64_t) const { return plain; }
};
// A frame's points themselves (row, column), two numbers per point.
struct FlatSheetBase {
    int64_t columns; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { out[2*n] = double(n / columns); out[2*n + 1] = double(n % columns); }
};
// The most rows or columns of the output a triangle of the output's map may span (more: an error).
constexpr int64_t flatReach = 16;
// How a point lies in a triangle (`x`: its corners' positions): the corners' weights; false outside it.
VC_WINDING_FIELD_FN bool flatWeights(const double (*x)[2], const double* point, double* w) {
    const double p[2] = {x[1][0] - x[0][0], x[1][1] - x[0][1]}, q[2] = {x[2][0] - x[0][0], x[2][1] - x[0][1]}, d[2] = {point[0] - x[0][0], point[1] - x[0][1]};
    const double size = p[0] * q[1] - p[1] * q[0];
    if (!(fabs(size) > 1e-12)) return false;
    w[1] = (d[0] * q[1] - d[1] * q[0]) / size; w[2] = (p[0] * d[1] - p[1] * d[0]) / size; w[0] = 1 - w[1] - w[2];
    return w[0] >= -1e-9 && w[1] >= -1e-9 && w[2] >= -1e-9;
}
// The two triangles (corners 0 and 1) of the quad a node of the output's map is the first of, on the output: the
// corners' nodes and positions; false where the stitched surface has no such triangle (no shape, or one without size).
VC_WINDING_FIELD_FN bool flatSheetTriangle(const FlatFit<FlatSheetShapes>& fit, int64_t n, int which, int64_t* of, double (*x)[2]) {
    const SeamGrid g = fit.shapes.flat;
    const int64_t r = n / g.columns, c = n % g.columns;
    double t[3];
    if (r + 1 >= g.rows || c + 1 >= g.columns || !fit.shapes.shape(0, r, c, which, t) || !(t[0] * t[2] - t[1] * t[1] > 0)) return false;
    fit.nodes(0, r, c, which, of);
    for (int i = 0; i < 3; ++i) fit.position(of[i], x[i]);
    return true;
}
// Of the output's map at a node. `what` 0: of the node and the next along its row and along its column, where joined,
// the squared difference from 1 of their distance on the stitched surface, in steps, over their distance on the
// output; 1: how many such pairs. 2 to 5, where the node has a point (else more than any): its output row, less it,
// its output column, less it. 6: less the most rows or columns its two triangles span on the output.
struct FlatSheetTold {
    FlatFit<FlatSheetShapes> fit; int what;
    VC_WINDING_FIELD_FN double operator()(int64_t n) const {
        const SeamGrid g = fit.shapes.flat;
        const int64_t r = n / g.columns, c = n % g.columns;
        double x[3][2];
        if (what >= 2 && what <= 5) {
            if (!fit.shapes.valid[n]) return 1e300;
            fit.position(n, x[0]);
            return (what & 1 ? -1. : 1.) * x[0][what / 2 - 1];
        }
        if (what == 6) {
            double most = 0;
            int64_t of[3];
            for (int which = 0; which < 2; ++which) if (flatSheetTriangle(fit, n, which, of, x)) for (int a = 0; a < 2; ++a)
                most = fmax(most, fmax(fmax(x[0][a], x[1][a]), x[2][a]) - fmin(fmin(x[0][a], x[1][a]), x[2][a]));
            return -most;
        }
        double total = 0;
        fit.position(n, x[0]);
        for (int way = 0; way < 2; ++way) {
            const int64_t m = n + (way ? g.columns : 1);
            if ((way ? r + 1 >= g.rows : c + 1 >= g.columns) || !flatJoined(fit.shapes.valid[n], fit.shapes.valid[m])) continue;
            fit.position(m, x[1]);
            double length = 0;
            for (int i = 0; i < 3; ++i) length += (double(fit.shapes.xyz[3*n + i]) - double(fit.shapes.xyz[3*m + i])) * (double(fit.shapes.xyz[3*n + i]) - double(fit.shapes.xyz[3*m + i]));
            const double flat = sqrt((x[1][0] - x[0][0]) * (x[1][0] - x[0][0]) + (x[1][1] - x[0][1]) * (x[1][1] - x[0][1]));
            if (!(flat > 1e-12)) continue;
            const double off = sqrt(length) / (fit.shapes.step * flat) - 1;
            total += what ? 1. : off * off;
        }
        return total;
    }
};
// The output's points (`window` rows and columns from row `low[0]`, column `low[1]` on) that lie in the triangles of
// the quad a node of the output's map is the first of: `owner` there is 1 + twice the node + the triangle (0: none).
// A point on the edge of two triangles is either's: the map is the same on both.
struct FlatSheetOwn {
    FlatFit<FlatSheetShapes> fit; SeamGrid window; int64_t low[2]; int64_t* owner;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        int64_t of[3];
        double x[3][2], w[3];
        for (int which = 0; which < 2; ++which) {
            if (!flatSheetTriangle(fit, n, which, of, x)) continue;
            int64_t first[2], last[2];
            for (int a = 0; a < 2; ++a) {
                first[a] = int64_t(ceil(fmin(fmin(x[0][a], x[1][a]), x[2][a]) - 1e-9)) - low[a]; last[a] = int64_t(floor(fmax(fmax(x[0][a], x[1][a]), x[2][a]) + 1e-9)) - low[a];
                if (first[a] < 0) first[a] = 0;
                if (last[a] >= (a ? window.columns : window.rows)) last[a] = (a ? window.columns : window.rows) - 1;
                if (last[a] - first[a] > flatReach) last[a] = first[a] + flatReach;
            }
            for (int64_t i = first[0]; i <= last[0]; ++i) for (int64_t j = first[1]; j <= last[1]; ++j) {
                const double point[2] = {double(low[0] + i), double(low[1] + j)};
                if (flatWeights(x, point, w)) owner[i * window.columns + j] = 1 + 2 * n + which;
            }
        }
    }
};
// The output's points from `first` on (row by row, of `window`): the stitched surface where on the frame the point's
// triangle (`owner`: FlatSheetOwn) has it; `valid`: what each is read from (flatJoined), 0 where there is none.
struct FlatSheetRead {
    FlatMaps maps; FlatFit<FlatSheetShapes> fit; SeamGrid window; int64_t low[2]; const int64_t* owner; int64_t first; float* xyz; uint8_t* valid;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        const int64_t at = first + n, own = owner[at];
        valid[n] = 0; xyz[3*n] = xyz[3*n + 1] = xyz[3*n + 2] = 0.f;
        int64_t of[3];
        double x[3][2], w[3], p[3], flat[2] = {0, 0};
        const double point[2] = {double(low[0] + at / window.columns), double(low[1] + at % window.columns)};
        if (!own || !flatSheetTriangle(fit, (own - 1) / 2, int((own - 1) % 2), of, x) || !flatWeights(x, point, w)) return;
        for (int i = 0; i < 3; ++i) { flat[0] += w[i] * fit.base[2 * of[i]]; flat[1] += w[i] * fit.base[2 * of[i] + 1]; }
        uint8_t source = 0;
        if (!maps.point(flat, p, &source)) return;
        valid[n] = source;
        for (int k = 0; k < 3; ++k) xyz[3*n + k] = float(p[k]);
    }
};

// `cell`: points between the nodes of the finest grids (at most flatCell); `start`: between those of the grids the
// sections' maps' first stage has in use. `spanSteps`: Adam steps of the sections' maps' pull at the first try,
// `surfaceSteps`: of the output's map. `rate`, `surfaceRate` (the sections' maps', the output's map's): an unknown's step in
// node spacings of its grid at most (the output's map's nodes: the frame's points) (coming in over a stage's first tenth, then less from step to step, nothing at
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

// The output's map solved and the output read through it (FlatSheetShapes): `maps` the sections' maps,
// `flat` the frame's rows and columns. From the frame's own points; a corner that closes or
// turns over on the way: again with half the rate, flatTries times, then an error. Fills `here` (lengths: the
// distances of points next to each other on the stitched surface, in steps, over those on the output) and `xyz`,
// `valid`: the output over all the map has points at; returns its rows and columns.
template<class B> SeamGrid flatOutput(B& backend, const FlatMaps& maps, SeamGrid flat, const FlatOptions& options, FlatStage& here,
                                      const std::function<void(const std::string&)>& tell, std::vector<float>& xyz, std::vector<uint8_t>& valid)
{
    const int64_t points = flat.rows * flat.columns;
    auto sheet = backend.template array<float>(3 * points);
    auto source = backend.template array<uint8_t>(points);
    backend.each(points, FlatRead{maps, flat.columns, sheet.data(), source.data()});
    auto base = backend.template array<double>(2 * points);
    const auto free = backend.template array<double>(2 * points);
    backend.each(points, FlatSheetBase{flat.columns, base.data()});
    const auto part = backend.upload(std::vector<FlatPart>{{0, {flat.rows, flat.columns}}});
    FlatFit<FlatSheetShapes> fit{{flat, sheet.data(), source.data(), options.step, {1, 0, 1}}, part.data(), 1, base.data(), nullptr, free.data(), base.data(), 0., 0.};
    const auto sum = [&](int what) { return backend.sum(points, FlatFitEnergy<FlatSheetShapes>{fit, what}); };
    const auto off = [&] { return std::sqrt(backend.sum(points, FlatSheetTold{fit, 0}) / std::max(1., backend.sum(points, FlatSheetTold{fit, 1}))); };
    const auto shapes = [&] { const double corners = sum(1); return std::to_string(sum(0) / std::max(1., corners)) + " a corner (of " + std::to_string(int64_t(corners)) + "; " + std::to_string(int64_t(sum(2))) + " off by 1 or more)"; };
    here.spacing = 1; here.nodes = points; here.surface = true;
    std::unique_ptr<Pyramid<B>> levels;
    double rate = options.surfaceRate;
    for (int tried = 1;; ++tried) {
        levels = std::make_unique<Pyramid<B>>(backend, std::vector<FlattenGrid>{{flat.rows, flat.columns}}, 1);
        fit.moved = (*levels)[0].places.data();
        levels->integrate(0);
        if (tried == 1) {
            if (sum(3) > 0) throw std::runtime_error("flattenSections: the stitched surface has triangles closed or turned over on the frame before the output's map");
            here.off[0] = off();
            if (tell) tell("flatten: output's map, " + std::to_string(points) + " nodes, before: shapes off " + shapes());
        }
        const int done = levels->descend(0, options.surfaceSteps, rate, false, [&] { backend.each(points, FlatFitSlope<FlatSheetShapes>{fit, (*levels)[0].slope.data()}); }, 1e300,
                                         [&](int steps) { return steps % 10 == 0 && sum(3) > 0; });
        const double turned = sum(3);
        if (done == options.surfaceSteps && !(turned > 0)) break;
        const std::string why = std::to_string(int64_t(turned)) + " corners closed or turned over by step " + std::to_string(done) + " at rate " + std::to_string(rate);
        if (tried >= flatTries) throw std::runtime_error("flattenSections: the output's map was not found in " + std::to_string(flatTries) + " tries; the last: " + why);
        if (tell) tell("flatten: output's map, try " + std::to_string(tried) + ": " + why + "; again with half the rate");
        rate *= .5;
    }
    here.steps = options.surfaceSteps; here.off[1] = off();
    if (tell) tell("flatten: output's map, rate " + std::to_string(rate) + ", after: shapes off " + shapes() + ", none closed or turned over");
    SeamGrid window; int64_t low[2];
    for (int axis = 0; axis < 2; ++axis) {
        const double first = backend.least(points, FlatSheetTold{fit, 2 + 2 * axis}), last = -backend.least(points, FlatSheetTold{fit, 3 + 2 * axis});
        if (!(first <= last)) throw std::runtime_error("flattenSections: the maps have no point of the surfaces");
        low[axis] = int64_t(std::ceil(first));
        (axis ? window.columns : window.rows) = int64_t(std::floor(last)) - low[axis] + 1;
    }
    if (const double span = -backend.least(points, FlatSheetTold{fit, 6}); span > double(flatReach))
        throw std::runtime_error("flattenSections: a triangle of the output's map spans " + std::to_string(span) + " rows or columns of the output");
    const int64_t out = window.rows * window.columns, chunk = std::min<int64_t>(out, int64_t(1) << 26);
    auto owner = backend.template array<int64_t>(out);
    backend.each(points, FlatSheetOwn{fit, window, {low[0], low[1]}, owner.data()});
    xyz.resize(size_t(3 * out)); valid.resize(size_t(out));
    auto some = backend.template array<float>(3 * chunk);
    auto someValid = backend.template array<uint8_t>(chunk);
    for (int64_t first = 0; first < out; first += chunk) {
        const int64_t count = std::min(chunk, out - first);
        backend.each(count, FlatSheetRead{maps, fit, window, {low[0], low[1]}, owner.data(), first, some.data(), someValid.data()});
        backend.fetch(some, size_t(3 * count), xyz.data() + 3 * first); backend.fetch(someValid, size_t(count), valid.data() + first);
    }
    return window;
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
                const int64_t row = known[size_t(k)].low[0] + r * options.cell, column = known[size_t(k)].low[1] + c * options.cell;
                here.rows[0] = here.rows[0] < 0 ? row : std::min(here.rows[0], row); here.rows[1] = std::max(here.rows[1], row);
                here.columns[0] = here.columns[0] < 0 ? column : std::min(here.columns[0], column); here.columns[1] = std::max(here.columns[1], column);
            }
            if (here.turned[0] + here.turned[1] > 0)
                throw std::runtime_error("flattenSections: the map of section " + std::to_string(k) + " (in order) has corners closed or turned over where it is read: seam's part " + std::to_string(here.turned[0]) + ", fitted part " + std::to_string(here.turned[1]) +
                                         "; frame rows " + std::to_string(here.rows[0]) + " to " + std::to_string(here.rows[1]) + ", columns " + std::to_string(here.columns[0]) + " to " + std::to_string(here.columns[1]));
            if (tell && here.off[0] + here.off[1] > 0)
                tell("WARNING: the map of section " + std::to_string(k) + " (in order) is off where it is read: seam's part " + std::to_string(here.off[0]) + " of " + std::to_string(here.corners[0]) + " corners, fitted part " + std::to_string(here.off[1]) + " of " + std::to_string(here.corners[1]) + "; frame rows " +
                     std::to_string(here.rows[0]) + " to " + std::to_string(here.rows[1]) + ", columns " + std::to_string(here.columns[0]) + " to " + std::to_string(here.columns[1]));
        }
    }
    // The output's map.
    const auto began = std::chrono::steady_clock::now();
    FlatStage here;
    here.apart[0] = here.apart[1] = apart;
    const SeamGrid window = flatOutput(backend, maps, flat, options, here, tell, xyz, valid);
    done(here, began);
    stages.back().unjoined = flatUnjoined(window, valid);
    if (tell) tell("flatten: " + std::to_string(stages.back().unjoined) + " points left out between sections that do not overlap");
    return window;
}

}
