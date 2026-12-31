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
//   - within flatHeldBefore points of the next seam's shared part (by a path over the section's points,
//     FlatSection::kept; and in all of the first section; in the last section from the middle column on, or
//     flatLastRoom points after its seam's band where that is later) the map is the affine one: it is what the seam
//     with the next section goes from. A seam keeps off the next one by the same measure (stitchWindingSurfaces:
//     seamGap), so the two parts do not meet; where they do it is an error.
//   The sections agree exactly where two of them are read in a cell wholly in the part shared; in a cell it covers
//   partly (the share there is nearly nothing or nearly all) by what the map between the nodes is off the seam's.
// - The output's map (FlatSheetShapes): where on the flat output every point of the frame with a point of the
//   stitched surface lies, fitted so that the frame's triangles have on the output the shape they have on the stitched
//   surface, in steps. The output is read through it backwards; its size comes out of the map. For a large frame it
//   is solved in pieces (FlatPieces).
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
#include "vc_object_store/geometry/LeftAsIs.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

namespace vc::geometry::winding_field {

// The flattened output's points and what each is read from (WindingSection's arrays): every value is written.
using FlatPoints = std::vector<float, LeftAsIs<float>>;
using FlatSources = std::vector<uint8_t, LeftAsIs<uint8_t>>;

// Progress of a stage told through `tell` (at most every `every` seconds, and at its end): how many of how many,
// the seconds so far and about how many more at the rate so far. Callable from several threads.
struct FlatProgress {
    std::function<void(const std::string&)> tell; std::string what; int64_t total = 0; double every = 30;
    std::chrono::steady_clock::time_point began = std::chrono::steady_clock::now(), last = began;
    std::mutex lock;
    FlatProgress(std::function<void(const std::string&)> tell, std::string what, int64_t total) : tell(std::move(tell)), what(std::move(what)), total(total) {}
    void operator()(int64_t done) {
        if (!tell) return;
        const std::lock_guard<std::mutex> held(lock);
        const auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration<double>(now - last).count() < every && done < total) return;
        last = now;
        const double so = std::chrono::duration<double>(now - began).count();
        tell("progress: " + what + ": " + std::to_string(done) + " of " + std::to_string(total) + ", " + std::to_string(int64_t(so)) + " s so far, about " +
             std::to_string(int64_t(done > 0 ? so / double(done) * double(total - done) : 0.)) + " s left");
    }
};

// A section: its points; its affine map (the place on its grid of a flat point: `back` times the point and
// `backAt`); its metric (rows x rows, rows x columns, columns x columns: the squared flat length of a step along its
// grid); its window (the flat point of its maps' node (0, 0), the flat rows and columns they span). Its seam with the
// next section: the shift at its points from column `origin` on (rows, columns: where on the next the same point of
// the sheet is, less the place itself and `first` columns); per `stride`-th point from `origin` on the next one's
// share of the stitched surface, and how much the two meet there (`meet`: 4 share (1 - share) where both are wholly
// there, SeamApart, else nothing), and where the seam is cut (`cut`: 1 at a sample without room for the share's margin and those
// around it, WindingSlab.cpp).
// How far a place (rows, columns of points) is from the next seam's shared part (seamKeepAway's `keep`: its grid,
// every `stride`-th point from point column `from`): the least of the samples around it; infinity off them, or
// without a next seam (null).
VC_WINDING_FIELD_FN double flatKept(const float* keep, SeamGrid grid, int64_t from, int64_t stride, const double* at) {
    if (!keep) return HUGE_VAL;
    const double i = at[0] / double(stride), j = (at[1] - double(from)) / double(stride);
    if (!(i > -1) || !(j > -1) || !(i < double(grid.rows)) || !(j < double(grid.columns))) return HUGE_VAL;
    const int64_t i0 = int64_t(floor(i)), j0 = int64_t(floor(j));
    double least = HUGE_VAL;
    for (int64_t a = i0; a <= i0 + 1; ++a) for (int64_t b = j0; b <= j0 + 1; ++b)
        if (a >= 0 && a < grid.rows && b >= 0 && b < grid.columns) least = fmin(least, double(keep[a * grid.columns + b]));
    return least;
}

struct FlatSection {
    SeamSamples on;
    // seamKeepAway of the seam with the next section (null: none): flatKept.
    const float* keep = nullptr; SeamGrid keepGrid{}; int64_t keepFrom = 0;
    VC_WINDING_FIELD_FN double kept(const double* at) const { return flatKept(keep, keepGrid, keepFrom, stride, at); }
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
        if (!inBand(a, theirs)) return false;
        a.next(theirs, uv);
        return true;
    }
    // Whether a place of section `a` is in its seam's band with the next section: on its seam's strip, not cut, the
    // share neither nothing nor all, and the two meet.
    VC_WINDING_FIELD_FN bool inBand(const FlatSection& a, const double* theirs) const {
        if (!(theirs[0] >= 0) || !(theirs[1] >= double(a.origin)) || theirs[0] > double(a.on.grid.rows - 1) || theirs[1] > double(a.on.grid.columns - 1) || a.gone(theirs)) return false;
        const double share = a.shared(theirs);
        return share > 0 && share < 1 && a.sampled(a.meet, theirs) > 0;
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

// What a node of the sections' grids is held at (five numbers: the correction, then 2, 1 or 0, then two distances):
// in the part shared with the section before (2) at what the seam's place differs by from the affine one; in all of
// the first section (1) at nothing; 0: not held by these. Then how far the node's affine place is from the next
// seam's shared part (FlatSection::kept; the part held for the next seam comes of it, flattenSections), and how far
// its seam's place is (in the part shared with the section before; else infinity).
struct FlatHeld {
    FlatMaps maps; double* out; int64_t from = 0;  // the nodes from `from` on, `out` from the first of them
    VC_WINDING_FIELD_FN void operator()(int64_t i) const {
        const int64_t n = i + from, k = flatPart(maps.parts, maps.count, n), local = n - maps.parts[k].first, r = local / maps.parts[k].grid.columns, c = local % maps.parts[k].grid.columns;
        const FlatSection& s = maps.sections[k];
        const double flat[2] = {double(s.low[0]) + double(r) * maps.spacing, double(s.low[1]) + double(c) * maps.spacing};
        double uv[2], seam[2];
        maps.affine(s, flat, uv);
        const bool on = maps.onSeam(k, flat, seam);
        out[5*i] = on ? seam[0] - uv[0] : 0.; out[5*i + 1] = on ? seam[1] - uv[1] : 0.;
        out[5*i + 2] = on ? 2. : k < 1 ? 1. : 0.;
        out[5*i + 3] = s.kept(uv);
        out[5*i + 4] = on ? s.kept(seam) : HUGE_VAL;
    }
};
// The sections' maps: the weight the nodes of the part shared are pulled to the seam's places with, at the start and
// at the end of the pull; how far (points of the section's grid) the pull may leave a node from its place before it
// is held there; how often the fit is tried.
constexpr double flatPull[2] = {1e-6, 1e5}, flatNear = .05;
constexpr int flatTries = 4;
// A section's map is held where its affine place is within this many points of the next seam's shared part
// (FlatSection::kept); the band of the seam before keeps two nodes more off it.
constexpr int64_t flatHeldBefore = 8;
// The last section has no next seam: its map is held from its window's middle column on, or this many points after
// its seam's band (that of the rows as many points up and down) where that is later. The other sections' room
// between the seam before and the part held is measured to the band of the rows as near, too.
constexpr int64_t flatLastRoom = 64;
// The most nodes of the sections' maps fitted at once (whole sections, one at least; flattenSections).
constexpr int64_t flatBatchNodes = int64_t(1) << 25;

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
// The nodes of the sections' maps' fit (FlatFit): a node's position is `base` and, where not held (`rule`: 1 held or
// 0, then 1 pulled or 0), what the descent moved it by (`moved`, single precision: a small correction); a pulled
// node is pulled to `ref`.
struct FlatFrameNodes {
    using Number = float;
    const double* base; const float* moved; const double* rule; const double* ref;
    VC_WINDING_FIELD_FN bool held(int64_t n) const { return rule[2*n] > 0; }
    VC_WINDING_FIELD_FN double pulled(int64_t n) const { return rule[2*n + 1]; }
    VC_WINDING_FIELD_FN void position(int64_t n, double* x) const { for (int i = 0; i < 2; ++i) x[i] = base[2*n + i] + (rule[2*n] > 0 ? 0. : moved[2*n + i]); }
    // The same of a node whose row and column in its part are known.
    VC_WINDING_FIELD_FN bool held(int64_t n, int64_t) const { return held(n); }
    VC_WINDING_FIELD_FN void position(int64_t n, int64_t, int64_t, double* x) const { position(n, x); }
    // What a position of the node is off where it is pulled to.
    VC_WINDING_FIELD_FN void off(int64_t n, const double* x, double* by) const { by[0] = x[0] - ref[2*n]; by[1] = x[1] - ref[2*n + 1]; }
};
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
// none turns over while the steps are small). Where a node is, whether it is held or pulled, and what it is off
// where it is pulled to: its nodes' (`at`: Shapes::Nodes; FlatFrameNodes, FlatSheetNodes); a pulled node is pulled
// with `pull` times the squared distance under the metric. `smooth`: the weight of how much the positions'
// step changes from one node to the next: of every three nodes next to each other along a row or a column (not all
// held or pulled: where they are pulled to is not the fit's) the squared length, under the metric, of the middle one's position twice less the two others' (the step from
// the first to the middle less the one from the middle to the last), so that a stretch comes in over many nodes and
// does not start at once where the held nodes end.
template<class Shapes> struct FlatFit {
    Shapes shapes; const FlatPart* parts; int64_t count; typename Shapes::Nodes at; double pull, smooth;
    // What three nodes' positions bend by: the first's and the last's less twice the middle's. False where all three
    // are held or pulled.
    VC_WINDING_FIELD_FN bool bend(int64_t first, int64_t middle, int64_t last, double* by) const {
        const auto given = [&](int64_t n) { return at.held(n) || at.pulled(n) > 0; };
        if (given(first) && given(middle) && given(last)) return false;
        double a[2], b[2], c[2];
        position(first, a); position(middle, b); position(last, c);
        by[0] = a[0] - 2 * b[0] + c[0]; by[1] = a[1] - 2 * b[1] + c[1];
        return true;
    }
    VC_WINDING_FIELD_FN void position(int64_t n, double* x) const { at.position(n, x); }
    // Part k's node at a row and column (FlatPart), -1: none.
    VC_WINDING_FIELD_FN int64_t node(int64_t k, int64_t r, int64_t c) const { const int64_t m = flatIndex(parts[k], r, c); return m < 0 ? -1 : parts[k].first + m; }
    // The nodes of corner `which` of section k's quad (r, c): the corner's, its first edge's, its second edge's (-1: none).
    VC_WINDING_FIELD_FN void nodes(int64_t k, int64_t r, int64_t c, int which, int64_t* of) const {
        for (int i = 0; i < 3; ++i) { const int q = flatCornerNode(which, i); of[i] = node(k, r + (q >> 1), c + (q & 1)); }
    }
    // Whether the three of a node along its column (axis 0) or row, with `on` the middle one, are all nodes: then
    // those (else false).
    VC_WINDING_FIELD_FN bool three(int64_t k, int64_t r, int64_t c, int axis, int on, int64_t* of) const {
        for (int i = 0; i < 3; ++i) { of[i] = node(k, r + (axis ? 0 : on + i - 1), c + (axis ? on + i - 1 : 0)); if (of[i] < 0) return false; }
        return true;
    }
    // The energy of corner `which` of section k's quad (r, c), or -1: no such corner, or all its nodes held, or one
    // closed or turned over (`turned` true). Adds its slope at its node `role` (0 to 2 as nodes lists them; -1: none).
    VC_WINDING_FIELD_FN double corner(int64_t k, int64_t r, int64_t c, int which, int role, double* slope, bool* turned) const {
        const FlattenGrid g = parts[k].grid;
        *turned = false;
        double t[3];
        int64_t of[3];
        if (r < 0 || c < parts[k].from || r + 1 >= g.rows || c + 1 >= g.columns || !shapes.shape(k, r, c, which, t)) return -1;
        nodes(k, r, c, which, of);
        if (of[0] < 0 || of[1] < 0 || of[2] < 0) return -1;
        // The nodes' rows and columns: the quad's first node's and one more or not (flatCornerNode).
        const int a = flatCornerNode(which, 0), b = flatCornerNode(which, 1), d = flatCornerNode(which, 2);
        if (at.held(of[0], c + (a & 1)) && at.held(of[1], c + (b & 1)) && at.held(of[2], c + (d & 1))) return -1;
        double x[2], y[2], z[2];
        at.position(of[0], r + (a >> 1), c + (a & 1), x); at.position(of[1], r + (b >> 1), c + (b & 1), y); at.position(of[2], r + (d >> 1), c + (d & 1), z);
        return flatCorner(x, y, z, shapes.metric(k), t, role, slope, turned);
    }
};
// The slope of a fit's energy at its nodes (nothing at those held). `seen` (one number; none: not told) is set to 1
// where a corner of a node not held is closed or turned over.
template<class Shapes> struct FlatFitSlope {
    FlatFit<Shapes> fit; typename Shapes::Nodes::Number* out; double* seen = nullptr;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        const int64_t k = flatPart(fit.parts, fit.count, n);
        int64_t r, c;
        out[2*n] = out[2*n + 1] = 0;
        if (!flatLocal(fit.parts[k], n - fit.parts[k].first, r, c) || fit.at.held(n, c)) return;
        double slope[2] = {0, 0}, x[2];
        // The node's part in each corner of the four quads it is a node of (as their first, next along the row, next
        // along the column, across): -1 none.
        const int roles[4][4] = {{0, -1, 2, 1}, {1, 2, 0, -1}, {2, 1, -1, 0}, {-1, 0, 1, 2}};
        for (int as = 0; as < 4; ++as) for (int which = 0; which < 4; ++which) {
            bool turned;
            if (roles[as][which] < 0) continue;
            fit.corner(k, r - as / 2, c - as % 2, which, roles[as][which], slope, &turned);
            if (turned && seen) *seen = 1;
        }
        fit.at.position(n, r, c, x);
        const double* m = fit.shapes.metric(k);
        // The node's part in the threes it is of along its column (axis 0) and its row: their middle node is `on` on.
        if (fit.smooth > 0) for (int axis = 0; axis < 2; ++axis) for (int on = -1; on <= 1; ++on) {
            int64_t of[3];
            double bend[2];
            if (!fit.three(k, r, c, axis, on, of) || !fit.bend(of[0], of[1], of[2], bend)) continue;
            const double weight = fit.smooth * (on ? 2. : -4.);
            slope[0] += weight * (m[0] * bend[0] + m[1] * bend[1]); slope[1] += weight * (m[1] * bend[0] + m[2] * bend[1]);
        }
        using Number = typename Shapes::Nodes::Number;
        double off[2];
        fit.at.off(n, x, off);
        const double pull = fit.pull * fit.at.pulled(n);
        out[2*n] = Number(slope[0] + 2 * pull * (m[0] * off[0] + m[1] * off[1])); out[2*n + 1] = Number(slope[1] + 2 * pull * (m[1] * off[0] + m[2] * off[1]));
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
        const int64_t k = flatPart(fit.parts, fit.count, n);
        int64_t r, c;
        double total = 0, none[2];
        if (!flatLocal(fit.parts[k], n - fit.parts[k].first, r, c)) return 0;
        if (what == 8) {
            const double* m = fit.shapes.metric(k);
            for (int axis = 0; axis < 2; ++axis) {
                int64_t of[3];
                double bend[2];
                if (!fit.three(k, r, c, axis, 0, of) || !fit.bend(of[0], of[1], of[2], bend)) continue;
                total += m[0] * bend[0] * bend[0] + 2 * m[1] * bend[0] * bend[1] + m[2] * bend[1] * bend[1];
            }
            return total;
        }
        if (what >= 4) {
            if (fit.at.held(n)) return 0;
            if (what == 5) return double(fit.at.moved[2*n]) * double(fit.at.moved[2*n]) + double(fit.at.moved[2*n + 1]) * double(fit.at.moved[2*n + 1]);
            if (what == 6) return 1;
            const double* m = fit.shapes.metric(k);
            fit.position(n, none);
            double off[2];
            fit.at.off(n, none, off);
            if (what == 7) return fit.at.pulled(n) > 0 && off[0] * off[0] + off[1] * off[1] > flatNear * flatNear ? 1. : 0.;
            return fit.pull * fit.at.pulled(n) * (m[0] * off[0] * off[0] + 2 * m[1] * off[0] * off[1] + m[2] * off[1] * off[1]);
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
        if (!(fit.at.pulled(n) > 0)) return 0;
        double x[2], off[2];
        fit.position(n, x);
        fit.at.off(n, x, off);
        return -(off[0] * off[0] + off[1] * off[1]);
    }
};
// A node's number where the quad it is the first of has a corner, all its nodes pulled, that is closed or turned over
// where they are pulled to (the least: the first such); else more than any.
template<class Shapes> struct FlatFitSeamTurned {
    FlatFit<Shapes> fit;
    VC_WINDING_FIELD_FN double operator()(int64_t n) const {
        const int64_t k = flatPart(fit.parts, fit.count, n);
        int64_t r, c;
        if (!flatLocal(fit.parts[k], n - fit.parts[k].first, r, c) || r + 1 >= fit.parts[k].grid.rows || c + 1 >= fit.parts[k].grid.columns) return 1e300;
        for (int which = 0; which < 4; ++which) {
            double t[3], none[2];
            int64_t of[3];
            bool turned;
            fit.nodes(k, r, c, which, of);
            if (of[0] < 0 || of[1] < 0 || of[2] < 0) continue;
            if (!(fit.at.pulled(of[0]) > 0) || !(fit.at.pulled(of[1]) > 0) || !(fit.at.pulled(of[2]) > 0) || !fit.shapes.shape(k, r, c, which, t)) continue;
            flatCorner(fit.at.ref + 2 * of[0], fit.at.ref + 2 * of[1], fit.at.ref + 2 * of[2], fit.shapes.metric(k), t, -1, none, &turned);
            if (turned) return double(n);
        }
        return 1e300;
    }
};
// How far a pulled node is from where it is pulled to (points; 0 at the others).
template<class Shapes> struct FlatFitFarAt {
    FlatFit<Shapes> fit; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { out[n] = sqrt(-FlatFitFar<Shapes>{fit}(n)); }
};
// 1 at the nodes FlatFitSeamTurned finds, else 0.
template<class Shapes> struct FlatFitSeamTurnedAt {
    FlatFit<Shapes> fit; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { out[n] = FlatFitSeamTurned<Shapes>{fit}(n) < 1e300 ? 1. : 0.; }
};
// Seams' samples: per sample its seam and its number among that seam's samples.
using FlatSamples = std::vector<std::pair<int64_t, int64_t>>;
// The fitted positions less `ref`.
template<class Shapes> struct FlatFitOff {
    FlatFit<Shapes> fit; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        double x[2];
        fit.position(n, x);
        fit.at.off(n, x, out + 2*n);
    }
};
// The sections' maps' shapes: the frame's quads between the nodes (`spacing` flat points a side), on the sections'
// own grids under their metrics.
struct FlatFrameShapes {
    using Nodes = FlatFrameNodes;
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
    FlatMaps maps; double* out; int64_t from = 0;  // the nodes from `from` on, `out` from the first of them
    VC_WINDING_FIELD_FN void operator()(int64_t i) const {
        const int64_t n = i + from, k = flatPart(maps.parts, maps.count, n), local = n - maps.parts[k].first, r = local / maps.parts[k].grid.columns, c = local % maps.parts[k].grid.columns;
        double* o = out + 6 * i;
        for (int j = 0; j < 6; ++j) o[j] = 0;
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
            o[part] += 1;
            if (turned || energy - 4 >= 1) o[part + 1] += 1;
            if (turned) o[part + 2] += 1;
        }
    }
};
// FlatMapCheck's numbers of a section's map: `corners`, `off`, `turned` of the seam's part and of the fitted part;
// where the corners off are: rows and columns of the frame (-1: none).
struct FlatMapChecked { int64_t corners[2] = {0, 0}, off[2] = {0, 0}, turned[2] = {0, 0}, rows[2] = {-1, -1}, columns[2] = {-1, -1}; };

// The most flat points between the nodes of the finest grids.
constexpr int64_t flatCell = 4;
// The frame's points as laid out (`points`: FlatPart, of one part; a dense frame or tiles of it): the stitched surface
// at them; `valid`: what each is read from (flatJoined), 0 where there is none, at no point of the layout, or beyond
// the frame (`frame`: its rows and columns).
struct FlatRead {
    FlatMaps maps; FlatPart points; SeamGrid frame; float* xyz; uint8_t* valid;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        int64_t r, c;
        const bool in = flatLocal(points, n, r, c);
        const double flat[2] = {double(r), double(c)};
        double p[3];
        uint8_t source = 0;
        valid[n] = in && r < frame.rows && c < frame.columns && maps.point(flat, p, &source) ? source : 0;
        for (int k = 0; k < 3; ++k) xyz[3*n + k] = valid[n] ? float(p[k]) : 0.f;
    }
};
// The output's map: the unknowns are where on the output every point of the frame with a point of the stitched
// surface lies (rows and columns of the output, from the frame's own). It is a FlatFit over a grid of the frame's
// points: a corner's true shape is the one of its three points on the stitched surface, in steps (none where the
// three are not joined: flatJoined), the positions' metric the plain one. The set of nodes and of corners is the same
// at every step, a node at the surface's end only has fewer corners; the output has no size while the fit runs.
// The stitched surface is read once, at all of the frame's points (`xyz`, `valid`: FlatRead's, laid out as `points`):
// the sections and their maps are not read after that. The grid's node at row r and column c (`nodes`: their layout,
// FlatPart, of one part) is the point at row r `every`, column c `every`.
template<class T> struct FlatSheetNodes;
template<class T> struct FlatSheetShapes {
    using Nodes = FlatSheetNodes<T>;
    FlatPart nodes, points; int64_t every; const float* xyz; const uint8_t* valid; double step; double plain[3];
    // The frame's point (of `xyz`, `valid`) at a row and column of the nodes; -1: none.
    VC_WINDING_FIELD_FN int64_t point(int64_t r, int64_t c) const { return flatIndex(points, r * every, c * every); }
    // The frame's point that node n is; -1: none.
    VC_WINDING_FIELD_FN int64_t point(int64_t n) const { int64_t r, c; return flatLocal(nodes, n, r, c) ? point(r, c) : -1; }
    VC_WINDING_FIELD_FN bool shape(int64_t, int64_t r, int64_t c, int which, double* t) const {
        const int64_t quad[4] = {point(r, c), point(r, c + 1), point(r + 1, c), point(r + 1, c + 1)};
        int64_t of[3];
        for (int i = 0; i < 3; ++i) { of[i] = quad[flatCornerNode(which, i)]; if (of[i] < 0) return false; }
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
// The nodes of the output's map's fit (`part`: their layout, of one part; `every`: FlatSheetShapes'): a node's
// position is its own place on the frame, what the descent moved it by (`moved`, in T) and `origin` (two numbers;
// none: nothing): in single precision a part of the frame has its moves less those of a place near it, which is
// `origin`. The nodes of the part's first `fixed` columns are held where they are. None is pulled.
template<class T> struct FlatSheetNodes {
    using Number = T;
    FlatPart part; int64_t every, fixed; const T* moved; const double* origin;
    VC_WINDING_FIELD_FN bool held(int64_t n) const { int64_t r, c; return fixed > 0 && flatLocal(part, n, r, c) && c - part.from < fixed; }
    VC_WINDING_FIELD_FN bool held(int64_t, int64_t c) const { return c - part.from < fixed; }
    VC_WINDING_FIELD_FN double pulled(int64_t) const { return 0; }
    VC_WINDING_FIELD_FN void position(int64_t n, double* x) const { int64_t r = 0, c = 0; flatLocal(part, n, r, c); position(n, r, c, x); }
    VC_WINDING_FIELD_FN void position(int64_t n, int64_t r, int64_t c, double* x) const {
        const double own[2] = {double(r * every), double(c * every)};
        for (int i = 0; i < 2; ++i) x[i] = own[i] + (origin ? origin[i] : 0.) + double(moved[2*n + i]);
    }
    VC_WINDING_FIELD_FN void off(int64_t, const double*, double* by) const { by[0] = by[1] = 0; }
};
// The output's map's fit over a part of the frame with all its points, in single precision.
using FlatSheet = FlatFit<FlatSheetShapes<float>>;
// Two numbers per node from one layout's nodes to another's at the same rows and columns (FlatPart; of one part
// each), less `less` (two numbers; none: nothing), at the columns from `begin` to before `end` alone. The pass goes
// over the nodes of `walk` (0: `in`'s, 1: `out`'s); where the other layout has no node, nothing (`out` walked: 0).
template<class In, class Out> struct FlatMove {
    const In* in; FlatPart inPart; Out* out; FlatPart outPart; int walk; int64_t begin, end; const In* less = nullptr;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        int64_t r, c;
        if (!flatLocal(walk ? outPart : inPart, n, r, c)) { if (walk) out[2*n] = out[2*n + 1] = Out(0); return; }
        if (c < begin || c >= end) return;
        const int64_t from = walk ? flatIndex(inPart, r, c) : n, to = walk ? n : flatIndex(outPart, r, c);
        if (to < 0) return;
        for (int x = 0; x < 2; ++x) out[2*to + x] = from < 0 ? Out(0) : Out(in[2*from + x] - (less ? less[x] : In(0)));
    }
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
VC_WINDING_FIELD_FN bool flatSheetTriangle(const FlatSheet& fit, int64_t n, int which, int64_t* of, double (*x)[2]) {
    const FlatPart& g = fit.shapes.nodes;
    int64_t r, c;
    double t[3];
    if (!flatLocal(g, n, r, c) || r + 1 >= g.grid.rows || c + 1 >= g.grid.columns || !fit.shapes.shape(0, r, c, which, t) || !(t[0] * t[2] - t[1] * t[1] > 0)) return false;
    fit.nodes(0, r, c, which, of);
    if (of[0] < 0 || of[1] < 0 || of[2] < 0) return false;
    for (int i = 0; i < 3; ++i) fit.position(of[i], x[i]);
    return true;
}
// Of the output's map at a node. `what` 0: of the node and the next along its row and along its column, where joined,
// the squared difference from 1 of their distance on the stitched surface, in steps, over their distance on the
// output; 1: how many such pairs. 2 to 5, where the node has a point (else more than any): its output row, less it,
// its output column, less it. 6: less the most rows or columns its two triangles span on the output. `owned`: 0 and 1
// are nothing at the nodes from that column of the frame on (they are another part's).
struct FlatSheetTold {
    FlatSheet fit; int what; int64_t owned;
    VC_WINDING_FIELD_FN double operator()(int64_t n) const {
        int64_t r, c;
        const bool in = flatLocal(fit.shapes.nodes, n, r, c);
        const int64_t here = in ? fit.shapes.point(r, c) : -1;
        double x[3][2];
        if (what >= 2 && what <= 5) {
            if (here < 0 || !fit.shapes.valid[here]) return 1e300;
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
        if (here < 0 || c >= owned) return 0;
        fit.position(n, x[0]);
        for (int way = 0; way < 2; ++way) {
            const int64_t m = fit.node(0, r + way, c + 1 - way), there = m < 0 ? -1 : fit.shapes.point(m);
            if (there < 0 || !flatJoined(fit.shapes.valid[here], fit.shapes.valid[there])) continue;
            fit.position(m, x[1]);
            double length = 0;
            for (int i = 0; i < 3; ++i) length += (double(fit.shapes.xyz[3*here + i]) - double(fit.shapes.xyz[3*there + i])) * (double(fit.shapes.xyz[3*here + i]) - double(fit.shapes.xyz[3*there + i]));
            const double flat = sqrt((x[1][0] - x[0][0]) * (x[1][0] - x[0][0]) + (x[1][1] - x[0][1]) * (x[1][1] - x[0][1]));
            if (!(flat > 1e-12)) continue;
            const double off = sqrt(length) / (fit.shapes.step * flat) - 1;
            total += what ? 1. : off * off;
        }
        return total;
    }
};
// The output's points (`window` rows and columns from row `low[0]`, column `low[1]` on) that lie in the triangles of
// the quad a node of the output's map is the first of: the stitched surface there (`xyz`: between the triangle's
// three points as the map is) and what it is read from (`valid`: the nearest of the three's, flatJoined; 0 is left
// where no triangle has the point). A point on the edge of two triangles is either's: the map and the surface are
// the same on both.
struct FlatSheetOwn {
    FlatSheet fit; SeamGrid window; int64_t low[2]; float* xyz; uint8_t* valid;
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
                if (!flatWeights(x, point, w)) continue;
                const int64_t at = i * window.columns + j, from[3] = {fit.shapes.point(of[0]), fit.shapes.point(of[1]), fit.shapes.point(of[2])};
                for (int k = 0; k < 3; ++k) xyz[3*at + k] = float(w[0] * double(fit.shapes.xyz[3*from[0] + k]) + w[1] * double(fit.shapes.xyz[3*from[1] + k]) + w[2] * double(fit.shapes.xyz[3*from[2] + k]));
                valid[at] = fit.shapes.valid[from[w[0] >= w[1] && w[0] >= w[2] ? 0 : w[1] >= w[2] ? 1 : 2]];
            }
        }
    }
};

// `cell`: points between the nodes of the finest grids (at most flatCell); `start`: between those of the grids the
// sections' maps' first stage has in use. `spanSteps`: Adam steps of the sections' maps' pull at the first try,
// `surfaceSteps`: of the output's map. `rate`, `surfaceRate` (the sections' maps', the output's map's): an unknown's step in
// node spacings of its grid at most (the output's map's nodes: the frame's points) (coming in over a stage's first tenth, then less from step to step, nothing at
// its last). `step`: voxels between the flat
// output's points. `smooth`: the sections' maps' weight of the change of their step from node to node
// (FlatFit::smooth). `workers`: threads of the sections' maps' setting up. `start`: not in use. `piece` over 0: the output's
// map is solved in pieces (FlatPieces) of that many columns of the frame, each `overlap` columns into the one before,
// under grids with nodes `coarse` points apart over the whole frame, `rounds` times.
// `spill`: other devices for the output's map's whole-frame arrays (the stitched surface at the frame's points, the fine
// levels), read over the link between the devices (CudaBackend::far); none: all on the one device.
struct FlatOptions { int64_t cell = 4, start = 128; int spanSteps = 800, surfaceSteps = 200; double rate = .01, surfaceRate = .001, step = 1, smooth = 100; int workers = 1; int64_t piece = 0, overlap = 256, coarse = 4; int rounds = 1; std::vector<int> spill;
    // The sections' maps' file (flattenSections: read where it is there, else written; none: empty). Its name must
    // stand for all the maps come of (WindingSlab.cpp: by the seam cache's keys and these options).
    std::string mapCache; };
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
inline int64_t flatUnjoined(SeamGrid grid, FlatSources& source, size_t workers)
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
    // Every point's choice reads the sources as they are before any is left out: blocks of rows on the workers, the
    // points left out applied after all.
    constexpr int64_t block = 64;
    const size_t blocks = size_t((grid.rows + block - 1) / block);
    std::vector<std::vector<int64_t>> out(blocks);
    objects::parallelFor(blocks, workers, [&](size_t b) {
        for (int64_t r = int64_t(b) * block; r < std::min(grid.rows, int64_t(b + 1) * block); ++r) for (int64_t c = 0; c < grid.columns; ++c) {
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
            if (leave) out[b].push_back(r * grid.columns + c);
        }
    });
    int64_t count = 0;
    for (const auto& some : out) { for (const int64_t n : some) source[size_t(n)] = 0; count += int64_t(some.size()); }
    objects::parallelFor(blocks, workers, [&](size_t b) {
        for (size_t n = b * size_t(block * grid.columns); n < std::min(source.size(), (b + 1) * size_t(block * grid.columns)); ++n) source[n] = source[n] ? 1 : 0;
    });
    return count;
}

// What is done with a part of a solved output's map: its fit, its nodes, the frame's column its own end before
// (FlatSheetTold::owned), and which part it is (from 0 on). FlatWanted: whether a part is visited at all.
using FlatVisit = std::function<void(const FlatSheet&, int64_t, int64_t, int64_t)>;
using FlatWanted = std::function<bool(int64_t)>;

// Whether a slope pass met a corner closed or turned over (FlatFitSlope::seen).
template<class B> struct FlatSeen {
    B& backend; typename B::template Array<double> flag;
    explicit FlatSeen(B& backend) : backend(backend), flag(backend.template array<double>(1)) {}
    void clear() { backend.each(1, FlattenFill<double>{flag.data(), 0.}); }
    bool any() { double saw = 0; backend.fetch(flag, 1, &saw); return saw > 0; }
};

// A fit of the stitched surface's shapes (`fit`, whose nodes are `cell` points apart, laid out as `layout`) as a
// pyramid, from the frame's own points: `steps` Adam steps at `rate`; a corner that closes or turns over on the way (told by the slope pass of
// the step after): again with half the rate, flatTries times, then an error. `before`: called once the fit stands at
// the start. Returns the pyramid, whose places are the fit's `moved`.
template<class B, class T> std::unique_ptr<Pyramid<B, T>> flatSheetFit(B& backend, FlatFit<FlatSheetShapes<T>>& fit, const FlatTiles& layout, int64_t cell, int steps, double& rate, const std::string& name,
                                                                       const std::function<void()>& before, const std::function<void(const std::string&)>& tell)
{
    const int64_t nodes = layout.nodes();
    FlatSeen<B> seen(backend);
    const auto turned = [&] { return backend.sum(nodes, FlatFitEnergy<FlatSheetShapes<T>>{fit, 3}); };
    for (int tried = 1;; ++tried) {
        auto levels = std::make_unique<Pyramid<B, T>>(backend, layout, cell);
        fit.parts = (*levels)[0].parts.data(); fit.at.moved = (*levels)[0].places.data(); fit.shapes.nodes = fit.at.part = (*levels)[0].host[0];
        levels->integrate(0);
        if (tried == 1) {
            if (turned() > 0) throw std::runtime_error("flattenSections: the stitched surface has triangles closed or turned over on the frame before the " + name);
            if (before) before();
        }
        const int done = levels->descend(0, steps, rate, false, [&] { seen.clear(); backend.each(nodes, FlatFitSlope<FlatSheetShapes<T>>{fit, (*levels)[0].slope.data(), seen.flag.data()}); }, 1e300,
                                         [&](int) { return seen.any(); });
        const double now = turned();
        if (done == steps && !(now > 0)) return levels;
        const std::string why = std::to_string(int64_t(now)) + " corners closed or turned over by step " + std::to_string(done) + " at rate " + std::to_string(rate);
        if (tried >= flatTries) throw std::runtime_error("flattenSections: the " + name + " was not found in " + std::to_string(flatTries) + " tries; the last: " + why);
        if (tell) tell("flatten: " + name + ", try " + std::to_string(tried) + ": " + why + "; again with half the rate");
        rate *= .5;
    }
}

// How many columns at the start of a piece of the output's map are held at what the piece before left, in spacings of
// the coarse grids' nodes.
constexpr int64_t flatHeld = 2;
// The frame's points of the output's map in pieces are kept in tiles of this many points a side, those the sections'
// windows reach (FlatPieces::layout); the grids of its pyramids in tiles of as many nodes.
constexpr int64_t flatTile = 256;
// The output's map in pieces (FlatOptions::piece), for a frame too large for all its points to be unknowns of one
// descent. The map is the same sum of a pyramid of grids, split at the level whose nodes are `coarse` points apart:
// - the levels from there on (`wide`, in double) are over the whole frame. They are solved first against the frame's
//   points that are their finest nodes alone (the triangles between those), then again against all points, range by
//   range of the frame's columns: each step takes the slope from every range in turn;
// - the levels below (`fine`: what each adds, in single precision, over the whole frame) are solved piece by piece
//   under the wide ones as they stand: a piece is `piece` columns of the frame, `overlap` of them or more the piece
//   before's, whose first flatHeld * coarse columns stay as that one left them.
// A round: the pieces, then the wide levels against all points; `rounds` of them. Every pass lowers the same energy.
// The frame is taken up to the next coarse node (`padded`: no points there), its points in the tiles the sections'
// windows reach (`layouts[0]`: layout), every level's grid in those its finer one reads (FlatTiles::coarser): a node
// of no tile has no point and no slope, and never moves. `xyz`, `valid`: the stitched surface at the points
// (FlatSheetShapes). What a pass needs beyond those and the levels is one range's places and slopes (`work`).
template<class B> struct FlatPieces {
    B& backend; SeamGrid flat; const float* xyz; const uint8_t* valid; FlatOptions options; std::function<void(const std::string&)> tell;
    size_t depth = 0; SeamGrid padded;
    // Per level from the points to the coarse nodes: the layout over the whole frame, on the device (`parts`).
    std::vector<FlatTiles> layouts; std::vector<typename B::template Array<int64_t>> tables; std::vector<FlatPart> parts;
    std::vector<typename B::template Array<float>> fine;
    std::unique_ptr<Pyramid<B, double>> wide;
    FlatSeen<B> seen;
    // The most nodes a range's levels had so far (its room when it is made again).
    std::vector<int64_t> room;

    // `columns` columns of the frame with all their points from a coarse node on (at): the places there, from the
    // levels below the coarse ones as they stand, read where they are stored (`own`: copied, to be stepped, and
    // stored again), and the wide ones' places.
    struct Range {
        bool own; Pyramid<B, float> levels; int64_t first = 0; FlatSheet fit{};
        Range(FlatPieces& of, const FlatTiles& tiles, bool own) : own(own), levels(of.backend, tiles, 1, of.depth + 1, own ? 0 : of.depth, of.room) {
            if (levels.size() != of.depth + 1) throw std::logic_error("FlatPieces: a range without its coarse level");
        }
        // The columns from `from` on, the first `fixed` of them held.
        void at(FlatPieces& of, int64_t from, int64_t fixed) {
            first = from;
            for (size_t l = 0; l < of.depth; ++l) {
                if (own) of.backend.each(levels[l].nodes, FlatMove<float, float>{of.fine[l].data(), of.parts[l], levels[l].own.data(), levels[l].host[0], 1, INT64_MIN, INT64_MAX});
                else levels.lend(l, of.fine[l].data(), of.parts[l]);
            }
            // The origin: the wide levels' place at a node of the range's first column, the one nearest the middle row.
            const double* origin = (*of.wide)[0].places.data() + 2 * of.middle(first >> of.depth);
            fit = FlatSheet{{levels[0].host[0], of.parts[0], 1, of.xyz, of.valid, of.options.step, {1, 0, 1}}, levels[0].parts.data(), 1, {levels[0].host[0], 1, fixed, levels[0].places.data(), origin}, 0., 0.};
            levels.holdColumns(fixed);
            under(of);
        }
        // The wide levels' places as they are now.
        void under(FlatPieces& of) {
            of.backend.each(levels[of.depth].nodes, FlatMove<double, float>{(*of.wide)[0].places.data(), (*of.wide)[0].host[0], levels[of.depth].own.data(), levels[of.depth].host[0], 1, INT64_MIN, INT64_MAX, fit.at.origin});
            levels.integrate(0);
        }
        void store(FlatPieces& of) {
            for (size_t l = 0; l < of.depth; ++l) of.backend.each(levels[l].nodes, FlatMove<float, float>{levels[l].own.data(), levels[l].host[0], of.fine[l].data(), of.parts[l], 0, INT64_MIN, INT64_MAX});
        }
    };
    std::unique_ptr<Range> work;
    // The range of `columns` columns from `from` on (at: the caller's).
    Range& range(int64_t from, int64_t columns, bool own) {
        const FlatTiles tiles = layouts[0].window(from, from + columns);
        if (work && work->own == own && work->levels.fits(tiles)) { work->levels.relayout(tiles); return *work; }
        work.reset();
        FlatTiles g = tiles;
        for (size_t l = 0; l <= depth; ++l, g = g.coarser()) room[l] = std::max(room[l], g.nodes());
        work = std::make_unique<Range>(*this, tiles, own);
        return *work;
    }
    // The wide levels' node in a coarse column nearest the middle row (of the nearest column with one).
    std::vector<int64_t> middles;
    int64_t middle(int64_t column) {
        if (middles.empty()) {
            const FlatTiles& g = layouts[depth];
            const int64_t mid = g.grid.rows / 2;
            std::vector<int64_t> found(size_t(g.grid.columns), -1);
            for (int64_t c = 0; c < g.grid.columns; ++c) {
                if (!g.size) { found[size_t(c)] = g.index(mid, c); continue; }
                int64_t best = -1, far = INT64_MAX;
                for (int64_t i = 0; i < g.tileRows; ++i) if (g.there(i, c / g.size - g.tileFrom)) {
                    const int64_t r = std::clamp(mid, i * g.size, std::min((i + 1) * g.size, g.grid.rows) - 1);
                    if (std::abs(r - mid) < far) { far = std::abs(r - mid); best = g.index(r, c); }
                }
                found[size_t(c)] = best;
            }
            middles = found;
            for (int64_t c = 0; c < g.grid.columns; ++c) if (found[size_t(c)] < 0) {
                for (int64_t d = 1; d < g.grid.columns; ++d) {
                    if (c - d >= 0 && found[size_t(c - d)] >= 0) { middles[size_t(c)] = found[size_t(c - d)]; break; }
                    if (c + d < g.grid.columns && found[size_t(c + d)] >= 0) { middles[size_t(c)] = found[size_t(c + d)]; break; }
                }
                if (middles[size_t(c)] < 0) throw std::runtime_error("flattenSections: the output's map's coarse grids have no node");
            }
        }
        return middles[size_t(column)];
    }

    // The frame up to the next coarse node.
    static SeamGrid whole(SeamGrid flat, const FlatOptions& options) {
        if (options.coarse < 2 || (options.coarse & (options.coarse - 1)) || options.piece % options.coarse || options.overlap % options.coarse || options.overlap < 2 * flatHeld * options.coarse || options.piece < 2 * options.overlap || options.rounds < 1)
            throw std::invalid_argument("flattenSections: the output's map's pieces: the coarse nodes are a power of two points apart (2 or more), pieces and overlaps whole numbers of that, an overlap " +
                                        std::to_string(2 * flatHeld) + " of them or more, a piece two overlaps or more, and one round or more");
        return {(flat.rows + options.coarse - 2) / options.coarse * options.coarse + 1, (flat.columns + options.coarse - 2) / options.coarse * options.coarse + 1};
    }
    // The frame's points (up to the next coarse node) in the tiles of flatTile points the sections' windows reach.
    static FlatTiles layout(SeamGrid flat, const FlatOptions& options, const std::vector<FlatSection>& sections) {
        const SeamGrid padded = whole(flat, options);
        const int64_t tr = (padded.rows + flatTile - 1) / flatTile, tc = (padded.columns + flatTile - 1) / flatTile;
        std::vector<uint8_t> there(size_t(tr * tc), 0);
        for (const auto& s : sections) {
            const int64_t r1 = std::min(padded.rows, s.low[0] + s.window.rows) - 1, c1 = std::min(padded.columns, s.low[1] + s.window.columns) - 1;
            for (int64_t i = s.low[0] / flatTile; i <= r1 / flatTile; ++i) for (int64_t j = s.low[1] / flatTile; j <= c1 / flatTile; ++j) there[size_t(i * tc + j)] = 1;
        }
        return FlatTiles::of({padded.rows, padded.columns}, 0, flatTile, 0, tr, tc, there);
    }
    // What the output's map in pieces keeps on the devices (bytes; FlatPieces, Range, Pyramid, flatOutput): per
    // array its name and its bytes.
    static std::vector<std::pair<std::string, double>> plan(SeamGrid flat, const FlatOptions& options, const std::vector<FlatSection>& sections) {
        size_t depth = 0;
        while ((int64_t(1) << depth) < options.coarse) ++depth;
        std::vector<FlatTiles> levels{layout(flat, options, sections)};
        for (size_t l = 0; l < depth; ++l) levels.push_back(levels.back().coarser());
        double fine = 0, wide = 0, range = 0;
        for (size_t l = 0; l < depth; ++l) fine += 8. * double(levels[l].nodes());
        // The wide pyramid: own, places, slope, Adam's two and the start of all(), two doubles each.
        for (FlatTiles g = levels[depth];; g = g.coarser()) { wide += 96. * double(g.nodes()); if (g.grid.rows <= 2 && g.grid.columns - g.from <= 2) break; }
        // The largest range of the pieces: own, places, slope and Adam's two, two floats each, its levels to the coarse one.
        const int64_t columns = levels[0].grid.columns, size = std::min(options.piece, columns - 1);
        for (int64_t first = 0;;) {
            double here = 0;
            FlatTiles g = levels[0].window(first, first + size + 1);
            for (size_t l = 0; l <= depth; ++l, g = g.coarser()) here += 40. * double(g.nodes());
            range = std::max(range, here);
            if (first + size == columns - 1) break;
            first = std::min(first + size - options.overlap, columns - 1 - size);
        }
        return {{"the stitched surface at the frame's points", 12. * double(levels[0].nodes())}, {"what each is read from", double(levels[0].nodes())}, {"the fine levels", fine}, {"the wide levels", wide}, {"a range of the pieces", range}};
    }
    // `points`: the frame's points' layout (layout), on the device (`pointPart`).
    FlatPieces(B& backend, SeamGrid flat, const FlatTiles& points, const FlatPart& pointPart, const float* xyz, const uint8_t* valid, const FlatOptions& options, const std::function<void(const std::string&)>& tell)
        : backend(backend), flat(flat), xyz(xyz), valid(valid), options(options), tell(tell), padded(whole(flat, options)), seen(backend) {
        while ((int64_t(1) << depth) < options.coarse) ++depth;
        layouts.push_back(points); tables.emplace_back(); parts.push_back(pointPart);
        for (size_t l = 0; l < depth; ++l) {
            fine.push_back(backend.template far<float>(2 * layouts[l].nodes()));
            layouts.push_back(layouts[l].coarser());
            tables.push_back(backend.upload(layouts.back().table.empty() ? std::vector<int64_t>{0} : layouts.back().table));
            parts.push_back(layouts.back().part(0, tables.back().data()));
        }
        room.assign(depth + 1, 0);
        wide = std::make_unique<Pyramid<B, double>>(backend, layouts[depth], options.coarse);
        wide->integrate(0);
    }
    // The ranges of columns that make up the frame, each with the first column of the next (the last: all its columns
    // are its own); those `wanted` (all without it).
    void each(const FlatVisit& visit, const FlatWanted& wanted = {}) {
        int64_t index = 0;
        for (int64_t first = 0;; ++index) {
            const int64_t last = std::min(first + options.piece, padded.columns - 1);
            if (!wanted || wanted(index)) {
                Range& here = range(first, last - first + 1, false);
                here.at(*this, first, 0);
                visit(here.fit, here.levels[0].nodes, last == padded.columns - 1 ? padded.columns : last, index);
            }
            if (last == padded.columns - 1) return;
            first = last;
        }
    }
    double turned() { double total = 0; each([&](const FlatSheet& fit, int64_t nodes, int64_t, int64_t) { total += backend.sum(nodes, FlatFitEnergy<FlatSheetShapes<float>>{fit, 3}); }); return total; }
    // The wide levels against the frame's points at their finest nodes alone.
    void thin() {
        FlatFit<FlatSheetShapes<double>> fit{{FlatPart{}, parts[0], options.coarse, xyz, valid, options.step, {1, 0, 1}}, nullptr, 1, {FlatPart{}, options.coarse, 0, nullptr, nullptr}, 0., 0.};
        double rate = options.surfaceRate;
        wide.reset(); work.reset();
        wide = flatSheetFit(backend, fit, layouts[depth], options.coarse, options.surfaceSteps, rate, "output's map's coarse grids", {}, tell);
    }
    // The levels below the coarse ones, piece by piece (all pieces as many columns: the last starts where it ends at
    // the frame's end). Returns how many pieces.
    int pieces() {
        const int64_t size = std::min(options.piece, padded.columns - 1), span = padded.columns - 1;
        const int64_t expected = span <= size ? 1 : 1 + (span - size + (size - options.overlap) - 1) / (size - options.overlap);
        FlatProgress progress(tell, "output's map's pieces, steps", expected * options.surfaceSteps);
        int count = 0;
        for (int64_t first = 0;; ++count) {
            const int64_t last = first + size, held = first > 0 ? flatHeld * options.coarse : 0;
            double rate = options.surfaceRate;
            for (int tried = 1;; ++tried) {
                Range& here = range(first, size + 1, true);
                here.at(*this, first, held);
                const int64_t nodes = here.levels[0].nodes;
                const auto turned = [&] { return backend.sum(nodes, FlatFitEnergy<FlatSheetShapes<float>>{here.fit, 3}); };
                int64_t step = 0;
                const int done = here.levels.descend(0, options.surfaceSteps, rate, true, [&] { progress(int64_t(count) * options.surfaceSteps + step++); seen.clear(); backend.each(nodes, FlatFitSlope<FlatSheetShapes<float>>{here.fit, here.levels[0].slope.data(), seen.flag.data()}); },
                                                     1e300, [&](int) { return seen.any(); }, depth);
                const double now = turned();
                if (done == options.surfaceSteps && !(now > 0)) { here.store(*this); break; }
                const std::string why = std::to_string(int64_t(now)) + " corners closed or turned over by step " + std::to_string(done) + " at rate " + std::to_string(rate);
                if (tried >= flatTries) throw std::runtime_error("flattenSections: the output's map's piece from column " + std::to_string(first) + " was not found in " + std::to_string(flatTries) + " tries; the last: " + why);
                if (tell) tell("flatten: output's map's piece from column " + std::to_string(first) + ", try " + std::to_string(tried) + ": " + why + "; again with half the rate");
                rate *= .5;
            }
            if (last == padded.columns - 1) return count + 1;
            first = std::min(last - options.overlap, padded.columns - 1 - size);
        }
    }
    // The wide levels against all points: a step's slope at the coarse nodes comes range by range (all ranges as many
    // columns), from the points up to a coarse spacing either side of the coarse columns that are the range's. The
    // slope pass tells of the corners closed or turned over as the step before left them.
    void all() {
        const FlattenGrid coarse = layouts[depth].grid;
        const int64_t columns = options.piece / options.coarse, cells = std::min(columns + 1, coarse.columns - 1);
        std::vector<typename B::template Array<double>> start;
        for (size_t l = 0; l < wide->size(); ++l) { start.push_back(backend.template array<double>(2 * (*wide)[l].nodes)); backend.each(2 * (*wide)[l].nodes, FlattenCopy<double>{(*wide)[l].own.data(), start[l].data()}); }
        double rate = options.surfaceRate;
        for (int tried = 1;; ++tried) {
            FlatProgress progress(tell, "output's map's coarse grids against all points, try " + std::to_string(tried) + ", steps", options.surfaceSteps);
            int64_t step = 0;
            const int done = wide->descend(0, options.surfaceSteps, rate, false, [&] {
                progress(step++);
                seen.clear();
                // A coarse node no range reaches has no point near it: no slope.
                backend.each(2 * (*wide)[0].nodes, FlattenFill<double>{(*wide)[0].slope.data(), 0.});
                for (int64_t from = 0; from < coarse.columns; from += columns) {
                    const int64_t to = std::min(from + columns, coarse.columns), first = std::clamp<int64_t>(from - 1, 0, coarse.columns - 1 - cells);
                    Range& here = range(first * options.coarse, cells * options.coarse + 1, false);
                    here.at(*this, first * options.coarse, 0);
                    backend.each(here.levels[0].nodes, FlatFitSlope<FlatSheetShapes<float>>{here.fit, here.levels[0].slope.data(), seen.flag.data()});
                    for (size_t l = 1; l <= depth; ++l) backend.each(here.levels[l].nodes, FlattenRestrict<float>{here.levels[l - 1].parts.data(), here.levels[l].parts.data(), 1, here.levels[l - 1].slope.data(), here.levels[l].slope.data()});
                    backend.each(here.levels[depth].nodes, FlatMove<float, double>{here.levels[depth].slope.data(), here.levels[depth].host[0], (*wide)[0].slope.data(), (*wide)[0].host[0], 0, from, to});
                }
            }, 1e300, [&](int) { return seen.any(); });
            const double now = turned();
            if (done == options.surfaceSteps && !(now > 0)) return;
            const std::string why = std::to_string(int64_t(now)) + " corners closed or turned over by step " + std::to_string(done) + " at rate " + std::to_string(rate);
            if (tried >= flatTries) throw std::runtime_error("flattenSections: the output's map's coarse grids against all points were not found in " + std::to_string(flatTries) + " tries; the last: " + why);
            if (tell) tell("flatten: output's map's coarse grids against all points, try " + std::to_string(tried) + ": " + why + "; again with half the rate");
            rate *= .5;
            for (size_t l = 0; l < wide->size(); ++l) backend.each(2 * (*wide)[l].nodes, FlattenCopy<double>{start[l].data(), (*wide)[l].own.data()});
            wide->integrate(0);
        }
    }
};

// The output's map solved and the output read through it (FlatSheetShapes). The stitched surface is read at all of
// the frame's points first (`maps`: the sections' maps; `flat`: the frame's rows and columns; in pieces: at those of
// the tiles the sections' windows reach, `known`, FlatPieces::layout); then `release` is called: neither the maps nor
// the sections are read after it. All of the frame's points are unknowns of one descent (flatSheetFit), or the map is
// solved in pieces (FlatPieces). Fills `here` (lengths: the distances of points next to each other on the stitched
// surface, in steps, over those on the output) and `xyz`, `valid`: the output over all the map has points at;
// returns its rows and columns.
template<class B> SeamGrid flatOutput(B& backend, const FlatMaps& maps, const std::vector<FlatSection>& known, SeamGrid flat, const FlatOptions& options, FlatStage& here,
                                      const std::function<void(const std::string&)>& tell, FlatPoints& xyz, FlatSources& valid, const std::function<void()>& release)
{
    const SeamGrid frame = options.piece > 0 ? FlatPieces<B>::whole(flat, options) : flat;
    const FlatTiles points = options.piece > 0 ? FlatPieces<B>::layout(flat, options, known) : FlatTiles::dense({flat.rows, flat.columns});
    if (tell) tell("flatten: output's map, the frame: " + std::to_string(frame.rows) + " rows, " + std::to_string(frame.columns) + " columns (" + std::to_string(frame.rows * frame.columns) + " points), " +
                   std::to_string(points.nodes()) + " of them kept (" + (points.size ? "tiles of " + std::to_string(points.size) + " points a side the sections' windows reach" : std::string("all")) + ")");
    const auto table = backend.upload(points.table.empty() ? std::vector<int64_t>{0} : points.table);
    const FlatPart pointPart = points.part(0, table.data());
    // The frame's arrays may be on other devices (CudaBackend::far, FlatOptions::spill).
    auto sheet = backend.template far<float>(3 * points.nodes());
    auto source = backend.template far<uint8_t>(points.nodes());
    backend.each(points.nodes(), FlatRead{maps, pointPart, flat, sheet.data(), source.data()});
    // The pass is through before what it reads is let go.
    uint8_t none = 0;
    backend.fetch(source, 1, &none);
    if (release) release();

    std::function<void(const FlatVisit&, const FlatWanted&)> each;
    const auto sum = [&](int what) { double total = 0; each([&](const FlatSheet& fit, int64_t nodes, int64_t, int64_t) { total += backend.sum(nodes, FlatFitEnergy<FlatSheetShapes<float>>{fit, what}); }, {}); return total; };
    const auto told = [&](int what) { double total = 0; each([&](const FlatSheet& fit, int64_t nodes, int64_t owned, int64_t) { total += backend.sum(nodes, FlatSheetTold{fit, what, owned}); }, {}); return total; };
    const auto off = [&] { return std::sqrt(told(0) / std::max(1., told(1))); };
    const auto shapes = [&] { const double corners = sum(1); return std::to_string(sum(0) / std::max(1., corners)) + " a corner (of " + std::to_string(int64_t(corners)) + "; " + std::to_string(int64_t(sum(2))) + " off by 1 or more)"; };
    const auto before = [&] {
        here.off[0] = off();
        if (tell) tell("flatten: output's map, " + std::to_string(flat.rows * flat.columns) + " nodes, before: shapes off " + shapes());
    };
    here.spacing = 1; here.nodes = flat.rows * flat.columns; here.surface = true; here.steps = options.surfaceSteps;
    FlatSheet whole{{FlatPart{}, pointPart, 1, sheet.data(), source.data(), options.step, {1, 0, 1}}, nullptr, 1, {FlatPart{}, 1, 0, nullptr, nullptr}, 0., 0.};
    std::unique_ptr<Pyramid<B, float>> levels; std::unique_ptr<FlatPieces<B>> pieces;
    if (options.piece > 0) {
        pieces = std::make_unique<FlatPieces<B>>(backend, flat, points, pointPart, sheet.data(), source.data(), options, tell);
        each = [&](const FlatVisit& visit, const FlatWanted& wanted) { pieces->each(visit, wanted); };
        before();
        const auto timed = [&](const std::string& what, const std::function<void()>& pass) {
            const auto began = std::chrono::steady_clock::now();
            pass();
            const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
            if (tell) tell("flatten: output's map, " + what + ": " + std::to_string(took) + " s; lengths off " + std::to_string(off()) + ", shapes off " + shapes());
        };
        timed("coarse grids (nodes " + std::to_string(options.coarse) + " points apart) against their own points", [&] { pieces->thin(); });
        for (int round = 1; round <= options.rounds; ++round) {
            int count = 0;
            timed("round " + std::to_string(round) + ", pieces", [&] { count = pieces->pieces(); });
            if (tell) tell("flatten: output's map, round " + std::to_string(round) + ": " + std::to_string(count) + " pieces of " + std::to_string(std::min(options.piece, pieces->padded.columns - 1)) + " columns, " + std::to_string(options.overlap) + " or more shared");
            timed("round " + std::to_string(round) + ", coarse grids against all points", [&] { pieces->all(); });
        }
    } else {
        each = [&](const FlatVisit& visit, const FlatWanted& wanted) { if (!wanted || wanted(0)) visit(whole, points.nodes(), flat.columns, 0); };
        double rate = options.surfaceRate;
        levels = flatSheetFit(backend, whole, points, 1, options.surfaceSteps, rate, "output's map", before, tell);
    }
    here.off[1] = off();
    if (tell) tell("flatten: output's map, after: shapes off " + shapes() + ", " + std::to_string(int64_t(sum(3))) + " closed or turned over");
    // Where on the output the map's parts lie (`ends`: per part its first and last row and column there), and the
    // most rows or columns a triangle spans.
    std::vector<std::array<double, 4>> ends;
    double span = 0;
    each([&](const FlatSheet& fit, int64_t nodes, int64_t owned, int64_t) {
        ends.push_back({});
        for (int what = 2; what <= 5; ++what) ends.back()[size_t(what - 2)] = (what & 1 ? -1. : 1.) * backend.least(nodes, FlatSheetTold{fit, what, owned});
        span = std::max(span, -backend.least(nodes, FlatSheetTold{fit, 6, owned}));
    }, {});
    if (span > double(flatReach)) throw std::runtime_error("flattenSections: a triangle of the output's map spans " + std::to_string(span) + " rows or columns of the output");
    SeamGrid window; int64_t low[2];
    for (int axis = 0; axis < 2; ++axis) {
        double first = 1e300, last = -1e300;
        for (const auto& of : ends) if (of[size_t(2 * axis)] <= of[size_t(2 * axis + 1)]) { first = std::min(first, of[size_t(2 * axis)]); last = std::max(last, of[size_t(2 * axis + 1)]); }
        if (!(first <= last)) throw std::runtime_error("flattenSections: the maps have no point of the surfaces");
        low[axis] = int64_t(std::ceil(first));
        (axis ? window.columns : window.rows) = int64_t(std::floor(last)) - low[axis] + 1;
    }
    // The output is read by chunks of its columns (2^30 points at most), each from the parts that reach it, into
    // arrays on the devices for the frame's (FlatOptions::spill), copied out on the workers.
    const auto began = std::chrono::steady_clock::now();
    const auto since = [](std::chrono::steady_clock::time_point t) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); };
    const int64_t out = window.rows * window.columns, chunk = std::min(window.columns, std::max<int64_t>(1, (int64_t(1) << 30) / window.rows));
    xyz.resize(size_t(3 * out)); valid.resize(size_t(out));
    // Their memory taken on the workers (a first write is a page fault, one thread's alone in the fetch).
    {
        constexpr size_t block = size_t(1) << 24;
        const size_t points = size_t(out), blocks = (points + block - 1) / block;
        objects::parallelFor(blocks, size_t(options.workers), [&](size_t b) {
            const size_t first = b * block, n = std::min(block, points - first);
            std::fill_n(xyz.data() + 3 * first, 3 * n, 0.f); std::fill_n(valid.data() + first, n, uint8_t(0));
        });
    }
    const double sized = since(began);
    auto read = backend.template far<float>(3 * window.rows * chunk);
    auto readValid = backend.template far<uint8_t>(window.rows * chunk);
    // One chunk: fetched into the output itself.
    const bool single = chunk == window.columns;
    FlatPoints some(single ? 0 : size_t(3 * window.rows * chunk)); FlatSources someValid(single ? 0 : size_t(window.rows * chunk));
    double device = 0, copied = 0;
    int64_t chunks = 0;
    for (int64_t first = 0; first < window.columns; first += chunk, ++chunks) {
        auto t = std::chrono::steady_clock::now();
        const SeamGrid part{window.rows, std::min(chunk, window.columns - first)};
        const int64_t count = part.rows * part.columns;
        backend.each(3 * count, FlattenFill<float>{read.data(), 0.f});
        backend.each(count, FlattenFill<uint8_t>{readValid.data(), uint8_t(0)});
        each([&](const FlatSheet& fit, int64_t nodes, int64_t, int64_t) { backend.each(nodes, FlatSheetOwn{fit, part, {low[0], low[1] + first}, read.data(), readValid.data()}); },
             [&](int64_t index) { const auto& of = ends[size_t(index)]; return of[2] <= of[3] && of[3] >= double(low[1] + first) - 1 && of[2] <= double(low[1] + first + part.columns); });
        backend.fetch(read, size_t(3 * count), single ? xyz.data() : some.data()); backend.fetch(readValid, size_t(count), single ? valid.data() : someValid.data());
        device += since(t); t = std::chrono::steady_clock::now();
        if (single) continue;
        objects::parallelFor(size_t(part.rows), size_t(options.workers), [&](size_t r) {
            std::copy_n(some.data() + 3 * r * size_t(part.columns), size_t(3 * part.columns), xyz.data() + 3 * (r * size_t(window.columns) + size_t(first)));
            std::copy_n(someValid.data() + r * size_t(part.columns), size_t(part.columns), valid.data() + r * size_t(window.columns) + size_t(first));
        });
        copied += since(t);
    }
    if (tell) tell("flatten: output read: " + std::to_string(window.rows) + " rows, " + std::to_string(window.columns) + " columns in " + std::to_string(chunks) + " chunks of " + std::to_string(chunk) + " columns, " +
                   std::to_string(since(began)) + " s (the output's arrays made " + std::to_string(sized) + " s, the chunks on the devices " + std::to_string(device) + " s, copied out " + std::to_string(copied) + " s)");
    return window;
}

// The maps solved and the output read: `sections` on the backend, with their windows; `flat`, the frame's rows and
// columns. `xyz`, `valid`: the output, the part with points of the stitched surface (to the next `cell`-th point),
// less the points left out between sections that do not overlap (flatUnjoined; how many: the last stage's `unjoined`);
// returns its rows and columns. `checked`: per section, the check of its map (FlatMapCheck); a map with corners off
// is told as a warning, one with corners closed or turned over is an error. `release`: called once the stitched
// surface is read at the frame's points: the sections on the backend are not read after it (flatOutput), and may go.
// `cutSeam`: cuts seams' samples where their places are closed or turned over, or where the pull leaves nodes too far
// from them (see below; the reason: 0, 1); none: the first an error, the second tried again.
template<class B> SeamGrid flattenSections(B& backend, const FlatSection* sections, const std::vector<FlatSection>& known, SeamGrid flat, const FlatOptions& options,
                                           std::vector<FlatStage>& stages, std::vector<FlatMapChecked>& checked, const std::function<void(const std::string&)>& tell, FlatPoints& xyz, FlatSources& valid,
                                           const std::function<void()>& release = {}, const std::function<void(const FlatSamples&, int)>& cutSeam = {})
{
    if (options.cell < 1 || options.cell > flatCell) throw std::invalid_argument("flattenSections: the finest grids' nodes are not 1 to 4 points apart");
    const int64_t count = int64_t(known.size());
    const auto done = [&](FlatStage& here, std::chrono::steady_clock::time_point began) {
        here.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
        stages.push_back(here);
        if (tell) tell(std::string("flatten: ") + (here.surface ? "output's map" : "sections' maps") + ", nodes " + std::to_string(here.spacing) + " points apart, " + std::to_string(here.steps) + " steps, lengths off " +
                       std::to_string(here.off[0]) + " -> " + std::to_string(here.off[1]) + ", sections apart in the bands " + std::to_string(here.apart[0]) + " -> " + std::to_string(here.apart[1]) + " points, " + std::to_string(here.seconds) + " s");
    };

    // The sections' maps (FlatFit, batch by batch of sections). Held at the affine map: the nodes whose affine place
    // is within flatHeldBefore points of the next seam's shared part (FlatSection::kept: by a path over the
    // section's points; the last section's: per row from its window's middle column on, or flatLastRoom points after
    // its seam's band), and the first section's. A node of the part shared with the section before among them, or
    // whose seam's place is less than two nodes farther from the next seam's shared part (but in the last section):
    // an error, the two seams' parts meet. The nodes in the part shared with the section before start at the affine
    // map too (no corner is closed at the start, and none closes while the steps are small) and are pulled to the
    // seam's places, with a weight that grows from flatPull[0] to flatPull[1] over the first four fifths of the
    // steps; then they are held at those places for a quarter as many steps more. A corner that closes or turns over,
    // or a pulled node left more than flatNear points from its place: again from the affine map with twice the steps
    // and, for a corner, half the rate; flatTries times, then an error. The seam's places themselves closed or
    // turned over: an error at once (no map has them).
    std::vector<FlattenGrid> windows; std::vector<FlatPart> grids; int64_t total = 0;
    for (const FlatSection& s : known) { const SeamGrid finest = seamNodeGrid(s.window, options.cell); windows.push_back({finest.rows, finest.columns}); grids.push_back({total, windows.back()}); total += finest.rows * finest.columns; }
    auto parts = backend.upload(grids);
    // Batches of sections (flatBatchNodes nodes at most, one section at least), fitted one after the other: no term of
    // the fit couples two sections' maps (a section's seam's places come of the section before's affine map and the
    // seam's shift, its nodes held for the next seam are held at its own affine map, and its corners are its own), so
    // the batches' fits are those of all sections at once. `first`, `nodes`: a batch's first node and how many.
    std::vector<std::array<int64_t, 2>> batches;
    const auto end = [&](int64_t k) { return grids[size_t(k)].first + grids[size_t(k)].grid.rows * grids[size_t(k)].grid.columns; };
    for (int64_t k = 0; k < count;) { int64_t e = k + 1; while (e < count && end(e) - grids[size_t(k)].first <= flatBatchNodes) ++e; batches.push_back({k, e}); k = e; }
    const auto slice = [&](const std::vector<double>& v, int64_t first, int64_t nodes, int64_t per) { return backend.upload(std::vector<double>(v.begin() + per * first, v.begin() + per * (first + nodes))); };
    // A batch's grids, numbered from its first node.
    const auto partsOf = [&](const std::array<int64_t, 2>& b) { std::vector<FlatPart> p; for (int64_t k = b[0]; k < b[1]; ++k) p.push_back({grids[size_t(k)].first - grids[size_t(b[0])].first, grids[size_t(k)].grid}); return p; };
    // A node's section, row and column of the frame, from its number.
    const auto told = [&](int64_t n) {
        const int64_t k = flatPart(grids.data(), count, n), local = n - grids[size_t(k)].first;
        return "section " + std::to_string(k) + " (in order) at frame row " + std::to_string(known[size_t(k)].low[0] + local / grids[size_t(k)].grid.columns * options.cell) + ", column " + std::to_string(known[size_t(k)].low[1] + local % grids[size_t(k)].grid.columns * options.cell);
    };
    std::vector<double> placesHost(size_t(2 * total), 0.);
    std::vector<uint8_t> inSeam(size_t(total), 0);
    // The seam's samples cut (cutSeam) per reason, as the maps' file has them.
    std::array<FlatSamples, 2> dropped;
    // The maps' file (FlatOptions::mapCache): the nodes' corrections, which are in the seam's part, and the samples
    // cut; read, the cuts are made again (cutSeam) and the fit is not run.
    constexpr uint64_t mapVersion = 1;
    bool mapRead = false;
    if (!options.mapCache.empty()) {
        std::ifstream in(options.mapCache, std::ios::binary);
        uint64_t version = 0, nodes = 0;
        if (in) { in.read(reinterpret_cast<char*>(&version), 8); in.read(reinterpret_cast<char*>(&nodes), 8); }
        if (in && version == mapVersion && nodes == uint64_t(total)) {
            in.read(reinterpret_cast<char*>(placesHost.data()), std::streamsize(placesHost.size() * sizeof(double)));
            in.read(reinterpret_cast<char*>(inSeam.data()), std::streamsize(inSeam.size()));
            for (auto& d : dropped) { uint64_t n = 0; in.read(reinterpret_cast<char*>(&n), 8); if (!in || n > uint64_t(total) * 4) break; d.resize(n); in.read(reinterpret_cast<char*>(d.data()), std::streamsize(n * sizeof(d[0]))); }
            mapRead = bool(in);
            if (!mapRead) { placesHost.assign(placesHost.size(), 0.); inSeam.assign(inSeam.size(), 0); for (auto& d : dropped) d.clear(); }
        }
        if (mapRead) {
            if (tell) tell("flatten: sections' maps read from " + options.mapCache);
            for (int reason = 0; reason < 2; ++reason) if (!dropped[size_t(reason)].empty()) {
                if (!cutSeam) throw std::runtime_error("flattenSections: the maps' file " + options.mapCache + " has seams' samples cut, and no seam is cut here (flatCutSeam)");
                cutSeam(dropped[size_t(reason)], reason);
            }
        }
    }
    if (!mapRead) {
        const auto began = std::chrono::steady_clock::now();
        std::vector<double> ref(size_t(2 * total), 0.), target(size_t(2 * total), 0.), rule(size_t(2 * total), 0.), ruleHeld(size_t(2 * total), 0.), at(size_t(5 * total));
        for (const auto& b : batches) {
            const int64_t first = grids[size_t(b[0])].first, nodes = end(b[1] - 1) - first;
            auto held = backend.template array<double>(5 * nodes);
            backend.each(nodes, FlatHeld{FlatMaps{sections, parts.data(), count, nullptr, double(options.cell)}, held.data(), first});
            backend.fetch(held, size_t(5 * nodes), at.data() + 5 * first);
        }

        // Per section: the least room (points, FlatSection::kept) the part shared with the section before leaves to
        // the part held for the next seam; less than two nodes', or a node in both: its row.
        std::vector<double> room(size_t(count), HUGE_VAL);
        std::vector<int64_t> met(size_t(count), -1);
        objects::parallelFor(size_t(count), size_t(std::max(1, options.workers)), [&](size_t k) {
            const FlatSection& s = known[k];
            const FlattenGrid g = grids[k].grid;
            const bool last = int64_t(k) + 1 == count;
            // The last section: per row the last node in the seam before, and that of the rows within flatLastRoom points of it.
            const int64_t near = (flatLastRoom + options.cell - 1) / options.cell;
            std::vector<int64_t> own(size_t(g.rows), -1), nearby(size_t(g.rows), -1);
            if (last) {
                for (int64_t r = 0; r < g.rows; ++r) for (int64_t c = g.columns; c-- > 0;) if (at[5*size_t(grids[k].first + r * g.columns + c) + 2] > 1) { own[size_t(r)] = c; break; }
                for (int64_t r = 0; r < g.rows; ++r) for (int64_t d = std::max<int64_t>(0, r - near); d <= std::min(g.rows - 1, r + near); ++d) nearby[size_t(r)] = std::max(nearby[size_t(r)], own[size_t(d)]);
            }
            for (int64_t r = 0; r < g.rows; ++r) {
                const size_t row = size_t(grids[k].first + r * g.columns);
                // The last section's row: its first node held (the columns: none).
                int64_t from = g.columns; const int64_t shared = nearby[size_t(r)];
                if (last) from = std::max(int64_t(std::ceil(.5 * double(s.window.columns - 1) / double(options.cell))), shared < 0 ? 0 : shared + near);
                for (int64_t c = 0; c < g.columns; ++c) {
                    const size_t n = row + size_t(c);
                    const double flat[2] = {double(s.low[0] + r * options.cell), double(s.low[1] + c * options.cell)};
                    const bool seam = at[5*n + 2] > 1, kept = !last && at[5*n + 3] <= double(flatHeldBefore), held = at[5*n + 2] > 0 || kept || (last && c >= from);
                    if (seam && !last && k > 0) {
                        const double left = at[5*n + 4] - double(flatHeldBefore);
                        room[k] = std::min(room[k], left);
                        if ((kept || left < double(2 * options.cell)) && met[k] < 0) met[k] = r;
                    }
                    inSeam[n] = seam;
                    for (int x = 0; x < 2; ++x) { ref[2*n + x] = s.back[x][0] * flat[0] + s.back[x][1] * flat[1] + s.backAt[x]; target[2*n + x] = ref[2*n + x] + (seam ? at[5*n + x] : 0.); }
                    rule[2*n] = held && !seam ? 1. : 0.; ruleHeld[2*n] = held ? 1. : 0.;
                    rule[2*n + 1] = ruleHeld[2*n + 1] = seam ? 1. : 0.;
                }
            }
        });
        {
            std::string all, rooms;
            for (int64_t k = 1; k + 1 < count; ++k) {
                if (met[size_t(k)] >= 0) all += (all.empty() ? "" : "\n") + std::string("flattenSections: in section ") + std::to_string(k) + " (in order) the band of the seam before meets the part held for the next seam (room " + std::to_string(room[size_t(k)]) + " points at least, by a path over the section's points; first at frame row " + std::to_string(known[size_t(k)].low[0] + met[size_t(k)] * options.cell) + "): the seams are not apart (seamGap)";
                if (std::isfinite(room[size_t(k)])) rooms += (rooms.empty() ? "" : ", ") + std::to_string(int64_t(room[size_t(k)]));
            }
            if (!all.empty()) throw std::runtime_error(all);
            if (tell && !rooms.empty()) tell("flatten: sections' maps, least room between the seam before and the part held for the next seam, points, per section between two seams: " + rooms);
        }
        // Seam's nodes taken out of the seam (`cutSeam`, its reason: 0 closed or turned over, 1 too far): neither
        // pulled nor held there, free as the nodes beyond the seam; and the samples of the seam before around them
        // (those FlatSection::gone reads there) cut (cutSeam marks them in the seams' cuts: the stitched surface has no
        // point there).
        const auto drop = [&](const std::vector<int64_t>& nodes, int reason) {
            const FlatMaps none{};
            FlatSamples samples;
            for (const int64_t n : nodes) {
                if (!inSeam[size_t(n)]) continue;
                inSeam[size_t(n)] = 0;
                for (int x = 0; x < 2; ++x) target[2*n + x] = ref[2*n + x];
                rule[2*n] = ruleHeld[2*n] = rule[2*n + 1] = ruleHeld[2*n + 1] = 0.;
                const int64_t s = flatPart(grids.data(), count, n), local = n - grids[size_t(s)].first, columns = grids[size_t(s)].grid.columns;
                const FlatSection& a = known[size_t(s - 1)];
                const double flat[2] = {double(known[size_t(s)].low[0] + local / columns * options.cell), double(known[size_t(s)].low[1] + local % columns * options.cell)};
                double theirs[2];
                none.affine(a, flat, theirs);
                if (!(theirs[0] >= 0) || !(theirs[1] >= double(a.origin)) || theirs[0] > double((a.samples.rows - 1) * a.stride) || theirs[1] > double(a.origin + (a.samples.columns - 1) * a.stride)) continue;
                const int64_t i = a.around(theirs);
                for (const int64_t j : {i, i + 1, i + a.samples.columns, i + a.samples.columns + 1}) samples.push_back({s - 1, j});
            }
            std::sort(samples.begin(), samples.end());
            samples.erase(std::unique(samples.begin(), samples.end()), samples.end());
            cutSeam(samples, reason);
            dropped[size_t(reason)].insert(dropped[size_t(reason)].end(), samples.begin(), samples.end());
        };
        int64_t fitted = 0;
        for (size_t batch = 0; batch < batches.size(); ++batch) {
            const auto& b = batches[batch];
            const int64_t first = grids[size_t(b[0])].first, nodes = end(b[1] - 1) - first, sectionsHere = b[1] - b[0];
            const auto here = backend.upload(partsOf(b));
            const std::vector<FlattenGrid> windowsHere(windows.begin() + b[0], windows.begin() + b[1]);
            const FlatSection* sectionsAt = sections + b[0];
            const std::string name = "sections' maps, batch " + std::to_string(batch + 1) + " of " + std::to_string(batches.size()) + " (sections " + std::to_string(b[0]) + " to " + std::to_string(b[1] - 1) + " in order, " + std::to_string(nodes) + " nodes)";
            // The seam's places closed or turned over (no map has them; FlatFitSeamTurned on the places as targets):
            // with `cutSeam`, every node of such a quad taken out of the seam (drop) before the fit. A quad counts only
            // where all its nodes are the seam's, so none is left. Else an error.
            {
                const auto targets = slice(target, first, nodes, 2), bases = slice(ref, first, nodes, 2), pulls = slice(rule, first, nodes, 2);
                const FlatFit<FlatFrameShapes> placed{{sectionsAt, double(options.cell)}, here.data(), sectionsHere, {bases.data(), nullptr, pulls.data(), targets.data()}, 0., options.smooth};
                if (const double at0 = backend.least(nodes, FlatFitSeamTurned<FlatFrameShapes>{placed}); at0 < double(nodes)) {
                    if (!cutSeam) throw std::runtime_error("flattenSections: the seam's places of " + told(first + int64_t(at0)) + " are closed or turned over: no map has them");
                    auto found = backend.template array<double>(nodes);
                    backend.each(nodes, FlatFitSeamTurnedAt<FlatFrameShapes>{placed, found.data()});
                    std::vector<double> turned(static_cast<size_t>(nodes));
                    backend.fetch(found, turned.size(), turned.data());
                    std::vector<int64_t> drops;
                    for (int64_t m = 0; m < nodes; ++m) if (turned[size_t(m)] > 0) {
                        const int64_t n = first + m, columns = grids[size_t(flatPart(grids.data(), count, n))].grid.columns;
                        for (const int64_t d : {n, n + 1, n + columns, n + columns + 1}) drops.push_back(d);
                    }
                    drop(drops, 0);
                }
            }
            auto affine = slice(ref, first, nodes, 2), to = slice(target, first, nodes, 2), rules = slice(rule, first, nodes, 2), rulesHeld = slice(ruleHeld, first, nodes, 2);
            // The pulled fit: from the affine map, pulled to the seam's places. The held one: the seam's nodes at their places.
            FlatFit<FlatFrameShapes> pulled{{sectionsAt, double(options.cell)}, here.data(), sectionsHere, {affine.data(), nullptr, rules.data(), to.data()}, 0., options.smooth};
            FlatFit<FlatFrameShapes> fit{{sectionsAt, double(options.cell)}, here.data(), sectionsHere, {to.data(), nullptr, rulesHeld.data(), affine.data()}, 0., options.smooth};
            int steps = std::max(5, options.spanSteps); double rate = options.rate;
            for (int tried = 1;; ++tried) {
                Pyramid<B, float> levels(backend, windowsHere, options.cell);
                pulled.at.moved = fit.at.moved = levels[0].places.data();
                levels.hold(rules.data(), 2);
                levels.integrate(0);
                const auto sum = [&](const FlatFit<FlatFrameShapes>& of, int what) { return backend.sum(nodes, FlatFitEnergy<FlatFrameShapes>{of, what}); };
                const auto closed = [&](const FlatFit<FlatFrameShapes>& of) { return [&](int done) { return done % 10 == 0 && sum(of, 3) > 0; }; };
                std::string why; bool corner = false;
                // Where FlatFitEnergy's `what` is over nothing first, and at how many nodes.
                const auto where = [&](const FlatFit<FlatFrameShapes>& of, int what) {
                    return " (at " + std::to_string(int64_t(sum(of, what))) + " nodes, the first in " + told(first + int64_t(backend.least(nodes, FlatFitWhere<FlatFrameShapes>{of, what}))) + ")";
                };
                const int ramp = steps * 4 / 5, after = std::max(5, steps / 4);
                int step = 0;
                FlatProgress progress(tell, name + ", try " + std::to_string(tried) + ", steps of the pull and the hold", steps + after);
                int done = levels.descend(0, steps, rate, true, [&] {
                    progress(step);
                    pulled.pull = flatPull[0] * std::pow(flatPull[1] / flatPull[0], std::min(1., double(step++) / double(ramp)));
                    backend.each(nodes, FlatFitSlope<FlatFrameShapes>{pulled, levels[0].slope.data()});
                }, 1e300, closed(pulled));
                double far = 0;
                if (done < steps || sum(pulled, 3) > 0) { corner = true; why = "a corner closed or turned over by step " + std::to_string(done) + " of the pull" + where(pulled, 3); }
                else if (far = std::sqrt(-backend.least(nodes, FlatFitFar<FlatFrameShapes>{pulled})); far > flatNear) {
                    // With `cutSeam`: the nodes the pull left more than flatNear from their places taken out of the seam
                    // (drop), at once; else again.
                    if (cutSeam) {
                        auto found = backend.template array<double>(nodes);
                        backend.each(nodes, FlatFitFarAt<FlatFrameShapes>{pulled, found.data()});
                        std::vector<double> off(static_cast<size_t>(nodes));
                        backend.fetch(found, off.size(), off.data());
                        std::vector<int64_t> drops;
                        for (int64_t m = 0; m < nodes; ++m) if (off[size_t(m)] > flatNear) drops.push_back(first + m);
                        drop(drops, 1);
                        to = slice(target, first, nodes, 2); rules = slice(rule, first, nodes, 2); rulesHeld = slice(ruleHeld, first, nodes, 2);
                        pulled.at.rule = rules.data(); pulled.at.ref = to.data(); fit.at.base = to.data(); fit.at.rule = rulesHeld.data();
                        far = std::sqrt(-backend.least(nodes, FlatFitFar<FlatFrameShapes>{pulled}));
                    } else why = "the pull left a node " + std::to_string(far) + " points from the seam's place" + where(pulled, 7);
                }
                if (why.empty()) {
                    levels.hold(rulesHeld.data(), 2);
                    if (sum(fit, 3) > 0) { corner = true; why = "a corner closed or turned over as the seam's nodes were held" + where(fit, 3); }
                    else if (done = levels.descend(0, after, rate, true, [&] { progress(step++); backend.each(nodes, FlatFitSlope<FlatFrameShapes>{fit, levels[0].slope.data()}); }, 1e300, closed(fit)); done < after || sum(fit, 3) > 0) { corner = true; why = "a corner closed or turned over by step " + std::to_string(done) + " with the seam's nodes held" + where(fit, 3); }
                }
                const std::string with = std::to_string(steps) + " steps, rate " + std::to_string(rate);
                if (why.empty()) {
                    auto out = backend.template array<double>(2 * nodes);
                    backend.each(nodes, FlatFitOff<FlatFrameShapes>{fit, out.data()});
                    backend.fetch(out, size_t(2 * nodes), placesHost.data() + 2 * first);
                    fitted += nodes;
                    const double corners = sum(fit, 1);
                    if (tell) tell("flatten: " + name + ", nodes " + std::to_string(options.cell) + " points apart, try " + std::to_string(tried) + ": " + with + " of the pull (left the seam's nodes " + std::to_string(far) + " points off at most), " + std::to_string(after) +
                                   " held; shapes off " + std::to_string(sum(fit, 0) / std::max(1., corners)) + " a corner (of " + std::to_string(int64_t(corners)) + " with a node not held; " + std::to_string(int64_t(sum(fit, 2))) + " off by 1 or more, none closed or turned over), steps' changes " + std::to_string(std::sqrt(sum(fit, 8) / std::max(1., 2 * sum(fit, 6)))) + " points (root mean square), nodes moved " +
                                   std::to_string(std::sqrt(sum(fit, 5) / std::max(1., sum(fit, 6)))) + " points (root mean square) from the affine map; all batches so far " + std::to_string(fitted) + " of " + std::to_string(total) + " nodes, " + std::to_string(std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count()) + " s");
                    break;
                }
                if (tried >= flatTries) throw std::runtime_error("flattenSections: the " + name + " were not found in " + std::to_string(flatTries) + " tries; the last (" + with + "): " + why);
                if (tell) tell("flatten: " + name + ", try " + std::to_string(tried) + " (" + with + "): " + why + "; again with twice the steps" + (corner ? " and half the rate" : ""));
                steps *= 2; if (corner) rate *= .5;
            }
        }
        if (!options.mapCache.empty()) {
            const auto part = std::filesystem::path(options.mapCache + ".part");
            std::filesystem::create_directories(part.parent_path());
            {
                std::ofstream o(part, std::ios::binary);
                const uint64_t nodes = uint64_t(total);
                o.write(reinterpret_cast<const char*>(&mapVersion), 8); o.write(reinterpret_cast<const char*>(&nodes), 8);
                o.write(reinterpret_cast<const char*>(placesHost.data()), std::streamsize(placesHost.size() * sizeof(double)));
                o.write(reinterpret_cast<const char*>(inSeam.data()), std::streamsize(inSeam.size()));
                for (const auto& d : dropped) { const uint64_t n = d.size(); o.write(reinterpret_cast<const char*>(&n), 8); o.write(reinterpret_cast<const char*>(d.data()), std::streamsize(n * sizeof(d[0]))); }
                if (!o) throw std::runtime_error("flattenSections: cannot write " + part.string());
            }
            std::filesystem::rename(part, options.mapCache);
            if (tell) tell("flatten: sections' maps written to " + options.mapCache);
        }
    }
    auto places = backend.upload(placesHost);
    placesHost = {};
    const double apart = 0;
    auto shared = backend.upload(inSeam);
    const FlatMaps maps{sections, parts.data(), count, places.data(), double(options.cell), shared.data()};

    {
        checked.assign(size_t(count), FlatMapChecked{});
        for (const auto& b : batches) {
            const int64_t first = grids[size_t(b[0])].first, nodes = end(b[1] - 1) - first;
            auto found = backend.template array<double>(6 * nodes);
            backend.each(nodes, FlatMapCheck{maps, found.data(), first});
            std::vector<double> host(size_t(6 * nodes));
            backend.fetch(found, host.size(), host.data());
            for (int64_t k = std::max<int64_t>(1, b[0]); k < b[1]; ++k) {
                FlatMapChecked& here = checked[size_t(k)];
                const FlattenGrid g = grids[size_t(k)].grid;
                for (int64_t r = 0; r < g.rows; ++r) for (int64_t c = 0; c < g.columns; ++c) {
                    const double* of = host.data() + 6 * (grids[size_t(k)].first - first + r * g.columns + c);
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
    }
    // The output's map.
    const auto began = std::chrono::steady_clock::now();
    FlatStage here;
    here.apart[0] = here.apart[1] = apart;
    const SeamGrid window = flatOutput(backend, maps, known, flat, options, here, tell, xyz, valid, [&] {
        places = backend.template array<double>(0); parts = backend.template array<FlatPart>(0); shared = backend.template array<uint8_t>(0);
        if (release) release();
    });
    done(here, began);
    const auto unjoinedBegan = std::chrono::steady_clock::now();
    stages.back().unjoined = flatUnjoined(window, valid, size_t(options.workers));
    if (tell) tell("flatten: points left out between sections that do not overlap found in " + std::to_string(std::chrono::duration<double>(std::chrono::steady_clock::now() - unjoinedBegan).count()) + " s");
    if (tell) tell("flatten: " + std::to_string(stages.back().unjoined) + " points left out between sections that do not overlap");
    return window;
}

}
