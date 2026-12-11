#pragma once
// The solve of one level of the winding map (geometry/WindingMap.hpp) with the winding field's machinery
// (WindingFieldKernels.hpp): its nodes and backends, the curvature stencil (once per component), the cell blocks and
// the conjugate gradients.
//
// The unknowns are the map's three canonical coordinates at every node, component-major: entry c * slots + n
// (slots = nodes + 1, the last being `none`). The terms:
// - rows: every point is pulled onto the canonical spiral sheet of its winding (least squares), linearised at every
//   Newton step (Gauss-Newton), on the 8 corners x 3 components of the point's cell;
// - a barrier on the determinant of the map's Jacobian in every cell, on its 27 Bernstein coefficients (the
//   determinant is at least the least of them everywhere in the cell): the map does not fold anywhere; no step
//   takes a coefficient to the floor. The barrier is logarithmic in the coefficient and only acts within a factor
//   (soft / floor) of the floor, so windings may come close;
// - the curvature of every component (the winding field's), and a weak pull toward the start, so that what the
//   points leave free (the canonical height) stays as it starts.
// The rows and the barrier are per cell, 24 x 24 matrices set up at every step; the rest is applied per entry.
#include "geometry/WindingFieldKernels.hpp"
#include "vc_object_store/geometry/WindingPhase.hpp"

#include <cstdio>

namespace vc::geometry::winding_field {

constexpr int mapEntries = 3 * corners;     // a cell's corners, per component
constexpr int mapChecks = 27;               // Bernstein coefficients of the determinant per cell

// The canonical spiral: sheet spacing, and the seam the winding phase is counted from (around the canonical Z axis).
struct MapShape { double pitch; double seamAngle; int handedness; };

// Trilinear weights at fraction f of a cell, and their derivatives along each axis (per cell size 1);
// corner c = i | j << 1 | k << 2.
VC_WINDING_FIELD_FN void cornerWeights(const double f[3], double w[corners], double d[corners][3])
{
    for (int c = 0; c < corners; ++c) {
        double u[3], du[3];
        for (int a = 0; a < 3; ++a) { const bool high = (c >> a) & 1; u[a] = high ? f[a] : 1 - f[a]; du[a] = high ? 1. : -1.; }
        w[c] = u[0] * u[1] * u[2];
        d[c][0] = du[0] * u[1] * u[2]; d[c][1] = u[0] * du[1] * u[2]; d[c][2] = u[0] * u[1] * du[2];
    }
}
// Point k of a cell's 3 x 3 x 3 points at fractions 0, 1/2 and 1.
VC_WINDING_FIELD_FN void checkFraction(int k, double f[3])
{
    f[0] = .5 * (k % 3); f[1] = .5 * (k / 3 % 3); f[2] = .5 * (k / 9);
}
// The determinant of a trilinear map's Jacobian is of degree 2 along each axis. Its Bernstein coefficient k from its
// values at the points: weight of point p (per axis, the middle coefficient is 2 p(1/2) - (p(0) + p(1)) / 2).
VC_WINDING_FIELD_FN double bernsteinWeight(int k, int p)
{
    double w = 1;
    for (int a = 0, step = 1; a < 3; ++a, step *= 3) {
        const int ka = k / step % 3, pa = p / step % 3;
        w *= ka == 1 ? (pa == 1 ? 2. : -.5) : (ka == pa ? 1. : 0.);
    }
    return w;
}

// How far canonical point q is from the sheet a point belongs to: `target` its spiral coordinate (sheet plus phase),
// `phase` its winding phase in the volume. In windings; g its gradient by q. The phase is taken on the branch
// nearest the volume's, so that the map may turn a point around the axis by less than half a turn.
VC_WINDING_FIELD_FN double sheetResidual(const MapShape& s, const double q[3], double target, double phase, double g[3])
{
    const double r2 = q[0] * q[0] + q[1] * q[1], r = sqrt(r2);
    const double turn = double(s.handedness) / (6.283185307179586476925286766559 * r2);
    g[0] = q[0] / (r * s.pitch) + turn * q[1];
    g[1] = q[1] / (r * s.pitch) - turn * q[0];
    g[2] = 0;
    const double d = windingTurnPhase(q[0], q[1], s.seamAngle, s.handedness) - phase;
    return r / s.pitch - target - (d - rint(d));
}

// The barrier on a determinant bound b above `floor`: the truncated logarithmic barrier on the slack in log scale,
// s = log(b / floor), below s0 = log(soft / floor): 0 from soft up, growing without end toward the floor. Its
// value, and its slope and (Gauss-Newton, the positive part) curvature by b.
VC_WINDING_FIELD_FN void detBarrier(double b, double floor, double soft, double& value, double& slope, double& curve)
{
    if (b >= soft) { value = slope = curve = 0; return; }
    const double s = log(b / floor), s0 = log(soft / floor);
    const double ds = 1 / s0 - 1 / s;  // d value / d s, negative
    value = s / s0 - 1 - log(s / s0);
    slope = ds / b;
    curve = (1 / (s * s) - ds) / (b * b);
}
// The 27 Bernstein coefficients of the determinant over a cell (values v), and their gradients by v when given.
VC_WINDING_FIELD_FN void cellBounds(const double* v, double cell, double bound[mapChecks], double* gradient);

// The determinant of the map's Jacobian at fraction f of a cell (values v: 24 entries, component-major) and its
// gradient by those values.
VC_WINDING_FIELD_FN double cellDeterminant(const double* v, const double f[3], double cell, double gradient[mapEntries])
{
    double w[corners], d[corners][3], j[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    cornerWeights(f, w, d);
    for (int c = 0; c < 3; ++c)
        for (int k = 0; k < corners; ++k)
            for (int a = 0; a < 3; ++a) j[3 * c + a] += d[k][a] * v[c * corners + k] / cell;
    const double cof[9] = {j[4] * j[8] - j[5] * j[7], j[5] * j[6] - j[3] * j[8], j[3] * j[7] - j[4] * j[6],
                           j[2] * j[7] - j[1] * j[8], j[0] * j[8] - j[2] * j[6], j[1] * j[6] - j[0] * j[7],
                           j[1] * j[5] - j[2] * j[4], j[2] * j[3] - j[0] * j[5], j[0] * j[4] - j[1] * j[3]};
    if (gradient)
        for (int c = 0; c < 3; ++c)
            for (int k = 0; k < corners; ++k)
                gradient[c * corners + k] = (cof[3 * c] * d[k][0] + cof[3 * c + 1] * d[k][1] + cof[3 * c + 2] * d[k][2]) / cell;
    return j[0] * cof[0] + j[1] * cof[1] + j[2] * cof[2];
}
VC_WINDING_FIELD_FN void cellBounds(const double* v, double cell, double bound[mapChecks], double* gradient)
{
    double value[mapChecks], g[mapChecks * mapEntries];
    for (int p = 0; p < mapChecks; ++p) {
        double f[3];
        checkFraction(p, f);
        value[p] = cellDeterminant(v, f, cell, gradient ? g + p * mapEntries : nullptr);
    }
    for (int k = 0; k < mapChecks; ++k) {
        double total = 0;
        if (gradient) for (int i = 0; i < mapEntries; ++i) gradient[k * mapEntries + i] = 0;
        for (int p = 0; p < mapChecks; ++p) {
            const double w = bernsteinWeight(k, p);
            if (w == 0) continue;
            total += w * value[p];
            if (gradient) for (int i = 0; i < mapEntries; ++i) gradient[k * mapEntries + i] += w * g[p * mapEntries + i];
        }
        bound[k] = total;
    }
}

// The rows (sorted by cell) and the cells' checks, with their weights at one Newton step.
struct MapCells {
    const Index* cellNode;      // cells x 24: the entries of a cell's corners, component-major
    const Index* rowCell;       // rows: its cell
    const double* fraction;     // rows x 3: the point's place in its cell
    const double* target; const double* phase;
    MapShape shape; double cell;
    double rowWeight;           // per row
    double floor, soft;         // the determinant's floor, and where the barrier starts above it
    double barrierWeight;       // per check point
    const double* local = nullptr;  // per entry, or none: the local trust region's damping of the cells' diagonals
    VC_WINDING_FIELD_FN void load(const double* x, int64_t c, double v[mapEntries]) const {
        for (int k = 0; k < mapEntries; ++k) v[k] = x[cellNode[c * mapEntries + k]];
    }
};

// The cells' systems are set up in three passes, so that the work spreads evenly however many rows a cell has:
// per row its residual and coefficients; per chunk of rows (mapChunk, never across cells) and per entry of the
// packed system their sums; per cell and entry the sums of its chunks, in order (no atomics: the same sums every run).
// A row's 24 entries are g_a w_k (component a, corner k), so its matrix is (g g^T) x (w w^T): 6 x 36 distinct entries,
// and its right-hand side value g_a w_k: 24 more.
constexpr int mapChunk = 64;
constexpr int mapRowCoefficients = 12;      // the value the row wants of row . v, g (3), w (8)
constexpr int mapPacked = 6 * 36 + mapEntries;

VC_WINDING_FIELD_FN void packedEntry(int s, int& a, int& b, int& k, int& l)
{
    if (s >= 6 * 36) { const int e = s - 6 * 36; a = e / corners; k = e % corners; b = l = -1; return; }
    const int ab = s / 36;
    int kl = s % 36;
    a = ab < 3 ? 0 : ab < 5 ? 1 : 2;
    b = ab < 3 ? ab : ab < 5 ? ab - 2 : 2;
    k = 0;
    while (kl >= corners - k) { kl -= corners - k; ++k; }
    l = k + kl;
}

// Per row: its residual at x and (when coefficients is given) its linearisation.
struct MapRows {
    MapCells cells; const double* x; double* residual; double* coefficients;
    VC_WINDING_FIELD_FN void operator()(int64_t r) const {
        double v[mapEntries], w[corners], d[corners][3], q[3] = {0, 0, 0}, g[3];
        cells.load(x, cells.rowCell[r], v);
        cornerWeights(cells.fraction + 3 * r, w, d);
        for (int a = 0; a < 3; ++a) for (int k = 0; k < corners; ++k) q[a] += w[k] * v[a * corners + k];
        const double value = sheetResidual(cells.shape, q, cells.target[r], cells.phase[r], g);
        residual[r] = value;
        if (!coefficients) return;
        double now = 0;
        for (int a = 0; a < 3; ++a) for (int k = 0; k < corners; ++k) now += w[k] * g[a] * v[a * corners + k];
        double* c = coefficients + mapRowCoefficients * r;
        c[0] = now - value;
        for (int a = 0; a < 3; ++a) c[1 + a] = g[a];
        for (int k = 0; k < corners; ++k) c[4 + k] = w[k];
    }
};
// Per chunk and packed entry: the sum over the chunk's rows.
struct MapChunkSum {
    const Index* chunkStart; const double* coefficients; double* partial;
    VC_WINDING_FIELD_FN void operator()(int64_t e) const {
        const int64_t chunk = e / mapPacked;
        int a, b, k, l;
        packedEntry(int(e % mapPacked), a, b, k, l);
        double total = 0;
        for (Index r = chunkStart[chunk]; r < chunkStart[chunk + 1]; ++r) {
            const double* c = coefficients + mapRowCoefficients * int64_t(r);
            total += b < 0 ? c[0] * c[1 + a] * c[4 + k] : c[1 + a] * c[1 + b] * c[4 + k] * c[4 + l];
        }
        partial[e] = total;
    }
};
// Per cell and packed entry: the sum over the cell's chunks.
struct MapCellSum {
    const Index* cellChunk; const double* partial; double* packed;
    VC_WINDING_FIELD_FN void operator()(int64_t e) const {
        const int64_t c = e / mapPacked, s = e % mapPacked;
        double total = 0;
        for (Index chunk = cellChunk[c]; chunk < cellChunk[c + 1]; ++chunk) total += partial[int64_t(chunk) * mapPacked + s];
        packed[e] = total;
    }
};
// Per cell: its 24 x 24 matrix and right-hand side (the matrix times x minus it is the energy's gradient), the rows
// unpacked and the barrier linearised at x.
struct MapCellAssemble {
    MapCells cells; const double* x; const double* packed; double* matrix; double* right;
    VC_WINDING_FIELD_FN void operator()(int64_t c) const {
        double* m = matrix + c * mapEntries * mapEntries;
        double* b = right + c * mapEntries;
        const double* p = packed + c * mapPacked;
        for (int s = 0; s < mapPacked; ++s) {
            int a, bb, k, l;
            packedEntry(s, a, bb, k, l);
            const double value = cells.rowWeight * p[s];
            if (bb < 0) { b[a * corners + k] = value; continue; }
            m[(a * corners + k) * mapEntries + bb * corners + l] = value;
            m[(bb * corners + l) * mapEntries + a * corners + k] = value;
            m[(a * corners + l) * mapEntries + bb * corners + k] = value;
            m[(bb * corners + k) * mapEntries + a * corners + l] = value;
        }
        double v[mapEntries], bound[mapChecks], gradient[mapChecks * mapEntries];
        cells.load(x, c, v);
        cellBounds(v, cells.cell, bound, gradient);
        for (int k = 0; k < mapChecks; ++k) {
            double value, slope, curve;
            detBarrier(bound[k], cells.floor, cells.soft, value, slope, curve);
            if (!(curve > 0)) continue;
            const double* row = gradient + k * mapEntries;
            double now = 0;
            for (int i = 0; i < mapEntries; ++i) now += row[i] * v[i];
            const double weight = cells.barrierWeight * curve, want = now - slope / curve;
            for (int i = 0; i < mapEntries; ++i) {
                b[i] += weight * row[i] * want;
                for (int j = 0; j < mapEntries; ++j) m[i * mapEntries + j] += weight * row[i] * row[j];
            }
        }
        // The local trust region: the cell's diagonal times 1 + the entry's damping, in the block, so that the
        // coarser rungs (its projections) carry it too. (The right-hand side keeps the gradient: the damping's
        // part of the block times x goes to it as well.)
        if (cells.local)
            for (int i = 0; i < mapEntries; ++i) {
                const double extra = cells.local[cells.cellNode[c * mapEntries + i]] * m[i * mapEntries + i];
                m[i * mapEntries + i] += extra;
                b[i] += extra * v[i];
            }
    }
};
// A cell's barrier energy at x; infinite where a determinant is at or below the floor.
struct MapCellBarrier {
    MapCells cells; const double* x;
    VC_WINDING_FIELD_FN double operator()(int64_t c) const {
        double v[mapEntries], total = 0;
        cells.load(x, c, v);
        double bound[mapChecks];
        cellBounds(v, cells.cell, bound, nullptr);
        for (int k = 0; k < mapChecks; ++k) {
            double value, slope, curve;
            if (!(bound[k] > cells.floor)) return HUGE_VAL;
            detBarrier(bound[k], cells.floor, cells.soft, value, slope, curve);
            total += cells.barrierWeight * value;
        }
        return total;
    }
};
// The least Bernstein coefficient of a cell's determinant: a bound below it over the whole cell.
struct MapCellLeast {
    MapCells cells; const double* x;
    VC_WINDING_FIELD_FN double operator()(int64_t c) const {
        double v[mapEntries], least = HUGE_VAL;
        cells.load(x, c, v);
        double bound[mapChecks];
        cellBounds(v, cells.cell, bound, nullptr);
        for (int k = 0; k < mapChecks; ++k) least = fmin(least, bound[k]);
        return least;
    }
};
// The least, over a cell's Bernstein coefficients, of how much of its distance to the floor a step from x to `to`
// keeps (the fraction to the boundary: a step must keep some of every one).
struct MapCellKept {
    MapCells cells; const double* x; const double* to;
    VC_WINDING_FIELD_FN double operator()(int64_t c) const {
        double v[mapEntries], from[mapChecks], next[mapChecks], least = HUGE_VAL;
        cells.load(x, c, v);
        cellBounds(v, cells.cell, from, nullptr);
        cells.load(to, c, v);
        cellBounds(v, cells.cell, next, nullptr);
        for (int k = 0; k < mapChecks; ++k) least = fmin(least, (next[k] - cells.floor) / (from[k] - cells.floor));
        return least;
    }
};
// Whether a step from x to `to` takes the cell nearer the floor than `keep` of its distance to it (1 or 0).
struct MapCellBlocked {
    MapCellKept kept; double keep;
    VC_WINDING_FIELD_FN double operator()(int64_t c) const { return kept(c) < keep ? 1. : 0.; }
};
// Of the rows' residuals: half the weighted square, |residual|, or whether within half a winding.
struct MapRowSum {
    const double* residual; double weight; int what;
    VC_WINDING_FIELD_FN double operator()(int64_t r) const {
        const double e = residual[r];
        return what == 0 ? .5 * weight * e * e : what == 1 ? fabs(e) : double(fabs(e) < .5);
    }
};

// The curvature of each component, plus `anchor` times the entry: entry e = c * slots + n.
// With `damping` (per entry, or none), plus that times the entry.
struct MapCurve {
    Net near; Bending bend; int64_t slots; double anchor; const double* in; double* out; const double* damping = nullptr;
    VC_WINDING_FIELD_FN void operator()(int64_t e) const {
        const int64_t c = e / slots, n = e % slots;
        out[e] = bendApply(in + c * slots, near, n, bend) + (anchor + (damping ? damping[e] : 0.)) * in[e];
    }
};
// The damping of a trust region step: lambda times the diagonal, added to it.
struct MapDamp {
    double lambda; double* diagonal; double* damping;
    VC_WINDING_FIELD_FN void operator()(int64_t e) const { damping[e] = lambda * diagonal[e]; diagonal[e] += damping[e]; }
};
// The local trust region: every entry's own damping times 0.8 (0 below `least`) into `next`, ...
struct MapLocalDecay {
    const double* local; double* next; double least;
    VC_WINDING_FIELD_FN void operator()(int64_t e) const { const double h = .8 * local[e]; next[e] = h < least ? 0. : h; }
};
// ... and raised tenfold (to at least 1) on the entries of the cells a step from x to `to` takes nearer the floor
// than `keep` of their distance to it (every writer of an entry writes the same value).
struct MapLocalRaise {
    MapCellKept kept; double keep; const double* local; double* next;
    VC_WINDING_FIELD_FN void operator()(int64_t c) const {
        if (kept(c) >= keep) return;
        for (int k = 0; k < mapEntries; ++k) {
            const Index e = kept.cells.cellNode[c * mapEntries + k];
            next[e] = fmax(1., 10 * local[e]);
        }
    }
};
// Their diagonal, and the anchor's right-hand side.
struct MapDiagonal {
    Net near; Bending bend; int64_t slots; double anchor; const double* start; double* diagonal; double* b;
    VC_WINDING_FIELD_FN void operator()(int64_t e) const {
        diagonal[e] = bendDiagonal(near, e % slots, bend) + anchor;
        b[e] = anchor * start[e];
    }
};
// The anchor's energy.
struct MapAnchor {
    double anchor; const double* x; const double* start;
    VC_WINDING_FIELD_FN double operator()(int64_t e) const { const double d = x[e] - start[e]; return .5 * anchor * d * d; }
};
// r = b - applied
struct Difference {
    const double* b; const double* applied; double* r;
    VC_WINDING_FIELD_FN void operator()(int64_t e) const { r[e] = b[e] - applied[e]; }
};
// Every entry of a node (not `none`): 1.
struct MapMark {
    int64_t slots; Index* mark;
    VC_WINDING_FIELD_FN void operator()(int64_t e) const { mark[e] = e % slots == slots - 1 ? 0 : 1; }
};

// Values in [-1, 1) per entry, of the node's place and the component.
struct MapNoise {
    Places places; int64_t slots; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t e) const {
        int64_t ijk[3];
        places.where(e % slots, ijk);
        uint64_t h = (uint64_t((ijk[2] * places.shape[1] + ijk[1]) * places.shape[0] + ijk[0]) * 3 + uint64_t(e / slots)) * 0x9E3779B97F4A7C15ull;
        h ^= h >> 29; h *= 0xBF58476D1CE4E5B9ull; h ^= h >> 32;
        out[e] = double(h >> 11) / 4503599627370496. - 1.;
    }
};

// A level of the map as a rung of the winding field's multigrid (correct, sweepRung): on all entries of its nodes.
// The level being solved preconditions its conjugate gradients by V-cycles down the rungs below it, whose cell
// blocks are its own projected onto their grids at every Newton step (MapGalerkin).
template<class B> struct MapRung {
    template<class T> using Array = typename B::template Array<T>;
    Lattice lattice{};
    int64_t nodes = 0, slots = 0, free = 0, cells = 0, touched = 0;
    Bending bend{};
    double anchor = 0;
    std::unique_ptr<LevelState<B>> state;
    Array<Index> mark, list, cellNode, touchedNode, touchedStart, entrySlot;
    Array<Index> children;  // the coarser rung's cells x 8: its cells inside them (MapGalerkin)
    Array<double> matrix, right, value, inverse, rhs, sol, applied, dir, mode, share, damping;
    double lambda = 0;     // the trust region's damping: lambda times the diagonal (MapDamp)
    bool damped = false;   // whether it is applied
    double largest = 0, scale = 1, solvedScale = -1;
    bool warm = false;
    std::vector<double> plain, walled;  // dense on the host when coarsest (walled stays zero: the barrier is in the cells)
    Array<double> solved;
    Net near() const { return state->near(); }
    template<class F> Listed<F> on(F f) const { return {list.data(), f}; }
};
template<class B> void applyRung(B& backend, MapRung<B>& rung, const double* in, double* to, bool)
{
    backend.each(rung.free, rung.on(MapCurve{rung.near(), rung.bend, rung.slots, rung.anchor, in, to, rung.damped ? rung.damping.data() : nullptr}));
    backend.each(rung.cells, CellsForward<double, mapEntries>{in, rung.cellNode.data(), rung.matrix.data(), rung.value.data()});
    backend.each(rung.touched, CellsBack{rung.mark.data(), rung.touchedNode.data(), rung.touchedStart.data(), rung.entrySlot.data(),
                                         rung.value.data(), to});
}
// Restriction and prolongation per component (the levels' lattices nest: every coarse node is a fine one).
template<class B> void restrictRung(B& backend, MapRung<B>& rung, MapRung<B>& coarse)
{
    for (int c = 0; c < 3; ++c)
        backend.each(coarse.nodes, Restrict{coarse.lattice, coarse.state->places(), rung.lattice, rung.state->places(), rung.mark.data() + c * rung.slots,
                                            rung.share.data(), rung.rhs.data() + c * rung.slots, rung.applied.data() + c * rung.slots,
                                            coarse.rhs.data() + c * coarse.slots});
}
template<class B> void prolongRung(B& backend, MapRung<B>& rung, MapRung<B>& coarse)
{
    for (int c = 0; c < 3; ++c)
        backend.each(rung.nodes, ProlongAdd{rung.lattice, rung.state->places(), coarse.lattice, coarse.state->places(), coarse.sol.data() + c * coarse.slots,
                                            rung.share.data(), rung.sol.data() + c * rung.slots});
}
// The coarser rung's cell blocks as the finer one's projected onto it (P^T A P, P the trilinear interpolation of the
// coarse corners): entry (cell, i, j) of the coarse blocks from the up to 8 finer cells inside the cell (`children`,
// cell x 8 by offset i | j << 1 | k << 2, -1 where none). The finer level's rows and barrier, on the coarser grid.
struct MapGalerkin {
    const Index* children; const double* fine; double* coarse;
    VC_WINDING_FIELD_FN static double weight(int child, int fineCorner, int coarseCorner) {
        double w = 1;
        for (int a = 0; a < 3; ++a) {
            const double u = .5 * double(((child >> a) & 1) + ((fineCorner >> a) & 1));
            w *= (coarseCorner >> a) & 1 ? u : 1 - u;
        }
        return w;
    }
    VC_WINDING_FIELD_FN void operator()(int64_t e) const {
        const int64_t cell = e / (mapEntries * mapEntries);
        const int i = int(e % (mapEntries * mapEntries)) / mapEntries, j = int(e % mapEntries);
        const int a = i / corners, ci = i % corners, b = j / corners, cj = j % corners;
        double total = 0;
        for (int child = 0; child < corners; ++child) {
            const Index f = children[cell * corners + child];
            if (f < 0) continue;
            const double* m = fine + int64_t(f) * mapEntries * mapEntries;
            for (int fi = 0; fi < corners; ++fi) {
                const double wi = weight(child, fi, ci);
                if (wi == 0) continue;
                double row = 0;
                for (int fj = 0; fj < corners; ++fj) {
                    const double wj = weight(child, fj, cj);
                    if (wj != 0) row += m[(a * corners + fi) * mapEntries + b * corners + fj] * wj;
                }
                total += wi * row;
            }
        }
        coarse[e] = total;
    }
};
// The inverse of the rung's diagonal (b takes the right-hand side, as scratch) and the bound on its eigenvalues.
// The bound comes from fresh power iterations every time: the barrier changes the system from step to step, and a
// bound below its largest eigenvalue makes the sweeps' polynomial, so the preconditioner, indefinite.
template<class B> void prepareMapRung(B& backend, MapRung<B>& rung, const double* start, double* b)
{
    rung.warm = false;
    backend.each(rung.free, rung.on(MapDiagonal{rung.near(), rung.bend, rung.slots, rung.anchor, start, rung.inverse.data(), b}));
    backend.each(rung.touched, TouchedSetup<mapEntries>{rung.mark.data(), rung.touchedNode.data(), rung.touchedStart.data(), rung.entrySlot.data(),
                                                        rung.matrix.data(), rung.right.data(), b, rung.inverse.data()});
    rung.damped = rung.lambda > 0;
    if (rung.damped) {
        if (rung.damping.size() != rung.inverse.size()) rung.damping = backend.template array<double>(int64_t(rung.inverse.size()));
        backend.each(rung.free, rung.on(MapDamp{rung.lambda, rung.inverse.data(), rung.damping.data()}));
    }
    if (backend.sum(rung.free, rung.on(Invert{rung.inverse.data()})) > 0) throw std::runtime_error("a winding map entry has no equation");
    boundEigenvalues(backend, rung, [&] { backend.each(rung.free, rung.on(MapNoise{rung.state->places(), rung.slots, rung.mode.data()})); });
}

// One level as the host states it: every node of its box, with its start.
struct MapLevelInput : PlacedNodes {
    Lattice lattice{};
    std::vector<double> start;              // 3 x slots, component-major, 0 at `none`
    std::vector<double> fraction;           // rows x 3, rows sorted by cell
    std::vector<double> target, phase;      // rows
    std::vector<Index> cellNode;            // cells x 24
    std::vector<Index> rowCell;             // rows, sorted by cell: its cell
    std::vector<Index> chunkStart;          // chunks + 1: their rows (mapChunk at most, one cell each)
    std::vector<Index> cellChunk;           // cells + 1: their chunks
    std::vector<Index> touchedNode, touchedStart, entrySlot;  // the cells transposed: per entry, its slots (cell x 24 + k)
    std::vector<Index> children;            // the coarser level's cells x 8: the cells here inside them (-1 none); empty first
};
struct MapSolveOptions {
    MapShape shape{};
    double bend = 0, anchor = 0;            // per entry, as applied
    double rowWeight = 0, barrierWeight = 0;  // per row, per check point at full barrier weight
    double floor = 0, soft = 0;             // this level's
    double converge = 0;                    // converged when a step's predicted drop is below this part of the energy
    int maxRounds = 0;                      // Newton steps per level at most (the level is reported unconverged then)
    double seconds = 0;                     // no round starts after this long (0: no limit; reported unconverged)
    int iterations = 0;                     // CG iterations per step at most: a step whose system is not solved by then counts as unsolved
    double tolerance = 0;
    std::function<void(const std::string&)> progress;
};
struct MapOutcome {
    int rounds = 0, iterations = 0, unsolved = 0;  // unsolved: steps whose CG stopped above the tolerance
    bool converged = false;
    double energy = 0, leastDet = 0;
    double startSeconds = 0, solveSeconds = 0;
};

// One level, on top of the `ladder` of the coarser ones (coarsest first), which it joins.
template<class B> MapOutcome solveMapLevel(B& backend, const MapLevelInput& in, const MapSolveOptions& o, std::vector<std::unique_ptr<MapRung<B>>>& ladder,
                                           std::vector<double>& values)
{
    using Clock = std::chrono::steady_clock;
    const auto since = [](Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); };
    const auto fixed = [](double v, int digits) { char text[32]; std::snprintf(text, sizeof text, "%.*f", digits, v); return std::string(text); };
    const auto started = Clock::now();
    MapOutcome outcome;
    const int64_t nodes = in.nodes, slots = nodes + 1, entries = 3 * slots, cells = int64_t(in.cellChunk.size()) - 1,
                  rows = int64_t(in.rowCell.size()), chunks = int64_t(in.chunkStart.size()) - 1;
    const std::string level = "winding map " + std::to_string(int64_t(in.lattice.cell)) + "-voxel level";
    ladder.push_back(std::make_unique<MapRung<B>>());
    auto& rung = *ladder.back();
    rung.lattice = in.lattice; rung.nodes = nodes; rung.slots = slots; rung.cells = cells;
    rung.state = std::make_unique<LevelState<B>>();
    auto& state = *rung.state;
    state.lattice = in.lattice;
    state.nodes = nodes;
    std::copy(in.blocks, in.blocks + 3, state.blocks);
    state.spot = backend.upload(in.spot); state.block = backend.upload(in.block); state.slot = backend.upload(in.slot);
    state.beside = backend.template array<Index>(nearby * slots);
    backend.each(slots, Beside{state.places(), state.beside.data()});
    const Net near = state.near();
    rung.mark = backend.template array<Index>(entries);
    backend.each(entries, MapMark{slots, rung.mark.data()});
    backend.select(entries, rung.mark, 3 * nodes, rung.list);
    const int64_t count = rung.free = 3 * nodes;
    const auto on = [&](auto f) { return rung.on(f); };
    const auto start = backend.upload(in.start);
    auto x = backend.upload(in.start);
    rung.cellNode = backend.upload(in.cellNode);
    rung.touchedNode = backend.upload(in.touchedNode); rung.touchedStart = backend.upload(in.touchedStart); rung.entrySlot = backend.upload(in.entrySlot);
    rung.touched = int64_t(in.touchedNode.size());
    const auto rowCell = backend.upload(in.rowCell), chunkStart = backend.upload(in.chunkStart), cellChunk = backend.upload(in.cellChunk);
    const auto fraction = backend.upload(in.fraction), target = backend.upload(in.target), phase = backend.upload(in.phase);
    rung.matrix = backend.template array<double>(cells * mapEntries * mapEntries); rung.right = backend.template array<double>(cells * mapEntries);
    rung.value = backend.template array<double>(cells * mapEntries);
    for (auto* column : {&rung.inverse, &rung.rhs, &rung.sol, &rung.applied, &rung.dir, &rung.mode}) *column = backend.template array<double>(entries);
    rung.bend = Bending{o.bend, {1, 1, 1}};
    rung.anchor = o.anchor;
    auto residual = backend.template array<double>(rows), coefficients = backend.template array<double>(rows * mapRowCoefficients),
         partial = backend.template array<double>(chunks * mapPacked), packed = backend.template array<double>(cells * mapPacked);
    auto b = backend.template array<double>(entries), r = backend.template array<double>(entries), p = backend.template array<double>(entries),
         ap = backend.template array<double>(entries), step = backend.template array<double>(entries), trial = backend.template array<double>(entries);
    // The coarser rungs carry this level's system: its cells projected (every step, below), the curvature in node
    // units alike, the anchor on 8 times the nodes per level down. The coarsest sweeps.
    if (ladder.size() > 1) {
        auto& coarse = *ladder[ladder.size() - 2];
        rung.children = backend.upload(in.children);
        rung.share = backend.template array<double>(slots);
        backend.each(nodes, Prolong{rung.lattice, state.places(), coarse.lattice, coarse.state->places(), coarse.sol.data(), rung.applied.data(),
                                    rung.share.data()});
        double anchor = o.anchor;
        for (size_t below = ladder.size() - 1; below-- > 0;) {
            auto& other = *ladder[below];
            anchor *= 8;
            other.bend.weight = o.bend; other.anchor = anchor;
            other.warm = false; other.plain.clear(); other.solvedScale = -1;
        }
    }
    // The coarser rungs' cells from this level's, and their diagonals and eigenvalue bounds.
    const auto project = [&] {
        for (size_t at = ladder.size() - 1; at-- > 0;) {
            auto& other = *ladder[at];
            other.lambda = rung.lambda;
            backend.each(other.cells * mapEntries * mapEntries, MapGalerkin{ladder[at + 1]->children.data(), ladder[at + 1]->matrix.data(), other.matrix.data()});
            // (its anchor's right-hand side and its cells' right-hand sides only go to scratch)
            prepareMapRung(backend, other, other.applied.data(), other.applied.data());
        }
    };
    MapCells shape{rung.cellNode.data(), rowCell.data(), fraction.data(), target.data(), phase.data(), o.shape, in.lattice.cell,
                   o.rowWeight, o.floor, o.soft, o.barrierWeight};
    const auto apply = [&](const double* from, double* to) { applyRung(backend, rung, from, to, true); };
    const auto energy = [&](const double* at, const MapCells& with) {
        backend.each(count, on(MapCurve{near, rung.bend, slots, 0., at, ap.data()}));
        backend.each(rows, MapRows{with, at, residual.data(), nullptr});
        return .5 * backend.sum(count, on(Dot{at, ap.data()})) + backend.sum(count, on(MapAnchor{o.anchor, at, start.data()})) +
               backend.sum(rows, MapRowSum{residual.data(), with.rowWeight, 0}) + backend.sum(cells, MapCellBarrier{with, at});
    };
    // z = a V-cycle down the ladder for r (the first level alone: the dense inverse when small, else sweeps),
    // recorded each round once its rungs are prepared, replayed by every CG iteration.
    typename B::Recorded vcycle;
    const auto precondition = [&] { backend.replay(vcycle); };
    outcome.leastDet = backend.least(cells, MapCellLeast{shape, x.data()});
    if (!(outcome.leastDet > o.floor)) throw std::runtime_error("the winding map starts with a determinant bound at or below its floor");
    outcome.startSeconds = since(started);
    if (o.progress)
        o.progress(level + ": " + std::to_string(nodes) + " nodes, " + std::to_string(cells) + " cells, " + std::to_string(rows) +
                   " rows in " + std::to_string(chunks) + " chunks; on the device,  in " + fixed(outcome.startSeconds, 2) + " s");
    const auto solving = Clock::now();
    // Trust region Newton steps: the system damped by lambda times its diagonal, plus a local trust region: the
    // entries of the cells a full step takes too near the floor are damped on their own (tenfold each time, halved
    // when not), so that the cells at the floor move in small steps and the rest of the map in full ones. A step
    // that would still take a Bernstein coefficient below a hundredth of its distance to the floor is shortened
    // until it does not (bisection); it is taken when it lowers the energy by a part of what its model predicts.
    // lambda falls after good steps (to lambdaLeast) and rises after poor ones. Converged when a step is taken and
    // the full step's predicted drop is below `converge` of the energy.
    // lambda never falls below lambdaLeast: undamped, the directions the data barely holds (bending and anchor only)
    // take CG five times the iterations.
    constexpr double keep = .01, lambdaLeast = 1e-3, lambdaMost = 1e8;
    double lambda = lambdaLeast;
    auto local = backend.template array<double>(entries), nextLocal = backend.template array<double>(entries);
    backend.each(entries, Fill{local.data(), 0.});
    shape.local = local.data();
    for (; outcome.rounds < o.maxRounds && !(o.seconds > 0 && since(started) >= o.seconds); ++outcome.rounds) {
        auto stage = Clock::now();
        backend.each(rows, MapRows{shape, x.data(), residual.data(), coefficients.data()});
        backend.each(chunks * mapPacked, MapChunkSum{chunkStart.data(), coefficients.data(), partial.data()});
        backend.each(cells * mapPacked, MapCellSum{cellChunk.data(), partial.data(), packed.data()});
        backend.each(cells, MapCellAssemble{shape, x.data(), packed.data(), rung.matrix.data(), rung.right.data()});
        rung.lambda = lambda;
        prepareMapRung(backend, rung, start.data(), b.data());
        project();
        backend.record(vcycle, [&] {
            backend.each(count, on(Copy{r.data(), rung.rhs.data()}));
            correct(backend, ladder, ladder.size() - 1, true);
        });
        // Minus the energy's gradient, undamped, into r and b.
        const bool damped = rung.damped;
        rung.damped = false;
        apply(x.data(), ap.data());
        rung.damped = damped;
        backend.each(count, on(Difference{b.data(), ap.data(), r.data()}));
        backend.each(count, on(Copy{r.data(), b.data()}));
        backend.sum(count, on(Dot{b.data(), b.data()}));
        const double setupSeconds = since(stage);
        stage = Clock::now();
        const auto cg = conjugateGradients(backend, count, on, apply, precondition, r.data(), rung.sol.data(), p.data(), ap.data(), step.data(),
                                           o.iterations, o.tolerance, [](int, double) {});
        const double cgSeconds = since(stage);
        outcome.iterations += cg.iterations;
        if (!cg.started) { outcome.converged = true; break; }
        const bool solved = cg.residual <= o.tolerance;
        outcome.unsolved += !solved;
        // The model's predicted drop along the step at length t: t descent - t^2 step . H step / 2, H undamped.
        const double descent = backend.sum(count, on(Dot{b.data(), step.data()}));
        rung.damped = false;
        apply(step.data(), ap.data());
        rung.damped = damped;
        const double curvature = backend.sum(count, on(Dot{step.data(), ap.data()}));
        const auto predict = [&](double t) { return t * descent - .5 * t * t * curvature; };
        if (!(predict(1.) > 0)) { outcome.converged = true; break; }
        stage = Clock::now();
        const double now = energy(x.data(), shape);
        const auto kept = [&](double t) {
            backend.each(count, on(Combine{x.data(), t, step.data(), trial.data()}));
            return backend.least(cells, MapCellKept{shape, x.data(), trial.data()});
        };
        double length = 1;
        const double full = kept(1.);
        // (trial is the full step)
        backend.each(entries, MapLocalDecay{local.data(), nextLocal.data(), lambdaLeast});
        backend.each(cells, MapLocalRaise{MapCellKept{shape, x.data(), trial.data()}, keep, local.data(), nextLocal.data()});
        const int64_t blocked = full < keep ? int64_t(backend.sum(cells, MapCellBlocked{MapCellKept{shape, x.data(), trial.data()}, keep})) : 0;
        backend.each(entries, Copy{nextLocal.data(), local.data()});
        if (full < keep) {
            double good = 0, bad = 1;
            for (int k = 0; k < 12; ++k) { const double mid = .5 * (good + bad); (kept(mid) >= keep ? good : bad) = mid; }
            length = good;
        }
        double next = now, ratio = 0;
        const double predicted = predict(length);
        if (length > 0) {
            backend.each(count, on(Combine{x.data(), length, step.data(), trial.data()}));
            next = energy(trial.data(), shape);
            ratio = (now - next) / predicted;
        }
        const bool taken = length > 0 && ratio > 1e-4;
        const double searchSeconds = since(stage);
        const double usedLambda = lambda;
        if (taken) {
            backend.each(count, on(Copy{trial.data(), x.data()}));
            outcome.energy = next;
            outcome.leastDet = backend.least(cells, MapCellLeast{shape, x.data()});
            if (ratio > .75) lambda = std::max(lambdaLeast, lambda / 3);
            else if (ratio < .25) lambda = std::max(lambdaLeast, 4 * lambda);
        } else
            lambda = std::max(lambdaLeast, 4 * lambda);
        if (o.progress) {
            std::string fit;
            if (taken) {
                // The residuals are the trial's, now x's.
                const double within = backend.sum(rows, MapRowSum{residual.data(), 0., 2}) / double(rows),
                             mean = backend.sum(rows, MapRowSum{residual.data(), 0., 1}) / double(rows);
                fit = "; " + fixed(100. * within, 2) + " % of the points within half a winding of their sheet, mean |residual| " + fixed(mean, 3) + " windings";
            }
            o.progress(level + ", round " + std::to_string(outcome.rounds + 1) + " (floor " + fixed(shape.floor, 4) + ", damping " + fixed(usedLambda, 4) +
                       "): setup " + fixed(setupSeconds, 3) + " s, CG " + fixed(cgSeconds, 3) + " s (" + std::to_string(cg.iterations) +
                       " iterations, largest eigenvalue over the diagonal " + fixed(rung.largest / 1.2, 1) + ", residual " + fixed(cg.residual, 5) + (solved ? "" : ", NOT SOLVED") + "), check " + fixed(searchSeconds, 3) +
                       " s; " + (taken ? "taken" : "REFUSED") + " at length " + fixed(length, 4) + " (actual / predicted drop " + fixed(ratio, 3) +
                       "); energy " + fixed(now, 4) + " -> " + fixed(next, 4) + " (predicted drop " + fixed(predicted, 5) + "), least determinant bound " +
                       fixed(outcome.leastDet, 4) + ", " + std::to_string(blocked) + " cells blocking a full step" + fit);
        }
        if (lambda > lambdaMost) break;
        // (the full step's predicted drop: a step shortened for a few cells at the floor still measures the rest)
        if (taken && predict(1.) < o.converge * std::abs(now)) { outcome.converged = true; ++outcome.rounds; break; }
    }
    backend.download(x, values);
    outcome.solveSeconds = since(solving);
    return outcome;
}

}  // namespace vc::geometry::winding_field
