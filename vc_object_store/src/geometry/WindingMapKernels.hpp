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
// The rows and the barrier are per cell, 24 x 24 blocks set up at every step, never stored dense in full
// (MapBlocks); the rest is applied per entry.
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
    double huber = 0;           // the rows' loss: Huber's beyond this many windings (mapRowLoss); 0: squares
    const double* rowFactor = nullptr;  // per row, or none: its weight on top of rowWeight (the fibers' weights)
    const Index* hollow = nullptr;      // per cell, or none: 1 in the hollow core (no barrier: no floor, no bound on steps)
    VC_WINDING_FIELD_FN double factor(int64_t r) const { return rowFactor ? rowFactor[r] : 1.; }
    VC_WINDING_FIELD_FN bool open(int64_t c) const { return hollow && hollow[c]; }
    VC_WINDING_FIELD_FN void load(const double* x, int64_t c, double v[mapEntries]) const {
        for (int k = 0; k < mapEntries; ++k) v[k] = x[cellNode[c * mapEntries + k]];
    }
};

// A row's loss at residual e: half its square, or with `huber` > 0 Huber's (linear beyond huber windings, so a
// point on a wrong winding pulls with a bounded force); and the square root of its weight in the Gauss-Newton
// system (iteratively reweighted: the loss's slope over e), which scales its linearisation.
VC_WINDING_FIELD_FN double mapRowLoss(double e, double huber)
{
    const double a = fabs(e);
    return huber > 0 && a > huber ? huber * a - .5 * huber * huber : .5 * e * e;
}
VC_WINDING_FIELD_FN double mapRowScale(double e, double huber)
{
    const double a = fabs(e);
    return huber > 0 && a > huber ? sqrt(huber / a) : 1.;
}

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
        const double scale = mapRowScale(value, cells.huber) * sqrt(cells.factor(r));
        c[0] = scale * (now - value);
        for (int a = 0; a < 3; ++a) c[1 + a] = scale * g[a];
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
// Per cell with more than one chunk and packed entry: the sum over its chunks, into its first chunk's (so that the
// first chunk's sums are the cell's packed system).
struct MapCellSum {
    const Index* cellChunk; double* partial;
    VC_WINDING_FIELD_FN void operator()(int64_t e) const {
        const int64_t c = e / mapPacked, s = e % mapPacked;
        const Index first = cellChunk[c];
        if (cellChunk[c + 1] - first < 2) return;
        double total = 0;
        for (Index chunk = first; chunk < cellChunk[c + 1]; ++chunk) total += partial[int64_t(chunk) * mapPacked + s];
        partial[int64_t(first) * mapPacked + s] = total;
    }
};
// Where entry (a, k), (b, l) of a cell's block is in its packed system (symmetric in a, b and in k, l).
VC_WINDING_FIELD_FN int packedIndex(int a, int b, int k, int l)
{
    if (a > b) { const int t = a; a = b; b = t; }
    if (k > l) { const int t = k; k = l; l = t; }
    const int ab = a == 0 ? b : a == 1 ? 2 + b : 5;
    return ab * 36 + k * corners - k * (k - 1) / 2 + (l - k);
}
// The cells' blocks of a rung, never stored dense in full: the rows' part packed (rowWeight times the packed
// system of the cell's rows: per cell with rows its place in `packed` (rowedOf), else -1), plus, for the few cells
// where the barrier acts or an entry has local damping, a pooled dense block (per cell its place in `pool`, slot,
// else -1): its 24 x 24 matrix and 24 right-hand side values.
constexpr int mapPairs = 6 * 36;
constexpr int mapBlock = mapEntries * mapEntries + mapEntries;
struct MapBlocks {
    const Index* cellNode; const Index* rowedOf; const double* packed; double rowWeight; const Index* slot; const double* pool;
    VC_WINDING_FIELD_FN double rows(int64_t c, int i, int j) const {
        const Index r = rowedOf[c];
        return r < 0 ? 0. : rowWeight * packed[int64_t(r) * mapPacked + packedIndex(i / corners, j / corners, i % corners, j % corners)];
    }
    VC_WINDING_FIELD_FN double entry(int64_t c, int i, int j) const {
        const Index s = slot[c];
        return rows(c, i, j) + (s < 0 ? 0. : pool[int64_t(s) * mapBlock + i * mapEntries + j]);
    }
    VC_WINDING_FIELD_FN double right(int64_t c, int i) const {
        const Index r = rowedOf[c], s = slot[c];
        return (r < 0 ? 0. : rowWeight * packed[int64_t(r) * mapPacked + mapPairs + i]) +
               (s < 0 ? 0. : pool[int64_t(s) * mapBlock + mapEntries * mapEntries + i]);
    }
};
// Per cell: its block times `in` at its corners, into value (cells x 24; zero for a cell with neither part).
struct MapCellsForward {
    MapBlocks blocks; const double* in; double* value;
    VC_WINDING_FIELD_FN void operator()(int64_t c) const {
        double* out = value + c * mapEntries;
        const Index r = blocks.rowedOf[c], s = blocks.slot[c];
        for (int i = 0; i < mapEntries; ++i) out[i] = 0;
        if (r < 0 && s < 0) return;
        double at[mapEntries];
        for (int i = 0; i < mapEntries; ++i) at[i] = in[blocks.cellNode[c * mapEntries + i]];
        if (r >= 0) {
            const double* p = blocks.packed + int64_t(r) * mapPacked;
            for (int a = 0; a < 3; ++a)
                for (int k = 0; k < corners; ++k) {
                    double total = 0;
                    for (int b = 0; b < 3; ++b)
                        for (int l = 0; l < corners; ++l) total += p[packedIndex(a, b, k, l)] * at[b * corners + l];
                    out[a * corners + k] = blocks.rowWeight * total;
                }
        }
        if (s >= 0) {
            const double* m = blocks.pool + int64_t(s) * mapBlock;
            for (int i = 0; i < mapEntries; ++i) {
                double total = 0;
                for (int j = 0; j < mapEntries; ++j) total += m[i * mapEntries + j] * at[j];
                out[i] += total;
            }
        }
    }
};
// Per touched entry: its cells' diagonal and right-hand side added (as TouchedSetup).
struct MapTouchedSetup {
    MapBlocks blocks; const Index* solved; const Index* touchedNode; const Index* touchedStart; const Index* entrySlot;
    double* b; double* diagonal;
    VC_WINDING_FIELD_FN void operator()(int64_t t) const {
        if (!solved[touchedNode[t]]) return;
        double total = 0, square = 0;
        for (Index e = touchedStart[t]; e < touchedStart[t + 1]; ++e) {
            const int64_t c = entrySlot[e] / mapEntries;
            const int i = int(entrySlot[e] % mapEntries);
            total += blocks.right(c, i); square += blocks.entry(c, i, i);
        }
        b[touchedNode[t]] += total; diagonal[touchedNode[t]] += square;
    }
};
// Per cell (of `list`, else all): whether it needs a pooled block: the barrier acts on it (a determinant bound
// below soft) or one of its entries has local damping.
struct MapPoolNeed {
    MapCells cells; const double* x; const Index* list; Index* need;
    VC_WINDING_FIELD_FN void operator()(int64_t i) const {
        const int64_t c = list ? list[i] : i;
        Index wanted = 0;
        if (cells.local) for (int k = 0; k < mapEntries; ++k) if (cells.local[cells.cellNode[c * mapEntries + k]] > 0) wanted = 1;
        if (!wanted && !cells.open(c)) {
            double v[mapEntries], bound[mapChecks];
            cells.load(x, c, v);
            cellBounds(v, cells.cell, bound, nullptr);
            for (int k = 0; k < mapChecks; ++k) if (bound[k] < cells.soft) wanted = 1;
        }
        need[i] = wanted;
    }
};
// Per pooled cell: its block, the barrier linearised at x and the local trust region (the right-hand side such
// that the cell's whole block times x minus its whole right-hand side is the energy's gradient).
struct MapPoolFill {
    MapCells cells; const double* x; MapBlocks blocks; const Index* poolCells; double* pool;
    VC_WINDING_FIELD_FN void operator()(int64_t q) const {
        const int64_t c = poolCells[q];
        double* m = pool + q * mapBlock;
        double* b = m + mapEntries * mapEntries;
        for (int i = 0; i < mapBlock; ++i) m[i] = 0;
        double v[mapEntries];
        cells.load(x, c, v);
        if (!cells.open(c)) {
            double bound[mapChecks], gradient[mapChecks * mapEntries];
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
        }
        // The local trust region: the cell's diagonal (rows and barrier) times 1 + the entry's damping, in the block,
        // so that the coarser rungs (its projections) carry it too. (The right-hand side keeps the gradient: the
        // damping's part of the block times x goes to it as well.)
        if (cells.local)
            for (int i = 0; i < mapEntries; ++i) {
                const double extra = cells.local[cells.cellNode[c * mapEntries + i]] * (m[i * mapEntries + i] + blocks.rows(c, i, i));
                m[i * mapEntries + i] += extra;
                b[i] += extra * v[i];
            }
    }
};
// Index helpers: a mark as a count; out[list[i]] = i; list[i] = from[list[i]]; out = value.
struct MapCount {
    const Index* mark;
    VC_WINDING_FIELD_FN double operator()(int64_t i) const { return double(mark[i]); }
};
struct MapPlaceOf {
    const Index* list; Index* out;
    VC_WINDING_FIELD_FN void operator()(int64_t i) const { out[list[i]] = Index(i); }
};
struct MapThrough {
    const Index* from; Index* list;
    VC_WINDING_FIELD_FN void operator()(int64_t i) const { list[i] = from[list[i]]; }
};
struct MapIndexFill {
    Index* out; Index value;
    VC_WINDING_FIELD_FN void operator()(int64_t i) const { out[i] = value; }
};
// A cell's barrier energy at x; infinite where a determinant is at or below the floor.
struct MapCellBarrier {
    MapCells cells; const double* x;
    VC_WINDING_FIELD_FN double operator()(int64_t c) const {
        double v[mapEntries], total = 0;
        if (cells.open(c)) return 0;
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
        if (cells.open(c)) return least;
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
        if (cells.open(c)) return least;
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
// Per row: how far its residual moved from `before`; and a plain copy.
struct MapRowMove {
    const double* now; const double* before;
    VC_WINDING_FIELD_FN double operator()(int64_t r) const { return fabs(now[r] - before[r]); }
};
struct MapCopy {
    const double* from; double* to;
    VC_WINDING_FIELD_FN void operator()(int64_t i) const { to[i] = from[i]; }
};
// Of the rows' residuals: the weighted loss (mapRowLoss), |residual|, whether within half a winding, or the
// row's weight in the reweighted system (mapRowScale squared).
struct MapRowSum {
    const double* residual; double weight; int what; double huber = 0; const double* factor = nullptr;
    VC_WINDING_FIELD_FN double operator()(int64_t r) const {
        const double e = residual[r];
        if (what == 3) { const double scale = mapRowScale(e, huber); return scale * scale; }
        return what == 0 ? weight * (factor ? factor[r] : 1.) * mapRowLoss(e, huber) : what == 1 ? fabs(e) : double(fabs(e) < .5);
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
// The damping of a trust region step: lambda (or the entry's own, `each`) times the diagonal, added to it.
struct MapDamp {
    double lambda; double* diagonal; double* damping; const double* each = nullptr;
    VC_WINDING_FIELD_FN void operator()(int64_t e) const { damping[e] = (each ? each[e] : lambda) * diagonal[e]; diagonal[e] += damping[e]; }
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
// Per coarser cell: whether one of the finer cells inside it (`children`) has an index (rowedOf, slot) >= 0.
struct MapChildMark {
    const Index* children; const Index* fineIndex; Index* mark;
    VC_WINDING_FIELD_FN void operator()(int64_t c) const {
        Index any = 0;
        for (int child = 0; child < corners; ++child) {
            const Index f = children[c * corners + child];
            if (f >= 0 && fineIndex[f] >= 0) any = 1;
        }
        mark[c] = any;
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
    // Its cells' blocks (MapBlocks): the packed rows (on the level being solved its chunks' sums, rowedOf the cell's
    // first chunk; below, projected, `rowed` cells in rowedList order), the pool (`pooled` cells, poolCells), and
    // per cell a mark as scratch (need).
    Array<Index> rowedOf, rowedList, slot, poolCells, need;
    Array<double> packed, pool;
    int64_t rowed = 0, pooled = 0;
    double rowWeight = 0;
    Array<double> value, inverse, rhs, sol, applied, dir, mode, share, damping;
    MapBlocks blocks() const { return {cellNode.data(), rowedOf.data(), packed.data(), rowWeight, slot.data(), pool.data()}; }
    double lambda = 0;     // the trust region's damping: lambda times the diagonal (MapDamp)
    bool damped = false;   // whether it is applied
    double largest = 0, scale = 1, solvedScale = -1;
    bool warm = false;
    std::vector<double> plain, walled;  // dense on the host when coarsest (walled stays zero: the barrier is in the cells)
    Array<double> solved;
    // Solving some regions only (MapRegions): their entries listed in `region` (free of them), the cells and touched
    // entries around them in `regionCells` and `regionTouched`, and each entry's own damping; else every entry.
    bool regional = false;
    Array<Index> region, regionCells, regionTouched;
    int64_t all = 0, listedCells = 0, listedTouched = 0;
    Array<double> entryLambda;
    Net near() const { return state->near(); }
    template<class F> Listed<F> on(F f) const { return {regional ? region.data() : list.data(), f}; }
};
// Over the rung's cells and touched entries, or the listed ones when regional.
template<class B, class F> void eachCell(B& backend, const MapRung<B>& rung, const F& f)
{
    if (rung.regional) backend.each(rung.listedCells, Listed<F>{rung.regionCells.data(), f});
    else backend.each(rung.cells, f);
}
template<class B, class F> void eachTouched(B& backend, const MapRung<B>& rung, const F& f)
{
    if (rung.regional) backend.each(rung.listedTouched, Listed<F>{rung.regionTouched.data(), f});
    else backend.each(rung.touched, f);
}
template<class B> void applyRung(B& backend, MapRung<B>& rung, const double* in, double* to, bool)
{
    backend.each(rung.free, rung.on(MapCurve{rung.near(), rung.bend, rung.slots, rung.anchor, in, to, rung.damped ? rung.damping.data() : nullptr}));
    eachCell(backend, rung, MapCellsForward{rung.blocks(), in, rung.value.data()});
    eachTouched(backend, rung, CellsBack{rung.mark.data(), rung.touchedNode.data(), rung.touchedStart.data(), rung.entrySlot.data(),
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
// (on the solved entries only: the others stay zero)
struct MapProlongAdd {
    Lattice fine; Places fineAt; Lattice coarse; Places coarseAt;
    const double* from; int64_t coarseSlots; const double* share; double* out; int64_t slots;
    VC_WINDING_FIELD_FN void operator()(int64_t e) const {
        const int64_t c = e / slots, n = e % slots;
        double total;
        out[e] += share[n] * coarseSum(fine, fineAt, coarse, coarseAt, from + c * coarseSlots, n, total);
    }
};
template<class B> void prolongRung(B& backend, MapRung<B>& rung, MapRung<B>& coarse)
{
    backend.each(rung.free, rung.on(MapProlongAdd{rung.lattice, rung.state->places(), coarse.lattice, coarse.state->places(), coarse.sol.data(),
                                                  coarse.slots, rung.share.data(), rung.sol.data(), rung.slots}));
}
// The coarser rung's cell blocks as the finer one's projected onto it (P^T A P, P the trilinear interpolation of the
// coarse corners), from the up to 8 finer cells inside a cell (`children`, cell x 8 by offset i | j << 1 | k << 2, -1
// where none). The finer level's rows and barrier, on the coarser grid. The rows' part stays packed: a point's
// trilinear weights on the finer cell projected are its weights on the coarser one, so per component pair the
// packed 8 x 8 block projects on its own (MapPackedProject). The pooled blocks project dense (MapGalerkin), entry
// (pooled cell, i, j); the coarser rungs' right-hand sides are not used (zero).
VC_WINDING_FIELD_FN double childWeight(int child, int fineCorner, int coarseCorner)
{
    double w = 1;
    for (int a = 0; a < 3; ++a) {
        const double u = .5 * double(((child >> a) & 1) + ((fineCorner >> a) & 1));
        w *= (coarseCorner >> a) & 1 ? u : 1 - u;
    }
    return w;
}
struct MapPackedProject {
    const Index* children; const Index* fineRowed; const double* fine; const Index* rowedList; double* coarse;
    VC_WINDING_FIELD_FN void operator()(int64_t e) const {
        const int64_t r = e / mapPacked, s = e % mapPacked, cell = rowedList[r];
        double total = 0;
        if (s < mapPairs) {
            int a, b, k, l;
            packedEntry(int(s), a, b, k, l);
            for (int child = 0; child < corners; ++child) {
                const Index f = children[cell * corners + child];
                if (f < 0 || fineRowed[f] < 0) continue;
                const double* p = fine + int64_t(fineRowed[f]) * mapPacked;
                for (int fi = 0; fi < corners; ++fi) {
                    const double wi = childWeight(child, fi, k);
                    if (wi == 0) continue;
                    double row = 0;
                    for (int fj = 0; fj < corners; ++fj) {
                        const double wj = childWeight(child, fj, l);
                        if (wj != 0) row += p[packedIndex(a, b, fi, fj)] * wj;
                    }
                    total += wi * row;
                }
            }
        }
        coarse[e] = total;
    }
};
struct MapGalerkin {
    const Index* children; const Index* fineSlot; const double* fine; const Index* poolCells; double* coarse;
    VC_WINDING_FIELD_FN void operator()(int64_t e) const {
        const int64_t q = e / mapBlock, at = e % mapBlock, cell = poolCells[q];
        if (at >= mapEntries * mapEntries) { coarse[e] = 0; return; }
        const int i = int(at) / mapEntries, j = int(at) % mapEntries;
        const int a = i / corners, ci = i % corners, b = j / corners, cj = j % corners;
        double total = 0;
        for (int child = 0; child < corners; ++child) {
            const Index f = children[cell * corners + child];
            if (f < 0 || fineSlot[f] < 0) continue;
            const double* m = fine + int64_t(fineSlot[f]) * mapBlock;
            for (int fi = 0; fi < corners; ++fi) {
                const double wi = childWeight(child, fi, ci);
                if (wi == 0) continue;
                double row = 0;
                for (int fj = 0; fj < corners; ++fj) {
                    const double wj = childWeight(child, fj, cj);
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
// bound below its largest eigenvalue makes the sweeps' polynomial, so the preconditioner, indefinite. (Without
// `bound` none: the region passes' Jacobi conjugate gradients need none.)
template<class B> void prepareMapRung(B& backend, MapRung<B>& rung, const double* start, double* b, bool bound = true)
{
    rung.warm = false;
    backend.each(rung.free, rung.on(MapDiagonal{rung.near(), rung.bend, rung.slots, rung.anchor, start, rung.inverse.data(), b}));
    eachTouched(backend, rung, MapTouchedSetup{rung.blocks(), rung.mark.data(), rung.touchedNode.data(), rung.touchedStart.data(), rung.entrySlot.data(),
                                               b, rung.inverse.data()});
    rung.damped = rung.lambda > 0;
    if (rung.damped) {
        if (rung.damping.size() != rung.inverse.size()) rung.damping = backend.template array<double>(int64_t(rung.inverse.size()));
        backend.each(rung.free, rung.on(MapDamp{rung.lambda, rung.inverse.data(), rung.damping.data(), rung.regional ? rung.entryLambda.data() : nullptr}));
    }
    if (backend.sum(rung.free, rung.on(Invert{rung.inverse.data()})) > 0) throw std::runtime_error("a winding map entry has no equation");
    if (bound) boundEigenvalues(backend, rung, [&] { backend.each(rung.free, rung.on(MapNoise{rung.state->places(), rung.slots, rung.mode.data()})); });
}

// The rung's pool for the `pooled` cells marked in rung.need (over `count` cells, or the cells of `list`): their
// places (poolCells, slot; the other cells of the list -1), the pool grown when too small.
template<class B> void poolMapRung(B& backend, MapRung<B>& rung, int64_t count, const Index* list)
{
    rung.pooled = int64_t(backend.sum(count, MapCount{rung.need.data()}));
    backend.select(count, rung.need, rung.pooled, rung.poolCells);
    if (list) {
        backend.each(rung.pooled, MapThrough{list, rung.poolCells.data()});
        backend.each(count, Listed<MapIndexFill>{list, MapIndexFill{rung.slot.data(), -1}});
    } else
        backend.each(count, MapIndexFill{rung.slot.data(), -1});
    backend.each(rung.pooled, MapPlaceOf{rung.poolCells.data(), rung.slot.data()});
    if (int64_t(rung.pool.size()) < rung.pooled * mapBlock) rung.pool = backend.template array<double>((rung.pooled + rung.pooled / 4 + 64) * mapBlock);
}
// A coarser rung's cells with rows: those with a finer cell with rows inside them.
template<class B> void rowMapRung(B& backend, MapRung<B>& rung, const MapRung<B>& finer)
{
    if (int64_t(rung.need.size()) != rung.cells) rung.need = backend.template array<Index>(rung.cells);
    if (int64_t(rung.slot.size()) != rung.cells) { rung.slot = backend.template array<Index>(rung.cells); backend.each(rung.cells, MapIndexFill{rung.slot.data(), -1}); }
    if (int64_t(rung.rowedOf.size()) != rung.cells) rung.rowedOf = backend.template array<Index>(rung.cells);
    backend.each(rung.cells, MapChildMark{finer.children.data(), finer.rowedOf.data(), rung.need.data()});
    rung.rowed = int64_t(backend.sum(rung.cells, MapCount{rung.need.data()}));
    backend.select(rung.cells, rung.need, rung.rowed, rung.rowedList);
    backend.each(rung.cells, MapIndexFill{rung.rowedOf.data(), -1});
    backend.each(rung.rowed, MapPlaceOf{rung.rowedList.data(), rung.rowedOf.data()});
    rung.packed = backend.template array<double>(rung.rowed * mapPacked);
}
// A coarser rung's blocks projected from the finer rung's.
template<class B> void projectMapRung(B& backend, MapRung<B>& rung, const MapRung<B>& finer)
{
    rung.rowWeight = finer.rowWeight;
    backend.each(rung.rowed * mapPacked, MapPackedProject{finer.children.data(), finer.rowedOf.data(), finer.packed.data(), rung.rowedList.data(), rung.packed.data()});
    backend.each(rung.cells, MapChildMark{finer.children.data(), finer.slot.data(), rung.need.data()});
    poolMapRung(backend, rung, rung.cells, nullptr);
    backend.each(rung.pooled * mapBlock, MapGalerkin{finer.children.data(), finer.slot.data(), finer.pool.data(), rung.poolCells.data(), rung.pool.data()});
}

// Regions: the level's 8 x 8 x 8-node blocks (Places), solved on their own in passes, one colour (block coordinates
// mod 2) at a time: regions of one colour share no cell, so each takes its own step length and is judged on its own,
// its neighbours fixed. In a pass, per listed entry (rung.region) its region among the pass's (`entryRegion`); per
// region its entries [entryStart[r], entryStart[r + 1]) of that list and its cells [cellStart[r], cellStart[r + 1])
// of rung.regionCells (the cells touching its nodes).
struct MapMarkClear {
    Index* mark;
    VC_WINDING_FIELD_FN void operator()(int64_t e) const { mark[e] = 0; }
};
struct MapMarkSet {
    Index* mark;
    VC_WINDING_FIELD_FN void operator()(int64_t e) const { mark[e] = 1; }
};
// trial = x + the entry's region's length t times the step, on the listed entries.
struct MapRegionTrial {
    const Index* list; const Index* entryRegion; const double* x; const double* step; const double* t; double* trial;
    VC_WINDING_FIELD_FN void operator()(int64_t i) const { const Index e = list[i]; trial[e] = x[e] + t[entryRegion[i]] * step[e]; }
};
// Every listed entry's damping, its region's.
struct MapRegionLambda {
    const Index* list; const Index* entryRegion; const double* lambda; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t i) const { out[list[i]] = lambda[entryRegion[i]]; }
};
// x = trial on the entries of the regions whose step is taken.
struct MapRegionTake {
    const Index* list; const Index* entryRegion; const double* verdict; const double* trial; double* x;
    VC_WINDING_FIELD_FN void operator()(int64_t i) const { if (verdict[2 * entryRegion[i]] > 0) x[list[i]] = trial[list[i]]; }
};
// Per listed cell: MapCellKept, and its energy (rows and barrier) at x.
struct MapListedKept {
    MapCellKept kept; const Index* cellList; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t i) const { out[i] = kept(cellList[i]); }
};
struct MapListedEnergy {
    MapCells cells; const double* x; const Index* chunkStart; const Index* cellChunk; double* residual; const Index* cellList; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t i) const {
        const Index c = cellList[i];
        double total = 0;
        for (Index r = chunkStart[cellChunk[c]]; r < chunkStart[cellChunk[c + 1]]; ++r) {
            MapRows{cells, x, residual, nullptr}(r);
            total += cells.rowWeight * cells.factor(r) * mapRowLoss(residual[r], cells.huber);
        }
        out[i] = total + MapCellBarrier{cells, x}(c);
    }
};
// Per region: the least of its cells' MapCellKept.
struct MapRegionLeast {
    const Index* cellStart; const double* kept; double* least;
    VC_WINDING_FIELD_FN void operator()(int64_t r) const {
        double m = HUGE_VAL;
        for (Index i = cellStart[r]; i < cellStart[r + 1]; ++i) m = fmin(m, kept[i]);
        least[r] = m;
    }
};
// Per region, the bisection for the longest length (of 1) that keeps `keep` of every cell's distance to the floor:
// started from the full step's `least`, then one halving per call, `t` the next length to try; good holds the answer.
struct MapRegionBisectStart {
    const double* least; double keep; double* good; double* bad; double* t;
    VC_WINDING_FIELD_FN void operator()(int64_t r) const {
        if (least[r] >= keep) { good[r] = bad[r] = t[r] = 1; return; }
        good[r] = 0; bad[r] = 1; t[r] = .5;
    }
};
struct MapRegionBisect {
    const double* least; double keep; double* good; double* bad; double* t;
    VC_WINDING_FIELD_FN void operator()(int64_t r) const {
        if (!(good[r] < bad[r])) return;
        (least[r] >= keep ? good : bad)[r] = t[r];
        t[r] = .5 * (good[r] + bad[r]);
    }
};
struct MapRegionLength {
    const double* good; double* t;
    VC_WINDING_FIELD_FN void operator()(int64_t r) const { t[r] = good[r]; }
};
// Per region, 4 sums: the energy's change by its step at its length (cells: now -> next; per entry the curvature
// from `bentX` = curvature times x and `bentStep` = curvature times the step, and the anchor), its energy now, and
// the model's descent (b . step) and curvature (step . H step, H undamped: `curved`).
struct MapRegionSums {
    const Index* entryStart; const Index* list; const Index* cellStart; const double* cellNow; const double* cellNext;
    const double* x; const double* step; const double* start; const double* b; const double* curved; const double* bentX; const double* bentStep;
    double anchor; const double* t; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t r) const {
        const double length = t[r];
        double change = 0, energy = 0, descent = 0, curvature = 0;
        for (Index i = cellStart[r]; i < cellStart[r + 1]; ++i) { change += cellNext[i] - cellNow[i]; energy += cellNow[i]; }
        for (Index i = entryStart[r]; i < entryStart[r + 1]; ++i) {
            const Index e = list[i];
            const double s = step[e], away = x[e] - start[e], moved = away + length * s;
            change += length * s * bentX[e] + .5 * length * length * s * bentStep[e] + .5 * anchor * (moved * moved - away * away);
            energy += .5 * x[e] * bentX[e] + .5 * anchor * away * away;
            descent += b[e] * s;
            curvature += s * curved[e];
        }
        out[4 * r] = change; out[4 * r + 1] = energy; out[4 * r + 2] = descent; out[4 * r + 3] = curvature;
    }
};
// The setup on the listed chunks and cells only: f over blocks of `width` consecutive indices, one per listed item.
template<class F> struct ListedBlocks {
    const Index* list; int64_t width; F f;
    VC_WINDING_FIELD_FN void operator()(int64_t e) const { f(int64_t(list[e / width]) * width + e % width); }
};
// Per listed chunk: MapRows on its rows.
struct MapChunkRows {
    MapRows rows; const Index* chunkStart; const Index* chunks;
    VC_WINDING_FIELD_FN void operator()(int64_t i) const { for (Index r = chunkStart[chunks[i]]; r < chunkStart[chunks[i] + 1]; ++r) rows(r); }
};
// Conjugate gradients per region, all regions of a pass at once and without the host: per region its own step
// sizes, Jacobi preconditioned (the inverse of the damped diagonal), stopped on its own. Per region 5 values in
// `state`: r . z, its start, alpha, beta, whether it goes on. Its dot products in regionParts parts first.
constexpr int64_t regionParts = 32;
struct MapRegionPartDot {
    const Index* entryStart; const Index* list; const double* a; const double* b; double* part;
    VC_WINDING_FIELD_FN void operator()(int64_t e) const {
        const int64_t q = e / regionParts;
        double total = 0;
        for (Index i = entryStart[q] + Index(e % regionParts); i < entryStart[q + 1]; i += Index(regionParts)) total += a[list[i]] * b[list[i]];
        part[e] = total;
    }
};
VC_WINDING_FIELD_FN double regionTotal(const double* part, int64_t q)
{
    double total = 0;
    for (int64_t k = 0; k < regionParts; ++k) total += part[q * regionParts + k];
    return total;
}
struct MapRegionCgStart {
    const double* part; double* state;
    VC_WINDING_FIELD_FN void operator()(int64_t q) const {
        double* s = state + 5 * q;
        s[0] = s[1] = regionTotal(part, q); s[2] = s[3] = 0; s[4] = s[0] > 0 ? 1. : 0.;
    }
};
struct MapRegionAlpha {
    const double* part; double* state;
    VC_WINDING_FIELD_FN void operator()(int64_t q) const {
        double* s = state + 5 * q;
        const double pap = regionTotal(part, q);
        if (!(pap > 0)) s[4] = 0;
        s[2] = s[4] > 0 ? s[0] / pap : 0.;
    }
};
// step += alpha p, r -= alpha ap, z = the inverse diagonal times r.
struct MapRegionUpdate {
    const Index* list; const Index* entryRegion; const double* state; const double* p; const double* ap; const double* inverse;
    double* step; double* r; double* z;
    VC_WINDING_FIELD_FN void operator()(int64_t i) const {
        const Index e = list[i];
        const double alpha = state[5 * entryRegion[i] + 2];
        if (alpha != 0) { step[e] += alpha * p[e]; r[e] -= alpha * ap[e]; }
        z[e] = inverse[e] * r[e];
    }
};
struct MapRegionBeta {
    const double* part; double tolerance; double* state;
    VC_WINDING_FIELD_FN void operator()(int64_t q) const {
        double* s = state + 5 * q;
        if (!(s[4] > 0)) { s[3] = 0; return; }
        const double next = regionTotal(part, q);
        s[3] = next / s[0]; s[0] = next;
        if (!(next > tolerance * tolerance * s[1])) s[4] = 0;
    }
};
// p = z + beta p
struct MapRegionDirection {
    const Index* list; const Index* entryRegion; const double* state; const double* z; double* p;
    VC_WINDING_FIELD_FN void operator()(int64_t i) const { const Index e = list[i]; p[e] = z[e] + state[5 * entryRegion[i] + 3] * p[e]; }
};
// Per region: whether its step is taken (it lowers the energy by a part of what its model predicts), and that ratio.
struct MapRegionJudge {
    const double* sums; const double* t; double* verdict;
    VC_WINDING_FIELD_FN void operator()(int64_t r) const {
        const double length = t[r], change = sums[4 * r], predicted = length * sums[4 * r + 2] - .5 * length * length * sums[4 * r + 3];
        const double ratio = predicted > 0 ? -change / predicted : 0.;
        verdict[2 * r] = length > 0 && predicted > 0 && change < HUGE_VAL && ratio > 1e-4 ? 1. : 0.;
        verdict[2 * r + 1] = ratio;
    }
};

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
    std::vector<Index> hollow;              // cells: 1 in the hollow core (MapCells::hollow), or empty: none
};
struct MapSolveOptions {
    MapShape shape{};
    double bend = 0, anchor = 0;            // per entry, as applied
    double rowWeight = 0, barrierWeight = 0;  // per row, per check point at full barrier weight
    double huber = 0;                       // the rows' Huber threshold, windings (0: least squares)
    double floor = 0, soft = 0;             // this level's
    double converge = 0;                    // converged when a step's predicted drop is below this part of the energy
    int maxRounds = 0;                      // Newton steps per level at most (the level is reported unconverged then)
    int coarse = 0;                         // WindingMapOptions::coarse
    // Before every round (with schwarz: every cycle): the rows' signed residuals at x in, their weights out (MapCells::rowFactor).
    std::function<void(const std::vector<double>& residual, std::vector<double>& factor)> reweigh;
    double seconds = 0;                     // no round starts after this long (0: no limit; reported unconverged)
    int iterations = 0;                     // CG iterations per step at most: a step whose system is not solved by then counts as unsolved
    double tolerance = 0;
    std::function<void(const std::string&)> progress;
};
struct MapOutcome {
    int rounds = 0, iterations = 0, unsolved = 0;  // unsolved: steps whose CG stopped above the tolerance
    int passes = 0;                         // region passes (between the rounds)
    bool converged = false;
    double energy = 0, leastDet = 0;
    double startSeconds = 0, solveSeconds = 0;
};

// The regions of a level (its 8 x 8 x 8-node blocks), on the host: per region its nodes, the cells touching them,
// and its touched entries; whether it exists (it or a region next to it has points) and is active.
struct MapRegions {
    struct Csr { std::vector<Index> start, items; };
    int64_t grid[3] = {0, 0, 0}, regions = 0, existing = 0;
    std::vector<int64_t> nodeRegion;
    Csr nodes, cells, touched;
    std::vector<char> exists, active;
    MapRegions(const MapLevelInput& in, int64_t slots) {
        for (int a = 0; a < 3; ++a) grid[a] = in.blocks[a];
        regions = grid[0] * grid[1] * grid[2];
        const int64_t nodeCount = in.nodes, cellCount = int64_t(in.cellChunk.size()) - 1;
        const uint64_t mask = (uint64_t(1) << spotBits) - 1;
        nodeRegion.resize(size_t(nodeCount));
        for (int64_t n = 0; n < nodeCount; ++n) {
            const uint64_t at = in.spot[size_t(n)];
            const int64_t i = int64_t(at & mask) >> 3, j = int64_t((at >> spotBits) & mask) >> 3, k = int64_t(at >> (2 * spotBits)) >> 3;
            nodeRegion[size_t(n)] = (k * grid[1] + j) * grid[0] + i;
        }
        std::vector<std::pair<int64_t, int64_t>> pairs;
        for (int64_t n = 0; n < nodeCount; ++n) pairs.emplace_back(n, nodeRegion[size_t(n)]);
        nodes = build(pairs);
        pairs.clear();
        std::vector<char> pointed(size_t(regions), 0);
        for (int64_t c = 0; c < cellCount; ++c) {
            int64_t found[corners];
            const int count = cellRegions(in, c, found);
            const bool rowed = in.cellChunk[size_t(c + 1)] != in.cellChunk[size_t(c)];
            for (int k = 0; k < count; ++k) { pairs.emplace_back(c, found[k]); if (rowed) pointed[size_t(found[k])] = 1; }
        }
        cells = build(pairs);
        pairs.clear();
        for (size_t t = 0; t < in.touchedNode.size(); ++t) {
            const int64_t n = int64_t(in.touchedNode[t]) % slots;
            if (n < nodeCount) pairs.emplace_back(int64_t(t), nodeRegion[size_t(n)]);
        }
        touched = build(pairs);
        exists.assign(size_t(regions), 0);
        for (int64_t q = 0; q < regions; ++q) {
            if (nodes.start[size_t(q + 1)] == nodes.start[size_t(q)]) continue;
            for (const int64_t other : around(q)) if (pointed[size_t(other)]) exists[size_t(q)] = 1;
            existing += exists[size_t(q)];
        }
        active = exists;
    }
    Csr build(const std::vector<std::pair<int64_t, int64_t>>& pairs) const {
        Csr out;
        out.start.assign(size_t(regions + 1), 0);
        for (const auto& [item, region] : pairs) ++out.start[size_t(region + 1)];
        for (int64_t q = 0; q < regions; ++q) out.start[size_t(q + 1)] += out.start[size_t(q)];
        out.items.resize(size_t(out.start[size_t(regions)]));
        auto fill = out.start;
        for (const auto& [item, region] : pairs) out.items[size_t(fill[size_t(region)]++)] = Index(item);
        return out;
    }
    // The regions of a cell's corners, once each.
    int cellRegions(const MapLevelInput& in, int64_t c, int64_t found[corners]) const {
        int count = 0;
        for (int k = 0; k < corners; ++k) {
            const int64_t region = nodeRegion[size_t(in.cellNode[size_t(c * mapEntries + k)])];
            if (std::find(found, found + count, region) == found + count) found[count++] = region;
        }
        return count;
    }
    // The region and the up to 26 next to it.
    std::vector<int64_t> around(int64_t region) const {
        const int64_t i = region % grid[0], j = region / grid[0] % grid[1], k = region / (grid[0] * grid[1]);
        std::vector<int64_t> out;
        for (int64_t dk = -1; dk <= 1; ++dk) for (int64_t dj = -1; dj <= 1; ++dj) for (int64_t di = -1; di <= 1; ++di) {
            const int64_t a = i + di, b = j + dj, c = k + dk;
            if (a >= 0 && b >= 0 && c >= 0 && a < grid[0] && b < grid[1] && c < grid[2]) out.push_back((c * grid[1] + b) * grid[0] + a);
        }
        return out;
    }
    int colour(int64_t region) const {
        return int(region % grid[0] & 1) | int(region / grid[0] % grid[1] & 1) << 1 | int(region / (grid[0] * grid[1]) & 1) << 2;
    }
    void wake(int64_t region) { for (const int64_t other : around(region)) if (exists[size_t(other)]) active[size_t(other)] = 1; }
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
    rung.value = backend.template array<double>(cells * mapEntries);
    // The packed rows: the chunks' sums, the cell's first chunk's holding the cell's (MapCellSum).
    {
        std::vector<Index> rowedOf(size_t(cells), -1);
        for (int64_t c = 0; c < cells; ++c)
            if (in.cellChunk[size_t(c + 1)] > in.cellChunk[size_t(c)]) rowedOf[size_t(c)] = in.cellChunk[size_t(c)];
        rung.rowedOf = backend.upload(rowedOf);
    }
    rung.packed = backend.template array<double>(chunks * mapPacked);
    rung.need = backend.template array<Index>(cells); rung.slot = backend.template array<Index>(cells);
    backend.each(cells, MapIndexFill{rung.slot.data(), -1});
    for (auto* column : {&rung.inverse, &rung.rhs, &rung.sol, &rung.applied, &rung.dir, &rung.mode}) *column = backend.template array<double>(entries);
    rung.bend = Bending{o.bend, {1, 1, 1}};
    rung.anchor = o.anchor;
    auto residual = backend.template array<double>(rows), coefficients = backend.template array<double>(rows * mapRowCoefficients);
    auto& partial = rung.packed;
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
        for (size_t below = ladder.size() - 1; below-- > 0;) rowMapRung(backend, *ladder[below], *ladder[below + 1]);
    }
    // The coarser rungs' cells from this level's, and their diagonals and eigenvalue bounds.
    const auto project = [&] {
        for (size_t at = ladder.size() - 1; at-- > 0;) {
            auto& other = *ladder[at];
            other.lambda = rung.lambda;
            projectMapRung(backend, other, *ladder[at + 1]);
            // (its anchor's right-hand side only goes to scratch)
            prepareMapRung(backend, other, other.applied.data(), other.applied.data());
        }
    };
    MapCells shape{rung.cellNode.data(), rowCell.data(), fraction.data(), target.data(), phase.data(), o.shape, in.lattice.cell,
                   o.rowWeight, o.floor, o.soft, o.barrierWeight};
    shape.huber = o.huber;
    const auto hollow = backend.upload(in.hollow);
    if (!in.hollow.empty()) shape.hollow = hollow.data();
    const auto apply = [&](const double* from, double* to) { applyRung(backend, rung, from, to, true); };
    // The blocks of `count` cells (of `list`, else all) at x: the rows' weight, and the pool where the barrier acts or
    // an entry has local damping.
    const auto assemble = [&](int64_t count, const Index* list) {
        rung.rowWeight = shape.rowWeight;
        backend.each(count, MapPoolNeed{shape, x.data(), list, rung.need.data()});
        poolMapRung(backend, rung, count, list);
        backend.each(rung.pooled, MapPoolFill{shape, x.data(), rung.blocks(), rung.poolCells.data(), rung.pool.data()});
    };
    const auto energy = [&](const double* at, const MapCells& with) {
        backend.each(count, on(MapCurve{near, rung.bend, slots, 0., at, ap.data()}));
        backend.each(rows, MapRows{with, at, residual.data(), nullptr});
        return .5 * backend.sum(count, on(Dot{at, ap.data()})) + backend.sum(count, on(MapAnchor{o.anchor, at, start.data()})) +
               backend.sum(rows, MapRowSum{residual.data(), with.rowWeight, 0, with.huber, with.rowFactor}) + backend.sum(cells, MapCellBarrier{with, at});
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
    // Regions (MapRegionTrial and on): one exists where it or a region next to it has points; only levels with many
    // of them solve them on their own (regionsFrom), between global rounds.
    constexpr int64_t regionsFrom = 64;
    constexpr int sweepsPerGlobal = 4;
    MapRegions plan(in, slots);
    const int64_t regions = plan.regions, existing = plan.existing;
    auto& active = plan.active;
    const auto& exists = plan.exists;
    const bool useRegions = existing >= regionsFrom;
    // Two-level Schwarz (o.coarse): the regions solve the fine part, the global steps only the part the rung
    // o.coarse below represents (the level's gradient restricted there, solved by CG on its Galerkin system with
    // the V-cycle below it, prolonged back); after every global step all regions are active again.
    const bool schwarz = useRegions && o.coarse > 0 && ladder.size() > 1;
    const size_t coarseAt = ladder.size() - 1 - std::min(size_t(o.coarse), ladder.size() - 1);
    const auto activateAll = [&] { active = exists; };
    std::vector<double> regionLambda(size_t(regions), lambdaLeast);
    auto bentX = backend.template array<double>(entries), bentStep = backend.template array<double>(entries);
    int passes = 0;
    double levelEnergy = 0;  // at the last global round
    // Back to every entry solved.
    const auto setGlobal = [&] {
        if (!rung.regional) return;
        rung.regional = false;
        rung.free = count;
        backend.each(entries, MapMark{slots, rung.mark.data()});
    };
    // One pass: the active regions of one colour, each its own step (length, verdict, damping).
    const auto regionPass = [&](int colour) {
        std::vector<int64_t> chosen;
        for (int64_t q = 0; q < regions; ++q) if (active[size_t(q)] && exists[size_t(q)] && plan.colour(q) == colour) chosen.push_back(q);
        if (chosen.empty()) return;
        const auto began = Clock::now();
        std::vector<Index> list, entryRegion, entryStart{0}, cellList, cellStart{0}, touchedList, chunkList;
        for (size_t q = 0; q < chosen.size(); ++q) {
            const size_t region = size_t(chosen[q]);
            for (int64_t c = 0; c < 3; ++c)
                for (Index i = plan.nodes.start[region]; i < plan.nodes.start[region + 1]; ++i) {
                    list.push_back(Index(c * slots + plan.nodes.items[size_t(i)]));
                    entryRegion.push_back(Index(q));
                }
            entryStart.push_back(Index(list.size()));
            cellList.insert(cellList.end(), plan.cells.items.begin() + plan.cells.start[region], plan.cells.items.begin() + plan.cells.start[region + 1]);
            cellStart.push_back(Index(cellList.size()));
            touchedList.insert(touchedList.end(), plan.touched.items.begin() + plan.touched.start[region], plan.touched.items.begin() + plan.touched.start[region + 1]);
        }
        for (const Index c : cellList)
            for (Index chunk = in.cellChunk[size_t(c)]; chunk < in.cellChunk[size_t(c) + 1]; ++chunk) chunkList.push_back(chunk);
        const int64_t chosenCount = int64_t(chosen.size()), listed = int64_t(list.size()), listedCells = int64_t(cellList.size()),
                      listedChunks = int64_t(chunkList.size());
        rung.region = backend.upload(list); rung.regionCells = backend.upload(cellList); rung.regionTouched = backend.upload(touchedList);
        rung.listedCells = listedCells; rung.listedTouched = int64_t(touchedList.size());
        const auto onEntry = backend.upload(entryRegion), entryFrom = backend.upload(entryStart), cellFrom = backend.upload(cellStart),
                   chunkOf = backend.upload(chunkList);
        std::vector<double> lambdas(chosen.size());
        for (size_t q = 0; q < chosen.size(); ++q) lambdas[q] = regionLambda[size_t(chosen[q])];
        const auto lambdaOf = backend.upload(lambdas);
        auto least = backend.template array<double>(chosenCount), good = backend.template array<double>(chosenCount),
             bad = backend.template array<double>(chosenCount), t = backend.template array<double>(chosenCount),
             sums = backend.template array<double>(4 * chosenCount), verdict = backend.template array<double>(2 * chosenCount),
             keptOf = backend.template array<double>(listedCells), cellNow = backend.template array<double>(listedCells),
             cellNext = backend.template array<double>(listedCells), parts = backend.template array<double>(regionParts * chosenCount),
             cgState = backend.template array<double>(5 * chosenCount);
        // Every other entry fixed: its mark off, and nothing in the vectors the system is applied to there.
        backend.each(entries, MapMarkClear{rung.mark.data()});
        backend.each(listed, Listed<MapMarkSet>{rung.region.data(), MapMarkSet{rung.mark.data()}});
        for (auto* v : {&p, &step}) backend.each(entries, Fill{v->data(), 0.});
        rung.regional = true;
        rung.free = listed;
        if (rung.entryLambda.size() != size_t(entries)) rung.entryLambda = backend.template array<double>(entries);
        backend.each(listed, MapRegionLambda{rung.region.data(), onEntry.data(), lambdaOf.data(), rung.entryLambda.data()});
        // The rows and cells of the listed cells only.
        backend.each(listedChunks, MapChunkRows{MapRows{shape, x.data(), residual.data(), coefficients.data()}, chunkStart.data(), chunkOf.data()});
        backend.each(listedChunks * mapPacked, ListedBlocks<MapChunkSum>{chunkOf.data(), mapPacked, MapChunkSum{chunkStart.data(), coefficients.data(), partial.data()}});
        backend.each(listedCells * mapPacked, ListedBlocks<MapCellSum>{rung.regionCells.data(), mapPacked, MapCellSum{cellChunk.data(), partial.data()}});
        assemble(listedCells, rung.regionCells.data());
        rung.lambda = lambdaLeast;  // (damped: each entry by its region's, entryLambda)
        prepareMapRung(backend, rung, start.data(), b.data(), false);
        const bool damped = rung.damped;
        rung.damped = false;
        apply(x.data(), ap.data());
        rung.damped = damped;
        backend.each(listed, on(Difference{b.data(), ap.data(), r.data()}));
        backend.each(listed, on(Copy{r.data(), b.data()}));
        const double setupSeconds = since(began);
        const auto solving = Clock::now();
        // Conjugate gradients per region (MapRegionPartDot and on), one recorded iteration replayed; the host looks
        // every `between` iterations whether a region goes on.
        double* z = rung.sol.data();
        const auto partDot = [&](const double* a, const double* c) {
            backend.each(regionParts * chosenCount, MapRegionPartDot{entryFrom.data(), rung.region.data(), a, c, parts.data()});
        };
        backend.each(listed, on(Multiply{rung.inverse.data(), r.data(), z}));
        backend.each(listed, on(Copy{z, p.data()}));
        partDot(r.data(), z);
        backend.each(chosenCount, MapRegionCgStart{parts.data(), cgState.data()});
        typename B::Recorded iteration;
        backend.record(iteration, [&] {
            apply(p.data(), ap.data());
            partDot(p.data(), ap.data());
            backend.each(chosenCount, MapRegionAlpha{parts.data(), cgState.data()});
            backend.each(listed, MapRegionUpdate{rung.region.data(), onEntry.data(), cgState.data(), p.data(), ap.data(), rung.inverse.data(), step.data(),
                                                 r.data(), z});
            partDot(r.data(), z);
            backend.each(chosenCount, MapRegionBeta{parts.data(), o.tolerance, cgState.data()});
            backend.each(listed, MapRegionDirection{rung.region.data(), onEntry.data(), cgState.data(), z, p.data()});
        });
        constexpr int between = 8;
        int iterations = 0;
        int64_t unsolved = chosenCount;
        std::vector<double> stateHost;
        while (iterations < o.iterations && unsolved > 0) {
            for (int k = 0; k < between; ++k) backend.replay(iteration);
            iterations += between;
            backend.download(cgState, stateHost);
            unsolved = 0;
            for (int64_t q = 0; q < chosenCount; ++q) unsolved += stateHost[size_t(5 * q + 4)] > 0;
        }
        const double cgSeconds = since(solving);
        outcome.iterations += iterations;
        ++passes;
        const auto checking = Clock::now();
        rung.damped = false;
        apply(step.data(), ap.data());
        rung.damped = damped;
        backend.each(listed, on(MapCurve{near, rung.bend, slots, 0., x.data(), bentX.data()}));
        backend.each(listed, on(MapCurve{near, rung.bend, slots, 0., step.data(), bentStep.data()}));
        const auto tryLengths = [&] {
            backend.each(listed, MapRegionTrial{rung.region.data(), onEntry.data(), x.data(), step.data(), t.data(), trial.data()});
            backend.each(listedCells, MapListedKept{MapCellKept{shape, x.data(), trial.data()}, rung.regionCells.data(), keptOf.data()});
            backend.each(chosenCount, MapRegionLeast{cellFrom.data(), keptOf.data(), least.data()});
        };
        // The full step; the cells it takes too near the floor get their local damping raised.
        backend.each(entries, Copy{x.data(), trial.data()});
        backend.each(chosenCount, Fill{t.data(), 1.});
        tryLengths();
        backend.each(listed, on(MapLocalDecay{local.data(), nextLocal.data(), lambdaLeast}));
        eachCell(backend, rung, MapLocalRaise{MapCellKept{shape, x.data(), trial.data()}, keep, local.data(), nextLocal.data()});
        backend.each(listed, on(Copy{nextLocal.data(), local.data()}));
        backend.each(chosenCount, MapRegionBisectStart{least.data(), keep, good.data(), bad.data(), t.data()});
        for (int k = 0; k < 12; ++k) {
            tryLengths();
            backend.each(chosenCount, MapRegionBisect{least.data(), keep, good.data(), bad.data(), t.data()});
        }
        backend.each(chosenCount, MapRegionLength{good.data(), t.data()});
        backend.each(listed, MapRegionTrial{rung.region.data(), onEntry.data(), x.data(), step.data(), t.data(), trial.data()});
        backend.each(listedCells, MapListedEnergy{shape, x.data(), chunkStart.data(), cellChunk.data(), residual.data(), rung.regionCells.data(), cellNow.data()});
        backend.each(listedCells, MapListedEnergy{shape, trial.data(), chunkStart.data(), cellChunk.data(), residual.data(), rung.regionCells.data(), cellNext.data()});
        backend.each(chosenCount, MapRegionSums{entryFrom.data(), rung.region.data(), cellFrom.data(), cellNow.data(), cellNext.data(), x.data(), step.data(),
                                                start.data(), b.data(), ap.data(), bentX.data(), bentStep.data(), o.anchor, t.data(), sums.data()});
        backend.each(chosenCount, MapRegionJudge{sums.data(), t.data(), verdict.data()});
        backend.each(listed, MapRegionTake{rung.region.data(), onEntry.data(), verdict.data(), trial.data(), x.data()});
        std::vector<double> sumsHost, lengthsHost, verdictHost;
        backend.download(sums, sumsHost); backend.download(t, lengthsHost); backend.download(verdict, verdictHost);
        // Per region: its damping as lambda's, done when its full step's predicted drop is below its share of what
        // ends the level (`converge` of the level's energy over the regions); a region that moved by more wakes its
        // neighbours.
        const double enough = o.converge * std::abs(levelEnergy) / double(existing);
        int64_t taken = 0, settled = 0;
        double drop = 0, lengthSum = 0;
        for (size_t q = 0; q < chosen.size(); ++q) {
            const size_t region = size_t(chosen[q]);
            const bool ok = verdictHost[2 * q] > 0;
            const double ratio = verdictHost[2 * q + 1], full = sumsHost[4 * q + 2] - .5 * sumsHost[4 * q + 3];
            double& own = regionLambda[region];
            if (ok) {
                ++taken; drop -= sumsHost[4 * q]; lengthSum += lengthsHost[q];
                if (ratio > .75) own = std::max(lambdaLeast, own / 3);
                else if (ratio < .25) own = 4 * own;
                if (-sumsHost[4 * q] > enough) plan.wake(int64_t(region));
            } else
                own = 4 * own;
            const bool done = (ok && full < enough) || own > lambdaMost;
            active[region] = !done;
            settled += done;
        }
        const double checkSeconds = since(checking);
        int64_t stillActive = 0;
        for (int64_t q = 0; q < regions; ++q) stillActive += active[size_t(q)] && exists[size_t(q)];
        if (o.progress)
            o.progress(level + ", pass " + std::to_string(passes) + " (colour " + std::to_string(colour) + "): " + std::to_string(chosenCount) + " regions, " +
                       std::to_string(listed / 3) + " nodes; setup " + fixed(setupSeconds, 3) + " s, CG " + fixed(cgSeconds, 3) + " s (" +
                       std::to_string(iterations) + " iterations, " + std::to_string(unsolved) + " regions unsolved), check " + fixed(checkSeconds, 3) + " s; " + std::to_string(taken) +
                       " taken (mean length " + fixed(taken ? lengthSum / double(taken) : 0., 3) + "), " + std::to_string(settled) + " settled, energy drop " +
                       fixed(drop, 5) + "; " + std::to_string(stillActive) + " of " + std::to_string(existing) + " regions active");
        setGlobal();
    };
    const auto timeUp = [&] { return o.seconds > 0 && since(started) >= o.seconds; };
    const auto anyActive = [&] { for (int64_t q = 0; q < regions; ++q) if (active[size_t(q)] && exists[size_t(q)]) return true; return false; };
    // The Schwarz global step (schwarz): r, the level's right-hand side, restricted down to rung coarseAt (each
    // rung's rhs - applied, applied zero), CG there for its system (cr: its right-hand side, then residual), the
    // solution prolonged back up into step.
    typename B::Recorded coarseCycle;
    auto& low = *ladder[coarseAt];
    const int64_t lowEntries = 3 * low.slots;
    typename B::template Array<double> cr, cp, cap, cstep;
    if (schwarz) for (auto* column : {&cr, &cp, &cap, &cstep}) *column = backend.template array<double>(lowEntries);
    const auto coarseStep = [&] {
        backend.each(count, on(Copy{r.data(), rung.rhs.data()}));
        for (size_t k = ladder.size() - 1; k > coarseAt; --k) {
            backend.each(3 * ladder[k]->slots, Fill{ladder[k]->applied.data(), 0.});
            restrictRung(backend, *ladder[k], *ladder[k - 1]);
        }
        backend.each(lowEntries, Copy{low.rhs.data(), cr.data()});
        backend.record(coarseCycle, [&] {
            backend.each(low.free, low.on(Copy{cr.data(), low.rhs.data()}));
            correct(backend, ladder, coarseAt, true);
        });
        const auto cg = conjugateGradients(backend, low.free, [&](auto f) { return low.on(f); },
                                           [&](const double* from, double* to) { applyRung(backend, low, from, to, true); },
                                           [&] { backend.replay(coarseCycle); }, cr.data(), low.sol.data(), cp.data(), cap.data(), cstep.data(),
                                           o.iterations, o.tolerance, [](int, double) {});
        backend.each(lowEntries, Copy{cstep.data(), low.sol.data()});
        for (size_t k = coarseAt + 1; k < ladder.size(); ++k) {
            backend.each(3 * ladder[k]->slots, Fill{ladder[k]->sol.data(), 0.});
            prolongRung(backend, *ladder[k], *ladder[k - 1]);
        }
        backend.each(count, on(Copy{rung.sol.data(), step.data()}));
        return cg;
    };
    // A global round: every entry; false to go on.
    const auto globalRound = [&]() -> bool {
        setGlobal();
        auto stage = Clock::now();
        // With Huber's loss the rows keep the weight they have in least squares together: each round (and the region
        // passes after it) divides it by the rows' mean weight in the reweighted system at x, so the curvature,
        // anchor and barrier keep their part against the data however many points are beyond the threshold.
        if (o.huber > 0) {
            backend.each(rows, MapRows{shape, x.data(), residual.data(), nullptr});
            shape.rowWeight = o.rowWeight * double(rows) / backend.sum(rows, MapRowSum{residual.data(), 0., 3, o.huber});
        }
        backend.each(rows, MapRows{shape, x.data(), residual.data(), coefficients.data()});
        backend.each(chunks * mapPacked, MapChunkSum{chunkStart.data(), coefficients.data(), partial.data()});
        backend.each(cells * mapPacked, MapCellSum{cellChunk.data(), partial.data()});
        assemble(cells, nullptr);
        rung.lambda = lambda;
        prepareMapRung(backend, rung, start.data(), b.data(), !schwarz);
        project();
        if (!schwarz)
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
        const auto cg = schwarz ? coarseStep() : conjugateGradients(backend, count, on, apply, precondition, r.data(), rung.sol.data(), p.data(),
                                                                    ap.data(), step.data(), o.iterations, o.tolerance, [](int, double) {});
        const double cgSeconds = since(stage);
        const double largest = (schwarz ? *ladder[coarseAt] : rung).largest;
        outcome.iterations += cg.iterations;
        if (!cg.started) { outcome.converged = true; return true; }
        const bool solved = cg.residual <= o.tolerance;
        outcome.unsolved += !solved;
        // The model's predicted drop along the step at length t: t descent - t^2 step . H step / 2, H undamped.
        double descent = backend.sum(count, on(Dot{b.data(), step.data()}));
        rung.damped = false;
        apply(step.data(), ap.data());
        rung.damped = damped;
        double curvature = backend.sum(count, on(Dot{step.data(), ap.data()}));
        // The coarse rung's system is the level's only in part (its bending and anchor its own): its step shortened
        // to the model's least along it where that is nearer.
        if (schwarz && descent > 0 && curvature > descent) {
            const double s = descent / curvature;
            backend.each(count, on(Combine{step.data(), s - 1, step.data(), step.data()}));
            descent *= s; curvature *= s * s;
        }
        const auto predict = [&](double t) { return t * descent - .5 * t * t * curvature; };
        if (!(predict(1.) > 0)) {
            levelEnergy = energy(x.data(), shape);
            if (o.progress) o.progress(level + ", round " + std::to_string(outcome.rounds + 1) + ": no descent (" + fixed(descent, 6) + ")");
            outcome.converged = true;
            return true;
        }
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
        levelEnergy = taken ? next : now;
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
                       "): setup " + fixed(setupSeconds, 3) + " s, CG " +
                       (schwarz ? "on the " + std::to_string(int64_t(ladder[coarseAt]->lattice.cell)) + "-voxel rung " : std::string()) +
                       fixed(cgSeconds, 3) + " s (" + std::to_string(cg.iterations) +
                       " iterations, largest eigenvalue over the diagonal " + fixed(largest / 1.2, 1) + ", residual " + fixed(cg.residual, 5) + (solved ? "" : ", NOT SOLVED") + "), check " + fixed(searchSeconds, 3) +
                       " s; " + (taken ? "taken" : "REFUSED") + " at length " + fixed(length, 4) + " (actual / predicted drop " + fixed(ratio, 3) +
                       "); energy " + fixed(now, 4) + " -> " + fixed(next, 4) + " (predicted drop " + fixed(predicted, 5) + "), least determinant bound " +
                       fixed(outcome.leastDet, 4) + ", " + std::to_string(blocked) + " cells blocking a full step, " +
                       fixed(100. * double(rung.pooled) / double(cells), 2) + " % of the cells with a dense block" + fit);
        }
        if (lambda > lambdaMost) return true;
        // (the full step's predicted drop: a step shortened for a few cells at the floor still measures the rest)
        if (taken && predict(1.) < o.converge * std::abs(now)) { outcome.converged = true; return true; }
        return false;
    };
    // Global rounds; between them, while regions are active, sweeps of region passes (sweepsPerGlobal at most).
    // Only a global round ends the level; when no region is left active it measures whether the level is done.
    // With schwarz the global step measures the coarse part only, and the total energy keeps falling (bending,
    // barrier) long after the points stop moving; the points' energy is no measure either, as the rows' weights
    // change between cycles (the fibers' weights, Huber's normalisation). The level is converged when the points stop
    // moving: every stallCycles cycles (a cycle: the global step and the sweeps after it) the mean change of the
    // points' residuals since the last such check is below stallMove of their mean |residual|.
    constexpr int stallCycles = 5;
    constexpr double stallMove = .02;
    auto checked = backend.template array<double>(schwarz ? rows : 0);
    bool haveChecked = false;
    typename B::template Array<double> rowFactor;
    std::vector<double> residualHost, factorHost;
    while (outcome.rounds < o.maxRounds && !timeUp()) {
        if (schwarz && outcome.rounds % stallCycles == 0) {
            backend.each(rows, MapRows{shape, x.data(), residual.data(), nullptr});
            const double size = backend.sum(rows, MapRowSum{residual.data(), 0., 1}) / double(rows);
            if (haveChecked) {
                const double moved = backend.sum(rows, MapRowMove{residual.data(), checked.data()}) / double(rows);
                if (o.progress)
                    o.progress(level + ", cycle " + std::to_string(outcome.rounds) + ": the points' residuals moved " + fixed(moved, 5) +
                               " windings on average in the last " + std::to_string(stallCycles) + " cycles (" + fixed(100. * moved / size, 3) +
                               " % of their mean |residual|, " + fixed(size, 4) + ")");
                if (moved < stallMove * size) { outcome.converged = true; break; }
            }
            backend.each(rows, MapCopy{residual.data(), checked.data()});
            haveChecked = true;
        }
        if (o.reweigh) {
            backend.each(rows, MapRows{shape, x.data(), residual.data(), nullptr});
            backend.download(residual, residualHost);
            o.reweigh(residualHost, factorHost);
            rowFactor = backend.upload(factorHost);
            shape.rowFactor = rowFactor.data();
        }
        const bool stop = globalRound();
        ++outcome.rounds;
        if (stop) {
            if (!schwarz || !outcome.converged) break;
            outcome.converged = false;
        }
        if (!useRegions) continue;
        for (int sweep = 0; sweep < sweepsPerGlobal && anyActive() && !timeUp(); ++sweep)
            for (int colour = 0; colour < 8 && !timeUp(); ++colour) regionPass(colour);
        if (!anyActive() || schwarz) activateAll();
    }
    setGlobal();
    outcome.energy = energy(x.data(), shape);
    outcome.leastDet = backend.least(cells, MapCellLeast{shape, x.data()});
    outcome.passes = passes;
    backend.download(x, values);
    outcome.solveSeconds = since(solving);
    return outcome;
}

}  // namespace vc::geometry::winding_field
