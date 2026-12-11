#pragma once
// The solve of one level of the winding map (geometry/WindingMap.hpp) with the winding field's machinery
// (WindingFieldKernels.hpp): its nodes and backends, the curvature stencil (once per component), the cell blocks and
// the conjugate gradients.
//
// The unknowns are the map's three canonical coordinates at every node, component-major: entry c * slots + n
// (slots = nodes + 1, the last being `none`). The terms:
// - rows: every point is pulled onto the canonical spiral sheet of its winding (least squares), linearised at every
//   Newton step (Gauss-Newton), on the 8 corners x 3 components of the point's cell;
// - a barrier on the determinant of the map's Jacobian at 27 check points of every cell with points: the map does
//   not fold; no step takes a determinant below the floor;
// - the curvature of every component (the winding field's), and a weak pull toward the start, so that what the
//   points leave free (the canonical height) stays as it starts.
// The rows and the barrier are per cell, 24 x 24 matrices set up at every step; the rest is applied per entry.
#include "geometry/WindingFieldKernels.hpp"
#include "vc_object_store/geometry/WindingPhase.hpp"

#include <cstdio>

namespace vc::geometry::winding_field {

constexpr int mapEntries = 3 * corners;     // a cell's corners, per component
constexpr int mapChecks = 27;               // check points of the determinant per cell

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
// The check point k of a cell, as a fraction of it.
VC_WINDING_FIELD_FN void checkFraction(int k, double f[3])
{
    f[0] = (2 * (k % 3) + 1) / 6.; f[1] = (2 * (k / 3 % 3) + 1) / 6.; f[2] = (2 * (k / 9) + 1) / 6.;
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

// The truncated logarithmic barrier on slack s below `soft`: 0 at and above it, growing without end toward 0.
VC_WINDING_FIELD_FN void detBarrier(double s, double soft, double& value, double& slope, double& curve)
{
    if (s >= soft) { value = slope = curve = 0; return; }
    value = s / soft - 1 - log(s / soft); slope = 1 / soft - 1 / s; curve = 1 / (s * s);
}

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
        double v[mapEntries], row[mapEntries];
        cells.load(x, c, v);
        for (int k = 0; k < mapChecks; ++k) {
            double f[3], value, slope, curve;
            checkFraction(k, f);
            const double det = cellDeterminant(v, f, cells.cell, row);
            detBarrier(det - cells.floor, cells.soft - cells.floor, value, slope, curve);
            if (!(curve > 0)) continue;
            double now = 0;
            for (int i = 0; i < mapEntries; ++i) now += row[i] * v[i];
            const double weight = cells.barrierWeight * curve, want = now - slope / curve;
            for (int i = 0; i < mapEntries; ++i) {
                b[i] += weight * row[i] * want;
                for (int j = 0; j < mapEntries; ++j) m[i * mapEntries + j] += weight * row[i] * row[j];
            }
        }
    }
};
// A cell's barrier energy at x; infinite where a determinant is at or below the floor.
struct MapCellBarrier {
    MapCells cells; const double* x;
    VC_WINDING_FIELD_FN double operator()(int64_t c) const {
        double v[mapEntries], total = 0;
        cells.load(x, c, v);
        for (int k = 0; k < mapChecks; ++k) {
            double f[3], value, slope, curve;
            checkFraction(k, f);
            const double s = cellDeterminant(v, f, cells.cell, nullptr) - cells.floor;
            if (!(s > 0)) return HUGE_VAL;
            detBarrier(s, cells.soft - cells.floor, value, slope, curve);
            total += cells.barrierWeight * value;
        }
        return total;
    }
};
// The least determinant at a cell's check points.
struct MapCellLeast {
    MapCells cells; const double* x;
    VC_WINDING_FIELD_FN double operator()(int64_t c) const {
        double v[mapEntries], least = HUGE_VAL;
        cells.load(x, c, v);
        for (int k = 0; k < mapChecks; ++k) {
            double f[3];
            checkFraction(k, f);
            least = fmin(least, cellDeterminant(v, f, cells.cell, nullptr));
        }
        return least;
    }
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
struct MapCurve {
    Net near; Bending bend; int64_t slots; double anchor; const double* in; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t e) const {
        const int64_t c = e / slots, n = e % slots;
        out[e] = bendApply(in + c * slots, near, n, bend) + anchor * in[e];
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
    Array<double> matrix, right, value, inverse, rhs, sol, applied, dir, mode, share;
    double largest = 0, scale = 1, solvedScale = -1;
    bool warm = false;
    std::vector<double> plain, walled;  // dense on the host when coarsest (walled stays zero: the barrier is in the cells)
    Array<double> solved;
    Net near() const { return state->near(); }
    template<class F> Listed<F> on(F f) const { return {list.data(), f}; }
};
template<class B> void applyRung(B& backend, MapRung<B>& rung, const double* in, double* to, bool)
{
    backend.each(rung.free, rung.on(MapCurve{rung.near(), rung.bend, rung.slots, rung.anchor, in, to}));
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
    double floor = 0, soft = 0;
    double barrierStart = 1, barrierEnd = 1;  // the barrier weight's factor over the rounds
    int rounds = 0, iterations = 0;         // CG iterations per step at most: a step whose system is not solved by then fails
    double tolerance = 0;
    std::function<void(const std::string&)> progress;
};
struct MapOutcome {
    int rounds = 0, iterations = 0, unsolved = 0;  // unsolved: steps whose CG stopped above the tolerance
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
            backend.each(other.cells * mapEntries * mapEntries, MapGalerkin{ladder[at + 1]->children.data(), ladder[at + 1]->matrix.data(), other.matrix.data()});
            // (its anchor's right-hand side and its cells' right-hand sides only go to scratch)
            prepareMapRung(backend, other, other.applied.data(), other.applied.data());
        }
    };
    MapCells shape{rung.cellNode.data(), rowCell.data(), fraction.data(), target.data(), phase.data(), o.shape, in.lattice.cell,
                   o.rowWeight, o.floor, o.soft, o.barrierWeight * o.barrierStart};
    const auto apply = [&](const double* from, double* to) { applyRung(backend, rung, from, to, true); };
    const auto energy = [&](const double* at, const MapCells& with) {
        backend.each(count, on(MapCurve{near, rung.bend, slots, 0., at, ap.data()}));
        backend.each(rows, MapRows{with, at, residual.data(), nullptr});
        return .5 * backend.sum(count, on(Dot{at, ap.data()})) + backend.sum(count, on(MapAnchor{o.anchor, at, start.data()})) +
               backend.sum(rows, MapRowSum{residual.data(), with.rowWeight, 0}) + backend.sum(cells, MapCellBarrier{with, at});
    };
    // z = a V-cycle down the ladder for r (the first level alone: the dense inverse when small, else sweeps).
    const auto precondition = [&] {
        backend.each(count, on(Copy{r.data(), rung.rhs.data()}));
        correct(backend, ladder, ladder.size() - 1, true);
    };
    outcome.leastDet = backend.least(cells, MapCellLeast{shape, x.data()});
    if (!(outcome.leastDet > o.floor)) throw std::runtime_error("the winding map starts with a determinant at or below its floor");
    outcome.startSeconds = since(started);
    if (o.progress)
        o.progress(level + ": " + std::to_string(nodes) + " nodes, " + std::to_string(cells) + " cells with points, " + std::to_string(rows) +
                   " rows in " + std::to_string(chunks) + " chunks; on the device,  in " + fixed(outcome.startSeconds, 2) + " s");
    const auto solving = Clock::now();
    for (; outcome.rounds < o.rounds; ++outcome.rounds) {
        const double t = o.rounds > 1 ? double(outcome.rounds) / double(o.rounds - 1) : 1.;
        shape.barrierWeight = o.barrierWeight * o.barrierStart * std::pow(o.barrierEnd / o.barrierStart, t);
        auto stage = Clock::now();
        backend.each(rows, MapRows{shape, x.data(), residual.data(), coefficients.data()});
        backend.each(chunks * mapPacked, MapChunkSum{chunkStart.data(), coefficients.data(), partial.data()});
        backend.each(cells * mapPacked, MapCellSum{cellChunk.data(), partial.data(), packed.data()});
        backend.each(cells, MapCellAssemble{shape, x.data(), packed.data(), rung.matrix.data(), rung.right.data()});
        prepareMapRung(backend, rung, start.data(), b.data());
        project();
        apply(x.data(), ap.data());
        backend.each(count, on(Difference{b.data(), ap.data(), r.data()}));
        // The descent along the step: minus the energy's gradient (r at the start) times the step.
        backend.each(count, on(Copy{r.data(), b.data()}));
        backend.sum(count, on(Dot{b.data(), b.data()}));
        const double setupSeconds = since(stage);
        stage = Clock::now();
        const auto cg = conjugateGradients(backend, count, on, apply, precondition, r.data(), rung.sol.data(), p.data(), ap.data(), step.data(),
                                           o.iterations, o.tolerance, [](int, double) {});
        const double cgSeconds = since(stage);
        outcome.iterations += cg.iterations;
        if (!cg.started) break;
        const bool solved = cg.residual <= o.tolerance;
        outcome.unsolved += !solved;
        const double descent = backend.sum(count, on(Dot{b.data(), step.data()}));
        if (!(descent > 0)) break;
        stage = Clock::now();
        const double now = energy(x.data(), shape);
        double length = 1, next = now;
        int halvings = 0;
        for (; halvings < 30; ++halvings, length *= .5) {
            backend.each(count, on(Combine{x.data(), length, step.data(), trial.data()}));
            if (!(backend.least(cells, MapCellLeast{shape, trial.data()}) > o.floor)) continue;
            next = energy(trial.data(), shape);
            if (next <= now - 1e-4 * length * descent) break;
        }
        const double searchSeconds = since(stage);
        if (halvings == 30) break;
        backend.each(count, on(Copy{trial.data(), x.data()}));
        outcome.energy = next;
        outcome.leastDet = backend.least(cells, MapCellLeast{shape, x.data()});
        // The residuals are the trial's, now x's.
        const double within = backend.sum(rows, MapRowSum{residual.data(), 0., 2}) / double(rows),
                     mean = backend.sum(rows, MapRowSum{residual.data(), 0., 1}) / double(rows);
        if (o.progress)
            o.progress(level + ", round " + std::to_string(outcome.rounds + 1) + ": setup " + fixed(setupSeconds, 3) + " s, CG " +
                       fixed(cgSeconds, 3) + " s (" + std::to_string(cg.iterations) + " iterations, residual " + fixed(cg.residual, 5) +
                       (solved ? "" : ", NOT SOLVED") + "), line search " + fixed(searchSeconds, 3) + " s (step " + fixed(length, 4) + "); energy " +
                       fixed(now, 4) + " -> " + fixed(next, 4) + ", least determinant " + fixed(outcome.leastDet, 3) + "; " + fixed(100. * within, 2) +
                       " % of the points within half a winding of their sheet, mean |residual| " + fixed(mean, 3) + " windings");
    }
    backend.download(x, values);
    outcome.solveSeconds = since(solving);
    return outcome;
}

}  // namespace vc::geometry::winding_field
