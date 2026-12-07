#pragma once
// The solve of the winding field levels (geometry/WindingField.hpp), written
// once for the CPU threads and for CUDA: every step is a small function object
// applied to all nodes or rows of a level, and `solveLevels` runs them through
// a backend that owns the arrays (host vectors or device buffers). On CUDA the
// arrays stay on the device from the coarsest level to the finest; only the
// final values come back.
//
// A level's nodes are numbered compactly. A level solves only the nodes within a
// few cells of the target winding as the next coarser level places it; the
// others stay fixed at the coarser level's values, and are what a solved node
// at the edge of the solved part sees as its neighbours.
#include "vc_object_store/ParallelFor.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef __CUDACC__
#define VC_WINDING_FIELD_FN __host__ __device__ inline
#else
#define VC_WINDING_FIELD_FN inline
#endif

namespace vc::geometry::winding_field {

using Index = int32_t;
constexpr int corners = 8, sides = 6;

// The node grid of a level: node (i,j,k) at origin + cell*(i,j,k) has the dense index (k*shape[1]+j)*shape[0]+i.
struct Lattice { double origin[3]; double cell; int64_t shape[3]; };

// One level as the host states it.
struct LevelInput {
    Lattice lattice{};
    int64_t nodes = 0;
    std::vector<Index> dense;                  // nodes: each node's dense index
    std::vector<Index> map;                    // dense nodes: the node there, -1 none
    std::vector<Index> neighbour;              // nodes x sides: the node before and after along X, Y, Z; -1 none
    std::array<std::vector<double>,3> wanted;  // nodes: the weighted normals spread to the node
    std::array<double,3> direction{};          // the one direction of all nodes, on the level without a coarser one
    // Least-squares rows, each on the 8 corners of a cell: the row's value is pulled into [low, high].
    // The rows of one cell act together, as one matrix on its corners.
    std::vector<Index> rowCell;                // rows: the row's cell in the lists below
    std::vector<double> rowCoefficient;        // rows x corners
    std::vector<double> rowWeight, rowLow, rowHigh;
    std::vector<Index> cellNode;               // cells with rows x corners
    std::vector<Index> cellStart, cellRow;     // per cell, its rows: cellRow[cellStart[c] .. cellStart[c+1])
    // The cells transposed: per node that is a corner of such a cell, the slots (cell * corners + corner).
    std::vector<Index> touchedNode, touchedStart, entrySlot;
};

struct SolveOptions {
    double spacing = 0, smooth = 0, couple = 0;
    double least = 0;   // the least density, windings per voxel
    double turn = 0;    // radians a direction may turn from the coarser level's
    double focus = 0;   // cells around the target winding that a level solves; 0 all nodes
    int iterations = 0, rounds = 0, sweeps = 0;
    double tolerance = 0;
};

struct LevelOutcome {
    int64_t solved = 0;
    int rounds = 0, iterations = 0;
    double residual = 0;
    int64_t heldBounds = 0;
    double maxAngle = 0, minAlong = 0;
    double startSeconds = 0;  // arrays to the backend, the start from the coarser level, the choice of the solved nodes
    double solveSeconds = 0;  // the rounds and the checks
};

struct Fill {
    double* out; double value;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { out[n] = value; }
};
struct Copy {
    const double* in; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { out[n] = in[n]; }
};
// out = a + scale * b
struct Combine {
    const double* a; double scale; const double* b; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { out[n] = a[n] + scale * b[n]; }
};
struct Multiply {
    const double* a; const double* b; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { out[n] = a[n] * b[n]; }
};
struct Dot {
    const double* a; const double* b;
    VC_WINDING_FIELD_FN double operator()(int64_t n) const { return a[n] * b[n]; }
};

// A function object over the listed nodes only.
template<class F> struct Listed {
    const Index* list; F f;
    VC_WINDING_FIELD_FN auto operator()(int64_t i) const { return f(list[i]); }
};
// Marks the nodes a level solves: those within `reach` voxels of the target winding (value 0), by
// the winding number and the density they start with. Returns 1 for a marked node.
struct Near {
    const double* x; const double* density; double reach; Index* solved;
    VC_WINDING_FIELD_FN double operator()(int64_t n) const {
        solved[n] = !(reach > 0) || fabs(x[n]) <= reach * density[n];
        return double(solved[n]);
    }
};

// The gradient at a node from its neighbours along each axis.
VC_WINDING_FIELD_FN void nodeGradient(const double* x, const Index* neighbour, int64_t n, double cell, double g[3])
{
    for (int a = 0; a < 3; ++a) {
        const Index below = neighbour[sides*n + 2*a], above = neighbour[sides*n + 2*a + 1];
        double difference = 0;
        if (below >= 0) difference += x[n] - x[below];
        if (above >= 0) difference += x[above] - x[n];
        g[a] = below >= 0 || above >= 0 ? difference / (cell * double((below >= 0) + (above >= 0))) : 0.;
    }
}

// A node's start from the coarser level: winding number, density and direction by trilinear
// interpolation over the coarse nodes there are. Returns 1 for a node without a direction.
struct Prolong {
    Lattice fine, coarse;
    const Index* dense; const Index* coarseMap;
    const double* fromX; const double* fromDensity; const double* fromDirection[3];
    double* x; double* density; double* direction[3];
    double least;
    VC_WINDING_FIELD_FN double operator()(int64_t n) const {
        const int64_t at = dense[n];
        const int64_t ijk[3] = {at % fine.shape[0], at / fine.shape[0] % fine.shape[1], at / (fine.shape[0] * fine.shape[1])};
        const int64_t stride[3] = {1, coarse.shape[0], coarse.shape[0] * coarse.shape[1]};
        double f[3], value = 0, dense_ = 0, to[3] = {0, 0, 0}, total = 0;
        int64_t base = 0;
        bool inside = true;
        for (int a = 0; a < 3; ++a) {
            const double g = (fine.origin[a] + fine.cell * double(ijk[a]) - coarse.origin[a]) / coarse.cell, i = floor(g);
            if (!(i >= 0) || !(i < double(coarse.shape[a] - 1))) inside = false;
            f[a] = g - i; base += int64_t(i) * stride[a];
        }
        for (int c = 0; inside && c < corners; ++c) {
            const Index m = coarseMap[base + (c & 1) * stride[0] + ((c >> 1) & 1) * stride[1] + ((c >> 2) & 1) * stride[2]];
            if (m < 0) continue;
            const double w = (c & 1 ? f[0] : 1 - f[0]) * ((c >> 1) & 1 ? f[1] : 1 - f[1]) * ((c >> 2) & 1 ? f[2] : 1 - f[2]);
            value += w * fromX[m]; dense_ += w * fromDensity[m]; total += w;
            for (int a = 0; a < 3; ++a) to[a] += w * fromDirection[a][m];
        }
        x[n] = total > 0 ? value / total : 0.;
        density[n] = fmax(least, total > 0 ? dense_ / total : 0.);
        const double length = sqrt(to[0]*to[0] + to[1]*to[1] + to[2]*to[2]);
        for (int a = 0; a < 3; ++a) direction[a][n] = length > 1e-12 ? to[a] / length : 0.;
        return length > 1e-12 ? 0. : 1.;
    }
};

// Where each row pulls now: to the end of its range the value is beyond (a row with one wanted
// value always pulls). Returns 1 for a held row that has a range.
struct RowState {
    const double* x; const Index* rowCell; const Index* cellNode; const double* coefficient;
    const double* weight; const double* low; const double* high;
    double* nowWeight; double* target;
    VC_WINDING_FIELD_FN double operator()(int64_t r) const {
        double v = 0;
        for (int c = 0; c < corners; ++c) v += coefficient[r*corners + c] * x[cellNode[rowCell[r]*corners + c]];
        const bool ranged = low[r] != high[r], pulls = !ranged || v < low[r] || v > high[r];
        nowWeight[r] = pulls ? weight[r] : 0.;
        target[r] = fmin(fmax(v, low[r]), high[r]);
        return ranged && pulls ? 1. : 0.;
    }
};
// The edges of a node: every difference of the winding number along an edge is pulled to
// the mean of density times direction at its two ends. Starts the right-hand side and the diagonal.
struct EdgeSetup {
    const Index* neighbour; const double* density; const double* direction[3];
    double tension, cell;
    double* b; double* diagonal;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        double total = 0; int count = 0;
        for (int a = 0; a < 3; ++a) {
            const Index below = neighbour[sides*n + 2*a], above = neighbour[sides*n + 2*a + 1];
            const double here = density[n] * direction[a][n];
            if (below >= 0) { total += .5 * (density[below] * direction[a][below] + here); ++count; }
            if (above >= 0) { total -= .5 * (here + density[above] * direction[a][above]); ++count; }
        }
        b[n] = tension * cell * total; diagonal[n] = tension * double(count);
    }
};
// The rows of one cell as they pull now: their matrix on the cell's corners and their right-hand side.
struct CellSetup {
    const Index* cellStart; const Index* cellRow; const double* coefficient; const double* nowWeight; const double* target;
    double* matrix; double* right;
    VC_WINDING_FIELD_FN void operator()(int64_t cell) const {
        double* m = matrix + cell * corners * corners;
        double* b = right + cell * corners;
        for (int k = 0; k < corners * corners; ++k) m[k] = 0;
        for (int k = 0; k < corners; ++k) b[k] = 0;
        for (Index e = cellStart[cell]; e < cellStart[cell+1]; ++e) {
            const Index r = cellRow[e];
            if (!(nowWeight[r] > 0)) continue;
            const double* c = coefficient + int64_t(r) * corners;
            for (int i = 0; i < corners; ++i) {
                const double scaled = nowWeight[r] * c[i];
                b[i] += scaled * target[r];
                for (int j = 0; j < corners; ++j) m[i*corners + j] += scaled * c[j];
            }
        }
    }
};
// Adds the cells to the right-hand side and the diagonal, one touched solved node at a time.
struct TouchedSetup {
    const Index* solved; const Index* touchedNode; const Index* touchedStart; const Index* entrySlot;
    const double* matrix; const double* right;
    double* b; double* diagonal;
    VC_WINDING_FIELD_FN void operator()(int64_t t) const {
        if (!solved[touchedNode[t]]) return;
        double total = 0, square = 0;
        for (Index e = touchedStart[t]; e < touchedStart[t+1]; ++e) {
            const int64_t slot = entrySlot[e], corner = slot % corners;
            total += right[slot]; square += matrix[(slot - corner) * corners + corner * (corners + 1)];
        }
        b[touchedNode[t]] += total; diagonal[touchedNode[t]] += square;
    }
};
// diagonal -> 1 / diagonal; returns 1 for a node without an equation.
struct Invert {
    double* diagonal;
    VC_WINDING_FIELD_FN double operator()(int64_t n) const {
        if (!(diagonal[n] > 0)) return 1.;
        diagonal[n] = 1 / diagonal[n];
        return 0.;
    }
};
struct ApplyEdges {
    const Index* neighbour; const double* in; double tension; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        double total = 0;
        for (int k = 0; k < sides; ++k) if (const Index m = neighbour[sides*n + k]; m >= 0) total += in[n] - in[m];
        out[n] = tension * total;
    }
};
// value[cell x corners] = the cell's matrix times `in` at its corners.
struct CellsForward {
    const double* in; const Index* cellNode; const double* matrix; double* value;
    VC_WINDING_FIELD_FN void operator()(int64_t cell) const {
        double at[corners];
        for (int c = 0; c < corners; ++c) at[c] = in[cellNode[cell*corners + c]];
        for (int i = 0; i < corners; ++i) {
            double v = 0;
            for (int j = 0; j < corners; ++j) v += matrix[(cell*corners + i)*corners + j] * at[j];
            value[cell*corners + i] = v;
        }
    }
};
struct CellsBack {
    const Index* solved; const Index* touchedNode; const Index* touchedStart; const Index* entrySlot;
    const double* value; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t t) const {
        if (!solved[touchedNode[t]]) return;
        double v = 0;
        for (Index e = touchedStart[t]; e < touchedStart[t+1]; ++e) v += value[entrySlot[e]];
        out[touchedNode[t]] += v;
    }
};

// One sweep of direction and density at a node: toward its normals, its neighbours and the
// gradient of the winding number; the direction within its turn from the coarser level's, the
// density at least `least`.
struct Relax {
    const Index* neighbour; const double* x;
    const double* direction[3]; const double* density;
    const double* reference[3]; const double* wanted[3];
    double* nextDirection[3]; double* nextDensity;
    double cell, spacing, smoothEdge, coupleVolume, least, cosTurn, sinTurn;
    bool turns;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        double g[3], to[3] = {0, 0, 0}, densities = 0;
        nodeGradient(x, neighbour, n, cell, g);
        int count = 0;
        for (int k = 0; k < sides; ++k) if (const Index m = neighbour[sides*n + k]; m >= 0) {
            for (int a = 0; a < 3; ++a) to[a] += direction[a][m];
            densities += density[m]; ++count;
        }
        for (int a = 0; a < 3; ++a) to[a] = wanted[a][n] + smoothEdge * to[a] + coupleVolume * spacing * g[a];
        const double length = sqrt(to[0]*to[0] + to[1]*to[1] + to[2]*to[2]);
        if (!turns || !(length > 1e-12)) {
            for (int a = 0; a < 3; ++a) to[a] = direction[a][n];
        } else {
            double along = 0;
            for (int a = 0; a < 3; ++a) { to[a] /= length; along += to[a] * reference[a][n]; }
            if (along < cosTurn) {
                double side[3], sideLength = 0;
                for (int a = 0; a < 3; ++a) { side[a] = to[a] - along * reference[a][n]; sideLength += side[a] * side[a]; }
                sideLength = sqrt(sideLength);
                for (int a = 0; a < 3; ++a)
                    to[a] = sideLength > 1e-12 ? cosTurn * reference[a][n] + sinTurn * side[a] / sideLength : reference[a][n];
            }
        }
        double rise = 0;
        for (int a = 0; a < 3; ++a) { nextDirection[a][n] = to[a]; rise += g[a] * to[a]; }
        nextDensity[n] = fmax(least, (coupleVolume * rise + smoothEdge * densities) / (coupleVolume + smoothEdge * double(count)));
    }
};

// The cosine of the widest angle between a node's direction and its neighbours'.
struct Agreement {
    const Index* neighbour; const double* direction[3];
    VC_WINDING_FIELD_FN double operator()(int64_t n) const {
        double lowest = 1;
        for (int k = 0; k < sides; ++k) if (const Index m = neighbour[sides*n + k]; m >= 0)
            lowest = fmin(lowest, direction[0][n]*direction[0][m] + direction[1][n]*direction[1][m] + direction[2][n]*direction[2][m]);
        return lowest;
    }
};
// The rise of the winding number along the direction at a node, windings per voxel.
struct Along {
    const Index* neighbour; const double* x; const double* direction[3]; double cell;
    VC_WINDING_FIELD_FN double operator()(int64_t n) const {
        double g[3];
        nodeGradient(x, neighbour, n, cell, g);
        return g[0]*direction[0][n] + g[1]*direction[1][n] + g[2]*direction[2][n];
    }
};
// 1 for a pocket: a node strictly above or below all its 26 neighbours, all of them nodes.
struct Pocket {
    Lattice lattice; const Index* dense; const Index* map; const double* x;
    VC_WINDING_FIELD_FN double operator()(int64_t n) const {
        const int64_t at = dense[n];
        bool above = true, below = true;
        for (int dk = -1; dk <= 1; ++dk) for (int dj = -1; dj <= 1; ++dj) for (int di = -1; di <= 1; ++di) {
            if (!dk && !dj && !di) continue;
            const Index m = map[at + (dk * lattice.shape[1] + dj) * lattice.shape[0] + di];
            if (m < 0) return 0.;
            above = above && x[n] > x[m]; below = below && x[n] < x[m];
        }
        return above || below ? 1. : 0.;
    }
};

// What a level leaves for the next finer one.
template<class B> struct LevelState {
    Lattice lattice{};
    typename B::template Array<Index> map;
    typename B::template Array<double> x, density;
    std::array<typename B::template Array<double>,3> direction;
};

// The backend on CPU threads.
struct HostBackend {
    template<class T> using Array = std::vector<T>;
    size_t workers;
    template<class T> Array<T> array(int64_t count) const { return Array<T>(size_t(count)); }
    template<class T> Array<T> upload(const std::vector<T>& host) const { return host; }
    void download(const Array<double>& from, std::vector<double>& to) const { to = from; }
    void select(int64_t count, const Array<Index>& mark, int64_t listed, Array<Index>& list) const {
        list.clear(); list.reserve(size_t(listed));
        for (int64_t n = 0; n < count; ++n) if (mark[size_t(n)]) list.push_back(Index(n));
    }
    // `work(first, end, block)` over the blocks of [0, count).
    template<class F> size_t blocks(int64_t count, const F& work) const {
        const int64_t grain = std::max<int64_t>(1024, count / int64_t(workers * 8));
        const size_t total = size_t((count + grain - 1) / grain);
        objects::parallelFor(total, workers, [&](size_t block) { work(int64_t(block) * grain, std::min(count, int64_t(block + 1) * grain), block); });
        return total;
    }
    template<class F> void each(int64_t count, const F& f) const {
        blocks(count, [&](int64_t first, int64_t end, size_t) { for (int64_t n = first; n < end; ++n) f(n); });
    }
    template<class F> std::vector<double> reduce(int64_t count, const F& f, bool least) const {
        std::vector<double> partial(size_t(std::max<int64_t>(count, 1)));
        partial.resize(blocks(count, [&](int64_t first, int64_t end, size_t block) {
            double v = f(first);
            for (int64_t n = first + 1; n < end; ++n) { const double next = f(n); v = least ? std::min(v, next) : v + next; }
            partial[block] = v;
        }));
        return partial;
    }
    template<class F> double sum(int64_t count, const F& f) const {
        double total = 0;
        for (const double v : reduce(count, f, false)) total += v;
        return total;
    }
    template<class F> double least(int64_t count, const F& f) const {
        if (count <= 0) throw std::invalid_argument("the least of no winding field nodes");
        const auto parts = reduce(count, f, true);
        return *std::min_element(parts.begin(), parts.end());
    }
};

// The levels [first, end) of `inputs` (coarsest first), from the state `previous` of the level before
// them, which then holds the state of the last one solved. Returns the winding number at the nodes
// of the last level of `inputs` when that is among them.
template<class B>
std::vector<double> solveLevels(B& backend, const std::vector<LevelInput>& inputs, size_t first, size_t end, const SolveOptions& options,
                                std::vector<LevelOutcome>& outcomes, std::unique_ptr<LevelState<B>>& previous)
{
    std::vector<double> values;
    using Clock = std::chrono::steady_clock;
    const auto since = [](Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); };
    for (size_t level = first; level < end; ++level) {
        const auto& in = inputs[level];
        const auto started = Clock::now();
        const int64_t nodes = in.nodes, rows = int64_t(in.rowWeight.size()), touched = int64_t(in.touchedNode.size()),
                      cells = int64_t(in.cellNode.size()) / corners;
        const double cell = in.lattice.cell, edge = cell / options.spacing, volume = edge * edge * edge;
        // One edge between two nodes: cell volume (cell/spacing)^3 times the squared gradient (spacing/cell)^2 of a unit difference.
        const double tension = options.couple * edge;
        auto state = std::make_unique<LevelState<B>>();
        state->lattice = in.lattice;
        state->map = backend.upload(in.map);
        state->x = backend.template array<double>(nodes);
        state->density = backend.template array<double>(nodes);
        for (auto& column : state->direction) column = backend.template array<double>(nodes);
        const auto dense = backend.upload(in.dense), neighbour = backend.upload(in.neighbour);
        const std::array wanted{backend.upload(in.wanted[0]), backend.upload(in.wanted[1]), backend.upload(in.wanted[2])};
        auto& x = state->x;
        auto& density = state->density;
        auto& direction = state->direction;
        if (previous) {
            const double lost = backend.sum(nodes, Prolong{in.lattice, previous->lattice, dense.data(), previous->map.data(),
                previous->x.data(), previous->density.data(),
                {previous->direction[0].data(), previous->direction[1].data(), previous->direction[2].data()},
                x.data(), density.data(), {direction[0].data(), direction[1].data(), direction[2].data()}, options.least});
            if (lost > 0) throw std::runtime_error("a winding field node has no direction on the coarser level");
        } else {
            backend.each(nodes, Fill{density.data(), 1 / options.spacing});
            for (size_t a = 0; a < 3; ++a) backend.each(nodes, Fill{direction[a].data(), in.direction[a]});
        }
        const bool turns = bool(previous);
        previous.reset();
        // The solved nodes, in order.
        auto mark = backend.template array<Index>(nodes);
        typename B::template Array<Index> list;
        LevelOutcome outcome;
        outcome.solved = int64_t(backend.sum(nodes, Near{x.data(), density.data(), options.focus * cell, mark.data()}));
        backend.select(nodes, mark, outcome.solved, list);
        const int64_t free = outcome.solved;
        const auto on = [&](auto f) { return Listed<decltype(f)>{list.data(), f}; };
        // Every node turns at most `turn` from the direction it starts with.
        std::array reference{backend.template array<double>(nodes), backend.template array<double>(nodes), backend.template array<double>(nodes)};
        std::array nextDirection{backend.template array<double>(nodes), backend.template array<double>(nodes), backend.template array<double>(nodes)};
        auto nextDensity = backend.template array<double>(nodes);
        for (size_t a = 0; a < 3; ++a) {
            backend.each(nodes, Copy{direction[a].data(), reference[a].data()});
            backend.each(nodes, Copy{direction[a].data(), nextDirection[a].data()});
        }
        backend.each(nodes, Copy{density.data(), nextDensity.data()});
        const auto rowCell = backend.upload(in.rowCell), cellNode = backend.upload(in.cellNode), cellStart = backend.upload(in.cellStart),
                   cellRow = backend.upload(in.cellRow), touchedNode = backend.upload(in.touchedNode),
                   touchedStart = backend.upload(in.touchedStart), entrySlot = backend.upload(in.entrySlot);
        const auto rowCoefficient = backend.upload(in.rowCoefficient), rowWeight = backend.upload(in.rowWeight),
                   rowLow = backend.upload(in.rowLow), rowHigh = backend.upload(in.rowHigh);
        auto nowWeight = backend.template array<double>(rows), target = backend.template array<double>(rows),
             cellMatrix = backend.template array<double>(cells * corners * corners), cellRight = backend.template array<double>(cells * corners),
             cellValue = backend.template array<double>(cells * corners);
        // The search direction p is zero on the nodes not solved.
        auto b = backend.template array<double>(nodes), inverse = backend.template array<double>(nodes), r = backend.template array<double>(nodes),
             z = backend.template array<double>(nodes), ap = backend.template array<double>(nodes), p = backend.template array<double>(nodes);
        const auto apply = [&](const double* from, double* to) {
            backend.each(free, on(ApplyEdges{neighbour.data(), from, tension, to}));
            backend.each(cells, CellsForward{from, cellNode.data(), cellMatrix.data(), cellValue.data()});
            backend.each(touched, CellsBack{mark.data(), touchedNode.data(), touchedStart.data(), entrySlot.data(), cellValue.data(), to});
        };
        // The selection above waited for the device, so the start ends here.
        outcome.startSeconds = since(started);
        const auto solving = Clock::now();
        for (; outcome.rounds < options.rounds; ++outcome.rounds) {
            // The winding number for the current direction and density: Jacobi-preconditioned conjugate gradients.
            outcome.heldBounds = int64_t(backend.sum(rows, RowState{x.data(), rowCell.data(), cellNode.data(), rowCoefficient.data(), rowWeight.data(),
                                                                    rowLow.data(), rowHigh.data(), nowWeight.data(), target.data()}));
            backend.each(free, on(EdgeSetup{neighbour.data(), density.data(), {direction[0].data(), direction[1].data(), direction[2].data()},
                                         tension, cell, b.data(), inverse.data()}));
            backend.each(cells, CellSetup{cellStart.data(), cellRow.data(), rowCoefficient.data(), nowWeight.data(), target.data(),
                                          cellMatrix.data(), cellRight.data()});
            backend.each(touched, TouchedSetup{mark.data(), touchedNode.data(), touchedStart.data(), entrySlot.data(),
                                               cellMatrix.data(), cellRight.data(), b.data(), inverse.data()});
            if (backend.sum(free, on(Invert{inverse.data()})) > 0) throw std::runtime_error("a winding field node has no equation");
            backend.each(free, on(Multiply{b.data(), inverse.data(), z.data()}));
            const double scale = backend.sum(free, on(Dot{b.data(), z.data()}));
            if (!(scale > 0)) throw std::runtime_error("the winding field has no nonzero sample");
            apply(x.data(), ap.data());
            backend.each(free, on(Combine{b.data(), -1., ap.data(), r.data()}));
            backend.each(free, on(Multiply{r.data(), inverse.data(), z.data()}));
            backend.each(free, on(Copy{z.data(), p.data()}));
            double rz = backend.sum(free, on(Dot{r.data(), z.data()}));
            for (int iteration = 0; iteration < options.iterations && rz > options.tolerance * options.tolerance * scale; ++iteration, ++outcome.iterations) {
                apply(p.data(), ap.data());
                const double pap = backend.sum(free, on(Dot{p.data(), ap.data()}));
                if (!(pap > 0)) throw std::runtime_error("the winding field system is not positive definite");
                const double alpha = rz / pap;
                backend.each(free, on(Combine{x.data(), alpha, p.data(), x.data()}));
                backend.each(free, on(Combine{r.data(), -alpha, ap.data(), r.data()}));
                backend.each(free, on(Multiply{r.data(), inverse.data(), z.data()}));
                const double next = backend.sum(free, on(Dot{r.data(), z.data()}));
                backend.each(free, on(Combine{z.data(), next / rz, p.data(), p.data()}));
                rz = next;
            }
            outcome.residual = std::sqrt(rz / scale);
            for (int sweep = 0; sweep < options.sweeps; ++sweep) {
                backend.each(free, on(Relax{neighbour.data(), x.data(), {direction[0].data(), direction[1].data(), direction[2].data()}, density.data(),
                    {reference[0].data(), reference[1].data(), reference[2].data()}, {wanted[0].data(), wanted[1].data(), wanted[2].data()},
                    {nextDirection[0].data(), nextDirection[1].data(), nextDirection[2].data()}, nextDensity.data(),
                    cell, options.spacing, options.smooth * edge, options.couple * volume, options.least,
                    std::cos(options.turn), std::sin(options.turn), turns}));
                std::swap(direction, nextDirection); std::swap(density, nextDensity);
            }
        }
        // What the construction is for: neighbouring directions well under a right angle apart, the
        // winding number rising along the direction, and no pocket.
        const double agreement = backend.least(free, on(Agreement{neighbour.data(), {direction[0].data(), direction[1].data(), direction[2].data()}}));
        outcome.maxAngle = std::acos(std::fmin(1., std::fmax(-1., agreement))) * 180 / 3.14159265358979323846;
        outcome.minAlong = options.spacing * backend.least(free, on(Along{neighbour.data(), x.data(),
            {direction[0].data(), direction[1].data(), direction[2].data()}, cell}));
        const double pockets = backend.sum(free, on(Pocket{in.lattice, dense.data(), state->map.data(), x.data()}));
        outcome.solveSeconds = since(solving);
        if (pockets > 0 || &in == &inputs.back()) backend.download(x, values);
        if (pockets > 0) {
            std::string message = "the winding field has " + std::to_string(int64_t(pockets)) +
                " pockets (nodes above or below all 26 neighbours) on the " + std::to_string(cell) + "-voxel level; neighbouring directions up to " +
                std::to_string(outcome.maxAngle) + " degrees apart, lowest rise along the direction " + std::to_string(outcome.minAlong) +
                " windings per spacing; pockets at (x y z value):";
            const Pocket pocket{in.lattice, in.dense.data(), in.map.data(), values.data()};
            for (int64_t n = 0, listed = 0; n < nodes && listed < 10; ++n) {
                if (!(pocket(n) > 0)) continue;
                const int64_t at = in.dense[size_t(n)];
                const int64_t ijk[3] = {at % in.lattice.shape[0], at / in.lattice.shape[0] % in.lattice.shape[1],
                                        at / (in.lattice.shape[0] * in.lattice.shape[1])};
                message += " (" + std::to_string(in.lattice.origin[0] + cell * double(ijk[0])) + " " + std::to_string(in.lattice.origin[1] + cell * double(ijk[1])) +
                           " " + std::to_string(in.lattice.origin[2] + cell * double(ijk[2])) + " " + std::to_string(values[size_t(n)]) + ")";
                ++listed;
            }
            throw std::runtime_error(message);
        }
        outcomes.push_back(outcome);
        previous = std::move(state);
    }
    return values;
}

}
