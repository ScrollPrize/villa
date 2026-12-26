#pragma once
// The solve of the winding field levels (geometry/WindingField.hpp), written
// once for the CPU threads and for CUDA: every step is a small function object
// applied to all nodes or rows of a level, and `solveLevels` runs them through
// a backend that owns the arrays (host vectors or device buffers). On CUDA the
// arrays stay on the device from the coarsest level to the finest; only the
// final values come back.
//
// A level's arrays hold the nodes that have a field alone, in the order the host gives them; a node's
// neighbours are found through `Places`. A level solves only the nodes within a
// few cells of the target winding as the next coarser level places it; the
// others stay fixed at the coarser level's values, and are what a solved node
// at the edge of the solved part sees as its neighbours.
#include "vc_object_store/ParallelFor.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <functional>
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

// A level's nodes: node (i,j,k) at origin + cell * (i,j,k), or with graded layers along Z at the height `heights[k]`.
struct Lattice {
    double origin[3]; double cell; int64_t shape[3];
    const double* heights = nullptr;
    double flat = 1;  // with graded layers: the least step along Z over `cell`
    VC_WINDING_FIELD_FN double height(int64_t k) const { return heights ? heights[k] : origin[2] + cell * double(k); }
    // The layer of height z and the fraction above it, as one number; below 0 or at least shape[2] - 1 outside the layers.
    VC_WINDING_FIELD_FN double layer(double z) const {
        if (!heights) return (z - origin[2]) / cell;
        if (!(z >= heights[0])) return -1.;
        int64_t low = 0, high = shape[2] - 1;
        if (!(z < heights[high])) return double(high);
        while (high - low > 1) { const int64_t mid = (low + high) / 2; if (z < heights[mid]) high = mid; else low = mid; }
        return double(low) + (z - heights[low]) / (heights[high] - heights[low]);
    }
};
// Where a level's nodes are. Its arrays have one entry per node and one more, `none`, which stands for every place
// without a node. `spot` is a node's place in the box, k << 42 | j << 21 | i. The box is cut into blocks of 8 nodes
// a side: `block` has the number of each block with a node (else -1), `slot` the node at each of the 512 places of
// such a block (else `none`).
constexpr int spotBits = 21, blockNodes = 512;
// A place of a box as (k * shape[1] + j) * shape[0] + i: boxes may have more places than nodes can be counted.
using Place = int64_t;
struct Places {
    int64_t shape[3], blocks[3];
    const uint64_t* spot; const Index* block; const Index* slot; Index none;
    VC_WINDING_FIELD_FN Index find(int64_t i, int64_t j, int64_t k) const {
        if (i < 0 || j < 0 || k < 0 || i >= shape[0] || j >= shape[1] || k >= shape[2]) return none;
        const Index b = block[((k >> 3) * blocks[1] + (j >> 3)) * blocks[0] + (i >> 3)];
        return b < 0 ? none : slot[int64_t(b) * blockNodes + ((k & 7) << 6 | (j & 7) << 3 | (i & 7))];
    }
    VC_WINDING_FIELD_FN void where(int64_t n, int64_t ijk[3]) const {
        const uint64_t at = spot[n], mask = (uint64_t(1) << spotBits) - 1;
        ijk[0] = int64_t(at & mask); ijk[1] = int64_t(at >> spotBits & mask); ijk[2] = int64_t(at >> 2 * spotBits);
    }
};
// The field of `values` (per node) on the lattice and its gradient at p (level-0 voxels) by trilinear interpolation;
// false outside the lattice or where p's cell has a corner without a node.
VC_WINDING_FIELD_FN bool sampleField(const Lattice& lattice, const Places& places, const double* values, const double* p, double& value, double* gradient)
{
    int64_t base[3];
    double f[3];
    for (int a = 0; a < 3; ++a) {
        const double g = a == 2 ? lattice.layer(p[a]) : (p[a] - lattice.origin[a]) / lattice.cell, i = floor(g);
        if (!(i >= 0) || !(i < double(lattice.shape[a] - 1))) return false;
        f[a] = g - i; base[a] = int64_t(i);
    }
    value = 0; gradient[0] = gradient[1] = gradient[2] = 0;
    for (int c = 0; c < 8; ++c) {
        const Index n = places.find(base[0] + (c & 1), base[1] + ((c >> 1) & 1), base[2] + ((c >> 2) & 1));
        if (n == places.none) return false;
        double u[3], du[3];
        for (int a = 0; a < 3; ++a) { const bool high = (c >> a) & 1; u[a] = high ? f[a] : 1 - f[a]; du[a] = high ? 1. : -1.; }
        value += u[0]*u[1]*u[2] * values[n];
        gradient[0] += du[0]*u[1]*u[2] * values[n] / lattice.cell;
        gradient[1] += u[0]*du[1]*u[2] * values[n] / lattice.cell;
        gradient[2] += u[0]*u[1]*du[2] * values[n] / lattice.cell;
    }
    // Per height, not per layer.
    if (lattice.heights) {
        gradient[2] *= lattice.cell / (lattice.heights[base[2] + 1] - lattice.heights[base[2]]);
    }
    return true;
}
// A solved field by its nodes: the values per node, with 0 for `none` after them, and where the nodes are.
struct FieldNodes {
    Lattice lattice; int64_t blocks[3];
    const std::vector<double>* values; const std::vector<Index>* block; const std::vector<Index>* slot;
    Index none;  // the number in `slot` of a place without a node (WindingField::none)
    Places places() const {
        return {{lattice.shape[0], lattice.shape[1], lattice.shape[2]}, {blocks[0], blocks[1], blocks[2]}, nullptr, block->data(), slot->data(), none};
    }
};
// Those of a WindingField (geometry/WindingField.hpp).
template<class Field> FieldNodes fieldNodes(const Field& field)
{
    FieldNodes out{};
    for (int a = 0; a < 3; ++a) { out.lattice.origin[a] = field.origin[size_t(a)]; out.lattice.shape[a] = field.shape[size_t(a)]; out.blocks[a] = field.blocks[size_t(a)]; }
    out.lattice.cell = field.cell; out.lattice.heights = field.heights.empty() ? nullptr : field.heights.data();
    out.values = &field.values; out.block = &field.block; out.slot = &field.slot;
    out.none = Index(field.none >= 0 ? field.none : int64_t(field.values.size()) - 1);
    return out;
}
// The neighbours of a node: `beside` has the 18 that are one node from it along one axis or two. First the 6 along
// one, side 2a before it along axis a, side 2a + 1 after it; then for the axes X-Y, X-Z, Y-Z four each: before or
// after along the first (+1), before or after along the second (+2). Any other node is looked up by its place.
constexpr int64_t nearby = 18;
VC_WINDING_FIELD_FN int besideEdge(int pair, bool afterFirst, bool afterSecond) { return sides + 4 * pair + (afterFirst ? 1 : 0) + (afterSecond ? 2 : 0); }
// The side across the node from a side of `beside`.
VC_WINDING_FIELD_FN int acrossSide(int side) { return side < sides ? side ^ 1 : sides + 4 * ((side - sides) / 4) + 3 - (side - sides) % 4; }
struct Net {
    Places places; const Index* beside;  // beside: null on the host, where every node is looked up
    VC_WINDING_FIELD_FN bool has(Index n) const { return n != places.none; }
    // -1 where there is no node.
    VC_WINDING_FIELD_FN Index at(int64_t n, int side) const { const Index m = beside[nearby * n + side]; return m == places.none ? -1 : m; }
    // The node (i, j, k) nodes from n, `none` where there is none (and from `none`).
    VC_WINDING_FIELD_FN Index to(int64_t n, int64_t i, int64_t j, int64_t k) const {
        const int far = (i != 0) + (j != 0) + (k != 0);
        if (!far) return Index(n);
        if (beside && far < 3 && i >= -1 && i <= 1 && j >= -1 && j <= 1 && k >= -1 && k <= 1) {
            if (far == 1) return beside[nearby * n + 2 * (i ? 0 : j ? 1 : 2) + (i + j + k > 0)];
            const int pair = !k ? 0 : !j ? 1 : 2;
            return beside[nearby * n + besideEdge(pair, (pair == 2 ? j : i) > 0, (pair == 0 ? j : k) > 0)];
        }
        if (n == places.none) return places.none;
        int64_t ijk[3];
        places.where(n, ijk);
        return places.find(ijk[0] + i, ijk[1] + j, ijk[2] + k);
    }
    VC_WINDING_FIELD_FN Index along(int64_t n, int axis, int64_t by) const { return to(n, axis == 0 ? by : 0, axis == 1 ? by : 0, axis == 2 ? by : 0); }
    VC_WINDING_FIELD_FN Index along(int64_t n, int a, int64_t byA, int b, int64_t byB) const {
        int64_t o[3] = {0, 0, 0};
        o[a] += byA; o[b] += byB;
        return to(n, o[0], o[1], o[2]);
    }
    VC_WINDING_FIELD_FN int64_t layer(int64_t n) const { int64_t ijk[3]; places.where(n, ijk); return ijk[2]; }
};
// The 18 neighbours of every node, and of `none`.
struct Beside {
    Places places; Index* beside;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        const Net by{places, nullptr};
        Index* out = beside + nearby * n;
        for (int side = 0; side < sides; ++side) out[side] = by.along(n, side / 2, side & 1 ? 1 : -1);
        const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
        for (int pair = 0; pair < 3; ++pair) for (int corner = 0; corner < 4; ++corner)
            out[besideEdge(pair, corner & 1, corner & 2)] = by.along(n, pairs[pair][0], corner & 1 ? 1 : -1, pairs[pair][1], corner & 2 ? 1 : -1);
    }
};

// Nodes at places of a box, on the host: which places, and for a place its node (Places).
struct PlacedNodes {
    int64_t nodes = 0, shape[3] = {0, 0, 0}, blocks[3] = {0, 0, 0};
    std::vector<uint64_t> spot;                // nodes + 1: Places::spot
    std::vector<Index> block, slot;            // Places::block, Places::slot
    Places places() const { return {{shape[0], shape[1], shape[2]}, {blocks[0], blocks[1], blocks[2]}, spot.data(), block.data(), slot.data(), Index(nodes)}; }
    // The node at the place `dense` = (k * shape[1] + j) * shape[0] + i of the box, `nodes` where there is none.
    Index at(int64_t dense) const { return places().find(dense % shape[0], dense / shape[0] % shape[1], dense / (shape[0] * shape[1])); }
    // A node's place of the box as that number.
    int64_t dense(int64_t n) const { int64_t ijk[3]; places().where(n, ijk); return (ijk[2] * shape[1] + ijk[1]) * shape[0] + ijk[0]; }
    // Sets the nodes: those at the places `dense` of the box of `shape` places, in that order.
    void place(const int64_t* box, const std::vector<Place>& dense, size_t workers = 1) {
        if (dense.size() >= size_t(std::numeric_limits<Index>::max())) throw std::invalid_argument("the winding field has too many nodes");
        nodes = int64_t(dense.size());
        for (int a = 0; a < 3; ++a) {
            shape[a] = box[a];
            if (shape[a] >= int64_t(1) << spotBits) throw std::invalid_argument("the winding field box has too many nodes along an axis");
            blocks[a] = (shape[a] + 7) / 8;
        }
        spot.assign(dense.size() + 1, 0);
        block.assign(size_t(blocks[0] * blocks[1] * blocks[2]), -1);
        // Every node's spot and block (in parallel), the blocks numbered as they first come, then the nodes' slots.
        std::vector<int64_t> of(dense.size());
        const size_t grain = size_t(1) << 16, parts = (dense.size() + grain - 1) / grain;
        objects::parallelFor(parts, workers, [&](size_t part) {
            for (size_t n = part * grain; n < std::min(dense.size(), (part + 1) * grain); ++n) {
                const int64_t i = dense[n] % shape[0], j = dense[n] / shape[0] % shape[1], k = dense[n] / (shape[0] * shape[1]);
                spot[n] = uint64_t(k) << 2 * spotBits | uint64_t(j) << spotBits | uint64_t(i);
                of[n] = ((k >> 3) * blocks[1] + (j >> 3)) * blocks[0] + (i >> 3);
            }
        });
        Index count = 0;
        for (size_t n = 0; n < dense.size(); ++n) if (Index& numbered = block[size_t(of[n])]; numbered < 0) numbered = count++;
        slot.assign(size_t(count) * blockNodes, Index(nodes));
        const uint64_t mask = (uint64_t(1) << spotBits) - 1;
        objects::parallelFor(parts, workers, [&](size_t part) {
            for (size_t n = part * grain; n < std::min(dense.size(), (part + 1) * grain); ++n) {
                const uint64_t at = spot[n], i = at & mask, j = at >> spotBits & mask, k = at >> 2 * spotBits;
                slot[size_t(block[size_t(of[n])]) * blockNodes + size_t((k & 7) << 6 | (j & 7) << 3 | (i & 7))] = Index(n);
            }
        });
    }
};
// One level as the host states it.
struct LevelInput : PlacedNodes {
    Lattice lattice{};                         // its shape: the box of the nodes
    std::array<double,3> direction{};          // toward rising values: what the level without a coarser one starts along
    std::vector<double> start;                 // nodes: what that level starts as instead, when not empty
    std::vector<uint8_t> solve;                // nodes: the ones the level solves, when not empty; else those of Focus
    std::vector<double> own;                   // nodes, with joint levels: 1 for a node with a value of its own, 0 for one that has the coarser level's
    // Least-squares rows, each on the 8 corners of a cell: the row's value is pulled into [low, high].
    // The rows of one cell act together, as one matrix on its corners.
    std::vector<Index> rowCell;                // rows: the row's cell in the lists below
    std::vector<double> rowCoefficient;        // rows x corners
    std::vector<double> rowWeight, rowLow, rowHigh;
    std::vector<Index> cellNode;               // cells with rows x corners
    std::vector<double> heights;               // with graded layers: the height of every layer, which `lattice.heights` points at
    std::vector<Index> cellStart, cellRow;     // per cell, its rows: cellRow[cellStart[c] .. cellStart[c+1])
    std::vector<Index> cellSplit;              // per cell: from here in cellRow its rows have a range, before it one wanted value
    // The cells transposed: per node that is a corner of such a cell, the slots (cell * corners + corner).
    std::vector<Index> touchedNode, touchedStart, entrySlot;
};

struct SolveOptions {
    double spacing = 0;
    double bend = 0;        // weight of the curvature of the winding number
    double stiff[3] = {1, 1, 1};  // per axis: the factor on the curvature terms with a derivative along it
    double change = 0;            // weight of the change of the curvature
    double pocketReach = 1e300;   // windings from the level set 0 within which a pocket is an error
    double twist = 0;             // weight of the double bending of the sheets
    double twistFree = 0;         // > 0: the double bending, of sheets `spacing` apart, past which its cost stops growing
    double twistLesser = 0;       // > 0: the lesser bending alone is charged, see twistAt; the bending (per `spacing`) under which it fades
    double straight = 0;          // the factor on the squared second derivative along each node's own direction of the X-Y plane
    double span = 0;              // voxels to either side that derivative is taken over; a level with larger cells has no such term
    double smooth = 0;            // voxels over which the directions are held alike
    double least = 0;   // the least rise along a node's guide, windings per voxel
    bool moving = false;  // the guides are chosen anew from the field before every Newton step
    bool joint = false;   // the levels are one system: see Joined
    int rising = -1;    // >= 0: every node's guide is this axis
    double focus = 0;   // cells around the target winding that a level solves; 0 all nodes
    double start = 1, floor = 0;  // the barrier weight a level starts and ends at, over the full one
    double reach = 0;   // the barrier acts within this many margins of a limit
    double settle = 1e-6;  // a level is solved when a step can lower the energy by this much of what the first could
    int iterations = 0, rounds = 0;
    double tolerance = 0;
    std::function<void(const std::string&)> progress;  // told where the solve is: every Newton step, and every 10 seconds within one
    bool coarse = true;  // the conjugate gradients are corrected on the coarser levels
};

struct LevelOutcome {
    int64_t solved = 0;
    int rounds = 0, iterations = 0;
    double residual = 0;
    int64_t heldBounds = 0;
    int64_t narrow = 0;       // nodes whose start rises less than twice the least along its guide: their least is half that rise
    int64_t tight = 0;        // nodes that end within their least of the limit (rise below twice the least)
    double minRise = 0;       // the lowest rise along a guide, windings per voxel
    double barrier = 0;       // the barrier weight of the last round
    bool converged = false;   // the last step lowered rows, curvature and barrier by less than a millionth of the first
    double left = 0;          // what the last step could still lower, over what the first could
    double startSeconds = 0;  // arrays to the backend, the start from the coarser level, the choice of the solved nodes
    double solveSeconds = 0;  // the rounds and the checks
};

template<class T> struct Zero {
    T* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { out[n] = T(0); }
};
struct Fill {
    double* out; double value;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { out[n] = value; }
};
struct Copy {
    const double* in; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { out[n] = in[n]; }
};
// out[at] = in
template<class T> struct Scatter {
    const int64_t* at; const T* in; T* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { out[at[n]] = in[n]; }
};
// out = a + scale * b
struct Combine {
    const double* a; double scale; const double* b; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { out[n] = a[n] + scale * b[n]; }
};
// With joint levels (Joined), own = 1 for a node with a value of its own and 0 for one of the rim:
// a node with its own value takes `in`; a rim node has `in` added.
struct Owned {
    const double* own; const double* in; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { if (own[n] != 0) out[n] = in[n]; }
};
struct Rimmed {
    const double* own; const double* in; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { if (own[n] == 0) out[n] += in[n]; }
};
struct Multiply {
    const double* a; const double* b; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { out[n] = a[n] * b[n]; }
};
struct Value {
    const double* a;
    VC_WINDING_FIELD_FN double operator()(int64_t n) const { return a[n]; }
};
// out = scale * a * b
struct Scaled {
    const double* a; const double* b; double scale; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { out[n] = scale * a[n] * b[n]; }
};
struct ScaledSquare {
    const double* a; const double* b;
    VC_WINDING_FIELD_FN double operator()(int64_t n) const { return a[n] * b[n] * a[n] * b[n]; }
};
// One Chebyshev sweep: dir = keep * dir + gain * (rhs - applied) / diagonal, sol += dir. Without
// `applied` sol starts at zero.
struct Chebyshev {
    const double* rhs; const double* applied; const double* inverse; double keep, gain; double* dir; double* sol;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        const double d = (keep != 0 ? keep * dir[n] : 0.) + gain * inverse[n] * (rhs[n] - (applied ? applied[n] : 0.));
        dir[n] = d;
        sol[n] = applied ? sol[n] + d : d;
    }
};
// a[list[at]] = value
struct SetAt {
    const Index* list; int64_t at; double value; double* a;
    VC_WINDING_FIELD_FN void operator()(int64_t) const { a[list[at]] = value; }
};
// out[i] = a[list[i]]
struct Gather {
    const Index* list; const double* a; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t i) const { out[i] = a[list[i]]; }
};
// sol at the listed nodes = a dense matrix times rhs at them.
struct DenseSolve {
    const double* inverse; const Index* list; int64_t count; const double* rhs; double* sol;
    VC_WINDING_FIELD_FN void operator()(int64_t i) const {
        double total = 0;
        for (int64_t j = 0; j < count; ++j) total += inverse[i*count + j] * rhs[list[j]];
        sol[list[i]] = total;
    }
};
// Values in [-1, 1) that differ from node to node: of a node's place, so that they do not depend on the nodes' order.
struct Noise {
    Places places; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        int64_t ijk[3];
        places.where(n, ijk);
        uint64_t h = uint64_t((ijk[2] * places.shape[1] + ijk[1]) * places.shape[0] + ijk[0]) * 0x9E3779B97F4A7C15ull; h ^= h >> 29; h *= 0xBF58476D1CE4E5B9ull; h ^= h >> 32;
        out[n] = double(h >> 11) / 4503599627370496. - 1.;
    }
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

// The gradient at a node from its neighbours along each axis.
VC_WINDING_FIELD_FN void nodeGradient(const double* x, Net near, int64_t n, double cell, double g[3])
{
    for (int a = 0; a < 3; ++a) {
        const Index below = near.at(n, 2*a), above = near.at(n, 2*a + 1);
        double difference = 0;
        if (below >= 0) difference += x[n] - x[below];
        if (above >= 0) difference += x[above] - x[n];
        g[a] = below >= 0 || above >= 0 ? difference / (cell * double((below >= 0) + (above >= 0))) : 0.;
    }
}

// Marks the nodes a level solves: those within `reach` voxels of the target winding (value 0), by
// the winding number and the gradient they start with. Returns 1 for a marked node.
// With graded layers also by the layers between the node and the target along Z: the gradient at a node says
// nothing of the spacing of the layers nearer the centre.
// The solved nodes as the host gives them.
struct Owns {
    const double* own; Index* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { out[n] = own[n] != 0; }
};
struct CopyIndex {
    const Index* in; Index* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { out[n] = in[n]; }
};
struct Given {
    const uint8_t* given; Index* solved;
    VC_WINDING_FIELD_FN double operator()(int64_t n) const { solved[n] = given[n]; return double(solved[n]); }
};
struct Focus {
    const double* x; Net near; Lattice lattice; double least, reach; Index* solved;
    VC_WINDING_FIELD_FN double operator()(int64_t n) const {
        const double cell = lattice.cell;
        double g[3];
        nodeGradient(x, near, n, cell, g);
        bool in = !(reach > 0) || fabs(x[n]) <= reach * fmax(least, sqrt(g[0]*g[0] + g[1]*g[1] + g[2]*g[2]));
        if (in && reach > 0 && lattice.heights && g[2] > 0) {
            const int64_t k = near.layer(n);
            // The height the target has over the node, by the rise per height here.
            const double perHeight = g[2] * 2 * cell / (lattice.height(k + 1) - lattice.height(k - 1));
            in = fabs(lattice.layer(lattice.height(k) - x[n] / perHeight) - double(k)) * cell <= reach;
        }
        solved[n] = in;
        return double(solved[n]);
    }
};

// The curvature energy of the winding number: the squared second differences along the axes
// plus twice the squared mixed ones, each weighted by the factors of its two axes. A second
// difference exists where its three nodes do, a mixed one where the four nodes of its face do.
// With graded layers along Z, `layer` holds 5 numbers per layer k for curvature per height: the share of its
// thickness in a cell (for the differences within the layer), the three factors of its second difference along Z
// on the layers k - 1, k, k + 1, and the factor of the mixed differences on the faces between layers k and k + 1.
// Evenly spaced layers have 1, (1, -2, 1), 1 and no table.
// `straight` holds a direction (x, y) of the X-Y plane per node, zero where the node has none: the node adds
// `along` squared times the square of the field's second derivative along it, taken over `reach` nodes to either
// side (x^2 Dxx + 2 x y Dxy + y^2 Dyy).
struct Bending { double weight; double axis[3]; const double* layer = nullptr;
                 const float* straight = nullptr; int64_t reach = 1; double along = 0;
                 // The change of the curvature: see changeApply.
                 double change = 0; const uint8_t* has = nullptr; const double* wide = nullptr; const float* wide32 = nullptr;
                 const double* curve = nullptr; const float* curve32 = nullptr; const double* diagonal = nullptr;
                 const double* lap = nullptr; const float* lap32 = nullptr;
                 // The double bending: see twistApply.
                 const float* twist = nullptr; double twisted = 0; const double* sums = nullptr; const float* sums32 = nullptr; };
VC_WINDING_FIELD_FN const double* changeField(const Bending& bend, double) { return bend.wide; }
VC_WINDING_FIELD_FN const float* changeField(const Bending& bend, float) { return bend.wide32; }
VC_WINDING_FIELD_FN const double* curveField(const Bending& bend, double) { return bend.curve; }
VC_WINDING_FIELD_FN const float* curveField(const Bending& bend, float) { return bend.curve32; }
VC_WINDING_FIELD_FN const double* lapField(const Bending& bend, double) { return bend.lap; }
VC_WINDING_FIELD_FN const float* lapField(const Bending& bend, float) { return bend.lap32; }
VC_WINDING_FIELD_FN const double* twistField(const Bending& bend, double) { return bend.sums; }
VC_WINDING_FIELD_FN const float* twistField(const Bending& bend, float) { return bend.sums32; }
constexpr int layerNumbers = 5;
VC_WINDING_FIELD_FN Index hop(const Net& near, Index n, int side) { return n < 0 ? -1 : near.at(n, side); }
// Row n of the curvature operator applied to x.
template<class T> VC_WINDING_FIELD_FN T bendApply(const T* x, Net near, int64_t n, const Bending& bend)
{
    const double* own = bend.layer ? bend.layer + layerNumbers * near.layer(n) : nullptr;
    const T within = own ? T(own[0]) : T(1);
    T total = 0;
    for (int a = 0; a < 3; ++a) {
        const Index below = near.at(n, 2*a), above = near.at(n, 2*a + 1);
        const Index further = hop(near, below, 2*a), beyond = hop(near, above, 2*a + 1);
        if (a == 2 && own) {
            // The second differences of the layers below, here and above, each with its own factors.
            const double* under = own - layerNumbers; const double* over = own + layerNumbers;
            T sum = 0;
            if (further >= 0) sum += T(under[3]) * (T(under[1]) * x[further] + T(under[2]) * x[below] + T(under[3]) * x[n]);
            if (below >= 0 && above >= 0) sum += T(own[2]) * (T(own[1]) * x[below] + T(own[2]) * x[n] + T(own[3]) * x[above]);
            if (beyond >= 0) sum += T(over[1]) * (T(over[1]) * x[n] + T(over[2]) * x[above] + T(over[3]) * x[beyond]);
            total += T(bend.axis[a] * bend.axis[a]) * sum;
            continue;
        }
        const T here = below >= 0 && above >= 0 ? x[below] - 2*x[n] + x[above] : T(0);
        const T before = further >= 0 ? x[further] - 2*x[below] + x[n] : T(0);
        const T after = beyond >= 0 ? x[n] - 2*x[above] + x[beyond] : T(0);
        total += T(bend.axis[a] * bend.axis[a]) * within * (before - 2*here + after);
    }
    for (int a = 0; a < 3; ++a) for (int b = a + 1; b < 3; ++b)
        // The four faces around n in the plane of the two axes.
        for (int corner = 0; corner < 4; ++corner) {
            const int sideA = 2*a + (corner & 1 ? 0 : 1), sideB = 2*b + (corner & 2 ? 0 : 1);
            const Index alongA = near.at(n, sideA), alongB = near.at(n, sideB), across = hop(near, alongA, sideB);
            if (alongA < 0 || alongB < 0 || across < 0) continue;
            const T factor = !own ? T(1) : b < 2 ? within : T(corner & 2 ? own[4 - layerNumbers] : own[4]);
            total += T(2 * bend.axis[a] * bend.axis[b]) * factor * (x[n] - x[alongA] - x[alongB] + x[across]);
        }
    return T(bend.weight) * total;
}
// What is known of a node, so that the work on it can be skipped or taken straight:
constexpr uint8_t whole = 1;   // every node of its curvature stencil has a field
constexpr uint8_t walled = 2;  // a limit of the barrier acts on it
constexpr uint8_t rowed = 4;   // it is a corner of a cell with rows
constexpr uint8_t deep = 8;    // it and its 6 neighbours are `whole`
// The same row at a `whole` node: all 25 nodes of the stencil, each a neighbour or the neighbour of one.
template<class T> VC_WINDING_FIELD_FN T bendWhole(const T* x, const Net& near, int64_t n, const Bending& bend)
{
    if (bend.layer) return bendApply(x, near, n, bend);
    const T here = x[n];
    const Index* beside = near.beside + nearby * n;
    const auto second = [&](int side) { return x[near.beside[nearby * beside[side] + side]]; };
    T total = 0;
    for (int a = 0; a < 3; ++a)
        total += T(bend.axis[a] * bend.axis[a]) * (second(2*a) - 4*x[beside[2*a]] + 6*here - 4*x[beside[2*a + 1]] + second(2*a + 1));
    for (int a = 0, pair = 0; a < 3; ++a) for (int b = a + 1; b < 3; ++b, ++pair) {
        const Index* edge = beside + besideEdge(pair, false, false);
        total += T(2 * bend.axis[a] * bend.axis[b]) * (4*here - 2*(x[beside[2*a]] + x[beside[2*a + 1]] + x[beside[2*b]] + x[beside[2*b + 1]]) +
                                                       x[edge[0]] + x[edge[2]] + x[edge[1]] + x[edge[3]]);
    }
    return T(bend.weight) * total;
}
// The factor on node n in the directed second derivative of the node (i, j) reaches away from it in the plane,
// whose direction is `of`.
VC_WINDING_FIELD_FN float straightFactor(const float* of, int i, int j)
{
    return !i && !j ? -2 * (of[0] * of[0] + of[1] * of[1]) : !j ? of[0] * of[0] : !i ? of[1] * of[1] : .5f * of[0] * of[1] * float(i * j);
}
// Row n of the directed second derivatives' operator applied to x.
template<class T> VC_WINDING_FIELD_FN T straightApply(const T* x, const Net& near, int64_t n, const Bending& bend)
{
    const int64_t q = bend.reach;
    T total = 0;
    for (int j = -1; j <= 1; ++j) for (int i = -1; i <= 1; ++i) {
        const Index m = near.to(n, i * q, j * q, 0);
        const float* of = bend.straight + 2 * m;
        if (of[0] == 0 && of[1] == 0) continue;
        const auto at = [&](int di, int dj) { return x[near.to(m, di * q, dj * q, 0)]; };
        const T along = T(of[0] * of[0]) * (at(-1, 0) - 2*x[m] + at(1, 0)) + T(of[1] * of[1]) * (at(0, -1) - 2*x[m] + at(0, 1)) +
                        T(.5f * of[0] * of[1]) * (at(1, 1) - at(1, -1) - at(-1, 1) + at(-1, -1));
        total += T(straightFactor(of, i, j)) * along;
    }
    return T(bend.weight * bend.along * bend.along) * total;
}
VC_WINDING_FIELD_FN double straightDiagonal(const Net& near, int64_t n, const Bending& bend)
{
    double total = 0;
    for (int j = -1; j <= 1; ++j) for (int i = -1; i <= 1; ++i) {
        const double factor = straightFactor(bend.straight + 2 * near.to(n, i * bend.reach, j * bend.reach, 0), i, j);
        total += factor * factor;
    }
    return bend.weight * bend.along * bend.along * total;
}
// The energy of the change of the curvature: the six kinds of difference of the curvature energy (the second
// differences along X, Y, Z at a node; the mixed ones on the faces XY, XZ, YZ, each stored at the face's lowest
// node), each with the factor it has there, and of each kind the squared differences between neighbours along the
// three axes. A difference exists where its nodes do (bit `kind` of `has`), a difference of two where both do.
constexpr int64_t kinds = 6;
VC_WINDING_FIELD_FN int kindAxis(int kind, int second) { return kind < 3 ? kind : second ? (kind == 3 ? 1 : 2) : (kind == 5 ? 1 : 0); }
// The factor of the node in the difference of `kind` stored (o[0], o[1], o[2]) nodes from it.
VC_WINDING_FIELD_FN int kindFactor(int kind, const int o[3])
{
    const int a = kindAxis(kind, 0), b = kindAxis(kind, 1);
    for (int c = 0; c < 3; ++c) if (c != a && c != b && o[c]) return 0;
    if (kind < 3) return o[a] == 0 ? -2 : o[a] == 1 || o[a] == -1 ? 1 : 0;
    if (o[a] > 0 || o[a] < -1 || o[b] > 0 || o[b] < -1) return 0;
    return o[a] == o[b] ? 1 : -1;
}
VC_WINDING_FIELD_FN double kindWeight(int kind, const Bending& bend)
{
    return kind < 3 ? bend.axis[kind] * bend.axis[kind] : 2 * bend.axis[kindAxis(kind, 0)] * bend.axis[kindAxis(kind, 1)];
}
// Which of the differences exist at a node.
struct ChangeHas {
    Net near; uint8_t* has;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        uint8_t bits = 0;
        for (int kind = 0; kind < kinds; ++kind) {
            const int a = kindAxis(kind, 0), b = kindAxis(kind, 1);
            if (kind < 3 ? near.has(near.along(n, a, -1)) && near.has(near.along(n, a, 1))
                         : near.has(near.along(n, a, 1)) && near.has(near.along(n, b, 1)) && near.has(near.along(n, a, 1, b, 1))) bits |= uint8_t(1 << kind);
        }
        has[n] = bits;
    }
};
struct ClearBytes {
    uint8_t* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { out[n] = 0; }
};
// The differences of x at a node.
template<class T> struct Change {
    Net near; const uint8_t* has; const T* x; T* wide;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        for (int kind = 0; kind < kinds; ++kind) {
            const int a = kindAxis(kind, 0), b = kindAxis(kind, 1);
            wide[kinds * n + kind] = !(has[n] >> kind & 1) ? T(0) : kind < 3 ? x[near.along(n, a, -1)] - 2*x[n] + x[near.along(n, a, 1)]
                                                                           : x[n] - x[near.along(n, a, 1)] - x[near.along(n, b, 1)] + x[near.along(n, a, 1, b, 1)];
        }
    }
};
// Row n of that energy's operator: on the differences `wide` of x when there are, else its diagonal entry.
template<class T> VC_WINDING_FIELD_FN T changeApply(const T* wide, const Net& near, int64_t n, const Bending& bend)
{
    T total = 0;
    for (int kind = 0; kind < kinds; ++kind) {
        const int a = kindAxis(kind, 0), b = kindAxis(kind, 1);
        T sum = 0;
        // The differences the node is in.
        for (int j = -1; j <= (kind < 3 ? 0 : 0); ++j) for (int i = -1; i <= (kind < 3 ? 1 : 0); ++i) {
            if (kind < 3 && j) continue;
            int o[3] = {0, 0, 0};
            o[a] += i; if (kind >= 3) o[b] += j;
            const Index at = near.to(n, o[0], o[1], o[2]);
            if (!(bend.has[at] >> kind & 1)) continue;
            const T here = wide ? wide[kinds * at + kind] : T(kindFactor(kind, o));
            T lap = 0;
            for (int side = 0; side < sides; ++side) {
                const Index next = near.along(at, side / 2, side & 1 ? 1 : -1);
                if (!(bend.has[next] >> kind & 1)) continue;
                int p[3] = {o[0], o[1], o[2]};
                p[side / 2] += side & 1 ? 1 : -1;
                lap += here - (wide ? wide[kinds * next + kind] : T(kindFactor(kind, p)));
            }
            sum += T(kindFactor(kind, o)) * lap;
        }
        total += T(kindWeight(kind, bend)) * sum;
    }
    return T(bend.change) * total;
}
// Per difference of x at a node, the sum of what it is more than the same difference at each of the 6 neighbours
// that have it.
template<class T> struct ChangeLap {
    Net near; const uint8_t* has; const T* wide; T* lap;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        const Index* beside = near.beside + nearby * n;
        for (int kind = 0; kind < kinds; ++kind) {
            T sum = 0;
            if (has[n] >> kind & 1) {
                const T here = wide[kinds * n + kind];
                for (int side = 0; side < sides; ++side) if (has[beside[side]] >> kind & 1) sum += here - wide[kinds * beside[side] + kind];
            }
            lap[kinds * n + kind] = sum;
        }
    }
};
// Row n of the energy's operator, on the sums of ChangeLap: changeApply with the differences of x.
template<class T> VC_WINDING_FIELD_FN T changeRow(const T* lap, const Net& near, int64_t n, const Bending& bend)
{
    T total = 0;
    for (int kind = 0; kind < kinds; ++kind) {
        const int a = kindAxis(kind, 0), b = kindAxis(kind, 1);
        T sum = 0;
        for (int j = kind < 3 ? 0 : -1; j <= 0; ++j) for (int i = -1; i <= (kind < 3 ? 1 : 0); ++i) {
            int o[3] = {0, 0, 0};
            o[a] += i; if (kind >= 3) o[b] += j;
            const Index at = near.to(n, o[0], o[1], o[2]);
            if (bend.has[at] >> kind & 1) sum += T(kindFactor(kind, o)) * lap[kinds * at + kind];
        }
        total += T(kindWeight(kind, bend)) * sum;
    }
    return T(bend.change) * total;
}
// Row n of the curvature operator at weight 1 applied to x, kept per node: with the change of the curvature every
// node's row is taken once and used by it and its neighbours.
template<class T> struct Curve {
    Net near; const uint8_t* flags; const T* x; Bending unit; T* curve;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { curve[n] = flags[n] & whole ? bendWhole(x, near, n, unit) : bendApply(x, near, n, unit); }
};
struct Deep {
    Net near; uint8_t* flags;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        bool all = flags[n] & whole;
        for (int side = 0; side < sides && all; ++side) { const Index k = near.at(n, side); all = k >= 0 && (flags[k] & whole); }
        if (all) flags[n] |= deep;
    }
};
// 1 for a node within two nodes (along every axis) of a solved node that is not `deep`: there the differences of
// changeApply are needed.
struct ShallowNear {
    Net near; const Index* solved; const uint8_t* flags; Index* out;
    VC_WINDING_FIELD_FN double operator()(int64_t n) const {
        out[n] = 0;
        for (int k = -2; k <= 2; ++k) for (int j = -2; j <= 2; ++j) for (int i = -2; i <= 2; ++i) {
            const Index m = near.to(n, i, j, k);
            if (near.has(m) && solved[m] && !(flags[m] & deep)) { out[n] = 1; return 1.; }
        }
        return 0.;
    }
};
struct ChangeDiagonal {
    Net near; Bending bend; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { out[n] = changeApply<double>(nullptr, near, n, bend); }
};
// Row n of the whole curvature operator applied to x; `f` are the node's flags.
template<class T> VC_WINDING_FIELD_FN T curveApply(const T* x, const Net& near, int64_t n, const Bending& bend, uint8_t f)
{
    if (bend.has) {
        // The rows of Curve. At a `deep` node the change of the curvature is their difference to the 6 neighbours'.
        const T* row = curveField(bend, T(0));
        const T own = row[n];
        T total = T(bend.weight) * own;
        if (bend.weight > 0 && bend.straight) total += straightApply(x, near, n, bend);
        if (!(f & deep)) return total + changeRow(lapField(bend, T(0)), near, n, bend);
        T around = 0;
        for (int side = 0; side < sides; ++side) around += row[near.beside[nearby * n + side]];
        return total + T(bend.change) * (6 * own - around);
    }
    if (!(bend.weight > 0)) return T(0);
    const T plain = f & whole ? bendWhole(x, near, n, bend) : bendApply(x, near, n, bend);
    return bend.straight ? plain + straightApply(x, near, n, bend) : plain;
}
// The second derivatives of x in the X-Y plane at n over `reach` nodes to either side: xx, xy, yy. False where the
// 8 nodes it takes are not all nodes of the box.
VC_WINDING_FIELD_FN bool flexAt(const Net& near, const double* x, int64_t n, int64_t reach, double h[3])
{
    double at[3][3];
    for (int j = -1; j <= 1; ++j) for (int i = -1; i <= 1; ++i) {
        const Index m = near.to(n, i * reach, j * reach, 0);
        if (!near.has(m)) return false;
        at[j + 1][i + 1] = x[m];
    }
    h[0] = at[1][0] - 2*at[1][1] + at[1][2]; h[2] = at[0][1] - 2*at[1][1] + at[2][1];
    h[1] = .25 * (at[2][2] - at[0][2] - at[2][0] + at[0][0]);
    return true;
}
// The double bending of the sheets, which paper has none of: `twisted` times the square, per node, of the product
// of the sheet's two bendings there, times the squared slope of the field: the determinant of the field's second
// derivatives within the sheet, T11 T22 - T12^2 with T = (t1, t2)' H (t1, t2), H the field's second differences and
// t1, t2 two unit directions across its slope. (With the slope along Z that is Dxx Dyy - Dxy^2.) It is not linear
// in the field: a Newton step has it as it was plus its change, C : H of the step with
// C = T22 t1 t1' + T11 t2 t2' - T12 (t1 t2' + t2 t1') of the field as it was (Gauss-Newton, the directions kept).
// In terms of the whole field that is C : H minus the product as it was, which twistRight has on the right-hand
// side; the numbers are taken anew before every Newton step, and TwistChange gives the line search what the step
// leaves out. Per node 7 numbers: C as xx, yy, zz, xy, xz, yz, and the product; all zero where the node has no
// such term (a node beside it has no field, or the field has no slope there).
//
// With a floor (twistLesser): the square of the product over the squared size of the two bendings, T11^2 + 2 T12^2 +
// T22^2, plus the floor. Where the sheet bends one way much more than the other that is the square of the lesser
// bending, whatever the greater: a sharp straight fold costs nothing, a ridge that curves along its length or a
// dome does, and blunting the fold does not lower it. The Newton step has the divisor of the field as it was.
constexpr int twistNumbers = 7;
// The field's double bending at n and its numbers there, of x + length * step (`step` may be null). False where it has none.
VC_WINDING_FIELD_FN bool twistAt(const Net& near, const double* x, const double* step, double length, int64_t n, double of[twistNumbers], double* bent = nullptr)
{
    // The values at the node and the 18 beside it (not the 8 at the corners).
    double at[27];
    for (int k = -1; k <= 1; ++k) for (int j = -1; j <= 1; ++j) for (int i = -1; i <= 1; ++i) {
        if ((i != 0) + (j != 0) + (k != 0) == 3) continue;
        const Index m = near.to(n, i, j, k);
        if (!near.has(m)) return false;
        at[(k + 1) * 9 + (j + 1) * 3 + i + 1] = step ? x[m] + length * step[m] : x[m];
    }
    const auto value = [&](int a, int byA, int b, int byB) {
        int o[3] = {1, 1, 1};
        o[a] += byA; o[b] += byB;
        return at[o[2] * 9 + o[1] * 3 + o[0]];
    };
    double slope[3], second[3], mixed[3];  // mixed: xy, xz, yz
    for (int a = 0; a < 3; ++a) {
        slope[a] = .5 * (value(a, 1, a, 0) - value(a, -1, a, 0));
        second[a] = value(a, -1, a, 0) - 2 * at[13] + value(a, 1, a, 0);
    }
    const int pair[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (int e = 0; e < 3; ++e) {
        const int p = pair[e][0], q = pair[e][1];
        mixed[e] = .25 * (value(p, 1, q, 1) - value(p, 1, q, -1) - value(p, -1, q, 1) + value(p, -1, q, -1));
    }
    const double steep = sqrt(slope[0]*slope[0] + slope[1]*slope[1] + slope[2]*slope[2]);
    if (!(steep > 1e-12)) return false;
    const double up[3] = {slope[0] / steep, slope[1] / steep, slope[2] / steep};
    // Two unit directions across the slope: from the axis the slope is least along.
    const int least = fabs(up[0]) <= fabs(up[1]) && fabs(up[0]) <= fabs(up[2]) ? 0 : fabs(up[1]) <= fabs(up[2]) ? 1 : 2;
    double axis[3] = {0, 0, 0}; axis[least] = 1;
    double t1[3] = {up[1]*axis[2] - up[2]*axis[1], up[2]*axis[0] - up[0]*axis[2], up[0]*axis[1] - up[1]*axis[0]};
    const double size = sqrt(t1[0]*t1[0] + t1[1]*t1[1] + t1[2]*t1[2]);
    for (double& v : t1) v /= size;
    const double t2[3] = {up[1]*t1[2] - up[2]*t1[1], up[2]*t1[0] - up[0]*t1[2], up[0]*t1[1] - up[1]*t1[0]};
    const auto within = [&](const double* a, const double* b) {
        return second[0]*a[0]*b[0] + second[1]*a[1]*b[1] + second[2]*a[2]*b[2] +
               mixed[0]*(a[0]*b[1] + a[1]*b[0]) + mixed[1]*(a[0]*b[2] + a[2]*b[0]) + mixed[2]*(a[1]*b[2] + a[2]*b[1]);
    };
    const double t11 = within(t1, t1), t22 = within(t2, t2), t12 = within(t1, t2);
    for (int a = 0; a < 3; ++a) of[a] = t22*t1[a]*t1[a] + t11*t2[a]*t2[a] - 2*t12*t1[a]*t2[a];
    for (int e = 0; e < 3; ++e) {
        const int a = pair[e][0], b = pair[e][1];
        of[3 + e] = t22*t1[a]*t1[b] + t11*t2[a]*t2[b] - t12*(t1[a]*t2[b] + t1[b]*t2[a]);
    }
    of[6] = t11*t22 - t12*t12;
    if (bent) *bent = t11*t11 + 2*t12*t12 + t22*t22;
    return true;
}
// C : H of x at m, with the numbers `of` of m.
template<class T, class N> VC_WINDING_FIELD_FN T twistSum(const T* x, const Net& near, int64_t m, const N* of)
{
    const auto at = [&](int i, int j, int k) { return x[near.to(m, i, j, k)]; };
    return T(of[0]) * (at(-1, 0, 0) - 2*x[m] + at(1, 0, 0)) + T(of[1]) * (at(0, -1, 0) - 2*x[m] + at(0, 1, 0)) + T(of[2]) * (at(0, 0, -1) - 2*x[m] + at(0, 0, 1)) +
           T(.5) * T(of[3]) * (at(1, 1, 0) - at(1, -1, 0) - at(-1, 1, 0) + at(-1, -1, 0)) +
           T(.5) * T(of[4]) * (at(1, 0, 1) - at(1, 0, -1) - at(-1, 0, 1) + at(-1, 0, -1)) +
           T(.5) * T(of[5]) * (at(0, 1, 1) - at(0, 1, -1) - at(0, -1, 1) + at(0, -1, -1));
}
// The factor on node n in that sum of the node (i, j, k) away from it.
VC_WINDING_FIELD_FN float twistFactor(const float* of, int i, int j, int k)
{
    const int away = (i != 0) + (j != 0) + (k != 0);
    if (!away) return -2 * (of[0] + of[1] + of[2]);
    if (away == 1) return i ? of[0] : j ? of[1] : of[2];
    if (away == 2) return .5f * (!k ? of[3] * float(i * j) : !j ? of[4] * float(i * k) : of[5] * float(j * k));
    return 0;
}
VC_WINDING_FIELD_FN bool twistHas(const float* of) { return of[0] != 0 || of[1] != 0 || of[2] != 0 || of[3] != 0 || of[4] != 0 || of[5] != 0; }
// That sum of x at every node, kept per node (0 where the node has none): a node's row takes its own and its
// neighbours'.
template<class T> struct TwistSums {
    Net near; const float* twist; const T* x; T* sums;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        const float* of = twist + twistNumbers * n;
        sums[n] = twistHas(of) ? twistSum(x, near, n, of) : T(0);
    }
};
// Row n of the double bending's operator, on the sums of TwistSums.
template<class T> VC_WINDING_FIELD_FN T twistApply(const Net& near, int64_t n, const Bending& bend)
{
    const T* sums = twistField(bend, T(0));
    T total = 0;
    for (int k = -1; k <= 1; ++k) for (int j = -1; j <= 1; ++j) for (int i = -1; i <= 1; ++i) {
        if ((i != 0) + (j != 0) + (k != 0) == 3) continue;
        const Index m = near.to(n, i, j, k);
        total += T(twistFactor(bend.twist + twistNumbers * m, i, j, k)) * sums[m];
    }
    return T(2 * bend.twisted) * total;
}
VC_WINDING_FIELD_FN double twistRight(const Net& near, int64_t n, const Bending& bend)
{
    double total = 0;
    for (int k = -1; k <= 1; ++k) for (int j = -1; j <= 1; ++j) for (int i = -1; i <= 1; ++i) {
        const float* of = bend.twist + twistNumbers * near.to(n, i, j, k);
        total += double(twistFactor(of, i, j, k)) * of[6];
    }
    return 2 * bend.twisted * total;
}
VC_WINDING_FIELD_FN double twistDiagonal(const Net& near, int64_t n, const Bending& bend)
{
    double total = 0;
    for (int k = -1; k <= 1; ++k) for (int j = -1; j <= 1; ++j) for (int i = -1; i <= 1; ++i) {
        const double factor = twistFactor(bend.twist + twistNumbers * near.to(n, i, j, k), i, j, k);
        total += factor * factor;
    }
    return 2 * bend.twisted * total;
}
// The cost of a double bending g: its square, or with `limit` > 0 limit^2 log(1 + g^2 / limit^2): the square for a
// small one, and next to no more for one past the limit, which the samples then decide. twistHeld is what of the
// square a Newton step keeps, with the double bending as it was: that step's cost is never under the true one.
VC_WINDING_FIELD_FN double twistCost(double g, double limit) { return limit > 0 ? limit * limit * log(1 + g * g / (limit * limit)) : g * g; }
VC_WINDING_FIELD_FN double twistHeld(double g, double limit) { return limit > 0 ? 1 / (1 + g * g / (limit * limit)) : 1.; }
// The change of a node's double bending energy over `length` of the step, less what the Newton step's system has of it.
struct TwistChange {
    Net near; const double* x; const double* step; double length, twisted, limit, floor;
    VC_WINDING_FIELD_FN double operator()(int64_t n) const {
        double was[twistNumbers], now[twistNumbers], bentWas = 0, bentNow = 0;
        if (!twistAt(near, x, nullptr, 0, n, was, &bentWas)) return 0.;
        const double linear = was[6] + length * twistSum(step, near, n, was);
        const double whole = twistAt(near, x, step, length, n, now, &bentNow) ? now[6] : 0.;
        if (floor > 0) return twisted * (whole * whole / (bentNow + floor) - linear * linear / (bentWas + floor));
        return twisted * (twistCost(whole, limit) - twistCost(was[6], limit) - twistHeld(was[6], limit) * (linear * linear - was[6] * was[6]));
    }
};
// The numbers of the double bending at a node, from the field as it is.
struct Twist {
    Net near; const double* x; double limit, floor; float* twist;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        float* of = twist + twistNumbers * n;
        double numbers[twistNumbers], bent = 0;
        const bool has = twistAt(near, x, nullptr, 0, n, numbers, &bent);
        // What the step keeps of the square (or its divisor) is on the numbers as its root.
        const double kept = !has ? 0. : floor > 0 ? sqrt(1 / (bent + floor)) : sqrt(twistHeld(numbers[6], limit));
        for (int a = 0; a < twistNumbers; ++a) of[a] = has ? float(kept * numbers[a]) : 0;
    }
};
// Their squared size, for the mean over the nodes.
struct FlexSize {
    Net near; const double* x; int64_t reach;
    VC_WINDING_FIELD_FN double operator()(int64_t n) const {
        double h[3];
        return flexAt(near, x, n, reach, h) ? h[0]*h[0] + 2*h[1]*h[1] + h[2]*h[2] : 0.;
    }
};
// The direction of a node of one colour of the checkerboard in the X-Y plane, with the field and the directions of
// its 4 neighbours there (the other colour) as they are: the one that makes the least of the squared second
// derivative along it minus `smooth` times the squared cosines to the neighbours' directions. That is the node's
// part of one sum over all nodes, which every such choice lowers.
struct Turn {
    Net near; const double* x; int64_t reach; double smooth; int colour; float* straight;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        int64_t ijk[3];
        near.places.where(n, ijk);
        if (int((ijk[0] + ijk[1]) & 1) != colour) return;
        float* of = straight + 2 * n;
        double h[3];
        if (!flexAt(near, x, n, reach, h)) { of[0] = of[1] = 0; return; }
        double xx = 0, xy = 0, yy = 0;
        for (int side = 0; side < 4; ++side) {
            const float* at = straight + 2 * near.beside[nearby * n + side];
            xx += at[0] * at[0]; xy += at[0] * at[1]; yy += at[1] * at[1];
        }
        const auto cost = [&](double angle) {
            const double c = cos(angle), d = sin(angle), along = h[0]*c*c + 2*h[1]*c*d + h[2]*d*d;
            return along * along - smooth * (xx*c*c + 2*xy*c*d + yy*d*d);
        };
        const double pi = 3.14159265358979323846;
        double best = 0, least = cost(0), step = pi / 24;
        for (int k = 1; k < 24; ++k) if (const double v = cost(step * k); v < least) { least = v; best = step * k; }
        for (int pass = 0; pass < 8; ++pass) {
            step *= .5;
            for (const double angle : {best - step, best + step}) if (const double v = cost(angle); v < least) { least = v; best = angle; }
        }
        of[0] = float(cos(best)); of[1] = float(sin(best));
    }
};
struct Unstraight {
    float* straight;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { straight[n] = 0; }
};
struct Interior {
    Net near; uint8_t* flags;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        bool all = true;
        for (int a = 0; a < 3; ++a) for (int d = -2; d <= 2; ++d) all = all && near.has(near.along(n, a, d));
        for (int a = 0; a < 3; ++a) for (int b = a + 1; b < 3; ++b) for (int corner = 0; corner < 4; ++corner)
            all = all && near.has(near.along(n, a, corner & 1 ? -1 : 1, b, corner & 2 ? -1 : 1));
        flags[n] = all ? whole : 0;
    }
};
// The diagonal entry of the curvature operator at n.
VC_WINDING_FIELD_FN double bendDiagonal(Net near, int64_t n, const Bending& bend)
{
    const double* own = bend.layer ? bend.layer + layerNumbers * near.layer(n) : nullptr;
    const double within = own ? own[0] : 1.;
    double total = 0;
    for (int a = 0; a < 3; ++a) {
        const Index below = near.at(n, 2*a), above = near.at(n, 2*a + 1);
        const bool further = hop(near, below, 2*a) >= 0, beyond = hop(near, above, 2*a + 1) >= 0, both = below >= 0 && above >= 0;
        if (a == 2 && own) {
            const double under = own[3 - layerNumbers], over = own[1 + layerNumbers];
            total += bend.axis[a] * bend.axis[a] * (further * under * under + both * own[2] * own[2] + beyond * over * over);
        } else
            total += bend.axis[a] * bend.axis[a] * within * double(4 * both + further + beyond);
    }
    for (int a = 0; a < 3; ++a) for (int b = a + 1; b < 3; ++b)
        for (int corner = 0; corner < 4; ++corner) {
            const int sideA = 2*a + (corner & 1 ? 0 : 1), sideB = 2*b + (corner & 2 ? 0 : 1);
            const Index alongA = near.at(n, sideA);
            if (alongA >= 0 && near.at(n, sideB) >= 0 && hop(near, alongA, sideB) >= 0)
                total += 2 * bend.axis[a] * bend.axis[b] * (!own ? 1. : b < 2 ? within : corner & 2 ? own[4 - layerNumbers] : own[4]);
        }
    return bend.weight * total;
}

// The coarser level around a node of the finer one: the trilinear sum of `from` over the coarse
// nodes there are; `total` is the sum of their weights.
VC_WINDING_FIELD_FN double coarseSum(const Lattice& fine, const Places& fineAt, const Lattice& coarse, const Places& coarseAt,
                                     const double* from, int64_t n, double& total)
{
    int64_t ijk[3], base[3];
    fineAt.where(n, ijk);
    double f[3], value = 0;
    total = 0;
    for (int a = 0; a < 3; ++a) {
        const double g = a == 2 ? coarse.layer(fine.height(ijk[a])) : (fine.origin[a] + fine.cell * double(ijk[a]) - coarse.origin[a]) / coarse.cell, i = floor(g);
        if (!(i >= 0) || !(i < double(coarse.shape[a] - 1))) return 0.;
        f[a] = g - i; base[a] = int64_t(i);
    }
    for (int c = 0; c < corners; ++c) {
        const double w = (c & 1 ? f[0] : 1 - f[0]) * ((c >> 1) & 1 ? f[1] : 1 - f[1]) * ((c >> 2) & 1 ? f[2] : 1 - f[2]);
        if (!(w > 0)) continue;
        const Index m = coarseAt.find(base[0] + (c & 1), base[1] + ((c >> 1) & 1), base[2] + ((c >> 2) & 1));
        if (m == coarseAt.none) continue;
        value += w * from[m]; total += w;
    }
    return value;
}
// A node's start from the coarser level; share = 1 / the weights of the coarse nodes it has.
// Returns 1 for a node without any.
struct Prolong {
    Lattice fine; Places fineAt; Lattice coarse; Places coarseAt;
    const double* from; double* x; double* share;
    VC_WINDING_FIELD_FN double operator()(int64_t n) const {
        double total;
        const double value = coarseSum(fine, fineAt, coarse, coarseAt, from, n, total);
        share[n] = total > 0 ? 1 / total : 0.;
        x[n] = value * share[n];
        return total > 0 ? 0. : 1.;
    }
};
// The coarser level's correction added to the finer one's.
struct ProlongAdd {
    Lattice fine; Places fineAt; Lattice coarse; Places coarseAt;
    const double* from; const double* share; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        double total;
        out[n] += share[n] * coarseSum(fine, fineAt, coarse, coarseAt, from, n, total);
    }
};
// The transpose of that: what is left of the finer level's system (rhs - applied, on its solved
// nodes) gathered to a coarse node from the 27 fine nodes around it.
struct Restrict {
    Lattice coarse; Places coarseAt; Lattice fine; Places fineAt;
    const Index* fineSolved; const double* share;
    const double* rhs; const double* applied; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t m) const {
        int64_t ijk[3], centre[3];
        coarseAt.where(m, ijk);
        for (int a = 0; a < 3; ++a) centre[a] = int64_t(floor((coarse.origin[a] + coarse.cell * double(ijk[a]) - fine.origin[a]) / fine.cell + .5));
        double total = 0;
        for (int dk = -1; dk <= 1; ++dk) for (int dj = -1; dj <= 1; ++dj) for (int di = -1; di <= 1; ++di) {
            const Index f = fineAt.find(centre[0] + di, centre[1] + dj, centre[2] + dk);
            if (f == fineAt.none || !fineSolved[f]) continue;
            total += (di ? .5 : 1.) * (dj ? .5 : 1.) * (dk ? .5 : 1.) * share[f] * (rhs[f] - applied[f]);
        }
        out[m] = total;
    }
};
// With joint levels: a coarse node carries the finer level's rim nodes around it, so the diagonal of its unknown has
// theirs, by the squared shares (inverse = 1 / diagonal, of both levels).
struct RimDiagonal {
    Lattice coarse; Places coarseAt; Lattice fine; Places fineAt;
    const double* own; const double* fineInverse; double* inverse;
    VC_WINDING_FIELD_FN void operator()(int64_t m) const {
        int64_t ijk[3], centre[3];
        coarseAt.where(m, ijk);
        for (int a = 0; a < 3; ++a) centre[a] = int64_t(floor((coarse.origin[a] + coarse.cell * double(ijk[a]) - fine.origin[a]) / fine.cell + .5));
        double total = 0;
        for (int dk = -1; dk <= 1; ++dk) for (int dj = -1; dj <= 1; ++dj) for (int di = -1; di <= 1; ++di) {
            const Index f = fineAt.find(centre[0] + di, centre[1] + dj, centre[2] + dk);
            if (f == fineAt.none || own[f] != 0) continue;
            const double w = (di ? .5 : 1.) * (dj ? .5 : 1.) * (dk ? .5 : 1.);
            total += w * w / fineInverse[f];
        }
        if (total > 0) inverse[m] = 1 / (1 / inverse[m] + total);
    }
};
// Takes a coarse node out of the solved ones unless all 27 fine nodes around it, the nodes its correction
// reaches, are solved on the finer level: the coarse system then has the finer one's fixed nodes. Returns 1 for a node kept.
struct Nest {
    Lattice coarse; Places coarseAt; Lattice fine; Places fineAt;
    const Index* fineSolved; Index* mark;
    VC_WINDING_FIELD_FN double operator()(int64_t m) const {
        if (!mark[m]) return 0.;
        int64_t ijk[3], centre[3];
        coarseAt.where(m, ijk);
        for (int a = 0; a < 3; ++a) centre[a] = int64_t(floor((coarse.origin[a] + coarse.cell * double(ijk[a]) - fine.origin[a]) / fine.cell + .5));
        for (int dk = -1; dk <= 1; ++dk) for (int dj = -1; dj <= 1; ++dj) for (int di = -1; di <= 1; ++di) {
            const Index f = fineAt.find(centre[0] + di, centre[1] + dj, centre[2] + dk);
            if (f == fineAt.none || !fineSolved[f]) { mark[m] = 0; return 0.; }
        }
        return 1.;
    }
};
// The start of the level without a coarser one: rising along one direction.
struct Ramp {
    Lattice lattice; Places places; double direction[3]; double density; double* x;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        int64_t ijk[3];
        places.where(n, ijk);
        double along = 0;
        for (int a = 0; a < 3; ++a) along += direction[a] * (a == 2 ? lattice.height(ijk[a]) - lattice.height(0) : lattice.cell * double(ijk[a]));
        x[n] = density * along;
    }
};
struct Shift {
    double* x; double by;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { x[n] += by; }
};

// The guard against pockets. Every node has a guide: the line through it and two of its 18 nearest neighbours
// (along one grid axis or across two) and the sense along which the field it starts with (the coarser level's)
// rises most per length on both sides; with `moving` guides, the field as it is before each Newton step, so the
// guide turns with the sheets as a fold forms and does not hang on the start. The field must keep
// rising along it, from the neighbour before to the node to the neighbour after, by at least
// the node's margin; a node between a lower and a higher neighbour is no pocket.
struct Guard { Net near; const Index* up; const double* margin; };
VC_WINDING_FIELD_FN Index higher(const Guard& g, int64_t n) { return g.up[n] < 0 ? -1 : g.near.at(n, g.up[n]); }
VC_WINDING_FIELD_FN Index lower(const Guard& g, int64_t n) { return g.up[n] < 0 ? -1 : g.near.at(n, acrossSide(g.up[n])); }
// Chooses the guide (up: the side of the higher neighbour, -1 for a node without neighbours) and
// the margin: `least`, or half the rise the start has when that is less. Returns 1 for a node
// whose start rises along no axis.
struct Guide {
    Net near; const double* x; double least; Index* up; double* margin; int only;  // only >= 0: along that axis alone
    VC_WINDING_FIELD_FN double operator()(int64_t n) const {
        int best = -1; double rise = -1, length = 1;
        // The 9 lines: sides 2a and 2a + 1 along an axis, then per pair of axes the two diagonals.
        for (int line = 0; line < 9; ++line) {
            const int a = line < 3 ? line : -1;
            if (only >= 0 && a != only) continue;
            const int side = a >= 0 ? 2*a + 1 : sides + 4 * ((line - 3) / 2) + ((line - 3) % 2 ? 3 : 1);
            const double far = a >= 0 ? 1. : 1.4142135623730951;
            const Index below = near.at(n, acrossSide(side)), above = near.at(n, side);
            if (below < 0 && above < 0) continue;
            const double after = above >= 0 ? x[above] - x[n] : 0., before = below >= 0 ? x[n] - x[below] : 0.;
            const bool both = below >= 0 && above >= 0;
            const double score = (!both ? fabs(after + before) : after * before > 0 ? fmin(fabs(after), fabs(before)) : 0.) / far;
            if (score > rise) { rise = score; length = far; best = after + before > 0 ? side : acrossSide(side); }
        }
        // A node that rises along no line (strongly curved sheets on a coarse grid) has no guide: no barrier there.
        const bool stuck = best >= 0 && !(rise > 0);
        if (stuck) best = -1;
        up[n] = best; margin[n] = best < 0 ? 0. : length * fmin(least, .5 * rise);
        return stuck ? 1. : 0.;
    }
};
// A node that rises along no line at the start (a pocket or saddle of the start, as a coarse field on strongly curved
// sheets has): set to the mean of its two neighbours along the line they differ most along, so that it rises there.
// Of stuck nodes next to each other along a line one is set in a pass (the first by `order`): set together, each would
// rise toward what the other no longer is. With `own` (joint levels) only a node with its own value: a rim's is the
// coarser level's. `out`: the node's value, changed or not; returns whether the node is stuck.
struct Unstick {
    Net near; const double* x; const double* own; int only; double* out;
    VC_WINDING_FIELD_FN static int sideOf(int line) { return line < 3 ? 2*line + 1 : sides + 4 * ((line - 3) / 2) + ((line - 3) % 2 ? 3 : 1); }
    VC_WINDING_FIELD_FN static uint64_t order(int64_t n) { return (uint64_t(n) * 0x9E3779B97F4A7C15ull) >> 20; }
    VC_WINDING_FIELD_FN bool stuck(int64_t n, double& middle) const {
        if (own && own[n] == 0) return false;
        double rise = -1, widest = 0;
        bool any = false;
        // The 9 lines of Guide.
        for (int line = 0; line < 9; ++line) {
            if (only >= 0 && line != only) continue;
            const int side = sideOf(line);
            const double far = line < 3 ? 1. : 1.4142135623730951;
            const Index below = near.at(n, acrossSide(side)), above = near.at(n, side);
            if (below < 0 && above < 0) continue;
            any = true;
            const double after = above >= 0 ? x[above] - x[n] : 0., before = below >= 0 ? x[n] - x[below] : 0.;
            const bool both = below >= 0 && above >= 0;
            const double score = !both ? fabs(after + before) : after * before > 0 ? fmin(fabs(after), fabs(before)) : 0.;
            if (score > rise) rise = score;
            if (both && fabs(x[above] - x[below]) / far > widest) { widest = fabs(x[above] - x[below]) / far; middle = .5 * (x[above] + x[below]); }
        }
        return any && !(rise > 0) && widest > 0;
    }
    VC_WINDING_FIELD_FN double operator()(int64_t n) const {
        out[n] = x[n];
        double middle = 0, other = 0;
        if (!stuck(n, middle)) return 0.;
        for (int line = 0; line < 9; ++line) {
            if (only >= 0 && line != only) continue;
            for (int way = 0; way < 2; ++way)
                if (const Index m = near.at(n, way ? acrossSide(sideOf(line)) : sideOf(line)); m >= 0 && (order(m) < order(n) || (order(m) == order(n) && m < n)) && stuck(m, other)) return 1.;
        }
        out[n] = middle;
        return 1.;
    }
};
struct Narrow {
    const Index* up; const double* margin; double least;
    VC_WINDING_FIELD_FN double operator()(int64_t n) const { return up[n] >= 0 && margin[n] < least ? 1. : 0.; }
};
// The lowest rise of x along a node's guide, per cell.
struct Rise {
    Guard guard; const double* x;
    VC_WINDING_FIELD_FN double operator()(int64_t n) const {
        const Index above = higher(guard, n), below = lower(guard, n);
        double rise = 1e300;
        if (above >= 0) rise = fmin(rise, x[above] - x[n]);
        if (below >= 0) rise = fmin(rise, x[n] - x[below]);
        return rise;
    }
};
struct Tight {
    Guard guard; const double* x;
    VC_WINDING_FIELD_FN double operator()(int64_t n) const { return Rise{guard, x}(n) < 2 * guard.margin[n] ? 1. : 0.; }
};
// The barrier that keeps the rises above their margins. It acts on a limit only within `reach`
// margins of it: with the slack s = rise - margin and s0 = reach * margin, a limit costs
// weight * (s / s0 - 1 - log(s / s0)) for s < s0 and nothing beyond, so a field well inside its
// limits is not bent by them.
VC_WINDING_FIELD_FN double barrierValue(double slack, double support) { return slack < support ? slack / support - 1 - log(slack / support) : 0.; }
// Minus its first and its second derivative by the rise, at x: toward[n] and wall[n] for the
// higher neighbour of n, from[n] and floor[n] for the lower one. Returns 1 for a node beyond a limit.
struct Barrier {
    Guard guard; const double* x; double weight, reach;
    double* toward; double* wall; double* from; double* floor;
    VC_WINDING_FIELD_FN double operator()(int64_t n) const {
        const Index above = higher(guard, n), below = lower(guard, n);
        const double support = reach * guard.margin[n];
        const double over = above >= 0 ? x[above] - x[n] - guard.margin[n] : support, under = below >= 0 ? x[n] - x[below] - guard.margin[n] : support;
        toward[n] = over < support ? weight * (1 / over - 1 / support) : 0.; wall[n] = over < support ? weight / (over * over) : 0.;
        from[n] = under < support ? weight * (1 / under - 1 / support) : 0.; floor[n] = under < support ? weight / (under * under) : 0.;
        return (above < 0 || over > 0) && (below < 0 || under > 0) ? 0. : 1.;
    }
};
// `scale` is a factor on the second derivative.
struct Walls { Net near; const Index* up; const double* toward; const double* wall; const double* from; const double* floor; double scale; };
// Row n of the barrier's second derivative applied to v; with v null its diagonal entry.
template<class V> VC_WINDING_FIELD_FN double wallApply(const Walls& w, const V* v, int64_t n)
{
    double total = 0;
    const double here = v ? double(v[n]) : 1.;
    const auto add = [&](double weight, Index other) { total += w.scale * weight * (here - (v ? double(v[other]) : 0.)); };
    if (w.up[n] >= 0) {
        if (const Index above = w.near.at(n, w.up[n]); above >= 0) add(w.wall[n], above);
        if (const Index below = w.near.at(n, acrossSide(w.up[n])); below >= 0) add(w.floor[n], below);
    }
    // The limits of the neighbours that n is the higher or the lower neighbour of.
    for (int side = 0; side < nearby; ++side) if (const Index k = w.near.at(n, side); k >= 0) {
        if (w.up[k] == acrossSide(side)) add(w.wall[k], k);
        if (w.up[k] == side) add(w.floor[k], k);
    }
    return total;
}
// Marks the solved nodes and their neighbours: the nodes whose limits a step can change. Returns 1 for one.
struct RimMark {
    Net near; const Index* solved; Index* rim;
    VC_WINDING_FIELD_FN double operator()(int64_t n) const {
        bool any = solved[n];
        for (int side = 0; side < nearby; ++side) if (const Index k = near.at(n, side); k >= 0) any = any || solved[k];
        rim[n] = any;
        return any ? 1. : 0.;
    }
};
// Marks the nodes on which a limit acts.
struct WallMark {
    Walls w; uint8_t* flags;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        bool any = w.up[n] >= 0 && (w.wall[n] != 0 || w.floor[n] != 0);
        for (int side = 0; side < nearby; ++side) if (const Index k = w.near.at(n, side); k >= 0)
            any = any || (w.up[k] == acrossSide(side) && w.wall[k] != 0) || (w.up[k] == side && w.floor[k] != 0);
        flags[n] = uint8_t((flags[n] & ~walled) | (any ? walled : 0));
    }
};
// Minus the barrier's derivative by x[n].
VC_WINDING_FIELD_FN double wallPush(const Walls& w, int64_t n)
{
    double total = w.from[n] - w.toward[n];
    for (int side = 0; side < nearby; ++side) if (const Index k = w.near.at(n, side); k >= 0) {
        if (w.up[k] == acrossSide(side)) total += w.toward[k];
        if (w.up[k] == side) total -= w.from[k];
    }
    return total;
}
// How far along `step` the nearest limit of a node is, in steps.
struct StepLimit {
    Guard guard; const double* x; const double* step;
    VC_WINDING_FIELD_FN double operator()(int64_t n) const {
        const Index above = higher(guard, n), below = lower(guard, n);
        double limit = 1e300;
        if (above >= 0) if (const double change = step[above] - step[n]; change < 0) limit = fmin(limit, (x[above] - x[n] - guard.margin[n]) / -change);
        if (below >= 0) if (const double change = step[n] - step[below]; change < 0) limit = fmin(limit, (x[n] - x[below] - guard.margin[n]) / -change);
        return limit;
    }
};
// A step that turns the field at a node (a rise along its guide through zero) is no pocket while the node rises along
// another line: for a step that its guide cuts short, the node's guide becomes the line, of those it rises along now,
// that lets it step farthest, with that line's margin (as Guide's).
struct GuideForStep {
    Net near; const double* x; const double* step; double least; Index* up; double* margin;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        double most = StepLimit{Guard{near, up, margin}, x, step}(n);
        if (most >= 2) return;
        for (int line = 0; line < 9; ++line) {
            const int side = line < 3 ? 2*line + 1 : sides + 4 * ((line - 3) / 2) + ((line - 3) % 2 ? 3 : 1);
            const double far = line < 3 ? 1. : 1.4142135623730951;
            const Index one = near.at(n, side), other = near.at(n, acrossSide(side));
            if (one < 0 && other < 0) continue;
            // As Guide: with one neighbour only (the band's edge) the rise to it.
            const bool both = one >= 0 && other >= 0;
            const double after = one >= 0 ? x[one] - x[n] : 0., before = other >= 0 ? x[n] - x[other] : 0.;
            if (both ? !(after * before > 0) : !(after + before != 0)) continue;
            // Toward the higher neighbour: the rises and their changes.
            const bool rising = after + before > 0;
            const double least2 = both ? fmin(fabs(after), fabs(before)) : fabs(after + before);
            const double keep = far * fmin(least, .5 * least2 / far);
            double limit = 1e300;
            if (one >= 0) if (const double change = rising ? step[one] - step[n] : step[n] - step[one]; change < 0) limit = fmin(limit, (fabs(after) - keep) / -change);
            if (other >= 0) if (const double change = rising ? step[n] - step[other] : step[other] - step[n]; change < 0) limit = fmin(limit, (fabs(before) - keep) / -change);
            if (limit > most) { most = limit; up[n] = rising ? side : acrossSide(side); margin[n] = keep; }
        }
    }
};
// With joint levels a step is shortened where a limit is near and not everywhere: the share of its step that takes a
// node half the way to its own limit (many nodes close to theirs make the barrier too stiff to solve), and the room
// its limits leave (how far the rises along its guide are above the margin),
struct StepScale {
    StepLimit limit; double* out; double* room;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        out[n] = fmin(1., .5 * limit(n));
        const Index above = higher(limit.guard, n), below = lower(limit.guard, n);
        double least = 1e300;
        if (above >= 0) least = fmin(least, limit.x[above] - limit.x[n] - limit.guard.margin[n]);
        if (below >= 0) least = fmin(least, limit.x[n] - limit.x[below] - limit.guard.margin[n]);
        room[n] = fmax(least, 0.);
    }
};
// and that share spread: two neighbours' shares differ by no more than a quarter of their room over their steps, so
// what the difference of the shares adds to the change of a rise stays within the room. Nodes that step far together
// so take one share, and where the steps are small the share is whole again a node on.
struct SpreadScale {
    Net near; const double* in; const double* room; const double* step; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        double share = in[n];
        for (int side = 0; side < nearby; ++side) if (const Index k = near.at(n, side); k >= 0) {
            const double far = fmax(fabs(step[n]), fabs(step[k]));
            if (far > 0) share = fmin(share, in[k] + .25 * fmin(room[n], room[k]) / far);
        }
        out[n] = share;
    }
};
// How far the entries n of two columns are apart.
struct Apart {
    const double* a; const double* b;
    VC_WINDING_FIELD_FN double operator()(int64_t n) const { return fabs(a[n] - b[n]); }
};
// The shares are one field over the levels: a coarse node takes no more than the finer level's nodes with their own
// value around it (their rim, which it carries, then moves as they do),
struct ShareFromFiner {
    Lattice coarse; Places coarseAt; Lattice fine; Places fineAt;
    const double* fineOwn; const double* fineShare; double* share;
    VC_WINDING_FIELD_FN void operator()(int64_t m) const {
        int64_t ijk[3], centre[3];
        coarseAt.where(m, ijk);
        for (int a = 0; a < 3; ++a) centre[a] = int64_t(floor((coarse.origin[a] + coarse.cell * double(ijk[a]) - fine.origin[a]) / fine.cell + .5));
        for (int dk = -1; dk <= 1; ++dk) for (int dj = -1; dj <= 1; ++dj) for (int di = -1; di <= 1; ++di) {
            const Index f = fineAt.find(centre[0] + di, centre[1] + dj, centre[2] + dk);
            if (f != fineAt.none && fineOwn[f] != 0) share[m] = fmin(share[m], fineShare[f]);
        }
    }
};
// and a rim node has the coarser level's share between its nodes (`in`).
struct RimTakes {
    const double* own; const double* in; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { if (own[n] == 0) out[n] = in[n]; }
};
// Two nodes on a guide (a node with its own value and a neighbour along its guide) that step toward each other by more
// than the room between them: no share holds that pair apart where one's step is not its own to shorten (a rim node goes
// with the coarser level's step whatever share the other takes, and a node held to such a one goes with it in turn), and
// one such pair leaves the steps of all nodes no length. The steps of the pair's nodes with their own value are held to
// each other's, so that the pair closes by no more than half its room: a node between the least and the most step its
// pairs (those of its guide, and those of its neighbours' guides it is on) leave it, half way where they leave none.
// `out` of the steps `in`, pass after pass from node to node.
struct Held {
    Guard guard; const double* own; const double* x; const double* in; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        if (own[n] == 0) return;
        double least = -1e300, most = 1e300;
        const Index above = higher(guard, n), below = lower(guard, n);
        if (above >= 0) most = fmin(most, in[above] + .5 * fmax(x[above] - x[n] - guard.margin[n], 0.));
        if (below >= 0) least = fmax(least, in[below] - .5 * fmax(x[n] - x[below] - guard.margin[n], 0.));
        for (int side = 0; side < nearby; ++side) if (const Index m = guard.near.at(n, side); m >= 0 && own[m] != 0) {
            if (guard.up[m] == side) most = fmin(most, in[m] + .5 * fmax(x[m] - x[n] - guard.margin[m], 0.));
            if (guard.up[m] == acrossSide(side)) least = fmax(least, in[m] - .5 * fmax(x[n] - x[m] - guard.margin[m], 0.));
        }
        out[n] = least > most ? .5 * (least + most) : fmin(fmax(in[n], least), most);
    }
};
// The change of a node's barrier terms (without the weight) after `length` steps.
struct BarrierChange {
    Guard guard; const double* x; const double* step; double length, reach;
    VC_WINDING_FIELD_FN double operator()(int64_t n) const {
        const Index above = higher(guard, n), below = lower(guard, n);
        const double support = reach * guard.margin[n];
        double total = 0;
        if (above >= 0) {
            const double slack = x[above] - x[n] - guard.margin[n];
            total += barrierValue(slack + length * (step[above] - step[n]), support) - barrierValue(slack, support);
        }
        if (below >= 0) {
            const double slack = x[n] - x[below] - guard.margin[n];
            total += barrierValue(slack + length * (step[n] - step[below]), support) - barrierValue(slack, support);
        }
        return total;
    }
};
// Minus the barrier's derivative along `step`, at x.
struct BarrierSlope {
    Guard guard; const double* toward; const double* from; const double* step;
    VC_WINDING_FIELD_FN double operator()(int64_t n) const {
        const Index above = higher(guard, n), below = lower(guard, n);
        return (above >= 0 ? toward[n] * (step[above] - step[n]) : 0.) + (below >= 0 ? from[n] * (step[n] - step[below]) : 0.);
    }
};

VC_WINDING_FIELD_FN double rowValue(const double* x, const Index* rowCell, const Index* cellNode, const double* coefficient, int64_t r)
{
    double v = 0;
    for (int c = 0; c < corners; ++c) v += coefficient[r*corners + c] * x[cellNode[rowCell[r]*corners + c]];
    return v;
}
// What a row asks the whole field to rise by, times the row's weight: the level without a
// coarser one starts at the mean of that.
struct RowLift {
    const double* x; const Index* rowCell; const Index* cellNode; const double* coefficient;
    const double* weight; const double* low; const double* high;
    VC_WINDING_FIELD_FN double operator()(int64_t r) const {
        double share = 0;
        for (int c = 0; c < corners; ++c) share += coefficient[r*corners + c];
        const double v = rowValue(x, rowCell, cellNode, coefficient, r);
        return weight[r] * share * (fmin(fmax(v, low[r]), high[r]) - v);
    }
};
// Where each row pulls now: to the end of its range the value is beyond (a row with one wanted
// value always pulls). Returns 1 for a held row that has a range.
struct RowState {
    const double* x; const Index* rowCell; const Index* cellNode; const double* coefficient;
    const double* weight; const double* low; const double* high;
    double* nowWeight; double* target;
    VC_WINDING_FIELD_FN double operator()(int64_t r) const {
        const double v = rowValue(x, rowCell, cellNode, coefficient, r);
        const bool ranged = low[r] != high[r], pulls = !ranged || v < low[r] || v > high[r];
        nowWeight[r] = pulls ? weight[r] : 0.;
        target[r] = fmin(fmax(v, low[r]), high[r]);
        return ranged && pulls ? 1. : 0.;
    }
};
// Starts the right-hand side and the diagonal of a node: the curvature and the barrier.
struct NodeSetup {
    Net near; Bending bend; Walls walls;
    double* b; double* diagonal; bool own;  // `own`: the level being solved, whose right-hand side has the double bending
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        b[n] = own && bend.twist ? twistRight(near, n, bend) : 0.;
        diagonal[n] = (bend.weight > 0 ? bendDiagonal(near, n, bend) + (bend.straight ? straightDiagonal(near, n, bend) : 0.) : 0.) +
                      (bend.has ? bend.diagonal[n] : 0.) + (bend.twist ? twistDiagonal(near, n, bend) : 0.) + wallApply<double>(walls, nullptr, n);
    }
};
// The rows [first, last) of one cell as they pull now, added to `fromMatrix` and `fromRight` (to nothing
// without them): their matrix on the cell's corners and their right-hand side.
struct CellSetup {
    const Index* first; const Index* last; const Index* cellRow; const double* coefficient; const double* nowWeight; const double* target;
    const double* fromMatrix; const double* fromRight;
    double* matrix; double* right;
    VC_WINDING_FIELD_FN void operator()(int64_t cell) const {
        // Summed here and stored once.
        double m[corners * corners], b[corners];
        for (int k = 0; k < corners * corners; ++k) m[k] = fromMatrix ? fromMatrix[cell * corners * corners + k] : 0.;
        for (int k = 0; k < corners; ++k) b[k] = fromRight ? fromRight[cell * corners + k] : 0.;
        for (Index e = first[cell]; e < last[cell]; ++e) {
            const Index r = cellRow[e];
            if (!(nowWeight[r] > 0)) continue;
            double c[corners];
            for (int i = 0; i < corners; ++i) c[i] = coefficient[int64_t(r) * corners + i];
            for (int i = 0; i < corners; ++i) {
                const double scaled = nowWeight[r] * c[i];
                b[i] += scaled * target[r];
                for (int j = 0; j < corners; ++j) m[i*corners + j] += scaled * c[j];
            }
        }
        for (int k = 0; k < corners * corners; ++k) matrix[cell * corners * corners + k] = m[k];
        for (int k = 0; k < corners; ++k) right[cell * corners + k] = b[k];
    }
};
// Adds the cells (K entries each) to the right-hand side and the diagonal, one touched solved node at a time.
template<int K = corners> struct TouchedSetup {
    const Index* solved; const Index* touchedNode; const Index* touchedStart; const Index* entrySlot;
    const double* matrix; const double* right;
    double* b; double* diagonal;
    VC_WINDING_FIELD_FN void operator()(int64_t t) const {
        if (!solved[touchedNode[t]]) return;
        double total = 0, square = 0;
        for (Index e = touchedStart[t]; e < touchedStart[t+1]; ++e) {
            const int64_t slot = entrySlot[e], corner = slot % K;
            total += right[slot]; square += matrix[(slot - corner) * K + corner * (K + 1)];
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
// The curvature operator, with `barrier` plus the barrier's second derivative.
template<class T> struct ApplyNodes {
    Net near; const uint8_t* flags; const T* in; Bending bend; Walls walls; bool barrier; T* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        const uint8_t f = flags[n];
        T total = curveApply(in, near, n, bend, f);
        if (bend.twist) total += twistApply<T>(near, n, bend);
        if (barrier && (f & walled)) total += T(wallApply(walls, in, n));
        out[n] = total;
    }
};
// What a step has to solve: r = b - applied + the barrier's push.
struct Residual {
    const double* b; const double* applied; Walls walls; double* r;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { r[n] = b[n] - applied[n] + wallPush(walls, n); }
};
// value[cell x K] = the cell's matrix times `in` at its K entries (the corners; with a vector per node, its components there).
template<class T, int K = corners> struct CellsForward {
    const T* in; const Index* cellNode; const T* matrix; T* value;
    VC_WINDING_FIELD_FN void operator()(int64_t cell) const {
        T at[K];
        for (int c = 0; c < K; ++c) at[c] = in[cellNode[cell*K + c]];
        for (int i = 0; i < K; ++i) {
            T v = 0;
            for (int j = 0; j < K; ++j) v += matrix[(cell*K + i)*K + j] * at[j];
            value[cell*K + i] = v;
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
// The node's place among the touched ones, and the mark that it has one.
struct TouchMark {
    const Index* touchedNode; uint8_t* flags; Index* slot;
    VC_WINDING_FIELD_FN void operator()(int64_t t) const { flags[touchedNode[t]] |= rowed; slot[touchedNode[t]] = Index(t); }
};
struct Single {
    const double* in; float* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { out[n] = float(in[n]); }
};
// The first Chebyshev sweep of the single-precision smoother, from zero: the right-hand side r is kept in single.
struct SmoothStart {
    const double* r; const float* inverse; float gain; float* rhs; float* dir; float* out; double* wide;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        const float b = float(r[n]), d = gain * inverse[n] * b;
        rhs[n] = b; dir[n] = d; out[n] = d;
        if (wide) wide[n] = d;
    }
};
// A further sweep in one pass over the solved nodes: the system (curvature, barrier, and the cells' values
// of CellsForward gathered) applied to `in`, then the Chebyshev step into `out`; `wide` also takes it in double.
struct Smooth {
    Net near; const uint8_t* flags; Bending bend; Walls walls;
    const Index* slot; const Index* touchedStart; const Index* entrySlot; const float* cellValue;
    const float* rhs; const float* inverse; float keep, gain;
    const float* in; float* dir; float* out; double* wide;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        const uint8_t f = flags[n];
        float applied = curveApply(in, near, n, bend, f);
        if (bend.twist) applied += twistApply<float>(near, n, bend);
        if (f & walled) applied += float(wallApply(walls, in, n));
        if (f & rowed) for (Index e = touchedStart[slot[n]]; e < touchedStart[slot[n] + 1]; ++e) applied += cellValue[entrySlot[e]];
        const float d = keep * dir[n] + gain * inverse[n] * (rhs[n] - applied), v = in[n] + d;
        dir[n] = d; out[n] = v;
        if (wide) wide[n] = v;
    }
};

// 1 for a pocket: a node strictly above or below all its 26 neighbours, all of them nodes.
// Counted only within `reach` windings of the level set 0.
struct Pocket {
    Net near; const double* x; double reach;
    VC_WINDING_FIELD_FN double operator()(int64_t n) const {
        if (fabs(x[n]) > reach) return 0.;
        bool above = true, below = true;
        for (int dk = -1; dk <= 1; ++dk) for (int dj = -1; dj <= 1; ++dj) for (int di = -1; di <= 1; ++di) {
            if (!dk && !dj && !di) continue;
            const Index m = near.to(n, di, dj, dk);
            if (!near.has(m)) return 0.;
            above = above && x[n] > x[m]; below = below && x[n] < x[m];
        }
        return above || below ? 1. : 0.;
    }
};

// What a level leaves for the next finer one.
template<class B> struct LevelState {
    Lattice lattice{};
    int64_t nodes = 0, blocks[3] = {0, 0, 0};
    typename B::template Array<uint64_t> spot;
    typename B::template Array<Index> block, slot, beside;
    typename B::template Array<double> x;
    Places places() const {
        return {{lattice.shape[0], lattice.shape[1], lattice.shape[2]}, {blocks[0], blocks[1], blocks[2]}, spot.data(), block.data(), slot.data(), Index(nodes)};
    }
    Net near() const { return {places(), beside.data()}; }
};

// The backend on CPU threads.
struct HostBackend {
    template<class T> using Array = std::vector<T>;
    size_t workers;
    // A recorded sequence of `each` passes, replayed as one (on the host: run again).
    struct Recorded { std::function<void()> body; };
    template<class F> void record(Recorded& to, F body) const { to.body = body; }
    void replay(const Recorded& what) const { what.body(); }
    template<class T> Array<T> array(int64_t count) const { return Array<T>(size_t(count)); }
    template<class T> Array<T> far(int64_t count) const { return array<T>(count); }  // CudaBackend::far
    template<class T, class A> Array<T> upload(const std::vector<T, A>& host) const { return Array<T>(host.begin(), host.end()); }
    // `count` of `from` into an array from `offset` on; an array made `size` long, its first `kept` kept.
    template<class T> void write(Array<T>& to, size_t offset, const T* from, size_t count) const { std::copy_n(from, count, to.begin() + std::ptrdiff_t(offset)); }
    template<class T> void extend(Array<T>& array, size_t, size_t size) const { array.resize(size); }
    void download(const Array<double>& from, std::vector<double>& to) const { to = from; }
    // The first `count` of an array.
    template<class T> void fetch(const Array<T>& from, size_t count, T* to) const { std::copy_n(from.begin(), count, to); }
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

// A level as the levels after it use it: its system (curvature, rows and barrier as its last step
// left them) corrects what their conjugate gradients have left, on its coarser grid.
template<class B> struct Rung {
    template<class T> using Array = typename B::template Array<T>;
    Lattice lattice{};
    int64_t free = 0, cells = 0, touched = 0;
    Bending bend{};
    Array<double> layer, heights;  // with graded layers: the table of `bend`, the heights of `lattice`
    Array<float> straight;         // the directions of `bend`
    Array<float> twist;            // the numbers of its double bending
    Array<uint8_t> has;            // with the change of the curvature: which differences exist, and them of what is applied
    Array<double> change, curve, changeDiagonal;
    Array<float> change32, curve32, lap32, sums32;
    Array<double> lap, sums;
    Array<Index> rim, wide;        // the solved nodes and their neighbours; the nodes ShallowNear marks
    int64_t rimmed = 0, wides = 0;
    double weight = 0;   // the barrier weight its barrier arrays are for
    double scale = 1;    // the factor on them now
    double largest = 0;  // bound on the eigenvalues of its system over its diagonal
    double prepared = -1;  // the scale it was last prepared at as a coarser rung
    bool warm = false;   // `mode` holds the last estimate of the system's top eigenvector
    std::unique_ptr<LevelState<B>> state;
    Array<Index> mark, list, up, cellNode, touchedNode, touchedStart, entrySlot;
    Net near() const { return state->near(); }
    Array<uint8_t> flags;   // per node: whole, walled, rowed
    Array<Index> slot;      // per rowed node: its place among the touched ones
    // The smoother in single precision.
    Array<float> inverse32, rhs32, dir32, solA, solB, cellMatrix32, cellValue32;
    Array<double> share, toward, wall, from, floor, cellMatrix, cellRight, cellValue, inverse, rhs, sol, applied, dir, mode;
    // The coarsest rung, once solved: its system on its solved nodes as dense matrices on the host (without the
    // barrier, and the barrier at scale 1), and the inverse of their sum at `solvedScale` for the backend.
    std::vector<double> plain, walled;
    double solvedScale = -1;
    Array<double> solved;
    Walls walls() const { return {near(), up.data(), toward.data(), wall.data(), from.data(), floor.data(), scale}; }
    template<class F> Listed<F> on(F f) const { return {list.data(), f}; }
};
// to = the rung's system times in, on its solved nodes.
template<class B> void applyRung(B& backend, Rung<B>& rung, const double* in, double* to, bool barrier)
{
    if (rung.bend.has) {
        Bending unit = rung.bend;
        unit.weight = 1;
        backend.each(rung.rimmed, Listed<Curve<double>>{rung.rim.data(), Curve<double>{rung.near(), rung.flags.data(), in, unit, rung.curve.data()}});
        if (rung.wides) {
            backend.each(rung.wides, Listed<Change<double>>{rung.wide.data(), Change<double>{rung.near(), rung.bend.has, in, rung.change.data()}});
            backend.each(rung.wides, Listed<ChangeLap<double>>{rung.wide.data(), ChangeLap<double>{rung.near(), rung.bend.has, rung.change.data(), rung.lap.data()}});
        }
    }
    if (rung.bend.twist) backend.each(rung.state->nodes, TwistSums<double>{rung.near(), rung.bend.twist, in, rung.sums.data()});
    backend.each(rung.free, rung.on(ApplyNodes<double>{rung.near(), rung.flags.data(), in, rung.bend, rung.walls(), barrier, to}));
    backend.each(rung.cells, CellsForward<double>{in, rung.cellNode.data(), rung.cellMatrix.data(), rung.cellValue.data()});
    backend.each(rung.touched, CellsBack{rung.mark.data(), rung.touchedNode.data(), rung.touchedStart.data(), rung.entrySlot.data(), rung.cellValue.data(), to});
}
// The largest coarsest rung whose system is inverted densely.
constexpr int64_t denseNodes = 1200;
// The rung's system as dense matrices on the host. A rung (here and below) is a Rung or any type with the same
// members these use, its system applied by an applyRung found for it.
template<class B, class R> void assembleRung(B& backend, R& rung)
{
    const int64_t n = rung.free;
    auto column = backend.template array<double>(n);
    std::vector<double> host;
    rung.scale = 1;
    for (const bool barrier : {false, true}) {
        auto& matrix = barrier ? rung.walled : rung.plain;
        matrix.assign(size_t(n * n), 0.);
        backend.each(rung.free, rung.on(Fill{rung.sol.data(), 0.}));
        for (int64_t i = 0; i < n; ++i) {
            backend.each(1, SetAt{rung.list.data(), i, 1., rung.sol.data()});
            applyRung(backend, rung, rung.sol.data(), rung.applied.data(), barrier);
            backend.each(n, Gather{rung.list.data(), rung.applied.data(), column.data()});
            backend.download(column, host);
            std::copy(host.begin(), host.end(), matrix.begin() + i * n);
            backend.each(1, SetAt{rung.list.data(), i, 0., rung.sol.data()});
        }
    }
    for (size_t k = 0; k < rung.walled.size(); ++k) rung.walled[k] -= rung.plain[k];
}
// The inverse of the rung's dense system at its present scale.
template<class B, class R> void invertRung(B& backend, R& rung)
{
    if (rung.solvedScale == rung.scale) return;
    const size_t n = size_t(rung.free);
    std::vector<double> l(n * n), inverse(n * n, 0.);
    for (size_t k = 0; k < n * n; ++k) l[k] = rung.plain[k] + rung.scale * rung.walled[k];
    // Cholesky: l lower triangular with l l^T = the system.
    for (size_t j = 0; j < n; ++j) {
        double d = l[j*n + j];
        for (size_t k = 0; k < j; ++k) d -= l[j*n + k] * l[j*n + k];
        if (!(d > 0)) throw std::runtime_error("the coarsest winding field system is not positive definite");
        d = std::sqrt(d);
        l[j*n + j] = d;
        for (size_t i = j + 1; i < n; ++i) {
            double v = l[i*n + j];
            for (size_t k = 0; k < j; ++k) v -= l[i*n + k] * l[j*n + k];
            l[i*n + j] = v / d;
        }
    }
    // Column by column: l y = e, l^T z = y.
    std::vector<double> y(n);
    for (size_t c = 0; c < n; ++c) {
        for (size_t i = 0; i < n; ++i) {
            double v = i == c ? 1. : 0.;
            for (size_t k = c; k < i; ++k) v -= l[i*n + k] * y[k];
            y[i] = i < c ? 0. : v / l[i*n + i];
        }
        for (size_t i = n; i-- > 0;) {
            double v = y[i];
            for (size_t k = i + 1; k < n; ++k) v -= l[k*n + i] * inverse[k*n + c];
            inverse[i*n + c] = v / l[i*n + i];
        }
    }
    rung.solved = backend.upload(inverse);
    rung.solvedScale = rung.scale;
}
// The bound on the eigenvalues of the rung's system over its diagonal (rung.inverse holds its inverse): power
// iterations, from the last estimate when there is one, else from what `noise` puts in rung.mode.
template<class B, class R, class N> void boundEigenvalues(B& backend, R& rung, const N& noise)
{
    if (!rung.warm) noise();
    double largest = 0, norm = std::sqrt(backend.sum(rung.free, rung.on(Dot{rung.mode.data(), rung.mode.data()})));
    for (int iteration = 0; iteration < (rung.warm ? 5 : 20) && norm > 0; ++iteration) {
        applyRung(backend, rung, rung.mode.data(), rung.applied.data(), true);
        const double next = std::sqrt(backend.sum(rung.free, rung.on(ScaledSquare{rung.applied.data(), rung.inverse.data()})));
        largest = next / norm;
        if (!(next > 0)) break;
        backend.each(rung.free, rung.on(Scaled{rung.applied.data(), rung.inverse.data(), 1 / next, rung.mode.data()}));
        norm = 1;
    }
    rung.warm = true;
    if (!(largest > 0)) throw std::runtime_error("a winding field level has no system");
    rung.largest = 1.2 * largest;
}
// The rung's right-hand side without the barrier into b, the inverse of its diagonal, and the
// bound on its eigenvalues over the diagonal.
template<class B> void prepareRung(B& backend, Rung<B>& rung, double* b, bool own = false)
{
    backend.each(rung.free, rung.on(NodeSetup{rung.near(), rung.bend, rung.walls(), b, rung.inverse.data(), own}));
    backend.each(rung.touched, TouchedSetup<>{rung.mark.data(), rung.touchedNode.data(), rung.touchedStart.data(), rung.entrySlot.data(),
                                            rung.cellMatrix.data(), rung.cellRight.data(), b, rung.inverse.data()});
    if (backend.sum(rung.free, rung.on(Invert{rung.inverse.data()})) > 0) throw std::runtime_error("a winding field node has no equation");
    boundEigenvalues(backend, rung, [&] { backend.each(rung.free, rung.on(Noise{rung.state->places(), rung.mode.data()})); });
}
// Chebyshev sweeps on the rung's system for its rhs, over the eigenvalues from `fraction` of the
// largest up: a fixed polynomial of the system, so conjugate gradients can use it.
template<class B, class R> void sweepRung(B& backend, R& rung, int sweeps, double fraction, bool fromZero)
{
    const double high = rung.largest, low = fraction * high, theta = .5 * (high + low), delta = .5 * (high - low), sigma = theta / delta;
    double rho = 1 / sigma;
    for (int k = 0; k < sweeps; ++k) {
        const bool zero = fromZero && !k;
        if (!zero) applyRung(backend, rung, rung.sol.data(), rung.applied.data(), true);
        double keep = 0, gain = 1 / theta;
        if (k) { const double next = 1 / (2 * sigma - rho); keep = next * rho; gain = 2 * next / delta; rho = next; }
        backend.each(rung.free, rung.on(Chebyshev{rung.rhs.data(), zero ? nullptr : rung.applied.data(), rung.inverse.data(), keep, gain,
                                                  rung.dir.data(), rung.sol.data()}));
    }
}
// z = Chebyshev sweeps (as sweepRung, from zero) on the rung's system for r, in single precision: every sweep
// after the first is one pass over the cells with rows and one over the solved nodes.
template<class B> void smoothRung(B& backend, Rung<B>& rung, int sweeps, double fraction, const double* r, double* z)
{
    const double high = rung.largest, low = fraction * high, theta = .5 * (high + low), delta = .5 * (high - low), sigma = theta / delta;
    double rho = 1 / sigma;
    float* in = rung.solA.data();
    float* out = rung.solB.data();
    backend.each(rung.free, rung.on(SmoothStart{r, rung.inverse32.data(), float(1 / theta), rung.rhs32.data(), rung.dir32.data(), in, sweeps == 1 ? z : nullptr}));
    for (int k = 1; k < sweeps; ++k) {
        const double next = 1 / (2 * sigma - rho), keep = next * rho, gain = 2 * next / delta;
        rho = next;
        backend.each(rung.cells, CellsForward<float>{in, rung.cellNode.data(), rung.cellMatrix32.data(), rung.cellValue32.data()});
        if (rung.bend.has) {
            Bending unit = rung.bend;
            unit.weight = 1;
            backend.each(rung.rimmed, Listed<Curve<float>>{rung.rim.data(), Curve<float>{rung.near(), rung.flags.data(), in, unit, rung.curve32.data()}});
            if (rung.wides) {
                backend.each(rung.wides, Listed<Change<float>>{rung.wide.data(), Change<float>{rung.near(), rung.bend.has, in, rung.change32.data()}});
                backend.each(rung.wides, Listed<ChangeLap<float>>{rung.wide.data(), ChangeLap<float>{rung.near(), rung.bend.has, rung.change32.data(), rung.lap32.data()}});
            }
        }
        if (rung.bend.twist) backend.each(rung.state->nodes, TwistSums<float>{rung.near(), rung.bend.twist, in, rung.sums32.data()});
        backend.each(rung.free, rung.on(Smooth{rung.near(), rung.flags.data(), rung.bend, rung.walls(), rung.slot.data(), rung.touchedStart.data(),
                                               rung.entrySlot.data(), rung.cellValue32.data(), rung.rhs32.data(), rung.inverse32.data(),
                                               float(keep), float(gain), in, rung.dir32.data(), out, k + 1 == sweeps ? z : nullptr}));
        std::swap(in, out);
    }
}
// What a rung's sweeps leave (its rhs - applied) gathered to the coarser rung's rhs; the coarser rung's sol added to its sol.
template<class B> void restrictRung(B& backend, Rung<B>& rung, Rung<B>& coarse)
{
    backend.each(coarse.free, coarse.on(Restrict{coarse.lattice, coarse.state->places(), rung.lattice, rung.state->places(), rung.mark.data(),
                                                 rung.share.data(), rung.rhs.data(), rung.applied.data(), coarse.rhs.data()}));
}
template<class B> void prolongRung(B& backend, Rung<B>& rung, Rung<B>& coarse)
{
    backend.each(rung.free, rung.on(ProlongAdd{rung.lattice, rung.state->places(), coarse.lattice, coarse.state->places(), coarse.sol.data(),
                                               rung.share.data(), rung.sol.data()}));
}
// sol of rung `at` = about its system's inverse times its rhs: sweeps, the coarser rung's correction
// of what they leave, sweeps again; the coarsest rung sweeps over all its eigenvalues. Symmetric.
template<class B, class R> void correct(B& backend, std::vector<std::unique_ptr<R>>& ladder, size_t at, bool descend)
{
    auto& rung = *ladder[at];
    if (!at && !rung.plain.empty()) {
        backend.each(rung.free, DenseSolve{rung.solved.data(), rung.list.data(), rung.free, rung.rhs.data(), rung.sol.data()});
        return;
    }
    // The last rung with nodes sweeps over all its eigenvalues.
    const bool top = at + 1 == ladder.size();
    if (!at || !descend || !ladder[at - 1]->free) { sweepRung(backend, rung, at && top ? 8 : 40, at && top ? 1 / 30. : 1 / 2000., true); return; }
    sweepRung(backend, rung, 3, 1 / 8., true);
    auto& coarse = *ladder[at - 1];
    applyRung(backend, rung, rung.sol.data(), rung.applied.data(), true);
    restrictRung(backend, rung, coarse);
    correct(backend, ladder, at - 1, descend);
    prolongRung(backend, rung, coarse);
    sweepRung(backend, rung, 3, 1 / 8., false);
}

// A rung solved on the host, for another backend.
template<class B> std::unique_ptr<Rung<B>> uploadRung(B& backend, const Rung<HostBackend>& from)
{
    auto to = std::make_unique<Rung<B>>();
    to->lattice = from.lattice; to->free = from.free; to->cells = from.cells; to->touched = from.touched;
    to->bend = from.bend; to->layer = backend.upload(from.layer); to->bend.layer = from.bend.layer ? to->layer.data() : nullptr;
    to->bend.has = nullptr; to->bend.wide = nullptr; to->bend.wide32 = nullptr; to->bend.change = 0;
    to->bend.curve = nullptr; to->bend.curve32 = nullptr; to->bend.diagonal = nullptr; to->bend.lap = nullptr; to->bend.lap32 = nullptr;
    to->straight = backend.upload(from.straight); to->bend.straight = from.bend.straight ? to->straight.data() : nullptr;
    to->twist = backend.upload(from.twist); to->bend.twist = from.bend.twist ? to->twist.data() : nullptr;
    to->sums = backend.upload(from.sums); to->sums32 = backend.upload(from.sums32); to->bend.sums = to->sums.data(); to->bend.sums32 = to->sums32.data();
    to->heights = backend.upload(from.heights); to->lattice.heights = from.lattice.heights ? to->heights.data() : nullptr; to->weight = from.weight; to->scale = from.scale; to->largest = from.largest; to->warm = from.warm;
    to->state = std::make_unique<LevelState<B>>();
    to->state->lattice = to->lattice; to->state->nodes = from.state->nodes; to->state->x = backend.upload(from.state->x);
    std::copy(from.state->blocks, from.state->blocks + 3, to->state->blocks);
    to->state->spot = backend.upload(from.state->spot); to->state->block = backend.upload(from.state->block);
    to->state->slot = backend.upload(from.state->slot); to->state->beside = backend.upload(from.state->beside);
    to->flags = backend.upload(from.flags); to->mark = backend.upload(from.mark);
    to->list = backend.upload(from.list); to->up = backend.upload(from.up); to->cellNode = backend.upload(from.cellNode);
    to->touchedNode = backend.upload(from.touchedNode); to->touchedStart = backend.upload(from.touchedStart); to->entrySlot = backend.upload(from.entrySlot);
    to->share = backend.upload(from.share); to->toward = backend.upload(from.toward); to->wall = backend.upload(from.wall);
    to->from = backend.upload(from.from); to->floor = backend.upload(from.floor); to->cellMatrix = backend.upload(from.cellMatrix);
    to->cellRight = backend.upload(from.cellRight); to->cellValue = backend.upload(from.cellValue); to->inverse = backend.upload(from.inverse);
    to->plain = from.plain; to->walled = from.walled;
    to->rhs = backend.upload(from.rhs); to->sol = backend.upload(from.sol); to->applied = backend.upload(from.applied); to->dir = backend.upload(from.dir); to->mode = backend.upload(from.mode);
    return to;
}

// Preconditioned conjugate gradients for `step` on the `count` entries that `on` lists: `r` holds the right-hand
// side and is left as the residual, `step` starts at zero, `precondition` sets `z` from `r`, `apply(in, to)` is the
// system. `tell(iteration, residual)` hears of every iteration. Not started when the right-hand side is zero.
struct ConjugateOutcome { int iterations = 0; double residual = 0; bool started = false; };
template<class B, class On, class Apply, class Precondition, class Tell>
ConjugateOutcome conjugateGradients(B& backend, int64_t count, const On& on, const Apply& apply, const Precondition& precondition,
                                    double* r, const double* z, double* p, double* ap, double* step, int iterations, double tolerance,
                                    const Tell& tell)
{
    ConjugateOutcome out;
    backend.each(count, on(Fill{step, 0.}));
    precondition();
    backend.each(count, on(Copy{z, p}));
    double rz = backend.sum(count, on(Dot{r, z}));
    const double scale = rz;
    if (!(scale > 0)) return out;
    out.started = true;
    for (; out.iterations < iterations && rz > tolerance * tolerance * scale; ++out.iterations) {
        apply(p, ap);
        const double pap = backend.sum(count, on(Dot{p, ap}));
        if (!(pap > 0)) throw std::runtime_error("the winding field system is not positive definite");
        const double alpha = rz / pap;
        backend.each(count, on(Combine{step, alpha, p, step}));
        backend.each(count, on(Combine{r, -alpha, ap, r}));
        precondition();
        const double next = backend.sum(count, on(Dot{r, z}));
        backend.each(count, on(Combine{z, next / rz, p, p}));
        rz = next;
        tell(out.iterations + 1, std::sqrt(std::fabs(rz) / scale));
    }
    out.residual = std::sqrt(std::fabs(rz) / scale);
    return out;
}

// Levels solved as one system (SolveOptions::joint). Every level has all its nodes in its system; a node is either
// one with a value of its own (`own`; the coarsest level: all) or of the level's rim, where the field is the coarser
// level's between its nodes. The unknowns are the own values of all levels, the energy is the sum of the levels', each
// of its whole field but for a rim's own terms: of a level's curvature, its change and its limits, those that reach
// no node with its own value are left out (between coarse nodes the field has no curvature but at the coarse cells'
// faces, which is the coarser level's to weigh). So a rim moves with the coarser level's unknowns in the same Newton
// step, and where only coarse nodes are the field has only their freedom. What a level gives the joint steps:
template<class B> struct Joined {
    Rung<B>* rung = nullptr;
    double *x = nullptr, *r = nullptr, *g = nullptr, *p = nullptr, *ap = nullptr, *step = nullptr, *d = nullptr, *q = nullptr, *u = nullptr, *t = nullptr;
    const double* own = nullptr;
    std::function<void()> prepare;        // r = what a step has to solve, of the level's own energy, on all its nodes
    std::function<void()> precondition;   // rung->sol = about the level's system's inverse times r
    std::function<void(const double*)> reguide;  // of a step: GuideForStep (the barrier's slope stays that of the guides before)
    std::function<void()> rebound;        // the bound on the system's eigenvalues, which the smoother needs, anew from noise
    std::function<void(const double*, double*, bool)> apply;
    std::function<double(const double*)> push, limit;        // of a step: the barrier's slope along it, how far the nearest limit is
    // Of a step: the share of it every node takes, with a scratch column and the nodes' room: from the nodes' own
    // limits (`start`), or those spread (SpreadScale).
    std::function<void(const double*, double*, double*, double*, bool)> shares;
    std::function<double(const double*, double)> change;     // what the barrier and the double bending change over a length of it
    std::function<void(double*, double*)> hold;              // the step of a node held to its guide's neighbours' (Held), with a scratch column
};

// The levels [first, end) of `inputs` (coarsest first), on top of the `ladder` of the levels before
// them, which they are added to. Returns the winding number at the nodes of the last level of
// `inputs` when that is among them.
template<class B>
std::vector<double> solveLevels(B& backend, const std::vector<LevelInput>& inputs, size_t first, size_t end, const SolveOptions& options,
                                std::vector<LevelOutcome>& outcomes, std::vector<std::unique_ptr<Rung<B>>>& ladder)
{
    std::vector<double> values;
    using Clock = std::chrono::steady_clock;
    const auto since = [](Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); };
    const auto began = Clock::now();
    auto told = began;
    std::vector<Joined<B>*> joined;
    struct { int rounds = 0, iterations = 0; bool converged = false; double left = 0, residual = 0; } joint;
    // The Newton steps of the joined levels.
    const auto solveJoined = [&] {
        const size_t count = joined.size();
        std::vector<double*> X, R, G, P, AP, STEP, D, Q, U, T;
        for (auto* j : joined) { X.push_back(j->x); R.push_back(j->r); G.push_back(j->g); P.push_back(j->p); AP.push_back(j->ap); STEP.push_back(j->step);
                                 D.push_back(j->d); Q.push_back(j->q); U.push_back(j->u); T.push_back(j->t); }
        const auto dot = [&](const std::vector<double*>& a, const std::vector<double*>& b) {
            double total = 0;
            for (size_t l = 0; l < count; ++l) total += backend.sum(joined[l]->rung->free, joined[l]->rung->on(Dot{a[l], b[l]}));
            return total;
        };
        // to = the levels' fields of the unknowns `from`: a level's own values and the coarser level's field between its nodes.
        const auto spread = [&](const std::vector<double*>& from, const std::vector<double*>& to) {
            for (size_t l = 0; l < count; ++l) {
                auto& rung = *joined[l]->rung;
                backend.each(rung.free, rung.on(Multiply{joined[l]->own, from[l], to[l]}));
                if (!l) continue;
                auto& coarse = *joined[l - 1]->rung;
                backend.each(rung.free, rung.on(Fill{T[l], 0.}));
                backend.each(rung.free, rung.on(ProlongAdd{rung.lattice, rung.state->places(), coarse.lattice, coarse.state->places(), to[l - 1], rung.share.data(), T[l]}));
                backend.each(rung.free, rung.on(Rimmed{joined[l]->own, T[l], to[l]}));
            }
        };
        // The transpose: to = `from` of the levels' nodes gathered to the unknowns (a rim's to the coarser level's nodes).
        const auto gather = [&](const std::vector<double*>& from, const std::vector<double*>& to) {
            for (size_t l = count; l-- > 0;) {
                auto& rung = *joined[l]->rung;
                if (l + 1 < count) {
                    auto& fine = *joined[l + 1]->rung;
                    backend.each(rung.free, rung.on(Restrict{rung.lattice, rung.state->places(), fine.lattice, fine.state->places(), fine.mark.data(),
                                                             fine.share.data(), T[l + 1], to[l + 1], T[l]}));
                    backend.each(rung.free, rung.on(Combine{T[l], 1., from[l], T[l]}));
                } else backend.each(rung.free, rung.on(Copy{from[l], T[l]}));
                backend.each(rung.free, rung.on(Multiply{joined[l]->own, T[l], to[l]}));
            }
        };
        const auto precondition = [&] {
            for (auto* j : joined) { j->precondition(); backend.each(j->rung->free, j->rung->on(Multiply{j->own, j->rung->sol.data(), j->rung->sol.data()})); }
        };
        std::vector<double*> Z;
        for (auto* j : joined) Z.push_back(j->rung->sol.data());
        // A level's rim is the coarser level's field between its nodes, and nothing else: set anew from it after every
        // step and before whatever reads the level's field, so nothing a rim node was given otherwise stays.
        const auto rims = [&](size_t l) {
            if (!l) return;
            auto& rung = *joined[l]->rung;
            auto& coarse = *joined[l - 1]->rung;
            backend.each(rung.free, rung.on(Fill{T[l], 0.}));
            backend.each(rung.free, rung.on(ProlongAdd{rung.lattice, rung.state->places(), coarse.lattice, coarse.state->places(), X[l - 1], rung.share.data(), T[l]}));
            backend.each(rung.free, rung.on(RimTakes{joined[l]->own, T[l], X[l]}));
        };
        double reference = 0;
        double tolerance = options.tolerance;  // tenfold tighter after a step that lowers nothing, which is then solved again
        int stuck = 0;  // steps in a row without length
        for (; joint.rounds < options.rounds; ++joint.rounds) {
            for (size_t l = 0; l < count; ++l) { rims(l); joined[l]->prepare(); }
            for (size_t l = count; l-- > 1;) {
                auto& rung = *joined[l - 1]->rung;
                auto& fine = *joined[l]->rung;
                backend.each(rung.free, rung.on(RimDiagonal{rung.lattice, rung.state->places(), fine.lattice, fine.state->places(), joined[l]->own,
                                                            fine.inverse.data(), rung.inverse.data()}));
                backend.each(rung.free, rung.on(Single{rung.inverse.data(), rung.inverse32.data()}));
            }
            gather(R, R);
            for (size_t l = 0; l < count; ++l) backend.each(joined[l]->rung->free, joined[l]->rung->on(Copy{R[l], G[l]}));
            // Conjugate gradients on the unknowns of all levels. The smoother is a polynomial that is positive up to the
            // bound on the eigenvalues, and a bound kept from the step before misses nodes a long step has brought close
            // to their limits: where the smoother is not positive the bounds are found anew and the step solved again.
            double rz = 0, scale = 0;
            int iterations = 0;
            for (bool again = false;; again = true) {
                for (size_t l = 0; l < count; ++l) {
                    auto& rung = *joined[l]->rung;
                    backend.each(rung.free, rung.on(Copy{G[l], R[l]}));
                    backend.each(rung.free, rung.on(Fill{D[l], 0.}));
                }
                    precondition();
                rz = scale = dot(R, Z);
                bool positive = rz >= 0;
                if (rz > 0) {
                    for (size_t l = 0; l < count; ++l) backend.each(joined[l]->rung->free, joined[l]->rung->on(Copy{Z[l], P[l]}));
                    // Ended too where the system bends down along the direction, or the residual has left its least
                    // behind or has not come below it for 30 iterations: every iterate up to there lowers the quadratic.
                    double best = rz;
                    int since = 0;
                    for (iterations = 0; iterations < options.iterations && std::sqrt(rz / scale) > tolerance && rz <= 4 * best && since < 30; ++iterations) {
                        since = rz < best ? 0 : since + 1;
                        best = std::min(best, rz);
                        spread(P, U);
                        for (size_t l = 0; l < count; ++l) joined[l]->apply(U[l], AP[l], true);
                        gather(AP, Q);
                        const double pq = dot(P, Q);
                        if (!(pq > 0)) break;
                        const double alpha = rz / pq;
                        for (size_t l = 0; l < count; ++l) {
                            auto& rung = *joined[l]->rung;
                            backend.each(rung.free, rung.on(Combine{D[l], alpha, P[l], D[l]}));
                            backend.each(rung.free, rung.on(Combine{R[l], -alpha, Q[l], R[l]}));
                        }
                        precondition();
                        const double next = dot(R, Z);
                        if (!(next > 0)) { positive = next == 0; break; }
                        for (size_t l = 0; l < count; ++l) backend.each(joined[l]->rung->free, joined[l]->rung->on(Combine{Z[l], next / rz, P[l], P[l]}));
                        rz = next;
                    }
                }
                if (positive || again) break;
                for (auto* j : joined) j->rebound();
            }
            if (scale == 0) { joint.converged = true; break; }
            if (!(scale > 0)) throw std::runtime_error("the joint winding field levels' smoother is not positive (r.z " + std::to_string(scale) + ")");
            joint.iterations += iterations; joint.residual = std::sqrt(std::fabs(rz) / scale);
            // The step of every level's field, and how far along it: as a level alone does.
            spread(D, STEP);
            const double whole = dot(G, D);
            if (!(whole > 0)) { joint.converged = true; break; }
            if (!joint.rounds) reference = whole;
            joint.left = whole / reference;
            for (size_t l = 0; l < count; ++l) joined[l]->reguide(STEP[l]);
            // Shortened where a limit is near: every unknown takes its share of the step (the rims follow), and the
            // step that makes is then searched along as any other. Should it not lead down, the whole one is.
            double shortened = 0, unknowns = 0;
            // (Nothing to spread where no node's own limit is near: every share is whole.)
            double held = 0;
            for (size_t l = 0; l < count; ++l) {
                joined[l]->shares(STEP[l], Q[l], U[l], AP[l], true);
                backend.each(joined[l]->rung->free, joined[l]->rung->on(Fill{U[l], 1.}));
                held += backend.sum(joined[l]->rung->free, joined[l]->rung->on(Apart{Q[l], U[l]}));
            }
            if (held > 0) for (size_t l = 0; l < count; ++l) joined[l]->shares(STEP[l], Q[l], U[l], AP[l], false);
            for (int pass = 0; pass < 2 && held > 0; ++pass) {
                for (size_t l = count; l-- > 1;) {
                    auto& rung = *joined[l - 1]->rung;
                    auto& fine = *joined[l]->rung;
                    backend.each(rung.free, rung.on(ShareFromFiner{rung.lattice, rung.state->places(), fine.lattice, fine.state->places(), joined[l]->own, Q[l], Q[l - 1]}));
                    joined[l - 1]->shares(STEP[l - 1], Q[l - 1], U[l - 1], AP[l - 1], false);
                }
                for (size_t l = 1; l < count; ++l) {
                    auto& rung = *joined[l]->rung;
                    auto& coarse = *joined[l - 1]->rung;
                    backend.each(rung.free, rung.on(Fill{T[l], 0.}));
                    backend.each(rung.free, rung.on(ProlongAdd{rung.lattice, rung.state->places(), coarse.lattice, coarse.state->places(), Q[l - 1], rung.share.data(), T[l]}));
                    backend.each(rung.free, rung.on(RimTakes{joined[l]->own, T[l], Q[l]}));
                    joined[l]->shares(STEP[l], Q[l], U[l], AP[l], false);
                }
            }
            for (size_t l = 0; l < count; ++l) {
                auto& rung = *joined[l]->rung;
                backend.each(rung.free, rung.on(Multiply{joined[l]->own, Q[l], Q[l]}));
                shortened += backend.sum(rung.free, rung.on(Dot{Q[l], joined[l]->own})); unknowns += backend.sum(rung.free, rung.on(Value{joined[l]->own}));
                backend.each(rung.free, rung.on(Multiply{Q[l], D[l], U[l]}));
            }
            double descent = dot(G, U);
            if (descent > 0) { for (size_t l = 0; l < count; ++l) backend.each(joined[l]->rung->free, joined[l]->rung->on(Copy{U[l], D[l]})); spread(D, STEP); }
            else { descent = whole; shortened = unknowns; }
            // The held steps are the unknowns' step from here on, and what it lowers is theirs.
            // (Where a node's pairs leave it no step between them the held steps may reach a limit sooner than the steps
            // as they were: those are then kept.)
            for (size_t l = 1; l < count; ++l) {
                auto& rung = *joined[l]->rung;
                const double before = joined[l]->limit(STEP[l]);
                backend.each(rung.free, rung.on(Copy{STEP[l], U[l]}));
                joined[l]->hold(STEP[l], T[l]);
                if (joined[l]->limit(STEP[l]) < std::min(before, 2.)) backend.each(rung.free, rung.on(Copy{U[l], STEP[l]}));
                backend.each(rung.free, rung.on(Owned{joined[l]->own, STEP[l], D[l]}));
            }
            descent = dot(G, D);
            double push = 0, curvature = 0, nearest = 1e300;
            std::string limits;
            for (size_t l = 0; l < count; ++l) {
                push += joined[l]->push(STEP[l]);
                joined[l]->apply(STEP[l], AP[l], false);
                const double here = joined[l]->limit(STEP[l]);
                limits += " " + std::to_string(here);
                nearest = std::min(nearest, here);
            }
            curvature = dot(STEP, AP);
            double length = std::min(1., .95 * nearest);
            int halvings = 0;
            for (; halvings < 40; ++halvings, length *= .5) {
                double change = -length * (descent - push) + .5 * length * length * curvature;
                for (size_t l = 0; l < count; ++l) change += joined[l]->change(STEP[l], length);
                if (change <= -1e-4 * length * descent) break;
            }
            if (halvings == 40) {
                if (joint.left <= 10 * options.settle) { joint.converged = true; break; }
                if (tolerance < 1e-3 * options.tolerance) break;
                tolerance *= .1;
                continue;
            }
            tolerance = options.tolerance;
            // A fine node at its limit to a rim node leaves the steps no length: the rim node goes with the coarser
            // level's step whatever share of its own the node takes, each step takes most of the room that is left and
            // the node's margin is then set anew within it, so the room and the steps' length go to nothing step by
            // step. After three steps of under a hundredth the levels stay as they are: solved when no more than a
            // twentieth of the first step's descent is left, failed otherwise.
            stuck = length < 1e-2 ? stuck + 1 : 0;
            if (stuck == 3) {
                joint.converged = joint.left <= .05;
                if (options.progress) options.progress("winding field: the joint levels' steps have no length left (a node at its limit), ended after Newton step " + std::to_string(joint.rounds + 1) + " with " + std::to_string(joint.left) + " of the first left to lower");
                break;
            }
            for (size_t l = 0; l < count; ++l) backend.each(joined[l]->rung->free, joined[l]->rung->on(Combine{X[l], length, STEP[l], X[l]}));
            for (size_t l = 0; l < count; ++l) rims(l);
            const bool settled = whole <= options.settle * reference;
            if (options.progress) options.progress("winding field " + std::to_string(int64_t(since(began))) + " s: " + std::to_string(count) + " joint levels, Newton step " +
                std::to_string(joint.rounds + 1) + ": " + std::to_string(iterations) + " iterations, residual " + std::to_string(joint.residual) + ", step length " +
                std::to_string(length) + " (nearest limit per level" + limits + ", " + std::to_string(halvings) + " halvings, mean share of the step " + std::to_string(shortened / unknowns) + "), could lower " + std::to_string(joint.left) + " of the first");
            if (settled) { ++joint.rounds; joint.converged = true; break; }
        }
    };
    std::function<void(size_t)> solveLevel = [&](size_t level) {
        const auto& in = inputs[level];
        const size_t place = outcomes.size();
        outcomes.emplace_back();
        const auto started = Clock::now();
        const int64_t nodes = in.nodes, slots = nodes + 1, rows = int64_t(in.rowWeight.size());  // slots: the nodes and `none`
        const double cell = in.lattice.cell, edge = cell / options.spacing;
        const LevelState<B>* coarse = ladder.empty() ? nullptr : ladder.back()->state.get();
        ladder.push_back(std::make_unique<Rung<B>>());
        auto& rung = *ladder.back();
        rung.lattice = in.lattice;
        rung.cells = int64_t(in.cellNode.size()) / corners; rung.touched = int64_t(in.touchedNode.size());
        // One second difference: cell volume (cell/spacing)^3 times the squared curvature (spacing/cell)^4 of a unit one.
        // Graded layers are `flat` as far apart at the centre as the nodes along X and Y: the cells are that much
        // smaller there, and a second difference along Z is that much squared smaller for the same curvature.
        rung.bend = Bending{options.bend / edge, {options.stiff[0], options.stiff[1], options.stiff[2]}};
        if (!in.heights.empty()) {
            // The curvature per height with layers at uneven heights.
            const int64_t layers = in.lattice.shape[2];
            std::vector<double> table(size_t(layerNumbers * layers));
            for (int64_t k = 0; k < layers; ++k) {
                const double here = in.lattice.height(k);
                double up = k + 1 < layers ? in.lattice.height(k + 1) - here : here - in.lattice.height(k - 1);
                double down = k > 0 ? here - in.lattice.height(k - 1) : up;
                const double scale = std::sqrt(cell * cell * cell * .5 * (up + down));
                double* row = table.data() + layerNumbers * k;
                row[0] = .5 * (up + down) / cell;
                row[1] = scale * 2 / (down * (up + down)); row[3] = scale * 2 / (up * (up + down)); row[2] = -(row[1] + row[3]);
                row[4] = cell / up;
            }
            rung.layer = backend.upload(table);
            rung.bend.layer = rung.layer.data();
        }
        const int64_t span = options.straight > 0 ? int64_t(std::floor(options.span / cell)) : 0;
        if (span > 0) {
            if (options.coarse || !in.heights.empty()) throw std::invalid_argument("the winding field's straight direction goes with neither graded layers nor the coarse correction");
            rung.straight = backend.template array<float>(2 * slots);
            backend.each(2 * slots, Unstraight{rung.straight.data()});
            rung.bend.straight = rung.straight.data(); rung.bend.reach = span; rung.bend.along = std::sqrt(options.straight) / double(span * span);
        }
        if (options.twist > 0) {
            if (!in.heights.empty()) throw std::invalid_argument("the winding field's double bending does not go with graded layers");
            rung.twist = backend.template array<float>(twistNumbers * slots);
            backend.each(twistNumbers * slots, Unstraight{rung.twist.data()});
            // One node: the cell's volume times the squared product of two curvatures of unit second differences.
            rung.sums = backend.template array<double>(slots); rung.sums32 = backend.template array<float>(slots);
            rung.bend.sums = rung.sums.data(); rung.bend.sums32 = rung.sums32.data();
            rung.bend.twist = rung.twist.data(); rung.bend.twisted = options.twistLesser > 0 ? options.twist / edge : options.twist / (edge * edge * edge * edge * edge);
        }
        // The least rise is per height at the centre.
        const double flat = in.lattice.flat;
        rung.state = std::make_unique<LevelState<B>>();
        rung.heights = backend.upload(in.heights);
        rung.lattice.heights = in.heights.empty() ? nullptr : rung.heights.data();
        rung.state->lattice = rung.lattice;
        rung.state->nodes = nodes;
        std::copy(in.blocks, in.blocks + 3, rung.state->blocks);
        rung.state->spot = backend.upload(in.spot); rung.state->block = backend.upload(in.block); rung.state->slot = backend.upload(in.slot);
        rung.state->beside = backend.template array<Index>(nearby * slots);
        backend.each(slots, Beside{rung.state->places(), rung.state->beside.data()});
        rung.state->x = backend.template array<double>(slots);
        rung.cellNode = backend.upload(in.cellNode); rung.touchedNode = backend.upload(in.touchedNode);
        rung.touchedStart = backend.upload(in.touchedStart); rung.entrySlot = backend.upload(in.entrySlot);
        rung.share = backend.template array<double>(slots);
        const Net near = rung.near();
        // Over the nodes.
        const int64_t actives = nodes;
        const auto all = [&](auto f) { return f; };
        const auto& cellNode = rung.cellNode;
        auto& x = rung.state->x;
        const auto rowCell = backend.upload(in.rowCell), cellStart = backend.upload(in.cellStart), cellRow = backend.upload(in.cellRow),
                   cellSplit = backend.upload(in.cellSplit);
        const auto rowCoefficient = backend.upload(in.rowCoefficient), rowWeight = backend.upload(in.rowWeight),
                   rowLow = backend.upload(in.rowLow), rowHigh = backend.upload(in.rowHigh);
        if (coarse) {
            if (backend.sum(actives, all(Prolong{rung.lattice, rung.state->places(), coarse->lattice, coarse->places(), coarse->x.data(), x.data(), rung.share.data()})) > 0)
                throw std::runtime_error("a winding field node has no node of the coarser level around it");
            if (options.joint) { const auto given = backend.upload(in.start), owned = backend.upload(in.own); backend.each(actives, all(Owned{owned.data(), given.data(), x.data()})); }
        } else {
            // One winding per spacing along the one direction, at the height the rows ask for.
            if (in.start.empty()) backend.each(actives, all(Ramp{rung.lattice, rung.state->places(), {in.direction[0], in.direction[1], in.direction[2]}, 1 / options.spacing, x.data()}));
            else { const auto given = backend.upload(in.start); backend.each(actives, all(Copy{given.data(), x.data()})); }
            double share = 0;
            for (int64_t r = 0; r < rows; ++r) {
                double sum = 0;
                for (int c = 0; c < corners; ++c) sum += in.rowCoefficient[size_t(r*corners + c)];
                share += in.rowWeight[size_t(r)] * sum * sum;
            }
            if (!(share > 0)) throw std::runtime_error("the winding field has no sample");
            backend.each(actives, all(Shift{x.data(), backend.sum(rows, RowLift{x.data(), rowCell.data(), cellNode.data(), rowCoefficient.data(),
                                                                                  rowWeight.data(), rowLow.data(), rowHigh.data()}) / share}));
        }
        // (With joint levels: which nodes have their own value.)
        auto own = backend.upload(in.own);
        // Nodes that rise along no line at the start made to rise along one (pass after pass: of stuck neighbours one is
        // set at a time, and a change may stick a neighbour).
        {
            auto fixed = backend.template array<double>(slots);
            for (int pass = 0; pass < 64; ++pass) {
                if (!(backend.sum(actives, all(Unstick{near, x.data(), options.joint ? own.data() : nullptr, options.rising, fixed.data()})) > 0)) break;
                backend.each(actives, all(Copy{fixed.data(), x.data()}));
            }
        }
        // The guide and margin of every node, from the start.
        LevelOutcome outcome;
        rung.up = backend.template array<Index>(slots);
        auto margin = backend.template array<double>(slots);
        const double stuck = backend.sum(actives, all(Guide{near, x.data(), options.least * cell * flat, rung.up.data(), margin.data(), options.rising}));
        if (stuck > 0 && options.progress)
            options.progress("winding field: " + std::to_string(int64_t(stuck)) + " of the " + std::to_string(actives) + " nodes of the " + std::to_string(cell) +
                             "-voxel level rise along no line at the start: they have no guide");
        outcome.narrow = int64_t(backend.sum(actives, all(Narrow{rung.up.data(), margin.data(), options.least * cell * flat})));
        const Guard guard{near, rung.up.data(), margin.data()};
        // The solved nodes, in order.
        rung.mark = backend.template array<Index>(slots);
        if (in.solve.empty()) outcome.solved = int64_t(backend.sum(actives, all(Focus{x.data(), near, rung.lattice, options.least * flat, options.focus * cell, rung.mark.data()})));
        else { const auto given = backend.upload(in.solve); outcome.solved = int64_t(backend.sum(actives, all(Given{given.data(), rung.mark.data()}))); }
        backend.select(nodes, rung.mark, outcome.solved, rung.list);
        const int64_t free = rung.free = outcome.solved;
        // The limits a step can change are those of the solved nodes and their neighbours; the others stay as they start.
        // With joint levels: of the nodes with their own value and their neighbours (Joined).
        auto reach = backend.template array<Index>(slots);
        if (options.joint) {
            const auto owned = backend.upload(in.own);
            backend.each(actives, all(Owns{owned.data(), reach.data()}));
        } else backend.each(actives, all(CopyIndex{rung.mark.data(), reach.data()}));
        auto& rim = rung.rim;
        int64_t& rimmed = rung.rimmed;
        {
            auto rimMark = backend.template array<Index>(slots);
            rimmed = int64_t(backend.sum(actives, all(RimMark{near, reach.data(), rimMark.data()})));
            backend.select(nodes, rimMark, rimmed, rim);
        }
        // The nodes whose limits act: those. With joint levels only the nodes with their own value: a rim's are the coarser level's.
        typename B::template Array<Index> guarded;
        int64_t walled = rimmed;
        if (options.joint) {
            const auto owned = backend.upload(in.own);
            walled = int64_t(backend.sum(actives, all(Value{owned.data()})));
            backend.select(nodes, reach, walled, guarded);
        }
        const Index* const guards = options.joint ? guarded.data() : rim.data();
        const auto around = [&](auto f) { return Listed<decltype(f)>{guards, f}; };
        // The coarser levels correct this one's system: each on the nodes whose correction stays within the solved
        // nodes of the level above it.
        for (size_t below = ladder.size() - 1; options.coarse && below-- > 0;) {
            auto& other = *ladder[below];
            const auto& above = *ladder[below + 1];
            backend.each(other.free, other.on(Fill{other.sol.data(), 0.}));
            const int64_t kept = int64_t(backend.sum(other.free, other.on(Nest{other.lattice, other.state->places(), above.lattice, above.state->places(),
                                                                                above.mark.data(), other.mark.data()})));
            if (kept) backend.select(other.state->nodes, other.mark, kept, other.list);
            if (options.progress) options.progress("winding field: " + std::to_string(int64_t(other.lattice.cell)) + "-voxel level corrects on " +
                std::to_string(kept) + " of " + std::to_string(other.free) + " nodes");
            other.free = kept; other.prepared = -1; other.warm = false; other.plain.clear();
        }
        const auto on = [&](auto f) { return rung.on(f); };
        auto nowWeight = backend.template array<double>(rows), target = backend.template array<double>(rows);
        rung.cellRight = backend.template array<double>(rung.cells * corners);
        rung.cellMatrix = backend.template array<double>(rung.cells * corners * corners);
        rung.cellValue = backend.template array<double>(rung.cells * corners);
        // The rows with one wanted value pull the same at every step: their part of the cells, once.
        auto fixedMatrix = backend.template array<double>(rung.cells * corners * corners), fixedRight = backend.template array<double>(rung.cells * corners);
        backend.each(rung.cells, CellSetup{cellStart.data(), cellSplit.data(), cellRow.data(), rowCoefficient.data(), rowWeight.data(), rowLow.data(),
                                           nullptr, nullptr, fixedMatrix.data(), fixedRight.data()});
        rung.flags = backend.template array<uint8_t>(slots);
        rung.slot = backend.template array<Index>(slots);
        backend.each(actives, all(Interior{near, rung.flags.data()}));
        backend.each(rung.touched, TouchMark{rung.touchedNode.data(), rung.flags.data(), rung.slot.data()});
        if (options.change > 0) {
            if (options.coarse || !in.heights.empty()) throw std::invalid_argument("the change of the winding field's curvature goes with neither graded layers nor the coarse correction");
            rung.has = backend.template array<uint8_t>(slots);
            backend.each(slots, ClearBytes{rung.has.data()});
            backend.each(actives, all(ChangeHas{near, rung.has.data()}));
            backend.each(actives, all(Deep{near, rung.flags.data()}));
            // The differences themselves only around the solved nodes that are not deep.
            {
                auto wideMark = backend.template array<Index>(slots);
                rung.wides = int64_t(backend.sum(actives, all(ShallowNear{near, reach.data(), rung.flags.data(), wideMark.data()})));
                backend.select(nodes, wideMark, rung.wides, rung.wide);
            }
            rung.change = backend.template array<double>(kinds * slots); rung.change32 = backend.template array<float>(kinds * slots);
            rung.lap = backend.template array<double>(kinds * slots); rung.lap32 = backend.template array<float>(kinds * slots);
            rung.bend.lap = rung.lap.data(); rung.bend.lap32 = rung.lap32.data();
            rung.curve = backend.template array<double>(slots); rung.curve32 = backend.template array<float>(slots);
            rung.changeDiagonal = backend.template array<double>(slots);
            if (options.joint) {
                // The nodes beyond the lists have rows too: of no curvature and no change of their own.
                for (auto* column : {&rung.change, &rung.lap}) backend.each(kinds * slots, Zero<double>{column->data()});
                for (auto* column : {&rung.change32, &rung.lap32}) backend.each(kinds * slots, Zero<float>{column->data()});
                backend.each(slots, Zero<double>{rung.curve.data()}); backend.each(slots, Zero<float>{rung.curve32.data()});
            }
            // One third difference: cell volume (cell/spacing)^3 times the squared change (spacing/cell)^6 of a unit one.
            rung.bend.change = options.change / (edge * edge * edge);
            rung.bend.has = rung.has.data(); rung.bend.wide = rung.change.data(); rung.bend.wide32 = rung.change32.data();
            rung.bend.curve = rung.curve.data(); rung.bend.curve32 = rung.curve32.data();
            backend.each(free, rung.on(ChangeDiagonal{near, rung.bend, rung.changeDiagonal.data()}));
            rung.bend.diagonal = rung.changeDiagonal.data();
        }
        for (auto* column : {&rung.inverse32, &rung.rhs32, &rung.dir32, &rung.solA, &rung.solB}) *column = backend.template array<float>(slots);
        rung.cellMatrix32 = backend.template array<float>(rung.cells * corners * corners);
        rung.cellValue32 = backend.template array<float>(rung.cells * corners);
        for (auto* column : {&rung.toward, &rung.wall, &rung.from, &rung.floor, &rung.inverse, &rung.rhs, &rung.sol, &rung.applied, &rung.dir, &rung.mode})
            *column = backend.template array<double>(slots);
        if (options.joint) for (auto* column : {&rung.toward, &rung.wall, &rung.from, &rung.floor}) backend.each(slots, Zero<double>{column->data()});
        auto& inverse = rung.inverse;
        // The step and the search direction p are zero on the nodes not solved.
        auto b = backend.template array<double>(slots), r = backend.template array<double>(slots),
             ap = backend.template array<double>(slots), p = backend.template array<double>(slots), step = backend.template array<double>(slots);
        const double* z = rung.sol.data();
        const auto apply = [&](const double* from, double* to, bool barrier) { applyRung(backend, rung, from, to, barrier); };
        // z = about the system's inverse times r, through all the levels so far.
        // Without the coarser levels: sweeps in single precision, but for a first level without a given start,
        // which sweeps over all its eigenvalues.
        const bool single = !options.coarse && (ladder.size() > 1 || !in.start.empty());
        const auto precondition = [&] {
            if (single) { smoothRung(backend, rung, 8, 1 / 30., r.data(), rung.sol.data()); return; }
            backend.each(free, on(Copy{r.data(), rung.rhs.data()}));
            correct(backend, ladder, ladder.size() - 1, options.coarse);
        };
        // The selection above waited for the device, so the start ends here.
        outcome.startSeconds = since(started);
        const auto solving = Clock::now();
        // Newton steps on the rows, the curvature and the barrier, each cut short of the nearest
        // limit, so every limit holds after every step. The barrier's weight falls from step to
        // step: at the end it only acts where a limit is reached.
        double weight = 0, last = 0, reference = 0;
        const auto tell = [&](int iteration, double residual) {
            if (!options.progress || since(told) < 10) return;
            told = Clock::now();
            options.progress("winding field " + std::to_string(int64_t(since(began))) + " s: " + std::to_string(int64_t(cell)) + "-voxel level (" +
                std::to_string(level + 1) + " of " + std::to_string(inputs.size()) + "), " + std::to_string(free) + " nodes, Newton step " +
                std::to_string(outcome.rounds + 1) + " of at most " + std::to_string(options.rounds) + ", iteration " + std::to_string(iteration) +
                " (" + std::to_string(outcome.iterations + iteration) + " on this level), relative residual " + std::to_string(residual) +
                ", last step could lower " + std::to_string(outcome.left) + " of the first");
        };
        // The directions are unknowns beside the field: one sum, of the squared second derivatives along them and of
        // how unlike neighbouring directions are, is lowered in turns by the directions (field as it is) and by a
        // Newton step of the field (directions as they are). The weight of the unlikeness is the mean squared second
        // derivative the level starts with, times the squared count of nodes the directions are held alike over.
        double alike = 0;
        const auto turn = [&](int sweeps) {
            for (int sweep = 0; sweep < sweeps; ++sweep) for (const int colour : {0, 1})
                backend.each(actives, all(Turn{near, x.data(), span, alike, colour, rung.straight.data()}));
        };
        if (span > 0) {
            const double size = backend.sum(actives, all(FlexSize{near, x.data(), span})) / double(actives);
            alike = size * (options.smooth / cell) * (options.smooth / cell);
            turn(8);
        }
        // Before a Newton step: the guides, the rows and limits as the field has them now, and what the step has to solve.
        const auto prepare = [&] {
            if (span > 0 && outcome.rounds) turn(2);
            if (options.moving && outcome.rounds) {
                // No node stays without a guide: one that rises along no line is set between the two neighbours it lies least between.
                backend.each(actives, all(Copy{x.data(), ap.data()}));
                for (int pass = 0; pass < 64 && backend.sum(walled, around(Unstick{near, x.data(), options.joint ? own.data() : nullptr, options.rising, ap.data()})) > 0; ++pass)
                    backend.each(actives, all(Copy{ap.data(), x.data()}));
                backend.each(actives, all(Guide{near, x.data(), options.least * cell * flat, rung.up.data(), margin.data(), options.rising}));
            }
            if (options.twist > 0) backend.each(actives, all(Twist{near, x.data(), options.twistFree * edge * edge * edge * edge, options.twistLesser * options.twistLesser * edge * edge * edge * edge, rung.twist.data()}));
            outcome.heldBounds = int64_t(backend.sum(rows, RowState{x.data(), rowCell.data(), cellNode.data(), rowCoefficient.data(), rowWeight.data(),
                                                                    rowLow.data(), rowHigh.data(), nowWeight.data(), target.data()}));
            backend.each(rung.cells, CellSetup{cellSplit.data(), cellStart.data() + 1, cellRow.data(), rowCoefficient.data(), nowWeight.data(), target.data(),
                                               fixedMatrix.data(), fixedRight.data(), rung.cellMatrix.data(), rung.cellRight.data()});
            if (single) backend.each(rung.cells * corners * corners, Single{rung.cellMatrix.data(), rung.cellMatrix32.data()});
            if (!outcome.rounds) {
                // The weight a level starts at: a limit at a rise of one cell at one winding per spacing
                // is as stiff as a tenth of the mean diagonal.
                prepareRung(backend, rung, b.data(), true);
                const double whole = .1 * edge * edge * double(free) / backend.sum(free, on(Value{inverse.data()}));
                last = options.floor * whole;
                weight = options.start * whole;
            }
            outcome.barrier = weight;
            if (backend.sum(walled, around(Barrier{guard, x.data(), weight, options.reach, rung.toward.data(), rung.wall.data(), rung.from.data(), rung.floor.data()})) > 0)
                throw std::runtime_error("the winding field left its limits");
            rung.weight = weight; rung.scale = 1;
            backend.each(walled, around(WallMark{rung.walls(), rung.flags.data()}));
            prepareRung(backend, rung, b.data(), true);
            if (single) backend.each(free, on(Single{inverse.data(), rung.inverse32.data()}));
            // The coarser levels with this level's barrier weight: a limit there stands for 8 here per level between.
            double finer = 8;
            for (size_t below = ladder.size() - 1; options.coarse && below-- > 0; finer *= 8) {
                auto& other = *ladder[below];
                if (!other.free) break;
                other.scale = finer * weight / other.weight;
                if (!below && !other.plain.empty()) invertRung(backend, other);
                else if (other.prepared != other.scale) { prepareRung(backend, other, other.rhs.data()); other.prepared = other.scale; }
            }
            apply(x.data(), ap.data(), false);
            backend.each(free, on(Residual{b.data(), ap.data(), rung.walls(), r.data()}));
            backend.each(free, on(Copy{r.data(), b.data()}));
        };
        // With joint levels the steps are taken for all of them at once, after the last is set up.
        typename B::template Array<double> jointD, jointQ, jointU, jointT;
        typename B::template Array<Index> upWas;
        Joined<B> mine;
        if (options.joint) {
            if (in.own.size() != size_t(nodes) || in.start.size() != size_t(nodes) || free != nodes || span > 0 || options.coarse || options.start != options.floor)
                throw std::invalid_argument("joint winding field levels have all their nodes in their systems and each node marked as its own or not, and go with neither straight directions, the coarse correction nor a falling barrier weight");
            for (auto* column : {&jointD, &jointQ, &jointU, &jointT}) { *column = backend.template array<double>(slots); backend.each(slots, Fill{column->data(), 0.}); }
            upWas = backend.template array<Index>(slots);
            mine.rung = &rung;
            mine.x = x.data(); mine.r = r.data(); mine.g = b.data(); mine.p = p.data(); mine.ap = ap.data(); mine.step = step.data();
            mine.d = jointD.data(); mine.q = jointQ.data(); mine.u = jointU.data(); mine.t = jointT.data(); mine.own = own.data();
            mine.prepare = [&] { prepare(); ++outcome.rounds; };
            mine.rebound = [&] {
                rung.warm = false;
                boundEigenvalues(backend, rung, [&] { backend.each(rung.free, rung.on(Noise{rung.state->places(), rung.mode.data()})); });
            };
            // (Two sweeps over the upper quarter of the eigenvalues: with the levels joined, more sweeps a level save no
            // iterations.)
            mine.precondition = [&] { smoothRung(backend, rung, 2, 1 / 4., r.data(), rung.sol.data()); };
            mine.apply = [&](const double* from, double* to, bool barrier) { apply(from, to, barrier); };
            mine.reguide = [&](const double* along) {
                backend.each(actives, all(CopyIndex{rung.up.data(), upWas.data()}));
                backend.each(walled, around(GuideForStep{near, x.data(), along, options.least * cell * flat, rung.up.data(), margin.data()}));
            };
            mine.push = [&](const double* along) { return backend.sum(walled, around(BarrierSlope{Guard{near, upWas.data(), margin.data()}, rung.toward.data(), rung.from.data(), along})); };
            mine.limit = [&](const double* along) {
                return backend.least(walled, around(StepLimit{guard, x.data(), along})); };
            mine.shares = [&](const double* along, double* share, double* scratch, double* room, bool start) {
                if (start) {
                    backend.each(free, on(Fill{share, 1.})); backend.each(free, on(Fill{room, 1e300}));
                    backend.each(walled, around(StepScale{StepLimit{guard, x.data(), along}, share, room}));
                }
                // Spread until nothing changes any more (looked at every fourth pass).
                else for (int pass = 0; pass < 64; ++pass) {
                    backend.each(free, on(SpreadScale{near, share, room, along, scratch}));
                    const bool same = pass % 4 == 3 && !(backend.sum(free, on(Apart{scratch, share})) > 0);
                    backend.each(free, on(Copy{scratch, share}));
                    if (same) break;
                }
            };
            mine.hold = [&](double* along, double* scratch) {
                for (int pass = 0; pass < 16; ++pass) {
                    backend.each(free, on(Copy{along, scratch}));
                    backend.each(walled, around(Held{guard, own.data(), x.data(), scratch, along}));
                    if (!(backend.sum(free, on(Apart{scratch, along})) > 0)) break;
                }
            };
            mine.change = [&](const double* along, double length) {
                return weight * backend.sum(walled, around(BarrierChange{guard, x.data(), along, length, options.reach})) +
                       (options.twist > 0 ? backend.sum(actives, all(TwistChange{near, x.data(), along, length, rung.bend.twisted, options.twistFree * edge * edge * edge * edge, options.twistLesser * options.twistLesser * edge * edge * edge * edge})) : 0.);
            };
            joined.push_back(&mine);
            if (level + 1 < end) solveLevel(level + 1); else solveJoined();
            outcome.rounds = joint.rounds; outcome.converged = joint.converged; outcome.left = joint.left;
            outcome.iterations = joint.iterations; outcome.residual = joint.residual;
        } else
        for (; outcome.rounds < options.rounds; ++outcome.rounds) {
            prepare();
            const auto cg = conjugateGradients(backend, free, on, [&](const double* in, double* to) { apply(in, to, true); }, precondition,
                                               r.data(), z, p.data(), ap.data(), step.data(), options.iterations, options.tolerance, tell);
            if (!cg.started) { outcome.converged = true; break; }
            outcome.iterations += cg.iterations;
            outcome.residual = cg.residual;
            const int stepIterations = cg.iterations;
            // How far along the step: short of the nearest limit, and where rows, curvature and barrier together have fallen.
            const double descent = backend.sum(free, on(Dot{b.data(), step.data()}));
            if (!(descent > 0)) { outcome.converged = true; break; }
            if (!outcome.rounds) reference = descent;
            outcome.left = descent / reference;
            const double push = backend.sum(walled, around(BarrierSlope{guard, rung.toward.data(), rung.from.data(), step.data()}));
            apply(step.data(), ap.data(), false);
            const double curvature = backend.sum(free, on(Dot{step.data(), ap.data()}));
            double length = std::min(1., .95 * backend.least(walled, around(StepLimit{guard, x.data(), step.data()})));
            int halvings = 0;
            for (; halvings < 40; ++halvings, length *= .5) {
                const double change = -length * (descent - push) + .5 * length * length * curvature +
                                      weight * backend.sum(walled, around(BarrierChange{guard, x.data(), step.data(), length, options.reach})) +
                                      (options.twist > 0 ? backend.sum(actives, all(TwistChange{near, x.data(), step.data(), length, rung.bend.twisted, options.twistFree * edge * edge * edge * edge, options.twistLesser * options.twistLesser * edge * edge * edge * edge})) : 0.);
                if (change <= -1e-4 * length * descent) break;
            }
            // No part of the step lowers the energy: solved if next to nothing is left to gain, failed otherwise.
            if (halvings == 40) { outcome.converged = weight == last && outcome.left <= 10 * options.settle; break; }
            backend.each(free, on(Combine{x.data(), length, step.data(), x.data()}));
            const bool settled = length * descent <= options.settle * reference;
            if (options.progress) options.progress("winding field " + std::to_string(int64_t(since(began))) + " s: " + std::to_string(int64_t(cell)) +
                "-voxel level, Newton step " + std::to_string(outcome.rounds + 1) + ": " + std::to_string(stepIterations) + " iterations, residual " +
                std::to_string(outcome.residual) + ", step length " + std::to_string(length) + ", barrier weight " + std::to_string(weight / last) +
                " of the last, could lower " + std::to_string(outcome.left) + " of the first");
            if (weight == last && settled) { ++outcome.rounds; outcome.converged = true; break; }
            // The weight falls once a step is taken whole or nothing is left to gain at this weight.
            if (length > .5 || settled) weight = .1 * weight < 1.5 * last ? last : .1 * weight;
        }
        if (!outcome.converged)
            throw std::runtime_error("the winding field did not converge on the " + std::to_string(int64_t(cell)) + "-voxel level in " +
                std::to_string(outcome.rounds) + " Newton steps (at most " + std::to_string(options.rounds) + "): the last step could lower " +
                std::to_string(outcome.left) + " of the first");
        // What the construction is for: every node rising along its guide, and no pocket.
        // (With joint levels of the nodes with their own value: a rim is the coarser level's to answer for.)
        outcome.minRise = (options.joint ? backend.least(walled, around(Rise{guard, x.data()})) : backend.least(actives, all(Rise{guard, x.data()}))) / (cell * flat);
        outcome.tight = int64_t(options.joint ? backend.sum(walled, around(Tight{guard, x.data()})) : backend.sum(actives, all(Tight{guard, x.data()})));
        const double pockets = options.joint ? backend.sum(walled, around(Pocket{near, x.data(), options.pocketReach})) : backend.sum(free, on(Pocket{near, x.data(), options.pocketReach}));
        outcome.solveSeconds = since(solving);
        if (pockets > 0 || &in == &inputs.back()) { backend.download(x, values); values.resize(size_t(nodes)); }
        if (pockets > 0) {
            std::string message = "the winding field has " + std::to_string(int64_t(pockets)) +
                " pockets (nodes above or below all 26 neighbours) on the " + std::to_string(cell) + "-voxel level; lowest rise along a guide " +
                std::to_string(outcome.minRise * options.spacing) + " windings per spacing; pockets at (x y z value):";
            const Places places = in.places();
            const Pocket pocket{Net{places, nullptr}, values.data(), options.pocketReach};
            for (int64_t n = 0, listed = 0; n < actives && listed < 10; ++n) {
                if (!(pocket(n) > 0) || (options.joint && in.own[size_t(n)] == 0)) continue;
                int64_t ijk[3];
                places.where(n, ijk);
                message += " (" + std::to_string(in.lattice.origin[0] + cell * double(ijk[0])) + " " + std::to_string(in.lattice.origin[1] + cell * double(ijk[1])) +
                           " " + std::to_string(in.lattice.height(ijk[2])) + " " + std::to_string(values[size_t(n)]) + ")";
                ++listed;
            }
            throw std::runtime_error(message);
        }
        if (options.coarse && ladder.size() == 1 && free <= denseNodes) assembleRung(backend, rung);
        outcomes[place] = outcome;
    };
    if (options.joint) { if (first < end) solveLevel(first); }
    else for (size_t level = first; level < end; ++level) solveLevel(level);
    return values;
}

}
