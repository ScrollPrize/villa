#pragma once
// Unknowns on grids as the sum of a pyramid of grids, each half as fine as the one before and added between its
// nodes; all grids are unknowns of one descent (Adam): the slope of the energy at the finest grid is handed on to
// every coarser one, so a change over a long way is one coarse unknown's and takes as few steps as one from node to
// node. Used by the seams' shifts (geometry/WindingSeamKernels.hpp) and the flattening's maps
// (geometry/WindingFlattenKernels.hpp).
// Passes over the nodes for a backend (geometry/WindingFieldKernels.hpp: HostBackend, CudaBackend).
#include "geometry/WindingFieldKernels.hpp"

#include <cstdint>
#include <functional>
#include <stdexcept>
#include <vector>

namespace vc::geometry::winding_field {

struct FlattenGrid { int64_t rows = 0, columns = 0; };
// The grid half as fine: a point of the finer one at an even row and column is one of its points, the others lie
// midway between two or four.
inline FlattenGrid flattenCoarser(const FlattenGrid& g) { return {g.rows / 2 + 1, g.columns / 2 + 1}; }

// A section's grid on one level of the pyramids: its first node among all sections' nodes of that level.
struct FlatPart { int64_t first = 0; FlattenGrid grid; };
// The section node n of a level is of.
VC_WINDING_FIELD_FN int64_t flatPart(const FlatPart* parts, int64_t count, int64_t n) {
    int64_t low = 0, high = count - 1;
    while (low < high) {
        const int64_t mid = (low + high + 1) / 2;
        if (parts[mid].first <= n) low = mid; else high = mid - 1;
    }
    return low;
}

// The kernels are for unknowns in double or single precision (`T`); the sums are in double.
// out = own + the coarser grid's values between its nodes (two numbers per node), for all sections. `ownColumns` over
// 0 (one part only): `own` is of a wider grid of that many columns a row, this one's from its column `ownFirst` on.
template<class T> struct FlattenIntegrate {
    const FlatPart* fine; const FlatPart* coarse; int64_t count; const T* from; const T* own; int64_t ownColumns, ownFirst; T* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        const int64_t k = flatPart(fine, count, n), local = n - fine[k].first, columns = coarse[k].grid.columns;
        const int64_t r = local / fine[k].grid.columns, c = local % fine[k].grid.columns;
        const int64_t r0 = r / 2, c0 = c / 2, r1 = r0 + (r & 1), c1 = c0 + (c & 1);
        const T* of = from + 2 * coarse[k].first;
        const T* mine = own + 2 * (ownColumns ? r * ownColumns + ownFirst + c : n);
        for (int x = 0; x < 2; ++x)
            out[2*n + x] = T(double(mine[x]) + .25 * (double(of[2*(r0 * columns + c0) + x]) + double(of[2*(r0 * columns + c1) + x]) + double(of[2*(r1 * columns + c0) + x]) + double(of[2*(r1 * columns + c1) + x])));
    }
};
template<class T> struct FlattenCopy {
    const T* in; T* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { out[n] = in[n]; }
};
template<class T> struct FlattenFill {
    T* out; T value;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { out[n] = value; }
};
// The energy's slope at the nodes of the finer grids, handed to the coarser grids' nodes (the transpose of
// FlattenIntegrate's sum).
template<class T> struct FlattenRestrict {
    const FlatPart* fine; const FlatPart* coarse; int64_t count; const T* from; T* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        const int64_t k = flatPart(coarse, count, n), local = n - coarse[k].first;
        const int64_t R = local / coarse[k].grid.columns, C = local % coarse[k].grid.columns;
        const FlattenGrid g = fine[k].grid;
        const T* of = from + 2 * fine[k].first;
        double total[2] = {0, 0};
        for (int dr = -1; dr <= 1; ++dr) for (int dc = -1; dc <= 1; ++dc) {
            const int64_t r = 2*R + dr, c = 2*C + dc;
            if (r < 0 || r >= g.rows || c < 0 || c >= g.columns) continue;
            const double weight = (dr ? .5 : 1.) * (dc ? .5 : 1.);
            for (int x = 0; x < 2; ++x) total[x] += weight * double(of[2*(r * g.columns + c) + x]);
        }
        out[2*n] = T(total[0]); out[2*n + 1] = T(total[1]);
    }
};
// Whether a node of the coarser grids reaches a held node of the finer ones (itself or one next to it): 1 or 0.
// `every`: numbers per node of `from`, the first of them over 0 where held.
struct FlattenHeld {
    const FlatPart* fine; const FlatPart* coarse; int64_t count; const double* from; int64_t every; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        const int64_t k = flatPart(coarse, count, n), local = n - coarse[k].first;
        const int64_t R = local / coarse[k].grid.columns, C = local % coarse[k].grid.columns;
        const FlattenGrid g = fine[k].grid;
        out[n] = 0;
        for (int dr = -1; dr <= 1; ++dr) for (int dc = -1; dc <= 1; ++dc) {
            const int64_t r = 2*R + dr, c = 2*C + dc;
            if (r >= 0 && r < g.rows && c >= 0 && c < g.columns && from[every * (fine[k].first + r * g.columns + c)] > 0) out[n] = 1;
        }
    }
};
// No slope at the nodes held.
template<class T> struct FlattenHold {
    const double* held; T* slope;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { if (held[n] > 0) slope[2*n] = slope[2*n + 1] = 0; }
};
// No slope at the nodes of a grid's first `held` columns.
template<class T> struct FlattenHoldColumns {
    int64_t columns, held; T* slope;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { if (n % columns < held) slope[2*n] = slope[2*n + 1] = 0; }
};
// The slope at `count` nodes less its mean over them: those nodes do not move as a whole.
template<class T> struct FlattenCentre {
    const T* slope; int64_t count; T* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        double mean = 0;
        for (int64_t m = n % 2; m < 2 * count; m += 2) mean += double(slope[m]);
        out[n] = T(double(slope[n]) - mean / double(count));
    }
};
// One Adam step of an unknown: `mean` and `square` the running means of its slope and the slope's square, `c1` and `c2`
// what the means lack of their weights after the steps so far.
template<class T> struct FlattenAdam {
    const T* slope; T* mean; T* square; T* unknown; double rate, c1, c2;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        const double g = double(slope[n]);
        mean[n] = T(.9 * double(mean[n]) + .1 * g);
        square[n] = T(.999 * double(square[n]) + .001 * g * g);
        unknown[n] = T(double(unknown[n]) - rate * (double(mean[n]) / c1) / (sqrt(double(square[n]) / c2) + 1e-9));
    }
};

// The pyramids over grids (`finest`: one per part; two numbers per node), level by level until every grid is of two
// nodes a side at most, or there are `most` levels. A level's `own`: its unknowns; `places`: the sum of its own and all coarser ones' (integrate).
// `cell`: the finest grids' nodes are that far apart, a level's step is as long as its nodes are apart. `T`: what the
// unknowns are kept in. The finest `lent` levels have no unknowns of their own: theirs are read where the caller has
// them (lend), and are not stepped.
template<class B, class T = double> struct Pyramid {
    struct Level {
        std::vector<FlatPart> host; typename B::template Array<FlatPart> parts; int64_t nodes = 0; typename B::template Array<T> own, places, slope, mean, square; typename B::template Array<double> held;
        const T* lent = nullptr; int64_t lentColumns = 0, lentFirst = 0, heldColumns = 0;
    };
    B& backend; int64_t cell; std::vector<Level> levels; typename B::template Array<T> centred; bool holds = false;
    Pyramid(B& backend, const std::vector<FlattenGrid>& finest, int64_t cell, size_t most = SIZE_MAX, size_t lent = 0) : backend(backend), cell(cell), centred(backend.template array<T>(8)) {
        for (bool last = false; !last && levels.size() < most;) {
            Level here;
            last = true;
            for (size_t k = 0; k < finest.size(); ++k) {
                const FlattenGrid g = levels.empty() ? finest[k] : flattenCoarser(levels.back().host[k].grid);
                here.host.push_back({here.nodes, g});
                here.nodes += g.rows * g.columns;
                last = last && g.rows <= 2 && g.columns <= 2;
            }
            here.parts = backend.upload(here.host);
            if (levels.size() >= lent) here.own = backend.template array<T>(2 * here.nodes);
            here.places = backend.template array<T>(2 * here.nodes); here.slope = backend.template array<T>(2 * here.nodes);
            levels.push_back(std::move(here));
        }
    }
    size_t size() const { return levels.size(); }
    Level& operator[](size_t l) { return levels[l]; }
    // Some of the finest grids' nodes are held (`rule`: `every` numbers per node, the first over 0 where held; their
    // slope is the caller's to leave out): the coarser grids' nodes that reach a held node (FlattenHeld, level by
    // level) do not move, so that nothing moves against a held node.
    // Level l's unknowns are `own` (FlattenIntegrate's `ownColumns`, `ownFirst`); a pyramid of one part.
    void lend(size_t l, const T* own, int64_t columns, int64_t first) {
        if (levels[0].host.size() != 1 || levels[l].own.size() || columns < 1) throw std::logic_error("Pyramid::lend: not a level without unknowns of a pyramid of one part");
        levels[l].lent = own; levels[l].lentColumns = columns; levels[l].lentFirst = first;
    }
    // The nodes of the finest grid's first `held` columns are held (a pyramid of one part; their slope is the
    // caller's to leave out): so are the coarser grids' columns that reach one (FlattenHeld's rule).
    void holdColumns(int64_t held) {
        if (levels[0].host.size() != 1) throw std::logic_error("Pyramid::holdColumns: not a pyramid of one part");
        for (size_t l = 0; l < levels.size(); ++l) { levels[l].heldColumns = held; held = held > 0 ? held / 2 + 1 : 0; }
    }
    void hold(const double* rule, int64_t every) {
        const int64_t parts = int64_t(levels[0].host.size());
        for (size_t l = 1; l < levels.size(); ++l) {
            levels[l].held = backend.template array<double>(levels[l].nodes);
            backend.each(levels[l].nodes, FlattenHeld{levels[l - 1].parts.data(), levels[l].parts.data(), parts, l == 1 ? rule : levels[l - 1].held.data(), l == 1 ? every : int64_t(1), levels[l].held.data()});
        }
        holds = true;
    }
    // The places of the levels from `fine` on.
    void integrate(size_t fine) {
        const int64_t parts = int64_t(levels[0].host.size());
        for (size_t l = levels.size(); l-- > fine;) {
            auto& here = levels[l];
            if (l + 1 == levels.size()) {
                if (here.lent) throw std::logic_error("Pyramid::integrate: the coarsest level has no unknowns of its own");
                backend.each(2 * here.nodes, FlattenCopy<T>{here.own.data(), here.places.data()});
            } else backend.each(here.nodes, FlattenIntegrate<T>{here.parts.data(), levels[l + 1].parts.data(), parts, levels[l + 1].places.data(), here.lent ? here.lent : here.own.data(), here.lent ? here.lentColumns : int64_t(0), here.lentFirst, here.places.data()});
        }
    }
    // Adam on the grids from level `fine` on, up to level `top` (the levels from there on stay as they are; then
    // `whole` is true); `slope` fills level `fine`'s. `whole` false: the coarsest grid (one
    // part's) does not move as a whole. `most`: no level's step is longer than this many of the finest one's.
    // `stop`: asked after every step (how many are done); true ends the descent there. Returns the steps done.
    int descend(size_t fine, int steps, double rate, bool whole, const std::function<void()>& slope, double most = 1e300, const std::function<bool(int)>& stop = {}, size_t top = SIZE_MAX) {
        const int64_t parts = int64_t(levels[0].host.size());
        const size_t end = std::min(top, levels.size());
        if (!whole && end < levels.size()) throw std::logic_error("Pyramid::descend: the coarsest grid is not among the levels");
        for (size_t l = fine; l < end; ++l) {
            if (levels[l].lent) throw std::logic_error("Pyramid::descend: a level without unknowns of its own");
            levels[l].mean = backend.template array<T>(2 * levels[l].nodes); levels[l].square = backend.template array<T>(2 * levels[l].nodes);
        }
        double c1 = 1, c2 = 1;
        for (int step = 0; step < steps; ++step) {
            slope();
            for (size_t l = fine + 1; l < end; ++l)
                backend.each(levels[l].nodes, FlattenRestrict<T>{levels[l - 1].parts.data(), levels[l].parts.data(), parts, levels[l - 1].slope.data(), levels[l].slope.data()});
            if (holds) for (size_t l = std::max<size_t>(fine, 1); l < end; ++l) backend.each(levels[l].nodes, FlattenHold<T>{levels[l].held.data(), levels[l].slope.data()});
            for (size_t l = std::max<size_t>(fine, 1); l < end; ++l) if (levels[l].heldColumns > 0) backend.each(levels[l].nodes, FlattenHoldColumns<T>{levels[l].host[0].grid.columns, levels[l].heldColumns, levels[l].slope.data()});
            if (!whole) {
                const int64_t nodes = levels.back().nodes;
                backend.each(2 * nodes, FlattenCentre<T>{levels.back().slope.data(), nodes, centred.data()});
                backend.each(2 * nodes, FlattenCopy<T>{centred.data(), levels.back().slope.data()});
            }
            c1 *= .9; c2 *= .999;
            // Adam's first steps are a full rate whatever the slope: the rate comes in over a tenth of the steps.
            const double now = rate * double(steps - step) / double(steps) * std::min(1., double(step + 1) / (.1 * double(steps)));
            for (size_t l = fine; l < end; ++l)
                backend.each(2 * levels[l].nodes, FlattenAdam<T>{levels[l].slope.data(), levels[l].mean.data(), levels[l].square.data(), levels[l].own.data(), now * std::min(double(cell << l), most * double(cell)), 1 - c1, 1 - c2});
            integrate(fine);
            if (stop && stop(step + 1)) return step + 1;
        }
        return steps;
    }
};

}
