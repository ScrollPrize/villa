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
#include <algorithm>
#include <stdexcept>
#include <vector>

namespace vc::geometry::winding_field {

struct FlattenGrid { int64_t rows = 0, columns = 0; };
// The grid half as fine: a point of the finer one at an even row and column is one of its points, the others lie
// midway between two or four.
inline FlattenGrid flattenCoarser(const FlattenGrid& g) { return {g.rows / 2 + 1, g.columns / 2 + 1}; }

// A grid on one level of the pyramids (a section's, or one part's): its first node among all parts' nodes of that
// level, its rows and the end of its columns. Dense (`size` 0): all nodes of the rows and of the columns from `from`
// on, row by row. Tiled: in tiles of `size` nodes a side, only some there; `tiles` (on the device the passes run on):
// per tile of the tile rows and of the tile columns from `tileFrom` on (`tileRows`, `tileColumns`) its number among
// those there, or -1, then per tile there which it is; a tile there holds its nodes row by row (those beyond the
// rows or the columns: no node, nothing).
struct FlatPart { int64_t first = 0; FlattenGrid grid; int64_t from = 0, size = 0, tileFrom = 0, tileRows = 0, tileColumns = 0; const int64_t* tiles = nullptr; };
// The row and column of a part's node (`local`: from the part's first on); false where there is no node.
VC_WINDING_FIELD_FN bool flatLocal(const FlatPart& p, int64_t local, int64_t& r, int64_t& c) {
    if (!p.size) { const int64_t w = p.grid.columns - p.from; r = local / w; c = p.from + local % w; return true; }
    const int64_t area = p.size * p.size, t = p.tiles[p.tileRows * p.tileColumns + local / area], in = local % area;
    r = t / p.tileColumns * p.size + in / p.size; c = (p.tileFrom + t % p.tileColumns) * p.size + in % p.size;
    return r < p.grid.rows && c >= p.from && c < p.grid.columns;
}
// A part's node at a row and column (from the part's first on); -1 where there is none.
VC_WINDING_FIELD_FN int64_t flatIndex(const FlatPart& p, int64_t r, int64_t c) {
    if (r < 0 || r >= p.grid.rows || c < p.from || c >= p.grid.columns) return -1;
    if (!p.size) return r * (p.grid.columns - p.from) + c - p.from;
    const int64_t tc = c / p.size - p.tileFrom, slot = p.tiles[r / p.size * p.tileColumns + tc];
    return slot < 0 ? -1 : slot * p.size * p.size + r % p.size * p.size + c % p.size;
}
// A part's layout on the host: as FlatPart, the tiles' numbers in `table`.
struct FlatTiles {
    FlattenGrid grid; int64_t from = 0, size = 0, tileFrom = 0, tileRows = 0, tileColumns = 0, slots = 0; std::vector<int64_t> table;
    int64_t nodes() const { return size ? slots * size * size : grid.rows * (grid.columns - from); }
    static FlatTiles dense(FlattenGrid grid, int64_t from = 0) { FlatTiles t; t.grid = grid; t.from = from; return t; }
    // Tiles of `size` over a grid's columns from `from` on, those `there` (per tile row and tile column from the
    // first of the columns' on), numbered row by row; dense where that has no more nodes.
    static FlatTiles of(FlattenGrid grid, int64_t from, int64_t size, int64_t tileFrom, int64_t tileRows, int64_t tileColumns, const std::vector<uint8_t>& there) {
        FlatTiles t; t.grid = grid; t.from = from; t.size = size; t.tileFrom = tileFrom; t.tileRows = tileRows; t.tileColumns = tileColumns;
        t.table.assign(size_t(tileRows * tileColumns), -1);
        std::vector<int64_t> which;
        for (int64_t i = 0; i < tileRows * tileColumns; ++i) if (there[size_t(i)]) { t.table[size_t(i)] = int64_t(which.size()); which.push_back(i); }
        t.slots = int64_t(which.size());
        t.table.insert(t.table.end(), which.begin(), which.end());
        if (t.nodes() >= dense(grid, from).nodes()) return dense(grid, from);
        return t;
    }
    int64_t index(int64_t r, int64_t c) const { return flatIndex(part(0, table.data()), r, c); }
    FlatPart part(int64_t first, const int64_t* tiles) const { return {first, grid, from, size, tileFrom, tileRows, tileColumns, size ? tiles : nullptr}; }
    // Whether tile (i, j) (of the table) is there.
    bool there(int64_t i, int64_t j) const { return i >= 0 && i < tileRows && j >= 0 && j < tileColumns && table[size_t(i * tileColumns + j)] >= 0; }
    // The tiles of the grid half as fine (flattenCoarser; its columns from `from` / 2 on, as many as flattenCoarser
    // makes of this one's), as many nodes a side: those with a node a node of a tile here reads (FlattenIntegrate).
    FlatTiles coarser() const {
        const FlattenGrid g = flattenCoarser({grid.rows, grid.columns - from});
        const int64_t f = from / 2, end = f + g.columns;
        const FlattenGrid out{g.rows, end};
        if (!size) return dense(out, f);
        const int64_t tf = f / size, tr = (out.rows + size - 1) / size, tc = (end - 1) / size - tf + 1;
        std::vector<uint8_t> marks(size_t(tr * tc), 0);
        for (int64_t i = 0; i < tileRows; ++i) for (int64_t j = 0; j < tileColumns; ++j) if (there(i, j)) {
            const int64_t r0 = i * size / 2, r1 = std::min((i + 1) * size / 2, out.rows - 1);
            const int64_t c0 = std::max((tileFrom + j) * size / 2, f), c1 = std::min((tileFrom + j + 1) * size / 2, end - 1);
            for (int64_t a = r0 / size; a <= r1 / size; ++a) for (int64_t b = c0 / size; b <= c1 / size; ++b) if (a < tr && b - tf >= 0 && b - tf < tc) marks[size_t(a * tc + b - tf)] = 1;
        }
        return of(out, f, size, tf, tr, tc, marks);
    }
    // This one's nodes of the columns from `begin` to before `end` alone.
    FlatTiles window(int64_t begin, int64_t end) const {
        begin = std::max(begin, from); end = std::min(end, grid.columns);
        const FlattenGrid out{grid.rows, end};
        if (!size) return dense(out, begin);
        const int64_t tf = begin / size, tc = (end - 1) / size - tf + 1;
        std::vector<uint8_t> marks(size_t(tileRows * tc), 0);
        for (int64_t i = 0; i < tileRows; ++i) for (int64_t j = 0; j < tc; ++j) marks[size_t(i * tc + j)] = there(i, tf + j - tileFrom);
        return of(out, begin, size, tf, tileRows, tc, marks);
    }
};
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
// out = own + the coarser grid's values between its nodes (two numbers per node), for all parts (nothing where a part
// has no node). `lent` true (one part only): `own` is of another grid's nodes (`ownPart`), read at the same rows and
// columns.
template<class T> struct FlattenIntegrate {
    const FlatPart* fine; const FlatPart* coarse; int64_t count; const T* from; const T* own; bool lent; FlatPart ownPart; T* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        const int64_t k = flatPart(fine, count, n);
        int64_t r, c;
        if (!flatLocal(fine[k], n - fine[k].first, r, c)) { out[2*n] = out[2*n + 1] = T(0); return; }
        const int64_t r0 = r / 2, c0 = c / 2, r1 = r0 + (r & 1), c1 = c0 + (c & 1);
        const FlatPart& g = coarse[k];
        const int64_t at[4] = {flatIndex(g, r0, c0), flatIndex(g, r0, c1), flatIndex(g, r1, c0), flatIndex(g, r1, c1)};
        const T* of = from + 2 * g.first;
        const int64_t mine = lent ? flatIndex(ownPart, r, c) : n;
        for (int x = 0; x < 2; ++x) {
            double total = 0;
            for (int i = 0; i < 4; ++i) total += at[i] < 0 ? 0. : double(of[2*at[i] + x]);
            out[2*n + x] = T((mine < 0 ? 0. : double(own[2*mine + x])) + .25 * total);
        }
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
        const int64_t k = flatPart(coarse, count, n);
        int64_t R, C;
        out[2*n] = out[2*n + 1] = T(0);
        if (!flatLocal(coarse[k], n - coarse[k].first, R, C)) return;
        const T* of = from + 2 * fine[k].first;
        double total[2] = {0, 0};
        for (int dr = -1; dr <= 1; ++dr) for (int dc = -1; dc <= 1; ++dc) {
            const int64_t m = flatIndex(fine[k], 2*R + dr, 2*C + dc);
            if (m < 0) continue;
            const double weight = (dr ? .5 : 1.) * (dc ? .5 : 1.);
            for (int x = 0; x < 2; ++x) total[x] += weight * double(of[2*m + x]);
        }
        out[2*n] = T(total[0]); out[2*n + 1] = T(total[1]);
    }
};
// Whether a node of the coarser grids reaches a held node of the finer ones (itself or one next to it): 1 or 0.
// `every`: numbers per node of `from`, the first of them over 0 where held.
struct FlattenHeld {
    const FlatPart* fine; const FlatPart* coarse; int64_t count; const double* from; int64_t every; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        const int64_t k = flatPart(coarse, count, n);
        int64_t R, C;
        out[n] = 0;
        if (!flatLocal(coarse[k], n - coarse[k].first, R, C)) return;
        for (int dr = -1; dr <= 1; ++dr) for (int dc = -1; dc <= 1; ++dc) {
            const int64_t m = flatIndex(fine[k], 2*R + dr, 2*C + dc);
            if (m >= 0 && from[every * (fine[k].first + m)] > 0) out[n] = 1;
        }
    }
};
// No slope at the nodes held.
template<class T> struct FlattenHold {
    const double* held; T* slope;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { if (held[n] > 0) slope[2*n] = slope[2*n + 1] = 0; }
};
// No slope at the nodes of a part's first `held` columns (of one part).
template<class T> struct FlattenHoldColumns {
    FlatPart part; int64_t held; T* slope;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { int64_t r, c; if (flatLocal(part, n, r, c) && c - part.from < held) slope[2*n] = slope[2*n + 1] = 0; }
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
// them (lend), and are not stepped. A pyramid of one part may be tiled (FlatTiles: its finest grid's layout, every
// coarser level's what the one before reads, FlatTiles::coarser), and laid out again over other nodes of as many or
// fewer a level (relayout).
template<class B, class T = double> struct Pyramid {
    struct Level {
        std::vector<FlatPart> host; typename B::template Array<FlatPart> parts; int64_t nodes = 0, capacity = 0; typename B::template Array<T> own, places, slope, mean, square; typename B::template Array<double> held;
        typename B::template Array<int64_t> table; FlatTiles layout;
        const T* lent = nullptr; FlatPart lentPart{}; int64_t heldColumns = 0;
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
            here.capacity = here.nodes;
            here.parts = backend.upload(here.host);
            allocate(here, levels.size() >= lent);
            levels.push_back(std::move(here));
        }
    }
    // `room`: per level, room for at least as many nodes (relayout).
    Pyramid(B& backend, const FlatTiles& finest, int64_t cell, size_t most = SIZE_MAX, size_t lent = 0, const std::vector<int64_t>& room = {}) : backend(backend), cell(cell), centred(backend.template array<T>(8)) {
        FlatTiles g = finest;
        for (bool last = false; !last && levels.size() < most; g = g.coarser()) {
            Level here;
            last = g.grid.rows <= 2 && g.grid.columns - g.from <= 2;
            here.capacity = std::max(g.nodes(), levels.size() < room.size() ? room[levels.size()] : int64_t(0));
            place(here, g);
            allocate(here, levels.size() >= lent);
            levels.push_back(std::move(here));
        }
    }
    void allocate(Level& here, bool own) {
        if (own) here.own = backend.template array<T>(2 * here.capacity);
        here.places = backend.template array<T>(2 * here.capacity); here.slope = backend.template array<T>(2 * here.capacity);
    }
    void place(Level& here, const FlatTiles& g) {
        if (g.nodes() > here.capacity) throw std::logic_error("Pyramid: a layout of more nodes than the level has room for");
        here.layout = g; here.nodes = g.nodes();
        here.table = backend.upload(g.table.empty() ? std::vector<int64_t>{0} : g.table);
        here.host = {g.part(0, here.table.data())};
        here.parts = backend.upload(here.host);
    }
    // Whether a tiled pyramid's levels have room for another finest layout's (relayout).
    bool fits(const FlatTiles& finest) const {
        FlatTiles g = finest;
        for (size_t l = 0; l < levels.size(); ++l, g = g.coarser()) if (g.nodes() > levels[l].capacity) return false;
        return true;
    }
    // The levels over another finest layout (fits; as many levels): the unknowns are the caller's to set again.
    void relayout(const FlatTiles& finest) {
        FlatTiles g = finest;
        for (size_t l = 0; l < levels.size(); ++l, g = g.coarser()) { place(levels[l], g); levels[l].lent = nullptr; levels[l].heldColumns = 0; }
    }
    size_t size() const { return levels.size(); }
    Level& operator[](size_t l) { return levels[l]; }
    // Level l's unknowns are `own`, of a grid laid out as `part` (FlattenIntegrate's `ownPart`); a pyramid of one part.
    void lend(size_t l, const T* own, const FlatPart& part) {
        if (levels[0].host.size() != 1 || levels[l].own.size()) throw std::logic_error("Pyramid::lend: not a level without unknowns of a pyramid of one part");
        levels[l].lent = own; levels[l].lentPart = part;
    }
    // The nodes of the finest grid's first `held` columns are held (a pyramid of one part; their slope is the
    // caller's to leave out): so are the coarser grids' columns that reach one (FlattenHeld's rule).
    void holdColumns(int64_t held) {
        if (levels[0].host.size() != 1) throw std::logic_error("Pyramid::holdColumns: not a pyramid of one part");
        for (size_t l = 0; l < levels.size(); ++l) { levels[l].heldColumns = held; held = held > 0 ? held / 2 + 1 : 0; }
    }
    // Some of the finest grids' nodes are held (`rule`: `every` numbers per node, the first over 0 where held; their
    // slope is the caller's to leave out): the coarser grids' nodes that reach a held node (FlattenHeld, level by
    // level) do not move, so that nothing moves against a held node.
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
            } else backend.each(here.nodes, FlattenIntegrate<T>{here.parts.data(), levels[l + 1].parts.data(), parts, levels[l + 1].places.data(), here.lent ? here.lent : here.own.data(), here.lent != nullptr, here.lentPart, here.places.data()});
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
            for (size_t l = std::max<size_t>(fine, 1); l < end; ++l) if (levels[l].heldColumns > 0) backend.each(levels[l].nodes, FlattenHoldColumns<T>{levels[l].host[0], levels[l].heldColumns, levels[l].slope.data()});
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
