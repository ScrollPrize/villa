#pragma once
// A surface grid flattened: the flat place (u, v) of every grid point at which the grid's edges and diagonals are as
// long in the plane as on the surface. Solved in scale space: the places are the sum of a pyramid of grids, each half
// as fine as the one before and added between its points, and all grids are unknowns of one descent (Adam), so that
// a change over a long way is one coarse unknown's and takes as few steps as a change from point to point. Passes
// over the points for a backend (geometry/WindingFieldKernels.hpp: HostBackend, CudaBackend).
#include "geometry/WindingFieldKernels.hpp"

namespace vc::geometry::winding_field {

struct FlattenGrid { int64_t rows = 0, columns = 0; };
// The grid half as fine: a point of the finer one at an even row and column is one of its points, the others lie
// midway between two or four.
inline FlattenGrid flattenCoarser(const FlattenGrid& g) { return {g.rows / 2 + 1, g.columns / 2 + 1}; }

// out = own + the coarser grid's places between its points (two numbers per point).
struct FlattenIntegrate {
    FlattenGrid fine, coarse; const double* from; const double* own; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        const int64_t r = n / fine.columns, c = n % fine.columns;
        const int64_t r0 = r / 2, c0 = c / 2, r1 = r0 + (r & 1), c1 = c0 + (c & 1);
        for (int k = 0; k < 2; ++k)
            out[2*n + k] = own[2*n + k] + .25 * (from[2*(r0 * coarse.columns + c0) + k] + from[2*(r0 * coarse.columns + c1) + k] +
                                                from[2*(r1 * coarse.columns + c0) + k] + from[2*(r1 * coarse.columns + c1) + k]);
    }
};
struct FlattenCopy {
    const double* in; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { out[n] = in[n]; }
};
// The energy's slope at the places of the finer grid, handed to the coarser grid's points (the transpose of
// FlattenIntegrate's sum).
struct FlattenRestrict {
    FlattenGrid fine, coarse; const double* from; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        const int64_t R = n / coarse.columns, C = n % coarse.columns;
        double total[2] = {0, 0};
        for (int dr = -1; dr <= 1; ++dr) for (int dc = -1; dc <= 1; ++dc) {
            const int64_t r = 2*R + dr, c = 2*C + dc;
            if (r < 0 || r >= fine.rows || c < 0 || c >= fine.columns) continue;
            const double weight = (dr ? .5 : 1.) * (dc ? .5 : 1.);
            for (int k = 0; k < 2; ++k) total[k] += weight * from[2*(r * fine.columns + c) + k];
        }
        out[2*n] = total[0]; out[2*n + 1] = total[1];
    }
};
// The energy: over every pair of placed points next to each other along a row, a column or a diagonal, the squared
// difference of their squared distance in the plane and on the surface (in units of the grid's step: `unit` voxels).
// Its part of point n (a pair is of both its points: the sum over all points is twice the energy),
struct FlattenEnergy {
    FlattenGrid grid; const double* uv; const double* xyz; const uint8_t* valid; double unit;
    VC_WINDING_FIELD_FN double operator()(int64_t n) const {
        if (!valid[n]) return 0.;
        const int64_t r = n / grid.columns, c = n % grid.columns;
        double total = 0;
        for (int dr = -1; dr <= 1; ++dr) for (int dc = -1; dc <= 1; ++dc) {
            if ((!dr && !dc) || r + dr < 0 || r + dr >= grid.rows || c + dc < 0 || c + dc >= grid.columns) continue;
            const int64_t m = n + dr * grid.columns + dc;
            if (!valid[m]) continue;
            const double du = uv[2*n] - uv[2*m], dv = uv[2*n + 1] - uv[2*m + 1];
            const double x = (xyz[3*n] - xyz[3*m]) / unit, y = (xyz[3*n + 1] - xyz[3*m + 1]) / unit, z = (xyz[3*n + 2] - xyz[3*m + 2]) / unit;
            const double off = du*du + dv*dv - (x*x + y*y + z*z);
            total += off * off;
        }
        return total;
    }
};
// and its slope at the point's place.
struct FlattenSlope {
    FlattenGrid grid; const double* uv; const double* xyz; const uint8_t* valid; double unit; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        double slope[2] = {0, 0};
        const int64_t r = n / grid.columns, c = n % grid.columns;
        if (valid[n]) for (int dr = -1; dr <= 1; ++dr) for (int dc = -1; dc <= 1; ++dc) {
            if ((!dr && !dc) || r + dr < 0 || r + dr >= grid.rows || c + dc < 0 || c + dc >= grid.columns) continue;
            const int64_t m = n + dr * grid.columns + dc;
            if (!valid[m]) continue;
            const double du = uv[2*n] - uv[2*m], dv = uv[2*n + 1] - uv[2*m + 1];
            const double x = (xyz[3*n] - xyz[3*m]) / unit, y = (xyz[3*n + 1] - xyz[3*m + 1]) / unit, z = (xyz[3*n + 2] - xyz[3*m + 2]) / unit;
            const double off = du*du + dv*dv - (x*x + y*y + z*z);
            slope[0] += 4 * off * du; slope[1] += 4 * off * dv;
        }
        out[2*n] = slope[0]; out[2*n + 1] = slope[1];
    }
};
// One Adam step of an unknown: `mean` and `square` the running means of its slope and the slope's square, `c1` and `c2`
// what the means lack of their weights after the steps so far.
struct FlattenAdam {
    const double* slope; double* mean; double* square; double* unknown; double rate, c1, c2;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        const double g = slope[n];
        mean[n] = .9 * mean[n] + .1 * g;
        square[n] = .999 * square[n] + .001 * g * g;
        unknown[n] -= rate * (mean[n] / c1) / (sqrt(square[n] / c2) + 1e-9);
    }
};

struct FlattenOutcome { int levels = 0, steps = 0; double first = 0, last = 0; };

// The flat places of a grid's points, in units of its step (two numbers per point: along the columns, along the rows),
// from the points' own columns and rows. `xyz`: three numbers per point, `valid`: 1 for a placed point. `steps` Adam
// steps of `rate` grid steps at first, less from step to step and nothing at the last. `tell`: the energy as it falls.
template<class B> std::vector<double> flattenPlaces(B& backend, FlattenGrid grid, const std::vector<double>& xyz, const std::vector<uint8_t>& valid,
                                                    double unit, int steps, double rate, FlattenOutcome& outcome, const std::function<void(const std::string&)>& tell = {})
{
    struct Level { FlattenGrid grid; typename B::template Array<double> own, places, slope, mean, square; };
    std::vector<Level> levels;
    for (FlattenGrid g = grid;; g = flattenCoarser(g)) {
        const int64_t numbers = 2 * g.rows * g.columns;
        Level level;
        level.grid = g;
        if (levels.empty()) {
            std::vector<double> start(size_t(numbers), 0.);
            for (int64_t n = 0; n < g.rows * g.columns; ++n) { start[size_t(2*n)] = double(n % g.columns); start[size_t(2*n + 1)] = double(n / g.columns); }
            level.own = backend.upload(start);
        } else level.own = backend.template array<double>(numbers);
        level.places = backend.template array<double>(numbers); level.slope = backend.template array<double>(numbers);
        level.mean = backend.template array<double>(numbers); level.square = backend.template array<double>(numbers);
        const bool last = g.rows <= 2 && g.columns <= 2;
        levels.push_back(std::move(level));
        if (last) break;
    }
    const auto onDevice = backend.upload(xyz);
    const auto placed = backend.upload(valid);
    const int64_t points = grid.rows * grid.columns;
    const auto integrate = [&] {
        for (size_t l = levels.size(); l-- > 0;) {
            auto& level = levels[l];
            const int64_t count = level.grid.rows * level.grid.columns;
            if (l + 1 == levels.size()) backend.each(2 * count, FlattenCopy{level.own.data(), level.places.data()});
            else backend.each(count, FlattenIntegrate{level.grid, levels[l + 1].grid, levels[l + 1].places.data(), level.own.data(), level.places.data()});
        }
    };
    const auto energy = [&] { return .5 * backend.sum(points, FlattenEnergy{grid, levels[0].places.data(), onDevice.data(), placed.data(), unit}); };
    integrate();
    outcome.levels = int(levels.size()); outcome.first = energy();
    double c1 = 1, c2 = 1;
    for (int step = 0; step < steps; ++step) {
        backend.each(points, FlattenSlope{grid, levels[0].places.data(), onDevice.data(), placed.data(), unit, levels[0].slope.data()});
        for (size_t l = 1; l < levels.size(); ++l)
            backend.each(levels[l].grid.rows * levels[l].grid.columns, FlattenRestrict{levels[l - 1].grid, levels[l].grid, levels[l - 1].slope.data(), levels[l].slope.data()});
        c1 *= .9; c2 *= .999;
        const double now = rate * double(steps - step) / double(steps);
        for (auto& level : levels)
            backend.each(2 * level.grid.rows * level.grid.columns, FlattenAdam{level.slope.data(), level.mean.data(), level.square.data(), level.own.data(), now, 1 - c1, 1 - c2});
        integrate();
        if (tell && (step + 1) % 200 == 0) tell("flatten: step " + std::to_string(step + 1) + ", energy " + std::to_string(energy()) + " (at first " + std::to_string(outcome.first) + ")");
    }
    outcome.steps = steps; outcome.last = energy();
    std::vector<double> places;
    backend.download(levels[0].places, places);
    return places;
}

}
