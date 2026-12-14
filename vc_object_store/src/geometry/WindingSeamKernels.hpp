#pragma once
// The seam of two surfaces of one sheet that share a part of it at different places of their grids (stitchWindingSurfaces,
// geometry/WindingSlab.hpp), on samples of the two (every few points of their grids):
// - the shift: at every sample of the first surface the place of the same point of the sheet on the second one's grid,
//   less its own. It is smooth: held at the nodes of a lattice many samples apart, linear between them, and solved in
//   scale space (lattices from coarse to fine, each from the one before). A round moves every node by the least
//   squares step of the samples around it (the second surface taken as flat around each sample's place on it, so only
//   the part of the distance along that surface counts), smoothed over the nodes beside it.
// - the share: how much of the second surface the joined one takes at every sample, 0 at the first surface's side of the
//   shared part and 1 at the other. It is the least of the sum over neighbouring samples of (apart^2 + floor^2) times
//   their difference in share squared, `apart` being how far the two surfaces are from each other there: the change of
//   the share times that distance is the slope the going over adds to the joined surface, so it goes over fast where
//   the two agree and over a long way where they do not. Solved from the least along each row alone by Jacobi sweeps.
// Passes over the samples for a backend (geometry/WindingFieldKernels.hpp: HostBackend, CudaBackend).
#include "geometry/WindingFieldKernels.hpp"

namespace vc::geometry::winding_field {

struct SeamGrid { int64_t rows = 0, columns = 0; };
// A sampled surface: three numbers per sample, `valid` 1 at a placed one.
struct SeamSamples {
    SeamGrid grid; const double* xyz; const uint8_t* valid;
    // The point at a place between the samples; false where a sample it is between is not placed or off the grid.
    VC_WINDING_FIELD_FN bool at(double row, double column, double* out) const {
        if (!(row >= 0) || !(column >= 0) || row > double(grid.rows - 1) || column > double(grid.columns - 1)) return false;
        const int64_t r = row >= double(grid.rows - 1) ? grid.rows - 2 : int64_t(row), c = column >= double(grid.columns - 1) ? grid.columns - 2 : int64_t(column);
        const double fr = row - double(r), fc = column - double(c);
        out[0] = out[1] = out[2] = 0;
        for (int corner = 0; corner < 4; ++corner) {
            const double weight = (corner & 2 ? fr : 1 - fr) * (corner & 1 ? fc : 1 - fc);
            if (weight == 0) continue;
            const int64_t n = (r + (corner >> 1)) * grid.columns + c + (corner & 1);
            if (!valid[n]) return false;
            for (int k = 0; k < 3; ++k) out[k] += weight * xyz[3*n + k];
        }
        return true;
    }
};
// The nodes of a shift (two numbers per node: rows, columns), `spacing` samples apart; beyond them as at their edge.
struct SeamNodes {
    SeamGrid grid; double spacing; const double* shift;
    VC_WINDING_FIELD_FN void at(double row, double column, double* out) const {
        const double atRow = fmin(fmax(row / spacing, 0.), double(grid.rows - 1)), atColumn = fmin(fmax(column / spacing, 0.), double(grid.columns - 1));
        const int64_t r = atRow >= double(grid.rows - 1) ? grid.rows - 2 : int64_t(atRow), c = atColumn >= double(grid.columns - 1) ? grid.columns - 2 : int64_t(atColumn);
        const double fr = atRow - double(r), fc = atColumn - double(c);
        for (int k = 0; k < 2; ++k)
            out[k] = (1 - fr) * ((1 - fc) * shift[2*(r * grid.columns + c) + k] + fc * shift[2*(r * grid.columns + c + 1) + k]) +
                     fr * ((1 - fc) * shift[2*((r + 1) * grid.columns + c) + k] + fc * shift[2*((r + 1) * grid.columns + c + 1) + k]);
    }
};
inline SeamGrid seamNodeGrid(SeamGrid samples, int64_t spacing) { return {std::max<int64_t>(2, (samples.rows + spacing - 2) / spacing + 1), std::max<int64_t>(2, (samples.columns + spacing - 2) / spacing + 1)}; }

// A node's least squares step of the first surface's samples around it (every `stride`-th, each weighing as near the
// node as it is), and those samples' weight. `ahead`: the second surface's sample column of the
// first's column 0 without a shift.
struct SeamStep {
    SeamSamples a, b; SeamNodes nodes; int64_t stride; double ahead; double* out; double* weight;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        const int64_t R = n / nodes.grid.columns, C = n % nodes.grid.columns, reach = int64_t(nodes.spacing);
        double h00 = 0, h01 = 0, h11 = 0, g0 = 0, g1 = 0, total = 0;
        for (int64_t i = (R * reach - reach) / stride * stride; i < R * reach + reach; i += stride) for (int64_t j = (C * reach - reach) / stride * stride; j < C * reach + reach; j += stride) {
            if (i < 0 || j < 0 || i >= a.grid.rows || j >= a.grid.columns || !a.valid[i * a.grid.columns + j]) continue;
            const double near = (1 - fabs(double(i - R * reach)) / nodes.spacing) * (1 - fabs(double(j - C * reach)) / nodes.spacing);
            if (!(near > 0)) continue;
            double s[2], at[3], up[3], down[3], before[3], after[3];
            nodes.at(double(i), double(j), s);
            const double row = double(i) + s[0], column = double(j) + ahead + s[1], span = double(stride);
            if (!b.at(row, column, at) || !b.at(row - span, column, up) || !b.at(row + span, column, down) || !b.at(row, column - span, before) || !b.at(row, column + span, after)) continue;
            double uu = 0, uv = 0, vv = 0, ue = 0, ve = 0;
            for (int k = 0; k < 3; ++k) {
                const double u = (down[k] - up[k]) / (2 * span), v = (after[k] - before[k]) / (2 * span), e = a.xyz[3*(i * a.grid.columns + j) + k] - at[k];
                uu += u * u; uv += u * v; vv += v * v; ue += u * e; ve += v * e;
            }
            h00 += near * uu; h01 += near * uv; h11 += near * vv; g0 += near * ue; g1 += near * ve; total += near;
        }
        const double ridge = 1e-6 * (h00 + h11) + 1e-30;
        h00 += ridge; h11 += ridge;
        const double det = h00 * h11 - h01 * h01;
        out[2*n] = total > 0 ? (g0 * h11 - g1 * h01) / det : 0.;
        out[2*n + 1] = total > 0 ? (g1 * h00 - g0 * h01) / det : 0.;
        weight[n] = total;
    }
};
// The nodes moved by their steps smoothed: each by the mean of its step and the eight around it (1 2 1 along either
// way) by their samples' weights, so a node without samples goes with those beside it. (The steps are smoothed, not
// the shift: where the samples are, the rounds end at their least squares shift.)
struct SeamMove {
    SeamGrid grid; const double* step; const double* weight; double* shift;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        const int64_t R = n / grid.columns, C = n % grid.columns;
        double sum[2] = {0, 0}, total = 0;
        for (int dr = -1; dr <= 1; ++dr) for (int dc = -1; dc <= 1; ++dc) {
            if (R + dr < 0 || R + dr >= grid.rows || C + dc < 0 || C + dc >= grid.columns) continue;
            const int64_t m = n + dr * grid.columns + dc;
            const double w = double((2 - (dr ? 1 : 0)) * (2 - (dc ? 1 : 0))) * weight[m];
            sum[0] += w * step[2*m]; sum[1] += w * step[2*m + 1]; total += w;
        }
        if (total > 0) { shift[2*n] += sum[0] / total; shift[2*n + 1] += sum[1] / total; }
    }
};
// A finer lattice's nodes from a coarser one's.
struct SeamFiner {
    SeamNodes coarse; SeamGrid fine; double spacing; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { coarse.at(double(n / fine.columns) * spacing, double(n % fine.columns) * spacing, out + 2*n); }
};
// How far the two surfaces are apart at a sample of the first (voxels); -1: only the first is placed there, -2: only
// the second, -3: neither. `b`: the second surface with `fine` of its points per sample (all its points: between
// samples a surface is not as flat as the distance to be told is small).
struct SeamApart {
    SeamSamples a, b; SeamNodes nodes; double ahead, fine; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        const int64_t i = n / a.grid.columns, j = n % a.grid.columns;
        double s[2], at[3];
        nodes.at(double(i), double(j), s);
        const bool second = b.at(fine * (double(i) + s[0]), fine * (double(j) + ahead + s[1]), at);
        if (!a.valid[n]) { out[n] = second ? -2 : -3; return; }
        if (!second) { out[n] = -1; return; }
        double sum = 0;
        for (int k = 0; k < 3; ++k) sum += (a.xyz[3*n + k] - at[k]) * (a.xyz[3*n + k] - at[k]);
        out[n] = sqrt(sum);
    }
};
// What a sample's share is held at (-1: it is free) and what a change of the share costs there. Held: 0 before the
// shared part (`from`: its first column) and where the first surface alone is placed, 1 at the last column and where
// the second alone is.
struct SeamCost {
    SeamGrid grid; const double* apart; int64_t from; double floor;
    VC_WINDING_FIELD_FN double held(int64_t n) const {
        const int64_t j = n % grid.columns;
        if (apart[n] == -2) return 1;
        if (apart[n] == -1 || j <= from) return 0;
        if (j == grid.columns - 1) return 1;
        return -1;
    }
    VC_WINDING_FIELD_FN double cost(int64_t n) const { return (apart[n] > 0 ? apart[n] * apart[n] : 0.) + floor * floor; }
    VC_WINDING_FIELD_FN double between(int64_t n, int64_t m) const { return .5 * (cost(n) + cost(m)); }
};
// The shares of a row at their least along the row alone: between two held samples the share changes from one to the
// next by what the change costs there, inversely.
struct SeamRow {
    SeamCost cost; double* share;
    VC_WINDING_FIELD_FN void operator()(int64_t row) const {
        const int64_t first = row * cost.grid.columns;
        int64_t last = 0;
        share[first] = cost.held(first) < 0 ? 0. : cost.held(first);
        for (int64_t j = 1; j < cost.grid.columns; ++j) {
            const double held = cost.held(first + j);
            if (held < 0 && j + 1 < cost.grid.columns) continue;
            const double to = held < 0 ? share[first + last] : held;
            double whole = 0, part = 0;
            for (int64_t t = last; t < j; ++t) whole += 1 / cost.between(first + t, first + t + 1);
            for (int64_t t = last; t < j; ++t) {
                part += 1 / cost.between(first + t, first + t + 1);
                share[first + t + 1] = share[first + last] + (to - share[first + last]) * part / whole;
            }
            last = j;
        }
    }
};
// One sweep: a free sample's share toward the mean of its neighbours' by the costs between them.
struct SeamSweep {
    SeamCost cost; const double* share; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        const double held = cost.held(n);
        if (held >= 0) { out[n] = held; return; }
        const int64_t i = n / cost.grid.columns, j = n % cost.grid.columns;
        double sum = 0, total = 0;
        if (i > 0) { const double k = cost.between(n, n - cost.grid.columns); sum += k * share[n - cost.grid.columns]; total += k; }
        if (i + 1 < cost.grid.rows) { const double k = cost.between(n, n + cost.grid.columns); sum += k * share[n + cost.grid.columns]; total += k; }
        if (j > 0) { const double k = cost.between(n, n - 1); sum += k * share[n - 1]; total += k; }
        if (j + 1 < cost.grid.columns) { const double k = cost.between(n, n + 1); sum += k * share[n + 1]; total += k; }
        out[n] = .2 * share[n] + .8 * sum / total;
    }
};

// A seam's samples: the first surface's (`a`, its last column the surface's last) and the second's (`b`), `ahead` as SeamStep's.
struct SeamInput { SeamGrid a, b; std::vector<double> aXyz, bXyz; std::vector<uint8_t> aValid, bValid; double ahead = 0; };
// `spacing`: samples between the finest lattice's nodes, `levels` lattices (each twice as coarse as the next) of
// `rounds` rounds; `sweeps` of the share; `floor`: voxels.
struct SeamOptions { int64_t spacing = 8; int levels = 3, rounds = 6, sweeps = 200; double floor = 1; };
// The finest lattice's nodes (their shift in samples) and samples' weights, the shift all nodes share (the median of
// those with samples, to the nearest of `unit`: a whole point of the surfaces' grids), the shared part's first sample
// column, and per sample `apart` (SeamApart) and the share.
struct SeamOutcome { SeamGrid nodes; std::vector<double> shift, weight, apart, share; double plain[2] = {0, 0}; int64_t from = 0; };

// `apartOf`: SeamApart's distances for the outcome so far (its nodes).
template<class B> SeamOutcome solveSeam(B& backend, const SeamInput& in, const SeamOptions& options, double unit, const std::function<std::vector<double>(const SeamOutcome&)>& apartOf)
{
    const auto aXyz = backend.upload(in.aXyz), bXyz = backend.upload(in.bXyz);
    const auto aValid = backend.upload(in.aValid), bValid = backend.upload(in.bValid);
    const SeamSamples a{in.a, aXyz.data(), aValid.data()}, b{in.b, bXyz.data(), bValid.data()};
    SeamOutcome out;
    typename B::template Array<double> shift, weight;
    SeamNodes nodes{};
    for (int level = options.levels - 1; level >= 0; --level) {
        const int64_t spacing = options.spacing << level;
        const SeamGrid grid = seamNodeGrid(in.a, spacing);
        const int64_t count = grid.rows * grid.columns;
        auto finer = backend.template array<double>(2 * count);
        if (level + 1 < options.levels) backend.each(count, SeamFiner{nodes, grid, double(spacing), finer.data()});
        shift = std::move(finer);
        weight = backend.template array<double>(count);
        auto moved = backend.template array<double>(2 * count);
        nodes = SeamNodes{grid, double(spacing), shift.data()};
        for (int round = 0; round < options.rounds; ++round) {
            backend.each(count, SeamStep{a, b, nodes, int64_t(1) << level, in.ahead, moved.data(), weight.data()});
            backend.each(count, SeamMove{grid, moved.data(), weight.data(), shift.data()});
        }
    }
    out.nodes = nodes.grid;
    backend.download(shift, out.shift); backend.download(weight, out.weight);
    for (int k = 0; k < 2; ++k) {
        std::vector<double> with;
        for (size_t n = 0; n < out.weight.size(); ++n) if (out.weight[n] > 0) with.push_back(out.shift[2*n + size_t(k)]);
        if (with.empty()) throw std::runtime_error("the surfaces of a seam share no placed points");
        std::nth_element(with.begin(), with.begin() + ptrdiff_t(with.size() / 2), with.end());
        out.plain[k] = std::round(with[with.size() / 2] / unit) * unit;
    }
    // The shared part: from the second surface's first column on.
    out.from = std::clamp<int64_t>(int64_t(std::ceil(-in.ahead - out.plain[1])), 0, in.a.columns - 2);
    const int64_t samples = in.a.rows * in.a.columns;
    out.apart = apartOf(out);
    const auto apart = backend.upload(out.apart);
    auto share = backend.template array<double>(samples);
    auto next = backend.template array<double>(samples);
    const SeamCost cost{in.a, apart.data(), out.from, options.floor};
    backend.each(in.a.rows, SeamRow{cost, share.data()});
    for (int sweep = 0; sweep < options.sweeps; ++sweep) {
        backend.each(samples, SeamSweep{cost, share.data(), next.data()});
        std::swap(share, next);
    }
    backend.download(share, out.share);
    return out;
}

}
