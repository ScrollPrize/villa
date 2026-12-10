#pragma once
// The fit of a grid of points to a level set of a winding field (geometry/WindingSlab.hpp, evenWindingSurface with a
// field), as kernels for the backends of geometry/WindingFieldKernels.hpp: one energy of all the points, lowered
// by Newton steps that are solved for all of them together by conjugate gradients. The energy's curvature along a
// direction is taken from its slope a little way along it, so a step needs the slope alone. Its parts:
//  - the cells' symmetric Dirichlet energy against squares of side `step`: without bound where a cell collapses;
//  - `bend` times the squared second difference of the points along the rows and along the columns, in steps: the
//    cell energy is of each cell's shape alone, so a grid creased or folded on itself has none;
//  - `pull` times the squared distance of each point from the level set, in steps: the field's difference to the
//    level there, windings `spacing` apart. A point where the field has no nodes has none: it goes with the
//    points beside it.
// No point moves farther than a quarter of the step in one Newton step.
#include "geometry/WindingFieldKernels.hpp"

namespace vc::geometry::winding_field {

struct SurfaceFit {
    int64_t rows = 0, columns = 0;
    double step = 0, level = 0, spacing = 0, pull = 0, bend = 0;
    int64_t most = 2000;  // Newton steps
};
struct SurfaceFitOutcome { int64_t steps = 0, iterations = 0; double energy = 0; };

// The cells' and the bending energy of point i of the points x, as its share of the whole, and the whole's slope by it.
struct ShapeSlope {
    int64_t rows, m; double perStep, bend; const double* x; double* slope;
    VC_WINDING_FIELD_FN double operator()(int64_t i) const {
        const int64_t r0 = i / m, c0 = i % m;
        double energy = 0, g[3] = {0, 0, 0};
        for (int64_t r = r0 - 1; r <= r0; ++r) for (int64_t c = c0 - 1; c <= c0; ++c) {
            if (r < 0 || c < 0 || r + 1 >= rows || c + 1 >= m) continue;
            // A corner of the cell with the two sides from it: the point is the corner or the end of a side.
            for (int j = 0; j < 2; ++j) for (int n = 0; n < 2; ++n) {
                const int64_t corner = (r + j)*m + c + n, first = (r + j)*m + c + 1 - n, second = (r + 1 - j)*m + c + n;
                if (i != corner && i != first && i != second) continue;
                double u[3], v[3];
                for (int a = 0; a < 3; ++a) { u[a] = x[3*first + a] - x[3*corner + a]; v[a] = x[3*second + a] - x[3*corner + a]; }
                const double a = (u[0]*u[0] + u[1]*u[1] + u[2]*u[2]) * perStep, b = (u[0]*v[0] + u[1]*v[1] + u[2]*v[2]) * perStep,
                             d = (v[0]*v[0] + v[1]*v[1] + v[2]*v[2]) * perStep, area = a * d - b * b;
                if (!(area > 1e-12)) { energy = HUGE_VAL; continue; }
                // a + d + (a + d) / area - 4 by u and by v.
                const double flat = 1 + 1 / area, steep = (a + d) / (area * area);
                for (int e = 0; e < 3; ++e) {
                    const double byU = 2 * perStep * ((flat - steep * d) * u[e] + steep * b * v[e]), byV = 2 * perStep * ((flat - steep * a) * v[e] + steep * b * u[e]);
                    g[e] += i == corner ? -byU - byV : i == first ? byU : byV;
                }
                if (i == corner) energy += a + d + (a + d) / area - 4;
            }
        }
        // The second differences the point is in: its own and those of the points beside it, along both lines.
        for (int line = 0; line < 2; ++line) {
            const int64_t dr = line, dc = 1 - line;
            for (int at = -1; at <= 1; ++at) {
                const int64_t r = r0 + at * dr, c = c0 + at * dc;
                if (r - dr < 0 || c - dc < 0 || r + dr >= rows || c + dc >= m) continue;
                double squared = 0;
                for (int e = 0; e < 3; ++e) {
                    const double bent = x[3*((r - dr)*m + c - dc) + e] - 2 * x[3*(r*m + c) + e] + x[3*((r + dr)*m + c + dc) + e];
                    g[e] += (at ? 2. : -4.) * bend * perStep * bent;
                    squared += bent * bent;
                }
                if (!at) energy += bend * perStep * squared;
            }
        }
        for (int e = 0; e < 3; ++e) slope[3*i + e] = g[e];
        return energy;
    }
};
// The energy that pulls point i to the level set, its slope, and the field's slope there (none where the field has no nodes).
struct PullSlope {
    Lattice lattice; const double* values; const uint8_t* active; double level, near, pull; const double* x; double* slope; double* rise;
    VC_WINDING_FIELD_FN double operator()(int64_t i) const {
        double value, gradient[3];
        const bool in = sampleField(lattice, values, active, x + 3*i, value, gradient);
        const double far = in ? (value - level) * near : 0.;
        for (int e = 0; e < 3; ++e) { rise[3*i + e] = in ? gradient[e] : 0.; slope[3*i + e] = in ? 2 * pull * far * near * gradient[e] : 0.; }
        return pull * far * far;
    }
};
// Minus the squared length of point i of v: the least of them is the longest.
struct Shortness {
    const double* v;
    VC_WINDING_FIELD_FN double operator()(int64_t i) const { return -(v[3*i]*v[3*i] + v[3*i + 1]*v[3*i + 1] + v[3*i + 2]*v[3*i + 2]); }
};
// The energy's curvature times v at point i: the cells' and the bending part from the slope `probed` a `little` way
// along v, the pulling part from the field's slope (its own curvature left out), and a little of v itself.
struct Curved {
    const double* probed; const double* slope; const double* rise; const double* v; double little, stiff, damping; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t i) const {
        const double along = rise[3*i]*v[3*i] + rise[3*i + 1]*v[3*i + 1] + rise[3*i + 2]*v[3*i + 2];
        for (int e = 0; e < 3; ++e) out[3*i + e] = (probed[3*i + e] - slope[3*i + e]) / little + stiff * along * rise[3*i + e] + damping * v[3*i + e];
    }
};
// Each point's own part of the curvature, inverted: `flat` for the cells and the bending, and the pulling part along
// the field's slope.
struct Precondition {
    const double* rise; const double* v; double flat, stiff; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t i) const {
        const double along = rise[3*i]*v[3*i] + rise[3*i + 1]*v[3*i + 1] + rise[3*i + 2]*v[3*i + 2],
                     steep = rise[3*i]*rise[3*i] + rise[3*i + 1]*rise[3*i + 1] + rise[3*i + 2]*rise[3*i + 2];
        for (int e = 0; e < 3; ++e) out[3*i + e] = v[3*i + e] / flat - stiff * along / (flat * (flat + stiff * steep)) * rise[3*i + e];
    }
};

// Moves the points `xyz` (rows x columns x 3) to the least of the energy.
template<class B> SurfaceFitOutcome fitSurface(B& backend, const Lattice& lattice, const std::vector<double>& fieldValues, const std::vector<uint8_t>& fieldActive,
                                               const SurfaceFit& fit, std::vector<double>& xyz)
{
    const int64_t count = fit.rows * fit.columns, numbers = 3 * count;
    const double perStep = 1 / (fit.step * fit.step), near = fit.spacing / fit.step, stiff = 2 * fit.pull * near * near;
    const double damping = 1e-3 * 16 * perStep, flat = 16 * perStep + 12 * fit.bend * perStep + damping;
    const auto values = backend.upload(fieldValues);
    const auto active = backend.upload(fieldActive);
    auto at = backend.upload(xyz);
    auto slopeShape = backend.template array<double>(numbers), slopePull = backend.template array<double>(numbers), rise = backend.template array<double>(numbers),
         slope = backend.template array<double>(numbers), move = backend.template array<double>(numbers), residual = backend.template array<double>(numbers),
         scaled = backend.template array<double>(numbers), along = backend.template array<double>(numbers), curved = backend.template array<double>(numbers),
         probe = backend.template array<double>(numbers), probed = backend.template array<double>(numbers), trial = backend.template array<double>(numbers),
         unused = backend.template array<double>(numbers), unusedRise = backend.template array<double>(numbers);
    const auto shape = [&](const double* x, double* to) { return backend.sum(count, ShapeSlope{fit.rows, fit.columns, perStep, fit.bend, x, to}); };
    const auto pulled = [&](const double* x, double* to, double* rising) {
        return backend.sum(count, PullSlope{lattice, values.data(), active.data(), fit.level, near, fit.pull, x, to, rising});
    };
    const auto inner = [&](const double* a, const double* b) { return backend.sum(numbers, Dot{a, b}); };
    const auto longest = [&](const double* v) { return std::sqrt(-backend.least(count, Shortness{v})); };
    SurfaceFitOutcome outcome;
    double now = shape(at.data(), slopeShape.data()) + pulled(at.data(), slopePull.data(), rise.data());
    if (!std::isfinite(now)) throw std::runtime_error("the winding surface to fit has a collapsed cell");
    for (;; ++outcome.steps) {
        backend.each(numbers, Combine{slopeShape.data(), 1., slopePull.data(), slope.data()});
        // The Newton step: conjugate gradients on the curvature times the step = minus the slope.
        backend.each(numbers, Fill{move.data(), 0.});
        backend.each(numbers, Combine{move.data(), -1., slope.data(), residual.data()});
        backend.each(count, Precondition{rise.data(), residual.data(), flat, stiff, scaled.data()});
        backend.each(numbers, Copy{scaled.data(), along.data()});
        double sharp = inner(residual.data(), scaled.data());
        const double first = sharp;
        for (int64_t iteration = 0; iteration < 200 && sharp > 1e-4 * first && sharp > 0; ++iteration, ++outcome.iterations) {
            const double reach = longest(along.data());
            if (!(reach > 0)) break;
            const double little = 1e-4 * fit.step / reach;
            backend.each(numbers, Combine{at.data(), little, along.data(), probe.data()});
            shape(probe.data(), probed.data());
            backend.each(count, Curved{probed.data(), slopeShape.data(), rise.data(), along.data(), little, stiff, damping, curved.data()});
            const double bowl = inner(along.data(), curved.data());
            // The energy does not curve up along this direction: the step so far (the first: down the slope).
            if (!(bowl > 0)) { if (!iteration) backend.each(numbers, Copy{along.data(), move.data()}); break; }
            const double far = sharp / bowl;
            backend.each(numbers, Combine{move.data(), far, along.data(), move.data()});
            backend.each(numbers, Combine{residual.data(), -far, curved.data(), residual.data()});
            backend.each(count, Precondition{rise.data(), residual.data(), flat, stiff, scaled.data()});
            const double next = inner(residual.data(), scaled.data());
            backend.each(numbers, Combine{scaled.data(), next / sharp, along.data(), along.data()});
            sharp = next;
        }
        // The longest part of the step that lowers the energy; no point farther than a quarter of the grid's step.
        const double reach = longest(move.data());
        double length = reach > .25 * fit.step ? .25 * fit.step / reach : 1.;
        bool stepped = false;
        for (int halving = 0; halving < 30; ++halving, length *= .5) {
            backend.each(numbers, Combine{at.data(), length, move.data(), trial.data()});
            if (shape(trial.data(), probed.data()) + pulled(trial.data(), unused.data(), unusedRise.data()) < now) { stepped = true; break; }
        }
        const double far = stepped ? length * reach : 0.;
        if (stepped) {
            std::swap(at, trial);
            now = shape(at.data(), slopeShape.data()) + pulled(at.data(), slopePull.data(), rise.data());
        }
        if (far < 1e-3 * fit.step) break;
        if (outcome.steps + 1 == fit.most)
            throw std::runtime_error("the winding surface's fit to the field has not settled in " + std::to_string(fit.most) + " Newton steps: the last moved a point by " +
                                     std::to_string(far) + " voxels");
    }
    outcome.energy = now;
    backend.download(at, xyz);
    return outcome;
}

}
