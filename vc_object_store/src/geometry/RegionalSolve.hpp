#pragma once
// Newton steps solved region by region (two-level Schwarz: the regions do the fine part, a global step the coarse
// one), shared by the winding map's level solve (WindingMapKernels.hpp) and the winding surface fit
// (WindingSurfaceFitKernels.hpp). A region is a block of unknowns; the regions of one colour are a region apart, so
// that their steps do not touch each other, and are solved together in one pass, each on its own: its own conjugate
// gradients (Jacobi preconditioned, stopped on its own), its own damping, length and verdict (it lowers its energy
// by a part of what its model predicts). A region whose full step would gain less than its share of what ends the
// solve settles; one that gains more wakes those beside it. The problem gives: the entries of the regions, its
// curvature times a vector on them (damped per entry), the inverse of the damped diagonal, and per region the
// energy change of a trial and the model's descent and curvature.
#include "geometry/WindingFieldKernels.hpp"

#include <vector>

namespace vc::geometry::winding_field {

// trial = x + the entry's region's length t times the step, on the listed entries.
struct RegionTrial {
    const Index* list; const Index* entryRegion; const double* x; const double* step; const double* t; double* trial;
    VC_WINDING_FIELD_FN void operator()(int64_t i) const { const Index e = list[i]; trial[e] = x[e] + t[entryRegion[i]] * step[e]; }
};
// Every listed entry's damping, its region's.
struct RegionLambda {
    const Index* list; const Index* entryRegion; const double* lambda; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t i) const { out[list[i]] = lambda[entryRegion[i]]; }
};
// x = trial on the entries of the regions whose step is taken.
struct RegionTake {
    const Index* list; const Index* entryRegion; const double* verdict; const double* trial; double* x;
    VC_WINDING_FIELD_FN void operator()(int64_t i) const { if (verdict[2 * entryRegion[i]] > 0) x[list[i]] = trial[list[i]]; }
};
// Per region: the least of its cells' `kept` (a measure that must stay at least `keep`).
struct RegionLeast {
    const Index* cellStart; const double* kept; double* least;
    VC_WINDING_FIELD_FN void operator()(int64_t r) const {
        double m = HUGE_VAL;
        for (Index i = cellStart[r]; i < cellStart[r + 1]; ++i) m = fmin(m, kept[i]);
        least[r] = m;
    }
};
// Per region, the bisection for the longest length (of 1) that keeps `keep` of every cell's distance to the floor:
// started from the full step's `least`, then one halving per call, `t` the next length to try; good holds the answer.
struct RegionBisectStart {
    const double* least; double keep; double* good; double* bad; double* t;
    VC_WINDING_FIELD_FN void operator()(int64_t r) const {
        if (least[r] >= keep) { good[r] = bad[r] = t[r] = 1; return; }
        good[r] = 0; bad[r] = 1; t[r] = .5;
    }
};
struct RegionBisect {
    const double* least; double keep; double* good; double* bad; double* t;
    VC_WINDING_FIELD_FN void operator()(int64_t r) const {
        if (!(good[r] < bad[r])) return;
        (least[r] >= keep ? good : bad)[r] = t[r];
        t[r] = .5 * (good[r] + bad[r]);
    }
};
struct RegionLength {
    const double* good; double* t;
    VC_WINDING_FIELD_FN void operator()(int64_t r) const { t[r] = good[r]; }
};
// Conjugate gradients per region, all regions of a pass at once and without the host: per region its own step
// sizes, Jacobi preconditioned (the inverse of the damped diagonal), stopped on its own. Per region 5 values in
// `state`: r . z, its start, alpha, beta, whether it goes on. Its dot products in regionParts parts first.
constexpr int64_t regionParts = 32;
struct RegionPartDot {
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
struct RegionCgStart {
    const double* part; double* state;
    VC_WINDING_FIELD_FN void operator()(int64_t q) const {
        double* s = state + 5 * q;
        s[0] = s[1] = regionTotal(part, q); s[2] = s[3] = 0; s[4] = s[0] > 0 ? 1. : 0.;
    }
};
struct RegionAlpha {
    const double* part; double* state;
    VC_WINDING_FIELD_FN void operator()(int64_t q) const {
        double* s = state + 5 * q;
        const double pap = regionTotal(part, q);
        if (!(pap > 0)) s[4] = 0;
        s[2] = s[4] > 0 ? s[0] / pap : 0.;
    }
};
// step += alpha p, r -= alpha ap, z = the inverse diagonal times r.
struct RegionUpdate {
    const Index* list; const Index* entryRegion; const double* state; const double* p; const double* ap; const double* inverse;
    double* step; double* r; double* z;
    VC_WINDING_FIELD_FN void operator()(int64_t i) const {
        const Index e = list[i];
        const double alpha = state[5 * entryRegion[i] + 2];
        if (alpha != 0) { step[e] += alpha * p[e]; r[e] -= alpha * ap[e]; }
        z[e] = inverse[e] * r[e];
    }
};
struct RegionBeta {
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
struct RegionDirection {
    const Index* list; const Index* entryRegion; const double* state; const double* z; double* p;
    VC_WINDING_FIELD_FN void operator()(int64_t i) const { const Index e = list[i]; p[e] = z[e] + state[5 * entryRegion[i] + 3] * p[e]; }
};
// Per region: whether its step is taken (it lowers the energy by a part of what its model predicts), and that ratio.
struct RegionJudge {
    const double* sums; const double* t; double* verdict;
    VC_WINDING_FIELD_FN void operator()(int64_t r) const {
        const double length = t[r], change = sums[4 * r], predicted = length * sums[4 * r + 2] - .5 * length * length * sums[4 * r + 3];
        const double ratio = predicted > 0 ? -change / predicted : 0.;
        verdict[2 * r] = length > 0 && predicted > 0 && change < HUGE_VAL && ratio > 1e-4 ? 1. : 0.;
        verdict[2 * r + 1] = ratio;
    }
};


// Conjugate gradients per region on the listed entries (RegionPartDot and on), one recorded iteration replayed; the
// host looks every 8 iterations whether a region goes on. step must be zero on the listed entries; z, p and ap are
// scratch; `parts` holds regionParts x regions, `stateArray` (a backend array) 5 x regions. `apply` (from, to): the damped curvature times
// from, on the listed entries.
struct RegionCgOutcome { int iterations = 0; int64_t unsolved = 0; };
template<class B, class Apply, class State>
RegionCgOutcome regionConjugateGradients(B& backend, int64_t regions, int64_t listed, const Index* list, const Index* entryRegion, const Index* entryStart,
                                         const Apply& apply, const double* inverse, double* r, double* z, double* p, double* ap, double* step,
                                         double* parts, State& stateArray, int most, double tolerance)
{
    double* state = stateArray.data();
    const auto partDot = [&](const double* a, const double* c) { backend.each(regionParts * regions, RegionPartDot{entryStart, list, a, c, parts}); };
    backend.each(listed, Listed<Multiply>{list, Multiply{inverse, r, z}});
    backend.each(listed, Listed<Copy>{list, Copy{z, p}});
    partDot(r, z);
    backend.each(regions, RegionCgStart{parts, state});
    typename B::Recorded iteration;
    backend.record(iteration, [&] {
        apply(p, ap);
        partDot(p, ap);
        backend.each(regions, RegionAlpha{parts, state});
        backend.each(listed, RegionUpdate{list, entryRegion, state, p, ap, inverse, step, r, z});
        partDot(r, z);
        backend.each(regions, RegionBeta{parts, tolerance, state});
        backend.each(listed, RegionDirection{list, entryRegion, state, z, p});
    });
    constexpr int between = 8;
    RegionCgOutcome out;
    out.unsolved = regions;
    std::vector<double> stateHost;
    while (out.iterations < most && out.unsolved > 0) {
        for (int k = 0; k < between; ++k) backend.replay(iteration);
        out.iterations += between;
        backend.download(stateArray, stateHost);
        out.unsolved = 0;
        for (int64_t q = 0; q < regions; ++q) out.unsolved += stateHost[size_t(5 * q + 4)] > 0;
    }
    return out;
}

// The regions on a grid of blocks (along Z one block: a plane): whether each exists and is active; colours (a region
// and the next along any axis differ); the region and those beside it.
struct RegionGrid {
    int64_t grid[3] = {1, 1, 1}, regions = 0, existing = 0;
    std::vector<char> exists, active;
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

// After a pass, per chosen region q (sums: 4 per region, change / energy / descent / curvature at its length; verdict:
// 2 per region, taken / ratio; lengths): its damping as lambda's (a third after a good step, four times after a poor
// or refused one), settled when its full step's predicted drop is below `enough` or its damping past `most`; one
// whose step gained more than `enough` wakes those beside it.
struct RegionSettle { int64_t taken = 0, settled = 0; double drop = 0, lengthSum = 0; };
inline RegionSettle settleRegions(RegionGrid& grid, const std::vector<int64_t>& chosen, const std::vector<double>& sums, const std::vector<double>& lengths,
                                  const std::vector<double>& verdict, double enough, double least, double most, std::vector<double>& lambda)
{
    RegionSettle out;
    for (size_t q = 0; q < chosen.size(); ++q) {
        const size_t region = size_t(chosen[q]);
        const bool ok = verdict[2 * q] > 0;
        const double ratio = verdict[2 * q + 1], full = sums[4 * q + 2] - .5 * sums[4 * q + 3];
        double& own = lambda[region];
        if (ok) {
            ++out.taken; out.drop -= sums[4 * q]; out.lengthSum += lengths[q];
            if (ratio > .75) own = std::max(least, own / 3);
            else if (ratio < .25) own = 4 * own;
            if (-sums[4 * q] > enough) grid.wake(int64_t(region));
        } else
            own = 4 * own;
        const bool done = (ok && full < enough) || own > most;
        grid.active[region] = !done;
        out.settled += done;
    }
    return out;
}

}
