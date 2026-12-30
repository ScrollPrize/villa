#pragma once
// The fit of a grid of points to a level set of a winding field (geometry/WindingSlab.hpp, evenWindingSurface with a
// field), as kernels for the backends of geometry/WindingFieldKernels.hpp: one energy of all the points, lowered
// by Newton steps that are solved for all of them together by conjugate gradients, to a tenth of the slope: the
// energy is not smooth where the field's cells meet, so a closer solve does not save steps. The preconditioner is each
// point's own curvature on the grid and on ever coarser ones (every second row and column) together, so the broad
// shifts along the sheet settle as fast as the fine ones. Its parts:
//  - the cells' symmetric Dirichlet energy against squares of side `step`: without bound where a cell collapses;
//  - `bend` times the squared second difference of the points along the rows and along the columns, in steps: the
//    cell energy is of each cell's shape alone, so a grid creased or folded on itself has none;
//  - `fold` times the folding of every two quads beside each other (foldSlope): next to none for a turn up to a
//    right angle, without bound where a quad lies folded over on the next, whatever the quads' size: a sharp
//    crease is free, a surface folded onto itself is not (its curvature: from the slope's change along the direction);
//  - `pull` times the squared distance of each point from the level set, in steps: the field's difference to the
//    level there, windings `spacing` apart. A point where the field has no nodes has none: it goes with the
//    points beside it. With `reach` (voxels) the pull lets go of a point far from the level set:
//    reach^2 log(1 + distance^2 / reach^2) for the squared distance, the same while near and ever less of a pull
//    past the reach. Where the level set has a shape the grid cannot take without tearing or folding, the points
//    there are left to the grid's shape; everywhere else they are on it.
// In one Newton step no point moves farther than a cell of the field, and none farther than a quarter of the step
// against the next point of its row or column.
#include "geometry/RegionalSolve.hpp"
#include "geometry/WindingFieldKernels.hpp"

#include <functional>
#include <numeric>

namespace vc::geometry::winding_field {

struct SurfaceFit {
    int64_t rows = 0, columns = 0;
    double step = 0, level = 0, spacing = 0, pull = 0, bend = 0;
    double fold = 0, reach = 0;
    double sizeShape = 1, sizeSoft = .2, sizeFirm = 20, sizeBand = .1;  // the cells' size: see cellCost
    double stall = 3e-3;  // settled: the energy fell by less than this share of itself over the last five steps
    int64_t most = 2000;  // Newton steps
    bool stretch = false;  // a whole step is tried at twice the length, and again, while the energy falls
    // The pull does not push a point within the surface (the field's slope is not the surface's normal: by the field's
    // noise the pull would shift the points along the surface, a force that changes from place to place as no step's
    // system knows). Each step a point has a line, the surface's normal through where it is at the step's start, and
    // the pull is the field's at the point's place along that line: an energy for the step, the usual one at its start.
    bool pullLine = false;
    int sweeps = 0;  // region sweeps after each Newton step (see fitSurface); 0: none
    const uint8_t* held = nullptr;  // rows x columns, host: nonzero where a point stays where it is (none: all move)
    // > 0, cells of the field: before a step, a point that moves and has no nodes at its place or that far from it
    // along an axis is at the end of the field's nodes. `grow` is then given those points' places (x, y, z each) and
    // adds nodes to the field (the vectors FieldNodes points at, in place: after those there are) and gives the blocks
    // (numbers in FieldNodes::block) it added nodes to; the fit adds them to its own copy of the field and goes on.
    // A step moves a point by a cell at most. Where the lattice ends (its rim of two cells) does not count, nor does
    // a point that is there at the fit's start or after `grow`: no nodes reach it.
    double edge = 0;
    std::function<std::vector<int64_t>(const std::vector<double>&)> grow;
    const uint8_t* slide = nullptr;  // rows x columns, host: nonzero where a point moves only within the surface (none: freely)
    // rows x columns, host: nonzero where the field pulls a point (none: all); the others have the surface's own terms
    // alone and no part in `edge`. `activity`, when given, is called every eighth step and after the last with the
    // points' places and tells the changes (per point > 0: pulled from here on, < 0: no longer; true: there are some).
    // With `grow`, every point to be pulled has nodes: one without (as the fit starts, or as it comes to be pulled) is
    // given to `grow` like the points at the nodes' end, when the points are looked at or with those, and is pulled
    // from then on.
    const uint8_t* active = nullptr;
    std::function<bool(const std::vector<double>&, std::vector<double>&)> activity;
};
struct SurfaceFitOutcome {
    int64_t steps = 0, iterations = 0; double energy = 0; bool settled = true;
    int64_t grown = 0;  // how often the field's nodes were added to (SurfaceFit::grow)
    // Of the Newton steps: taken whole, taken shortened by the line search, taken as the whole step scaled to the limits,
    // down the slope alone, not taken; and the mean share of the points the per-point limits held back.
    int64_t whole = 0, shortened = 0, scaled = 0, downhill = 0, missed = 0; double limited = 0;
    int64_t stretched = 0;  // taken longer than whole (SurfaceFit::stretch)
    // The region passes, their tiles' steps and of those the ones taken.
    int64_t passes = 0, regionSteps = 0, regionTaken = 0;
};

// The points x, or x and `by` of v.
struct Shifted {
    const double* x; const double* v; double by;
    VC_WINDING_FIELD_FN double operator()(int64_t k, int e) const { return v ? x[3*k + e] + by * v[3*k + e] : x[3*k + e]; }
};
// The quad with the first corner (r, c): its diagonals and their cross product, the normal by the area.
VC_WINDING_FIELD_FN void quadFacing(const Shifted& at, int64_t r, int64_t c, int64_t m, double a[3], double b[3], double n[3])
{
    const int64_t i = r*m + c;
    for (int e = 0; e < 3; ++e) { a[e] = at(i + m + 1, e) - at(i, e); b[e] = at(i + m, e) - at(i + 1, e); }
    n[0] = a[1]*b[2] - a[2]*b[1]; n[1] = a[2]*b[0] - a[0]*b[2]; n[2] = a[0]*b[1] - a[1]*b[0];
}
// The folding energy's slope by point i, added to g: `fold` times -log(1 - u^3) of every two quads beside each
// other, u = (1 - cos of the turn between them) / 2: next to none up to a right angle (0.13 there), without bound
// where one quad lies folded on the other, and the same whatever the quads' size.
// `energy`, if given, has point i's share added: of the quad it is the first corner of with the next of its row and column.
// `most`, if given, is raised to the largest u of the quads the slope is of.
VC_WINDING_FIELD_FN void foldSlope(int64_t rows, int64_t m, int64_t i, double fold, const Shifted& at, double g[3], double* energy, double* most = nullptr)
{
    const int64_t r0 = i / m, c0 = i % m;
    for (int64_t r = r0 - 1; r <= r0; ++r) for (int64_t c = c0 - 1; c <= c0; ++c) {
        if (r < 0 || c < 0 || r + 1 >= rows || c + 1 >= m) continue;
        double a[3], b[3], n[3], a2[3], b2[3], n2[3];
        quadFacing(at, r, c, m, a, b, n);
        const double size = sqrt(n[0]*n[0] + n[1]*n[1] + n[2]*n[2]);
        if (!(size > 0)) continue;
        for (int side = 0; side < 4; ++side) {
            const int64_t nr = r + (side == 0 ? -1 : side == 1 ? 1 : 0), nc = c + (side == 2 ? -1 : side == 3 ? 1 : 0);
            if (nr < 0 || nc < 0 || nr + 1 >= rows || nc + 1 >= m) continue;
            quadFacing(at, nr, nc, m, a2, b2, n2);
            const double size2 = sqrt(n2[0]*n2[0] + n2[1]*n2[1] + n2[2]*n2[2]);
            if (!(size2 > 0)) continue;
            const double turn = (n[0]*n2[0] + n[1]*n2[1] + n[2]*n2[2]) / (size * size2), u = .5 * (1 - turn), left = 1 - u*u*u;
            if (most && u > *most) *most = u;
            const bool own = energy && r == r0 && c == c0 && (side == 1 || side == 3);
            if (!(left > 1e-9)) { if (own) *energy = HUGE_VAL; continue; }
            if (own) *energy += -fold * log(left);
            // The turn by this quad's normal, then by its diagonals.
            double t[3];
            for (int e = 0; e < 3; ++e) t[e] = (n2[e] / size2 - turn * n[e] / size) / size;
            const double byA[3] = {b[1]*t[2] - b[2]*t[1], b[2]*t[0] - b[0]*t[2], b[0]*t[1] - b[1]*t[0]},
                         byB[3] = {t[1]*a[2] - t[2]*a[1], t[2]*a[0] - t[0]*a[2], t[0]*a[1] - t[1]*a[0]};
            const double rise = -.5 * fold * 3 * u*u / left;
            const int64_t q = r*m + c;
            for (int e = 0; e < 3; ++e) g[e] += rise * (i == q ? -byA[e] : i == q + m + 1 ? byA[e] : i == q + m ? byB[e] : -byB[e]);
        }
    }
}
// The cost of a cell corner with the sides u and v, of a = |u|^2, b = u.v, d = |v|^2 in units of the step and
// area = a d - b^2 (the squared area), and its first and second derivatives by a, b and d. Two parts. The shape:
// `shape` times 2 ((a + d) / sqrt(area) - 2), zero for a square corner of any size, without bound where the cell collapses to a
// line. The size, of t = the logarithm of the area over the step's: soft t^2, and firm (|t| - limit)^2 more past
// the limit, the area of a cell with sides `band` longer than the step. So a cell keeps its shape but gives in
// size, cheaply up to the band: the sheet's surface comes from many cells, each a little.
struct CellWeights { double shape, soft, firm, limit; };
struct CellCost { double e, a, b, d, aa, ab, ad, bb, bd, dd; };
VC_WINDING_FIELD_FN CellCost cellCost(double a, double b, double d, double area, CellWeights w) {
    // (Reciprocals once: a division costs many multiplications on the device, and every point's curvature takes 12 corners.)
    const double q = sqrt(area), perArea = 1 / area, perQ = q * perArea, perQ3 = perQ * perArea, perQ5 = perQ3 * perArea, sum = a + d;
    CellCost c;
    const double k = 2 * w.shape;
    c.e = k * (sum * perQ - 2);
    c.a = k * (perQ - .5 * sum * d * perQ3); c.d = k * (perQ - .5 * sum * a * perQ3); c.b = k * sum * b * perQ3;
    c.aa = k * (-d * perQ3 + .75 * sum * d * d * perQ5); c.dd = k * (-a * perQ3 + .75 * sum * a * a * perQ5); c.ad = k * (-sum * perQ3 + .75 * sum * a * d * perQ5);
    c.ab = k * (b * perQ3 - 1.5 * sum * d * b * perQ5); c.bd = k * (b * perQ3 - 1.5 * sum * a * b * perQ5); c.bb = k * (sum * perQ3 + 3 * sum * b * b * perQ5);
    const double t = .5 * log(area), over = fabs(t) - w.limit, past = over > 0 ? over : 0.;
    const double first = 2 * w.soft * t + 2 * w.firm * (t > 0 ? past : -past), second = 2 * w.soft + (over > 0 ? 2 * w.firm : 0.);
    const double ta = .5 * d * perArea, tb = -b * perArea, td = .5 * a * perArea, perArea2 = perArea * perArea;
    c.e += w.soft * t * t + w.firm * past * past;
    c.a += first * ta; c.b += first * tb; c.d += first * td;
    c.aa += second * ta * ta - first * .5 * d * d * perArea2; c.ab += second * ta * tb + first * d * b * perArea2;
    c.ad += second * ta * td + first * (.5 * perArea - .5 * a * d * perArea2); c.bb += second * tb * tb - first * (perArea + 2 * b * b * perArea2);
    c.bd += second * tb * td + first * a * b * perArea2; c.dd += second * td * td - first * .5 * a * a * perArea2;
    return c;
}
// The cells' and the bending energy of point i of the points x, as its share of the whole, and the whole's slope by it.
// Both to arrays: summed, a kernel runs many points on one thread.
struct ShapeSlope {
    int64_t rows, m; double perStep, bend, fold; CellWeights cells; const double* x; double* slope; double* share;
    VC_WINDING_FIELD_FN void operator()(int64_t i) const {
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
                const CellCost cost = cellCost(a, b, d, area, cells);
                for (int e = 0; e < 3; ++e) {
                    const double byU = 2 * perStep * (cost.a * u[e] + .5 * cost.b * v[e]), byV = 2 * perStep * (cost.d * v[e] + .5 * cost.b * u[e]);
                    g[e] += i == corner ? -byU - byV : i == first ? byU : byV;
                }
                if (i == corner) energy += cost.e;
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
        if (fold > 0) foldSlope(rows, m, i, fold, Shifted{x, nullptr, 0.}, g, &energy);
        for (int e = 0; e < 3; ++e) slope[3*i + e] = g[e];
        share[i] = energy;
    }
};
// Whether point i is in the field (with `among`: and was so there).
struct InField {
    Lattice lattice; Places places; const double* values; const double* x; double* out; const double* among = nullptr;
    VC_WINDING_FIELD_FN void operator()(int64_t i) const {
        double value, gradient[3];
        out[i] = (!among || among[i] > 0) && sampleField(lattice, places, values, x + 3*i, value, gradient) ? 1. : 0.;
    }
};
// 1 where point i moves and the field's nodes end at it or within `cells` cells of it along an axis (SurfaceFit::edge).
struct AtEdge {
    Lattice lattice; Places places; const double* values; const uint8_t* held; const double* x; double cells; const double* active = nullptr;
    VC_WINDING_FIELD_FN double operator()(int64_t i) const {
        if ((held && held[i]) || (active && !(active[i] > 0))) return 0.;
        for (int probe = 0; probe < 7; ++probe) {
            double p[3] = {x[3*i], x[3*i + 1], x[3*i + 2]}, value, gradient[3];
            if (probe) p[(probe - 1) / 2] += (probe & 1 ? 1. : -1.) * cells * lattice.cell;
            if (sampleField(lattice, places, values, p, value, gradient)) continue;
            bool beyond = false;
            for (int a = 0; a < 3; ++a) {
                const double g = a == 2 ? lattice.layer(p[a]) : (p[a] - lattice.origin[a]) / lattice.cell;
                beyond = beyond || !(g >= 2) || !(g < double(lattice.shape[a] - 3));  // the lattice's rim has no nodes
            }
            if (!beyond) return 1.;
        }
        return 0.;
    }
};
// AtEdge of every point, and of the points that `start` has none at.
struct MarkEdge { AtEdge of; double* out; VC_WINDING_FIELD_FN void operator()(int64_t i) const { out[i] = of(i); } };
struct NewEdge { AtEdge of; const double* start; VC_WINDING_FIELD_FN double operator()(int64_t i) const { return start[i] > 0 ? 0. : of(i); } };
struct MarkNewEdge { NewEdge of; double* out; VC_WINDING_FIELD_FN void operator()(int64_t i) const { out[i] = of(i); } };
// SurfaceFit::activity's changes: a point that is pulled from here on is, where the field has nodes (else it is
// `wanting` them); one that is not, is not.
struct Activate {
    Lattice lattice; Places places; const double* values; const double* x; const double* change; double* active; double* pulled; double* wanting;
    VC_WINDING_FIELD_FN void operator()(int64_t i) const {
        if (change[i] < 0) { active[i] = 0; pulled[i] = 0; wanting[i] = 0; }
        else if (change[i] > 0) {
            double value, gradient[3];
            active[i] = 1;
            pulled[i] = sampleField(lattice, places, values, x + 3*i, value, gradient) ? 1. : 0.;
            wanting[i] = 1 - pulled[i];
        }
    }
};
// The points that are to be pulled and are not (the field has no nodes for them): wanting.
struct Want {
    const double* active; const double* pulled; double* wanting;
    VC_WINDING_FIELD_FN void operator()(int64_t i) const { wanting[i] = active[i] > 0 && !(pulled[i] > 0) ? 1. : 0.; }
};
// The wanting points the field has nodes for now: pulled.
struct Admit {
    Lattice lattice; Places places; const double* values; const double* x; double* wanting; double* pulled;
    VC_WINDING_FIELD_FN void operator()(int64_t i) const {
        double value, gradient[3];
        if (wanting[i] > 0 && sampleField(lattice, places, values, x + 3*i, value, gradient)) { pulled[i] = 1; wanting[i] = 0; }
    }
};
// The points nodes are asked for (marked in either), and the places of the listed ones.
struct AskFor {
    const double* a; const double* b; Index* out;
    VC_WINDING_FIELD_FN void operator()(int64_t i) const { out[i] = (a && a[i] > 0) || (b && b[i] > 0) ? 1 : 0; }
};
struct Asked { const Index* mark; VC_WINDING_FIELD_FN double operator()(int64_t i) const { return double(mark[i]); } };
struct PlacesOf {
    const Index* list; const double* x; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { for (int a = 0; a < 3; ++a) out[3*n + a] = x[3*int64_t(list[n]) + a]; }
};
// The energy that pulls point i to the level set, its slope, and the field's slope there (none where the field has no nodes).
struct PullSlope {
    Lattice lattice; Places places; const double* values; double level, near, pull, reach; const double* pulled; const double* x; double* slope; double* rise; double* share;
    const double* anchor = nullptr; const double* line = nullptr;  // SurfaceFit::pullLine: the points' lines
    VC_WINDING_FIELD_FN void operator()(int64_t i) const {
        double value, gradient[3], place[3] = {x[3*i], x[3*i + 1], x[3*i + 2]};
        if (line) {
            double along = 0;
            for (int e = 0; e < 3; ++e) along += (x[3*i + e] - anchor[3*i + e]) * line[3*i + e];
            for (int e = 0; e < 3; ++e) place[e] = anchor[3*i + e] + along * line[3*i + e];
        }
        const bool in = pulled[i] > 0 && sampleField(lattice, places, values, place, value, gradient);
        if (line && in) {
            const double along = gradient[0] * line[3*i] + gradient[1] * line[3*i + 1] + gradient[2] * line[3*i + 2];
            for (int e = 0; e < 3; ++e) gradient[e] = along * line[3*i + e];
        }
        const double far = in ? (value - level) * near : 0.;
        // `reach` in steps. What is left of the pull there; the field's slope carries its root, so that the
        // pull's curvature (the slope's products) has it too.
        const double held = reach > 0 ? 1 / (1 + far * far / (reach * reach)) : 1.;
        for (int e = 0; e < 3; ++e) { rise[3*i + e] = in ? sqrt(held) * gradient[e] : 0.; slope[3*i + e] = in ? 2 * pull * held * far * near * gradient[e] : 0.; }
        share[i] = reach > 0 ? pull * reach * reach * log(1 + far * far / (reach * reach)) : pull * far * far;
    }
};
// The sum of two arrays' entries i.
// 1 where point i's allowance holds it back.
struct HeldBack {
    const double* share;
    VC_WINDING_FIELD_FN double operator()(int64_t i) const { return share[i] < 1 ? 1. : 0.; }
};
struct Both {
    const double* a; const double* b;
    VC_WINDING_FIELD_FN double operator()(int64_t i) const { return a[i] + b[i]; }
};
// Minus the squared length of point i of v: the least of them is the longest.
struct Shortness {
    const double* v;
    VC_WINDING_FIELD_FN double operator()(int64_t i) const { return -(v[3*i]*v[3*i] + v[3*i + 1]*v[3*i + 1] + v[3*i + 2]*v[3*i + 2]); }
};
// The folding's slope at point i of x, and whether its curvature counts there: some quad it is of is turned against
// the next by u of at least `least` (below, the folding's curvature is next to none beside the cells').
struct FoldBase {
    int64_t rows, m; double fold, least; const double* x; double* slope; double* counts;
    VC_WINDING_FIELD_FN void operator()(int64_t i) const {
        double g[3] = {0, 0, 0}, most = 0;
        foldSlope(rows, m, i, fold, Shifted{x, nullptr, 0.}, g, nullptr, &most);
        for (int e = 0; e < 3; ++e) slope[3*i + e] = g[e];
        counts[i] = most >= least ? 1. : 0.;
    }
};
// The energy's curvature times v at point i: the cells' and the bending part as ShapeSlope's slope
// changes along v, the pulling part from the field's slope (its own curvature left out), and `damping` of v itself.
struct Curved {
    int64_t rows, m; double perStep, bend, fold, nudge; CellWeights cells; const double* x; const double* rise; const double* v; double stiff, damping; double* out;
    // The folding's nudge per point instead: a thousandth of a voxel for the point of its quads' stencil that goes
    // farthest along v.
    bool local = false;
    // With FoldBase's slope and counts at x: the folding's curvature only where it counts, from the slope a nudge ahead.
    const double* foldSlopes = nullptr; const double* foldCounts = nullptr;
    VC_WINDING_FIELD_FN void operator()(int64_t i) const {
        const int64_t r0 = i / m, c0 = i % m;
        double g[3] = {0, 0, 0};
        for (int64_t r = r0 - 1; r <= r0; ++r) for (int64_t c = c0 - 1; c <= c0; ++c) {
            if (r < 0 || c < 0 || r + 1 >= rows || c + 1 >= m) continue;
            for (int j = 0; j < 2; ++j) for (int n = 0; n < 2; ++n) {
                const int64_t corner = (r + j)*m + c + n, first = (r + j)*m + c + 1 - n, second = (r + 1 - j)*m + c + n;
                if (i != corner && i != first && i != second) continue;
                double u[3], w[3], du[3], dw[3];
                for (int e = 0; e < 3; ++e) {
                    u[e] = x[3*first + e] - x[3*corner + e]; w[e] = x[3*second + e] - x[3*corner + e];
                    du[e] = v[3*first + e] - v[3*corner + e]; dw[e] = v[3*second + e] - v[3*corner + e];
                }
                const double a = (u[0]*u[0] + u[1]*u[1] + u[2]*u[2]) * perStep, b = (u[0]*w[0] + u[1]*w[1] + u[2]*w[2]) * perStep,
                             d = (w[0]*w[0] + w[1]*w[1] + w[2]*w[2]) * perStep, area = a * d - b * b;
                if (!(area > 1e-12)) continue;
                const double da = 2 * (u[0]*du[0] + u[1]*du[1] + u[2]*du[2]) * perStep, dd = 2 * (w[0]*dw[0] + w[1]*dw[1] + w[2]*dw[2]) * perStep,
                             db = (u[0]*dw[0] + u[1]*dw[1] + u[2]*dw[2] + w[0]*du[0] + w[1]*du[1] + w[2]*du[2]) * perStep;
                const CellCost cost = cellCost(a, b, d, area, cells);
                const double byA = cost.aa * da + cost.ab * db + cost.ad * dd, byB = cost.ab * da + cost.bb * db + cost.bd * dd, byD = cost.ad * da + cost.bd * db + cost.dd * dd;
                for (int e = 0; e < 3; ++e) {
                    const double byU = 2 * perStep * (byA * u[e] + cost.a * du[e] + .5 * byB * w[e] + .5 * cost.b * dw[e]),
                                 byV = 2 * perStep * (byD * w[e] + cost.d * dw[e] + .5 * byB * u[e] + .5 * cost.b * du[e]);
                    g[e] += i == corner ? -byU - byV : i == first ? byU : byV;
                }
            }
        }
        for (int line = 0; line < 2; ++line) {
            const int64_t dr = line, dc = 1 - line;
            for (int at = -1; at <= 1; ++at) {
                const int64_t r = r0 + at * dr, c = c0 + at * dc;
                if (r - dr < 0 || c - dc < 0 || r + dr >= rows || c + dc >= m) continue;
                for (int e = 0; e < 3; ++e)
                    g[e] += (at ? 2. : -4.) * bend * perStep * (v[3*((r - dr)*m + c - dc) + e] - 2 * v[3*(r*m + c) + e] + v[3*((r + dr)*m + c + dc) + e]);
            }
        }
        double h = nudge;
        if (fold > 0 && local) {
            double most = 0;
            for (int64_t r = r0 - 2; r <= r0 + 2; ++r) for (int64_t c = c0 - 2; c <= c0 + 2; ++c) {
                if (r < 0 || c < 0 || r >= rows || c >= m) continue;
                const double* q = v + 3*(r*m + c);
                most = fmax(most, q[0]*q[0] + q[1]*q[1] + q[2]*q[2]);
            }
            h = most > 0 ? 1e-3 / sqrt(most) : 0.;
        }
        if (fold > 0 && h > 0 && foldSlopes) {
            if (foldCounts[i] > 0) {
                double ahead[3] = {0, 0, 0};
                foldSlope(rows, m, i, fold, Shifted{x, v, h}, ahead, nullptr);
                for (int e = 0; e < 3; ++e) g[e] += (ahead[e] - foldSlopes[3*i + e]) / h;
            }
        } else if (fold > 0 && h > 0) {
            double ahead[3] = {0, 0, 0}, behind[3] = {0, 0, 0};
            foldSlope(rows, m, i, fold, Shifted{x, v, h}, ahead, nullptr);
            foldSlope(rows, m, i, fold, Shifted{x, v, -h}, behind, nullptr);
            for (int e = 0; e < 3; ++e) g[e] += (ahead[e] - behind[e]) / (2 * h);
        }
        const double along = rise[3*i]*v[3*i] + rise[3*i + 1]*v[3*i + 1] + rise[3*i + 2]*v[3*i + 2];
        for (int e = 0; e < 3; ++e) out[3*i + e] = g[e] + stiff * along * rise[3*i + e] + damping * v[3*i + e];
    }
};
// Minus the squared most that point i of v moves against the next point of its row and of its column.
struct Strain {
    int64_t rows, m; const double* v;
    VC_WINDING_FIELD_FN double operator()(int64_t i) const {
        double most = 0;
        for (int line = 0; line < 2; ++line) {
            const int64_t next = line ? (i / m + 1 < rows ? i + m : i) : (i % m + 1 < m ? i + 1 : i);
            double squared = 0;
            for (int e = 0; e < 3; ++e) squared += (v[3*next + e] - v[3*i + e]) * (v[3*next + e] - v[3*i + e]);
            if (squared > most) most = squared;
        }
        return -most;
    }
};
// v with the held points' parts zero.
// How much of its move point i may take: no farther than `most`, and no farther than `strained` against a point beside it.
struct Allowance {
    int64_t rows, m; double most, strained; const double* v; double* share;
    VC_WINDING_FIELD_FN void operator()(int64_t i) const {
        double f = 1;
        const double own = sqrt(v[3*i]*v[3*i] + v[3*i + 1]*v[3*i + 1] + v[3*i + 2]*v[3*i + 2]);
        if (own > most) f = most / own;
        const int64_t r = i / m, c = i % m;
        const int64_t beside[4] = {c > 0 ? i - 1 : i, c + 1 < m ? i + 1 : i, r > 0 ? i - m : i, r + 1 < rows ? i + m : i};
        for (const int64_t j : beside) {
            double squared = 0;
            for (int e = 0; e < 3; ++e) squared += (v[3*j + e] - v[3*i + e]) * (v[3*j + e] - v[3*i + e]);
            if (squared > strained * strained) f = fmin(f, strained / sqrt(squared));
        }
        share[i] = f;
    }
};
// How much of its move point i keeps: a quarter where the energy's shares of the points up to `reach` around it
// rise together (`risen`: each point's share after the move less before it), all elsewhere;
struct Spared {
    int64_t rows, m, reach; const double* risen; double* keep;
    VC_WINDING_FIELD_FN void operator()(int64_t i) const {
        const int64_t r0 = i / m, c0 = i % m;
        double sum = 0;
        for (int64_t r = r0 - reach; r <= r0 + reach; ++r) for (int64_t c = c0 - reach; c <= c0 + reach; ++c)
            if (r >= 0 && c >= 0 && r < rows && c < m) sum += risen[r*m + c];
        keep[i] = sum <= 0 ? 1. : .25;
    }
};
// that faded: no more than `by` above the points beside it;
struct Faded {
    int64_t rows, m; double by; const double* in; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t i) const {
        const int64_t r = i / m, c = i % m;
        double f = in[i];
        if (c > 0) f = fmin(f, in[i - 1] + by);
        if (c + 1 < m) f = fmin(f, in[i + 1] + by);
        if (r > 0) f = fmin(f, in[i - m] + by);
        if (r + 1 < rows) f = fmin(f, in[i + m] + by);
        out[i] = f;
    }
};
// and the move with it.
struct Kept {
    const double* keep; double* v;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { v[n] *= keep[n / 3]; }
};
// The move limited to the least allowance of the point and those beside it (so that the allowance changes gently).
struct Allowed {
    int64_t rows, m; const double* share; const double* v; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const {
        const int64_t i = n / 3, r = i / m, c = i % m;
        double f = share[i];
        if (c > 0) f = fmin(f, share[i - 1]);
        if (c + 1 < m) f = fmin(f, share[i + 1]);
        if (r > 0) f = fmin(f, share[i - m]);
        if (r + 1 < rows) f = fmin(f, share[i + m]);
        out[n] = f * v[n];
    }
};
struct Hold {
    const uint8_t* held; double* v;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { if (held[n / 3]) v[n] = 0; }
};
// The unit normal of the grid's surface at the points marked `slide` (none: at all), zero at every other point, and
// a direction without its part along that normal.
struct SlideNormal {
    int64_t rows, columns; const uint8_t* slide; const double* at; double* normal;
    VC_WINDING_FIELD_FN void operator()(int64_t i) const {
        double n[3] = {0, 0, 0};
        if (!slide || slide[i]) {
            const int64_t r = i / columns, c = i % columns;
            const int64_t a = c > 0 ? i - 1 : i, b = c + 1 < columns ? i + 1 : i, d = r > 0 ? i - columns : i, e = r + 1 < rows ? i + columns : i;
            double u[3], v[3];
            for (int k = 0; k < 3; ++k) { u[k] = at[3 * b + k] - at[3 * a + k]; v[k] = at[3 * e + k] - at[3 * d + k]; }
            n[0] = u[1] * v[2] - u[2] * v[1]; n[1] = u[2] * v[0] - u[0] * v[2]; n[2] = u[0] * v[1] - u[1] * v[0];
            const double length = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
            for (int k = 0; k < 3; ++k) n[k] = length > 0 ? n[k] / length : 0.;
        }
        for (int k = 0; k < 3; ++k) normal[3 * i + k] = n[k];
    }
};
struct Tangent {
    const double* normal; double* v;
    VC_WINDING_FIELD_FN void operator()(int64_t i) const {
        const double along = v[3 * i] * normal[3 * i] + v[3 * i + 1] * normal[3 * i + 1] + v[3 * i + 2] * normal[3 * i + 2];
        for (int k = 0; k < 3; ++k) v[3 * i + k] -= along * normal[3 * i + k];
    }
};
// The step and what is left of the slope after `far` along the direction.
struct Advance {
    const double* along; const double* curved; double far; double* move; double* residual;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { move[n] += far * along[n]; residual[n] -= far * curved[n]; }
};
// The next direction.
struct Veer {
    const double* scaled; double ratio; double* along;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { along[n] = scaled[n] + ratio * along[n]; }
};
// The grids of the preconditioner: each has every second row and column of the one before, and a point of the finer
// grid is its coarser point or midway between the two beside it (the last of an even count: its one). `share` is
// the part of the finer point `fine` that the coarser point `coarse` of `coarser` has.
VC_WINDING_FIELD_FN double share(int64_t fine, int64_t coarse, int64_t coarser)
{
    if (fine % 2 == 0) return fine / 2 == coarse ? 1. : 0.;
    if (fine / 2 + 1 >= coarser) return fine / 2 == coarse ? 1. : 0.;
    return fine / 2 == coarse || fine / 2 + 1 == coarse ? .5 : 0.;
}
// The products of the field's slope at point i with itself: the pulling part of the point's own curvature.
struct Steepness {
    const double* rise; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t i) const {
        const double* g = rise + 3*i;
        out[6*i] = g[0]*g[0]; out[6*i + 1] = g[1]*g[1]; out[6*i + 2] = g[2]*g[2]; out[6*i + 3] = g[0]*g[1]; out[6*i + 4] = g[0]*g[2]; out[6*i + 5] = g[1]*g[2];
    }
};
// Point j of the coarser grid from the finer grid's points it has a share of: their `parts` numbers by the shares
// (by the squared shares: a point's own curvature).
struct Coarser {
    int64_t rows, m, rowsCoarse, mCoarse; int parts; bool squared; const double* fine; double* coarse;
    VC_WINDING_FIELD_FN void operator()(int64_t j) const {
        const int64_t r = j / mCoarse, c = j % mCoarse;
        double sum[6] = {0, 0, 0, 0, 0, 0};
        for (int64_t fr = 2*r - 1; fr <= 2*r + 1; ++fr) for (int64_t fc = 2*c - 1; fc <= 2*c + 1; ++fc) {
            if (fr < 0 || fc < 0 || fr >= rows || fc >= m) continue;
            double weight = share(fr, r, rowsCoarse) * share(fc, c, mCoarse);
            if (squared) weight *= weight;
            for (int e = 0; e < parts; ++e) sum[e] += weight * fine[parts*(fr*m + fc) + e];
        }
        for (int e = 0; e < parts; ++e) coarse[parts*j + e] = sum[e];
    }
};
// The preconditioner on one grid: point i's own part of the curvature (`flat` for the cells and the bending, `stiff`
// times `steep` for the pull) inverted on `v`, and the same of the coarser grid `under` (if any) spread to the point.
struct Precondition {
    int64_t rows, m, rowsCoarse, mCoarse; const double* steep; const double* v; const double* under; double flat, stiff; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t i) const {
        const double* s = steep + 6*i; const double* b = v + 3*i;
        const double xx = flat + stiff*s[0], yy = flat + stiff*s[1], zz = flat + stiff*s[2], xy = stiff*s[3], xz = stiff*s[4], yz = stiff*s[5];
        const double cxx = yy*zz - yz*yz, cxy = xz*yz - xy*zz, cxz = xy*yz - xz*yy, cyy = xx*zz - xz*xz, cyz = xy*xz - xx*yz, czz = xx*yy - xy*xy;
        const double det = xx*cxx + xy*cxy + xz*cxz;
        double z[3] = {(cxx*b[0] + cxy*b[1] + cxz*b[2]) / det, (cxy*b[0] + cyy*b[1] + cyz*b[2]) / det, (cxz*b[0] + cyz*b[1] + czz*b[2]) / det};
        if (under) {
            const int64_t r = i / m, c = i % m;
            for (int64_t cr = r / 2; cr <= r / 2 + 1 && cr < rowsCoarse; ++cr) for (int64_t cc = c / 2; cc <= c / 2 + 1 && cc < mCoarse; ++cc) {
                const double weight = share(r, cr, rowsCoarse) * share(c, cc, mCoarse);
                if (weight != 0) for (int e = 0; e < 3; ++e) z[e] += weight * under[3*(cr*mCoarse + cc) + e];
            }
        }
        for (int e = 0; e < 3; ++e) out[3*i + e] = z[e];
    }
};

// out = -(a + b)
struct Negated {
    const double* a; const double* b; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t n) const { out[n] = -(a[n] + b[n]); }
};
// Per region t: the sum of a + b over its points list[start[t] .. start[t+1]).
struct TileSum {
    const Index* list; const Index* start; const double* a; const double* b; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t t) const {
        double total = 0;
        for (Index k = start[t]; k < start[t + 1]; ++k) total += a[list[k]] + b[list[k]];
        out[t] = total;
    }
};
// The diagonal of point i's own curvature (the preconditioner's finest grid's), per entry.
struct PointDiagonal {
    const double* steep; double flat, stiff; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t i) const { for (int e = 0; e < 3; ++e) out[3*i + e] = flat + stiff * steep[6*i + e]; }
};
// The listed entries damped by their own lambda: to += lambda diag from.
struct RegionDamp {
    const Index* list; const double* lambda; const double* diagonal; const double* from; double* to;
    VC_WINDING_FIELD_FN void operator()(int64_t i) const { const Index e = list[i]; to[e] += lambda[e] * diagonal[e] * from[e]; }
};
// The inverse of the listed entries' damped diagonal.
struct RegionInverse {
    const Index* list; const double* lambda; const double* diagonal; double* inverse;
    VC_WINDING_FIELD_FN void operator()(int64_t i) const { const Index e = list[i]; inverse[e] = 1 / ((1 + lambda[e]) * diagonal[e]); }
};
// Per region: the energy's change by its step (with the halo: now -> next), its energy now, the model's descent
// (b . step) and curvature (step . H step).
struct FitRegionSums {
    const Index* entryStart; const Index* list; const double* now; const double* next; const double* b; const double* step; const double* curved; double* out;
    VC_WINDING_FIELD_FN void operator()(int64_t r) const {
        double descent = 0, curvature = 0;
        for (Index i = entryStart[r]; i < entryStart[r + 1]; ++i) { const Index e = list[i]; descent += b[e] * step[e]; curvature += step[e] * curved[e]; }
        out[4 * r] = next[r] - now[r]; out[4 * r + 1] = now[r]; out[4 * r + 2] = descent; out[4 * r + 3] = curvature;
    }
};

// Moves the points `xyz` (rows x columns x 3) to the least of the energy.
template<class B> SurfaceFitOutcome fitSurface(B& backend, const FieldNodes& field, const SurfaceFit& fit, std::vector<double>& xyz)
{
    const Lattice& lattice = field.lattice;
    const int64_t count = fit.rows * fit.columns, numbers = 3 * count;
    const double perStep = 1 / (fit.step * fit.step), near = fit.spacing / fit.step, stiff = 2 * fit.pull * near * near;
    const CellWeights cells{fit.sizeShape, fit.sizeSoft, fit.sizeFirm, 2 * std::log(1 + fit.sizeBand)};
    const double damping = 1e-3 * 16 * perStep;  // a little of the step itself in the curvature
    auto values = backend.upload(*field.values);
    auto block = backend.upload(*field.block), slot = backend.upload(*field.slot);
    Places places = field.places();
    places.block = block.data(); places.slot = slot.data();
    auto at = backend.upload(xyz);
    auto slopeShape = backend.template array<double>(numbers), slopePull = backend.template array<double>(numbers), rise = backend.template array<double>(numbers),
         slope = backend.template array<double>(numbers), move = backend.template array<double>(numbers), residual = backend.template array<double>(numbers),
         scaled = backend.template array<double>(numbers), along = backend.template array<double>(numbers), curved = backend.template array<double>(numbers),
         trial = backend.template array<double>(numbers),
         trialShape = backend.template array<double>(numbers), trialPull = backend.template array<double>(numbers), trialRise = backend.template array<double>(numbers);
    auto shareShape = backend.template array<double>(count), sharePull = backend.template array<double>(count);
    auto allowance = backend.template array<double>(count), limited = backend.template array<double>(numbers);
    // The folding's slope at the points and where its curvature counts (FoldBase): u of .005 is a turn of 8 degrees.
    constexpr double foldLeast = .005;
    auto foldSlopes = backend.template array<double>(numbers), foldCounts = backend.template array<double>(count);
    // The energy at x, its slope's two parts and the field's slope there.
    // The points the field pulls: those in it at the start and ever since. One that came into the field on the way, or
    // back into it, would bring its whole pull with it at once, a step up in the energy that no line search passes: a
    // single such point just outside the field's border holds every step of all points to next to nothing.
    // The points that only slide (see `hold`).
    std::vector<uint8_t> slideHost(fit.slide ? fit.slide : nullptr, fit.slide ? fit.slide + count : nullptr);
    const auto slide = backend.upload(slideHost);
    auto pulled = backend.template array<double>(count);
    auto anchor = backend.template array<double>(fit.pullLine ? numbers : 0), pullLine = backend.template array<double>(fit.pullLine ? numbers : 0);
    const auto lines = [&] {
        backend.each(numbers, Copy{at.data(), anchor.data()});
        backend.each(count, SlideNormal{fit.rows, fit.columns, nullptr, at.data(), pullLine.data()});
    };
    if (fit.pullLine) lines();
    // The points the field may pull (SurfaceFit::active) and those of them waiting for nodes.
    std::vector<double> activeHost(fit.active || fit.activity ? size_t(count) : 0, 1.);
    for (int64_t i = 0; fit.active && i < count; ++i) activeHost[size_t(i)] = fit.active[i] ? 1. : 0.;
    auto active = backend.upload(activeHost);
    auto wanting = backend.template array<double>(fit.activity ? count : 0);
    if (fit.activity) backend.each(count, Fill{wanting.data(), 0.});
    backend.each(count, InField{lattice, places, values.data(), at.data(), pulled.data(), activeHost.empty() ? nullptr : active.data()});
    const auto energy = [&](const double* x, double* toShape, double* toPull, double* rising) {
        backend.each(count, ShapeSlope{fit.rows, fit.columns, perStep, fit.bend, fit.fold, cells, x, toShape, shareShape.data()});
        backend.each(count, PullSlope{lattice, places, values.data(), fit.level, near, fit.pull, fit.reach / fit.step, pulled.data(), x, toPull, rising, sharePull.data(), fit.pullLine ? anchor.data() : nullptr, fit.pullLine ? pullLine.data() : nullptr});
        return backend.sum(count, Both{shareShape.data(), sharePull.data()});
    };
    const auto inner = [&](const double* a, const double* b) { return backend.sum(numbers, Dot{a, b}); };
    const auto longest = [&](const double* v) { return std::sqrt(-backend.least(count, Shortness{v})); };
    // The preconditioner's grids, the points' own curvature on each (a coarser point's is that of its shares of the
    // finer ones: about 2/3 of the cells' along each line, the bending's less by the points between, the damping's more).
    struct Grid { int64_t rows, m; double flat, damped; };
    std::vector<Grid> grids{{fit.rows, fit.columns, 16 * perStep + 12 * fit.bend * perStep, 1.}};
    for (double wide = 2; grids.back().rows > 2 && grids.back().m > 2; wide *= 2)
        grids.push_back({(grids.back().rows + 1) / 2, (grids.back().m + 1) / 2, 16 * perStep * 2 / 3 + 12 * fit.bend * perStep * 2 / (3 * wide), 4. / 9 * wide * wide});
    std::vector<decltype(slope)> steep, left, right;
    for (const auto& grid : grids) {
        steep.push_back(backend.template array<double>(6 * grid.rows * grid.m));
        left.push_back(backend.template array<double>(3 * grid.rows * grid.m));
        right.push_back(backend.template array<double>(3 * grid.rows * grid.m));
    }
    const auto coarser = [&](size_t g, int parts, const double* fine, double* coarse) {
        backend.each(grids[g + 1].rows * grids[g + 1].m, Coarser{grids[g].rows, grids[g].m, grids[g + 1].rows, grids[g + 1].m, parts, parts == 6, fine, coarse});
    };
    const auto steepen = [&] {
        backend.each(count, Steepness{rise.data(), steep[0].data()});
        for (size_t g = 0; g + 1 < grids.size(); ++g) coarser(g, 6, steep[g].data(), steep[g + 1].data());
    };
    const auto precondition = [&](const double* v, double* out) {
        for (size_t g = 0; g + 1 < grids.size(); ++g) coarser(g, 3, g ? left[g].data() : v, left[g + 1].data());
        for (size_t g = grids.size(); g-- > 0;) {
            const bool last = g + 1 == grids.size();
            backend.each(grids[g].rows * grids[g].m, Precondition{grids[g].rows, grids[g].m, last ? 0 : grids[g + 1].rows, last ? 0 : grids[g + 1].m, steep[g].data(),
                                                                 g ? left[g].data() : v, last ? nullptr : right[g + 1].data(), grids[g].flat + damping * grids[g].damped, stiff, g ? right[g].data() : out});
        }
    };
    // The held points do not move: the slope and every direction are zero there.
    std::vector<uint8_t> heldHost(fit.held ? fit.held : nullptr, fit.held ? fit.held + count : nullptr);
    const auto held = backend.upload(heldHost);
    // The points that only slide move within the surface as it is at the step's start: the slope and every direction
    // have no part along its normal there.
    auto slideNormal = backend.template array<double>(fit.slide ? numbers : 0);
    if (fit.slide) backend.each(numbers, Fill{slideNormal.data(), 0.});
    const auto hold = [&](double* v) {
        if (fit.held) backend.each(numbers, Hold{held.data(), v});
        if (fit.slide) backend.each(count, Tangent{slideNormal.data(), v});
    };
    // scaled = the preconditioner on the residual, held: one launch for its passes over all grids.
    typename B::Recorded preconditioned;
    backend.record(preconditioned, [&] { precondition(residual.data(), scaled.data()); hold(scaled.data()); });
    SurfaceFitOutcome outcome;
    double now = energy(at.data(), slopeShape.data(), slopePull.data(), rise.data());
    if (!std::isfinite(now)) throw std::runtime_error("the winding surface to fit has a collapsed cell");
    // The global Newton step: all points, the multigrid preconditioner, one length.
    auto shareWas = backend.template array<double>(count), risen = backend.template array<double>(count), keep = backend.template array<double>(count);
    const auto globalStep = [&] {
        if (fit.slide) backend.each(count, SlideNormal{fit.rows, fit.columns, slide.data(), at.data(), slideNormal.data()});
        backend.each(numbers, Combine{slopeShape.data(), 1., slopePull.data(), slope.data()});
        hold(slope.data());
        // The Newton step: conjugate gradients on the curvature times the step = minus the slope.
        backend.each(numbers, Fill{move.data(), 0.});
        backend.each(numbers, Combine{move.data(), -1., slope.data(), residual.data()});
        steepen();
        if (fit.fold > 0) backend.each(count, FoldBase{fit.rows, fit.columns, fit.fold, foldLeast, at.data(), foldSlopes.data(), foldCounts.data()});
        backend.replay(preconditioned);
        backend.each(numbers, Copy{scaled.data(), along.data()});
        double sharp = inner(residual.data(), scaled.data());
        bool downhill = false;  // the step is the (preconditioned) slope alone: its length means nothing
        const double first = sharp;
        for (int64_t iteration = 0; iteration < 200 && sharp > .25 * first && sharp > 0; ++iteration, ++outcome.iterations) {
            // The folding's curvature: from the slopes a thousandth of a voxel either way for the point that goes farthest.
            const double going = fit.fold > 0 ? longest(along.data()) : 0.;
            Curved curvature{fit.rows, fit.columns, perStep, fit.bend, fit.fold, going > 0 ? 1e-3 / going : 0., cells, at.data(), rise.data(), along.data(), stiff, damping, curved.data()};
            curvature.foldSlopes = foldSlopes.data(); curvature.foldCounts = foldCounts.data();
            backend.each(count, curvature);
            const double bowl = inner(along.data(), curved.data());
            // The energy does not curve up along this direction: the step so far (the first: down the slope).
            if (!(bowl > 0)) { if (!iteration) { backend.each(numbers, Copy{along.data(), move.data()}); downhill = true; } break; }
            backend.each(numbers, Advance{along.data(), curved.data(), sharp / bowl, move.data(), residual.data()});
            // No point farther than a cell of the field: past that the step's system says little about the energy, and
            // along a direction that hardly bends up a few points go any distance. The step before this iteration then
            // (each iteration lowers what the system makes of the energy), or of the first what is within the cell.
            if (const double reach = longest(move.data()); reach > lattice.cell) {
                if (iteration) backend.each(numbers, Combine{move.data(), -sharp / bowl, along.data(), move.data()});
                else backend.each(numbers, Combine{move.data(), lattice.cell / reach - 1, move.data(), move.data()});
                break;
            }
            backend.replay(preconditioned);
            const double next = inner(residual.data(), scaled.data());
            backend.each(numbers, Veer{scaled.data(), next / sharp, along.data()});
            sharp = next;
        }
        // The longest part of the step that lowers the energy: no point farther than a cell of the field, none farther
        // than a quarter of the grid's step against the next point. Each point within those limits on its own (else the
        // one point that would go farthest holds back all others), and, unless that is taken whole, also the whole step
        // scaled to them: the one that lowers the energy more (points limited each on its own no longer step together,
        // and what is left of such a step may lower the energy only over next to no length).
        struct Tried { bool stepped = false; double length = 1, energy = 0, reach = 0; int halvings = 0; };
        const auto each = [&] {
            backend.each(count, Allowance{fit.rows, fit.columns, lattice.cell, .25 * fit.step, move.data(), allowance.data()});
            backend.each(numbers, Allowed{fit.rows, fit.columns, allowance.data(), move.data(), limited.data()});
        };
        const auto search = [&](bool whole, bool asIs = false) {
            Tried tried;
            if (asIs) {} else if (whole) backend.each(numbers, Copy{move.data(), limited.data()}); else each();
            tried.reach = longest(limited.data());
            const double strain = whole ? std::sqrt(-backend.least(count, Strain{fit.rows, fit.columns, limited.data()})) : 0.;
            // The limited step is within the limits point by point already: scaled as a whole it would be held back by
            // the few points where neighbours' limits differ.
            tried.length = whole ? std::min(1., std::min(tried.reach > lattice.cell ? lattice.cell / tried.reach : 1., strain > .25 * fit.step ? .25 * fit.step / strain : 1.)) : 1.;
            // Down the slope alone: as far as the limits let the farthest point go, then halved as the energy asks.
            if (downhill && tried.reach > 0) tried.length = std::min(lattice.cell, .25 * fit.step) / tried.reach;
            for (; tried.halvings < 30; ++tried.halvings, tried.length *= .5) {
                backend.each(numbers, Combine{at.data(), tried.length, limited.data(), trial.data()});
                tried.energy = energy(trial.data(), trialShape.data(), trialPull.data(), trialRise.data());
                if (tried.energy < now) { tried.stepped = true; break; }
            }
            return tried;
        };
        Tried taken = search(false);
        if (fit.stretch && taken.stepped && !taken.halvings && !downhill) {
            for (double length = 2 * taken.length; length <= 64; length *= 2) {
                backend.each(numbers, Combine{at.data(), length, limited.data(), trial.data()});
                const double there = energy(trial.data(), trialShape.data(), trialPull.data(), trialRise.data());
                if (there < taken.energy) { taken.length = length; taken.energy = there; continue; }
                // The last that lowered it again: the trial and what goes with it are the last searched.
                backend.each(numbers, Combine{at.data(), taken.length, limited.data(), trial.data()});
                energy(trial.data(), trialShape.data(), trialPull.data(), trialRise.data());
                break;
            }
        }
        outcome.limited += backend.sum(count, HeldBack{allowance.data()}) / double(count);
        bool attempt1 = false, spared = false;
        // Not taken whole: a few places where the step goes wrong hold back all others. A line search place by place
        // then: where the energy's shares rise around a point the step is quartered, faded out over 16 points around
        // (a step cut off sharply tears the cells at the cut), until the energy falls, 6 times at most.
        if (!taken.stepped || taken.halvings) {
            each();
            energy(at.data(), trialShape.data(), trialPull.data(), trialRise.data());
            backend.each(count, Combine{shareShape.data(), 1., sharePull.data(), shareWas.data()});
            for (int round = 0; round < 7; ++round) {
                backend.each(numbers, Combine{at.data(), 1., limited.data(), trial.data()});
                const double there = energy(trial.data(), trialShape.data(), trialPull.data(), trialRise.data());
                if (there < now) {
                    if (round) { taken = Tried{true, 1., there, longest(limited.data()), 0}; spared = true; }
                    break;
                }
                backend.each(count, Combine{shareShape.data(), 1., sharePull.data(), risen.data()});
                backend.each(count, Combine{risen.data(), -1., shareWas.data(), risen.data()});
                backend.each(count, Spared{fit.rows, fit.columns, 4, risen.data(), keep.data()});
                for (int pass = 0; pass < 8; ++pass) {
                    backend.each(count, Faded{fit.rows, fit.columns, 1 / 16., keep.data(), risen.data()});
                    backend.each(count, Faded{fit.rows, fit.columns, 1 / 16., risen.data(), keep.data()});
                }
                backend.each(numbers, Kept{keep.data(), limited.data()});
            }
        }
        if (!spared && (!taken.stepped || taken.halvings)) {
            const Tried whole = search(true);
            if (whole.stepped && (!taken.stepped || whole.energy < taken.energy)) { taken = whole; attempt1 = true; }
            else if (taken.stepped) {
                // The first again: the trial and what goes with it are the last searched.
                each();
                backend.each(numbers, Combine{at.data(), taken.length, limited.data(), trial.data()});
                taken.energy = energy(trial.data(), trialShape.data(), trialPull.data(), trialRise.data());
            }
        }
        const bool stepped = taken.stepped;
        const double length = taken.length;
        if (stepped) now = taken.energy;
        if (!stepped) ++outcome.missed;
        else if (downhill) ++outcome.downhill;
        else if (attempt1) ++outcome.scaled;
        else if (length < 1) ++outcome.shortened;
        else if (length > 1) ++outcome.stretched;
        else ++outcome.whole;
        if (stepped) {
            std::swap(at, trial); std::swap(slopeShape, trialShape); std::swap(slopePull, trialPull); std::swap(rise, trialRise);
            backend.each(count, InField{lattice, places, values.data(), at.data(), pulled.data(), pulled.data()});
        }
    };

    // The regions: tiles of `side` points a side, in four colours (RegionalSolve.hpp); used with fit.sweeps when there
    // are at least `regionsFrom` of them (on the surfaces tried the sweeps cost more than they gain: the global step
    // solves the fine part already). A pass solves the active tiles of one colour, the rest held: per tile its own conjugate
    // gradients, damping and verdict, on its energy with a halo of two points (its points' moves change no share
    // farther out).
    constexpr int64_t side = 16, halo = 2, regionsFrom = 16;
    constexpr double lambdaLeast = 1e-3, lambdaMost = 1e8;
    RegionGrid grid;
    grid.grid[0] = (fit.columns + side - 1) / side; grid.grid[1] = (fit.rows + side - 1) / side;
    grid.regions = grid.grid[0] * grid.grid[1];
    grid.exists.assign(size_t(grid.regions), 0);
    for (int64_t i = 0; i < count; ++i) if (!heldHost.size() || !heldHost[size_t(i)]) grid.exists[size_t(i / fit.columns / side * grid.grid[0] + i % fit.columns / side)] = 1;
    for (const char e : grid.exists) grid.existing += e;
    grid.active = grid.exists;
    const bool regional = fit.sweeps > 0 && grid.existing >= regionsFrom;
    std::vector<double> regionLambda(size_t(grid.regions), lambdaLeast);
    auto diagonal = backend.template array<double>(numbers), entryLambda = backend.template array<double>(numbers), inverse = backend.template array<double>(numbers);
    std::vector<uint8_t> mark(size_t(count), 0);
    // One pass over the chosen tiles; the energy the taken steps gained.
    const auto regionPass = [&](const std::vector<int64_t>& wanted, double enough) {
        std::vector<Index> entryList, entryRegion, entryStart{0}, pointList, haloList, haloStart{0}, unionList;
        std::vector<int64_t> chosen;
        for (const int64_t t : wanted) {
            const int64_t r0 = t / grid.grid[0] * side, c0 = t % grid.grid[0] * side, r1 = std::min(fit.rows, r0 + side), c1 = std::min(fit.columns, c0 + side);
            const size_t before = pointList.size();
            for (int64_t r = r0; r < r1; ++r) for (int64_t c = c0; c < c1; ++c) {
                const int64_t i = r * fit.columns + c;
                if (fit.held && fit.held[i]) continue;
                pointList.push_back(Index(i));
                for (int e = 0; e < 3; ++e) { entryList.push_back(Index(3 * i + e)); entryRegion.push_back(Index(chosen.size())); }
            }
            if (pointList.size() == before) continue;
            chosen.push_back(t);
            entryStart.push_back(Index(entryList.size()));
            for (int64_t r = std::max<int64_t>(0, r0 - halo); r < std::min(fit.rows, r1 + halo); ++r)
                for (int64_t c = std::max<int64_t>(0, c0 - halo); c < std::min(fit.columns, c1 + halo); ++c) {
                    const int64_t i = r * fit.columns + c;
                    haloList.push_back(Index(i));
                    if (!mark[size_t(i)]) { mark[size_t(i)] = 1; unionList.push_back(Index(i)); }
                }
            haloStart.push_back(Index(haloList.size()));
        }
        for (const Index i : unionList) mark[size_t(i)] = 0;
        if (chosen.empty()) return 0.;
        const int64_t q = int64_t(chosen.size()), points = int64_t(pointList.size()), listed = int64_t(entryList.size()), around = int64_t(unionList.size());
        const auto entries = backend.upload(entryList), onEntry = backend.upload(entryRegion), entryFrom = backend.upload(entryStart), pointsOf = backend.upload(pointList),
                   halos = backend.upload(haloList), haloFrom = backend.upload(haloStart), united = backend.upload(unionList);
        auto nowEnergy = backend.template array<double>(q), nextEnergy = backend.template array<double>(q), parts = backend.template array<double>(regionParts * q),
             state = backend.template array<double>(5 * q), sums = backend.template array<double>(4 * q), verdict = backend.template array<double>(2 * q),
             lengths = backend.template array<double>(q);
        const auto energyOf = [&](const double* x, double* toShape, double* toPull, double* rising, double* out) {
            backend.each(around, Listed<ShapeSlope>{united.data(), ShapeSlope{fit.rows, fit.columns, perStep, fit.bend, fit.fold, cells, x, toShape, shareShape.data()}});
            backend.each(around, Listed<PullSlope>{united.data(), PullSlope{lattice, places, values.data(), fit.level, near, fit.pull, fit.reach / fit.step, pulled.data(), x, toPull, rising, sharePull.data()}});
            backend.each(q, TileSum{halos.data(), haloFrom.data(), shareShape.data(), sharePull.data(), out});
        };
        energyOf(at.data(), slopeShape.data(), slopePull.data(), rise.data(), nowEnergy.data());
        // The damped system: the curvature plus each entry's lambda times its diagonal.
        backend.each(points, Listed<Steepness>{pointsOf.data(), Steepness{rise.data(), steep[0].data()}});
        backend.each(points, Listed<PointDiagonal>{pointsOf.data(), PointDiagonal{steep[0].data(), grids[0].flat + damping, stiff, diagonal.data()}});
        std::vector<double> lambdas;
        for (const int64_t t : chosen) lambdas.push_back(regionLambda.at(size_t(t)));
        const auto lambdaOf = backend.upload(lambdas);
        backend.each(listed, RegionLambda{entries.data(), onEntry.data(), lambdaOf.data(), entryLambda.data()});
        backend.each(listed, RegionInverse{entries.data(), entryLambda.data(), diagonal.data(), inverse.data()});
        backend.each(listed, Listed<Negated>{entries.data(), Negated{slopeShape.data(), slopePull.data(), residual.data()}});
        backend.each(listed, Listed<Copy>{entries.data(), Copy{residual.data(), slope.data()}});
        const auto curvature = [&](const double* from, double* to) {
            Curved c{fit.rows, fit.columns, perStep, fit.bend, fit.fold, 0., cells, at.data(), rise.data(), from, stiff, damping, to};
            c.local = true;
            backend.each(points, Listed<Curved>{pointsOf.data(), c});
        };
        const auto apply = [&](const double* from, double* to) {
            curvature(from, to);
            backend.each(listed, RegionDamp{entries.data(), entryLambda.data(), diagonal.data(), from, to});
        };
        // Conjugate gradients to the old fit's tenth of r . z.
        const auto cg = regionConjugateGradients(backend, q, listed, entries.data(), onEntry.data(), entryFrom.data(), apply, inverse.data(), residual.data(),
                                                 scaled.data(), along.data(), curved.data(), move.data(), parts.data(), state, 200, std::sqrt(.1));
        outcome.iterations += cg.iterations;
        // Each point within the limits (a cell of the field; a quarter of the step against the next point).
        backend.each(around, Listed<Allowance>{united.data(), Allowance{fit.rows, fit.columns, lattice.cell, .25 * fit.step, move.data(), allowance.data()}});
        backend.each(listed, Listed<Allowed>{entries.data(), Allowed{fit.rows, fit.columns, allowance.data(), move.data(), limited.data()}});
        curvature(limited.data(), curved.data());
        backend.each(q, Fill{lengths.data(), 1.});
        backend.each(listed, RegionTrial{entries.data(), onEntry.data(), at.data(), limited.data(), lengths.data(), trial.data()});
        energyOf(trial.data(), trialShape.data(), trialPull.data(), trialRise.data(), nextEnergy.data());
        backend.each(q, FitRegionSums{entryFrom.data(), entries.data(), nowEnergy.data(), nextEnergy.data(), slope.data(), limited.data(), curved.data(), sums.data()});
        backend.each(q, RegionJudge{sums.data(), lengths.data(), verdict.data()});
        backend.each(listed, RegionTake{entries.data(), onEntry.data(), verdict.data(), trial.data(), at.data()});
        backend.each(listed, Listed<Copy>{entries.data(), Copy{at.data(), trial.data()}});
        std::vector<double> sumsHost, lengthsHost, verdictHost;
        backend.download(sums, sumsHost); backend.download(lengths, lengthsHost); backend.download(verdict, verdictHost);
        const auto settle = settleRegions(grid, chosen, sumsHost, lengthsHost, verdictHost, enough, lambdaLeast, lambdaMost, regionLambda);
        // Clean for the next pass: nothing off its entries.
        for (auto* v : {&move, &residual, &scaled, &along, &curved, &limited, &slope}) backend.each(listed, Listed<Fill>{entries.data(), Fill{v->data(), 0.}});
        ++outcome.passes; outcome.regionSteps += q; outcome.regionTaken += settle.taken;
        return settle.drop;
    };

    // Cycles: a global step, then (with regions) sweeps over the colours while tiles are active (fit.sweeps at most),
    // all active again after. Settled when the energy has fallen by less than stallDrop of itself over the last
    // stallCycles cycles, looked at before every cycle. (Not by how far the points still move: they go back and
    // forth by the field's noise, as much on a coarse grid that has long settled as on a fine one that has not.)
    // A tile settles when its full step's predicted drop is below `converge` of the energy per tile.
    constexpr int stallCycles = 5;
    constexpr double converge = 1e-3;
    // The points at the end of the field's nodes as the fit starts (SurfaceFit::edge).
    const bool growing = fit.edge > 0 && fit.grow;
    const auto atEdge = [&] { return AtEdge{lattice, places, values.data(), fit.held ? held.data() : nullptr, at.data(), fit.edge, activeHost.empty() ? nullptr : active.data()}; };
    auto edgeStart = backend.template array<double>(growing ? count : 0), edgeNew = backend.template array<double>(growing ? count : 0);
    if (growing) backend.each(count, MarkEdge{atEdge(), edgeStart.data()});
    const double stallDrop = fit.stall;
    std::vector<double> was;  // the energy before each cycle
    constexpr int64_t activityEvery = 8;
    // SurfaceFit::activity asked, its changes taken: whether there are some.
    const auto look = [&] {
        std::vector<double> where, change;
        backend.download(at, where);
        if (!fit.activity(where, change)) return false;
        const auto changes = backend.upload(change);
        backend.each(count, Activate{lattice, places, values.data(), at.data(), changes.data(), active.data(), pulled.data(), wanting.data()});
        return true;
    };
    // The energy and its slopes anew after such a change (or nodes for the points that waited for them): it is another
    // one. What it fell before the change still says whether the fit has settled, less the change's own step: the
    // energies before are moved by it.
    const auto anew = [&] {
        const double before = now;
        if (fit.pullLine) lines();
        now = energy(at.data(), slopeShape.data(), slopePull.data(), rise.data());
        for (double& w : was) w += now - before;
    };
    // The field's nodes added to (SurfaceFit::grow) around the points at their end and around the points that are to
    // be pulled and have none: those are pulled where they have nodes now (the others' field is as before: the nodes
    // they had are untouched). Whether any were asked for.
    // The places of the points marked in either, in the points' order: those alone are fetched.
    auto ask = backend.template array<Index>(growing ? count : 0);
    const auto asking = [&](const double* a, const double* b) {
        backend.each(count, AskFor{a, b, ask.data()});
        const auto listed = int64_t(backend.sum(count, Asked{ask.data()}));
        std::vector<double> around(size_t(3 * listed));
        if (!listed) return around;
        decltype(ask) list;
        backend.select(count, ask, listed, list);
        auto picked = backend.template array<double>(3 * listed);
        backend.each(listed, PlacesOf{list.data(), at.data(), picked.data()});
        backend.fetch(picked, around.size(), around.data());
        return around;
    };
    // The nodes `grow` added, added to the field here: their values and their blocks' slots after those there are
    // (with room for an eighth more when there is none left), the slots of the blocks there were in place.
    size_t valuesHad = field.values->size(), slotsHad = field.slot->size();
    const auto take = [&](const std::vector<int64_t>& changed) {
        if (changed.empty()) return;
        std::vector<int64_t> slotAt, blockAt;
        std::vector<Index> slotNow, blockNow;
        for (const int64_t b : changed) {
            const size_t first = size_t((*field.block)[size_t(b)]) * 512;
            if (first >= slotsHad) { blockAt.push_back(b); blockNow.push_back((*field.block)[size_t(b)]); continue; }
            for (size_t e = first; e < first + 512; ++e) { slotAt.push_back(int64_t(e)); slotNow.push_back((*field.slot)[e]); }
        }
        const auto more = [&](auto& device, const auto& host, size_t& had) {
            if (host.size() > device.size()) backend.extend(device, had, host.size() + host.size() / 8);
            backend.write(device, had, host.data() + had, host.size() - had);
            had = host.size();
        };
        more(values, *field.values, valuesHad); more(slot, *field.slot, slotsHad);
        const auto put = [&](const std::vector<int64_t>& where, const std::vector<Index>& what, Index* to) {
            if (where.empty()) return;
            const auto whereOn = backend.upload(where); const auto whatOn = backend.upload(what);
            backend.each(int64_t(where.size()), Scatter<Index>{whereOn.data(), whatOn.data(), to});
        };
        put(slotAt, slotNow, slot.data()); put(blockAt, blockNow, block.data());
        places.block = block.data(); places.slot = slot.data();
    };
    const auto serve = [&] {
        const bool ends = backend.sum(count, NewEdge{atEdge(), edgeStart.data()}) > 0;
        const bool waiting = fit.activity && backend.sum(count, Both{wanting.data(), wanting.data()}) > 0;
        if (!ends && !waiting) return false;
        if (ends) backend.each(count, MarkNewEdge{NewEdge{atEdge(), edgeStart.data()}, edgeNew.data()});
        take(fit.grow(asking(ends ? edgeNew.data() : nullptr, waiting ? wanting.data() : nullptr)));
        if (fit.activity) {
            // The nodes are continued from those there are, a few cells at a time: again for the points still
            // without, while that gives more of them nodes.
            const auto left = [&] {
                backend.each(count, Admit{lattice, places, values.data(), at.data(), wanting.data(), pulled.data()});
                return backend.sum(count, Both{wanting.data(), wanting.data()});
            };
            for (double before = HUGE_VAL, now = left(); now > 0 && now < before; before = now, now = left()) {
                take(fit.grow(asking(nullptr, wanting.data())));
            }
            // One that still has none is where no nodes can be (beyond the field's box): it is not asked for again.
            backend.each(count, Fill{wanting.data(), 0.});
        }
        backend.each(count, MarkEdge{atEdge(), edgeStart.data()});
        ++outcome.grown;
        return true;
    };
    // As the fit starts: the points to be pulled that the field has no nodes for.
    if (growing && fit.activity) {
        backend.each(count, Want{active.data(), pulled.data(), wanting.data()});
        if (serve()) anew();
    }
    for (;; ++outcome.steps) {
        // The points pulled, anew (SurfaceFit::activity), and nodes for those of them that have none; nodes for the
        // points at their end.
        bool changed = fit.activity && outcome.steps > 0 && outcome.steps % activityEvery == 0 && look();
        if (growing && serve()) changed = changed || fit.activity;
        if (changed) anew();
        else if (fit.pullLine && outcome.steps > 0) {
            // The pull's lines anew, and with them the usual energy here.
            // The shape's part is as the step left it: the pull's alone again.
            lines();
            backend.each(count, PullSlope{lattice, places, values.data(), fit.level, near, fit.pull, fit.reach / fit.step, pulled.data(), at.data(), slopePull.data(), rise.data(), sharePull.data(), anchor.data(), pullLine.data()});
            now = backend.sum(count, Both{shareShape.data(), sharePull.data()});
        }
        was.push_back(now);
        if (outcome.steps >= stallCycles && was[size_t(outcome.steps - stallCycles)] - now <= stallDrop * std::abs(now)) break;
        globalStep();
        if (regional) {
            backend.each(numbers, Copy{at.data(), trial.data()});
            for (auto* v : {&move, &residual, &scaled, &along, &curved, &limited, &slope}) backend.each(numbers, Fill{v->data(), 0.});
            grid.active = grid.exists;
            const double enough = converge * std::abs(now) / double(grid.existing);
            double gained = 0;
            for (int sweep = 0; sweep < fit.sweeps; ++sweep) {
                bool any = false;
                for (int colour = 0; colour < 4; ++colour) {
                    std::vector<int64_t> wanted;
                    for (int64_t t = 0; t < grid.regions; ++t) if (grid.active[size_t(t)] && grid.exists[size_t(t)] && grid.colour(t) == colour) wanted.push_back(t);
                    if (wanted.empty()) continue;
                    any = true;
                    gained += regionPass(wanted, enough);
                }
                if (!any) break;
            }
            // The global step's energy and slopes at the points as the sweeps left them.
            if (gained > 0) now = energy(at.data(), slopeShape.data(), slopePull.data(), rise.data());
        }
        // Not settled in `most` steps (a few points creeping toward a far level set while the rest has settled): as it is.
        if (outcome.steps + 1 == fit.most) { outcome.settled = false; break; }
    }
    outcome.energy = now;
    outcome.limited /= double(std::max<int64_t>(1, outcome.steps + 1));
    backend.download(at, xyz);
    if (fit.activity) { std::vector<double> change; fit.activity(xyz, change); }
    return outcome;
}

}
