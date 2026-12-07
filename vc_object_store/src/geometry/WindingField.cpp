#include "vc_object_store/geometry/WindingField.hpp"
#include "vc_object_store/ParallelFor.hpp"
#include "geometry/WindingFieldStencil.hpp"
#ifdef VC_OBJECT_STORE_HAS_CUDA
#include "geometry/WindingFieldCuda.hpp"
#endif
#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <stdexcept>

namespace vc::geometry {
namespace {

double dot(const Point& a, const Point& b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
Point cross(const Point& a, const Point& b) {
    return {a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]};
}
Point axpy(const Point& a, double s, const Point& b) { return {a[0] + s*b[0], a[1] + s*b[1], a[2] + s*b[2]}; }
Point minus(const Point& a, const Point& b) { return {a[0]-b[0], a[1]-b[1], a[2]-b[2]}; }
double norm(const Point& a) { return std::sqrt(dot(a, a)); }
bool normalize(Point& a) {
    const double n = norm(a);
    if (!(n > 1e-12) || !std::isfinite(n)) return false;
    for (auto& v : a) v /= n;
    return true;
}

// A regular node grid; node (i,j,k) is index (k*ny+j)*nx+i at origin + cell*(i,j,k).
struct Grid {
    std::array<double,3> origin{};
    double cell = 0;
    std::array<int64_t,3> shape{};
    int64_t nodes() const { return shape[0]*shape[1]*shape[2]; }
    std::array<int64_t,3> stride() const { return {1, shape[0], shape[0]*shape[1]}; }
    // The cell holding p and the fractions inside it; false outside the grid.
    bool locate(const Point& p, int64_t& base, std::array<double,3>& f) const {
        const auto s = stride(); base = 0;
        for (size_t a = 0; a < 3; ++a) {
            const double g = (p[a] - origin[a]) / cell, i = std::floor(g);
            if (!(i >= 0) || !(i < double(shape[a] - 1))) return false;
            f[a] = g - i; base += int64_t(i) * s[a];
        }
        return true;
    }
};
constexpr int corners = 8;
std::array<int64_t,corners> cornerOffsets(const Grid& g) {
    const auto s = g.stride();
    std::array<int64_t,corners> out{};
    for (int c = 0; c < corners; ++c) out[c] = (c&1)*s[0] + ((c>>1)&1)*s[1] + ((c>>2)&1)*s[2];
    return out;
}
// Trilinear weights of the 8 corners, and their derivatives along each axis (per cell length).
void trilinear(const std::array<double,3>& f, std::array<double,corners>& w, std::array<std::array<double,corners>,3>& d) {
    for (int c = 0; c < corners; ++c) {
        double u[3], du[3];
        for (int a = 0; a < 3; ++a) { const bool hi = (c>>a)&1; u[a] = hi ? f[a] : 1 - f[a]; du[a] = hi ? 1. : -1.; }
        w[c] = u[0]*u[1]*u[2];
        d[0][c] = du[0]*u[1]*u[2]; d[1][c] = u[0]*du[1]*u[2]; d[2][c] = u[0]*u[1]*du[2];
    }
}

// One least-squares row on the 8 corners of a cell: weight * (sum c[k] * x[base+offset[k]] - target)^2.
struct Row { int64_t base; std::array<double,corners> c; double weight, target; };

// A run of active nodes inside one grid line along X.
struct Span { int64_t first, count; };

struct Level {
    Grid grid;
    std::vector<uint8_t> active;
    std::vector<Span> spans;
    std::vector<Row> rows;
    std::array<int64_t,corners> offsets{};
    double smooth = 0;  // weight of one squared second difference
    size_t workers = 1, chunk = 1;

    size_t chunks() const { return (spans.size() + chunk - 1) / chunk; }
    template<class F> void forNodes(const F& work) const {
        objects::parallelFor(chunks(), workers, [&](size_t block) {
            for (size_t s = block*chunk; s < std::min(spans.size(), (block+1)*chunk); ++s)
                for (int64_t n = spans[s].first; n < spans[s].first + spans[s].count; ++n) work(n, block);
        });
    }
    void buildSpans() {
        spans.clear();
        const auto shape = grid.shape;
        for (int64_t k = 0; k < shape[2]; ++k) for (int64_t j = 0; j < shape[1]; ++j) {
            const int64_t line = (k*shape[1] + j) * shape[0];
            for (int64_t i = 0; i < shape[0];) {
                if (!active[line + i]) { ++i; continue; }
                int64_t e = i;
                while (e < shape[0] && active[line + e]) ++e;
                spans.push_back({line + i, e - i}); i = e;
            }
        }
        chunk = std::max<size_t>(1, spans.size() / (workers * 8));
    }

    // out = (Hessian energy + rows) * x on the active nodes; returns x . out.
    double apply(const std::vector<double>& x, std::vector<double>& out) const {
        const auto s = grid.stride();
        std::vector<double> partial(chunks(), 0.);
        forNodes([&](int64_t n, size_t block) {
            out[n] = smooth * winding_field::hessianApply(x.data(), active.data(), n, s[0], s[1], s[2]);
            partial[block] += x[n] * out[n];
        });
        double total = 0;
        for (const double v : partial) total += v;
        for (const auto& row : rows) {
            double v = 0;
            for (int c = 0; c < corners; ++c) v += row.c[c] * x[row.base + offsets[c]];
            const double scaled = row.weight * v;
            for (int c = 0; c < corners; ++c) out[row.base + offsets[c]] += scaled * row.c[c];
            total += scaled * v;
        }
        return total;
    }
    std::vector<double> diagonal() const {
        const auto s = grid.stride();
        std::vector<double> out(active.size(), 0.);
        forNodes([&](int64_t n, size_t) { out[n] = smooth * winding_field::hessianDiagonal(active.data(), n, s[0], s[1], s[2]); });
        for (const auto& row : rows)
            for (int c = 0; c < corners; ++c) out[row.base + offsets[c]] += row.weight * row.c[c] * row.c[c];
        return out;
    }
    std::vector<double> rightHandSide() const {
        std::vector<double> out(active.size(), 0.);
        for (const auto& row : rows) if (row.target != 0)
            for (int c = 0; c < corners; ++c) out[row.base + offsets[c]] += row.weight * row.target * row.c[c];
        return out;
    }
    bool cellActive(int64_t base) const {
        for (int c = 0; c < corners; ++c) if (!active[base + offsets[c]]) return false;
        return true;
    }
};

// Nodes within `reach` nodes (per axis) of a marked node, minus a two-node shell of the box.
void dilate(std::vector<uint8_t>& mask, const Grid& grid, int64_t reach, size_t workers) {
    const auto shape = grid.shape; const auto stride = grid.stride();
    std::vector<uint8_t> next(mask.size());
    for (int a = 0; a < 3; ++a) {
        const int b = (a+1)%3, c = (a+2)%3;
        objects::parallelFor(size_t(shape[c]), workers, [&](size_t kc) {
            for (int64_t jb = 0; jb < shape[b]; ++jb) {
                const int64_t line = int64_t(kc)*stride[c] + jb*stride[b];
                int64_t last = std::numeric_limits<int64_t>::min()/2;
                for (int64_t i = 0; i < shape[a]; ++i) {
                    if (mask[line + i*stride[a]]) last = i;
                    next[line + i*stride[a]] = i - last <= reach;
                }
                last = std::numeric_limits<int64_t>::max()/2;
                for (int64_t i = shape[a] - 1; i >= 0; --i) {
                    if (mask[line + i*stride[a]]) last = i;
                    if (last - i <= reach) next[line + i*stride[a]] = 1;
                }
            }
        });
        mask.swap(next);
    }
    objects::parallelFor(size_t(shape[2]), workers, [&](size_t k) {
        for (int64_t j = 0; j < shape[1]; ++j) for (int64_t i = 0; i < shape[0]; ++i)
            if (i < 2 || j < 2 || int64_t(k) < 2 || i >= shape[0]-2 || j >= shape[1]-2 || int64_t(k) >= shape[2]-2)
                mask[(int64_t(k)*shape[1] + j)*shape[0] + i] = 0;
    });
}

Point pointAt(std::span<const double> xyz, size_t i) { return {xyz[3*i], xyz[3*i+1], xyz[3*i+2]}; }

// Trilinear values of `coarse` at the active nodes of `fine`, over the coarse nodes that are active.
void prolong(const Level& coarse, const std::vector<double>& x, const Level& fine, std::vector<double>& out) {
    const auto shape = fine.grid.shape;
    fine.forNodes([&](int64_t n, size_t) {
        const int64_t i = n % shape[0], j = (n / shape[0]) % shape[1], k = n / (shape[0]*shape[1]);
        const Point p{fine.grid.origin[0] + fine.grid.cell*i, fine.grid.origin[1] + fine.grid.cell*j,
                      fine.grid.origin[2] + fine.grid.cell*k};
        int64_t base; std::array<double,3> f;
        if (!coarse.grid.locate(p, base, f)) { out[n] = 0; return; }
        std::array<double,corners> w; std::array<std::array<double,corners>,3> d;
        trilinear(f, w, d);
        double value = 0, total = 0;
        for (int c = 0; c < corners; ++c) if (coarse.active[base + coarse.offsets[c]]) {
            value += w[c] * x[base + coarse.offsets[c]]; total += w[c];
        }
        out[n] = total > 0 ? value / total : 0.;
    });
}

// Jacobi-preconditioned conjugate gradients on the active nodes, from the start in x.
void solveOnHost(const Level& level, const std::vector<double>& diagonal, const std::vector<double>& b,
                 std::vector<double>& x, const WindingFieldOptions& options, WindingFieldLevelReport& report)
{
    const size_t n = level.active.size();
    std::vector<double> r = b, p(n, 0.), ap(n, 0.);
    level.apply(x, ap);
    level.forNodes([&](int64_t m, size_t) { r[m] -= ap[m]; });
    std::vector<double> partial(level.chunks());
    const auto reduce = [&] { double total = 0; for (auto& v : partial) { total += v; v = 0; } return total; };
    level.forNodes([&](int64_t m, size_t block) { p[m] = r[m] / diagonal[m]; partial[block] += r[m] * p[m]; });
    double rz = reduce();
    // The scale of the problem: the preconditioned norm of the right-hand side.
    level.forNodes([&](int64_t m, size_t block) { partial[block] += b[m] * b[m] / diagonal[m]; });
    const double scale = reduce();
    if (!(scale > 0)) throw std::runtime_error("the winding field has no nonzero sample");
    for (; report.iterations < options.iterations && rz > options.tolerance*options.tolerance*scale; ++report.iterations) {
        const double pap = level.apply(p, ap);
        if (!(pap > 0)) throw std::runtime_error("the winding field system is not positive definite");
        const double alpha = rz / pap;
        level.forNodes([&](int64_t m, size_t block) {
            x[m] += alpha * p[m]; r[m] -= alpha * ap[m];
            partial[block] += r[m] * r[m] / diagonal[m];
        });
        const double next = reduce(), beta = next / rz;
        rz = next;
        level.forNodes([&](int64_t m, size_t) { p[m] = r[m] / diagonal[m] + beta * p[m]; });
    }
    report.residual = std::sqrt(rz / scale);
}

void solveOnDevice(const Level& level, const std::vector<double>& diagonal, const std::vector<double>& b,
                   std::vector<double>& x, const WindingFieldOptions& options, WindingFieldLevelReport& report)
{
#ifdef VC_OBJECT_STORE_HAS_CUDA
    static_assert(winding_field::rowCorners == corners);
    std::vector<int64_t> base(level.rows.size());
    std::vector<double> coefficient(level.rows.size() * corners), weight(level.rows.size());
    for (size_t r = 0; r < level.rows.size(); ++r) {
        base[r] = level.rows[r].base; weight[r] = level.rows[r].weight;
        std::copy(level.rows[r].c.begin(), level.rows[r].c.end(), coefficient.begin() + r*corners);
    }
    winding_field::System system;
    system.nodes = level.grid.nodes();
    const auto stride = level.grid.stride();
    std::copy(stride.begin(), stride.end(), system.stride);
    system.active = level.active.data(); system.smooth = level.smooth;
    system.rows = int64_t(base.size()); system.rowBase = base.data();
    system.rowCoefficient = coefficient.data(); system.rowWeight = weight.data();
    std::copy(level.offsets.begin(), level.offsets.end(), system.cornerOffset);
    system.diagonal = diagonal.data(); system.rightHandSide = b.data();
    const auto result = winding_field::solveCuda(system, x.data(), options.iterations, options.tolerance, options.device);
    report.iterations = result.iterations; report.residual = result.residual;
#else
    (void)level; (void)diagonal; (void)b; (void)x; (void)options; (void)report;
    throw std::runtime_error("this build has no CUDA winding field solve (VC_OBJECT_STORE_WITH_CUDA)");
#endif
}

}

WindingRegion windingRegion(const PackedFiberGeometry& geometry, std::span<const int64_t> winding,
                            std::span<const int64_t> family, std::span<const uint8_t> use,
                            int64_t seedFiber, int64_t seedPoint, const WindingRegionOptions& options)
{
    const size_t fibers = winding.size();
    if (family.size() != fibers || use.size() != fibers || seedFiber < 0 || size_t(seedFiber) >= fibers ||
        !(options.halfSize > 0) || !(options.windings >= 0) || !(options.maxPhase > 0 && options.maxPhase < .5) || !options.workers)
        throw std::invalid_argument("invalid winding region inputs");
    const auto [seedFirst, seedEnd] = geometry.pointRange(seedFiber);
    if (seedPoint < seedFirst || seedPoint >= seedEnd) throw std::invalid_argument("seed point is not on the seed fiber");
    if (!use[seedFiber]) throw std::invalid_argument("the seed fiber has no solved winding");
    const auto& seam = geometry.seam();
    const auto value = [&](size_t f, int64_t p, double centerPhase) {
        if (family[f] != 0 && family[f] != 1) throw std::invalid_argument("fiber family must be H or V");
        // One sheet has one label across the seam: take the seam's jump out around the centre.
        const double around = seam.windingPhase(geometry.point(p)) - centerPhase;
        return std::pair{double(winding[f] + geometry.turn(p)) + std::round(around) + (family[f] ? options.perpendicularOffset : 0.),
                         std::abs(around - std::round(around))};
    };
    WindingRegion out;
    out.center = geometry.point(seedPoint);
    const double centerPhase = seam.windingPhase(out.center);
    out.target = value(size_t(seedFiber), seedPoint, centerPhase).first;
    const size_t grain = 256, blocks = (fibers + grain - 1) / grain;
    std::vector<WindingRegion> parts(blocks);
    objects::parallelFor(blocks, options.workers, [&](size_t block) {
        auto& part = parts[block];
        for (size_t f = block*grain; f < std::min(fibers, (block+1)*grain); ++f) {
            if (!use[f]) continue;
            const auto [first, end] = geometry.pointRange(int64_t(f));
            for (int64_t p = first; p < end; ++p) {
                const auto q = geometry.point(p);
                bool inside = true;
                for (size_t a = 0; a < 3; ++a) inside &= std::abs(q[a] - out.center[a]) <= options.halfSize;
                if (!inside) continue;
                const auto [label, phase] = value(f, p, centerPhase);
                if (phase > options.maxPhase || std::abs(label - out.target) > options.windings) continue;
                // The arc this point stands for: half the way to each neighbour on the fiber.
                double arc = 0;
                if (p > first) arc += .5 * norm(minus(q, geometry.point(p-1)));
                if (p + 1 < end) arc += .5 * norm(minus(geometry.point(p+1), q));
                part.xyz.insert(part.xyz.end(), q.begin(), q.end());
                part.value.push_back(label - out.target); part.weight.push_back(arc);
                part.fiber.push_back(int64_t(f)); part.point.push_back(p);
            }
        }
    });
    for (auto& part : parts) {
        out.xyz.insert(out.xyz.end(), part.xyz.begin(), part.xyz.end());
        out.value.insert(out.value.end(), part.value.begin(), part.value.end());
        out.weight.insert(out.weight.end(), part.weight.begin(), part.weight.end());
        out.fiber.insert(out.fiber.end(), part.fiber.begin(), part.fiber.end());
        out.point.insert(out.point.end(), part.point.begin(), part.point.end());
    }
    return out;
}

bool WindingField::sample(const Point& p, double& value, Point& gradient) const
{
    const Grid grid{origin, cell, shape};
    int64_t base; std::array<double,3> f;
    if (!grid.locate(p, base, f)) return false;
    const auto offsets = cornerOffsets(grid);
    std::array<double,corners> w; std::array<std::array<double,corners>,3> d;
    trilinear(f, w, d);
    value = 0; gradient = {0, 0, 0};
    for (int c = 0; c < corners; ++c) {
        const int64_t n = base + offsets[c];
        if (!active[n]) return false;
        value += w[c] * values[n];
        for (int a = 0; a < 3; ++a) gradient[a] += d[a][c] * values[n] / cell;
    }
    return true;
}

WindingField solveWindingField(std::span<const double> xyz, std::span<const double> value, std::span<const double> weight,
                               std::span<const double> normalXyz, std::span<const double> normal,
                               std::span<const double> normalWeight, const Point& low, const Point& high,
                               const WindingFieldOptions& options)
{
    const size_t samples = value.size(), normals = normalWeight.size();
    if (xyz.size() != samples*3 || weight.size() != samples || normalXyz.size() != normals*3 || normal.size() != normals*3)
        throw std::invalid_argument("winding field sample column sizes differ");
    if (!samples) throw std::invalid_argument("a winding field needs samples");
    if (!(options.cell > 0) || !(options.spacing > 0) || !(options.smooth > 0) || !(options.normalWeight >= 0) ||
        !(options.maskRadius >= 0) || options.levels < 1 || options.iterations < 1 || !(options.tolerance > 0) || !options.workers || options.device < -1)
        throw std::invalid_argument("invalid winding field options");
    for (size_t a = 0; a < 3; ++a) if (!(high[a] > low[a])) throw std::invalid_argument("empty winding field box");

    WindingField field;
    Level previous; std::vector<double> previousX;
    for (int depth = options.levels - 1; depth >= 0; --depth) {
        Level level;
        level.workers = options.workers;
        const double cell = options.cell * double(int64_t(1) << depth);
        level.grid.cell = cell;
        for (size_t a = 0; a < 3; ++a) {
            // Two inactive shell nodes on each side, outside the box.
            level.grid.origin[a] = low[a] - 2*cell;
            level.grid.shape[a] = int64_t(std::ceil((high[a] - low[a]) / cell)) + 6;
        }
        level.offsets = cornerOffsets(level.grid);
        level.active.assign(size_t(level.grid.nodes()), 0);
        for (size_t i = 0; i < samples; ++i) {
            int64_t base; std::array<double,3> f;
            if (!level.grid.locate(pointAt(xyz, i), base, f)) throw std::invalid_argument("a winding field sample lies outside the box");
            for (int c = 0; c < corners; ++c) level.active[base + level.offsets[c]] = 1;
        }
        dilate(level.active, level.grid, std::max<int64_t>(2, int64_t(std::ceil(options.maskRadius / cell))), options.workers);
        level.buildSpans();
        // Lengths in units of `spacing`, so the weights do not depend on the cell:
        // cell volume (cell/spacing)^3 times the squared Hessian (spacing/cell)^4 of unit differences.
        level.smooth = options.smooth * options.spacing / cell;
        WindingFieldLevelReport report;
        report.cell = cell; report.nodes = level.grid.nodes();
        for (const auto& span : level.spans) report.activeNodes += span.count;
        std::array<double,corners> w; std::array<std::array<double,corners>,3> d;
        for (size_t i = 0; i < samples; ++i) {
            int64_t base; std::array<double,3> f;
            level.grid.locate(pointAt(xyz, i), base, f);
            if (!level.cellActive(base)) throw std::invalid_argument("a winding field sample touches the box boundary");
            trilinear(f, w, d);
            level.rows.push_back({base, w, weight[i] / options.spacing, value[i]});
            ++report.valueRows;
        }
        for (size_t i = 0; options.normalWeight > 0 && i < normals; ++i) {
            int64_t base; std::array<double,3> f;
            if (!level.grid.locate(pointAt(normalXyz, i), base, f) || !level.cellActive(base)) continue;
            Point n = pointAt(normal, i);
            if (!normalize(n)) throw std::invalid_argument("a winding field normal is zero or not finite");
            // Two tangents of the sheet: the gradient has no component along either.
            Point t1 = cross(n, std::abs(n[0]) < .7 ? Point{1, 0, 0} : Point{0, 1, 0});
            normalize(t1);
            const Point t2 = cross(n, t1);
            trilinear(f, w, d);
            for (const auto& t : {t1, t2}) {
                Row row{base, {}, options.normalWeight * normalWeight[i] / options.spacing, 0.};
                for (int c = 0; c < corners; ++c)
                    row.c[c] = (t[0]*d[0][c] + t[1]*d[1][c] + t[2]*d[2][c]) * options.spacing / cell;
                level.rows.push_back(row);
            }
            ++report.normalRows;
        }
        const size_t n = level.active.size();
        std::vector<double> x(n, 0.);
        const auto b = level.rightHandSide(), diagonal = level.diagonal();
        for (const auto& span : level.spans) for (int64_t m = span.first; m < span.first + span.count; ++m)
            if (!(diagonal[m] > 0)) throw std::runtime_error("an active winding field node has no equation");
        if (!previousX.empty()) prolong(previous, previousX, level, x);
        if (options.device >= 0) solveOnDevice(level, diagonal, b, x, options, report);
        else solveOnHost(level, diagonal, b, x, options, report);
        field.levels.push_back(report);
        if (!depth) {
            field.origin = level.grid.origin; field.cell = cell; field.shape = level.grid.shape;
            field.values = std::move(x); field.active = std::move(level.active);
        } else {
            previousX = std::move(x); previous = std::move(level);
        }
    }
    return field;
}

WindingSurface traceWindingSurface(const WindingField& field, const Point& seed, const Point& along,
                                   const WindingSurfaceOptions& options)
{
    if (!(options.step > 0) || options.radius < 1 || options.relaxSweeps < 0 || !(options.stretch > 0 && options.stretch < 1))
        throw std::invalid_argument("invalid winding surface options");
    const int64_t side = 2*options.radius + 1;
    WindingSurface out;
    out.rows = out.columns = side;
    out.xyz.assign(size_t(side*side*3), std::numeric_limits<double>::quiet_NaN());
    out.valid.assign(size_t(side*side), 0);
    // The transported in-sheet direction of the grid columns at every placed point.
    std::vector<Point> columnAxis(size_t(side*side));
    const auto position = [&](int64_t at) { return Point{out.xyz[3*at], out.xyz[3*at+1], out.xyz[3*at+2]}; };
    // Onto the level set along the gradient; false when it leaves the solved nodes.
    const auto project = [&](Point& p, Point& normal) {
        for (int iteration = 0; iteration < 20; ++iteration) {
            double value; Point gradient;
            if (!field.sample(p, value, gradient)) return false;
            const double squared = dot(gradient, gradient);
            if (!(squared > 1e-18)) return false;
            const double move = (value - options.level) / squared;
            p = axpy(p, -move, gradient);
            if (std::abs(move) * std::sqrt(squared) < 1e-3) {
                normal = gradient;
                return normalize(normal) && field.sample(p, value, gradient);
            }
        }
        return false;
    };
    constexpr std::array<std::array<int,2>,8> neighbours{{{0,1},{0,-1},{1,0},{-1,0},{1,1},{1,-1},{-1,1},{-1,-1}}};
    struct Neighbour { Point at; double distance; };
    const auto placedNeighbours = [&](int64_t row, int64_t column, std::vector<Neighbour>& found) {
        found.clear();
        for (const auto& e : neighbours) {
            const int64_t r = row + e[0], c = column + e[1];
            if (r < 0 || c < 0 || r >= side || c >= side || !out.valid[r*side + c]) continue;
            found.push_back({position(r*side + c), options.step * std::sqrt(double(e[0]*e[0] + e[1]*e[1]))});
        }
    };
    // Moves p on the level set toward its ideal distances from `found`.
    const auto fit = [&](Point& p, Point& normal, const std::vector<Neighbour>& found, int iterations) {
        for (int iteration = 0; iteration < iterations; ++iteration) {
            Point move{0, 0, 0};
            for (const auto& q : found) {
                Point direction = minus(p, q.at);
                const double length = norm(direction);
                if (!(length > 1e-9)) return false;
                move = axpy(move, -(length - q.distance) / (length * double(found.size())), direction);
            }
            move = axpy(move, -dot(move, normal), normal);
            p = axpy(p, 1., move);
            if (!project(p, normal)) return false;
        }
        return true;
    };
    const auto acceptable = [&](const Point& p, const std::vector<Neighbour>& found) {
        for (const auto& q : found)
            if (std::abs(norm(minus(p, q.at)) - q.distance) > options.stretch * q.distance) return false;
        return true;
    };

    Point start = seed, normal;
    if (!project(start, normal)) throw std::invalid_argument("the seed does not reach the level set inside the field");
    Point axis = axpy(along, -dot(along, normal), normal);
    if (!normalize(axis)) throw std::invalid_argument("the column direction is along the sheet normal at the seed");
    const int64_t center = options.radius*side + options.radius;
    std::copy(start.begin(), start.end(), out.xyz.begin() + 3*center);
    out.valid[center] = 1; columnAxis[center] = axis;

    // Most placed neighbours first, then the order found.
    struct Candidate { int count; int64_t order, at; };
    const auto later = [](const Candidate& a, const Candidate& b) { return a.count != b.count ? a.count < b.count : a.order > b.order; };
    std::priority_queue<Candidate, std::vector<Candidate>, decltype(later)> queue(later);
    std::vector<uint8_t> closed(size_t(side*side), 0);
    closed[center] = 1;
    int64_t order = 0;
    const auto countPlaced = [&](int64_t row, int64_t column) {
        int count = 0;
        for (const auto& e : neighbours) {
            const int64_t r = row + e[0], c = column + e[1];
            count += r >= 0 && c >= 0 && r < side && c < side && out.valid[r*side + c];
        }
        return count;
    };
    const auto offer = [&](int64_t row, int64_t column) {
        for (int k = 0; k < 4; ++k) {
            const int64_t r = row + neighbours[k][0], c = column + neighbours[k][1];
            if (r < 0 || c < 0 || r >= side || c >= side || closed[r*side + c]) continue;
            queue.push({countPlaced(r, c), order++, r*side + c});
        }
    };
    offer(options.radius, options.radius);
    std::vector<Neighbour> found;
    while (!queue.empty()) {
        const auto candidate = queue.top(); queue.pop();
        const int64_t at = candidate.at, row = at / side, column = at % side;
        if (closed[at]) continue;
        if (candidate.count != countPlaced(row, column)) { queue.push({countPlaced(row, column), candidate.order, at}); continue; }
        closed[at] = 1;
        // The start: every placed neighbour's own prediction, in its transported frame.
        Point guess{0, 0, 0}, guessAxis{0, 0, 0};
        int count = 0;
        for (const auto& e : neighbours) {
            const int64_t r = row + e[0], c = column + e[1];
            if (r < 0 || c < 0 || r >= side || c >= side || !out.valid[r*side + c]) continue;
            const Point q = position(r*side + c);
            double value; Point gradient;
            field.sample(q, value, gradient);
            normalize(gradient);
            const Point u = columnAxis[r*side + c], v = cross(gradient, u);
            // From the neighbour at (row+e0, column+e1) back to this point: -e0 rows (v), -e1 columns (u).
            guess = axpy(guess, 1., axpy(axpy(q, -options.step*e[1], u), -options.step*e[0], v));
            guessAxis = axpy(guessAxis, 1., u);
            ++count;
        }
        for (auto& v : guess) v /= count;
        Point pointNormal;
        placedNeighbours(row, column, found);
        if (!project(guess, pointNormal) || !fit(guess, pointNormal, found, 10) || !acceptable(guess, found)) continue;
        guessAxis = axpy(guessAxis, -dot(guessAxis, pointNormal), pointNormal);
        if (!normalize(guessAxis)) continue;
        std::copy(guess.begin(), guess.end(), out.xyz.begin() + 3*at);
        out.valid[at] = 1; columnAxis[at] = guessAxis;
        offer(row, column);
    }
    // Relax every point but the seed against all its placed neighbours, in place.
    for (int sweep = 0; sweep < options.relaxSweeps; ++sweep)
        for (int64_t at = 0; at < side*side; ++at) {
            if (!out.valid[at] || at == center) continue;
            placedNeighbours(at / side, at % side, found);
            Point p = position(at), pointNormal;
            double value; Point gradient;
            if (found.empty() || !field.sample(p, value, gradient)) continue;
            pointNormal = gradient;
            if (!normalize(pointNormal) || !fit(p, pointNormal, found, 1)) continue;
            std::copy(p.begin(), p.end(), out.xyz.begin() + 3*at);
        }
    return out;
}

}
