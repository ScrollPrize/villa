#include "vc_object_store/geometry/WindingSlab.hpp"
#include "vc_object_store/ParallelFor.hpp"
#include "geometry/PointOps.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace vc::geometry {
namespace {

Point node(const std::vector<double>& xyz, int64_t side, int64_t row, int64_t column) { return pointAt(xyz, size_t(row * side + column)); }

// The base between its nodes, bilinear; beyond the border the border cell continued.
struct Patch { Point at, alongColumn, alongRow, normal, normalAlongColumn, normalAlongRow; };
Patch patch(const WindingSlab& s, double column, double row)
{
    const int64_t c = std::clamp<int64_t>(int64_t(std::floor(column)), 0, s.side - 2), r = std::clamp<int64_t>(int64_t(std::floor(row)), 0, s.side - 2);
    const double fc = column - double(c), fr = row - double(r);
    const Point p00 = node(s.xyz, s.side, r, c), p01 = node(s.xyz, s.side, r, c + 1), p10 = node(s.xyz, s.side, r + 1, c), p11 = node(s.xyz, s.side, r + 1, c + 1);
    const Point n00 = node(s.normal, s.side, r, c), n01 = node(s.normal, s.side, r, c + 1), n10 = node(s.normal, s.side, r + 1, c), n11 = node(s.normal, s.side, r + 1, c + 1);
    Patch out;
    for (size_t a = 0; a < 3; ++a) {
        out.at[a] = (1-fr) * ((1-fc)*p00[a] + fc*p01[a]) + fr * ((1-fc)*p10[a] + fc*p11[a]);
        out.alongColumn[a] = (1-fr) * (p01[a] - p00[a]) + fr * (p11[a] - p10[a]);
        out.alongRow[a] = (1-fc) * (p10[a] - p00[a]) + fc * (p11[a] - p01[a]);
        out.normal[a] = (1-fr) * ((1-fc)*n00[a] + fc*n01[a]) + fr * ((1-fc)*n10[a] + fc*n11[a]);
        out.normalAlongColumn[a] = (1-fr) * (n01[a] - n00[a]) + fr * (n11[a] - n10[a]);
        out.normalAlongRow[a] = (1-fc) * (n10[a] - n00[a]) + fc * (n11[a] - n01[a]);
    }
    normalize(out.normal);
    return out;
}

// The node of the coarsest level nearest to p.
void nearest(const WindingSlab& s, const Point& p, double& column, double& row)
{
    double best = std::numeric_limits<double>::infinity();
    for (int64_t r = 0; r < s.side; r += s.coarse) for (int64_t c = 0; c < s.side; c += s.coarse) {
        const Point d = minus(p, node(s.xyz, s.side, r, c));
        const double squared = dot(d, d);
        if (squared < best) { best = squared; column = double(c); row = double(r); }
    }
}

// The base point (column, row) from which p lies along the direction there, and how far: p's height. From the
// start (column, row); false when there is none on the base.
bool foot(const WindingSlab& s, const Point& p, double& column, double& row, double& height)
{
    height = dot(minus(p, patch(s, column, row).at), patch(s, column, row).normal);
    bool found = false;
    for (int iteration = 0; iteration < 40 && !found; ++iteration) {
        const auto q = patch(s, column, row);
        // base + height * direction = p, in (column, row, height).
        const Point a = axpy(q.alongColumn, height, q.normalAlongColumn), b = axpy(q.alongRow, height, q.normalAlongRow), d = q.normal;
        const Point rest = minus(p, axpy(q.at, height, q.normal));
        const double det = dot(a, cross(b, d));
        if (!(std::abs(det) > 1e-12)) return false;
        const double da = dot(rest, cross(b, d)) / det, db = dot(a, cross(rest, d)) / det, dh = dot(a, cross(b, rest)) / det;
        // No farther than a start cell per step: beyond that the base is another.
        const double most = std::max(1., std::max(std::abs(da), std::abs(db)) / double(s.coarse));
        column = std::clamp(column + da / most, -1., double(s.side)); row = std::clamp(row + db / most, -1., double(s.side)); height += dh / most;
        found = std::abs(da) < 1e-4 && std::abs(db) < 1e-4;
    }
    return found && column >= 0 && row >= 0 && column <= double(s.side - 1) && row <= double(s.side - 1);
}

// The directions of the height: the base's normals taken over `span` nodes to either side.
void setNormals(WindingSlab& s, int64_t span, size_t workers)
{
    s.normal.resize(s.xyz.size());
    objects::parallelFor(size_t(s.side), workers, [&](size_t line) {
        const auto r = int64_t(line);
        for (int64_t c = 0; c < s.side; ++c) {
            const Point alongColumn = minus(node(s.xyz, s.side, r, std::min(c + span, s.side - 1)), node(s.xyz, s.side, r, std::max<int64_t>(c - span, 0)));
            const Point alongRow = minus(node(s.xyz, s.side, std::min(r + span, s.side - 1), c), node(s.xyz, s.side, std::max<int64_t>(r - span, 0), c));
            Point normal = cross(alongColumn, alongRow);
            if (!normalize(normal)) throw std::runtime_error("the winding slab base folds onto itself");
            std::copy(normal.begin(), normal.end(), s.normal.begin() + 3*(r*s.side + c));
        }
    });
}

// The base from the traced start surface: its unplaced points continued from the placed ones, then
// `factor` nodes per start cell on the smooth (Catmull-Rom) surface through the start points.
void setBase(const WindingSurface& start, int64_t factor, WindingSlab& s)
{
    const int64_t m = start.rows;
    if (start.columns != m || m < 3 || !(m & 1)) throw std::invalid_argument("the winding slab start surface must be square with an odd side of at least 3");
    std::vector<double> xyz = start.xyz;
    std::vector<uint8_t> placed = start.valid;
    for (bool open = true; open;) {
        open = false;
        bool progress = false;
        const auto before = placed;
        for (int64_t r = 0; r < m; ++r) for (int64_t c = 0; c < m; ++c) {
            if (before[r*m + c]) continue;
            Point total{0, 0, 0};
            int count = 0;
            for (int dr = -1; dr <= 1; ++dr) for (int dc = -1; dc <= 1; ++dc) {
                const int64_t r1 = r + dr, c1 = c + dc, r2 = r + 2*dr, c2 = c + 2*dc;
                if ((!dr && !dc) || r2 < 0 || c2 < 0 || r2 >= m || c2 >= m || !before[r1*m + c1] || !before[r2*m + c2]) continue;
                total = axpy(total, 1., axpy(axpy(Point{0, 0, 0}, 2., node(xyz, m, r1, c1)), -1., node(xyz, m, r2, c2)));
                ++count;
            }
            if (!count) { open = true; continue; }
            for (size_t a = 0; a < 3; ++a) xyz[3*(r*m + c) + a] = total[a] / count;
            placed[r*m + c] = 1; progress = true;
        }
        if (open && !progress) throw std::invalid_argument("the winding slab start surface has too few placed points");
    }
    // The start points, continued by one beyond the border.
    const auto along = [&](int64_t r, int64_t c) {
        if (c < 0) return axpy(axpy(Point{0, 0, 0}, 2., node(xyz, m, r, 0)), -1., node(xyz, m, r, 1));
        if (c >= m) return axpy(axpy(Point{0, 0, 0}, 2., node(xyz, m, r, m - 1)), -1., node(xyz, m, r, m - 2));
        return node(xyz, m, r, c);
    };
    const auto point = [&](int64_t r, int64_t c) {
        if (r < 0) return axpy(axpy(Point{0, 0, 0}, 2., along(0, c)), -1., along(1, c));
        if (r >= m) return axpy(axpy(Point{0, 0, 0}, 2., along(m - 1, c)), -1., along(m - 2, c));
        return along(r, c);
    };
    const auto weights = [](double f) {
        return std::array<double,4>{-.5*f*f*f + f*f - .5*f, 1.5*f*f*f - 2.5*f*f + 1, -1.5*f*f*f + 2*f*f + .5*f, .5*f*f*f - .5*f*f};
    };
    s.side = (m - 1) * factor + 1;
    s.xyz.assign(size_t(s.side * s.side * 3), 0.);
    s.valid.assign(size_t(s.side * s.side), 0);
    for (int64_t row = 0; row < s.side; ++row) for (int64_t column = 0; column < s.side; ++column) {
        const int64_t r = std::min(row / factor, m - 2), c = std::min(column / factor, m - 2);
        const auto wr = weights(double(row - r*factor) / double(factor)), wc = weights(double(column - c*factor) / double(factor));
        Point at{0, 0, 0};
        for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) at = axpy(at, wr[i] * wc[j], point(r - 1 + i, c - 1 + j));
        std::copy(at.begin(), at.end(), s.xyz.begin() + 3*(row*s.side + column));
        s.valid[row*s.side + column] = start.valid[r*m + c] && start.valid[r*m + c + 1] && start.valid[(r+1)*m + c] && start.valid[(r+1)*m + c + 1];
    }
}

}

bool WindingSlab::locate(const Point& p, Point& slab) const
{
    double column = 0, row = 0, height = 0;
    nearest(*this, p, column, row);
    if (!foot(*this, p, column, row, height)) return false;
    slab = {column * cell, row * cell, height};
    return true;
}

Point WindingSlab::place(const Point& slab) const
{
    const auto q = patch(*this, slab[0] / cell, slab[1] / cell);
    return axpy(q.at, slab[2], q.normal);
}

bool WindingSlab::sample(const Point& p, double& value, Point& gradient) const
{
    Point slab, rise;
    if (!locate(p, slab) || !field.sample(slab, value, rise)) return false;
    // The gradient in level-0 voxels: the slab's axes at p are a, b and d there.
    const auto q = patch(*this, slab[0] / cell, slab[1] / cell);
    Point a = axpy(q.alongColumn, slab[2], q.normalAlongColumn), b = axpy(q.alongRow, slab[2], q.normalAlongRow);
    for (auto& v : a) v /= cell;
    for (auto& v : b) v /= cell;
    const Point d = q.normal;
    const double det = dot(a, cross(b, d));
    if (!(std::abs(det) > 1e-12)) return false;
    const Point u = cross(b, d), v = cross(d, a), w = cross(a, b);
    for (size_t k = 0; k < 3; ++k) gradient[k] = (rise[0]*u[k] + rise[1]*v[k] + rise[2]*w[k]) / det;
    return true;
}

WindingSurface WindingSlab::surface(int64_t radius, double level) const
{
    const int64_t centre = (side - 1) / 2;
    if (radius < 1 || radius > centre) throw std::invalid_argument("the winding slab does not reach that far");
    WindingSurface out;
    out.rows = out.columns = 2*radius + 1;
    out.xyz.assign(size_t(out.rows * out.columns * 3), std::numeric_limits<double>::quiet_NaN());
    out.valid.assign(size_t(out.rows * out.columns), 0);
    for (int64_t r = 0; r < out.rows; ++r) for (int64_t c = 0; c < out.columns; ++c) {
        const int64_t row = centre - radius + r, column = centre - radius + c;
        if (!valid[row*side + column]) { ++out.rejected[3]; continue; }
        // The height at which the field is `level` over the node.
        Point slab{double(column) * cell, double(row) * cell, 0};
        bool found = false, inside = true;
        for (int iteration = 0; iteration < 30 && !found && inside; ++iteration) {
            double value; Point rise;
            inside = field.sample(slab, value, rise) && rise[2] > 0;
            if (!inside) break;
            const double move = (value - level) / rise[2];
            slab[2] -= move;
            found = std::abs(move) < 1e-3;
        }
        if (!found) { ++out.rejected[inside ? 1 : 0]; continue; }
        const Point at = place(slab);
        std::copy(at.begin(), at.end(), out.xyz.begin() + 3*(r*out.columns + c));
        out.valid[r*out.columns + c] = 1;
    }
    return out;
}

namespace {
// `start` with its holes closed: the points not placed that the placed ones enclose are put where the grid lines
// through their placed neighbours lead (between two of them, or on from two on one side). The slab only needs a
// base there; where the sheet is, the field says.
WindingSurface closed(WindingSurface start)
{
    const int64_t rows = start.rows, columns = start.columns;
    const auto in = [&](int64_t r, int64_t c) { return r >= 0 && c >= 0 && r < rows && c < columns; };
    // The points not placed that reach the grid's edge stay as they are.
    std::vector<uint8_t> open(size_t(rows * columns), 0);
    std::vector<int64_t> front;
    for (int64_t r = 0; r < rows; ++r) for (int64_t c = 0; c < columns; ++c)
        if ((r == 0 || c == 0 || r == rows - 1 || c == columns - 1) && !start.valid[r*columns + c]) { open[r*columns + c] = 1; front.push_back(r*columns + c); }
    while (!front.empty()) {
        const int64_t n = front.back(); front.pop_back();
        for (const auto [dr, dc] : {std::pair{-1, 0}, std::pair{1, 0}, std::pair{0, -1}, std::pair{0, 1}}) {
            const int64_t r = n / columns + dr, c = n % columns + dc;
            if (!in(r, c) || start.valid[r*columns + c] || open[r*columns + c]) continue;
            open[r*columns + c] = 1; front.push_back(r*columns + c);
        }
    }
    for (bool placed = true; placed;) {
        placed = false;
        std::vector<int64_t> found;
        std::vector<double> at;
        for (int64_t r = 0; r < rows; ++r) for (int64_t c = 0; c < columns; ++c) {
            if (start.valid[r*columns + c] || open[r*columns + c]) continue;
            const auto have = [&](int64_t dr, int64_t dc) { return in(r + dr, c + dc) && start.valid[(r + dr)*columns + c + dc]; };
            const auto point = [&](int64_t dr, int64_t dc, int k) { return start.xyz[3*((r + dr)*columns + c + dc) + k]; };
            double sum[3] = {0, 0, 0}; int count = 0;
            for (const auto [dr, dc] : {std::pair{-1, 0}, std::pair{1, 0}, std::pair{0, -1}, std::pair{0, 1}}) {
                if (!have(dr, dc)) continue;
                if (have(-dr, -dc)) { for (int k = 0; k < 3; ++k) sum[k] += .5 * (point(dr, dc, k) + point(-dr, -dc, k)); ++count; }
                else if (have(2*dr, 2*dc)) { for (int k = 0; k < 3; ++k) sum[k] += 2 * point(dr, dc, k) - point(2*dr, 2*dc, k); ++count; }
            }
            if (!count) continue;
            found.push_back(r*columns + c);
            for (int k = 0; k < 3; ++k) at.push_back(sum[k] / count);
        }
        for (size_t i = 0; i < found.size(); ++i) {
            std::copy(at.begin() + 3*i, at.begin() + 3*i + 3, start.xyz.begin() + 3*found[i]);
            start.valid[found[i]] = 1;
            placed = true;
        }
    }
    return start;
}
}

WindingSlab solveWindingSlab(std::span<const double> xyz, std::span<const double> value, std::span<const double> weight,
                             std::span<const double> boundXyz, std::span<const double> boundLow,
                             std::span<const double> boundHigh, std::span<const double> boundWeight,
                             const WindingSurface& start, const WindingSlabOptions& slab, const WindingFieldOptions& options)
{
    const size_t count = value.size(), bounds = boundWeight.size();
    if (xyz.size() != count*3 || weight.size() != count || boundXyz.size() != bounds*3 || boundLow.size() != bounds || boundHigh.size() != bounds)
        throw std::invalid_argument("winding slab sample column sizes differ");
    if (!(slab.cell > 0) || slab.refine < 1 || !slab.workers) throw std::invalid_argument("invalid winding slab options");
    WindingSlab out;
    out.cell = slab.cell; out.coarse = slab.refine;
    setBase(closed(start), out.coarse, out);
    setNormals(out, std::max(out.coarse, int64_t(std::ceil(2 * options.spacing / slab.cell))), slab.workers);

    // The samples and bounds in slab coordinates; those not over the base are left out.
    std::vector<double> at(3 * (count + bounds));
    std::vector<uint8_t> over(count + bounds, 0);
    objects::parallelFor(count + bounds, slab.workers, [&](size_t i) {
        Point to;
        over[i] = out.locate(i < count ? pointAt(xyz, i) : pointAt(boundXyz, i - count), to);
        std::copy(to.begin(), to.end(), at.begin() + 3*i);
    });
    std::vector<double> slabXyz, slabValue, slabWeight, slabBoundXyz, slabLow, slabHigh, slabBoundWeight, normalXyz, normal, normalWeight;
    double lowest = std::numeric_limits<double>::infinity(), highest = -lowest;
    for (size_t i = 0; i < count + bounds; ++i) {
        if (!over[i]) { ++out.outside; continue; }
        lowest = std::min(lowest, at[3*i + 2]); highest = std::max(highest, at[3*i + 2]);
        auto& to = i < count ? slabXyz : slabBoundXyz;
        to.insert(to.end(), at.begin() + 3*i, at.begin() + 3*i + 3);
        if (i < count) {
            slabValue.push_back(value[i]); slabWeight.push_back(weight[i]);
            // The field rises along the height everywhere.
            normalXyz.insert(normalXyz.end(), at.begin() + 3*i, at.begin() + 3*i + 3);
            normal.insert(normal.end(), {0., 0., 1.}); normalWeight.push_back(weight[i]);
        } else {
            slabLow.push_back(boundLow[i - count]); slabHigh.push_back(boundHigh[i - count]); slabBoundWeight.push_back(boundWeight[i - count]);
        }
    }
    if (slabValue.empty()) throw std::invalid_argument("no winding slab sample lies over the start surface");
    const double extent = double(out.side - 1) * slab.cell, reach = options.maskRadius + options.cell;
    out.field = solveWindingField(slabXyz, slabValue, slabWeight, slabBoundXyz, slabLow, slabHigh, slabBoundWeight, normalXyz, normal, normalWeight,
                                  Point{0, 0, lowest - reach}, Point{extent, extent, highest + reach}, options);
    return out;
}

}
