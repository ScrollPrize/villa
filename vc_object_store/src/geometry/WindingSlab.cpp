#include "vc_object_store/geometry/WindingSlab.hpp"
#include "vc_object_store/ParallelFor.hpp"
#include "geometry/Enclosed.hpp"
#include "geometry/PointOps.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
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
    if (!found || !(column >= 0 && row >= 0 && column <= double(s.side - 1) && row <= double(s.side - 1))) return false;
    // Beyond where the base's directions cross, the coordinates are those of another place.
    const auto q = patch(s, column, row);
    return dot(axpy(q.alongColumn, height, q.normalAlongColumn), cross(axpy(q.alongRow, height, q.normalAlongRow), q.normal)) > 0;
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

// The points of the start surface, the unplaced ones continued from the placed ones.
std::vector<double> continued(const WindingSurface& start)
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
    return xyz;
}

// The base from the start surface: `factor` nodes per start cell on the smooth (Catmull-Rom) surface through
// its points.
void setBase(const WindingSurface& start, int64_t factor, WindingSlab& s)
{
    const int64_t m = start.rows;
    const auto xyz = continued(start);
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

WindingSurface WindingSlab::surface(int64_t radius, double level, bool everywhere) const
{
    const int64_t centre = (side - 1) / 2;
    if (radius < 1 || radius > centre) throw std::invalid_argument("the winding slab does not reach that far");
    WindingSurface out;
    out.rows = out.columns = 2*radius + 1;
    out.xyz.assign(size_t(out.rows * out.columns * 3), std::numeric_limits<double>::quiet_NaN());
    out.valid.assign(size_t(out.rows * out.columns), 0);
    std::vector<std::array<int64_t,4>> rejected(size_t(out.rows), std::array<int64_t,4>{});
    objects::parallelFor(size_t(out.rows), workers, [&](size_t line) { const auto r = int64_t(line); for (int64_t c = 0; c < out.columns; ++c) {
        const int64_t row = centre - radius + r, column = centre - radius + c;
        if (!everywhere && !valid[row*side + column]) { ++rejected[line][3]; continue; }
        // The height at which the field is `level` over the node: it rises along the height, so it crosses the
        // level between two of its layers there once, and is linear between them.
        Point slab{double(column) * cell, double(row) * cell, 0};
        bool any = false, before = false;
        int crossings = 0;
        double last = 0, lastHeight = 0;
        for (int64_t k = 0; k < field.shape[2]; ++k) {
            const double height = field.heights.empty() ? field.origin[2] + field.cell * double(k) : field.heights[size_t(k)];
            double value; Point rise;
            const bool here = field.sample(Point{slab[0], slab[1], height}, value, rise);
            any = any || here;
            if (here && before && (last <= level) != (value <= level)) {
                slab[2] = lastHeight + (level - last) / (value - last) * (height - lastHeight);
                ++crossings;
            }
            before = here; last = value; lastHeight = height;
        }
        // The field of a slab rises along the height at every node.
        if (crossings > 1) throw std::runtime_error("the winding slab field crosses the level more than once over a base node");
        if (!crossings) { ++rejected[line][any ? 1 : 0]; continue; }
        const Point at = place(slab);
        std::copy(at.begin(), at.end(), out.xyz.begin() + 3*(r*out.columns + c));
        out.valid[r*out.columns + c] = 1;
    } });
    for (const auto& line : rejected) for (size_t k = 0; k < 4; ++k) out.rejected[k] += line[k];
    return out;
}

namespace {
// `start` with its holes closed: the points not placed that the placed ones enclose are put where the grid lines
// through their placed neighbours lead (between two of them, or on from two on one side).
WindingSurface closed(WindingSurface start)
{
    const int64_t rows = start.rows, columns = start.columns;
    auto inside = start.valid;
    fillEnclosed(inside.data(), rows, columns, columns, 1);
    for (bool placed = true; placed;) {
        placed = false;
        std::vector<int64_t> found;
        std::vector<double> at;
        for (int64_t r = 0; r < rows; ++r) for (int64_t c = 0; c < columns; ++c) {
            if (start.valid[r*columns + c] || !inside[r*columns + c]) continue;
            const auto have = [&](int64_t dr, int64_t dc) { return r + dr >= 0 && c + dc >= 0 && r + dr < rows && c + dc < columns && start.valid[(r + dr)*columns + c + dc]; };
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

WindingSurface evenWindingSurface(const WindingSurface& start, double step)
{
    if (!(step > 0)) throw std::invalid_argument("an even winding surface needs a step");
    // The sheet between and beyond the start points.
    WindingSlab sheet;
    sheet.side = start.rows;
    sheet.xyz = continued(closed(start));
    sheet.normal.assign(sheet.xyz.size(), 0.);
    const int64_t m = sheet.side, centre = (m - 1) / 2 * (m + 1);
    // Where on it each point lies, in start cells. The points move toward where their eight neighbours want them,
    // `step` (the diagonal ones its root-two-fold) away, the centre one stays: first every eighth point with
    // eight times the distances, then the points between those, down to all of them.
    std::vector<double> column(size_t(m * m)), row(column.size());
    for (int64_t i = 0; i < m * m; ++i) { column[i] = double(i % m); row[i] = double(i / m); }
    std::vector<Patch> at(column.size());
    int64_t stride = 1;
    while (stride < 8 && (m - 1) % (4 * stride) == 0 && (m - 1) / (2 * stride) >= 4) stride *= 2;
    for (; stride >= 1; stride /= 2) {
        for (int64_t r = 0; r < m; r += stride) for (int64_t c = 0; c < m; c += stride) at[r*m + c] = patch(sheet, column[r*m + c], row[r*m + c]);
        // Half the way at a time and no farther than a quarter of the distance between the points: where the
        // sheet is continued beyond its placed points its two directions can be nearly one.
        const double far = .25 * double(stride);
        for (int64_t iteration = 0; iteration < 200; ++iteration) {
            double most = 0;
            for (int64_t r0 = 0; r0 < m; r0 += stride) for (int64_t c0 = 0; c0 < m; c0 += stride) {
                const int64_t i = r0*m + c0;
                if (i == centre) continue;
                Point move{0, 0, 0};
                int near = 0;
                for (int dr = -1; dr <= 1; ++dr) for (int dc = -1; dc <= 1; ++dc) {
                    const int64_t r = r0 + dr*stride, c = c0 + dc*stride;
                    if ((!dr && !dc) || r < 0 || c < 0 || r >= m || c >= m) continue;
                    const Point d = minus(at[i].at, at[r*m + c].at);
                    const double length = std::sqrt(dot(d, d));
                    if (!(length > 0)) continue;
                    move = axpy(move, step * double(stride) * (dr && dc ? std::numbers::sqrt2 : 1.) / length - 1, d);
                    ++near;
                }
                // Within the sheet: the nearest step along its two directions there.
                const Point& a = at[i].alongColumn; const Point& b = at[i].alongRow;
                const double aa = dot(a, a), ab = dot(a, b), bb = dot(b, b), det = aa*bb - ab*ab;
                if (!near || !(det > 0)) continue;
                const double ma = dot(a, move) / near, mb = dot(b, move) / near;
                const double dc = std::clamp(.5 * (bb*ma - ab*mb) / det, -far, far), dr = std::clamp(.5 * (aa*mb - ab*ma) / det, -far, far);
                column[i] = std::clamp(column[i] + dc, -2., double(m + 1)); row[i] = std::clamp(row[i] + dr, -2., double(m + 1));
                at[i] = patch(sheet, column[i], row[i]);
                most = std::max({most, std::abs(dc), std::abs(dr)});
            }
            // To a hundredth of a start cell.
            if (most < 1e-2) break;
        }
        // The points between these: midway.
        const int64_t half = stride / 2;
        if (!half) break;
        for (int64_t r = 0; r < m; r += half) for (int64_t c = 0; c < m; c += half) {
            if (r % stride == 0 && c % stride == 0) continue;
            double sumColumn = 0, sumRow = 0; int near = 0;
            for (const int64_t r1 : {r - r % stride, r - r % stride + (r % stride ? stride : 0)}) for (const int64_t c1 : {c - c % stride, c - c % stride + (c % stride ? stride : 0)}) {
                sumColumn += column[r1*m + c1]; sumRow += row[r1*m + c1]; ++near;
            }
            column[r*m + c] = sumColumn / near; row[r*m + c] = sumRow / near;
        }
    }
    WindingSurface out;
    out.rows = out.columns = m;
    out.xyz.resize(sheet.xyz.size());
    out.valid.assign(size_t(m * m), 1);
    for (int64_t i = 0; i < m * m; ++i) { const Point p = patch(sheet, column[i], row[i]).at; std::copy(p.begin(), p.end(), out.xyz.begin() + 3*i); }
    return out;
}

WindingSurface cylinderSection(std::span<const double> xyz, const std::function<std::array<double,2>(const Point&)>& relative,
                               const Point& seed, double step, int64_t radius)
{
    const size_t count = xyz.size() / 3;
    if (count < 3 || !(step > 0) || radius < 1) throw std::invalid_argument("a cylinder section needs three points, a step and a radius");
    // The circle through the points' positions from the axis, by least squares on x^2 + y^2 + D x + E y + F
    // (about their mean, which keeps the sums small).
    std::vector<std::array<double,2>> from(count);
    std::array<double,2> mean{0, 0};
    for (size_t i = 0; i < count; ++i) { from[i] = relative(pointAt(xyz, i)); mean[0] += from[i][0] / double(count); mean[1] += from[i][1] / double(count); }
    Point rows[3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, right{0, 0, 0};
    for (const auto& p : from) {
        const double x = p[0] - mean[0], y = p[1] - mean[1], square = x*x + y*y;
        const Point u{x, y, 1};
        for (size_t a = 0; a < 3; ++a) { rows[a] = axpy(rows[a], u[a], u); right[a] -= u[a] * square; }
    }
    const double det = dot(rows[0], cross(rows[1], rows[2]));
    if (!(std::abs(det) > 0)) throw std::invalid_argument("the points of the sheet do not determine a cylinder");
    const Point columns[3] = {{rows[0][0], rows[1][0], rows[2][0]}, {rows[0][1], rows[1][1], rows[2][1]}, {rows[0][2], rows[1][2], rows[2][2]}};
    const double d = dot(right, cross(columns[1], columns[2])) / det, e = dot(columns[0], cross(right, columns[2])) / det, f = dot(columns[0], cross(columns[1], right)) / det;
    const std::array<double,2> centre{mean[0] - d/2, mean[1] - e/2};
    const double around = std::sqrt(d*d/4 + e*e/4 - f);
    // The heights of the slab over it rise away from the cylinder's own axis: that is outward only with the scroll axis inside.
    if (!(around > 0) || !(std::hypot(centre[0], centre[1]) < around)) throw std::invalid_argument("the sheet does not curve around the scroll axis");
    if (!(double(radius) * step < std::numbers::pi * around)) throw std::invalid_argument("the cylinder section is longer than a turn");
    const auto seedFrom = relative(seed);
    const double angle = std::atan2(seedFrom[1] - centre[1], seedFrom[0] - centre[0]);
    WindingSurface out;
    out.rows = out.columns = 2*radius + 1;
    out.xyz.resize(size_t(out.rows * out.columns * 3));
    out.valid.assign(size_t(out.rows * out.columns), 1);
    for (int64_t r = 0; r < out.rows; ++r) {
        const double z = seed[2] + double(r - radius) * step;
        const auto axis = relative(Point{0, 0, z});  // minus the axis' X and Y at z
        for (int64_t c = 0; c < out.columns; ++c) {
            const double turn = angle + double(c - radius) * step / around;
            const Point at{centre[0] - axis[0] + around * std::cos(turn), centre[1] - axis[1] + around * std::sin(turn), z};
            std::copy(at.begin(), at.end(), out.xyz.begin() + 3*(r*out.columns + c));
        }
    }
    return out;
}

WindingSlab solveWindingSlab(std::span<const double> xyz, std::span<const double> value, std::span<const double> weight,
                             std::span<const double> boundXyz, std::span<const double> boundLow,
                             std::span<const double> boundHigh, std::span<const double> boundWeight,
                             const WindingSurface& start, const WindingSlabOptions& slab, const WindingFieldOptions& options)
{
    const size_t count = value.size(), bounds = boundWeight.size();
    if (xyz.size() != count*3 || weight.size() != count || boundXyz.size() != bounds*3 || boundLow.size() != bounds || boundHigh.size() != bounds)
        throw std::invalid_argument("winding slab sample column sizes differ");
    if (!(slab.cell > 0) || slab.refine < 1 || !(slab.thick >= 0) || !slab.workers) throw std::invalid_argument("invalid winding slab options");
    WindingSlab out;
    out.cell = slab.cell; out.coarse = slab.refine; out.workers = slab.workers;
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
    // Where the sheet is: between its own samples along a row or a column of the base, and in what those nodes enclose.
    std::fill(out.valid.begin(), out.valid.end(), uint8_t(0));
    const auto nodeOf = [&](size_t i, int a) { return std::clamp<int64_t>(std::llround(at[3*i + a] / slab.cell), 0, out.side - 1); };
    std::vector<int64_t> first[2], last[2];
    for (int a = 0; a < 2; ++a) { first[a].assign(size_t(out.side), out.side); last[a].assign(size_t(out.side), -1); }
    for (size_t i = 0; i < count; ++i) {
        if (!over[i] || value[i] != 0) continue;
        // Along the row nodeOf(i, 1) the sample is at column nodeOf(i, 0), and the other way round.
        for (int a = 0; a < 2; ++a) { auto& low = first[a][nodeOf(i, 1 - a)]; auto& high = last[a][nodeOf(i, 1 - a)]; low = std::min(low, nodeOf(i, a)); high = std::max(high, nodeOf(i, a)); }
    }
    for (int64_t r = 0; r < out.side; ++r) for (int64_t c = 0; c < out.side; ++c)
        out.valid[r*out.side + c] = (c >= first[0][r] && c <= last[0][r]) || (r >= first[1][c] && r <= last[1][c]);
    fillEnclosed(out.valid.data(), out.side, out.side, out.side, 1);

    // The slab: over those nodes, as thick as asked or as the samples over them reach. Its samples.
    std::vector<double> slabXyz, slabValue, slabWeight, slabBoundXyz, slabLow, slabHigh, slabBoundWeight, normalXyz, normal, normalWeight;
    double lowest = std::numeric_limits<double>::infinity(), highest = -lowest;
    for (size_t i = 0; i < count + bounds; ++i) {
        if (!over[i] || !out.valid[nodeOf(i, 1)*out.side + nodeOf(i, 0)] || (slab.thick > 0 && std::abs(at[3*i + 2]) > slab.thick)) { ++out.outside; continue; }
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
    if (slabValue.empty()) throw std::invalid_argument("no winding slab sample lies in the slab");
    if (slab.thick > 0) { lowest = -slab.thick; highest = slab.thick; }
    auto columned = options;
    columned.risingAxis = 2;
    columned.columns = {out.valid, out.side, slab.cell, lowest, highest};
    const double extent = double(out.side - 1) * slab.cell, reach = options.maskRadius + options.cell;
    out.field = solveWindingField(slabXyz, slabValue, slabWeight, slabBoundXyz, slabLow, slabHigh, slabBoundWeight, normalXyz, normal, normalWeight,
                                  Point{0, 0, lowest - reach}, Point{extent, extent, highest + reach}, columned);
    return out;
}

}
