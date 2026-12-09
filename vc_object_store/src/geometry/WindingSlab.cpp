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

Point node(const std::vector<double>& xyz, int64_t columns, int64_t row, int64_t column) { return pointAt(xyz, size_t(row * columns + column)); }

// The base between its nodes, bilinear; beyond the border the border cell continued.
struct Patch { Point at, alongColumn, alongRow, normal, normalAlongColumn, normalAlongRow; };
Patch patch(const WindingSlab& s, double column, double row)
{
    const int64_t c = std::clamp<int64_t>(int64_t(std::floor(column)), 0, s.columns - 2), r = std::clamp<int64_t>(int64_t(std::floor(row)), 0, s.rows - 2);
    const double fc = column - double(c), fr = row - double(r);
    const Point p00 = node(s.xyz, s.columns, r, c), p01 = node(s.xyz, s.columns, r, c + 1), p10 = node(s.xyz, s.columns, r + 1, c), p11 = node(s.xyz, s.columns, r + 1, c + 1);
    const Point n00 = node(s.normal, s.columns, r, c), n01 = node(s.normal, s.columns, r, c + 1), n10 = node(s.normal, s.columns, r + 1, c), n11 = node(s.normal, s.columns, r + 1, c + 1);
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

// How the slab's three axes are turned at height `height` over the patch: positive where its coordinates are in the
// order of the volume's, zero and below where the height lines have crossed.
double turned(const Patch& q, double height)
{
    return dot(axpy(q.alongColumn, height, q.normalAlongColumn), cross(axpy(q.alongRow, height, q.normalAlongRow), q.normal));
}

// The node of the coarsest level nearest to p.
void nearest(const WindingSlab& s, const Point& p, double& column, double& row)
{
    double best = std::numeric_limits<double>::infinity();
    for (int64_t r = 0; r < s.rows; r += s.coarse) for (int64_t c = 0; c < s.columns; c += s.coarse) {
        const Point d = minus(p, node(s.xyz, s.columns, r, c));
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
        column = std::clamp(column + da / most, -1., double(s.columns)); row = std::clamp(row + db / most, -1., double(s.rows)); height += dh / most;
        found = std::abs(da) < 1e-4 && std::abs(db) < 1e-4;
    }
    if (!found || !(column >= 0 && row >= 0 && column <= double(s.columns - 1) && row <= double(s.rows - 1))) return false;
    // Beyond where the base's directions cross, the coordinates are those of another place.
    return turned(patch(s, column, row), height) > 0;
}

// The directions of the height: the base's normals taken over `span` nodes to either side.
void setNormals(WindingSlab& s, int64_t span, size_t workers)
{
    s.normal.resize(s.xyz.size());
    objects::parallelFor(size_t(s.rows), workers, [&](size_t line) {
        const auto r = int64_t(line);
        for (int64_t c = 0; c < s.columns; ++c) {
            const Point alongColumn = minus(node(s.xyz, s.columns, r, std::min(c + span, s.columns - 1)), node(s.xyz, s.columns, r, std::max<int64_t>(c - span, 0)));
            const Point alongRow = minus(node(s.xyz, s.columns, std::min(r + span, s.rows - 1), c), node(s.xyz, s.columns, std::max<int64_t>(r - span, 0), c));
            Point normal = cross(alongColumn, alongRow);
            if (!normalize(normal)) throw std::runtime_error("the winding slab base folds onto itself");
            std::copy(normal.begin(), normal.end(), s.normal.begin() + 3*(r*s.columns + c));
        }
    });
}

// The least a base cell is left of over the heights from `low` to `high`, seen at its corner (fc, fr): the volume
// its two sides there and the height direction span, against the cell's own area. Zero and below: the height
// lines have crossed.
double leastSpread(const WindingSlab& s, int64_t r, int64_t c, int fc, int fr, double low, double high)
{
    const Point p00 = node(s.xyz, s.columns, r, c), p01 = node(s.xyz, s.columns, r, c + 1), p10 = node(s.xyz, s.columns, r + 1, c), p11 = node(s.xyz, s.columns, r + 1, c + 1);
    const Point n00 = node(s.normal, s.columns, r, c), n01 = node(s.normal, s.columns, r, c + 1), n10 = node(s.normal, s.columns, r + 1, c), n11 = node(s.normal, s.columns, r + 1, c + 1);
    const Point a0 = fr ? minus(p11, p10) : minus(p01, p00), a1 = fr ? minus(n11, n10) : minus(n01, n00);
    const Point b0 = fc ? minus(p11, p01) : minus(p10, p00), b1 = fc ? minus(n11, n01) : minus(n10, n00);
    const Point d = fr ? (fc ? n11 : n10) : (fc ? n01 : n00);
    // The volume is a parabola in the height.
    const Point flat = cross(a0, b0);
    const double q0 = dot(flat, d), q1 = dot(cross(a0, b1), d) + dot(cross(a1, b0), d), q2 = dot(cross(a1, b1), d);
    const auto at = [&](double h) { return q0 + h * (q1 + h * q2); };
    double least = std::min(at(low), at(high));
    if (q2 > 0 && -q1 / (2*q2) > low && -q1 / (2*q2) < high) least = std::min(least, at(-q1 / (2*q2)));
    const double area = std::sqrt(dot(flat, flat));
    return area > 0 ? least / area : -1.;
}

// work(i) for the i below `count`, on the workers when they are many.
template<class F> void each(size_t count, size_t workers, const F& work)
{
    const size_t grain = 1024, blocks = (count + grain - 1) / grain;
    objects::parallelFor(blocks, blocks < 8 ? 1 : workers, [&](size_t block) { for (size_t i = block*grain; i < std::min(count, (block + 1)*grain); ++i) work(i); });
}

// The height directions made alike where the height lines would come nearer than `kept` allows between the
// heights `low` and `high` over the base cells with a node marked in `within`: around each such cell, and the
// farther around the longer it stays one, each direction becomes the mean of itself and its neighbours. True
// when any changed.
bool untangle(WindingSlab& s, const std::vector<uint8_t>& within, double low, double high, size_t workers)
{
    const double kept = .25;  // of a base cell's area is left at the least
    const int64_t rows = s.rows, columns = s.columns, across = columns - 1;
    std::vector<uint8_t> loose(size_t(rows * columns), 0), steep(loose.size(), 0), tight(size_t((rows - 1) * across), 0), listed(tight.size(), 0);
    std::vector<int> age(tight.size(), 0);
    // The cells to look at: all at first, then those with a node that changed.
    std::vector<int64_t> cells, nodes;
    for (int64_t r = 0; r + 1 < rows; ++r) for (int64_t c = 0; c + 1 < columns; ++c)
        if (within[r*columns + c] || within[r*columns + c + 1] || within[(r+1)*columns + c] || within[(r+1)*columns + c + 1]) cells.push_back(r*across + c);
    std::vector<double> turnedTo, movedTo;
    for (int round = 0;; ++round) {
        each(cells.size(), workers, [&](size_t i) {
            const int64_t r = cells[i] / across, c = cells[i] % across;
            bool crossing = false;
            for (int fr = 0; fr < 2; ++fr) for (int fc = 0; fc < 2; ++fc) crossing |= !(leastSpread(s, r, c, fc, fr, low, high) >= kept);
            tight[cells[i]] = crossing;
        });
        int64_t crossing = 0;
        nodes.clear();
        for (const auto cell : cells) {
            if (!tight[cell]) { age[cell] = 0; continue; }
            ++crossing;
            // A cell that stays one is where the base itself is too steep against any such directions: its nodes move
            // toward their neighbours too.
            const int64_t r = cell / across, c = cell % across, around = age[cell]++ / 8;
            for (int64_t r1 = std::max<int64_t>(r - around, 0); r1 <= std::min(r + 1 + around, rows - 1); ++r1)
                for (int64_t c1 = std::max<int64_t>(c - around, 0); c1 <= std::min(c + 1 + around, columns - 1); ++c1) {
                    if (!loose[r1*columns + c1]) { loose[r1*columns + c1] = 1; nodes.push_back(r1*columns + c1); }
                    steep[r1*columns + c1] |= around > 0;
                }
        }
        if (!crossing) return round > 0;
        if (round == 2000) throw std::runtime_error("the height lines of the winding slab cross over " + std::to_string(crossing) + " of its base cells");
        turnedTo.resize(3 * nodes.size()); movedTo.resize(3 * nodes.size());
        for (int sweep = 0; sweep < 4; ++sweep) {
            each(nodes.size(), workers, [&](size_t i) {
                const int64_t r = nodes[i] / columns, c = nodes[i] % columns;
                Point mean{0, 0, 0};
                for (int64_t r1 = std::max<int64_t>(r - 1, 0); r1 <= std::min(r + 1, rows - 1); ++r1)
                    for (int64_t c1 = std::max<int64_t>(c - 1, 0); c1 <= std::min(c + 1, columns - 1); ++c1) mean = axpy(mean, 1., node(s.normal, columns, r1, c1));
                if (!normalize(mean)) mean = node(s.normal, columns, r, c);
                std::copy(mean.begin(), mean.end(), turnedTo.begin() + 3*i);
                Point to = node(s.xyz, columns, r, c);
                // A node on the border stays on it: there the neighbours along the border only; a corner stays.
                const int64_t dr = c == 0 || c == columns - 1 ? 1 : 0, dc = r == 0 || r == rows - 1 ? 1 : 0;
                if (steep[nodes[i]] && !(dr && dc)) {
                    const bool border = dr || dc;
                    Point middle{0, 0, 0};
                    int near = 0;
                    for (int64_t r1 = r - 1; r1 <= r + 1; ++r1) for (int64_t c1 = c - 1; c1 <= c + 1; ++c1) {
                        if (r1 < 0 || c1 < 0 || r1 >= rows || c1 >= columns || (border && (std::abs(r1 - r) != dr || std::abs(c1 - c) != dc))) continue;
                        middle = axpy(middle, 1., node(s.xyz, columns, r1, c1)); ++near;
                    }
                    for (size_t a = 0; a < 3; ++a) to[a] = .5 * (to[a] + middle[a] / near);
                }
                std::copy(to.begin(), to.end(), movedTo.begin() + 3*i);
            });
            for (size_t i = 0; i < nodes.size(); ++i) {
                std::copy(turnedTo.begin() + 3*i, turnedTo.begin() + 3*i + 3, s.normal.begin() + 3*nodes[i]);
                std::copy(movedTo.begin() + 3*i, movedTo.begin() + 3*i + 3, s.xyz.begin() + 3*nodes[i]);
            }
        }
        for (const auto cell : cells) listed[cell] = 0;
        cells.clear();
        for (const auto n : nodes) {
            loose[n] = steep[n] = 0;
            const int64_t r = n / columns, c = n % columns;
            for (int64_t r1 = std::max<int64_t>(r - 1, 0); r1 <= std::min(r, rows - 2); ++r1) for (int64_t c1 = std::max<int64_t>(c - 1, 0); c1 <= std::min(c, columns - 2); ++c1) {
                const int64_t cell = r1*across + c1;
                if (!listed[cell] && (within[r1*columns + c1] || within[r1*columns + c1 + 1] || within[(r1+1)*columns + c1] || within[(r1+1)*columns + c1 + 1])) { listed[cell] = 1; cells.push_back(cell); }
            }
        }
    }
}

// The points of the start surface, the unplaced ones continued from the placed ones.
std::vector<double> continued(const WindingSurface& start)
{
    const int64_t rows = start.rows, m = start.columns;
    if (rows < 3 || m < 3 || !(rows & 1) || !(m & 1)) throw std::invalid_argument("the winding slab start surface must have odd sides of at least 3");
    std::vector<double> xyz = start.xyz;
    std::vector<uint8_t> placed = start.valid;
    for (bool open = true; open;) {
        open = false;
        bool progress = false;
        const auto before = placed;
        for (int64_t r = 0; r < rows; ++r) for (int64_t c = 0; c < m; ++c) {
            if (before[r*m + c]) continue;
            Point total{0, 0, 0};
            int count = 0;
            for (int dr = -1; dr <= 1; ++dr) for (int dc = -1; dc <= 1; ++dc) {
                const int64_t r1 = r + dr, c1 = c + dc, r2 = r + 2*dr, c2 = c + 2*dc;
                if ((!dr && !dc) || r2 < 0 || c2 < 0 || r2 >= rows || c2 >= m || !before[r1*m + c1] || !before[r2*m + c2]) continue;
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

// The base from the rough one: `factor` nodes per cell of it on the smooth (Catmull-Rom) surface through its
// nodes, with its directions between them.
void setBase(const WindingSlab& rough, int64_t factor, WindingSlab& s)
{
    const int64_t rows = rough.rows, m = rough.columns;
    const auto& xyz = rough.xyz;
    // The start points, continued by one beyond the border.
    const auto along = [&](int64_t r, int64_t c) {
        if (c < 0) return axpy(axpy(Point{0, 0, 0}, 2., node(xyz, m, r, 0)), -1., node(xyz, m, r, 1));
        if (c >= m) return axpy(axpy(Point{0, 0, 0}, 2., node(xyz, m, r, m - 1)), -1., node(xyz, m, r, m - 2));
        return node(xyz, m, r, c);
    };
    const auto point = [&](int64_t r, int64_t c) {
        if (r < 0) return axpy(axpy(Point{0, 0, 0}, 2., along(0, c)), -1., along(1, c));
        if (r >= rows) return axpy(axpy(Point{0, 0, 0}, 2., along(rows - 1, c)), -1., along(rows - 2, c));
        return along(r, c);
    };
    const auto weights = [](double f) {
        return std::array<double,4>{-.5*f*f*f + f*f - .5*f, 1.5*f*f*f - 2.5*f*f + 1, -1.5*f*f*f + 2*f*f + .5*f, .5*f*f*f - .5*f*f};
    };
    s.rows = (rows - 1) * factor + 1; s.columns = (m - 1) * factor + 1;
    s.xyz.assign(size_t(s.rows * s.columns * 3), 0.);
    s.normal.assign(s.xyz.size(), 0.);
    s.valid.assign(size_t(s.rows * s.columns), 0);
    for (int64_t row = 0; row < s.rows; ++row) for (int64_t column = 0; column < s.columns; ++column) {
        const int64_t r = std::min(row / factor, rows - 2), c = std::min(column / factor, m - 2);
        const auto wr = weights(double(row - r*factor) / double(factor)), wc = weights(double(column - c*factor) / double(factor));
        Point at{0, 0, 0};
        for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) at = axpy(at, wr[i] * wc[j], point(r - 1 + i, c - 1 + j));
        std::copy(at.begin(), at.end(), s.xyz.begin() + 3*(row*s.columns + column));
        const double fr = double(row - r*factor) / double(factor), fc = double(column - c*factor) / double(factor);
        Point to{0, 0, 0};
        for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) to = axpy(to, (i ? fr : 1 - fr) * (j ? fc : 1 - fc), node(rough.normal, m, r + i, c + j));
        if (!normalize(to)) throw std::runtime_error("the winding slab base folds onto itself");
        std::copy(to.begin(), to.end(), s.normal.begin() + 3*(row*s.columns + column));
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

WindingSurface WindingSlab::surface(int64_t rowRadius, int64_t columnRadius, double level, bool everywhere) const
{
    const int64_t centreRow = (rows - 1) / 2, centreColumn = (columns - 1) / 2;
    if (rowRadius < 1 || columnRadius < 1 || rowRadius > centreRow || columnRadius > centreColumn) throw std::invalid_argument("the winding slab does not reach that far");
    WindingSurface out;
    out.rows = 2*rowRadius + 1; out.columns = 2*columnRadius + 1;
    out.xyz.assign(size_t(out.rows * out.columns * 3), std::numeric_limits<double>::quiet_NaN());
    out.valid.assign(size_t(out.rows * out.columns), 0);
    std::vector<std::array<int64_t,4>> rejected(size_t(out.rows), std::array<int64_t,4>{});
    objects::parallelFor(size_t(out.rows), workers, [&](size_t line) { const auto r = int64_t(line); for (int64_t c = 0; c < out.columns; ++c) {
        const int64_t row = centreRow - rowRadius + r, column = centreColumn - columnRadius + c;
        if (!everywhere && !valid[row*columns + column]) { ++rejected[line][3]; continue; }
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
        // Beyond where the sheet is taken to be the height lines may cross: no point there.
        if (!(turned(patch(*this, double(column), double(row)), slab[2]) > 0)) {
            if (valid[row*columns + column]) throw std::runtime_error("the height lines of the winding slab cross where the sheet is read");
            ++rejected[line][1]; continue;
        }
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
    sheet.rows = start.rows; sheet.columns = start.columns;
    sheet.xyz = continued(closed(start));
    sheet.normal.assign(sheet.xyz.size(), 0.);
    const int64_t rows = sheet.rows, m = sheet.columns, centre = (rows - 1) / 2 * m + (m - 1) / 2;
    // Where on it each point lies, in start cells. The points move toward where their eight neighbours want them,
    // `step` (the diagonal ones its root-two-fold) away, the centre one stays: first every eighth point with
    // eight times the distances, then the points between those, down to all of them.
    std::vector<double> column(size_t(rows * m)), row(column.size());
    for (int64_t i = 0; i < rows * m; ++i) { column[i] = double(i % m); row[i] = double(i / m); }
    std::vector<Patch> at(column.size());
    int64_t stride = 1;
    while (stride < 8 && (rows - 1) % (4 * stride) == 0 && (m - 1) % (4 * stride) == 0 && (std::min(rows, m) - 1) / (2 * stride) >= 4) stride *= 2;
    for (; stride >= 1; stride /= 2) {
        for (int64_t r = 0; r < rows; r += stride) for (int64_t c = 0; c < m; c += stride) at[r*m + c] = patch(sheet, column[r*m + c], row[r*m + c]);
        // Half the way at a time and no farther than a quarter of the distance between the points: where the
        // sheet is continued beyond its placed points its two directions can be nearly one.
        const double far = .25 * double(stride);
        for (int64_t iteration = 0; iteration < 200; ++iteration) {
            double most = 0;
            for (int64_t r0 = 0; r0 < rows; r0 += stride) for (int64_t c0 = 0; c0 < m; c0 += stride) {
                const int64_t i = r0*m + c0;
                if (i == centre) continue;
                Point move{0, 0, 0};
                int near = 0;
                for (int dr = -1; dr <= 1; ++dr) for (int dc = -1; dc <= 1; ++dc) {
                    const int64_t r = r0 + dr*stride, c = c0 + dc*stride;
                    if ((!dr && !dc) || r < 0 || c < 0 || r >= rows || c >= m) continue;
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
                column[i] = std::clamp(column[i] + dc, -2., double(m + 1)); row[i] = std::clamp(row[i] + dr, -2., double(rows + 1));
                at[i] = patch(sheet, column[i], row[i]);
                most = std::max({most, std::abs(dc), std::abs(dr)});
            }
            // To a hundredth of a start cell.
            if (most < 1e-2) break;
        }
        // The points between these: midway.
        const int64_t half = stride / 2;
        if (!half) break;
        for (int64_t r = 0; r < rows; r += half) for (int64_t c = 0; c < m; c += half) {
            if (r % stride == 0 && c % stride == 0) continue;
            double sumColumn = 0, sumRow = 0; int near = 0;
            for (const int64_t r1 : {r - r % stride, r - r % stride + (r % stride ? stride : 0)}) for (const int64_t c1 : {c - c % stride, c - c % stride + (c % stride ? stride : 0)}) {
                sumColumn += column[r1*m + c1]; sumRow += row[r1*m + c1]; ++near;
            }
            column[r*m + c] = sumColumn / near; row[r*m + c] = sumRow / near;
        }
    }
    WindingSurface out;
    out.rows = rows; out.columns = m;
    out.xyz.resize(sheet.xyz.size());
    out.valid.assign(size_t(rows * m), 1);
    for (int64_t i = 0; i < rows * m; ++i) { const Point p = patch(sheet, column[i], row[i]).at; std::copy(p.begin(), p.end(), out.xyz.begin() + 3*i); }
    return out;
}

WindingSurface cylinderSection(std::span<const double> xyz, const std::function<std::array<double,2>(const Point&)>& relative,
                               const Point& seed, double step, int64_t rowRadius, int64_t columnRadius)
{
    const size_t count = xyz.size() / 3;
    if (count < 3 || !(step > 0) || rowRadius < 1 || columnRadius < 1) throw std::invalid_argument("a cylinder section needs three points, a step and its radii");
    // The circle around the axis nearest the points: its radius is their mean distance from the axis. (A circle with
    // a centre of its own comes out too small where the sheet is rough against the arc it spans.)
    double around = 0;
    for (size_t i = 0; i < count; ++i) { const auto from = relative(pointAt(xyz, i)); around += std::hypot(from[0], from[1]) / double(count); }
    if (!(around > 0)) throw std::invalid_argument("the points of the sheet lie on the scroll axis");
    if (!(double(columnRadius) * step < std::numbers::pi * around)) throw std::invalid_argument("the cylinder section is longer than a turn");
    const auto seedFrom = relative(seed);
    const double angle = std::atan2(seedFrom[1], seedFrom[0]);
    WindingSurface out;
    out.rows = 2*rowRadius + 1; out.columns = 2*columnRadius + 1;
    out.xyz.resize(size_t(out.rows * out.columns * 3));
    out.valid.assign(size_t(out.rows * out.columns), 1);
    for (int64_t r = 0; r < out.rows; ++r) {
        const double z = seed[2] + double(r - rowRadius) * step;
        const auto axis = relative(Point{0, 0, z});  // minus the axis' X and Y at z
        for (int64_t c = 0; c < out.columns; ++c) {
            const double turn = angle + double(c - columnRadius) * step / around;
            const Point at{around * std::cos(turn) - axis[0], around * std::sin(turn) - axis[1], z};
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
    // The start surface with its height directions, and the base laid through it.
    WindingSlab rough;
    rough.rows = start.rows; rough.columns = start.columns;
    rough.xyz = continued(closed(start));
    setNormals(rough, std::max<int64_t>(1, int64_t(std::ceil(2 * options.spacing / (slab.cell * double(slab.refine))))), slab.workers);
    setBase(rough, out.coarse, out);

    // The height lines must not cross within the slab: over where the sheet is and a few nodes around, as far as
    // the slab is thick or its samples reach. Where they did, the samples are placed again.
    const double reach = options.maskRadius + options.cell;
    std::vector<double> at(3 * (count + bounds));
    std::vector<uint8_t> over(count + bounds, 0);
    const int64_t sides[2] = {out.columns, out.rows};
    const auto nodeOf = [&](size_t i, int a) { return std::clamp<int64_t>(std::llround(at[3*i + a] / slab.cell), 0, sides[a] - 1); };
    const auto kept = [&](size_t i) { return over[i] && out.valid[nodeOf(i, 1)*out.columns + nodeOf(i, 0)] && !(slab.thick > 0 && std::abs(at[3*i + 2]) > slab.thick); };
    for (int pass = 0;; ++pass) {
        // The samples and bounds in slab coordinates; those not over the base are left out.
        // Placed again, a sample is looked for from where it was.
        each(count + bounds, slab.workers, [&](size_t i) {
            const Point p = i < count ? pointAt(xyz, i) : pointAt(boundXyz, i - count);
            double column = at[3*i] / slab.cell, row = at[3*i + 1] / slab.cell, height = 0;
            if (!(pass && over[i] && foot(out, p, column, row, height))) {
                nearest(out, p, column, row);
                over[i] = foot(out, p, column, row, height);
            }
            at[3*i] = column * slab.cell; at[3*i + 1] = row * slab.cell; at[3*i + 2] = height;
        });
        // Where the sheet is: between its own samples along a row or a column of the base, and in what those nodes enclose.
        std::fill(out.valid.begin(), out.valid.end(), uint8_t(0));
        std::vector<int64_t> first[2], last[2];
        // [0]: per row, its columns; [1]: per column, its rows.
        for (int a = 0; a < 2; ++a) { first[a].assign(size_t(sides[1 - a]), sides[a]); last[a].assign(size_t(sides[1 - a]), -1); }
        for (size_t i = 0; i < count; ++i) {
            if (!over[i] || value[i] != 0) continue;
            // Along the row nodeOf(i, 1) the sample is at column nodeOf(i, 0), and the other way round.
            for (int a = 0; a < 2; ++a) { auto& low = first[a][nodeOf(i, 1 - a)]; auto& high = last[a][nodeOf(i, 1 - a)]; low = std::min(low, nodeOf(i, a)); high = std::max(high, nodeOf(i, a)); }
        }
        for (int64_t r = 0; r < out.rows; ++r) for (int64_t c = 0; c < out.columns; ++c)
            out.valid[r*out.columns + c] = (c >= first[0][r] && c <= last[0][r]) || (r >= first[1][c] && r <= last[1][c]);
        fillEnclosed(out.valid.data(), out.rows, out.columns, out.columns, 1);
        double low = -slab.thick, high = slab.thick;
        if (!(slab.thick > 0)) {
            low = std::numeric_limits<double>::infinity(); high = -low;
            for (size_t i = 0; i < count + bounds; ++i) if (kept(i)) { low = std::min(low, at[3*i + 2]); high = std::max(high, at[3*i + 2]); }
        }
        auto within = out.valid;
        for (int grown = 0; grown < 4; ++grown) {
            const auto before = within;
            for (int64_t r = 0; r < out.rows; ++r) for (int64_t c = 0; c < out.columns; ++c)
                within[r*out.columns + c] = before[r*out.columns + c] || (c > 0 && before[r*out.columns + c - 1]) || (c + 1 < out.columns && before[r*out.columns + c + 1]) ||
                                            (r > 0 && before[(r-1)*out.columns + c]) || (r + 1 < out.rows && before[(r+1)*out.columns + c]);
        }
        // First between the nodes of the start surface, which the base follows, then what is left on the base.
        bool changed = false;
        if (out.coarse > 1) {
            std::vector<uint8_t> roughWithin(size_t(rough.rows * rough.columns), 0);
            for (int64_t r = 0; r < out.rows; ++r) for (int64_t c = 0; c < out.columns; ++c) {
                if (!within[r*out.columns + c]) continue;
                for (const int64_t r1 : {r / out.coarse, (r + out.coarse - 1) / out.coarse}) for (const int64_t c1 : {c / out.coarse, (c + out.coarse - 1) / out.coarse}) roughWithin[r1*rough.columns + c1] = 1;
            }
            if (untangle(rough, roughWithin, low - options.cell, high + options.cell, slab.workers)) { setBase(rough, out.coarse, out); changed = true; }
        }
        changed = untangle(out, within, low - options.cell, high + options.cell, slab.workers) || changed;
        if (!changed) break;
        if (pass == 8) throw std::runtime_error("the height lines of the winding slab keep crossing as its samples are placed again");
    }

    // The slab: over those nodes, as thick as asked or as the samples over them reach. Its samples.
    std::vector<double> slabXyz, slabValue, slabWeight, slabBoundXyz, slabLow, slabHigh, slabBoundWeight, normalXyz, normal, normalWeight;
    double lowest = std::numeric_limits<double>::infinity(), highest = -lowest;
    for (size_t i = 0; i < count + bounds; ++i) {
        if (!kept(i)) { ++out.outside; continue; }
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
    columned.columns = {out.valid, out.rows, out.columns, slab.cell, lowest, highest};
    out.field = solveWindingField(slabXyz, slabValue, slabWeight, slabBoundXyz, slabLow, slabHigh, slabBoundWeight, normalXyz, normal, normalWeight,
                                  Point{0, 0, lowest - reach}, Point{double(out.columns - 1) * slab.cell, double(out.rows - 1) * slab.cell, highest + reach}, columned);
    return out;
}

}
