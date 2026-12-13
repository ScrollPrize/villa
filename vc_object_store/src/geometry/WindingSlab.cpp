#include "vc_object_store/geometry/WindingSlab.hpp"
#include "vc_object_store/ParallelFor.hpp"
#include "geometry/Enclosed.hpp"
#include "geometry/PointOps.hpp"
#include "geometry/WindingSurfaceFitKernels.hpp"
#ifdef VC_OBJECT_STORE_HAS_CUDA
#include "geometry/WindingFieldCuda.hpp"
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>

namespace vc::geometry {
namespace {

Point node(const std::vector<double>& xyz, int64_t columns, int64_t row, int64_t column) { return pointAt(xyz, size_t(row * columns + column)); }

Point point(const double* p) { return {p[0], p[1], p[2]}; }

// A grid of points between its nodes, bilinear; beyond the border the border cell continued.
struct Patch { Point at, alongColumn, alongRow; };
Patch patch(const double* xyz, int64_t rows, int64_t columns, double column, double row)
{
    const int64_t c = std::clamp<int64_t>(int64_t(std::floor(column)), 0, columns - 2), r = std::clamp<int64_t>(int64_t(std::floor(row)), 0, rows - 2);
    const double fc = column - double(c), fr = row - double(r);
    const double* at = xyz + 3*(r*columns + c);
    const Point p00 = point(at), p01 = point(at + 3), p10 = point(at + 3*columns), p11 = point(at + 3*columns + 3);
    Patch out;
    for (size_t a = 0; a < 3; ++a) {
        out.at[a] = (1-fr) * ((1-fc)*p00[a] + fc*p01[a]) + fr * ((1-fc)*p10[a] + fc*p11[a]);
        out.alongColumn[a] = (1-fr) * (p01[a] - p00[a]) + fr * (p11[a] - p10[a]);
        out.alongRow[a] = (1-fc) * (p10[a] - p00[a]) + fc * (p11[a] - p01[a]);
    }
    return out;
}

// The slab at (column, row, height), linear between its layers: the point there, and how it moves per node along
// the column and the row and per voxel of height. Beyond the outermost layers the outermost ones continued.
struct Spot { Point at, alongColumn, alongRow, up; };
int64_t layerBelow(const WindingSlab& s, double height) { return std::clamp<int64_t>(int64_t(std::floor(height / s.rise + double(s.half))), 0, s.layers - 2); }
Spot spot(const WindingSlab& s, double column, double row, double height)
{
    const int64_t k = layerBelow(s, height);
    const double f = height / s.rise + double(s.half) - double(k);
    const size_t sheet = size_t(s.rows * s.columns * 3);
    const Patch under = patch(s.stack.data() + size_t(k) * sheet, s.rows, s.columns, column, row), over = patch(s.stack.data() + size_t(k + 1) * sheet, s.rows, s.columns, column, row);
    Spot out;
    for (size_t a = 0; a < 3; ++a) {
        out.at[a] = (1-f) * under.at[a] + f * over.at[a];
        out.alongColumn[a] = (1-f) * under.alongColumn[a] + f * over.alongColumn[a];
        out.alongRow[a] = (1-f) * under.alongRow[a] + f * over.alongRow[a];
        out.up[a] = (over.at[a] - under.at[a]) / s.rise;
    }
    return out;
}

// How the slab's three axes are turned there: positive where its coordinates are in the order of the volume's.
double turned(const Spot& q) { return dot(q.alongColumn, cross(q.alongRow, q.up)); }

// Whether the slab's cell there is one the layers could not be kept apart in.
bool isTorn(const WindingSlab& s, double column, double row, double height)
{
    const int64_t c = std::clamp<int64_t>(int64_t(std::floor(column)), 0, s.columns - 2), r = std::clamp<int64_t>(int64_t(std::floor(row)), 0, s.rows - 2);
    return s.torn[size_t((layerBelow(s, height) * (s.rows - 1) + r) * (s.columns - 1) + c)];
}

// The node of the coarsest level of the base nearest to p, and its squared distance.
double nearest(const WindingSlab& s, const Point& p, double& column, double& row)
{
    double best = std::numeric_limits<double>::infinity();
    for (int64_t r = 0; r < s.rows; r += s.coarse) for (int64_t c = 0; c < s.columns; c += s.coarse) {
        const Point d = minus(p, node(s.xyz, s.columns, r, c));
        const double squared = dot(d, d);
        if (squared < best) { best = squared; column = double(c); row = double(r); }
    }
    return best;
}

// The slab coordinates of p, from the start (column, row, height); false when it is not in the slab.
bool foot(const WindingSlab& s, const Point& p, double& column, double& row, double& height)
{
    const double top = double(s.half) * s.rise;
    bool found = false;
    for (int iteration = 0; iteration < 100 && !found; ++iteration) {
        const auto q = spot(s, column, row, height);
        const Point& a = q.alongColumn; const Point& b = q.alongRow; const Point& d = q.up;
        const Point rest = minus(p, q.at);
        const double det = turned(q);
        if (!(std::abs(det) > 1e-12)) return false;
        const double da = dot(rest, cross(b, d)) / det, db = dot(a, cross(rest, d)) / det, dh = dot(a, cross(b, rest)) / det;
        // No farther than a start cell per step: beyond that the slab is another.
        const double most = std::max({1., std::abs(da) / double(s.coarse), std::abs(db) / double(s.coarse), std::abs(dh) / (s.rise * double(s.coarse))});
        column = std::clamp(column + da / most, -1., double(s.columns)); row = std::clamp(row + db / most, -1., double(s.rows));
        height = std::clamp(height + dh / most, -top - s.rise, top + s.rise);
        found = std::abs(da) < 1e-4 && std::abs(db) < 1e-4 && std::abs(dh) < 1e-4 * s.cell;
    }
    if (!found || !(column >= 0 && row >= 0 && column <= double(s.columns - 1) && row <= double(s.rows - 1) && std::abs(height) <= top)) return false;
    return turned(spot(s, column, row, height)) > 0 && !isTorn(s, column, row, height);
}

// work(i) for the i below `count`, on the workers when they are many.
template<class F> void each(size_t count, size_t workers, const F& work)
{
    const size_t grain = 1024, blocks = (count + grain - 1) / grain;
    objects::parallelFor(blocks, blocks < 8 ? 1 : workers, [&](size_t block) { for (size_t i = block*grain; i < std::min(count, (block + 1)*grain); ++i) work(i); });
}

// The layers of the slab, `half` to either side of the base and `rise` apart: each is the one before moved along
// its own normals, taken over `span` nodes to either side. Where that leaves less than `kept` of a base cell
// between two layers and less than of the cell before (the normals run together on the inside of a bend), the directions of the step there are made
// alike, the farther around the longer a cell stays so: lines that run alike do not cross, and the layer keeps the
// shape of the one before there. Cells left with less than `spent` of a base cell are `torn`: no place of the
// volume is taken to be there.
void grow(WindingSlab& s, int64_t span, size_t workers)
{
    const double kept = .25, spent = .05;
    const int64_t rows = s.rows, columns = s.columns, across = columns - 1, count = rows * columns;
    const size_t sheet = size_t(count * 3);
    s.layers = 2 * s.half + 1;
    s.stack.assign(size_t(s.layers) * sheet, 0.);
    std::copy(s.xyz.begin(), s.xyz.end(), s.stack.begin() + size_t(s.half) * sheet);
    s.torn.assign(size_t((s.layers - 1) * (rows - 1) * across), 0);
    std::vector<uint8_t> loose(size_t(count), 0), tight(size_t((rows - 1) * across), 0), listed(tight.size(), 0);
    std::vector<int> age(tight.size(), 0);
    std::vector<int64_t> cells, nodes;
    std::vector<double> directions(sheet), turnedTo;
    for (const int side : {1, -1}) for (int64_t step = 1; step <= s.half; ++step) {
        const int64_t from = s.half + side * (step - 1), to = from + side;
        const double* before = s.stack.data() + size_t(from) * sheet;
        double* now = s.stack.data() + size_t(to) * sheet;
        each(size_t(count), workers, [&](size_t i) {
            const int64_t r = int64_t(i) / columns, c = int64_t(i) % columns;
            const Point alongColumn = minus(point(before + 3*(r*columns + std::min(c + span, columns - 1))), point(before + 3*(r*columns + std::max<int64_t>(c - span, 0))));
            const Point alongRow = minus(point(before + 3*(std::min(r + span, rows - 1)*columns + c)), point(before + 3*(std::max<int64_t>(r - span, 0)*columns + c)));
            Point normal = cross(alongColumn, alongRow);
            if (!normalize(normal)) normal = {0, 0, 0};
            for (size_t a = 0; a < 3; ++a) { now[3*i + a] = before[3*i + a] + double(side) * s.rise * normal[a]; directions[3*i + a] = normal[a]; }
        });
        // The cells to look at: all at first, then those with a node that moved.
        cells.resize(size_t((rows - 1) * across));
        for (size_t i = 0; i < cells.size(); ++i) cells[i] = int64_t(i);
        std::fill(age.begin(), age.end(), 0);
        const double least = kept * s.cell * s.cell * s.rise;
        for (int round = 0;; ++round) {
            each(cells.size(), workers, [&](size_t i) {
                const int64_t r = cells[i] / across, c = cells[i] % across;
                // The least of the cell between the layers seen from its corners, and its least area in the layer
                // before and in the new one.
                double smallest = std::numeric_limits<double>::infinity(), area[2] = {smallest, smallest};
                for (int which = 0; which < 2; ++which) for (int fr = 0; fr < 2; ++fr) for (int fc = 0; fc < 2; ++fc) {
                    const double* layer = which ? now : before;
                    const auto at = [&](int64_t r1, int64_t c1) { return point(layer + 3*(r1*columns + c1)); };
                    const Point a = minus(at(r + fr, c + 1), at(r + fr, c)), b = minus(at(r + 1, c + fc), at(r, c + fc));
                    const int64_t corner = (r + fr)*columns + c + fc;
                    Point up = minus(point(now + 3*corner), point(before + 3*corner));
                    for (auto& v : up) v *= double(side);
                    const Point flat = cross(a, b);
                    const double left = dot(flat, up);
                    smallest = left < smallest ? left : !(left == left) ? -1. : smallest;
                    area[which] = std::min(area[which], std::sqrt(dot(flat, flat)));
                }
                tight[cells[i]] = uint8_t((smallest < least && area[1] < .99 * area[0] ? 1 : 0) | (smallest >= spent / kept * least ? 0 : 2));
            });
            int64_t crossing = 0;
            nodes.clear();
            const bool last = round == 100;
            for (const auto cell : cells) {
                if (!(tight[cell] & 1)) { age[cell] = 0; continue; }
                ++crossing;
                if (last) continue;
                const int64_t r = cell / across, c = cell % across, around = age[cell]++;
                for (int64_t r1 = std::max<int64_t>(r - around, 0); r1 <= std::min(r + 1 + around, rows - 1); ++r1)
                    for (int64_t c1 = std::max<int64_t>(c - around, 0); c1 <= std::min(c + 1 + around, columns - 1); ++c1)
                        if (!loose[r1*columns + c1]) { loose[r1*columns + c1] = 1; nodes.push_back(r1*columns + c1); }
            }
            if (!crossing || last) break;
            turnedTo.resize(3 * nodes.size());
            for (int sweep = 0; sweep < 4; ++sweep) {
                each(nodes.size(), workers, [&](size_t i) {
                    const int64_t r = nodes[i] / columns, c = nodes[i] % columns;
                    Point mean{0, 0, 0};
                    for (int64_t r1 = std::max<int64_t>(r - 1, 0); r1 <= std::min(r + 1, rows - 1); ++r1)
                        for (int64_t c1 = std::max<int64_t>(c - 1, 0); c1 <= std::min(c + 1, columns - 1); ++c1) mean = axpy(mean, 1., point(directions.data() + 3*(r1*columns + c1)));
                    if (!normalize(mean)) mean = point(directions.data() + 3*nodes[i]);
                    std::copy(mean.begin(), mean.end(), turnedTo.begin() + 3*i);
                });
                for (size_t i = 0; i < nodes.size(); ++i) std::copy(turnedTo.begin() + 3*i, turnedTo.begin() + 3*i + 3, directions.begin() + 3*nodes[i]);
            }
            for (const auto n : nodes) for (size_t a = 0; a < 3; ++a) now[3*n + a] = before[3*n + a] + double(side) * s.rise * directions[3*n + a];
            for (const auto cell : cells) listed[cell] = 0;
            cells.clear();
            for (const auto n : nodes) {
                loose[n] = 0;
                const int64_t r = n / columns, c = n % columns;
                for (int64_t r1 = std::max<int64_t>(r - 1, 0); r1 <= std::min(r, rows - 2); ++r1) for (int64_t c1 = std::max<int64_t>(c - 1, 0); c1 <= std::min(c, columns - 2); ++c1)
                    if (!listed[r1*across + c1]) { listed[r1*across + c1] = 1; cells.push_back(r1*across + c1); }
            }
        }
        for (const auto cell : cells) listed[cell] = 0;
        for (int64_t cell = 0; cell < (rows - 1) * across; ++cell) s.torn[size_t(std::min(from, to) * (rows - 1) * across + cell)] = (tight[cell] & 2) != 0;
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

// The base from the start surface: `factor` nodes per start cell on the smooth (Catmull-Rom) surface through
// its points.
void setBase(const WindingSurface& start, int64_t factor, WindingSlab& s)
{
    const int64_t rows = start.rows, m = start.columns;
    const auto xyz = continued(start);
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
    s.valid.assign(size_t(s.rows * s.columns), 0);
    for (int64_t row = 0; row < s.rows; ++row) for (int64_t column = 0; column < s.columns; ++column) {
        const int64_t r = std::min(row / factor, rows - 2), c = std::min(column / factor, m - 2);
        const auto wr = weights(double(row - r*factor) / double(factor)), wc = weights(double(column - c*factor) / double(factor));
        Point at{0, 0, 0};
        for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) at = axpy(at, wr[i] * wc[j], point(r - 1 + i, c - 1 + j));
        std::copy(at.begin(), at.end(), s.xyz.begin() + 3*(row*s.columns + column));
        s.valid[row*s.columns + column] = start.valid[r*m + c] && start.valid[r*m + c + 1] && start.valid[(r+1)*m + c] && start.valid[(r+1)*m + c + 1];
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

Point WindingSlab::place(const Point& slab) const { return spot(*this, slab[0] / cell, slab[1] / cell, slab[2]).at; }

bool WindingSlab::sample(const Point& p, double& value, Point& gradient) const
{
    Point slab, rise;
    if (!locate(p, slab) || !field.sample(slab, value, rise)) return false;
    // The gradient in level-0 voxels: the slab's axes at p are a, b and d there.
    const auto q = spot(*this, slab[0] / cell, slab[1] / cell, slab[2]);
    Point a = q.alongColumn, b = q.alongRow;
    for (auto& v : a) v /= cell;
    for (auto& v : b) v /= cell;
    const Point d = q.up;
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
        // Beyond where the sheet is taken to be the slab may be torn: no point there.
        const auto q = spot(*this, double(column), double(row), slab[2]);
        if (!(turned(q) > 0) || isTorn(*this, double(column), double(row), slab[2])) {
            if (valid[row*columns + column])
                throw std::runtime_error("the winding slab is torn where the sheet is read: row " + std::to_string(row) + ", column " + std::to_string(column) +
                                         " of " + std::to_string(rows) + " x " + std::to_string(columns) + ", height " + std::to_string(slab[2]));
            ++rejected[line][1]; continue;
        }
        const Point& at = q.at;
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

WindingSurface evenWindingSurface(const WindingSurface& start, double step, size_t workers, const WindingField* field, double level, double spacing, double pull,
                                  double bend, double fold, double reach, const WindingSurfaceCells& sizes, std::vector<uint8_t>* onSheet, int device,
                                  const std::vector<uint8_t>* held, WindingSurfaceFitReport* report, const std::vector<uint8_t>* slide)
{
    if (slide && slide->size() != start.valid.size()) throw std::invalid_argument("an even winding surface's sliding points are one per point");
    const auto evenStarted = std::chrono::steady_clock::now();
    if (held && held->size() != start.valid.size()) throw std::invalid_argument("an even winding surface's held points are one per point");
    const auto isHeld = [&](int64_t i) { return held && (*held)[size_t(i)]; };
    if (!(step > 0) || !workers) throw std::invalid_argument("an even winding surface needs a step and workers");
    if (field && (!(spacing > 0) || !(pull > 0) || !(bend >= 0) || !(fold >= 0) || !(reach >= 0) || !(sizes.shape > 0) || !(sizes.soft >= 0) || !(sizes.firm >= 0) || !(sizes.band >= 0))) throw std::invalid_argument("a winding surface fitted to a field needs the spacing and the weights");
    // The sheet between and beyond the start points.
    const auto sheet = continued(closed(start));
    const int64_t rows = start.rows, m = start.columns;
    // Where on it each point lies, in start cells. The grid's cells are made squares of side `step` as nearly as the
    // sheet lets them: the symmetric Dirichlet energy of a cell corner, of its two sides u and v in units of the step,
    // is |u|^2 + |v|^2 + (|u|^2 + |v|^2) / |u x v|^2 - 4, zero for a unit square corner and without bound where
    // the cell collapses. Each point in turn takes a step that lowers the energy of the cells around it, so the
    // grid neither turns nor drifts: first every eighth point with eight times the step, then the points between
    // those, down to all of them.
    std::vector<double> column(size_t(rows * m)), row(column.size());
    for (int64_t i = 0; i < rows * m; ++i) { column[i] = double(i % m); row[i] = double(i / m); }
    std::vector<Point> at(column.size());
    // The energy of the cells of `stride` points and side `side` around the point (r0, c0) with that point at `here`.
    const auto cells = [&](int64_t stride, double side, int64_t r0, int64_t c0, const Point& here) {
        double total = 0;
        for (int64_t r = r0 - stride; r <= r0; r += stride) for (int64_t c = c0 - stride; c <= c0; c += stride) {
            if (r < 0 || c < 0 || r + stride >= rows || c + stride >= m) continue;
            Point q[2][2];
            for (int j = 0; j < 2; ++j) for (int i = 0; i < 2; ++i) q[j][i] = r + j*stride == r0 && c + i*stride == c0 ? here : at[(r + j*stride)*m + c + i*stride];
            for (int j = 0; j < 2; ++j) for (int i = 0; i < 2; ++i) {
                Point u = minus(q[j][1 - i], q[j][i]), v = minus(q[1 - j][i], q[j][i]);
                const double a = dot(u, u) / (side * side), b = dot(u, v) / (side * side), d = dot(v, v) / (side * side);
                total += a + d + (a + d) / std::max(a * d - b * b, 1e-12) - 4;
            }
        }
        return total;
    };
    // With a field the points only move in space, from where they are.
    int64_t stride = field ? 0 : 1;
    while (stride && stride < 8 && (rows - 1) % (4 * stride) == 0 && (m - 1) % (4 * stride) == 0 && (std::min(rows, m) - 1) / (2 * stride) >= 4) stride *= 2;
    for (; stride >= 1; stride /= 2) {
        for (int64_t r = 0; r < rows; r += stride) for (int64_t c = 0; c < m; c += stride) at[r*m + c] = patch(sheet.data(), rows, m, column[r*m + c], row[r*m + c]).at;
        const double side = step * double(stride);
        const auto around = [&](int64_t r0, int64_t c0, const Point& here) { return cells(stride, side, r0, c0, here); };
        std::vector<int64_t> coloured[4];
        for (int64_t r = 0; r < rows; r += stride) for (int64_t c = 0; c < m; c += stride) coloured[(r / stride & 1) * 2 + (c / stride & 1)].push_back(r*m + c);
        std::vector<double> moved(column.size(), 0.);
        for (int64_t sweep = 0; sweep < 300; ++sweep) {
            // The points of one colour share no cell.
            for (const auto& colour : coloured) each(colour.size(), workers, [&](size_t k) {
                const int64_t i = colour[k], r0 = i / m, c0 = i % m;
                moved[i] = 0;
                if (isHeld(i)) return;
                const auto here = patch(sheet.data(), rows, m, column[i], row[i]);
                const double now = around(r0, c0, here.at);
                // The slope of the energy along the sheet's two directions there, and a step against it in start cells.
                const double tiny = 1e-4 * side;
                const Point& a = here.alongColumn; const Point& b = here.alongRow;
                const double aa = dot(a, a), ab = dot(a, b), bb = dot(b, b), det = aa*bb - ab*ab;
                if (!(det > 0)) return;
                const double la = std::sqrt(aa), lb = std::sqrt(bb);
                const double ga = (around(r0, c0, axpy(here.at, tiny / la, a)) - now) / tiny * la, gb = (around(r0, c0, axpy(here.at, tiny / lb, b)) - now) / tiny * lb;
                double dc = -side * side / 16 * (bb*ga - ab*gb) / det, dr = -side * side / 16 * (aa*gb - ab*ga) / det;
                // No farther than a quarter of the distance between the points, and only where the energy falls.
                const double far = .25 * double(stride), longest = std::max(std::abs(dc), std::abs(dr));
                if (longest > far) { dc *= far / longest; dr *= far / longest; }
                for (int halving = 0; halving < 12; ++halving, dc *= .5, dr *= .5) {
                    const double toColumn = std::clamp(column[i] + dc, -2., double(m + 1)), toRow = std::clamp(row[i] + dr, -2., double(rows + 1));
                    const Point there = patch(sheet.data(), rows, m, toColumn, toRow).at;
                    if (!(around(r0, c0, there) < now)) continue;
                    moved[i] = std::max(std::abs(toColumn - column[i]), std::abs(toRow - row[i]));
                    column[i] = toColumn; row[i] = toRow; at[i] = there;
                    break;
                }
            });
            // To a thousandth of the distance between the points.
            double most = 0;
            for (const auto& colour : coloured) for (const auto i : colour) most = std::max(most, moved[i]);
            if (most < 1e-3 * double(stride)) break;
        }
        // The points between these: midway.
        const int64_t half = stride / 2;
        if (!half) break;
        for (int64_t r = 0; r < rows; r += half) for (int64_t c = 0; c < m; c += half) {
            if ((r % stride == 0 && c % stride == 0) || isHeld(r*m + c)) continue;
            double sumColumn = 0, sumRow = 0; int near = 0;
            for (const int64_t r1 : {r - r % stride, r - r % stride + (r % stride ? stride : 0)}) for (const int64_t c1 : {c - c % stride, c - c % stride + (c % stride ? stride : 0)}) {
                sumColumn += column[r1*m + c1]; sumRow += row[r1*m + c1]; ++near;
            }
            column[r*m + c] = sumColumn / near; row[r*m + c] = sumRow / near;
        }
    }
    for (int64_t i = 0; i < rows * m; ++i) at[i] = patch(sheet.data(), rows, m, column[i], row[i]).at;
    WindingSurface out;
    out.rows = rows; out.columns = m;
    out.xyz.resize(sheet.size());
    out.valid.assign(size_t(rows * m), 1);
    if (report) report->evenSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - evenStarted).count();
    if (field) {
        // Evened, smooth and on the field's level set at once: geometry/WindingSurfaceFitKernels.hpp.
        const auto fitStarted = std::chrono::steady_clock::now();
        winding_field::SurfaceFitOutcome outcome;
        std::vector<double> xyz(3 * at.size());
        for (size_t i = 0; i < at.size(); ++i) std::copy(at[i].begin(), at[i].end(), xyz.begin() + 3*i);
        const auto nodes = winding_field::fieldNodes(*field);
        winding_field::SurfaceFit fit;
        fit.rows = rows; fit.columns = m; fit.step = step; fit.level = level; fit.spacing = spacing; fit.pull = pull; fit.bend = bend; fit.fold = fold; fit.reach = reach;
        fit.sizeShape = sizes.shape; fit.sizeSoft = sizes.soft; fit.sizeFirm = sizes.firm; fit.sizeBand = sizes.band; fit.stall = sizes.stall; fit.stretch = sizes.stretch; fit.pullLine = sizes.pullLine;
        fit.held = held ? held->data() : nullptr;
        fit.slide = slide ? slide->data() : nullptr;
        if (device >= 0) {
#ifdef VC_OBJECT_STORE_HAS_CUDA
            outcome = winding_field::fitSurfaceCuda(nodes, fit, xyz, device);
#else
            throw std::runtime_error("this build has no CUDA winding surface fit (VC_OBJECT_STORE_WITH_CUDA)");
#endif
        } else {
            winding_field::HostBackend host{workers};
            outcome = winding_field::fitSurface(host, nodes, fit, xyz);
        }
        if (report) {
            report->fitSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - fitStarted).count();
            report->steps = outcome.steps; report->iterations = outcome.iterations;
            report->whole = outcome.whole; report->shortened = outcome.shortened; report->scaled = outcome.scaled;
            report->downhill = outcome.downhill; report->missed = outcome.missed; report->limited = outcome.limited;
            report->passes = outcome.passes; report->regionSteps = outcome.regionSteps; report->regionTaken = outcome.regionTaken;
            report->stretched = outcome.stretched;
        }
        for (size_t i = 0; i < at.size(); ++i) std::copy(xyz.begin() + 3*i, xyz.begin() + 3*i + 3, at[i].begin());
        if (onSheet) {
            onSheet->assign(at.size(), 0);
            each(at.size(), workers, [&](size_t i) {
                double value; Point gradient;
                (*onSheet)[i] = field->sample(at[i], value, gradient) && std::abs(value - level) * spacing <= .5 * step;
            });
        }
    }
    for (int64_t i = 0; i < rows * m; ++i) std::copy(at[i].begin(), at[i].end(), out.xyz.begin() + 3*i);
    return out;
}

WindingSurface filledWindingSurface(WindingSurface s)
{
    const int64_t rows = s.rows, m = s.columns, count = rows * m;
    // Start: each unplaced point at the nearest placed one (along the grid).
    std::vector<int64_t> from(size_t(count), -1), queue;
    for (int64_t i = 0; i < count; ++i) if (s.valid[size_t(i)]) { from[size_t(i)] = i; queue.push_back(i); }
    if (queue.empty()) throw std::invalid_argument("a winding surface to fill has no placed point");
    for (size_t head = 0; head < queue.size(); ++head) {
        const int64_t i = queue[head], r = i / m, c = i % m;
        for (const int64_t j : {c > 0 ? i - 1 : -1, c + 1 < m ? i + 1 : -1, r > 0 ? i - m : -1, r + 1 < rows ? i + m : -1})
            if (j >= 0 && from[size_t(j)] < 0) { from[size_t(j)] = from[size_t(i)]; queue.push_back(j); }
    }
    std::vector<int64_t> open;
    for (int64_t i = 0; i < count; ++i) if (!s.valid[size_t(i)]) {
        open.push_back(i);
        for (int e = 0; e < 3; ++e) s.xyz[size_t(3*i + e)] = s.xyz[size_t(3*from[size_t(i)] + e)];
    }
    if (open.empty()) return s;
    // The typical side of a cell, for the tolerance.
    std::vector<double> sides;
    for (int64_t i = 0; i < count && sides.size() < 4096; ++i)
        if (i % m + 1 < m && s.valid[size_t(i)] && s.valid[size_t(i + 1)]) sides.push_back(norm(minus(node(s.xyz, m, i / m, i % m), node(s.xyz, m, i / m, i % m + 1))));
    std::nth_element(sides.begin(), sides.begin() + std::ptrdiff_t(sides.size() / 2), sides.end());
    const double side = sides.empty() ? 1. : std::max(1e-9, sides[sides.size() / 2]);
    // Gauss-Seidel, over-relaxed, on the least squared second differences: each point to the weighted mean of what the
    // second differences it is in want of it (the middle of two: their mean, weight 4; the end of two: their straight
    // continuation, weight 1).
    const double relax = 1.6;
    for (int sweep = 0; sweep < 100000; ++sweep) {
        double most = 0;
        for (const int64_t i : open) {
            const int64_t r = i / m, c = i % m;
            Point total{0, 0, 0};
            double weight = 0;
            const auto want = [&](int64_t dr, int64_t dc) {
                const auto in = [&](int64_t k) { return r + k*dr >= 0 && r + k*dr < rows && c + k*dc >= 0 && c + k*dc < m; };
                const auto at = [&](int64_t k) { return node(s.xyz, m, r + k*dr, c + k*dc); };
                if (in(-1) && in(1)) { total = axpy(total, 2., axpy(at(-1), 1., at(1))); weight += 4; }
                if (in(1) && in(2)) { total = axpy(total, 1., axpy(axpy(Point{0, 0, 0}, 2., at(1)), -1., at(2))); weight += 1; }
                if (in(-1) && in(-2)) { total = axpy(total, 1., axpy(axpy(Point{0, 0, 0}, 2., at(-1)), -1., at(-2))); weight += 1; }
            };
            want(1, 0); want(0, 1);
            if (!(weight > 0)) continue;
            for (int e = 0; e < 3; ++e) {
                double& x = s.xyz[size_t(3*i + e)];
                const double to = x + relax * (total[size_t(e)] / weight - x);
                most = std::max(most, std::abs(to - x));
                x = to;
            }
        }
        if (most < 1e-4 * side) break;
    }
    std::fill(s.valid.begin(), s.valid.end(), uint8_t(1));
    return s;
}

WindingSurface refineWindingSurface(const WindingSurface& start, int factor)
{
    if (factor < 1) throw std::invalid_argument("a winding surface is refined by a whole factor");
    WindingSlab fine;
    setBase(closed(start), factor, fine);
    WindingSurface out;
    out.rows = fine.rows; out.columns = fine.columns; out.xyz = std::move(fine.xyz); out.valid = std::move(fine.valid);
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
    const auto began = std::chrono::steady_clock::now();
    const auto tell = [&](const std::string& what) {
        if (options.progress) options.progress("winding slab " + std::to_string(std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count()) + " s: " + what);
    };
    WindingSlab out;
    out.cell = slab.cell; out.coarse = slab.refine; out.workers = slab.workers;
    setBase(closed(start), out.coarse, out);
    // The samples and bounds in slab coordinates; those not in the slab are left out. The slab is as thick as asked
    // or as its samples are far from the base, and a field cell more.
    std::vector<double> at(3 * (count + bounds));
    std::vector<uint8_t> over(count + bounds, 0);
    const auto sample = [&](size_t i) { return i < count ? pointAt(xyz, i) : pointAt(boundXyz, i - count); };
    std::vector<double> away(count + bounds);
    each(count + bounds, slab.workers, [&](size_t i) { away[i] = nearest(out, sample(i), at[3*i], at[3*i + 1]); });
    const double far = slab.thick > 0 ? slab.thick : std::sqrt(*std::max_element(away.begin(), away.end()));
    out.rise = slab.cell;
    out.half = int64_t(std::ceil((far + options.cell) / out.rise)) + 1;
    grow(out, std::max(out.coarse, int64_t(std::ceil(2 * options.spacing / slab.cell))), slab.workers);
    tell("slab grown, " + std::to_string(out.rows) + " x " + std::to_string(out.columns) + " nodes in " + std::to_string(out.layers) + " layers, " +
         std::to_string(std::count(out.torn.begin(), out.torn.end(), uint8_t(1))) + " cells torn");
    each(count + bounds, slab.workers, [&](size_t i) {
        double column = at[3*i], row = at[3*i + 1], height = 0;
        over[i] = foot(out, sample(i), column, row, height);
        at[3*i] = column * slab.cell; at[3*i + 1] = row * slab.cell; at[3*i + 2] = height;
    });
    tell("samples placed");
    const double reach = options.maskRadius + options.cell;
    const int64_t sides[2] = {out.columns, out.rows};
    const auto nodeOf = [&](size_t i, int a) { return std::clamp<int64_t>(std::llround(at[3*i + a] / slab.cell), 0, sides[a] - 1); };
    const auto kept = [&](size_t i) { return over[i] && out.valid[nodeOf(i, 1)*out.columns + nodeOf(i, 0)] && !(slab.thick > 0 && std::abs(at[3*i + 2]) > slab.thick); };
    {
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

namespace {
// A field of a part and the field it lies in (WindingField::under) as one field on the part's grid, at the places
// within `reach` cells of the surface's points: the part's own values, elsewhere the other field's between its nodes.
WindingField mergedField(const WindingField& part, const WindingSurface& surface, int64_t reach, size_t workers)
{
    WindingField out;
    out.origin = part.origin; out.cell = part.cell; out.shape = part.shape; out.blocks = part.blocks;
    const size_t blocks = size_t(part.blocks[0] * part.blocks[1] * part.blocks[2]);
    const int32_t none = int32_t(part.values.size()) - 1;
    std::vector<uint8_t> wanted(blocks, 0);
    for (size_t b = 0; b < blocks; ++b) wanted[b] = part.block[b] >= 0;
    for (size_t p = 0; p < surface.valid.size(); ++p) {
        if (!surface.valid[p]) continue;
        int64_t low[3], high[3];
        for (size_t a = 0; a < 3; ++a) {
            const double at = (surface.xyz[3 * p + a] - part.origin[a]) / part.cell;
            low[a] = std::clamp<int64_t>((int64_t(std::floor(at)) - reach) >> 3, 0, part.blocks[a] - 1);
            high[a] = std::clamp<int64_t>((int64_t(std::floor(at)) + reach + 1) >> 3, 0, part.blocks[a] - 1);
        }
        for (int64_t k = low[2]; k <= high[2]; ++k) for (int64_t j = low[1]; j <= high[1]; ++j) for (int64_t i = low[0]; i <= high[0]; ++i)
            wanted[size_t((k * part.blocks[1] + j) * part.blocks[0] + i)] = 1;
    }
    std::vector<size_t> listed;
    for (size_t b = 0; b < blocks; ++b) if (wanted[b]) listed.push_back(b);
    std::vector<double> at(listed.size() * 512, std::numeric_limits<double>::quiet_NaN());
    each(listed.size(), workers, [&](size_t n) {
        const int64_t b = int64_t(listed[n]), bi = b % part.blocks[0], bj = b / part.blocks[0] % part.blocks[1], bk = b / (part.blocks[0] * part.blocks[1]);
        for (int local = 0; local < 512; ++local) {
            const int64_t i = 8 * bi + (local & 7), j = 8 * bj + (local >> 3 & 7), k = 8 * bk + (local >> 6);
            if (i >= part.shape[0] || j >= part.shape[1] || k >= part.shape[2]) continue;
            if (part.block[size_t(b)] >= 0) if (const int32_t own = part.slot[size_t(part.block[size_t(b)]) * 512 + size_t(local)]; own != none) { at[n * 512 + size_t(local)] = part.values[size_t(own)]; continue; }
            double value; Point gradient;
            if (part.under && part.under->sample(Point{part.origin[0] + part.cell * double(i), part.origin[1] + part.cell * double(j), part.origin[2] + part.cell * double(k)}, value, gradient))
                at[n * 512 + size_t(local)] = value;
        }
    });
    out.block.assign(blocks, -1);
    for (size_t n = 0; n < listed.size(); ++n) {
        const double* values = at.data() + n * 512;
        if (std::all_of(values, values + 512, [](double v) { return std::isnan(v); })) continue;
        out.block[listed[n]] = int32_t(out.slot.size() / 512);
        out.slot.resize(out.slot.size() + 512, -1);
        for (int local = 0; local < 512; ++local) {
            if (std::isnan(values[local])) continue;
            out.slot[out.slot.size() - 512 + size_t(local)] = int32_t(out.values.size());
            out.values.push_back(values[local]);
        }
    }
    for (auto& slot : out.slot) if (slot < 0) slot = int32_t(out.values.size());
    out.values.push_back(0.);
    return out;
}
}

WindingSurface solveWindingBand(std::span<const double> xyz, std::span<const double> value, std::span<const double> weight,
                                std::span<const double> boundXyz, std::span<const double> boundLow, std::span<const double> boundHigh,
                                std::span<const double> boundWeight, std::span<const double> normalXyz, std::span<const double> normal,
                                std::span<const double> normalWeight, const Point& low, const Point& high, const WindingSurface& start,
                                const WindingSurface* first, const WindingField* initial, double step, const WindingFieldOptions& fieldOptions,
                                const WindingBandOptions& band, const WindingBandHooks& hooks, WindingField* fieldOut)
{
    if (band.stages < 1) throw std::invalid_argument("a winding band needs at least one stage");
    WindingSurface reference = start;
    WindingField field;
    std::vector<uint8_t> onSheet, held;
    const size_t workers = std::max<size_t>(1, fieldOptions.workers);
    for (int stage = band.stages - 1; stage >= 0; --stage) {
        const bool firstStage = stage == band.stages - 1;
        auto options = fieldOptions;
        options.cell = fieldOptions.cell * double(1 << stage);
        options.levels = band.levels;
        options.bendChange = options.cell >= band.bendChangeCell ? band.bendChange : 0; options.pocketReach = band.pocketReach;
        options.twist = band.twist;
        options.twistFree = band.twistFree;
        options.twistLesser = band.twistLesser;
        options.movingGuide = band.movingGuide;
        options.tolerance = band.tolerance;
        options.start = firstStage && first ? first : &reference;
        if (firstStage && band.firstBand > 0) { options.band = band.firstBand; options.bandUnder = band.firstBandUnder; }
        else options.bandCells = band.cells;
        auto cells = band.surface;
        if (options.cell <= band.fitStallCell) cells.stall = band.fitStall;
        const auto solveStarted = std::chrono::steady_clock::now();
        auto before = std::move(field);
        options.before = firstStage ? initial : &before;
        if (!firstStage && band.levelBand) options.around = &before;
        options.joint = !firstStage && band.joint;
        // A tiled stage: the tiles (of the grid as the stage before left it) with a point off the sheet, and the
        // field around those alone.
        const bool tiled = !firstStage && band.tileCell > 0 && options.cell <= band.tileCell && onSheet.size() == reference.valid.size();
        int64_t tileSide = 0, tileRows = 0, tileColumns = 0;
        std::vector<uint8_t> tileActive;
        WindingSurface tiledStart;
        if (tiled) {
            tileSide = std::max<int64_t>(1, std::llround(band.tile / (step * double(1 << stage))));
            tileRows = (reference.rows + tileSide - 1) / tileSide; tileColumns = (reference.columns + tileSide - 1) / tileSide;
            tileActive.assign(size_t(tileRows * tileColumns), 0);
            for (int64_t i = 0; i < reference.rows * reference.columns; ++i)
                if (!onSheet[size_t(i)]) tileActive[size_t(i / reference.columns / tileSide * tileColumns + i % reference.columns / tileSide)] = 1;
            if (fieldOptions.progress) fieldOptions.progress("winding band: " + std::to_string(std::count(tileActive.begin(), tileActive.end(), uint8_t(1))) + " of " + std::to_string(tileActive.size()) +
                                                             " tiles off the sheet before the " + std::to_string(int64_t(options.cell)) + "-voxel stage");
            // The start sheet: those tiles' points and one more around (a placed point has its four neighbours).
            tiledStart = reference;
            for (int64_t r = 0; r < reference.rows; ++r) for (int64_t c = 0; c < reference.columns; ++c) {
                bool active = false;
                for (int64_t r1 = std::max<int64_t>(0, r - 1); r1 <= std::min(reference.rows - 1, r + 1); ++r1) for (int64_t c1 = std::max<int64_t>(0, c - 1); c1 <= std::min(reference.columns - 1, c + 1); ++c1)
                    active = active || tileActive[size_t(r1 / tileSide * tileColumns + c1 / tileSide)];
                tiledStart.valid[size_t(r * reference.columns + c)] = reference.valid[size_t(r * reference.columns + c)] && active;
            }
            options.start = &tiledStart;
            options.aroundReach = (band.cells + 4) * options.cell;
        }
        const bool idle = tiled && std::none_of(tileActive.begin(), tileActive.end(), [](uint8_t a) { return a != 0; });
        if (idle) field = std::move(before);
        else {
            field = solveWindingField(xyz, value, weight, boundXyz, boundLow, boundHigh, boundWeight, normalXyz, normal, normalWeight, low, high, options);
            if (tiled) field.under = std::make_shared<WindingField>(std::move(before));
        }
        WindingBandStage info;
        info.stage = stage; info.cell = options.cell; info.field = &field; info.surface = &reference; info.held = &held;
        info.solveSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - solveStarted).count();
        info.step = step * double(1 << std::max(stage - 1, 0));
        const auto fitStarted = std::chrono::steady_clock::now();
        if (stage > 0) { reference = refineWindingSurface(reference, 2); if (hooks.refined) hooks.refined(info); }
        info.refineSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - fitStarted).count();
        held.assign(reference.valid.size(), 0);
        if (hooks.hold) hooks.hold(info);
        const bool holding = std::any_of(held.begin(), held.end(), [](uint8_t h) { return h != 0; });
        if (!idle) {
            // A tiled stage: the tiles' field and the field before as one, eight cells around the surface, and the
            // points beyond the tiles and their rings only slide.
            const WindingField merged = tiled ? mergedField(field, reference, 8, workers) : WindingField{};
            std::vector<uint8_t> sliding;
            if (tiled) {
                const int64_t side = tileSide * (stage > 0 ? 2 : 1), ring = std::llround(band.tileRing / info.step);
                sliding.assign(reference.valid.size(), 1);
                for (int64_t r = 0; r < reference.rows; ++r) for (int64_t c = 0; c < reference.columns; ++c)
                    for (int64_t tr = std::max<int64_t>(0, (r - ring) / side); tr <= std::min(tileRows - 1, (r + ring) / side) && sliding[size_t(r * reference.columns + c)]; ++tr)
                        for (int64_t tc = std::max<int64_t>(0, (c - ring) / side); tc <= std::min(tileColumns - 1, (c + ring) / side); ++tc)
                            if (tileActive[size_t(tr * tileColumns + tc)]) { sliding[size_t(r * reference.columns + c)] = 0; break; }
            }
            reference = evenWindingSurface(reference, info.step, workers, tiled ? &merged : &field, 0, fieldOptions.spacing, band.pull, band.bend, band.fold, band.reach * options.cell,
                                           cells, &onSheet, fieldOptions.device, holding ? &held : nullptr, &info.fit, tiled ? &sliding : nullptr);
        } else {
            // No tile off the sheet: the surface stays, measured against the field before.
            onSheet.assign(reference.valid.size(), 0);
            each(onSheet.size(), workers, [&](size_t i) {
                double at; Point gradient;
                onSheet[i] = field.sample(Point{reference.xyz[3*i], reference.xyz[3*i + 1], reference.xyz[3*i + 2]}, at, gradient) && std::abs(at) * fieldOptions.spacing <= .5 * info.step;
            });
        }
        if (fieldOptions.progress)
            fieldOptions.progress("winding band: " + std::to_string(int64_t(options.cell)) + "-voxel fit: " + std::to_string(info.fit.steps) + " steps, " + std::to_string(info.fit.iterations) + " inner iterations");
        info.onSheet = &onSheet;
        info.fitSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - fitStarted).count();
        if (hooks.fitted) hooks.fitted(info);
    }
    if (fieldOut) *fieldOut = std::move(field);
    return reference;
}

WindingSurface joinWindingSurfaces(const WindingSurface& left, const WindingSurface& right, int64_t overlap, int64_t blend, WindingSeamReport* report)
{
    if (left.rows != right.rows || overlap < 3 || overlap > left.columns || overlap > right.columns) throw std::invalid_argument("joinWindingSurfaces: the surfaces do not overlap as said");
    const int64_t rows = left.rows, half = std::clamp<int64_t>(blend / 2, 1, (overlap - 1) / 2), first = left.columns - overlap;
    const auto leftAt = [&](int64_t r, int64_t c) { return size_t(r * left.columns + first + c); };
    const auto rightAt = [&](int64_t r, int64_t c) { return size_t(r * right.columns + c); };
    // How far apart the two are at each point of the overlap (unplaced in either: no value), and along the left's normal.
    const double none = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> apart(size_t(rows * overlap), none), normal(size_t(rows * overlap), none);
    for (int64_t r = 0; r < rows; ++r) for (int64_t c = 0; c < overlap; ++c) {
        const size_t a = leftAt(r, c), b = rightAt(r, c);
        if (!left.valid[a] || !right.valid[b]) continue;
        double d[3], length = 0;
        for (int k = 0; k < 3; ++k) { d[k] = right.xyz[3*b + k] - left.xyz[3*a + k]; length += d[k] * d[k]; }
        apart[size_t(r * overlap + c)] = std::sqrt(length);
        const int64_t r0 = r > 0 ? r - 1 : r, r1 = r + 1 < rows ? r + 1 : r, c0 = c > 0 ? c - 1 : c, c1 = c + 1 < overlap ? c + 1 : c;
        const size_t up = leftAt(r0, c), down = leftAt(r1, c), before = leftAt(r, c0), after = leftAt(r, c1);
        if (!left.valid[up] || !left.valid[down] || !left.valid[before] || !left.valid[after]) continue;
        double u[3], v[3];
        for (int k = 0; k < 3; ++k) { u[k] = left.xyz[3*after + k] - left.xyz[3*before + k]; v[k] = left.xyz[3*down + k] - left.xyz[3*up + k]; }
        const double n[3] = {u[1]*v[2] - u[2]*v[1], u[2]*v[0] - u[0]*v[2], u[0]*v[1] - u[1]*v[0]};
        const double size = std::sqrt(n[0]*n[0] + n[1]*n[1] + n[2]*n[2]);
        if (size > 0) normal[size_t(r * overlap + c)] = std::fabs(d[0]*n[0] + d[1]*n[1] + d[2]*n[2]) / size;
    }
    // A seam column's cost in a row: the mean distance over the blend around it; a row placed in one alone costs as the
    // most any does (the seam passes it anywhere, at no gain).
    double most = 0;
    for (const double d : apart) if (d == d) most = std::max(most, d);
    const int64_t seamFrom = half, seamTo = overlap - 1 - half, seams = seamTo - seamFrom + 1;
    std::vector<double> cost(size_t(rows * seams));
    for (int64_t r = 0; r < rows; ++r) for (int64_t s = 0; s < seams; ++s) {
        double sum = 0;
        for (int64_t c = seamFrom + s - half; c <= seamFrom + s + half; ++c) { const double d = apart[size_t(r * overlap + c)]; sum += d == d ? d : most; }
        cost[size_t(r * seams + s)] = sum / double(2 * half + 1);
    }
    // The least sum down the rows.
    std::vector<double> total(cost.begin(), cost.begin() + seams);
    std::vector<int8_t> from(size_t(rows * seams), 0);
    for (int64_t r = 1; r < rows; ++r) {
        std::vector<double> next(size_t(seams), 0.);
        for (int64_t s = 0; s < seams; ++s) {
            int8_t best = 0;
            for (const int8_t move : {int8_t(-1), int8_t(1)}) if (s + move >= 0 && s + move < seams && total[size_t(s + move)] < total[size_t(s + best)]) best = move;
            next[size_t(s)] = total[size_t(s + best)] + cost[size_t(r * seams + s)];
            from[size_t(r * seams + s)] = best;
        }
        total.swap(next);
    }
    std::vector<int64_t> seam(size_t(rows), 0);
    seam[size_t(rows - 1)] = int64_t(std::min_element(total.begin(), total.end()) - total.begin());
    for (int64_t r = rows - 1; r > 0; --r) seam[size_t(r - 1)] = seam[size_t(r)] + from[size_t(r * seams + seam[size_t(r)])];
    for (auto& s : seam) s += seamFrom;
    // The joined surface.
    WindingSurface out;
    out.rows = rows; out.columns = first + right.columns;
    out.xyz.assign(size_t(3 * out.rows * out.columns), none); out.valid.assign(size_t(out.rows * out.columns), 0);
    const auto take = [&](size_t to, const WindingSurface& of, size_t at) { std::copy_n(of.xyz.begin() + ptrdiff_t(3 * at), 3, out.xyz.begin() + ptrdiff_t(3 * to)); out.valid[to] = of.valid[at]; };
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < first; ++c) take(size_t(r * out.columns + c), left, size_t(r * left.columns + c));
        for (int64_t c = overlap; c < right.columns; ++c) take(size_t(r * out.columns + first + c), right, rightAt(r, c));
        for (int64_t c = 0; c < overlap; ++c) {
            const size_t to = size_t(r * out.columns + first + c), a = leftAt(r, c), b = rightAt(r, c);
            const double t = std::clamp(double(c - seam[size_t(r)] + half) / double(2 * half), 0., 1.), share = t * t * (3 - 2 * t);
            if (!left.valid[a] || !right.valid[b]) { if (left.valid[a]) take(to, left, a); else take(to, right, b); continue; }
            for (int k = 0; k < 3; ++k) out.xyz[3*to + size_t(k)] = (1 - share) * left.xyz[3*a + size_t(k)] + share * right.xyz[3*b + size_t(k)];
            out.valid[to] = 1;
        }
    }
    if (report) {
        const auto summary = [](std::vector<double>& d) {
            if (d.empty()) return std::array<double, 3>{};
            std::sort(d.begin(), d.end());
            return std::array<double, 3>{d[d.size() / 2], d[d.size() * 99 / 100], d.back()};
        };
        std::vector<double> all, allNormal, at, atNormal;
        for (int64_t r = 0; r < rows; ++r) for (int64_t c = 0; c < overlap; ++c) {
            const size_t i = size_t(r * overlap + c);
            const bool within = std::llabs(c - seam[size_t(r)]) <= half;
            if (apart[i] == apart[i]) { all.push_back(apart[i]); if (within) at.push_back(apart[i]); }
            if (normal[i] == normal[i]) { allNormal.push_back(normal[i]); if (within) atNormal.push_back(normal[i]); }
        }
        report->both = double(all.size()) / double(apart.size());
        report->apart = summary(all); report->apartNormal = summary(allNormal); report->seam = summary(at); report->seamNormal = summary(atNormal);
        report->column = seam;
    }
    return out;
}

WindingAligned alignWindingSurface(const WindingSurface& left, const WindingSurface& right, int64_t reach, double within, int64_t stride, size_t workers,
                                   WindingAlignReport* report)
{
    const int64_t leftFrom = std::max<int64_t>(0, left.columns - reach), rightTo = std::min(right.columns, reach);
    // `right`'s points of its first columns by the cell of side `within` they lie in.
    const auto cellOf = [&](const double* p) {
        int64_t key = 0;
        for (int a = 0; a < 3; ++a) key = key * 2097152 + (int64_t(std::floor(p[a] / within)) & 2097151);
        return key;
    };
    std::vector<std::pair<int64_t, int64_t>> cells;
    for (int64_t r = 0; r < right.rows; ++r) for (int64_t c = 0; c < rightTo; ++c)
        if (const int64_t i = r * right.columns + c; right.valid[size_t(i)]) cells.emplace_back(cellOf(right.xyz.data() + 3 * i), i);
    std::sort(cells.begin(), cells.end());
    // The asked points' places on `right`.
    std::vector<int64_t> asked;
    for (int64_t r = 0; r < left.rows; r += stride) for (int64_t c = leftFrom; c < left.columns; c += stride)
        if (left.valid[size_t(r * left.columns + c)]) asked.push_back(r * left.columns + c);
    if (asked.empty() || cells.empty()) throw std::runtime_error("alignWindingSurface: a surface has no placed points where the two should meet");
    struct Match { double row, column, off; };
    const double none = std::numeric_limits<double>::quiet_NaN();
    std::vector<Match> match(asked.size(), {none, none, none});
    objects::parallelFor(asked.size(), workers, [&](size_t k) {
        const double* p = left.xyz.data() + 3 * asked[k];
        int64_t best = -1; double least = within * within;
        for (int dx = -1; dx <= 1; ++dx) for (int dy = -1; dy <= 1; ++dy) for (int dz = -1; dz <= 1; ++dz) {
            const double q[3] = {p[0] + dx * within, p[1] + dy * within, p[2] + dz * within};
            const int64_t key = cellOf(q);
            for (auto it = std::lower_bound(cells.begin(), cells.end(), std::make_pair(key, int64_t(0))); it != cells.end() && it->first == key; ++it) {
                const double* o = right.xyz.data() + 3 * it->second;
                const double d = (o[0]-p[0])*(o[0]-p[0]) + (o[1]-p[1])*(o[1]-p[1]) + (o[2]-p[2])*(o[2]-p[2]);
                if (d < least) { least = d; best = it->second; }
            }
        }
        if (best < 0) return;
        // Between the grid's points: along its two directions at the nearest one.
        const int64_t r = best / right.columns, c = best % right.columns;
        const auto at = [&](int64_t rr, int64_t cc) { return rr >= 0 && rr < right.rows && cc >= 0 && cc < right.columns && right.valid[size_t(rr * right.columns + cc)] ? right.xyz.data() + 3 * (rr * right.columns + cc) : nullptr; };
        const double* o = at(r, c);
        const double* before = at(r, c - 1); const double* after = at(r, c + 1); const double* up = at(r - 1, c); const double* down = at(r + 1, c);
        if ((!before && !after) || (!up && !down)) return;
        double u[3], v[3], d[3];
        for (int a = 0; a < 3; ++a) {
            u[a] = ((after ? after : o)[a] - (before ? before : o)[a]) / double((after ? 1 : 0) + (before ? 1 : 0));
            v[a] = ((down ? down : o)[a] - (up ? up : o)[a]) / double((down ? 1 : 0) + (up ? 1 : 0));
            d[a] = p[a] - o[a];
        }
        const double uu = u[0]*u[0] + u[1]*u[1] + u[2]*u[2], vv = v[0]*v[0] + v[1]*v[1] + v[2]*v[2], uv = u[0]*v[0] + u[1]*v[1] + u[2]*v[2];
        const double du = d[0]*u[0] + d[1]*u[1] + d[2]*u[2], dv = d[0]*v[0] + d[1]*v[1] + d[2]*v[2], det = uu * vv - uv * uv;
        if (!(det > 1e-12 * uu * vv)) return;
        const double alongColumns = (du * vv - dv * uv) / det, alongRows = (dv * uu - du * uv) / det;
        double off = 0;
        for (int a = 0; a < 3; ++a) { const double e = d[a] - alongColumns * u[a] - alongRows * v[a]; off += e * e; }
        match[k] = {double(r) + alongRows, double(c) + alongColumns, std::sqrt(off)};
    });
    // The shift of the two grids over `left`'s matched columns, on tiles of `band` rows and `tile` columns: of each the
    // median over its matched points of the row on `right` less the row, and of the column less the column on `right`.
    // A tile without matches takes its row's nearest tiles' (between two along a line), a row of tiles without any
    // its nearest rows'; then smoothed. Beyond the matched columns the shift stays as at their edge: there `right`
    // keeps its own grid, each row shifted as where the two meet.
    const int64_t band = 64, tile = 32, bands = (left.rows + band - 1) / band, tiles = (left.columns - leftFrom + tile - 1) / tile;
    std::vector<std::vector<double>> rowShifts(size_t(bands * tiles)), columnShifts(size_t(bands * tiles));
    for (size_t k = 0; k < asked.size(); ++k) if (match[k].row == match[k].row) {
        const int64_t r = asked[k] / left.columns, c = asked[k] % left.columns;
        const auto t = size_t(r / band * tiles + (c - leftFrom) / tile);
        rowShifts[t].push_back(match[k].row - double(r)); columnShifts[t].push_back(double(c) - match[k].column);
    }
    std::vector<double> rowShift(size_t(bands * tiles), none), columnShift(size_t(bands * tiles), none);
    std::vector<double> sharedByBand;
    for (int64_t b = 0; b < bands; ++b) {
        int64_t first = -1;
        for (int64_t q = 0; q < tiles; ++q) if (const auto t = size_t(b * tiles + q); rowShifts[t].size() >= 4) {
            const auto median = [](std::vector<double>& d) { std::nth_element(d.begin(), d.begin() + ptrdiff_t(d.size() / 2), d.end()); return d[d.size() / 2]; };
            rowShift[t] = median(rowShifts[t]); columnShift[t] = median(columnShifts[t]);
            if (first < 0) first = q;
        }
        if (first >= 0) sharedByBand.push_back(double(left.columns) - columnShift[size_t(b * tiles + first)]);
    }
    if (sharedByBand.size() < 2) throw std::runtime_error("alignWindingSurface: the surfaces share too few points");
    for (auto* shift : {&rowShift, &columnShift}) {
        auto& d = *shift;
        // Along `count` entries from `from`, `stride` apart: between those with a value along a line, beyond the first
        // and the last as they are. False if none has one.
        const auto fill = [&](int64_t from, int64_t stride, int64_t count) {
            int64_t last = -1;
            for (int64_t e = 0; e < count; ++e) if (d[size_t(from + e * stride)] == d[size_t(from + e * stride)]) {
                for (int64_t g = last + 1; g < e; ++g)
                    d[size_t(from + g * stride)] = last < 0 ? d[size_t(from + e * stride)] : d[size_t(from + last * stride)] + (d[size_t(from + e * stride)] - d[size_t(from + last * stride)]) * double(g - last) / double(e - last);
                last = e;
            }
            for (int64_t g = last + 1; last >= 0 && g < count; ++g) d[size_t(from + g * stride)] = d[size_t(from + last * stride)];
            return last >= 0;
        };
        for (int64_t b = 0; b < bands; ++b) fill(b * tiles, 1, tiles);
        for (int64_t q = 0; q < tiles; ++q) fill(q, tiles, bands);
        for (int pass = 0; pass < 2; ++pass) {
            const auto was = d;
            for (int64_t b = 0; b < bands; ++b) for (int64_t q = 0; q < tiles; ++q) {
                double sum = 0;
                for (int db = -1; db <= 1; ++db) for (int dq = -1; dq <= 1; ++dq)
                    sum += double((2 - std::abs(db)) * (2 - std::abs(dq))) * was[size_t(std::clamp<int64_t>(b + db, 0, bands - 1) * tiles + std::clamp<int64_t>(q + dq, 0, tiles - 1))];
                d[size_t(b * tiles + q)] = sum / 16;
            }
        }
    }
    // At a place of `left`'s grid (beyond the tiles as at their edge).
    const auto shiftAt = [&](const std::vector<double>& d, double row, double column) {
        const double atRow = std::clamp(row / double(band) - .5, 0., double(bands - 1)), atColumn = std::clamp((column - double(leftFrom)) / double(tile) - .5, 0., double(tiles - 1));
        const int64_t b = std::clamp<int64_t>(int64_t(atRow), 0, std::max<int64_t>(bands - 2, 0)), q = std::clamp<int64_t>(int64_t(atColumn), 0, std::max<int64_t>(tiles - 2, 0));
        const int64_t b1 = std::min(b + 1, bands - 1), q1 = std::min(q + 1, tiles - 1);
        const double fb = atRow - double(b), fq = atColumn - double(q);
        return (1 - fb) * ((1 - fq) * d[size_t(b * tiles + q)] + fq * d[size_t(b * tiles + q1)]) + fb * ((1 - fq) * d[size_t(b1 * tiles + q)] + fq * d[size_t(b1 * tiles + q1)]);
    };
    std::vector<double> offMap(asked.size(), none);
    for (size_t k = 0; k < asked.size(); ++k) if (match[k].row == match[k].row) {
        const double r = double(asked[k] / left.columns), c = double(asked[k] % left.columns);
        offMap[k] = std::hypot(r + shiftAt(rowShift, r, c) - match[k].row, c - shiftAt(columnShift, r, c) - match[k].column);
    }
    // `right` on `left`'s grid: the rows and columns it takes there.
    WindingAligned out;
    const double leastRowShift = *std::min_element(rowShift.begin(), rowShift.end()), mostRowShift = *std::max_element(rowShift.begin(), rowShift.end());
    out.firstRow = std::min<int64_t>(0, int64_t(std::floor(-mostRowShift)));
    const int64_t lastRow = std::max<int64_t>(left.rows - 1, int64_t(std::ceil(double(right.rows - 1) - leastRowShift)));
    const double leastShift = *std::min_element(columnShift.begin(), columnShift.end()), mostShift = *std::max_element(columnShift.begin(), columnShift.end());
    out.firstColumn = int64_t(std::floor(leastShift));
    auto& s = out.surface;
    s.rows = lastRow - out.firstRow + 1; s.columns = int64_t(std::ceil(mostShift)) + right.columns - out.firstColumn;
    s.xyz.assign(size_t(3 * s.rows * s.columns), none); s.valid.assign(size_t(s.rows * s.columns), 0);
    objects::parallelFor(size_t(s.rows), workers, [&](size_t line) {
        const double leftRow = double(out.firstRow + int64_t(line));
        for (int64_t c = 0; c < s.columns; ++c) {
            const double leftColumn = double(out.firstColumn + c);
            const double row = leftRow + shiftAt(rowShift, leftRow, leftColumn), column = leftColumn - shiftAt(columnShift, leftRow, leftColumn);
            if (row < 0 || row > double(right.rows - 1) || column < 0 || column > double(right.columns - 1)) continue;
            const int64_t r0 = std::min<int64_t>(int64_t(row), right.rows - 2), c0 = std::min<int64_t>(int64_t(column), right.columns - 2);
            const double fr = row - double(r0), fc = column - double(c0);
            const size_t i = size_t(r0 * right.columns + c0), j = i + size_t(right.columns), to = line * size_t(s.columns) + size_t(c);
            if (!right.valid[i] || !right.valid[i + 1] || !right.valid[j] || !right.valid[j + 1]) continue;
            for (size_t a = 0; a < 3; ++a)
                s.xyz[3*to + a] = (1 - fr) * ((1 - fc) * right.xyz[3*i + a] + fc * right.xyz[3*(i + 1) + a]) + fr * ((1 - fc) * right.xyz[3*j + a] + fc * right.xyz[3*(j + 1) + a]);
            s.valid[to] = 1;
        }
    });
    if (report) {
        const auto summary = [](std::vector<double>& d) {
            if (d.empty()) return std::array<double, 3>{};
            std::sort(d.begin(), d.end());
            return std::array<double, 3>{d[d.size() / 2], d[d.size() * 99 / 100], d.back()};
        };
        std::vector<double> onMap, onSurface;
        for (size_t k = 0; k < asked.size(); ++k) if (match[k].row == match[k].row) { onMap.push_back(offMap[k]); onSurface.push_back(match[k].off); }
        std::sort(sharedByBand.begin(), sharedByBand.end());
        report->matched = double(onMap.size()) / double(asked.size());
        report->sharedColumns = {sharedByBand.front(), sharedByBand[sharedByBand.size() / 2], sharedByBand.back()};
        report->rowShift = {leastRowShift, mostRowShift};
        report->columnShift = {leastShift, mostShift};
        report->offMap = summary(onMap); report->offSurface = summary(onSurface);
    }
    return out;
}

WindingSurface flattenWindingSurface(const WindingSurface& surface, double step, const WindingFlattenOptions& options, WindingFlattenReport* report)
{
    const int64_t coarse = options.coarse;
    if (coarse < 1 || !(step > 0) || surface.rows < 2 * coarse || surface.columns < 2 * coarse) throw std::invalid_argument("flattenWindingSurface: the surface is smaller than two coarse cells");
    const auto started = std::chrono::steady_clock::now();
    const auto since = [](std::chrono::steady_clock::time_point from) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count(); };
    // Every `coarse`-th point (the last rows and columns short of a whole coarse cell are read by the cell before).
    winding_field::FlattenGrid grid{(surface.rows - 1) / coarse + 1, (surface.columns - 1) / coarse + 1};
    std::vector<double> xyz(size_t(3 * grid.rows * grid.columns), 0.);
    std::vector<uint8_t> valid(size_t(grid.rows * grid.columns), 0);
    for (int64_t r = 0; r < grid.rows; ++r) for (int64_t c = 0; c < grid.columns; ++c) {
        const size_t from = size_t(r * coarse * surface.columns + c * coarse), to = size_t(r * grid.columns + c);
        if (!surface.valid[from]) continue;
        valid[to] = 1;
        std::copy_n(surface.xyz.begin() + ptrdiff_t(3 * from), 3, xyz.begin() + ptrdiff_t(3 * to));
    }
    winding_field::FlattenOutcome outcome;
    std::vector<double> places;
    if (options.device >= 0) {
#ifdef VC_OBJECT_STORE_HAS_CUDA
        places = winding_field::flattenPlacesCuda(grid, xyz, valid, step * double(coarse), options.steps, options.rate, outcome, options.tell, options.device);
#else
        throw std::runtime_error("this build has no CUDA winding flatten (VC_OBJECT_STORE_WITH_CUDA)");
#endif
    } else {
        winding_field::HostBackend host{options.workers};
        places = winding_field::flattenPlaces(host, grid, xyz, valid, step * double(coarse), options.steps, options.rate, outcome, options.tell);
    }
    const double solved = since(started);
    // The even grid of the plane: `coarse` points per unit, from the least place of a placed point on.
    double low[2] = {1e300, 1e300}, high[2] = {-1e300, -1e300};
    for (size_t n = 0; n < valid.size(); ++n) if (valid[n]) for (int k = 0; k < 2; ++k) { low[k] = std::min(low[k], places[2*n + size_t(k)]); high[k] = std::max(high[k], places[2*n + size_t(k)]); }
    if (!(high[0] > low[0]) || !(high[1] > low[1])) throw std::runtime_error("flattenWindingSurface: the surface has no placed coarse cells");
    WindingSurface out;
    out.columns = int64_t(std::floor((high[0] - low[0]) * double(coarse))) + 1; out.rows = int64_t(std::floor((high[1] - low[1]) * double(coarse))) + 1;
    const double none = std::numeric_limits<double>::quiet_NaN();
    out.xyz.assign(size_t(3 * out.rows * out.columns), none); out.valid.assign(size_t(out.rows * out.columns), 0);
    // Every coarse cell of four placed points as two triangles in the plane: the grid's points within one are read
    // from the surface at the triangle's place of them. (Triangles lie side by side in the plane; where a fold has
    // put one over another, the one read last stands.)
    const auto readingStarted = std::chrono::steady_clock::now();
    objects::parallelFor(size_t(grid.rows - 1), options.workers, [&](size_t line) {
        const int64_t r = int64_t(line);
        for (int64_t c = 0; c + 1 < grid.columns; ++c) {
            const int64_t corner[4] = {r * grid.columns + c, r * grid.columns + c + 1, (r + 1) * grid.columns + c + 1, (r + 1) * grid.columns + c};
            if (!valid[size_t(corner[0])] || !valid[size_t(corner[1])] || !valid[size_t(corner[2])] || !valid[size_t(corner[3])]) continue;
            const double cornerRow[4] = {double(r), double(r), double(r + 1), double(r + 1)}, cornerColumn[4] = {double(c), double(c + 1), double(c + 1), double(c)};
            for (const auto& triangle : {std::array<int, 3>{0, 1, 2}, std::array<int, 3>{0, 2, 3}}) {
                double u[3], v[3];
                for (int k = 0; k < 3; ++k) { u[k] = (places[size_t(2 * corner[triangle[size_t(k)]])] - low[0]) * double(coarse); v[k] = (places[size_t(2 * corner[triangle[size_t(k)]] + 1)] - low[1]) * double(coarse); }
                const double det = (u[1] - u[0]) * (v[2] - v[0]) - (u[2] - u[0]) * (v[1] - v[0]);
                if (!(std::fabs(det) > 1e-12)) continue;
                const int64_t columnFrom = std::max<int64_t>(0, int64_t(std::ceil(std::min({u[0], u[1], u[2]})))), columnTo = std::min(out.columns - 1, int64_t(std::floor(std::max({u[0], u[1], u[2]}))));
                const int64_t rowFrom = std::max<int64_t>(0, int64_t(std::ceil(std::min({v[0], v[1], v[2]})))), rowTo = std::min(out.rows - 1, int64_t(std::floor(std::max({v[0], v[1], v[2]}))));
                for (int64_t i = rowFrom; i <= rowTo; ++i) for (int64_t j = columnFrom; j <= columnTo; ++j) {
                    const double w1 = ((double(j) - u[0]) * (v[2] - v[0]) - (u[2] - u[0]) * (double(i) - v[0])) / det, w2 = ((u[1] - u[0]) * (double(i) - v[0]) - (double(j) - u[0]) * (v[1] - v[0])) / det, w0 = 1 - w1 - w2;
                    if (w0 < -1e-9 || w1 < -1e-9 || w2 < -1e-9) continue;
                    // On the surface's own grid.
                    const double weights[3] = {w0, w1, w2};
                    double row = 0, column = 0;
                    for (int k = 0; k < 3; ++k) { row += weights[k] * cornerRow[triangle[size_t(k)]]; column += weights[k] * cornerColumn[triangle[size_t(k)]]; }
                    row = std::clamp(row * double(coarse), 0., double(surface.rows - 1)); column = std::clamp(column * double(coarse), 0., double(surface.columns - 1));
                    const int64_t r0 = std::min<int64_t>(int64_t(row), surface.rows - 2), c0 = std::min<int64_t>(int64_t(column), surface.columns - 2);
                    const double fr = row - double(r0), fc = column - double(c0);
                    const size_t a = size_t(r0 * surface.columns + c0), b = a + size_t(surface.columns), to = size_t(i * out.columns + j);
                    if (!surface.valid[a] || !surface.valid[a + 1] || !surface.valid[b] || !surface.valid[b + 1]) continue;
                    for (size_t k = 0; k < 3; ++k)
                        out.xyz[3*to + k] = (1 - fr) * ((1 - fc) * surface.xyz[3*a + k] + fc * surface.xyz[3*(a + 1) + k]) + fr * ((1 - fc) * surface.xyz[3*b + k] + fc * surface.xyz[3*(b + 1) + k]);
                    out.valid[to] = 1;
                }
            }
        }
    });
    if (report) {
        report->levels = outcome.levels; report->first = outcome.first; report->last = outcome.last; report->points = grid.rows * grid.columns;
        report->solveSeconds = solved; report->readSeconds = since(readingStarted);
    }
    return out;
}

}
