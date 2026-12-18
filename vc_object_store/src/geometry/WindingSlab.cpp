#include "vc_object_store/geometry/WindingSlab.hpp"
#include "vc_object_store/ParallelFor.hpp"
#include "geometry/Enclosed.hpp"
#include "geometry/PointOps.hpp"
#include "geometry/WindingFlattenKernels.hpp"
#include "geometry/WindingSeamKernels.hpp"
#include "geometry/WindingSurfaceFitKernels.hpp"
#ifdef VC_OBJECT_STORE_HAS_CUDA
#include "geometry/WindingFieldCuda.hpp"
#endif
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <fstream>
#include <filesystem>
#include <cstring>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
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
        fit.edge = sizes.edge; fit.grow = sizes.grow;
        if (sizes.active && sizes.active->size() != start.valid.size()) throw std::invalid_argument("an even winding surface's pulled points are one per point");
        fit.active = sizes.active ? sizes.active->data() : nullptr; fit.activity = sizes.activity;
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
            report->stretched = outcome.stretched; report->grown = outcome.grown;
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


// Of the points `part` marks on a grid of `rows` x `m`, those connected (4-neighbour, through such points) to one
// within `own` (WindingBandOptions::own); the others are unmarked.
static void keepOwnPart(std::vector<uint8_t>& part, int64_t rows, int64_t m, const std::array<double, 4>& own)
{
    const auto share = [](int64_t k, int64_t count) { return count > 1 ? double(k) / double(count - 1) : 0.; };
    std::vector<uint8_t> reached(part.size(), 0);
    std::vector<int64_t> queue;
    for (int64_t r = 0; r < rows; ++r) {
        if (share(r, rows) < own[0] || share(r, rows) > own[1]) continue;
        for (int64_t c = 0; c < m; ++c)
            if (const int64_t i = r * m + c; part[size_t(i)] && share(c, m) >= own[2] && share(c, m) <= own[3]) { reached[size_t(i)] = 1; queue.push_back(i); }
    }
    for (size_t head = 0; head < queue.size(); ++head) {
        const int64_t i = queue[head], r = i / m, c = i % m;
        for (const int64_t j : {c > 0 ? i - 1 : -1, c + 1 < m ? i + 1 : -1, r > 0 ? i - m : -1, r + 1 < rows ? i + m : -1})
            if (j >= 0 && part[size_t(j)] && !reached[size_t(j)]) { reached[size_t(j)] = 1; queue.push_back(j); }
    }
    part = std::move(reached);
}

std::vector<uint8_t> windingSurfacePart(const WindingSurface& surface, const std::function<double(const Point&)>& outside,
                                        std::array<double, 4> own, size_t workers)
{
    const int64_t rows = surface.rows, m = surface.columns;
    std::vector<uint8_t> part(surface.valid.size());
    each(part.size(), workers, [&](size_t i) { part[i] = outside(Point{surface.xyz[3*i], surface.xyz[3*i + 1], surface.xyz[3*i + 2]}) <= 0; });
    keepOwnPart(part, rows, m, own);
    // What the points in it enclose: all but the points reached from the grid's border through points not in it.
    std::vector<uint8_t> open(part.size(), 0);
    std::vector<int64_t> queue;
    const auto start = [&](int64_t i) { if (!part[size_t(i)] && !open[size_t(i)]) { open[size_t(i)] = 1; queue.push_back(i); } };
    for (int64_t c = 0; c < m; ++c) { start(c); start((rows - 1) * m + c); }
    for (int64_t r = 0; r < rows; ++r) { start(r * m); start(r * m + m - 1); }
    for (size_t head = 0; head < queue.size(); ++head) {
        const int64_t i = queue[head], r = i / m, c = i % m;
        for (const int64_t j : {c > 0 ? i - 1 : -1, c + 1 < m ? i + 1 : -1, r > 0 ? i - m : -1, r + 1 < rows ? i + m : -1}) if (j >= 0) start(j);
    }
    for (size_t i = 0; i < part.size(); ++i) part[i] = !open[i];
    return part;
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
    // WindingBandOptions::outside: the surface's points in the wanted part, and the surface with those alone placed.
    std::vector<uint8_t> active;
    const auto judge = [&] { active = windingSurfacePart(reference, band.outside, band.own, workers); };
    const auto wanted = [&] {
        WindingSurface part = reference;
        for (size_t i = 0; i < active.size(); ++i) part.valid[i] = part.valid[i] && active[i];
        return part;
    };
    for (int stage = band.stages - 1; stage >= 0; --stage) {
        const bool firstStage = stage == band.stages - 1;
        if (band.outside && active.size() != reference.valid.size()) judge();
        WindingSurface wantedStart;
        if (band.outside) wantedStart = wanted();
        const WindingSurface& fieldStart = band.outside ? wantedStart : reference;
        auto options = fieldOptions;
        options.cell = fieldOptions.cell * double(1 << stage);
        options.levels = band.levels;
        options.bendChange = options.cell >= band.bendChangeCell ? band.bendChange : 0; options.pocketReach = band.pocketReach;
        options.twist = band.twist;
        options.twistFree = band.twistFree;
        options.twistLesser = band.twistLesser;
        options.movingGuide = band.movingGuide;
        options.tolerance = band.tolerance;
        options.start = firstStage && first ? first : &fieldStart;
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
                if (!onSheet[size_t(i)] && (active.empty() || active[size_t(i)])) tileActive[size_t(i / reference.columns / tileSide * tileColumns + i % reference.columns / tileSide)] = 1;
            if (fieldOptions.progress) fieldOptions.progress("winding band: " + std::to_string(std::count(tileActive.begin(), tileActive.end(), uint8_t(1))) + " of " + std::to_string(tileActive.size()) +
                                                             " tiles off the sheet before the " + std::to_string(int64_t(options.cell)) + "-voxel stage");
            // The start sheet: those tiles' points and one more around (a placed point has its four neighbours).
            tiledStart = reference;
            for (int64_t r = 0; r < reference.rows; ++r) for (int64_t c = 0; c < reference.columns; ++c) {
                bool active = false;
                for (int64_t r1 = std::max<int64_t>(0, r - 1); r1 <= std::min(reference.rows - 1, r + 1); ++r1) for (int64_t c1 = std::max<int64_t>(0, c - 1); c1 <= std::min(reference.columns - 1, c + 1); ++c1)
                    active = active || tileActive[size_t(r1 / tileSide * tileColumns + c1 / tileSide)];
                tiledStart.valid[size_t(r * reference.columns + c)] = fieldStart.valid[size_t(r * reference.columns + c)] && active;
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
        if (stage > 0) {
            const int64_t coarseColumns = reference.columns;
            reference = refineWindingSurface(reference, 2);
            if (band.outside) {
                // In the part: the points between such points of the stage before (their field has nodes there; what
                // has come into the part since is found by the fit, and given nodes).
                const std::vector<uint8_t> coarse = std::move(active);
                active.assign(reference.valid.size(), 0);
                for (int64_t r = 0; r < reference.rows; ++r) for (int64_t c = 0; c < reference.columns; ++c)
                    active[size_t(r * reference.columns + c)] = coarse[size_t(r / 2 * coarseColumns + c / 2)] && coarse[size_t(r / 2 * coarseColumns + (c + 1) / 2)] &&
                                                               coarse[size_t((r + 1) / 2 * coarseColumns + c / 2)] && coarse[size_t((r + 1) / 2 * coarseColumns + (c + 1) / 2)];
            }
            if (hooks.refined) hooks.refined(info);
        }
        if (band.outside) info.active = &active;
        info.refineSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - fitStarted).count();
        held.assign(reference.valid.size(), 0);
        if (hooks.hold) hooks.hold(info);
        const bool holding = std::any_of(held.begin(), held.end(), [](uint8_t h) { return h != 0; });
        if (!idle) {
            // A tiled stage: the tiles' field and the field before as one, eight cells around the surface, and the
            // points beyond the tiles and their rings only slide.
            constexpr int64_t builtCells = 8;
            WindingField merged;
            if (tiled) merged = mergedWindingField(field, band.outside ? wanted() : reference, builtCells, workers);
            std::vector<uint8_t> sliding;
            if (tiled) {
                const int64_t side = tileSide * (stage > 0 ? 2 : 1), ring = std::llround(band.tileRing / info.step);
                sliding.assign(reference.valid.size(), 1);
                for (int64_t r = 0; r < reference.rows; ++r) for (int64_t c = 0; c < reference.columns; ++c)
                    for (int64_t tr = std::max<int64_t>(0, (r - ring) / side); tr <= std::min(tileRows - 1, (r + ring) / side) && sliding[size_t(r * reference.columns + c)]; ++tr)
                        for (int64_t tc = std::max<int64_t>(0, (c - ring) / side); tc <= std::min(tileColumns - 1, (c + ring) / side); ++tc)
                            if (tileActive[size_t(tr * tileColumns + tc)]) { sliding[size_t(r * reference.columns + c)] = 0; break; }
                for (size_t i = 0; i < active.size(); ++i) if (!active[i]) sliding[i] = 0;
            }
            // The points in the wanted part as the fit moves them (WindingBandOptions::outside).
            if (band.outside) {
                cells.active = &active;
                cells.activity = [&, keep = 2 * options.cell](const std::vector<double>& at, std::vector<double>& change) {
                    change.assign(active.size(), 0.);
                    std::vector<uint8_t> in(active);
                    each(active.size(), workers, [&](size_t i) {
                        const double d = band.outside(Point{at[3*i], at[3*i + 1], at[3*i + 2]});
                        if (std::isnan(d)) return;  // not known there: as it was
                        in[i] = active[i] ? d <= keep : d <= 0;
                    });
                    keepOwnPart(in, reference.rows, reference.columns, band.own);
                    for (size_t i = 0; i < active.size(); ++i) if (in[i] != active[i]) { change[i] = in[i] ? 1. : -1.; active[i] = in[i]; }
                    return std::any_of(change.begin(), change.end(), [](double c) { return c != 0; });
                };
            }
            // The nodes follow the surface (WindingBandOptions): where a point is within `edgeCells` of the end of
            // the nodes of the field it is fitted to, the nodes missing within `builtCells` of such points are added
            // to that field (growWindingField; the merged one lies in the stage's field, which is not owned here).
            WindingField& fitted = tiled ? merged : field;
            if (tiled) merged.under = std::shared_ptr<const WindingField>(std::shared_ptr<void>(), &field);
            if (!firstStage || band.outside) {
                cells.edge = 2;
                cells.grow = [&](const std::vector<double>& ends) {
                    const auto started = std::chrono::steady_clock::now();
                    std::vector<int64_t> changed;
                    const int64_t added = growWindingField(fitted, ends, builtCells, workers, &changed);
                    if (fieldOptions.progress)
                        fieldOptions.progress("winding band: " + std::to_string(int64_t(options.cell)) + "-voxel fit: " + std::to_string(ends.size() / 3) + " points at the end of its nodes, " +
                                              std::to_string(added) + " nodes added to " + std::to_string(fitted.values.size() - size_t(added)) + " in " +
                                              std::to_string(std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()) + " s");
                    return changed;
                };
            }
            reference = evenWindingSurface(reference, info.step, workers, &fitted, 0, fieldOptions.spacing, band.pull, band.bend, band.fold, band.reach * options.cell,
                                           cells, &onSheet, fieldOptions.device, holding ? &held : nullptr, &info.fit, tiled ? &sliding : nullptr);
            // With nodes added the tiled stage's field is the merged one, over what it was.
            if (tiled && info.fit.grown) {
                merged.under = std::make_shared<const WindingField>(std::move(field));
                field = std::move(merged);
            } else merged.under.reset();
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

double cutUnsupportedEnds(WindingSection& surface, std::span<const float> reach, int64_t rows, int64_t columns, int64_t stride, double limit, int64_t close, int64_t smooth)
{
    if (rows < 1 || columns < 1 || stride < 1 || close < 0 || smooth < 0 || int64_t(reach.size()) != rows * columns || (surface.rows - 1) / stride + 1 != rows || (surface.columns - 1) / stride + 1 != columns)
        throw std::invalid_argument("cutUnsupportedEnds: the support is not of the surface's every stride-th point");
    const auto at = [&](int64_t r, int64_t c) { return size_t(r * columns + c); };
    std::vector<uint8_t> unheld(size_t(rows * columns)), pass(unheld.size());
    for (size_t n = 0; n < unheld.size(); ++n) unheld[n] = std::isnan(reach[n]) || double(reach[n]) > limit;
    // Closed: grown by `close` and shrunk again (beyond the grid as unheld, so its edges do not shrink).
    const auto spread = [&](bool grow) {
        for (int axis = 0; axis < 2; ++axis) {
            for (int64_t r = 0; r < rows; ++r) for (int64_t c = 0; c < columns; ++c) {
                bool any = false, all = true;
                for (int64_t d = -close; d <= close; ++d) {
                    const int64_t rr = axis ? r : r + d, cc = axis ? c + d : c;
                    const bool here = rr < 0 || rr >= rows || cc < 0 || cc >= columns ? !grow : unheld[at(rr, cc)] != 0;
                    any = any || here; all = all && here;
                }
                pass[at(r, c)] = grow ? any : all;
            }
            unheld.swap(pass);
        }
    };
    spread(true); spread(false);
    // From the first row down and from the last row up: what is joined to it.
    std::vector<int64_t> top(size_t(columns), 0), bottom(size_t(columns), rows);
    for (int end = 0; end < 2; ++end) {
        std::vector<uint8_t> seen(unheld.size(), 0);
        std::vector<int64_t> open;
        const int64_t edge = end ? rows - 1 : 0;
        for (int64_t c = 0; c < columns; ++c) if (unheld[at(edge, c)]) { seen[at(edge, c)] = 1; open.push_back(edge * columns + c); }
        while (!open.empty()) {
            const int64_t n = open.back(), r = n / columns, c = n % columns;
            open.pop_back();
            if (end) bottom[size_t(c)] = std::min(bottom[size_t(c)], r); else top[size_t(c)] = std::max(top[size_t(c)], r + 1);
            const int64_t next[4][2] = {{r - 1, c}, {r + 1, c}, {r, c - 1}, {r, c + 1}};
            for (const auto& to : next) if (to[0] >= 0 && to[0] < rows && to[1] >= 0 && to[1] < columns && unheld[at(to[0], to[1])] && !seen[at(to[0], to[1])]) { seen[at(to[0], to[1])] = 1; open.push_back(to[0] * columns + to[1]); }
        }
    }
    std::vector<int64_t> evenTop(top), evenBottom(bottom);
    for (int64_t c = 0; c < columns; ++c) for (int64_t d = std::max<int64_t>(0, c - smooth); d <= std::min(columns - 1, c + smooth); ++d) {
        evenTop[size_t(c)] = std::max(evenTop[size_t(c)], top[size_t(d)]); evenBottom[size_t(c)] = std::min(evenBottom[size_t(c)], bottom[size_t(d)]);
    }
    int64_t placed = 0, cut = 0;
    for (int64_t r = 0; r < surface.rows; ++r) for (int64_t c = 0; c < surface.columns; ++c) {
        uint8_t& valid = surface.valid[size_t(r * surface.columns + c)];
        if (!valid) continue;
        ++placed;
        if (r / stride < evenTop[size_t(c / stride)] || r / stride >= evenBottom[size_t(c / stride)]) { valid = 0; ++cut; }
    }
    return placed ? double(cut) / double(placed) : 0.;
}

std::string WindingHoles::told() const
{
    return std::to_string(points) + " points not placed inside it, in rows " + std::to_string(rows[0]) + " to " + std::to_string(rows[1]) + ", columns " + std::to_string(columns[0]) + " to " + std::to_string(columns[1]) +
           "; the first at row " + std::to_string(first / across) + ", column " + std::to_string(first % across);
}

WindingHoles windingSurfaceHoles(std::int64_t R, std::int64_t C, std::span<const std::uint8_t> valid)
{
    if (R < 1 || C < 1 || int64_t(valid.size()) != R * C) throw std::invalid_argument("windingSurfaceHoles: the surface is not of its rows and columns");
    std::vector<uint8_t> seen(size_t(R * C), 0);
    std::vector<int64_t> front;
    for (int64_t n = 0; n < R * C; ++n) if (!valid[size_t(n)] && (n / C == 0 || n / C == R - 1 || n % C == 0 || n % C == C - 1)) { seen[size_t(n)] = 1; front.push_back(n); }
    while (!front.empty()) {
        const int64_t n = front.back(); front.pop_back();
        for (int di = -1; di <= 1; ++di) for (int dj = -1; dj <= 1; ++dj) {
            const int64_t i = n / C + di, j = n % C + dj;
            if (i < 0 || i >= R || j < 0 || j >= C || valid[size_t(i * C + j)] || seen[size_t(i * C + j)]) continue;
            seen[size_t(i * C + j)] = 1; front.push_back(i * C + j);
        }
    }
    WindingHoles out;
    out.across = C; out.rows[0] = R; out.columns[0] = C;
    for (int64_t n = 0; n < R * C; ++n) if (!valid[size_t(n)] && !seen[size_t(n)]) {
        if (!out.points++) out.first = n;
        out.rows[0] = std::min(out.rows[0], n / C); out.rows[1] = std::max(out.rows[1], n / C); out.columns[0] = std::min(out.columns[0], n % C); out.columns[1] = std::max(out.columns[1], n % C);
    }
    return out;
}

// The seam cache's keys (WindingStitchOptions::seamCache): a 64-bit hash of bytes, eight at a time.
static uint64_t seamKeyBytes(const void* data, size_t size, uint64_t h)
{
    const auto* p = static_cast<const unsigned char*>(data);
    const auto mix = [&](uint64_t w) { h = (h ^ w) * 0x9E3779B97F4A7C15ull; h ^= h >> 29; };
    size_t i = 0;
    for (; i + 8 <= size; i += 8) { uint64_t w; std::memcpy(&w, p + i, 8); mix(w); }
    uint64_t w = 0;
    if (i < size) std::memcpy(&w, p + i, size - i);
    mix(w); mix(uint64_t(size));
    return h;
}
template<class T> static uint64_t seamKey(T value, uint64_t h) { return seamKeyBytes(&value, sizeof value, h); }
// A seam's result in the seam cache and back (false: not there, or of another seamCacheVersion). Written to a file of
// its own first, then renamed: a file there is whole.
static void writeSeamOutcome(const std::filesystem::path& to, const winding_field::SeamOutcome& s)
{
    const auto part = std::filesystem::path(to.string() + ".part");
    {
        std::ofstream o(part, std::ios::binary);
        const auto put = [&](const void* data, size_t size) { o.write(static_cast<const char*>(data), std::streamsize(size)); };
        const auto list = [&](const auto& v) { const uint64_t n = v.size(); put(&n, 8); put(v.data(), n * sizeof(v[0])); };
        put(&winding_field::seamCacheVersion, 8);
        list(s.shift); list(s.apart); list(s.share); put(s.plain, sizeof s.plain); put(&s.from, 8); put(&s.tight, 8); put(s.tightRows, sizeof s.tightRows);
        list(s.cut); list(s.ends); list(s.line); put(s.cost, sizeof s.cost);
        if (!o) throw std::runtime_error("the seam cache: cannot write " + part.string());
    }
    std::filesystem::rename(part, to);
}
static bool readSeamOutcome(const std::filesystem::path& from, winding_field::SeamOutcome& s)
{
    std::ifstream in(from, std::ios::binary);
    if (!in) return false;
    const auto get = [&](void* data, size_t size) { in.read(static_cast<char*>(data), std::streamsize(size)); };
    const auto list = [&](auto& v) { uint64_t n = 0; get(&n, 8); if (!in || n > (uint64_t(1) << 34)) { in.setstate(std::ios::failbit); return; } v.resize(n); get(v.data(), n * sizeof(v[0])); };
    uint64_t version = 0;
    get(&version, 8);
    if (!in || version != winding_field::seamCacheVersion) return false;
    list(s.shift); list(s.apart); list(s.share); get(s.plain, sizeof s.plain); get(&s.from, 8); get(&s.tight, 8); get(s.tightRows, sizeof s.tightRows);
    list(s.cut); list(s.ends); list(s.line); get(s.cost, sizeof s.cost);
    return bool(in);
}
// The room a seam keeps for the next one (seamKeepAway) in the seam cache and back (false: not there, or of another
// seamLineVersion).
static void writeSeamKeep(const std::filesystem::path& to, const std::vector<float>& keep)
{
    const auto part = std::filesystem::path(to.string() + ".part");
    {
        std::ofstream o(part, std::ios::binary);
        const uint64_t n = keep.size();
        o.write(reinterpret_cast<const char*>(&winding_field::seamLineVersion), 8); o.write(reinterpret_cast<const char*>(&n), 8);
        o.write(reinterpret_cast<const char*>(keep.data()), std::streamsize(n * sizeof(float)));
        if (!o) throw std::runtime_error("the seam cache: cannot write " + part.string());
    }
    std::filesystem::rename(part, to);
}
static bool readSeamKeep(const std::filesystem::path& from, std::vector<float>& keep, size_t size)
{
    std::ifstream in(from, std::ios::binary);
    if (!in) return false;
    uint64_t version = 0, n = 0;
    in.read(reinterpret_cast<char*>(&version), 8); in.read(reinterpret_cast<char*>(&n), 8);
    if (!in || version != winding_field::seamLineVersion || n != size) return false;
    keep.resize(n);
    in.read(reinterpret_cast<char*>(keep.data()), std::streamsize(n * sizeof(float)));
    return bool(in);
}

WindingSection stitchWindingSurfaces(const std::vector<const WindingSection*>& surfaces, const std::vector<int64_t>& first, double step,
                                     const WindingStitchOptions& options, WindingStitchReport* report)
{
    {   // A surface with a hole is an error.
        std::string holes;
        for (size_t k = 0; k < surfaces.size(); ++k)
            if (const WindingHoles found = windingSurfaceHoles(surfaces[k]->rows, surfaces[k]->columns, surfaces[k]->valid); found.points)
                holes += "\n  surface " + std::to_string(k) + " (of those given): " + found.told();
        if (!holes.empty()) throw std::runtime_error("stitchWindingSurfaces: surfaces with holes are not stitched:" + holes);
    }
    using winding_field::SeamGrid; using winding_field::SeamNodes; using winding_field::SeamSamples;
    if (surfaces.size() < 2 || first.size() + 1 != surfaces.size() || options.stride < 1 || options.seamSteps < 1 || !(step > 0)) throw std::invalid_argument("stitchWindingSurfaces: fewer than two surfaces, or not a first column per seam");
    const int64_t stride = options.stride;
    const size_t seams = first.size();
    const auto since = [](std::chrono::steady_clock::time_point from) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count(); };
    auto started = std::chrono::steady_clock::now();
    // The strips: of each first surface from `origin` to its last column; the samples of a strip: every `stride`-th point.
    std::vector<winding_field::SeamStrip> strips(seams);
    std::vector<SeamGrid> sampled(seams);
    std::vector<SeamSamples> on;
    for (const auto* s : surfaces) on.push_back({{s->rows, s->columns}, s->xyz.data(), s->valid.data()});
    for (size_t k = 0; k < seams; ++k) {
        const auto& a = *surfaces[k]; const auto& b = *surfaces[k + 1];
        if (first[k] < 0 || a.columns - first[k] < 4 * stride || a.columns - first[k] > b.columns || a.rows < 2 * stride || b.rows < 2 * stride)
            throw std::invalid_argument("stitchWindingSurfaces: surfaces " + std::to_string(k) + " and " + std::to_string(k + 1) + " do not overlap as said");
        const int64_t last = a.columns - 1, origin = last - (last - std::max<int64_t>(0, first[k] - options.pad)) / stride * stride;
        strips[k] = {{a.rows, last - origin + 1}, origin, double(origin - first[k])};
        sampled[k] = {(a.rows - 1) / stride + 1, (last - origin) / stride + 1};
    }
    // The room each seam keeps for the next one (seamKeepAway): on all of its first surface, its samples' columns
    // those of the seam's samples.
    std::vector<std::vector<float>> keeps(seams);
    std::vector<SeamGrid> keepGrid(seams);
    std::vector<int64_t> keepFrom(seams);
    for (size_t k = 0; k < seams; ++k) {
        keepFrom[k] = strips[k].origin % stride;
        keepGrid[k] = {(surfaces[k]->rows - 1) / stride + 1, (surfaces[k]->columns - 1 - keepFrom[k]) / stride + 1};
    }
    // A change of the shift over `smooth` points is held as much as it is fitted.
    const winding_field::SeamOptions seamOptions{options.seamSteps, options.seamRate, options.smooth / (2 * std::numbers::pi), step};
    // The seam cache (WindingStitchOptions::seamCache): a seam's fit is keyed by its two surfaces, their overlap and
    // the fit's options; its line by its fit's key, the next seam's (whose shared part it keeps off) and the line's
    // options; the room it keeps for the next one (seamKeepAway) by its fit's key. A seam's fit is wanted for its own
    // line and for that room.
    std::vector<winding_field::SeamOutcome> fitted(seams), solved(seams);
    std::vector<uint64_t> fitKey(seams), lineKey(seams), keepKey(seams);
    std::vector<uint8_t> fitWanted(seams, 1), fitRead(seams, 0), lineRead(seams, 0), keepRead(seams, 0), toFit(seams, 1);
    const auto cached = [&](const char* kind, uint64_t key) {
        char name[64];
        std::snprintf(name, sizeof name, "%s_%016llx.seam", kind, static_cast<unsigned long long>(key));
        return std::filesystem::path(options.seamCache) / name;
    };
    if (!options.seamCache.empty()) {
        std::filesystem::create_directories(options.seamCache);
        std::vector<uint64_t> surfaceKey(surfaces.size());
        objects::parallelFor(surfaces.size(), options.workers, [&](size_t k) {
            const auto& s = *surfaces[k];
            const uint64_t h = seamKeyBytes(s.xyz.data(), s.xyz.size() * sizeof(float), seamKey(s.columns, seamKey(s.rows, winding_field::seamCacheVersion)));
            surfaceKey[k] = seamKeyBytes(s.valid.data(), s.valid.size(), h);
        });
        for (size_t k = 0; k < seams; ++k) {
            uint64_t h = seamKey(uint64_t(1), winding_field::seamCacheVersion);
            for (const int64_t v : {int64_t(surfaceKey[k]), int64_t(surfaceKey[k + 1]), first[k], stride, options.pad, int64_t(options.seamSteps)}) h = seamKey(v, h);
            for (const double v : {options.seamRate, options.smooth, step}) h = seamKey(v, h);
            fitKey[k] = h;
        }
        for (size_t k = 0; k < seams; ++k) {
            keepKey[k] = seamKey(winding_field::seamLineVersion, seamKey(uint64_t(3), fitKey[k]));
            uint64_t h = seamKey(winding_field::seamLineVersion, seamKey(uint64_t(2), fitKey[k]));
            for (const int64_t v : {int64_t(k + 1 < seams ? keepKey[k + 1] : 0), options.seamGap, int64_t(options.seamHoles)}) h = seamKey(v, h);
            lineKey[k] = h;
        }
        objects::parallelFor(seams, options.workers, [&](size_t k) {
            lineRead[k] = readSeamOutcome(cached("line", lineKey[k]), solved[k]);
            keepRead[k] = readSeamKeep(cached("keep", keepKey[k]), keeps[k], size_t(keepGrid[k].rows * keepGrid[k].columns));
        });
        for (size_t k = 0; k < seams; ++k) fitWanted[k] = !lineRead[k] || !keepRead[k];
        objects::parallelFor(seams, options.workers, [&](size_t k) { if (fitWanted[k]) fitRead[k] = readSeamOutcome(cached("fit", fitKey[k]), fitted[k]); });
        for (size_t k = 0; k < seams; ++k) toFit[k] = fitWanted[k] && !fitRead[k];
    }
#ifdef VC_OBJECT_STORE_HAS_CUDA
    std::unique_ptr<winding_field::StitchCuda> device;
#endif
    if (options.device >= 0) {
#ifdef VC_OBJECT_STORE_HAS_CUDA
        std::vector<winding_field::SeamSurface> all;
        for (const auto* s : surfaces) all.push_back({{s->rows, s->columns}, &s->xyz, &s->valid});
        device = std::make_unique<winding_field::StitchCuda>(all, options.device);
        if (std::any_of(toFit.begin(), toFit.end(), [](uint8_t t) { return t != 0; })) {
            auto got = device->fit(strips, seamOptions, toFit);
            for (size_t k = 0; k < seams; ++k) if (toFit[k]) fitted[k] = std::move(got[k]);
        }
#else
        throw std::runtime_error("this build has no CUDA winding seams (VC_OBJECT_STORE_WITH_CUDA)");
#endif
    } else {
        objects::parallelFor(seams, options.workers, [&](size_t k) {
            if (!toFit[k]) return;
            winding_field::HostBackend host{1};
            fitted[k] = winding_field::fitSeam(host, on[k], on[k + 1], strips[k], seamOptions);
        });
    }
    if (report) report->fitSeconds = since(started);
    started = std::chrono::steady_clock::now();
    // The seams' lines, widths and cuts (seamShare): neither surface counts as placed at a cut sample (and the
    // stitched surface has no point there, FlatSection::cut). No cut is away from the surfaces' ends (it would be
    // a hole).
    std::vector<std::string> failed(seams);
    const auto each = [&](const std::function<void(size_t)>& of) {
        objects::parallelFor(seams, options.workers, [&](size_t k) {
            try { of(k); }
            catch (const std::exception& e) { failed[k] = "the seam of surfaces " + std::to_string(k) + " and " + std::to_string(k + 1) + " (of those given): " + e.what(); }
        });
        // Every seam's error, not the first one's alone.
        std::string all;
        for (const auto& f : failed) if (!f.empty()) all += (all.empty() ? "" : "\n") + f;
        if (!all.empty()) throw std::runtime_error(all);
    };
    each([&](size_t k) {
        if (!toFit[k]) return;
        winding_field::seamShared(on[k], on[k + 1], strips[k], sampled[k], stride, fitted[k]);
        if (!options.seamCache.empty()) writeSeamOutcome(cached("fit", fitKey[k]), fitted[k]);
    });
    // A seam keeps off the next one: the second surface is the next seam's first, and its map goes from this seam's
    // band to the next one's (flattenSections), so the two may not meet. A sample placed in both whose place on the
    // second surface is within `seamGap` points of the next seam's shared part (seamKeepAway: by a path over that
    // surface's points; flatKept, as flattenSections measures) counts as the second's alone (-2): neither the line
    // nor its band (seamClear) is there.
    objects::parallelFor(seams, options.workers, [&](size_t k) {
        if (keepRead[k]) return;
        keeps[k] = winding_field::seamKeepAway(on[k], keepGrid[k], keepFrom[k], stride, sampled[k], strips[k].origin, fitted[k].apart.data());
        if (!options.seamCache.empty()) writeSeamKeep(cached("keep", keepKey[k]), keeps[k]);
    });
    objects::parallelFor(seams, options.workers, [&](size_t k) {
        if (lineRead[k]) return;
        solved[k] = fitted[k];
        if (k + 1 >= seams) return;
        const double gap = double(std::max<int64_t>(0, options.seamGap));
        const SeamGrid g = sampled[k];
        const winding_field::SeamNodes nodes{strips[k].strip, 1., solved[k].shift.data()};
        for (int64_t i = 0; i < g.rows; ++i) for (int64_t j = 0; j < g.columns; ++j) {
            double& apart = solved[k].apart[size_t(i * g.columns + j)];
            if (!(apart >= 0)) continue;
            double s[2];
            nodes.at(double(i * stride), double(j * stride), s);
            const double there[2] = {double(i * stride) + s[0], double(j * stride) + strips[k].ahead + s[1]};
            if (winding_field::flatKept(keeps[k + 1].data(), keepGrid[k + 1], keepFrom[k + 1], stride, there) < gap) apart = -2;
        }
    });
    fitted.clear();
    int64_t lines = 0;
    for (size_t k = 0; k < seams; ++k) lines += !lineRead[k];
    winding_field::FlatProgress lineProgress(options.tell, "seam lines computed (the others read from the seam cache)", lines);
    std::atomic<int64_t> linesDone{0};
    each([&](size_t k) {
        if (lineRead[k]) return;
        winding_field::seamShare(sampled[k], solved[k], options.seamHoles);
        lineProgress(++linesDone);
        if (!options.seamCache.empty()) writeSeamOutcome(cached("line", lineKey[k]), solved[k]);
    });
    if (report) {
        for (size_t k = 0; k < seams; ++k) { report->fitsRead += fitRead[k]; report->fitsComputed += toFit[k]; report->linesRead += lineRead[k]; report->linesComputed += !lineRead[k]; }
    }
    if (report) report->lineSeconds = since(started);
    started = std::chrono::steady_clock::now();
    // Every section's affine map to the flat grid (in points of `step` voxels): by its mean metric on the sheet (the
    // symmetric root: its rows and columns as long and as askew as they are there), then turned and moved so that it
    // meets the section before at their seam: by least squares over the samples in the band where the stitched
    // surface goes from one to the other (each weighing as much as the two meet there: FlatSection::meet), not over
    // all they share. The middle section is neither turned nor moved.
    struct Affine { double l[2][2] = {{1, 0}, {0, 1}}, o[2] = {0, 0}; };
    const auto apply = [](const Affine& m, const double* u, double* out) { for (int x = 0; x < 2; ++x) out[x] = m.l[x][0] * u[0] + m.l[x][1] * u[1] + m.o[x]; };
    const auto after = [&](const Affine& outer, const Affine& inner) {
        Affine m;
        for (int x = 0; x < 2; ++x) {
            for (int y = 0; y < 2; ++y) m.l[x][y] = outer.l[x][0] * inner.l[0][y] + outer.l[x][1] * inner.l[1][y];
            m.o[x] = outer.l[x][0] * inner.o[0] + outer.l[x][1] * inner.o[1] + outer.o[x];
        }
        return m;
    };
    const auto inverse = [](const Affine& m) {
        const double det = m.l[0][0] * m.l[1][1] - m.l[0][1] * m.l[1][0];
        if (!(std::fabs(det) > 1e-12)) throw std::runtime_error("stitchWindingSurfaces: a section's grid does not lie on the flat one");
        Affine out;
        out.l[0][0] = m.l[1][1] / det; out.l[0][1] = -m.l[0][1] / det; out.l[1][0] = -m.l[1][0] / det; out.l[1][1] = m.l[0][0] / det;
        for (int x = 0; x < 2; ++x) out.o[x] = -(out.l[x][0] * m.o[0] + out.l[x][1] * m.o[1]);
        return out;
    };
    std::vector<winding_field::FlatSection> sections(surfaces.size());
    std::vector<std::vector<float>> shifts(seams), shares(seams), meets(seams), cuts(seams);
    std::vector<Affine> across(seams), flatOf(sections.size());
    std::vector<int> unplaced(sections.size(), 0);
    objects::parallelFor(sections.size(), options.workers, [&](size_t k) {
        const auto& s = *surfaces[k];
        double g[3] = {0, 0, 0}; int64_t count = 0;
        for (int64_t r = 0; r + 1 < s.rows; r += 2) for (int64_t c = 0; c + 1 < s.columns; c += 2) {
            const size_t n = size_t(r * s.columns + c), down = n + size_t(s.columns);
            if (!s.valid[n] || !s.valid[n + 1] || !s.valid[down]) continue;
            double u[3], v[3];
            for (size_t x = 0; x < 3; ++x) { u[x] = (double(s.xyz[3*down + x]) - double(s.xyz[3*n + x])) / step; v[x] = (double(s.xyz[3*(n + 1) + x]) - double(s.xyz[3*n + x])) / step; }
            g[0] += u[0]*u[0] + u[1]*u[1] + u[2]*u[2]; g[1] += u[0]*v[0] + u[1]*v[1] + u[2]*v[2]; g[2] += v[0]*v[0] + v[1]*v[1] + v[2]*v[2];
            ++count;
        }
        if (!count) { unplaced[k] = 1; return; }
        for (double& v : g) v /= double(count);
        const double root = std::sqrt(g[0] * g[2] - g[1] * g[1]), scale = std::sqrt(g[0] + g[2] + 2 * root);
        Affine& m = flatOf[k];
        m.l[0][0] = (g[0] + root) / scale; m.l[0][1] = m.l[1][0] = g[1] / scale; m.l[1][1] = (g[2] + root) / scale;
    });
    for (size_t k = 0; k < sections.size(); ++k) if (unplaced[k]) throw std::runtime_error("stitchWindingSurfaces: surface " + std::to_string(k) + " has no placed points");
    for (size_t k = 0; k < seams; ++k) {
        const auto& seam = solved[k];
        const SeamGrid samples = sampled[k];
        const int64_t origin = strips[k].origin;
        auto& s = sections[k];
        s.origin = origin; s.first = first[k]; s.samples = samples; s.stride = stride;
        shares[k].assign(seam.share.begin(), seam.share.end());
        meets[k].assign(seam.share.size(), 0.f);
        cuts[k].assign(seam.cut.begin(), seam.cut.end());
        for (int64_t i = 0; i < samples.rows; ++i) for (int64_t j = seam.from; j < samples.columns; ++j) {
            const size_t n = size_t(i * samples.columns + j);
            if (seam.apart[n] >= 0) meets[k][n] = float(4 * seam.share[n] * (1 - seam.share[n]));
        }
        // The second section's turn and move onto the first, both by their metrics.
        const auto both = [&](int64_t i, int64_t j, double* a, double* b) {
            const size_t n = size_t(i * samples.columns + j);
            if (!(meets[k][n] > 0)) return 0.;
            const double* shift = seam.shift.data() + 2 * (i * stride * strips[k].strip.columns + j * stride);
            const double ownA[2] = {double(i * stride), double(origin + j * stride)}, ownB[2] = {ownA[0] + shift[0], double(j * stride) + strips[k].ahead + shift[1]};
            apply(flatOf[k], ownA, a); apply(flatOf[k + 1], ownB, b);
            return double(meets[k][n]);
        };
        double mean[2][2] = {}, total = 0, a[2], b[2];
        for (int64_t i = 0; i < samples.rows; ++i) for (int64_t j = seam.from; j < samples.columns; ++j) if (const double w = both(i, j, a, b); w > 0) { for (int x = 0; x < 2; ++x) { mean[0][x] += w * a[x]; mean[1][x] += w * b[x]; } total += w; }
        if (!(total > 16)) throw std::runtime_error("stitchWindingSurfaces: seam " + std::to_string(k) + " has too few points at which the two surfaces meet");
        for (auto& of : mean) for (double& v : of) v /= total;
        double along = 0, askew = 0;
        for (int64_t i = 0; i < samples.rows; ++i) for (int64_t j = seam.from; j < samples.columns; ++j) if (const double w = both(i, j, a, b); w > 0) {
            for (int x = 0; x < 2; ++x) { a[x] -= mean[0][x]; b[x] -= mean[1][x]; }
            along += w * (b[0] * a[0] + b[1] * a[1]); askew += w * (b[0] * a[1] - b[1] * a[0]);
        }
        const double turn = std::atan2(askew, along);
        Affine& m = across[k];
        m.l[0][0] = m.l[1][1] = std::cos(turn); m.l[1][0] = std::sin(turn); m.l[0][1] = -m.l[1][0];
        for (int x = 0; x < 2; ++x) m.o[x] = mean[0][x] - m.l[x][0] * mean[1][0] - m.l[x][1] * mean[1][1];
        if (report) {
            WindingStitchSeam told;
            told.shift = {int64_t(seam.plain[0]), int64_t(seam.plain[1])}; told.shared = surfaces[k]->columns - (origin + seam.from * stride);
            const auto summary = [](std::vector<double>& d) {
                if (d.empty()) return std::array<double, 3>{};
                std::sort(d.begin(), d.end());
                return std::array<double, 3>{d[d.size() / 2], d[d.size() * 99 / 100], d.back()};
            };
            std::vector<double> all, at, widths;
            int64_t inFirst = 0, banded = 0, costly = 0;
            for (int64_t i = 0; i < samples.rows; ++i) {
                int64_t width = 0;
                double most = -1;
                for (int64_t j = seam.from; j < samples.columns; ++j) if (const size_t n = size_t(i * samples.columns + j); seam.share[n] > .05 && seam.share[n] < .95) most = std::max(most, std::max(0., seam.apart[n]));
                banded += most >= 0;
                if (most >= step) {
                    ++costly; told.costlyMost = std::max(told.costlyMost, most);
                    if (told.costlyRows[0] < 0) told.costlyRows[0] = i * stride;
                    told.costlyRows[1] = i * stride;
                }
                for (int64_t j = seam.from; j < samples.columns; ++j) {
                    const size_t n = size_t(i * samples.columns + j);
                    const bool between = seam.share[n] > .05 && seam.share[n] < .95;
                    width += between;
                    if (seam.apart[n] >= 0 || seam.apart[n] == -1) ++inFirst;
                    if (!(seam.apart[n] >= 0)) continue;
                    for (size_t x = 0; x < 2; ++x) told.warp[x] = std::max(told.warp[x], std::fabs(seam.shift[size_t(2 * (i * stride * strips[k].strip.columns + j * stride)) + x] - seam.plain[x]));
                    all.push_back(seam.apart[n]);
                    if (between) at.push_back(seam.apart[n]);
                    if (j + 1 < samples.columns) told.slope = std::max(told.slope, seam.apart[n] * std::fabs(seam.share[n + 1] - seam.share[n]) / double(stride));
                    if (i + 1 < samples.rows) told.slope = std::max(told.slope, seam.apart[n] * std::fabs(seam.share[n + size_t(samples.columns)] - seam.share[n]) / double(stride));
                }
                widths.push_back(double(width * stride));
            }
            told.matched = inFirst ? double(all.size()) / double(inFirst) : 0.;
            told.costly = banded ? double(costly) / double(banded) : 0.;
            told.cut = std::count(seam.cut.begin(), seam.cut.end(), 1); told.tight = seam.tight; told.tightRows = {seam.tightRows[0] < 0 ? -1 : seam.tightRows[0] * stride, seam.tightRows[1] < 0 ? -1 : seam.tightRows[1] * stride};
            told.apart = summary(all); told.atSeam = summary(at);
            std::sort(widths.begin(), widths.end());
            told.width = {widths.front(), widths[widths.size() / 2], widths.back()};
            // What the turn and the move leave of the two sections' difference in the band (flat points).
            double left = 0;
            for (int64_t i = 0; i < samples.rows; ++i) for (int64_t j = seam.from; j < samples.columns; ++j) if (const double w = both(i, j, a, b); w > 0) {
                double moved[2];
                apply(m, b, moved);
                left += w * ((moved[0] - a[0]) * (moved[0] - a[0]) + (moved[1] - a[1]) * (moved[1] - a[1]));
            }
            told.left = std::sqrt(left / total);
            told.rows = samples.rows; told.columns = samples.columns; told.firstColumn = origin;
            told.apartAt.assign(seam.apart.begin(), seam.apart.end()); told.shareAt.assign(seam.share.begin(), seam.share.end()); told.cutAt.assign(seam.cut.begin(), seam.cut.end());
            report->seams.push_back(std::move(told));
        }
        shifts[k].assign(seam.shift.begin(), seam.shift.end());
        solved[k] = {};
        s.shift = {strips[k].strip, 1., shifts[k].data()}; s.share = shares[k].data(); s.meet = meets[k].data(); s.cut = cuts[k].data();
        s.keep = keeps[k].data(); s.keepGrid = keepGrid[k]; s.keepFrom = keepFrom[k];
    }
    const size_t middle = sections.size() / 2;
    {
        // Chained from the middle: `turned[k]`, section k's turn and move.
        std::vector<Affine> turned(sections.size());
        for (size_t k = middle; k + 1 < sections.size(); ++k) turned[k + 1] = after(turned[k], across[k]);
        for (size_t k = middle; k-- > 0;) turned[k] = after(turned[k + 1], inverse(across[k]));
        for (size_t k = 0; k < sections.size(); ++k) flatOf[k] = after(turned[k], flatOf[k]);
    }
    // The flat grid: around all sections, and room for what the maps move by (the output is cut to where its points
    // are). A section's window: around the section, and such room.
    const auto around = [&](size_t k, double* low, double* high) {
        for (int corner = 0; corner < 4; ++corner) {
            const double u[2] = {corner & 1 ? double(surfaces[k]->rows - 1) : 0., corner & 2 ? double(surfaces[k]->columns - 1) : 0.};
            double at[2];
            apply(flatOf[k], u, at);
            for (int x = 0; x < 2; ++x) { low[x] = std::min(low[x], at[x]); high[x] = std::max(high[x], at[x]); }
        }
    };
    double low[2] = {1e300, 1e300}, high[2] = {-1e300, -1e300};
    for (size_t k = 0; k < sections.size(); ++k) around(k, low, high);
    const double margin[2] = {32 + .03 * (high[0] - low[0]), 32 + .03 * (high[1] - low[1])};
    const SeamGrid flat{int64_t(std::ceil(high[0] - low[0] + 2 * margin[0])) + 1, int64_t(std::ceil(high[1] - low[1] + 2 * margin[1])) + 1};
    for (size_t k = 0; k < sections.size(); ++k) {
        Affine& m = flatOf[k];
        for (int x = 0; x < 2; ++x) m.o[x] += margin[x] - low[x];
        const Affine back = inverse(m);
        auto& s = sections[k];
        s.on = on[k];
        for (int x = 0; x < 2; ++x) { s.back[x][0] = back.l[x][0]; s.back[x][1] = back.l[x][1]; s.backAt[x] = back.o[x]; }
        s.metric[0] = m.l[0][0] * m.l[0][0] + m.l[1][0] * m.l[1][0]; s.metric[1] = m.l[0][0] * m.l[0][1] + m.l[1][0] * m.l[1][1]; s.metric[2] = m.l[0][1] * m.l[0][1] + m.l[1][1] * m.l[1][1];
        if (report) report->metric.push_back({s.metric[0], s.metric[1], s.metric[2]});
        double from[2] = {1e300, 1e300}, to[2] = {-1e300, -1e300};
        around(k, from, to);
        const int64_t size[2] = {flat.rows, flat.columns};
        int64_t last[2];
        for (int x = 0; x < 2; ++x) {
            const double room = 64 + .03 * (to[x] - from[x]);
            s.low[x] = std::clamp<int64_t>(int64_t(std::floor(from[x] - room)), 0, size[x] - 2);
            last[x] = std::clamp<int64_t>(int64_t(std::ceil(to[x] + room)), s.low[x] + 1, size[x] - 1);
        }
        s.window = {last[0] - s.low[0] + 1, last[1] - s.low[1] + 1};
    }
    if (report) report->placeSeconds = since(started);
    started = std::chrono::steady_clock::now();
    winding_field::FlatOptions flatOptions{options.flatCell, options.flatStart, options.flatSteps, options.flatSurfaceSteps, options.flatRate, options.flatSurfaceRate, step, options.flatSmooth, int(std::min<size_t>(32, std::max<size_t>(1, options.workers))), options.flatPiece, options.flatOverlap, options.flatCoarse, options.flatRounds, options.flatSpill};
    // The flattening's memory plan, from the frame and the sections' windows alone, by the layouts the output's map
    // keeps (FlatPieces::plan; without pieces: all of the frame's points), before anything long runs: told, and an
    // array larger than a device's memory an error.
    {
        const auto gib = [](double bytes) { return std::to_string(int64_t(std::llround(bytes / double(int64_t(1) << 30)))) + " GiB"; };
        const double points = double(flat.rows) * double(flat.columns);
        std::vector<std::pair<std::string, double>> arrays;
        if (options.flatPiece > 0) arrays = winding_field::FlatPieces<winding_field::HostBackend>::plan(flat, flatOptions, sections);
        else arrays = {{"the stitched surface at the frame's points", 12 * points}, {"what each is read from", points}, {"the output's map's pyramid", 40. * 4. / 3. * points}};
        std::string told = "flatten: memory plan: the frame " + std::to_string(flat.rows) + " rows x " + std::to_string(flat.columns) + " columns (" + std::to_string(int64_t(points)) + " points);";
        double total = 0, largest = 0;
        for (const auto& [what, bytes] : arrays) { told += " " + what + " " + gib(bytes) + ";"; total += bytes; largest = std::max(largest, bytes); }
        told += " in all " + gib(total);
        if (options.tell) options.tell(told);
#ifdef VC_OBJECT_STORE_HAS_CUDA
        if (options.device >= 0) {
            double most = 0, all = double(winding_field::cudaDeviceBytes(options.device));
            for (const int d : options.flatSpill) { most = std::max(most, double(winding_field::cudaDeviceBytes(d))); all += double(winding_field::cudaDeviceBytes(d)); }
            if (options.flatSpill.empty()) most = all;
            if (largest > most || total > all) throw std::runtime_error("stitchWindingSurfaces: the flattening does not fit the devices (" + told + "; the largest device for one array " + gib(most) + ", all devices " + gib(all) + ")");
        }
#endif
        if (options.flatPlanOnly) throw std::runtime_error("stitchWindingSurfaces: stopped after the flattening's memory plan (flatPlanOnly)");
    }
    // The sections' maps' file (WindingStitchOptions::flatMapCache): keyed by every seam's line (its surfaces, the
    // next seam's room, the seam options) and the options the maps come of.
    if (!options.flatMapCache.empty()) {
        if (options.seamCache.empty()) throw std::invalid_argument("stitchWindingSurfaces: the sections' maps' cache (flatMapCache) needs the seam cache (seamCache)");
        uint64_t h = seamKey(uint64_t(4), seamKey(winding_field::seamLineVersion, winding_field::seamCacheVersion));
        for (size_t k = 0; k < seams; ++k) h = seamKey(lineKey[k], h);
        for (const int64_t v : {int64_t(surfaces.size()), options.flatCell, int64_t(options.flatSteps), int64_t(options.flatCutSeam)}) h = seamKey(v, h);
        for (const double v : {options.flatRate, options.flatSmooth, step}) h = seamKey(v, h);
        char name[64];
        std::snprintf(name, sizeof name, "maps_%016llx.flat", static_cast<unsigned long long>(h));
        std::filesystem::create_directories(options.flatMapCache);
        flatOptions.mapCache = (std::filesystem::path(options.flatMapCache) / name).string();
    }
    WindingSection out;
    SeamGrid window;
    std::vector<winding_field::FlatStage> stages;
    std::vector<winding_field::FlatMapChecked> checked;
    // Seams' samples whose places are closed or turned over, or that the pull leaves too far: cut (flatCutSeam,
    // flattenSections), told per seam and reason.
    std::vector<std::array<int64_t, 2>> seamCut(seams, {0, 0});
    std::function<void(const winding_field::FlatSamples&, int)> cutSeam;
    if (options.flatCutSeam) cutSeam = [&](const winding_field::FlatSamples& samples, int reason) {
        std::vector<int64_t> now(seams, 0);
        for (const auto& [k, n] : samples) if (cuts[size_t(k)][size_t(n)] < 1) { cuts[size_t(k)][size_t(n)] = 1; ++now[size_t(k)]; }
        std::string told;
        for (size_t k = 0; k < seams; ++k) if (now[k]) { seamCut[k][size_t(reason)] += now[k]; told += (told.empty() ? "" : ", ") + std::to_string(k) + ": " + std::to_string(now[k]); }
        if (options.tell) options.tell(std::string("WARNING: flatten: seams' places ") + (reason ? "the pull left too far from them" : "closed or turned over") + "; samples cut around them (holes), per seam (of those given): " + told);
    };
    if (options.device >= 0) {
#ifdef VC_OBJECT_STORE_HAS_CUDA
        window = device->flatten(sections, shifts, shares, meets, cuts, keeps, flat, flatOptions, stages, checked, options.tell, out.xyz, out.valid, cutSeam);
#endif
    } else {
        winding_field::HostBackend host{options.workers};
        window = winding_field::flattenSections(host, sections.data(), sections, flat, flatOptions, stages, checked, options.tell, out.xyz, out.valid, {}, cutSeam);
    }
    if (report) for (size_t k = 0; k < seams && k < report->seams.size(); ++k) {
        report->seams[k].turnedCut = seamCut[k][0]; report->seams[k].farCut = seamCut[k][1];
        for (size_t n = 0; n < cuts[k].size(); ++n) if (cuts[k][n] >= 1) report->seams[k].cutAt[n] = 1;
    }
    out.rows = window.rows; out.columns = window.columns;
    if (report) {
        report->flatSeconds = since(started);
        for (const auto& c : checked) report->maps.push_back({{c.corners[0], c.corners[1]}, {c.off[0], c.off[1]}, {c.turned[0], c.turned[1]}, {c.rows[0], c.rows[1]}, {c.columns[0], c.columns[1]}});
        for (const auto& stage : stages) report->stages.push_back({stage.spacing, stage.nodes, stage.surface, stage.steps, {stage.off[0], stage.off[1]}, {stage.apart[0], stage.apart[1]}, stage.seconds, stage.unjoined});
    }
    return out;
}

}
