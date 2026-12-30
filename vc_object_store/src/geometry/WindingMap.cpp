#include "vc_object_store/geometry/WindingMap.hpp"
#include "vc_object_store/Npz.hpp"
#include "vc_object_store/ParallelFor.hpp"
#include "geometry/WindingMapKernels.hpp"
#ifdef VC_OBJECT_STORE_HAS_CUDA
#include "geometry/WindingMapCuda.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <unordered_map>

namespace vc::geometry {

namespace {

using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
double seconds(Clock::time_point since) { return std::chrono::duration<double>(Clock::now() - since).count(); }

winding_field::MapShape shapeOf(const WindingMap& map) { return {map.pitch, map.seamAngle, map.handedness}; }

// The umbilicus smoothed along Z: X and Y every `step` voxels from `z0`.
struct SmoothAxis {
    double z0 = 0., step = 16.;
    std::vector<std::array<double, 2>> xy;
    SmoothAxis(const WindingSeam& seam, double sigma)
    {
        const auto& knots = seam.axis();
        z0 = knots.front()[2];
        const auto count = std::size_t(std::floor((knots.back()[2] - z0) / step)) + 1;
        if (count < 2) throw std::invalid_argument("winding map: the umbilicus spans less than two steps");
        std::vector<std::array<double, 2>> raw(count);
        for (std::size_t k = 0; k < count; ++k) {
            const auto r = seam.relative({0., 0., z0 + double(k) * step});
            raw[k] = {-r[0], -r[1]};
        }
        const auto reach = int64_t(std::ceil(3. * sigma / step));
        xy.resize(count);
        for (std::size_t k = 0; k < count; ++k) {
            double sum[2] = {0., 0.}, total = 0.;
            for (int64_t d = -reach; d <= reach; ++d) {
                const int64_t at = int64_t(k) + d;
                if (at < 0 || at >= int64_t(count)) continue;
                const double w = std::exp(-.5 * std::pow(double(d) * step / sigma, 2));
                sum[0] += w * raw[std::size_t(at)][0]; sum[1] += w * raw[std::size_t(at)][1]; total += w;
            }
            xy[k] = {sum[0] / total, sum[1] / total};
        }
    }
    // The point with the axis at its height taken out.
    Point straightened(const Point& p) const
    {
        const double u = std::clamp((p[2] - z0) / step, 0., double(xy.size() - 1));
        const auto k = std::min<std::size_t>(std::size_t(u), xy.size() - 2);
        const double t = u - double(k);
        return {p[0] - (xy[k][0] + t * (xy[k + 1][0] - xy[k][0])), p[1] - (xy[k][1] + t * (xy[k + 1][1] - xy[k][1])), p[2]};
    }
};

Json percentiles(std::vector<double> v)
{
    if (v.empty()) return nullptr;
    std::sort(v.begin(), v.end());
    const auto at = [&](double f) { return v[std::min(v.size() - 1, std::size_t(f * double(v.size())))]; };
    return {{"p50", at(.5)}, {"p90", at(.9)}, {"p99", at(.99)}, {"max", v.back()}};
}

// The points of each fiber: fibers numbered in order of first appearance.
struct FiberGroups {
    std::vector<std::size_t> fiberOf;
    std::vector<std::vector<std::size_t>> members;
    FiberGroups() = default;
    explicit FiberGroups(std::span<const int64_t> fiber)
    {
        std::unordered_map<int64_t, std::size_t> index;
        fiberOf.resize(fiber.size());
        for (std::size_t p = 0; p < fiber.size(); ++p) {
            fiberOf[p] = index.try_emplace(fiber[p], index.size()).first->second;
            if (fiberOf[p] == members.size()) members.emplace_back();
            members[fiberOf[p]].push_back(p);
        }
    }
};
// How far each fiber contradicts the map (WindingMapOptions::fiberFrom): the largest |rolling mean| of its points'
// signed residuals (NaN: no residual, left out), the rolling mean at a point over the points of its fiber within
// `window` voxels; sigma = 1.4826 x the median over the fibers with residuals.
struct FiberContradiction {
    std::vector<double> away;
    double sigma = 0.;
    double weight(std::size_t f, double width) const { const double z = away[f] / (width * sigma); return 1. / (1. + z * z); }
};
FiberContradiction fiberContradiction(const FiberGroups& groups, std::span<const double> xyz, std::span<const double> residual, double window, std::size_t workers)
{
    FiberContradiction out;
    out.away.assign(groups.members.size(), NAN);
    objects::parallelFor(groups.members.size(), workers, [&](std::size_t f) {
        const auto& m = groups.members[f];
        double most = NAN;
        for (const auto r : m) {
            if (std::isnan(residual[r])) continue;
            double sum = 0.;
            int64_t n = 0;
            for (const auto k : m) {
                if (std::isnan(residual[k])) continue;
                double d = 0.;
                for (int a = 0; a < 3; ++a) d += (xyz[3 * r + a] - xyz[3 * k + a]) * (xyz[3 * r + a] - xyz[3 * k + a]);
                if (d <= window * window) { sum += residual[k]; ++n; }
            }
            const double rolling = std::abs(sum / double(n));
            if (!(most >= rolling)) most = rolling;
        }
        out.away[f] = most;
    });
    std::vector<double> spread;
    for (const double a : out.away) if (!std::isnan(a)) spread.push_back(a);
    double median = 0.;
    if (!spread.empty()) {
        const auto mid = spread.begin() + std::ptrdiff_t(spread.size() / 2);
        std::nth_element(spread.begin(), mid, spread.end());
        median = *mid;
    }
    out.sigma = std::max(1e-6, 1.4826 * median);
    return out;
}

}  // namespace

std::vector<double> windingMapFiberWeights(const WindingMap& map, std::span<const double> xyz, std::span<const double> winding,
                                           std::span<const double> phase, std::span<const int64_t> fiber, const WindingMapOptions& o, Json* report)
{
    const std::size_t count = winding.size();
    if (xyz.size() != 3 * count || phase.size() != count || fiber.size() != count) throw std::invalid_argument("winding map fiber weights: point columns differ in length");
    const std::size_t workers = std::max<std::size_t>(1, o.workers);
    std::vector<double> residual(count);
    objects::parallelFor(count, workers, [&](std::size_t i) {
        residual[i] = map.residual({xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]}, winding[i], phase[i]);
    });
    const FiberGroups groups(fiber);
    const auto contradiction = fiberContradiction(groups, xyz, residual, o.fiberWindow, workers);
    std::vector<double> fiberWeight(groups.members.size()), weight(count);
    std::size_t below = 0, belowTenth = 0, lowPoints = 0;
    for (std::size_t f = 0; f < fiberWeight.size(); ++f) {
        fiberWeight[f] = std::isnan(contradiction.away[f]) ? 1. : contradiction.weight(f, o.fiberWidth);
        below += fiberWeight[f] < .5; belowTenth += fiberWeight[f] < .1;
        if (fiberWeight[f] < .5) lowPoints += groups.members[f].size();
    }
    for (std::size_t i = 0; i < count; ++i) weight[i] = fiberWeight[groups.fiberOf[i]];
    if (report) {
        const double fibers = double(std::max<std::size_t>(1, fiberWeight.size()));
        *report = {{"sigma_windings", contradiction.sigma}, {"fibers", fiberWeight.size()}, {"fibers_below_half", double(below) / fibers},
                   {"fibers_below_tenth", double(belowTenth) / fibers}, {"points_below_half", double(lowPoints) / double(std::max<std::size_t>(1, count))}};
    }
    return weight;
}

void WindingMap::index()
{
    for (int a = 0; a < 3; ++a) blocks_[std::size_t(a)] = (shape[std::size_t(a)] + 7) / 8;
    block_.assign(std::size_t(blocks_[0] * blocks_[1] * blocks_[2]), -1);
    slot_.clear();
    for (std::size_t n = 0; n < nodes.size(); ++n) {
        const int64_t p = nodes[n], i = p % shape[0], j = p / shape[0] % shape[1], k = p / (shape[0] * shape[1]);
        auto& b = block_[std::size_t(((k >> 3) * blocks_[1] + (j >> 3)) * blocks_[0] + (i >> 3))];
        if (b < 0) { b = int32_t(slot_.size() / 512); slot_.resize(slot_.size() + 512, -1); }
        slot_[std::size_t(b) * 512 + std::size_t((k & 7) << 6 | (j & 7) << 3 | (i & 7))] = int32_t(n);
    }
}

int64_t WindingMap::node(int64_t i, int64_t j, int64_t k) const
{
    if (i < 0 || j < 0 || k < 0 || i >= shape[0] || j >= shape[1] || k >= shape[2]) return -1;
    const auto b = block_[std::size_t(((k >> 3) * blocks_[1] + (j >> 3)) * blocks_[0] + (i >> 3))];
    return b < 0 ? -1 : slot_[std::size_t(b) * 512 + std::size_t((k & 7) << 6 | (j & 7) << 3 | (i & 7))];
}

bool WindingMap::canonical(const Point& x, Point& q, double* jacobian) const
{
    bool inside;
    const bool found = own(x, q, jacobian, inside);
    if (outer && (!found || !inside)) return outer->canonical(x, q, jacobian);
    return found && inside;
}

std::pair<Point, Point> WindingMap::extent() const
{
    if (outer) return outer->extent();
    Point high;
    for (std::size_t a = 0; a < 3; ++a) high[a] = origin[a] + double(shape[a] - 1) * cell;
    return {origin, high};
}

std::pair<double, double> WindingMap::heights() const
{
    const auto [lowest, highest] = std::minmax_element(values[2].begin(), values[2].end());
    std::pair<double, double> range{*lowest, *highest};
    if (outer) { const auto other = outer->heights(); range = {std::min(range.first, other.first), std::max(range.second, other.second)}; }
    return range;
}

bool WindingMap::own(const Point& x, Point& q, double* jacobian, bool& inside) const
{
    int64_t base[3];
    double f[3];
    inside = true;
    for (int a = 0; a < 3; ++a) {
        const double g = (x[a] - origin[a]) / cell;
        base[a] = std::clamp<int64_t>(int64_t(std::floor(g)), 0, shape[a] - 2);
        f[a] = g - double(base[a]);
        inside = inside && g >= 0. && g <= double(shape[a] - 1);
    }
    // The cell's corners; on a face of the cell (f = 0) the cell below on that axis serves as well (f = 1 there).
    int64_t corner[winding_field::corners];
    const auto gather = [&](const int64_t* b) {
        for (int k = 0; k < winding_field::corners; ++k)
            if ((corner[k] = node(b[0] + (k & 1), b[1] + (k >> 1 & 1), b[2] + (k >> 2 & 1))) < 0) return false;
        return true;
    };
    bool found = gather(base);
    for (int moved = 1; !found && moved < 8; ++moved) {
        int64_t b[3];
        double g[3];
        bool can = true;
        for (int a = 0; a < 3; ++a) {
            const bool down = moved >> a & 1;
            can = can && (!down || (f[a] == 0. && base[a] > 0));
            b[a] = base[a] - down; g[a] = down ? 1. : f[a];
        }
        if (can && gather(b)) { found = true; std::copy(b, b + 3, base); std::copy(g, g + 3, f); }
    }
    if (!found) {
        q = {NAN, NAN, NAN};
        if (jacobian) std::fill(jacobian, jacobian + 9, NAN);
        return false;
    }
    double w[winding_field::corners], d[winding_field::corners][3];
    winding_field::cornerWeights(f, w, d);
    q = {0., 0., 0.};
    if (jacobian) std::fill(jacobian, jacobian + 9, 0.);
    for (int k = 0; k < winding_field::corners; ++k) {
        const auto n = std::size_t(corner[k]);
        for (int c = 0; c < 3; ++c) {
            q[std::size_t(c)] += w[k] * values[std::size_t(c)][n];
            if (jacobian) for (int a = 0; a < 3; ++a) jacobian[3 * c + a] += d[k][a] * values[std::size_t(c)][n] / cell;
        }
    }
    return true;
}

void WindingMap::nearest(const Point& q, double& best, Point& x) const
{
    for (std::size_t n = 0; n < nodes.size(); ++n) {
        double d = 0.;
        for (int c = 0; c < 3; ++c) d += std::pow(values[std::size_t(c)][n] - q[std::size_t(c)], 2);
        if (d < best) {
            best = d;
            const int64_t p = nodes[n];
            x = {origin[0] + double(p % shape[0]) * cell, origin[1] + double(p / shape[0] % shape[1]) * cell,
                 origin[2] + double(p / (shape[0] * shape[1])) * cell};
        }
    }
    if (outer) outer->nearest(q, best, x);
}

double WindingMap::phase(const Point& q) const { return windingTurnPhase(q[0], q[1], seamAngle, handedness); }

double WindingMap::coil(const Point& q) const { return std::hypot(q[0], q[1]) / pitch; }

double WindingMap::coreCoil(double z) const
{
    if (core.empty()) return -HUGE_VAL;
    const double u = std::clamp((z - coreZ0) / coreStep, 0., double(core.size() - 1));
    const auto k = std::min<std::size_t>(std::size_t(u), core.size() - 1);
    return k + 1 < core.size() ? core[k] + (u - double(k)) * (core[k + 1] - core[k]) : core[k];
}

double WindingMap::residual(const Point& x, double winding, double volumePhase) const
{
    Point q;
    canonical(x, q);
    double g[3];
    return winding_field::sheetResidual(shapeOf(*this), q.data(), winding + double(offset) + volumePhase, volumePhase, g);
}

bool WindingMap::volume(const Point& q, Point& x, bool guessed) const
{
    if (!guessed) {
        double best = HUGE_VAL;
        nearest(q, best, x);
    }
    const auto miss = [&](const Point& at, Point& p, double* j) {
        canonical(at, p, j);
        return std::sqrt(std::pow(p[0] - q[0], 2) + std::pow(p[1] - q[1], 2) + std::pow(p[2] - q[2], 2));
    };
    Point p;
    double j[9], now = miss(x, p, j);
    for (int iteration = 0; iteration < 60 && now > 1e-3; ++iteration) {
        const double e[3] = {p[0] - q[0], p[1] - q[1], p[2] - q[2]};
        const double cof[9] = {j[4] * j[8] - j[5] * j[7], j[2] * j[7] - j[1] * j[8], j[1] * j[5] - j[2] * j[4],
                               j[5] * j[6] - j[3] * j[8], j[0] * j[8] - j[2] * j[6], j[2] * j[3] - j[0] * j[5],
                               j[3] * j[7] - j[4] * j[6], j[1] * j[6] - j[0] * j[7], j[0] * j[4] - j[1] * j[3]};
        const double det = j[0] * cof[0] + j[1] * cof[3] + j[2] * cof[6];
        if (!(std::abs(det) > 1e-12)) return false;
        Point d;
        for (int r = 0; r < 3; ++r) d[std::size_t(r)] = (cof[3 * r] * e[0] + cof[3 * r + 1] * e[1] + cof[3 * r + 2] * e[2]) / det;
        double length = 1.;
        for (int halving = 0;; ++halving, length *= .5) {
            if (halving == 20) return false;
            const Point trial{x[0] - length * d[0], x[1] - length * d[1], x[2] - length * d[2]};
            Point tp;
            double tj[9];
            const double next = miss(trial, tp, tj);
            if (next < now) { x = trial; p = tp; std::copy(tj, tj + 9, j); now = next; break; }
        }
    }
    Point unused;
    return now <= 1e-3 && canonical(x, unused);
}

std::vector<std::pair<Point, double>> WindingMap::leastBoundCells(std::size_t count, std::size_t workers) const
{
    // The cells of the map: by their lowest corner (a node), those whose 8 corners are all nodes.
    std::vector<double> bound(nodes.size(), HUGE_VAL);
    objects::parallelFor(nodes.size(), std::max<std::size_t>(1, workers), [&](std::size_t c) {
        const int64_t p = nodes[c], i = p % shape[0], j = p / shape[0] % shape[1], k = p / (shape[0] * shape[1]);
        double v[winding_field::mapEntries], b[winding_field::mapChecks];
        for (int corner = 0; corner < winding_field::corners; ++corner) {
            const int64_t n = node(i + (corner & 1), j + (corner >> 1 & 1), k + (corner >> 2 & 1));
            if (n < 0) return;
            for (int comp = 0; comp < 3; ++comp) v[comp * winding_field::corners + corner] = values[std::size_t(comp)][std::size_t(n)];
        }
        winding_field::cellBounds(v, cell, b, nullptr);
        bound[c] = *std::min_element(b, b + winding_field::mapChecks);
    });
    std::vector<std::size_t> order(bound.size());
    for (std::size_t c = 0; c < order.size(); ++c) order[c] = c;
    const std::size_t wanted = count;
    count = std::min<std::size_t>(count, std::size_t(std::count_if(bound.begin(), bound.end(), [](double b) { return b < HUGE_VAL; })));
    std::partial_sort(order.begin(), order.begin() + std::ptrdiff_t(count), order.end(), [&](std::size_t a, std::size_t b) { return bound[a] < bound[b]; });
    std::vector<std::pair<Point, double>> out;
    for (std::size_t n = 0; n < count; ++n) {
        const int64_t p = nodes[order[n]], i = p % shape[0], j = p / shape[0] % shape[1], k = p / (shape[0] * shape[1]);
        out.push_back({Point{origin[0] + (double(i) + .5) * cell, origin[1] + (double(j) + .5) * cell, origin[2] + (double(k) + .5) * cell}, bound[order[n]]});
    }
    if (outer) {
        // The outer map's cells that serve: those whose centre is in no cell here.
        for (const auto& cellBound : outer->leastBoundCells(std::size_t(-1), workers)) {
            Point q;
            bool inside;
            if (!(own(cellBound.first, q, nullptr, inside) && inside)) out.push_back(cellBound);
        }
        std::stable_sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
        out.resize(std::min(out.size(), wanted));
    }
    return out;
}

double WindingMap::spiralArc(double coil) const
{
    // r = pitch u, angle 2 pi u: ds = pitch sqrt(1 + (2 pi u)^2) du.
    const double x = 6.283185307179586 * coil;
    return pitch / 6.283185307179586 * .5 * (x * std::sqrt(1. + x * x) + std::asinh(x));
}

double WindingMap::spiralCoil(double arc) const
{
    double u = std::sqrt(std::max(0., arc) / (3.141592653589793 * pitch));
    for (int iteration = 0; iteration < 50; ++iteration) {
        const double step = (spiralArc(u) - arc) / (pitch * std::sqrt(1. + std::pow(6.283185307179586 * u, 2)));
        u -= step;
        if (std::abs(step) < 1e-12 * std::max(1., u)) break;
    }
    return u;
}

WindingMap::SheetGrid WindingMap::sheet(double sheet, double spacing, std::size_t workers, double heightLow, double heightHigh) const
{
    const double length = spiralArc(sheet + 1.) - spiralArc(sheet);
    const int64_t columns = std::max<int64_t>(16, int64_t(std::ceil(length / spacing))) + 1;
    std::vector<double> coils(static_cast<std::size_t>(columns));
    for (int64_t c = 0; c < columns; ++c) coils[std::size_t(c)] = c ? spiralCoil(spiralArc(sheet) + double(c) * length / double(columns - 1)) : sheet;
    const auto [lowest, highest] = heights();
    const double low = std::isnan(heightLow) ? lowest : heightLow, high = std::isnan(heightHigh) ? highest : heightHigh;
    std::vector<double> heights(std::size_t(std::ceil((high - low) / spacing - 1e-9)) + 1);
    for (std::size_t r = 0; r < heights.size(); ++r) heights[r] = low + double(r) * spacing;
    return spiral(coils, heights, workers);
}

WindingMap::SheetGrid WindingMap::spiral(const std::vector<double>& coils, const std::vector<double>& heights, std::size_t workers) const
{
    SheetGrid grid;
    grid.rows = int64_t(heights.size());
    grid.columns = int64_t(coils.size());
    grid.coils = coils;
    grid.vertices.assign(std::size_t(grid.rows * grid.columns), Point{NAN, NAN, NAN});
    objects::parallelFor(std::size_t(grid.rows), std::max<std::size_t>(1, workers), [&](std::size_t row) {
        const double z = heights[row];
        // Each point from the last one found along the row; where that fails, from the nearest node (a scan of all
        // of them: at most every 16 columns, every 4 before the row's first point, so rows beyond the map stay cheap).
        Point x;
        bool found = false;
        int64_t scanned = -16;
        for (int64_t column = 0; column < grid.columns; ++column) {
            const double coil = grid.coils[std::size_t(column)], t = coil - std::floor(coil), turn = handedness > 0 ? t : 1. - t;
            const double angle = seamAngle + 6.283185307179586 * turn, r = pitch * coil;
            const Point q{r * std::cos(angle), r * std::sin(angle), z};
            Point at = x;
            bool placed = found && volume(q, at, true);
            if (!placed && column - scanned >= (found ? 16 : 4)) { scanned = column; at = x; placed = volume(q, at, false); }
            if (placed) { x = at; found = true; if (!hollow(at, q)) grid.vertices[row * std::size_t(grid.columns) + std::size_t(column)] = at; }
        }
    });
    return grid;
}

void WindingMap::write(const std::filesystem::path& path) const
{
    using objects::npyArray;
    using objects::npyScalar;
    std::map<std::string, objects::NpyArray> arrays;
    std::string prefix;
    for (const WindingMap* m = this; m; m = m->outer.get(), prefix += "outer_") {
        std::vector<double> all;
        all.reserve(3 * m->nodes.size());
        for (const auto& v : m->values) all.insert(all.end(), v.begin(), v.end());
        arrays[prefix + "format"] = npyArray(std::vector<uint8_t>{'v', 'c', 'w', 'm', '2'});
        arrays[prefix + "origin"] = npyArray(std::vector<double>(m->origin.begin(), m->origin.end()));
        arrays[prefix + "cell"] = npyScalar(m->cell);
        arrays[prefix + "shape"] = npyArray(std::vector<int64_t>(m->shape.begin(), m->shape.end()));
        arrays[prefix + "nodes"] = npyArray(m->nodes);
        arrays[prefix + "values"] = npyArray(std::span<const double>(all), {3, int64_t(m->nodes.size())});
        arrays[prefix + "pitch"] = npyScalar(m->pitch); arrays[prefix + "offset"] = npyScalar(m->offset);
        arrays[prefix + "seam_angle"] = npyScalar(m->seamAngle); arrays[prefix + "handedness"] = npyScalar(int64_t(m->handedness));
        arrays[prefix + "core_z0"] = npyScalar(m->coreZ0); arrays[prefix + "core_step"] = npyScalar(m->coreStep);
        arrays[prefix + "core"] = npyArray(m->core);
    }
    objects::writeNpz(path, arrays);
}

WindingMap WindingMap::read(const std::filesystem::path& path)
{
    const auto a = objects::readNpz(path);
    // The outermost map first (its names have the most outer_ prefixes), each finer one on top of it.
    std::size_t depth = 0;
    for (std::string prefix = "outer_"; a.count(prefix + "format"); prefix += "outer_") ++depth;
    std::shared_ptr<const WindingMap> outer;
    for (;; --depth) {
        std::string prefix;
        for (std::size_t k = 0; k < depth; ++k) prefix += "outer_";
        const auto at = [&](const char* name) -> const objects::NpyArray& {
            const auto found = a.find(prefix + name);
            if (found == a.end()) throw std::invalid_argument(path.string() + ": not a winding map (no " + prefix + name + ")");
            return found->second;
        };
        if (at("format").values<uint8_t>() != std::vector<uint8_t>{'v', 'c', 'w', 'm', '2'}) throw std::invalid_argument(path.string() + ": not a winding map, version 2");
        WindingMap m;
        m.outer = outer;
        const auto origin = at("origin").values<double>();
        const auto shape = at("shape").values<int64_t>();
        for (int c = 0; c < 3; ++c) { m.origin[std::size_t(c)] = origin.at(std::size_t(c)); m.shape[std::size_t(c)] = shape.at(std::size_t(c)); }
        m.cell = at("cell").scalar<double>();
        m.nodes = at("nodes").values<int64_t>();
        const auto all = at("values").values<double>();
        if (all.size() != 3 * m.nodes.size()) throw std::invalid_argument(path.string() + ": values do not match the nodes");
        for (std::size_t c = 0; c < 3; ++c)
            m.values[c].assign(all.begin() + std::ptrdiff_t(c * m.nodes.size()), all.begin() + std::ptrdiff_t((c + 1) * m.nodes.size()));
        m.pitch = at("pitch").scalar<double>(); m.offset = at("offset").scalar<int64_t>(); m.seamAngle = at("seam_angle").scalar<double>();
        m.handedness = int(at("handedness").scalar<int64_t>());
        m.coreZ0 = at("core_z0").scalar<double>(); m.coreStep = at("core_step").scalar<double>(); m.core = at("core").values<double>();
        m.index();
        if (!depth) return m;
        outer = std::make_shared<const WindingMap>(std::move(m));
    }
}

std::vector<std::size_t> windingMapPoints(std::span<const double> xyz, const WindingSeam& seam, const WindingMapOptions& o)
{
    const SmoothAxis axis(seam, o.axisSmooth);
    std::vector<std::size_t> kept;
    for (std::size_t i = 0; 3 * i + 2 < xyz.size(); ++i) {
        const auto q = axis.straightened({xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]});
        if (std::hypot(q[0], q[1]) >= o.nearAxis) kept.push_back(i);
    }
    return kept;
}

WindingMap solveWindingMap(std::span<const double> xyz, std::span<const double> winding, std::span<const double> phase,
                           std::span<const int64_t> fiber, const WindingSeam& seam, const WindingMapOptions& o, Json* report)
{
    const std::size_t count = winding.size();
    if (xyz.size() != 3 * count || phase.size() != count) throw std::invalid_argument("winding map: point columns differ in length");
    if (o.cells.empty() || o.floors.empty() || o.centreBelow < 0. || (o.centreBelow > 0. && !(o.centreWindings > 0.)) || (o.floors.size() != 1 && o.floors.size() != o.cells.size()) ||
        !(o.soft > 1.) || o.maxRounds < 1 || o.coarse < 0 || o.fiberFrom < 0. || !(o.coreMargin >= 0.) || !(o.coreHeight > 0.) || o.coreRank < 1 ||
        (o.fiberFrom > 0. && (fiber.size() != count || !(o.fiberWidth > 0.) || !(o.fiberWindow >= 0.))))
        throw std::invalid_argument("winding map: invalid options");
    for (std::size_t level = 0; level < o.floors.size(); ++level)
        if (!(o.floors[level] > 0.) || (level && !(o.floors[level] < o.floors[level - 1])))
            throw std::invalid_argument("winding map: the floors must be positive and lower at every finer level");
    const auto started = Clock::now();
    const std::size_t workers = std::max<std::size_t>(1, o.workers);
    Json out = Json::object();
    const auto tell = [&](const std::string& what) { if (o.progress) o.progress(what); };

    // The start: the umbilicus taken out. The points are windingMapPoints' (one selection for the fit and its reports).
    const SmoothAxis axis(seam, o.axisSmooth);
    const auto kept = windingMapPoints(xyz, seam, o);
    if (kept.size() != count) throw std::invalid_argument("winding map: points near the umbilicus given (select with windingMapPoints)");
    if (kept.size() < 100) throw std::runtime_error("winding map: too few points away from the umbilicus");

    // Pitch: the slope of radius over winding (least squares on the start). Offset: the core's. Per height bin the
    // innermost data winding (the coreRank-th lowest winding + phase), the lowest of them put at coreMargin.
    WindingMap map;
    map.seamAngle = seam.angle();
    map.handedness = seam.handedness();
    std::vector<double> innermost;
    {
        double s[5] = {0., 0., 0., 0., 0.};  // n, sum c, sum c^2, sum r, sum r c
        double zLow = HUGE_VAL, zHigh = -HUGE_VAL;
        for (const auto i : kept) {
            const auto q = axis.straightened({xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]});
            const double r = std::hypot(q[0], q[1]), c = winding[i] + phase[i];
            s[0] += 1.; s[1] += c; s[2] += c * c; s[3] += r; s[4] += r * c;
            zLow = std::min(zLow, xyz[3 * i + 2]); zHigh = std::max(zHigh, xyz[3 * i + 2]);
        }
        const double det = s[0] * s[2] - s[1] * s[1];
        const double slope = (s[0] * s[4] - s[1] * s[3]) / det, intercept = (s[2] * s[3] - s[1] * s[4]) / det;
        if (!(slope > 0.)) throw std::runtime_error("winding map: the windings do not rise away from the umbilicus");
        map.pitch = slope;
        const auto binsZ = std::size_t(std::floor((zHigh - zLow) / o.coreHeight)) + 1;
        std::vector<std::vector<double>> lowest(binsZ);
        for (const auto i : kept) {
            auto& l = lowest[std::min(binsZ - 1, std::size_t((xyz[3 * i + 2] - zLow) / o.coreHeight))];
            l.push_back(winding[i] + phase[i]);
            std::push_heap(l.begin(), l.end());
            if (l.size() > std::size_t(o.coreRank)) { std::pop_heap(l.begin(), l.end()); l.pop_back(); }
        }
        innermost.assign(binsZ, NAN);
        for (std::size_t b = 0; b < binsZ; ++b)
            if (!lowest[b].empty()) innermost[b] = *std::max_element(lowest[b].begin(), lowest[b].end());
        for (std::size_t b = 0; b < binsZ; ++b)
            if (std::isnan(innermost[b]))
                for (std::size_t d = 1; d < binsZ; ++d) {
                    if (b >= d && !std::isnan(innermost[b - d]) && !lowest[b - d].empty()) { innermost[b] = innermost[b - d]; break; }
                    if (b + d < binsZ && !lowest[b + d].empty()) { innermost[b] = innermost[b + d]; break; }
                }
        const double least = *std::min_element(innermost.begin(), innermost.end());
        map.offset = std::llround(o.coreMargin - least);
        // The core per bin centre: the innermost data winding (canonical) less the margin.
        map.coreZ0 = zLow + .5 * o.coreHeight;
        map.coreStep = o.coreHeight;
        map.core.resize(binsZ);
        for (std::size_t b = 0; b < binsZ; ++b) map.core[b] = innermost[b] + double(map.offset) - o.coreMargin;
        std::size_t inside = 0;
        for (const auto i : kept) inside += winding[i] + phase[i] + double(map.offset) <= 0.;
        out["start"] = {{"points", count}, {"points_used", kept.size()}, {"pitch", map.pitch}, {"offset", map.offset},
                        {"radius_slope_per_winding", slope}, {"radius_intercept", intercept}, {"points_at_or_inside_coil_0", inside},
                        {"core_coil", map.core}, {"core_z0", map.coreZ0}, {"core_step", map.coreStep}};
    }
    // The points' distances from their sheets at the start.
    {
        std::vector<double> residual(kept.size());
        const auto shape = shapeOf(map);
        objects::parallelFor(kept.size(), workers, [&](std::size_t r) {
            const auto i = kept[r];
            const auto q = axis.straightened({xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]});
            double g[3];
            residual[r] = std::abs(winding_field::sheetResidual(shape, q.data(), winding[i] + double(map.offset) + phase[i], phase[i], g));
        });
        std::size_t within = 0;
        for (const double r : residual) within += r < .5;
        out["start"]["residual_windings"] = percentiles(std::move(residual));
        out["start"]["within_half_winding"] = double(within) / double(kept.size());
    }
    tell("winding map: " + std::to_string(kept.size()) + " points, pitch " + std::to_string(map.pitch) + " voxels, winding offset " +
         std::to_string(map.offset) + ", hollow core below coil " + out["start"]["core_coil"].dump() + " (per " + std::to_string(int64_t(o.coreHeight)) +
         " voxels of height), start: " + out["start"]["residual_windings"].dump() + " windings off");
    Point low{1e300, 1e300, 1e300}, high{-1e300, -1e300, -1e300};
    for (const auto i : kept)
        for (int a = 0; a < 3; ++a) { low[a] = std::min(low[a], xyz[3 * i + a]); high[a] = std::max(high[a], xyz[3 * i + a]); }

    // The levels, each on the ladder of those before it: on the device or on CPU threads.
#ifdef VC_OBJECT_STORE_HAS_CUDA
    std::unique_ptr<winding_field::MapLevelsCuda> device;
    if (o.device >= 0) device = std::make_unique<winding_field::MapLevelsCuda>(o.device);
#else
    if (o.device >= 0) throw std::runtime_error("this build has no CUDA winding map solve (VC_OBJECT_STORE_WITH_CUDA)");
#endif
    winding_field::HostBackend host{workers};
    std::vector<std::unique_ptr<winding_field::MapRung<winding_field::HostBackend>>> hostLadder;
    const auto solveLevel = [&](const winding_field::MapLevelInput& in, const winding_field::MapSolveOptions& solve, std::vector<double>& values) {
#ifdef VC_OBJECT_STORE_HAS_CUDA
        if (device) return device->solve(in, solve, values);
#endif
        return winding_field::solveMapLevel(host, in, solve, hostLadder, values);
    };
    // The levels' lattices nest: one origin, each cell half the one before.
    for (std::size_t level = 1; level < o.cells.size(); ++level)
        if (o.cells[level - 1] != 2. * o.cells[level]) throw std::invalid_argument("winding map: each level's cell must be half the one before");
    // The fibers (fiberFrom): per point its fiber, per fiber its weight (all kept: kept[r] == r).
    FiberGroups groups;
    std::vector<double> fiberWeight;
    if (o.fiberFrom > 0.) {
        groups = FiberGroups(fiber);
        fiberWeight.assign(groups.members.size(), 1.);
        out["fibers"] = groups.members.size();
    }
    std::vector<int64_t> previousKeys;
    std::array<int64_t, 3> previousShape{};
    out["levels"] = Json::array();
    for (std::size_t level = 0; level < o.cells.size(); ++level) {
        if (o.seconds > 0 && seconds(started) >= o.seconds) {
            out["stopped_at_time_limit"] = true;
            tell("winding map: the time limit (" + std::to_string(o.seconds) + " s) is up; the levels from " + std::to_string(int64_t(o.cells[level])) +
                 " voxels are not fitted");
            break;
        }
        const auto levelStarted = Clock::now();
        const double cell = o.cells[level];
        const bool centre = level > 0 && cell < o.centreBelow;
        winding_field::MapLevelInput in;
        WindingMap next = map;
        next.cell = cell;
        for (int a = 0; a < 3; ++a) {
            next.origin[std::size_t(a)] = low[a] - .5 * o.cells.front();
            next.shape[std::size_t(a)] = std::max<int64_t>(2, int64_t(std::ceil((high[a] - next.origin[std::size_t(a)]) / cell)) + 1);
        }
        // The points by cell: rows sorted by cell (in point order within it), cut into chunks of mapChunk rows.
        std::vector<int64_t> pointCell(kept.size());
        std::vector<double> pointFraction(3 * kept.size());
        objects::parallelFor(kept.size(), workers, [&](std::size_t r) {
            int64_t base[3];
            for (int a = 0; a < 3; ++a) {
                const double g = (xyz[3 * kept[r] + a] - next.origin[std::size_t(a)]) / cell;
                base[a] = std::clamp<int64_t>(int64_t(std::floor(g)), 0, next.shape[std::size_t(a)] - 2);
                pointFraction[3 * r + std::size_t(a)] = g - double(base[a]);
            }
            pointCell[r] = (base[2] * next.shape[1] + base[1]) * next.shape[0] + base[0];
        });
        // The cells: those within margin (at least 2 cells) of a cell with points, and of those only the ones inside a
        // cell of the coarser level (by dilation of the cells with points, one axis after the other).
        const int64_t cs[3] = {next.shape[0] - 1, next.shape[1] - 1, next.shape[2] - 1};
        std::vector<uint8_t> active(std::size_t(cs[0] * cs[1] * cs[2]), 0);
        for (const auto key : pointCell) {
            const int64_t i = key % next.shape[0], j = key / next.shape[0] % next.shape[1], k = key / (next.shape[0] * next.shape[1]);
            active[std::size_t((k * cs[1] + j) * cs[0] + i)] = 1;
        }
        if (centre) std::fill(active.begin(), active.end(), uint8_t(1));  // (every cell inside the coarser level's, below)
        else {
            const int64_t reach = std::max<int64_t>(2, int64_t(std::ceil(o.margin / cell)));
            const int64_t stride[3] = {1, cs[0], cs[0] * cs[1]};
            for (int a = 0; a < 3; ++a) {
                const int64_t lines = cs[0] * cs[1] * cs[2] / cs[a];
                std::vector<uint8_t> was = active;
                objects::parallelFor(std::size_t(lines), workers, [&](std::size_t line) {
                    // the line along axis a through the cell (u, v) of the other two axes
                    const int other[2] = {a == 0 ? 1 : 0, a == 2 ? 1 : 2};
                    const int64_t u = int64_t(line) % cs[other[0]], v = int64_t(line) / cs[other[0]];
                    const int64_t first = u * stride[other[0]] + v * stride[other[1]];
                    int64_t seen = -1;  // the last set cell at or before t
                    std::vector<int64_t> ahead(std::size_t(cs[a]), -1);  // the first set cell at or after t
                    for (int64_t t = cs[a] - 1, upcoming = -1; t >= 0; --t) {
                        if (was[std::size_t(first + t * stride[a])]) upcoming = t;
                        ahead[std::size_t(t)] = upcoming;
                    }
                    for (int64_t t = 0; t < cs[a]; ++t) {
                        if (was[std::size_t(first + t * stride[a])]) seen = t;
                        const bool near = (seen >= 0 && t - seen <= reach) || (ahead[std::size_t(t)] >= 0 && ahead[std::size_t(t)] - t <= reach);
                        active[std::size_t(first + t * stride[a])] = near;
                    }
                });
            }
        }
        if (level > 0) {
            const int64_t ps[3] = {previousShape[0] - 1, previousShape[1] - 1, previousShape[2] - 1};
            std::vector<uint8_t> parent(std::size_t(ps[0] * ps[1] * ps[2]), 0);
            for (const auto key : previousKeys) {
                const int64_t i = key % previousShape[0], j = key / previousShape[0] % previousShape[1], k = key / (previousShape[0] * previousShape[1]);
                parent[std::size_t((k * ps[1] + j) * ps[0] + i)] = 1;
            }
            objects::parallelFor(std::size_t(cs[2]), workers, [&](std::size_t k) {
                for (int64_t j = 0; j < cs[1]; ++j)
                    for (int64_t i = 0; i < cs[0]; ++i) {
                        auto& on = active[std::size_t((int64_t(k) * cs[1] + j) * cs[0] + i)];
                        const int64_t pi = i >> 1, pj = j >> 1, pk = int64_t(k) >> 1;
                        on = on && pi < ps[0] && pj < ps[1] && pk < ps[2] && parent[std::size_t((pk * ps[1] + pj) * ps[0] + pi)];
                    }
            });
        }
        // A centre level: of those, the cells whose centre is less than centreWindings outside the innermost data
        // winding at its height, in the coarser map.
        if (centre)
            objects::parallelFor(std::size_t(cs[2]), workers, [&](std::size_t k) {
                for (int64_t j = 0; j < cs[1]; ++j)
                    for (int64_t i = 0; i < cs[0]; ++i) {
                        auto& on = active[std::size_t((int64_t(k) * cs[1] + j) * cs[0] + i)];
                        if (!on) continue;
                        const Point p{next.origin[0] + (double(i) + .5) * cell, next.origin[1] + (double(j) + .5) * cell, next.origin[2] + (double(k) + .5) * cell};
                        Point q;
                        map.canonical(p, q);
                        on = map.coil(q) < map.coreCoil(p[2]) + o.coreMargin + o.centreWindings;
                    }
            });
        std::vector<int64_t> cellKeys;
        std::vector<uint8_t> nodeOn(std::size_t(next.shape[0] * next.shape[1] * next.shape[2]), 0);
        for (int64_t k = 0; k < cs[2]; ++k)
            for (int64_t j = 0; j < cs[1]; ++j)
                for (int64_t i = 0; i < cs[0]; ++i) {
                    if (!active[std::size_t((k * cs[1] + j) * cs[0] + i)]) continue;
                    cellKeys.push_back((k * next.shape[1] + j) * next.shape[0] + i);
                    for (int corner = 0; corner < winding_field::corners; ++corner)
                        nodeOn[std::size_t(((k + (corner >> 2 & 1)) * next.shape[1] + j + (corner >> 1 & 1)) * next.shape[0] + i + (corner & 1))] = 1;
                }
        // The nodes: the corners of those cells.
        std::vector<winding_field::Place> placed;
        for (std::size_t n = 0; n < nodeOn.size(); ++n) if (nodeOn[n]) placed.push_back(winding_field::Place(n));
        const int64_t nodes = int64_t(placed.size()), slots = nodes + 1;
        {
            const int64_t box[3] = {next.shape[0], next.shape[1], next.shape[2]};
            in.place(box, placed);
        }
        if (placed.empty()) throw std::runtime_error("winding map: the " + std::to_string(int64_t(cell)) + "-voxel level has no cells");
        next.nodes.assign(placed.begin(), placed.end());
        next.index();
        // A centre level's border: the nodes at a cell that is not the level's but in the coarser map, which serves
        // there, keep their start (the coarser map's value).
        std::size_t fixedNodes = 0;
        if (centre) {
            in.fixed.assign(placed.size() + 1, 0);
            objects::parallelFor(placed.size(), workers, [&](std::size_t n) {
                const int64_t d = placed[n], i = d % next.shape[0], j = d / next.shape[0] % next.shape[1], k = d / (next.shape[0] * next.shape[1]);
                for (int corner = 0; corner < winding_field::corners && !in.fixed[n]; ++corner) {
                    const int64_t ci = i - (corner & 1), cj = j - (corner >> 1 & 1), ck = k - (corner >> 2 & 1);
                    if (ci < 0 || cj < 0 || ck < 0 || ci >= cs[0] || cj >= cs[1] || ck >= cs[2] || active[std::size_t((ck * cs[1] + cj) * cs[0] + ci)]) continue;
                    Point q;
                    map.canonical({next.origin[0] + (double(ci) + .5) * cell, next.origin[1] + (double(cj) + .5) * cell, next.origin[2] + (double(ck) + .5) * cell}, q);
                    in.fixed[n] = !std::isnan(q[0]);
                }
            });
            for (const auto f : in.fixed) fixedNodes += f != 0;
        }
        in.lattice.cell = cell;
        for (int a = 0; a < 3; ++a) { in.lattice.origin[a] = next.origin[std::size_t(a)]; in.lattice.shape[a] = next.shape[std::size_t(a)]; }
        // The start: the umbilicus taken out on the first level, the coarser map after it.
        in.start.assign(std::size_t(3 * slots), 0.);
        objects::parallelFor(std::size_t(nodes), workers, [&](std::size_t n) {
            const int64_t d = placed[n], i = d % next.shape[0], j = d / next.shape[0] % next.shape[1], k = d / (next.shape[0] * next.shape[1]);
            const Point p{next.origin[0] + double(i) * cell, next.origin[1] + double(j) * cell, next.origin[2] + double(k) * cell};
            Point q;
            if (level == 0) q = axis.straightened(p);
            else if (!map.canonical(p, q) && std::isnan(q[0])) throw std::logic_error("winding map: a node outside the coarser level's cells");
            for (int c = 0; c < 3; ++c) in.start[std::size_t(c * slots) + n] = q[std::size_t(c)];
        });
        // The rows: the points in the level's cells (all of them, but on a centre level).
        const auto cells = cellKeys.size();
        std::vector<std::size_t> cellOf(kept.size()), cellStart(cells + 1, 0);
        objects::parallelFor(kept.size(), workers, [&](std::size_t r) {
            const auto at = std::lower_bound(cellKeys.begin(), cellKeys.end(), pointCell[r]);
            cellOf[r] = at != cellKeys.end() && *at == pointCell[r] ? std::size_t(at - cellKeys.begin()) : cells;
        });
        std::size_t rows = 0;
        for (std::size_t r = 0; r < kept.size(); ++r) if (cellOf[r] < cells) { ++cellStart[cellOf[r] + 1]; ++rows; }
        if (!centre && rows != kept.size()) throw std::logic_error("winding map: a point outside the level's cells");
        if (!rows) throw std::runtime_error("winding map: the " + std::to_string(int64_t(cell)) + "-voxel level has no points");
        for (std::size_t c = 0; c < cells; ++c) cellStart[c + 1] += cellStart[c];
        in.rowCell.resize(rows); in.fraction.resize(3 * rows); in.target.resize(rows); in.phase.resize(rows);
        std::vector<std::size_t> rowPoint(rows);
        {
            auto cursor = cellStart;
            for (std::size_t r = 0; r < kept.size(); ++r) {
                if (cellOf[r] == cells) continue;
                const std::size_t row = cursor[cellOf[r]]++;
                rowPoint[row] = r;
                in.rowCell[row] = winding_field::Index(cellOf[r]);
                for (int a = 0; a < 3; ++a) in.fraction[3 * row + std::size_t(a)] = pointFraction[3 * r + std::size_t(a)];
                in.target[row] = winding[kept[r]] + double(map.offset) + phase[kept[r]];
                in.phase[row] = phase[kept[r]];
            }
        }
        in.cellChunk.assign(1, 0);
        in.chunkStart.assign(1, 0);
        for (std::size_t c = 0; c < cells; ++c) {
            for (std::size_t row = cellStart[c]; row < cellStart[c + 1]; row += winding_field::mapChunk)
                in.chunkStart.push_back(winding_field::Index(std::min(row + winding_field::mapChunk, cellStart[c + 1])));
            in.cellChunk.push_back(winding_field::Index(in.chunkStart.size() - 1));
        }
        // The coarser level's cells: the cells here inside each (the lattices nest, node 2 i here is node i there).
        if (level > 0) {
            in.children.assign(previousKeys.size() * winding_field::corners, -1);
            for (std::size_t c = 0; c < previousKeys.size(); ++c) {
                const int64_t key = previousKeys[c], i = key % previousShape[0], j = key / previousShape[0] % previousShape[1],
                              k = key / (previousShape[0] * previousShape[1]);
                for (int child = 0; child < winding_field::corners; ++child) {
                    const int64_t fine = ((2 * k + (child >> 2 & 1)) * next.shape[1] + 2 * j + (child >> 1 & 1)) * next.shape[0] + 2 * i + (child & 1);
                    const auto at = std::lower_bound(cellKeys.begin(), cellKeys.end(), fine);
                    if (at != cellKeys.end() && *at == fine) in.children[c * winding_field::corners + std::size_t(child)] = winding_field::Index(at - cellKeys.begin());
                }
            }
        }
        // The cells' entries, and transposed.
        in.cellNode.resize(cells * winding_field::mapEntries);
        std::vector<std::vector<winding_field::Index>> slotsOf(std::size_t(3 * slots));
        for (std::size_t c = 0; c < cells; ++c) {
            const int64_t key = cellKeys[c], i = key % next.shape[0], j = key / next.shape[0] % next.shape[1], k = key / (next.shape[0] * next.shape[1]);
            for (int comp = 0; comp < 3; ++comp)
                for (int corner = 0; corner < winding_field::corners; ++corner) {
                    const int64_t node = next.node(i + (corner & 1), j + (corner >> 1 & 1), k + (corner >> 2 & 1));
                    const auto entry = winding_field::Index(comp * slots + node), slot = winding_field::Index(c * winding_field::mapEntries + std::size_t(comp * winding_field::corners + corner));
                    in.cellNode[std::size_t(slot)] = entry;
                    slotsOf[std::size_t(entry)].push_back(slot);
                }
        }
        in.touchedStart.push_back(0);
        for (std::size_t e = 0; e < slotsOf.size(); ++e) {
            if (slotsOf[e].empty()) continue;
            in.touchedNode.push_back(winding_field::Index(e));
            in.entrySlot.insert(in.entrySlot.end(), slotsOf[e].begin(), slotsOf[e].end());
            in.touchedStart.push_back(winding_field::Index(in.entrySlot.size()));
        }

        // The hollow core: the cells whose corners all lie, in the start map, below the core coil at their height.
        std::size_t hollow = 0;
        {
            in.hollow.assign(cells, 0);
            objects::parallelFor(cells, workers, [&](std::size_t c) {
                const int64_t key = cellKeys[c], i = key % next.shape[0], j = key / next.shape[0] % next.shape[1], k = key / (next.shape[0] * next.shape[1]);
                const double limit = map.coreCoil(next.origin[2] + (double(k) + .5) * cell);
                bool all = true;
                for (int corner = 0; corner < winding_field::corners && all; ++corner) {
                    const int64_t node = next.node(i + (corner & 1), j + (corner >> 1 & 1), k + (corner >> 2 & 1));
                    all = std::hypot(in.start[std::size_t(node)], in.start[std::size_t(slots + node)]) / map.pitch < limit;
                }
                in.hollow[c] = all;
            });
            for (const auto h : in.hollow) hollow += h;
            tell("winding map " + std::to_string(int64_t(cell)) + "-voxel level: " + std::to_string(cells) + " cells (" +
                 std::to_string(100. * double(cells) / double(cs[0] * cs[1] * cs[2])) + " % of the box), " + std::to_string(nodes) + " nodes" +
                 (centre ? " (the centre only: " + std::to_string(100. * double(fixedNodes) / double(nodes)) + " % of them fixed on its border, " +
                           std::to_string(100. * double(rows) / double(kept.size())) + " % of the points)" : std::string()) + "; " +
                 std::to_string(100. * double(hollow) / double(cells)) + " % of the cells in the hollow core");
        }
        tell("winding map " + std::to_string(int64_t(cell)) + "-voxel level: built on the host in " + std::to_string(seconds(levelStarted)) + " s");
        winding_field::MapSolveOptions solve;
        solve.shape = shapeOf(map);
        const double p2 = map.pitch * map.pitch;
        // (per node and cell of the whole box: the same weight per node and cell however much of the box is placed)
        const double boxNodes = double(next.shape[0] * next.shape[1] * next.shape[2]), boxCells = double(cs[0] * cs[1] * cs[2]);
        solve.bend = o.bend / (p2 * boxNodes) * (o.bendFrom > 0. && cell < o.bendFrom ? std::pow(o.bendFrom / cell, o.bendPower) : 1.);
        solve.anchor = o.anchor / (p2 * boxNodes);
        solve.rowWeight = 1. / double(kept.size());
        solve.barrierWeight = o.barrier / (double(winding_field::mapChecks) * boxCells);
        solve.huber = o.huber;
        solve.floor = o.floors.size() == 1 ? std::ldexp(o.floors[0], -int(level)) : o.floors[level]; solve.soft = o.soft * solve.floor;
        solve.maxRounds = o.maxRounds; solve.coarse = o.coarse; solve.converge = o.converge; solve.iterations = o.iterations; solve.tolerance = o.tolerance;
        solve.progress = o.progress;
        Json weighed;
        if (o.fiberFrom > 0. && cell <= o.fiberFrom)
            solve.reweigh = [&](const std::vector<double>& residual, std::vector<double>& factor) {
                const std::size_t fibers = fiberWeight.size(), rows = residual.size();
                std::vector<double> number(fibers, 0.), pointResidual(count, NAN);
                for (std::size_t row = 0; row < rows; ++row) {
                    number[groups.fiberOf[rowPoint[row]]] += 1.;
                    pointResidual[rowPoint[row]] = residual[row];
                }
                const auto contradiction = fiberContradiction(groups, xyz, pointResidual, o.fiberWindow, workers);
                const double sigma = contradiction.sigma;
                std::size_t below = 0, belowTenth = 0;
                double lowPoints = 0.;
                for (std::size_t f = 0; f < fibers; ++f) {
                    if (!(number[f] > 0.)) continue;
                    fiberWeight[f] = .5 * (fiberWeight[f] + contradiction.weight(f, o.fiberWidth));
                    below += fiberWeight[f] < .5; belowTenth += fiberWeight[f] < .1;
                    if (fiberWeight[f] < .5) lowPoints += number[f];
                }
                factor.resize(rows);
                for (std::size_t row = 0; row < rows; ++row) factor[row] = fiberWeight[groups.fiberOf[rowPoint[row]]];
                weighed = {{"sigma_windings", sigma}, {"fibers_below_half", below}, {"fibers_below_tenth", belowTenth},
                           {"points_below_half", lowPoints / double(rows)}};
                tell("winding map " + std::to_string(int64_t(cell)) + "-voxel level, fiber weights: sigma " + std::to_string(sigma) + " windings; " +
                     std::to_string(100. * double(below) / double(fibers)) + " % of the fibers below 1/2 (" + std::to_string(100. * lowPoints / double(rows)) +
                     " % of the points), " + std::to_string(100. * double(belowTenth) / double(fibers)) + " % below 1/10");
            };
        // (the fit's remaining time, from the start of this level's solve)
        solve.seconds = o.seconds > 0 ? std::max(1e-9, o.seconds - seconds(started)) : 0.;
        std::vector<double> values;
        const auto outcome = solveLevel(in, solve, values);
        for (int c = 0; c < 3; ++c)
            next.values[std::size_t(c)].assign(values.begin() + c * slots, values.begin() + c * slots + nodes);
        previousKeys = std::move(cellKeys);
        previousShape = next.shape;
        if (centre) next.outer = std::make_shared<const WindingMap>(std::move(map));
        map = std::move(next);
        const auto measured = Clock::now();
        // The points' distances from their sheets.
        std::vector<double> residual(kept.size());
        objects::parallelFor(kept.size(), workers, [&](std::size_t r) {
            const auto i = kept[r];
            residual[r] = std::abs(map.residual({xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]}, winding[i], phase[i]));
        });
        std::size_t within = 0;
        for (const double r : residual) within += r < .5;
        out["levels"].push_back({{"cell", cell}, {"bend_weight", solve.bend}, {"shape", map.shape}, {"cells", cells}, {"centre", centre}, {"points", rows}, {"fixed_nodes", fixedNodes}, {"hollow_cells", hollow}, {"rounds", outcome.rounds}, {"converged", outcome.converged},
                                 {"cg_iterations", outcome.iterations}, {"unsolved_steps", outcome.unsolved}, {"energy", outcome.energy}, {"least_determinant_bound", outcome.leastDet}, {"floor", solve.floor},
                                 {"residual_windings", percentiles(residual)}, {"within_half_winding", double(within) / double(kept.size())},
                                 {"fiber_weights", weighed}, {"start_seconds", outcome.startSeconds}, {"solve_seconds", outcome.solveSeconds}, {"seconds", seconds(levelStarted)}});
        const Json error = percentiles(residual);
        tell("winding map: " + std::to_string(int64_t(cell)) + "-voxel level " + (outcome.converged ? "converged" : "NOT converged") + " in " +
             std::to_string(outcome.rounds) + " rounds and " + std::to_string(outcome.passes) + " region passes, " + std::to_string(seconds(levelStarted)) + " s (residuals " + std::to_string(seconds(measured)) +
             " s); |residual| in windings: median " + std::to_string(error["p50"].get<double>()) + ", p90 " + std::to_string(error["p90"].get<double>()) +
             ", p99 " + std::to_string(error["p99"].get<double>()) + ", max " + std::to_string(error["max"].get<double>()) + "; " +
             std::to_string(100. * double(within) / double(kept.size())) + " % within half a winding of their sheet");
        if (o.levelDone) {
            std::vector<double> pointWeight;
            if (o.fiberFrom > 0. && cell <= o.fiberFrom) {
                pointWeight.assign(count, 1.);
                for (std::size_t r = 0; r < kept.size(); ++r) pointWeight[kept[r]] = fiberWeight[groups.fiberOf[r]];
            }
            o.levelDone(map, cell, pointWeight);
        }
    }
    out["seconds"] = seconds(started);
    if (report) *report = out;
    return map;
}

}  // namespace vc::geometry
