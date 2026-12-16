#include "vc_object_store/objects/FiberGraphRegion.hpp"
#include <atomic>
#include "vc_object_store/objects/FiberGraphSolveExtension.hpp"
#include "vc_object_store/objects/FiberStripSamples.hpp"
#include "vc_object_store/objects/ObjectCollection.hpp"
#include "vc_object_store/ParallelFor.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace vc::objects {
namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
// A region read reaches one strip sample spacing beyond its radius, so a crossing inside keeps both neighbouring
// samples.
constexpr double kStripMargin = 64.;

using Vec3 = std::array<double, 3>;

Vec3 midpoint(const std::array<double, 6>& p) { return {(p[0] + p[3]) * .5, (p[1] + p[4]) * .5, (p[2] + p[5]) * .5}; }

// Eigenvector of the largest eigenvalue of a symmetric 3x3 matrix (cyclic Jacobi).
Vec3 principalAxis(std::array<double, 9> a)
{
    std::array<double, 9> v{1, 0, 0, 0, 1, 0, 0, 0, 1};
    for (int sweep = 0; sweep < 32; ++sweep) {
        const double off = a[1] * a[1] + a[2] * a[2] + a[5] * a[5];
        if (off < 1e-30) break;
        for (const auto [p, q] : {std::pair{0, 1}, std::pair{0, 2}, std::pair{1, 2}}) {
            const double apq = a[3 * p + q];
            if (std::abs(apq) < 1e-300) continue;
            const double theta = (a[3 * q + q] - a[3 * p + p]) / (2. * apq);
            const double t = (theta >= 0 ? 1. : -1.) / (std::abs(theta) + std::sqrt(theta * theta + 1.));
            const double c = 1. / std::sqrt(t * t + 1.), s = t * c;
            for (int k = 0; k < 3; ++k) {
                const double akp = a[3 * k + p], akq = a[3 * k + q];
                a[3 * k + p] = c * akp - s * akq;
                a[3 * k + q] = s * akp + c * akq;
            }
            for (int k = 0; k < 3; ++k) {
                const double apk = a[3 * p + k], aqk = a[3 * q + k];
                a[3 * p + k] = c * apk - s * aqk;
                a[3 * q + k] = s * apk + c * aqk;
            }
            for (int k = 0; k < 3; ++k) {
                const double vkp = v[3 * k + p], vkq = v[3 * k + q];
                v[3 * k + p] = c * vkp - s * vkq;
                v[3 * k + q] = s * vkp + c * vkq;
            }
        }
    }
    int best = 0;
    for (int k = 1; k < 3; ++k)
        if (a[4 * k] > a[4 * best]) best = k;
    return {v[best], v[3 + best], v[6 + best]};
}

// The box as balls of radius step * sqrt(3) / 2 around a grid of step voxels.
constexpr double kBoxStep = 256.;
std::vector<std::array<double, 3>> boxQuery(const FiberBox& box)
{
    for (int a = 0; a < 3; ++a)
        if (!(box.lo[a] < box.hi[a])) throw std::invalid_argument("box needs lo < hi on every axis");
    std::vector<std::array<double, 3>> query;
    std::array<int, 3> count{};
    for (int a = 0; a < 3; ++a) count[a] = std::max(1, int(std::ceil((box.hi[a] - box.lo[a]) / kBoxStep)));
    for (int z = 0; z < count[2]; ++z)
        for (int y = 0; y < count[1]; ++y)
            for (int x = 0; x < count[0]; ++x)
                query.push_back({box.lo[0] + kBoxStep * (x + .5), box.lo[1] + kBoxStep * (y + .5), box.lo[2] + kBoxStep * (z + .5)});
    return query;
}
const double kBoxRadius = kBoxStep * std::sqrt(3.) / 2 + kStripMargin;

}  // namespace

std::vector<FiberGraphUuid> stripFibersInBox(const ObjectCollection& store, const CollectionTxn& txn, const FiberBox& box)
{
    const StripSampleReader reader(store, txn, selectFiberGraphRun(store, txn, "constraint_extraction", std::nullopt));
    const auto ordinals = reader.fibersNear(boxQuery(box), kBoxRadius);
    auto fibers = reader.fiberUuids(ordinals);
    std::sort(fibers.begin(), fibers.end());
    fibers.erase(std::unique(fibers.begin(), fibers.end()), fibers.end());
    return fibers;
}

namespace {
// The point at `arc` linearly between the samples around it (ascending arcs); false outside them.
template <class Samples>
bool pointAt(const Samples& f, const double arc, double* out)
{
    if (f.size() < 2 || arc < f.front().arc || arc > f.back().arc) return false;
    const auto j = size_t(std::lower_bound(f.begin(), f.end(), arc, [](const auto& s, double a) { return s.arc < a; }) - f.begin());
    const size_t j1 = std::min(f.size() - 1, std::max<size_t>(j, 1)), j0 = j1 - 1;
    const double t = f[j1].arc > f[j0].arc ? (arc - f[j0].arc) / (f[j1].arc - f[j0].arc) : 0.;
    for (int a = 0; a < 3; ++a) out[a] = f[j0].point[a] + t * (f[j1].point[a] - f[j0].point[a]);
    return true;
}
}  // namespace

std::vector<std::array<double, 6>> crossingStripPoints(const ObjectCollection& store, const CollectionTxn& txn,
    std::span<const FiberGraphUuid> fibers, std::span<const std::array<int64_t, 2>> endpoints,
    std::span<const std::array<double, 2>> arcs, const FiberBox* box, const size_t workers)
{
    if (endpoints.size() != arcs.size()) throw std::invalid_argument("crossing endpoints and arcs differ in length");
    for (const auto& ends : endpoints)
        for (const auto fiber : ends)
            if (fiber < 0 || size_t(fiber) >= fibers.size()) throw std::invalid_argument("crossing endpoint out of range");
    const StripSampleReader reader(store, txn, selectFiberGraphRun(store, txn, "constraint_extraction", std::nullopt));
    std::vector<std::array<double, 6>> out(endpoints.size());
    const auto each = [&](const auto& point) {
        parallelFor((endpoints.size() + 65535) / 65536, std::max<size_t>(1, workers), [&](size_t task) {
            for (size_t e = task * 65536; e < std::min(endpoints.size(), (task + 1) * 65536); ++e) {
                out[e].fill(kNaN);
                for (int side = 0; side < 2; ++side) point(size_t(endpoints[e][side]), arcs[e][side], out[e].data() + 3 * side);
            }
        });
    };
    if (box) {
        // The samples in the box's cells, as pieces per fiber.
        const auto pieces = reader.region(boxQuery(*box), kBoxRadius, std::max<size_t>(1, workers));
        std::vector<std::vector<uint32_t>> fiberPieces(fibers.size());
        for (size_t k = 0; k < pieces.size(); ++k) {
            const auto at = std::lower_bound(fibers.begin(), fibers.end(), pieces[k].samples.fiber);
            if (at != fibers.end() && *at == pieces[k].samples.fiber) fiberPieces[size_t(at - fibers.begin())].push_back(uint32_t(k));
        }
        each([&](size_t fiber, double arc, double* to) {
            for (const auto k : fiberPieces[fiber])
                if (pointAt(pieces[k].samples.samples, arc, to)) return;
        });
        return out;
    }
    // Every sample of the fibers: arc and point, fiber k's at [begin[k], begin[k + 1]) of one array, decoded in place.
    struct Sample { double arc; std::array<double, 3> point; };
    const auto index = reader.index(std::max<size_t>(1, workers));
    std::vector<int64_t> slot(index.size(), -1);
    std::vector<size_t> begin(fibers.size() + 1, 0);
    for (size_t k = 0; k < fibers.size(); ++k) {
        if (const auto o = reader.ordinal(fibers[k])) {
            slot[*o] = int64_t(k);
            begin[k + 1] = index[*o].count;
        }
        begin[k + 1] += begin[k];
    }
    std::vector<Sample> flat(begin.back());
    std::vector<std::atomic<uint32_t>> written(fibers.size());
    std::atomic<bool> bad{false};
    reader.forEachStretch(std::max<size_t>(1, workers), [&](uint32_t o, uint32_t first, std::span<const StripSample> samples, std::span<const float>) {
        if (o >= slot.size() || slot[o] < 0) return;
        const auto k = size_t(slot[o]);
        if (first + samples.size() > begin[k + 1] - begin[k]) { bad = true; return; }
        for (size_t i = 0; i < samples.size(); ++i) flat[begin[k] + first + i] = {samples[i].arc, samples[i].point};
        written[k] += uint32_t(samples.size());
    });
    for (size_t k = 0; k < fibers.size() && !bad; ++k) bad = written[k] != begin[k + 1] - begin[k];
    if (bad) throw std::runtime_error("crossing points: a fiber's strip samples do not tile it");
    each([&](size_t fiber, double arc, double* to) {
        pointAt(std::span<const Sample>(flat.data() + begin[fiber], begin[fiber + 1] - begin[fiber]), arc, to);
    });
    return out;
}

FiberDilatedGrid::FiberDilatedGrid(const FiberUint8Grid& grid, const int dilate, const size_t workers)
    : values_(grid.values.begin(), grid.values.end()), shape_(grid.shape), origin_(grid.origin), cell_(grid.cell)
{
    const auto [nz, ny, nx] = shape_;
    if (nz < 0 || ny < 0 || nx < 0 || size_t(nz * ny * nx) != grid.values.size())
        throw std::invalid_argument("grid values do not match its shape");
    if (!(cell_ > 0.)) throw std::invalid_argument("grid cell must be positive");
    if (dilate < 0) throw std::invalid_argument("dilate must be >= 0");
    // separable max filter of radius `dilate` along x, y, z
    const std::array<int64_t, 3> stride{ny * nx, nx, 1}, length{nz, ny, nx};
    for (int axis = 2; axis >= 0 && dilate > 0; --axis) {
        const auto source = values_;
        parallelFor((source.size() + 65535) / 65536, std::max<size_t>(1, workers), [&](size_t task) {
            for (size_t i = task * 65536; i < std::min(source.size(), (task + 1) * 65536); ++i) {
                const int64_t c = (int64_t(i) / stride[axis]) % length[axis];
                uint8_t m = 0;
                for (int64_t d = std::max<int64_t>(-dilate, -c); d <= std::min<int64_t>(dilate, length[axis] - 1 - c); ++d)
                    m = std::max(m, source[size_t(int64_t(i) + d * stride[axis])]);
                values_[i] = m;
            }
        });
    }
}

uint8_t FiberDilatedGrid::at(const std::array<double, 3>& x) const
{
    if (!std::isfinite(x[0]) || !std::isfinite(x[1]) || !std::isfinite(x[2])) return 0;
    const int64_t t[3] = {int64_t(std::floor((x[2] - origin_[2]) / cell_)), int64_t(std::floor((x[1] - origin_[1]) / cell_)),
                          int64_t(std::floor((x[0] - origin_[0]) / cell_))};
    if (t[0] < 0 || t[0] >= shape_[0] || t[1] < 0 || t[1] >= shape_[1] || t[2] < 0 || t[2] >= shape_[2]) return 0;
    return values_[size_t((t[0] * shape_[1] + t[1]) * shape_[2] + t[2])];
}

uint8_t FiberDilatedGrid::segmentMax(const std::array<double, 3>& a, const std::array<double, 3>& b, const double step) const
{
    const double length = std::sqrt((b[0] - a[0]) * (b[0] - a[0]) + (b[1] - a[1]) * (b[1] - a[1]) + (b[2] - a[2]) * (b[2] - a[2]));
    if (!std::isfinite(length) || !std::isfinite(a[0]) || !std::isfinite(a[1]) || !std::isfinite(a[2])) return 0;
    const int steps = std::max(1, int(std::ceil(length / (step > 0. ? step : cell_ / 4))));
    const auto [nz, ny, nx] = shape_;
    uint8_t m = 0;
    for (int k = 0; k <= steps && m < 255; ++k) {
        // The same cell as at() of the point a + t (b - a).
        const double t = double(k) / steps;
        const int64_t x = int64_t(std::floor((a[0] + t * (b[0] - a[0]) - origin_[0]) / cell_)),
                      y = int64_t(std::floor((a[1] + t * (b[1] - a[1]) - origin_[1]) / cell_)),
                      z = int64_t(std::floor((a[2] + t * (b[2] - a[2]) - origin_[2]) / cell_));
        if (z < 0 || z >= nz || y < 0 || y >= ny || x < 0 || x >= nx) continue;
        m = std::max(m, values_[size_t((z * ny + y) * nx + x)]);
    }
    return m;
}

std::array<int64_t, 3> FiberDilatedGrid::cellOf(const std::array<double, 3>& x) const
{
    return {int64_t(std::floor((x[0] - origin_[0]) / cell_)), int64_t(std::floor((x[1] - origin_[1]) / cell_)),
            int64_t(std::floor((x[2] - origin_[2]) / cell_))};
}

uint8_t FiberDilatedGrid::cellPathMax(const std::array<int64_t, 3>& a, const std::array<int64_t, 3>& b, const double step) const
{
    const auto centre = [&](const std::array<int64_t, 3>& c) {
        return std::array<double, 3>{origin_[0] + (double(c[0]) + .5) * cell_, origin_[1] + (double(c[1]) + .5) * cell_,
                                     origin_[2] + (double(c[2]) + .5) * cell_};
    };
    return segmentMax(centre(a), centre(b), step);
}

std::vector<uint8_t> crossingGridMax(const FiberUint8Grid& grid, std::span<const std::array<double, 6>> points,
                                     const int dilate, const size_t workers)
{
    const FiberDilatedGrid dilated(grid, dilate, workers);
    std::vector<uint8_t> out(points.size(), 0);
    parallelFor((points.size() + 65535) / 65536, workers, [&](size_t task) {
        for (size_t e = task * 65536; e < std::min(points.size(), (task + 1) * 65536); ++e) {
            const auto& p = points[e];
            out[e] = dilated.segmentMax({p[0], p[1], p[2]}, {p[3], p[4], p[5]});
        }
    });
    return out;
}

FiberSignConsensus writeSignConsensus(const std::string& prefix, std::span<const std::array<double, 6>> points,
    std::span<const std::array<double, 6>> signedNormals, std::span<const double> weights, std::span<const double> scales,
    const double cell, const double contradiction, const int64_t minCrossings)
{
    if (signedNormals.size() != points.size() || weights.size() != points.size() || scales.size() != points.size())
        throw std::invalid_argument("consensus columns differ in length");
    if (!(cell > 0.)) throw std::invalid_argument("consensus cell must be positive");
    struct Cell {
        std::array<double, 9> T{};
        Vec3 axis{};
        std::array<double, 2> weight{};
        std::array<Vec3, 2> mean{};
        int64_t crossings = 0;
        double scale = 0.;
        std::array<int64_t, 3> index{};
    };
    std::unordered_map<int64_t, Cell> cells;
    std::vector<Cell*> of(points.size(), nullptr);
    for (size_t k = 0; k < points.size(); ++k) {
        const Vec3 m = midpoint(points[k]);
        if (!std::isfinite(m[0]) || !std::isfinite(m[1]) || !std::isfinite(m[2])) continue;
        std::array<int64_t, 3> idx;
        for (int a = 0; a < 3; ++a) idx[a] = int64_t(std::floor(m[a] / cell));
        const int64_t key = ((idx[0] & 0x1fffff) << 42) | ((idx[1] & 0x1fffff) << 21) | (idx[2] & 0x1fffff);
        Cell& c = cells[key];
        c.index = idx;
        ++c.crossings;
        c.scale += scales[k];
        for (int s = 0; s < 2; ++s)
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) c.T[3 * i + j] += .5 * weights[k] * signedNormals[k][3 * s + i] * signedNormals[k][3 * s + j];
        of[k] = &c;
    }
    for (auto& [key, c] : cells) c.axis = principalAxis(c.T);
    for (size_t k = 0; k < points.size(); ++k) {
        if (!of[k]) continue;
        for (int s = 0; s < 2; ++s) {
            const double* n = &signedNormals[k][3 * s];
            const Vec3& axis = of[k]->axis;
            const int side = n[0] * axis[0] + n[1] * axis[1] + n[2] * axis[2] >= 0. ? 0 : 1;
            of[k]->weight[side] += .5 * weights[k];
            for (int a = 0; a < 3; ++a) of[k]->mean[side][a] += .5 * weights[k] * n[a];
        }
    }
    std::vector<const Cell*> kept;
    for (const auto& [key, c] : cells)
        if (c.crossings >= minCrossings && c.weight[0] + c.weight[1] > 0.) kept.push_back(&c);
    std::sort(kept.begin(), kept.end(), [](const Cell* a, const Cell* b) { return a->index < b->index; });
    std::ofstream tsv(prefix + "_cells.tsv");
    tsv << "cx\tcy\tcz\tcrossings\tweight_1\tweight_2\tshare_1\tshare_2\tm1_x\tm1_y\tm1_z\tm2_x\tm2_y\tm2_z\t"
           "fold_scale_mean\tcontradiction\n";
    std::ofstream(prefix + "_arrows.mtl") << "newmtl agree\nKd 0.75 0.75 0.75\nnewmtl contradiction\nKd 1 0 0\n";
    std::ostringstream groups[2];
    int64_t vertex = 0;
    FiberSignConsensus report;
    std::vector<double> minority;
    for (const Cell* c : kept) {
        const double total = c->weight[0] + c->weight[1];
        const std::array<double, 2> share{c->weight[0] / total, c->weight[1] / total};
        const bool bad = std::min(share[0], share[1]) > contradiction;
        report.contradictions += bad;
        minority.push_back(std::min(share[0], share[1]));
        Vec3 centre;
        for (int a = 0; a < 3; ++a) centre[a] = (double(c->index[a]) + .5) * cell;
        std::array<Vec3, 2> dir{};
        for (int s = 0; s < 2; ++s) {
            const double len = std::sqrt(c->mean[s][0] * c->mean[s][0] + c->mean[s][1] * c->mean[s][1] + c->mean[s][2] * c->mean[s][2]);
            if (len > 0.)
                for (int a = 0; a < 3; ++a) dir[s][a] = c->mean[s][a] / len;
        }
        tsv << centre[0] << '\t' << centre[1] << '\t' << centre[2] << '\t' << c->crossings << '\t' << c->weight[0] << '\t'
            << c->weight[1] << '\t' << share[0] << '\t' << share[1];
        for (int s = 0; s < 2; ++s)
            for (int a = 0; a < 3; ++a) tsv << '\t' << dir[s][a];
        tsv << '\t' << c->scale / double(c->crossings) << '\t' << int(bad) << '\n';
        for (int s = 0; s < 2; ++s) {
            const Vec3& d = dir[s];
            if (!(share[s] > 0.) || d[0] * d[0] + d[1] * d[1] + d[2] * d[2] == 0.) continue;
            Vec3 tip, o;
            for (int a = 0; a < 3; ++a) tip[a] = centre[a] + d[a] * share[s] * cell * .5;
            const Vec3 up = std::abs(d[2]) < .9 ? Vec3{0, 0, 1} : Vec3{1, 0, 0};
            o = {d[1] * up[2] - d[2] * up[1], d[2] * up[0] - d[0] * up[2], d[0] * up[1] - d[1] * up[0]};
            const double on = std::sqrt(o[0] * o[0] + o[1] * o[1] + o[2] * o[2]);
            const double head = share[s] * cell * .5 * .3;
            auto& g = groups[bad ? 1 : 0];
            g << "v " << centre[0] << ' ' << centre[1] << ' ' << centre[2] << "\nv " << tip[0] << ' ' << tip[1] << ' ' << tip[2] << '\n';
            for (const double side : {.5, -.5})
                g << "v " << tip[0] - head * d[0] + side * head * o[0] / on << ' ' << tip[1] - head * d[1] + side * head * o[1] / on
                  << ' ' << tip[2] - head * d[2] + side * head * o[2] / on << '\n';
            g << "l " << vertex + 1 << ' ' << vertex + 2 << "\nl " << vertex + 2 << ' ' << vertex + 3 << "\nl " << vertex + 2 << ' '
              << vertex + 4 << '\n';
            vertex += 4;
        }
    }
    std::ofstream(prefix + "_arrows.obj") << "mtllib " << std::filesystem::path(prefix + "_arrows.mtl").filename().string()
                                          << "\no agree\nusemtl agree\n" << groups[0].str()
                                          << "o contradiction\nusemtl contradiction\n" << groups[1].str();
    report.cells = kept.size();
    std::sort(minority.begin(), minority.end());
    if (!minority.empty()) {
        report.minorityShareP50 = minority[size_t(.5 * double(minority.size() - 1))];
        report.minorityShareP90 = minority[size_t(.9 * double(minority.size() - 1))];
    }
    return report;
}

}  // namespace vc::objects
