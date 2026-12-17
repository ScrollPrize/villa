#include "vc_object_store/geometry/WindingField.hpp"
#include "vc_object_store/ParallelFor.hpp"
#include "geometry/PointOps.hpp"
#include "geometry/WindingFieldKernels.hpp"
#ifdef VC_OBJECT_STORE_HAS_CUDA
#include "geometry/WindingFieldCuda.hpp"
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <future>
#include <cmath>
#include <limits>
#include <numeric>
#include <numbers>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace vc::geometry {
namespace {

// A regular node grid; node (i,j,k) is index (k*ny+j)*nx+i at origin + cell*(i,j,k).
struct Grid {
    std::array<double,3> origin{};
    double cell = 0;
    std::array<int64_t,3> shape{};
    std::span<const double> heights;  // graded layers along Z, as winding_field::Lattice
    winding_field::Lattice lattice() const {
        winding_field::Lattice out{};
        std::copy(origin.begin(), origin.end(), out.origin); std::copy(shape.begin(), shape.end(), out.shape);
        out.cell = cell; out.heights = heights.empty() ? nullptr : heights.data();
        return out;
    }
    double height(int64_t k) const { return lattice().height(k); }
    int64_t nodes() const { return shape[0]*shape[1]*shape[2]; }
    std::array<int64_t,3> stride() const { return {1, shape[0], shape[0]*shape[1]}; }
    // The cell holding p and the fractions inside it; false outside the grid.
    bool locate(const Point& p, int64_t& base, std::array<double,3>& f) const {
        const auto s = stride(); base = 0;
        for (size_t a = 0; a < 3; ++a) {
            const double g = a == 2 ? lattice().layer(p[a]) : (p[a] - origin[a]) / cell, i = std::floor(g);
            if (!(i >= 0) || !(i < double(shape[a] - 1))) return false;
            f[a] = g - i; base += int64_t(i) * s[a];
        }
        return true;
    }
};
constexpr int corners = winding_field::corners;
std::array<int64_t,corners> cornerOffsets(const Grid& g) {
    const auto s = g.stride();
    std::array<int64_t,corners> out{};
    for (int c = 0; c < corners; ++c) out[c] = (c&1)*s[0] + ((c>>1)&1)*s[1] + ((c>>2)&1)*s[2];
    return out;
}

// A value per place of a grid, held for the blocks of 8 places a side that were written to.
template<class T> struct Blocked {
    std::array<int64_t,3> blocks;
    T none;
    std::vector<int32_t> block;
    std::vector<T> data;
    Blocked(const Grid& grid, T none) : none(none) {
        for (size_t a = 0; a < 3; ++a) blocks[a] = (grid.shape[a] + 7) / 8;
        block.assign(size_t(blocks[0] * blocks[1] * blocks[2]), -1);
    }
    // The value at place (i, j, k), made if it was not written to.
    T& at(int64_t i, int64_t j, int64_t k) {
        int32_t& b = block[size_t(((k >> 3) * blocks[1] + (j >> 3)) * blocks[0] + (i >> 3))];
        if (b < 0) { b = int32_t(data.size() / 512); data.resize(data.size() + 512, none); }
        return data[size_t(b) * 512 + size_t((k & 7) << 6 | (j & 7) << 3 | (i & 7))];
    }
};
// The nodes of the grid within `far` of one of `points`, in order, each with the nearest point (its index in
// `nearest`) and its distance to it (`away`). Carried from node to node from the cells the points lie in, the
// nearer nodes first, so that a node passes on the point it keeps.
struct Closest { std::vector<winding_field::Place> nodes; std::vector<double> away; std::vector<int32_t> nearest; };
Closest closestPoints(const Grid& grid, const std::vector<double>& points, double far)
{
    struct Best { double away; int32_t nearest; };
    Blocked<Best> best(grid, Best{std::numeric_limits<double>::infinity(), -1});
    struct Node { int32_t i, j, k, nearest; };
    // By distance, in steps of half a cell; all that are farther than the last step share it.
    const double step = .5 * grid.cell;
    std::vector<std::vector<Node>> waiting(size_t(std::min(4096., std::floor(far / step) + 2)));
    std::vector<int64_t> found;
    const auto offer = [&](int64_t i, int64_t j, int64_t k, int32_t point) {
        const Point at{grid.origin[0] + grid.cell * double(i), grid.origin[1] + grid.cell * double(j), grid.height(k)};
        const double d = norm(minus(at, pointAt(points, size_t(point))));
        if (!(d <= far)) return;
        Best& here = best.at(i, j, k);
        if (!(d < here.away)) return;
        if (here.nearest < 0) found.push_back((k * grid.shape[1] + j) * grid.shape[0] + i);
        here = {d, point};
        waiting[std::min(waiting.size() - 1, size_t(d / step))].push_back({int32_t(i), int32_t(j), int32_t(k), point});
    };
    for (size_t p = 0; p < points.size() / 3; ++p) {
        int64_t base; std::array<double,3> f;
        if (!grid.locate(pointAt(points, p), base, f)) continue;
        const int64_t i = base % grid.shape[0], j = base / grid.shape[0] % grid.shape[1], k = base / (grid.shape[0] * grid.shape[1]);
        for (int c = 0; c < corners; ++c) offer(i + (c & 1), j + ((c >> 1) & 1), k + ((c >> 2) & 1), int32_t(p));
    }
    for (auto& list : waiting)
        for (size_t head = 0; head < list.size(); ++head) {
            const Node n = list[head];
            // Not what a nearer point has taken since.
            if (best.at(n.i, n.j, n.k).nearest != n.nearest) continue;
            const int64_t ijk[3] = {n.i, n.j, n.k};
            for (int a = 0; a < 3; ++a) for (const int64_t side : {int64_t(-1), int64_t(1)}) {
                int64_t to[3] = {ijk[0], ijk[1], ijk[2]};
                to[a] += side;
                if (to[a] >= 0 && to[a] < grid.shape[size_t(a)]) offer(to[0], to[1], to[2], n.nearest);
            }
        }
    std::sort(found.begin(), found.end());
    Closest out;
    out.nodes.assign(found.begin(), found.end());
    out.away.reserve(found.size()); out.nearest.reserve(found.size());
    for (const int64_t n : found) {
        const Best& here = best.at(n % grid.shape[0], n / grid.shape[0] % grid.shape[1], n / (grid.shape[0] * grid.shape[1]));
        out.away.push_back(here.away); out.nearest.push_back(here.nearest);
    }
    return out;
}
// The same nodes for a band: per block of 8 nodes a side the points that reach it, then every node of the block
// against those of them that can be its nearest, the blocks in parallel. The nodes come block by block, in cubes of 2.
Closest nearPoints(const Grid& grid, const std::vector<double>& points, double far, size_t workers)
{
    const auto lattice = grid.lattice();
    std::array<int64_t,3> blocks;
    for (size_t a = 0; a < 3; ++a) blocks[a] = (grid.shape[a] + 7) / 8;
    // The blocks whose nodes span a place within `far` of p: their range along every axis.
    const auto reach = [&](const Point& p, int64_t low[3], int64_t high[3]) {
        for (int a = 0; a < 3; ++a) {
            const double from = a == 2 ? lattice.layer(p[2] - far) : (p[a] - far - grid.origin[a]) / grid.cell;
            const double to = a == 2 ? lattice.layer(p[2] + far) : (p[a] + far - grid.origin[a]) / grid.cell;
            low[a] = std::max<int64_t>(0, int64_t(std::ceil(from))) >> 3;
            high[a] = std::min<int64_t>(grid.shape[size_t(a)] - 1, int64_t(std::floor(to))) >> 3;
        }
        return low[0] <= high[0] && low[1] <= high[1] && low[2] <= high[2];
    };
    // Per block its points: counted, then filled, the points at once (a block's list is put in order where it is used).
    std::vector<int64_t> start(size_t(blocks[0] * blocks[1] * blocks[2]) + 1, 0);
    std::vector<int32_t> listed;
    const size_t grain = 4096, count = points.size() / 3;
    for (int pass = 0; pass < 2; ++pass) {
        objects::parallelFor((count + grain - 1) / grain, workers, [&](size_t part) {
            for (size_t p = part * grain; p < std::min(count, (part + 1) * grain); ++p) {
                int64_t low[3], high[3];
                if (!reach(pointAt(points, p), low, high)) continue;
                for (int64_t k = low[2]; k <= high[2]; ++k) for (int64_t j = low[1]; j <= high[1]; ++j) for (int64_t i = low[0]; i <= high[0]; ++i) {
                    const size_t b = size_t((k * blocks[1] + j) * blocks[0] + i);
                    if (!pass) __atomic_fetch_add(&start[b + 1], 1, __ATOMIC_RELAXED); else listed[size_t(__atomic_fetch_add(&start[b], 1, __ATOMIC_RELAXED))] = int32_t(p);
                }
            }
        });
        if (!pass) { for (size_t b = 0; b + 1 < start.size(); ++b) start[b + 1] += start[b]; listed.resize(size_t(start.back())); }
        // Filled, a block's start is its end: the start of the next.
        else { for (size_t b = start.size() - 1; b > 0; --b) start[b] = start[b - 1]; start[0] = 0; }
    }
    std::vector<int64_t> reached;
    for (size_t b = 0; b + 1 < start.size(); ++b) if (start[b + 1] > start[b]) reached.push_back(int64_t(b));
    std::vector<Closest> parts(reached.size());
    objects::parallelFor(reached.size(), workers, [&](size_t r) {
        const int64_t b = reached[r], bi = b % blocks[0], bj = b / blocks[0] % blocks[1], bk = b / (blocks[0] * blocks[1]);
        auto& part = parts[r];
        std::sort(listed.begin() + start[size_t(b)], listed.begin() + start[size_t(b) + 1]);
        // Per cube of 2 nodes a side the points that can be the nearest of one of its nodes: those no farther from
        // the cube than the least any point is from all of it. First for the cubes of 4 nodes a side, then of each
        // one's points for its cubes of 2: a point that can be the nearest in a cube can be so in the cube around it.
        std::vector<int32_t> can4, can;
        const auto place = [&](int64_t i, int64_t j, int64_t k) { return Point{grid.origin[0] + grid.cell * double(i), grid.origin[1] + grid.cell * double(j), grid.height(k)}; };
        const auto narrow = [&](const int32_t* list, size_t listed, const Point& from, const Point& to, std::vector<int32_t>& out) {
            const auto reach = [&](const double* q, double& most) {
                double least = 0; most = 0;
                for (size_t a = 0; a < 3; ++a) {
                    const double under = from[a] - q[a], over = q[a] - to[a], out = std::max(0., std::max(under, over)), far = std::max(-under, -over);
                    least += out * out; most += far * far;
                }
                return least;
            };
            double bound = far * far;
            for (size_t e = 0; e < listed; ++e) { double most; reach(points.data() + 3 * size_t(list[e]), most); bound = std::min(bound, most); }
            out.clear();
            for (size_t e = 0; e < listed; ++e) { double most; if (reach(points.data() + 3 * size_t(list[e]), most) <= bound) out.push_back(list[e]); }
        };
        const int64_t end[3] = {std::min(grid.shape[0], 8 * bi + 8), std::min(grid.shape[1], 8 * bj + 8), std::min(grid.shape[2], 8 * bk + 8)};
        for (int64_t qk = 8 * bk; qk < end[2]; qk += 4) for (int64_t qj = 8 * bj; qj < end[1]; qj += 4) for (int64_t qi = 8 * bi; qi < end[0]; qi += 4) {
            const int64_t qe[3] = {std::min(end[0], qi + 4), std::min(end[1], qj + 4), std::min(end[2], qk + 4)};
            narrow(listed.data() + start[size_t(b)], size_t(start[size_t(b) + 1] - start[size_t(b)]), place(qi, qj, qk), place(qe[0] - 1, qe[1] - 1, qe[2] - 1), can4);
            for (int64_t ck = qk; ck < qe[2]; ck += 2) for (int64_t cj = qj; cj < qe[1]; cj += 2) for (int64_t ci = qi; ci < qe[0]; ci += 2) {
                const int64_t ei = std::min(qe[0], ci + 2), ej = std::min(qe[1], cj + 2), ek = std::min(qe[2], ck + 2);
                narrow(can4.data(), can4.size(), place(ci, cj, ck), place(ei - 1, ej - 1, ek - 1), can);
                for (int64_t k = ck; k < ek; ++k) for (int64_t j = cj; j < ej; ++j) for (int64_t i = ci; i < ei; ++i) {
                    const Point at = place(i, j, k);
                    double least = far * far; int32_t nearest = -1;
                    for (const int32_t e : can) {
                        const double* q = points.data() + 3 * size_t(e);
                        const double d = (at[0]-q[0])*(at[0]-q[0]) + (at[1]-q[1])*(at[1]-q[1]) + (at[2]-q[2])*(at[2]-q[2]);
                        if (d < least) { least = d; nearest = e; }
                    }
                    if (nearest < 0) continue;
                    part.nodes.push_back((k * grid.shape[1] + j) * grid.shape[0] + i);
                    part.away.push_back(std::sqrt(least)); part.nearest.push_back(nearest);
                }
            }
        }
    });
    Closest out;
    std::vector<size_t> from(parts.size() + 1, 0);
    for (size_t r = 0; r < parts.size(); ++r) from[r + 1] = from[r] + parts[r].nodes.size();
    out.nodes.resize(from.back()); out.away.resize(from.back()); out.nearest.resize(from.back());
    objects::parallelFor(parts.size(), workers, [&](size_t r) {
        std::copy(parts[r].nodes.begin(), parts[r].nodes.end(), out.nodes.begin() + from[r]);
        std::copy(parts[r].away.begin(), parts[r].away.end(), out.away.begin() + from[r]);
        std::copy(parts[r].nearest.begin(), parts[r].nearest.end(), out.nearest.begin() + from[r]);
        parts[r] = {};
    });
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

// Nodes within `reach` nodes (per axis) of a marked node, minus a two-node shell of the box.
// Along Z with graded layers: as far as `radius` in height.
void dilate(std::vector<uint8_t>& mask, const Grid& grid, int64_t reach, double radius, size_t workers) {
    const auto near = [&](int a, int64_t i, int64_t j) {
        return a == 2 && !grid.heights.empty() ? std::abs(grid.heights[size_t(i)] - grid.heights[size_t(j)]) <= radius : std::abs(i - j) <= reach;
    };
    const auto shape = grid.shape; const auto stride = grid.stride();
    std::vector<uint8_t> next(mask.size());
    for (int a = 0; a < 3; ++a) {
        const int b = (a+1)%3, c = (a+2)%3;
        objects::parallelFor(size_t(shape[c]), workers, [&](size_t kc) {
            for (int64_t jb = 0; jb < shape[b]; ++jb) {
                const int64_t line = int64_t(kc)*stride[c] + jb*stride[b];
                int64_t last = -1;
                for (int64_t i = 0; i < shape[a]; ++i) {
                    if (mask[line + i*stride[a]]) last = i;
                    next[line + i*stride[a]] = last >= 0 && near(a, i, last);
                }
                last = -1;
                for (int64_t i = shape[a] - 1; i >= 0; --i) {
                    if (mask[line + i*stride[a]]) last = i;
                    if (last >= 0 && near(a, i, last)) next[line + i*stride[a]] = 1;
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

// The field at p from the nodes around it that p is not right between others of; false when one of them has none.
static bool held(const WindingField& field, const Point& p, double& value)
{
    const Grid grid{field.origin, field.cell, field.shape, field.heights};
    int64_t base; std::array<double,3> f;
    if (!grid.locate(p, base, f)) return false;
    const auto places = winding_field::fieldNodes(field).places();
    std::array<double,corners> w; std::array<std::array<double,corners>,3> d;
    trilinear(f, w, d);
    value = 0;
    for (int c = 0; c < corners; ++c) {
        if (!(std::abs(w[c]) > 1e-9)) continue;
        const auto n = places.find(base % grid.shape[0] + (c & 1), base / grid.shape[0] % grid.shape[1] + ((c >> 1) & 1), base / (grid.shape[0] * grid.shape[1]) + ((c >> 2) & 1));
        if (n == places.none) return false;
        value += w[c] * field.values[size_t(n)];
    }
    return true;
}

bool WindingField::sample(const Point& p, double& value, Point& gradient) const
{
    const auto nodes = winding_field::fieldNodes(*this);
    if (winding_field::sampleField(nodes.lattice, nodes.places(), values.data(), p.data(), value, gradient.data())) return true;
    return under && under->sample(p, value, gradient);
}

void startWindingFieldDevice(int device)
{
#ifdef VC_OBJECT_STORE_HAS_CUDA
    winding_field::startCuda(device);
#else
    (void)device;
    throw std::runtime_error("this build has no CUDA winding field solve (VC_OBJECT_STORE_WITH_CUDA)");
#endif
}

// The start of the nodes the field before has none at (`fresh`, of the nodes `near` that are `active`; `where` places
// them): the field of the other nodes continued smoothly onto them. First each takes the value of the nearest node
// with a field and that node's slope times the way from it (never another fresh node's: nothing adds up over the
// nodes). Then the fresh nodes alone are solved, the others fixed, for the least squared second differences along the
// axes: one continuation of value and slope over all of them, whatever order they came in. No samples and no limits
// take part: it is a start that agrees with the field beside it, for the level's solve to begin from.
// Returns the fresh nodes and the iterations.
static std::array<int64_t,2> continueStart(const winding_field::PlacedNodes& where, const std::vector<winding_field::Place>& near, const std::vector<uint8_t>& active,
                                           const std::vector<uint8_t>& fresh, const std::array<int64_t,3>& stride, std::vector<double>& value, size_t workers)
{
    const size_t none = std::numeric_limits<size_t>::max(), grain = 4096;
    std::vector<int32_t> number(near.size(), -1);  // a fresh node's place among them
    std::vector<size_t> nodes;
    for (size_t c = 0; c < near.size(); ++c) if (active[c] && fresh[c]) { number[c] = int32_t(nodes.size()); nodes.push_back(c); }
    if (nodes.empty()) return {0, 0};
    const auto each = [&](size_t count, const auto& work) {
        // (Few of them in one go: starting the workers costs more than the work.)
        if (count < 256 * grain) { for (size_t n = 0; n < count; ++n) work(n); return; }
        objects::parallelFor((count + grain - 1) / grain, workers, [&](size_t part) { for (size_t n = part * grain; n < std::min(count, (part + 1) * grain); ++n) work(n); });
    };
    // The active node `steps` along an axis from one (an active node is two nodes inside the box, so up to two steps stay in it).
    const auto beside = [&](size_t c, int axis, int64_t steps) {
        const auto at = where.at(int64_t(near[c]) + steps * stride[size_t(axis)]);
        return at != where.nodes && active[size_t(at)] ? size_t(at) : none;
    };
    const auto ijk = [&](size_t c) { const int64_t m = int64_t(near[c]); return std::array<int64_t,3>{m % stride[1], m / stride[1] % (stride[2] / stride[1]), m / stride[2]}; };
    std::vector<std::array<size_t,6>> sides(nodes.size());
    each(nodes.size(), [&](size_t n) { for (int e = 0; e < 6; ++e) sides[n][size_t(e)] = beside(nodes[n], e / 2, e % 2 ? 1 : -1); });
    // The nearest node with a field, ring by ring: what is handed on is that node, not a value.
    std::vector<size_t> source(nodes.size(), none), next;
    const auto apart = [&](size_t a, size_t b) { const auto p = ijk(a), q = ijk(b); int64_t sum = 0; for (size_t e = 0; e < 3; ++e) sum += (p[e] - q[e]) * (p[e] - q[e]); return sum; };
    for (bool first = true, any = true; any; first = false) {
        next = source;
        std::atomic<bool> found{false};
        each(nodes.size(), [&](size_t n) {
            if (source[n] != none) return;
            for (const size_t side : sides[n]) {
                if (side == none) continue;
                const size_t from = number[side] < 0 ? (first ? side : none) : (first ? none : source[size_t(number[side])]);
                if (from != none && (next[n] == none || apart(nodes[n], from) < apart(nodes[n], next[n]))) next[n] = from;
            }
            if (next[n] != none) found = true;
        });
        source.swap(next);
        any = found;
    }
    std::vector<double> u(nodes.size());
    each(nodes.size(), [&](size_t n) {
        u[n] = value[nodes[n]];
        const size_t from = source[n];
        if (from == none) return;
        const auto here = ijk(nodes[n]), there = ijk(from);
        double start = value[from];
        for (int a = 0; a < 3; ++a) {
            // Its slope from the nodes with a field beside it: both sides, or the one there is.
            size_t low = beside(from, a, -1), high = beside(from, a, 1);
            if (low != none && number[low] >= 0) low = none;
            if (high != none && number[high] >= 0) high = none;
            const double slope = low != none && high != none ? .5 * (value[high] - value[low]) : high != none ? value[high] - value[from] : low != none ? value[from] - value[low] : 0.;
            start += slope * double(here[size_t(a)] - there[size_t(a)]);
        }
        u[n] = start;
    });
    // The second differences with a fresh node: per fresh node and axis the one it is the middle of, and those it is
    // an end of whose nodes before it (the middle, then the low end) are not fresh.
    struct Line { std::array<int32_t,3> node; double fixed; };  // a node of the fresh ones, or -1 and its part in `fixed`
    std::vector<std::vector<Line>> partLines((nodes.size() + grain - 1) / grain);
    objects::parallelFor(partLines.size(), workers, [&](size_t part) {
        for (size_t n = part * grain; n < std::min(nodes.size(), (part + 1) * grain); ++n) for (int a = 0; a < 3; ++a) {
            const size_t c = nodes[n];
            const auto line = [&](size_t low, size_t middle, size_t high) {
                if (low == none || middle == none || high == none) return;
                Line out{{number[low], number[middle], number[high]}, 0.};
                const size_t of[3] = {low, middle, high};
                for (int e = 0; e < 3; ++e) if (out.node[size_t(e)] < 0) out.fixed += (e == 1 ? -2. : 1.) * value[of[e]];
                partLines[part].push_back(out);
            };
            const size_t low = sides[n][size_t(2 * a)], high = sides[n][size_t(2 * a + 1)];
            line(low, c, high);
            if (high != none && number[high] < 0) line(c, high, beside(c, a, 2));
            if (low != none && number[low] < 0) if (const size_t far = beside(c, a, -2); far != none && number[far] < 0) line(far, low, c);
        }
    });
    std::vector<Line> lines;
    for (const auto& part : partLines) lines.insert(lines.end(), part.begin(), part.end());
    // Per fresh node its lines, and its weight in each.
    const double weight[3] = {1, -2, 1};
    std::vector<size_t> first(nodes.size() + 1, 0);
    std::vector<uint32_t> entry;
    std::vector<double> entryWeight;
    for (const Line& line : lines) for (const int32_t n : line.node) if (n >= 0) ++first[size_t(n) + 1];
    for (size_t n = 0; n < nodes.size(); ++n) first[n + 1] += first[n];
    entry.resize(first.back()); entryWeight.resize(first.back());
    { auto to = first; for (size_t l = 0; l < lines.size(); ++l) for (size_t e = 0; e < 3; ++e) if (lines[l].node[e] >= 0) { const size_t at = to[size_t(lines[l].node[e])]++; entry[at] = uint32_t(l); entryWeight[at] = weight[e]; } }
    std::vector<double> across(lines.size());
    // out = the lines' differences of `in` (and their fixed parts, `whole`), gathered on the fresh nodes.
    const auto apply = [&](const std::vector<double>& in, std::vector<double>& out, bool whole) {
        each(lines.size(), [&](size_t l) {
            double sum = whole ? lines[l].fixed : 0.;
            for (size_t e = 0; e < 3; ++e) if (lines[l].node[e] >= 0) sum += weight[e] * in[size_t(lines[l].node[e])];
            across[l] = sum;
        });
        each(nodes.size(), [&](size_t n) { double sum = 0; for (size_t at = first[n]; at < first[n + 1]; ++at) sum += entryWeight[at] * across[entry[at]]; out[n] = sum; });
    };
    const auto product = [&](const std::vector<double>& a, const std::vector<double>& b) { double sum = 0; for (size_t n = 0; n < a.size(); ++n) sum += a[n] * b[n]; return sum; };
    // Conjugate gradients, each node's own second differences as the preconditioner: to a thousandth of the first
    // residual, which a start needs no closer.
    std::vector<double> r(nodes.size()), z(nodes.size()), p(nodes.size()), ap(nodes.size()), diagonal(nodes.size());
    each(nodes.size(), [&](size_t n) { double sum = 0; for (size_t at = first[n]; at < first[n + 1]; ++at) sum += entryWeight[at] * entryWeight[at]; diagonal[n] = sum; });
    apply(u, r, true);
    each(nodes.size(), [&](size_t n) { r[n] = -r[n]; z[n] = diagonal[n] > 0 ? r[n] / diagonal[n] : 0.; p[n] = z[n]; });
    double rz = product(r, z);
    const double stop = 1e-6 * rz;
    int64_t iterations = 0;
    for (; iterations < 200 && rz > stop && rz > 0; ++iterations) {
        apply(p, ap, false);
        const double pap = product(p, ap);
        if (!(pap > 0)) break;
        const double alpha = rz / pap;
        each(nodes.size(), [&](size_t n) { u[n] += alpha * p[n]; r[n] -= alpha * ap[n]; z[n] = diagonal[n] > 0 ? r[n] / diagonal[n] : 0.; });
        const double after = product(r, z);
        each(nodes.size(), [&](size_t n) { p[n] = z[n] + after / rz * p[n]; });
        rz = after;
    }
    each(nodes.size(), [&](size_t n) { value[nodes[n]] = u[n]; });
    return {int64_t(nodes.size()), iterations};
}

namespace {
// Place `local` of block `b` of a field's blocks.
std::array<int64_t,3> blockPlace(const WindingField& field, size_t b, int local)
{
    const int64_t bi = int64_t(b) % field.blocks[0], bj = int64_t(b) / field.blocks[0] % field.blocks[1], bk = int64_t(b) / (field.blocks[0] * field.blocks[1]);
    return {8 * bi + (local & 7), 8 * bj + (local >> 3 & 7), 8 * bk + (local >> 6)};
}
// The blocks within `reach` cells of point p of `points`: low and high along each axis.
void blocksAround(const WindingField& field, const double* p, int64_t reach, int64_t low[3], int64_t high[3])
{
    for (size_t a = 0; a < 3; ++a) {
        const double at = (p[a] - field.origin[a]) / field.cell;
        low[a] = std::clamp<int64_t>((int64_t(std::floor(at)) - reach) >> 3, 0, field.blocks[a] - 1);
        high[a] = std::clamp<int64_t>((int64_t(std::floor(at)) + reach + 1) >> 3, 0, field.blocks[a] - 1);
    }
}
// A block's 512 values, not a number where the field and the one it lies in have none; `own`: the field's own nodes.
void blockValues(const WindingField& field, size_t b, double* at, uint8_t* own)
{
    const int32_t none = int32_t(field.none >= 0 ? field.none : int64_t(field.values.size()) - 1);
    for (int local = 0; local < 512; ++local) {
        at[local] = std::numeric_limits<double>::quiet_NaN();
        if (own) own[local] = 0;
        const auto ijk = blockPlace(field, b, local);
        if (ijk[0] >= field.shape[0] || ijk[1] >= field.shape[1] || ijk[2] >= field.shape[2]) continue;
        if (field.block[b] >= 0) if (const int32_t node = field.slot[size_t(field.block[b]) * 512 + size_t(local)]; node != none) { at[local] = field.values[size_t(node)]; if (own) own[local] = 1; continue; }
        double value; Point gradient;
        if (field.under && field.under->sample(Point{field.origin[0] + field.cell * double(ijk[0]), field.origin[1] + field.cell * double(ijk[1]), field.origin[2] + field.cell * double(ijk[2])}, value, gradient))
            at[local] = value;
    }
}
}  // namespace

WindingField mergedWindingField(const WindingField& part, const WindingSurface& surface, int64_t reach, size_t workers)
{
    WindingField out;
    out.origin = part.origin; out.cell = part.cell; out.shape = part.shape; out.blocks = part.blocks; out.heights = part.heights;
    const size_t blocks = size_t(part.blocks[0] * part.blocks[1] * part.blocks[2]);
    std::vector<uint8_t> wanted(blocks, 0);
    for (size_t b = 0; b < blocks; ++b) wanted[b] = part.block[b] >= 0;
    for (size_t p = 0; p < surface.valid.size(); ++p) {
        if (!surface.valid[p]) continue;
        int64_t low[3], high[3];
        blocksAround(part, surface.xyz.data() + 3 * p, reach, low, high);
        for (int64_t k = low[2]; k <= high[2]; ++k) for (int64_t j = low[1]; j <= high[1]; ++j) for (int64_t i = low[0]; i <= high[0]; ++i)
            wanted[size_t((k * part.blocks[1] + j) * part.blocks[0] + i)] = 1;
    }
    std::vector<size_t> listed;
    for (size_t b = 0; b < blocks; ++b) if (wanted[b]) listed.push_back(b);
    std::vector<double> at(listed.size() * 512);
    objects::parallelFor(listed.size(), workers, [&](size_t n) { blockValues(part, listed[n], at.data() + n * 512, nullptr); });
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

int64_t growWindingField(WindingField& field, std::span<const double> points, int64_t reach, size_t workers)
{
    // The blocks around the points.
    std::vector<size_t> around;
    for (size_t p = 0; p < points.size() / 3; ++p) {
        int64_t low[3], high[3];
        blocksAround(field, points.data() + 3 * p, reach, low, high);
        for (int64_t k = low[2]; k <= high[2]; ++k) for (int64_t j = low[1]; j <= high[1]; ++j) for (int64_t i = low[0]; i <= high[0]; ++i)
            around.push_back(size_t((k * field.blocks[1] + j) * field.blocks[0] + i));
    }
    std::sort(around.begin(), around.end());
    around.erase(std::unique(around.begin(), around.end()), around.end());
    if (around.empty()) return 0;
    std::vector<double> at(around.size() * 512);
    std::vector<uint8_t> own(at.size());
    objects::parallelFor(around.size(), workers, [&](size_t n) { blockValues(field, around[n], at.data() + n * 512, own.data() + n * 512); });
    // The places without a field, two or more inside the box (continueStart looks two nodes along every axis), with
    // the nodes of their blocks and of the blocks beside those: what they are continued from.
    const auto inside = [&](const std::array<int64_t,3>& ijk) { for (size_t a = 0; a < 3; ++a) if (ijk[a] < 2 || ijk[a] >= field.shape[a] - 2) return false; return true; };
    std::vector<winding_field::Place> places;
    std::vector<double> value;
    std::vector<uint8_t> added;
    std::vector<size_t> back;
    std::vector<size_t> beside;
    for (size_t n = 0; n < around.size(); ++n) {
        bool lacking = false;
        for (int local = 0; local < 512; ++local) {
            const auto ijk = blockPlace(field, around[n], local);
            if (!inside(ijk)) continue;
            const double v = at[n * 512 + size_t(local)];
            lacking = lacking || std::isnan(v);
            places.push_back((ijk[2] * field.shape[1] + ijk[1]) * field.shape[0] + ijk[0]);
            value.push_back(std::isnan(v) ? 0. : v); added.push_back(std::isnan(v)); back.push_back(n * 512 + size_t(local));
        }
        if (!lacking) continue;
        const int64_t b = int64_t(around[n]), bi = b % field.blocks[0], bj = b / field.blocks[0] % field.blocks[1], bk = b / (field.blocks[0] * field.blocks[1]);
        for (int64_t k = std::max<int64_t>(0, bk - 1); k <= std::min(field.blocks[2] - 1, bk + 1); ++k) for (int64_t j = std::max<int64_t>(0, bj - 1); j <= std::min(field.blocks[1] - 1, bj + 1); ++j)
            for (int64_t i = std::max<int64_t>(0, bi - 1); i <= std::min(field.blocks[0] - 1, bi + 1); ++i)
                if (const auto other = size_t((k * field.blocks[1] + j) * field.blocks[0] + i); !std::binary_search(around.begin(), around.end(), other)) beside.push_back(other);
    }
    if (std::any_of(added.begin(), added.end(), [](uint8_t a) { return a != 0; })) {
        std::sort(beside.begin(), beside.end());
        beside.erase(std::unique(beside.begin(), beside.end()), beside.end());
        const size_t none = std::numeric_limits<size_t>::max();
        for (const size_t b : beside) {
            double values[512];
            blockValues(field, b, values, nullptr);
            for (int local = 0; local < 512; ++local) {
                const auto ijk = blockPlace(field, b, local);
                if (std::isnan(values[local]) || !inside(ijk)) continue;
                places.push_back((ijk[2] * field.shape[1] + ijk[1]) * field.shape[0] + ijk[0]);
                value.push_back(values[local]); added.push_back(0); back.push_back(none);
            }
        }
        winding_field::PlacedNodes placed;
        placed.place(field.shape.data(), places, workers);
        const std::vector<uint8_t> active(places.size(), 1);
        continueStart(placed, places, active, added, {1, field.shape[0], field.shape[0] * field.shape[1]}, value, workers);
        for (size_t c = 0; c < places.size(); ++c) if (added[c]) at[back[c]] = value[c];
    }
    // Added after the nodes there are: the number of a place without a node stays.
    if (field.none < 0) field.none = int64_t(field.values.size()) - 1;
    int64_t count = 0;
    for (size_t n = 0; n < around.size(); ++n) for (int local = 0; local < 512; ++local) {
        const size_t e = n * 512 + size_t(local), b = around[n];
        if (own[e] || std::isnan(at[e])) continue;
        if (field.block[b] < 0) { field.block[b] = int32_t(field.slot.size() / 512); field.slot.resize(field.slot.size() + 512, int32_t(field.none)); }
        if (field.values.size() >= size_t(std::numeric_limits<int32_t>::max())) throw std::runtime_error("the winding field has too many nodes");
        field.slot[size_t(field.block[b]) * 512 + size_t(local)] = int32_t(field.values.size());
        field.values.push_back(at[e]);
        ++count;
    }
    return count;
}

WindingField solveWindingField(std::span<const double> xyz, std::span<const double> value, std::span<const double> weight,
                               std::span<const double> boundXyz, std::span<const double> boundLow,
                               std::span<const double> boundHigh, std::span<const double> boundWeight,
                               std::span<const double> normalXyz, std::span<const double> normal,
                               std::span<const double> normalWeight, const Point& low, const Point& high,
                               const WindingFieldOptions& options)
{
    const size_t samples = value.size(), normals = normalWeight.size(), bounds = boundWeight.size();
    if (xyz.size() != samples*3 || weight.size() != samples || normalXyz.size() != normals*3 || normal.size() != normals*3 ||
        boundXyz.size() != bounds*3 || boundLow.size() != bounds || boundHigh.size() != bounds)
        throw std::invalid_argument("winding field sample column sizes differ");
    if (!samples) throw std::invalid_argument("a winding field needs samples");
    if (options.joint && (!options.before || !(options.bandCells > 0) || options.levels < 2))
        throw std::invalid_argument("joint winding field levels need a field before, a band in cells and more than one level");
    if (!(options.cell > 0) || !(options.spacing > 0) || !(options.bend >= 0) || !(options.stiff[0] > 0 && options.stiff[1] > 0 && options.stiff[2] > 0) || !(options.minGradient > 0) ||
        !(options.focus >= 0) || !(options.barrierReach > 0) || !(options.settle > 0) || !(options.barrierFloor > 0 && options.barrierFloor <= options.barrierStart) || !(options.normalWeight >= 0) || !(options.maskRadius >= 0) ||
        options.levels < 1 || options.iterations < 1 || options.rounds < 1 || !(options.tolerance > 0) || !options.workers ||
        options.device < -1 || !(options.grade.step >= 0) || !(options.grade.growth >= 1))
        throw std::invalid_argument("invalid winding field options");
    if (!(options.band >= 0) || !(options.bandCells >= 0) || !(options.bandUnder >= 0) || (options.bandUnder > 0 && !(options.band > 0)) || (options.band > 0 && options.bandCells > 0)) throw std::invalid_argument("the winding field band is negative, or given both as a distance and in cells");
    if (!(options.twist >= 0)) throw std::invalid_argument("the weight of the winding field's double bending is negative");
    if (!(options.twistLesser >= 0) || (options.twistLesser > 0 && options.twistFree > 0)) throw std::invalid_argument("the winding field's lesser-bending floor is negative, or given with a free double bending");
    if (!(options.twistFree >= 0)) throw std::invalid_argument("the winding field's free double bending is negative");
    if (!(options.bendChange >= 0)) throw std::invalid_argument("the weight of the change of the winding field's curvature is negative");
    if (!(options.straight >= 0) || !(options.straightReach > 0) || !(options.straightSmooth >= 0))
        throw std::invalid_argument("the winding field's straight factor or smoothing is negative, or its reach not positive");
    if (options.grade.step > 0 && options.coarse) throw std::invalid_argument("graded winding field layers have no coarse correction");
    for (size_t a = 0; a < 3; ++a) if (!(high[a] > low[a])) throw std::invalid_argument("empty winding field box");

    WindingField field;
    const auto reports = [&] {
        std::vector<winding_field::LevelInput> inputs;
        std::vector<WindingFieldLevelReport> out;
        using Clock = std::chrono::steady_clock;
        const auto began = Clock::now();
        const auto tell = [&](const char* what) {
            if (options.progress) options.progress(std::string("winding field: ") + what + " at " + std::to_string(std::chrono::duration<double>(Clock::now() - began).count()) + " s");
        };
#ifdef VC_OBJECT_STORE_HAS_CUDA
        // The device starts up while the host sets up the levels.
        std::future<void> device;
        if (options.device >= 0) device = std::async(std::launch::async, [&] { winding_field::startCuda(options.device); });
#endif
        // The levels, coarsest first, each set up on its share of the workers.
        const size_t levels = size_t(options.levels);
        // The box of the samples and bounds: a level's grid covers no more of [low, high] than its nodes can reach from it.
        Point sampleLow = pointAt(xyz, 0), sampleHigh = sampleLow;
        for (const auto& points : {xyz, boundXyz})
            for (size_t i = 0; i < points.size(); ++i) {
                sampleLow[i % 3] = std::min(sampleLow[i % 3], points[i]); sampleHigh[i % 3] = std::max(sampleHigh[i % 3], points[i]);
            }
        // The start sheet's placed points with their normals.
        std::vector<double> sheetPoints, sheetNormals;
        std::vector<uint8_t> sheetRim;  // the point is at the edge of the placed part
        std::vector<double> sheetLevel; // with `around`: the field before at the point, windings (0 on its level set)
        if (options.start) {
            const auto& sheet = *options.start;
            for (int64_t r = 1; r + 1 < sheet.rows; ++r) for (int64_t c = 1; c + 1 < sheet.columns; ++c) {
                const auto at = [&](int64_t r1, int64_t c1) { return pointAt(sheet.xyz, size_t(r1 * sheet.columns + c1)); };
                if (!sheet.valid[r*sheet.columns + c] || !sheet.valid[r*sheet.columns + c - 1] || !sheet.valid[r*sheet.columns + c + 1] ||
                    !sheet.valid[(r-1)*sheet.columns + c] || !sheet.valid[(r+1)*sheet.columns + c]) continue;
                Point direction = cross(minus(at(r, c + 1), at(r, c - 1)), minus(at(r + 1, c), at(r - 1, c)));
                if (!normalize(direction)) continue;
                const Point p = at(r, c);
                sheetPoints.insert(sheetPoints.end(), p.begin(), p.end()); sheetNormals.insert(sheetNormals.end(), direction.begin(), direction.end());
                bool rim = false;
                for (int64_t r1 = r - 2; r1 <= r + 2; ++r1) for (int64_t c1 = c - 2; c1 <= c + 2; ++c1)
                    rim = rim || r1 < 0 || c1 < 0 || r1 >= sheet.rows || c1 >= sheet.columns || !sheet.valid[r1*sheet.columns + c1];
                sheetRim.push_back(rim);
            }
            if (sheetPoints.empty()) throw std::invalid_argument("the winding field start sheet has no placed points");
        }
        // Around a field: where its level set 0 crosses the lines between neighbouring nodes, with its gradient there.
        if (options.around) {
            const auto& field = *options.around;
            if (!field.heights.empty() || !options.before || !(options.bandCells > 0)) throw std::invalid_argument("a winding field band around a level set needs the field before, a band in cells and even layers");
            const auto places = winding_field::fieldNodes(field).places();
            // Only as far from the start sheet as twice the band's width: the level set may leave the sheet by that
            // much, and is not followed where the field crosses 0 beyond the sheet's own reach.
            const double far = options.aroundReach > 0 ? options.aroundReach : 2 * (options.bandCells + 4) * options.cell;
            const auto block = [&](const Point& p) { return std::array<int64_t,3>{int64_t(std::floor(p[0] / far)), int64_t(std::floor(p[1] / far)), int64_t(std::floor(p[2] / far))}; };
            const auto key = [](int64_t i, int64_t j, int64_t k) { return (uint64_t(i) * 73856093u) ^ (uint64_t(j) * 19349663u) ^ (uint64_t(k) * 83492791u); };
            std::unordered_map<uint64_t, std::vector<Point>> sheetBlocks;
            for (size_t q = 0; q < sheetPoints.size() / 3; ++q) { const Point p = pointAt(sheetPoints, q); const auto b = block(p); sheetBlocks[key(b[0], b[1], b[2])].push_back(p); }
            const auto nearSheet = [&](const Point& p) {
                const auto b = block(p);
                for (int64_t k = b[2] - 1; k <= b[2] + 1; ++k) for (int64_t j = b[1] - 1; j <= b[1] + 1; ++j) for (int64_t i = b[0] - 1; i <= b[0] + 1; ++i)
                    if (const auto found = sheetBlocks.find(key(i, j, k)); found != sheetBlocks.end())
                        for (const Point& q : found->second) { const Point d = minus(p, q); if (dot(d, d) <= far * far) return true; }
                return false;
            };
            // The layers in parallel, their crossings joined in the layers' order.
            std::vector<std::vector<double>> layerPoints(size_t(field.shape[2])), layerNormals(size_t(field.shape[2]));
            objects::parallelFor(size_t(field.shape[2]), options.workers, [&](size_t layer) {
              const int64_t k = int64_t(layer);
              auto& sheetPoints = layerPoints[layer]; auto& sheetNormals = layerNormals[layer];
              for (int64_t j = 0; j < field.shape[1]; ++j) for (int64_t i = 0; i < field.shape[0]; ++i) {
                const auto n = places.find(i, j, k);
                if (n == places.none) continue;
                const double here = field.values[size_t(n)];
                for (int a = 0; a < 3; ++a) {
                    const auto m = places.find(i + (a == 0), j + (a == 1), k + (a == 2));
                    if (m == places.none) continue;
                    const double there = field.values[size_t(m)];
                    if (!((here <= 0 && there > 0) || (here > 0 && there <= 0))) continue;
                    Point p{field.origin[0] + field.cell * double(i), field.origin[1] + field.cell * double(j), field.origin[2] + field.cell * double(k)};
                    p[size_t(a)] += field.cell * here / (here - there);
                    if (!nearSheet(p)) continue;
                    double value; Point gradient;
                    if (!field.sample(p, value, gradient)) { gradient = {0, 0, 0}; gradient[size_t(a)] = (there - here) / field.cell; }
                    if (!normalize(gradient)) continue;
                    sheetPoints.insert(sheetPoints.end(), p.begin(), p.end()); sheetNormals.insert(sheetNormals.end(), gradient.begin(), gradient.end());
                }
              }
            });
            const std::vector<double> startPoints = std::move(sheetPoints), startNormals = std::move(sheetNormals);
            sheetPoints.clear(); sheetNormals.clear();
            for (size_t layer = 0; layer < layerPoints.size(); ++layer) {
                sheetPoints.insert(sheetPoints.end(), layerPoints[layer].begin(), layerPoints[layer].end());
                sheetNormals.insert(sheetNormals.end(), layerNormals[layer].begin(), layerNormals[layer].end());
            }
            sheetLevel.assign(sheetPoints.size() / 3, 0.);
            // And the start sheet where it is off the level set (farther than half a cell, or where the field before
            // has no nodes): its point and the line from it along the field's gradient to the level set, a point every
            // cell. So the band holds the sheet and all between it and the level set, and the sheet never lies where
            // the field has no nodes. The line ends at the level set, where the field before ends, or as far as the
            // least gradient lets the level set be.
            double last = 0;  // the field at the sheet's point before: what a point without the field before starts as
            for (size_t q = 0; q < startPoints.size() / 3; ++q) {
                Point p = pointAt(startPoints, q), direction = pointAt(startNormals, q), gradient;
                double value = last, sampled;
                const bool known = field.sample(p, sampled, gradient);
                if (known) { value = last = sampled; if (std::abs(value) * options.spacing <= .5 * options.cell) continue; }
                const bool above = value > 0;
                double left = known ? std::abs(value) * options.spacing / options.minGradient : 0;
                for (bool more = true; more;) {
                    if (known && normalize(gradient)) direction = gradient;
                    sheetPoints.insert(sheetPoints.end(), p.begin(), p.end()); sheetNormals.insert(sheetNormals.end(), direction.begin(), direction.end());
                    sheetLevel.push_back(value);
                    if (!known || !(left > 0)) break;
                    for (size_t a = 0; a < 3; ++a) p[a] -= (above ? 1. : -1.) * options.cell * direction[a];
                    left -= options.cell;
                    more = field.sample(p, sampled, gradient) && (sampled > 0) == above;
                    value = sampled;
                }
            }
            sheetRim.assign(sheetPoints.size() / 3, 0);
            if (sheetPoints.empty()) throw std::invalid_argument("the field of the winding field band has no level set 0");
        }
        const bool banded = options.band > 0 || options.bandCells > 0;
        if (banded && !options.start) throw std::invalid_argument("the winding field band needs the start sheet");
        inputs.resize(levels); out.resize(levels);
        // With a band the levels are set up in turn: a level's nodes depend on the coarser level's.
        Grid coarserGrid;
        objects::parallelFor(levels, banded ? size_t(1) : std::min(options.workers, levels), [&](size_t index) {
            const int depth = options.levels - 1 - int(index);
            // The two finest levels have most of the nodes.
            const size_t inner = std::max<size_t>(1, banded ? options.workers : depth == 0 ? options.workers / 2 : depth == 1 ? options.workers / 4 : 1);
            const auto started = Clock::now();
            // What the setup's parts took, told with the progress.
            std::string laps; auto lapped = started;
            const auto lap = [&](const char* part) {
                const auto now = Clock::now();
                laps += std::string(laps.empty() ? "" : ", ") + part + " " + std::to_string(std::chrono::duration<double>(now - lapped).count());
                lapped = now;
            };
            Grid grid;
            const double cell = options.cell * double(int64_t(1) << depth);
            grid.cell = cell;
            // Over columns: as far as a point between the marked ones is from them, and far enough for every node to
            // have the coarser level's nodes around it.
            const bool columned = !options.columns.mask.empty();
            const int64_t reach = columned ? 2 + int64_t(std::ceil(options.columns.cell / cell)) : std::max<int64_t>(2, int64_t(std::ceil(options.maskRadius / cell)));
            const bool graded = options.grade.step > 0;
            std::vector<double> heights;
            // How far the nodes reach from a sample along Z with graded layers: farther on a coarser level, by the
            // widest steps up to it, so that every node of a level has all the nodes of the coarser one around it.
            double radius = options.maskRadius;
            for (size_t a = 0; a < 3; ++a) {
                if (graded && a == 2) {
                    // The finest level's layers: one at the centre, then outward, every step `growth` times the one
                    // before, until past the box and as far apart as the coarsest level wants them, and four more.
                    // A coarser level keeps of the finer one's layers those at least 3/4 of twice its step apart: a
                    // layer of a level is one of the coarser level's or lies between two of them.
                    const double coarsest = options.grade.step * double(int64_t(1) << (options.levels - 1));
                    std::vector<double> below, above;
                    for (const double side : {-1., 1.}) {
                        auto& out = side < 0 ? below : above;
                        double step = options.grade.step, at = options.grade.centre;
                        // Evenly spaced layers are thinned on every coarser level: four of the coarsest then.
                        for (int more = options.grade.growth == 1 ? 4 << (options.levels - 1) : 4; more > 0;) {
                            if ((side < 0 ? at <= low[2] : at >= high[2]) && (step >= coarsest || options.grade.growth == 1)) --more;
                            at += side * step; step *= options.grade.growth;
                            out.push_back(at);
                        }
                    }
                    double last = 0;
                    for (int level = 0; level <= depth; ++level) {
                        double widest = 0;
                        for (auto* out : {&below, &above}) {
                            std::vector<double> kept;
                            double from = options.grade.centre;
                            for (const double at : *out) {
                                if (level && std::abs(at - from) < .75 * options.grade.step * double(int64_t(1) << level)) continue;
                                if (out == &below ? from > low[2] : from < high[2]) widest = std::max(widest, std::abs(at - from));
                                kept.push_back(at); from = at;
                            }
                            *out = std::move(kept);
                        }
                        // Both layers of the coarser level around a node of the finer one.
                        if (level) radius += last + widest;
                        last = widest;
                    }
                    heights.assign(below.rbegin(), below.rend());
                    heights.push_back(options.grade.centre);
                    heights.insert(heights.end(), above.begin(), above.end());
                    grid.heights = heights;
                    grid.origin[2] = heights.front(); grid.shape[2] = int64_t(heights.size());
                    continue;
                }
                // The box as far as the nodes reach from the samples, its low side kept on every coarser level's nodes.
                const double margin = double(reach + 1) * cell;
                const double from = low[a] + 2 * cell * std::max(0., std::floor((sampleLow[a] - margin - low[a]) / (2 * cell)));
                const double to = std::max(from + cell, std::min(high[a], sampleHigh[a] + margin));
                // Two shell nodes without a field on each side, outside the box.
                grid.origin[a] = from - 2*cell;
                grid.shape[a] = int64_t(std::ceil((to - from) / cell)) + 6;
            }
            const auto offsets = cornerOffsets(grid);
            const auto stride = grid.stride();
            // The nodes the level may have and which of them it has. Without a
            // band: those near a sample. With one: those within its width of the start sheet.
            std::vector<winding_field::Place> near;
            std::vector<uint8_t> active;
            std::vector<double> away; std::vector<int32_t> nearest;  // of them: the nearest point of the start sheet
            if (!banded) {
                std::vector<uint8_t> mask(size_t(grid.nodes()), 0);
                const auto mark = [&](const Point& p, const char* outside) {
                    int64_t base; std::array<double,3> f;
                    if (!grid.locate(p, base, f)) throw std::invalid_argument(outside);
                    for (int c = 0; c < corners; ++c) mask[base + offsets[c]] = 1;
                };
                if (columned) {
                    const auto& columns = options.columns;
                    std::vector<uint8_t> flat(size_t(grid.shape[0] * grid.shape[1]), 0);
                    for (int64_t r = 0; r < columns.rows; ++r) for (int64_t c = 0; c < columns.columns; ++c) {
                        if (!columns.mask[size_t(r * columns.columns + c)]) continue;
                        const double x = (double(c) * columns.cell - grid.origin[0]) / cell, y = (double(r) * columns.cell - grid.origin[1]) / cell;
                        for (const double j : {std::floor(y), std::ceil(y)}) for (const double i : {std::floor(x), std::ceil(x)})
                            flat[size_t(std::clamp<int64_t>(int64_t(j), 0, grid.shape[1] - 1) * grid.shape[0] + std::clamp<int64_t>(int64_t(i), 0, grid.shape[0] - 1))] = 1;
                    }
                    for (int64_t k = 0; k < grid.shape[2]; ++k) {
                        if (grid.height(k) < columns.low - cell || grid.height(k) > columns.high + cell) continue;
                        for (size_t m = 0; m < flat.size(); ++m) if (flat[m]) mask[size_t(k * stride[2]) + m] = 1;
                    }
                } else {
                    for (size_t i = 0; i < samples; ++i) mark(pointAt(xyz, i), "a winding field sample lies outside the box");
                    for (size_t i = 0; i < bounds; ++i) mark(pointAt(boundXyz, i), "a winding field bound lies outside the box");
                }
                dilate(mask, grid, reach, radius, inner);
                for (size_t m = 0; m < mask.size(); ++m) if (mask[m]) near.push_back(winding_field::Place(m));
                if (!index && options.start) {
                    const auto closest = closestPoints(grid, sheetPoints, std::numeric_limits<double>::infinity());
                    winding_field::PlacedNodes where;
                    where.place(grid.shape.data(), closest.nodes);
                    away.assign(near.size(), std::numeric_limits<double>::infinity()); nearest.assign(near.size(), -1);
                    for (size_t c = 0; c < near.size(); ++c)
                        if (const auto at = where.at(near[c]); at != where.nodes) { away[c] = closest.away[size_t(at)]; nearest[c] = closest.nearest[size_t(at)]; }
                }
            } else {
                // In cells, the nodes within `bandCells` are solved and four cells more hold the coarser level's field
                // around them: a solved node and its neighbours then have every node of their curvature stencils (the
                // whole cells take one off the edge). As a distance the band is four cells wider on every level, so
                // that every node has the coarser level's around it.
                auto closest = nearPoints(grid, sheetPoints, options.bandCells > 0 ? (options.bandCells + (options.bendChange > 0 ? 4 : 2)) * cell : std::max(options.band, options.bandUnder) + 4 * cell, inner);
                near = std::move(closest.nodes); away = std::move(closest.away); nearest = std::move(closest.nearest);
            }
            lap("near nodes");
            active.assign(near.size(), 1);
            // Every one of `count` things, in parts at once.
            const size_t grain = 4096;
            const auto each = [&](size_t count, const auto& work) {
                objects::parallelFor((count + grain - 1) / grain, inner, [&](size_t part) { for (size_t c = part * grain; c < std::min(count, (part + 1) * grain); ++c) work(c, part); });
            };
            std::vector<uint8_t> solved;
            const auto nodePoint = [&](int64_t m) {
                return Point{grid.origin[0] + cell * double(m % grid.shape[0]), grid.origin[1] + cell * double(m / grid.shape[0] % grid.shape[1]), grid.height(m / (grid.shape[0] * grid.shape[1]))};
            };
            int64_t count[6] = {};  // nodes: within the width, not beside the edge, on the side's width, inside the box, with the field before, with the coarser nodes
            const auto counted = [&] { return int64_t(std::count(active.begin(), active.end(), uint8_t(1))); };
            if (banded) {
                // At least two nodes inside the box.
                std::vector<std::array<int64_t,4>> counts((near.size() + grain - 1) / grain, std::array<int64_t,4>{});
                each(near.size(), [&](size_t c, size_t part) {
                    const int64_t m = near[c];
                    const bool rim = sheetRim[size_t(nearest[c])];
                    ++counts[part][0];
                    counts[part][1] += !rim;
                    // A field that starts as the distance from the sheet is over the sheet only: beside its edge that
                    // distance says nothing of the windings.
                    bool inside = options.before || !rim;
                    // On the side of falling windings the band may be another width.
                    if (inside && options.bandUnder > 0 && away[c] > options.bandUnder + 4 * cell)
                        inside = dot(minus(nodePoint(m), pointAt(sheetPoints, size_t(nearest[c]))), pointAt(sheetNormals, size_t(nearest[c]))) > 0;
                    counts[part][2] += inside;
                    const int64_t ijk[3] = {m % grid.shape[0], m / grid.shape[0] % grid.shape[1], m / (grid.shape[0] * grid.shape[1])};
                    for (size_t a = 0; a < 3; ++a) inside = inside && ijk[a] >= 2 && ijk[a] < grid.shape[a] - 2;
                    active[c] = inside;
                    counts[part][3] += inside;
                });
                for (const auto& part : counts) for (int e = 0; e < 4; ++e) count[e] += part[size_t(e)];
            }
            // With the field before: only where it is, and the coarsest level starts as it.
            std::vector<double> begun;
            std::vector<uint8_t> fresh(near.size(), 0);  // the field before has none there (around a level set): solved, wherever it is in the band
            if (options.before) {
                if (!index || options.joint) begun.assign(near.size(), 0.);
                each(near.size(), [&](size_t c, size_t) {
                    if (!active[c]) return;
                    double value;
                    if (!held(*options.before, nodePoint(near[c]), value)) {
                        if (!options.around) { active[c] = 0; return; }
                        // (What it starts as where no node with the field before is to be reached: else see continueStart.)
                        fresh[c] = 1;
                        const size_t q = size_t(nearest[c]);
                        value = sheetLevel[q] + dot(minus(nodePoint(near[c]), pointAt(sheetPoints, q)), pointAt(sheetNormals, q)) / options.spacing;
                    }
                    if (!index || options.joint) begun[c] = value;
                });
            }

            lap("sides and field before");
            if (banded) {
                count[4] = counted();
                // Every node has the nodes of the coarser level it lies between: its start is theirs, and rises as theirs.
                if (index) {
                    const auto& coarser = inputs[index - 1];
                    const auto around = cornerOffsets(coarserGrid);
                    each(near.size(), [&](size_t c, size_t) {
                        if (!active[c]) return;
                        int64_t base; std::array<double,3> f;
                        bool all = false;
                        if (coarserGrid.locate(nodePoint(near[c]), base, f)) {
                            all = true;
                            // Those it lies between: a node on a coarser node has that one alone.
                            std::array<double,corners> share; std::array<std::array<double,corners>,3> unused;
                            trilinear(f, share, unused);
                            for (int e = 0; e < corners; ++e) all = all && (!(share[e] > 1e-9) || coarser.at(base + around[e]) != coarser.nodes);
                        }
                        if (!all) active[c] = 0;
                    });
                }
                count[5] = counted();
                lap("coarser nodes");
                // Only the nodes of whole cells: every node then has a neighbour along every axis, to rise along and
                // to bend with.
                {
                    winding_field::PlacedNodes where;
                    where.place(grid.shape.data(), near, inner);
                    // The cells whose lowest corner a node is, then the nodes that are a corner of one.
                    std::vector<uint8_t> full(near.size(), 0), whole(near.size(), 0);
                    each(near.size(), [&](size_t c, size_t) {
                        const int64_t m = near[c];
                        const int64_t ijk[3] = {m % grid.shape[0], m / grid.shape[0] % grid.shape[1], m / (grid.shape[0] * grid.shape[1])};
                        if (!active[c] || ijk[0] + 1 >= grid.shape[0] || ijk[1] + 1 >= grid.shape[1] || ijk[2] + 1 >= grid.shape[2]) return;
                        bool all = true;
                        for (int e = 1; e < corners && all; ++e) { const auto corner = where.at(m + offsets[e]); all = corner != where.nodes && active[size_t(corner)]; }
                        full[c] = all;
                    });
                    each(near.size(), [&](size_t c, size_t) {
                        const int64_t m = near[c];
                        const int64_t ijk[3] = {m % grid.shape[0], m / grid.shape[0] % grid.shape[1], m / (grid.shape[0] * grid.shape[1])};
                        bool any = false;
                        for (int e = 0; e < corners && !any; ++e) {
                            if (ijk[0] < (e & 1) || ijk[1] < ((e >> 1) & 1) || ijk[2] < ((e >> 2) & 1)) continue;
                            const auto cell = where.at(m - offsets[e]);
                            any = cell != where.nodes && full[size_t(cell)];
                        }
                        whole[c] = any;
                    });
                    active = std::move(whole);
                    if (options.around && !begun.empty()) {
                        const auto continued = continueStart(where, near, active, fresh, stride, begun, inner);
                        if (options.progress && continued[0]) options.progress("winding field band, " + std::to_string(cell) + "-voxel level: " + std::to_string(continued[0]) +
                            " nodes without the field before start as its continuation, " + std::to_string(continued[1]) + " iterations");
                    }
                }
                lap("whole cells");
                solved.assign(active.size(), 0);
                each(active.size(), [&](size_t c, size_t) { solved[c] = active[c] && (!(options.bandCells > 0) || away[c] <= options.bandCells * cell || fresh[c]); });
                coarserGrid = grid;
                if (options.progress) options.progress("winding field band, " + std::to_string(cell) + "-voxel level, box " + std::to_string(grid.shape[0]) + " x " + std::to_string(grid.shape[1]) + " x " + std::to_string(grid.shape[2]) +
                    ": nodes within the width " + std::to_string(count[0]) + ", not beside the sheet's edge " + std::to_string(count[1]) + ", within the side's width " + std::to_string(count[2]) +
                    ", inside the box " + std::to_string(count[3]) + ", with the field before " + std::to_string(count[4]) + ", with the coarser level's nodes " + std::to_string(count[5]) +
                    ", of whole cells " + std::to_string(counted()) + ", solved " + std::to_string(std::count(solved.begin(), solved.end(), uint8_t(1))));
            }
            winding_field::LevelInput in;
            std::copy(grid.origin.begin(), grid.origin.end(), in.lattice.origin);
            std::copy(grid.shape.begin(), grid.shape.end(), in.lattice.shape);
            in.lattice.cell = cell;
            if (graded) in.lattice.flat = options.grade.step / options.cell;
            std::vector<size_t> from;  // which of `near` each node is
            {
                // The kept ones in order: counted per part, then filled.
                std::vector<size_t> first((near.size() + grain - 1) / grain + 1, 0);
                each(near.size(), [&](size_t c, size_t part) { first[part + 1] += active[c]; });
                for (size_t part = 0; part + 1 < first.size(); ++part) first[part + 1] += first[part];
                std::vector<winding_field::Place> nodes(first.back());
                from.resize(first.back());
                objects::parallelFor(first.size() - 1, inner, [&](size_t part) {
                    size_t to = first[part];
                    for (size_t c = part * grain; c < std::min(near.size(), (part + 1) * grain); ++c) if (active[c]) { nodes[to] = near[c]; from[to++] = c; }
                });
                in.place(in.lattice.shape, nodes, inner);
            }
            lap("nodes placed");
            // Per node, what `near` has.
            const auto ofNodes = [&](const auto& all) {
                std::decay_t<decltype(all)> out(from.size());
                each(from.size(), [&](size_t n, size_t) { out[n] = all[from[n]]; });
                return out;
            };
            WindingFieldLevelReport report;
            report.cell = cell; report.nodes = grid.nodes(); report.activeNodes = in.nodes;

            // The rows, in parts of the samples, bounds and normals in turn: a row on the cell of p pulls its value
            // into [low, high]. Outside the band a sample has no nodes.
            // Twice over the items: counted per part, then written to their places (a part's rows gathered in vectors of
            // its own and copied after cost several times the rows themselves, in allocations).
            struct Rows { size_t rows = 0; Point direction{}; int64_t normalRows = 0; const char* outside = nullptr; };
            const size_t rowGrain = 4096, rowItems = samples + bounds + normals;
            std::vector<Rows> rowParts((rowItems + rowGrain - 1) / rowGrain);
            std::vector<size_t> rowFrom(rowParts.size() + 1, 0);
            std::vector<int64_t> rowBase;
            const auto rowsOf = [&](bool write) {
                objects::parallelFor(rowParts.size(), inner, [&](size_t part) {
                    Rows& rows = rowParts[part];
                    size_t to = rowFrom[part];
                    std::array<double,corners> w; std::array<std::array<double,corners>,3> d;
                    const auto cellOf = [&](const Point& p, int64_t& base) {
                        std::array<double,3> f;
                        if (!grid.locate(p, base, f)) return false;
                        for (int c = 0; c < corners; ++c) if (in.at(base + offsets[c]) == in.nodes) return false;
                        if (write) trilinear(f, w, d);
                        return true;
                    };
                    const auto row = [&](int64_t base, const std::array<double,corners>& coefficient, double rowWeight, double rowLow, double rowHigh) {
                        if (!write) { ++rows.rows; return; }
                        rowBase[to] = base;
                        std::copy(coefficient.begin(), coefficient.end(), in.rowCoefficient.begin() + std::ptrdiff_t(to * corners));
                        in.rowWeight[to] = rowWeight / options.spacing; in.rowLow[to] = rowLow; in.rowHigh[to] = rowHigh;
                        ++to;
                    };
                    for (size_t item = part * rowGrain; item < std::min(rowItems, (part + 1) * rowGrain); ++item) {
                        int64_t base;
                        if (item < samples + bounds) {
                            const bool sample = item < samples; const size_t i = sample ? item : item - samples;
                            if (!cellOf(pointAt(sample ? xyz : boundXyz, i), base)) {
                                if (!banded) rows.outside = sample ? "a winding field sample touches the box boundary" : "a winding field bound touches the box boundary";
                                continue;
                            }
                            if (sample) row(base, w, weight[i], value[i], value[i]); else row(base, w, boundWeight[i], boundLow[i], boundHigh[i]);
                            continue;
                        }
                        // The normals: the gradient has no component along the two tangents of the sheet there.
                        // Their mean is the one direction of the coarsest level.
                        const size_t i = item - samples - bounds;
                        if (!cellOf(pointAt(normalXyz, i), base)) continue;
                        Point direction = pointAt(normal, i);
                        if (!normalize(direction)) { rows.outside = "a winding field normal is zero or not finite"; continue; }
                        if (!write) { for (size_t a = 0; a < 3; ++a) rows.direction[a] += normalWeight[i] * direction[a]; ++rows.normalRows; }
                        if (!(options.normalWeight > 0)) continue;
                        Point t1 = cross(direction, std::abs(direction[0]) < .7 ? Point{1, 0, 0} : Point{0, 1, 0});
                        normalize(t1);
                        for (const auto& t : {t1, cross(direction, t1)}) {
                            std::array<double,corners> coefficient{};
                            if (write) for (int c = 0; c < corners; ++c) coefficient[c] = (t[0]*d[0][c] + t[1]*d[1][c] + t[2]*d[2][c]) * options.spacing / cell;
                            row(base, coefficient, options.normalWeight * normalWeight[i], 0., 0.);
                        }
                    }
                });
            };
            rowsOf(false);
            report.valueRows = int64_t(samples);
            for (size_t part = 0; part < rowParts.size(); ++part) {
                const Rows& rows = rowParts[part];
                if (rows.outside) throw std::invalid_argument(rows.outside);
                for (size_t a = 0; a < 3; ++a) in.direction[a] += rows.direction[a];
                report.normalRows += rows.normalRows;
                rowFrom[part + 1] = rowFrom[part] + rows.rows;
            }
            rowBase.resize(rowFrom.back());
            in.rowCoefficient.resize(rowBase.size() * corners); in.rowWeight.resize(rowBase.size()); in.rowLow.resize(rowBase.size()); in.rowHigh.resize(rowBase.size());
            rowsOf(true);
            // (Only a level without a start sheet or a field before starts from it.)
            Point mean{in.direction[0], in.direction[1], in.direction[2]};
            if (normalize(mean)) in.direction = mean;
            else if (!options.start && !options.before) throw std::invalid_argument("the winding field normals have no common direction");
            lap("rows");
            // The rows by cell, the cells by their first node, and the cells transposed: grouped by node so that every
            // node is written by one thread. Both groupings by counting, the listed ones at once: `listed` things
            // grouped by their node, each group put in order after; `ends` is then where every node's group ends.
            const auto ranged = [&](winding_field::Index r) { return in.rowLow[r] != in.rowHigh[r]; };
            std::vector<winding_field::Index> ends;
            const auto byNode = [&](size_t listed, const auto& node) {
                ends.assign(size_t(in.nodes) + 1, 0);
                each(listed, [&](size_t e, size_t) { __atomic_fetch_add(&ends[size_t(node(e)) + 1], 1, __ATOMIC_RELAXED); });
                for (size_t n = 0; n < size_t(in.nodes); ++n) ends[n + 1] += ends[n];
                std::vector<winding_field::Index> out(listed);
                each(listed, [&](size_t e, size_t) { out[size_t(__atomic_fetch_add(&ends[size_t(node(e))], 1, __ATOMIC_RELAXED))] = winding_field::Index(e); });
                return out;
            };
            std::vector<winding_field::Index> rowNode(rowBase.size());
            each(rowBase.size(), [&](size_t r, size_t) { rowNode[r] = in.at(rowBase[r]); });
            in.cellRow = byNode(rowBase.size(), [&](size_t r) { return rowNode[r]; });
            for (size_t n = 0, from = 0; n < size_t(in.nodes); from = size_t(ends[n++])) if (size_t(ends[n]) > from) in.cellStart.push_back(winding_field::Index(from));
            const size_t cells = in.cellStart.size();
            in.cellStart.push_back(winding_field::Index(rowBase.size()));
            in.rowCell.resize(rowBase.size()); in.cellSplit.resize(cells); in.cellNode.resize(cells * corners);
            each(cells, [&](size_t e, size_t) {
                // Within a cell the rows with one wanted value first.
                std::sort(in.cellRow.begin() + in.cellStart[e], in.cellRow.begin() + in.cellStart[e + 1], [&](auto a, auto b) { return ranged(a) != ranged(b) ? ranged(b) : a < b; });
                const int64_t base = rowBase[size_t(in.cellRow[size_t(in.cellStart[e])])];
                for (int c = 0; c < corners; ++c) in.cellNode[e * corners + size_t(c)] = in.at(base + offsets[c]);
                in.cellSplit[e] = in.cellStart[e];
                for (auto at = in.cellStart[e]; at < in.cellStart[e + 1]; ++at) {
                    in.rowCell[size_t(in.cellRow[size_t(at)])] = winding_field::Index(e);
                    if (!ranged(in.cellRow[size_t(at)])) in.cellSplit[e] = at + 1;
                }
            });
            in.entrySlot = byNode(in.cellNode.size(), [&](size_t slot) { return in.cellNode[slot]; });
            for (size_t n = 0, from = 0; n < size_t(in.nodes); from = size_t(ends[n++]))
                if (size_t(ends[n]) > from) { in.touchedNode.push_back(winding_field::Index(n)); in.touchedStart.push_back(winding_field::Index(from)); }
            in.touchedStart.push_back(winding_field::Index(in.entrySlot.size()));
            each(in.touchedNode.size(), [&](size_t t, size_t) { std::sort(in.entrySlot.begin() + in.touchedStart[t], in.entrySlot.begin() + in.touchedStart[t + 1]); });
            lap("rows by cell");
            if (!depth) {
                field.origin = grid.origin; field.cell = cell; field.shape = grid.shape;
                field.heights = heights;
            }
            if ((!index || options.joint) && options.before) in.start = ofNodes(begun);
            else if (!index && options.start) {
                // The coarsest level starts as the distance from the start sheet in windings, toward its normals.
                // Beside the sheet's edge it is the distance from the sheet's plane there.
                std::vector<double> begin(near.size(), 0.);
                for (size_t c = 0; c < near.size(); ++c) {
                    if (!active[c] || nearest[c] < 0) continue;
                    const double along = dot(minus(nodePoint(near[c]), pointAt(sheetPoints, size_t(nearest[c]))), pointAt(sheetNormals, size_t(nearest[c])));
                    begin[c] = (sheetRim[size_t(nearest[c])] ? along : (along < 0 ? -1. : 1.) * away[c]) / options.spacing;
                }
                in.start = ofNodes(begin);
            }
            in.heights = std::move(heights);
            in.lattice.heights = in.heights.empty() ? nullptr : in.heights.data();
            if (options.joint) {
                // All nodes are in the system; the coarsest level has a value of its own at each, a finer one where it would solve alone.
                const auto own = ofNodes(solved);
                in.own.assign(own.size(), 1.);
                if (index) for (size_t n = 0; n < own.size(); ++n) in.own[n] = own[n] ? 1. : 0.;
                in.solve.assign(own.size(), 1);
            } else
            if (!solved.empty()) in.solve = ofNodes(solved);
            lap("start and solved");
            if (options.progress) options.progress("winding field setup, " + std::to_string(cell) + "-voxel level, seconds: " + laps);
            report.setupSeconds = std::chrono::duration<double>(Clock::now() - started).count();
            inputs[index] = std::move(in); out[index] = report;
        });
        tell("levels set up");
        winding_field::SolveOptions solve;
        solve.spacing = options.spacing; solve.bend = options.bend;
        std::copy(options.stiff.begin(), options.stiff.end(), solve.stiff);
        solve.rising = options.risingAxis;
        solve.twist = options.twist; solve.twistFree = options.twistFree; solve.twistLesser = options.twistLesser; solve.moving = options.movingGuide; solve.joint = options.joint;
        solve.change = options.bendChange; solve.pocketReach = options.pocketReach; solve.straight = options.straight; solve.span = options.straightReach; solve.smooth = options.straightSmooth;
        solve.least = options.minGradient / options.spacing; solve.focus = options.focus; solve.floor = options.barrierFloor; solve.settle = options.settle; solve.reach = options.barrierReach; solve.start = options.barrierStart;
        solve.iterations = options.iterations; solve.progress = options.progress; solve.coarse = options.coarse; solve.rounds = options.rounds; solve.tolerance = options.tolerance;
        std::vector<winding_field::LevelOutcome> outcomes;
        std::vector<double> values;
        if (options.device >= 0) {
#ifdef VC_OBJECT_STORE_HAS_CUDA
            // The levels solved on the host do not wait for the device.
            values = winding_field::solveLevelsCuda(inputs, solve, outcomes, options.device);
            device.get();
#else
            throw std::runtime_error("this build has no CUDA winding field solve (VC_OBJECT_STORE_WITH_CUDA)");
#endif
        } else {
            winding_field::HostBackend backend{options.workers};
            std::vector<std::unique_ptr<winding_field::Rung<winding_field::HostBackend>>> ladder;
            values = winding_field::solveLevels(backend, inputs, 0, inputs.size(), solve, outcomes, ladder);
        }
        tell("levels solved");
        for (size_t l = 0; l < out.size(); ++l) {
            out[l].solvedNodes = outcomes[l].solved; out[l].boundRows = outcomes[l].heldBounds; out[l].rounds = outcomes[l].rounds; out[l].iterations = outcomes[l].iterations;
            out[l].startSeconds = outcomes[l].startSeconds; out[l].solveSeconds = outcomes[l].solveSeconds;
            out[l].narrowNodes = outcomes[l].narrow; out[l].tightNodes = outcomes[l].tight;
            out[l].residual = outcomes[l].residual; out[l].minRise = outcomes[l].minRise * options.spacing; out[l].converged = outcomes[l].converged; out[l].left = outcomes[l].left;
        }
        auto& last = inputs.back();
        values.push_back(0.);
        field.values = std::move(values); field.block = std::move(last.block); field.slot = std::move(last.slot);
        std::copy(last.blocks, last.blocks + 3, field.blocks.begin());
        tell("values placed");
        return out;
    };
    field.levels = reports();
    if (options.progress) options.progress("winding field: returned");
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
    // Why the last projection failed: 0 it left the field's nodes, 1 it did not reach the level set.
    int why = 0;
    const auto project = [&](Point& p, Point& normal) {
        for (int iteration = 0; iteration < 20; ++iteration) {
            double value; Point gradient;
            why = 0;
            if (!field.sample(p, value, gradient)) return false;
            why = 1;
            const double squared = dot(gradient, gradient);
            if (!(squared > 1e-18)) return false;
            const double move = (value - options.level) / squared;
            p = axpy(p, -move, gradient);
            if (std::abs(move) * std::sqrt(squared) < 1e-3) {
                normal = gradient;
                if (!normalize(normal)) return false;
                why = 0;
                return field.sample(p, value, gradient);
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
        if (!project(guess, pointNormal) || !fit(guess, pointNormal, found, 10)) { ++out.rejected[why]; continue; }
        if (!acceptable(guess, found)) { ++out.rejected[2]; continue; }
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

namespace {
// The segment from a to b passes through the inside of the triangle p, q, r.
bool pierces(const Point& a, const Point& b, const Point& p, const Point& q, const Point& r)
{
    const Point d = minus(b, a), e1 = minus(q, p), e2 = minus(r, p), h = cross(d, e2);
    const double det = dot(e1, h);
    if (det == 0) return false;
    const Point s = minus(a, p), g = cross(s, e1);
    const double u = dot(s, h) / det, v = dot(d, g) / det, t = dot(e2, g) / det;
    return u > 0 && v > 0 && u + v < 1 && t > 0 && t < 1;
}
}

int64_t windingSurfaceSelfIntersections(const WindingSurface& surface, std::size_t workers)
{
    // The triangles, and the boxes of a grid about as wide as they are that each one's bounds touch.
    std::vector<std::array<int64_t,3>> triangles;
    double edges = 0;
    for (int64_t r = 0; r + 1 < surface.rows; ++r) for (int64_t c = 0; c + 1 < surface.columns; ++c) {
        const int64_t i = r*surface.columns + c, right = i + 1, below = i + surface.columns, across = below + 1;
        if (!surface.valid[i] || !surface.valid[right] || !surface.valid[below] || !surface.valid[across]) continue;
        triangles.push_back({i, right, across}); triangles.push_back({i, across, below});
        edges += norm(minus(pointAt(surface.xyz, right), pointAt(surface.xyz, i)));
    }
    if (triangles.empty()) return 0;
    const double box = 2 * edges / double(triangles.size() / 2);
    if (!(box > 0)) throw std::invalid_argument("the winding surface has no extent");
    const auto bounds = [&](const std::array<int64_t,3>& t, std::array<int64_t,3>& low, std::array<int64_t,3>& high) {
        for (size_t a = 0; a < 3; ++a) {
            const double x = surface.xyz[3*t[0] + a], y = surface.xyz[3*t[1] + a], z = surface.xyz[3*t[2] + a];
            low[a] = int64_t(std::floor(std::min({x, y, z}) / box)); high[a] = int64_t(std::floor(std::max({x, y, z}) / box));
        }
    };
    struct Hash { size_t operator()(const std::array<int64_t,3>& b) const { return size_t((uint64_t(b[0]) * 0x9E3779B97F4A7C15ull) ^ (uint64_t(b[1]) * 0xC2B2AE3D27D4EB4Full) ^ (uint64_t(b[2]) * 0x165667B19E3779F9ull)); } };
    std::unordered_map<std::array<int64_t,3>, std::vector<int64_t>, Hash> boxes;
    for (size_t n = 0; n < triangles.size(); ++n) {
        std::array<int64_t,3> low, high;
        bounds(triangles[n], low, high);
        for (int64_t x = low[0]; x <= high[0]; ++x) for (int64_t y = low[1]; y <= high[1]; ++y) for (int64_t z = low[2]; z <= high[2]; ++z) boxes[{x, y, z}].push_back(int64_t(n));
    }
    std::vector<const std::pair<const std::array<int64_t,3>, std::vector<int64_t>>*> lists;
    for (const auto& entry : boxes) if (entry.second.size() > 1) lists.push_back(&entry);
    std::vector<int64_t> found(lists.size(), 0);
    objects::parallelFor((lists.size() + 255) / 256, workers, [&](size_t block) {
        for (size_t l = block*256; l < std::min(lists.size(), (block + 1)*256); ++l) {
            const auto& list = lists[l]->second;
            for (size_t i = 0; i < list.size(); ++i) for (size_t j = i + 1; j < list.size(); ++j) {
                const auto& s = triangles[size_t(list[i])]; const auto& t = triangles[size_t(list[j])];
                bool common = false;
                for (const auto a : s) for (const auto b : t) common |= a == b;
                if (common) continue;
                // A pair is counted in the first box the two have in common.
                std::array<int64_t,3> lowS, highS, lowT, highT;
                bounds(s, lowS, highS); bounds(t, lowT, highT);
                bool first = true;
                for (size_t a = 0; a < 3; ++a) first &= std::max(lowS[a], lowT[a]) == lists[l]->first[a];
                if (!first) continue;
                const Point p[3] = {pointAt(surface.xyz, size_t(s[0])), pointAt(surface.xyz, size_t(s[1])), pointAt(surface.xyz, size_t(s[2]))};
                const Point q[3] = {pointAt(surface.xyz, size_t(t[0])), pointAt(surface.xyz, size_t(t[1])), pointAt(surface.xyz, size_t(t[2]))};
                bool through = false;
                for (int e = 0; e < 3 && !through; ++e)
                    through = pierces(p[e], p[(e + 1) % 3], q[0], q[1], q[2]) || pierces(q[e], q[(e + 1) % 3], p[0], p[1], p[2]);
                found[l] += through;
            }
        }
    });
    return std::accumulate(found.begin(), found.end(), int64_t{0});
}

std::vector<float> windingFieldReach(std::span<const double> xyz, std::span<const double> weight, std::span<const double> at,
                                     double spacing, double bend, double most, std::size_t workers)
{
    if (xyz.size() != 3 * weight.size() || at.size() % 3 || !(spacing > 0) || !(bend > 0) || !(most >= 1)) throw std::invalid_argument("windingFieldReach: sizes or weights");
    std::vector<float> out(at.size() / 3, std::numeric_limits<float>::quiet_NaN());
    if (weight.empty()) { for (std::size_t i = 0; i < out.size(); ++i) if (!std::isnan(at[3 * i])) out[i] = float(most); return out; }
    // The samples in cells of 1, 2, 4, ... voxels: per cell with samples their weight and its centre, the cells in
    // the order of their place (x, y, z packed, 21 bits each).
    struct Level { std::vector<uint64_t> key; std::vector<double> weight; std::vector<std::array<double,3>> centre; };
    std::array<double,3> low{1e300, 1e300, 1e300};
    for (std::size_t i = 0; i < weight.size(); ++i) for (std::size_t a = 0; a < 3; ++a) low[a] = std::min(low[a], xyz[3 * i + a]);
    const auto merged = [&](std::vector<uint64_t> key, const std::vector<double>& w, const std::vector<std::array<double,3>>& c) {
        std::vector<std::size_t> order(key.size());
        std::iota(order.begin(), order.end(), std::size_t{0});
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return key[a] < key[b]; });
        Level level;
        for (const std::size_t i : order) {
            if (!(w[i] > 0)) continue;
            if (level.key.empty() || level.key.back() != key[i]) { level.key.push_back(key[i]); level.weight.push_back(0); level.centre.push_back({0, 0, 0}); }
            level.weight.back() += w[i];
            for (std::size_t a = 0; a < 3; ++a) level.centre.back()[a] += w[i] * c[i][a];
        }
        for (std::size_t n = 0; n < level.key.size(); ++n) for (std::size_t a = 0; a < 3; ++a) level.centre[n][a] /= level.weight[n];
        return level;
    };
    const uint64_t mask = (uint64_t{1} << 21) - 1;
    std::vector<Level> levels;
    {
        std::vector<uint64_t> key(weight.size());
        std::vector<std::array<double,3>> centre(weight.size());
        for (std::size_t i = 0; i < weight.size(); ++i) {
            uint64_t k = 0;
            for (std::size_t a = 0; a < 3; ++a) {
                centre[i][a] = xyz[3 * i + a];
                const double place = std::floor(xyz[3 * i + a] - low[a]);
                if (!(place >= 0) || place > double(mask)) throw std::invalid_argument("windingFieldReach: a sample is not a number or the samples span more than 2^21 voxels");
                k = k << 21 | uint64_t(place);
            }
            key[i] = k;
        }
        levels.push_back(merged(std::move(key), std::vector<double>(weight.begin(), weight.end()), centre));
    }
    while (double(uint64_t{1} << levels.size()) <= most) {
        const Level& fine = levels.back();
        std::vector<uint64_t> key(fine.key.size());
        for (std::size_t n = 0; n < key.size(); ++n) key[n] = (fine.key[n] >> 43 << 42) | ((fine.key[n] >> 22 & (mask >> 1)) << 21) | (fine.key[n] >> 1 & (mask >> 1));
        levels.push_back(merged(std::move(key), fine.weight, fine.centre));
    }
    // S(L) at p.
    const auto within = [&](const double* p, double L) {
        const std::size_t l = std::min(levels.size() - 1, std::size_t(std::max(0., std::floor(std::log2(L)))));
        const Level& level = levels[l];
        const double cell = double(uint64_t{1} << l);
        int64_t from[3], to[3];
        for (std::size_t a = 0; a < 3; ++a) {
            from[a] = std::max<int64_t>(0, int64_t(std::floor((p[a] - L - low[a]) / cell)));
            to[a] = std::min<int64_t>(int64_t(mask >> l), int64_t(std::floor((p[a] + L - low[a]) / cell)));
        }
        double sum = 0;
        for (int64_t i = from[0]; i <= to[0]; ++i) for (int64_t j = from[1]; j <= to[1]; ++j) {
            if (to[2] < from[2]) continue;
            const uint64_t first = uint64_t(i) << 42 | uint64_t(j) << 21 | uint64_t(from[2]), last = uint64_t(i) << 42 | uint64_t(j) << 21 | uint64_t(to[2]);
            for (std::size_t n = std::size_t(std::lower_bound(level.key.begin(), level.key.end(), first) - level.key.begin()); n < level.key.size() && level.key[n] <= last; ++n) {
                double d = 0;
                for (std::size_t a = 0; a < 3; ++a) d += (level.centre[n][a] - p[a]) * (level.centre[n][a] - p[a]);
                if (d <= L * L) sum += level.weight[n];
            }
        }
        return sum;
    };
    const double held = 4. / 3 * std::numbers::pi * bend * spacing * spacing;
    objects::parallelFor(out.size(), workers, [&](std::size_t i) {
        const double* p = at.data() + 3 * i;
        if (std::isnan(p[0]) || std::isnan(p[1]) || std::isnan(p[2])) return;
        double before = 0, beforeL = 0;
        for (double L = 1;; L *= std::numbers::sqrt2) {
            if (L >= most) { out[i] = float(most); return; }
            const double now = within(p, L) * L;
            if (now >= held) {
                // Between the two the product taken as a power of L.
                out[i] = float(before > 0 && now > before ? beforeL * std::pow(L / beforeL, std::log(held / before) / std::log(now / before)) : L);
                return;
            }
            before = now; beforeL = L;
        }
    });
    return out;
}

}
