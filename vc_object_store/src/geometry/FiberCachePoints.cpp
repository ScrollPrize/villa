#include "vc_object_store/geometry/FiberCachePoints.hpp"

#include "vc_object_store/ParallelFor.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace vc::geometry {

FiberCachePoints FiberCachePoints::select(std::span<const std::size_t> indices) const
{
    FiberCachePoints out;
    for (const auto i : indices) {
        out.xyz.insert(out.xyz.end(), xyz.begin() + std::ptrdiff_t(3 * i), xyz.begin() + std::ptrdiff_t(3 * i + 3));
        out.winding.push_back(winding[i]); out.phase.push_back(phase[i]); out.fiber.push_back(fiber[i]);
        out.traced.push_back(traced[i]); out.vertical.push_back(vertical[i]); out.lifted.push_back(lifted[i]);
        if (!normal.empty()) out.normal.push_back(normal[i]);
    }
    return out;
}

namespace {

// The points of the view's `blocks` whose solve position lies in [low, high]: H by block, then V by block.
FiberCachePoints pointsOf(const FiberCacheView& v, const WindingSeam& seam, std::span<const int64_t> blocks, const Point& low, const Point& high, bool unlifted,
                          std::size_t workers, bool normals)
{
    workers = std::max<std::size_t>(1, workers);
    struct One { Point x, traced; double winding, phase; bool lift; };
    // Point i of a block's family; false where it is not taken.
    const auto read = [&](const FiberCacheBlock& block, bool vertical, int64_t i, One& one) {
        float p[3];
        FiberCacheView::position(block, vertical ? v.vXyz : v.hXyz, i, p);
        one.traced = {p[0], p[1], p[2]};
        one.x = one.traced;
        one.winding = double((vertical ? v.vWinding : v.hWinding)[i]); one.phase = seam.windingPhase(one.x);
        one.lift = !vertical || v.vLift[i] != kFiberCacheNoLift;
        if (!one.lift && !unlifted) return false;
        if (vertical && one.lift) {
            float n[3];
            FiberCacheView::normal(v.vNormal, i, n);
            const double by = double(v.vLift[i]) * v.liftUnit;
            for (int a = 0; a < 3; ++a) one.x[std::size_t(a)] += by * n[a];
            // The winding stays that of the unlifted point: a lift across the seam changes the phase by about a turn.
            const double moved = seam.windingPhase(one.x);
            one.winding -= std::round(moved - one.phase);
            one.phase = moved;
        }
        for (std::size_t a = 0; a < 3; ++a) if (one.x[a] < low[a] || one.x[a] > high[a]) return false;
        return true;
    };
    // Per family and block: counted, then written at its place.
    const std::size_t entries = 2 * blocks.size();
    const auto each = [&](std::size_t entry, const auto& taken) {
        const bool vertical = entry >= blocks.size();
        const auto& block = v.blocks[blocks[entry % blocks.size()]];
        const int64_t first = vertical ? block.vFirst : block.hFirst, count = vertical ? block.vCount : block.hCount;
        One one;
        for (int64_t i = first; i < first + count; ++i) if (read(block, vertical, i, one)) taken(one, vertical, i);
    };
    std::vector<std::size_t> start(entries + 1, 0);
    objects::parallelFor(entries, workers, [&](std::size_t entry) { std::size_t n = 0; each(entry, [&](const One&, bool, int64_t) { ++n; }); start[entry + 1] = n; });
    for (std::size_t e = 0; e < entries; ++e) start[e + 1] += start[e];
    const std::size_t total = start[entries];
    FiberCachePoints out;
    out.xyz.resize(3 * total); out.winding.resize(total); out.phase.resize(total); out.fiber.resize(total);
    out.traced.resize(total); out.vertical.resize(total); out.lifted.resize(total);
    if (normals) out.normal.resize(total);
    objects::parallelFor(entries, workers, [&](std::size_t entry) {
        std::size_t at = start[entry];
        each(entry, [&](const One& one, bool vertical, int64_t i) {
            std::copy(one.x.begin(), one.x.end(), out.xyz.begin() + std::ptrdiff_t(3 * at));
            out.winding[at] = one.winding; out.phase[at] = one.phase; out.fiber[at] = (vertical ? v.vFiber : v.hFiber)[i];
            out.traced[at] = one.traced; out.vertical[at] = uint8_t(vertical); out.lifted[at] = uint8_t(one.lift);
            if (normals) {
                float n[3];
                FiberCacheView::normal(vertical ? v.vNormal : v.hNormal, i, n);
                out.normal[at] = {n[0], n[1], n[2]};
            }
            ++at;
        });
    });
    return out;
}

}  // namespace

FiberCachePoints fiberCachePoints(const FiberCacheView& v, const WindingSeam& seam, const Point& low, const Point& high, bool unlifted, std::size_t workers,
                                  bool normals)
{
    // The farthest a lift moves a point: the largest stored lift.
    const double reach = double(std::numeric_limits<int16_t>::max()) * v.liftUnit;
    std::vector<int64_t> blocks;
    for (int64_t b = 0; b < v.blockCount; ++b) {
        const int32_t corner[3] = {v.blocks[b].ix, v.blocks[b].iy, v.blocks[b].iz};
        bool near = true;
        for (int a = 0; a < 3; ++a)
            near = near && !(double(corner[a] + 1) * kFiberCacheBlockSize + reach < low[std::size_t(a)] || double(corner[a]) * kFiberCacheBlockSize - reach > high[std::size_t(a)]);
        if (near) blocks.push_back(b);
    }
    return pointsOf(v, seam, blocks, low, high, unlifted, workers, normals);
}

FiberCachePoints fiberCachePoints(const FiberCacheView& v, const WindingSeam& seam, std::span<const int64_t> blocks, bool unlifted, std::size_t workers, bool normals)
{
    return pointsOf(v, seam, blocks, Point{-1e300, -1e300, -1e300}, Point{1e300, 1e300, 1e300}, unlifted, workers, normals);
}

}  // namespace vc::geometry
