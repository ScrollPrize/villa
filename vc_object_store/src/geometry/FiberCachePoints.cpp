#include "vc_object_store/geometry/FiberCachePoints.hpp"

#include "vc_object_store/ParallelFor.hpp"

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

FiberCachePoints fiberCachePoints(const FiberCacheView& v, const WindingSeam& seam, const Point& low, const Point& high, bool unlifted, std::size_t workers,
                                  bool normals)
{
    const auto inside = [&](const Point& p) { for (int a = 0; a < 3; ++a) if (p[a] < low[a] || p[a] > high[a]) return false; return true; };
    // The farthest a lift moves a point: the largest stored lift.
    const double reach = double(std::numeric_limits<int16_t>::max()) * v.liftUnit;
    // Per family and block, then joined in that order.
    std::vector<FiberCachePoints> parts(std::size_t(2 * v.blockCount));
    objects::parallelFor(parts.size(), std::max<std::size_t>(1, workers), [&](std::size_t part) {
        const int vertical = int(part / std::size_t(v.blockCount));
        const auto& block = v.blocks[part % std::size_t(v.blockCount)];
        auto& out = parts[part];
        const int32_t corner[3] = {block.ix, block.iy, block.iz};
        for (int a = 0; a < 3; ++a)
            if (double(corner[a] + 1) * kFiberCacheBlockSize + reach < low[std::size_t(a)] || double(corner[a]) * kFiberCacheBlockSize - reach > high[std::size_t(a)]) return;
        const int64_t first = vertical ? block.vFirst : block.hFirst, count = vertical ? block.vCount : block.hCount;
        for (int64_t i = first; i < first + count; ++i) {
            float p[3];
            FiberCacheView::position(block, vertical ? v.vXyz : v.hXyz, i, p);
            const Point traced{p[0], p[1], p[2]};
            Point x = traced;
            double winding = double((vertical ? v.vWinding : v.hWinding)[i]), phase = seam.windingPhase(x);
            const bool lift = !vertical || v.vLift[i] != kFiberCacheNoLift;
            if (!lift && !unlifted) continue;
            if (vertical && lift) {
                float n[3];
                FiberCacheView::normal(v.vNormal, i, n);
                const double by = double(v.vLift[i]) * v.liftUnit;
                for (int a = 0; a < 3; ++a) x[std::size_t(a)] += by * n[a];
                // The winding stays that of the unlifted point: a lift across the seam changes the phase by about a turn.
                const double moved = seam.windingPhase(x);
                winding -= std::round(moved - phase);
                phase = moved;
            }
            if (!inside(x)) continue;
            out.xyz.insert(out.xyz.end(), x.begin(), x.end());
            out.winding.push_back(winding); out.phase.push_back(phase);
            out.fiber.push_back((vertical ? v.vFiber : v.hFiber)[i]);
            out.traced.push_back(traced); out.vertical.push_back(uint8_t(vertical)); out.lifted.push_back(uint8_t(lift));
            if (normals) {
                float n[3];
                FiberCacheView::normal(vertical ? v.vNormal : v.hNormal, i, n);
                out.normal.push_back({n[0], n[1], n[2]});
            }
        }
    });
    FiberCachePoints out;
    std::size_t total = 0;
    for (const auto& part : parts) total += part.size();
    out.xyz.reserve(3 * total); out.winding.reserve(total); out.phase.reserve(total); out.fiber.reserve(total);
    out.traced.reserve(total); out.vertical.reserve(total); out.lifted.reserve(total);
    if (normals) out.normal.reserve(total);
    for (auto& part : parts) {
        out.xyz.insert(out.xyz.end(), part.xyz.begin(), part.xyz.end());
        out.winding.insert(out.winding.end(), part.winding.begin(), part.winding.end());
        out.phase.insert(out.phase.end(), part.phase.begin(), part.phase.end());
        out.fiber.insert(out.fiber.end(), part.fiber.begin(), part.fiber.end());
        out.traced.insert(out.traced.end(), part.traced.begin(), part.traced.end());
        out.vertical.insert(out.vertical.end(), part.vertical.begin(), part.vertical.end());
        out.lifted.insert(out.lifted.end(), part.lifted.begin(), part.lifted.end());
        out.normal.insert(out.normal.end(), part.normal.begin(), part.normal.end());
        part = {};
    }
    return out;
}

}  // namespace vc::geometry
