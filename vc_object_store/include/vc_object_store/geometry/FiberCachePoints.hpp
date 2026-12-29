#pragma once
// The points of a fiber cache (FiberCache.hpp) as the winding solves take them: every H point on the sheet of its
// winding; every V point lifted along its normal onto the H layer of its winding (its winding then that layer's, as
// on the unlifted side of the seam, and its phase there). In cache order: H points by block, then V points by block.
#include "vc_object_store/geometry/FiberCache.hpp"
#include "vc_object_store/geometry/FiberWinding.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace vc::geometry {

struct FiberCachePoints {
    std::vector<double> xyz, winding, phase;  // as the solves take them (V lifted where it has a lift)
    std::vector<int64_t> fiber;
    std::vector<Point> traced;                // where traced (V not lifted)
    std::vector<Point> normal;                // with `normals`: the stored normal (unit, signed inward)
    std::vector<uint8_t> vertical;
    std::vector<uint8_t> lifted;              // V with a lift (H: 1)
    std::size_t size() const { return winding.size(); }
    Point at(std::size_t i) const { return {xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]}; }
    // These points at `indices`, in that order.
    FiberCachePoints select(std::span<const std::size_t> indices) const;
};

// The points whose solve position (V lifted) lies in [low, high]; V points without a lift only with `unlifted` (their
// position then the traced one); with `normals` also their normals; on `workers` threads. Blocks that no point of,
// lifted as far as a lift reaches, can fall in are not read.
FiberCachePoints fiberCachePoints(const FiberCacheView& view, const WindingSeam& seam, const Point& low, const Point& high, bool unlifted = false,
                                  std::size_t workers = 1, bool normals = false);
// All the points of the view's `blocks` (indices of its block table), H by block then V by block.
FiberCachePoints fiberCachePoints(const FiberCacheView& view, const WindingSeam& seam, std::span<const int64_t> blocks, bool unlifted = false,
                                  std::size_t workers = 1, bool normals = false);

}  // namespace vc::geometry
