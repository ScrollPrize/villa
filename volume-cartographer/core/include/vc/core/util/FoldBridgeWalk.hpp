#pragma once

#include "vc/core/util/SheetWalk.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <vector>

namespace vcr { class Array; }

namespace vc::sheet {

// Batched ZYX uint8 slab reader matching vcr::Array::read_many.
using FoldBridgeSlabReader = std::function<void(
    const std::vector<std::array<std::int64_t, 3>>& startsZyx,
    const std::vector<std::array<std::int64_t, 3>>& sizesZyx,
    const std::vector<std::uint8_t*>& outs)>;

// Grow one contiguous edge strip with FoldBridge3D (2D structure-tensor tangent
// + signed normal dipole lock + air-gap crossing barrier + coupled axial
// Viterbi DP) directly from a 3D uint8 volume (raw CT or surface prediction).
// Writes `walk.origins.size() * walk.cells` finite L0 `(x, y, z)` points into
// `guess` and is bitwise deterministic across `workers`. Returns which of
// them were extrapolated rather than traced.
std::vector<bool> walkSheetStripFoldBridge(const SheetWalk& walk,
                                           vcr::Array& volume,
                                           std::vector<cv::Vec3f>& guess,
                                           unsigned workers,
                                           const SheetWalkProgress& vertexCompleted = {});

// Sampler-injected entry point shared by walkSheetStripFoldBridge and unit tests.
std::vector<bool> walkSheetStripFoldBridgeWithSampler(const SheetWalk& walk,
                                                      const std::array<std::int64_t, 3>& shapeZyx,
                                                      const FoldBridgeSlabReader& readSlabs,
                                                      std::vector<cv::Vec3f>& guess,
                                                      unsigned workers,
                                                      const SheetWalkProgress& vertexCompleted = {});

// Grid coordinate of one extension fill vertex.
struct FoldBridgeGridCell {
    int row{0};
    int col{0};
};

// Reject any FoldBridge-traced vertex (and its downstream tail along that line)
// that would create a stretched/torn grid edge against an already-saved neighbor
// on the surface or against an adjacent traced vertex from another strip in the
// same round (e.g. multi-round CLI/Manual Grow when separate strips meet).
// `existingPoint(row, col)` returns the valid world point already on the surface
// at (row, col), or std::nullopt if out-of-bounds or invalid.
void guardFoldBridgeGridJoins(
    const SheetWalk& walk,
    const std::vector<FoldBridgeGridCell>& fill,
    const std::function<std::optional<cv::Vec3f>(int row, int col)>& existingPoint,
    std::vector<cv::Vec3f>& guess,
    std::vector<bool>& untraced);

} // namespace vc::sheet
