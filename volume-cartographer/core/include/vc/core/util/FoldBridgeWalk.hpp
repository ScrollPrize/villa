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

} // namespace vc::sheet
