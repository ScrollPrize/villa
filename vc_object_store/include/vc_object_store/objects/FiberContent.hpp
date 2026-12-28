#pragma once
// The content of a stored fiber: its
// control points with their stable ids and annotations, and its line points.
#include "vc_object_store/geometry/Geometry.hpp"
#include <nlohmann/json.hpp>
#include <cstdint>
#include <optional>
#include <vector>

namespace vc::objects {

// Control point i's line index is the position of its coordinates in the line
// points (the ordered membership scan VC3D uses); -1 when the control is not
// on the line.
struct FiberPieceContent {
    std::vector<int64_t> controlIds;
    std::vector<geometry::Point> controlPoints;
    std::vector<nlohmann::json> annotations; // one object per control point
    std::vector<geometry::Point> linePoints;
    std::vector<int64_t> controlLineIndex;

    std::optional<size_t> indexOf(int64_t id) const;
    // Fill controlLineIndex from the coordinates (exact match, in order).
    void resolveLineIndices();
};
} // namespace vc::objects
