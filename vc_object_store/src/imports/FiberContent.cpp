#include "vc_object_store/objects/FiberContent.hpp"
#include "vc_object_store/objects/StoreReader.hpp"
#include "vc_object_store/store/GeometryViews.hpp"
#include <algorithm>
#include <bit>
#include <stdexcept>
#include <string>

namespace vc::objects {
std::optional<size_t> FiberPieceContent::indexOf(int64_t id) const
{
    const auto it = std::find(controlIds.begin(), controlIds.end(), id);
    if (it == controlIds.end()) return std::nullopt;
    return size_t(it - controlIds.begin());
}

void FiberPieceContent::resolveLineIndices()
{
    controlLineIndex.assign(controlPoints.size(), -1);
    size_t cursor = 0;
    for (size_t i = 0; i < controlPoints.size(); ++i) {
        for (size_t j = cursor; j < linePoints.size(); ++j) {
            if (linePoints[j] == controlPoints[i]) { controlLineIndex[i] = int64_t(j); cursor = j; break; }
        }
    }
}

} // namespace vc::objects
