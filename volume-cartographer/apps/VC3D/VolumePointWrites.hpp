#pragma once

#include "vc/core/PointCollections.hpp"

#include <QString>

#include <opencv2/core.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

class CState;
class VCCollection;

namespace vc3d {

// Writes of points in the open volume's voxels into the point collections in
// memory. After a volume switch whose outgoing write failed, the collections
// in memory are still the previous volume's (CState::pointCollectionsCurrent()
// is false) and their pending edits are retried under that volume, so these
// writes refuse then, changing nothing. error, when given, says why.

// The reason a write is refused while the collections are the previous
// volume's.
QString previousVolumePointsPendingMessage();

// Makes collectionName hold exactly points, creating it when missing. Refuses
// and returns false, leaving the collection as it was, while the collections
// in memory are not the open volume's.
bool replaceVolumePoints(const CState& state, VCCollection& collections, const std::string& collectionName,
                         const std::vector<cv::Vec3f>& points, QString* error = nullptr);

// Adds a new collection, named by generateNewCollectionName(prefix), with
// metadata and points. Returns its id, or nullopt when the write is refused.
std::optional<uint64_t> addVolumePointCollection(const CState& state, VCCollection& collections,
                                                 const std::string& prefix, const CollectionMetadata& metadata,
                                                 const std::vector<cv::Vec3f>& points, QString* error = nullptr);

} // namespace vc3d
