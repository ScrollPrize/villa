#include "VolumePointWrites.hpp"

#include "CState.hpp"
#include "vc/ui/VCCollection.hpp"

#include <QObject>

namespace vc3d {

namespace {

bool refuse(const CState& state, QString* error)
{
    if (state.pointCollectionsCurrent()) {
        return false;
    }
    if (error) {
        *error = previousVolumePointsPendingMessage();
    }
    return true;
}

} // namespace

QString previousVolumePointsPendingMessage()
{
    return QObject::tr("The previous volume's point edits are not saved yet; points in the open volume wait "
                       "until they are.");
}

bool replaceVolumePoints(const CState& state, VCCollection& collections, const std::string& collectionName,
                         const std::vector<cv::Vec3f>& points, QString* error)
{
    if (refuse(state, error)) {
        return false;
    }
    if (const auto id = collections.getCollectionId(collectionName)) {
        collections.clearCollection(*id);
    }
    if (!points.empty()) {
        collections.addPoints(collectionName, points);
    }
    return true;
}

std::optional<uint64_t> addVolumePointCollection(const CState& state, VCCollection& collections,
                                                 const std::string& prefix, const CollectionMetadata& metadata,
                                                 const std::vector<cv::Vec3f>& points, QString* error)
{
    if (refuse(state, error)) {
        return std::nullopt;
    }
    const std::string name = collections.generateNewCollectionName(prefix);
    const uint64_t id = collections.addCollection(name);
    collections.setCollectionMetadata(id, metadata);
    collections.addPoints(name, points);
    return id;
}

} // namespace vc3d
