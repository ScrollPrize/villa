#include "PointCollectionSync.hpp"

#include "CState.hpp"
#include "vc/core/StoredCollection.hpp"
#include "vc/core/types/Volume.hpp"
#include "vc/core/util/Logging.hpp"
#include "vc/ui/VCCollection.hpp"

#include <vc_object_store/objects/AttachedDocument.hpp>
#include <vc_object_store/objects/StoreReader.hpp>

#include <nlohmann/json.hpp>

#include <limits>

namespace vc3d {
namespace {
// Edits arriving within this window are written in one transaction.
constexpr int kDebounceMs = 500;
// A reload whose outgoing write failed is tried again after this long.
constexpr int kRetryMs = 5000;
// The kind of the store objects collections live in.
constexpr const char* kKind = "point_collection";
}

PointCollectionSync::PointCollectionSync(CState* state) : QObject(state), state_(state)
{
    debounce_.setSingleShot(true);
    debounce_.setInterval(kDebounceMs);
    connect(&debounce_, &QTimer::timeout, this, &PointCollectionSync::flush);
    retry_.setSingleShot(true);
    retry_.setInterval(kRetryMs);
    connect(&retry_, &QTimer::timeout, this, [this] {
        if (!current()) reload();
    });
    auto* points = state_->pointCollection();
    connect(points, &VCCollection::collectionsAdded, this, [this](const std::vector<uint64_t>& ids) {
        for (const auto id : ids) markChanged(id);
    });
    connect(points, &VCCollection::collectionChanged, this, &PointCollectionSync::markChanged);
    connect(points, &VCCollection::collectionRemoved, this, &PointCollectionSync::markRemoved);
    connect(points, &VCCollection::pointAdded, this, [this](const ColPoint& p) { markChanged(p.collectionId); });
    connect(points, &VCCollection::pointsAdded, this, [this](const std::vector<ColPoint>& added) {
        for (const auto& p : added) markChanged(p.collectionId);
    });
    connect(points, &VCCollection::pointChanged, this, [this](const ColPoint& p) { markChanged(p.collectionId); });
    connect(points, &VCCollection::pointRemoved, this, [this](vc::PointRef p) { markChanged(p.collectionId); });
    connect(points, &VCCollection::pointsRemoved, this, [this](const std::vector<vc::PointRef>& removed) {
        for (const auto& p : removed) markChanged(p.collectionId);
    });
    connect(state_, &CState::volumeChanged, this, [this] { reload(); });
    connect(state_, &CState::objectStoreChanged, this, &PointCollectionSync::onStoreEvent);
    connect(state_, &CState::storeRoutesChanged, this, &PointCollectionSync::reload);
}

bool PointCollectionSync::anchored(uint64_t collectionId) const
{
    const auto& all = state_->pointCollection()->getAllCollections();
    const auto found = all.find(collectionId);
    return found != all.end() && found->second.anchor2d.has_value();
}

void PointCollectionSync::markChanged(uint64_t collectionId)
{
    if (installing_ || !attachment_ || anchored(collectionId)) return;
    const auto& all = state_->pointCollection()->getAllCollections();
    const auto found = all.find(collectionId);
    if (found == all.end()) return;
    uuids_[collectionId] = found->second.uuid;
    changed_.insert(collectionId);
    debounce_.start();
}

void PointCollectionSync::markRemoved(uint64_t collectionId)
{
    if (installing_ || !attachment_) return;
    // The sentinel for "all removed".
    if (collectionId == std::numeric_limits<uint64_t>::max()) {
        for (const auto& [id, uuid] : uuids_) removed_.insert(uuid);
        uuids_.clear();
        changed_.clear();
    } else if (const auto found = uuids_.find(collectionId); found != uuids_.end()) {
        removed_.insert(found->second);
        uuids_.erase(found);
        changed_.erase(collectionId);
    } else {
        return;
    }
    debounce_.start();
}

bool PointCollectionSync::flush()
{
    debounce_.stop();
    if (!attachment_ || (changed_.empty() && removed_.empty())) return true;
    const auto& all = state_->pointCollection()->getAllCollections();
    std::vector<vc::objects::AttachedCollection> changed;
    for (const auto id : changed_) {
        const auto found = all.find(id);
        if (found == all.end() || found->second.anchor2d) continue;
        nlohmann::json json;
        to_json(json, found->second);
        auto stored = vc::storedCollection(json);
        // Linked windings by UUID: runtime ids do not survive a reload.
        auto linked = nlohmann::json::array();
        for (const auto other : found->second.windings_linked)
            if (const auto uuid = uuids_.find(other); uuid != uuids_.end()) linked.push_back(uuid->second);
        stored.source["windings_linked"] = std::move(linked);
        changed.push_back(std::move(stored));
    }
    const std::vector<std::string> removed(removed_.begin(), removed_.end());
    try {
        vc::objects::RecordSelection expected;
        std::vector<vc::objects::ObjectVersion> references;
        for (auto& collection : changed) {
            const auto found = selected_.find(collection.uuid);
            if (found != selected_.end()) {
                collection.reference = found->second.reference;
                collection.mapping = found->second.mapping;
            } else expected[collection.uuid] = std::nullopt;
        }
        for (const auto& uuid : removed)
            if (const auto found = selected_.find(uuid); found != selected_.end()) references.push_back(found->second.reference.value());
            else expected[uuid] = std::nullopt;
        const auto receipt = vc::objects::writeVolumeCollections(*state_->objectStoreSession(), *attachment_, volume_,
                                                                 changed, removed, expected, references);
        for (const auto& uuid : removed) selected_.erase(uuid);
        for (auto& collection : changed) {
            collection.reference = receipt.objectReference(collection.uuid).value();
            selected_[collection.uuid] = std::move(collection);
        }
        changed_.clear();
        removed_.clear();
        return true;
    } catch (const std::exception& error) {
        Logger()->warn("Point collections: could not save to the object store: {}", error.what());
        return false;
    }
}

void PointCollectionSync::unload()
{
    if (!flush()) return;
    retry_.stop();
    attachment_.reset();
    volume_ = {};
    uuids_.clear();
    selected_.clear();
    installing_ = true;
    state_->pointCollection()->replaceUnanchoredCollections({});
    installing_ = false;
    emit loadedChanged();
}

bool PointCollectionSync::current() const
{
    // What reload() would load now.
    const auto& volume = state_->annotationVolume();
    const auto attachment = volume ? state_->storeFor(kKind) : std::nullopt;
    const vc::objects::VolumeVoxels voxels =
        volume ? static_cast<const vc::objects::VolumeVoxels&>(*volume) : vc::objects::VolumeVoxels{};
    return attachment_ == attachment && volume_ == voxels;
}

void PointCollectionSync::reload()
{
    if (!flush()) {
        // The collections in memory stay those the pending edits belong to;
        // when they are no longer the open volume's, try again later.
        if (!current()) {
            Logger()->warn("Point collections: the previous volume's edits are not saved; point edits wait "
                           "until they are");
            retry_.start();
            emit loadedChanged();
        }
        return;
    }
    retry_.stop();
    const auto attachment = state_->storeFor("point_collection");
    const auto& volume = state_->annotationVolume();
    std::vector<vc::objects::AttachedCollection> stored;
    if (attachment && volume) {
        try {
            stored = vc::objects::volumeCollections(*state_->objectStoreSession(), *attachment, *volume);
        } catch (const std::exception& error) {
            Logger()->warn("Point collections: could not read the object store: {}", error.what());
        }
    }
    attachment_ = attachment && volume ? attachment : std::nullopt;
    volume_ = volume.value_or(vc::project::AnnotationVolume{});
    std::vector<nlohmann::json> collections;
    std::map<std::string, std::vector<std::string>> linked;
    for (auto& collection : stored) {
        for (const auto& uuid : collection.source.value("windings_linked", nlohmann::json::array()))
            if (uuid.is_string()) linked[collection.uuid].push_back(uuid.get<std::string>());
        collection.source.erase("windings_linked");
        collections.push_back(vc::collectionJson(collection));
    }
    auto* points = state_->pointCollection();
    installing_ = true;
    points->replaceUnanchoredCollections(collections);
    for (const auto& collection : stored) points->reservePointIds(uint64_t(collection.nextPointId));
    uuids_.clear();
    std::map<std::string, uint64_t> ids;
    for (const auto& [id, collection] : points->getAllCollections())
        if (!collection.anchor2d) {
            uuids_[id] = collection.uuid;
            ids[collection.uuid] = id;
        }
    selected_.clear();
    for (auto& collection : stored) {
        const auto uuid = collection.uuid;
        selected_[uuid] = std::move(collection);
    }
    for (const auto& [uuid, others] : linked) {
        std::vector<uint64_t> otherIds;
        for (const auto& other : others)
            if (const auto found = ids.find(other); found != ids.end()) otherIds.push_back(found->second);
        if (const auto found = ids.find(uuid); found != ids.end()) points->setCollectionWindingsLinked(found->second, otherIds);
    }
    installing_ = false;
    emit loadedChanged();
}

void PointCollectionSync::onStoreEvent(const vc::objects::StoreSessionEvent& event)
{
    using Kind = vc::objects::StoreSessionEvent::Kind;
    if (event.kind == Kind::Attached || event.kind == Kind::Detached) {
        reload();
        return;
    }
    if (event.kind != Kind::Committed || !attachment_ || event.attachment.storeUuid != attachment_->storeUuid ||
        !event.touches({kKind, "volume_transform", "volume_transform_choice"}))
        return;
    if (event.touches({"volume_transform", "volume_transform_choice"})) {
        reload();
        return;
    }
    // Our own writes coming back are no reason to reload: a collection is
    // someone else's change when its revision is not the one we wrote or read.
    std::vector<std::string> touched;
    for (const auto& change : event.changes)
        if (change.kind == kKind) touched.push_back(change.recordUuid);
    bool external = false;
    state_->objectStoreSession()->readStore(*attachment_, [&](const vc::objects::StoreReader& reader, const auto&) {
        for (const auto& uuid : touched) {
            const auto head = reader.currentObject(uuid);
            const auto known = selected_.find(uuid);
            if (head.has_value() != (known != selected_.end()) ||
                (head && known->second.reference != head->reference()))
                external = true;
        }
    });
    if (external) reload();
}

} // namespace vc3d
