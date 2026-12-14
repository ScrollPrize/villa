#include "vc_object_store/objects/ObjectSync.hpp"
#include "vc_object_store/objects/Artifacts.hpp"
#include "vc_object_store/objects/ObjectCollection.hpp"
#include "vc_object_store/objects/ObjectCopy.hpp"
#include "vc_object_store/objects/ObjectStoreSession.hpp"
#include "vc_object_store/objects/StoreReader.hpp"
#include "vc_object_store/objects/TransactionJson.hpp"
#include "vc_object_store/Uuid.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cstring>
#include <functional>
#include <limits>
#include <set>
#include <stdexcept>

namespace vc::objects {
bool ObjectSyncReport::clean() const
{
    return std::none_of(entries.begin(), entries.end(),
                        [](const auto& entry) { return entry.action == "refused" || entry.action == "failed"; });
}

namespace {
using Json = nlohmann::json;
constexpr const char* kMarker = "synced_from";

Json metaObject(const std::string& text)
{
    auto meta = Json::parse(text);
    return meta.is_object() ? meta : Json::object();
}
// Per-point annotations live in geometry once it exists; meta.source names
// them only on their way in (ObjectCopy).
void eraseAnnotationKeys(Json& meta)
{
    if (!meta.contains("source") || !meta.at("source").is_object()) return;
    auto& source = meta.at("source");
    for (const auto* key : {"point_attributes", "control_points_attributes", "line_points_attributes"}) source.erase(key);
    for (auto it = source.begin(); it != source.end();) it = it.key().ends_with("_allocated_ids") ? source.erase(it) : std::next(it);
}
// The metadata a destination copy is written with: the source's, without a
// marker of its own and annotation keys.
Json writtenMeta(const std::string& text)
{
    auto meta = metaObject(text);
    meta.erase(kMarker);
    eraseAnnotationKeys(meta);
    return meta;
}
// The metadata compared: also without copy provenance, which names where a
// record came from, not what it is.
Json comparedMeta(const std::string& text)
{
    auto meta = writtenMeta(text);
    meta.erase("copied_from");
    return meta;
}
bool ownedBy(const std::string& text, const std::string& sourceStore)
{
    const auto meta = metaObject(text);
    if (!meta.contains(kMarker) || !meta.at(kMarker).is_object()) return false;
    const auto& marker = meta.at(kMarker);
    return marker.contains("source") && marker.at("source").is_object() &&
           marker.at("source").value("store_uuid", "") == sourceStore;
}
bool automatic(const std::string& text) { return metaObject(text).contains("detector"); }
// A record registered for ingestion: its geometry is still in storage_ref and
// its annotations in meta.source, which a synced record would not keep.
bool staged(const ObjectRevision& revision)
{
    if (revision.geometryRevision) return false;
    if (!revision.record.storageRef.empty()) return true;
    const auto meta = metaObject(revision.record.meta);
    if (!meta.contains("source") || !meta.at("source").is_object()) return false;
    const auto& source = meta.at("source");
    for (const auto& [key, value] : source.items()) if (key.ends_with("_allocated_ids")) return true;
    return source.contains("point_attributes") || source.contains("control_points_attributes") ||
           source.contains("line_points_attributes");
}
// The revision restoreObject brings back: the last published active one.
std::optional<ObjectRevision> revisionToRestore(const StoreReader& reader, const ObjectRevision& head)
{
    const auto history = reader.objectHistory(head.objectUuid, true);
    if (history.empty()) {
        auto current = head;
        current.record.retired = false;
        return current;
    }
    for (auto it = history.rbegin(); it != history.rend(); ++it)
        if (it->publishedAtUs && !it->deleted && !it->record.retired) return *it;
    return std::nullopt;
}
std::vector<std::string> sortedTags(std::vector<std::string> tags)
{
    std::erase(tags, std::string{});
    std::sort(tags.begin(), tags.end());
    tags.erase(std::unique(tags.begin(), tags.end()), tags.end());
    return tags;
}
bool includesAll(const std::vector<std::string>& sorted, const std::vector<std::string>& wanted)
{
    return std::all_of(wanted.begin(), wanted.end(),
                       [&](const auto& tag) { return tag.empty() || std::binary_search(sorted.begin(), sorted.end(), tag); });
}
std::string joined(const std::vector<std::string>& values)
{
    std::string text;
    for (const auto& value : values) text += (text.empty() ? "" : ", ") + value;
    return text;
}

// One side's comparable view of an object (docs/sync.md "Comparison").
struct Side {
    ObjectRevision head;
    Json record, meta;
    std::vector<std::string> tags;
    std::optional<GeometryData> geometry;
    std::map<std::string, Json> annotations;
};

Side readSide(const StoreReader& reader, const ObjectRevision& head)
{
    Side side;
    side.head = head;
    side.record = Json::parse(objectRecordJson(head.record));
    for (const auto* key : {"uuid", "tags", "meta", "storage_kind", "storage_ref", "data_checksum", "volume_length"})
        side.record.erase(key);
    side.meta = comparedMeta(head.record.meta);
    side.tags = sortedTags(head.record.tags);
    if (head.geometryRevision) {
        side.geometry = reader.readGeometryData(*head.geometryRevision, std::numeric_limits<uint64_t>::max());
        for (const auto& annotation : sequenceAnnotations(reader, *head.geometryRevision, *side.geometry))
            side.annotations[annotation.array] = Json::parse(annotation.json);
    }
    return side;
}

// Empty when both geometries have the same layout (what updateGeometryArrays
// can change in place); otherwise what differs.
std::string layoutDifference(const GeometryData& a, const GeometryData& b)
{
    if (a.kind != b.kind) return "geometry kind";
    if (a.formatVersion != b.formatVersion) return "geometry format version";
    if (a.coordinateSystem != b.coordinateSystem) return "coordinate system";
    if (Json::parse(a.attributes) != Json::parse(b.attributes)) return "geometry attributes";
    auto layout = [](const GeometryData& data) {
        std::map<std::string, std::string> result;
        for (const auto& array : data.arrays) result[array.name] = array.dtype;
        return result;
    };
    if (layout(a) != layout(b)) return "geometry arrays";
    return {};
}
bool sameArrays(const GeometryData& a, const GeometryData& b)
{
    std::map<std::string, const GeometryArray*> arrays;
    for (const auto& array : b.arrays) arrays[array.name] = &array;
    if (arrays.size() != a.arrays.size()) return false;
    return std::all_of(a.arrays.begin(), a.arrays.end(), [&](const auto& array) {
        const auto found = arrays.find(array.name);
        return found != arrays.end() && found->second->shape == array.shape && found->second->bytes == array.bytes;
    });
}

// Whether `destination` is the fibre `source` with control points of its own
// added (docs/sync.md "Kept"): the source's control-point IDs are a subsequence
// of the destination's, in order, each with the same coordinates and
// annotation, and everything else compares equal. The record's control-point
// count follows the points, so it is not compared. `sourceNextId` is the
// source's next free control-point ID: a destination row with a smaller ID may
// be a point the source had and deleted, which is the source's change, not an
// addition of the destination's.
bool addedControlPointsOnly(const Side& source, const Side& destination, int64_t sourceNextId)
{
    if (!source.geometry || !destination.geometry || source.geometry->kind != "fiber") return false;
    auto record = [](Json j) {
        if (j.contains("fiber") && j.at("fiber").is_object()) j.at("fiber").erase("control_point_count");
        return j;
    };
    if (source.meta != destination.meta || record(source.record) != record(destination.record)) return false;
    if (!layoutDifference(*source.geometry, *destination.geometry).empty()) return false;
    std::map<std::string, const GeometryArray*> there;
    for (const auto& array : destination.geometry->arrays) there[array.name] = &array;
    const GeometryArray* ids = nullptr;
    const GeometryArray* points = nullptr;
    for (const auto& array : source.geometry->arrays) {
        if (array.name == "control_point_ids") ids = &array;
        else if (array.name == "control_points") points = &array;
        else if (there.at(array.name)->shape != array.shape || there.at(array.name)->bytes != array.bytes) return false;
    }
    if (!ids || !points) return false;
    const auto& ids2 = *there.at("control_point_ids");
    const auto& points2 = *there.at("control_points");
    constexpr size_t kId = sizeof(int64_t), kPoint = 3 * sizeof(double);
    auto rows = [&](const GeometryArray& idArray, const GeometryArray& pointArray) -> std::optional<size_t> {
        if (idArray.dtype != "<i8" || pointArray.dtype != "<f8" || idArray.shape.size() != 1 || pointArray.shape.size() != 2 ||
            pointArray.shape[1] != 3 || pointArray.shape[0] != idArray.shape[0])
            return std::nullopt;
        const auto count = size_t(idArray.shape[0]);
        if (idArray.bytes.size() != count * kId || pointArray.bytes.size() != count * kPoint) return std::nullopt;
        return count;
    };
    const auto count = rows(*ids, *points), count2 = rows(ids2, points2);
    if (!count || !count2 || *count2 <= *count) return false;
    // Per-point annotations: the other arrays' equal, the control points' row by row.
    auto others = [](std::map<std::string, Json> annotations) { annotations.erase("control_points"); return annotations; };
    if (others(source.annotations) != others(destination.annotations)) return false;
    // A side that stores no annotation for a row has an empty one there; where
    // both store one, the two are compared as stored.
    auto annotation = [](const Side& side, size_t row) -> std::optional<Json> {
        const auto found = side.annotations.find("control_points");
        if (found == side.annotations.end() || !found->second.is_array() || row >= found->second.size()) return std::nullopt;
        return std::optional<Json>(std::in_place, found->second.at(row));
    };
    auto sameAnnotation = [](const std::optional<Json>& a, const std::optional<Json>& b) {
        if (a && b) return *a == *b;
        const auto& stored = a ? a : b;
        return !stored || stored->is_null() || (stored->is_object() && stored->empty());
    };
    auto added = [&](size_t row2) {
        int64_t id;
        std::memcpy(&id, ids2.bytes.data() + row2 * kId, kId);
        return id >= sourceNextId;
    };
    size_t row2 = 0;
    for (size_t row = 0; row < *count; ++row, ++row2) {
        for (; row2 < *count2 && std::memcmp(ids2.bytes.data() + row2 * kId, ids->bytes.data() + row * kId, kId) != 0; ++row2)
            if (!added(row2)) return false;
        if (row2 == *count2) return false;
        if (std::memcmp(points2.bytes.data() + row2 * kPoint, points->bytes.data() + row * kPoint, kPoint) != 0) return false;
        if (!sameAnnotation(annotation(source, row), annotation(destination, row2))) return false;
    }
    for (; row2 < *count2; ++row2)
        if (!added(row2)) return false;
    return true;
}

// A relationship's comparable projection, oriented so that `a` is `first`.
Json edgeProjection(const EdgeRecord& edge, const std::string& first)
{
    auto j = Json::parse(edgeRecordJson(edge));
    j.erase("uuid");
    if (j.at("a").get<std::string>() != first) {
        std::swap(j["a"], j["b"]);
        std::swap(j["a_anchor"], j["b_anchor"]);
    }
    auto meta = metaObject(edge.meta);
    meta.erase(kMarker);
    j["meta"] = meta;
    j["tags"] = sortedTags(edge.tags);
    j["approval_state"] = edge.approvalState;
    return j;
}
bool sameEndpoints(const EdgeRecord& a, const EdgeRecord& b)
{
    return (a.aUuid == b.aUuid && a.bUuid == b.bUuid) || (a.aUuid == b.bUuid && a.bUuid == b.aUuid);
}

// The source: one read transaction for the whole run.
struct Source {
    ObjectStore store;
    ReadTxn txn;
    LocalStoreReader reader;
    StoreStatus status;
    std::map<std::string, ObjectRevision> objects; // selected: live, of the kinds, with the tag
    std::map<std::string, EdgeRecord> edges;       // live, incident to a selected object
    std::set<std::string> applicable;              // of those, applicable to the source's geometry
    std::map<std::string, Side> sides;

    Source(const std::filesystem::path& path, const OpenOptions& options)
        : store(ObjectStore::open(path, options)), txn(store.read()), reader(store, txn), status(reader.status()) {}
    const Side& side(const std::string& uuid)
    {
        auto found = sides.find(uuid);
        if (found == sides.end()) found = sides.emplace(uuid, readSide(reader, objects.at(uuid))).first;
        return found->second;
    }
    // Live relationships of the source by UUID, whichever objects they join,
    // and whether each applies to the source's geometry.
    std::map<std::string, std::pair<EdgeRecord, bool>> lookup(const std::vector<std::string>& uuids) const
    {
        std::map<std::string, std::pair<EdgeRecord, bool>> result;
        if (uuids.empty()) return result;
        EdgeSelection selection;
        selection.uuids = uuids;
        for (auto& edge : reader.selectEdges(selection)) {
            auto uuid = edge.uuid;
            result.emplace(std::move(uuid), std::pair{std::move(edge), false});
        }
        selection.applicableOnly = true;
        for (const auto& edge : reader.selectEdges(selection))
            if (const auto found = result.find(edge.uuid); found != result.end()) found->second.second = true;
        return result;
    }
};

Json marker(const StoreStatus& source, const std::string& recordReference)
{
    return {{"source", {{"store_uuid", source.storeUuid}, {"generation", source.generation}}},
            {"record", Json::parse(recordReference)}};
}

// The destination record for a source object: the source's record and metadata
// with the marker, the union of source, destination and added tags, and the
// destination's own storage hints.
ObjectRecord destinationRecord(Source& source, const Side& side, const ObjectRecord* existing,
                               const std::vector<std::string>& addTags)
{
    auto record = side.head.record;
    auto meta = writtenMeta(side.head.record.meta);
    meta[kMarker] = marker(source.status, objectVersionToJson(side.head.reference()));
    record.meta = meta.dump();
    auto tags = record.tags;
    if (existing) tags.insert(tags.end(), existing->tags.begin(), existing->tags.end());
    tags.insert(tags.end(), addTags.begin(), addTags.end());
    record.tags = sortedTags(std::move(tags));
    record.storageKind = existing ? existing->storageKind : std::string{};
    record.storageRef = existing ? existing->storageRef : std::string{};
    record.dataChecksum = existing ? existing->dataChecksum : std::nullopt;
    record.volumeLength.reset();
    return record;
}

struct ObjectPlan {
    std::string action, detail;
    std::optional<ObjectRevision> head; // destination head
    std::vector<EdgeRecord> remove;     // relationships an update removes first
    std::set<std::string> peers;        // other ends of removed links the source still has
    std::vector<EdgeRecord> relink;     // the source's copies of those links, added back in the same transaction
    bool restoreGeometry = false;       // a restore writes the source's geometry over the revision it brings back
    std::optional<int64_t> keptControlPoints; // a restore keeping that revision's added control points: their count
};

class Sync {
public:
    Sync(Source& source, ObjectStoreSession& session, const AttachmentIdentity& destination,
         const ObjectSyncOptions& options, ObjectSyncReport& report)
        : source_(source), session_(session), destination_(destination), options_(options), report_(report),
          addTags_(sortedTags(options.addTags)) {}

    void run()
    {
        objectPhase();
        relationshipPhase();
    }

private:
    Source& source_;
    ObjectStoreSession& session_;
    AttachmentIdentity destination_;
    const ObjectSyncOptions& options_;
    ObjectSyncReport& report_;
    std::vector<std::string> addTags_;
    std::set<std::string> reported_; // objects with an entry this run
    std::set<std::string> problems_; // objects reported refused or failed

    void entry(const std::string& action, const std::string& kind, const std::string& uuid, const std::string& detail = {})
    {
        report_.entries.push_back({action, kind, uuid, detail});
        ++report_.counts[kind + " " + action];
    }
    void objectEntry(const std::string& action, const std::string& kind, const std::string& uuid, const std::string& detail = {})
    {
        entry(action, kind, uuid, detail);
        reported_.insert(uuid);
        if (action == "refused" || action == "failed") problems_.insert(uuid);
    }
    std::string sourceKind(const std::string& uuid) const { return source_.objects.at(uuid).record.kind; }
    // Nothing to write, and the source's relationships can be added at it: equal
    // to the source, or kept with the control points the destination added.
    static bool isInSync(const std::string& action) { return action == "unchanged" || action == "kept"; }

    // Whether a destination relationship belongs to the source (docs/sync.md
    // "Ownership"). Automatic relationships never do, whichever copy says so.
    bool sourceKnown(const EdgeRecord& edge, const std::map<std::string, std::pair<EdgeRecord, bool>>& there) const
    {
        if (edge.kind == "attachment" || automatic(edge.meta)) return false;
        const auto found = there.find(edge.uuid);
        if (found == there.end()) return ownedBy(edge.meta, source_.status.storeUuid); // the source removed it
        // The source's copy decides, owned or not: another kind or other
        // endpoints there is a conflict the relationship phase refuses.
        const auto& copy = found->second.first;
        return !automatic(copy.meta) && copy.kind == edge.kind && sameEndpoints(copy, edge);
    }
    // Pending detector links: the next link refresh makes them again. One whose
    // UUID the source uses for a relationship it syncs is a conflict and stays.
    static bool removableAutomatic(const EdgeRecord& edge, const std::map<std::string, std::pair<EdgeRecord, bool>>& there)
    {
        const auto found = there.find(edge.uuid);
        return automatic(edge.meta) && edge.approvalState == "pending" &&
               (found == there.end() || automatic(found->second.first.meta));
    }
    static std::string describe(const EdgeRecord& edge)
    {
        return edge.kind + " " + edge.uuid + (automatic(edge.meta) ? " (automatic, " + edge.approvalState + ")" : "");
    }
    std::vector<EdgeRecord> incident(const StoreReader& reader, const std::string& uuid) const
    {
        EdgeSelection selection;
        selection.endpointUuids = std::vector<std::string>{uuid};
        return reader.selectEdges(selection);
    }
    std::map<std::string, std::pair<EdgeRecord, bool>> sourceCopies(const std::vector<EdgeRecord>& edges) const
    {
        std::vector<std::string> uuids;
        for (const auto& edge : edges) uuids.push_back(edge.uuid);
        return source_.lookup(uuids);
    }

    // Whether every relationship the source has at this fibre anchors it by
    // stable control-point IDs alone. Such an anchor names the same point on a
    // fibre with added control points; a positional or whole-geometry one does not.
    bool anchoredByControlPointIds(const StoreReader& source, const std::string& uuid) const
    {
        auto stable = [](const Anchor& anchor) {
            return !anchor.wholeGeometry && anchor.channels.empty() && !anchor.points.empty() &&
                   std::all_of(anchor.points.begin(), anchor.points.end(),
                               [](const PointReference& point) { return point.array == "control_point_ids"; });
        };
        for (const auto& edge : incident(source, uuid))
            if ((edge.aUuid == uuid && !stable(edge.aAnchor)) || (edge.bUuid == uuid && !stable(edge.bAnchor))) return false;
        return true;
    }

    ObjectPlan classify(const StoreReader& reader, const std::string& uuid)
    {
        ObjectPlan plan;
        const auto& side = source_.side(uuid);
        const auto head = reader.currentObject(uuid, true);
        if (!head || head->deleted) { plan.action = "create"; return plan; }
        plan.head = head;
        auto refuse = [&](const std::string& why) { plan.action = "refused"; plan.detail = why; return plan; };
        if (head->record.kind != side.head.record.kind)
            return refuse("the destination object is a " + head->record.kind);
        if (!artifactManifest(head->record).empty()) return refuse("the destination object has attached files");
        const bool owned = ownedBy(head->record.meta, source_.status.storeUuid);
        if (!owned && metaObject(head->record.meta).contains(kMarker)) return refuse("synced from another store");
        std::optional<ObjectRevision> restored;
        if (head->record.retired) {
            if (!owned) return refuse("retired in the destination, and not synced from this source");
            restored = revisionToRestore(reader, *head);
            if (!restored) return refuse("retired in the destination, with no active revision to restore");
        }
        const auto current = readSide(reader, restored ? *restored : *head);
        if (staged(*head) || staged(current.head))
            return refuse("the destination object is registered for ingestion and has no geometry yet");
        if (side.geometry.has_value() != current.geometry.has_value())
            return refuse(side.geometry ? "the destination object has no geometry" : "the source object has no geometry");
        if (side.geometry) {
            if (const auto difference = layoutDifference(*side.geometry, *current.geometry); !difference.empty())
                return refuse("geometry layout differs (" + difference + ")");
        }
        const bool sameGeometry = (!side.geometry || sameArrays(*side.geometry, *current.geometry)) &&
                                  side.annotations == current.annotations;
        // The source's fibre with control points the destination added (docs/sync.md "Kept").
        auto addedOnly = [&] {
            return options_.keepAddedControlPoints && owned && side.geometry && side.geometry->kind == "fiber" &&
                   anchoredByControlPointIds(source_.reader, uuid) &&
                   addedControlPointsOnly(side, current, source_.reader.nextGeometryPointId(uuid, "control_points"));
        };
        // Retirement removed every relationship, so the restore and the writes
        // that make the object the source's are one transaction.
        if (restored) {
            plan.action = "restore";
            if (side.geometry && !sameGeometry) {
                if (!addedOnly()) plan.restoreGeometry = true;
                else if (const auto& fiber = current.head.record.fiber) plan.keptControlPoints = fiber->controlPointCount;
            }
            return plan;
        }
        const bool same = side.record == current.record && side.meta == current.meta &&
                          includesAll(current.tags, side.tags) && sameGeometry &&
                          side.head.record.approvalState == head->record.approvalState;
        if (same) {
            plan.action = owned && includesAll(current.tags, addTags_) ? "unchanged" : "mark";
            return plan;
        }
        // Kept: nothing to write, and nothing of the destination's is lost.
        if (side.head.record.approvalState == head->record.approvalState && includesAll(current.tags, side.tags) &&
            includesAll(current.tags, addTags_) && addedOnly()) {
            plan.action = "kept";
            return plan;
        }
        std::vector<std::string> kept;
        auto edges = incident(reader, uuid);
        const auto there = sourceCopies(edges);
        for (auto& edge : edges) {
            // Under a tag filter nothing that reaches outside the selection is removed,
            // not even a pending detector link.
            if (outsideFilter(edge)) kept.push_back(describe(edge) + " (to an object outside the tag filter)");
            else if (removableAutomatic(edge, there)) plan.remove.push_back(std::move(edge));
            else if (sourceKnown(edge, there)) {
                if (const auto found = there.find(edge.uuid); found != there.end() && found->second.second) {
                    plan.peers.insert(edge.otherEndpoint(uuid));
                    plan.relink.push_back(found->second.first);
                }
                plan.remove.push_back(std::move(edge));
            } else kept.push_back(describe(edge));
        }
        if (!kept.empty()) return refuse("its relationships would be lost: " + joined(kept));
        plan.action = "update";
        return plan;
    }

    // With a tag filter the selection is the source's live objects with the tag:
    // nothing else is retired, and no relationship to anything else is touched.
    bool filtered() const { return options_.sourceTag.has_value(); }
    bool outsideFilter(const EdgeRecord& edge) const
    {
        return filtered() && !(source_.objects.contains(edge.aUuid) && source_.objects.contains(edge.bUuid));
    }

    // Destination objects the source retired or deleted (only those synced from
    // it). None under a tag filter: a retired or deleted source object is not in
    // the selection, and whether it had the tag is not always known.
    std::map<std::string, ObjectPlan> planRetirements(const StoreReader& reader)
    {
        std::map<std::string, ObjectPlan> plans;
        if (filtered()) return plans;
        for (const auto& kind : options_.kinds) {
            ObjectSelection selection;
            selection.kind = kind;
            for (const auto& record : reader.selectObjects(selection)) {
                if (source_.objects.contains(record.uuid) || !ownedBy(record.meta, source_.status.storeUuid)) continue;
                const auto there = source_.reader.currentObject(record.uuid, true);
                if (!there || !(there->deleted || there->record.retired)) continue; // unknown to the source: left alone
                ObjectPlan plan;
                plan.head = reader.currentObject(record.uuid);
                const auto edges = incident(reader, record.uuid);
                const auto copies = sourceCopies(edges);
                std::vector<std::string> kept;
                for (const auto& edge : edges)
                    if (!removableAutomatic(edge, copies) && !sourceKnown(edge, copies)) kept.push_back(describe(edge));
                if (!kept.empty()) {
                    plan.action = "refused";
                    plan.detail = "retired in the source, but retiring would lose: " + joined(kept);
                } else {
                    plan.action = "retire";
                    plan.detail = there->deleted ? "deleted in the source" : "retired in the source";
                }
                plans.emplace(record.uuid, std::move(plan));
            }
        }
        return plans;
    }

    // Adds the operations and guards carrying out `plan` for `uuid` to `request`
    // (relationship endpoints are guarded by the caller after every object).
    void addOperations(TransactionRequest& request, const std::string& uuid, const ObjectPlan& plan,
                       std::set<std::string>& removed)
    {
        const auto& action = plan.action;
        if (action == "create") {
            const auto& side = source_.side(uuid);
            ObjectCopy copy;
            copy.record = destinationRecord(source_, side, nullptr, addTags_);
            if (side.geometry) {
                copy.geometry = side.geometry;
                // Put geometry consumes per-point annotations from meta.source (ObjectCopy).
                auto meta = metaObject(copy.record.meta);
                auto sourceMeta = meta.value("source", Json::object());
                for (const auto& annotation : sequenceAnnotations(source_.reader, *side.head.geometryRevision, *side.geometry))
                    sourceMeta[annotation.metaKey] = Json::parse(annotation.json);
                meta["source"] = std::move(sourceMeta);
                copy.record.meta = meta.dump();
            }
            request.expectedObjects[uuid] = std::nullopt;
            for (auto& operation : objectCopyOperations(copy)) request.operations.push_back(std::move(operation));
            if (side.head.record.approvalState != "pending")
                request.operations.push_back(SetApprovalOp{uuid, side.head.record.approvalState});
            return;
        }
        expectObject(request, *plan.head);
        if (action == "restore") request.operations.push_back(RestoreObjectOp{uuid, std::nullopt});
        if (action == "retire") { request.operations.push_back(RetireObjectOp{uuid}); return; }
        const auto& side = source_.side(uuid);
        for (const auto& edge : plan.remove) {
            if (!removed.insert(edge.uuid).second) continue; // between two objects of one transaction
            expectRelationship(request, edge.reference());
            request.operations.push_back(RemoveEdgeOp{edge.uuid});
        }
        auto record = destinationRecord(source_, side, &plan.head->record, addTags_);
        if (plan.keptControlPoints) record.fiber->controlPointCount = *plan.keptControlPoints;
        request.operations.push_back(UpdateObjectOp{objectRecordJson(record)});
        if ((action == "update" && side.geometry) || plan.restoreGeometry) {
            UpdateGeometryArraysOp update;
            update.objectUuid = uuid;
            update.data = *side.geometry;
            for (const auto& [array, annotations] : side.annotations) update.annotations[array] = annotations.dump();
            // Every incident relationship was removed above or refused the update.
            update.affected = "retain";
            request.operations.push_back(std::move(update));
        }
        // A record update resets approval, and a no-op update keeps one the
        // destination set itself: always state the source's.
        request.operations.push_back(SetApprovalOp{uuid, side.head.record.approvalState});
    }

    // Adds the source's relationship `edge` with the marker and its approval.
    void addLink(TransactionRequest& request, EdgeRecord edge) const
    {
        auto meta = metaObject(edge.meta);
        meta[kMarker] = marker(source_.status, relationshipVersionToJson(edge.reference()));
        edge.meta = meta.dump();
        const auto uuid = edge.uuid;
        const auto approval = edge.approvalState;
        request.operations.push_back(AddEdgeOp{edgeRecordJson(edge)});
        if (approval != "pending") request.operations.push_back(SetApprovalOp{uuid, approval});
    }

    std::string kindOf(const std::string& uuid, const ObjectPlan& plan) const
    {
        return source_.objects.contains(uuid) ? sourceKind(uuid) : plan.head->record.kind;
    }

    // One transaction for `uuids` whose fresh plans are `action`. Others wait for
    // their own phase; refusals and unchanged objects are left to the final report.
    void execute(const std::vector<std::string>& uuids, const std::string& action)
    {
        TransactionRequest request;
        std::vector<std::pair<std::string, ObjectPlan>> included;
        session_.readStore(destination_, [&](const StoreReader& reader, const auto&) {
            const auto status = reader.status();
            request.storeUuid = status.storeUuid;
            request.generation = status.generation;
            std::map<std::string, ObjectPlan> retirements;
            if (action == "retire") retirements = planRetirements(reader);
            std::set<std::string> removed;
            for (const auto& uuid : uuids) {
                auto plan = action == "retire" ? (retirements.contains(uuid) ? retirements.at(uuid) : ObjectPlan{})
                                               : classify(reader, uuid);
                if (plan.action != action) continue;
                addOperations(request, uuid, plan, removed);
                included.emplace_back(uuid, std::move(plan));
            }
            expectRelationshipEndpoints(reader, request);
        });
        auto& ready = request;
        if (!included.empty()) {
            if (options_.beforeWrite) options_.beforeWrite();
            const auto fresh = session_.newRequest(destination_, ready.storeUuid, ready.generation);
            ready.requestUuid = fresh.requestUuid;
            ready.author = fresh.author;
            try {
                session_.submit(destination_, ready);
                for (const auto& [uuid, plan] : included) objectEntry(plan.action, kindOf(uuid, plan), uuid, plan.detail);
            } catch (const std::exception& error) {
                for (const auto& [uuid, plan] : included)
                    objectEntry("failed", kindOf(uuid, plan), uuid, plan.action + ": " + error.what());
            }
        }
    }

    void batched(const std::vector<std::string>& uuids, const std::string& action)
    {
        for (size_t start = 0; start < uuids.size(); start += options_.batch)
            execute({uuids.begin() + start, uuids.begin() + std::min(uuids.size(), start + options_.batch)}, action);
    }

    // Plans every source object, then refuses updates whose links' other ends will
    // not be in sync (the update removes those links; relinking needs both ends).
    std::map<std::string, ObjectPlan> planObjects(const StoreReader& reader)
    {
        std::map<std::string, ObjectPlan> plans;
        for (const auto& [uuid, revision] : source_.objects) plans.emplace(uuid, classify(reader, uuid));
        std::set<std::string> inSync;
        for (const auto& [uuid, plan] : plans)
            if (plan.action != "refused") inSync.insert(uuid);
        for (bool changed = true; changed;) {
            changed = false;
            for (auto& [uuid, plan] : plans) {
                if (plan.action != "update") continue;
                for (const auto& peer : plan.peers) {
                    if (inSync.contains(peer)) continue;
                    plan.action = "refused";
                    plan.detail = "linked object " + peer + " will not be in sync, so its link would be lost";
                    inSync.erase(uuid);
                    changed = true;
                    break;
                }
            }
        }
        return plans;
    }

    // Updates of objects joined by the source's links run in one transaction, so
    // a failure of one leaves every link it shares in place.
    std::vector<std::vector<std::string>> updateGroups(const std::map<std::string, ObjectPlan>& plans) const
    {
        std::map<std::string, std::string> parent;
        std::function<std::string(const std::string&)> root = [&](const std::string& uuid) {
            auto& up = parent[uuid];
            if (up.empty() || up == uuid) return up = uuid;
            return up = root(up);
        };
        for (const auto& [uuid, plan] : plans) {
            if (plan.action != "update") continue;
            root(uuid);
            for (const auto& peer : plan.peers)
                if (plans.contains(peer) && plans.at(peer).action == "update") parent[root(peer)] = root(uuid);
        }
        std::map<std::string, std::vector<std::string>> groups;
        for (const auto& [uuid, plan] : plans)
            if (plan.action == "update") groups[root(uuid)].push_back(uuid);
        std::vector<std::vector<std::string>> result;
        for (auto& [key, members] : groups) result.push_back(std::move(members));
        return result;
    }

    // One group of updates: every member must still plan an update and every
    // linked object outside the group must be in sync, or the group is refused.
    void updateGroup(const std::vector<std::string>& members)
    {
        TransactionRequest request;
        std::vector<std::pair<std::string, ObjectPlan>> included;
        std::string refusal;
        session_.readStore(destination_, [&](const StoreReader& reader, const auto&) {
            const auto status = reader.status();
            request.storeUuid = status.storeUuid;
            request.generation = status.generation;
            const std::set<std::string> group(members.begin(), members.end());
            std::set<std::string> removed, guarded;
            for (const auto& uuid : members) {
                auto plan = classify(reader, uuid);
                if (plan.action != "update") {
                    refusal = uuid + " no longer plans an update (" + plan.action + (plan.detail.empty() ? "" : ": " + plan.detail) + ")";
                    return;
                }
                for (const auto& peer : plan.peers) {
                    if (group.contains(peer) || guarded.contains(peer)) continue;
                    const auto peerPlan = source_.objects.contains(peer) ? classify(reader, peer) : ObjectPlan{};
                    if (!isInSync(peerPlan.action)) {
                        refusal = "linked object " + peer + " is not in sync, so its link would be lost";
                        return;
                    }
                    expectObject(request, *peerPlan.head);
                    guarded.insert(peer);
                }
                addOperations(request, uuid, plan, removed);
                included.emplace_back(uuid, std::move(plan));
            }
            // The links removed above go back in the same transaction, after every
            // member's new geometry, so a failure leaves them where they were.
            std::set<std::string> relinked;
            for (const auto& [uuid, plan] : included)
                for (const auto& edge : plan.relink)
                    if (relinked.insert(edge.uuid).second) addLink(request, edge);
            expectRelationshipEndpoints(reader, request);
        });
        if (!refusal.empty()) {
            for (const auto& uuid : members) objectEntry("refused", sourceKind(uuid), uuid, refusal);
            return;
        }
        if (options_.beforeWrite) options_.beforeWrite();
        const auto fresh = session_.newRequest(destination_, request.storeUuid, request.generation);
        request.requestUuid = fresh.requestUuid;
        request.author = fresh.author;
        try {
            session_.submit(destination_, request);
            for (const auto& [uuid, plan] : included) objectEntry("update", sourceKind(uuid), uuid);
        } catch (const std::exception& error) {
            const auto why = std::string("update") + (members.size() > 1 ? " of " + std::to_string(members.size()) + " linked objects" : "") +
                             ": " + error.what();
            for (const auto& [uuid, plan] : included) objectEntry("failed", sourceKind(uuid), uuid, why);
        }
    }

    void objectPhase();
    void relationshipPhase();
    struct LinkPlan {
        std::string action, detail;
        EdgeRecord edge;                    // the source's (add/readd) or the destination's (remove)
        std::optional<EdgeRecord> existing; // the destination's
    };
    std::vector<LinkPlan> planLinks(const StoreReader&, const std::function<bool(const std::string&)>& inSync);
};

void Sync::objectPhase()
{
    std::map<std::string, ObjectPlan> plans, retirements;
    auto plan = [&] {
        session_.readStore(destination_, [&](const StoreReader& reader, const auto&) {
            plans = planObjects(reader);
            retirements = planRetirements(reader);
        });
    };
    auto listed = [&](const std::string& action) {
        std::vector<std::string> uuids;
        for (const auto& [uuid, p] : plans)
            if (p.action == action) uuids.push_back(uuid);
        return uuids;
    };
    plan();
    if (options_.dryRun) {
        for (const auto& [uuid, p] : plans) objectEntry(p.action, sourceKind(uuid), uuid, p.detail);
        for (const auto& [uuid, p] : retirements) objectEntry(p.action, p.head->record.kind, uuid, p.detail);
        return;
    }
    batched(listed("create"), "create");
    for (const auto& uuid : listed("restore")) execute({uuid}, "restore");
    batched(listed("mark"), "mark");
    plan();
    for (const auto& group : updateGroups(plans)) updateGroup(group);
    for (const auto& [uuid, p] : retirements) {
        if (p.action == "refused") objectEntry("refused", p.head->record.kind, uuid, p.detail);
        else execute({uuid}, "retire");
    }
    // The final state of every object not yet reported, and of every object an
    // earlier action of this run left unequal.
    plan();
    for (const auto& [uuid, p] : plans) {
        if (problems_.contains(uuid)) continue;
        if (p.action == "refused") objectEntry("refused", sourceKind(uuid), uuid, p.detail);
        else if (isInSync(p.action)) { if (!reported_.contains(uuid)) objectEntry(p.action, sourceKind(uuid), uuid); }
        else objectEntry("skipped", sourceKind(uuid), uuid, "still plans " + p.action + "; run the sync again");
    }
}

std::vector<Sync::LinkPlan> Sync::planLinks(const StoreReader& reader, const std::function<bool(const std::string&)>& synced)
{
    std::map<std::string, LinkPlan> plans;
    std::vector<std::string> candidates;
    for (const auto& [uuid, edge] : source_.edges)
        if (edge.kind != "attachment" && !automatic(edge.meta)) candidates.push_back(uuid); // incident to a selected object
    std::map<std::string, EdgeRecord> existing;
    std::set<std::string> applicable;
    if (!candidates.empty()) {
        EdgeSelection selection;
        selection.uuids = candidates;
        for (auto& edge : reader.selectEdges(selection)) existing.emplace(edge.uuid, std::move(edge));
        selection.applicableOnly = true;
        for (const auto& edge : reader.selectEdges(selection)) applicable.insert(edge.uuid);
    }
    const auto owned = [&](const EdgeRecord& edge) {
        return ownedBy(edge.meta, source_.status.storeUuid) && !automatic(edge.meta);
    };
    for (const auto& uuid : candidates) {
        const auto& edge = source_.edges.at(uuid);
        LinkPlan plan;
        plan.edge = edge;
        const auto found = existing.find(uuid);
        if (found != existing.end()) plan.existing = found->second;
        const auto excluded = !source_.objects.contains(edge.aUuid) ? edge.aUuid
                              : !source_.objects.contains(edge.bUuid) ? edge.bUuid : std::string{};
        // Conflicts first: whatever else holds, the destination's relationship stays.
        if (plan.existing && automatic(plan.existing->meta)) {
            plan.action = "refused";
            plan.detail = "the destination relationship with this UUID is automatic";
        } else if (plan.existing && (plan.existing->kind != edge.kind || !sameEndpoints(*plan.existing, edge))) {
            plan.action = "refused";
            plan.detail = "the destination relationship has another kind or other endpoints";
        } else if (filtered() && !excluded.empty()) {
            plan.action = "skipped";
            plan.detail = "endpoint " + excluded + " is not selected (kind or source tag)";
        } else if (!source_.applicable.contains(uuid)) {
            if (plan.existing && owned(*plan.existing)) {
                plan.action = "link-remove";
                plan.detail = "not applicable to the source's geometry";
            } else {
                plan.action = "skipped";
                plan.detail = "not applicable to the source's geometry";
            }
        } else if (!excluded.empty()) {
            plan.action = "skipped";
            plan.detail = "endpoint " + excluded + " is not selected (kind or source tag)";
        } else if (!synced(edge.aUuid) || !synced(edge.bUuid)) {
            plan.action = "skipped";
            plan.detail = "endpoint not in sync";
        } else if (!plan.existing) {
            plan.action = "link-add";
        } else if (edgeProjection(*plan.existing, edge.aUuid) == edgeProjection(edge, edge.aUuid) && owned(*plan.existing) &&
                   applicable.contains(uuid)) {
            plan.action = "link-unchanged";
        } else {
            plan.action = "link-readd";
        }
        plans.emplace(uuid, std::move(plan));
    }
    // Relationships synced earlier that the source no longer has, or that no
    // longer apply there: looked up in the source by UUID. Under a tag filter
    // only those between two selected objects.
    std::vector<std::string> ends;
    for (const auto& kind : options_.kinds) {
        ObjectSelection selection;
        selection.kind = kind;
        for (const auto& record : reader.selectObjects(selection)) ends.push_back(record.uuid);
    }
    if (!ends.empty()) {
        EdgeSelection selection;
        selection.endpointUuids = ends;
        std::vector<EdgeRecord> synced;
        for (auto& edge : reader.selectEdges(selection))
            if (owned(edge) && !plans.contains(edge.uuid) && !outsideFilter(edge)) synced.push_back(std::move(edge));
        const auto there = sourceCopies(synced);
        for (const auto& edge : synced) {
            const auto found = there.find(edge.uuid);
            LinkPlan plan;
            if (found != there.end()) {
                const auto& copy = found->second.first;
                if (automatic(copy.meta) || copy.kind != edge.kind || !sameEndpoints(copy, edge)) {
                    plan.action = "refused";
                    plan.detail = "the source uses this UUID for another relationship";
                } else if (found->second.second) continue; // live and applicable in the source
                else {
                    plan.action = "link-remove";
                    plan.detail = "not applicable to the source's geometry";
                }
            } else {
                plan.action = "link-remove";
                plan.detail = "gone from the source";
            }
            plan.edge = edge;
            plan.existing = edge;
            plans.emplace(edge.uuid, std::move(plan));
        }
    }
    std::vector<LinkPlan> result;
    for (auto& [uuid, plan] : plans) result.push_back(std::move(plan));
    return result;
}

void Sync::relationshipPhase()
{
    auto inSyncOf = [&](const StoreReader& reader) {
        std::map<std::string, ObjectRevision> inSync;
        for (const auto& [uuid, revision] : source_.objects) {
            const auto plan = classify(reader, uuid);
            if (isInSync(plan.action)) inSync.emplace(uuid, *plan.head);
        }
        return inSync;
    };
    auto isChange = [](const std::string& action) {
        return action == "link-add" || action == "link-readd" || action == "link-remove";
    };
    if (options_.dryRun) {
        // Assumes the planned object actions succeed; a link an update removes and
        // relinks may show as unchanged here.
        std::set<std::string> planned;
        for (const auto& entry : report_.entries)
            if (entry.action == "create" || entry.action == "mark" || entry.action == "update" ||
                entry.action == "restore" || isInSync(entry.action))
                planned.insert(entry.uuid);
        session_.readStore(destination_, [&](const StoreReader& reader, const auto&) {
            for (const auto& plan : planLinks(reader, [&](const std::string& uuid) { return planned.contains(uuid); }))
                entry(plan.action, plan.edge.kind, plan.edge.uuid, plan.detail);
        });
        return;
    }
    std::set<std::string> attempted;
    for (;;) {
        TransactionRequest request;
        std::vector<LinkPlan> batch, settled;
        session_.readStore(destination_, [&](const StoreReader& reader, const auto&) {
            const auto status = reader.status();
            request.storeUuid = status.storeUuid;
            request.generation = status.generation;
            const auto inSync = inSyncOf(reader);
            std::set<std::string> guarded;
            auto guard = [&](const std::string& uuid) {
                if (!guarded.insert(uuid).second) return;
                if (const auto found = inSync.find(uuid); found != inSync.end()) expectObject(request, found->second);
                else if (const auto head = reader.currentObject(uuid)) expectObject(request, *head);
            };
            for (auto& plan : planLinks(reader, [&](const std::string& uuid) { return inSync.contains(uuid); })) {
                if (attempted.contains(plan.edge.uuid)) continue;
                if (!isChange(plan.action)) { settled.push_back(std::move(plan)); continue; }
                if (batch.size() >= options_.batch) continue;
                const auto& uuid = plan.edge.uuid;
                const auto& ends = plan.existing ? *plan.existing : plan.edge;
                guard(ends.aUuid);
                guard(ends.bUuid);
                if (plan.existing) {
                    expectRelationship(request, plan.existing->reference());
                    request.operations.push_back(RemoveEdgeOp{uuid});
                } else {
                    request.expectedRelationships[uuid] = std::nullopt;
                }
                if (plan.action != "link-remove") addLink(request, plan.edge);
                batch.push_back(std::move(plan));
            }
        });
        if (batch.empty()) {
            for (const auto& plan : settled) entry(plan.action, plan.edge.kind, plan.edge.uuid, plan.detail);
            return;
        }
        for (const auto& plan : batch) attempted.insert(plan.edge.uuid);
        if (options_.beforeWrite) options_.beforeWrite();
        const auto fresh = session_.newRequest(destination_, request.storeUuid, request.generation);
        request.requestUuid = fresh.requestUuid;
        request.author = fresh.author;
        try {
            session_.submit(destination_, request);
            for (const auto& plan : batch) entry(plan.action, plan.edge.kind, plan.edge.uuid, plan.detail);
        } catch (const std::exception& error) {
            for (const auto& plan : batch) entry("failed", plan.edge.kind, plan.edge.uuid, plan.action + ": " + error.what());
        }
    }
}

void requireLocalStandalone(const std::filesystem::path& path, const char* role)
{
    const auto text = path.string();
    if (text.starts_with("http://") || text.starts_with("https://"))
        throw std::invalid_argument(std::string("object sync: the ") + role + " must be a local store file (sync into the file, then serve it): " + text);
    if (!std::filesystem::is_regular_file(path))
        throw std::invalid_argument(std::string("object sync: the ") + role + " store file does not exist: " + text);
    OpenOptions options;
    options.readOnly = true;
    const auto collection = ObjectCollection::open(path, options);
    const auto members = collection.members();
    for (size_t i = 1; i < members.size(); ++i)
        throw std::invalid_argument(std::string("object sync: the ") + role + " store references another store (" +
                                    members[i].storeUuid + " at " + members[i].locator.string() +
                                    "); syncing needs stores that hold all their records");
}
}

ObjectSyncReport syncObjects(const std::filesystem::path& sourcePath, const std::filesystem::path& destinationPath,
                             const std::string& author, const ObjectSyncOptions& options)
{
    if (options.kinds.empty()) throw std::invalid_argument("object sync: name at least one kind");
    for (const auto& kind : options.kinds)
        if (kind != "fiber" && kind != "point_collection")
            throw std::invalid_argument("object sync: only fiber and point_collection objects are synced, not " + kind);
    if (options.batch == 0) throw std::invalid_argument("object sync: the batch size must be positive");
    if (author.empty()) throw std::invalid_argument("object sync: an author is required");
    requireLocalStandalone(sourcePath, "source");
    requireLocalStandalone(destinationPath, "destination");

    OpenOptions readOptions;
    readOptions.readOnly = true;
    Source source(sourcePath, readOptions);
    if (source.status.extensionsPresent)
        throw std::runtime_error("object sync: the source has registered extensions, which a record sync would lose");

    ObjectStoreSession session;
    OpenOptions writeOptions;
    writeOptions.author = author;
    writeOptions.readOnly = options.dryRun;
    const auto destination = session.attach(destinationPath, writeOptions);
    const auto destinationStatus = session.status(destination);
    if (destinationStatus.storeUuid == source.status.storeUuid)
        throw std::invalid_argument("object sync: the source and the destination are the same store");
    if (destinationStatus.extensionsPresent)
        throw std::runtime_error("object sync: the destination has registered extensions");

    ObjectSyncReport report;
    report.sourceStore = source.status.storeUuid;
    report.destinationStore = destinationStatus.storeUuid;
    // Read the source's selection in its one transaction.
    std::vector<std::string> selected;
    for (const auto& kind : options.kinds) {
        ObjectSelection selection;
        selection.kind = kind;
        if (options.sourceTag) selection.tag = options.sourceTag;
        for (const auto& record : source.reader.selectObjects(selection)) {
            const auto head = source.reader.currentObject(record.uuid);
            if (!head || head->deleted || head->record.retired) continue;
            auto refuse = [&](const std::string& why) {
                report.entries.push_back({"refused", kind, record.uuid, why});
                ++report.counts[kind + " refused"];
            };
            if (!artifactManifest(head->record).empty()) { refuse("the source object has attached files"); continue; }
            if (metaObject(head->record.meta).contains("vcobj_extensions")) { refuse("the source object has extension fields"); continue; }
            if (staged(*head)) { refuse("the source object is registered for ingestion and has no geometry yet"); continue; }
            source.objects.emplace(record.uuid, *head);
            selected.push_back(record.uuid);
        }
    }
    if (!selected.empty()) {
        EdgeSelection selection;
        selection.endpointUuids = selected;
        for (auto& edge : source.reader.selectEdges(selection)) source.edges.emplace(edge.uuid, std::move(edge));
        selection.applicableOnly = true;
        for (const auto& edge : source.reader.selectEdges(selection)) source.applicable.insert(edge.uuid);
    }
    Sync(source, session, destination, options, report).run();
    session.detach(destination);
    return report;
}
}
