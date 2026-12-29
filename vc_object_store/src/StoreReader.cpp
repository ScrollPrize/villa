#include "vc_object_store/objects/StoreReader.hpp"
#include "vc_object_store/objects/GeometryCoordinates.hpp"
#include "vc_object_store/Uuid.hpp"
#include "vc_object_store/objects/TransactionJson.hpp"
#include "internal/TransformedLength.hpp"
#include "internal/ObjectVersionJson.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <set>

namespace vc::objects {
SelectedInputs LocalStoreReader::selectedInputs(const std::vector<ObjectVersion>& refs, const StoreStatus& position,
    const std::optional<std::vector<ObjectVersion>>& relationshipVersions) const
{
    const auto before = status();
    const bool inherited = std::any_of(refs.begin(), refs.end(), [&](const auto& ref) { return util::canonicalUuid(ref.storeUuid) != before.storeUuid; });
    if (position.commitSequence < 0 || before.commitSequence < position.commitSequence ||
        before.storeUuid != util::canonicalUuid(position.storeUuid) || before.generation != util::canonicalUuid(position.generation) ||
        (inherited && before.commitSequence != position.commitSequence))
        throw StoreBusy("selected inputs: requested graph position is no longer available");
    SelectedInputs result;
    const auto records = store_->objectsAtVersions(*txn_, refs, result.trackDatasets);
    std::set<std::string> objects;
    for (size_t i = 0; i < refs.size(); ++i) {
        if (!records[i] || records[i]->deleted) throw std::invalid_argument("selected object is not retained: " + refs[i].objectUuid);
        // Whichever relationships are read: one state of an object.
        if (!objects.insert(records[i]->objectUuid).second)
            throw std::invalid_argument("object history: object selected twice: " + records[i]->objectUuid);
        result.objects.push_back(*records[i]);
    }
    if (relationshipVersions) {
        std::set<std::tuple<std::string, std::string, std::string, int64_t>> selected;
        const auto key = [](const ObjectVersion& ref) {
            return std::tuple(util::canonicalUuid(ref.storeUuid), util::canonicalUuid(ref.generation),
                              util::canonicalUuid(ref.objectUuid), ref.version);
        };
        for (const auto& ref : refs) selected.insert(key(ref));
        for (const auto& ref : *relationshipVersions)
            if (!selected.contains(key(ref)))
                throw std::invalid_argument("selected inputs: relationships requested of an unselected object: " + ref.objectUuid);
    }
    result.relationships = relationshipsAt(relationshipVersions ? *relationshipVersions : refs);
    return result;
}

ObjectVersion StoreReader::decodeObjectReference(const std::string& json) const
{
    using Json = nlohmann::json;
    auto input = Json::parse(json);
    if (input.is_string()) {
        auto text = input.get<std::string>();
        if (text.starts_with("vcobj:")) text.erase(0, 6);
        const auto at = text.find('@');
        input = Json{{"uuid", text.substr(0, at)}};
        if (at != std::string::npos) {
            const auto suffix = text.substr(at + 1);
            const auto slash = suffix.find('/'), last = suffix.rfind('/');
            if (slash == std::string::npos || slash == last || slash == 0 || last == suffix.size()-1)
                throw std::invalid_argument("stored reference requires store/generation/version; regenerate ownerless locators");
            const auto number = suffix.substr(last+1);
            int64_t version = 0;
            const auto [end, error] = std::from_chars(number.data(), number.data()+number.size(), version);
            if (error != std::errc{} || end != number.data()+number.size() || version <= 0)
                throw std::invalid_argument("stored reference requires a numbered version");
            input = detail::objectVersionJson({suffix.substr(0,slash), suffix.substr(slash+1,last-slash-1), input.at("uuid").get<std::string>(), version});
        }
    }
    if (!input.is_object()) throw std::invalid_argument("object reference input must be an object or locator");
    if (input.contains("revision"))
        throw std::invalid_argument("stored references select a numbered version, not a revision");
    if (input.contains("reference")) {
        const auto ref = detail::objectVersionFrom(input.at("reference"));
        if (input.contains("uuid") && util::canonicalUuid(input.at("uuid").get<std::string>()) != ref.objectUuid)
            throw std::invalid_argument("reference names a different object");
        if (input.contains("version") || input.contains("generation") || input.contains("store"))
            throw std::invalid_argument("reference cannot be combined with separate version fields");
        return ref;
    }
    if (input.contains("object")) return detail::objectVersionFrom(input);
    const auto uuid = util::canonicalUuid(input.at("uuid").get<std::string>());
    if (input.contains("store") || input.contains("generation") || input.contains("version"))
        throw std::invalid_argument("numbered selections require a complete reference; regenerate legacy selectors");
    const auto selected = selectedObject(uuid);
    if (!selected) throw std::invalid_argument("stored object selection is unavailable");
    return selected->reference();
}

std::vector<ObjectVersion> StoreReader::versionsAt(const ObjectVersion&) const
{
    throw std::runtime_error("reader does not support publication snapshot selection");
}
std::vector<ObjectVersion> LocalStoreReader::versionsAt(const ObjectVersion& ref) const { return store_->versionsAt(*txn_, ref); }
void LocalStoreReader::validateExportDestination(const std::filesystem::path& path) const { store_->validateExportDestination(*txn_, path); }
std::optional<std::filesystem::path> StoreReader::resolveStoragePath(const std::string&,
    const std::optional<std::filesystem::path>&) const { throw std::runtime_error("reader does not support source location resolution"); }
std::optional<std::filesystem::path> LocalStoreReader::resolveStoragePath(const std::string& uuid,
    const std::optional<std::filesystem::path>& root) const { return store_->resolveStoragePath(*txn_, uuid, root); }

std::optional<ObjectRevision> StoreReader::selectedObject(const std::string& objectUuid,std::optional<int64_t> version,
    const std::optional<std::string>& generation,const std::optional<ObjectVersion>& reference) const
{
    const auto uuid=util::canonicalUuid(objectUuid);
    if(reference){
        if(util::canonicalUuid(reference->objectUuid)!=uuid||version||generation)
            throw std::invalid_argument("reference must name this object and cannot be combined with version/generation");
        return objectsAtVersions({*reference}).front();
    }
    if(generation&&!version)throw std::invalid_argument("generation requires a version");
    const auto current=currentObject(uuid);
    return version&&current?objectsAtVersions({current->reference(version,generation)}).front():current;
}

std::vector<int64_t> StoreReader::assignGeometryPointIds(const std::string& objectUuid,const std::string& array,
                                                       std::vector<int64_t> ids) const
{
    std::set<int64_t> used;
    std::vector<size_t> unassigned;
    for(size_t i=0;i<ids.size();++i)
        if(ids[i]<0||!used.insert(ids[i]).second)unassigned.push_back(i);
    if(unassigned.empty())return ids;
    auto next=nextGeometryPointId(objectUuid,array);
    if(!used.empty()){
        if(*used.rbegin()==INT64_MAX)throw std::overflow_error("geometry point IDs exhausted");
        next=std::max(next,*used.rbegin()+1);
    }
    for(const auto i:unassigned){
        if(next==INT64_MAX)throw std::overflow_error("geometry point IDs exhausted");
        ids[i]=next++;
    }
    return ids;
}

int64_t LocalStoreReader::nextGeometryPointId(const std::string& objectUuid,const std::string& array) const
{
    return store_->nextGeometryPointId(*txn_,objectUuid,array);
}

std::vector<vcr::catalog::TransformResolution> StoreReader::availableTransforms(const std::string& objectUuid) const
{
    const auto object = currentObject(objectUuid);
    if (!object) throw std::invalid_argument("object not found");
    return availableTransforms(*object);
}

std::vector<vcr::catalog::TransformResolution> StoreReader::availableTransforms(const ObjectRevision& object) const
{
    const auto coordinates = geometryCoordinates(
        nlohmann::json::parse(object.record.meta).value("coordinates", nlohmann::json::object()));
    if (coordinates["volume_uuid"].is_null() || coordinates["scale_factor"].is_null()) return {};
    const auto source = coordinates["volume_uuid"].get<std::string>();
    const auto context = volumeTransforms();
    auto result = context.graph.available(source);
    for (auto& resolution : result) resolution = context.resolve(source, resolution.target);
    return result;
}

PackedGeometryArray StoreReader::readGeometryArrays(const std::vector<std::string>& revisionUuids,
                                                   const std::string& arrayName, bool includeTails) const
{
    if (arrayName == "line_points" && !includeTails && !revisionUuids.empty()) {
        auto line = readGeometryArrays(revisionUuids, arrayName, true);
        detail::dropLineTails(line, readGeometryArrays(revisionUuids, "control_points"));
        return line;
    }
    PackedGeometryArray packed;
    for (const auto& revision : revisionUuids) {
        const auto descriptor = geometryRevision(revision);
        if (!descriptor) throw std::invalid_argument("geometry: revision not found");
        const auto found = std::find_if(descriptor->arrays.begin(), descriptor->arrays.end(),
                                        [&](const auto& a) { return a.name == arrayName; });
        if (found == descriptor->arrays.end()) throw std::invalid_argument("geometry: array not found: " + arrayName);
        const auto& shape = found->shape;
        if (packed.offsets.size() == 1) { packed.dtype = found->dtype; packed.shape = shape; packed.shape[0] = 0; }
        if (packed.dtype != found->dtype || packed.shape.size() != shape.size() ||
            !std::equal(shape.begin() + 1, shape.end(), packed.shape.begin() + 1))
            throw std::invalid_argument("geometry: packed arrays require matching dtype and trailing dimensions");
        const auto bytes = readGeometryArray(revision, arrayName);
        packed.data.insert(packed.data.end(), bytes.begin(), bytes.end());
        packed.shape[0] += shape[0];
        packed.offsets.push_back(uint64_t(packed.shape[0]));
    }
    return packed;
}

GeometryData StoreReader::readGeometryData(const std::string& revisionUuid, uint64_t budget) const
{
    const auto revision = geometryRevision(revisionUuid);
    if (!revision) throw std::invalid_argument("geometry revision not found");
    uint64_t total = 0;
    for (const auto& array : revision->arrays) {
        if (array.byteLength < 0 || uint64_t(array.byteLength) > budget - total)
            throw std::runtime_error("geometry read exceeds byte budget; use bounded ranges");
        total += uint64_t(array.byteLength);
    }
    GeometryData data; data.kind = revision->kind; data.formatVersion = revision->formatVersion;
    data.coordinateSystem = revision->coordinateSystem; data.attributes = revision->attributes;
    for (const auto& info : revision->arrays) {
        GeometryArray array{info.name, info.dtype, info.shape, {}};
        array.bytes.reserve(size_t(info.byteLength));
        for (int64_t offset = 0; offset < info.byteLength;) {
            const auto count = std::min<int64_t>(1024 * 1024, info.byteLength - offset);
            auto bytes = readGeometryArray(revisionUuid, info.name, offset, count);
            array.bytes.insert(array.bytes.end(), bytes.begin(), bytes.end()); offset += count;
        }
        data.arrays.push_back(std::move(array));
    }
    return data;
}

double StoreReader::geometryLengthInVolume(const std::string& objectUuid, const std::string& target,
                                           double targetScale) const
{
    const auto object = currentObject(objectUuid);
    if (!object || (object->record.kind != "fiber" && object->record.kind != "track"))
        throw std::invalid_argument("length requires fiber or track");
    const auto& kind = object->record.kind;
    const auto mapping = volumeTransforms().toVolume(nlohmann::json::parse(object->record.meta), target, targetScale);
    if (!mapping) throw std::invalid_argument("volume mapping is unavailable or ambiguous");
    if (!object->geometryRevision) throw std::invalid_argument("object has no geometry");
    const auto descriptor = geometryRevision(*object->geometryRevision);
    if (!descriptor) throw std::invalid_argument("object has no geometry");
    const auto rows = [&](const std::string& name) {
        for (const auto& array : descriptor->arrays)
            if (array.name == name) return array.shape.at(0);
        throw std::invalid_argument("geometry: array not found: " + name);
    };
    const auto range = detail::lengthRows(kind, rows, [&](const std::string& name, int64_t offset, int64_t bytes) {
        return readGeometryArray(descriptor->uuid, name, offset, bytes);
    });
    return detail::polylineLength(
        [&](int64_t offset, int64_t bytes) { return readGeometryArray(descriptor->uuid, range.name, offset, bytes); },
        range.begin, range.end, kind, *mapping);
}

void expectRelationshipEndpoints(const StoreReader& reader, TransactionRequest& request)
{
    auto& expected = request.expectedObjects;
    EdgeSelection edges;
    edges.endpointUuids.emplace();
    for (const auto& [uuid, version] : expected)
        if (version.number()) edges.endpointUuids->push_back(uuid);
    if (edges.endpointUuids->empty()) return;
    edges.includeRetired = true;
    std::set<std::string> endpoints(edges.endpointUuids->begin(), edges.endpointUuids->end());
    for (const auto& edge : reader.selectEdges(edges))
        for (const auto& endpoint : {edge.aUuid, edge.bUuid})
            if (!expected.contains(endpoint)) endpoints.insert(endpoint);
    for (const auto& endpoint : endpoints) {
        if (const auto guard = expected.find(endpoint); guard != expected.end() && guard->second.complete()) continue;
        const auto head = reader.currentObject(endpoint);
        const auto [entry, inserted] = expected.emplace(endpoint, std::nullopt);
        // Never replace a stale caller expectation with a newer snapshot.
        if (head && (inserted || entry->second.number() == head->version)) expectObject(request, *head);
    }
}

void expectRelationshipEndpoints(const StoreReader& reader, RecordSelection& expected)
{
    TransactionRequest request;
    request.expectedObjects = expected;
    expectRelationshipEndpoints(reader, request);
    expected = std::move(request.expectedObjects);
}

void editCurrentRequest(const StoreReader& reader, TransactionRequest& request, const std::vector<std::string>& objectUuids,
                        std::vector<TransactionOperation> operations)
{
    buildCurrentEditRequest(reader, request, objectUuids, [&] { return std::move(operations); });
}

void buildCurrentEditRequest(const StoreReader& reader, TransactionRequest& request, const std::vector<std::string>& objectUuids,
                             const std::function<std::vector<TransactionOperation>()>& operations)
{
    std::vector<std::string> uuids;
    for (const auto& objectUuid : objectUuids) {
        const auto uuid = util::canonicalUuid(objectUuid);
        const auto current = reader.currentObject(uuid);
        if (!current) throw std::runtime_error("object is not in the store: " + uuid);
        expectObject(request, current->reference());
        uuids.push_back(uuid);
    }
    expectRelationshipEndpoints(reader, request);
    for (auto& operation : operations()) request.operations.push_back(std::move(operation));
    if (uuids.empty()) return;
    const auto status = reader.status();
    EdgeSelection edges;
    edges.endpointUuids = uuids;
    edges.includeRetired = true;
    std::set<std::string> kept;
    std::set<std::string> decidedEdges, removedEndpoints;
    for (const auto& operation : request.operations) {
        if (const auto* remove = std::get_if<RemoveEdgeOp>(&operation))
            decidedEdges.insert(util::canonicalUuid(remove->uuid));
        else if (const auto* retain = std::get_if<RetainRelationshipOp>(&operation))
            decidedEdges.insert(util::canonicalUuid(retain->uuid));
        else if (const auto* keep = std::get_if<KeepRecordedRelationshipOp>(&operation))
            decidedEdges.insert(util::canonicalUuid(keep->uuid));
        else if (const auto* retire = std::get_if<RetireObjectOp>(&operation))
            removedEndpoints.insert(util::canonicalUuid(retire->uuid));
        else if (const auto* restore = std::get_if<RestoreObjectOp>(&operation); restore && restore->source)
            removedEndpoints.insert(util::canonicalUuid(restore->uuid));
    }
    for (const auto& edge : reader.selectEdges(edges, std::vector<std::string>{}))
        // In direct mode, the writer checks local edges' dependencies without
        // inventing an archive. Inherited bindings remain retained by their owner.
        if ((status.historyEnabled || edge.versionStoreUuid != status.storeUuid) &&
            !decidedEdges.contains(edge.uuid) && !removedEndpoints.contains(edge.aUuid) &&
            !removedEndpoints.contains(edge.bUuid) && kept.insert(edge.uuid).second) {
            request.operations.push_back(KeepRecordedRelationshipOp{edge.uuid});
        }
}

RecordSelection transformDependencies(const StoreReader& reader)
{
    RecordSelection result;
    for (const auto* kind : {"volume_transform", "volume_transform_choice"}) {
        ObjectSelection selection;
        selection.kind = kind;
        selection.includeRetired = true;
        for (const auto& record : reader.selectObjects(selection)) {
            if (!record.version) throw std::runtime_error("transform record without a numbered version: " + record.uuid);
            result.emplace(record.uuid, record.reference());
        }
    }
    return result;
}

std::optional<int64_t> currentVersionOf(const StoreReader& reader, const std::string& objectUuid)
{
    if (const auto head = reader.currentObject(objectUuid)) return head->version;
    const auto history = reader.objectHistory(objectUuid, true);
    return history.empty() ? std::nullopt : std::optional(history.back().version);
}

RecordExpectation currentObjectExpectation(const StoreReader& reader, const std::string& objectUuid)
{
    const auto current = reader.currentObject(objectUuid, true);
    if (!current) return {};
    RecordExpectation expected{current->reference()};
    expected.deleted = current->deleted;
    return expected;
}

RecordSelection selectCurrentExpectations(const StoreReader& reader, const VersionSelection& numbers, bool relationships)
{
    RecordSelection result;
    for (const auto& [key, number] : numbers) {
        const auto uuid = util::canonicalUuid(key);
        if (result.contains(uuid)) throw std::invalid_argument("duplicate expected record identity");
        if (!number) { result[uuid] = std::nullopt; continue; }
        RecordExpectation selected;
        if (relationships) {
            EdgeSelection query; query.uuids = {uuid}; query.includeRetired = true;
            const auto edges = reader.selectEdges(query);
            if (!edges.empty()) selected = edges.front().reference();
        } else if (const auto current = reader.currentObject(uuid)) selected = current->reference();
        if (selected.number() != number)
            throw TransactionConflict(TransactionConflict::Reason::Version,
                {{relationships ? "relationship" : "object", uuid, number, selected.number()}},
                "current-owner selection: requested version is not the live selected version");
        result.emplace(uuid, std::move(selected));
    }
    return result;
}

std::vector<EdgeRecord> attachments(const StoreReader& reader, const std::string& ownerUuid,
                                    const std::optional<std::string>& role)
{
    EdgeSelection selection;
    selection.kind = kAttachmentEdgeKind;
    selection.endpointUuids = std::vector<std::string>{ownerUuid};
    auto edges = reader.selectEdges(selection);
    if (role)
        std::erase_if(edges, [&](const EdgeRecord& edge) {
            return nlohmann::json::parse(edge.meta).value("role", std::string{}) != *role;
        });
    return edges;
}

bool changesTouchKinds(const StoreReader& reader, const FeedCursor& since, const std::set<std::string>& kinds)
{
    const auto status = reader.status();
    if (since.storeUuid != status.storeUuid || since.generation != status.generation) return true;
    if (!status.historyEnabled) return since.sequence != status.commitSequence || since.offset != 0;
    std::vector<ObjectVersion> objects;
    std::vector<std::string> edges;
    for (auto cursor = since;;) {
        const auto page = reader.changesSince(cursor);
        if (!page.cursorValid) return true;
        for (const auto& commit : page.commits)
            for (const auto& change : commit.changes)
                if (change.recordKind == "object") objects.push_back({status.storeUuid, status.generation, change.uuid, change.version});
                else edges.push_back(change.uuid);
        cursor = page.next;
        if (!page.more) break;
    }
    // Objects by their changed versions (a deletion's keeps the record it
    // removed); relationships by their current record.
    for (const auto& revision : objects.empty() ? std::vector<std::optional<ObjectRevision>>{} : reader.objectsAtVersions(objects))
        if (!revision || kinds.contains(revision->record.kind)) return true;
    if (edges.empty()) return false;
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
    EdgeSelection selection;
    selection.uuids = edges;
    selection.includeRetired = true;
    const auto found = reader.selectEdges(selection, std::vector<std::string>{"kind"});
    if (found.size() != edges.size()) return true;
    return std::any_of(found.begin(), found.end(), [&](const auto& edge) { return kinds.contains(edge.kind); });
}

StoreStatus LocalStoreReader::status() const { return store_->status(*txn_); }

ChangePage LocalStoreReader::changesSince(const FeedCursor& cursor, int64_t maxChanges) const
{
    return store_->changesSince(*txn_, cursor, maxChanges);
}

std::optional<ObjectRevision> LocalStoreReader::currentObject(const std::string& objectUuid, bool includeDeleted) const
{
    auto revision = store_->currentObjectRevision(*txn_, objectUuid);
    if (revision && revision->deleted && !includeDeleted) return std::nullopt;
    return revision;
}

std::vector<ObjectRevision> LocalStoreReader::objectHistory(const std::string& objectUuid, bool ifRetained) const
{
    return store_->objectHistory(*txn_, objectUuid, ifRetained);
}

std::vector<std::optional<ObjectRevision>> LocalStoreReader::objectsAtVersions(
    const std::vector<ObjectVersion>& references) const
{
    return store_->objectsAtVersions(*txn_, references);
}

std::vector<SelectedRelationship> LocalStoreReader::relationshipsAt(const std::vector<ObjectVersion>& versions) const
{
    return store_->relationshipsAt(*txn_, versions);
}

std::optional<GeometryRevision> LocalStoreReader::currentGeometry(const std::string& objectUuid) const
{
    return store_->currentGeometry(*txn_, objectUuid);
}

std::optional<GeometryRevision> LocalStoreReader::geometryRevision(const std::string& revisionUuid) const
{
    return store_->geometryRevision(*txn_, revisionUuid);
}

std::vector<uint8_t> LocalStoreReader::readGeometryArray(const std::string& revisionUuid, const std::string& arrayName,
                                                         int64_t byteOffset, const std::optional<int64_t>& byteCount) const
{
    return store_->readGeometryArray(*txn_, revisionUuid, arrayName, byteOffset, byteCount);
}

PackedGeometryArray LocalStoreReader::readGeometryArrays(const std::vector<std::string>& revisionUuids,
                                                        const std::string& arrayName, bool includeTails) const
{
    return store_->readGeometryArrays(*txn_, revisionUuids, arrayName, includeTails);
}

std::vector<uint8_t> LocalStoreReader::readGeometryRectangle(const std::string& revisionUuid, const std::string& arrayName,
                                                             int64_t row, int64_t column, int64_t rows,
                                                             int64_t columns) const
{
    return store_->readGeometryRectangle(*txn_, revisionUuid, arrayName, row, column, rows, columns);
}

nlohmann::json LocalStoreReader::geometryPointAnnotations(const std::string& revisionUuid, const std::string& arrayName) const
{
    return store_->geometryPointAnnotations(*txn_, revisionUuid, arrayName);
}

void LocalStoreReader::scanExtensionRows(const std::string& table, const std::function<bool(const ExtensionRow&)>& visitor,
                                         std::span<const ExtensionValue> keyPrefix) const
{
    store_->scanExtensionRows(*txn_, table, visitor, keyPrefix);
}

std::optional<ObjectRevision> LocalStoreReader::objectAtGeometry(const std::string& uuid) const
{ return store_->objectAtGeometry(*txn_,uuid); }
VolumeTransforms LocalStoreReader::volumeTransforms() const { return store_->volumeTransforms(*txn_); }

std::vector<ObjectRecord> LocalStoreReader::selectObjects(const ObjectSelection& selection,
                                                          const std::optional<std::vector<std::string>>& fields) const
{
    return store_->selectObjects(*txn_, selection, fields);
}

std::vector<EdgeRecord> LocalStoreReader::selectEdges(const EdgeSelection& selection,
                                                      const std::optional<std::vector<std::string>>& fields) const
{
    return store_->selectEdges(*txn_, selection, fields);
}

std::vector<std::string> LocalStoreReader::componentOf(const std::string& objectUuid,
                                                       const std::vector<std::string>& edgeKinds,
                                                       const std::atomic_bool* cancel) const
{
    return store_->componentOf(*txn_, objectUuid, edgeKinds, cancel);
}

std::vector<std::string> LocalStoreReader::neighbours(const std::string& objectUuid,
                                                      const std::optional<std::string>& edgeKind,
                                                      const std::optional<std::string>& neighbourKind) const
{
    return store_->neighbours(*txn_, objectUuid, edgeKind, neighbourKind);
}

int64_t LocalStoreReader::objectCount(const std::string& kind, bool includeRetired) const
{
    return store_->objectCount(*txn_, kind, includeRetired);
}

int64_t LocalStoreReader::unboundObjectCount(const std::string& kind, const std::string& volume) const
{
    return store_->unboundObjectCount(*txn_, kind, volume);
}

std::vector<std::string> LocalStoreReader::objectTags(const std::optional<std::string>& kind) const
{
    return store_->objectTags(*txn_, kind);
}

} // namespace vc::objects
