#include "TestSupport.hpp"
#include "DraftCheckpoints.hpp"
#include "internal/Anchors.hpp"
#include "internal/JsonFields.hpp"
#include "geometry/SequenceMetadata.hpp"
#include "geometry/GeometryDelta.hpp"
#include "internal/Database.hpp"
#include "internal/ExtensionHistory.hpp"
#include "imports/SourceRelationships.hpp"
#include "vc_object_store/objects/FiberJson.hpp"
#include "vc_object_store/objects/GeometryIngest.hpp"
#include "vc_object_store/objects/PackedStore.hpp"
#include "vc_object_store/objects/TransactionJson.hpp"
#include "vc_object_store/geometry/Geometry.hpp"
#ifdef VC_TEST_NATIVE_FORMATS
#include "vc_object_store/objects/CatalogStore.hpp"
#include "vc_object_store/objects/GeometryExport.hpp"
#endif
#include <algorithm>
#include <fstream>
#include <iostream>
#include <openssl/sha.h>

using namespace vc::objects;
using Json = nlohmann::json;

namespace {
template<class Decode> void rejectsArray(Decode decode)
{
    try { decode(); }
    catch (const std::invalid_argument& error) {
        require(std::string(error.what()).find("array") != std::string::npos, "reject at array schema admission");
        return;
    }
    throw std::runtime_error("malformed array was admitted");
}
// Check each owning decoder, not merely the generic extraction helper. Empty
// and named-object collections must not silently become empty or value lists.
template<class Decode> void arrayBoundary(Json valid, const char* path, Decode decode)
{
    const Json::json_pointer field(path);
    require(valid.at(field).is_array(), "fixture names an array field");
    decode(valid.dump());
    auto named = Json::object();
    if (!valid.at(field).empty()) named["entry"] = valid.at(field).front();
    for (const auto& bad : std::vector<Json>{named, nullptr, "", 1, true}) {
        auto changed = valid; changed[field] = bad;
        rejectsArray([&] { decode(changed.dump()); });
    }
}

void wireBoundaries(const StoreStatus& status)
{
    arrayBoundary(Json::parse(transactionConflictToJson(TransactionConflict(
        TransactionConflict::Reason::Version, {}, "test"))), "/details",
        [](const auto& text) { transactionConflictFromJson(text); });
    ChangePage page; page.next.storeUuid = status.storeUuid; page.next.generation = status.generation;
    page.commits.push_back(FeedCommit{});
    arrayBoundary(Json::parse(changePageToJson(page)), "/commits",
        [](const auto& text) { changePageFromJson(text); });
    arrayBoundary(Json::parse(changePageToJson(page)), "/commits/0/changes",
        [](const auto& text) { changePageFromJson(text); });
    const auto check = [&](const std::string& text, const char* path, auto decode) {
        arrayBoundary(Json::parse(text), path, decode);
    };
    check(objectQueryResultToJson(status, {}, std::nullopt), "/objects",
        [](const auto& text) { objectQueryResultFromJson(text, nullptr); });
    check(edgeQueryResultToJson(status, {}, std::nullopt), "/edges",
        [](const auto& text) { edgeQueryResultFromJson(text, nullptr); });
    check(objectHistoryToJson(status, {}), "/revisions",
        [](const auto& text) { objectHistoryFromJson(text, nullptr); });
    // Null elements mean missing exact versions; null containers do not.
    check(objectsAtVersionsResultToJson(status, {std::nullopt}), "/revisions",
        [](const auto& text) { objectsAtVersionsResultFromJson(text, nullptr); });
    check(relationshipQueryResultToJson(status, {}), "/relationships",
        [](const auto& text) { relationshipQueryResultFromJson(text, nullptr); });
    for (const auto* path : {"/inputs/objects", "/inputs/relationships"})
        check(selectedInputsToJson(status, {}), path,
            [](const auto& text) { selectedInputsFromJson(text); });
    check(regionQueryResultToJson(status, {}), "/result/runs",
        [](const auto& text) { regionQueryResultFromJson(text, nullptr); });
    check(proximityQueryResultToJson(status, {}), "/hits",
        [](const auto& text) { proximityQueryResultFromJson(text, nullptr); });
    GeometryRevision geometry;
    check(geometryRevisionToJson(geometry), "/arrays",
        [](const auto& text) { geometryRevisionFromJson(text); });
}

void commandBoundaries(ObjectStore& store, const StoreStatus& status)
{
    TransactionRequest request;
    request.requestUuid = util::newUuid(); request.storeUuid = status.storeUuid;
    request.generation = status.generation; request.author = "test";
    ObjectRecord record; record.uuid = util::newUuid(); record.kind = "note";
    request.expectedObjects = {{record.uuid, std::nullopt}};
    request.operations = {CreateObjectOp{objectRecordJson(record)}};
    const auto raw = Json::parse(transactionRequestToJson(request));
    for (int route = 0; route != 4; ++route)
        arrayBoundary(raw, "/operations", [&](const auto& text) {
            if (route == 0) transactionRequestFromJson(text, {});
            if (route == 1) transactionJsonPayloadHashes(text);
            if (route == 2) transactionJsonHasPreparedOperations(text);
            if (route == 3) store.submit(text, {});
        });

    // Invalid nested lists must reject during admission, before missing payload
    // discovery or a saved-receipt retry can return an answer.
    const auto data = vc::geometry::encode(vc::geometry::Fiber{{}, {{0,0,0}, {1,0,0}}, {}});
    const std::vector<std::pair<TransactionOperation, const char*>> cases{
        {PutGeometryOp{record.uuid, data, {}}, "/operations/0/data/arrays"},
        {PutGeometryOp{record.uuid, data, {}}, "/operations/0/relationships"},
        {EditGeometryOp{record.uuid, {}, {}}, "/operations/0/edits"},
        {EditGeometryRectangleOp{}, "/operations/0/relationships"},
        {SetSurfaceChannelsOp{}, "/operations/0/channels"},
        {RecordCatalogTransformsOp{}, "/operations/0/registrations"},
        {IngestGeometryOp{}, "/operations/0/items"},
    };
    // Defaults above need canonical UUIDs even though no operation is applied.
    for (auto [operation, path] : cases) {
        std::visit([&](auto& op) {
            if constexpr (requires { op.objectUuid; }) op.objectUuid = record.uuid;
        }, operation);
        request.operations = {operation};
        const auto j = Json::parse(transactionRequestToJson(request));
        for (const auto& bad : std::vector<Json>{Json::object(), nullptr, ""}) {
            auto changed = j; changed[Json::json_pointer(path)] = bad;
            rejectsArray([&] { transactionJsonPayloadHashes(changed.dump()); });
            rejectsArray([&] { transactionJsonHasPreparedOperations(changed.dump()); });
            rejectsArray([&] { transactionRequestFromJson(changed.dump(), {}); });
            rejectsArray([&] { store.submit(changed.dump(), {}); });
        }
    }
}

void persistedAndTopologyBoundaries(const std::filesystem::path& root)
{
    for (const auto& malformed : std::vector<Json>{Json::array(), nullptr, ""})
        mustFail([&] { detail::jsonArrayField(malformed,"optional",true); });
    detail::DraftDirectory checkpoint(root / "drafts");
    auto manifest = Json{{"format",1},{"sequence",1},{"drafts",Json::object()},{"pending",Json::array()}};
    arrayBoundary(manifest, "/pending", [&](const auto& text) {
        { std::ofstream out(root / "drafts" / "checkpoint.json"); out << text; }
        checkpoint.load();
    });
    for (const auto& bad : std::vector<Json>{Json::object(), nullptr, ""}) {
        mustFail([&] { Anchor anchor; detail::dependenciesFromJson(anchor, {{"points",bad}}); });
        mustFail([&] { detail::unpackAnnotation(nullptr, {{"annotation_chunks",bad},{"byte_length",0}}); });
        rejectsArray([&] { detail::loadGeometryManifest(nullptr, "", Json{{"delta",{{"chunks",bad}}}}.dump(), ""); });
        for (const auto* field : {"branches", "adjacent_branches"}) {
            mustFail([&] { detail::validateSourceTopology("fiber", {{field,bad}}); });
            Json source{{"type","vc3d_fiber"},{"version",4},{"uuid",util::newUuid()},{field,bad}};
            mustFail([&] { decodeFiberJson(source.dump()); });
        }
        mustFail([&] { detail::validateSourceTopology("point_collection", {{"windings_linked",bad}}); });
        mustFail([&] { detail::validateSourceTopology("point_collection", {{"point_attributes",Json::array({Json{{"links",bad}}})}}); });
#ifdef VC_TEST_NATIVE_FORMATS
        ObjectRecord catalog; catalog.meta=Json{{"catalog",{{"files",bad}}}}.dump();
        rejectsArray([&] { catalogReference(catalog); });
#endif
    }
    detail::validateSourceTopology("fiber", Json::object());
    detail::validateSourceTopology("point_collection", {{"point_attributes", Json::array({nullptr,Json::object()})}});
    Anchor anchor; detail::dependenciesFromJson(anchor, {{"points",Json::array()}});
    require(anchor.points.empty(), "valid empty anchor points");
}

#ifdef VC_TEST_NATIVE_FORMATS
void nativeSurfaceExport(const std::filesystem::path& root)
{
    OpenOptions options; options.author = "test";
    auto store = ObjectStore::create(root / "native-surface.vcobj", options);
    const Json coordinates{{"volume_uuid", "test-volume"}, {"scale_factor", 1}};
    const vc::geometry::Surface surface{2, 2, {0.05f, 0.05f},
        {{1, 2, 3}, {21, 2, 3}, {1, 22, 3}, {21, 22, 3}}};
    std::string uuid;
    {
        auto write = store.write();
        ObjectRecord record;
        record.kind = "surface";
        record.meta = Json{{"source", "vc_grow_seg_from_seed"}, {"coordinates", coordinates},
                           {"max_gen", 8}, {"elapsed_time_s", 3.751427125}}.dump();
        uuid = store.upsertObject(write, record);
        store.putGeometry(write, uuid, vc::geometry::encode(surface));
        write.commit();
    }
    const auto output = root / "native-surface";
    exportGeometry(store, uuid, output);
    std::ifstream file(output / "meta.json");
    const auto metadata = Json::parse(file);
    require(metadata.at("source") == "vc_grow_seg_from_seed", "export preserves the native source label");
    require(metadata.value("max_gen", -1) == 8 && metadata.value("elapsed_time_s", -1.) == 3.751427125,
            "export preserves native GrowPatch run metadata");
    require(metadata.at("coordinates") == coordinates, "export preserves the declared volume and scale");
    require(!metadata.contains("inpaint_support"), "no support summary invented for a new surface");
    auto reimported = ObjectStore::create(root / "native-surface-round-trip.vcobj", options);
    const auto report = ingestGeometrySource(reimported, "surface", output);
    require(report.ingested == 1 && report.problems.empty(), "native surface export reimports");
    auto originalRead = store.read();
    auto importedRead = reimported.read();
    const auto original = store.currentGeometry(originalRead, uuid);
    const auto imported = reimported.currentGeometry(importedRead, uuid);
    require(original && imported, "both surface geometries exist");
    require(store.readGeometryArray(originalRead, original->uuid, "points") ==
            reimported.readGeometryArray(importedRead, imported->uuid, "points"),
            "native surface export round-trips exact coordinates");
}

void inpaintSupportExport(const std::filesystem::path& root)
{
    OpenOptions options; options.author = "test"; options.history = HistoryMode::On;
    auto store = ObjectStore::create(root / "inpaint.vcobj", options);
    const Json imported{{"status", "scored"}, {"filled_cells", 0}};
    const Json scored{{"status", "scored"}, {"filled_cells", 1}, {"unsupported_cells", 1}};
    const Json skipped{{"status", "not_scored"}, {"reason", "growth_scale"}};
    const Json anchor{{"version", 1}, {"mode", "fixed-vertex"}, {"xyz", {1, 2, 3}}};
    vc::geometry::Surface surface{2, 2, {1, 1},
        {{1, 2, 3}, {2, 2, 3}, {1, 3, 3}, {2, 3, 3}}};
    surface.channels.push_back({"inpaint_support", "|u1", {2, 2}, {0, 0, 0, 0}});
    std::string uuid;
    {
        auto write = store.write();
        ObjectRecord record;
        record.kind = "surface";
        record.name = "punched";
        record.meta = Json{{"source", {{"inpaint_support", imported}, {"max_gen", 44}, {"elapsed_time_s", 2.236}}},
                           {"seed_anchor", anchor}}.dump();
        uuid = store.upsertObject(write, record);
        store.putGeometry(write, uuid, vc::geometry::encode(surface));
        write.commit();
    }
    auto save = [&](const Json& summary, uint8_t flag) {
        auto write = store.write();
        if (surface.channels.front().bytes.back() != flag) {
            surface.channels.front().bytes.back() = flag;
            store.updateSurfaceChannels(write, uuid, surface.channels, {}, store.currentGeometry(write, uuid)->uuid);
        }
        store.setMeta(write, uuid, "inpaint_support", summary.dump());
        if (summary == scored) {
            auto record = store.objectByUuid(write, uuid).value();
            record.name = "fill";
            store.upsertObject(write, record);
            store.setMeta(write, uuid, "max_gen", "0");
            store.setMeta(write, uuid, "elapsed_time_s", "69.666496079");
        } else {
            store.setMeta(write, uuid, "max_gen", "null");
            store.setMeta(write, uuid, "elapsed_time_s", "null");
        }
        write.commit();
    };
    auto check = [&](const char* name, const Json& expected, std::optional<ObjectVersion> pin = {}) {
        const auto output = root / name;
        const auto selected = exportGeometry(store, uuid, output, pin);
        const auto decoded = prepareGeometrySource("surface", output);
        const auto& meta = decoded.at(0).source;
        require(meta.at("seed_anchor") == anchor, "support edits preserve the seed anchor");
        require(meta.at("name") == (expected == imported ? "punched" : "fill"), "use the selected record name");
        if (expected == imported)
            require(meta.at("max_gen") == 44 && meta.at("elapsed_time_s") == 2.236, "retain imported run metadata");
        else if (expected == scored)
            require(meta.at("max_gen") == 0 && meta.at("elapsed_time_s") == 69.666496079,
                    "selected run metadata overrides the import, including generation zero");
        else
            require(!meta.contains("max_gen") && !meta.contains("elapsed_time_s"), "explicit clears suppress imported values");
        const auto& arrays = decoded.at(0).geometry.arrays;
        const auto flags = std::find_if(arrays.begin(), arrays.end(),
                                        [](const auto& a) { return a.name == "inpaint_support"; });
        const uint8_t expectedFlag = expected == scored ? 3 : 0;
        require(flags != arrays.end() && flags->bytes == std::vector<uint8_t>{0, 0, 0, expectedFlag},
                "reimported support flags belong to the same selection as the summary");
        if (expected.is_null())
            require(!meta.contains("inpaint_support"), "explicit clear suppresses the imported summary");
        else
            require(meta.at("inpaint_support") == expected, "export uses the selected surface's Inpaint summary");
        return selected;
    };
    const auto initial = check("imported", imported);
    save(scored, 3);
    const auto edited = check("scored", scored);
    save(skipped, 0);
    const auto withheld = check("skipped", skipped);
    save(nullptr, 0);
    check("cleared", nullptr);
    check("historical-skipped", skipped, withheld);
    check("historical-scored", scored, edited);
    check("historical-import", imported, initial);
}
#endif

void packedDirectoryBoundary(const std::filesystem::path& root)
{
    const auto path=root/"packed.vcobj";
    const auto id=util::newUuid();
    {
        PackedStoreBuilder builder(path);
        const auto member=builder.addDatabase(id);
        {
            std::unique_ptr<sqlite3,decltype(&sqlite3_close)> db(
                detail::openConnection(member,SQLITE_OPEN_READWRITE|SQLITE_OPEN_CREATE,{},false),sqlite3_close);
            detail::exec(db.get(),"CREATE TABLE fixture(id INTEGER PRIMARY KEY)");
        }
        builder.finalize(id);
    }
    require(packedDatabases(path).size()==1,"valid producer directory");
    std::ifstream in(path,std::ios::binary);
    std::vector<uint8_t> original(std::istreambuf_iterator<char>(in),{});
    const auto u64=[&](size_t at) {uint64_t v=0;for(size_t i=0;i<8;++i)v|=uint64_t(original[at+i])<<(8*i);return v;};
    const auto offset=u64(16), length=u64(24);
    const auto directory=Json::parse(original.begin()+offset,original.begin()+offset+length);
    arrayBoundary(directory,"/databases",[&](const std::string& text) {
        auto bytes=original; bytes.resize(offset+text.size());
        std::copy(text.begin(),text.end(),bytes.begin()+offset);
        for(size_t i=0;i<8;++i)bytes[24+i]=uint8_t(uint64_t(text.size())>>(8*i));
        SHA256(reinterpret_cast<const unsigned char*>(text.data()),text.size(),bytes.data()+32);
        const auto changed=root/"changed.vcobj";
        {std::ofstream out(changed,std::ios::binary);out.write(reinterpret_cast<const char*>(bytes.data()),bytes.size());}
        packedDatabases(changed);
    });
}
}

int main() try
{
    TemporaryDirectory dir;
    persistedAndTopologyBoundaries(dir.path);
    packedDirectoryBoundary(dir.path);
#ifdef VC_TEST_NATIVE_FORMATS
    nativeSurfaceExport(dir.path);
    inpaintSupportExport(dir.path);
#endif
    for (auto history : {HistoryMode::Off, HistoryMode::On}) {
        OpenOptions options; options.author = "test"; options.history = history;
        auto store = ObjectStore::create(dir.path / (history == HistoryMode::On ? "on.vcobj" : "off.vcobj"), options);
        const auto status = [&] { auto txn = store.read(); return store.status(txn); }();
        wireBoundaries(status);
        commandBoundaries(store, status);
        {
            auto write = store.write();
            const auto a = util::newUuid(), b = util::newUuid();
            ObjectRecord object; object.kind = "fiber"; object.fiber.emplace();
            object.uuid = a; store.upsertObject(write, object);
            object.uuid = b; store.upsertObject(write, object);
            const auto geometry = vc::geometry::encode(vc::geometry::Fiber{{}, {{0,0,0},{1,0,0}}, {}});
            store.putGeometry(write, a, geometry); store.putGeometry(write, b, geometry);
            EdgeRecord edge; edge.kind = "perpendicular"; edge.aUuid = a; edge.bUuid = b;
            edge.aAnchor.wholeGeometry = edge.bAnchor.wholeGeometry = true;
            store.addEdge(write, edge); write.commit();
            auto read = store.read();
            const std::vector<ObjectVersion> refs{store.currentObjectRevision(read,a)->reference(),store.currentObjectRevision(read,b)->reference()};
            const auto relationships = store.relationshipsAt(read,refs);
            require(relationships.size()==1,"relationship fixture");
            const auto encoded = Json::parse(relationshipQueryResultToJson(store.status(read), relationships));
            relationshipQueryResultFromJson(encoded.dump(),nullptr);
            for (const auto* field : {"a_revision","b_revision"}) {
                auto malformed = encoded;
                malformed["relationships"][0]["relationship"][field] = "[\"obsolete\"]";
                mustFail([&] { relationshipQueryResultFromJson(malformed.dump(),nullptr); });
                malformed["relationships"][0]["relationship"][field] = "not-a-uuid";
                mustFail([&] { relationshipQueryResultFromJson(malformed.dump(),nullptr); });
                SelectedInputs inputs; inputs.relationships = relationships;
                auto selected = Json::parse(selectedInputsToJson(store.status(read),inputs));
                selected["inputs"]["relationships"][0]["relationship"][field] = "[\"obsolete\"]";
                mustFail([&] { selectedInputsFromJson(selected.dump()); });
            }
        }
        {
            auto write = store.write(); auto* db=ObjectStoreImplAccess::conn(write);
            for (const auto& bad : std::vector<Json>{Json::object(),nullptr,""}) {
                detail::MetadataSnapshot snapshot(db);
                snapshot.put(0,Json{{"annotation_chunks",bad},{"byte_length",0}});
                const auto root=snapshot.save();
                rejectsArray([&] { detail::metadataPayloads(db,root,[](const auto&){}); });
            }
            ExtensionTable table; table.name="ext_test_json"; table.extension="test.json";
            table.versioned=true; table.keySpace="objects";
            table.columns={{"owner",ExtensionType::Blob},{"value",ExtensionType::Integer}};
            table.primaryKey={"owner"};
            store.createExtensionTable(write,table);
            ObjectRecord owner; owner.kind="note"; owner.uuid=util::newUuid();
            store.upsertObject(write,owner);
            const std::vector<ExtensionRow> rows{{extensionUuid(owner.uuid),int64_t(1)}};
            store.replaceExtensionRows(write,table.name,owner.uuid,rows);
            const auto meta=Json::parse(store.objectByUuid(write,owner.uuid)->meta);
            for (const auto& bad : std::vector<Json>{Json::object(),nullptr,""}) {
                auto broken=meta; broken[detail::extensionManifestKey][table.name]["chunks"]=bad;
                rejectsArray([&] { detail::restoreCurrentExtensionRows(db,"objects",owner.uuid,broken.dump()); });
            }
        }
        const auto snapshot = [&] {
            auto read = store.read(); JsonExportOptions options; options.selection.kind = "note";
            return Json::parse(store.exportJson(read,options));
        }();
        for (const auto* path : {"/objects", "/edges"})
            arrayBoundary(snapshot, path, [&](const auto& text) {
                auto txn = store.write(); store.importJson(txn, text); txn.commit();
            });
    }
    return 0;
}
catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
