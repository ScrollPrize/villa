// vc_object_sync (objects/ObjectSync.hpp): keeping a destination store's
// fibres and their relationships equal to a source store's.
#include "TestSupport.hpp"
#include "StoreTestSupport.hpp"
#include "vc_object_store/objects/ObjectCollection.hpp"
#include "vc_object_store/objects/ObjectSync.hpp"
#include "vc_object_store/objects/Artifacts.hpp"
#include "vc_object_store/objects/Extensions.hpp"
#include "vc_object_store/objects/GeometryEdits.hpp"
#include "vc_object_store/geometry/Geometry.hpp"
#ifdef VC_TEST_NATIVE_EXPORT
#include "vc_object_store/objects/GeometryExport.hpp"
#include "vc_object_store/objects/GeometryIngest.hpp"
#endif
#include <nlohmann/json.hpp>
#include <fstream>
#include <iostream>

using namespace vc::objects;
using Json = nlohmann::json;

namespace {
OpenOptions options(HistoryMode history = HistoryMode::On)
{
    OpenOptions o;
    o.author = "sync-test";
    o.history = history;
    o.spatialIndex = false;
    return o;
}
ObjectStore create(const std::filesystem::path& path, HistoryMode history = HistoryMode::On)
{
    { auto store = ObjectStore::create(path, options(history)); }
    return ObjectStore::open(path, options(history));
}
GeometryData fiberGeometry(double offset, std::vector<vc::geometry::PointId> ids = {1, 2, 3})
{
    vc::geometry::Fiber fiber;
    for (size_t i = 0; i < ids.size(); ++i) fiber.controlPoints.push_back({offset + 10.0 * double(i), offset, 5});
    fiber.controlPointIds = ids;
    return vc::geometry::encode(fiber);
}
void addFiber(ObjectStore& store, const std::string& uuid, double offset, const std::string& name = "fibre",
              const std::string& approval = "pending", const std::string& attributes = "{}")
{
    auto txn = store.write();
    ObjectRecord record;
    record.uuid = uuid;
    record.kind = "fiber";
    record.name = name;
    record.fiber.emplace();
    record.fiber->family = "H";
    record.fiber->controlPointCount = 3;
    record.meta = R"({"source":{"control_points_attributes":[{"label":"a"},{},{"label":"c"}]},"note":"x"})";
    store.upsertObject(txn, record);
    auto geometry = fiberGeometry(offset);
    geometry.attributes = attributes;
    store.putGeometry(txn, uuid, geometry);
    if (approval != "pending") store.setApproval(txn, uuid, approval);
    txn.commit();
}
std::string addLink(ObjectStore& store, const std::string& a, const std::string& b, const std::string& meta = "{}",
                    const std::string& approval = "approved", const std::string& uuid = {})
{
    auto txn = store.write();
    EdgeRecord edge;
    edge.uuid = uuid;
    edge.kind = "fiber_branch";
    edge.aUuid = a;
    edge.bUuid = b;
    edge.aAnchor.points = {{"control_point_ids", {1}}};
    edge.bAnchor.points = {{"control_point_ids", {3}}};
    edge.aAnchor.direction = std::array<double, 3>{1, 0, 0};
    edge.bAnchor.direction = std::array<double, 3>{1, 0, 0};
    edge.meta = meta;
    const auto id = store.addEdge(txn, edge);
    if (approval != "pending") store.setApproval(txn, id, approval);
    txn.commit();
    return id;
}
void rename(ObjectStore& store, const std::string& uuid, const std::string& name)
{
    auto txn = store.write();
    auto record = *store.objectByUuid(txn, uuid);
    record.name = name;
    store.upsertObject(txn, record);
    txn.commit();
}
// Moves a fibre's points without touching its point IDs; links follow `decision`.
void move(ObjectStore& store, const std::string& uuid, double offset, const std::string& decision = "retain")
{
    auto txn = store.write();
    const auto head = store.currentGeometry(txn, uuid)->uuid;
    updateGeometryArrays(store, txn, uuid, fiberGeometry(offset), head, {}, [&](const std::vector<EdgeRecord>& edges) {
        std::vector<GeometryEdgeEdit> edits;
        for (const auto& edge : edges) {
            GeometryEdgeEdit edit;
            edit.edgeUuid = edge.uuid;
            edit.action = decision;
            edit.expectedVersion = edge.version.value_or(0);
            edit.aRevision = store.currentGeometry(txn, edge.aUuid)->uuid;
            edit.bRevision = store.currentGeometry(txn, edge.bUuid)->uuid;
            edits.push_back(edit);
        }
        return edits;
    });
    txn.commit();
}
// Retires `uuid` in a write expecting it and its neighbours.
void retire(ObjectStore& store, const std::string& uuid)
{
    VersionSelection expected;
    {
        auto txn = store.read();
        const LocalStoreReader reader(store, txn);
        expected[uuid] = store.currentVersion(txn, uuid);
        EdgeSelection selection;
        selection.endpointUuids = std::vector<std::string>{uuid};
        for (const auto& edge : reader.selectEdges(selection))
            for (const auto& end : {edge.aUuid, edge.bUuid}) expected[end] = store.currentVersion(txn, end);
    }
    storeAct(store, expected, [&](auto& db, auto& txn) { db.retireObject(txn, uuid); });
}
std::optional<ObjectRecord> object(ObjectStore& store, const std::string& uuid)
{
    auto txn = store.read();
    return store.objectByUuid(txn, uuid);
}
std::optional<EdgeRecord> edge(ObjectStore& store, const std::string& uuid)
{
    auto txn = store.read();
    return store.edgeByUuid(txn, uuid);
}
GeometryData geometry(ObjectStore& store, const std::string& uuid)
{
    auto txn = store.read();
    return store.readGeometryData(txn, store.currentGeometry(txn, uuid)->uuid, UINT64_MAX);
}
int64_t commits(const std::filesystem::path& path)
{
    auto store = ObjectStore::open(path, options());
    auto txn = store.read();
    return LocalStoreReader(store, txn).status().commitSequence;
}
int64_t count(const ObjectSyncReport& report, const std::string& key)
{
    const auto found = report.counts.find(key);
    return found == report.counts.end() ? 0 : found->second;
}
bool reported(const ObjectSyncReport& report, const std::string& action, const std::string& uuid)
{
    return std::any_of(report.entries.begin(), report.entries.end(),
                       [&](const auto& e) { return e.action == action && e.uuid == uuid; });
}
void print(const ObjectSyncReport& report)
{
    for (const auto& e : report.entries) std::cerr << "  " << e.action << ' ' << e.kind << ' ' << e.uuid << ' ' << e.detail << '\n';
}
bool idle(const ObjectSyncReport& report)
{
    return std::all_of(report.entries.begin(), report.entries.end(), [](const auto& e) {
        return e.action == "unchanged" || e.action == "link-unchanged";
    });
}
ObjectSyncOptions fibres(std::vector<std::string> addTags = {})
{
    ObjectSyncOptions o;
    o.kinds = {"fiber"};
    o.addTags = std::move(addTags);
    return o;
}
Json metaObject(const std::string& text) { auto j = Json::parse(text); return j.is_object() ? j : Json::object(); }
bool sameGeometry(const GeometryData& a, const GeometryData& b)
{
    if (a.arrays.size() != b.arrays.size()) return false;
    for (const auto& array : a.arrays) {
        const auto other = std::find_if(b.arrays.begin(), b.arrays.end(), [&](const auto& x) { return x.name == array.name; });
        if (other == b.arrays.end() || other->bytes != array.bytes || other->shape != array.shape) return false;
    }
    return true;
}

void createUpdateAndRelink(HistoryMode history)
{
    TemporaryDirectory dir;
    const auto sourcePath = dir.path / "source.vcobj", destinationPath = dir.path / "destination.vcobj";
    auto source = create(sourcePath);
    { auto destination = create(destinationPath, history); }
    const auto a = util::newUuid(), b = util::newUuid(), c = util::newUuid();
    addFiber(source, a, 0, "a", "approved");
    addFiber(source, b, 100, "b");
    addFiber(source, c, 200, "c");
    const auto ab = addLink(source, a, b);
    const auto detectorInSource = addLink(source, b, c, R"({"detector":{"name":"test","version":1}})", "pending");

    auto report = syncObjects(sourcePath, destinationPath, "syncer", fibres({"manual-fibre"}));
    print(report);
    require(report.clean(), "first sync is clean");
    require(count(report, "fiber create") == 3, "three fibres created");
    require(count(report, "fiber_branch link-add") == 1, "the hand link is added");
    {
        auto destination = ObjectStore::open(destinationPath, options(history));
        const auto record = *object(destination, a);
        require(record.approvalState == "approved", "object approval copied");
        require(std::find(record.tags.begin(), record.tags.end(), "manual-fibre") != record.tags.end(), "tag added");
        const auto meta = Json::parse(record.meta);
        require(meta.contains("synced_from") && meta.at("note") == "x", "marker and metadata");
        require(!meta.contains("source") || !meta.at("source").contains("control_points_attributes"), "annotations live in geometry");
        require(sameGeometry(geometry(destination, a), geometry(source, a)), "geometry and point IDs equal");
        auto txn = destination.read();
        const auto annotations = destination.geometryPointAnnotations(txn, destination.currentGeometry(txn, a)->uuid, "control_points");
        require(annotations.at(0).at("label") == "a" && annotations.at(2).at("label") == "c", "annotations copied");
        const auto link = destination.edgeByUuid(txn, ab);
        require(link && link->approvalState == "approved" && Json::parse(link->meta).contains("synced_from"), "link copied");
        require(!destination.edgeByUuid(txn, detectorInSource), "detector links are not synced");
    }
    report = syncObjects(sourcePath, destinationPath, "syncer", fibres({"manual-fibre"}));
    print(report);
    require(report.clean() && idle(report), "second sync changes nothing");

    // The source changes a's name and b's points; the destination gained a pending
    // detector link on a (removed and left to the next link refresh).
    rename(source, a, "a2");
    {
        auto txn = source.write();
        source.setApproval(txn, a, "approved"); // a content change reset it
        txn.commit();
    }
    move(source, b, 150);
    std::string detector;
    {
        auto destination = ObjectStore::open(destinationPath, options(history));
        detector = addLink(destination, a, c, R"({"detector":{"name":"test","version":1}})", "pending");
    }
    report = syncObjects(sourcePath, destinationPath, "syncer", fibres({"manual-fibre"}));
    print(report);
    require(report.clean(), "update sync is clean");
    require(count(report, "fiber update") == 2, "a and b updated");
    {
        auto destination = ObjectStore::open(destinationPath, options(history));
        require(object(destination, a)->name == "a2", "name updated");
        require(object(destination, a)->approvalState == "approved", "approval kept after update");
        require(sameGeometry(geometry(destination, b), geometry(source, b)), "points updated");
        require(!edge(destination, detector), "pending detector link removed");
        const auto link = edge(destination, ab);
        require(link && link->approvalState == edge(source, ab)->approvalState, "source link re-added with its approval");
        require(Json::parse(link->aAnchor == edge(source, ab)->aAnchor ? "true" : "false").get<bool>(), "anchors copied");
    }
    report = syncObjects(sourcePath, destinationPath, "syncer", fibres({"manual-fibre"}));
    require(report.clean() && idle(report), "converged");
}

void refusals()
{
    TemporaryDirectory dir;
    const auto sourcePath = dir.path / "source.vcobj", destinationPath = dir.path / "destination.vcobj";
    auto source = create(sourcePath);
    { auto destination = create(destinationPath); }
    const auto a = util::newUuid(), b = util::newUuid(), c = util::newUuid(), d = util::newUuid(), e = util::newUuid();
    addFiber(source, a, 0);
    addFiber(source, b, 100);
    addFiber(source, c, 200);
    addFiber(source, d, 300);
    addFiber(source, e, 400);
    require(syncObjects(sourcePath, destinationPath, "syncer", fibres()).clean(), "initial sync");
    std::string hand, approvedDetector, rejectedDetector;
    {
        auto destination = ObjectStore::open(destinationPath, options());
        hand = addLink(destination, a, b, "{}", "approved");
        approvedDetector = addLink(destination, c, e, R"({"detector":{"name":"t","version":1}})", "approved");
        rejectedDetector = addLink(destination, d, e, R"({"detector":{"name":"t","version":1}})", "rejected");
    }
    rename(source, a, "changed");
    rename(source, c, "changed");
    rename(source, d, "changed");
    auto report = syncObjects(sourcePath, destinationPath, "syncer", fibres());
    print(report);
    require(!report.clean(), "refusals make the run unclean");
    require(reported(report, "refused", a), "hand-made link protects a");
    require(reported(report, "refused", c) && reported(report, "refused", d), "reviewed detector links protect c and d");
    {
        auto destination = ObjectStore::open(destinationPath, options());
        require(edge(destination, hand) && edge(destination, approvedDetector), "protected links untouched");
        require(edge(destination, rejectedDetector)->approvalState == "rejected", "rejected link still rejected");
        require(object(destination, a)->name != "changed", "refused object unchanged");
    }

    // Retirement: only for objects synced from this source that it retired or deleted.
    retire(source, b);
    report = syncObjects(sourcePath, destinationPath, "syncer", fibres());
    print(report);
    require(reported(report, "refused", b), "retiring b would lose the hand link");
    {
        auto destination = ObjectStore::open(destinationPath, options());
        auto txn = destination.write();
        destination.removeEdge(txn, hand);
        txn.commit();
    }
    report = syncObjects(sourcePath, destinationPath, "syncer", fibres());
    require(reported(report, "retire", b), "b retired once nothing would be lost");
    {
        auto destination = ObjectStore::open(destinationPath, options());
        require(object(destination, b)->retired, "b is retired");
    }
    // A tag filter never retires.
    ObjectSyncOptions tagged = fibres();
    tagged.sourceTag = "nothing-has-this";
    report = syncObjects(sourcePath, destinationPath, "syncer", tagged);
    require(count(report, "fiber retire") == 0, "the tag filter retires nothing");

    // Restore: a synced object retired in the destination comes back.
    {
        auto destination = ObjectStore::open(destinationPath, options());
        retire(destination, e);
    }
    report = syncObjects(sourcePath, destinationPath, "syncer", fibres());
    print(report);
    require(reported(report, "restore", e), "e restored");
    {
        auto destination = ObjectStore::open(destinationPath, options());
        require(!object(destination, e)->retired, "e is live again");
    }
}

void layoutAndDivergence()
{
    TemporaryDirectory dir;
    const auto sourcePath = dir.path / "source.vcobj", destinationPath = dir.path / "destination.vcobj";
    auto source = create(sourcePath);
    auto destination = create(destinationPath);
    const auto a = util::newUuid(), b = util::newUuid(), c = util::newUuid();
    // Same UUID and bytes, different geometry attributes: refused, never adopted.
    addFiber(source, a, 0, "a", "pending", R"({"scale":2})");
    addFiber(destination, a, 0, "a");
    // Same UUID, the destination deleted a point ID the source still has.
    addFiber(source, b, 100, "b");
    addFiber(destination, b, 100, "b");
    {
        VersionSelection expected;
        { auto txn = destination.read(); expected[b] = destination.currentVersion(txn, b); }
        storeAct(destination, expected, [&](auto& db, auto& txn) {
            updateGeometryArrays(db, txn, b, fiberGeometry(100, {1, 2}), db.currentGeometry(txn, b)->uuid);
        });
    }
    addFiber(source, c, 200, "c");
    const auto before = [&] { auto txn = destination.read(); return LocalStoreReader(destination, txn).status().commitSequence; }();
    ObjectSyncOptions dry = fibres();
    dry.dryRun = true;
    auto report = syncObjects(sourcePath, destinationPath, "syncer", dry);
    require(count(report, "fiber create") == 1, "dry run plans the create");
    require([&] { auto txn = destination.read(); return LocalStoreReader(destination, txn).status().commitSequence; }() == before,
            "dry run writes nothing");
    report = syncObjects(sourcePath, destinationPath, "syncer", fibres());
    print(report);
    require(reported(report, "refused", a), "different attributes refused");
    require(reported(report, "failed", b), "deleted point ID cannot be restored");
    require(reported(report, "create", c), "the others proceed");
    require(object(destination, c).has_value(), "c created");
}

void unusableStores()
{
    TemporaryDirectory dir;
    const auto sourcePath = dir.path / "source.vcobj", basePath = dir.path / "base.vcobj", overlayPath = dir.path / "overlay.vcobj";
    { auto source = create(sourcePath); }
    { auto base = create(basePath); addFiber(base, util::newUuid(), 0); }
    { auto overlay = ObjectCollection::create(overlayPath, {basePath}, options()); }
    mustFail([&] { syncObjects(sourcePath, overlayPath, "syncer", fibres()); });
    mustFail([&] { syncObjects(overlayPath, sourcePath, "syncer", fibres()); });
    mustFail([&] { syncObjects(sourcePath, sourcePath, "syncer", fibres()); });
    mustFail([&] { syncObjects("http://127.0.0.1:1", sourcePath, "syncer", fibres()); });
    mustFail([&] { syncObjects(sourcePath, "https://127.0.0.1:1", "syncer", fibres()); });
    auto surfaces = fibres();
    surfaces.kinds = {"surface"};
    mustFail([&] { syncObjects(sourcePath, basePath, "syncer", surfaces); });
    require(syncObjects(sourcePath, basePath, "syncer", fibres()).clean(), "standalone stores sync");
}

VersionSelection heads(ObjectStore& store, const std::vector<std::string>& uuids)
{
    VersionSelection expected;
    auto txn = store.read();
    for (const auto& uuid : uuids) expected[uuid] = store.currentVersion(txn, uuid);
    return expected;
}

void relationshipCases()
{
    TemporaryDirectory dir;
    const auto sourcePath = dir.path / "source.vcobj", destinationPath = dir.path / "destination.vcobj";
    auto source = create(sourcePath);
    { auto destination = create(destinationPath); }
    const auto a = util::newUuid(), b = util::newUuid(), c = util::newUuid(), d = util::newUuid();
    addFiber(source, a, 0, "a");
    addFiber(source, b, 100, "b");
    addFiber(source, c, 200, "c");
    addFiber(source, d, 300, "d");
    const auto ab = addLink(source, a, b);
    const auto ac = addLink(source, a, c);
    // Batches of one: consecutive transactions share endpoint a.
    auto ones = fibres();
    ones.batch = 1;
    auto report = syncObjects(sourcePath, destinationPath, "syncer", ones);
    print(report);
    require(report.clean() && count(report, "fiber_branch link-add") == 2, "links sharing an endpoint, one per batch");
    require(idle(syncObjects(sourcePath, destinationPath, "syncer", ones)), "converged after batches of one");

    // A tag filter matching nothing removes no synced link.
    auto tagged = fibres();
    tagged.sourceTag = "nothing-has-this";
    report = syncObjects(sourcePath, destinationPath, "syncer", tagged);
    require(count(report, "fiber_branch link-remove") == 0, "tag filter removes no link");
    {
        auto destination = ObjectStore::open(destinationPath, options());
        require(edge(destination, ab) && edge(destination, ac), "links kept under a tag filter");
    }

    // The source removes a link: the synced copy goes.
    {
        const auto expected = heads(source, {a, c});
        storeAct(source, expected, [&](auto& db, auto& txn) { db.removeEdge(txn, ac); });
    }
    report = syncObjects(sourcePath, destinationPath, "syncer", fibres());
    print(report);
    require(reported(report, "link-remove", ac), "removed link removed");
    {
        auto destination = ObjectStore::open(destinationPath, options());
        require(!edge(destination, ac), "removed in the destination");
    }

    // The same UUID joins other objects in the destination: refused, untouched.
    const auto conflict = util::newUuid();
    {
        auto destination = ObjectStore::open(destinationPath, options());
        addLink(destination, a, d, "{}", "approved", conflict);
    }
    addLink(source, b, c, "{}", "approved", conflict);
    report = syncObjects(sourcePath, destinationPath, "syncer", fibres());
    print(report);
    require(reported(report, "refused", conflict), "conflicting relationship refused");
    {
        auto destination = ObjectStore::open(destinationPath, options());
        const auto kept = edge(destination, conflict);
        require(kept &&
                    ((kept->aUuid == a && kept->bUuid == d) || (kept->aUuid == d && kept->bUuid == a)),
                "conflicting relationship untouched");
    }

    // A reviewed automatic link in the destination with the UUID of a source link:
    // never replaced, and it protects its objects.
    const auto reviewed = util::newUuid();
    {
        auto destination = ObjectStore::open(destinationPath, options());
        addLink(destination, b, d, R"({"detector":{"name":"t","version":1}})", "rejected", reviewed);
    }
    addLink(source, b, d, "{}", "approved", reviewed);
    rename(source, d, "d2");
    report = syncObjects(sourcePath, destinationPath, "syncer", fibres());
    print(report);
    require(!reported(report, "link-readd", reviewed) && !reported(report, "link-add", reviewed),
            "reviewed automatic relationship not replaced");
    require(reported(report, "refused", d), "it protects its object");
    {
        auto destination = ObjectStore::open(destinationPath, options());
        require(edge(destination, reviewed)->approvalState == "rejected", "the review stands");
    }
}

void linkedFailure()
{
    TemporaryDirectory dir;
    const auto sourcePath = dir.path / "source.vcobj", destinationPath = dir.path / "destination.vcobj";
    auto source = create(sourcePath);
    { auto destination = create(destinationPath); }
    const auto a = util::newUuid(), b = util::newUuid();
    addFiber(source, a, 0, "a");
    addFiber(source, b, 100, "b");
    const auto ab = addLink(source, a, b);
    require(syncObjects(sourcePath, destinationPath, "syncer", fibres()).clean(), "initial sync");
    {
        // The destination drops b's middle point; the link stays (it names points 1 and 3).
        auto destination = ObjectStore::open(destinationPath, options());
        storeAct(destination, heads(destination, {a, b}), [&](auto& db, auto& txn) {
            const auto edgeRecord = *db.edgeByUuid(txn, ab);
            updateGeometryArrays(db, txn, b, fiberGeometry(100, {1, 3}), db.currentGeometry(txn, b)->uuid, {},
                [&](const std::vector<EdgeRecord>& edges) {
                    std::vector<GeometryEdgeEdit> edits;
                    for (const auto& e : edges) {
                        GeometryEdgeEdit edit;
                        edit.edgeUuid = e.uuid;
                        edit.action = "retain";
                        edit.expectedVersion = e.version.value_or(0);
                        edit.aRevision = db.currentGeometry(txn, e.aUuid)->uuid;
                        edit.bRevision = db.currentGeometry(txn, e.bUuid)->uuid;
                        edits.push_back(edit);
                    }
                    return edits;
                });
            (void)edgeRecord;
        });
    }
    rename(source, a, "a2");
    rename(source, b, "b2");
    const auto report = syncObjects(sourcePath, destinationPath, "syncer", fibres());
    print(report);
    require(reported(report, "failed", a) && reported(report, "failed", b), "linked updates fail together");
    auto destination = ObjectStore::open(destinationPath, options());
    require(edge(destination, ab).has_value(), "their link is not lost");
    require(object(destination, a)->name == "a", "a unchanged");
}

void approvalAndConcurrency()
{
    TemporaryDirectory dir;
    const auto sourcePath = dir.path / "source.vcobj", destinationPath = dir.path / "destination.vcobj";
    auto source = create(sourcePath);
    { auto destination = create(destinationPath); }
    const auto a = util::newUuid(), b = util::newUuid();
    addFiber(source, a, 0, "a");
    addFiber(source, b, 100, "b");
    require(syncObjects(sourcePath, destinationPath, "syncer", fibres()).clean(), "initial sync");
    {
        auto destination = ObjectStore::open(destinationPath, options());
        auto txn = destination.write();
        destination.setApproval(txn, a, "approved");
        txn.commit();
    }
    auto report = syncObjects(sourcePath, destinationPath, "syncer", fibres());
    require(reported(report, "update", a), "a destination-only approval is an update");
    {
        auto destination = ObjectStore::open(destinationPath, options());
        require(object(destination, a)->approvalState == "pending", "back to the source's pending");
    }
    require(idle(syncObjects(sourcePath, destinationPath, "syncer", fibres())), "converged");

    // A concurrent edit between planning and writing: that transaction writes nothing.
    rename(source, b, "b2");
    auto racing = fibres();
    bool raced = false;
    racing.beforeWrite = [&] {
        if (raced) return;
        raced = true;
        auto destination = ObjectStore::open(destinationPath, options());
        rename(destination, b, "someone else");
    };
    report = syncObjects(sourcePath, destinationPath, "syncer", racing);
    print(report);
    require(raced && reported(report, "failed", b), "the concurrent edit conflicts");
    {
        auto destination = ObjectStore::open(destinationPath, options());
        require(object(destination, b)->name == "someone else", "nothing written over it");
    }
    report = syncObjects(sourcePath, destinationPath, "syncer", fibres());
    require(report.clean() && reported(report, "update", b), "the next run converges");
}

void pointCollectionsAndDeletion()
{
    TemporaryDirectory dir;
    const auto sourcePath = dir.path / "source.vcobj", destinationPath = dir.path / "destination.vcobj";
    auto source = create(sourcePath, HistoryMode::Off);
    { auto destination = create(destinationPath); }
    const auto p = util::newUuid(), f = util::newUuid();
    {
        auto txn = source.write();
        ObjectRecord record;
        record.uuid = p;
        record.kind = "point_collection";
        record.name = "points";
        record.meta = R"({"source":{"point_attributes":[{"winding":1},{"winding":2}]}})";
        source.upsertObject(txn, record);
        vc::geometry::PointCollection points;
        points.ids = {7, 9};
        points.points = {{1, 2, 3}, {4, 5, 6}};
        source.putGeometry(txn, p, vc::geometry::encode(points));
        txn.commit();
    }
    addFiber(source, f, 0, "f");
    ObjectSyncOptions both;
    both.kinds = {"fiber", "point_collection"};
    auto report = syncObjects(sourcePath, destinationPath, "syncer", both);
    require(report.clean() && count(report, "point_collection create") == 1, "point collection created");
    {
        auto destination = ObjectStore::open(destinationPath, options());
        require(sameGeometry(geometry(destination, p), geometry(source, p)), "points and IDs equal");
        auto txn = destination.read();
        const auto annotations = destination.geometryPointAnnotations(txn, destination.currentGeometry(txn, p)->uuid, "points");
        require(annotations.at(1).at("winding") == 2, "point annotations copied");
    }
    {
        storeAct(source, heads(source, {p}), [&](auto& db, auto& txn) {
            vc::geometry::PointCollection points;
            points.ids = {7, 9};
            points.points = {{1, 2, 3}, {4, 5, 60}};
            updateGeometryArrays(db, txn, p, vc::geometry::encode(points), db.currentGeometry(txn, p)->uuid);
        });
    }
    report = syncObjects(sourcePath, destinationPath, "syncer", both);
    require(report.clean() && reported(report, "update", p), "point collection updated");
    require(idle(syncObjects(sourcePath, destinationPath, "syncer", both)), "converged");
    // Deleted in the source (history off keeps no geometry to block it): retired.
    storeAct(source, heads(source, {f}), [&](auto& db, auto& txn) { db.deleteObject(txn, f); });
    report = syncObjects(sourcePath, destinationPath, "syncer", both);
    print(report);
    require(reported(report, "retire", f), "deleted in the source: retired");
    auto destination = ObjectStore::open(destinationPath, options());
    require(object(destination, f)->retired, "retired, not deleted");
}

// Round-2 regressions: failed relinking, owned conflicts, restore then refuse.
void relinkAndConflicts()
{
    TemporaryDirectory dir;
    const auto sourcePath = dir.path / "source.vcobj", destinationPath = dir.path / "destination.vcobj";
    auto source = create(sourcePath);
    { auto destination = create(destinationPath); }
    const auto a = util::newUuid(), b = util::newUuid(), c = util::newUuid(), d = util::newUuid();
    addFiber(source, a, 0, "a");
    addFiber(source, b, 100, "b");
    addFiber(source, c, 200, "c");
    addFiber(source, d, 300, "d");
    const auto ab = addLink(source, a, b);
    const auto cd = addLink(source, c, d);
    require(syncObjects(sourcePath, destinationPath, "syncer", fibres()).clean(), "initial sync");

    // A concurrent edit of the linked object as the update is written: the update
    // and its relinking are one transaction, so nothing is written and the link stays.
    rename(source, a, "a2");
    auto racing = fibres();
    bool raced = false;
    racing.beforeWrite = [&] {
        if (raced) return;
        raced = true;
        auto destination = ObjectStore::open(destinationPath, options());
        rename(destination, b, "b by hand");
    };
    auto report = syncObjects(sourcePath, destinationPath, "syncer", racing);
    print(report);
    require(raced && reported(report, "failed", a), "the update conflicts");
    {
        auto destination = ObjectStore::open(destinationPath, options());
        require(edge(destination, ab).has_value(), "the link is not lost");
        require(object(destination, a)->name == "a", "a unchanged");
    }
    // A successful update keeps the link in place (same transaction).
    rename(source, b, "b by hand");
    report = syncObjects(sourcePath, destinationPath, "syncer", fibres());
    print(report);
    require(report.clean() && reported(report, "update", a) && reported(report, "link-unchanged", ab),
            "update relinks in its own transaction");

    // The source reuses an owned link's UUID for other endpoints: a conflict, so
    // the update that would remove the destination's link is refused.
    {
        auto txn = source.write();
        source.removeEdge(txn, cd);
        txn.commit();
    }
    addLink(source, c, a, "{}", "approved", cd);
    rename(source, c, "c2");
    report = syncObjects(sourcePath, destinationPath, "syncer", fibres());
    print(report);
    require(reported(report, "refused", c) && reported(report, "refused", cd), "owned conflict refused");
    {
        auto destination = ObjectStore::open(destinationPath, options());
        const auto kept = edge(destination, cd);
        require(kept && ((kept->aUuid == c && kept->bUuid == d) || (kept->aUuid == d && kept->bUuid == c)),
                "the destination's link stays as it was");
    }
}

void restoreThenRefuse()
{
    TemporaryDirectory dir;
    const auto sourcePath = dir.path / "source.vcobj", destinationPath = dir.path / "destination.vcobj";
    auto source = create(sourcePath);
    auto destination = create(destinationPath);
    const auto a = util::newUuid();
    addFiber(source, a, 0, "a");
    const auto sourceStore = [&] { auto txn = source.read(); return LocalStoreReader(source, txn).status().storeUuid; }();
    // A copy the sync owns, with another geometry layout, retired in the destination.
    addFiber(destination, a, 0, "a", "pending", R"({"scale":2})");
    {
        auto txn = destination.write();
        auto record = *destination.objectByUuid(txn, a);
        auto meta = Json::parse(record.meta);
        meta["synced_from"] = {{"source", {{"store_uuid", sourceStore}, {"generation", "g"}}}, {"record", Json::object()}};
        record.meta = meta.dump();
        destination.upsertObject(txn, record);
        txn.commit();
    }
    retire(destination, a);
    const auto report = syncObjects(sourcePath, destinationPath, "syncer", fibres());
    print(report);
    require(reported(report, "restore", a) && reported(report, "refused", a), "restored, then refused");
    require(!report.clean(), "the run is not clean");
}

void relationshipStates()
{
    TemporaryDirectory dir;
    const auto sourcePath = dir.path / "source.vcobj", destinationPath = dir.path / "destination.vcobj";
    auto source = create(sourcePath);
    { auto destination = create(destinationPath); }
    const auto a = util::newUuid(), b = util::newUuid(), c = util::newUuid();
    addFiber(source, a, 0, "a");
    addFiber(source, b, 100, "b");
    addFiber(source, c, 200, "c");
    const auto ab = addLink(source, a, b);
    const auto bc = addLink(source, b, c);
    require(syncObjects(sourcePath, destinationPath, "syncer", fibres()).clean(), "initial sync");

    // Content and approval changes of a link: re-added with the source's.
    {
        auto txn = source.write();
        auto record = *source.edgeByUuid(txn, ab);
        record.meta = R"({"note":"changed"})";
        source.updateEdge(txn, record);
        txn.commit();
    }
    {
        auto txn = source.write();
        source.setApproval(txn, bc, "rejected");
        txn.commit();
    }
    auto report = syncObjects(sourcePath, destinationPath, "syncer", fibres());
    print(report);
    require(reported(report, "link-readd", ab) && reported(report, "link-readd", bc), "changed links re-added");
    {
        auto destination = ObjectStore::open(destinationPath, options());
        require(metaObject(edge(destination, ab)->meta).value("note", "") == "changed", "content copied");
        require(edge(destination, ab)->approvalState == "pending", "an edited link's reset approval copied");
        require(edge(destination, bc)->approvalState == "rejected", "approval copied");
    }
    require(idle(syncObjects(sourcePath, destinationPath, "syncer", fibres())), "converged");

    // Both stores move c alike, but the destination keeps bc as recorded against
    // c's old place: not applicable there, so re-added.
    move(source, c, 250, "retain");
    {
        auto destination = ObjectStore::open(destinationPath, options());
        move(destination, c, 250, "keep_recorded");
    }
    report = syncObjects(sourcePath, destinationPath, "syncer", fibres());
    print(report);
    require(report.clean() && reported(report, "link-readd", bc), "inapplicable destination link re-added");
    require(idle(syncObjects(sourcePath, destinationPath, "syncer", fibres())), "converged again");

    // Both move a alike, but the source keeps ab as recorded: not applicable to
    // the source's own geometry, so the synced copy is removed.
    {
        auto destination = ObjectStore::open(destinationPath, options());
        move(destination, a, 50, "retain");
    }
    move(source, a, 50, "keep_recorded");
    report = syncObjects(sourcePath, destinationPath, "syncer", fibres());
    print(report);
    require(reported(report, "link-remove", ab), "inapplicable source link removed");
    {
        auto destination = ObjectStore::open(destinationPath, options());
        require(!edge(destination, ab).has_value(), "removed");
    }
}

void detectorsAndRefusals()
{
    TemporaryDirectory dir;
    const auto sourcePath = dir.path / "source.vcobj", destinationPath = dir.path / "destination.vcobj";
    auto source = create(sourcePath);
    { auto destination = create(destinationPath); }
    const auto a = util::newUuid(), b = util::newUuid(), c = util::newUuid(), d = util::newUuid(), e = util::newUuid();
    addFiber(source, a, 0, "a");
    addFiber(source, b, 100, "b");
    addFiber(source, c, 200, "c");
    addFiber(source, d, 300, "d");
    addFiber(source, e, 400, "e");
    const auto f = util::newUuid();
    addFiber(source, f, 600, "f");
    // The source's automatic link and a destination hand link with its UUID.
    const auto automaticInSource = addLink(source, a, b, R"({"detector":{"name":"t","version":1}})", "pending");
    require(syncObjects(sourcePath, destinationPath, "syncer", fibres()).clean(), "initial sync");
    // An approved automatic link in the destination with the UUID of a source hand link.
    const auto approvedHere = util::newUuid();
    {
        auto destination = ObjectStore::open(destinationPath, options());
        addLink(destination, a, b, "{}", "approved", automaticInSource);
        addLink(destination, c, d, R"({"detector":{"name":"t","version":1}})", "approved", approvedHere);
        // A reviewed automatic link on e, which the source then retires.
        addLink(destination, e, d, R"({"detector":{"name":"t","version":1}})", "approved");
    }
    addLink(source, c, d, "{}", "approved", approvedHere);
    rename(source, a, "a2");
    rename(source, c, "c2");
    retire(source, e);
    auto report = syncObjects(sourcePath, destinationPath, "syncer", fibres());
    print(report);
    require(reported(report, "refused", a), "a source automatic link never makes a destination link the source's");
    require(reported(report, "refused", c) && reported(report, "refused", approvedHere),
            "an approved automatic link with the source's UUID is not replaced");
    require(reported(report, "refused", e), "retiring would lose a reviewed automatic link");
    {
        auto destination = ObjectStore::open(destinationPath, options());
        require(edge(destination, automaticInSource).has_value() && edge(destination, approvedHere)->approvalState == "approved",
                "both kept");
        require(!object(destination, e)->retired, "e not retired");
    }

    // Metadata alone: an update.
    {
        auto txn = source.write();
        auto record = *source.objectByUuid(txn, f);
        auto meta = Json::parse(record.meta);
        meta["note"] = "moved to another frame";
        record.meta = meta.dump();
        source.upsertObject(txn, record);
        txn.commit();
    }
    report = syncObjects(sourcePath, destinationPath, "syncer", fibres());
    print(report);
    require(reported(report, "update", f), "metadata change updates");
    {
        auto destination = ObjectStore::open(destinationPath, options());
        require(Json::parse(object(destination, f)->meta).value("note", "") == "moved to another frame", "meta copied");
    }

    // A source object with attached files is refused.
    const auto withFiles = util::newUuid();
    addFiber(source, withFiles, 500, "files");
    {
        const auto file = dir.path / "model.txt";
        std::ofstream(file) << "model";
        const auto hash = source.putArtifact(file);
        auto txn = source.write();
        auto record = *source.objectByUuid(txn, withFiles);
        auto meta = Json::parse(record.meta);
        meta[kArtifactsMetaKey] = Json::parse(artifactManifestJson({{"model.txt", hash, 5}}));
        record.meta = meta.dump();
        source.upsertObject(txn, record);
        txn.commit();
    }
    report = syncObjects(sourcePath, destinationPath, "syncer", fibres());
    require(reported(report, "refused", withFiles), "attached files refused");
    {
        auto destination = ObjectStore::open(destinationPath, options());
        require(!object(destination, withFiles).has_value(), "not created");
    }

    // A source store with registered extensions is refused.
    {
        ExtensionTable table;
        table.name = "ext_sync_test";
        table.extension = "sync.test";
        table.columns = {{"fiber_uuid", ExtensionType::Blob}, {"value", ExtensionType::Real}};
        table.primaryKey = {"fiber_uuid"};
        table.keySpace = "objects";
        auto txn = source.write();
        source.createExtensionTable(txn, table);
        txn.commit();
    }
    bool refused = false;
    try { syncObjects(sourcePath, destinationPath, "syncer", fibres()); }
    catch (const std::runtime_error& error) { refused = std::string(error.what()).find("extensions") != std::string::npos; }
    require(refused, "registered extensions refused");
}

// Round-3 regressions: conflicts that do not apply in the source, excluded
// endpoints, detector copies on both sides, coordinates.
void conflictsAndExclusions()
{
    TemporaryDirectory dir;
    const auto sourcePath = dir.path / "source.vcobj", destinationPath = dir.path / "destination.vcobj";
    auto source = create(sourcePath);
    { auto destination = create(destinationPath); }
    const auto a = util::newUuid(), b = util::newUuid(), c = util::newUuid(), x = util::newUuid();
    addFiber(source, a, 0, "a");
    addFiber(source, b, 100, "b");
    addFiber(source, c, 200, "c");
    const auto ab = addLink(source, a, b);
    require(syncObjects(sourcePath, destinationPath, "syncer", fibres()).clean(), "initial sync");
    // The source reuses ab's UUID for a-c, and that link no longer applies there.
    {
        auto txn = source.write();
        source.removeEdge(txn, ab);
        txn.commit();
    }
    addLink(source, a, c, "{}", "approved", ab);
    move(source, c, 250, "keep_recorded");
    auto report = syncObjects(sourcePath, destinationPath, "syncer", fibres());
    print(report);
    require(reported(report, "refused", ab) && !reported(report, "link-remove", ab), "conflict refused, not removed");
    {
        auto destination = ObjectStore::open(destinationPath, options());
        const auto kept = edge(destination, ab);
        require(kept && ((kept->aUuid == a && kept->bUuid == b) || (kept->aUuid == b && kept->bUuid == a)), "the destination's a-b stays");
    }
    // Same, through the removal pass: the conflicting source link joins objects
    // outside the selection.
    auto only = fibres();
    only.sourceTag = "selected";
    {
        auto txn = source.write();
        for (const auto& uuid : {a, b}) {
            auto record = *source.objectByUuid(txn, uuid);
            record.tags.push_back("selected");
            source.upsertObject(txn, record);
        }
        txn.commit();
    }
    {
        auto txn = source.write();
        source.removeEdge(txn, ab);
        txn.commit();
    }
    addFiber(source, x, 300, "x");
    addLink(source, c, x, "{}", "approved", ab);
    report = syncObjects(sourcePath, destinationPath, "syncer", only);
    print(report);
    require(reported(report, "refused", ab) && !reported(report, "link-remove", ab), "removal-pass conflict refused");
    {
        auto destination = ObjectStore::open(destinationPath, options());
        require(edge(destination, ab).has_value(), "still there");
    }
    // A selected object's link to an excluded one is reported skipped.
    const auto toExcluded = addLink(source, b, x);
    report = syncObjects(sourcePath, destinationPath, "syncer", only);
    print(report);
    const auto skip = std::find_if(report.entries.begin(), report.entries.end(),
                                   [&](const auto& e) { return e.uuid == toExcluded; });
    require(skip != report.entries.end() && skip->action == "skipped" && skip->detail.find("not selected") != std::string::npos,
            "excluded endpoint reported");
}

void detectorCopiesBothSides()
{
    TemporaryDirectory dir;
    const auto sourcePath = dir.path / "source.vcobj", destinationPath = dir.path / "destination.vcobj";
    auto source = create(sourcePath);
    { auto destination = create(destinationPath); }
    const auto a = util::newUuid(), b = util::newUuid(), c = util::newUuid(), d = util::newUuid(), e = util::newUuid(), f = util::newUuid();
    addFiber(source, a, 0, "a");
    addFiber(source, b, 100, "b");
    addFiber(source, c, 200, "c");
    addFiber(source, d, 300, "d");
    addFiber(source, e, 400, "e");
    addFiber(source, f, 500, "f");
    const std::string detector = R"({"detector":{"name":"t","version":1}})";
    // Detector copies with one UUID on both sides, reviewed differently.
    const auto approvedThere = addLink(source, a, b, detector, "approved");
    const auto rejectedThere = addLink(source, c, d, detector, "rejected");
    require(syncObjects(sourcePath, destinationPath, "syncer", fibres()).clean(), "initial sync");
    {
        auto destination = ObjectStore::open(destinationPath, options());
        addLink(destination, a, b, detector, "rejected", approvedThere);
        addLink(destination, c, d, detector, "approved", rejectedThere);
        // A rejected automatic link on e, which the source retires.
        addLink(destination, e, f, detector, "rejected");
    }
    rename(source, a, "a2");
    rename(source, c, "c2");
    retire(source, e);
    const auto report = syncObjects(sourcePath, destinationPath, "syncer", fibres());
    print(report);
    require(reported(report, "refused", a) && reported(report, "refused", c), "reviewed copies protect their objects");
    require(reported(report, "refused", e), "a rejected automatic link blocks the retirement");
    require(!reported(report, "link-add", approvedThere) && !reported(report, "link-readd", approvedThere) &&
                !reported(report, "link-add", rejectedThere) && !reported(report, "link-readd", rejectedThere),
            "detector links are never synced");
    auto destination = ObjectStore::open(destinationPath, options());
    require(edge(destination, approvedThere)->approvalState == "rejected" &&
                edge(destination, rejectedThere)->approvalState == "approved",
            "each review stands");
    require(!object(destination, e)->retired, "e not retired");
}

void coordinatesMove()
{
    TemporaryDirectory dir;
    const auto sourcePath = dir.path / "source.vcobj", destinationPath = dir.path / "destination.vcobj";
    auto source = create(sourcePath);
    { auto destination = create(destinationPath); }
    const auto a = util::newUuid(), b = util::newUuid();
    addFiber(source, a, 0, "a");
    addFiber(source, b, 100, "b");
    const auto ab = addLink(source, a, b);
    require(syncObjects(sourcePath, destinationPath, "syncer", fibres()).clean(), "initial sync");
    // Both linked fibres move, and their metadata names the new frame.
    move(source, a, 1000, "retain");
    move(source, b, 1100, "retain");
    {
        auto txn = source.write();
        for (const auto& uuid : {a, b}) {
            auto record = *source.objectByUuid(txn, uuid);
            auto meta = Json::parse(record.meta);
            meta["source"]["coordinate_base_shape_zyx"] = {2000, 2000, 2000};
            record.meta = meta.dump();
            source.upsertObject(txn, record);
        }
        txn.commit();
    }
    auto report = syncObjects(sourcePath, destinationPath, "syncer", fibres());
    print(report);
    require(report.clean() && reported(report, "update", a) && reported(report, "update", b), "both updated");
    auto destination = ObjectStore::open(destinationPath, options());
    require(sameGeometry(geometry(destination, a), geometry(source, a)) && sameGeometry(geometry(destination, b), geometry(source, b)),
            "new coordinates");
    {
        auto txn = destination.read();
        const LocalStoreReader reader(destination, txn);
        EdgeSelection selection;
        selection.uuids = std::vector<std::string>{ab};
        selection.applicableOnly = true;
        require(reader.selectEdges(selection).size() == 1, "the link applies to the moved geometry");
    }
    require(Json::parse(object(destination, a)->meta)["source"]["coordinate_base_shape_zyx"][0] == 2000, "frame metadata copied");
    require(idle(syncObjects(sourcePath, destinationPath, "syncer", fibres())), "converged");
}

// Only meta.coordinates changes, under links whose anchors depend on it.
void coordinatesMetadata()
{
    TemporaryDirectory dir;
    const auto sourcePath = dir.path / "source.vcobj", destinationPath = dir.path / "destination.vcobj";
    auto source = create(sourcePath);
    { auto destination = create(destinationPath); }
    const auto a = util::newUuid(), b = util::newUuid();
    addFiber(source, a, 0, "a");
    addFiber(source, b, 100, "b");
    auto setCoordinates = [&](double scale) {
        auto txn = source.write();
        for (const auto& uuid : {a, b}) {
            auto record = *source.objectByUuid(txn, uuid);
            auto meta = Json::parse(record.meta);
            meta["coordinates"] = {{"volume_uuid", "20260411134726"}, {"scale_factor", scale}};
            record.meta = meta.dump();
            source.upsertObject(txn, record);
        }
        txn.commit();
    };
    auto link = [&](const std::string& uuid) {
        auto txn = source.write();
        EdgeRecord edge;
        edge.uuid = uuid;
        edge.kind = "fiber_branch";
        edge.aUuid = a;
        edge.bUuid = b;
        edge.aAnchor.points = {{"control_point_ids", {1}}};
        edge.bAnchor.points = {{"control_point_ids", {3}}};
        edge.aAnchor.direction = std::array<double, 3>{1, 0, 0};
        edge.bAnchor.direction = std::array<double, 3>{1, 0, 0};
        edge.aAnchor.metadataKeys = {"coordinates"};
        edge.bAnchor.metadataKeys = {"coordinates"};
        const auto id = source.addEdge(txn, edge);
        source.setApproval(txn, id, "approved");
        txn.commit();
        return id;
    };
    setCoordinates(1.0);
    const auto ab = link({});
    require(syncObjects(sourcePath, destinationPath, "syncer", fibres()).clean(), "initial sync");
    const auto before = [&] { auto destination = ObjectStore::open(destinationPath, options()); return geometry(destination, a); }();
    // The source rescales both fibres' coordinates (the link depends on them, so
    // it is removed and made again around the change).
    {
        auto txn = source.write();
        source.removeEdge(txn, ab);
        txn.commit();
    }
    setCoordinates(0.5);
    link(ab);
    auto report = syncObjects(sourcePath, destinationPath, "syncer", fibres());
    print(report);
    require(report.clean() && reported(report, "update", a) && reported(report, "update", b), "both updated");
    auto destination = ObjectStore::open(destinationPath, options());
    for (const auto& uuid : {a, b})
        require(Json::parse(object(destination, uuid)->meta)["coordinates"]["scale_factor"] == 0.5, "coordinates copied");
    require(sameGeometry(geometry(destination, a), before) && sameGeometry(geometry(destination, a), geometry(source, a)),
            "geometry unchanged");
    {
        auto txn = destination.read();
        const LocalStoreReader reader(destination, txn);
        EdgeSelection selection;
        selection.uuids = std::vector<std::string>{ab};
        selection.applicableOnly = true;
        const auto edges = reader.selectEdges(selection);
        require(edges.size() == 1 && edges.front().aAnchor.metadataKeys == std::vector<std::string>{"coordinates"},
                "the dependent link applies, with its metadata dependency");
    }
    require(idle(syncObjects(sourcePath, destinationPath, "syncer", fibres())), "converged");
}

#ifdef VC_TEST_NATIVE_EXPORT
// The bootstrap case: fibres exported from the source and ingested into the
// destination keep their UUIDs and branch UUIDs but carry no marker.
void exportIngestRoundTrip()
{
    TemporaryDirectory dir;
    const auto sourcePath = dir.path / "source.vcobj", destinationPath = dir.path / "destination.vcobj";
    auto source = create(sourcePath);
    const auto a = util::newUuid(), b = util::newUuid();
    addFiber(source, a, 0, "a");
    addFiber(source, b, 100, "b");
    const auto ab = addLink(source, a, b);
    std::filesystem::create_directory(dir.path / "exported");
    exportGeometry(source, a, dir.path / "exported" / (a + ".json"));
    exportGeometry(source, b, dir.path / "exported" / (b + ".json"));
    {
        auto destination = create(destinationPath);
        ingestGeometrySource(destination, "fiber", dir.path / "exported");
        require(object(destination, a) && object(destination, b), "ingest kept the UUIDs");
        require(edge(destination, ab).has_value(), "ingest kept the branch UUID");
    }
    // The source moves b after the export: the ingested copy differs and is updated.
    move(source, b, 150, "retain");
    auto report = syncObjects(sourcePath, destinationPath, "syncer", fibres({"manual-fibre"}));
    print(report);
    require(report.clean(), "round-trip sync is clean");
    require(reported(report, "update", b), "the moved fibre is updated");
    {
        auto destination = ObjectStore::open(destinationPath, options());
        require(sameGeometry(geometry(destination, a), geometry(source, a)) &&
                    sameGeometry(geometry(destination, b), geometry(source, b)),
                "geometry equal to the source's");
    }
    report = syncObjects(sourcePath, destinationPath, "syncer", fibres({"manual-fibre"}));
    print(report);
    require(report.clean() && idle(report), "round trip converges");
    auto destination = ObjectStore::open(destinationPath, options());
    require(Json::parse(edge(destination, ab)->meta).contains("synced_from"), "branch link owned after the sync");
    require(Json::parse(object(destination, a)->meta).contains("synced_from"), "fibre owned after the sync");
}
#endif
}

int main()
try {
    createUpdateAndRelink(HistoryMode::On);
    createUpdateAndRelink(HistoryMode::Off);
    refusals();
    layoutAndDivergence();
    unusableStores();
    relationshipCases();
    linkedFailure();
    approvalAndConcurrency();
    pointCollectionsAndDeletion();
    relinkAndConflicts();
    restoreThenRefuse();
    relationshipStates();
    detectorsAndRefusals();
    conflictsAndExclusions();
    detectorCopiesBothSides();
    coordinatesMove();
    coordinatesMetadata();
#ifdef VC_TEST_NATIVE_EXPORT
    exportIngestRoundTrip();
#endif
    std::cout << "object sync tests passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "object sync test failed: " << error.what() << '\n';
    return 1;
}
