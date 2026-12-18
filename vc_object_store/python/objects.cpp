#include "StorageBindings.hpp"
#include "vc_object_store/SqliteRuntime.hpp"
#include "internal/ObjectVersionJson.hpp"
#include "AfvBindings.hpp"
#include "ExtensionBindings.hpp"
#include "CollectionBindings.hpp"
#include "ObjectReadBindings.hpp"
#include "PolylineArcBindings.hpp"
#include "FiberWindingBindings.hpp"
#include "FiberUvEventBindings.hpp"
#include "FiberUvExportBindings.hpp"
#include "FiberAxialBindings.hpp"
#include "TypedGeometryBindings.hpp"
#include "vc_object_store/objects/GeometryCoordinates.hpp"
#include "vc_object_store/objects/StoreReader.hpp"
#include "vc_object_store/objects/RelationshipInputs.hpp"
#include "vc_object_store/objects/TrackDatasets.hpp"
#include "vc_object_store/objects/ManifestReferences.hpp"
#include "vc_object_store/objects/AttachedDocument.hpp"
#include "vc_object_store/objects/SurfaceCreate.hpp"
#include "vc_object_store/objects/SurfaceGrid.hpp"
#include "GeometryRegionBindings.hpp"
#include "SessionBindings.hpp"
#include <nanobind/stl/map.h>
#include "vc_object_store/objects/ObjectStore.hpp"
#include "vc_object_store/objects/TransactionJson.hpp"
#include "vc_object_store/objects/Artifacts.hpp"
#include "vc_object_store/objects/Selections.hpp"
#include "vc_object_store/client/HostedStore.hpp"
#include "vc_object_store/objects/Project.hpp"
#include "vc_object_store/objects/StoreConversion.hpp"
#include "vc_object_store/object_links/LinkObjects.hpp"
#include "vc_object_store/object_links/ObjectLinks.hpp"
#include "vc_object_store/CtSheetNormal.hpp"
#include "vc_object_store/objects/GeometryCoordinates.hpp"
#include "vc_object_store/objects/FiberJson.hpp"
#include <mutex>
#include <set>
#include "vc_reader/zarr.hpp"
using namespace vc::python;
namespace {
nb::list collectionsToPy(const std::vector<vo::AttachedCollection>& collections)
{
    nb::list out;
    for (const auto& collection : collections) {
        nb::dict item;
        item["uuid"] = collection.uuid; item["name"] = collection.name;
        item["ids"] = collection.points.ids; item["points"] = collection.points.points;
        item["annotations"] = jsonLoads(collection.annotations.dump());
        item["source"] = jsonLoads(collection.source.dump());
        item["reference"] = collection.reference
            ? jsonLoads(vo::objectVersionToJson(*collection.reference)) : nb::none();
        out.append(item);
    }
    return out;
}

nb::dict objectRevisionToPy(const vo::ObjectRevision& revision)
{
    nb::dict d;
    d["uuid"] = revision.uuid; d["object_uuid"] = revision.objectUuid;
    d["parent_uuid"] = revision.parentUuid; d["geometry_revision"] = revision.geometryRevision;
    d["sequence"] = revision.sequence; d["metadata_complete"] = revision.metadataComplete;
    d["published_at_us"] = revision.publishedAtUs; d["deleted"] = revision.deleted;
    d["version"] = revision.version; d["generation"] = revision.generation;
    d["store"] = revision.storeUuid;
    d["commit_sequence"] = revision.commitSequence;

    d["record"] = recordToPy(revision.record);
    return d;
}

nb::dict relationshipRevisionToPy(const vo::RelationshipRevision& revision)
{
    nb::dict d;
    d["uuid"] = revision.uuid; d["record"] = recordToPy(revision.record);
    d["a_revision"] = revision.aRevision; d["b_revision"] = revision.bRevision;
    d["a_geometry_revision"] = revision.aGeometryRevision; d["b_geometry_revision"] = revision.bGeometryRevision;
    d["version"] = revision.version; d["generation"] = revision.generation;
    d["a_version"] = revision.aReference.version; d["b_version"] = revision.bReference.version;
    d["store"] = revision.record.versionStoreUuid;
    const auto refs = nb::cast<nb::list>(jsonLoads(vo::objectVersionsRequestToJson({revision.aReference, revision.bReference}))["versions"]);
    d["a_reference"] = refs[0]; d["b_reference"] = refs[1];
    return d;
}

nb::list relationshipsToPy(const std::vector<vo::SelectedRelationship>& selected)
{
    nb::list result;
    for (const auto& edge : selected) {
        auto row = relationshipRevisionToPy(edge.relationship);
        row["applicable"] = edge.applicable; result.append(row);
    }
    return result;
}
// Millions of tracks name a handful of datasets: one str per dataset.
void trackDatasetsToPy(const vo::SelectedInputs& selected, nb::dict& datasets)
{
    std::vector<nb::str> names;
    for (const auto& dataset : selected.trackDatasets.datasets) names.emplace_back(dataset.c_str(), dataset.size());
    for (size_t index = 0; index < selected.trackDatasets.objects.size(); ++index)
        if (const auto dataset = selected.trackDatasets.objects[index]; dataset >= 0)
            datasets[selected.objects[index].objectUuid.c_str()] = names[size_t(dataset)];
}
nb::dict selectedInputsToPy(const vo::SelectedInputs& selected)
{
    nb::list objects;
    for (const auto& object : selected.objects) objects.append(objectRevisionToPy(object));
    nb::dict result; result["objects"] = objects; result["relationships"] = relationshipsToPy(selected.relationships);
    nb::dict datasets;
    trackDatasetsToPy(selected, datasets);
    result["track_datasets"] = datasets;
    return result;
}
// Objects handed to `onSlice` at most `sliceSize` at a time, each slice as Python records that are freed natively
// once converted; what it returns (a list) is kept, in order. A million tracks converted at once hold every stored
// record as Python objects beside the native ones; a caller that keeps only part of each cuts every slice before the
// next is converted. `seen` guards one selection over reads.
void handOverInSlices(std::vector<vo::ObjectRevision>& objects, size_t sliceSize, const nb::object& onSlice,
                      nb::list& kept, std::set<std::string>& seen)
{
    for (size_t at = 0; at < objects.size();) {
        nb::list slice;
        for (const size_t end = std::min(objects.size(), at + sliceSize); at < end; ++at) {
            if (!seen.insert(objects[at].objectUuid).second)
                throw std::invalid_argument("object history: object selected twice: " + objects[at].objectUuid);
            slice.append(objectRevisionToPy(objects[at]));
            objects[at] = {};
        }
        const nb::object returned = onSlice(slice);
        if (!nb::isinstance<nb::list>(returned)) throw nb::type_error("selected_inputs: on_slice must return a list");
        for (const auto item : returned) kept.append(item);
    }
}
// The result of one read of everything (a served store's reply), its objects handed over slice by slice.
nb::dict selectedInputsToPy(vo::SelectedInputs& selected, size_t sliceSize, const nb::object& onSlice)
{
    nb::dict result; result["relationships"] = relationshipsToPy(selected.relationships);
    nb::dict datasets;
    trackDatasetsToPy(selected, datasets);  // before the objects are released
    result["track_datasets"] = datasets;
    nb::list kept; std::set<std::string> seen;
    handOverInSlices(selected.objects, sliceSize, onSlice, kept, seen);
    result["objects"] = kept;
    return result;
}
// Convert native results after the transaction (and any GIL release) ends.
// Numbered references as dicts {store, generation, object, version}, through
// the shared wire codec.
std::vector<vo::ObjectVersion> objectVersionsFromPy(const nb::handle& refs)
{
    return vo::detail::objectVersionsFrom(nlohmann::json::parse(jsonDumps(refs)));
}

const char* const kSelectedInputsDoc =
    "The objects at these numbered references with the relationships among them, and each selected track's "
    "dataset ('track_datasets': {uuid: dataset}), guarded against a store that moved from `position`. "
    "`relationship_refs`, a subset of `refs`, limits the relationships to those of these objects "
    "(None: of all of them); every object is validated and returned either way. With `slice_size` and `on_slice`, "
    "the objects reach `on_slice(list)` at most `slice_size` at a time, and 'objects' is the lists it returned, "
    "joined in order: its records need not exist at once. A store opened here reads them inside the one read "
    "(`relationship_refs`, required then, are read first, with their relationships); a served store's reply is one "
    "response, handed over in slices. `on_slice` runs inside the read, so it must not read the same store when the "
    "store was opened with a single reader.";
void checkSlicing(const std::optional<size_t>& sliceSize, const nb::object& onSlice)
{
    if (onSlice.is_none() != !sliceSize)
        throw std::invalid_argument("selected_inputs: slice_size and on_slice are given together or not at all");
    if (!onSlice.is_none() && !PyCallable_Check(onSlice.ptr())) throw nb::type_error("selected_inputs: on_slice must be callable");
}
template<class Read>
nb::dict readSelectedInputs(const nb::list& refs, const nb::dict& position, const nb::object& relationshipRefs,
                            const std::optional<size_t>& sliceSize, const nb::object& onSlice, Read&& read)
{
    checkSlicing(sliceSize, onSlice);
    const auto versions = objectVersionsFromPy(refs);
    const auto snapshot = vo::detail::storePositionFrom(nlohmann::json::parse(jsonDumps(position)));
    std::optional<std::vector<vo::ObjectVersion>> subset;
    if (!relationshipRefs.is_none()) subset = objectVersionsFromPy(relationshipRefs);
    vo::SelectedInputs result;
    { nb::gil_scoped_release release; result = read(versions, snapshot, subset); }
    if (onSlice.is_none()) return selectedInputsToPy(result);
    return selectedInputsToPy(result, std::max<size_t>(*sliceSize, 1), onSlice);
}

// selected_inputs with on_slice for a store of this process: all inside this one call, the read a local variable
// of it, the GIL held throughout. The objects of `relationship_refs` are read first with their relationships,
// then the others `sliceSize` at a time, each read from the same transaction: one position, one snapshot, as if
// all had been read at once, without their native records existing at once.
nb::dict readSelectedInputsInSlices(PyObjectStore& self, const nb::list& refs, const nb::dict& position,
                                    const nb::object& relationshipRefs, const std::optional<size_t>& sliceSize,
                                    const nb::object& onSlice)
{
    checkSlicing(sliceSize, onSlice);
    if (relationshipRefs.is_none())
        throw std::invalid_argument("selected_inputs: on_slice on a store opened here needs relationship_refs");
    self.require();
    const auto lease = self.db;
    const size_t step = std::max<size_t>(*sliceSize, 1);
    const auto versions = objectVersionsFromPy(refs);
    const auto snapshot = vo::detail::storePositionFrom(nlohmann::json::parse(jsonDumps(position)));
    const auto subset = objectVersionsFromPy(relationshipRefs);
    std::set<std::string> related;
    for (const auto& ref : subset) related.insert(ref.objectUuid);
    std::vector<vo::ObjectVersion> first, rest;
    for (const auto& ref : versions) (related.contains(ref.objectUuid) ? first : rest).push_back(ref);
    nb::dict result, datasets; nb::list kept; std::set<std::string> seen;
    // Waiting for a pooled reader gives the GIL up (a thread that waits holding it would stop the reader
    // it waits for from finishing); nothing that touches a Python object runs in this scope.
    auto txn = [&] { nb::gil_scoped_release release; return lease->read(); }();
    const vo::LocalStoreReader reader(*lease, txn);
    {
        auto read = reader.selectedInputs(first, snapshot, subset);
        result["relationships"] = relationshipsToPy(read.relationships);
        trackDatasetsToPy(read, datasets);
        handOverInSlices(read.objects, step, onSlice, kept, seen);
    }
    for (size_t at = 0; at < rest.size(); at += step) {
        const std::vector<vo::ObjectVersion> part(rest.begin() + at, rest.begin() + std::min(rest.size(), at + step));
        auto read = reader.selectedInputs(part, snapshot, std::vector<vo::ObjectVersion>{});
        trackDatasetsToPy(read, datasets);
        handOverInSlices(read.objects, step, onSlice, kept, seen);
    }
    result["track_datasets"] = datasets;
    result["objects"] = kept;
    return result;
}

std::optional<vo::ObjectVersion> optionalObjectVersionFromPy(const nb::object& reference)
{
    if (reference.is_none()) return std::nullopt;
    return vo::objectVersionFromJson(jsonDumps(reference));
}

std::vector<vc::object_links::OverlapEdgeAt> overlapEdgesFromPy(const nb::list& edges)
{
    std::vector<vc::object_links::OverlapEdgeAt> result;
    for (auto item : edges) {
        const auto edge = nb::cast<nb::dict>(item);
        nb::list refs; refs.append(edge["a_reference"]); refs.append(edge["b_reference"]);
        const auto endpoints = objectVersionsFromPy(refs);
        result.push_back({nb::cast<std::string>(edge["uuid"]), nb::cast<bool>(edge["whole_geometry"]),
            nb::cast<std::string>(edge["meta"]), endpoints[0], endpoints[1]});
    }
    return result;
}

nb::list objectVersionsToPy(const std::vector<vo::ObjectVersion>& refs)
{
    return nb::cast<nb::list>(jsonLoads(vo::objectVersionsRequestToJson(refs))["versions"]);
}

nb::dict selectionRecordToPy(const vo::SelectionRecord& r)
{
    nb::dict d;
    d["store"] = r.storeUuid; d["generation"] = r.generation; d["commit_sequence"] = r.commitSequence;
    d["query"] = jsonLoads(r.queryJson);
    d["transforms"] = objectVersionsToPy(r.transforms);
    d["objects"] = objectVersionsToPy(r.objects);
    return d;
}

vo::SelectionRecord selectionRecordFromPy(const nb::dict& d)
{
    vo::SelectionRecord r;
    const auto position = vo::detail::storePositionFrom(nlohmann::json::parse(jsonDumps(d)));
    r.storeUuid = position.storeUuid; r.generation = position.generation;
    r.commitSequence = position.commitSequence;
    r.queryJson = nb::isinstance<nb::str>(d["query"]) ? nb::cast<std::string>(d["query"]) : jsonDumps(d["query"]);
    r.transforms = objectVersionsFromPy(d["transforms"]);
    r.objects = objectVersionsFromPy(d["objects"]);
    return r;
}

nb::list proximityHitsToPy(const std::vector<vo::SurfaceProximityHit>& hits)
{
    nb::list result;
    for (const auto& hit : hits) {
        nb::dict row; row["object_uuid"] = hit.objectUuid; row["revision_uuid"] = hit.revisionUuid;
        row["grid"] = hit.grid; row["point"] = hit.point; row["distance"] = hit.distance;
        result.append(row);
    }
    return result;
}

nb::bytes bytesToPy(const std::vector<uint8_t>& value)
{
    return nb::bytes(reinterpret_cast<const char*>(value.data()), value.size());
}

vo::TransactionRequest requestFromPy(const nb::object& request,const nb::dict& payloads)
{
    vo::TransactionPayloads bytes;
    for(const auto& [hash,value]:payloads) {
        const auto data=nb::cast<nb::bytes>(value);
        const auto* begin=reinterpret_cast<const uint8_t*>(data.c_str());
        bytes.emplace(nb::cast<std::string>(hash),std::vector<uint8_t>(begin,begin+data.size()));
    }
    return vo::transactionRequestFromJson(nb::isinstance<nb::str>(request)?nb::cast<std::string>(request):jsonDumps(request),bytes);
}

nb::object toPy(const vo::StoreStatus& value) { return jsonLoads(vo::storeStatusToJson(value)); }
nb::object toPy(const vo::TransactionReceipt& value) { return jsonLoads(vo::transactionReceiptToJson(value)); }
nb::object toPy(const vo::ObjectRecord& value) { return recordToPy(value); }
nb::object toPy(const vo::EdgeRecord& value) { return recordToPy(value); }
nb::object toPy(const vo::GeometryRevision& value) { return geometryToPy(value); }
nb::object toPy(const vo::ObjectRevision& value) { return objectRevisionToPy(value); }
nb::object toPy(const vo::RelationshipRevision& value) { return relationshipRevisionToPy(value); }
nb::bytes toPy(const std::vector<uint8_t>& value) {
    return nb::bytes(reinterpret_cast<const char*>(value.data()), value.size());
}
template<class T> T toPy(T value) { return value; }
std::vector<std::string> toPy(std::vector<std::string> value) { return value; }
std::optional<std::filesystem::path> toPy(std::optional<std::filesystem::path> value) { return value; }
nb::object toPy(const std::optional<int64_t>& value) { return value ? nb::cast(*value) : nb::none(); }
template<class T> nb::object toPy(const std::optional<T>& value) {
    return value ? toPy(*value) : nb::none();
}
template<class T> nb::list toPy(const std::vector<T>& values) {
    nb::list result;
    for (const auto& value : values) result.append(toPy(value));
    return result;
}

template<auto Method, bool ReleaseGil = false>
auto readMethod()
{
    return []<class R, class... Args>(R (vo::ObjectStore::*)(const vo::Txn&, Args...) const) {
        return [](PyObjectStore& self, Args... args) {
            return toPy(self.withRead<ReleaseGil>([&](auto& db, auto& txn) {
                return (db.*Method)(txn, args...);
            }));
        };
    }(Method);
}

template<auto Method, class T = PyObjectStore>
auto writeMethod()
{
    return []<class R, class... Args>(R (vo::ObjectStore::*)(vo::WriteTxn&, Args...)) {
        return [](T& self, Args... args) {
            return self.withWrite([&](auto& db, auto& txn) { return (db.*Method)(txn, args...); });
        };
    }(Method);
}

// The geometry payload a mutation expects, from the object version a script
// read (a conflict when the object moved on); geometry revisions stay internal.
std::string expectedGeometry(const vo::ObjectStore& db, const vo::Txn& txn, const std::string& uuid, int64_t version)
{
    const auto geometry = db.geometryAtVersion(txn, uuid, version);
    if (!geometry) throw std::invalid_argument("geometry: object " + uuid + " has no geometry at version " + std::to_string(version));
    return *geometry;
}

vo::EdgeGeometryRepair repairFromPy(const nb::dict& d)
{
    vo::EdgeGeometryRepair repair;
    repair.edgeUuid = nb::cast<std::string>(d["edge_uuid"]);
    repair.expectedVersion = nb::cast<int64_t>(d["expected_version"]);
    repair.aRevision = nb::cast<std::optional<std::string>>(d["a_revision"]);
    repair.bRevision = nb::cast<std::optional<std::string>>(d["b_revision"]);
    repair.aAnchor = anchorFromPy(d["a_anchor"]);
    repair.bAnchor = anchorFromPy(d["b_anchor"]);
    return repair;
}

nb::list overlapCorrespondencesToPy(const std::vector<vc::object_links::OverlapCorrespondences>& results)
{
    nb::list out;
    for (const auto& r : results) {
        nb::dict item;
        item["edge_uuid"] = r.edgeUuid; item["a"] = r.aUuid; item["b"] = r.bUuid;
        item["a_geometry_revision"] = r.aGeometryRevision; item["b_geometry_revision"] = r.bGeometryRevision;
        item["error"] = r.error.empty() ? nb::none() : nb::cast(r.error);
        nb::list pairs;
        for (const auto& pair : r.pairs) {
            nb::dict q;
            q["a_grid"] = pair.aGrid; q["b_grid"] = pair.bGrid;
            q["a_xyz"] = pair.aXyz; q["b_xyz"] = pair.bXyz; q["distance"] = pair.distance;
            pairs.append(q);
        }
        item["pairs"] = pairs;
        out.append(item);
    }
    return out;
}

nb::dict detectorReportToPy(const vc::object_links::DetectorReport& rep)
{
    nb::dict d;
    d["objects_considered"] = rep.objectsConsidered;
    d["candidates_found"] = rep.candidatesFound;
    d["edges_created"] = rep.edgesCreated;
    d["edges_updated"] = rep.edgesUpdated;
    d["edges_skipped_existing"] = rep.edgesSkippedExisting;
    d["stale_removed"] = rep.staleRemoved;
    d["problems"] = rep.problems;
    return d;
}

// A Python progress callable as a detector's ProgressCallback:
// progress(stage, completed, total, detail), total 0 when unknown. Detectors
// report with the GIL released, sometimes from worker threads; calls are
// serialized and take the GIL. An exception it raises is reported as
// unraisable and does not stop the detector. The callable is borrowed: the
// detector call's kwargs keep it alive.
vc::objects::util::ProgressCallback pythonProgress(nb::handle callable)
{
    if (callable.is_none()) return {};
    if (!PyCallable_Check(callable.ptr())) throw nb::type_error("progress must be callable or None");
    auto serial = std::make_shared<std::mutex>();
    PyObject* raw = callable.ptr();
    return [serial, raw](const vc::objects::util::ProgressUpdate& update) {
        const std::string stage(update.stage), detail(update.detail);
        std::lock_guard lock(*serial);
        nb::gil_scoped_acquire gil;
        try {
            const nb::handle report(raw);
            report(stage, update.completed, update.total, detail);
        } catch (nb::python_error& error) {
            error.discard_as_unraisable(nb::handle(raw));
        }
    };
}

// Detector keyword arguments as the JSON the detectors' parameter parsers take
// (object_links/LinkObjects.hpp), so Python and link_objects plans agree.
nlohmann::json kwargsJson(const nb::kwargs& kwargs)
{
    nb::dict d;
    for (auto item : kwargs) d[item.first] = item.second;
    return nlohmann::json::parse(jsonDumps(d));
}

// A detector's parameters from its keyword arguments: `progress` (a Python
// callable, which a plan cannot carry) and the rest through the plan parser.
template <class Params>
Params detectorParams(const nb::kwargs& kwargs, Params (*fromJson)(const nlohmann::json&))
{
    nb::dict rest;
    nb::object progress = nb::none();
    for (auto item : kwargs) {
        if (nb::cast<std::string>(item.first) == "progress") progress = nb::borrow(item.second);
        else rest[item.first] = item.second;
    }
    auto params = fromJson(nlohmann::json::parse(jsonDumps(rest)));
    params.progress = pythonProgress(progress);
    return params;
}

template<class T>
void bindMutations(nb::class_<T>& cls)
{
    cls
        .def(
            "upsert_object",
            [](T& self, const nb::dict& rec) {
                return self.withWrite([&](vo::ObjectStore& g, vo::WriteTxn& t) { return g.upsertObject(t, objectFromPy(rec)); });
            },
            nb::arg("record"), "Create or update an object from a dict; returns its uuid.")
        .def(
            "add_edge",
            [](T& self, const nb::dict& rec) {
                return self.withWrite([&](vo::ObjectStore& g, vo::WriteTxn& t) { return g.addEdge(t, edgeFromPy(rec)); });
            },
            nb::arg("record"), "Create an edge from a dict (keys: a, b, kind, anchors, tags, meta); returns uuid.")
        .def(
            "attach",
            [](T& self, const std::string& data, const std::string& owner, const std::string& role) {
                return self.withWrite([&](vo::ObjectStore& g, vo::WriteTxn& t) { return g.attach(t, data, owner, role); });
            },
            nb::arg("data_uuid"), nb::arg("owner_uuid"), nb::arg("role"),
            "Attach object data to owner in role (an attachment relationship); returns the edge uuid.")
        .def(
            "create_surface",
            [](T& self, const std::string& uuid, const std::string& name, const std::vector<std::string>& tags,
               const nb::object& coordinates, const std::string& tool, const nb::object& parameters,
               const std::vector<std::string>& sources, const nb::object& meta, const nb::object& geometry) {
                const auto data = geometryInputFromPy(geometry);
                const vo::SurfaceProvenance provenance{tool, nlohmann::json::parse(jsonDumps(parameters)), sources};
                const auto frame = nlohmann::json::parse(jsonDumps(coordinates));
                const auto rest = nlohmann::json::parse(jsonDumps(meta));
                self.template withWrite<true>([&](vo::ObjectStore& g, vo::WriteTxn& t) {
                    vo::createSurface(g, t, uuid, name, tags, frame, provenance, rest, data);
                });
            },
            nb::arg("uuid"), nb::arg("name"), nb::arg("tags"), nb::arg("coordinates"), nb::arg("tool"),
            nb::arg("parameters"), nb::arg("sources"), nb::arg("meta"), nb::arg("geometry"),
            "Create surface uuid holding geometry (objects/SurfaceCreate.hpp): bound by coordinates, with "
            "meta.provenance {tool, parameters, sources} and the rest of meta without tifxyz file keys.")
        .def("remove_edge", writeMethod<&vo::ObjectStore::removeEdge, T>(),
             nb::arg("uuid"))
        .def("set_approval", writeMethod<&vo::ObjectStore::setApproval, T>(),
             nb::arg("uuid"), nb::arg("state"), "state: 'pending', 'approved' or 'rejected' (objects and edges).")
        .def(
            "set_meta",
            [](T& self, const std::string& uuid, const std::string& key, const nb::object& value) {
                const std::string json = jsonDumps(value);
                self.withWrite([&](vo::ObjectStore& g, vo::WriteTxn& t) {
                    g.setMeta(t, uuid, key, json);
                });
            },
            nb::arg("uuid"), nb::arg("key"), nb::arg("value").none(), "Set one open-ended metadata key (any JSON value).")
        .def("remove_meta", writeMethod<&vo::ObjectStore::removeMeta, T>(),
             nb::arg("uuid"), nb::arg("key"))
        .def("put_geometry", [](T& self, const std::string& uuid, const nb::object& input,
                               const std::optional<int64_t>& version, const nb::list& choices, int64_t surfaceTileSize) {
            const auto data = geometryInputFromPy(input);
            const auto edits = edgeEditsFromPy(choices);
            return self.template withWrite<true>([&](vo::ObjectStore& db, vo::WriteTxn& txn) {
                const auto expected = version ? db.geometryAtVersion(txn, uuid, *version) : std::nullopt;
                return db.putGeometry(txn, uuid, data, expected, edits, vo::GeometryStorageOptions{surfaceTileSize});
            });
        }, nb::arg("object_uuid"), nb::arg("geometry"), nb::arg("expected_version") = std::nullopt,
           nb::arg("edge_edits") = nb::list(), nb::arg("surface_tile_size") = vo::GeometryStorageOptions{}.surfaceTileSize,
           "Create geometry (expected_version None: the object has none yet) or replace it, the object expected at "
           "expected_version. Returns the new geometry revision.")
        .def("edit_transformed_coordinates", [](T& self,const vo::TransformedGeometryView& view,
            const std::string& array,int64_t start,const std::vector<vc::geometry::Point>& points,const nb::list& choices) {
            const auto edges=edgeEditsFromPy(choices);
            return self.template withWrite<true>([&](auto& db,auto& txn){return view.writeCoordinates(db,txn,array,start,points,edges);});
        },nb::arg("view"),nb::arg("array"),nb::arg("start"),nb::arg("points"),nb::arg("edge_edits")=nb::list())
        .def("edit_transformed_surface", [](T& self,const vo::TransformedGeometryView& view,
            int64_t row,int64_t column,int64_t rows,int64_t columns,const std::vector<vc::geometry::SurfacePoint>& points,const nb::list& choices) {
            const auto edges=edgeEditsFromPy(choices);
            return self.template withWrite<true>([&](auto& db,auto& txn){return view.writeSurface(db,txn,row,column,rows,columns,points,edges);});
        },nb::arg("view"),nb::arg("row"),nb::arg("column"),nb::arg("rows"),nb::arg("columns"),nb::arg("points"),nb::arg("edge_edits")=nb::list())
        .def("edit_geometry", [](T& self, const std::string& uuid, const nb::list& input,
                                int64_t version, const nb::list& choices) {
            const auto edits = geometryEditsFromPy(input);
            const auto edges = edgeEditsFromPy(choices);
            return self.template withWrite<true>([&](vo::ObjectStore& db, vo::WriteTxn& txn) {
                return db.editGeometry(txn, uuid, edits, expectedGeometry(db, txn, uuid, version), edges);
            });
        }, nb::arg("object_uuid"), nb::arg("edits"), nb::arg("expected_version"), nb::arg("edge_edits") = nb::list())
        .def("update_surface_channels", [](T& self, const std::string& uuid, const nb::list& channels,
                                           const std::vector<std::string>& remove, int64_t version, const nb::list& choices) {
            nb::dict input; input["kind"] = "surface"; input["arrays"] = channels;
            const auto data = geometryFromPy(input); const auto edges = edgeEditsFromPy(choices);
            return self.template withWrite<true>([&](auto& db, auto& txn) {
                return db.updateSurfaceChannels(txn, uuid, data.arrays, remove, expectedGeometry(db, txn, uuid, version), edges);
            });
        }, nb::arg("object_uuid"), nb::arg("channels"), nb::arg("remove"), nb::arg("expected_version"), nb::arg("edge_edits") = nb::list())
        .def("edit_geometry_rectangle", [](T& self, const std::string& uuid, const std::string& name,
                                          int64_t row, int64_t column, int64_t rows, int64_t columns,
                                          const nb::bytes& data, int64_t version, const nb::list& choices) {
            const auto* p = reinterpret_cast<const uint8_t*>(data.c_str());
            const std::vector<uint8_t> bytes(p, p + data.size()); const auto edges = edgeEditsFromPy(choices);
            return self.template withWrite<true>([&](auto& db, auto& txn) {
                return db.editGeometryRectangle(txn, uuid, name, row, column, rows, columns, bytes,
                                                expectedGeometry(db, txn, uuid, version), edges);
            });
        }, nb::arg("object_uuid"), nb::arg("array_name"), nb::arg("row"), nb::arg("column"), nb::arg("rows"), nb::arg("columns"),
           nb::arg("data"), nb::arg("expected_version"), nb::arg("edge_edits") = nb::list())
        .def("affected_geometry_edit_edges", [](T& self, const std::string& uuid,
                                                const nb::list& input, int64_t version) {
            const auto edits = geometryEditsFromPy(input);
            const auto edges = self.withRead([&](vo::ObjectStore& db, const vo::Txn& txn) {
                return db.affectedGeometryEditEdges(txn, uuid, edits, expectedGeometry(db, txn, uuid, version));
            });
            return toPy(edges);
        }, nb::arg("object_uuid"), nb::arg("edits"), nb::arg("expected_version"))
        .def("affected_geometry_edges", [](T& self, const std::string& uuid, const nb::object& input) {
            const auto data = geometryInputFromPy(input);
            auto edges = self.withRead([&](vo::ObjectStore& db, const vo::Txn& txn) { return db.affectedGeometryEdges(txn, uuid, data); });
            return toPy(edges);
        }, nb::arg("object_uuid"), nb::arg("geometry"))
        .def("repair_edge_geometry", [](T& self, const nb::dict& input) {
            const auto repair = repairFromPy(input);
            self.withWrite([&](vo::ObjectStore& db, vo::WriteTxn& txn) { db.repairEdgeGeometry(txn, repair);  });
        }, nb::arg("repair"), "Atomically publish anchors and checked revisions; reject changed endpoints or edge version.");
}

}  // namespace

// Client of a store served by vc_object_server: the same request, query and
// numbered-reference forms as the local ObjectStore methods. with_status=True
// also returns the status of the server snapshot an answer came from.
void bindHostedStore(nb::module_& m)
{
    using Hosted = vo::HostedStore;
    auto answer = [](nb::object result, const vo::StoreStatus& status, bool withStatus) -> nb::object {
        return withStatus ? nb::make_tuple(result, toPy(status)) : result;
    };
    auto objectQuery = [](const nb::object& query, std::optional<std::vector<std::string>>& fields) {
        return vo::objectQueryRequestFromJson(nb::isinstance<nb::str>(query) ? nb::cast<std::string>(query) : jsonDumps(query), &fields);
    };
    auto edgeQuery = [](const nb::object& query, std::optional<std::vector<std::string>>& fields) {
        return vo::edgeQueryRequestFromJson(nb::isinstance<nb::str>(query) ? nb::cast<std::string>(query) : jsonDumps(query), &fields);
    };
    nb::class_<Hosted>(m, "HostedStore")
        .def("__init__", [](Hosted* self, const std::string& endpoint, int connections, long connectTimeoutMs,
                            long stallTimeoutS, int retries, long requestTimeoutMs, long linkTimeoutS) {
            vo::HostedStoreOptions o;
            o.connections = connections; o.connectTimeoutMs = connectTimeoutMs; o.stallTimeoutS = stallTimeoutS;
            o.retries = retries; o.requestTimeoutMs = requestTimeoutMs; o.linkTimeoutS = linkTimeoutS;
            new (self) Hosted(endpoint, o);
        }, nb::arg("endpoint"), nb::arg("connections") = 4, nb::arg("connect_timeout_ms") = 10000,
           nb::arg("stall_timeout_s") = 60, nb::arg("retries") = 5, nb::arg("request_timeout_ms") = 0,
           nb::arg("link_timeout_s") = 300,
           "link_timeout_s: how long a link_objects request may take to be answered (its detection runs on the "
           "service); set it with the service's --request-deadline.")
        .def_prop_ro("endpoint", &Hosted::endpoint)
        .def("status", [](Hosted& self) {
            vo::StoreStatus status;
            { nb::gil_scoped_release release; status = self.status(); }
            return toPy(status);
        })
        .def("service_report", [](Hosted& self) {
            std::string text;
            { nb::gil_scoped_release release; text = self.serviceReport(); }
            return jsonLoads(text);
        })
        .def("submit", [](Hosted& self, const nb::object& request, const nb::dict& payloads) {
            const auto parsed = requestFromPy(request,payloads);
            vo::TransactionReceipt receipt;
            { nb::gil_scoped_release release; receipt = self.submit(parsed); }
            return toPy(receipt);
        }, nb::arg("request"), nb::arg("payloads") = nb::dict(),
           "Stage payloads and submit; an unknown outcome is recovered by receipt() or the identical request.")
        .def("receipt", [](Hosted& self, const std::string& request) -> nb::object {
            std::optional<vo::TransactionReceipt> receipt;
            { nb::gil_scoped_release release; receipt = self.receipt(request); }
            return toPy(receipt);
        }, nb::arg("request_uuid"))
        .def("changes_since", [](Hosted& self, const nb::dict& cursor, int64_t maxChanges) {
            const vo::FeedCursor c{nb::cast<std::string>(cursor["store"]), nb::cast<std::string>(cursor["generation"]),
                                   nb::cast<int64_t>(cursor["sequence"]),
                                   cursor.contains("offset") ? nb::cast<int64_t>(cursor["offset"]) : 0};
            vo::ChangePage page;
            { nb::gil_scoped_release release; page = self.changesSince(c, maxChanges); }
            return jsonLoads(vo::changePageToJson(page));
        }, nb::arg("cursor"), nb::arg("max_changes") = 4096)
        .def("current_object_revision", [answer](Hosted& self, const std::string& uuid, bool withStatus) {
            vo::StoreStatus status; std::optional<vo::ObjectRevision> revision;
            { nb::gil_scoped_release release; revision = self.currentObjectRevision(uuid, &status); }
            return answer(toPy(revision), status, withStatus);
        }, nb::arg("object_uuid"), nb::arg("with_status") = false)
        .def("current_version", [](Hosted& self, const std::string& uuid) {
            std::optional<int64_t> version;
            { nb::gil_scoped_release release; version = self.currentVersion(uuid); }
            return toPy(version);
        }, nb::arg("object_uuid"))
        .def("objects_at_versions", [](Hosted& self, const nb::list& refs, int64_t batch) {
            const auto versions = objectVersionsFromPy(refs);
            std::vector<std::optional<vo::ObjectRevision>> revisions;
            { nb::gil_scoped_release release; revisions = self.objectsAtVersions(versions, batch); }
            return toPy(revisions);
        }, nb::arg("refs"), nb::arg("batch") = 1000)
        .def("geometry_revision", [](Hosted& self, const std::string& revision) {
            std::optional<vo::GeometryRevision> geometry;
            { nb::gil_scoped_release release; geometry = self.geometryRevision(revision); }
            return toPy(geometry);
        }, nb::arg("revision_uuid"))
        .def("read_geometry_array", [](Hosted& self, const std::string& revision, const std::string& array,
                                       int64_t offset, const std::optional<int64_t>& count) {
            std::vector<uint8_t> bytes;
            { nb::gil_scoped_release release; bytes = self.readGeometryArray(revision, array, offset, count); }
            return bytesToPy(bytes);
        }, nb::arg("revision_uuid"), nb::arg("array_name"), nb::arg("byte_offset") = 0, nb::arg("byte_count") = std::nullopt)
        .def("geometry_point_annotations", [](Hosted& self, const std::string& revision, const std::string& array) {
            nlohmann::json annotations;
            { nb::gil_scoped_release release; annotations = self.geometryPointAnnotations(revision, array); }
            return jsonLoads(annotations.dump());
        }, nb::arg("revision_uuid"), nb::arg("array_name"), "Per-point annotations of a sequence array, as ObjectStore's.")
        .def("select_objects", [=](Hosted& self, const nb::object& query, bool withStatus) {
            std::optional<std::vector<std::string>> fields;
            const auto selection = objectQuery(query, fields);
            vo::StoreStatus status; std::vector<vo::ObjectRecord> records;
            { nb::gil_scoped_release release; records = self.selectObjects(selection, fields, &status); }
            return answer(recordsToPy(records, fields), status, withStatus);
        }, nb::arg("query"), nb::arg("with_status") = false, "One page; the query (wire form) needs a limit.")
        .def("select_all_objects", [=](Hosted& self, const nb::object& query, int64_t pageSize, int maxRestarts, bool withStatus) {
            std::optional<std::vector<std::string>> fields;
            const auto selection = objectQuery(query, fields);
            vo::StoreStatus status; std::vector<vo::ObjectRecord> records;
            { nb::gil_scoped_release release; records = self.selectAllObjects(selection, fields, pageSize, maxRestarts, &status); }
            return answer(recordsToPy(records, fields), status, withStatus);
        }, nb::arg("query"), nb::arg("page_size") = 1000, nb::arg("max_restarts") = 3, nb::arg("with_status") = false,
           "Every match, exact as of one commit; raises StoreBusy when commits never settle.")
        .def("select_edges", [=](Hosted& self, const nb::object& query, bool withStatus) {
            std::optional<std::vector<std::string>> fields;
            const auto selection = edgeQuery(query, fields);
            vo::StoreStatus status; std::vector<vo::EdgeRecord> records;
            { nb::gil_scoped_release release; records = self.selectEdges(selection, fields, &status); }
            return answer(recordsToPy(records, fields), status, withStatus);
        }, nb::arg("query"), nb::arg("with_status") = false)
        .def("select_all_edges", [=](Hosted& self, const nb::object& query, int64_t pageSize, int maxRestarts, bool withStatus) {
            std::optional<std::vector<std::string>> fields;
            const auto selection = edgeQuery(query, fields);
            vo::StoreStatus status; std::vector<vo::EdgeRecord> records;
            { nb::gil_scoped_release release; records = self.selectAllEdges(selection, fields, pageSize, maxRestarts, &status); }
            return answer(recordsToPy(records, fields), status, withStatus);
        }, nb::arg("query"), nb::arg("page_size") = 1000, nb::arg("max_restarts") = 3, nb::arg("with_status") = false)
        .def("record_selection", [](Hosted& self, const nb::object& query, int64_t pageSize, int maxRestarts) {
            std::optional<std::vector<std::string>> fields;
            const auto selection = vo::objectQueryRequestFromJson(
                nb::isinstance<nb::str>(query) ? nb::cast<std::string>(query) : jsonDumps(query), &fields);
            vo::SelectionRecord record;
            { nb::gil_scoped_release release; record = self.recordSelection(selection, pageSize, maxRestarts); }
            return selectionRecordToPy(record);
        }, nb::arg("query"), nb::arg("page_size") = 1000, nb::arg("max_restarts") = 3)
        .def("object_history", [](Hosted& self, const std::string& uuid, bool ifRetained) {
            std::vector<vo::ObjectRevision> history;
            { nb::gil_scoped_release release; history = self.objectHistory(uuid, nullptr, ifRetained); }
            return toPy(history);
        }, nb::arg("object_uuid"), nb::arg("if_retained") = false)
        .def("selected_inputs", [](Hosted& self, const nb::list& refs, const nb::dict& position, const nb::object& relationshipRefs,
                                   const std::optional<size_t>& sliceSize, const nb::object& onSlice) {
            return readSelectedInputs(refs, position, relationshipRefs, sliceSize, onSlice, [&](const auto& versions, const auto& snapshot, const auto& subset) {
                return self.selectedInputs(versions, snapshot, subset); });
        }, nb::arg("refs"), nb::arg("position"), nb::arg("relationship_refs") = nb::none(), nb::arg("slice_size") = nb::none(), nb::arg("on_slice") = nb::none(), kSelectedInputsDoc)
        .def("relationships_at_versions", [](Hosted& self, const nb::list& refs) {
            const auto versions = objectVersionsFromPy(refs);
            std::vector<vo::SelectedRelationship> revisions;
            { nb::gil_scoped_release release; revisions = self.relationshipsAt(versions); }
            return relationshipsToPy(revisions);
        }, nb::arg("refs"))
        .def("geometry_region", [answer](Hosted& self, const vo::RegionSlice& slice, const vo::RegionOptions& options, bool withStatus) {
            const auto view = slice; const auto request = options;
            vo::StoreStatus status; vo::RegionResult result;
            { nb::gil_scoped_release release; result = self.geometryRegion(view, request, &status); }
            return answer(regionResultToPy(result), status, withStatus);
        }, nb::arg("slice"), nb::arg("options") = vo::RegionOptions{}, nb::arg("with_status") = false)
        .def("nearest_surfaces", [answer](Hosted& self, const std::array<double, 3>& point, double tolerance,
            const std::optional<std::vector<std::string>>& uuids, const std::optional<std::string>& coordinates,
            const std::optional<std::string>& volume, double targetScale, bool withStatus) {
            const vo::SurfaceProximityQuery query{point, tolerance, uuids, coordinates, volume, targetScale};
            vo::StoreStatus status; std::vector<vo::SurfaceProximityHit> hits;
            { nb::gil_scoped_release release; hits = self.nearestSurfaces(query, &status); }
            return answer(proximityHitsToPy(hits), status, withStatus);
        }, nb::arg("point"), nb::arg("tolerance"), nb::arg("uuids") = std::nullopt,
           nb::arg("coordinates") = std::nullopt, nb::arg("volume") = std::nullopt, nb::arg("target_scale") = 1.0,
           nb::arg("with_status") = false)
        .def("put_artifact", [](Hosted& self, const std::filesystem::path& file) {
            nb::gil_scoped_release release;
            return self.putArtifact(file);
        }, nb::arg("file"))
        .def("artifact_length", [](Hosted& self, const std::string& sha256) -> nb::object {
            std::optional<uint64_t> length;
            { nb::gil_scoped_release release; length = self.artifactLength(sha256); }
            return length ? nb::cast(*length) : nb::none();
        }, nb::arg("sha256"))
        .def("read_artifact", [](Hosted& self, const std::string& sha256, uint64_t offset, const std::optional<uint64_t>& count) {
            std::vector<uint8_t> bytes;
            { nb::gil_scoped_release release; bytes = self.readArtifact(sha256, offset, count); }
            return bytesToPy(bytes);
        }, nb::arg("sha256"), nb::arg("offset") = 0, nb::arg("count") = std::nullopt)
        .def("fetch_artifact", [](Hosted& self, const nb::dict& file, const std::filesystem::path& destination) {
            const vo::ArtifactFile f{nb::cast<std::string>(file["name"]), nb::cast<std::string>(file["sha256"]),
                                     nb::cast<uint64_t>(file["length"])};
            nb::gil_scoped_release release;
            self.fetchArtifact(f, destination);
        }, nb::arg("file"), nb::arg("destination"), "Write one manifest entry {name, sha256, length} atomically, verified.");
    nb::exception<vo::StoreBusy>(m, "StoreBusy", PyExc_RuntimeError);
    nb::exception<vo::ReceiptDecodeError>(m, "ReceiptDecodeError", PyExc_RuntimeError);
    nb::exception<vo::PreparationFailed>(m, "PreparationFailed", PyExc_RuntimeError);
    nb::exception<vo::TransactionConflict>(m, "TransactionConflict", PyExc_RuntimeError);
}

// ObjectStoreSession operations that take requests, numbered references and
// artifacts in the same forms as ObjectStore and HostedStore.
void bindSessionOperations(nb::class_<vo::ObjectStoreSession> session)
{
    using Session = vo::ObjectStoreSession;
    auto filesPy = [](const std::vector<vo::ArtifactFile>& files) {
        nb::list result;
        for (const auto& f : files) { nb::dict d; d["name"] = f.name; d["sha256"] = f.sha256; d["length"] = f.length; result.append(d); }
        return result;
    };
    session
        .def("attach_location", [](Session& self, const std::string& location, const std::string& author, bool readOnly) {
            vo::OpenOptions options; options.author = author; options.readOnly = readOnly;
            nb::gil_scoped_release release;
            return self.attachLocation(location, options);
        }, nb::arg("location"), nb::arg("author") = std::string(), nb::arg("read_only") = false,
           "Attach a store location: a vc_object_server endpoint (http:// or https://; always writable) or a store file.")
        .def("attach_hosted", [](Session& self, const std::string& endpoint, int64_t pollIntervalMs, size_t cacheBytes,
                                 int retries, long connectTimeoutMs, const std::string& author, long linkTimeoutS,
                                 const std::optional<std::filesystem::path>& cacheDirectory,
                                 const std::optional<int64_t>& diskCacheBytes, int64_t minFreeBytes) {
            vo::HostedSessionOptions options;
            options.author = author;
            options.pollInterval = std::chrono::milliseconds(pollIntervalMs);
            options.cacheBytes = cacheBytes;
            options.client.retries = retries;
            options.client.connectTimeoutMs = connectTimeoutMs;
            options.client.linkTimeoutS = linkTimeoutS;
            if (cacheDirectory) options.cacheDirectory = *cacheDirectory;
            options.diskCacheBytes = diskCacheBytes;
            options.minFreeBytes = minFreeBytes;
            nb::gil_scoped_release release;
            return self.attachHosted(endpoint, options);
        }, nb::arg("endpoint"), nb::arg("poll_interval_ms") = 2000, nb::arg("cache_bytes") = vo::HostedSessionOptions{}.cacheBytes,
           nb::arg("retries") = 5, nb::arg("connect_timeout_ms") = 10000, nb::arg("author") = std::string(),
           nb::arg("link_timeout_s") = 300, nb::arg("cache_directory") = std::nullopt,
           nb::arg("disk_cache_bytes") = std::nullopt, nb::arg("min_free_bytes") = 0,
           "Attach a store served by vc_object_server; use the typed operations (no local callbacks). "
           "link_timeout_s: how long a link_objects request may take (the service's --request-deadline). "
           "cache_directory: persistent cache of numbered records, geometry and annotations across processes "
           "(HostedSessionOptions::cacheDirectory), within disk_cache_bytes and keeping min_free_bytes free.")
        .def("read_surface_grid", [](Session& self, const vo::AttachmentIdentity& attachment, const std::string& uuid,
                                     const std::string& volume, double targetScale, const nb::object& versionValue,
                                     const std::optional<std::string>& generation, const nb::object& reference) {
            const auto version = versionValue.is_none() ? std::optional<int64_t>{} :
                std::optional(vo::detail::versionNumberFrom(nlohmann::json::parse(jsonDumps(versionValue))));
            const auto exact = optionalObjectVersionFromPy(reference);
            if(exact) {
                if(exact->objectUuid!=vo::util::canonicalUuid(uuid)||version||generation)
                    throw std::invalid_argument("reference must name this surface and cannot be combined with version/generation");
            }
            vo::SurfaceGrid grid;
            {
                nb::gil_scoped_release release;
                self.readStore(attachment, [&](const vo::StoreReader& reader, const auto&) {
                    grid = exact ? vo::readSurfaceGrid(reader, *exact, volume, targetScale)
                                 : vo::readSurfaceGrid(reader, uuid, volume, targetScale, version, generation);
                });
            }
            nb::dict d;
            const auto rows = size_t(grid.rows), columns = size_t(grid.columns);
            d["points"] = ownedArray(std::move(grid.points), {rows, columns, 3});
            d["valid"] = ownedArray(std::move(grid.valid), {rows, columns});
            d["scale"] = nb::make_tuple(grid.scale[0], grid.scale[1]);
            d["record"] = recordToPy(grid.record);
            d["version"] = grid.reference().version; d["generation"] = grid.reference().generation;
            d["geometry_revision"] = grid.geometryRevision; d["channels"] = grid.channels;
            return d;
        }, nb::arg("attachment"), nb::arg("surface_uuid"), nb::arg("volume"), nb::arg("target_scale") = 1.0,
           nb::arg("version") = nb::none(), nb::arg("generation") = nb::none(), nb::arg("reference") = nb::none(),
           "A surface (current, or numbered version) as a whole grid in volume's voxels (objects/SurfaceGrid.hpp): "
           "points (rows, columns, 3) float32 with -1 at invalid vertices, valid (uint8), scale, record, version, "
           "generation, geometry_revision, channels.")
        .def("select_objects", [](Session& self, const vo::AttachmentIdentity& attachment, const nb::object& query) {
            std::optional<std::vector<std::string>> fields;
            const auto selection = vo::objectQueryRequestFromJson(
                nb::isinstance<nb::str>(query) ? nb::cast<std::string>(query) : jsonDumps(query), &fields);
            std::vector<vo::ObjectRecord> records;
            {
                nb::gil_scoped_release release;
                self.readStore(attachment, [&](const vo::StoreReader& reader, const auto&) { records = reader.selectObjects(selection, fields); });
            }
            return recordsToPy(records,fields);
        }, nb::arg("attachment"), nb::arg("query"),
           "Every record the query (wire form, as HostedStore.select_objects; complete without a limit) selects in one read.")
        .def("read_geometry_arrays", [](Session& self, const vo::AttachmentIdentity& attachment,
                                        const std::vector<std::string>& revisions, const std::string& name) {
            std::shared_ptr<vo::PackedGeometryArray> packed;
            {
                nb::gil_scoped_release release;
                self.readStore(attachment, [&](const vo::StoreReader& reader, const auto&) {
                    packed = std::make_shared<vo::PackedGeometryArray>(reader.readGeometryArrays(revisions, name));
                });
            }
            return PyPackedGeometryArray{std::move(packed)};
        }, nb::arg("attachment"), nb::arg("revision_uuids"), nb::arg("array_name"),
           "Read homogeneous arrays into one verified packed buffer with row offsets (as ObjectStore.read_geometry_arrays).")
        .def("location", &Session::location, nb::arg("attachment"), "The store file of a local attachment, or a hosted one's endpoint.")
        .def("geometry_revision", [](Session& self, const vo::AttachmentIdentity& attachment, const std::string& revision) {
            std::optional<vo::GeometryRevision> geometry;
            {
                nb::gil_scoped_release release;
                self.readStore(attachment, [&](const vo::StoreReader& reader, const auto&) { geometry = reader.geometryRevision(revision); });
            }
            return toPy(geometry);
        }, nb::arg("attachment"), nb::arg("revision_uuid"), "A geometry revision's descriptor (as ObjectStore.geometry_revision), or None.")
        .def("read_geometry_array", [](Session& self, const vo::AttachmentIdentity& attachment, const std::string& revision,
                                       const std::string& array, int64_t offset, const std::optional<int64_t>& count) {
            std::vector<uint8_t> bytes;
            {
                nb::gil_scoped_release release;
                self.readStore(attachment, [&](const vo::StoreReader& reader, const auto&) {
                    bytes = reader.readGeometryArray(revision, array, offset, count);
                });
            }
            return bytesToPy(bytes);
        }, nb::arg("attachment"), nb::arg("revision_uuid"), nb::arg("array_name"), nb::arg("byte_offset") = 0,
           nb::arg("byte_count") = std::nullopt, "Exact logical bytes of one array (as ObjectStore.read_geometry_array).")
        .def("geometry_point_annotations", [](Session& self, const vo::AttachmentIdentity& attachment, const std::string& revision,
                                              const std::string& array) {
            nlohmann::json annotations;
            {
                nb::gil_scoped_release release;
                self.readStore(attachment, [&](const vo::StoreReader& reader, const auto&) {
                    annotations = reader.geometryPointAnnotations(revision, array);
                });
            }
            return jsonLoads(annotations.dump());
        }, nb::arg("attachment"), nb::arg("revision_uuid"), nb::arg("array_name"),
           "Per-point annotations of a sequence array (as ObjectStore.geometry_point_annotations).")
        .def("selected_inputs", [](Session& self, const vo::AttachmentIdentity& attachment, const nb::list& refs, const nb::dict& position,
                                   const nb::object& relationshipRefs, const std::optional<size_t>& sliceSize, const nb::object& onSlice) {
            return readSelectedInputs(refs, position, relationshipRefs, sliceSize, onSlice, [&](const auto& versions, const auto& snapshot, const auto& subset) {
                vo::SelectedInputs result;
                self.readStore(attachment, [&](const vo::StoreReader& reader, const auto&) {
                    result = reader.selectedInputs(versions, snapshot, subset); });
                return result;
            });
        }, nb::arg("attachment"), nb::arg("refs"), nb::arg("position"), nb::arg("relationship_refs") = nb::none(), nb::arg("slice_size") = nb::none(), nb::arg("on_slice") = nb::none(), kSelectedInputsDoc)
        .def("relationships_at_versions", [](Session& self, const vo::AttachmentIdentity& attachment, const nb::list& refs) {
            const auto versions = objectVersionsFromPy(refs);
            std::vector<vo::SelectedRelationship> revisions;
            {
                nb::gil_scoped_release release;
                self.readStore(attachment, [&](const vo::StoreReader& reader, const auto&) { revisions = reader.relationshipsAt(versions); });
            }
            return relationshipsToPy(revisions);
        }, nb::arg("attachment"), nb::arg("refs"), "Relationships recorded between these numbered object versions.")
        .def("changes_since", [](Session& self, const vo::AttachmentIdentity& attachment, const nb::dict& cursor, int64_t maxChanges) {
            const vo::FeedCursor c{nb::cast<std::string>(cursor["store"]), nb::cast<std::string>(cursor["generation"]),
                                   nb::cast<int64_t>(cursor["sequence"]),
                                   cursor.contains("offset") ? nb::cast<int64_t>(cursor["offset"]) : 0};
            vo::ChangePage page;
            {
                nb::gil_scoped_release release;
                self.readStore(attachment, [&](const vo::StoreReader& reader, const auto&) { page = reader.changesSince(c, maxChanges); });
            }
            return jsonLoads(vo::changePageToJson(page));
        }, nb::arg("attachment"), nb::arg("cursor"), nb::arg("max_changes") = 4096, "The change feed after cursor (as ObjectStore.changes_since).")
        .def("select_edges", [](Session& self, const vo::AttachmentIdentity& attachment, const nb::object& query) {
            std::optional<std::vector<std::string>> fields;
            const auto selection = vo::edgeQueryRequestFromJson(
                nb::isinstance<nb::str>(query) ? nb::cast<std::string>(query) : jsonDumps(query), &fields);
            std::vector<vo::EdgeRecord> records;
            {
                nb::gil_scoped_release release;
                self.readStore(attachment, [&](const vo::StoreReader& reader, const auto&) { records = reader.selectEdges(selection, fields); });
            }
            return recordsToPy(records,fields);
        }, nb::arg("attachment"), nb::arg("query"),
           "Every edge the query (wire form, as HostedStore.select_edges; complete without a limit) selects in one read.")
        .def("overlap_correspondences_at", [](Session& self, const vo::AttachmentIdentity& attachment, const nb::list& edges,
                                              const std::string& volume, double spacing, std::size_t maxPairs) {
            const auto pinned = overlapEdgesFromPy(edges);
            const vc::object_links::OverlapCorrespondenceParams p{volume, spacing, maxPairs};
            std::vector<vc::object_links::OverlapCorrespondences> results;
            {
                nb::gil_scoped_release release;
                self.readStore(attachment, [&](const vo::StoreReader& reader, const auto&) {
                    results = vc::object_links::materializeOverlapCorrespondences(reader, pinned, p);
                });
            }
            return overlapCorrespondencesToPy(results);
        }, nb::arg("attachment"), nb::arg("edges"), nb::arg("volume_uuid"), nb::arg("spacing") = 8.0, nb::arg("max_pairs") = 256,
           "ObjectStore.overlap_correspondences_at over any attachment: the pinned geometry revisions are read through it.")
        .def("create_surface", [](Session& self, const vo::AttachmentIdentity& attachment, const std::string& name,
                                  const std::vector<std::string>& tags, const nb::object& coordinates, const std::string& tool,
                                  const nb::object& parameters, const std::vector<std::string>& sources, const nb::object& meta,
                                  const nb::object& geometry) {
            auto data = geometryInputFromPy(geometry);
            const vo::SurfaceProvenance provenance{tool, nlohmann::json::parse(jsonDumps(parameters)), sources};
            const auto frame = nlohmann::json::parse(jsonDumps(coordinates));
            const auto rest = nlohmann::json::parse(jsonDumps(meta));
            nb::gil_scoped_release release;
            return vo::createSurface(self, attachment, name, tags, frame, provenance, rest, std::move(data));
        }, nb::arg("attachment"), nb::arg("name"), nb::arg("tags"), nb::arg("coordinates"), nb::arg("tool"),
           nb::arg("parameters"), nb::arg("sources"), nb::arg("meta"), nb::arg("geometry"),
           "Create a surface under a new UUID in one checked request (objects/SurfaceCreate.hpp); returns the UUID.")
        .def("attach_document", [](Session& self, const vo::AttachmentIdentity& attachment, const std::string& owner,
                                   const nb::object& document, const std::string& role, const std::string& listKey,
                                   const std::string& positionKey, const std::string& name, const nb::object& coordinates) {
            const auto parsed = nlohmann::json::parse(jsonDumps(document));
            const auto frame = nlohmann::json::parse(jsonDumps(coordinates));
            nb::gil_scoped_release release;
            return vo::attachDocument(self, attachment, owner, parsed, {role, listKey, positionKey}, name, frame);
        }, nb::arg("attachment"), nb::arg("owner_uuid"), nb::arg("document"), nb::arg("role"), nb::arg("list_key"),
           nb::arg("position_key"), nb::arg("name"), nb::arg("coordinates"),
           "Attach a document to the owner's current version as a new point collection (objects/AttachedDocument.hpp): "
           "one point per record of document[list_key], at record[position_key]; returns its UUID.")
        .def("attached_document", [](Session& self, const vo::AttachmentIdentity& attachment, const std::string& owner,
                                     const std::string& role) -> nb::object {
            std::optional<nlohmann::json> document;
            { nb::gil_scoped_release release; document = vo::attachedDocument(self, attachment, owner, role); }
            return document ? jsonLoads(document->dump()) : nb::none();
        }, nb::arg("attachment"), nb::arg("owner_uuid"), nb::arg("role"), "The document attached to owner in role, or None.")
        .def("point_collections", [](Session& self, const vo::AttachmentIdentity& attachment, const std::vector<std::string>& uuids,
                                     const std::string& volume, double targetScale) {
            std::vector<vo::AttachedCollection> collections;
            {
                nb::gil_scoped_release release;
                self.readStore(attachment, [&](const vo::StoreReader& reader, const auto&) {
                    collections = vo::pointCollections(reader, uuids, vo::VolumeVoxels{volume, targetScale});
                });
            }
            return collectionsToPy(collections);
        }, nb::arg("attachment"), nb::arg("uuids"), nb::arg("volume"), nb::arg("target_scale") = 1.0,
           "Point collections by UUID (any role), in the volume's voxels at target_scale: uuid, name, ids, points, "
           "annotations, source.")
        .def("hosted", &Session::hosted, nb::arg("attachment"))
        .def("freshness", [](const Session& self, const vo::AttachmentIdentity& attachment) -> nb::object {
            const auto fresh = self.freshness(attachment);
            if (!fresh) return nb::none();
            nb::dict d;
            d["status"] = toPy(fresh->status);
            d["checked_at_us"] = fresh->checkedAtUs ? nb::cast(*fresh->checkedAtUs) : nb::none();
            d["error"] = fresh->error;
            return d;
        }, nb::arg("attachment"))
        .def("refresh", &Session::refresh, nb::arg("attachment"), nb::call_guard<nb::gil_scoped_release>())
        .def("status", [](Session& self, const vo::AttachmentIdentity& attachment) {
            vo::StoreStatus status;
            { nb::gil_scoped_release release; status = self.status(attachment); }
            return toPy(status);
        }, nb::arg("attachment"))
        .def("submit", [=](Session& self, const vo::AttachmentIdentity& attachment, const nb::object& request, const nb::dict& payloads) {
            const auto parsed = requestFromPy(request, payloads);
            vo::TransactionReceipt receipt;
            { nb::gil_scoped_release release; receipt = self.submit(attachment, parsed); }
            return toPy(receipt);
        }, nb::arg("attachment"), nb::arg("request"), nb::arg("payloads") = nb::dict())
        .def("receipt", [=](Session& self, const vo::AttachmentIdentity& attachment, const std::string& requestUuid) -> nb::object {
            std::optional<vo::TransactionReceipt> receipt;
            { nb::gil_scoped_release release; receipt = self.receipt(attachment, requestUuid); }
            return toPy(receipt);
        }, nb::arg("attachment"), nb::arg("request_uuid"))
        .def("current_object", [](Session& self, const vo::AttachmentIdentity& attachment, const std::string& uuid) {
            std::optional<vo::ObjectRevision> revision;
            { nb::gil_scoped_release release; revision = self.currentObject(attachment, uuid); }
            return toPy(revision);
        }, nb::arg("attachment"), nb::arg("object_uuid"))
        .def("decode_object_reference", [](Session& self, const vo::AttachmentIdentity& attachment, const nb::object& input) {
            const auto json = jsonDumps(input);
            vo::ObjectVersion reference;
            { nb::gil_scoped_release release; reference = self.decodeObjectReference(attachment, json); }
            return jsonLoads(vo::objectVersionToJson(reference));
        }, nb::arg("attachment"), nb::arg("input"),
           "External input decoder: current discovery or complete exact references; ownerless saved selectors are rejected.")
        .def("objects_at_versions", [](Session& self, const vo::AttachmentIdentity& attachment, const nb::list& refs) {
            const auto versions = objectVersionsFromPy(refs);
            std::vector<std::optional<vo::ObjectRevision>> revisions;
            { nb::gil_scoped_release release; revisions = self.objectsAtVersions(attachment, versions); }
            return toPy(revisions);
        }, nb::arg("attachment"), nb::arg("refs"))
        .def("artifacts", [=](Session& self, const vo::AttachmentIdentity& attachment, const std::string& uuid,
                              const std::optional<int64_t>& version, const std::optional<std::string>& generation,
                              const nb::object& reference) {
            const auto exact = optionalObjectVersionFromPy(reference);
            std::vector<vo::ArtifactFile> files;
            { nb::gil_scoped_release release; files = self.artifacts(attachment, uuid, version, generation, exact); }
            return filesPy(files);
        }, nb::arg("attachment"), nb::arg("object_uuid"), nb::arg("version") = std::nullopt, nb::arg("generation") = std::nullopt,
           nb::arg("reference") = nb::none())
        .def("materialize_artifacts", [=](Session& self, const vo::AttachmentIdentity& attachment, const std::string& uuid,
                                          const std::filesystem::path& destination, const std::optional<int64_t>& version, const std::optional<std::string>& generation,
                                          const nb::object& reference) {
            const auto exact = optionalObjectVersionFromPy(reference);
            std::vector<vo::ArtifactFile> files;
            { nb::gil_scoped_release release; files = self.materializeArtifacts(attachment, uuid, destination, version, generation, exact); }
            return filesPy(files);
        }, nb::arg("attachment"), nb::arg("object_uuid"), nb::arg("destination"), nb::arg("version") = std::nullopt, nb::arg("generation") = std::nullopt,
           nb::arg("reference") = nb::none())
        .def("artifact_file", [=](Session& self, const vo::AttachmentIdentity& attachment, const std::string& uuid,
                                  const std::string& name, const std::filesystem::path& cacheDirectory,
                                  const std::optional<int64_t>& version, const std::optional<std::string>& generation,
                                  const nb::object& reference) -> nb::object {
            const auto exact = optionalObjectVersionFromPy(reference);
            std::optional<std::filesystem::path> path;
            { nb::gil_scoped_release release; path = self.artifactFile(attachment, uuid, name, cacheDirectory, version, generation, exact); }
            return path ? nb::cast(*path) : nb::none();
        }, nb::arg("attachment"), nb::arg("object_uuid"), nb::arg("name"), nb::arg("cache_directory"),
           nb::arg("version") = std::nullopt, nb::arg("generation") = std::nullopt, nb::arg("reference") = nb::none(),
           "One artifact as a local file under cache_directory/<sha256>/ (written unless there); None without it.")
        .def("publish_artifacts", [=](Session& self, const vo::AttachmentIdentity& attachment, const nb::dict& reference,
                                      const std::map<std::string, std::filesystem::path>& files,
                                      const std::string& author) {
            const std::vector<std::pair<std::string, std::filesystem::path>> list(files.begin(), files.end());
            const auto selected = vo::objectVersionFromJson(jsonDumps(reference));
            vo::TransactionReceipt receipt;
            { nb::gil_scoped_release release; receipt = self.publishArtifacts(attachment, selected, list, author); }
            return toPy(receipt);
        }, nb::arg("attachment"), nb::arg("reference"), nb::arg("files"), nb::arg("author") = "",
           "Store {name: local path} durably and name them in the object's manifest in one checked request.")
        .def("use_draft_directory", [](Session& self, const std::filesystem::path& directory) {
            vo::DraftRecovery recovery;
            { nb::gil_scoped_release release; recovery = self.useDraftDirectory(directory); }
            nb::dict d; d["checkpoint"] = recovery.checkpoint; d["drafts"] = recovery.drafts;
            nb::list pending;
            for (const auto& p : recovery.pending) {
                nb::dict item; item["request_uuid"] = p.requestUuid; item["store_uuid"] = p.storeUuid; item["drafts"] = p.drafts;
                pending.append(item);
            }
            d["pending"] = pending;
            return d;
        }, nb::arg("directory"), "Durable drafts: install the directory's last checkpoint; call once, before making drafts.")
        .def("checkpoint_drafts", &Session::checkpointDrafts, nb::call_guard<nb::gil_scoped_release>())
        .def("draft_checkpoint_error", &Session::draftCheckpointError)
        .def("pending_submissions", [](const Session& self) {
            nb::list result;
            for (const auto& p : self.pendingSubmissions()) {
                nb::dict item; item["request_uuid"] = p.requestUuid; item["store_uuid"] = p.storeUuid; item["drafts"] = p.drafts;
                result.append(item);
            }
            return result;
        })
        .def("submit_durably", [=](Session& self, const vo::AttachmentIdentity& attachment, const nb::object& request,
                                   const nb::dict& payloads, const std::vector<std::string>& drafts, bool keepDrafts) {
            const auto parsed = requestFromPy(request, payloads);
            vo::DurableSave save;
            for (const auto& uuid : drafts) save.drafts.push_back({uuid, 0});
            save.keepDrafts = keepDrafts;
            vo::TransactionReceipt receipt;
            { nb::gil_scoped_release release; receipt = self.submitDurably(attachment, parsed, save); }
            return toPy(receipt);
        }, nb::arg("attachment"), nb::arg("request"), nb::arg("payloads") = nb::dict(), nb::arg("drafts") = std::vector<std::string>{},
           nb::arg("keep_drafts") = false,
           "A checked save that survives a crash (request written before it is sent). keep_drafts: the saved "
           "drafts stay (on the committed version, marked saved) for an editor still open on them.")
        .def("resolve_pending", [=](Session& self, const vo::AttachmentIdentity& attachment, const std::string& requestUuid) {
            vo::TransactionReceipt receipt;
            { nb::gil_scoped_release release; receipt = self.resolvePending(attachment, requestUuid); }
            return toPy(receipt);
        }, nb::arg("attachment"), nb::arg("request_uuid"));
}

NB_MODULE(_native, m)
{
    // This module links its own copy of vc_reader and had no translator for it, so a
    // missing Zarr group reached Python as RuntimeError. Map it as vc_reader's module does.
    nb::register_exception_translator([](const std::exception_ptr& p, void*) {
        try {
            std::rethrow_exception(p);
        } catch (const vcr::zarr::NotFound& e) {
            PyErr_SetString(PyExc_FileNotFoundError, e.what());
        }
    });
    m.def("fitting_relationship_inputs", [](const nb::list& entries, const std::map<std::string, std::string>& kinds, bool approvedOnly) {
        nb::list selected; std::map<std::string, int64_t> exclusions;
        for (size_t index = 0; index < entries.size(); ++index) {
            const auto entry = nb::cast<nb::dict>(entries[index]);
            const auto record = nb::cast<nb::dict>(entry["record"]);
            vo::EdgeRecord edge; edge.kind = nb::cast<std::string>(record["kind"]);
            edge.aUuid = nb::cast<std::string>(record["a"]); edge.bUuid = nb::cast<std::string>(record["b"]);
            edge.approvalState = nb::cast<std::string>(record["approval_state"]);
            const auto decision = vo::fittingRelationshipInput(edge,
                nb::cast<bool>(entry["applicable"]), kinds, approvedOnly);
            if (!decision.exclusion.empty()) { ++exclusions[decision.exclusion]; continue; }
            nb::dict item; item["index"] = index; item["family"] = decision.family; item["reversed"] = decision.reversed;
            selected.append(item);
        }
        return nb::make_tuple(selected, exclusions);
    }, nb::arg("relationships"), nb::arg("endpoint_kinds"), nb::arg("approved_only") = false);
    m.def("group_track_datasets", [](const std::vector<std::string>& uuids, const nb::list& datasets,
                                     const std::vector<std::string>& externalKeys, const std::vector<std::string>& families) {
        if (datasets.size() != uuids.size() || externalKeys.size() != uuids.size() || families.size() != uuids.size())
            throw std::invalid_argument("group_track_datasets: the columns differ in length");
        // Tracks share their dataset's str (selected_inputs' track_datasets):
        // each distinct one is converted once.
        std::map<PyObject*, std::string> names;
        std::vector<vo::TrackDatasetRow> rows(uuids.size());
        for (size_t row = 0; row < rows.size(); ++row) {
            const nb::handle dataset = datasets[row];
            auto name = names.find(dataset.ptr());
            if (name == names.end()) name = names.emplace(dataset.ptr(), nb::cast<std::string>(dataset)).first;
            rows[row] = {uuids[row], name->second, externalKeys[row], families[row]};
        }
        std::vector<vo::TrackDatasetGroup> groups;
        { nb::gil_scoped_release release; groups = vo::groupTrackDatasets(rows); }
        const auto bytes = [](const auto& values) {
            return nb::bytes(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(values[0]));
        };
        nb::list result;
        for (const auto& group : groups) {
            const std::vector<int64_t> indices(group.rows.begin(), group.rows.end());
            nb::dict item; item["dataset"] = group.dataset; item["rows"] = bytes(indices);
            item["source_ids"] = bytes(group.sourceIds); item["families"] = bytes(group.families);
            result.append(item);
        }
        return result;
    }, nb::arg("uuids"), nb::arg("datasets"), nb::arg("external_keys"), nb::arg("families"),
       "How tracks are prepared for crossing detection (as the store's track-track detector prepares them): "
       "groups ordered by dataset, each {'dataset', 'rows': int64 indices of the input by ascending source ID, "
       "'source_ids': uint64, 'families': int8 (0 horizontal, 1 vertical, -1 none)} as native-endian bytes. "
       "Raises for a missing dataset, a non-canonical external key, a source ID repeated in a dataset and an "
       "unknown family.");
    m.def("canonical_uuid", &vo::util::canonicalUuid, nb::arg("uuid"));
    m.def("manifest_references", [](const nb::dict& manifest) {
        const auto selected=vo::manifestReferences(nlohmann::json::parse(jsonDumps(manifest)));
        nb::dict objects,relationships,result;
        for(const auto& [uuid,ref]:selected.objects)objects[nb::str(uuid.c_str())]=jsonLoads(vo::objectVersionToJson(ref));
        for(const auto& [uuid,ref]:selected.relationships)relationships[nb::str(uuid.c_str())]=jsonLoads(vo::relationshipVersionToJson(ref));
        result["objects"]=objects;result["relationships"]=relationships;return result;
    },nb::arg("manifest"),"Validate saved manifest membership with native complete-reference codecs.");
    m.def("store_position_from_json", [](const std::string& text) {
        return jsonLoads(vo::detail::storePositionJson(vo::detail::storePositionFrom(nlohmann::json::parse(text))).dump());
    }, nb::arg("json"), "Decode a snapshot position with the shared native codec.");
    m.def("object_version_from_json", [](const std::string& text) {
        return jsonLoads(vo::objectVersionToJson(vo::objectVersionFromJson(text)));
    }, nb::arg("json"), "Decode an external exact reference with the shared native codec.");
    m.def("object_versions_from_json", [](const std::string& text) {
        return jsonLoads(vo::detail::objectVersionsJson(vo::detail::objectVersionsFrom(nlohmann::json::parse(text))).dump());
    }, nb::arg("json"), "Decode an array of exact references with the shared native codec.");
    m.def("object_references_digest",[](const nb::list& references,const std::string& domain){
        const auto selected=objectVersionsFromPy(references);
        nb::gil_scoped_release release;return vo::objectReferencesDigest(selected,domain);
    },nb::arg("references"),nb::arg("domain")="fibers_digest v3",
       "SHA-256 over UUID-ordered complete owning-store/generation/object/version references.");
    m.def("relationship_version_from_json", [](const std::string& text) {
        return jsonLoads(vo::relationshipVersionToJson(vo::relationshipVersionFromJson(text)));
    }, nb::arg("json"), "Decode a complete selected relationship reference.");
    m.def("receipt_object_reference", [](const nb::dict& receipt,const std::string& uuid) -> nb::object {
        const auto ref=vo::transactionReceiptFromJson(jsonDumps(receipt)).objectReference(uuid);
        return ref?jsonLoads(vo::objectVersionToJson(*ref)):nb::none();
    },nb::arg("receipt"),nb::arg("object_uuid"),"Exact committed reference, including unchanged inherited inputs.");
    m.def("receipt_object_references", [](const nb::dict& receipt,const std::vector<std::string>& uuids) {
        // Decodes the receipt once: receipt_object_reference decodes it on
        // every call, which a receipt of millions of entries cannot afford
        // per object.
        const auto decoded=vo::transactionReceiptFromJson(jsonDumps(receipt));
        nb::dict result;
        for(const auto& uuid:uuids){
            const auto ref=decoded.objectReference(uuid);
            result[nb::str(uuid.c_str())]=ref?jsonLoads(vo::objectVersionToJson(*ref)):nb::none();
        }
        return result;
    },nb::arg("receipt"),nb::arg("object_uuids"),
       "receipt_object_reference of each UUID, as {uuid: reference or None}, decoding the receipt once.");
    m.def("object_reference", [](const nb::dict& record) {
        vo::ObjectRecord value;
        value.uuid=nb::cast<std::string>(record["uuid"]);
        value.version=nb::cast<int64_t>(record["version"]);
        value.versionGeneration=nb::cast<std::string>(record["version_generation"]);
        value.versionStoreUuid=nb::cast<std::string>(record["version_store"]);
        return nb::cast<nb::dict>(jsonLoads(vo::objectVersionToJson(value.reference())));
    }, nb::arg("record"), "Complete exact-version reference of a listed or revision record; never infer its owner from an attachment.");
    m.def("relationship_reference", [](const nb::dict& value) {
        vo::RelationshipRevision revision;
        const auto record = nb::cast<nb::dict>(value["record"]);
        revision.record.uuid = nb::cast<std::string>(record["uuid"]);
        revision.record.versionStoreUuid = nb::cast<std::string>(record["version_store"]);
        revision.generation = nb::cast<std::string>(value["generation"]);
        revision.version = nb::cast<int64_t>(value["version"]);
        return jsonLoads(vo::relationshipVersionToJson(revision.reference()));
    }, nb::arg("revision"), "Complete selected relationship identity.");
    m.def("geometry_coordinates", [](const nb::dict& value) {
        return jsonLoads(vo::geometryCoordinates(nlohmann::json::parse(jsonDumps(value))).dump());
    }, nb::arg("coordinates"));
    m.def("merge_geometry_coordinates", [](const nb::dict& a, const nb::dict& b) {
        return jsonLoads(vo::mergeGeometryCoordinates(nlohmann::json::parse(jsonDumps(a)),
            nlohmann::json::parse(jsonDumps(b))).dump());
    }, nb::arg("a"), nb::arg("b"));
    m.def("resolve_geometry_coordinates", [](const nb::dict& metadata, const std::string& volume) {
        return jsonLoads(vo::resolveGeometryCoordinates(nlohmann::json::parse(jsonDumps(metadata)), volume).dump());
    }, nb::arg("metadata"), nb::arg("volume_uuid"));
    m.def("geometry_scale_to_frame", [](const nb::dict& metadata, const std::string& volume) {
        return vo::geometryScaleToFrame(nlohmann::json::parse(jsonDumps(metadata)), volume);
    }, nb::arg("metadata"), nb::arg("volume_uuid"));

    m.def("fiber_hv_classification", [](const nb::dict& source, const std::string& family, bool manualFamily) {
        return jsonLoads(vo::fiberHvClassification(
            nlohmann::json::parse(jsonDumps(source)), family, manualFamily).dump());
    }, nb::arg("source_classification"), nb::arg("family"), nb::arg("manual_family"));

    m.def("fiber_branch_control_index", [](const std::vector<int64_t>& controlIds, const nb::dict& anchor) {
        return vo::fiberBranchControlIndex(controlIds, anchorFromPy(anchor));
    }, nb::arg("control_point_ids"), nb::arg("anchor"),
       "Index into control_point_ids of a fiber_branch endpoint anchor's stable control-point ID; "
       "raises when the anchor names no single control point of this geometry.");

    bindAfvSource(m);
    bindExtensionHelpers(m);
    bindCollectionApi(m);
    m.def("artifact_manifest_json", [](const nb::list& files) {
        std::vector<vo::ArtifactFile> parsed;
        for (const auto& f : files) {
            const auto d = nb::cast<nb::dict>(f);
            parsed.push_back({nb::cast<std::string>(d["name"]), nb::cast<std::string>(d["sha256"]), nb::cast<uint64_t>(d["length"])});
        }
        return vo::artifactManifestJson(std::move(parsed));
    }, nb::arg("files"), "Canonical manifest text for the 'artifacts' metadata key; files are {name, sha256, length}.");
    m.attr("ARTIFACTS_META_KEY") = vo::kArtifactsMetaKey;
    // link_objects requests (object_links/LinkObjects.hpp) on local stores
    // run their detectors in this process.
    vc::object_links::enableLinkObjects();
    m.attr("LINK_OBJECTS_OPERATION") = vo::kLinkObjectsOperation;
    m.attr("LINK_MARKER_KIND") = vc::object_links::kLinkMarkerKind;
    m.def("link_marker_uuid", [] { return vc::object_links::linkMarkerUuid(); },
          "UUID of the store's link marker object (the same in every store).");
    m.def("encode_selection_record", [](const nb::dict& record) { return bytesToPy(vo::encodeSelectionRecord(selectionRecordFromPy(record))); },
          nb::arg("record"), "Compact binary selection record (about 24 bytes per object).");
    m.def("decode_selection_record", [](const nb::bytes& data) {
        return selectionRecordToPy(vo::decodeSelectionRecord({reinterpret_cast<const uint8_t*>(data.c_str()), data.size()}));
    }, nb::arg("data"));

    nb::class_<vc::CtSheetNormalSampler>(m, "CtSheetNormalSampler")
        .def(nb::init<const std::filesystem::path&, int, double>(),
             nb::arg("ct_volume"), nb::arg("level") = 0, nb::arg("working_to_ct_scale") = 1.0)
        .def("sample_normal", [](const vc::CtSheetNormalSampler& self, const std::array<double, 3>& xyz) {
            vc::CtSheetNormal sample;
            { nb::gil_scoped_release release; sample = self.sampleNormal({xyz[0], xyz[1], xyz[2]}); }
            nb::dict result;
            result["normal"] = std::array<double, 3>{sample.normal[0], sample.normal[1], sample.normal[2]};
            result["valid"] = sample.valid;
            result["gap"] = sample.gap;
            result["reason"] = sample.reason;
            return result;
        }, nb::arg("point_xyz"));

    m.doc() = "Revisioned objects and relationships, with owned geometry and typed snapshot views.";

    m.def("configure_sqlite_runtime",&vo::configureSqliteRuntime,
        nb::arg("memory_statistics")=nb::none(),nb::arg("pagecache_bulk_bytes")=0,
        "Explicit process-startup allocator configuration before any SQLite initialization. Never closes or reconfigures active connections.");

    m.def("enable_history", [](const std::filesystem::path& path) {
        nb::gil_scoped_release release; vo::changeHistoryMode(path, vo::HistoryMode::On);
    }, nb::arg("path"), "Offline history enablement; close all handles first. Current geometry identities are preserved.");
    m.def("remove_history_and_disable", [](const std::filesystem::path& path) {
        nb::gil_scoped_release release; vo::changeHistoryMode(path, vo::HistoryMode::Off);
    }, nb::arg("path"), "Explicitly remove all retained history and disable future history; close all handles first.");

    bindGraphReadView(m);
    bindPolylineArcIndex(m);
    bindFiberWinding(m);
    bindFiberUvEvents(m);
    bindFiberUvExport(m);
    bindFiberAxial(m);
    bindGeometryRegion(m);
    bindHostedStore(m);
    bindSessionOperations(bindObjectStoreSession(m));
    bindTypedGeometry(m); // Shared C++ geometry and revision-pinned views.

    m.def("geometry_scale_to_volume", [](const nb::handle& meta, const std::string& volume) {
        return vo::geometryScaleToVolume(nlohmann::json::parse(jsonDumps(meta)), volume);
    }, nb::arg("meta"), nb::arg("volume"),
       "Volume voxels per stored unit for an object whose meta binds it to volume; None when it is not.");
    m.def("detector_versions", [] { return vc::object_links::detectorVersions(); },
          "{detector name: version} of the link detectors, as recorded in their edges' meta.detector.");
    m.def("create_project", [](const std::filesystem::path& path, const std::string& name, const nb::object& meta,
                               const std::string& author) {
        vo::OpenOptions options;
        options.author = author;
        vo::createProject(path, name, meta.is_none() ? nlohmann::json::object() : nlohmann::json::parse(jsonDumps(meta)), options);
    }, nb::arg("path"), nb::arg("name"), nb::arg("meta") = nb::none(), nb::arg("author"),
       "Create a store at path holding a project named name.");
    m.def("project_resource_uuid", &vo::projectResourceUuid, nb::arg("kind"), nb::arg("location"), nb::arg("owner") = "");


    auto store = nb::class_<PyObjectStore>(m, "ObjectStore")
        .def_static("create", &PyObjectStore::create, nb::arg("path"), nb::arg("author"),
                    nb::arg("hostname") = std::nullopt, nb::arg("reader_pool_size") = 4,
                    nb::arg("geometry_cache_bytes") = 16 * 1024 * 1024,
                    nb::arg("spatial_cache_bytes") = 16 * 1024 * 1024, nb::arg("catalog") = nb::none(),
                    nb::kw_only(), nb::arg("history_enabled") = true, nb::arg("spatial_index") = true,
                    nb::arg("edge_adjacency_index") = true, nb::arg("edge_columns") = std::nullopt,
                    "Create a new object database at path (refuses existing files).")
        .def_static("open", &PyObjectStore::open, nb::arg("path"), nb::arg("author") = std::nullopt,
                    nb::arg("read_only") = false, nb::arg("hostname") = std::nullopt,
                    nb::arg("reader_pool_size") = 4,
                    nb::arg("geometry_cache_bytes") = 16 * 1024 * 1024,
                    nb::arg("spatial_cache_bytes") = 16 * 1024 * 1024, nb::arg("catalog") = nb::none(),
                    nb::arg("position") = std::nullopt,
                    "Open an existing object database. author is required unless read_only.")
        .def("geometry_snapshot", [](PyObjectStore& self) {
            self.require();
            auto lease = self.db;
            nb::gil_scoped_release release;
            return vo::GeometrySnapshot(std::move(lease));
        })
        .def("close", &PyObjectStore::close)
        .def("__enter__", [](nb::object self) { return self; })
        .def("__exit__", [](PyObjectStore& self, nb::args) { self.close(); })
        .def_prop_ro("path", [](PyObjectStore& self) { return self.require().path().string(); })
        .def_prop_ro("hostname", [](PyObjectStore& self) { return self.require().hostname(); })
        .def_prop_ro("author", [](PyObjectStore& self) { return self.require().author(); })
        .def("provisioning", [](PyObjectStore& self) {
            const auto p = self.withRead([](auto& db, auto& txn) { return db.provisioning(txn); });
            nb::dict result; result["schema_version"] = p.schemaVersion; result["generation"] = p.generation;
            result["commit_sequence"] = p.commitSequence;
            result["history_enabled"] = p.history == vo::HistoryMode::On;
            result["spatial_index"] = p.spatialIndex; result["sealed"] = p.sealed;
            return result;
        })
        .def("database_identity", [](PyObjectStore& self) {
            const auto id = self.withRead([](auto& db, auto& txn) { return db.databaseIdentity(txn); });
            nb::dict result; result["uuid"] = id.uuid; result["schema_version"] = id.schemaVersion;
            nb::list tables;
            for (const auto& table : id.tables) {
                nb::dict row; row["uuid"] = table.uuid; row["name"] = table.name; row["primary_key"] = table.primaryKey;
                tables.append(row);
            }
            result["tables"] = tables; return result;
        })
        .def("seal", [](PyObjectStore& self) { self.withWrite([](auto& db, auto& txn) { db.seal(txn); }); },
             "Permanently seal this database against writes; read-only opens remain available.")
        .def("object", readMethod<&vo::ObjectStore::objectByUuid>(),
             nb::arg("uuid"))
        .def("objects_by_kind", readMethod<&vo::ObjectStore::objectsByKind>(),
             nb::arg("kind"), nb::arg("approval_state") = std::nullopt, nb::arg("include_retired") = false)
        .def("object_count", readMethod<&vo::ObjectStore::objectCount>(), nb::arg("kind"),
             nb::arg("include_retired") = false)
        .def("unbound_object_count", readMethod<&vo::ObjectStore::unboundObjectCount>(), nb::arg("kind"), nb::arg("volume"),
             "Live objects of kind not bound to volume (no coordinates in its voxels).")
        .def("objects_by_tag", readMethod<&vo::ObjectStore::objectsByTag>(),
             nb::arg("tag"), nb::arg("include_retired") = false)
        .def("object_tags", readMethod<&vo::ObjectStore::objectTags>(),
             nb::arg("kind") = std::nullopt)
        .def("delete_object", writeMethod<&vo::ObjectStore::deleteObject>(),
             nb::arg("uuid"))
        .def("edge", readMethod<&vo::ObjectStore::edgeByUuid>(),
             nb::arg("uuid"))
        .def("edges_of", readMethod<&vo::ObjectStore::edgesOf>(),
             nb::arg("uuid"), nb::arg("include_retired") = false)
        .def("edges_by_kind", readMethod<&vo::ObjectStore::edgesByKind>(),
             nb::arg("edge_kind"), nb::arg("include_retired") = false)
        .def("neighbours", readMethod<&vo::ObjectStore::neighbours>(),
             nb::arg("uuid"), nb::arg("edge_kind") = std::nullopt, nb::arg("neighbour_kind") = std::nullopt, nb::arg("include_retired") = false,
             nb::arg("adjacent") = std::nullopt, nb::arg("applicable_only") = false)
        .def("component",
             [](PyObjectStore& self, const std::string& uuid, const std::vector<std::string>& edgeKinds, bool includeRetired, std::optional<bool> adjacent, bool applicableOnly) {
                 return self.withRead([&](vo::ObjectStore& g, vo::ReadTxn& t) { return g.componentOf(t, uuid, edgeKinds, nullptr, includeRetired, adjacent, applicableOnly); });
             },
             nb::arg("uuid"), nb::arg("edge_kinds") = std::vector<std::string>{}, nb::arg("include_retired") = false,
             nb::arg("adjacent") = std::nullopt, nb::arg("applicable_only") = false)
        .def("reachable_within",
             [](PyObjectStore& self, const std::string& uuid, int maxDepth, const std::vector<std::string>& edgeKinds, bool includeRetired, std::optional<bool> adjacent, bool applicableOnly) {
                 return self.withRead([&](vo::ObjectStore& g, vo::ReadTxn& t) { return g.reachableWithin(t, uuid, maxDepth, edgeKinds, nullptr, includeRetired, adjacent, applicableOnly); });
             },
             nb::arg("uuid"), nb::arg("max_depth"), nb::arg("edge_kinds") = std::vector<std::string>{}, nb::arg("include_retired") = false,
             nb::arg("adjacent") = std::nullopt, nb::arg("applicable_only") = false)
        .def("set_meta_many", [](PyObjectStore& self, const nb::list& updates) {
            struct Update { std::string uuid, key, value; };
            std::vector<Update> batch;
            for (nb::handle item : updates) {
                auto row = nb::cast<nb::sequence>(item);
                if (nb::len(row) != 3) throw std::invalid_argument("metadata updates must be (uuid,key,value) triples");
                batch.push_back({nb::cast<std::string>(row[0]), nb::cast<std::string>(row[1]), jsonDumps(row[2])});
            }
            self.withWrite<true>([&](auto& db, auto& txn) {
                for (const auto& update : batch) db.setMeta(txn, update.uuid, update.key, update.value);
                return 0;
            });
        }, nb::arg("updates"), "Apply metadata triples atomically in one durable transaction.")
        .def(
            "journal_since",
            [](PyObjectStore& self, int64_t afterSeq) {
                auto entries = self.withRead([&](vo::ObjectStore& g, vo::ReadTxn& t) { return g.journalSince(t, afterSeq); });
                nb::list out;
                for (const auto& e : entries) {
                    nb::dict d;
                    d["seq"] = e.seq;
                    d["record_uuid"] = e.recordUuid;
                    d["kind"] = e.kind;
                    d["commit_sequence"] = e.commitSequence;
                    d["author"] = e.author;
                    d["hostname"] = e.hostname;
                    d["timestamp"] = e.timestamp;
                    d["change_kind"] = e.changeKind;
                    d["approval_state"] = e.approvalState;
                    d["approved_by"] = e.approvedBy;
                    d["approved_at"] = e.approvedAt;
                    d["approved_host"] = e.approvedHost;
                    d["approved_version"] = e.approvedVersion;
                    out.append(d);
                }
                return out;
            },
            nb::arg("after_seq") = 0)
        .def("journal_position", readMethod<&vo::ObjectStore::journalPosition>(),
             "The journal's highest sequence (0 when empty): the store's head.")
        .def("geometry_point_annotations", [](PyObjectStore& self,const std::string& revision,const std::string& array) {
            return jsonLoads(self.withRead([&](vo::ObjectStore& db,vo::ReadTxn& txn) { return db.geometryPointAnnotations(txn,revision,array).dump(); }));
        },nb::arg("revision_uuid"),nb::arg("array_name"))
        .def("current_geometry", readMethod<&vo::ObjectStore::currentGeometry>(),
             nb::arg("object_uuid"))
        .def("geometry_revision", readMethod<&vo::ObjectStore::geometryRevision>(),
             nb::arg("revision_uuid"))
        .def("geometry_history", readMethod<&vo::ObjectStore::geometryHistory>(),
             nb::arg("object_uuid"))
        .def("geometry_allocated_point_ids", [](PyObjectStore& self, const std::string& revision, const std::string& array) {
            return self.withRead<true>([&](vo::ObjectStore& db, vo::ReadTxn& txn) { return db.geometryAllocatedPointIds(txn, revision, array); });
        }, nb::arg("revision_uuid"), nb::arg("array"),
           "The point IDs this geometry revision records as allocated, ascending (ObjectStore::geometryAllocatedPointIds). "
           "Put them in meta.source as '<array>_allocated_ids' when writing the geometry into another store.")
        .def("next_geometry_point_id", readMethod<&vo::ObjectStore::nextGeometryPointId>(),
             nb::arg("object_uuid"), nb::arg("array_name"),
             "The next stable point ID free for a new point of this array (ObjectStore::nextGeometryPointId): above "
             "every ID the object's geometry ever held, deleted ones included. A proposal, not a reservation: "
             "submit it under the expected object version.")
        .def("validate_export_destination", [](PyObjectStore& self, const std::filesystem::path& destination) {
            self.withRead([&](vo::ObjectStore& db, const vo::Txn& txn) { db.validateExportDestination(txn, destination); return 0; });
        }, nb::arg("destination"),
           "Raise unless `destination` is safe to write a report or export to: not a backing database of this "
           "store, one of its journal or lock files, or anything in its artifacts.")
        .def("read_geometry_array", readMethod<&vo::ObjectStore::readGeometryArray, true>(), nb::arg("revision_uuid"), nb::arg("array_name"),
             nb::arg("byte_offset") = 0, nb::arg("byte_count") = std::nullopt)
        .def("read_geometry_arrays", [](PyObjectStore& self, const std::vector<std::string>& revisions,
                                       const std::string& name) {
            return PyPackedGeometryArray{self.withRead<true>([&](auto& db, auto& txn) {
                return std::make_shared<vo::PackedGeometryArray>(db.readGeometryArrays(txn, revisions, name));
            })};
        }, nb::arg("revision_uuids"), nb::arg("array_name"),
           "Read homogeneous arrays into one verified packed buffer with row offsets.")
        .def("read_geometry_rectangle", readMethod<&vo::ObjectStore::readGeometryRectangle, true>(), nb::arg("revision_uuid"), nb::arg("array_name"), nb::arg("row"), nb::arg("column"),
             nb::arg("rows"), nb::arg("columns"), "Read a dense row-major surface rectangle, preserving native dtype and component bytes.")
        .def("read_geometry_rectangles", readMethod<&vo::ObjectStore::readGeometryRectangles, true>(), nb::arg("revision_uuid"), nb::arg("array_name"), nb::arg("rectangles"),
             "Read [row,column,rows,columns] rectangles in order, sharing verified chunks.")
        .def("read_geometry_ranges", readMethod<&vo::ObjectStore::readGeometryRanges, true>(), nb::arg("revision_uuid"), nb::arg("array_name"),
             nb::arg("ranges"))
        .def("ingest_registered_geometry", [](PyObjectStore& self, const std::optional<std::filesystem::path>& root,
                                             const std::vector<std::string>& uuids, const nb::dict& context) {
            const auto declarations = jsonDumps(context);
            return geometryReportToPy(self.withStore<true>([&](auto& db) {
                return vo::ingestRegisteredGeometry(db, root, uuids, {}, declarations);
            }));
        }, nb::arg("dataset_root") = std::nullopt, nb::arg("object_uuids") = std::vector<std::string>{},
           nb::arg("coordinate_context") = nb::dict())
        .def("ingest_geometry_source", [](PyObjectStore& self, const std::string& kind, const std::filesystem::path& source,
                                         const nb::dict& context, const std::optional<std::string>& uuidNamespace,
                                         bool dropDanglingBranches, bool renumberPointIds) {
            const auto declarations = jsonDumps(context);
            const vo::SourceIngestOptions options{uuidNamespace, dropDanglingBranches, renumberPointIds};
            return geometryReportToPy(self.withStore<true>([&](auto& db) {
                return vo::ingestGeometrySource(db, kind, source, {}, declarations, {}, options);
            }));
        }, nb::arg("kind"), nb::arg("source"), nb::arg("coordinate_context") = nb::dict(),
           nb::arg("uuid_namespace") = std::nullopt, nb::arg("drop_dangling_branches") = false,
           nb::arg("renumber_point_ids") = false)
        .def("export_geometry", [](PyObjectStore& self, const std::string& object,
                                   const std::filesystem::path& destination,
                                   const std::optional<int64_t>& version, const std::optional<std::string>& generation,
                                   bool overwrite, bool validOnly, const nb::object& reference) {
            const auto exact = optionalObjectVersionFromPy(reference);
            const auto exported = self.withStore<true>([&](auto& db) {
                auto read = db.read();
                std::optional<vo::ObjectVersion> selected;
                if (version || generation || exact) {
                    const auto state = vo::LocalStoreReader(db, read).selectedObject(object, version, generation, exact);
                    if (!state) throw std::runtime_error("active object version not found for this object");
                    selected = state->reference();
                }
                return vo::exportGeometry(db, read, object, destination, selected, overwrite, validOnly);
            });
            return nb::cast<nb::dict>(jsonLoads(vo::objectVersionToJson(exported)));
        }, nb::arg("object_uuid"), nb::arg("destination"), nb::arg("version") = std::nullopt,
           nb::arg("generation") = std::nullopt, nb::arg("overwrite") = false, nb::arg("valid_only") = false,
           nb::arg("reference") = nb::none(),
           "Export an object version (default: current; numbered selectors use its current owner) to native files; "
           "return the exported {store, generation, object, version}. Does not modify the store.")
        .def("edge_geometry_state", [](PyObjectStore& self, const std::string& uuid) {
            const auto state = self.withRead([&](vo::ObjectStore& db, vo::ReadTxn& txn) { return db.edgeGeometryState(txn, uuid); });
            nb::dict result; result["a_revision"] = state.aRevision; result["b_revision"] = state.bRevision; result["stale"] = state.stale; return result;
        }, nb::arg("edge_uuid"))
        .def("resolve_storage_path", readMethod<&vo::ObjectStore::resolveStoragePath>(), nb::arg("uuid"),
             nb::arg("dataset_root") = std::nullopt,
             "Find a surface/fiber by source UUID, verifying the saved path before searching the dataset root.")
        .def("checkpoint", [](PyObjectStore& self) { self.require().checkpoint(); })
        .def("attached_document", [](PyObjectStore& self, const std::string& owner, const std::string& role) -> nb::object {
            const auto document = self.withRead<true>([&](auto& db, auto& txn) { return vo::attachedDocument(vo::LocalStoreReader(db, txn), owner, role); });
            return document ? jsonLoads(document->dump()) : nb::none();
        }, nb::arg("owner_uuid"), nb::arg("role"), "The document attached to owner in role, or None.")
        .def("point_collections", [](PyObjectStore& self, const std::vector<std::string>& uuids, const std::string& volume,
                                     double targetScale) {
            const auto collections = self.withRead<true>([&](auto& db, auto& txn) {
                return vo::pointCollections(vo::LocalStoreReader(db, txn), uuids, vo::VolumeVoxels{volume, targetScale});
            });
            return collectionsToPy(collections);
        }, nb::arg("uuids"), nb::arg("volume"), nb::arg("target_scale") = 1.0,
           "Point collections by UUID (any role), in the volume's voxels at target_scale: uuid, name, ids, points, "
           "annotations, source.")
        .def("attachments", [](PyObjectStore& self, const std::string& owner, const std::optional<std::string>& role) {
            const auto records = self.withRead<true>([&](auto& db, auto& txn) { return db.attachments(txn, owner, role); });
            return recordsToPy(records);
        }, nb::arg("owner_uuid"), nb::arg("role") = std::nullopt,
           "Attachment relationships of owner (in role when given); the attached object is the other endpoint.")
        .def("select_edges", [](PyObjectStore& self, const std::optional<std::string>& kind,
            const std::vector<std::string>& states, const std::optional<std::vector<std::string>>& endpoints,
            bool both, const std::optional<std::string>& tag, const std::optional<int64_t>& limit,
            const std::optional<std::string>& after, const std::optional<std::vector<std::string>>& fields, bool includeRetired, std::optional<bool> adjacent, bool applicableOnly) {
            vo::EdgeSelection selection; selection.kind = kind; selection.approvalStates = states;
            selection.endpointUuids = endpoints; selection.bothEndpoints = both;
            selection.tag = tag; selection.limit = limit; selection.afterUuid = after; selection.includeRetired = includeRetired;
            selection.adjacent = adjacent; selection.applicableOnly = applicableOnly;
            const auto records = self.withRead<true>([&](auto& db, auto& txn) { return db.selectEdges(txn, selection, fields); });
            return recordsToPy(records,fields);
        }, nb::arg("edge_kind") = std::nullopt, nb::arg("approval_states") = std::vector<std::string>{},
           nb::arg("endpoint_uuids") = std::nullopt, nb::arg("both_endpoints") = false,
           nb::arg("tag") = std::nullopt, nb::arg("limit") = std::nullopt,
           nb::arg("after_uuid") = std::nullopt, nb::arg("fields") = std::nullopt, nb::arg("include_retired") = false,
           nb::arg("adjacent") = std::nullopt, nb::arg("applicable_only") = false)
        .def("selected_reference_digest",[](PyObjectStore& self,const std::optional<std::string>& kind,
                                            const std::optional<std::vector<std::string>>& ids,const std::string& domain){
            if(ids&&ids->empty()){
                self.require();nb::gil_scoped_release release;
                return vo::objectReferencesDigest({},domain);
            }
            vo::ObjectSelection selection;selection.kind=kind;if(ids)selection.uuids=*ids;
            return self.withRead<true>([&](vo::ObjectStore& store,vo::ReadTxn& txn){
                return store.selectedReferenceDigest(txn,selection,domain);
            });
        },nb::arg("object_kind")=std::nullopt,nb::arg("object_uuids")=std::nullopt,
           nb::arg("domain")="fibers_digest v3",
           "Stream live selected references into SHA-256 in one snapshot, without Python rows or geometry reads.")
        .def("geometry_array_counts", [](PyObjectStore& self, const std::string& kind, const std::string& name,
                                         const std::optional<int64_t>& limit) {
            auto counts=std::make_unique<vo::ObjectStore::GeometryArrayCounts>(
                self.withRead<true>([&](vo::ObjectStore& store,vo::ReadTxn& txn){
                    return store.geometryArrayCounts(txn,kind,name,limit);
                }));
            auto* raw=counts.release();
            nb::capsule owner(raw,[](void* p) noexcept {delete static_cast<vo::ObjectStore::GeometryArrayCounts*>(p);});
            nb::dict result;
            result["object_uuid"]=nb::ndarray<const uint8_t,nb::numpy,nb::ndim<2>>(
                reinterpret_cast<const uint8_t*>(raw->uuids.data()),{raw->uuids.size(),size_t(16)},owner);
            result["count"]=nb::ndarray<const int64_t,nb::numpy,nb::ndim<1>>(
                raw->counts.data(),{raw->counts.size()},owner);
            // One contiguous text column for clients with existing U36 keys;
            // no millions of individual Python strings/dictionaries.
            std::string text;text.reserve(raw->uuids.size()*36);
            for(const auto& key:raw->uuids)text+=vo::fiberGraphUuid(key);
            result["uuid_ascii"]=nb::bytes(text.data(),text.size());
            return result;
        },nb::arg("object_kind"),nb::arg("array_name"),nb::arg("limit")=std::nullopt,
           "UUID-ordered binary UUID/count NumPy columns from selected descriptors, without reading coordinate chunks.")
        .def("geometry_read", [](PyObjectStore& self,const std::optional<std::string>& kind,
            const std::vector<std::string>& ids,const std::optional<std::string>& volume,
            const std::optional<int64_t>& limit,const std::optional<std::string>& after,
            const std::optional<nb::dict>& expected) {
            self.require();
            const auto position=expected?std::optional(vo::detail::storePositionFrom(nlohmann::json::parse(jsonDumps(*expected)))):std::nullopt;
            auto view=std::make_unique<PyGraphReadView>();view->store=self.db;
            vo::ObjectSelection selection;selection.kind=kind;selection.uuids=ids;selection.volume=volume;
            selection.limit=limit;selection.afterUuid=after;
            {nb::gil_scoped_release release;
                view->txn=std::make_unique<vo::ReadTxn>(view->store->read());
                view->graph=std::make_shared<vo::GraphReadView>(view->store->geometryReadView(*view->txn,selection,position));
            }
            return view.release();
        },nb::rv_policy::take_ownership,nb::arg("object_kind")=std::nullopt,
           nb::arg("object_uuids")=std::vector<std::string>{},nb::arg("volume")=std::nullopt,
           nb::arg("limit")=std::nullopt,nb::arg("after_uuid")=std::nullopt,nb::arg("expected_position")=std::nullopt,
           "Current selected metadata and geometry in one pinned read, without relationship/history queries. Explicit versions use graph_read.")
        .def("graph_read", [](PyObjectStore& self, const std::optional<std::string>& kind,
            const std::vector<std::string>& ids, const std::optional<std::string>& edgeKind,
            const std::vector<std::string>& states, const std::optional<std::array<double, 6>>& bbox,
            const std::optional<std::string>& tag, bool includeRetired, std::optional<bool> adjacent,
            bool applicableOnly, const std::optional<nb::list>& versionRefs,
            const std::optional<int64_t>& edgeLimit) {
            self.require();
            if (versionRefs && (kind || !ids.empty() || bbox || includeRetired))
                throw std::invalid_argument("versions specifies the complete graph object selection; cannot combine with object filters or include_retired");
            const auto versions = versionRefs ? std::optional(objectVersionsFromPy(*versionRefs)) : std::nullopt;
            auto view = std::make_unique<PyGraphReadView>(); view->store = self.db;
            vo::ObjectSelection objects; objects.kind = kind; objects.uuids = ids; objects.bbox = bbox; objects.includeRetired = includeRetired;
            vo::EdgeSelection edges; edges.kind = edgeKind; edges.approvalStates = states; edges.tag = tag;
            edges.adjacent = adjacent; edges.applicableOnly = applicableOnly;edges.limit=edgeLimit;
            { nb::gil_scoped_release release;
              view->txn = std::make_unique<vo::ReadTxn>(view->store->read());
              view->graph = std::make_shared<vo::GraphReadView>(versions ? view->store->graphReadViewAt(*view->txn, *versions, edges)
                        : view->store->graphReadView(*view->txn, objects, edges)); }
            return view.release();
        }, nb::rv_policy::take_ownership, nb::arg("object_kind") = std::nullopt,
           nb::arg("object_uuids") = std::vector<std::string>{}, nb::arg("edge_kind") = std::nullopt,
           nb::arg("approval_states") = std::vector<std::string>{"approved"},
           nb::arg("bbox") = std::nullopt, nb::arg("edge_tag") = std::nullopt, nb::arg("include_retired") = false,
           nb::arg("adjacent") = std::nullopt, nb::arg("applicable_only") = false, nb::arg("versions") = std::nullopt,
           nb::arg("edge_limit")=std::nullopt,
           "Pin a store graph read view; use as a context manager and close before checkpointing. versions: "
           "numbered references {store, generation, object, version}, the complete closed object selection. "
           "edge_limit=0 reads the selected geometry without enumerating relationships.")
        .def("select_objects", [](PyObjectStore& self, const std::optional<std::string>& kind,
            const std::optional<std::string>& tag, const std::vector<std::string>& ids,
            const std::optional<std::string>& connected, const std::vector<std::string>& edgeKinds,
            const std::optional<int64_t>& limit, int64_t offset,
            const std::optional<std::array<double, 6>>& bbox, const std::optional<std::vector<std::string>>& fields,
            const std::optional<std::string>& family, const std::optional<double>& minLength,
            const std::string& orderBy, const std::optional<std::string>& afterUuid,
            const std::optional<double>& afterLength, bool includeRetired,
            const std::optional<std::string>& volume, bool includeUnbound, double targetScale) {
            vo::ObjectSelection selection{kind, tag, connected, ids, edgeKinds, limit, offset, bbox};
            selection.family = family; selection.minLength = minLength; selection.orderBy = orderBy;
            selection.afterUuid = afterUuid; selection.afterLength = afterLength; selection.includeRetired = includeRetired;
            selection.volume = volume; selection.includeUnbound = includeUnbound; selection.targetScale = targetScale;
            const auto records = self.withRead<true>([&](vo::ObjectStore& db, vo::ReadTxn& txn) { return db.selectObjects(txn, selection, fields); });
            return recordsToPy(records,fields);
        }, nb::arg("object_kind") = std::nullopt, nb::arg("tag") = std::nullopt,
           nb::arg("object_uuids") = std::vector<std::string>{}, nb::arg("connected_to") = std::nullopt,
           nb::arg("edge_kinds") = std::vector<std::string>{}, nb::arg("limit") = std::nullopt, nb::arg("offset") = 0,
           nb::arg("bbox") = std::nullopt, nb::arg("fields") = std::nullopt,
           nb::arg("family") = std::nullopt, nb::arg("min_length") = std::nullopt,
           nb::arg("order_by") = "uuid", nb::arg("after_uuid") = std::nullopt, nb::arg("after_length") = std::nullopt, nb::arg("include_retired") = false,
           nb::arg("volume") = std::nullopt, nb::arg("include_unbound") = false, nb::arg("target_scale") = 1.0)
        .def("geometry_region", &geometryRegionFromPy, nb::arg("slice"),
             nb::arg("options") = vo::RegionOptions{}, nb::arg("cancel") = nb::none())
        .def("nearest_surfaces", [](PyObjectStore& self, const std::array<double, 3>& point, double tolerance,
            const std::optional<std::vector<std::string>>& uuids, const std::optional<std::string>& coordinates,
            const std::optional<std::string>& volume, double targetScale) {
            vo::SurfaceProximityQuery query{point, tolerance, uuids, coordinates, volume, targetScale};
            return proximityHitsToPy(self.withRead<true>([&](vo::ObjectStore& db, vo::ReadTxn& txn) { return db.nearestSurfaces(txn, query); }));
        }, nb::arg("point"), nb::arg("tolerance"), nb::arg("uuids") = std::nullopt,
           nb::arg("coordinates") = std::nullopt, nb::arg("volume") = std::nullopt, nb::arg("target_scale") = 1.0,
           "Nearest point of each surface within tolerance, ordered by distance.")
        .def("spatial_regions", [](PyObjectStore& self, const std::array<double, 6>& bbox,
            const std::optional<std::string>& kind, const std::optional<std::string>& tag,
            const std::vector<std::string>& ids, const std::optional<std::string>& connected,
            const std::vector<std::string>& edgeKinds, const std::optional<int64_t>& limit, int64_t offset,
            const std::optional<std::string>& family, const std::optional<double>& minLength, bool includeRetired,
            const std::optional<std::string>& volume, double targetScale) {
            vo::ObjectSelection selection{kind, tag, connected, ids, edgeKinds, limit, offset, bbox};
            selection.family = family; selection.minLength = minLength; selection.includeRetired = includeRetired;
            selection.volume = volume; selection.targetScale = targetScale;
            const auto regions = self.withRead<true>([&](vo::ObjectStore& db, vo::ReadTxn& txn) { return db.spatialRegions(txn, selection); });
            nb::list result;
            for (const auto& r : regions) {
                nb::dict row; row["object_uuid"] = r.objectUuid; row["kind"] = r.kind;
                row["revision_uuid"] = r.revisionUuid; row["array_name"] = r.arrayName;
                row["start"] = r.start; row["shape"] = r.shape; row["bbox"] = r.bbox;
                result.append(row);
            }
            return result;
        }, nb::arg("bbox"), nb::arg("object_kind") = std::nullopt, nb::arg("tag") = std::nullopt,
           nb::arg("object_uuids") = std::vector<std::string>{}, nb::arg("connected_to") = std::nullopt,
           nb::arg("edge_kinds") = std::vector<std::string>{}, nb::arg("limit") = std::nullopt, nb::arg("offset") = 0,
           nb::arg("family") = std::nullopt, nb::arg("min_length") = std::nullopt, nb::arg("include_retired") = false,
           nb::arg("volume") = std::nullopt, nb::arg("target_scale") = 1.0,
           "Return revision-bound surface tiles, polyline/point blocks, or external object boxes. Bounds are conservative candidates.")
        .def("export_json", [](PyObjectStore& self, const std::optional<std::string>& kind,
            const std::optional<std::string>& tag, const std::vector<std::string>& ids,
            const std::optional<std::string>& connected, const std::vector<std::string>& edgeKinds,
            const std::vector<std::string>& fields, bool includeRetired) {
            vo::JsonExportOptions options{{kind, tag, connected, ids, edgeKinds}, fields}; options.selection.includeRetired = includeRetired;
            return self.withRead([&](vo::ObjectStore& db, vo::ReadTxn& txn) { return db.exportJson(txn, options); });
        }, nb::arg("object_kind") = std::nullopt, nb::arg("tag") = std::nullopt,
           nb::arg("object_uuids") = std::vector<std::string>{}, nb::arg("connected_to") = std::nullopt,
           nb::arg("edge_kinds") = std::vector<std::string>{}, nb::arg("fields") = std::vector<std::string>{}, nb::arg("include_retired") = false)
        .def("import_json", writeMethod<&vo::ObjectStore::importJson>(),
             nb::arg("json_text"))
        .def(
            "link_point_collections_to_surfaces",
            [](PyObjectStore& self, const nb::kwargs& kwargs) {
                const auto p = detectorParams(kwargs, &vc::object_links::pointCollectionSurfaceParamsFromJson);
                return detectorReportToPy(self.withStore<true>([&](auto& db) {
                    return vc::object_links::linkPointCollectionsToSurfaces(db, p);
                }));
            },
            nb::arg("kwargs"),
            "Link regular PCL points to surfaces using Spiral's largest-area/nearest-named-pair rules. "
            "Point IDs anchor the edges; winding annotations and surface grid coordinates are retained. "
            "Defaults: tolerance=2.5, window_points=1, window_min_points=1; no CT required. "
            "progress(stage, completed, total, detail) reports progress. new_uuids (selected collections and "
            "surfaces) runs incrementally: a new collection is linked as in a full run, an existing one near a "
            "new surface to the new surfaces alone; stale removal touches edges of new objects only.")
        .def(
            "link_surface_overlaps",
            [](PyObjectStore& self, const nb::kwargs& kwargs) {
                const auto p = detectorParams(kwargs, &vc::object_links::surfaceOverlapParamsFromJson);
                return detectorReportToPy(self.withStore<true>([&](auto& db) {
                    return vc::object_links::linkSurfaceOverlaps(db, p);
                }));
            },
            "Run surface-overlap discovery using stored geometry; surface_uuids optionally selects objects. "
            "kwargs mirror SurfaceOverlapParams (tolerance, min_minor_spread, ...). "
            "progress(stage, completed, total, detail) reports progress. new_uuids (selected surfaces) examines "
            "only pairs with a new surface, loading the surfaces near them; stale removal touches their edges only.")
        .def(
            "overlap_correspondences",
            [](PyObjectStore& self, const std::vector<std::string>& edges, const std::string& volume,
               double spacing, std::size_t maxPairs) {
                const vc::object_links::OverlapCorrespondenceParams p{volume, spacing, maxPairs};
                return overlapCorrespondencesToPy(self.withStore<true>([&](auto& db) {
                    return vc::object_links::materializeOverlapCorrespondences(db, edges, p);
                }));
            },
            nb::arg("edge_uuids"), nb::arg("volume_uuid"), nb::arg("spacing") = 8.0,
            nb::arg("max_pairs") = 256,
            "Point pairs for accepted surface-overlap edges from their stored poses; grids are (row, column), "
            "XYZ in volume voxels, in stored edge endpoint order. A non-null error means the edge failed.")
        .def(
            "overlap_correspondences_at",
            [](PyObjectStore& self, const nb::list& edges, const std::string& volume, double spacing,
               std::size_t maxPairs) {
                const auto pinned = overlapEdgesFromPy(edges);
                const vc::object_links::OverlapCorrespondenceParams p{volume, spacing, maxPairs};
                return overlapCorrespondencesToPy(self.withStore<true>([&](auto& db) {
                    return vc::object_links::materializeOverlapCorrespondences(db, pinned, p);
                }));
            },
            nb::arg("edges"), nb::arg("volume_uuid"), nb::arg("spacing") = 8.0, nb::arg("max_pairs") = 256,
            "overlap_correspondences from overlap edges as read at an earlier state, e.g. a pinned input position: dicts "
            "with uuid, whole_geometry, meta (the edge's metadata JSON), and complete a_reference and b_reference "
            "endpoint versions. Metadata and geometry are resolved together, independently of current state.")
        .def(
            "link_tracks_to_tracks",
            [](PyObjectStore& self, const nb::kwargs& kwargs) {
                const auto p = detectorParams(kwargs, &vc::object_links::trackTrackParamsFromJson);
                return detectorReportToPy(self.withStore<true>([&](auto& db) {
                    return vc::object_links::linkTracksToTracks(db, p);
                }));
            },
            nb::arg("kwargs"),
            "Discover crossings from stored tracks, optionally selected by track_uuids and dataset_ref. "
            "Anchors are raw point indices and source XYZ positions.")
        .def(
            "link_tracks_to_surfaces",
            [](PyObjectStore& self, const std::string& ctVolume, const nb::kwargs& kwargs) {
                const auto p = detectorParams(kwargs, &vc::object_links::trackSurfaceParamsFromJson);
                return detectorReportToPy(self.withStore<true>([&](auto& db) {
                    return vc::object_links::linkTracksToSurfaces(db, ctVolume, p);
                }));
            },
            nb::arg("ct_volume") = "", nb::arg("kwargs"),
            "Link stored tracks to stored surfaces; select with track_uuids and surface_uuids. "
            "Strip normals come from ct_volume, lasagna normal_x_volume/normal_y_volume, or a "
            "normal_pool pack; with none, the centerline alone gates anchors. "
            "Anchors retain raw indices and source XYZ.")
        .def(
            "link_fibers_to_surfaces",
            [](PyObjectStore& self, const std::string& ctVolume, const nb::kwargs& kwargs) {
                const auto p = detectorParams(kwargs, &vc::object_links::fiberSurfaceParamsFromJson);
                return detectorReportToPy(self.withStore<true>([&](auto& db) {
                    return vc::object_links::linkFibersToSurfaces(db, ctVolume, p);
                }));
            },
            nb::arg("ct_volume") = "", nb::arg("kwargs"),
            "Link stored fibers to stored surfaces; select with fiber_uuids and surface_uuids. "
            "Strip normals come from ct_volume, lasagna normal_x_volume/normal_y_volume, or a "
            "normal_pool pack; with none, the centerline alone gates anchors. "
            "Optional cache_directory stores disposable strips. "
            "progress(stage, completed, total, detail) reports progress. new_uuids (selected fibers and surfaces) "
            "runs incrementally: a new fiber is linked as in a full run, an existing one near a new surface to "
            "the new surfaces alone; stale removal touches edges of new objects only.")
        .def_prop_ro("uuid", readMethod<&vo::ObjectStore::uuid>())
        .def("current_object_revision", readMethod<&vo::ObjectStore::currentObjectRevision>(),
             nb::arg("object_uuid"))
        .def("object_history", readMethod<&vo::ObjectStore::objectHistory>(),
             nb::arg("object_uuid"), nb::arg("if_retained") = false)
        .def("status", readMethod<&vo::ObjectStore::status>(),
             "Store UUID, lineage generation, commit sequence, feed start and history_enabled policy.")
        .def("current_version", readMethod<&vo::ObjectStore::currentVersion>(), nb::arg("object_uuid"))
        .def("current_relationship_version", readMethod<&vo::ObjectStore::currentRelationshipVersion>(),
             nb::arg("relationship_uuid"))
        .def("object_at_version", [](PyObjectStore& self, const std::string& store, const std::string& generation,
                                     const std::string& object, int64_t version) {
            return toPy(self.withRead([&](vo::ObjectStore& db, vo::ReadTxn& txn) {
                return db.objectAtVersion(txn, {store, generation, object, version});
            }));
        }, nb::arg("store_uuid"), nb::arg("generation"), nb::arg("object_uuid"), nb::arg("version"),
           "Exact numbered reference; None when not published in that generation.")
        .def("relationship_at_version", [](PyObjectStore& self, const std::string& store, const std::string& generation,
                                           const std::string& relationship, int64_t version) {
            return toPy(self.withRead<true>([&](vo::ObjectStore& db, vo::ReadTxn& txn) {
                return db.relationshipAtVersion(txn, {store, generation, relationship, version});
            }));
        }, nb::arg("store_uuid"), nb::arg("generation"), nb::arg("relationship_uuid"), nb::arg("version"),
           "A relationship as one of its numbered versions recorded it; None for a version that removed it or is not recorded.")
        .def("changes_since", [](PyObjectStore& self, const nb::dict& cursor, int64_t maxChanges) {
            const vo::FeedCursor c{nb::cast<std::string>(cursor["store"]), nb::cast<std::string>(cursor["generation"]),
                                   nb::cast<int64_t>(cursor["sequence"]),
                                   cursor.contains("offset") ? nb::cast<int64_t>(cursor["offset"]) : 0};
            return jsonLoads(vo::changePageToJson(self.withRead([&](vo::ObjectStore& db, vo::ReadTxn& txn) {
                return db.changesSince(txn, c, maxChanges);
            })));
        }, nb::arg("cursor"), nb::arg("max_changes") = 4096)
        .def("receipt", readMethod<&vo::ObjectStore::receipt>(), nb::arg("request_uuid"))
        .def("submit", [](PyObjectStore& self, const nb::object& request, const nb::dict& payloads, const nb::object& progress) {
            // The canonical JSON form (transaction_request_json); binary
            // payloads keyed by SHA-256, as on the wire.
            const auto parsed = requestFromPy(request,payloads);
            vo::PrepareOptions options;
            if (!progress.is_none()) {
                options.progress = [progress](const vo::util::ProgressUpdate& update) {
                    nb::gil_scoped_acquire acquire;
                    progress(nb::str(update.stage.data(), update.stage.size()), update.completed, update.total,
                             nb::str(update.detail.data(), update.detail.size()));
                };
            }
            const auto receipt = self.withStore<true>([&](auto& db) {
                const auto prepared = db.prepare(parsed, options);
                return db.submit(parsed, prepared);
            });
            return jsonLoads(vo::transactionReceiptToJson(receipt));
        }, nb::arg("request"), nb::arg("payloads") = nb::dict(), nb::arg("progress") = nb::none(),
           "Atomic checked request; identical retries return the saved receipt. Conflicts raise RuntimeError. "
           "A link_objects request runs its detectors here first (progress(stage, completed, total, detail) "
           "follows them) and then commits their links with the link marker in one checked write.")
        .def("start_history_generation", [](PyObjectStore& self, const std::string& reason) {
            return self.withStore<true>([&](auto& db) { return db.startHistoryGeneration(reason); });
        }, nb::arg("reason"), "Restore tooling: a fresh generation for new writes.")
        .def("objects_at_versions", [](PyObjectStore& self, const nb::list& refs) {
            const auto versions = objectVersionsFromPy(refs);
            return toPy(self.withRead<true>([&](vo::ObjectStore& db, vo::ReadTxn& txn) { return db.objectsAtVersions(txn, versions); }));
        }, nb::arg("refs"), "Numbered references {store, generation, object, version}, answered in order (None where not recorded).")
        .def("selected_inputs", [](PyObjectStore& self, const nb::list& refs, const nb::dict& position, const nb::object& relationshipRefs,
                                   const std::optional<size_t>& sliceSize, const nb::object& onSlice) {
            if (!onSlice.is_none()) return readSelectedInputsInSlices(self, refs, position, relationshipRefs, sliceSize, onSlice);
            return self.withStore([&](auto& db) {
                return readSelectedInputs(refs, position, relationshipRefs, sliceSize, onSlice, [&](const auto& versions, const auto& snapshot, const auto& subset) {
                    auto txn = db.read();
                    return vo::LocalStoreReader(db, txn).selectedInputs(versions, snapshot, subset);
                });
            });
        }, nb::arg("refs"), nb::arg("position"), nb::arg("relationship_refs") = nb::none(), nb::arg("slice_size") = nb::none(), nb::arg("on_slice") = nb::none(), kSelectedInputsDoc)
        .def("relationships_at_versions", [](PyObjectStore& self, const nb::list& refs) {
            const auto versions = objectVersionsFromPy(refs);
            const auto revisions = self.withRead<true>([&](vo::ObjectStore& db, vo::ReadTxn& txn) { return db.relationshipsAt(txn, versions); });
            return relationshipsToPy(revisions);
        }, nb::arg("refs"), "Relationships recorded between these numbered object versions.")
        .def("record_selection", [](PyObjectStore& self, const nb::object& query) {
            const auto text = nb::isinstance<nb::str>(query) ? nb::cast<std::string>(query) : jsonDumps(query);
            std::optional<std::vector<std::string>> fields;
            const auto selection = vo::objectQueryRequestFromJson(text, &fields);
            return selectionRecordToPy(self.withRead<true>([&](vo::ObjectStore& db, vo::ReadTxn& txn) {
                return vo::recordSelection(db, txn, selection);
            }));
        }, nb::arg("query"), "Every match of an object query (wire form) at its version, exact as of one commit.")
        .def("put_artifact", [](PyObjectStore& self, const std::filesystem::path& file, bool move) {
            return self.withStore<true>([&](vo::ObjectStore& db) { return db.putArtifact(file, move); });
        }, nb::arg("file"), nb::arg("move") = false,
           "Store a file's bytes (durably) and return their SHA-256; name it in a manifest afterwards.")
        .def("artifact_length", [](PyObjectStore& self, const std::string& sha256) {
            const auto length = self.withStore([&](vo::ObjectStore& db) { return db.artifactLength(sha256); });
            return length ? nb::cast(*length) : nb::none();
        }, nb::arg("sha256"))
        .def("read_artifact", [](PyObjectStore& self, const std::string& sha256, uint64_t offset,
                                 const std::optional<uint64_t>& count) {
            return bytesToPy(self.withStore<true>([&](vo::ObjectStore& db) { return db.readArtifact(sha256, offset, count); }));
        }, nb::arg("sha256"), nb::arg("offset") = 0, nb::arg("count") = std::nullopt)
        .def("versions_at", [](PyObjectStore& self, int64_t time, bool includeRetired) {
            return objectVersionsToPy(self.withRead([&](vo::ObjectStore& db, vo::ReadTxn& txn) {
                return db.versionsAt(txn, time, includeRetired);
            }));
        }, nb::arg("published_at_us"), nb::arg("include_retired") = false,
           "The version {store, generation, object, version} of every object live at a publication time (UTC Unix "
           "microseconds), by object UUID; read them with objects_at_versions and relationships_at_versions.")
        .def(
            "write",
            [](PyObjectStore& self, const nb::object& objects,
               const nb::object& relationships, const nb::object& reads,
               const std::optional<int64_t>& commitSequence, const std::optional<std::string>& requestUuid,
               const std::optional<std::string>& author) {
                PyObjectWriteTxn w;
                w.owner = &self;
                if (!objects.is_none() || !relationships.is_none() || !reads.is_none() || commitSequence || requestUuid || author) {
                    vo::TransactionContext context;
                    if (!objects.is_none()) context.expectedObjects = vo::recordSelectionFromJson(jsonDumps(objects));
                    if (!relationships.is_none()) context.expectedRelationships = vo::recordSelectionFromJson(jsonDumps(relationships), true);
                    if (!reads.is_none()) context.readDependencies = vo::recordSelectionFromJson(jsonDumps(reads));
                    context.expectedCommitSequence = commitSequence;
                    context.requestUuid = requestUuid;
                    context.author = author;
                    w.context = std::move(context);
                }
                return w;
            },
            nb::arg("expected_versions") = nb::none(), nb::arg("expected_relationships") = nb::none(),
            nb::arg("read_dependencies") = nb::none(), nb::arg("expected_commit_sequence") = std::nullopt,
            nb::arg("request_uuid") = std::nullopt, nb::arg("author") = std::nullopt, nb::keep_alive<0, 1>(),
            "Batch write transaction context manager: 'with db.write() as w: w.upsert_object(...)'. Checked when "
            "given expectations: {uuid: complete_reference, or None for no live record} of every object (and relationship) the write "
            "changes, versions of records it only read, and/or the store commit sequence; a conflict raises "
            "RuntimeError and commits nothing. After the block, w.receipt is the commit's numbered receipt.");

    store.def("select_expected_versions", [](PyObjectStore& self, const vo::VersionSelection& numbers, bool relationships) {
        const auto selected = self.withRead([&](auto& db, auto& txn) {
            return vo::selectCurrentExpectations(vo::LocalStoreReader(db, txn), numbers, relationships);
        });
        return jsonLoads(vo::recordSelectionToJson(selected, relationships));
    }, nb::arg("versions"), nb::arg("relationships") = false,
       "Explicitly select and check current-owner counters, returning full handles for subsequent APIs.");
    store.def("available_transforms",[](PyObjectStore& self,const std::string& uuid){
        return volumeTransformsToPy(self.withRead([&](auto& db,auto& txn){return db.availableTransforms(txn,uuid);}));
    },nb::arg("object_uuid"));
    store.def("geometry_length_in_volume",readMethod<&vo::ObjectStore::geometryLengthInVolume>(),
        nb::arg("object_uuid"),nb::arg("target_volume"),nb::arg("target_scale")=1.0);
    // A store as a project (objects/Project.hpp).
    store.def("project_record",[](PyObjectStore& self)->nb::object{
        const auto record=self.withRead([&](auto& db,auto& txn){return vo::projectRecord(vo::LocalStoreReader(db,txn));});
        return record?nb::object(recordToPy(*record)):nb::none();
    },"The store's project record, or None.");
    store.def("project_resources",[](PyObjectStore& self,const std::string& kind,const std::optional<std::string>& viewer){
        nb::list resources;
        for(const auto& resource:self.withRead([&](auto& db,auto& txn){return vo::projectResources(vo::LocalStoreReader(db,txn),kind,viewer);})){
            nb::dict d;
            d["uuid"]=resource.uuid;d["kind"]=resource.kind;d["location"]=resource.location;d["owner"]=resource.owner;
            d["tags"]=resource.tags;d["meta"]=jsonLoads(resource.meta.dump());
            resources.append(d);
        }
        return resources;
    },nb::arg("kind"),nb::arg("viewer")=std::nullopt,
      "The live resources of kind (volume, normal_grid, lasagna_dataset) viewer sees (all when None), in the order added.");
    store.def("add_project_resource",[](PyObjectStore& self,const std::string& kind,const std::string& location,
                                        const std::vector<std::string>& tags,const nb::object& meta,const std::string& owner){
        const auto record=vo::projectResourceRecord(kind,location,tags,
            meta.is_none()?nlohmann::json::object():nlohmann::json::parse(jsonDumps(meta)),owner);
        return self.withStore([&](auto& db){
            return vo::addProjectResource(db,record);
        });
    },nb::arg("kind"),nb::arg("location"),nb::arg("tags")=std::vector<std::string>{},nb::arg("meta")=nb::none(),
      nb::arg("owner")="","Add (or update) a project resource, shared or owner's alone; returns its uuid.");
    store.def("register_volume_transform",[](PyObjectStore& self,const std::string& source,const std::string& target,const nb::object& rows,const std::string& name){
        const auto matrix=vo::VolumeAffine::fromJson(nlohmann::json::parse(jsonDumps(rows)));
        return self.withWrite([&](auto& db,auto& txn){return db.registerVolumeTransform(txn,source,target,matrix,name);});
    },nb::arg("source_volume"),nb::arg("target_volume"),nb::arg("matrix"),nb::arg("name")="volume registration");
    store.def("choose_volume_transform",[](PyObjectStore& self,const std::string& source,const std::string& target,const std::vector<std::string>& path){
        return self.withWrite([&](auto& db,auto& txn){return db.chooseVolumeTransform(txn,source,target,path);});
    },nb::arg("source_volume"),nb::arg("target_volume"),nb::arg("path"));
    auto writer = nb::class_<PyObjectWriteTxn>(m, "WriteTransaction")
        .def("seal", [](PyObjectWriteTxn& self) { self.withWrite([](auto& db, auto& txn) { db.seal(txn); }); })
        .def("__enter__", [](nb::object self) {
            nb::cast<PyObjectWriteTxn&>(self).enter();
            return self;
        })
        .def("__exit__", [](PyObjectWriteTxn& self, nb::args args) {
            const bool failed = nb::len(args) > 0 && !args[0].is_none();
            self.exit(failed);
        })
        .def_prop_ro("receipt", [](const PyObjectWriteTxn& self) -> nb::object {
            return self.receipt ? jsonLoads(vo::transactionReceiptToJson(*self.receipt)) : nb::none();
        }, "The committed write's numbered receipt (commit sequence, versions); None before it commits.")
        .def("retire_object", writeMethod<&vo::ObjectStore::retireObject, PyObjectWriteTxn>(), nb::arg("uuid"))
        .def("restore_object", [](PyObjectWriteTxn& self, const std::string& uuid, const std::optional<int64_t>& version,
                                  const std::optional<std::string>& generation, const nb::object& reference) {
            auto& db = self.owner->require(); auto& txn = self.require();
            std::optional<vo::ObjectVersion> source;
            if (version || generation || !reference.is_none()) {
                const auto selected = vo::LocalStoreReader(db, txn).selectedObject(uuid, version, generation,
                    optionalObjectVersionFromPy(reference));
                if (!selected) throw std::invalid_argument("restore_object: source version not found");
                source = selected->reference();
            }
            db.restoreObject(txn, uuid, source);
        }, nb::arg("uuid"), nb::arg("source_version") = std::nullopt, nb::arg("source_generation") = std::nullopt,
           nb::arg("source_reference") = nb::none(),
           "Restore from a recorded version of the object (default: its last active one).")
        .def("retain_relationship", writeMethod<&vo::ObjectStore::retainRelationship, PyObjectWriteTxn>(), nb::arg("edge_uuid"))
        .def("keep_recorded_relationship", writeMethod<&vo::ObjectStore::keepRecordedRelationship, PyObjectWriteTxn>(), nb::arg("edge_uuid"))
        .def("keep_recorded_relationships_of", writeMethod<&vo::ObjectStore::keepRecordedRelationshipsOf, PyObjectWriteTxn>(), nb::arg("object_uuid"))
        .def("update_edge", [](PyObjectWriteTxn& self, const nb::dict& record) {
            self.owner->require().updateEdge(self.require(), edgeFromPy(record));
        })
        .def("edit_geometry_sequence", [](PyObjectWriteTxn& self,const std::string& uuid,const nb::dict& input,int64_t version,const nb::list& choices) {
            auto& db=self.owner->require(); auto& txn=self.require();
            return db.editGeometrySequence(txn,uuid,sequenceEditFromPy(input),expectedGeometry(db,txn,uuid,version),edgeEditsFromPy(choices));
        },nb::arg("object_uuid"),nb::arg("edit"),nb::arg("expected_version"),nb::arg("edge_edits")=nb::list())
        .def("resize_surface", [](PyObjectWriteTxn& self,const std::string& uuid,const nb::dict& input,int64_t version,const nb::list& choices) {
            auto& db=self.owner->require(); auto& txn=self.require();
            return db.resizeSurface(txn,uuid,surfaceResizeFromPy(input),expectedGeometry(db,txn,uuid,version),edgeEditsFromPy(choices));
        },nb::arg("object_uuid"),nb::arg("resize"),nb::arg("expected_version"),nb::arg("edge_edits")=nb::list());
    bindMutations(store);
    bindMutations(writer);
    bindExtensionApi(store);
    bindExtensionApi(writer);
}
