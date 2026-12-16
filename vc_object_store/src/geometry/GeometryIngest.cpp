#include "geometry/GeometryIngestBatch.hpp"
#include "geometry/SequenceMetadata.hpp"
#include "vc_object_store/objects/GeometryCoordinates.hpp"
#include "vc_object_store/objects/GeometryIngest.hpp"
#include "vc_object_store/objects/ObjectStoreSession.hpp"
#include "vc_object_store/objects/StoreReader.hpp"
#include "vc_object_store/objects/TransactionJson.hpp"
#include "vc_object_store/PackedTrackStore.hpp"
#include "vc_object_store/ParallelFor.hpp"
#include "vc_object_store/Uuid.hpp"
#include "formats/GeometryInput.hpp"
#include "formats/TrackInput.hpp"
#include "formats/RemoteSource.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <functional>
#include <map>
#include <limits>
#include <set>
#include <utility>

namespace vc::objects {
namespace {
using Json = nlohmann::json;
namespace fs = std::filesystem;
using formats::Prepared;
using formats::fiber;
using formats::surface;
using formats::collections;
using formats::track;
using formats::readJson;
// One committed write transaction (placeholder ingestion).
using Commit = std::function<void(const std::function<void(ObjectStore&, WriteTxn&)>&)>;
struct Expected { std::optional<int64_t> version; };
Expected expectedAt(ObjectStore& db, const Txn& read, const std::string& id)
{
    Expected e;
    if (const auto object = db.objectByUuid(read, id)) e.version = object->version;
    return e;
}
Commit directCommit(ObjectStore& db)
{
    return [&db](const auto& write) { auto txn = db.write(); write(db, txn); txn.commit(); };
}
void ingestBatch(const Commit& commit, std::vector<Prepared> batch,
    const std::map<std::string, Expected>& expectations, GeometryIngestReport& report,
    const std::string& coordinateContext = "{}", bool registeredInitial = false)
{
    const auto count = batch.size();
    int64_t edges = 0;
    std::vector<std::string> created;
    commit([&](ObjectStore& db, WriteTxn& write) {
        created.clear();
        for (const auto& p : batch) {
            const auto existing = db.objectByUuid(write, p.object.uuid);
            const auto& e = expectations.at(p.object.uuid);
            if ((existing ? existing->version : std::nullopt) != e.version)
                throw GeometrySourceRejected("object changed while reading source; retry ingestion");
            if (existing && existing->kind != p.object.kind) throw GeometrySourceRejected("source UUID belongs to another object kind");
        }
        for (const auto& p : batch) created.push_back(detail::sourceUuid(p.object.uuid));
        edges = detail::ingestGeometryBatch(db, write, std::move(batch), coordinateContext, registeredInitial);
    });
    report.ingested += count; report.edgesImported += edges;
    report.uuids.insert(report.uuids.end(), created.begin(), created.end());
}
// A tifxyz surface directory itself, or a folder of them (each with its meta.json).
std::vector<fs::path> surfaceDirectories(const fs::path& source)
{
    if (!fs::is_directory(source) || fs::exists(source / "meta.json")) return {source};
    std::vector<fs::path> result;
    for (const auto& entry : fs::directory_iterator(source))
        if (entry.is_directory() && fs::exists(entry.path() / "meta.json")) result.push_back(entry.path());
    if (result.empty()) throw std::runtime_error("no tifxyz surface (a directory with meta.json) found");
    std::sort(result.begin(), result.end());
    return result;
}
// Adds the import's tags to those the source declares.
void addTags(Prepared& p, const std::vector<std::string>& tags)
{
    for (const auto& tag : tags)
        if (std::find(p.object.tags.begin(), p.object.tags.end(), tag) == p.object.tags.end()) p.object.tags.push_back(tag);
}
void problem(GeometryIngestReport& report, const std::string& label, const std::exception& error)
{
    report.problems.push_back(label + ": " + error.what());
}
// Describe the SourceIngestOptions repairs recorded in a prepared batch's metadata.
std::vector<std::string> repairNotices(const std::vector<Prepared>& batch, const fs::path& source)
{
    std::vector<std::string> result;
    size_t renumbered = 0;
    for (const auto& p : batch) {
        if (p.source.value("point_ids_renumbered", false)) ++renumbered;
        if (!p.source.contains("dropped_branches")) continue;
        std::string targets;
        for (const auto& branch : p.source.at("dropped_branches"))
            targets += (targets.empty() ? "" : ", ") + branch.at("branch_file").get<std::string>();
        result.push_back("fiber " + p.object.uuid + " (" + p.object.name + "): dropped " +
            std::to_string(p.source.at("dropped_branches").size()) + " branch declarations to absent files: " + targets);
    }
    if (renumbered)
        result.push_back(source.string() + ": renumbered point IDs of " + std::to_string(renumbered) +
            " collections sharing IDs; file IDs kept as source_point_id");
    return result;
}
}

std::vector<GeometrySource> prepareGeometrySource(const std::string& kind, const fs::path& source,
    const std::vector<std::string>& availableUuids, const SourceIngestOptions& options)
{
    if (options.uuidNamespace) util::canonicalUuid(*options.uuidNamespace);
    if (kind == "fiber") return formats::fibers(source, availableUuids, options);
    if (kind == "surface") return {surface(source, options.uuidNamespace)};
    if (kind == "point_collection") return collections(source, options);
    if (kind == "umbilicus") return {formats::umbilicus(source)};
    throw std::invalid_argument("unsupported batch geometry kind: " + kind);
}

GeometryIngestReport ingestRegisteredGeometry(ObjectStore& db, const std::optional<fs::path>& datasetRoot,
    const std::vector<std::string>& objectUuids, const util::ProgressCallback& progress,
    const std::string& coordinateContext)
{
    geometryCoordinates(Json::parse(coordinateContext));
    GeometryIngestReport report;
    std::vector<ObjectRecord> objects;
    std::map<std::string, Expected> expectations;
    {
        auto read = db.read();
        if (objectUuids.empty()) {
            for (const char* kind : {"surface", "fiber", "point_collection", "track"}) {
                auto batch = db.objectsByKind(read, kind); objects.insert(objects.end(), batch.begin(), batch.end());
            }
        } else {
            std::set<std::string> seen;
            for (const auto& id : objectUuids) {
                const auto object = db.objectByUuid(read, id);
                if (!object) report.problems.push_back(id + ": object not found");
                else if (seen.insert(object->uuid).second) objects.push_back(*object);
            }
        }
        for (const auto& object : objects) expectations[object.uuid] = expectedAt(db, read, object.uuid);
    }
    std::map<fs::path, std::vector<Prepared>> pclCache;
    std::map<fs::path, std::unique_ptr<PackedTrackStore>> trackCache;
    std::vector<Prepared> prepared;
    for (size_t i = 0; i < objects.size(); ++i) {
        const auto& object = objects[i];
        util::reportProgress(progress, "ingesting geometry", i, objects.size(), object.uuid);
        try {
            const auto e = expectations.at(object.uuid);
            Prepared p;
            if (object.kind == "track") {
                if (!object.track) throw std::runtime_error("track detail missing");
                std::optional<fs::path> path;
                { auto read = db.read(); path = db.resolveStoragePath(read, object.uuid, datasetRoot); }
                if (!path) throw std::runtime_error("track source is unavailable");
                const auto packed = resolvePackedTrackStore(*path);
                auto& store = trackCache[packed];
                if (!store) store = std::make_unique<PackedTrackStore>(packed);
                const auto id = detail::trackSourceId(object.track->externalKey);
                const auto found = std::lower_bound(store->sourceIds().begin(), store->sourceIds().end(), id);
                if (found == store->sourceIds().end() || *found != id) throw std::runtime_error("track source ID missing");
                p = track(*store, found - store->sourceIds().begin(), object);
                if (fs::exists(packed / "metadata.json")) p.source = readJson(packed / "metadata.json");
            } else if (object.storageKind == "url") {
                // Remote tifxyz: fetched once, decoded here, then held by the store.
                if (object.kind != "surface" || !formats::isRemoteSource(object.storageRef))
                    throw std::runtime_error("remote sources are tifxyz surfaces at http(s):// or s3:// URLs");
                p = formats::readRemoteSurfaceGeometry(object.storageRef);
                // The registration, not the remote meta.json, is the identity.
                p.object.uuid = object.uuid;
            } else {
                std::optional<fs::path> path;
                { auto read = db.read(); path = db.resolveStoragePath(read, object.uuid, datasetRoot); }
                if (!path) throw std::runtime_error("source not found by UUID");
                if (object.kind == "surface") p = surface(*path);
                else if (object.kind == "fiber") p = fiber(*path);
                else if (object.kind == "point_collection") {
                    if (!pclCache.contains(*path)) pclCache[*path] = collections(*path);
                    auto& collections = pclCache.at(*path);
                    const auto found = std::find_if(collections.begin(), collections.end(), [&](const auto& c) { return c.object.uuid == object.uuid; });
                    if (found == collections.end()) throw std::runtime_error("collection disappeared");
                    p = std::move(*found);
                } else throw std::runtime_error("unsupported object kind");
                if (p.object.uuid != object.uuid) throw std::runtime_error("source UUID changed during ingestion");
            }
            expectations[p.object.uuid] = e; prepared.push_back(std::move(p));
        } catch (const std::exception& error) { problem(report, object.uuid, error); }
    }
    if (report.problems.empty()) {
        try { ingestBatch(directCommit(db), std::move(prepared), expectations, report, coordinateContext, true); }
        catch (const std::exception& error) { problem(report, "batch", error); }
    }
    util::reportProgress(progress, "ingesting geometry", objects.size(), objects.size());
    return report;
}

namespace {
// Where ingestion reads and commits: one checked request per commit.
struct IngestTarget {
    std::function<void(const std::function<void(const StoreReader&)>&)> read;
    std::function<TransactionRequest()> newRequest;
    std::function<TransactionReceipt(const TransactionRequest&)> submit;
    // Stops before the next surface or track, or before a batch commits.
    std::function<bool()> cancelled;
};

// Ends ingestion at a failure that is not the source's (stopOnInfrastructureError).
struct Stopped {};
// Reports the failure of the step `label`. A rejected source is a problem of
// that source. Any other failure is the store's: a problem as well, unless the
// options stop ingestion at it.
void failed(GeometryIngestReport& report, const SourceIngestOptions& options, const std::string& label,
    const std::exception& error)
{
    if (const auto* exists = dynamic_cast<const GeometryIdentitiesExist*>(&error))
        report.existing.insert(report.existing.end(), exists->uuids.begin(), exists->uuids.end());
    if (dynamic_cast<const GeometrySourceRejected*>(&error) || !options.stopOnInfrastructureError) {
        problem(report, label, error);
        return;
    }
    report.fatalError = label + ": " + error.what();
    throw Stopped{};
}
// A step that only reads and decodes source files or the caller's request:
// whatever fails there rejects the source.
template <class Step> auto fromSource(Step&& step)
{
    try { return step(); }
    catch (const GeometrySourceRejected&) { throw; }
    catch (const std::exception& error) { throw GeometrySourceRejected(error.what()); }
}

// Rows of the packed store to ingest, in store order: all of them, or those
// whose z span (stored ZYX coordinates) intersects [first, second).
std::vector<size_t> selectTrackRows(const PackedTrackStore& store,
    const std::optional<std::pair<int64_t, int64_t>>& range, unsigned threads)
{
    const size_t tracks = store.sourceIds().size();
    std::vector<size_t> rows;
    if (!range) {
        rows.resize(tracks);
        for (size_t i = 0; i < tracks; ++i) rows[i] = i;
        return rows;
    }
    if (range->first >= range->second) throw GeometrySourceRejected("track z range is empty");
    std::vector<char> keep(tracks, 0);
    const auto offsets = store.offsets();
    const auto coordinates = store.coordinates();
    parallelFor(tracks, threads, [&](size_t row) {
        if (offsets[row] == offsets[row + 1]) return;
        int64_t lo = std::numeric_limits<int64_t>::max(), hi = std::numeric_limits<int64_t>::min();
        for (auto i = offsets[row]; i < offsets[row + 1]; ++i) {
            const int64_t z = coordinates[3 * size_t(i)];
            lo = std::min(lo, z); hi = std::max(hi, z);
        }
        keep[row] = lo < range->second && hi >= range->first;
    });
    for (size_t i = 0; i < tracks; ++i) if (keep[i]) rows.push_back(i);
    return rows;
}

void commitBatch(const IngestTarget& target, std::vector<Prepared> batch, GeometryIngestReport& report,
    const std::string& coordinateContext)
{
    const auto count = int64_t(batch.size());
    std::vector<std::string> created;
    for (const auto& p : batch) created.push_back(detail::sourceUuid(p.object.uuid));
    auto request = target.newRequest();
    target.read([&](const StoreReader& reader) {
        // Identities the store already has (including retired and deleted
        // objects) reject the whole batch, listing every clash.
        std::vector<std::string> clashes;
        for (const auto& uuid : created)
            if (reader.currentObject(uuid)) clashes.push_back(uuid);
        if (!clashes.empty()) throw GeometryIdentitiesExist(std::move(clashes));
        // Checked here as well as where the batch is applied: a hosted store's
        // refusal would not come back as the source's. Deleted identities,
        // which the batch would report first, still are.
        for (const auto& p : batch)
            if (detail::hasAllocatedIdsKey(p.source)) {
                for (const auto& uuid : created)
                    if (reader.currentObject(uuid, true)) clashes.push_back(uuid);
                if (!clashes.empty()) throw GeometryIdentitiesExist(std::move(clashes));
                throw GeometrySourceRejected("allocated point IDs cannot be given to an ingested source");
            }
        addIngestOperation(request, reader, std::move(batch), coordinateContext);
    });
    TransactionReceipt receipt;
    // The request expects every new object absent and every existing endpoint
    // at the version read: a conflict is the store changing under the source.
    try { receipt = target.submit(request); }
    catch (const TransactionConflict& conflict) { throw GeometrySourceRejected(conflict.what()); }
    // The new objects, then the relationships their sources declare.
    report.ingested += count; report.edgesImported += int64_t(receipt.created.size()) - count;
    report.uuids.insert(report.uuids.end(), created.begin(), created.end());
}

void ingestSource(GeometryIngestReport& report, const IngestTarget& target, const std::string& kind,
    const fs::path& source, const util::ProgressCallback& progress, const std::string& coordinateContext,
    const std::vector<std::string>& tags, const SourceIngestOptions& options)
try {
    auto one = [&](Prepared p) {
        std::vector<Prepared> batch;
        batch.push_back(std::move(p));
        commitBatch(target, std::move(batch), report, coordinateContext);
    };
    try {
        fromSource([&] {
            geometryCoordinates(Json::parse(coordinateContext));
            if (options.uuidNamespace) util::canonicalUuid(*options.uuidNamespace);
            return 0;
        });
        if (kind == "track") {
            const auto packed = fromSource([&] { return resolvePackedTrackStore(source); });
            const auto store = fromSource([&] { return std::make_unique<PackedTrackStore>(packed); });
            std::map<std::string, ObjectRecord> existing;
            std::set<std::string> refs;
            target.read([&](const StoreReader& reader) {
                ObjectSelection tracks; tracks.kind = "track"; tracks.includeRetired = true;
                for (const auto& object : reader.selectObjects(tracks)) {
                    if (!object.track) continue;
                    const auto path = reader.resolveStoragePath(object.uuid);
                    if (!path) continue;
                    std::error_code error;
                    if (fs::weakly_canonical(*path, error) == packed && !error) {
                        refs.insert(path->string()); existing.emplace(object.track->externalKey, object);
                    }
                }
            });
            if (refs.size() > 1) throw GeometrySourceRejected("track dataset registered under multiple aliases");
            const auto ref = refs.empty() ? packed.string() : *refs.begin();
            const auto threads = std::max(1u, options.trackThreads);
            const auto rows = selectTrackRows(*store, options.trackZRange, threads);
            // Read once: every track of the store carries the same source metadata.
            const auto metadata = fromSource([&] {
                return fs::exists(packed / "metadata.json") ? std::optional<Json>(readJson(packed / "metadata.json"))
                                                            : std::nullopt;
            });
            auto record = [&](size_t row) {
                const auto key = std::to_string(store->sourceIds()[row]);
                if (const auto found = existing.find(key); found != existing.end()) return found->second;
                ObjectRecord object;
                object.uuid = util::newUuid(); object.kind = "track"; object.name = key;
                object.storageKind = "dataset"; object.storageRef = ref;
                object.track = TrackDetail{}; object.track->datasetRef = ref; object.track->externalKey = key;
                return object;
            };
            auto decode = [&](size_t row, ObjectRecord object) {
                auto p = track(*store, row, std::move(object));
                if (metadata) p.source = *metadata;
                addTags(p, tags);
                return p;
            };
            const size_t batchSize = std::max<size_t>(1, options.trackBatchSize);
            size_t done = 0;
            for (; done < rows.size() && !target.cancelled(); ) {
                const auto count = std::min(batchSize, rows.size() - done);
                util::reportProgress(progress, "ingesting tracks", done, rows.size(),
                                     std::to_string(store->sourceIds()[rows[done]]));
                // Identities are drawn in row order on this thread; decoding runs in parallel.
                std::vector<ObjectRecord> objects;
                objects.reserve(count);
                for (size_t i = 0; i < count; ++i) objects.push_back(record(rows[done + i]));
                std::vector<std::optional<Prepared>> prepared(count);
                std::vector<std::string> errors(count);
                parallelFor(count, threads, [&](size_t i) {
                    try { prepared[i] = decode(rows[done + i], objects[i]); }
                    catch (const std::exception& error) { errors[i] = error.what(); }
                });
                std::vector<Prepared> batch;
                std::vector<size_t> members;
                for (size_t i = 0; i < count; ++i) {
                    if (!prepared[i]) {
                        failed(report, options, std::to_string(store->sourceIds()[rows[done + i]]),
                               GeometrySourceRejected(errors[i]));
                        continue;
                    }
                    batch.push_back(std::move(*prepared[i])); members.push_back(i);
                }
                auto keyOf = [&](size_t i) { return std::to_string(store->sourceIds()[rows[done + i]]); };
                if (batch.size() == 1) {
                    try { one(std::move(batch.front())); }
                    catch (const std::exception& error) { failed(report, options, keyOf(members.front()), error); }
                } else if (batch.size() > 1) {
                    // One transaction for the batch. If the store rejects it, retry track by
                    // track, so each track is committed or reported on its own as before.
                    try { commitBatch(target, std::move(batch), report, coordinateContext); }
                    catch (const GeometrySourceRejected&) {
                        for (const auto i : members) {
                            try { one(decode(rows[done + i], objects[i])); }
                            catch (const std::exception& error) { failed(report, options, keyOf(i), error); }
                        }
                    } catch (const std::exception& error) {
                        for (const auto i : members) failed(report, options, keyOf(i), error);
                    }
                }
                done += count;
            }
            report.cancelled = done < rows.size();
            util::reportProgress(progress, "ingesting tracks", done, rows.size());
        } else if (kind == "surface") {
            // Surfaces have no native relationships among themselves: each commits on its own.
            const auto directories = fromSource([&] { return surfaceDirectories(source); });
            size_t i = 0;
            for (; i < directories.size() && !target.cancelled(); ++i) {
                const auto& directory = directories[i];
                util::reportProgress(progress, "ingesting surfaces", i, directories.size(), directory.filename().string());
                try {
                    auto prepared = fromSource([&] { return surface(directory, options.uuidNamespace); });
                    addTags(prepared, tags);
                    one(std::move(prepared));
                } catch (const std::exception& error) { failed(report, options, directory.string(), error); }
            }
            report.cancelled = i < directories.size();
            util::reportProgress(progress, "ingesting surfaces", directories.size(), directories.size());
        } else {
            std::vector<std::string> available;
            target.read([&](const StoreReader& reader) {
                ObjectSelection objects; objects.kind = kind;
                for (const auto& object : reader.selectObjects(objects, std::vector<std::string>{"uuid"}))
                    available.push_back(object.uuid);
            });
            auto batch = fromSource([&] { return prepareGeometrySource(kind, source, available, options); });
            for (auto& p : batch) addTags(p, tags);
            const auto notices = repairNotices(batch, source);
            // The batch commits whole or not at all.
            if (target.cancelled()) { report.cancelled = true; return; }
            commitBatch(target, std::move(batch), report, coordinateContext);
            report.notices.insert(report.notices.end(), notices.begin(), notices.end());
        }
    } catch (const std::exception& error) { failed(report, options, source.string(), error); }
} catch (const Stopped&) {}
}

GeometryIngestReport ingestGeometrySource(ObjectStore& db, const std::string& kind, const fs::path& source,
    const util::ProgressCallback& progress, const std::string& coordinateContext, const std::vector<std::string>& tags,
    const SourceIngestOptions& options)
{
    IngestTarget target;
    target.read = [&](const auto& fn) { auto txn = db.read(); fn(LocalStoreReader(db, txn)); };
    target.newRequest = [&] {
        TransactionRequest request;
        StoreStatus current;
        { auto txn = db.read(); current = db.status(txn); }
        request.requestUuid = util::newUuid(); request.storeUuid = current.storeUuid;
        request.generation = current.generation; request.author = db.author();
        return request;
    };
    target.submit = [&](const TransactionRequest& request) { return db.submit(request); };
    target.cancelled = [] { return false; };
    GeometryIngestReport report;
    ingestSource(report, target, kind, source, progress, coordinateContext, tags, options);
    return report;
}

GeometryIngestReport ingestGeometrySource(ObjectStoreSession& session, const AttachmentIdentity& attachment,
    const std::string& kind, const fs::path& source, const util::ProgressCallback& progress,
    const std::string& coordinateContext, const std::vector<std::string>& tags, const SourceIngestOptions& options,
    const std::atomic_bool* cancel)
{
    GeometryIngestReport report;
    if (!session.writable(attachment)) {
        const std::string error = "object store: ingestion needs a writable attachment";
        if (!options.stopOnInfrastructureError) throw std::invalid_argument(error);
        report.fatalError = error;
        return report;
    }
    IngestTarget target;
    target.read = [&](const auto& fn) {
        session.readStore(attachment, [&](const StoreReader& reader, const auto&) { fn(reader); });
    };
    target.newRequest = [&] { return session.newRequest(attachment); };
    target.submit = [&](const TransactionRequest& request) { return session.submit(attachment, request); };
    target.cancelled = [&] { return !session.current(attachment) || (cancel && cancel->load()); };
    ingestSource(report, target, kind, source, progress, coordinateContext, tags, options);
    return report;
}

std::string importSurfaceChannel(ObjectStore& db, WriteTxn& txn, const std::string& objectUuid,
    const std::string& name, const fs::path& tiff)
{
    const auto current = db.currentGeometry(txn, objectUuid);
    if (!current || current->kind != "surface") throw std::invalid_argument("channel import requires a stored surface: " + objectUuid);
    return db.updateSurfaceChannels(txn, objectUuid, {formats::surfaceChannel(name, tiff)}, {}, current->uuid);
}
} // namespace vc::objects
