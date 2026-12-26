#include <vc_object_store/objects/StoreReader.hpp>
#include <vc_object_store/objects/TransactionJson.hpp>
#include <vc_object_store/objects/VolumeTransforms.hpp>
#include <vc_object_store/objects/ObjectCollection.hpp>
#include <utility>
// The VC3D surface catalog over a real object store: rows of the current
// volume's surfaces kept current from commit events, opening a surface in the
// volume's voxels, and record edits (tags, name, retire).
#include "SurfaceCatalog.hpp"
#include "vc/core/util/SurfaceArea.hpp"
#include "vc/core/util/StoreSurfaces.hpp"
#include "segmentation/SurfaceCorrections.hpp"
#include "segmentation/SurfaceStoreEdit.hpp"
#include "segmentation/SurfaceGridEdit.hpp"
#include "overlays/SurfaceRotationTransform.hpp"
#include "segmentation/SegmentationUndoHistory.hpp"
#include "SessionDrafts.hpp"
#ifdef VC3D_TEST_HOSTED
#include <vc_object_store/server/Server.hpp>
#endif
#include "vc/core/PointCollections.hpp"
#include "vc/core/StoredCollection.hpp"
#include <vc_object_store/geometry/Geometry.hpp>
#include <vc_object_store/store/GeometryViews.hpp>
#include <vc_object_store/objects/GeometryCoordinates.hpp>
#include <vc_reader/catalog.hpp>
#include <vc_reader/registrations.hpp>
#include "VolumeRegistrations.hpp"
#include "vc/core/types/Volume.hpp"
#include <nlohmann/json.hpp>
#include <vc_reader/zarr.hpp>
#include <vc_reader/zarr_write.hpp>
#include <filesystem>
#include <fstream>
#include "vc/core/util/QuadSurface.hpp"
#include "vc/tracer/Tracer.hpp"
#include <vc_object_store/Uuid.hpp>
#include <QCoreApplication>
#include <QElapsedTimer>
#include <QTemporaryDir>
#include <QThread>
#include <iostream>
#include <set>

namespace fs = std::filesystem;
using namespace vc::objects;

namespace {
void require(bool value, const char* message)
{
    if (!value) throw std::runtime_error(message);
}
// A new surface `record` (its uuid expected absent) holding `geometry`, in one checked request.
void storeSurface(ObjectStoreSession& session, const AttachmentIdentity& attachment, const ObjectRecord& record,
                  const GeometryData& geometry)
{
    auto request = session.newRequest(attachment);
    request.expectedObjects = {{record.uuid, std::nullopt}};
    request.operations.push_back(CreateObjectOp{objectRecordJson(record)});
    request.operations.push_back(PutGeometryOp{record.uuid, geometry, {}});
    session.submit(attachment, request);
}

void checkSelectedRegionInput(const fs::path& directory)
{
    const auto path = directory / "selected-region.vcobj";
    OpenOptions open; open.author = "selected-region-test";
    { auto store = ObjectStore::create(path, open); }
    auto session = std::make_shared<ObjectStoreSession>();
    const auto attachment = session->attach(path, open);
    const auto grid = [](float z) {
        return vc::geometry::Surface{2, 2, {1, 1}, {{0,0,z}, {2,0,z}, {0,2,z}, {2,2,z}}};
    };
    ObjectRecord a; a.uuid = util::newUuid(); a.kind = "surface";
    a.meta = nlohmann::json{{"coordinates", volumeCoordinates("vol", 1)}}.dump();
    ObjectRecord b = a; b.uuid = util::newUuid();
    storeSurface(*session, attachment, a, vc::geometry::encode(grid(1)));
    storeSurface(*session, attachment, b, vc::geometry::encode(grid(2)));
    session->setDraft(a.uuid, grid(4), volumeCoordinates("vol", 1));
    session->setDraft(b.uuid, grid(6), volumeCoordinates("vol", 1));
    RegionSlice slice;
    slice.origin = {0, 1, 0}; slice.u = {1, 0, 0}; slice.v = {0, 0, 1}; slice.normal = {0, 1, 0};
    slice.localBounds = {-1, -1, -1, 3, 10, 1};
    RegionOptions options; options.uuids = {a.uuid, b.uuid};
    SurfaceCatalog::RegionInput input{session, {attachment}, {"vol", 1}, options,
        {{a.uuid, std::make_shared<ResidentSurface>(grid(8))}}};
    const auto zFor = [](const auto& result, const auto& uuid, double z) {
        return std::any_of(result.runs.begin(), result.runs.end(), [&](const auto& run) {
            return run.objectUuid == uuid && !run.points.empty() && std::abs(run.points.front()[2] - z) < 1e-5;
        });
    };
    auto result = input.region(slice);
    require(result.complete && result.runs.size() == 2 && zFor(result, a.uuid, 8) && zFor(result, b.uuid, 6),
            "one query preserves displayed geometry over drafts, and drafts over stored heads");
    session->clearDraft(b.uuid);
    result = input.region(slice);
    require(result.runs.size() == 2 && zFor(result, b.uuid, 2), "the same input queries stored geometry without a draft");
    input.options.uuids = {a.uuid};
    result = input.region(slice);
    require(result.runs.size() == 1 && zFor(result, a.uuid, 8), "resident-only input never queries all stored surfaces");
    auto changed = input;
    changed.displayed[a.uuid] = std::make_shared<ResidentSurface>(grid(9));
    require(zFor(changed.region(slice), a.uuid, 9) && zFor(input.region(slice), a.uuid, 8),
            "same-UUID selection changes do not mutate an in-flight input's displayed geometry");
    result = input.region(slice, [] { return true; });
    require(!result.complete && result.runs.empty(), "cancelled selected queries cannot install geometry");
    input.displayed.clear(); input.options.uuids = std::vector<std::string>{};
    require(input.region(slice).runs.empty(), "an empty selection stays empty");
}

void checkCorrectionSnapshots(const fs::path& directory)
{
    SurfaceCatalog::Crossings crossings;
    crossings.requireComplete();
    auto rejectsIncomplete = [&] {
        bool rejected = false;
        try { crossings.requireComplete(); } catch (const std::runtime_error&) { rejected = true; }
        require(rejected, "partial/remote surface queries cannot be used for persistent annotations");
    };
    crossings.complete = false;
    rejectsIncomplete();
    crossings.complete = true;
    crossings.remote.emplace_back(AttachmentIdentity{}, util::newUuid());
    rejectsIncomplete();
    for (const bool history : {false, true}) for (const bool referenced : {false, true}) {
        std::string phase = "loaded corrections";
        try {
        OpenOptions options; options.author = "correction-test"; options.history = history ? HistoryMode::On : HistoryMode::Off;
        const auto path = directory / (std::string("corrections-") + std::to_string(history) + std::to_string(referenced) + ".vcobj");
        { auto store = ObjectStore::create(path, options); }
        ObjectStoreSession session;
        auto attachment = session.attach(path, options);
        ObjectRecord surface; surface.uuid = util::newUuid(); surface.kind = "surface";
        surface.meta = nlohmann::json{{"coordinates", volumeCoordinates("volume", 1)}}.dump();
        auto request = session.newRequest(attachment);
        request.expectedObjects[surface.uuid] = std::nullopt;
        request.operations.push_back(CreateObjectOp{objectRecordJson(surface)});
        request.operations.push_back(PutGeometryOp{surface.uuid,
            vc::geometry::encode(vc::geometry::Surface{2, 2, {1, 1}, {{0,0,1}, {1,0,1}, {0,1,1}, {1,1,1}}}), {}});
        session.submit(attachment, request);
        auto first = vc3d::corrections::read(session, attachment, surface.uuid);
        std::map<uint64_t, nlohmann::json> data{{1, {{"uuid", util::newUuid()}, {"name", "fix"},
            {"points", {{"7", {{"p", {1., 2., 3.}}}}}}}}};
        vc3d::corrections::write(session, attachment, first, data, {"volume"});
        if (referenced) {
            session.detach(attachment);
            { auto base = ObjectStore::open(path, options); auto txn = base.write(); base.seal(txn); txn.commit(); }
            const auto overlay = fs::path(path.string() + ".overlay");
            { auto collection = ObjectCollection::create(overlay, {path}, options); }
            attachment = session.attach(overlay, options);
        }
        first = vc3d::corrections::read(session, attachment, surface.uuid);
        const auto unchangedOwner = first.baseline.owner;
        const auto unchangedCommit = first.baseline.snapshot.commitSequence;
        vc3d::corrections::write(session, attachment, first, first.collections, {"volume"});
        require(first.baseline.owner == unchangedOwner && first.baseline.snapshot.commitSequence == unchangedCommit,
                "no-op correction save preserves ownership and the loaded commit baseline");
        auto pending = first.collections;
        pending.at(1)["points"]["7"]["p"] = {2., 3., 4.};
        bool failedSave = false;
        try { vc3d::corrections::write(session, attachment, first, pending, {"volume", 0}); }
        catch (const std::exception&) { failedSave = true; }
        require(failedSave && first.baseline.owner == unchangedOwner && first.collections != pending,
                "failed correction persistence retains the loaded baseline for retry");
        // Editing restart must save successfully before reloading this data.
        vc3d::corrections::write(session, attachment, first, pending, {"volume"});
        first = vc3d::corrections::read(session, attachment, surface.uuid);
        require(first.collections == pending, "successful retry then reload preserves previously unsaved correction edits");
        auto stale = vc3d::corrections::read(session, attachment, surface.uuid);
        data.at(1)["points"]["7"]["p"] = {4., 5., 6.};
        vc3d::corrections::write(session, attachment, first, data, {"volume"});
        const auto staleOwner = stale.baseline.owner;
        const auto staleCommit = stale.baseline.snapshot.commitSequence;
        const auto savedCollections = vc3d::corrections::read(session, attachment, surface.uuid).collections;
        vc3d::corrections::write(session, attachment, stale, stale.collections, {"volume"});
        require(stale.baseline.owner == staleOwner && stale.baseline.snapshot.commitSequence == staleCommit &&
                vc3d::corrections::read(session, attachment, surface.uuid).collections == savedCollections,
                "unchanged stale UI requests no write and does not refresh its loaded baseline");
        auto staleEdit = stale.collections;
        staleEdit.at(1)["points"]["7"]["p"] = {7., 8., 9.};
        bool rejected = false;
        try { vc3d::corrections::write(session, attachment, stale, staleEdit, {"volume"}); }
        catch (const TransactionConflict&) { rejected = true; }
        require(rejected, "JSON correction editing retains the loaded object references");
        stale = first;
        data.emplace(2, nlohmann::json{{"uuid", util::newUuid()}, {"name", "new"}, {"points", nlohmann::json::object()}});
        vc3d::corrections::write(session, attachment, first, data, {"volume"});
        rejected = false;
        try { vc3d::corrections::write(session, attachment, stale, {}, {"volume"}); }
        catch (const TransactionConflict&) { rejected = true; }
        const auto remaining = vc3d::corrections::read(session, attachment, surface.uuid).collections.size();
        if (!rejected || remaining != 2)
            throw std::runtime_error("stale correction membership guard: history=" + std::to_string(history) +
                " referenced=" + std::to_string(referenced) + " rejected=" + std::to_string(rejected) + " remaining=" + std::to_string(remaining));
        stale = first;
        vc3d::corrections::write(session, attachment, first, {}, {"volume"});
        staleEdit = stale.collections;
        staleEdit.at(1)["points"]["7"]["p"] = {7., 8., 9.};
        rejected = false;
        try { vc3d::corrections::write(session, attachment, stale, staleEdit, {"volume"}); }
        catch (const TransactionConflict&) { rejected = true; }
        require(rejected, "a stale editor cannot resurrect removed corrections");
        require(vc3d::corrections::read(session, attachment, surface.uuid).collections.empty(), "receipt baseline supports subsequent saves");

        // The two editors and growth evidence share one loaded baseline: own
        // writes advance it; an unrelated external write must not be hidden.
        auto sharedSession = std::shared_ptr<ObjectStoreSession>(&session, [](auto*) {});
        phase = "coordinated surface save";
        const auto opened = SurfaceCatalog::open(sharedSession, attachment, {"volume", 1}, surface.uuid);
        SurfaceStoreEdit editor(sharedSession, opened.pin, opened.view);
        auto coordinated = vc3d::corrections::read(session, attachment, surface.uuid);
        editor.watchAttachedCollections(coordinated.baseline);
        (*opened.surface->rawPointsPtr())(0,0)[2] += 1;
        editor.save(*opened.surface, {0,0,2,2});
        data = {{1, {{"uuid", util::newUuid()}, {"name", "coordinated"},
            {"points", {{"7", {{"p", {1., 2., 3.}}}}, {"8", {{"p", {4., 5., 6.}}}}}}}}};
        vc3d::corrections::write(session, attachment, coordinated, data, {"volume"}, &editor);
        require(editor.pin().reference() == coordinated.baseline.owner, "correction write repins the surface editor");
        phase = "coordinated correction removal";
        data.at(1)["points"].erase("8");
        vc3d::corrections::write(session, attachment, coordinated, data, {"volume"}, &editor);
        (*opened.surface->rawPointsPtr())(0,0)[2] += 1;
        phase = "surface save after corrections";
        editor.save(*opened.surface, {0,0,2,2});
        phase = "coordinated growth evidence";
        vc3d::corrections::GrowthAnnotation annotation; annotation.surfaceUuid = surface.uuid;
        vc3d::corrections::writeGrowthAnnotation(session, attachment, annotation, {"volume"}, &editor);
        data.at(1)["points"]["7"]["p"] = {2., 3., 4.};
        vc3d::corrections::write(session, attachment, coordinated, data, {"volume"}, &editor);

        const auto reloaded = vc3d::corrections::read(session, attachment, surface.uuid);
        phase = "retained point append";
        PointCollections reopened;
        auto unanchored = reloaded.collections.at(1);
        require(reopened.replaceUnanchoredCollections({unanchored}), "reopen point collection");
        for (const auto& collection : reloaded.baseline.collections) reopened.reservePointIds(collection.nextPointId);
        reopened.addPoint("coordinated", {7,8,9});
        const auto& points = reopened.getAllCollections().begin()->second.points;
        const auto newId = std::max_element(points.begin(), points.end(), [](const auto& a, const auto& b) { return a.first < b.first; })->first;
        require(newId > 8, "reopening after deletion does not reuse a retained structural ID");
        auto appended = reloaded;
        auto appendData = reloaded.collections;
        appendData.at(1)["points"][std::to_string(newId)] = {{"p", {7.,8.,9.}}};
        vc3d::corrections::write(session, attachment, appended, appendData, {"volume"});
        data.at(1)["points"]["7"]["p"] = {3., 4., 5.};
        rejected = false;
        try { vc3d::corrections::write(session, attachment, coordinated, data, {"volume"}, &editor); }
        catch (const TransactionConflict&) { rejected = true; }
        require(rejected, "coordinated editor never refreshes away another writer's edit");
        if (history) {
            phase = "historical evidence";
            attachDocument(session, attachment, surface.uuid, {{"records", {{{"p", {1.,2.,3.}}, {"value", 1}}}}},
                {"result", "records", "p"}, "results", volumeCoordinates("volume", 1));
            auto evidence = attachedCollections(session, attachment, surface.uuid, "result");
            const auto oldOwner = evidence.owner;
            evidence.collections.front().annotations[0]["value"] = 2;
            replaceAttachedCollections(session, attachment, evidence, evidence.collections, volumeCoordinates("volume", 1));
            require(attachedDocument(session, attachment, oldOwner, "result")->at("records")[0]["value"] == 1,
                    "historical owner resolves historical attached evidence");
            const auto currentEvidence = attachedDocument(session, attachment, evidence.owner, "result");
            const auto actual = attachedCollections(session, attachment, surface.uuid, "result");
            if (!currentEvidence || currentEvidence->at("records")[0]["value"] != 2)
                throw std::runtime_error("current owner resolves updated attached evidence (old owner v" + std::to_string(oldOwner.version) +
                    ", new v" + std::to_string(evidence.owner.version) + ", actual=" + actual.collections.front().annotations.dump() +
                    ", document=" + (currentEvidence ? currentEvidence->dump() : "missing") + ")");
            require(attachedDocument(session, attachment, surface.uuid, "result") == currentEvidence,
                    "UUID-only document reads keep their current-head semantics");
        }
        phase = "coordinate dialog baseline";
        ObjectRecord prompt; prompt.uuid = util::newUuid(); prompt.kind = "surface";
        auto creation = session.newRequest(attachment);
        creation.expectedObjects[prompt.uuid] = std::nullopt;
        creation.operations = {CreateObjectOp{objectRecordJson(prompt)}};
        session.submit(attachment, creation);
        const auto shown = *session.currentObject(attachment, prompt.uuid);
        session.editCurrent(attachment, {prompt.uuid}, [](const StoreReader&, const std::string& uuid) {
            return std::vector<TransactionOperation>{SetMetaOp{uuid, "coordinates", volumeCoordinates("volume", 2).dump()}};
        });
        auto binding = session.newRequest(attachment);
        session.readStore(attachment, [&](const StoreReader& reader, const auto&) {
            editCurrentRequest(reader, binding, {prompt.uuid}, {bindCoordinatesOperation(shown.record, "volume", 3)});
        });
        expectObject(binding, shown.reference());
        rejected = false;
        try { session.submit(attachment, binding); } catch (const TransactionConflict&) { rejected = true; }
        require(rejected, "coordinate binding rejects a changed declaration after the dialog's selection");
        } catch (const std::exception& error) {
            throw std::runtime_error("history=" + std::to_string(history) + " referenced=" + std::to_string(referenced) +
                " phase=" + phase + ": " + error.what());
        }
    }
}

// A surface edited with its corrections loaded (every VC3D editing session)
// keeps saving after commits to other objects of the same store, such as a
// point collection's autosave or another surface; a change to its corrections
// still refuses the save, and the loaded corrections still ask for a reload.
void checkSavesAfterUnrelatedCommits(const fs::path& directory)
{
    for (const bool history : {false, true}) {
        std::string phase = "setup";
        try {
        OpenOptions options; options.author = "unrelated-commit-test"; options.history = history ? HistoryMode::On : HistoryMode::Off;
        const auto path = directory / (std::string("unrelated-commits-") + std::to_string(history) + ".vcobj");
        { auto store = ObjectStore::create(path, options); }
        auto session = std::make_shared<ObjectStoreSession>();
        const auto attachment = session->attach(path, options);
        const VolumeVoxels volume{"volume", 1};
        const auto grid = [](int n) {
            cv::Mat_<cv::Vec3f> points(n, n);
            for (int r = 0; r < n; ++r)
                for (int c = 0; c < n; ++c) points(r, c) = {float(c), float(r), 1.f};
            return QuadSurface(points, {1.f, 1.f});
        };
        auto initial = grid(2);
        ObjectRecord record; record.uuid = util::newUuid(); record.kind = "surface";
        record.meta = nlohmann::json{{"coordinates", volumeCoordinates("volume", 1)}}.dump();
        storeSurface(*session, attachment, record, quad_surface_geometry(initial));
        auto first = vc3d::corrections::read(*session, attachment, record.uuid);
        const std::map<uint64_t, nlohmann::json> fix{{1, {{"uuid", util::newUuid()}, {"name", "fix"},
            {"points", {{"7", {{"p", {1., 2., 3.}}}}}}}}};
        vc3d::corrections::write(*session, attachment, first, fix, volume);

        // Open and load the corrections as SegmentationModule does.
        phase = "open";
        const auto opened = SurfaceCatalog::open(session, attachment, volume, record.uuid);
        SurfaceStoreEdit editor(session, opened.pin, opened.view);
        auto corrections = vc3d::corrections::read(*session, attachment, record.uuid, opened.view);
        editor.watchAttachedCollections(corrections.baseline);
        require(corrections.baseline.collections.size() == 1, "the surface's correction is loaded");
        auto& points = *opened.surface->rawPointsPtr();
        points(0, 0)[2] = 2;
        phase = "save";
        editor.save(*opened.surface, {0, 0, 2, 2});

        phase = "save after a point collection's autosave";
        AttachedCollection seeds; seeds.uuid = util::newUuid(); seeds.name = "seeds";
        seeds.points.ids = {1}; seeds.points.points = {{5, 6, 7}};
        seeds.annotations = nlohmann::json::array({nlohmann::json::object()});
        writeVolumeCollections(*session, attachment, volume, {seeds}, {});
        points(1, 1)[2] = 3;
        editor.save(*opened.surface, {0, 0, 2, 2});

        // A resize can shift the corrections' anchors, which cannot be written now.
        phase = "growth save after another surface";
        ObjectRecord other; other.uuid = util::newUuid(); other.kind = "surface";
        other.meta = record.meta;
        storeSurface(*session, attachment, other, quad_surface_geometry(initial));
        auto grown = grid(3);
        bool rejected = false;
        try { editor.save(grown, {0, 0, 3, 3}); }
        catch (const TransactionConflict&) { rejected = true; }
        require(rejected, "a growth save after unrelated commits keeps the loaded guard");
        phase = "stored";
        const auto stored = SurfaceCatalog::open(session, attachment, volume, record.uuid).surface->rawPoints();
        require(stored.rows == 2 && stored.cols == 2 && stored(0, 0)[2] == 2 && stored(1, 1)[2] == 3,
                "every edit save after unrelated commits is stored");
        const auto attached = vc3d::corrections::read(*session, attachment, record.uuid).baseline.collections;
        require(attached.size() == 1 && attached.front().uuid == corrections.baseline.collections.front().uuid,
                "the loaded correction stays attached through the saves");

        phase = "loaded corrections after unrelated commits";
        auto edited = corrections.collections;
        edited.at(1)["points"]["7"]["p"] = {2., 3., 4.};
        rejected = false;
        try { vc3d::corrections::write(*session, attachment, corrections, edited, volume, &editor); }
        catch (const TransactionConflict&) { rejected = true; }
        require(rejected, "the surface's saves do not hide other writers' commits from its loaded corrections");

        // Attaching it versions this (local) surface, so its version pin alone
        // refuses the save; checkSavesOverInheritedCorrections covers a
        // surface whose version stays.
        phase = "save after another writer's correction";
        auto theirs = vc3d::corrections::read(*session, attachment, record.uuid);
        auto withTheirs = theirs.collections;
        withTheirs.emplace(2, nlohmann::json{{"uuid", util::newUuid()}, {"name", "theirs"},
            {"points", {{"9", {{"p", {1., 1., 1.}}}}}}});
        vc3d::corrections::write(*session, attachment, theirs, withTheirs, volume);
        points(0, 1)[2] = 5;
        rejected = false;
        try { editor.save(*opened.surface, {0, 0, 2, 2}); }
        catch (const TransactionConflict&) { rejected = true; }
        require(rejected && SurfaceCatalog::open(session, attachment, volume, record.uuid).surface->rawPoints()(0, 1)[2] == 1,
                "a save over another writer's change to the surface's corrections is refused");
        rejected = false;
        try { vc3d::corrections::write(*session, attachment, corrections, {}, volume, &editor); }
        catch (const TransactionConflict&) { rejected = true; }
        require(rejected && vc3d::corrections::read(*session, attachment, record.uuid).collections.size() == 2,
                "the editor does not remove another writer's correction");
        } catch (const std::exception& error) {
            throw std::runtime_error("unrelated commits: history=" + std::to_string(history) + " phase=" + phase + ": " + error.what());
        }
    }
}

// The same for a surface and correction inherited from a sealed base store:
// attaching another correction leaves the inherited surface's version as it
// was, so only the save's check of which corrections are attached refuses a
// save over it. Commits to other objects still do not refuse a save.
void checkSavesOverInheritedCorrections(const fs::path& directory)
{
    for (const bool history : {false, true}) {
        std::string phase = "setup";
        try {
        OpenOptions options; options.author = "inherited-corrections-test"; options.history = history ? HistoryMode::On : HistoryMode::Off;
        const auto path = directory / (std::string("inherited-corrections-") + std::to_string(history) + ".vcobj");
        { auto store = ObjectStore::create(path, options); }
        auto session = std::make_shared<ObjectStoreSession>();
        auto attachment = session->attach(path, options);
        const VolumeVoxels volume{"volume", 1};
        cv::Mat_<cv::Vec3f> grid(2, 2);
        for (int r = 0; r < 2; ++r)
            for (int c = 0; c < 2; ++c) grid(r, c) = {float(c), float(r), 1.f};
        QuadSurface initial(grid, {1.f, 1.f});
        ObjectRecord record; record.uuid = util::newUuid(); record.kind = "surface";
        record.meta = nlohmann::json{{"coordinates", volumeCoordinates("volume", 1)}}.dump();
        storeSurface(*session, attachment, record, quad_surface_geometry(initial));
        auto first = vc3d::corrections::read(*session, attachment, record.uuid);
        const std::map<uint64_t, nlohmann::json> fix{{1, {{"uuid", util::newUuid()}, {"name", "fix"},
            {"points", {{"7", {{"p", {1., 2., 3.}}}}}}}}};
        vc3d::corrections::write(*session, attachment, first, fix, volume);
        session->detach(attachment);
        { auto base = ObjectStore::open(path, options); auto txn = base.write(); base.seal(txn); txn.commit(); }
        const auto overlay = fs::path(path.string() + ".overlay");
        { auto collection = ObjectCollection::create(overlay, {path}, options); }
        attachment = session->attach(overlay, options);

        phase = "open";
        const auto opened = SurfaceCatalog::open(session, attachment, volume, record.uuid);
        SurfaceStoreEdit editor(session, opened.pin, opened.view);
        const auto corrections = vc3d::corrections::read(*session, attachment, record.uuid, opened.view);
        editor.watchAttachedCollections(corrections.baseline);
        require(corrections.baseline.collections.size() == 1, "the inherited correction is loaded");

        phase = "save after another writer's correction";
        auto theirs = vc3d::corrections::read(*session, attachment, record.uuid);
        auto withTheirs = theirs.collections;
        withTheirs.emplace(2, nlohmann::json{{"uuid", util::newUuid()}, {"name", "theirs"},
            {"points", {{"9", {{"p", {1., 1., 1.}}}}}}});
        vc3d::corrections::write(*session, attachment, theirs, withTheirs, volume);
        require(session->currentObject(attachment, record.uuid)->reference() == opened.pin.reference(),
                "attaching a correction leaves the inherited surface's version as it was");
        (*opened.surface->rawPointsPtr())(0, 0)[2] = 2;
        bool rejected = false;
        try { editor.save(*opened.surface, {0, 0, 2, 2}); }
        catch (const TransactionConflict&) { rejected = true; }
        require(rejected && SurfaceCatalog::open(session, attachment, volume, record.uuid).surface->rawPoints()(0, 0)[2] == 1,
                "a save over another writer's correction to an inherited surface is refused");
        require(vc3d::corrections::read(*session, attachment, record.uuid).collections.size() == 2,
                "the other writer's correction stays attached");

        phase = "save after a point collection's autosave";
        // Reopened, as VC3D asks after a refused save.
        const auto reopened = SurfaceCatalog::open(session, attachment, volume, record.uuid);
        SurfaceStoreEdit second(session, reopened.pin, reopened.view);
        second.watchAttachedCollections(vc3d::corrections::read(*session, attachment, record.uuid, reopened.view).baseline);
        AttachedCollection seeds; seeds.uuid = util::newUuid(); seeds.name = "seeds";
        seeds.points.ids = {1}; seeds.points.points = {{5, 6, 7}};
        seeds.annotations = nlohmann::json::array({nlohmann::json::object()});
        writeVolumeCollections(*session, attachment, volume, {seeds}, {});
        (*reopened.surface->rawPointsPtr())(1, 1)[2] = 3;
        second.save(*reopened.surface, {0, 0, 2, 2});
        require(SurfaceCatalog::open(session, attachment, volume, record.uuid).surface->rawPoints()(1, 1)[2] == 3 &&
                vc3d::corrections::read(*session, attachment, record.uuid).collections.size() == 2,
                "a save after an unrelated commit is stored and keeps both corrections");
        } catch (const std::exception& error) {
            throw std::runtime_error("inherited corrections: history=" + std::to_string(history) + " phase=" + phase + ": " + error.what());
        }
    }
}

// A registration change that moves the loaded corrections (stored in another
// volume) refuses a save, although the surface's own mapping is unchanged.
void checkSaveAfterCorrectionRegistrationChange(const fs::path& directory)
{
    OpenOptions options; options.author = "correction-registration-test";
    const auto path = directory / "correction-registration.vcobj";
    { auto store = ObjectStore::create(path, options); }
    auto session = std::make_shared<ObjectStoreSession>();
    const auto attachment = session->attach(path, options);
    const VolumeVoxels volume{"volume", 1}, other{"other", 1};
    cv::Mat_<cv::Vec3f> grid(2, 2);
    for (int r = 0; r < 2; ++r)
        for (int c = 0; c < 2; ++c) grid(r, c) = {float(c), float(r), 1.f};
    QuadSurface initial(grid, {1.f, 1.f});
    ObjectRecord record; record.uuid = util::newUuid(); record.kind = "surface";
    record.meta = nlohmann::json{{"coordinates", volumeCoordinates("volume", 1)}}.dump();
    storeSurface(*session, attachment, record, quad_surface_geometry(initial));
    const auto registration = registerVolumeTransform(*session, attachment, other.volume, volume.volume,
        VolumeAffine::identity(), "identity");
    auto first = vc3d::corrections::read(*session, attachment, record.uuid,
        SurfaceCatalog::open(session, attachment, other, record.uuid).view);
    const std::map<uint64_t, nlohmann::json> fix{{1, {{"uuid", util::newUuid()}, {"name", "fix"},
        {"points", {{"7", {{"p", {1., 1., 1.}}}}}}}}};
    vc3d::corrections::write(*session, attachment, first, fix, other);

    const auto opened = SurfaceCatalog::open(session, attachment, volume, record.uuid);
    SurfaceStoreEdit editor(session, opened.pin, opened.view);
    editor.watchAttachedCollections(vc3d::corrections::read(*session, attachment, record.uuid, opened.view).baseline);
    VolumeAffine moved; moved(0, 3) = 8;
    session->editCurrent(attachment, {registration}, [&](const StoreReader& reader, const std::string& uuid) {
        return std::vector<TransactionOperation>{UpdateObjectOp{objectRecordJson(
            volumeTransformRecord(reader.currentObject(uuid)->record, other.volume, volume.volume, moved, "moved"))}};
    });
    (*opened.surface->rawPointsPtr())(1, 1)[2] = 2;
    bool rejected = false;
    try { editor.save(*opened.surface, {0, 0, 2, 2}); }
    catch (const TransactionConflict&) { rejected = true; }
    require(rejected && SurfaceCatalog::open(session, attachment, volume, record.uuid).surface->rawPoints()(1, 1)[2] == 1,
            "a save over moved corrections is refused");
}

#ifdef VC3D_TEST_HOSTED
// The same through a hosted store, where the reads of a save are separate
// requests: another client's commits do not refuse the editor's saves, and a
// save whose outcome stays unknown (the service does not take it) and is
// settled by the next write still leaves the loaded corrections' guard where
// it was.
void checkHostedSavesAfterUnrelatedCommits(const fs::path& directory)
{
    std::string phase = "setup";
    try {
    OpenOptions options; options.author = "hosted-unrelated-commit-test";
    const auto path = directory / "hosted-unrelated-commits.vcobj";
    const VolumeVoxels volume{"volume", 1};
    const auto grid = [] {
        cv::Mat_<cv::Vec3f> points(2, 2);
        for (int r = 0; r < 2; ++r)
            for (int c = 0; c < 2; ++c) points(r, c) = {float(c), float(r), 1.f};
        return QuadSurface(points, {1.f, 1.f});
    };
    ObjectRecord record; record.uuid = util::newUuid(); record.kind = "surface";
    record.meta = nlohmann::json{{"coordinates", volumeCoordinates("volume", 1)}}.dump();
    {
        { auto store = ObjectStore::create(path, options); }
        ObjectStoreSession local;
        const auto attachment = local.attach(path, options);
        auto initial = grid();
        storeSurface(local, attachment, record, quad_surface_geometry(initial));
        auto first = vc3d::corrections::read(local, attachment, record.uuid);
        const std::map<uint64_t, nlohmann::json> fix{{1, {{"uuid", util::newUuid()}, {"name", "fix"},
            {"points", {{"7", {{"p", {1., 2., 3.}}}}}}}}};
        vc3d::corrections::write(local, attachment, first, fix, volume);
        local.detach(attachment);
    }
    server::ServerOptions serverOptions;
    auto service = std::make_unique<server::Server>(path, serverOptions);
    service->start();
    serverOptions.port = service->port();
    const auto endpoint = "http://127.0.0.1:" + std::to_string(serverOptions.port);
    HostedSessionOptions hostedOptions;
    hostedOptions.author = "hosted-unrelated-commit-test";
    hostedOptions.pollInterval = std::chrono::hours(1);
    hostedOptions.client.retries = 0;
    hostedOptions.client.connectTimeoutMs = 500;
    auto session = std::make_shared<ObjectStoreSession>();
    const auto hosted = session->attachHosted(endpoint, hostedOptions);
    session->useDraftDirectory(directory / "hosted-unrelated-commits-drafts");
    ObjectStoreSession other; // another client of the same service
    const auto theirs = other.attachHosted(endpoint, hostedOptions);

    phase = "open";
    const auto opened = SurfaceCatalog::open(session, hosted, volume, record.uuid);
    SurfaceStoreEdit editor(session, opened.pin, opened.view);
    auto corrections = vc3d::corrections::read(*session, hosted, record.uuid, opened.view);
    editor.watchAttachedCollections(corrections.baseline);
    require(corrections.baseline.collections.size() == 1, "the surface's correction is loaded");
    auto& points = *opened.surface->rawPointsPtr();

    phase = "save after another client's point collection";
    AttachedCollection seeds; seeds.uuid = util::newUuid(); seeds.name = "seeds";
    seeds.points.ids = {1}; seeds.points.points = {{5, 6, 7}};
    seeds.annotations = nlohmann::json::array({nlohmann::json::object()});
    writeVolumeCollections(other, theirs, volume, {seeds}, {});
    points(0, 0)[2] = 2;
    editor.save(*opened.surface, {0, 0, 2, 2});

    phase = "save the service does not take";
    ObjectRecord surface; surface.uuid = util::newUuid(); surface.kind = "surface"; surface.meta = record.meta;
    auto initial = grid();
    storeSurface(other, theirs, surface, quad_surface_geometry(initial));
    service.reset();
    auto busy = serverOptions;
    busy.writeQueue = 0; // every transaction is answered "busy"; reads are served
    service = std::make_unique<server::Server>(path, busy);
    service->start();
    session->refresh(hosted);
    points(1, 1)[2] = 3;
    bool failed = false;
    try { editor.save(*opened.surface, {0, 0, 2, 2}); }
    catch (const TransactionConflict&) { throw; }
    catch (const std::exception&) { failed = true; }
    require(failed && session->pendingSubmissions().size() == 1, "a save the service does not take stays pending");

    phase = "settled by a correction write";
    service.reset();
    service = std::make_unique<server::Server>(path, serverOptions);
    service->start();
    session->refresh(hosted);
    auto edited = corrections.collections;
    edited.at(1)["points"]["7"]["p"] = {2., 3., 4.};
    bool rejected = false;
    try { vc3d::corrections::write(*session, hosted, corrections, edited, volume, &editor); }
    catch (const TransactionConflict&) { rejected = true; }
    require(session->pendingSubmissions().empty(), "the pending save is settled");
    const auto stored = SurfaceCatalog::open(session, hosted, volume, record.uuid).surface->rawPoints();
    require(stored(0, 0)[2] == 2 && stored(1, 1)[2] == 3, "both saves are stored");
    require(rejected, "the settled save does not hide another client's commit from the loaded corrections");
    session->detach(hosted);
    other.detach(theirs);
    } catch (const std::exception& error) {
        throw std::runtime_error("hosted unrelated commits: phase=" + phase + ": " + error.what());
    }
}
#endif

void checkHistoryGenerationSaves(const fs::path& directory)
{
    const auto path = directory / "generation.vcobj";
    OpenOptions options; options.author = "generation-test";
    auto store = ObjectStore::create(path, options);
    auto session = std::make_shared<ObjectStoreSession>();
    const auto attachment = session->attach(path, options);
    cv::Mat_<cv::Vec3f> points(2, 2);
    for (int r = 0; r < 2; ++r)
        for (int c = 0; c < 2; ++c) points(r, c) = {float(c), float(r), 1.f};
    QuadSurface grid(points, {1.f, 1.f});
    grid.setChannel("review", cv::Mat_<uint8_t>(2, 2, uint8_t{1}));
    ObjectRecord record; record.uuid = util::newUuid(); record.kind = "surface";
    record.meta = nlohmann::json{{"coordinates", volumeCoordinates("vol", 1)}}.dump();
    storeSurface(*session, attachment, record, quad_surface_geometry(grid));
    auto opened = SurfaceCatalog::open(session, attachment, {"vol", 1}, record.uuid);
    SurfaceStoreEdit stale(session, opened.pin);
    store.startHistoryGeneration("restored backup");
    (*opened.surface->rawPointsPtr())(0, 0)[2] = 2;
    bool rejected = false;
    try { stale.save(*opened.surface, {0, 0, 2, 2}, {}); }
    catch (const TransactionConflict&) { rejected = true; }
    require(rejected, "surface opened before reset rejects edits");

    opened = SurfaceCatalog::open(session, attachment, {"vol", 1}, record.uuid);
    require(opened.pin.reference().generation != opened.pin.writeGeneration, "reopened surface retains its publication generation");
    SurfaceStoreEdit current(session, opened.pin);
    const auto publication = opened.pin.reference();
    // An explicit unchanged channel submits a no-op transaction and exercises repinning.
    session->setDraft(record.uuid, quad_surface_grid(*opened.surface), volumeCoordinates("vol", 1), attachment, publication);
    current.save(*opened.surface, {0, 0, 2, 2}, {"review"}, session->draftRevision(record.uuid));
    require(current.pin().reference() == publication, "no-op save preserves the historical reference");
    require(session->draftState(record.uuid)->saved, "no-op save records its draft as saved");
    (*opened.surface->rawPointsPtr())(0, 0)[2] = 3;
    current.save(*opened.surface, {0, 0, 2, 2}, {});
    require(current.pin().reference().version == publication.version + 1 &&
            current.pin().reference().generation == current.pin().writeGeneration, "reopened surface saves in the active generation");
    (*opened.surface->rawPointsPtr())(0, 0)[2] = 4;
    current.save(*opened.surface, {0, 0, 2, 2}, {});
    require(current.pin().reference().version == publication.version + 2, "subsequent surface saves use the new pin");

    StoreSurfaces tool(path, "generation-test");
    auto loaded = tool.load(record.uuid);
    store.startHistoryGeneration("restored again");
    (*loaded->rawPointsPtr())(0, 0)[2] = 5;
    rejected = false;
    try { tool.update(record.uuid, *loaded); }
    catch (const TransactionConflict&) { rejected = true; }
    require(rejected, "tool input opened before reset rejects edits");
    loaded = tool.load(record.uuid);
    (*loaded->rawPointsPtr())(0, 0)[2] = 6;
    require(tool.update(record.uuid, *loaded) == publication.version + 3,
            "reloaded tool input saves in the active generation");
    rejected = false;
    try { current.save(*opened.surface, {0, 0, 2, 2}, {"review"}); }
    catch (const TransactionConflict&) { rejected = true; }
    require(rejected, "a no-op save of a stale surface conflicts");
}

void checkToolMappingGuards(const fs::path& directory)
{
    for(const auto& points:{R"({"1":{"p":[1,2,3]},"01":{"p":[4,5,6]}})",R"({"1junk":{"p":[1,2,3]}})"}){
        bool rejected=false;
        try{vc::storedCollection({{"uuid",util::newUuid()},{"points",nlohmann::json::parse(points)}});}
        catch(const std::exception&){rejected=true;}
        require(rejected,"GUI collection adapter shares strict point-map decoding");
    }
    for (bool history : {false, true}) for (bool referenced : {false, true}) {
        OpenOptions options; options.author = "tool-mapping"; options.history = history ? HistoryMode::On : HistoryMode::Off;
        const auto base = directory / ("tool-mapping-" + std::to_string(history) + std::to_string(referenced) + ".vcobj");
        ObjectRecord surface; surface.uuid = util::newUuid(); surface.kind = "surface";
        surface.meta = nlohmann::json{{"coordinates", volumeCoordinates("source", 1)}}.dump();
        {
            auto source = ObjectStore::create(base, options);
            auto transaction = source.write();
            source.upsertObject(transaction, surface);
            source.putGeometry(transaction, surface.uuid, vc::geometry::encode(vc::geometry::Surface{2, 2, {1, 1},
                {{1,1,1},{2,1,1},{1,2,1},{2,2,1}}}));
            if (referenced) source.seal(transaction);
            transaction.commit();
        }
        auto path = base;
        if (referenced) {
            path = directory / (base.filename().string() + ".overlay");
            auto overlay = ObjectCollection::create(path, {base}, options);
        }
        StoreSurfaces tool(path, "mapping-test");
        const auto attachment = tool.objects().attachment();
        const auto registration = registerVolumeTransform(*tool.objects().session(), attachment,
            "source", "target", VolumeAffine::identity(), "identity");
        auto loaded = tool.load(surface.uuid, true, VolumeVoxels{"target", 1});
        std::optional<StoreStatus> before,after;
        tool.objects().session()->readStore(attachment,[&](const StoreReader& reader,const auto&){before=reader.status();});
        const auto unchanged=tool.update(surface.uuid,*loaded);
        tool.objects().session()->readStore(attachment,[&](const StoreReader& reader,const auto&){after=reader.status();});
        require(before->commitSequence==after->commitSequence,"checked no-op preserves commit sequence and ownership");
        tool.objects().session()->editCurrent(attachment,{surface.uuid},[&](const auto&,const auto&){
            return std::vector<TransactionOperation>{SetMetaOp{surface.uuid,"external","true"}};
        });
        bool staleRejected=false;
        try{tool.update(surface.uuid,*loaded);}catch(const TransactionConflict&){staleRejected=true;}
        require(staleRejected,"unchanged tool grid still validates its loaded object reference");
        loaded=tool.load(surface.uuid,true,VolumeVoxels{"target",1});
        require(tool.update(surface.uuid,*loaded)==unchanged+1,"reloaded no-op returns the selected version");
        (*loaded->rawPointsPtr())(0,0)[2] += 1;
        tool.update(surface.uuid, *loaded);
        loaded = tool.load(surface.uuid, true, VolumeVoxels{"target", 1});
        VolumeAffine moved; moved(0,3) = 10;
        tool.objects().session()->editCurrent(attachment, {registration}, [&](const StoreReader& reader, const std::string& uuid) {
            return std::vector<TransactionOperation>{UpdateObjectOp{objectRecordJson(
                volumeTransformRecord(reader.currentObject(uuid)->record, "source", "target", moved, "moved"))}};
        });
        bool rejected = false;
        try { tool.update(surface.uuid, *loaded); } catch (const TransactionConflict&) { rejected = true; }
        require(rejected, "tool edits check the mapping actually used to load the grid");
        rejected = false;
        try { tool.objects().publishArtifacts(surface.uuid, {}); } catch (const TransactionConflict&) { rejected = true; }
        require(rejected, "artifact results retain the same loaded mapping guard as geometry edits");
        loaded = tool.load(surface.uuid, true, VolumeVoxels{"target", 1});
        tool.objects().publishArtifacts(surface.uuid, {});
        auto stored = tool.load(surface.uuid);
        require((*stored->rawPointsPtr())(0,0)[2] == 2, "mapping conflict leaves surface geometry unchanged");
    }
}

void checkReferencedSurfaceSelections(const fs::path& directory)
{
    OpenOptions options; options.author = "surface-reference-test"; options.history = HistoryMode::Off;
    const auto base = directory / "surface-base.vcobj", overlay = directory / "surface-overlay.vcobj";
    ObjectVersion original, other;
    {
        auto store = ObjectStore::create(base, options);
        auto txn = store.write();
        for (auto* ref : {&original, &other}) {
            ObjectRecord record; record.kind = "surface"; record.name = "original";
            record.meta = R"({"coordinates":{"volume_uuid":"vol","scale_factor":1}})";
            const auto uuid = store.upsertObject(txn, record);
            vc::geometry::Surface grid{1, 1, {1, 1}, {{2, 4, 6}}};
            store.putGeometry(txn, uuid, vc::geometry::encode(grid));
            ref->objectUuid = uuid;
        }
        txn.commit();
        { auto read = store.read(); for (auto* ref : {&original, &other}) *ref = store.currentObjectRevision(read, ref->objectUuid)->reference(); }
        auto seal = store.write(); store.seal(seal); seal.commit();
    }
    { auto collection = ObjectCollection::create(overlay, {base}, options); }
    auto session = std::make_shared<ObjectStoreSession>();
    const auto attachment = session->attach(overlay, options);
    VolumeAffine shifted;
    shifted(0,3)=-3; shifted(2,3)=-7;
    registerVolumeTransform(*session,attachment,"vol","negative",shifted,"negative target coordinates");
    const auto translated = SurfaceCatalog::open(session,attachment,{"negative",1},original.objectUuid,original);
    require((*translated.surface->rawPointsPtr())(0,0)==cv::Vec3f(-1,4,-1) &&
            translated.surface->validMask()(0,0),
            "native materialization preserves valid negative target coordinates");
    const auto open = [&](const ObjectVersion& ref) { return SurfaceCatalog::open(session, attachment, {"vol", 1}, original.objectUuid, ref); };
    require(open(original).editable, "exact current inherited surface remains editable");
    bool rejected = false;
    try { open(other); } catch (const std::exception&) { rejected = true; }
    require(rejected, "same-number reference for a different object is rejected");
    auto wrongOwner = original; wrongOwner.storeUuid = util::newUuid(); rejected = false;
    try { open(wrongOwner); } catch (const std::exception&) { rejected = true; }
    require(rejected, "same-number reference for a different owner is rejected");
    {
        auto store = ObjectStore::open(overlay, options); auto txn = store.write();
        store.setMeta(txn, original.objectUuid, "coordinates", R"({"volume_uuid":"vol","scale_factor":2})"); txn.commit();
        auto deletion = store.write(); store.deleteObject(deletion, original.objectUuid); deletion.commit();
    }
    const auto past = open(original);
    require(!past.current && !past.editable && past.pin.reference() == original &&
            (*past.surface->rawPointsPtr())(0, 0) == cv::Vec3f(2, 4, 6),
            "deleted overlays retain exact source geometry and metadata as a read-only view");
}

// Optional real-data check: copy one stored surface, checkpoint a mask edit,
// recover it in a new session, then verify that saving preserves every XYZ.
// Tracer inpaint's support flags describe the vertices of one fill. They are
// stored with the surface, follow an Inpaint run and its Undo, and are cleared
// (in memory and in the saved revision) when the geometry they describe
// changes: a regrowth, or an edit of a flagged vertex.
void checkInpaintSupportFollowsGeometry(const fs::path& directory)
{
    const auto path = directory / "inpaint-support.vcobj";
    OpenOptions options; options.author = "inpaint-support-test";
    { auto store = ObjectStore::create(path, options); }
    auto session = std::make_shared<ObjectStoreSession>();
    const auto attachment = session->attach(path, options);
    cv::Mat_<cv::Vec3f> initial(3, 3);
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) initial(r, c) = {float(c), float(r), 10.f};
    initial(1, 1) = {-1, -1, -1};
    QuadSurface original(initial, {1.f, 1.f});
    original.setChannel("mask", original.validMask());
    ObjectRecord record; record.uuid = util::newUuid(); record.kind = "surface";
    record.meta = nlohmann::json{{"coordinates", volumeCoordinates("vol", 1)}}.dump();
    storeSurface(*session, attachment, record, quad_surface_geometry(original));

    auto opened = SurfaceCatalog::open(session, attachment, {"vol", 1}, record.uuid);
    auto& surface = *opened.surface;

    // An Inpaint run fills (1,1) and flags it unsupported.
    QuadSurface inpainted(surface.rawPoints().clone(), {1.f, 1.f});
    (*inpainted.rawPointsPtr())(1, 1) = {1.f, 1.f, 10.f};
    inpainted.setChannel("mask", inpainted.validMask());
    cv::Mat_<uint8_t> flags(3, 3, uint8_t{INPAINT_SUPPORT_NONE});
    flags(1, 1) = INPAINT_UNSUPPORTED;
    inpainted.setChannel(INPAINT_SUPPORT_CHANNEL, flags);
    const nlohmann::json summary = {{"status", "scored"}, {"filled_cells", 1}, {"unsupported_cells", 1}};
    inpainted.meta = {{INPAINT_SUPPORT_CHANNEL, summary}};
    const auto beforeInpaint = SurfaceStoreEdit::snapshotForSave(surface);
    inpainted.rawPoints().copyTo(*surface.rawPointsPtr());
    surface.invalidateCache();
    segmentation::applyGrowthChannels(surface, inpainted);
    require(surface.channel(INPAINT_SUPPORT_CHANNEL, SURF_CHANNEL_NORESIZE).at<uint8_t>(1, 1) == INPAINT_UNSUPPORTED &&
            surface.meta.at(INPAINT_SUPPORT_CHANNEL) == summary,
            "Inpaint installs its flags and summary");

    SurfaceStoreEdit edit(session, opened.pin, opened.view);
    auto saveAll = [&] {
        const auto snapshot = SurfaceStoreEdit::snapshotForSave(surface);
        edit.save(*snapshot, {0, 0, 3, 3}, snapshot->channelNames());
    };
    auto reopenFlags = [&](nlohmann::json* meta) {
        auto reopened = SurfaceCatalog::open(session, attachment, {"vol", 1}, record.uuid);
        if (meta) *meta = reopened.surface->meta;
        return cv::Mat(reopened.surface->channel(INPAINT_SUPPORT_CHANNEL, SURF_CHANNEL_NORESIZE)).clone();
    };
    saveAll();
    nlohmann::json storedMeta;
    auto stored = reopenFlags(&storedMeta);
    require(!stored.empty() && stored.at<uint8_t>(1, 1) == INPAINT_UNSUPPORTED,
            "the flags are stored with the surface");
    require(storedMeta.contains(INPAINT_SUPPORT_CHANNEL) && storedMeta.at(INPAINT_SUPPORT_CHANNEL) == summary,
            "the summary is stored with the flags");
    {
        auto recovered = SurfaceCatalog::open(session, attachment, {"vol", 1}, record.uuid);
        QuadSurface moved(surface.rawPoints().clone(), {1.f, 1.f});
        (*moved.rawPointsPtr())(1, 1)[2] = 20.f;
        moved.setChannel("mask", moved.validMask());
        SessionDrafts::restoreSurface(*recovered.surface, SessionDrafts::surfaceForDraft(moved));
        require(cv::countNonZero(recovered.surface->channel(INPAINT_SUPPORT_CHANNEL, SURF_CHANNEL_NORESIZE)) == 0 &&
                !recovered.surface->meta.contains(INPAINT_SUPPORT_CHANNEL),
                "recovering a draft that moved a flagged vertex drops its flag and the summary");
        auto resized = SurfaceCatalog::open(session, attachment, {"vol", 1}, record.uuid);
        QuadSurface grown(cv::Mat_<cv::Vec3f>(3, 4, cv::Vec3f(1.f, 1.f, 10.f)), {1.f, 1.f});
        grown.setChannel("mask", grown.validMask());
        grown.setChannel("growth_exclusions", cv::Mat_<uint8_t>(3, 4, uint8_t{0}));
        const auto grownDraft = SessionDrafts::surfaceForDraft(grown);
        require(SessionDrafts::canRestoreSurface(*resized.surface, grownDraft), "a resized draft can replace the flags");
        SessionDrafts::restoreSurface(*resized.surface, grownDraft);
        const auto resizedSupport = resized.surface->channel(INPAINT_SUPPORT_CHANNEL, SURF_CHANNEL_NORESIZE);
        require(resizedSupport.size() == cv::Size(4, 3) && cv::countNonZero(resizedSupport) == 0 &&
                !resized.surface->meta.contains(INPAINT_SUPPORT_CHANNEL),
                "recovering a resized draft drops the flags and the summary");
        auto rotated = SurfaceCatalog::open(session, attachment, {"vol", 1}, record.uuid);
        rotated.surface->rotate(37.f);
        require(cv::countNonZero(rotated.surface->channel(INPAINT_SUPPORT_CHANNEL, SURF_CHANNEL_NORESIZE)) == 0 &&
                !rotated.surface->meta.contains(INPAINT_SUPPORT_CHANNEL),
                "an oblique rotation drops the flags and the summary");
    }

    // Undo of the Inpaint restores the snapshot taken before it: no flags.
    initial.copyTo(*surface.rawPointsPtr());
    surface.invalidateCache();
    segmentation::applyGrowthChannels(surface, *beforeInpaint);
    require(cv::countNonZero(surface.channel(INPAINT_SUPPORT_CHANNEL, SURF_CHANNEL_NORESIZE)) == 0 &&
            !surface.meta.contains(INPAINT_SUPPORT_CHANNEL),
            "Undo of an Inpaint clears its flags");
    // ... and Redo-like reapplication brings them back.
    inpainted.rawPoints().copyTo(*surface.rawPointsPtr());
    surface.invalidateCache();
    segmentation::applyGrowthChannels(surface, inpainted);

    // Dragging the flagged vertex clears its flag; Undo of the drag restores it.
    std::vector<segmentation::VertexDelta> deltas{{1, 1, {1.f, 1.f, 10.f}}, {0, 0, {0.f, 0.f, 10.f}}};
    require(segmentation::clearInpaintSupport(surface, deltas), "editing a flagged vertex clears its flag");
    require(surface.channel(INPAINT_SUPPORT_CHANNEL, SURF_CHANNEL_NORESIZE).at<uint8_t>(1, 1) == INPAINT_SUPPORT_NONE &&
            deltas[0].previousInpaintSupport == INPAINT_UNSUPPORTED && deltas[1].previousInpaintSupport == 0 &&
            !surface.meta.contains(INPAINT_SUPPORT_CHANNEL),
            "the cleared flag is kept for Undo and the stale summary dropped");
    saveAll();
    stored = reopenFlags(&storedMeta);
    require(!stored.empty() && cv::countNonZero(stored) == 0,
            "the saved revision drops the edited vertex's flag");
    require(!storedMeta.contains(INPAINT_SUPPORT_CHANNEL) || storedMeta.at(INPAINT_SUPPORT_CHANNEL).is_null(),
            "the saved revision drops the stale summary");
    require(segmentation::restoreInpaintSupport(surface, deltas) &&
            surface.channel(INPAINT_SUPPORT_CHANNEL, SURF_CHANNEL_NORESIZE).at<uint8_t>(1, 1) == INPAINT_UNSUPPORTED,
            "Undo of the edit restores the flag");
    saveAll();

    // A reopened surface (flags stored, not yet loaded) regrown by the tracer:
    // the result has no flags, so the stored ones must not be inherited.
    auto regrown = SurfaceCatalog::open(session, attachment, {"vol", 1}, record.uuid);
    require(!regrown.surface->channelLoaded(INPAINT_SUPPORT_CHANNEL), "a reopened surface loads its flags on demand");
    // The tracer grew the grid by one row.
    cv::Mat_<cv::Vec3f> grownPoints(4, 3, cv::Vec3f(-1, -1, -1));
    regrown.surface->rawPoints().copyTo(grownPoints(cv::Rect(0, 0, 3, 3)));
    grownPoints(1, 1) = {1.2f, 1.f, 11.f};
    grownPoints(3, 1) = {1.f, 3.f, 10.f};
    QuadSurface grown(grownPoints, {1.f, 1.f});
    grown.setChannel("mask", grown.validMask());
    *regrown.surface->rawPointsPtr() = grown.rawPoints().clone();
    regrown.surface->invalidateCache();
    segmentation::applyGrowthChannels(*regrown.surface, grown);
    const cv::Mat inMemory = regrown.surface->channel(INPAINT_SUPPORT_CHANNEL, SURF_CHANNEL_NORESIZE);
    require(inMemory.rows == 4 && inMemory.cols == 3 && cv::countNonZero(inMemory) == 0,
            "regrowth replaces the flags in memory, at the new grid size");
    SurfaceStoreEdit regrowEdit(session, regrown.pin, regrown.view);
    const auto regrowSnapshot = SurfaceStoreEdit::snapshotForSave(*regrown.surface);
    regrowEdit.save(*regrowSnapshot, {0, 0, 3, 4}, regrowSnapshot->channelNames());
    stored = reopenFlags(&storedMeta);
    require(stored.rows == 4 && stored.cols == 3 && cv::countNonZero(stored) == 0,
            "regrowth replaces the stored flags");
    require(!storedMeta.contains(INPAINT_SUPPORT_CHANNEL) || storedMeta.at(INPAINT_SUPPORT_CHANNEL).is_null(),
            "regrowth drops the stored summary");

    // A resize of a surface with stored, unloaded flags pads them with the grid and saves.
    auto resized = SurfaceCatalog::open(session, attachment, {"vol", 1}, record.uuid);
    require(segmentation::resizeSurfaceGrid(*resized.surface, 1, 0, 0, 1), "the grid grows");
    SurfaceStoreEdit resizeEdit(session, resized.pin, resized.view);
    const auto resizeSnapshot = SurfaceStoreEdit::snapshotForSave(*resized.surface);
    resizeEdit.save(*resizeSnapshot, {0, 0, 4, 5}, resizeSnapshot->channelNames());
    stored = reopenFlags(nullptr);
    require(stored.rows == 5 && stored.cols == 4, "resized flags keep the grid's size");
}

void checkGrowthExclusionSaves(const fs::path& directory)
{
    const auto path = directory / "growth-exclusions.vcobj";
    const auto checkpoint = directory / "growth-exclusion-drafts";
    OpenOptions options; options.author = "growth-exclusion-test";
    { auto store = ObjectStore::create(path, options); }
    ObjectRecord record; record.uuid = util::newUuid(); record.kind = "surface";
    record.meta = nlohmann::json{{"coordinates", volumeCoordinates("vol", 1)}}.dump();
    {
        auto session = std::make_shared<ObjectStoreSession>();
        const auto attachment = session->attach(path, options);
        SessionDrafts drafts(session);
        require(drafts.start(checkpoint, 0), "growth drafts directory opens");
        cv::Mat_<cv::Vec3f> initial(3, 3, cv::Vec3f(-1, -1, -1));
        for (int r = 0; r < 2; ++r)
            for (int c = 0; c < 3; ++c) initial(r, c) = {float(c), float(r), 10.f};
        QuadSurface original(initial, {1.f, 1.f});
        original.setChannel("mask", original.validMask());
        storeSurface(*session, attachment, record, quad_surface_geometry(original));
        auto opened = SurfaceCatalog::open(session, attachment, {"vol", 1}, record.uuid);
        SurfaceStoreEdit edit(session, opened.pin, opened.view);

        // First replace the grid with a larger one, then grow within its existing padding.
        for (const bool sameSize : {false, true}) {
            cv::Mat_<cv::Vec3f> points(4, 3, cv::Vec3f(-1, -1, -1));
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) points(r, c) = {float(c), float(r), 10.f};
            points(0, 0) = points(0, 1) = {-1, -1, -1};
            points(3, 1) = {1, 3, 10};
            if (sameSize) points(3, 2) = {2, 3, 10};
            QuadSurface result(points, {1.f, 1.f});
            result.setChannel("mask", result.validMask());
            cv::Mat_<uint8_t> exclusions(4, 3, uint8_t{0});
            exclusions(0, 0) = exclusions(0, 1) = 255;
            result.setChannel("growth_exclusions", exclusions);
            result.setChannel("generations", cv::Mat_<uint16_t>(4, 3, uint16_t{5}));
            const float hiddenZ = sameSize ? 12.f : 10.f;
            result.maskedVertices.set({0, 0}, {0, 0, hiddenZ});

            result.rawPoints().copyTo(*opened.surface->rawPointsPtr());
            opened.surface->invalidateCache();
            segmentation::applyGrowthChannels(*opened.surface, result);
            require((*opened.surface->rawPointsPtr())(0, 0) == cv::Vec3f(-1, -1, -1),
                    "growth keeps excluded coordinates hidden in the GUI");
            const auto draft = SessionDrafts::surfaceForDraft(*opened.surface);
            session->setDraft(record.uuid, draft, volumeCoordinates("vol", 1), attachment, edit.pin().reference());
            // Use the same immutable snapshot as an active edit's autosave.
            const auto snapshot = SurfaceStoreEdit::snapshotForSave(*opened.surface);
            require(snapshot->maskedVertices.size() == 1 &&
                    snapshot->pointsForStorage()(0, 0) == cv::Vec3f(0, 0, hiddenZ) &&
                    (*snapshot->rawPointsPtr())(0, 0) == cv::Vec3f(-1, -1, -1),
                    "autosave snapshot retains hidden XYZ without exposing it as live geometry");
            edit.save(*snapshot, {0, 0, 3, 4}, snapshot->channelNames(),
                      session->draftRevision(record.uuid));

            auto reloaded = SurfaceCatalog::open(session, attachment, {"vol", 1}, record.uuid);
            require((*reloaded.surface->rawPointsPtr())(2, 1) == cv::Vec3f(1, 2, 10) &&
                    (*reloaded.surface->rawPointsPtr())(3, 1) == cv::Vec3f(1, 3, 10),
                    "GUI growth saves points in old padding and beyond the old grid");
            require((*reloaded.surface->rawPointsPtr())(0, 0) == cv::Vec3f(-1, -1, -1) &&
                    reloaded.surface->channel("growth_exclusions").at<uint8_t>(0, 1) == 255,
                    "GUI save retains exclusions with or without stored coordinates");
            if (sameSize)
                require((*reloaded.surface->rawPointsPtr())(3, 2) == cv::Vec3f(2, 3, 10),
                        "same-grid GUI save persists a newly valid point");
            session->readStore(attachment, [&](const StoreReader& reader, const auto&) {
                const auto stored = load_quad_from_store(reader, record.uuid, std::nullopt, false);
                require((*stored->rawPointsPtr())(0, 0) == cv::Vec3f(0, 0, hiddenZ),
                        "GUI autosave retains changed hidden XYZ separately from displayed geometry");
                const auto selected = reader.currentObject(record.uuid);
                require(selected && selected->geometryRevision &&
                        reader.readGeometryRectangle(*selected->geometryRevision, "valid", 0, 0, 1, 1) ==
                            std::vector<uint8_t>{0},
                        "same-size autosave honors explicit zero validity when hidden XYZ changes");
            });
        }
        (*opened.surface->rawPointsPtr())(2, 2)[2] = 11;
        (*opened.surface->rawPointsPtr())(1, 2) = {-1, -1, -1};
        opened.surface->channel("generations", SURF_CHANNEL_NORESIZE).at<uint16_t>(3, 2) = 7;
        session->setDraft(record.uuid, SessionDrafts::surfaceForDraft(*opened.surface), volumeCoordinates("vol", 1),
                          attachment, edit.pin().reference());
        require(drafts.checkpointNow(), "GUI growth draft checkpoints");
    }
    auto session = std::make_shared<ObjectStoreSession>();
    SessionDrafts drafts(session);
    require(drafts.start(checkpoint, 0), "GUI growth checkpoint reopens");
    const auto attachment = session->attach(path, options);
    const auto contents = session->draftContents(record.uuid);
    require(contents.has_value(), "GUI growth checkpoint contains its draft");
    auto opened = SurfaceCatalog::open(session, attachment, {"vol", 1}, record.uuid);
    SessionDrafts::restoreSurface(*opened.surface, contents->surface);
    require((*opened.surface->rawPointsPtr())(0, 0) == cv::Vec3f(-1, -1, -1),
            "checkpoint recovery keeps retained masked coordinates hidden");
    require(opened.surface->channel("growth_exclusions").at<uint8_t>(0, 1) == 255,
            "checkpoint recovery retains exclusions without coordinates");
    require((*opened.surface->rawPointsPtr())(3, 2) == cv::Vec3f(2, 3, 10),
            "checkpoint recovery retains newly grown points");
    require((*opened.surface->rawPointsPtr())(2, 2) == cv::Vec3f(2, 2, 11),
            "checkpoint recovery retains the unsaved edit after growth");
    require(opened.surface->channel("generations").at<uint16_t>(3, 2) == 7,
            "checkpoint recovery retains the generation of new growth");
    require(opened.surface->pointsForStorage()(1, 2) == cv::Vec3f(-1, -1, -1),
            "checkpoint recovery does not bring back a deleted vertex");
    SurfaceStoreEdit edit(session, opened.pin, opened.view);
    edit.save(*opened.surface, {0, 0, 3, 4}, {"mask", "growth_exclusions", "generations"}, contents->revision);
    require((*SurfaceCatalog::open(session, attachment, {"vol", 1}, record.uuid).surface->rawPointsPtr())(0, 0) ==
                cv::Vec3f(-1, -1, -1), "recovered growth remains masked after another GUI save");
}

void checkTransformedGrowthExclusionSaves(const fs::path& directory)
{
    const auto path = directory / "transformed-growth-exclusions.vcobj";
    OpenOptions options; options.author = "transformed-growth-exclusion-test";
    { auto store = ObjectStore::create(path, options); }
    auto session = std::make_shared<ObjectStoreSession>();
    const auto attachment = session->attach(path, options);
    ObjectRecord record; record.uuid = util::newUuid(); record.kind = "surface";
    record.meta = nlohmann::json{{"coordinates", volumeCoordinates("source", 1)}}.dump();
    cv::Mat_<cv::Vec3f> initial(3, 3);
    for (int r = 0; r < initial.rows; ++r)
        for (int c = 0; c < initial.cols; ++c) initial(r, c) = {float(c), float(r), 10.f};
    QuadSurface original(initial, {1.f, 1.f});
    auto initialMask = original.validMask().clone();
    initialMask(0, 0) = 0;
    original.setChannel("mask", initialMask);
    cv::Mat_<uint8_t> initialExclusions(initial.size(), uint8_t{0});
    initialExclusions(0, 0) = 255;
    original.setChannel("growth_exclusions", initialExclusions);
    storeSurface(*session, attachment, record, quad_surface_geometry(original));
    VolumeAffine translation;
    translation(0, 3) = 100;
    translation(2, 3) = 20;
    registerVolumeTransform(*session, attachment, "source", "target", translation, "growth-save-test");
    auto opened = SurfaceCatalog::open(session, attachment, {"target", 1}, record.uuid);
    SurfaceStoreEdit edit(session, opened.pin, opened.view);

    // The replacement grid shifts every old vertex one cell down and right.
    // Its vacated origin must not inherit the old origin's hidden coordinate.
    cv::Mat_<cv::Vec3f> replacement(4, 4, cv::Vec3f(-1, -1, -1));
    for (int r = 1; r < replacement.rows; ++r)
        for (int c = 1; c < replacement.cols; ++c)
            replacement(r, c) = {float(100 + c - 1), float(r - 1), 30.f};
    replacement(1, 1) = {-1, -1, -1};
    QuadSurface result(replacement, {1.f, 1.f});
    result.setChannel("mask", result.validMask());
    cv::Mat_<uint8_t> exclusions(replacement.size(), uint8_t{0});
    exclusions(0, 1) = 255;  // explicit exclusion without any retained coordinate
    exclusions(1, 1) = 255;
    result.setChannel("growth_exclusions", exclusions);
    result.setChannel("generations", cv::Mat_<uint16_t>(replacement.size(), uint16_t{5}));
    result.maskedVertices.set({1, 1}, {100, 0, 31});
    result.rawPoints().copyTo(*opened.surface->rawPointsPtr());
    opened.surface->invalidateCache();
    segmentation::applyGrowthChannels(*opened.surface, result);
    const auto snapshot = SurfaceStoreEdit::snapshotForSave(*opened.surface);
    edit.save(*snapshot, {0, 0, 4, 4}, snapshot->channelNames());

    session->readStore(attachment, [&](const StoreReader& reader, const auto&) {
        const auto stored = load_quad_from_store(reader, record.uuid, std::nullopt, false);
        require((*stored->rawPointsPtr())(0, 0) == cv::Vec3f(-1, -1, -1),
                "transformed grid replacement clears vacated slots instead of reusing old hidden XYZ");
        require((*stored->rawPointsPtr())(1, 1) == cv::Vec3f(0, 0, 11),
                "transformed grid replacement inverse-maps hidden XYZ at its new cell");
        require((*stored->rawPointsPtr())(2, 2) == cv::Vec3f(1, 1, 10),
                "transformed grid replacement inverse-maps visible geometry");
        const auto selected = reader.currentObject(record.uuid);
        require(selected && selected->geometryRevision, "replacement has stored geometry");
        const auto validity = reader.readGeometryRectangle(*selected->geometryRevision, "valid", 0, 0, 2, 2);
        const auto marker = reader.readGeometryRectangle(*selected->geometryRevision, "growth_exclusions", 0, 0, 2, 2);
        require(validity == std::vector<uint8_t>{0, 0, 0, 0} &&
                marker == std::vector<uint8_t>{0, 255, 0, 255},
                "transformed grid replacement keeps validity and exclusions on their new cells");
    });
    const auto reloaded = SurfaceCatalog::open(session, attachment, {"target", 1}, record.uuid);
    require((*reloaded.surface->rawPointsPtr())(1, 1) == cv::Vec3f(-1, -1, -1) &&
            reloaded.surface->pointsForStorage()(1, 1) == cv::Vec3f(100, 0, 31),
            "transformed autosave reload retains the replacement's hidden target XYZ");

    SurfaceStoreEdit repairEdit(session, reloaded.pin, reloaded.view);
    (*reloaded.surface->rawPointsPtr())(0, 1) = {101, 0, 30};
    require(segmentation::markMaskCellsValid(*reloaded.surface, {{1, 0}}),
            "repair makes the coordinate-free exclusion usable");
    const auto repaired = SurfaceStoreEdit::snapshotForSave(*reloaded.surface);
    repairEdit.save(*repaired, {0, 0, 4, 4}, repaired->channelNames());
    require((*SurfaceCatalog::open(session, attachment, {"target", 1}, record.uuid).surface->rawPointsPtr())(0, 1) ==
                cv::Vec3f(101, 0, 30), "repair saves the formerly excluded vertex as usable geometry");

    // Undo restores a marker-only exclusion. There was no hidden XYZ before
    // repair, so the newly saved coordinate must be deleted rather than hidden.
    (*reloaded.surface->rawPointsPtr())(0, 1) = {-1, -1, -1};
    reloaded.surface->channel("mask", SURF_CHANNEL_NORESIZE).at<uint8_t>(0, 1) = 0;
    reloaded.surface->channel("growth_exclusions", SURF_CHANNEL_NORESIZE).at<uint8_t>(0, 1) = 255;
    reloaded.surface->invalidateCache();
    const auto undone = SurfaceStoreEdit::snapshotForSave(*reloaded.surface);
    repairEdit.save(*undone, {0, 0, 4, 4}, undone->channelNames());
    session->readStore(attachment, [&](const StoreReader& reader, const auto&) {
        const auto stored = load_quad_from_store(reader, record.uuid, std::nullopt, false);
        require((*stored->rawPointsPtr())(0, 1) == cv::Vec3f(-1, -1, -1),
                "undo deletes repaired XYZ when restoring a coordinate-free explicit exclusion");
        require((*stored->rawPointsPtr())(1, 1) == cv::Vec3f(0, 0, 11),
                "undo preserves unrelated retained hidden XYZ");
        const auto selected = reader.currentObject(record.uuid);
        require(selected && selected->geometryRevision &&
                reader.readGeometryRectangle(*selected->geometryRevision, "valid", 0, 1, 1, 1) ==
                    std::vector<uint8_t>{0} &&
                reader.readGeometryRectangle(*selected->geometryRevision, "growth_exclusions", 0, 1, 1, 1) ==
                    std::vector<uint8_t>{255},
                "undo restores the coordinate-free exclusion's validity and marker");
    });
}

void checkTranslatedHiddenCoordinates(const fs::path& directory)
{
    const auto path = directory / "translated-hidden.vcobj";
    OpenOptions options; options.author = "translated-hidden-test";
    { auto store = ObjectStore::create(path, options); }
    auto session = std::make_shared<ObjectStoreSession>();
    const auto attachment = session->attach(path, options);
    ObjectRecord record; record.uuid = util::newUuid(); record.kind = "surface";
    record.meta = nlohmann::json{{"coordinates", volumeCoordinates("source", 1)}}.dump();
    const cv::Vec3f missing(-1, -1, -1);
    const cv::Vec3f negativeZ(12.12345f, 8.4321f, 20);
    const cv::Vec3f collision(-1000001, -1000001, 29);
    const cv::Vec3f brush(5.12345f, 6.4321f, 55);
    cv::Mat_<cv::Vec3f> points(2, 3, brush);
    points(0, 0) = negativeZ; points(0, 1) = collision; points(0, 2) = missing;
    points(1, 2) = {6, 7, 28};
    QuadSurface original(points, {1, 1});
    cv::Mat_<uint8_t> mask(points.size(), uint8_t{255});
    mask.row(0).setTo(0);
    original.setChannel("mask", mask);
    storeSurface(*session, attachment, record, quad_surface_geometry(original));
    VolumeAffine translation;
    translation(0, 3) = translation(1, 3) = 1000000;
    translation(2, 3) = -30;
    registerVolumeTransform(*session, attachment, "source", "target", translation, "translated hidden XYZ");

    auto opened = SurfaceCatalog::open(session, attachment, {"target", 1}, record.uuid);
    auto& surface = *opened.surface;
    require(surface.maskedVertices.size() == 2 && surface.pointsForStorage()(0, 0)[2] == -10.f &&
            surface.maskedVertices.get({1, 0}) == missing && !surface.maskedVertices.get({2, 0}),
            "target coordinates preserve canonical presence even at the display sentinel");
    require(segmentation::excludeSurfaceVertices(surface, {{1, 1}, {2, 1}}) == cv::Rect(1, 1, 2, 1),
            "brush masks visible vertices on either side of displayed Z=0");
    SurfaceStoreEdit edit(session, opened.pin, opened.view);
    auto snapshot = SurfaceStoreEdit::snapshotForSave(surface);
    edit.save(*snapshot, {0, 0, 3, 2}, {"mask", "growth_exclusions"});
    session->readStore(attachment, [&](const StoreReader& reader, const auto&) {
        const auto stored = load_quad_from_store(reader, record.uuid, std::nullopt, false);
        const auto xyz = stored->rawPoints();
        const auto valid = stored->vertexMask();
        require(xyz(0, 0) == negativeZ && xyz(0, 1) == collision && xyz(0, 2) == missing && xyz(1, 1) == brush &&
                !valid(0, 0) && !valid(0, 1) && !valid(0, 2) && !valid(1, 1) && !valid(1, 2),
                "translated saves retain exact hidden canonical XYZ, fresh brush and true padding");
    });
    // Checkpoint both a full publication and a tiled drag update in target voxels.
    // The same displayed triple at cells 1 and 2 represents a real XYZ and padding.
    const auto checkpoint = directory / "translated-hidden-drafts";
    {
        auto publisher = std::make_shared<ObjectStoreSession>();
        SessionDrafts drafts(publisher);
        require(drafts.start(checkpoint, 0), "translated draft directory opens");
        publisher->setDraft(record.uuid, SessionDrafts::surfaceForDraft(surface), volumeCoordinates("target", 1));
        SessionDrafts::updateSurfaceDraft(*publisher, surface, {0, 0, 3, 1});
        require(drafts.checkpointNow(), "translated tile checkpoints");
    }
    {
        auto recovered = std::make_shared<ObjectStoreSession>();
        SessionDrafts drafts(recovered);
        require(drafts.start(checkpoint, 0) && drafts.recovered(record.uuid), "translated draft reopens");
        const auto contents = recovered->draftContents(record.uuid);
        require(contents && contents->coordinates == volumeCoordinates("target", 1) &&
                contents->surface.coordinatePresence.size() == 6 && contents->surface.points[0][2] == -10 &&
                contents->surface.coordinatePresence[1] &&
                !contents->surface.coordinatePresence[2], "checkpoint preserves display XYZ and coordinate presence");
        SessionDrafts::restoreSurface(surface, contents->surface);
        require(surface.maskedVertices.get({1, 0}) == missing && !surface.maskedVertices.get({2, 0}),
                "recovery separates a sentinel-valued hidden XYZ from padding");
        const auto recoveredSnapshot = SurfaceStoreEdit::snapshotForSave(surface);
        edit.save(*recoveredSnapshot, {0, 0, 3, 2}, {"mask", "growth_exclusions"});
        session->readStore(attachment, [&](const StoreReader& reader, const auto&) {
            const auto stored = load_quad_from_store(reader, record.uuid, std::nullopt, false);
            require(cv::norm(stored->rawPoints(), points, cv::NORM_INF) == 0,
                    "saving the recovered translated draft keeps every original canonical XYZ");
            const auto view = GeometrySnapshot(reader).surface(record.uuid).viewTransformedAt("target", 1);
            const auto canonical = view.canonicalSurface(contents->surface);
            require(canonical.coordinatePresence.empty() && canonical.points == quad_surface_grid(*stored).points,
                    "canonical conversion of the recovered grid consumes its display presence bits");
        });
    }
    // A replacement grid must carry an explicit sentinel-valued hidden point
    // to its new cell; the old grid's coordinates there are unrelated.
    surface.rotate(90);
    snapshot = SurfaceStoreEdit::snapshotForSave(surface);
    edit.save(*snapshot, {0, 0, 2, 3}, {"mask", "growth_exclusions"});
    // A grid permutation can round ordinary float32 display coordinates when
    // inverse-mapped at new cells. Check the exact sentinel collision and padding.
    session->readStore(attachment, [&](const StoreReader& reader, const auto&) {
        const auto stored = load_quad_from_store(reader, record.uuid, std::nullopt, false);
        require(stored->rawPoints()(1, 0) == collision && stored->rawPoints()(0, 0) == missing &&
                stored->rawPoints()(2, 0)[2] == negativeZ[2],
                "a resized translated save distinguishes a moved sentinel-valued XYZ from padding");
    });
}

void checkMaskOnlyFlipSaves(const fs::path& directory)
{
    for (const bool vertical : {false, true}) {
        const auto path = directory / (vertical ? "mask-only-flip-u.vcobj" : "mask-only-flip-v.vcobj");
        OpenOptions options; options.author = "mask-only-flip-test";
        { auto store = ObjectStore::create(path, options); }
        auto session = std::make_shared<ObjectStoreSession>();
        const auto attachment = session->attach(path, options);
        ObjectRecord record; record.uuid = util::newUuid(); record.kind = "surface";
        record.meta = nlohmann::json{{"coordinates", volumeCoordinates("vol", 1)}}.dump();
        const cv::Point source = vertical ? cv::Point(2,0) : cv::Point(0,1);
        const cv::Point target = vertical ? cv::Point(2,2) : cv::Point(4,1);
        const cv::Vec3f hidden(float(source.x),float(source.y),31);
        cv::Mat_<cv::Vec3f> points(3,5,cv::Vec3f(-1,-1,-1));
        points(1,2)={2,1,10}; points(source)=hidden;
        QuadSurface original(points,{1,1});
        auto mask=original.validMask().clone(); mask(source)=0;
        original.setChannel("mask",mask);  // legacy input has no exclusion marker
        storeSurface(*session,attachment,record,quad_surface_geometry(original));
        auto opened=SurfaceCatalog::open(session,attachment,{"vol",1},record.uuid);
        SurfaceStoreEdit edit(session,opened.pin,opened.view);
        if (vertical) opened.surface->flipU(); else opened.surface->flipV();
        const auto snapshot=SurfaceStoreEdit::snapshotForSave(*opened.surface);
        edit.save(*snapshot,{0,0,5,3},snapshot->channelNames());
        session->readStore(attachment,[&](const StoreReader& reader,const auto&){
            const auto stored=load_quad_from_store(reader,record.uuid,std::nullopt,false);
            require((*stored->rawPointsPtr())(source)==cv::Vec3f(-1,-1,-1),
                    "same-size mask-only Flip clears the vacated hidden XYZ slot");
            require((*stored->rawPointsPtr())(target)==hidden,
                    "same-size mask-only Flip keeps hidden XYZ only at its mirrored cell");
            const auto selected=reader.currentObject(record.uuid);
            require(selected&&selected->geometryRevision,"mask-only Flip has stored geometry");
            require(reader.readGeometryRectangle(*selected->geometryRevision,"growth_exclusions",source.y,source.x,1,1)==
                        std::vector<uint8_t>{0} &&
                    reader.readGeometryRectangle(*selected->geometryRevision,"growth_exclusions",target.y,target.x,1,1)==
                        std::vector<uint8_t>{255},
                    "mask-only Flip publishes complete empty and excluded cell state");
        });
    }
}

void checkFlipOverlayCheckpoint(const fs::path& directory)
{
    const auto path = directory / "flip-overlay.vcobj", checkpoint = directory / "flip-overlay-drafts";
    OpenOptions options; options.author = "flip-overlay-test";
    { auto store = ObjectStore::create(path, options); }
    ObjectRecord record; record.uuid = util::newUuid(); record.kind = "surface";
    record.meta = nlohmann::json{{"coordinates", volumeCoordinates("vol", 1)}}.dump();
    vc::geometry::Surface expected;
    {
        auto session = std::make_shared<ObjectStoreSession>();
        const auto attachment = session->attach(path, options);
        SessionDrafts drafts(session);
        require(drafts.start(checkpoint, 0), "flip overlay checkpoint opens");
        cv::Mat_<cv::Vec3f> points(3,5);
        for (int r=0;r<points.rows;++r) for(int c=0;c<points.cols;++c) points(r,c)={float(c),float(r),10.f};
        points(0,0)={-1,-1,-1};
        QuadSurface original(points,{1,1});
        auto mask=original.validMask().clone(); mask(1,1)=0;
        original.setChannel("mask",mask);
        cv::Mat_<uint8_t> marker(points.size(),uint8_t{0}); marker(0,0)=marker(1,1)=255;
        original.setChannel("growth_exclusions",marker);
        original.setChannel("generations",cv::Mat_<uint16_t>(points.size(),uint16_t{7}));
        cv::Mat_<uint8_t> ink(6,10);
        for(int r=0;r<ink.rows;++r) for(int c=0;c<ink.cols;++c) ink(r,c)=uint8_t(r*ink.cols+c);
        original.setChannel("ink",ink);
        storeSurface(*session,attachment,record,quad_surface_geometry(original));
        auto opened=SurfaceCatalog::open(session,attachment,{"vol",1},record.uuid);
        require(opened.surface->maskedVertices.size()==1,"flip overlay starts with one retained XYZ");
        opened.surface->maskedVertices.set({1,1}, {1,1,31});
        vc3d::surface_rotation::Transform{0,true}.applyInMemory(*opened.surface);
        // CState publishes this full packet before the overlay dispatches save.
        expected=SessionDrafts::surfaceForDraft(*opened.surface,true);
        session->setDraft(record.uuid,expected,volumeCoordinates("vol",1),attachment,opened.pin.reference());
        require(drafts.checkpointNow(),"flip overlay checkpoints the complete transformed draft");
    }
    auto session=std::make_shared<ObjectStoreSession>();
    SessionDrafts drafts(session);
    require(drafts.start(checkpoint,0),"flip overlay checkpoint reopens");
    const auto attachment=session->attach(path,options);
    const auto contents=session->draftContents(record.uuid);
    require(contents.has_value(),"flip overlay draft recovered");
    auto opened=SurfaceCatalog::open(session,attachment,{"vol",1},record.uuid);
    SessionDrafts::restoreSurface(*opened.surface,contents->surface);
    require(opened.surface->pointsForStorage()(1,3)==cv::Vec3f(1,1,31),
            "flip checkpoint keeps moved hidden XYZ rather than committed destination XYZ");
    require(opened.surface->pointsForStorage()(0,4)==cv::Vec3f(-1,-1,-1) &&
            opened.surface->channel("growth_exclusions").at<uint8_t>(0,4)==255,
            "flip checkpoint keeps the moved coordinate-free exclusion empty");
    SurfaceStoreEdit edit(session,opened.pin,opened.view);
    const auto snapshot=SurfaceStoreEdit::snapshotForSave(*opened.surface);
    edit.save(*snapshot,{0,0,5,3},snapshot->channelNames(),contents->revision);
    session->readStore(attachment,[&](const StoreReader& reader,const auto&){
        const auto stored=load_quad_from_store(reader,record.uuid,std::nullopt,false);
        for(int r=0;r<3;++r) for(int c=0;c<5;++c) {
            const auto& p=expected.points[size_t(r)*5+c];
            require((*stored->rawPointsPtr())(r,c)==cv::Vec3f(p[0],p[1],p[2]),
                    "flip checkpoint save preserves all transformed XYZ and their absence");
        }
        const auto selected=reader.currentObject(record.uuid);
        require(selected&&selected->geometryRevision,"flip overlay save has geometry");
        for(const auto& channel:expected.channels)
            require(reader.readGeometryRectangle(*selected->geometryRevision,channel.name,0,0,channel.shape[0],channel.shape[1])==channel.bytes,
                    "flip checkpoint save preserves transformed full-resolution and oversampled channels");
    });
}

void checkPartialDraftHiddenCoordinates(const fs::path& directory)
{
    const auto path = directory / "partial-hidden.vcobj";
    const auto checkpoint = directory / "partial-hidden-drafts";
    const cv::Point hidden(2, 1), empty(1, 1);
    const cv::Vec3f hiddenXYZ(2, 1, 31), missing(-1, -1, -1);
    OpenOptions options; options.author = "partial-hidden-test";
    { auto store = ObjectStore::create(path, options); }
    ObjectRecord record; record.uuid = util::newUuid(); record.kind = "surface";
    record.meta = nlohmann::json{{"coordinates", volumeCoordinates("vol", 1)}}.dump();
    {
        auto session = std::make_shared<ObjectStoreSession>();
        const auto attachment = session->attach(path, options);
        SessionDrafts drafts(session);
        require(drafts.start(checkpoint, 0), "partial draft checkpoint opens");
        cv::Mat_<cv::Vec3f> points(4, 4);
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c) points(r, c) = {float(c), float(r), 10};
        QuadSurface original(points, {1, 1});
        cv::Mat_<uint8_t> mask(4, 4, uint8_t{255});
        mask(hidden) = mask(empty) = 0;
        original.setChannel("mask", mask);
        storeSurface(*session, attachment, record, quad_surface_geometry(original));
        auto opened = SurfaceCatalog::open(session, attachment, {"vol", 1}, record.uuid);
        // The draft changed the hidden coordinate and explicitly removed another one.
        opened.surface->maskedVertices = {{hidden, hiddenXYZ}};
        cv::Mat_<uint8_t> exclusions(4, 4, uint8_t{0});
        exclusions(hidden) = 255;
        opened.surface->setChannel("growth_exclusions", exclusions);
        opened.surface->setChannel("generations", cv::Mat_<uint16_t>(4, 4, uint16_t{5}));
        session->setDraft(record.uuid, SessionDrafts::surfaceForDraft(*opened.surface),
                          volumeCoordinates("vol", 1), attachment, opened.pin.reference());

        auto& live = *opened.surface->rawPointsPtr();
        live(0, 3)[2] = 20;
        live(2, 1)[2] = 21;
        // The bounding rectangle of the two edits also contains the untouched exclusion.
        SessionDrafts::updateSurfaceDraft(*session, *opened.surface, {1, 0, 3, 3});
        const auto contents = session->draftContents(record.uuid);
        require(contents->surface.vertex(hidden.y, hidden.x) == vc::geometry::SurfacePoint{2, 1, 31} &&
                !contents->surface.valid(hidden.y, hidden.x),
                "partial publication preserves untouched hidden XYZ inside the edited rectangle");
        require(contents->surface.vertex(empty.y, empty.x) == vc::geometry::SurfacePoint{-1, -1, -1},
                "partial publication preserves an explicit absence of coordinates");
        require(drafts.checkpointNow(), "partial draft checkpoint writes");
    }
    auto session = std::make_shared<ObjectStoreSession>();
    SessionDrafts drafts(session);
    require(drafts.start(checkpoint, 0) && drafts.recovered(record.uuid), "partial draft checkpoint recovers");
    const auto attachment = session->attach(path, options);
    const auto contents = session->draftContents(record.uuid);
    auto opened = SurfaceCatalog::open(session, attachment, {"vol", 1}, record.uuid);
    SessionDrafts::restoreSurface(*opened.surface, contents->surface);
    require(opened.surface->rawPoints()(hidden) == missing &&
            opened.surface->pointsForStorage()(hidden) == hiddenXYZ,
            "recovery preserves checkpointed hidden XYZ instead of substituting committed XYZ");
    require(opened.surface->pointsForStorage()(empty) == missing &&
            opened.surface->channel("growth_exclusions").at<uint8_t>(empty) == 0,
            "recovery preserves explicit absence instead of reviving old masked XYZ");
    require(opened.surface->rawPoints()(0, 3)[2] == 20 && opened.surface->rawPoints()(2, 1)[2] == 21 &&
            opened.surface->channel("generations").at<uint16_t>(hidden) == 5,
            "partial draft recovery keeps the changed vertices and recorded generations");
    SurfaceStoreEdit edit(session, opened.pin, opened.view);
    auto snapshot = SurfaceStoreEdit::snapshotForSave(*opened.surface);
    edit.save(*snapshot, {0, 0, 4, 4}, {"mask", "growth_exclusions", "generations"}, contents->revision);
    auto saved = SurfaceCatalog::open(session, attachment, {"vol", 1}, record.uuid);
    require(saved.surface->rawPoints()(hidden) == missing && saved.surface->pointsForStorage()(hidden) == hiddenXYZ &&
            saved.surface->pointsForStorage()(empty) == missing,
            "saving the recovered partial draft retains its hidden coordinate and empty cell");
}

void checkPaddingRepairUndoSaves(const fs::path& directory)
{
    for (const bool transformed : {false, true}) for (const bool recover : {false, true}) {
        const std::string suffix = std::to_string(transformed) + "-" + std::to_string(recover);
        const auto path = directory / ("padding-undo-" + suffix + ".vcobj");
        const auto checkpoint = directory / ("padding-undo-drafts-" + suffix);
        OpenOptions options; options.author = "padding-undo-test";
        { auto store = ObjectStore::create(path, options); }
        ObjectRecord record; record.uuid = util::newUuid(); record.kind = "surface";
        record.meta = nlohmann::json{{"coordinates", volumeCoordinates("source", 1)}}.dump();
        const std::string target = transformed ? "target" : "source";
        const cv::Point padding(1, 1), retained(0, 0);
        const cv::Vec3f missing(-1, -1, -1);
        const cv::Vec3f repaired(transformed ? 101.f : 1.f, 1.f, transformed ? 51.f : 31.f);
        const auto checkStored = [&](ObjectStoreSession& session, const AttachmentIdentity& attachment,
                                     const cv::Vec3f& expectedPadding) {
            session.readStore(attachment, [&](const StoreReader& reader, const auto&) {
                const auto raw = load_quad_from_store(reader, record.uuid, std::nullopt, false);
                require((*raw->rawPointsPtr())(padding) == expectedPadding,
                        "padding Undo restores the original absence of stored XYZ");
                require((*raw->rawPointsPtr())(retained) == cv::Vec3f(0, 0, 10),
                        "padding Undo preserves an unrelated masked vertex's hidden XYZ");
                const auto selected = reader.currentObject(record.uuid);
                require(selected && selected->geometryRevision, "padding Undo has retained geometry");
                require(reader.readGeometryRectangle(*selected->geometryRevision, "valid", 1, 1, 1, 1) ==
                            std::vector<uint8_t>{0} &&
                        reader.readGeometryRectangle(*selected->geometryRevision, "growth_exclusions", 1, 1, 1, 1) ==
                            std::vector<uint8_t>{0},
                        "padding Undo restores zero validity and zero exclusion marker");
            });
        };
        {
            auto session = std::make_shared<ObjectStoreSession>();
            const auto attachment = session->attach(path, options);
            SessionDrafts drafts(session);
            require(drafts.start(checkpoint, 0), "padding Undo draft directory opens");
            cv::Mat_<cv::Vec3f> points(3, 3);
            for (int r = 0; r < points.rows; ++r)
                for (int c = 0; c < points.cols; ++c) points(r, c) = {float(c), float(r), 10.f};
            points(padding) = points(retained) = missing;
            QuadSurface initial(points, {1.f, 1.f});
            initial.maskedVertices.set(retained, {0, 0, 10});
            initial.setChannel("mask", initial.validMask());
            storeSurface(*session, attachment, record, quad_surface_geometry(initial));
            if (transformed) {
                VolumeAffine translation;
                translation(0, 3) = 100; translation(2, 3) = 20;
                registerVolumeTransform(*session, attachment, "source", "target", translation, "padding-undo-test");
            }
            auto opened = SurfaceCatalog::open(session, attachment, {target, 1}, record.uuid);
            require(opened.surface->channel("growth_exclusions", SURF_CHANNEL_NORESIZE).empty(),
                    "the padding repair starts without an exclusion sidecar");
            SurfaceStoreEdit edit(session, opened.pin, opened.view);
            segmentation::UndoHistory history;
            std::vector<segmentation::VertexDelta> deltas{{padding.y, padding.x, missing}};
            (*opened.surface->rawPointsPtr())(padding) = repaired;
            require(segmentation::activateRepairedVertices(*opened.surface, deltas) && history.captureDelta(deltas),
                    "Manual Add activates empty padding and records its former state");
            require(!opened.surface->channel("growth_exclusions", SURF_CHANNEL_NORESIZE).empty(),
                    "repair materializes complete coordinate state even when every marker is zero");
            edit.save(*opened.surface, {0, 0, 3, 3}, opened.surface->channelNames());
            const auto applied = SurfaceCatalog::open(session, attachment, {target, 1}, record.uuid);
            require((*applied.surface->rawPointsPtr())(padding) == repaired,
                    "Apply saves the padding repair as usable XYZ");

            const auto undo = history.takeLastDelta();
            require(undo.has_value(), "the padding repair has an Undo delta");
            for (const auto& delta : *undo)
                (*opened.surface->rawPointsPtr())(delta.row, delta.col) = delta.previousWorld;
            require(segmentation::restoreRepairedVertices(*opened.surface, *undo),
                    "Undo restores the original empty padding state");
            require(opened.surface->pointsForStorage()(padding) == missing,
                    "Undo does not invent hidden XYZ for formerly empty padding");
            if (recover) {
                // A mask-only edit intentionally keeps old hidden XYZ. A newer
                // complete checkpoint must still replace it with true absence.
                edit.save(*opened.surface, {0, 0, 3, 3}, {"mask"});
                checkStored(*session, attachment, {1, 1, 31});
                session->setDraft(record.uuid, SessionDrafts::surfaceForDraft(*opened.surface),
                                  volumeCoordinates(target, 1), attachment, edit.pin().reference());
                require(drafts.checkpointNow(), "padding Undo checkpoints its complete state");
            } else {
                const auto snapshot = SurfaceStoreEdit::snapshotForSave(*opened.surface);
                edit.save(*snapshot, {0, 0, 3, 3}, snapshot->channelNames());
                checkStored(*session, attachment, missing);
            }
        }
        if (recover) {
            auto session = std::make_shared<ObjectStoreSession>();
            SessionDrafts drafts(session);
            require(drafts.start(checkpoint, 0), "padding Undo checkpoint reopens");
            const auto attachment = session->attach(path, options);
            const auto contents = session->draftContents(record.uuid);
            require(contents.has_value(), "padding Undo checkpoint contains the surface");
            auto opened = SurfaceCatalog::open(session, attachment, {target, 1}, record.uuid);
            SessionDrafts::restoreSurface(*opened.surface, contents->surface);
            require(opened.surface->pointsForStorage()(padding) == missing,
                    "authoritative recovery does not reuse stale hidden XYZ at empty padding");
            SurfaceStoreEdit edit(session, opened.pin, opened.view);
            edit.save(*opened.surface, {0, 0, 3, 3}, opened.surface->channelNames(), contents->revision);
            checkStored(*session, attachment, missing);
        }
    }
}

void checkResizedTransformCheckpoint(const fs::path& directory)
{
    const auto path = directory / "resized-transform.vcobj";
    const auto checkpoint = directory / "resized-transform-drafts";
    OpenOptions options; options.author = "resized-transform-test";
    { auto store = ObjectStore::create(path, options); }
    ObjectRecord record; record.uuid = util::newUuid(); record.kind = "surface";
    record.meta = nlohmann::json{{"coordinates", volumeCoordinates("vol", 1)}}.dump();
    vc::geometry::Surface expected;
    cv::Mat_<cv::Vec3f> expectedVisible;
    cv::Mat expectedReview;
    cv::Mat expectedGenerations;
    {
        auto session = std::make_shared<ObjectStoreSession>();
        const auto attachment = session->attach(path, options);
        SessionDrafts drafts(session);
        require(drafts.start(checkpoint, 0), "resized transform checkpoint opens");
        cv::Mat_<cv::Vec3f> points(3, 5);
        cv::Mat_<uint16_t> review(3, 5);
        for (int r = 0; r < points.rows; ++r)
            for (int c = 0; c < points.cols; ++c) {
                points(r, c) = {float(c), float(r), 10};
                review(r, c) = uint16_t(100 + r * 10 + c);
            }
        points(1, 1) = points(1, 3) = {-1, -1, -1};
        QuadSurface original(points, {1, 1});
        original.maskedVertices = {{{1, 1}, {1, 1, 31}}};
        original.setChannel("mask", original.validMask());
        cv::Mat_<uint8_t> exclusions(3, 5, uint8_t{0});
        exclusions(1, 1) = exclusions(1, 3) = 255;
        original.setChannel("growth_exclusions", exclusions);
        cv::Mat_<uint16_t> generations(6, 10);
        for (int r = 0; r < generations.rows; ++r)
            for (int c = 0; c < generations.cols; ++c) generations(r, c) = uint16_t(10 * r + c);
        original.setChannel("generations", generations);
        original.setChannel("review", review);
        storeSurface(*session, attachment, record, quad_surface_geometry(original));
        auto rotated = SurfaceCatalog::open(session, attachment, {"vol", 1}, record.uuid);
        rotated.surface->rotate(90);
        expectedVisible = rotated.surface->rawPoints().clone();
        expectedReview = rotated.surface->channel("review", SURF_CHANNEL_NORESIZE).clone();
        expectedGenerations = rotated.surface->channel("generations", SURF_CHANNEL_NORESIZE).clone();
        require(expectedGenerations.size() == cv::Size(6, 10),
                "rotation keeps the generations channel at twice the grid resolution");
        expected = SessionDrafts::surfaceForDraft(*rotated.surface, true);
        require(expected.rows == 5 && expected.columns == 3, "rectangular rotation changes grid dimensions");
        auto base = SurfaceCatalog::open(session, attachment, {"vol", 1}, record.uuid);
        require(SessionDrafts::canRestoreSurface(*base.surface, expected),
                "self-contained transform draft can replace the old-sized grid");
        require(!SessionDrafts::canRestoreSurface(*base.surface, SessionDrafts::surfaceForDraft(*rotated.surface)),
                "a lean resized draft cannot discard an existing auxiliary channel");
        auto legacy = expected;
        legacy.channels.clear();
        require(!SessionDrafts::canRestoreSurface(*base.surface, legacy),
                "legacy resized drafts retain the incomplete-state guard");
        base.surface->meta["components"] = nlohmann::json::array({nlohmann::json::array({0, 2}), nlohmann::json::array({2, 5})});
        require(!SessionDrafts::canRestoreSurface(*base.surface, expected),
                "resized drafts cannot carry component ranges that Apply refuses to transform");
        session->setDraft(record.uuid, expected, volumeCoordinates("vol", 1), attachment, rotated.pin.reference());
        require(drafts.checkpointNow(), "resized transform checkpoint writes");
    }
    auto session = std::make_shared<ObjectStoreSession>();
    SessionDrafts drafts(session);
    require(drafts.start(checkpoint, 0) && drafts.recovered(record.uuid), "resized transform checkpoint recovers");
    const auto attachment = session->attach(path, options);
    const auto contents = session->draftContents(record.uuid);
    auto opened = SurfaceCatalog::open(session, attachment, {"vol", 1}, record.uuid);
    // A valid stored pixel array may still have an incompatible application dtype.
    auto incompatible = contents->surface;
    for (auto& channel : incompatible.channels) {
        if (channel.name != "generations") continue;
        channel.dtype = "<f4";
        channel.bytes.assign(size_t(channel.shape[0] * channel.shape[1]) * sizeof(float), uint8_t{0});
    }
    incompatible.validate();
    const auto before = SessionDrafts::surfaceForDraft(*opened.surface, true);
    bool rejected = false;
    try { SessionDrafts::restoreSurface(*opened.surface, incompatible); }
    catch (const std::invalid_argument&) { rejected = true; }
    const auto after = SessionDrafts::surfaceForDraft(*opened.surface, true);
    require(rejected && after.points == before.points && after.validity == before.validity &&
            after.channels.size() == before.channels.size() && drafts.recovered(record.uuid) &&
            session->draftRevision(record.uuid) == contents->revision,
            "incompatible recovery leaves the opened edits and checkpoint available");
    for (size_t i = 0; i < before.channels.size(); ++i)
        require(after.channels[i].name == before.channels[i].name && after.channels[i].shape == before.channels[i].shape &&
                after.channels[i].dtype == before.channels[i].dtype && after.channels[i].bytes == before.channels[i].bytes,
                "incompatible recovery leaves every open pixel channel unchanged");
    SessionDrafts::restoreSurface(*opened.surface, contents->surface);
    require(opened.surface->rawPointsPtr()->size() == expectedVisible.size() &&
            cv::norm(opened.surface->rawPoints(), expectedVisible, cv::NORM_INF) == 0,
            "recovery restores the transformed visible grid at its new size");
    require(cv::norm(opened.surface->channel("review", SURF_CHANNEL_NORESIZE), expectedReview, cv::NORM_INF) == 0,
            "recovery restores the transformed auxiliary channel at its new size");
    const auto recoveredGenerations = opened.surface->channel("generations", SURF_CHANNEL_NORESIZE);
    require(recoveredGenerations.size() == expectedGenerations.size() &&
            cv::norm(recoveredGenerations, expectedGenerations, cv::NORM_INF) == 0,
            "recovery retains every pixel of an oversampled uint16 generations channel");
    SurfaceStoreEdit edit(session, opened.pin, opened.view);
    auto snapshot = SurfaceStoreEdit::snapshotForSave(*opened.surface);
    edit.save(*snapshot, {0, 0, 3, 5}, snapshot->channelNames(), contents->revision);
    session->readStore(attachment, [&](const StoreReader& reader, const auto&) {
        const auto saved = GeometrySnapshot(reader).surface(record.uuid).load();
        require(saved.rows == expected.rows && saved.columns == expected.columns &&
                saved.points == expected.points && saved.validity == expected.validity,
                "saving a recovered resized transform preserves hidden XYZ and explicit absence");
    });
    auto saved = SurfaceCatalog::open(session, attachment, {"vol", 1}, record.uuid);
    const auto savedGenerations = saved.surface->channel("generations", SURF_CHANNEL_NORESIZE);
    require(savedGenerations.size() == expectedGenerations.size() &&
            cv::norm(savedGenerations, expectedGenerations, cv::NORM_INF) == 0,
            "saving the recovered transform keeps the oversampled generations pixel array");
}

void checkDraftRecovery(const fs::path& sourcePath, const fs::path& directory)
{
    OpenOptions writable; writable.author = "draft-recovery-test";
    OpenOptions readOnly; readOnly.readOnly = true;
    const auto path = directory / "recovery.vcobj", checkpoint = directory / "recovery-drafts";
    { auto store = ObjectStore::create(path, writable); }
    std::string uuid;
    vc::geometry::Surface original;
    std::size_t masked = 0;
    {
        auto session = std::make_shared<ObjectStoreSession>();
        SessionDrafts drafts(session);
        require(drafts.start(checkpoint, 0), "real draft directory");
        const auto source = session->attach(sourcePath, readOnly), target = session->attach(path, writable);
        std::string sourceUuid;
        session->readStore(source, [&](const StoreReader& reader, const auto&) {
            ObjectSelection selection; selection.kind = "surface"; selection.limit = 1;
            const auto records = reader.selectObjects(selection);
            require(!records.empty(), "real store contains a surface");
            sourceUuid = records.front().uuid;
        });
        uuid = session->copyObject(source, target, sourceUuid);
        session->readStore(target, [&](const StoreReader& reader, const auto&) {
            original = GeometrySnapshot(reader).surface(uuid).load();
            while (masked < original.points.size() && !original.valid(masked / original.columns, masked % original.columns)) ++masked;
            require(masked < original.points.size(), "real surface has a valid vertex");
            auto surface = load_quad_from_store(reader, uuid);
            const int row = int(masked / original.columns), column = int(masked % original.columns);
            auto mask = surface->validMask().clone();
            mask(row, column) = 0;
            surface->setChannel("mask", mask);
            (*surface->rawPointsPtr())(row, column) = {-1, -1, -1};
            const auto head = reader.currentObject(uuid);
            session->setDraft(uuid, quad_surface_grid(*surface),
                nlohmann::json::parse(head->record.meta).value("coordinates", nlohmann::json::object()),
                target, pinOf(target, *head, reader.status().generation).reference());
        });
        require(drafts.checkpointNow(), "real mask edit checkpointed");
    }
    auto session = std::make_shared<ObjectStoreSession>();
    SessionDrafts drafts(session);
    require(drafts.start(checkpoint, 0) && drafts.recovered(uuid), "real mask edit recovered");
    const auto target = session->attach(path, writable);
    std::unique_ptr<QuadSurface> surface;
    const auto pin = pinOf(target, *session->currentObject(target, uuid), session->status(target).generation);
    session->readStore(target, [&](const StoreReader& reader, const auto&) { surface = load_quad_from_store(reader, uuid); });
    const auto contents = session->draftContents(uuid);
    SessionDrafts::restoreSurface(*surface, contents->surface);
    SurfaceStoreEdit edit(session, pin);
    edit.save(*surface, cv::Rect(0, 0, int(original.columns), int(original.rows)), {"mask"}, contents->revision);
    session->readStore(target, [&](const StoreReader& reader, const auto&) {
        const auto saved = GeometrySnapshot(reader).surface(uuid).load();
        require(saved.points == original.points && !saved.valid(masked / saved.columns, masked % saved.columns),
                "real recovered mask preserves all stored coordinates");
    });
    std::cout << "real draft recovery: " << sourcePath << ", " << original.points.size() << " vertices preserved\n";
}
}

int main(int argc, char** argv)
{
    QCoreApplication app(argc, argv);
    try {
        QTemporaryDir dir;
        checkHistoryGenerationSaves(fs::path(dir.path().toStdString()));
        checkReferencedSurfaceSelections(fs::path(dir.path().toStdString()));
        checkCorrectionSnapshots(fs::path(dir.path().toStdString()));
        checkSavesAfterUnrelatedCommits(fs::path(dir.path().toStdString()));
        checkSavesOverInheritedCorrections(fs::path(dir.path().toStdString()));
        checkSaveAfterCorrectionRegistrationChange(fs::path(dir.path().toStdString()));
#ifdef VC3D_TEST_HOSTED
        checkHostedSavesAfterUnrelatedCommits(fs::path(dir.path().toStdString()));
#endif
        checkToolMappingGuards(fs::path(dir.path().toStdString()));
        checkSelectedRegionInput(fs::path(dir.path().toStdString()));
        checkGrowthExclusionSaves(fs::path(dir.path().toStdString()));
        checkInpaintSupportFollowsGeometry(fs::path(dir.path().toStdString()));
        checkPartialDraftHiddenCoordinates(fs::path(dir.path().toStdString()));
        checkFlipOverlayCheckpoint(fs::path(dir.path().toStdString()));
        checkMaskOnlyFlipSaves(fs::path(dir.path().toStdString()));
        checkResizedTransformCheckpoint(fs::path(dir.path().toStdString()));
        checkTransformedGrowthExclusionSaves(fs::path(dir.path().toStdString()));
        checkTranslatedHiddenCoordinates(fs::path(dir.path().toStdString()));
        checkPaddingRepairUndoSaves(fs::path(dir.path().toStdString()));
        if (argc > 1) checkDraftRecovery(argv[1], fs::path(dir.path().toStdString()));
        const std::filesystem::path volumeRoot1 = fs::path(dir.path().toStdString()) / "ct.zarr";
        const vcr::zarr::CreateOptions levelZero1{.shape = {4, 4, 4}, .chunks = {4, 4, 4}, .compressor = "", .overwrite = true};
        vcr::zarr::Writer::create(volumeRoot1 / "0", levelZero1);
        std::ofstream(volumeRoot1 / "meta.json") << nlohmann::json{{"type", "vol"}, {"uuid", "vol1"}, {"name", "vol1"}, {"format", "zarr"}, {"width", 4}, {"height", 4}, {"slices", 4}, {"voxelsize", 1.0}}.dump();
        const auto volume = Volume::New(volumeRoot1);
        const auto path = fs::path(dir.path().toStdString()) / "objects.vcobj";
        OpenOptions options; options.author = "surface-catalog-test";
        { auto created = ObjectStore::create(path, options); }
        auto session = std::make_shared<ObjectStoreSession>();
        const auto attachment = session->attach(path, options);

        cv::Mat_<cv::Vec3f> points(3, 3);
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) points(r, c) = {float(c), float(r), 1.f};
        QuadSurface grid(points, {1.f, 1.f});
        auto add = [&](const std::string& name, const std::optional<nlohmann::json>& coordinates) {
            const auto uuid = util::newUuid();
            ObjectRecord record; record.uuid = uuid; record.kind = "surface"; record.name = name; record.tags = {"approved"};
            auto meta = nlohmann::json::object();
            if (coordinates) meta.update(*coordinates);
            record.meta = meta.dump();
            storeSurface(*session, attachment, record, quad_surface_geometry(grid));
            return uuid;
        };
        const auto native = add("native", nlohmann::json{{"coordinates", vc::objects::volumeCoordinates(volume->id(), 1)}});
        const auto half = add("half", nlohmann::json{{"coordinates", vc::objects::volumeCoordinates(volume->id(), 0.5)}});
        const auto unbound = add("unbound", std::nullopt);
        const auto other = add("other", nlohmann::json{{"coordinates", geometryCoordinates({{"volume_uuid", "vol2"}, {"scale_factor", 1}})}});

        SurfaceCatalog catalog(session);
        std::vector<std::string> committed;
        QObject::connect(&catalog, &SurfaceCatalog::surfacesCommitted,
                         [&](const std::vector<std::string>& uuids) { committed.insert(committed.end(), uuids.begin(), uuids.end()); });
        auto pump = [&](const std::function<bool()>& done, const char* message) {
            QElapsedTimer timer; timer.start();
            while (!done() && timer.elapsed() < 10000) {
                for (const auto& event : session->takeEvents()) catalog.handle(event);
                QCoreApplication::processEvents();
                QThread::msleep(1);
            }
            if (!done()) std::cerr << "rows=" << catalog.rows().size() << " loading=" << catalog.loading()
                                   << " error=" << catalog.error().toStdString() << '\n';
            require(done(), message);
        };
        session->takeEvents();
        catalog.setSource(attachment, volume, {volume->id()});
        pump([&] { return !catalog.loading() && catalog.rows().size() == 4; }, "lists the volume's surfaces and those not bound to it");
        require(catalog.row(native)->mapping == VolumeAffine::identity() && catalog.row(half)->mapping == VolumeAffine::scale(2.0) &&
                !catalog.row(unbound)->bound() && !catalog.row(other)->bound(),
                "rows carry the mapping to the volume; other volumes' surfaces are unbound here");
        require(catalog.row(native)->toolInput() && !catalog.row(half)->toolInput(),
                "tools take surfaces stored in the volume's voxels");
        require(catalog.row(native)->record.name == "native" && catalog.row(native)->record.tags == std::vector<std::string>{"approved"},
                "rows carry name and tags");

        const auto opened = catalog.open(native);
        require(opened.editable && opened.surface->id == native && opened.pin.geometryRevision, "native surfaces open editable and pinned");
        require((*opened.surface->rawPointsPtr())(2, 1) == cv::Vec3f(1, 2, 1), "native points are stored points");
        const auto scaled = catalog.open(half);
        require(scaled.editable && scaled.view.mapping == VolumeAffine::scale(2.0), "store views of scaled surfaces support inverse edits");
        require((*scaled.surface->rawPointsPtr())(2, 1) == cv::Vec3f(2, 4, 2), "scaled points are in volume voxels");
        {
            SurfaceStoreEdit edit(session,scaled.pin,scaled.view);
            cv::Mat_<cv::Vec3f> grown(4,3,cv::Vec3f(-1,-1,-1));
            scaled.surface->rawPointsPtr()->copyTo(grown(cv::Rect(0,0,3,3)));
            grown(3,1)={2,6,2};
            QuadSurface result(grown,{0.5f,0.5f});
            edit.save(result,cv::Rect(0,0,3,4));
            session->readStore(attachment,[&](const vc::objects::StoreReader& reader,const auto&) {
                require(GeometrySnapshot(reader).surface(half).vertex(3,1)==vc::geometry::SurfacePoint{1,3,1},
                        "growth keeps the opened view binding even when its output has no metadata");
            });
        }
        bool refused = false;
        try { catalog.open(unbound); } catch (const std::exception&) { refused = true; }
        require(refused, "unbound surfaces do not open");

        // Editing an opened surface commits to its store object and re-pins.
        {
            auto edited = catalog.open(native);
            SurfaceStoreEdit edit(session, edited.pin);
            session->requireCurrent(edited.pin);
            auto& grid = *edited.surface->rawPointsPtr();
            grid(1, 1) = {5.f, 5.f, 5.f};
            edit.save(*edited.surface, cv::Rect(1, 1, 1, 1));
            require(edit.pin().reference().version == edited.pin.reference().version + 1 && edit.pin().geometryRevision != edited.pin.geometryRevision,
                    "saves re-pin from the receipt");
            require((*catalog.open(native).surface->rawPointsPtr())(1, 1) == cv::Vec3f(5, 5, 5), "vertex edits reach the store");
            // The mask brush: validity 0 and the sentinel in memory; stored coordinates survive.
            cv::Mat_<uint8_t> mask(3, 3, uint8_t(255));
            mask(0, 0) = 0;
            grid(0, 0) = {-1.f, -1.f, -1.f};
            edited.surface->setChannel("mask", mask);
            edit.save(*edited.surface, cv::Rect(0, 0, 3, 3), {"mask"});
            require((*catalog.open(native).surface->rawPointsPtr())(0, 0) == cv::Vec3f(-1, -1, -1), "masked vertices load masked");
            session->readStore(attachment, [&](const vc::objects::StoreReader& reader, const auto&) {
                const auto unmasked = load_quad_from_store(reader, native, std::nullopt, false);
                require((*unmasked->rawPointsPtr())(0, 0) == cv::Vec3f(0, 0, 1), "masking keeps stored coordinates");
            });
            // Growth: another grid size replaces the geometry.
            cv::Mat_<cv::Vec3f> grown(4, 3, cv::Vec3f(-1.f, -1.f, -1.f));
            grid.copyTo(grown(cv::Rect(0, 0, 3, 3)));
            grown(3, 1) = {1.f, 3.f, 1.f};
            QuadSurface larger(grown, {1.f, 1.f});
            edit.save(larger, cv::Rect(0, 0, 3, 4));
            require(catalog.open(native).surface->rawPointsPtr()->size() == cv::Size(3, 4), "growth replaces the stored grid");
            bool stale = false;
            try { session->requireCurrent(edited.pin); } catch (const std::exception&) { stale = true; }
            require(stale, "an edit from a superseded pin is refused");
        }

        // Correction points live with their surface as linked point collections.
        {
            PointCollections points;
            points.addPoint("fix", {1, 2, 3});
            const auto fix = points.getCollectionId("fix").value();
            points.setCollectionAnchor2d(fix, cv::Vec2f(1.5f, 0.5f));
            const auto saved = points.anchoredCollections();
            auto correctionSnapshot = vc3d::corrections::read(*session, attachment, half);
            vc3d::corrections::write(*session, attachment, correctionSnapshot, saved, {volume->id()});
            auto stored = vc3d::corrections::read(*session, attachment, half);
            require(stored.collections.size() == 1 && stored.collections.begin()->first == fix, "corrections round-trip by collection id");
            session->readStore(attachment, [&](const vc::objects::StoreReader& reader, const auto&) {
                const auto uuid = reader.neighbours(half, std::string(vc::objects::kAttachmentEdgeKind)).at(0);
                require(nlohmann::json::parse(reader.currentObject(uuid)->record.meta)["role"] == "corrections" &&
                            reader.neighbours(half).empty(),
                        "corrections are attached data, not graph links");
            });
            PointCollections reloaded;
            require(reloaded.replaceAnchoredCollections(stored.collections), "stored corrections load");
            const auto& collection = reloaded.getAllCollections().at(fix);
            require(collection.uuid == points.getAllCollections().at(fix).uuid && collection.anchor2d == cv::Vec2f(1.5f, 0.5f) &&
                    collection.points.size() == 1 && collection.points.begin()->second.p == cv::Vec3f(1, 2, 3),
                    "corrections keep identity, anchor and points");
            points.addPoint("fix", {4, 5, 6});
            vc3d::corrections::write(*session, attachment, correctionSnapshot, points.anchoredCollections(), {volume->id()});
            require(vc3d::corrections::read(*session, attachment, half).collections.at(fix).at("points").size() == 2, "corrections update in place");
            {
                const auto firstPoint = points.getAllCollections().at(fix).points.begin()->second;
                auto movedPoint = firstPoint;
                movedPoint.p = {7, 8, 9};
                points.updatePoint(movedPoint);
                vc3d::corrections::write(*session, attachment, correctionSnapshot, points.anchoredCollections(), {volume->id()});
                const auto stored = vc3d::corrections::read(*session, attachment, half).collections.at(fix);
                const auto& moved = stored.at("points").at(std::to_string(firstPoint.id)).at("p");
                require(moved[0].get<double>() == 7 && moved[2].get<double>() == 9, "moved correction points keep their id");
            }
            {
                // Through a view at half scale: points read halved, unchanged ones
                // keep their stored values on save, moved ones map back.
                const vc::objects::ViewFrame coarse{"vol1", 0.5, VolumeAffine::scale(0.5)};
                auto shown = vc3d::corrections::read(*session, attachment, half, coarse);
                const auto& ordered = points.getAllCollections().at(fix).points;
                const auto firstId = std::to_string(ordered.begin()->first), secondId = std::to_string(std::next(ordered.begin())->first);
                require(shown.collections.at(fix).at("points").at(firstId).at("p")[0].get<double>() == 3.5, "corrections read through the view");
                shown.collections.at(fix)["points"][secondId]["p"] = nlohmann::json::parse("[1.0, 1.0, 1.0]");
                vc3d::corrections::write(*session, attachment, shown, shown.collections, {volume->id()});
                const auto stored = vc3d::corrections::read(*session, attachment, half).collections.at(fix).at("points");
                require(stored.at(firstId).at("p")[0].get<double>() == 7 && stored.at(secondId).at("p")[0].get<double>() == 2,
                        "corrections save back to their stored frame");
            }
            correctionSnapshot = vc3d::corrections::read(*session, attachment, half);
            vc3d::corrections::write(*session, attachment, correctionSnapshot, {}, {volume->id()});
            require(vc3d::corrections::read(*session, attachment, half).collections.empty(), "dropped corrections are retired");
            require(vc3d::corrections::read(*session, attachment, native).collections.empty(), "corrections belong to one surface");
            vc3d::corrections::GrowthAnnotation annotation;
            annotation.surfaceUuid = half;
            annotation.beforeGeometry = "before";
            annotation.afterGeometry = "after";
            annotation.points = {{fix, 2, "fix", {1, 2, 3}, 20}, {fix, 1, "fix", {4, 5, 6}, 10}};
            const auto annotationUuid = vc3d::corrections::writeGrowthAnnotation(*session, attachment, annotation, {volume->id()});
            session->readStore(attachment, [&](const vc::objects::StoreReader& reader, const auto&) {
                const auto object = reader.currentObject(annotationUuid);
                require(object && nlohmann::json::parse(object->record.meta)["source"]["growth_annotation"]["after_geometry"] == "after",
                        "growth annotations record the revisions");
                const auto points = std::get<vc::geometry::PointCollection>(
                    vc::geometry::decode(reader.readGeometryData(reader.currentGeometry(annotationUuid)->uuid)));
                require(points.ids == std::vector<int64_t>{1, 2}, "annotation points keep placement order");
            });
            require(vc3d::corrections::read(*session, attachment, half).collections.empty(), "annotations are not corrections");
        }

        session->tagObjects(attachment, {native}, {"reviewed"}, {"approved"});
        session->editRecords(attachment, {native}, [](ObjectRecord& record) { record.name = "renamed"; });
        pump([&] {
            const auto* row = catalog.row(native);
            return row && row->record.name == "renamed" && row->record.tags == std::vector<std::string>{"reviewed"};
        }, "record edits reach the rows through commit events");
        require(std::count(committed.begin(), committed.end(), native) >= 1, "commits name the edited surface");
        (void)session->editCurrent(attachment, {half}, [](const vc::objects::StoreReader&, const std::string& uuid) {
            return std::vector<vc::objects::TransactionOperation>{vc::objects::RetireObjectOp{uuid}};
        });
        pump([&] { return !catalog.row(half) && catalog.rows().size() == 3; }, "retired surfaces leave the listing");

        // The store supplies registered views; the application only adapts their tiles.
        VolumeAffine affine;
        affine(0,0)=2; affine(0,1)=0.5; affine(0,3)=10; affine(2,3)=20;
        vc::objects::registerVolumeTransform(*session,attachment,"vol2","vol1",affine,"registered scan");
        pump([&]{return catalog.row(other)&&catalog.row(other)->mapping.has_value();},"registration commits refresh compatible surfaces");
        {
            // Area: the store's, in stored units (vol2: the 2x2 unit grid); the
            // open volume, where the shear doubles x, sees twice it.
            require(catalog.row(other)->record.surface&&catalog.row(other)->record.surface->area==4.0,
                    "the store keeps the area in stored units");
            require(std::abs(([&] { const auto opened = catalog.open(other); const auto& points = *std::as_const(*opened.surface).rawPointsPtr(); return vc::geometry::surfaceGridArea(points.rows, points.cols,
            [&](int64_t r, int64_t c) -> const cv::Vec3f& { return points(int(r), int(c)); },
            [&](int64_t r, int64_t c) { return vc::geometry::validSurfacePoint(points(int(r), int(c))); }); }())-8.0)<1e-9,
                    "the open volume sees the sheared area");
        }
        auto registered=catalog.open(other);
        require((*registered.surface->rawPointsPtr())(2,1)==cv::Vec3f(13,2,21),"surface uses the store's affine view");
        SurfaceStoreEdit registeredEdit(session,registered.pin,registered.view);
        (*registered.surface->rawPointsPtr())(2,1)={15,2,21};
        registeredEdit.save(*registered.surface,cv::Rect(1,2,1,1));
        session->readStore(attachment,[&](const vc::objects::StoreReader& reader,const auto&) {
            require(GeometrySnapshot(reader).surface(other).vertex(2,1)==vc::geometry::SurfacePoint{2,2,1},
                    "registered view edits remain in canonical coordinates");
            require(nlohmann::json::parse(reader.currentObject(other)->record.meta)["coordinates"]["volume_uuid"]=="vol2",
                    "view edits preserve the paired volume");
        });
        vc::objects::registerVolumeTransform(*session,attachment,"vol2","vol1",VolumeAffine::scale(3),"alternative");
        bool staleMapping=false;
        try {registeredEdit.save(*registered.surface,cv::Rect(1,2,1,1));}catch(const std::exception&){staleMapping=true;}
        require(staleMapping,"registration conflicts invalidate writable views");

        // What VC3D does with registrations, through the store: list the related
        // volumes, choose a route for an ambiguous pair, register a new affine.
        {
            namespace reg = vc3d::registrations;
            auto relatedTo = [&](const std::string& volumeId) {
                std::vector<VolumeTransforms::Related> result;
                result = session->volumeTransforms(attachment).related(volumeId);
                return result;
            };
            auto related = relatedTo("vol1");
            require(related.size() == 1 && related[0].volume == "vol2" &&
                    related[0].status == vcr::catalog::TransformStatus::Ambiguous && related[0].routes.size() == 2 &&
                    !related[0].chosen, "two registrations of vol2 make an ambiguous pair");
            const auto chosenPath = related[0].routes[1].path;
            chooseVolumeTransform(*session, attachment, "vol2", "vol1", chosenPath);
            related = relatedTo("vol1");
            require(related[0].status == vcr::catalog::TransformStatus::Resolved && related[0].chosen == chosenPath,
                    "a chosen route resolves the pair");
            chooseVolumeTransform(*session, attachment, "vol2", "vol1", related[0].routes[0].path);
            require(relatedTo("vol1")[0].chosen == related[0].routes[0].path, "choosing again replaces the choice");
            const auto opened = catalog.open(other);
            require(opened.view.mapping == related[0].routes[0].forward, "views follow the chosen route");

            require(reg::parseAffine("[[2, 0, 0, 1], [0, 2, 0, 0], [0, 0, 2, 0]]") ==
                        VolumeAffine::fromJson(nlohmann::json::parse("[[2,0,0,1],[0,2,0,0],[0,0,2,0]]")),
                    "a pasted JSON matrix parses");
            require(reg::parseAffine("1 0 0 0\n0 1 0 0\n0 0 1 0\n0 0 0 1") == VolumeAffine::identity(), "4x4 rows parse");
            bool rejected = false;
            try { reg::parseAffine("1 0 0\n0 1 0"); } catch (const std::exception&) { rejected = true; }
            require(rejected, "a matrix of the wrong size is refused");
            rejected = false;
            try { reg::parseAffine("0 0 0 0 0 0 0 0 0 0 0 0"); } catch (const std::exception&) { rejected = true; }
            require(rejected, "a singular matrix is refused");

            registerVolumeTransform(*session, attachment, "vol3", "vol1", VolumeAffine::scale(4), "test scan");
            const auto withNew = relatedTo("vol1");
            const auto vol3 = std::find_if(withNew.begin(), withNew.end(), [](const auto& r) { return r.volume == "vol3"; });
            require(vol3 != withNew.end() && vol3->status == vcr::catalog::TransformStatus::Resolved &&
                    vol3->routes.front().forward == VolumeAffine::scale(4), "a registered affine relates its volume");
            require(session->volumeTransforms(attachment).graph.describe(vol3->routes.front().path).find("test scan") != std::string::npos,
                    "routes are described by registration name");
        }

        // The volume at working level 1 is the same volume in half its voxels:
        // surfaces are listed at that scale, and those made there are kept in
        // the volume's own voxels at it, seen at full scale in the full volume.
        const std::filesystem::path volumeRoot2 = fs::path(dir.path().toStdString()) / "level.zarr";
        const vcr::zarr::CreateOptions levelZero2{.shape = {2, 2, 2}, .chunks = {2, 2, 2}, .compressor = "", .overwrite = true};
        vcr::zarr::Writer::create(volumeRoot2 / "0", levelZero2);
        std::ofstream(volumeRoot2 / "meta.json") << nlohmann::json{{"type", "vol"}, {"uuid", "vol1"}, {"name", "vol1"}, {"format", "zarr"}, {"width", 2}, {"height", 2}, {"slices", 2}, {"voxelsize", 1.0}}.dump();
        const auto level = Volume::New(volumeRoot2);
        const VolumeVoxels atHalf{volume->id(), 0.5};
        const auto atLevel = util::newUuid();
        {
            ObjectRecord record; record.uuid = atLevel; record.kind = "surface"; record.name = "at-level";
            record.meta = nlohmann::json{{"coordinates", vc::objects::volumeCoordinates(atHalf)}}.dump();
            storeSurface(*session, attachment, record, quad_surface_geometry(grid));
        }
        catalog.setSource(attachment, level, atHalf);
        pump([&] { const auto* row = catalog.row(native); return !catalog.loading() && row && row->mapping; },
             "the level lists the surfaces of its volume");
        require(*catalog.row(native)->mapping == VolumeAffine::scale(0.5), "seen at the level's scale");
        require(catalog.row(atLevel)->toolInput(), "tools at the level take surfaces made there");
        catalog.setSource(attachment, volume, {volume->id()});
        pump([&] { const auto* row = catalog.row(atLevel); return !catalog.loading() && row && row->mapping; },
             "the full volume lists surfaces made at the level");
        require(*catalog.row(atLevel)->mapping == VolumeAffine::scale(2), "seen at the full volume's scale");

        catalog.setSource(std::nullopt, volume, {volume->id()});
        require(catalog.rows().empty(), "no attachment lists nothing");

        // A cold intersection query waits for every selected placeholder and
        // returns their crossings together, without fetching unrelated surfaces.
        {
            const auto remotePath = fs::path(dir.path().toStdString()) / "remote.vcobj";
            const std::vector<std::string> ids{util::newUuid(), util::newUuid(), util::newUuid(), util::newUuid()};
            {
                auto db = ObjectStore::create(remotePath, options);
                auto txn = db.write();
                for (const auto& uuid : ids) {
                    ObjectRecord record;
                    record.uuid = uuid;
                    record.kind = "surface";
                    record.storageKind = "file";
                    record.storageRef = uuid;
                    record.meta = nlohmann::json{{"coordinates", volumeCoordinates(volume->id(), 1)},
                                                 {"published", true}}.dump();
                    record.surface.emplace();
                    record.surface->bbox = std::array<double, 6>{0, 0, 1, 2, 2, 1};
                    db.upsertObject(txn, record);
                }
                txn.commit();
            }
            // The session owns the fetch thread; destroy it before its captures.
            std::atomic_int fetchCount{0};
            ObjectStoreSession remoteSession;
            remoteSession.setGeometryFetcher("published",
                [&](ObjectStore& store, const std::string& uuid, const ObjectStoreSession::FetchWrite& write) {
                    if (uuid == ids[2]) throw std::runtime_error("test fetch failure");
                    const auto selected = store.currentObjectRevision(store.read(), uuid)->reference();
                    ++fetchCount;
                    write({{uuid, selected}}, [&](auto& db, auto& txn) {
                        db.putGeometry(txn, uuid, quad_surface_geometry(grid));
                    });
                });
            const auto remote = remoteSession.attach(remotePath, options);
            RegionSlice slice;
            slice.origin = {0, 1, 0};
            slice.u = {1, 0, 0};
            slice.v = {0, 0, 1};
            slice.normal = {0, 1, 0};
            slice.localBounds = {-1, -1, -1, 3, 3, 1};
            RegionOptions query;
            query.uuids = std::vector<std::string>{ids[0], ids[1]};
            const auto cold = SurfaceCatalog::region(remoteSession, {remote}, {volume->id()}, slice, query);
            std::set<std::string> reached;
            for (const auto& [attachment, uuid] : cold.remote) reached.insert(uuid);
            require(cold.runs.empty() && reached == std::set<std::string>{ids[0], ids[1]},
                    "a cold query lists the selected placeholders it reached");
            for (const auto& [attachment, uuid] : cold.remote) remoteSession.ensureGeometry(attachment, uuid);
            const auto crossings = SurfaceCatalog::region(remoteSession, {remote}, {volume->id()}, slice, query);
            std::set<std::string> crossed;
            for (const auto& run : crossings.runs) crossed.insert(run.objectUuid);
            require(crossings.complete && crossings.remote.empty() && crossed == std::set<std::string>{ids[0], ids[1]} &&
                        fetchCount == 2,
                    "fetched placeholders are read, and only the selected surfaces were fetched");
            const auto warm = SurfaceCatalog::region(remoteSession, {remote}, {volume->id()}, slice, query);
            require(warm.complete && warm.runs.size() == crossings.runs.size() && fetchCount == 2,
                    "warm queries reuse fetched geometry");
            query.uuids = std::vector<std::string>{ids[2]};
            const auto failing = SurfaceCatalog::region(remoteSession, {remote}, {volume->id()}, slice, query);
            bool failed = false;
            try { for (const auto& [attachment, uuid] : failing.remote) remoteSession.ensureGeometry(attachment, uuid); }
            catch (const GeometryUnavailable&) { failed = true; }
            require(failing.remote.size() == 1 && failed, "fetch errors are reported to the fetcher");
            query.uuids = std::vector<std::string>{ids[3]};
            const auto cancelled = SurfaceCatalog::region(remoteSession, {remote}, {volume->id()}, slice, query,
                                                          [] { return true; });
            require(!cancelled.complete && cancelled.runs.empty() && fetchCount == 2,
                    "cancelled queries neither publish intersections nor fetch more surfaces");
        }
        // Durable saves keep the editor's draft (marked saved, not
        // checkpointed); an unsaved later edit is checkpointed and recovered.
        {
            const auto draftDirectory = fs::path(dir.path().toStdString()) / "drafts";
            cv::Mat_<cv::Vec3f> stored(3, 3);
            session->readStore(attachment, [&](const StoreReader& reader, const auto&) {
                const auto view = GeometrySnapshot(reader).surface(native);
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c) {
                        const auto p = view.vertex(r, c);
                        stored(r, c) = {p[0], p[1], p[2]};
                    }
            });
            ObjectVersion saved;
            {
                auto durable = std::make_shared<ObjectStoreSession>();
                SessionDrafts drafts(durable);
                require(drafts.start(draftDirectory, 0) && drafts.recoveredDrafts().empty(), "draft directory in use");
                const auto store = durable->attach(path, options);
                const auto pin = pinOf(store, *durable->currentObject(store, native), durable->status(store).generation);
                QuadSurface surface(stored, {1.f, 1.f});
                surface.id = native;
                const auto coordinates = vc::objects::volumeCoordinates(volume->id(), 1);
                durable->setDraft(native, quad_surface_grid(surface), coordinates, store, pin.reference());
                durable->markDraftSaved(native, durable->draftRevision(native));
                const auto drafted = [&](int row, int column, cv::Vec3f point) {
                    (*surface.rawPointsPtr())(row, column) = point;
                    const vc::geometry::SurfacePoint p{point[0], point[1], point[2]};
                    durable->updateDraft(native, row, column, 1, 1, std::span(&p, 1));
                };
                drafted(0, 1, {7.f, 7.f, 7.f});
                SurfaceStoreEdit edit(durable, pin);
                edit.save(surface, cv::Rect(1, 0, 1, 1), {}, durable->draftRevision(native));
                saved = edit.pin().reference();
                const auto state = durable->draftState(native);
                require(saved.version == pin.reference().version + 1 && state && state->saved && state->base == saved &&
                        drafts.checkpointNow(), "the save keeps the draft as saved");
                const auto files = [&] {
                    std::size_t n = 0;
                    for (const auto& entry : fs::directory_iterator(draftDirectory))
                        n += entry.path().filename().string().rfind("draft-", 0) == 0;
                    return n;
                };
                require(files() == 0, "a saved draft is not checkpointed");
                drafted(2, 2, {8.f, 8.f, 8.f});
                cv::Mat_<uint8_t> mask(3, 3, uint8_t(255));
                mask(0, 2) = 0;
                surface.setChannel("mask", mask);
                (*surface.rawPointsPtr())(0, 2) = {-1, -1, -1};
                durable->setDraft(native, quad_surface_grid(surface), coordinates, store, saved);
                require(drafts.checkpointNow() && files() == 1, "an unsaved edit is checkpointed");
            }
            auto restarted = std::make_shared<ObjectStoreSession>();
            SessionDrafts drafts(restarted);
            require(drafts.start(draftDirectory, 0) && drafts.recovered(native), "the unsaved edit is recovered");
            const auto contents = restarted->draftContents(native);
            require(contents && contents->surface.points[8] == vc::geometry::SurfacePoint{8, 8, 8} &&
                    contents->surface.points[1] == vc::geometry::SurfacePoint{7, 7, 7} &&
                    restarted->draftState(native)->base == saved, "recovered grid and base");
            const auto store = restarted->attach(path, options);
            auto opened = SurfaceCatalog::open(restarted, store, {volume->id()}, native);
            SessionDrafts::restoreSurface(*opened.surface, contents->surface);
            require(opened.surface->channel("mask", SURF_CHANNEL_NORESIZE).at<uint8_t>(0, 2) == 0,
                    "restoring a draft replaces the open surface's validity mask");
            SurfaceStoreEdit edit(restarted, opened.pin, opened.view);
            edit.save(*opened.surface, cv::Rect(0, 0, 3, 3), {"mask"}, contents->revision);
            restarted->readStore(store, [&](const StoreReader& reader, const auto&) {
                const auto view = GeometrySnapshot(reader).surface(native);
                const auto tile = view.readTile(0, 0, 3, 3);
                require(!tile.validity[2] && tile.points[2] == vc::geometry::SurfacePoint{stored(0, 2)[0], stored(0, 2)[1], stored(0, 2)[2]},
                        "saving a recovered mask keeps the original stored coordinates");
                require(tile.points[8] == vc::geometry::SurfacePoint{8, 8, 8}, "recovered vertex edits are saved too");
            });
            restarted->clearDraft(native);
            drafts.forgetRecovered(native);
            require(!drafts.recovered(native), "discarded");
        }
#ifdef VC3D_TEST_HOSTED
        // A hosted store: the catalog lists and opens its surfaces, edits save
        // through the service, and an outage is reported and fails saves cleanly.
        {
            const auto hostedPath = fs::path(dir.path().toStdString()) / "hosted.vcobj";
            std::string uuid;
            {
                auto store = ObjectStore::create(hostedPath, options);
                auto write = store.write();
                ObjectRecord record; record.kind = "surface"; record.name = "hosted";
                record.meta = nlohmann::json{{"coordinates", vc::objects::volumeCoordinates(volume->id(), 1)}}.dump();
                uuid = store.upsertObject(write, record);
                store.putGeometry(write, uuid, quad_surface_geometry(grid));
                write.commit();
            }
            server::ServerOptions serverOptions;
            auto service = std::make_unique<server::Server>(hostedPath, serverOptions);
            service->start();
            serverOptions.port = service->port();
            const auto endpoint = "http://127.0.0.1:" + std::to_string(serverOptions.port);
            auto hostedSession = std::make_shared<ObjectStoreSession>();
            HostedSessionOptions hostedOptions;
            hostedOptions.author = "surface-catalog-test";
            hostedOptions.pollInterval = std::chrono::hours(1);
            hostedOptions.client.retries = 0;
            hostedOptions.client.connectTimeoutMs = 500;
            const auto hosted = hostedSession->attachHosted(endpoint, hostedOptions);
            require(hostedSession->location(hosted) == endpoint && hostedSession->freshness(hosted)->error.empty(),
                    "hosted attachment");
            SurfaceCatalog hostedCatalog(hostedSession);
            hostedCatalog.setSource(hosted, volume, {volume->id()});
            QElapsedTimer timer; timer.start();
            while ((hostedCatalog.loading() || hostedCatalog.rows().size() != 1) && timer.elapsed() < 10000) {
                for (const auto& event : hostedSession->takeEvents()) hostedCatalog.handle(event);
                QCoreApplication::processEvents();
                QThread::msleep(1);
            }
            require(hostedCatalog.rows().size() == 1 && hostedCatalog.row(uuid), "hosted surfaces are listed");
            auto opened = hostedCatalog.open(uuid);
            require(opened.editable && opened.pin.reference().version == 1, "hosted surfaces open editable");
            SurfaceStoreEdit edit(hostedSession, opened.pin);
            auto& points = *opened.surface->rawPointsPtr();
            const auto vertexAt = [&](int row, int column) {
                cv::Vec3f value;
                hostedSession->readStore(hosted, [&](const StoreReader& reader, const auto&) {
                    const auto p = GeometrySnapshot(reader).surface(uuid).vertex(row, column);
                    value = {p[0], p[1], p[2]};
                });
                return value;
            };
            points(1, 1) = {4.f, 4.f, 4.f};
            edit.save(*opened.surface, cv::Rect(1, 1, 1, 1));
            require(edit.pin().reference().version == 2 && vertexAt(1, 1) == cv::Vec3f(4, 4, 4), "hosted save");

            // The service goes away: the check reports it, a save fails before
            // sending anything (its reads need the service), and nothing is pending.
            service.reset();
            hostedSession->refresh(hosted);
            require(!hostedSession->freshness(hosted)->error.empty(), "an unanswered check is reported");
            points(0, 0) = {6.f, 6.f, 6.f};
            bool failed = false;
            try { edit.save(*opened.surface, cv::Rect(0, 0, 1, 1)); } catch (const std::exception&) { failed = true; }
            require(failed && hostedSession->pendingSubmissions().empty() && edit.pin().reference().version == 2,
                    "a save without the service fails cleanly");
            service = std::make_unique<server::Server>(hostedPath, serverOptions);
            service->start();
            hostedSession->refresh(hosted);
            require(hostedSession->freshness(hosted)->error.empty(), "current again");
            points(2, 2) = {9.f, 9.f, 9.f};
            edit.save(*opened.surface, cv::Rect(0, 0, 3, 3));
            require(edit.pin().reference().version == 3 && vertexAt(0, 0) == cv::Vec3f(6, 6, 6) && vertexAt(2, 2) == cv::Vec3f(9, 9, 9),
                    "the next save carries the edits");
            hostedSession->detach(hosted);
        }
#endif
        // Growing a masked surface opened through a view (the VC3D tracer path:
        // invalidateMask() + grid expansion) must not leave a gap of old mask zeros
        // between the original surface and the grown extension when reopened.
        {
            cv::Mat_<cv::Vec3f> initial(3, 3, cv::Vec3f(-1.f, -1.f, -1.f));
            cv::Mat_<uint8_t> initialMask(3, 3, uint8_t(0));
            for (int r = 0; r < 2; ++r) {
                for (int c = 0; c < 3; ++c) {
                    initial(r, c) = {float(c), float(r), 2.f};
                    initialMask(r, c) = 255;
                }
            }
            QuadSurface seed(initial, {1.f, 1.f});
            seed.setChannel("mask", initialMask);
            const auto uuid = util::newUuid();
            ObjectRecord record;
            record.uuid = uuid;
            record.kind = "surface";
            record.name = "masked-growth";
            record.meta = nlohmann::json{{"coordinates", vc::objects::volumeCoordinates(volume->id(), 1)}}.dump();
            storeSurface(*session, attachment, record, quad_surface_geometry(seed));

            auto openedMasked = SurfaceCatalog::open(session, attachment, {volume->id()}, uuid);
            SurfaceStoreEdit edit(session, openedMasked.pin, openedMasked.view);
            cv::Mat_<cv::Vec3f> expanded(5, 3);
            for (int r = 0; r < 5; ++r)
                for (int c = 0; c < 3; ++c) expanded(r, c) = {float(c), float(r), 2.f};
            *openedMasked.surface->rawPointsPtr() = expanded;
            openedMasked.surface->invalidateMask();
            edit.save(*openedMasked.surface, cv::Rect(0, 0, 3, 5));

            const auto reopened = SurfaceCatalog::open(session, attachment, {volume->id()}, uuid);
            const auto& pts = *reopened.surface->rawPointsPtr();
            require(pts.rows == 5 && pts.cols == 3, "reopened grown surface keeps its new size");
            for (int r = 0; r < 5; ++r)
                for (int c = 0; c < 3; ++c)
                    require(pts(r, c) == cv::Vec3f(float(c), float(r), 2.f),
                            "grown surface reopens connected without an old-mask gap");
        }
        session->detach(attachment);
        std::cout << "surface catalog tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "surface catalog test: " << error.what() << '\n';
        return 1;
    }
}
