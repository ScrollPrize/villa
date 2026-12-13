#include "TestSupport.hpp"
#include "vc_object_store/objects/StoreReader.hpp"
#include "vc_object_store/Tiff.hpp"
#include "vc_object_store/geometry/Geometry.hpp"
#include "vc_object_store/object_links/ObjectLinks.hpp"
#include "vc_object_store/objects/GeometryExport.hpp"
#include "vc_object_store/objects/ObjectCollection.hpp"
#include "vc_object_store/objects/GeometryIngest.hpp"
#include "vc_object_store/objects/SurfaceCreate.hpp"
#include "vc_object_store/objects/ObjectStoreSession.hpp"
#include "vc_object_store/objects/ObjectStoreSession.hpp"
#include "vc_object_store/store/GeometryViews.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <atomic>
#include <fstream>
#include <iostream>
#include <memory>

using namespace vc::objects;
namespace fs = std::filesystem;

namespace {
// VC writes mask.tif as a validity page followed by a render page of another size.
void writeVcMask(const fs::path& path, const cv::Mat_<uint8_t>& mask)
{
    std::unique_ptr<TIFF, decltype(&TIFFClose)> tif(TIFFOpen(path.c_str(), "w"), TIFFClose);
    for (const auto& page : {mask, cv::Mat_<uint8_t>(5, 7, uint8_t(9))}) {
        TIFFSetField(tif.get(), TIFFTAG_IMAGEWIDTH, uint32_t(page.cols));
        TIFFSetField(tif.get(), TIFFTAG_IMAGELENGTH, uint32_t(page.rows));
        TIFFSetField(tif.get(), TIFFTAG_SAMPLESPERPIXEL, 1);
        TIFFSetField(tif.get(), TIFFTAG_BITSPERSAMPLE, 8);
        TIFFSetField(tif.get(), TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
        TIFFSetField(tif.get(), TIFFTAG_ROWSPERSTRIP, uint32_t(page.rows));
        for (int y = 0; y < page.rows; ++y)
            require(TIFFWriteScanline(tif.get(), const_cast<uint8_t*>(page.ptr(y)), uint32_t(y), 0) >= 0, "mask row");
        require(TIFFWriteDirectory(tif.get()), "mask page");
    }
}

std::vector<uint8_t> array(ObjectStore& db, const std::string& uuid, const std::string& name)
{
    auto read = db.read();
    return db.readGeometryArray(read, db.currentGeometry(read, uuid)->uuid, name);
}

vc::geometry::Surface plane(float offset)
{
    vc::geometry::Surface surface{33, 33, {1, 1}, {}};
    for (int r = 0; r < 33; ++r)
        for (int c = 0; c < 33; ++c) surface.points.push_back({float(c) + offset, float(r), 20});
    return surface;
}
}

int main() try
{
    TemporaryDirectory directory;
    OpenOptions options; options.author = "tifxyz-test";
    auto db = ObjectStore::create(directory.path / "objects.vcobj", options);

    // A tifxyz as VC writes it: a two-page mask at twice the grid and an ink
    // channel rendered at 2x rows and 3x columns.
    const int rows = 8, cols = 10;
    const auto source = directory.path / "segment";
    fs::create_directory(source);
    cv::Mat_<float> x(rows, cols), y(rows, cols), z(rows, cols, 20.f);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) { x(r, c) = float(c); y(r, c) = float(r); }
    z(5, 6) = 0;  // missing coordinates
    writeTiff(source / "x.tif", x); writeTiff(source / "y.tif", y); writeTiff(source / "z.tif", z);
    cv::Mat_<uint8_t> mask(2 * rows, 2 * cols, uint8_t(255));
    mask(7, 9) = 128;  // one covered pixel below 255 invalidates vertex (3,4)
    writeVcMask(source / "mask.tif", mask);
    cv::Mat_<float> ink(2 * rows, 3 * cols);
    for (int i = 0; i < int(ink.total()); ++i) ink(i / ink.cols, i % ink.cols) = float(i) * 0.5f;
    writeTiff(source / "ink.tif", ink, -1, 0, 0);
    std::ofstream(source / "meta.json") << nlohmann::json{{"uuid", util::newUuid()}, {"scale", {1, 1}},
        {"format", "tifxyz"}, {"type", "seg"}, {"tags", {{"approved", {{"user", "reviewer"}}}}}}.dump();

    const auto report = ingestGeometrySource(db, "surface", source);
    require(report.ingested == 1 && report.problems.empty(), "tifxyz with a VC mask ingests");
    std::string uuid;
    {
        auto read = db.read();
        const auto object = db.selectObjects(read, {})[0];
        uuid = object.uuid;
        require(object.tags == std::vector<std::string>{"approved"}, "meta.json status tags become record tags");
    }

    std::vector<uint8_t> expectedValid(rows * cols, 255);
    expectedValid[3 * cols + 4] = 0;
    require(array(db, uuid, "valid") == expectedValid, "mask page 0 becomes per-vertex validity");
    const auto points = array(db, uuid, "points");
    float stored[3]; std::memcpy(stored, points.data() + (3 * cols + 4) * 12, 12);
    require(stored[0] == 4 && stored[1] == 3 && stored[2] == 20, "validity is not baked into points");
    std::memcpy(stored, points.data() + (5 * cols + 6) * 12, 12);
    require(stored[0] == -1 && stored[1] == -1 && stored[2] == -1, "z <= 0 is the missing-coordinate sentinel");
    require(array(db, uuid, "ink") == std::vector<uint8_t>(ink.datastart, ink.dataend), "finer channel keeps exact samples");

    {
        GeometrySnapshot snapshot(db);
        const auto view = snapshot.surface(uuid);
        require(!view.valid(3, 4) && !view.valid(5, 6) && view.valid(0, 0), "views apply validity and sentinels");
        const auto tile = view.readTile(2, 3, 3, 3);
        require(tile.validity.size() == 9 && !tile.valid(1, 1) && tile.valid(0, 0), "tiles carry validity");
        const auto owned = view.load();
        require(owned.validity == expectedValid && owned.channels.size() == 1 && owned.channels[0].name == "ink",
                "owned surfaces carry validity and channels");
        const auto data = vc::geometry::encode(owned);
        require(data.arrays.size() == 3, "encode keeps validity and channels");
    }

    // An ink prediction rendered at 2x attaches as a channel of the stored surface.
    cv::Mat_<uint8_t> prediction(2 * rows, 2 * cols, uint8_t(3));
    writeTiff(directory.path / "prediction.tif", prediction);
    {
        auto txn = db.write();
        importSurfaceChannel(db, txn, uuid, "ink_prediction", directory.path / "prediction.tif");
        txn.commit();
    }
    require(array(db, uuid, "ink_prediction") == std::vector<uint8_t>(prediction.datastart, prediction.dataend),
            "imported channels keep exact samples");
    {
        cv::Mat_<uint8_t> misaligned(2 * rows + 1, 2 * cols, uint8_t(3));
        writeTiff(directory.path / "misaligned.tif", misaligned);
        auto txn = db.write();
        mustFail([&] { importSurfaceChannel(db, txn, uuid, "bad", directory.path / "misaligned.tif"); });
    }

    // Export writes VC's mask (single page, grid resolution) and the channel;
    // ingesting that export reproduces the stored arrays.
    const auto exported = directory.path / "exported";
    exportGeometry(db, uuid, exported);
    const auto exportedMask = readTiffSamples(exported / "mask.tif");
    require(exportedMask.width == uint32_t(cols) && exportedMask.height == uint32_t(rows) &&
            exportedMask.bytes == expectedValid, "valid exports as mask.tif");
    auto other = ObjectStore::create(directory.path / "other.vcobj", options);
    require(ingestGeometrySource(other, "surface", exported).ingested == 1, "export ingests");
    for (const auto* name : {"points", "valid", "ink", "ink_prediction"})
        require(array(other, uuid, name) == array(db, uuid, name), "export round-trips every array");

    // vc_grow_seg_from_seed creates surfaces with its meta.json, whose
    // "source" is the tool's name; export keeps it instead of failing.
    {
        GeometrySnapshot snapshot(db);
        auto grown = vc::geometry::encode(snapshot.surface(uuid).load());
        const auto grownUuid = util::newUuid();
        {
            auto txn = db.write();
            createSurface(db, txn, grownUuid, "auto_grown", {}, nlohmann::json::object(),
                          {"vc_grow_seg_from_seed", {{"steps", 20}}, {}},
                          {{"source", "vc_grow_seg_from_seed"}, {"vc_gsfs_mode", "seed"}}, grown);
            txn.commit();
        }
        const auto grownExport = directory.path / "grown-export";
        exportGeometry(db, grownUuid, grownExport);
        const auto grownMeta = nlohmann::json::parse(std::ifstream(grownExport / "meta.json"));
        require(grownMeta.at("source") == "vc_grow_seg_from_seed", "a tool-name source survives export");
        require(grownMeta.at("uuid") == grownUuid, "the grown surface exports under its UUID");
    }

    // A mask that is not a whole multiple of the grid is rejected, not ignored.
    writeVcMask(source / "mask.tif", cv::Mat_<uint8_t>(rows + 1, cols, uint8_t(255)));
    require(!ingestGeometrySource(other, "surface", source).problems.empty(), "misaligned masks are rejected");

    // Discovery treats invalid vertices as holes: masking the whole overlap
    // removes the link between two coincident planes.
    std::array<std::string, 2> planes;
    for (auto& id : planes) {
        auto txn = db.write();
        ObjectRecord record; record.kind = "surface";
        id = db.upsertObject(txn, record);
        db.putGeometry(txn, id, vc::geometry::encode(plane(0)));
        txn.commit();
    }
    vc::object_links::SurfaceOverlapParams params; params.surfaceUuids = {planes[0], planes[1]};
    require(vc::object_links::linkSurfaceOverlaps(db, params).edgesCreated == 1, "coincident planes link");
    {
        auto txn = db.write();
        for (const auto& edge : db.edgesOf(txn, planes[1])) db.removeEdge(txn, edge.uuid);
        const auto revision = db.currentGeometry(txn, planes[1])->uuid;
        GeometryArray invalid{"valid", "|u1", {33, 33}, std::vector<uint8_t>(33 * 33, 0)};
        db.updateSurfaceChannels(txn, planes[1], {invalid}, {}, revision);
        txn.commit();
    }
    require(vc::object_links::linkSurfaceOverlaps(db, params).edgesCreated == 0, "masked vertices do not link");

    // A folder of surfaces ingests into a session attachment one surface at a
    // time: a broken one is reported and the rest are stored.
    const auto folder = directory.path / "folder";
    for (const auto* name : {"b", "a", "broken"}) {
        const auto surfaceDir = folder / name;
        fs::create_directories(surfaceDir);
        writeTiff(surfaceDir / "x.tif", x); writeTiff(surfaceDir / "y.tif", y);
        if (std::string(name) != "broken") writeTiff(surfaceDir / "z.tif", z);
        std::ofstream(surfaceDir / "meta.json") << nlohmann::json{{"uuid", util::newUuid()}, {"scale", {1, 1}},
            {"format", "tifxyz"}, {"type", "seg"}, {"tags", {"reviewed"}}}.dump();
    }
    fs::create_directory(folder / "notes");
    const auto sessionPath = directory.path / "session.vcobj";
    ObjectStore::create(sessionPath, options);
    ObjectStoreSession session;
    auto attachment = session.attach(sessionPath, options);
    session.takeEvents();
    std::vector<std::string> progressed;
    const auto folderReport = ingestGeometrySource(session, attachment, "surface", folder,
        [&](const auto& update) { if (!update.detail.empty()) progressed.emplace_back(update.detail); },
        "{}", {"folder", "reviewed"});
    require(folderReport.ingested == 2 && folderReport.problems.size() == 1 &&
            folderReport.problems[0].find("broken") != std::string::npos, "a folder ingests each surface on its own");
    require(folderReport.uuids.size() == 2 && folderReport.existing.empty() && !folderReport.cancelled &&
            !folderReport.fatalError, "the report names the created surfaces");
    require(progressed == std::vector<std::string>{"a", "b", "broken"}, "surfaces ingest in name order");
    bool surfacesCommitted = false;
    for (const auto& event : session.takeEvents())
        surfacesCommitted |= event.kind == StoreSessionEvent::Kind::Committed && event.touches({"surface"});
    require(surfacesCommitted, "session observers see the ingested surfaces");
    session.readStore(attachment, [&](const StoreReader& reader, const auto&) {
        ObjectSelection kind; kind.kind = "surface";
        const auto surfaces = reader.selectObjects(kind);
        require(surfaces.size() == 2, "the session store holds both surfaces");
        for (auto object : surfaces) {
            std::sort(object.tags.begin(), object.tags.end());
            require(object.tags == std::vector<std::string>{"folder", "reviewed"}, "import tags join the source's own");
        }
    });
    require(!ingestGeometrySource(session, attachment, "surface", folder / "notes").problems.empty(),
            "a folder without surfaces is reported");
    {
        // A repeated import reports the identities the store already has.
        const auto again = ingestGeometrySource(session, attachment, "surface", folder);
        auto existing = again.existing, created = folderReport.uuids;
        std::sort(existing.begin(), existing.end()); std::sort(created.begin(), created.end());
        require(again.ingested == 0 && again.uuids.empty() && existing == created && again.problems.size() == 3,
                "existing identities are reported, not re-imported");
    }
    {
        // Infrastructure failures stop a stopOnInfrastructureError ingest with what was committed;
        // ordinary problems (the broken surface) do not.
        SourceIngestOptions strict; strict.stopOnInfrastructureError = true;
        const auto store = directory.path / "strict.vcobj";
        ObjectStore::create(store, options);
        auto target = session.attach(store, options);
        const auto failing = [](const util::ProgressUpdate& update) {
            if (update.detail == "b") throw std::runtime_error("injected store failure");
        };
        const auto stopped = ingestGeometrySource(session, target, "surface", folder, failing, "{}", {}, strict);
        require(stopped.fatalError && stopped.fatalError->find("injected store failure") != std::string::npos &&
                stopped.ingested == 1 && stopped.uuids.size() == 1 && stopped.problems.empty() && !stopped.cancelled,
                "an infrastructure failure stops ingestion and keeps the committed surface");
        session.readStore(target, [&](const StoreReader& reader, const auto&) {
            ObjectSelection surfaces; surfaces.kind = "surface";
            require(reader.selectObjects(surfaces).size() == 1, "the surface before the failure stays committed");
        });
        const auto continued = ingestGeometrySource(session, target, "surface", folder, failing);
        require(!continued.fatalError && !continued.problems.empty() &&
                continued.problems.back().find("injected store failure") != std::string::npos,
                "by default the failure is a problem, as before");
        const auto broken = ingestGeometrySource(session, target, "surface", folder / "broken", {}, "{}", {}, strict);
        require(!broken.fatalError && broken.problems.size() == 1, "a malformed source stays an ordinary problem");
        const auto existing = ingestGeometrySource(session, target, "surface", folder / "a", {}, "{}", {}, strict);
        require(!existing.fatalError && existing.existing.size() == 1, "an existing identity stays an ordinary problem");
        const auto declared = directory.path / "declared";
        fs::create_directories(declared);
        writeTiff(declared / "x.tif", x); writeTiff(declared / "y.tif", y); writeTiff(declared / "z.tif", z);
        std::ofstream(declared / "meta.json") << nlohmann::json{{"uuid", util::newUuid()}, {"scale", {1, 1}},
            {"format", "tifxyz"}, {"type", "seg"}, {"coordinates", {{"volume_uuid", "v"}, {"scale_factor", 2}}}}.dump();
        const auto conflict = ingestGeometrySource(session, target, "surface", declared, {},
            R"({"volume_uuid":"v","scale_factor":1})", {}, strict);
        require(!conflict.fatalError && conflict.ingested == 0 && conflict.problems.size() == 1 &&
                conflict.problems[0].find("coordinate conflict") != std::string::npos,
                "a coordinate conflict stays an ordinary problem");

        // Cancellation stops before the next surface and keeps what was committed.
        const auto cancelStore = directory.path / "cancel.vcobj";
        ObjectStore::create(cancelStore, options);
        auto cancelTarget = session.attach(cancelStore, options);
        std::atomic_bool cancel{false};
        const auto cancelled = ingestGeometrySource(session, cancelTarget, "surface", folder,
            [&](const util::ProgressUpdate& update) { if (update.detail == "a") cancel = true; },
            "{}", {}, strict, &cancel);
        require(cancelled.cancelled && cancelled.ingested == 1 && !cancelled.fatalError, "cancellation is reported");

        // A store that cannot take the ingestion is fatal with an empty report.
        auto readOnly = options; readOnly.readOnly = true;
        cancelTarget = session.replace(cancelTarget, cancelStore, readOnly);
        const auto refused = ingestGeometrySource(session, cancelTarget, "surface", folder, {}, "{}", {}, strict);
        require(refused.fatalError && refused.ingested == 0 && refused.uuids.empty(), "session-entry failure is fatal");
        session.detach(cancelTarget);

        // Export runs in a read transaction, on a read-only store too.
        const auto exportTo = directory.path / "exported-read-only";
        auto reader = ObjectStore::open(store, readOnly);
        {
            auto txn = reader.read();
            const auto revision = exportGeometry(reader, txn, stopped.uuids.front(), exportTo);
            require(revision.version > 0 && fs::exists(exportTo / "meta.json"), "a read-only store exports a surface");
            const auto meta = nlohmann::json::parse(std::ifstream(exportTo / "meta.json"));
            require(meta.at("uuid") == stopped.uuids.front(), "export keeps the object UUID");
            mustFail([&] { exportGeometry(reader, txn, stopped.uuids.front(), exportTo); });
            require(exportGeometry(reader, txn, stopped.uuids.front(), exportTo, std::nullopt, true) == revision,
                    "an explicit overwrite republishes the directory");
        }
        session.detach(target);
    }
    auto readOnly = options; readOnly.readOnly = true;
    attachment = session.replace(attachment, sessionPath, readOnly);
    mustFail([&] { ingestGeometrySource(session, attachment, "surface", folder / "a"); });
    {
        // A fiber file without a UUID is named from its file by default; with
        // requireSourceUuids it needs a namespace instead.
        const auto fibers = directory.path / "fibers";
        fs::create_directories(fibers);
        std::ofstream(fibers / "legacy.json") << nlohmann::json{{"type", "vc3d_fiber"}, {"version", 4},
            {"control_point_ids", {0, 1}}, {"control_points", {{{"position", {1, 2, 3}}}, {{"position", {5, 2, 3}}}}},
            {"line_points", {{1, 2, 3}, {5, 2, 3}}}}.dump();
        auto fallback = ObjectStore::create(directory.path / "fallback.vcobj", options);
        const auto named = ingestGeometrySource(fallback, "fiber", fibers);
        require(named.ingested == 1 && named.uuids == std::vector<std::string>{util::nameUuid("vc3d_fiber/legacy.json")},
                "the default keeps the file-name identity");
        SourceIngestOptions strictIdentity; strictIdentity.requireSourceUuids = true;
        auto strictStore = ObjectStore::create(directory.path / "strict-identity.vcobj", options);
        const auto refused = ingestGeometrySource(strictStore, "fiber", fibers, {}, "{}", {}, strictIdentity);
        require(refused.ingested == 0 && refused.problems.size() == 1 &&
                refused.problems[0].find("UUID namespace") != std::string::npos, "strict identity needs a namespace");
        strictIdentity.uuidNamespace = util::newUuid();
        require(ingestGeometrySource(strictStore, "fiber", fibers, {}, "{}", {}, strictIdentity).ingested == 1,
                "a namespace admits it");
    }
    // Historical export uses the selected object's store timeline, not the
    // overlay's (which has no corresponding publication).
    {
        const auto base=directory.path/"export-base.vcobj",overlay=directory.path/"export-overlay.vcobj";
        std::string fiber;ObjectVersion old;
        {auto source=ObjectStore::create(base,options);
            {auto w=source.write();ObjectRecord r;r.kind="fiber";fiber=source.upsertObject(w,r);
                vc::geometry::Fiber line;line.linePoints={{1,2,3},{5,2,3}};
                source.putGeometry(w,fiber,vc::geometry::encode(line));w.commit();}
            {auto r=source.read();old=source.currentObjectRevision(r,fiber)->reference();}
            {auto w=source.write();source.setMeta(w,fiber,"note","true");source.seal(w);w.commit();}}
        {auto collection=ObjectCollection::create(overlay,{base},options);}
        auto target=ObjectStore::open(overlay,options);
        const auto output=directory.path/"inherited-export.json";
        require(exportGeometry(target,fiber,output,old)==old,"export preserves inherited exact version");
        std::ifstream file(output);const auto json=nlohmann::json::parse(file);
        require(json.at("line_points").size()==2,"inherited historical export contains selected geometry");
    }
    std::cout << "surface tifxyz workflow passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
