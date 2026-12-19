// Live S3 tests against PHerc 0172, PHerc 0139 and PHerc 0332 for Volume and
// catalog identity coverage. Set VC_TEST_REQUIRE_NETWORK=1 to make
// failures hard.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "vc/core/types/Volume.hpp"
#include "vc/core/types/VolumePkg.hpp"
#include "vc/lasagna/Dataset.hpp"
#include "vc/lasagna/ProjectVolumes.hpp"
#include "support/TestProject.hpp"
#include <vc_reader/zarr.hpp>
#include <vc_object_store/objects/GeometryCoordinates.hpp>
#include <vc_object_store/store/GeometryViews.hpp>
#include <vc_object_store/objects/ObjectStore.hpp>
#include <vc_reader/catalog.hpp>

#include <cstdlib>
#include <atomic>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr const char* kVolumeUrl =
    "s3://vesuvius-challenge-open-data/PHerc0172/volumes/"
    "20241024131838-7.910um-53keV-masked.zarr";

bool requireNetwork()
{
    const char* env = std::getenv("VC_TEST_REQUIRE_NETWORK");
    return env && env[0] && env[0] != '0';
}

// PHerc 0332's 2.399 um scan publishes a surface prediction and a Lasagna
// dataset, both run at its level 2.
constexpr const char* kPHerc0332Prediction =
    "s3://vesuvius-challenge-open-data/PHerc0332/representations/predictions/surfaces/"
    "20251211183505-surface-20260413222639-surface-m7-L2-th0.2.zarr";
constexpr const char* kPHerc0332LasagnaDir =
    "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0332/representations/predictions/"
    "lasagna/20251211183505-lasagna-20260419180421-L2";
constexpr const char* kPHerc0332LasagnaManifest = "PHerc0332-20251211183505-lasagna-20260724.lasagna.json";
const std::vector<std::string> kAnonymous{"vc-remote-auth:anonymous"};

// PHerc 0332's catalog entry for that scan, as metadata.json publishes it
// (trimmed), with or without its two derived datasets; `predictionLevel` is the
// level the prediction is listed as run at (2, as published).
std::shared_ptr<const vcr::catalog::OpenDataManifest> pherc0332Catalog(bool prediction = true, bool lasagna = true,
                                                                       int predictionLevel = 2)
{
    const auto artifact = [](const char* type, const std::string& path, const std::string& parameters) {
        return std::string(R"({"type": ")") + type + R"(", "origins": [{"path": ")" + path +
               R"(", "access_roots": [{"type": "s3", "url": "s3://vesuvius-challenge-open-data", "usage": "public-read"}]}])" +
               (parameters.empty() ? "" : ", \"parameters\": " + parameters) + "}";
    };
    std::string data = artifact("ome-zarr", "PHerc0332/volumes/20251211183505-2.399um-0.2m-78keV-masked.zarr/", "");
    if (prediction)
        data += ", " + artifact("surface-prediction-zarr",
                                "PHerc0332/representations/predictions/surfaces/"
                                "20251211183505-surface-20260413222639-surface-m7-L2-th0.2.zarr/",
                                R"({"model_id": "20260413222639", "level": )" + std::to_string(predictionLevel) +
                                    R"(, "threshold_value": 0.2})");
    if (lasagna)
        data += ", " + artifact("lasagna",
                                "PHerc0332/representations/predictions/lasagna/20251211183505-lasagna-20260419180421-L2/",
                                R"({"model_id": "20260419180421", "level": 2})");
    return std::make_shared<const vcr::catalog::OpenDataManifest>(vcr::catalog::parseOpenDataManifest(
        R"({"samples": {"PHerc0332": {"volumes": {"20251211183505": {"id": "20251211183505", "sample_id": "PHerc0332",
          "suffix": "masked.zarr", "properties": {"pixel_size_um": 2.399, "shape": [33592, 15761, 15761]},
          "data": [)" + data + "]}}}}}"));
}

std::string fileText(const std::filesystem::path& path)
{
    std::ostringstream text;
    text << std::ifstream(path).rdbuf();
    return text.str();
}

std::shared_ptr<Volume> openPredictionOrSkip(const vcr::catalog::OpenDataManifest* catalog)
{
    try {
        return Volume::NewFromUrl(kPHerc0332Prediction, vc::project::catalogVolumeMetadata(catalog, kPHerc0332Prediction),
                                  false);
    } catch (const std::exception& e) {
        if (requireNetwork()) FAIL("PHerc0332 prediction open failed: " << e.what());
        MESSAGE("Skipping (network unavailable?): " << e.what());
        return nullptr;
    }
}

std::shared_ptr<Volume> openOrSkip()
{
    try {
        return Volume::NewFromUrl(kVolumeUrl);
    } catch (const std::exception& e) {
        if (requireNetwork()) FAIL("Volume::NewFromUrl failed: " << e.what());
        MESSAGE("Skipping (network unavailable?): " << e.what());
        return nullptr;
    }
}

} // namespace

TEST_CASE("Catalog PHerc0139 scan reopens with the object-store volume identity")
{
    const std::string url =
        "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/volumes/"
        "20260102150214-2.399um-0.2m-78keV-masked.zarr";
    std::shared_ptr<Volume> untagged;
    try {
        untagged = Volume::NewFromUrl(url, nlohmann::json::object(), false);
    } catch (const std::exception& e) {
        if (requireNetwork()) FAIL("PHerc0139 remote open failed: " << e.what());
        MESSAGE("Skipping (network unavailable?): " << e.what());
        return;
    }
    const nlohmann::json fiber = {
        {"coordinates", {{"volume_uuid", "20260102150214"}, {"scale_factor", 1}}}};
    // Reproduce the URL-derived identity mismatch before the catalog names the volume.
    CHECK_FALSE(vc::objects::geometryScaleToVolume(fiber, untagged->id()).has_value());

    const auto store = vc::test::createTestProject();
    vc::project::LoadOptions deferred;
    deferred.deferResolution = true;
    deferred.failOnRemoteError = true;
    deferred.catalog = std::make_shared<const vcr::catalog::OpenDataManifest>(vcr::catalog::parseOpenDataManifest(R"({
      "samples": {"PHerc0139": {"volumes": {"20260102150214": {"id": "20260102150214",
        "suffix": "20260102150214-2.399um-0.2m-78keV-masked.zarr", "properties": {"pixel_size_um": 2.399},
        "data": [{"type": "zarr", "origins": [{"path": "PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr",
          "access_roots": [{"type": "https", "url": "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/",
                            "usage": "public-read"}]}]}]}}}}})"));
    auto project = store.open(deferred);
    REQUIRE(project->addVolumeEntry(url, {"vc-remote-auth:anonymous"}));
    // A working level is the same entry, not a second volume.
    CHECK_FALSE(project->addVolumeEntry(url + "#vc-base-scale=2", {"vc-remote-auth:anonymous"}));
    project = store.open(deferred);
    project->resolveDeferredEntries();
    const auto volume = project->volume("20260102150214");
    REQUIRE(volume);
    CHECK(volume->shape() == untagged->shape());
    // Changing the annotation identity must reuse the pre-existing URL cache,
    // including the process cache shared with manually opened remote volumes.
    CHECK(untagged->remotePersistentCachePath() ==
          vcr::zarr::decodedCachePath(untagged->remoteCacheRoot(), untagged->sourceLocation()));
    CHECK(volume->remotePersistentCachePath() == untagged->remotePersistentCachePath());
    // vc_reader opens both at the same source, so in the same cache folder.
    CHECK(volume->sourceLocation() == untagged->sourceLocation());
    CHECK(vc::objects::geometryScaleToVolume(fiber, volume->id()) == 1.0);
    CHECK(vc::objects::volumeCoordinates(volume->id(), 1) == fiber.at("coordinates"));
    REQUIRE(project->volumeIDs() == std::vector<std::string>{"20260102150214"});
    CHECK(vc::project::annotationVolume(project.get(), *volume).volume == "20260102150214");

    // The same volume at working level 2: its ID, entry and objects stay; its
    // voxels are 4 of the volume's own.
    const auto levelZeroCache = volume->remotePersistentCachePath();
    REQUIRE(project->setVolumeLevel("20260102150214", 2));
    CHECK_FALSE(project->setVolumeLevel("20260102150214", 2));
    const auto coarse = project->volume("20260102150214");
    REQUIRE(coarse);
    CHECK(coarse != volume);
    CHECK(coarse->baseScaleLevel() == 2);
    CHECK(project->volumeEntries().size() == 1);
    CHECK(project->volumeEntries().front().location == url + "#vc-base-scale=2");
    const auto view = project->catalogView(coarse->id());
    REQUIRE(view);
    CHECK((view->sampleId == "PHerc0139" && view->volumeId == "20260102150214" && view->level == 2 && view->source));
    CHECK(project->overlayCompatible(coarse->id(), coarse->id()));
    CHECK(coarse->voxelSize() == doctest::Approx(4 * 2.399));
    // Every working level reads the physical pyramid's one cache.
    CHECK(coarse->remotePersistentCachePath() == levelZeroCache);
    // Objects made on it are kept in the volume's own voxels, at its scale.
    const auto annotation = vc::project::annotationVolume(project.get(), *coarse);
    CHECK(annotation.volume == "20260102150214");
    CHECK(annotation.scale == 0.25);
    REQUIRE(annotation.voxelSizeUm);
    CHECK(*annotation.voxelSizeUm == doctest::Approx(2.399));
    // The project reopens at the level, and goes back to level 0.
    project = store.open(deferred);
    project->resolveDeferredEntries();
    REQUIRE(project->volume("20260102150214"));
    CHECK(project->volume("20260102150214")->baseScaleLevel() == 2);
    REQUIRE(project->setVolumeLevel("20260102150214", 0));
    CHECK(project->volumeEntries().front().location == url);
    CHECK(project->volume("20260102150214")->remotePersistentCachePath() == levelZeroCache);

    // Optional read-only validation against a converted copy of the PHerc0139 fiber store.
    if (const char* path = std::getenv("VC_TEST_CATALOG_FIBER_STORE")) {
        vc::objects::OpenOptions options;
        options.readOnly = true;
        auto store = vc::objects::ObjectStore::open(path, options);
        auto txn = store.read();
        vc::objects::ObjectSelection selection;
        selection.kind = "fiber";
        const auto all = store.selectObjects(txn, selection);
        REQUIRE_FALSE(all.empty());
        selection.volume = untagged->id();
        CHECK(store.selectObjects(txn, selection).empty());
        selection.volume = volume->id();
        const auto matched = store.selectObjects(txn, selection);
        CHECK(matched.size() == all.size());
        CHECK(store.unboundObjectCount(txn, "fiber", volume->id()) == 0);
        for (const auto& object : matched)
            CHECK(vc::objects::geometryScaleToVolume(nlohmann::json::parse(object.meta), volume->id()) == 1.0);
        MESSAGE("Matched " << matched.size() << " real fibers to " << volume->id());
    }
}


TEST_CASE("Open Data bucket locations in every spelling need a catalog entry")
{
    using vc::project::isOpenDataBucketLocation;
    CHECK(isOpenDataBucketLocation(kPHerc0332Prediction));
    CHECK(isOpenDataBucketLocation(std::string(kPHerc0332Prediction) + "/#vc-base-scale=2"));
    CHECK(isOpenDataBucketLocation("https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0332/a.zarr"));
    CHECK(isOpenDataBucketLocation("https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0332/a.zarr"));
    CHECK(isOpenDataBucketLocation("s3+us-east-1://vesuvius-challenge-open-data/PHerc0332/a.zarr"));
    CHECK_FALSE(isOpenDataBucketLocation("s3://vesuvius-challenge-open-data-mirror/PHerc0332/a.zarr"));
    CHECK_FALSE(isOpenDataBucketLocation("s3://scrollprize-reconstruction/PHerc0332/a.zarr"));
    CHECK_FALSE(isOpenDataBucketLocation("https://data.aws.ash2txt.org/samples/PHerc0332/a.zarr"));
    CHECK_FALSE(isOpenDataBucketLocation("/data/PHerc0332/a.zarr"));
    // Other locations open without a catalog, as before.
    CHECK_NOTHROW(vc::project::requireCatalogEntry(nullptr, "s3://scrollprize-reconstruction/PHerc0332/a.zarr"));

    const auto catalog = pherc0332Catalog();
    CHECK_NOTHROW(vc::project::requireCatalogEntry(catalog.get(), kPHerc0332Prediction));
    // A store inside a listed dataset (a Lasagna group) is listed with it; a neighbour is not.
    const std::string group = std::string(kPHerc0332LasagnaDir) + "/PHerc0332-20251211183505-lasagna-20260724_nx.ome.zarr";
    CHECK_NOTHROW(vc::project::requireCatalogEntry(catalog.get(), group));
    try {
        vc::project::requireCatalogEntry(catalog.get(), std::string(kPHerc0332LasagnaDir) + "-v2/a.zarr");
        FAIL("an unlisted store was accepted");
    } catch (const vc::project::CatalogLookupError& e) {
        CHECK(e.failure() == vc::project::CatalogLookupFailure::NotInCatalog);
        CHECK(std::string(e.what()).find(std::string(kPHerc0332LasagnaDir) + "-v2/a.zarr") != std::string::npos);
    }
    try {
        vc::project::requireCatalogEntry(nullptr, group);
        FAIL("an Open Data store was accepted without a catalog");
    } catch (const vc::project::CatalogLookupError& e) {
        CHECK(e.failure() == vc::project::CatalogLookupFailure::CatalogUnavailable);
    }
}

TEST_CASE("Every spelling of an Open Data location names one catalog volume")
{
    const auto catalog = pherc0332Catalog();
    const std::string path =
        "PHerc0332/representations/predictions/surfaces/20251211183505-surface-20260413222639-surface-m7-L2-th0.2.zarr";
    for (const auto& url : {"s3://vesuvius-challenge-open-data/" + path,
                            "s3+us-east-1://vesuvius-challenge-open-data/" + path,
                            "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/" + path,
                            "https://vesuvius-challenge-open-data.s3.amazonaws.com/" + path,
                            "https://vesuvius-challenge-open-data.s3.amazonaws.com/" + path + "/"}) {
        CAPTURE(url);
        const auto view = vc::project::catalogVolumeView(catalog.get(), url);
        REQUIRE(view);
        CHECK(view->volumeId == "20251211183505");
        CHECK(view->level == 2);
        CHECK(vc::project::catalogVolumeMetadata(catalog.get(), url) ==
              vc::project::catalogVolumeMetadata(catalog.get(), kPHerc0332Prediction));
        CHECK(vc::project::catalogNames(catalog.get(), url));
    }
    // A Lasagna group through the region-less endpoint is inside the listed dataset too.
    CHECK(vc::project::catalogNames(
        catalog.get(),
        "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0332/representations/predictions/lasagna/"
        "20251211183505-lasagna-20260419180421-L2/PHerc0332-20251211183505-lasagna-20260724_nx.ome.zarr"));
}

TEST_CASE("An Open Data volume stays unopened without the catalog, its project entry unchanged")
{
    const auto store = vc::test::createTestProject();
    REQUIRE(store.open({.deferResolution = true})->addVolumeEntry(kPHerc0332Prediction, kAnonymous));
    const auto entries = store.open({.deferResolution = true})->volumeEntries();
    const auto before = fileText(store.path);

    // Opened while no catalog is loaded: the volume is not opened under a temporary ID.
    const auto project = store.open();
    CHECK(project->volumeIDs().empty());
    CHECK(project->volumeEntries() == entries);
    REQUIRE(project->unopenedOpenDataVolumes().size() == 1);
    const auto& unopened = project->unopenedOpenDataVolumes().front();
    CHECK(unopened.location == entries.front().location);
    CHECK(unopened.failure == vc::project::CatalogLookupFailure::CatalogUnavailable);
    CHECK(unopened.message.find(entries.front().location) != std::string::npos);
    CHECK_THROWS_AS((void)store.open({.failOnRemoteError = true}), vc::project::CatalogLookupError);
    CHECK(fileText(store.path) == before);

    // Once the catalog is there, the same entry opens.
    const auto withCatalog = store.open({.catalog = pherc0332Catalog()});
    if (withCatalog->volumeIDs().empty() && !requireNetwork()) {
        MESSAGE("Skipping (network unavailable?)");
        return;
    }
    CHECK(withCatalog->volumeIDs().size() == 1);
    CHECK(withCatalog->unopenedOpenDataVolumes().empty());
}

TEST_CASE("An Open Data volume the catalog does not list stays unopened, its URL named")
{
    // A catalog that lists PHerc 0332's scan but not its surface prediction.
    const auto catalog = pherc0332Catalog(false);
    const auto store = vc::test::createTestProject();
    REQUIRE(store.open({.deferResolution = true})->addVolumeEntry(kPHerc0332Prediction, kAnonymous));
    const auto entries = store.open({.deferResolution = true})->volumeEntries();
    const auto before = fileText(store.path);

    const auto project = store.open({.catalog = catalog});
    CHECK(project->volumeIDs().empty());
    CHECK(project->volumeEntries() == entries);
    REQUIRE(project->unopenedOpenDataVolumes().size() == 1);
    CHECK(project->unopenedOpenDataVolumes().front().failure == vc::project::CatalogLookupFailure::NotInCatalog);
    CHECK(project->unopenedOpenDataVolumes().front().message.find(entries.front().location) != std::string::npos);
    CHECK(fileText(store.path) == before);

    // Attaching it writes nothing either.
    const auto empty = vc::test::createTestProject();
    const auto open = empty.open({.catalog = catalog});
    const auto emptyText = fileText(empty.path);
    CHECK_THROWS_AS(open->addVolumeEntry(kPHerc0332Prediction, kAnonymous), vc::project::CatalogLookupError);
    const auto prediction = openPredictionOrSkip(catalog.get());
    if (!prediction) return;
    CHECK_THROWS_AS(open->attachPreparedVolume(kPHerc0332Prediction, kAnonymous, prediction),
                    vc::project::CatalogLookupError);
    CHECK(open->volumeEntries().empty());
    CHECK(open->volumeIDs().empty());
    CHECK(fileText(empty.path) == emptyText);
}

TEST_CASE("A cataloged PHerc0332 level-2 prediction keeps one frame on attach and reopen")
{
    const auto catalog = pherc0332Catalog();
    const auto prediction = openPredictionOrSkip(catalog.get());
    if (!prediction) return;

    // A project opened before the catalog was loaded refuses the prediction...
    const auto refusing = vc::test::createTestProject();
    const auto withoutCatalog = refusing.open();
    REQUIRE_FALSE(withoutCatalog->catalog());
    CHECK_THROWS_AS(withoutCatalog->attachPreparedVolume(kPHerc0332Prediction, kAnonymous, prediction),
                    vc::project::CatalogLookupError);
    CHECK(withoutCatalog->volumeEntries().empty());

    // ...until VC3D gives it the catalog that named the prediction.
    const auto store = vc::test::createTestProject();
    const auto project = store.open();
    REQUIRE(project->adoptCatalog(catalog) == catalog);
    REQUIRE(project->attachPreparedVolume(kPHerc0332Prediction, kAnonymous, prediction) ==
            VolumePkg::AttachVolumeResult::Attached);
    const auto attached = vc::project::annotationVolume(project.get(), *project->volume(prediction->id()));
    // The parent scan's voxels at level 2, not the prediction's own at scale 1.
    CHECK(attached.volume == "20251211183505");
    CHECK(attached.scale == 0.25);

    const auto reopened = store.open({.failOnRemoteError = true, .catalog = catalog});
    REQUIRE(reopened->volumeIDs() == std::vector<std::string>{prediction->id()});
    const auto again = vc::project::annotationVolume(reopened.get(), *reopened->volume(prediction->id()));
    CHECK(again.volume == attached.volume);
    CHECK(again.scale == attached.scale);
}

TEST_CASE("The PHerc0332 prediction through the region-less https endpoint keeps the scan's frame on attach and reopen")
{
    const auto catalog = pherc0332Catalog();
    const std::string alias =
        "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0332/representations/predictions/surfaces/"
        "20251211183505-surface-20260413222639-surface-m7-L2-th0.2.zarr";
    std::shared_ptr<Volume> prediction;
    try {
        prediction = Volume::NewFromUrl(alias, vc::project::catalogVolumeMetadata(catalog.get(), alias), false);
    } catch (const std::exception& e) {
        if (requireNetwork()) FAIL("PHerc0332 prediction open through the alias failed: " << e.what());
        MESSAGE("Skipping (network unavailable?): " << e.what());
        return;
    }
    const auto store = vc::test::createTestProject();
    const auto project = store.open({.catalog = catalog});
    REQUIRE(project->attachPreparedVolume(alias, kAnonymous, prediction) == VolumePkg::AttachVolumeResult::Attached);
    const auto attached = vc::project::annotationVolume(project.get(), *project->volume(prediction->id()));
    CHECK(attached.volume == "20251211183505");
    CHECK(attached.scale == 0.25);

    const auto reopened = store.open({.failOnRemoteError = true, .catalog = catalog});
    REQUIRE(reopened->volumeIDs().size() == 1);
    const auto again = vc::project::annotationVolume(reopened.get(), *reopened->volume(reopened->volumeIDs().front()));
    CHECK(again.volume == "20251211183505");
    CHECK(again.scale == 0.25);
}

TEST_CASE("An open project adopts a refreshed catalog that names its open volumes alike, else refuses it")
{
    const auto full = pherc0332Catalog();
    const auto prediction = openPredictionOrSkip(full.get());
    if (!prediction) return;

    // Opened with a catalog that did not yet list the prediction, the project
    // takes the refresh that does, and the prediction attaches in the scan's frame.
    const auto store = vc::test::createTestProject();
    const auto project = store.open({.catalog = pherc0332Catalog(false, true)});
    CHECK_THROWS_AS(project->attachPreparedVolume(kPHerc0332Prediction, kAnonymous, prediction),
                    vc::project::CatalogLookupError);
    REQUIRE(project->adoptCatalog(full) == full);
    REQUIRE(project->attachPreparedVolume(kPHerc0332Prediction, kAnonymous, prediction) ==
            VolumePkg::AttachVolumeResult::Attached);
    const auto frame = vc::project::annotationVolume(project.get(), *project->volume(prediction->id()));
    CHECK(frame.volume == "20251211183505");
    CHECK(frame.scale == 0.25);

    // A later refresh that names the open prediction alike is adopted.
    const auto refreshed = pherc0332Catalog();
    CHECK(project->adoptCatalog(refreshed) == refreshed);

    // One that would move its frame is refused, naming the reopen; the catalog is kept.
    for (const auto& moved : {pherc0332Catalog(true, true, 1), pherc0332Catalog(false, true)}) {
        try {
            (void)project->adoptCatalog(moved);
            FAIL("a catalog moving an open volume's frame was adopted");
        } catch (const std::runtime_error& e) {
            CHECK(std::string(e.what()).find(prediction->id()) != std::string::npos);
            CHECK(std::string(e.what()).find("Reopen the project") != std::string::npos);
        }
        CHECK(project->catalog() == refreshed);
        const auto still = vc::project::annotationVolume(project.get(), *project->volume(prediction->id()));
        CHECK(still.volume == frame.volume);
        CHECK(still.scale == frame.scale);
    }
}

TEST_CASE("A cataloged PHerc0332 Lasagna dataset attaches only with the catalog, one frame on attach and reopen")
{
    const auto manifest = std::string(kPHerc0332LasagnaDir) + "/" + kPHerc0332LasagnaManifest;
    std::optional<vc::lasagna::LasagnaDataset> dataset;
    try {
        dataset.emplace(vc::lasagna::LasagnaDataset::openLocation(manifest, {}));
    } catch (const std::exception& e) {
        if (requireNetwork()) FAIL("PHerc0332 Lasagna manifest open failed: " << e.what());
        MESSAGE("Skipping (network unavailable?): " << e.what());
        return;
    }
    // Its groups are stores inside the cataloged dataset: they need the catalog,
    // and one that lists the dataset.
    try {
        (void)vc::lasagna::prepareLasagnaProjectVolumes(*dataset, manifest, nullptr);
        FAIL("Lasagna groups were opened without a catalog");
    } catch (const vc::project::CatalogLookupError& e) {
        CHECK(e.failure() == vc::project::CatalogLookupFailure::CatalogUnavailable);
    }
    try {
        (void)vc::lasagna::prepareLasagnaProjectVolumes(*dataset, manifest, pherc0332Catalog(true, false).get());
        FAIL("Lasagna groups were opened while the catalog does not list them");
    } catch (const vc::project::CatalogLookupError& e) {
        CHECK(e.failure() == vc::project::CatalogLookupFailure::NotInCatalog);
        CHECK(std::string(e.what()).find(kPHerc0332LasagnaDir) != std::string::npos);
    }

    const auto catalog = pherc0332Catalog();
    const auto volumes = vc::lasagna::prepareLasagnaProjectVolumes(*dataset, manifest, catalog.get());
    REQUIRE(volumes.size() == 4);
    const auto store = vc::test::createTestProject();
    const auto project = store.open();
    // The package checks too: without the catalog nothing is attached.
    CHECK_THROWS_AS((void)project->attachPreparedLasagnaDataset(manifest, kAnonymous, false, volumes),
                    vc::project::CatalogLookupError);
    CHECK(project->volumeEntries().empty());
    CHECK(project->allLasagnaDatasetEntries().empty());
    project->adoptCatalog(catalog);
    REQUIRE(project->attachPreparedLasagnaDataset(manifest, kAnonymous, false, volumes) ==
            VolumePkg::AttachLasagnaResult::Attached);
    std::vector<std::pair<std::string, vc::objects::VolumeVoxels>> frames;
    for (const auto& id : project->volumeIDs())
        frames.emplace_back(id, vc::project::annotationVolume(project.get(), *project->volume(id)));
    REQUIRE(frames.size() == 4);
    CHECK_THROWS_AS((void)project->adoptCatalog(pherc0332Catalog(true, false)), std::runtime_error);
    CHECK(project->catalog() == catalog);
    const auto deferred = store.open({.deferResolution = true, .catalog = catalog});
    REQUIRE(deferred->volumeIDs().empty());
    CHECK_NOTHROW((void)deferred->adoptCatalog(pherc0332Catalog(true, false)));

    const auto reopened = store.open({.failOnRemoteError = true, .catalog = catalog});
    REQUIRE(reopened->volumeIDs().size() == frames.size());
    for (const auto& [id, frame] : frames) {
        REQUIRE(reopened->volume(id));
        CHECK(vc::objects::VolumeVoxels(vc::project::annotationVolume(reopened.get(), *reopened->volume(id))) == frame);
    }
}
