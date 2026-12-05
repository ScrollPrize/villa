// Live S3 tests against PHerc 0172 and PHerc 0139 for Volume and catalog identity
// coverage. Set VC_TEST_REQUIRE_NETWORK=1 to make
// failures hard.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "vc/core/types/Volume.hpp"
#include "vc/core/types/VolumePkg.hpp"
#include "support/TestProject.hpp"
#include <vc_reader/zarr.hpp>
#include <vc_object_store/objects/GeometryCoordinates.hpp>
#include <vc_object_store/store/GeometryViews.hpp>
#include <vc_object_store/objects/ObjectStore.hpp>
#include <vc_reader/catalog.hpp>

#include <algorithm>
#include <cstdlib>
#include <atomic>
#include <exception>
#include <filesystem>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <system_error>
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

TEST_CASE("A catalog scan is named by the catalog on a project's first open too")
{
    // VC3D gives VolumePkg the catalog only when it is already cached, and every open after
    // the catalog is cached names the scan by it. An open before then must too, or objects
    // bound to the volume on that open stay unbound afterwards.
    const std::string url =
        "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/volumes/"
        "20260102150214-2.399um-0.2m-78keV-masked.zarr";
    // A first run: an empty catalog cache this test owns. VC_READER_CACHE_DIR takes precedence
    // over XDG_CACHE_HOME and HOME (vcr::catalog::defaultCatalogCacheDir); restored at the end.
    const auto cacheDir = std::filesystem::temp_directory_path() /
        ("vc_catalog_first_open_" + std::to_string(std::random_device{}()));
    std::filesystem::create_directories(cacheDir);
    const char* previous = std::getenv("VC_READER_CACHE_DIR");
    const std::optional<std::string> saved = previous ? std::optional<std::string>(previous) : std::nullopt;
    setenv("VC_READER_CACHE_DIR", cacheDir.string().c_str(), 1);
    struct Restore {
        std::optional<std::string> value;
        std::filesystem::path dir;
        ~Restore()
        {
            if (value) setenv("VC_READER_CACHE_DIR", value->c_str(), 1);
            else unsetenv("VC_READER_CACHE_DIR");
            std::error_code ignored;
            std::filesystem::remove_all(dir, ignored);
        }
    } restore{saved, cacheDir};
    const auto cached = vcr::catalog::catalogCacheFile(std::string(vcr::catalog::kDefaultManifestUrl));
    REQUIRE(cached.parent_path() == cacheDir);
    REQUIRE_FALSE(std::filesystem::exists(cached));

    const auto store = vc::test::createTestProject();
    vc::project::LoadOptions deferred;  // no catalog, as on a first run
    deferred.deferResolution = true;
    REQUIRE(store.open(deferred)->addVolumeEntry(url, {"vc-remote-auth:anonymous"}));
    std::shared_ptr<VolumePkg> project;
    try {
        project = store.open({.failOnRemoteError = true});
    } catch (const std::exception& e) {
        if (requireNetwork()) FAIL("PHerc0139 remote open failed: " << e.what());
        MESSAGE("Skipping (network unavailable?): " << e.what());
        return;
    }
    CHECK(project->volumeIDs() == std::vector<std::string>{"20260102150214"});
    // The next open, now with the catalog cached, names it the same way.
    CHECK(store.open({.failOnRemoteError = true, .catalog = vcr::catalog::cachedManifest(cached)})->volumeIDs() ==
          std::vector<std::string>{"20260102150214"});

    // Attach Remote Zarr names the scan the same way, and a project opened without a catalog
    // takes the attachment's catalog for later working-level changes.
    const auto attachStore = vc::test::createTestProject();
    auto attaching = attachStore.open();
    const auto catalog = vc::project::openDataCatalogFor(url);
    REQUIRE(catalog);
    const auto prepared = Volume::NewFromUrl(url, vc::project::catalogVolumeMetadata(catalog.get(), url), false);
    REQUIRE(attaching->attachPreparedVolume(url, {"vc-remote-auth:anonymous"}, prepared, catalog) ==
            VolumePkg::AttachVolumeResult::Attached);
    CHECK(attaching->volumeIDs() == std::vector<std::string>{"20260102150214"});
    REQUIRE(attaching->setVolumeLevel("20260102150214", 2));
    CHECK(attaching->volumeIDs() == std::vector<std::string>{"20260102150214"});
    CHECK(attachStore.open({.failOnRemoteError = true})->volumeIDs() == std::vector<std::string>{"20260102150214"});
}

TEST_CASE("An attached catalog scan keeps the ID it was named with for the session")
{
    // Attach Remote Zarr names the scan off the GUI thread; when that catalog lookup fails the
    // scan gets its URL-derived ID. Its annotation frame and working levels must keep that ID,
    // and a later attachment that brings the catalog must not rename scans already loaded.
    const std::string url =
        "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/volumes/"
        "20260102150214-2.399um-0.2m-78keV-masked.zarr";
    std::shared_ptr<const vcr::catalog::OpenDataManifest> catalog;
    std::shared_ptr<Volume> fallback;
    try {
        catalog = vc::project::openDataCatalogFor(url);
        fallback = Volume::NewFromUrl(url, nlohmann::json::object(), false);  // a failed lookup
    } catch (const std::exception& e) {
        if (requireNetwork()) FAIL("PHerc0139 remote open failed: " << e.what());
        MESSAGE("Skipping (network unavailable?): " << e.what());
        return;
    }
    REQUIRE(catalog);
    const std::string derivedId = fallback->id();
    REQUIRE(derivedId != "20260102150214");

    // A package without a catalog records the scan under the ID it was named with.
    const auto store = vc::test::createTestProject();
    auto project = store.open();
    REQUIRE(project->attachPreparedVolume(url, {"vc-remote-auth:anonymous"}, fallback, nullptr) ==
            VolumePkg::AttachVolumeResult::Attached);
    CHECK(project->volumeIDs() == std::vector<std::string>{derivedId});
    CHECK(vc::project::annotationVolume(project.get(), *fallback).volume == derivedId);

    // Another public scan attached with the catalog gives the package that catalog; the first
    // scan keeps its ID, annotation frame and working levels.
    const auto named = Volume::NewFromUrl(kVolumeUrl, vc::project::catalogVolumeMetadata(catalog.get(), kVolumeUrl), false);
    REQUIRE(project->attachPreparedVolume(kVolumeUrl, {"vc-remote-auth:anonymous"}, named, catalog) ==
            VolumePkg::AttachVolumeResult::Attached);
    REQUIRE(project->catalog() == catalog);
    CHECK_FALSE(project->catalogView(derivedId));
    CHECK(vc::project::annotationVolume(project.get(), *project->volume(derivedId)).volume == derivedId);
    CHECK_FALSE(vc::project::preCatalogScanId(project.get(), *project->volume(derivedId)));

    // PHerc 0172's own Zarr metadata names it: work saved without the catalog is bound to that
    // UUID, not to the ID derived from its URL, so recovery offers the UUID.
    const auto unnamed = Volume::NewFromUrl(kVolumeUrl, nlohmann::json::object(), false);
    const auto preCatalog = vc::project::preCatalogScanId(project.get(), *named);
    REQUIRE(preCatalog);
    CHECK(*preCatalog == unnamed->id());
    CHECK(*preCatalog != vcr::zarr::vc3dVolumeId(kVolumeUrl));
    MESSAGE("PHerc 0172 pre-catalog ID: " << *preCatalog);

    // Attaching the same scan again, at the same level, keeps the copy already open and its entry.
    const auto renamed = Volume::NewFromUrl(url, vc::project::catalogVolumeMetadata(catalog.get(), url), false);
    std::string kept;
    CHECK(project->attachPreparedVolume(url, {"vc-remote-auth:anonymous"}, renamed, catalog, &kept) ==
          VolumePkg::AttachVolumeResult::AlreadyAttached);
    // The caller selects and reports the copy the project kept, not the one it prepared.
    CHECK(kept == derivedId);
    const auto ids = project->volumeIDs();
    CHECK(std::find(ids.begin(), ids.end(), "20260102150214") == ids.end());
    REQUIRE(project->setVolumeLevel(derivedId, 2));
    CHECK(project->volume(derivedId)->baseScaleLevel() == 2);
    CHECK(project->volume(derivedId)->id() == derivedId);
    CHECK(vc::project::annotationVolume(project.get(), *project->volume(derivedId)).volume == derivedId);
    REQUIRE(project->setVolumeLevel(derivedId, 1));
    CHECK(project->volume(derivedId)->id() == derivedId);

    // Attached again at another working level (here level 0, then an explicit level 2, while it
    // is open at level 1), the scan is refused before anything changes: it keeps its one entry
    // and the copy open from it, no caller is told it has a grid it does not, and its level
    // changes still work.
    const auto entriesBefore = project->volumeEntries();
    const auto catalogBefore = project->catalog();
    std::string keptAtOtherLevel;
    CHECK_THROWS_AS(project->attachPreparedVolume(url, {"vc-remote-auth:anonymous"}, renamed, catalog,
                                                  &keptAtOtherLevel),
                    std::runtime_error);
    CHECK(keptAtOtherLevel.empty());
    const auto levelTwo = Volume::NewFromUrl(url + "#vc-base-scale=2",
                                             vc::project::catalogVolumeMetadata(catalog.get(), url), false);
    CHECK_THROWS_AS(project->attachPreparedVolume(url + "#vc-base-scale=2", {"vc-remote-auth:anonymous"},
                                                  levelTwo, catalog),
                    std::runtime_error);
    CHECK(project->catalog() == catalogBefore);
    CHECK(project->volumeEntries() == entriesBefore);
    CHECK(project->volumeIDs().size() == 2);
    CHECK(project->volume(derivedId)->baseScaleLevel() == 1);
    REQUIRE(project->setVolumeLevel(derivedId, 0));
    CHECK(project->volume(derivedId)->id() == derivedId);
    CHECK(project->volumeEntries().size() == entriesBefore.size());
    CHECK(store.open()->volumeEntries().size() == entriesBefore.size());

    // A package that has the catalog refuses a scan named without it, before changing anything.
    const auto catalogStore = vc::test::createTestProject();
    auto withCatalog = catalogStore.open({.catalog = catalog});
    CHECK_THROWS_AS(withCatalog->attachPreparedVolume(url, {"vc-remote-auth:anonymous"}, fallback, nullptr),
                    std::runtime_error);
    CHECK(withCatalog->volumeIDs().empty());
    CHECK(catalogStore.open()->volumeIDs().empty());
}

TEST_CASE("A scan listed by an Open Data refresh is attached under its catalog ID")
{
    // A project opened with a catalog from before PHerc 0139 was listed; the user refreshes
    // Open Data (the cached catalog now lists it) and attaches the scan. It must get the ID a
    // reopen will give it, and the volume already open must keep its frame.
    const std::string url =
        "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/volumes/"
        "20260102150214-2.399um-0.2m-78keV-masked.zarr";
    std::shared_ptr<const vcr::catalog::OpenDataManifest> refreshed;
    std::shared_ptr<Volume> open;
    std::shared_ptr<Volume> listed;
    std::shared_ptr<const vcr::catalog::OpenDataManifest> snapshot;
    try {
        refreshed = vc::project::openDataCatalogFor(url);
        REQUIRE(refreshed);
        const auto view = vc::project::catalogVolumeView(refreshed.get(), url);
        REQUIRE(view);
        auto raw = refreshed->raw;
        REQUIRE(raw["samples"].erase(view->sampleId) == 1);
        snapshot = std::make_shared<const vcr::catalog::OpenDataManifest>(
            vcr::catalog::parseOpenDataManifest(raw.dump(), refreshed->manifestUrl));
        open = Volume::NewFromUrl(kVolumeUrl, vc::project::catalogVolumeMetadata(snapshot.get(), kVolumeUrl), false);
        listed = Volume::NewFromUrl(url, vc::project::catalogVolumeMetadata(refreshed.get(), url), false);
    } catch (const std::exception& e) {
        if (requireNetwork()) FAIL("remote open failed: " << e.what());
        MESSAGE("Skipping (network unavailable?): " << e.what());
        return;
    }
    REQUIRE_FALSE(vc::project::catalogVolumeView(snapshot.get(), url));
    REQUIRE(listed->id() == "20260102150214");

    const auto store = vc::test::createTestProject();
    auto project = store.open({.catalog = snapshot});
    REQUIRE(project->attachPreparedVolume(kVolumeUrl, {"vc-remote-auth:anonymous"}, open, snapshot) ==
            VolumePkg::AttachVolumeResult::Attached);
    const auto openFrame = vc::project::annotationVolume(project.get(), *open).volume;

    REQUIRE(project->attachPreparedVolume(url, {"vc-remote-auth:anonymous"}, listed, refreshed) ==
            VolumePkg::AttachVolumeResult::Attached);
    CHECK(project->catalog() == refreshed);
    CHECK(vc::project::annotationVolume(project.get(), *listed).volume == "20260102150214");
    CHECK(vc::project::annotationVolume(project.get(), *open).volume == openFrame);
    REQUIRE(project->setVolumeLevel("20260102150214", 2));
    CHECK(project->volume("20260102150214")->id() == "20260102150214");

    const auto reopened = store.open({.failOnRemoteError = true, .catalog = refreshed})->volumeIDs();
    CHECK(std::find(reopened.begin(), reopened.end(), "20260102150214") != reopened.end());

    // Recovery: the catalog scan offers the ID VC3D gave it without the catalog, which names
    // its own grid.
    const auto offered = vc::project::preCatalogScanId(project.get(), *project->volume("20260102150214"));
    REQUIRE(offered);
    CHECK(*offered == Volume::NewFromUrl(url, nlohmann::json::object(), false)->id());

    // A scan the snapshot did not list, already open under its URL-derived ID, keeps its frame
    // and working levels when an unrelated attachment brings the refreshed catalog.
    const auto unlistedStore = vc::test::createTestProject();
    auto unlistedProject = unlistedStore.open({.catalog = snapshot});
    const auto unlisted = Volume::NewFromUrl(url, vc::project::catalogVolumeMetadata(snapshot.get(), url), false);
    const std::string derivedId = unlisted->id();
    REQUIRE(derivedId != "20260102150214");
    REQUIRE(unlistedProject->attachPreparedVolume(url, {"vc-remote-auth:anonymous"}, unlisted, snapshot) ==
            VolumePkg::AttachVolumeResult::Attached);
    const auto other = Volume::NewFromUrl(kVolumeUrl, vc::project::catalogVolumeMetadata(refreshed.get(), kVolumeUrl), false);
    REQUIRE(unlistedProject->attachPreparedVolume(kVolumeUrl, {"vc-remote-auth:anonymous"}, other, refreshed) ==
            VolumePkg::AttachVolumeResult::Attached);
    CHECK(unlistedProject->catalog() == refreshed);
    CHECK_FALSE(unlistedProject->catalogView(derivedId));
    CHECK(vc::project::annotationVolume(unlistedProject.get(), *unlisted).volume == derivedId);
    REQUIRE(unlistedProject->setVolumeLevel(derivedId, 2));
    CHECK(unlistedProject->volume(derivedId)->id() == derivedId);
}

TEST_CASE("Register Transform offers no identity default for a prediction on a coarser grid")
{
    // The PHerc 0332 surface prediction published at level 2: its own full-resolution grid is the
    // parent scan's level 2, so identity from its URL-derived ID would misplace its objects.
    const std::string prediction =
        "s3://vesuvius-challenge-open-data/PHerc0332/representations/predictions/surfaces/"
        "20251211183505-surface-20260413222639-surface-m7-L2-th0.2.zarr/";
    std::shared_ptr<const vcr::catalog::OpenDataManifest> catalog;
    std::shared_ptr<Volume> volume;
    try {
        catalog = vc::project::openDataCatalogFor(prediction);
        REQUIRE(catalog);
        volume = Volume::NewFromUrl(prediction, vc::project::catalogVolumeMetadata(catalog.get(), prediction), false);
    } catch (const std::exception& e) {
        if (requireNetwork()) FAIL("PHerc0332 prediction open failed: " << e.what());
        MESSAGE("Skipping (network unavailable?): " << e.what());
        return;
    }
    const auto store = vc::test::createTestProject();
    auto project = store.open({.catalog = catalog});
    REQUIRE(project->attachPreparedVolume(prediction, {"vc-remote-auth:anonymous"}, volume, catalog) ==
            VolumePkg::AttachVolumeResult::Attached);
    const auto view = project->catalogView(volume->id());
    REQUIRE(view);
    CHECK_FALSE(view->source);
    CHECK(view->level == 2);
    CHECK_FALSE(vc::project::preCatalogScanId(project.get(), *volume));
}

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

