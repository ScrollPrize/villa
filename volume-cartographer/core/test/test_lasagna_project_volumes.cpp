#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "vc/core/types/Volume.hpp"
#include "vc/core/types/VolumePkg.hpp"
#include "vc/lasagna/ProjectVolumes.hpp"
#include "support/TestProject.hpp"
#ifndef _WIN32
#include "support/LoopbackHttpServer.hpp"
#endif
#include <vc_reader/zarr.hpp>
#include <vc_reader/zarr_write.hpp>

#include <array>
#include <filesystem>
#include <fstream>
#include <random>

namespace fs = std::filesystem;

namespace
{

fs::path temporaryDirectory()
{
    std::mt19937_64 rng(std::random_device{}());
    auto path = fs::temp_directory_path() / ("vc_lasagna_project_volumes_" + std::to_string(rng()));
    fs::create_directories(path);
    return path;
}

void createArray(const fs::path& path, vcr::Index shape)
{
    vcr::zarr::CreateOptions options;
    options.shape = shape;
    options.chunks = shape;
    options.compressor = "";
    vcr::zarr::Writer::create(path, options);
}

void createZyx(const fs::path& path, vcr::Index shape = {2, 2, 2})
{
    createArray(path, std::move(shape));
}

}  // namespace

#ifndef _WIN32
namespace
{
vc::lasagna::LasagnaRegistrationVolume frame(std::string id, double scale,
                                             std::array<std::size_t, 3> shape,
                                             std::optional<std::array<std::size_t, 3>> base = std::nullopt)
{
    return {std::move(id), scale, shape, base};
}
}  // namespace

TEST_CASE("a Lasagna group registers against the volume carrying its declared base shape")
{
    const std::array<std::size_t, 3> base{512, 1024, 2048};
    const std::array<std::size_t, 3> group{64, 128, 256};  // three levels down
    const std::vector<vc::lasagna::LasagnaRegistrationVolume> volumes{
        frame("ct", 1.0, base), frame("presence", 1.0, group, base)};
    const auto out = vc::lasagna::lasagnaBaseShapeRegistrations(volumes);
    REQUIRE(out.size() == 1);
    CHECK(out.front().source == "presence");
    CHECK(out.front().target == "ct");
    // Eight base voxels per group voxel, as a pure scale.
    const auto mapped = out.front().matrix.apply({10., 20., 30.});
    CHECK(mapped[0] == doctest::Approx(80.));
    CHECK(mapped[1] == doctest::Approx(160.));
    CHECK(mapped[2] == doctest::Approx(240.));
}

TEST_CASE("the base volume's own working level is carried by the scales, not by the shape ratio")
{
    const std::array<std::size_t, 3> declared{512, 1024, 2048};
    // The CT volume is loaded two levels down, so its working shape is a
    // quarter of the declared base shape and its coordinate scale says so.
    const std::vector<vc::lasagna::LasagnaRegistrationVolume> volumes{
        frame("ct", 0.25, {128, 256, 512}), frame("presence", 1.0, {64, 128, 256}, declared)};
    const auto out = vc::lasagna::lasagnaBaseShapeRegistrations(volumes);
    REQUIRE(out.size() == 1);
    // Working frames differ by two levels; the level-0 matrix divides that by
    // the base's own scale so toVolume's composition reproduces it exactly.
    const auto mapped = out.front().matrix.apply({1., 1., 1.});
    CHECK(mapped[0] == doctest::Approx(8.));
}

TEST_CASE("an unrelated or absent base shape registers nothing")
{
    const std::array<std::size_t, 3> declared{512, 1024, 2048};
    CHECK(vc::lasagna::lasagnaBaseShapeRegistrations(
              std::vector<vc::lasagna::LasagnaRegistrationVolume>{
                  frame("other", 1.0, {500, 1000, 2000}), frame("presence", 1.0, {64, 128, 256}, declared)})
              .empty());
    CHECK(vc::lasagna::lasagnaBaseShapeRegistrations(
              std::vector<vc::lasagna::LasagnaRegistrationVolume>{frame("presence", 1.0, {64, 128, 256}, declared)})
              .empty());
}

TEST_CASE("every volume of the dataset is related and the graph resolves each pair")
{
    // The shapes of a real project: the CT volume at the declared base shape
    // and three derived levels of it.
    const std::array<std::size_t, 3> declared{33592, 15761, 15761};
    const std::vector<vc::lasagna::LasagnaRegistrationVolume> volumes{
        frame("ct", 1.0, declared),
        frame("presence", 1.0, {8398, 3941, 3941}, declared),
        frame("nx", 1.0, {2100, 986, 986}, declared),
        frame("cos", 1.0, {4199, 1971, 1971}, declared)};
    const auto out = vc::lasagna::lasagnaBaseShapeRegistrations(volumes);
    // Three groups to the CT volume, and one edge per pair of groups.
    CHECK(out.size() == 6);

    vcr::catalog::RegistrationGraph graph;
    for (auto registration : out) graph.add(std::move(registration));
    const auto factorTo = [&](const std::string& source, const std::string& target) {
        const auto resolution = graph.resolve(source, target);
        REQUIRE(resolution.status == vcr::catalog::TransformStatus::Resolved);
        return resolution.resolved().forward.apply({1., 1., 1.})[0];
    };
    CHECK(factorTo("presence", "ct") == doctest::Approx(4.));
    CHECK(factorTo("cos", "ct") == doctest::Approx(8.));
    CHECK(factorTo("nx", "ct") == doctest::Approx(16.));
    // Composed routes agree with the direct ones, so nothing is ambiguous.
    CHECK(factorTo("nx", "presence") == doctest::Approx(4.));
    CHECK(factorTo("ct", "nx") == doctest::Approx(1. / 16.));
}

TEST_CASE("the working level composes with the base-shape relation")
{
    // The scan open at level 1 - half the declared shape, coordinates at
    // scale 0.5 - and the prediction group at its own level 0. A point of the
    // scan's working frame has to land on the same place of the group's.
    const std::array<std::size_t, 3> declared{33592, 15761, 15761};
    const std::vector<vc::lasagna::LasagnaRegistrationVolume> volumes{
        frame("ct", 0.5, {16796, 7881, 7881}, declared),
        frame("presence", 1.0, {8398, 3941, 3941}, declared)};
    const auto out = vc::lasagna::lasagnaBaseShapeRegistrations(volumes);
    REQUIRE(out.size() == 1);
    vcr::catalog::RegistrationGraph graph;
    for (auto registration : out) graph.add(std::move(registration));
    // The edge relates the two level-0 frames, which is four of the group's
    // voxels to one of the scan's own level-0 voxels, divided by the scan's
    // working scale: toVolume composes scale(target) * edge * scale(1/source).
    const auto edge = [&](const std::string& source, const std::string& target) {
        const auto resolution = graph.resolve(source, target);
        REQUIRE(resolution.status == vcr::catalog::TransformStatus::Resolved);
        return resolution.resolved().forward.apply({1., 1., 1.})[0];
    };
    const auto working = [&](const std::string& source, double sourceScale, const std::string& target,
                             double targetScale, double coordinate) {
        return targetScale * edge(source, target) * (coordinate / sourceScale);
    };
    // The group's 2048 is the scan's 8192 at level 0, which is 4096 at level 1.
    CHECK(working("presence", 1.0, "ct", 0.5, 2048.) == doctest::Approx(4096.));
    CHECK(working("ct", 0.5, "presence", 1.0, 4096.) == doctest::Approx(2048.));
}

TEST_CASE("a second volume at the declared shape is related too, not treated as a conflict")
{
    // Both conventions of the same shape (voxel count and inclusive maximum)
    // belong to the dataset; the group relates to each.
    const std::array<std::size_t, 3> declared{512, 1024, 2048};
    const std::vector<vc::lasagna::LasagnaRegistrationVolume> volumes{
        frame("ct", 1.0, declared), frame("ct-inclusive", 1.0, {512, 1024, 2049}),
        frame("presence", 1.0, {64, 128, 256}, declared)};
    const auto out = vc::lasagna::lasagnaBaseShapeRegistrations(volumes);
    REQUIRE(out.size() == 2);
    vcr::catalog::RegistrationGraph graph;
    for (auto registration : out) graph.add(std::move(registration));
    for (const char* target : {"ct", "ct-inclusive"}) {
        const auto resolution = graph.resolve("presence", target);
        REQUIRE(resolution.status == vcr::catalog::TransformStatus::Resolved);
        CHECK(resolution.resolved().forward.apply({1., 1., 1.})[0] == doctest::Approx(8.));
    }
}

TEST_CASE("remote packed subgroup views reload and change working level together")
{
    const auto dir = temporaryDirectory();
    const auto root = dir / "compound.zarr" / "sd1";
    createArray(root / "0", {2, 8, 8, 8});
    createArray(root / "1", {2, 4, 4, 4});
    std::ofstream(root / "meta.json") << R"({"uuid":"channel-test","name":"compound",
        "format":"zarr","width":8,"height":8,"slices":8,"voxelsize":1})";
    vc::test::LoopbackHttpServer server;
    server.serveDirectory(dir);
    const auto location = server.url() + "/compound.zarr/sd1";
    const auto source = Volume::NewFromUrl(location);
    const std::vector<VolumePkg::PreparedVolumeAttachment> attachments{
        {location, {}, source, {"presence", "width"}}};
    const auto project = vc::test::createTestProject();
    auto package = project.open();
    REQUIRE(package->attachPreparedLasagnaDataset(server.url() + "/fiber.lasagna.json", {}, true, attachments)
            == VolumePkg::AttachLasagnaResult::Attached);
    package = project.open();
    REQUIRE(package->numberOfVolumes() == 2);
    const auto id = source->channelView(1, "width")->id();
    REQUIRE(package->volume(id));
    CHECK(package->volume(id)->channel() == 1);
    CHECK(package->volume(id)->remotePersistentCachePath() == source->remotePersistentCachePath());
    REQUIRE(package->setVolumeLevel(id, 1));
    CHECK(package->volume(id)->channel() == 1);
    CHECK(package->volume(id)->baseScaleLevel() == 1);
    CHECK(package->volume(source->id())->baseScaleLevel() == 1);
    package = project.open();
    REQUIRE(package->numberOfVolumes() == 2);
    CHECK(package->volume(id)->baseScaleLevel() == 1);
    CHECK(package->volume(id)->shape() == std::array<int,3>{4,4,4});
    CHECK(vc::project::annotationVolume(package.get(), *package->volume(id)).volume == source->id());
    fs::remove_all(dir);
}
#endif

TEST_CASE("Compound project preparation accepts packed CZYX channels")
{
    const auto dir = temporaryDirectory();
    createArray(dir / "compound.zarr" / "sd2" / "2", {7, 8, 10, 12});
    vcr::zarr::writeAttributes(dir / "compound.zarr", nlohmann::json::parse(R"({
        "lasagna":{"version":3,"source_to_base":1,"base_shape_zyx":[32,40,48],
        "validity_channel":"presence","groups":{"sd2":{"zarr":"sd2/2","scaledown":2,
        "channels":["presence","nx","ny","width","sheet_nx","sheet_ny","sheet_grad_mag"]}}}
    })"));
    const auto dataset = vc::lasagna::LasagnaDataset::openLocation((dir / "compound.zarr").string());
    const auto prepared = vc::lasagna::prepareLasagnaProjectVolumes(dataset);
    REQUIRE(prepared.size() == 1);
    CHECK(prepared[0].volume->shape() == std::array<int, 3>{32, 40, 48});
    CHECK(std::find(prepared[0].tags.begin(), prepared[0].tags.end(),
                    vc::project::kPredictedFiberNormalsTag) != prepared[0].tags.end());
    std::vector<VolumePkg::PreparedVolumeAttachment> attachments;
    for (const auto& item : prepared)
        attachments.push_back(item);
    const auto manifest = (dir / "compound.zarr").string();
    const auto project = vc::test::createTestProject();
    auto package = project.open();

    SUBCASE("all named channels are selectable and survive reopening without source duplication") {
        REQUIRE(prepared[0].channels == dataset.manifest().groups[0].channels);
        REQUIRE(package->attachPreparedLasagnaDataset(manifest, {}, true, attachments) == VolumePkg::AttachLasagnaResult::Attached);
        REQUIRE(package->numberOfVolumes() == 7);
        REQUIRE(package->volumeEntries().size() == 1);
        const auto base = prepared[0].volume;
        for (std::size_t c = 0; c < prepared[0].channels.size(); ++c) {
            const auto expected = base->channelView(c, prepared[0].channels[c]);
            const auto view = package->volume(expected->id());
            REQUIRE(view);
            CHECK(view->channel() == c);
            CHECK(view->sourceLocation() == base->sourceLocation());
            CHECK(view->name() == expected->name());
            CHECK(vc::project::annotationVolume(package.get(), *view).volume == base->id());
        }
        const auto selected = base->channelView(3, "width")->id();
        package->setCurrentVolumeId(selected);
        package = project.open();
        CHECK(package->currentVolumeId() == selected);
        REQUIRE(package->volume(selected));
        CHECK(package->volume(selected)->channel() == 3);
        CHECK(package->numberOfVolumes() == 7);
        CHECK(package->volumeEntries()[0].channels == prepared[0].channels);
        CHECK(package->attachPreparedLasagnaDataset(manifest, {}, true, attachments) == VolumePkg::AttachLasagnaResult::AlreadyAttached);

        // Generic project reload applies changed channel labels, not only attachment.
        auto data = package->document().data();
        data["volumes"][0]["channels"][3] = "fiber_width";
        package->document().replace(data);
        REQUIRE(package->reload());
        CHECK(package->volume(selected)->name() == base->name() + " / fiber_width");
        CHECK(package->numberOfVolumes() == 7);
        data["volumes"][0].erase("channels");
        package->document().replace(data);
        REQUIRE(package->reload());
        CHECK(package->numberOfVolumes() == 1);
        CHECK_FALSE(package->volume(selected));
        CHECK(package->volume(base->id())->channel() == std::nullopt);
    }

    SUBCASE("malformed channel declarations are rejected") {
        auto invalid = attachments;
        invalid[0].channels.pop_back();
        CHECK_THROWS(package->attachPreparedLasagnaDataset(manifest, {}, true, invalid));
        CHECK(package->numberOfVolumes() == 0);
        CHECK(package->volumeEntries().empty());
        CHECK_THROWS(prepared[0].volume->channelView(7, "invalid"));
        CHECK_THROWS(prepared[0].volume->channelView(-1, "invalid"));
    }

    SUBCASE("predicted normals are the default whatever is attached, in any order") {
        // Without predicted normals there is nothing to prefer over Lasagna.
        CHECK(package->annotationNormalSource() == "lasagna");
        package->attachPreparedLasagnaDataset("normals.lasagna.json", {}, false, {});
        package->setSelectedLasagnaDataset("normals.lasagna.json");
        package->attachPreparedLasagnaDataset("old-fiber.lasagna.json", {}, true, {});
        CHECK(package->annotationNormalSource() == "lasagna");
        CHECK_THROWS_AS(package->setAnnotationNormalSource("fiber"), std::invalid_argument);
        CHECK(package->annotationNormalSource() == "lasagna");
        CHECK(package->selectedFiberInferenceDataset() == "old-fiber.lasagna.json");
        // A fiber dataset with its own normals comes before one without.
        package->attachPreparedLasagnaDataset(manifest, {}, true, attachments);
        CHECK(package->annotationNormalSource() == "fiber");
        CHECK(package->selectedFiberInferenceDataset() == manifest);
        package = project.open();
        CHECK(package->annotationNormalSource() == "fiber");
        CHECK(package->selectedFiberInferenceDataset() == manifest);
    }
    SUBCASE("a choice written automatically by earlier versions is not explicit") {
        package->attachPreparedLasagnaDataset(manifest, {}, true, attachments);
        auto data = package->document().data();
        data["view"]["annotation_normal_source"] = "lasagna";
        package->document().replace(data);
        package = project.open();
        CHECK(package->annotationNormalSource() == "fiber");
    }
    SUBCASE("an explicit Lasagna choice is stored and survives reopening and attachments") {
        package->attachPreparedLasagnaDataset(manifest, {}, true, attachments);
        package->setAnnotationNormalSource("lasagna");
        CHECK(project.open()->annotationNormalSource() == "lasagna");
        package = project.open();
        package->attachPreparedLasagnaDataset(manifest, {}, true, attachments);
        package->attachPreparedLasagnaDataset("normals.lasagna.json", {}, false, {});
        CHECK(package->annotationNormalSource() == "lasagna");
        package->setAnnotationNormalSource("fiber");
        CHECK(project.open()->annotationNormalSource() == "fiber");
        // Other projects remain independent; this is not a global preference.
        auto other = vc::test::emptyProject();
        other->attachPreparedLasagnaDataset(manifest, {}, true, attachments);
        CHECK(other->annotationNormalSource() == "fiber");
    }
    SUBCASE("the choice belongs to one fiber dataset") {
        package->attachPreparedLasagnaDataset(manifest, {}, true, attachments);
        package->setAnnotationNormalSource("lasagna");
        CHECK(package->annotationNormalSource() == "lasagna");
        const auto second = (dir / "second.zarr").string();
        auto secondAttachments = attachments;
        for (auto& item : secondAttachments)
            for (auto& tag : item.tags)
                if (tag.starts_with(vc::lasagna::kLasagnaVolumeManifestTagPrefix))
                    tag = std::string(vc::lasagna::kLasagnaVolumeManifestTagPrefix) + second;
        package->attachPreparedLasagnaDataset(second, {}, true, secondAttachments);
        package->setSelectedFiberInferenceDataset(second);
        CHECK(package->annotationNormalSource() == "fiber");
        package->setSelectedFiberInferenceDataset(manifest);
        CHECK(package->annotationNormalSource() == "lasagna");
        // Removing a dataset forgets its choice.
        CHECK(package->removeEntry(manifest));
        package->attachPreparedLasagnaDataset(manifest, {}, true, attachments);
        package->setSelectedFiberInferenceDataset(manifest);
        CHECK(package->annotationNormalSource() == "fiber");
    }
    SUBCASE("an explicitly selected fiber dataset is kept") {
        // An older model without predicted normals, over volumes of its own.
        package->attachPreparedLasagnaDataset("old-fiber.lasagna.json", {}, true, {});
        CHECK_FALSE(package->hasPredictedFiberNormals("old-fiber.lasagna.json"));
        package->setSelectedFiberInferenceDataset("old-fiber.lasagna.json");
        package->attachPreparedLasagnaDataset(manifest, {}, true, attachments);
        CHECK(package->hasPredictedFiberNormals(manifest));
        CHECK(package->selectedFiberInferenceDataset() == "old-fiber.lasagna.json");
        CHECK(package->annotationNormalSource() == "lasagna");
    }
    SUBCASE("reattachment recomputes whether a dataset has predicted normals") {
        package->attachPreparedLasagnaDataset(manifest, {}, true, attachments);
        CHECK(package->hasPredictedFiberNormals(manifest));
        // Same location, now without normal heads (and no volumes claiming them).
        package = project.open();
        auto data = package->document().data();
        data["volumes"] = nlohmann::json::array();
        package->document().replace(data);
        REQUIRE(package->reload());
        CHECK(package->attachPreparedLasagnaDataset(manifest, {}, true, {}) == VolumePkg::AttachLasagnaResult::Attached);
        CHECK_FALSE(package->hasPredictedFiberNormals(manifest));
        CHECK(package->annotationNormalSource() == "lasagna");
    }
    SUBCASE("choosing Lasagna without a fiber dataset stores nothing") {
        package->setAnnotationNormalSource("lasagna");
        CHECK_FALSE(package->document().data()["view"].contains("lasagna_normal_choices"));
    }
    SUBCASE("invalid source including auto is rejected") {
        CHECK_THROWS_AS(package->setAnnotationNormalSource("auto"), std::invalid_argument);
        CHECK_THROWS_AS(package->setAnnotationNormalSource("typo"), std::invalid_argument);
        CHECK(package->annotationNormalSource() == "lasagna");
    }
    fs::remove_all(dir);
}

TEST_CASE("Lasagna project preparation attaches group zarrs as regular volumes")
{
    const auto dir = temporaryDirectory();
    createZyx(dir / "pred.zarr");
    const auto manifestPath = dir / "fiber.lasagna.json";
    {
        std::ofstream manifest(manifestPath);
        manifest << R"({
          "version":2,
          "groups":{
            "pred":{
              "zarr":"pred.zarr",
              "channels":["presence"]
            }
          }
        })";
    }

    const auto dataset = vc::lasagna::LasagnaDataset::open(manifestPath);
    const auto prepared = vc::lasagna::prepareLasagnaProjectVolumes(dataset);
    REQUIRE(prepared.size() == 1);
    CHECK(prepared[0].volume->shape() == std::array<int, 3>{2, 2, 2});
    CHECK(prepared[0].location ==
          fs::absolute(dir / "pred.zarr").lexically_normal().string());
    CHECK(prepared[0].tags == std::vector<std::string>{
          "vc-lasagna-manifest:" + manifestPath.string(),
          "vc-lasagna-group:pred"});
    auto package = vc::test::emptyProject();
    package->attachPreparedLasagnaDataset(manifestPath.string(), {}, true,
        {{prepared[0].location, prepared[0].tags, prepared[0].volume}});
    // Without predicted normals the tracer uses Lasagna.
    CHECK_FALSE(package->hasPredictedFiberNormals(manifestPath.string()));
    CHECK(package->annotationNormalSource() == "lasagna");

    fs::remove_all(dir);
}

TEST_CASE("Lasagna project preparation deduplicates shared source zarrs")
{
    const auto dir = temporaryDirectory();
    createZyx(dir / "pred.zarr");
    const auto manifestPath = dir / "fiber.lasagna.json";
    {
        std::ofstream manifest(manifestPath);
        manifest << R"({
          "version":2,
          "groups":{
            "presence":{
              "zarr":"pred.zarr",
              "channels":["presence"]
            },
            "nx":{
              "zarr":"pred.zarr",
              "channels":["nx"]
            },
            "ny":{
              "zarr":"pred.zarr",
              "channels":["ny"]
            }
          }
        })";
    }

    const auto dataset = vc::lasagna::LasagnaDataset::open(manifestPath);
    const auto prepared = vc::lasagna::prepareLasagnaProjectVolumes(dataset);
    REQUIRE(prepared.size() == 1);
    CHECK(prepared[0].location ==
          fs::absolute(dir / "pred.zarr").lexically_normal().string());
    CHECK(std::find(prepared[0].tags.begin(), prepared[0].tags.end(),
                    "vc-lasagna-manifest:" + manifestPath.string()) !=
          prepared[0].tags.end());
    CHECK(std::find(prepared[0].tags.begin(), prepared[0].tags.end(),
                    "vc-lasagna-group:presence") != prepared[0].tags.end());
    CHECK(std::find(prepared[0].tags.begin(), prepared[0].tags.end(),
                    "vc-lasagna-group:nx") != prepared[0].tags.end());
    CHECK(std::find(prepared[0].tags.begin(), prepared[0].tags.end(),
                    "vc-lasagna-group:ny") != prepared[0].tags.end());

    std::vector<VolumePkg::PreparedVolumeAttachment> attachments;
    for (auto& item : vc::lasagna::prepareLasagnaProjectVolumes(dataset)) {
        attachments.push_back({
            std::move(item.location),
            std::move(item.tags),
            std::move(item.volume)});
    }
    auto package = vc::test::emptyProject();
    const auto result = package->attachPreparedLasagnaDataset(
        manifestPath.string(), {}, true, attachments);
    REQUIRE(result == VolumePkg::AttachLasagnaResult::Attached);
    CHECK(package->numberOfVolumes() == 1);
    CHECK(package->volumeEntries().size() == 1);
    fs::remove_all(dir);
}

TEST_CASE("Lasagna project volume tags preserve anonymous remote authentication")
{
    vc::lasagna::LasagnaChannelGroup group;
    group.name = "pred";
    group.sourceLocation = "s3://bucket/artifact/pred.zarr";
    group.discoverAwsCredentials = false;

    const auto tags = vc::lasagna::lasagnaProjectVolumeTags(
        group, "s3://bucket/artifact/dataset.lasagna.json");
    CHECK(std::find(tags.begin(), tags.end(),
                    vc::project::kAnonymousRemoteAuthTag) != tags.end());

    group.discoverAwsCredentials = true;
    const auto signedTags = vc::lasagna::lasagnaProjectVolumeTags(
        group, "s3://bucket/artifact/dataset.lasagna.json");
    CHECK(std::find(signedTags.begin(), signedTags.end(),
                    vc::project::kAnonymousRemoteAuthTag) == signedTags.end());
}

TEST_CASE("Lasagna project preparation keeps numeric scale group ids unique")
{
    const auto dir = temporaryDirectory();
    createZyx(dir / "fiber_sd1_exp002_crop_presence.ome.zarr" / "3");
    createZyx(dir / "fiber_sd1_exp002_crop_nx.ome.zarr" / "3");
    createZyx(dir / "fiber_sd1_exp002_crop_ny.ome.zarr" / "3");
    const auto manifestPath = dir / "fiber.lasagna.json";
    {
        std::ofstream manifest(manifestPath);
        manifest << R"({
          "version":2,
          "source_to_base":1.0,
          "groups":{
            "presence":{
              "zarr":"fiber_sd1_exp002_crop_presence.ome.zarr/3",
              "scaledown":3,
              "channels":["presence"]
            },
            "nx":{
              "zarr":"fiber_sd1_exp002_crop_nx.ome.zarr/3",
              "scaledown":3,
              "channels":["nx"]
            },
            "ny":{
              "zarr":"fiber_sd1_exp002_crop_ny.ome.zarr/3",
              "scaledown":3,
              "channels":["ny"]
            }
          }
        })";
    }

    const auto dataset = vc::lasagna::LasagnaDataset::open(manifestPath);
    const auto prepared = vc::lasagna::prepareLasagnaProjectVolumes(dataset);
    REQUIRE(prepared.size() == 3);
    auto requirePreparedGroup = [&](const std::string& group,
                                    const fs::path& expectedRoot) {
        auto it = std::find_if(
            prepared.begin(), prepared.end(), [&](const auto& item) {
                return std::find(item.tags.begin(), item.tags.end(),
                                 "vc-lasagna-group:" + group) !=
                       item.tags.end();
        });
        REQUIRE(it != prepared.end());
        CHECK(it->location == fs::absolute(expectedRoot).lexically_normal().string());
        CHECK(fs::path(it->location).filename() != "3");
    };
    requirePreparedGroup("presence",
                         dir / "fiber_sd1_exp002_crop_presence.ome.zarr");
    requirePreparedGroup("nx",
                         dir / "fiber_sd1_exp002_crop_nx.ome.zarr");
    requirePreparedGroup("ny",
                         dir / "fiber_sd1_exp002_crop_ny.ome.zarr");

    std::vector<VolumePkg::PreparedVolumeAttachment> attachments;
    for (auto& item : prepared) {
        attachments.push_back({
            std::move(item.location),
            std::move(item.tags),
            std::move(item.volume)});
    }
    REQUIRE(attachments.size() == 3);
    auto requireGroup = [&](const std::string& group,
                            const std::string& expectedName) {
        auto it = std::find_if(
            attachments.begin(), attachments.end(), [&](const auto& item) {
                return std::find(item.tags.begin(), item.tags.end(),
                                 "vc-lasagna-group:" + group) !=
                       item.tags.end();
            });
        REQUIRE(it != attachments.end());
        CHECK(it->volume->name() == expectedName);
        CHECK(it->volume->id().rfind(expectedName + "-", 0) == 0);
        CHECK(it->volume->id().find("/3") == std::string::npos);
    };
    requireGroup("presence", "fiber_sd1_exp002_crop_presence.ome.zarr");
    requireGroup("nx", "fiber_sd1_exp002_crop_nx.ome.zarr");
    requireGroup("ny", "fiber_sd1_exp002_crop_ny.ome.zarr");
    CHECK(attachments[0].volume->id() != attachments[1].volume->id());
    CHECK(attachments[0].volume->id() != attachments[2].volume->id());
    CHECK(attachments[1].volume->id() != attachments[2].volume->id());

    auto package = vc::test::emptyProject();
    REQUIRE(package->attachPreparedLasagnaDataset(
                manifestPath.string(), {}, true, attachments) ==
            VolumePkg::AttachLasagnaResult::Attached);
    CHECK(package->numberOfVolumes() == 3);
    CHECK(package->volumeEntries().size() == 3);
    for (const auto& entry : package->volumeEntries())
        CHECK(fs::path(entry.location).filename() != "3");
    fs::remove_all(dir);
}

TEST_CASE("Lasagna project preparation leaves scale handling to native volume loading")
{
    const auto dir = temporaryDirectory();
    createZyx(dir / "pred.zarr" / "2", {2, 3, 3});
    const auto manifestPath = dir / "data.lasagna.json";
    {
        std::ofstream manifest(manifestPath);
        manifest << R"({
          "version":2,
          "source_to_base":1.0,
          "base_shape_zyx":[8,10,12],
          "groups":{
            "pred":{
              "zarr":"pred.zarr",
              "scaledown":2,
              "channels":["presence"]
            }
          }
        })";
    }

    const auto dataset = vc::lasagna::LasagnaDataset::open(manifestPath);
    const auto prepared = vc::lasagna::prepareLasagnaProjectVolumes(dataset);
    REQUIRE(prepared.size() == 1);
    CHECK(prepared[0].location ==
          fs::absolute(dir / "pred.zarr").lexically_normal().string());
    CHECK(fs::path(prepared[0].location).filename() != "2");
    const auto& volume = prepared[0].volume;
    CHECK(volume->shape() == std::array<int, 3>{8, 12, 12});
    CHECK(volume->shapeXyz() == std::array<int, 3>{12, 12, 8});

    fs::remove_all(dir);
}

TEST_CASE("Lasagna project preparation uses native volume validation")
{
    const auto dir = temporaryDirectory();
    createArray(dir / "pred.zarr", {2, 2, 2, 2, 2});
    const auto manifest = vc::lasagna::LasagnaDatasetManifest::
        parseText(R"({"version":2,"groups":{"pred":{"zarr":"pred.zarr","channels":["presence"]}}})", dir / "data.lasagna.json");
    CHECK_THROWS_WITH_AS(
        vc::lasagna::prepareLasagnaProjectVolumes(vc::lasagna::LasagnaDataset(manifest)),
        doctest::Contains("must be ZYX or CZYX"),
        std::runtime_error);
    fs::remove_all(dir);
}

TEST_CASE("Lasagna project volumes reload without Lasagna-specific reconciliation")
{
    const auto dir = temporaryDirectory();
    createZyx(dir / "presence.zarr");
    createZyx(dir / "nx.zarr");
    const auto manifestPath = dir / "fiber.lasagna.json";
    {
        std::ofstream manifest(manifestPath);
        manifest << R"({"version":2,"groups":{
          "presence":{"zarr":"presence.zarr","channels":["presence"]},
          "nx":{"zarr":"nx.zarr","channels":["nx"]}
        }})";
    }
    const auto dataset = vc::lasagna::LasagnaDataset::open(manifestPath);
    std::vector<VolumePkg::PreparedVolumeAttachment> attachments;
    for (auto& item : vc::lasagna::prepareLasagnaProjectVolumes(dataset)) {
        attachments.push_back({std::move(item.location), std::move(item.tags), std::move(item.volume)});
    }

    vc::project::LoadOptions options;
    options.deferResolution = true;
    const auto store = vc::test::createTestProject();
    auto package = store.open(options);
    REQUIRE(package->attachPreparedLasagnaDataset(manifestPath.string(), {}, false, attachments) == VolumePkg::AttachLasagnaResult::Attached);
    REQUIRE(package->volumeEntries().size() == 2);

    auto reloaded = store.open(options);
    CHECK(reloaded->numberOfVolumes() == 0);
    reloaded->resolveDeferredEntries();
    CHECK(reloaded->numberOfVolumes() == 2);
    CHECK(reloaded->volumeEntries().size() == 2);
    fs::remove_all(dir);
}
