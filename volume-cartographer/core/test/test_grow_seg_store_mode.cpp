// vc_grow_seg_from_seed in store mode: grow a surface into an object store, then
// resume from the stored surface into a new object. With a fixed seed and one
// thread the stored surface equals the tifxyz output of the same run after
// applying that format's negative-coordinate validity rule. A
// neighbor copy projects and refines in one run, creating one surface.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <vc_object_store/objects/GeometryIngest.hpp>
#include <vc_object_store/objects/StoreReader.hpp>
#include <doctest/doctest.h>

#include <vc_reader/zarr.hpp>
#include <vc_reader/zarr_write.hpp>
#include <vc_reader/tifxyz.hpp>
#include "vc/core/types/Volume.hpp"
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include "vc/core/util/QuadSurface.hpp"
#include "vc/tracer/Tracer.hpp"
#include "vc/core/util/NormalGridVolume.hpp"
#ifndef _WIN32  // the loopback server is POSIX sockets; range reads are not on Windows
#include "support/LoopbackHttpServer.hpp"
#endif
#include <vc_object_store/Uuid.hpp>

#include <opencv2/core.hpp>

#include <atomic>
#include <cstdlib>
#include <regex>
#include <sstream>
#include <tuple>
#include <utility>

namespace fs = std::filesystem;
using namespace vc::objects;

namespace {
std::string run(const std::string& command, const fs::path& log)
{
    const int status = std::system((command + " > \"" + log.string() + "\" 2>&1").c_str());
    std::stringstream output;
    output << std::ifstream(log).rdbuf();
    INFO(output.str());
    REQUIRE(status == 0);
    std::smatch match;
    const auto text = output.str();
    REQUIRE(std::regex_search(text, match, std::regex("surface_uuid: ([0-9a-f-]{36})")));
    return match[1];
}

// A 128^3 volume with a bright 9-voxel-thick sheet centred on each z in `centres`.
void writeSheets(const fs::path& dir, const std::vector<int>& centres)
{
    fs::create_directories(dir);
    const std::filesystem::path volumeRoot = dir / "volume.zarr";
    const vcr::zarr::CreateOptions levelZero{.shape = {128, 128, 128}, .chunks = {64, 64, 64}, .compressor = "", .overwrite = true};
    vcr::zarr::Writer::create(volumeRoot / "0", levelZero);
    std::ofstream(volumeRoot / "meta.json") << nlohmann::json{{"type", "vol"}, {"uuid", "test-volume"}, {"name", "test-volume"}, {"format", "zarr"}, {"width", 128}, {"height", 128}, {"slices", 128}, {"voxelsize", 1.0}}.dump();
    std::vector<uint8_t> sheet(128 * 128 * 128, 0);
    for (const int centre : centres)
        for (int z = centre - 4; z <= centre + 4; ++z)
            std::fill_n(sheet.begin() + size_t(z) * 128 * 128, 128 * 128, uint8_t(255 - 20 * std::abs(z - centre)));
    vcr::zarr::Writer::open(dir / "volume.zarr" / "0").writeRegion({0, 0, 0}, {128, 128, 128}, sheet.data());
}

// Odd dimensions exercise a coarse grid whose extent is not an exact multiple
// of the scale factor. Empty padding and one excluded, populated cell coexist.
void writeMaskedPlane(const fs::path& path, cv::Point excluded, float hiddenZ = 64.f,
                      cv::Size size = {15, 13})
{
    cv::Mat_<cv::Vec3f> points(size, cv::Vec3f(-1, -1, -1));
    cv::Mat_<uint8_t> mask(points.size(), uint8_t(0));
    cv::Mat_<uint16_t> generations(points.size(), uint16_t(0));
    for (int r = 2; r < points.rows - 2; ++r)
        for (int c = 2; c < points.cols - 2; ++c) {
            points(r, c) = {float(20 + 4 * c), float(20 + 4 * r), 64.f};
            mask(r, c) = 255;
            generations(r, c) = 1;
        }
    points(excluded)[2] = hiddenZ;
    mask(excluded) = 0;
    QuadSurface surface(points, {0.25f, 0.25f});
    surface.setChannel("mask", mask);
    surface.setChannel("generations", generations);
    surface.save(path, true);
}
}

TEST_CASE("vc_grow_seg_from_seed grows into and resumes from an object store")
{
    const char* tool = std::getenv("VC_GROW_SEG_FROM_SEED_BIN");
    REQUIRE(tool);
    const fs::path dir = fs::temp_directory_path() / ("vc-grow-store-" + util::newUuid());
    writeSheets(dir, {64});
    OpenOptions options; options.author = "grow-store-test";
    { auto store = ObjectStore::create(dir / "objects.vcobj", options); }
    std::ofstream(dir / "params.json") << nlohmann::json{{"generations", 6}, {"thread_limit", 1}, {"min_area_cm", 0}}.dump();
    const std::string base = std::string("\"") + tool + "\" --volume \"" + (dir / "volume.zarr").string() +
        "\" --params \"" + (dir / "params.json").string() + "\" --rng-seed 1 --seed 64 64 64";
    const std::string common = base + " --store \"" + (dir / "objects.vcobj").string() + "\" --volume-uuid test-volume --tag paths";

    const auto grown = run(common, dir / "grow.log");
    const auto resumed = run(common + " --surface " + grown, dir / "resume.log");
    REQUIRE(std::system((base + " --target-dir \"" + (dir / "files").string() + "\" --segment-name grown > \"" +
                         (dir / "files.log").string() + "\" 2>&1").c_str()) == 0);

    auto store = ObjectStore::open(dir / "objects.vcobj", options);
    auto txn = store.read();
    for (const auto& uuid : {grown, resumed}) {
        const auto object = store.objectByUuid(txn, uuid);
        REQUIRE(object.has_value());
        CHECK(object->kind == "surface");
        CHECK(object->tags == std::vector<std::string>{"paths"});
        const auto meta = nlohmann::json::parse(object->meta);
        CHECK(meta.at("coordinates").at("volume_uuid") == "test-volume");
        CHECK(meta.at("provenance").at("tool") == "vc_grow_seg_from_seed");
        CHECK(load_quad_from_store(vc::objects::LocalStoreReader(store, txn), uuid)->countValidPoints() > 4);
    }
    const auto stored = load_quad_from_store(vc::objects::LocalStoreReader(store, txn), grown);
    const auto files = load_quad_from_tifxyz(dir / "files");
    REQUIRE(stored->rawPointsPtr()->size() == files->rawPointsPtr()->size());
    auto inFileFormat = stored->rawPointsPtr()->clone();
    for (auto& point : inFileFormat)
        if (!vcr::tifxyz::vertexValid(point.val)) point = {-1.f, -1.f, -1.f};
    CHECK(cv::norm(inFileFormat, *files->rawPointsPtr(), cv::NORM_INF) == 0);
    CHECK(nlohmann::json::parse(store.objectByUuid(txn, resumed)->meta).at("provenance").at("sources") ==
          nlohmann::json::array({grown}));
    std::error_code ignored;
    fs::remove_all(dir, ignored);
}

TEST_CASE("A neighbor copy projects and refines in one run and creates one surface")
{
    const char* tool = std::getenv("VC_GROW_SEG_FROM_SEED_BIN");
    REQUIRE(tool);
    const fs::path dir = fs::temp_directory_path() / ("vc-grow-neighbor-" + util::newUuid());
    writeSheets(dir, {40, 90});
    OpenOptions options; options.author = "grow-store-test";
    { auto store = ObjectStore::create(dir / "objects.vcobj", options); }
    std::ofstream(dir / "grow.json") << nlohmann::json{{"generations", 6}, {"thread_limit", 1}, {"min_area_cm", 0}}.dump();
    std::ofstream(dir / "copy.json") << nlohmann::json{
        {"mode", "gen_neighbor"}, {"neighbor_dir", "out"}, {"neighbor_max_distance", 80},
        {"refine", {{"max_gen", 1}, {"generations", 1}, {"thread_limit", 1}, {"min_area_cm", 0}}}}.dump();
    const std::string common = std::string("\"") + tool + "\" --volume \"" + (dir / "volume.zarr").string() +
        "\" --store \"" + (dir / "objects.vcobj").string() + "\" --volume-uuid test-volume --tag paths";

    const auto grown = run(common + " --params \"" + (dir / "grow.json").string() + "\" --rng-seed 1 --seed 64 64 40",
                           dir / "grow.log");
    const auto copied = run(common + " --params \"" + (dir / "copy.json").string() + "\" --surface " + grown,
                            dir / "copy.log");

    auto store = ObjectStore::open(dir / "objects.vcobj", options);
    auto txn = store.read();
    CHECK(store.selectObjects(txn, {}).size() == 2);
    const auto meta = nlohmann::json::parse(store.objectByUuid(txn, copied)->meta);
    CHECK(meta.at("provenance").at("sources") == nlohmann::json::array({grown}));
    CHECK(meta.at("vc_gsfs_mode") == "resume");  // the projection was refined in the same run
    // The source's vertices outside this small volume are invalid, which leaves one quad to copy.
    CHECK(load_quad_from_store(vc::objects::LocalStoreReader(store, txn), copied)->countValidPoints() >= 4);
    std::error_code ignored;
    fs::remove_all(dir, ignored);
}

TEST_CASE("A TIFXYZ import resumes with an optional GrowPatch anchor")
{
    bool request_anchor = false;
    bool mask_seed = false;
    SUBCASE("Default resume does not activate the imported anchor") {}
    SUBCASE("Default resume preserves a deliberately masked seed") { mask_seed = true; }
    SUBCASE("An explicit anchor survives growth, saving and reloading") { request_anchor = true; }
    SUBCASE("An explicit anchor rejects a deliberately masked seed") {
        request_anchor = true;
        mask_seed = true;
    }

    const char* tool = std::getenv("VC_GROW_SEG_FROM_SEED_BIN");
    REQUIRE(tool);
    const fs::path dir = fs::temp_directory_path() / ("vc-grow-import-anchor-" + util::newUuid());
    writeSheets(dir, {64});
    const nlohmann::json anchor = {64, 64, 64};
    nlohmann::json params{{"generations", 4}, {"thread_limit", 1}, {"min_area_cm", 0},
                         {"seed_anchor_xyz", anchor}};
    std::ofstream(dir / "grow.json") << params;
    const std::string common = std::string("\"") + tool + "\" --volume \"" + (dir / "volume.zarr").string() +
        "\" --rng-seed 1";
    REQUIRE(std::system((common + " --params \"" + (dir / "grow.json").string() + "\" --seed 64 64 64 --target-dir \"" +
                         (dir / "tifxyz").string() + "\" --segment-name anchored > \"" +
                         (dir / "grow.log").string() + "\" 2>&1").c_str()) == 0);

    cv::Point seed_grid(-1, -1);
    if (mask_seed) {
        auto surface = load_quad_from_tifxyz(dir / "tifxyz");
        auto mask = surface->validMask();
        for (const auto [row, col, point] : surface->validPoints()) {
            if (point == cv::Vec3f(64, 64, 64)) {
                seed_grid = {col, row};
                mask(row, col) = 0;
            }
        }
        REQUIRE(seed_grid.x >= 0);
        surface->setChannel("mask", mask);
        surface->save(dir / "tifxyz", true);
    }

    OpenOptions options; options.author = "grow-store-test";
    const auto dbPath = dir / "objects.vcobj";
    std::string imported;
    int initial_valid = 0;
    {
        auto store = ObjectStore::create(dbPath, options);
        const auto report = ingestGeometrySource(store, "surface", dir / "tifxyz", {},
            R"({"volume_uuid":"test-volume","scale_factor":1})");
        REQUIRE(report.problems.empty());
        REQUIRE(report.uuids.size() == 1);
        imported = report.uuids.front();
        auto txn = store.read();
        const auto meta = nlohmann::json::parse(store.objectByUuid(txn, imported)->meta);
        CHECK_FALSE(meta.contains("seed_anchor"));
        CHECK(meta.at("source").at("seed_anchor").at("xyz") == anchor);
        initial_valid = load_quad_from_store(vc::objects::LocalStoreReader(store, txn), imported)->countValidPoints();
    }

    params["generations"] = 5;
    if (!request_anchor) params.erase("seed_anchor_xyz");
    std::ofstream(dir / "resume.json") << params;
    const std::string resume_command = common + " --params \"" + (dir / "resume.json").string() + "\" --store \"" +
        dbPath.string() + "\" --volume-uuid test-volume --resume-opt skip --surface ";
    if (request_anchor && mask_seed) {
        CHECK(std::system((resume_command + imported + " > \"" + (dir / "resume.log").string() + "\" 2>&1").c_str()) != 0);
        std::stringstream output;
        output << std::ifstream(dir / "resume.log").rdbuf();
        CHECK(output.str().find("seed anchor was lost or moved") != std::string::npos);
    } else {
        const auto resumed = run(resume_command + imported, dir / "resume.log");
        int resumed_valid = 0;
        {
            auto store = ObjectStore::open(dbPath, options);
            auto txn = store.read();
            const auto object = store.objectByUuid(txn, resumed);
            REQUIRE(object.has_value());
            const auto meta = nlohmann::json::parse(object->meta);
            auto surface = load_quad_from_store(vc::objects::LocalStoreReader(store, txn), resumed);
            resumed_valid = surface->countValidPoints();
            CHECK(resumed_valid > initial_valid);
            if (request_anchor) {
                CHECK(meta.at("seed_anchor").at("xyz") == anchor);
            } else {
                CHECK_FALSE(meta.contains("seed_anchor"));
            }
            if (mask_seed) {
                const auto offset = meta.at("grid_offset").get<std::vector<int>>();
                const auto mask = surface->channel("mask", SURF_CHANNEL_NORESIZE);
                REQUIRE_FALSE(mask.empty());
                const cv::Point target(seed_grid.x + offset[0], seed_grid.y + offset[1]);
                CHECK(mask.at<uint8_t>(target) == 0);
                const vc::objects::LocalStoreReader reader(store, txn);
                const auto selected = reader.currentObject(resumed);
                REQUIRE(selected && selected->geometryRevision);
                const auto array = reader.readGeometryRectangle(*selected->geometryRevision, "generations",
                                                                target.y, target.x, 1, 1);
                CHECK(array == std::vector<uint8_t>{1, 0});
            }
        }

        if (request_anchor) {
            // Reopening the just-written native result must retain its opt-in contract.
            params.erase("seed_anchor_xyz");
            std::ofstream(dir / "resume.json") << params;
            CHECK(std::system((resume_command + resumed + " > \"" + (dir / "guard.log").string() + "\" 2>&1").c_str()) != 0);
            std::stringstream output;
            output << std::ifstream(dir / "guard.log").rdbuf();
            CHECK(output.str().find("anchored resume requires seed_anchor_xyz") != std::string::npos);
            params["seed_anchor_xyz"] = anchor;
            params["generations"] = 6;
            std::ofstream(dir / "resume.json") << params;
            const auto reloaded = run(resume_command + resumed, dir / "reload.log");
            auto store = ObjectStore::open(dbPath, options);
            auto txn = store.read();
            CHECK(nlohmann::json::parse(store.objectByUuid(txn, reloaded)->meta).at("seed_anchor").at("xyz") == anchor);
            auto surface = load_quad_from_store(vc::objects::LocalStoreReader(store, txn), reloaded);
            CHECK(surface->countValidPoints() > resumed_valid);
            int seed_points = 0;
            for (const auto [row, col, point] : surface->validPoints())
                if (point == cv::Vec3f(64, 64, 64)) ++seed_points;
            CHECK(seed_points == 1);
        }
    }
    std::error_code ignored;
    fs::remove_all(dir, ignored);
}

TEST_CASE("Coarse interpolation does not use an excluded vertex's hidden coordinates")
{
    const fs::path dir = fs::temp_directory_path() / ("vc-grow-coarse-hidden-" + util::newUuid());
    writeSheets(dir, {64});
    const cv::Point excluded(4, 4);  // sampled by the factor-two working grid
    writeMaskedPlane(dir / "low", excluded, 64.f);
    writeMaskedPlane(dir / "high", excluded, 364.f);
    auto low = load_quad_from_tifxyz(dir / "low");
    auto high = load_quad_from_tifxyz(dir / "high");
    REQUIRE(low->rawPointsPtr()->at<cv::Vec3f>(excluded) == cv::Vec3f(-1, -1, -1));
    REQUIRE(high->rawPointsPtr()->at<cv::Vec3f>(excluded) == cv::Vec3f(-1, -1, -1));
    vcr::zarr::OpenOptions openOptions;
    openOptions.memoryCache = std::make_shared<vcr::MemoryCache>(16 * 1024 * 1024);
    auto volume = vcr::zarr::openPyramidLevel((dir / "volume.zarr").string(), 0, openOptions);
    const nlohmann::json params{{"generations", 1}, {"growth_scale", 1}, {"resume_opt", "skip"},
                                {"disable_grid_expansion", true}, {"thread_limit", 1}, {"min_area_cm", 0}};
    // With no added generation this isolates output interpolation from solving.
    std::unique_ptr<QuadSurface> a(tracer(*volume.array, 1.f, {64, 64, 64}, params, 1.f, low.get()));
    std::unique_ptr<QuadSurface> b(tracer(*volume.array, 1.f, {64, 64, 64}, params, 1.f, high.get()));
    REQUIRE(a);
    REQUIRE(b);
    const auto& aPoints = *std::as_const(*a).rawPointsPtr();
    const auto& bPoints = *std::as_const(*b).rawPointsPtr();
    REQUIRE(aPoints.size() == bPoints.size());
    CHECK(a->meta.at("grid_offset") == b->meta.at("grid_offset"));
    int compared = 0;
    for (int r = 0; r < aPoints.rows; ++r)
        for (int c = 0; c < aPoints.cols; ++c) {
            const bool aValid = vc::geometry::validSurfacePoint(aPoints(r, c));
            const bool bValid = vc::geometry::validSurfacePoint(bPoints(r, c));
            CHECK(aValid == bValid);
            if (aValid && bValid) {
                CHECK(aPoints(r, c) == bPoints(r, c));
                ++compared;
            }
        }
    CHECK(compared > 20);
    const auto offset = a->meta.at("grid_offset").get<std::vector<int>>();
    const cv::Point target = excluded + cv::Point(offset[0], offset[1]);
    REQUIRE(cv::Rect(cv::Point(), aPoints.size()).contains(target));
    CHECK(aPoints(target) == cv::Vec3f(-1, -1, -1));
    CHECK(bPoints(target) == cv::Vec3f(-1, -1, -1));
    std::error_code ignored;
    fs::remove_all(dir, ignored);
}

TEST_CASE("An off-lattice exclusion survives coarse store output and full-resolution resume")
{
    const char* tool = std::getenv("VC_GROW_SEG_FROM_SEED_BIN");
    REQUIRE(tool);
    const fs::path dir = fs::temp_directory_path() / ("vc-grow-coarse-exclusion-" + util::newUuid());
    writeSheets(dir, {64});
    const cv::Point excluded(2, 5);  // left edge, skipped by factor-two sampling
    writeMaskedPlane(dir / "source", excluded);
    OpenOptions options; options.author = "grow-store-test";
    const auto dbPath = dir / "objects.vcobj";
    std::string imported;
    {
        auto store = ObjectStore::create(dbPath, options);
        const auto report = ingestGeometrySource(store, "surface", dir / "source", {},
            R"({"volume_uuid":"test-volume","scale_factor":1})");
        REQUIRE(report.problems.empty());
        REQUIRE(report.uuids.size() == 1);
        imported = report.uuids.front();
    }
    nlohmann::json params{{"generations", 3}, {"growth_scale", 1}, {"growth_directions", {"right"}},
                          {"thread_limit", 1}, {"min_area_cm", 0}};
    std::ofstream(dir / "params.json") << params;
    const std::string common = std::string("\"") + tool + "\" --volume \"" + (dir / "volume.zarr").string() +
        "\" --params \"" + (dir / "params.json").string() + "\" --store \"" + dbPath.string() +
        "\" --volume-uuid test-volume --rng-seed 1 --resume-opt skip --surface ";
    const auto coarse = run(common + imported, dir / "coarse.log");
    cv::Point coarseCell;
    int coarseValid = 0;
    const auto checkExcluded = [&](const std::string& uuid, cv::Point sourceCell) {
        auto store = ObjectStore::open(dbPath, options);
        auto txn = store.read();
        const LocalStoreReader reader(store, txn);
        const auto selected = reader.currentObject(uuid);
        REQUIRE(selected && selected->geometryRevision);
        const auto metadata = nlohmann::json::parse(selected->record.meta);
        const auto offset = metadata.at("grid_offset").get<std::vector<int>>();
        const cv::Point target = sourceCell + cv::Point(offset[0], offset[1]);
        const auto surface = load_quad_from_store(reader, uuid);
        REQUIRE(cv::Rect(cv::Point(), surface->rawPointsPtr()->size()).contains(target));
        CHECK(surface->rawPointsPtr()->at<cv::Vec3f>(target) == cv::Vec3f(-1, -1, -1));
        CHECK(reader.readGeometryRectangle(*selected->geometryRevision, "growth_exclusions", target.y, target.x, 1, 1) ==
              std::vector<uint8_t>{255});
        CHECK(reader.readGeometryRectangle(*selected->geometryRevision, "valid", target.y, target.x, 1, 1) ==
              std::vector<uint8_t>{0});
        return std::pair(target, surface->countValidPoints());
    };
    std::tie(coarseCell, coarseValid) = checkExcluded(coarse, excluded);
    // Reopen at the original resolution, growing back towards the excluded edge.
    params["growth_scale"] = 0;
    params["generations"] = 5;
    params["growth_directions"] = {"left"};
    std::ofstream(dir / "params.json") << params;
    const auto fine = run(common + coarse, dir / "fine.log");
    const auto [fineCell, fineValid] = checkExcluded(fine, coarseCell);
    CHECK(fineValid > coarseValid);
    std::error_code ignored;
    fs::remove_all(dir, ignored);
}

TEST_CASE("Explicit selected repair does not inherit an unselected coarse-cell exclusion")
{
    const fs::path dir = fs::temp_directory_path() / ("vc-grow-selected-repair-" + util::newUuid());
    writeSheets(dir, {64});
    // Both cells occupy one factor-two or factor-four working cell. Only the
    // off-lattice cell is selected; the sampled cell must remain excluded.
    const cv::Point unselected(8, 8);
    const cv::Point selected(9, 9);
    writeMaskedPlane(dir / "source", unselected, 64.f, {21, 21});
    auto source = load_quad_from_tifxyz(dir / "source");
    auto mask = source->vertexMask();
    auto points = source->pointsForStorage();
    mask(selected) = 0;
    QuadSurface input(points, source->scale());
    input.setChannel("mask", mask);
    input.setChannel("generations", source->channel("generations").clone());
    input.save(dir / "source", true);

    vcr::zarr::OpenOptions openOptions;
    openOptions.memoryCache = std::make_shared<vcr::MemoryCache>(16 * 1024 * 1024);
    auto volume = vcr::zarr::openPyramidLevel((dir / "volume.zarr").string(), 0, openOptions);
    cv::Mat_<uint8_t> selection(points.size(), uint8_t(0));
    selection(selected) = 255;
    const auto shiftedCell = [](const QuadSurface& result, cv::Point inputCell) {
        const auto offset = result.meta.at("grid_offset").get<std::vector<int>>();
        return inputCell + cv::Point(offset[0], offset[1]);
    };
    for (const int level : {0, 1, 2}) {
        INFO("growth_scale=" << level);
        nlohmann::json params{{"generations", 3}, {"growth_scale", level}, {"resume_opt", "skip"},
                              {"disable_grid_expansion", true}, {"thread_limit", 1}, {"min_area_cm", 0}};
        // An ordinary allowed-growth mask is a limit, not permission to undo
        // exclusions. Manual Add supplies the explicit repair opt-in below.
        auto constrainedInput = load_quad_from_tifxyz(dir / "source");
        std::unique_ptr<QuadSurface> constrained(tracer(*volume.array, 1.f, {64, 64, 64}, params,
                                                      1.f, constrainedInput.get(), {}, {}, {}, &selection));
        REQUIRE(constrained);
        const cv::Point constrainedSelected = shiftedCell(*constrained, selected);
        REQUIRE(cv::Rect(cv::Point{}, constrained->rawPointsPtr()->size()).contains(constrainedSelected));
        CHECK_FALSE(vc::geometry::validSurfacePoint(constrained->rawPointsPtr()->at<cv::Vec3f>(constrainedSelected)));
        CHECK(constrained->vertexMask()(constrainedSelected) == 0);
        CHECK(constrained->channel("growth_exclusions").at<uint8_t>(constrainedSelected) == 255);

        params["repair_selected_exclusions"] = true;
        auto repairInput = load_quad_from_tifxyz(dir / "source");
        std::unique_ptr<QuadSurface> repaired(tracer(*volume.array, 1.f, {64, 64, 64}, params,
                                                   1.f, repairInput.get(), {}, {}, {}, &selection));
        REQUIRE(repaired);
        const cv::Point repairedSelected = shiftedCell(*repaired, selected);
        const cv::Point repairedUnselected = shiftedCell(*repaired, unselected);
        REQUIRE(cv::Rect(cv::Point{}, repaired->rawPointsPtr()->size()).contains(repairedSelected));
        REQUIRE(cv::Rect(cv::Point{}, repaired->rawPointsPtr()->size()).contains(repairedUnselected));
        CHECK(vc::geometry::validSurfacePoint(repaired->rawPointsPtr()->at<cv::Vec3f>(repairedSelected)));
        CHECK(repaired->vertexMask()(repairedSelected) == 255);
        CHECK(repaired->channel("growth_exclusions").at<uint8_t>(repairedSelected) == 0);
        CHECK_FALSE(vc::geometry::validSurfacePoint(repaired->rawPointsPtr()->at<cv::Vec3f>(repairedUnselected)));
        CHECK(repaired->vertexMask()(repairedUnselected) == 0);
        CHECK(repaired->channel("growth_exclusions").at<uint8_t>(repairedUnselected) == 255);
        CHECK(repaired->pointsForStorage()(repairedUnselected) == points(unselected));
    }
    std::error_code ignored;
    fs::remove_all(dir, ignored);
}

TEST_CASE("Inpaint retains solved coordinates and clears repaired exclusions")
{
    const fs::path dir = fs::temp_directory_path() / ("vc-grow-inpaint-repair-" + util::newUuid());
    writeSheets(dir, {64});
    const cv::Point hole(8, 8);
    // A deliberately incorrect hidden coordinate must not overwrite the
    // geometry reconstructed from the surrounding sheet.
    writeMaskedPlane(dir / "source", hole, 84.f, {21, 21});
    {
        auto initial = load_quad_from_tifxyz(dir / "source");
        auto mask = initial->vertexMask();
        mask(2, 2) = 0;  // boundary indentation, not a closed Inpaint hole
        QuadSurface input(initial->pointsForStorage(), initial->scale());
        input.setChannel("mask", mask);
        input.setChannel("generations", initial->channel("generations").clone());
        input.save(dir / "source", true);
    }
    auto source = load_quad_from_tifxyz(dir / "source");
    vcr::zarr::OpenOptions openOptions;
    openOptions.memoryCache = std::make_shared<vcr::MemoryCache>(16 * 1024 * 1024);
    auto volume = vcr::zarr::openPyramidLevel((dir / "volume.zarr").string(), 0, openOptions);
    const nlohmann::json params{{"generations", 3}, {"inpaint", true}, {"resume_opt", "skip"},
                                {"thread_limit", 1}, {"min_area_cm", 0}};
    std::unique_ptr<QuadSurface> result(tracer(*volume.array, 1.f, {64, 64, 64}, params, 1.f, source.get()));
    REQUIRE(result);
    const auto solved = result->rawPointsPtr()->at<cv::Vec3f>(hole);
    CHECK(vc::geometry::validSurfacePoint(solved));
    CHECK(std::abs(solved[2] - 64.f) < 1.f);
    CHECK(result->vertexMask()(hole) == 255);
    CHECK(result->channel("growth_exclusions").at<uint8_t>(hole) == 0);
    CHECK_FALSE(vc::geometry::validSurfacePoint(result->rawPointsPtr()->at<cv::Vec3f>(2, 2)));
    CHECK(result->vertexMask()(2, 2) == 0);
    CHECK(result->channel("growth_exclusions").at<uint8_t>(2, 2) == 255);
    std::error_code ignored;
    fs::remove_all(dir, ignored);
}

#ifndef _WIN32  // range reads, served by the POSIX loopback server
TEST_CASE("Inpaint keeps its fill when only support scoring meets a failed range read")
{
    // Range reads on a streamed store whose slices the fill needs are absent
    // (no normals there, not a failure), and whose xy slice 67, three voxels
    // from the sheet, fails: only support scoring, which looks up to the weak
    // distance (4 voxels) away, reads it, after the fill is final. The fill is
    // kept with its flags withheld (not_scored), as main keeps it when scoring
    // cannot read a slice; a failure the solve meets is what stops a patch.
    const fs::path dir = fs::temp_directory_path() / ("vc-grow-inpaint-scoring-" + util::newUuid());
    writeSheets(dir, {64});
    const cv::Point hole(8, 8);
    writeMaskedPlane(dir / "source", hole, 84.f, {21, 21});
    fs::create_directories(dir / "ng-store");
    std::ofstream(dir / "ng-store" / "metadata.json") << R"({"sparse-volume": 1, "spiral-step": 20.0})";
    vc::test::LoopbackHttpServer server;
    server.sendETags();
    server.serveDirectory(dir / "ng-store", "/ng");
    std::atomic<int> refused{0};
    server.setHandler([&](const vc::test::LoopbackHttpServer::Request& request)
                          -> std::optional<vc::test::LoopbackHttpServer::Response> {
        if (request.path != "/ng/xy/000067.grid") return std::nullopt;
        ++refused;
        return vc::test::LoopbackHttpServer::Response{503, "down", {}, false};
    });
    const std::string url = server.url() + "/ng";
    const fs::path marker = vcr::zarr::decodedCachePath(dir / "cache", url);
    fs::create_directories(marker);
    REQUIRE(vc::core::util::writeNormalGridsRemoteMarker(marker, url));
    fs::create_directories(dir / "config");
    std::ofstream(dir / "config" / "VC3D.ini") << "[perf]\nremote_cache_min_free_gib=0\n";
    setenv("VC3D_CONFIG_DIR", (dir / "config").c_str(), 1);
    setenv("VC_NORMAL_GRID_RANGE_READS", "1", 1);

    auto source = load_quad_from_tifxyz(dir / "source");
    vcr::zarr::OpenOptions openOptions;
    openOptions.memoryCache = std::make_shared<vcr::MemoryCache>(16 * 1024 * 1024);
    auto volume = vcr::zarr::openPyramidLevel((dir / "volume.zarr").string(), 0, openOptions);
    const nlohmann::json params{{"generations", 3}, {"inpaint", true}, {"resume_opt", "skip"},
                                {"thread_limit", 1}, {"min_area_cm", 0},
                                {"normal_grid_path", marker.string()}};
    std::unique_ptr<QuadSurface> result;
    CHECK_NOTHROW(result.reset(tracer(*volume.array, 1.f, {64, 64, 64}, params, 1.f, source.get())));
    unsetenv("VC_NORMAL_GRID_RANGE_READS");
    REQUIRE(result);
    CHECK(refused > 0);  // scoring did ask for it
    CHECK(vc::geometry::validSurfacePoint(result->rawPointsPtr()->at<cv::Vec3f>(hole)));
    REQUIRE(result->meta.contains(INPAINT_SUPPORT_CHANNEL));
    CHECK(result->meta[INPAINT_SUPPORT_CHANNEL].value("status", "") == "not_scored");
    CHECK(result->meta[INPAINT_SUPPORT_CHANNEL].value("reason", "").find("slice 67") != std::string::npos);
    std::error_code ignored;
    fs::remove_all(dir, ignored);
}
#endif

TEST_CASE("Coarse Inpaint leaves unsolved off-lattice exclusions masked")
{
    const fs::path dir = fs::temp_directory_path() / ("vc-grow-inpaint-unsolved-" + util::newUuid());
    writeSheets(dir, {64});
    const cv::Point hole(9, 9);
    writeMaskedPlane(dir / "source", hole, 84.f, {21, 21});
    vcr::zarr::OpenOptions openOptions;
    openOptions.memoryCache = std::make_shared<vcr::MemoryCache>(16 * 1024 * 1024);
    auto volume = vcr::zarr::openPyramidLevel((dir / "volume.zarr").string(), 0, openOptions);
    for (const int level : {1, 2}) {
        INFO("growth_scale=" << level);
        auto source = load_quad_from_tifxyz(dir / "source");
        const auto original = source->pointsForStorage()(hole);
        const nlohmann::json params{{"generations", 3}, {"inpaint", true}, {"growth_scale", level},
                                    {"thread_limit", 1}, {"min_area_cm", 0}};
        std::unique_ptr<QuadSurface> result(tracer(*volume.array, 1.f, {64, 64, 64}, params, 1.f, source.get()));
        REQUIRE(result);
        // Nearest coarse sampling never saw this hole. Interpolation alone
        // must not imply that an Inpaint solve repaired the exclusion.
        CHECK_FALSE(vc::geometry::validSurfacePoint(result->rawPointsPtr()->at<cv::Vec3f>(hole)));
        CHECK(result->vertexMask()(hole) == 0);
        CHECK(result->channel("growth_exclusions").at<uint8_t>(hole) == 255);
        CHECK(result->pointsForStorage()(hole) == original);
    }
    std::error_code ignored;
    fs::remove_all(dir, ignored);
}

TEST_CASE("A correction can hold selected input vertices while its neighbors move")
{
    const fs::path dir = fs::temp_directory_path() / ("vc-grow-protect-" + util::newUuid());
    writeSheets(dir, {64});
    const cv::Point excluded(2, 2), pin(8, 6), moved(7, 6);
    writeMaskedPlane(dir / "source", excluded);
    vcr::zarr::OpenOptions options;
    options.memoryCache = std::make_shared<vcr::MemoryCache>(16 * 1024 * 1024);
    const auto volume = vcr::zarr::openPyramidLevel((dir / "volume.zarr").string(), 0, options);
    PointCollections corrections;
    corrections.addCollection("pull");
    corrections.addPoint("pull", {48.f, 44.f, 70.f});
    nlohmann::json params{{"grow_steps", 0}, {"resume_opt", "skip"}, {"correction_weight", 10},
                          {"thread_limit", 1}, {"min_area_cm", 0}};
    const auto run = [&](const PointCollections& edits) {
        auto source = load_quad_from_tifxyz(dir / "source", SURF_LOAD_IGNORE_MASK);
        return std::unique_ptr<QuadSurface>(tracer(*volume.array, 1.f, {64, 64, 64}, params,
                                                  1.f, source.get(), {}, {}, edits));
    };
    const auto shifted = [](QuadSurface& out, cv::Point cell) {
        const auto offset = out.meta.at("grid_offset").get<std::vector<int>>();
        return cell + cv::Point(offset[0], offset[1]);
    };
    const auto original = load_quad_from_tifxyz(dir / "source")->pointsForStorage().clone();
    auto free = run(corrections);
    REQUIRE(free);
    CHECK(free->rawPoints()(shifted(*free, pin)) != original(pin));
    params["protected_vertices"] = {{8, 6}, {6, 6}};
    auto held = run(corrections);
    REQUIRE(held);
    // The editor can undo a correction in place only on the original grid.
    CHECK(held->rawPoints().size() == original.size());
    CHECK(shifted(*held, pin) == pin);
    for (auto cell : {pin, cv::Point(6, 6)})
        CHECK(held->rawPoints()(shifted(*held, cell)) == original(cell));
    CHECK(held->rawPoints()(shifted(*held, moved)) != original(moved));
    CHECK(held->vertexMask()(shifted(*held, excluded)) == 0);
    CHECK(held->channel("growth_exclusions").at<uint8_t>(shifted(*held, excluded)) == 255);
    CHECK_THROWS_AS(run(PointCollections{}), std::invalid_argument);
    params["growth_scale"] = 1;
    CHECK_THROWS_AS(run(corrections), std::invalid_argument);
    params.erase("growth_scale");
    PointCollections outside;
    const auto id = outside.addCollection("outside");
    outside.addPoint("outside", {48.f, 44.f, 70.f});
    outside.setCollectionAnchor2d(id, cv::Vec2f(15, 6));
    CHECK_THROWS_AS(run(outside), std::invalid_argument);
    for (const auto& cells : nlohmann::json::parse(
             "[[], [[1]], [[-1,6]], [[15,6]], [[8,13]], [[8.5,6]], [[2,2]], [[0,0]], [[8,6],[2,2]]]")) {
        params["protected_vertices"] = cells;
        CHECK_THROWS_AS(run(corrections), std::invalid_argument);
    }
    // Exclusions can retain valid XYZ even without a separate mask channel.
    QuadSurface marked(original.clone(), {0.25f, 0.25f});
    cv::Mat_<uint8_t> marker(original.size(), uint8_t(0));
    marker(excluded) = 255;
    marked.setChannel("growth_exclusions", marker);
    marked.setChannel("generations", cv::Mat_<uint16_t>(original.size(), uint16_t(1)));
    params["protected_vertices"] = {{excluded.x, excluded.y}};
    CHECK_THROWS_AS(std::unique_ptr<QuadSurface>(tracer(*volume.array, 1.f, {64, 64, 64}, params,
                                                      1.f, &marked, {}, {}, corrections)), std::invalid_argument);
    // A registered view can place valid vertices at negative coordinates.
    cv::Mat_<cv::Vec3f> registered = original.clone();
    for (auto& point : registered)
        if (point[0] != -1) point[0] -= 52.5f;
    QuadSurface view(registered, {0.25f, 0.25f});
    view.id = "registered";
    view.setChannel("generations", cv::Mat_<uint16_t>(original.size(), uint16_t(1)));
    PointCollections pull;
    pull.addCollection("pull");
    pull.addPoint("pull", {-4.5f, 44.f, 70.f});
    params["protected_vertices"] = {{pin.x, pin.y}};
    std::unique_ptr<QuadSurface> fromView(tracer(*volume.array, 1.f, {64, 64, 64}, params, 1.f, &view, {}, {}, pull));
    REQUIRE(fromView);
    CHECK(fromView->rawPoints()(shifted(*fromView, pin)) == registered(pin));
    CHECK(fromView->vertexMask()(shifted(*fromView, pin)) == 255);
    // A transform can also give a visible input coordinates that the output
    // mask would discard. Never report such a vertex as protected.
    for (const auto& point : {cv::Vec3f(52, -1, 64), cv::Vec3f(52, 44, 0), cv::Vec3f(52, 44, -0.5f)}) {
        (*view.rawPointsPtr())(pin) = point;
        view.invalidateCache();
        CHECK_THROWS_AS(std::unique_ptr<QuadSurface>(tracer(*volume.array, 1.f, {64, 64, 64}, params,
                                                          1.f, &view, {}, {}, pull)), std::invalid_argument);
    }
    std::error_code ignored;
    fs::remove_all(dir, ignored);
}

TEST_CASE("Protected corrections follow the input grid through growth and store reopen")
{
    const char* tool = std::getenv("VC_GROW_SEG_FROM_SEED_BIN");
    REQUIRE(tool);
    const fs::path dir = fs::temp_directory_path() / ("vc-grow-protect-resume-" + util::newUuid());
    writeSheets(dir, {64});
    cv::Point excluded(2, 2), pin(8, 6);
    writeMaskedPlane(dir / "source", excluded);
    const auto source = load_quad_from_tifxyz(dir / "source");
    const auto original = source->rawPoints()(pin);
    int valid = source->countValidPoints();
    OpenOptions options; options.author = "grow-store-test";
    const auto dbPath = dir / "objects.vcobj";
    std::string uuid;
    {
        auto store = ObjectStore::create(dbPath, options);
        const auto report = ingestGeometrySource(store, "surface", dir / "source", {},
            R"({"volume_uuid":"test-volume","scale_factor":1})");
        REQUIRE(report.uuids.size() == 1);
        uuid = report.uuids.front();
    }
    auto edit = nlohmann::json::parse(R"({"vc_pointcollections_json_version":"1",
        "collections":{"1":{"name":"pull","points":{"1":{"p":[48,44,70]}}}}})");
    const auto command = std::string("\"") + tool + "\" --volume \"" + (dir / "volume.zarr").string() +
        "\" --params \"" + (dir / "params.json").string() + "\" --store \"" + dbPath.string() +
        "\" --volume-uuid test-volume --rng-seed 1 --resume-opt skip --correct \"" +
        (dir / "edit.json").string() + "\" --surface ";
    for (const auto direction : {"left", "up"}) {
        edit["collections"]["1"]["anchor2d"] = {pin.x - 1, pin.y};
        std::ofstream(dir / "edit.json") << edit;
        const nlohmann::json params{{"grow_steps", 5}, {"growth_directions", {direction}},
                                    {"thread_limit", 1}, {"min_area_cm", 0}, {"correction_weight", 10},
                                    {"protected_vertices", {{pin.x, pin.y}}}};
        std::ofstream(dir / "params.json") << params;
        uuid = run(command + uuid, dir / (std::string(direction) + ".log"));
        auto store = ObjectStore::open(dbPath, options);
        auto txn = store.read();
        const LocalStoreReader reader(store, txn);
        const auto selected = reader.currentObject(uuid);
        REQUIRE(selected && selected->geometryRevision);
        const auto surface = load_quad_from_store(reader, *selected);
        const auto offset = surface->meta.at("grid_offset").get<std::vector<int>>();
        REQUIRE(offset.size() == 2);
        CHECK(offset[0] != offset[1]);
        pin += cv::Point(offset[0], offset[1]);
        excluded += cv::Point(offset[0], offset[1]);
        const cv::Rect bounds(cv::Point{}, surface->rawPoints().size());
        REQUIRE(bounds.contains(pin));
        REQUIRE(bounds.contains(excluded));
        CHECK(surface->countValidPoints() > valid);
        valid = surface->countValidPoints();
        CHECK(surface->rawPoints()(pin) == original);
        CHECK(surface->vertexMask()(excluded) == 0);
        CHECK(reader.readGeometryRectangle(*selected->geometryRevision, "growth_exclusions", excluded.y,
                                           excluded.x, 1, 1) == std::vector<uint8_t>{255});
    }
    std::error_code ignored;
    fs::remove_all(dir, ignored);
}

TEST_CASE("A masked generation survives rewind without limiting later growth")
{
    const fs::path dir = fs::temp_directory_path() / ("vc-grow-rewind-" + util::newUuid());
    writeSheets(dir, {64});
    const cv::Point excluded(2, 2);
    writeMaskedPlane(dir / "source", excluded);
    auto source = load_quad_from_tifxyz(dir / "source");
    auto mask = source->vertexMask();
    auto points = source->pointsForStorage();
    const auto hiddenXYZ = points(excluded);
    cv::Mat_<uint16_t> generations = source->channel("generations");
    for (int r = 0; r < generations.rows; ++r)
        for (int c = 0; c < generations.cols; ++c)
            if (generations(r, c)) generations(r, c) = 1 + std::max(std::abs(r - 6), std::abs(c - 7));
    generations(excluded) = 9;
    QuadSurface input(points, source->scale());
    input.id = "rewind-input";
    input.setChannel("mask", mask);
    input.setChannel("generations", generations);

    vcr::zarr::OpenOptions options;
    options.memoryCache = std::make_shared<vcr::MemoryCache>(16 * 1024 * 1024);
    const auto volume = vcr::zarr::openPyramidLevel((dir / "volume.zarr").string(), 0, options);
    const auto resume = [&](QuadSurface& surface, const nlohmann::json& params,
                            const PointCollections& corrections = PointCollections()) {
        return std::unique_ptr<QuadSurface>(tracer(*volume.array, 1.f, {64, 64, 64}, params,
                                                  1.f, &surface, {}, {}, corrections));
    };
    const auto visibleGeneration = [](QuadSurface& surface) {
        double latest = 0;
        cv::minMaxLoc(surface.channel("generations"), nullptr, &latest, nullptr, nullptr, surface.vertexMask());
        return int(latest);
    };
    const auto shifted = [](const QuadSurface& surface, const cv::Point& cell) {
        const auto offset = surface.meta.at("grid_offset").get<std::vector<int>>();
        return cell + cv::Point(offset[0], offset[1]);
    };
    const auto checkExclusion = [&](QuadSurface& surface, const cv::Point& cell) {
        REQUIRE(cv::Rect(cv::Point{}, surface.rawPoints().size()).contains(cell));
        CHECK(surface.vertexMask()(cell) == 0);
        CHECK(surface.channel("growth_exclusions").at<uint8_t>(cell) == 255);
        CHECK(surface.pointsForStorage()(cell) == hiddenXYZ);
        CHECK(surface.channel("generations").at<uint16_t>(cell) == 9);
    };

    nlohmann::json params{{"generations", 5}, {"rewind_gen", 3}, {"resume_opt", "skip"},
                          {"thread_limit", 1}, {"min_area_cm", 0}};
    auto rewound = resume(input, params);
    REQUIRE(rewound);
    REQUIRE(visibleGeneration(*rewound) == 4);
    const auto hiddenCell = shifted(*rewound, excluded);
    checkExclusion(*rewound, hiddenCell);
    const int before = rewound->countValidPoints();
    rewound->meta["max_gen"] = 50;
    rewound->save(dir / "rewound");

    params.erase("rewind_gen");
    params["generations"] = 6;
    PointCollections corrections;
    corrections.addCollection("away from the excluded vertex");
    for (const auto cell : {cv::Point(7, 6), cv::Point(8, 6), cv::Point(7, 7), cv::Point(8, 7)})
        corrections.addPoint("away from the excluded vertex", points(cell));
    const PointCollections noCorrections;
    for (const bool correct : {false, true}) {
        auto reopened = correct ? load_quad_from_tifxyz(dir / "rewound", SURF_LOAD_IGNORE_MASK)
                                : load_quad_from_tifxyz(dir / "rewound");
        auto result = resume(*reopened, params, correct ? corrections : noCorrections);
        REQUIRE(result);
        CHECK(visibleGeneration(*result) == 5);
        CHECK(result->countValidPoints() > before);
        checkExclusion(*result, shifted(*result, hiddenCell));
    }
    params["generations"] = 12;
    for (const int steps : {0, 3}) {
        params["grow_steps"] = steps;
        auto reopened = load_quad_from_tifxyz(dir / "rewound");
        auto result = resume(*reopened, params);
        REQUIRE(result);
        CHECK(visibleGeneration(*result) == 4 + steps);
        if (steps == 0) CHECK(result->countValidPoints() == before);
        checkExclusion(*result, shifted(*result, hiddenCell));
    }
    std::error_code ignored;
    fs::remove_all(dir, ignored);
}

TEST_CASE("A growth_scale round trip keeps the grid registration of a plane patch")
{
    // R1-1: the factor-2 working grid keeps source vertex 2k as coarse vertex k
    // (sample_growth_grid), so the up-sampling back to the output grid must map
    // output cell c to coarse position c / factor, not (c + .5) / factor - .5.
    const fs::path dir = fs::temp_directory_path() / ("vc-grow-roundtrip-" + util::newUuid());
    writeSheets(dir, {64});
    const cv::Size size(31, 31);
    cv::Mat_<cv::Vec3f> points(size, cv::Vec3f(-1, -1, -1));
    cv::Mat_<uint8_t> mask(size, uint8_t(0));
    cv::Mat_<uint16_t> generations(size, uint16_t(0));
    for (int r = 2; r < size.height - 2; ++r)
        for (int c = 2; c < size.width - 2; ++c) {
            points(r, c) = {float(20 + 4 * c), float(20 + 4 * r), 64.f};
            mask(r, c) = 255;
            generations(r, c) = 1;
        }
    {
        QuadSurface plane(points, {0.25f, 0.25f});
        plane.setChannel("mask", mask);
        plane.setChannel("generations", generations);
        plane.save(dir / "plane", true);
    }
    auto source = load_quad_from_tifxyz(dir / "plane");
    vcr::zarr::OpenOptions openOptions;
    openOptions.memoryCache = std::make_shared<vcr::MemoryCache>(16 * 1024 * 1024);
    auto volume = vcr::zarr::openPyramidLevel((dir / "volume.zarr").string(), 0, openOptions);
    // growth_scale is a level: 1 means factor 2.
    const nlohmann::json params{{"generations", 1}, {"growth_scale", 1}, {"resume_opt", "skip"},
                                {"disable_grid_expansion", true}, {"thread_limit", 1}, {"min_area_cm", 0}};
    std::unique_ptr<QuadSurface> out(tracer(*volume.array, 1.f, {64, 64, 64}, params, 1.f, source.get()));
    REQUIRE(out);
    const auto offset = out->meta.at("grid_offset").get<std::vector<int>>();
    const auto& result = *std::as_const(*out).rawPointsPtr();
    double worst = 0.0;
    double first_error = 0.0;
    int compared = 0;
    for (int r = 0; r < result.rows; ++r)
        for (int c = 0; c < result.cols; ++c) {
            const int ir = r - offset[1];
            const int ic = c - offset[0];
            // away from the border, where the interpolation meets invalid vertices
            if (ir < 5 || ic < 5 || ir >= size.height - 5 || ic >= size.width - 5) continue;
            if (!vc::geometry::validSurfacePoint(result(r, c))) continue;
            const double ex = 20 + 4 * ic;
            const double ey = 20 + 4 * ir;
            const double err = std::max(std::abs(result(r, c)[0] - ex), std::abs(result(r, c)[1] - ey));
            if (compared == 0) first_error = err;
            worst = std::max(worst, err);
            ++compared;
        }
    MESSAGE("compared " << compared << " vertices, first error " << first_error
            << " voxels, worst error " << worst << " voxels, grid_offset " << offset[0] << "," << offset[1]);
    REQUIRE(compared > 100);
    CHECK(worst < 0.01);
    int lost = 0;
    for (int r = 0; r < size.height; ++r)
        for (int c = 0; c < size.width; ++c)
            if (mask(r, c) && !vc::geometry::validSurfacePoint(result(r + offset[1], c + offset[0]))) ++lost;
    CHECK(lost == 0);
    std::error_code ignored;
    fs::remove_all(dir, ignored);
}

TEST_CASE("A growth_scale round trip on a committed real segment, slide against its own vertices")
{
    // R1-1 real data row: the committed PHerc 0172 fixture (129x129, scale 1/128) is the coarse input.
    // The reference is the segment's own vertices. VC_R1_1_FIXTURE names the segment folder,
    // VC_R1_1_OUT the folder that receives one slide file per factor.
    const char* fixtureEnv = std::getenv("VC_R1_1_FIXTURE");
    const char* outEnv = std::getenv("VC_R1_1_OUT");
    if (!fixtureEnv || !outEnv) { MESSAGE("VC_R1_1_FIXTURE and VC_R1_1_OUT are not set, skipped"); return; }
    for (const int level : {1, 2}) {
        const int factor = 1 << level;
        const fs::path dir = fs::temp_directory_path() / ("vc-grow-real-" + util::newUuid());
        fs::create_directories(dir);
        const std::filesystem::path volumeRoot = dir / "volume.zarr";
        // sparse level 0 big enough for the segment coordinates (up to about 8000 x 5000 x 5600); only the seed sheet is written
        const vcr::zarr::CreateOptions big{.shape = {8192, 8192, 8192}, .chunks = {64, 64, 64}, .compressor = "", .overwrite = true};
        vcr::zarr::Writer::create(volumeRoot / "0", big);
        std::ofstream(volumeRoot / "meta.json") << nlohmann::json{{"type", "vol"}, {"uuid", "test-volume"}, {"name", "test-volume"}, {"format", "zarr"}, {"width", 8192}, {"height", 8192}, {"slices", 8192}, {"voxelsize", 1.0}}.dump();
        {
            std::vector<uint8_t> sheet(128 * 128 * 128, 0);
            for (int z = 60; z <= 68; ++z)
                std::fill_n(sheet.begin() + size_t(z) * 128 * 128, 128 * 128, uint8_t(255 - 20 * std::abs(z - 64)));
            vcr::zarr::Writer::open(volumeRoot / "0").writeRegion({0, 0, 0}, {128, 128, 128}, sheet.data());
        }
        QuadSurface fixture{fs::path(fixtureEnv)};
        fixture.ensureLoaded();
        const cv::Mat_<cv::Vec3f> original = fixture.rawPoints().clone();
        const cv::Vec2f scale = fixture.scale();
        cv::Mat_<uint8_t> mask(original.size(), uint8_t(0));
        cv::Mat_<uint16_t> generations(original.size(), uint16_t(0));
        int validSource = 0;
        for (int r = 0; r < original.rows; ++r)
            for (int c = 0; c < original.cols; ++c)
                if (vc::geometry::validSurfacePoint(original(r, c))) { mask(r, c) = 255; generations(r, c) = 1; ++validSource; }
        {
            QuadSurface copy(original, scale);
            copy.setChannel("mask", mask);
            copy.setChannel("generations", generations);
            copy.save(dir / "real", true);
        }
        auto source = load_quad_from_tifxyz(dir / "real");
        vcr::zarr::OpenOptions openOptions;
        openOptions.memoryCache = std::make_shared<vcr::MemoryCache>(16 * 1024 * 1024);
        auto volume = vcr::zarr::openPyramidLevel(volumeRoot.string(), 0, openOptions);
        const nlohmann::json params{{"generations", 1}, {"growth_scale", level}, {"resume_opt", "skip"},
                                    {"disable_grid_expansion", true}, {"thread_limit", 1}, {"min_area_cm", 0}};
        std::unique_ptr<QuadSurface> out(tracer(*volume.array, 1.f, {64, 64, 64}, params, 1.f, source.get()));
        REQUIRE(out);
        const auto offset = out->meta.at("grid_offset").get<std::vector<int>>();
        const auto& result = *std::as_const(*out).rawPointsPtr();
        // mean adjacent vertex spacing in voxels (the model's voxels per cell)
        double spacingSum = 0.0; int spacingN = 0;
        for (int r = 0; r < original.rows; ++r)
            for (int c = 0; c < original.cols; ++c) {
                if (!vc::geometry::validSurfacePoint(original(r, c))) continue;
                if (c + 1 < original.cols && vc::geometry::validSurfacePoint(original(r, c + 1))) { spacingSum += cv::norm(original(r, c + 1) - original(r, c)); ++spacingN; }
                if (r + 1 < original.rows && vc::geometry::validSurfacePoint(original(r + 1, c))) { spacingSum += cv::norm(original(r + 1, c) - original(r, c)); ++spacingN; }
            }
        std::ofstream slides(fs::path(outEnv) / ("slides-f" + std::to_string(factor) + ".txt"));
        slides << "# validSource " << validSource << " rows " << original.rows << " cols " << original.cols
               << " scale " << scale[0] << " spacing " << (spacingSum / std::max(1, spacingN))
               << " out_rows " << result.rows << " out_cols " << result.cols << " grid_offset " << offset[0] << "," << offset[1] << "\n";
        double anchorWorst = 0.0; int anchors = 0, compared = 0;
        for (int r = 0; r < original.rows; ++r)
            for (int c = 0; c < original.cols; ++c) {
                if (!vc::geometry::validSurfacePoint(original(r, c))) continue;
                const int orow = r + offset[1], ocol = c + offset[0];
                if (orow < 0 || ocol < 0 || orow >= result.rows || ocol >= result.cols) continue;
                if (!vc::geometry::validSurfacePoint(result(orow, ocol))) continue;
                const double d = cv::norm(result(orow, ocol) - original(r, c));
                const int anchor = (r % factor == 0 && c % factor == 0) ? 1 : 0;
                slides << r << " " << c << " " << anchor << " " << d << "\n";
                ++compared;
                if (anchor) { anchorWorst = std::max(anchorWorst, d); ++anchors; }
            }
        MESSAGE("factor " << factor << " valid source " << validSource << " compared " << compared << " anchors " << anchors
                << " worst anchor slide " << anchorWorst << " voxels, grid_offset " << offset[0] << "," << offset[1]);
        REQUIRE(anchors > 100);
        CHECK(anchorWorst < 1.0);
        std::error_code ignored;
        fs::remove_all(dir, ignored);
    }
}
