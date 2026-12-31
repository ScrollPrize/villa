#include <vc_object_store/objects/ObjectStoreSession.hpp>
// Command-line tools in store mode produce what their tifxyz mode produces for
// the same surface. Each tool's binary comes from VC_<TOOL>_BIN.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <vc_object_store/objects/StoreReader.hpp>
#include <doctest/doctest.h>

#include <vc_reader/zarr.hpp>
#include <vc_reader/zarr_write.hpp>
#include "vc/core/types/Volume.hpp"
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include "vc/core/util/QuadSurface.hpp"
#include "vc/core/util/StoreSurfaces.hpp"
#include <vc_object_store/Uuid.hpp>

#include <opencv2/core.hpp>
#include "vc/core/util/ImageMat.hpp"

#include <cmath>
#include <cstdlib>
#include <regex>
#include <tuple>
#include <algorithm>
#include <sstream>

namespace fs = std::filesystem;
using namespace vc::objects;

namespace {
std::string readFile(const fs::path& path)
{
    std::stringstream text;
    text << std::ifstream(path, std::ios::binary).rdbuf();
    return text.str();
}

std::string run(const std::string& command, const fs::path& log)
{
    const int status = std::system((command + " > \"" + log.string() + "\" 2>&1").c_str());
    const auto output = readFile(log);
    if (status != 0) MESSAGE(command << "\n" << output);
    REQUIRE(status == 0);
    return output;
}

std::string tool(const char* variable)
{
    const char* path = std::getenv(variable);
    REQUIRE(path);
    return std::string("\"") + path + "\"";
}

// A 128x192x192 uint8 volume with a deterministic ramp, covering the fixture surface.
void writeRampVolume(const fs::path& path)
{
    const std::filesystem::path volumeRoot = path;
    const vcr::zarr::CreateOptions levelZero{.shape = {128, 192, 192}, .chunks = {64, 64, 64}, .compressor = "", .overwrite = true};
    vcr::zarr::Writer::create(volumeRoot / "0", levelZero);
    std::vector<uint8_t> ramp(128 * 192 * 192);
    for (size_t z = 0; z < 128; ++z)
        for (size_t y = 0; y < 192; ++y)
            for (size_t x = 0; x < 192; ++x) ramp[(z * 192 + y) * 192 + x] = uint8_t((x + 2 * y + 3 * z) % 251);
    vcr::zarr::Writer::open(path / "0").writeRegion({0, 0, 0}, {128, 192, 192}, ramp.data());
}

// A store holding one curved surface, and the same surface as a tifxyz directory.
struct Fixture {
    fs::path dir = fs::temp_directory_path() / ("vc-tool-store-" + util::newUuid());
    fs::path store = dir / "objects.vcobj";
    fs::path tifxyz = dir / "surface.tifxyz";
    std::string uuid = util::newUuid();
    Fixture() {
        fs::create_directories(dir);
        cv::Mat_<cv::Vec3f> points(12, 16);
        for (int r = 0; r < points.rows; ++r)
            for (int c = 0; c < points.cols; ++c)
                points(r, c) = {100.f + 4.f * c, 120.f + 4.f * r, 80.f + 0.05f * float((c - 8) * (c - 8))};
        points(0, 0) = {-1.f, -1.f, -1.f};
        QuadSurface surface(points, {0.25f, 0.25f});
        surface.save(tifxyz, true);
        OpenOptions options; options.author = "tool-store-test";
        auto db = ObjectStore::create(store, options);
        auto txn = db.write();
        ObjectRecord record; record.uuid = uuid; record.kind = "surface"; record.name = "surface";
        record.meta = R"({"coordinates":{"volume_uuid":"vol","scale_factor":1}})";
        db.upsertObject(txn, record);
        db.putGeometry(txn, uuid, quad_surface_geometry(surface));
        txn.commit();
    }
    ~Fixture() { std::error_code ignored; if (!std::getenv("VC_KEEP_FIXTURE")) fs::remove_all(dir, ignored); }
    std::string storeArgs() const { return "--store \"" + store.string() + "\" --surface " + uuid; }
};
}

// An artifact of the surface's current version, read back as a local file.
fs::path artifactCopy(const Fixture& f, const std::string& name)
{
    ObjectStoreSession session;
    OpenOptions options; options.readOnly = true;
    const auto attachment = session.attach(f.store, options);
    const auto file = session.artifactFile(attachment, f.uuid, name, f.dir / "artifact-cache");
    REQUIRE(file.has_value());
    return *file;
}

TEST_CASE("vc_tifxyz2obj publishes the OBJ as an artifact of the surface version it read")
{
    Fixture f;
    const auto bin = tool("VC_TIFXYZ2OBJ_BIN");
    run(bin + " \"" + f.tifxyz.string() + "\" \"" + (f.dir / "file.obj").string() + "\" --normalize-uv", f.dir / "file.log");
    const auto output = run(bin + " " + f.storeArgs() + " --name mesh.obj --normalize-uv", f.dir / "store.log");
    CHECK(output.find("obj: mesh.obj") != std::string::npos);
    CHECK(output.find("artifact_version: 2") != std::string::npos);
    CHECK(readFile(artifactCopy(f, "mesh.obj")) == readFile(f.dir / "file.obj"));
}

TEST_CASE("vc_tifxyz2obj --store --inpaint-koiter preserves growth_exclusions")
{
    Fixture f;
    cv::Mat_<cv::Vec3f> points(45, 45);
    cv::Mat1b mask(45, 45, uchar(255));
    cv::Mat1b exclusions(45, 45, uchar(0));
    constexpr float kRadius = 30.f;
    for (int r = 0; r < points.rows; ++r) {
        for (int c = 0; c < points.cols; ++c) {
            const float theta = 2.f * float(c - 22) / kRadius;
            points(r, c) = {100.f + kRadius * std::sin(theta),
                            100.f + 2.f * r,
                            100.f + kRadius * (1.f - std::cos(theta))};
        }
    }
    for (int r = 23; r <= 25; ++r)
        for (int c = 31; c <= 33; ++c)
            points(r, c) = {-1.f, -1.f, -1.f};
    points(10, 10) = {-1.f, -1.f, -1.f};
    mask(10, 10) = 0;
    exclusions(10, 10) = 255;
    mask(34, 10) = 0;
    exclusions(34, 10) = 255;

    QuadSurface surf(points, {0.5f, 0.5f});
    surf.setChannel("mask", mask);
    surf.setChannel("growth_exclusions", exclusions);
    const fs::path tifxyz = f.dir / "excluded.tifxyz";
    surf.save(tifxyz, true);

    const std::string excl_uuid = util::newUuid();
    {
        OpenOptions options; options.author = "tool-store-test";
        auto db = ObjectStore::open(f.store, options);
        auto txn = db.write();
        ObjectRecord record;
        record.uuid = excl_uuid;
        record.kind = "surface";
        record.name = "excluded";
        record.meta = R"({"coordinates":{"volume_uuid":"vol","scale_factor":1}})";
        db.upsertObject(txn, record);
        db.putGeometry(txn, excl_uuid, quad_surface_geometry(surf));
        txn.commit();
    }

    auto artifactFor = [&](const std::string& name) {
        ObjectStoreSession session;
        OpenOptions options; options.readOnly = true;
        const auto attachment = session.attach(f.store, options);
        const auto file = session.artifactFile(attachment, excl_uuid, name, f.dir / "artifact-cache");
        REQUIRE(file.has_value());
        return *file;
    };

    const auto bin = tool("VC_TIFXYZ2OBJ_BIN");
    const std::string store_args = "--store \"" + f.store.string() + "\" --surface " + excl_uuid;

    const auto file_native_log = run(bin + " \"" + tifxyz.string() + "\" \"" + (f.dir / "native.obj").string() + "\" --inpaint-koiter", f.dir / "file-native.log");
    const auto store_native_log = run(bin + " " + store_args + " --name native.obj --inpaint-koiter", f.dir / "store-native.log");
    CHECK(readFile(artifactFor("native.obj")) == readFile(f.dir / "native.obj"));
    for (const auto& log_text : {file_native_log, store_native_log}) {
        CHECK(log_text.find("inpainted 9 invalid surface cell(s) at native resolution via Koiter (K=0)") != std::string::npos);
        CHECK(log_text.find("preserved 2 deliberately excluded surface cell(s) (growth_exclusions/mask)") != std::string::npos);
        CHECK(log_text.find("Koiter inpainting left") == std::string::npos);
    }

    const auto file_coarse_log = run(bin + " \"" + tifxyz.string() + "\" \"" + (f.dir / "coarse.obj").string() + "\" --inpaint-koiter --keep=6.25", f.dir / "file-coarse.log");
    const auto store_coarse_log = run(bin + " " + store_args + " --name coarse.obj --inpaint-koiter --keep=6.25", f.dir / "store-coarse.log");
    CHECK(readFile(artifactFor("coarse.obj")) == readFile(f.dir / "coarse.obj"));
    for (const auto& log_text : {file_coarse_log, store_coarse_log}) {
        CHECK(log_text.find("inpainted 9 invalid surface cell(s) at native resolution via Koiter (K=0)") != std::string::npos);
        CHECK(log_text.find("preserved 2 deliberately excluded surface cell(s) (growth_exclusions/mask)") != std::string::npos);
        CHECK(log_text.find("skipped 4 coarse face(s) without full-resolution support") != std::string::npos);
        CHECK(log_text.find("Koiter inpainting left") == std::string::npos);
    }

    StoreSurfaces reader(f.store, "tool-store-test");
    auto loaded = reader.load(excl_uuid, true);
    const cv::Mat loaded_excl = loaded->channel("growth_exclusions", SURF_CHANNEL_NORESIZE);
    REQUIRE(!loaded_excl.empty());
    CHECK(loaded_excl.at<uint8_t>(10, 10) == 255);
    CHECK(loaded_excl.at<uint8_t>(34, 10) == 255);
}

TEST_CASE("vc_tifxyz2obj --store --volume-uuid --inpaint-koiter preserves registered exclusions")
{
    Fixture f;
    VolumeAffine shift;
    shift(0, 3) = -100.0;
    shift(1, 3) = -100.0;
    shift(2, 3) = -100.0;

    auto makePlane = []() {
        cv::Mat_<cv::Vec3f> points(45, 45);
        for (int r = 0; r < points.rows; ++r)
            for (int c = 0; c < points.cols; ++c)
                points(r, c) = {200.f + 2.f * c, 200.f + 2.f * r, 200.f};
        return points;
    };

    auto putSurface = [&](QuadSurface& surface, const std::string& name) {
        const std::string uuid = util::newUuid();
        OpenOptions options; options.author = "tool-store-test";
        auto db = ObjectStore::open(f.store, options);
        auto txn = db.write();
        ObjectRecord record;
        record.uuid = uuid;
        record.kind = "surface";
        record.name = name;
        record.meta = R"({"coordinates":{"volume_uuid":"vol","scale_factor":1}})";
        db.upsertObject(txn, record);
        db.putGeometry(txn, uuid, quad_surface_geometry(surface));
        txn.commit();
        return uuid;
    };

    {
        OpenOptions options; options.author = "tool-store-test";
        auto db = ObjectStore::open(f.store, options);
        auto txn = db.write();
        db.registerVolumeTransform(txn, "vol", "shifted", shift, "test translation");
        txn.commit();
    }

    auto countFaces = [](const fs::path& obj) {
        std::ifstream in(obj);
        int faces = 0;
        for (std::string line; std::getline(in, line);)
            if (line.rfind("f ", 0) == 0) ++faces;
        return faces;
    };

    auto artifactFor = [&](const std::string& uuid, const std::string& name) {
        ObjectStoreSession session;
        OpenOptions options; options.readOnly = true;
        const auto attachment = session.attach(f.store, options);
        const auto file = session.artifactFile(attachment, uuid, name, f.dir / "artifact-cache");
        REQUIRE(file.has_value());
        return *file;
    };

    const auto bin = tool("VC_TIFXYZ2OBJ_BIN");

    // Case A: masked hidden XYZ colliding with (-1, -1, -1) after translation, no growth_exclusions marker.
    {
        cv::Mat_<cv::Vec3f> points = makePlane();
        for (int r = 23; r <= 25; ++r)
            for (int c = 31; c <= 33; ++c)
                points(r, c) = {-1.f, -1.f, -1.f};
        points(10, 10) = {99.f, 99.f, 99.f};
        cv::Mat1b mask(45, 45, uchar(255));
        mask(10, 10) = 0;
        QuadSurface surf(points, {0.5f, 0.5f});
        surf.setChannel("mask", mask);
        const std::string uuid = putSurface(surf, "sentinel_collision");
        const std::string args = "--store \"" + f.store.string() + "\" --surface " + uuid + " --volume-uuid=shifted";

        const auto native_log = run(bin + " " + args + " --name a_native.obj --inpaint-koiter", f.dir / "a-native.log");
        CHECK(countFaces(artifactFor(uuid, "a_native.obj")) == 2 * (44 * 44 - 4));
        CHECK(native_log.find("inpainted 9 invalid surface cell(s) at native resolution via Koiter (K=0)") != std::string::npos);
        CHECK(native_log.find("preserved 1 deliberately excluded surface cell(s) (growth_exclusions/mask)") != std::string::npos);
        CHECK(native_log.find("Koiter inpainting left") == std::string::npos);

        const auto coarse_log = run(bin + " " + args + " --name a_coarse.obj --inpaint-koiter --keep=6.25", f.dir / "a-coarse.log");
        CHECK(countFaces(artifactFor(uuid, "a_coarse.obj")) == 2 * (11 * 11 - 1));
        CHECK(coarse_log.find("inpainted 9 invalid surface cell(s) at native resolution via Koiter (K=0)") != std::string::npos);
        CHECK(coarse_log.find("preserved 1 deliberately excluded surface cell(s) (growth_exclusions/mask)") != std::string::npos);
        CHECK(coarse_log.find("skipped 2 coarse face(s) without full-resolution support") != std::string::npos);
        CHECK(coarse_log.find("Koiter inpainting left") == std::string::npos);
    }

    // Case B: marker-only growth_exclusions with valid stored XYZ and no saved mask.
    {
        cv::Mat_<cv::Vec3f> points = makePlane();
        for (int r = 23; r <= 25; ++r)
            for (int c = 31; c <= 33; ++c)
                points(r, c) = {-1.f, -1.f, -1.f};
        cv::Mat1b exclusions(45, 45, uchar(0));
        exclusions(10, 10) = 255;
        QuadSurface surf(points, {0.5f, 0.5f});
        surf.setChannel("growth_exclusions", exclusions);
        const std::string uuid = putSurface(surf, "marker_only");
        const std::string args = "--store \"" + f.store.string() + "\" --surface " + uuid + " --volume-uuid=shifted";

        const auto native_log = run(bin + " " + args + " --name b_native.obj --inpaint-koiter", f.dir / "b-native.log");
        CHECK(countFaces(artifactFor(uuid, "b_native.obj")) == 2 * (44 * 44 - 4));
        CHECK(native_log.find("inpainted 9 invalid surface cell(s) at native resolution via Koiter (K=0)") != std::string::npos);
        CHECK(native_log.find("preserved 1 deliberately excluded surface cell(s) (growth_exclusions/mask)") != std::string::npos);
        CHECK(native_log.find("Koiter inpainting left") == std::string::npos);

        const auto coarse_log = run(bin + " " + args + " --name b_coarse.obj --inpaint-koiter --keep=6.25", f.dir / "b-coarse.log");
        CHECK(countFaces(artifactFor(uuid, "b_coarse.obj")) == 2 * (11 * 11 - 1));
        CHECK(coarse_log.find("inpainted 9 invalid surface cell(s) at native resolution via Koiter (K=0)") != std::string::npos);
        CHECK(coarse_log.find("preserved 1 deliberately excluded surface cell(s) (growth_exclusions/mask)") != std::string::npos);
        CHECK(coarse_log.find("skipped 2 coarse face(s) without full-resolution support") != std::string::npos);
        CHECK(coarse_log.find("Koiter inpainting left") == std::string::npos);
    }

    // Case C: explicit saved reactivation overrides stale growth_exclusions under --volume-uuid.
    {
        cv::Mat_<cv::Vec3f> points = makePlane();
        points(24, 32) = {-1.f, -1.f, -1.f};
        cv::Mat1b mask(45, 45, uchar(255));
        mask(34, 10) = 0;
        cv::Mat1b exclusions(45, 45, uchar(0));
        exclusions(10, 10) = 255; // stale on valid reactivated vertex
        exclusions(24, 32) = 255; // stale on absent-XYZ reactivated vertex
        exclusions(34, 10) = 255; // still excluded
        QuadSurface surf(points, {0.5f, 0.5f});
        surf.setChannel("mask", mask);
        surf.setChannel("growth_exclusions", exclusions);
        const std::string uuid = putSurface(surf, "reactivated");
        const std::string args = "--store \"" + f.store.string() + "\" --surface " + uuid + " --volume-uuid=shifted";

        const auto native_log = run(bin + " " + args + " --name c_native.obj --inpaint-koiter", f.dir / "c-native.log");
        CHECK(countFaces(artifactFor(uuid, "c_native.obj")) == 2 * (44 * 44 - 4));
        CHECK(native_log.find("inpainted 1 invalid surface cell(s) at native resolution via Koiter (K=0)") != std::string::npos);
        CHECK(native_log.find("preserved 1 deliberately excluded surface cell(s) (growth_exclusions/mask)") != std::string::npos);
        CHECK(native_log.find("Koiter inpainting left") == std::string::npos);
    }
}

TEST_CASE("vc_tifxyz2obj with --volume-uuid exports through the store's view of the surface")
{
    Fixture f;
    // "half" is "vol" at half resolution: the export is in its voxels.
    {
        OpenOptions options; options.author = "tool-store-test";
        auto db = ObjectStore::open(f.store, options);
        auto txn = db.write();
        db.registerVolumeTransform(txn, "vol", "half", VolumeAffine::scale(0.5), "test");
        txn.commit();
    }
    const auto bin = tool("VC_TIFXYZ2OBJ_BIN");
    run(bin + " " + f.storeArgs() + " --name full.obj", f.dir / "full.log");
    run(bin + " " + f.storeArgs() + " --name half.obj --volume-uuid=half", f.dir / "half.log");
    auto firstVertex = [](const fs::path& obj) {
        std::ifstream in(obj);
        for (std::string line; std::getline(in, line);)
            if (line.rfind("v ", 0) == 0) {
                std::istringstream fields(line.substr(2));
                cv::Vec3d v;
                fields >> v[0] >> v[1] >> v[2];
                return v;
            }
        return cv::Vec3d(-1, -1, -1);
    };
    const auto full = firstVertex(artifactCopy(f, "full.obj")), half = firstVertex(artifactCopy(f, "half.obj"));
    for (int i = 0; i < 3; ++i) CHECK(half[i] == doctest::Approx(full[i] / 2));
}

TEST_CASE("vc_render_tifxyz renders a stored surface like its tifxyz")
{
    Fixture f;
    writeRampVolume(f.dir / "volume.zarr");
    const auto bin = tool("VC_RENDER_TIFXYZ_BIN") + " --volume \"" + (f.dir / "volume.zarr").string() +
        "\" --scale 1 --group-idx 0 --num-slices 3";
    run(bin + " --segmentation \"" + f.tifxyz.string() + "\" --tif-output \"" + (f.dir / "file").string() + "\"", f.dir / "file.log");
    run(bin + " " + f.storeArgs() + " --tif-output \"" + (f.dir / "store").string() + "\"", f.dir / "store.log");
    std::vector<fs::path> files;
    for (const auto& entry : fs::recursive_directory_iterator(f.dir / "file"))
        if (entry.is_regular_file()) files.push_back(fs::relative(entry.path(), f.dir / "file"));
    REQUIRE_FALSE(files.empty());
    for (const auto& file : files) CHECK(readFile(f.dir / "store" / file) == readFile(f.dir / "file" / file));
}

TEST_CASE("vc_render_tifxyz reads a stored surface through a registered volume like --affine on its tifxyz")
{
    Fixture f;
    writeRampVolume(f.dir / "volume.zarr");
    // An 8 degree turn about z with a shift, from "vol" to the rendered volume.
    VolumeAffine registration;
    const double c = std::cos(8 * M_PI / 180), s = std::sin(8 * M_PI / 180);
    registration(0, 0) = c; registration(0, 1) = -s; registration(1, 0) = s; registration(1, 1) = c;
    registration(0, 3) = 12.5; registration(1, 3) = -9.25; registration(2, 3) = 3;
    {
        OpenOptions options; options.author = "tool-store-test";
        auto db = ObjectStore::open(f.store, options);
        const auto uuid = util::newUuid();
        auto txn = db.write({{uuid, std::nullopt}});
        db.registerVolumeTransform(txn, "vol", "rendered", registration, "test registration", uuid);
        txn.commit();
    }
    std::ofstream(f.dir / "transform.json") << nlohmann::json{{"transformation_matrix", registration.json()}}.dump();
    const auto bin = tool("VC_RENDER_TIFXYZ_BIN") + " --volume \"" + (f.dir / "volume.zarr").string() +
        "\" --scale 1 --group-idx 0 --num-slices 5";
    run(bin + " --segmentation \"" + f.tifxyz.string() + "\" --affine \"" + (f.dir / "transform.json").string() +
        "\" --tif-output \"" + (f.dir / "file").string() + "\"", f.dir / "file.log");
    run(bin + " " + f.storeArgs() + " --volume-uuid rendered --tif-output \"" + (f.dir / "store").string() + "\"", f.dir / "store.log");
    // The view maps the grid before sampling and derives normals from it; the
    // file mode maps sampled points and normals. Both are the same affine
    // image of the surface, up to rounding.
    size_t files = 0, pixels = 0, differing = 0;
    double worst = 0;
    for (const auto& entry : fs::directory_iterator(f.dir / "file")) {
        const auto file = vc::core::util::imageMat(vcr::sources::readImagePage(std::filesystem::path(entry.path()).string(), 0));
        const auto store = vc::core::util::imageMat(vcr::sources::readImagePage(std::filesystem::path(f.dir / "store" / entry.path().filename()).string(), 0));
        REQUIRE(file.size() == store.size());
        cv::Mat diff;
        cv::absdiff(file, store, diff);
        double max = 0;
        cv::minMaxLoc(diff, nullptr, &max);
        worst = std::max(worst, max);
        differing += size_t(cv::countNonZero(diff));
        pixels += diff.total();
        ++files;
    }
    CHECK(files == 5);
    CHECK(worst <= 1);
    CHECK(differing * 100 <= pixels);

    // The registration is the store's: render refuses a second one on top.
    const auto refused = std::system((bin + " " + f.storeArgs() + " --volume-uuid rendered --affine \"" +
        (f.dir / "transform.json").string() + "\" --tif-output \"" + (f.dir / "both").string() + "\" > \"" +
        (f.dir / "both.log").string() + "\" 2>&1").c_str());
    CHECK(refused != 0);
}

TEST_CASE("vc_render_tifxyz checks a surface's scale in its own frame under a nonuniform registration")
{
    Fixture f;
    writeRampVolume(f.dir / "volume.zarr");
    // The documented registration (vc_object_store/docs/transforms.md): doubles X and shears it by Y. It changes the
    // vertex spacing in target voxels, but the stored scale still describes the surface's own grid.
    VolumeAffine registration;
    registration(0, 0) = 2; registration(0, 1) = 0.5; registration(0, 3) = 10; registration(2, 3) = -4;
    // The same grid with a stored scale that disagrees with its spacing (one vertex every 8 voxels, really 4).
    const auto wrong = util::newUuid();
    {
        OpenOptions options; options.author = "tool-store-test";
        auto db = ObjectStore::open(f.store, options);
        const auto uuid = util::newUuid();
        auto txn = db.write({{uuid, std::nullopt}, {wrong, std::nullopt}});
        db.registerVolumeTransform(txn, "vol", "rendered", registration, "documented registration", uuid);
        const auto files = load_quad_from_tifxyz(f.tifxyz);
        QuadSurface mismatched(*files->rawPointsPtr(), {0.125f, 0.125f});
        ObjectRecord record; record.uuid = wrong; record.kind = "surface"; record.name = "mismatched";
        record.meta = R"({"coordinates":{"volume_uuid":"vol","scale_factor":1}})";
        db.upsertObject(txn, record);
        db.putGeometry(txn, wrong, quad_surface_geometry(mismatched));
        txn.commit();
    }
    const auto bin = tool("VC_RENDER_TIFXYZ_BIN") + " --volume \"" + (f.dir / "volume.zarr").string() +
        "\" --scale 1 --group-idx 0 --num-slices 3 --store \"" + f.store.string() + "\" --volume-uuid rendered --strict-scale";
    const auto output = run(bin + " --surface " + f.uuid + " --tif-output \"" + (f.dir / "strict").string() + "\"", f.dir / "strict.log");
    CHECK(output.find("surface scale") == std::string::npos);
    CHECK(fs::exists(f.dir / "strict"));

    const auto status = std::system((bin + " --surface " + wrong + " --tif-output \"" + (f.dir / "wrong").string() +
        "\" > \"" + (f.dir / "wrong.log").string() + "\" 2>&1").c_str());
    const auto log = readFile(f.dir / "wrong.log");
    CHECK(status != 0);
    CHECK(log.find("surface scale 0.125") != std::string::npos);
    CHECK(log.find("Not rendering") != std::string::npos);
}

TEST_CASE("vc_render_tifxyz --strict-scale writes nothing for a mismatched or unmeasured gappy surface")
{
    Fixture f;
    writeRampVolume(f.dir / "volume.zarr");
    // Two copies of a 24 x 32 grid, vertices 4 voxels apart along columns and 6 along rows, scale 0.25 (4) on both.
    // "shifted": only rows 2-3 of every four and not every fourth column are valid, so row pairs exist only from
    // rows = 2 mod 4 and rows are +50 % off the scale. "unmeasured": only even rows are valid, so no vertex has a
    // valid neighbour along rows and that axis has no spacing at all.
    const auto write = [&](const fs::path& path, auto valid) {
        cv::Mat_<cv::Vec3f> points(24, 32, cv::Vec3f(-1.f, -1.f, -1.f));
        for (int r = 0; r < points.rows; ++r)
            for (int c = 0; c < points.cols; ++c)
                if (valid(r, c)) points(r, c) = {40.f + 4.f * c, 30.f + 6.f * r, 64.f};
        QuadSurface(points, {0.25f, 0.25f}).save(path, true);
    };
    write(f.dir / "shifted.tifxyz", [](int r, int c) { return (r % 4 == 2 || r % 4 == 3) && c % 4 != 3; });
    write(f.dir / "unmeasured.tifxyz", [](int r, int) { return r % 2 == 0; });
    const auto bin = tool("VC_RENDER_TIFXYZ_BIN") + " --volume \"" + (f.dir / "volume.zarr").string() + "\" --scale 1 --group-idx 0 --num-slices 1";
    const auto strict = [&](const std::string& name) {
        const auto out = f.dir / (name + ".zarr");
        const auto status = std::system((bin + " --strict-scale --segmentation \"" + (f.dir / (name + ".tifxyz")).string() +
            "\" --zarr-output \"" + out.string() + "\" > \"" + (f.dir / (name + ".log")).string() + "\" 2>&1").c_str());
        CHECK(status != 0);
        CHECK_FALSE(fs::exists(out));
        return readFile(f.dir / (name + ".log"));
    };
    const auto shifted = strict("shifted");
    CHECK(shifted.find("along rows") != std::string::npos);
    CHECK(shifted.find("Not rendering") != std::string::npos);
    const auto unmeasured = strict("unmeasured");
    CHECK(unmeasured.find("rows axis unmeasured") != std::string::npos);
    CHECK(unmeasured.find("Not rendering") != std::string::npos);
    // Without --strict-scale the unmeasured surface still renders, as before.
    run(bin + " --segmentation \"" + (f.dir / "unmeasured.tifxyz").string() + "\" --zarr-output \"" +
        (f.dir / "lenient.zarr").string() + "\"", f.dir / "lenient.log");
    CHECK(fs::exists(f.dir / "lenient.zarr"));
}

namespace {
std::string surfaceUuid(const std::string& output)
{
    std::smatch match;
    REQUIRE(std::regex_search(output, match, std::regex("surface_uuid: ([0-9a-f-]{36})")));
    return match[1];
}
void checkSameSurface(const Fixture& f, const std::string& uuid, const fs::path& tifxyz, const std::string& tool)
{
    OpenOptions options; options.author = "tool-store-test";
    auto db = ObjectStore::open(f.store, options);
    auto txn = db.read();
    const auto stored = load_quad_from_store(vc::objects::LocalStoreReader(db, txn), uuid);
    const auto files = load_quad_from_tifxyz(tifxyz);
    REQUIRE(stored->rawPointsPtr()->size() == files->rawPointsPtr()->size());
    CHECK(cv::norm(*stored->rawPointsPtr(), *files->rawPointsPtr(), cv::NORM_INF) == 0);
    CHECK(stored->_scale == files->_scale);
    const auto meta = nlohmann::json::parse(db.objectByUuid(txn, uuid)->meta);
    CHECK(meta.at("provenance").at("tool") == tool);
    CHECK(meta.at("coordinates").at("volume_uuid") == "vol");
    CHECK(db.objectByUuid(txn, uuid)->tags == std::vector<std::string>{"imported"});
}
}

TEST_CASE("OBJ converters create stored surfaces equal to their tifxyz output")
{
    Fixture f;
    run(tool("VC_TIFXYZ2OBJ_BIN") + " \"" + f.tifxyz.string() + "\" \"" + (f.dir / "mesh.obj").string() + "\"", f.dir / "obj.log");
    const std::string mesh = "\"" + (f.dir / "mesh.obj").string() + "\"";
    const std::string storeOptions = " --store=\"" + f.store.string() + "\" --tag=imported --volume-uuid=vol";

    const auto legacy = tool("VC_OBJ2TIFXYZ_LEGACY_BIN");
    run(legacy + " " + mesh + " \"" + (f.dir / "legacy.tifxyz").string() + "\" 4", f.dir / "legacy-file.log");
    const auto legacyUuid = surfaceUuid(run(legacy + " " + mesh + storeOptions + " 4", f.dir / "legacy-store.log"));
    checkSameSurface(f, legacyUuid, f.dir / "legacy.tifxyz", "vc_obj2tifxyz_legacy");

    const auto modern = tool("VC_OBJ2TIFXYZ_BIN");
    run(modern + " " + mesh + " \"" + (f.dir / "modern.tifxyz").string() + "\" --tifxyz-source=\"" + f.tifxyz.string() + "\"", f.dir / "modern-file.log");
    const auto modernUuid = surfaceUuid(run(modern + " " + mesh + storeOptions + " --source-surface=" + f.uuid, f.dir / "modern-store.log"));
    checkSameSurface(f, modernUuid, f.dir / "modern.tifxyz", "vc_obj2tifxyz");
}

TEST_CASE("vc_objrefine refines a stored surface into a new object or in place")
{
    Fixture f;
    writeRampVolume(f.dir / "volume.zarr");
    std::ofstream(f.dir / "params.json") << R"({"refine": true, "start": -3, "stop": 3, "step": 1, "r": 1, "scale_group": "0", "reader_scale": 1})";
    const auto bin = tool("VC_OBJREFINE_BIN");
    const std::string tail = " \"" + (f.dir / "params.json").string() + "\"";
    const std::string volume = " \"" + (f.dir / "volume.zarr").string() + "\" ";
    run(bin + volume + "\"" + f.tifxyz.string() + "\" \"" + (f.dir / "refined").string() + "\"" + tail, f.dir / "file.log");
    const std::string store = bin + " " + f.storeArgs();
    const auto created = surfaceUuid(run(store + " --name refined" + volume + tail, f.dir / "store.log"));
    run(store + volume + tail, f.dir / "inplace.log");
    OpenOptions options; options.author = "tool-store-test";
    auto db = ObjectStore::open(f.store, options);
    auto txn = db.read();
    const auto files = load_quad_from_tifxyz(f.dir / "refined");
    for (const auto& uuid : {created, f.uuid}) {
        const auto stored = load_quad_from_store(vc::objects::LocalStoreReader(db, txn), uuid);
        REQUIRE(stored->rawPointsPtr()->size() == files->rawPointsPtr()->size());
        CHECK(cv::norm(*stored->rawPointsPtr(), *files->rawPointsPtr(), cv::NORM_INF) == 0);
    }
    CHECK(db.objectByUuid(txn, created)->name == "refined");
}

TEST_CASE("vc_objrefine reports a chunk it cannot read instead of aborting")
{
    Fixture f;
    writeRampVolume(f.dir / "volume.zarr");
    // A chunk under the surface that cannot be read: its file is a directory.
    const fs::path chunk = f.dir / "volume.zarr" / "0" / "1.1.1";
    REQUIRE(fs::is_regular_file(chunk));
    fs::remove(chunk);
    fs::create_directory(chunk);
    std::ofstream(f.dir / "params.json") << R"({"refine": true, "start": -3, "stop": 3, "step": 1, "r": 1, "scale_group": "0", "reader_scale": 1})";
    const auto log = f.dir / "unreadable.log";
    const std::string command = tool("VC_OBJREFINE_BIN") + " " + f.storeArgs() + " --name refined \"" +
                                (f.dir / "volume.zarr").string() + "\" \"" + (f.dir / "params.json").string() + "\"";
    const int status = std::system((command + " > \"" + log.string() + "\" 2>&1").c_str());
    const auto output = readFile(log);
    const bool reported = output.find("failed to refine stored surface") != std::string::npos;
    if (status == 0 || !reported) MESSAGE(command << "\n" << output);
    CHECK(status != 0);
    CHECK(reported);
}

TEST_CASE("vc_objrefine retains fractional intensities when computing offsets")
{
    Fixture f;
    writeRampVolume(f.dir / "volume.zarr");
    std::ofstream(f.dir / "input.obj") << "v 10 10 10.25\nvn 0 0 1\n";
    std::ofstream(f.dir / "params.json") << R"({"refine": true, "start": 0, "stop": 1,
        "step": 1, "r": 0, "low": 0, "high": 255, "border_off": 0,
        "scale_group": "0", "reader_scale": 1})";
    run(tool("VC_OBJREFINE_BIN") + " \"" + (f.dir / "volume.zarr").string() + "\" \"" +
        (f.dir / "input.obj").string() + "\" \"" + (f.dir / "output.obj").string() + "\" \"" +
        (f.dir / "params.json").string() + "\"", f.dir / "fractional.log");
    std::ifstream output(f.dir / "output.obj");
    std::string tag;
    double x, y, z;
    REQUIRE(bool(output >> tag >> x >> y >> z));
    REQUIRE(tag == "v");
    // The two ramp samples are 60.75 and 63.75. No blur with a 1x1 patch.
    const double a0 = 60.75 / 255.0, a1 = 63.75 / 255.0;
    const double expected = 10.25 + (1 - a0) * a1 / (a0 + (1 - a0) * a1 + 1e-5);
    CHECK(x == 10);
    CHECK(y == 10);
    CHECK(z == doctest::Approx(expected).epsilon(1e-5));
}

TEST_CASE("vc_grow_seg_from_segments grows a stored surface from stored sources")
{
    // The growth itself is not repeatable (unseeded rand() and OpenMP), so this
    // checks what store mode adds: stored sources in, a stored trace out.
    Fixture f;
    writeRampVolume(f.dir / "volume.zarr");
    auto plane = [](int xOffset) {
        cv::Mat_<cv::Vec3f> points(24, 24);
        for (int r = 0; r < 24; ++r)
            for (int c = 0; c < 24; ++c) points(r, c) = {60.f + 2.f * float(c + xOffset), 60.f + 2.f * float(r), 64.f};
        return QuadSurface(points, {0.5f, 0.5f});
    };
    auto a = plane(0), b = plane(12);
    const auto uuidA = util::newUuid(), uuidB = util::newUuid();
    {
        OpenOptions options; options.author = "tool-store-test";
        auto db = ObjectStore::open(f.store, options);
        auto txn = db.write();
        for (const auto& [uuid, surface] : {std::pair{uuidA, &a}, std::pair{uuidB, &b}}) {
            ObjectRecord record; record.uuid = uuid; record.kind = "surface"; record.tags = {"source"};
            db.upsertObject(txn, record);
            db.putGeometry(txn, uuid, quad_surface_geometry(*surface));
        }
        txn.commit();
    }
    std::ofstream(f.dir / "params.json") << R"({"generations": 3})";
    const auto output = run(tool("VC_GROW_SEG_FROM_SEGMENTS_BIN") + " --volume \"" + (f.dir / "volume.zarr").string() +
                            "\" --params \"" + (f.dir / "params.json").string() + "\" --store \"" + f.store.string() +
                            "\" --surface " + uuidA + " --source-tag source --tag trace", f.dir / "store.log");
    const auto uuid = surfaceUuid(output);
    OpenOptions options; options.author = "tool-store-test";
    auto db = ObjectStore::open(f.store, options);
    auto txn = db.read();
    CHECK(db.currentGeometry(txn, uuid).has_value());
    const auto object = db.objectByUuid(txn, uuid);
    CHECK(object->tags == std::vector<std::string>{"trace"});
    CHECK(nlohmann::json::parse(object->meta).at("provenance").at("sources") == nlohmann::json::array({uuidA}));
    // The tracer's debug snapshots are published as the output's artifacts, not left in a target directory.
    ObjectStoreSession session;
    OpenOptions readOnly; readOnly.readOnly = true;
    const auto files = session.artifacts(session.attach(f.store, readOnly), uuid);
    CHECK(!files.empty());
    CHECK(std::all_of(files.begin(), files.end(), [](const auto& file) { return file.name.rfind("grow_debug/", 0) == 0; }));
}

TEST_CASE("flatboi flattens a stored surface and a tifxyz directory alike")
{
    const char* flatboi = std::getenv("VC_FLATBOI_BIN");
    if (!flatboi) {
        MESSAGE("flatboi is not built; skipped");
        return;
    }
    Fixture f;
    // One thread: PaStiX's threaded solve is not bitwise repeatable.
    const std::string env = "PASTIX_NUM_THREADS=1 OMP_NUM_THREADS=1 ";
    const auto bin = env + tool("VC_FLATBOI_BIN");
    const std::string store = " " + f.storeArgs();
    const auto uuid = surfaceUuid(run(bin + store + " --tag=flat 10", f.dir / "store.log"));
    const auto coarse = surfaceUuid(run(bin + store + " --keep=50 --name coarse 10", f.dir / "keep.log"));
    run(bin + " \"" + f.tifxyz.string() + "\" --output=\"" + (f.dir / "direct").string() + "\" 10", f.dir / "direct.log");

    OpenOptions options; options.author = "tool-store-test";
    auto db = ObjectStore::open(f.store, options);
    auto txn = db.read();
    const auto stored = load_quad_from_store(vc::objects::LocalStoreReader(db, txn), uuid);
    const auto direct = load_quad_from_tifxyz(f.dir / "direct");
    REQUIRE(stored->countValidPoints() > 0);
    CHECK(cv::norm(*stored->rawPointsPtr(), *direct->rawPointsPtr(), cv::NORM_INF) == 0);
    CHECK(stored->_scale == direct->_scale);
    const auto object = db.objectByUuid(txn, uuid);
    CHECK(object->name == "surface_flatboi");
    CHECK(object->tags == std::vector<std::string>{"flat"});
    const auto meta = nlohmann::json::parse(object->meta);
    CHECK(meta.at("provenance").at("tool") == "flatboi");
    CHECK(meta.at("provenance").at("sources") == nlohmann::json::array({f.uuid}));
    CHECK(meta.at("coordinates").at("volume_uuid") == "vol");
    // Its reports are published as the new surface's artifacts.
    {
        ObjectStoreSession session;
        OpenOptions readOnly; readOnly.readOnly = true;
        const auto files = session.artifacts(session.attach(f.store, readOnly), uuid);
        CHECK(std::any_of(files.begin(), files.end(), [](const auto& file) { return file.name == "flatboi/slim_energies_flatboi.txt"; }));
    }

    // Decimated: SLIM on every other row and column, UVs lifted to the full grid.
    CHECK(load_quad_from_store(vc::objects::LocalStoreReader(db, txn), coarse)->countValidPoints() > 0);
    CHECK(db.objectByUuid(txn, coarse)->name == "coarse");
}
