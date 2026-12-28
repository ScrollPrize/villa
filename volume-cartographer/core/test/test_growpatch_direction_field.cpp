#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "src/GrowPatchDirectionLoss.hpp"
#include "vc/tracer/DirectionField.hpp"
#include "vc/tracer/Tracer.hpp"

#include <vc_reader/zarr_write.hpp>

#include <QTemporaryDir>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <memory>
#include <string>

namespace {
namespace fs = std::filesystem;
using nlohmann::json;
using vc::DirectionField;

struct DirectionVoxel {
    vcr::Index zyx;
    std::array<std::uint8_t, 3> xyz;
};

vcr::zarr::CreateOptions arrayOptions(std::uint8_t fill, const vcr::Index& shape = {4, 4, 4})
{
    vcr::zarr::CreateOptions options;
    options.shape = shape;
    options.chunks = {1, 1, 1};
    options.fillValue = fill;
    options.separator = "/";
    return options;
}

void writeDirections(const fs::path& root, int scale, std::initializer_list<DirectionVoxel> voxels,
                     std::uint8_t fill = 128, const vcr::Index& shape = {4, 4, 4})
{
    const auto options = arrayOptions(fill, shape);
    for (std::size_t axis = 0; axis < 3; ++axis) {
        const auto component = root / std::string(1, "xyz"[axis]) / std::to_string(scale);
        auto writer = vcr::zarr::Writer::create(component, options);
        for (const auto& voxel : voxels)
            writer.writeChunk(voxel.zyx, &voxel.xyz[axis], 1);
    }
}

json fieldConfig(const fs::path& root, const char* kind, int scale)
{
    return {{"zarr", root.string()}, {"dir", kind}, {"scale", scale}};
}

json parameters(const json& field)
{
    return {{"direction_fields", json::array({field})}};
}

double evaluate(const ceres::CostFunction& loss, std::initializer_list<const double*> points)
{
    double residual = -1.0;
    REQUIRE(loss.Evaluate(points.begin(), &residual, nullptr));
    return residual;
}
} // namespace

TEST_CASE("GrowPatch direction fields select the explicit scale and sample in XYZ")
{
    QTemporaryDir temp;
    REQUIRE(temp.isValid());
    const fs::path root = fs::path(temp.path().toStdString()) / "directions";
    writeDirections(root, 0, {{{1, 2, 3}, {128, 255, 128}}});
    writeDirections(root, 2, {{{1, 2, 3}, {191, 128, 254}}});

    auto config = fieldConfig(root, "horizontal", 2);
    config["weight"] = 2.5;
    const auto fields = vc::loadDirectionFields(parameters(config));
    REQUIRE(fields.size() == 1);
    CHECK(fields.front().kind == DirectionField::Kind::Horizontal);
    CHECK(fields.front().weight == 2.5);
    cv::Vec3d direction;
    double localWeight = 0.0;
    REQUIRE(fields.front().sample({13, 9, 5}, direction, localWeight));
    CHECK(direction[0] == doctest::Approx(63.0 / 127.0));
    CHECK(direction[1] == 0.0);
    CHECK(direction[2] == doctest::Approx(126.0 / 127.0));
    CHECK(localWeight == 1.0);
    CHECK_FALSE(fields.front().sample({4, 8, 12}, direction, localWeight));
    CHECK_FALSE(fields.front().sample({-4, 8, 4}, direction, localWeight));
    CHECK_FALSE(fields.front().sample({16, 8, 4}, direction, localWeight));
    CHECK_FALSE(fields.front().sample({std::numeric_limits<double>::quiet_NaN(), 8, 4},
                                      direction, localWeight));

    const auto levelZero = vc::loadDirectionFields(parameters(fieldConfig(root, "vertical", 0)));
    REQUIRE(levelZero.size() == 1);
    CHECK(levelZero.front().kind == DirectionField::Kind::Vertical);
    CHECK(levelZero.front().weight == 1.0);
    REQUIRE(levelZero.front().sample({3, 2, 1}, direction, localWeight));
    CHECK(direction[0] == 0.0);
    CHECK(direction[1] == 1.0);
    CHECK(direction[2] == 0.0);
}

TEST_CASE("GrowPatch direction and confidence follow the working CT level")
{
    QTemporaryDir temp;
    REQUIRE(temp.isValid());
    const fs::path root(temp.path().toStdString());
    writeDirections(root / "directions", 2, {{{1, 2, 3}, {255, 128, 128}},
                                             {{0, 1, 1}, {128, 128, 255}}});
    auto weights = vcr::zarr::Writer::create(root / "confidence" / "2", arrayOptions(0));
    const std::uint8_t targetWeight = 64, decoyWeight = 32;
    weights.writeChunk({1, 2, 3}, &targetWeight, 1);
    weights.writeChunk({0, 1, 1}, &decoyWeight, 1);
    auto config = fieldConfig(root / "directions", "normal", 2);
    config["weight_zarr"] = (root / "confidence").string();

    cv::Vec3d direction;
    double localWeight = 0.0;
    const auto checkSample = [&](int ctLevel, const cv::Vec3d& working, const cv::Vec3d& expected,
                                 std::uint8_t confidence) {
        const auto placement = vcr::zarr::levelPlacement(json::object(), std::to_string(ctLevel));
        const auto fields = vc::loadDirectionFields(parameters(config), placement);
        REQUIRE(fields.size() == 1);
        REQUIRE(fields.front().sample(working, direction, localWeight));
        CHECK(direction == expected);
        CHECK(localWeight == doctest::Approx(confidence / 255.0));
    };
    checkSample(0, {12, 8, 4}, {1, 0, 0}, targetWeight);
    checkSample(0, {7, 5, 2}, {0, 0, 1}, decoyWeight);
    checkSample(1, {6, 4, 2}, {1, 0, 0}, targetWeight);
    checkSample(2, {3, 2, 1}, {1, 0, 0}, targetWeight);
    checkSample(3, {1.25, 0.75, 0.25}, {1, 0, 0}, targetWeight);
}

TEST_CASE("GrowPatch samples the voxel center with finer and coarser guides")
{
    QTemporaryDir temp;
    REQUIRE(temp.isValid());
    const fs::path root(temp.path().toStdString());
    const auto guides = root / "guides", confidence = root / "confidence";
    const std::uint8_t full = 255, partial = 64;
    auto config = fieldConfig(guides, "normal", 0);
    config["weight_zarr"] = confidence.string();
    cv::Vec3d direction;
    double weight = 0.0;

    SUBCASE("level-2 CT center in a level-0 guide")
    {
        const vcr::Index shape{1027, 1411, 1411};
        const vcr::Index center{1026, 1410, 1410}, corner{1024, 1408, 1408};
        writeDirections(guides, 0, {{center, {255, 128, 128}}, {corner, {128, 255, 128}}}, 128, shape);
        auto weights = vcr::zarr::Writer::create(confidence / "0", arrayOptions(0, shape));
        weights.writeChunk(center, &full, 1);
        weights.writeChunk(corner, &partial, 1);
        const auto ct = vcr::zarr::levelPlacement(json::object(), "2");
        const auto fields = vc::loadDirectionFields(parameters(config), ct);
        REQUIRE(fields.at(0).sample({352, 352, 256}, direction, weight));
        CHECK(direction == cv::Vec3d(1, 0, 0));
        CHECK(weight == 1.0);
    }
    SUBCASE("level-2 guide covers four consecutive level-0 CT voxels")
    {
        config["scale"] = 2;
        writeDirections(guides, 2, {{{0, 0, 2}, {255, 128, 128}}, {{0, 0, 3}, {128, 255, 128}}});
        auto weights = vcr::zarr::Writer::create(confidence / "2", arrayOptions(0));
        weights.writeChunk({0, 0, 2}, &full, 1);
        weights.writeChunk({0, 0, 3}, &partial, 1);
        const auto fields = vc::loadDirectionFields(parameters(config));
        for (int x = 8; x <= 15; ++x) {
            CAPTURE(x);
            REQUIRE(fields.at(0).sample({double(x), 0, 0}, direction, weight));
            CHECK(direction == (x < 12 ? cv::Vec3d(1, 0, 0) : cv::Vec3d(0, 1, 0)));
            CHECK(weight == doctest::Approx(x < 12 ? 1.0 : partial / 255.0));
        }
        CHECK_FALSE(fields.at(0).sample({15.5, 0, 0}, direction, weight));
    }
}

TEST_CASE("GrowPatch respects per-axis OME placements of matching guide and confidence arrays")
{
    QTemporaryDir temp;
    REQUIRE(temp.isValid());
    const fs::path root(temp.path().toStdString());
    const auto guides = root / "guides", confidence = root / "confidence";
    writeDirections(guides, 1, {{{1, 2, 3}, {255, 128, 128}}});
    auto weights = vcr::zarr::Writer::create(confidence / "1", arrayOptions(0));
    const std::uint8_t partial = 64;
    weights.writeChunk({1, 2, 3}, &partial, 1);
    const auto attrs = R"({"multiscales":[{"axes":["z","y","x"],"datasets":[
      {"path":"0","coordinateTransformations":[{"type":"scale","scale":[1,1,1]}]},
      {"path":"1","coordinateTransformations":[{"type":"scale","scale":[2,3,4]},
          {"type":"translation","translation":[1,4,7]}]}]}]})";
    for (const auto& path : {guides / "x", guides / "y", guides / "z", confidence})
        REQUIRE((std::ofstream(path / ".zattrs") << attrs).good());
    auto config = fieldConfig(guides, "normal", 1);
    config["weight_zarr"] = confidence.string();
    const vcr::zarr::LevelPlacement ct{{1, 2, 3}, {1, 4, 1}};
    const auto fields = vc::loadDirectionFields(parameters(config), ct);
    cv::Vec3d direction;
    double weight = 0.0;
    REQUIRE(fields.at(0).sample({6, 3, 2}, direction, weight));
    CHECK(direction == cv::Vec3d(1, 0, 0));
    CHECK(weight == doctest::Approx(partial / 255.0));

    // Same shape, but a different confidence grid cannot share the component index.
    REQUIRE((std::ofstream(confidence / ".zattrs") << "{}").good());
    CHECK_THROWS(vc::loadDirectionFields(parameters(config), ct));

    // An existing array omitted by OME must not silently acquire identity placement.
    config.erase("weight_zarr");
    REQUIRE((std::ofstream(guides / "x" / ".zattrs")
             << R"({"multiscales":[{"datasets":[{"path":"0"}]}]})").good());
    CHECK_THROWS(vc::loadDirectionFields(parameters(config), ct));
}

TEST_CASE("GrowPatch checks declared OME grids across direction components and confidence")
{
    QTemporaryDir temp;
    REQUIRE(temp.isValid());
    const fs::path root(temp.path().toStdString());
    const auto guides = root / "guides", confidence = root / "confidence";
    writeDirections(guides, 0, {{{0, 0, 0}, {255, 128, 128}}});
    auto weights = vcr::zarr::Writer::create(confidence / "0", arrayOptions(0));
    const std::uint8_t full = 255;
    weights.writeChunk({0, 0, 0}, &full, 1);
    auto config = fieldConfig(guides, "normal", 0);
    config["weight_zarr"] = confidence.string();

    const auto writeGrid = [](const fs::path& path, const char* unit, double spacing, double origin) {
        json axes = json::array();
        for (auto name : {"z", "y", "x"})
            axes.push_back({{"name", name}, {"type", "space"}, {"unit", unit}});
        const json dataset{{"path", "0"}, {"coordinateTransformations", json::array({
            {{"type", "scale"}, {"scale", {spacing, spacing, spacing}}},
            {{"type", "translation"}, {"translation", {0, 0, origin}}}
        })}};
        const json attrs{{"multiscales", json::array({{{"axes", axes}, {"datasets", json::array({dataset})}}})}};
        REQUIRE((std::ofstream(path / ".zattrs") << attrs).good());
    };
    const double origin = 1e12;
    for (const auto& path : {guides / "x", guides / "y", guides / "z", confidence})
        writeGrid(path, "micrometer", 2.0, origin);
    // The same physical grid can be expressed in different units.
    writeGrid(confidence, "nanometer", 2000.0, origin * 1000);
    const auto fields = vc::loadDirectionFields(parameters(config));
    cv::Vec3d direction;
    double weight = 0.0;
    REQUIRE(fields.at(0).sample({0, 0, 0}, direction, weight));
    CHECK(direction == cv::Vec3d(1, 0, 0));
    CHECK(weight == 1.0);

    // Each grid's placement relative to its own first dataset is still identity.
    writeGrid(confidence, "micrometer", 2.0, origin + 2);
    CHECK_THROWS(vc::loadDirectionFields(parameters(config)));
    writeGrid(confidence, "micrometer", 3.0, origin);
    CHECK_THROWS(vc::loadDirectionFields(parameters(config)));
    writeGrid(confidence, "micrometer", 2.0, origin);
    writeGrid(guides / "y", "micrometer", 2.0, origin + 2);
    CHECK_THROWS(vc::loadDirectionFields(parameters(config)));

    // If X is implicit, the remaining declarations must still agree with each other.
    REQUIRE((std::ofstream(guides / "x" / ".zattrs") << "{}").good());
    CHECK_THROWS(vc::loadDirectionFields(parameters(config)));
    for (const auto& path : {guides / "y", guides / "z", confidence})
        writeGrid(path, "pixel", 1.0, 0.0);
    CHECK_NOTHROW(vc::loadDirectionFields(parameters(config)));
}

TEST_CASE("GrowPatch requires ZYX storage when guide axes are declared")
{
    QTemporaryDir temp;
    REQUIRE(temp.isValid());
    const fs::path root(temp.path().toStdString());
    const auto guides = root / "guides", confidence = root / "confidence";
    // Both sites have a direction. Only the confidence byte distinguishes X from Z.
    writeDirections(guides, 0, {{{1, 0, 0}, {255, 128, 128}}, {{0, 0, 1}, {255, 128, 128}}});
    auto weights = vcr::zarr::Writer::create(confidence / "0", arrayOptions(0));
    const std::uint8_t full = 255;
    weights.writeChunk({1, 0, 0}, &full, 1);
    auto config = fieldConfig(guides, "normal", 0);
    config["weight_zarr"] = confidence.string();

    const auto writeAxes = [](const fs::path& path, const json& axes) {
        json series{{"datasets", json::array({{{"path", "0"}}})}};
        if (!axes.is_null())
            series["axes"] = axes;
        REQUIRE((std::ofstream(path / ".zattrs") << json{{"multiscales", json::array({series})}}).good());
    };
    const json zyx = {"z", "y", "x"};
    for (const auto& path : {guides / "x", guides / "y", guides / "z", confidence})
        writeAxes(path, zyx);
    const auto checkSamples = [&] {
        const auto fields = vc::loadDirectionFields(parameters(config));
        cv::Vec3d direction;
        double weight = 0.0;
        CHECK(fields.at(0).sample({0, 0, 1}, direction, weight));
        CHECK_FALSE(fields.at(0).sample({1, 0, 0}, direction, weight));
    };
    checkSamples();

    writeAxes(confidence, json::array({{{"name", "x"}}, {{"name", "y"}}, {{"name", "z"}}}));
    CHECK_THROWS_AS(vc::loadDirectionFields(parameters(config)), std::invalid_argument);
    writeAxes(confidence, nullptr);
    checkSamples();
    for (const auto& path : {guides / "x", guides / "y", guides / "z"}) {
        CAPTURE(path.string());
        writeAxes(path, {"x", "y", "z"});
        CHECK_THROWS_AS(vc::loadDirectionFields(parameters(config)), std::invalid_argument);
        writeAxes(path, zyx);
    }
}

TEST_CASE("GrowPatch direction fields reject malformed opt-in settings")
{
    CHECK(vc::loadDirectionFields(json::object()).empty());
    CHECK(vc::loadDirectionFields({{"direction_weight", "unused"}}).empty());
    CHECK(vc::loadDirectionFields({{"direction_fields", json::array()}}).empty());
    CHECK_THROWS(vc::loadDirectionFields({{"direction_fields", json::object()}}));

    QTemporaryDir temp;
    REQUIRE(temp.isValid());
    const fs::path root = fs::path(temp.path().toStdString()) / "directions";
    writeDirections(root, 2, {});
    const auto valid = fieldConfig(root, "normal", 2);
    REQUIRE(vc::loadDirectionFields(parameters(valid)).size() == 1);
    vcr::zarr::LevelPlacement invalidPlacement;
    invalidPlacement.scale[0] = -1.0;
    CHECK_THROWS(vc::loadDirectionFields(parameters(valid), invalidPlacement));
    auto invalid = valid;
    invalid.erase("scale");
    CHECK_THROWS(vc::loadDirectionFields(parameters(invalid)));
    invalid["scale"] = -1;
    CHECK_THROWS(vc::loadDirectionFields(parameters(invalid)));
    invalid["scale"] = 1; // Only level 2 exists.
    CHECK_THROWS(vc::loadDirectionFields(parameters(invalid)));
    invalid = valid;
    invalid["dir"] = "unknown";
    CHECK_THROWS(vc::loadDirectionFields(parameters(invalid)));
    invalid = valid;
    invalid["weight"] = -1.0;
    CHECK_THROWS(vc::loadDirectionFields(parameters(invalid)));
    invalid["weight"] = std::numeric_limits<double>::max();
    CHECK_THROWS(vc::loadDirectionFields(parameters(invalid)));

    auto global = parameters(valid);
    global["direction_weight"] = 0.0;
    CHECK(vc::loadDirectionFields(global).size() == 1);
    for (const auto& badWeight : {json(-1.0), json("bad"), json(nullptr),
                                  json(std::numeric_limits<double>::infinity()),
                                  json(std::numeric_limits<double>::max())}) {
        global["direction_weight"] = badWeight;
        CHECK_THROWS(vc::loadDirectionFields(global));
    }
    invalid = valid;
    invalid["weight_zarr"] = (root / "missing").string();
    CHECK_THROWS(vc::loadDirectionFields(parameters(invalid)));
}

TEST_CASE("GrowPatch supports zero-filled direction fields without confidence")
{
    QTemporaryDir temp;
    REQUIRE(temp.isValid());
    const fs::path root(temp.path().toStdString());
    writeDirections(root / "directions", 2, {{{1, 2, 3}, {0, 191, 128}},
                                             {{1, 2, 2}, {0, 0, 0}},
                                             {{1, 2, 1}, {128, 128, 128}},
                                             {{1, 2, 0}, {255, 128, 64}}}, 0);
    auto y = vcr::zarr::Writer::open(root / "directions" / "y" / "2");
    REQUIRE(y.removeChunk({1, 2, 0}));
    for (const auto* kind : {"horizontal", "vertical"}) {
        const auto fields = vc::loadDirectionFields(parameters(fieldConfig(root / "directions", kind, 2)));
        REQUIRE(fields.size() == 1);
        cv::Vec3d direction;
        double localWeight = 0.0;
        REQUIRE(fields.front().sample({12, 8, 4}, direction, localWeight));
        CHECK(direction == cv::Vec3d(-128.0 / 127.0, 63.0 / 127.0, 0.0));
        CHECK(localWeight == 1.0);
        CHECK_FALSE(fields.front().sample({8, 8, 4}, direction, localWeight)); // Stored zero triplet.
        CHECK_FALSE(fields.front().sample({4, 8, 4}, direction, localWeight)); // Stored neutral triplet.
        CHECK_FALSE(fields.front().sample({0, 8, 4}, direction, localWeight)); // One component absent.
        CHECK_FALSE(fields.front().sample({0, 0, 0}, direction, localWeight)); // All components absent.
        CHECK_NOTHROW(fields.front().rethrowReadError());
    }
}

TEST_CASE("GrowPatch requires explicit zero-fill confidence for other nonneutral fills")
{
    QTemporaryDir temp;
    REQUIRE(temp.isValid());
    const fs::path root(temp.path().toStdString());
    const auto directions = root / "directions";
    auto x = vcr::zarr::Writer::create(directions / "x" / "2", arrayOptions(7));
    vcr::zarr::Writer::create(directions / "y" / "2", arrayOptions(128));
    vcr::zarr::Writer::create(directions / "z" / "2", arrayOptions(128));
    const std::uint8_t full = 255;
    x.writeChunk({1, 2, 3}, &full, 1);
    auto config = fieldConfig(directions, "horizontal", 2);
    CHECK_THROWS(vc::loadDirectionFields(parameters(config)));

    const fs::path denseConfidence = root / "positive_fill_confidence";
    vcr::zarr::Writer::create(denseConfidence / "2", arrayOptions(128));
    config["weight_zarr"] = denseConfidence.string();
    CHECK_THROWS(vc::loadDirectionFields(parameters(config)));

    const fs::path confidence = root / "confidence";
    auto weights = vcr::zarr::Writer::create(confidence / "2", arrayOptions(0));
    weights.writeChunk({1, 2, 3}, &full, 1);
    weights.writeChunk({1, 2, 2}, &full, 1);
    config["weight_zarr"] = confidence.string();
    const auto fields = vc::loadDirectionFields(parameters(config));
    REQUIRE(fields.size() == 1);
    cv::Vec3d direction;
    double localWeight = 0.0;
    REQUIRE(fields.front().sample({12, 8, 4}, direction, localWeight));
    CHECK(direction == cv::Vec3d(1, 0, 0));
    CHECK(localWeight == 1.0);
    CHECK_FALSE(fields.front().sample({8, 8, 4}, direction, localWeight));
}

TEST_CASE("GrowPatch rejects active direction fields before connecting to a neural tracer")
{
    QTemporaryDir temp;
    REQUIRE(temp.isValid());
    const fs::path root(temp.path().toStdString());
    vcr::zarr::Writer::create(root / "ct", arrayOptions(120));
    auto volume = vcr::zarr::openArray((root / "ct").string(), {}).array;
    writeDirections(root / "directions", 0, {{{1, 1, 1}, {255, 128, 128}}});
    auto config = parameters(fieldConfig(root / "directions", "normal", 0));
    const auto socket = (root / "missing.sock").string();
    config["neural_socket"] = socket;
    const auto run = [&] {
        return std::unique_ptr<QuadSurface>(tracer(*volume, 1.0f, {1, 1, 1}, config));
    };
    const doctest::Contains incompatible("active direction_fields cannot be used with neural_socket");
    CHECK_THROWS_WITH_AS(run(), incompatible, std::invalid_argument);
    config["pre_neural_generations"] = 2;
    CHECK_THROWS_WITH_AS(run(), incompatible, std::invalid_argument);

    // Disabled guidance reaches the ordinary connection attempt.
    const doctest::Contains disconnected("Failed to connect to socket " + socket);
    config["direction_weight"] = 0.0;
    CHECK_THROWS_WITH_AS(run(), disconnected, std::runtime_error);
    config["direction_weight"] = 1.0;
    config["direction_fields"][0]["weight"] = 0.0;
    CHECK_THROWS_WITH_AS(run(), disconnected, std::runtime_error);
}

TEST_CASE("GrowPatch minimizes the alignment loss on the quantized diagonal")
{
    using namespace vc::tracer::detail;
    QTemporaryDir temp;
    REQUIRE(temp.isValid());
    const fs::path root(temp.path().toStdString());
    writeDirections(root, 0, {{{1, 1, 1}, {218, 218, 128}}});
    const auto tangents = vc::loadDirectionFields(parameters(fieldConfig(root, "horizontal", 0)));
    const auto normals = vc::loadDirectionFields(parameters(fieldConfig(root, "normal", 0)));
    const std::unique_ptr<ceres::CostFunction> tangent(TangentDirectionLoss::Create(tangents.at(0), 1.0));
    const std::unique_ptr<ceres::CostFunction> normal(NormalDirectionLoss::Create(normals.at(0), 1.0));

    const cv::Vec3d base(1, 1, 1);
    const cv::Vec3d axis = cv::Vec3d(1, 1, 0) / std::sqrt(2.0);
    const cv::Vec3d across(-axis[0], axis[1], 0);
    const auto checkDirection = [&](const cv::Vec3d& direction, double expected) {
        const cv::Vec3d end = base + 20 * direction;
        const cv::Vec3d h = base + 20 * across;
        const cv::Vec3d v = base + 20 * direction.cross(across);
        REQUIRE(std::abs(evaluate(*tangent, {base.val, end.val}) - expected) < 1e-12);
        REQUIRE(std::abs(evaluate(*normal, {base.val, h.val, v.val}) - expected) < 1e-12);
    };
    checkDirection(axis, 0.0);
    checkDirection(-axis, 0.0);
    // Without the length cap this tilted vector would make the residual zero.
    const double cosine = 127.0 / (90.0 * std::sqrt(2.0));
    checkDirection(cosine * axis + cv::Vec3d(0, 0, std::sqrt(1.0 - cosine * cosine)), 1.0 - cosine);
}

TEST_CASE("GrowPatch direction fields report corrupt chunks at the reader checkpoint")
{
    QTemporaryDir temp;
    REQUIRE(temp.isValid());
    const fs::path root(temp.path().toStdString());
    for (const std::uint8_t fill : {0, 128}) {
        CAPTURE(fill);
        const auto fieldRoot = root / std::to_string(fill);
        writeDirections(fieldRoot, 2, {{{1, 2, 3}, {255, 128, 128}}}, fill);
        const auto writer = vcr::zarr::Writer::open(fieldRoot / "x" / "2");
        {
            std::ofstream corrupt(writer.chunkPath({1, 2, 3}), std::ios::binary | std::ios::trunc);
            REQUIRE(corrupt.put('\0').good());
        }
        const auto fields = vc::loadDirectionFields(parameters(fieldConfig(fieldRoot, "horizontal", 2)));
        REQUIRE(fields.size() == 1);
        cv::Vec3d direction;
        double localWeight = 0.0;
        CHECK_FALSE(fields.front().sample({12, 8, 4}, direction, localWeight));
        CHECK_THROWS(fields.front().rethrowReadError());
    }
}

TEST_CASE("GrowPatch reports corrupt confidence chunks")
{
    QTemporaryDir temp;
    REQUIRE(temp.isValid());
    const fs::path root(temp.path().toStdString());
    writeDirections(root / "directions", 2, {{{1, 2, 3}, {255, 128, 128}}});
    auto writer = vcr::zarr::Writer::create(root / "confidence" / "2", arrayOptions(0));
    const std::uint8_t full = 255;
    writer.writeChunk({1, 2, 3}, &full, 1);
    {
        std::ofstream corrupt(writer.chunkPath({1, 2, 3}), std::ios::binary | std::ios::trunc);
        REQUIRE(corrupt.put('\0').good());
    }
    auto config = fieldConfig(root / "directions", "horizontal", 2);
    config["weight_zarr"] = (root / "confidence").string();
    const auto fields = vc::loadDirectionFields(parameters(config));
    REQUIRE(fields.size() == 1);
    cv::Vec3d direction;
    double localWeight = 0.0;
    CHECK_FALSE(fields.front().sample({12, 8, 4}, direction, localWeight));
    CHECK_THROWS(fields.front().rethrowReadError());
}

TEST_CASE("GrowPatch direction residuals use sampled directions and sparse confidence")
{
    using namespace vc::tracer::detail;
    QTemporaryDir temp;
    REQUIRE(temp.isValid());
    const fs::path root(temp.path().toStdString());
    const fs::path confidence = root / "confidence";
    writeDirections(root / "tangent", 2, {{{1, 2, 3}, {191, 128, 128}},
                                          {{1, 1, 2}, {255, 128, 128}}});
    writeDirections(root / "normal", 2, {{{1, 2, 3}, {128, 128, 255}}});
    auto weights = vcr::zarr::Writer::create(confidence / "2", arrayOptions(128));
    const std::uint8_t storedWeight = 64, zeroWeight = 0;
    weights.writeChunk({1, 2, 3}, &storedWeight, 1);
    weights.writeChunk({1, 1, 2}, &zeroWeight, 1);
    const fs::path zeroFloor = root / "zero_confidence";
    vcr::zarr::Writer::create(zeroFloor / "2", arrayOptions(0));

    auto tangentConfig = fieldConfig(root / "tangent", "horizontal", 2);
    tangentConfig["weight_zarr"] = confidence.string();
    const auto tangents = vc::loadDirectionFields(parameters(tangentConfig));
    tangentConfig["weight_zarr"] = zeroFloor.string();
    const auto zeroFloorTangents = vc::loadDirectionFields(parameters(tangentConfig));
    const auto normals = vc::loadDirectionFields(parameters(fieldConfig(root / "normal", "normal", 2)));
    REQUIRE(tangents.size() == 1);
    REQUIRE(zeroFloorTangents.size() == 1);
    REQUIRE(normals.size() == 1);
    CHECK(normals.front().kind == DirectionField::Kind::Normal);

    const std::unique_ptr<ceres::CostFunction> tangent(TangentDirectionLoss::Create(tangents.front(), 2.0));
    const std::unique_ptr<ceres::CostFunction> normal(NormalDirectionLoss::Create(normals.front(), 2.0));
    const cv::Vec3d base(12, 8, 4), alongX(13, 8, 4), againstX(11, 8, 4),
        alongY(12, 9, 4), alongZ(12, 8, 5);
    const double weighted = 2.0 * 64.0 / 255.0;
    const double aligned = weighted * (1.0 - 63.0 / 127.0);
    CHECK(evaluate(*tangent, {base.val, alongX.val}) == doctest::Approx(aligned));
    CHECK(evaluate(*tangent, {base.val, againstX.val}) == doctest::Approx(aligned));
    CHECK(evaluate(*tangent, {base.val, alongY.val}) == doctest::Approx(weighted));
    CHECK(evaluate(*normal, {base.val, alongX.val, alongY.val}) == doctest::Approx(0.0));
    CHECK(evaluate(*normal, {base.val, againstX.val, alongY.val}) == doctest::Approx(0.0));
    CHECK(evaluate(*normal, {base.val, alongX.val, alongZ.val}) == doctest::Approx(2.0));

    const cv::Vec3d diagonal(13, 9, 4);
    const double* points[]{base.val, diagonal.val};
    double residual = 0.0, neighborGradient[3]{};
    double* jacobians[]{nullptr, neighborGradient};
    REQUIRE(tangent->Evaluate(points, &residual, jacobians));
    CHECK(neighborGradient[0] < 0.0);
    CHECK(neighborGradient[1] > 0.0);

    // An absent direction supplies no alignment, even with positive confidence.
    const cv::Vec3d fillBase(8, 8, 4), fillNeighbor(8, 9, 4);
    const double* fillPoints[]{fillBase.val, fillNeighbor.val};
    REQUIRE(tangent->Evaluate(fillPoints, &residual, jacobians));
    CHECK(residual == 0.0);
    CHECK(neighborGradient[0] == 0.0);
    CHECK(neighborGradient[1] == 0.0);
    CHECK(neighborGradient[2] == 0.0);

    const std::unique_ptr<ceres::CostFunction> zeroFloorLoss(
        TangentDirectionLoss::Create(zeroFloorTangents.front(), 2.0));
    CHECK(evaluate(*zeroFloorLoss, {fillBase.val, fillNeighbor.val}) == 0.0);
    const cv::Vec3d zeroBase(8, 4, 4), zeroNeighbor(8, 5, 4);
    CHECK(evaluate(*tangent, {zeroBase.val, zeroNeighbor.val}) == 0.0);
}
