#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "vc/core/util/QuadSurface.hpp"
#include <vc_reader/zarr_write.hpp>
#include <opencv2/core.hpp>

#include <QProcess>
#include <QProcessEnvironment>
#include <QTemporaryDir>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {
namespace fs = std::filesystem;
using nlohmann::json;

constexpr int kSize = 128;
constexpr int kSeed = 64;
constexpr int kSlabStart = 66;

vcr::zarr::CreateOptions arrayOptions(int size, std::uint8_t fill)
{
    return {.shape = {size, size, size}, .chunks = {16, 16, 16},
            .compressor = "", .fillValue = fill};
}

void writeCrossingSheets(const fs::path& path)
{
    // The horizontal ridge passes through the seed. An oblique ridge crosses
    // it nearby, making the unguided solve sensitive to changes in its losses.
    std::vector<std::uint8_t> voxels(kSize * kSize * kSize);
    for (int z = 0; z < kSize; ++z) {
        const int horizontalDistance = std::abs(z - kSeed);
        const int horizontal = horizontalDistance <= 6 ? 255 - 15 * horizontalDistance : 0;
        for (int x = 0; x < kSize; ++x) {
            const double obliqueDistance = std::abs(z - (kSeed + 0.5 * (x - 78)));
            const int oblique = obliqueDistance <= 5 ? int(245 - 15 * obliqueDistance) : 0;
            for (int y = 0; y < kSize; ++y)
                voxels[(z * kSize + y) * kSize + x] = std::max(horizontal, oblique);
        }
    }
    const auto options = arrayOptions(kSize, 0);
    auto volume = vcr::zarr::Writer::create(path / "0", options);
    volume.writeRegion({0, 0, 0}, options.shape, voxels.data(), true);
    REQUIRE((std::ofstream(path / "meta.json") << json{
        {"type", "vol"}, {"uuid", "crossing-sheets"}, {"name", "crossing-sheets"},
        {"format", "zarr"}, {"width", kSize}, {"height", kSize}, {"slices", kSize},
        {"voxelsize", 1.0}}).good());
}

json writeNormalField(const fs::path& root, int size, std::array<std::uint8_t, 3> xyz)
{
    const auto options = arrayOptions(size, 128);
    for (std::size_t axis = 0; axis < xyz.size(); ++axis) {
        auto component = vcr::zarr::Writer::create(root / std::string(1, "xyz"[axis]) / "0", options);
        if (xyz[axis] == 128)
            continue;
        const std::vector<std::uint8_t> bytes(size * size * size, xyz[axis]);
        component.writeRegion({0, 0, 0}, options.shape, bytes.data());
    }
    return {{"zarr", root.string()}, {"dir", "normal"}, {"scale", 0}};
}

std::unique_ptr<QuadSurface> runGrow(const fs::path& root, const std::string& name,
                                     int generations, std::vector<json> fields = {},
                                     bool sheetLock = false)
{
    const char* binary = std::getenv("VC_GROW_SEG_FROM_SEED_BIN");
    REQUIRE(binary);
    json params{
        {"mode", "seed"}, {"generations", generations}, {"step_size", 8},
        {"thread_limit", 1}, {"min_area_cm", 0}, {"direction_weight", 3}};
    if (!fields.empty())
        params["direction_fields"] = std::move(fields);
    if (sheetLock)
        params["merger_lock_enable"] = true;
    const auto paramsPath = root / (name + ".json");
    REQUIRE((std::ofstream(paramsPath) << params).good());

    const auto output = root / name;
    const auto path = [](const fs::path& p) { return QString::fromStdString(p.string()); };
    const auto seed = QString::number(kSeed);
    QProcess process;
    process.setProcessChannelMode(QProcess::MergedChannels);
    auto env = QProcessEnvironment::systemEnvironment();
    env.insert("OMP_NUM_THREADS", "1");
    process.setProcessEnvironment(env);
    process.start(QString::fromLocal8Bit(binary), {
        "--volume", path(root / "volume.zarr"), "--params", path(paramsPath),
        "--target-dir", path(output), "--segment-name", QString::fromStdString(name),
        "--seed", seed, seed, seed, "--rng-seed", "2653"
    });
    REQUIRE_MESSAGE(process.waitForStarted(), name << " failed to start: " << process.errorString().toStdString());
    REQUIRE_MESSAGE(process.waitForFinished(120'000), name << " did not finish: " << process.errorString().toStdString());
    REQUIRE_MESSAGE(process.exitStatus() == QProcess::NormalExit && process.exitCode() == 0,
                    name << " failed: " << process.readAll().toStdString());
    auto surface = load_quad_from_tifxyz(output);
    REQUIRE(surface);
    REQUIRE(surface->countValidPoints() >= 4);
    REQUIRE(cv::checkRange(surface->rawPoints()));
    return surface;
}

cv::Mat_<std::uint16_t> generations(QuadSurface& surface)
{
    const auto channel = surface.channel("generations", SURF_CHANNEL_NORESIZE);
    REQUIRE(channel.size() == surface.rawPoints().size());
    REQUIRE(channel.type() == CV_16UC1);
    return channel;
}

void checkSameMesh(QuadSurface& expected, QuadSurface& actual, const std::string& label)
{
    const auto expectedPoints = expected.rawPoints();
    const auto actualPoints = actual.rawPoints();
    REQUIRE_MESSAGE(actualPoints.size() == expectedPoints.size(), label << " changed the mesh dimensions");
    const double xyzDrift = cv::norm(expectedPoints, actualPoints, cv::NORM_INF);
    CHECK_MESSAGE(xyzDrift == 0.0, label << " changed XYZ by " << xyzDrift << " voxels");
    CHECK_MESSAGE(cv::norm(generations(expected), generations(actual), cv::NORM_INF) == 0.0,
                  label << " changed the generations channel");
}

double meanNormalAlignment(QuadSurface& surface)
{
    const auto points = surface.rawPoints();
    const auto gen = generations(surface);
    const cv::Vec3d guide = cv::Vec3d(1, 0, 1) / std::sqrt(2.0);
    double sum = 0.0;
    int count = 0;
    for (int row = 0; row + 1 < points.rows; ++row) {
        for (int col = 0; col + 1 < points.cols; ++col) {
            if (!gen(row, col) || !gen(row, col + 1) || !gen(row + 1, col) || !gen(row + 1, col + 1))
                continue;
            const cv::Vec3d a = points(row, col), b = points(row, col + 1);
            const cv::Vec3d c = points(row + 1, col), d = points(row + 1, col + 1);
            for (const auto normal : {(b - a).cross(c - a), (c - d).cross(b - d)}) {
                const double length = cv::norm(normal);
                REQUIRE(length > 0.0);
                sum += std::abs(normal.dot(guide)) / length;
                ++count;
            }
        }
    }
    REQUIRE(count > 0);
    return sum / count;
}
} // namespace

TEST_CASE("GrowPatch ignores inactive guidance alone and beside an active guide")
{
    QTemporaryDir temp;
    REQUIRE(temp.isValid());
    const fs::path root(temp.path().toStdString());
    writeCrossingSheets(root / "volume.zarr");

    const auto active = writeNormalField(root / "active", kSize, {218, 128, 218});
    const auto neutral = writeNormalField(root / "neutral", kSize, {128, 128, 128});
    const auto outside = writeNormalField(root / "outside", 32, {218, 128, 218});
    const auto zeroWeights = root / "zero-weights";
    vcr::zarr::Writer::create(zeroWeights / "0", arrayOptions(kSize, 0));
    auto zeroConfidence = active;
    zeroConfidence["weight_zarr"] = zeroWeights.string();

    auto baseline = runGrow(root, "baseline", 5);
    auto guided = runGrow(root, "guided", 5, {active});
    REQUIRE(baseline->countValidPoints() > 4);
    CHECK(meanNormalAlignment(*guided) > meanNormalAlignment(*baseline) + 0.10);

    for (const auto& [label, field] : {
             std::pair{"neutral", neutral}, std::pair{"zero-confidence", zeroConfidence},
             std::pair{"outside", outside}}) {
        const std::string name(label);
        auto unguided = runGrow(root, name, 5, {field});
        checkSameMesh(*baseline, *unguided, name);
        auto inactiveFirst = runGrow(root, name + "-first", 5, {field, active});
        checkSameMesh(*guided, *inactiveFirst, name + " before active");
        auto inactiveLast = runGrow(root, name + "-last", 5, {active, field});
        checkSameMesh(*guided, *inactiveLast, name + " after active");
    }
}

TEST_CASE("GrowPatch keeps direction guidance and sheet lock active after seed warmup")
{
    QTemporaryDir temp;
    REQUIRE(temp.isValid());
    const fs::path root(temp.path().toStdString());
    writeCrossingSheets(root / "volume.zarr");
    const auto active = writeNormalField(root / "active", kSize, {218, 128, 218});
    const auto neutral = writeNormalField(root / "neutral", kSize, {128, 128, 128});

    auto locked = runGrow(root, "locked", 8, {}, true);
    auto guided = runGrow(root, "locked-guided", 8, {active}, true);
    auto inactive = runGrow(root, "locked-neutral", 8, {neutral}, true);
    for (auto* surface : {locked.get(), guided.get()}) {
        const auto& stats = surface->meta.at("merger_lock_stats");
        CHECK(stats.at("extrap_inits").get<int>() > 0);
    }
    checkSameMesh(*locked, *inactive, "neutral field with sheet lock");
    CHECK(meanNormalAlignment(*guided) > meanNormalAlignment(*locked) + 0.10);
}

TEST_CASE("GrowPatch finds confidence support reached during the initial solve")
{
    QTemporaryDir temp;
    REQUIRE(temp.isValid());
    const fs::path root(temp.path().toStdString());
    writeCrossingSheets(root / "volume.zarr");

    auto guide = writeNormalField(root / "normal", kSize, {218, 128, 218});
    const auto weights = root / "weights";
    constexpr int slabWidth = kSize - kSlabStart;
    const std::vector<std::uint8_t> slab(kSize * kSize * slabWidth, 255);
    vcr::zarr::Writer::create(weights / "0", arrayOptions(kSize, 0))
        .writeRegion({0, 0, kSlabStart}, {kSize, kSize, slabWidth}, slab.data());
    guide["weight_zarr"] = weights.string();

    // All four initial vertices have x <= 64.1, outside the confidence slab
    // under nearest sampling. Stop before growth adds any other vertices.
    auto baseline = runGrow(root, "initial", 2);
    auto guided = runGrow(root, "initial-with-slab", 2, {guide});
    REQUIRE(baseline->countValidPoints() == 4);
    REQUIRE(guided->countValidPoints() == 4);
    CHECK(cv::countNonZero(generations(*guided) > 1) == 0);
    CHECK(meanNormalAlignment(*guided) > meanNormalAlignment(*baseline) + 0.10);
}
