// Patches grown by the default GrowPatch mode on a made-up scroll: rough, broken sheets around a vertical axis.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include <omp.h>

#include "vc/core/types/Volume.hpp"
#include "vc/core/util/GridStore.hpp"
#include "vc/core/util/QuadSurface.hpp"
#include "vc/tracer/Tracer.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>

namespace fs = std::filesystem;

namespace {
constexpr int kSize = 480, kAxis = kSize / 2;
constexpr double kBetweenSheets = 18;

// The normal grids of cylinders kBetweenSheets apart. Every point of a line is up to 2 voxels off, and a fifth of the lines is missing.
struct Scroll {
    const fs::path root = fs::temp_directory_path() / ("vc_growpatch_scroll_" + std::to_string(std::random_device{}()));
    std::shared_ptr<vcr::zarr::OpenedArray> level;

    Scroll()
    {
        fs::create_directories(root / "ct.zarr" / "0");
        std::ofstream(root / "ct.zarr" / ".zgroup") << R"({"zarr_format": 2})";
        std::ofstream(root / "ct.zarr" / ".zattrs") << R"({"multiscales":[{"datasets":[{"path":"0"}]}]})";
        std::ofstream(root / "ct.zarr" / "0" / ".zarray") << nlohmann::json{
            {"zarr_format", 2}, {"shape", {kSize, kSize, kSize}}, {"chunks", {kSize, kSize, kSize}}, {"dtype", "|u1"},
            {"compressor", nullptr}, {"fill_value", 0}, {"order", "C"}, {"filters", nullptr}, {"dimension_separator", "/"}};
        std::ofstream(root / "metadata.json") << nlohmann::json{
            {"format", "normal_grids"}, {"sparse-volume", 4}, {"grid-step", 64}, {"spiral-step", 20.0}};

        std::mt19937 random(1);
        const auto rough = [&](double x) { return cvRound(x) + int(random() % 5) - 2; };
        const auto save = [&](const char* plane, int slice, const std::vector<std::vector<cv::Point>>& lines) {
            vc::core::util::GridStore grid(cv::Rect(0, 0, kSize, kSize), 64);
            for (const auto& line : lines)
                if (random() % 5) grid.add(line);
            char name[32];
            std::snprintf(name, sizeof(name), "%06d.grid", slice);
            fs::create_directories(root / plane);
            grid.save((root / plane / name).string(), {.verify_reload = false});
        };
        for (int slice = 0; slice < kSize; slice += 4) {
            std::vector<std::vector<cv::Point>> circles, lines;
            for (double radius = kBetweenSheets; radius < kAxis; radius += kBetweenSheets) {
                const int points = int(CV_2PI * radius / 16);
                auto& circle = circles.emplace_back();
                for (int i = 0; i <= points; ++i) {
                    const double angle = CV_2PI * i / points;
                    const int x = rough(kAxis + radius * std::cos(angle)), y = rough(kAxis + radius * std::sin(angle));
                    circle.emplace_back(x, y);
                }
                // XZ and YZ slices cut a cylinder along two vertical lines.
                const double half = std::sqrt(radius * radius - double(slice - kAxis) * (slice - kAxis));
                for (const double x : {kAxis - half, kAxis + half}) {
                    if (!(half > 0)) continue;
                    auto& line = lines.emplace_back();
                    for (int z = 0; z < kSize; z += 16) line.emplace_back(rough(x), z);
                }
            }
            save("xy", slice, circles);
            save("xz", slice, lines);
            save("yz", slice, lines);
        }
        level = std::make_shared<vcr::zarr::OpenedArray>(Volume::New(root / "ct.zarr")->openLevel(0));
    }
    ~Scroll() { std::error_code ignored; fs::remove_all(root, ignored); }

    cv::Mat_<cv::Vec3f> grow(const cv::Vec3f& seed, int generations) const
    {
        const nlohmann::json params{{"normal_grid_path", root.string()}, {"step_size", 20.0}, {"generations", generations}, {"rng_seed", 1}};
        omp_set_num_threads(1);
        const std::unique_ptr<QuadSurface> patch(tracer(*level->array, 1.0f, seed, params, 8.0f));
        REQUIRE(patch);
        return std::as_const(*patch).rawPointsPtr()->clone();
    }
};
}

// The first square starts as a speck in the XY plane and has to turn onto the sheet. When its vertex at the seed point
// was free to move meanwhile, ten of these 24 patches grew on a neighbouring sheet.
TEST_CASE("a patch lies on the sheet of its seed point")
{
    const Scroll scroll;
    for (int i = 0; i < 24; ++i) {
        const double radius = kBetweenSheets * (6 + i % 3), angle = CV_2PI * i / 24;
        const cv::Vec3f seed(kAxis + radius * std::cos(angle), kAxis + radius * std::sin(angle), kAxis);
        const cv::Mat_<cv::Vec3f> patch = scroll.grow(seed, 6);
        std::vector<double> off_sheet;
        for (const cv::Vec3f& p : patch)
            if (p[0] != -1) off_sheet.push_back(std::abs(std::hypot(p[0] - kAxis, p[1] - kAxis) - radius));
        REQUIRE(off_sheet.size() > 50);
        std::nth_element(off_sheet.begin(), off_sheet.begin() + off_sheet.size() / 2, off_sheet.end());
        CHECK(off_sheet[off_sheet.size() / 2] < kBetweenSheets / 4);
    }
}
