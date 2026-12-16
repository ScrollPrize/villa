// The "inpainted" channel of the tracer's inp_hr debug surface: a flat patch with one hole in the middle is resumed with debug_images on.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "vc/core/util/QuadSurface.hpp"
#include "vc/tracer/Tracer.hpp"

#include <cmath>
#include <filesystem>

TEST_CASE("inp_hr marks the filled hole and the extrapolated rim, and nothing else")
{
    constexpr int n = 61, step = 5, src = 20;
    cv::Mat_<cv::Vec3f> points(n, n);
    for (int r = 0; r < n; ++r)
        for (int c = 0; c < n; ++c)
            points(r, c) = cv::Vec3f(1000 + src * c, 1000, 3000 - src * r);
    points(cv::Rect(25, 25, 10, 10)).setTo(cv::Vec3f(-1, -1, -1)); // tracer nodes 25 and 30 are lost, their neighbours are 20 and 35
    QuadSurface patch(points, {1.f / src, 1.f / src});
    patch.id = "patch";

    const auto dir = std::filesystem::temp_directory_path() / "vc_test_grow_inpainted_mask";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const nlohmann::json params{{"tgt_dir", dir.string()}, {"debug_images", true}, {"resume", true}, {"src_step", src}, {"step", step},
                                {"steps", 1}, {"inlier_base_threshold", 1}, {"consensus_default_th", 1}, {"consensus_limit_th", 1}};
    delete grow_surf_from_surfs(&patch, {&patch}, params);

    QuadSurface filled(dir / "auto_grown_inp_hr");
    const cv::Mat_<cv::Vec3f> out = filled.rawPoints();
    const cv::Mat_<uint8_t> mask = filled.channel("inpainted");
    REQUIRE(mask.size() == out.size());
    int hole = 0, traced = 0, wrong = 0;
    for (int y = 0; y < out.rows; ++y)
        for (int x = 0; x < out.cols; ++x) {
            const cv::Vec3f& p = out(y, x);
            if (!std::isfinite(p[0]) || p[0] == -1) { wrong += mask(y, x) != 0; continue; }
            const double c = (p[0] - 1000) / src, r = (3000 - p[2]) / src; // back to the grid of the patch
            const bool in_hole = r > 19.5 && r < 35.5 && c > 19.5 && c < 35.5;
            const bool rim = r < 0.5 || r > 54.5 || c < 0.5 || c > 54.5; // the solve also adds one ring of nodes around the trace
            wrong += mask(y, x) != (in_hole || rim ? 255 : 0);
            hole += in_hole;
            traced += !in_hole && !rim;
        }
    CHECK(wrong == 0);
    CHECK(hole == 16 * 16);
    CHECK(traced == 54 * 54 - 16 * 16);
    std::filesystem::remove_all(dir);
}
