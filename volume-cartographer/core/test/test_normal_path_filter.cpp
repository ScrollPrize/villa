#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "vc/tracer/CostFunctions.hpp"

#include <memory>
#include <random>
#include <vector>

// NormalConstraintPlane::filter_paths() against the plain form it replaced: every
// segment of every path is tested with seg_dist_sq_appx(), and the per-segment
// values are the ones the loss used to compute on every evaluation.

namespace
{

using vc::core::util::GridStore;
using Runs = std::vector<std::vector<cv::Point>>;

Runs referenceRuns(const std::vector<std::shared_ptr<std::vector<cv::Point>>>& raw_paths, const cv::Point2f& p1, const cv::Point2f& p2, float radius)
{
    Runs filtered;
    for (const auto& path_ptr : raw_paths) {
        const std::vector<cv::Point>& path = *path_ptr;
        if (path.size() < 2)
            continue;
        std::vector<cv::Point> current;
        for (size_t i = 0; i < path.size() - 1; ++i) {
            const cv::Point2f p_a = path[i];
            const cv::Point2f p_b = path[i + 1];
            if (NormalConstraintPlane::seg_dist_sq_appx(p1, p2, p_a, p_b) <= radius * radius) {
                if (current.empty())
                    current.push_back(p_a);
                current.push_back(p_b);
            } else {
                if (current.size() > 1)
                    filtered.push_back(current);
                current.clear();
            }
        }
        if (current.size() > 1)
            filtered.push_back(current);
    }
    return filtered;
}

GridStore::QueryPaths withSpans(std::vector<std::shared_ptr<std::vector<cv::Point>>> paths)
{
    GridStore::QueryPaths result;
    result.paths = std::move(paths);
    const size_t span = GridStore::QueryPaths::kSpan;
    for (size_t path_idx = 0; path_idx < result.paths.size(); ++path_idx) {
        const auto& path = *result.paths[path_idx];
        for (size_t begin = 0; begin + 1 < path.size(); begin += span) {
            const size_t end = std::min(begin + span, path.size() - 1);
            int min_x = path[begin].x, max_x = min_x, min_y = path[begin].y, max_y = min_y;
            for (size_t i = begin + 1; i <= end; ++i) {
                min_x = std::min(min_x, path[i].x);
                max_x = std::max(max_x, path[i].x);
                min_y = std::min(min_y, path[i].y);
                max_y = std::max(max_y, path[i].y);
            }
            result.spans.push_back({float(min_x), float(min_y), float(max_x), float(max_y), uint32_t(path_idx), uint32_t(begin), uint32_t(end)});
        }
    }
    return result;
}

}  // namespace

TEST_CASE("filter_paths gives the runs and the segment values of the plain form")
{
    std::mt19937 rng(12345);
    std::uniform_int_distribution<int> step(-3, 3);
    std::uniform_int_distribution<int> long_step(-127, 127);
    std::uniform_int_distribution<int> length(0, 400);
    std::uniform_int_distribution<int> start(-200, 1200);
    std::uniform_real_distribution<float> edge(-100.f, 1100.f);
    std::uniform_real_distribution<float> edge_len(-25.f, 25.f);

    size_t total_runs = 0, total_segs = 0;
    for (int round = 0; round < 300; ++round) {
        std::vector<std::shared_ptr<std::vector<cv::Point>>> paths;
        const int num_paths = 1 + round % 20;
        for (int p = 0; p < num_paths; ++p) {
            auto path = std::make_shared<std::vector<cv::Point>>();
            cv::Point cur(start(rng), start(rng));
            const int n = length(rng);
            // Every tenth path takes the longest steps the file format allows.
            const bool long_steps = (p % 10 == 9);
            for (int i = 0; i < n; ++i) {
                path->push_back(cur);
                cur.x += long_steps ? long_step(rng) : step(rng);
                cur.y += long_steps ? long_step(rng) : step(rng);
            }
            paths.push_back(path);
        }
        const GridStore::QueryPaths raw = withSpans(paths);

        for (int q = 0; q < 20; ++q) {
            // Half of the edges start on a path point, so that many segments are near.
            cv::Point2f p1(edge(rng), edge(rng));
            if (q % 2 == 0) {
                const auto& path = *paths[q % paths.size()];
                if (!path.empty())
                    p1 = cv::Point2f(path[path.size() / 2]) + cv::Point2f(0.25f * q, -0.5f * q);
            }
            const cv::Point2f p2 = p1 + cv::Point2f(edge_len(rng), edge_len(rng));
            const float radius = (q % 5 == 0) ? 7.5f : 80.0f;

            const Runs expected = referenceRuns(paths, p1, p2, radius);
            const auto got = NormalConstraintPlane::filter_paths(raw, p1, p2, radius);
            REQUIRE(got.paths == expected);
            CHECK(got.empty() == expected.empty());

            size_t seg = 0;
            for (const auto& run : expected) {
                for (size_t i = 0; i + 1 < run.size(); ++i, ++seg) {
                    REQUIRE(seg < got.segs.size());
                    const cv::Point2f p_a = run[i];
                    const cv::Point2f p_b = run[i + 1];
                    // The distance every evaluation takes, from the stored middle.
                    const cv::Point2f edge_mid = 0.5 * (p1 + p2);
                    CHECK(NormalConstraintPlane::point_dist_sq(edge_mid, got.segs[seg].mid) == NormalConstraintPlane::seg_dist_sq_appx(p1, p2, p_a, p_b));
                    cv::Point2f tangent = p_b - p_a;
                    float len = cv::norm(tangent);
                    if (len > 0)
                        tangent /= len;
                    CHECK(got.segs[seg].normal.x == -tangent.y);
                    CHECK(got.segs[seg].normal.y == tangent.x);
                }
            }
            CHECK(seg == got.segs.size());
            total_runs += expected.size();
            total_segs += seg;
        }
    }
    // The cases must exercise the filter, not only empty results.
    CHECK(total_runs > 1000);
    CHECK(total_segs > 10000);
}
