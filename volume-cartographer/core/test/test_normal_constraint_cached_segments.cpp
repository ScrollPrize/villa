#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "ceres/ceres.h"
#include "vc/core/util/GridStore.hpp"
#include "vc/core/util/NormalGridVolume.hpp"
#include "vc/tracer/CostFunctions.hpp"

namespace {

namespace fs = std::filesystem;

struct TempDir {
    fs::path path;
    TempDir() {
        std::random_device rd;
        for (int attempt = 0; attempt < 32 && path.empty(); ++attempt) {
            auto candidate = fs::temp_directory_path() /
                ("vc-ncp-cached-segs-" + std::to_string(rd()) + "-" + std::to_string(rd()));
            if (fs::create_directory(candidate)) {
                path = candidate;
            }
        }
        if (path.empty()) {
            throw std::runtime_error("failed to create temporary test directory");
        }
    }
    ~TempDir() {
        if (!path.empty()) {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    }
};

using Quad = std::array<std::array<double, 3>, 4>;
using EvalOut = std::array<double, 13>; // [0]=residual, [1..12]=Jet derivatives

uint64_t double_bits(double v) {
    uint64_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

// Reference implementation mirroring the original uncached segment geometry
// and Jet<double, 12> arithmetic in NormalConstraintPlane prior to precomputing
// cached segment geometry and eliminating constant-scalar Jet operations.
struct ReferenceNormalConstraintPlane {
    const vc::core::util::NormalGridVolume& normal_grid_volume;
    int plane_idx;
    double w_normal;
    double w_snap;
    bool direction_aware_;
    bool invert_dir;
    double snap_search_range_;
    double max_snap_seg_turn_cos_;
    bool coast_on_no_snap_;
    double snap_trig_th_;

    const float roi_radius_ = 64.0f;
    const float query_radius_ = 80.0f;

    static float seg_dist_sq_appx(cv::Point2f p1, cv::Point2f p2, cv::Point2f p3, cv::Point2f p4) {
        cv::Point2f p = 0.5 * (p1 + p2);
        cv::Point2f s = 0.5 * (p3 + p4);
        cv::Point2f d = p - s;
        return d.x * d.x + d.y * d.y;
    }

    static float point_line_dist_sq(const cv::Point2f& p, const cv::Point2f& a, const cv::Point2f& b) {
        cv::Point2f ab = b - a;
        cv::Point2f ap = p - a;
        float ab_len_sq = ab.dot(ab);
        if (ab_len_sq < 1e-9) {
            return ap.dot(ap);
        }
        float t = ap.dot(ab) / ab_len_sq;
        t = std::max(0.0f, std::min(1.0f, t));
        cv::Point2f projection = a + t * ab;
        return (p - projection).dot(p - projection);
    }

    template <typename T>
    static T point_line_dist_sq_differentiable(const T* p, const cv::Point2f& a, const cv::Point2f& b) {
        T ab_x = T(b.x - a.x);
        T ab_y = T(b.y - a.y);
        T ap_x = p[0] - T(a.x);
        T ap_y = p[1] - T(a.y);

        T ab_len_sq = ab_x * ab_x + ab_y * ab_y;
        if (ab_len_sq < T(1e-9)) {
            return ap_x * ap_x + ap_y * ap_y;
        }
        T t = (ap_x * ab_x + ap_y * ab_y) / ab_len_sq;
        if (t < T(0.0)) t = T(0.0);
        if (t > T(1.0)) t = T(1.0);

        T proj_x = T(a.x) + t * ab_x;
        T proj_y = T(a.y) + t * ab_y;

        T dx = p[0] - proj_x;
        T dy = p[1] - proj_y;
        return dx * dx + dy * dy;
    }

    std::vector<std::vector<cv::Point>> filter_and_split_paths(
        const std::vector<std::shared_ptr<std::vector<cv::Point>>>& raw_paths,
        const cv::Point2f& p1,
        const cv::Point2f& p2) const {
        std::vector<std::vector<cv::Point>> filtered_paths;
        for (const auto& path_ptr : raw_paths) {
            const auto& path = *path_ptr;
            if (path.size() < 2) continue;

            std::vector<cv::Point> current_sub_path;
            for (size_t i = 0; i < path.size() - 1; ++i) {
                const cv::Point2f p_a = path[i];
                const cv::Point2f p_b = path[i + 1];
                if (seg_dist_sq_appx(p1, p2, p_a, p_b) <= query_radius_ * query_radius_) {
                    if (current_sub_path.empty()) {
                        current_sub_path.push_back(p_a);
                    }
                    current_sub_path.push_back(p_b);
                } else {
                    if (current_sub_path.size() > 1) {
                        filtered_paths.push_back(current_sub_path);
                    }
                    current_sub_path.clear();
                }
            }
            if (current_sub_path.size() > 1) {
                filtered_paths.push_back(current_sub_path);
            }
        }
        return filtered_paths;
    }

    template <typename T>
    T calculate_loss(const T* p1, const T* p2,
                     const std::shared_ptr<const vc::core::util::GridStore>& current_grid) const {
        T edge_vec_x = p2[0] - p1[0];
        T edge_vec_y = p2[1] - p1[1];
        T edge_len_sq = edge_vec_x * edge_vec_x + edge_vec_y * edge_vec_y;
        T edge_len = ceres::sqrt(edge_len_sq);
        T edge_normal_x = edge_vec_y / edge_len;
        T edge_normal_y = -edge_vec_x / edge_len;

        cv::Point2f p1_cv(val(p1[0]), val(p1[1]));
        cv::Point2f p2_cv(val(p2[0]), val(p2[1]));
        cv::Point2f midpoint_cv = 0.5f * (p1_cv + p2_cv);
        auto raw_paths = current_grid->get(midpoint_cv, query_radius_);
        auto nearby_paths = filter_and_split_paths(raw_paths, p1_cv, p2_cv);
        if (nearby_paths.empty()) {
            return T(0.0);
        }

        T total_weighted_dot_loss = T(0.0);
        T total_weight = T(0.0);
        for (const auto& path : nearby_paths) {
            if (path.size() < 2) continue;
            for (size_t i = 0; i < path.size() - 1; ++i) {
                cv::Point2f p_a = path[i];
                cv::Point2f p_b = path[i + 1];
                float dist_sq = seg_dist_sq_appx(p1_cv, p2_cv, p_a, p_b);
                if (dist_sq > roi_radius_ * roi_radius_) continue;
                dist_sq = std::max(10.0f, dist_sq);
                T weight_n = T(1.0 / dist_sq);

                cv::Point2f tangent = p_b - p_a;
                float length = cv::norm(tangent);
                if (length > 0) {
                    tangent /= length;
                }
                cv::Point2f normal(-tangent.y, tangent.x);

                if (max_snap_seg_turn_cos_ > -0.99) {
                    double cur_dot = std::abs(val(edge_normal_x) * double(normal.x) +
                                              val(edge_normal_y) * double(normal.y));
                    if (cur_dot < max_snap_seg_turn_cos_) continue;
                }

                T dot_product = edge_normal_x * T(normal.x) + edge_normal_y * T(normal.y);
                if (!direction_aware_) {
                    dot_product = ceres::abs(dot_product);
                }
                total_weighted_dot_loss += weight_n * (T(1.0) - dot_product);
                total_weight += weight_n;
            }
        }

        T normal_loss = T(0.0);
        if (total_weight > T(1e-9)) {
            normal_loss = total_weighted_dot_loss / total_weight;
        }
        if (w_snap == 0.0) {
            return T(w_normal) * normal_loss;
        }

        int best_path_idx = -1;
        int best_seg_idx = -1;
        bool best_is_next = false;
        float closest_dist_norm = std::numeric_limits<float>::max();

        for (int path_idx = 0; path_idx < static_cast<int>(nearby_paths.size()); ++path_idx) {
            const auto& path = nearby_paths[path_idx];
            if (path.size() < 2) continue;
            for (int i = 0; i < static_cast<int>(path.size()) - 1; ++i) {
                float d2_sq = point_line_dist_sq(p2_cv, path[i], path[i + 1]);
                if (d2_sq >= snap_trig_th_ * snap_trig_th_) continue;

                cv::Point2f seg2_vec = cv::Point2f(path[i + 1]) - cv::Point2f(path[i]);
                float seg2_len = cv::norm(seg2_vec);
                cv::Point2f t2 = (seg2_len > 1e-6f) ? (seg2_vec / seg2_len) : cv::Point2f(1.0f, 0.0f);
                cv::Point2f n2(-t2.y, t2.x);
                if (max_snap_seg_turn_cos_ > -0.99) {
                    double seg2_align = std::abs(val(edge_normal_x) * double(n2.x) +
                                                 val(edge_normal_y) * double(n2.y));
                    if (seg2_align < max_snap_seg_turn_cos_) continue;
                }
                auto seg_merger_ok = [&](const cv::Point& s1a, const cv::Point& s1b) -> bool {
                    if (max_snap_seg_turn_cos_ <= -0.99) return true;
                    cv::Point2f v1 = cv::Point2f(s1b) - cv::Point2f(s1a);
                    float l1 = cv::norm(v1);
                    if (l1 < 1e-6f) return false;
                    cv::Point2f t1 = v1 / l1;
                    if (std::abs(t1.dot(t2)) < max_snap_seg_turn_cos_) return false;
                    cv::Point2f mid1 = 0.5f * (cv::Point2f(s1a) + cv::Point2f(s1b));
                    if (std::abs((mid1 - p2_cv).dot(n2)) > snap_search_range_) return false;
                    return true;
                };

                if (i < static_cast<int>(path.size()) - 2) {
                    if (seg_merger_ok(path[i + 1], path[i + 2])) {
                        float d1_sq = point_line_dist_sq(p1_cv, path[i + 1], path[i + 2]);
                        if (d1_sq < snap_search_range_ * snap_search_range_) {
                            float dist_norm = 0.5f * (sqrt(d1_sq) / snap_search_range_ + sqrt(d2_sq) / snap_trig_th_);
                            if (dist_norm < closest_dist_norm) {
                                closest_dist_norm = dist_norm;
                                best_path_idx = path_idx;
                                best_seg_idx = i;
                                best_is_next = true;
                            }
                        }
                    }
                }
                if (i > 0) {
                    if (seg_merger_ok(path[i - 1], path[i])) {
                        float d1_sq = point_line_dist_sq(p1_cv, path[i - 1], path[i]);
                        if (d1_sq < snap_search_range_ * snap_search_range_) {
                            float dist_norm = 0.5f * (sqrt(d1_sq) / snap_search_range_ + sqrt(d2_sq) / snap_trig_th_);
                            if (dist_norm < closest_dist_norm) {
                                closest_dist_norm = dist_norm;
                                best_path_idx = path_idx;
                                best_seg_idx = i;
                                best_is_next = false;
                            }
                        }
                    }
                }
            }
        }

        T snapping_loss = T(0.0);
        if (best_path_idx != -1) {
            const auto& best_path = nearby_paths[best_path_idx];
            const auto& seg2_p1 = best_path[best_seg_idx];
            const auto& seg2_p2 = best_path[best_seg_idx + 1];
            cv::Point2f seg1_p1, seg1_p2;
            if (best_is_next) {
                seg1_p1 = best_path[best_seg_idx + 1];
                seg1_p2 = best_path[best_seg_idx + 2];
            } else {
                seg1_p1 = best_path[best_seg_idx - 1];
                seg1_p2 = best_path[best_seg_idx];
            }
            T d1_sq = point_line_dist_sq_differentiable(p1, seg1_p1, seg1_p2);
            T d2_sq = point_line_dist_sq_differentiable(p2, seg2_p1, seg2_p2);
            T d1_norm = (d1_sq < T(1e-9)) ? (d1_sq / T(snap_search_range_)) : (ceres::sqrt(d1_sq) / T(snap_search_range_));
            T d2_norm = (d2_sq < T(1e-9)) ? (d2_sq / T(snap_trig_th_)) : (ceres::sqrt(d2_sq) / T(snap_trig_th_));
            snapping_loss = (d1_norm * (T(1.0) - d2_norm) + d2_norm);
        } else {
            snapping_loss = coast_on_no_snap_ ? T(0.0) : T(1.0);
        }

        return T(w_normal) * normal_loss + T(w_snap) * snapping_loss;
    }

    template <typename T>
    bool operator()(const T* const pA, const T* const pB1, const T* const pB2, const T* const pC, T* residual) const {
        residual[0] = T(0.0);
        int normal_axis = 2 - plane_idx;
        T a_coord = pA[normal_axis];
        T b1_rel = pB1[normal_axis] - a_coord;
        T b2_rel = pB2[normal_axis] - a_coord;
        T c_rel = pC[normal_axis] - a_coord;
        if ((b1_rel > T(0) && b2_rel > T(0) && c_rel > T(0)) ||
            (b1_rel < T(0) && b2_rel < T(0) && c_rel < T(0))) {
            return true;
        }
        const T* pBn = nullptr;
        T bn_rel;
        if (ceres::abs(c_rel) < T(1e-9)) {
            if (ceres::abs(b1_rel) > T(1e-9)) { pBn = pB1; bn_rel = b1_rel; }
            else if (ceres::abs(b2_rel) > T(1e-9)) { pBn = pB2; bn_rel = b2_rel; }
        } else {
            if (c_rel > T(0)) {
                if (b1_rel <= T(0)) { pBn = pB1; bn_rel = b1_rel; }
                else if (b2_rel <= T(0)) { pBn = pB2; bn_rel = b2_rel; }
            } else {
                if (b1_rel >= T(0)) { pBn = pB1; bn_rel = b1_rel; }
                else if (b2_rel >= T(0)) { pBn = pB2; bn_rel = b2_rel; }
            }
        }
        if (pBn == nullptr) return true;
        T denominator = bn_rel - c_rel;
        if (ceres::abs(denominator) < T(1e-9)) return true;
        T t = -c_rel / denominator;
        T pE[3];
        for (int i = 0; i < 3; ++i) pE[i] = pC[i] + t * (pBn[i] - pC[i]);

        T pA_2d[2] = {pA[0], pA[1]};
        T pE_2d[2] = {pE[0], pE[1]};
        const double scale = normal_grid_volume.coordinateScale();
        if (scale != 1.0) {
            pA_2d[0] *= T(scale); pA_2d[1] *= T(scale);
            pE_2d[0] *= T(scale); pE_2d[1] *= T(scale);
        }

        cv::Point3f query_point(val(pA[0]), val(pA[1]), val(pA[2]));
        auto grid_ptr = normal_grid_volume.query_nearest(query_point, plane_idx);
        if (!grid_ptr) return true;

        T interpolated_loss = invert_dir
            ? calculate_loss(pE_2d, pA_2d, grid_ptr)
            : calculate_loss(pA_2d, pE_2d, grid_ptr);

        double v1[3], v2[3];
        for (int i = 0; i < 3; ++i) {
            v1[i] = val(pBn[i]) - val(pA[i]);
            v2[i] = val(pBn[i]) - val(pC[i]);
        }
        double cp[3] = {
            v1[1] * v2[2] - v1[2] * v2[1],
            v1[2] * v2[0] - v1[0] * v2[2],
            v1[0] * v2[1] - v1[1] * v2[0]
        };
        double cp_len_sq = cp[0] * cp[0] + cp[1] * cp[1] + cp[2] * cp[2];
        double cp_len = std::sqrt(cp_len_sq);
        if (cp_len_sq < 1e-18) return true;
        cp[0] /= cp_len; cp[1] /= cp_len; cp[2] /= cp_len;
        double w_z = 1.0 - cp[2] * cp[2];
        residual[0] = interpolated_loss * T(0.5 * w_z);
        return true;
    }
};

EvalOut eval_cost_fn(ceres::CostFunction& cf, const Quad& q) {
    EvalOut out{};
    const double* params[4] = {q[0].data(), q[1].data(), q[2].data(), q[3].data()};
    double* jacs[4] = {out.data() + 1, out.data() + 4, out.data() + 7, out.data() + 10};
    REQUIRE(cf.Evaluate(params, out.data(), jacs));
    for (double v : out) {
        REQUIRE(std::isfinite(v));
    }
    return out;
}

void build_test_volume(const fs::path& root) {
    fs::create_directories(root / "xy");
    fs::create_directories(root / "xz");
    fs::create_directories(root / "yz");
    {
        std::ofstream meta(root / "metadata.json");
        meta << "{\"sparse-volume\":1,\"spiral-step\":20.0}\n";
    }

    // Slice 10: rich geometry including:
    //  - smooth horizontal sheet near y=105
    //  - diagonal fork / bridge segment (tests max_snap_seg_turn_cos filtering)
    //  - degenerate zero-length segment (110, 108) -> (110, 108)
    //  - long polyline that exits and re-enters query_radius_ (tests sub-path splitting)
    vc::core::util::GridStore s10(cv::Rect(0, 0, 512, 512), 16);
    s10.add({{60, 105}, {85, 105}, {100, 105}, {112, 105}, {128, 105}, {150, 105}});
    s10.add({{100, 105}, {112, 118}, {125, 130}}); // tilted bridge
    s10.add({{104, 108}, {110, 108}, {110, 108}, {120, 108}}); // zero-length segment in middle
    s10.add({{95, 95}, {110, 96}, {180, 96}, {250, 96}, {250, 115}, {180, 114}, {115, 114}, {98, 114}}); // exits & re-enters ROI
    s10.add({{300, 300}, {315, 302}, {330, 305}}); // distant path (for path cache miss transition)
    s10.save((root / "xy" / "000010.grid").string());

    // Slice 30: vertical-ish sheet for slice-transition cache invalidation tests
    vc::core::util::GridStore s30(cv::Rect(0, 0, 512, 512), 16);
    s30.add({{102, 70}, {102, 95}, {102, 110}, {102, 140}});
    s30.add({{110, 80}, {110, 80}, {115, 105}, {120, 130}}); // degenerate start + tilted
    s30.save((root / "xy" / "000030.grid").string());
}

Quad make_quad(double x, double y, double z, double dx = 12.0, double dy = 0.4) {
    return {{
        {x, y, z},
        {x + dx, y + dy, z - 2.0},
        {x + dx * 0.5, y + 6.0, z + 2.5},
        {x + dx, y + dy, z + 2.0}
    }};
}

} // namespace

TEST_CASE("NormalConstraintPlane cached segments match reference bit-for-bit across configs and degenerate segments") {
    TempDir tmp;
    const fs::path root = tmp.path / "grids";
    build_test_volume(root);

    vc::core::util::NormalGridVolume volume(root.string(), 0);

    const std::vector<Quad> quads = {
        make_quad(100.0, 105.0, 10.0),          // directly on sheet + near bridge + near zero-len seg
        make_quad(100.2, 105.3, 10.0),          // tiny move: path cache HIT + snap cache HIT
        make_quad(102.5, 106.2, 10.0),          // medium move (>1px, <16px): path cache HIT + snap cache MISS
        make_quad(105.0, 108.0, 10.0, 10.0, 2.0), // angled edge near zero-len segment
        make_quad(302.0, 300.5, 10.0),          // large move (>16px): path cache MISS
        make_quad(102.0, 100.0, 30.0, 1.0, 12.0), // slice change (z=30)
        make_quad(100.0, 105.0, 10.0),          // slice return (z=10)
        make_quad(450.0, 450.0, 10.0),          // empty region (no nearby paths)
    };

    for (bool direction_aware : {false, true}) {
        for (double w_snap : {0.0, 1.0}) {
            for (double turn_cos : {-1.0, 0.7}) {
                for (bool invert_dir : {false, true}) {
                    for (bool coast_on_no_snap : {false, true}) {
                        if (w_snap == 0.0 && coast_on_no_snap) continue;

                        // Compare cold-start bit-exactness on every quad against reference
                        for (size_t qi = 0; qi < quads.size(); ++qi) {
                            std::unique_ptr<ceres::CostFunction> actual(
                                NormalConstraintPlane::Create(
                                    volume, 0, 1.0, w_snap, direction_aware,
                                    -1, -1, invert_dir, 16.0, turn_cos, coast_on_no_snap, 4.0));
                            std::unique_ptr<ceres::CostFunction> ref(
                                new ceres::AutoDiffCostFunction<ReferenceNormalConstraintPlane, 1, 3, 3, 3, 3>(
                                    new ReferenceNormalConstraintPlane{
                                        volume, 0, 1.0, w_snap, direction_aware,
                                        invert_dir, 16.0, turn_cos, coast_on_no_snap, 4.0}));

                            const EvalOut a = eval_cost_fn(*actual, quads[qi]);
                            const EvalOut r = eval_cost_fn(*ref, quads[qi]);
                            for (int k = 0; k < 13; ++k) {
                                INFO("qi=" << qi << " k=" << k
                                     << " dir=" << direction_aware
                                     << " w_snap=" << w_snap
                                     << " turn_cos=" << turn_cos
                                     << " invert=" << invert_dir
                                     << " coast=" << coast_on_no_snap);
                                CHECK(double_bits(a[k]) == double_bits(r[k]));
                            }
                        }

                        // Also verify stateful cache-hit/miss sequence matches cold evaluations
                        // on path-cache hit (small perturbation) and path-cache miss / slice transitions.
                        std::unique_ptr<ceres::CostFunction> stateful(
                            NormalConstraintPlane::Create(
                                volume, 0, 1.0, w_snap, direction_aware,
                                -1, -1, invert_dir, 16.0, turn_cos, coast_on_no_snap, 4.0));

                        // Sequence: miss(q0) -> hit(q0) -> hit(q1) -> snap-miss(q2) -> path-miss(q4) -> slice-miss(q5) -> slice-return(q6) -> empty(q7)
                        const std::vector<size_t> seq = {0, 0, 1, 2, 4, 5, 6, 7};
                        for (size_t idx : seq) {
                            const EvalOut s = eval_cost_fn(*stateful, quads[idx]);
                            // On exact same pose (0->0), large jump (4), slice change (5), slice return (6), empty (7),
                            // and whenever snap cache is bypassed or inactive, stateful must match cold bit-for-bit.
                            if (idx == 0 || idx == 4 || idx == 5 || idx == 6 || idx == 7 ||
                                w_snap == 0.0 || turn_cos > -0.99) {
                                std::unique_ptr<ceres::CostFunction> cold(
                                    NormalConstraintPlane::Create(
                                        volume, 0, 1.0, w_snap, direction_aware,
                                        -1, -1, invert_dir, 16.0, turn_cos, coast_on_no_snap, 4.0));
                                const EvalOut c = eval_cost_fn(*cold, quads[idx]);
                                for (int k = 0; k < 13; ++k) {
                                    CHECK(double_bits(s[k]) == double_bits(c[k]));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

TEST_CASE("NormalConstraintPlane direct double evaluation matches reference bit-for-bit") {
    TempDir tmp;
    const fs::path root = tmp.path / "grids";
    build_test_volume(root);

    vc::core::util::NormalGridVolume volume(root.string(), 0);
    const Quad q = make_quad(100.0, 105.0, 10.0);

    for (bool direction_aware : {false, true}) {
        for (double w_snap : {0.0, 1.0}) {
            for (double turn_cos : {-1.0, 0.7}) {
                NormalConstraintPlane actual(volume, 0, 1.0, w_snap, direction_aware,
                                             -1, -1, false, 16.0, turn_cos, false, 4.0);
                ReferenceNormalConstraintPlane ref{volume, 0, 1.0, w_snap, direction_aware,
                                                   false, 16.0, turn_cos, false, 4.0};
                double a_res = 0.0, r_res = 0.0;
                REQUIRE(actual.operator()<double>(q[0].data(), q[1].data(), q[2].data(), q[3].data(), &a_res));
                REQUIRE(ref.operator()<double>(q[0].data(), q[1].data(), q[2].data(), q[3].data(), &r_res));
                CHECK(double_bits(a_res) == double_bits(r_res));
            }
        }
    }
}
