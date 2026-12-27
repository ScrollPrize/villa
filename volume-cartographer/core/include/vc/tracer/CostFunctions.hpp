#pragma once
#include <vc_reader/grid.hpp>

#include <iostream>
#include "vc/core/util/NormalGridVolume.hpp"
#include "vc/core/util/GridStore.hpp"

#include <opencv2/core/mat.hpp>

#include "ceres/ceres.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <utility>


static double  val(const double &v) { return v; }
template <typename JetT>
double  val(const JetT &v) { return v.a; }

struct DistLoss {
    DistLoss(float dist, float w) : _d(dist), _w(w) {};
    template <typename T>
    bool operator()(const T* const a, const T* const b, T* residual) const {
        if (val(a[0]) == -1 && val(a[1]) == -1 && val(a[2]) == -1) {
            residual[0] = T(0);
            std::cout << "invalid DistLoss CORNER" << std::endl;
            return true;
        }
        if (val(b[0]) == -1 && val(b[1]) == -1 && val(b[2]) == -1) {
            residual[0] = T(0);
            std::cout << "invalid DistLoss CORNER" << std::endl;
            return true;
        }

        T d[3];
        d[0] = a[0] - b[0];
        d[1] = a[1] - b[1];
        d[2] = a[2] - b[2];

        T dist_sq = d[0]*d[0] + d[1]*d[1] + d[2]*d[2];
        const T d_sq = T(_d) * T(_d);

        if (dist_sq <= T(0)) {
            residual[0] = T(_w)*(d[0]*d[0] + d[1]*d[1] + d[2]*d[2] - T(1));
        }
        else {
            const T dist = sqrt(dist_sq);
            if (dist_sq < d_sq)
                residual[0] = T(_w)*(T(_d)/dist - T(1));
            else
                residual[0] = T(_w)*(dist/T(_d) - T(1));
        }

        return true;
    }

    double _d;
    double _w;

    static ceres::CostFunction* Create(float d, float w = 1.0)
    {
        return new ceres::AutoDiffCostFunction<DistLoss, 1, 3, 3>(new DistLoss(d, w));
    }
};

struct DistLoss2D {
    DistLoss2D(float dist, float w) : _d(dist), _w(w) {};
    template <typename T>
    bool operator()(const T* const a, const T* const b, T* residual) const {
        if (val(a[0]) == -1 && val(a[1]) == -1 && val(a[2]) == -1) {
            residual[0] = T(0);
            std::cout << "invalid DistLoss2D CORNER" << std::endl;
            return true;
        }
        if (val(b[0]) == -1 && val(b[1]) == -1 && val(b[2]) == -1) {
            residual[0] = T(0);
            std::cout << "invalid DistLoss2D CORNER" << std::endl;
            return true;
        }

        T d[2];
        d[0] = a[0] - b[0];
        d[1] = a[1] - b[1];

        T dist_sq = d[0]*d[0] + d[1]*d[1];
        const T d_sq = T(_d) * T(_d);

        if (dist_sq <= T(0)) {
            residual[0] = T(_w)*(d[0]*d[0] + d[1]*d[1] - T(1));
            std::cout << "uhohh" << std::endl;
        }
        else {
            const T dist = sqrt(dist_sq);
            if (dist_sq < d_sq)
                residual[0] = T(_w)*(T(_d)/(dist+T(1e-2)) - T(1));
            else
                residual[0] = T(_w)*(dist/T(_d) - T(1));
        }

        return true;
    }

    double _d;
    double _w;

    static ceres::CostFunction* Create(float d, float w = 1.0)
    {
        if (d == 0)
            throw std::runtime_error("dist can't be zero for DistLoss2D");
        return new ceres::AutoDiffCostFunction<DistLoss2D, 1, 2, 2>(new DistLoss2D(d, w));
    }
};

struct StraightLoss {
    StraightLoss(float w, double cos_th = kStraightAngleCosThreshold) : _w(w), _cos_th(cos_th) {};
    static constexpr double kStraightAngleCosThreshold = 0.86602540378443864676; // cos(30°); deviations beyond 30° incur penalty
    template <typename T>
    bool operator()(const T* const a, const T* const b, const T* const c, T* residual) const {
        T d1[3], d2[3];
        d1[0] = b[0] - a[0];
        d1[1] = b[1] - a[1];
        d1[2] = b[2] - a[2];
        
        d2[0] = c[0] - b[0];
        d2[1] = c[1] - b[1];
        d2[2] = c[2] - b[2];
        
        T l1_sq = d1[0]*d1[0] + d1[1]*d1[1] + d1[2]*d1[2];
        T l2_sq = d2[0]*d2[0] + d2[1]*d2[1] + d2[2]*d2[2];
        if (l1_sq <= T(1e-24) || l2_sq <= T(1e-24)) {
            residual[0] = T(0);
            return true;
        }

        T dot = (d1[0]*d2[0] + d1[1]*d2[1] + d1[2]*d2[2])/(sqrt(l1_sq)*sqrt(l2_sq));
        

        if (dot <= T(_cos_th)) {
            T penalty = T(_cos_th)-dot;
            residual[0] = T(_w)*(T(1)-dot) + T(_w*8)*penalty*penalty;
        } else
            residual[0] = T(_w)*(T(1)-dot);

        return true;
    }

    float _w;
    double _cos_th;

    static ceres::CostFunction* Create(float w = 1.0, double cos_th = kStraightAngleCosThreshold)
    {
        return new ceres::AutoDiffCostFunction<StraightLoss, 1, 3, 3, 3>(new StraightLoss(w, cos_th));
    }
};

struct NormalOffsetPriorLoss {
    NormalOffsetPriorLoss(const cv::Vec3d& p_pred, const cv::Vec3d& n_ref, double deadzone, double w)
        : _p(p_pred), _n(n_ref), _deadzone(deadzone), _w(w) {}
    template <typename T>
    bool operator()(const T* const p, T* residual) const {
        T dx = p[0] - T(_p[0]);
        T dy = p[1] - T(_p[1]);
        T dz = p[2] - T(_p[2]);
        T signed_n = dx * T(_n[0]) + dy * T(_n[1]) + dz * T(_n[2]);
        T abs_n = ceres::abs(signed_n);
        // Keep a small inner restoring slope inside the deadzone so slight in-plane
        // compression in DIST cannot buckle a flat candidate out of plane from RNG jitter.
        const T inner = T(0.1 * _w) * signed_n;
        if (abs_n <= T(_deadzone)) {
            residual[0] = inner;
        } else {
            const T sign = (signed_n >= T(0.0)) ? T(1.0) : T(-1.0);
            residual[0] = inner + sign * T(_w) * (abs_n - T(_deadzone));
        }
        return true;
    }
    cv::Vec3d _p;
    cv::Vec3d _n;
    double _deadzone;
    double _w;
    static ceres::CostFunction* Create(const cv::Vec3d& p_pred, const cv::Vec3d& n_ref, double deadzone, double w) {
        return new ceres::AutoDiffCostFunction<NormalOffsetPriorLoss, 1, 3>(
            new NormalOffsetPriorLoss(p_pred, n_ref, deadzone, w));
    }
};

struct StraightLoss2D {
    StraightLoss2D(float w) : _w(w) {};
    template <typename T>
    bool operator()(const T* const a, const T* const b, const T* const c, T* residual) const {
        T d1[2], d2[2];
        d1[0] = b[0] - a[0];
        d1[1] = b[1] - a[1];

        d2[0] = c[0] - b[0];
        d2[1] = c[1] - b[1];

        T l1_sq = d1[0]*d1[0] + d1[1]*d1[1];
        T l2_sq = d2[0]*d2[0] + d2[1]*d2[1];

        if (l1_sq <= T(0) || l2_sq <= T(0)) {
            residual[0] = T(_w)*((d1[0]*d1[0] + d1[1]*d1[1])*(d2[0]*d2[0] + d2[1]*d2[1]) - T(1));
            std::cout << "uhohh2" << std::endl;
            return true;
        }

        T dot = (d1[0]*d2[0] + d1[1]*d2[1])/(sqrt(l1_sq)*sqrt(l2_sq));

        residual[0] = T(_w)*(T(1)-dot);

        return true;
    }

    float _w;

    static ceres::CostFunction* Create(float w = 1.0)
    {
        return new ceres::AutoDiffCostFunction<StraightLoss2D, 1, 2, 2, 2>(new StraightLoss2D(w));
    }
};

struct SurfaceLossD : ceres::SizedCostFunction<3, 3, 2> {
    SurfaceLossD(std::shared_ptr<const vcr::grid::Surface> surface, float weight)
        : surface_(std::move(surface)), weight_(weight) {}

    // Parameter locations are row, column; native sampling takes column, row.
    bool Evaluate(double const* const* parameters, double* residual, double** jacobians) const override {
        const float xy[]{float(parameters[1][1]), float(parameters[1][0])};
        float point[3], du[3], dv[3];
        surface_->pointsAt(xy, 1, point, nullptr, du, dv);
        std::fill_n(residual, 3, 0.);
        if (jacobians) {
            if (jacobians[0]) std::fill_n(jacobians[0], 9, 0.);
            if (jacobians[1]) std::fill_n(jacobians[1], 6, 0.);
        }
        if (!std::isfinite(point[0])) return true;
        for (int axis = 0; axis < 3; ++axis) {
            residual[axis] = weight_ * (double(point[axis]) - parameters[0][axis]);
            if (jacobians) {
                if (jacobians[0]) jacobians[0][axis * 3 + axis] = -weight_;
                if (jacobians[1]) {
                    jacobians[1][axis * 2] = weight_ * dv[axis];
                    jacobians[1][axis * 2 + 1] = weight_ * du[axis];
                }
            }
        }
        return true;
    }
    static ceres::CostFunction* Create(std::shared_ptr<const vcr::grid::Surface> surface, float weight = 1) {
        return new SurfaceLossD(std::move(surface), weight);
    }
private:
    std::shared_ptr<const vcr::grid::Surface> surface_;
    double weight_;
};

struct LinChkDistLoss {
    LinChkDistLoss(const cv::Vec2d &p, float w) : _p(p), _w(w) {};
    template <typename T>
    bool operator()(const T* const p, T* residual) const {
        using std::abs;
        T a = abs(p[0]-T(_p[0]));
        T b = abs(p[1]-T(_p[1]));
        if (a > T(0))
            residual[0] = T(_w)*sqrt(a);
        else
            residual[0] = T(0);

        if (b > T(0))
            residual[1] = T(_w)*sqrt(b);
        else
            residual[1] = T(0);

        return true;
    }

    cv::Vec2d _p;
    float _w;

    static ceres::CostFunction* Create(const cv::Vec2d &p, float w = 1.0)
    {
        return new ceres::AutoDiffCostFunction<LinChkDistLoss, 2, 2>(new LinChkDistLoss(p, w));
    }

};

struct ZLocationLoss : ceres::SizedCostFunction<1, 2> {
    ZLocationLoss(std::shared_ptr<const vcr::grid::Surface> surface, float z, float weight)
        : surface_(std::move(surface)), z_(z), weight_(weight) {}
    bool Evaluate(double const* const* parameters, double* residual, double** jacobians) const override {
        const float xy[]{float(parameters[0][1]), float(parameters[0][0])};
        float point[3], du[3], dv[3];
        surface_->pointsAt(xy, 1, point, nullptr, du, dv);
        const bool valid = std::isfinite(point[0]);
        residual[0] = valid ? weight_ * (double(point[2]) - z_) : 0.;
        if (jacobians && jacobians[0]) {
            jacobians[0][0] = valid ? weight_ * dv[2] : 0.;
            jacobians[0][1] = valid ? weight_ * du[2] : 0.;
        }
        return true;
    }
    static ceres::CostFunction* Create(std::shared_ptr<const vcr::grid::Surface> surface, float z, float weight = 1) {
        return new ZLocationLoss(std::move(surface), z, weight);
    }
private:
    std::shared_ptr<const vcr::grid::Surface> surface_;
    double z_, weight_;
};

/**
 * @brief Ceres cost function to enforce that the surface normal aligns with precomputed normal grids.
 *
 * The loss is applied per corner of each quad and per Cartesian plane (XY, XZ, YZ).
 * For each quad (A, B1, B2, C), the loss is calculated relative to an imaginary plane P
 * that is one of the Cartesian planes shifted to pass through the base point A.
 *
 * 1.  The loss is skipped (residual set to 0) if all points of the quad lie on the same side of P.
 * 2.  The side of the opposing point C relative to P determines which side point (B1 or B2) is used.
 *     We select the side point Bn that is on the opposite side of P from C.
 * 3.  The intersection point E of the line segment C-Bn with the plane P is calculated.
 * 4.  The loss is then computed using the 2D normal constraint logic between the projected point A
 *     (with the coordinate defining P removed) and the projected intersection point E.
 * 5.  The final residual is weighted by the angle between the plane defined by (A, Bn, C) and
 *     the Cartesian plane P. The weight is 1 for a 90-degree angle and 0 for a 0-degree angle.
 */
struct NormalConstraintPlane {
    const vc::core::util::NormalGridVolume& normal_grid_volume;
    const int plane_idx; // 0: XY, 1: XZ, 2: YZ
    const double w_normal;
    const double w_snap;
    const int z_min;
    const int z_max;
    bool invert_dir;
 
     // Keyed by the slice's identity (volume and slice index; the plane is
     // fixed per functor), not by the GridStore object: the grid cache may
     // evict and reload a slice at any time, and the reloaded store holds the
     // same immutable data. Keying by object made results depend on eviction
     // timing, so they changed with the cache budget and between multithreaded
     // runs.
     template<typename T>
     struct PointPairCache {
         cv::Point2f p1_ = {-1, -1}, p2_ = {-1, -1};
         T payload_;
         const vc::core::util::NormalGridVolume* grid_source = nullptr;
         int slice_idx = -1;
         // The slice store's generation() when the payload was read: a slice
         // read a part at a time changes it when its answers may change (a
         // failed read), so the payload is read again. A slice evicted and
         // reloaded unchanged starts again where it was (generation 0), so its
         // results stay the same whenever eviction happens.
         uint64_t grid_generation = 0;

         bool valid(const cv::Point2f& p1, const cv::Point2f& p2, float th, const vc::core::util::NormalGridVolume* current_grid_source, int current_slice, uint64_t current_generation) const {
             if (grid_source == nullptr || grid_source != current_grid_source || slice_idx != current_slice) return false;
             if (grid_generation != current_generation) return false;
             cv::Point2f d1 = p1 - p1_;
             cv::Point2f d2 = p2 - p2_;
             return (d1.dot(d1) + d2.dot(d2)) < th * th;
         }

         const T& get() const { return payload_; }

         void put(const cv::Point2f& p1, const cv::Point2f& p2, T payload, const vc::core::util::NormalGridVolume* new_grid_source, int current_slice, uint64_t generation) {
             // `generation`: the store's generation() read before the payload's query.
             p1_ = p1;
             p2_ = p2;
             payload_ = std::move(payload);
             grid_source = new_grid_source;
             slice_idx = current_slice;
             grid_generation = generation;
         }
     };

     // Caching for nearby paths with precomputed segment geometry.
     // Hot normal-loss fields are stored in a compact 16-byte array (4 segments
     // per 64-byte cache line) separate from snapping-only geometry.
     struct CachedNormalSegment {
         float mid_x;
         float mid_y;
         float normal_x;
         float normal_y;
     };
     struct CachedSnapSegment {
         cv::Point2f p_a;
         cv::Point2f p_b;
         cv::Point2f ab;
         float ab_len_sq;
         float mid_x;
         float mid_y;
         float t2_x;
         float t2_y;
         float n2_x;
         float n2_y;
         float seg2_len;
     };
     struct PathCachePayload {
         std::vector<CachedNormalSegment> normal_segments;
         std::vector<CachedSnapSegment> snap_segments;
         std::vector<size_t> path_offsets;
         bool empty() const { return normal_segments.empty(); }
     };
     mutable std::array<PointPairCache<PathCachePayload>, 2> path_caches_;
 
     // Caching for snapping loss results
     struct SnapLossPayload {
         int best_path_idx = -1;
         int best_seg_idx = -1;
         bool best_is_next = false;
     };
     mutable std::array<PointPairCache<SnapLossPayload>, 2> snap_loss_caches_;
 
     const float cache_radius_normal_ = 16.0f;
     const float cache_radius_snap_ = 1.0f;
     const float roi_radius_ = 64.0f;
     const float query_radius_ = roi_radius_ + 16.0f;
     const double snap_trig_th_;
     const double snap_search_range_;
     const double max_snap_seg_turn_cos_;
     const bool coast_on_no_snap_;
 
     NormalConstraintPlane(const vc::core::util::NormalGridVolume& normal_grid_volume,
                           int plane_idx,
                           double w_normal,
                           double w_snap,
                           bool direction_aware = false,
                           int z_min = -1,
                           int z_max = -1,
                           bool invert_dir = false,
                           double snap_search_range = 16.0,
                           double max_snap_seg_turn_cos = -1.0,
                           bool coast_on_no_snap = false,
                           double snap_trig_th = 4.0)
         : normal_grid_volume(normal_grid_volume),
           plane_idx(plane_idx),
           w_normal(w_normal),
           w_snap(w_snap),
           z_min(z_min),
           z_max(z_max),
           invert_dir(invert_dir),
           snap_trig_th_(snap_trig_th),
           snap_search_range_(snap_search_range),
           max_snap_seg_turn_cos_(max_snap_seg_turn_cos),
           coast_on_no_snap_(coast_on_no_snap),
           direction_aware_(direction_aware) {}

    template <typename T>
    bool operator()(const T* const pA, const T* const pB1, const T* const pB2, const T* const pC, T* residual) const {
        residual[0] = T(0.0);

        // Use consistent XYZ indexing. plane_idx 0=XY (normal Z), 1=XZ (normal Y), 2=YZ (normal X)
        int normal_axis = 2 - plane_idx;
        T a_coord = pA[normal_axis];

        T b1_rel = pB1[normal_axis] - a_coord;
        T b2_rel = pB2[normal_axis] - a_coord;
        T c_rel = pC[normal_axis] - a_coord;

        // Skip if all points are on the same side of the plane P through A.
        if ((b1_rel > T(0) && b2_rel > T(0) && c_rel > T(0)) ||
            (b1_rel < T(0) && b2_rel < T(0) && c_rel < T(0))) {
            return true;
        }

        const T* pBn = nullptr;
        T bn_rel;

        // Choose Bn.
        if (ceres::abs(c_rel) < T(1e-9)) { // If C is on the plane...
            // ...choose a B that is not on the plane.
            //TODO choose the large one!
            if (ceres::abs(b1_rel) > T(1e-9)) { pBn = pB1; bn_rel = b1_rel; }
            else if (ceres::abs(b2_rel) > T(1e-9)) { pBn = pB2; bn_rel = b2_rel; }
        } else { // If C is not on the plane...
            // ...choose a B on the opposite side of C (inclusive).
            if (c_rel > T(0)) {
                if (b1_rel <= T(0)) { pBn = pB1; bn_rel = b1_rel; }
                else if (b2_rel <= T(0)) { pBn = pB2; bn_rel = b2_rel; }
            } else { // c_rel < T(0)
                if (b1_rel >= T(0)) { pBn = pB1; bn_rel = b1_rel; }
                else if (b2_rel >= T(0)) { pBn = pB2; bn_rel = b2_rel; }
            }
        }

        if (pBn == nullptr) {
            return true; // C is on the plane, or B1/B2 are on the same side as C.
        }

        // Intersection of segment C-Bn with plane P.
        T denominator = bn_rel - c_rel;
        if (ceres::abs(denominator) < T(1e-9)) {
            return true; // Avoid division by zero if segment is parallel to plane.
        }
        T t = -c_rel / denominator;
        T pE[3];
        for (int i = 0; i < 3; ++i) {
            pE[i] = pC[i] + t * (pBn[i] - pC[i]);
        }

        // Project A and E onto the 2D plane.
        T pA_2d[2], pE_2d[2];
        int coord_idx = 0;
        if (plane_idx == 0) { // XY plane
            pA_2d[0] = pA[0]; pA_2d[1] = pA[1];
            pE_2d[0] = pE[0]; pE_2d[1] = pE[1];
        } else if (plane_idx == 1) { // XZ plane
            pA_2d[0] = pA[0]; pA_2d[1] = pA[2];
            pE_2d[0] = pE[0]; pE_2d[1] = pE[2];
        } else { // YZ plane
            pA_2d[0] = pA[1]; pA_2d[1] = pA[2];
            pE_2d[0] = pE[1]; pE_2d[1] = pE[2];
        }
        const double grid_coordinate_scale = normal_grid_volume.coordinateScale();
        if (grid_coordinate_scale != 1.0) {
            pA_2d[0] *= grid_coordinate_scale;
            pA_2d[1] *= grid_coordinate_scale;
            pE_2d[0] *= grid_coordinate_scale;
            pE_2d[1] *= grid_coordinate_scale;
        }

        // Query the normal grids.
        //FIXME query in middle!
        cv::Point3f query_point(val(pA[0]), val(pA[1]), val(pA[2]));

        if (z_min != -1 && query_point.z < z_min) return true;
        if (z_max != -1 && query_point.z > z_max) return true;
        // Once a read has failed for good the patch is not saved (tracer() refuses
        // it), so no more grids are read for it: in an outage, retrying every
        // evaluation would only delay that answer.
        if (normal_grid_volume.readFailures()) return true;

        // auto grid_query = normal_grid_volume.query(query_point, plane_idx);
        // if (!grid_query) {
        //     return true;
        // }

        // Calculate normal loss for both grid planes and interpolate.
        // T loss1 = calculate_normal_snapping_loss(pA_2d, pE_2d, grid_query->grid1, 0);
        // T loss2 = calculate_normal_snapping_loss(pA_2d, pE_2d, grid_query->grid2, 1);
        // T interpolated_loss = (T(1.0) - T(grid_query->weight)) * loss1 + T(grid_query->weight) * loss2;

        auto grid_ptr = normal_grid_volume.query_nearest(query_point, plane_idx);
        if (!grid_ptr)
            return true;
        const int grid_slice = normal_grid_volume.nearest_slice_index(query_point, plane_idx);

        T interpolated_loss;
        if (invert_dir)
            interpolated_loss = calculate_normal_snapping_loss(pE_2d, pA_2d, grid_ptr, grid_slice, 0);
        else
            interpolated_loss = calculate_normal_snapping_loss(pA_2d, pE_2d, grid_ptr, grid_slice, 0);

        // Calculate angular weight.
        double v1[3], v2[3];
        for(int i=0; i<3; ++i) {
            v1[i] = val(pBn[i]) - val(pA[i]);
            v2[i] = val(pBn[i]) - val(pC[i]);
        }

        double cross_product[3] = {
            v1[1] * v2[2] - v1[2] * v2[1],
            v1[2] * v2[0] - v1[0] * v2[2],
            v1[0] * v2[1] - v1[1] * v2[0]
        };

        double cross_len_sq = cross_product[0]*cross_product[0] + cross_product[1]*cross_product[1] + cross_product[2]*cross_product[2];
        double cross_len = std::sqrt(cross_len_sq);

        if (cross_len_sq < 1e-18) return true;

        cross_product[0] /= cross_len;
        cross_product[1] /= cross_len;
        cross_product[2] /= cross_len;

        double w_x = 1 - cross_product[0] * cross_product[0];
        double w_y = 1 - cross_product[1] * cross_product[1];
        double w_z = 1 - cross_product[2] * cross_product[2];

        double angle_weight;
        if (plane_idx == 0) angle_weight = 0.5 * w_z ; // XY plane
        else if (plane_idx == 1) angle_weight = 0.5 * w_y; // XZ plane
        else angle_weight = 0.5 * w_x; // YZ plane

        residual[0] = interpolated_loss * angle_weight;

        return true;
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
        const double ab_x = static_cast<double>(b.x - a.x);
        const double ab_y = static_cast<double>(b.y - a.y);
        const double ax = static_cast<double>(a.x);
        const double ay = static_cast<double>(a.y);
        const T ap_x = p[0] - ax;
        const T ap_y = p[1] - ay;

        const double ab_len_sq = ab_x * ab_x + ab_y * ab_y;
        if (ab_len_sq < 1e-9) {
            return ap_x * ap_x + ap_y * ap_y;
        }
        T t = (ap_x * ab_x + ap_y * ab_y) / ab_len_sq;

        // Clamping t using conditionals that are safe for Jets
        if (t < T(0.0)) t = T(0.0);
        if (t > T(1.0)) t = T(1.0);

        const T proj_x = ax + t * ab_x;
        const T proj_y = ay + t * ab_y;

        const T dx = p[0] - proj_x;
        const T dy = p[1] - proj_y;
        return dx * dx + dy * dy;
    }

    static float point_line_dist_sq_cached(const cv::Point2f& p, const CachedSnapSegment& seg) {
        const cv::Point2f ap = p - seg.p_a;
        if (seg.ab_len_sq < 1e-9) {
            return ap.dot(ap);
        }
        float t = ap.dot(seg.ab) / seg.ab_len_sq;
        t = std::max(0.0f, std::min(1.0f, t));
        const cv::Point2f projection = seg.p_a + t * seg.ab;
        return (p - projection).dot(p - projection);
    }

    static void append_cached_segment(PathCachePayload& payload, const cv::Point2f& p_a, const cv::Point2f& p_b, const cv::Point2f& mid) {
        const cv::Point2f seg_vec = p_b - p_a;
        const float length = static_cast<float>(cv::norm(seg_vec));

        cv::Point2f tangent = seg_vec;
        if (length > 0) {
            tangent /= length;
        }
        const cv::Point2f normal(-tangent.y, tangent.x);

        const cv::Point2f t2 = (length > 1e-6f) ? (seg_vec / length) : cv::Point2f(1.0f, 0.0f);
        const cv::Point2f n2(-t2.y, t2.x);

        payload.normal_segments.push_back(CachedNormalSegment{
            mid.x, mid.y, normal.x, normal.y
        });
        payload.snap_segments.push_back(CachedSnapSegment{
            p_a, p_b,
            seg_vec, seg_vec.dot(seg_vec),
            mid.x, mid.y,
            t2.x, t2.y,
            n2.x, n2.y,
            length
        });
    }

    PathCachePayload filter_and_split_paths(const std::vector<std::shared_ptr<std::vector<cv::Point>>>& raw_paths, const cv::Point2f& p1, const cv::Point2f& p2) const {
        PathCachePayload filtered_paths;
        filtered_paths.path_offsets.push_back(0);
        const cv::Point2f p_mid = 0.5f * (p1 + p2);
        const float query_radius_sq = query_radius_ * query_radius_;

        for (const std::shared_ptr<std::vector<cv::Point>>& path_ptr : raw_paths) {
            const std::vector<cv::Point>& path = *path_ptr;
            if (path.size() < 2) continue;

            size_t sub_start = filtered_paths.normal_segments.size();
            for (size_t i = 0; i < path.size() - 1; ++i) {
                const cv::Point2f p_a(path[i]);
                const cv::Point2f p_b(path[i+1]);
                const cv::Point2f s_mid = 0.5f * (p_a + p_b);
                const float dx = p_mid.x - s_mid.x;
                const float dy = p_mid.y - s_mid.y;

                if (dx * dx + dy * dy <= query_radius_sq) {
                    append_cached_segment(filtered_paths, p_a, p_b, s_mid);
                } else if (filtered_paths.normal_segments.size() > sub_start) {
                    filtered_paths.path_offsets.push_back(filtered_paths.normal_segments.size());
                    sub_start = filtered_paths.normal_segments.size();
                }
            }
            if (filtered_paths.normal_segments.size() > sub_start) {
                filtered_paths.path_offsets.push_back(filtered_paths.normal_segments.size());
            }
        }
        return filtered_paths;
    }

    template <typename T>
    T calculate_normal_snapping_loss(const T* p1, const T* p2, const std::shared_ptr<const vc::core::util::GridStore>& current_grid, int current_slice, int grid_idx) const {
        const auto& normal_grid = *current_grid;

        T edge_vec_x = p2[0] - p1[0];
        T edge_vec_y = p2[1] - p1[1];

        T edge_len_sq = edge_vec_x * edge_vec_x + edge_vec_y * edge_vec_y;
        T edge_len = ceres::sqrt(edge_len_sq);

        T edge_normal_x = edge_vec_y / edge_len;
        T edge_normal_y = -edge_vec_x / edge_len;

        cv::Point2f p1_cv(val(p1[0]), val(p1[1]));
        cv::Point2f p2_cv(val(p2[0]), val(p2[1]));

        auto& path_cache = path_caches_[grid_idx];

        if (!path_cache.valid(p1_cv, p2_cv, cache_radius_normal_, &normal_grid_volume, current_slice, normal_grid.generation())) {
            cv::Point2f midpoint_cv = 0.5f * (p1_cv + p2_cv);
            const uint64_t generation = normal_grid.generation();
            auto raw_paths = normal_grid.get(midpoint_cv, query_radius_);
            auto filtered_paths = filter_and_split_paths(raw_paths, p1_cv, p2_cv);
            path_cache.put(p1_cv, p2_cv, std::move(filtered_paths), &normal_grid_volume, current_slice, generation);
            // Invalidate snapping cache whenever the path cache is updated
            snap_loss_caches_[grid_idx] = {};
        }
        const PathCachePayload& nearby_paths = path_cache.get();

        if (nearby_paths.empty()) {
            return T(0.0);
        }

        const cv::Point2f p_mid = 0.5f * (p1_cv + p2_cv);
        const float roi_radius_sq = roi_radius_ * roi_radius_;
        const bool filter_turn = (max_snap_seg_turn_cos_ > -0.99);
        const double edge_nx_val = val(edge_normal_x);
        const double edge_ny_val = val(edge_normal_y);

        T total_weighted_dot_loss = T(0.0);
        double total_weight = 0.0;

        for (const CachedNormalSegment& seg : nearby_paths.normal_segments) {
            const float dx = p_mid.x - seg.mid_x;
            const float dy = p_mid.y - seg.mid_y;
            float dist_sq = dx * dx + dy * dy;
            if (dist_sq > roi_radius_sq)
                continue;

            dist_sq = std::max(10.0f, dist_sq);

            const double weight_n = 1.0 / dist_sq;

            // Under merger lock, reject outlier bridge segments tilted beyond max_seg_turn_deg
            // relative to the current quad's slice normal so Y-junction bridges cannot hijack normal_loss.
            if (filter_turn) {
                const double cur_dot = std::abs(edge_nx_val * double(seg.normal_x) + edge_ny_val * double(seg.normal_y));
                if (cur_dot < max_snap_seg_turn_cos_) {
                    continue;
                }
            }

            T dot_product = edge_normal_x * double(seg.normal_x) + edge_normal_y * double(seg.normal_y);
            if (!direction_aware_) {
                dot_product = ceres::abs(dot_product);
            }

            total_weighted_dot_loss += weight_n * (1.0 - dot_product);
            total_weight += weight_n;
        }

        T normal_loss = T(0.0);
        if (total_weight > 1e-9) {
            normal_loss = total_weighted_dot_loss / total_weight;
        }

        // Snapping logic

        if (w_snap == 0.0)
            return w_normal * normal_loss;

        // Bypass snap-selection cache when turn-angle filtering is active so neither
        // cached hits nor cached misses can reuse stale edge-angle eligibility.
        const bool bypass_snap_cache = filter_turn;
        auto& snap_cache = snap_loss_caches_[grid_idx];
        if (bypass_snap_cache || !snap_cache.valid(p1_cv, p2_cv, cache_radius_snap_, &normal_grid_volume, current_slice, path_caches_[grid_idx].grid_generation)) {
            SnapLossPayload payload;
            float closest_dist_norm = std::numeric_limits<float>::max();
            const float snap_trig_th_sq = static_cast<float>(snap_trig_th_ * snap_trig_th_);
            const float snap_search_range_sq = static_cast<float>(snap_search_range_ * snap_search_range_);
            const int num_paths = static_cast<int>(nearby_paths.path_offsets.size()) - 1;

            for (int path_idx = 0; path_idx < num_paths; ++path_idx) {
                const size_t seg_begin = nearby_paths.path_offsets[path_idx];
                const size_t seg_end = nearby_paths.path_offsets[path_idx + 1];
                const int num_segs = static_cast<int>(seg_end - seg_begin);

                for (int i = 0; i < num_segs; ++i) {
                    const CachedSnapSegment& seg2 = nearby_paths.snap_segments[seg_begin + i];
                    float d2_sq = point_line_dist_sq_cached(p2_cv, seg2);
                    if (d2_sq >= snap_trig_th_sq) continue;

                    if (filter_turn) {
                        const double seg2_align = std::abs(edge_nx_val * double(seg2.n2_x) + edge_ny_val * double(seg2.n2_y));
                        if (seg2_align < max_snap_seg_turn_cos_) continue;
                    }
                    auto seg_merger_ok = [&](const CachedSnapSegment& s1) -> bool {
                        if (!filter_turn) return true;
                        if (s1.seg2_len < 1e-6f) return false;
                        const cv::Point2f t1 = (s1.seg2_len > 1e-6f)
                            ? cv::Point2f(s1.t2_x, s1.t2_y)
                            : ((s1.p_b - s1.p_a) / s1.seg2_len);
                        if (std::abs(t1.dot(cv::Point2f(seg2.t2_x, seg2.t2_y))) < max_snap_seg_turn_cos_) return false;
                        if (std::abs((cv::Point2f(s1.mid_x, s1.mid_y) - p2_cv).dot(cv::Point2f(seg2.n2_x, seg2.n2_y))) > snap_search_range_) return false;
                        return true;
                    };

                    if (i + 1 < num_segs) { // Check next segment
                        const CachedSnapSegment& next_seg = nearby_paths.snap_segments[seg_begin + i + 1];
                        if (seg_merger_ok(next_seg)) {
                            float d1_sq = point_line_dist_sq_cached(p1_cv, next_seg);
                            if (d1_sq < snap_search_range_sq) {
                                float dist_norm = 0.5f * (sqrt(d1_sq)/snap_search_range_ + sqrt(d2_sq)/snap_trig_th_);
                                if (dist_norm < closest_dist_norm) {
                                    closest_dist_norm = dist_norm;
                                    payload.best_path_idx = path_idx;
                                    payload.best_seg_idx = i;
                                    payload.best_is_next = true;
                                }
                            }
                        }
                    }
                    if (i > 0) { // Check prev segment
                        const CachedSnapSegment& prev_seg = nearby_paths.snap_segments[seg_begin + i - 1];
                        if (seg_merger_ok(prev_seg)) {
                            float d1_sq = point_line_dist_sq_cached(p1_cv, prev_seg);
                            if (d1_sq < snap_search_range_sq) {
                                float dist_norm = 0.5f * (sqrt(d1_sq)/snap_search_range_ + sqrt(d2_sq)/snap_trig_th_);
                                if (dist_norm < closest_dist_norm) {
                                    closest_dist_norm = dist_norm;
                                    payload.best_path_idx = path_idx;
                                    payload.best_seg_idx = i;
                                    payload.best_is_next = false;
                                }
                            }
                        }
                    }
                }
            }
            snap_cache.put(p1_cv, p2_cv, payload, &normal_grid_volume, current_slice, path_caches_[grid_idx].grid_generation);
        }

        const auto& snap_payload = snap_cache.get();
        T snapping_loss = T(0.0);

        if (snap_payload.best_path_idx != -1) {
            const size_t base = nearby_paths.path_offsets[snap_payload.best_path_idx];
            const CachedSnapSegment& seg2 = nearby_paths.snap_segments[base + snap_payload.best_seg_idx];
            const CachedSnapSegment& seg1 = nearby_paths.snap_segments[base + snap_payload.best_seg_idx + (snap_payload.best_is_next ? 1 : -1)];

            T d1_sq = point_line_dist_sq_differentiable(p1, seg1.p_a, seg1.p_b);
            T d2_sq = point_line_dist_sq_differentiable(p2, seg2.p_a, seg2.p_b);

            T d1_norm, d2_norm;
            if (d1_sq < T(1e-9))
                d1_norm = d1_sq / snap_search_range_;
            else
                d1_norm = ceres::sqrt(d1_sq) / snap_search_range_;

            if (d2_sq < T(1e-9))
                d2_norm = d2_sq / snap_trig_th_;
            else
                d2_norm = ceres::sqrt(d2_sq) / snap_trig_th_;

            snapping_loss = (d1_norm * (T(1.0) - d2_norm) + d2_norm);
        } else {
            snapping_loss = coast_on_no_snap_ ? T(0.0) : T(1.0); // Coast on smooth geometry when merger lock rejects fork
        }

        return w_normal * normal_loss + w_snap * snapping_loss;
    }

    static float seg_dist_sq_appx(cv::Point2f p1, cv::Point2f p2, cv::Point2f p3, cv::Point2f p4)
    {
        cv::Point2f p = 0.5*(p1+p2);
        cv::Point2f s = 0.5*(p3+p4);
        cv::Point2f d = p-s;
        return d.x*d.x+d.y*d.y;
    }

    static ceres::CostFunction* Create(const vc::core::util::NormalGridVolume& normal_grid_volume,
                                       int plane_idx,
                                       double w_normal,
                                       double w_snap,
                                       bool direction_aware = false,
                                       int z_min = -1,
                                       int z_max = -1,
                                       bool invert_dir = false,
                                       double snap_search_range = 16.0,
                                       double max_snap_seg_turn_cos = -1.0,
                                       bool coast_on_no_snap = false,
                                       double snap_trig_th = 4.0) {
        return new ceres::AutoDiffCostFunction<NormalConstraintPlane, 1, 3, 3, 3, 3>(
            new NormalConstraintPlane(normal_grid_volume, plane_idx, w_normal, w_snap, direction_aware, z_min, z_max, invert_dir,
                                      snap_search_range, max_snap_seg_turn_cos, coast_on_no_snap, snap_trig_th)
        );
    }

    bool direction_aware_;
};


struct PointsCorrectionLoss {
    PointsCorrectionLoss(std::vector<cv::Vec3f> tgts, std::vector<cv::Vec2f> grid_locs, cv::Vec2i grid_loc_int, double w)
        : tgts_(std::move(tgts)), grid_locs_(std::move(grid_locs)), grid_loc_int_(grid_loc_int), w_(w) {}

    template <typename T>
    bool operator()(T const* const* parameters, T* residuals) const {
        const T* p00 = parameters[0];
        const T* p01 = parameters[1];
        const T* p10 = parameters[2];
        const T* p11 = parameters[3];

        residuals[0] = T(0.0);
        for (size_t i = 0; i < tgts_.size(); ++i) {
            const T grid_loc[2] = {T(grid_locs_[i][0]), T(grid_locs_[i][1])};
            residuals[0] += T(w_)*calculate_residual_for_point(i, p00, p01, p10, p11, grid_loc);
        }
        return true;
    }

private:
    template <typename T>
    T calculate_residual_for_point(int point_idx, const T* const p00, const T* const p01, const T* const p10, const T* const p11, const T* const grid_loc) const {
        const cv::Vec3f& tgt_cv = tgts_[point_idx];
        T tgt[3] = {T(tgt_cv[0]), T(tgt_cv[1]), T(tgt_cv[2])};

        // T u = grid_loc[0] - T(grid_loc_int_[0]);
        // T v = grid_loc[1] - T(grid_loc_int_[1]);
        //
        // if (u < T(0.0) || u > T(1.0) || v < T(0.0) || v > T(1.0)) {
        //     return T(0.0);
        // }

        T total_residual = T(0.0);

        // Non-differentiable 2D distance weight calculation with linear falloff
        double grid_loc_val[2] = {val(grid_loc[0]), val(grid_loc[1])};
        double dx_2d = grid_loc_val[0] - grid_loc_int_[0];
        double dy_2d = grid_loc_val[1] - grid_loc_int_[1];
        double dist_2d = std::sqrt(dx_2d * dx_2d + dy_2d * dy_2d);
        double weight_2d = std::max(0.0, 1.0 - dist_2d / 2.0);

        // Corner p00 (neighbors p10, p01)
        total_residual += calculate_corner_residual(tgt, p00, p10, p01);
        // Corner p10 (neighbors p00, p11)
        total_residual += calculate_corner_residual(tgt, p10, p00, p11);
        // Corner p01 (neighbors p00, p11)
        total_residual += calculate_corner_residual(tgt, p01, p00, p11);
        // Corner p11 (neighbors p10, p01)
        total_residual += calculate_corner_residual(tgt, p11, p10, p01);

        total_residual *= T(weight_2d);

        if (dbg_) {
            std::cout << "Point " << point_idx << " | Residual: " << val(total_residual) << std::endl;
        }
        return total_residual;
    }

    template <typename T>
    T calculate_corner_residual(const T* tgt, const T* p, const T* n1, const T* n2) const {
        // Vectors from p to its neighbors
        T v1[3] = { n1[0] - p[0], n1[1] - p[1], n1[2] - p[2] };
        T v2[3] = { n2[0] - p[0], n2[1] - p[1], n2[2] - p[2] };

        // Plane normal vector (cross product)
        T normal[3];
        normal[0] = v1[1] * v2[2] - v1[2] * v2[1];
        normal[1] = v1[2] * v2[0] - v1[0] * v2[2];
        normal[2] = v1[0] * v2[1] - v1[1] * v2[0];

        T norm_len_sq = normal[0]*normal[0] + normal[1]*normal[1] + normal[2]*normal[2];
        if (norm_len_sq < T(1e-18)) return T(0.0);
        T norm_len = ceres::sqrt(norm_len_sq);
        normal[0] /= norm_len;
        normal[1] /= norm_len;
        normal[2] /= norm_len;

        // Vector from a point on the plane (p) to the target point
        T w[3] = { tgt[0] - p[0], tgt[1] - p[1], tgt[2] - p[2] };

        // Differentiable (in the point) signed distance from tgt to the plane
        T dist = normal[0] * w[0] + normal[1] * w[1] + normal[2] * w[2];

        if (dbg_)
            std::cout << "dist " << dist << std::endl;

        // Non-differentiable weight calculation
        double tgt_val[3] = {val(tgt[0]), val(tgt[1]), val(tgt[2])};
        double p_val[3] = {val(p[0]), val(p[1]), val(p[2])};
        double normal_val[3] = {val(normal[0]), val(normal[1]), val(normal[2])};
        double w_val[3] = {tgt_val[0] - p_val[0], tgt_val[1] - p_val[1], tgt_val[2] - p_val[2]};
        double dist_val = normal_val[0] * w_val[0] + normal_val[1] * w_val[1] + normal_val[2] * w_val[2];

        double proj_val[3];
        proj_val[0] = tgt_val[0] - dist_val * normal_val[0];
        proj_val[1] = tgt_val[1] - dist_val * normal_val[1];
        proj_val[2] = tgt_val[2] - dist_val * normal_val[2];

        // Calculate the 3D distance between the projected point and the corner point p
        double dx_proj = proj_val[0] - p_val[0];
        double dy_proj = proj_val[1] - p_val[1];
        double dz_proj = proj_val[2] - p_val[2];
        double dist_proj_to_corner = std::sqrt(dx_proj*dx_proj + dy_proj*dy_proj + dz_proj*dz_proj);

        // Linear falloff from 1 to 0 over a distance of 80
        double weight = std::max(0.0, 1.0 - dist_proj_to_corner / 40.0);

        if (dbg_)
            std::cout << "weight " << weight << std::endl;
        return T(weight) * ceres::abs(dist);
    }

    std::vector<cv::Vec3f> tgts_;
    std::vector<cv::Vec2f> grid_locs_;
    const cv::Vec2i grid_loc_int_;
    const double w_;
public:
    bool dbg_ = false;
};

struct SymmetricDirichletLoss {
    SymmetricDirichletLoss(double unit, double w, double eps_abs, double eps_rel)
      : _unit(unit), _du0(0.0), _du1(1.0), _dv0(1.0), _dv1(0.0),
        _w(w), _eps_abs(eps_abs), _eps_rel(eps_rel) {}

    SymmetricDirichletLoss(double unit, double du0, double du1, double dv0, double dv1,
                           double w, double eps_abs, double eps_rel)
      : _unit(unit), _du0(du0), _du1(du1), _dv0(dv0), _dv1(dv1),
        _w(w), _eps_abs(eps_abs), _eps_rel(eps_rel) {}

    template <typename T>
    bool operator()(const T* const p,    // 3D at (i,j)
                    const T* const pu,   // 3D at (i,j+1)  (u-direction)
                    const T* const pv,   // 3D at (i+1,j)  (v-direction)
                    T* residual) const
    {
        for (int i = 0; i < 3; ++i) {
            if (!std::isfinite(val(p[i])) || !std::isfinite(val(pu[i])) || !std::isfinite(val(pv[i])) ||
                val(p[i]) == -1.0 || val(pu[i]) == -1.0 || val(pv[i]) == -1.0) {
                residual[0] = T(0);
                return true;
            }
        }

        // Normalize edge vectors by expected step length to get a dimensionless Jacobian
        const T inv_unit = T(1.0) / T(_unit);
        T eu[3] = { (pu[0]-p[0])*inv_unit, (pu[1]-p[1])*inv_unit, (pu[2]-p[2])*inv_unit };
        T ev[3] = { (pv[0]-p[0])*inv_unit, (pv[1]-p[1])*inv_unit, (pv[2]-p[2])*inv_unit };

        // First fundamental form G = J^T J is 2x2 SPD with entries a,b,c
        T a = eu[0]*eu[0] + eu[1]*eu[1] + eu[2]*eu[2];
        T c = ev[0]*ev[0] + ev[1]*ev[1] + ev[2]*ev[2];
        T b = eu[0]*ev[0] + eu[1]*ev[1] + eu[2]*ev[2];
        if (!std::isfinite(val(a)) || !std::isfinite(val(b)) || !std::isfinite(val(c))) {
            residual[0] = T(0);
            return true;
        }

        const T ea = T(_du0 * _du0 + _du1 * _du1);
        const T ec = T(_dv0 * _dv0 + _dv1 * _dv1);
        const T eb = T(_du0 * _dv0 + _du1 * _dv1);
        const T e_det = ea * ec - eb * eb;
        if (val(e_det) <= 1e-12) {
            residual[0] = T(0);
            return true;
        }

        const T m00 = (ec * a - eb * b) / e_det;
        const T m11 = (-eb * b + ea * c) / e_det;
        const T m01 = (ec * b - eb * c) / e_det;
        const T m10 = (-eb * a + ea * b) / e_det;

        T trG  = m00 + m11;
        T detG = m00 * m11 - m01 * m10;
        T det_safe = detG + T(_eps_abs) + T(_eps_rel) * ceres::abs(trG);

        // E_SD(J) = tr(G) + tr(G^{-1}) ; for 2x2, tr(G^{-1}) = (a+c)/det(G)
        T E = trG + trG / det_safe;
        if (!std::isfinite(val(E))) {
            residual[0] = T(0);
            return true;
        }
        // Zero at optimum (identity metric): E - 4
        residual[0] = T(_w) * (E - T(4.0));
        return true;
    }

    static ceres::CostFunction* Create(double unit, double w = 1.0, double eps_abs = 1e-8, double eps_rel = 1e-2)
    {
        return new ceres::AutoDiffCostFunction<SymmetricDirichletLoss, 1, 3, 3, 3>(
            new SymmetricDirichletLoss(unit, w, eps_abs, eps_rel));
    }

    static ceres::CostFunction* Create(double unit,
                                       const cv::Vec2i& du,
                                       const cv::Vec2i& dv,
                                       double w = 1.0,
                                       double eps_abs = 1e-8,
                                       double eps_rel = 1e-2)
    {
        return new ceres::AutoDiffCostFunction<SymmetricDirichletLoss, 1, 3, 3, 3>(
            new SymmetricDirichletLoss(unit,
                                       static_cast<double>(du[0]),
                                       static_cast<double>(du[1]),
                                       static_cast<double>(dv[0]),
                                       static_cast<double>(dv[1]),
                                       w, eps_abs, eps_rel));
    }

    double _unit;
    double _du0;
    double _du1;
    double _dv0;
    double _dv1;
    double _w;
    double _eps_abs;
    double _eps_rel;
};
