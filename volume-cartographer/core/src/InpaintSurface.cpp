#include "vc/core/util/InpaintSurface.hpp"

#include <ceres/ceres.h>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <tuple>
#include <utility>
#include <vector>

namespace vc::core::util {

namespace {

inline bool isValid(const cv::Vec3f& p)
{
    return p[0] != -1.f
        && std::isfinite(p[0])
        && std::isfinite(p[1])
        && std::isfinite(p[2]);
}

// O(rows * cols) multi-source BFS wavefront mean fill: guarantees every
// reachable unknown cell is seeded regardless of hole radius (no 64-iteration
// cap leaving interior cells at (0,0,0)), while skipping excluded outer padding.
void diffuseFill(cv::Mat_<cv::Vec3d>& pts, cv::Mat_<uchar>& unknown,
                 const cv::Mat_<uchar>& excluded)
{
    const int rows = pts.rows;
    const int cols = pts.cols;
    cv::Mat_<int> dist(rows, cols, -1);
    std::vector<std::pair<int, int>> cur_ring, next_ring;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (!unknown(r, c) && !excluded(r, c)) {
                dist(r, c) = 0;
                cur_ring.emplace_back(r, c);
            }
        }
    }
    constexpr int dr[4] = {-1, 1, 0, 0};
    constexpr int dc[4] = {0, 0, -1, 1};
    int depth = 0;
    while (!cur_ring.empty()) {
        next_ring.clear();
        for (const auto& [r, c] : cur_ring) {
            for (int k = 0; k < 4; ++k) {
                const int nr = r + dr[k], nc = c + dc[k];
                if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) continue;
                if (unknown(nr, nc) && !excluded(nr, nc) && dist(nr, nc) < 0) {
                    dist(nr, nc) = depth + 1;
                    next_ring.emplace_back(nr, nc);
                }
            }
        }
        for (const auto& [r, c] : next_ring) {
            cv::Vec3d sum(0, 0, 0);
            int n = 0;
            for (int k = 0; k < 4; ++k) {
                const int nr = r + dr[k], nc = c + dc[k];
                if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) continue;
                if (!excluded(nr, nc) && dist(nr, nc) >= 0 && dist(nr, nc) <= depth) {
                    sum += pts(nr, nc);
                    ++n;
                }
            }
            if (n > 0) {
                pts(r, c) = sum * (1.0 / n);
                unknown(r, c) = 0;
            }
        }
        cur_ring.swap(next_ring);
        ++depth;
    }
}

// Harmonic fill: every unknown cell becomes the mean of its 4 neighbours in
// the ROI, known or unknown, solved by SOR from the diffuseFill seed.
// diffuseFill alone puts a cell with a single known neighbour exactly on that
// neighbour, and the next ring copies those copies, so a hole wider than two
// cells starts with coincident points. At coincidence DistLoss has a zero
// gradient and StraightLoss returns zero, so Ceres never separates them. The
// harmonic solution has no coincident points and is exact wherever the
// surface is linear in (row, col).
void harmonicFill(cv::Mat_<cv::Vec3d>& pts, const cv::Mat_<uchar>& unknown,
                  const cv::Mat_<uchar>& excluded, double tol)
{
    const int rows = pts.rows;
    const int cols = pts.cols;
    const int n = std::max(rows, cols);
    const double omega = 2.0 / (1.0 + std::sin(3.14159265358979323846 / std::max(n, 2)));
    const int max_sweeps = 100 * n + 100;
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        double max_step = 0.0;
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                if (!unknown(r, c) || excluded(r, c)) continue;
                cv::Vec3d sum(0, 0, 0);
                int k = 0;
                if (r > 0 && !excluded(r - 1, c)) { sum += pts(r - 1, c); ++k; }
                if (r + 1 < rows && !excluded(r + 1, c)) { sum += pts(r + 1, c); ++k; }
                if (c > 0 && !excluded(r, c - 1)) { sum += pts(r, c - 1); ++k; }
                if (c + 1 < cols && !excluded(r, c + 1)) { sum += pts(r, c + 1); ++k; }
                if (k == 0) continue;
                const cv::Vec3d step = omega * (sum * (1.0 / k) - pts(r, c));
                pts(r, c) += step;
                max_step = std::max(max_step, cv::norm(step));
            }
        }
        if (max_step < tol) break;
    }
}

// Per-axis median spacing (col-step, row-step) between known non-excluded ROI
// cells so anisotropic tifxyz grids preserve separate horizontal/vertical
// step lengths in DistLoss instead of collapsing both axes to one scalar.
std::pair<double, double> medianKnownSpacingXY(const cv::Mat_<cv::Vec3d>& pts,
                                               const cv::Mat_<uchar>& unknown,
                                               const cv::Mat_<uchar>& excluded)
{
    std::vector<double> du, dv;
    for (int r = 0; r < pts.rows; ++r) {
        for (int c = 0; c < pts.cols; ++c) {
            if (unknown(r, c) || excluded(r, c)) continue;
            if (c + 1 < pts.cols && !unknown(r, c + 1) && !excluded(r, c + 1))
                du.push_back(cv::norm(pts(r, c) - pts(r, c + 1)));
            if (r + 1 < pts.rows && !unknown(r + 1, c) && !excluded(r + 1, c))
                dv.push_back(cv::norm(pts(r, c) - pts(r + 1, c)));
        }
    }
    auto med = [](std::vector<double>& v) -> double {
        if (v.empty()) return 0.0;
        std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
        return v[v.size() / 2];
    };
    double mu = med(du), mv = med(dv);
    if (mu <= 0.0 && mv <= 0.0) return {1.0, 1.0};
    if (mu <= 0.0) mu = mv;
    if (mv <= 0.0) mv = mu;
    return {mu, mv};
}

// 4-neighbor edge-length preservation: ||a - b|| should equal _d.
struct DistLoss {
    DistLoss(double d, double w) : _d(d), _w(w) {}
    template <typename T>
    bool operator()(const T* const a, const T* const b, T* residual) const
    {
        T d[3] = { a[0] - b[0], a[1] - b[1], a[2] - b[2] };
        T dist_sq = d[0]*d[0] + d[1]*d[1] + d[2]*d[2];
        if (dist_sq <= T(0)) {
            residual[0] = T(_w) * (d[0]*d[0] + d[1]*d[1] + d[2]*d[2] - T(1));
            return true;
        }
        const T dist = sqrt(dist_sq);
        const T d_sq = T(_d) * T(_d);
        if (dist_sq < d_sq) residual[0] = T(_w) * (T(_d) / dist - T(1));
        else                residual[0] = T(_w) * (dist / T(_d) - T(1));
        return true;
    }
    static ceres::CostFunction* Create(double d, double w = 1.0)
    {
        return new ceres::AutoDiffCostFunction<DistLoss, 1, 3, 3>(new DistLoss(d, w));
    }
    double _d, _w;
};

// Collinearity penalty for a triple (a, b, c) along a grid line.
struct StraightLoss {
    explicit StraightLoss(double w) : _w(w) {}
    template <typename T>
    bool operator()(const T* const a, const T* const b, const T* const c, T* residual) const
    {
        T d1[3] = { b[0] - a[0], b[1] - a[1], b[2] - a[2] };
        T d2[3] = { c[0] - b[0], c[1] - b[1], c[2] - b[2] };
        T l1_sq = d1[0]*d1[0] + d1[1]*d1[1] + d1[2]*d1[2];
        T l2_sq = d2[0]*d2[0] + d2[1]*d2[1] + d2[2]*d2[2];
        if (l1_sq <= T(1e-24) || l2_sq <= T(1e-24)) { residual[0] = T(0); return true; }
        T dot = (d1[0]*d2[0] + d1[1]*d2[1] + d1[2]*d2[2]) / (sqrt(l1_sq) * sqrt(l2_sq));
        residual[0] = T(_w) * (T(1) - dot);
        return true;
    }
    static ceres::CostFunction* Create(double w = 1.0)
    {
        return new ceres::AutoDiffCostFunction<StraightLoss, 1, 3, 3, 3>(new StraightLoss(w));
    }
    double _w;
};

// Solve a single ROI: target hole cells (unknown==1) are optimized; known
// boundary cells are fixed; unrelated invalid cells (excluded==1) are omitted.
void solveRoi(cv::Mat_<cv::Vec3d>& pts, const cv::Mat_<uchar>& unknown,
              const cv::Mat_<uchar>& excluded, double unit_u, double unit_v,
              int max_iters)
{
    const int rows = pts.rows;
    const int cols = pts.cols;
    ceres::Problem problem;

    auto addParam = [&](int r, int c) {
        problem.AddParameterBlock(&pts(r, c)[0], 3);
    };

    // 4-neighbor anisotropic DistLoss (skip excluded outer padding)
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (excluded(r, c)) continue;
            if (c + 1 < cols && !excluded(r, c + 1) && (unknown(r, c) || unknown(r, c + 1))) {
                addParam(r, c); addParam(r, c + 1);
                problem.AddResidualBlock(DistLoss::Create(unit_u, 1.0), nullptr,
                                         &pts(r, c)[0], &pts(r, c + 1)[0]);
            }
            if (r + 1 < rows && !excluded(r + 1, c) && (unknown(r, c) || unknown(r + 1, c))) {
                addParam(r, c); addParam(r + 1, c);
                problem.AddResidualBlock(DistLoss::Create(unit_v, 1.0), nullptr,
                                         &pts(r, c)[0], &pts(r + 1, c)[0]);
            }
        }
    }

    // Collinearity on row and column triples (skip excluded outer padding)
    for (int r = 0; r < rows; ++r) {
        for (int c = 1; c + 1 < cols; ++c) {
            if (excluded(r, c - 1) || excluded(r, c) || excluded(r, c + 1)) continue;
            if (!unknown(r, c - 1) && !unknown(r, c) && !unknown(r, c + 1)) continue;
            problem.AddResidualBlock(StraightLoss::Create(1.0), nullptr,
                                     &pts(r, c - 1)[0], &pts(r, c)[0], &pts(r, c + 1)[0]);
        }
    }
    for (int c = 0; c < cols; ++c) {
        for (int r = 1; r + 1 < rows; ++r) {
            if (excluded(r - 1, c) || excluded(r, c) || excluded(r + 1, c)) continue;
            if (!unknown(r - 1, c) && !unknown(r, c) && !unknown(r + 1, c)) continue;
            problem.AddResidualBlock(StraightLoss::Create(1.0), nullptr,
                                     &pts(r - 1, c)[0], &pts(r, c)[0], &pts(r + 1, c)[0]);
        }
    }

    // Fix all known non-hole cells
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (!unknown(r, c) && problem.HasParameterBlock(&pts(r, c)[0])) {
                problem.SetParameterBlockConstant(&pts(r, c)[0]);
            }
        }
    }

    ceres::Solver::Options options;
    options.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
    options.max_num_iterations = max_iters;
    options.minimizer_progress_to_stdout = false;
    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);
}

} // namespace

int inpaintSurfaceHoles(cv::Mat_<cv::Vec3f>& points, double unit, int max_iters)
{
    const int rows = points.rows;
    const int cols = points.cols;
    if (rows <= 0 || cols <= 0) return 0;

    // 1. Build invalid mask.
    cv::Mat_<uchar> invalid(rows, cols, uchar(0));
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (!isValid(points(r, c))) invalid(r, c) = 1;
        }
    }

    // 2. Connected components of invalid cells.
    cv::Mat labels;
    const int n_components = cv::connectedComponents(invalid, labels, 8, CV_32S);
    if (n_components <= 1) return 0;

    // 3. For each interior component, compute its dilated bbox and solve.
    int total_filled = 0;
    const int dilate = 2; // need >=2 ring so StraightLoss triples have anchors
    for (int comp = 1; comp < n_components; ++comp) {
        // bbox + border-touch test in one pass
        int r0 = rows, r1 = -1, c0 = cols, c1 = -1;
        bool on_border = false;
        for (int r = 0; r < rows; ++r) {
            const int* lr = labels.ptr<int>(r);
            for (int c = 0; c < cols; ++c) {
                if (lr[c] != comp) continue;
                if (r == 0 || r == rows - 1 || c == 0 || c == cols - 1) on_border = true;
                if (r < r0) r0 = r; if (r > r1) r1 = r;
                if (c < c0) c0 = c; if (c > c1) c1 = c;
            }
        }
        if (on_border || r1 < 0) continue; // skip outer padding

        const int rr0 = std::max(0, r0 - dilate);
        const int rr1 = std::min(rows - 1, r1 + dilate);
        const int cc0 = std::max(0, c0 - dilate);
        const int cc1 = std::min(cols - 1, c1 + dilate);
        const int H = rr1 - rr0 + 1;
        const int W = cc1 - cc0 + 1;

        // 4. Extract ROI as double; mark ONLY target hole component `comp` as
        //    unknown and isolate unrelated invalid cells (e.g. outer padding).
        cv::Mat_<cv::Vec3d> roi(H, W);
        cv::Mat_<uchar> unknown(H, W, uchar(0));
        cv::Mat_<uchar> excluded(H, W, uchar(0));
        int n_unknown = 0;
        for (int r = 0; r < H; ++r) {
            const int* lr = labels.ptr<int>(rr0 + r);
            for (int c = 0; c < W; ++c) {
                const cv::Vec3f& src = points(rr0 + r, cc0 + c);
                if (lr[cc0 + c] == comp) {
                    roi(r, c) = cv::Vec3d(0, 0, 0);
                    unknown(r, c) = 1;
                    ++n_unknown;
                } else if (invalid(rr0 + r, cc0 + c)) {
                    roi(r, c) = cv::Vec3d(0, 0, 0);
                    excluded(r, c) = 1;
                } else {
                    roi(r, c) = cv::Vec3d(src[0], src[1], src[2]);
                }
            }
        }
        if (n_unknown == 0) continue;

        // 5. Seed unknowns with O(H*W) BFS wavefront, relax to harmonic fill,
        //    then refine with Ceres using per-axis spacing (unit_u, unit_v).
        double unit_u = unit, unit_v = unit;
        if (unit <= 0.0) {
            std::tie(unit_u, unit_v) = medianKnownSpacingXY(roi, unknown, excluded);
        }
        const double tol_unit = std::min(unit_u, unit_v);
        cv::Mat_<uchar> diffuse_unknown = unknown.clone();
        diffuseFill(roi, diffuse_unknown, excluded);
        harmonicFill(roi, unknown, excluded, 1e-9 * tol_unit);

        solveRoi(roi, unknown, excluded, unit_u, unit_v, max_iters);

        // 6. Write back this component's cells only, so that outer padding
        //    inside the ROI stays invalid.
        for (int r = 0; r < H; ++r) {
            const int* lr = labels.ptr<int>(rr0 + r);
            for (int c = 0; c < W; ++c) {
                if (lr[cc0 + c] != comp) continue;
                const cv::Vec3d& v = roi(r, c);
                points(rr0 + r, cc0 + c) = cv::Vec3f(
                    static_cast<float>(v[0]),
                    static_cast<float>(v[1]),
                    static_cast<float>(v[2]));
                ++total_filled;
            }
        }
    }
    return total_filled;
}

} // namespace vc::core::util
