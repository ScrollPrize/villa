#include "vc/core/util/InpaintSurface.hpp"

#include <Eigen/Dense>
#include <Eigen/SparseCholesky>
#include <Eigen/SparseCore>
#include <ceres/ceres.h>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <queue>
#include <stdexcept>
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

// 4-neighbor mean fill: cheap initial guess so the Ceres solve starts from a
// reasonable point and DistLoss isn't seeded at a singularity.
void diffuseFill(cv::Mat_<cv::Vec3d>& pts, cv::Mat_<uchar>& unknown)
{
    const int rows = pts.rows;
    const int cols = pts.cols;
    for (int iter = 0; iter < 64; ++iter) {
        cv::Mat_<cv::Vec3d> next = pts.clone();
        cv::Mat_<uchar> next_unknown = unknown.clone();
        int changed = 0;
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                if (!unknown(r, c)) continue;
                cv::Vec3d sum(0, 0, 0);
                int n = 0;
                if (r > 0 && !unknown(r - 1, c)) { sum += pts(r - 1, c); ++n; }
                if (r + 1 < rows && !unknown(r + 1, c)) { sum += pts(r + 1, c); ++n; }
                if (c > 0 && !unknown(r, c - 1)) { sum += pts(r, c - 1); ++n; }
                if (c + 1 < cols && !unknown(r, c + 1)) { sum += pts(r, c + 1); ++n; }
                if (n > 0) {
                    next(r, c) = sum * (1.0 / n);
                    next_unknown(r, c) = 0;
                    ++changed;
                }
            }
        }
        pts = std::move(next);
        unknown = std::move(next_unknown);
        if (changed == 0) break;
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
void harmonicFill(cv::Mat_<cv::Vec3d>& pts, const cv::Mat_<uchar>& unknown, double tol)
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
                if (!unknown(r, c)) continue;
                cv::Vec3d sum(0, 0, 0);
                int k = 0;
                if (r > 0) { sum += pts(r - 1, c); ++k; }
                if (r + 1 < rows) { sum += pts(r + 1, c); ++k; }
                if (c > 0) { sum += pts(r, c - 1); ++k; }
                if (c + 1 < cols) { sum += pts(r, c + 1); ++k; }
                if (k == 0) continue;
                const cv::Vec3d step = omega * (sum * (1.0 / k) - pts(r, c));
                pts(r, c) += step;
                max_step = std::max(max_step, cv::norm(step));
            }
        }
        if (max_step < tol) break;
    }
}

// Median 4-neighbour spacing between known cells of the ROI: the grid step in
// voxels (1 / scale for a tifxyz), used as the DistLoss target when the
// caller does not give one.
double medianKnownSpacing(const cv::Mat_<cv::Vec3d>& pts, const cv::Mat_<uchar>& unknown)
{
    std::vector<double> d;
    for (int r = 0; r < pts.rows; ++r) {
        for (int c = 0; c < pts.cols; ++c) {
            if (unknown(r, c)) continue;
            if (c + 1 < pts.cols && !unknown(r, c + 1)) d.push_back(cv::norm(pts(r, c) - pts(r, c + 1)));
            if (r + 1 < pts.rows && !unknown(r + 1, c)) d.push_back(cv::norm(pts(r, c) - pts(r + 1, c)));
        }
    }
    if (d.empty()) return 1.0;
    std::nth_element(d.begin(), d.begin() + d.size() / 2, d.end());
    const double m = d[d.size() / 2];
    return m > 0.0 ? m : 1.0;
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

// Solve a single ROI: cells with unknown==1 are optimized; the rest are fixed.
void solveRoi(cv::Mat_<cv::Vec3d>& pts, const cv::Mat_<uchar>& unknown,
              double unit, int max_iters)
{
    const int rows = pts.rows;
    const int cols = pts.cols;
    ceres::Problem problem;

    auto addParam = [&](int r, int c) {
        problem.AddParameterBlock(&pts(r, c)[0], 3);
    };

    // 4-neighbor DistLoss
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (c + 1 < cols) {
                addParam(r, c); addParam(r, c + 1);
                problem.AddResidualBlock(DistLoss::Create(unit, 1.0), nullptr,
                                         &pts(r, c)[0], &pts(r, c + 1)[0]);
            }
            if (r + 1 < rows) {
                addParam(r, c); addParam(r + 1, c);
                problem.AddResidualBlock(DistLoss::Create(unit, 1.0), nullptr,
                                         &pts(r, c)[0], &pts(r + 1, c)[0]);
            }
        }
    }

    // Collinearity on row and column triples
    for (int r = 0; r < rows; ++r) {
        for (int c = 1; c + 1 < cols; ++c) {
            problem.AddResidualBlock(StraightLoss::Create(1.0), nullptr,
                                     &pts(r, c - 1)[0], &pts(r, c)[0], &pts(r, c + 1)[0]);
        }
    }
    for (int c = 0; c < cols; ++c) {
        for (int r = 1; r + 1 < rows; ++r) {
            problem.AddResidualBlock(StraightLoss::Create(1.0), nullptr,
                                     &pts(r - 1, c)[0], &pts(r, c)[0], &pts(r + 1, c)[0]);
        }
    }

    // Fix everything that wasn't originally invalid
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

        // 4. Extract ROI as double, mark unknowns (= all invalid cells inside).
        cv::Mat_<cv::Vec3d> roi(H, W);
        cv::Mat_<uchar> unknown(H, W, uchar(0));
        int n_unknown = 0;
        for (int r = 0; r < H; ++r) {
            for (int c = 0; c < W; ++c) {
                const cv::Vec3f& src = points(rr0 + r, cc0 + c);
                if (invalid(rr0 + r, cc0 + c)) {
                    roi(r, c) = cv::Vec3d(0, 0, 0);
                    unknown(r, c) = 1;
                    ++n_unknown;
                } else {
                    roi(r, c) = cv::Vec3d(src[0], src[1], src[2]);
                }
            }
        }
        if (n_unknown == 0) continue;

        // 5. Seed unknowns with diffusion, relax the seed to the harmonic
        //    fill, then refine with Ceres. The DistLoss target is the grid
        //    step measured on the known cells unless the caller gives one.
        const double roi_unit = unit > 0.0 ? unit : medianKnownSpacing(roi, unknown);
        cv::Mat_<uchar> diffuse_unknown = unknown.clone();
        diffuseFill(roi, diffuse_unknown);
        harmonicFill(roi, unknown, 1e-9 * roi_unit);

        solveRoi(roi, unknown, roi_unit, max_iters);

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

// Koiter developable (K=0) inpainting additions (only): MIT OR Apache-2.0.
namespace {

double koiterExactMedian(std::vector<double>& vals)
{
    if (vals.empty()) return 0.0;
    const std::size_t n = vals.size();
    const std::size_t mid = n / 2;
    std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(mid), vals.end());
    if (n % 2 == 1) return vals[mid];
    const double hi = vals[mid];
    const double lo = *std::max_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(mid));
    return 0.5 * (lo + hi);
}

inline double koiterClamp(double x, double lo, double hi)
{
    return x < lo ? lo : (x > hi ? hi : x);
}

inline Eigen::Vector3d koiterSafeUnit(const Eigen::Vector3d& v)
{
    const double n = v.norm();
    return n > 1e-8 ? Eigen::Vector3d(v / n) : Eigen::Vector3d(v / 1e-8);
}

// Exact 2-pass Manhattan L1 chamfer distance: 0 where seedMask == 0, distance to nearest 0 where != 0.
cv::Mat1d koiterChamferL1(const cv::Mat1b& mask)
{
    const int H = mask.rows;
    const int W = mask.cols;
    cv::Mat1i d(H, W);
    const int big = H + W;
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            d(r, c) = mask(r, c) ? big : 0;
        }
    }
    for (int r = 0; r < H; ++r) {
        if (r > 0) {
            for (int c = 0; c < W; ++c) {
                d(r, c) = std::min(d(r, c), d(r - 1, c) + 1);
            }
        }
        for (int c = 1; c < W; ++c) {
            if (d(r, c - 1) + 1 < d(r, c)) d(r, c) = d(r, c - 1) + 1;
        }
    }
    for (int r = H - 1; r >= 0; --r) {
        if (r + 1 < H) {
            for (int c = 0; c < W; ++c) {
                d(r, c) = std::min(d(r, c), d(r + 1, c) + 1);
            }
        }
        for (int c = W - 2; c >= 0; --c) {
            if (d(r, c + 1) + 1 < d(r, c)) d(r, c) = d(r, c + 1) + 1;
        }
    }
    cv::Mat1d out(H, W);
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            out(r, c) = static_cast<double>(d(r, c));
        }
    }
    return out;
}

// 4-neighbor Dirichlet harmonic extension for multi-channel double fields.
Eigen::MatrixXd koiterHarmonicExtend(const cv::Mat1b& mask,
                                     const Eigen::MatrixXd& field,
                                     int H, int W)
{
    const int dim = static_cast<int>(field.cols());
    cv::Mat1i idx(H, W, -1);
    std::vector<cv::Point> cells;
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            if (mask(r, c)) {
                idx(r, c) = static_cast<int>(cells.size());
                cells.emplace_back(c, r);
            }
        }
    }
    Eigen::MatrixXd out = field;
    const int n = static_cast<int>(cells.size());
    if (n == 0) return out;

    using Sparse = Eigen::SparseMatrix<double>;
    using Triplet = Eigen::Triplet<double>;
    std::vector<Triplet> trips;
    trips.reserve(static_cast<std::size_t>(5 * n));
    Eigen::MatrixXd rhs = Eigen::MatrixXd::Zero(n, dim);
    const int dr[4] = {-1, 1, 0, 0};
    const int dc[4] = {0, 0, -1, 1};
    for (int i = 0; i < n; ++i) {
        const int r = cells[i].y;
        const int c = cells[i].x;
        trips.emplace_back(i, i, 4.0);
        for (int k = 0; k < 4; ++k) {
            const int nr = r + dr[k];
            const int nc = c + dc[k];
            if (nr < 0 || nr >= H || nc < 0 || nc >= W) continue;
            const int nk = idx(nr, nc);
            if (nk >= 0) {
                trips.emplace_back(i, nk, -1.0);
            } else {
                rhs.row(i) += field.row(nr * W + nc);
            }
        }
    }
    Sparse A(n, n);
    A.setFromTriplets(trips.begin(), trips.end());
    Eigen::SimplicialLDLT<Sparse> solver(A);
    if (solver.info() != Eigen::Success || solver.vectorD().minCoeff() <= 0.0) {
        return out;
    }
    const Eigen::MatrixXd sol = solver.solve(rhs);
    if (solver.info() != Eigen::Success || !sol.allFinite()) {
        return out;
    }
    for (int i = 0; i < n; ++i) {
        out.row(cells[i].y * W + cells[i].x) = sol.row(i);
    }
    return out;
}

// Residual: sqrt(alpha_e) * (||b - a|| - lref) / lref
struct KoiterEdgeCost final : ceres::SizedCostFunction<1, 3, 3> {
    KoiterEdgeCost(double lref, double alpha_e)
        : lref_(lref), scale_(std::sqrt(alpha_e) / lref) {}

    bool Evaluate(double const* const* parameters,
                  double* residuals,
                  double** jacobians) const override
    {
        const double* a = parameters[0];
        const double* b = parameters[1];
        const double dx = b[0] - a[0];
        const double dy = b[1] - a[1];
        const double dz = b[2] - a[2];
        const double len2 = dx * dx + dy * dy + dz * dz;
        const bool clamped = len2 <= 1e-16;
        const double elen = std::sqrt(clamped ? 1e-16 : len2);
        residuals[0] = scale_ * (elen - lref_);
        if (jacobians != nullptr) {
            const double gx = clamped ? 0.0 : scale_ * (dx / elen);
            const double gy = clamped ? 0.0 : scale_ * (dy / elen);
            const double gz = clamped ? 0.0 : scale_ * (dz / elen);
            if (jacobians[0] != nullptr) {
                jacobians[0][0] = -gx;
                jacobians[0][1] = -gy;
                jacobians[0][2] = -gz;
            }
            if (jacobians[1] != nullptr) {
                jacobians[1][0] = gx;
                jacobians[1][1] = gy;
                jacobians[1][2] = gz;
            }
        }
        return true;
    }

    double lref_;
    double scale_;
};

// Residual: sqrt(w_eff) * (a - 2*b + c - target)
struct KoiterBend3Cost final : ceres::SizedCostFunction<3, 3, 3, 3> {
    KoiterBend3Cost(const Eigen::Vector3d& target, double w_eff)
        : target_(target), sw_(std::sqrt(w_eff)) {}

    bool Evaluate(double const* const* parameters,
                  double* residuals,
                  double** jacobians) const override
    {
        const double* a = parameters[0];
        const double* b = parameters[1];
        const double* c = parameters[2];
        for (int k = 0; k < 3; ++k) {
            residuals[k] = sw_ * (a[k] - 2.0 * b[k] + c[k] - target_[k]);
        }
        if (jacobians != nullptr) {
            const double coeffs[3] = {sw_, -2.0 * sw_, sw_};
            for (int p = 0; p < 3; ++p) {
                if (jacobians[p] == nullptr) continue;
                std::fill(jacobians[p], jacobians[p] + 9, 0.0);
                jacobians[p][0] = coeffs[p];
                jacobians[p][4] = coeffs[p];
                jacobians[p][8] = coeffs[p];
            }
        }
        return true;
    }

    Eigen::Vector3d target_;
    double sw_;
};

// Residual: sqrt(w_eff) * (p00 - p10 - p01 + p11 - target)
struct KoiterTwist4Cost final : ceres::SizedCostFunction<3, 3, 3, 3, 3> {
    KoiterTwist4Cost(const Eigen::Vector3d& target, double w_eff)
        : target_(target), sw_(std::sqrt(w_eff)) {}

    bool Evaluate(double const* const* parameters,
                  double* residuals,
                  double** jacobians) const override
    {
        const double* p00 = parameters[0];
        const double* p10 = parameters[1];
        const double* p01 = parameters[2];
        const double* p11 = parameters[3];
        for (int k = 0; k < 3; ++k) {
            residuals[k] = sw_ * (p00[k] - p10[k] - p01[k] + p11[k] - target_[k]);
        }
        if (jacobians != nullptr) {
            const double coeffs[4] = {sw_, -sw_, -sw_, sw_};
            for (int p = 0; p < 4; ++p) {
                if (jacobians[p] == nullptr) continue;
                std::fill(jacobians[p], jacobians[p] + 9, 0.0);
                jacobians[p][0] = coeffs[p];
                jacobians[p][4] = coeffs[p];
                jacobians[p][8] = coeffs[p];
            }
        }
        return true;
    }

    Eigen::Vector3d target_;
    double sw_;
};

// Conservative smooth rank-1 developability residual with exact dn/dX Jacobian (9-point stencil).
// Parameter order: (tl, t, tr, l, c, r, bl, b, br)
struct KoiterDevCost final : ceres::SizedCostFunction<1, 3, 3, 3, 3, 3, 3, 3, 3, 3> {
    KoiterDevCost(double alpha_d, double eps_k, double h_bar)
        : alpha_d_(alpha_d), eps_k2_(eps_k * eps_k), min_area_(1e-8 * h_bar * h_bar) {}

    bool Evaluate(double const* const* parameters,
                  double* residuals,
                  double** jacobians) const override
    {
        const Eigen::Vector3d p_tl(parameters[0][0], parameters[0][1], parameters[0][2]);
        const Eigen::Vector3d p_t (parameters[1][0], parameters[1][1], parameters[1][2]);
        const Eigen::Vector3d p_tr(parameters[2][0], parameters[2][1], parameters[2][2]);
        const Eigen::Vector3d p_l (parameters[3][0], parameters[3][1], parameters[3][2]);
        const Eigen::Vector3d p_c (parameters[4][0], parameters[4][1], parameters[4][2]);
        const Eigen::Vector3d p_r (parameters[5][0], parameters[5][1], parameters[5][2]);
        const Eigen::Vector3d p_bl(parameters[6][0], parameters[6][1], parameters[6][2]);
        const Eigen::Vector3d p_b (parameters[7][0], parameters[7][1], parameters[7][2]);
        const Eigen::Vector3d p_br(parameters[8][0], parameters[8][1], parameters[8][2]);

        const Eigen::Vector3d xu = 0.5 * (p_r - p_l);
        const Eigen::Vector3d xv = 0.5 * (p_b - p_t);
        const Eigen::Vector3d wv = xu.cross(xv);
        const double w_norm = wv.norm();
        const bool deg = w_norm <= min_area_;
        const double area = deg ? min_area_ : w_norm;
        const Eigen::Vector3d nrm = wv / area;

        const Eigen::Vector3d xuu = p_r - 2.0 * p_c + p_l;
        const Eigen::Vector3d xvv = p_b - 2.0 * p_c + p_t;
        const Eigen::Vector3d xuv = 0.25 * (p_br + p_tl - p_tr - p_bl);

        const double L = nrm.dot(xuu);
        const double M = nrm.dot(xuv);
        const double N = nrm.dot(xvv);
        const double K2 = L * N - M * M;
        const double Q = L * L + 2.0 * M * M + N * N + eps_k2_;
        const double S = std::sqrt(Q);
        residuals[0] = alpha_d_ * (K2 / S);

        if (jacobians != nullptr) {
            const double inv_SQ = 1.0 / (S * Q);
            const double df_dL = N / S - K2 * L * inv_SQ;
            const double df_dM = -2.0 * M / S - 2.0 * K2 * M * inv_SQ;
            const double df_dN = L / S - K2 * N * inv_SQ;

            const Eigen::Vector3d dvec = df_dL * xuu + df_dM * xuv + df_dN * xvv;
            const Eigen::Vector3d dn_proj = deg
                ? Eigen::Vector3d::Zero()
                : Eigen::Vector3d((dvec - dvec.dot(nrm) * nrm) / area);
            const Eigen::Vector3d d_xu = xv.cross(dn_proj);
            const Eigen::Vector3d d_xv = dn_proj.cross(xu);

            const Eigen::Vector3d grads[9] = {
                (0.25 * df_dM) * nrm,
                df_dN * nrm - 0.5 * d_xv,
                (-0.25 * df_dM) * nrm,
                df_dL * nrm - 0.5 * d_xu,
                (-2.0 * (df_dL + df_dN)) * nrm,
                df_dL * nrm + 0.5 * d_xu,
                (-0.25 * df_dM) * nrm,
                df_dN * nrm + 0.5 * d_xv,
                (0.25 * df_dM) * nrm,
            };
            for (int p = 0; p < 9; ++p) {
                if (jacobians[p] == nullptr) continue;
                jacobians[p][0] = alpha_d_ * grads[p][0];
                jacobians[p][1] = alpha_d_ * grads[p][1];
                jacobians[p][2] = alpha_d_ * grads[p][2];
            }
        }
        return true;
    }

    double alpha_d_;
    double eps_k2_;
    double min_area_;
};

bool checkKoiterQuadAdmissible(const std::vector<Eigen::Vector3d>& X,
                               const std::vector<Eigen::Vector3d>& n0_q,
                               const cv::Mat1b& sub_m,
                               const cv::Mat1b& valid,
                               const cv::Mat1d& l_v_ref,
                               const cv::Mat1d& l_h_ref,
                               double h_bar,
                               int Hs, int Ws)
{
    auto at = [&](int r, int c) -> const Eigen::Vector3d& {
        return X[static_cast<std::size_t>(r * Ws + c)];
    };
    auto use = [&](int r, int c) -> bool {
        return sub_m(r, c) != 0 || valid(r, c) != 0;
    };
    for (int r = 0; r < Hs - 1; ++r) {
        for (int c = 0; c < Ws; ++c) {
            if (!(use(r, c) && use(r + 1, c) && (sub_m(r, c) || sub_m(r + 1, c)))) continue;
            const double len = (at(r + 1, c) - at(r, c)).norm();
            const double rat = len / l_v_ref(r, c);
            if (!std::isfinite(rat) || rat < 0.45 || rat > 2.2) return false;
        }
    }
    for (int r = 0; r < Hs; ++r) {
        for (int c = 0; c < Ws - 1; ++c) {
            if (!(use(r, c) && use(r, c + 1) && (sub_m(r, c) || sub_m(r, c + 1)))) continue;
            const double len = (at(r, c + 1) - at(r, c)).norm();
            const double rat = len / l_h_ref(r, c);
            if (!std::isfinite(rat) || rat < 0.45 || rat > 2.2) return false;
        }
    }
    const double min_w2 = 1e-8 * h_bar * h_bar * h_bar * h_bar;
    for (int r = 0; r < Hs - 1; ++r) {
        for (int c = 0; c < Ws - 1; ++c) {
            const bool use_q = use(r, c) && use(r + 1, c) && use(r, c + 1) && use(r + 1, c + 1);
            const bool touch_q = sub_m(r, c) || sub_m(r + 1, c) || sub_m(r, c + 1) || sub_m(r + 1, c + 1);
            if (!(use_q && touch_q)) continue;
            const Eigen::Vector3d d1 = at(r + 1, c + 1) - at(r, c);
            const Eigen::Vector3d d2 = at(r + 1, c) - at(r, c + 1);
            const Eigen::Vector3d w = d1.cross(d2);
            const double w2 = w.squaredNorm();
            if (!std::isfinite(w2) || w2 <= min_w2) return false;
            const Eigen::Vector3d wn = w / std::sqrt(w2);
            if (wn.dot(n0_q[static_cast<std::size_t>(r * (Ws - 1) + c)]) <= 0.1) return false;
        }
    }
    return true;
}

bool solveKoiterPhase(std::vector<Eigen::Vector3d>& X,
                      const cv::Mat1b& sub_m,
                      const cv::Mat1b& valid,
                      const cv::Mat1d& l_v_ref,
                      const cv::Mat1d& l_h_ref,
                      const cv::Mat1d& l_dp_ref,
                      const cv::Mat1d& l_dm_ref,
                      const std::vector<Eigen::Vector3d>& b_vv_k,
                      const std::vector<Eigen::Vector3d>& b_uu_k,
                      const std::vector<Eigen::Vector3d>& b_uv_k,
                      const std::vector<Eigen::Vector3d>& n0_q,
                      double h_bar,
                      double mu_s,
                      double mu_b,
                      double mu_dev,
                      double w_rim,
                      double eps_k,
                      int max_iters,
                      int Hs, int Ws)
{
    if (max_iters <= 0) return true;
    std::vector<Eigen::Vector3d> trial = X;
    auto ptr = [&](int r, int c) -> double* {
        return trial[static_cast<std::size_t>(r * Ws + c)].data();
    };
    auto use = [&](int r, int c) -> bool {
        return sub_m(r, c) != 0 || valid(r, c) != 0;
    };

    ceres::Problem problem;

    // 1. Membrane (E, F, G) energy
    if (mu_s > 0.0) {
        for (int r = 0; r < Hs - 1; ++r) {
            for (int c = 0; c < Ws; ++c) {
                if (!(use(r, c) && use(r + 1, c) && (sub_m(r, c) || sub_m(r + 1, c)))) continue;
                problem.AddResidualBlock(
                    new KoiterEdgeCost(l_v_ref(r, c), mu_s), nullptr, ptr(r, c), ptr(r + 1, c));
            }
        }
        for (int r = 0; r < Hs; ++r) {
            for (int c = 0; c < Ws - 1; ++c) {
                if (!(use(r, c) && use(r, c + 1) && (sub_m(r, c) || sub_m(r, c + 1)))) continue;
                problem.AddResidualBlock(
                    new KoiterEdgeCost(l_h_ref(r, c), mu_s), nullptr, ptr(r, c), ptr(r, c + 1));
            }
        }
        for (int r = 0; r < Hs - 1; ++r) {
            for (int c = 0; c < Ws - 1; ++c) {
                if (use(r, c) && use(r + 1, c + 1) && (sub_m(r, c) || sub_m(r + 1, c + 1))) {
                    problem.AddResidualBlock(
                        new KoiterEdgeCost(l_dp_ref(r, c), 0.5 * mu_s), nullptr,
                        ptr(r, c), ptr(r + 1, c + 1));
                }
                if (use(r + 1, c) && use(r, c + 1) && (sub_m(r + 1, c) || sub_m(r, c + 1))) {
                    problem.AddResidualBlock(
                        new KoiterEdgeCost(l_dm_ref(r, c), 0.5 * mu_s), nullptr,
                        ptr(r + 1, c), ptr(r, c + 1));
                }
            }
        }
    }

    // 2. Symmetric quadratic Koiter bending with fixed rank-1 collar curvature reference II_0
    const double scale_b = mu_b / (h_bar * h_bar);
    if (scale_b > 0.0) {
        for (int r = 1; r < Hs - 1; ++r) {
            for (int c = 0; c < Ws; ++c) {
                if (!(use(r - 1, c) && use(r, c) && use(r + 1, c)
                      && (sub_m(r - 1, c) || sub_m(r, c) || sub_m(r + 1, c)))) continue;
                const double w_eff = (sub_m(r, c) ? 1.0 : w_rim) * scale_b;
                problem.AddResidualBlock(
                    new KoiterBend3Cost(b_vv_k[static_cast<std::size_t>((r - 1) * Ws + c)], w_eff),
                    nullptr, ptr(r - 1, c), ptr(r, c), ptr(r + 1, c));
            }
        }
        for (int r = 0; r < Hs; ++r) {
            for (int c = 1; c < Ws - 1; ++c) {
                if (!(use(r, c - 1) && use(r, c) && use(r, c + 1)
                      && (sub_m(r, c - 1) || sub_m(r, c) || sub_m(r, c + 1)))) continue;
                const double w_eff = (sub_m(r, c) ? 1.0 : w_rim) * scale_b;
                problem.AddResidualBlock(
                    new KoiterBend3Cost(b_uu_k[static_cast<std::size_t>(r * (Ws - 2) + (c - 1))], w_eff),
                    nullptr, ptr(r, c - 1), ptr(r, c), ptr(r, c + 1));
            }
        }
        for (int r = 0; r < Hs - 1; ++r) {
            for (int c = 0; c < Ws - 1; ++c) {
                const bool ok = use(r, c) && use(r + 1, c) && use(r, c + 1) && use(r + 1, c + 1);
                const int inc = (sub_m(r, c) ? 1 : 0) + (sub_m(r + 1, c) ? 1 : 0)
                              + (sub_m(r, c + 1) ? 1 : 0) + (sub_m(r + 1, c + 1) ? 1 : 0);
                if (!ok || inc == 0) continue;
                const double w_eff = (inc >= 2 ? 2.0 : 2.0 * w_rim) * scale_b;
                problem.AddResidualBlock(
                    new KoiterTwist4Cost(b_uv_k[static_cast<std::size_t>(r * (Ws - 1) + c)], w_eff),
                    nullptr, ptr(r, c), ptr(r + 1, c), ptr(r, c + 1), ptr(r + 1, c + 1));
            }
        }
    }

    // 3. Conservative smooth rank-1 developability (K=0) residual (9-point stencil)
    if (mu_dev > 0.0) {
        for (int rc = 1; rc < Hs - 1; ++rc) {
            for (int cc = 1; cc < Ws - 1; ++cc) {
                bool ok = true;
                bool touch = false;
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        ok = ok && use(rc + dy, cc + dx);
                        touch = touch || (sub_m(rc + dy, cc + dx) != 0);
                    }
                }
                if (!ok || !touch) continue;
                const double w_sym_d = sub_m(rc, cc) ? 1.0 : w_rim;
                const double alpha_d = std::sqrt(mu_dev * w_sym_d) / h_bar;
                std::vector<double*> blocks = {
                    ptr(rc - 1, cc - 1), ptr(rc - 1, cc), ptr(rc - 1, cc + 1),
                    ptr(rc,     cc - 1), ptr(rc,     cc), ptr(rc,     cc + 1),
                    ptr(rc + 1, cc - 1), ptr(rc + 1, cc), ptr(rc + 1, cc + 1),
                };
                problem.AddResidualBlock(
                    new KoiterDevCost(alpha_d, eps_k, h_bar), nullptr, blocks);
            }
        }
    }

    for (int r = 0; r < Hs; ++r) {
        for (int c = 0; c < Ws; ++c) {
            if (!sub_m(r, c) && problem.HasParameterBlock(ptr(r, c))) {
                problem.SetParameterBlockConstant(ptr(r, c));
            }
        }
    }

    ceres::Solver::Options options;
    options.trust_region_strategy_type = ceres::LEVENBERG_MARQUARDT;
    options.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
    options.max_num_iterations = max_iters;
    options.num_threads = 1;
    options.function_tolerance = 1e-10;
    options.gradient_tolerance = 1e-10;
    options.parameter_tolerance = 1e-8;
    options.minimizer_progress_to_stdout = false;

    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);
    if (!summary.IsSolutionUsable()) return false;
    if (!std::isfinite(summary.initial_cost) || !std::isfinite(summary.final_cost)) return false;
    if (summary.final_cost > summary.initial_cost + 1e-12) return false;

    for (const auto& p : trial) {
        if (!p.allFinite()) return false;
    }
    if (!checkKoiterQuadAdmissible(trial, n0_q, sub_m, valid, l_v_ref, l_h_ref, h_bar, Hs, Ws)) {
        return false;
    }
    X = std::move(trial);
    return true;
}

bool fillKoiterComponent(cv::Mat_<cv::Vec3f> roi,
                         const cv::Mat1b& sub_m,
                         int count,
                         int max_iters)
{
    const int Hs = roi.rows;
    const int Ws = roi.cols;
    if (Hs < 9 || Ws < 9 || count <= 0) return false;

    const double w_rim = 0.60;
    const double mu_s = 0.42;
    const double mu_b_a = 1.0;
    const double mu_b_b = 0.85;
    const double mu_dev_a = 0.08;
    const double mu_dev_b = 0.12;
    const double win_lo = 0.90;
    const double win_hi = 1.10;
    const double w_lap_init = 0.004;
    const double alpha_curv = 0.90;

    cv::Mat1i idx(Hs, Ws, -1);
    cv::Mat1b valid(Hs, Ws, uchar(0));
    std::vector<cv::Point> cells;
    cells.reserve(static_cast<std::size_t>(count));
    for (int r = 0; r < Hs; ++r) {
        for (int c = 0; c < Ws; ++c) {
            if (sub_m(r, c)) {
                idx(r, c) = static_cast<int>(cells.size());
                cells.emplace_back(c, r);
            } else {
                const auto& v = roi(r, c);
                if (!isValid(v) || v[0] < 0.f || v[1] < 0.f || v[2] < 0.f) return false;
                valid(r, c) = 1;
            }
        }
    }
    if (static_cast<int>(cells.size()) != count) return false;

    // Shift to local origin to minimize floating-point cancellation on large scan offsets.
    const cv::Vec3f origin = roi(0, 0);
    std::vector<Eigen::Vector3d> X(static_cast<std::size_t>(Hs * Ws), Eigen::Vector3d::Zero());
    auto at = [&](int r, int c) -> Eigen::Vector3d& {
        return X[static_cast<std::size_t>(r * Ws + c)];
    };
    for (int r = 0; r < Hs; ++r) {
        for (int c = 0; c < Ws; ++c) {
            if (!sub_m(r, c)) {
                const auto& v = roi(r, c);
                at(r, c) = Eigen::Vector3d(
                    double(v[0]) - double(origin[0]),
                    double(v[1]) - double(origin[1]),
                    double(v[2]) - double(origin[2]));
            }
        }
    }

    // Step 1: Symmetric clamped linear Frobenius-Hessian seed X_0 (no harmonic II RHS).
    using Sparse = Eigen::SparseMatrix<double>;
    using Triplet = Eigen::Triplet<double>;
    std::vector<Triplet> trips;
    trips.reserve(static_cast<std::size_t>(18 * count));
    Eigen::Matrix<double, Eigen::Dynamic, 3> rhs =
        Eigen::Matrix<double, Eigen::Dynamic, 3>::Zero(count, 3);

    auto addStencil = [&](const int* rs, const int* cs, const double* cf, int sz, double w) {
        bool has_unk = false;
        for (int i = 0; i < sz; ++i) {
            if (idx(rs[i], cs[i]) >= 0) { has_unk = true; break; }
        }
        if (!has_unk) return;
        Eigen::Vector3d known = Eigen::Vector3d::Zero();
        for (int j = 0; j < sz; ++j) {
            if (idx(rs[j], cs[j]) < 0) known += cf[j] * at(rs[j], cs[j]);
        }
        for (int i = 0; i < sz; ++i) {
            const int ki = idx(rs[i], cs[i]);
            if (ki < 0) continue;
            rhs.row(ki) -= (w * cf[i]) * known.transpose();
            for (int j = 0; j < sz; ++j) {
                const int kj = idx(rs[j], cs[j]);
                if (kj >= 0) {
                    trips.emplace_back(ki, kj, w * cf[i] * cf[j]);
                }
            }
        }
    };

    const double c3[3] = {1.0, -2.0, 1.0};
    const double c4[4] = {1.0, -1.0, -1.0, 1.0};
    const double c2[2] = {1.0, -1.0};
    for (int r = 1; r < Hs - 1; ++r) {
        for (int c = 0; c < Ws; ++c) {
            const int rs[3] = {r - 1, r, r + 1};
            const int cs[3] = {c, c, c};
            addStencil(rs, cs, c3, 3, sub_m(r, c) ? 1.0 : w_rim);
        }
    }
    for (int r = 0; r < Hs; ++r) {
        for (int c = 1; c < Ws - 1; ++c) {
            const int rs[3] = {r, r, r};
            const int cs[3] = {c - 1, c, c + 1};
            addStencil(rs, cs, c3, 3, sub_m(r, c) ? 1.0 : w_rim);
        }
    }
    for (int r = 0; r < Hs - 1; ++r) {
        for (int c = 0; c < Ws - 1; ++c) {
            const int inc = (sub_m(r, c) ? 1 : 0) + (sub_m(r + 1, c) ? 1 : 0)
                          + (sub_m(r, c + 1) ? 1 : 0) + (sub_m(r + 1, c + 1) ? 1 : 0);
            const int rs[4] = {r, r + 1, r, r + 1};
            const int cs[4] = {c, c, c + 1, c + 1};
            addStencil(rs, cs, c4, 4, inc >= 2 ? 2.0 : 2.0 * w_rim);
        }
    }
    for (int r = 0; r < Hs - 1; ++r) {
        for (int c = 0; c < Ws; ++c) {
            const int rs[2] = {r + 1, r};
            const int cs[2] = {c, c};
            addStencil(rs, cs, c2, 2, w_lap_init);
        }
    }
    for (int r = 0; r < Hs; ++r) {
        for (int c = 0; c < Ws - 1; ++c) {
            const int rs[2] = {r, r};
            const int cs[2] = {c + 1, c};
            addStencil(rs, cs, c2, 2, w_lap_init);
        }
    }

    Sparse H0(count, count);
    H0.setFromTriplets(trips.begin(), trips.end());
    Eigen::SimplicialLDLT<Sparse> factor0(H0);
    if (factor0.info() != Eigen::Success || factor0.vectorD().minCoeff() <= 0.0) return false;
    const Eigen::Matrix<double, Eigen::Dynamic, 3> sol0 = factor0.solve(rhs);
    if (factor0.info() != Eigen::Success || !sol0.allFinite()) return false;
    for (int i = 0; i < count; ++i) {
        at(cells[i].y, cells[i].x) = sol0.row(i).transpose();
    }

    // Step 2: Reference metric (E, F, G) from outer observed collar rings.
    cv::Mat1b outside(Hs, Ws);
    for (int r = 0; r < Hs; ++r) {
        for (int c = 0; c < Ws; ++c) {
            outside(r, c) = sub_m(r, c) ? uchar(0) : uchar(1);
        }
    }
    const cv::Mat1d d_from_hole = koiterChamferL1(outside);

    cv::Mat1d dv_raw(Hs - 1, Ws), dh_raw(Hs, Ws - 1);
    std::vector<double> ev_outer_vals, ev_obs_vals, eh_outer_vals, eh_obs_vals;
    for (int r = 0; r < Hs - 1; ++r) {
        for (int c = 0; c < Ws; ++c) {
            const double len = (at(r + 1, c) - at(r, c)).norm();
            dv_raw(r, c) = len;
            if (valid(r, c) && valid(r + 1, c)) {
                ev_obs_vals.push_back(len);
                if (d_from_hole(r, c) >= 2.0 || d_from_hole(r + 1, c) >= 2.0) {
                    ev_outer_vals.push_back(len);
                }
            }
        }
    }
    for (int r = 0; r < Hs; ++r) {
        for (int c = 0; c < Ws - 1; ++c) {
            const double len = (at(r, c + 1) - at(r, c)).norm();
            dh_raw(r, c) = len;
            if (valid(r, c) && valid(r, c + 1)) {
                eh_obs_vals.push_back(len);
                if (d_from_hole(r, c) >= 2.0 || d_from_hole(r, c + 1) >= 2.0) {
                    eh_outer_vals.push_back(len);
                }
            }
        }
    }
    auto& ev_med_src = ev_outer_vals.empty() ? ev_obs_vals : ev_outer_vals;
    auto& eh_med_src = eh_outer_vals.empty() ? eh_obs_vals : eh_outer_vals;
    const double h_v = std::max(ev_med_src.empty() ? 2.0 : koiterExactMedian(ev_med_src), 0.25);
    const double h_h = std::max(eh_med_src.empty() ? 2.0 : koiterExactMedian(eh_med_src), 0.25);
    const double h_bar = std::sqrt(h_v * h_h);

    cv::Mat1b ev_mask(Hs - 1, Ws);
    Eigen::MatrixXd ev_cl((Hs - 1) * Ws, 1);
    for (int r = 0; r < Hs - 1; ++r) {
        for (int c = 0; c < Ws; ++c) {
            ev_mask(r, c) = (sub_m(r, c) || sub_m(r + 1, c)) ? uchar(1) : uchar(0);
            ev_cl(r * Ws + c, 0) = koiterClamp(dv_raw(r, c), win_lo * h_v, win_hi * h_v);
        }
    }
    const Eigen::MatrixXd ev_ext = koiterHarmonicExtend(ev_mask, ev_cl, Hs - 1, Ws);
    cv::Mat1d l_v_ref(Hs - 1, Ws);
    for (int r = 0; r < Hs - 1; ++r) {
        for (int c = 0; c < Ws; ++c) {
            l_v_ref(r, c) = std::max(ev_ext(r * Ws + c, 0), 0.25);
        }
    }

    cv::Mat1b eh_mask(Hs, Ws - 1);
    Eigen::MatrixXd eh_cl(Hs * (Ws - 1), 1);
    for (int r = 0; r < Hs; ++r) {
        for (int c = 0; c < Ws - 1; ++c) {
            eh_mask(r, c) = (sub_m(r, c) || sub_m(r, c + 1)) ? uchar(1) : uchar(0);
            eh_cl(r * (Ws - 1) + c, 0) = koiterClamp(dh_raw(r, c), win_lo * h_h, win_hi * h_h);
        }
    }
    const Eigen::MatrixXd eh_ext = koiterHarmonicExtend(eh_mask, eh_cl, Hs, Ws - 1);
    cv::Mat1d l_h_ref(Hs, Ws - 1);
    for (int r = 0; r < Hs; ++r) {
        for (int c = 0; c < Ws - 1; ++c) {
            l_h_ref(r, c) = std::max(eh_ext(r * (Ws - 1) + c, 0), 0.25);
        }
    }

    // 4-corner quad shear cosine averaged across the four quad corners.
    auto cornerCos = [](const Eigen::Vector3d& va, const Eigen::Vector3d& vb) -> double {
        const double la = std::max(va.norm(), 1e-8);
        const double lb = std::max(vb.norm(), 1e-8);
        return va.dot(vb) / (la * lb);
    };
    const int qH = Hs - 1;
    const int qW = Ws - 1;
    cv::Mat1d c_phi_raw(qH, qW);
    cv::Mat1b q_mask(qH, qW);
    std::vector<double> q_outer_vals, q_obs_vals;
    for (int r = 0; r < qH; ++r) {
        for (int c = 0; c < qW; ++c) {
            const Eigen::Vector3d u00 = at(r, c + 1) - at(r, c);
            const Eigen::Vector3d v00 = at(r + 1, c) - at(r, c);
            const Eigen::Vector3d u10 = at(r + 1, c + 1) - at(r + 1, c);
            const Eigen::Vector3d v10 = at(r + 1, c) - at(r, c);
            const Eigen::Vector3d u01 = at(r, c + 1) - at(r, c);
            const Eigen::Vector3d v01 = at(r + 1, c + 1) - at(r, c + 1);
            const Eigen::Vector3d u11 = at(r + 1, c + 1) - at(r + 1, c);
            const Eigen::Vector3d v11 = at(r + 1, c + 1) - at(r, c + 1);
            const double cp = 0.25 * (
                cornerCos(u00, v00) + cornerCos(u10, v10)
                + cornerCos(u01, v01) + cornerCos(u11, v11));
            c_phi_raw(r, c) = cp;
            q_mask(r, c) = (sub_m(r, c) || sub_m(r + 1, c) || sub_m(r, c + 1) || sub_m(r + 1, c + 1))
                ? uchar(1) : uchar(0);
            if (valid(r, c) && valid(r + 1, c) && valid(r, c + 1) && valid(r + 1, c + 1)) {
                q_obs_vals.push_back(cp);
                if (d_from_hole(r, c) >= 2.0 || d_from_hole(r + 1, c) >= 2.0
                    || d_from_hole(r, c + 1) >= 2.0 || d_from_hole(r + 1, c + 1) >= 2.0) {
                    q_outer_vals.push_back(cp);
                }
            }
        }
    }
    auto& q_med_src = q_outer_vals.empty() ? q_obs_vals : q_outer_vals;
    const double c_med = q_med_src.empty() ? 0.0 : koiterExactMedian(q_med_src);
    const double c_lo = std::max(-0.25, c_med - 0.08);
    const double c_hi = std::min(0.25, c_med + 0.08);
    Eigen::MatrixXd q_cl(qH * qW, 1);
    for (int r = 0; r < qH; ++r) {
        for (int c = 0; c < qW; ++c) {
            q_cl(r * qW + c, 0) = koiterClamp(c_phi_raw(r, c), c_lo, c_hi);
        }
    }
    const Eigen::MatrixXd q_ext = koiterHarmonicExtend(q_mask, q_cl, qH, qW);
    cv::Mat1d l_dp_ref(qH, qW), l_dm_ref(qH, qW);
    for (int r = 0; r < qH; ++r) {
        for (int c = 0; c < qW; ++c) {
            const double c_ref = koiterClamp(q_ext(r * qW + c, 0), -0.35, 0.35);
            const double lv_q = 0.5 * (l_v_ref(r, c) + l_v_ref(r, c + 1));
            const double lh_q = 0.5 * (l_h_ref(r, c) + l_h_ref(r + 1, c));
            const double base = lv_q * lv_q + lh_q * lh_q;
            const double cross = 2.0 * lv_q * lh_q * c_ref;
            l_dp_ref(r, c) = std::sqrt(std::max(base + cross, 0.0625));
            l_dm_ref(r, c) = std::sqrt(std::max(base - cross, 0.0625));
        }
    }

    // Baseline quad normals from initial smooth surface X_0 for admissibility guard.
    std::vector<Eigen::Vector3d> n0_q(static_cast<std::size_t>(qH * qW));
    for (int r = 0; r < qH; ++r) {
        for (int c = 0; c < qW; ++c) {
            const Eigen::Vector3d d1 = at(r + 1, c + 1) - at(r, c);
            const Eigen::Vector3d d2 = at(r + 1, c) - at(r, c + 1);
            n0_q[static_cast<std::size_t>(r * qW + c)] = koiterSafeUnit(d1.cross(d2));
        }
    }

    // Step 3: Fixed constant rank-1 collar curvature reference II_0 (conservative, alpha_curv=0.90).
    std::vector<Eigen::Vector3d> sm = X;
    std::vector<Eigen::Vector3d> sm_next = X;
    for (int pass = 0; pass < 2; ++pass) {
        sm_next = sm;
        for (int r = 1; r < Hs - 1; ++r) {
            for (int c = 1; c < Ws - 1; ++c) {
                sm_next[static_cast<std::size_t>(r * Ws + c)] =
                    0.5 * sm[static_cast<std::size_t>(r * Ws + c)]
                    + 0.125 * (sm[static_cast<std::size_t>((r - 1) * Ws + c)]
                             + sm[static_cast<std::size_t>((r + 1) * Ws + c)]
                             + sm[static_cast<std::size_t>(r * Ws + (c - 1))]
                             + sm[static_cast<std::size_t>(r * Ws + (c + 1))]);
            }
        }
        sm.swap(sm_next);
    }
    auto ps = [&](int r, int c) -> const Eigen::Vector3d& {
        const int cr = r < 0 ? 0 : (r >= Hs ? Hs - 1 : r);
        const int cc = c < 0 ? 0 : (c >= Ws ? Ws - 1 : c);
        return sm[static_cast<std::size_t>(cr * Ws + cc)];
    };

    Eigen::MatrixXd curv_in(Hs * Ws, 4);
    Eigen::MatrixXd n0_in(Hs * Ws, 3);
    for (int r = 0; r < Hs; ++r) {
        for (int c = 0; c < Ws; ++c) {
            const Eigen::Vector3d xu = 0.5 * (ps(r, c + 1) - ps(r, c - 1));
            const Eigen::Vector3d xv = 0.5 * (ps(r + 1, c) - ps(r - 1, c));
            const Eigen::Vector3d n0 = koiterSafeUnit(xu.cross(xv));
            const Eigen::Vector3d xuu = ps(r, c + 1) - 2.0 * ps(r, c) + ps(r, c - 1);
            const Eigen::Vector3d xvv = ps(r + 1, c) - 2.0 * ps(r, c) + ps(r - 1, c);
            const Eigen::Vector3d xuv = 0.25 * (
                ps(r + 1, c + 1) + ps(r - 1, c - 1) - ps(r - 1, c + 1) - ps(r + 1, c - 1));
            const double L_o = xuu.dot(n0);
            const double M_o = xuv.dot(n0);
            const double N_o = xvv.dot(n0);
            const double mag_o = std::sqrt(L_o * L_o + 2.0 * M_o * M_o + N_o * N_o);
            const int lin = r * Ws + c;
            curv_in(lin, 0) = L_o;
            curv_in(lin, 1) = M_o;
            curv_in(lin, 2) = N_o;
            curv_in(lin, 3) = mag_o;
            n0_in.row(lin) = n0.transpose();
        }
    }
    const Eigen::MatrixXd curv_har = koiterHarmonicExtend(sub_m, curv_in, Hs, Ws);
    const Eigen::MatrixXd n_ext = koiterHarmonicExtend(sub_m, n0_in, Hs, Ws);

    std::vector<double> Lh0(static_cast<std::size_t>(Hs * Ws));
    std::vector<double> Mh0(static_cast<std::size_t>(Hs * Ws));
    std::vector<double> Nh0(static_cast<std::size_t>(Hs * Ws));
    std::vector<Eigen::Vector3d> n_ref(static_cast<std::size_t>(Hs * Ws));
    for (int i = 0; i < Hs * Ws; ++i) {
        const double L_h = curv_har(i, 0);
        const double M_h = curv_har(i, 1);
        const double N_h = curv_har(i, 2);
        const double mag_h = curv_har(i, 3);
        const double frob = std::sqrt(L_h * L_h + 2.0 * M_h * M_h + N_h * N_h);
        const double rho = koiterClamp(frob / (mag_h + 1e-4), 0.0, 1.0);
        const double rho2 = rho * rho;
        const double tr_c = L_h + N_h;
        const double disc_c = std::hypot(L_h - N_h, 2.0 * M_h);
        const double l1_c = 0.5 * (tr_c + disc_c);
        const double l2_c = 0.5 * (tr_c - disc_c);
        const bool p1_c = std::fabs(l1_c) >= std::fabs(l2_c);
        const double kap_c = alpha_curv * rho2 * koiterClamp(p1_c ? l1_c : l2_c, -0.35, 0.35);
        const double ang_c = 0.5 * std::atan2(2.0 * M_h, L_h - N_h);
        const double cu = std::cos(ang_c);
        const double cv = std::sin(ang_c);
        const double vx = p1_c ? cu : -cv;
        const double vy = p1_c ? cv : cu;
        Lh0[static_cast<std::size_t>(i)] = kap_c * vx * vx;
        Mh0[static_cast<std::size_t>(i)] = kap_c * vx * vy;
        Nh0[static_cast<std::size_t>(i)] = kap_c * vy * vy;
        n_ref[static_cast<std::size_t>(i)] = koiterSafeUnit(n_ext.row(i).transpose());
    }

    std::vector<Eigen::Vector3d> b_vv_k(static_cast<std::size_t>((Hs - 2) * Ws));
    for (int r = 1; r < Hs - 1; ++r) {
        for (int c = 0; c < Ws; ++c) {
            const std::size_t i = static_cast<std::size_t>(r * Ws + c);
            b_vv_k[static_cast<std::size_t>((r - 1) * Ws + c)] = Nh0[i] * n_ref[i];
        }
    }
    std::vector<Eigen::Vector3d> b_uu_k(static_cast<std::size_t>(Hs * (Ws - 2)));
    for (int r = 0; r < Hs; ++r) {
        for (int c = 1; c < Ws - 1; ++c) {
            const std::size_t i = static_cast<std::size_t>(r * Ws + c);
            b_uu_k[static_cast<std::size_t>(r * (Ws - 2) + (c - 1))] = Lh0[i] * n_ref[i];
        }
    }
    std::vector<Eigen::Vector3d> b_uv_k(static_cast<std::size_t>(qH * qW));
    for (int r = 0; r < qH; ++r) {
        for (int c = 0; c < qW; ++c) {
            const std::size_t i00 = static_cast<std::size_t>(r * Ws + c);
            const std::size_t i10 = static_cast<std::size_t>((r + 1) * Ws + c);
            const std::size_t i01 = static_cast<std::size_t>(r * Ws + (c + 1));
            const std::size_t i11 = static_cast<std::size_t>((r + 1) * Ws + (c + 1));
            const double mh_q = 0.25 * (Mh0[i00] + Mh0[i10] + Mh0[i01] + Mh0[i11]);
            const Eigen::Vector3d n_q = koiterSafeUnit(
                0.25 * (n_ref[i00] + n_ref[i10] + n_ref[i01] + n_ref[i11]));
            b_uv_k[static_cast<std::size_t>(r * qW + c)] = mh_q * n_q;
        }
    }

    // Step 4: 2-phase Ceres LM continuation (Phase A -> Phase B).
    const double eps_k = 0.05 * h_bar;
    if (max_iters > 0) {
        const int it_a = std::min(2, max_iters);
        solveKoiterPhase(X, sub_m, valid, l_v_ref, l_h_ref, l_dp_ref, l_dm_ref,
                         b_vv_k, b_uu_k, b_uv_k, n0_q,
                         h_bar, mu_s, mu_b_a, mu_dev_a, w_rim, eps_k, it_a, Hs, Ws);
        solveKoiterPhase(X, sub_m, valid, l_v_ref, l_h_ref, l_dp_ref, l_dm_ref,
                         b_vv_k, b_uu_k, b_uv_k, n0_q,
                         h_bar, mu_s, mu_b_b, mu_dev_b, w_rim, eps_k, max_iters, Hs, Ws);
    }

    // Step 5: Stage entire component in float32 and verify safety guards atomically.
    std::vector<cv::Vec3f> proposal(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
        const Eigen::Vector3d& p = at(cells[i].y, cells[i].x);
        for (int k = 0; k < 3; ++k) {
            const double v = p[k] + double(origin[k]);
            if (!std::isfinite(v) || v < 0.0 || v > std::numeric_limits<float>::max()) {
                return false;
            }
            proposal[static_cast<std::size_t>(i)][k] = static_cast<float>(v);
        }
    }
    const cv::Point steps[4] = {{0, -1}, {0, 1}, {-1, 0}, {1, 0}};
    for (int i = 0; i < count; ++i) {
        const cv::Vec3f& pi = proposal[static_cast<std::size_t>(i)];
        for (const auto& step : steps) {
            const cv::Point q = cells[i] + step;
            const int kq = idx(q);
            const cv::Vec3f& other = kq >= 0
                ? proposal[static_cast<std::size_t>(kq)]
                : roi(q);
            const double distance = cv::norm(cv::Vec3d(pi) - cv::Vec3d(other));
            if (!(distance > 0.001 && distance <= 8.0)) return false;
        }
    }

    // The mesher emits both triangles of each complete quad; every one the fill
    // completes must keep the orientation of the surrounding observed surface.
    auto staged = [&](int r, int c) -> Eigen::Vector3d {
        const int k = idx(r, c);
        const cv::Vec3f& v = k >= 0 ? proposal[static_cast<std::size_t>(k)] : roi(r, c);
        return Eigen::Vector3d(v[0], v[1], v[2]);
    };
    Eigen::MatrixXd n_obs = Eigen::MatrixXd::Zero(qH * qW, 3);
    for (int r = 0; r < qH; ++r) {
        for (int c = 0; c < qW; ++c) {
            if (q_mask(r, c)) continue;
            const Eigen::Vector3d d1 = staged(r + 1, c + 1) - staged(r, c);
            const Eigen::Vector3d d2 = staged(r + 1, c) - staged(r, c + 1);
            n_obs.row(r * qW + c) = koiterSafeUnit(d1.cross(d2)).transpose();
        }
    }
    const Eigen::MatrixXd n_sur = koiterHarmonicExtend(q_mask, n_obs, qH, qW);
    const double min_tri = 1e-4 * h_bar * h_bar;
    for (int r = 0; r < qH; ++r) {
        for (int c = 0; c < qW; ++c) {
            if (!q_mask(r, c)) continue;
            const Eigen::Vector3d n = koiterSafeUnit(n_sur.row(r * qW + c).transpose());
            const Eigen::Vector3d p00 = staged(r, c);
            const Eigen::Vector3d p01 = staged(r, c + 1);
            const Eigen::Vector3d p10 = staged(r + 1, c);
            const Eigen::Vector3d p11 = staged(r + 1, c + 1);
            const double a0 = (p00 - p10).cross(p01 - p10).dot(n);
            const double a1 = (p01 - p10).cross(p11 - p10).dot(n);
            if (!(a0 > min_tri && a1 > min_tri)) return false;
        }
    }

    for (int i = 0; i < count; ++i) {
        roi(cells[i]) = proposal[static_cast<std::size_t>(i)];
    }
    return true;
}

} // namespace

int inpaintSurfaceHolesKoiter(cv::Mat_<cv::Vec3f>& points,
                              int max_iters,
                              const cv::Mat1b& excluded_mask)
{
    const bool has_excluded = !excluded_mask.empty();
    if (has_excluded && excluded_mask.size() != points.size()) {
        throw std::invalid_argument("excluded_mask must match points size");
    }
    if (points.empty()) return 0;
    cv::Mat1b missing(points.size());
    for (int y = 0; y < points.rows; ++y) {
        for (int x = 0; x < points.cols; ++x) {
            missing(y, x) = (!isValid(points(y, x)) || (has_excluded && excluded_mask(y, x) != 0))
                ? uchar(1) : uchar(0);
        }
    }

    cv::Mat labels, stats, centroids;
    const int components = cv::connectedComponentsWithStats(missing, labels, stats, centroids, 8);
    constexpr int guard_margin = 7;
    constexpr int solve_pad = 4;
    const cv::Rect full(0, 0, points.cols, points.rows);
    int filled = 0;
    for (int i = 1; i < components; ++i) {
        const int* s = stats.ptr<int>(i);
        const int n = s[cv::CC_STAT_AREA];
        const int w = s[cv::CC_STAT_WIDTH];
        const int h = s[cv::CC_STAT_HEIGHT];
        if (n > 6000 || w > 112 || h > 112) continue;
        const cv::Rect guardArea(s[cv::CC_STAT_LEFT] - guard_margin,
                                 s[cv::CC_STAT_TOP] - guard_margin,
                                 w + 2 * guard_margin,
                                 h + 2 * guard_margin);
        if ((guardArea & full) != guardArea) continue;
        const cv::Mat1b guardMask = missing(guardArea);
        if (cv::countNonZero(guardMask) != n) continue;
        if (has_excluded && cv::countNonZero(excluded_mask(guardArea)) != 0) continue;

        bool neg_anchor = false;
        const cv::Mat_<cv::Vec3f> guardRoi = points(guardArea);
        for (int y = 0; y < guardRoi.rows && !neg_anchor; ++y) {
            for (int x = 0; x < guardRoi.cols; ++x) {
                if (!guardMask(y, x)) {
                    const auto& v = guardRoi(y, x);
                    if (v[0] < 0.f || v[1] < 0.f || v[2] < 0.f) {
                        neg_anchor = true;
                        break;
                    }
                }
            }
        }
        if (neg_anchor) continue;

        const cv::Rect solveArea(s[cv::CC_STAT_LEFT] - solve_pad,
                                 s[cv::CC_STAT_TOP] - solve_pad,
                                 w + 2 * solve_pad,
                                 h + 2 * solve_pad);
        if (fillKoiterComponent(points(solveArea), missing(solveArea), n, max_iters)) {
            filled += n;
        }
    }
    return filled;
}

} // namespace vc::core::util
