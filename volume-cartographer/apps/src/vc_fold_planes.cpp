// vc_fold_planes <strip store> <crossings.bin> <slice json> <annotated tif> <out dir> [R] [extent]   |   ... <out dir> slices
// (strip store: only its strip points are read; crossings.bin: vc_fold_crossing_cache)
// ("slices": only the <name>_slice_* planes, no fit)
// Fold planes (axial surfaces) as meshes from hand-painted fold traces: every connected component of the tif's "fold"
// page (> 127, 8-connected) is one fold; its painted line is where the fold's axial surface cuts the slice.
// Turn model: frame e_v (axial surface normal), e_t (hinge axis), e_c = e_v x e_t (the sheet normal at the
// hinge). A sample at signed distance s = (x - X).e_v from the axial surface has the model normal (a line, unsigned)
//   n(s) = cos th e_c + sin th e_v,  th = Theta (T(s) - 1/2),
//   T(s) = (G(s + L/2) - G(s - L/2) + L) / (2L),  G(x) = x erf(x/w) + w/sqrt(pi) exp(-x^2/w^2)
// (trapezoid curvature: flat top L, erf ramps w; Theta in [-180, 180] deg, the sign = turn direction; 180 with small
// L, w = a long fold whose limbs face each other).
// Data, no signs and no fibre-normal pass: the measured H-V crossings (crossings.bin: connector = base b - base a =
// the sheet normal there, an unsigned line, at fibre a's strip point at the crossing's arc) and the strip points of
// every fibre with its direction d (from the neighbouring points), within R of a window centre, Gaussian weight
// sigma R/2, crossings and fibre points each half the window's weight. Residuals: crossing n x n_model
// (|.|^2 = 1 - (n . n_model)^2), fibre point d . n_model (the fibre lies in the sheet).
// E = weighted sum of those squares; flat reference E_flat = E of the best single normal; score = E_flat - E.
// 1. Trace: the longest path through the component's 8 x 8 px cell centroids (neighbours within 12 px; side branches
//    dropped), resampled every 8 px (64 voxels) = the mesh rows; tangent c from the path.
// 2. Start (per row, Levenberg-Marquardt, numeric Jacobian, at most 1500 samples per window): seed fit through the
//    row's trace point holding c (free: tilt about c, hinge axis within the surface, Theta, L, w; starts Theta +-60,
//    +-120, 180 deg), then 64-voxel steps along +-e_t up to <extent>
//    (default 1024) with priors to the previous step (shift 100 vx, rotations 0.15 rad, Theta 30 deg, log L, log w 0.5),
//    the shift averaged over neighbouring rows; without data (< 100 samples) a row continues straight.
// 3. Surface solve (Ceres, one problem per trace, 8 in parallel with 4 threads each; sparse Schur (SuiteSparse) with the vertex frames eliminated): a grid mesh, rows along the trace x columns -extent..extent along
//    the hinge axis, unknowns per vertex: position, its own frame e_v, e_t (unit vectors) and Theta, log L, log w.
//    Terms (data residuals per vertex sum to 2 E, i.e. O(1)):
//    data: the vertex's window (at most 64 samples, even stride, fixed at the start position), residual
//      sqrt(w / W) (n x n_model, d . n_model) with the vertex frame -> the data moves a vertex only along its e_v;
//    frames oriented consistently per trace first (flood fill, (e_v, Theta) ~ (-e_v, -Theta)); 0.3 x: e_v tied to the
//      mesh normal with one sign per trace (central differences; sigma 0.1), the hinge axis e_t free within the surface
//      (e_v . e_t, sigma 0.01), edge length - 64 vx (sigma 4 vx) along rows and columns, second differences of
//      positions along rows and columns and the quad twist (sigma 4 vx), right quad corners (cosine, sigma 0.05; two
//      opposite corners per quad), neighbour differences of Theta (5 deg), log L, log w (0.1);
//    the trace row held in the slice plane (sigma 1 vx) and, 0.3 x, along the painted trace (sigma 8 vx: the grid stays
//      registered to the painting) and pulled only slightly across it within the slice (sigma 1600 vx: it may move to
//      where the surface is smoothest and the turn strongest).
//    Per vertex the score (fold vs flat over the whole window) is information only, no pass / fail.
// 4./5. Per vertex after the solve (frame fixed), on its own window of RC = 250 voxels (Gaussian sigma RC/2, as the
//    data windows), residuals as E_fold, two models:
//    curve: a fold bent around a hinge line parallel to e_t at c0 along e_c from the vertex, closing towards sigma e_c
//      (sigma = +-1). At (s, c) (c = (x - X) . e_c) the polar angle phi = atan2(s, sigma (c - c0)) clamped to
//      [phi_a, phi_b] (phi_a in [-90, 0] deg: the s < 0 limb, phi_b in [0, 90]: the s > 0 limb, independent) gives the
//      normal cos(phi) sigma e_c + sin(phi) e_v: radial in the hinge (phi_a < phi < phi_b), each limb rigid beyond it.
//      Levenberg-Marquardt on phi_a, phi_b, c0 in [-RC, RC] (the fit range: a hinge further out is not observed; starts
//      sigma +-1 x c0 -RC/2, 0, RC/2, phi -+|Theta|/2): e_curve. hinge_c = sigma c0 = distance from the vertex to the hinge line along the
//      closing direction close_x/y/z = sigma e_c (> 0: the vertex lies between the limbs, the bend is hinge_c out).
//      With the hinge out of the window it is exactly the limbs model below.
//      Then smoothed along the plane, one Ceres solve per trace (frames and positions fixed): one closing direction per
//      trace (sigma per vertex = the sign of e_c . the trace's turn_w-weighted mean closing direction), unknowns phi_a,
//      phi_b, c0 per vertex; data = the curve's residuals on the vertex's 64-sample window (as the surface solve), 0.3 x
//      neighbour differences (rows and columns) of phi_a, phi_b (sigma 5 deg) and of the hinge line position X + c0 e_c
//      along e_c (sigma 50 voxels): where the hinge lies outside a vertex's window its neighbours carry it in. Must
//      converge (else an error). e_curve, turn_w, the limbs and the model choice use the smoothed curve.
//    limbs: two rigid sheets, normal cos(a) e_c + sin(a) e_v with an angle per side of the plane (theta_a: s < 0,
//      theta_b: s > 0), each the closed-form best fit (2 x 2 eigenproblem) to the window's samples outside the curve's
//      hinge (the turn zone phi_a < phi < phi_b); e_limbs = their misfit on all samples, the turn zone included (the
//      turn's fibres and crossings count against them without bending them).
//    turn_w = the share of the window's weight in the curve's turn zone.
//    model_raw = 1 (limbs) where the limbs are nearly parallel (phi_b - phi_a >= 150 deg: a hairpin; any lesser turn
//    keeps the curve) and the bend is not established: turn_w < 5 %, or the hinge at the edge of the fit range (|hinge_c| >= 0.98 RC),
//    or e_limbs <= e_curve; else 0 (the curve). model = model_raw by majority over +-3 rows along the trace (same col).
// Out: <out>/<name>_planes.tsv (one row per vertex; the columns of steps 4, 5 at the end), <name>_planes.obj (one group per trace), <name>_slice_<m512|0|p512>
// .obj/.mtl/.jpg (the CT planes at -512, 0, +512 voxels along the slice normal as textured quads),
// <name>_planes.jpg: CT at -512, -256, 0, +256, +512 voxels along the slice normal around the folds with the mesh cut by each plane (yellow
// |Theta| 0 -> red 180 deg; grey = a corner without data), painted trace outlined cyan on the 0 panel.
#include "FoldToolCommon.hpp"
#include <ceres/ceres.h>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <omp.h>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <map>
#include <unordered_map>

namespace {
struct Sample {
    cv::Vec3d p, n, d;  // position, crossing normal (sign meaningless), fibre direction
};
struct Frame {
    cv::Vec3d ev, et, ec;
};
struct Cell {
    cv::Vec3d X;
    Frame f;
    double theta = 0, L = 0, w = 0, score = 0, eFlat = 0, eFold = 0, thA = 0, thB = 0, eLimbs = 0, phA = 0, phB = 0, c0 = 0, eCurve = 0, turnW = 0;
    int sigma = 1;
    int n = 0;
    bool data = false;  // >= 100 samples in the window
};
constexpr double kDeg = 180. / M_PI, STEP = 64, MU = .1, MUR = .3, RC = 250;  // RC: the curve / limbs window (steps 4/5)  // MU: start priors, MUR: surface solve regularisation

template <class T>
T turnT(const T& s, const T& L, const T& w)
{
    using std::erf;
    using std::exp;
    const auto g = [&w](const T& x) { return x * erf(x / w) + w / std::sqrt(M_PI) * exp(-(x / w) * (x / w)); };
    return (g(s + .5 * L) - g(s - .5 * L) + L) / (2. * L);
}
cv::Matx33d axisRot(const cv::Vec3d& a, double ang)
{
    const double c = std::cos(ang), s = std::sin(ang);
    const cv::Matx33d K(0, -a[2], a[1], a[2], 0, -a[0], -a[1], a[0], 0);
    return c * cv::Matx33d::eye() + s * K + (1 - c) * cv::Matx33d(a * a.t());
}
// q: 0 shift along base e_v, 1..3 rotations about base e_v, e_t, e_c, 4 Theta, 5 log L, 6 log w
Frame rotated(const Frame& F, const double* q)
{
    const cv::Matx33d R = axisRot(F.ec, q[3]) * axisRot(F.et, q[2]) * axisRot(F.ev, q[1]);
    Frame f{R * F.ev, R * F.et, {}};
    f.ec = f.ev.cross(f.et);
    return f;
}

struct Window {
    std::vector<const Sample*> s;
    std::vector<double> w;
    double W = 0;
};

// the start: one cell's LM fit
struct Fit {
    const Window& win;
    cv::Vec3d X0;
    Frame F;
    double prior[7], sigma[7];  // sigma 0: no prior
    bool free[7];
    void residuals(const double* q, std::vector<double>& r) const
    {
        const Frame f = rotated(F, q);
        const cv::Vec3d X = X0 + q[0] * F.ev;
        const double L = std::exp(q[5]), w = std::exp(q[6]);
        r.clear();
        for (std::size_t i = 0; i < win.s.size(); ++i) {
            const double s = (win.s[i]->p - X).dot(f.ev), th = q[4] * (turnT(s, L, w) - .5);
            const cv::Vec3d m = std::cos(th) * f.ec + std::sin(th) * f.ev, c = win.s[i]->n.cross(m);
            const double k = std::sqrt(win.w[i] / win.W);
            r.insert(r.end(), {k * c[0], k * c[1], k * c[2], k * win.s[i]->d.dot(m)});
        }
        for (int j = 0; j < 7; ++j)
            if (sigma[j] > 0) r.push_back(MU * (q[j] - prior[j]) / sigma[j]);
    }
    double cost(const double* q, std::vector<double>& r) const
    {
        residuals(q, r);
        double c = 0;
        for (double x : r) c += x * x;
        return c;
    }
    double solve(double* q) const
    {
        static const double H[7] = {.5, 1e-4, 1e-4, 1e-4, 1e-4, 1e-3, 1e-3};
        std::vector<int> fv;
        for (int j = 0; j < 7; ++j)
            if (free[j]) fv.push_back(j);
        const int m = int(fv.size());
        std::vector<double> r, r2;
        double c = cost(q, r), lambda = 1e-3;
        for (int it = 0; it < 40; ++it) {
            cv::Mat J(int(r.size()), m, CV_64F);
            for (int k = 0; k < m; ++k) {
                double qq[7];
                std::copy(q, q + 7, qq);
                qq[fv[k]] += H[fv[k]];
                residuals(qq, r2);
                for (std::size_t i = 0; i < r.size(); ++i) J.at<double>(int(i), k) = (r2[i] - r[i]) / H[fv[k]];
            }
            const cv::Mat rv(int(r.size()), 1, CV_64F, r.data());
            const cv::Mat A = J.t() * J, g = J.t() * rv;
            bool improved = false;
            for (int tries = 0; tries < 8 && !improved; ++tries) {
                cv::Mat Ad = A.clone();
                for (int k = 0; k < m; ++k) Ad.at<double>(k, k) += lambda * (A.at<double>(k, k) + 1e-9);
                cv::Mat dq;
                cv::solve(Ad, -g, dq, cv::DECOMP_CHOLESKY);
                double qq[7];
                std::copy(q, q + 7, qq);
                for (int k = 0; k < m; ++k) qq[fv[k]] += dq.at<double>(k);
                qq[4] = std::clamp(qq[4], -M_PI, M_PI);
                qq[5] = std::clamp(qq[5], 0., std::log(4000.));
                qq[6] = std::clamp(qq[6], std::log(2.), std::log(2000.));
                const double c2 = cost(qq, r2);
                if (c2 < c) {
                    std::copy(qq, qq + 7, q);
                    r.swap(r2);
                    const double rel = (c - c2) / c;
                    c = c2;
                    lambda = std::max(1e-7, lambda / 3);
                    improved = true;
                    if (rel < 1e-6) it = 40;
                } else
                    lambda *= 4;
            }
            if (!improved) break;
        }
        return c;
    }
};

// E_fold, E_flat of a frame + turn over a window
void energies(const Window& win, const cv::Vec3d& X, const Frame& f, double theta, double L, double w, Cell& c)
{
    cv::Matx33d M = cv::Matx33d::zeros();
    double e = 0, nn = 0;
    for (std::size_t i = 0; i < win.s.size(); ++i) {
        const Sample& q = *win.s[i];
        const double s = (q.p - X).dot(f.ev), th = theta * (turnT(s, L, w) - .5);
        const cv::Vec3d m = std::cos(th) * f.ec + std::sin(th) * f.ev;
        const double nm = q.n.dot(m), dm = q.d.dot(m);
        e += win.w[i] * (q.n.dot(q.n) - nm * nm + dm * dm);
        M += win.w[i] * (q.n * q.n.t() - q.d * q.d.t());
        nn += win.w[i] * q.n.dot(q.n);
    }
    cv::Matx31d ev;
    cv::eigen(M * (1. / win.W), ev);
    c.eFold = e / win.W;
    c.eFlat = nn / win.W - ev(0);
    c.score = c.eFlat - c.eFold;
}

// steps 4/5 (header): curve around a hinge line at c0 along e_c with independent limbs; limbs outside its turn zone
inline double curvePhi(const cv::Vec3d& r, const Frame& f, double c0, int sigma)
{
    return std::atan2(r.dot(f.ev), sigma * (r.dot(f.ec) - c0));
}
void curveResiduals(const Window& win, const cv::Vec3d& X, const Frame& f, const double* q, int sigma, std::vector<double>& out)
{
    out.clear();
    for (std::size_t i = 0; i < win.s.size(); ++i) {
        const Sample& p = *win.s[i];
        const double phi = std::clamp(curvePhi(p.p - X, f, q[2], sigma), q[0], q[1]);
        const cv::Vec3d m = std::cos(phi) * sigma * f.ec + std::sin(phi) * f.ev, c = p.n.cross(m);
        const double k = std::sqrt(win.w[i] / win.W);
        out.insert(out.end(), {k * c[0], k * c[1], k * c[2], k * p.d.dot(m)});
    }
}
void curveFit(const Window& win, Cell& c, double theta0, double R)
{
    c.eCurve = INFINITY;
    const double lo[3] = {-M_PI / 2, 0, -R}, hi[3] = {0, M_PI / 2, R}, h[3] = {1e-4, 1e-4, 1.};
    const double t0 = std::clamp(.5 * std::abs(theta0), .02, M_PI / 2);
    std::vector<double> r, r2, rj;
    for (const int sg : {1, -1})
        for (const double cs : {-R / 2, 0., R / 2}) {
            double q[3] = {-t0, t0, cs}, lambda = 1e-3;
            const auto cost = [&](const double* x, std::vector<double>& v) {
                curveResiduals(win, c.X, c.f, x, sg, v);
                double e = 0;
                for (double z : v) e += z * z;
                return e;
            };
            double e = cost(q, r);
            for (int it = 0; it < 50; ++it) {
                cv::Mat J(int(r.size()), 3, CV_64F);
                for (int k = 0; k < 3; ++k) {
                    double x[3] = {q[0], q[1], q[2]};
                    const double hk = x[k] + h[k] > hi[k] ? -h[k] : h[k];
                    x[k] += hk;
                    curveResiduals(win, c.X, c.f, x, sg, rj);
                    for (std::size_t i = 0; i < r.size(); ++i) J.at<double>(int(i), k) = (rj[i] - r[i]) / hk;
                }
                const cv::Mat rv(int(r.size()), 1, CV_64F, r.data()), A = J.t() * J, g = J.t() * rv;
                bool improved = false;
                for (int tries = 0; tries < 10 && !improved; ++tries) {
                    cv::Mat Ad = A.clone();
                    for (int k = 0; k < 3; ++k) Ad.at<double>(k, k) += lambda * (A.at<double>(k, k) + 1e-9) + 1e-12;
                    cv::Mat dq;
                    cv::solve(Ad, -g, dq, cv::DECOMP_CHOLESKY);
                    double x[3];
                    for (int k = 0; k < 3; ++k) x[k] = std::clamp(q[k] + dq.at<double>(k), lo[k], hi[k]);
                    const double e2 = cost(x, r2);
                    if (e2 < e) {
                        const double rel = (e - e2) / std::max(e, 1e-12);
                        std::copy(x, x + 3, q);
                        r.swap(r2);
                        e = e2;
                        lambda = std::max(1e-7, lambda / 3);
                        improved = true;
                        if (rel < 1e-7) it = 50;
                    } else
                        lambda *= 4;
                }
                if (!improved) break;
            }
            if (e < c.eCurve) { c.eCurve = e; c.phA = q[0]; c.phB = q[1]; c.c0 = q[2]; c.sigma = sg; }
        }
}
void limbsFit(const Window& win, Cell& c)
{
    // per side the 2 x 2 matrix sum w (n n^T - d d^T) in the (e_c, e_v) basis over the samples outside the curve's turn
    // zone; best angle = its top eigenvector
    double A[2][3] = {};
    c.turnW = 0;
    for (std::size_t i = 0; i < win.s.size(); ++i) {
        const Sample& q = *win.s[i];
        const cv::Vec3d r = q.p - c.X;
        const double phi = curvePhi(r, c.f, c.c0, c.sigma);
        if (phi > c.phA && phi < c.phB) { c.turnW += win.w[i] / win.W; continue; }
        const int side = r.dot(c.f.ev) > 0;
        const double n0 = q.n.dot(c.f.ec), n1 = q.n.dot(c.f.ev), d0 = q.d.dot(c.f.ec), d1 = q.d.dot(c.f.ev), w = win.w[i];
        A[side][0] += w * (n0 * n0 - d0 * d0);
        A[side][1] += w * (n0 * n1 - d0 * d1);
        A[side][2] += w * (n1 * n1 - d1 * d1);
    }
    const double a = .5 * std::atan2(2 * A[0][1], A[0][0] - A[0][2]), b = .5 * std::atan2(2 * A[1][1], A[1][0] - A[1][2]);
    double e = 0;
    for (std::size_t i = 0; i < win.s.size(); ++i) {
        const Sample& q = *win.s[i];
        const double t = (q.p - c.X).dot(c.f.ev) > 0 ? b : a;
        const cv::Vec3d m = std::cos(t) * c.f.ec + std::sin(t) * c.f.ev;
        const double nm = q.n.dot(m), dm = q.d.dot(m);
        e += win.w[i] * (q.n.dot(q.n) - nm * nm + dm * dm);
    }
    c.thA = a;
    c.thB = b;
    c.eLimbs = e / win.W;
}

// step 5 smoothing: the curve's data term per vertex (frame, position, sigma fixed), unknowns phi_a, phi_b, c0
struct CurveData {
    std::vector<cv::Vec3d> p, n, d;
    std::vector<double> k;
    cv::Vec3d X, ev, ec;
    double sigma = 1;
    template <class T>
    bool operator()(const T* q, T* r) const
    {
        using std::atan2;
        using std::cos;
        using std::sin;
        for (std::size_t i = 0; i < p.size(); ++i) {
            const cv::Vec3d x = p[i] - X;
            T phi = atan2(T(x.dot(ev)), T(sigma) * (T(x.dot(ec)) - q[2]));
            if (phi < q[0]) phi = q[0];
            if (phi > q[1]) phi = q[1];
            const T cs = cos(phi) * sigma, sn = sin(phi);
            T m[3];
            for (int j = 0; j < 3; ++j) m[j] = cs * ec[j] + sn * ev[j];
            const T c0 = n[i][1] * m[2] - n[i][2] * m[1], c1 = n[i][2] * m[0] - n[i][0] * m[2], c2 = n[i][0] * m[1] - n[i][1] * m[0];
            r[4 * i] = k[i] * c0;
            r[4 * i + 1] = k[i] * c1;
            r[4 * i + 2] = k[i] * c2;
            r[4 * i + 3] = k[i] * (d[i][0] * m[0] + d[i][1] * m[1] + d[i][2] * m[2]);
        }
        return true;
    }
};
struct CurveSmooth {  // neighbours a, b: phi_a, phi_b differences, hinge line position along e_c of a
    double ka, kh, base, ecab;  // base = (X_a - X_b) . ec_a, ecab = ec_b . ec_a
    template <class T>
    bool operator()(const T* a, const T* b, T* r) const
    {
        r[0] = ka * (a[0] - b[0]);
        r[1] = ka * (a[1] - b[1]);
        r[2] = kh * (T(base) + a[2] - b[2] * ecab);
        return true;
    }
};

// surface solve terms. Position blocks: 0 the vertex, a0/a1 and t0/t1 the row / column neighbours the tangents are
// taken between (0 = the vertex itself at a border); block qi: Theta, log L, log w.
template <class T>
using V3 = Eigen::Matrix<T, 3, 1>;
template <class T>
void meshFrame(T const* const* b, int a0, int a1, int t0, int t1, double sv, V3<T>& ev, V3<T>& et, V3<T>& ec)
{
    const auto P = [&](int j) { return V3<T>(b[j][0], b[j][1], b[j][2]); };
    const V3<T> a = P(a1) - P(a0), t = P(t1) - P(t0);
    ev = a.cross(t);
    ev = ev / ev.norm() * T(sv);
    et = t - t.dot(ev) * ev;
    et = et / et.norm();
    ec = ev.cross(et);
}
// data: blocks X, the vertex frame (e_v, e_t: two unit vectors, own unknowns), Theta / log L / log w
struct DataCost {
    std::vector<cv::Vec3d> p, n, d;
    std::vector<double> k;  // sqrt(w / W)
    template <class T>
    bool operator()(T const* const* b, T* r) const
    {
        const V3<T> X(b[0][0], b[0][1], b[0][2]), ev(b[1][0], b[1][1], b[1][2]), et(b[1][3], b[1][4], b[1][5]);
        const V3<T> ec = ev.cross(et);
        using std::cos;
        using std::exp;
        using std::sin;
        const T th0 = b[2][0], L = exp(b[2][1]), w = exp(b[2][2]);
        for (std::size_t i = 0; i < p.size(); ++i) {
            const V3<T> x = V3<T>(T(p[i][0]), T(p[i][1]), T(p[i][2]));
            const T th = th0 * (turnT(T((x - X).dot(ev)), L, w) - .5);
            const V3<T> m = cos(th) * ec + sin(th) * ev;
            const V3<T> c = V3<T>(T(n[i][0]), T(n[i][1]), T(n[i][2])).cross(m);
            for (int j = 0; j < 3; ++j) r[4 * i + j] = k[i] * c[j];
            r[4 * i + 3] = k[i] * (T(d[i][0]) * m[0] + T(d[i][1]) * m[1] + T(d[i][2]) * m[2]);
        }
        return true;
    }
};
// the vertex frame tied to the mesh: e_v to the mesh normal (sign sv from the start), e_t (the hinge axis) free within
// the surface: e_v . e_t = 0. Blocks: positions as in meshFrame, then the frame (e_v, e_t).
struct FrameTie {
    int a0, a1, t0, t1, iv;
    double sv, k, kOrth;
    template <class T>
    bool operator()(T const* const* b, T* r) const
    {
        V3<T> mv, mt, mc;
        meshFrame(b, a0, a1, t0, t1, sv, mv, mt, mc);
        const V3<T> ev(b[iv][0], b[iv][1], b[iv][2]), et(b[iv][3], b[iv][4], b[iv][5]);
        for (int j = 0; j < 3; ++j) r[j] = k * (ev[j] - mv[j]);
        r[3] = kOrth * ev.dot(et);
        return true;
    }
};
struct Spacing {
    double len, k;
    template <class T>
    bool operator()(const T* a, const T* b, T* r) const
    {
        const V3<T> d(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
        r[0] = k * (d.norm() - len);
        return true;
    }
};
struct Bend {
    double k;
    template <class T>
    bool operator()(const T* a, const T* b, const T* c, T* r) const
    {
        for (int j = 0; j < 3; ++j) r[j] = k * (a[j] - 2. * b[j] + c[j]);
        return true;
    }
};
// quad stiffening: twist (mixed second difference) of a quad a b c d (a = (i,k), b = (i+1,k), c = (i+1,k+1), d = (i,k+1))
struct Twist {
    double k;
    template <class T>
    bool operator()(const T* a, const T* b, const T* c, const T* d, T* r) const
    {
        for (int j = 0; j < 3; ++j) r[j] = k * (c[j] - b[j] - d[j] + a[j]);
        return true;
    }
};
// quad stiffening: right angle at a corner (cosine between its two edges)
struct Square {
    double k;
    template <class T>
    bool operator()(const T* o, const T* a, const T* b, T* r) const
    {
        const V3<T> u(a[0] - o[0], a[1] - o[1], a[2] - o[2]), v(b[0] - o[0], b[1] - o[1], b[2] - o[2]);
        r[0] = k * u.dot(v) / (u.norm() * v.norm());
        return true;
    }
};
struct QSmooth {
    double k[3];
    template <class T>
    bool operator()(const T* a, const T* b, T* r) const
    {
        for (int j = 0; j < 3; ++j) r[j] = k[j] * (a[j] - b[j]);
        return true;
    }
};
// the trace row: held in the slice plane (normal p) and along the painted trace (in-slice tangent c), pulled only
// slightly across it (in the slice, perpendicular to c)
struct Pin {
    double x[3], p[3], c[3], kAcross, kAlong, kOut;
    template <class T>
    bool operator()(const T* a, T* r) const
    {
        const T d[3] = {a[0] - x[0], a[1] - x[1], a[2] - x[2]};
        const T out = d[0] * p[0] + d[1] * p[1] + d[2] * p[2], along = d[0] * c[0] + d[1] * c[1] + d[2] * c[2];
        for (int j = 0; j < 3; ++j) r[j] = kAcross * (d[j] - out * p[j] - along * c[j]);
        r[3] = kOut * out;
        r[4] = kAlong * along;
        return true;
    }
};

template <class V>
std::string pcts(std::vector<V> v, std::initializer_list<int> ps)
{
    if (v.empty()) return "-";
    std::sort(v.begin(), v.end());
    std::string s;
    for (int p : ps) s += (s.empty() ? "" : " / ") + std::to_string(v[std::min(v.size() - 1, v.size() * p / 100)]).substr(0, 6);
    return s;
}
}  // namespace

int main(int argc, char** argv)
{
    if (argc < 6 || argc > 8) {
        std::cerr << "usage: vc_fold_planes store crossings.bin slice.json annotated.tif out_dir [R] [extent] | slices\n";
        return 2;
    }
    const auto t0 = std::chrono::steady_clock::now();
    omp_set_num_threads(std::min(32, omp_get_max_threads()));
    const std::string store = argv[1], crossPath = argv[2], jsonPath = argv[3], tifPath = argv[4], out = argv[5];
    const bool slicesOnly = argc == 7 && std::string(argv[6]) == "slices";
    const double R = argc > 6 && !slicesOnly ? std::stod(argv[6]) : 500, EXT = argc > 7 ? std::stod(argv[7]) : 1024;
    const int K = int(EXT / STEP), NC = 2 * K + 1;
    nlohmann::json meta;
    std::ifstream(jsonPath) >> meta;
    const auto vec = [&](const char* k) { return cv::Vec3d(meta[k][0], meta[k][1], meta[k][2]); };
    const cv::Vec3d O = vec("origin"), U = vec("u"), V = vec("v"), P = vec("normal");
    const double PX = meta["voxels_per_px"];
    const std::string name = std::filesystem::path(tifPath).stem().string();
    const cv::Mat fold = readLayer(tifPath, "fold");
    if (fold.empty()) throw std::runtime_error("no page named fold in " + tifPath);
    if (fold.cols != int(meta["width_px"]) || fold.rows != int(meta["height_px"]))
        throw std::runtime_error("fold page size differs from the slice json");
    cv::Mat lab, stats, cents;
    const int ncomp = cv::connectedComponentsWithStats(fold > 127, lab, stats, cents, 8, CV_32S);

    // render: CT at offsets along the slice normal, around the traces, with the mesh cut by each plane (panels jpg
    // unless only the slices are wanted); the -512 / 0 / +512 planes as textured quads
    // CT panels around the traces at offsets along the slice normal: sampled in the background while the fit runs
    // (8 reader threads), cached as <out>/<name>_ct_<off>_<box>.png so a rerun with the same traces skips them
    constexpr std::array<double, 5> OFFS{-512., -256., 0., 256., 512.};
    const int margin = int(1500 / PX);
    cv::Rect box = cv::boundingRect(fold > 127);
    box = cv::Rect(box.x - margin, box.y - margin, box.width + 2 * margin, box.height + 2 * margin) &
          cv::Rect(0, 0, fold.cols, fold.rows);
    const cv::Vec3d O2 = O + (box.x * PX) * U + (box.y * PX) * V;
    std::filesystem::create_directories(out);
    auto ctPanels = std::async(std::launch::async, [&, box, O2] {
        vcr::zarr::OpenOptions oo;
        oo.threads = 8;
        std::optional<vcr::zarr::OpenedArray> ct;
        std::vector<cv::Mat> gray;
        for (const double off : OFFS) {
            const std::string cache = out + "/" + name + "_ct_" + std::to_string(int(off)) + "_" + std::to_string(box.x) + "_" +
                                      std::to_string(box.y) + "_" + std::to_string(box.width) + "_" + std::to_string(box.height) + ".png";
            cv::Mat g = std::filesystem::exists(cache) ? cv::imread(cache, cv::IMREAD_GRAYSCALE) : cv::Mat();
            if (g.empty()) {
                if (!ct) ct = vcr::zarr::openArray(std::string(meta["ct_root"]) + "/" + std::to_string(int(meta["ct_level"])), oo);
                const cv::Mat raw = sampleCtPlane(*ct, PX, O2 + off * P, U, V, box.width, box.height);
                g = ctGray(raw, ctRange(raw));
                cv::imwrite(cache, g);
            }
            gray.push_back(g);
        }
        return gray;
    });
    const auto render = [&](const std::vector<Cell>& res, const std::vector<int>& first, int NC, bool panelsJpg) {
    const std::vector<cv::Mat> grays = ctPanels.get();
    std::vector<cv::Mat> panels;
    for (std::size_t pi = 0; pi < OFFS.size(); ++pi) {
        const double off = OFFS[pi];
        const cv::Vec3d Op = O2 + off * P;
        const cv::Mat& gray = grays[pi];
        if (off == -512 || off == 0 || off == 512) {
            const std::string tag = off < 0 ? "m512" : off > 0 ? "p512" : "0", tex = name + "_slice_" + tag + ".jpg";
            cv::imwrite(out + "/" + tex, gray, {cv::IMWRITE_JPEG_QUALITY, 90});
            const std::string base = name + "_slice_" + tag;
            std::ofstream(out + "/" + base + ".mtl") << "newmtl slice_" << tag << "\nKd 1 1 1\nmap_Kd " << tex << "\n";
            std::ofstream sobj(out + "/" + base + ".obj");
            sobj << "# CT plane of " << name << " at " << off << " voxels along the slice normal\nmtllib " << base << ".mtl\n";
            const cv::Vec3d cU = (box.width * PX) * U, cV = (box.height * PX) * V;
            for (const cv::Vec3d& c : {Op, Op + cU, Op + cU + cV, Op + cV}) sobj << "v " << c[0] << ' ' << c[1] << ' ' << c[2] << '\n';
            sobj << "vt 0 1\nvt 1 1\nvt 1 0\nvt 0 0\no slice_" << tag << "\nusemtl slice_" << tag << '\n';
            const int b = 1;
            sobj << "f " << b << '/' << b << ' ' << b + 1 << '/' << b + 1 << ' ' << b + 2 << '/' << b + 2 << ' ' << b + 3
                 << '/' << b + 3 << '\n';
        }
        cv::Mat img;
        cv::cvtColor(gray, img, cv::COLOR_GRAY2BGR);
        if (off == 0) {
            std::vector<std::vector<cv::Point>> cont;
            cv::findContours(cv::Mat(fold > 127)(box).clone(), cont, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
            cv::drawContours(img, cont, -1, cv::Scalar(255, 255, 0), 1);
        }
        const auto toPx = [&](const cv::Vec3d& x) { return cv::Point2d((x - Op).dot(U) / PX, (x - Op).dot(V) / PX); };
        for (int l = 1; l < ncomp; ++l)
            for (int i = first[l]; i + 1 < first[l + 1]; ++i)
                for (int k = 0; k + 1 < NC; ++k) {
                    const Cell* cs[4] = {&res[std::size_t(i) * NC + k], &res[std::size_t(i + 1) * NC + k],
                                         &res[std::size_t(i + 1) * NC + k + 1], &res[std::size_t(i) * NC + k + 1]};
                    for (const auto& tri : {std::array<int, 3>{0, 1, 2}, std::array<int, 3>{0, 2, 3}}) {
                        std::vector<cv::Point2d> cut;
                        for (int e = 0; e < 3; ++e) {
                            const cv::Vec3d a = cs[tri[e]]->X, b = cs[tri[(e + 1) % 3]]->X;
                            const double da = (a - Op).dot(P), db = (b - Op).dot(P);
                            if ((da < 0) != (db < 0)) cut.push_back(toPx(a + (b - a) * (da / (da - db))));
                        }
                        if (cut.size() != 2) continue;
                        bool data = true;
                        double th = 0;
                        for (int j : tri) { data &= cs[j]->data; th += std::abs(cs[j]->theta) * kDeg / 3; }
                        const double a = std::min(1., th / 180);
                        cv::line(img, cut[0], cut[1], data ? cv::Scalar(0, 255 * (1 - a), 255) : cv::Scalar(128, 128, 128), 2,
                                 cv::LINE_AA);
                    }
                }
        cv::putText(img, (off > 0 ? "+" : "") + std::to_string(int(off)) + " vx", {10, 40}, cv::FONT_HERSHEY_SIMPLEX,
                    1.2, cv::Scalar(0, 255, 0), 2);
        panels.push_back(img);
        panels.push_back(cv::Mat(img.rows, 10, CV_8UC3, cv::Scalar(255, 255, 255)));
    }
    panels.pop_back();
    cv::Mat all;
    cv::hconcat(panels, all);
    if (panelsJpg) cv::imwrite(out + "/" + name + "_planes.jpg", all, {cv::IMWRITE_JPEG_QUALITY, 85});
    };
    if (slicesOnly) {
        std::filesystem::create_directories(out);
        render({}, std::vector<int>(ncomp + 1, 0), NC, false);
        std::cerr << "slices only, " << secs(t0) << " s\n";
        return 0;
    }

    // 1. traces -> ordered rows
    struct Node {
        int comp;
        cv::Vec3d X, c;
    };
    std::vector<Node> nodes;
    std::vector<int> first(ncomp + 1, 0);  // rows of trace l: nodes [first[l], first[l + 1])
    std::vector<std::vector<cv::Point>> pix(ncomp);
    for (int r = 0; r < lab.rows; ++r)
        for (int col = 0; col < lab.cols; ++col)
            if (const int l = lab.at<int>(r, col)) pix[l].push_back({col, r});
    for (int l = 1; l < ncomp; ++l) {
        first[l] = int(nodes.size());
        std::map<std::pair<int, int>, cv::Point3d> cell;
        for (const auto& q : pix[l]) cell[{q.x / 8, q.y / 8}] += cv::Point3d(q.x, q.y, 1);
        std::vector<cv::Point2d> cp;
        for (const auto& [k, s] : cell) cp.emplace_back(s.x / s.z, s.y / s.z);
        const int n = int(cp.size());
        std::vector<int> par;
        const auto farthest = [&](int src) {  // Dijkstra over neighbours within 12 px
            std::vector<double> d(n, 1e300);
            std::vector<char> done(n, 0);
            par.assign(n, -1);
            d[src] = 0;
            for (int it = 0; it < n; ++it) {
                int b = -1;
                for (int k = 0; k < n; ++k)
                    if (!done[k] && d[k] < 1e300 && (b < 0 || d[k] < d[b])) b = k;
                if (b < 0) break;
                done[b] = 1;
                for (int k = 0; k < n; ++k) {
                    const double e = cv::norm(cp[k] - cp[b]);
                    if (!done[k] && e <= 12 && d[b] + e < d[k]) { d[k] = d[b] + e; par[k] = b; }
                }
            }
            int distant = src;
            for (int k = 0; k < n; ++k)
                if (d[k] < 1e300 && d[k] > d[distant]) distant = k;
            return distant;
        };
        const int B = farthest(0), C = farthest(B);
        std::vector<cv::Point2d> path;
        for (int k = C; k >= 0; k = par[k]) path.push_back(cp[k]);
        std::vector<cv::Point2d> rs{path[0]};
        double acc = 0, next = 8;
        for (std::size_t k = 1; k < path.size(); ++k) {
            const double seg = cv::norm(path[k] - path[k - 1]);
            while (acc + seg >= next) { rs.push_back(path[k - 1] + (path[k] - path[k - 1]) * ((next - acc) / seg)); next += 8; }
            acc += seg;
        }
        if (rs.size() < 3) continue;
        for (std::size_t k = 0; k < rs.size(); ++k) {
            const cv::Point2d t = rs[std::min(rs.size() - 1, k + 2)] - rs[k < 2 ? 0 : k - 2];
            nodes.push_back({l, O + (rs[k].x * PX) * U + (rs[k].y * PX) * V, cv::normalize(t.x * U + t.y * V)});
        }
    }
    first[ncomp] = int(nodes.size());
    std::cerr << ncomp - 1 << " fold traces, " << nodes.size() << " rows (64 vx apart)\n";
    if (nodes.empty()) return 0;

    // data around the rows, no signs and no fibre-normal pass: the strip points of every fibre (fibre direction
    // from the neighbouring points) and the measured crossings (connector = crossing normal, at fibre a's point at
    // the crossing's arc); hashed in 256-voxel cells
    std::vector<Sample> S;
    std::size_t nCross = 0;
    {
        vc::objects::OpenOptions oo;
        oo.readOnly = true;
        auto coll = vc::objects::ObjectCollection::open(store, oo);
        const auto txn = coll.read();
        const vc::objects::StripSampleReader reader(
            coll, txn, vc::objects::selectFiberGraphRun(coll, txn, "constraint_extraction", std::nullopt));
        std::vector<std::array<double, 3>> rp;
        for (const auto& n : nodes) rp.push_back({n.X[0], n.X[1], n.X[2]});
        const auto pieces = reader.region(rp, EXT + R + 256 + vc::fiber_tracer::kStripRegionMargin, 32);
        std::cerr << pieces.size() << " strip pieces read, " << secs(t0) << " s\n";
        struct UuidHash {
            std::size_t operator()(const vc::objects::StripFiberUuid& u) const
            {
                std::uint64_t a, b;
                std::memcpy(&a, u.data(), 8);
                std::memcpy(&b, u.data() + 8, 8);
                return std::size_t(a ^ (b * 0x9e3779b97f4a7c15ull));
            }
        };
        std::unordered_map<vc::objects::StripFiberUuid, std::vector<std::size_t>, UuidHash> byFiber;
        for (std::size_t k = 0; k < pieces.size(); ++k) {
            const auto& f = pieces[k].samples.samples;
            byFiber[pieces[k].samples.fiber].push_back(k);
            for (std::size_t i = 0; f.size() >= 2 && i < f.size(); ++i) {
                const auto& a = f[i ? i - 1 : 0].point;
                const auto& b = f[std::min(f.size() - 1, i + 1)].point;
                S.push_back({{f[i].point[0], f[i].point[1], f[i].point[2]}, {0, 0, 0},
                             cv::normalize(cv::Vec3d(b[0] - a[0], b[1] - a[1], b[2] - a[2]))});
            }
        }
        std::ifstream in(crossPath, std::ios::binary);
        char magic[8];
        std::uint64_t count = 0;
        in.read(magic, 8);
        in.read(reinterpret_cast<char*>(&count), 8);
        if (!in || std::string(magic, 8) != "VCXCON01") throw std::runtime_error("not a crossing cache: " + crossPath);
        std::vector<char> buf(std::size_t(count) * 32);
        in.read(buf.data(), std::streamsize(buf.size()));
        for (std::uint64_t e = 0; e < count; ++e) {
            vc::objects::StripFiberUuid u;
            std::memcpy(u.data(), &buf[e * 32], 16);
            const auto it = byFiber.find(u);
            if (it == byFiber.end()) continue;
            float rec[4];
            std::memcpy(rec, &buf[e * 32 + 16], 16);
            for (const std::size_t k : it->second) {
                const auto& f = pieces[k].samples.samples;
                if (f.size() < 2 || rec[0] < f.front().arc || rec[0] > f.back().arc) continue;
                const auto j = std::size_t(std::lower_bound(f.begin(), f.end(), double(rec[0]),
                                                            [](const auto& x, double a) { return x.arc < a; }) - f.begin());
                const std::size_t j1 = std::min(f.size() - 1, std::max<std::size_t>(j, 1)), j0 = j1 - 1;
                const double t = f[j1].arc > f[j0].arc ? (rec[0] - f[j0].arc) / (f[j1].arc - f[j0].arc) : 0.;
                cv::Vec3d x;
                for (int a = 0; a < 3; ++a) x[a] = f[j0].point[a] + t * (f[j1].point[a] - f[j0].point[a]);
                S.push_back({x, cv::normalize(cv::Vec3d(rec[1], rec[2], rec[3])), {0, 0, 0}});
                ++nCross;
                break;
            }
        }
    }
    constexpr double HC = 256;
    const auto key = [](int x, int y, int z) { return (std::int64_t(x) << 42) ^ (std::int64_t(y) << 21) ^ std::int64_t(z); };
    std::unordered_map<std::int64_t, std::vector<int>> hash;
    for (std::size_t i = 0; i < S.size(); ++i)
        hash[key(int(std::floor(S[i].p[0] / HC)), int(std::floor(S[i].p[1] / HC)), int(std::floor(S[i].p[2] / HC)))]
            .push_back(int(i));
    std::cerr << S.size() - nCross << " strip points (fibre directions), " << nCross << " crossings, " << secs(t0) << " s\n";
    const auto window = [&](const cv::Vec3d& c, std::size_t cap, double Rw) {
        std::vector<int> idx;
        const int r = int(std::ceil(Rw / HC));
        const int cx = int(std::floor(c[0] / HC)), cy = int(std::floor(c[1] / HC)), cz = int(std::floor(c[2] / HC));
        for (int z = cz - r; z <= cz + r; ++z)
            for (int y = cy - r; y <= cy + r; ++y)
                for (int x = cx - r; x <= cx + r; ++x) {
                    const auto it = hash.find(key(x, y, z));
                    if (it == hash.end()) continue;
                    for (int i : it->second)
                        if (cv::norm(S[i].p - c) <= Rw) idx.push_back(i);
                }
        std::sort(idx.begin(), idx.end());
        // crossings and fibre points separately: cap / 2 each (even stride), each kind half the total weight
        Window w;
        double Wk[2] = {0, 0};
        for (int kind = 0; kind < 2; ++kind) {
            std::vector<int> ik;
            for (int i : idx)
                if ((S[i].n[0] != 0 || S[i].n[1] != 0 || S[i].n[2] != 0) == (kind == 0)) ik.push_back(i);
            const std::size_t stride = std::max<std::size_t>(1, (ik.size() + cap / 2 - 1) / (cap / 2));
            for (std::size_t k = 0; k < ik.size(); k += stride) {
                const double d = cv::norm(S[ik[k]].p - c);
                w.s.push_back(&S[ik[k]]);
                w.w.push_back(std::exp(-d * d / (2 * (Rw / 2) * (Rw / 2))));
                Wk[kind] += w.w.back();
            }
        }
        const int kinds = (Wk[0] > 0) + (Wk[1] > 0);
        for (std::size_t k = 0; k < w.s.size(); ++k) {
            const bool cross = w.s[k]->n[0] != 0 || w.s[k]->n[1] != 0 || w.s[k]->n[2] != 0;
            w.w[k] /= kinds * Wk[cross ? 0 : 1];
        }
        w.W = w.s.empty() ? 0 : 1;
        return w;
    };

    // 2. start: cells[row][k + K], k = -K..K steps of 64 voxels along the hinge axis
    std::vector<std::vector<Cell>> cells(nodes.size(), std::vector<Cell>(NC));
    const auto finish = [&](Cell& c, const Window& win, const cv::Vec3d& X0, const Frame& F, const double* q) {
        c.f = rotated(F, q);
        c.X = X0 + q[0] * F.ev;
        c.theta = q[4];
        c.L = std::exp(q[5]);
        c.w = std::exp(q[6]);
        c.n = int(win.s.size());
        if (c.n) energies(win, c.X, c.f, c.theta, c.L, c.w, c);
        c.data = c.n >= 100;
    };
#pragma omp parallel for schedule(dynamic)
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        const Node& nd = nodes[i];
        const Window win = window(nd.X, 1500, R);
        Frame F{cv::normalize(P.cross(nd.c)), P, {}};
        F.ec = F.ev.cross(F.et);
        Fit fit{win, nd.X, F, {}, {}, {}};
        for (int j : {1, 3, 4, 5, 6}) fit.free[j] = true;
        fit.sigma[1] = fit.sigma[3] = .3;
        fit.sigma[5] = fit.sigma[6] = 1;
        fit.prior[5] = std::log(100.);
        fit.prior[6] = std::log(30.);
        double best[7] = {0, 0, 0, 0, M_PI, std::log(100.), std::log(30.)}, bestC = 1e300;
        for (double th : {60., -60., 120., -120., 180.}) {
            double q[7] = {0, 0, 0, 0, th / kDeg, std::log(100.), std::log(30.)};
            if (win.s.size() < 100) break;
            const double c = fit.solve(q);
            if (c < bestC) { bestC = c; std::copy(q, q + 7, best); }
        }
        finish(cells[i][K], win, nd.X, F, best);
    }
    std::cerr << "seeds fitted, " << secs(t0) << " s\n";
    for (const int dir : {1, -1}) {
        for (int k = 1; k <= K; ++k) {
            const int at = K + dir * k, prev = K + dir * (k - 1);
#pragma omp parallel for schedule(dynamic)
            for (std::size_t i = 0; i < nodes.size(); ++i) {
                const Cell& pc = cells[i][prev];
                const cv::Vec3d sweep = (pc.f.et.dot(P) >= 0 ? 1. : -1.) * dir * pc.f.et;
                const cv::Vec3d X0 = pc.X + STEP * sweep;
                if (!pc.data) {  // no data: continue straight
                    cells[i][at] = pc;
                    cells[i][at].X = X0;
                    cells[i][at].data = false;
                    continue;
                }
                const Window win = window(X0, 1500, R);
                Fit fit{win, X0, pc.f, {}, {}, {}};
                std::fill(fit.free, fit.free + 7, true);
                const double sg[7] = {100, .15, .15, .15, 30 / kDeg, .5, .5};
                std::copy(sg, sg + 7, fit.sigma);
                fit.prior[4] = pc.theta;
                fit.prior[5] = std::log(pc.L);
                fit.prior[6] = std::log(pc.w);
                double q[7] = {0, 0, 0, 0, pc.theta, std::log(pc.L), std::log(pc.w)};
                if (win.s.size() >= 100) fit.solve(q);
                finish(cells[i][at], win, X0, pc.f, q);
            }
            // average the shift over the neighbouring rows of the same trace
            std::vector<cv::Vec3d> Xs(nodes.size());
            for (std::size_t i = 0; i < nodes.size(); ++i) {
                const Cell& c = cells[i][at];
                Xs[i] = c.X;
                if (!c.data) continue;
                double sum = 0;
                int cnt = 0;
                for (std::size_t j = std::max<std::size_t>(i, 1) - 1; j <= std::min(nodes.size() - 1, i + 1); ++j) {
                    const Cell& o = cells[j][at];
                    if (!o.data || nodes[j].comp != nodes[i].comp) continue;
                    sum += (o.X - c.X).dot(c.f.ev);
                    ++cnt;
                }
                Xs[i] = c.X + (sum / cnt) * c.f.ev;
            }
            for (std::size_t i = 0; i < nodes.size(); ++i) cells[i][at].X = Xs[i];
        }
    }
    std::cerr << "start marched to +-" << EXT << " vx, " << secs(t0) << " s\n";

    // 3. surface solve per trace
    std::vector<std::array<double, 3>> X(nodes.size() * NC), Q(nodes.size() * NC);
    std::vector<std::array<double, 6>> F(nodes.size() * NC);  // per vertex e_v, e_t
    std::vector<Cell> res(nodes.size() * NC);
    for (std::size_t i = 0; i < nodes.size(); ++i)
        for (int k = 0; k < NC; ++k) {
            const Cell& c = cells[i][k];
            X[i * NC + k] = {c.X[0], c.X[1], c.X[2]};
            Q[i * NC + k] = {c.theta, std::log(c.L), std::log(c.w)};
            F[i * NC + k] = {c.f.ev[0], c.f.ev[1], c.f.ev[2], c.f.et[0], c.f.et[1], c.f.et[2]};
        }
    ceres::Solver::Options opt;
    opt.linear_solver_type = ceres::SPARSE_SCHUR;  // vertex frames eliminated (group 0), see the ordering below
    opt.sparse_linear_algebra_library_type = ceres::SUITE_SPARSE;
    opt.num_threads = 4;
    opt.max_num_iterations = 1000;    // a trace must converge; hitting this cap is an error
    opt.function_tolerance = 1e-5;    // relative cost change per iteration
    // the traces are independent problems: 8 at a time with 4 solver threads each, largest first
    std::vector<int> order;
    for (int l = 1; l < ncomp; ++l) order.push_back(l);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return first[a + 1] - first[a] > first[b + 1] - first[b]; });
#pragma omp parallel for schedule(dynamic, 1) num_threads(8)
    for (std::size_t oi = 0; oi < order.size(); ++oi) {
        const int l = order[oi];
        const int r0 = first[l], r1 = first[l + 1], nr = r1 - r0;
        if (nr == 0) continue;
        const auto vid = [&](int i, int k) { return std::size_t(i) * NC + k; };
        ceres::Problem prob;
        std::vector<Window> wins(std::size_t(nr) * NC);
#pragma omp parallel for schedule(dynamic)
        for (int i = r0; i < r1; ++i)
            for (int k = 0; k < NC; ++k)
                wins[std::size_t(i - r0) * NC + k] = window(cv::Vec3d(X[vid(i, k)].data()), 64, R);
        // one orientation for all frames of the trace: (e_v, Theta) and (-e_v, -Theta) are the same fold; flood fill
        // over the grid from the drawn line's first vertex, flipping a vertex that disagrees with the one it is reached from
        {
            std::vector<char> seen(std::size_t(nr) * NC, 0);
            std::vector<std::pair<int, int>> queue{{r0, K}};
            seen[std::size_t(0) * NC + K] = 1;
            for (std::size_t qi = 0; qi < queue.size(); ++qi) {
                const auto [i, k] = queue[qi];
                const std::size_t u = vid(i, k);
                for (const auto [di, dk] : {std::pair{1, 0}, {-1, 0}, {0, 1}, {0, -1}}) {
                    const int i2 = i + di, k2 = k + dk;
                    if (i2 < r0 || i2 >= r1 || k2 < 0 || k2 >= NC || seen[std::size_t(i2 - r0) * NC + k2]) continue;
                    seen[std::size_t(i2 - r0) * NC + k2] = 1;
                    const std::size_t v = vid(i2, k2);
                    if (F[v][0] * F[u][0] + F[v][1] * F[u][1] + F[v][2] * F[u][2] < 0) {
                        for (int j = 0; j < 3; ++j) F[v][j] = -F[v][j];
                        Q[v][0] = -Q[v][0];
                    }
                    queue.push_back({i2, k2});
                }
            }
        }
        std::vector<FrameTie*> ties;
        double tieVote = 0;
        for (int i = r0; i < r1; ++i)
            for (int k = 0; k < NC; ++k) {
                const std::size_t v = vid(i, k);
                prob.AddParameterBlock(Q[v].data(), 3);
                Q[v][0] = std::clamp(Q[v][0], -M_PI, M_PI);
                prob.SetParameterLowerBound(Q[v].data(), 0, -M_PI);
                prob.SetParameterUpperBound(Q[v].data(), 0, M_PI);
                prob.SetParameterLowerBound(Q[v].data(), 1, 0.);
                prob.SetParameterUpperBound(Q[v].data(), 1, std::log(4000.));
                prob.SetParameterLowerBound(Q[v].data(), 2, std::log(2.));
                prob.SetParameterUpperBound(Q[v].data(), 2, std::log(2000.));
                prob.AddParameterBlock(F[v].data(), 6,
                                       new ceres::ProductManifold<ceres::SphereManifold<3>, ceres::SphereManifold<3>>(
                                           ceres::SphereManifold<3>(), ceres::SphereManifold<3>()));
                // frame tie
                auto* ft = new FrameTie;
                std::vector<double*> blocks{X[v].data()};
                const auto add = [&](int ii, int kk) {
                    if (ii < r0 || ii >= r1 || kk < 0 || kk >= NC) return 0;
                    blocks.push_back(X[vid(ii, kk)].data());
                    return int(blocks.size()) - 1;
                };
                ft->a0 = add(i - 1, k);
                ft->a1 = add(i + 1, k);
                ft->t0 = add(i, k - 1);
                ft->t1 = add(i, k + 1);
                ft->iv = int(blocks.size());
                {
                    std::vector<const double*> cb(blocks.begin(), blocks.end());
                    V3<double> mv, mt, mc;
                    meshFrame<double>(cb.data(), ft->a0, ft->a1, ft->t0, ft->t1, 1., mv, mt, mc);
                    tieVote += mv.dot(V3<double>(F[v][0], F[v][1], F[v][2])) >= 0 ? 1. : -1.;
                }
                ties.push_back(ft);
                ft->k = MUR / .1;
                ft->kOrth = MUR / .01;
                blocks.push_back(F[v].data());
                auto* fc = new ceres::DynamicAutoDiffCostFunction<FrameTie, 21>(ft);
                for (std::size_t b = 0; b + 1 < blocks.size(); ++b) fc->AddParameterBlock(3);
                fc->AddParameterBlock(6);
                fc->SetNumResiduals(4);
                prob.AddResidualBlock(fc, nullptr, blocks);
                // data
                const Window& win = wins[std::size_t(i - r0) * NC + k];
                if (win.s.size() < 20) continue;
                auto* dc = new DataCost;
                for (std::size_t s = 0; s < win.s.size(); ++s) {
                    dc->p.push_back(win.s[s]->p);
                    dc->n.push_back(win.s[s]->n);
                    dc->d.push_back(win.s[s]->d);
                    dc->k.push_back(std::sqrt(win.w[s] / win.W));
                }
                auto* cf = new ceres::DynamicAutoDiffCostFunction<DataCost, 12>(dc);
                cf->AddParameterBlock(3);
                cf->AddParameterBlock(6);
                cf->AddParameterBlock(3);
                cf->SetNumResiduals(int(4 * dc->p.size()));
                prob.AddResidualBlock(cf, nullptr, std::vector<double*>{X[v].data(), F[v].data(), Q[v].data()});
            }
        const double kq[3] = {MUR / (5 / kDeg), MUR / .1, MUR / .1};
        for (int i = r0; i < r1; ++i)
            for (int k = 0; k < NC; ++k) {
                if (i + 1 < r1) {
                    prob.AddResidualBlock(new ceres::AutoDiffCostFunction<Spacing, 1, 3, 3>(new Spacing{STEP, MUR / 4}),
                                          nullptr, X[vid(i, k)].data(), X[vid(i + 1, k)].data());
                    prob.AddResidualBlock(new ceres::AutoDiffCostFunction<QSmooth, 3, 3, 3>(new QSmooth{{kq[0], kq[1], kq[2]}}),
                                          nullptr, Q[vid(i, k)].data(), Q[vid(i + 1, k)].data());
                }
                if (k + 1 < NC) {
                    prob.AddResidualBlock(new ceres::AutoDiffCostFunction<Spacing, 1, 3, 3>(new Spacing{STEP, MUR / 4}),
                                          nullptr, X[vid(i, k)].data(), X[vid(i, k + 1)].data());
                    prob.AddResidualBlock(new ceres::AutoDiffCostFunction<QSmooth, 3, 3, 3>(new QSmooth{{kq[0], kq[1], kq[2]}}),
                                          nullptr, Q[vid(i, k)].data(), Q[vid(i, k + 1)].data());
                }
                if (i > r0 && i + 1 < r1)
                    prob.AddResidualBlock(new ceres::AutoDiffCostFunction<Bend, 3, 3, 3, 3>(new Bend{MUR / 4}), nullptr,
                                          X[vid(i - 1, k)].data(), X[vid(i, k)].data(), X[vid(i + 1, k)].data());
                if (k > 0 && k + 1 < NC)
                    prob.AddResidualBlock(new ceres::AutoDiffCostFunction<Bend, 3, 3, 3, 3>(new Bend{MUR / 4}), nullptr,
                                          X[vid(i, k - 1)].data(), X[vid(i, k)].data(), X[vid(i, k + 1)].data());
                if (i + 1 < r1 && k + 1 < NC) {
                    prob.AddResidualBlock(new ceres::AutoDiffCostFunction<Twist, 3, 3, 3, 3, 3>(new Twist{MUR / 4}), nullptr,
                                          X[vid(i, k)].data(), X[vid(i + 1, k)].data(), X[vid(i + 1, k + 1)].data(),
                                          X[vid(i, k + 1)].data());
                    prob.AddResidualBlock(new ceres::AutoDiffCostFunction<Square, 1, 3, 3, 3>(new Square{MUR / .05}), nullptr,
                                          X[vid(i, k)].data(), X[vid(i + 1, k)].data(), X[vid(i, k + 1)].data());
                    prob.AddResidualBlock(new ceres::AutoDiffCostFunction<Square, 1, 3, 3, 3>(new Square{MUR / .05}), nullptr,
                                          X[vid(i + 1, k + 1)].data(), X[vid(i + 1, k)].data(), X[vid(i, k + 1)].data());
                }
            }
        for (int i = r0; i < r1; ++i)
            prob.AddResidualBlock(new ceres::AutoDiffCostFunction<Pin, 5, 3>(new Pin{
                                      {nodes[i].X[0], nodes[i].X[1], nodes[i].X[2]}, {P[0], P[1], P[2]},
                                      {nodes[i].c[0], nodes[i].c[1], nodes[i].c[2]}, MUR / 1600, MUR / 8, 1.}),
                                  nullptr, X[vid(i, K)].data());
        // one tie sign per trace (majority of the start): a crossed start is pulled apart, not locked in
        for (FrameTie* ft : ties) ft->sv = tieVote >= 0 ? 1. : -1.;
        // Schur ordering: a vertex frame only enters its own data and frame-tie terms -> the frames are eliminated first
        auto ordering = std::make_shared<ceres::ParameterBlockOrdering>();
        for (int i = r0; i < r1; ++i)
            for (int k = 0; k < NC; ++k) {
                ordering->AddElementToGroup(F[vid(i, k)].data(), 0);
                ordering->AddElementToGroup(X[vid(i, k)].data(), 1);
                ordering->AddElementToGroup(Q[vid(i, k)].data(), 1);
            }
        ceres::Solver::Options topt = opt;
        topt.linear_solver_ordering = ordering;
        struct Progress : ceres::IterationCallback {
            int trace;
            std::chrono::steady_clock::time_point t0;
            ceres::CallbackReturnType operator()(const ceres::IterationSummary& it) override
            {
                if (it.iteration % 10 == 0)
#pragma omp critical
                    std::cerr << "  trace " << trace << " iteration " << it.iteration << ": cost " << it.cost
                              << ", step solve " << it.step_solver_time_in_seconds << " s, " << secs(t0)
                              << " s" << std::endl;
                return ceres::SOLVER_CONTINUE;
            }
        } progress;
        progress.trace = l;
        progress.t0 = t0;
        topt.callbacks.push_back(&progress);
        ceres::Solver::Summary sum;
        ceres::Solve(topt, &prob, &sum);
        if (sum.termination_type != ceres::CONVERGENCE)
            throw std::runtime_error("trace " + std::to_string(l) + " did not converge: " + sum.message);
#pragma omp critical
        std::cerr << "trace " << l << ": " << nr << " x " << NC << " vertices, cost " << sum.initial_cost << " -> "
                  << sum.final_cost << ", " << sum.iterations.size() << " iterations, "
                  << ceres::TerminationTypeToString(sum.termination_type) << " (residual + Jacobian evaluation "
                  << sum.residual_evaluation_time_in_seconds + sum.jacobian_evaluation_time_in_seconds << " s, linear solver "
                  << sum.linear_solver_time_in_seconds << " s), " << secs(t0) << " s\n";
        // energies with the solved frame
#pragma omp parallel for schedule(dynamic)
        for (int i = r0; i < r1; ++i)
            for (int k = 0; k < NC; ++k) {
                const std::size_t v = vid(i, k);
                Cell& c = res[v];
                c.X = cv::Vec3d(X[v].data());
                c.f.ev = cv::normalize(cv::Vec3d(F[v][0], F[v][1], F[v][2]));
                c.f.et = cv::normalize(cv::Vec3d(F[v][3], F[v][4], F[v][5]));
                c.f.ec = c.f.ev.cross(c.f.et);
                c.theta = Q[v][0];
                c.L = std::exp(Q[v][1]);
                c.w = std::exp(Q[v][2]);
                const Window win = window(c.X, 1500, R), winC = window(c.X, 1500, RC);
                c.n = int(win.s.size());
                if (c.n) energies(win, c.X, c.f, c.theta, c.L, c.w, c);
                if (!winC.s.empty()) {
                    curveFit(winC, c, c.theta, RC);
                    limbsFit(winC, c);
                }
                c.data = c.n >= 100;
            }
        // step 5 smoothing (header)
        {
            cv::Vec3d ref(0, 0, 0), ref2(0, 0, 0);
            for (int i = r0; i < r1; ++i)
                for (int k = 0; k < NC; ++k) {
                    const Cell& c = res[vid(i, k)];
                    if (!c.n) continue;
                    ref += c.turnW * c.sigma * c.f.ec;
                    ref2 += double(c.sigma) * c.f.ec;
                }
            if (cv::norm(ref) < 1e-9) ref = ref2;
            std::vector<std::array<double, 3>> cq(std::size_t(nr) * NC);
            ceres::Problem cp;
            std::vector<CurveData*> cd(std::size_t(nr) * NC, nullptr);
#pragma omp parallel for schedule(dynamic)
            for (int i = r0; i < r1; ++i)
                for (int k = 0; k < NC; ++k) {
                    Cell& c = res[vid(i, k)];
                    const std::size_t u = std::size_t(i - r0) * NC + k;
                    const int sg = c.f.ec.dot(ref) < 0 ? -1 : 1;
                    if (sg != c.sigma) { c.sigma = sg; std::swap(c.phA, c.phB); c.phA = -std::abs(c.phA); c.phB = std::abs(c.phB); }
                    cq[u] = {c.phA, c.phB, c.c0};
                    const Window win = window(c.X, 64, RC);
                    if (win.s.empty()) continue;
                    auto* f = new CurveData;
                    f->X = c.X; f->ev = c.f.ev; f->ec = c.f.ec; f->sigma = sg;
                    for (std::size_t j = 0; j < win.s.size(); ++j) {
                        f->p.push_back(win.s[j]->p); f->n.push_back(win.s[j]->n); f->d.push_back(win.s[j]->d);
                        f->k.push_back(std::sqrt(win.w[j] / win.W));
                    }
                    cd[u] = f;
                }
            for (std::size_t u = 0; u < cd.size(); ++u) {
                if (cd[u]) cp.AddResidualBlock(new ceres::AutoDiffCostFunction<CurveData, ceres::DYNAMIC, 3>(cd[u], int(4 * cd[u]->p.size())), nullptr, cq[u].data());
                else cp.AddParameterBlock(cq[u].data(), 3);
                cp.SetParameterLowerBound(cq[u].data(), 0, -M_PI / 2); cp.SetParameterUpperBound(cq[u].data(), 0, 0);
                cp.SetParameterLowerBound(cq[u].data(), 1, 0); cp.SetParameterUpperBound(cq[u].data(), 1, M_PI / 2);
                cp.SetParameterLowerBound(cq[u].data(), 2, -RC); cp.SetParameterUpperBound(cq[u].data(), 2, RC);
            }
            for (int i = r0; i < r1; ++i)
                for (int k = 0; k < NC; ++k)
                    for (const auto [di, dk] : {std::pair{1, 0}, std::pair{0, 1}}) {
                        if (i + di >= r1 || k + dk >= NC) continue;
                        const Cell &a = res[vid(i, k)], &b = res[vid(i + di, k + dk)];
                        auto* f = new CurveSmooth{MUR / (5 / kDeg), MUR / 50, (a.X - b.X).dot(a.f.ec), b.f.ec.dot(a.f.ec)};
                        cp.AddResidualBlock(new ceres::AutoDiffCostFunction<CurveSmooth, 3, 3, 3>(f), nullptr,
                                            cq[std::size_t(i - r0) * NC + k].data(), cq[std::size_t(i + di - r0) * NC + k + dk].data());
                    }
            ceres::Solver::Options co;
            co.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
            co.sparse_linear_algebra_library_type = ceres::SUITE_SPARSE;
            co.num_threads = 4;
            co.max_num_iterations = 1000;
            co.function_tolerance = 1e-5;
            ceres::Solver::Summary cs;
            ceres::Solve(co, &cp, &cs);
            if (cs.termination_type != ceres::CONVERGENCE)
                throw std::runtime_error("trace " + std::to_string(l) + " curve smoothing did not converge: " + cs.message);
#pragma omp critical
            std::cerr << "trace " << l << ": curve smoothing cost " << cs.initial_cost << " -> " << cs.final_cost << ", "
                      << cs.iterations.size() << " iterations, " << secs(t0) << " s\n";
#pragma omp parallel for schedule(dynamic)
            for (int i = r0; i < r1; ++i)
                for (int k = 0; k < NC; ++k) {
                    Cell& c = res[vid(i, k)];
                    const auto& q = cq[std::size_t(i - r0) * NC + k];
                    c.phA = q[0]; c.phB = q[1]; c.c0 = q[2];
                    const Window win = window(c.X, 1500, RC);
                    if (win.s.empty()) continue;
                    std::vector<double> rr;
                    curveResiduals(win, c.X, c.f, q.data(), c.sigma, rr);
                    c.eCurve = 0;
                    for (double z : rr) c.eCurve += z * z;
                    limbsFit(win, c);
                }
        }
    }

    // out: table, obj, mesh stats
    std::filesystem::create_directories(out);
    // model choice (header, steps 4/5): raw per vertex, then the majority over +-3 rows of the trace at the same col
    std::vector<int> modelRaw(res.size(), 0), model(res.size(), 0);
    for (std::size_t v = 0; v < res.size(); ++v) {
        const Cell& c = res[v];
        modelRaw[v] = c.n && (c.phB - c.phA) * kDeg >= 150 &&
                      (c.turnW < .05 || std::abs(c.c0) >= .98 * RC || c.eLimbs <= c.eCurve);
    }
    for (int l = 1; l < ncomp; ++l)
        for (int i = first[l]; i < first[l + 1]; ++i)
            for (int k = 0; k < NC; ++k) {
                int votes = 0, n = 0;
                for (int j = std::max(first[l], i - 3); j <= std::min(first[l + 1] - 1, i + 3); ++j, ++n)
                    votes += modelRaw[std::size_t(j) * NC + k];
                model[std::size_t(i) * NC + k] = 2 * votes > n;
            }
    std::ofstream tsv(out + "/" + name + "_planes.tsv"), obj(out + "/" + name + "_planes.obj");
    tsv << "trace\trow\tcol\tx\ty\tz\tev_x\tev_y\tev_z\tet_x\tet_y\tet_z\ttheta_deg\tL\tw\tscore\te_flat\te_fold\tsamples\tdata\tmodel\tmodel_raw\tturn_w\ttheta_a_deg\ttheta_b_deg\te_limbs\tphi_a_deg\tphi_b_deg\thinge_c\tclose_x\tclose_y\tclose_z\te_curve\n";
    obj << "# fold planes of " << name << ": one group per trace, grid rows along the trace x " << NC
        << " columns along the hinge axis, 64 voxels apart; vertex order = rows of " << name << "_planes.tsv\n";
    std::size_t vbase = 1;
    for (int l = 1; l < ncomp; ++l) {
        const int r0 = first[l], r1 = first[l + 1];
        if (r0 == r1) continue;
        obj << "g trace" << l << "\n";
        std::vector<double> lenRow, lenCol, turn, th;
        int noData = 0, flips = 0, pairs = 0;
        for (int i = r0; i < r1; ++i)
            for (int k = 0; k < NC; ++k) {
                const Cell& c = res[std::size_t(i) * NC + k];
                tsv << l << '\t' << i - r0 << '\t' << k - K << '\t' << c.X[0] << '\t' << c.X[1] << '\t' << c.X[2] << '\t'
                    << c.f.ev[0] << '\t' << c.f.ev[1] << '\t' << c.f.ev[2] << '\t' << c.f.et[0] << '\t' << c.f.et[1] << '\t'
                    << c.f.et[2] << '\t' << c.theta * kDeg << '\t' << c.L << '\t' << c.w << '\t' << c.score << '\t'
                    << c.eFlat << '\t' << c.eFold << '\t' << c.n << '\t' << c.data << '\t' << model[std::size_t(i) * NC + k] << '\t' << modelRaw[std::size_t(i) * NC + k] << '\t' << c.turnW << '\t'
                    << c.thA * kDeg << '\t' << c.thB * kDeg << '\t' << c.eLimbs << '\t' << c.phA * kDeg << '\t' << c.phB * kDeg << '\t' << c.sigma * c.c0 << '\t'
                    << c.sigma * c.f.ec[0] << '\t' << c.sigma * c.f.ec[1] << '\t' << c.sigma * c.f.ec[2] << '\t' << c.eCurve << '\n';
                obj << "v " << c.X[0] << ' ' << c.X[1] << ' ' << c.X[2] << '\n';
                noData += !c.data;
                if (c.data) th.push_back(std::abs(c.theta) * kDeg);
                if (i + 1 < r1) lenRow.push_back(cv::norm(res[std::size_t(i + 1) * NC + k].X - c.X));
                if (k + 1 < NC) lenCol.push_back(cv::norm(res[std::size_t(i) * NC + k + 1].X - c.X));
            }
        const auto vx = [&](int i, int k) { return res[std::size_t(i) * NC + k].X; };
        std::vector<cv::Vec3d> fn;  // quad normals
        for (int i = r0; i + 1 < r1; ++i)
            for (int k = 0; k + 1 < NC; ++k) {
                const std::size_t a = vbase + std::size_t(i - r0) * NC + k;
                obj << "f " << a << ' ' << a + NC << ' ' << a + NC + 1 << '\n' << "f " << a << ' ' << a + NC + 1 << ' ' << a + 1 << '\n';
                fn.push_back(cv::normalize((vx(i + 1, k + 1) - vx(i, k)).cross(vx(i, k + 1) - vx(i + 1, k))));
            }
        const int nq = NC - 1;
        for (std::size_t q = 0; q < fn.size(); ++q)
            for (const std::size_t o : {q + 1, q + std::size_t(nq)}) {
                if (o >= fn.size() || (o == q + 1 && (q + 1) % nq == 0)) continue;
                const double d = std::clamp(fn[q].dot(fn[o]), -1., 1.);
                turn.push_back(std::acos(d) * kDeg);
                flips += d < 0;
                ++pairs;
            }
        vbase += std::size_t(r1 - r0) * NC;
        std::size_t collapsed = 0;
        for (const auto* L : {&lenRow, &lenCol})
            for (double e : *L) collapsed += e < 32;
        std::cerr << "trace " << l << ": vertices without data " << 100. * noData / ((r1 - r0) * NC) << " %, |Theta| deg p10/50/90 "
                  << pcts(th, {10, 50, 90}) << "; edge vx p5/50/95 along trace " << pcts(lenRow, {5, 50, 95})
                  << ", along hinge " << pcts(lenCol, {5, 50, 95}) << "; turn between neighbour quads deg p50/99 "
                  << pcts(turn, {50, 99}) << ", folded over (> 90 deg) " << 100. * flips / std::max(1, pairs)
                  << " %, collapsed edges (< 32 vx) " << 100. * collapsed / std::max<std::size_t>(1, lenRow.size() + lenCol.size())
                  << " %\n";
    }

    render(res, first, NC, true);
    std::cerr << "total " << secs(t0) << " s\n";
}
