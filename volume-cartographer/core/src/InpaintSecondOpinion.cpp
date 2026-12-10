// C++ port of the second-opinion tool for tracer-Inpaint fills (see the header).
// Every step follows the Python reference (lab.py net_fill, inpaint_second_opinion.py)
// operation by operation, including float32 steps, so the two agree closely; the
// parity harness and its pass bar are described in the trust-layer experiment notes.

#include "vc/core/util/InpaintSecondOpinion.hpp"

#include <vc_reader/transforms.hpp>
#include <vc_reader/array.hpp>
#include <vc_reader/zarr.hpp>

#if defined(_WIN32)  // windows.h (pulled in on MinGW) defines near/far as empty macros
#undef near
#undef far
#endif

#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>

namespace vc::core::util::second_opinion {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// H x W x C doubles, row-major, channel fastest (numpy layout).
struct Field {
    int H{0}, W{0}, C{0};
    std::vector<double> a;
    Field() = default;
    Field(int h, int w, int c, double v = 0.0) : H(h), W(w), C(c), a(size_t(h) * w * c, v) {}
    double& operator()(int y, int x, int c = 0) { return a[(size_t(y) * W + x) * C + c]; }
    double operator()(int y, int x, int c = 0) const { return a[(size_t(y) * W + x) * C + c]; }
    Field crop(int y0, int y1, int x0, int x1) const
    {
        Field out(y1 - y0, x1 - x0, C);
        for (int y = y0; y < y1; ++y)
            for (int x = x0; x < x1; ++x)
                for (int c = 0; c < C; ++c) out(y - y0, x - x0, c) = (*this)(y, x, c);
        return out;
    }
};

struct Mask {
    int H{0}, W{0};
    std::vector<uint8_t> m;
    Mask() = default;
    Mask(int h, int w, uint8_t v = 0) : H(h), W(w), m(size_t(h) * w, v) {}
    uint8_t& operator()(int y, int x) { return m[size_t(y) * W + x]; }
    uint8_t operator()(int y, int x) const { return m[size_t(y) * W + x]; }
    bool any() const { return std::any_of(m.begin(), m.end(), [](uint8_t v) { return v != 0; }); }
    Mask crop(int y0, int y1, int x0, int x1) const
    {
        Mask out(y1 - y0, x1 - x0);
        for (int y = y0; y < y1; ++y)
            for (int x = x0; x < x1; ++x) out(y - y0, x - x0) = (*this)(y, x);
        return out;
    }
};

Mask operator|(const Mask& a, const Mask& b) { Mask o(a.H, a.W); for (size_t i = 0; i < a.m.size(); ++i) o.m[i] = (a.m[i] || b.m[i]); return o; }
Mask operator&(const Mask& a, const Mask& b) { Mask o(a.H, a.W); for (size_t i = 0; i < a.m.size(); ++i) o.m[i] = (a.m[i] && b.m[i]); return o; }
Mask operator~(const Mask& a) { Mask o(a.H, a.W); for (size_t i = 0; i < a.m.size(); ++i) o.m[i] = !a.m[i]; return o; }

// ---------- sampling (vol.py Vol.sample) ----------
// Zero where a point is not finite or below 1 on any axis; refuses a bounding box over 3e9 voxels.
std::vector<float> sampleVolume(VolumeSampler& sampler, const std::vector<cv::Vec3d>& pts)
{
    std::vector<float> out(pts.size(), 0.0f);
    std::vector<cv::Vec3d> ok;
    std::vector<size_t> where;
    ok.reserve(pts.size());
    double lo[3] = {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
    double hi[3] = {-lo[0], -lo[1], -lo[2]};
    for (size_t i = 0; i < pts.size(); ++i) {
        const auto& p = pts[i];
        bool good = true;
        for (int c = 0; c < 3; ++c) good = good && std::isfinite(p[c]) && p[c] >= 1.0;
        if (!good) continue;
        for (int c = 0; c < 3; ++c) { lo[c] = std::min(lo[c], p[c]); hi[c] = std::max(hi[c], p[c]); }
        ok.push_back(p);
        where.push_back(i);
    }
    if (ok.empty()) return out;
    double voxels = 1.0;
    for (int c = 0; c < 3; ++c) voxels *= (std::ceil(hi[c]) + 2.0) - std::floor(lo[c]);
    if (voxels > 3e9) throw std::runtime_error("sample block too large");
    std::vector<float> vals;
    sampler.sample(ok, vals);
    for (size_t i = 0; i < where.size(); ++i) out[where[i]] = vals[i];
    return out;
}

// ---------- geometry ----------
cv::Vec3d cross(const cv::Vec3d& a, const cv::Vec3d& b)
{
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
cv::Vec3d normalized(const cv::Vec3d& v)
{
    const double n = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    return {v[0] / n, v[1] / n, v[2] / n};
}

// lab.fill_normals: central differences on cells of use, NaN elsewhere.
Field fillNormals(const Field& P, const Mask& use)
{
    Field n(P.H, P.W, 3, kNaN);
    auto at = [&](int y, int x) -> cv::Vec3d {
        if (!use(y, x)) return {kNaN, kNaN, kNaN};
        return {P(y, x, 0), P(y, x, 1), P(y, x, 2)};
    };
    for (int y = 1; y < P.H - 1; ++y)
        for (int x = 1; x < P.W - 1; ++x) {
            const cv::Vec3d du = at(y, x + 1) - at(y, x - 1);
            const cv::Vec3d dv = at(y + 1, x) - at(y - 1, x);
            const cv::Vec3d c = normalized(cross(du, dv));
            for (int k = 0; k < 3; ++k) n(y, x, k) = c[k];
        }
    return n;
}

// ---------- lab.plate_fill ----------
struct Extra { int idx; double w; std::vector<double> t; };

Field plateFill(const Field& P, const Mask& known, const Mask& unk, const std::vector<Extra>& extra = {})
{
    const int H = unk.H, W = unk.W, C = P.C;
    std::vector<int> idx(size_t(H) * W, -1);
    int n = 0;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            if (unk(y, x)) idx[size_t(y) * W + x] = n++;
    Field out = P;
    if (n == 0) return out;
    const Mask use = known | unk;
    std::vector<Eigen::Triplet<double>> trip;
    std::vector<std::vector<double>> rhs;
    int r = 0;
    const int dirs[4][2] = {{0, 1}, {1, 0}, {1, 1}, {1, -1}};
    const double ws[4] = {1.0, 1.0, 0.5, 0.5};
    for (int d = 0; d < 4; ++d) {
        const int dy = dirs[d][0], dx = dirs[d][1];
        const double w = ws[d];
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                const int y0 = y - dy, x0 = x - dx, y2 = y + dy, x2 = x + dx;
                if (!(0 <= y0 && y0 < H && 0 <= y2 && y2 < H && 0 <= x0 && x0 < W && 0 <= x2 && x2 < W)) continue;
                if (!(use(y0, x0) && use(y, x) && use(y2, x2))) continue;
                if (!(unk(y0, x0) || unk(y, x) || unk(y2, x2))) continue;
                std::vector<double> b(C, 0.0);
                const int yy[3] = {y0, y, y2}, xx[3] = {x0, x, x2};
                const double cc[3] = {1.0, -2.0, 1.0};
                for (int k = 0; k < 3; ++k) {
                    if (unk(yy[k], xx[k])) {
                        trip.emplace_back(r, idx[size_t(yy[k]) * W + xx[k]], cc[k] * w);
                    } else {
                        for (int c = 0; c < C; ++c) {
                            const double pk = known(yy[k], xx[k]) ? P(yy[k], xx[k], c) : 0.0;
                            b[c] -= cc[k] * w * pk;
                        }
                    }
                }
                rhs.push_back(std::move(b));
                ++r;
            }
    }
    for (const auto& e : extra) {
        trip.emplace_back(r, e.idx, e.w);
        std::vector<double> b(C);
        for (int c = 0; c < C; ++c) b[c] = e.w * e.t[c];
        rhs.push_back(std::move(b));
        ++r;
    }
    Eigen::SparseMatrix<double> A(r, n);
    A.setFromTriplets(trip.begin(), trip.end());
    Eigen::SparseMatrix<double> AtA = A.transpose() * A;
    Eigen::SparseMatrix<double> I(n, n);
    I.setIdentity();
    AtA += 1e-9 * I;
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver(AtA);
    if (solver.info() != Eigen::Success) throw std::runtime_error("plate fill: factorisation failed");
    for (int c = 0; c < C; ++c) {
        Eigen::VectorXd b(r);
        for (int i = 0; i < r; ++i) b[i] = rhs[i][c];
        const Eigen::VectorXd sol = solver.solve(A.transpose() * b);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                if (const int i = idx[size_t(y) * W + x]; i >= 0) out(y, x, c) = sol[i];
    }
    return out;
}

// ---------- cubic upsample (scipy map_coordinates order=3, mode='nearest') ----------
// scipy pads 12 cells by edge value, prefilters with the 'nearest' (= reflect) boundary,
// then evaluates the B-spline.
void splineFilter1d(double* c, int n, ptrdiff_t stride)
{
    const double z = std::sqrt(3.0) - 2.0;
    const double gain = (1.0 - z) * (1.0 - 1.0 / z);
    for (int i = 0; i < n; ++i) c[i * stride] *= gain;
    const double zn = std::pow(z, n);
    double zi = z;
    const double c0 = c[0];
    double s = c[0] + zn * c[(n - 1) * stride];
    for (int i = 1; i < n; ++i) {
        s += zi * (c[i * stride] + zn * c[(n - 1 - i) * stride]);
        zi *= z;
    }
    s *= z / (1.0 - zn * zn);
    c[0] = s + c0;
    for (int i = 1; i < n; ++i) c[i * stride] += z * c[(i - 1) * stride];
    c[(n - 1) * stride] *= z / (z - 1.0);
    for (int i = n - 2; i >= 0; --i) c[i * stride] = z * (c[(i + 1) * stride] - c[i * stride]);
}

void bsplineWeights(double t, double w[4])
{
    w[0] = (1 - t) * (1 - t) * (1 - t) / 6.0;
    w[1] = (3 * t * t * t - 6 * t * t + 4) / 6.0;
    w[2] = (-3 * t * t * t + 3 * t * t + 3 * t + 1) / 6.0;
    w[3] = t * t * t / 6.0;
}

Field upsampleGrid(const Field& A, int f)
{
    const int H = A.H, W = A.W, pad = 12, Hp = H + 2 * pad, Wp = W + 2 * pad;
    const int Ho = (H - 1) * f + 1, Wo = (W - 1) * f + 1;
    Field out(Ho, Wo, A.C);
    std::vector<double> c(size_t(Hp) * Wp);
    for (int ch = 0; ch < A.C; ++ch) {
        for (int y = 0; y < Hp; ++y)
            for (int x = 0; x < Wp; ++x)
                c[size_t(y) * Wp + x] = A(std::clamp(y - pad, 0, H - 1), std::clamp(x - pad, 0, W - 1), ch);
        for (int x = 0; x < Wp; ++x) splineFilter1d(&c[x], Hp, Wp);
        for (int y = 0; y < Hp; ++y) splineFilter1d(&c[size_t(y) * Wp], Wp, 1);
        for (int i = 0; i < Ho; ++i) {
            const double yy = i / double(f) + pad;
            const int iy = int(std::floor(yy));
            double wy[4];
            bsplineWeights(yy - iy, wy);
            for (int j = 0; j < Wo; ++j) {
                const double xx = j / double(f) + pad;
                const int ix = int(std::floor(xx));
                double wx[4];
                bsplineWeights(xx - ix, wx);
                double v = 0.0;
                for (int a = 0; a < 4; ++a) {
                    const int ry = std::clamp(iy - 1 + a, 0, Hp - 1);
                    double row = 0.0;
                    for (int b = 0; b < 4; ++b) row += wx[b] * c[size_t(ry) * Wp + std::clamp(ix - 1 + b, 0, Wp - 1)];
                    v += wy[a] * row;
                }
                out(i, j, ch) = v;
            }
        }
    }
    return out;
}

// ---------- semi-global aggregation with a hard slope band (lab._agg_dir, lab.sgm) ----------
void aggDir(const std::vector<double>& D, std::vector<double>& out, int H, int W, int L, int dy, int dx, int s, double lam)
{
    constexpr double BIG = 1e6;
    out.assign(D.size(), 0.0);
    // Walk along x when dx != 0 (predecessor (y-dy, x-dx)), else along y (predecessor (y-dy, x)).
    const bool alongX = dx != 0;
    const int lines = alongX ? W : H;
    const int across = alongX ? H : W;
    const int step = alongX ? dx : dy;
    std::vector<double> best(L);
    for (int t = 0; t < lines; ++t) {
        const int li = step > 0 ? t : lines - 1 - t;
        for (int a = 0; a < across; ++a) {
            const int y = alongX ? a : li, x = alongX ? li : a;
            const double* d = &D[(size_t(y) * W + x) * L];
            double* cur = &out[(size_t(y) * W + x) * L];
            if (t == 0) { std::copy(d, d + L, cur); continue; }
            const int py = alongX ? y - dy : y - dy, px = alongX ? x - dx : x;
            if (py < 0 || py >= H || px < 0 || px >= W) { std::copy(d, d + L, cur); continue; }
            const double* pv = &out[(size_t(py) * W + px) * L];
            double mn = pv[0];
            for (int l = 1; l < L; ++l) mn = std::min(mn, pv[l]);
            for (int l = 0; l < L; ++l) {
                double b = BIG;
                for (int dd = -s; dd <= s; ++dd) {
                    const int k = l - dd;
                    const double sh = (k >= 0 && k < L) ? pv[k] : BIG;
                    b = std::min(b, sh + lam * std::abs(dd));
                }
                b -= mn;
                cur[l] = d[l] + std::min(b, BIG);
            }
        }
    }
}

// lab.net_cut (the SGM version): labels and the uniqueness margin.
std::vector<int> netCut(const std::vector<double>& D, int H, int W, int L, int s, double lam, std::vector<double>& margin)
{
    const std::vector<double> S = detail::sgm(D, H, W, L, s, lam);
    std::vector<int> lab(size_t(H) * W);
    margin.assign(size_t(H) * W, 0.0);
    for (size_t i = 0; i < lab.size(); ++i) {
        const double* sv = &S[i * L];
        int best = 0;
        for (int l = 1; l < L; ++l) if (sv[l] < sv[best]) best = l;
        lab[i] = best;
        double farCost = std::numeric_limits<double>::infinity();
        for (int k = 0; k < L; ++k) if (std::abs(k - best) >= 6) farCost = std::min(farCost, sv[k]);
        margin[i] = (farCost - sv[best]) / 8.0;
    }
    return lab;
}

// lab.ridge_refine with win=2, on float32 profiles.
void ridgeRefine(const std::vector<float>& prof, const std::vector<int>& lab, int n, int L, int Hc,
                 std::vector<double>& h, std::vector<double>& strength)
{
    h.assign(n, 0.0);
    strength.assign(n, 0.0);
    for (int i = 0; i < n; ++i) {
        const float* p = &prof[size_t(i) * L];
        const int a = std::max(lab[i] - 2, 1), b = std::min(lab[i] + 2, L - 2);
        int k = a;
        for (int j = a + 1; j <= b; ++j) if (p[j] > p[k]) k = j;
        const float y0 = p[k - 1], y1 = p[k], y2 = p[k + 1];
        const float den = y0 - 2.0f * y1 + y2;
        const float off = den < 0 ? 0.5f * (y0 - y2) / den : 0.0f;
        h[i] = double(k - Hc) + double(std::clamp(off, -0.5f, 0.5f));
        strength[i] = y1;
    }
}

struct NetInfo {
    Mask unkBox;
    std::vector<double> margin; // full roi, from the first pass
};

// lab.net_fill with f=5, s=2, lam=0, passes=2, strength_min=60, gap_cost=1, no template.
Field netFill(const Field& P, const Mask& known, const Mask& unk, VolumeSampler& vol, int Hh, const Field* base0,
              NetInfo* info, int f = 5, int s = 2, int H2 = 8)
{
    const int H = unk.H, W = unk.W;
    const Mask freeM = ~known;
    Field base;
    if (!base0) base = plateFill(P, known, freeM);
    else if ((freeM & ~unk).any()) base = plateFill(*base0, ~freeM | unk, freeM & ~unk);
    else base = *base0;
    int ymin = H, ymax = -1, xmin = W, xmax = -1;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            if (unk(y, x)) { ymin = std::min(ymin, y); ymax = std::max(ymax, y); xmin = std::min(xmin, x); xmax = std::max(xmax, x); }
    const int y0 = std::max(ymin - 2, 0), y1 = std::min(ymax + 3, H), x0 = std::max(xmin - 2, 0), x1 = std::min(xmax + 3, W);
    const Mask kn = known.crop(y0, y1, x0, x1), un = unk.crop(y0, y1, x0, x1);
    const int bh = y1 - y0, bw = x1 - x0;
    if (info) info->margin.assign(size_t(H) * W, 0.0);
    for (int it = 0; it < 2; ++it) {
        const int Hc = it == 0 ? Hh : H2;
        const int L = 2 * Hc + 1;
        const Field b = base.crop(y0, y1, x0, x1);
        const Field F = upsampleGrid(b, f);
        const int Fh = F.H, Fw = F.W;
        // np.gradient (central inside, one-sided at the edges) and n = gx x gy
        std::vector<cv::Vec3d> n(size_t(Fh) * Fw);
        auto grad = [&](int y, int x, bool alongY) {
            cv::Vec3d g;
            const int N = alongY ? Fh : Fw, i = alongY ? y : x;
            for (int c = 0; c < 3; ++c) {
                auto v = [&](int j) { return alongY ? F(j, x, c) : F(y, j, c); };
                if (N == 1) g[c] = 0.0;
                else if (i == 0) g[c] = v(1) - v(0);
                else if (i == N - 1) g[c] = v(N - 1) - v(N - 2);
                else g[c] = (v(i + 1) - v(i - 1)) / 2.0;
            }
            return g;
        };
        for (int y = 0; y < Fh; ++y)
            for (int x = 0; x < Fw; ++x) n[size_t(y) * Fw + x] = normalized(cross(grad(y, x, false), grad(y, x, true)));
        std::vector<cv::Vec3d> pts(size_t(Fh) * Fw * L);
        for (int y = 0; y < Fh; ++y)
            for (int x = 0; x < Fw; ++x) {
                const size_t i = size_t(y) * Fw + x;
                const cv::Vec3d p(F(y, x, 0), F(y, x, 1), F(y, x, 2));
                for (int l = 0; l < L; ++l) {
                    const double hh = double(l - Hc);
                    pts[i * L + l] = cv::Vec3d(p[0] + hh * n[i][0], p[1] + hh * n[i][1], p[2] + hh * n[i][2]);
                }
            }
        const std::vector<float> prof = sampleVolume(vol, pts);
        pts = {};
        std::vector<double> D(prof.size());
        for (size_t i = 0; i < prof.size(); ++i) D[i] = double(1.0f - prof[i] / 255.0f);
        for (int y = 0; y < Fh; ++y)
            for (int x = 0; x < Fw; ++x) {
                auto c = [&](int a, int bb) { return kn(std::min((y + a) / f, bh - 1), std::min((x + bb) / f, bw - 1)); };
                if (c(0, 0) && c(f - 1, f - 1) && c(0, f - 1) && c(f - 1, 0)) {
                    double* d = &D[(size_t(y) * Fw + x) * L];
                    for (int l = 0; l < L; ++l) d[l] = 50.0;
                    d[Hc] = 0.0;
                }
            }
        std::vector<double> margin;
        const std::vector<int> lab = netCut(D, Fh, Fw, L, s, 0.0, margin);
        // coarse nodes
        std::vector<float> pc(size_t(bh) * bw * L);
        std::vector<int> lc(size_t(bh) * bw);
        for (int y = 0; y < bh; ++y)
            for (int x = 0; x < bw; ++x) {
                const size_t fi = size_t(y * f) * Fw + x * f, ci = size_t(y) * bw + x;
                std::copy(&prof[fi * L], &prof[fi * L] + L, &pc[ci * L]);
                lc[ci] = std::clamp(lab[fi], 0, L - 1);
            }
        std::vector<double> hr, stg;
        ridgeRefine(pc, lc, bh * bw, L, Hc, hr, stg);
        // continuous refine: ridge data where it exists, else stay weakly near the discrete pick
        const Mask fr = ~kn;
        std::vector<int> idx(size_t(bh) * bw, -1);
        int nfr = 0;
        for (int i = 0; i < bh * bw; ++i) if (fr.m[i]) idx[i] = nfr++;
        std::vector<Extra> extra;
        for (int y = 0; y < bh; ++y)
            for (int x = 0; x < bw; ++x) {
                const int ci = y * bw + x;
                if (!un.m[ci]) continue;
                const double w = stg[ci] >= 60.0 ? std::clamp(stg[ci] / 255.0, 0.0, 1.0) : 0.0;
                if (w > 0) extra.push_back({idx[ci], w, {hr[ci]}});
                else extra.push_back({idx[ci], 0.15, {double(lc[ci] - Hc)}});
            }
        const Field hf = plateFill(Field(bh, bw, 1, 0.0), kn, fr, extra);
        for (int y = 0; y < bh; ++y)
            for (int x = 0; x < bw; ++x) {
                if (!un(y, x)) continue;
                const cv::Vec3d& nc = n[size_t(y * f) * Fw + x * f];
                for (int c = 0; c < 3; ++c) base(y0 + y, x0 + x, c) = b(y, x, c) + hf(y, x, 0) * nc[c];
            }
        if (it == 0 && info)
            for (int y = 0; y < bh; ++y)
                for (int x = 0; x < bw; ++x) info->margin[size_t(y0 + y) * W + x0 + x] = margin[size_t(y * f) * Fw + x * f];
    }
    Field out = P;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            if (unk(y, x)) for (int c = 0; c < 3; ++c) out(y, x, c) = base(y, x, c);
    return out;
}

// scipy.ndimage.label (4-connectivity) of binary_fill_holes(v) & ~v.
Mask fillHoles(const Mask& v)
{
    // background cells 4-connected to the border stay background
    Mask outside(v.H, v.W);
    std::vector<std::pair<int, int>> stack;
    auto push = [&](int y, int x) {
        if (y < 0 || y >= v.H || x < 0 || x >= v.W || v(y, x) || outside(y, x)) return;
        outside(y, x) = 1;
        stack.emplace_back(y, x);
    };
    for (int x = 0; x < v.W; ++x) { push(0, x); push(v.H - 1, x); }
    for (int y = 0; y < v.H; ++y) { push(y, 0); push(y, v.W - 1); }
    while (!stack.empty()) {
        auto [y, x] = stack.back();
        stack.pop_back();
        push(y + 1, x); push(y - 1, x); push(y, x + 1); push(y, x - 1);
    }
    Mask holes(v.H, v.W);
    for (size_t i = 0; i < v.m.size(); ++i) holes.m[i] = !v.m[i] && !outside.m[i];
    return holes;
}

int labelComponents(const Mask& m, std::vector<int>& lab)
{
    lab.assign(m.m.size(), 0);
    int n = 0;
    std::vector<std::pair<int, int>> stack;
    for (int y0 = 0; y0 < m.H; ++y0)
        for (int x0 = 0; x0 < m.W; ++x0) {
            if (!m(y0, x0) || lab[size_t(y0) * m.W + x0]) continue;
            ++n;
            lab[size_t(y0) * m.W + x0] = n;
            stack.emplace_back(y0, x0);
            while (!stack.empty()) {
                auto [y, x] = stack.back();
                stack.pop_back();
                const int ny[4] = {y + 1, y - 1, y, y}, nx[4] = {x, x, x + 1, x - 1};
                for (int k = 0; k < 4; ++k) {
                    if (ny[k] < 0 || ny[k] >= m.H || nx[k] < 0 || nx[k] >= m.W) continue;
                    const size_t i = size_t(ny[k]) * m.W + nx[k];
                    if (m.m[i] && !lab[i]) { lab[i] = n; stack.emplace_back(ny[k], nx[k]); }
                }
            }
        }
    return n;
}

// 1D squared distance transform (Felzenszwalb & Huttenlocher), exact on integers.
void edt1d(const std::vector<double>& f, std::vector<double>& d)
{
    const int n = int(f.size());
    std::vector<int> v(n);
    std::vector<double> z(n + 1);
    int k = 0;
    v[0] = 0; z[0] = -std::numeric_limits<double>::infinity(); z[1] = std::numeric_limits<double>::infinity();
    for (int q = 1; q < n; ++q) {
        double s;
        while (true) {
            const int p = v[k];
            s = ((f[q] + double(q) * q) - (f[p] + double(p) * p)) / (2.0 * q - 2.0 * p);
            if (s <= z[k] && k > 0) --k; else break;
        }
        if (s <= z[k]) { v[k] = q; z[k + 1] = std::numeric_limits<double>::infinity(); continue; }
        ++k; v[k] = q; z[k] = s; z[k + 1] = std::numeric_limits<double>::infinity();
    }
    d.assign(n, 0.0);
    k = 0;
    for (int q = 0; q < n; ++q) {
        while (z[k + 1] < q) ++k;
        d[q] = double(q - v[k]) * (q - v[k]) + f[v[k]];
    }
}

double logistic(double z) { return 1.0 / (1.0 + std::exp(-z)); }

// Share of traced cells that have a predicted sheet within 2 voxels along their normal.
// The Python reference samples 20 random 8x8 patches; that estimate moves by about 0.1 between
// draws, which is enough to flip the gate on segments near the limit. Here `samples` single
// cells, evenly spaced over the valid cells, are used instead, so the value is the same on
// every run and close to the share over the whole segment.
double alignmentCheck(const Field& P, const Mask& v, VolumeSampler& vol, int samples)
{
    const Field n = fillNormals(P, v);
    std::vector<int> cells;
    for (int y = 0; y < v.H; ++y)
        for (int x = 0; x < v.W; ++x)
            if (v(y, x) && std::isfinite(n(y, x, 0)) && std::isfinite(n(y, x, 1)) && std::isfinite(n(y, x, 2)))
                cells.push_back(y * v.W + x);
    if (cells.empty()) return 0.0;
    const size_t count = std::min(cells.size(), size_t(std::max(samples, 1)));
    int hits = 0, total = 0;
    std::vector<cv::Vec3d> pts(13);
    for (size_t j = 0; j < count; ++j) {
        // One cell per read: the sampler fetches the bounding box of the points it is given.
        const int c = cells[(j * cells.size()) / count + cells.size() / (2 * count)];
        const int y = c / v.W, x = c % v.W;
        for (int h = -6; h <= 6; ++h)
            pts[h + 6] = {P(y, x, 0) + h * n(y, x, 0), P(y, x, 1) + h * n(y, x, 1), P(y, x, 2) + h * n(y, x, 2)};
        const std::vector<float> prof = sampleVolume(vol, pts);
        int best = 0;
        for (int h = 1; h < 13; ++h) if (prof[h] > prof[best]) best = h;
        hits += (std::abs(best - 6) <= 2 && prof[best] >= 100.0f) ? 1 : 0;
        ++total;
    }
    return total ? double(hits) / total : 0.0;
}

Result run(const Field& P, const Mask& v, const Field& T, const Mask& tv, const cv::Mat_<uint8_t>& support,
           VolumeSampler& pr, const Model& model, const Options& options)
{
    const int H = v.H, W = v.W;
    Result res;
    res.features.create(H, W);
    std::fill(reinterpret_cast<double*>(res.features.data), reinterpret_cast<double*>(res.features.data) + size_t(H) * W * FeatureCount, kNaN);
    res.fill1.create(H, W);
    res.fill1.setTo(cv::Scalar::all(kNaN));
    res.fill2.create(H, W);
    res.fill2.setTo(cv::Scalar::all(kNaN));

    res.alignment = options.alignmentOverride >= 0 ? options.alignmentOverride : alignmentCheck(P, v, pr, options.alignmentSamples);

    std::vector<int> lab;
    const int nh = labelComponents(fillHoles(v), lab);
    cv::Mat_<uint8_t> traced(H, W);
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) traced(y, x) = v(y, x);
    const cv::Mat_<double> rd = detail::distanceToTraced(traced);

    std::vector<std::vector<int>> members(nh + 1);
    for (int i = 0; i < H * W; ++i) if (lab[i]) members[lab[i]].push_back(i);
    for (int k = 1; k <= nh; ++k) {
        const auto& cells = members[k];
        const int size = int(cells.size());
        if (size < 1 || size > options.maxHoleCells) continue;
        if (!std::all_of(cells.begin(), cells.end(), [&](int i) { return tv.m[i] != 0; })) continue;
        ++res.holes;
        int ymin = H, ymax = 0, xmin = W, xmax = 0;
        for (int i : cells) { ymin = std::min(ymin, i / W); ymax = std::max(ymax, i / W); xmin = std::min(xmin, i % W); xmax = std::max(xmax, i % W); }
        const int sy0 = std::max(ymin - 4, 0), sy1 = std::min(ymax + 5, H), sx0 = std::max(xmin - 4, 0), sx1 = std::min(xmax + 5, W);
        Mask unk(sy1 - sy0, sx1 - sx0);
        for (int i : cells) unk(i / W - sy0, i % W - sx0) = 1;
        const Mask known = v.crop(sy0, sy1, sx0, sx1);
        const Field Pr = P.crop(sy0, sy1, sx0, sx1), Tin = T.crop(sy0, sy1, sx0, sx1);
        Field N1, N2;
        NetInfo info;
        try {
            N1 = netFill(Pr, known, unk, pr, 40, nullptr, &info);
            N2 = netFill(Pr, known, unk, pr, 10, &Tin, nullptr);
        } catch (const std::exception& e) {
            res.log.push_back("hole " + std::to_string(k) + " second fill failed: " + e.what());
            ++res.holesSkipped;
            continue;
        }
        const Mask use = known | unk;
        Field nT = fillNormals(Tin, use);
        for (double& a : nT.a) if (std::isnan(a)) a = 0.0;
        auto dist = [&](const Field& A, const Field& B, int y, int x) {
            double s = 0.0;
            for (int c = 0; c < 3; ++c) s += (A(y, x, c) - B(y, x, c)) * nT(y, x, c);
            return std::abs(s);
        };
        auto strength = [&](const Field& A) {
            std::vector<cv::Vec3d> pts;
            for (int y = 0; y < unk.H; ++y)
                for (int x = 0; x < unk.W; ++x)
                    if (unk(y, x))
                        for (int h = -1; h <= 1; ++h)
                            pts.emplace_back(A(y, x, 0) + h * nT(y, x, 0), A(y, x, 1) + h * nT(y, x, 1), A(y, x, 2) + h * nT(y, x, 2));
            const std::vector<float> s = sampleVolume(pr, pts);
            std::vector<double> out(s.size() / 3);
            for (size_t i = 0; i < out.size(); ++i) out[i] = std::max({s[3 * i], s[3 * i + 1], s[3 * i + 2]});
            return out;
        };
        const std::vector<double> sTr = strength(Tin), sPol = strength(N2);
        int j = 0;
        for (int y = 0; y < unk.H; ++y)
            for (int x = 0; x < unk.W; ++x) {
                if (!unk(y, x)) continue;
                const int gy = sy0 + y, gx = sx0 + x;
                auto& f = res.features(gy, gx);
                const uint8_t sup = support.empty() ? 0 : support(gy, gx);
                f[Sup] = sup > 0 ? sup : 3;
                f[DTn] = dist(N1, Tin, y, x);
                f[RimDist] = rd(gy, gx);
                f[STr] = sTr[j];
                f[SPol] = sPol[j];
                f[DPn] = dist(N2, N1, y, x);
                f[Size] = size;
                f[Margin] = info.margin[size_t(y) * unk.W + x];
                res.fill1(gy, gx) = cv::Vec3d(N1(y, x, 0), N1(y, x, 1), N1(y, x, 2));
                res.fill2(gy, gx) = cv::Vec3d(N2(y, x, 0), N2(y, x, 1), N2(y, x, 2));
                ++j;
            }
    }

    res.trust = cv::Mat_<uint8_t>(H, W, uint8_t(0));
    res.riskU8 = cv::Mat_<uint8_t>(H, W, uint8_t(0));
    res.risk = cv::Mat_<double>(H, W, kNaN);
    const bool aligned = res.alignment >= options.minAlignment;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const bool filled = !v(y, x) && tv(y, x);
            if (!filled) continue;
            ++res.filled;
            std::array<double, FeatureCount> f;
            for (int i = 0; i < FeatureCount; ++i) f[i] = res.features(y, x)[i];
            const bool done = std::isfinite(f[DTn]);
            res.trust(y, x) = 3;
            res.riskU8(y, x) = 255;
            if (!done) continue;
            ++res.scored;
            const double p = risk(f, model);
            res.risk(y, x) = p;
            res.riskU8(y, x) = uint8_t(std::nearbyint(254.0 * p) + 1); // numpy rounds half to even
            if (aligned) res.trust(y, x) = trustClass(p, model);
        }
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            switch (res.trust(y, x)) {
            case 1: ++res.trusted; break;
            case 2: ++res.check; break;
            case 3: ++res.doNotRead; break;
            default: break;
            }
        }
    return res;
}

// ---------- drift check ----------
constexpr double kGradientSigma = 1.5, kTensorSigma = 4.0, kTruncate = 3.0, kMaskSigma = 2.0;
constexpr int kTensorBlock = 128;
constexpr int kHuberIterations = 6;
constexpr double kHuberDelta = 1.0;

struct SheetNormal {
    cv::Vec3d n{0.0, 0.0, 0.0}; // xyz, zero where the tensor is not usable
    double anisotropy{0.0};      // 1 - l2 / l3; 0 where not usable
    bool usable{false};          // the volume has signal with a direction here
};

// A dense box of a volume, [lo, lo + shape) in zyx voxels; below voxel 1 reads as 0.
std::vector<float> readBox(VolumeSampler& vol, const std::array<int, 3>& lo, const std::array<int, 3>& shape)
{
    std::vector<float> box;
    box.reserve(size_t(shape[0]) * shape[1] * shape[2]);
    std::vector<cv::Vec3d> pts;
    pts.reserve(size_t(shape[1]) * shape[2]);
    for (int z = 0; z < shape[0]; ++z) { // slice by slice: the positions are 6x the voxels
        pts.clear();
        for (int y = 0; y < shape[1]; ++y)
            for (int x = 0; x < shape[2]; ++x) pts.emplace_back(lo[2] + x, lo[1] + y, lo[0] + z);
        const std::vector<float> slice = sampleVolume(vol, pts);
        box.insert(box.end(), slice.begin(), slice.end());
    }
    return box;
}

// Trilinear value of a zyx field at a local (z, y, x) position inside it.
double trilinear(const float* f, const std::array<int, 3>& shape, const double q[3])
{
    int i[3];
    double t[3];
    for (int a = 0; a < 3; ++a) {
        const double c = std::clamp(q[a], 0.0, double(shape[a] - 1));
        i[a] = std::min(int(c), shape[a] - 2);
        t[a] = c - i[a];
    }
    const size_t sy = size_t(shape[2]), sz = size_t(shape[1]) * shape[2];
    const float* p = f + i[0] * sz + i[1] * sy + i[2];
    const auto lerp = [](double a, double b, double w) { return a + (b - a) * w; };
    const double c00 = lerp(p[0], p[1], t[2]), c01 = lerp(p[sy], p[sy + 1], t[2]);
    const double c10 = lerp(p[sz], p[sz + 1], t[2]), c11 = lerp(p[sz + sy], p[sz + sy + 1], t[2]);
    return lerp(lerp(c00, c01, t[1]), lerp(c10, c11, t[1]), t[0]);
}

// Structure-tensor sheet normals of a volume at xyz points, computed blockwise.
// useMask: anisotropy 0 (not usable) where under half of the smoothed neighbourhood is nonzero.
// A tensor with trace below minEnergy (no signal: empty, zero or constant volume, or signal
// beyond the filter's reach) has no direction: not usable, normal and anisotropy 0.
std::vector<SheetNormal> sheetNormalsAt(VolumeSampler& vol, const std::vector<cv::Vec3d>& pts, bool useMask, double minEnergy)
{
    namespace tr = vcr::transforms;
    std::vector<SheetNormal> out(pts.size());
    const int margin = int(std::ceil(kTruncate * (kTensorSigma + kGradientSigma))) + 2;
    std::map<std::array<int, 3>, std::vector<size_t>> blocks;
    for (size_t i = 0; i < pts.size(); ++i)
        blocks[{int(std::floor(pts[i][0] / kTensorBlock)), int(std::floor(pts[i][1] / kTensorBlock)),
                int(std::floor(pts[i][2] / kTensorBlock))}].push_back(i);
    // Read every block's box first (the sampler is used from one thread), then compute
    // the tensors of the blocks in parallel: each block only writes its own points.
    struct Block { const std::vector<size_t>* members; std::array<int, 3> lo, shape; std::vector<float> box; };
    std::vector<Block> work;
    for (const auto& [key, members] : blocks) {
        Block b;
        b.members = &members;
        for (int a = 0; a < 3; ++a) {
            double mn = std::numeric_limits<double>::infinity(), mx = -mn;
            for (size_t i : members) { mn = std::min(mn, pts[i][2 - a]); mx = std::max(mx, pts[i][2 - a]); }
            b.lo[a] = int(std::floor(mn)) - margin;
            b.shape[a] = int(std::ceil(mx)) + margin - b.lo[a];
        }
        if (size_t(b.shape[0]) * b.shape[1] * b.shape[2] > size_t(64) << 20) throw std::runtime_error("drift check: block too large");
        b.box = readBox(vol, b.lo, b.shape);
        work.push_back(std::move(b));
    }
    std::string failure;
#pragma omp parallel for schedule(dynamic) num_threads(4)
    for (int bi = 0; bi < int(work.size()); ++bi) {
        try {
            Block& block = work[size_t(bi)];
            const auto& members = *block.members;
            const auto& lo = block.lo;
            const auto& shape = block.shape;
            const size_t voxels = block.box.size();
            const tr::Shape dims{1, size_t(shape[0]), size_t(shape[1]), size_t(shape[2])};
            std::vector<float> box = std::move(block.box);

            std::vector<float> inside;
            if (useMask) {
                inside.resize(voxels);
                for (size_t i = 0; i < voxels; ++i) inside[i] = box[i] > 0.0f ? 1.0f : 0.0f;
                tr::gaussian_blur(inside, tr::Grid(tr::Shape{dims[1], dims[2], dims[3]}),
                                  std::vector<double>(3, kMaskSigma), kTruncate, tr::Boundary::Reflect, false);
            }

            tr::Array image(dims, 'f', sizeof(float));
            std::copy(box.begin(), box.end(), static_cast<float*>(image.data()));
            std::vector<float>().swap(box);
            tr::Target target;
            target.refill = false;
            tr::Sample sample{{"image", {std::move(image), target}}};
            tr::StructureTensor st;
            st.derivative = tr::Derivative::Gaussian;
            st.sigma = kGradientSigma;
            st.rho = kTensorSigma;
            st.truncate = kTruncate;
            st.boundary = tr::Boundary::Nearest;
            st.output = "tensor";
            tr::apply(st, sample, tr::Parameters{});
            auto& tensor = sample.at("tensor").array; // zz zy zx yy yx xx
            const float* comps = static_cast<const float*>(tensor.data());

            for (size_t i : members) {
                const double q[3] = {pts[i][2] - lo[0], pts[i][1] - lo[1], pts[i][0] - lo[2]};
                double c[6];
                bool finite = true;
                for (int k = 0; k < 6; ++k) {
                    c[k] = trilinear(comps + size_t(k) * voxels, shape, q);
                    finite = finite && std::isfinite(c[k]);
                }
                if (!finite) continue;
                if (!(c[0] + c[3] + c[5] >= minEnergy)) continue; // no signal: no direction
                Eigen::Matrix3d m; // xyz order
                m << c[5], c[4], c[2],
                     c[4], c[3], c[1],
                     c[2], c[1], c[0];
                const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(m);
                const auto& w = eig.eigenvalues();
                const Eigen::Vector3d top = eig.eigenvectors().col(2);
                SheetNormal& s = out[i];
                s.n = {top[0], top[1], top[2]};
                s.anisotropy = 1.0 - w[1] / (w[2] + 1e-9);
                if (!std::isfinite(s.anisotropy) || !std::isfinite(top[0])) { s = {}; continue; }
                s.usable = true;
                if (useMask && trilinear(inside.data(), shape, q) < 0.5) { s.anisotropy = 0.0; s.usable = false; }
            }
        } catch (const std::exception& e) {
#pragma omp critical(vc_inpaint_drift_failure)
            failure = e.what();
        }
    }
    if (!failure.empty()) throw std::runtime_error(failure);
    return out;
}

// The fill normals with gaps closed: a cell without a normal (patch edge) borrows
// from its 3x3 neighbourhood, largest magnitude per component, sign of their sum.
Field completedNormals(const Field& P, const Mask& use)
{
    Field nf = fillNormals(P, use);
    for (double& a : nf.a) if (!std::isfinite(a)) a = 0.0;
    Mask bad(P.H, P.W);
    bool any = false;
    for (int y = 0; y < P.H; ++y)
        for (int x = 0; x < P.W; ++x) {
            bad(y, x) = std::sqrt(nf(y, x, 0) * nf(y, x, 0) + nf(y, x, 1) * nf(y, x, 1) + nf(y, x, 2) * nf(y, x, 2)) < 0.5;
            any = any || (bad(y, x) && use(y, x));
        }
    Field out = nf;
    if (any) {
        for (int y = 0; y < P.H; ++y)
            for (int x = 0; x < P.W; ++x) {
                if (!bad(y, x)) continue;
                for (int c = 0; c < 3; ++c) {
                    double mag = 0.0, sum = 0.0;
                    for (int dy = -1; dy <= 1; ++dy)
                        for (int dx = -1; dx <= 1; ++dx) {
                            const double v = nf(std::clamp(y + dy, 0, P.H - 1), std::clamp(x + dx, 0, P.W - 1), c);
                            mag = std::max(mag, std::abs(v));
                            sum += v;
                        }
                    out(y, x, c) = mag * (sum > 0.0 ? 1.0 : sum < 0.0 ? -1.0 : 0.0);
                }
            }
    }
    for (int y = 0; y < P.H; ++y)
        for (int x = 0; x < P.W; ++x) {
            const double n = std::sqrt(out(y, x, 0) * out(y, x, 0) + out(y, x, 1) * out(y, x, 1) + out(y, x, 2) * out(y, x, 2)) + 1e-9;
            for (int c = 0; c < 3; ++c) out(y, x, c) /= n;
        }
    return out;
}

// Integrates the across-sheet steps of T over cells (unknowns) with 0 on rim.
// N: sheet normals (zero where unknown), w: cell weights. Returns the drift per cell of
// `cells` in row-major order.
std::vector<double> integrateDrift(const Field& T, const Mask& cells, const Mask& rim, const Field& N, const Field& w)
{
    const int H = cells.H, W = cells.W;
    std::vector<int> idx(size_t(H) * W, -1);
    int n = 0;
    for (size_t i = 0; i < idx.size(); ++i) if (cells.m[i]) idx[i] = n++;
    struct Edge { int a, b; double g, w; };
    std::vector<Edge> edges;
    const int dirs[4][2] = {{0, 1}, {1, 0}, {1, 1}, {1, -1}};
    for (const auto& d : dirs)
        for (int y = 0; y + d[0] < H; ++y)
            for (int x = std::max(0, -d[1]); x < std::min(W, W - d[1]); ++x) {
                const int yb = y + d[0], xb = x + d[1];
                const bool ua = cells(y, x) || rim(y, x), ub = cells(yb, xb) || rim(yb, xb);
                if (!ua || !ub || !(cells(y, x) || cells(yb, xb))) continue;
                double nm[3], norm = 0.0;
                for (int c = 0; c < 3; ++c) { nm[c] = N(y, x, c) + N(yb, xb, c); norm += nm[c] * nm[c]; }
                norm = std::sqrt(norm) + 1e-9;
                double g = 0.0;
                for (int c = 0; c < 3; ++c) g += (T(yb, xb, c) - T(y, x, c)) * nm[c] / norm;
                if (!std::isfinite(g)) continue;
                edges.push_back({idx[size_t(y) * W + x], idx[size_t(yb) * W + xb], g, std::sqrt(w(y, x) * w(yb, xb)) + 1e-3});
            }
    const auto solve = [&](const std::vector<double>& scale) {
        // Normal equations of rows  w (h_b - h_a) = w g,  plus 1e-6 on the diagonal.
        std::vector<Eigen::Triplet<double>> triplets;
        triplets.reserve(edges.size() * 4 + n);
        Eigen::VectorXd rhs = Eigen::VectorXd::Zero(n);
        for (size_t e = 0; e < edges.size(); ++e) {
            const Edge& ed = edges[e];
            const double ww = ed.w * scale[e], w2 = ww * ww;
            if (ed.b >= 0) { triplets.emplace_back(ed.b, ed.b, w2); rhs[ed.b] += w2 * ed.g; }
            if (ed.a >= 0) { triplets.emplace_back(ed.a, ed.a, w2); rhs[ed.a] -= w2 * ed.g; }
            if (ed.a >= 0 && ed.b >= 0) { triplets.emplace_back(ed.a, ed.b, -w2); triplets.emplace_back(ed.b, ed.a, -w2); }
        }
        for (int i = 0; i < n; ++i) triplets.emplace_back(i, i, 1e-6);
        Eigen::SparseMatrix<double> A(n, n);
        A.setFromTriplets(triplets.begin(), triplets.end());
        Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt(A);
        if (ldlt.info() != Eigen::Success) throw std::runtime_error("drift check: factorization failed");
        const Eigen::VectorXd h = ldlt.solve(rhs);
        return std::vector<double>(h.data(), h.data() + n);
    };
    std::vector<double> scale(edges.size(), 1.0);
    std::vector<double> h = solve(scale);
    for (int it = 0; it < kHuberIterations; ++it) {
        for (size_t e = 0; e < edges.size(); ++e) {
            const Edge& ed = edges[e];
            const double res = std::abs((ed.b >= 0 ? h[ed.b] : 0.0) - (ed.a >= 0 ? h[ed.a] : 0.0) - ed.g);
            scale[e] = res <= kHuberDelta ? 1.0 : std::sqrt(kHuberDelta / std::max(res, 1e-9));
        }
        h = solve(scale);
    }
    return h;
}

DriftResult runDrift(const Mask& v, const Field& T, const Mask& tv, VolumeSampler& ct, VolumeSampler& pr, const DriftOptions& options)
{
    const int H = v.H, W = v.W;
    DriftResult res;
    res.drift = cv::Mat_<double>(H, W, kNaN);
    res.status = cv::Mat_<uint8_t>(H, W, uint8_t(DriftNotFilled));
    std::vector<int> lab;
    const int nh = labelComponents(fillHoles(v), lab);
    std::vector<std::vector<int>> members(nh + 1);
    for (int i = 0; i < H * W; ++i) if (lab[i]) members[lab[i]].push_back(i);
    for (int k = 1; k <= nh; ++k) {
        const auto& cells = members[k];
        const int size = int(cells.size());
        if (size < 1) continue;
        HoleDrift hd;
        hd.id = k;
        hd.cells = size;
        hd.y0 = H; hd.x0 = W; hd.y1 = 0; hd.x1 = 0;
        for (int i : cells) { hd.y0 = std::min(hd.y0, i / W); hd.y1 = std::max(hd.y1, i / W); hd.x0 = std::min(hd.x0, i % W); hd.x1 = std::max(hd.x1, i % W); }
        const auto notChecked = [&](uint8_t why, const std::string& reason) {
            int filledCells = 0;
            for (int i : cells) if (tv.m[i]) { res.status(i / W, i % W) = why; ++filledCells; }
            res.notChecked += filledCells;
            hd.notMeasured = filledCells;
            hd.status = "not checked";
            hd.reason = reason;
            res.holeReports.push_back(hd);
        };
        if (size > options.maxHoleCells) { notChecked(DriftHoleTooLarge, "hole has " + std::to_string(size) + " cells, over " + std::to_string(options.maxHoleCells)); continue; }
        if (!std::all_of(cells.begin(), cells.end(), [&](int i) { return tv.m[i] != 0; })) { notChecked(DriftHoleNotFilled, "hole not completely filled"); continue; }
        ++res.holes;
        const int ymin = hd.y0, ymax = hd.y1, xmin = hd.x0, xmax = hd.x1;
        const int sy0 = std::max(ymin - 4, 0), sy1 = std::min(ymax + 5, H), sx0 = std::max(xmin - 4, 0), sx1 = std::min(xmax + 5, W);
        const int h = sy1 - sy0, w = sx1 - sx0;
        Mask mm(h, w);
        for (int i : cells) mm(i / W - sy0, i % W - sx0) = 1;
        const Mask known = v.crop(sy0, sy1, sx0, sx1);
        // rim: traced cells within 2 steps (4-connected) of the hole
        Mask nearRim = mm;
        for (int step = 0; step < 2; ++step) {
            Mask grown = nearRim;
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x)
                    if (nearRim(y, x)) {
                        if (y > 0) grown(y - 1, x) = 1;
                        if (y + 1 < h) grown(y + 1, x) = 1;
                        if (x > 0) grown(y, x - 1) = 1;
                        if (x + 1 < w) grown(y, x + 1) = 1;
                    }
            nearRim = grown;
        }
        Mask rim(h, w);
        for (size_t i = 0; i < rim.m.size(); ++i) rim.m[i] = known.m[i] && !mm.m[i] && nearRim.m[i];
        const Mask use = mm | rim;
        const Field Ts = T.crop(sy0, sy1, sx0, sx1);
        const Field nf = completedNormals(Ts, use);
        for (size_t i = 0; i < rim.m.size(); ++i) hd.rimCells += rim.m[i] ? 1 : 0;

        std::vector<cv::Vec3d> pts;
        std::vector<int> where;
        for (int i = 0; i < h * w; ++i)
            if (use.m[i]) { pts.emplace_back(Ts.a[3 * size_t(i)], Ts.a[3 * size_t(i) + 1], Ts.a[3 * size_t(i) + 2]); where.push_back(i); }
        std::vector<double> drift;
        std::vector<uint8_t> source(size_t(h) * w, 0); // 0 none, else DriftMeasured*
        Mask cellsM(h, w), rimM(h, w);
        try {
            const std::vector<SheetNormal> nc = sheetNormalsAt(ct, pts, true, options.minTensorEnergy),
                                           np = sheetNormalsAt(pr, pts, false, options.minTensorEnergy);
            Field N(h, w, 3, 0.0), Wt(h, w, 1, 0.0);
            Mask ok(h, w);
            for (size_t j = 0; j < pts.size(); ++j) {
                const int y = where[j] / w, x = where[j] % w;
                const auto aligned = [&](const SheetNormal& s) {
                    const double dot = s.n[0] * nf(y, x, 0) + s.n[1] * nf(y, x, 1) + s.n[2] * nf(y, x, 2);
                    return dot < 0.0 ? -s.n : s.n;
                };
                const cv::Vec3d mix = 0.5 * nc[j].anisotropy * aligned(nc[j]) + 0.5 * np[j].anisotropy * aligned(np[j]);
                const double norm = std::sqrt(mix.dot(mix)) + 1e-9;
                for (int c = 0; c < 3; ++c) N(y, x, c) = mix[c] / norm;
                Wt(y, x) = 0.5 * nc[j].anisotropy + 0.5 * np[j].anisotropy;
                source[size_t(where[j])] = nc[j].usable && np[j].usable ? DriftMeasuredBoth
                                         : nc[j].usable ? DriftMeasuredCt
                                         : np[j].usable ? DriftMeasuredPrediction : 0;
                ok(y, x) = source[size_t(where[j])] != 0;
            }
            // Measured: usable signal and joined to a measured rim cell through measured cells
            // (along the integration's 8 neighbour steps). Drift is integrated over those only.
            std::vector<int> queue;
            for (int i = 0; i < h * w; ++i)
                if (rim.m[i] && ok.m[i]) {
                    rimM.m[i] = 1;
                    queue.push_back(i);
                    ++hd.rimBySource[size_t(source[size_t(i)] - DriftMeasuredBoth)];
                }
            hd.rimMeasured = int(queue.size());
            for (size_t q = 0; q < queue.size(); ++q) {
                const int y = queue[q] / w, x = queue[q] % w;
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int yy = y + dy, xx = x + dx;
                        if ((dy == 0 && dx == 0) || yy < 0 || yy >= h || xx < 0 || xx >= w) continue;
                        if (!mm(yy, xx) || !ok(yy, xx) || cellsM(yy, xx)) continue;
                        cellsM(yy, xx) = 1;
                        queue.push_back(yy * w + xx);
                    }
            }
            if (cellsM.any())
                drift = integrateDrift(Ts, cellsM, rimM, N, Wt);
        } catch (const std::exception& e) {
            res.log.push_back("hole " + std::to_string(k) + " drift check failed: " + e.what());
            ++res.holesSkipped;
            for (int i : cells) res.status(i / W, i % W) = DriftReadFailed;
            res.notMeasured += size;
            hd.notMeasured = size;
            hd.status = "failed";
            hd.reason = std::string("drift check failed: ") + e.what();
            res.holeReports.push_back(hd);
            continue;
        }
        int j = 0;
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                if (!mm(y, x)) continue;
                const int gy = sy0 + y, gx = sx0 + x;
                if (!cellsM(y, x)) {
                    res.status(gy, gx) = hd.rimMeasured == 0 ? DriftNoRimSignal
                                       : source[size_t(y) * w + x] == 0 ? DriftNoSignal : DriftDisconnected;
                    ++res.notMeasured;
                    ++hd.notMeasured;
                    continue;
                }
                const uint8_t src = source[size_t(y) * w + x];
                res.status(gy, gx) = src;
                ++hd.bySource[size_t(src - DriftMeasuredBoth)];
                const double d = std::abs(drift[j++]);
                res.drift(gy, gx) = d;
                ++res.checked;
                ++hd.measured;
                hd.maxDrift = std::isnan(hd.maxDrift) ? d : std::max(hd.maxDrift, d);
                if (d > options.threshold) { ++res.drifted; ++hd.drifted; }
            }
        if (hd.notMeasured == 0) hd.status = "measured";
        else {
            hd.status = hd.measured ? "partly measured" : "not measured";
            if (hd.rimMeasured == 0)
                hd.reason = "no usable CT or prediction signal on the traced rim (" + std::to_string(hd.rimCells) + " rim cells)";
            else {
                int noSignal = 0, disconnected = 0;
                for (int y = 0; y < h; ++y)
                    for (int x = 0; x < w; ++x)
                        if (mm(y, x)) {
                            const uint8_t st = res.status(sy0 + y, sx0 + x);
                            noSignal += st == DriftNoSignal;
                            disconnected += st == DriftDisconnected;
                        }
                hd.reason = std::to_string(noSignal) + " cells without usable CT or prediction signal, " +
                            std::to_string(disconnected) + " cells not joined to the traced rim through measured cells";
            }
        }
        res.holeReports.push_back(hd);
    }
    return res;
}

void toField(const cv::Mat_<cv::Vec3f>& pts, Field& F, Mask& valid)
{
    F = Field(pts.rows, pts.cols, 3);
    valid = Mask(pts.rows, pts.cols);
    for (int y = 0; y < pts.rows; ++y)
        for (int x = 0; x < pts.cols; ++x) {
            const cv::Vec3f& p = pts(y, x);
            for (int c = 0; c < 3; ++c) F(y, x, c) = double(p[c]);
            valid(y, x) = p[0] != -1.0f;
        }
}

} // namespace

double risk(const std::array<double, FeatureCount>& features, const Model& model)
{
    double t[FeatureCount];
    for (int i = 0; i < FeatureCount; ++i) {
        double x = std::isnan(features[i]) ? 30.0 : features[i];
        if (i == DTn || i == DPn || i == RimDist || i == Size) x = std::log1p(x);
        if (i == STr || i == SPol) x /= 255.0;
        t[i] = x * model.coef[i];
    }
    // numpy's pairwise sum of 8 terms
    const double z = ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7]));
    return logistic(z + model.intercept);
}

uint8_t trustClass(double p, const Model& model)
{
    if (p <= model.trustBelow) return 1;
    if (p <= model.blockAbove) return 2;
    return 3;
}

double alignment(const cv::Mat_<cv::Vec3f>& traced, VolumeSampler& sampler, int samples)
{
    Field P;
    Mask v;
    toField(traced, P, v);
    return alignmentCheck(P, v, sampler, samples);
}

Result secondOpinion(const cv::Mat_<cv::Vec3f>& original, const cv::Mat_<cv::Vec3f>& inpainted,
                     const cv::Mat_<uint8_t>& support, VolumeSampler& sampler, const Model& model, const Options& options)
{
    if (original.size() != inpainted.size()) throw std::invalid_argument("second opinion: surfaces differ in size");
    Field P, T;
    Mask v, tv;
    toField(original, P, v);
    toField(inpainted, T, tv);
    return run(P, v, T, tv, support, sampler, model, options);
}

Result secondOpinion(const cv::Mat_<cv::Vec3f>& inpainted, const cv::Mat_<uint8_t>& filledMask,
                     const cv::Mat_<uint8_t>& support, VolumeSampler& sampler, const Model& model, const Options& options)
{
    if (filledMask.size() != inpainted.size()) throw std::invalid_argument("second opinion: mask and surface differ in size");
    cv::Mat_<cv::Vec3f> original = inpainted.clone();
    for (int y = 0; y < original.rows; ++y)
        for (int x = 0; x < original.cols; ++x)
            if (filledMask(y, x)) original(y, x) = cv::Vec3f(-1.0f, -1.0f, -1.0f);
    return secondOpinion(original, inpainted, support, sampler, model, options);
}

DriftResult fillDrift(const cv::Mat_<cv::Vec3f>& inpainted, const cv::Mat_<uint8_t>& filledMask,
                      VolumeSampler& ct, VolumeSampler& prediction, const DriftOptions& options)
{
    if (filledMask.size() != inpainted.size()) throw std::invalid_argument("drift check: mask and surface differ in size");
    Field T;
    Mask tv;
    toField(inpainted, T, tv);
    Mask v = tv;
    for (int y = 0; y < v.H; ++y)
        for (int x = 0; x < v.W; ++x)
            if (filledMask(y, x)) v(y, x) = 0;
    return runDrift(v, T, tv, ct, prediction, options);
}

bool driftMeasured(uint8_t status)
{
    return status == DriftMeasuredBoth || status == DriftMeasuredCt || status == DriftMeasuredPrediction;
}

const char* driftStatusName(uint8_t status)
{
    switch (status) {
    case DriftNotFilled: return "not filled";
    case DriftMeasuredBoth: return "measured (CT and prediction)";
    case DriftMeasuredCt: return "measured (CT only)";
    case DriftMeasuredPrediction: return "measured (prediction only)";
    case DriftNoSignal: return "not measured: no usable CT or prediction signal at the cell";
    case DriftDisconnected: return "not measured: not joined to the traced rim through measured cells";
    case DriftNoRimSignal: return "not measured: no usable signal on the hole's traced rim";
    case DriftReadFailed: return "not measured: the hole's drift check failed";
    case DriftHoleTooLarge: return "not checked: hole too large";
    case DriftHoleNotFilled: return "not checked: hole not completely filled";
    default: return "unknown";
    }
}

int applyDriftVeto(cv::Mat_<uint8_t>& classes, const cv::Mat_<double>& drift, double threshold)
{
    if (classes.size() != drift.size()) throw std::invalid_argument("drift veto: classes and drift differ in size");
    int moved = 0;
    for (int y = 0; y < classes.rows; ++y)
        for (int x = 0; x < classes.cols; ++x) {
            uint8_t& c = classes(y, x);
            if ((c == 1 || c == 2) && drift(y, x) > threshold) { ++c; ++moved; } // NaN (not checked) never moves a cell
        }
    return moved;
}

void applyDriftVeto(Result& result, const DriftResult& drift, const DriftOptions& options)
{
    if (result.trust.size() != drift.drift.size()) throw std::invalid_argument("drift veto: trust map and drift differ in size");
    result.driftChecked = drift.checked;
    result.drifted = result.driftTrustedToCheck = result.driftCheckToDoNotRead = 0;
    result.driftThreshold = options.threshold;
    for (int y = 0; y < result.trust.rows; ++y)
        for (int x = 0; x < result.trust.cols; ++x) {
            if (!(drift.drift(y, x) > options.threshold)) continue;
            ++result.drifted;
            uint8_t& c = result.trust(y, x);
            if (c == 1) { c = 2; ++result.driftTrustedToCheck; --result.trusted; ++result.check; }
            else if (c == 2) { c = 3; ++result.driftCheckToDoNotRead; --result.check; ++result.doNotRead; }
        }
    // Filled cells without a drift measurement keep the regular score's class; count them by class.
    result.driftNotMeasured = drift.notMeasured;
    result.driftNotChecked = drift.notChecked;
    result.driftUnmeasuredByClass = {0, 0, 0, 0};
    if (drift.status.size() == result.trust.size())
        for (int y = 0; y < result.trust.rows; ++y)
            for (int x = 0; x < result.trust.cols; ++x) {
                const uint8_t st = drift.status(y, x), c = result.trust(y, x);
                if (c != 0 && st != DriftNotFilled && !driftMeasured(st)) ++result.driftUnmeasuredByClass[std::min<size_t>(c, 3)];
            }
}

nlohmann::json trustReport(const Result& r, const cv::Mat_<cv::Vec3f>& inpainted, const std::string& prediction, const Model& model)
{
    int scored = 0;
    double coordSum = 0.0;
    for (int y = 0; y < r.trust.rows; ++y)
        for (int x = 0; x < r.trust.cols; ++x)
            if (r.trust(y, x) != 0) {
                ++scored;
                const cv::Vec3f& p = inpainted(y, x);
                coordSum += double(p[0]) + double(p[1]) + double(p[2]);
            }
    nlohmann::json report = {{"fingerprint", {{"rows", r.trust.rows}, {"cols", r.trust.cols}, {"scored_cells", scored}, {"coord_sum", coordSum}}},
            {"filled_cells", r.filled},
            {"trusted", r.trusted},
            {"check", r.check},
            {"do_not_read", r.doNotRead},
            {"alignment", r.alignment},
            {"thresholds", {model.trustBelow, model.blockAbove}},
            {"prediction", prediction},
            {"target", "polish fill off by > 4 vx"},
            {"engine", "C++ port of inpaint_second_opinion.py (vc_inpaint_trust)"}};
    if (r.driftChecked >= 0)
        report["drift"] = {{"threshold", r.driftThreshold},
                           {"checked_cells", r.driftChecked},
                           {"drifted_cells", r.drifted},
                           {"trusted_to_check", r.driftTrustedToCheck},
                           {"check_to_do_not_read", r.driftCheckToDoNotRead},
                           // regular score only, no drift measurement (missing / disconnected signal, failed or unchecked holes)
                           {"not_measured_cells", r.driftNotMeasured},
                           {"not_checked_cells", r.driftNotChecked},
                           {"unmeasured_trusted", r.driftUnmeasuredByClass[1]},
                           {"unmeasured_check", r.driftUnmeasuredByClass[2]},
                           {"unmeasured_do_not_read", r.driftUnmeasuredByClass[3]}};
    return report;
}

struct ZarrSampler::Impl {
    vcr::zarr::OpenedArray level;
};

ZarrSampler::ZarrSampler(const std::string& location, std::size_t memoryCacheBytes)
    : _impl(std::make_unique<Impl>()), _location(location)
{
    vcr::zarr::OpenOptions options;
    options.access = vcr::zarr::resolveAccess(location);
    options.memoryCache = std::make_shared<vcr::MemoryCache>(memoryCacheBytes);
    _impl->level = vcr::zarr::openPyramidLevel(location, 0, options);
    if (!_impl->level.array || _impl->level.array->ndim() != 3) throw std::invalid_argument("second opinion: " + location + " is not a 3D array");
}

ZarrSampler::~ZarrSampler() = default;

void ZarrSampler::sample(const std::vector<cv::Vec3d>& xyz, std::vector<float>& out)
{
    std::vector<double> zyx(xyz.size() * 3);
    for (size_t i = 0; i < xyz.size(); ++i) {
        zyx[3 * i] = xyz[i][2];
        zyx[3 * i + 1] = xyz[i][1];
        zyx[3 * i + 2] = xyz[i][0];
    }
    out.resize(xyz.size());
    if (!xyz.empty()) _impl->level.array->sample_linear(zyx.data(), xyz.size(), _impl->level.meta.type, false, out.data());
}

namespace detail {

cv::Mat_<double> upsampleCubic(const cv::Mat_<double>& a, int f)
{
    Field A(a.rows, a.cols, 1);
    for (int y = 0; y < a.rows; ++y) for (int x = 0; x < a.cols; ++x) A(y, x) = a(y, x);
    const Field o = upsampleGrid(A, f);
    cv::Mat_<double> out(o.H, o.W);
    for (int y = 0; y < o.H; ++y) for (int x = 0; x < o.W; ++x) out(y, x) = o(y, x);
    return out;
}

std::vector<double> sgm(const std::vector<double>& D, int H, int W, int L, int s, double lam)
{
    std::vector<double> S(D.size(), 0.0), tmp;
    const int dirs[8][2] = {{0, 1}, {0, -1}, {1, 0}, {-1, 0}, {1, 1}, {-1, 1}, {1, -1}, {-1, -1}};
    for (const auto& d : dirs) {
        aggDir(D, tmp, H, W, L, d[0], d[1], s, lam);
        for (size_t i = 0; i < S.size(); ++i) S[i] += tmp[i];
    }
    return S;
}

cv::Mat_<double> distanceToTraced(const cv::Mat_<uint8_t>& traced)
{
    const int H = traced.rows, W = traced.cols;
    const double INF = 1e20;
    cv::Mat_<double> g(H, W);
    std::vector<double> f, d;
    for (int x = 0; x < W; ++x) {
        f.assign(H, 0.0);
        for (int y = 0; y < H; ++y) f[y] = traced(y, x) ? 0.0 : INF;
        edt1d(f, d);
        for (int y = 0; y < H; ++y) g(y, x) = d[y];
    }
    cv::Mat_<double> out(H, W);
    for (int y = 0; y < H; ++y) {
        f.assign(g[y], g[y] + W);
        edt1d(f, d);
        for (int x = 0; x < W; ++x) out(y, x) = std::sqrt(d[x]);
    }
    return out;
}

} // namespace detail

} // namespace vc::core::util::second_opinion
