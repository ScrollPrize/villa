// The case's negative contrast features give an in-scan measurement of
// one-sided blur. The bispectrum removes registration of the feature itself.
// Only the geometry of the projection rays changes in the reconstruction.
#include "motion_model.hpp"

#include <algorithm>
#include <complex>
#include <numeric>

#include <Eigen/Dense>
#include "cpu/fftw_plan.hpp"
#include "common/interp_core.hpp"

namespace vc_tomography::motion {
namespace {
constexpr int pixels = side * side;
constexpr int modes = 12;   // cosine and sine of the odd harmonics 3 .. 13
using Wave = Eigen::Matrix<double, modes, 1>;
using Complex = std::complex<double>;
using Matrix = Eigen::MatrixXd;
using Vector = Eigen::VectorXd;

int signed_bin(int i) { return i < side / 2 ? i : i - side; }
int index(int x, int y) { return ((y + side) % side) * side + (x + side) % side; }

// For k1 + k2 + k3 = 0 a translation changes the three phases by a
// total of zero. Enumerate the unordered triples once. Each row of A is
// the response of the sum of their phases to an angular shift harmonic.
struct Triples {
    std::vector<std::array<int, 3>> indices;
    Matrix A, products;
    double window[pixels], mass = 0;
    Triples() {
        std::vector<Wave> phase(pixels);
        std::vector<int> keys;
        bool keep[pixels]{};
        auto taper = [](int x) {
            return .5 - .5 * std::cos(M_PI * std::min(1., 6. * std::min(x, side - 1 - x) / side));
        };
        for (int i = 0; i < pixels; ++i) {
            mass += (window[i] = taper(i % side) * taper(i / side));
            const int x = signed_bin(i % side), y = signed_bin(i / side);
            const double r = std::hypot(x, y) / side, a = std::atan2(y, x);
            if (r < .055 || r >= .245) continue;
            keys.push_back(i);
            keep[i] = true;
            for (int m = 0; m < modes; m += 2) {
                phase[i][m] = 2 * M_PI * r * std::cos((m + 3) * a);
                phase[i][m + 1] = 2 * M_PI * r * std::sin((m + 3) * a);
            }
        }
        for (int a : keys) {
            const int x = signed_bin(a % side), y = signed_bin(a / side);
            for (int b : keys) {
                if (b < a) continue;
                const int u = signed_bin(b % side), v = signed_bin(b / side);
                if (x * v == y * u) continue;
                const int c = index(-x - u, -y - v);   // r < 1/4, no wrap
                if (b <= c && keep[c]) indices.push_back({a, b, c});
            }
        }
        A.resize(modes, indices.size());
        products.resize(modes * (modes + 1) / 2, indices.size());
        for (int j = 0; j < int(indices.size()); ++j) {
            const auto [a, b, c] = indices[j];
            const Wave w = phase[a] + phase[b] + phase[c];
            A.col(j) = w;
            int k = 0;
            for (int l = 0; l < modes; ++l)
                for (int i = 0; i <= l; ++i) products(k++, j) = w[i] * w[l];
        }
    }
};

const Triples& triples() {
    static const Triples table;
    return table;
}

// The share follows the same column weights as the fan. The two
// polynomial terms are pinned at the main axis and continuous at the seam.
double share(const Plane& p, int col) {
    const auto& h = p.pair;
    return std::clamp((p.bp.fan[col] / h.fan_per_column + .5 * (h.cols - 1) - col + h.shift) / h.shift, 0., 1.);
}
void detector(const Plane& p, double u, double ta, Terms& out) {
    const auto& h = p.pair;
    const double mid = .5 * (h.cols - 1 + h.shift);
    auto value = [&](double x, int k) {
        const double t = 2 * x / h.cols - 1;
        return k == Cubic ? t * t * t : t * t;
    };
    for (int k : {Cubic, Quadratic}) {
        out[k] = value(p.bp.rot_center - h.shift, k) + ta * (value(mid, k) - value(mid - h.shift, k) - value(u, k))
                 - (1 - ta) * value(u - h.shift, k);
    }
    out[Axis] = 1;
    out[Scale] = ta * (u - mid) * 2 / h.cols;
    out[Relative] = ta;
}

// Project the derivative of each geometric parameter onto the measured
// odd angular harmonics. Remove the two unobservable translations with
// the *same* nonuniform angular weights as the fit.
Matrix response(const Plane& p, const Site& site, int terms) {
    const double x = site.x + side / 2 - p.bp.center, y = site.y + side / 2 - p.bp.center;
    const int n = p.bp.n_fan;
    Matrix sum = Matrix::Zero(modes + 2, terms + 2);
    double mass = 0;
    // Quadrature for smooth harmonics only. The FBP always uses every view.
    for (int j = p.first_sample, sample = 0; j < p.count; j += p.pair.sample_step(), ++sample) {
        const double phi = p.angles[j];
        const double u = x * std::cos(phi) + y * std::sin(phi) + p.bp.rot_center;
        if (!(u >= 0 && u < n)) continue;
        const int i = std::min(int(std::nearbyint(u)), n - 1);
        const double w = p.weights[std::size_t(sample) * n + i];
        if (w <= 0) continue;
        const Harmonics h(phi - p.bp.fan[i]);
        const double ta = share(p, i), row = p.rows[j];
        const double v = (y * h.c[1] - x * h.s[1]) * p.pair.step();
        Terms d{};
        detector(p, x * h.c[1] + y * h.s[1] + p.bp.rot_center, ta, d);
        d[Spin] = ta * v;
        d[Shutter] = row * v;
        d[Roll] = row;
        for (int m = 1; m <= 4; ++m) {
            for (int l = 0; l < 2; ++l) {
                const double e = l ? h.s[m] : h.c[m];
                d[Harmonics::rotation(m) + l] = e * v;
                d[Harmonics::shift(m) + l] = e * ta;
                d[Twist + 2 * (m - 1) + l] = e * ta * v;
                if (m > 1) d[Common + 2 * (m - 2) + l] = e;
            }
        }
        Eigen::Matrix<double, modes + 2, 1> k;
        k[0] = h.c[1];
        k[1] = h.s[1];
        for (int l = 2; l < modes + 2; l += 2) {
            k[l] = h.c[2] * k[l - 2] - h.s[2] * k[l - 1];
            k[l + 1] = h.s[2] * k[l - 2] + h.c[2] * k[l - 1];
        }
        sum.leftCols<2>().noalias() += w * k * k.head<2>().transpose();
        sum.rightCols(terms).noalias() += w * k * Eigen::Map<const Vector>(d.data(), terms).transpose();
        mass += w;
    }
    const Eigen::Matrix2d tilt = sum.topLeftCorner<2, 2>();
    if (!(tilt.determinant() > 0 && mass > 0)) return {};
    return (2 / mass) * (sum.bottomRightCorner(modes, terms) -
        sum.bottomLeftCorner<modes, 2>() * tilt.inverse() * sum.topRightCorner(2, terms));
}

struct Equations {
    Matrix lhs;
    Vector rhs;
};
// Per-site curvature and gradient of -Re(F1 F2 F3). Batch the sums so the
// same frequency table serves many patches without storing their bispectra.
void equations(const Plane& p, const Site* sites, const float* patches, int count, int terms,
               fftw_plan plan, Equations* eq) {
    const auto& t = triples();
    Matrix re(t.indices.size(), count), im(t.indices.size(), count);
    std::vector<Complex> f(pixels);
    for (int k = 0; k < count; ++k) {
        const auto* data = patches + k * pixels;
        const double average = std::inner_product(t.window, t.window + pixels, data, 0.) / t.mass;
        for (int i = 0; i < pixels; ++i) f[i] = (average - data[i]) * t.window[i];
        auto* buf = reinterpret_cast<fftw_complex*>(f.data());
        fftw_execute_dft(plan, buf, buf);
        int j = 0;
        for (const auto& [a, b, c] : t.indices) {
            const auto v = f[a] * f[b] * f[c];
            re(j, k) = v.real();
            im(j++, k) = v.imag();
        }
    }
    const Matrix h = t.products * re, g = -t.A * im;
    for (int k = 0; k < count; ++k) {
        if (sites[k].test) continue;
        const double m = re.col(k).sum();
        // Weak or signed third moments cannot normalise the normal equations.
        if (!(m > 3 * std::hypot(re.col(k).norm(), im.col(k).norm()))) continue;
        Eigen::Matrix<double, modes, modes> H;
        int j = 0;
        for (int a = 0; a < modes; ++a)
            for (int b = 0; b <= a; ++b) H(a, b) = H(b, a) = h(j++, k);
        const Matrix R = response(p, sites[k], terms);
        if (!R.size()) continue;
        eq[k].lhs = R.transpose() * H * R / m;
        eq[k].rhs = R.transpose() * g.col(k) / m;
    }
}
}  // namespace

std::vector<Site> select(const float* preview, int stride, int grid) {
    // Sample every eighth detector pixel. Concentrated negative contrast
    // in a bright medium gives a positive third moment of mean - value.
    // Both tests are invariant to gain, including the output unit scale.
    const int n = grid / stride, b = side / stride;
    struct Candidate { double skew; int x, y; };
    std::vector<Candidate> candidates;
    const double centre = (grid - 1) * .5;
    for (int y = 0; y + side <= grid; y += side) {
        for (int x = 0; x + side <= grid; x += side) {
            if (std::hypot(std::abs(x + side / 2 - centre) + side / 2, std::abs(y + side / 2 - centre) + side / 2) >= centre) continue;
            double a = 0, a2 = 0, a3 = 0;
            for (int j = 0; j < b; ++j)
                for (int i = 0; i < b; ++i) {
                    const double t = preview[(y / stride + j) * n + x / stride + i];
                    a += t;
                    a2 += t * t;
                    a3 += t * t * t;
                }
            a /= b * b;
            const double var = a2 / (b * b) - a * a;
            if (!(a > 0 && var > 0 && a * a > var)) continue;
            const double skew = (a * (a * a + 3 * var) - a3 / (b * b)) / (var * std::sqrt(var));
            if (skew > 3 * std::sqrt(6.) / b) candidates.push_back({skew, x, y});
        }
    }
    std::stable_sort(candidates.begin(), candidates.end(), [](auto a, auto b) { return a.skew > b.skew; });
    // Bound the calibration work independently of the requested output ROI.
    std::vector<Site> sites;
    for (std::size_t i = 0; i < std::min<std::size_t>(640, candidates.size()); ++i)
        sites.push_back({candidates[i].x, candidates[i].y, i % 4 == 0});
    return sites;
}

Fit fit(const Plane& p, const std::vector<Site>& sites, const float* patches, const Fit& previous) {
    const int terms = previous.valid ? Count : Common;
    if (int(sites.size()) < terms) return {};
    const auto plan = make_fftw_plan([] {
        return fftw_plan_dft_2d(side, side, nullptr, nullptr, FFTW_FORWARD, FFTW_ESTIMATE | FFTW_UNALIGNED);
    });
    std::vector<Equations> equations_of(sites.size());
    constexpr int batch = 16;
#pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < int(sites.size()); i += batch)
        equations(p, sites.data() + i, patches + i * pixels, std::min(batch, int(sites.size()) - i), terms, plan, equations_of.data() + i);
    Matrix lhs = Matrix::Zero(terms, terms);
    Vector rhs = Vector::Zero(terms);
    int used = 0;
    for (const auto& e : equations_of) {
        if (!e.lhs.size()) continue;
        lhs += e.lhs;
        rhs += e.rhs;
        ++used;
    }
    if (used < terms || !lhs.allFinite() || !rhs.allFinite()) return {};
    // Ignore unobservable modes. In particular a common translation cannot
    // be constrained from the asymmetry of a population of patches.
    const Eigen::SelfAdjointEigenSolver<Matrix> eig(lhs);
    if (eig.info() != Eigen::Success) return {};
    const auto& d = eig.eigenvalues();
    const double threshold = d.maxCoeff() * (previous.valid ? 1.e-5 : 1.e-7);
    if (threshold <= 0 || d.minCoeff() < -threshold) return {};
    const Vector inv = d.unaryExpr([=](double v) { return v > threshold ? 1 / v : 0; });
    const Vector delta = eig.eigenvectors() * inv.asDiagonal() * eig.eigenvectors().transpose() * rhs;
    if (!delta.allFinite()) return {};
    Fit result = previous;
    for (int i = 0; i < terms; ++i) result.v[i] += delta[i];
    result.valid = true;
    return result;
}

Geometry geometry(const Plane& p, const Fit& fit) {
    Geometry g;
    if (!fit.valid) return g;
    g.columns.reserve(p.bp.n_fan);
    g.views.reserve(p.count);
    for (int i = 0; i < p.bp.n_fan; ++i) {
        const double ta = share(p, i);
        Terms d{};
        detector(p, i, ta, d);
        const double offset = std::inner_product(d.begin(), d.begin() + Spin, fit.v.begin(), 0.);
        g.columns.push_back({float(offset), float(ta)});
    }
    // The shift is affine in the HA/TA share for a given depth. Bound
    // its magnitude at both endpoints and at zero and full depth. The
    // linear interpolant bounds the convex maximum over the views.
    const double r = .5 * p.pair.grid;
    double on_axis[2]{}, at_depth[2]{};
    for (int i = 0; i < p.count; ++i) {
        const auto v = Harmonics(p.angles[i]).view(fit.v, p.rows[i], p.pair.step());
        g.views.push_back(v);
        for (int t = 0; t < 2; ++t) {
            const double u = std::abs(v.shift + t * double(v.ta_shift));
            on_axis[t] = std::max(on_axis[t], u);
            at_depth[t] = std::max(at_depth[t], u + r * std::abs(v.angle + t * double(v.ta_angle)));
        }
    }
    // A ray at radial coordinate x only crosses a half chord of
    // sqrt(r^2 - x^2). Include rounding to the nearest detector column.
    // Stay within one cycle at the highest fitted frequency.
    for (int i = 0; i < p.bp.n_fan; ++i) {
        const auto col = g.columns[i];
        const double x = std::max(0., std::abs(i - double(p.bp.rot_center)) - .5);
        const double fraction = std::sqrt(std::max(0., 1 - x * x / (r * r)));
        const double ha = std::lerp(on_axis[0], at_depth[0], fraction);
        const double ta = std::lerp(on_axis[1], at_depth[1], fraction);
        if (!(std::abs(col.shift) + std::lerp(ha, ta, double(col.share)) < 1 / .245)) return {};
    }
    return g;
}

// Independent spatial check. Correlate local contrast with its square.
// One-sided halos leave an odd component around the origin. Compare it
// with the even part over the first six pixels, excluding the patch edge.
double asymmetry(const float* patch) {
    thread_local const auto forward = make_fftw_plan([] {
        return fftw_plan_dft_2d(side, side, nullptr, nullptr, FFTW_FORWARD, FFTW_ESTIMATE | FFTW_UNALIGNED);
    });
    thread_local const auto inverse = make_fftw_plan([] {
        return fftw_plan_dft_2d(side, side, nullptr, nullptr, FFTW_BACKWARD, FFTW_ESTIMATE | FFTW_UNALIGNED);
    });
    static const auto band = [] {
        std::array<double, pixels> weights;
        for (int i = 0; i < pixels; ++i) {
            const double r = std::hypot(signed_bin(i / side), signed_bin(i % side)) * M_PI / side;
            weights[i] = (1 - std::exp(-8 * r * r)) * std::exp(-2 * .45 * .45 * r * r);
        }
        return weights;
    }();
    std::vector<Complex> f(patch, patch + pixels), g(pixels);
    auto transform = [](std::vector<Complex>& a, fftw_plan plan) {
        auto* data = reinterpret_cast<fftw_complex*>(a.data());
        fftw_execute_dft(plan, data, data);
    };
    transform(f, forward);
    for (int i = 0; i < pixels; ++i) g[i] = (f[i] *= band[i]);
    transform(g, inverse);
    for (int i = 0; i < pixels; ++i) {
        const int x = i % side, y = i / side;
        g[i] = x >= 8 && y >= 8 && x < side - 8 && y < side - 8 ? std::norm(g[i]) : 0.;
    }
    transform(g, forward);
    for (int i = 0; i < pixels; ++i) f[i] *= std::conj(g[i]);
    transform(f, inverse);
    double odd = 0, even = 0;
    for (int y = -6; y <= 6; ++y) {
        for (int x = -6; x <= 6; ++x) {
            if (x * x + y * y > 36) continue;
            const double a = f[index(x, y)].real(), b = f[index(-x, -y)].real();
            odd += (a - b) * (a - b);
            even += (a + b) * (a + b);
        }
    }
    return even > 0 ? odd / even : 0;
}

bool improves(const std::vector<double>& before, const std::vector<double>& after) {
    double sum = 0, squares = 0;
    const auto n = before.size();
    if (n < 2 || after.size() != n) return false;
    for (std::size_t i = 0; i < n; ++i) {
        const double gain = before[i] - after[i];
        sum += gain;
        squares += gain * gain;
    }
    // Reject an improvement driven by a few sites. A two-standard-error
    // guard, not a significance claim (the patches share projections).
    return sum > 0 && sum * sum * (n - 1) > 4 * (n * squares - sum * sum);
}
}  // namespace vc_tomography::motion
