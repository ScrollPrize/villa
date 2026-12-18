#include "core/gaussian_gram.hpp"
#include "common/gaussian_gram.hpp"
#include "common/projector_fourier_plan.hpp"
#include "common/projector_plan.hpp"
#include "cpu/each.hpp"
#include <Eigen/Eigenvalues>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <numbers>

namespace vc_tomography::projection::kernel::gauss::gram {
namespace cpu {
template <class F>
void run(F f, std::size_t n) { vc_tomography::cpu::each(n, f); }
}  // namespace cpu

namespace {
using detail::Array;
using Eigen::MatrixXd;
using Eigen::VectorXd;
using spectral::Complex;
using Axial = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
constexpr double pi = std::numbers::pi;
constexpr int angles = 32;
constexpr double offsets = 16; // lateral lag bins per lattice step

// The Fourier transform of the overlap of two projected Gaussians is
// their cross power. Group the depth outer products by direction and
// by transverse difference within a detector gate. Use the real, symmetric part of
// the cross terms in the square of the averaged line integral.
struct Profiles {
    int depth;
    std::map<int, MatrixXd> terms[angles];
    double separation[angles]{};

    void record(int a, double lag, double weight, const VectorXd& u, const VectorXd& v) {
        const double x = std::abs(lag) * offsets;
        if (!(x < INT_MAX - 1)) throw Error("Gaussian Gram filter: invalid subray separation");
        const int k = int(x);
        for (int j = 0; j < 2; ++j) {
            const double scale = weight * (j ? x - k : 1 - (x - k));
            if (!scale) continue;
            auto& m = terms[a][k + j];
            if (!m.size()) m = MatrixXd::Zero(depth, depth);
            m.noalias() += scale * u * v.transpose();
        }
    }

    MatrixXd power(int a, double radius) const {
        MatrixXd sum = MatrixXd::Zero(depth, depth);
        for (const auto& [k, m] : terms[a]) sum += std::cos(2 * pi * radius * k / offsets) * m;
        return .5 * std::max(1., radius * separation[a]) * (sum + sum.transpose());
    }

    // A polar density proportional to 1/r assumes neighboring views
    // overlap in Fourier space. A single isolated view still has a
    // nonzero normal response proportional to its chord length. For N
    // identical rows spanning angle da, the crossover is r L da/N = 1.
    // Use the squared contribution of each depth profile to estimate
    // the effective spacing for unequal weights and partial coverage.
    void finish() {
        for (int a = 0; a < angles; ++a) {
            const double total = power(a, 0).squaredNorm();
            separation[a] = total > 0 ? separation[a] * (pi / angles) / total : 0.;
        }
    }
};

double chord(double x, double y, int w, int h, double angle) {
    const double dx = -std::sin(angle), dy = std::cos(angle);
    auto distance = [](double p, int n, double v) {
        if (v == 0) return std::numeric_limits<double>::infinity();
        return v > 0 ? (n - .5 - p) / v : (-.5 - p) / v;
    };
    return std::min(distance(x, w, dx), distance(y, h, dy)) +
           std::min(distance(x, w, -dx), distance(y, h, -dy));
}

// Evaluate the axial synthesis used in the outer solver. The
// sampled operator interpolates volume planes with a tent. A continuous
// plan interpolates Gaussian peaks with the axial Gaussian itself.
void height(VectorXd& v, const Axial& q, double z, bool continuous, double width) {
    v.setZero();
    const double radius = continuous ? 6 * width : 1;
    if (!(z > -radius && z < q.rows() - 1 + radius)) return;
    const int lo = int(std::ceil(std::max(0., z - radius)));
    const int hi = int(std::floor(std::min(double(q.rows() - 1), z + radius)));
    for (int k = lo; k <= hi; ++k) {
        const double t = z - k;
        const double w = continuous ? std::exp(-.5 * t * t / (width * width)) : 1 - std::abs(t);
        v.noalias() += w * q.row(k).transpose();
    }
}

Profiles collect(const JointScan& scan, const Axial& q, int pitch, double width, bool continuous,
                 double center_x, double center_y) {
    const auto& plan = scan.plan;
    const auto& g = plan.grid();
    const int bin = plan.xy_bin();
    const double unit = continuous ? pitch : bin;  // original voxel steps per transverse plan step
    const auto device = plan.device();
    auto rays = GaussianAccess::detector(plan);
    const auto nrows = plan.pixels() / rays.cols;
    const int along = rays.along, across = rays.across;
    const auto chunk = std::min(nrows, std::size_t(std::max(1, 131072 / along)));
    Array<Beam> sample(device);
    sample.ensure(chunk * along);
    std::vector<Beam> host(chunk * along);
    std::vector<VectorXd> z(along, VectorXd(q.cols()));
    Profiles result{int(q.cols()), {}};
    for (std::size_t first = 0; first < nrows; first += chunk) {
        const auto n = std::min(nrows - first, chunk);
        Survey survey{rays, center_x, center_y, bin * g.spacing[0], bin * g.spacing[1], g.spacing[2], sample.data()};
        survey.rays.rows += first * along;
        VC_TOMOGRAPHY_ON(device, run, survey, n * along);
        sample.get(host.data(), n * along);
        for (std::size_t row = 0; row < n; ++row) {
            const Beam* b = host.data() + row * along;
            double column = 0;
            bool valid = true;
            for (int s = 0; s < along; ++s) {
                valid &= std::isfinite(b[s].step) && b[s].step != 0 &&
                         std::isfinite(b[s].angle) && std::isfinite(b[s].z);
                column += b[s].column;
            }
            column /= along;
            if (!valid || !(column >= -.5 && column < rays.cols - .5)) continue;
            const auto j = (first + row) * rays.cols + std::size_t(column + .5);
            const float weight = effective_weight(scan, j);
            if (!weight) continue;
            if (weight < 0) throw Error("projector: invalid measurement weight");
            const auto& mid = b[along / 2];
            const double index = mid.angle * angles / pi;
            const int a = (int(std::floor(index + .5)) + angles) % angles;
            const double ds = g.length_unit * mid.length / unit;
            const double step = mid.step * unit;
            const double scale = weight * (angles / pi) * pitch * ds * ds /
                                 (std::abs(step) * double(along * across) * (along * across));
            if (!(scale > 0 && std::isfinite(scale))) throw Error("Gaussian Gram filter: invalid transverse beam");
            for (int s = 0; s < along; ++s) height(z[s], q, b[s].z, continuous, width);
            for (int s = 0; s < along; ++s) for (int t = 0; t <= s; ++t) {
                const double w = s == t ? scale : 2 * scale;
                // Difference of two equally spaced subcolumn samples.
                for (int c = 1 - across; c < across; ++c) {
                    const double lag = (b[s].column - b[t].column + double(c) / across) * step / pitch;
                    result.record(a, lag, w * (across - std::abs(c)), z[s], z[t]);
                }
            }
            for (int s = 1; s < along; ++s) z[0] += z[s];
            const double energy = scale * across * across * z[0].squaredNorm();
            const double length = chord(center_x, center_y, g.shape[2] / bin, g.shape[1] / bin, mid.angle);
            result.separation[a] += energy * energy * length * (unit / pitch);
        }
    }
    result.finish();
    return result;
}

// A normalized sampled Gaussian train has one unit of power shared by
// the shifted copies of each lattice frequency. For a unit-pitch voxel
// plan the orthogonal basis spans the voxel grid and there is no alias.
double power_fraction(double x, double width, int pitch, bool continuous) {
    if (!continuous && std::abs(x) > .5 * pitch) return 0;
    const double edge = !continuous && std::abs(x) == .5 * pitch ? .5 : 1.;
    if (!continuous && pitch == 1) return edge;
    const double c = -4 * pi * pi * width * width;
    double sum = 0;
    const double k = x - std::nearbyint(x);
    for (int i = -3; i <= 3; ++i) sum += std::exp(c * (k + i) * (k + i));
    return edge * std::exp(c * x * x) / sum;
}

// Polar-to-Cartesian Jacobian is 1/r. Factor out the central singularity
// before table interpolation. At DC use the average across all directions.
MatrixXd symbol(const Profiles& p, double x, double y, double width, int pitch, int bin,
                bool continuous, bool fourier) {
    const double base = std::hypot(x, y);
    MatrixXd h = MatrixXd::Zero(p.depth, p.depth);
    if (base == 0) {
        for (int a = 0; a < angles; ++a) h += p.power(a, 0) / angles;
        return h;
    }
    const int copies = pitch == 1 && !continuous ? 1 : 2;
    for (int j = -copies; j <= copies; ++j) for (int i = -copies; i <= copies; ++i) {
        const double u = x + i, v = y + j;
        const double weight = power_fraction(u, width, pitch, continuous) * power_fraction(v, width, pitch, continuous);
        if (weight < 1.e-10) continue;
        const double r = std::hypot(u, v), angle = std::atan2(v, u) * angles / pi;
        const int k = int(std::floor(angle));
        const int a = (k + angles) % angles;
        const double f = angle - k;
        double scale = weight * base / r;
        if (!continuous) {
            // Mean squared response of linear interpolation over pixel
            // phase, on the radial line or the minor Joseph direction.
            const double t = pi * bin * (fourier ? r : std::min(std::abs(u), std::abs(v))) / pitch;
            scale *= 1 - (2. / 3) * std::sin(t) * std::sin(t);
            if (bin > 1) {
                for (double nu : {u, v}) {
                    const double phase = pi * nu / pitch;
                    const double amp = phase == 0 ? 1 : std::sin(bin * phase) / (bin * std::sin(phase));
                    scale *= amp * amp;
                }
            }
        }
        h += scale * ((1 - f) * p.power(a, r) + f * p.power((a + 1) % angles, r));
    }
    return h;
}

struct Bank {
    std::vector<float> knots, matrices;
    int rank = 0;
};

// Pull off the most energetic depth matrices. The number of spatial
// filters is usually small compared with the number of layer pairs.
// Rank selection changes the conditioner, never the data residual.
Bank compress(Axial& table, int depth, int rank) {
    Bank result;
    const int elements = depth * depth;
    VectorXd norm = table.rowwise().squaredNorm();
    const double energy = norm.sum();
    for (; result.rank < rank && norm.sum() > 1.e-14 * energy; ++result.rank) {
        Eigen::Index index;
        norm.maxCoeff(&index);
        VectorXd axis = table.row(index).transpose().normalized();
        // Apply the two factors directly to avoid forming a dense Gram matrix.
        for (int i = 0; i < 5; ++i) {
            VectorXd weights = table * axis;
            axis = (table.transpose() * weights).normalized();
        }
        const VectorXd weights = table * axis;
        for (int j = 0; j < elements; ++j) result.matrices.push_back(float(axis[j]));
        for (int k = 0; k < nodes; ++k) result.knots.push_back(float(weights[k]));
        table.noalias() -= weights * axis.transpose();
        norm = table.rowwise().squaredNorm();
    }
    // Every uncompressed polynomial has eigenvalues >= 1. A sufficient
    // positive floor after truncation follows from the residual Frobenius
    // norm. Only inspect the actual spectrum where that bound is loose.
    result.knots.resize((result.rank + 1) * nodes);
    vc_tomography::cpu::each(nodes, [&](std::size_t k) {
        // For extreme polynomial orders also allow for rounding of the
        // single-precision factors, even if the double residual is small.
        const double rounding = 8 * std::numeric_limits<float>::epsilon() * depth *
                                std::abs(result.knots[k]);
        if (norm[k] < .25 && rounding < .25) return;
        MatrixXd h = MatrixXd::Zero(depth, depth);
        for (int i = 0; i < result.rank; ++i) {
            const float* m = result.matrices.data() + i * elements;
            h += result.knots[i * nodes + k] * Eigen::Map<const Eigen::MatrixXf>(m, depth, depth).cast<double>();
        }
        Eigen::SelfAdjointEigenSolver<MatrixXd> eig(h, Eigen::EigenvaluesOnly);
        const double floor = std::max(1., rounding);
        result.knots[result.rank * nodes + k] = eig.info() == Eigen::Success
            ? float(std::max(0., floor - eig.eigenvalues()[0]))
            : float(floor + h.norm());
    });
    return result;
}

struct Scale {
    double ax, ay, limit;
};

Bank build(std::span<const JointScan> scans, const Axial& axial, int pitch, double width, bool continuous,
           const GramOptions& gram, double ridge, Scale s, double dx, double dy) {
    const int depth = int(axial.cols());
    Axial table = Axial::Zero(nodes, depth * depth);
    for (const auto& scan : scans) {
        const auto& plan = scan.plan;
        const auto& shape = plan.grid().shape;
        const int bin = plan.xy_bin();
        const double step = continuous ? 1. : double(pitch) / bin;
        const auto p = collect(scan, axial, pitch, width, continuous,
                               .5 * (shape[2] / bin - 1) + dx * step, .5 * (shape[1] / bin - 1) + dy * step);
        vc_tomography::cpu::each(nodes, [&](std::size_t k) {
            const double x = double(k % columns) / side, y = double(k / columns) / side - .5;
            Eigen::Map<MatrixXd> m(table.row(k).data(), depth, depth);
            m += symbol(p, x, y, width, pitch, bin, continuous, plan.uses_fourier());
        });
    }
    // Respect both Hermitian boundaries of the half-spectrum. The signs
    // of the observed rays were never interchanged during collection.
    for (int i : {0, columns - 1}) for (int j = 0; j < side / 2; ++j)
        table.row(i + (side - j) * columns) = table.row(i + j * columns);
    table.bottomRows(columns) = table.topRows(columns);
    if (!table.allFinite()) throw Error("Gaussian Gram filter: non-finite response");

    // For a locally parallel scan the normal operator is diagonal in
    // transverse frequency, with one symmetric depth matrix per bin.
    // Fold m preconditioned Richardson steps into one polynomial of
    // that matrix, then apply the resulting preconditioner once per CGLS
    // iteration. The detector residual and line search stay on the original
    // plans, even if the local translation approximation is poor.
    Axial values(nodes, depth);
    const double longest = std::max(s.ax, s.ay);
    vc_tomography::cpu::each(nodes, [&](std::size_t k) {
        const double x = double(k % columns) / side, y = double(k / columns) / side - .5;
        const double r = std::hypot(x, y, 1. / longest);
        const double gain = std::min(s.limit, std::hypot(s.ax * x, s.ay * y, 1.));
        Eigen::Map<MatrixXd> h(table.row(k).data(), depth, depth);
        h.diagonal().array() += ridge * r;
        Eigen::SelfAdjointEigenSolver<MatrixXd> eig(h);
        if (eig.info() != Eigen::Success) { values.row(k).setConstant(NAN); return; }
        values.row(k) = eig.eigenvalues().transpose().cwiseMax(0.) * (gain / r);
        h = eig.eigenvectors();
    });
    if (!values.allFinite()) throw Error("Gaussian Gram filter: invalid spectrum");
    const double peak = values.maxCoeff();
    vc_tomography::cpu::each(nodes, [&](std::size_t k) {
        Eigen::Map<MatrixXd> u(table.row(k).data(), depth, depth);
        for (int i = 0; i < depth; ++i) {
            const double t = peak ? values(k, i) / peak : 0.;
            values(k, i) = t >= 1 ? 1. : (t <= 0 ? gram.steps : -std::expm1(gram.steps * std::log1p(-t)) / t);
        }
        MatrixXd h = u * values.row(k).asDiagonal() * u.transpose();
        u = .5 * (h + h.transpose());
    });
    return compress(table, depth, std::min(gram.rank, depth * (depth + 1) / 2));
}

// Equal core intervals with a short overlap on each interior boundary.
// In the overlap the two windows are a sine/cosine pair. Thus the sum
// of squared windows is one, also at the edge of an uneven final tile.
struct Interval {
    int first, size;
    double offset;
    std::vector<float> window;

    Interval(int n, int count, int index) {
        const int lo = int(std::int64_t(index) * n / count);
        const int hi = int(std::int64_t(index + 1) * n / count);
        const int radius = count == 1 ? 0 : std::min(n / count / 2, std::max(1, n / count / 8));
        first = lo ? lo - radius : 0;
        size = (hi == n ? hi : hi + radius) - first;
        offset = .5 * (lo + double(hi) - n);
        window.assign(size, 1.f);
        for (int j = 0; j < 2 * radius; ++j) {
            const float gain = float(std::sin(pi * (j + .5) / (4 * radius)));
            if (lo) window[j] = gain;
            if (hi < n) window[size - 1 - j] = gain;
        }
    }
};

struct Tile {
    int width, height, rank;
    std::size_t first;
    Array<float> knots, matrices, window;
    Tile(Device device, const Interval& x, const Interval& y, int w, int h, const Bank& bank)
        : width(x.size), height(y.size), rank(bank.rank), first(std::size_t(y.first) * w + x.first),
          knots(device), matrices(device), window(device) {
        matrices.put(bank.matrices.data(), bank.matrices.size());
        knots.put(bank.knots.data(), bank.knots.size());
        if (width != w || height != h) {
            window.ensure(width + height);
            window.put_at(0, x.window.data(), width);
            window.put_at(width, y.window.data(), height);
        }
    }
};

class Filter final : public GradientFilter {
    Device device;
    int w, h, pw = 0, ph = 0, depth;
    std::size_t bins, stride;
    Scale scale;
    std::vector<Tile> tiles;
    Array<float> real, gains;
    Array<Complex> spectra;
    std::unique_ptr<spectral::Transforms> transform;

    void expand(Tile& tile) {
        Expand op{pw, ph, tile.rank, scale.ax, scale.ay, scale.limit, tile.knots.data(), gains.data()};
        VC_TOMOGRAPHY_ON(device, run, op, bins);
    }

  public:
    Filter(std::span<const JointScan> scans, const Grid& grid, int pitch, double width,
           bool continuous, const Axial& axial, const JointOptions& options)
        : device(scans.front().plan.device()), w(grid.shape[2]), h(grid.shape[1]), depth(grid.shape[0]),
          real(device), gains(device), spectra(device) {
        const double sx = std::abs(grid.spacing[0]), sy = std::abs(grid.spacing[1]);
        // Keep the same physical ramp across partitions.
        const double length = 2 * std::max(next_smooth_power(w) * sx, next_smooth_power(h) * sy);
        scale = {length / sx, length / sy, options.ramp_limit};
        const auto [ny, nx] = options.gram.tiles;
        if (ny > h || nx > w) throw Error("Gram tile count exceeds lattice dimensions");
        int rank = 0;
        for (int iy = 0; iy < ny; ++iy) {
            Interval y(h, ny, iy);
            for (int ix = 0; ix < nx; ++ix) {
                Interval x(w, nx, ix);
                const auto bank = build(scans, axial, pitch, width, continuous, options.gram, options.ridge,
                                        scale, x.offset, y.offset);
                tiles.emplace_back(device, x, y, w, h, bank);
                pw = std::max(pw, x.size);
                ph = std::max(ph, y.size);
                rank = std::max(rank, bank.rank);
            }
        }
        pw = next_smooth_power(pw);
        ph = next_smooth_power(ph);
        if (ph > INT_MAX / pw) throw Error("Gram filter transverse plane too large");
        bins = std::size_t(ph) * (pw / 2 + 1);
        stride = (bins + 15) / 16 * 16;
        if (options.log) options.log(calibration::fmt("Gram filter: %d inner steps, %d modes, %d layers, %dx%d tiles",
                                                      options.gram.steps, rank, depth, ny, nx));
        gains.ensure(bins * (rank + 1));
        if (tiles.size() == 1) expand(tiles.front());
        // Offset planes by whole cache lines so FFTW can use the same
        // plan and alignment even on odd grids. The last plane is scratch.
        real.ensure(std::size_t(pw) * ph);
        spectra.ensure(stride * (depth + 1));
#ifdef VC_TOMOGRAPHY_WITH_CUDA
        if (device == Device::CUDA) transform = spectral::cuda_fft(pw, ph, 1, real.data(), spectra.data());
        else
#endif
            transform = spectral::cpu_fft(pw, ph, 1, real.data(), spectra.data());
    }

    void apply(const float* in, float* out) override {
        const std::size_t plane = std::size_t(w) * h;
        if (tiles.size() > 1) VC_TOMOGRAPHY_ON(device, run, (elementwise::Fill{out, 0.f}), plane * depth);
        for (auto& tile : tiles) {
            if (tiles.size() > 1) expand(tile);
            const std::size_t count = std::size_t(tile.width) * tile.height;
            const float* window = tiles.size() > 1 ? tile.window.data() : nullptr;
            for (int z = 0; z < depth; ++z) {
                if (pw > tile.width || ph > tile.height) real.zero(std::size_t(pw) * ph);
                Embed pad{tile.width, w, pw, window, in + z * plane + tile.first, real.data(), false};
                VC_TOMOGRAPHY_ON(device, run, pad, count);
                transform->forward(real.data(), spectra.data() + z * stride);
            }
            auto* output = spectra.data() + depth * stride;
            for (int z = 0; z < depth; ++z) {
                Mix mix{z, depth, tile.rank, bins, stride, gains.data(), tile.matrices.data(), spectra.data(), output};
                VC_TOMOGRAPHY_ON(device, run, mix, bins);
                transform->inverse(output, real.data());
                Embed crop{tile.width, w, pw, window, real.data(), out + z * plane + tile.first, true};
                VC_TOMOGRAPHY_ON(device, run, crop, count);
            }
        }
    }
};
}  // namespace
}  // namespace vc_tomography::projection::kernel::gauss::gram

namespace vc_tomography::projection::kernel::gauss {
std::unique_ptr<GradientFilter> gram_filter(std::span<const JointScan> scans, const Grid& grid,
        int pitch, double width, bool continuous, std::span<const float> axial,
        const JointOptions& options) {
    const int depth = grid.shape[0];
    check_gram_depth(depth);
    gram::Axial q;
    if (axial.empty()) q = gram::Axial::Identity(depth, depth);
    else q = Eigen::Map<const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
                 axial.data(), axial.size() / depth, depth).cast<double>();
    return std::make_unique<gram::Filter>(scans, grid, pitch, width, continuous, q, options);
}
}  // namespace vc_tomography::projection::kernel::gauss
