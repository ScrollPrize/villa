#include "common/gaussian_core.hpp"
#include "core/gaussian_gram.hpp"
#include "core/projector_stack.hpp"
#include "cpu/each.hpp"
#include <Eigen/Cholesky>

namespace vc_tomography::projection {
namespace kernel::gauss {
namespace cpu {
static void run(LatticePass f, std::size_t n) { vc_tomography::cpu::each(n, f); }
}  // namespace cpu

namespace {
using detail::Array;

// Compact one-dimensional synthesis weights and their exact transpose.
// Store each row as a contiguous run so there is no index per tap.
struct Table {
    Array<Stencil> rows;
    Array<float> weights;
    explicit Table(Device dev) : rows(dev), weights(dev) {}
    void load(const std::vector<std::vector<float>>& values, const std::vector<int>& first) {
        std::vector<Stencil> spans;
        std::vector<float> taps;
        for (std::size_t i = 0; i < values.size(); ++i) {
            spans.push_back({taps.size(), first[i], int(values[i].size())});
            taps.insert(taps.end(), values[i].begin(), values[i].end());
        }
        rows.put(spans.data(), spans.size());
        weights.put(taps.data(), taps.size());
    }
};

class Axis {
  public:
    Axis(Device dev, int n, int pitch, double sigma, std::size_t stride, std::size_t lines, bool shared,
         std::vector<float>* axial, bool direct = false)
        : device(dev), fine(n), coarse(1 + (n-1)/pitch), stride(stride), lines(lines),
          up(dev), down(dev), peaks(dev), transpose_peaks(dev) {
        const double offset = .5 * (n-1 - (coarse-1)*pitch);
        if (axial) axial->resize(std::size_t(shared ? coarse : n) * coarse);
        std::vector<std::vector<float>> columns(coarse), rows(n);
        std::vector<int> first(coarse), start(n);
        std::vector<std::vector<float>> mixing(shared ? coarse : 0), transposed(mixing.size());
        std::vector<int> mix_first(mixing.size()), transpose_first(mixing.size());
        for (int i = 0; i < coarse; ++i) {
            // Remove the projection onto the preceding 16 overlapping
            // columns, then normalize. This triangular change of basis
            // preserves the Gaussian span and avoids a dense global QR.
            const int left = direct ? i : std::max(0, i-16), m = i-left+1;
            const int lo = int(std::max(0., std::ceil(offset + left*pitch - 6*sigma)));
            const int hi = int(std::min(double(n-1), std::floor(offset + i*pitch + 6*sigma)));
            Eigen::MatrixXd b(hi-lo+1, m);
            for (int j = 0; j < m; ++j) {
                const double center = offset + (j+left)*pitch;
                for (int k = lo; k <= hi; ++k) {
                    const double t = (k-center)/sigma;
                    b(k-lo,j) = std::abs(t) > 6 ? 0 : std::exp(-.5*t*t);
                }
            }
            Eigen::VectorXd amplitudes, q;
            if (direct) {
                q = b.col(0);
            } else {
                Eigen::LLT<Eigen::MatrixXd> chol(b.transpose()*b);
                if (chol.info() != Eigen::Success) throw Error("singular Gaussian lattice");
                amplitudes = chol.matrixU().solve(Eigen::VectorXd::Unit(m,m-1));
                q = b * amplitudes;
            }
            if (shared) {
                // q = B * amplitudes. The Fourier operator already applies
                // B analytically, so only mix the nearby peaks here.
                mix_first[i] = i;
                transpose_first[i] = left;
                for (int j = 0; j < m; ++j) {
                    const auto weight = float(amplitudes[j]);
                    if (axial) (*axial)[std::size_t(left+j)*coarse+i] = weight;
                    mixing[left+j].push_back(weight);
                    transposed[i].push_back(weight);
                }
            }
            first[i] = lo;
            for (int k = lo; k <= hi; ++k) {
                if (rows[k].empty()) start[k] = i;
                const auto weight = float(q[k-lo]);
                if (axial && !shared) (*axial)[std::size_t(k)*coarse+i] = weight;
                rows[k].push_back(weight);
                columns[i].push_back(weight);
            }
        }
        up.load(rows, start);
        down.load(columns, first);
        if (shared) {
            peaks.load(mixing, mix_first);
            transpose_peaks.load(transposed, transpose_first);
        }
    }
    void apply(const float* x, float* y, bool transpose) {
        auto& table = transpose ? down : up;
        LatticePass pass{table.rows.data(), table.weights.data(), x, y, stride,
                         transpose ? fine : coarse, transpose ? coarse : fine};
        VC_TOMOGRAPHY_ON(device, run, pass, lines * pass.to);
    }
    void mix(const float* x, float* y, bool transpose, std::size_t size) {
        auto& table = transpose ? transpose_peaks : peaks;
        LatticePass pass{table.rows.data(), table.weights.data(), x, y, stride, coarse, coarse};
        VC_TOMOGRAPHY_ON(device, run, pass, size);
    }
  private:
    Device device;
    int fine, coarse;
    std::size_t stride, lines;
    Table up, down, peaks, transpose_peaks;
};

// Synthesize Z, Y, X in order of increasing array sizes. Reuse the
// full field for the first intermediate in both directions.
class Lattice {
  public:
    Lattice(std::span<const JointScan> scans, const Grid& grid, const Grid& full, int pitch, double width, bool shared,
            std::vector<float>* axial)
        : stack(scans), field(scans.front().plan.device()), scratch(scans.front().plan.device()),
          peaks(shared ? grid.voxels() : 0) {
        const auto& shape = full.shape;
        std::size_t outer = 1;
        for (int i = 0; i < 3; ++i) {
            std::size_t stride = 1;
            for (int j = i+1; j < 3; ++j) stride *= grid.shape[j];
            axes.emplace_back(scans.front().plan.device(), shape[i], pitch, pitch*width, stride, outer*stride, shared,
                              i == 0 ? axial : nullptr);
            outer *= shape[i];
        }
        field.ensure(outer);
        scratch.ensure(outer / shape[2] * grid.shape[2]);
    }
    void expand(const float* x) {
        axes[0].apply(x, field.data(), false);
        axes[1].apply(field.data(), scratch.data(), false);
        axes[2].apply(scratch.data(), field.data(), false);
    }
    void reduce(float* x) {
        axes[2].apply(field.data(), scratch.data(), true);
        axes[1].apply(scratch.data(), field.data(), true);
        axes[0].apply(field.data(), x, true);
    }
    void forward(const float* x, float* y) {
        if (peaks) {
            axes[0].mix(x, field.data(), false, peaks);
            axes[1].mix(field.data(), scratch.data(), false, peaks);
            axes[2].mix(scratch.data(), field.data(), false, peaks);
        } else expand(x);
        stack.forward(field.data(), y);
    }
    void adjoint(const float* y, float* x) {
        stack.adjoint(y, field.data());
        if (peaks) {
            axes[2].mix(field.data(), scratch.data(), true, peaks);
            axes[1].mix(scratch.data(), field.data(), true, peaks);
            axes[0].mix(field.data(), x, true, peaks);
        } else reduce(x);
    }
    Stacked stack;
    Array<float> field, scratch;
    std::size_t peaks;
    std::vector<Axis> axes;
};
}  // namespace
}  // namespace kernel::gauss

Grid gaussian_lattice_grid(const Grid& full, int pitch) {
    return gaussian_lattice_grid(full, {pitch, pitch, pitch});
}

Grid gaussian_lattice_grid(const Grid& full, std::array<int, 3> pitch_xyz) {
    full.voxels();
    if (*std::min_element(pitch_xyz.begin(), pitch_xyz.end()) < 1 || full.slab_origins.size() > 1)
        throw Error("Gaussian lattice requires positive pitch and a contiguous grid");
    Grid grid{full.shape, full.origin, full.spacing, full.length_unit, {}};
    for (int i = 0; i < 3; ++i) {
        const int n = full.shape[2-i], pitch = pitch_xyz[i];
        grid.shape[2-i] = 1+(n-1)/pitch;
        grid.origin[i] += .5 * ((n-1)%pitch) * grid.spacing[i];
        grid.spacing[i] *= pitch;
    }
    grid.voxels();
    return grid;
}

struct GaussianLattice::Impl {
    Grid full, centres;
    Device device;
    std::vector<kernel::gauss::Axis> axes;
    detail::Array<float> first, second;
    std::size_t first_size = 0;
    bool transpose_via_output = false;

    Impl(const Grid& g, std::array<int, 3> pitch, std::array<double, 3> sigma, Device dev)
        : full(g), centres(gaussian_lattice_grid(g, pitch)), device(dev), first(dev), second(dev) {
        if (dev != Device::CPU && (dev != Device::CUDA || !cuda_available()))
            throw Error("Gaussian lattice device unavailable");
        for (double s : sigma)
            if (!(s > 0 && std::isfinite(6*s))) throw Error("expected positive finite Gaussian lattice sigma");
        // Expand the most subsampled axis last. With XY pitch 1 and Z pitch 2
        // both intermediate arrays then stay on the smaller centre grid.
        std::array<int, 3> order{0, 1, 2};
        std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return pitch[2-i] < pitch[2-j]; });
        auto shape = centres.shape;
        auto size = centres.voxels();
        axes.reserve(3);
        for (int i : order) {
            std::size_t stride = 1;
            for (int j = i+1; j < 3; ++j) stride *= shape[j];
            const auto lines = size / shape[i];
            axes.emplace_back(dev, full.shape[i], pitch[2-i], sigma[2-i], stride, lines, false, nullptr, true);
            size = lines * full.shape[i];
            shape[i] = full.shape[i];
            if (axes.size() == 1) first_size = size;
            if (axes.size() == 2) {
                second.ensure(size);
                transpose_via_output = size == centres.voxels();
            }
        }
    }
};

GaussianLattice::GaussianLattice(const Grid& grid, std::array<int, 3> pitch, std::array<double, 3> sigma, Device device)
    : impl_(std::make_unique<Impl>(grid, pitch, sigma, device)) {}
GaussianLattice::~GaussianLattice() = default;
const Grid& GaussianLattice::grid() const { return impl_->full; }
const Grid& GaussianLattice::centres() const { return impl_->centres; }
Device GaussianLattice::device() const { return impl_->device; }

void GaussianLattice::render_into(const float* peaks, float* density) {
    auto& p = *impl_;
    p.axes[0].apply(peaks, density, false);
    p.axes[1].apply(density, p.second.data(), false);
    p.axes[2].apply(p.second.data(), density, false);
}

void GaussianLattice::adjoint_into(const float* density, float* peaks) {
    auto& p = *impl_;
    // When only the last pass expands the grid, the output fits the
    // first transpose result. This saves a full peak array at unit pitch.
    if (!p.transpose_via_output) p.first.ensure(p.first_size);
    auto* a = p.transpose_via_output ? peaks : p.second.data();
    auto* b = p.transpose_via_output ? p.second.data() : p.first.data();
    p.axes[2].apply(density, a, true);
    p.axes[1].apply(a, b, true);
    p.axes[0].apply(b, peaks, true);
}

JointResult gaussian_lattice_reconstruct(std::span<const JointScan> scans, int pitch, double width,
                                         const JointOptions& options, const Grid* output_grid) {
    const auto count = kernel::check_joint(scans, options, output_grid);
    if (pitch < 1 || !(width >= .25 && width <= .8))
        throw Error("Gaussian lattice requires positive pitch and sigma/pitch between 0.25 and 0.8");
    const auto& first = scans.front().plan.grid();
    const auto& full = output_grid ? *output_grid : first;
    const auto centres = gaussian_lattice_grid(full, pitch);
    if (output_grid && (first.shape != centres.shape || first.origin != centres.origin ||
                        first.spacing != centres.spacing || first.length_unit != centres.length_unit))
        throw Error("Gaussian lattice plan must use the centre grid derived from output_grid");
    const std::array<double, 6> expected{width, 0, width, 0, 0, width};
    for (const auto& s : scans) {
        if (s.plan.grid().slab_origins.size() > 1) throw Error("Gaussian lattice requires a contiguous grid");
        const auto factor = kernel::GaussianAccess::factor(s.plan);
        if (output_grid ? !std::equal(factor.begin(), factor.end(), expected.begin(), expected.end()) : !factor.empty())
            throw Error("Gaussian lattice requires output_grid and matching isotropic fourier_gaussian plans together");
    }
    // Use the same coefficient-space ramp as the sampled solver, including
    // the original floating-point spacing arithmetic, in both modes.
    Grid grid = full;
    grid.shape = centres.shape;
    const auto size = grid.voxels();
    if (options.gram.steps > 1) kernel::gauss::check_gram_depth(grid.shape[0]);
    std::vector<float> axial;
    kernel::gauss::Lattice plan(scans, grid, full, pitch, width, output_grid != nullptr,
                                options.gram.steps > 1 ? &axial : nullptr);
    std::unique_ptr<kernel::GradientFilter> filter;
    if (!axial.empty())
        filter = kernel::gauss::gram_filter(scans, grid, pitch, width, output_grid != nullptr, axial, options);
    detail::Array<float> coefficients(scans.front().plan.device());
    JointOptions opt = options;
    std::vector<float> initial;
    if (!options.initial_volume.empty()) {
        plan.field.put(options.initial_volume.data(), full.voxels());
        coefficients.ensure(size);
        plan.reduce(coefficients.data());
        initial.resize(size);
        coefficients.get(initial.data(), size);
        coefficients.reset();
        opt.initial_volume = initial;
    }
    auto expand = [&](std::vector<float>& values) {
        coefficients.put(values.data(), size);
        values.resize(full.voxels());
        plan.expand(coefficients.data());
        plan.field.get(values.data(), values.size());
    };
    if (options.checkpoints.visit) {
        opt.checkpoints.visit = [&](int step, double rms, std::vector<float> values) {
            expand(values);
            coefficients.reset();
            return options.checkpoints.visit(step, rms, std::move(values));
        };
    }
    auto result = kernel::solve_stack(scans, count, opt, grid, filter.get(), [&](kernel::Reconstruction& solve, double total) {
        return solve.solve(plan, opt, total, 0, 0, opt.checkpoints);
    });
    expand(result.volume);
    return result;
}
}  // namespace vc_tomography::projection
