#include "common/gaussian_core.hpp"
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
    Axis(Device dev, int n, int pitch, double width, std::size_t stride, std::size_t lines)
        : device(dev), fine(n), coarse(1 + (n-1)/pitch), stride(stride), lines(lines), up(dev), down(dev) {
        const double sigma = pitch * width;
        const double offset = .5 * (n-1 - (coarse-1)*pitch);
        std::vector<std::vector<float>> columns(coarse), rows(n);
        std::vector<int> first(coarse), start(n);
        for (int i = 0; i < coarse; ++i) {
            // Remove the projection onto the preceding 16 overlapping
            // columns, then normalize. This triangular change of basis
            // preserves the Gaussian span and avoids a dense global QR.
            const int left = std::max(0, i-16), m = i-left+1;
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
            Eigen::LLT<Eigen::MatrixXd> chol(b.transpose()*b);
            if (chol.info() != Eigen::Success) throw Error("singular Gaussian lattice");
            const Eigen::VectorXd q = b * chol.matrixU().solve(Eigen::VectorXd::Unit(m,m-1));
            first[i] = lo;
            for (int k = lo; k <= hi; ++k) {
                if (rows[k].empty()) start[k] = i;
                const auto weight = float(q[k-lo]);
                rows[k].push_back(weight);
                columns[i].push_back(weight);
            }
        }
        up.load(rows, start);
        down.load(columns, first);
    }
    void apply(const float* x, float* y, bool transpose) {
        auto& table = transpose ? down : up;
        LatticePass pass{table.rows.data(), table.weights.data(), x, y, stride,
                         transpose ? fine : coarse, transpose ? coarse : fine};
        VC_TOMOGRAPHY_ON(device, run, pass, lines * pass.to);
    }
  private:
    Device device;
    int fine, coarse;
    std::size_t stride, lines;
    Table up, down;
};

// Synthesize Z, Y, X in order of increasing array sizes. Reuse the
// full field for the first intermediate in both directions.
class Lattice {
  public:
    Lattice(std::span<const JointScan> scans, const Grid& grid, int pitch, double width)
        : stack(scans), field(scans.front().plan.device()), scratch(scans.front().plan.device()) {
        const auto& shape = scans.front().plan.grid().shape;
        std::size_t outer = 1;
        for (int i = 0; i < 3; ++i) {
            std::size_t stride = 1;
            for (int j = i+1; j < 3; ++j) stride *= grid.shape[j];
            axes.emplace_back(scans.front().plan.device(), shape[i], pitch, width, stride, outer*stride);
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
        expand(x);
        stack.forward(field.data(), y);
    }
    void adjoint(const float* y, float* x) {
        stack.adjoint(y, field.data());
        reduce(x);
    }
    Stacked stack;
    Array<float> field, scratch;
    std::vector<Axis> axes;
};
}  // namespace
}  // namespace kernel::gauss

JointResult gaussian_lattice_reconstruct(std::span<const JointScan> scans, int pitch, double width,
                                         const JointOptions& options) {
    const auto count = kernel::check_joint(scans, options);
    if (pitch < 1 || !(width >= .25 && width <= .8))
        throw Error("Gaussian lattice requires positive pitch and sigma/pitch between 0.25 and 0.8");
    for (const auto& s : scans)
        if (s.plan.grid().slab_origins.size() > 1) throw Error("Gaussian lattice requires a contiguous grid");
    const auto& full = scans.front().plan.grid();
    Grid grid = full;
    for (auto& n : grid.shape) n = 1+(n-1)/pitch;
    const auto size = grid.voxels();
    kernel::gauss::Lattice plan(scans, grid, pitch, width);
    detail::Array<float> coefficients(scans.front().plan.device());
    JointOptions opt = options;
    std::vector<float> initial;
    if (!options.initial_volume.empty()) {
        plan.field.put(options.initial_volume.data(), full.voxels());
        coefficients.ensure(size);
        plan.reduce(coefficients.data());
        initial.resize(size);
        coefficients.get(initial.data(), size);
        opt.initial_volume = initial;
    }
    auto result = kernel::solve_stack(scans, count, opt, grid, plan);
    coefficients.put(result.volume.data(), size);
    result.volume.resize(full.voxels());
    plan.expand(coefficients.data());
    plan.field.get(result.volume.data(), result.volume.size());
    return result;
}
}  // namespace vc_tomography::projection
