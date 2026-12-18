#pragma once
#include "core/projector_cgls.hpp"
#include "common/projector_plan.hpp"

namespace vc_tomography::projection::kernel {
// Vertical stack of projectors. Accumulate transposes in scan order, keeping
// the unknown and every detector residual on the plans' common device.
class Stacked {
  public:
    explicit Stacked(std::span<const JointScan> blocks)
        : scans(blocks), device(scans.front().plan.device()), voxels(scans.front().plan.grid().voxels()), scratch(device) {}
    void forward(const float* x, float* y) const {
        for (const auto& scan : scans) {
            scan.plan.forward(x, y);
            y += scan.values.size();
        }
    }
    void add_residual(const ResidualPass& pass, const float* error, float* x) const {
        scans[pass.scan].plan.expand_adjoint(error, x, pass.gain, true, nullptr);
    }
    void adjoint(const float* y, float* x, std::span<const std::vector<float>> gains = {},
                 const CoarseBackground* background = nullptr) const {
        for (std::size_t i = 0; i < scans.size(); ++i) {
            const auto& scan = scans[i];
            const auto gain = gains.empty() ? std::span<const float>{} : std::span<const float>(gains[i]);
            const auto* source = background && background->scan == i ? background : nullptr;
            if (source || (i && scan.plan.xy_bin() > 1)) {
                // Each expanded voxel has exactly one writer. Preserve scan
                // order and round the coarse contribution before adding it.
                scan.plan.expand_adjoint(y, x, gain, i != 0, source);
            } else {
                if (i) scratch.ensure(voxels);
                auto* dst = i ? scratch.data() : x;
                scan.plan.filtered_backproject(y, dst, gain);
                if (i) VC_TOMOGRAPHY_ON(device, add_scaled, x, dst, 1.f, voxels);
            }
            y += scan.values.size();
        }
        if (background && !background->scan)
            expand_background(device, scans.front().plan.grid(), 1, nullptr, x, true, *background);
    }
  private:
    std::span<const JointScan> scans;
    Device device;
    std::size_t voxels;
    mutable detail::Array<float> scratch;
};

// Pack scan weights in the same order for voxel and sampled Gaussian fits.
template<class Put>
std::vector<double> put_scans(std::span<const JointScan> scans, std::size_t count, Put put) {
    const bool weighted = std::any_of(scans.begin(), scans.end(), [](const JointScan& s) {
        return !s.weights.empty() || s.weight != 1;
    });
    std::vector<double> sums;
    std::size_t offset = 0;
    // Pack directly into device storage. Scale optional per-pixel weights
    // once, with bounded staging memory even for a full detector stack.
    std::vector<float> weights(weighted ? std::min<std::size_t>(count, 1 << 20) : 0);
    for (const auto& s : scans) {
        const double sum = put_scan(s, weights, [&](std::size_t i, const float* y, const float* w, std::size_t n) {
            put(offset + i, y, w, n);
        });
        sums.push_back(sum);
        offset += s.values.size();
    }
    return sums;
}

inline std::size_t check_joint(std::span<const JointScan> scans, const JointOptions& opt,
                               const Grid* output_grid = nullptr) {
    const auto count = check_scans(scans);
    if (opt.iterations < 1 || !(std::isfinite(opt.ridge) && opt.ridge >= 0) ||
        !(std::isfinite(opt.ramp_limit) && opt.ramp_limit >= 1))
        throw Error("projector: invalid joint reconstruction options");
    if (opt.gram.steps < 0 || opt.gram.rank < 1 || opt.gram.tiles[0] < 1 || opt.gram.tiles[1] < 1)
        throw Error("Gram filtering requires nonnegative steps, positive rank and positive tile counts");
    opt.checkpoints.validate(opt.iterations);
    const auto& grid = output_grid ? *output_grid : scans.front().plan.grid();
    check_initial(opt.initial_volume, grid.voxels());
    return count;
}

template<class Plan>
JointResult solve_stack(std::span<const JointScan> scans, std::size_t count, const JointOptions& opt,
                        const Grid& grid, Plan&& plan, GradientFilter* filter = nullptr) {
    const Device device = scans.front().plan.device();
    Reconstruction solve(device, grid, count, opt.ramp_limit, filter);
    const auto sums = put_scans(scans, count, [&](std::size_t i, const float* y, const float* w, std::size_t n) {
        solve.put(i, y, w, n);
    });
    const double total = std::accumulate(sums.begin(), sums.end(), 0.);
    JointResult result;
    result.training_rms = solve.solve(plan, opt, total, 0, 0, opt.checkpoints);
    std::size_t offset = 0;
    for (std::size_t i = 0; i < scans.size(); ++i) {
        const auto n = scans[i].values.size();
        result.scan_rms.push_back(solve.rms(offset, n, sums[i]));
        offset += n;
    }
    solve.get(result.volume);
    return result;
}
}  // namespace vc_tomography::projection::kernel
