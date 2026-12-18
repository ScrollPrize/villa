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
}  // namespace vc_tomography::projection::kernel
