#pragma once

#include "common/gaussian_core.hpp"
#include "core/projector_stack.hpp"

namespace vc_tomography::projection::kernel::gauss {

// Shared by Ceres and the persistent field. Retain the plans alone once
// put_scans has staged the values and effective weights on their device.
class SampledScans {
    static std::vector<JointScan> plans(std::span<const JointScan> inputs) {
        std::vector<JointScan> result;
        for (const auto& s : inputs) {
            if (s.plan.grid().slab_origins.size() > 1) throw Error("sampled Gaussians require a contiguous grid");
            result.push_back({s.plan, {}});
        }
        return result;
    }

  public:
    explicit SampledScans(std::span<const JointScan> inputs)
        : pixels(check_scans(inputs)), lanes(std::min<std::size_t>(16384, pixels)),
          scans(plans(inputs)), device(scans.front().plan.device()), grid(scans.front().plan.grid()), plan(scans) {
        target.ensure(pixels);
        prediction.ensure(pixels);
        partial.ensure(lanes);
        put_scans(inputs, pixels, [&](std::size_t i, const float* y, const float* w, std::size_t n) {
            target.put_at(i, y, n);
            if (w) {
                if (!i) weight.ensure(pixels);
                weight.put_at(i, w, n);
            }
        });
    }
    Residual residual() {
        return {nullptr, 0, target.data(), weight.data(), nullptr, partial.data(), pixels, lanes, prediction.data()};
    }
    std::size_t pixels, lanes;
    std::vector<JointScan> scans;
    Device device;
    const Grid& grid;
    Stacked plan;
    detail::Array<float> target{device}, weight{device}, prediction{device};
    detail::Array<double> partial{device};
};

}  // namespace vc_tomography::projection::kernel::gauss
