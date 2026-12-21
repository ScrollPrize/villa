#pragma once
#include <algorithm>
#include <climits>
#include <limits>
#include <numeric>
#include "calibration/util.hpp"
#include "common/device_array.hpp"
#include "common/projector_backend.hpp"
#include "common/staged.hpp"
#include "vc_tomography/filters.hpp"
#include "vc_tomography/fourier.hpp"
#include "vc_tomography/projection_matching.hpp"
#include "vc_tomography/sino.hpp"

namespace vc_tomography::projection::kernel {

// A fixed positive symmetric inverse approximation. Input and output are
// distinct arrays on the reconstruction device, in solver coordinates.
struct GradientFilter {
    virtual ~GradientFilter() = default;
    virtual void apply(const float* input, float* output) = 0;
};

std::size_t check_scans(std::span<const JointScan> scans);
float effective_weight(const JointScan&, std::size_t, float view_weight = 1.f);

inline void check_initial(std::span<const float> initial, std::size_t voxels) {
    if (!initial.empty() && (initial.size() != voxels ||
        !std::all_of(initial.begin(), initial.end(), [](float x) { return std::isfinite(x); })))
        throw Error("projector: expected a finite initial volume matching the reconstruction grid");
}

inline void check_measurement(float measurement, float weight) {
    if (!(weight >= 0 && std::isfinite(weight))) throw Error("projector: invalid measurement weight");
    if (weight && !std::isfinite(measurement)) throw Error("projector: non-finite training measurement with positive weight");
}

// Both voxel and continuous-volume fits stage the same masked measurements.
// A bounded buffer holds the product of scan and pixel weights, if present.
template <class Put>
double put_scan(const JointScan& s, std::vector<float>& weights, Put put) {
    double sum = 0;
    for (std::size_t i = 0; i < s.values.size();) {
        const auto n = std::min(s.values.size() - i, weights.empty() ? s.values.size() : weights.size());
        for (std::size_t j = 0; j < n; ++j) {
            const float effective = effective_weight(s, i + j);
            check_measurement(s.values[i + j], effective);
            if (!weights.empty()) weights[j] = effective;
            sum += effective;
        }
        put(i, s.values.data() + i, weights.empty() ? nullptr : weights.data(), n);
        i += n;
    }
    if (!sum) throw Error("projector: scan has no positive-weight measurements");
    return sum;
}

// A^T A overweights the lowest transverse frequencies. Approximate its
// inverse by a ramp with positive DC and a cap on the high-frequency gain.
// Zero embedding and its transpose (crop) keep the preconditioner symmetric.
inline std::unique_ptr<FourierFilter> ramp_preconditioner(Device device, const Grid& grid, double limit) {
    FourierFilterSpec s;
    s.h = grid.shape[1];
    s.w = grid.shape[2];
    s.ph = next_smooth_power(s.h);
    s.pw = next_smooth_power(s.w);
    if (s.ph > INT_MAX / s.pw) throw Error("projector: transverse plane too large for FFT");
    s.mode = PadMode::Zero;
    const double width = std::abs(grid.spacing[0]) * s.pw, height = std::abs(grid.spacing[1]) * s.ph;
    const double scale = 2 * std::max(width, height);
    const int cols = s.pw / 2 + 1;
    s.filter.resize(std::size_t(s.ph) * cols);
    for (int j = 0; j < s.ph; ++j) {
        const double y = std::min(j, s.ph - j) * scale / height;
        for (int i = 0; i < cols; ++i) {
            const double x = i * scale / width;
            s.filter[std::size_t(j) * cols + i] = float(std::min(limit, std::sqrt(1 + x * x + y * y)));
        }
    }
    return make_fourier_filter(device, s);
}

class Stacked;

// Solve ||sqrt(W) (A x - b)||^2 + ridge ||x||^2 by CGLS. Only a small,
// fixed-order partial reduction comes back from the device between steps.
// Solve for a correction to the same starting volume every cycle. In
// particular, recompute its residual whenever the geometry changes.
class Reconstruction {
  public:
    Reconstruction(Device dev, const Grid& grid, std::size_t pixels, double limit, GradientFilter* filter = nullptr)
        : device(dev), nx(grid.voxels()), ny(pixels), depth(grid.shape[0]), volume(dev), gradient(dev), direction(dev),
          residual(dev), work(dev), data(dev), weight(dev), filtered(dev), custom(filter), partial(dev) {
        if (!custom && limit > 1) ramp = ramp_preconditioner(device, grid, limit);
        if (custom || ramp) filtered.ensure(nx);
        data.ensure(ny);
        gradient.ensure(nx);
        direction.ensure(nx);
        residual.ensure(ny);
    }
    Reconstruction(Device dev, const Grid& grid, std::size_t pixels, const float* obs, const float* weights, double limit)
        : Reconstruction(dev, grid, pixels, limit) {
        put(0, obs, weights, ny);
    }
    void put(std::size_t offset, const float* obs, const float* weights, std::size_t count) {
        data.put_at(offset, obs, count);
        if (weights) {
            weight.ensure(ny);
            weight.put_at(offset, weights, count);
            w = weight.data();
        }
    }
    double rms(std::size_t offset, std::size_t count, double sum_weight) {
        return std::sqrt(squared(residual.data() + offset, w ? w + offset : nullptr, count) / sum_weight);
    }
    void set_response(const FourierFilterSpec& spec) {
        response = make_fourier_filter(device, spec);
        const auto count = ny / (std::size_t(spec.h) * spec.w);
        if (count > INT_MAX) throw Error("projector: too many detector windows for response");
        windows = int(count);
    }
    double solve_proximal(const Stacked&, const JointOptions&, double sum_weight, const JointProximal&);
    template <class Plan, class Options>
    double solve(Plan&& plan, const Options& opt, double sum_weight, int cycle, int cycles,
                 const IterationCheckpoints<std::vector<float>>& checkpoints = {}) {
        volume.zero(nx);
        work.ensure(ny);
        residual.copy(data.data(), ny);
        // The direction buffer is free before and after the solve. Reuse
        // it to avoid another full-volume allocation on the device.
        if (!opt.initial_volume.empty()) {
            direction.put(opt.initial_volume.data(), nx);
            project(plan, direction.data(), work.data());
            add(residual.data(), work.data(), -1, ny);
        }
        double previous = 0, initial = 0;
        bool check_orthogonality = false;
        for (int i = 0; i < opt.iterations; ++i) {
            if (opt.log) opt.log(calibration::fmt("Reconstruction %d/%d, CGLS step %d/%d",
                                                 cycle + 1, cycles + 1, i + 1, opt.iterations));
            auto* rhs = residual.data();
            if (w) {
                VC_TOMOGRAPHY_ON(device, run, elementwise::WeightedRow{rhs, w, work.data()}, ny);
                rhs = work.data();
            }
            if (response) {
                // Preserve the unweighted CGLS residual for the recurrence.
                response->adjoint(rhs, work.data(), windows);
                rhs = work.data();
            }
            plan.adjoint(rhs, gradient.data());
            if (opt.ridge != 0) add(gradient.data(), volume.data(), -opt.ridge, nx);
            const auto* z = precondition(gradient.data());
            const double gamma = dot(gradient.data(), z, nullptr, nx);
            if (gamma < 0) throw Error("projector: non-positive preconditioner");
            if (!i) initial = gamma;
            if (gamma <= 1e-24 * initial) break;
            // In exact CGLS the new gradient is orthogonal to the last
            // direction. Near single-precision roundoff this can fail and
            // the recurrence can amplify noise even after convergence.
            // If the old direction would change g.p by over half of g.z,
            // restart from z. Keep the same objective and stopping rule.
            check_orthogonality |= gamma <= initial * std::numeric_limits<float>::epsilon();
            if (!i || (check_orthogonality &&
                       std::abs(dot(gradient.data(), direction.data(), nullptr, nx)) > .5 * previous))
                direction.copy(z, nx);
            else VC_TOMOGRAPHY_ON(device, run, Direction{direction.data(), z, float(gamma / previous)}, nx);
            previous = gamma;
            project(plan, direction.data(), work.data());
            double denominator = squared(work.data(), w, ny);
            if (opt.ridge != 0) denominator += opt.ridge * squared(direction.data(), nullptr, nx);
            if (!(denominator > 0)) throw Error("projector: singular CGLS search direction");
            const double alpha = gamma / denominator;
            add(volume.data(), direction.data(), alpha, nx);
            add(residual.data(), work.data(), -alpha, ny);
            if (checkpoints.requested(i + 1)) {
                // Keep both the correction and the conjugate direction on
                // the device untouched. The reported iterate includes x0.
                std::vector<float> snapshot;
                get(snapshot);
                if (!opt.initial_volume.empty())
                    for (std::size_t j = 0; j < nx; ++j) snapshot[j] += opt.initial_volume[j];
                if (!checkpoints.visit(i + 1, rms(0, ny, sum_weight), std::move(snapshot))) break;
            }
        }
        if (!opt.initial_volume.empty()) {
            direction.put(opt.initial_volume.data(), nx);
            add(volume.data(), direction.data(), 1, nx);
        }
        return rms(0, ny, sum_weight);
    }
    float* solution() { return volume.data(); }
    void get(std::vector<float>& out) {
        out.resize(nx);
        volume.get(out.data(), nx);
    }

  private:
    Device device;
    std::size_t nx, ny;
    int depth;
    detail::Array<float> volume, gradient, direction, residual, work, data, weight, filtered;
    std::unique_ptr<FourierFilter> ramp, response;
    int windows = 0;
    GradientFilter* custom;
    const float* w = nullptr;
    detail::Array<double> partial;
    std::vector<double> host;

    template<class Plan>
    void project(Plan& plan, const float* x, float* y) {
        plan.forward(x, y);
        if (response) response->apply(y, y, windows);
    }
    const float* precondition(const float* g) {
        if (custom) custom->apply(g, filtered.data());
        else if (ramp) ramp->apply(g, filtered.data(), depth);
        else return g;
        return filtered.data();
    }
    void add(float* x, const float* y, double scale, std::size_t n) {
        if (!std::isfinite(float(scale))) throw Error("projector: non-finite CGLS step");
        VC_TOMOGRAPHY_ON(device, add_scaled, x, y, float(scale), n);
    }
    double squared(const float* x, const float* w, std::size_t n) {
        return dot(x, x, w, n);
    }
    double dot(const float* x, const float* y, const float* w, std::size_t n) {
        const auto lanes = std::min<std::size_t>(n, 16384);
        partial.ensure(lanes);
        host.resize(lanes);
        VC_TOMOGRAPHY_ON(device, run, Dot{x, y, w, partial.data(), n, lanes});
        partial.get(host.data(), lanes);
        const double value = std::accumulate(host.begin(), host.end(), 0.);
        if (!std::isfinite(value)) throw Error("projector: non-finite CGLS residual");
        return value;
    }
};
}  // namespace vc_tomography::projection::kernel
