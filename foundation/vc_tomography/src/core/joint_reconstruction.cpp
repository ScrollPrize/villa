#include "core/projector_stack.hpp"
#include "core/gaussian_gram.hpp"
#include "common/block_spectra_core.hpp"
#include "common/directional_tv_core.hpp"
#include "cpu/each.hpp"
#include <optional>

namespace vc_tomography::projection {
namespace kernel {
std::size_t check_scans(std::span<const JointScan> scans) {
    if (scans.empty()) throw Error("projector: expected at least one scan");
    const auto& grid = scans.front().plan.grid();
    const Device device = scans.front().plan.device();
    std::size_t count = 0;
    for (const auto& s : scans) {
        if (s.plan.device() != device) throw Error("projector: joint plans must use the same device");
        if (s.plan.grid().shape != grid.shape) throw Error("projector: joint plans must use the same volume shape");
        if (s.values.size() != s.plan.pixels() || (!s.weights.empty() && s.weights.size() != s.values.size()))
            throw Error("projector: measurement or weight size does not match the scan");
        if (s.values.size() > PTRDIFF_MAX / sizeof(float) - count) throw Error("projector: oversized joint detector array");
        if (!(std::isfinite(s.weight) && s.weight > 0)) throw Error("projector: expected positive finite scan weight");
        count += s.values.size();
    }
    return count;
}

// Return a negative sentinel for invalid or underflowing weights so that
// validation also works inside a parallel loop. A zero view multiplier can
// mask a measurement, but must not hide a malformed pixel weight.
float effective_weight(const JointScan& s, std::size_t i, float view_weight) {
    const float pixel = s.weights.empty() ? 1.f : s.weights[i];
    const float w = pixel * view_weight;
    const float effective = float(w * s.weight);
    // A detector filter defers weighting until after the row FFT. Validate
    // the product here even when the staged measurement itself is finite.
    if (pixel < 0 || !std::isfinite(effective) || (pixel > 0 && view_weight > 0 && !effective)) return -1.f;
    return effective;
}

namespace {
// Split the staging buffer into independent contiguous blocks. Typically
// thousands of pixels in each detector window share one multiplier.
template <bool Residual = false>
bool pack_weighted(const JointScan& scan, const std::vector<float>* multipliers, std::size_t start,
                   std::span<float> out, float* deferred_weights = nullptr) {
    const auto window = scan.values.size() / scan.plan.views();
    constexpr std::ptrdiff_t block = 8192;
    bool any = false, invalid = false;
#pragma omp parallel for schedule(static) if(out.size() >= 65536) reduction(|| : any, invalid)
    for (std::ptrdiff_t b = 0; b < static_cast<std::ptrdiff_t>(out.size()); b += block) {
        const auto end = start + std::min<std::size_t>(out.size(), b + block);
        for (auto i = start + b; i < end;) {
            const auto view = i / window;
            const auto stop = multipliers ? std::min(end, (view + 1) * window) : end;
            const float multiplier = multipliers ? (*multipliers)[view] : 1.f;
            for (; i < stop; ++i) {
                const float w = effective_weight(scan, i, multiplier);
                if (deferred_weights) deferred_weights[i - start] = w;
                float v = 0.f;
                if (w) {
                    v = scan.values[i];
                    if constexpr (Residual) v -= out[i - start];
                    if (!deferred_weights) v *= w;
                }
                invalid |= w < 0 || !std::isfinite(v);
                any |= w > 0;
                out[i - start] = v;
            }
        }
    }
    if (invalid) throw Error("projector: invalid weight or non-finite weighted measurement");
    return any;
}

std::unique_ptr<FourierFilter> detector_filter(const Projector& plan, std::span<const float> gain) {
    const int w = plan.columns();
    if (w > INT_MAX / 4 || gain.size() != std::size_t(w) + 1 ||
        !std::all_of(gain.begin(), gain.end(), [](float x) { return std::isfinite(x); }))
        throw Error("projector: input or residual detector filter requires columns + 1 finite gains");
    // Treat the detector as independent rows. A block can end within a
    // view, but never within a row or across a detector-window boundary.
    FourierFilterSpec spec;
    spec.ndim = spec.h = spec.ph = 1;
    spec.w = w;
    spec.pw = 2 * w;
    spec.pad_left = w / 2;
    spec.mode = PadMode::Symmetric;
    spec.filter.assign(gain.begin(), gain.end());
    return make_fourier_filter(plan.device(), spec);
}

// Keep the same masking and weight order for initial data and residuals.
// Only residuals read back a prediction from the staging array.
template <bool Residual>
bool stage_scan(const JointScan& scan, const std::vector<float>* multipliers,
                detail::Array<float>& data, std::size_t offset, std::vector<float>& buffer, FourierFilter* filter) {
    const auto device = scan.plan.device();
    const auto width = std::size_t(scan.plan.columns());
    std::vector<float> weights;
    detail::Array<float> staged_weights(device);
    if (filter) {
        const auto rows = std::max<std::size_t>(1, buffer.size() / width);
        buffer.resize(rows * width);
        weights.resize(buffer.size());
    }
    bool any = false;
    for (std::size_t i = 0; i < scan.values.size();) {
        const auto size = std::min(scan.values.size() - i, buffer.size());
        if constexpr (Residual) data.get(buffer.data(), size, offset + i);
        any |= pack_weighted<Residual>(scan, multipliers, i, std::span(buffer).first(size),
                                       filter ? weights.data() : nullptr);
        data.put_at(offset + i, buffer.data(), size);
        if (filter) {
            // Mask before filtering so an unobserved sample cannot leak
            // into its neighbours. Apply each weight exactly once after.
            auto* v = data.data() + offset + i;
            staged_weights.put(weights.data(), size);
            filter->apply(v, v, int(size / width));
            VC_TOMOGRAPHY_ON(device, run, elementwise::WeightedRow{v, staged_weights.data(), v}, size);
        }
        i += size;
    }
    return any;
}
}  // namespace
}  // namespace kernel

std::vector<float> joint_backproject(std::span<const JointScan> scans, std::span<const std::vector<float>> gains,
                                     std::span<const std::vector<float>> view_weights, const CoarseBackground* background,
                                     const ResidualPass* residual, std::span<const std::vector<float>> detector_gains) {
    if (scans.empty()) throw Error("projector: expected at least one scan");
    std::vector<float> result(scans.front().plan.grid().voxels());
    joint_backproject_into(scans, result, gains, view_weights, background, residual, detector_gains);
    return result;
}

void joint_backproject_into(std::span<const JointScan> scans, std::span<float> output,
                            std::span<const std::vector<float>> gains, std::span<const std::vector<float>> view_weights,
                            const CoarseBackground* background, const ResidualPass* residual,
                            std::span<const std::vector<float>> detector_gains) {
    const auto count = kernel::check_scans(scans);
    if (background && background->scan.value_or(0) >= scans.size()) throw Error("projector: invalid background scan index");
    if (!gains.empty() && gains.size() != scans.size()) throw Error("projector: expected one line filter per scan");
    if (!detector_gains.empty() && detector_gains.size() != scans.size())
        throw Error("projector: expected one detector filter per scan");
    if (!view_weights.empty() && view_weights.size() != scans.size())
        throw Error("projector: expected view weights for each scan");
    const auto n = scans.front().plan.grid().voxels();
    if (output.size() != n) throw Error("projector: output size does not match the volume");
    const auto overlaps_output = [&](std::span<const float> a) {
        return block_spectra_core::overlaps(a.data(), a.size_bytes(), output.data(), output.size_bytes());
    };
    if (background && overlaps_output(background->values))
        throw Error("projector: coarse background and output overlap");
    std::optional<CoarseBackground> correction;
    std::unique_ptr<FourierFilter> filter;
    if (residual) {
        const auto j = residual->scan;
        if (residual->iterations < 1) throw Error("projector: expected a positive residual iteration count");
        if (j >= scans.size() || (background && j == background->scan))
            throw Error("projector: expected a residual scan distinct from the coarse background");
        if (!scans[j].plan.uses_fourier() || residual->gain.size() < 2 ||
            !std::all_of(residual->gain.begin(), residual->gain.end(), [](float f) { return std::isfinite(f); }))
            throw Error("projector: residual pass requires a Fourier plan and at least two finite gains");
        if (overlaps_output(scans[j].values) || overlaps_output(scans[j].weights) ||
            overlaps_output(residual->gain) || overlaps_output(residual->detector_gain) ||
            (!view_weights.empty() && overlaps_output(view_weights[j])))
            throw Error("projector: residual inputs and output overlap");
        if (!residual->detector_gain.empty())
            filter = kernel::detector_filter(scans[j].plan, residual->detector_gain);
        if (background && !background->correction_only) {
            correction = *background;
            correction->correction_only = true;
        }
    }
    const auto device = scans.front().plan.device();
    detail::Array<float> data(device), volume(device);
    data.ensure(count);
    if (device != Device::CPU) volume.ensure(n);
    std::vector<float> buffer(std::min<std::size_t>(count, 1 << 20));
    std::size_t offset = 0;
    for (std::size_t index = 0; index < scans.size(); ++index) {
        const auto& scan = scans[index];
        const auto* multipliers = view_weights.empty() ? nullptr : &view_weights[index];
        if (multipliers && (multipliers->size() != scan.plan.views() ||
            !std::all_of(multipliers->begin(), multipliers->end(), [](float w) { return std::isfinite(w) && w >= 0; })))
            throw Error("projector: invalid view weights");
        std::unique_ptr<FourierFilter> input_filter;
        if (!detector_gains.empty() && !detector_gains[index].empty())
            input_filter = kernel::detector_filter(scan.plan, detector_gains[index]);
        if (!kernel::stage_scan<false>(scan, multipliers, data, offset, buffer, input_filter.get()))
            throw Error("projector: scan has no positive-weight measurements");
        offset += scan.values.size();
    }
    float* x = device == Device::CPU ? output.data() : volume.data();
    kernel::Stacked blocks(scans);
    blocks.adjoint(data.data(), x, gains, correction ? &*correction : background);
    if (residual) {
        // Reuse the now disposable detector array for the prediction and
        // residual. Weight after subtracting to match a separate update.
        const auto& scan = scans[residual->scan];
        const auto* multipliers = view_weights.empty() ? nullptr : &view_weights[residual->scan];
        for (int i = 0; i < residual->iterations; ++i) {
            scan.plan.forward(x, data.data());
            kernel::stage_scan<true>(scan, multipliers, data, 0, buffer, filter.get());
            blocks.add_residual(*residual, data.data(), x);
        }
        if (correction) kernel::add_background(device, scans[background->scan.value_or(0)].plan.grid(), x, *background);
    }
    if (device != Device::CPU) volume.get(output.data(), n);
}

double kernel::Reconstruction::solve_proximal(const Stacked& plan, const JointOptions& opt, double sum_weight,
                                             const JointProximal& prox) {
    // Keep two accepted densities and an extrapolation point in the CGLS
    // buffers. The gradient is dead by the time the prox writes its output.
    auto* current = &volume;
    auto* next = &gradient;
    detail::Array<float> prior(device);
    if (opt.initial_volume.empty()) volume.zero(nx);
    else {
        volume.put(opt.initial_volume.data(), nx);
        if (opt.ridge) prior.copy(volume.data(), nx);
    }
    direction.copy(volume.data(), nx);
    // Unlike CGLS, every step reprojects the extrapolate. Reuse the same
    // detector allocation for the weighted RHS and the direction projection.
    auto update_residual = [&](const float* point) {
        project(plan, point, residual.data());
        VC_TOMOGRAPHY_ON(device, run, Direction{residual.data(), data.data(), -1.f}, ny);
    };
    double t = 1, score = 0;
    for (int i = 1; i <= opt.iterations; ++i) {
        auto* y = direction.data();
        auto* g = next->data();
        update_residual(y);
        float* rhs = residual.data();
        if (w) VC_TOMOGRAPHY_ON(device, run, elementwise::WeightedRow{rhs, w, rhs}, ny);
        if (response) response->adjoint(rhs, rhs, windows);
        plan.adjoint(rhs, g);
        if (opt.ridge) {
            add(g, y, -opt.ridge, nx);
            if (!opt.initial_volume.empty()) add(g, prior.data(), opt.ridge, nx);
        }
        const float* z = precondition(g);
        const double gamma = dot(g, z, nullptr, nx);
        if (gamma < 0) throw Error("projector: non-positive preconditioner");
        // Even if the data are already fitted, TV and positivity may move x.
        double alpha = 0;
        if (gamma > 0) {
            project(plan, z, residual.data());
            double curvature = squared(residual.data(), w, ny);
            if (opt.ridge) curvature += opt.ridge * squared(z, nullptr, nx);
            if (!(curvature > 0)) throw Error("projector: singular proximal search direction");
            alpha = gamma / curvature;
            add(y, z, alpha, nx);
        }
        // Neither the filtered gradient nor its projection is live during
        // the prox. A dense detector stack can hold a second volume too.
        prox.tv.prox_with_scratch(y, next->data(), 1., prox.weights, prox.iterations, prox.positive,
                                  (custom || ramp) ? filtered.data() : nullptr, ny >= nx ? residual.data() : nullptr);
        std::swap(current, next);
        if (opt.log) opt.log(calibration::fmt("Proximal step %d/%d, data step %.9g", i, opt.iterations, alpha));
        const bool visit = opt.checkpoints.requested(i);
        if (visit || i == opt.iterations) {
            // The line search predicts neither the clamped nor denoised image.
            update_residual(current->data());
            score = rms(0, ny, sum_weight);
            if (visit) {
                std::vector<float> snapshot(nx);
                current->get(snapshot.data(), nx);
                if (!opt.checkpoints.visit(i, score, std::move(snapshot))) break;
            }
        }
        if (i < opt.iterations) {
            const double next_t = .5 * (1 + std::sqrt(1 + 4 * t * t));
            directional_tv::Extrapolate step{current->data(), next->data(), y, float((t - 1) / next_t)};
            if (device == Device::CPU) vc_tomography::cpu::each(nx, step);
#ifdef VC_TOMOGRAPHY_WITH_CUDA
            else directional_tv::cuda::run(step, nx);
#endif
            t = next_t;
        }
    }
    if (current != &volume) volume.copy(current->data(), nx);
    return score;
}

JointResult joint_reconstruct(std::span<const JointScan> scans, const JointOptions& opt, const JointProximal* prox,
                              const FourierFilterSpec* response) {
    const auto count = kernel::check_joint(scans, opt);
    const auto& grid = scans.front().plan.grid();
    if (response) {
        for (const auto& s : scans)
            if (response->w != s.plan.columns() || response->h <= 0 ||
                std::size_t(response->h) != s.plan.pixels() / s.plan.views() / s.plan.columns())
                throw Error("projector: detector response shape must match every scan window");
    }
    std::unique_ptr<kernel::GradientFilter> filter;
    if (prox) {
        if (prox->tv.device() != scans.front().plan.device() || prox->tv.shape() != grid.shape)
            throw Error("projector: TV device and shape must match the voxel plans");
        if (prox->iterations < 1) throw Error("projector: expected positive TV iteration count");
    }
    if (opt.gram.steps > 1 || prox) {
        for (const auto& s : scans)
            if (s.plan.grid().slab_origins.size() > 1 || !kernel::GaussianAccess::factor(s.plan).empty())
                throw Error(prox ? "Joint TV requires voxel plans on a contiguous grid"
                                 : "Joint Gram filtering requires voxel plans on a contiguous grid");
    }
    if (opt.gram.steps > 1) filter = kernel::gauss::gram_filter(scans, grid, 1, 0, false, {}, opt);
    return kernel::solve_stack(scans, count, opt, grid, filter.get(), [&](kernel::Reconstruction& solve, double total) {
        kernel::Stacked plan(scans);
        if (response) solve.set_response(*response);
        if (prox) return solve.solve_proximal(plan, opt, total, *prox);
        return solve.solve(plan, opt, total, 0, 0, opt.checkpoints);
    });
}

}  // namespace vc_tomography::projection
