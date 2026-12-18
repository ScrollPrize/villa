#include <Eigen/Cholesky>
#include <limits>
#include <numbers>
#include <numeric>
#include "common/block_spectra_core.hpp"
#include "common/motion_core.hpp"
#include "common/projector_fourier_plan.hpp"
#include "common/projector_plan.hpp"
#include "core/projector_cgls.hpp"
#include "cpu/each.hpp"
#include "vc_tomography/block_spectra.hpp"

namespace vc_tomography::projection {
namespace kernel {
namespace {
using spectral::Complex;
using Patches = std::span<const std::array<int, 3>>;

std::array<double, 12> background_transform(const Grid& dst, const Grid& src) {
    std::array<double, 12> m{};
    for (int a = 0; a < 3; ++a) {
        const auto i = 4 * (2 - a);
        m[i + 2 - a] = dst.spacing[a] / src.spacing[a];
        m[i + 3] = (dst.origin[a] - src.origin[a]) / src.spacing[a];
    }
    if (!std::all_of(m.begin(), m.end(), [](double v) { return std::isfinite(v); }))
        throw Error("projector: non-finite background transform");
    return m;
}

// After interpolation a coarse grid has spectral images outside its
// original Nyquist rectangle. Taper only this branch of the estimator.
// A radial cutoff would also discard supported diagonal frequencies.
struct Passband {
    int pw, ph;
    std::vector<float> x, y;
};
Passband background_passband(const Grid& dst, const CoarseBackground& source) {
    const double taper = source.transition;
    const int radius = source.spatial_radius;
    if (radius < 0) throw Error("projector: negative spatial filter radius");
    if (!(taper > 0 && taper <= 1)) throw Error("projector: expected a background transition in (0, 1]");
    auto axis = [&](int a, int requested) {
        const double step = std::abs(dst.spacing[a] / source.grid.spacing[a]);
        if (!(step > 0 && step <= 1)) throw Error("projector: expected a coarser transverse background grid");
        const int size = dst.shape[2 - a];
        const double cutoff = .5 * step;
        int width = requested;
        if (!width) {
            const double count = size + 2 * std::max(double(radius), std::ceil(1 / (cutoff * taper)));
            if (count > INT_MAX / 4) throw Error("projector: background filter too large");
            width = next_smooth_power(int(count));
        }
        if (width < size || width > INT_MAX / 4)
            throw Error("projector: invalid padded background filter shape");
        if (radius > (width - size) / 2)
            throw Error("projector: padded background must cover the spatial filter radius on both sides");
        return std::pair{width, cutoff};
    };
    const auto [pw, fx] = axis(0, source.padded[1]);
    const auto [ph, fy] = axis(1, source.padded[0]);
    if (ph > INT_MAX / pw) throw Error("projector: background filter too large");
    const auto response = [taper](int n, double cutoff) {
        std::vector<float> v(n / 2 + 1);
        for (int k = 0; k <= n / 2; ++k) {
            const double f = double(k) / n / cutoff;
            const double t = std::clamp((f - (1 - taper)) / taper, 0., 1.);
            v[k] = float(.5 + .5 * std::cos(std::numbers::pi * t));
        }
        return v;
    };
    return {pw, ph, response(pw, fx), response(ph, fy)};
}

FourierFilterSpec background_filter(const Grid& dst, const Passband& band) {
    const auto& [pw, ph, x, y] = band;
    FourierFilterSpec s;
    s.h = dst.shape[1];
    s.w = dst.shape[2];
    s.ph = ph;
    s.pw = pw;
    s.pad_top = (ph - s.h) / 2;
    s.pad_left = (pw - s.w) / 2;
    s.mode = PadMode::Symmetric;
    s.filter.resize(ph * x.size());
    vc_tomography::cpu::each(ph, [&](std::size_t j) {
        const auto w = y[std::min(j, ph - j)];
        for (std::size_t k = 0; k < x.size(); ++k) s.filter[j * x.size() + k] = w * x[k];
    });
    return s;
}

// Invert just the two one-dimensional responses. Taper the outer third
// of each retained impulse and normalize its DC response.
std::vector<double> impulse(std::span<const float> response, int width, int radius) {
    std::vector<float> time(width);
    std::vector<Complex> freq(response.size());
    auto fft = spectral::cpu_fft(width, 1, 1, time.data(), freq.data());
    for (std::size_t i = 0; i < freq.size(); ++i) freq[i] = {response[i], 0.f};
    fft->inverse(freq.data(), time.data());
    std::vector<double> w(radius + 1);
    double dc = 0;
    for (int i = 0; i <= radius; ++i) {
        const double phase = std::max(0., 3. * i / (radius + 1) - 2.);
        w[i] = time[i] * (.5 + .5 * std::cos(std::numbers::pi * phase));
        dc += i ? 2 * w[i] : w[i];
    }
    if (!(dc > 0)) throw Error("projector: invalid windowed background response");
    for (auto& v : w) v /= dc;
    return w;
}

// Compose the symmetric FIR with either linear interpolation of the
// registered prior or replication of the binned adjoint. At the edges,
// reflect the FINE sample first, then map to the respective source grid.
struct StencilTable {
    detail::Array<int> first;
    detail::Array<float> weights;
    background::Stencil stencil{};

    explicit StencilTable(Device device) : first(device), weights(device) {}

    void build(int n, std::span<const double> w, int src, double step, double offset, int bin = 0) {
        const int r = int(w.size()) - 1;
        // One extra sample covers rounding at an exact integer boundary.
        const int taps = std::min(src, int(std::ceil(2. * r * std::abs(step))) + 3);
        std::vector<int> starts(n);
        std::vector<float> table(std::size_t(n) * taps);
        vc_tomography::cpu::each(n, [&](std::size_t i) {
            const int a = std::max(0, int(i) - r), b = std::min(n - 1, int(i) + r);
            const double lo = bin ? a / bin : std::floor((step > 0 ? a : b) * step + offset);
            const int start = starts[i] = int(std::clamp(lo, 0., double(src - taps)));
            auto put = [&](int j, double value) {
                if (j >= 0 && j < src) table[std::size_t(j - start) * n + i] += float(value);
            };
            for (int k = -r; k <= r; ++k) {
                const int t = pad_source_index(int(i) + k, n, PadMode::Symmetric);
                const double coefficient = w[std::abs(k)];
                if (bin) {
                    put(t / bin, coefficient / bin);
                } else {
                    const double x = t * step + offset;
                    if (!(x > -1 && x < src)) continue;
                    const int j = int(std::floor(x));
                    float pair[2];
                    block_spectra_core::resample_weights(interp_core::Linear, float(x - j), pair);
                    put(j, coefficient * pair[0]);
                    put(j + 1, coefficient * pair[1]);
                }
            }
        });
        first.put(starts.data(), starts.size());
        weights.put(table.data(), table.size());
        stencil = {weights.data(), first.data(), taps, n};
    }
};

struct SpatialFilter {
    StencilTable px, py, ux, uy;
    detail::Array<float> slice, prior, update;
    Device device;

    SpatialFilter(Device dev, const Grid& dst, const Grid& src, int bin, const Passband& band,
                  int radius, const std::array<double, 12>& m, bool with_update)
        : px(dev), py(dev), ux(dev), uy(dev), slice(dev), prior(dev), update(dev), device(dev) {
        const auto [nz, ny, nx] = dst.shape;
        const auto [sz, sy, sx] = src.shape;
        const auto x = impulse(band.x, band.pw, radius), y = impulse(band.y, band.ph, radius);
        px.build(nx, x, sx, m[10], m[11]);
        py.build(ny, y, sy, m[5], m[7]);
        if (with_update) {
            ux.build(nx, x, nx / bin, 1. / bin, 0, bin);
            uy.build(ny, y, ny / bin, 1. / bin, 0, bin);
            update.ensure(std::size_t(ny / bin) * nx);
        }
        slice.ensure(std::size_t(sy) * sx);
        prior.ensure(std::size_t(sy) * nx);
    }

    void apply(const Grid& src, const float* data, double z, const float* coarse, int bin,
               float* out, bool add, const float* subtract) {
        const auto [sz, sy, sx] = src.shape;
        const auto plane = std::size_t(sx) * sy;
        const int nx = px.stencil.length, ny = py.stencil.length;
        const double a = std::floor(z);
        const auto at = [&](double i) { return i >= 0 && i < sz ? data + std::size_t(i) * plane : nullptr; };
        float pair[2];
        block_spectra_core::resample_weights(interp_core::Linear, float(z - a), pair);
        const background::FilterZ blend{at(a), at(a + 1), pair[0], pair[1], slice.data()};
        const background::FilterX p{px.stencil, slice.data(), prior.data(), sx};
        const background::FilterX u{ux.stencil, coarse, update.data(), nx / bin};
        const background::FilterY y{py.stencil, uy.stencil, prior.data(), coarse ? update.data() : nullptr,
                                    out, nx, add, subtract};
        VC_TOMOGRAPHY_ON(device, run, blend, plane);
        VC_TOMOGRAPHY_ON(device, run, p, std::size_t(sy) * nx);
        if (coarse) VC_TOMOGRAPHY_ON(device, run, u, std::size_t(ny / bin) * nx);
        VC_TOMOGRAPHY_ON(device, run, y, std::size_t(ny) * nx);
    }
};

// Compare the reference correction with the unfiltered weighted adjoints.
// Keep only the requested spectra, never a stack of full-volume gradients.
std::vector<Complex> spectra(const Projector& plan, std::span<const float> image, Patches patches, int n) {
    const auto shape = plan.grid().shape;
    const std::size_t area = std::size_t(n) * n;
    std::vector<float> window(n), blocks(area * patches.size());
    for (int i = 0; i < n; ++i) window[i] = motion::hann(i, n);
    vc_tomography::cpu::each(patches.size(), [&](std::size_t k) {
        const auto [z, y, x] = patches[k];
        const auto* src = image.data() + (std::size_t(z) * shape[1] + y) * shape[2] + x;
        auto* dst = blocks.data() + k * area;
        double sum = 0, mass = 0;
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                const double w = double(window[i]) * window[j];
                sum += w * src[std::size_t(j) * shape[2] + i];
                mass += w;
            }
        }
        const double mean = sum / mass;
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i)
                dst[j * n + i] = float((src[std::size_t(j) * shape[2] + i] - mean) * window[i] * window[j]);
    });
    const auto device = plan.device();
    auto make = spectral::cpu_fft;
#ifdef VC_TOMOGRAPHY_WITH_CUDA
    if (device == Device::CUDA) make = spectral::cuda_fft;
#endif
    std::vector<Complex> result(patches.size() * n * (n / 2 + 1));
    // FFTW and cuFFT accept a mutable input. The patch buffer is disposable.
    staged(device, [&](float* real, Complex* freq) {
        auto fft = make(n, n, int(patches.size()), real, freq);
        fft->forward(real, freq);
    }, Staged<float, true, false>{blocks.data(), blocks.size()}, from_device(result.data(), result.size()));
    return result;
}

// One real least-squares system per annulus. Ridge is relative to each
// channel's own power so the estimate works across different length units.
std::vector<std::vector<float>> fit_gains(std::span<const JointScan> scans, std::span<const float> ref,
                                          Patches patches, int n, double ridge) {
    const auto& plan = scans.front().plan;
    const auto m = scans.size();
    std::vector<std::vector<Complex>> data;
    for (std::size_t i = 0; i < m; ++i)
        data.push_back(spectra(plan, joint_backproject(scans.subspan(i, 1)), patches, n));
    data.push_back(spectra(plan, ref, patches, n));
    const int bins = n / 2 + 2;
    std::vector<std::vector<int>> indices(bins);
    const int stride = n * (n / 2 + 1);
    for (int y = 0; y < n; ++y) {
        for (int x = 0; x <= n / 2; ++x) {
            const int k = int(std::hypot(x, std::min(y, n - y)) + .5);
            if (k < bins) indices[k].push_back(y * (n / 2 + 1) + x);
        }
    }
    Eigen::MatrixXd gain(m, bins);
    vc_tomography::cpu::each(bins, [&](std::size_t k) {
        Eigen::MatrixXd gram = Eigen::MatrixXd::Zero(m, m + 1);
        for (std::size_t i = 0; i < m; ++i) {
            for (std::size_t j = i; j <= m; ++j) {
                double value = 0;
                for (std::size_t p = 0; p < patches.size(); ++p)
                    for (int offset : indices[k]) {
                        const auto a = data[i][p * stride + offset], b = data[j][p * stride + offset];
                        value += double(a.re) * b.re + double(a.im) * b.im;
                    }
                gram(i, j) = value;
                if (j < m) gram(j, i) = value;
            }
            gram(i, i) = gram(i, i) == 0 ? 1 : gram(i, i) * (1 + ridge);
        }
        gain.col(k) = gram.leftCols(m).ldlt().solve(gram.col(m));
    });
    if (!gain.allFinite()) throw Error("projector: non-finite direct filter fit");

    std::vector<std::vector<float>> result(m);
    const auto& shape = plan.grid().shape;
    const double dc = .5 * n / std::max(shape[1], shape[2]);
    for (std::size_t i = 0; i < m; ++i) {
        // Smooth one bin in each direction. Extend as a positive-frequency
        // ramp near DC, which the patch mean removal makes unreliable.
        std::vector<double> curve(bins - 1);
        for (int j = 2; j <= n / 2; ++j)
            curve[j] = .25 * (gain(i, j - 1) + 2 * gain(i, j) + gain(i, j + 1));
        for (int j = 0; j < 2; ++j) curve[j] = .5 * std::hypot(dc, j) * curve[2];
        // Transfer the common index frequencies to this scan's binned grid.
        result[i].resize(curve.size());
        for (int j = 0; j <= n / 2; ++j) {
            const double t = double(j) / scans[i].plan.xy_bin();
            const int lo = std::min(int(t), n / 2 - 1);
            result[i][j] = float(std::lerp(curve[lo], curve[lo + 1], t - lo));
            if (!std::isfinite(result[i][j])) throw Error("projector: direct filter overflow");
        }
    }
    return result;
}

std::vector<float> predict(const Projector& plan, std::span<const float> x) {
    std::vector<float> output(plan.pixels());
    staged(plan.device(), [&](const float* src, float* dst) {
        plan.forward(src, dst);
    }, to_device(x.data(), x.size()), from_device(output.data(), output.size()));
    return output;
}

// Approximate the variation in A A^T caused by finite path lengths, tile
// overlap and uneven angle spacing. Use the same training exposures and
// weight mask for the reference and the trial forward model.
void update_weights(const JointScan& scan, std::span<const float> target, std::span<const float> estimate,
                    std::vector<float>& factors) {
    const auto device = scan.plan.device();
    const auto views = scan.plan.views();
    std::vector<WindowProducts::Terms> products(views);
    staged(device, [&](const float* y, const float* w, const float* a, const float* b, WindowProducts::Terms* out) {
        WindowProducts op{y, scan.weights.empty() ? nullptr : w, a, b, scan.values.size() / views,
                          scan.plan.columns(), out};
        VC_TOMOGRAPHY_ON(device, run, op, views);
    }, to_device(scan.values.data(), scan.values.size()), to_device(scan.weights.data(), scan.weights.size()),
       to_device(target.data(), target.size()), to_device(estimate.data(), estimate.size()),
       from_device(products.data(), products.size()));
    std::vector<double> energies;
    for (const auto& t : products) {
        if (!std::isfinite(t.energy) || !std::isfinite(t.target) || !std::isfinite(t.estimate))
            throw Error("projector: non-finite view correction");
        energies.push_back(t.energy);
    }
    const auto mid = energies.begin() + views / 2;
    std::nth_element(energies.begin(), mid, energies.end());
    for (std::size_t i = 0; i < views; ++i) {
        const auto& t = products[i];
        // Shrink low-energy windows towards a unit update and limit both
        // the per-iteration step and the cumulative change in sensitivity.
        const double bias = .08 * (t.energy + .08 * *mid);
        if (t.estimate + bias <= 0) continue;
        const double ratio = std::clamp((t.target + bias) / (t.estimate + bias), .08, 3.6);
        factors[i] = float(std::clamp(factors[i] * (1 + .93 * (ratio - 1)), .04, 4.));
    }
}
}  // namespace
// Process one fine plane at a time, keeping the spatial filter, background
// and both intermediate planes on the projector's device.
void expand_background(Device device, const Grid& dst, std::size_t bin, const float* coarse,
                       float* output, bool add, const CoarseBackground& source) {
    const auto& src = source.grid;
    if (!src.slab_origins.empty() || !dst.slab_origins.empty() || src.length_unit != dst.length_unit)
        throw Error("projector: background requires contiguous grids in the same coordinate system");
    if (source.values.empty()) throw Error("projector: missing coarse background");
    check_initial(source.values, src.voxels());
    auto m = background_transform(dst, src);
    const auto band = background_passband(dst, source);
    std::unique_ptr<FourierFilter> filter;
    std::unique_ptr<SpatialFilter> spatial;
    if (source.spatial_radius)
        spatial = std::make_unique<SpatialFilter>(device, dst, src, int(bin), band, source.spatial_radius, m,
                                                  coarse != nullptr);
    else filter = make_fourier_filter(device, background_filter(dst, band));
    const auto [nz, ny, nx] = dst.shape;
    const auto [sz, sy, sx] = src.shape;
    const auto plane = std::size_t(ny) * nx, small = plane / bin / bin;
    const int interp = resample_interp_from_name("linear");
    detail::Array<float> prior(device), temp(device);
    const bool resample = !spatial || source.correction_only;
    if (resample) prior.ensure(plane);
    if (add && !spatial) temp.ensure(plane);
    staged(device, [&](const float* data) {
        const double start = m[3];
        for (int z = 0; z < nz; ++z) {
            m[3] = std::fma(z, m[0], start);
            if (!std::isfinite(m[3])) throw Error("projector: non-finite background height");
            if (resample) {
                if (device == Device::CPU)
                    vc_tomography::cpu::resample_affine(data, sz, sy, sx, m.data(), prior.data(), 1, ny, nx, interp);
#ifdef VC_TOMOGRAPHY_WITH_CUDA
                else vc_tomography::cuda::resample_affine(data, sz, sy, sx, m.data(), prior.data(), 1, ny, nx, interp);
#endif
            }
            auto* out = output + z * plane;
            const auto* update = coarse ? coarse + z * small : nullptr;
            if (spatial) {
                spatial->apply(src, data, m[3], update, int(bin), out, add,
                               source.correction_only ? prior.data() : nullptr);
                continue;
            }
            auto* part = add ? temp.data() : out;
            if (update) {
                const TransverseMean<true> spread{update, part, std::size_t(nx) / bin, bin};
                VC_TOMOGRAPHY_ON(device, run, spread, small);
                VC_TOMOGRAPHY_ON(device, add_scaled, part, prior.data(), 1.f, plane);
            }
            filter->apply(update ? part : prior.data(), part, 1);
            if (source.correction_only) VC_TOMOGRAPHY_ON(device, add_scaled, part, prior.data(), -1.f, plane);
            if (add) VC_TOMOGRAPHY_ON(device, add_scaled, out, part, 1.f, plane);
        }
    }, to_device(source.values.data(), source.values.size()));
}

// The second forward projection uses the correction alone. Restore the
// already validated prior only when a physical volume was requested.
void add_background(Device device, const Grid& dst, float* output, const CoarseBackground& source) {
    const auto m = background_transform(dst, source.grid);
    const auto [nz, ny, nx] = dst.shape;
    const auto [sz, sy, sx] = source.grid.shape;
    const int interp = resample_interp_from_name("linear");
    staged(device, [&](const float* data) {
        if (device == Device::CPU)
            vc_tomography::cpu::add_resampled(data, sz, sy, sx, m.data(), output, nz, ny, nx, interp);
#ifdef VC_TOMOGRAPHY_WITH_CUDA
        else vc_tomography::cuda::add_resampled(data, sz, sy, sx, m.data(), output, nz, ny, nx, interp);
#endif
    }, to_device(source.values.data(), source.values.size()));
}
}  // namespace kernel

BackprojectionModel fit_backprojection(std::span<const JointScan> scans, std::span<const float> reference,
                                       std::span<const std::array<int, 3>> patches, int side,
                                       int updates, double regularization) {
    if (scans.empty() || patches.empty() || side < 8 || side % 2 || side > INT_MAX / side ||
        patches.size() > std::size_t(INT_MAX / side / side) || updates < 0 ||
        !(regularization > 0 && std::isfinite(regularization)))
        throw Error("projector: invalid direct calibration settings");
    const auto& plan = scans.front().plan;
    const auto& grid = plan.grid();
    if (reference.empty()) throw Error("projector: missing reference correction");
    kernel::check_initial(reference, grid.voxels());
    for (const auto& [z, y, x] : patches)
        if (z < 0 || z >= grid.shape[0] || y < 0 || y > grid.shape[1] - side || x < 0 || x > grid.shape[2] - side)
            throw Error("projector: calibration patch outside volume");
    BackprojectionModel result;
    for (const auto& s : scans) {
        if (!s.plan.uses_fourier() || s.plan.device() != plan.device() || s.plan.grid().shape != grid.shape)
            throw Error("projector: fit requires Fourier plans on a common device and volume shape");
        result.view_weights.emplace_back(s.plan.views(), 1.f);
    }
    result.gains = kernel::fit_gains(scans, reference, patches, side, regularization);
    if (updates > 0) {
        std::vector<std::vector<float>> targets;
        for (const auto& s : scans) targets.push_back(kernel::predict(s.plan, reference));
        for (int k = 0; k < updates; ++k) {
            const auto x = joint_backproject(scans, result.gains, result.view_weights);
            for (std::size_t i = 0; i < scans.size(); ++i)
                kernel::update_weights(scans[i], targets[i], kernel::predict(scans[i].plan, x), result.view_weights[i]);
        }
    }
    return result;
}

SplitFilter split_backprojection_filter(std::span<const float> gain, int width, double detector_pitch,
                                        double voxel_pitch, double knee, std::span<const double> factors) {
    if (gain.size() < 2 || (!factors.empty() && factors.size() != gain.size()) ||
        width < 1 || width > std::numeric_limits<int>::max() / 2)
        throw Error("projector: invalid split filter dimensions");
    const auto ramp = [knee](double pitch) {
        if (!(pitch > 0 && std::isfinite(pitch) && knee > 0 && std::isfinite(knee)))
            throw Error("projector: expected positive finite pitches and knee");
        const double end = .5 / pitch / knee;
        if (!std::isfinite(end) || end > std::numeric_limits<float>::max())
            throw Error("projector: split filter overflow");
        return [end](std::size_t i, std::size_t n) { return std::hypot(1., end * i / n); };
    };
    const auto row = ramp(detector_pitch), line = ramp(voxel_pitch);
    SplitFilter result;
    result.line_gain.resize(gain.size());
    result.detector_gain.resize(std::size_t(width) + 1);
    for (std::size_t i = 0; i < gain.size(); ++i) {
        const double multiplier = factors.empty() ? 1. : factors[i];
        const double x = gain[i] * multiplier / line(i, gain.size() - 1);
        if (!std::isfinite(x) || std::abs(x) > std::numeric_limits<float>::max())
            throw Error("projector: non-finite split filter gain");
        result.line_gain[i] = float(x);
    }
    for (std::size_t i = 0; i < result.detector_gain.size(); ++i)
        result.detector_gain[i] = float(row(i, width));
    return result;
}

ProjectionGainFit fit_projection_gains(std::span<const double> sparse, std::span<const double> dense,
                                       std::optional<double> sparse_weight, double regularization,
                                       std::optional<double> dense_limit) {
    using Eigen::MatrixXd;
    using Eigen::VectorXd;
    const auto n = static_cast<std::size_t>(std::sqrt(double(sparse.size())));
    if (n < 2 || n * n != sparse.size() || sparse.size() != dense.size())
        throw Error("projector: expected two equally sized square Gram matrices with at least one component");
    if (!(regularization > 0 && std::isfinite(regularization)) ||
        (sparse_weight && !(*sparse_weight >= 0 && *sparse_weight <= 1)))
        throw Error("projector: expected positive regularization and a sparse weight in [0, 1]");
    if (dense_limit && (sparse_weight || *dense_limit < 0 || !std::isfinite(*dense_limit)))
        throw Error("projector: dense_limit must be finite, nonnegative and used without a fixed sparse weight");
    const Eigen::Index m = n - 1;
    const double tol = 64 * double(n) * std::numeric_limits<double>::epsilon();
    const auto gram = [&](std::span<const double> data) -> MatrixXd {
        const Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> a(data.data(), n, n);
        const double scale = a.cwiseAbs().maxCoeff();
        if (!a.allFinite() || (a - a.transpose()).cwiseAbs().maxCoeff() > tol * scale)
            throw Error("projector: expected finite symmetric Gram matrices");
        MatrixXd g = .5 * a + .5 * a.transpose();
        if (scale > 0) {
            // A rank-deficient Gram is valid. Apply the roundoff allowance
            // only to this test, never to the fitted system or its scores.
            MatrixXd check = g / scale;
            check.diagonal().array() += tol;
            if (check.llt().info() != Eigen::Success)
                throw Error("projector: expected positive semidefinite Gram matrices");
        }
        return g;
    };
    const auto h = gram(sparse), l = gram(dense);
    const auto error = [](const VectorXd& x, const MatrixXd& g) {
        const double value = x.dot(g * x);
        if (!std::isfinite(value)) throw Error("projector: non-finite gain fit");
        return std::max(0., value);
    };
    // At zero budget the positive penalty forces every gain to exactly
    // one. A triangular solve can miss that point by a single ulp.
    if (dense_limit && *dense_limit == 0.) {
        const VectorXd x = VectorXd::Ones(n);
        if (error(x, l) != 0.) throw Error("projector: infeasible dense_limit for this filter basis");
        const bool inactive = (h.bottomRows(m) * x).isZero(0.);
        return {std::vector<double>(m, 1.), inactive ? 1. : 0., {error(x, h), 0.}};
    }
    const auto solve = [&](double t) {
        MatrixXd q = t * h + (1 - t) * l;
        q.diagonal().tail(m).array() += regularization;
        const Eigen::LLT<MatrixXd> factor(q.bottomRightCorner(m, m));
        if (factor.info() != Eigen::Success || !q.allFinite())
            throw Error("projector: ill-conditioned gain fit, check scaling and regularization");
        VectorXd x(n);
        x[0] = 1;
        x.tail(m) = factor.solve(VectorXd::Constant(m, regularization) - q.col(0).tail(m));
        return ProjectionGainFit{{x.data() + 1, x.data() + n}, t, {error(x, h), error(x, l)}};
    };
    if (sparse_weight) return solve(*sparse_weight);

    // At the weighted minimum, increasing t can only decrease the regularized
    // sparse loss and increase the regularized dense loss. For a dense limit
    // keep the largest feasible t. Its Lagrange multiplier is (1-t)/t.
    // Otherwise find a zero of the derivative of the minimized weighted
    // objective, i.e. the difference between the two losses.
    const auto feasible = [&](const ProjectionGainFit& fit) {
        const auto [a, b] = fit.squared_errors;
        if (!dense_limit) return a >= b;
        double loss = b;
        for (double x : fit.gains) loss = std::fma(regularization, (x - 1) * (x - 1), loss);
        return loss <= *dense_limit;
    };
    auto left = solve(0.);
    if (dense_limit) {
        if (!feasible(left)) throw Error("projector: infeasible dense_limit for this filter basis");
    } else if (left.squared_errors[0] <= left.squared_errors[1]) return left;
    auto right = solve(1.);
    if (feasible(right)) return right;
    for (;;) {
        const double t = std::midpoint(left.sparse_weight, right.sparse_weight);
        if (t == left.sparse_weight || t == right.sparse_weight) break;
        auto fit = solve(t);
        if (!dense_limit && fit.squared_errors[0] == fit.squared_errors[1]) return fit;
        (feasible(fit) ? left : right) = std::move(fit);
    }
    if (dense_limit) return left;
    const auto gap = [](const ProjectionGainFit& fit) {
        return std::abs(fit.squared_errors[0] - fit.squared_errors[1]);
    };
    return gap(left) < gap(right) ? left : right;
}
}  // namespace vc_tomography::projection
