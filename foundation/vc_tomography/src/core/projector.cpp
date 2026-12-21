#include <mutex>
#include <algorithm>
#include <limits>
#include <numbers>
#include "cpu/each.hpp"
#include "common/projector_backend.hpp"
#include "common/projector_plan.hpp"
#include "common/projector_fourier.hpp"
#include "common/device_array.hpp"
#include "common/block_spectra_core.hpp"
#include "common/staged.hpp"

namespace vc_tomography::projection {
namespace cpu = kernel::cpu;
#ifdef VC_TOMOGRAPHY_WITH_CUDA
namespace cuda = kernel::cuda;
#endif

namespace {
// Height at the point of closest approach to the rotation axis. The
// calibrated line includes row time, distortion and the frame's own pose.
double crossing_height(const Line& l) {
    const auto& d = l.direction;
    const auto& p = l.point;
    const double z = p[2] - d[2] * ((d[0] * p[0] + d[1] * p[1]) / (d[0] * d[0] + d[1] * d[1]));
    if (!std::isfinite(z)) throw Error("projector: residual grouping needs a transverse beam");
    return z;
}

Detector group_windows(const Acquisition& a, const Geometry& g, const Detector& d, std::size_t size,
                       double max_angle, double max_height) {
    using std::numbers::pi;
    const auto& first = d.views.front();
    const auto& encoder = a.scans[first.scan].stretches[first.stretch].course.angle_deg;
    const double dr = (d.rows - 1) * d.row_step * .5, dc = (d.cols - 1) * d.col_step * .5;
    auto centers = d.views;
    for (std::size_t i = 0; i < centers.size(); ++i) {
        auto& v = centers[i];
        if (v.scan != first.scan || v.stretch != first.stretch || v.col != first.col ||
            (i && v.frame <= centers[i - 1].frame))
            throw Error("projector: group ordered frames with one column origin on one scan and stretch");
        v.row += dr;
        v.col += dc;
    }
    const auto lines = rays(a, g, centers);
    const auto angle = [](const Line& l) { return std::atan2(l.direction[1], l.direction[0]); };
    std::vector<double> heights;
    std::vector<View> selected;
    Detector result = d;
    result.views.clear();
    for (std::size_t start = 0; start < centers.size(); start += size) {
        const auto end = std::min(start + size, centers.size());
        // Encoder angles are unwrapped. Include intervening frames even
        // when a held-out exposure creates a gap in the training sequence.
        double travel = 0;
        for (int j = centers[start].frame; j < centers[end - 1].frame; ++j)
            travel += std::abs(encoder[j + 1] - encoder[j]);
        if (!(travel * (pi / 180.) <= max_angle)) throw Error("projector: residual group exceeds angle span");
        const double theta = angle(lines[start]), z = crossing_height(lines[start]);
        const auto delta = [&](std::size_t i) { return std::remainder(angle(lines[i]) - theta, 2 * pi); };
        double sum = 0, rise = 0, lo = 0, hi = 0, bottom = z, top = z;
        for (std::size_t i = start; i < end; ++i) {
            const double t = delta(i), h = crossing_height(lines[i]);
            sum += t;
            rise += h - z;
            lo = std::min(lo, t);
            hi = std::max(hi, t);
            bottom = std::min(bottom, h);
            top = std::max(top, h);
        }
        if (!(hi - lo <= max_angle)) throw Error("projector: calibrated group exceeds angle span");
        if (!(top - bottom <= max_height)) throw Error("projector: residual group exceeds height span");
        const double mean = sum / double(end - start);
        auto best = start;
        for (auto i = start + 1; i < end; ++i)
            if (std::abs(delta(i) - mean) < std::abs(delta(best) - mean)) best = i;
        result.views.push_back(d.views[best]);
        selected.push_back(centers[best]);
        heights.push_back(z + rise / double(end - start));
    }
    // Invert height in stored pixels near the observed row, re-evaluating
    // the shutter and lens model at each fractional position.
    for (int step = 0; step <= 4; ++step) {
        const auto current = rays(a, g, selected);
        bool done = true;
        for (std::size_t i = 0; i < selected.size(); ++i) {
            const double dz = heights[i] - crossing_height(current[i]);
            if (std::abs(dz) <= 1.e-6) continue;
            selected[i].row += dz;
            result.views[i].row += dz;
            done = false;
        }
        if (done) {
            kernel::check_detector(a, result);
            return result;
        }
    }
    throw Error("projector: could not match the grouped beam height");
}
}  // namespace

GroupedResiduals group_residuals(const Acquisition& a, const Geometry& g, const Detector& d,
                                 std::span<const float> residuals, int group_size,
                                 double max_angle, double max_height, Device device) {
    kernel::check_detector(a, d);
    if (residuals.size() != d.pixels() || group_size < 1 || !(max_angle >= 0 && max_angle < std::numbers::pi) ||
        !(max_height >= 0 && std::isfinite(max_height)))
        throw Error("projector: invalid residual size, group size or geometry limits");
    GroupedResiduals result;
    result.detector = group_windows(a, g, d, group_size, max_angle, max_height);
    const auto count = result.detector.pixels();
    result.values.resize(count);
    result.weights.resize(count);
    staged(device, [&](const float* v, float* out, float* w) {
        const kernel::ResidualMean f{v, out, w, d.views.size(), std::size_t(d.rows) * d.cols, std::size_t(group_size)};
        VC_TOMOGRAPHY_ON(device, run, f, count);
    }, to_device(residuals.data(), residuals.size()), from_device(result.values.data(), count),
       from_device(result.weights.data(), count));
    if (!std::all_of(result.values.begin(), result.values.end(), [](float v) { return std::isfinite(v); }))
        throw Error("projector: grouping requires finite unmasked residuals");
    return result;
}

namespace {
std::size_t slice_count(const Acquisition& acq, const Geometry& g, const Detector& detector,
                        const float* samples, const std::vector<double>& heights, std::array<double, 2> xy) {
    using namespace kernel;
    check_geometry(acq, g);
    check_detector(acq, detector);
    if (!samples || heights.empty() || !std::isfinite(xy[0]) || !std::isfinite(xy[1]) ||
        !std::all_of(heights.begin(), heights.end(), [](double v) { return std::isfinite(v); }))
        throw Error("projector: expected measurements and finite slice coordinates");
    if (detector.rows < 2 || detector.cols < 2 || detector.row_step != 1 || detector.col_step != 1 ||
        detector.col_samples != 1 || detector.row_samples != 1 || detector.time_samples != 1)
        throw Error("projector: slice rows require native windows of at least 2 by 2 with midpoint sampling");
    const auto views = detector.views.size();
    if (heights.size() > PTRDIFF_MAX / views / std::max(sizeof(SlicePlane), sizeof(float) * detector.cols))
        throw Error("projector: too many slice samples");
    return views * heights.size() * detector.cols;
}

std::vector<float> gather_rows(const Acquisition& acq, const Geometry& g, const Detector& detector,
                               const float* samples, const std::vector<double>& heights, std::array<double, 2> xy,
                               float* values, float* weights, Device device) {
    using namespace kernel;
    const auto views = detector.views.size();
    const int h = detector.rows, w = detector.cols;
    std::vector<Row> rows;
    auto rays = prepare(acq, g, Grid{}, detector, rows);
    std::vector<SlicePlane> planes(views * heights.size());
    std::vector<float> angles(planes.size());
    vc_tomography::cpu::each(planes.size(), [&](std::size_t k) {
        const auto v = k % views;
        const auto& sight = detector.views[v];
        const auto& q = g.parameters.scans[sight.scan];
        auto& p = planes[k];
        p.height = heights[k / views];
        p.first_row = (h - 1) * .5;
        // Use the direction at the centre column where this height
        // crosses the detector. The row clock also rotates the beam.
        const double col = sight.col + (w - 1) * .5;
        for (int j = 0; j < 4; ++j) {
            const int r = std::min(static_cast<int>(p.first_row), h - 2);
            const auto a = line(rays, rows[v * h + r], col);
            const auto b = line(rays, rows[v * h + r + 1], col);
            const double t = p.first_row - r;
            const double x = std::lerp(a.d[1], b.d[1], t), y = -std::lerp(a.d[0], b.d[0], t);
            const double norm = std::hypot(x, y);
            if (!(norm > 0 && std::isfinite(norm))) {
                p.c = p.s = 0;
                break;
            }
            p.c = x / norm;
            p.s = y / norm;
            p.depth = -xy[0] * p.s + xy[1] * p.c;
            const double z = std::lerp(p.intersect(a).row, p.intersect(b).row, t);
            if (!std::isfinite(z)) {
                p.c = p.s = 0;
                break;
            }
            p.first_row = std::clamp(p.first_row + (p.height - z), 0., h - 1.);
        }
        p.first_column = sight.col - q.axis - q.d[0] * p.c - q.d[1] * p.s;
        angles[k] = static_cast<float>(std::atan2(-p.s, p.c));
    });
    for (const auto& p : planes)
        if (p.c == 0 && p.s == 0) throw Error("projector: slice needs a transverse beam direction");
    staged(device, [&](const Row* r, const SlicePlane* hplanes) {
        rays.rows = r;
        const SliceGather f{rays, hplanes, samples, values, weights, views, h};
        VC_TOMOGRAPHY_ON(device, run, f, planes.size() * w);
    }, to_device(rows.data(), rows.size()), to_device(planes.data(), planes.size()));
    return angles;
}
}  // namespace

SliceRows slice_rows(const Acquisition& acq, const Geometry& g, const Detector& detector,
                     const float* samples, const std::vector<double>& heights,
                     std::array<double, 2> xy, Device device) {
    const auto count = slice_count(acq, g, detector, samples, heights, xy);
    SliceRows result;
    result.values.resize(count);
    result.weights.resize(count);
    staged(device, [&](const float* data, float* values, float* weights) {
        result.angles = gather_rows(acq, g, detector, data, heights, xy, values, weights, device);
    }, to_device(samples, detector.pixels()), from_device(result.values.data(), count),
       from_device(result.weights.data(), count));
    return result;
}

std::vector<float> slice_rows_into(const Acquisition& acq, const Geometry& g, const Detector& detector,
                                   std::span<const float> samples, const std::vector<double>& heights,
                                   std::array<double, 2> xy, std::span<float> values, std::span<float> weights,
                                   Device device) {
    const auto count = slice_count(acq, g, detector, samples.data(), heights, xy);
    if (samples.size() != detector.pixels() || values.size() != count || weights.size() != count)
        throw Error("projector: wrong slice gather array size");
    const auto overlap = [](std::span<const float> a, std::span<const float> b) {
        return block_spectra_core::overlaps(a.data(), a.size_bytes(), b.data(), b.size_bytes());
    };
    if (overlap(samples, values) || overlap(samples, weights) || overlap(values, weights))
        throw Error("projector: slice gather arrays must not overlap");
    return gather_rows(acq, g, detector, samples.data(), heights, xy, values.data(), weights.data(), device);
}

struct Projector::Impl {
    Device device;
    Grid coordinates;
    detail::Array<double> offsets;
    kernel::Lattice grid;
    kernel::Rays rays;
    std::size_t voxels, pixels, bin, views;
    detail::Array<kernel::Row> rows;
    detail::Array<kernel::Sum> sums;
    detail::Array<float> coarse;
    std::unique_ptr<kernel::spectral::Plan> spectral;
    std::vector<double> gaussian_factor;
    std::mutex scratch;

    Impl(const Acquisition& acq, const Geometry& g, Grid lattice, const Detector& d, Device dev, int xy_bin,
         const std::vector<int>& groups, int taps, bool bidirectional, const std::vector<double>& gaussian)
        : device(dev), coordinates(lattice), offsets(dev), voxels(lattice.voxels()), pixels(d.pixels()),
          bin(xy_bin), views(d.views.size()), rows(dev), sums(dev), coarse(dev) {
        if (dev == Device::CUDA && !cuda_available()) throw Error("projector: CUDA unavailable");
        if (taps != 6 && (taps != 4 || groups.empty()))
            throw Error("projector: fourier_taps must be 6, or 4 with nonempty fourier_groups");
        if (!gaussian.empty() && (groups.empty() || xy_bin != 1))
            throw Error("projector: fourier_gaussian requires Fourier groups and xy_bin=1");
        if (bidirectional && groups.empty())
            throw Error("projector: fourier_bidirectional requires nonempty fourier_groups");
        if (xy_bin < 1 || lattice.shape[1] % xy_bin || lattice.shape[2] % xy_bin)
            throw Error("projector: xy_bin must be positive and divide both transverse dimensions");
        if (bin > 1) {
            for (int i = 0; i < 2; ++i) {
                lattice.origin[i] += 0.5 * (xy_bin - 1) * lattice.spacing[i];
                lattice.spacing[i] *= xy_bin;
                lattice.shape[2 - i] /= xy_bin;
            }
            voxels = lattice.voxels();
        }
        grid = kernel::lattice(lattice, offsets);
        kernel::check_geometry(acq, g);
        kernel::check_detector(acq, d);
        std::vector<kernel::Row> host;
        rays = kernel::prepare(acq, g, lattice, d, host);
        if (!groups.empty()) {
            if (groups.size() != d.views.size()) throw Error("projector: expected one Fourier group per view");
            spectral = kernel::spectral::make(grid, rays, d.rows, groups, dev, taps, bidirectional, gaussian);
            gaussian_factor = gaussian;
        }
        rows.put(host.data(), host.size());
        rays.rows = rows.data();
    }

    std::size_t sample_stride() const {
        if (pixels > std::numeric_limits<std::size_t>::max() / sizeof(float) / rays.along / rays.across)
            throw Error("projector: sample array size overflow");
        return pixels;
    }
    void predict(const float* x, float* lines, float* intensity, bool separate = false) {
        if (!x || lines == intensity || x == lines || x == intensity)
            throw Error("projector: expected distinct volume and projection buffers");
        kernel::Forward f{grid, rays, x, lines, intensity};
        if (separate) f.sample_stride = sample_stride();
        std::unique_lock lock(scratch, std::defer_lock);
        if (device == Device::CUDA || bin > 1 || spectral) lock.lock();
        if (bin > 1) {
            coarse.ensure(voxels);
            const kernel::TransverseMean<false> mean{x, coarse.data(), std::size_t(grid.shape[0]), bin};
            VC_TOMOGRAPHY_ON(device, run, mean, voxels);
            f.volume = coarse.data();
        }
        if (spectral) {
            if (intensity) throw Error("projector: use the ray operator for transmission");
            spectral->apply(rays, f.volume, lines, false, {}, false, separate);
            return;
        }
        if (device == Device::CUDA) f.alternate = reinterpret_cast<float*>(sums.data());
        VC_TOMOGRAPHY_ON(device, project, f, pixels);
    }
    void backproject(const float* y, float* x, std::span<const float> gain = {}, bool add = false,
                     const CoarseBackground* background = nullptr, bool separate = false) {
        if (!x || !y || x == y) throw Error("projector: expected distinct volume and projection buffers");
        const auto stride = separate ? sample_stride() : 0;
        if (add && bin == 1 && !background && !spectral)
            throw Error("projector: direct accumulation requires a Fourier or binned adjoint");
        if (!spectral && !gain.empty()) throw Error("projector: line filters require Fourier groups");
        // The plan can be shared, including by Python callers without the GIL.
        const std::lock_guard lock(scratch);
        const bool expand = bin > 1 || background;
        if (expand) coarse.ensure(voxels);
        auto* dst = expand ? coarse.data() : x;
        if (spectral) spectral->apply(rays, y, dst, true, gain, add && !expand, separate);
        else {
            sums.zero(voxels);
            kernel::Adjoint op{grid, rays, y, sums.data(), 0};
            op.sample_stride = stride;
            VC_TOMOGRAPHY_ON(device, transpose, op, pixels, dst, voxels);
        }
        if (background) {
            kernel::expand_background(device, coordinates, bin, dst, x, add, *background);
        } else if (bin > 1) {
            const kernel::TransverseMean<true> spread{coarse.data(), x, std::size_t(grid.shape[0]), bin, add};
            VC_TOMOGRAPHY_ON(device, run, spread, voxels);
        }
    }
};

Projector::Projector(const Acquisition& a, const Geometry& g, const Grid& grid, const Detector& d, Device dev,
                     int xy_bin, const std::vector<int>& groups, int taps, bool bidirectional, const std::vector<double>& gaussian)
    : impl_(std::make_unique<Impl>(a, g, grid, d, dev, xy_bin, groups, taps, bidirectional, gaussian)) {}
Projector::~Projector() = default;
void Projector::forward(const float* x, float* y) const { impl_->predict(x, y, nullptr); }
int Projector::samples() const { return impl_->rays.across * impl_->rays.along; }
void Projector::forward_samples(const float* x, float* y) const { impl_->predict(x, y, nullptr, true); }
void Projector::adjoint_samples(const float* y, float* x) const {
    impl_->backproject(y, x, {}, false, nullptr, true);
}
void Projector::normal_projection(const float* weights, const std::int8_t* normals, float* y) const {
    if (!weights || !normals || !y || weights == y || static_cast<const void*>(normals) == y)
        throw Error("projector: expected weights, normals and a separate output");
    auto& p = *impl_;
    if (p.bin != 1 || p.spectral || p.grid.slab_offsets)
        throw Error("projector: normal projection requires direct rays on one unbinned grid");
    const kernel::NormalProjection f{p.grid, p.rays, weights, normals, y};
    VC_TOMOGRAPHY_ON(p.device, project, f, p.pixels);
}
void Projector::transmission(const float* x, float* y) const { impl_->predict(x, nullptr, y); }
void Projector::predict(const float* x, float* lines, float* intensity) const {
    if (!lines || !intensity) throw Error("projector: predict requires both output buffers");
    impl_->predict(x, lines, intensity);
}
void Projector::adjoint(const float* y, float* x) const { impl_->backproject(y, x); }
void Projector::filtered_backproject(const float* y, float* x, std::span<const float> gain) const {
    impl_->backproject(y, x, gain);
}
void Projector::expand_adjoint(const float* y, float* x, std::span<const float> gain, bool add,
                               const CoarseBackground* background) const {
    impl_->backproject(y, x, gain, add, background);
}
std::span<const double> kernel::GaussianAccess::factor(const Projector& p) {
    return p.impl_->gaussian_factor;
}
kernel::Rays kernel::GaussianAccess::detector(const Projector& p) {
    return p.impl_->rays;
}
kernel::Rays kernel::GaussianAccess::rays(const Projector& p) {
    if (p.uses_fourier() || p.xy_bin() != 1 || p.grid().slab_origins.size() > 1)
        throw Error("Gaussians require an unbinned ray plan on one contiguous grid");
    return p.impl_->rays;
}
Device Projector::device() const { return impl_->device; }
const Grid& Projector::grid() const { return impl_->coordinates; }
std::size_t Projector::pixels() const { return impl_->pixels; }
std::size_t Projector::views() const { return impl_->views; }
int Projector::columns() const { return impl_->rays.cols; }
int Projector::xy_bin() const { return static_cast<int>(impl_->bin); }
bool Projector::uses_fourier() const { return bool(impl_->spectral); }

}  // namespace vc_tomography::projection
