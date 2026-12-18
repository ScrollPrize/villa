#include "common/projector_fourier_plan.hpp"
#include <numbers>

namespace vc_tomography::projection::kernel::spectral {
namespace {
constexpr double pi = std::numbers::pi;

// Compact Kaiser-Bessel interpolation. Evaluate I0 and its first two
// derivatives with respect to the squared argument by the same series,
// including the finite limiting values at both ends of the support.
Weight kernel_weight(double t, double radius, double beta) {
    const double a = beta * beta / 4;
    const double u = a * (1 - t * t / (radius * radius));
    const double scale = beta / (2 * radius * std::sinh(beta));
    double value = 0, slope = 0, curvature = 0;
    for (int j = 32; j >= 1; --j) {
        const double inverse = 1. / (j * j);
        curvature = (curvature * u + 2 * slope) * inverse;
        slope = (slope * u + value) * inverse;
        value = 1 + value * u * inverse;
    }
    const double du = -2 * t * a / (radius * radius);
    return {float(scale * value), float(scale * slope * du),
            float(scale * (curvature * du * du - 2 * a * slope / (radius * radius)))};
}

int even_size(double size) {
    if (size > INT_MAX / 4) throw Error("projector: Fourier grid too large");
    return 2 * next_smooth_power(std::max(16, int(std::ceil(size * .5))));
}
void deapodize(std::vector<float>& weights, int size, int padded, double radius, double beta) {
    for (int i = 0; i < size; ++i) {
        const double f = 2 * pi * radius * (i - size / 2) / padded;
        const double z = std::sqrt(beta * beta - f * f);
        weights.push_back(float(z * std::sinh(beta) / (beta * std::sinh(z))));
    }
}

// A polar line and its spatial inverse must use matching windows, whether
// the input comes from a detector scatter or an already rebinned row.
double prepare_grid(Geometry& f, int nx, int ny, int taps, double pixel_step = 1) {
    f.taps = taps;
    const double radius = .5 * taps;
    const double beta = taps == 4 ? 7.65 : 12.25;
    const double padding = taps == 4 ? 1.375 : 1.5;
    auto& p = f.layout;
    p.mx = even_size(padding * nx);
    p.my = even_size(padding * ny);
    if (p.mx > INT_MAX / p.my) throw Error("projector: Fourier plane is too large");
    deapodize(f.window, nx, p.mx, radius, beta);
    deapodize(f.window, ny, p.my, radius, beta);
    double peak = 0;
    for (int i = 0; i <= fractions; ++i)
        for (int j = 0; j < taps; ++j) {
            const Weight w = kernel_weight(double(i) / fractions - (j + 1 - taps / 2), radius, beta);
            f.table.push_back(w);
            peak = std::max(peak, double(std::max({std::abs(w.value),std::abs(w.slope),std::abs(w.curvature)})));
        }
    // The longest transverse frequency interval crossing a kernel is its diagonal.
    // A finer canvas contracts a polar line by pixel_step, so more samples
    // per view can accumulate in any one bin of the integer scatter.
    const double hits = 2 + std::min(double(p.nu), std::sqrt(2.) * taps * p.nu /
                                                    (std::min(p.mx, p.my) * pixel_step));
    return 8 * hits * p.groups * peak * peak;
}

// The admissible set of beam directions is a convex cone. For an affine
// detector row it suffices to check its endpoints. Nonlinear distortion
// can bend the interior outside this cone even with coincident endpoints.
void check_row(const Rays& rays, const Row& row, const Direction& a, int sign) {
    const double first = row.col - .5 * rays.step;
    const double last = row.col + (rays.cols - .5) * rays.step;
    double bend = 0;
    if (rays.divergence != 0 && rays.power > 1) {
        const double x = std::max(std::abs(first - rays.c0), std::abs(last - rays.c0)) / std::abs(rays.cs);
        // Bound the distance of each nonlinear term from its chord by
        // twice the maximum absolute monomial over this interval.
        double power = x;
        for (int i = 2; i <= rays.power; ++i) {
            power *= x;
            for (int k = 0; k < 3; ++k)
                bend += power * (std::abs(row.eu[i] * row.dx[k]) + std::abs(row.ev[i] * row.dy[k]));
        }
        bend *= 2 * std::abs(rays.divergence);
    }
    const auto inside = [&](double col, double margin) {
        const auto v = line(rays, row, col);
        const double dl = sign * (a.c * v.d[1] - a.s * v.d[0]);
        const double du = a.c * v.d[0] + a.s * v.d[1];
        const double drift = std::abs(a.shear_l) * (std::abs(v.d[2]) + margin);
        const double slope = std::hypot(du - a.shear_u * v.d[2], v.d[2]) + (1 + std::abs(a.shear_u)) * margin;
        return std::isfinite(dl) && dl > margin && 2 * drift <= dl - margin &&
               a.h * slope <= 2 * (dl - margin - drift);
    };
    if (inside(first, bend) && inside(last, bend)) return;
    // The conservative bound is inconclusive. Test the actual quadrature.
    for (int j = 0; j < rays.cols; ++j) {
        for (int i = 0; i < rays.across; ++i) {
            const double offset = (i + .5) / rays.across - .5;
            if (!inside(std::fma(j + offset, rays.step, row.col), 0))
                throw Error("projector: rays diverge too far for Fourier groups");
        }
    }
}
std::unique_ptr<Plan> build(Lattice g, const Geometry& f, Device device) {
#ifdef VC_TOMOGRAPHY_WITH_CUDA
    if (device == Device::CUDA) return make_cuda(g,f);
#else
    (void)device;
#endif
    return make_cpu(g,f);
}
}  // namespace

std::vector<float> sample_gain(std::span<const float> gain, std::size_t bins) {
    if (bins < 2 || gain.size() < 2 ||
        !std::all_of(gain.begin(), gain.end(), [](float v) { return std::isfinite(v); }))
        throw Error("projector: expected at least two finite Fourier gains");
    std::vector<float> samples(bins);
    for (std::size_t i = 0; i < bins; ++i) {
        const double t = double(i) * (gain.size() - 1) / (bins - 1);
        const auto j = std::min(std::size_t(t), gain.size() - 2);
        samples[i] = float(std::lerp(double(gain[j]), double(gain[j + 1]), t - j));
    }
    return samples;
}

std::unique_ptr<Plan> make_slice(int columns, int views, Device device, int taps, int nx, int ny,
                                 int canvas, double pixel_step) {
    if (columns < 1 || views < 1 || nx < 1 || ny < 1 || nx > canvas || ny > canvas ||
        !(pixel_step > 0 && pixel_step <= 1) || (taps != 4 && taps != 6))
        throw Error("projector: invalid parallel slice grid");
    Geometry f;
    f.canvas = canvas;
    f.columns = columns;
    // Allow off-center crops anywhere on the canvas, including points
    // outside the measured disc. Zero-pad the row past the furthest corner.
    f.layout.nu = even_size(std::sqrt(2.) * columns + 16);
    if (views > INT_MAX / f.layout.nu) throw Error("projector: too many parallel views");
    f.layout.groups = views;
    f.spectral_bound = prepare_grid(f, nx, ny, taps, pixel_step);
    // For a parallel canvas the value at its center is the sum of the
    // central detector samples. Make each truncated stencil sum to one,
    // including the DC and Nyquist bins. The 3D operator uses derivatives
    // of the original window and retains its original normalization.
    double max_gain = 1;
    for (int i = 0; i <= fractions; ++i) {
        auto* row = f.table.data() + i * taps;
        double sum = 0;
        for (int j = 0; j < taps; ++j) sum += row[j].value;
        max_gain = std::max(max_gain, 1. / sum);
        for (int j = 0; j < taps; ++j) row[j].value = float(row[j].value / sum);
    }
    f.spectral_bound *= max_gain * max_gain;
    Lattice g{};
    g.shape[0] = nx;
    g.shape[1] = ny;
    g.shape[2] = 1;
    g.spacing[0] = g.spacing[1] = pixel_step;
    g.stride[2] = std::size_t(nx) * ny;
    return build(g,f,device);
}

std::unique_ptr<Plan> make(const Lattice& g, const Rays& rays, int rows, const std::vector<int>& groups, Device device,
                           int taps, bool bidirectional, const std::vector<double>& gaussian) {
    if (g.slab_offsets) throw Error("projector: Fourier mode requires a contiguous slab");
    Geometry f;
    auto& p = f.layout;
    const int nx = g.shape[0], ny = g.shape[1];
    double xx = 0, xy = 0, yy = 0, sx = 0, sy = 0;
    double length = std::hypot(nx,ny) + 16;
    if (!gaussian.empty()) {
        const auto& l = gaussian;
        if (l.size() != 6 || !(l[0] > 0 && l[2] > 0 && l[5] > 0) ||
            !std::all_of(l.begin(), l.end(), [](double x) { return std::isfinite(x); }))
            throw Error("projector: fourier_gaussian requires a finite lower factor with positive diagonal");
        // Condition on height. The XY density at dz has a fixed covariance
        // S, a translated centre (sx,sy)*dz and a scalar axial envelope.
        p.sigma_z = std::hypot(l[3], l[4], l[5]);
        const double z2 = p.sigma_z * p.sigma_z;
        sx = l[0] * l[3] / z2;
        sy = (l[1] * l[3] + l[2] * l[4]) / z2;
        xx = l[0]*l[0] - sx*sx*z2;
        xy = l[0]*l[1] - sx*sy*z2;
        yy = l[1]*l[1] + l[2]*l[2] - sy*sy*z2;
        const double major = .5 * (xx + yy + std::hypot(xx - yy, 2*xy));
        const double det_root = l[0] * l[2] * l[5] / p.sigma_z;
        if (!(det_root >= .45 * std::sqrt(major) && major > 0 && std::isfinite(major) && std::isfinite(z2)))
            throw Error("projector: fourier_gaussian requires conditional XY widths of at least 0.45 grid steps");
        length = radial_rate * (length + 12 * std::sqrt(major));
        // The radial inverse transform has a step of 1/radial_rate.
        p.area = float(radial_rate * 2 * pi * det_root);
    }
    p.nu = even_size(length);
    p.rows = rows;
    for (int id : groups) {
        if (id < 0 || std::size_t(id) >= groups.size() || id >= INT_MAX / 3)
            throw Error("projector: invalid Fourier group number");
        p.groups = std::max(p.groups, id + 1);
    }
    if (3 * p.groups > INT_MAX / p.nu) throw Error("projector: too many Fourier groups");
    const double bound = prepare_grid(f, nx, ny, taps);
    f.groups = groups;
    f.directions.resize(p.groups);
    std::vector<std::size_t> sizes(p.groups);
    std::vector<int> signs(groups.size(), 1);
    const auto stride = std::size_t(rows) * rays.along;
    for (std::size_t i = 0; i < groups.size(); ++i) {
        const auto& r = rays.rows[i * stride + stride / 2];
        const auto v = line(rays, r, r.col + .5 * (rays.cols - 1) * rays.step);
        auto& q = f.directions[groups[i]];
        // The two traversals of a transverse Fourier line carry the same
        // spectrum in reverse order. Orient only the group mean. Depth
        // still uses the signed slope of the actual ray, including its Z.
        if (bidirectional && q.c * v.d[1] - q.s * v.d[0] < 0) signs[i] = -1;
        const double length = signs[i] * std::hypot(v.d[0],v.d[1]);
        q.c += v.d[1] / length;
        q.s -= v.d[0] / length;
        sizes[groups[i]] += std::size_t(rows) * rays.cols;
    }
    double derivative = 0, envelope_bound = 1;
    for (auto& q : f.directions) {
        const double length = std::hypot(q.c,q.s);
        if (!(length > 0 && std::isfinite(length))) throw Error("projector: empty or degenerate Fourier group");
        q.c /= length;
        q.s /= length;
        q.h = .4 * (std::abs(q.s) * nx + std::abs(q.c) * ny);
        q.ax = float(-q.s * p.mx / (2 * pi * q.h));
        q.ay = float(q.c * p.my / (2 * pi * q.h));
        if (p.area) {
            q.shear_u = q.c*sx + q.s*sy;
            q.shear_l = q.c*sy - q.s*sx;
            const double uu = q.c*q.c*xx + 2*q.c*q.s*xy + q.s*q.s*yy;
            const double ul = q.c*q.s*(yy-xx) + (q.c*q.c-q.s*q.s)*xy;
            const double ll = q.s*q.s*xx - 2*q.c*q.s*xy + q.c*q.c*yy;
            q.exponent = float(-2*pi*pi*uu);
            q.slope = float(-2*pi*ul/q.h);
            q.curvature = float(-ll/(q.h*q.h));
            const double b = .5 * radial_rate * std::abs(q.slope);
            envelope_bound = std::max(envelope_bound, 1 + 2*b + b*b + std::abs(q.curvature));
        }
        derivative = std::max(derivative, double(std::abs(q.ax) + std::abs(q.ay)));
    }
    for (std::size_t i = 0; i < groups.size() * stride; ++i)
        check_row(rays, rays.rows[i], f.directions[groups[i / stride]], signs[i / stride]);
    // Conservative scale for fixed-order-independent signed sums.
    const double step_bound = 1 + 2 / (.4 * std::min(nx, ny));
    const double spacing = std::hypot(g.spacing[0], g.spacing[1], g.spacing[2]);
    f.detector_bound = g.unit * spacing * step_bound / p.nu * *std::max_element(sizes.begin(),sizes.end());
    f.spectral_bound = bound * (1 + derivative + 2 * derivative * derivative);
    if (p.area) {
        // Allow for tilted depth planes and repeated visits to the
        // periodic coefficient spectrum on each oversampled line.
        f.detector_bound *= 2 * (1 + std::abs(sx) + std::abs(sy));
        f.spectral_bound *= (2 * radial_rate + 1) * p.area * envelope_bound;
    }
    return build(g,f,device);
}
}  // namespace vc_tomography::projection::kernel::spectral
