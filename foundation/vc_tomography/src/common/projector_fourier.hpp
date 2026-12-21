#pragma once

#include "common/projector_core.hpp"
#include "common/device_array.hpp"
#include <memory>
#include <span>

namespace vc_tomography::projection::kernel::spectral {

// Equally spaced from DC through Nyquist on the detector grid.
std::vector<float> sample_gain(std::span<const float> gain, std::size_t bins);

// A direction shared by a bundle of nearly parallel rays. The in-plane
// coordinate u is along (c,s), depth l along (-s,c), both centred on the grid.
// h is the distance to the two outer depth samples used for this direction.
struct Direction {
    double c, s, h;
    float ax, ay;
    double shear_u = 0, shear_l = 0;
    float exponent = 0, slope = 0, curvature = 0;
};
constexpr int radial_rate = 4;

constexpr int fractions = 16384;
struct Weight { float value, slope, curvature; };
struct Complex { float re, im; };
// Apply the inverse response on the polar lines while they are already in
// frequency space. A common scalar gain commutes with the depth moments.
struct FilterLines {
    Complex* data;
    const float* gain;
    int width;
    HR_HD void operator()(std::size_t i) const {
        const float scale = gain[i % width];
        data[i] = {data[i].re * scale, data[i].im * scale};
    }
};
struct Extent { int first, last; };
// A completed, ramp-filtered mosaic row already lies on a regular detector
// grid. Shift its center to the FFT origin, with zero support outside the row.
struct CenterRows {
    const float* rows;
    float* padded;
    int cols, nu;
    float scale;
    HR_HD void operator()(std::size_t i) const {
        const int j = i % nu;
        const int u = (j < nu / 2 ? j : j - nu) + cols / 2;
        padded[i] = u < 0 || u >= cols ? 0.f : rows[(i / nu) * cols + u] * scale;
    }
};
// Only translate the origin of the output grid. Keep the entire measured
// detector line, its spacing and its zero padding. The inverse DFT then
// evaluates the same trigonometric sum at positions relative to that origin.
struct ShiftOrigin {
    Complex* lines;
    const Direction* directions;
    int nu, dx, dy;
    HR_HD void operator()(std::size_t i) const {
        const int width = nu / 2 + 1;
        const auto& d = directions[i / width];
        const double offset = dx * d.c + dy * d.s;
        const double phase = (2. * 3.14159265358979323846 / nu) * (i % width) * offset;
        const double c = ::cos(phase), s = ::sin(phase);
        const auto z = lines[i];
        lines[i] = {float(c * z.re - s * z.im), float(s * z.re + c * z.im)};
    }
};
struct Layout {
    int mx, my, nu, groups, rows;
    const int* index;
    const Direction* dir;
    const float* window;
    const Weight* table;
    const Extent* reach;
    double sigma_z = 0;
    float area = 0;
};

// Pad with the voxel at floor(N/2) at the FFT origin. Undo the spatial
// envelope of the gridding kernel on the way in and on the way out.
template <bool Transpose>
struct Plane {
    Layout p;
    int nx, ny;
    const float* in;
    float* out;
    bool add = false;
    // Canvas crops use the full transform and the same deapodization weights.
    int x0 = 0, y0 = 0, width = nx;
    HR_HD void operator()(std::size_t i) const {
        const int x = x0 + i % width, y = y0 + i / width;
        const int u = x - nx / 2, v = y - ny / 2;
        const std::size_t k = std::size_t(v < 0 ? v + p.my : v) * p.mx + (u < 0 ? u + p.mx : u);
        const float w = p.window[x] * p.window[nx + y];
        const float value = hd::mul(in[Transpose ? k : i], w);
        auto& dst = out[Transpose ? i : k];
        dst = Transpose && add ? hd::add(dst, value) : value;
    }
};

struct Depth {
    double origin, inv;
    HR_HD Depth(const Direction& a, const Lattice& g, const Ray& r) {
        const double px = r.p[0] - g.shape[0] / 2, py = r.p[1] - g.shape[1] / 2;
        origin = a.c * py - a.s * px;
        inv = 1 / (a.c * r.d[1] - a.s * r.d[0]);
    }
    HR_HD double parameter(double depth) const { return (depth - origin) * inv; }
};

// Bound the actual sample heights for the whole row, including all gates
// and distorted columns. Height is affine along each ray, so its extrema
// are at the two outer depth samples. Include both neighbours of the tent.
struct RowExtent {
    Layout p;
    Lattice grid;
    Rays rays;
    Extent* out;
    HR_HD void operator()(std::size_t row) const {
        const auto& a = p.dir[p.index[row / p.rows]];
        double lo = grid.shape[2], hi = -1;
        for (int j = 0; j < rays.cols; ++j) {
            for (int s = 0; s < rays.across * rays.along; ++s) {
                const Ray r = subray(rays, row * rays.cols + j, s);
                const Depth beam(a, grid, r);
                const double l = ::fma(beam.parameter(-a.h), r.d[2], r.p[2]);
                const double h = ::fma(beam.parameter(a.h), r.d[2], r.p[2]);
                lo = ::fmin(lo, ::fmin(l, h));
                hi = ::fmax(hi, ::fmax(l, h));
            }
        }
        // check_row bounds the shear correction to the axial distance
        // by a factor of 1.5. Include the full six-sigma neighbourhood.
        const double margin = 9 * p.sigma_z;
        out[row] = {int(::floor(::fmax(0., lo - margin))),
                    int(::ceil(::fmin(grid.shape[2] - 1., hi + margin)))};
    }
};

// Each calibrated subray intersects the three transverse planes at its
// own column and height. Scatter and gather use the same two tent weights.
// The 1/nu here normalizes the unscaled 1D inverse FFT in the forward path.
template <bool Transpose, bool Gaussian = false, bool Separate = false>
struct DetectorOp {
    Layout p;
    Lattice grid;
    Rays rays;
    int z;
    const float* input;
    float* output;
    Sum* sums;
    double unit;
    std::size_t sample_stride = 0;

    HR_HD void operator()(std::size_t i) const {
        const auto row = i / rays.cols;
        if (p.reach && (z < p.reach[row].first || z > p.reach[row].last)) return;
        const auto group = p.index[row / p.rows];
        const auto& a = p.dir[group];
        const int samples = rays.across * rays.along;
        double total = 0;
        for (int k = 0; k < samples; ++k) {
            // Separate samples share the image and line FFTs. Only the
            // last gather (or the first scatter of its transpose) changes.
            const auto pixel = Separate ? i + k * sample_stride : i;
            if constexpr (Separate) total = 0;
            const Ray r = subray(rays, i, k);
            const double px = r.p[0] - grid.shape[0] / 2, py = r.p[1] - grid.shape[1] / 2;
            const Depth beam(a, grid, r);
            const double u0 = a.c * px + a.s * py, du = a.c * r.d[0] + a.s * r.d[1];
            double norm2 = 0;
            for (int j = 0; j < 3; ++j) {
                const double v = grid.spacing[j] * r.d[j];
                norm2 = ::fma(v, v, norm2);
            }
            const double scale = grid.unit * ::sqrt(norm2) * ::fabs(beam.inv) / (double(Separate ? 1 : samples) * p.nu);
            for (int m = -1; m <= 1; ++m) {
                const double t = beam.parameter(m * a.h);
                const double lag = ::fma(t, r.d[2], r.p[2]) - z;
                if constexpr (Gaussian) {
                    // In each conditional XY slice the centre moves by
                    // shear * dz. Intersect the resulting tilted planes.
                    const double inv = 1 / (1 - a.shear_l * beam.inv * r.d[2]);
                    const double dz = lag * inv;
                    const double q = dz / p.sigma_z;
                    if (::fabs(q) > 6) continue;
                    const double u = radial_rate * (::fma(t, du, u0) + (a.shear_l * beam.inv * du - a.shear_u) * dz);
                    if (!(::fabs(u) < p.nu * .5 - 2)) continue;
                    const int j = int(::floor(u));
                    const double f = u - j;
                    const double w = scale * inv * ::expf(float(-.5*q*q));
                    const std::size_t start = (std::size_t(group) * 3 + (m + 1)) * p.nu;
                    // Cubic interpolation of the oversampled polar line.
                    const double weights[4] = {-f*(1-f)*(2-f)/6, (1+f)*(1-f)*(2-f)/2,
                                                (1+f)*f*(2-f)/2, -(1+f)*f*(1-f)/6};
                    for (int n = 0; n < 4; ++n) {
                        const int x = j + n - 1;
                        const auto at = start + (x < 0 ? x + p.nu : x);
                        if constexpr (Transpose) scatter(sums + at, (w * input[pixel] / unit) * weights[n]);
                        else total += w * weights[n] * input[at];
                    }
                    continue;
                }
                const double dz = ::fabs(lag);
                if (!(dz < 1)) continue;
                const double u = ::fma(t, du, u0);
                if (!(::fabs(u) < p.nu * .5 - 1)) continue;
                const int j = static_cast<int>(::floor(u));
                const double f = u - j;
                const std::size_t start = (std::size_t(group) * 3 + (m + 1)) * p.nu;
                const auto first = start + (j < 0 ? j + p.nu : j);
                const auto second = j == -1 ? start : first + 1;
                const double w = scale * (1 - dz);
                if constexpr (Transpose) {
                    const double v = (w * input[pixel]) / unit;
                    scatter(sums + first, v * (1 - f));
                    scatter(sums + second, v * f);
                } else total += w * ((1 - f) * input[first] + f * input[second]);
            }
            if constexpr (!Transpose && Separate)
                output[pixel] = z ? float(output[pixel] + total) : float(total);
        }
        if constexpr (!Transpose && !Separate) output[i] = z ? float(output[i] + total) : float(total);
    }
};

// Fourier slice theorem with longitudinal moments. Multiplication by l/h
// in real space is i times a directional derivative of the spectrum. The
// derivatives of the interpolation kernel therefore give the three
// Lagrange basis functions at -h, 0, +h from ONE FFT of a volume plane.
template <int Taps>
struct Axis {
    int start;
    const Weight* w;
    HR_HD Axis(double x, const Weight* table) {
        const int base = static_cast<int>(::floor(x));
        start = base + 1 - Taps / 2;
        w = table + Taps * static_cast<int>((x - base) * fractions + .5);
    }
};
template <bool Transpose, int Taps, bool Parallel = false>
struct FourierOp {
    Layout p;
    const Complex* input;
    Complex* output;
    Sum* sums;
    double unit;

    // Apply the Gaussian and its first two longitudinal derivatives
    // once per frequency. In reverse mode transpose the product rule.
    HR_HD void envelope(const Direction& d, float f, Complex& a, Complex& b, Complex& c) const {
        const float g = p.area * ::expf(d.exponent * f * f);
        const float s = d.slope * f, t = s*s + d.curvature;
        if constexpr (Transpose) {
            a = {g*(a.re+s*b.re+t*c.re), g*(a.im+s*b.im+t*c.im)};
            b = {g*(b.re+2*s*c.re), g*(b.im+2*s*c.im)};
            c = {g*c.re, g*c.im};
        } else {
            c = {g*(c.re+2*s*b.re+t*a.re), g*(c.im+2*s*b.im+t*a.im)};
            b = {g*(b.re+s*a.re), g*(b.im+s*a.im)};
            a = {g*a.re, g*a.im};
        }
    }

    HR_HD void operator()(std::size_t index) const {
        const int width = p.nu / 2 + 1, k = index % width, group = index / width;
        const auto& d = p.dir[group];
        const double freq = double(k) / p.nu;
        double fx = freq * (p.mx * d.c), fy = freq * (p.my * d.s);
        if (!Parallel && p.area) {
            // The strength spectrum is periodic. Only the Gaussian
            // envelope uses the unwrapped physical frequency.
            const double u = freq * radial_rate * d.c, v = freq * radial_rate * d.s;
            fx = (u - ::floor(u + .5)) * p.mx;
            fy = (v - ::floor(v + .5)) * p.my;
        }
        const Axis<Taps> x(fx, p.table), y(fy, p.table);
        const auto base = std::size_t(group) * (3 * width) + k;
        const bool real = k == 0 || k == width - 1;
        Complex a{}, b{}, c{};
        if constexpr (Parallel) {
            // Each rebinned parallel row contributes just the zeroth moment.
            static_assert(Transpose);
            a = input[index];
        } else if constexpr (Transpose) {
            a = input[base + width];
            const auto l = input[base], r = input[base + 2 * width];
            b = {.5f * (r.im - l.im), .5f * (l.re - r.re)};
            c = {a.re - .5f * (l.re + r.re), a.im - .5f * (l.im + r.im)};
            if (p.area) envelope(d, float(freq * radial_rate), a, b, c);
        }
        for (int i = 0; i < Taps; ++i) {
            const int row = y.start + i;
            const auto v = y.w[i];
            for (int j = 0; j < Taps; ++j) {
                const int col = x.start + j;
                const auto u = x.w[j];
                const float w0 = u.value * v.value;
                const float w1 = hd::fma(d.ax * u.slope, v.value, d.ay * v.slope * u.value);
                const float w2 = hd::fma(d.ax * d.ax * u.curvature, v.value,
                                 hd::fma(d.ay * d.ay * v.curvature, u.value,
                                         (2 * d.ax * d.ay) * u.slope * v.slope));
                // Fold negative frequencies onto the stored real-FFT half.
                const int wrapped = col < 0 ? col + p.mx : col;
                const bool flip = wrapped > p.mx / 2;
                const int ix = flip ? p.mx - wrapped : wrapped;
                int iy = flip ? -row : row;
                if (iy < 0) iy += p.my;
                const int pitch = p.mx / 2 + 1;
                const auto at = std::size_t(iy) * pitch + ix;
                if constexpr (Transpose) {
                    const float re = Parallel ? a.re*w0 : hd::fma(a.re,w0,hd::fma(b.re,w1,c.re*w2));
                    const float im = Parallel ? a.im*w0 : hd::fma(a.im,w0,hd::fma(b.im,w1,c.im*w2));
                    const double factor = (real ? .5 : 1.) / unit;
                    const double ur = re * factor, ui = (flip ? -im : im) * factor;
                    scatter(sums + 2 * at, ur);
                    scatter(sums + 2 * at + 1, ui);
                    // DC and Nyquist columns store both signs of y.
                    if (ix == 0 || ix == p.mx / 2) {
                        const auto other = std::size_t(iy ? p.my - iy : 0) * pitch + ix;
                        scatter(sums + 2 * other, ur);
                        scatter(sums + 2 * other + 1, -ui);
                    }
                } else {
                    const auto v0 = input[at];
                    const float re = v0.re, im = flip ? -v0.im : v0.im;
                    a.re = hd::fma(re,w0,a.re); a.im = hd::fma(im,w0,a.im);
                    b.re = hd::fma(re,w1,b.re); b.im = hd::fma(im,w1,b.im);
                    c.re = hd::fma(re,w2,c.re); c.im = hd::fma(im,w2,c.im);
                }
            }
        }
        if constexpr (!Transpose) {
            if (p.area) envelope(d, float(freq * radial_rate), a, b, c);
            output[base] = {.5f * (-c.re + b.im), real ? 0.f : .5f * (-c.im - b.re)};
            output[base + width] = {a.re + c.re, real ? 0.f : a.im + c.im};
            output[base + 2 * width] = {.5f * (-c.re - b.im), real ? 0.f : .5f * (-c.im + b.re)};
        }
    }
};

struct Transforms {
    virtual ~Transforms() = default;
    virtual void forward(float*, Complex*) = 0;
    virtual void inverse(Complex*, float*) = 0;
};
struct Plan {
    virtual ~Plan() = default;
    virtual void apply(Rays, const float*, float*, bool transpose,
                       std::span<const float> gain = {}, bool add = false, bool separate = false) = 0;
    virtual void slice(std::span<const float> angles, const float* rows, float scale, float* output,
                       int x0, int y0, int nx, int ny) = 0;
};
std::unique_ptr<Plan> make(const Lattice&, const Rays&, int rows, const std::vector<int>&, Device, int taps,
                           bool bidirectional, const std::vector<double>& gaussian);
std::unique_ptr<Plan> make_slice(int columns, int views, Device, int taps, int nx, int ny,
                                 int canvas, double pixel_step);
}  // namespace vc_tomography::projection::kernel::spectral
