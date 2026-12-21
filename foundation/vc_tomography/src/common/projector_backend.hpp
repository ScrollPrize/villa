#pragma once
#include "common/projector_core.hpp"
#include "common/projector_slice.hpp"
#include "common/projector_background.hpp"
#include "common/elementwise_core.hpp"
#include "vc_tomography/sino.hpp"

namespace vc_tomography::projection::kernel {

// One output pixel per thread, with adjacent pixels reading adjacent inputs.
// Accumulate the same sequence in double on either device.
struct ResidualMean {
    const float* in;
    float *out, *weight;
    std::size_t views, pixels, group_size;
    HR_HD void operator()(std::size_t i) const {
        const auto first = (i / pixels) * group_size;
        const auto n = group_size < views - first ? group_size : views - first;
        const auto start = first * pixels + i % pixels;
        double sum = 0;
        for (std::size_t k = 0; k < n; ++k) sum += in[start + k * pixels];
        out[i] = float(sum / double(n));
        weight[i] = float(n);
    }
};

// Device-resident CGLS. Fixed reduction lanes make the order independent
// of scheduling on both backends.
struct Dot {
    const float *x, *y, *w;
    double* partial;
    std::size_t n, lanes;
    HR_HD void operator()(std::size_t i) const {
        double sum = 0;
        for (std::size_t j = i; j < n; j += lanes) {
            if (w && w[j] == 0) continue;
            const double v = y[j];
            sum = ::fma(double(x[j]), w ? v * w[j] : v, sum);
        }
        partial[i] = sum;
    }
};
struct Direction {
    float* p;
    const float* gradient;
    float beta;
    HR_HD void operator()(std::size_t i) const { p[i] = hd::add(gradient[i], hd::mul(beta, p[i])); }
};

// Per-window secant estimate for calibrating a direct reconstruction. Add
// horizontal differences on three scales to the line inner product so
// low frequencies alone do not determine the correction. Never difference
// across row boundaries or use a masked measurement.
struct WindowProducts {
    const float *data, *weights, *reference, *prediction;
    std::size_t window;
    int columns;
    struct Terms { double energy, target, estimate; };
    Terms* out;
    HR_HD void operator()(std::size_t view) const {
        Terms t{};
        const std::size_t start = view * window;
        for (std::size_t j = 0; j < window; ++j) {
            const auto i = start + j;
            const double w = weights ? weights[i] : 1.;
            if (w == 0) continue;
            const double y = data[i], a = reference[i], b = prediction[i];
            const int shifts[] = {0, 1, 4, 11};
            for (int k = 0; k < 4; ++k) {
                const int d = shifts[k];
                if (int(j % columns) < d) break;
                const double v = d && weights ? ::fmin(w, double(weights[i - d])) : w;
                if (v == 0) continue;
                const double dy = d ? y - data[i - d] : y;
                t.energy = ::fma(v * dy, dy, t.energy);
                t.target = ::fma(v * dy, d ? a - reference[i - d] : a, t.target);
                t.estimate = ::fma(v * dy, d ? b - prediction[i - d] : b, t.estimate);
            }
        }
        out[view] = t;
    }
};

// One thread per b x b block, with disjoint writes in both directions.
// Keep Z at the original pitch to resolve tilt and axial motion.
template <bool Transpose>
struct TransverseMean {
    const float* input;
    float* output;
    std::size_t nx, b;  // coarse width and block width
    bool add = false;
    HR_HD void operator()(std::size_t i) const {
        const auto row = i / nx, stride = nx * b;
        const auto first = row * b * stride + (i % nx) * b;
        double sum = 0;
        if constexpr (Transpose) sum = input[i] / double(b * b);
        for (std::size_t y = 0; y < b; ++y) {
            for (std::size_t x = 0; x < b; ++x) {
                const auto j = first + y * stride + x;
                if constexpr (Transpose) output[j] = add ? hd::add(output[j], float(sum)) : float(sum);
                else sum += input[j];
            }
        }
        if constexpr (!Transpose) output[i] = float(sum / double(b * b));
    }
};

// Estimate a small common displacement without conditioning on individual
// registration success. For gradient images a,b, use the symmetric correlation
// a(x-t/2) b(x+t/2). Its first two derivatives include both sides' slopes.
// Moving just one image biases curvature where features leave the window.
// Never differentiate or correlate along the axis of unrelated exposures.
struct Correlate {
    const float *prediction, *observation;
    double* partial;
    std::size_t height, width, lanes;

    struct Feature {
        double y, x;
        HR_HD double dot(Feature b) const { return ::fma(y, b.y, x * b.x); }
        HR_HD Feature operator-(Feature b) const { return {y - b.y, x - b.x}; }
        HR_HD Feature operator+(Feature b) const { return {y + b.y, x + b.x}; }
        HR_HD Feature operator*(double s) const { return {y * s, x * s}; }
    };
    HR_HD Feature feature(const float* p) const {
        const auto offset = 2 * static_cast<std::ptrdiff_t>(width);
        return {double(p[offset]) - p[-offset], double(p[2]) - p[-2]};
    }
    struct Derivatives { Feature slope, curvature; };
    HR_HD Derivatives derivatives(const float* a, Feature u, std::ptrdiff_t d) const {
        const auto m2 = feature(a - 2*d), m1 = feature(a - d), p1 = feature(a + d), p2 = feature(a + 2*d);
        return {((p1 - m1) * 8 - (p2 - m2)) * (1. / 12),
                (((u - m1) + (u - p1)) * 16 - ((u - m2) + (u - p2))) * (1. / 12)};
    }
    HR_HD void operator()(std::size_t i) const {
        const std::size_t first = (i / lanes) * height * width, inner = width - 8;
        const auto w = static_cast<std::ptrdiff_t>(width);
        const std::ptrdiff_t direction[] = {w, 1, w + 1, w - 1};
        double g[2]{}, c[4]{};
        for (std::size_t j = i % lanes; j < (height - 8) * inner; j += lanes) {
            const auto pos = first + (4 + j / inner) * width + 4 + j % inner;
            const float *a = prediction + pos, *b = observation + pos;
            const Feature u = feature(a), v = feature(b);
            // Fourth-order central differences. Diagonal curvatures give
            // the mixed derivative by polarization. Two samples for each
            // stencil plus two for the gradient require a four-pixel inset.
            for (int k = 0; k < 4; ++k) {
                const auto d = direction[k];
                const auto du = derivatives(a, u, d), dv = derivatives(b, v, d);
                if (k < 2) g[k] += u.dot(dv.slope) - v.dot(du.slope);
                c[k] += (u.dot(dv.curvature) + v.dot(du.curvature)) + 2 * du.slope.dot(dv.slope);
            }
        }
        double* out = partial + i * 5;
        out[0] = g[0] / 2;
        out[1] = g[1] / 2;
        out[2] = c[0] / 4;
        out[3] = (c[2] - c[3]) / 16;
        out[4] = c[1] / 4;
    }
};

namespace cpu {
using vc_tomography::cpu::add_scaled;
float maximum_magnitude(const float* input, std::size_t count);
void fixed_to_float(const Sum* sums, float* output, std::size_t n, double unit);
void run(Dot f);
void run(Correlate f, std::size_t count);
void run(SliceGather f, std::size_t count);
void run(ResidualMean f, std::size_t count);
void run(Direction f, std::size_t count);
void run(WindowProducts f, std::size_t count);
void run(background::FilterX f, std::size_t count);
void run(background::FilterY f, std::size_t count);
void run(background::FilterZ f, std::size_t count);
void run(TransverseMean<false> f, std::size_t count);
void run(TransverseMean<true> f, std::size_t count);
void run(elementwise::WeightedRow f, std::size_t count);
void project(Forward f, std::size_t count);
void project(NormalProjection f, std::size_t count);
void transpose(Adjoint f, std::size_t count, float* output, std::size_t voxels);
void differentiate(Differentiate f, std::size_t count);
}
#ifdef VC_TOMOGRAPHY_WITH_CUDA
namespace cuda {
using vc_tomography::cuda::add_scaled;
void fixed_to_float(const Sum* sums, float* output, std::size_t n, double unit);
void run(Dot f);
void run(Correlate f, std::size_t count);
void run(SliceGather f, std::size_t count);
void run(ResidualMean f, std::size_t count);
void run(Direction f, std::size_t count);
void run(WindowProducts f, std::size_t count);
void run(background::FilterX f, std::size_t count);
void run(background::FilterY f, std::size_t count);
void run(background::FilterZ f, std::size_t count);
void run(TransverseMean<false> f, std::size_t count);
void run(TransverseMean<true> f, std::size_t count);
void run(elementwise::WeightedRow f, std::size_t count);
void project(Forward f, std::size_t count);
void project(NormalProjection f, std::size_t count);
void transpose(Adjoint f, std::size_t count, float* output, std::size_t voxels);
void differentiate(Differentiate f, std::size_t count);
}
#endif

// Each subray visits any voxel at most once. At most count * max(ds)
// hits after averaging. Leave a bit for rounding before summing in integers.
inline double scatter_unit(const Lattice& grid, std::size_t count, float maximum) {
    double bound = 0;
    for (double spacing : grid.spacing) bound += spacing * spacing;
    bound = std::sqrt(bound) * grid.unit * count * maximum;
    if (!std::isfinite(bound)) throw Error("projector: non-finite adjoint input or path length");
    return bound == 0 ? 1 : bound * 0x1p-62;
}

}  // namespace vc_tomography::projection::kernel
