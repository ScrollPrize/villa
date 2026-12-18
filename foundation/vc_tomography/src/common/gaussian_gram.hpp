#pragma once
#include "common/elementwise_core.hpp"
#include "common/projector_fourier.hpp"

namespace vc_tomography::projection::kernel::gauss::gram {

// For each exposure subray, linearize transverse detector coordinates
// around the requested XY site. Keep the actual Z at closest approach,
// the signed column scale and the physical path per transverse grid step.
struct Beam {
    double column, z, angle, step, length;
};
struct Survey {
    Rays rays;
    double x, y, sx, sy, sz;
    Beam* out;

    HR_HD double offset(const Ray& r) const {
        return (r.p[0] - x) * r.d[1] - (r.p[1] - y) * r.d[0];
    }
    HR_HD void operator()(std::size_t i) const {
        out[i] = {};
        const auto& row = rays.rows[i];
        double j = .5 * (rays.cols - 1);
        for (int k = 0; k < 2; ++k) {
            const double col = row.col + j * rays.step;
            const double u = offset(line(rays, row, col));
            const double du = offset(line(rays, row, col + rays.step)) - u;
            if (du == 0) return;
            j -= u / du;
            if (!(j >= -rays.cols && j <= 2. * rays.cols)) return;
        }
        const double col = row.col + j * rays.step;
        const auto r = line(rays, row, col);
        const double dx = r.d[0], dy = r.d[1], dz = r.d[2];
        const double n2 = dx * dx + dy * dy;
        if (!(n2 > 0)) return;
        const double t = ((x - r.p[0]) * dx + (y - r.p[1]) * dy) / n2;
        const double step = (offset(line(rays, row, col + rays.step)) - offset(r)) / ::sqrt(n2);
        const double length = ::sqrt(((sx * dx) * (sx * dx) + (sy * dy) * (sy * dy) + (sz * dz) * (sz * dz)) / n2);
        out[i] = {j, ::fma(t, dz, r.p[2]), ::atan2(-dx, dy), step, length};
    }
};

struct Embed {
    int width, pitch, padded;
    const float* window;
    const float* src;
    float* dst;
    bool transpose;
    HR_HD void operator()(std::size_t i) const {
        const auto y = i / width, x = i % width;
        const auto plane = y * pitch + x, tile = y * padded + x;
        if (window) {
            const float w = window[x] * window[width + y];
            if (transpose) dst[plane] = hd::fma(w, src[tile], dst[plane]);
            else dst[tile] = w * src[plane];
        } else if (transpose) dst[plane] = src[tile];
        else dst[tile] = src[plane];
    }
};

// The symbol is tabulated over the half-square 0 <= fx <= .5,
// -.5 <= fy <= .5. Convex interpolation preserves positive definiteness.
// The last channel holds an isotropic correction for compression error.
constexpr int side = 64;
constexpr int columns = side / 2 + 1, nodes = columns * (side + 1);
struct Expand {
    int pw, ph, rank;
    double ax, ay, limit;
    const float* knots;
    float* gains;
    HR_HD void operator()(std::size_t i) const {
        const int nx = pw / 2 + 1;
        const int x = i % nx, row = i / nx;
        const int y = row <= ph / 2 ? row : row - ph;
        const double u = double(x) / pw, v = double(y) / ph;
        const int ix = int(u * side), iy = int((v + .5) * side);
        const float tx = float(u * side - ix), ty = float((v + .5) * side - iy);
        const int dx = ix < columns - 1 ? 1 : 0, dy = iy < side ? columns : 0;
        const double r = ::sqrt(1 + (ax * u) * (ax * u) + (ay * v) * (ay * v));
        const float scale = float(::fmin(limit, r) / (double(pw) * ph));
        for (int k = 0; k <= rank; ++k) {
            const float* a = knots + k * nodes + iy * columns + ix;
            const float b = a[0] + tx * (a[dx] - a[0]);
            const float c = a[dy] + tx * (a[dx + dy] - a[dy]);
            gains[std::size_t(k) * nx * ph + i] = scale * (b + ty * (c - b));
        }
    }
};

// Sum a small number of shared XY filters times symmetric depth matrices.
// Each launch produces a single plane to keep FFT scratch independent of
// slab depth. Adjacent frequencies share matrix entries and read contiguous
// complex values.
struct Mix {
    int row, depth, rank;
    std::size_t bins, stride;
    const float *gains, *matrices;
    const spectral::Complex* input;
    spectral::Complex* output;
    HR_HD void operator()(std::size_t k) const {
        const auto b = input[row * stride + k];
        const float gain = gains[rank * bins + k];
        float re = gain * b.re, im = gain * b.im;
        for (int a = 0; a < rank; ++a) {
            float r = 0, s = 0;
            const auto* m = matrices + (a * depth + row) * depth;
            for (int j = 0; j < depth; ++j) {
                const auto v = input[j * stride + k];
                r = hd::fma(m[j], v.re, r);
                s = hd::fma(m[j], v.im, s);
            }
            re = hd::fma(gains[a * bins + k], r, re);
            im = hd::fma(gains[a * bins + k], s, im);
        }
        output[k] = {re, im};
    }
};
#ifdef VC_TOMOGRAPHY_WITH_CUDA
namespace cuda {
void run(elementwise::Fill, std::size_t);
void run(Survey, std::size_t);
void run(Embed, std::size_t);
void run(Expand, std::size_t);
void run(Mix, std::size_t);
}
#endif
}  // namespace vc_tomography::projection::kernel::gauss::gram
