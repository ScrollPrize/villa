#pragma once

#include "common/projector_fourier.hpp"
#include "vc_tomography/fourier.hpp"

namespace vc_tomography::projection::kernel::fresnel {
using spectral::Complex;

struct Shape {
    int ny, nx, py, px, pad, area, size, bins;
    HR_HD std::size_t center(std::size_t i) const {
        const int j = int(i % area);
        return i / area * (2 * size) + (j / nx + pad) * px + j % nx + pad;
    }
};

HR_HD Complex exit_wave(float tau, float rho) {
    const float mag = ::expf(-.5f * tau), phi = -.5f * rho;
    return {mag * ::cosf(phi), mag * ::sinf(phi)};
}

HR_HD Complex tangent(Complex e, float dt, float dr) {
    return {-.5f * (e.re * dt - e.im * dr), -.5f * (e.im * dt + e.re * dr)};
}

struct Extend {
    Shape s;
    const float *tau, *rho, *dt, *dr;
    float* wave;
    HR_HD void operator()(std::size_t i) const {
        const int j = int(i % s.size);
        const int y = pad_source_index(j / s.px - s.pad, s.ny, PadMode::Symmetric);
        const int x = pad_source_index(j % s.px - s.pad, s.nx, PadMode::Symmetric);
        const auto k = i / s.size * s.area + y * s.nx + x;
        auto e = exit_wave(tau[k], rho[k]);
        if (dt) e = tangent(e, dt[k], dr[k]);
        const auto offset = i / s.size * (2 * s.size) + j;
        wave[offset] = e.re;
        wave[offset + s.size] = e.im;
    }
};

// An even transfer function couples two real transforms by a rotation at
// each bin. We propagate H - I so near-contact phase derivatives retain
// precision instead of subtracting two order-one inverse FFT results.
struct Rotate {
    Shape s;
    Complex *freq;
    const Complex *transfer;
    bool transpose;
    HR_HD void operator()(std::size_t i) const {
        const int j = int(i % s.bins);
        const auto k = i / s.bins * (2 * s.bins) + j;
        const auto a = freq[k], b = freq[k + s.bins], t = transfer[j];
        const float u = t.re, v = transpose ? -t.im : t.im;
        freq[k] = {u * a.re - v * b.re, u * a.im - v * b.im};
        freq[k + s.bins] = {v * a.re + u * b.re, v * a.im + u * b.im};
    }
};

struct Readout {
    Shape s;
    const float *tau, *rho, *wave, *dt, *dr;
    Complex* difference;
    float* out;
    HR_HD void operator()(std::size_t i) const {
        const auto k = s.center(i);
        const Complex v{wave[k], wave[k + s.size]};
        if (!out) { difference[i] = v; return; }
        const auto e = exit_wave(tau[i], rho[i]);
        if (!dt) {
            const float x = e.re + v.re, y = e.im + v.im;
            out[i] = x * x + y * y;
        } else {
            const auto d = tangent(e, dt[i], dr[i]), c = difference[i];
            out[i] = -::expf(-tau[i]) * dt[i] + 2.f *
                (c.re * d.re + c.im * d.im + (e.re + c.re) * v.re + (e.im + c.im) * v.im);
        }
    }
};

struct Backward {
    Shape s;
    const float *tau, *rho, *weight;
    float *wave, *gt, *gr;
    HR_HD void operator()(std::size_t i) const {
        const int j = int(i % s.size);
        const int y = j / s.px - s.pad, x = j % s.px - s.pad;
        const auto k = i / s.size * (2 * s.size) + j;
        if (x < 0 || y < 0 || x >= s.nx || y >= s.ny) {
            wave[k] = wave[k + s.size] = 0.f;
            return;
        }
        const auto u = i / s.size * s.area + y * s.nx + x;
        const auto e = exit_wave(tau[u], rho[u]);
        const float a = wave[k], b = wave[k + s.size], w = weight[u];
        gt[u] = -w * (::expf(-tau[u]) + e.re * a + e.im * b);
        gr[u] = w * (e.im * a - e.re * b);
        // The factor two from intensity cancels the half in exit_wave.
        wave[k] = w * (e.re + a);
        wave[k + s.size] = w * (e.im + b);
    }
};

struct Fold {
    Shape s;
    const float *tau, *rho, *wave;
    float *gt, *gr;
    HR_HD void operator()(std::size_t i) const {
        const int x = int(i % s.nx), y = int(i % s.area) / s.nx;
        const auto base = i / s.area * (2 * s.size);
        // Each input index occurs at two residues per period, including
        // windows smaller than the halo. Gather them without atomics.
        float a = 0, b = 0;
        for (int u = 0; u < 2; ++u) {
            const int y0 = (s.pad + (u ? 2 * s.ny - 1 - y : y)) % (2 * s.ny);
            for (int r = y0; r < s.py; r += 2 * s.ny)
                for (int v = 0; v < 2; ++v) {
                    const int x0 = (s.pad + (v ? 2 * s.nx - 1 - x : x)) % (2 * s.nx);
                    for (int c = x0; c < s.px; c += 2 * s.nx) {
                        const auto k = base + r * s.px + c;
                        a += wave[k];
                        b += wave[k + s.size];
                    }
                }
        }
        const auto e = exit_wave(tau[i], rho[i]);
        gt[i] -= e.re * a + e.im * b;
        gr[i] += e.im * a - e.re * b;
    }
};

#ifdef VC_TOMOGRAPHY_WITH_CUDA
int cuda_batch_size(int padded_pixels);
void run_cuda(const Extend&, std::size_t);
void run_cuda(const Rotate&, std::size_t);
void run_cuda(const Readout&, std::size_t);
void run_cuda(const Backward&, std::size_t);
void run_cuda(const Fold&, std::size_t);
#endif
} // namespace vc_tomography::projection::kernel::fresnel
