#pragma once

#include "common/interp_core.hpp"
#include "common/motion.hpp"

namespace vc_tomography::motion {

HR_HD Displacement at(Rays rays, int x, int y) {
    Displacement d{};
    if (!rays.field) return d;
    const int cell = (y / spacing) * rays.pitch + x / spacing;
    const auto t = rays.weights[(y % spacing) * spacing + x % spacing];
    for (int i = 0; i < 4; ++i) {
        const auto v = rays.field[cell + (i / 2) * rays.pitch + i % 2];
        const float w = t.w[i];
        d.x += w * v.x;
        d.y += w * v.y;
        d.z += w * v.z;
    }
    return d;
}

// The centre difference is identically zero. Including its coefficient in
// the normalisation preserves the constant component at all displacements.
HR_HD float vertical(float value, const float* sums, float z) {
    float total = 0, norm = interp_core::lanczos3(z);
    for (int i = 0; i < 2 * radius; ++i) {
        const int j = i - radius + int(i >= radius);
        const float w = interp_core::lanczos3(z - j);
        norm += w;
        total += w * sums[i];
    }
    return value + total / norm;
}

struct Capture {
    Strips dst;
    int scan, first;
    const float *sum, *weight;
    int rows, cols, y0, x0;
    HR_HD void operator()(std::size_t i) const {
        const int row = int(i / width), x = int(i % width);
        const std::size_t j = (std::size_t(row / dst.rows) * rows + y0 + row % dst.rows) * cols + x0 + x;
        const auto at = std::size_t(first) * dst.rows * width + i;
        if (!scan) {
            dst.main[at] = sum[j];
            dst.other[at] = weight[j];
        } else {
            const float a = dst.main[at], w = dst.other[at], other = weight[j] - w;
            // Zero denotes no measurement. A positive floor keeps the log finite.
            dst.main[at] = w > 0 && other > 0 ? fmaxf(0.05f, a / w) : 0.f;
            dst.other[at] = w > 0 && other > 0 ? fmaxf(0.05f, (sum[j] - a) / other) : 0.f;
        }
    }
};
struct Difference {
    float* dst;
    const float *next, *centre;
    const Column* columns;
    int nx;
    HR_HD void operator()(std::size_t i) const { dst[i] = (next[i] - centre[i]) * columns[i % nx].share; }
};
struct Patches {
    const float* image;
    int n;
    const Site* sites;
    float* out;
    HR_HD void operator()(std::size_t i) const {
        const Site s = sites[i / (side * side)];
        out[i] = image[(s.y + i / side % side) * n + s.x + i % side];
    }
};

constexpr int block = length * height * width;
constexpr int complex_block = length * height * (width / 2 + 1);
constexpr int groups = velocities * bands;

HR_HD float hann(int i, int n) {
    return 0.5f - 0.5f * cosf(6.283185307179586f * i / (n - 1));
}

// One frequency of the complex correlation, after removing the known
// rotation between HA and TA. x and y are spatial angular frequencies.
struct Cross {
    float re, im, x, y;
    HR_HD float imag(float u, float z) const {
        const float phi = x * u + y * z;
        return re * sinf(phi) + im * cosf(phi);
    }
    HR_HD float real(float u, float z) const {
        const float phi = x * u + y * z;
        return re * cosf(phi) - im * sinf(phi);
    }
};
struct Normal {
    double xx, xy, yy, power;
    HR_HD void add(const Normal& b) {
        xx += b.xx; xy += b.xy; yy += b.yy; power += b.power;
    }
    HR_HD Cross sample(Frequency f, float ar, float ai, float br, float bi, float advance) {
        const float re = ar * br + ai * bi, im = ar * bi - ai * br;
        const float w = hypotf(re, im), q = f.angle * advance;
        xx += w * f.x * f.x;
        xy += w * f.x * f.y;
        yy += w * f.y * f.y;
        power += ar * ar + ai * ai + br * br + bi * bi;
        return {re * cosf(q) + im * sinf(q), im * cosf(q) - re * sinf(q), f.x, f.y};
    }
    HR_HD void update(double x, double y, float& u, float& z) const {
        const double det = xx * yy - xy * xy;
        if (det <= 0) return;
        u -= float((yy * x - xy * y) / det);
        z -= float((xx * y - xy * x) / det);
    }
    HR_HD Observation result(double correlation, float u, float z) const {
        if (!(correlation > 0 && power > 0 && xx * yy > xy * xy && hd::is_finite(u) && hd::is_finite(z))) return {};
        const double c = 2 * correlation / power;
        return {u, z, float(c * c)};
    }
};
constexpr int iterations = 9;
}  // namespace vc_tomography::motion
