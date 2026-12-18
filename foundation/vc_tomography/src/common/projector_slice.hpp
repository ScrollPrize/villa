#pragma once
#include <cfloat>
#include <vc_reader/native/sampling_math.hpp>
#include "common/projector_geometry.hpp"

namespace vc_tomography::projection::kernel {

// Vertical plane through the chosen sample point, normal to the central
// direction (-s,c). The horizontal coordinate increases towards (c,s).
struct SlicePlane {
    double c, s, depth, height, first_column, first_row;
    struct Hit { double column, row; };

    HR_HD Hit intersect(const Ray& r) const {
        const double t = (depth + s * r.p[0] - c * r.p[1]) / (c * r.d[1] - s * r.d[0]);
        return {c * ::fma(t, r.d[0], r.p[0]) + s * ::fma(t, r.d[1], r.p[1]), ::fma(t, r.d[2], r.p[2])};
    }
};

struct SliceGather {
    Rays rays;
    const SlicePlane* planes;
    const float* input;
    float *values, *weights;
    std::size_t views;
    int rows;

    HR_HD void operator()(std::size_t index) const {
        const auto id = index / rays.cols;
        const int j = index % rays.cols;
        const auto start = (id % views) * rows;
        const Row* block = rays.rows + start;
        const auto& p = planes[id];
        double x = j, y = p.first_row;
        values[index] = weights[index] = 0;
        // In calibrated pixel units the detector Jacobian is close to
        // identity. Invert the small residual displacement, evaluating
        // each sensor row at its own shutter time. Unresolved locations
        // carry no weight, including rays outside the measured band.
        for (int iter = 0; iter < 8; ++iter) {
            const int i = static_cast<int>(::fmin(::floor(y), rows - 2.));
            const double col = block->col + x, fy = y - i;
            const auto a = p.intersect(line(rays, block[i], col));
            const auto b = p.intersect(line(rays, block[i + 1], col));
            const double dx = p.first_column + j - ::fma(fy, b.column - a.column, a.column);
            const double dy = p.height - ::fma(fy, b.row - a.row, a.row);
            if (::fabs(dx) <= 1.e-5 && ::fabs(dy) <= 1.e-5) {
                const int k = static_cast<int>(::fmin(::floor(x), rays.cols - 2.));
                const double f[] = {x - k, fy};
                constexpr int axes[] = {0, 1};
                const float* base = input + (start + i) * rays.cols + k;
                double sum = 0;
                for (int n = 0; n < 4; ++n) {
                    const double w = vcr::sampling::cornerWeight(n, f, axes, 2);
                    if (w > 0) sum = ::fma(w, double(base[(n >> 1) * rays.cols + (n & 1)]), sum);
                }
                if (::fabs(sum) <= FLT_MAX) {
                    values[index] = static_cast<float>(sum);
                    weights[index] = 1;
                }
                return;
            }
            x = ::fmax(0., ::fmin(rays.cols - 1., x + dx));
            y = ::fmax(0., ::fmin(rows - 1., y + dy));
        }
    }
};

}  // namespace vc_tomography::projection::kernel
