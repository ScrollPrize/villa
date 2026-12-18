#pragma once
// Compact representation of all rays in one group of detector rows. Geometry
// is prepared once on the host in double precision. The same arithmetic is used
// to inspect a single ray, evaluate a fit and execute a volume projection.
#include <climits>
#include "common/hd_math.hpp"
#include "vc_tomography/detector_map.hpp"

namespace vc_tomography::projection::kernel {

struct Row {
    // In voxel indices. p at the principal point, d towards the source.
    double p[3], d[3], dx[3], dy[3];
    double col, v;  // stored column of first sample, row minus principal row
    double eu[detector_map_max_power + 1], ev[detector_map_max_power + 1];
};
struct Rays {
    const Row* rows = nullptr;
    double c0 = 0, cs = 1, middle = 0, divergence = 0, step = 1;
    int power = 0, cols = 0, across = 1, along = 1;
};
struct Lattice {
    int shape[3];
    std::size_t stride[3];
    double spacing[3], unit;
    const double* slab_offsets = nullptr;  // first slice of each slab in uncompressed voxel coordinates
    int slab_depth = 0;
    int first = 0, last = INT_MAX;  // inclusive range of major-axis planes for scattered sums
};
struct Ray {
    double p[3], d[3];
};

struct DetectorOffset { double u, v; };
HR_HD DetectorOffset detector_offset(const Rays& rays, const Row& r, double col) {
    const double x = (col - rays.c0) / rays.cs;
    double eu = r.eu[rays.power], ev = r.ev[rays.power];
    for (int i = rays.power - 1; i >= 0; --i) {
        eu = ::fma(x, eu, r.eu[i]);
        ev = ::fma(x, ev, r.ev[i]);
    }
    return {(col - rays.middle) + eu, r.v + ev};
}

HR_HD Ray line(const Rays& rays, const Row& r, double col) {
    const auto [u, v] = detector_offset(rays, r, col);
    Ray ray;
    for (int k = 0; k < 3; ++k) {
        const double offset = ::fma(u, r.dx[k], v * r.dy[k]);
        ray.p[k] = r.p[k] + offset;
        ray.d[k] = ::fma(-rays.divergence, offset, r.d[k]);
    }
    return ray;
}

HR_HD Ray subray(const Rays& rays, std::size_t pixel, int sample) {
    const Row& r = rays.rows[(pixel / rays.cols) * rays.along + sample / rays.across];
    const double offset = (sample % rays.across + 0.5) / rays.across - 0.5;
    return line(rays, r, ::fma(pixel % rays.cols + offset, rays.step, r.col));
}

}  // namespace vc_tomography::projection::kernel
