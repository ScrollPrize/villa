#pragma once

#include "common/device_array.hpp"
#include "common/projector_geometry.hpp"
#include "vc_tomography/projector.hpp"

namespace vc_tomography::projection::kernel {
struct GaussianAccess {
    static Rays rays(const Projector&);
    static Rays detector(const Projector&);
    static std::span<const double> factor(const Projector&);
};
// Half-open range of knots used to interpolate one exposure time.
struct KnotRange {
    std::size_t first, end;
};
KnotRange motion_knots(const std::vector<MotionKnot>&, const View&, double frame);
void check_geometry(const Acquisition&, const Geometry&);
void check_detector(const Acquisition&, const Detector&);
double divergence_of(const Acquisition&, const Geometry&);
Lattice lattice(const Grid&, detail::Array<double>& offsets);
Rays prepare(const Acquisition&, const Geometry&, const Grid&, const Detector&, std::vector<Row>&);
void expand_background(Device, const Grid&, std::size_t bin, const float* coarse, float* output,
                       bool add, const CoarseBackground&);
void add_background(Device, const Grid&, float* output, const CoarseBackground&);
}  // namespace vc_tomography::projection::kernel
