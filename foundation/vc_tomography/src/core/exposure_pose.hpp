#pragma once
#include "vc_tomography/projector.hpp"

namespace vc_tomography::projection::kernel {

struct ExposurePose {
    MotionKnot motion;
    double angle, height;
};

// Detector position and time are in stored rows and periods from the
// exposure centre. The caller has already checked the geometry and view.
ExposurePose exposure_pose(const Acquisition&, const Geometry&, const View&, double shutter_row, double time);

}  // namespace vc_tomography::projection::kernel
