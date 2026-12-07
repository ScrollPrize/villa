#pragma once
// The winding field levels (geometry/WindingFieldKernels.hpp) solved on a CUDA device.
#include "geometry/WindingFieldKernels.hpp"

namespace vc::geometry::winding_field {

// All levels, coarsest first, with every array on `device` until the last level is solved;
// returns the winding number at the nodes of the last level.
std::vector<double> solveLevelsCuda(const std::vector<LevelInput>& inputs, const SolveOptions& options,
                                    std::vector<LevelOutcome>& outcomes, int device);

}
