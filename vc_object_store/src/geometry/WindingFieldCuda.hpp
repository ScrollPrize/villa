#pragma once
// The winding field levels (geometry/WindingFieldKernels.hpp) solved, and a surface fitted to a field
// (geometry/WindingSurfaceFitKernels.hpp), on a CUDA device.
#include "geometry/WindingSurfaceFitKernels.hpp"
#include "geometry/WindingMapKernels.hpp"

namespace vc::geometry::winding_field {

// Starts the CUDA runtime on `device`: the first call in a process takes most of a second.
void startCuda(int device);

// All levels, coarsest first; returns the winding number at the nodes of the last level. The
// levels of few nodes are solved on the host and handed to `device`, where every array then
// stays until the last level is solved.
std::vector<double> solveLevelsCuda(const std::vector<LevelInput>& inputs, const SolveOptions& options,
                                    std::vector<LevelOutcome>& outcomes, int device);

// One level of the winding map (geometry/WindingMapKernels.hpp) on `device`.
MapOutcome solveMapLevelCuda(const MapLevelInput& input, const MapSolveOptions& options, std::vector<double>& values, int device);

// fitSurface (geometry/WindingSurfaceFitKernels.hpp) on `device`.
SurfaceFitOutcome fitSurfaceCuda(const FieldNodes& field, const SurfaceFit& fit, std::vector<double>& xyz, int device);

}
