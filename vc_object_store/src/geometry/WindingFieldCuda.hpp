#pragma once
// The winding field levels (geometry/WindingFieldKernels.hpp) solved, and a surface fitted to a field
// (geometry/WindingSurfaceFitKernels.hpp), on a CUDA device.
#include "geometry/WindingFlattenKernels.hpp"
#include "geometry/WindingSeamKernels.hpp"
#include "geometry/WindingSurfaceFitKernels.hpp"

namespace vc::geometry::winding_field {

// Starts the CUDA runtime on `device`: the first call in a process takes most of a second.
void startCuda(int device);

// All levels, coarsest first; returns the winding number at the nodes of the last level. The
// levels of few nodes are solved on the host and handed to `device`, where every array then
// stays until the last level is solved.
std::vector<double> solveLevelsCuda(const std::vector<LevelInput>& inputs, const SolveOptions& options,
                                    std::vector<LevelOutcome>& outcomes, int device);

// The levels of the winding map (geometry/WindingMapKernels.hpp) on `device`, coarsest first, each on the ladder of
// those before it.
// fitSurface (geometry/WindingSurfaceFitKernels.hpp) on `device`.
SurfaceFitOutcome fitSurfaceCuda(const FieldNodes& field, const SurfaceFit& fit, std::vector<double>& xyz, int device);

// flattenPlaces (geometry/WindingFlattenKernels.hpp) on `device`.
std::vector<double> flattenPlacesCuda(FlattenGrid grid, const std::vector<double>& xyz, const std::vector<uint8_t>& valid, double unit, int steps, double rate,
                                      FlattenOutcome& outcome, const std::function<void(const std::string&)>& tell, int device);

// fitSeam (geometry/WindingSeamKernels.hpp) of every seam on `device`: seam k is of surfaces k and k + 1, which are
// all put on the device first.
struct SeamSurface { SeamGrid grid; const std::vector<float>* xyz; const std::vector<uint8_t>* valid; };
std::vector<SeamOutcome> fitSeamsCuda(const std::vector<SeamSurface>& surfaces, const std::vector<SeamStrip>& seams, const SeamOptions& options, int device);

}
