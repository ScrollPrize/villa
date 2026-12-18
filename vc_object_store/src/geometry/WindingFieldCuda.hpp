#pragma once
// The winding field levels (geometry/WindingFieldKernels.hpp) solved, and a surface fitted to a field
// (geometry/WindingSurfaceFitKernels.hpp), on a CUDA device.
#include "geometry/WindingFlattenKernels.hpp"
#include "geometry/WindingSeamKernels.hpp"
#include "geometry/WindingSurfaceFitKernels.hpp"

#include <memory>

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

// The surfaces of a stitch on `device`, there for its seams and its flattening.
struct SeamSurface { SeamGrid grid; const FlatPoints* xyz; const FlatSources* valid; };
// A device's memory, bytes.
std::size_t cudaDeviceBytes(int device);
class StitchCuda {
public:
    StitchCuda(const std::vector<SeamSurface>& surfaces, int device);
    ~StitchCuda();
    // fitSeam (geometry/WindingSeamKernels.hpp) of every seam (`only` not empty: of those it marks; the others are left
    // empty): seam k is of surfaces k and k + 1.
    std::vector<SeamOutcome> fit(const std::vector<SeamStrip>& seams, const SeamOptions& options, const std::vector<uint8_t>& only = {}) const;
    // flattenSections (geometry/WindingFlattenKernels.hpp): section k is surface k; `shift`, `share`, `meet`, `cut` and `keep`: seam
    // k's (FlatSection's), put on the device here; `cutSeam` (flattenSections) is told of the samples cut, which are
    // cut on the device here.
    // The surfaces leave the device once the stitched surface is read from them: nothing else of this after it.
    SeamGrid flatten(std::vector<FlatSection> sections, const std::vector<std::vector<float>>& shift, const std::vector<std::vector<float>>& share,
                     const std::vector<std::vector<float>>& meet, const std::vector<std::vector<float>>& cut, const std::vector<std::vector<float>>& keep, SeamGrid flat, const FlatOptions& options, std::vector<FlatStage>& stages, std::vector<FlatMapChecked>& checked,
                     const std::function<void(const std::string&)>& tell, FlatPoints& xyz, FlatSources& valid,
                     const std::function<void(const FlatSamples&, int)>& cutSeam = {}) const;
private:
    struct Held;
    std::unique_ptr<Held> held_;
    int device_;
};

}
