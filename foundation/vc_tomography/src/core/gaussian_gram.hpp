#pragma once
#include "core/projector_cgls.hpp"
#include "vc_tomography/gaussians.hpp"

namespace vc_tomography::projection::kernel::gauss {
// The local spectral model uses dense depth matrices at every knot.
// Bound the double-precision table to 67 MiB, including both triangles.
inline void check_gram_depth(int depth) {
    if (depth > 64) throw Error("Gram filtering supports up to 64 depth layers per slab");
}

// The axial matrix maps orthogonalized coefficients to sampled planes
// or (for continuous plans) to Gaussian peaks. It has grid.shape[0] columns.
// An empty matrix denotes the voxel basis (identity).
std::unique_ptr<GradientFilter> gram_filter(std::span<const JointScan> scans, const Grid& grid,
        int pitch, double width, bool continuous, std::span<const float> axial,
        const JointOptions& options);
}  // namespace vc_tomography::projection::kernel::gauss
