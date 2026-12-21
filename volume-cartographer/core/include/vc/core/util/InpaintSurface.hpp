#pragma once

#include <opencv2/core/mat.hpp>

namespace vc::core::util {

// Ceres-powered inpainting of invalid cells in a tifxyz-style point grid.
//
// A cell is invalid if any channel is non-finite or x == -1 (sentinel). For
// each connected component of invalid cells that does NOT touch the grid
// border (i.e. genuine interior holes), the function solves a small
// least-squares problem on a dilated ROI with two losses:
//   - DistLoss: preserve 4-neighbor grid spacing (target = unit voxels apart)
//   - StraightLoss: penalize bending along grid rows/columns
// Boundary-ring cells around the ROI are fixed. The unknowns are the invalid
// interior cells, seeded by a 4-neighbor diffusion pass relaxed to the
// harmonic fill of the hole from its rim.
//
// unit <= 0 (the default) takes the target spacing from the median
// 4-neighbor distance between the known cells of each ROI, i.e. the grid step
// of the surface (1 / scale voxels for a tifxyz); a positive unit is used as
// given.
//
// Cells touching the grid border are left untouched (legitimate outer
// padding). Returns the number of invalid cells that were filled in.
int inpaintSurfaceHoles(cv::Mat_<cv::Vec3f>& points,
                        double unit = 0.0,
                        int max_iters = 2000);

// Opt-in conservative nonlinear Koiter developable (K=0) + isometric shell
// inpainting for nonnegative voxel grids (~2 voxels per step).
// Uses the same invalid-cell convention as inpaintSurfaceHoles (x == -1 or any
// nonfinite channel), leaves holes open unless isolated by a seven-node
// observed margin (8-connected, <= 6000 nodes, each extent <= 112), and
// requires no CT or learned weights. Any non-zero cell in the optional
// excluded_mask (when non-empty, must match points.size()) is treated as
// deliberately excluded: it is never filled, never used as an anchor, and any
// component containing or guarded by an excluded cell is skipped. Factors a
// clamped linear Hessian seed with Eigen, then refines the coupled 3D shell
// energy with Ceres LM (SPARSE_NORMAL_CHOLESKY, single thread). Rejects a whole
// component atomically if any new 4-edge is <= 0.001 or > 8 voxels, or if any
// mesh triangle it completes collapses or flips against the surrounding surface.
// Returns the number of cells written; no implicit fallback to
// inpaintSurfaceHoles.
// Repairs are inferred geometry. Inspect on a copy before accepting a fill.
int inpaintSurfaceHolesKoiter(cv::Mat_<cv::Vec3f>& points,
                              int max_iters = 50,
                              const cv::Mat1b& excluded_mask = {});

} // namespace vc::core::util
