#pragma once
// Alternating 3D reconstruction and refinement in the measured detector frame.
#include <map>
#include <optional>
#include <span>
#include "vc_tomography/projector.hpp"

namespace vc_tomography::projection {

// One calibrated acquisition of a common voxel array. The plan expresses
// the shared voxel centres in this acquisition's coordinate system. Supply
// measured line integrals on a common attenuation scale in host memory.
struct JointScan {
    const Projector& plan;
    std::span<const float> values;
    std::span<const float> weights{};  // optional inverse variances, zero masks a detector sample
    double weight = 1;                // multiplier for this scan's squared residuals
};

struct JointOptions {
    int iterations = 12;
    double ridge = 0, ramp_limit = 1;
    std::span<const float> initial_volume{};
    calibration::geometry_calibration::Log log;
};

struct JointResult {
    std::vector<float> volume;
    double training_rms = 0;       // weighted over all unmasked measurements
    std::vector<double> scan_rms;  // in input order
};

// Joint weighted CGLS with fixed per-scan geometry. Plans may have different
// detector sizes, origins, sampling pitches, trajectories and quadrature.
// They must use the same device and refer to the same voxels in index order.
// The caller is responsible for the inter-scan registration and the split
// between training and held-out exposures.
JointResult joint_reconstruct(std::span<const JointScan> scans, const JointOptions& = {});

// Optional coarse component of a direct solve. The background and the
// selected scan's grid share a coordinate system. All observations must
// already be residuals relative to this registered background.
struct CoarseBackground {
    // With no coarse update, use the first scan's coordinates and add the
    // filtered prior alone. Every supplied adjoint remains outside the taper.
    std::optional<std::size_t> scan;
    Grid grid;
    std::span<const float> values;
    double transition = .08;       // fraction of each transverse passband tapered to zero
    std::array<int, 2> padded{};   // FFT shape (y, x), zeros select smooth sizes
    bool correction_only = false;  // subtract the unfiltered, resampled background again
    int spatial_radius = 0;        // optional finite impulse response radius in fine pixels, 0 uses the full FFT
};

// Filtered corrections from one scan's remaining detector error.
// Use a high-pass response for a fine-detail update. Sampling of gain
// follows Projector::filtered_backproject, with scan indexed from zero.
struct ResidualPass {
    std::size_t scan;
    std::span<const float> gain;
    // Optional real, even filter before weighting and detector regridding.
    // A width W uses W+1 bins on a symmetric extension to 2W samples.
    std::span<const float> detector_gain{};
    int iterations = 1;  // recompute the residual at the current estimate each time
};

// Single weighted backprojection, optionally with a separate radial line
// response per scan. Scaling (including density compensation) is explicit.
// Optional view multipliers are applied to pixel weights before scan
// weights. Empty responses give the weighted RHS for the supplied operators.
// A nonempty detector_gains table has one entry per scan. Each response
// uses the same layout as ResidualPass::detector_gain and acts on the
// masked input before weighting. It does not alter subsequent residuals.
std::vector<float> joint_backproject(std::span<const JointScan> scans,
                                     std::span<const std::vector<float>> gains = {},
                                     std::span<const std::vector<float>> view_weights = {},
                                     const CoarseBackground* background = nullptr,
                                     const ResidualPass* residual = nullptr,
                                     std::span<const std::vector<float>> detector_gains = {});
// Write the same result into a caller-provided, contiguous host volume.
void joint_backproject_into(std::span<const JointScan> scans, std::span<float> output,
                            std::span<const std::vector<float>> gains = {},
                            std::span<const std::vector<float>> view_weights = {},
                            const CoarseBackground* background = nullptr,
                            const ResidualPass* residual = nullptr,
                            std::span<const std::vector<float>> detector_gains = {});

struct BackprojectionModel {
    std::vector<std::vector<float>> gains;         // DC through Nyquist for each plan
    std::vector<std::vector<float>> view_weights;  // one scalar per detector window
};

struct SplitFilter {
    std::vector<float> line_gain;      // DC through Nyquist of the transverse grid
    std::vector<float> detector_gain;  // DC through Nyquist of the measured row
};

// Move a smooth ramp C(f) = hypot(1, f / knee) to the measured rows and
// divide it out of the gridded line response. The pitches are in common
// object-space units after binning, knee in cycles per unit. An optional
// multiplier per line bin adjusts the target response before splitting it.
SplitFilter split_backprojection_filter(std::span<const float> gain, int width, double detector_pitch,
                                        double voxel_pitch, double knee, std::span<const double> factors = {});

// Calibrate a single-pass estimate on a representative training slab. The
// reference must use the same residual convention as the scans. Each patch
// gives (z,y,x) of the top left voxel of a square, in transverse index space.
// Use disjoint exposures for assessment and check transfer to other heights.
BackprojectionModel fit_backprojection(std::span<const JointScan> scans, std::span<const float> reference,
                                       std::span<const std::array<int, 3>> patches, int side = 512,
                                       int updates = 3, double regularization = .0003);

struct ProjectionGainFit {
    std::vector<double> gains;
    double sparse_weight;
    std::array<double, 2> squared_errors;  // sparse, dense, excluding the penalty
};

// Fit a linear combination of filter components on two calibration sets.
// Each row-major square Gram matrix contains normalized weighted inner
// products of [fixed prediction minus data, prediction of each component].
// Minimize the larger squared error plus regularization * ||gains - 1||^2.
// With a specified sparse_weight in [0,1], replace the maximum by that
// convex combination. Alternatively, minimize the regularized sparse error
// subject to the regularized dense error being at most dense_limit. A limit
// of 1 uses the dense reference error if its Gram was normalized by it.
// Entire test exposures must stay out of both Grams.
ProjectionGainFit fit_projection_gains(std::span<const double> sparse_gram, std::span<const double> dense_gram,
                                       std::optional<double> sparse_weight = {}, double regularization = .002,
                                       std::optional<double> dense_limit = {});

}  // namespace vc_tomography::projection
