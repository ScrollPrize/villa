#pragma once
// Alternating 3D reconstruction and refinement in the measured detector frame.
#include <algorithm>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include "vc_tomography/calibration/transfer.hpp"
#include "vc_tomography/common.hpp"
#include "vc_tomography/directional_tv.hpp"
#include "vc_tomography/projector.hpp"

namespace vc_tomography { struct FourierFilterSpec; }

namespace vc_tomography::projection {

// Two detector positions registered to the same feature at nearly equal
// (or opposite) angles. The vertical comparison plane passes through xy in
// the sample frame. Use an estimate of the feature depth for divergent rays.
struct RayPair {
    View a, b;
    std::array<double, 2> xy{};
};
// B minus A in height and across-beam position, in stored pixels.
std::vector<std::array<double, 2>> pair_offsets(const Acquisition&, const Geometry&, const std::vector<RayPair>&);

struct OpposedOptions {
    int tile_rows = 16, tile_cols = 64;
    double position_tolerance = .01;  // detector pixels at the target intercept
    double angle_tolerance = .01;     // units of the nominal angle per frame
};
struct OpposedPrediction {
    std::vector<float> values;
    // Maxima over the centre, corners and edge midpoints of each tile.
    double position_error = 0, angle_error = 0;
    double slope_error = 0;  // transverse separation per unit depth, including vertical tilt
};
// Predict target windows from opposed measured rays in the same scan.
// Source values are contiguous [view, frame, row, column]. Each source
// view identifies the middle frame and the common top-left pixel of its
// consecutive windows. Target frames must not occur in any source block.
// Locally match horizontal direction and position on the stage plane,
// then interpolate the data with Lanczos3, without fitting a target image.
OpposedPrediction predict_opposed(const Acquisition&, const Geometry&, const Detector& target,
                                  const Detector& source, int frames, std::span<const float> values,
                                  const OpposedOptions& = {}, Device = Device::CPU);

// Build inputs for calibration::fit_column_phase from paired native
// intensities [view, row, column]. The second stack has already been
// reversed and aligned, e.g. by predict_opposed. Frequencies are radial
// cycles/pixel. Coherence is the magnitude of the normalized cross spectrum.
std::vector<calibration::OpposedBin> opposed_bins(int rows, int cols, std::span<const float> observed,
                                                 std::span<const float> aligned, double low, double high,
                                                 double min_coherence, Device = Device::CPU);

struct MatchOptions {
    // Only named parameters can move. Each value is the maximum absolute
    // departure from the supplied calibration over the ENTIRE fit, in that
    // parameter's own units. The reference tile's pose and scale stay fixed.
    std::map<std::string, double> bounds;
    int cycles = 3;            // geometry updates, plus one final reconstruction
    int iterations = 12;       // CGLS steps, or 0 to match at a fixed initial_volume (cycles = 1)
    int matching_steps = 2;    // damped Gauss-Newton steps at a fixed volume
    std::size_t samples = 32768;  // stratified positive-weight detector samples for matching
    double ridge = 0;          // coefficient of ||volume - initial_volume||^2
    double huber = 0;          // threshold in line integrals, 0 for squared loss
    double prior = 0.01;       // cost at one bound = prior^2 times the initial robust data cost
    int column_lag = 0;        // >0 matches differences within a row, in detector samples
    double ramp_limit = 1;     // maximum gain of the optional XY ramp preconditioner (1 disables)
    bool predict_transmission = false;  // also forecast open-beam-normalized intensity on held-out views
    calibration::geometry_calibration::Log log;  // optional reconstruction and matching progress
    std::vector<RayPair> pairs;  // optional registered training features in overlapping tiles
    double pair_scale = 0;      // line integral equivalent of one pixel of pair error
    double pair_huber = 0.25;   // robust threshold on the length of the offset, in pixels
    // Host volume on the reconstruction grid. Empty means zero. The
    // estimate must itself be independent of every held-out exposure.
    std::span<const float> initial_volume{};
};

struct MatchStep {
    int cycle = 0, rank = 0;   // numerical rank before damping and prior
    double before = 0, after = 0;  // robust RMS at fixed volume, including scaled pairs when present
    double pair_before = 0, pair_after = 0;  // unweighted RMS ray separation, in pixels
    double fraction = 0;      // fraction of the bounded step accepted, zero if rejected
};

struct MatchResult {
    Geometry geometry;
    std::vector<float> volume;  // empty for fixed-volume matching, as is training_rms
    std::vector<float> initial_prediction, prediction;  // for held_out only
    std::vector<float> initial_transmission, transmission;  // optional, before detector blur and phase effects
    std::vector<double> training_rms;                   // weighted, after each reconstruction
    std::vector<MatchStep> steps;
    std::map<std::string, double> changes;
    std::size_t samples = 0;
};

// Host arrays of detector.pixels() line integrals and optional non-negative
// inverse variances (0 excludes the measurement, even if non-finite).
struct Measurements {
    const Detector& detector;
    const float* values;
    const float* weights = nullptr;
};

// One calibrated acquisition of a common voxel array. The plan expresses
// the shared voxel centres in this acquisition's coordinate system. Supply
// measured line integrals on a common attenuation scale in host memory.
struct JointScan {
    const Projector& plan;
    std::span<const float> values;
    std::span<const float> weights{};  // optional inverse variances, zero masks a detector sample
    double weight = 1;                // multiplier for this scan's squared residuals
};

// Approximate the local normal operator on a contiguous slab. Fold the
// inner steps into one fixed positive depth-coupled Fourier filter per
// outer iteration. Steps 0 and 1 retain the ordinary preconditioner.
struct GramOptions {
    int steps = 0;
    int rank = 3;  // maximum number of shared transverse filters
    std::array<int, 2> tiles{1, 1};  // overlapping local models in Y, X order
};

// Synchronous after accepted steps, never on line-search trials. With a
// visitor, an empty schedule selects every step. Return false to stop at
// this iterate. No extra snapshots or reductions when disabled.
template<class Snapshot>
struct IterationCheckpoints {
    std::vector<int> steps;
    std::function<bool(int, double, Snapshot)> visit;

    void validate(int limit) const {
        if (!steps.empty() && !visit) throw Error("checkpoint steps require a callback");
        int last = 0;
        for (int step : steps) {
            if (step <= last || step > limit)
                throw Error("checkpoint steps must be strictly increasing and in [1, iterations]");
            last = step;
        }
    }
    bool requested(int step) const {
        return visit && (steps.empty() || std::binary_search(steps.begin(), steps.end(), step));
    }
};

struct JointOptions {
    int iterations = 12;
    double ridge = 0, ramp_limit = 1;
    std::span<const float> initial_volume{};
    calibration::geometry_calibration::Log log;
    GramOptions gram{};
    // One-based step, training RMS and owned density on the output grid.
    IterationCheckpoints<std::vector<float>> checkpoints{};
};

struct JointResult {
    std::vector<float> volume;
    double training_rms = 0;       // weighted over all unmasked measurements
    std::vector<double> scan_rms;  // in input order
};

// Optional accelerated voxel updates instead of CGLS. Supply a TV operator
// on the plans' device and grid, already oriented for a directional penalty.
// The operator retains its field and scratch across calls. The weights are
// per outer step, in volume units. Zero weights give a projection-only control.
struct JointProximal {
    DirectionalTV& tv;
    DirectionalTVWeights weights;
    int iterations = 8;  // inner steps of the Euclidean TV prox
    bool positive = true;
};

// Joint weighted CGLS with fixed per-scan geometry. Plans may have different
// detector sizes, origins, sampling pitches, trajectories and quadrature.
// They must use the same device and refer to the same voxels in index order.
// The caller is responsible for the inter-scan registration and the split
// between training and held-out exposures.
// With prox, line-minimise along the preconditioned negative data gradient
// at the extrapolated density, then apply prox to the full density.
// An optional linear detector response R models observations as R A x.
// Apply it separately to each detector window before weighting. All windows
// must then have the response shape. The Gram preconditioner models A only.
JointResult joint_reconstruct(std::span<const JointScan> scans, const JointOptions& = {},
                              const JointProximal* prox = nullptr, const FourierFilterSpec* response = nullptr);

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

// By default both steps use train. Optional separate matching data can keep
// native detector sampling during geometry updates on a coarser reconstruction.
// Entire held-out exposures are excluded from BOTH inputs. Keep the initial
// calibration independent too. Reconstruction workspace stays on the device.
// To match an external reconstruction without CGLS, use iterations = 0,
// cycles = 1 and supply initial_volume. Match directly against train.
// Only the sampled training rays and optional held_out rays are traced.
MatchResult refine(const Acquisition&, const Geometry&, const Grid&, const Measurements& train,
                   const MatchOptions&, const Detector& held_out = {}, Device device = Device::CPU,
                   const Measurements* matching = nullptr);

struct PositionError {
    double row = 0, col = 0;  // displacement from prediction to observation, stored pixels
    double correlation = 0;
    bool accepted = false;
};

struct OpposedStageFit {
    Geometry geometry;  // candidate only, validate on independent measurements
    std::map<std::string, double> changes;
    std::size_t used = 0;
    double rms_before = 0, rms_after = 0;  // training shift lengths in the linear model
    bool at_limit = false;
};

// Fit the first vertical and second horizontal harmonics of stage motion
// from phase-corrected opposing predictions on training exposures. Use
// score(..., margin >= 2).positions in target order. Rejected registrations
// are ignored. Both the component limit and radial Huber threshold use pixels.
OpposedStageFit fit_opposed_stage(const Acquisition&, const Geometry&, const Detector& target,
                                  const Detector& source, std::span<const PositionError> positions,
                                  double limit, double huber = .25, int iterations = 10);

// Gradient and negative Hessian of the gradient-image correlation at zero
// displacement, in detector pixel coordinates (row, col, rr, rc, cc).
// Add these across the desired windows BEFORE locating the common peak.
using CorrelationTerms = std::array<double, 5>;
// Near-zero estimate in stored pixels. Both values are NaN if the quadratic
// has no well-defined maximum, for example in a patch without texture.
std::array<double, 2> pooled_shift(const CorrelationTerms& total);

struct PredictionScore {
    double rms = 0, relative_rms = 0, bias = 0;  // unregistered, all measurements
    std::vector<double> view_rms;
    std::vector<PositionError> positions;        // one per window when margin > 0
    std::vector<CorrelationTerms> correlation_terms;  // one per window when pooled is true
    std::size_t accepted = 0;
    double mean_row = NAN, mean_col = NAN, median_distance = NAN;
};
// Compare the two host arrays without fitting any scale, offset or geometry.
// Optional separate subpixel registration of each detector window. Use margin
// >= 2 (in samples) to enable it. Independently, pooled enables additive
// subpixel correlation statistics on windows of at least 9 by 9 samples.
PredictionScore score(const Detector&, const float* predicted, const float* measured, int margin = 0,
                      double min_correlation = 0.5, Device device = Device::CPU, bool pooled = false);

}  // namespace vc_tomography::projection
