#pragma once
#include "vc_tomography/calibration/refill.hpp"
#include "vc_tomography/gaussians.hpp"

namespace vc_tomography::projection {

// One local 3D model, which can see many different detector windows. Grids
// may be at different heights. All regions share a single scan and geometry.
// Optional background is a fixed voxel volume in the same object frame,
// reprojected at every trial geometry. Build it and the seeds on train only.
struct GaussianRegion {
    const Grid& grid;
    std::span<const Gaussian> initial;
    Measurements train, matching, validation;
    const Detector* held_out = nullptr;  // prediction only, never supply measurements
    std::span<const float> background{};
};

// Consecutive frames from one stretch, in the same scan. The acquisition
// supplies the row count, readout direction convention and frame period.
struct BeamTrace {
    int stretch, first;
    std::span<const double> levels, centres;
    double raster_s;
};

struct GaussianCalibrationOptions {
    std::map<std::string, double> bounds;
    GaussianOptions object{.iterations = 80};  // direct double precision line model
    int cycles = 6;
    double prior = .01;  // relative matching RMS penalty per bound
    double minimum_gain = 0;  // require strictly greater fractional RMS reduction in every region
    std::optional<BeamTrace> beam;
    calibration::geometry_calibration::Log log;
    // Positive lag fits within-row differences in both reconstruction and
    // matching. Validation must improve on both lines and their differences.
    int column_lag = 0;
};

struct GaussianCalibrationStep {
    double matching_before = 0, matching_after = 0;
    int trials = 0, geometry_rank = 0;
    std::map<std::string, double> surviving;  // matching Jacobian norm after / before object response
    std::vector<int> object_rank;  // per region, before geometry regularization
};

struct GaussianRegionResult {
    std::vector<Gaussian> initial_components, components;  // refitted at input and selected geometry
    std::vector<float> initial_prediction, prediction;      // only for held_out
    double validation_before = 0, validation_candidate = 0;
    double difference_before = 0, difference_candidate = 0;  // validation, when column_lag > 0
    int initial_iterations = 0, total_iterations = 0;      // includes all backtracking trials
};

struct GaussianCalibrationResult {
    bool accepted = false;
    Geometry geometry;
    std::map<std::string, double> changes, candidate_changes;
    std::optional<calibration::BeamPhase> clock;
    std::vector<GaussianCalibrationStep> steps;
    std::vector<GaussianRegionResult> regions;
};

// Profile the response of train-only anisotropic Gaussian fits. Only matching
// selects geometry steps. Validation accepts or rejects one final candidate.
// All exposure roles are disjoint even between regions or different crops.
GaussianCalibrationResult refine_gaussians(const Acquisition&, const Geometry&, std::span<const GaussianRegion>,
                                            const GaussianCalibrationOptions&, Device = Device::CPU);

}  // namespace vc_tomography::projection
