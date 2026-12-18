#pragma once
#include "vc_tomography/projection_matching.hpp"

namespace vc_tomography::projection {

// Peak attenuation, centre XYZ, lower triangular L in row order
// (xx, yx, yy, zx, zy, zz). Coordinates and L are in continuous voxel
// indices. The covariance is L L^T with strictly positive diagonal of L.
struct Gaussian {
    double v[10]{};
};

// Analytic integral on each calibrated line, averaged over detector and
// exposure samples. Each component extends beyond the rendering grid.
// Skip rays farther than cutoff standard deviations, or use 0 for all rays.
std::vector<float> project_gaussians(const Projector&, std::span<const Gaussian>, double cutoff = 6,
                                     bool cached_float = false, bool footprint = false);
std::vector<float> gaussian_volume(const Grid&, std::span<const Gaussian>, Device = Device::CPU, double cutoff = 6);

struct GaussianLoss {
    double cost = 0;  // half the weighted sum of squared line residuals
    std::vector<Gaussian> gradient;  // derivatives in the input layout
};
GaussianLoss gaussian_loss(std::span<const JointScan>, std::span<const Gaussian>, double cutoff = 6,
                           bool cached_float = false, bool sampled = false, bool footprint = false);

// Fit signed amplitudes of a regular 3D Gaussian lattice through the
// sampled plans. Width is sigma in units of pitch. Project initial_volume
// into the lattice, and return the fitted density on the original grid.
JointResult gaussian_lattice_reconstruct(std::span<const JointScan>, int pitch, double width,
                                         const JointOptions& = {});

struct GaussianOptions {
    int iterations = 20;
    double cutoff = 6;
    // Maximum shift in initial local standard deviations per coordinate,
    // and maximum log diagonal scale / shear in the same local frame.
    // Zero freezes the corresponding parameters.
    double position_limit = 2, shape_limit = 1;
    // A unit step in the signed peak parameter changes attenuation by
    // peak_scale. Positive mode uses a relative parameter and positive seeds.
    double peak_scale = 1;
    bool positive = false;
    // Optionally cache recentered, normalized rays and evaluate the line
    // kernel in float32 (24 bytes per subray). Sums remain double or fixed.
    bool cached_float = false;
    // Sample the mixture on the shared grid, then apply each plan and its
    // transpose. Supports Fourier plans. Incompatible with cached_float.
    bool sampled = false;
    bool footprint = false;
};
struct GaussianResult {
    std::vector<Gaussian> components;
    double initial_cost = 0, cost = 0;
    int iterations = 0, evaluations = 0;
    std::string termination;
};
GaussianResult fit_gaussians(std::span<const JointScan>, std::span<const Gaussian> initial,
                             const GaussianOptions& = {});

}  // namespace vc_tomography::projection
