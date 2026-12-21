#pragma once

#include <functional>
#include <tuple>
#include <utility>
#include "vc_tomography/fourier.hpp"
#include "vc_tomography/gaussians.hpp"

namespace vc_tomography::projection {

// Bits in a per-component mask or an iteration's update mask. Masking a
// component holds its parameters fixed, without removing its density.
enum GaussianGroup : std::uint8_t {
    GaussianAmplitude = 1, GaussianPosition = 2, GaussianCovariance = 4,
    GaussianGeometry = GaussianPosition | GaussianCovariance,
    GaussianAll = GaussianAmplitude | GaussianGeometry
};

struct GaussianSeed {
    // XYZ voxel units. Average the initialization volume over each cell,
    // or over its central XY plane. Peaks account for Gaussian overlap.
    std::array<int, 3> pitch{1, 1, 1};
    std::array<double, 3> sigma{.6, .6, .6};
    double threshold = 0;  // absolute cell mean, before normalization
    bool positive = false;
    bool average_z = true;
};

struct GaussianOptimizer {
    enum class Method { SGD, Adam };
    Method method = Method::Adam;
    // In Gaussian::v order. A zero rate freezes that coordinate, including
    // its Adam clock. Rates are in the native peak, XYZ and L coordinates.
    std::array<double, 10> rates{};
    double beta1 = .9, beta2 = .999, epsilon = 1.e-8;
    bool positive = false;
    double min_diagonal = 1.e-6;  // lower bound on updated Cholesky diagonals
};

struct GaussianAdaptation {
    // Negative thresholds disable an operation. Only fully trainable rows
    // participate. Priority is prune, split, then mutual-nearest merge.
    double prune_below = -1;     // absolute peak
    double split_above = -1;     // largest column norm of L, in voxels
    double merge_within = -1;    // Euclidean distance, in voxels
    double displacement = .5;    // fraction of the selected column for each child
    std::size_t max_components = 0;  // reject the entire edit above this count, 0 for no extra cap
};

struct GaussianEdits {
    std::size_t pruned = 0, split = 0, merged = 0;  // parent rows, parent rows, pairs
};

// Inner products for one parameter group. A cosine is defined only when
// both squared norms are positive. The maximum is over the current gradient.
struct GaussianGradientComparison {
    double dot = 0, squared = 0, reference_squared = 0, max_abs = 0;
};

// A branch point owned by the caller, independent of later field mutations.
// Copies share read-only device storage. Restore on the original field only.
class GaussianCheckpoint {
  public:
    std::size_t size() const;
    std::size_t bytes() const;
  private:
    friend class GaussianField;
    struct Impl;
    std::shared_ptr<Impl> impl_;
    explicit GaussianCheckpoint(std::shared_ptr<Impl> state) : impl_(std::move(state)) {}
};

// A persistent sampled mixture. Parameters, gradients, masks and optimizer
// history live on the selected device. Pointers below are device pointers
// (host addresses on CPU). Vector accessors explicitly copy to the host.
class GaussianField {
  public:
    GaussianField(const Grid&, std::span<const Gaussian>, Device = Device::CPU, double cutoff = 6);
    // The input may be a host volume or reside on the field's device.
    GaussianField(const Grid&, std::span<const float> volume, const GaussianSeed&,
                  Device = Device::CPU, double cutoff = 6, Device source = Device::CPU);
    ~GaussianField();
    GaussianField(const GaussianField&) = delete;
    GaussianField& operator=(const GaussianField&) = delete;

    Device device() const;
    const Grid& grid() const;
    std::size_t size() const;
    std::vector<Gaussian> components() const;
    std::vector<Gaussian> gradients() const;
    std::vector<std::uint8_t> trainable() const;
    void set_trainable(std::span<const std::uint8_t>, Device source = Device::CPU);
    // Write a contiguous [size(), 10] table on the field's device.
    void copy_components(double* out) const;
    void copy_gradients(double* out) const;

    // Borrowed until the next field operation. The caller owns out.
    const float* render();
    void render_into(float* out);
    // Render only zero-mask rows into a device volume, then remove them.
    // Returns the number removed. At least one row must remain trainable.
    // Survivors retain their order, masks and optimizer history.
    std::size_t extract_frozen_into(float* out);
    void forward(const Projector&, float* out);
    // Vector-Jacobian products replace the previous gradient. The caller
    // supplies d(loss)/d(prediction) or d(loss)/d(volume) in device memory.
    void backward(const Projector&, const float* derivative, std::uint8_t groups = GaussianAll);
    void backward_volume(const float* derivative, std::uint8_t groups = GaussianAll);
    // Consume a fresh gradient. Changing method or Adam betas clears history.
    void step(const GaussianOptimizer&);
    void reset_optimizer();
    // Includes masks, topology and Adam moments/clocks. Optionally preserve
    // the current VJP to compare optimizers or rates from exactly one pass.
    // Restore discards pending gradients unless the snapshot contains one.
    GaussianCheckpoint snapshot(bool include_gradient = false) const;
    void restore(const GaussianCheckpoint&);
    // Compare VJPs at the same parameters and masks, in amplitude, position,
    // covariance order. Optional bounds project the current descent direction
    // onto the feasible cone. The reference gradient is left unchanged.
    std::array<GaussianGradientComparison, 3> compare_gradient(const GaussianCheckpoint& reference,
                                                              bool positive = false, double min_diagonal = 0) const;
    GaussianEdits adapt(const GaussianAdaptation&);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    friend class GaussianBatch;
    float* workspace();
    void render_selected(float* out, const std::uint8_t* frozen_masks);
};

// Called once per scan with pointers on the plans' device. Write the derivative
// of the returned scalar w.r.t. the prediction when derivative is non-null.
// A score-only call supplies a null derivative. Null weights denote unit weights.
struct GaussianPrediction {
    const Projector& plan;
    const float *prediction, *target, *weights;
    float* derivative;
    std::span<double> scratch{};  // temporary device storage for reductions
};
using GaussianObjective = std::function<double(const GaussianPrediction&)>;

// Differences never cross detector windows. A pair specifies (column lag,
// coefficient), a triple (row lag, column lag, coefficient). Use the lesser
// endpoint weight and apply the offset only to the point term.
struct GaussianDetectorLoss {
    double line = 1, offset = 0, huber = 0;
    std::vector<std::pair<int, double>> differences;
    std::vector<std::tuple<int, int, double>> differences_2d;
    double operator()(const GaussianPrediction&) const;
};

// Objective for H A x - y. Each strip gets its own padded 2D transform.
// The plan and device scratch are shared by copies for serial use.
class GaussianDetectorResponse {
  public:
    GaussianDetectorResponse(Device, const FourierFilterSpec&, GaussianDetectorLoss);
    double operator()(const GaussianPrediction&) const;

  private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

class GaussianProjection;

// Stages the training data once. Plans must outlive the batch and its cached
// projections. An empty objective selects weighted least squares. The batch
// and its projections share scratch and are intended for serial use.
class GaussianBatch {
  public:
    explicit GaussianBatch(std::span<const JointScan>);
    ~GaussianBatch();
    GaussianBatch(const GaussianBatch&) = delete;
    GaussianBatch& operator=(const GaussianBatch&) = delete;
    Device device() const;
    const Grid& grid() const;
    // Save independent predictions. The input can be released or updated
    // immediately. All volume pointers refer to the batch's device.
    GaussianProjection project(GaussianField&);
    GaussianProjection project_volume(const float* volume);
    double differentiate_volume_into(const float* volume, float* gradient, const GaussianObjective& = {});
    double differentiate(GaussianField&, const GaussianObjective& = {}, std::uint8_t groups = GaussianAll);
    // Each entry is one update. For alternating training pass, for example,
    // {GaussianAmplitude, GaussianGeometry, GaussianAmplitude, ...}.
    std::vector<double> optimize(GaussianField&, const GaussianOptimizer&, std::span<const std::uint8_t> schedule,
                                 const GaussianObjective& = {});
  private:
    friend class GaussianProjection;
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

// Immutable prediction on the batch device. Scoring never reprojects.
// adjoint_into writes d(loss)/d(volume) using the original scan plans.
class GaussianProjection {
  public:
    Device device() const;
    const Grid& grid() const;
    std::size_t bytes() const;
    double score(const GaussianObjective& = {}) const;
    double adjoint_into(float* gradient, const GaussianObjective& = {}) const;
  private:
    friend class GaussianBatch;
    struct Impl;
    std::shared_ptr<Impl> impl_;
    explicit GaussianProjection(std::shared_ptr<Impl> cache) : impl_(std::move(cache)) {}
};

}  // namespace vc_tomography::projection
