#pragma once
// A measured frame, in its own detector coordinates. No angle binning, row
// resampling, merging of turns or interpolation between tiles.
#include <array>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "vc_tomography/calibration/geometry_calibration.hpp"

namespace vc_tomography::projection {

using calibration::geometry_calibration::Acquisition;
using calibration::geometry_calibration::Parameters;

// Coordinates are those of calibration::geometry_calibration, in stored
// detector pixels. Index (0,0,0) is centred at origin. Steps may be signed.
// Values are attenuation per unit of length. Set length_unit to 1 for
// attenuation per pixel, or pixel_um * 1e-4 for attenuation per cm.
struct Grid {
    std::array<int, 3> shape{};  // z,y,x, contiguous x
    std::array<double, 3> origin{}, spacing{1, 1, 1};  // x,y,z
    double length_unit = 1;
    // Optional first slice centres along Z, starting at origin[2]. Store
    // equal-depth slabs consecutively in shape[0] planes, skipping the gaps.
    std::vector<double> slab_origins;
    std::size_t voxels() const;
};

// Residual motion at a frame of one stretch, in the direction of increasing
// axis column, stage lift and encoder angle. Linear in fractional frame
// between knots and held at the ends. Order by scan, stretch, frame.
struct MotionKnot {
    int scan = 0, stretch = 0, frame = 0;
    double column = 0, row = 0, angle = 0;  // pixels, pixels, radians
    // Residual rotation in the detector plane and log of the relative
    // isotropic magnification, both about the principal ray.
    double roll = 0, log_magnification = 0;
    // Changes to the radial and decentering terms of the detector map.
    // Coefficients in pixels, both axes normalized by the column scale.
    double radial = 0, decenter_x = 0, decenter_y = 0;
};
struct Geometry {
    Parameters parameters;
    // Signed inverse source distance per pixel. NaN uses the calibrated
    // horizontal fan (or per_depth in its absence) in BOTH dimensions.
    double divergence = std::nan("");
    std::vector<MotionKnot> motion;
    // Image magnification about the principal ray, in both detector axes.
    // One ratio per scan, 1 at the reference tile. Empty means all ones.
    std::vector<double> magnification;
};

// A patch starts at the centre of (row, col) of one stored exposure.
// Frame numbers are local to the stretch, as for a calibration Sighting.
struct View {
    int scan = 0, stretch = 0, frame = 0;
    double row = 0, col = 0;
};
struct Detector {
    std::vector<View> views;
    int rows = 0, cols = 0;
    double row_step = 1, col_step = 1;  // bin widths and pitches in stored pixels
    int row_samples = 1, col_samples = 1, time_samples = 1;  // midpoint quadrature per bin
    std::vector<double> exposure;  // one gate width in frame periods per scan, empty for instantaneous
    std::size_t pixels() const;    // views * rows * cols
};

struct Line {
    std::array<double, 3> point, direction;  // sample XYZ at stage depth 0, and change per pixel of depth
};
Line ray(const Acquisition&, const Geometry&, const View&);
std::vector<Line> rays(const Acquisition&, const Geometry&, const std::vector<View>&);

// Approximate parallel rows for a fast slice reconstruction. Use the true
// calibrated line at a reference depth, then neglect its variation away
// from that plane. Values and weights are [height, view, column], angles
// are [height, view] in MosaicCanvas convention. Inputs and results on host.
struct SliceRows {
    std::vector<float> values, weights, angles;
};
SliceRows slice_rows(const Acquisition&, const Geometry&, const Detector&, const float* measurements,
                     const std::vector<double>& heights, std::array<double, 2> reference_xy,
                     Device = Device::CPU);
// Same gather with disjoint contiguous arrays on the selected device. Only
// the angles [height, view] return to the host for MosaicCanvas::add.
std::vector<float> slice_rows_into(const Acquisition&, const Geometry&, const Detector&,
                                   std::span<const float> measurements, const std::vector<double>& heights,
                                   std::array<double, 2> reference_xy, std::span<float> values,
                                   std::span<float> weights, Device = Device::CPU);

// Approximate a coarse correction from equal-variance, unmasked residuals.
// Compute each residual at its own original pose before calling this routine.
// Consecutive windows on one stretch share a representative heading and
// mean beam height. Reject groups exceeding either span (radians, pixels).
// For identical operators the mean with weight equal to the group size
// preserves the least-squares minimizer, including the last partial group.
struct GroupedResiduals {
    Detector detector;
    std::vector<float> values, weights;
};
GroupedResiduals group_residuals(const Acquisition&, const Geometry&, const Detector&,
                                 std::span<const float> residuals, int group_size,
                                 double max_angle, double max_height, Device = Device::CPU);

// Restore recorded trajectories from the masters without running a calibration
// or reading projection intensities. Masters, when supplied, are in calibration order.
struct AcquisitionData {
    Acquisition acquisition;
    Geometry geometry;
    std::vector<double> exposure;
};
AcquisitionData from_calibration(const std::string& calibration_json, const std::vector<std::string>& masters = {});
// A solver parameter object (parameters_json) plus divergence and residual motion.
// This is a projector model, separate from the slice reconstructor's geometry.json.
std::string geometry_json(const Acquisition&, const Geometry&);
Geometry parse_geometry(const Acquisition&, const std::string& text);

namespace kernel { class Stacked; struct GaussianAccess; }
struct CoarseBackground;

// Reusable plan. Pointers are contiguous float32 arrays on the plan's device.
// forward and adjoint are linear transposes (averaged line integrals).
// transmission averages exp(-integral) over subrays. The output is relative
// to a flat field. It does not include propagation phase contrast or noise.
class Projector {
  public:
    // An optional transverse block mean before projection. The adjoint
    // distributes each coarse voxel back to the same block with weight 1/b².
    // Both methods still use the original, fine volume shape.
    // Nonempty fourier_groups selects the approximate Fourier-slice operator
    // for line integrals. Supply a dense zero-based direction group per view.
    // Each group's rays must be nearly parallel in the transverse grid.
    // With fourier_bidirectional, the same transverse Fourier line can
    // serve both directions. All detector coordinates remain independent.
    // Six taps per axis use 1.5x padding. Four taps with 1.375x padding
    // trades interpolation accuracy for a smaller grid and fewer scatters.
    // Keep the default ray operator for transmission and independent scoring.
    // Optional shared Gaussian lower factor (xx,yx,yy,zx,zy,zz) in grid
    // index units. Input values become peak strengths on the centre grid.
    Projector(const Acquisition&, const Geometry&, const Grid&, const Detector&, Device = Device::CPU,
              int xy_bin = 1, const std::vector<int>& fourier_groups = {}, int fourier_taps = 6,
              bool fourier_bidirectional = false, const std::vector<double>& fourier_gaussian = {});
    ~Projector();
    Projector(const Projector&) = delete;
    Projector& operator=(const Projector&) = delete;
    void forward(const float* volume, float* integrals) const;
    // Unaveraged quadrature for nonlinear responses on direct or Fourier plans.
    // Each sample is a full contiguous sinogram. The sample index runs
    // over (row, time, column) with column varying fastest. The transpose
    // sums sample contributions with no division by samples().
    int samples() const;
    void forward_samples(const float* volume, float* integrals) const;
    void adjoint_samples(const float* integrals, float* volume) const;
    // Integrate weights times the squared cosine between each subray and
    // the supplied normal at each voxel. Normals are interleaved XYZ in
    // physical units along increasing array indices, as in DirectionalTV.
    // Zero normals contribute zero. Direct rays on a contiguous grid only.
    void normal_projection(const float* weights, const std::int8_t* normals, float* integrals) const;
    void transmission(const float* volume, float* relative_intensity) const;
    // Compute both observables in one ray traversal.
    void predict(const float* volume, float* integrals, float* relative_intensity) const;
    void adjoint(const float* integrals, float* volume) const;
    // Fourier plans only. Filter the gridded detector lines before the
    // transpose. Samples in host memory, equally spaced from DC to 0.5
    // cycles per transverse voxel (after xy_bin). An empty gain is identity.
    void filtered_backproject(const float* integrals, float* volume, std::span<const float> gain) const;
    Device device() const;
    const Grid& grid() const;
    std::size_t pixels() const;
    std::size_t views() const;
    int columns() const;
    int xy_bin() const;
    bool uses_fourier() const;

  private:
    friend class kernel::Stacked;
    friend struct kernel::GaussianAccess;
    // Fuse expansion into the sum in a multi-pitch solve.
    void expand_adjoint(const float*, float*, std::span<const float>, bool add, const CoarseBackground*) const;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace vc_tomography::projection
