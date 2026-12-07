#pragma once
// Local sheet surfaces from solved fibers, through a 3D winding field.
//
// A winding solve gives every fiber one integer winding. Around a target fiber
// point, the fiber points of the neighbouring windings are samples of a scalar
// field W whose level sets are the sheets: W = L on an H fiber of local winding
// L, W = L + offset on a V fiber. The field is the 3D thin-plate spline through
// those samples on a regular grid: it minimizes the squared Frobenius norm of
// its Hessian, which penalizes the bending of every level set and the change
// of the sheet spacing along and across the sheets. Sheet normals enter as
// "the gradient has no component along the two tangents", so they need no
// orientation; any additional normals (between fibers) are the same rows.
//
// Everything is quadratic in the grid values: one sparse least-squares problem
// per region, solved coarse to fine with preconditioned conjugate gradients on
// the active nodes (the nodes near a sample). All operators are stencils.
//
// The target sheet is then the level set W = 0 (the samples are stated
// relative to the target), traced as a quad grid: starting at the seed, each
// new grid point is put on the level set where its distances to the grid
// neighbours already placed fit the grid step, then the whole grid is relaxed
// on the level set.
#include "vc_object_store/geometry/FiberWinding.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace vc::geometry {

// The samples of one region, relative to the target: `value` is the field
// value wanted at `xyz` minus the seed's own, so the seed's sheet is W = 0.
struct WindingRegion {
    Point center{};              // the seed point, level-0 XYZ
    double target = 0;           // the seed's field value (its local winding, plus the offset on a V fiber)
    std::vector<double> xyz;     // samples x 3
    std::vector<double> value;   // per sample
    std::vector<double> weight;  // per sample: the fiber arc length it stands for
    std::vector<int64_t> fiber;  // per sample: the packed fiber index
    std::vector<int64_t> point;  // per sample: the packed point index
};

struct WindingRegionOptions {
    double halfSize = 2500;          // the region is the cube center +- halfSize (level-0 voxels)
    double windings = 2.5;           // samples within this many windings of the seed are used
    double perpendicularOffset = .5; // field value of a V fiber above its winding
    double maxPhase = .25;           // samples farther around the axis than this fraction of a turn are dropped
    std::size_t workers = 32;
};

// The samples around point `seedPoint` (packed point index) of fiber `seedFiber`.
// `winding` is each fiber's solved winding at its first point, `family` 0 (H) or
// 1 (V), `use` nonzero for the fibers the solve placed. A point's winding is the
// fiber's plus the seam crossings up to it; around the seed the seam jump is
// taken out, so one sheet has one value across the seam.
WindingRegion windingRegion(const PackedFiberGeometry& geometry, std::span<const int64_t> winding,
                            std::span<const int64_t> family, std::span<const uint8_t> use,
                            int64_t seedFiber, int64_t seedPoint, const WindingRegionOptions& options = {});

struct WindingFieldOptions {
    double cell = 16;          // finest node spacing, level-0 voxels
    double spacing = 100;      // length unit of the weights: about one sheet spacing, level-0 voxels
    double smooth = .1;        // weight of the Hessian energy
    double normalWeight = 1;   // weight of the normal rows
    double maskRadius = 150;   // nodes within this distance (per axis) of a sample are solved, level-0 voxels
    int levels = 4;            // grid levels, each twice as coarse as the next
    int iterations = 400;      // conjugate gradient iterations per level at most
    double tolerance = 1e-5;   // relative preconditioned residual at which a level stops
    std::size_t workers = 32;
    int device = -1;           // CUDA device of the conjugate gradients; -1 solves on CPU threads
};

struct WindingFieldLevelReport {
    double cell = 0;
    int64_t nodes = 0, activeNodes = 0, valueRows = 0, normalRows = 0;
    int iterations = 0;
    double residual = 0;       // relative, at the last iteration
};

struct WindingField {
    std::array<double,3> origin{};  // level-0 XYZ of node (0,0,0)
    double cell = 0;
    std::array<int64_t,3> shape{};  // nodes along X, Y, Z; node (i,j,k) is values[(k*shape[1]+j)*shape[0]+i]
    std::vector<double> values;
    std::vector<uint8_t> active;
    std::vector<WindingFieldLevelReport> levels;
    // The field and its gradient at p by trilinear interpolation; false outside the active nodes.
    bool sample(const Point& p, double& value, Point& gradient) const;
};

// The field through `value` at `xyz` (weights `weight`) with normals `normal`
// at `normalXyz` (weights `normalWeight`), on the box [low, high].
WindingField solveWindingField(std::span<const double> xyz, std::span<const double> value, std::span<const double> weight,
                               std::span<const double> normalXyz, std::span<const double> normal,
                               std::span<const double> normalWeight, const Point& low, const Point& high,
                               const WindingFieldOptions& options = {});

struct WindingSurfaceOptions {
    double level = 0;
    double step = 20;          // grid step, level-0 voxels
    int64_t radius = 100;      // the grid is (2*radius+1)^2 points, the seed at its centre
    int relaxSweeps = 20;      // relaxation sweeps over the whole grid after growing
    double stretch = .5;       // a point is rejected when a neighbour distance is off its ideal by more than this fraction
};

struct WindingSurface {
    int64_t rows = 0, columns = 0;
    std::vector<double> xyz;     // rows x columns x 3; NaN where not placed
    std::vector<uint8_t> valid;  // rows x columns
};

// The level set of `field` through `seed` (projected onto it), as a quad grid
// whose columns run along `along` (projected into the sheet) at the seed.
WindingSurface traceWindingSurface(const WindingField& field, const Point& seed, const Point& along,
                                   const WindingSurfaceOptions& options = {});

}
