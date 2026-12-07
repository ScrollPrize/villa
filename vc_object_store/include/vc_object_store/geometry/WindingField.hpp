#pragma once
// Local sheet surfaces from solved fibers, through a 3D winding field.
//
// A winding solve gives every fiber one integer winding. Around a target fiber
// point, the fiber points of the neighbouring windings are samples of a scalar
// field W whose level sets are the sheets: W = L on an H fiber of local winding
// L. A V fiber of that winding lies between L and L + 1 with no known value: it
// only bounds the field.
//
// The field must not have a pocket (a local maximum or minimum): its level sets
// would close on themselves there. So its gradient is stated as a direction
// (unit vector, toward rising windings) times a density (windings per length),
// and these two carry the limits that exclude pockets: the density is never
// below a minimum, and neighbouring directions are well under a right angle
// apart. The second holds by construction of the grid levels: the coarsest has
// one direction for all nodes, and on every finer level a node turns by at most
// a fixed angle from the coarser level's direction there. Direction and density
// are smooth (bending of the sheets, change of their spacing); the direction is
// pulled to the oriented sheet normals at the samples.
//
// One region is solved coarse to fine. On each level, in turns: the winding
// number for the current direction and density (its difference along every grid
// edge is pulled to density times direction, its values to the samples; a
// sparse least-squares problem solved with preconditioned conjugate gradients),
// then direction and density for the current winding number (relaxation sweeps
// with the two limits applied to every update). A level has nodes near the
// samples only, and solves only those within a few of its cells of the target
// winding as the coarser level places it; the others keep the coarser level's
// field, so only the target sheet is resolved at the finest cell. The whole
// solve runs on CPU threads or on one CUDA device. A pocket left on any level
// is an error.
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
    double smooth = .1;        // weight of the differences of direction and density between neighbouring nodes
    double couple = 1;         // weight of the difference between the field's gradient and density times direction
    double minGradient = .1;   // the least density, windings per `spacing`
    double maxTurn = 20;       // degrees a node's direction may turn from the next coarser level's; neighbouring
                               // directions then stay within four times this
    double normalWeight = 1;   // weight of the normals on the direction
    double focus = 4;          // > 0: a level solves only the nodes within this many of its cells of the target
                               // winding, as the next coarser level places it; the other nodes keep the coarser
                               // level's field. 0: every level solves all its nodes
    double maskRadius = 150;   // nodes within this distance (per axis) of a sample are solved, level-0 voxels
    int levels = 4;            // grid levels, each twice as coarse as the next; the coarsest has one direction
    int iterations = 400;      // conjugate gradient iterations per solve at most
    int rounds = 8;            // per level: solves of the winding number, each followed by `sweeps`
    int sweeps = 20;           // relaxation sweeps of direction and density per round
    double tolerance = 1e-5;   // relative preconditioned residual at which a solve stops
    std::size_t workers = 32;
    int device = -1;           // CUDA device of the conjugate gradients; -1 solves on CPU threads
};

struct WindingFieldLevelReport {
    double cell = 0;
    int64_t nodes = 0, activeNodes = 0;  // of the box; with a field
    int64_t solvedNodes = 0;   // those of them solved on this level
    int64_t valueRows = 0, normalRows = 0;
    int64_t boundRows = 0;     // bounds held in the last solve
    int rounds = 0;
    int iterations = 0;        // over all solves
    double residual = 0;       // relative, at the last iteration
    double setupSeconds = 0;   // on the host: the level's nodes, rows and tables
    double startSeconds = 0;   // on the solving backend: its arrays, the start from the coarser level, the solved nodes
    double solveSeconds = 0;   // on the solving backend: the rounds and the checks
    double maxAngle = 0;       // degrees, the widest angle between the directions of two neighbouring nodes
    double minAlong = 0;       // windings per `spacing`, the lowest rise of the field along the direction at a node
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

// The field through `value` at `xyz` (weights `weight`) whose direction follows the
// normals `normal` at `normalXyz` (weights `normalWeight`), which point toward
// rising values, on the box [low, high]. At `boundXyz` the field has no wanted
// value, only a range [boundLow, boundHigh]: a sample the field leaves is pulled
// to the bound it crossed (weights `boundWeight`), one that is inside costs nothing.
WindingField solveWindingField(std::span<const double> xyz, std::span<const double> value, std::span<const double> weight,
                               std::span<const double> boundXyz, std::span<const double> boundLow,
                               std::span<const double> boundHigh, std::span<const double> boundWeight,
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
