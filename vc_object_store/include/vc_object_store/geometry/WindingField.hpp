#pragma once
// Local sheet surfaces from solved fibers, through a 3D winding field.
//
// A winding solve gives every fiber one integer winding. Around a target fiber
// point, the fiber points of the neighbouring windings are samples of a scalar
// field W whose level sets are the sheets: W = L on an H fiber of local winding
// L. A V fiber of that winding lies between L and L + 1 with no known value: it
// only bounds the field.
//
// The field is the 3D thin-plate spline through those samples on a regular
// grid: it minimizes the squared Frobenius norm of its Hessian (the bending of
// every level set, the change of the sheet spacing along and across the
// sheets), which can be stiffer along one axis than along the others. Sheet
// normals enter as "the gradient has no component along the two tangents".
//
// The field must not have a pocket (a local maximum or minimum): its level sets
// would close on themselves there, and a plate energy alone does not exclude
// that. So every node has a guide: the grid axis and sense along which the next
// coarser level's field rises most there. The field must keep rising along it,
// from the neighbour before to the node to the neighbour after, by a least
// amount; a node between a lower and a higher neighbour is no pocket. The
// coarsest level starts as a ramp along the mean of the oriented normals. A
// level can so turn the sheets up to about a right angle against the coarser
// level, and the levels together without limit.
//
// One region is solved coarse to fine. A level starts at the coarser level's
// field, which is within all its limits, and takes Newton steps on rows,
// curvature and a logarithmic barrier at the limits (each step a sparse system
// solved with conjugate gradients, preconditioned by a multigrid cycle over the
// levels solved so far), every step cut short of the
// nearest limit: the limits hold after every step, however early the solve
// stops. The barrier's weight falls from step to step, so that at the end it
// acts only where a limit is reached. A level has nodes near the samples only,
// and with `focus` solves only those within a few of its cells of the target
// winding as the coarser level places it. The whole solve runs on CPU threads
// or on one CUDA device. A pocket left on any level (within `pocketReach` of the level set 0) is an error.
//
// The target sheet is then the level set W = 0 (the samples are stated
// relative to the target), traced as a quad grid: starting at the seed, each
// new grid point is put on the level set where its distances to the grid
// neighbours already placed fit the grid step, then the whole grid is relaxed
// on the level set.
#include "vc_object_store/geometry/FiberWinding.hpp"
#include <memory>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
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

// Graded layers along Z: on the finest level `step` apart at Z = `centre`, every step outward `growth` times the
// one before; a coarser level keeps those of the finer level's layers that are about twice its step apart. For a box whose Z runs across the
// sheets with the target near `centre` (WindingSlab.hpp): fine where the target is, coarse away from it. The
// curvature is per height as with even layers; the least rise is that of the step at the centre.
struct WindingFieldGrade {
    double centre = 0, step = 0, growth = 1;  // step 0: no own layers, the nodes `cell` apart along Z too
};

struct WindingFieldOptions {
    double cell = 16;          // finest node spacing, level-0 voxels
    double spacing = 100;      // length unit of the weights: about one sheet spacing, level-0 voxels
    double bend = 5e-4;        // weight of the curvature of the winding number itself (thin plate): it carries the
                               // field between the samples
    double bendChange = 0;     // weight of the change of that curvature from node to node (its third derivatives): a steady
                               // bend costs nothing here, one that comes and goes does. Samples along lines crease a field held
                               // by its curvature alone; this spreads the bending out
    double twist = 0;          // weight of the double bending of the sheets: the squared product of a sheet's two bendings
                               // (times the squared slope of the field), from the field's own slope and second derivatives
                               // at each node. Paper bends one way at a place
    double twistFree = 0;      // > 0: the double bending past which that cost stops growing (limit^2 log(1 + g^2 / limit^2)
                               // for g^2), as the product of two curvatures in 1 / `spacing`: 1 is a sheet bent to a
                               // radius of one spacing both ways. Below it the term is as without; a ridge or dome
                               // that the samples ask for is past it and stays. 0: the cost grows without end
    double twistLesser = 0;    // > 0: `twist` weighs the lesser of a sheet's two bendings alone (squared, times the squared slope):
                               // the squared product over the squared size of both bendings. A sharp fold that runs straight
                               // is free, one whose ridge curves is not, and blunting it gains nothing. The value: the
                               // bending (1 / `spacing`) under which the term fades out, so flat places are not divided by nothing
    std::array<double,3> stiff{1, 1, 1};  // per axis X, Y, Z: factor on the curvature terms with a derivative along it
    double straight = 0;       // > 0: every node has a direction of its own in the X-Y plane, and this factor on the squared second
                               // derivative of the field along it, on top of the curvature above. The directions are unknowns of
                               // the solve as the field is: each takes the way the field is flattest along, as far as it stays
                               // like its neighbours'. On a slab (X and Y along the sheets) the sheets bend one way and stay
                               // straight the other, as paper does, and that way turns slowly from node to node
    double straightReach = 64; // level-0 voxels to either side over which that second derivative is taken: the term acts on the
                               // bending over that distance. A level with larger cells has no such term
    double straightSmooth = 256;  // level-0 voxels over which the directions are held alike
    double minGradient = .1;   // the least rise along a node's guide, windings per `spacing`
    bool movingGuide = false;  // a node's guide (the line to two neighbours the field must keep rising along, which keeps
                               // pockets out) is chosen anew from the field before every Newton step, not once from the start
    // The sheet of winding 0 placed roughly, its grid normals (columns x rows) toward rising windings: the coarsest
    // level starts as the distance from it in windings. Without one it starts as a ramp along the mean normal.
    const struct WindingSurface* start = nullptr;
    // The field solved before on a grid as coarse as this one's coarsest level: that level starts as it, and no
    // level has nodes where it has none.
    const struct WindingField* before = nullptr;
    // With `before` and a band in cells: the band is around this field's level set 0 in place of the start sheet, and
    // reaches past `before`: a node that one has no field at starts as its distance from the level set, in windings
    // `spacing` apart. Where the start sheet is off that level set (or where this field has no nodes) the band is
    // around the sheet too and around the line from it along the gradient to the level set.
    const struct WindingField* around = nullptr;
    // > 0 with `around`: the level set is followed only within this distance of the start sheet's placed points, in
    // place of twice the band's width (a band around a part of the sheet: the tiles a stage refines).
    double aroundReach = 0;
    // With `before`, a band in cells and more than one level: the levels are one system. Every level has all its
    // nodes in it, and its field is the coarser level's between its nodes plus, within `bandCells` of the sheet, a
    // value of its own per node (the coarsest: at every node). So no node is held: the nodes of a level beyond its
    // own values move with the coarser level in the same Newton steps, and where only coarse nodes are the field
    // has only their freedom. Every level starts as `before`.
    bool joint = false;
    // The band, with `start`: a level has the nodes within a distance of the start sheet and no others, whatever
    // samples are near; the samples and bounds beyond are left out, and `focus` and `maskRadius` do not apply.
    double band = 0;           // > 0: that distance, level-0 voxels, on every level; all those nodes are solved
    double bandUnder = 0;      // > 0 with `band`: the distance on the side of falling windings, where it is another
    double bandCells = 0;      // > 0: a level solves the nodes within this many of its cells of the start sheet, and has
                               // those within four cells more, which keep the coarser level's field
    int risingAxis = -1;       // >= 0: every node's guide is this grid axis, so the field rises along it everywhere
    double barrierReach = 3;     // the barrier acts on a node only while its rise along the guide is within this many
                                 // times the least rise above the least: a field well inside its limits is not bent
    double barrierStart = 1;     // the barrier weight a level starts at, over the full one (a limit one cell's rise away
                                 // as stiff as a tenth of the mean diagonal)
    double barrierFloor = 1;     // the barrier weight a level ends at, over the full one (falls tenfold per settled step)
    double normalWeight = 0;   // weight of the normal rows; fibre normals are too noisy to help the fit
    double focus = 4;          // > 0: a level solves only the nodes within this many of its cells of the target
                               // winding, as the next coarser level places it; the other nodes keep the coarser
                               // level's field. 0: every level solves all its nodes
    double maskRadius = 150;   // nodes within this distance (per axis) of a sample are solved, level-0 voxels
    // With a mask: the nodes are instead those over the marked points of a grid in X and Y (rows x columns points,
    // `cell` apart from the origin) at the heights (Z) within [low, high], and a few nodes around them.
    struct Columns { std::span<const uint8_t> mask; int64_t rows = 0, columns = 0; double cell = 0, low = 0, high = 0; } columns;
    int levels = 4;            // grid levels, each twice as coarse as the next
    int iterations = 400;      // conjugate gradient iterations per Newton step at most
    int rounds = 100;          // Newton steps per level at most; a level stops when converged
    double settle = 2e-2;      // a level is solved when a Newton step can lower the energy by this much of what the first could
    double tolerance = 1e-2;   // relative preconditioned residual at which a Newton step's system counts as solved
    std::size_t workers = 32;
    int device = -1;           // CUDA device of the conjugate gradients; -1 solves on CPU threads
    std::function<void(const std::string&)> progress;  // told where the solve is: every Newton step, and every 10 seconds within one
    WindingFieldGrade grade;
    double pocketReach = 1e300;  // a pocket is an error only within this many windings of the field's level set 0 (a band
                               // around a sheet: where the field folds over far from the sheet, its ridge has a top)
    bool coarse = false;       // the conjugate gradients are corrected on the coarser levels too: as it is, that
                               // costs more than it saves
};

// Starts the CUDA runtime on `device` (most of a second to two, once per process), so that the first
// solve does not wait for it. Throws in a build without CUDA.
void startWindingFieldDevice(int device);

struct WindingFieldLevelReport {
    double cell = 0;
    int64_t nodes = 0, activeNodes = 0;  // of the box; with a field
    int64_t solvedNodes = 0;   // those of them solved on this level
    int64_t valueRows = 0, normalRows = 0;
    int64_t boundRows = 0;     // bounds held in the last solve
    int rounds = 0;            // Newton steps
    bool converged = false;    // the last step could lower the energy by less than a millionth of what the first could
    double left = 0;           // what the last step could still lower, over what the first could
    int iterations = 0;        // over all solves
    double residual = 0;       // relative, of the last Newton step's system
    double setupSeconds = 0;   // on the host: the level's nodes, rows and tables
    double startSeconds = 0;   // on the solving backend: its arrays, the start from the coarser level, the solved nodes
    double solveSeconds = 0;   // on the solving backend: the rounds and the checks
    int64_t narrowNodes = 0;   // nodes whose start rises less than twice the least along its guide: their least is half that rise
    int64_t tightNodes = 0;    // nodes that end at a limit: rising less than twice their least along the guide
    double minRise = 0;        // windings per `spacing`, the lowest rise of the field along a node's guide
};

struct WindingField {
    std::array<double,3> origin{};  // level-0 XYZ of node (0,0,0)
    double cell = 0;
    std::array<int64_t,3> shape{};  // places for nodes along X, Y, Z
    // The nodes with a field, numbered in no stated order: the value of each, then one 0. Where they are: the places
    // are cut into blocks of 8 a side, `blocks` of them along X, Y, Z; `block[(K*blocks[1]+J)*blocks[0]+I]` is the number
    // of a block with a node (else -1), and `slot[512 * that + ((k&7)<<6 | (j&7)<<3 | (i&7))]` the node at place
    // (i,j,k) of it (else the number of nodes).
    std::vector<double> values;
    std::vector<int32_t> block, slot;
    std::array<int64_t,3> blocks{};
    // >= 0: the number in `slot` of a place without a node is this one (its value 0) and not the last: nodes were
    // added after it (growWindingField).
    std::int64_t none = -1;
    std::vector<double> heights;    // with graded layers: Z of layer k, in place of origin[2] + cell * k
    std::vector<WindingFieldLevelReport> levels;
    // A field of a part (the tiles a stage refined): the coarser field it lies in, which holds wherever this one has
    // no nodes. The part's outermost nodes have that field's values, so the two are one continuous field.
    std::shared_ptr<const WindingField> under;
    // The field and its gradient at p by trilinear interpolation; false outside the active nodes (and those of `under`).
    bool sample(const Point& p, double& value, Point& gradient) const;
};

// The field through `value` at `xyz` (weights `weight`) with normals `normal` at
// `normalXyz` (weights `normalWeight`), which point toward rising values, on the
// box [low, high]. At `boundXyz` the field has no wanted
// value, only a range [boundLow, boundHigh]: a sample the field leaves is pulled
// to the bound it crossed (weights `boundWeight`), one that is inside costs nothing.
WindingField solveWindingField(std::span<const double> xyz, std::span<const double> value, std::span<const double> weight,
                               std::span<const double> boundXyz, std::span<const double> boundLow,
                               std::span<const double> boundHigh, std::span<const double> boundWeight,
                               std::span<const double> normalXyz, std::span<const double> normal,
                               std::span<const double> normalWeight, const Point& low, const Point& high,
                               const WindingFieldOptions& options = {});

// The nodes of a field at every `stride`-th place along each axis: their positions (XYZ per node) and values, appended.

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
    // Points not placed although a neighbour was: the point left the field's nodes, it did not reach the
    // level set, or its distance to a neighbour was off by more than `stretch`.
    // The fourth, on a slab: the sheet is not taken to be there.
    std::array<int64_t,4> rejected{};
};

// The level set of `field` through `seed` (projected onto it), as a quad grid
// whose columns run along `along` (projected into the sheet) at the seed.
WindingSurface traceWindingSurface(const WindingField& field, const Point& seed, const Point& along,
                                   const WindingSurfaceOptions& options = {});

// How many pairs of the surface's triangles pass through each other: an edge of one pierces the other. Each quad
// of four placed points is two triangles, split from its first point; triangles with a common point do not count.
// `part` and the field it lies in (WindingField::under) as one field on the part's grid: the part's nodes, and at
// the places of the blocks (8 a side) within `reach` cells of the surface's points the part's own values, elsewhere
// the other field's between its nodes.
WindingField mergedWindingField(const WindingField& part, const WindingSurface& surface, int64_t reach, std::size_t workers);
// Adds nodes to `field`, in place, at the places of the blocks (8 a side) within `reach` cells of `points` (x, y, z
// each) that it has none at, two or more from the box's border: with the value of the field it lies in
// (WindingField::under) where that has one, else as the field's continuation: each from the nearest node with a
// field and that node's slope, then those nodes alone solved for the least squared second differences, the others
// fixed. No samples take part. Returns the nodes added.
std::int64_t growWindingField(WindingField& field, std::span<const double> points, std::int64_t reach, std::size_t workers,
                              std::vector<std::int64_t>* changed = nullptr);

int64_t windingSurfaceSelfIntersections(const WindingSurface& surface, std::size_t workers);

// How far from a point the samples are that hold the field there: the support of the field at the point, voxels.
// The field's energy is the plate's, `bend` * `spacing` per voxel^3 times its squared curvature, and the samples',
// each its `weight` / `spacing` times its squared miss. Samples of weight S within a distance L hold a change of the
// field over L as stiffly as the plate does when S / spacing / (4/3 pi L^3) = bend * spacing / L^4: the reach is the
// least L with S(L) * L >= 4/3 pi * bend * spacing^2. Up to it the plate carries the field, the samples within it
// decide it: next to a fiber it is a few voxels, far from every sample it is the distance to enough of them (`most`
// where there are not enough within that). Per point of `at` (x, y, z each; not a number: not a number); S(L) is
// summed over cells of about half of L, each counted by its samples' centre, and L is found to a factor of sqrt 2
// and interpolated.
std::vector<float> windingFieldReach(std::span<const double> xyz, std::span<const double> weight, std::span<const double> at,
                                     double spacing, double bend, double most, std::size_t workers);

}
