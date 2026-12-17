#pragma once
// A whole scroll as a map onto a straight spiral.
//
// The map psi takes a volume point to a canonical space in which the scroll is the ideal Archimedean spiral around
// the Z axis, hollow inside the data's innermost windings: the sheet of canonical winding k is where radius / pitch = k + the winding phase around that axis. The
// spiral coordinate of a volume point (sheet plus phase) is radius(psi(x)) / pitch, so the map is the winding field
// too; its other components are coordinates along the sheets.
//
// psi is given at the nodes of a lattice and trilinear between them. It is solved coarse to fine with the winding
// field's machinery (WindingMapKernels.hpp), on CPU threads or a CUDA device: every point is pulled onto the sheet of
// its winding (least squares, every point alike), each component's curvature is held low, and a
// barrier keeps the Jacobian's determinant above a floor everywhere (on its Bernstein bounds in every cell), so the
// map does not fold however far it bends the scroll. The coarsest level starts as the umbilicus taken out (each height shifted
// onto the axis, by a smoothed umbilicus); each finer level starts as the coarser one's map.
//
// The finest levels may cover the scroll's centre only (WindingMapOptions::centreBelow): such a level's map lies on
// top of the coarser one (`outer`), which serves everywhere else; the nodes on its border keep the coarser map's
// values, so the two meet without a step.
#include "vc_object_store/geometry/FiberWinding.hpp"

#include <nlohmann/json.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace vc::geometry {

struct WindingMap {
    // The lattice: place (i, j, k) of the box `shape` at origin + cell * (i, j, k). Sparse: the nodes are the places
    // listed in `nodes` (as (k * ny + j) * nx + i, ascending), values per component and node; a cell is in the map
    // when all its 8 corners are (index() builds the lookup; call it after setting the nodes).
    std::array<double, 3> origin{};
    double cell = 0.;
    std::array<int64_t, 3> shape{};
    std::vector<int64_t> nodes;
    std::array<std::vector<double>, 3> values;
    double pitch = 0.;      // canonical sheet spacing, voxels
    int64_t offset = 0;     // added to the input windings: canonical sheet = winding + offset
    double seamAngle = 0.;  // the canonical seam ray around +Z
    int handedness = 1;
    // The hollow core: at volume height z the map holds no sheets below coil coreCoil(z) (the innermost data winding
    // there, less WindingMapOptions::coreMargin); per height from coreZ0, every coreStep voxels (linear between).
    double coreZ0 = 0., coreStep = 1.;
    std::vector<double> core;
    // A centre level's coarser map: psi wherever this lattice has no cell (its pitch, offset, seam and core are
    // this map's too). None: this lattice is the whole map.
    std::shared_ptr<const WindingMap> outer;

    // psi(x) (trilinear; beyond the box continued linearly from its border cells), with its Jacobian (row-major,
    // d psi_r / d x_c) when `jacobian` is given. False outside the box, and where its cell is not in the map (q NaN).
    // With `outer`: its psi wherever this lattice has no cell.
    bool canonical(const Point& x, Point& q, double* jacobian = nullptr) const;
    // The box of the whole map (of the outermost lattice): its low and high corners.
    std::pair<Point, Point> extent() const;
    // The least and largest canonical height of the map's nodes.
    std::pair<double, double> heights() const;
    // The node at place (i, j, k), -1 where there is none.
    int64_t node(int64_t i, int64_t j, int64_t k) const;
    void index();
    // The winding phase of a canonical point around the Z axis, [0, 1).
    double phase(const Point& q) const;
    // Spiral coordinate of a canonical point: radius / pitch.
    double coil(const Point& q) const;
    // The coil below which the map is hollow at volume height z, and whether volume point x (canonical q) is in it.
    double coreCoil(double z) const;
    bool hollow(const Point& x, const Point& q) const { return coil(q) < coreCoil(x[2]); }
    // How far from the sheet of `winding` (an input winding, offset not added) a volume point with winding phase
    // `volumePhase` is, in windings (positive: outside).
    double residual(const Point& x, double winding, double volumePhase) const;

    // The volume point x with psi(x) = q, by damped Newton from x (from the node whose value is nearest q unless
    // `guessed`). False if it does not converge within the lattice.
    bool volume(const Point& q, Point& x, bool guessed) const;
    // Canonical sheet `sheet` as a grid of volume points, rows along the canonical height (over the lattice's, or
    // [heightLow, heightHigh] when given), columns
    // along the turn from the seam (seam to seam, at least 16 per turn), about `spacing` voxels apart in canonical space; NaN where the
    // map has no point or is hollow. Vertex (row, column) at row * columns + column.
    struct SheetGrid { int64_t rows = 0, columns = 0; std::vector<Point> vertices; std::vector<double> coils; };
    SheetGrid sheet(double sheet, double spacing, std::size_t workers, double heightLow = NAN, double heightHigh = NAN) const;
    // The spiral itself: a column at each of `coils` (from the inside out), a row at each canonical height of `heights`;
    // `coils` holds them. NaN as in sheet.
    SheetGrid spiral(const std::vector<double>& coils, const std::vector<double>& heights, std::size_t workers) const;
    // The canonical arc length along the spiral from coil 0 to `coil`, voxels, and its inverse.
    double spiralArc(double coil) const;
    double spiralCoil(double arc) const;
    // The `count` cells whose bound on the Jacobian's determinant (the least Bernstein coefficient) is least: each
    // cell's centre and bound, least first. (Of `outer`, the cells whose centre no cell of this lattice holds.)
    std::vector<std::pair<Point, double>> leastBoundCells(std::size_t count, std::size_t workers) const;

    // As a NumPy .npz (origin, cell, shape, nodes, values (3 x nodes), pitch, offset, seam_angle, handedness, core_*;
    // `outer`'s as outer_origin, ..., its own outer's as outer_outer_origin, ...).
    void write(const std::filesystem::path&) const;
    static WindingMap read(const std::filesystem::path&);

private:
    // canonical on this lattice alone; `inside`: whether x is in its box.
    bool own(const Point& x, Point& q, double* jacobian, bool& inside) const;
    // The node (of this lattice or an outer one) whose value is nearest q, if nearer than `best`: its place into x.
    void nearest(const Point& q, double& best, Point& x) const;
    std::array<int64_t, 3> blocks_{};  // the box in blocks of 8^3 places
    std::vector<int32_t> block_;       // per block: its first entry in slot_ / 512, -1 where none
    std::vector<int32_t> slot_;        // per block and place in it: the node, -1 where none
};

struct WindingMapOptions {
    std::vector<double> cells{8000., 4000.};  // lattice cell per level, coarse to fine, each half the one before, voxels
    double axisSmooth = 500.;                 // Gaussian sigma along Z of the umbilicus for the start, voxels
    double nearAxis = 200.;                   // points nearer the umbilicus are left out, voxels
    double bend = .1;                         // weight of the curvature, in pitches, per node (relative to the mean row)
    double anchor = 1e-6;                     // weight of the pull toward the start, in pitches, per node
    // The curvature is of the nodes' values (second differences, per node of the box): for one shape in the volume
    // its energy falls 16-fold with every halving of the cell. On the levels of a cell below bendFrom voxels
    // (0: none) the weight is times (bendFrom / cell)^bendPower: at 4, the stiffness in the volume stays that of
    // the level of cell bendFrom.
    double bendFrom = 0., bendPower = 4.;
    // The bound on the determinant (canonical over scan volume: below 1, windings lie farther apart in the scan than
    // the pitch; at 0 the map folds) that no step goes below, per level, coarse to fine; one value: the coarsest
    // level's, halved at each finer one. Lower at every finer level: a level starts where the coarser one ended
    // (Bernstein bounds only rise when a cell is cut into finer ones), so above its own floor, with room for the
    // windings to come closer where the finer level's data says so.
    std::vector<double> floors{.4};
    double soft = 10.;                        // the barrier acts below this times the floor (it is logarithmic)
    double barrier = 1.;                      // the barrier's weight per Bernstein coefficient (relative to the mean row)
    double huber = 1.;                        // the points' loss: Huber's beyond this many windings (0: least squares), the
                                              // rows' total weight kept as in least squares (normalised each round)
    double converge = 1e-3;                   // converged when a step's predicted drop is below this part of the energy
    int maxRounds = 100;                      // Newton steps per level at most (else reported unconverged)
    int coarse = 2;                           // two-level Schwarz on the levels solved in regions: their global steps solved on
                                              // the level this many coarser only (prolonged), the regions the fine part;
                                              // 0: global steps on the level itself. Such a level ends when the
                                              // points' residuals move by under 2 % of their mean |residual|
                                              // (mean change) over 5 cycles
    // The fibers weighted by how far they contradict the map, from the level of cell fiberFrom voxels on (0: never), before
    // every round (every cycle with `coarse`): its contradiction d = the largest |rolling mean| of its signed residual
    // over its points, the rolling mean at a point over the points of its fiber within fiberWindow voxels of it (so a
    // fiber wrong over part of its length counts, a single stray point does not); sigma = 1.4826 x the median d of all fibers (the
    // level's own scale); its weight moves halfway to 1 / (1 + (d / (fiberWidth sigma))^2) each time, and multiplies
    // its rows'.
    double fiberFrom = 2000., fiberWidth = 3., fiberWindow = 192.;
    // The lattice is sparse: per level the cells within `margin` voxels (at least 2 cells) of a cell with points, and
    // of those only the ones inside the coarser level's cells.
    double margin = 1000.;
    // Centre levels: the levels of a cell below centreBelow voxels (0: none; the first level is never one) cover
    // only the scroll's centre: of the cells inside the coarser level's, those whose centre lies (in the coarser
    // map) less than centreWindings windings outside the innermost data winding at its height. The nodes on the
    // border of these cells keep the coarser map's values, the points outside them are left out, and the level's
    // map has the coarser one as its `outer`. The weights are those of a level over the whole scroll.
    double centreBelow = 0., centreWindings = 20.;
    // The hollow core. Per height bin of coreHeight voxels the innermost data winding is the coil of its coreRank-th
    // lowest point (bins without points take their nearest's); the winding offset puts the lowest of these at
    // coreMargin, and in every level the cells whose corners all lie below the innermost data winding at their
    // height less coreMargin (in the level's start map) are hollow: no barrier there, so the map does not have to
    // hold sheets inside the data's innermost windings.
    double coreMargin = 2., coreHeight = 500.;
    int coreRank = 20;
    double seconds = 0;                       // the fit's time limit (0: none): no round starts after it; the level then
                                              // is reported unconverged, and finer ones are not fitted
    int iterations = 1000;                    // conjugate gradient iterations per step at most (a step's system not solved by
                                              // then counts as unsolved in the report; the coarser levels precondition)
    double tolerance = 1e-3;                  // relative preconditioned residual at which a step's system counts as solved
    std::size_t workers = 32;
    int device = -1;                          // CUDA device; -1 solves on CPU threads
    std::function<void(const std::string&)> progress;
    // After each level: its map, its lattice cell, and per point (as given) its fiber's weight (empty without fiberFrom
    // or before it; 1 for the points not used).
    std::function<void(const WindingMap&, double cell, std::span<const double> weight)> levelDone;
};

// The points (`xyz`, points x 3) a map is fitted to, as indices: those at least nearAxis from the umbilicus (smoothed
// by axisSmooth). solveWindingMap takes these and no others; a caller reporting on the fit selects with this alone.
std::vector<std::size_t> windingMapPoints(std::span<const double> xyz, const WindingSeam& seam, const WindingMapOptions& options);

// The map of the points (windingMapPoints keeps all of them); pitch: the slope of radius over winding, offset: from
// the core (coreMargin): `xyz` (points x 3), each with `winding` (its sheet, in the input's numbering), `phase` (its
// winding phase around `seam`, the umbilicus) and `fiber` (any id, the same for the points of one fiber; needed with fiberFrom); `seam`'s angle and handedness are the canonical seam's. `report`
// receives the start (pitch, offset) and per level its size, rounds, least determinant, the points' residuals and timings.
WindingMap solveWindingMap(std::span<const double> xyz, std::span<const double> winding, std::span<const double> phase,
                           std::span<const int64_t> fiber, const WindingSeam& seam, const WindingMapOptions& options, nlohmann::json* report = nullptr);

// Per point (as solveWindingMap takes them) its fiber's weight against `map`, where the fit's fiber weighting
// (fiberWidth, fiberWindow) settles for these points: 1 / (1 + (d / (fiberWidth sigma))^2), sigma from these points.
// `report`: sigma and the shares of fibers below 1/2 and 1/10, and of points below 1/2.
std::vector<double> windingMapFiberWeights(const WindingMap& map, std::span<const double> xyz, std::span<const double> winding,
                                           std::span<const double> phase, std::span<const int64_t> fiber, const WindingMapOptions& options,
                                           nlohmann::json* report = nullptr);

}  // namespace vc::geometry
