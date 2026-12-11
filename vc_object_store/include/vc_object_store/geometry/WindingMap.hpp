#pragma once
// A whole scroll as a map onto a straight spiral.
//
// The map psi takes a volume point to a canonical space in which the scroll is the ideal Archimedean spiral around
// the Z axis: the sheet of canonical winding k is where radius / pitch = k + the winding phase around that axis. The
// spiral coordinate of a volume point (sheet plus phase) is radius(psi(x)) / pitch, so the map is the winding field
// too; its other components are coordinates along the sheets.
//
// psi is given at the nodes of a lattice and trilinear between them. It is solved coarse to fine with the winding
// field's machinery (WindingMapKernels.hpp), on CPU threads or a CUDA device: every point is pulled onto the sheet of
// its winding (least squares, every point alike), each component's curvature is held low, and a
// barrier keeps the Jacobian's determinant above a floor everywhere (on its Bernstein bounds in every cell), so the
// map does not fold however far it bends the scroll. The coarsest level starts as the umbilicus taken out (each height shifted
// onto the axis, by a smoothed umbilicus); each finer level starts as the coarser one's map.
#include "vc_object_store/geometry/FiberWinding.hpp"

#include <nlohmann/json.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace vc::geometry {

struct WindingMap {
    // The lattice: node (i, j, k) at origin + cell * (i, j, k); values per component, node index (k * ny + j) * nx + i.
    std::array<double, 3> origin{};
    double cell = 0.;
    std::array<int64_t, 3> shape{};
    std::array<std::vector<double>, 3> values;
    double pitch = 0.;      // canonical sheet spacing, voxels
    int64_t offset = 0;     // added to the input windings: canonical sheet = winding + offset
    double seamAngle = 0.;  // the canonical seam ray around +Z
    int handedness = 1;

    // psi(x) (trilinear; beyond the lattice continued linearly from its border cells), with its Jacobian
    // (row-major, d psi_r / d x_c) when `jacobian` is given. False outside the lattice.
    bool canonical(const Point& x, Point& q, double* jacobian = nullptr) const;
    // The winding phase of a canonical point around the Z axis, [0, 1).
    double phase(const Point& q) const;
    // Spiral coordinate of a canonical point: radius / pitch.
    double coil(const Point& q) const;
    // How far from the sheet of `winding` (an input winding, offset not added) a volume point with winding phase
    // `volumePhase` is, in windings (positive: outside).
    double residual(const Point& x, double winding, double volumePhase) const;

    // The volume point x with psi(x) = q, by damped Newton from x (from the node whose value is nearest q unless
    // `guessed`). False if it does not converge within the lattice.
    bool volume(const Point& q, Point& x, bool guessed) const;
    // Canonical sheet `sheet` as a grid of volume points, rows along the canonical height (over the lattice's, or
    // [heightLow, heightHigh] when given), columns
    // along the turn from the seam (seam to seam, at least 16 per turn), about `spacing` voxels apart in canonical space; NaN where the
    // map has no point. Vertex (row, column) at row * columns + column.
    struct SheetGrid { int64_t rows = 0, columns = 0; std::vector<Point> vertices; };
    SheetGrid sheet(double sheet, double spacing, std::size_t workers, double heightLow = NAN, double heightHigh = NAN) const;
    // The `count` cells whose bound on the Jacobian's determinant (the least Bernstein coefficient) is least: each
    // cell's centre and bound, least first.
    std::vector<std::pair<Point, double>> leastBoundCells(std::size_t count, std::size_t workers) const;

    nlohmann::json json() const;
    static WindingMap fromJson(const nlohmann::json&);
};

struct WindingMapOptions {
    std::vector<double> cells{8000., 4000.};  // lattice cell per level, coarse to fine, each half the one before, voxels
    double axisSmooth = 500.;                 // Gaussian sigma along Z of the umbilicus for the start, voxels
    double nearAxis = 200.;                   // points nearer the umbilicus are left out, voxels
    double bend = .1;                         // weight of the curvature, in pitches, per node (relative to the mean row)
    double anchor = 1e-6;                     // weight of the pull toward the start, in pitches, per node
    // The bound on the determinant (canonical over scan volume: below 1, windings lie farther apart in the scan than
    // the pitch; at 0 the map folds) that no step goes below, per level, coarse to fine; one value: the coarsest
    // level's, halved at each finer one. Lower at every finer level: a level starts where the coarser one ended
    // (Bernstein bounds only rise when a cell is cut into finer ones), so above its own floor, with room for the
    // windings to come closer where the finer level's data says so.
    std::vector<double> floors{.4};
    double soft = 10.;                        // the barrier acts below this times the floor (it is logarithmic)
    double barrier = 1.;                      // the barrier's weight per Bernstein coefficient (relative to the mean row)
    double converge = 1e-3;                   // converged when a step's predicted drop is below this part of the energy
    int maxRounds = 100;                      // Newton steps per level at most (else reported unconverged)
    double seconds = 0;                       // the fit's time limit (0: none): no round starts after it; the level then
                                              // is reported unconverged, and finer ones are not fitted
    int iterations = 1000;                    // conjugate gradient iterations per step at most (a step's system not solved by
                                              // then counts as unsolved in the report; the coarser levels precondition)
    double tolerance = 1e-3;                  // relative preconditioned residual at which a step's system counts as solved
    std::size_t workers = 32;
    int device = -1;                          // CUDA device; -1 solves on CPU threads
    std::function<void(const std::string&)> progress;
};

// The map of the points: `xyz` (points x 3), each with `winding` (its sheet, in the input's numbering) and `phase` (its
// winding phase around `seam`, the umbilicus); `seam`'s angle and handedness are the canonical seam's. `report`
// receives the start (pitch, offset) and per level its size, rounds, least determinant, the points' residuals and timings.
WindingMap solveWindingMap(std::span<const double> xyz, std::span<const double> winding, std::span<const double> phase,
                           const WindingSeam& seam, const WindingMapOptions& options, nlohmann::json* report = nullptr);

}  // namespace vc::geometry
