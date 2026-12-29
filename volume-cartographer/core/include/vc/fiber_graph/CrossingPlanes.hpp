#pragma once

// Where two fibers of one sheet cross, found by a plane per fiber.
//
// Two crossing fibers lie a sheet's thickness apart and bend along the sheet
// normal to pass each other, so their closest approach in space is a flat,
// wavy valley: several places tie. Seen along the sheet normal they cross
// once. A fiber bends almost only along the normal, hardly sideways, so
// around the crossing its points lie in one plane - the one through its
// direction and the sheet normal - and the other fiber passes through that
// plane head on, wherever it is on its bend.
//
// Each fiber takes a plane fitted to its own points around the crossing,
// weighted with a normal falloff along the fiber. Where the fiber hardly
// bends its points leave the plane free to roll about it; the other fiber's
// directions settle that, being nearly the plane's normal. Both are one
// quadratic form in the plane normal n:
//     sum w (n . (x - c))^2  -  directionScale^2 * sum w' (n . t')^2
// over the fiber's own points x about their weighted mean c and the other
// fiber's unit directions t' (each sum a weighted mean), so n is the
// eigenvector of the smallest eigenvalue. The crossing on a fiber is where it
// passes through the other fiber's plane; the planes are fitted again around
// that, until the two arcs stay. A fiber that ends or turns away before the
// other's plane takes the place where it comes nearest to it, and the
// distance left is reported (missA, missB).

#include "vc_object_store/geometry/Geometry.hpp"

#include <span>
#include <string>

namespace vc::fiber_graph
{

struct CrossingPlaneLine {
    // One fiber's line points as XYZ triples and the arc length at each,
    // ascending.
    std::span<const double> xyz;
    std::span<const double> arcs;
};

struct CrossingPlaneOptions {
    // The falloff's standard deviation along the fiber, in voxels; the fit
    // reaches three of them to either side.
    double sigma = 300.0;
    // The step between two samples of a fiber, in voxels.
    double spacing = 8.0;
    // How far out of its plane a fiber's points must lie, in voxels, to count
    // as much as the other fiber's directions do.
    double directionScale = 10.0;
    int iterations = 30;
    // The rounds end when neither arc moved by more than this many voxels.
    double tolerance = 0.25;
};

struct CrossingPlaneResult {
    double arcA = 0, arcB = 0;
    vc::geometry::Point pointA{}, pointB{};
    // The unit normals of the plane of a and of b, the point each passes
    // through, and the sheet normal: the direction both planes contain.
    vc::geometry::Point normalA{}, normalB{}, centreA{}, centreB{}, sheetNormal{};
    // The two crossing points' distance along the sheet normal and across it,
    // in voxels; the angle between the planes in degrees; and how far each
    // fiber's weighted points lie out of its plane (root mean square, voxels).
    double gap = 0, lateral = 0, planeAngle = 0, residualA = 0, residualB = 0;
    // How far each fiber stays from the other's plane at its crossing, in
    // voxels: zero where it passes through.
    double missA = 0, missB = 0;
    int iterations = 0;
    bool converged = false;
    // Empty, or why the rounds ended without the arcs settling.
    std::string failure;
};

// Starts at the two arcs of an encounter. Throws on lines of fewer than two
// points or options out of range.
CrossingPlaneResult crossingByFiberPlanes(const CrossingPlaneLine& a, const CrossingPlaneLine& b, double arcA, double arcB,
                                          const CrossingPlaneOptions& = {});

} // namespace vc::fiber_graph
