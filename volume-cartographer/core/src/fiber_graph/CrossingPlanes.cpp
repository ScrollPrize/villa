#include "vc/fiber_graph/CrossingPlanes.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace vc::fiber_graph
{
namespace
{

using Eigen::Matrix3d;
using Eigen::Vector3d;

Vector3d pointAt(const CrossingPlaneLine& line, const std::size_t k)
{
    return {line.xyz[3 * k], line.xyz[3 * k + 1], line.xyz[3 * k + 2]};
}
vc::geometry::Point pointOf(const Vector3d& v) { return {v[0], v[1], v[2]}; }

Vector3d at(const CrossingPlaneLine& line, const double arc)
{
    const auto upper = std::upper_bound(line.arcs.begin() + 1, line.arcs.end() - 1, arc);
    const auto k = std::size_t(upper - line.arcs.begin());
    const double span = line.arcs[k] - line.arcs[k - 1];
    const double t = span > 0.0 ? std::clamp((arc - line.arcs[k - 1]) / span, 0.0, 1.0) : 0.0;
    return pointAt(line, k - 1) * (1.0 - t) + pointAt(line, k) * t;
}

// A fiber's stretch around an arc: its weighted mean point, the scatter of
// its points about that and the second moment of its unit directions.
struct Stretch {
    Vector3d centre = Vector3d::Zero();
    Matrix3d scatter = Matrix3d::Zero(), directions = Matrix3d::Zero();
};

Stretch stretchAt(const CrossingPlaneLine& line, const double arc, const CrossingPlaneOptions& options)
{
    const double first = line.arcs.front(), last = line.arcs.back();
    const auto steps = int(std::ceil(3.0 * options.sigma / options.spacing));
    std::vector<Vector3d> points;
    std::vector<double> weights;
    Stretch stretch;
    double total = 0.0;
    for (int k = -steps; k <= steps; ++k) {
        const double offset = double(k) * options.spacing, s = arc + offset;
        if (s < first || s > last) continue;
        const double weight = std::exp(-0.5 * offset * offset / (options.sigma * options.sigma));
        const Vector3d point = at(line, s);
        const Vector3d chord = at(line, std::min(s + options.spacing, last)) - at(line, std::max(s - options.spacing, first));
        const double length = chord.norm();
        if (length > 0.0) stretch.directions += weight * (chord / length) * (chord / length).transpose();
        points.push_back(point);
        weights.push_back(weight);
        stretch.centre += weight * point;
        total += weight;
    }
    if (points.size() < 3) throw std::invalid_argument("crossing planes: a fiber has no stretch around the crossing");
    stretch.centre /= total;
    stretch.directions /= total;
    for (std::size_t k = 0; k < points.size(); ++k) {
        const Vector3d d = points[k] - stretch.centre;
        stretch.scatter += weights[k] * d * d.transpose();
    }
    stretch.scatter /= total;
    return stretch;
}

// The normal of a fiber's plane: its points in the plane, the other fiber's
// directions along the normal.
Vector3d planeNormal(const Stretch& own, const Stretch& other, const double directionScale)
{
    const Matrix3d form = own.scatter - directionScale * directionScale * other.directions;
    const Eigen::SelfAdjointEigenSolver<Matrix3d> solver(form);
    return solver.eigenvectors().col(0).normalized();
}

// Where the line passes through the plane within `reach` of `arc`: the
// passage nearest the arc. Where it does not pass, the place it comes nearest
// to the plane, and that distance as the miss.
struct Passage {
    double arc = 0, miss = 0;
};

Passage passage(const CrossingPlaneLine& line, const Vector3d& centre, const Vector3d& normal, const double arc,
               const double reach)
{
    const double lo = std::max(arc - reach, line.arcs.front()), hi = std::min(arc + reach, line.arcs.back());
    const auto begin = std::size_t(std::upper_bound(line.arcs.begin(), line.arcs.end(), lo) - line.arcs.begin());
    double best = std::numeric_limits<double>::quiet_NaN();
    double fromArc = lo, fromSide = normal.dot(at(line, lo) - centre);
    Passage nearest{lo, std::abs(fromSide)};
    const auto consider = [&](const double toArc, const double toSide) {
        if (std::abs(toSide) < nearest.miss) nearest = {toArc, std::abs(toSide)};
        if ((fromSide <= 0.0) != (toSide <= 0.0) || fromSide == 0.0) {
            const double t = fromSide == toSide ? 0.0 : fromSide / (fromSide - toSide);
            const double found = fromArc + t * (toArc - fromArc);
            if (std::isnan(best) || std::abs(found - arc) < std::abs(best - arc)) best = found;
        }
        fromArc = toArc;
        fromSide = toSide;
    };
    for (std::size_t k = std::max<std::size_t>(begin, 1); k < line.arcs.size() && line.arcs[k] < hi; ++k)
        consider(line.arcs[k], normal.dot(pointAt(line, k) - centre));
    consider(hi, normal.dot(at(line, hi) - centre));
    return std::isnan(best) ? nearest : Passage{best, 0.0};
}

} // namespace

CrossingPlaneResult crossingByFiberPlanes(const CrossingPlaneLine& a, const CrossingPlaneLine& b, const double arcA,
                                          const double arcB, const CrossingPlaneOptions& options)
{
    for (const auto* line : {&a, &b})
        if (line->arcs.size() < 2 || line->xyz.size() != 3 * line->arcs.size())
            throw std::invalid_argument("crossing planes: a line needs two points and an arc for each");
    if (!(options.sigma > 0.0) || !(options.spacing > 0.0) || !(options.directionScale >= 0.0) || options.iterations < 1 ||
        !(options.tolerance > 0.0))
        throw std::invalid_argument("crossing planes: options out of range");
    CrossingPlaneResult result;
    result.arcA = arcA;
    result.arcB = arcB;
    const double reach = 3.0 * options.sigma;
    Stretch stretchA, stretchB;
    Vector3d normalA, normalB;
    for (result.iterations = 0; result.iterations < options.iterations;) {
        stretchA = stretchAt(a, result.arcA, options);
        stretchB = stretchAt(b, result.arcB, options);
        normalA = planeNormal(stretchA, stretchB, options.directionScale);
        normalB = planeNormal(stretchB, stretchA, options.directionScale);
        // Each fiber through the other's plane.
        const Passage nextA = passage(a, stretchB.centre, normalB, result.arcA, reach);
        const Passage nextB = passage(b, stretchA.centre, normalA, result.arcB, reach);
        ++result.iterations;
        const double moved = std::max(std::abs(nextA.arc - result.arcA), std::abs(nextB.arc - result.arcB));
        result.arcA = nextA.arc;
        result.arcB = nextB.arc;
        result.missA = nextA.miss;
        result.missB = nextB.miss;
        if (moved <= options.tolerance) {
            result.converged = true;
            break;
        }
    }
    if (!result.converged) result.failure = "the arcs did not settle";
    const Vector3d pointA = at(a, result.arcA), pointB = at(b, result.arcB);
    Vector3d sheet = normalA.cross(normalB);
    const double sine = sheet.norm();
    if (sine > 0.0) sheet /= sine;
    const Vector3d between = pointB - pointA;
    if (sheet.dot(between) < 0.0) sheet = -sheet;
    result.pointA = pointOf(pointA);
    result.pointB = pointOf(pointB);
    result.normalA = pointOf(normalA);
    result.normalB = pointOf(normalB);
    result.centreA = pointOf(stretchA.centre);
    result.centreB = pointOf(stretchB.centre);
    result.sheetNormal = pointOf(sheet);
    result.gap = sheet.dot(between);
    result.lateral = (between - result.gap * sheet).norm();
    result.planeAngle = std::asin(std::clamp(sine, 0.0, 1.0)) * 180.0 / 3.14159265358979323846;
    result.residualA = std::sqrt(std::max(0.0, normalA.dot(stretchA.scatter * normalA)));
    result.residualB = std::sqrt(std::max(0.0, normalB.dot(stretchB.scatter * normalB)));
    return result;
}

} // namespace vc::fiber_graph
