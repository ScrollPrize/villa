#pragma once

#include <opencv2/core.hpp>
#include <vc_object_store/geometry/Geometry.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>
#include <vector>

namespace vc::tracer {

// A cubic Hermite curve through the two traced ends of a filled run.
// The next traced sample on each side supplies the endpoint tangent.
// Return the displacement along the fill normal, or zero to abstain.
inline double rimOffset(const cv::Mat_<cv::Vec3f>& points, const cv::Mat_<uchar>& filled,
                        cv::Point cell, cv::Point axis, const cv::Vec3d& normal)
{
    const cv::Rect bounds({0, 0}, points.size());
    const auto traced = [&](cv::Point p) {
        return bounds.contains(p) && !filled(p) && vc::geometry::validSurfacePoint(points(p));
    };
    // Bound the walk (and the tangent extrapolation) even for a very large hole.
    constexpr int maxSpan = 16;
    const auto steps = [&](cv::Point dir) {
        for (int i = 1; i <= maxSpan; ++i) {
            const auto p = cell + dir * i;
            if (!bounds.contains(p)) break;
            if (!filled(p)) return traced(p) && traced(p + dir) ? i : 0;
        }
        return 0;
    };
    const int a = steps(-axis), b = steps(axis);
    if (!a || !b || a + b - 1 > maxSpan) return 0.0;
    const auto left = cell - axis * a, right = cell + axis * b;
    const cv::Vec3d p(points(left)), q(points(right));
    const auto dp = p - cv::Vec3d(points(left - axis));
    const auto dq = cv::Vec3d(points(right + axis)) - q;
    const double t = double(a) / (a + b);
    const double u = t * t * (3 - 2 * t);
    const auto estimate = (1 - u) * p + u * q +
        (a + b) * t * (1 - t) * ((1 - t) * dp - t * dq);
    return (estimate - cv::Vec3d(points(cell))).dot(normal);
}

// Only move a new vertex when all four opposing pairs of rims put the
// surface on the same side of the fill. Keep the smaller displacement,
// damping it where the prediction supports most of the nearby vertices.
inline size_t repairInpaintFromRim(cv::Mat_<cv::Vec3f>& points,
                                  const cv::Mat_<uchar>& filled,
                                  const cv::Mat_<float>& distance,
                                  float supportedDistance)
{
    CV_Assert(points.size() == filled.size() && points.size() == distance.size());
    const std::array<cv::Point, 4> axes = {{{1,0}, {0,1}, {1,1}, {1,-1}}};
    // Delay writes so no estimate depends on a correction earlier in the pass.
    std::vector<std::pair<cv::Point, cv::Vec3f>> updates;
    for (int y = 2; y < points.rows - 2; ++y) {
        for (int x = 2; x < points.cols - 2; ++x) {
            const cv::Point cell(x, y);
            if (!filled(cell) || !vc::geometry::validSurfacePoint(points(cell))) continue;

            int weak = 0;
            for (int j = y - 2; j <= y + 2; ++j)
                for (int i = x - 2; i <= x + 2; ++i)
                    if (filled(j, i) && distance(j, i) > supportedDistance) ++weak;
            if (!weak) continue;

            const auto tangent = [&](cv::Point axis) {
                const auto a = points(cell - axis), b = points(cell + axis);
                if (!vc::geometry::validSurfacePoint(a) || !vc::geometry::validSurfacePoint(b))
                    return cv::Vec3d(0, 0, 0);
                return cv::Vec3d(b) - cv::Vec3d(a);
            };
            const auto normal = cv::normalize(tangent(axes[0]).cross(tangent(axes[1])));
            double delta = rimOffset(points, filled, cell, axes[0], normal);
            for (size_t i = 1; i < axes.size() && delta != 0; ++i) {
                const double other = rimOffset(points, filled, cell, axes[i], normal);
                if (delta * other <= 0) delta = 0;
                else if (std::abs(other) < std::abs(delta)) delta = other;
            }
            if (delta == 0) continue;
            const double move = std::clamp(0.5 * delta, -4.0, 4.0) * (weak / 25.0);
            const cv::Vec3f updated(cv::Vec3d(points(cell)) + move * normal);
            if (updated != points(cell) && vc::geometry::validSurfacePoint(updated))
                updates.emplace_back(cell, updated);
        }
    }
    for (const auto& [cell, updated] : updates) points(cell) = updated;
    return updates.size();
}

} // namespace vc::tracer
