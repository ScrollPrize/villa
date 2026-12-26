#pragma once
// Arithmetic on geometry points, shared by the winding field and winding sheet solves.
#include "vc_object_store/geometry/Geometry.hpp"
#include <cmath>
#include <span>

namespace vc::geometry {

inline double dot(const Point& a, const Point& b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
inline Point cross(const Point& a, const Point& b) {
    return {a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]};
}
inline Point axpy(const Point& a, double s, const Point& b) { return {a[0] + s*b[0], a[1] + s*b[1], a[2] + s*b[2]}; }
inline Point minus(const Point& a, const Point& b) { return {a[0]-b[0], a[1]-b[1], a[2]-b[2]}; }
inline double norm(const Point& a) { return std::sqrt(dot(a, a)); }
inline bool normalize(Point& a) {
    const double n = norm(a);
    if (!(n > 1e-12) || !std::isfinite(n)) return false;
    for (auto& v : a) v /= n;
    return true;
}
inline Point pointAt(std::span<const double> xyz, size_t i) { return {xyz[3*i], xyz[3*i+1], xyz[3*i+2]}; }

}
