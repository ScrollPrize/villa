#pragma once

#include "vc/tracer/DirectionField.hpp"

#include <ceres/ceres.h>
#include <ceres/rotation.h>

#include <cmath>

namespace vc::tracer::detail {

inline double directionSampleCoordinate(double value)
{
    return value;
}

template <int N>
double directionSampleCoordinate(const ceres::Jet<double, N>& value)
{
    return value.a;
}

template <typename T>
bool directionResidual(const DirectionField& field, double weight, const T* base,
                       const T* vector, T* residual)
{
    const cv::Vec3d xyz{directionSampleCoordinate(base[0]), directionSampleCoordinate(base[1]),
                        directionSampleCoordinate(base[2])};
    cv::Vec3d direction;
    double localWeight;
    // The field is sampled at the current position. Only the surface geometry
    // is differentiated, as the orientation samples are discrete and signless.
    if (!field.sample(xyz, direction, localWeight)) {
        residual[0] = T(0);
        return true;
    }

    using std::abs;
    using std::sqrt;
    // Byte rounding can put a unit direction outside the unit sphere. Its
    // squared residual would then favor a tilt away from exact alignment.
    const double squaredNorm = direction.dot(direction);
    if (squaredNorm > 1.0)
        direction *= 1.0 / std::sqrt(squaredNorm);
    const T axis[3]{T(direction[0]), T(direction[1]), T(direction[2])};
    const T length = sqrt(ceres::DotProduct(vector, vector) + T(1e-12));
    residual[0] = T(weight * localWeight) * (T(1) - abs(ceres::DotProduct(vector, axis)) / length);
    return true;
}

struct TangentDirectionLoss {
    const DirectionField& field;
    double weight;

    template <typename T>
    bool operator()(const T* base, const T* neighbor, T* residual) const
    {
        const T tangent[3]{neighbor[0] - base[0], neighbor[1] - base[1], neighbor[2] - base[2]};
        return directionResidual(field, weight, base, tangent, residual);
    }

    static ceres::CostFunction* Create(const DirectionField& field, double weight)
    {
        return new ceres::AutoDiffCostFunction<TangentDirectionLoss, 1, 3, 3>(
            new TangentDirectionLoss{field, weight});
    }
};

struct NormalDirectionLoss {
    const DirectionField& field;
    double weight;

    template <typename T>
    bool operator()(const T* base, const T* horizontal, const T* vertical, T* residual) const
    {
        const T u[3]{horizontal[0] - base[0], horizontal[1] - base[1], horizontal[2] - base[2]};
        const T v[3]{vertical[0] - base[0], vertical[1] - base[1], vertical[2] - base[2]};
        T normal[3];
        ceres::CrossProduct(u, v, normal);
        return directionResidual(field, weight, base, normal, residual);
    }

    static ceres::CostFunction* Create(const DirectionField& field, double weight)
    {
        return new ceres::AutoDiffCostFunction<NormalDirectionLoss, 1, 3, 3, 3>(
            new NormalDirectionLoss{field, weight});
    }
};

} // namespace vc::tracer::detail
