#pragma once
#include <Eigen/Core>
#include "calibration/geometry_controls.hpp"
#include "common/projector_plan.hpp"
#include "vc_tomography/projection_matching.hpp"

namespace vc_tomography::projection::kernel {
struct Controls {
    const Acquisition& acq;
    const Geometry& start;
    const std::map<std::string, double>& bounds;
    Eigen::VectorXd offset;  // in units of each parameter's bound

    std::map<std::string, double> changes(const Eigen::VectorXd& x) const {
        auto out = bounds;
        int i = 0;
        for (auto& [name, bound] : out) bound *= x[i++];
        return out;
    }
    Geometry at(const Eigen::VectorXd& x) const {
        auto updates = changes(x);
        Geometry g = start;
        g.divergence = divergence_of(acq, start);
        const auto apply = [&](const std::string& name, double& v) {
            auto it = updates.find(name);
            if (it != updates.end()) {
                v += it->second;
                updates.erase(it);
            }
        };
        apply("divergence", g.divergence);
        if (g.magnification.empty()) g.magnification.assign(acq.scans.size(), 1.);
        for (std::size_t i = 0; i < g.magnification.size(); ++i)
            if (i != std::size_t(acq.anchor)) apply("scan" + std::to_string(i) + ".magnification", g.magnification[i]);
        for (std::size_t i = 0; i < g.motion.size(); ++i) {
            const auto prefix = "motion." + std::to_string(i);
            apply(prefix + ".column", g.motion[i].column);
            apply(prefix + ".row", g.motion[i].row);
            apply(prefix + ".angle", g.motion[i].angle);
            apply(prefix + ".roll", g.motion[i].roll);
            apply(prefix + ".log_magnification", g.motion[i].log_magnification);
            apply(prefix + ".radial", g.motion[i].radial);
            apply(prefix + ".decenter_x", g.motion[i].decenter_x);
            apply(prefix + ".decenter_y", g.motion[i].decenter_y);
        }
        g.parameters = calibration::geometry_calibration::offset_parameters(acq, start.parameters, updates);
        return g;
    }
};

Eigen::VectorXd bounded_step(const Eigen::MatrixXd& normal, const Eigen::VectorXd& rhs, const Eigen::VectorXd& x);

inline double line_change(const Ray& a, const Ray& b, const Ray& gradient) {
    double v = 0;
    for (int m = 0; m < 3; ++m)
        v += (b.p[m] - a.p[m]) * gradient.p[m] + (b.d[m] - a.d[m]) * gradient.d[m];
    return v;
}
}  // namespace vc_tomography::projection::kernel
