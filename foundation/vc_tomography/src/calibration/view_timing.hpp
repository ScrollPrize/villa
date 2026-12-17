#pragma once

#include "calibration/stats.hpp"
#include "vc_tomography/calibration/geometry_calibration.hpp"

namespace vc_tomography::calibration::geometry_calibration {

// For a matched ray, the angular residual in frames changes by the signed
// row separation times the change in shutter delay (frames per row).
// Use the same baselines and robust estimator before and after the solve.
struct ViewTiming {
    std::vector<double> corrections, distances, errors;

    void add(const Acquisition& acq, const Comparison& c, double frames) {
        const double rows = timing_rows(acq, c.b.row) - timing_rows(acq, c.a.row);
        if (!std::isfinite(rows) || std::fabs(rows) < 16 || !std::isfinite(frames)) return;
        corrections.push_back(frames / rows);
        distances.push_back(std::fabs(rows));
        errors.push_back(std::fabs(frames));
    }

    bool enough() const { return corrections.size() >= 8; }
    double correction() const { return median(corrections); }
};

}  // namespace vc_tomography::calibration::geometry_calibration
