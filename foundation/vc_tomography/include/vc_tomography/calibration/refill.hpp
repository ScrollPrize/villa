#pragma once
#include <cmath>
#include <limits>
#include "vc_tomography/calibration/solve.hpp"

namespace vc_tomography::calibration {
struct RefillSolution : FitSummary {
    // Signed seconds/row, positive decay [s], first shot offset [s], raster [s],
    // four spatial amplitude coefficients, then one amplitude per shot.
    std::vector<double> x, residual;
    std::vector<int> shots;
    double noise = 0;
    double row_time_se = std::numeric_limits<double>::quiet_NaN();
    bool uncertainty_available = false;
};
// x is (frames, n_rows): logarithmic row levels around a refill. pre counts the
// leading frames before the refill. Period T and exposure gate E are seconds.
// Shot selection, both sign initialisations, fitting and covariance run in C++.
RefillSolution fit_refill_shots(const double* x, std::size_t frames, int n_rows, double T, double E, int pre,
                              const SolveOptions& options = {}, bool rows_from_middle = false);
// Whether a fit's row time is one to take: usable, with an uncertainty (the dips identify it), and the rows timed
// within one frame period T (a camera reads its frame's rows before the next frame; from the middle, each half).
inline bool refill_row_time_identified(const RefillSolution& s, int n_rows, double T, bool rows_from_middle = false) {
    if (!s.usable || !s.uncertainty_available || s.x.empty() || !std::isfinite(s.x[0])) return false;
    const double timed_rows = rows_from_middle ? 0.5 * n_rows : static_cast<double>(n_rows);
    return std::fabs(s.x[0]) * timed_rows <= T;
}
}
