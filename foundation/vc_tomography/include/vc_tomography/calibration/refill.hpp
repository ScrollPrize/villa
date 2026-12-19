#pragma once
#include <cmath>
#include <limits>
#include <span>
#include "vc_tomography/calibration/solve.hpp"

namespace vc_tomography::calibration {
// Relative phases of periodic beam fluctuations in unobscured detector bands.
// delay_s is signed seconds per stored row. The two halves are independent
// checks of repeatability, not confidence bounds on the common estimate.
struct BeamPhase {
    double delay_s = 0, coherence = 0, power_ratio = 0;
    double early_s = 0, late_s = 0, disagreement_frames = 0;
    bool usable = false;
    std::vector<double> frequency_hz, harmonic_delay_s;
};
// Row-major log levels [consecutive frames, bands]. centres are stored
// detector row indices, raster_s is the period of the pulse train.
BeamPhase fit_beam_phase(std::span<const double> levels, std::span<const double> centres,
                         int n_rows, double period_s, double raster_s, bool rows_from_middle = false);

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
// A camera reads its frame's rows before the next frame (from the middle, each half).
inline bool row_time_fits_frame(double seconds_per_row, int n_rows, double T, bool rows_from_middle = false) {
    const double timed_rows = rows_from_middle ? 0.5 * n_rows : static_cast<double>(n_rows);
    return std::isfinite(seconds_per_row) && std::fabs(seconds_per_row) * timed_rows <= T;
}
inline bool refill_row_time_identified(const RefillSolution& s, int n_rows, double T, bool rows_from_middle = false) {
    return s.usable && s.uncertainty_available && !s.x.empty() && row_time_fits_frame(s.x[0], n_rows, T, rows_from_middle);
}
}
