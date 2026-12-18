#pragma once
#include <array>
#include "vc_tomography/calibration/solve.hpp"

namespace vc_tomography::calibration {
struct TransferFit : FitSummary {
    std::vector<double> x, residual;
    double rms = 0;
};
// Film transfer: (1 + A k^2) [a exp(-s1^2 k^2/2) + (1-a) exp(-s2^2 k^2/2)],
// k=2*pi*frequency. Bounds [1,0,.2,.2]..[100,1,4,6]; logarithmic residuals.
TransferFit fit_transfer(const std::vector<double>& frequency, const std::vector<double>& gain, const SolveOptions& options = {});
std::vector<double> transfer_model(const std::vector<double>& parameters, const std::vector<double>& frequency);
// Column smear ratio sinc(smear*frequency), smear in [0,2] pixels.
TransferFit fit_smear(const std::vector<double>& frequency, const std::vector<double>& ratio, const SolveOptions& options = {});

// One frequency bin of registered, opposed native detector intensities. Reverse
// the second image in columns and account for the two calibrated poses first.
// u, v (cycles/pixel), Re and Im of sum(A conj B), sum(|A|^2), sum(|B|^2).
using OpposedBin = std::array<double, 6>;
// dx of unit point lobe, then two groups of (weight, dx, sigma_x, sigma_y).
// The fixed reference weight and zero spreads remove the phase fit's gauges.
using ColumnPhaseParameters = std::array<double, 9>;
struct ColumnPhaseFit : TransferFit {
    std::string column_phase;  // detector_response_spec and correct_column_phase
};
// Fit the wrapped cross-phase residual. Each bin's squared error is weighted by
// cross-power magnitude times coherence, normalised to mean weight one.
ColumnPhaseFit fit_column_phase(const std::vector<OpposedBin>& bins, const ColumnPhaseParameters& start,
                                const ColumnPhaseParameters& lower, const ColumnPhaseParameters& upper,
                                const SolveOptions& options = {});
}
