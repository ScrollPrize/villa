#include "vc_tomography/calibration/refill.hpp"
#include "vc_tomography/common.hpp"
#include <algorithm>
#include <complex>
#include <numbers>

namespace vc_tomography::calibration {
namespace {
using Complex = std::complex<double>;
constexpr double tau = 2 * std::numbers::pi;

struct Estimate {
    double delay = 0, coherence = 0, ratio = 0;
    bool reliable = false;
};

// One unconstrained complex amplitude per harmonic. After eliminating it,
// minimize the residual by maximizing the coherent energy across bands.
// This needs neither individual shot times nor a model of the dip waveform.
Estimate estimate(std::span<const double> x, const std::vector<double>& row, double period,
                  double limit, const std::vector<double>& hz, std::vector<double>* by_frequency) {
    const auto bands = row.size(), frames = x.size() / bands;
    std::vector<Complex> spectrum(hz.size() * bands);
    std::vector<double> trend(bands);
    for (std::size_t j = 0; j < bands; ++j)
        trend[j] = (x[x.size() - bands + j] - x[j]) / (frames - 1);
    double energy = 0;
    for (std::size_t i = 0; i + 1 < frames; ++i) {
        const auto* a = x.data() + i * bands;
        // The first difference removes static offsets. Remove its mean
        // too, so a slow linear change cannot masquerade as a periodic dip.
        for (std::size_t k = 0; k < hz.size(); ++k) {
            const Complex factor = std::polar(1., -tau * (hz[k] * period) * i);
            for (std::size_t j = 0; j < bands; ++j) {
                const double change = a[bands+j] - a[j] - trend[j];
                spectrum[k*bands+j] += factor * change;
                if (k == 0) energy += change * change;
            }
        }
    }
    double total = 0;
    for (auto z : spectrum) total += std::norm(z);
    if (!std::isfinite(energy) || !std::isfinite(total)) throw Error("beam phase: levels out of range");
    if (!energy || !total) return {};
    const auto power = [&](double delay, std::size_t begin, std::size_t end) {
        double value = 0;
        for (std::size_t k = begin; k < end; ++k) {
            Complex sum{};
            for (std::size_t j = 0; j < bands; ++j)
                sum += spectrum[k*bands+j] * std::polar(1., -tau * hz[k] * delay * row[j]);
            value += std::norm(sum);
        }
        return value;
    };
    const auto peak = [&](std::size_t begin, std::size_t end) {
        // Each band pair makes at most one cycle across the physical
        // search interval. Locate the best lobe, then refine its maximum.
        double h = limit / 64, best = 0, high = power(0, begin, end);
        for (int i = -64; i <= 64; ++i) {
            const double y = power(i*h, begin, end);
            if (y > high) high = y, best = i*h;
        }
        if (std::abs(best) < limit) {
            for (int i = 0; i < 4; ++i, h *= .1) {
                const double l = power(best-h, begin, end), m = power(best, begin, end), r = power(best+h, begin, end);
                const double curvature = 2*m - l - r;
                if (!(curvature > 0)) break;
                best = std::clamp(best + h * .5 * (r-l) / curvature, -limit, limit);
            }
        }
        return best;
    };
    Estimate result;
    result.delay = peak(0, hz.size());
    result.coherence = power(result.delay, 0, hz.size()) / (total * bands);
    result.ratio = total / energy / hz.size();
    result.reliable = result.coherence >= .5 && result.ratio >= 3 && std::abs(result.delay) < limit;
    if (by_frequency)
        for (std::size_t k = 0; k < hz.size(); ++k) by_frequency->push_back(peak(k, k+1));
    return result;
}
}  // namespace

BeamPhase fit_beam_phase(std::span<const double> levels, std::span<const double> centres,
                         int n_rows, double period_s, double raster_s, bool rows_from_middle) {
    if (n_rows < 2 || centres.size() < 2 || centres.size() > std::size_t(n_rows) ||
        levels.size() % centres.size() || levels.size() / centres.size() < 8 ||
        !(std::isfinite(period_s) && period_s > 0 && std::isfinite(raster_s) && raster_s > 2*period_s))
        throw Error("beam phase: expected consecutive frames, row bands and a pulse frequency below Nyquist");
    const auto frames = levels.size() / centres.size();
    const double span = rows_from_middle ? .5*n_rows : n_rows, limit = period_s / span;
    std::vector<double> row;
    for (double r : centres) {
        if (!(r >= 0 && r <= n_rows-1)) throw Error("beam phase: band centre outside detector");
        const double d = r - .5*(n_rows-1);
        row.push_back(rows_from_middle ? std::abs(d) : d);
    }
    const auto [lo, hi] = std::minmax_element(row.begin(), row.end());
    if (!(*hi > *lo)) throw Error("beam phase: bands have identical readout coordinates");
    BeamPhase result;
    for (int i = 1; i <= 64 && (2*i)*period_s < raster_s; ++i)
        result.frequency_hz.push_back(i/raster_s);
    const auto half = (frames/2) * row.size();
    const auto early = estimate(levels.first(half), row, period_s, limit, result.frequency_hz, nullptr);
    const auto late = estimate(levels.subspan(half), row, period_s, limit, result.frequency_hz, nullptr);
    const auto all = estimate(levels, row, period_s, limit, result.frequency_hz, &result.harmonic_delay_s);
    result.delay_s = all.delay;
    result.coherence = all.coherence;
    result.power_ratio = all.ratio;
    result.early_s = early.delay;
    result.late_s = late.delay;
    result.disagreement_frames = std::abs(early.delay-late.delay) / limit;
    result.usable = all.reliable && early.reliable && late.reliable && result.disagreement_frames <= .05 &&
                    *hi - *lo >= .5 * span;
    return result;
}
}  // namespace vc_tomography::calibration
