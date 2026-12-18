#include "vc_tomography/projection_matching.hpp"
#include <algorithm>
#include "vc_tomography/calibration/registration.hpp"
#include "calibration/stats.hpp"
#include "common/projector_backend.hpp"
#include "common/staged.hpp"
#include "cpu/each.hpp"

namespace vc_tomography::projection {
namespace kernel {
static std::vector<CorrelationTerms> correlate(const Detector& d, const float* pred, const float* obs, Device dev) {
    if (d.rows < 9 || d.cols < 9) throw Error("projector: pooled correlation needs at least 9 by 9 samples");
    const std::size_t h = d.rows, w = d.cols, size = h * w;
    const auto lanes = std::min<std::size_t>(256, (h - 8) * (w - 8));
    // Limit staging to a batch, even for several gigabytes of held-out data.
    const std::size_t batch = std::min({d.views.size(), std::size_t(512), 1 + (1 << 22) / size});
    std::vector<double> partial(batch * lanes * 5);
    std::vector<CorrelationTerms> result(d.views.size());
    const auto y = d.row_step, x = d.col_step;
    for (std::size_t start = 0; start < result.size(); start += batch) {
        const auto n = std::min(batch, result.size() - start);
        staged(dev, [&](const float* a, const float* b, double* out) {
            const Correlate op{a, b, out, h, w, lanes};
            VC_TOMOGRAPHY_ON(dev, run, op, n * lanes);
        }, to_device(pred + start * size, n * size), to_device(obs + start * size, n * size),
           from_device(partial.data(), n * lanes * 5));
        for (std::size_t k = 0; k < n; ++k) {
            CorrelationTerms t{};
            for (std::size_t i = 0; i < lanes; ++i)
                for (int j = 0; j < 5; ++j) t[j] += partial[(k * lanes + i) * 5 + j];
            result[start + k] = {t[0] / y, t[1] / x, t[2] / y / y, t[3] / y / x, t[4] / x / x};
        }
    }
    return result;
}
}  // namespace kernel

std::array<double, 2> pooled_shift(const CorrelationTerms& t) {
    const auto [gy, gx, yy, yx, xx] = t;
    const double det = yy * xx - yx * yx, trace = yy + xx;
    if (!(trace > 0 && det > 1e-12 * trace * trace)) return {NAN, NAN};
    const double y = (xx * gy - yx * gx) / det, x = (yy * gx - yx * gy) / det;
    if (!std::isfinite(x) || !std::isfinite(y)) return {NAN, NAN};
    return {y, x};
}

namespace {

// Keep enough measured pixels around each window to re-centre once a
// registration moves by a whole sample. Report failed registrations too.
PositionError displacement(calibration::Registrar& reg, const Detector& d, const float* pred, const float* obs, int margin, double threshold) {
    const int guard = margin / 2, inset = guard + margin;
    const auto cut = [&](const float* src, float* dst, int y, int x, int start) {
        const int width = d.cols - 2 * start;
        for (int i = start; i < d.rows - start; ++i) {
            std::copy_n(src + std::size_t(i + y) * d.cols + start + x, width, dst);
            dst += width;
        }
    };
    cut(pred, reg.staging_a(), 0, 0, inset);
    int y = 0, x = 0;
    PositionError out;
    for (int attempt = 0; attempt < 4; ++attempt) {
        cut(obs, reg.staging_b(), y, x, guard);
        const auto r = reg.run(reg.staging_a(), reg.staging_b());
        out.row = (y + r.shift[1]) * d.row_step;
        out.col = (x + r.shift[2]) * d.col_step;
        out.correlation = r.correlation;
        if (!r.whole[1] && !r.whole[2]) {
            out.accepted = r.converged && !r.at_edge && r.correlation >= threshold &&
                           std::isfinite(out.row) && std::isfinite(out.col);
            break;
        }
        y += r.whole[1];
        x += r.whole[2];
        if (std::abs(y) > guard || std::abs(x) > guard) break;
    }
    return out;
}
}  // namespace

PredictionScore score(const Detector& d, const float* pred, const float* obs, int margin, double threshold, Device dev,
                      bool pooled) {
    const auto count = d.pixels(), size = count / d.views.size();
    if (!pred || !obs) throw Error("projector: missing predictions or observations");
    if (margin && (margin < 2 || margin > (std::min(d.rows, d.cols) - 4) / 3 || !(threshold >= 0 && threshold <= 1)))
        throw Error("projector: need correlation in [0,1], margin >= 2 and at least 3 * margin + 4 samples on each axis");
    PredictionScore out;
    out.view_rms.resize(d.views.size());
    std::vector<double> bias(d.views.size()), energy(d.views.size());
    cpu::each(d.views.size(), [&](std::size_t k) {
        double sum = 0, error = 0, norm = 0;
        for (std::size_t i = k * size; i < (k + 1) * size; ++i) {
            const double observed = obs[i], delta = pred[i] - observed;
            sum += delta;
            error += delta * delta;
            norm += observed * observed;
        }
        out.view_rms[k] = std::sqrt(error / size);
        bias[k] = sum;
        energy[k] = norm;
    });
    double norm = 0;
    for (std::size_t k = 0; k < d.views.size(); ++k) {
        out.bias += bias[k];
        norm += energy[k];
        out.rms += out.view_rms[k] * out.view_rms[k];
    }
    out.rms = std::sqrt(out.rms / d.views.size());
    if (!std::isfinite(out.rms)) throw Error("projector: score requires finite predictions and observations");
    out.bias /= count;
    out.relative_rms = norm > 0 ? out.rms / std::sqrt(norm / count) : NAN;
    if (pooled) out.correlation_terms = kernel::correlate(d, pred, obs, dev);
    if (!margin) return out;
    const int inset = margin + margin / 2;
    const int shape[] = {1, d.rows - 2 * inset, d.cols - 2 * inset}, margins[] = {0, margin, margin};
    calibration::RegistrationOptions opt;
    opt.search[0] = 0;
    opt.stripe_notch = 0;
    opt.threads = 1;
    for (int k = 1; k <= 2; ++k) opt.search[k] = std::min((shape[k] - 1) / 2, margin / 2 + 1);
    calibration::Registrar reg(shape, margins, opt, dev);
    std::vector<double> distances;
    double y = 0, x = 0;
    for (std::size_t i = 0; i < count; i += size) {
        const auto r = displacement(reg, d, pred + i, obs + i, margin, threshold);
        out.positions.push_back(r);
        if (r.accepted) {
            y += r.row;
            x += r.col;
            distances.push_back(std::hypot(r.row, r.col));
        }
    }
    out.accepted = distances.size();
    if (out.accepted) {
        out.mean_row = y / out.accepted;
        out.mean_col = x / out.accepted;
        out.median_distance = calibration::median(std::move(distances));
    }
    return out;
}
}  // namespace vc_tomography::projection
