#pragma once

#include "common/accumulate_core.hpp"

namespace vc_tomography::overlap {

// Work on the common columns of the merged grid. Exclude the detector ends
// from the regression, but evaluate the fit all the way to either endpoint.
struct Span {
    static constexpr int guard = 10;
    static constexpr int min_width = 2 * guard + 25;  // at least the width of the luminosity window after trimming
    int first = 0, width = 0;
    bool main_right = false;
    HR_HD int count() const { return width ? width - 2 * guard : 0; }
    HR_HD double moment() const { return (double(count()) * count() - 1.) / 12.; }
};

struct Fit {
    float offset, slope, curve, valid;
};

struct Channel {
    float* sum;
    const float *weight, *previous, *a, *b;
    float *total_a, *total_b;
};

// Least squares on a complete symmetric grid. 1, x, x² - mean(x²)
// are orthogonal, including when the centre is between two columns.
struct Moments {
    double a, b, c;
    int supported;

    HR_HD void sample(Span span, int t, float difference) {
        const double x = t - .5 * (span.count() - 1);
        a += difference;
        b += x * difference;
        c += (x * x - span.moment()) * difference;
        ++supported;
    }

    HR_HD Fit fit(Span span) const {
        const double n = span.count(), m = span.moment();
        if (supported != span.count()) return {};
        return {float(a / n), float(b / (n * m)), float(c / (n * m * (n * n - 4.) / 15.)), 1.f};
    }
};

HR_HD void observe(Moments& m, Span span, Channel ch, std::size_t row, int t, float main_sum) {
    const auto i = row + span.first + Span::guard + t;
    const float p = ch.previous[i], w = hd::sub(ch.weight[i], p);
    if (!(p > 0.f && w > 0.f)) return;
    const float d = hd::sub(hd::div(hd::sub(ch.sum[i], main_sum), w), hd::div(main_sum, p));
    if (hd::is_finite(d)) m.sample(span, t, d);
}

// The luminosity step already reads the Gaussian's context across chunk boundaries.
HR_HD Fit smooth(const Fit* fits, int q, int height, const float* gz, int radius) {
    Fit s{};
    const int y = q % height;
    for (int j = hd::imax(-radius, -y); j <= hd::imin(radius, height - y - 1); ++j) {
        const Fit f = fits[q + j];
        const float g = gz[radius + j];
        s.offset = hd::fma(g, f.offset, s.offset);
        s.slope = hd::fma(g, f.slope, s.slope);
        s.curve = hd::fma(g, f.curve, s.curve);
        s.valid = hd::add(s.valid, hd::mul(g, f.valid));
    }
    return {hd::div(s.offset, s.valid), hd::div(s.slope, s.valid), hd::div(s.curve, s.valid), 1.f};
}

HR_HD float offset(Channel ch, int q) {
    return accum_core::luminosity_diff(ch.a[q], ch.b[q], ch.total_a[q], ch.total_b[q]);
}

HR_HD float evaluate(Span span, Fit fit, int t, float d) {
    const float x = t - .5f * (span.width - 1);
    return hd::fma(fit.curve, hd::sub(x * x, float(span.moment())),
                   hd::fma(fit.slope, x, hd::sub(fit.offset, d)));
}

HR_HD float fraction(Span span, int t) {
    return hd::div(float(span.main_right ? t : span.width - 1 - t), float(span.width - 1));
}

// Remove just the residual after the usual constant correction. Assign it
// towards each detector's outer edge, without changing either ray weight.
HR_HD void adjust(Span span, Fit fit, int t, std::size_t row, Channel ch, float d) {
    const float e = evaluate(span, fit, t, d);
    const float f = fraction(span, t);
    const auto i = row + span.first + t;
    ch.sum[i] = hd::fma(hd::fma(-f, ch.weight[i], ch.previous[i]), e, ch.sum[i]);
}

// Tile matches are solved in aligned -log rows, after the per-tile level solve.
// Each tile gets its own local span and the fit of its neighbour minus itself.
struct TileMatch {
    Span span;
    Fit fit;
};

struct ApplyTileMatches {
    const TileMatch* matches;
    int neighbours, n, stride, width;
    const std::int32_t* first;
    const float* weights;
    float *signal, *canvas;

    HR_HD void operator()(std::size_t i) const {
        const int r = int(i / n), c = int(i % n);
        const auto k = std::size_t(r) * stride + c;
        if (!(weights[k] > 0.f)) return;
        float sum = 0.f;
        int count = 0;
        for (int j = 0; j < neighbours; ++j) {
            const auto& m = matches[std::size_t(r) * neighbours + j];
            const int t = c - m.span.first;
            if (t < 0 || t >= m.span.width) continue;
            sum = hd::fma(1.f - fraction(m.span, t), evaluate(m.span, m.fit, t, 0.f), sum);
            ++count;
        }
        // Average the proposals at multiply covered rays, independent of the order
        // in which tiles were added. Both the ordinary and regional FBP use them.
        if (!count) return;
        const float correction = hd::mul(weights[k], hd::div(sum, float(count)));
        signal[k] += correction;
        const int x = first[r] + c;
        if (x >= 0 && x < width) canvas[std::size_t(r) * width + x] += correction;
    }
};

}  // namespace vc_tomography::overlap

namespace vc_tomography::cpu {
void apply_tile_matches(int rows, overlap::ApplyTileMatches op);
void fit_overlap(overlap::Span, overlap::Channel, int rows, int nx, const float* saved, overlap::Fit* fits);
void apply_overlap(overlap::Span, overlap::Channel, int rows, int nx, int height, const float* gz, int radius, const overlap::Fit*);
}
namespace vc_tomography::cuda {
void apply_tile_matches(int rows, overlap::ApplyTileMatches op);
void fit_overlap(overlap::Span, overlap::Channel, int rows, int nx, const float* saved, overlap::Fit* fits);
void apply_overlap(overlap::Span, overlap::Channel, int rows, int nx, int height, const float* gz, int radius, const overlap::Fit*);
}
