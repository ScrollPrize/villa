#include "common/motion_core.hpp"
#include "common/staged.hpp"
#include "motion_model.hpp"

#include <algorithm>
#include <numeric>
#include <vc_reader/native/sampling_math.hpp>

namespace vc_tomography::motion {

// Evaluate the same bilinear weights in both backends, once per
// sub-cell position. vc_reader's native sampler uses host C++20.
const Weights* interpolation_weights() {
    static const auto weights = [] {
        std::array<Weights, spacing * spacing> t{};
        const int shape[] = {2, 2};
        for (int i = 0; i < spacing * spacing; ++i) {
            const float q[] = {float(i / spacing) / spacing, float(i % spacing) / spacing};
            vcr::sampling::clampedCorners<2>(shape, q, [&](std::size_t j, float w) { t[i].w[j] = w; });
        }
        return t;
    }();
    return weights.data();
}

// In a stack of unwrapped views a point at depth d traverses -d * step
// columns per view. Its Fourier coefficients lie on ft = d * step * fx.
// Disjoint radial bands estimate how much of a shift is repeatable.
const Spectrum& spectrum() {
    static const Spectrum spec = [] {
        std::vector<Frequency> bucket[groups];
        for (int a = 0; a < length; ++a) {
            const double t = double(a < length / 2 ? a : a - length) / length;
            for (int j = 0; j < height; ++j) {
                const double y = double(j < height / 2 ? j : j - height) / height;
                for (int i = 1; i <= width / 2; ++i) {
                    const double x = double(i) / width, r = std::hypot(x, y), v = t / x;
                    if (x < .06 || r >= .37 || std::abs(t) >= .45 || std::abs(v) >= velocities * dv / 2) continue;
                    const int b = int(std::floor((v + velocities * dv / 2) * (1. / dv)));
                    const int k = (a * height + j) * (width / 2 + 1) + i;
                    bucket[b + velocities * (r >= .25)].push_back({k, float(2 * M_PI * x), float(2 * M_PI * y), float(2 * M_PI * t)});
                }
            }
        }
        Spectrum s;
        for (const auto& cells : bucket) {
            s.start.push_back(int(s.bins.size()));
            s.bins.insert(s.bins.end(), cells.begin(), cells.end());
        }
        s.start.push_back(int(s.bins.size()));
        return s;
    }();
    return spec;
}

Overlap measure([[maybe_unused]] Device device, const Strips& strips, int y, int count, const float* angles, double advance) {
    Overlap overlap;
    if (y < 0 || y + height >= strips.rows || count < length) return {};
    std::vector<int> ok(count), starts;
    VC_TOMOGRAPHY_ON(device, motion_support, strips, y, count, ok.data());
    // No interpolation across a gap. Require a continuous turn of measured
    // crossing angles so that every azimuth has the same support.
    int best = 0, end = 0, run = 0;
    for (int i = 0; i < count; ++i) {
        run = ok[i] ? run + 1 : 0;
        if (run > best) best = run, end = i + 1;
    }
    for (int i = end - best; i + length <= end; i += stride) {
        starts.push_back(i);
        const double theta = -angles[i + length / 2];
        if (overlap.angles.empty()) overlap.angles.push_back(theta);
        else {
            const double diff = std::remainder(theta - overlap.angles.back(), 2 * M_PI);
            if (!(diff > 0)) return {};
            overlap.angles.push_back(overlap.angles.back() + diff);
        }
    }
    if (starts.empty() || overlap.angles.back() - overlap.angles.front() < 2 * M_PI) return {};
    overlap.samples.resize(starts.size() * groups);
    VC_TOMOGRAPHY_ON(device, motion_observe, strips, y, starts, advance, overlap.samples.data());
    return overlap;
}

namespace {
struct Crossing {
    double c, s, residual;
    Observation low, high;
};
struct Point {
    Crossing a, b;
    double z, other, weight;
};

// A point outside the crossing circle meets the seam twice. Each crossing
// measures one projection of the relative in-plane displacement and the same
// axial displacement. The turn has decreasing FBP angles.
bool crossings(const Plane& p, const Fit& fit, const Overlap& o, double x, double y, Point& v) {
    const auto& pair = p.pair;
    const double u = pair.seam - p.bp.rot_center - .5;
    const double d2 = x * x + y * y - u * u;
    if (d2 <= 0) return false;
    const double depth = std::sqrt(d2);
    if (depth * pair.step() > (velocities - 1) * dv / 2) return false;
    const double azimuth = std::atan2(y, x);
    const auto& theta = o.angles;
    const int shape[2] = {int(theta.size()), velocities};
    for (int j = 0; j < 2; ++j) {
        const double d = j ? depth : -depth;
        const double target = azimuth - std::atan2(d, u);
        const double q = -target - theta.front();
        const double angle = theta.front() + (q - std::floor(q / (2 * M_PI)) * (2 * M_PI));
        const int i = std::clamp(int(std::upper_bound(theta.begin(), theta.end(), angle) - theta.begin()), 1, shape[0] - 1);
        const double at = (i - 1) + (angle - theta[i - 1]) / (theta[i] - theta[i - 1]);
        const double bin = d * pair.step() / dv + (velocities - 1) * .5;
        auto& c = j ? v.b : v.a;
        for (int band = 0; band < 2; ++band) {
            const double pos[] = {at, std::clamp(bin, 0., double(velocities - 1))};
            double shift = 0, z = 0, weight = 0;
            vcr::sampling::clampedCorners<2>(shape, pos, [&](std::size_t k, double w) {
                const auto m = o.samples[(k / velocities * bands + band) * velocities + k % velocities];
                weight += w * m.weight;
                shift += w * m.weight * m.u;
                z += w * m.weight * m.z;
            });
            if (!(weight > 0)) return false;
            (band ? c.high : c.low) = {float(shift / weight), float(z / weight), float(weight)};
        }
        const Harmonics h(target);
        c.c = h.c[1];
        c.s = h.s[1];
        const auto ray = h.view(fit.v, 0, pair.step());
        c.residual = fit.v[Relative] + ray.ta_shift + d * ray.ta_angle;
    }
    v.weight = v.a.low.weight + v.b.low.weight;
    v.z = (v.a.low.weight * v.a.low.z + v.b.low.weight * v.b.low.z) / v.weight;
    v.other = (v.a.high.weight * v.a.high.z + v.b.high.weight * v.b.high.z) / (v.a.high.weight + v.b.high.weight);
    return true;
}
}  // namespace

bool relative(const Plane& p, const Fit& fit, const std::vector<Site>& sites, const Overlap& o, Geometry& geo) {
    if (o.samples.empty()) return false;
    const double centre = p.bp.center;
    // Estimate noise from the difference of two bands, and signal from
    // their cross-power. Weight by the squared coherence of BOTH bands.
    double signal = 0, noise = 0;
    for (const auto& site : sites) {
        Point v{};
        if (site.test || !crossings(p, fit, o, site.x + side / 2 - centre, site.y + side / 2 - centre, v)) continue;
        for (const auto& a : {v.a, v.b}) {
            const double wt = a.low.weight * a.high.weight;
            const double e = a.low.u - a.high.u;
            signal += wt * (a.low.u - a.residual) * (a.high.u - a.residual);
            noise += wt * e * e * wt / (a.low.weight + a.high.weight);
        }
    }
    const double lambda = signal > 0 ? noise / signal : 0;
    const int pitch = (p.pair.grid + spacing - 1) / spacing + 1;
    std::vector<Point> points(pitch * pitch);
    std::vector<int> index;
    std::vector<Displacement> field(points.size());
    const double disk2 = centre * centre;
    for (int i = 0; i < int(points.size()); ++i) {
        const double x = (i % pitch) * spacing - centre, y = (i / pitch) * spacing - centre;
        auto& v = points[i];
        if (!crossings(p, fit, o, x, y, v)) continue;
        if (x * x + y * y < disk2) index.push_back(i);
        if (signal <= 0) continue;
        double xx = lambda, xy = 0, yy = lambda, rx = 0, ry = 0;
        for (const auto& a : {v.a, v.b}) {
            const double wx = a.low.weight * a.c, wy = a.low.weight * a.s;
            xx += wx * a.c;
            xy += wx * a.s;
            yy += wy * a.s;
            rx += wx * (a.low.u - a.residual);
            ry += wy * (a.low.u - a.residual);
        }
        const double det = xx * yy - xy * xy;
        if (det > 0) {
            field[i].x = float((yy * rx - xy * ry) / det);
            field[i].y = float((xx * ry - xy * rx) / det);
        }
    }
    if (index.empty()) return false;
    // Learn the regression of the other band's z on the first band's z
    // as a function of reliability. Equal-count bins, cube-root bin count.
    std::sort(index.begin(), index.end(), [&](int a, int b) {
        return points[a].weight == points[b].weight ? a < b : points[a].weight < points[b].weight;
    });
    const int count = int(index.size()), bins = int(std::round(std::cbrt(count)));
    std::vector<double> weights, gains;
    for (int j = 0, begin = 0; j < bins; ++j) {
        const int end = begin + count / bins + int(j < count % bins);
        double w = 0, a = 0, b = 0;
        for (int k = begin; k < end; ++k) {
            const auto& v = points[index[k]];
            w += v.weight;
            a += v.z * v.other;
            b += v.z * v.z;
        }
        weights.push_back(w / (end - begin));
        gains.push_back(b > 0 ? a / b : 0);
        begin = end;
    }
    for (std::size_t i = 0; i < points.size(); ++i) {
        const auto& v = points[i];
        const int j = int(std::upper_bound(weights.begin(), weights.end(), v.weight) - weights.begin());
        double gain = 0;
        if (j == bins) gain = gains.back();
        else if (j > 0) gain = std::lerp(gains[j - 1], gains[j], (v.weight - weights[j - 1]) / (weights[j] - weights[j - 1]));
        auto& d = field[i];
        d.z = float(std::clamp(gain, 0., 1.) * v.z);
        // Beyond the neighbouring rows' support, keep the global fit at
        // this node. One poorly conditioned crossing says nothing about
        // the rest of the slice.
        if (!(std::abs(d.z) <= 1)) d.z = 0;
        if (!(std::hypot(d.x, d.y) < radius)) d.x = d.y = 0;
    }
    if (std::none_of(field.begin(), field.end(), [](const auto& d) { return d.x || d.y || d.z; })) return false;
    geo.pitch = pitch;
    geo.field = std::move(field);
    return true;
}
}  // namespace vc_tomography::motion
