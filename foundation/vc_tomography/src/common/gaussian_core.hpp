#pragma once
#include "common/projector_core.hpp"
#include "common/measurement_weight.hpp"
#include "vc_tomography/gaussians.hpp"

namespace vc_tomography::projection::kernel::gauss {

constexpr double sqrt_tau = 2.5066282746310005024;

template <class T> struct Vec {
    T x, y, z;
    HR_HD Vec operator+(Vec b) const { return {x + b.x, y + b.y, z + b.z}; }
    HR_HD Vec operator-(Vec b) const { return {x - b.x, y - b.y, z - b.z}; }
    HR_HD Vec operator*(T a) const { return {a * x, a * y, a * z}; }
    HR_HD T dot(Vec b) const { return x * b.x + y * b.y + z * b.z; }
    HR_HD T norm2() const { return dot(*this); }
    HR_HD Vec cross(Vec b) const { return {y*b.z-z*b.y, z*b.x-x*b.z, x*b.y-y*b.x}; }
};

using Vector = Vec<double>;
using Local = Vec<float>;
HR_HD Local local(Vector a) { return {float(a.x), float(a.y), float(a.z)}; }

HR_HD Vector vec(const double* a) { return {a[0], a[1], a[2]}; }

struct Component {
    Gaussian g;
    double inverse[6]; // triangular L^-1
    template <class T> HR_HD Vec<T> whiten(Vec<T> b) const {
        const auto* m = inverse;
        return {T(m[0])*b.x, T(m[1])*b.x + T(m[2])*b.y, T(m[3])*b.x + T(m[4])*b.y + T(m[5])*b.z};
    }
    HR_HD double radius(Vector axis) const {
        const auto* l = g.v + 4;
        const Vector t{l[0]*axis.x + l[1]*axis.y + l[3]*axis.z, l[2]*axis.y + l[4]*axis.z, l[5]*axis.z};
        return ::sqrt(t.norm2());
    }
};

// Work in each instantaneous detector's (column, row, depth) basis.
// The calibrated ray has coordinates (u*(1-k*t), v*(1-k*t), t).
// Bound the support in this frame before evaluating the actual distorted
// rays. The bounds are conservative even for a non-monotone detector map.
struct Frame {
    Vector u, v, t;
    double shift_lo, shift_hi, v_lo, v_hi;
};
struct Site { float u, v, speed; };
struct Prepare {
    Rays rays;
    Frame* frames;
    Site* sites;
    Vector spacing;
    HR_HD void operator()(std::size_t i) const { frames[i] = partial(i, 0, 1); }
    HR_HD Frame partial(std::size_t i, int lane, int stride) const {
        const Row& row = rays.rows[i];
        const auto a = vec(row.dx), b = vec(row.dy), c = vec(row.d);
        const double det = a.dot(b.cross(c));
        Frame f{};
        if (::fabs(det) > 1.e-12 * ::sqrt(a.norm2() * b.norm2() * c.norm2())) {
            f.u = b.cross(c) * (1 / det);
            f.v = c.cross(a) * (1 / det);
            f.t = a.cross(b) * (1 / det);
            for (int j = lane; j < rays.cols; j += stride) {
                // Polynomial distortion and the sub-column quadrature
                // indices are exactly those used by subray().
                for (int k = 0; k < rays.across; ++k) {
                    const double x = j + ((k + .5) / rays.across - .5);
                    const auto o = detector_offset(rays, row, ::fma(x, rays.step, row.col));
                    if (sites) {
                        const auto offset = a * o.u + b * o.v;
                        const auto dir = c - offset * rays.divergence;
                        const Vector step{dir.x*spacing.x, dir.y*spacing.y, dir.z*spacing.z};
                        sites[(i*rays.cols+j)*rays.across+k] = {
                            float(o.u-(row.col-rays.middle)), float(o.v-row.v), float(::sqrt(step.norm2()))};
                    }
                    const double shift = j - o.u / rays.step;
                    if (j == lane && k == 0) {
                        f.shift_lo = f.shift_hi = shift;
                        f.v_lo = f.v_hi = o.v;
                    }
                    f.shift_lo = ::fmin(f.shift_lo, shift);
                    f.shift_hi = ::fmax(f.shift_hi, shift);
                    f.v_lo = ::fmin(f.v_lo, o.v);
                    f.v_hi = ::fmax(f.v_hi, o.v);
                }
            }
        }
        return f;
    }
};

struct Range { int begin, end; };
HR_HD Range clipped(double lo, double hi, int n) {
    return {int(::fmax(0., ::fmin(double(n), ::floor(lo)))), int(::fmax(0., ::fmin(double(n), ::ceil(hi) + 1)))};
}

// Optional cache for repeated fits. Re-centre on the grid in double
// precision before converting to local float coordinates. Store the
// closest point to that centre and the direction per unit physical path.
struct LocalRay { Local p, d; };
struct Cache {
    Rays rays;
    Vector spacing, origin;
    LocalRay* lines;
    HR_HD void operator()(std::size_t j) const {
        const auto i = j / rays.across;
        const auto pixel = (i / rays.cols / rays.along) * rays.cols + i % rays.cols;
        const int sample = int(i / rays.cols % rays.along) * rays.across + int(j % rays.across);
        const Ray r = subray(rays, pixel, sample);
        const auto p = vec(r.p) - origin, d = vec(r.d);
        const Vector ds{d.x * spacing.x, d.y * spacing.y, d.z * spacing.z};
        lines[j] = {local(p - d * (p.dot(d) / d.norm2())), local(d * (1 / ::sqrt(ds.norm2())))};
    }
};

// Raw moments in the component's local coordinates. The extra term
// d d^T inv is the conditional covariance along a line. For a sample
// at a single voxel only the point contributes.
template<class T, class M, class S>
HR_HD void accumulate_moments(M& m, S s, Vec<T> h, Vec<T> d, T inv) {
    m.v[0] += s;
    m.v[1] += s * h.x; m.v[2] += s * h.y; m.v[3] += s * h.z;
    m.v[4] += s * (h.x*h.x + d.x*d.x*inv);
    m.v[5] += s * (h.y*h.x + d.y*d.x*inv);
    m.v[6] += s * (h.y*h.y + d.y*d.y*inv);
    m.v[7] += s * (h.z*h.x + d.z*d.x*inv);
    m.v[8] += s * (h.z*h.y + d.z*d.y*inv);
    m.v[9] += s * (h.z*h.z + d.z*d.z*inv);
}

// Closest point, direction and variance along a whitened ray. The closest
// point occurs at depth -along on the original (unnormalized) line.
template<class T> struct LineMoments {
    Vec<T> h, d;
    T inv, along, value;
};
template<class T>
HR_HD LineMoments<T> line_moments(const Component& c, Vec<T> offset, Vec<T> direction, T step2, double cutoff) {
    const auto w = c.whiten(offset), d = c.whiten(direction);
    const T inv = T(1) / d.norm2(), along = w.dot(d) * inv;
    const auto h = w - d * along;
    const T q = h.norm2();
    if (cutoff && q > T(cutoff * cutoff)) return {};
    T value;
    if constexpr (sizeof(T) == sizeof(float)) value = ::sqrtf(step2 * inv) * ::expf(-.5f * q);
    else value = ::sqrt(step2 * inv) * ::exp(-.5 * q);
    return {h, d, inv, along, value};
}

struct Projection {
    Rays rays;
    const Frame* frames;
    const Component* components;
    Vector spacing;
    double length, cutoff;
    std::size_t rows;
    Sum* sums;
    double unit;
    const double* error;
    Vector origin;
    const LocalRay* lines;
    const Site* sites;

    HR_HD Range span(const Component& c, std::size_t i, Vector center) const {
        const Range all{0, rays.cols};
        if (!cutoff) return all;
        const Frame& f = frames[i];
        if (f.t.norm2() == 0) return all;
        const double k = rays.divergence, den = 1 - k * f.t.dot(center);
        const double min_den = ::fabs(den) - cutoff * ::fabs(k) * c.radius(f.t);
        if (min_den <= 0) return all; // support intersects the source plane
        const double v = f.v.dot(center) / den;
        // The fractional displacement from v has numerator
        // (f.v + k*v*f.t) dot (L * offset), for |offset| <= cutoff.
        const double rv = cutoff * c.radius(f.v - f.t * (-k * v)) / min_den;
        if (v + rv < f.v_lo - 1.e-7 || v - rv > f.v_hi + 1.e-7) return {};
        const double u = f.u.dot(center) / den;
        const double ru = cutoff * c.radius(f.u - f.t * (-k * u)) / min_den;
        return clipped((u - ru) / rays.step + f.shift_lo, (u + ru) / rays.step + f.shift_hi, rays.cols);
    }

    // In whitened coordinates the closest point h is perpendicular to
    // unit direction n. Along the line the normalized density is N(h, nn^T).
    // Its first and second raw moments suffice for all nine shape/pose
    // derivatives. Apply L^-T to the accumulated moments once on the host.
    template <bool Gradient, class T>
    HR_HD void add(const Component& c, std::size_t pixel, Gaussian& m, Vec<T> offset,
                   Vec<T> direction, T step2) const {
        const auto line = line_moments(c, offset, direction, step2, cutoff);
        if (!line.value) return;
        const double b = length * line.value;
        if constexpr (!Gradient) {
            scatter(sums + pixel, c.g.v[0] * b / unit);
        } else {
            accumulate_moments(m, b * error[pixel], line.h, line.d, line.inv);
        }
    }

    // At the component's depth the ray through (u0,v0) hits its centre.
    // Moving (du,dv) on the distorted detector moves this point by
    // (1-k*t)*s and the direction by -k*s in whitened coordinates.
    template<bool Gradient>
    HR_HD bool footprint(const Component& c, std::size_t i, Range range, Gaussian& m, Sum* tile) const {
        const auto& f = frames[i];
        const auto& r = rays.rows[i];
        const auto center = vec(c.g.v+1) - vec(r.p);
        const double den = 1 - rays.divergence*f.t.dot(center);
        if (f.t.norm2() == 0 || ::fabs(den) < .01) return false;
        const double u = f.u.dot(center)/den, v = f.v.dot(center)/den;
        const float u0 = float(u-(r.col-rays.middle)), v0 = float(v-r.v);
        const auto dx = vec(r.dx), dy = vec(r.dy);
        const Local a = local(c.whiten(dx)), b = local(c.whiten(dy));
        const Local d0 = local(c.whiten(vec(r.d) - (dx*u + dy*v)*rays.divergence));
        const auto first = sites+i*rays.cols*rays.across;
        const auto offset = (i/rays.along)*rays.cols;
        struct { float v[10]; } moment{};
        const float limit = float(cutoff*cutoff);
        const double scale = length*c.g.v[0]/unit;
        for (int j = range.begin; j < range.end; ++j) {
            const auto pixel = offset+j;
            if constexpr (Gradient) if (!error[pixel]) continue;
            float sum = 0;
            for (int k = 0; k < rays.across; ++k) {
                const auto site = first[std::size_t(j)*rays.across+k];
                const auto s = a*(site.u-u0) + b*(site.v-v0);
                const auto d = d0 - s*float(rays.divergence);
                const float inv = 1.f / d.norm2();
                const auto h = (s - d*(s.dot(d)*inv))*float(den);
                const float q = h.norm2();
                if (q > limit) continue;
                const float value = site.speed*::sqrtf(inv)*::expf(-.5f*q);
                if constexpr (Gradient) accumulate_moments(moment, value*float(error[pixel]), h, d, inv);
                else sum += value;
            }
            if constexpr (!Gradient) if (sum) scatter(tile ? tile+j : sums+pixel,scale*sum);
        }
        if constexpr (Gradient)
            for (int k = 0; k < 10; ++k) m.v[k] += moment.v[k]*length;
        return true;
    }

    template <bool Gradient>
    HR_HD void row(const Component& c, std::size_t i, Gaussian& m, Sum* tile = nullptr) const {
        const Vector center = vec(c.g.v + 1);
        const auto range = span(c, i, center - vec(rays.rows[i].p));
        if (range.end <= range.begin) return;
        if (sites && footprint<Gradient>(c,i,range,m,tile)) return;
        const auto offset = (i / rays.along) * rays.cols;
        const int sample = int(i % rays.along) * rays.across;
        if (lines) {
            const auto relative = local(center - origin);
            const auto first = i * rays.cols;
            for (int j = range.begin; j < range.end; ++j) {
                const auto pixel = offset + j;
                if constexpr (Gradient) if (!error[pixel]) continue;
                for (int k = 0; k < rays.across; ++k) {
                    const auto r = lines[(first + j) * rays.across + k];
                    add<Gradient>(c, pixel, m, r.p - relative, r.d, 1.f);
                }
            }
        } else {
            for (int j = range.begin; j < range.end; ++j) {
                const auto pixel = offset + j;
                if constexpr (Gradient) if (!error[pixel]) continue;
                for (int k = 0; k < rays.across; ++k) {
                    const auto r = subray(rays, pixel, sample + k);
                    const Vector step{r.d[0]*spacing.x, r.d[1]*spacing.y, r.d[2]*spacing.z};
                    add<Gradient>(c, pixel, m, vec(r.p) - center, vec(r.d), step.norm2());
                }
            }
        }
    }
};

struct Forward {
    Projection p;
    HR_HD void operator()(std::size_t i) const {
        Gaussian unused;
        p.row<false>(p.components[i / p.rows], i % p.rows, unused);
    }
};
struct Residual {
    const Sum* sums;
    double unit;
    const float *target, *weight;
    double *error, *partial;
    std::size_t pixels, lanes;
    float* sampled = nullptr;  // in-place prediction -> cotangent for the voxel adjoint
    HR_HD void operator()(std::size_t i) const {
        double cost = 0;
        for (std::size_t j = i; j < pixels; j += lanes) {
            const double w = weight ? weight[j] : 1.;
            const double prediction = sampled ? sampled[j] : static_cast<long long>(sums[j]) * unit;
            const double r = w ? prediction - target[j] : 0.;
            const double wr = w * r;
            if (sampled) sampled[j] = float(wr);
            else error[j] = wr;
            cost += r * wr;
        }
        partial[i] = .5 * cost;
    }
};
// A detector difference contributes to the derivatives of both endpoints.
// Gather each pixel's two terms locally so the adjoint needs no atomics.
struct DifferenceResidual {
    Residual r;
    int cols, lag;
    HR_HD double edge(std::size_t j, double& cost) const {
        const double w = measurement_weight(r.weight, j, lag);
        if (!w) return 0.;
        const double a = static_cast<long long>(r.sums[j]) * r.unit - r.target[j];
        const double b = static_cast<long long>(r.sums[j+lag]) * r.unit - r.target[j+lag];
        const double wr = w * (a-b);
        cost += wr * (a-b);
        return wr;
    }
    HR_HD void operator()(std::size_t i) const {
        double cost = 0;
        for (std::size_t j = i; j < r.pixels; j += r.lanes) {
            const int col = int(j % cols);
            double unused = 0;
            const double right = col < cols-lag ? edge(j, cost) : 0.;
            const double left = col >= lag ? edge(j-lag, unused) : 0.;
            r.error[j] = right - left;
        }
        r.partial[i] = .5 * cost;
    }
};
struct Render {
    const Component* components;
    int nx, ny, nz;
    double unit, cutoff;
    Sum* sums;
    const float* derivative = nullptr;
    Gaussian* moments = nullptr;

    HR_HD void operator()(std::size_t i) const {
        if (moments) moments[i] = visit<true>(components[i]);
        else visit<false>(components[i]);
    }
    template<bool Gradient, bool PeakOnly = false>
    HR_HD Gaussian visit(const Component& c) const {
        Gaussian m{};
        const auto center = vec(c.g.v + 1);
        const double rx = cutoff * c.radius({1,0,0}), ry = cutoff * c.radius({0,1,0}), rz = cutoff * c.radius({0,0,1});
        const Range x = cutoff ? clipped(center.x - rx, center.x + rx, nx) : Range{0,nx};
        const Range y = cutoff ? clipped(center.y - ry, center.y + ry, ny) : Range{0,ny};
        const Range z = cutoff ? clipped(center.z - rz, center.z + rz, nz) : Range{0,nz};
        for (int k = z.begin; k < z.end; ++k)
            for (int j = y.begin; j < y.end; ++j)
                for (int l = x.begin; l < x.end; ++l) {
                    const auto delta = Vector{double(l),double(j),double(k)} - center;
                    const auto local = c.whiten(delta);
                    const double q = local.norm2();
                    if (cutoff && !(q <= cutoff*cutoff)) continue;
                    const auto at = (std::size_t(k)*ny+j)*nx+l;
                    const double value = ::exp(-.5*q);
                    if constexpr (PeakOnly) m.v[0] += value * derivative[at];
                    else if constexpr (Gradient)
                        accumulate_moments(m, value * derivative[at], local, Vector{}, 0.);
                    else
                        scatter(sums + at, c.g.v[0] * value / unit);
                }
        return m;
    }
};

// One separable pass. Both directions gather in increasing axis order,
// including at the truncated volume edges.
struct Stencil {
    std::size_t offset;
    int first, count;
};
struct LatticePass {
    const Stencil* rows;
    const float *weights, *input;
    float* output;
    std::size_t stride;
    int from, to;
    HR_HD void operator()(std::size_t i) const {
        const auto line = i / stride;
        const auto row = rows[line % to];
        const auto start = (line / to * from + row.first) * stride + i % stride;
        float y = 0;
        for (int j = 0; j < row.count; ++j)
            y += weights[row.offset+j] * input[start+j*stride];
        output[i] = y;
    }
};

#ifdef VC_TOMOGRAPHY_WITH_CUDA
namespace cuda {
void run(LatticePass, std::size_t);
void run(Prepare, std::size_t);
void run(Cache, std::size_t);
void run(Forward, std::size_t);
void run(Residual, std::size_t);
void run(DifferenceResidual, std::size_t);
void run(Render, std::size_t);
void moments(Projection, std::size_t count, int parts, Gaussian*);
}
#endif
}  // namespace vc_tomography::projection::kernel::gauss
