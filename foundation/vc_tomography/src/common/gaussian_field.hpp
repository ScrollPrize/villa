#pragma once

#include <cfloat>
#include "common/gaussian_core.hpp"
#include "vc_tomography/gaussian_field.hpp"

namespace vc_tomography::projection::kernel::gauss::field {

HR_HD bool finite(double a) { return a >= -DBL_MAX && a <= DBL_MAX; }
HR_HD void fail(int* flag) {
#if defined(__CUDA_ARCH__)
    atomicExch(flag, 1);
#else
#if defined(_OPENMP)
#pragma omp atomic write
#endif
    *flag = 1;
#endif
}

HR_HD Component component(const Gaussian& g) {
    const double* a = g.v + 4;
    const double x = 1 / a[0], y = 1 / a[2], z = 1 / a[5];
    const double b = -(a[1]*x)*y;
    return {g, {x, b, y, -(a[3]*x + a[4]*b)*z, -(a[4]*y)*z, z}};
}
HR_HD bool valid(const Gaussian& g) {
    if (!(g.v[4] > 0 && g.v[6] > 0 && g.v[9] > 0)) return false;
    for (double a : g.v) if (!finite(a)) return false;
    auto c = component(g);
    for (double a : c.inverse) if (!finite(a)) return false;
    return true;
}

struct FillMasks {
    std::uint8_t* masks;
    HR_HD void operator()(std::size_t i) const { masks[i] = GaussianAll; }
};

struct CheckMasks {
    const std::uint8_t* masks;
    int* error;
    HR_HD void operator()(std::size_t i) const {
        if (masks[i] > GaussianAll) fail(error);
    }
};

struct CopyTable {
    const Gaussian* values;
    const double* peaks;
    double* out;
    HR_HD void operator()(std::size_t i) const {
        for (int j = 0; j < 10; ++j)
            out[10*i+j] = peaks ? (j ? 0. : peaks[i]) : values[i].v[j];
    }
};

struct Seed {
    int n[3], coarse[3], pitch[3];  // XYZ
    double sigma[3];
    bool avg_z, positive;
    double threshold, scale;
    const float* x;
    double* peaks;
    int* keep;
    int* error;
    const int* index;
    Gaussian* out;

    HR_HD double centre(int axis, int k) const {
        return .5*((n[axis]-1)%pitch[axis]) + k*pitch[axis];
    }
    HR_HD void operator()(std::size_t i) const {
        const int b = int(i / coarse[0]);
        const double xyz[3]{centre(0, int(i % coarse[0])), centre(1, b % coarse[1]), centre(2, b / coarse[1])};
        if (out) {
            if (keep[i]) out[index[i]] = {{peaks[i], xyz[0], xyz[1], xyz[2], sigma[0], 0, sigma[1], 0, 0, sigma[2]}};
            return;
        }
        int lo[3], hi[3];
        for (int a = 0; a < 3; ++a) {
            const int width = a == 2 && !avg_z ? 1 : pitch[a];
            const double first = ::ceil(xyz[a] - .5 * width);
            lo[a] = int(::fmax(0., first));
            hi[a] = int(::fmin(double(n[a]), first + width));
        }
        double total = 0;
        for (int z = lo[2]; z < hi[2]; ++z)
            for (int y = lo[1]; y < hi[1]; ++y)
                for (int k = lo[0]; k < hi[0]; ++k)
                    total += x[(std::size_t(z)*n[1]+y)*n[0]+k];
        const double mean = total / (double(hi[0]-lo[0])*(hi[1]-lo[1])*(hi[2]-lo[2]));
        peaks[i] = scale * mean;
        if (!finite(peaks[i])) fail(error);
        keep[i] = (positive ? mean : ::fabs(mean)) > threshold;
    }
};

struct PeakBound {
    const Gaussian* g;
    std::size_t count, lanes;
    double* sums;
    double sample_cutoff = 0;
    HR_HD void operator()(std::size_t lane) const {
        double sum = 0;
        for (auto i = lane; i < count; i += lanes) sum += ::fabs(g[i].v[0]);
        sums[lane] = sum;
        if (sample_cutoff) {
            // Adjacent rows of a dense field tend to hit the same cache
            // lines. For widely spaced, broad supports, give adjacent X
            // columns of a single row to neighbouring CUDA lanes instead.
            const auto i = lane * (count-1) / lanes;
            const auto* a = g[i].v;
            const auto* b = g[i+1].v;
            const bool distant = ::fabs(a[1]-b[1]) > 3.5 || ::fabs(a[2]-b[2]) > 1 || ::fabs(a[3]-b[3]) > 1;
            sums[lanes+lane] = distant && a[4]*sample_cutoff >= 4 && a[9] >= .5;
        }
    }
};
struct SumLanes {
    double* sums;
    std::size_t lanes;
    bool votes = false;
    HR_HD void operator()(std::size_t) const {
        double sum = 0;
        for (std::size_t i = 0; i < lanes; ++i) sum += sums[i];
        sums[0] = sum;
        if (votes) {
            double n = 0;
            for (std::size_t i = 0; i < lanes; ++i) n += sums[lanes+i];
            sums[1] = n;
        }
    }
};

// Evaluate an optional robust point term and horizontal differences in a
// single pass. Count edges from the left only, gather both endpoints for
// the derivative. No masked pixel (possibly NaN) enters a residual.
struct DetectorTerms {
    static constexpr int capacity = 8;
    const float *prediction, *target, *weight;
    float* derivative;
    double* partial;
    std::size_t pixels, lanes;
    int cols;
    double line, offset, huber;
    int count = 0;
    int lag[capacity]{};
    double coefficient[capacity]{};
    int rows = 0;
    int row_lag[capacity]{};
    std::size_t step[capacity]{};
    bool vertical = false;

    HR_HD double penalty(double x, double scale, double& value) const {
        if (huber > 0 && ::fabs(x) > huber) {
            value += scale * huber * (::fabs(x) - .5*huber);
            return scale * (x < 0 ? -huber : huber);
        }
        const double slope = scale * x;
        value += .5 * slope * x;
        return slope;
    }
    HR_HD double residual(std::size_t j) const {
        return double(prediction[j]) - target[j];
    }
    HR_HD double edge(std::size_t k, double x, double w, double scale, double& cost) const {
        const double other = weight ? weight[k] : 1.;
        if (!other) return 0.;
        return penalty(x - residual(k), scale * (other < w ? other : w), cost);
    }
    template<bool Vertical>
    HR_HD double sum(std::size_t first, std::size_t stride) const {
        double value = 0;
        // Carry the column across a grid-stride loop without a 64-bit
        // remainder at every pixel. Both summands are below INT_MAX.
        const auto width = unsigned(cols);
        const auto advance = count ? unsigned(stride % width) : 0u;
        unsigned column = count ? unsigned(first % width) : 0u;
        const unsigned row_step = Vertical ? unsigned((stride / width) % rows) : 0u;
        unsigned row = Vertical ? unsigned((first / width) % rows) : 0u;
        for (std::size_t j = first; j < pixels; j += stride) {
            const double w = weight ? weight[j] : 1.;
            double slope = 0;
            if (w) {
                const double x = residual(j);
                if (line) slope = penalty(x + offset, line*w, value);
                const int col = int(column);
                for (int t = 0; t < count; ++t) {
                    const int d = lag[t];
                    if constexpr (Vertical) {
                        const int r = row_lag[t];
                        // The unsigned range checks reject a negative column as
                        // well as one past the right edge for either sign of d.
                        if (row < unsigned(rows-r) && column + unsigned(d) < width)
                            slope += edge(j+step[t], x, w, coefficient[t], value);
                        if (derivative && row >= unsigned(r) && column - unsigned(d) < width) {
                            double unused = 0;
                            slope += edge(j-step[t], x, w, coefficient[t], unused);
                        }
                    } else {
                        if (col < cols-d) slope += edge(j+d, x, w, coefficient[t], value);
                        if (derivative && col >= d) {
                            double unused = 0;
                            slope += edge(j-d, x, w, coefficient[t], unused);
                        }
                    }
                }
            }
            if (derivative) derivative[j] = float(slope);
            column += advance;
            if constexpr (Vertical) {
                row += row_step + unsigned(column >= width);
                if (row >= unsigned(rows)) row -= unsigned(rows);
            }
            if (column >= width) column -= width;
        }
        return value;
    }
    void operator()(std::size_t i) const { partial[i] = vertical ? sum<true>(i, lanes) : sum<false>(i, lanes); }
};

struct RenderScatter {
    HR_HD void operator()(Sum* out, double peak, double value, double unit) const {
        scatter(out, peak*value / unit);
    }
};

// Grid seeds have the same shape and the same fractional centre. Build
// their spherical support once in ZYX order. Off-grid components and XY
// boundary cases fall through to the general ellipsoid evaluator.
struct Tap {
    std::ptrdiff_t offset;
    double value;
};
struct Footprint {
    int rx = 0, ry = 0, rz = 0;
    Gaussian origin{};
    const int* index = nullptr;
    const Tap* taps = nullptr;
    const Vector* local = nullptr;

    HR_HD int plane() const { return (2*rx+1)*(2*ry+1); }
    HR_HD bool matches(const Gaussian& g, const Render& r) const {
        if (!taps) return false;
        const auto p = vec(g.v+1) - vec(origin.v+1);
        if (!(p.x >= rx && p.x < r.nx-rx && p.y >= ry && p.y < r.ny-ry && p.z >= 0 && p.z < r.nz &&
              p.x == ::floor(p.x) && p.y == ::floor(p.y) && p.z == ::floor(p.z))) return false;
        for (int k = 4; k < 10; ++k)
            if (g.v[k] != origin.v[k]) return false;
        return true;
    }

    template<bool Gradient, bool PeakOnly = false, class Scatter = RenderScatter>
    HR_HD Gaussian visit(const Render& r, const Gaussian& g, Scatter deposit = {}) const {

        const auto p = vec(g.v+1) - vec(origin.v+1);
        const auto centre = (std::ptrdiff_t(p.z)*r.ny+int(p.y))*r.nx+int(p.x);
        const int z = int(p.z);
        const int first = z < rz ? rz-z : 0;
        const int end = r.nz-z <= rz ? r.nz-z+rz : 2*rz+1;
        const int stop = index[end * plane()];
        Gaussian m{};
        for (int k = index[first * plane()]; k < stop; ++k) {
            const auto at = centre + taps[k].offset;
            const double v = taps[k].value;
            if constexpr (!Gradient) deposit(r.sums + at, g.v[0], v, r.unit);
            else if constexpr (PeakOnly) m.v[0] += v * r.derivative[at];
            else accumulate_moments(m, v * r.derivative[at], local[k], Vector{}, 0.);
        }
        return m;
    }
};

struct BuildFootprint {
    Footprint f;
    int nx, ny;
    double cutoff;
    int* keep;
    Tap* taps;
    Vector* local;
    HR_HD void operator()(std::size_t i) const {
        const int x = int(i) % (2*f.rx+1) - f.rx;
        const int y = (int(i) / (2*f.rx+1)) % (2*f.ry+1) - f.ry;
        const int z = int(i) / f.plane() - f.rz;
        const auto delta = Vector{double(x),double(y),double(z)} - vec(f.origin.v + 1);
        const auto l = component(f.origin).whiten(delta);
        const double q = l.norm2();
        if (!taps) keep[i] = q <= cutoff*cutoff;
        else if (keep[i]) {
            const int k = f.index[i];
            taps[k] = {(std::ptrdiff_t(z)*ny+y)*nx+x, ::exp(-.5*q)};
            local[k] = l;
        }
    }
};

// Keep regular and freely moving components in separate launch ranges.
// Scanning the flags makes both ranges stable in input order.
struct ClassifySupport {
    const Gaussian* g;
    Render render;
    Footprint footprint;
    int* shared;
    HR_HD void operator()(std::size_t i) const { shared[i] = footprint.matches(g[i], render); }
};
struct Partition {
    const int* shared;
    const int* offsets;
    int nshared;
    int* order;
    HR_HD void operator()(std::size_t i) const {
        const int offset = offsets[i];
        order[shared[i] ? offset : nshared + int(i) - offset] = int(i);
    }
};

// A column of an arbitrary lower-triangular ellipsoid is a 1D Gaussian.
// In voxel Z, w advances by L^-1_zz each sample, so the ratio of successive
// values is itself a geometric sequence. Re-anchor each short run in double
// precision, and use the original ellipsoid test at the support boundary.
template<bool Gradient, bool PeakOnly, unsigned Lanes = 1, class Scatter = RenderScatter>
HR_HD Gaussian columns(const Render& r, const Component& c, unsigned lane = 0, Scatter deposit = {}) {
    static_assert(!Gradient || Lanes == 1);
    // Keep the CUDA scatter contraction order independent of the deposit.
#if defined(__CUDA_ARCH__)
    constexpr bool contract = !Gradient;
#else
    constexpr bool contract = false;
#endif
    const auto center = vec(c.g.v+1);
    const double h = c.inverse[5], limit = r.cutoff*r.cutoff;
    // Keep the exponent range and the number of products per run bounded.
    // A single sample or a very narrow peak cannot amortize the setup.
    if (!r.cutoff || r.cutoff > 8 || h > 2 || r.nz == 1)
        return lane ? Gaussian{} : r.visit<Gradient, PeakOnly>(c);
    const double decay = ::exp(-h*h);
    const double rx = r.cutoff*c.g.v[4];
    const auto xs = clipped(center.x-rx, center.x+rx, r.nx);
    const std::size_t plane = std::size_t(r.nx)*r.ny;
    Gaussian m{};
    for (unsigned ix = xs.begin + lane; ix < unsigned(xs.end); ix += Lanes) {
        const int x = int(ix);
        const double dx = x-center.x, u = c.inverse[0]*dx;
        if (u*u > limit) continue;
        const double y0 = center.y + c.g.v[5]*u;
        const double ry = c.g.v[6]*::sqrt(::fmax(0., limit-u*u));
        const auto ys = clipped(y0-ry, y0+ry, r.ny);
        for (int y = ys.begin; y < ys.end; ++y) {
            const double dy = y-center.y;
            const double v = contract ? ::fma(c.inverse[2], dy, c.inverse[1]*dx)
                                      : c.inverse[1]*dx + c.inverse[2]*dy;
            const double q = u*u + v*v;
            if (q > limit) continue;
            const double z0 = contract ? ::fma(c.inverse[3], dx, c.inverse[4]*dy)
                                       : c.inverse[3]*dx + c.inverse[4]*dy;
            const double zc = center.z - c.g.v[9]*z0;
            const double rz = c.g.v[9]*::sqrt(::fmax(0., limit-q));
            const auto zs = clipped(zc-rz, zc+rz, r.nz);
            double a = 0, b = 0, d = 0;
            for (int first = zs.begin; first < zs.end;) {
                const int last = first + (zs.end-first > 16 ? 16 : zs.end-first);
                const double w0 = z0+h*(first-center.z);
                double value = ::exp(-.5*(q + w0*w0)), ratio = ::exp(-h*(w0 + .5*h));
                for (int z = first; z < last; ++z) {
                    const double w = z0+h*(z-center.z);
                    if (q + w*w <= limit) {
                        const auto at = plane*z + std::size_t(y)*r.nx + x;
                        if constexpr (Gradient) {
                            const double weighted = value*r.derivative[at];
                            a += weighted;
                            if constexpr (!PeakOnly) {
                                b += weighted*w;
                                d += weighted*w*w;
                            }
                        } else deposit(r.sums + at, c.g.v[0], value, r.unit);
                    }
                    value *= ratio;
                    ratio *= decay;
                }
                first = last;
            }
            if constexpr (Gradient) {
                m.v[0] += a;
                if constexpr (!PeakOnly) {
                    m.v[1] += a*u; m.v[2] += a*v; m.v[3] += b;
                    m.v[4] += a*u*u; m.v[5] += a*v*u; m.v[6] += a*v*v;
                    m.v[7] += b*u; m.v[8] += b*v; m.v[9] += d;
                }
            }
        }
    }
    return m;
}

template<bool Cached>
struct Support {
    Render render;
    const Gaussian* g;
    Footprint footprint;
    const int* order;
    bool parallel_columns = false;
    const std::uint8_t* frozen_masks = nullptr;

    HR_HD bool selected(std::size_t i) const { return !frozen_masks || frozen_masks[i] == 0; }

    template<bool Gradient, bool PeakOnly = false, class Scatter = RenderScatter>
    HR_HD Gaussian apply(std::size_t i, Scatter deposit = {}) const {
        if constexpr (Cached) return footprint.visit<Gradient, PeakOnly>(render, g[i], deposit);
        else return columns<Gradient, PeakOnly>(render, component(g[i]), 0, deposit);
    }
    template<class Scatter = RenderScatter>
    HR_HD void operator()(std::size_t index, Scatter deposit = {}) const {
        const auto i = order ? std::size_t(order[index]) : index;
        if (selected(i)) apply<false>(i, deposit);
    }
};

HR_HD unsigned group(int j) {
    return j == 0 ? GaussianAmplitude : (j < 4 ? GaussianPosition : GaussianCovariance);
}

// VJP of the local coordinates. The raw first moments are multiplied by
// peak * L^-T. Apply the same matrix to the symmetric second moments
// and keep the lower triangle, the six independent parameters of L.
HR_HD Gaussian physical(const Component& c, const Gaussian& m) {
    const auto* v = m.v;
    const double a = c.g.v[0];
    const auto* b = c.inverse;
    const Vector x{a*b[0], a*b[1], a*b[3]}, y{0, a*b[2], a*b[4]};
    const double z = a*b[5];
    const auto d = vec(v + 1);
    const Vector u{v[4], v[5], v[7]}, w{v[5], v[6], v[8]};
    return {{v[0], x.dot(d), y.dot(d), z*d.z, x.dot(u), y.dot(u), y.dot(w), z*v[7], z*v[8], z*v[9]}};
}

template<bool Cached>
struct Gradient {
    Support<Cached> support;
    const std::uint8_t* masks;
    unsigned groups;
    Gaussian* result;
    double* peaks;

    HR_HD void operator()(std::size_t index) const {
        const auto i = support.order ? std::size_t(support.order[index]) : index;
        const auto bits = masks[i] & groups;
        if (peaks) {
            peaks[i] = bits ? support.template apply<true, true>(i).v[0] : 0.;
            return;
        }
        Gaussian gradient{};
        if (bits) {
            if (bits == GaussianAmplitude) gradient.v[0] = support.template apply<true, true>(i).v[0];
            else gradient = physical(component(support.g[i]), support.template apply<true>(i));
            for (int k = 0; k < 10; ++k)
                if (!(bits & group(k))) gradient.v[k] = 0;
        }
        result[i] = gradient;
    }
};

struct GradientTable {
    const Gaussian* full;
    const double* peaks;
    HR_HD double at(std::size_t i, int j) const {
        return peaks ? (j ? 0. : peaks[i]) : full[i].v[j];
    }
};

struct CompareGradients {
    const Gaussian* g;
    GradientTable current, reference;
    bool positive;
    double min_diagonal;
    std::size_t count, lanes;
    GaussianGradientComparison* out;

    HR_HD void operator()(std::size_t lane) const {
        GaussianGradientComparison values[3]{};
        for (auto i = lane; i < count; i += lanes) {
            for (int j = 0; j < 10; ++j) {
                double x = current.at(i, j);
                const double y = reference.at(i, j);
                if (x > 0 && ((j == 0 && positive && g[i].v[0] <= 0) ||
                    ((j == 4 || j == 6 || j == 9) && g[i].v[j] <= min_diagonal))) x = 0;
                auto& v = values[j == 0 ? 0 : (j < 4 ? 1 : 2)];
                v.dot += x*y;
                v.squared += x*x;
                v.reference_squared += y*y;
                v.max_abs = ::fmax(v.max_abs, ::fabs(x));
            }
        }
        for (int j = 0; j < 3; ++j) out[3*lane+j] = values[j];
    }
};

struct SumComparisons {
    GaussianGradientComparison* values;
    std::size_t lanes;
    HR_HD void operator()(std::size_t j) const {
        GaussianGradientComparison sum{};
        for (std::size_t i = j; i < 3*lanes; i += 3) {
            const auto& v = values[i];
            sum.dot += v.dot;
            sum.squared += v.squared;
            sum.reference_squared += v.reference_squared;
            sum.max_abs = ::fmax(sum.max_abs, v.max_abs);
        }
        values[j] = sum;
    }
};

struct Moment {
    double first = 0, second = 0;
    unsigned age = 0;
};

struct Update {
    Gaussian* g;
    const std::uint8_t* masks;
    unsigned groups;
    const Gaussian* grad;
    const double* peaks;
    Moment* moments[10];
    Gaussian rates;
    double beta1, beta2, eps, min_diagonal;
    bool positive, commit;
    int* error;

    HR_HD void operator()(std::size_t i) const {
        const unsigned active = groups & masks[i];
        if (!active) return;
        Gaussian a = g[i];
        for (int k = 0; k < 10; ++k) {
            if (!rates.v[k] || !(active & group(k))) continue;
            double d = peaks ? peaks[i] : grad[i].v[k];
            if (moments[k]) {
                Moment m = moments[k][i];
                ++m.age;
                m.first = beta1*m.first + (1-beta1)*d;
                m.second = beta2*m.second + (1-beta2)*d*d;
                const double mean = m.first / (1-::pow(beta1, double(m.age)));
                const double second = m.second / (1-::pow(beta2, double(m.age)));
                d = mean / (::sqrt(second) + eps);
                if (!finite(second) || !m.age) fail(error);
                if (commit) moments[k][i] = m;
            }
            double next = a.v[k] - rates.v[k]*d;
            if (!finite(next)) fail(error);
            if (positive && !k) next = ::fmax(0., next);
            if (k == 4 || k == 6 || k == 9) next = ::fmax(min_diagonal, next);
            a.v[k] = next;
        }
        if (!commit) {
            if (!valid(a)) fail(error);
        } else g[i] = a;
    }
};

}  // namespace vc_tomography::projection::kernel::gauss::field
