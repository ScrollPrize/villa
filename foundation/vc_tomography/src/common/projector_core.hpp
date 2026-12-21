#pragma once
#include <cstdint>
#include <vc_reader/native/sampling_math.hpp>
#include "common/projector_geometry.hpp"

namespace vc_tomography::projection::kernel {

using Sum = unsigned long long;
struct Differential {
    double value;
    Ray gradient;  // derivatives w.r.t. the intercept and direction in voxel indices
};

HR_HD bool clip(double intercept, double slope, int size, double& lo, double& hi) {
    if (slope == 0) return intercept > -1 && intercept < size;
    const double a = (-1 - intercept) / slope, b = (size - intercept) / slope;
    lo = ::fmax(lo, ::fmin(a, b));
    hi = ::fmin(hi, ::fmax(a, b));
    return lo <= hi;
}

HR_HD void scatter(Sum* address, double contribution) {
    const auto value = static_cast<Sum>(static_cast<long long>(::nearbyint(contribution)));
#if defined(__CUDA_ARCH__)
    atomicAdd(address, value);
#else
#if defined(_OPENMP)
#pragma omp atomic update
#endif
    *address += value;
#endif
}

// Joseph's method on a rectangular lattice. Traverse planes normal to the
// fastest index, with bilinear tent weights on the other two (zero exterior).
// Use the very same weights and physical path length for the transpose.
// Derivatives need just four additional moments of the two transverse slopes.
template <int M, bool Adjoint, bool Gradient, class Field>
HR_HD double planes(const Lattice& g, const Ray& r, Field volume, Sum* sums, double scale, Ray* gradient) {
    constexpr int A = (M + 1) % 3, B = (M + 2) % 3;
    const double inv = 1 / r.d[M], da = r.d[A] * inv, db = r.d[B] * inv;
    const double a0 = ::fma(-da, r.p[M], r.p[A]), b0 = ::fma(-db, r.p[M], r.p[B]);
    double lo = 0, hi = g.shape[M] - 1;
    if constexpr (Adjoint) {
        lo = g.first;
        hi = ::fmin(hi, double(g.last));
    }
    if (!clip(a0, da, g.shape[A], lo, hi) || !clip(b0, db, g.shape[B], lo, hi)) return 0;
    const int first = static_cast<int>(::ceil(lo)), last = static_cast<int>(::floor(hi));
    double norm2 = 0;
    for (int k = 0; k < 3; ++k) {
        const double x = g.spacing[k] * r.d[k];
        norm2 = ::fma(x, x, norm2);
    }
    const double ds = g.unit * ::sqrt(norm2) * ::fabs(inv);
    double value = 0, pa = 0, pb = 0, ta = 0, tb = 0;
    constexpr int axes[] = {0, 1};
    const auto sa = g.stride[A], sb = g.stride[B];
    for (int i = first; i <= last; ++i) {
        // Evaluating each coordinate afresh avoids accumulated step error
        // over paths that can be tens of thousands of samples long.
        const double a = ::fma(da, double(i), a0), b = ::fma(db, double(i), b0);
        const int ia = static_cast<int>(::floor(a)), ib = static_cast<int>(::floor(b));
        const double f[] = {a - ia, b - ib};
        // Form the 64-bit origin once per cell. An exterior lower corner
        // can wrap in unsigned arithmetic. Only index the array after
        // adding the offsets of a checked, in-bounds corner.
        const auto plane = i * g.stride[M];
        const auto cell = plane + std::size_t(ia) * sa + std::size_t(ib) * sb;
        double ga = 0, gb = 0;
        for (int corner = 0; corner < 4; ++corner) {
            const int u = ia + (corner & 1), v = ib + (corner >> 1);
            if (u < 0 || u >= g.shape[A] || v < 0 || v >= g.shape[B]) continue;
            const auto at = Adjoint ? plane + u * sa + v * sb :
                                      cell + ((corner & 1) ? sa : 0) + ((corner & 2) ? sb : 0);
            const double w = vcr::sampling::cornerWeight(corner, f, axes, 2);
            if constexpr (Adjoint) {
                if (w != 0) scatter(sums + at, (scale * ds) * w);
            } else {
                const double density = volume[at];
                value = ::fma(w, density, value);
                if constexpr (Gradient) {
                    ga = ::fma(vcr::sampling::cornerWeight(corner, f, axes, 2, 0), density, ga);
                    gb = ::fma(vcr::sampling::cornerWeight(corner, f, axes, 2, 1), density, gb);
                }
            }
        }
        if constexpr (Gradient) {
            const double t = (i - r.p[M]) * inv;
            pa += ga;
            pb += gb;
            ta = ::fma(t, ga, ta);
            tb = ::fma(t, gb, tb);
        }
    }
    value *= ds;
    if constexpr (Gradient) {
        gradient->p[A] = ds * pa;
        gradient->p[B] = ds * pb;
        gradient->p[M] = -ds * (da * pa + db * pb);
        gradient->d[A] = ds * ta;
        gradient->d[B] = ds * tb;
        gradient->d[M] = -ds * (da * ta + db * tb);
        for (int k = 0; k < 3; ++k)
            gradient->d[k] += value * (r.d[k] * g.spacing[k] * g.spacing[k] / norm2 - (k == M ? inv : 0));
    }
    return value;
}

HR_HD bool walks_x(const Ray& r) {
    return ::fabs(r.d[0]) >= ::fabs(r.d[1]) && ::fabs(r.d[0]) >= ::fabs(r.d[2]);
}

HR_HD Lattice transposed(Lattice g) {
    g.stride[0] = g.shape[1];
    g.stride[1] = 1;
    return g;
}

template <bool Adjoint, bool Gradient, class Field>
HR_HD double trace_block(const Lattice& g, const Ray& r, Field volume, Sum* sums, double scale, Ray* gradient) {
    if (walks_x(r)) return planes<0, Adjoint, Gradient>(g, r, volume, sums, scale, gradient);
    if (::fabs(r.d[1]) >= ::fabs(r.d[2])) return planes<1, Adjoint, Gradient>(g, r, volume, sums, scale, gradient);
    return planes<2, Adjoint, Gradient>(g, r, volume, sums, scale, gradient);
}

// Clip each disjoint slab independently. A tilted ray may cross more than
// one, in which case add the optical depths before computing transmission.
template <bool Adjoint, bool Gradient = false>
HR_HD double trace(const Lattice& g, const Ray& r, const float* volume, Sum* sums, double scale, Ray* gradient = nullptr) {
    if (!g.slab_offsets) return trace_block<Adjoint, Gradient>(g, r, volume, sums, scale, gradient);
    Lattice slab = g;
    slab.shape[2] = g.slab_depth;
    double value = 0;
    for (int i = 0, z = 0; z < g.shape[2]; ++i, z += g.slab_depth) {
        const auto offset = z * g.stride[2];
        Ray line = r;
        line.p[2] -= g.slab_offsets[i];
        Ray grad{};
        value += trace_block<Adjoint, Gradient>(slab, line, Adjoint ? nullptr : volume + offset,
                                                Adjoint ? sums + offset : nullptr, scale, &grad);
        if constexpr (Gradient) {
            for (int k = 0; k < 3; ++k) {
                gradient->p[k] += grad.p[k];
                gradient->d[k] += grad.d[k];
            }
        }
    }
    return value;
}

struct Forward {
    Lattice grid;
    Rays rays;
    const float* volume;
    float *integrals, *transmission;
    float* alternate = nullptr;  // optional transposed volume for coalesced reads
    std::size_t sample_stride = 0;  // zero for integrated predictions
    HR_HD double sample(std::size_t i, int j) const {
        const Ray r = subray(rays, i, j);
        const bool columns = alternate && walks_x(r);
        return trace<false>(columns ? transposed(grid) : grid, r, columns ? alternate : volume, nullptr, 0);
    }
    HR_HD void integrate(std::size_t i, const double* samples) const {
        const int n = rays.across * rays.along;
        if (sample_stride) {
            for (int j = 0; j < n; ++j)
                integrals[i + sample_stride * j] = static_cast<float>(samples ? samples[j] : sample(i, j));
            return;
        }
        double sum = 0, intensity = 0;
        for (int j = 0; j < n; ++j) {
            const double v = samples ? samples[j] : sample(i, j);
            sum += v;
            if (transmission) intensity += ::exp(-v);
        }
        if (integrals) integrals[i] = static_cast<float>(sum / n);
        if (transmission) transmission[i] = static_cast<float>(intensity / n);
    }
    HR_HD void operator()(std::size_t i) const { integrate(i, nullptr); }
};

// Contract the rank-one tensor at a voxel before Joseph interpolation.
// This preserves subray direction and avoids six full-sized coefficient grids.
struct NormalProjection {
    Lattice grid;
    Rays rays;
    const float* weights;
    const std::int8_t* normals;
    float* out;
    struct Field {
        const float* weights;
        const std::int8_t* normals;
        double d[3];
        HR_HD double operator[](std::size_t i) const {
            const float w = weights[i];
            if (w == 0) return 0;
            const auto* p = normals + 3 * i;
            const int n2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
            const double dot = d[0] * p[0] + d[1] * p[1] + d[2] * p[2];
            return n2 ? w * dot * dot / n2 : 0.;
        }
    };
    HR_HD double sample(std::size_t pixel, int index) const {
        const Ray r = subray(rays, pixel, index);
        Field field{weights, normals, {}};
        double n2 = 0;
        for (int k = 0; k < 3; ++k) {
            field.d[k] = r.d[k] * ::fabs(grid.spacing[k]);
            n2 += field.d[k] * field.d[k];
        }
        return trace_block<false, false>(grid, r, field, nullptr, 0, nullptr) / n2;
    }
    HR_HD void integrate(std::size_t i, const double* samples) const {
        const int n = rays.across * rays.along;
        double sum = 0;
        for (int j = 0; j < n; ++j) sum += samples ? samples[j] : sample(i, j);
        out[i] = float(sum / n);
    }
    HR_HD void operator()(std::size_t i) const { integrate(i, nullptr); }
};

struct Adjoint {
    Lattice grid;
    Rays rays;
    const float* input;
    Sum* sums;
    double unit;
    enum Pass { All, Columns, Rows } pass = All;
    std::size_t sample_stride = 0;
    std::size_t elements(std::size_t pixels) const {
        return sample_stride ? sample_stride * rays.across * rays.along : pixels;
    }
    HR_HD void operator()(std::size_t i) const {
        if (!sample_stride && input[i] == 0) return;
        const int n = rays.across * rays.along;
        const double average = sample_stride ? 0 : input[i] / (unit * n);
        for (int j = 0; j < n; ++j) {
            const double scale = sample_stride ? input[i + sample_stride * j] / unit : average;
            if (scale == 0) continue;
            const Ray r = subray(rays, i, j);
            if (pass == All || (pass == Columns) == walks_x(r)) trace<true>(grid, r, nullptr, sums, scale);
        }
    }
};

struct Differentiate {
    Lattice grid;
    const Ray* rays;
    const float* volume;
    Differential* output;
    HR_HD void operator()(std::size_t i) const {
        Differential d{};
        d.value = trace<false, true>(grid, rays[i], volume, nullptr, 0, &d.gradient);
        output[i] = d;
    }
};

}  // namespace vc_tomography::projection::kernel
