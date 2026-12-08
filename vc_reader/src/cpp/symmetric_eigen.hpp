#pragma once
#include <cmath>
#include <cstddef>
#include <type_traits>

#ifdef __CUDACC__
#define VCR_EIGEN_HD __host__ __device__
#else
#define VCR_EIGEN_HD
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(VCR_NO_AVX2)
#include <immintrin.h>
#if defined(__AVX2__)
#define VCR_EIGEN_HAVE_AVX2 1
#define VCR_EIGEN_AVX2_STATIC 1
#define VCR_EIGEN_AVX2_ATTR
#define VCR_EIGEN_AVX2_HELPER inline
#elif defined(__GNUC__) || defined(__clang__)
#define VCR_EIGEN_HAVE_AVX2 1
#define VCR_EIGEN_AVX2_RUNTIME 1
#define VCR_EIGEN_AVX2_ATTR __attribute__((noinline, target("avx2")))
#define VCR_EIGEN_AVX2_HELPER __attribute__((always_inline, target("avx2"))) inline
#endif
#endif
#endif

namespace vcr::math {

namespace detail {

template<class T> VCR_EIGEN_HD inline void symmetric_eigen_jacobi(T* a, int d, T* values, T* vectors) {
    for (int i = 0; i < d * d; ++i) vectors[i] = i % (d + 1) == 0 ? T(1) : T(0);
    for (int sweep = 0; sweep < 32; ++sweep) {
        T off = 0, total = 0;
        for (int i = 0; i < d; ++i) for (int j = 0; j < d; ++j) {
            total += a[i * d + j] * a[i * d + j];
            if (i != j) off += a[i * d + j] * a[i * d + j];
        }
        if (off <= (sizeof(T) == 4 ? T(1e-12) : T(1e-30)) * total || off == 0) break;
        for (int p = 0; p < d - 1; ++p) for (int q = p + 1; q < d; ++q) {
            const T apq = a[p * d + q];
            if (apq == 0) continue;
            const T theta = (a[q * d + q] - a[p * d + p]) / (T(2) * apq);
            const T tt = (theta >= 0 ? T(1) : T(-1)) / (std::fabs(theta) + std::sqrt(theta * theta + T(1)));
            const T c = T(1) / std::sqrt(tt * tt + T(1)), s = tt * c;
            for (int k = 0; k < d; ++k) {
                const T akp = a[k * d + p], akq = a[k * d + q];
                a[k * d + p] = c * akp - s * akq; a[k * d + q] = s * akp + c * akq;
            }
            for (int k = 0; k < d; ++k) {
                const T apk = a[p * d + k], aqk = a[q * d + k];
                a[p * d + k] = c * apk - s * aqk; a[q * d + k] = s * apk + c * aqk;
            }
            for (int k = 0; k < d; ++k) {
                const T vkp = vectors[k * d + p], vkq = vectors[k * d + q];
                vectors[k * d + p] = c * vkp - s * vkq; vectors[k * d + q] = s * vkp + c * vkq;
            }
        }
    }
    for (int i = 0; i < d; ++i) values[i] = a[i * d + i];
    for (int i = 0; i < d; ++i) for (int j = i + 1; j < d; ++j) if (values[j] < values[i]) {
        const T v = values[i]; values[i] = values[j]; values[j] = v;
        for (int k = 0; k < d; ++k) {
            const T x = vectors[k * d + i]; vectors[k * d + i] = vectors[k * d + j]; vectors[k * d + j] = x;
        }
    }
    for (int j = 0; j < d; ++j) {
        int largest = 0;
        for (int k = 1; k < d; ++k) if (std::fabs(vectors[k * d + j]) > std::fabs(vectors[largest * d + j])) largest = k;
        if (vectors[largest * d + j] < 0) for (int k = 0; k < d; ++k) vectors[k * d + j] = -vectors[k * d + j];
    }
}

// Compute cos(acos(r)/3) and sin(acos(r)/3) for r in [-1, 1] without libm trig.
// Uses a degree-7 Chebyshev polynomial for d(t)/t where d = 1 - cos((2/3)*asin(sqrt(t))),
// t = (1 - |r|)/2 in [0, 0.5], refined by one Newton step on d*(9 - 12*d + 4*d^2) = 2*t.
// Max absolute error <= 2.3e-16 across [-1, 1]; max relative error on sin <= 5e-16.
VCR_EIGEN_HD inline void cubic_cos_sin(double r, double& c_phi, double& s_phi) {
    const double ar = r < 0.0 ? -r : r;
    const double t = 0.5 * (1.0 - ar);
    double poly = 5.93939735299500240e-02;
    poly = poly * t - 4.93341598303232154e-02;
    poly = poly * t + 4.04881038111569030e-02;
    poly = poly * t + 7.87322591836402824e-03;
    poly = poly * t + 2.26782161892952125e-02;
    poly = poly * t + 3.40763753738575273e-02;
    poly = poly * t + 6.58451908128270536e-02;
    poly = poly * t + 2.22222216070552647e-01;
    const double d0 = t * poly;
    const double f0 = d0 * (9.0 + d0 * (-12.0 + 4.0 * d0)) - 2.0 * t;
    const double df0 = 9.0 + d0 * (-24.0 + 12.0 * d0);
    double d = d0 - f0 / df0;
    if (d < 0.0) d = 0.0;
    const double c0 = 1.0 - d;
    const double s0 = std::sqrt(d * (2.0 - d));
    if (r >= 0.0) {
        c_phi = c0;
        s_phi = s0;
    } else {
        constexpr double kHalfSqrt3 = 0.86602540378443864676372317075294;
        c_phi = 0.5 * c0 + kHalfSqrt3 * s0;
        s_phi = kHalfSqrt3 * c0 - 0.5 * s0;
    }
}

VCR_EIGEN_HD inline void eigen_2x2_unit(double m00, double m01, double m11,
                                        double& e0, double& e1, double& c0, double& s0) {
    const double tr = 0.5 * (m00 + m11);
    const double half_diff = 0.5 * (m00 - m11);
    const double rad = std::sqrt(half_diff * half_diff + m01 * m01);
    e0 = tr - rad;
    e1 = tr + rad;
    if (m01 == 0.0) {
        if (m00 <= m11) { c0 = 1.0; s0 = 0.0; }
        else { c0 = 0.0; s0 = 1.0; }
        return;
    }
    // Unit eigenvector for the larger eigenvalue e1 (cancellation-free), then
    // rotate 90 degrees to obtain the eigenvector (c0, s0) for e0.
    double vx, vy;
    if (half_diff >= 0.0) {
        vx = half_diff + rad;
        vy = m01;
    } else {
        vx = m01;
        vy = rad - half_diff;
    }
    const double inv = 1.0 / std::sqrt(vx * vx + vy * vy);
    const double v1x = vx * inv, v1y = vy * inv;
    c0 = -v1y;
    s0 = v1x;
}

VCR_EIGEN_HD inline void orthonormal_complement(double vx, double vy, double vz,
                                                double& ux, double& uy, double& uz,
                                                double& wx, double& wy, double& wz) {
    if (std::fabs(vx) > std::fabs(vy)) {
        const double inv = 1.0 / std::sqrt(vx * vx + vz * vz);
        ux = -vz * inv; uy = 0.0; uz = vx * inv;
    } else {
        const double inv = 1.0 / std::sqrt(vy * vy + vz * vz);
        ux = 0.0; uy = vz * inv; uz = -vy * inv;
    }
    wx = vy * uz - vz * uy;
    wy = vz * ux - vx * uz;
    wz = vx * uy - vy * ux;
}

VCR_EIGEN_HD inline void isolated_eigenvector(double c00, double c01, double c02,
                                              double c11, double c12, double c22,
                                              double mu, double& vx, double& vy, double& vz) {
    const double r00 = c00 - mu, r11 = c11 - mu, r22 = c22 - mu;
    const double k0x = c01 * c12 - c02 * r11;
    const double k0y = c02 * c01 - r00 * c12;
    const double k0z = r00 * r11 - c01 * c01;
    const double n0 = k0x * k0x + k0y * k0y + k0z * k0z;

    const double k1x = c01 * r22 - c02 * c12;
    const double k1y = c02 * c02 - r00 * r22;
    const double k1z = r00 * c12 - c01 * c02;
    const double n1 = k1x * k1x + k1y * k1y + k1z * k1z;

    const double k2x = r11 * r22 - c12 * c12;
    const double k2y = c12 * c02 - c01 * r22;
    const double k2z = c01 * c12 - r11 * c02;
    const double n2 = k2x * k2x + k2y * k2y + k2z * k2z;

    double bx = k0x, by = k0y, bz = k0z, bn = n0;
    if (n1 > bn) { bx = k1x; by = k1y; bz = k1z; bn = n1; }
    if (n2 > bn) { bx = k2x; by = k2y; bz = k2z; bn = n2; }
    const double inv = 1.0 / std::sqrt(bn);
    vx = bx * inv; vy = by * inv; vz = bz * inv;
}

VCR_EIGEN_HD inline void sort_diagonal_3x3(double d0, double d1, double d2,
                                           double* values, double* vectors) {
    int idx[3] = {0, 1, 2};
    double val[3] = {d0, d1, d2};
    if (val[1] < val[0]) { const double tv = val[0]; val[0] = val[1]; val[1] = tv; const int ti = idx[0]; idx[0] = idx[1]; idx[1] = ti; }
    if (val[2] < val[1]) { const double tv = val[1]; val[1] = val[2]; val[2] = tv; const int ti = idx[1]; idx[1] = idx[2]; idx[2] = ti; }
    if (val[1] < val[0]) { const double tv = val[0]; val[0] = val[1]; val[1] = tv; const int ti = idx[0]; idx[0] = idx[1]; idx[1] = ti; }
    values[0] = val[0]; values[1] = val[1]; values[2] = val[2];
    if (vectors) {
        for (int i = 0; i < 9; ++i) vectors[i] = 0.0;
        vectors[idx[0] * 3 + 0] = 1.0;
        vectors[idx[1] * 3 + 1] = 1.0;
        vectors[idx[2] * 3 + 2] = 1.0;
    }
}

VCR_EIGEN_HD inline void swap_eigen_pair(double ev[3], double col[3][3], int i, int j) {
    const double tv = ev[i]; ev[i] = ev[j]; ev[j] = tv;
    for (int k = 0; k < 3; ++k) {
        const double tx = col[i][k]; col[i][k] = col[j][k]; col[j][k] = tx;
    }
}

// Closed-form 3x3 symmetric eigendecomposition in double precision.
// Uses trace-shifted Cardano eigenvalues + Eberly orthogonal-complement reduction
// on the most-isolated extreme eigenpair, guaranteeing orthonormal eigenvectors
// and ~1e-15 accuracy even for repeated or near-degenerate eigenvalues.
VCR_EIGEN_HD inline bool symmetric_eigen_3x3_double(double a00, double a01, double a02,
                                                    double a11, double a12, double a22,
                                                    double* values, double* vectors) {
    double scale = std::fabs(a00);
    const double f01 = std::fabs(a01), f02 = std::fabs(a02);
    const double f11 = std::fabs(a11), f12 = std::fabs(a12), f22 = std::fabs(a22);
    if (f01 > scale) scale = f01;
    if (f02 > scale) scale = f02;
    if (f11 > scale) scale = f11;
    if (f12 > scale) scale = f12;
    if (f22 > scale) scale = f22;
    if (!std::isfinite(scale)) return false;
    if (scale == 0.0) {
        if (std::isnan(a01 + a02 + a11 + a12 + a22)) return false;
        values[0] = values[1] = values[2] = 0.0;
        if (vectors) {
            vectors[0] = 1.0; vectors[1] = 0.0; vectors[2] = 0.0;
            vectors[3] = 0.0; vectors[4] = 1.0; vectors[5] = 0.0;
            vectors[6] = 0.0; vectors[7] = 0.0; vectors[8] = 1.0;
        }
        return true;
    }

    const double inv_s = 1.0 / scale;
    const double s00 = a00 * inv_s, s01 = a01 * inv_s, s02 = a02 * inv_s;
    const double s11 = a11 * inv_s, s12 = a12 * inv_s, s22 = a22 * inv_s;
    const double off = s01 * s01 + s02 * s02 + s12 * s12;
    if (off <= 1e-30) {
        if (std::isnan(a00 + a11 + a22)) return false;
        sort_diagonal_3x3(a00, a11, a22, values, vectors);
        return true;
    }

    const double q = (s00 + s11 + s22) * (1.0 / 3.0);
    const double b00 = s00 - q, b11 = s11 - q, b22 = s22 - q;
    const double p2 = b00 * b00 + b11 * b11 + b22 * b22 + 2.0 * off;
    const double p = std::sqrt(p2 * (1.0 / 6.0));
    if (!(p > 1e-15)) {
        if (std::isnan(p)) return false;
        sort_diagonal_3x3(a00, a11, a22, values, vectors);
        return true;
    }

    const double inv_p = 1.0 / p;
    const double c00 = b00 * inv_p, c01 = s01 * inv_p, c02 = s02 * inv_p;
    const double c11 = b11 * inv_p, c12 = s12 * inv_p, c22 = b22 * inv_p;
    const double half_det = 0.5 * (
        c00 * (c11 * c22 - c12 * c12) -
        c01 * (c01 * c22 - c12 * c02) +
        c02 * (c01 * c12 - c11 * c02));
    const double r = half_det < -1.0 ? -1.0 : (half_det > 1.0 ? 1.0 : half_det);

    double c_phi, s_phi;
    cubic_cos_sin(r, c_phi, s_phi);
    constexpr double kSqrt3 = 1.7320508075688772935274463415059;
    const double mu2 = 2.0 * c_phi;
    const double mu0 = -c_phi - kSqrt3 * s_phi;

    // Fast path for eigenvalues-only when well away from double roots.
    if (!vectors && std::fabs(r) <= 0.999999) {
        double mu1 = -mu0 - mu2;
        if (mu1 < mu0) mu1 = mu0;
        if (mu1 > mu2) mu1 = mu2;
        values[0] = (q + p * mu0) * scale;
        values[1] = (q + p * mu1) * scale;
        values[2] = (q + p * mu2) * scale;
        return true;
    }

    // Most-isolated extreme eigenvalue has gap >= sqrt(3) in normalized matrix C.
    const bool far_is_max = r >= 0.0;
    const double mu_far = far_is_max ? mu2 : mu0;
    double vfx, vfy, vfz;
    isolated_eigenvector(c00, c01, c02, c11, c12, c22, mu_far, vfx, vfy, vfz);

    double ux, uy, uz, wx, wy, wz;
    orthonormal_complement(vfx, vfy, vfz, ux, uy, uz, wx, wy, wz);

    // Project normalized original matrix S onto v_far and {u, w}.
    const double svx = s00 * vfx + s01 * vfy + s02 * vfz;
    const double svy = s01 * vfx + s11 * vfy + s12 * vfz;
    const double svz = s02 * vfx + s12 * vfy + s22 * vfz;
    const double l_far = vfx * svx + vfy * svy + vfz * svz;

    const double sux = s00 * ux + s01 * uy + s02 * uz;
    const double suy = s01 * ux + s11 * uy + s12 * uz;
    const double suz = s02 * ux + s12 * uy + s22 * uz;

    const double swx = s00 * wx + s01 * wy + s02 * wz;
    const double swy = s01 * wx + s11 * wy + s12 * wz;
    const double swz = s02 * wx + s12 * wy + s22 * wz;

    const double m00 = ux * sux + uy * suy + uz * suz;
    const double m01 = ux * swx + uy * swy + uz * swz;
    const double m11 = wx * swx + wy * swy + wz * swz;

    double e0, e1, cs0, sn0;
    eigen_2x2_unit(m00, m01, m11, e0, e1, cs0, sn0);

    if (!vectors) {
        double v0 = far_is_max ? e0 : l_far;
        double v1 = far_is_max ? e1 : e0;
        double v2 = far_is_max ? l_far : e1;
        if (v1 < v0) { const double t = v0; v0 = v1; v1 = t; }
        if (v2 < v1) { const double t = v1; v1 = v2; v2 = t; }
        if (v1 < v0) { const double t = v0; v0 = v1; v1 = t; }
        values[0] = v0 * scale;
        values[1] = v1 * scale;
        values[2] = v2 * scale;
        return true;
    }

    const double vax = cs0 * ux + sn0 * wx;
    const double vay = cs0 * uy + sn0 * wy;
    const double vaz = cs0 * uz + sn0 * wz;
    const double vbx = -sn0 * ux + cs0 * wx;
    const double vby = -sn0 * uy + cs0 * wy;
    const double vbz = -sn0 * uz + cs0 * wz;

    double ev[3];
    double col[3][3];
    if (far_is_max) {
        ev[0] = e0 * scale; ev[1] = e1 * scale; ev[2] = l_far * scale;
        col[0][0] = vax; col[0][1] = vay; col[0][2] = vaz;
        col[1][0] = vbx; col[1][1] = vby; col[1][2] = vbz;
        col[2][0] = vfx; col[2][1] = vfy; col[2][2] = vfz;
    } else {
        ev[0] = l_far * scale; ev[1] = e0 * scale; ev[2] = e1 * scale;
        col[0][0] = vfx; col[0][1] = vfy; col[0][2] = vfz;
        col[1][0] = vax; col[1][1] = vay; col[1][2] = vaz;
        col[2][0] = vbx; col[2][1] = vby; col[2][2] = vbz;
    }
    if (ev[1] < ev[0]) swap_eigen_pair(ev, col, 0, 1);
    if (ev[2] < ev[1]) swap_eigen_pair(ev, col, 1, 2);
    if (ev[1] < ev[0]) swap_eigen_pair(ev, col, 0, 1);

    values[0] = ev[0]; values[1] = ev[1]; values[2] = ev[2];
    for (int j = 0; j < 3; ++j) {
        vectors[0 * 3 + j] = col[j][0];
        vectors[1 * 3 + j] = col[j][1];
        vectors[2 * 3 + j] = col[j][2];
    }
    return true;
}

VCR_EIGEN_HD inline bool symmetric_eigen_2x2_double(double a00, double a01, double a11,
                                                    double* values, double* vectors) {
    double scale = std::fabs(a00);
    const double f01 = std::fabs(a01), f11 = std::fabs(a11);
    if (f01 > scale) scale = f01;
    if (f11 > scale) scale = f11;
    if (!std::isfinite(scale) || std::isnan(a01 + a11)) return false;
    if (scale == 0.0) {
        values[0] = values[1] = 0.0;
        if (vectors) { vectors[0] = 1.0; vectors[1] = 0.0; vectors[2] = 0.0; vectors[3] = 1.0; }
        return true;
    }
    const double inv_s = 1.0 / scale;
    const double s00 = a00 * inv_s, s01 = a01 * inv_s, s11 = a11 * inv_s;
    double e0, e1, c0, s0;
    eigen_2x2_unit(s00, s01, s11, e0, e1, c0, s0);
    values[0] = e0 * scale;
    values[1] = e1 * scale;
    if (vectors) {
        vectors[0] = c0; vectors[1] = s0;
        vectors[2] = s0; vectors[3] = -c0;
    }
    return true;
}

template<class T> VCR_EIGEN_HD inline void normalize_vector_signs(T* vectors, int d) {
    for (int j = 0; j < d; ++j) {
        int largest = 0;
        for (int k = 1; k < d; ++k)
            if (std::fabs(vectors[k * d + j]) > std::fabs(vectors[largest * d + j])) largest = k;
        if (vectors[largest * d + j] < T(0))
            for (int k = 0; k < d; ++k) vectors[k * d + j] = -vectors[k * d + j];
    }
}

#if defined(VCR_EIGEN_HAVE_AVX2)
// 4-wide AVX2 double Cardano + Eberly 3x3 kernels (unfused, IEEE-754 double).
inline bool eigen_avx2_available() {
#if defined(VCR_EIGEN_AVX2_STATIC)
    return true;
#else
    static const bool supported = __builtin_cpu_supports("avx2");
    return supported;
#endif
}

template<class T>
VCR_EIGEN_AVX2_HELPER __m256d load4_pd(const T* p) {
    if constexpr (std::is_same_v<T, float>) return _mm256_cvtps_pd(_mm_loadu_ps(p));
    else return _mm256_loadu_pd(p);
}

template<class T>
VCR_EIGEN_AVX2_HELPER void store4_pd(T* p, __m256d v) {
    if constexpr (std::is_same_v<T, float>) _mm_storeu_ps(p, _mm256_cvtpd_ps(v));
    else _mm256_storeu_pd(p, v);
}

VCR_EIGEN_AVX2_HELPER void cubic_cos_sin_avx2(__m256d r, __m256d& c_phi, __m256d& s_phi) {
    const __m256d sign_mask = _mm256_set1_pd(-0.0);
    const __m256d ar = _mm256_andnot_pd(sign_mask, r);
    const __m256d half = _mm256_set1_pd(0.5);
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d t = _mm256_mul_pd(half, _mm256_sub_pd(one, ar));

    __m256d poly = _mm256_set1_pd(5.93939735299500240e-02);
    poly = _mm256_add_pd(_mm256_mul_pd(poly, t), _mm256_set1_pd(-4.93341598303232154e-02));
    poly = _mm256_add_pd(_mm256_mul_pd(poly, t), _mm256_set1_pd(4.04881038111569030e-02));
    poly = _mm256_add_pd(_mm256_mul_pd(poly, t), _mm256_set1_pd(7.87322591836402824e-03));
    poly = _mm256_add_pd(_mm256_mul_pd(poly, t), _mm256_set1_pd(2.26782161892952125e-02));
    poly = _mm256_add_pd(_mm256_mul_pd(poly, t), _mm256_set1_pd(3.40763753738575273e-02));
    poly = _mm256_add_pd(_mm256_mul_pd(poly, t), _mm256_set1_pd(6.58451908128270536e-02));
    poly = _mm256_add_pd(_mm256_mul_pd(poly, t), _mm256_set1_pd(2.22222216070552647e-01));

    const __m256d d0 = _mm256_mul_pd(t, poly);
    const __m256d two = _mm256_set1_pd(2.0);
    const __m256d nine = _mm256_set1_pd(9.0);
    const __m256d f0 = _mm256_sub_pd(
        _mm256_mul_pd(d0, _mm256_add_pd(nine, _mm256_mul_pd(d0, _mm256_add_pd(_mm256_set1_pd(-12.0), _mm256_mul_pd(_mm256_set1_pd(4.0), d0))))),
        _mm256_mul_pd(two, t));
    const __m256d df0 = _mm256_add_pd(nine, _mm256_mul_pd(d0, _mm256_add_pd(_mm256_set1_pd(-24.0), _mm256_mul_pd(_mm256_set1_pd(12.0), d0))));
    const __m256d zero = _mm256_setzero_pd();
    const __m256d d = _mm256_max_pd(zero, _mm256_sub_pd(d0, _mm256_div_pd(f0, df0)));
    const __m256d c0 = _mm256_sub_pd(one, d);
    const __m256d s0 = _mm256_sqrt_pd(_mm256_mul_pd(d, _mm256_sub_pd(two, d)));

    const __m256d hs3 = _mm256_set1_pd(0.86602540378443864676372317075294);
    const __m256d cn = _mm256_add_pd(_mm256_mul_pd(half, c0), _mm256_mul_pd(hs3, s0));
    const __m256d sn = _mm256_sub_pd(_mm256_mul_pd(hs3, c0), _mm256_mul_pd(half, s0));
    const __m256d neg = _mm256_cmp_pd(r, zero, _CMP_LT_OQ);
    c_phi = _mm256_blendv_pd(c0, cn, neg);
    s_phi = _mm256_blendv_pd(s0, sn, neg);
}

// 4-wide AVX2 double exp(-x) for x >= 0 (max rel error < 9e-15 on [0, 708], 0 for x > 708).
VCR_EIGEN_AVX2_HELPER __m256d exp_neg_pd_avx2(__m256d x) {
    const __m256d max_x = _mm256_set1_pd(708.0);
    const __m256d in_range = _mm256_cmp_pd(x, max_x, _CMP_LE_OQ);
    const __m256d xc = _mm256_min_pd(_mm256_max_pd(x, _mm256_setzero_pd()), max_x);
    const __m256d k = _mm256_round_pd(_mm256_mul_pd(xc, _mm256_set1_pd(1.44269504088896340736)),
                                      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256d r = _mm256_sub_pd(_mm256_sub_pd(xc, _mm256_mul_pd(k, _mm256_set1_pd(6.93147180369123816490e-01))),
                                    _mm256_mul_pd(k, _mm256_set1_pd(1.90821492927058770002e-10)));
    const __m256d u = _mm256_sub_pd(_mm256_setzero_pd(), r);

    __m256d p = _mm256_set1_pd(1.0 / 39916800.0);
    p = _mm256_add_pd(_mm256_mul_pd(p, u), _mm256_set1_pd(1.0 / 3628800.0));
    p = _mm256_add_pd(_mm256_mul_pd(p, u), _mm256_set1_pd(1.0 / 362880.0));
    p = _mm256_add_pd(_mm256_mul_pd(p, u), _mm256_set1_pd(1.0 / 40320.0));
    p = _mm256_add_pd(_mm256_mul_pd(p, u), _mm256_set1_pd(1.0 / 5040.0));
    p = _mm256_add_pd(_mm256_mul_pd(p, u), _mm256_set1_pd(1.0 / 720.0));
    p = _mm256_add_pd(_mm256_mul_pd(p, u), _mm256_set1_pd(1.0 / 120.0));
    p = _mm256_add_pd(_mm256_mul_pd(p, u), _mm256_set1_pd(1.0 / 24.0));
    p = _mm256_add_pd(_mm256_mul_pd(p, u), _mm256_set1_pd(1.0 / 6.0));
    p = _mm256_add_pd(_mm256_mul_pd(p, u), _mm256_set1_pd(0.5));
    p = _mm256_add_pd(_mm256_mul_pd(p, u), _mm256_set1_pd(1.0));
    p = _mm256_add_pd(_mm256_mul_pd(p, u), _mm256_set1_pd(1.0));

    const __m128i ki32 = _mm256_cvtpd_epi32(k);
    const __m256i ki64 = _mm256_cvtepi32_epi64(ki32);
    const __m256i exp_bits = _mm256_slli_epi64(_mm256_sub_epi64(_mm256_set1_epi64x(1023), ki64), 52);
    return _mm256_and_pd(in_range, _mm256_mul_pd(p, _mm256_castsi256_pd(exp_bits)));
}

// Compute ascending eigenvalues of 4 symmetric 3x3 matrices in double precision.
// Skips scale normalization when entries are in safe exponent range (1e-100..1e100);
// returns a 4-bit mask of lanes requiring scalar fallback.
VCR_EIGEN_AVX2_HELPER int eigenvalues_3x3_4_avx2(
    __m256d a00, __m256d a01, __m256d a02, __m256d a11, __m256d a12, __m256d a22,
    __m256d& l0, __m256d& l1, __m256d& l2) {
    const __m256d sign_mask = _mm256_set1_pd(-0.0);
    __m256d scale = _mm256_max_pd(_mm256_andnot_pd(sign_mask, a00), _mm256_andnot_pd(sign_mask, a01));
    scale = _mm256_max_pd(scale, _mm256_andnot_pd(sign_mask, a02));
    scale = _mm256_max_pd(scale, _mm256_andnot_pd(sign_mask, a11));
    scale = _mm256_max_pd(scale, _mm256_andnot_pd(sign_mask, a12));
    scale = _mm256_max_pd(scale, _mm256_andnot_pd(sign_mask, a22));

    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d zero = _mm256_setzero_pd();
    const __m256d off = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(a01, a01), _mm256_mul_pd(a02, a02)), _mm256_mul_pd(a12, a12));
    const __m256d q = _mm256_mul_pd(_mm256_add_pd(_mm256_add_pd(a00, a11), a22), _mm256_set1_pd(1.0 / 3.0));
    const __m256d b00 = _mm256_sub_pd(a00, q), b11 = _mm256_sub_pd(a11, q), b22 = _mm256_sub_pd(a22, q);
    const __m256d p2 = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(b00, b00), _mm256_mul_pd(b11, b11)), _mm256_mul_pd(b22, b22)),
                                     _mm256_mul_pd(_mm256_set1_pd(2.0), off));
    const __m256d p = _mm256_sqrt_pd(_mm256_mul_pd(p2, _mm256_set1_pd(1.0 / 6.0)));

    const __m256d s_ok = _mm256_and_pd(_mm256_cmp_pd(scale, _mm256_set1_pd(1e-100), _CMP_GT_OQ),
                                       _mm256_cmp_pd(scale, _mm256_set1_pd(1e100), _CMP_LT_OQ));
    const __m256d p_ok = _mm256_cmp_pd(p, _mm256_mul_pd(scale, _mm256_set1_pd(1e-15)), _CMP_GT_OQ);
    const __m256d off_ok = _mm256_cmp_pd(off, _mm256_mul_pd(_mm256_mul_pd(scale, scale), _mm256_set1_pd(1e-30)), _CMP_GT_OQ);
    const __m256d safe_p = _mm256_blendv_pd(one, p, _mm256_and_pd(s_ok, p_ok));
    const __m256d inv_p = _mm256_div_pd(one, safe_p);
    const __m256d c00 = _mm256_mul_pd(b00, inv_p), c01 = _mm256_mul_pd(a01, inv_p), c02 = _mm256_mul_pd(a02, inv_p);
    const __m256d c11 = _mm256_mul_pd(b11, inv_p), c12 = _mm256_mul_pd(a12, inv_p), c22 = _mm256_mul_pd(b22, inv_p);

    const __m256d d0 = _mm256_mul_pd(c00, _mm256_sub_pd(_mm256_mul_pd(c11, c22), _mm256_mul_pd(c12, c12)));
    const __m256d d1 = _mm256_mul_pd(c01, _mm256_sub_pd(_mm256_mul_pd(c01, c22), _mm256_mul_pd(c12, c02)));
    const __m256d d2 = _mm256_mul_pd(c02, _mm256_sub_pd(_mm256_mul_pd(c01, c12), _mm256_mul_pd(c11, c02)));
    const __m256d half_det = _mm256_mul_pd(_mm256_set1_pd(0.5), _mm256_add_pd(_mm256_sub_pd(d0, d1), d2));
    const __m256d r = _mm256_max_pd(_mm256_set1_pd(-1.0), _mm256_min_pd(one, half_det));

    const __m256d r_ok = _mm256_cmp_pd(_mm256_andnot_pd(sign_mask, r), _mm256_set1_pd(0.999999), _CMP_LE_OQ);
    const __m256d good = _mm256_and_pd(_mm256_and_pd(s_ok, p_ok), _mm256_and_pd(r_ok, off_ok));
    const int fallback_mask = (~_mm256_movemask_pd(good)) & 0xf;

    __m256d c_phi, s_phi;
    cubic_cos_sin_avx2(r, c_phi, s_phi);
    const __m256d mu2 = _mm256_mul_pd(_mm256_set1_pd(2.0), c_phi);
    const __m256d mu0 = _mm256_sub_pd(_mm256_sub_pd(zero, c_phi), _mm256_mul_pd(_mm256_set1_pd(1.7320508075688772935274463415059), s_phi));
    __m256d mu1 = _mm256_sub_pd(_mm256_sub_pd(zero, mu0), mu2);
    mu1 = _mm256_max_pd(mu0, _mm256_min_pd(mu2, mu1));
    l0 = _mm256_add_pd(q, _mm256_mul_pd(p, mu0));
    l1 = _mm256_add_pd(q, _mm256_mul_pd(p, mu1));
    l2 = _mm256_add_pd(q, _mm256_mul_pd(p, mu2));
    return fallback_mask;
}

// Fast 4-wide AVX2 principal eigenvector (largest or smallest) + eigenvalues for 3x3 symmetric
// matrices. When all 4 lanes have the requested extreme eigenvalue as the most-isolated root
// (e.g., sheet normals with l2 > l1 ~ l0), skips the 2x2 orthogonal complement projection entirely.
VCR_EIGEN_AVX2_HELPER int principal_3x3_4_avx2(
    __m256d a00, __m256d a01, __m256d a02, __m256d a11, __m256d a12, __m256d a22,
    bool largest_mode,
    __m256d& l0, __m256d& l1, __m256d& l2,
    __m256d& vx, __m256d& vy, __m256d& vz) {
    const __m256d sign_mask = _mm256_set1_pd(-0.0);
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d zero = _mm256_setzero_pd();
    const __m256d half = _mm256_set1_pd(0.5);

    __m256d scale = _mm256_max_pd(_mm256_andnot_pd(sign_mask, a00), _mm256_andnot_pd(sign_mask, a01));
    scale = _mm256_max_pd(scale, _mm256_andnot_pd(sign_mask, a02));
    scale = _mm256_max_pd(scale, _mm256_andnot_pd(sign_mask, a11));
    scale = _mm256_max_pd(scale, _mm256_andnot_pd(sign_mask, a12));
    scale = _mm256_max_pd(scale, _mm256_andnot_pd(sign_mask, a22));

    const __m256d off = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(a01, a01), _mm256_mul_pd(a02, a02)), _mm256_mul_pd(a12, a12));
    const __m256d q = _mm256_mul_pd(_mm256_add_pd(_mm256_add_pd(a00, a11), a22), _mm256_set1_pd(1.0 / 3.0));
    const __m256d b00 = _mm256_sub_pd(a00, q), b11 = _mm256_sub_pd(a11, q), b22 = _mm256_sub_pd(a22, q);
    const __m256d p2 = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(b00, b00), _mm256_mul_pd(b11, b11)), _mm256_mul_pd(b22, b22)),
                                     _mm256_mul_pd(_mm256_set1_pd(2.0), off));
    const __m256d p = _mm256_sqrt_pd(_mm256_mul_pd(p2, _mm256_set1_pd(1.0 / 6.0)));

    const __m256d s_ok = _mm256_and_pd(_mm256_cmp_pd(scale, _mm256_set1_pd(1e-100), _CMP_GT_OQ),
                                       _mm256_cmp_pd(scale, _mm256_set1_pd(1e100), _CMP_LT_OQ));
    const __m256d p_ok = _mm256_cmp_pd(p, _mm256_mul_pd(scale, _mm256_set1_pd(1e-15)), _CMP_GT_OQ);
    const __m256d off_ok = _mm256_cmp_pd(off, _mm256_mul_pd(_mm256_mul_pd(scale, scale), _mm256_set1_pd(1e-30)), _CMP_GT_OQ);
    const __m256d base_ok = _mm256_and_pd(_mm256_and_pd(s_ok, p_ok), off_ok);
    const __m256d inv_p = _mm256_div_pd(one, _mm256_blendv_pd(one, p, base_ok));

    const __m256d c00 = _mm256_mul_pd(b00, inv_p), c01 = _mm256_mul_pd(a01, inv_p), c02 = _mm256_mul_pd(a02, inv_p);
    const __m256d c11 = _mm256_mul_pd(b11, inv_p), c12 = _mm256_mul_pd(a12, inv_p), c22 = _mm256_mul_pd(b22, inv_p);

    const __m256d d0 = _mm256_mul_pd(c00, _mm256_sub_pd(_mm256_mul_pd(c11, c22), _mm256_mul_pd(c12, c12)));
    const __m256d d1 = _mm256_mul_pd(c01, _mm256_sub_pd(_mm256_mul_pd(c01, c22), _mm256_mul_pd(c12, c02)));
    const __m256d d2 = _mm256_mul_pd(c02, _mm256_sub_pd(_mm256_mul_pd(c01, c12), _mm256_mul_pd(c11, c02)));
    const __m256d half_det = _mm256_mul_pd(half, _mm256_add_pd(_mm256_sub_pd(d0, d1), d2));
    const __m256d r = _mm256_max_pd(_mm256_set1_pd(-1.0), _mm256_min_pd(one, half_det));

    __m256d c_phi, s_phi;
    cubic_cos_sin_avx2(r, c_phi, s_phi);
    const __m256d mu2 = _mm256_mul_pd(_mm256_set1_pd(2.0), c_phi);
    const __m256d mu0 = _mm256_sub_pd(_mm256_sub_pd(zero, c_phi), _mm256_mul_pd(_mm256_set1_pd(1.7320508075688772935274463415059), s_phi));

    const __m256d far_max = _mm256_cmp_pd(r, zero, _CMP_GE_OQ);
    const __m256d mu_far = _mm256_blendv_pd(mu0, mu2, far_max);

    const __m256d r00 = _mm256_sub_pd(c00, mu_far);
    const __m256d r11 = _mm256_sub_pd(c11, mu_far);
    const __m256d r22 = _mm256_sub_pd(c22, mu_far);

    const __m256d k0x = _mm256_sub_pd(_mm256_mul_pd(c01, c12), _mm256_mul_pd(c02, r11));
    const __m256d k0y = _mm256_sub_pd(_mm256_mul_pd(c02, c01), _mm256_mul_pd(r00, c12));
    const __m256d k0z = _mm256_sub_pd(_mm256_mul_pd(r00, r11), _mm256_mul_pd(c01, c01));
    const __m256d n0 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(k0x, k0x), _mm256_mul_pd(k0y, k0y)), _mm256_mul_pd(k0z, k0z));

    const __m256d k1x = _mm256_sub_pd(_mm256_mul_pd(c01, r22), _mm256_mul_pd(c02, c12));
    const __m256d k1y = _mm256_sub_pd(_mm256_mul_pd(c02, c02), _mm256_mul_pd(r00, r22));
    const __m256d k1z = _mm256_sub_pd(_mm256_mul_pd(r00, c12), _mm256_mul_pd(c01, c02));
    const __m256d n1 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(k1x, k1x), _mm256_mul_pd(k1y, k1y)), _mm256_mul_pd(k1z, k1z));

    const __m256d k2x = _mm256_sub_pd(_mm256_mul_pd(r11, r22), _mm256_mul_pd(c12, c12));
    const __m256d k2y = _mm256_sub_pd(_mm256_mul_pd(c12, c02), _mm256_mul_pd(c01, r22));
    const __m256d k2z = _mm256_sub_pd(_mm256_mul_pd(c01, c12), _mm256_mul_pd(r11, c02));
    const __m256d n2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(k2x, k2x), _mm256_mul_pd(k2y, k2y)), _mm256_mul_pd(k2z, k2z));

    const __m256d take1 = _mm256_cmp_pd(n1, n0, _CMP_GT_OQ);
    __m256d bx = _mm256_blendv_pd(k0x, k1x, take1);
    __m256d by = _mm256_blendv_pd(k0y, k1y, take1);
    __m256d bz = _mm256_blendv_pd(k0z, k1z, take1);
    __m256d bn = _mm256_blendv_pd(n0, n1, take1);

    const __m256d take2 = _mm256_cmp_pd(n2, bn, _CMP_GT_OQ);
    bx = _mm256_blendv_pd(bx, k2x, take2);
    by = _mm256_blendv_pd(by, k2y, take2);
    bz = _mm256_blendv_pd(bz, k2z, take2);
    bn = _mm256_blendv_pd(bn, n2, take2);

    const __m256d bn_ok = _mm256_cmp_pd(bn, _mm256_set1_pd(1e-30), _CMP_GT_OQ);
    const __m256d inv_bn = _mm256_div_pd(one, _mm256_sqrt_pd(_mm256_blendv_pd(one, bn, bn_ok)));
    const __m256d vfx = _mm256_mul_pd(bx, inv_bn);
    const __m256d vfy = _mm256_mul_pd(by, inv_bn);
    const __m256d vfz = _mm256_mul_pd(bz, inv_bn);

    // Direct fast path: if all 4 lanes have v_far == requested eigenvector and |r| <= 0.999999,
    // Cardano eigenvalues + v_far are already exact to ~1e-13 without 2x2 projection.
    const int far_mask = _mm256_movemask_pd(far_max);
    const int r_ok_mask = _mm256_movemask_pd(_mm256_cmp_pd(_mm256_andnot_pd(sign_mask, r), _mm256_set1_pd(0.999999), _CMP_LE_OQ));
    if (far_mask == (largest_mode ? 0xf : 0x0) && r_ok_mask == 0xf) {
        __m256d mu1 = _mm256_sub_pd(_mm256_sub_pd(zero, mu0), mu2);
        mu1 = _mm256_max_pd(mu0, _mm256_min_pd(mu2, mu1));
        l0 = _mm256_add_pd(q, _mm256_mul_pd(p, mu0));
        l1 = _mm256_add_pd(q, _mm256_mul_pd(p, mu1));
        l2 = _mm256_add_pd(q, _mm256_mul_pd(p, mu2));
        vx = vfx; vy = vfy; vz = vfz;
        const __m256d good = _mm256_and_pd(base_ok, bn_ok);
        return (~_mm256_movemask_pd(good)) & 0xf;
    }

    // Orthonormal complement {u, w} of v_far and 2x2 projection on unscaled A.
    const __m256d ax_gt_ay = _mm256_cmp_pd(_mm256_andnot_pd(sign_mask, vfx), _mm256_andnot_pd(sign_mask, vfy), _CMP_GT_OQ);
    const __m256d u_len2 = _mm256_add_pd(_mm256_mul_pd(vfz, vfz),
                                         _mm256_blendv_pd(_mm256_mul_pd(vfy, vfy), _mm256_mul_pd(vfx, vfx), ax_gt_ay));
    const __m256d u_ok = _mm256_cmp_pd(u_len2, _mm256_set1_pd(1e-30), _CMP_GT_OQ);
    const __m256d inv_u = _mm256_div_pd(one, _mm256_sqrt_pd(_mm256_blendv_pd(one, u_len2, u_ok)));
    const __m256d ux = _mm256_blendv_pd(zero, _mm256_mul_pd(_mm256_sub_pd(zero, vfz), inv_u), ax_gt_ay);
    const __m256d uy = _mm256_blendv_pd(_mm256_mul_pd(vfz, inv_u), zero, ax_gt_ay);
    const __m256d uz = _mm256_blendv_pd(_mm256_mul_pd(_mm256_sub_pd(zero, vfy), inv_u), _mm256_mul_pd(vfx, inv_u), ax_gt_ay);

    const __m256d wx = _mm256_sub_pd(_mm256_mul_pd(vfy, uz), _mm256_mul_pd(vfz, uy));
    const __m256d wy = _mm256_sub_pd(_mm256_mul_pd(vfz, ux), _mm256_mul_pd(vfx, uz));
    const __m256d wz = _mm256_sub_pd(_mm256_mul_pd(vfx, uy), _mm256_mul_pd(vfy, ux));

    const __m256d svx = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(a00, vfx), _mm256_mul_pd(a01, vfy)), _mm256_mul_pd(a02, vfz));
    const __m256d svy = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(a01, vfx), _mm256_mul_pd(a11, vfy)), _mm256_mul_pd(a12, vfz));
    const __m256d svz = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(a02, vfx), _mm256_mul_pd(a12, vfy)), _mm256_mul_pd(a22, vfz));
    const __m256d l_far = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vfx, svx), _mm256_mul_pd(vfy, svy)), _mm256_mul_pd(vfz, svz));

    const __m256d sux = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(a00, ux), _mm256_mul_pd(a01, uy)), _mm256_mul_pd(a02, uz));
    const __m256d suy = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(a01, ux), _mm256_mul_pd(a11, uy)), _mm256_mul_pd(a12, uz));
    const __m256d suz = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(a02, ux), _mm256_mul_pd(a12, uy)), _mm256_mul_pd(a22, uz));

    const __m256d swx = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(a00, wx), _mm256_mul_pd(a01, wy)), _mm256_mul_pd(a02, wz));
    const __m256d swy = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(a01, wx), _mm256_mul_pd(a11, wy)), _mm256_mul_pd(a12, wz));
    const __m256d swz = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(a02, wx), _mm256_mul_pd(a12, wy)), _mm256_mul_pd(a22, wz));

    const __m256d m00 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(ux, sux), _mm256_mul_pd(uy, suy)), _mm256_mul_pd(uz, suz));
    const __m256d m01 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(ux, swx), _mm256_mul_pd(uy, swy)), _mm256_mul_pd(uz, swz));
    const __m256d m11 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(wx, swx), _mm256_mul_pd(wy, swy)), _mm256_mul_pd(wz, swz));

    const __m256d tr = _mm256_mul_pd(half, _mm256_add_pd(m00, m11));
    const __m256d hd = _mm256_mul_pd(half, _mm256_sub_pd(m00, m11));
    const __m256d rad = _mm256_sqrt_pd(_mm256_add_pd(_mm256_mul_pd(hd, hd), _mm256_mul_pd(m01, m01)));
    const __m256d e0 = _mm256_sub_pd(tr, rad);
    const __m256d e1 = _mm256_add_pd(tr, rad);

    const __m256d hd_ge0 = _mm256_cmp_pd(hd, zero, _CMP_GE_OQ);
    const __m256d vx2 = _mm256_blendv_pd(m01, _mm256_add_pd(hd, rad), hd_ge0);
    const __m256d vy2 = _mm256_blendv_pd(_mm256_sub_pd(rad, hd), m01, hd_ge0);
    const __m256d v2_n2 = _mm256_add_pd(_mm256_mul_pd(vx2, vx2), _mm256_mul_pd(vy2, vy2));
    const __m256d m01_nz = _mm256_and_pd(_mm256_cmp_pd(m01, zero, _CMP_NEQ_OQ), _mm256_cmp_pd(v2_n2, zero, _CMP_GT_OQ));
    const __m256d inv_v2 = _mm256_div_pd(one, _mm256_sqrt_pd(_mm256_blendv_pd(one, v2_n2, m01_nz)));
    const __m256d c0_gen = _mm256_mul_pd(_mm256_sub_pd(zero, vy2), inv_v2);
    const __m256d s0_gen = _mm256_mul_pd(vx2, inv_v2);
    const __m256d m00_le_m11 = _mm256_cmp_pd(m00, m11, _CMP_LE_OQ);
    const __m256d cs0 = _mm256_blendv_pd(_mm256_blendv_pd(zero, one, m00_le_m11), c0_gen, m01_nz);
    const __m256d sn0 = _mm256_blendv_pd(_mm256_blendv_pd(one, zero, m00_le_m11), s0_gen, m01_nz);

    l0 = _mm256_blendv_pd(l_far, e0, far_max);
    l1 = _mm256_blendv_pd(e0, e1, far_max);
    l2 = _mm256_blendv_pd(e1, l_far, far_max);

    if (largest_mode) {
        const __m256d vbx = _mm256_sub_pd(_mm256_mul_pd(cs0, wx), _mm256_mul_pd(sn0, ux));
        const __m256d vby = _mm256_sub_pd(_mm256_mul_pd(cs0, wy), _mm256_mul_pd(sn0, uy));
        const __m256d vbz = _mm256_sub_pd(_mm256_mul_pd(cs0, wz), _mm256_mul_pd(sn0, uz));
        vx = _mm256_blendv_pd(vbx, vfx, far_max);
        vy = _mm256_blendv_pd(vby, vfy, far_max);
        vz = _mm256_blendv_pd(vbz, vfz, far_max);
    } else {
        const __m256d vax = _mm256_add_pd(_mm256_mul_pd(cs0, ux), _mm256_mul_pd(sn0, wx));
        const __m256d vay = _mm256_add_pd(_mm256_mul_pd(cs0, uy), _mm256_mul_pd(sn0, wy));
        const __m256d vaz = _mm256_add_pd(_mm256_mul_pd(cs0, uz), _mm256_mul_pd(sn0, wz));
        vx = _mm256_blendv_pd(vfx, vax, far_max);
        vy = _mm256_blendv_pd(vfy, vay, far_max);
        vz = _mm256_blendv_pd(vfz, vaz, far_max);
    }
    const __m256d ordered = _mm256_and_pd(_mm256_cmp_pd(l0, l1, _CMP_LE_OQ), _mm256_cmp_pd(l1, l2, _CMP_LE_OQ));
    const __m256d good = _mm256_and_pd(_mm256_and_pd(base_ok, bn_ok), _mm256_and_pd(u_ok, ordered));
    return (~_mm256_movemask_pd(good)) & 0xf;
}

// Full 4-wide AVX2 double 3x3 symmetric eigendecomposition (ascending eigenvalues +
// orthonormal eigenvectors in columns). Skips scale normalization in safe range (1e-100..1e100).
VCR_EIGEN_AVX2_HELPER int eigen_3x3_4_avx2(
    __m256d a00, __m256d a01, __m256d a02, __m256d a11, __m256d a12, __m256d a22,
    __m256d& l0, __m256d& l1, __m256d& l2,
    __m256d& v0x, __m256d& v0y, __m256d& v0z,
    __m256d& v1x, __m256d& v1y, __m256d& v1z,
    __m256d& v2x, __m256d& v2y, __m256d& v2z) {
    const __m256d sign_mask = _mm256_set1_pd(-0.0);
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d zero = _mm256_setzero_pd();
    const __m256d half = _mm256_set1_pd(0.5);

    __m256d scale = _mm256_max_pd(_mm256_andnot_pd(sign_mask, a00), _mm256_andnot_pd(sign_mask, a01));
    scale = _mm256_max_pd(scale, _mm256_andnot_pd(sign_mask, a02));
    scale = _mm256_max_pd(scale, _mm256_andnot_pd(sign_mask, a11));
    scale = _mm256_max_pd(scale, _mm256_andnot_pd(sign_mask, a12));
    scale = _mm256_max_pd(scale, _mm256_andnot_pd(sign_mask, a22));

    const __m256d off = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(a01, a01), _mm256_mul_pd(a02, a02)), _mm256_mul_pd(a12, a12));
    const __m256d q = _mm256_mul_pd(_mm256_add_pd(_mm256_add_pd(a00, a11), a22), _mm256_set1_pd(1.0 / 3.0));
    const __m256d b00 = _mm256_sub_pd(a00, q), b11 = _mm256_sub_pd(a11, q), b22 = _mm256_sub_pd(a22, q);
    const __m256d p2 = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(b00, b00), _mm256_mul_pd(b11, b11)), _mm256_mul_pd(b22, b22)),
                                     _mm256_mul_pd(_mm256_set1_pd(2.0), off));
    const __m256d p = _mm256_sqrt_pd(_mm256_mul_pd(p2, _mm256_set1_pd(1.0 / 6.0)));

    const __m256d s_ok = _mm256_and_pd(_mm256_cmp_pd(scale, _mm256_set1_pd(1e-100), _CMP_GT_OQ),
                                       _mm256_cmp_pd(scale, _mm256_set1_pd(1e100), _CMP_LT_OQ));
    const __m256d p_ok = _mm256_cmp_pd(p, _mm256_mul_pd(scale, _mm256_set1_pd(1e-15)), _CMP_GT_OQ);
    const __m256d off_ok = _mm256_cmp_pd(off, _mm256_mul_pd(_mm256_mul_pd(scale, scale), _mm256_set1_pd(1e-30)), _CMP_GT_OQ);
    const __m256d safe_p = _mm256_blendv_pd(one, p, _mm256_and_pd(s_ok, p_ok));
    const __m256d inv_p = _mm256_div_pd(one, safe_p);
    const __m256d c00 = _mm256_mul_pd(b00, inv_p), c01 = _mm256_mul_pd(a01, inv_p), c02 = _mm256_mul_pd(a02, inv_p);
    const __m256d c11 = _mm256_mul_pd(b11, inv_p), c12 = _mm256_mul_pd(a12, inv_p), c22 = _mm256_mul_pd(b22, inv_p);

    const __m256d d0 = _mm256_mul_pd(c00, _mm256_sub_pd(_mm256_mul_pd(c11, c22), _mm256_mul_pd(c12, c12)));
    const __m256d d1 = _mm256_mul_pd(c01, _mm256_sub_pd(_mm256_mul_pd(c01, c22), _mm256_mul_pd(c12, c02)));
    const __m256d d2 = _mm256_mul_pd(c02, _mm256_sub_pd(_mm256_mul_pd(c01, c12), _mm256_mul_pd(c11, c02)));
    const __m256d half_det = _mm256_mul_pd(half, _mm256_add_pd(_mm256_sub_pd(d0, d1), d2));
    const __m256d r = _mm256_max_pd(_mm256_set1_pd(-1.0), _mm256_min_pd(one, half_det));

    __m256d c_phi, s_phi;
    cubic_cos_sin_avx2(r, c_phi, s_phi);
    const __m256d mu2 = _mm256_mul_pd(_mm256_set1_pd(2.0), c_phi);
    const __m256d mu0 = _mm256_sub_pd(_mm256_sub_pd(zero, c_phi), _mm256_mul_pd(_mm256_set1_pd(1.7320508075688772935274463415059), s_phi));

    const __m256d far_max = _mm256_cmp_pd(r, zero, _CMP_GE_OQ);
    const __m256d mu_far = _mm256_blendv_pd(mu0, mu2, far_max);

    const __m256d r00 = _mm256_sub_pd(c00, mu_far);
    const __m256d r11 = _mm256_sub_pd(c11, mu_far);
    const __m256d r22 = _mm256_sub_pd(c22, mu_far);

    const __m256d k0x = _mm256_sub_pd(_mm256_mul_pd(c01, c12), _mm256_mul_pd(c02, r11));
    const __m256d k0y = _mm256_sub_pd(_mm256_mul_pd(c02, c01), _mm256_mul_pd(r00, c12));
    const __m256d k0z = _mm256_sub_pd(_mm256_mul_pd(r00, r11), _mm256_mul_pd(c01, c01));
    const __m256d n0 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(k0x, k0x), _mm256_mul_pd(k0y, k0y)), _mm256_mul_pd(k0z, k0z));

    const __m256d k1x = _mm256_sub_pd(_mm256_mul_pd(c01, r22), _mm256_mul_pd(c02, c12));
    const __m256d k1y = _mm256_sub_pd(_mm256_mul_pd(c02, c02), _mm256_mul_pd(r00, r22));
    const __m256d k1z = _mm256_sub_pd(_mm256_mul_pd(r00, c12), _mm256_mul_pd(c01, c02));
    const __m256d n1 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(k1x, k1x), _mm256_mul_pd(k1y, k1y)), _mm256_mul_pd(k1z, k1z));

    const __m256d k2x = _mm256_sub_pd(_mm256_mul_pd(r11, r22), _mm256_mul_pd(c12, c12));
    const __m256d k2y = _mm256_sub_pd(_mm256_mul_pd(c12, c02), _mm256_mul_pd(c01, r22));
    const __m256d k2z = _mm256_sub_pd(_mm256_mul_pd(c01, c12), _mm256_mul_pd(r11, c02));
    const __m256d n2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(k2x, k2x), _mm256_mul_pd(k2y, k2y)), _mm256_mul_pd(k2z, k2z));

    const __m256d take1 = _mm256_cmp_pd(n1, n0, _CMP_GT_OQ);
    __m256d bx = _mm256_blendv_pd(k0x, k1x, take1);
    __m256d by = _mm256_blendv_pd(k0y, k1y, take1);
    __m256d bz = _mm256_blendv_pd(k0z, k1z, take1);
    __m256d bn = _mm256_blendv_pd(n0, n1, take1);

    const __m256d take2 = _mm256_cmp_pd(n2, bn, _CMP_GT_OQ);
    bx = _mm256_blendv_pd(bx, k2x, take2);
    by = _mm256_blendv_pd(by, k2y, take2);
    bz = _mm256_blendv_pd(bz, k2z, take2);
    bn = _mm256_blendv_pd(bn, n2, take2);

    const __m256d bn_ok = _mm256_cmp_pd(bn, _mm256_set1_pd(1e-30), _CMP_GT_OQ);
    const __m256d inv_bn = _mm256_div_pd(one, _mm256_sqrt_pd(_mm256_blendv_pd(one, bn, bn_ok)));
    const __m256d vfx = _mm256_mul_pd(bx, inv_bn);
    const __m256d vfy = _mm256_mul_pd(by, inv_bn);
    const __m256d vfz = _mm256_mul_pd(bz, inv_bn);

    const __m256d ax_gt_ay = _mm256_cmp_pd(_mm256_andnot_pd(sign_mask, vfx), _mm256_andnot_pd(sign_mask, vfy), _CMP_GT_OQ);
    const __m256d u_len2 = _mm256_add_pd(_mm256_mul_pd(vfz, vfz),
                                         _mm256_blendv_pd(_mm256_mul_pd(vfy, vfy), _mm256_mul_pd(vfx, vfx), ax_gt_ay));
    const __m256d u_ok = _mm256_cmp_pd(u_len2, _mm256_set1_pd(1e-30), _CMP_GT_OQ);
    const __m256d inv_u = _mm256_div_pd(one, _mm256_sqrt_pd(_mm256_blendv_pd(one, u_len2, u_ok)));
    const __m256d ux = _mm256_blendv_pd(zero, _mm256_mul_pd(_mm256_sub_pd(zero, vfz), inv_u), ax_gt_ay);
    const __m256d uy = _mm256_blendv_pd(_mm256_mul_pd(vfz, inv_u), zero, ax_gt_ay);
    const __m256d uz = _mm256_blendv_pd(_mm256_mul_pd(_mm256_sub_pd(zero, vfy), inv_u), _mm256_mul_pd(vfx, inv_u), ax_gt_ay);

    const __m256d wx = _mm256_sub_pd(_mm256_mul_pd(vfy, uz), _mm256_mul_pd(vfz, uy));
    const __m256d wy = _mm256_sub_pd(_mm256_mul_pd(vfz, ux), _mm256_mul_pd(vfx, uz));
    const __m256d wz = _mm256_sub_pd(_mm256_mul_pd(vfx, uy), _mm256_mul_pd(vfy, ux));

    const __m256d svx = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(a00, vfx), _mm256_mul_pd(a01, vfy)), _mm256_mul_pd(a02, vfz));
    const __m256d svy = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(a01, vfx), _mm256_mul_pd(a11, vfy)), _mm256_mul_pd(a12, vfz));
    const __m256d svz = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(a02, vfx), _mm256_mul_pd(a12, vfy)), _mm256_mul_pd(a22, vfz));
    const __m256d l_far = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vfx, svx), _mm256_mul_pd(vfy, svy)), _mm256_mul_pd(vfz, svz));

    const __m256d sux = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(a00, ux), _mm256_mul_pd(a01, uy)), _mm256_mul_pd(a02, uz));
    const __m256d suy = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(a01, ux), _mm256_mul_pd(a11, uy)), _mm256_mul_pd(a12, uz));
    const __m256d suz = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(a02, ux), _mm256_mul_pd(a12, uy)), _mm256_mul_pd(a22, uz));

    const __m256d swx = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(a00, wx), _mm256_mul_pd(a01, wy)), _mm256_mul_pd(a02, wz));
    const __m256d swy = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(a01, wx), _mm256_mul_pd(a11, wy)), _mm256_mul_pd(a12, wz));
    const __m256d swz = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(a02, wx), _mm256_mul_pd(a12, wy)), _mm256_mul_pd(a22, wz));

    const __m256d m00 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(ux, sux), _mm256_mul_pd(uy, suy)), _mm256_mul_pd(uz, suz));
    const __m256d m01 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(ux, swx), _mm256_mul_pd(uy, swy)), _mm256_mul_pd(uz, swz));
    const __m256d m11 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(wx, swx), _mm256_mul_pd(wy, swy)), _mm256_mul_pd(wz, swz));

    const __m256d tr = _mm256_mul_pd(half, _mm256_add_pd(m00, m11));
    const __m256d hd = _mm256_mul_pd(half, _mm256_sub_pd(m00, m11));
    const __m256d rad = _mm256_sqrt_pd(_mm256_add_pd(_mm256_mul_pd(hd, hd), _mm256_mul_pd(m01, m01)));
    const __m256d e0 = _mm256_sub_pd(tr, rad);
    const __m256d e1 = _mm256_add_pd(tr, rad);

    const __m256d hd_ge0 = _mm256_cmp_pd(hd, zero, _CMP_GE_OQ);
    const __m256d vx2 = _mm256_blendv_pd(m01, _mm256_add_pd(hd, rad), hd_ge0);
    const __m256d vy2 = _mm256_blendv_pd(_mm256_sub_pd(rad, hd), m01, hd_ge0);
    const __m256d v2_n2 = _mm256_add_pd(_mm256_mul_pd(vx2, vx2), _mm256_mul_pd(vy2, vy2));
    const __m256d m01_nz = _mm256_and_pd(_mm256_cmp_pd(m01, zero, _CMP_NEQ_OQ), _mm256_cmp_pd(v2_n2, zero, _CMP_GT_OQ));
    const __m256d inv_v2 = _mm256_div_pd(one, _mm256_sqrt_pd(_mm256_blendv_pd(one, v2_n2, m01_nz)));
    const __m256d c0_gen = _mm256_mul_pd(_mm256_sub_pd(zero, vy2), inv_v2);
    const __m256d s0_gen = _mm256_mul_pd(vx2, inv_v2);
    const __m256d m00_le_m11 = _mm256_cmp_pd(m00, m11, _CMP_LE_OQ);
    const __m256d cs0 = _mm256_blendv_pd(_mm256_blendv_pd(zero, one, m00_le_m11), c0_gen, m01_nz);
    const __m256d sn0 = _mm256_blendv_pd(_mm256_blendv_pd(one, zero, m00_le_m11), s0_gen, m01_nz);

    const __m256d vax = _mm256_add_pd(_mm256_mul_pd(cs0, ux), _mm256_mul_pd(sn0, wx));
    const __m256d vay = _mm256_add_pd(_mm256_mul_pd(cs0, uy), _mm256_mul_pd(sn0, wy));
    const __m256d vaz = _mm256_add_pd(_mm256_mul_pd(cs0, uz), _mm256_mul_pd(sn0, wz));
    const __m256d vbx = _mm256_sub_pd(_mm256_mul_pd(cs0, wx), _mm256_mul_pd(sn0, ux));
    const __m256d vby = _mm256_sub_pd(_mm256_mul_pd(cs0, wy), _mm256_mul_pd(sn0, uy));
    const __m256d vbz = _mm256_sub_pd(_mm256_mul_pd(cs0, wz), _mm256_mul_pd(sn0, uz));

    l0 = _mm256_blendv_pd(l_far, e0, far_max);
    l1 = _mm256_blendv_pd(e0, e1, far_max);
    l2 = _mm256_blendv_pd(e1, l_far, far_max);

    v0x = _mm256_blendv_pd(vfx, vax, far_max);
    v0y = _mm256_blendv_pd(vfy, vay, far_max);
    v0z = _mm256_blendv_pd(vfz, vaz, far_max);
    v1x = _mm256_blendv_pd(vax, vbx, far_max);
    v1y = _mm256_blendv_pd(vay, vby, far_max);
    v1z = _mm256_blendv_pd(vaz, vbz, far_max);
    v2x = _mm256_blendv_pd(vbx, vfx, far_max);
    v2y = _mm256_blendv_pd(vby, vfy, far_max);
    v2z = _mm256_blendv_pd(vbz, vfz, far_max);

    const __m256d ordered = _mm256_and_pd(_mm256_cmp_pd(l0, l1, _CMP_LE_OQ), _mm256_cmp_pd(l1, l2, _CMP_LE_OQ));
    const __m256d good = _mm256_and_pd(_mm256_and_pd(s_ok, p_ok),
                                       _mm256_and_pd(_mm256_and_pd(off_ok, bn_ok), _mm256_and_pd(u_ok, ordered)));
    return (~_mm256_movemask_pd(good)) & 0xf;
}
#endif

} // namespace detail

// Eigenvalues only of a symmetric d x d matrix (d <= 3), ascending.
template<class T> VCR_EIGEN_HD inline void symmetric_eigenvalues(const T* a, int d, T* values) {
    if (d == 1) {
        values[0] = a[0];
        return;
    }
#ifndef __CUDA_ARCH__
    if (d == 2) {
        double vals[2];
        if (detail::symmetric_eigen_2x2_double(double(a[0]), double(a[1]), double(a[3]), vals, nullptr)) {
            values[0] = T(vals[0]); values[1] = T(vals[1]);
            return;
        }
    } else if (d == 3) {
        double vals[3];
        if (detail::symmetric_eigen_3x3_double(double(a[0]), double(a[1]), double(a[2]),
                                               double(a[4]), double(a[5]), double(a[8]), vals, nullptr)) {
            values[0] = T(vals[0]); values[1] = T(vals[1]); values[2] = T(vals[2]);
            return;
        }
    }
#endif
    T copy[9], vectors[9];
    for (int i = 0; i < d * d; ++i) copy[i] = a[i];
    detail::symmetric_eigen_jacobi(copy, d, values, vectors);
}

// Eigen-decomposition of a symmetric d x d matrix (d <= 3).
// Ascending values; vectors are columns, sign-normalized so the largest
// magnitude component is positive.
template<class T> VCR_EIGEN_HD inline void symmetric_eigen(T* a, int d, T* values, T* vectors) {
    if (d == 1) {
        values[0] = a[0];
        vectors[0] = T(1);
        return;
    }
#ifndef __CUDA_ARCH__
    if (d == 2) {
        double vals[2], vecs[4];
        if (detail::symmetric_eigen_2x2_double(double(a[0]), double(a[1]), double(a[3]), vals, vecs)) {
            values[0] = T(vals[0]); values[1] = T(vals[1]);
            for (int i = 0; i < 4; ++i) vectors[i] = T(vecs[i]);
            detail::normalize_vector_signs(vectors, 2);
            return;
        }
    } else if (d == 3) {
        double vals[3], vecs[9];
        if (detail::symmetric_eigen_3x3_double(double(a[0]), double(a[1]), double(a[2]),
                                               double(a[4]), double(a[5]), double(a[8]), vals, vecs)) {
            values[0] = T(vals[0]); values[1] = T(vals[1]); values[2] = T(vals[2]);
            for (int i = 0; i < 9; ++i) vectors[i] = T(vecs[i]);
            detail::normalize_vector_signs(vectors, 3);
            return;
        }
    }
#endif
    detail::symmetric_eigen_jacobi(a, d, values, vectors);
}

} // namespace vcr::math
#undef VCR_EIGEN_HD
