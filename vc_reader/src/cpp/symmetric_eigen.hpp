#pragma once
#include <cmath>
#ifdef __CUDACC__
#define VCR_EIGEN_HD __host__ __device__
#else
#define VCR_EIGEN_HD
#endif
namespace vcr::math {
namespace eigen_detail {
template<class T> VCR_EIGEN_HD inline void sign_normalize(T* vectors, int d) {
    for (int j = 0; j < d; ++j) {
        int largest = 0;
        T best = std::fabs(vectors[j]);
        for (int k = 1; k < d; ++k) {
            const T v = std::fabs(vectors[k * d + j]);
            if (v > best) { best = v; largest = k; }
        }
        if (vectors[largest * d + j] < T(0))
            for (int k = 0; k < d; ++k) vectors[k * d + j] = -vectors[k * d + j];
    }
}

template<class T> VCR_EIGEN_HD inline void eigen_2x2_scaled(T s00, T s01, T s11, T& l0, T& l1, T& c, T& s) {
    if (s01 == T(0)) {
        l0 = s00; l1 = s11; c = T(1); s = T(0);
    } else {
        const T diff = s11 - s00;
        const T h = std::sqrt(diff * diff + T(4) * s01 * s01);
        const T tt = (T(2) * s01) / (diff >= T(0) ? diff + h : diff - h);
        c = T(1) / std::sqrt(tt * tt + T(1));
        s = tt * c;
        l0 = s00 - tt * s01;
        l1 = s11 + tt * s01;
    }
}

template<class T> VCR_EIGEN_HD inline void sort_diagonal_3(T* values, T* vectors) {
    for (int i = 0; i < 3; ++i) for (int j = i + 1; j < 3; ++j) if (values[j] < values[i]) {
        const T tmp = values[i]; values[i] = values[j]; values[j] = tmp;
        for (int k = 0; k < 3; ++k) {
            const T x = vectors[k * 3 + i]; vectors[k * 3 + i] = vectors[k * 3 + j]; vectors[k * 3 + j] = x;
        }
    }
}
} // namespace eigen_detail

// Ascending eigenvalues of a symmetric d x d matrix (d <= 3) without eigenvectors.
template<class T> VCR_EIGEN_HD inline void symmetric_eigenvalues(const T* a, int d, T* values) {
    if (d == 1) { values[0] = a[0]; return; }
    if (d == 2) {
        const T a00 = a[0], a01 = a[1], a11 = a[3];
        const T scale = std::fmax(std::fmax(std::fabs(a00), std::fabs(a11)), std::fabs(a01));
        if (scale == T(0)) { values[0] = values[1] = T(0); return; }
        const T inv_s = T(1) / scale;
        const T s00 = a00 * inv_s, s01 = a01 * inv_s, s11 = a11 * inv_s;
        T l0 = s00, l1 = s11;
        if (s01 != T(0)) {
            const T diff = s11 - s00;
            const T h = std::sqrt(diff * diff + T(4) * s01 * s01);
            const T tt = (T(2) * s01) / (diff >= T(0) ? diff + h : diff - h);
            l0 = s00 - tt * s01;
            l1 = s11 + tt * s01;
        }
        if (l1 < l0) { const T tmp = l0; l0 = l1; l1 = tmp; }
        values[0] = l0 * scale; values[1] = l1 * scale;
        return;
    }
    if constexpr (sizeof(T) == 4) {
        // FP32 Eberly eigenvalues-only: keeps condition number 1/9 near r = +-1
        // without promoting to FP64.
        const T a00 = a[0], a01 = a[1], a02 = a[2], a11 = a[4], a12 = a[5], a22 = a[8];
        const T max_diag = std::fmax(std::fabs(a00), std::fmax(std::fabs(a11), std::fabs(a22)));
        const T max_off = std::fmax(std::fabs(a01), std::fmax(std::fabs(a02), std::fabs(a12)));
        const T scale = std::fmax(max_diag, max_off);
        if (scale == T(0)) { values[0] = values[1] = values[2] = T(0); return; }
        const T inv_s = T(1) / scale;
        const T s00 = a00 * inv_s, s01 = a01 * inv_s, s02 = a02 * inv_s;
        const T s11 = a11 * inv_s, s12 = a12 * inv_s, s22 = a22 * inv_s;
        const T p1 = s01 * s01 + s02 * s02 + s12 * s12;
        if (p1 == T(0)) {
            T v0 = a00, v1 = a11, v2 = a22;
            if (v0 > v1) { const T t = v0; v0 = v1; v1 = t; }
            if (v1 > v2) { const T t = v1; v1 = v2; v2 = t; }
            if (v0 > v1) { const T t = v0; v0 = v1; v1 = t; }
            values[0] = v0; values[1] = v1; values[2] = v2;
            return;
        }
        const T q = (s00 + s11 + s22) * (T(1) / T(3));
        const T b00 = s00 - q, b11 = s11 - q, b22 = s22 - q;
        const T p2 = b00 * b00 + b11 * b11 + b22 * b22 + T(2) * p1;
        const T p = std::sqrt(p2 * (T(1) / T(6)));
        if (p == T(0)) { values[0] = values[1] = values[2] = q * scale; return; }
        const T ip = T(1) / p;
        const T c00 = b00 * ip, c11 = b11 * ip, c22 = b22 * ip;
        const T c01 = s01 * ip, c02 = s02 * ip, c12 = s12 * ip;
        T half_det = T(0.5) * (c00 * (c11 * c22 - c12 * c12)
                             - c01 * (c01 * c22 - c12 * c02)
                             + c02 * (c01 * c12 - c11 * c02));
        if (half_det < T(-1)) half_det = T(-1);
        else if (half_det > T(1)) half_det = T(1);
        const T angle = std::acos(half_det) * (T(1) / T(3));
        constexpr T two_thirds_pi = T(2.0943951023931954923);
        const T c_ext = T(2) * (half_det >= T(0) ? std::cos(angle) : std::cos(angle + two_thirds_pi));
        const T r0x = c00 - c_ext, r0y = c01,         r0z = c02;
        const T r1x = c01,         r1y = c11 - c_ext, r1z = c12;
        const T r2x = c02,         r2y = c12,         r2z = c22 - c_ext;
        const T x01x = r0y * r1z - r0z * r1y, x01y = r0z * r1x - r0x * r1z, x01z = r0x * r1y - r0y * r1x;
        const T x02x = r0y * r2z - r0z * r2y, x02y = r0z * r2x - r0x * r2z, x02z = r0x * r2y - r0y * r2x;
        const T x12x = r1y * r2z - r1z * r2y, x12y = r1z * r2x - r1x * r2z, x12z = r1x * r2y - r1y * r2x;
        const T d01 = x01x * x01x + x01y * x01y + x01z * x01z;
        const T d02 = x02x * x02x + x02y * x02y + x02z * x02z;
        const T d12 = x12x * x12x + x12y * x12y + x12z * x12z;
        T vx = x01x, vy = x01y, vz = x01z, dmax = d01;
        if (d02 > dmax) { dmax = d02; vx = x02x; vy = x02y; vz = x02z; }
        if (d12 > dmax) { dmax = d12; vx = x12x; vy = x12y; vz = x12z; }
        if (dmax == T(0)) { values[0] = values[1] = values[2] = q * scale; return; }
        const T inv_v = T(1) / std::sqrt(dmax);
        vx *= inv_v; vy *= inv_v; vz *= inv_v;
        T u0x, u0y, u0z;
        if (std::fabs(vx) > std::fabs(vy)) {
            const T inv_u = T(1) / std::sqrt(vx * vx + vz * vz);
            u0x = -vz * inv_u; u0y = T(0); u0z = vx * inv_u;
        } else {
            const T inv_u = T(1) / std::sqrt(vy * vy + vz * vz);
            u0x = T(0); u0y = vz * inv_u; u0z = -vy * inv_u;
        }
        const T u1x = vy * u0z - vz * u0y, u1y = vz * u0x - vx * u0z, u1z = vx * u0y - vy * u0x;
        const T m00 = u0x * (s00 * u0x + s01 * u0y + s02 * u0z) + u0y * (s01 * u0x + s11 * u0y + s12 * u0z) + u0z * (s02 * u0x + s12 * u0y + s22 * u0z);
        const T m01 = u0x * (s00 * u1x + s01 * u1y + s02 * u1z) + u0y * (s01 * u1x + s11 * u1y + s12 * u1z) + u0z * (s02 * u1x + s12 * u1y + s22 * u1z);
        const T m11 = u1x * (s00 * u1x + s01 * u1y + s02 * u1z) + u1y * (s01 * u1x + s11 * u1y + s12 * u1z) + u1z * (s02 * u1x + s12 * u1y + s22 * u1z);
        T l0 = m00, l1 = m11;
        if (m01 != T(0)) {
            const T diff = m11 - m00;
            const T h = std::sqrt(diff * diff + T(4) * m01 * m01);
            const T tt = (T(2) * m01) / (diff >= T(0) ? diff + h : diff - h);
            l0 = m00 - tt * m01;
            l1 = m11 + tt * m01;
        }
        const T e_ext = vx * (s00 * vx + s01 * vy + s02 * vz) + vy * (s01 * vx + s11 * vy + s12 * vz) + vz * (s02 * vx + s12 * vy + s22 * vz);
        T v0 = l0 * scale, v1 = l1 * scale, v2 = e_ext * scale;
        if (v0 > v1) { const T t = v0; v0 = v1; v1 = t; }
        if (v1 > v2) { const T t = v1; v1 = v2; v2 = t; }
        if (v0 > v1) { const T t = v0; v0 = v1; v1 = t; }
        values[0] = v0; values[1] = v1; values[2] = v2;
        return;
    }
    const double a00 = double(a[0]), a01 = double(a[1]), a02 = double(a[2]);
    const double a11 = double(a[4]), a12 = double(a[5]), a22 = double(a[8]);
    const double max_diag = std::fmax(std::fabs(a00), std::fmax(std::fabs(a11), std::fabs(a22)));
    const double max_off = std::fmax(std::fabs(a01), std::fmax(std::fabs(a02), std::fabs(a12)));
    const double scale = std::fmax(max_diag, max_off);
    if (scale == 0.0) { values[0] = values[1] = values[2] = T(0); return; }
    const double inv_s = 1.0 / scale;
    const double s00 = a00 * inv_s, s01 = a01 * inv_s, s02 = a02 * inv_s;
    const double s11 = a11 * inv_s, s12 = a12 * inv_s, s22 = a22 * inv_s;
    const double p1 = s01 * s01 + s02 * s02 + s12 * s12;
    if (p1 == 0.0) {
        double v0 = a00, v1 = a11, v2 = a22;
        if (v0 > v1) { const double t = v0; v0 = v1; v1 = t; }
        if (v1 > v2) { const double t = v1; v1 = v2; v2 = t; }
        if (v0 > v1) { const double t = v0; v0 = v1; v1 = t; }
        values[0] = T(v0); values[1] = T(v1); values[2] = T(v2);
        return;
    }
    const double q = (s00 + s11 + s22) * (1.0 / 3.0);
    const double b00 = s00 - q, b11 = s11 - q, b22 = s22 - q;
    const double p2 = b00 * b00 + b11 * b11 + b22 * b22 + 2.0 * p1;
    const double p = std::sqrt(p2 * (1.0 / 6.0));
    if (p == 0.0) { values[0] = values[1] = values[2] = T(q * scale); return; }
    const double ip = 1.0 / p;
    const double c00 = b00 * ip, c11 = b11 * ip, c22 = b22 * ip;
    const double c01 = s01 * ip, c02 = s02 * ip, c12 = s12 * ip;
    double r = 0.5 * (c00 * (c11 * c22 - c12 * c12)
                    - c01 * (c01 * c22 - c12 * c02)
                    + c02 * (c01 * c12 - c11 * c02));
    if (r < -1.0) r = -1.0;
    else if (r > 1.0) r = 1.0;
    const double phi = std::acos(r) * (1.0 / 3.0);
    double sn, cs;
#ifdef __CUDA_ARCH__
    sincos(phi, &sn, &cs);
#else
    cs = std::cos(phi); sn = std::sin(phi);
#endif
    constexpr double sqrt3 = 1.7320508075688772935274463415059;
    const double e2 = q + 2.0 * p * cs;
    const double e0 = q + p * (-cs - sqrt3 * sn);
    const double e1 = 3.0 * q - e0 - e2;
    values[0] = T(e0 * scale); values[1] = T(e1 * scale); values[2] = T(e2 * scale);
}

// Analytic eigen-decomposition of a symmetric d x d matrix (d <= 3).
// Ascending values; vectors are columns, sign-normalized so the largest
// magnitude component is positive.
template<class T> VCR_EIGEN_HD inline void symmetric_eigen(T* a, int d, T* values, T* vectors) {
    if (d == 1) {
        values[0] = a[0]; vectors[0] = T(1);
        return;
    }
    if (d == 2) {
        const T a00 = a[0], a01 = a[1], a11 = a[3];
        const T scale = std::fmax(std::fmax(std::fabs(a00), std::fabs(a11)), std::fabs(a01));
        if (scale == T(0)) {
            values[0] = values[1] = T(0);
            vectors[0] = T(1); vectors[1] = T(0);
            vectors[2] = T(0); vectors[3] = T(1);
            return;
        }
        const T inv_s = T(1) / scale;
        T l0, l1, c, s;
        eigen_detail::eigen_2x2_scaled(a00 * inv_s, a01 * inv_s, a11 * inv_s, l0, l1, c, s);
        T v00 = c, v10 = -s, v01 = s, v11 = c;
        if (l1 < l0) {
            const T tmp = l0; l0 = l1; l1 = tmp;
            v00 = s; v10 = c; v01 = c; v11 = -s;
        }
        values[0] = l0 * scale; values[1] = l1 * scale;
        vectors[0] = v00; vectors[1] = v01;
        vectors[2] = v10; vectors[3] = v11;
        eigen_detail::sign_normalize(vectors, 2);
        return;
    }

    // d == 3: Eberly's robust solver on normalized traceless C = (S - q I) / p
    // for the best-separated extreme eigenpair, then exact 2x2 projection of S
    // onto its orthogonal complement.
    const T a00 = a[0], a01 = a[1], a02 = a[2], a11 = a[4], a12 = a[5], a22 = a[8];
    const T max_diag = std::fmax(std::fabs(a00), std::fmax(std::fabs(a11), std::fabs(a22)));
    const T max_off = std::fmax(std::fabs(a01), std::fmax(std::fabs(a02), std::fabs(a12)));
    const T scale = std::fmax(max_diag, max_off);
    if (scale == T(0)) {
        values[0] = values[1] = values[2] = T(0);
        vectors[0] = T(1); vectors[1] = T(0); vectors[2] = T(0);
        vectors[3] = T(0); vectors[4] = T(1); vectors[5] = T(0);
        vectors[6] = T(0); vectors[7] = T(0); vectors[8] = T(1);
        return;
    }
    const T inv_s = T(1) / scale;
    const T s00 = a00 * inv_s, s01 = a01 * inv_s, s02 = a02 * inv_s;
    const T s11 = a11 * inv_s, s12 = a12 * inv_s, s22 = a22 * inv_s;
    const T p1 = s01 * s01 + s02 * s02 + s12 * s12;
    if (p1 == T(0)) {
        values[0] = a00; values[1] = a11; values[2] = a22;
        vectors[0] = T(1); vectors[1] = T(0); vectors[2] = T(0);
        vectors[3] = T(0); vectors[4] = T(1); vectors[5] = T(0);
        vectors[6] = T(0); vectors[7] = T(0); vectors[8] = T(1);
        eigen_detail::sort_diagonal_3(values, vectors);
        return;
    }
    const T q = (s00 + s11 + s22) * (T(1) / T(3));
    const T b00 = s00 - q, b11 = s11 - q, b22 = s22 - q;
    const T p2 = b00 * b00 + b11 * b11 + b22 * b22 + T(2) * p1;
    const T p = std::sqrt(p2 * (T(1) / T(6)));
    if (p == T(0)) {
        values[0] = values[1] = values[2] = q * scale;
        vectors[0] = T(1); vectors[1] = T(0); vectors[2] = T(0);
        vectors[3] = T(0); vectors[4] = T(1); vectors[5] = T(0);
        vectors[6] = T(0); vectors[7] = T(0); vectors[8] = T(1);
        return;
    }
    const T ip = T(1) / p;
    const T c00 = b00 * ip, c11 = b11 * ip, c22 = b22 * ip;
    const T c01 = s01 * ip, c02 = s02 * ip, c12 = s12 * ip;
    const T detB = c00 * (c11 * c22 - c12 * c12)
                 - c01 * (c01 * c22 - c12 * c02)
                 + c02 * (c01 * c12 - c11 * c02);
    T half_det = detB * T(0.5);
    if (half_det < T(-1)) half_det = T(-1);
    else if (half_det > T(1)) half_det = T(1);
    const T angle = std::acos(half_det) * (T(1) / T(3));
    constexpr T two_thirds_pi = T(2.0943951023931954923084289221863);
    const bool pick_max = half_det >= T(0);
    const T c_ext = T(2) * (pick_max ? std::cos(angle) : std::cos(angle + two_thirds_pi));

    const T r0x = c00 - c_ext, r0y = c01,         r0z = c02;
    const T r1x = c01,         r1y = c11 - c_ext, r1z = c12;
    const T r2x = c02,         r2y = c12,         r2z = c22 - c_ext;

    const T x01x = r0y * r1z - r0z * r1y, x01y = r0z * r1x - r0x * r1z, x01z = r0x * r1y - r0y * r1x;
    const T x02x = r0y * r2z - r0z * r2y, x02y = r0z * r2x - r0x * r2z, x02z = r0x * r2y - r0y * r2x;
    const T x12x = r1y * r2z - r1z * r2y, x12y = r1z * r2x - r1x * r2z, x12z = r1x * r2y - r1y * r2x;

    const T d01 = x01x * x01x + x01y * x01y + x01z * x01z;
    const T d02 = x02x * x02x + x02y * x02y + x02z * x02z;
    const T d12 = x12x * x12x + x12y * x12y + x12z * x12z;

    T vx = x01x, vy = x01y, vz = x01z, dmax = d01;
    if (d02 > dmax) { dmax = d02; vx = x02x; vy = x02y; vz = x02z; }
    if (d12 > dmax) { dmax = d12; vx = x12x; vy = x12y; vz = x12z; }
    if (dmax == T(0)) {
        values[0] = values[1] = values[2] = q * scale;
        vectors[0] = T(1); vectors[1] = T(0); vectors[2] = T(0);
        vectors[3] = T(0); vectors[4] = T(1); vectors[5] = T(0);
        vectors[6] = T(0); vectors[7] = T(0); vectors[8] = T(1);
        return;
    }
    const T inv_v = T(1) / std::sqrt(dmax);
    vx *= inv_v; vy *= inv_v; vz *= inv_v;

    T u0x, u0y, u0z;
    if (std::fabs(vx) > std::fabs(vy)) {
        const T inv_u = T(1) / std::sqrt(vx * vx + vz * vz);
        u0x = -vz * inv_u; u0y = T(0); u0z = vx * inv_u;
    } else {
        const T inv_u = T(1) / std::sqrt(vy * vy + vz * vz);
        u0x = T(0); u0y = vz * inv_u; u0z = -vy * inv_u;
    }
    const T u1x = vy * u0z - vz * u0y;
    const T u1y = vz * u0x - vx * u0z;
    const T u1z = vx * u0y - vy * u0x;

    const T su0x = s00 * u0x + s01 * u0y + s02 * u0z;
    const T su0y = s01 * u0x + s11 * u0y + s12 * u0z;
    const T su0z = s02 * u0x + s12 * u0y + s22 * u0z;
    const T su1x = s00 * u1x + s01 * u1y + s02 * u1z;
    const T su1y = s01 * u1x + s11 * u1y + s12 * u1z;
    const T su1z = s02 * u1x + s12 * u1y + s22 * u1z;

    const T m00 = u0x * su0x + u0y * su0y + u0z * su0z;
    const T m01 = u0x * su1x + u0y * su1y + u0z * su1z;
    const T m11 = u1x * su1x + u1y * su1y + u1z * su1z;

    T l0, l1, cs, sn;
    eigen_detail::eigen_2x2_scaled(m00, m01, m11, l0, l1, cs, sn);
    T w0x = cs * u0x - sn * u1x, w0y = cs * u0y - sn * u1y, w0z = cs * u0z - sn * u1z;
    T w1x = sn * u0x + cs * u1x, w1y = sn * u0y + cs * u1y, w1z = sn * u0z + cs * u1z;
    if (l1 < l0) {
        T t = l0; l0 = l1; l1 = t;
        t = w0x; w0x = w1x; w1x = t;
        t = w0y; w0y = w1y; w1y = t;
        t = w0z; w0z = w1z; w1z = t;
    }

    const T svx = s00 * vx + s01 * vy + s02 * vz;
    const T svy = s01 * vx + s11 * vy + s12 * vz;
    const T svz = s02 * vx + s12 * vy + s22 * vz;
    const T e_ext = vx * svx + vy * svy + vz * svz;

    if (pick_max) {
        values[0] = l0 * scale; values[1] = l1 * scale; values[2] = e_ext * scale;
        vectors[0] = w0x; vectors[1] = w1x; vectors[2] = vx;
        vectors[3] = w0y; vectors[4] = w1y; vectors[5] = vy;
        vectors[6] = w0z; vectors[7] = w1z; vectors[8] = vz;
    } else {
        values[0] = e_ext * scale; values[1] = l0 * scale; values[2] = l1 * scale;
        vectors[0] = vx; vectors[1] = w0x; vectors[2] = w1x;
        vectors[3] = vy; vectors[4] = w0y; vectors[5] = w1y;
        vectors[6] = vz; vectors[7] = w0z; vectors[8] = w1z;
    }
    eigen_detail::sort_diagonal_3(values, vectors);
    eigen_detail::sign_normalize(vectors, 3);
}
}
#undef VCR_EIGEN_HD
