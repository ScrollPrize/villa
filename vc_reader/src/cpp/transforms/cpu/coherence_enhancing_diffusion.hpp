#pragma once
#include "../shared/coherence_enhancing_diffusion.hpp"

namespace vcr::transforms {
namespace diffusion_detail {

#if !defined(__CUDACC__)
inline double ced_delta_rate(double gap, double lambda, double exponent, double one_minus_alpha) {
    if (!(gap > 0.0)) return 0.0;
    const double ratio = lambda / gap;
    double p;
    if (exponent == 2.0) p = ratio * ratio;
    else if (exponent == 1.0) p = ratio;
    else p = std::pow(ratio, exponent);
    return one_minus_alpha * std::exp(-p);
}

#if defined(VCR_EIGEN_HAVE_AVX2)
template<class T>
VCR_EIGEN_AVX2_ATTR inline void diffusion_tensor_slice_3d_avx2(
    const T* const* comp, T* d00_out, T* d01_out, T* d02_out, T* d11_out, T* d12_out, T* d22_out,
    std::size_t n, double lambda, double exponent, double alpha) {
    const double one_minus_alpha = 1.0 - alpha;
    const __m256d v_alpha = _mm256_set1_pd(alpha);

    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m256d a00 = vcr::math::detail::load4_pd(comp[0] + i);
        const __m256d a01 = vcr::math::detail::load4_pd(comp[1] + i);
        const __m256d a02 = vcr::math::detail::load4_pd(comp[2] + i);
        const __m256d a11 = vcr::math::detail::load4_pd(comp[3] + i);
        const __m256d a12 = vcr::math::detail::load4_pd(comp[4] + i);
        const __m256d a22 = vcr::math::detail::load4_pd(comp[5] + i);
        __m256d l0, l1, l2, v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z;
        const int fb = vcr::math::detail::eigen_3x3_4_avx2(
            a00, a01, a02, a11, a12, a22,
            l0, l1, l2, v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z);

        const __m256d g0 = _mm256_sub_pd(l2, l0);
        const __m256d g1 = _mm256_sub_pd(l2, l1);
        __m256d dr0, dr1;
        if (exponent == 2.0 || exponent == 1.0) {
            const __m256d zero = _mm256_setzero_pd();
            const __m256d one = _mm256_set1_pd(1.0);
            const __m256d v_lam = _mm256_set1_pd(lambda);
            const __m256d v_oma = _mm256_set1_pd(one_minus_alpha);
            const __m256d pos0 = _mm256_cmp_pd(g0, zero, _CMP_GT_OQ);
            const __m256d pos1 = _mm256_cmp_pd(g1, zero, _CMP_GT_OQ);
            const __m256d r0 = _mm256_div_pd(v_lam, _mm256_blendv_pd(one, g0, pos0));
            const __m256d r1 = _mm256_div_pd(v_lam, _mm256_blendv_pd(one, g1, pos1));
            const __m256d arg0 = (exponent == 2.0) ? _mm256_mul_pd(r0, r0) : r0;
            const __m256d arg1 = (exponent == 2.0) ? _mm256_mul_pd(r1, r1) : r1;
            dr0 = _mm256_and_pd(pos0, _mm256_mul_pd(v_oma, vcr::math::detail::exp_neg_pd_avx2(arg0)));
            dr1 = _mm256_and_pd(pos1, _mm256_mul_pd(v_oma, vcr::math::detail::exp_neg_pd_avx2(arg1)));
        } else {
            alignas(32) double g0_a[4], g1_a[4], dr0_a[4], dr1_a[4];
            _mm256_store_pd(g0_a, g0);
            _mm256_store_pd(g1_a, g1);
            for (int lane = 0; lane < 4; ++lane) {
                dr0_a[lane] = ced_delta_rate(g0_a[lane], lambda, exponent, one_minus_alpha);
                dr1_a[lane] = ced_delta_rate(g1_a[lane], lambda, exponent, one_minus_alpha);
            }
            dr0 = _mm256_load_pd(dr0_a);
            dr1 = _mm256_load_pd(dr1_a);
        }
        const __m256d r0x = _mm256_mul_pd(dr0, v0x), r0y = _mm256_mul_pd(dr0, v0y), r0z = _mm256_mul_pd(dr0, v0z);
        const __m256d r1x = _mm256_mul_pd(dr1, v1x), r1y = _mm256_mul_pd(dr1, v1y), r1z = _mm256_mul_pd(dr1, v1z);

        // D = alpha * I + dr0 * v0*v0^T + dr1 * v1*v1^T
        vcr::math::detail::store4_pd(d00_out + i, _mm256_add_pd(v_alpha, _mm256_add_pd(_mm256_mul_pd(r0x, v0x), _mm256_mul_pd(r1x, v1x))));
        vcr::math::detail::store4_pd(d01_out + i, _mm256_add_pd(_mm256_mul_pd(r0x, v0y), _mm256_mul_pd(r1x, v1y)));
        vcr::math::detail::store4_pd(d02_out + i, _mm256_add_pd(_mm256_mul_pd(r0x, v0z), _mm256_mul_pd(r1x, v1z)));
        vcr::math::detail::store4_pd(d11_out + i, _mm256_add_pd(v_alpha, _mm256_add_pd(_mm256_mul_pd(r0y, v0y), _mm256_mul_pd(r1y, v1y))));
        vcr::math::detail::store4_pd(d12_out + i, _mm256_add_pd(_mm256_mul_pd(r0y, v0z), _mm256_mul_pd(r1y, v1z)));
        vcr::math::detail::store4_pd(d22_out + i, _mm256_add_pd(v_alpha, _mm256_add_pd(_mm256_mul_pd(r0z, v0z), _mm256_mul_pd(r1z, v1z))));

        if (fb) {
            for (int lane = 0; lane < 4; ++lane) {
                if (!(fb & (1 << lane))) continue;
                const std::size_t idx = i + std::size_t(lane);
                double vals[3], vecs[9];
                if (!vcr::math::detail::symmetric_eigen_3x3_double(
                        double(comp[0][idx]), double(comp[1][idx]), double(comp[2][idx]),
                        double(comp[3][idx]), double(comp[4][idx]), double(comp[5][idx]), vals, vecs)) {
                    double m[9] = {double(comp[0][idx]), double(comp[1][idx]), double(comp[2][idx]),
                                   double(comp[1][idx]), double(comp[3][idx]), double(comp[4][idx]),
                                   double(comp[2][idx]), double(comp[4][idx]), double(comp[5][idx])};
                    vcr::math::detail::symmetric_eigen_jacobi(m, 3, vals, vecs);
                }
                const double d0 = ced_delta_rate(vals[2] - vals[0], lambda, exponent, one_minus_alpha);
                const double d1 = ced_delta_rate(vals[2] - vals[1], lambda, exponent, one_minus_alpha);
                d00_out[idx] = T(alpha + d0 * vecs[0] * vecs[0] + d1 * vecs[1] * vecs[1]);
                d01_out[idx] = T(d0 * vecs[0] * vecs[3] + d1 * vecs[1] * vecs[4]);
                d02_out[idx] = T(d0 * vecs[0] * vecs[6] + d1 * vecs[1] * vecs[7]);
                d11_out[idx] = T(alpha + d0 * vecs[3] * vecs[3] + d1 * vecs[4] * vecs[4]);
                d12_out[idx] = T(d0 * vecs[3] * vecs[6] + d1 * vecs[4] * vecs[7]);
                d22_out[idx] = T(alpha + d0 * vecs[6] * vecs[6] + d1 * vecs[7] * vecs[7]);
            }
        }
    }
    for (; i < n; ++i) {
        double vals[3], vecs[9];
        if (!vcr::math::detail::symmetric_eigen_3x3_double(
                double(comp[0][i]), double(comp[1][i]), double(comp[2][i]),
                double(comp[3][i]), double(comp[4][i]), double(comp[5][i]), vals, vecs)) {
            double m[9] = {double(comp[0][i]), double(comp[1][i]), double(comp[2][i]),
                           double(comp[1][i]), double(comp[3][i]), double(comp[4][i]),
                           double(comp[2][i]), double(comp[4][i]), double(comp[5][i])};
            vcr::math::detail::symmetric_eigen_jacobi(m, 3, vals, vecs);
        }
        const double d0 = ced_delta_rate(vals[2] - vals[0], lambda, exponent, one_minus_alpha);
        const double d1 = ced_delta_rate(vals[2] - vals[1], lambda, exponent, one_minus_alpha);
        d00_out[i] = T(alpha + d0 * vecs[0] * vecs[0] + d1 * vecs[1] * vecs[1]);
        d01_out[i] = T(d0 * vecs[0] * vecs[3] + d1 * vecs[1] * vecs[4]);
        d02_out[i] = T(d0 * vecs[0] * vecs[6] + d1 * vecs[1] * vecs[7]);
        d11_out[i] = T(alpha + d0 * vecs[3] * vecs[3] + d1 * vecs[4] * vecs[4]);
        d12_out[i] = T(d0 * vecs[3] * vecs[6] + d1 * vecs[4] * vecs[7]);
        d22_out[i] = T(alpha + d0 * vecs[6] * vecs[6] + d1 * vecs[7] * vecs[7]);
    }
}

VCR_EIGEN_AVX2_ATTR inline void ced_flux_update_slice_3d_avx2_f32(
    const float* in_z, const float* in_zn,
    const float* d00, const float* d01, const float* d02,
    const float* d11, const float* d12, const float* d22,
    const float* prev_fz, float* cur_fz, float* prev_fy, float* out_z,
    std::size_t ny, std::size_t nx, bool has_z_next, bool has_z_prev, float dt) {
    const __m256 zero = _mm256_setzero_ps();
    const __m256 v_dt = _mm256_set1_ps(dt);
    const std::size_t x_vec_end = (nx > 0) ? (nx - 1) : 0;

    for (std::size_t y = 0; y < ny; ++y) {
        const bool has_y_next = (y + 1 < ny), has_y_prev = (y > 0);
        const std::size_t row = y * nx;
        __m256 carry = zero;
        std::size_t x = 0;
        for (; x + 8 <= x_vec_end; x += 8) {
            const std::size_t p = row + x;
            const __m256 u = _mm256_loadu_ps(in_z + p);
            const __m256 gz = has_z_next ? _mm256_sub_ps(_mm256_loadu_ps(in_zn + p), u) : zero;
            const __m256 gy = has_y_next ? _mm256_sub_ps(_mm256_loadu_ps(in_z + p + nx), u) : zero;
            const __m256 gx = _mm256_sub_ps(_mm256_loadu_ps(in_z + p + 1), u);
            const __m256 v01 = _mm256_loadu_ps(d01 + p);
            const __m256 v02 = _mm256_loadu_ps(d02 + p);
            const __m256 v12 = _mm256_loadu_ps(d12 + p);
            const __m256 fz = has_z_next
                ? _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(d00 + p), gz), _mm256_mul_ps(v01, gy)), _mm256_mul_ps(v02, gx))
                : zero;
            const __m256 fy = has_y_next
                ? _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(v01, gz), _mm256_mul_ps(_mm256_loadu_ps(d11 + p), gy)), _mm256_mul_ps(v12, gx))
                : zero;
            const __m256 fx = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(v02, gz), _mm256_mul_ps(v12, gy)), _mm256_mul_ps(_mm256_loadu_ps(d22 + p), gx));

            const __m256 lo_hi = _mm256_permute2f128_ps(carry, fx, 0x21);
            const __m256 prev_fx = _mm256_castsi256_ps(_mm256_alignr_epi8(_mm256_castps_si256(fx), _mm256_castps_si256(lo_hi), 12));
            carry = fx;

            __m256 div = _mm256_add_ps(_mm256_add_ps(fz, fy), fx);
            if (has_z_prev) div = _mm256_sub_ps(div, _mm256_loadu_ps(prev_fz + p));
            if (has_y_prev) div = _mm256_sub_ps(div, _mm256_loadu_ps(prev_fy + x));
            div = _mm256_sub_ps(div, prev_fx);
            _mm256_storeu_ps(out_z + p, _mm256_add_ps(u, _mm256_mul_ps(v_dt, div)));
            _mm256_storeu_ps(cur_fz + p, fz);
            _mm256_storeu_ps(prev_fy + x, fy);
        }
        float prev_fx_s = 0.0f;
        if (x > 0) {
            const __m128 hi = _mm256_extractf128_ps(carry, 1);
            prev_fx_s = _mm_cvtss_f32(_mm_shuffle_ps(hi, hi, 3));
        }
        for (; x < nx; ++x) {
            const std::size_t p = row + x;
            const float u = in_z[p];
            const float gz = has_z_next ? (in_zn[p] - u) : 0.0f;
            const float gy = has_y_next ? (in_z[p + nx] - u) : 0.0f;
            const float gx = (x + 1 < nx) ? (in_z[p + 1] - u) : 0.0f;
            const float fz = has_z_next ? (d00[p] * gz + d01[p] * gy + d02[p] * gx) : 0.0f;
            const float fy = has_y_next ? (d01[p] * gz + d11[p] * gy + d12[p] * gx) : 0.0f;
            const float fx = (x + 1 < nx) ? (d02[p] * gz + d12[p] * gy + d22[p] * gx) : 0.0f;
            float div = fz + fy + fx;
            if (has_z_prev) div -= prev_fz[p];
            if (has_y_prev) div -= prev_fy[x];
            if (x > 0) div -= prev_fx_s;
            out_z[p] = u + dt * div;
            cur_fz[p] = fz;
            prev_fy[x] = fy;
            prev_fx_s = fx;
        }
    }
}

VCR_EIGEN_AVX2_ATTR inline void ced_flux_update_slice_3d_avx2_f64(
    const double* in_z, const double* in_zn,
    const double* d00, const double* d01, const double* d02,
    const double* d11, const double* d12, const double* d22,
    const double* prev_fz, double* cur_fz, double* prev_fy, double* out_z,
    std::size_t ny, std::size_t nx, bool has_z_next, bool has_z_prev, double dt) {
    const __m256d zero = _mm256_setzero_pd();
    const __m256d v_dt = _mm256_set1_pd(dt);
    const std::size_t x_vec_end = (nx > 0) ? (nx - 1) : 0;

    for (std::size_t y = 0; y < ny; ++y) {
        const bool has_y_next = (y + 1 < ny), has_y_prev = (y > 0);
        const std::size_t row = y * nx;
        __m256d carry = zero;
        std::size_t x = 0;
        for (; x + 4 <= x_vec_end; x += 4) {
            const std::size_t p = row + x;
            const __m256d u = _mm256_loadu_pd(in_z + p);
            const __m256d gz = has_z_next ? _mm256_sub_pd(_mm256_loadu_pd(in_zn + p), u) : zero;
            const __m256d gy = has_y_next ? _mm256_sub_pd(_mm256_loadu_pd(in_z + p + nx), u) : zero;
            const __m256d gx = _mm256_sub_pd(_mm256_loadu_pd(in_z + p + 1), u);
            const __m256d v01 = _mm256_loadu_pd(d01 + p);
            const __m256d v02 = _mm256_loadu_pd(d02 + p);
            const __m256d v12 = _mm256_loadu_pd(d12 + p);
            const __m256d fz = has_z_next
                ? _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(_mm256_loadu_pd(d00 + p), gz), _mm256_mul_pd(v01, gy)), _mm256_mul_pd(v02, gx))
                : zero;
            const __m256d fy = has_y_next
                ? _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(v01, gz), _mm256_mul_pd(_mm256_loadu_pd(d11 + p), gy)), _mm256_mul_pd(v12, gx))
                : zero;
            const __m256d fx = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(v02, gz), _mm256_mul_pd(v12, gy)), _mm256_mul_pd(_mm256_loadu_pd(d22 + p), gx));

            const __m256d lo_hi = _mm256_permute2f128_pd(carry, fx, 0x21);
            const __m256d prev_fx = _mm256_castsi256_pd(_mm256_alignr_epi8(_mm256_castpd_si256(fx), _mm256_castpd_si256(lo_hi), 8));
            carry = fx;

            __m256d div = _mm256_add_pd(_mm256_add_pd(fz, fy), fx);
            if (has_z_prev) div = _mm256_sub_pd(div, _mm256_loadu_pd(prev_fz + p));
            if (has_y_prev) div = _mm256_sub_pd(div, _mm256_loadu_pd(prev_fy + x));
            div = _mm256_sub_pd(div, prev_fx);
            _mm256_storeu_pd(out_z + p, _mm256_add_pd(u, _mm256_mul_pd(v_dt, div)));
            _mm256_storeu_pd(cur_fz + p, fz);
            _mm256_storeu_pd(prev_fy + x, fy);
        }
        double prev_fx_s = 0.0;
        if (x > 0) {
            const __m128d hi = _mm256_extractf128_pd(carry, 1);
            prev_fx_s = _mm_cvtsd_f64(_mm_unpackhi_pd(hi, hi));
        }
        for (; x < nx; ++x) {
            const std::size_t p = row + x;
            const double u = in_z[p];
            const double gz = has_z_next ? (in_zn[p] - u) : 0.0;
            const double gy = has_y_next ? (in_z[p + nx] - u) : 0.0;
            const double gx = (x + 1 < nx) ? (in_z[p + 1] - u) : 0.0;
            const double fz = has_z_next ? (d00[p] * gz + d01[p] * gy + d02[p] * gx) : 0.0;
            const double fy = has_y_next ? (d01[p] * gz + d11[p] * gy + d12[p] * gx) : 0.0;
            const double fx = (x + 1 < nx) ? (d02[p] * gz + d12[p] * gy + d22[p] * gx) : 0.0;
            double div = fz + fy + fx;
            if (has_z_prev) div -= prev_fz[p];
            if (has_y_prev) div -= prev_fy[x];
            if (x > 0) div -= prev_fx_s;
            out_z[p] = u + dt * div;
            cur_fz[p] = fz;
            prev_fy[x] = fy;
            prev_fx_s = fx;
        }
    }
}
#endif

template<class T>
inline void diffusion_tensor_slice_3d(
    const T* const* comp, T* d00_out, T* d01_out, T* d02_out, T* d11_out, T* d12_out, T* d22_out,
    std::size_t n, double lambda, double exponent, double alpha) {
#if defined(VCR_EIGEN_HAVE_AVX2)
    if (vcr::math::detail::eigen_avx2_available()) {
        diffusion_tensor_slice_3d_avx2(comp, d00_out, d01_out, d02_out, d11_out, d12_out, d22_out, n, lambda, exponent, alpha);
        return;
    }
#endif
    const double one_minus_alpha = 1.0 - alpha;
    for (std::size_t i = 0; i < n; ++i) {
        double vals[3], vecs[9];
        if (!vcr::math::detail::symmetric_eigen_3x3_double(
                double(comp[0][i]), double(comp[1][i]), double(comp[2][i]),
                double(comp[3][i]), double(comp[4][i]), double(comp[5][i]), vals, vecs)) {
            double m[9] = {double(comp[0][i]), double(comp[1][i]), double(comp[2][i]),
                           double(comp[1][i]), double(comp[3][i]), double(comp[4][i]),
                           double(comp[2][i]), double(comp[4][i]), double(comp[5][i])};
            vcr::math::detail::symmetric_eigen_jacobi(m, 3, vals, vecs);
        }
        const double d0 = ced_delta_rate(vals[2] - vals[0], lambda, exponent, one_minus_alpha);
        const double d1 = ced_delta_rate(vals[2] - vals[1], lambda, exponent, one_minus_alpha);
        d00_out[i] = T(alpha + d0 * vecs[0] * vecs[0] + d1 * vecs[1] * vecs[1]);
        d01_out[i] = T(d0 * vecs[0] * vecs[3] + d1 * vecs[1] * vecs[4]);
        d02_out[i] = T(d0 * vecs[0] * vecs[6] + d1 * vecs[1] * vecs[7]);
        d11_out[i] = T(alpha + d0 * vecs[3] * vecs[3] + d1 * vecs[4] * vecs[4]);
        d12_out[i] = T(d0 * vecs[3] * vecs[6] + d1 * vecs[4] * vecs[7]);
        d22_out[i] = T(alpha + d0 * vecs[6] * vecs[6] + d1 * vecs[7] * vecs[7]);
    }
}

template<class T>
inline void ced_step_3d(const StructureTensor& st, const CoherenceEnhancingDiffusion& t,
                        const T* input, T* next_input,
                        std::size_t nz, std::size_t ny, std::size_t nx,
                        structure_tensor_detail::StreamWorkspace3D<T>& ws,
                        std::vector<T> d_slice[6], std::vector<T>& prev_fz,
                        std::vector<T>& cur_fz, std::vector<T>& prev_fy) {
    const std::size_t slice = ny * nx;
    const T dt = T(t.step_size);
    prev_fz.resize(slice);
    cur_fz.resize(slice);
    prev_fy.resize(nx);

    // Isotropic limit alpha == 1 reduces to the exact no-flux discrete heat equation (D = I).
    if (t.alpha == 1.0) {
        for (std::size_t z = 0; z < nz; ++z) {
            const bool has_z_next = (z + 1 < nz), has_z_prev = (z > 0);
            const T* in_z = input + z * slice;
            const T* in_zn = has_z_next ? (input + (z + 1) * slice) : in_z;
            T* out_z = next_input + z * slice;
            for (std::size_t y = 0; y < ny; ++y) {
                const bool has_y_next = (y + 1 < ny), has_y_prev = (y > 0);
                const std::size_t row = y * nx;
                T prev_fx = T(0);
                for (std::size_t x = 0; x < nx; ++x) {
                    const std::size_t p = row + x;
                    const T u = in_z[p];
                    const T fz = has_z_next ? (in_zn[p] - u) : T(0);
                    const T fy = has_y_next ? (in_z[p + nx] - u) : T(0);
                    const T fx = (x + 1 < nx) ? (in_z[p + 1] - u) : T(0);
                    T div = fz + fy + fx;
                    if (has_z_prev) div -= prev_fz[p];
                    if (has_y_prev) div -= prev_fy[x];
                    if (x > 0) div -= prev_fx;
                    out_z[p] = u + dt * div;
                    cur_fz[p] = fz;
                    prev_fy[x] = fy;
                    prev_fx = fx;
                }
            }
            prev_fz.swap(cur_fz);
        }
        return;
    }

    for (int c = 0; c < 6; ++c) d_slice[c].resize(slice);
    structure_tensor_detail::stream_structure_tensor_3d(st, input, nz, ny, nx, ws,
        [&](std::size_t z, const T* const* comp) {
            diffusion_tensor_slice_3d(comp,
                d_slice[0].data(), d_slice[1].data(), d_slice[2].data(),
                d_slice[3].data(), d_slice[4].data(), d_slice[5].data(),
                slice, t.lambda, t.exponent, t.alpha);
            const T* d00 = d_slice[0].data(), *d01 = d_slice[1].data(), *d02 = d_slice[2].data();
            const T* d11 = d_slice[3].data(), *d12 = d_slice[4].data(), *d22 = d_slice[5].data();
            const bool has_z_next = (z + 1 < nz), has_z_prev = (z > 0);
            const T* in_z = input + z * slice;
            const T* in_zn = has_z_next ? (input + (z + 1) * slice) : in_z;
            T* out_z = next_input + z * slice;

#if defined(VCR_EIGEN_HAVE_AVX2)
            if (vcr::math::detail::eigen_avx2_available()) {
                if constexpr (std::is_same_v<T, float>) {
                    ced_flux_update_slice_3d_avx2_f32(
                        in_z, in_zn, d00, d01, d02, d11, d12, d22,
                        prev_fz.data(), cur_fz.data(), prev_fy.data(), out_z,
                        ny, nx, has_z_next, has_z_prev, dt);
                    prev_fz.swap(cur_fz);
                    return;
                } else if constexpr (std::is_same_v<T, double>) {
                    ced_flux_update_slice_3d_avx2_f64(
                        in_z, in_zn, d00, d01, d02, d11, d12, d22,
                        prev_fz.data(), cur_fz.data(), prev_fy.data(), out_z,
                        ny, nx, has_z_next, has_z_prev, dt);
                    prev_fz.swap(cur_fz);
                    return;
                }
            }
#endif
            for (std::size_t y = 0; y < ny; ++y) {
                const bool has_y_next = (y + 1 < ny), has_y_prev = (y > 0);
                const std::size_t row = y * nx;
                T prev_fx = T(0);
                for (std::size_t x = 0; x < nx; ++x) {
                    const std::size_t p = row + x;
                    const T u = in_z[p];
                    const T gz = has_z_next ? (in_zn[p] - u) : T(0);
                    const T gy = has_y_next ? (in_z[p + nx] - u) : T(0);
                    const T gx = (x + 1 < nx) ? (in_z[p + 1] - u) : T(0);
                    const T fz = has_z_next ? (d00[p] * gz + d01[p] * gy + d02[p] * gx) : T(0);
                    const T fy = has_y_next ? (d01[p] * gz + d11[p] * gy + d12[p] * gx) : T(0);
                    const T fx = (x + 1 < nx) ? (d02[p] * gz + d12[p] * gy + d22[p] * gx) : T(0);
                    T div = fz + fy + fx;
                    if (has_z_prev) div -= prev_fz[p];
                    if (has_y_prev) div -= prev_fy[x];
                    if (x > 0) div -= prev_fx;
                    out_z[p] = u + dt * div;
                    cur_fz[p] = fz;
                    prev_fy[x] = fy;
                    prev_fx = fx;
                }
            }
            prev_fz.swap(cur_fz);
        });
}

template<class T>
inline void ced_step_2d(const StructureTensor& st, const CoherenceEnhancingDiffusion& t,
                        const T* input, T* next_input,
                        std::size_t ny, std::size_t nx,
                        structure_tensor_detail::SliceScratch<T>& scratch) {
    using namespace structure_tensor_detail;
    const std::size_t n = ny * nx;
    const T dt = T(t.step_size);
    std::vector<T> prev_fy(nx);
    if (t.alpha == 1.0) {
        for (std::size_t y = 0; y < ny; ++y) {
            const bool has_y_next = (y + 1 < ny), has_y_prev = (y > 0);
            const std::size_t row = y * nx;
            T prev_fx = T(0);
            for (std::size_t x = 0; x < nx; ++x) {
                const std::size_t p = row + x;
                const T u = input[p];
                const T fy = has_y_next ? (input[p + nx] - u) : T(0);
                const T fx = (x + 1 < nx) ? (input[p + 1] - u) : T(0);
                T div = fy + fx;
                if (has_y_prev) div -= prev_fy[x];
                if (x > 0) div -= prev_fx;
                next_input[p] = u + dt * div;
                prev_fy[x] = fy;
                prev_fx = fx;
            }
        }
        return;
    }

    std::vector<T> base(input, input + n);
    if (st.derivative == Derivative::Pavel && st.sigma > 0) {
        const CompactKernel kp = make_kernel(torch_gaussian(st.sigma));
        std::vector<T> tmp(n);
        convolve_yx_slice(base.data(), tmp.data(), ny, nx, kp, kp, st.boundary, scratch);
        base.swap(tmp);
    }
    const auto g_taps = gradient_taps(st, 2);
    std::vector<T> gy(n), gx(n);
    convolve_yx_slice(base.data(), gy.data(), ny, nx, make_kernel(g_taps[0][0]), make_kernel(g_taps[0][1]), st.boundary, scratch);
    convolve_yx_slice(base.data(), gx.data(), ny, nx, make_kernel(g_taps[1][0]), make_kernel(g_taps[1][1]), st.boundary, scratch);

    const auto i_taps = integration_taps(st, 2);
    const CompactKernel k_iy = make_kernel(i_taps[0]), k_ix = make_kernel(i_taps[1]);
    std::vector<T> buf(n), d00(n), d01(n), d11(n);
    for (std::size_t i = 0; i < n; ++i) buf[i] = gy[i] * gy[i];
    convolve_yx_slice(buf.data(), d00.data(), ny, nx, k_iy, k_ix, st.boundary, scratch);
    for (std::size_t i = 0; i < n; ++i) buf[i] = gy[i] * gx[i];
    convolve_yx_slice(buf.data(), d01.data(), ny, nx, k_iy, k_ix, st.boundary, scratch);
    for (std::size_t i = 0; i < n; ++i) buf[i] = gx[i] * gx[i];
    convolve_yx_slice(buf.data(), d11.data(), ny, nx, k_iy, k_ix, st.boundary, scratch);

    const double one_minus_alpha = 1.0 - t.alpha;
    for (std::size_t y = 0; y < ny; ++y) {
        const bool has_y_next = (y + 1 < ny), has_y_prev = (y > 0);
        const std::size_t row = y * nx;
        T prev_fx = T(0);
        for (std::size_t x = 0; x < nx; ++x) {
            const std::size_t p = row + x;
            double vals[2], vecs[4];
            if (!vcr::math::detail::symmetric_eigen_2x2_double(double(d00[p]), double(d01[p]), double(d11[p]), vals, vecs)) {
                double m[4] = {double(d00[p]), double(d01[p]), double(d01[p]), double(d11[p])};
                vcr::math::detail::symmetric_eigen_jacobi(m, 2, vals, vecs);
            }
            const double d0 = ced_delta_rate(vals[1] - vals[0], t.lambda, t.exponent, one_minus_alpha);
            const T t00 = T(t.alpha + d0 * vecs[0] * vecs[0]);
            const T t01 = T(d0 * vecs[0] * vecs[2]);
            const T t11 = T(t.alpha + d0 * vecs[2] * vecs[2]);
            const T u = input[p];
            const T dfy = has_y_next ? (input[p + nx] - u) : T(0);
            const T dfx = (x + 1 < nx) ? (input[p + 1] - u) : T(0);
            const T fy = has_y_next ? (t00 * dfy + t01 * dfx) : T(0);
            const T fx = (x + 1 < nx) ? (t01 * dfy + t11 * dfx) : T(0);
            T div = fy + fx;
            if (has_y_prev) div -= prev_fy[x];
            if (x > 0) div -= prev_fx;
            next_input[p] = u + dt * div;
            prev_fy[x] = fy;
            prev_fx = fx;
        }
    }
}
#endif // !__CUDACC__

} // namespace diffusion_detail

inline Parameters sample(const CoherenceEnhancingDiffusion& t, const Sample& s, Random& r) {
    return sample_channels(s, t.options, r, [](const Array&, Random&) { return ChannelPlan{}; });
}
inline void apply(const CoherenceEnhancingDiffusion& t, Sample& s, const Parameters& p) {
    if (t.num_steps == 0) return;
    using namespace structure_tensor_detail;
    const auto st = diffusion_detail::tensor_options(t);
    for (const auto& c : p.channels) {
        auto& a = s.at(c.key).array; Grid g(a.spatial());
        const int d = int(g.shape.size()), count = component_count(d);
        const auto run = [&](auto tag) {
            using T = decltype(tag);
#if !defined(__CUDACC__)
            if (d == 3) {
                const std::size_t nz = g.shape[0], ny = g.shape[1], nx = g.shape[2];
                auto input = a.channel<T>(c.channel);
                std::vector<T> next_input(g.size);
                StreamWorkspace3D<T> ws;
                std::vector<T> d_slice[6], prev_fz, cur_fz, prev_fy;
                for (int step = 0; step < t.num_steps; ++step) {
                    diffusion_detail::ced_step_3d(st, t, input.data(), next_input.data(),
                                                  nz, ny, nx, ws, d_slice, prev_fz, cur_fz, prev_fy);
                    input.swap(next_input);
                }
                a.channel(c.channel, input);
                return;
            }
            if (d == 2) {
                const std::size_t ny = g.shape[0], nx = g.shape[1];
                auto input = a.channel<T>(c.channel);
                std::vector<T> next_input(g.size);
                SliceScratch<T> scratch;
                for (int step = 0; step < t.num_steps; ++step) {
                    diffusion_detail::ced_step_2d(st, t, input.data(), next_input.data(), ny, nx, scratch);
                    input.swap(next_input);
                }
                a.channel(c.channel, input);
                return;
            }
#endif
            const auto integration = integration_taps(st, d);
            volume_detail::with_grid(g.shape, [&](const auto& layout) {
                auto input = a.channel<T>(c.channel);
                std::vector<T> tensor(count * g.size), component(g.size), scratch(g.size), flux(d * g.size);
                for (int step = 0; step < t.num_steps; ++step) {
                    const auto gradients = structure_gradients(st, input, g);
                    for (int k = 0; k < count; ++k) {
                        int x, y; component_axes(k, d, x, y);
                        for (std::size_t i = 0; i < g.size; ++i) component[i] = gradients[x][i] * gradients[y][i];
                        for (int axis = 0; axis < d; ++axis) {
                            if (integration[axis].radius == 0) continue;
                            correlate(component.data(), scratch.data(), g, axis, integration[axis], st.boundary);
                            component.swap(scratch);
                        }
                        std::copy(component.begin(), component.end(), tensor.begin() + k * g.size);
                    }
                    for (std::size_t i = 0; i < g.size; ++i)
                        diffusion_detail::diffusion_tensor(tensor.data(), g.size, i, d, T(t.lambda), T(t.exponent), T(t.alpha));
                    for (std::size_t i = 0; i < g.size; ++i)
                        diffusion_detail::flux(input.data(), tensor.data(), flux.data(), layout, i, d);
                    for (std::size_t i = 0; i < g.size; ++i)
                        input[i] = diffusion_detail::update(input.data(), flux.data(), layout, i, d, T(t.step_size));
                }
                a.channel(c.channel, input);
            });
        };
        if (a.bytes == 4) run(float{}); else run(double{});
    }
    restore_valid(s);
}
}
