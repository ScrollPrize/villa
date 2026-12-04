#pragma once
#include "../ops/ridges.hpp"
#include "structure_tensor.hpp"
namespace vcr::transforms {
namespace ridge_detail {
// NumPy gradient(edge_order=2): centered interior and one-sided boundaries.
template<class T> VCR_HD inline T derivative(const T* v, std::size_t i, std::size_t x, std::size_t n, std::size_t stride) {
    if (x == 0) return T(-1.5)*v[i] + T(2)*v[i+stride] - T(.5)*v[i+2*stride];
    if (x+1 == n) return T(1.5)*v[i] - T(2)*v[i-stride] + T(.5)*v[i-2*stride];
    return (v[i+stride]-v[i-stride])*T(.5);
}
VCR_HD inline double response_from_eigs_3d(double e0, double e1, double e2,
                                           double s2, double inv_2g2, double inv_2b1_2, double inv_2b2_2) {
    double v0 = e0 * s2, v1 = e1 * s2, v2 = e2 * s2;
    if (std::fabs(v1) < std::fabs(v0)) { const double t = v0; v0 = v1; v1 = t; }
    if (std::fabs(v2) < std::fabs(v1)) { const double t = v1; v1 = v2; v2 = t; }
    if (std::fabs(v1) < std::fabs(v0)) { const double t = v0; v0 = v1; v1 = t; }
    if (v2 > 0.0) return 0.0;
    const double norm = v0 * v0 + v1 * v1 + v2 * v2;
    const double largest = std::fabs(v2), second = std::fabs(v1);
    const double ra = second / (largest == 0.0 ? 1e-10 : largest);
    const double denom = std::sqrt(second * largest);
    const double rb = std::fabs(v0) / (denom == 0.0 ? 1e-10 : denom);
    return (1.0 - std::exp(-norm * inv_2g2)) * std::exp(-(rb * rb * inv_2b2_2 + ra * ra * inv_2b1_2));
}
// Rounding decides the sign check when opposite-sign extremes nearly tie; such voxels use main's Jacobi path.
VCR_HD inline bool saddle_tie(double lo, double hi) {
    return lo < 0.0 && hi > 0.0 && std::fabs(lo + hi) <= 1e-9 * (hi - lo);
}
VCR_HD inline double response(double* h, int d, double sigma, double gamma, double beta1, double beta2) {
    double trace=0; for(int j=0;j<d;++j)trace+=h[j*d+j];
    if(trace==0)return 0;
    const double s2 = sigma * sigma;
    double values[3];
    vcr::math::symmetric_eigenvalues(h, d, values);
    if (d == 3) {
        double scale = s2;
        if (saddle_tie(values[0], values[2])) {
            double vectors[9];
            for (int j = 0; j < 9; ++j) h[j] *= s2;
            vcr::math::detail::symmetric_eigen_jacobi(h, 3, values, vectors);
            scale = 1.0;
        }
        return response_from_eigs_3d(values[0], values[1], values[2], scale,
                                     0.5 / (gamma * gamma), 0.5 / (beta1 * beta1), 0.5 / (beta2 * beta2));
    }
    for(int j=0;j<d;++j) values[j] *= s2;
    for(int j=0;j<d;++j)for(int k=j+1;k<d;++k)if(std::fabs(values[k])<std::fabs(values[j])) {double tmp=values[j];values[j]=values[k];values[k]=tmp;}
    if(values[d-1]>0)return 0;
    double norm=0;for(int j=0;j<d;++j)norm+=values[j]*values[j];
    const double largest=std::fabs(values[d-1]);
    const double rb=std::fabs(values[0])/(largest==0?1e-10:largest);
    return (1-std::exp(-.5*norm/(gamma*gamma)))*std::exp(-.5*rb*rb/(beta1*beta1));
}

#if !defined(__CUDACC__)
#if defined(VCR_EIGEN_HAVE_AVX2)
VCR_EIGEN_AVX2_ATTR inline void deriv_diff_avx2_f32(const float* a, const float* b, float* out, std::size_t n) {
    const __m256 half = _mm256_set1_ps(0.5f);
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(b + i), _mm256_loadu_ps(a + i)), half));
        _mm256_storeu_ps(out + i + 8, _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(b + i + 8), _mm256_loadu_ps(a + i + 8)), half));
    }
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(b + i), _mm256_loadu_ps(a + i)), half));
    for (; i < n; ++i) out[i] = (b[i] - a[i]) * 0.5f;
}

VCR_EIGEN_AVX2_ATTR inline void deriv_diff_avx2_f64(const double* a, const double* b, double* out, std::size_t n) {
    const __m256d half = _mm256_set1_pd(0.5);
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_pd(out + i, _mm256_mul_pd(_mm256_sub_pd(_mm256_loadu_pd(b + i), _mm256_loadu_pd(a + i)), half));
        _mm256_storeu_pd(out + i + 4, _mm256_mul_pd(_mm256_sub_pd(_mm256_loadu_pd(b + i + 4), _mm256_loadu_pd(a + i + 4)), half));
    }
    for (; i + 4 <= n; i += 4)
        _mm256_storeu_pd(out + i, _mm256_mul_pd(_mm256_sub_pd(_mm256_loadu_pd(b + i), _mm256_loadu_pd(a + i)), half));
    for (; i < n; ++i) out[i] = (b[i] - a[i]) * 0.5;
}

VCR_EIGEN_AVX2_ATTR inline void deriv_x_slice_avx2_f32(const float* in, float* out, std::size_t ny, std::size_t nx) {
    const __m256 half = _mm256_set1_ps(0.5f);
    for (std::size_t y = 0; y < ny; ++y) {
        const float* src = in + y * nx;
        float* dst = out + y * nx;
        dst[0] = -1.5f * src[0] + 2.0f * src[1] - 0.5f * src[2];
        std::size_t x = 1;
        for (; x + 16 < nx; x += 16) {
            _mm256_storeu_ps(dst + x, _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(src + x + 1), _mm256_loadu_ps(src + x - 1)), half));
            _mm256_storeu_ps(dst + x + 8, _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(src + x + 9), _mm256_loadu_ps(src + x + 7)), half));
        }
        for (; x + 8 < nx; x += 8)
            _mm256_storeu_ps(dst + x, _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(src + x + 1), _mm256_loadu_ps(src + x - 1)), half));
        for (; x + 1 < nx; ++x)
            dst[x] = (src[x + 1] - src[x - 1]) * 0.5f;
        dst[nx - 1] = 1.5f * src[nx - 1] - 2.0f * src[nx - 2] + 0.5f * src[nx - 3];
    }
}

VCR_EIGEN_AVX2_ATTR inline void deriv_x_slice_avx2_f64(const double* in, double* out, std::size_t ny, std::size_t nx) {
    const __m256d half = _mm256_set1_pd(0.5);
    for (std::size_t y = 0; y < ny; ++y) {
        const double* src = in + y * nx;
        double* dst = out + y * nx;
        dst[0] = -1.5 * src[0] + 2.0 * src[1] - 0.5 * src[2];
        std::size_t x = 1;
        for (; x + 8 < nx; x += 8) {
            _mm256_storeu_pd(dst + x, _mm256_mul_pd(_mm256_sub_pd(_mm256_loadu_pd(src + x + 1), _mm256_loadu_pd(src + x - 1)), half));
            _mm256_storeu_pd(dst + x + 4, _mm256_mul_pd(_mm256_sub_pd(_mm256_loadu_pd(src + x + 5), _mm256_loadu_pd(src + x + 3)), half));
        }
        for (; x + 4 < nx; x += 4)
            _mm256_storeu_pd(dst + x, _mm256_mul_pd(_mm256_sub_pd(_mm256_loadu_pd(src + x + 1), _mm256_loadu_pd(src + x - 1)), half));
        for (; x + 1 < nx; ++x)
            dst[x] = (src[x + 1] - src[x - 1]) * 0.5;
        dst[nx - 1] = 1.5 * src[nx - 1] - 2.0 * src[nx - 2] + 0.5 * src[nx - 3];
    }
}
#endif

template<class T>
inline void deriv_x_slice(const T* in, T* out, std::size_t ny, std::size_t nx) {
#if defined(VCR_EIGEN_HAVE_AVX2)
    if (vcr::math::detail::eigen_avx2_available()) {
        if constexpr (std::is_same_v<T, float>) { deriv_x_slice_avx2_f32(in, out, ny, nx); return; }
        else if constexpr (std::is_same_v<T, double>) { deriv_x_slice_avx2_f64(in, out, ny, nx); return; }
    }
#endif
    for (std::size_t y = 0; y < ny; ++y) {
        const T* src = in + y * nx;
        T* dst = out + y * nx;
        dst[0] = T(-1.5) * src[0] + T(2) * src[1] - T(0.5) * src[2];
        for (std::size_t x = 1; x + 1 < nx; ++x)
            dst[x] = (src[x + 1] - src[x - 1]) * T(0.5);
        dst[nx - 1] = T(1.5) * src[nx - 1] - T(2) * src[nx - 2] + T(0.5) * src[nx - 3];
    }
}

template<class T>
inline void deriv_y_slice(const T* in, T* out, std::size_t ny, std::size_t nx) {
    {
        const T* r0 = in; const T* r1 = in + nx; const T* r2 = in + 2 * nx;
        for (std::size_t x = 0; x < nx; ++x)
            out[x] = T(-1.5) * r0[x] + T(2) * r1[x] - T(0.5) * r2[x];
    }
    const std::size_t mid_count = (ny - 2) * nx;
#if defined(VCR_EIGEN_HAVE_AVX2)
    if (vcr::math::detail::eigen_avx2_available()) {
        if constexpr (std::is_same_v<T, float>) {
            deriv_diff_avx2_f32(in, in + 2 * nx, out + nx, mid_count);
        } else if constexpr (std::is_same_v<T, double>) {
            deriv_diff_avx2_f64(in, in + 2 * nx, out + nx, mid_count);
        }
    } else
#endif
    {
        for (std::size_t i = 0; i < mid_count; ++i)
            out[nx + i] = (in[2 * nx + i] - in[i]) * T(0.5);
    }
    {
        const T* rm2 = in + (ny - 3) * nx;
        const T* rm1 = in + (ny - 2) * nx;
        const T* rlast = in + (ny - 1) * nx;
        T* dst = out + (ny - 1) * nx;
        for (std::size_t x = 0; x < nx; ++x)
            dst[x] = T(1.5) * rlast[x] - T(2) * rm1[x] + T(0.5) * rm2[x];
    }
}

template<class T, class SliceAt>
inline void deriv_z_slice(std::size_t z, std::size_t nz, std::size_t slice, SliceAt&& slice_at, T* out) {
    if (z == 0) {
        const T* s0 = slice_at(0); const T* s1 = slice_at(1); const T* s2 = slice_at(2);
        for (std::size_t i = 0; i < slice; ++i)
            out[i] = T(-1.5) * s0[i] + T(2) * s1[i] - T(0.5) * s2[i];
    } else if (z + 1 == nz) {
        const T* sm2 = slice_at(nz - 3); const T* sm1 = slice_at(nz - 2); const T* slast = slice_at(nz - 1);
        for (std::size_t i = 0; i < slice; ++i)
            out[i] = T(1.5) * slast[i] - T(2) * sm1[i] + T(0.5) * sm2[i];
    } else {
        const T* sp = slice_at(z - 1); const T* sn = slice_at(z + 1);
#if defined(VCR_EIGEN_HAVE_AVX2)
        if (vcr::math::detail::eigen_avx2_available()) {
            if constexpr (std::is_same_v<T, float>) { deriv_diff_avx2_f32(sp, sn, out, slice); return; }
            else if constexpr (std::is_same_v<T, double>) { deriv_diff_avx2_f64(sp, sn, out, slice); return; }
        }
#endif
        for (std::size_t i = 0; i < slice; ++i)
            out[i] = (sn[i] - sp[i]) * T(0.5);
    }
}

#if defined(VCR_EIGEN_HAVE_AVX2)
template<class T>
VCR_EIGEN_AVX2_ATTR inline void response_slice_3d_avx2(
    const T* h00, const T* h01, const T* h02, const T* h11, const T* h12, const T* h22,
    T* out, std::size_t n, double sigma, double gamma, double beta1, double beta2) {
    const __m256d zero = _mm256_setzero_pd();
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d sign_mask = _mm256_set1_pd(-0.0);
    const __m256d eps = _mm256_set1_pd(1e-10);
    const __m256d v_s2 = _mm256_set1_pd(sigma * sigma);
    const __m256d v_inv_2g2 = _mm256_set1_pd(0.5 / (gamma * gamma));
    const __m256d v_inv_2b1 = _mm256_set1_pd(0.5 / (beta1 * beta1));
    const __m256d v_inv_2b2 = _mm256_set1_pd(0.5 / (beta2 * beta2));

    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m256d a00 = vcr::math::detail::load4_pd(h00 + i);
        const __m256d a11 = vcr::math::detail::load4_pd(h11 + i);
        const __m256d a22 = vcr::math::detail::load4_pd(h22 + i);
        const __m256d tr = _mm256_add_pd(_mm256_add_pd(a00, a11), a22);
        const __m256d tr_nz = _mm256_cmp_pd(tr, zero, _CMP_NEQ_OQ);
        if (!_mm256_movemask_pd(tr_nz)) {
            vcr::math::detail::store4_pd(out + i, zero);
            continue;
        }
        const __m256d a01 = vcr::math::detail::load4_pd(h01 + i);
        const __m256d a02 = vcr::math::detail::load4_pd(h02 + i);
        const __m256d a12 = vcr::math::detail::load4_pd(h12 + i);
        __m256d l0, l1, l2;
        int fb = vcr::math::detail::eigenvalues_3x3_4_avx2(a00, a01, a02, a11, a12, a22, l0, l1, l2);
        const __m256d tie = _mm256_and_pd(
            _mm256_and_pd(_mm256_cmp_pd(l0, zero, _CMP_LT_OQ), _mm256_cmp_pd(l2, zero, _CMP_GT_OQ)),
            _mm256_cmp_pd(_mm256_andnot_pd(sign_mask, _mm256_add_pd(l0, l2)),
                          _mm256_mul_pd(_mm256_set1_pd(1e-9), _mm256_sub_pd(l2, l0)), _CMP_LE_OQ));
        fb |= _mm256_movemask_pd(tie);

        // Scale and sort 3 eigenvalues by |v| ascending (3-element sorting network).
        __m256d v0 = _mm256_mul_pd(l0, v_s2), v1 = _mm256_mul_pd(l1, v_s2), v2 = _mm256_mul_pd(l2, v_s2);
        __m256d av0 = _mm256_andnot_pd(sign_mask, v0), av1 = _mm256_andnot_pd(sign_mask, v1), av2 = _mm256_andnot_pd(sign_mask, v2);
        {
            const __m256d sw = _mm256_cmp_pd(av1, av0, _CMP_LT_OQ);
            const __m256d tv = _mm256_blendv_pd(v0, v1, sw), ta = _mm256_blendv_pd(av0, av1, sw);
            v1 = _mm256_blendv_pd(v1, v0, sw); av1 = _mm256_blendv_pd(av1, av0, sw);
            v0 = tv; av0 = ta;
        }
        {
            const __m256d sw = _mm256_cmp_pd(av2, av1, _CMP_LT_OQ);
            const __m256d tv = _mm256_blendv_pd(v1, v2, sw), ta = _mm256_blendv_pd(av1, av2, sw);
            v2 = _mm256_blendv_pd(v2, v1, sw); av2 = _mm256_blendv_pd(av2, av1, sw);
            v1 = tv; av1 = ta;
        }
        {
            const __m256d sw = _mm256_cmp_pd(av1, av0, _CMP_LT_OQ);
            const __m256d tv = _mm256_blendv_pd(v0, v1, sw), ta = _mm256_blendv_pd(av0, av1, sw);
            v1 = _mm256_blendv_pd(v1, v0, sw); av1 = _mm256_blendv_pd(av1, av0, sw);
            v0 = tv; av0 = ta;
        }

        const __m256d active = _mm256_and_pd(tr_nz, _mm256_cmp_pd(v2, zero, _CMP_LE_OQ));
        if (!_mm256_movemask_pd(active) && !fb) {
            vcr::math::detail::store4_pd(out + i, zero);
            continue;
        }
        const __m256d norm = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(v0, v0), _mm256_mul_pd(v1, v1)), _mm256_mul_pd(v2, v2));
        const __m256d safe_lg = _mm256_blendv_pd(av2, eps, _mm256_cmp_pd(av2, zero, _CMP_EQ_OQ));
        const __m256d ra = _mm256_div_pd(av1, safe_lg);
        const __m256d denom = _mm256_sqrt_pd(_mm256_mul_pd(av1, av2));
        const __m256d safe_den = _mm256_blendv_pd(denom, eps, _mm256_cmp_pd(denom, zero, _CMP_EQ_OQ));
        const __m256d rb = _mm256_div_pd(av0, safe_den);

        const __m256d e_norm = vcr::math::detail::exp_neg_pd_avx2(_mm256_mul_pd(norm, v_inv_2g2));
        const __m256d e_shape = vcr::math::detail::exp_neg_pd_avx2(
            _mm256_add_pd(_mm256_mul_pd(_mm256_mul_pd(rb, rb), v_inv_2b2),
                          _mm256_mul_pd(_mm256_mul_pd(ra, ra), v_inv_2b1)));
        const __m256d resp = _mm256_and_pd(active, _mm256_mul_pd(_mm256_sub_pd(one, e_norm), e_shape));
        vcr::math::detail::store4_pd(out + i, resp);

        if (fb) {
            for (int lane = 0; lane < 4; ++lane) {
                if (!(fb & (1 << lane))) continue;
                const std::size_t idx = i + std::size_t(lane);
                double m[9] = {double(h00[idx]), double(h01[idx]), double(h02[idx]),
                               double(h01[idx]), double(h11[idx]), double(h12[idx]),
                               double(h02[idx]), double(h12[idx]), double(h22[idx])};
                out[idx] = T(response(m, 3, sigma, gamma, beta1, beta2));
            }
        }
    }
    for (; i < n; ++i) {
        double m[9] = {double(h00[i]), double(h01[i]), double(h02[i]),
                       double(h01[i]), double(h11[i]), double(h12[i]),
                       double(h02[i]), double(h12[i]), double(h22[i])};
        out[i] = T(response(m, 3, sigma, gamma, beta1, beta2));
    }
}
#endif

template<class T>
inline void response_slice_3d(
    const T* h00, const T* h01, const T* h02, const T* h11, const T* h12, const T* h22,
    T* out, std::size_t n, double sigma, double gamma, double beta1, double beta2) {
#if defined(VCR_EIGEN_HAVE_AVX2)
    if (vcr::math::detail::eigen_avx2_available()) {
        response_slice_3d_avx2(h00, h01, h02, h11, h12, h22, out, n, sigma, gamma, beta1, beta2);
        return;
    }
#endif
    const double s2 = sigma * sigma;
    const double inv_2g2 = 0.5 / (gamma * gamma);
    const double inv_2b1_2 = 0.5 / (beta1 * beta1);
    const double inv_2b2_2 = 0.5 / (beta2 * beta2);
    for (std::size_t i = 0; i < n; ++i) {
        const double a00 = double(h00[i]), a11 = double(h11[i]), a22 = double(h22[i]);
        if (a00 + a11 + a22 == 0.0) { out[i] = T(0); continue; }
        double vals[3];
        if (vcr::math::detail::symmetric_eigen_3x3_double(a00, double(h01[i]), double(h02[i]), a11, double(h12[i]), a22, vals, nullptr) &&
            !saddle_tie(vals[0], vals[2])) {
            out[i] = T(response_from_eigs_3d(vals[0], vals[1], vals[2], s2, inv_2g2, inv_2b1_2, inv_2b2_2));
        } else {
            double m[9] = {a00, double(h01[i]), double(h02[i]),
                           double(h01[i]), a11, double(h12[i]),
                           double(h02[i]), double(h12[i]), a22};
            out[i] = T(response(m, 3, sigma, gamma, beta1, beta2));
        }
    }
}
#endif // !__CUDACC__
}
inline Parameters sample(const Ridges& t, const Sample& s, Random& r) {
    return sample_channels(s,t.options,r,[](const Array&, Random&){return ChannelPlan{};});
}
inline void apply(const Ridges& t, Sample& s, const Parameters& p) {
    for(const auto& c:p.channels) {
        auto& a=s.at(c.key).array; Grid g(a.spatial());const int d=int(g.shape.size());
        for(auto n:g.shape)require(n>=3,"Ridges needs at least three samples on each spatial axis");
        const auto run=[&](auto tag) {
            using T=decltype(tag);
#if !defined(__CUDACC__)
            const bool direct = (a.kind == 'f' && a.bytes == sizeof(T));
            std::vector<T> owned_in;
            const T* in_ptr = nullptr;
            if (direct) {
                owned_in.assign(static_cast<const T*>(std::as_const(a).data()) + c.channel * g.size,
                                static_cast<const T*>(std::as_const(a).data()) + (c.channel + 1) * g.size);
                in_ptr = owned_in.data();
            } else {
                owned_in = a.channel<T>(c.channel);
                in_ptr = owned_in.data();
            }
            if (d == 3) {
                const std::size_t nz = g.shape[0], ny = g.shape[1], nx = g.shape[2], slice = ny * nx;
                constexpr std::size_t kSlots = 4;
                std::vector<T> dz_ring(kSlots * slice), dy_ring(kSlots * slice), dx_ring(kSlots * slice);
                std::vector<T> h00(slice), h01(slice), h02(slice), h11(slice), h12(slice), h22(slice);
                std::vector<T> out_buf(direct ? 0 : g.size);
                T* out_ptr = direct ? (static_cast<T*>(a.data()) + c.channel * g.size) : out_buf.data();

                std::size_t produced = 0;
                auto produce_first = [&](std::size_t zz) {
                    const std::size_t slot = (zz % kSlots) * slice;
                    ridge_detail::deriv_z_slice(zz, nz, slice,
                                                [&](std::size_t k) { return in_ptr + k * slice; },
                                                dz_ring.data() + slot);
                    ridge_detail::deriv_y_slice(in_ptr + zz * slice, dy_ring.data() + slot, ny, nx);
                    ridge_detail::deriv_x_slice(in_ptr + zz * slice, dx_ring.data() + slot, ny, nx);
                };

                for (std::size_t z = 0; z < nz; ++z) {
                    const std::size_t need_hi = (z == 0) ? 2 : std::min<std::size_t>(nz - 1, z + 1);
                    while (produced <= need_hi) produce_first(produced++);
                    auto dz_at = [&](std::size_t k) { return dz_ring.data() + (k % kSlots) * slice; };
                    auto dy_at = [&](std::size_t k) { return dy_ring.data() + (k % kSlots) * slice; };
                    auto dx_at = [&](std::size_t k) { return dx_ring.data() + (k % kSlots) * slice; };
                    ridge_detail::deriv_z_slice(z, nz, slice, dz_at, h00.data());
                    ridge_detail::deriv_z_slice(z, nz, slice, dy_at, h01.data());
                    ridge_detail::deriv_z_slice(z, nz, slice, dx_at, h02.data());
                    ridge_detail::deriv_y_slice(dy_at(z), h11.data(), ny, nx);
                    ridge_detail::deriv_y_slice(dx_at(z), h12.data(), ny, nx);
                    ridge_detail::deriv_x_slice(dx_at(z), h22.data(), ny, nx);
                    ridge_detail::response_slice_3d(h00.data(), h01.data(), h02.data(),
                                                    h11.data(), h12.data(), h22.data(),
                                                    out_ptr + z * slice, slice,
                                                    t.sigma, t.gamma, t.beta1, t.beta2);
                }
                if (!direct) a.channel(c.channel, out_buf);
                return;
            }
            if (d == 2) {
                const std::size_t ny = g.shape[0], nx = g.shape[1];
                std::vector<T> dy(g.size), dx(g.size), h00(g.size), h01(g.size), h11(g.size);
                ridge_detail::deriv_y_slice(in_ptr, dy.data(), ny, nx);
                ridge_detail::deriv_x_slice(in_ptr, dx.data(), ny, nx);
                ridge_detail::deriv_y_slice(dy.data(), h00.data(), ny, nx);
                ridge_detail::deriv_y_slice(dx.data(), h01.data(), ny, nx);
                ridge_detail::deriv_x_slice(dx.data(), h11.data(), ny, nx);
                std::vector<T> out_buf(direct ? 0 : g.size);
                T* out_ptr = direct ? (static_cast<T*>(a.data()) + c.channel * g.size) : out_buf.data();
                for (std::size_t i = 0; i < g.size; ++i) {
                    double m[4] = {double(h00[i]), double(h01[i]), double(h01[i]), double(h11[i])};
                    out_ptr[i] = T(ridge_detail::response(m, 2, t.sigma, t.gamma, t.beta1, t.beta2));
                }
                if (!direct) a.channel(c.channel, out_buf);
                return;
            }
#endif
            auto input=a.channel<T>(c.channel);std::vector<T> first(g.size);
            std::vector<std::vector<T>> h(d*d,std::vector<T>(g.size));
            for(int q=0;q<d;++q) {
                for(std::size_t i=0;i<g.size;++i)first[i]=ridge_detail::derivative(input.data(),i,g.coord(i,q),g.shape[q],g.stride[q]);
                for(int r=0;r<=q;++r)for(std::size_t i=0;i<g.size;++i)
                    h[r*d+q][i]=h[q*d+r][i]=ridge_detail::derivative(first.data(),i,g.coord(i,r),g.shape[r],g.stride[r]);
            }
            for(std::size_t i=0;i<g.size;++i) {
                double matrix[9];for(int j=0;j<d*d;++j)matrix[j]=h[j][i];
                input[i]=T(ridge_detail::response(matrix,d,t.sigma,t.gamma,t.beta1,t.beta2));
            }
            a.channel(c.channel,input);
        };
        if(a.bytes==4)run(float{});else run(double{});
    }
    restore_valid(s);
}
}
