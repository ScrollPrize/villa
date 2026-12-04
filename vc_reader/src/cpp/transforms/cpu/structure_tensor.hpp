#pragma once
#include "../ops/structure_tensor.hpp"
#include "../shared/separable_filter.hpp"
#include "../shared/derived_field.hpp"
#include "../../symmetric_eigen.hpp"

namespace vcr::transforms {

namespace structure_tensor_detail {
using namespace filter_detail;
using namespace derived_field_detail;
// Correlation taps: out[i] = sum_k weights[k] * in[i + k - radius].
inline Taps torch_gaussian(double sigma) {
    const int radius = int(3 * sigma); Taps t{std::vector<double>(2 * radius + 1), radius}; double sum = 0;
    for (int k = -radius; k <= radius; ++k) sum += t.weights[k + radius] = std::exp(-double(k * k) / (2 * sigma * sigma));
    for (auto& w : t.weights) w /= sum;
    return t;
}
// SciPy _gaussian_kernel1d (order 0/1), reversed for correlation.
inline Taps scipy_gaussian(double sigma, int order, double truncate) {
    const int radius = int(truncate * sigma + .5); Taps t{std::vector<double>(2 * radius + 1), radius}; double sum = 0;
    for (int k = -radius; k <= radius; ++k) sum += t.weights[k + radius] = std::exp(-.5 / (sigma * sigma) * k * k);
    for (int k = -radius; k <= radius; ++k) {
        t.weights[k + radius] /= sum;
        if (order) t.weights[k + radius] *= double(k) / (sigma * sigma);  // phi(x) * (-x/sigma^2), reversed
    }
    return t;
}
// Holoborodko derivative as Torch conv taps (cross-correlation).
inline Taps pavel_derivative() { return {{2 / 96., 1 / 96., -16 / 96., -27 / 96., 0., 27 / 96., 16 / 96., -1 / 96., -2 / 96.}, 4}; }
inline Taps pavel_smooth() { return {{1 / 16., 4 / 16., 6 / 16., 4 / 16., 1 / 16.}, 2}; }
inline Taps identity() { return {{1.}, 0}; }

// Taps per axis for each gradient component, plus optional presmoothing.
inline std::vector<std::vector<Taps>> gradient_taps(const StructureTensor& t, std::size_t d) {
    std::vector<std::vector<Taps>> result(d, std::vector<Taps>(d));
    for (std::size_t a = 0; a < d; ++a) for (std::size_t b = 0; b < d; ++b) {
        if (t.derivative == Derivative::Pavel) result[a][b] = a == b ? pavel_derivative() : pavel_smooth();
        else result[a][b] = scipy_gaussian(t.sigma, a == b, t.truncate);
    }
    return result;
}
inline std::vector<Taps> integration_taps(const StructureTensor& t, std::size_t d) {
    if (t.rho <= 0) return std::vector<Taps>(d, identity());
    return std::vector<Taps>(d, t.derivative == Derivative::Pavel ? torch_gaussian(t.rho) : scipy_gaussian(t.rho, 0, t.truncate));
}
// Component order: zz, zy, zx, yy, yx, xx (3D) or yy, yx, xx (2D).
VCR_HD inline int component_count(int d) { return d * (d + 1) / 2; }
VCR_HD inline void component_axes(int c, int d, int& a, int& b) {
    for (a = 0; a < d; ++a) { const int row = d - a; if (c < row) { b = a + c; return; } c -= row; }
    a = 0; b = 0;
}

using vcr::math::symmetric_eigen;
// Eigenvector (array-axis order) and relative eigengap of one tensor: the
// normal uses the largest eigenvalue, gap (l1-l2)/l1; the tangent the smallest,
// gap (l2-l3)/l1 in 3D or (l1-l2)/l1 in 2D. A vanishing tensor gives zeros.
VCR_HD inline double principal(const double* components, int d, bool normal, double* vector) {
    double m[9];
    for (int c = 0; c < component_count(d); ++c) { int a, b; component_axes(c, d, a, b); m[a * d + b] = m[b * d + a] = components[c]; }
    double values[3], vectors[9]; symmetric_eigen(m, d, values, vectors);
    const double largest = values[d - 1];
    if (!(largest > 1e-12)) { for (int k = 0; k < d; ++k) vector[k] = 0; return 0; }
    const int column = normal ? d - 1 : 0;
    for (int k = 0; k < d; ++k) vector[k] = vectors[k * d + column];
    return normal ? (values[d - 1] - values[d - 2]) / largest : (values[1] - values[0]) / largest;
}

#if !defined(__CUDACC__)

// Compact 1D correlation kernel retaining symmetry metadata and nonzero taps.
struct CompactKernel {
    int radius = 0;
    bool is_identity = false;
    int symmetry = 0; // +1 symmetric (w[r-d]==w[r+d]), -1 antisymmetric (w[r-d]==-w[r+d], w[r]==0), 0 general
    std::vector<int> tap_pos;        // index k in [0, 2*radius]
    std::vector<double> weights;     // corresponding nonzero weight
    std::vector<double> full_weights;
};

inline CompactKernel make_kernel(const Taps& t) {
    CompactKernel k;
    k.radius = t.radius;
    k.is_identity = (t.radius == 0 && t.weights.size() == 1 && t.weights[0] == 1.0);
    k.full_weights = t.weights;
    if (t.radius > 0 && t.weights.size() == std::size_t(2 * t.radius + 1)) {
        const std::size_t r = std::size_t(t.radius);
        bool sym = true, asym = (t.weights[r] == 0.0);
        for (std::size_t d = 1; d <= r; ++d) {
            if (t.weights[r - d] != t.weights[r + d]) sym = false;
            if (t.weights[r - d] != -t.weights[r + d]) asym = false;
        }
        if (sym) k.symmetry = 1;
        else if (asym) k.symmetry = -1;
    }
    k.tap_pos.reserve(t.weights.size());
    k.weights.reserve(t.weights.size());
    for (std::size_t i = 0; i < t.weights.size(); ++i) {
        if (t.weights[i] != 0.0) {
            k.tap_pos.push_back(int(i));
            k.weights.push_back(t.weights[i]);
        }
    }
    return k;
}

// Weighted linear combination of `ntaps` equal-length rows/slices into `out`.
template<class T>
inline void combine_rows_scalar(const T* const* ptrs, const double* weights, std::size_t ntaps,
                                T* out, std::size_t count) {
    if (ntaps == 0) {
        std::fill_n(out, count, T(0));
        return;
    }
    constexpr std::size_t kBlock = 32;
    std::size_t i = 0;
    for (; i + kBlock <= count; i += kBlock) {
        double sum[kBlock]{};
        for (std::size_t k = 0; k < ntaps; ++k) {
            const T* src = ptrs[k] + i;
            const double w = weights[k];
            for (std::size_t j = 0; j < kBlock; ++j) sum[j] += w * double(src[j]);
        }
        for (std::size_t j = 0; j < kBlock; ++j) out[i + j] = T(sum[j]);
    }
    for (; i < count; ++i) {
        double sum = 0.0;
        for (std::size_t k = 0; k < ntaps; ++k) sum += weights[k] * double(ptrs[k][i]);
        out[i] = T(sum);
    }
}

template<class T>
inline void combine_sym_rows_scalar(const T* const* ptrs, const double* full_w, int r, int sym,
                                    T* out, std::size_t count) {
    constexpr std::size_t kBlock = 32;
    std::size_t i = 0;
    if (sym > 0) {
        const double wc = full_w[r];
        for (; i + kBlock <= count; i += kBlock) {
            double sum[kBlock];
            const T* csrc = ptrs[r] + i;
            for (std::size_t j = 0; j < kBlock; ++j) sum[j] = wc * double(csrc[j]);
            for (int d = 1; d <= r; ++d) {
                const double wd = full_w[r + d];
                if (wd == 0.0) continue;
                const T* lo = ptrs[r - d] + i;
                const T* hi = ptrs[r + d] + i;
                for (std::size_t j = 0; j < kBlock; ++j) sum[j] += wd * (double(lo[j]) + double(hi[j]));
            }
            for (std::size_t j = 0; j < kBlock; ++j) out[i + j] = T(sum[j]);
        }
        for (; i < count; ++i) {
            double s = wc * double(ptrs[r][i]);
            for (int d = 1; d <= r; ++d) {
                const double wd = full_w[r + d];
                if (wd != 0.0) s += wd * (double(ptrs[r - d][i]) + double(ptrs[r + d][i]));
            }
            out[i] = T(s);
        }
    } else {
        for (; i + kBlock <= count; i += kBlock) {
            double sum[kBlock]{};
            for (int d = 1; d <= r; ++d) {
                const double wd = full_w[r + d];
                if (wd == 0.0) continue;
                const T* lo = ptrs[r - d] + i;
                const T* hi = ptrs[r + d] + i;
                for (std::size_t j = 0; j < kBlock; ++j) sum[j] += wd * (double(hi[j]) - double(lo[j]));
            }
            for (std::size_t j = 0; j < kBlock; ++j) out[i + j] = T(sum[j]);
        }
        for (; i < count; ++i) {
            double s = 0.0;
            for (int d = 1; d <= r; ++d) {
                const double wd = full_w[r + d];
                if (wd != 0.0) s += wd * (double(ptrs[r + d][i]) - double(ptrs[r - d][i]));
            }
            out[i] = T(s);
        }
    }
}

template<class T>
inline void convolve_x_scalar(const T* padded, T* out, std::size_t count, const CompactKernel& kx) {
    if (kx.symmetry != 0) {
        const int r = kx.radius;
        const double* fw = kx.full_weights.data();
        constexpr std::size_t kBlock = 32;
        std::size_t i = 0;
        if (kx.symmetry > 0) {
            const double wc = fw[r];
            for (; i + kBlock <= count; i += kBlock) {
                double sum[kBlock];
                const T* csrc = padded + r + i;
                for (std::size_t j = 0; j < kBlock; ++j) sum[j] = wc * double(csrc[j]);
                for (int d = 1; d <= r; ++d) {
                    const double wd = fw[r + d];
                    if (wd == 0.0) continue;
                    const T* lo = padded + (r - d) + i;
                    const T* hi = padded + (r + d) + i;
                    for (std::size_t j = 0; j < kBlock; ++j) sum[j] += wd * (double(lo[j]) + double(hi[j]));
                }
                for (std::size_t j = 0; j < kBlock; ++j) out[i + j] = T(sum[j]);
            }
            for (; i < count; ++i) {
                double s = wc * double(padded[std::size_t(r) + i]);
                for (int d = 1; d <= r; ++d) {
                    const double wd = fw[r + d];
                    if (wd != 0.0) s += wd * (double(padded[std::size_t(r - d) + i]) + double(padded[std::size_t(r + d) + i]));
                }
                out[i] = T(s);
            }
        } else {
            for (; i + kBlock <= count; i += kBlock) {
                double sum[kBlock]{};
                for (int d = 1; d <= r; ++d) {
                    const double wd = fw[r + d];
                    if (wd == 0.0) continue;
                    const T* lo = padded + (r - d) + i;
                    const T* hi = padded + (r + d) + i;
                    for (std::size_t j = 0; j < kBlock; ++j) sum[j] += wd * (double(hi[j]) - double(lo[j]));
                }
                for (std::size_t j = 0; j < kBlock; ++j) out[i + j] = T(sum[j]);
            }
            for (; i < count; ++i) {
                double s = 0.0;
                for (int d = 1; d <= r; ++d) {
                    const double wd = fw[r + d];
                    if (wd != 0.0) s += wd * (double(padded[std::size_t(r + d) + i]) - double(padded[std::size_t(r - d) + i]));
                }
                out[i] = T(s);
            }
        }
        return;
    }
    const std::size_t ntaps = kx.weights.size();
    if (ntaps == 0) {
        std::fill_n(out, count, T(0));
        return;
    }
    const int* pos = kx.tap_pos.data();
    const double* w = kx.weights.data();
    constexpr std::size_t kBlock = 32;
    std::size_t i = 0;
    for (; i + kBlock <= count; i += kBlock) {
        double sum[kBlock]{};
        for (std::size_t k = 0; k < ntaps; ++k) {
            const T* src = padded + pos[k] + i;
            const double wk = w[k];
            for (std::size_t j = 0; j < kBlock; ++j) sum[j] += wk * double(src[j]);
        }
        for (std::size_t j = 0; j < kBlock; ++j) out[i + j] = T(sum[j]);
    }
    for (; i < count; ++i) {
        double sum = 0.0;
        for (std::size_t k = 0; k < ntaps; ++k) sum += w[k] * double(padded[std::size_t(pos[k]) + i]);
        out[i] = T(sum);
    }
}

#if defined(VCR_EIGEN_HAVE_AVX2)
template<class T>
VCR_EIGEN_AVX2_HELPER void combine_rows_avx2_body(
    const T* const* ptrs, const double* weights, std::size_t ntaps, T* out, std::size_t count) {
    if (ntaps == 0) { std::fill_n(out, count, T(0)); return; }
    std::size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
        for (std::size_t k = 0; k < ntaps; ++k) {
            const T* src = ptrs[k] + i;
            const __m256d w = _mm256_set1_pd(weights[k]);
            s0 = _mm256_add_pd(s0, _mm256_mul_pd(w, vcr::math::detail::load4_pd(src)));
            s1 = _mm256_add_pd(s1, _mm256_mul_pd(w, vcr::math::detail::load4_pd(src + 4)));
        }
        vcr::math::detail::store4_pd(out + i, s0);
        vcr::math::detail::store4_pd(out + i + 4, s1);
    }
    for (; i + 4 <= count; i += 4) {
        __m256d s0 = _mm256_setzero_pd();
        for (std::size_t k = 0; k < ntaps; ++k) {
            const __m256d w = _mm256_set1_pd(weights[k]);
            s0 = _mm256_add_pd(s0, _mm256_mul_pd(w, vcr::math::detail::load4_pd(ptrs[k] + i)));
        }
        vcr::math::detail::store4_pd(out + i, s0);
    }
    for (; i < count; ++i) {
        double s = 0.0;
        for (std::size_t k = 0; k < ntaps; ++k) s += weights[k] * double(ptrs[k][i]);
        out[i] = T(s);
    }
}

template<class T>
VCR_EIGEN_AVX2_HELPER void combine_sym_rows_avx2_body(
    const T* const* ptrs, const double* fw, int r, int sym, T* out, std::size_t count) {
    std::size_t i = 0;
    if (sym > 0) {
        const __m256d wc = _mm256_set1_pd(fw[r]);
        const double wcs = fw[r];
        for (; i + 8 <= count; i += 8) {
            const T* csrc = ptrs[r] + i;
            __m256d s0 = _mm256_mul_pd(wc, vcr::math::detail::load4_pd(csrc));
            __m256d s1 = _mm256_mul_pd(wc, vcr::math::detail::load4_pd(csrc + 4));
            for (int d = 1; d <= r; ++d) {
                const double wds = fw[r + d];
                if (wds == 0.0) continue;
                const __m256d wd = _mm256_set1_pd(wds);
                const T* lo = ptrs[r - d] + i;
                const T* hi = ptrs[r + d] + i;
                s0 = _mm256_add_pd(s0, _mm256_mul_pd(wd, _mm256_add_pd(vcr::math::detail::load4_pd(lo), vcr::math::detail::load4_pd(hi))));
                s1 = _mm256_add_pd(s1, _mm256_mul_pd(wd, _mm256_add_pd(vcr::math::detail::load4_pd(lo + 4), vcr::math::detail::load4_pd(hi + 4))));
            }
            vcr::math::detail::store4_pd(out + i, s0);
            vcr::math::detail::store4_pd(out + i + 4, s1);
        }
        for (; i + 4 <= count; i += 4) {
            __m256d s0 = _mm256_mul_pd(wc, vcr::math::detail::load4_pd(ptrs[r] + i));
            for (int d = 1; d <= r; ++d) {
                const double wds = fw[r + d];
                if (wds == 0.0) continue;
                const __m256d wd = _mm256_set1_pd(wds);
                s0 = _mm256_add_pd(s0, _mm256_mul_pd(wd, _mm256_add_pd(vcr::math::detail::load4_pd(ptrs[r - d] + i), vcr::math::detail::load4_pd(ptrs[r + d] + i))));
            }
            vcr::math::detail::store4_pd(out + i, s0);
        }
        for (; i < count; ++i) {
            double s = wcs * double(ptrs[r][i]);
            for (int d = 1; d <= r; ++d) {
                const double wds = fw[r + d];
                if (wds != 0.0) s += wds * (double(ptrs[r - d][i]) + double(ptrs[r + d][i]));
            }
            out[i] = T(s);
        }
    } else {
        for (; i + 8 <= count; i += 8) {
            __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
            for (int d = 1; d <= r; ++d) {
                const double wds = fw[r + d];
                if (wds == 0.0) continue;
                const __m256d wd = _mm256_set1_pd(wds);
                const T* lo = ptrs[r - d] + i;
                const T* hi = ptrs[r + d] + i;
                s0 = _mm256_add_pd(s0, _mm256_mul_pd(wd, _mm256_sub_pd(vcr::math::detail::load4_pd(hi), vcr::math::detail::load4_pd(lo))));
                s1 = _mm256_add_pd(s1, _mm256_mul_pd(wd, _mm256_sub_pd(vcr::math::detail::load4_pd(hi + 4), vcr::math::detail::load4_pd(lo + 4))));
            }
            vcr::math::detail::store4_pd(out + i, s0);
            vcr::math::detail::store4_pd(out + i + 4, s1);
        }
        for (; i + 4 <= count; i += 4) {
            __m256d s0 = _mm256_setzero_pd();
            for (int d = 1; d <= r; ++d) {
                const double wds = fw[r + d];
                if (wds == 0.0) continue;
                const __m256d wd = _mm256_set1_pd(wds);
                s0 = _mm256_add_pd(s0, _mm256_mul_pd(wd, _mm256_sub_pd(vcr::math::detail::load4_pd(ptrs[r + d] + i), vcr::math::detail::load4_pd(ptrs[r - d] + i))));
            }
            vcr::math::detail::store4_pd(out + i, s0);
        }
        for (; i < count; ++i) {
            double s = 0.0;
            for (int d = 1; d <= r; ++d) {
                const double wds = fw[r + d];
                if (wds != 0.0) s += wds * (double(ptrs[r + d][i]) - double(ptrs[r - d][i]));
            }
            out[i] = T(s);
        }
    }
}

template<class T>
VCR_EIGEN_AVX2_ATTR inline void combine_rows_avx2(
    const T* const* ptrs, const double* weights, std::size_t ntaps, T* out, std::size_t count) {
    combine_rows_avx2_body(ptrs, weights, ntaps, out, count);
}

template<class T>
VCR_EIGEN_AVX2_ATTR inline void combine_sym_rows_avx2(
    const T* const* ptrs, const double* fw, int r, int sym, T* out, std::size_t count) {
    combine_sym_rows_avx2_body(ptrs, fw, r, sym, out, count);
}

// Fused dual Z-pass when derivative and smoothing kernels share the same input slices.
template<class T>
VCR_EIGEN_AVX2_ATTR inline void combine_z_pair_avx2(
    const T* const* ptrs_d, const double* fw_d, int rd,
    const T* const* ptrs_s, const double* fw_s, int rs,
    T* out_d, T* out_s, std::size_t count) {
    const __m256d wsc = _mm256_set1_pd(fw_s[rs]);
    const double wscs = fw_s[rs];
    const int r_shared = std::min(rd, rs);
    std::size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        const T* csrc = ptrs_s[rs] + i;
        __m256d sd0 = _mm256_setzero_pd(), sd1 = _mm256_setzero_pd();
        __m256d ss0 = _mm256_mul_pd(wsc, vcr::math::detail::load4_pd(csrc));
        __m256d ss1 = _mm256_mul_pd(wsc, vcr::math::detail::load4_pd(csrc + 4));
        for (int d = 1; d <= r_shared; ++d) {
            const T* lo = ptrs_d[rd - d] + i;
            const T* hi = ptrs_d[rd + d] + i;
            const __m256d lo0 = vcr::math::detail::load4_pd(lo), hi0 = vcr::math::detail::load4_pd(hi);
            const __m256d lo1 = vcr::math::detail::load4_pd(lo + 4), hi1 = vcr::math::detail::load4_pd(hi + 4);
            const double wd = fw_d[rd + d];
            if (wd != 0.0) {
                const __m256d vwd = _mm256_set1_pd(wd);
                sd0 = _mm256_add_pd(sd0, _mm256_mul_pd(vwd, _mm256_sub_pd(hi0, lo0)));
                sd1 = _mm256_add_pd(sd1, _mm256_mul_pd(vwd, _mm256_sub_pd(hi1, lo1)));
            }
            const double ws = fw_s[rs + d];
            if (ws != 0.0) {
                const __m256d vws = _mm256_set1_pd(ws);
                ss0 = _mm256_add_pd(ss0, _mm256_mul_pd(vws, _mm256_add_pd(lo0, hi0)));
                ss1 = _mm256_add_pd(ss1, _mm256_mul_pd(vws, _mm256_add_pd(lo1, hi1)));
            }
        }
        for (int d = r_shared + 1; d <= rd; ++d) {
            const double wd = fw_d[rd + d];
            if (wd == 0.0) continue;
            const __m256d vwd = _mm256_set1_pd(wd);
            const T* lo = ptrs_d[rd - d] + i;
            const T* hi = ptrs_d[rd + d] + i;
            sd0 = _mm256_add_pd(sd0, _mm256_mul_pd(vwd, _mm256_sub_pd(vcr::math::detail::load4_pd(hi), vcr::math::detail::load4_pd(lo))));
            sd1 = _mm256_add_pd(sd1, _mm256_mul_pd(vwd, _mm256_sub_pd(vcr::math::detail::load4_pd(hi + 4), vcr::math::detail::load4_pd(lo + 4))));
        }
        for (int d = r_shared + 1; d <= rs; ++d) {
            const double ws = fw_s[rs + d];
            if (ws == 0.0) continue;
            const __m256d vws = _mm256_set1_pd(ws);
            const T* lo = ptrs_s[rs - d] + i;
            const T* hi = ptrs_s[rs + d] + i;
            ss0 = _mm256_add_pd(ss0, _mm256_mul_pd(vws, _mm256_add_pd(vcr::math::detail::load4_pd(lo), vcr::math::detail::load4_pd(hi))));
            ss1 = _mm256_add_pd(ss1, _mm256_mul_pd(vws, _mm256_add_pd(vcr::math::detail::load4_pd(lo + 4), vcr::math::detail::load4_pd(hi + 4))));
        }
        vcr::math::detail::store4_pd(out_d + i, sd0);
        vcr::math::detail::store4_pd(out_d + i + 4, sd1);
        vcr::math::detail::store4_pd(out_s + i, ss0);
        vcr::math::detail::store4_pd(out_s + i + 4, ss1);
    }
    for (; i < count; ++i) {
        double sd = 0.0, ss = wscs * double(ptrs_s[rs][i]);
        for (int d = 1; d <= rd; ++d) {
            const double wd = fw_d[rd + d];
            if (wd != 0.0) sd += wd * (double(ptrs_d[rd + d][i]) - double(ptrs_d[rd - d][i]));
        }
        for (int d = 1; d <= rs; ++d) {
            const double ws = fw_s[rs + d];
            if (ws != 0.0) ss += ws * (double(ptrs_s[rs - d][i]) + double(ptrs_s[rs + d][i]));
        }
        out_d[i] = T(sd);
        out_s[i] = T(ss);
    }
}

template<class T>
VCR_EIGEN_AVX2_ATTR inline void principal_slice_3d_avx2(
    const T* const* comp, std::size_t n, bool normal,
    T* out0, T* out1, T* out2, T* gap_out, int o0, int o1, int o2) {
    const __m256d sign_mask = _mm256_set1_pd(-0.0);
    const __m256d eps = _mm256_set1_pd(1e-12);
    const int order[3] = {o0, o1, o2};

    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m256d a00 = vcr::math::detail::load4_pd(comp[0] + i);
        const __m256d a01 = vcr::math::detail::load4_pd(comp[1] + i);
        const __m256d a02 = vcr::math::detail::load4_pd(comp[2] + i);
        const __m256d a11 = vcr::math::detail::load4_pd(comp[3] + i);
        const __m256d a12 = vcr::math::detail::load4_pd(comp[4] + i);
        const __m256d a22 = vcr::math::detail::load4_pd(comp[5] + i);
        __m256d l0, l1, l2, vx, vy, vz;
        const int fb = vcr::math::detail::principal_3x3_4_avx2(
            a00, a01, a02, a11, a12, a22, normal, l0, l1, l2, vx, vy, vz);

        // Sign-normalize: largest-magnitude component becomes positive.
        const __m256d ax = _mm256_andnot_pd(sign_mask, vx);
        const __m256d ay = _mm256_andnot_pd(sign_mask, vy);
        const __m256d az = _mm256_andnot_pd(sign_mask, vz);
        const __m256d y_gt_x = _mm256_cmp_pd(ay, ax, _CMP_GT_OQ);
        const __m256d max_xy = _mm256_blendv_pd(ax, ay, y_gt_x);
        const __m256d lead_xy = _mm256_blendv_pd(vx, vy, y_gt_x);
        const __m256d z_gt_xy = _mm256_cmp_pd(az, max_xy, _CMP_GT_OQ);
        const __m256d lead = _mm256_blendv_pd(lead_xy, vz, z_gt_xy);
        const __m256d flip = _mm256_and_pd(lead, sign_mask);
        vx = _mm256_xor_pd(vx, flip);
        vy = _mm256_xor_pd(vy, flip);
        vz = _mm256_xor_pd(vz, flip);

        const __m256d valid = _mm256_cmp_pd(l2, eps, _CMP_GT_OQ);
        const __m256d safe_l2 = _mm256_blendv_pd(_mm256_set1_pd(1.0), l2, valid);
        const __m256d num = normal ? _mm256_sub_pd(l2, l1) : _mm256_sub_pd(l1, l0);
        const __m256d gap = _mm256_and_pd(valid, _mm256_div_pd(num, safe_l2));
        vx = _mm256_and_pd(valid, vx);
        vy = _mm256_and_pd(valid, vy);
        vz = _mm256_and_pd(valid, vz);

        const __m256d vecs[3] = {vx, vy, vz};
        vcr::math::detail::store4_pd(out0 + i, vecs[order[0]]);
        vcr::math::detail::store4_pd(out1 + i, vecs[order[1]]);
        vcr::math::detail::store4_pd(out2 + i, vecs[order[2]]);
        if (gap_out) vcr::math::detail::store4_pd(gap_out + i, gap);

        if (fb) {
            for (int lane = 0; lane < 4; ++lane) {
                if (!(fb & (1 << lane))) continue;
                const std::size_t idx = i + std::size_t(lane);
                double tensor[6], vec[3];
                for (int c = 0; c < 6; ++c) tensor[c] = double(comp[c][idx]);
                const double g = principal(tensor, 3, normal, vec);
                out0[idx] = T(vec[order[0]]);
                out1[idx] = T(vec[order[1]]);
                out2[idx] = T(vec[order[2]]);
                if (gap_out) gap_out[idx] = T(g);
            }
        }
    }
    for (; i < n; ++i) {
        double tensor[6], vec[3];
        for (int c = 0; c < 6; ++c) tensor[c] = double(comp[c][i]);
        const double g = principal(tensor, 3, normal, vec);
        out0[i] = T(vec[order[0]]);
        out1[i] = T(vec[order[1]]);
        out2[i] = T(vec[order[2]]);
        if (gap_out) gap_out[i] = T(g);
    }
}

// Whole-slice fused Y -> X correlation inside a single AVX2 target region with
// symmetric/antisymmetric tap folding and full double accumulation (matching
// derived-filter double precision semantics across both float and double inputs).
template<class T>
VCR_EIGEN_AVX2_ATTR inline void convolve_yx_slice_avx2(
    const T* in, T* out, std::size_t ny, std::size_t nx,
    bool ky_id, int ky_sym, const int* ky_pos, const double* ky_w, const double* ky_fw, std::size_t ky_n, int ky_r,
    bool kx_id, int kx_sym, const int* kx_pos, const double* kx_w, const double* kx_fw, std::size_t kx_n, int kx_r,
    Boundary edge, const long long* x_idx, T* row, const T** ptrs, double* wbuf) {
    const std::size_t rx_u = std::size_t(kx_r);
    const std::size_t ry_u = std::size_t(ky_r);
    const std::size_t row_len = nx + 2 * rx_u;
    const std::size_t y_span = std::size_t(2 * ky_r + 1);

    for (std::size_t y = 0; y < ny; ++y) {
        T* y_dst = kx_id ? (out + y * nx) : (row + rx_u);
        if (ky_id) {
            if (!kx_id || in != out) std::copy_n(in + y * nx, nx, y_dst);
        } else {
            const bool interior_y = (y >= ry_u && y + ry_u < ny);
            bool all_valid = interior_y;
            if (interior_y) {
                for (std::size_t k = 0; k < y_span; ++k)
                    ptrs[k] = in + (y + k - ry_u) * nx;
            } else {
                all_valid = true;
                for (std::size_t k = 0; k < y_span; ++k) {
                    const long long yy = neighbour(static_cast<long long>(y) + static_cast<long long>(k) - ky_r,
                                                   static_cast<long long>(ny), edge);
                    if (yy < 0) {
                        all_valid = false;
                        ptrs[k] = nullptr;
                    } else {
                        ptrs[k] = in + std::size_t(yy) * nx;
                    }
                }
            }
            if (all_valid && ky_sym != 0) {
                combine_sym_rows_avx2_body(ptrs, ky_fw, ky_r, ky_sym, y_dst, nx);
            } else {
                std::size_t m = 0;
                for (std::size_t k = 0; k < ky_n; ++k) {
                    const T* p = ptrs[ky_pos[k]];
                    if (p) { ptrs[m] = p; wbuf[m] = ky_w[k]; ++m; }
                }
                combine_rows_avx2_body(ptrs, wbuf, m, y_dst, nx);
            }
        }
        if (kx_id) continue;

        for (std::size_t x = 0; x < rx_u; ++x)
            row[x] = x_idx[x] < 0 ? T(0) : row[rx_u + std::size_t(x_idx[x])];
        for (std::size_t x = rx_u + nx; x < row_len; ++x)
            row[x] = x_idx[x] < 0 ? T(0) : row[rx_u + std::size_t(x_idx[x])];

        T* out_row = out + y * nx;
        if (kx_sym > 0) {
            const __m256d wc = _mm256_set1_pd(kx_fw[kx_r]);
            const double wcs = kx_fw[kx_r];
            std::size_t i = 0;
            for (; i + 8 <= nx; i += 8) {
                const T* csrc = row + kx_r + i;
                __m256d s0 = _mm256_mul_pd(wc, vcr::math::detail::load4_pd(csrc));
                __m256d s1 = _mm256_mul_pd(wc, vcr::math::detail::load4_pd(csrc + 4));
                for (int d = 1; d <= kx_r; ++d) {
                    const double wds = kx_fw[kx_r + d];
                    if (wds == 0.0) continue;
                    const __m256d wd = _mm256_set1_pd(wds);
                    const T* lo = row + (kx_r - d) + i;
                    const T* hi = row + (kx_r + d) + i;
                    s0 = _mm256_add_pd(s0, _mm256_mul_pd(wd, _mm256_add_pd(vcr::math::detail::load4_pd(lo), vcr::math::detail::load4_pd(hi))));
                    s1 = _mm256_add_pd(s1, _mm256_mul_pd(wd, _mm256_add_pd(vcr::math::detail::load4_pd(lo + 4), vcr::math::detail::load4_pd(hi + 4))));
                }
                vcr::math::detail::store4_pd(out_row + i, s0);
                vcr::math::detail::store4_pd(out_row + i + 4, s1);
            }
            for (; i + 4 <= nx; i += 4) {
                __m256d s0 = _mm256_mul_pd(wc, vcr::math::detail::load4_pd(row + kx_r + i));
                for (int d = 1; d <= kx_r; ++d) {
                    const double wds = kx_fw[kx_r + d];
                    if (wds == 0.0) continue;
                    const __m256d wd = _mm256_set1_pd(wds);
                    s0 = _mm256_add_pd(s0, _mm256_mul_pd(wd, _mm256_add_pd(vcr::math::detail::load4_pd(row + (kx_r - d) + i), vcr::math::detail::load4_pd(row + (kx_r + d) + i))));
                }
                vcr::math::detail::store4_pd(out_row + i, s0);
            }
            for (; i < nx; ++i) {
                double s = wcs * double(row[rx_u + i]);
                for (int d = 1; d <= kx_r; ++d) {
                    const double wds = kx_fw[kx_r + d];
                    if (wds != 0.0) s += wds * (double(row[std::size_t(kx_r - d) + i]) + double(row[std::size_t(kx_r + d) + i]));
                }
                out_row[i] = T(s);
            }
        } else if (kx_sym < 0) {
            std::size_t i = 0;
            for (; i + 8 <= nx; i += 8) {
                __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
                for (int d = 1; d <= kx_r; ++d) {
                    const double wds = kx_fw[kx_r + d];
                    if (wds == 0.0) continue;
                    const __m256d wd = _mm256_set1_pd(wds);
                    const T* lo = row + (kx_r - d) + i;
                    const T* hi = row + (kx_r + d) + i;
                    s0 = _mm256_add_pd(s0, _mm256_mul_pd(wd, _mm256_sub_pd(vcr::math::detail::load4_pd(hi), vcr::math::detail::load4_pd(lo))));
                    s1 = _mm256_add_pd(s1, _mm256_mul_pd(wd, _mm256_sub_pd(vcr::math::detail::load4_pd(hi + 4), vcr::math::detail::load4_pd(lo + 4))));
                }
                vcr::math::detail::store4_pd(out_row + i, s0);
                vcr::math::detail::store4_pd(out_row + i + 4, s1);
            }
            for (; i + 4 <= nx; i += 4) {
                __m256d s0 = _mm256_setzero_pd();
                for (int d = 1; d <= kx_r; ++d) {
                    const double wds = kx_fw[kx_r + d];
                    if (wds == 0.0) continue;
                    const __m256d wd = _mm256_set1_pd(wds);
                    s0 = _mm256_add_pd(s0, _mm256_mul_pd(wd, _mm256_sub_pd(vcr::math::detail::load4_pd(row + (kx_r + d) + i), vcr::math::detail::load4_pd(row + (kx_r - d) + i))));
                }
                vcr::math::detail::store4_pd(out_row + i, s0);
            }
            for (; i < nx; ++i) {
                double s = 0.0;
                for (int d = 1; d <= kx_r; ++d) {
                    const double wds = kx_fw[kx_r + d];
                    if (wds != 0.0) s += wds * (double(row[std::size_t(kx_r + d) + i]) - double(row[std::size_t(kx_r - d) + i]));
                }
                out_row[i] = T(s);
            }
        } else {
            if (kx_n == 0) { std::fill_n(out_row, nx, T(0)); continue; }
            std::size_t i = 0;
            for (; i + 8 <= nx; i += 8) {
                __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
                for (std::size_t k = 0; k < kx_n; ++k) {
                    const T* src = row + kx_pos[k] + i;
                    const __m256d wk = _mm256_set1_pd(kx_w[k]);
                    s0 = _mm256_add_pd(s0, _mm256_mul_pd(wk, vcr::math::detail::load4_pd(src)));
                    s1 = _mm256_add_pd(s1, _mm256_mul_pd(wk, vcr::math::detail::load4_pd(src + 4)));
                }
                vcr::math::detail::store4_pd(out_row + i, s0);
                vcr::math::detail::store4_pd(out_row + i + 4, s1);
            }
            for (; i + 4 <= nx; i += 4) {
                __m256d s0 = _mm256_setzero_pd();
                for (std::size_t k = 0; k < kx_n; ++k) {
                    const __m256d wk = _mm256_set1_pd(kx_w[k]);
                    s0 = _mm256_add_pd(s0, _mm256_mul_pd(wk, vcr::math::detail::load4_pd(row + kx_pos[k] + i)));
                }
                vcr::math::detail::store4_pd(out_row + i, s0);
            }
            for (; i < nx; ++i) {
                double s = 0.0;
                for (std::size_t k = 0; k < kx_n; ++k) s += kx_w[k] * double(row[std::size_t(kx_pos[k]) + i]);
                out_row[i] = T(s);
            }
        }
    }
}
#endif

// Reusable scratch for L1/L2 slice-fused Y -> X correlation.
template<class T>
struct SliceScratch {
    std::vector<T> row_buf;
    std::vector<const T*> ptrs;
    std::vector<const T*> ptrs2;
    std::vector<double> weights;
    std::vector<long long> x_idx;
    std::size_t cached_nx = 0;
    int cached_rx = -1;
    Boundary cached_x_edge = Boundary::Zero;

    void prepare_x(std::size_t nx, int rx, Boundary edge) {
        if (cached_nx == nx && cached_rx == rx && cached_x_edge == edge) return;
        cached_nx = nx; cached_rx = rx; cached_x_edge = edge;
        const std::size_t total = nx + 2 * std::size_t(rx);
        x_idx.resize(total);
        for (std::size_t i = 0; i < total; ++i)
            x_idx[i] = neighbour(static_cast<long long>(i) - rx, static_cast<long long>(nx), edge);
        row_buf.resize(total);
    }
};

// Fused 2D Y -> X correlation on a single (ny, nx) slice.
template<class T>
inline void convolve_yx_slice(const T* in, T* out, std::size_t ny, std::size_t nx,
                              const CompactKernel& ky, const CompactKernel& kx,
                              Boundary edge, SliceScratch<T>& scratch) {
    if (ky.is_identity && kx.is_identity) {
        if (in != out) std::copy_n(in, ny * nx, out);
        return;
    }
    if (!ky.is_identity) {
        const std::size_t y_span = std::size_t(2 * ky.radius + 1);
        if (scratch.ptrs.size() < y_span) scratch.ptrs.resize(y_span);
        if (scratch.weights.size() < y_span) scratch.weights.resize(y_span);
    }
    if (!kx.is_identity) {
        scratch.prepare_x(nx, kx.radius, edge);
    }
#if defined(VCR_EIGEN_HAVE_AVX2)
    if (vcr::math::detail::eigen_avx2_available()) {
        convolve_yx_slice_avx2(
            in, out, ny, nx,
            ky.is_identity, ky.symmetry, ky.tap_pos.data(), ky.weights.data(), ky.full_weights.data(), ky.weights.size(), ky.radius,
            kx.is_identity, kx.symmetry, kx.tap_pos.data(), kx.weights.data(), kx.full_weights.data(), kx.weights.size(), kx.radius,
            edge, scratch.x_idx.data(), scratch.row_buf.data(), scratch.ptrs.data(), scratch.weights.data());
        return;
    }
#endif
    const std::size_t rx_u = std::size_t(kx.radius);
    const std::size_t ry_u = std::size_t(ky.radius);
    const std::size_t y_span = std::size_t(2 * ky.radius + 1);
    T* row = scratch.row_buf.data();
    const long long* x_idx = scratch.x_idx.data();
    const std::size_t row_len = nx + 2 * rx_u;
    for (std::size_t y = 0; y < ny; ++y) {
        T* y_dst = kx.is_identity ? (out + y * nx) : (row + rx_u);
        if (ky.is_identity) {
            if (!kx.is_identity || in != out) std::copy_n(in + y * nx, nx, y_dst);
        } else {
            const bool interior_y = (y >= ry_u && y + ry_u < ny);
            bool all_valid = interior_y;
            if (interior_y) {
                for (std::size_t k = 0; k < y_span; ++k)
                    scratch.ptrs[k] = in + (y + k - ry_u) * nx;
            } else {
                all_valid = true;
                for (std::size_t k = 0; k < y_span; ++k) {
                    const long long yy = neighbour(static_cast<long long>(y) + static_cast<long long>(k) - ky.radius,
                                                   static_cast<long long>(ny), edge);
                    if (yy < 0) { all_valid = false; scratch.ptrs[k] = nullptr; }
                    else scratch.ptrs[k] = in + std::size_t(yy) * nx;
                }
            }
            if (all_valid && ky.symmetry != 0) {
                combine_sym_rows_scalar(scratch.ptrs.data(), ky.full_weights.data(), ky.radius, ky.symmetry, y_dst, nx);
            } else {
                std::size_t m = 0;
                for (std::size_t k = 0; k < ky.weights.size(); ++k) {
                    const T* p = scratch.ptrs[ky.tap_pos[k]];
                    if (p) { scratch.ptrs[m] = p; scratch.weights[m] = ky.weights[k]; ++m; }
                }
                combine_rows_scalar(scratch.ptrs.data(), scratch.weights.data(), m, y_dst, nx);
            }
        }
        if (kx.is_identity) continue;
        for (std::size_t x = 0; x < rx_u; ++x)
            row[x] = x_idx[x] < 0 ? T(0) : row[rx_u + std::size_t(x_idx[x])];
        for (std::size_t x = rx_u + nx; x < row_len; ++x)
            row[x] = x_idx[x] < 0 ? T(0) : row[rx_u + std::size_t(x_idx[x])];
        convolve_x_scalar(row, out + y * nx, nx, kx);
    }
}

// Convolve one Z output slice from a ring buffer or flat volume via slice_at(z_index).
template<class T, class SliceAt>
inline void convolve_z_slice(std::size_t z, std::size_t nz, std::size_t slice_size,
                             const CompactKernel& kz, Boundary edge,
                             SliceAt&& slice_at, T* out, SliceScratch<T>& scratch) {
    if (kz.is_identity) {
        std::copy_n(slice_at(z), slice_size, out);
        return;
    }
    const std::size_t span = std::size_t(2 * kz.radius + 1);
    if (scratch.ptrs.size() < span) scratch.ptrs.resize(span);
    if (scratch.weights.size() < span) scratch.weights.resize(span);
    bool all_valid = true;
    for (std::size_t k = 0; k < span; ++k) {
        const long long zz = neighbour(static_cast<long long>(z) + static_cast<long long>(k) - kz.radius,
                                       static_cast<long long>(nz), edge);
        if (zz < 0) { all_valid = false; scratch.ptrs[k] = nullptr; }
        else scratch.ptrs[k] = slice_at(std::size_t(zz));
    }
    if (all_valid && kz.symmetry != 0) {
#if defined(VCR_EIGEN_HAVE_AVX2)
        if (vcr::math::detail::eigen_avx2_available()) {
            combine_sym_rows_avx2(scratch.ptrs.data(), kz.full_weights.data(), kz.radius, kz.symmetry, out, slice_size);
            return;
        }
#endif
        combine_sym_rows_scalar(scratch.ptrs.data(), kz.full_weights.data(), kz.radius, kz.symmetry, out, slice_size);
        return;
    }
    std::size_t m = 0;
    for (std::size_t k = 0; k < kz.weights.size(); ++k) {
        const T* p = scratch.ptrs[kz.tap_pos[k]];
        if (p) {
            scratch.ptrs[m] = p;
            scratch.weights[m] = kz.weights[k];
            ++m;
        }
    }
#if defined(VCR_EIGEN_HAVE_AVX2)
    if (vcr::math::detail::eigen_avx2_available()) {
        combine_rows_avx2(scratch.ptrs.data(), scratch.weights.data(), m, out, slice_size);
        return;
    }
#endif
    combine_rows_scalar(scratch.ptrs.data(), scratch.weights.data(), m, out, slice_size);
}

// Compute the highest source slice index needed by output slice `z` under `kz` and `edge`.
inline std::size_t max_needed_z(std::size_t z, std::size_t nz, const CompactKernel& kz, Boundary edge) {
    std::size_t hi = 0;
    for (int pos : kz.tap_pos) {
        const long long zz = neighbour(static_cast<long long>(z) + pos - kz.radius,
                                       static_cast<long long>(nz), edge);
        if (zz >= 0 && std::size_t(zz) > hi) hi = std::size_t(zz);
    }
    return hi;
}

// Fast slice-fused 3D separable correlation from `in` into `out` (in != out).
template<class T>
inline void separable_3d(const T* in, T* out, std::size_t nz, std::size_t ny, std::size_t nx,
                         const std::vector<Taps>& taps, Boundary edge,
                         std::vector<T>& z_slice, SliceScratch<T>& scratch) {
    const CompactKernel kz = make_kernel(taps[0]);
    const CompactKernel ky = make_kernel(taps[1]);
    const CompactKernel kx = make_kernel(taps[2]);
    const std::size_t slice = ny * nx;
    if (kz.is_identity) {
        for (std::size_t z = 0; z < nz; ++z)
            convolve_yx_slice(in + z * slice, out + z * slice, ny, nx, ky, kx, edge, scratch);
        return;
    }
    z_slice.resize(slice);
    for (std::size_t z = 0; z < nz; ++z) {
        convolve_z_slice(z, nz, slice, kz, edge,
                         [&](std::size_t zz) { return in + zz * slice; },
                         z_slice.data(), scratch);
        convolve_yx_slice(z_slice.data(), out + z * slice, ny, nx, ky, kx, edge, scratch);
    }
}

// Reusable workspace for streaming 3D structure tensor computation (also used by CED).
template<class T>
struct StreamWorkspace3D {
    std::vector<T> base_ring;
    std::vector<T> presmooth_z;
    std::vector<T> dz_slice, sz_slice;
    std::vector<T> gz_slice, gy_slice, gx_slice;
    std::vector<T> comp_ring[6];
    std::vector<T> int_z_slice;
    std::vector<T> out_slice[6];
    SliceScratch<T> scratch;
};

// Stream 3D gradients (gz, gy, gx) slice-by-slice in L2 cache without allocating full 3D
// intermediate volumes, sharing the Z smoothing pass between gy and gx.
template<class T, class GradCallback>
inline void stream_gradients_3d(const StructureTensor& t, const T* input,
                                std::size_t nz, std::size_t ny, std::size_t nx,
                                StreamWorkspace3D<T>& ws, GradCallback&& on_grad_slice) {
    const std::size_t slice = ny * nx;
    const auto g_taps = gradient_taps(t, 3);
    const CompactKernel k_dz = make_kernel(g_taps[0][0]);
    const CompactKernel k_sz = make_kernel(g_taps[1][0]);
    const CompactKernel k_dy = make_kernel(g_taps[1][1]);
    const CompactKernel k_sy = make_kernel(g_taps[0][1]);
    const CompactKernel k_dx = make_kernel(g_taps[2][2]);
    const CompactKernel k_sx = make_kernel(g_taps[0][2]);

    const bool do_presmooth = (t.derivative == Derivative::Pavel && t.sigma > 0);
    const bool do_scale = (t.scale != 1.0);
    const CompactKernel k_pre = do_presmooth ? make_kernel(torch_gaussian(t.sigma)) : make_kernel(identity());

    const int max_gz_r = std::max(k_dz.radius, k_sz.radius);
    const bool need_base_ring = do_presmooth || do_scale;
    const std::size_t base_slots = need_base_ring ? std::min<std::size_t>(std::size_t(2 * max_gz_r + 2), nz) : 0;
    if (need_base_ring) {
        ws.base_ring.resize(base_slots * slice);
        if (do_presmooth) ws.presmooth_z.resize(slice);
    }
    ws.dz_slice.resize(slice);
    ws.sz_slice.resize(slice);
    ws.gz_slice.resize(slice);
    ws.gy_slice.resize(slice);
    ws.gx_slice.resize(slice);

    // Optional scaled input slice helper (avoids copying the whole input volume).
    std::vector<T> scaled_ring;
    std::size_t scaled_slots = 0;
    std::size_t scaled_produced = 0;
    if (do_presmooth && do_scale) {
        scaled_slots = std::min<std::size_t>(std::size_t(2 * k_pre.radius + 2), nz);
        scaled_ring.resize(scaled_slots * slice);
    }
    auto produce_scaled = [&](std::size_t sz_idx) {
        T* dst = scaled_ring.data() + (sz_idx % scaled_slots) * slice;
        const T* src = input + sz_idx * slice;
        const double sc = t.scale;
        for (std::size_t i = 0; i < slice; ++i) dst[i] = T(double(src[i]) * sc);
    };

    std::size_t base_produced = 0;
    auto produce_base_slice = [&](std::size_t bz) {
        T* dst = ws.base_ring.data() + (bz % base_slots) * slice;
        if (!do_presmooth) {
            const T* src = input + bz * slice;
            const double sc = t.scale;
            for (std::size_t i = 0; i < slice; ++i) dst[i] = T(double(src[i]) * sc);
        } else {
            if (do_scale) {
                const std::size_t hi = max_needed_z(bz, nz, k_pre, t.boundary);
                while (scaled_produced <= hi) produce_scaled(scaled_produced++);
                convolve_z_slice(bz, nz, slice, k_pre, t.boundary,
                                 [&](std::size_t zz) { return scaled_ring.data() + (zz % scaled_slots) * slice; },
                                 ws.presmooth_z.data(), ws.scratch);
            } else {
                convolve_z_slice(bz, nz, slice, k_pre, t.boundary,
                                 [&](std::size_t zz) { return input + zz * slice; },
                                 ws.presmooth_z.data(), ws.scratch);
            }
            convolve_yx_slice(ws.presmooth_z.data(), dst, ny, nx, k_pre, k_pre, t.boundary, ws.scratch);
        }
    };

    auto base_slice_at = [&](std::size_t zz) -> const T* {
        if (!need_base_ring) return input + zz * slice;
        return ws.base_ring.data() + (zz % base_slots) * slice;
    };

    for (std::size_t z = 0; z < nz; ++z) {
        if (need_base_ring) {
            const std::size_t hi = std::max(max_needed_z(z, nz, k_dz, t.boundary),
                                            max_needed_z(z, nz, k_sz, t.boundary));
            while (base_produced <= hi) produce_base_slice(base_produced++);
        }
        bool fused_z = false;
#if defined(VCR_EIGEN_HAVE_AVX2)
        if (vcr::math::detail::eigen_avx2_available() && k_dz.symmetry == -1 && k_sz.symmetry == 1) {
            const std::size_t sd_span = std::size_t(2 * k_dz.radius + 1);
            const std::size_t ss_span = std::size_t(2 * k_sz.radius + 1);
            if (ws.scratch.ptrs.size() < sd_span) ws.scratch.ptrs.resize(sd_span);
            if (ws.scratch.ptrs2.size() < ss_span) ws.scratch.ptrs2.resize(ss_span);
            bool ok = true;
            for (std::size_t k = 0; k < sd_span; ++k) {
                const long long zz = neighbour(static_cast<long long>(z) + static_cast<long long>(k) - k_dz.radius,
                                               static_cast<long long>(nz), t.boundary);
                if (zz < 0) { ok = false; break; }
                ws.scratch.ptrs[k] = base_slice_at(std::size_t(zz));
            }
            if (ok) {
                for (std::size_t k = 0; k < ss_span; ++k) {
                    const long long zz = neighbour(static_cast<long long>(z) + static_cast<long long>(k) - k_sz.radius,
                                                   static_cast<long long>(nz), t.boundary);
                    if (zz < 0) { ok = false; break; }
                    ws.scratch.ptrs2[k] = base_slice_at(std::size_t(zz));
                }
            }
            if (ok) {
                combine_z_pair_avx2(ws.scratch.ptrs.data(), k_dz.full_weights.data(), k_dz.radius,
                                    ws.scratch.ptrs2.data(), k_sz.full_weights.data(), k_sz.radius,
                                    ws.dz_slice.data(), ws.sz_slice.data(), slice);
                fused_z = true;
            }
        }
#endif
        if (!fused_z) {
            convolve_z_slice(z, nz, slice, k_dz, t.boundary, base_slice_at, ws.dz_slice.data(), ws.scratch);
            convolve_z_slice(z, nz, slice, k_sz, t.boundary, base_slice_at, ws.sz_slice.data(), ws.scratch);
        }

        convolve_yx_slice(ws.dz_slice.data(), ws.gz_slice.data(), ny, nx, k_sy, k_sx, t.boundary, ws.scratch);
        convolve_yx_slice(ws.sz_slice.data(), ws.gy_slice.data(), ny, nx, k_dy, k_sx, t.boundary, ws.scratch);
        convolve_yx_slice(ws.sz_slice.data(), ws.gx_slice.data(), ny, nx, k_sy, k_dx, t.boundary, ws.scratch);

        on_grad_slice(z, ws.gz_slice.data(), ws.gy_slice.data(), ws.gx_slice.data());
    }
}

// Stream integrated 3D structure tensor slices (zz, zy, zx, yy, yx, xx) to `on_tensor_slice(z, comp)`.
template<class T, class TensorCallback>
inline void stream_structure_tensor_3d(const StructureTensor& t, const T* input,
                                       std::size_t nz, std::size_t ny, std::size_t nx,
                                       StreamWorkspace3D<T>& ws, TensorCallback&& on_tensor_slice) {
    const std::size_t slice = ny * nx;
    const auto i_taps = integration_taps(t, 3);
    const CompactKernel k_iz = make_kernel(i_taps[0]);
    const CompactKernel k_iy = make_kernel(i_taps[1]);
    const CompactKernel k_ix = make_kernel(i_taps[2]);

    if (k_iz.is_identity && k_iy.is_identity && k_ix.is_identity) {
        for (int c = 0; c < 6; ++c) ws.out_slice[c].resize(slice);
        stream_gradients_3d(t, input, nz, ny, nx, ws,
            [&](std::size_t z, const T* gz, const T* gy, const T* gx) {
                T* c0 = ws.out_slice[0].data(), *c1 = ws.out_slice[1].data(), *c2 = ws.out_slice[2].data();
                T* c3 = ws.out_slice[3].data(), *c4 = ws.out_slice[4].data(), *c5 = ws.out_slice[5].data();
                for (std::size_t i = 0; i < slice; ++i) {
                    const T z_ = gz[i], y_ = gy[i], x_ = gx[i];
                    c0[i] = z_ * z_; c1[i] = z_ * y_; c2[i] = z_ * x_;
                    c3[i] = y_ * y_; c4[i] = y_ * x_; c5[i] = x_ * x_;
                }
                const T* ptrs[6] = {c0, c1, c2, c3, c4, c5};
                on_tensor_slice(z, ptrs);
            });
        return;
    }

    const std::size_t int_slots = std::min<std::size_t>(std::size_t(2 * k_iz.radius + 2), nz);
    for (int c = 0; c < 6; ++c) {
        ws.comp_ring[c].resize(int_slots * slice);
        ws.out_slice[c].resize(slice);
    }
    ws.int_z_slice.resize(slice);

    std::size_t next_out_z = 0;
    auto flush_ready = [&](std::size_t last_produced_z) {
        while (next_out_z < nz && max_needed_z(next_out_z, nz, k_iz, t.boundary) <= last_produced_z) {
            const T* ptrs[6];
            for (int c = 0; c < 6; ++c) {
                convolve_z_slice(next_out_z, nz, slice, k_iz, t.boundary,
                                 [&](std::size_t zz) { return ws.comp_ring[c].data() + (zz % int_slots) * slice; },
                                 ws.int_z_slice.data(), ws.scratch);
                convolve_yx_slice(ws.int_z_slice.data(), ws.out_slice[c].data(), ny, nx,
                                  k_iy, k_ix, t.boundary, ws.scratch);
                ptrs[c] = ws.out_slice[c].data();
            }
            on_tensor_slice(next_out_z, ptrs);
            ++next_out_z;
        }
    };

    stream_gradients_3d(t, input, nz, ny, nx, ws,
        [&](std::size_t z, const T* gz, const T* gy, const T* gx) {
            const std::size_t off = (z % int_slots) * slice;
            T* c0 = ws.comp_ring[0].data() + off, *c1 = ws.comp_ring[1].data() + off;
            T* c2 = ws.comp_ring[2].data() + off, *c3 = ws.comp_ring[3].data() + off;
            T* c4 = ws.comp_ring[4].data() + off, *c5 = ws.comp_ring[5].data() + off;
            for (std::size_t i = 0; i < slice; ++i) {
                const T z_ = gz[i], y_ = gy[i], x_ = gx[i];
                c0[i] = z_ * z_; c1[i] = z_ * y_; c2[i] = z_ * x_;
                c3[i] = y_ * y_; c4[i] = y_ * x_; c5[i] = x_ * x_;
            }
            flush_ready(z);
        });
}

template<class T>
inline void principal_slice_3d(const T* const* comp, std::size_t n, bool normal,
                               T* out0, T* out1, T* out2, T* gap_out, int o0, int o1, int o2) {
#if defined(VCR_EIGEN_HAVE_AVX2)
    if (vcr::math::detail::eigen_avx2_available()) {
        principal_slice_3d_avx2(comp, n, normal, out0, out1, out2, gap_out, o0, o1, o2);
        return;
    }
#endif
    const int order[3] = {o0, o1, o2};
    for (std::size_t i = 0; i < n; ++i) {
        double tensor[6], vec[3];
        for (int c = 0; c < 6; ++c) tensor[c] = double(comp[c][i]);
        const double g = principal(tensor, 3, normal, vec);
        out0[i] = T(vec[order[0]]);
        out1[i] = T(vec[order[1]]);
        out2[i] = T(vec[order[2]]);
        if (gap_out) gap_out[i] = T(g);
    }
}

#endif // !__CUDACC__

} // namespace structure_tensor_detail

inline Parameters sample(const StructureTensor&, const Sample&, Random&) { return {}; }
// Gradient components (d channels, array-axis order) of the scaled input.
template<class T> std::vector<std::vector<T>> structure_gradients(const StructureTensor& t, const std::vector<T>& input, const Grid& g) {
    using namespace structure_tensor_detail;
    const auto d = g.shape.size();
#if !defined(__CUDACC__)
    if (d == 3) {
        const std::size_t nz = g.shape[0], ny = g.shape[1], nx = g.shape[2], slice = ny * nx;
        std::vector<std::vector<T>> gradient(3, std::vector<T>(g.size));
        StreamWorkspace3D<T> ws;
        stream_gradients_3d(t, input.data(), nz, ny, nx, ws,
            [&](std::size_t z, const T* gz, const T* gy, const T* gx) {
                std::copy_n(gz, slice, gradient[0].data() + z * slice);
                std::copy_n(gy, slice, gradient[1].data() + z * slice);
                std::copy_n(gx, slice, gradient[2].data() + z * slice);
            });
        return gradient;
    }
    if (d == 2) {
        const std::size_t ny = g.shape[0], nx = g.shape[1];
        std::vector<T> base(g.size);
        for (std::size_t i = 0; i < g.size; ++i) base[i] = T(double(input[i]) * t.scale);
        SliceScratch<T> scratch;
        if (t.derivative == Derivative::Pavel && t.sigma > 0) {
            const CompactKernel kp = make_kernel(torch_gaussian(t.sigma));
            std::vector<T> tmp(g.size);
            convolve_yx_slice(base.data(), tmp.data(), ny, nx, kp, kp, t.boundary, scratch);
            base.swap(tmp);
        }
        const auto taps = gradient_taps(t, 2);
        std::vector<std::vector<T>> gradient(2, std::vector<T>(g.size));
        for (std::size_t a = 0; a < 2; ++a)
            convolve_yx_slice(base.data(), gradient[a].data(), ny, nx,
                              make_kernel(taps[a][0]), make_kernel(taps[a][1]), t.boundary, scratch);
        return gradient;
    }
#endif
    auto base = input; for (auto& x : base) x = T(double(x) * t.scale);
    if (t.derivative == Derivative::Pavel && t.sigma > 0) separable(base, g, std::vector<Taps>(d, torch_gaussian(t.sigma)), t.boundary);
    std::vector<std::vector<T>> gradient(d, base);
    const auto taps = gradient_taps(t, d);
    for (std::size_t a = 0; a < d; ++a) separable(gradient[a], g, taps[a], t.boundary);
    return gradient;
}
// With zero extension, transposed correlation reverses each filter's taps.
inline std::vector<filter_detail::Taps> transpose_taps(std::vector<filter_detail::Taps> taps) {
    for (auto& axis : taps) std::reverse(axis.weights.begin(), axis.weights.end());
    return taps;
}
template<class T> std::vector<T> structure_backward(const StructureTensor& t, const Array& a, const Array& cotangent, const Grid& g) {
    using namespace structure_tensor_detail;
    const auto d = g.shape.size();
    require(cotangent.shape[0] == std::size_t(component_count(int(d))) && cotangent.spatial() == g.shape,
            "structure tensor cotangent shape mismatch");
    std::vector<std::vector<T>> dg(d, std::vector<T>(g.size, T(0)));
    const auto integration = transpose_taps(integration_taps(t, d));
    const auto taps = gradient_taps(t, d);
#if !defined(__CUDACC__)
    if (d == 3) {
        const std::size_t nz = g.shape[0], ny = g.shape[1], nx = g.shape[2], slice = ny * nx;
        const bool direct_in = (a.kind == 'f' && a.bytes == sizeof(T));
        std::vector<T> owned_in;
        const T* in_ptr = direct_in
            ? (static_cast<const T*>(std::as_const(a).data()) + t.channel * g.size)
            : (owned_in = a.channel<T>(t.channel), owned_in.data());
        std::vector<std::vector<T>> gradients(3, std::vector<T>(g.size));
        StreamWorkspace3D<T> ws;
        stream_gradients_3d(t, in_ptr, nz, ny, nx, ws,
            [&](std::size_t z, const T* gz, const T* gy, const T* gx) {
                std::copy_n(gz, slice, gradients[0].data() + z * slice);
                std::copy_n(gy, slice, gradients[1].data() + z * slice);
                std::copy_n(gx, slice, gradients[2].data() + z * slice);
            });
        const CompactKernel k_iz = make_kernel(integration[0]);
        const CompactKernel k_iy = make_kernel(integration[1]);
        const CompactKernel k_ix = make_kernel(integration[2]);
        std::vector<T> z_slice(slice), v_slice(slice);
        SliceScratch<T> scratch;
        std::vector<T> owned_v;
        const bool direct_cot = (cotangent.kind == 'f' && cotangent.bytes == sizeof(T));
        for (int c = 0; c < 6; ++c) {
            const T* v_in_ptr = nullptr;
            if (direct_cot) {
                v_in_ptr = static_cast<const T*>(std::as_const(cotangent).data()) + std::size_t(c) * g.size;
            } else {
                owned_v = cotangent.channel<T>(std::size_t(c));
                v_in_ptr = owned_v.data();
            }
            int x, y; component_axes(c, 3, x, y);
            const T* gx_arr = gradients[std::size_t(x)].data();
            const T* gy_arr = gradients[std::size_t(y)].data();
            T* dgx = dg[std::size_t(x)].data();
            T* dgy = dg[std::size_t(y)].data();
            for (std::size_t z = 0; z < nz; ++z) {
                const T* v_ptr;
                if (k_iz.is_identity && k_iy.is_identity && k_ix.is_identity) {
                    v_ptr = v_in_ptr + z * slice;
                } else {
                    if (k_iz.is_identity) {
                        convolve_yx_slice(v_in_ptr + z * slice, v_slice.data(), ny, nx,
                                          k_iy, k_ix, Boundary::Zero, scratch);
                    } else {
                        convolve_z_slice(z, nz, slice, k_iz, Boundary::Zero,
                                         [&](std::size_t zz) { return v_in_ptr + zz * slice; },
                                         z_slice.data(), scratch);
                        convolve_yx_slice(z_slice.data(), v_slice.data(), ny, nx,
                                          k_iy, k_ix, Boundary::Zero, scratch);
                    }
                    v_ptr = v_slice.data();
                }
                const std::size_t base = z * slice;
                if (x == y) {
                    for (std::size_t i = 0; i < slice; ++i)
                        dgx[base + i] += T(2) * v_ptr[i] * gx_arr[base + i];
                } else {
                    for (std::size_t i = 0; i < slice; ++i) {
                        const T vi = v_ptr[i];
                        dgx[base + i] += vi * gy_arr[base + i];
                        dgy[base + i] += vi * gx_arr[base + i];
                    }
                }
            }
        }
        std::vector<T> result(g.size, T(0));
        for (std::size_t ax = 0; ax < 3; ++ax) {
            const auto tt = transpose_taps(taps[ax]);
            const CompactKernel kz = make_kernel(tt[0]), ky = make_kernel(tt[1]), kx = make_kernel(tt[2]);
            const T* src = dg[ax].data();
            for (std::size_t z = 0; z < nz; ++z) {
                convolve_z_slice(z, nz, slice, kz, Boundary::Zero,
                                 [&](std::size_t zz) { return src + zz * slice; },
                                 z_slice.data(), scratch);
                convolve_yx_slice(z_slice.data(), v_slice.data(), ny, nx, ky, kx, Boundary::Zero, scratch);
                T* dst = result.data() + z * slice;
                for (std::size_t i = 0; i < slice; ++i) dst[i] += v_slice[i];
            }
        }
        if (t.derivative == Derivative::Pavel && t.sigma > 0) {
            std::vector<T> tmp(g.size);
            separable_3d(result.data(), tmp.data(), nz, ny, nx,
                         std::vector<Taps>(3, torch_gaussian(t.sigma)), Boundary::Zero, z_slice, scratch);
            result.swap(tmp);
        }
        for (auto& v : result) v = T(double(v) * t.scale);
        return result;
    }
    if (d == 2) {
        auto gradients = structure_gradients(t, a.channel<T>(t.channel), g);
        const std::size_t ny = g.shape[0], nx = g.shape[1];
        const CompactKernel k_iy = make_kernel(integration[0]), k_ix = make_kernel(integration[1]);
        SliceScratch<T> scratch;
        std::vector<T> v_out(g.size);
        for (int c = 0; c < 3; ++c) {
            const auto v_in = cotangent.channel<T>(std::size_t(c));
            convolve_yx_slice(v_in.data(), v_out.data(), ny, nx, k_iy, k_ix, Boundary::Zero, scratch);
            int x, y; component_axes(c, 2, x, y);
            for (std::size_t i = 0; i < g.size; ++i) {
                dg[std::size_t(x)][i] += v_out[i] * gradients[std::size_t(y)][i];
                dg[std::size_t(y)][i] += v_out[i] * gradients[std::size_t(x)][i];
            }
        }
        std::vector<T> result(g.size, T(0));
        for (std::size_t ax = 0; ax < 2; ++ax) {
            const auto tt = transpose_taps(taps[ax]);
            convolve_yx_slice(dg[ax].data(), v_out.data(), ny, nx,
                              make_kernel(tt[0]), make_kernel(tt[1]), Boundary::Zero, scratch);
            for (std::size_t i = 0; i < g.size; ++i) result[i] += v_out[i];
        }
        if (t.derivative == Derivative::Pavel && t.sigma > 0) {
            const CompactKernel kp = make_kernel(torch_gaussian(t.sigma));
            convolve_yx_slice(result.data(), v_out.data(), ny, nx, kp, kp, Boundary::Zero, scratch);
            result.swap(v_out);
        }
        for (auto& v : result) v = T(double(v) * t.scale);
        return result;
    }
#endif
    auto gradients = structure_gradients(t, a.channel<T>(t.channel), g);
    for (int c = 0; c < component_count(int(d)); ++c) {
        auto v = cotangent.channel<T>(c);
        separable(v, g, integration, Boundary::Zero);
        int x, y; component_axes(c, int(d), x, y);
        for (std::size_t i = 0; i < g.size; ++i) {
            dg[x][i] += v[i] * gradients[y][i];
            dg[y][i] += v[i] * gradients[x][i];
        }
    }
    std::vector<T> result(g.size, T(0));
    for (std::size_t axis = 0; axis < d; ++axis) {
        separable(dg[axis], g, transpose_taps(taps[axis]), Boundary::Zero);
        for (std::size_t i = 0; i < g.size; ++i) result[i] += dg[axis][i];
    }
    if (t.derivative == Derivative::Pavel && t.sigma > 0)
        separable(result, g, std::vector<Taps>(d, torch_gaussian(t.sigma)), Boundary::Zero);
    for (auto& v : result) v = T(double(v) * t.scale);
    return result;
}
inline void apply(const StructureTensor& t, Sample& s, const Parameters&) {
    using namespace structure_tensor_detail;
    const auto& f = s.at(t.on); const auto& a = f.array; Grid g(a.spatial()); const int d = int(g.shape.size());
    require(t.channel < a.shape[0], "StructureTensor channel out of bounds");
    const auto name = t.output.empty() ? t.on + "_st" : t.output;
    std::vector<std::pair<std::string, Field>> outputs;
    const auto run = [&](auto tag) {
        using T = decltype(tag);
        if (!t.gradient.empty()) {
            const auto values = structure_backward<T>(t, a, s.at(t.gradient).array, g);
            Shape shape{1}; shape.insert(shape.end(), g.shape.begin(), g.shape.end());
            Field out{Array(shape, 'f', sizeof(T)), derived(Role::Scalar), t.on, {}};
            out.array.channel(0, values);
            outputs.emplace_back(name, std::move(out));
            return;
        }
        const int count = component_count(d);
#if !defined(__CUDACC__)
        const bool direct_input = (a.kind == 'f' && a.bytes == sizeof(T));
        std::vector<T> owned_input;
        const T* input_ptr = nullptr;
        if (direct_input) {
            input_ptr = static_cast<const T*>(std::as_const(a).data()) + t.channel * g.size;
        } else {
            owned_input = a.channel<T>(t.channel);
            input_ptr = owned_input.data();
        }
        if (d == 3) {
            const std::size_t nz = g.shape[0], ny = g.shape[1], nx = g.shape[2], slice = ny * nx;
            StreamWorkspace3D<T> ws;
            if (!t.at.empty()) {
                // Factored 1D Gaussian weights: nz + ny + nx exp() calls instead of 3 * nz * ny * nx.
                std::vector<double> wz(nz), wy(ny), wx(nx);
                for (std::size_t z = 0; z < nz; ++z) { const double u = (double(z) - t.at[0]) / t.rho; wz[z] = std::exp(-.5 * u * u); }
                for (std::size_t y = 0; y < ny; ++y) { const double u = (double(y) - t.at[1]) / t.rho; wy[y] = std::exp(-.5 * u * u); }
                for (std::size_t x = 0; x < nx; ++x) { const double u = (double(x) - t.at[2]) / t.rho; wx[x] = std::exp(-.5 * u * u); }
                double total_z = 0.0, total_y = 0.0, total_x = 0.0;
                for (double v : wz) total_z += v;
                for (double v : wy) total_y += v;
                for (double v : wx) total_x += v;
                const double inv_total = 1.0 / (total_z * total_y * total_x);
                double sums[6]{};
                stream_gradients_3d(t, input_ptr, nz, ny, nx, ws,
                    [&](std::size_t z, const T* gz, const T* gy, const T* gx) {
                        const double wzz = wz[z] * inv_total;
                        for (std::size_t y = 0; y < ny; ++y) {
                            const double wzy = wzz * wy[y];
                            const std::size_t row = y * nx;
                            double r0 = 0.0, r1 = 0.0, r2 = 0.0, r3 = 0.0, r4 = 0.0, r5 = 0.0;
                            for (std::size_t x = 0; x < nx; ++x) {
                                const double w = wzy * wx[x];
                                const double z_ = double(gz[row + x]), y_ = double(gy[row + x]), x_ = double(gx[row + x]);
                                r0 += w * double(T(z_ * z_)); r1 += w * double(T(z_ * y_)); r2 += w * double(T(z_ * x_));
                                r3 += w * double(T(y_ * y_)); r4 += w * double(T(y_ * x_)); r5 += w * double(T(x_ * x_));
                            }
                            sums[0] += r0; sums[1] += r1; sums[2] += r2;
                            sums[3] += r3; sums[4] += r4; sums[5] += r5;
                        }
                    });
                Array tensor(Shape{3, 3}, 'f', sizeof(T));
                for (int c = 0; c < 6; ++c) {
                    int p, q; component_axes(c, 3, p, q);
                    tensor.set(std::size_t(p * 3 + q), sums[c]);
                    tensor.set(std::size_t(q * 3 + p), sums[c]);
                }
                outputs.emplace_back(name, Field{std::move(tensor), derived(Role::Vectors), t.on, {}});
                return;
            }
            Shape shape{std::size_t(t.field == StructureField::Components ? 6 : 3), nz, ny, nx};
            Field out{Array::uninitialized(shape, 'f', sizeof(T)),
                      derived(t.field == StructureField::Components ? Role::Scalar : Role::NormalField, t.components), t.on, {}};
            auto* out_data = static_cast<T*>(out.array.data());
            Array confidence(Shape{1});
            T* conf_data = nullptr;
            if (!t.confidence.empty() && t.field != StructureField::Components) {
                confidence = Array::uninitialized(Shape{1, nz, ny, nx}, 'f', sizeof(T));
                conf_data = static_cast<T*>(confidence.data());
            } else if (!t.confidence.empty()) {
                confidence = Array(Shape{1, nz, ny, nx}, 'f', sizeof(T));
            }
            if (t.field == StructureField::Components) {
                stream_structure_tensor_3d(t, input_ptr, nz, ny, nx, ws,
                    [&](std::size_t z, const T* const* comp) {
                        for (int c = 0; c < 6; ++c)
                            std::copy_n(comp[c], slice, out_data + std::size_t(c) * g.size + z * slice);
                    });
            } else {
                const bool is_normal = (t.field == StructureField::Normal);
                const int o0 = axis(t.components[0], 3), o1 = axis(t.components[1], 3), o2 = axis(t.components[2], 3);
                stream_structure_tensor_3d(t, input_ptr, nz, ny, nx, ws,
                    [&](std::size_t z, const T* const* comp) {
                        const std::size_t base = z * slice;
                        principal_slice_3d(comp, slice, is_normal,
                                           out_data + base, out_data + g.size + base, out_data + 2 * g.size + base,
                                           conf_data ? conf_data + base : nullptr, o0, o1, o2);
                    });
            }
            outputs.emplace_back(name, std::move(out));
            if (!t.confidence.empty()) outputs.emplace_back(t.confidence, Field{std::move(confidence), derived(Role::Scalar), t.on, {}});
            return;
        }
        if (d == 2) {
            const std::size_t ny = g.shape[0], nx = g.shape[1];
            std::vector<T> base(g.size);
            for (std::size_t i = 0; i < g.size; ++i) base[i] = T(double(input_ptr[i]) * t.scale);
            SliceScratch<T> scratch;
            if (t.derivative == Derivative::Pavel && t.sigma > 0) {
                const CompactKernel kp = make_kernel(torch_gaussian(t.sigma));
                std::vector<T> tmp(g.size);
                convolve_yx_slice(base.data(), tmp.data(), ny, nx, kp, kp, t.boundary, scratch);
                base.swap(tmp);
            }
            const auto g_taps = gradient_taps(t, 2);
            std::vector<T> gy(g.size), gx(g.size);
            convolve_yx_slice(base.data(), gy.data(), ny, nx, make_kernel(g_taps[0][0]), make_kernel(g_taps[0][1]), t.boundary, scratch);
            convolve_yx_slice(base.data(), gx.data(), ny, nx, make_kernel(g_taps[1][0]), make_kernel(g_taps[1][1]), t.boundary, scratch);
            if (!t.at.empty()) {
                std::vector<double> wy(ny), wx(nx);
                for (std::size_t y = 0; y < ny; ++y) { const double u = (double(y) - t.at[0]) / t.rho; wy[y] = std::exp(-.5 * u * u); }
                for (std::size_t x = 0; x < nx; ++x) { const double u = (double(x) - t.at[1]) / t.rho; wx[x] = std::exp(-.5 * u * u); }
                double ty = 0.0, tx = 0.0;
                for (double v : wy) ty += v;
                for (double v : wx) tx += v;
                const double inv_total = 1.0 / (ty * tx);
                double sums[3]{};
                for (std::size_t y = 0; y < ny; ++y) {
                    const double wyy = wy[y] * inv_total;
                    const std::size_t row = y * nx;
                    for (std::size_t x = 0; x < nx; ++x) {
                        const double w = wyy * wx[x];
                        const double y_ = double(gy[row + x]), x_ = double(gx[row + x]);
                        sums[0] += w * double(T(y_ * y_));
                        sums[1] += w * double(T(y_ * x_));
                        sums[2] += w * double(T(x_ * x_));
                    }
                }
                Array tensor(Shape{2, 2}, 'f', sizeof(T));
                tensor.set(0, sums[0]); tensor.set(1, sums[1]); tensor.set(2, sums[1]); tensor.set(3, sums[2]);
                outputs.emplace_back(name, Field{std::move(tensor), derived(Role::Vectors), t.on, {}});
                return;
            }
            const auto i_taps = integration_taps(t, 2);
            const CompactKernel k_iy = make_kernel(i_taps[0]), k_ix = make_kernel(i_taps[1]);
            std::vector<T> cbuf(g.size), comp[3];
            for (int c = 0; c < 3; ++c) {
                comp[c].resize(g.size);
                for (std::size_t i = 0; i < g.size; ++i)
                    cbuf[i] = (c == 0) ? gy[i] * gy[i] : ((c == 1) ? gy[i] * gx[i] : gx[i] * gx[i]);
                convolve_yx_slice(cbuf.data(), comp[c].data(), ny, nx, k_iy, k_ix, t.boundary, scratch);
            }
            Shape shape{std::size_t(t.field == StructureField::Components ? 3 : 2), ny, nx};
            Field out{Array::uninitialized(shape, 'f', sizeof(T)),
                      derived(t.field == StructureField::Components ? Role::Scalar : Role::NormalField, t.components), t.on, {}};
            auto* out_data = static_cast<T*>(out.array.data());
            Array confidence(Shape{1});
            T* conf_data = nullptr;
            if (!t.confidence.empty() && t.field != StructureField::Components) {
                confidence = Array::uninitialized(Shape{1, ny, nx}, 'f', sizeof(T));
                conf_data = static_cast<T*>(confidence.data());
            } else if (!t.confidence.empty()) {
                confidence = Array(Shape{1, ny, nx}, 'f', sizeof(T));
            }
            if (t.field == StructureField::Components) {
                for (int c = 0; c < 3; ++c)
                    std::copy_n(comp[c].data(), g.size, out_data + std::size_t(c) * g.size);
            } else {
                const bool is_normal = (t.field == StructureField::Normal);
                const int o0 = axis(t.components[0], 2), o1 = axis(t.components[1], 2);
                for (std::size_t i = 0; i < g.size; ++i) {
                    const double tensor[3] = {double(comp[0][i]), double(comp[1][i]), double(comp[2][i])};
                    double vec[2];
                    const double gval = principal(tensor, 2, is_normal, vec);
                    out_data[i] = T(vec[o0]);
                    out_data[g.size + i] = T(vec[o1]);
                    if (conf_data) conf_data[i] = T(gval);
                }
            }
            outputs.emplace_back(name, std::move(out));
            if (!t.confidence.empty()) outputs.emplace_back(t.confidence, Field{std::move(confidence), derived(Role::Scalar), t.on, {}});
            return;
        }
#endif
        const auto input = a.channel<T>(t.channel);
        auto gradient = structure_gradients(t, input, g);
        std::vector<std::vector<T>> components(count, std::vector<T>(g.size));
        for (int c = 0; c < count; ++c) { int p, q; component_axes(c, d, p, q); for (std::size_t i = 0; i < g.size; ++i) components[c][i] = gradient[p][i] * gradient[q][i]; }
        if (!t.at.empty()) {
            std::vector<double> weight(g.size, 1.); double total = 0;
            for (std::size_t i = 0; i < g.size; ++i) {
                for (int axis_ = 0; axis_ < d; ++axis_) { const double u = (double(g.coord(i, axis_)) - t.at[axis_]) / t.rho; weight[i] *= std::exp(-.5 * u * u); }
                total += weight[i];
            }
            Array tensor(Shape{std::size_t(d), std::size_t(d)}, 'f', sizeof(T));
            for (int c = 0; c < count; ++c) {
                double sum = 0; for (std::size_t i = 0; i < g.size; ++i) sum += weight[i] / total * double(components[c][i]);
                int p, q; component_axes(c, d, p, q); tensor.set(p * d + q, sum); tensor.set(q * d + p, sum);
            }
            outputs.emplace_back(name, Field{std::move(tensor), derived(Role::Vectors), t.on, {}});
            return;
        }
        for (auto& c : components) separable(c, g, integration_taps(t, d), t.boundary);
        Shape shape{std::size_t(t.field == StructureField::Components ? count : d)}; shape.insert(shape.end(), g.shape.begin(), g.shape.end());
        Field out{Array(shape, 'f', sizeof(T)), derived(t.field == StructureField::Components ? Role::Scalar : Role::NormalField, t.components), t.on, {}};
        Array confidence(Shape{1}); if (!t.confidence.empty()) { Shape c{1}; c.insert(c.end(), g.shape.begin(), g.shape.end()); confidence = Array(c, 'f', sizeof(T)); }
        if (t.field == StructureField::Components) {
            for (int c = 0; c < count; ++c) out.array.channel(std::size_t(c), components[c]);
        } else {
            std::vector<std::vector<T>> vectors(d, std::vector<T>(g.size)); std::vector<T> gap(g.size);
            for (std::size_t i = 0; i < g.size; ++i) {
                double tensor[6], vector[3]; for (int c = 0; c < count; ++c) tensor[c] = double(components[c][i]);
                gap[i] = T(principal(tensor, d, t.field == StructureField::Normal, vector));
                for (int k = 0; k < d; ++k) vectors[k][i] = T(vector[k]);
            }
            for (int j = 0; j < d; ++j) out.array.channel(std::size_t(j), vectors[std::size_t(axis(t.components[j], d))]);
            if (!t.confidence.empty()) confidence.channel(0, gap);
        }
        outputs.emplace_back(name, std::move(out));
        if (!t.confidence.empty()) outputs.emplace_back(t.confidence, Field{std::move(confidence), derived(Role::Scalar), t.on, {}});
    };
    if (a.kind == 'f' && a.bytes == 4) run(float{}); else run(double{});
    for (auto& [key, field] : outputs) { require(!s.count(key), "derived field already exists: " + key); s.emplace(key, std::move(field)); }
}
} // namespace vcr::transforms
