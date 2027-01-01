#pragma once
#if defined(__SSE2__) && !defined(__CUDACC__)
#include <emmintrin.h>
#elif defined(__aarch64__) && defined(__ARM_NEON) && !defined(__CUDACC__)
#include <arm_neon.h>
#endif
#include "../ops/distance_transform.hpp"
#include "labels.hpp"
#include "../shared/separable_filter.hpp"
#include "../shared/derived_field.hpp"

namespace vcr::transforms {

namespace distance_detail {
using namespace filter_detail;
using namespace derived_field_detail;
// Scharr (skimage, ndi.convolve): x[i+1] - x[i-1]; [3, 10, 3]/16 smoothing.
inline Taps scharr_derivative() { return {{-1., 0., 1.}, 1}; }
inline Taps scharr_smooth() { return {{3 / 16., 10 / 16., 3 / 16.}, 1}; }
// Felzenszwalb-Huttenlocher squared distance of one line in place (stride
// apart). v/z are scratch of n and n+1 entries, `ss` apart (CUDA interleaves
// the scratch of neighbouring lines). Infinite lines stay infinite. With `index`
// (and n entries of index_scratch), each voxel also takes the nearest feature
// index of the line voxel its distance comes from.
template<class T, class V, class Z, class I = long long> VCR_HD void envelope(T* f, std::size_t n, std::size_t stride, V* v, Z* z, T* scratch,
                                                                         I* index = nullptr, I* index_scratch = nullptr, std::size_t ss = 1) {
    const double inf = 1e300;
    long long k = -1;
    for (long long q = 0; q < (long long)n; ++q) {
        const double fq = double(f[q * stride]);
        if (!(fq < inf)) continue;
        while (k >= 0) {
            const auto vk = (long long)v[k * ss];
            const double fv = double(f[vk * stride]);
            const double s = ((fq + double(q) * q) - (fv + double(vk) * vk)) / (2. * q - 2. * vk);
            if (s <= z[k * ss]) --k; else { ++k; v[k * ss] = q; z[k * ss] = s; z[(k + 1) * ss] = inf; break; }
        }
        if (k < 0) { k = 0; v[0] = q; z[0] = -inf; z[ss] = inf; }
    }
    for (std::size_t q = 0; q < n; ++q) scratch[q * ss] = f[q * stride];
    if (k < 0) return;
    if (index) for (std::size_t q = 0; q < n; ++q) index_scratch[q * ss] = index[q * stride];
    long long j = 0;
    for (long long q = 0; q < (long long)n; ++q) {
        while (z[(j + 1) * ss] < double(q)) ++j;
        const auto vj = (long long)v[j * ss];
        const double dq = double(q) - double(vj);
        f[q * stride] = T(dq * dq + double(scratch[vj * ss]));
        if (index) index[q * stride] = index_scratch[vj * ss];
    }
}
// envelope() for one line of integer-valued squared distances (features 0, sums of squared
// integer offsets, or the 1e300 sentinel) without its division. Each intersection is a ratio of
// integers with a positive denominator below 2n, so exact cross-multiplied comparisons decide
// exactly as envelope()'s correctly rounded quotients do (distinct ratios differ by at least
// 1/(4n^2); equal ratios round alike), and the resulting q^2 + f values are identical.
inline void envelope_integer(double* f, std::size_t n, std::size_t stride, long long* v, long long* zn, long long* zd, long long* g) {
    const double inf = 1e300;
    long long k = -1;
    for (long long q = 0; q < (long long)n; ++q) {
        const double fq = f[q * stride];
        if (!(fq < inf)) { g[q] = -1; continue; }
        g[q] = (long long)fq;
        const long long hq = g[q] + q * q;
        while (k >= 0) {
            const long long vk = v[k], num = hq - (g[vk] + vk * vk), den = 2 * (q - vk);
            // s <= z[k], with z[0] = -inf.
            const bool pop = k > 0 && num * zd[k] <= zn[k] * den;
            if (pop) --k; else { ++k; v[k] = q; zn[k] = num; zd[k] = den; break; }
        }
        if (k < 0) { k = 0; v[0] = q; }
    }
    if (k < 0) return;
    // z[k + 1] = +inf; advance while z[j + 1] < q.
    long long j = 0;
    for (long long q = 0; q < (long long)n; ++q) {
        while (j < k && zn[j + 1] < q * zd[j + 1]) ++j;
        const long long vj = v[j], dq = q - vj;
        f[q * stride] = double(dq * dq + g[vj]);
    }
}

inline constexpr std::int32_t INF32 = std::numeric_limits<std::int32_t>::max();
inline constexpr std::int16_t NONE16 = std::numeric_limits<std::int16_t>::max();

struct EnvelopeI32Scratch {
    std::vector<std::int32_t> v, g;
    std::vector<std::int64_t> hv, zn, zd;
    explicit EnvelopeI32Scratch(std::size_t n) : v(n), g(n), hv(n), zn(n + 1), zd(n + 1) {}
};

// Division-free exact integer parabolic envelope on unit-stride int32 squared distances.
// Bit-identical to envelope_integer() for extent <= 20000 (3 * 20000^2 < INT32_MAX).
// Any line whose values are all in {0, 1} is already optimal (moving >= 1 voxel adds >= 1)
// and is skipped in one bitwise-OR pass; consecutive zero features skip hull popping.
VCR_TARGET_CLONES inline void envelope_i32_unit(std::int32_t* __restrict f, std::size_t n,
                                                std::int32_t* __restrict v,
                                                std::int32_t* __restrict g,
                                                std::int64_t* __restrict hv,
                                                std::int64_t* __restrict zn,
                                                std::int64_t* __restrict zd) {
    std::uint32_t bits = 0;
    for (std::size_t q = 0; q < n; ++q) bits |= static_cast<std::uint32_t>(f[q]);
    if (bits <= 1u) return;

    std::ptrdiff_t k = -1;
    for (std::int64_t q = 0; q < std::int64_t(n); ++q) {
        const std::int32_t fq = f[q];
        g[q] = fq;
        if (fq == INF32) continue;
        const std::int64_t hq = std::int64_t(fq) + q * q;
        if (fq == 0 && k >= 0 && v[k] == std::int32_t(q - 1) && g[q - 1] == 0) {
            ++k;
            v[k] = std::int32_t(q);
            hv[k] = hq;
            zn[k] = 2 * q - 1;
            zd[k] = 2;
            continue;
        }
        while (k >= 0) {
            const std::int64_t vk = v[k];
            const std::int64_t num = hq - hv[k];
            const std::int64_t den = 2 * (q - vk);
            if (k > 0 && num * zd[k] <= zn[k] * den) {
                --k;
            } else {
                ++k;
                v[k] = std::int32_t(q);
                hv[k] = hq;
                zn[k] = num;
                zd[k] = den;
                break;
            }
        }
        if (k < 0) {
            k = 0;
            v[0] = std::int32_t(q);
            hv[0] = hq;
        }
    }
    if (k < 0) return;

    std::ptrdiff_t j = 0;
    for (std::int64_t q = 0; q < std::int64_t(n); ++q) {
        while (j < k && zn[j + 1] < q * zd[j + 1]) ++j;
        const std::int32_t vj = v[j];
        const std::int32_t dq = std::int32_t(q) - vj;
        f[q] = dq * dq + g[vj];
    }
}

// float(std::sqrt(x)) of nonnegative values. Square roots are correctly rounded (and the
// float conversion rounds to nearest) everywhere; std::sqrt's errno handling, which only
// negative inputs need, otherwise prevents vectorization.
inline void sqrt_to_float(const double* in, float* out, std::size_t n) {
    std::size_t i = 0;
#if defined(__SSE2__) && !defined(__CUDACC__)
    for (; i + 2 <= n; i += 2) {
        const __m128 r = _mm_cvtpd_ps(_mm_sqrt_pd(_mm_loadu_pd(in + i)));
        _mm_storel_pi(reinterpret_cast<__m64*>(out + i), r);
    }
#elif defined(__aarch64__) && defined(__ARM_NEON) && !defined(__CUDACC__)
    for (; i + 2 <= n; i += 2) vst1_f32(out + i, vcvt_f32_f64(vsqrtq_f64(vld1q_f64(in + i))));
#endif
    for (; i < n; ++i) out[i] = float(std::sqrt(in[i]));
}

inline void sqrt_i32_store(const std::int32_t* __restrict in, float* __restrict out, std::size_t n) {
    std::size_t i = 0;
#if defined(__SSE2__) && !defined(__CUDACC__)
    for (; i + 4 <= n; i += 4) {
        const __m128i vi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in + i));
        const __m128 f0 = _mm_cvtpd_ps(_mm_sqrt_pd(_mm_cvtepi32_pd(vi)));
        const __m128 f1 = _mm_cvtpd_ps(_mm_sqrt_pd(_mm_cvtepi32_pd(_mm_srli_si128(vi, 8))));
        _mm_storeu_ps(out + i, _mm_movelh_ps(f0, f1));
    }
#elif defined(__aarch64__) && defined(__ARM_NEON) && !defined(__CUDACC__)
    for (; i + 2 <= n; i += 2) {
        const double d[2] = {double(in[i]), double(in[i + 1])};
        vst1_f32(out + i, vcvt_f32_f64(vsqrtq_f64(vld1q_f64(d))));
    }
#endif
    for (; i < n; ++i) out[i] = float(std::sqrt(double(in[i])));
}

inline void sqrt_i32_sub(const std::int32_t* __restrict in, float* __restrict out, std::size_t n) {
    std::size_t i = 0;
#if defined(__SSE2__) && !defined(__CUDACC__)
    for (; i + 4 <= n; i += 4) {
        const __m128i vi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in + i));
        const __m128 f0 = _mm_cvtpd_ps(_mm_sqrt_pd(_mm_cvtepi32_pd(vi)));
        const __m128 f1 = _mm_cvtpd_ps(_mm_sqrt_pd(_mm_cvtepi32_pd(_mm_srli_si128(vi, 8))));
        const __m128 cur = _mm_loadu_ps(out + i);
        _mm_storeu_ps(out + i, _mm_sub_ps(cur, _mm_movelh_ps(f0, f1)));
    }
#elif defined(__aarch64__) && defined(__ARM_NEON) && !defined(__CUDACC__)
    for (; i + 2 <= n; i += 2) {
        const double d[2] = {double(in[i]), double(in[i + 1])};
        const float32x2_t r = vcvt_f32_f64(vsqrtq_f64(vld1q_f64(d)));
        vst1_f32(out + i, vsub_f32(vld1_f32(out + i), r));
    }
#endif
    for (; i < n; ++i) out[i] -= float(std::sqrt(double(in[i])));
}

VCR_TARGET_CLONES inline void square_transpose_i16_to_i32(const std::int16_t* __restrict src, std::int32_t* __restrict dst,
                                                          std::size_t ny, std::size_t nx) {
    constexpr std::size_t B = 16;
    for (std::size_t y0 = 0; y0 < ny; y0 += B) {
        const std::size_t ye = std::min(y0 + B, ny);
        for (std::size_t x0 = 0; x0 < nx; x0 += B) {
            const std::size_t xe = std::min(x0 + B, nx);
            for (std::size_t y = y0; y < ye; ++y) {
                const std::int16_t* row = src + y * nx;
                for (std::size_t x = x0; x < xe; ++x) {
                    const std::int16_t d = row[x];
                    dst[x * ny + y] = (d == NONE16) ? INF32 : std::int32_t(d) * std::int32_t(d);
                }
            }
        }
    }
}

VCR_TARGET_CLONES inline void transpose_i32(const std::int32_t* __restrict src, std::int32_t* __restrict dst,
                                            std::size_t rows, std::size_t cols) {
    constexpr std::size_t B = 16;
    for (std::size_t r0 = 0; r0 < rows; r0 += B) {
        const std::size_t re = std::min(r0 + B, rows);
        for (std::size_t c0 = 0; c0 < cols; c0 += B) {
            const std::size_t ce = std::min(c0 + B, cols);
            for (std::size_t r = r0; r < re; ++r) {
                const std::int32_t* row = src + r * cols;
                for (std::size_t c = c0; c < ce; ++c) dst[c * rows + r] = row[c];
            }
        }
    }
}

// First-axis binary 1D distance into compact int16 storage (valid when extent <= 32766).
VCR_TARGET_CLONES inline bool first_axis_binary_i16(const std::uint8_t* __restrict fg, bool inside,
                                                    std::size_t extent, std::size_t lines,
                                                    std::int16_t* __restrict out_dz) {
    const std::uint8_t target = inside ? 0 : 1;
    std::vector<std::int16_t> last(lines, NONE16);
    std::vector<std::uint8_t> seen(lines, 0);
    for (std::size_t q = 0; q < extent; ++q) {
        const std::uint8_t* __restrict row = fg + q * lines;
        std::int16_t* __restrict dst = out_dz + q * lines;
        std::int16_t* __restrict cur = last.data();
        std::uint8_t* __restrict sn = seen.data();
        for (std::size_t i = 0; i < lines; ++i) {
            const bool feat = row[i] == target;
            const std::int16_t d = feat ? std::int16_t(0) : (cur[i] == NONE16 ? NONE16 : std::int16_t(cur[i] + 1));
            cur[i] = d;
            dst[i] = d;
            sn[i] |= std::uint8_t(feat);
        }
    }
    std::uint8_t any = 0;
    for (std::size_t i = 0; i < lines; ++i) any |= seen[i];
    if (!any) return false;
    std::fill(last.begin(), last.end(), NONE16);
    for (std::size_t q = extent; q-- > 0;) {
        const std::uint8_t* __restrict row = fg + q * lines;
        std::int16_t* __restrict dst = out_dz + q * lines;
        std::int16_t* __restrict cur = last.data();
        for (std::size_t i = 0; i < lines; ++i) {
            const bool feat = row[i] == target;
            const std::int16_t b = feat ? std::int16_t(0) : (cur[i] == NONE16 ? NONE16 : std::int16_t(cur[i] + 1));
            cur[i] = b;
            const std::int16_t f = dst[i];
            dst[i] = f < b ? f : b;
        }
    }
    return true;
}

// Slice-fused L2-resident 3D binary EDT (bit-identical to double squared_edt + sqrt_to_float).
inline bool distance_binary_3d(const std::vector<std::uint8_t>& foreground, const Grid& g,
                               bool inside, bool implicit_background, float* out, bool subtract) {
    const std::size_t nz = g.shape[0], ny = g.shape[1], nx = g.shape[2], plane = ny * nx;
    std::vector<std::int16_t> dz(g.size);
    if (!first_axis_binary_i16(foreground.data(), inside, nz, plane, dz.data())) {
        if (implicit_background) {
            for (std::size_t z = 0; z < nz; ++z) {
                const double z1 = double(z + 1), z1s = z1 * z1;
                for (std::size_t y = 0; y < ny; ++y) {
                    const double y2 = z1s + double(y) * double(y);
                    float* row = out + (z * ny + y) * nx;
                    for (std::size_t x = 0; x < nx; ++x) {
                        const float v = float(std::sqrt(y2 + double(x) * double(x)));
                        if (subtract) row[x] -= v; else row[x] = v;
                    }
                }
            }
        } else if (!subtract) {
            std::fill_n(out, g.size, 0.f);
        }
        return true;
    }

    std::vector<std::int32_t> tile_t(nx * ny), slice(ny * nx);
    EnvelopeI32Scratch scratch(std::max(ny, nx));
    for (std::size_t z = 0; z < nz; ++z) {
        square_transpose_i16_to_i32(dz.data() + z * plane, tile_t.data(), ny, nx);
        for (std::size_t x = 0; x < nx; ++x)
            envelope_i32_unit(tile_t.data() + x * ny, ny, scratch.v.data(), scratch.g.data(),
                              scratch.hv.data(), scratch.zn.data(), scratch.zd.data());
        transpose_i32(tile_t.data(), slice.data(), nx, ny);
        float* dst_slice = out + z * plane;
        for (std::size_t y = 0; y < ny; ++y) {
            std::int32_t* row = slice.data() + y * nx;
            envelope_i32_unit(row, nx, scratch.v.data(), scratch.g.data(),
                              scratch.hv.data(), scratch.zn.data(), scratch.zd.data());
            if (subtract) sqrt_i32_sub(row, dst_slice + y * nx, nx);
            else sqrt_i32_store(row, dst_slice + y * nx, nx);
        }
    }
    return true;
}

inline bool distance_binary_2d(const std::vector<std::uint8_t>& foreground, const Grid& g,
                               bool inside, bool implicit_background, float* out, bool subtract) {
    const std::size_t ny = g.shape[0], nx = g.shape[1];
    std::vector<std::int16_t> dy(g.size);
    if (!first_axis_binary_i16(foreground.data(), inside, ny, nx, dy.data())) {
        if (implicit_background) {
            for (std::size_t y = 0; y < ny; ++y) {
                const double y1 = double(y + 1), y1s = y1 * y1;
                float* row = out + y * nx;
                for (std::size_t x = 0; x < nx; ++x) {
                    const float v = float(std::sqrt(y1s + double(x) * double(x)));
                    if (subtract) row[x] -= v; else row[x] = v;
                }
            }
        } else if (!subtract) {
            std::fill_n(out, g.size, 0.f);
        }
        return true;
    }
    std::vector<std::int32_t> row_buf(nx);
    EnvelopeI32Scratch scratch(nx);
    for (std::size_t y = 0; y < ny; ++y) {
        const std::int16_t* src = dy.data() + y * nx;
        for (std::size_t x = 0; x < nx; ++x) {
            const std::int16_t d = src[x];
            row_buf[x] = (d == NONE16) ? INF32 : std::int32_t(d) * std::int32_t(d);
        }
        envelope_i32_unit(row_buf.data(), nx, scratch.v.data(), scratch.g.data(),
                          scratch.hv.data(), scratch.zn.data(), scratch.zd.data());
        if (subtract) sqrt_i32_sub(row_buf.data(), out + y * nx, nx);
        else sqrt_i32_store(row_buf.data(), out + y * nx, nx);
    }
    return true;
}

// Slice-fused, L1-row-fused 3D Scharr gradient + normalization (100% bit-exact vs 3x separable() + norm).
VCR_TARGET_CLONES inline void scharr_z_pair(const float* __restrict pm, const float* __restrict p0,
                                            const float* __restrict pp, float* __restrict sz,
                                            float* __restrict dz, std::size_t n) {
    constexpr double w0 = 3.0 / 16.0, w1 = 10.0 / 16.0, w2 = 3.0 / 16.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double a = double(pm[i]), b = double(p0[i]), c = double(pp[i]);
        double s = 0.0; s += w0 * a; s += w1 * b; s += w2 * c;
        sz[i] = float(s);
        double d = 0.0; d += -1.0 * a; d += 0.0 * b; d += 1.0 * c;
        dz[i] = float(d);
    }
}

VCR_TARGET_CLONES inline void scharr_y_row_fused(const float* __restrict dz_m, const float* __restrict dz_0, const float* __restrict dz_p,
                                                 const float* __restrict sz_m, const float* __restrict sz_0, const float* __restrict sz_p,
                                                 float* __restrict r_sy_dz, float* __restrict r_dy_sz, float* __restrict r_sy_sz,
                                                 std::size_t nx) {
    constexpr double w0 = 3.0 / 16.0, w1 = 10.0 / 16.0, w2 = 3.0 / 16.0;
    for (std::size_t x = 0; x < nx; ++x) {
        double a = 0.0; a += w0 * double(dz_m[x]); a += w1 * double(dz_0[x]); a += w2 * double(dz_p[x]);
        r_sy_dz[x] = float(a);
        const double sm = double(sz_m[x]), s0 = double(sz_0[x]), sp = double(sz_p[x]);
        double b = 0.0; b += -1.0 * sm; b += 0.0 * s0; b += 1.0 * sp;
        r_dy_sz[x] = float(b);
        double c = 0.0; c += w0 * sm; c += w1 * s0; c += w2 * sp;
        r_sy_sz[x] = float(c);
    }
}

VCR_TARGET_CLONES inline void scharr_x_row_fused(const float* __restrict r_sy_dz, const float* __restrict r_dy_sz,
                                                 const float* __restrict r_sy_sz,
                                                 float* __restrict gz, float* __restrict gy, float* __restrict gx,
                                                 std::size_t nx) {
    constexpr double w0 = 3.0 / 16.0, w1 = 10.0 / 16.0, w2 = 3.0 / 16.0;
    const auto do_one = [&](std::size_t x, std::size_t xm, std::size_t xp) {
        double a = 0.0; a += w0 * double(r_sy_dz[xm]); a += w1 * double(r_sy_dz[x]); a += w2 * double(r_sy_dz[xp]);
        gz[x] = float(a);
        double b = 0.0; b += w0 * double(r_dy_sz[xm]); b += w1 * double(r_dy_sz[x]); b += w2 * double(r_dy_sz[xp]);
        gy[x] = float(b);
        double c = 0.0; c += -1.0 * double(r_sy_sz[xm]); c += 0.0 * double(r_sy_sz[x]); c += 1.0 * double(r_sy_sz[xp]);
        gx[x] = float(c);
    };
    if (nx == 1) { do_one(0, 0, 0); return; }
    do_one(0, 0, 1);
    for (std::size_t x = 1; x + 1 < nx; ++x) {
        double a = 0.0; a += w0 * double(r_sy_dz[x - 1]); a += w1 * double(r_sy_dz[x]); a += w2 * double(r_sy_dz[x + 1]);
        gz[x] = float(a);
        double b = 0.0; b += w0 * double(r_dy_sz[x - 1]); b += w1 * double(r_dy_sz[x]); b += w2 * double(r_dy_sz[x + 1]);
        gy[x] = float(b);
        double c = 0.0; c += -1.0 * double(r_sy_sz[x - 1]); c += 0.0 * double(r_sy_sz[x]); c += 1.0 * double(r_sy_sz[x + 1]);
        gx[x] = float(c);
    }
    do_one(nx - 1, nx - 2, nx - 1);
}

inline void normalize_normals_row(const float* __restrict gz, const float* __restrict gy, const float* __restrict gx,
                                  float* __restrict out0, float* __restrict out1, float* __restrict out2,
                                  const std::size_t map[3], std::size_t n) {
    const float* g[3] = {gz, gy, gx};
    const float* __restrict s0 = g[map[0]];
    const float* __restrict s1 = g[map[1]];
    const float* __restrict s2 = g[map[2]];
    std::size_t i = 0;
#if defined(__SSE2__) && !defined(__CUDACC__)
    const __m128d eps = _mm_set1_pd(1e-6);
    for (; i + 2 <= n; i += 2) {
        const double nz0 = double(gz[i] * gz[i]) + double(gy[i] * gy[i]) + double(gx[i] * gx[i]);
        const double nz1 = double(gz[i + 1] * gz[i + 1]) + double(gy[i + 1] * gy[i + 1]) + double(gx[i + 1] * gx[i + 1]);
        const __m128d norm = _mm_max_pd(_mm_sqrt_pd(_mm_set_pd(nz1, nz0)), eps);
        const __m128d r0 = _mm_div_pd(_mm_set_pd(double(s0[i + 1]), double(s0[i])), norm);
        const __m128d r1 = _mm_div_pd(_mm_set_pd(double(s1[i + 1]), double(s1[i])), norm);
        const __m128d r2 = _mm_div_pd(_mm_set_pd(double(s2[i + 1]), double(s2[i])), norm);
        _mm_storel_pi(reinterpret_cast<__m64*>(out0 + i), _mm_cvtpd_ps(r0));
        _mm_storel_pi(reinterpret_cast<__m64*>(out1 + i), _mm_cvtpd_ps(r1));
        _mm_storel_pi(reinterpret_cast<__m64*>(out2 + i), _mm_cvtpd_ps(r2));
    }
#elif defined(__aarch64__) && defined(__ARM_NEON) && !defined(__CUDACC__)
    const float64x2_t eps = vdupq_n_f64(1e-6);
    for (; i + 2 <= n; i += 2) {
        const double sum[2] = {
            double(gz[i] * gz[i]) + double(gy[i] * gy[i]) + double(gx[i] * gx[i]),
            double(gz[i + 1] * gz[i + 1]) + double(gy[i + 1] * gy[i + 1]) + double(gx[i + 1] * gx[i + 1])
        };
        const float64x2_t norm = vmaxq_f64(vsqrtq_f64(vld1q_f64(sum)), eps);
        const double v0[2] = {double(s0[i]), double(s0[i + 1])};
        const double v1[2] = {double(s1[i]), double(s1[i + 1])};
        const double v2[2] = {double(s2[i]), double(s2[i + 1])};
        vst1_f32(out0 + i, vcvt_f32_f64(vdivq_f64(vld1q_f64(v0), norm)));
        vst1_f32(out1 + i, vcvt_f32_f64(vdivq_f64(vld1q_f64(v1), norm)));
        vst1_f32(out2 + i, vcvt_f32_f64(vdivq_f64(vld1q_f64(v2), norm)));
    }
#endif
    for (; i < n; ++i) {
        const double sum = double(gz[i] * gz[i]) + double(gy[i] * gy[i]) + double(gx[i] * gx[i]);
        const double norm = std::max(std::sqrt(sum), 1e-6);
        out0[i] = float(double(s0[i]) / norm);
        out1[i] = float(double(s1[i]) / norm);
        out2[i] = float(double(s2[i]) / norm);
    }
}

inline void compute_scharr_normals_3d(const std::vector<float>& result, const Grid& g,
                                      const std::string& components, Array& normals_arr) {
    const std::size_t nz = g.shape[0], ny = g.shape[1], nx = g.shape[2], plane = ny * nx;
    const std::size_t map[3] = {std::size_t(axis(components[0], 3)),
                                std::size_t(axis(components[1], 3)),
                                std::size_t(axis(components[2], 3))};
    auto* base = static_cast<float*>(normals_arr.data());
    float* ch0 = base;
    float* ch1 = base + g.size;
    float* ch2 = base + 2 * g.size;

    std::vector<float> sz(plane), dz(plane);
    std::vector<float> r_sy_dz(nx), r_dy_sz(nx), r_sy_sz(nx), r_gz(nx), r_gy(nx), r_gx(nx);

    for (std::size_t z = 0; z < nz; ++z) {
        const float* pm = result.data() + (z ? z - 1 : 0) * plane;
        const float* p0 = result.data() + z * plane;
        const float* pp = result.data() + (z + 1 < nz ? z + 1 : nz - 1) * plane;
        scharr_z_pair(pm, p0, pp, sz.data(), dz.data(), plane);
        const std::size_t z_off = z * plane;
        for (std::size_t y = 0; y < ny; ++y) {
            const std::size_t ym = y ? y - 1 : 0;
            const std::size_t yp = y + 1 < ny ? y + 1 : ny - 1;
            scharr_y_row_fused(dz.data() + ym * nx, dz.data() + y * nx, dz.data() + yp * nx,
                               sz.data() + ym * nx, sz.data() + y * nx, sz.data() + yp * nx,
                               r_sy_dz.data(), r_dy_sz.data(), r_sy_sz.data(), nx);
            scharr_x_row_fused(r_sy_dz.data(), r_dy_sz.data(), r_sy_sz.data(),
                               r_gz.data(), r_gy.data(), r_gx.data(), nx);
            const std::size_t off = z_off + y * nx;
            normalize_normals_row(r_gz.data(), r_gy.data(), r_gx.data(), ch0 + off, ch1 + off, ch2 + off, map, nx);
        }
    }
}

// Squared EDT to the nearest voxel where `feature` holds, all axes; with
// `index`, also each voxel's nearest feature as a flat index.
// The first axis of a 0/inf (feature/background) volume: envelope() then yields, on lines with
// a feature, (q - nearest feature)^2 + 0, an exact integer square, and leaves featureless lines
// unchanged. Forward/backward integer scans give the same values, vectorized across the lines.
VCR_TARGET_CLONES inline void first_axis_binary(std::vector<double>& f, const Grid& g) {
    const auto extent = g.shape[0], lines = g.size / extent;
    const std::int32_t none = std::int32_t(1) << 30;  // beyond any extent: lines with no feature
    std::vector<std::int32_t> forward(lines, none), backward(lines, none), distance(g.size);
    std::vector<std::uint8_t> any(lines, 0);
    for (std::size_t q = 0; q < extent; ++q) {
        const double* __restrict row = f.data() + q * lines;
        std::int32_t* __restrict out = distance.data() + q * lines;
        std::int32_t* __restrict last = forward.data();
        std::uint8_t* __restrict seen = any.data();
        for (std::size_t i = 0; i < lines; ++i) {
            const bool feature = row[i] == 0;
            last[i] = feature ? 0 : last[i] + 1;
            out[i] = last[i];
            seen[i] |= std::uint8_t(feature);
        }
    }
    for (std::size_t q = extent; q-- > 0;) {
        double* row = f.data() + q * lines;
        const std::int32_t* __restrict out = distance.data() + q * lines;
        std::int32_t* __restrict next = backward.data();
        const std::uint8_t* __restrict seen = any.data();
        for (std::size_t i = 0; i < lines; ++i) {
            const double value = row[i];
            next[i] = value == 0 ? 0 : next[i] + 1;
            const double dq = double(out[i] < next[i] ? out[i] : next[i]);
            row[i] = seen[i] ? dq * dq : value;
        }
    }
}
inline void squared_edt(std::vector<double>& f, const Grid& g, std::vector<long long>* index = nullptr, bool binary = false) {
    const auto n = *std::max_element(g.shape.begin(), g.shape.end());
    std::vector<long long> v(n), index_scratch(index ? n : 0); std::vector<double> z(n + 1), scratch(n);
    const bool first_binary = binary && !index;
    // Binary inputs keep every finite value an integer; under 2^16 per axis, values stay below
    // 3 * 2^32 and envelope_integer's cross products below 2^51.
    const bool integer = binary && n < (std::size_t(1) << 16);
    std::vector<long long> zn(integer ? n + 1 : 0), zd(integer ? n + 1 : 0), values(integer ? n : 0);
    if (first_binary) first_axis_binary(f, g);
    for (std::size_t a = first_binary ? 1 : 0; a < g.shape.size(); ++a) {
        const auto stride = g.stride[a], extent = g.shape[a], block = stride * extent;
        // Line starts (coordinate a is 0) in ascending order, without a div/mod per voxel.
        for (std::size_t outer = 0; outer < g.size; outer += block)
            for (std::size_t i = outer; i < outer + stride; ++i) {
                if (integer && !index) { envelope_integer(f.data() + i, extent, stride, v.data(), zn.data(), zd.data(), values.data()); continue; }
                envelope(f.data() + i, extent, stride, v.data(), z.data(), scratch.data(),
                         index ? index->data() + i : nullptr, index_scratch.data());
            }
    }
}
// Distances to the nearest voxel of the other class. A class absent from the
// grid contributes zero (SciPy's result is undefined there). `nearest` takes
// each voxel's nearest feature as a flat index; -1 stands for (-1, 0, ...),
// the implicit background, and an absent class otherwise gives the voxel itself.
inline std::vector<float> distance(const std::vector<std::uint8_t>& foreground, const Grid& g, bool inside, bool implicit_background = false,
                                   std::vector<long long>* nearest = nullptr) {
    std::vector<double> f(g.size); bool any = false;
    if (nearest) nearest->assign(g.size, 0);
    for (std::size_t i = 0; i < g.size; ++i) {
        const bool feature = bool(foreground[i]) != inside; f[i] = feature ? 0 : 1e300; any |= feature;
        if (nearest) (*nearest)[i] = (long long)i;
    }
    if (!any) {
        if (nearest && implicit_background) std::fill(nearest->begin(), nearest->end(), -1);
        std::vector<float> result(g.size, 0.f);
        if (implicit_background) for (std::size_t i=0;i<g.size;++i) {
            double sum=0;for(std::size_t a=0;a<g.shape.size();++a){const double x=double(g.coord(i,a))+(a==0?1:0);sum+=x*x;}
            result[i]=float(std::sqrt(sum));
        }
        return result;
    }
    squared_edt(f, g, nearest, true);
    std::vector<float> result(g.size);
    sqrt_to_float(f.data(), result.data(), g.size);
    return result;
}
} // namespace distance_detail

inline Parameters sample(const DistanceTransform&, const Sample&, Random&) { return {}; }
inline void apply(const DistanceTransform& t, Sample& s, const Parameters&) {
    using namespace distance_detail;
    std::vector<std::pair<std::string, Field>> outputs;
    for (const auto& [name, f] : s) if (selected_label(name, f, t.on)) {
        const auto& a = f.array; Grid g(a.spatial()); const auto d = g.shape.size();
        require(t.channel < a.shape[0], "DistanceTransform channel out of bounds");
        std::vector<std::uint8_t> foreground(g.size);
        a.typed([&](const auto* src) {
            const auto* ch = src + t.channel * g.size;
            const double thr = t.threshold;
            for (std::size_t i = 0; i < g.size; ++i) foreground[i] = double(ch[i]) > thr;
        });
        std::vector<float> result(g.size, 0.f);
        std::vector<long long> outside_nearest, inside_nearest;
        const bool indices = !t.indices.empty();
        const auto max_dim = *std::max_element(g.shape.begin(), g.shape.end());
        const bool fast_3d = !indices && d == 3 && max_dim <= 20000;
        const bool fast_2d = !indices && d == 2 && max_dim <= 20000;
        if (fast_3d) {
            if (t.mode != DistanceMode::Inside)
                distance_binary_3d(foreground, g, false, t.implicit_background, result.data(), false);
            if (t.mode != DistanceMode::Outside)
                distance_binary_3d(foreground, g, true, t.implicit_background, result.data(), true);
        } else if (fast_2d) {
            if (t.mode != DistanceMode::Inside)
                distance_binary_2d(foreground, g, false, t.implicit_background, result.data(), false);
            if (t.mode != DistanceMode::Outside)
                distance_binary_2d(foreground, g, true, t.implicit_background, result.data(), true);
        } else {
            if (t.mode != DistanceMode::Inside) result = distance(foreground, g, false, t.implicit_background, indices ? &outside_nearest : nullptr);
            if (t.mode != DistanceMode::Outside) {
                auto inside = distance(foreground, g, true, t.implicit_background, indices ? &inside_nearest : nullptr);
                for (std::size_t i = 0; i < g.size; ++i) result[i] -= inside[i];
            }
        }
        if (t.mode == DistanceMode::Inside) for (auto& x : result) x = -x;
        if (indices) {
            // The nearest voxel of the other class: foreground voxels (signed, inside)
            // from the inside pass, background voxels from the outside pass.
            Shape ishape{d}; ishape.insert(ishape.end(), g.shape.begin(), g.shape.end());
            Field nearest{Array(ishape, 'i', 4), derived(Role::Label), name};
            auto* out = static_cast<std::int32_t*>(nearest.array.data());
            for (std::size_t i = 0; i < g.size; ++i) {
                const bool from_inside = t.mode == DistanceMode::Inside || (t.mode == DistanceMode::Signed && foreground[i]);
                const auto j = (from_inside ? inside_nearest : outside_nearest)[i];
                for (std::size_t a = 0; a < d; ++a) out[a * g.size + i] = j < 0 ? (a == 0 ? -1 : 0) : std::int32_t(g.coord(std::size_t(j), a));
            }
            outputs.emplace_back(name + t.indices, std::move(nearest));
        }
        Shape shape{1}; shape.insert(shape.end(), g.shape.begin(), g.shape.end());
        Field out{Array(shape), derived(Role::Scalar), name}; out.array.channel(0, result);
        if (!t.normals.empty()) {
            Shape vshape{d}; vshape.insert(vshape.end(), g.shape.begin(), g.shape.end());
            Field normals{Array(vshape), derived(Role::NormalField, t.components), name};
            if (d == 3 && normals.array.kind == 'f' && normals.array.bytes == 4) {
                compute_scharr_normals_3d(result, g, t.components, normals.array);
            } else {
                std::vector<std::vector<float>> gradient(d, result);
                for (std::size_t a = 0; a < d; ++a) {
                    std::vector<Taps> taps(d, scharr_smooth()); taps[a] = scharr_derivative();
                    separable(gradient[a], g, taps, Boundary::Reflect);
                }
                for (std::size_t i = 0; i < g.size; ++i) {
                    double norm = 0; for (std::size_t a = 0; a < d; ++a) norm += gradient[a][i] * gradient[a][i];
                    norm = std::max(std::sqrt(norm), 1e-6);
                    for (std::size_t a = 0; a < d; ++a) gradient[a][i] /= norm;
                }
                for (std::size_t j = 0; j < d; ++j) normals.array.channel(j, gradient[std::size_t(axis(t.components[j], d))]);
            }
            outputs.emplace_back(name + t.normals, std::move(normals));
        }
        outputs.emplace_back(name + t.suffix, std::move(out));
    }
    for (auto& [name, f] : outputs) { require(!s.count(name), "derived field already exists: " + name); s.emplace(name, std::move(f)); }
}

} // namespace vcr::transforms
