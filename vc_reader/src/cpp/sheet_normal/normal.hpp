#pragma once
#include "../symmetric_eigen.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>
#ifdef __CUDACC__
#define VCR_SHEET_HD __host__ __device__
#else
#define VCR_SHEET_HD
#endif
#ifdef VC_READER_CUDA
#include "../cuda_buffer.hpp"
#endif

// SIMD feature selection for CPU paths (disabled under nvcc and when forced scalar).
#if !defined(__CUDACC__) && !defined(VCR_SHEET_NORMAL_SCALAR)
#if defined(__AVX2__) && !defined(VCR_SHEET_NORMAL_NO_AVX2)
#define VCR_SHEET_AVX2_STATIC 1
#define VCR_SHEET_AVX2_RUNTIME 0
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(VCR_SHEET_NORMAL_NO_AVX2)
#define VCR_SHEET_AVX2_STATIC 0
#define VCR_SHEET_AVX2_RUNTIME 1
#else
#define VCR_SHEET_AVX2_STATIC 0
#define VCR_SHEET_AVX2_RUNTIME 0
#endif
#if (defined(__SSE2__) || defined(_M_X64))
#define VCR_SHEET_HAS_SSE2 1
#else
#define VCR_SHEET_HAS_SSE2 0
#endif
#else
#define VCR_SHEET_AVX2_STATIC 0
#define VCR_SHEET_AVX2_RUNTIME 0
#define VCR_SHEET_HAS_SSE2 0
#endif

#if VCR_SHEET_AVX2_STATIC || VCR_SHEET_AVX2_RUNTIME
#define VCR_SHEET_HAS_AVX2 1
#include <immintrin.h>
#else
#define VCR_SHEET_HAS_AVX2 0
#if VCR_SHEET_HAS_SSE2
#include <emmintrin.h>
#endif
#endif

#if VCR_SHEET_AVX2_RUNTIME
// Target AVX2 without FMA so float32 filters keep unfused rounding like CUDA (--fmad=false).
#define VCR_SHEET_AVX2_ENTRY inline __attribute__((noinline, target("avx2")))
#define VCR_SHEET_AVX2_HELPER inline __attribute__((target("avx2")))
#else
#define VCR_SHEET_AVX2_ENTRY inline
#define VCR_SHEET_AVX2_HELPER inline
#endif

#if defined(_MSC_VER)
#define VCR_SHEET_RESTRICT __restrict
#elif defined(__GNUC__) || defined(__clang__)
#define VCR_SHEET_RESTRICT __restrict__
#else
#define VCR_SHEET_RESTRICT
#endif

namespace vcr::sheet_normal {
#ifdef VC_READER_CUDA
// image/output are device storage; centers are host XYZ/validity metadata.
device::Storage cuda(const void* image, bool floating, const float* centers,
                     std::size_t batch, int device, device::Storage output = {});
#endif
inline constexpr const char* recipe="ct-anisotropic-1-24-4-grid3-r48-v4";
constexpr int width=109, sites=33, count=sites*sites*sites;
constexpr int zcount=sites*width*width, ycount=sites*sites*width;
// Where the patch of one XYZ query sits: its ZYX start, and the query's XYZ offset from the
// 3-voxel lattice. Global coordinates stay float64 until the lattice origin is removed.
// valid: the whole patch lies inside the volume (shape ZYX).
inline void region(const double* xyz,const std::int64_t* shape,std::int64_t* start,float* offset,bool* valid) {
    *valid=true;
    for(int axis=0;axis<3;++axis) {
        if(!std::isfinite(xyz[axis]) || std::abs(xyz[axis])>=0x1p52) throw std::invalid_argument("invalid sheet-normal point");
        const double lattice=std::floor(xyz[axis]/3)*3;
        start[2-axis]=std::int64_t(lattice)-54;
        // float32 can round a difference just below 3 up to 3: keep the open bound.
        offset[axis]=std::min(float(xyz[axis]-lattice),std::nextafter(3.f,0.f));
        *valid&=start[2-axis]>=0 && start[2-axis]+width<=shape[2-axis];
    }
}
// The patch-local XYZ center and validity the estimators take, for offsets in [0,3).
inline void center(const float* offset,bool valid,float* out) {
    for(int axis=0;axis<3;++axis) {
        if(!std::isfinite(offset[axis]) || offset[axis]<0 || offset[axis]>=3) throw std::invalid_argument("offsets_xyz must be finite (B,3) values in [0,3)");
        // Preserve the open upper bound after float32 addition near a lattice edge.
        out[axis]=std::min(offset[axis]+48.f,std::nextafter(51.f,48.f));
    }
    out[3]=valid;
}
// Centers (B,4) are patch-local XYZ in [48,51) plus validity.
inline void check_centers(const float* centers,std::size_t batch) {
    for(std::size_t b=0;b<batch;++b) for(int j=0;j<3;++j)
        if(!std::isfinite(centers[4*b+j]) || centers[4*b+j]<48 || centers[4*b+j]>=51)
            throw std::invalid_argument("center must be in [48,51)");
}
struct Kernels {
    float taps[4][13]{}; // smooth/derivative sigma 2, then sigma 1, zero padded
    Kernels() {
        for(int scale=0;scale<2;++scale) {
            double sigma=scale ? 1. : 2., sum=0;
            int r=scale ? 3 : 6;
            for(int j=-r;j<=r;++j) sum+=std::exp(-.5*j*j/(sigma*sigma));
            for(int j=-r;j<=r;++j) {
                double g=std::exp(-.5*j*j/(sigma*sigma))/sum;
                taps[scale*2][j+6]=float(g);
                taps[scale*2+1][j+6]=float(g*j/(sigma*sigma));
            }
        }
    }
};
// Only the seven tensor sums and the 3x3 eigensystem use float64: the
// relative eigengap validity threshold is 1e-6, including low-contrast CT.
// Images, separable filters, gradients and magnitudes are float32.
VCR_SHEET_HD inline bool principal(const double* sums, double* normal, double& gap) {
    if(!(sums[6]>0)) return false;
    double a[9]={sums[0],sums[1],sums[2],sums[1],sums[3],sums[4],sums[2],sums[4],sums[5]};
    for(double& v:a) v/=sums[6];
    double values[3], vectors[9];
    math::symmetric_eigen(a,3,values,vectors);
    if(!(values[2]>1e-12)) return false;
    gap=(values[2]-values[1])/values[2];
    if(!(gap>1e-6)) return false;
    for(int j=0;j<3;++j) normal[j]=vectors[3*j+2];
    return true;
}
VCR_SHEET_HD inline float magnitude(float x,float y,float z) {
    return float(sqrt(double(x)*x+double(y)*y+double(z)*z));
}
// The first pass's weight of site i, exactly as contribution() computes it.
VCR_SHEET_HD inline double plain_weight(int i,const float* center) {
    double x=3*(i%sites)-center[0], y=3*((i/sites)%sites)-center[1], z=3*(i/(sites*sites))-center[2];
    double exponent=(x*x+y*y+z*z)/576.;
    return exp(-.5*exponent);
}
VCR_SHEET_HD inline void contribution(int i,const float* g,const float* center,
                                    const double* normal,float floor,bool refine,double* sums) {
    double x=3*(i%sites)-center[0], y=3*((i/sites)%sites)-center[1], z=3*(i/(sites*sites))-center[2];
    double exponent=(x*x+y*y+z*z)/576.;
    if(refine) { double along=x*normal[0]+y*normal[1]+z*normal[2]; exponent+=along*along*(1./16.-1./576.); }
    double gx=g[i], gy=g[count+i], gz=g[2*count+i];
    double weight=exp(-.5*exponent);
    if(refine) { float mag=magnitude(float(gx),float(gy),float(gz)); weight/=mag>floor ? mag : floor; }
    sums[0]+=weight*gx*gx; sums[1]+=weight*gx*gy; sums[2]+=weight*gx*gz;
    sums[3]+=weight*gy*gy; sums[4]+=weight*gy*gz; sums[5]+=weight*gz*gz; sums[6]+=weight;
}

namespace detail {
constexpr int row_stride = 112; // padded multiple of 16 floats for SIMD loads/stores
constexpr int plane_floats = width * row_stride;

inline bool cpu_has_avx2() {
#if VCR_SHEET_AVX2_STATIC
    return true;
#elif VCR_SHEET_AVX2_RUNTIME
    static const bool supported = __builtin_cpu_supports("avx2");
    return supported;
#else
    return false;
#endif
}

// Compute r^(-16) via 4 squarings of 1/r.
inline double inv_pow16(double r) {
    double v = 1.0 / r;
    v *= v;
    v *= v;
    v *= v;
    v *= v;
    return v;
}

// Deinterleave a 109-element row by stride-3 residue so X-pass taps become unit-stride loads.
inline void deinterleave_row(const float* VCR_SHEET_RESTRICT yrow, int k_start,
                             float* VCR_SHEET_RESTRICT m0, float* VCR_SHEET_RESTRICT m1,
                             float* VCR_SHEET_RESTRICT m2)
{
    for (int k = k_start; k < 36; ++k) {
        m0[k] = yrow[3 * k];
        m1[k] = yrow[3 * k + 1];
        m2[k] = yrow[3 * k + 2];
    }
    if (k_start == 0) m0[36] = yrow[108];
}

// Exact lattice factorization of the 3D Gaussian weight field for both Pass 0 (isotropic)
// and Passes 1..3 (anisotropic). Replaces 143,748 exp() calls per query with 693 exp() calls.
template<class Pass0Fn, class RefineFn>
inline void evaluate_factored(
    const float* VCR_SHEET_RESTRICT gradients,
    const double* VCR_SHEET_RESTRICT inv_denom,
    const float* center,
    float* output,
    Pass0Fn pass0_fn,
    RefineFn refine_fn)
{
    double xs[sites], ys[sites], zs[sites];
    for (int k = 0; k < sites; ++k) {
        xs[k] = 3.0 * k - double(center[0]);
        ys[k] = 3.0 * k - double(center[1]);
        zs[k] = 3.0 * k - double(center[2]);
    }
    constexpr double c_iso = -0.5 / 576.0;
    constexpr double d_aniso = -0.5 * (1.0 / 16.0 - 1.0 / 576.0);
    double normal[3]{}, gap = 0;
    bool valid = true;

    // Pass 0: exp(c_iso * (x^2 + y^2 + z^2)) = wx[ix] * wy[iy] * wz[iz]
    {
        double wx[sites], wy[sites], wz[sites];
        for (int k = 0; k < sites; ++k) {
            wx[k] = std::exp(c_iso * xs[k] * xs[k]);
            wy[k] = std::exp(c_iso * ys[k] * ys[k]);
            wz[k] = std::exp(c_iso * zs[k] * zs[k]);
        }
        double sums[7]{};
        pass0_fn(gradients, gradients + count, gradients + 2 * count, wx, wy, wz, sums);
        valid = principal(sums, normal, gap);
    }

    // Passes 1..3: writing x = x16 + 3*(ix-16) and y = y16 + 3*(iy-16), the quadratic
    // anisotropic exponent factors into 1D tables plus geometric progressions along iy and ix.
    const float* gf0 = gradients + 3 * count;
    const float* gf1 = gf0 + count;
    const float* gf2 = gf0 + 2 * count;
    const double x16 = xs[16], y16 = ys[16];

    for (int pass = 1; pass < 4 && valid; ++pass) {
        const double nx = normal[0], ny = normal[1], nz = normal[2];
        const double cx = c_iso + d_aniso * nx * nx;
        const double cy = c_iso + d_aniso * ny * ny;
        const double cz = c_iso + d_aniso * nz * nz;
        const double d2_xy_x16 = 2.0 * d_aniso * nx * ny * x16;
        const double d2_xz_x16 = 2.0 * d_aniso * nx * nz * x16;
        const double d2_yz_y16 = 2.0 * d_aniso * ny * nz * y16;
        const double a_xy = 6.0 * d_aniso * nx * ny;
        const double a_xz = 6.0 * d_aniso * nx * nz;
        const double a_yz = 6.0 * d_aniso * ny * nz;

        double ex[sites], wy[sites], wz[sites], qy[sites], qz[sites], qy_m16[sites], qz_m16[sites], ryz[sites];
        for (int k = 0; k < sites; ++k) {
            ex[k] = std::exp(cx * xs[k] * xs[k]);
            wy[k] = std::exp(cy * ys[k] * ys[k] + d2_xy_x16 * ys[k]);
            wz[k] = std::exp(cz * zs[k] * zs[k] + (d2_xz_x16 + d2_yz_y16) * zs[k]);
            qy[k] = std::exp(a_xy * ys[k]);
            qz[k] = std::exp(a_xz * zs[k]);
            qy_m16[k] = inv_pow16(qy[k]);
            qz_m16[k] = inv_pow16(qz[k]);
            ryz[k] = std::exp(a_yz * zs[k]);
        }

        double sums[7]{};
        refine_fn(gf0, gf1, gf2, inv_denom, ex, wy, wz, qy, qz, qy_m16, qz_m16, ryz, sums);
        valid = principal(sums, normal, gap);
    }

    if (valid) {
        for (int j = 0; j < 3; ++j) output[j] = float(normal[j]);
        output[3] = float(gap);
    }
}

// Sliding-window Z->Y->X separable filter driver. Keeps the exact j=0..12 float32 addition
// order while cutting workspace memory from ~9.3 MiB to ~830 KiB and converting each plane once.
template<class T, class ConvertFn, class ZPassFn, class YXPassFn, class InvDenomFn>
inline void prepare_driver(
    const T* src,
    const Kernels& k,
    float* VCR_SHEET_RESTRICT ring,
    float* VCR_SHEET_RESTRICT zslice,
    float* VCR_SHEET_RESTRICT mags,
    float* VCR_SHEET_RESTRICT mags_tmp,
    float* VCR_SHEET_RESTRICT g,
    double* VCR_SHEET_RESTRICT inv_denom,
    float& out_floor,
    ConvertFn convert_fn,
    ZPassFn zpass_fn,
    YXPassFn yx_fn,
    InvDenomFn inv_denom_fn)
{
    for (int pz = 0; pz < 10; ++pz)
        convert_fn(src + pz * width * width, ring + (pz % 13) * plane_floats);

    for (int zz = 0; zz < sites; ++zz) {
        for (int add = 10; add < 13; ++add) {
            const int pz = 3 * zz + add;
            convert_fn(src + pz * width * width, ring + (pz % 13) * plane_floats);
        }
        const float* planes[13];
        for (int j = 0; j < 13; ++j)
            planes[j] = ring + ((3 * zz + j) % 13) * plane_floats;

        zpass_fn(planes, k, zslice);
        yx_fn(zslice, k, zz, g, mags);
    }

    std::memcpy(mags_tmp, mags, count * sizeof(float));
    std::nth_element(mags_tmp, mags_tmp + count / 2, mags_tmp + count);
    out_floor = std::max(mags_tmp[count / 2], 1e-8f);
    inv_denom_fn(mags, out_floor, inv_denom);
}

// ------------------------- AVX2 unfused CPU kernels -------------------------
#if VCR_SHEET_HAS_AVX2
VCR_SHEET_AVX2_HELPER double hsum256_pd(__m256d v) {
    const __m128d lo = _mm256_castpd256_pd128(v);
    const __m128d hi = _mm256_extractf128_pd(v, 1);
    const __m128d s = _mm_add_pd(lo, hi);
    return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
}

VCR_SHEET_AVX2_ENTRY void eval_pass0_avx2(
    const float* VCR_SHEET_RESTRICT g0, const float* VCR_SHEET_RESTRICT g1, const float* VCR_SHEET_RESTRICT g2,
    const double* VCR_SHEET_RESTRICT wx, const double* VCR_SHEET_RESTRICT wy, const double* VCR_SHEET_RESTRICT wz,
    double* VCR_SHEET_RESTRICT sums)
{
    for (int iz = 0; iz < sites; ++iz) {
        const double w_z = wz[iz];
        for (int iy = 0; iy < sites; ++iy) {
            const double wyz = w_z * wy[iy];
            const int row = (iz * sites + iy) * sites;
            const float* gx_row = g0 + row;
            const float* gy_row = g1 + row;
            const float* gz_row = g2 + row;
            __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd(), s2 = _mm256_setzero_pd();
            __m256d s3 = _mm256_setzero_pd(), s4 = _mm256_setzero_pd(), s5 = _mm256_setzero_pd();
            __m256d s6 = _mm256_setzero_pd();
            for (int ix = 0; ix < 32; ix += 4) {
                const __m256d w = _mm256_loadu_pd(wx + ix);
                const __m256d gx = _mm256_cvtps_pd(_mm_loadu_ps(gx_row + ix));
                const __m256d gy = _mm256_cvtps_pd(_mm_loadu_ps(gy_row + ix));
                const __m256d gz = _mm256_cvtps_pd(_mm_loadu_ps(gz_row + ix));
                const __m256d wgx = _mm256_mul_pd(w, gx);
                const __m256d wgy = _mm256_mul_pd(w, gy);
                const __m256d wgz = _mm256_mul_pd(w, gz);
                s0 = _mm256_add_pd(s0, _mm256_mul_pd(wgx, gx));
                s1 = _mm256_add_pd(s1, _mm256_mul_pd(wgx, gy));
                s2 = _mm256_add_pd(s2, _mm256_mul_pd(wgx, gz));
                s3 = _mm256_add_pd(s3, _mm256_mul_pd(wgy, gy));
                s4 = _mm256_add_pd(s4, _mm256_mul_pd(wgy, gz));
                s5 = _mm256_add_pd(s5, _mm256_mul_pd(wgz, gz));
                s6 = _mm256_add_pd(s6, w);
            }
            const double w = wx[32];
            const double gx = double(gx_row[32]), gy = double(gy_row[32]), gz = double(gz_row[32]);
            const double wgx = w * gx, wgy = w * gy, wgz = w * gz;
            sums[0] += wyz * (hsum256_pd(s0) + wgx * gx);
            sums[1] += wyz * (hsum256_pd(s1) + wgx * gy);
            sums[2] += wyz * (hsum256_pd(s2) + wgx * gz);
            sums[3] += wyz * (hsum256_pd(s3) + wgy * gy);
            sums[4] += wyz * (hsum256_pd(s4) + wgy * gz);
            sums[5] += wyz * (hsum256_pd(s5) + wgz * gz);
            sums[6] += wyz * (hsum256_pd(s6) + w);
        }
    }
}

VCR_SHEET_AVX2_ENTRY void eval_refine_avx2(
    const float* VCR_SHEET_RESTRICT gf0, const float* VCR_SHEET_RESTRICT gf1, const float* VCR_SHEET_RESTRICT gf2,
    const double* VCR_SHEET_RESTRICT inv_denom, const double* VCR_SHEET_RESTRICT ex,
    const double* VCR_SHEET_RESTRICT wy, const double* VCR_SHEET_RESTRICT wz,
    const double* VCR_SHEET_RESTRICT qy, const double* VCR_SHEET_RESTRICT qz,
    const double* VCR_SHEET_RESTRICT qy_m16, const double* VCR_SHEET_RESTRICT qz_m16,
    const double* VCR_SHEET_RESTRICT ryz, double* VCR_SHEET_RESTRICT sums)
{
    for (int iz = 0; iz < sites; ++iz) {
        const double q_z = qz[iz], q0_z = qz_m16[iz], r = ryz[iz];
        double ryz_pow = wz[iz] * inv_pow16(r);
        for (int iy = 0; iy < sites; ++iy) {
            const double base_yz = ryz_pow * wy[iy];
            ryz_pow *= r;
            const double q = qy[iy] * q_z, q0 = qy_m16[iy] * q0_z;
            const double q2 = q * q, q3 = q2 * q, q4 = q2 * q2;
            const int row = (iz * sites + iy) * sites;
            const float* gx_row = gf0 + row;
            const float* gy_row = gf1 + row;
            const float* gz_row = gf2 + row;
            const double* invd_row = inv_denom + row;
            __m256d p = _mm256_set_pd(q0 * q3, q0 * q2, q0 * q, q0);
            const __m256d vq4 = _mm256_set1_pd(q4);
            __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd(), s2 = _mm256_setzero_pd();
            __m256d s3 = _mm256_setzero_pd(), s4 = _mm256_setzero_pd(), s5 = _mm256_setzero_pd();
            __m256d s6 = _mm256_setzero_pd();
            for (int ix = 0; ix < 32; ix += 4) {
                const __m256d w = _mm256_mul_pd(_mm256_mul_pd(_mm256_loadu_pd(ex + ix), p), _mm256_loadu_pd(invd_row + ix));
                p = _mm256_mul_pd(p, vq4);
                const __m256d gx = _mm256_cvtps_pd(_mm_loadu_ps(gx_row + ix));
                const __m256d gy = _mm256_cvtps_pd(_mm_loadu_ps(gy_row + ix));
                const __m256d gz = _mm256_cvtps_pd(_mm_loadu_ps(gz_row + ix));
                const __m256d wgx = _mm256_mul_pd(w, gx);
                const __m256d wgy = _mm256_mul_pd(w, gy);
                const __m256d wgz = _mm256_mul_pd(w, gz);
                s0 = _mm256_add_pd(s0, _mm256_mul_pd(wgx, gx));
                s1 = _mm256_add_pd(s1, _mm256_mul_pd(wgx, gy));
                s2 = _mm256_add_pd(s2, _mm256_mul_pd(wgx, gz));
                s3 = _mm256_add_pd(s3, _mm256_mul_pd(wgy, gy));
                s4 = _mm256_add_pd(s4, _mm256_mul_pd(wgy, gz));
                s5 = _mm256_add_pd(s5, _mm256_mul_pd(wgz, gz));
                s6 = _mm256_add_pd(s6, w);
            }
            const double w = (ex[32] * _mm256_cvtsd_f64(p)) * invd_row[32];
            const double gx = double(gx_row[32]), gy = double(gy_row[32]), gz = double(gz_row[32]);
            const double wgx = w * gx, wgy = w * gy, wgz = w * gz;
            sums[0] += base_yz * (hsum256_pd(s0) + wgx * gx);
            sums[1] += base_yz * (hsum256_pd(s1) + wgx * gy);
            sums[2] += base_yz * (hsum256_pd(s2) + wgx * gz);
            sums[3] += base_yz * (hsum256_pd(s3) + wgy * gy);
            sums[4] += base_yz * (hsum256_pd(s4) + wgy * gz);
            sums[5] += base_yz * (hsum256_pd(s5) + wgz * gz);
            sums[6] += base_yz * (hsum256_pd(s6) + w);
        }
    }
}

template<class T>
VCR_SHEET_AVX2_ENTRY void convert_plane_avx2(const T* VCR_SHEET_RESTRICT src, float* VCR_SHEET_RESTRICT dst) {
    constexpr float inv255 = 1.f / 255.f;
    const __m256 vinv = _mm256_set1_ps(inv255);
    for (int py = 0; py < width; ++py) {
        const T* VCR_SHEET_RESTRICT srow = src + py * width;
        float* VCR_SHEET_RESTRICT drow = dst + py * row_stride;
        int xx = 0;
        if constexpr (std::is_same_v<T, std::uint8_t>) {
            for (; xx < 104; xx += 8) {
                const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(srow + xx));
                _mm256_storeu_ps(drow + xx, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes)), vinv));
            }
        } else {
            for (; xx < 104; xx += 8)
                _mm256_storeu_ps(drow + xx, _mm256_mul_ps(_mm256_loadu_ps(srow + xx), vinv));
        }
        for (; xx < width; ++xx) drow[xx] = float(srow[xx]) * inv255;
        drow[109] = 0.f; drow[110] = 0.f; drow[111] = 0.f;
    }
}

VCR_SHEET_AVX2_HELPER void xpass_13_avx2(const float* VCR_SHEET_RESTRICT yrow, const float taps[13], bool skip_mid, float* VCR_SHEET_RESTRICT out) {
    alignas(32) float m0[40]{}, m1[40]{}, m2[40]{};
    deinterleave_row(yrow, 0, m0, m1, m2);
    const __m256 t0 = _mm256_set1_ps(taps[0]),  t1 = _mm256_set1_ps(taps[1]),  t2 = _mm256_set1_ps(taps[2]);
    const __m256 t3 = _mm256_set1_ps(taps[3]),  t4 = _mm256_set1_ps(taps[4]),  t5 = _mm256_set1_ps(taps[5]);
    const __m256 t6 = _mm256_set1_ps(taps[6]),  t7 = _mm256_set1_ps(taps[7]),  t8 = _mm256_set1_ps(taps[8]);
    const __m256 t9 = _mm256_set1_ps(taps[9]),  t10 = _mm256_set1_ps(taps[10]), t11 = _mm256_set1_ps(taps[11]);
    const __m256 t12 = _mm256_set1_ps(taps[12]);
    for (int x = 0; x < 32; x += 8) {
        __m256 v = _mm256_setzero_ps();
        v = _mm256_add_ps(v, _mm256_mul_ps(t0,  _mm256_loadu_ps(m0 + x)));
        v = _mm256_add_ps(v, _mm256_mul_ps(t1,  _mm256_loadu_ps(m1 + x)));
        v = _mm256_add_ps(v, _mm256_mul_ps(t2,  _mm256_loadu_ps(m2 + x)));
        v = _mm256_add_ps(v, _mm256_mul_ps(t3,  _mm256_loadu_ps(m0 + x + 1)));
        v = _mm256_add_ps(v, _mm256_mul_ps(t4,  _mm256_loadu_ps(m1 + x + 1)));
        v = _mm256_add_ps(v, _mm256_mul_ps(t5,  _mm256_loadu_ps(m2 + x + 1)));
        if (!skip_mid) v = _mm256_add_ps(v, _mm256_mul_ps(t6, _mm256_loadu_ps(m0 + x + 2)));
        v = _mm256_add_ps(v, _mm256_mul_ps(t7,  _mm256_loadu_ps(m1 + x + 2)));
        v = _mm256_add_ps(v, _mm256_mul_ps(t8,  _mm256_loadu_ps(m2 + x + 2)));
        v = _mm256_add_ps(v, _mm256_mul_ps(t9,  _mm256_loadu_ps(m0 + x + 3)));
        v = _mm256_add_ps(v, _mm256_mul_ps(t10, _mm256_loadu_ps(m1 + x + 3)));
        v = _mm256_add_ps(v, _mm256_mul_ps(t11, _mm256_loadu_ps(m2 + x + 3)));
        v = _mm256_add_ps(v, _mm256_mul_ps(t12, _mm256_loadu_ps(m0 + x + 4)));
        _mm256_storeu_ps(out + x, v);
    }
    float v = 0.f;
    v += taps[0]*m0[32]; v += taps[1]*m1[32]; v += taps[2]*m2[32];
    v += taps[3]*m0[33]; v += taps[4]*m1[33]; v += taps[5]*m2[33];
    if (!skip_mid) v += taps[6]*m0[34];
    v += taps[7]*m1[34]; v += taps[8]*m2[34];
    v += taps[9]*m0[35]; v += taps[10]*m1[35]; v += taps[11]*m2[35];
    v += taps[12]*m0[36];
    out[32] = v;
}

VCR_SHEET_AVX2_HELPER void xpass_7_avx2(const float* VCR_SHEET_RESTRICT yrow, const float taps[13], bool skip_mid, float* VCR_SHEET_RESTRICT out) {
    alignas(32) float m0[40]{}, m1[40]{}, m2[40]{};
    deinterleave_row(yrow, 1, m0, m1, m2);
    const __m256 t3 = _mm256_set1_ps(taps[3]), t4 = _mm256_set1_ps(taps[4]), t5 = _mm256_set1_ps(taps[5]);
    const __m256 t6 = _mm256_set1_ps(taps[6]), t7 = _mm256_set1_ps(taps[7]), t8 = _mm256_set1_ps(taps[8]);
    const __m256 t9 = _mm256_set1_ps(taps[9]);
    for (int x = 0; x < 32; x += 8) {
        __m256 v = _mm256_setzero_ps();
        v = _mm256_add_ps(v, _mm256_mul_ps(t3, _mm256_loadu_ps(m0 + x + 1)));
        v = _mm256_add_ps(v, _mm256_mul_ps(t4, _mm256_loadu_ps(m1 + x + 1)));
        v = _mm256_add_ps(v, _mm256_mul_ps(t5, _mm256_loadu_ps(m2 + x + 1)));
        if (!skip_mid) v = _mm256_add_ps(v, _mm256_mul_ps(t6, _mm256_loadu_ps(m0 + x + 2)));
        v = _mm256_add_ps(v, _mm256_mul_ps(t7, _mm256_loadu_ps(m1 + x + 2)));
        v = _mm256_add_ps(v, _mm256_mul_ps(t8, _mm256_loadu_ps(m2 + x + 2)));
        v = _mm256_add_ps(v, _mm256_mul_ps(t9, _mm256_loadu_ps(m0 + x + 3)));
        _mm256_storeu_ps(out + x, v);
    }
    float v = 0.f;
    v += taps[3]*m0[33]; v += taps[4]*m1[33]; v += taps[5]*m2[33];
    if (!skip_mid) v += taps[6]*m0[34];
    v += taps[7]*m1[34]; v += taps[8]*m2[34]; v += taps[9]*m0[35];
    out[32] = v;
}

VCR_SHEET_AVX2_ENTRY void zpass_slice_avx2(const float* const planes[13], const Kernels& k, float* VCR_SHEET_RESTRICT zslice) {
    float* z0 = zslice;
    float* z1 = z0 + plane_floats;
    float* z2 = z0 + 2 * plane_floats;
    float* z3 = z0 + 3 * plane_floats;
    for (int py = 0; py < width; ++py) {
        const int off = py * row_stride;
        float* r0 = z0 + off;
        float* r1 = z1 + off;
        if (py >= 3 && py <= 105) {
            float* r2 = z2 + off;
            float* r3 = z3 + off;
            for (int xx = 0; xx < row_stride; xx += 8) {
                __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                for (int j = 0; j < 3; ++j) {
                    const __m256 v = _mm256_loadu_ps(planes[j] + off + xx);
                    a0 = _mm256_add_ps(a0, _mm256_mul_ps(_mm256_set1_ps(k.taps[0][j]), v));
                    a1 = _mm256_add_ps(a1, _mm256_mul_ps(_mm256_set1_ps(k.taps[1][j]), v));
                }
                for (int j = 3; j < 6; ++j) {
                    const __m256 v = _mm256_loadu_ps(planes[j] + off + xx);
                    a0 = _mm256_add_ps(a0, _mm256_mul_ps(_mm256_set1_ps(k.taps[0][j]), v));
                    a1 = _mm256_add_ps(a1, _mm256_mul_ps(_mm256_set1_ps(k.taps[1][j]), v));
                    a2 = _mm256_add_ps(a2, _mm256_mul_ps(_mm256_set1_ps(k.taps[2][j]), v));
                    a3 = _mm256_add_ps(a3, _mm256_mul_ps(_mm256_set1_ps(k.taps[3][j]), v));
                }
                {
                    const __m256 v = _mm256_loadu_ps(planes[6] + off + xx);
                    a0 = _mm256_add_ps(a0, _mm256_mul_ps(_mm256_set1_ps(k.taps[0][6]), v));
                    a2 = _mm256_add_ps(a2, _mm256_mul_ps(_mm256_set1_ps(k.taps[2][6]), v));
                }
                for (int j = 7; j < 10; ++j) {
                    const __m256 v = _mm256_loadu_ps(planes[j] + off + xx);
                    a0 = _mm256_add_ps(a0, _mm256_mul_ps(_mm256_set1_ps(k.taps[0][j]), v));
                    a1 = _mm256_add_ps(a1, _mm256_mul_ps(_mm256_set1_ps(k.taps[1][j]), v));
                    a2 = _mm256_add_ps(a2, _mm256_mul_ps(_mm256_set1_ps(k.taps[2][j]), v));
                    a3 = _mm256_add_ps(a3, _mm256_mul_ps(_mm256_set1_ps(k.taps[3][j]), v));
                }
                for (int j = 10; j < 13; ++j) {
                    const __m256 v = _mm256_loadu_ps(planes[j] + off + xx);
                    a0 = _mm256_add_ps(a0, _mm256_mul_ps(_mm256_set1_ps(k.taps[0][j]), v));
                    a1 = _mm256_add_ps(a1, _mm256_mul_ps(_mm256_set1_ps(k.taps[1][j]), v));
                }
                _mm256_storeu_ps(r0 + xx, a0); _mm256_storeu_ps(r1 + xx, a1);
                _mm256_storeu_ps(r2 + xx, a2); _mm256_storeu_ps(r3 + xx, a3);
            }
        } else {
            for (int xx = 0; xx < row_stride; xx += 8) {
                __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                for (int j = 0; j < 6; ++j) {
                    const __m256 v = _mm256_loadu_ps(planes[j] + off + xx);
                    a0 = _mm256_add_ps(a0, _mm256_mul_ps(_mm256_set1_ps(k.taps[0][j]), v));
                    a1 = _mm256_add_ps(a1, _mm256_mul_ps(_mm256_set1_ps(k.taps[1][j]), v));
                }
                a0 = _mm256_add_ps(a0, _mm256_mul_ps(_mm256_set1_ps(k.taps[0][6]), _mm256_loadu_ps(planes[6] + off + xx)));
                for (int j = 7; j < 13; ++j) {
                    const __m256 v = _mm256_loadu_ps(planes[j] + off + xx);
                    a0 = _mm256_add_ps(a0, _mm256_mul_ps(_mm256_set1_ps(k.taps[0][j]), v));
                    a1 = _mm256_add_ps(a1, _mm256_mul_ps(_mm256_set1_ps(k.taps[1][j]), v));
                }
                _mm256_storeu_ps(r0 + xx, a0); _mm256_storeu_ps(r1 + xx, a1);
            }
        }
    }
}

VCR_SHEET_AVX2_ENTRY void yx_slice_avx2(const float* VCR_SHEET_RESTRICT zslice, const Kernels& k, int zz,
                                        float* VCR_SHEET_RESTRICT g, float* VCR_SHEET_RESTRICT mags)
{
    const float* z0 = zslice;
    const float* z1 = z0 + plane_floats;
    const float* z2 = z0 + 2 * plane_floats;
    const float* z3 = z0 + 3 * plane_floats;
    alignas(32) float yrow[6][row_stride];
    for (int yy = 0; yy < sites; ++yy) {
        const int zrow_off = (3 * yy) * row_stride;
        const float* z0_b = z0 + zrow_off;
        const float* z1_b = z1 + zrow_off;
        const float* z2_b = z2 + zrow_off;
        const float* z3_b = z3 + zrow_off;
        for (int xx = 0; xx < row_stride; xx += 8) {
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps();
            for (int j = 0; j < 6; ++j) {
                const __m256 v0 = _mm256_loadu_ps(z0_b + j * row_stride + xx);
                const __m256 v1 = _mm256_loadu_ps(z1_b + j * row_stride + xx);
                const __m256 ws = _mm256_set1_ps(k.taps[0][j]);
                a0 = _mm256_add_ps(a0, _mm256_mul_ps(ws, v0));
                a1 = _mm256_add_ps(a1, _mm256_mul_ps(_mm256_set1_ps(k.taps[1][j]), v0));
                a2 = _mm256_add_ps(a2, _mm256_mul_ps(ws, v1));
            }
            {
                const __m256 ws = _mm256_set1_ps(k.taps[0][6]);
                a0 = _mm256_add_ps(a0, _mm256_mul_ps(ws, _mm256_loadu_ps(z0_b + 6 * row_stride + xx)));
                a2 = _mm256_add_ps(a2, _mm256_mul_ps(ws, _mm256_loadu_ps(z1_b + 6 * row_stride + xx)));
            }
            for (int j = 7; j < 13; ++j) {
                const __m256 v0 = _mm256_loadu_ps(z0_b + j * row_stride + xx);
                const __m256 v1 = _mm256_loadu_ps(z1_b + j * row_stride + xx);
                const __m256 ws = _mm256_set1_ps(k.taps[0][j]);
                a0 = _mm256_add_ps(a0, _mm256_mul_ps(ws, v0));
                a1 = _mm256_add_ps(a1, _mm256_mul_ps(_mm256_set1_ps(k.taps[1][j]), v0));
                a2 = _mm256_add_ps(a2, _mm256_mul_ps(ws, v1));
            }
            _mm256_storeu_ps(yrow[0] + xx, a0); _mm256_storeu_ps(yrow[1] + xx, a1); _mm256_storeu_ps(yrow[2] + xx, a2);

            __m256 a3 = _mm256_setzero_ps(), a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
            for (int j = 3; j < 6; ++j) {
                const __m256 v2 = _mm256_loadu_ps(z2_b + j * row_stride + xx);
                const __m256 v3 = _mm256_loadu_ps(z3_b + j * row_stride + xx);
                const __m256 ws = _mm256_set1_ps(k.taps[2][j]);
                a3 = _mm256_add_ps(a3, _mm256_mul_ps(ws, v2));
                a4 = _mm256_add_ps(a4, _mm256_mul_ps(_mm256_set1_ps(k.taps[3][j]), v2));
                a5 = _mm256_add_ps(a5, _mm256_mul_ps(ws, v3));
            }
            {
                const __m256 ws = _mm256_set1_ps(k.taps[2][6]);
                a3 = _mm256_add_ps(a3, _mm256_mul_ps(ws, _mm256_loadu_ps(z2_b + 6 * row_stride + xx)));
                a5 = _mm256_add_ps(a5, _mm256_mul_ps(ws, _mm256_loadu_ps(z3_b + 6 * row_stride + xx)));
            }
            for (int j = 7; j < 10; ++j) {
                const __m256 v2 = _mm256_loadu_ps(z2_b + j * row_stride + xx);
                const __m256 v3 = _mm256_loadu_ps(z3_b + j * row_stride + xx);
                const __m256 ws = _mm256_set1_ps(k.taps[2][j]);
                a3 = _mm256_add_ps(a3, _mm256_mul_ps(ws, v2));
                a4 = _mm256_add_ps(a4, _mm256_mul_ps(_mm256_set1_ps(k.taps[3][j]), v2));
                a5 = _mm256_add_ps(a5, _mm256_mul_ps(ws, v3));
            }
            _mm256_storeu_ps(yrow[3] + xx, a3); _mm256_storeu_ps(yrow[4] + xx, a4); _mm256_storeu_ps(yrow[5] + xx, a5);
        }

        const int row_base = (zz * sites + yy) * sites;
        xpass_13_avx2(yrow[0], k.taps[1], true,  g + 0 * count + row_base);
        xpass_13_avx2(yrow[1], k.taps[0], false, g + 1 * count + row_base);
        xpass_13_avx2(yrow[2], k.taps[0], false, g + 2 * count + row_base);
        float* g3 = g + 3 * count + row_base;
        float* g4 = g + 4 * count + row_base;
        float* g5 = g + 5 * count + row_base;
        xpass_7_avx2(yrow[3], k.taps[3], true,  g3);
        xpass_7_avx2(yrow[4], k.taps[2], false, g4);
        xpass_7_avx2(yrow[5], k.taps[2], false, g5);

        float* mrow = mags + row_base;
        for (int x = 0; x < 32; x += 4) {
            const __m256d vx = _mm256_cvtps_pd(_mm_loadu_ps(g3 + x));
            const __m256d vy = _mm256_cvtps_pd(_mm_loadu_ps(g4 + x));
            const __m256d vz = _mm256_cvtps_pd(_mm_loadu_ps(g5 + x));
            const __m256d m2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vx, vx), _mm256_mul_pd(vy, vy)),
                                             _mm256_mul_pd(vz, vz));
            _mm_storeu_ps(mrow + x, _mm256_cvtpd_ps(_mm256_sqrt_pd(m2)));
        }
        mrow[32] = magnitude(g3[32], g4[32], g5[32]);
    }
}

VCR_SHEET_AVX2_ENTRY void fill_inv_denom_avx2(const float* VCR_SHEET_RESTRICT mags, float fl, double* VCR_SHEET_RESTRICT inv_denom) {
    const __m256d vfl = _mm256_set1_pd(double(fl));
    const __m256d vone = _mm256_set1_pd(1.0);
    int i = 0;
    for (; i + 4 <= count; i += 4)
        _mm256_storeu_pd(inv_denom + i, _mm256_div_pd(vone, _mm256_max_pd(_mm256_cvtps_pd(_mm_loadu_ps(mags + i)), vfl)));
    for (; i < count; ++i)
        inv_denom[i] = 1.0 / double(mags[i] > fl ? mags[i] : fl);
}
#endif // VCR_SHEET_HAS_AVX2

// ---------- Portable 4-lane evaluation (used on SSE2, arm64/NEON, and scalar) ----------
#if !VCR_SHEET_AVX2_STATIC
inline void eval_pass0_portable(
    const float* VCR_SHEET_RESTRICT g0, const float* VCR_SHEET_RESTRICT g1, const float* VCR_SHEET_RESTRICT g2,
    const double* VCR_SHEET_RESTRICT wx, const double* VCR_SHEET_RESTRICT wy, const double* VCR_SHEET_RESTRICT wz,
    double* VCR_SHEET_RESTRICT sums)
{
    for (int iz = 0; iz < sites; ++iz) {
        const double w_z = wz[iz];
        for (int iy = 0; iy < sites; ++iy) {
            const double wyz = w_z * wy[iy];
            const int row = (iz * sites + iy) * sites;
            const float* gx_row = g0 + row;
            const float* gy_row = g1 + row;
            const float* gz_row = g2 + row;
            double s0[4]{}, s1[4]{}, s2[4]{}, s3[4]{}, s4[4]{}, s5[4]{}, s6[4]{};
            for (int ix = 0; ix < 32; ix += 4) {
                for (int lane = 0; lane < 4; ++lane) {
                    const double w = wx[ix + lane];
                    const double gx = double(gx_row[ix + lane]), gy = double(gy_row[ix + lane]), gz = double(gz_row[ix + lane]);
                    const double wgx = w * gx, wgy = w * gy, wgz = w * gz;
                    s0[lane] += wgx * gx; s1[lane] += wgx * gy; s2[lane] += wgx * gz;
                    s3[lane] += wgy * gy; s4[lane] += wgy * gz; s5[lane] += wgz * gz;
                    s6[lane] += w;
                }
            }
            const double w = wx[32];
            const double gx = double(gx_row[32]), gy = double(gy_row[32]), gz = double(gz_row[32]);
            const double wgx = w * gx, wgy = w * gy, wgz = w * gz;
            sums[0] += wyz * (((s0[0] + s0[2]) + (s0[1] + s0[3])) + wgx * gx);
            sums[1] += wyz * (((s1[0] + s1[2]) + (s1[1] + s1[3])) + wgx * gy);
            sums[2] += wyz * (((s2[0] + s2[2]) + (s2[1] + s2[3])) + wgx * gz);
            sums[3] += wyz * (((s3[0] + s3[2]) + (s3[1] + s3[3])) + wgy * gy);
            sums[4] += wyz * (((s4[0] + s4[2]) + (s4[1] + s4[3])) + wgy * gz);
            sums[5] += wyz * (((s5[0] + s5[2]) + (s5[1] + s5[3])) + wgz * gz);
            sums[6] += wyz * (((s6[0] + s6[2]) + (s6[1] + s6[3])) + w);
        }
    }
}

inline void eval_refine_portable(
    const float* VCR_SHEET_RESTRICT gf0, const float* VCR_SHEET_RESTRICT gf1, const float* VCR_SHEET_RESTRICT gf2,
    const double* VCR_SHEET_RESTRICT inv_denom, const double* VCR_SHEET_RESTRICT ex,
    const double* VCR_SHEET_RESTRICT wy, const double* VCR_SHEET_RESTRICT wz,
    const double* VCR_SHEET_RESTRICT qy, const double* VCR_SHEET_RESTRICT qz,
    const double* VCR_SHEET_RESTRICT qy_m16, const double* VCR_SHEET_RESTRICT qz_m16,
    const double* VCR_SHEET_RESTRICT ryz, double* VCR_SHEET_RESTRICT sums)
{
    for (int iz = 0; iz < sites; ++iz) {
        const double q_z = qz[iz], q0_z = qz_m16[iz], r = ryz[iz];
        double ryz_pow = wz[iz] * inv_pow16(r);
        for (int iy = 0; iy < sites; ++iy) {
            const double base_yz = ryz_pow * wy[iy];
            ryz_pow *= r;
            const double q = qy[iy] * q_z, q0 = qy_m16[iy] * q0_z;
            const double q2 = q * q, q3 = q2 * q, q4 = q2 * q2;
            const int row = (iz * sites + iy) * sites;
            const float* gx_row = gf0 + row;
            const float* gy_row = gf1 + row;
            const float* gz_row = gf2 + row;
            const double* invd_row = inv_denom + row;
            double p[4] = {q0, q0 * q, q0 * q2, q0 * q3};
            double s0[4]{}, s1[4]{}, s2[4]{}, s3[4]{}, s4[4]{}, s5[4]{}, s6[4]{};
            for (int ix = 0; ix < 32; ix += 4) {
                for (int lane = 0; lane < 4; ++lane) {
                    const double w = (ex[ix + lane] * p[lane]) * invd_row[ix + lane];
                    p[lane] *= q4;
                    const double gx = double(gx_row[ix + lane]), gy = double(gy_row[ix + lane]), gz = double(gz_row[ix + lane]);
                    const double wgx = w * gx, wgy = w * gy, wgz = w * gz;
                    s0[lane] += wgx * gx; s1[lane] += wgx * gy; s2[lane] += wgx * gz;
                    s3[lane] += wgy * gy; s4[lane] += wgy * gz; s5[lane] += wgz * gz;
                    s6[lane] += w;
                }
            }
            const double w = (ex[32] * p[0]) * invd_row[32];
            const double gx = double(gx_row[32]), gy = double(gy_row[32]), gz = double(gz_row[32]);
            const double wgx = w * gx, wgy = w * gy, wgz = w * gz;
            sums[0] += base_yz * (((s0[0] + s0[2]) + (s0[1] + s0[3])) + wgx * gx);
            sums[1] += base_yz * (((s1[0] + s1[2]) + (s1[1] + s1[3])) + wgx * gy);
            sums[2] += base_yz * (((s2[0] + s2[2]) + (s2[1] + s2[3])) + wgx * gz);
            sums[3] += base_yz * (((s3[0] + s3[2]) + (s3[1] + s3[3])) + wgy * gy);
            sums[4] += base_yz * (((s4[0] + s4[2]) + (s4[1] + s4[3])) + wgy * gz);
            sums[5] += base_yz * (((s5[0] + s5[2]) + (s5[1] + s5[3])) + wgz * gz);
            sums[6] += base_yz * (((s6[0] + s6[2]) + (s6[1] + s6[3])) + w);
        }
    }
}
#endif // !VCR_SHEET_AVX2_STATIC

// ------------------------- SSE2 unfused filter kernels -------------------------
#if VCR_SHEET_HAS_SSE2 && !VCR_SHEET_AVX2_STATIC
template<class T>
inline void convert_plane_sse2(const T* VCR_SHEET_RESTRICT src, float* VCR_SHEET_RESTRICT dst) {
    constexpr float inv255 = 1.f / 255.f;
    const __m128 vinv = _mm_set1_ps(inv255);
    for (int py = 0; py < width; ++py) {
        const T* VCR_SHEET_RESTRICT srow = src + py * width;
        float* VCR_SHEET_RESTRICT drow = dst + py * row_stride;
        int xx = 0;
        if constexpr (std::is_same_v<T, std::uint8_t>) {
            const __m128i zero = _mm_setzero_si128();
            for (; xx < 104; xx += 8) {
                const __m128i words = _mm_unpacklo_epi8(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(srow + xx)), zero);
                _mm_storeu_ps(drow + xx,     _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpacklo_epi16(words, zero)), vinv));
                _mm_storeu_ps(drow + xx + 4, _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpackhi_epi16(words, zero)), vinv));
            }
        } else {
            for (; xx < 104; xx += 4)
                _mm_storeu_ps(drow + xx, _mm_mul_ps(_mm_loadu_ps(srow + xx), vinv));
        }
        for (; xx < width; ++xx) drow[xx] = float(srow[xx]) * inv255;
        drow[109] = 0.f; drow[110] = 0.f; drow[111] = 0.f;
    }
}

inline void xpass_13_sse2(const float* VCR_SHEET_RESTRICT yrow, const float taps[13], bool skip_mid, float* VCR_SHEET_RESTRICT out) {
    alignas(16) float m0[40]{}, m1[40]{}, m2[40]{};
    deinterleave_row(yrow, 0, m0, m1, m2);
    const __m128 t0 = _mm_set1_ps(taps[0]),  t1 = _mm_set1_ps(taps[1]),  t2 = _mm_set1_ps(taps[2]);
    const __m128 t3 = _mm_set1_ps(taps[3]),  t4 = _mm_set1_ps(taps[4]),  t5 = _mm_set1_ps(taps[5]);
    const __m128 t6 = _mm_set1_ps(taps[6]),  t7 = _mm_set1_ps(taps[7]),  t8 = _mm_set1_ps(taps[8]);
    const __m128 t9 = _mm_set1_ps(taps[9]),  t10 = _mm_set1_ps(taps[10]), t11 = _mm_set1_ps(taps[11]);
    const __m128 t12 = _mm_set1_ps(taps[12]);
    for (int x = 0; x < 32; x += 4) {
        __m128 v = _mm_setzero_ps();
        v = _mm_add_ps(v, _mm_mul_ps(t0,  _mm_loadu_ps(m0 + x)));
        v = _mm_add_ps(v, _mm_mul_ps(t1,  _mm_loadu_ps(m1 + x)));
        v = _mm_add_ps(v, _mm_mul_ps(t2,  _mm_loadu_ps(m2 + x)));
        v = _mm_add_ps(v, _mm_mul_ps(t3,  _mm_loadu_ps(m0 + x + 1)));
        v = _mm_add_ps(v, _mm_mul_ps(t4,  _mm_loadu_ps(m1 + x + 1)));
        v = _mm_add_ps(v, _mm_mul_ps(t5,  _mm_loadu_ps(m2 + x + 1)));
        if (!skip_mid) v = _mm_add_ps(v, _mm_mul_ps(t6, _mm_loadu_ps(m0 + x + 2)));
        v = _mm_add_ps(v, _mm_mul_ps(t7,  _mm_loadu_ps(m1 + x + 2)));
        v = _mm_add_ps(v, _mm_mul_ps(t8,  _mm_loadu_ps(m2 + x + 2)));
        v = _mm_add_ps(v, _mm_mul_ps(t9,  _mm_loadu_ps(m0 + x + 3)));
        v = _mm_add_ps(v, _mm_mul_ps(t10, _mm_loadu_ps(m1 + x + 3)));
        v = _mm_add_ps(v, _mm_mul_ps(t11, _mm_loadu_ps(m2 + x + 3)));
        v = _mm_add_ps(v, _mm_mul_ps(t12, _mm_loadu_ps(m0 + x + 4)));
        _mm_storeu_ps(out + x, v);
    }
    float v = 0.f;
    v += taps[0]*m0[32]; v += taps[1]*m1[32]; v += taps[2]*m2[32];
    v += taps[3]*m0[33]; v += taps[4]*m1[33]; v += taps[5]*m2[33];
    if (!skip_mid) v += taps[6]*m0[34];
    v += taps[7]*m1[34]; v += taps[8]*m2[34];
    v += taps[9]*m0[35]; v += taps[10]*m1[35]; v += taps[11]*m2[35];
    v += taps[12]*m0[36];
    out[32] = v;
}

inline void xpass_7_sse2(const float* VCR_SHEET_RESTRICT yrow, const float taps[13], bool skip_mid, float* VCR_SHEET_RESTRICT out) {
    alignas(16) float m0[40]{}, m1[40]{}, m2[40]{};
    deinterleave_row(yrow, 1, m0, m1, m2);
    const __m128 t3 = _mm_set1_ps(taps[3]), t4 = _mm_set1_ps(taps[4]), t5 = _mm_set1_ps(taps[5]);
    const __m128 t6 = _mm_set1_ps(taps[6]), t7 = _mm_set1_ps(taps[7]), t8 = _mm_set1_ps(taps[8]);
    const __m128 t9 = _mm_set1_ps(taps[9]);
    for (int x = 0; x < 32; x += 4) {
        __m128 v = _mm_setzero_ps();
        v = _mm_add_ps(v, _mm_mul_ps(t3, _mm_loadu_ps(m0 + x + 1)));
        v = _mm_add_ps(v, _mm_mul_ps(t4, _mm_loadu_ps(m1 + x + 1)));
        v = _mm_add_ps(v, _mm_mul_ps(t5, _mm_loadu_ps(m2 + x + 1)));
        if (!skip_mid) v = _mm_add_ps(v, _mm_mul_ps(t6, _mm_loadu_ps(m0 + x + 2)));
        v = _mm_add_ps(v, _mm_mul_ps(t7, _mm_loadu_ps(m1 + x + 2)));
        v = _mm_add_ps(v, _mm_mul_ps(t8, _mm_loadu_ps(m2 + x + 2)));
        v = _mm_add_ps(v, _mm_mul_ps(t9, _mm_loadu_ps(m0 + x + 3)));
        _mm_storeu_ps(out + x, v);
    }
    float v = 0.f;
    v += taps[3]*m0[33]; v += taps[4]*m1[33]; v += taps[5]*m2[33];
    if (!skip_mid) v += taps[6]*m0[34];
    v += taps[7]*m1[34]; v += taps[8]*m2[34]; v += taps[9]*m0[35];
    out[32] = v;
}

inline void zpass_slice_sse2(const float* const planes[13], const Kernels& k, float* VCR_SHEET_RESTRICT zslice) {
    float* z0 = zslice;
    float* z1 = z0 + plane_floats;
    float* z2 = z0 + 2 * plane_floats;
    float* z3 = z0 + 3 * plane_floats;
    for (int py = 0; py < width; ++py) {
        const int off = py * row_stride;
        float* r0 = z0 + off;
        float* r1 = z1 + off;
        if (py >= 3 && py <= 105) {
            float* r2 = z2 + off;
            float* r3 = z3 + off;
            for (int xx = 0; xx < row_stride; xx += 4) {
                __m128 a0 = _mm_setzero_ps(), a1 = _mm_setzero_ps();
                __m128 a2 = _mm_setzero_ps(), a3 = _mm_setzero_ps();
                for (int j = 0; j < 3; ++j) {
                    const __m128 v = _mm_loadu_ps(planes[j] + off + xx);
                    a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_set1_ps(k.taps[0][j]), v));
                    a1 = _mm_add_ps(a1, _mm_mul_ps(_mm_set1_ps(k.taps[1][j]), v));
                }
                for (int j = 3; j < 6; ++j) {
                    const __m128 v = _mm_loadu_ps(planes[j] + off + xx);
                    a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_set1_ps(k.taps[0][j]), v));
                    a1 = _mm_add_ps(a1, _mm_mul_ps(_mm_set1_ps(k.taps[1][j]), v));
                    a2 = _mm_add_ps(a2, _mm_mul_ps(_mm_set1_ps(k.taps[2][j]), v));
                    a3 = _mm_add_ps(a3, _mm_mul_ps(_mm_set1_ps(k.taps[3][j]), v));
                }
                {
                    const __m128 v = _mm_loadu_ps(planes[6] + off + xx);
                    a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_set1_ps(k.taps[0][6]), v));
                    a2 = _mm_add_ps(a2, _mm_mul_ps(_mm_set1_ps(k.taps[2][6]), v));
                }
                for (int j = 7; j < 10; ++j) {
                    const __m128 v = _mm_loadu_ps(planes[j] + off + xx);
                    a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_set1_ps(k.taps[0][j]), v));
                    a1 = _mm_add_ps(a1, _mm_mul_ps(_mm_set1_ps(k.taps[1][j]), v));
                    a2 = _mm_add_ps(a2, _mm_mul_ps(_mm_set1_ps(k.taps[2][j]), v));
                    a3 = _mm_add_ps(a3, _mm_mul_ps(_mm_set1_ps(k.taps[3][j]), v));
                }
                for (int j = 10; j < 13; ++j) {
                    const __m128 v = _mm_loadu_ps(planes[j] + off + xx);
                    a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_set1_ps(k.taps[0][j]), v));
                    a1 = _mm_add_ps(a1, _mm_mul_ps(_mm_set1_ps(k.taps[1][j]), v));
                }
                _mm_storeu_ps(r0 + xx, a0); _mm_storeu_ps(r1 + xx, a1);
                _mm_storeu_ps(r2 + xx, a2); _mm_storeu_ps(r3 + xx, a3);
            }
        } else {
            for (int xx = 0; xx < row_stride; xx += 4) {
                __m128 a0 = _mm_setzero_ps(), a1 = _mm_setzero_ps();
                for (int j = 0; j < 6; ++j) {
                    const __m128 v = _mm_loadu_ps(planes[j] + off + xx);
                    a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_set1_ps(k.taps[0][j]), v));
                    a1 = _mm_add_ps(a1, _mm_mul_ps(_mm_set1_ps(k.taps[1][j]), v));
                }
                a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_set1_ps(k.taps[0][6]), _mm_loadu_ps(planes[6] + off + xx)));
                for (int j = 7; j < 13; ++j) {
                    const __m128 v = _mm_loadu_ps(planes[j] + off + xx);
                    a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_set1_ps(k.taps[0][j]), v));
                    a1 = _mm_add_ps(a1, _mm_mul_ps(_mm_set1_ps(k.taps[1][j]), v));
                }
                _mm_storeu_ps(r0 + xx, a0); _mm_storeu_ps(r1 + xx, a1);
            }
        }
    }
}

inline void yx_slice_sse2(const float* VCR_SHEET_RESTRICT zslice, const Kernels& k, int zz,
                          float* VCR_SHEET_RESTRICT g, float* VCR_SHEET_RESTRICT mags)
{
    const float* z0 = zslice;
    const float* z1 = z0 + plane_floats;
    const float* z2 = z0 + 2 * plane_floats;
    const float* z3 = z0 + 3 * plane_floats;
    alignas(16) float yrow[6][row_stride];
    for (int yy = 0; yy < sites; ++yy) {
        const int zrow_off = (3 * yy) * row_stride;
        const float* z0_b = z0 + zrow_off;
        const float* z1_b = z1 + zrow_off;
        const float* z2_b = z2 + zrow_off;
        const float* z3_b = z3 + zrow_off;
        for (int xx = 0; xx < row_stride; xx += 4) {
            __m128 a0 = _mm_setzero_ps(), a1 = _mm_setzero_ps(), a2 = _mm_setzero_ps();
            for (int j = 0; j < 6; ++j) {
                const __m128 v0 = _mm_loadu_ps(z0_b + j * row_stride + xx);
                const __m128 v1 = _mm_loadu_ps(z1_b + j * row_stride + xx);
                const __m128 ws = _mm_set1_ps(k.taps[0][j]);
                a0 = _mm_add_ps(a0, _mm_mul_ps(ws, v0));
                a1 = _mm_add_ps(a1, _mm_mul_ps(_mm_set1_ps(k.taps[1][j]), v0));
                a2 = _mm_add_ps(a2, _mm_mul_ps(ws, v1));
            }
            {
                const __m128 ws = _mm_set1_ps(k.taps[0][6]);
                a0 = _mm_add_ps(a0, _mm_mul_ps(ws, _mm_loadu_ps(z0_b + 6 * row_stride + xx)));
                a2 = _mm_add_ps(a2, _mm_mul_ps(ws, _mm_loadu_ps(z1_b + 6 * row_stride + xx)));
            }
            for (int j = 7; j < 13; ++j) {
                const __m128 v0 = _mm_loadu_ps(z0_b + j * row_stride + xx);
                const __m128 v1 = _mm_loadu_ps(z1_b + j * row_stride + xx);
                const __m128 ws = _mm_set1_ps(k.taps[0][j]);
                a0 = _mm_add_ps(a0, _mm_mul_ps(ws, v0));
                a1 = _mm_add_ps(a1, _mm_mul_ps(_mm_set1_ps(k.taps[1][j]), v0));
                a2 = _mm_add_ps(a2, _mm_mul_ps(ws, v1));
            }
            _mm_storeu_ps(yrow[0] + xx, a0); _mm_storeu_ps(yrow[1] + xx, a1); _mm_storeu_ps(yrow[2] + xx, a2);

            __m128 a3 = _mm_setzero_ps(), a4 = _mm_setzero_ps(), a5 = _mm_setzero_ps();
            for (int j = 3; j < 6; ++j) {
                const __m128 v2 = _mm_loadu_ps(z2_b + j * row_stride + xx);
                const __m128 v3 = _mm_loadu_ps(z3_b + j * row_stride + xx);
                const __m128 ws = _mm_set1_ps(k.taps[2][j]);
                a3 = _mm_add_ps(a3, _mm_mul_ps(ws, v2));
                a4 = _mm_add_ps(a4, _mm_mul_ps(_mm_set1_ps(k.taps[3][j]), v2));
                a5 = _mm_add_ps(a5, _mm_mul_ps(ws, v3));
            }
            {
                const __m128 ws = _mm_set1_ps(k.taps[2][6]);
                a3 = _mm_add_ps(a3, _mm_mul_ps(ws, _mm_loadu_ps(z2_b + 6 * row_stride + xx)));
                a5 = _mm_add_ps(a5, _mm_mul_ps(ws, _mm_loadu_ps(z3_b + 6 * row_stride + xx)));
            }
            for (int j = 7; j < 10; ++j) {
                const __m128 v2 = _mm_loadu_ps(z2_b + j * row_stride + xx);
                const __m128 v3 = _mm_loadu_ps(z3_b + j * row_stride + xx);
                const __m128 ws = _mm_set1_ps(k.taps[2][j]);
                a3 = _mm_add_ps(a3, _mm_mul_ps(ws, v2));
                a4 = _mm_add_ps(a4, _mm_mul_ps(_mm_set1_ps(k.taps[3][j]), v2));
                a5 = _mm_add_ps(a5, _mm_mul_ps(ws, v3));
            }
            _mm_storeu_ps(yrow[3] + xx, a3); _mm_storeu_ps(yrow[4] + xx, a4); _mm_storeu_ps(yrow[5] + xx, a5);
        }

        const int row_base = (zz * sites + yy) * sites;
        xpass_13_sse2(yrow[0], k.taps[1], true,  g + 0 * count + row_base);
        xpass_13_sse2(yrow[1], k.taps[0], false, g + 1 * count + row_base);
        xpass_13_sse2(yrow[2], k.taps[0], false, g + 2 * count + row_base);
        float* g3 = g + 3 * count + row_base;
        float* g4 = g + 4 * count + row_base;
        float* g5 = g + 5 * count + row_base;
        xpass_7_sse2(yrow[3], k.taps[3], true,  g3);
        xpass_7_sse2(yrow[4], k.taps[2], false, g4);
        xpass_7_sse2(yrow[5], k.taps[2], false, g5);

        float* mrow = mags + row_base;
        for (int x = 0; x < 32; x += 2) {
            const __m128d vx = _mm_cvtps_pd(_mm_castsi128_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(g3 + x))));
            const __m128d vy = _mm_cvtps_pd(_mm_castsi128_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(g4 + x))));
            const __m128d vz = _mm_cvtps_pd(_mm_castsi128_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(g5 + x))));
            const __m128d m2 = _mm_add_pd(_mm_add_pd(_mm_mul_pd(vx, vx), _mm_mul_pd(vy, vy)), _mm_mul_pd(vz, vz));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(mrow + x), _mm_castps_si128(_mm_cvtpd_ps(_mm_sqrt_pd(m2))));
        }
        mrow[32] = magnitude(g3[32], g4[32], g5[32]);
    }
}

inline void fill_inv_denom_sse2(const float* VCR_SHEET_RESTRICT mags, float fl, double* VCR_SHEET_RESTRICT inv_denom) {
    const __m128d vfl = _mm_set1_pd(double(fl));
    const __m128d vone = _mm_set1_pd(1.0);
    int i = 0;
    for (; i + 2 <= count; i += 2) {
        const __m128d vm = _mm_cvtps_pd(_mm_castsi128_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(mags + i))));
        _mm_storeu_pd(inv_denom + i, _mm_div_pd(vone, _mm_max_pd(vm, vfl)));
    }
    for (; i < count; ++i)
        inv_denom[i] = 1.0 / double(mags[i] > fl ? mags[i] : fl);
}
#endif // VCR_SHEET_HAS_SSE2 && !VCR_SHEET_AVX2_STATIC

// ------------------- Portable C++20 filter kernels (arm64, etc.) ------------------
#if !VCR_SHEET_AVX2_STATIC && !VCR_SHEET_HAS_SSE2
template<class T>
inline void convert_plane_scalar(const T* VCR_SHEET_RESTRICT src, float* VCR_SHEET_RESTRICT dst) {
    constexpr float inv255 = 1.f / 255.f;
    for (int py = 0; py < width; ++py) {
        const T* VCR_SHEET_RESTRICT srow = src + py * width;
        float* VCR_SHEET_RESTRICT drow = dst + py * row_stride;
        for (int xx = 0; xx < 104; xx += 8)
            for (int l = 0; l < 8; ++l) drow[xx + l] = float(srow[xx + l]) * inv255;
        for (int xx = 104; xx < width; ++xx) drow[xx] = float(srow[xx]) * inv255;
        drow[109] = 0.f; drow[110] = 0.f; drow[111] = 0.f;
    }
}

inline void xpass_13_scalar(const float* VCR_SHEET_RESTRICT yrow, const float taps[13], bool skip_mid, float* VCR_SHEET_RESTRICT out) {
    float m0[40]{}, m1[40]{}, m2[40]{};
    deinterleave_row(yrow, 0, m0, m1, m2);
    for (int x = 0; x < 32; x += 8) {
        float v[8]{};
        for (int l = 0; l < 8; ++l) v[l] += taps[0]*m0[x+l];
        for (int l = 0; l < 8; ++l) v[l] += taps[1]*m1[x+l];
        for (int l = 0; l < 8; ++l) v[l] += taps[2]*m2[x+l];
        for (int l = 0; l < 8; ++l) v[l] += taps[3]*m0[x+1+l];
        for (int l = 0; l < 8; ++l) v[l] += taps[4]*m1[x+1+l];
        for (int l = 0; l < 8; ++l) v[l] += taps[5]*m2[x+1+l];
        if (!skip_mid) for (int l = 0; l < 8; ++l) v[l] += taps[6]*m0[x+2+l];
        for (int l = 0; l < 8; ++l) v[l] += taps[7]*m1[x+2+l];
        for (int l = 0; l < 8; ++l) v[l] += taps[8]*m2[x+2+l];
        for (int l = 0; l < 8; ++l) v[l] += taps[9]*m0[x+3+l];
        for (int l = 0; l < 8; ++l) v[l] += taps[10]*m1[x+3+l];
        for (int l = 0; l < 8; ++l) v[l] += taps[11]*m2[x+3+l];
        for (int l = 0; l < 8; ++l) v[l] += taps[12]*m0[x+4+l];
        for (int l = 0; l < 8; ++l) out[x+l] = v[l];
    }
    float v = 0.f;
    v += taps[0]*m0[32]; v += taps[1]*m1[32]; v += taps[2]*m2[32];
    v += taps[3]*m0[33]; v += taps[4]*m1[33]; v += taps[5]*m2[33];
    if (!skip_mid) v += taps[6]*m0[34];
    v += taps[7]*m1[34]; v += taps[8]*m2[34];
    v += taps[9]*m0[35]; v += taps[10]*m1[35]; v += taps[11]*m2[35];
    v += taps[12]*m0[36];
    out[32] = v;
}

inline void xpass_7_scalar(const float* VCR_SHEET_RESTRICT yrow, const float taps[13], bool skip_mid, float* VCR_SHEET_RESTRICT out) {
    float m0[40]{}, m1[40]{}, m2[40]{};
    deinterleave_row(yrow, 1, m0, m1, m2);
    for (int x = 0; x < 32; x += 8) {
        float v[8]{};
        for (int l = 0; l < 8; ++l) v[l] += taps[3]*m0[x+1+l];
        for (int l = 0; l < 8; ++l) v[l] += taps[4]*m1[x+1+l];
        for (int l = 0; l < 8; ++l) v[l] += taps[5]*m2[x+1+l];
        if (!skip_mid) for (int l = 0; l < 8; ++l) v[l] += taps[6]*m0[x+2+l];
        for (int l = 0; l < 8; ++l) v[l] += taps[7]*m1[x+2+l];
        for (int l = 0; l < 8; ++l) v[l] += taps[8]*m2[x+2+l];
        for (int l = 0; l < 8; ++l) v[l] += taps[9]*m0[x+3+l];
        for (int l = 0; l < 8; ++l) out[x+l] = v[l];
    }
    float v = 0.f;
    v += taps[3]*m0[33]; v += taps[4]*m1[33]; v += taps[5]*m2[33];
    if (!skip_mid) v += taps[6]*m0[34];
    v += taps[7]*m1[34]; v += taps[8]*m2[34]; v += taps[9]*m0[35];
    out[32] = v;
}

inline void zpass_slice_scalar(const float* const planes[13], const Kernels& k, float* VCR_SHEET_RESTRICT zslice) {
    float* z0 = zslice;
    float* z1 = z0 + plane_floats;
    float* z2 = z0 + 2 * plane_floats;
    float* z3 = z0 + 3 * plane_floats;
    for (int py = 0; py < width; ++py) {
        const int off = py * row_stride;
        float* r0 = z0 + off;
        float* r1 = z1 + off;
        if (py >= 3 && py <= 105) {
            float* r2 = z2 + off;
            float* r3 = z3 + off;
            for (int xx = 0; xx < row_stride; xx += 8) {
                float a0[8]{}, a1[8]{}, a2[8]{}, a3[8]{};
                for (int j = 0; j < 3; ++j) {
                    const float* s = planes[j] + off + xx;
                    for (int l = 0; l < 8; ++l) { const float v = s[l]; a0[l] += k.taps[0][j]*v; a1[l] += k.taps[1][j]*v; }
                }
                for (int j = 3; j < 6; ++j) {
                    const float* s = planes[j] + off + xx;
                    for (int l = 0; l < 8; ++l) {
                        const float v = s[l];
                        a0[l] += k.taps[0][j]*v; a1[l] += k.taps[1][j]*v; a2[l] += k.taps[2][j]*v; a3[l] += k.taps[3][j]*v;
                    }
                }
                {
                    const float* s = planes[6] + off + xx;
                    for (int l = 0; l < 8; ++l) { const float v = s[l]; a0[l] += k.taps[0][6]*v; a2[l] += k.taps[2][6]*v; }
                }
                for (int j = 7; j < 10; ++j) {
                    const float* s = planes[j] + off + xx;
                    for (int l = 0; l < 8; ++l) {
                        const float v = s[l];
                        a0[l] += k.taps[0][j]*v; a1[l] += k.taps[1][j]*v; a2[l] += k.taps[2][j]*v; a3[l] += k.taps[3][j]*v;
                    }
                }
                for (int j = 10; j < 13; ++j) {
                    const float* s = planes[j] + off + xx;
                    for (int l = 0; l < 8; ++l) { const float v = s[l]; a0[l] += k.taps[0][j]*v; a1[l] += k.taps[1][j]*v; }
                }
                for (int l = 0; l < 8; ++l) { r0[xx+l] = a0[l]; r1[xx+l] = a1[l]; r2[xx+l] = a2[l]; r3[xx+l] = a3[l]; }
            }
        } else {
            for (int xx = 0; xx < row_stride; xx += 8) {
                float a0[8]{}, a1[8]{};
                for (int j = 0; j < 6; ++j) {
                    const float* s = planes[j] + off + xx;
                    for (int l = 0; l < 8; ++l) { const float v = s[l]; a0[l] += k.taps[0][j]*v; a1[l] += k.taps[1][j]*v; }
                }
                {
                    const float* s = planes[6] + off + xx;
                    for (int l = 0; l < 8; ++l) a0[l] += k.taps[0][6]*s[l];
                }
                for (int j = 7; j < 13; ++j) {
                    const float* s = planes[j] + off + xx;
                    for (int l = 0; l < 8; ++l) { const float v = s[l]; a0[l] += k.taps[0][j]*v; a1[l] += k.taps[1][j]*v; }
                }
                for (int l = 0; l < 8; ++l) { r0[xx+l] = a0[l]; r1[xx+l] = a1[l]; }
            }
        }
    }
}

inline void yx_slice_scalar(const float* VCR_SHEET_RESTRICT zslice, const Kernels& k, int zz,
                            float* VCR_SHEET_RESTRICT g, float* VCR_SHEET_RESTRICT mags)
{
    const float* z0 = zslice;
    const float* z1 = z0 + plane_floats;
    const float* z2 = z0 + 2 * plane_floats;
    const float* z3 = z0 + 3 * plane_floats;
    float yrow[6][row_stride];
    for (int yy = 0; yy < sites; ++yy) {
        const int zrow_off = (3 * yy) * row_stride;
        const float* z0_b = z0 + zrow_off;
        const float* z1_b = z1 + zrow_off;
        const float* z2_b = z2 + zrow_off;
        const float* z3_b = z3 + zrow_off;
        for (int xx = 0; xx < row_stride; xx += 8) {
            float a0[8]{}, a1[8]{}, a2[8]{};
            for (int j = 0; j < 6; ++j) {
                const float* s0 = z0_b + j * row_stride + xx;
                const float* s1 = z1_b + j * row_stride + xx;
                for (int l = 0; l < 8; ++l) { a0[l] += k.taps[0][j]*s0[l]; a1[l] += k.taps[1][j]*s0[l]; a2[l] += k.taps[0][j]*s1[l]; }
            }
            {
                const float* s0 = z0_b + 6 * row_stride + xx;
                const float* s1 = z1_b + 6 * row_stride + xx;
                for (int l = 0; l < 8; ++l) { a0[l] += k.taps[0][6]*s0[l]; a2[l] += k.taps[0][6]*s1[l]; }
            }
            for (int j = 7; j < 13; ++j) {
                const float* s0 = z0_b + j * row_stride + xx;
                const float* s1 = z1_b + j * row_stride + xx;
                for (int l = 0; l < 8; ++l) { a0[l] += k.taps[0][j]*s0[l]; a1[l] += k.taps[1][j]*s0[l]; a2[l] += k.taps[0][j]*s1[l]; }
            }
            for (int l = 0; l < 8; ++l) { yrow[0][xx+l] = a0[l]; yrow[1][xx+l] = a1[l]; yrow[2][xx+l] = a2[l]; }

            float a3[8]{}, a4[8]{}, a5[8]{};
            for (int j = 3; j < 6; ++j) {
                const float* s2 = z2_b + j * row_stride + xx;
                const float* s3 = z3_b + j * row_stride + xx;
                for (int l = 0; l < 8; ++l) { a3[l] += k.taps[2][j]*s2[l]; a4[l] += k.taps[3][j]*s2[l]; a5[l] += k.taps[2][j]*s3[l]; }
            }
            {
                const float* s2 = z2_b + 6 * row_stride + xx;
                const float* s3 = z3_b + 6 * row_stride + xx;
                for (int l = 0; l < 8; ++l) { a3[l] += k.taps[2][6]*s2[l]; a5[l] += k.taps[2][6]*s3[l]; }
            }
            for (int j = 7; j < 10; ++j) {
                const float* s2 = z2_b + j * row_stride + xx;
                const float* s3 = z3_b + j * row_stride + xx;
                for (int l = 0; l < 8; ++l) { a3[l] += k.taps[2][j]*s2[l]; a4[l] += k.taps[3][j]*s2[l]; a5[l] += k.taps[2][j]*s3[l]; }
            }
            for (int l = 0; l < 8; ++l) { yrow[3][xx+l] = a3[l]; yrow[4][xx+l] = a4[l]; yrow[5][xx+l] = a5[l]; }
        }

        const int row_base = (zz * sites + yy) * sites;
        xpass_13_scalar(yrow[0], k.taps[1], true,  g + 0 * count + row_base);
        xpass_13_scalar(yrow[1], k.taps[0], false, g + 1 * count + row_base);
        xpass_13_scalar(yrow[2], k.taps[0], false, g + 2 * count + row_base);
        float* g3 = g + 3 * count + row_base;
        float* g4 = g + 4 * count + row_base;
        float* g5 = g + 5 * count + row_base;
        xpass_7_scalar(yrow[3], k.taps[3], true,  g3);
        xpass_7_scalar(yrow[4], k.taps[2], false, g4);
        xpass_7_scalar(yrow[5], k.taps[2], false, g5);

        float* mrow = mags + row_base;
        for (int x = 0; x < sites; ++x) mrow[x] = magnitude(g3[x], g4[x], g5[x]);
    }
}

inline void fill_inv_denom_scalar(const float* VCR_SHEET_RESTRICT mags, float fl, double* VCR_SHEET_RESTRICT inv_denom) {
    for (int i = 0; i < count; ++i)
        inv_denom[i] = 1.0 / double(mags[i] > fl ? mags[i] : fl);
}
#endif // !VCR_SHEET_AVX2_STATIC && !VCR_SHEET_HAS_SSE2
} // namespace detail

// Filtered gradients depend only on the patch, not the query center. Keep
// them immutable while evaluating nearby centers (e.g. integration stages).
inline const double* lattice_weights() {
    static const std::vector<double> weights=[] {
        const float center[3]={48.f,48.f,48.f};
        std::vector<double> w(count);
        for(int i=0;i<count;++i) w[i]=plain_weight(i,center);
        return w;
    }();
    return weights.data();
}
struct CpuPatch {
    std::unique_ptr<float[]> gradients=std::make_unique_for_overwrite<float[]>(6*count);
    // Precomputed 1 / max(mag, floor) for refinement passes; populated by CpuWorkspace::prepare().
    std::unique_ptr<double[]> inv_denom;
    float floor=0;
    float inv_denom_floor=-1.f;

    void evaluate(const float* center,float* output) const {
        std::fill_n(output,4,0.f);
        if(!center[3]) return;
        // Fast exact lattice-factored path stays well within normal float64 exponent range
        // for any patch-local center in [36, 60]^3 (valid queries are in [46.5, 51)).
        const bool fast_range = inv_denom && inv_denom_floor == floor &&
                                center[0] >= 36.f && center[0] <= 60.f &&
                                center[1] >= 36.f && center[1] <= 60.f &&
                                center[2] >= 36.f && center[2] <= 60.f;
        if (fast_range) {
#if VCR_SHEET_AVX2_STATIC
            detail::evaluate_factored(gradients.get(), inv_denom.get(), center, output,
                                      detail::eval_pass0_avx2, detail::eval_refine_avx2);
#elif VCR_SHEET_AVX2_RUNTIME
            if (detail::cpu_has_avx2())
                detail::evaluate_factored(gradients.get(), inv_denom.get(), center, output,
                                          detail::eval_pass0_avx2, detail::eval_refine_avx2);
            else
                detail::evaluate_factored(gradients.get(), inv_denom.get(), center, output,
                                          detail::eval_pass0_portable, detail::eval_refine_portable);
#else
            detail::evaluate_factored(gradients.get(), inv_denom.get(), center, output,
                                      detail::eval_pass0_portable, detail::eval_refine_portable);
#endif
            return;
        }
        double normal[3]{},gap=0; bool valid=true;
        // The first pass's weights depend only on the center. At the lattice point
        // itself (center 48,48,48, every query of a lattice-cached field) they are
        // the same for every patch, so they come from a table computed once.
        const bool lattice=center[0]==48.f && center[1]==48.f && center[2]==48.f;
        for(int pass=0;pass<4 && valid;++pass) {
            double sums[7]{};
            if(pass==0 && lattice) {
                const double* weights=lattice_weights();
                const float* g=gradients.get();
                for(int i=0;i<count;++i) {
                    double gx=g[i], gy=g[count+i], gz=g[2*count+i];
                    double weight=weights[i];
                    sums[0]+=weight*gx*gx; sums[1]+=weight*gx*gy; sums[2]+=weight*gx*gz;
                    sums[3]+=weight*gy*gy; sums[4]+=weight*gy*gz; sums[5]+=weight*gz*gz; sums[6]+=weight;
                }
            } else {
                for(int i=0;i<count;++i) contribution(i,gradients.get()+(pass ? 3*count : 0),center,normal,floor,pass!=0,sums);
            }
            valid=principal(sums,normal,gap);
        }
        if(valid) { for(int j=0;j<3;++j) output[j]=float(normal[j]); output[3]=float(gap); }
    }
};

struct CpuWorkspace {
    Kernels k;
    // 13-plane sliding window + 4 Z-filtered slices (~830 KiB total vs ~9.3 MiB full 3D buffers).
    std::unique_ptr<float[]> ring=std::make_unique_for_overwrite<float[]>(13*detail::plane_floats);
    std::unique_ptr<float[]> zslice=std::make_unique_for_overwrite<float[]>(4*detail::plane_floats);
    std::vector<float> mags=std::vector<float>(count);
    std::vector<float> mags_tmp=std::vector<float>(count);

    template<class T> void prepare(const T* src,CpuPatch& patch) {
        if (!patch.inv_denom)
            patch.inv_denom = std::make_unique_for_overwrite<double[]>(count);
#if VCR_SHEET_AVX2_STATIC
        detail::prepare_driver(src, k, ring.get(), zslice.get(), mags.data(), mags_tmp.data(),
                               patch.gradients.get(), patch.inv_denom.get(), patch.floor,
                               detail::convert_plane_avx2<T>, detail::zpass_slice_avx2,
                               detail::yx_slice_avx2, detail::fill_inv_denom_avx2);
#elif VCR_SHEET_AVX2_RUNTIME
        if (detail::cpu_has_avx2()) {
            detail::prepare_driver(src, k, ring.get(), zslice.get(), mags.data(), mags_tmp.data(),
                                   patch.gradients.get(), patch.inv_denom.get(), patch.floor,
                                   detail::convert_plane_avx2<T>, detail::zpass_slice_avx2,
                                   detail::yx_slice_avx2, detail::fill_inv_denom_avx2);
        } else {
#if VCR_SHEET_HAS_SSE2
            detail::prepare_driver(src, k, ring.get(), zslice.get(), mags.data(), mags_tmp.data(),
                                   patch.gradients.get(), patch.inv_denom.get(), patch.floor,
                                   detail::convert_plane_sse2<T>, detail::zpass_slice_sse2,
                                   detail::yx_slice_sse2, detail::fill_inv_denom_sse2);
#else
            detail::prepare_driver(src, k, ring.get(), zslice.get(), mags.data(), mags_tmp.data(),
                                   patch.gradients.get(), patch.inv_denom.get(), patch.floor,
                                   detail::convert_plane_scalar<T>, detail::zpass_slice_scalar,
                                   detail::yx_slice_scalar, detail::fill_inv_denom_scalar);
#endif
        }
#elif VCR_SHEET_HAS_SSE2
        detail::prepare_driver(src, k, ring.get(), zslice.get(), mags.data(), mags_tmp.data(),
                               patch.gradients.get(), patch.inv_denom.get(), patch.floor,
                               detail::convert_plane_sse2<T>, detail::zpass_slice_sse2,
                               detail::yx_slice_sse2, detail::fill_inv_denom_sse2);
#else
        detail::prepare_driver(src, k, ring.get(), zslice.get(), mags.data(), mags_tmp.data(),
                               patch.gradients.get(), patch.inv_denom.get(), patch.floor,
                               detail::convert_plane_scalar<T>, detail::zpass_slice_scalar,
                               detail::yx_slice_scalar, detail::fill_inv_denom_scalar);
#endif
        patch.inv_denom_floor = patch.floor;
    }
};

template<class T> inline void cpu(const T* image,const float* centers,float* output,std::size_t batch) {
    check_centers(centers,batch);
    CpuWorkspace workspace;
    CpuPatch patch;
    for(std::size_t b=0;b<batch;++b) {
        std::fill_n(output+b*4,4,0.f);
        if(!centers[4*b+3]) continue;
        workspace.prepare(image+b*width*width*width,patch);
        patch.evaluate(centers+b*4,output+b*4);
    }
}
}
#undef VCR_SHEET_HD
#undef VCR_SHEET_AVX2_STATIC
#undef VCR_SHEET_AVX2_RUNTIME
#undef VCR_SHEET_HAS_AVX2
#undef VCR_SHEET_HAS_SSE2
#undef VCR_SHEET_AVX2_ENTRY
#undef VCR_SHEET_AVX2_HELPER
#undef VCR_SHEET_RESTRICT
