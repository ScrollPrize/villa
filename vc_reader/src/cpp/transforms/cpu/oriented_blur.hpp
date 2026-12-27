#pragma once
#include "../../sampling_math.hpp"
#include "../ops/oriented_blur.hpp"
#include "../core.hpp"

namespace vcr::transforms {
inline ChannelPlan channel_parameters(const OrientedBlur& t, const Array& a, Random& r) {
    const auto dim=a.shape.size()-1;
    require(dim==2 || dim==3,"OrientedBlur requires 2D or 3D images");
    require(t.axis.empty() || t.axis.size()==dim,"axis must match spatial dimensions");
    const double along = draw(t.sigma_along, r), across = draw(t.sigma_across, r);
    require(along >= 0 && across >= 0 && along < 1000 && across < 1000, "blur sigmas must be in [0, 1000)");
    ChannelPlan p; p.values = {along, across};
    if (!t.axis.empty()) {p.values.insert(p.values.end(), t.axis.begin(), t.axis.end());if(dim==2)p.values.push_back(0);}
    else if (t.axis_from.empty()) {
        if(dim==2){const double phi=6.2831853071795864769*r.uniform();p.values.insert(p.values.end(),{std::cos(phi),std::sin(phi),0});return p;}
        const double z = 2 * r.uniform() - 1, phi = 6.2831853071795864769 * r.uniform(), rho = std::sqrt(std::max(0., 1 - z * z));
        p.values.insert(p.values.end(), {z, rho * std::cos(phi), rho * std::sin(phi)});
    }
    return p;
}
namespace oriented_detail {
// Kernel radius max(1, ceil(3 sigma)); weights normalized in double.
template<class T = double> inline std::vector<T> kernel(double sigma) {
    const int radius = std::max(1, int(std::ceil(3 * sigma)));
    std::vector<T> w(2 * radius + 1); double sum = 0;
    for (int k = -radius; k <= radius; ++k) sum += w[k + radius] = std::exp(-.5 * (k / sigma) * (k / sigma));
    for (auto& x : w) x /= std::max(sum, 1e-12);
    return w;
}
VCR_HD inline void normalize3(double* v) {
    const double n = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]), d = n > 1e-12 ? n : 1e-12;
    for (int i = 0; i < 3; ++i) v[i] /= d;
}
VCR_HD inline void cross3(const double* a, const double* b, double* out) {
    out[0] = a[1] * b[2] - a[2] * b[1]; out[1] = a[2] * b[0] - a[0] * b[2]; out[2] = a[0] * b[1] - a[1] * b[0];
}
// Rows: along, across_a, across_b, from a zyx axis.
template<int D=3> VCR_HD inline void basis(const double* axis, double* out) {
    if constexpr(D==2) {
        const double norm=std::max(std::sqrt(axis[0]*axis[0]+axis[1]*axis[1]),1e-12);
        out[0]=axis[0]/norm;out[1]=axis[1]/norm;out[2]=-out[1];out[3]=out[0];
        return;
    }
    double* along = out; double* a = out + 3; double* b = out + 6;
    for (int i = 0; i < 3; ++i) along[i] = axis[i];
    normalize3(along);
    double ref[3] = {1, 0, 0};
    if (std::fabs(along[0]) > .9) { ref[0] = 0; ref[1] = 1; }
    cross3(along, ref, a); normalize3(a);
    cross3(along, a, b); normalize3(b);
}
// Multilinear sample at a yx/zyx position, coordinates clamped into the grid.
template<class T,class Real,int D=3> VCR_HD T sample(const T* src, const std::size_t* shape, const Real* q) {
    return sampling::clamped<D,T,Real,T,true,true>(src, shape, q);
}
// One pass for voxel (z, y, x): sum of weighted samples along direction u.
template<class T,class Real,int D=3> VCR_HD T pass(const T* src, const std::size_t* shape, std::size_t z, std::size_t y, std::size_t x,
                                     const double* u, const T* w, int radius) {
    T sum = 0;
    for (int k = -radius; k <= radius; ++k) {
        Real q[3];
        if constexpr(D==3){q[0]=Real(z)+Real(k)*Real(u[0]);q[1]=Real(y)+Real(k)*Real(u[1]);q[2]=Real(x)+Real(k)*Real(u[2]);}
        else {q[0]=Real(y)+Real(k)*Real(u[0]);q[1]=Real(x)+Real(k)*Real(u[1]);}
        sum += w[k + radius] * sample<T,Real,D>(src, shape, q);
    }
    return sum;
}
template<int D=3> VCR_HD inline bool wide_coordinates(const std::size_t* shape,int radius) {
    const auto extent=D==3?std::max(shape[0],std::max(shape[1],shape[2])):std::max(shape[0],shape[1]);
    return (double(extent)+radius)*8*std::numeric_limits<float>::epsilon()>1e-3;
}
// The axis of one channel plan: explicit/random values, or the target's first row.
inline std::array<double, 3> axis(const OrientedBlur& t, const Sample& s, const ChannelPlan& c, const Array* vectors) {
    if (t.axis_from.empty()) return {c.values[2], c.values[3], c.values[4]};
    const auto dim=s.at(c.key).array.spatial().size();
    const auto& f = s.at(t.axis_from);
    require(f.target.role == Role::Vectors && f.array.shape.size() == 2 && f.array.shape[0] >= 1 && f.array.shape[1] == dim,
            "OrientedBlur axis_from must name a matching Vectors target with at least one row");
    std::array<double, 3> v{};
    for (std::size_t j = 0; j < dim; ++j) v[std::size_t(vcr::transforms::axis(f.target.components[j], dim))] = vectors->get(j);
    return v;
}
template<class T> inline bool all_finite(const T* values, std::size_t n) {
    using Bits = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
    constexpr Bits exponent = sizeof(T) == 4 ? Bits(0x7f800000u) : Bits(UINT64_C(0x7ff0000000000000));
    Bits invalid = 0;
    for (std::size_t i = 0; i < n; ++i)
        invalid |= Bits((std::bit_cast<Bits>(values[i]) & exponent) == exponent);
    return invalid == 0;
}
template<class Real> struct AxisTap { std::size_t i0, i1; Real g, f; };
template<class Real> struct ContiguousRun {
    std::size_t begin, end;
    std::ptrdiff_t shift;
    Real gx, fx;
    std::uint8_t kind;  // 0: scalar fallback, 1: unit-stride const frac, 2: unit-stride fx == 0
};
template<class T> VCR_TARGET_CLONES inline void accum_const_1p_nofx(
    T* __restrict acc, const T* __restrict r0, std::size_t len, T wk, T c0) {
    for (std::size_t x = 0; x < len; ++x) { T v = 0; v += c0 * r0[x]; acc[x] += wk * v; }
}
template<class T> VCR_TARGET_CLONES inline void accum_const_2p_nofx(
    T* __restrict acc, const T* __restrict r0, const T* __restrict r1,
    std::size_t len, T wk, T c0, T c1) {
    for (std::size_t x = 0; x < len; ++x) { T v = 0; v += c0 * r0[x]; v += c1 * r1[x]; acc[x] += wk * v; }
}
template<class T> VCR_TARGET_CLONES inline void accum_const_4p_nofx(
    T* __restrict acc, const T* __restrict r0, const T* __restrict r1,
    const T* __restrict r2, const T* __restrict r3,
    std::size_t len, T wk, T c0, T c1, T c2, T c3) {
    for (std::size_t x = 0; x < len; ++x) {
        T v = 0; v += c0 * r0[x]; v += c1 * r1[x]; v += c2 * r2[x]; v += c3 * r3[x];
        acc[x] += wk * v;
    }
}
template<class T> VCR_TARGET_CLONES inline void accum_const_1p(
    T* __restrict acc, const T* __restrict r0, std::size_t len, T wk, T c0a, T c0b) {
    for (std::size_t x = 0; x < len; ++x) {
        T v = 0; v += c0a * r0[x]; v += c0b * r0[x + 1];
        acc[x] += wk * v;
    }
}
template<class T> VCR_TARGET_CLONES inline void accum_const_2p(
    T* __restrict acc, const T* __restrict r0, const T* __restrict r1,
    std::size_t len, T wk, T c0a, T c0b, T c1a, T c1b) {
    for (std::size_t x = 0; x < len; ++x) {
        T v = 0;
        v += c0a * r0[x]; v += c0b * r0[x + 1];
        v += c1a * r1[x]; v += c1b * r1[x + 1];
        acc[x] += wk * v;
    }
}
template<class T> VCR_TARGET_CLONES inline void accum_const_4p(
    T* __restrict acc, const T* __restrict r0, const T* __restrict r1,
    const T* __restrict r2, const T* __restrict r3,
    std::size_t len, T wk,
    T c0a, T c0b, T c1a, T c1b, T c2a, T c2b, T c3a, T c3b) {
    for (std::size_t x = 0; x < len; ++x) {
        T v = 0;
        v += c0a * r0[x]; v += c0b * r0[x + 1];
        v += c1a * r1[x]; v += c1b * r1[x + 1];
        v += c2a * r2[x]; v += c2b * r2[x + 1];
        v += c3a * r3[x]; v += c3b * r3[x + 1];
        acc[x] += wk * v;
    }
}
// Precompute per-axis clamped coordinates once per pass and accumulate tap-outer
// over maximal unit-stride constant-fraction x-runs. Preserves exact coordinate
// arithmetic, corner order, zero-weight skipping and tap accumulation order.
template<class T, class Real, int D>
inline void pass_volume(const T* __restrict src, T* __restrict dst,
                        const std::size_t* shape, const double* u,
                        const T* w, int radius) {
    const std::size_t nz = D == 3 ? shape[0] : 1;
    const std::size_t ny = shape[D - 2];
    const std::size_t nx = shape[D - 1];
    const std::size_t n_taps = std::size_t(2 * radius + 1);
    const bool finite_src = all_finite(src, nz * ny * nx);

    const Real u0 = Real(u[0]);
    const Real uy = D == 3 ? Real(u[1]) : Real(u[0]);
    const Real ux = D == 3 ? Real(u[2]) : Real(u[1]);
    const Real max_z = D == 3 ? Real(nz - 1) : Real(0);
    const Real max_y = Real(ny - 1);
    const Real max_x = Real(nx - 1);
    const std::int64_t uz_lim = std::int64_t(nz) - 1;
    const std::int64_t uy_lim = std::int64_t(ny) - 1;
    const std::int64_t ux_lim = std::int64_t(nx) - 1;

    std::vector<AxisTap<Real>> ztab(D == 3 ? nz * n_taps : 1);
    std::vector<AxisTap<Real>> ytab(ny * n_taps);
    if constexpr (D == 3) {
        for (std::size_t z = 0; z < nz; ++z)
            for (int k = -radius; k <= radius; ++k) {
                const Real q = Real(z) + Real(k) * u0;
                const Real c = q < Real(0) ? Real(0) : (q > max_z ? max_z : q);
                std::int64_t lo; Real f; sampling::splitCoordinate(c, 0, lo, f);
                ztab[z * n_taps + std::size_t(k + radius)] = {
                    std::size_t(lo) * ny * nx,
                    std::size_t(lo + 1 < uz_lim ? lo + 1 : uz_lim) * ny * nx,
                    Real(1) - f, f
                };
            }
    }
    for (std::size_t y = 0; y < ny; ++y)
        for (int k = -radius; k <= radius; ++k) {
            const Real q = Real(y) + Real(k) * uy;
            const Real c = q < Real(0) ? Real(0) : (q > max_y ? max_y : q);
            std::int64_t lo; Real f; sampling::splitCoordinate(c, 0, lo, f);
            ytab[y * n_taps + std::size_t(k + radius)] = {
                std::size_t(lo) * nx,
                std::size_t(lo + 1 < uy_lim ? lo + 1 : uy_lim) * nx,
                Real(1) - f, f
            };
        }

    std::vector<std::size_t> lx0_buf(n_taps * nx), lx1_buf(n_taps * nx);
    std::vector<Real> gx_buf(n_taps * nx), fx_buf(n_taps * nx);
    std::vector<std::vector<ContiguousRun<Real>>> tap_runs(n_taps);
    for (int k = -radius; k <= radius; ++k) {
        const std::size_t t = std::size_t(k + radius);
        auto* lx0 = lx0_buf.data() + t * nx;
        auto* lx1 = lx1_buf.data() + t * nx;
        auto* gx = gx_buf.data() + t * nx;
        auto* fx = fx_buf.data() + t * nx;
        const Real rk = Real(k);
        for (std::size_t x = 0; x < nx; ++x) {
            const Real qx = Real(x) + rk * ux;
            const Real cx = qx < Real(0) ? Real(0) : (qx > max_x ? max_x : qx);
            std::int64_t lo; Real f; sampling::splitCoordinate(cx, 0, lo, f);
            lx0[x] = std::size_t(lo);
            lx1[x] = std::size_t(lo + 1 < ux_lim ? lo + 1 : ux_lim);
            gx[x] = Real(1) - f; fx[x] = f;
        }
        auto& runs = tap_runs[t];
        std::size_t x = 0;
        while (x < nx) {
            if (finite_src && lx1[x] == lx0[x] + 1) {
                const std::ptrdiff_t sh = std::ptrdiff_t(lx0[x]) - std::ptrdiff_t(x);
                const Real g0 = gx[x], f0 = fx[x];
                std::size_t e = x + 1;
                while (e < nx && lx1[e] == lx0[e] + 1 &&
                       std::ptrdiff_t(lx0[e]) - std::ptrdiff_t(e) == sh &&
                       gx[e] == g0 && fx[e] == f0) ++e;
                if (e - x >= 4) {
                    runs.push_back({x, e, sh, g0, f0, std::uint8_t(f0 == Real(0) ? 2 : 1)});
                    x = e;
                    continue;
                }
            }
            if (finite_src && fx[x] == Real(0)) {
                const std::ptrdiff_t sh = std::ptrdiff_t(lx0[x]) - std::ptrdiff_t(x);
                const Real g0 = gx[x];
                std::size_t e = x + 1;
                while (e < nx && fx[e] == Real(0) && gx[e] == g0 &&
                       std::ptrdiff_t(lx0[e]) - std::ptrdiff_t(e) == sh) ++e;
                if (e - x >= 4) {
                    runs.push_back({x, e, sh, g0, Real(0), 2});
                    x = e;
                    continue;
                }
            }
            if (!runs.empty() && runs.back().kind == 0) runs.back().end = x + 1;
            else runs.push_back({x, x + 1, 0, Real(0), Real(0), 0});
            ++x;
        }
    }

    for (std::size_t z = 0; z < nz; ++z) {
        for (std::size_t y = 0; y < ny; ++y) {
            T* __restrict acc = dst + (z * ny + y) * nx;
            std::fill_n(acc, nx, T(0));
            const AxisTap<Real>* yt = ytab.data() + y * n_taps;
            for (std::size_t t = 0; t < n_taps; ++t) {
                const T wk = w[t];
                const T* rp[4]; T wp[4];
                int np = 0;
                if constexpr (D == 3) {
                    const AxisTap<Real>& za = ztab[z * n_taps + t];
                    const AxisTap<Real>& ya = yt[t];
                    T wz0 = T(1); wz0 *= za.g;
                    T wz1 = T(1); wz1 *= za.f;
                    if (wz0 != T(0)) {
                        T w00 = wz0; w00 *= ya.g;
                        T w01 = wz0; w01 *= ya.f;
                        if (w00 != T(0)) { rp[np] = src + za.i0 + ya.i0; wp[np++] = w00; }
                        if (w01 != T(0)) { rp[np] = src + za.i0 + ya.i1; wp[np++] = w01; }
                    }
                    if (wz1 != T(0)) {
                        T w10 = wz1; w10 *= ya.g;
                        T w11 = wz1; w11 *= ya.f;
                        if (w10 != T(0)) { rp[np] = src + za.i1 + ya.i0; wp[np++] = w10; }
                        if (w11 != T(0)) { rp[np] = src + za.i1 + ya.i1; wp[np++] = w11; }
                    }
                } else {
                    const AxisTap<Real>& ya = yt[t];
                    T wy0 = T(1); wy0 *= ya.g;
                    T wy1 = T(1); wy1 *= ya.f;
                    if (wy0 != T(0)) { rp[np] = src + ya.i0; wp[np++] = wy0; }
                    if (wy1 != T(0)) { rp[np] = src + ya.i1; wp[np++] = wy1; }
                }

                const std::size_t* lx0 = lx0_buf.data() + t * nx;
                const std::size_t* lx1 = lx1_buf.data() + t * nx;
                const Real* gxp = gx_buf.data() + t * nx;
                const Real* fxp = fx_buf.data() + t * nx;

                for (const auto& run : tap_runs[t]) {
                    const std::size_t b = run.begin, e = run.end, len = e - b;
                    if (run.kind == 2) {
                        const Real gx = run.gx;
                        const std::size_t sb = std::size_t(std::ptrdiff_t(b) + run.shift);
                        if (np == 1) {
                            T c0 = wp[0]; c0 *= gx;
                            accum_const_1p_nofx(acc + b, rp[0] + sb, len, wk, c0);
                        } else if (np == 2) {
                            T c0 = wp[0]; c0 *= gx; T c1 = wp[1]; c1 *= gx;
                            accum_const_2p_nofx(acc + b, rp[0] + sb, rp[1] + sb, len, wk, c0, c1);
                        } else if (np == 4) {
                            T c0 = wp[0]; c0 *= gx; T c1 = wp[1]; c1 *= gx;
                            T c2 = wp[2]; c2 *= gx; T c3 = wp[3]; c3 *= gx;
                            accum_const_4p_nofx(acc + b, rp[0] + sb, rp[1] + sb, rp[2] + sb, rp[3] + sb,
                                                len, wk, c0, c1, c2, c3);
                        } else {
                            T c[4]; for (int p = 0; p < np; ++p) { c[p] = wp[p]; c[p] *= gx; }
                            for (std::size_t i = 0; i < len; ++i) {
                                T v = 0;
                                for (int p = 0; p < np; ++p) v += c[p] * rp[p][sb + i];
                                acc[b + i] += wk * v;
                            }
                        }
                    } else if (run.kind == 1) {
                        const Real gx = run.gx, fx = run.fx;
                        const std::size_t sb = std::size_t(std::ptrdiff_t(b) + run.shift);
                        if (np == 4) {
                            T c0a = wp[0], c0b = wp[0]; c0a *= gx; c0b *= fx;
                            T c1a = wp[1], c1b = wp[1]; c1a *= gx; c1b *= fx;
                            T c2a = wp[2], c2b = wp[2]; c2a *= gx; c2b *= fx;
                            T c3a = wp[3], c3b = wp[3]; c3a *= gx; c3b *= fx;
                            accum_const_4p(acc + b, rp[0] + sb, rp[1] + sb, rp[2] + sb, rp[3] + sb,
                                           len, wk, c0a, c0b, c1a, c1b, c2a, c2b, c3a, c3b);
                        } else if (np == 2) {
                            T c0a = wp[0], c0b = wp[0]; c0a *= gx; c0b *= fx;
                            T c1a = wp[1], c1b = wp[1]; c1a *= gx; c1b *= fx;
                            accum_const_2p(acc + b, rp[0] + sb, rp[1] + sb, len, wk, c0a, c0b, c1a, c1b);
                        } else if (np == 1) {
                            T c0a = wp[0], c0b = wp[0]; c0a *= gx; c0b *= fx;
                            accum_const_1p(acc + b, rp[0] + sb, len, wk, c0a, c0b);
                        } else {
                            T ca[4], cb[4];
                            for (int p = 0; p < np; ++p) { ca[p] = wp[p]; ca[p] *= gx; cb[p] = wp[p]; cb[p] *= fx; }
                            for (std::size_t i = 0; i < len; ++i) {
                                const std::size_t ix = sb + i;
                                T v = 0;
                                for (int p = 0; p < np; ++p) { v += ca[p] * rp[p][ix]; v += cb[p] * rp[p][ix + 1]; }
                                acc[b + i] += wk * v;
                            }
                        }
                    } else {
                        for (std::size_t x = b; x < e; ++x) {
                            const std::size_t i0 = lx0[x], i1 = lx1[x];
                            const Real gx = gxp[x], fx = fxp[x];
                            T v = 0;
                            for (int p = 0; p < np; ++p) {
                                T wa = wp[p]; wa *= gx; if (wa != T(0)) v += wa * rp[p][i0];
                                T wb = wp[p]; wb *= fx; if (wb != T(0)) v += wb * rp[p][i1];
                            }
                            acc[x] += wk * v;
                        }
                    }
                }
            }
        }
    }
}
} // namespace oriented_detail
inline void apply(const OrientedBlur& t, Sample& s, const Parameters& p) {
    for (const auto& c : p.channels) {
        auto& a = s.at(c.key).array; const auto shape = a.spatial(); Grid g(shape);
        const auto run_dimension=[&]<int D>() {
        double frame[D*D]; const auto axis = oriented_detail::axis(t, s, c, t.axis_from.empty() ? nullptr : &s.at(t.axis_from).array);
        oriented_detail::basis<D>(axis.data(), frame);
        const auto run = [&]<class T>() {
        auto values = a.channel<T>(c.channel); std::vector<T> next(values.size());
        for (int pass = 0; pass < D; ++pass) {
            const double sigma = c.values[pass ? 1 : 0];
            if (sigma <= 0) continue;
            const auto w = oriented_detail::kernel<T>(sigma); const int radius = int(w.size() / 2);
            const auto* direction=frame+D*pass;
            int aligned=-1;
            for(int axis=0;axis<D;++axis) {
                if constexpr(D==3){if(std::abs(direction[axis])==1 && direction[(axis+1)%3]==0 && direction[(axis+2)%3]==0)aligned=axis;}
                else {if(std::abs(direction[axis])==1 && direction[1-axis]==0)aligned=axis;}
            }
            if(aligned>=0){
                // Integer axis-aligned samples need no trilinear interpolation.
                // Negative directions retain the original reversed tap order.
                convolve_axis(values,next,g,aligned,w,Boundary::Nearest,direction[aligned]<0);
            }else{
                const bool wide = sizeof(T)==8 || oriented_detail::wide_coordinates<D>(shape.data(),radius);
                if (wide) oriented_detail::pass_volume<T,double,D>(values.data(), next.data(), shape.data(), direction, w.data(), radius);
                else oriented_detail::pass_volume<T,float,D>(values.data(), next.data(), shape.data(), direction, w.data(), radius);
            }
            values.swap(next);
        }
        a.channel(c.channel, values);
        };
        bool wide=a.bytes==8;
        if(!wide) {
            const auto* data=static_cast<const float*>(std::as_const(a).data())+c.channel*g.size;
            wide=std::any_of(data,data+g.size,[](float x){return std::abs(double(x))>std::numeric_limits<float>::max()/1024.;});
        }
        if(wide)run.template operator()<double>();else run.template operator()<float>();
        };
        if(shape.size()==3)run_dimension.template operator()<3>();else run_dimension.template operator()<2>();
    }
    restore_valid(s);
}
} // namespace vcr::transforms
