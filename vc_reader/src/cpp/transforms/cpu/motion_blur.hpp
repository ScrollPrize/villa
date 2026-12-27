#pragma once
#include "../ops/motion_blur.hpp"
#include "../shared/voxel_transform.hpp"
namespace vcr::transforms {
inline ChannelPlan channel_parameters(const MotionBlur& t,const Array& a,Random& r) {
    volume_detail::require_image(a);ChannelPlan p;
    double length=draw(t.length,r);require(length>=0 && length<=1024 && t.samples>=2 && t.samples<=256,"invalid motion blur length or samples");auto direction=volume_detail::sample_direction(t.direction,r,a.shape.size()-1);p.values={length};p.values.insert(p.values.end(),direction.begin(),direction.end());
    p.seed=r.next();return p;
}
struct MotionBlurKernel {
    double length,direction[3];int samples;
    template<class T,int D> VCR_HD T operator()(const T* v,std::size_t i,const volume_detail::ChannelContextT<T,D>& c) const {
        using namespace volume_detail;
        if(length==0)return v[i];T sum=0;for(int j=0;j<samples;++j){double q[3],offset=length*(double(j)/(samples-1)-.5);for(int a=0;a<D;++a)q[a]=double(c.grid.coord(i,a))+direction[a]*offset;sum+=interpolate(v,c.grid,q);}return sum/samples;
    }
};
inline MotionBlurKernel make_kernel(const MotionBlur& t,const ChannelPlan& p) { return {p.values[0],{p.values[1],p.values[2],p.values[3]},t.samples}; }
namespace motion_blur_detail {
template<class T> inline bool all_finite(const T* values, std::size_t n) {
    using Bits = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
    constexpr Bits exponent = sizeof(T) == 4 ? Bits(0x7f800000u) : Bits(UINT64_C(0x7ff0000000000000));
    Bits invalid = 0;
    for (std::size_t i = 0; i < n; ++i)
        invalid |= Bits((std::bit_cast<Bits>(values[i]) & exponent) == exponent);
    return invalid == 0;
}
struct AxisTap { std::size_t i0, i1; double g, f; };
struct ContiguousRun {
    std::size_t begin, end;
    std::ptrdiff_t shift;
    double gx, fx;
    std::uint8_t kind;  // 0: scalar fallback, 1: unit-stride const frac, 2: unit-stride fx == 0
};
template<class T> VCR_TARGET_CLONES inline void accum_3d_8(
    T* __restrict acc, const T* __restrict r0, const T* __restrict r1,
    const T* __restrict r2, const T* __restrict r3, std::size_t len,
    T c0, T c1, T c2, T c3, T d0, T d1, T d2, T d3) {
    for (std::size_t x = 0; x < len; ++x) {
        T val = 0;
        val += c0 * r0[x]; val += c1 * r1[x]; val += c2 * r2[x]; val += c3 * r3[x];
        val += d0 * r0[x + 1]; val += d1 * r1[x + 1]; val += d2 * r2[x + 1]; val += d3 * r3[x + 1];
        acc[x] += val;
    }
}
template<class T> VCR_TARGET_CLONES inline void accum_3d_4(
    T* __restrict acc, const T* __restrict r0, const T* __restrict r1,
    const T* __restrict r2, const T* __restrict r3, std::size_t len,
    T c0, T c1, T c2, T c3) {
    for (std::size_t x = 0; x < len; ++x) {
        T val = 0; val += c0 * r0[x]; val += c1 * r1[x]; val += c2 * r2[x]; val += c3 * r3[x];
        acc[x] += val;
    }
}
template<class T> VCR_TARGET_CLONES inline void accum_2p_4(
    T* __restrict acc, const T* __restrict r0, const T* __restrict r1,
    std::size_t len, T c0, T c1, T d0, T d1) {
    for (std::size_t x = 0; x < len; ++x) {
        T val = 0; val += c0 * r0[x]; val += c1 * r1[x]; val += d0 * r0[x + 1]; val += d1 * r1[x + 1];
        acc[x] += val;
    }
}
template<class T> VCR_TARGET_CLONES inline void accum_1p_1(
    T* __restrict acc, const T* __restrict r0, std::size_t len, T c0) {
    for (std::size_t x = 0; x < len; ++x) { T val = 0; val += c0 * r0[x]; acc[x] += val; }
}
template<int D, class T>
inline void apply_channel(std::vector<T>& v, const Grid& g, const MotionBlurKernel& k) {
    if (k.length == 0) {
        require(all_finite(v.data(), v.size()), "transform produced nonfinite values");
        return;
    }
    const std::size_t nz = D == 3 ? g.shape[0] : 1;
    const std::size_t ny = g.shape[D - 2];
    const std::size_t nx = g.shape[D - 1];
    const int samples = k.samples;
    const std::size_t ns = std::size_t(samples);
    const bool finite_src = all_finite(v.data(), v.size());
    const double max_z = D == 3 ? double(nz - 1) : 0.0;
    const double max_y = double(ny - 1);
    const double max_x = double(nx - 1);
    const std::int64_t uz_lim = std::int64_t(nz) - 1;
    const std::int64_t uy_lim = std::int64_t(ny) - 1;
    const std::int64_t ux_lim = std::int64_t(nx) - 1;

    std::vector<double> offsets(ns);
    for (int j = 0; j < samples; ++j) offsets[std::size_t(j)] = k.length * (double(j) / (samples - 1) - 0.5);

    std::vector<AxisTap> ztab(D == 3 ? nz * ns : 1);
    std::vector<AxisTap> ytab(ny * ns);
    if constexpr (D == 3) {
        for (std::size_t z = 0; z < nz; ++z)
            for (int j = 0; j < samples; ++j) {
                const double q = double(z) + k.direction[0] * offsets[std::size_t(j)];
                const double c = q < 0.0 ? 0.0 : (q > max_z ? max_z : q);
                std::int64_t lo; double f; sampling::splitCoordinate(c, 0, lo, f);
                ztab[z * ns + std::size_t(j)] = {
                    std::size_t(lo) * ny * nx,
                    std::size_t(lo + 1 < uz_lim ? lo + 1 : uz_lim) * ny * nx,
                    1.0 - f, f
                };
            }
    }
    const double dy_dir = D == 3 ? k.direction[1] : k.direction[0];
    for (std::size_t y = 0; y < ny; ++y)
        for (int j = 0; j < samples; ++j) {
            const double q = double(y) + dy_dir * offsets[std::size_t(j)];
            const double c = q < 0.0 ? 0.0 : (q > max_y ? max_y : q);
            std::int64_t lo; double f; sampling::splitCoordinate(c, 0, lo, f);
            ytab[y * ns + std::size_t(j)] = {
                std::size_t(lo) * nx,
                std::size_t(lo + 1 < uy_lim ? lo + 1 : uy_lim) * nx,
                1.0 - f, f
            };
        }

    std::vector<std::size_t> lx0_buf(ns * nx), lx1_buf(ns * nx);
    std::vector<double> gx_buf(ns * nx), fx_buf(ns * nx);
    std::vector<std::vector<ContiguousRun>> tap_runs(ns);
    const double dx_dir = k.direction[D - 1];
    for (int j = 0; j < samples; ++j) {
        const std::size_t jj = std::size_t(j);
        auto* lx0 = lx0_buf.data() + jj * nx;
        auto* lx1 = lx1_buf.data() + jj * nx;
        auto* gx = gx_buf.data() + jj * nx;
        auto* fx = fx_buf.data() + jj * nx;
        const double off = offsets[jj];
        for (std::size_t x = 0; x < nx; ++x) {
            const double qx = double(x) + dx_dir * off;
            const double cx = qx < 0.0 ? 0.0 : (qx > max_x ? max_x : qx);
            std::int64_t lo; double f; sampling::splitCoordinate(cx, 0, lo, f);
            lx0[x] = std::size_t(lo);
            lx1[x] = std::size_t(lo + 1 < ux_lim ? lo + 1 : ux_lim);
            gx[x] = 1.0 - f; fx[x] = f;
        }
        auto& runs = tap_runs[jj];
        std::size_t x = 0;
        while (x < nx) {
            if (lx1[x] == lx0[x] + 1) {
                const std::ptrdiff_t sh = std::ptrdiff_t(lx0[x]) - std::ptrdiff_t(x);
                const double g0 = gx[x], f0 = fx[x];
                std::size_t e = x + 1;
                while (e < nx && lx1[e] == lx0[e] + 1 &&
                       std::ptrdiff_t(lx0[e]) - std::ptrdiff_t(e) == sh &&
                       gx[e] == g0 && fx[e] == f0) ++e;
                if (e - x >= 4) {
                    runs.push_back({x, e, sh, g0, f0, std::uint8_t((finite_src && f0 == 0.0) ? 2 : 1)});
                    x = e;
                    continue;
                }
            }
            if (finite_src && fx[x] == 0.0) {
                const std::ptrdiff_t sh = std::ptrdiff_t(lx0[x]) - std::ptrdiff_t(x);
                const double g0 = gx[x];
                std::size_t e = x + 1;
                while (e < nx && fx[e] == 0.0 && gx[e] == g0 &&
                       std::ptrdiff_t(lx0[e]) - std::ptrdiff_t(e) == sh) ++e;
                if (e - x >= 4) {
                    runs.push_back({x, e, sh, g0, 0.0, 2});
                    x = e;
                    continue;
                }
            }
            if (!runs.empty() && runs.back().kind == 0) runs.back().end = x + 1;
            else runs.push_back({x, x + 1, 0, 0.0, 0.0, 0});
            ++x;
        }
    }

    std::vector<T> output(v.size());
    const T* __restrict src = v.data();
    for (std::size_t z = 0; z < nz; ++z) {
        for (std::size_t y = 0; y < ny; ++y) {
            T* __restrict acc = output.data() + (z * ny + y) * nx;
            std::fill_n(acc, nx, T(0));
            const AxisTap* yt = ytab.data() + y * ns;
            for (std::size_t jj = 0; jj < ns; ++jj) {
                const std::size_t* lx0 = lx0_buf.data() + jj * nx;
                const std::size_t* lx1 = lx1_buf.data() + jj * nx;
                const double* gxp = gx_buf.data() + jj * nx;
                const double* fxp = fx_buf.data() + jj * nx;
                if constexpr (D == 3) {
                    const AxisTap& za = ztab[z * ns + jj];
                    const AxisTap& ya = yt[jj];
                    const T* r0_b = src + za.i0 + ya.i0; const double w0 = za.g * ya.g;
                    const T* r1_b = src + za.i1 + ya.i0; const double w1 = za.f * ya.g;
                    const T* r2_b = src + za.i0 + ya.i1; const double w2 = za.g * ya.f;
                    const T* r3_b = src + za.i1 + ya.i1; const double w3 = za.f * ya.f;
                    for (const auto& run : tap_runs[jj]) {
                        const std::size_t b = run.begin, e = run.end, len = e - b;
                        if (run.kind == 2) {
                            const std::size_t sb = std::size_t(std::ptrdiff_t(b) + run.shift);
                            const T c0 = T(w0 * run.gx), c1 = T(w1 * run.gx), c2 = T(w2 * run.gx), c3 = T(w3 * run.gx);
                            if (c1 == T(0) && c2 == T(0) && c3 == T(0))
                                accum_1p_1(acc + b, r0_b + sb, len, c0);
                            else
                                accum_3d_4(acc + b, r0_b + sb, r1_b + sb, r2_b + sb, r3_b + sb, len, c0, c1, c2, c3);
                        } else if (run.kind == 1) {
                            const std::size_t sb = std::size_t(std::ptrdiff_t(b) + run.shift);
                            const T c0 = T(w0 * run.gx), c1 = T(w1 * run.gx), c2 = T(w2 * run.gx), c3 = T(w3 * run.gx);
                            const T d0 = T(w0 * run.fx), d1 = T(w1 * run.fx), d2 = T(w2 * run.fx), d3 = T(w3 * run.fx);
                            if (finite_src && w1 == 0.0 && w3 == 0.0)
                                accum_2p_4(acc + b, r0_b + sb, r2_b + sb, len, c0, c2, d0, d2);
                            else if (finite_src && w2 == 0.0 && w3 == 0.0)
                                accum_2p_4(acc + b, r0_b + sb, r1_b + sb, len, c0, c1, d0, d1);
                            else
                                accum_3d_8(acc + b, r0_b + sb, r1_b + sb, r2_b + sb, r3_b + sb, len,
                                           c0, c1, c2, c3, d0, d1, d2, d3);
                        } else {
                            for (std::size_t x = b; x < e; ++x) {
                                const std::size_t i0 = lx0[x], i1 = lx1[x];
                                const double gx = gxp[x], fx = fxp[x];
                                T val = 0;
                                val += T(w0 * gx) * r0_b[i0]; val += T(w1 * gx) * r1_b[i0];
                                val += T(w2 * gx) * r2_b[i0]; val += T(w3 * gx) * r3_b[i0];
                                val += T(w0 * fx) * r0_b[i1]; val += T(w1 * fx) * r1_b[i1];
                                val += T(w2 * fx) * r2_b[i1]; val += T(w3 * fx) * r3_b[i1];
                                acc[x] += val;
                            }
                        }
                    }
                } else {
                    const AxisTap& ya = yt[jj];
                    const T* r0_b = src + ya.i0; const double w0 = ya.g;
                    const T* r1_b = src + ya.i1; const double w1 = ya.f;
                    for (const auto& run : tap_runs[jj]) {
                        const std::size_t b = run.begin, e = run.end, len = e - b;
                        if (run.kind == 2) {
                            const std::size_t sb = std::size_t(std::ptrdiff_t(b) + run.shift);
                            const T c0 = T(w0 * run.gx), c1 = T(w1 * run.gx);
                            if (c1 == T(0)) accum_1p_1(acc + b, r0_b + sb, len, c0);
                            else {
                                const T* __restrict r0 = r0_b + sb; const T* __restrict r1 = r1_b + sb;
                                for (std::size_t i = 0; i < len; ++i) { T val = 0; val += c0 * r0[i]; val += c1 * r1[i]; acc[b + i] += val; }
                            }
                        } else if (run.kind == 1) {
                            const std::size_t sb = std::size_t(std::ptrdiff_t(b) + run.shift);
                            accum_2p_4(acc + b, r0_b + sb, r1_b + sb, len,
                                       T(w0 * run.gx), T(w1 * run.gx), T(w0 * run.fx), T(w1 * run.fx));
                        } else {
                            for (std::size_t x = b; x < e; ++x) {
                                const std::size_t i0 = lx0[x], i1 = lx1[x];
                                const double gx = gxp[x], fx = fxp[x];
                                T val = 0;
                                val += T(w0 * gx) * r0_b[i0]; val += T(w1 * gx) * r1_b[i0];
                                val += T(w0 * fx) * r0_b[i1]; val += T(w1 * fx) * r1_b[i1];
                                acc[x] += val;
                            }
                        }
                    }
                }
            }
            for (std::size_t x = 0; x < nx; ++x) acc[x] /= T(samples);
        }
    }
    require(all_finite(output.data(), output.size()), "transform produced nonfinite values");
    v.swap(output);
}
} // namespace motion_blur_detail
template<class T> inline void channel_apply(const MotionBlur& t,std::vector<T>& v,const Grid& g,const ChannelPlan& p) {
    const auto kernel = make_kernel(t, p);
    if (g.shape.size() == 3) motion_blur_detail::apply_channel<3>(v, g, kernel);
    else motion_blur_detail::apply_channel<2>(v, g, kernel);
}
inline void apply(const MotionBlur& t,Sample& s,const Parameters& p) { volume_detail::apply_checked_channels(t,s,p); }
} // namespace vcr::transforms
