#pragma once
#include "../ops/zoom_blur.hpp"
#include "../shared/voxel_transform.hpp"
namespace vcr::transforms {
inline ChannelPlan channel_parameters(const ZoomBlur& t,const Array& a,Random& r) {
    volume_detail::require_image(a);ChannelPlan p;
    double strength=draw(t.strength,r);require(strength>=0 && strength<=64 && t.samples>=2 && t.samples<=256,"invalid zoom strength or samples");auto center=volume_detail::relative_center(t.center,a.shape.size()-1);p.values={strength};p.values.insert(p.values.end(),center.begin(),center.end());
    p.seed=r.next();return p;
}
struct ZoomBlurKernel {
    double strength,center[3];int samples;
    template<class T,int D> VCR_HD T operator()(const T* v,std::size_t i,const volume_detail::ChannelContextT<T,D>& c) const {
        using namespace volume_detail;
        if(strength==0)return v[i];T sum=0;for(int j=0;j<samples;++j){double q[3],factor=1+strength*double(j)/(samples-1);for(int a=0;a<D;++a){double origin=center[a]*(c.grid.n[a]-1);q[a]=origin+(double(c.grid.coord(i,a))-origin)/factor;}sum+=interpolate(v,c.grid,q);}return sum/samples;
    }
};
inline ZoomBlurKernel make_kernel(const ZoomBlur& t,const ChannelPlan& p) { return {p.values[0],{p.values[1],p.values[2],p.values[3]},t.samples}; }
namespace zoom_blur_detail {
template<class T> inline bool all_finite(const T* values, std::size_t n) {
    using Bits = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
    constexpr Bits exponent = sizeof(T) == 4 ? Bits(0x7f800000u) : Bits(UINT64_C(0x7ff0000000000000));
    Bits invalid = 0;
    for (std::size_t i = 0; i < n; ++i)
        invalid |= Bits((std::bit_cast<Bits>(values[i]) & exponent) == exponent);
    return invalid == 0;
}
struct AxisTap { std::size_t i0, i1; double g, f; };
template<class T> VCR_TARGET_CLONES inline void accum_zoom_3d(
    T* __restrict acc, const T* __restrict r0, const T* __restrict r1,
    const T* __restrict r2, const T* __restrict r3,
    const std::size_t* __restrict lx0, const std::size_t* __restrict lx1,
    const double* __restrict gxp, const double* __restrict fxp,
    std::size_t nx, double w0, double w1, double w2, double w3) {
    std::size_t x = 0;
    for (; x + 4 <= nx; x += 4) {
        const std::size_t a0 = lx0[x], a1 = lx0[x + 1], a2 = lx0[x + 2], a3 = lx0[x + 3];
        const std::size_t b0 = lx1[x], b1 = lx1[x + 1], b2 = lx1[x + 2], b3 = lx1[x + 3];
        const double g0 = gxp[x], g1 = gxp[x + 1], g2 = gxp[x + 2], g3 = gxp[x + 3];
        const double f0 = fxp[x], f1 = fxp[x + 1], f2 = fxp[x + 2], f3 = fxp[x + 3];
        T v0 = 0, v1 = 0, v2 = 0, v3 = 0;
        v0 += T(w0 * g0) * r0[a0]; v1 += T(w0 * g1) * r0[a1]; v2 += T(w0 * g2) * r0[a2]; v3 += T(w0 * g3) * r0[a3];
        v0 += T(w1 * g0) * r1[a0]; v1 += T(w1 * g1) * r1[a1]; v2 += T(w1 * g2) * r1[a2]; v3 += T(w1 * g3) * r1[a3];
        v0 += T(w2 * g0) * r2[a0]; v1 += T(w2 * g1) * r2[a1]; v2 += T(w2 * g2) * r2[a2]; v3 += T(w2 * g3) * r2[a3];
        v0 += T(w3 * g0) * r3[a0]; v1 += T(w3 * g1) * r3[a1]; v2 += T(w3 * g2) * r3[a2]; v3 += T(w3 * g3) * r3[a3];
        v0 += T(w0 * f0) * r0[b0]; v1 += T(w0 * f1) * r0[b1]; v2 += T(w0 * f2) * r0[b2]; v3 += T(w0 * f3) * r0[b3];
        v0 += T(w1 * f0) * r1[b0]; v1 += T(w1 * f1) * r1[b1]; v2 += T(w1 * f2) * r1[b2]; v3 += T(w1 * f3) * r1[b3];
        v0 += T(w2 * f0) * r2[b0]; v1 += T(w2 * f1) * r2[b1]; v2 += T(w2 * f2) * r2[b2]; v3 += T(w2 * f3) * r2[b3];
        v0 += T(w3 * f0) * r3[b0]; v1 += T(w3 * f1) * r3[b1]; v2 += T(w3 * f2) * r3[b2]; v3 += T(w3 * f3) * r3[b3];
        acc[x] += v0; acc[x + 1] += v1; acc[x + 2] += v2; acc[x + 3] += v3;
    }
    for (; x < nx; ++x) {
        const std::size_t i0 = lx0[x], i1 = lx1[x];
        const double gx = gxp[x], fx = fxp[x];
        T val = 0;
        val += T(w0 * gx) * r0[i0]; val += T(w1 * gx) * r1[i0];
        val += T(w2 * gx) * r2[i0]; val += T(w3 * gx) * r3[i0];
        val += T(w0 * fx) * r0[i1]; val += T(w1 * fx) * r1[i1];
        val += T(w2 * fx) * r2[i1]; val += T(w3 * fx) * r3[i1];
        acc[x] += val;
    }
}
template<class T> VCR_TARGET_CLONES inline void accum_zoom_2p(
    T* __restrict acc, const T* __restrict r0, const T* __restrict r1,
    const std::size_t* __restrict lx0, const std::size_t* __restrict lx1,
    const double* __restrict gxp, const double* __restrict fxp,
    std::size_t nx, double w0, double w1) {
    std::size_t x = 0;
    for (; x + 4 <= nx; x += 4) {
        const std::size_t a0 = lx0[x], a1 = lx0[x + 1], a2 = lx0[x + 2], a3 = lx0[x + 3];
        const std::size_t b0 = lx1[x], b1 = lx1[x + 1], b2 = lx1[x + 2], b3 = lx1[x + 3];
        const double g0 = gxp[x], g1 = gxp[x + 1], g2 = gxp[x + 2], g3 = gxp[x + 3];
        const double f0 = fxp[x], f1 = fxp[x + 1], f2 = fxp[x + 2], f3 = fxp[x + 3];
        T v0 = 0, v1 = 0, v2 = 0, v3 = 0;
        v0 += T(w0 * g0) * r0[a0]; v1 += T(w0 * g1) * r0[a1]; v2 += T(w0 * g2) * r0[a2]; v3 += T(w0 * g3) * r0[a3];
        v0 += T(w1 * g0) * r1[a0]; v1 += T(w1 * g1) * r1[a1]; v2 += T(w1 * g2) * r1[a2]; v3 += T(w1 * g3) * r1[a3];
        v0 += T(w0 * f0) * r0[b0]; v1 += T(w0 * f1) * r0[b1]; v2 += T(w0 * f2) * r0[b2]; v3 += T(w0 * f3) * r0[b3];
        v0 += T(w1 * f0) * r1[b0]; v1 += T(w1 * f1) * r1[b1]; v2 += T(w1 * f2) * r1[b2]; v3 += T(w1 * f3) * r1[b3];
        acc[x] += v0; acc[x + 1] += v1; acc[x + 2] += v2; acc[x + 3] += v3;
    }
    for (; x < nx; ++x) {
        const std::size_t i0 = lx0[x], i1 = lx1[x];
        const double gx = gxp[x], fx = fxp[x];
        T val = 0;
        val += T(w0 * gx) * r0[i0]; val += T(w1 * gx) * r1[i0];
        val += T(w0 * fx) * r0[i1]; val += T(w1 * fx) * r1[i1];
        acc[x] += val;
    }
}
template<class T> VCR_TARGET_CLONES inline void accum_zoom_1p(
    T* __restrict acc, const T* __restrict r0,
    const std::size_t* __restrict lx0, const std::size_t* __restrict lx1,
    const double* __restrict gxp, const double* __restrict fxp,
    std::size_t nx, double w0) {
    for (std::size_t x = 0; x < nx; ++x) {
        T val = 0;
        val += T(w0 * gxp[x]) * r0[lx0[x]];
        val += T(w0 * fxp[x]) * r0[lx1[x]];
        acc[x] += val;
    }
}
template<int D, class T>
inline void apply_channel(std::vector<T>& v, const Grid& g, const ZoomBlurKernel& k) {
    if (k.strength == 0) {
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

    std::vector<double> factors(ns);
    for (int j = 0; j < samples; ++j) factors[std::size_t(j)] = 1.0 + k.strength * double(j) / (samples - 1);
    const double orig_z = D == 3 ? k.center[0] * double(nz - 1) : 0.0;
    const double orig_y = k.center[D - 2] * double(ny - 1);
    const double orig_x = k.center[D - 1] * double(nx - 1);

    std::vector<AxisTap> ztab(D == 3 ? nz * ns : 1);
    std::vector<AxisTap> ytab(ny * ns);
    if constexpr (D == 3) {
        for (std::size_t z = 0; z < nz; ++z)
            for (std::size_t jj = 0; jj < ns; ++jj) {
                const double q = orig_z + (double(z) - orig_z) / factors[jj];
                const double c = q < 0.0 ? 0.0 : (q > max_z ? max_z : q);
                std::int64_t lo; double f; sampling::splitCoordinate(c, 0, lo, f);
                ztab[z * ns + jj] = {
                    std::size_t(lo) * ny * nx,
                    std::size_t(lo + 1 < uz_lim ? lo + 1 : uz_lim) * ny * nx,
                    1.0 - f, f
                };
            }
    }
    for (std::size_t y = 0; y < ny; ++y)
        for (std::size_t jj = 0; jj < ns; ++jj) {
            const double q = orig_y + (double(y) - orig_y) / factors[jj];
            const double c = q < 0.0 ? 0.0 : (q > max_y ? max_y : q);
            std::int64_t lo; double f; sampling::splitCoordinate(c, 0, lo, f);
            ytab[y * ns + jj] = {
                std::size_t(lo) * nx,
                std::size_t(lo + 1 < uy_lim ? lo + 1 : uy_lim) * nx,
                1.0 - f, f
            };
        }

    std::vector<std::size_t> lx0_buf(ns * nx), lx1_buf(ns * nx);
    std::vector<double> gx_buf(ns * nx), fx_buf(ns * nx);
    bool j0_x_identity = finite_src;
    for (std::size_t jj = 0; jj < ns; ++jj) {
        auto* lx0 = lx0_buf.data() + jj * nx;
        auto* lx1 = lx1_buf.data() + jj * nx;
        auto* gx = gx_buf.data() + jj * nx;
        auto* fx = fx_buf.data() + jj * nx;
        const double fac = factors[jj];
        for (std::size_t x = 0; x < nx; ++x) {
            const double qx = orig_x + (double(x) - orig_x) / fac;
            const double cx = qx < 0.0 ? 0.0 : (qx > max_x ? max_x : qx);
            std::int64_t lo; double f; sampling::splitCoordinate(cx, 0, lo, f);
            lx0[x] = std::size_t(lo);
            lx1[x] = std::size_t(lo + 1 < ux_lim ? lo + 1 : ux_lim);
            gx[x] = 1.0 - f; fx[x] = f;
            if (jj == 0 && (lx0[x] != x || f != 0.0)) j0_x_identity = false;
        }
    }

    std::vector<T> output(v.size());
    const T* __restrict src = v.data();
    for (std::size_t z = 0; z < nz; ++z) {
        for (std::size_t y = 0; y < ny; ++y) {
            T* __restrict acc = output.data() + (z * ny + y) * nx;
            const AxisTap* yt = ytab.data() + y * ns;
            // For j == 0 (factor == 1), skip interpolation only when origin + (coord - origin)
            // rounds identically to coord across all axes (true for exact dyadic centers like 0.5).
            const bool j0_id = j0_x_identity &&
                yt[0].i0 == y * nx && yt[0].f == 0.0 &&
                (D == 2 || (ztab[z * ns].i0 == z * ny * nx && ztab[z * ns].f == 0.0));
            std::size_t j_start = 0;
            if (j0_id) {
                const T* __restrict row = src + (z * ny + y) * nx;
                for (std::size_t x = 0; x < nx; ++x) acc[x] = T(0) + row[x];
                j_start = 1;
            } else {
                std::fill_n(acc, nx, T(0));
            }
            for (std::size_t jj = j_start; jj < ns; ++jj) {
                const std::size_t* lx0 = lx0_buf.data() + jj * nx;
                const std::size_t* lx1 = lx1_buf.data() + jj * nx;
                const double* gxp = gx_buf.data() + jj * nx;
                const double* fxp = fx_buf.data() + jj * nx;
                if constexpr (D == 3) {
                    const AxisTap& za = ztab[z * ns + jj];
                    const AxisTap& ya = yt[jj];
                    const double w0 = za.g * ya.g, w1 = za.f * ya.g, w2 = za.g * ya.f, w3 = za.f * ya.f;
                    const T* r0 = src + za.i0 + ya.i0;
                    const T* r1 = src + za.i1 + ya.i0;
                    const T* r2 = src + za.i0 + ya.i1;
                    const T* r3 = src + za.i1 + ya.i1;
                    if (finite_src && w1 == 0.0 && w2 == 0.0 && w3 == 0.0)
                        accum_zoom_1p(acc, r0, lx0, lx1, gxp, fxp, nx, w0);
                    else if (finite_src && w1 == 0.0 && w3 == 0.0)
                        accum_zoom_2p(acc, r0, r2, lx0, lx1, gxp, fxp, nx, w0, w2);
                    else if (finite_src && w2 == 0.0 && w3 == 0.0)
                        accum_zoom_2p(acc, r0, r1, lx0, lx1, gxp, fxp, nx, w0, w1);
                    else
                        accum_zoom_3d(acc, r0, r1, r2, r3, lx0, lx1, gxp, fxp, nx, w0, w1, w2, w3);
                } else {
                    const AxisTap& ya = yt[jj];
                    const double w0 = ya.g, w1 = ya.f;
                    const T* r0 = src + ya.i0;
                    const T* r1 = src + ya.i1;
                    if (finite_src && w1 == 0.0)
                        accum_zoom_1p(acc, r0, lx0, lx1, gxp, fxp, nx, w0);
                    else
                        accum_zoom_2p(acc, r0, r1, lx0, lx1, gxp, fxp, nx, w0, w1);
                }
            }
            for (std::size_t x = 0; x < nx; ++x) acc[x] /= T(samples);
        }
    }
    require(all_finite(output.data(), output.size()), "transform produced nonfinite values");
    v.swap(output);
}
} // namespace zoom_blur_detail
template<class T> inline void channel_apply(const ZoomBlur& t,std::vector<T>& v,const Grid& g,const ChannelPlan& p) {
    const auto kernel = make_kernel(t, p);
    if (g.shape.size() == 3) zoom_blur_detail::apply_channel<3>(v, g, kernel);
    else zoom_blur_detail::apply_channel<2>(v, g, kernel);
}
inline void apply(const ZoomBlur& t,Sample& s,const Parameters& p) { volume_detail::apply_checked_channels(t,s,p); }
} // namespace vcr::transforms
