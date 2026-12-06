#include <algorithm>
#include <cmath>
#include <vector>

#include "common/interp_core.hpp"
#include "vc_tomography/kernels.hpp"

namespace vc_tomography {

int interp_from_name(const std::string& name) {
    using namespace interp_core;
    return named(name, {Linear, Cubic, Lanczos3, BSpline3, BSpline5}, "the interpolation");
}

namespace cpu {

namespace {
template <int K>
void backproject_k(const float* sino, const std::vector<float>& cs, const std::vector<float>& sn, float* slice,
                   int n_angles, int n_det, int ny, int nx, const BackprojectParams& p, float c, float r) {
    auto pixel = [&](int iy, int ix) {
        const float y = static_cast<float>(iy + p.y0) - c, x = static_cast<float>(ix + p.x0) - c;
        float acc = 0.f;
        if (p.clip_outer_circle && x * x + y * y > r * r) {
        } else if (p.fan) {   // a diverging beam (BackprojectParams::fan)
            const int stride = p.fan_group_rows > 0 ? p.fan_group_rows : n_angles;
            for (int first = 0; first < n_angles; first += stride) {
                const float* fan = p.fan + static_cast<std::size_t>(first / stride) * p.n_fan;
                const int end = std::min(first + stride, n_angles);
                for (int a = first; a < end; ++a) {
                    const float t = x * cs[a] + y * sn[a] + p.rot_center;
                    const float g = fan[interp_core::fan_column(t, p.n_fan)];
                    acc += interp_core::sample_row<K>(sino + static_cast<std::size_t>(a) * n_det, n_det, (t + g * (x * sn[a] - y * cs[a])) * p.u_scale);
                }
            }
        } else {
            for (int a = 0; a < n_angles; ++a)
                acc += interp_core::sample_row<K>(sino + static_cast<std::size_t>(a) * n_det, n_det,
                                                  (x * cs[a] + y * sn[a] + p.rot_center) * p.u_scale);
        }
        slice[static_cast<std::size_t>(iy) * nx + ix] = acc * p.scale;
    };
    if (p.tiles) {   // the listed tiles; the rest of the slice is 0
        const BackprojectTiles t(ny, nx, p.x0, p.y0);
        std::fill(slice, slice + static_cast<std::size_t>(ny) * nx, 0.f);
#pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < p.n_tiles; ++i) {
            const int tx = p.tiles[i] % t.ntx, ty = p.tiles[i] / t.ntx;
            for (int iy = t.y_lo(ty); iy < t.y_hi(ty); ++iy)
                for (int ix = t.x_lo(tx); ix < t.x_hi(tx); ++ix) pixel(iy, ix);
        }
        return;
    }
#pragma omp parallel for schedule(dynamic, 4)
    for (int iy = 0; iy < ny; ++iy)
        for (int ix = 0; ix < nx; ++ix) pixel(iy, ix);
}
}  // namespace

void backproject(const float* sino, const float* angles, float* slice, int n_angles, int n_det,
                 int ny, int nx, const BackprojectParams& p) {
    if (p.fan && p.n_fan < 1) throw Error("backproject: a fan without columns");
    const float c = p.center >= 0.f ? p.center : 0.5f * static_cast<float>(std::max(nx, ny) - 1);
    const float r = p.clip_radius >= 0.f ? p.clip_radius : c;
    std::vector<float> cs(n_angles), sn(n_angles);
    for (int a = 0; a < n_angles; ++a) {
        cs[a] = std::cos(angles[a]);
        sn[a] = std::sin(angles[a]);
    }
    interp_core::dispatch_interp(p.interp, "backproject", [&](auto k) {
        backproject_k<decltype(k)::value>(sino, cs, sn, slice, n_angles, n_det, ny, nx, p, c, r);
    });
}

}  // namespace cpu
}  // namespace vc_tomography
