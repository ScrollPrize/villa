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
            for (int a = 0; a < n_angles; ++a) {
                const float t = x * cs[a] + y * sn[a] + p.rot_center;
                const float g = p.fan[interp_core::fan_column(t, p.n_fan)];
                acc += interp_core::sample_row<K>(sino + static_cast<std::size_t>(a) * n_det, n_det, (t + g * (x * sn[a] - y * cs[a])) * p.u_scale);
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
// backproject_k transposed: each angle's row (one thread each: no two threads add into one row) gathers what every
// computed pixel spreads onto the taps it reads, at the position backproject_k computes for it, by the same expressions
template <int K>
void backproject_adjoint_k(const float* slice, const std::vector<float>& cs, const std::vector<float>& sn, float* sino,
                           int n_angles, int n_det, int ny, int nx, const BackprojectParams& p, float c, float r) {
    // the computed pixels, row by row: [x_lo, x_hi) of each slice row (several spans with tiles)
    struct Span { int iy, x_lo, x_hi; };
    std::vector<Span> spans;
    if (p.tiles) {
        const BackprojectTiles t(ny, nx, p.x0, p.y0);
        for (int i = 0; i < p.n_tiles; ++i) {
            const int tx = p.tiles[i] % t.ntx, ty = p.tiles[i] / t.ntx;
            for (int iy = t.y_lo(ty); iy < t.y_hi(ty); ++iy) spans.push_back({iy, t.x_lo(tx), t.x_hi(tx)});
        }
    } else {
        for (int iy = 0; iy < ny; ++iy) spans.push_back({iy, 0, nx});
    }
    const int T = interp_core::tap_count<K>();
#pragma omp parallel for schedule(dynamic, 4)
    for (int a = 0; a < n_angles; ++a) {
        float* row = sino + static_cast<std::size_t>(a) * n_det;
        std::fill(row, row + n_det, 0.f);
        for (const Span& s : spans) {
            const float y = static_cast<float>(s.iy + p.y0) - c;
            for (int ix = s.x_lo; ix < s.x_hi; ++ix) {
                const float v = slice[static_cast<std::size_t>(s.iy) * nx + ix];
                if (v == 0.f) continue;
                const float x = static_cast<float>(ix + p.x0) - c;
                if (p.clip_outer_circle && x * x + y * y > r * r) continue;
                float u;
                if (p.fan) {
                    const float t = x * cs[a] + y * sn[a] + p.rot_center;
                    const float g = p.fan[interp_core::fan_column(t, p.n_fan)];
                    u = (t + g * (x * sn[a] - y * cs[a])) * p.u_scale;
                } else {
                    u = (x * cs[a] + y * sn[a] + p.rot_center) * p.u_scale;
                }
                if (!(u >= interp_core::reach_lo<K>() && u < static_cast<float>(n_det) + interp_core::reach_hi<K>())) continue;
                const float fu = std::floor(u);
                const int j = static_cast<int>(fu) + interp_core::tap_lo<K>();
                float wt[6];
                interp_core::tap_weights<K>(u - fu, wt);
                const float vs = v * p.scale;
                for (int t = 0; t < T; ++t)
                    if (j + t >= 0 && j + t < n_det) row[j + t] += vs * wt[t];
            }
        }
    }
}
}  // namespace

void backproject_adjoint(const float* slice, const float* angles, float* sino, int n_angles, int n_det,
                         int ny, int nx, const BackprojectParams& p) {
    if (p.fan && p.n_fan < 1) throw Error("backproject_adjoint: a fan without columns");
    const float c = p.center >= 0.f ? p.center : 0.5f * static_cast<float>(std::max(nx, ny) - 1);
    const float r = p.clip_radius >= 0.f ? p.clip_radius : c;
    std::vector<float> cs(n_angles), sn(n_angles);
    for (int a = 0; a < n_angles; ++a) {
        cs[a] = std::cos(angles[a]);
        sn[a] = std::sin(angles[a]);
    }
    interp_core::dispatch_interp(p.interp, "backproject_adjoint", [&](auto k) {
        backproject_adjoint_k<decltype(k)::value>(slice, cs, sn, sino, n_angles, n_det, ny, nx, p, c, r);
    });
}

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
