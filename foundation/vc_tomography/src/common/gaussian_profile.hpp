#pragma once
#include "common/gaussian_core.hpp"

namespace vc_tomography::projection::kernel::gauss {

// One Jacobian row per measured pixel. Moments give derivatives for local
// coordinates c + L*u, L*(I+B) with B lower triangular. The two scaling
// factors in the direction derivative are the physical length of the ray
// and the conditional width of the Gaussian along it.
HR_HD Vector pull(const Component& c, Vector v) {
    const auto* m = c.inverse;
    return {m[0]*v.x + m[1]*v.y + m[3]*v.z, m[2]*v.y + m[4]*v.z, m[5]*v.z};
}
HR_HD void differentiate_line(const Component& c, const Ray& r, Vector spacing, double length,
                              double cutoff, Differential& out, Gaussian& object) {
    const Vector ds{r.d[0]*spacing.x, r.d[1]*spacing.y, r.d[2]*spacing.z};
    const double step2 = ds.norm2();
    const auto a = line_moments(c, vec(r.p) - vec(c.g.v+1), vec(r.d), step2, cutoff);
    if (!a.value) return;
    const double peak = length * a.value, value = peak * c.g.v[0];
    accumulate_moments(object, value, a.h, a.d, a.inv);
    object.v[0] = peak;
    out.value += value;
    const Vector gc = pull(c, a.h) * value;
    const Vector gd = gc * a.along - pull(c, a.d) * (value * a.inv)
                    + Vector{ds.x*spacing.x, ds.y*spacing.y, ds.z*spacing.z} * (value / step2);
    out.gradient.p[0] -= gc.x; out.gradient.p[1] -= gc.y; out.gradient.p[2] -= gc.z;
    out.gradient.d[0] += gd.x; out.gradient.d[1] += gd.y; out.gradient.d[2] += gd.z;
}

struct Profile {
    Rays rays;
    Lattice grid;
    const float* background;
    const Component* components;
    double cutoff;
    std::size_t first, pixels, count;
    Differential* lines;  // pixel-major subrays
    double* object;  // column-major, one column per local degree of freedom
    HR_HD void operator()(std::size_t i) const {
        const int samples = rays.across * rays.along;
        const auto spacing = vec(grid.spacing);
        for (int k = 0; k < samples; ++k) {
            const Ray r = subray(rays, first+i, k);
            Differential f{};
            if (background) f.value = trace<false, true>(grid, r, background, nullptr, 0., &f.gradient);
            for (std::size_t j = 0; j < count; ++j) {
                Gaussian m{};
                differentiate_line(components[j], r, spacing, sqrt_tau * grid.unit, cutoff, f, m);
                for (int l = 0; l < 10; ++l) {
                    double& v = object[(10*j+l)*pixels+i];
                    v = (k ? v : 0.) + m.v[l] / samples;
                }
            }
            lines[i*samples+k] = f;
        }
    }
};

#ifdef VC_TOMOGRAPHY_WITH_CUDA
namespace cuda { void run(Profile, std::size_t); }
#endif
}  // namespace vc_tomography::projection::kernel::gauss
