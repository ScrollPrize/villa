#pragma once
#include "common/device_array.hpp"
#include "common/gaussian_core.hpp"
#include <Eigen/Core>

namespace vc_tomography::projection::kernel::gauss {
// Optional warm start in the original fit coordinates. Retaining the
// original seed keeps position and shape limits fixed over geometry trials.
GaussianResult fit(std::span<const JointScan>, std::span<const Gaussian>, const GaussianOptions&,
                   std::vector<double>& parameters, int column_lag = 0);

using Matrix = Eigen::Matrix3d;
using Point = Eigen::Vector3d;
using detail::Array;
void convert(Device device, const Sum* sums, float* out, std::size_t size, double unit);

inline Matrix lower(const double* l) {
    Matrix a;
    a << l[0], 0, 0, l[1], l[2], 0, l[3], l[4], l[5];
    return a;
}
inline void pack(double* l, const Matrix& a) {
    l[0] = a(0,0); l[1] = a(1,0); l[2] = a(1,1);
    l[3] = a(2,0); l[4] = a(2,1); l[5] = a(2,2);
}

// Chain a gradient back to the bounded fit coordinates. The frame is
// L0^T for raw component coordinates, or (L^-1 L0)^T for local moments.
inline void fit_gradient(const GaussianOptions& opt, const double* b, const double* x,
                         const Matrix& t, const double* a, double* deriv) {
    deriv[0] = a[0] * (opt.positive ? b[0]*(1 + .5*x[0]) : opt.peak_scale);
    Eigen::Map<Point>(deriv + 1) = t * Eigen::Map<const Point>(a + 1);
    pack(deriv + 4, t * lower(a + 4));
    for (int j = 1; j < 10; ++j) {
        const double f = std::tanh(x[j]);
        deriv[j] *= (j < 4 ? opt.position_limit : opt.shape_limit) * (1 - f*f);
        if (j == 4 || j == 6 || j == 9) deriv[j] *= std::exp(opt.shape_limit * f);
    }
}

inline void check(std::span<const Gaussian> components, double cutoff) {
    if (components.empty() || components.size() > INT_MAX / 10)
        throw Error("expected a nonempty Gaussian table with at most INT_MAX/10 components");
    if (!(cutoff >= 0 && std::isfinite(cutoff))) throw Error("invalid Gaussian cutoff");
    for (const auto& g : components) {
        for (double x : g.v) if (!std::isfinite(x)) throw Error("non-finite Gaussian parameter");
        if (g.v[4] <= 0 || g.v[6] <= 0 || g.v[9] <= 0) throw Error("Gaussian L must have a positive diagonal");
    }
}

// An upper bound on the absolute line sum follows from ||L||_2 <= ||L||_F.
// Average over subrays before accumulating, keeping a bit for rounding.
struct Mixture {
    explicit Mixture(Device d) : device(d) {}
    Device device;
    std::vector<Component> host;
    Array<Component> data{device};
    double peaks = 0, paths = 0;
    void set(std::span<const Gaussian> x) {
        peaks = paths = 0;
        host.resize(x.size());
        for (std::size_t i = 0; i < x.size(); ++i) {
            auto& c = host[i];
            c.g = x[i];
            const Matrix l = lower(c.g.v + 4);
            const Matrix inv = l.triangularView<Eigen::Lower>().solve(Matrix::Identity());
            if (!inv.allFinite()) throw Error("singular Gaussian shape");
            pack(c.inverse, inv);
            peaks += std::abs(c.g.v[0]);
            paths += std::abs(c.g.v[0]) * l.norm();
        }
        data.put(host.data(), host.size());
    }
    static double unit(double bound) {
        if (!(bound <= std::numeric_limits<float>::max())) throw Error("Gaussian amplitude out of range");
        return bound ? std::max(bound * 0x1p-62, std::numeric_limits<double>::min()) : 1.;
    }
    void add_gradient(std::span<const Gaussian> moments, int parts, std::span<Gaussian> gradient) const {
        for (std::size_t i = 0; i < host.size(); ++i) {
            Gaussian sum{};
            for (int p = 0; p < parts; ++p)
                for (int j = 0; j < 10; ++j) sum.v[j] += moments[i*parts+p].v[j];
            auto* out = gradient[i].v;
            out[0] += sum.v[0];
            const Matrix chain = host[i].g.v[0] * lower(host[i].inverse).transpose();
            Eigen::Map<Point>(out + 1) += chain * Eigen::Map<const Point>(sum.v + 1);
            const Matrix second = lower(sum.v + 4).selfadjointView<Eigen::Lower>();
            pack(out + 4, lower(out + 4) + chain * second);
        }
    }
};

}  // namespace vc_tomography::projection::kernel::gauss
