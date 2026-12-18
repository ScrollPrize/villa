#include "vc_tomography/gaussians.hpp"
#include "common/gaussian_core.hpp"
#include "core/projector_stack.hpp"
#include "calibration/ceres_support.hpp"
#include "cpu/each.hpp"
#include <Eigen/Core>
#include <ceres/gradient_problem.h>
#include <exception>

namespace vc_tomography::projection {
namespace kernel::gauss {
namespace cpu {
template<class F>
void run(F f, std::size_t n) { vc_tomography::cpu::each(n, f); }
void moments(Projection p, std::size_t count, int parts, Gaussian* out) {
    vc_tomography::cpu::each(count * parts, [&](std::size_t i) {
        const auto& c = p.components[i / parts];
        Gaussian m{};
        for (auto j = i % parts; j < p.rows; j += parts) p.row<true>(c, j, m);
        out[i] = m;
    });
}
}  // namespace cpu

using Matrix = Eigen::Matrix3d;
using Point = Eigen::Vector3d;
using detail::Array;

static Matrix lower(const double* l) {
    Matrix a;
    a << l[0], 0, 0, l[1], l[2], 0, l[3], l[4], l[5];
    return a;
}
static void pack(double* l, const Matrix& a) {
    l[0] = a(0,0); l[1] = a(1,0); l[2] = a(1,1);
    l[3] = a(2,0); l[4] = a(2,1); l[5] = a(2,2);
}

static void check(std::span<const Gaussian> components, double cutoff) {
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

static void convert(Device device, const Sum* sums, float* out, std::size_t size, double unit) {
    if (device == Device::CPU) kernel::cpu::fixed_to_float(sums, out, size, unit);
#ifdef VC_TOMOGRAPHY_WITH_CUDA
    else kernel::cuda::fixed_to_float(sums, out, size, unit);
#endif
}
static std::vector<float> readback(Device device, const Sum* sums, double unit, std::size_t size) {
    std::vector<float> result(size);
    staged(device, [&](float* out) { convert(device, sums, out, size, unit); }, from_device(result.data(), size));
    return result;
}

static Render sample(const Grid& grid, Mixture& m, Array<Sum>& sums, double cutoff) {
    sums.zero(grid.voxels());
    Render f{m.data.data(), grid.shape[2], grid.shape[1], grid.shape[0], Mixture::unit(m.peaks), cutoff, sums.data()};
    VC_TOMOGRAPHY_ON(m.device, run, f, m.host.size());
    return f;
}

// For large fields, differentiate through one sampled volume shared by
// the plans. Reuse the voxel solver's forward and transpose, then visit
// only the voxels inside each component's support for its derivatives.
class Sampled {
  public:
    Sampled(std::span<const JointScan> scans, double limit)
        : device(scans.front().plan.device()), grid(scans.front().plan.grid()), plan(scans),
          cutoff(limit), pixels(check_scans(scans)), lanes(std::min<std::size_t>(16384, pixels)), costs(lanes) {
        for (const auto& s : scans)
            if (s.plan.grid().slab_origins.size() > 1) throw Error("sampled Gaussians require a contiguous grid");
        volume.ensure(grid.voxels());
        target.ensure(pixels);
        prediction.ensure(pixels);
        partial.ensure(lanes);
        put_scans(scans, pixels, [&](std::size_t i, const float* y, const float* w, std::size_t n) {
            target.put_at(i, y, n);
            if (w) {
                if (!i) weight.ensure(pixels);
                weight.put_at(i, w, n);
            }
        });
    }
    double evaluate(Mixture& m, std::span<Gaussian> gradient) {
        auto render = sample(grid, m, sums, cutoff);
        convert(device, sums.data(), volume.data(), grid.voxels(), render.unit);
        plan.forward(volume.data(), prediction.data());
        Residual residual{nullptr, 0, target.data(), weight.data(), nullptr, partial.data(), pixels, lanes, prediction.data()};
        VC_TOMOGRAPHY_ON(device, run, residual, lanes);
        if (!gradient.empty()) {
            plan.adjoint(prediction.data(), volume.data());
            moments.ensure(gradient.size());
            render.derivative = volume.data();
            render.moments = moments.data();
            VC_TOMOGRAPHY_ON(device, run, render, gradient.size());
            values.resize(gradient.size());
            moments.get(values.data(), values.size());
            m.add_gradient(values, 1, gradient);
        }
        partial.get(costs.data(), lanes);
        return std::accumulate(costs.begin(), costs.end(), 0.);
    }
  private:
    Device device;
    const Grid& grid;
    Stacked plan;
    double cutoff;
    std::size_t pixels, lanes;
    std::vector<double> costs;
    std::vector<Gaussian> values;
    Array<Sum> sums{device};
    Array<float> volume{device}, target{device}, weight{device}, prediction{device};
    Array<double> partial{device};
    Array<Gaussian> moments{device};
};

// A training block keeps its rays, data and residual on the device across
// line searches. Only the component table, moments and scalar costs move.
class Block {
  public:
    Block(const Projector& plan, double cutoff, bool cached_float = false, bool footprint = false) : device(plan.device()), pixels(plan.pixels()) {
        const auto& grid = plan.grid();
        p.rays = GaussianAccess::rays(plan);
        p.rows = pixels / p.rays.cols * p.rays.along;
        p.spacing = vec(grid.spacing.data());
        p.length = sqrt_tau * grid.length_unit / (p.rays.along * p.rays.across);
        p.cutoff = cutoff;
        if (footprint) {
            if (cached_float || !cutoff)
                throw Error("footprint requires a positive cutoff and cannot use cached_float");
            const std::size_t samples = p.rays.along * p.rays.across;
            if (pixels > PTRDIFF_MAX / sizeof(Site) / samples) throw Error("Gaussian footprint cache too large");
            sites.ensure(pixels * samples);
            p.sites = sites.data();
        }
        if (cached_float) {
            const std::size_t samples = p.rays.along * p.rays.across;
            if (pixels > PTRDIFF_MAX / sizeof(LocalRay) / samples) throw Error("Gaussian ray cache too large");
            p.origin = {.5 * (grid.shape[2]-1), .5 * (grid.shape[1]-1), .5 * (grid.shape[0]-1)};
            lines.ensure(pixels * samples);
            p.lines = lines.data();
            Cache f{p.rays, p.spacing, p.origin, lines.data()};
            VC_TOMOGRAPHY_ON(device, run, f, pixels * samples);
        }
        bound = sqrt_tau * grid.length_unit * std::max({std::abs(p.spacing.x), std::abs(p.spacing.y), std::abs(p.spacing.z)});
        if (cutoff) {
            frames.ensure(p.rows);
            p.frames = frames.data();
            VC_TOMOGRAPHY_ON(device, run, Prepare{p.rays, frames.data(), sites.data(), p.spacing}, p.rows);
        }
    }
    void load(const JointScan& scan) {
        const bool weighted = !scan.weights.empty() || scan.weight != 1;
        target.ensure(pixels);
        if (weighted) weight.ensure(pixels);
        std::vector<float> buffer(weighted ? std::min<std::size_t>(pixels, 1 << 20) : 0);
        put_scan(scan, buffer, [&](std::size_t i, const float* y, const float* w, std::size_t n) {
            target.put_at(i, y, n);
            if (w) weight.put_at(i, w, n);
        });
        error.ensure(pixels);
        p.error = error.data();
    }
    void forward(Mixture& m) {
        if (m.host.size() > PTRDIFF_MAX / p.rows) throw Error("Gaussian projection too large");
        p.components = m.data.data();
        p.unit = Mixture::unit(m.paths * bound);
        sums.zero(pixels);
        p.sums = sums.data();
        VC_TOMOGRAPHY_ON(device, run, Forward{p}, m.host.size() * p.rows);
    }
    std::vector<float> result() const { return readback(device, p.sums, p.unit, pixels); }
    double evaluate(Mixture& m, std::span<Gaussian> gradient) {
        forward(m);
        const std::size_t lanes = std::min<std::size_t>(16384, pixels);
        partial.ensure(lanes);
        Residual f{p.sums, p.unit, target.data(), weight.data(), error.data(), partial.data(), pixels, lanes};
        VC_TOMOGRAPHY_ON(device, run, f, lanes);
        if (!gradient.empty()) {
            const auto n = gradient.size();
            const bool tiled = p.sites && n >= 128 && device == Device::CUDA;
            const auto groups = device == Device::CPU ? 64u : (tiled ? 131072u : 2048u);
            const int parts = int(std::min({std::size_t(64), (groups+n-1)/n, tiled ? (p.rows+7)/8 : (p.rows+127)/128}));
            moments.ensure(n * parts);
            VC_TOMOGRAPHY_ON(device, moments, p, n, parts, moments.data());
            values.resize(n * parts);
            moments.get(values.data(), values.size());
            m.add_gradient(values, parts, gradient);
        }
        costs.resize(lanes);
        partial.get(costs.data(), lanes);
        return std::accumulate(costs.begin(), costs.end(), 0.);
    }
  private:
    Device device;
    std::size_t pixels;
    Projection p{};
    double bound;
    Array<Frame> frames{device};
    Array<Site> sites{device};
    Array<LocalRay> lines{device};
    Array<Sum> sums{device};
    Array<float> target{device}, weight{device};
    Array<double> partial{device}, error{device};
    Array<Gaussian> moments{device};
    std::vector<Gaussian> values;
    std::vector<double> costs;
};

class Objective {
  public:
    Objective(std::span<const JointScan> scans, double cutoff, bool cached_float, bool sampled, bool footprint)
        : mix(scans.front().plan.device()) {
        if (sampled) {
            if (footprint) throw Error("footprint cannot be combined with sampled Gaussian fitting");
            if (cached_float) throw Error("cached_float cannot be combined with sampled Gaussian fitting");
            field = std::make_unique<Sampled>(scans, cutoff);
            return;
        }
        for (const auto& scan : scans) {
            auto& b = blocks.emplace_back(std::make_unique<Block>(scan.plan, cutoff, cached_float, footprint));
            b->load(scan);
        }
    }
    double evaluate(std::span<const Gaussian> components, std::span<Gaussian> gradient) {
        mix.set(components);
        std::fill(gradient.begin(), gradient.end(), Gaussian{});
        if (field) return field->evaluate(mix, gradient);
        double cost = 0;
        for (auto& b : blocks) cost += b->evaluate(mix, gradient);
        return cost;
    }
  private:
    Mixture mix;
    std::unique_ptr<Sampled> field;
    std::vector<std::unique_ptr<Block>> blocks;
};

// The initial L sets the local coordinate scale. Parameterize trial factors
// as L0 * B with a positive diagonal of B. This removes rotation gauges
// and keeps every line-search trial positive definite.
class Fit final : public ceres::FirstOrderFunction, public ceres::IterationCallback {
  public:
    Fit(std::span<const JointScan> scans, std::span<const Gaussian> seed, const GaussianOptions& o)
        : initial(seed), opt(o), objective(scans, o.cutoff, o.cached_float, o.sampled, o.footprint), g(seed.size()), gradient(seed.size()) {}
    int NumParameters() const override { return int(10 * initial.size()); }
    // The last trial evaluated by a line search need not be the accepted
    // point. Read the state that Ceres explicitly published for this step.
    const double* accepted = nullptr;
    std::exception_ptr callback_error;
    ceres::CallbackReturnType operator()(const ceres::IterationSummary& step) override {
        if (!step.iteration || !step.step_is_successful || !opt.checkpoints.requested(step.iteration))
            return ceres::SOLVER_CONTINUE;
        try {
            unpack(accepted);
            if (!opt.checkpoints.visit(step.iteration, step.cost / scale, g))
                return ceres::SOLVER_TERMINATE_SUCCESSFULLY;
        } catch (...) {
            callback_error = std::current_exception();
            return ceres::SOLVER_ABORT;
        }
        return ceres::SOLVER_CONTINUE;
    }
    void unpack(const double* x) const {
        for (std::size_t i = 0; i < initial.size(); ++i, x += 10) {
            const auto* b = initial[i].v;
            auto* v = g[i].v;
            v[0] = opt.positive ? b[0] * (1 + .5*x[0]) * (1 + .5*x[0]) : b[0] + opt.peak_scale*x[0];
            const Matrix base = lower(b + 4);
            Point shift;
            for (int j = 0; j < 3; ++j) shift[j] = opt.position_limit * std::tanh(x[j+1]);
            Eigen::Map<Point>(v + 1) = Eigen::Map<const Point>(b + 1) + base * shift;
            double local[6];
            for (int j = 0; j < 6; ++j) {
                const double h = opt.shape_limit * std::tanh(x[4+j]);
                local[j] = j == 0 || j == 2 || j == 5 ? std::exp(h) : h;
            }
            pack(v + 4, base * lower(local));
        }
    }
    bool Evaluate(const double* x, double* cost, double* deriv) const override {
        unpack(x);
        *cost = objective.evaluate(g, deriv ? std::span<Gaussian>(gradient) : std::span<Gaussian>());
        if (evaluations++ == 0) scale = *cost > 0 ? double(initial.size()) / *cost : 1.;
        *cost *= scale;
        if (!deriv) return std::isfinite(*cost);
        for (std::size_t i = 0; i < initial.size(); ++i, x += 10, deriv += 10) {
            const auto* b = initial[i].v;
            const auto* a = gradient[i].v;
            const Matrix t = lower(b + 4).transpose();
            deriv[0] = a[0] * (opt.positive ? b[0]*(1 + .5*x[0]) : opt.peak_scale);
            Eigen::Map<Point>(deriv + 1) = t * Eigen::Map<const Point>(a + 1);
            pack(deriv + 4, t * lower(a + 4));
            for (int j = 1; j < 10; ++j) {
                const double f = std::tanh(x[j]);
                deriv[j] *= (j < 4 ? opt.position_limit : opt.shape_limit) * (1 - f*f);
                if (j == 4 || j == 6 || j == 9) deriv[j] *= std::exp(opt.shape_limit * f);
            }
            for (int j = 0; j < 10; ++j) deriv[j] *= scale;
        }
        return std::isfinite(*cost);
    }
    std::span<const Gaussian> initial;
    GaussianOptions opt;
    mutable Objective objective;
    mutable std::vector<Gaussian> g, gradient;
    mutable double scale = 1;
    mutable int evaluations = 0;
};

static std::vector<float> render(const Grid& grid, std::span<const Gaussian> g, Device device, double cutoff) {
    const auto n = grid.voxels();
    Mixture m(device);
    m.set(g);
    Array<Sum> sums(device);
    const auto f = sample(grid, m, sums, cutoff);
    return readback(device, sums.data(), f.unit, n);
}
}  // namespace kernel::gauss

namespace gauss = kernel::gauss;
std::vector<float> project_gaussians(const Projector& plan, std::span<const Gaussian> g, double cutoff, bool cached_float, bool footprint) {
    gauss::check(g, cutoff);
    gauss::Mixture m(plan.device());
    m.set(g);
    gauss::Block block(plan, cutoff, cached_float, footprint);
    block.forward(m);
    return block.result();
}
std::vector<float> gaussian_volume(const Grid& grid, std::span<const Gaussian> g, Device device, double cutoff) {
    gauss::check(g, cutoff);
    if (device == Device::CUDA && !cuda_available()) throw Error("projector: CUDA unavailable");
    if (grid.slab_origins.size() > 1) throw Error("Gaussians require a contiguous grid");
    return gauss::render(grid, g, device, cutoff);
}
GaussianLoss gaussian_loss(std::span<const JointScan> scans, std::span<const Gaussian> g, double cutoff,
                           bool cached_float, bool sampled, bool footprint) {
    kernel::check_scans(scans);
    gauss::check(g, cutoff);
    gauss::Objective obj(scans, cutoff, cached_float, sampled, footprint);
    GaussianLoss result;
    result.gradient.resize(g.size());
    result.cost = obj.evaluate(g, result.gradient);
    return result;
}
GaussianResult fit_gaussians(std::span<const JointScan> scans, std::span<const Gaussian> initial,
                             const GaussianOptions& opt) {
    kernel::check_scans(scans);
    gauss::check(initial, opt.cutoff);
    opt.checkpoints.validate(opt.iterations);
    if (opt.iterations < 1 || !(opt.position_limit >= 0 && std::isfinite(opt.position_limit)) ||
        !(opt.shape_limit >= 0 && opt.shape_limit <= 10) || !(opt.peak_scale > 0 && std::isfinite(opt.peak_scale)))
        throw Error("invalid Gaussian fitting options");
    if (opt.positive)
        for (const auto& g : initial) if (g.v[0] <= 0) throw Error("positive Gaussian fit needs positive peaks");
    auto* fit = new gauss::Fit(scans, initial, opt);
    ceres::GradientProblem problem(fit);
    auto opts = calibration::fitting::gradient_options();
    opts.line_search_direction_type = ceres::LBFGS;
    opts.max_lbfgs_rank = 10;
    opts.max_num_iterations = opt.iterations;
    opts.function_tolerance = 1.e-10;
    std::vector<double> x(fit->NumParameters(), 0.);
    if (opt.checkpoints.visit) {
        fit->accepted = x.data();
        opts.update_state_every_iteration = true;
        opts.callbacks.push_back(fit);
    }
    ceres::GradientProblemSolver::Summary status;
    ceres::Solve(opts, problem, x.data(), &status);
    if (fit->callback_error) std::rethrow_exception(fit->callback_error);
    const auto s = calibration::fitting::summary(status);
    if (!s.usable) throw Error("Gaussian optimization failed: " + s.message);
    fit->unpack(x.data());
    return {std::move(fit->g), status.initial_cost / fit->scale, s.cost / fit->scale,
            s.iterations, fit->evaluations, s.termination};
}

}  // namespace vc_tomography::projection
