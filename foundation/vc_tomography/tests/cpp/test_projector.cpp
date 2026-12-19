// Check the six ray sensitivities used by projection matching against
// independent finite differences of the forward operator, for all major axes.
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>
#include "common/projector_core.hpp"
#include "common/gaussian_profile.hpp"
#include "common/projector_plan.hpp"
#include "core/gaussian_gram.hpp"
#include "vc_tomography/projection_matching.hpp"
#include "vc_tomography/gaussians.hpp"
#include "vc_tomography/gaussian_field.hpp"
#include "vc_tomography/detector_response.hpp"

static bool check_gaussian_derivatives(vc_tomography::projection::kernel::Ray ray) {
    using namespace vc_tomography::projection;
    using namespace kernel::gauss;
    const Component c{{{-.36, 6.8, 4.9, 7.2, 1., .25, 2., -.125, .375, .5}},
                      {1., -.125, .5, .34375, -.375, 2.}};
    const Vector spacing{1.2, -.75, 1.65};
    kernel::Differential f{};
    Gaussian object{};
    differentiate_line(c, ray, spacing, .17*sqrt_tau, 0., f, object);
    const auto value = [&](int j, double step) {
        auto g = c.g;
        auto r = ray;
        if (j < 3) r.p[j] += step;
        else if (j < 6) r.d[j-3] += step;
        else if (j == 6) g.v[0] += step;
        else {
            // u or B has one nonzero entry. Move by L*u or L*B.
            constexpr int row[] = {0, 1, 2, 0, 1, 1, 2, 2, 2};
            constexpr int col[] = {-1, -1, -1, 0, 0, 1, 0, 1, 2};
            const auto at = [](int i, int k) { return 4+i*(i+1)/2+k; };
            const int a = row[j-7], b = col[j-7];
            for (int i = a; i < 3; ++i) g.v[b < 0 ? 1+i : at(i,b)] += c.g.v[at(i,a)]*step;
        }
        const auto solve = [&](Vector v) {
            const double x = v.x/g.v[4], y = (v.y-g.v[5]*x)/g.v[6];
            return Vector{x, y, (v.z-g.v[7]*x-g.v[8]*y)/g.v[9]};
        };
        const Vector p = solve(vec(r.p) - vec(g.v+1)), d = solve(vec(r.d));
        const Vector ds{spacing.x*r.d[0], spacing.y*r.d[1], spacing.z*r.d[2]};
        const double q = p.norm2() - p.dot(d)*p.dot(d)/d.norm2();
        return g.v[0]*.17*sqrt_tau*std::sqrt(ds.norm2()/d.norm2())*std::exp(-.5*q);
    };
    if (std::abs(f.value - value(0,0)) > 1.e-13) return false;
    for (int j = 0; j < 16; ++j) {
        const double diff = (value(j, 1.e-6) - value(j, -1.e-6)) / 2.e-6;
        const double deriv = j < 3 ? f.gradient.p[j] : j < 6 ? f.gradient.d[j-3] : object.v[j-6];
        if (std::abs(diff - deriv) > 1.e-8) {
            std::cerr << "Gaussian derivative " << j << " analytic " << deriv << " numeric " << diff << '\n';
            return false;
        }
    }
    return true;
}

static bool check_profile_in_place() {
    using namespace vc_tomography;
    const FilterContext c{76., 0., 2.4e-6, 15, 80};
    const FilterParams p{{{"delta_beta", "0"}}};
    DetectorResponseField field(c, p, {{2., "1:-0.21:0:0"}, {50., "1:0.12:0:0"}}, Device::CPU, 0., 7);
    std::vector<float> x(3 * c.det_rows * c.det_cols), y(x.size());
    x[300] = 1.f;
    x[1802] = .3f;
    field.apply(x, y);
    if (x == y) return false;
    field.apply(x, x);
    if (x != y) return false;
    x.pop_back();
    try {
        field.apply(x, x);
    } catch (const Error&) {
        return true;
    }
    return false;
}

static bool check_gram(const vc_tomography::projection::Acquisition& a,
                       const vc_tomography::projection::Geometry& restored,
                       const vc_tomography::projection::Detector& train,
                       std::span<const float> obs, std::span<const float> weights) {
    using namespace vc_tomography::projection;
    // Fractional heights couple both slices, even on a single exposure.
    // Check symmetry and strict positivity on two axial impulses.
    const Grid pair{{2, 7, 11}, {-4, -3, -.35}, {1, 1, 1}, .5};
    const Projector local(a, restored, pair, train);
    const JointScan weighted[] = {{local, obs, weights}};
    const float identity_z[] = {1, 0, 0, 1};
    auto filter = kernel::gauss::gram_filter(weighted, pair, 1, .6, false, identity_z,
                                              {.ridge = .01, .ramp_limit = 9, .gram = {.steps = 5}});
    std::vector<float> u(pair.voxels()), v(u), fu(u), fv(u);
    u[38] = v[38 + 77] = 1;
    filter->apply(u.data(), fu.data());
    filter->apply(v.data(), fv.data());
    if (!(fu[38] > 0 && fv[38 + 77] > 0 && std::abs(fu[38 + 77]) > 1.e-5 &&
          std::abs(fu[38 + 77] - fv[38]) < 1.e-5 && fu[38] * fv[38 + 77] > fu[38 + 77] * fv[38])) return false;
    // With no rays at the anchors, no ridge and a unit ramp, the five
    // polynomial terms are identical. Check every pixel including the
    // overlap and the uneven edge tiles, independently of the line search.
    const float zero[6]{};
    const JointScan empty[] = {{local, obs, zero}};
    auto tiles = kernel::gauss::gram_filter(empty, pair, 1, 0, false, {},
                                             {.gram = {.steps = 5, .tiles = {2, 3}}});
    for (std::size_t i = 0; i < u.size(); ++i) u[i] = float(int(i % 11) - 4) / 6.f;
    tiles->apply(u.data(), fu.data());
    for (std::size_t i = 0; i < u.size(); ++i)
        if (std::abs(fu[i] - 5 * u[i]) > 3.e-6) return false;

    // At the half-row the two quadrature rays have axial weights
    // (.75, .25) and (.25, .75). Their average annihilates (+1, -1).
    // Averaging their normal matrices instead would penalize this mode.
    const Grid layers{{2, 4, 4}, {-.5, -1.5, 0.}, {1, 1, 1}, 1.};
    Detector gate{{{0, 0, 0, .5, 1.}}, 1, 1};
    gate.row_samples = 2;
    const Projector integrated(a, restored, layers, gate);
    const JointScan average[] = {{integrated, obs.first(1)}};
    auto coupled = kernel::gauss::gram_filter(average, layers, 1, 0, false, {}, {.gram = {.steps = 5}});
    std::vector<float> even(layers.voxels(), 1.f), odd(even), result(even);
    std::fill(odd.begin() + 16, odd.end(), -1.f);
    float observed;
    integrated.forward(odd.data(), &observed);
    if (std::abs(observed) > 1.e-6) return false;
    coupled->apply(odd.data(), result.data());
    for (std::size_t i = 0; i < odd.size(); ++i)
        if (std::abs(result[i] - 5 * odd[i]) > 3.e-6) return false;
    coupled->apply(even.data(), result.data());
    return result[0] > 0 && result[0] < 4.99f;
}

// A second exposure repeats the first. With four samples of length 1/2,
// A A^T is the identity, giving a closed-form weighted ridge prediction.
static bool repeated_exposure() {
    using namespace vc_tomography::projection;
    Acquisition a;
    a.rows = 2;
    a.cols = 3;
    a.per_turn = 8;
    a.scans.resize(1);
    auto& st = a.scans.front().stretches.emplace_back();
    st.name = "rest";
    st.course.angle_deg = {0, 0};
    st.course.rows = {0, 0};
    st.end = 2;
    Geometry g;
    g.parameters = empty_parameters(a);
    const auto restored = parse_geometry(a, geometry_json(a, g));
    const Grid grid{{2, 4, 3}, {0, 0, 0}, {1, 1, 1}, .5};
    const Detector train{{{0, 0, 0}}, 2, 3}, test{{{0, 0, 1}}, 2, 3};
    const float obs[] = {1, 2, 3, 4, 5, 6}, weights[] = {2, 2, 2, 2, 2, 2};
    MatchOptions options;
    options.cycles = 0;
    options.iterations = 1;
    options.ridge = .5;
    const auto result = refine(a, restored, grid, {train, obs, weights}, options, test);
    if (result.prediction.size() != test.pixels() || result.prediction != result.initial_prediction) return false;
    for (std::size_t i = 0; i < test.pixels(); ++i)
        if (std::abs(result.prediction[i] - .8 * obs[i]) > 3e-7) return false;

    // Fit two disagreeing measurements with the same rays. Pixel and scan
    // weights give A x = (2 * obs + 0.5 * other) / (2 + 0.5 + 1.5).
    const Projector first(a, restored, grid, train), second(a, restored, grid, test);
    // A fixed Gaussian shape has a linear response in the peak. Reconstruct
    // its amplitude from a zero seed and two independent weighted scans.
    Gaussian blob[] = {{{1., 1., 1., 0., 1., .35, 2., -.2, 0., 1.}}};
    const auto lines = project_gaussians(first, blob);
    const auto voxels = gaussian_volume(grid, blob);
    if (voxels[4] != 1 || lines.size() != train.pixels() || !(lines[0] > 0)) return false;
    const JointScan gaussian_scans[] = {{first, lines, weights}, {second, lines}};
    blob[0].v[0] = 0.;
    GaussianOptions fixed;
    fixed.position_limit = fixed.shape_limit = 0;
    const auto fit = fit_gaussians(gaussian_scans, blob, fixed);
    if (std::abs(fit.components[0].v[0] - 1.) > 1.e-6 || fit.cost > 1.e-10) return false;
    std::vector<float> sampled_lines(first.pixels());
    first.forward(voxels.data(), sampled_lines.data());
    const JointScan sampled_scans[] = {{first, sampled_lines}};
    fixed.sampled = true;
    const auto sampled_fit = fit_gaussians(sampled_scans, blob, fixed);
    if (std::abs(sampled_fit.components[0].v[0] - 1.) > 1.e-6 || sampled_fit.cost > 1.e-10) return false;

    // A normalized one-dimensional quadratic has unit curvature. One
    // SGD step on the amplitude recovers the generating Gaussian.
    GaussianField field(grid, blob);
    GaussianBatch batch(sampled_scans);
    GaussianOptimizer optimizer;
    optimizer.method = GaussianOptimizer::Method::SGD;
    optimizer.rates[0] = 1;
    const std::uint8_t schedule[]{GaussianAmplitude};
    const auto saved = field.snapshot();
    const auto cache = batch.project(field);
    const auto initial_cost = cache.score();
    if (saved.size() != 1 || cache.bytes() != first.pixels()*sizeof(float) || !(initial_cost > 0)) return false;
    const auto costs = batch.optimize(field, optimizer, schedule, [](const GaussianPrediction& p) {
        double ss = 0, norm = 0;
        for (std::size_t i = 0; i < p.plan.pixels(); ++i) {
            const double e = p.prediction[i] - p.target[i];
            norm += double(p.target[i])*p.target[i];
            ss += e*e;
        }
        for (std::size_t i = 0; i < p.plan.pixels(); ++i)
            p.derivative[i] = float((p.prediction[i] - p.target[i])/norm);
        return .5*ss/norm;
    });
    if (costs.size() != 1 || costs[0] != .5 || std::abs(field.components()[0].v[0]-1.) > 1.e-6) return false;
    if (batch.differentiate(field) > 1.e-10) return false;
    if (cache.score() != initial_cost || batch.project(field).score() > 1.e-10) return false;
    field.restore(saved);
    std::vector<float> cotangent(grid.voxels());
    if (field.components()[0].v[0] != 0 || cache.adjoint_into(cotangent.data()) != initial_cost) return false;
    field.backward_volume(cotangent.data());
    const double cached_gradient = field.gradients()[0].v[0];
    if (batch.differentiate(field) != initial_cost || field.gradients()[0].v[0] != cached_gradient) return false;
    // A tiny fixed peak is lost if two independently rounded renders
    // are subtracted. It must survive direct extraction.
    Gaussian overlapping[]{blob[0], blob[0]};
    overlapping[0].v[0] = 1.;
    overlapping[1].v[0] = 1.e-10;
    GaussianField movable(grid, overlapping);
    const std::uint8_t masks[]{GaussianPosition, 0};
    movable.set_trainable(masks);
    std::vector<float> background(grid.voxels());
    if (movable.extract_frozen_into(background.data()) != 1 || movable.size() != 1 ||
        movable.trainable()[0] != GaussianPosition || std::abs(background[4]-1.e-10) > 1.e-16 ||
        movable.render()[4] != 1.) return false;
    const float other[] = {6, 5, 4, 3, 2, 1};
    // Two distinct frames on identical rays have a sufficient statistic:
    // their average and a precision of two, even with a nonzero ridge.
    const Detector both{{{0, 0, 0}, {0, 0, 1}}, 2, 3};
    std::vector<float> residuals(std::begin(obs), std::end(obs));
    residuals.insert(residuals.end(), std::begin(other), std::end(other));
    const std::vector<double> heights{0., .25};
    const auto gathered = slice_rows(a, restored, both, residuals.data(), heights, {});
    std::vector<float> values(gathered.values.size()), confidence(values.size());
    const auto angles = slice_rows_into(a, restored, both, residuals, heights, {}, values, confidence);
    if (angles != gathered.angles || values != gathered.values || confidence != gathered.weights) return false;
    const auto grouped = group_residuals(a, restored, both, residuals, 2, 0., 0.);
    if (grouped.detector.views.size() != 1 || grouped.detector.views[0].frame != 0 ||
        grouped.values != std::vector<float>(6, 3.5f) || grouped.weights != std::vector<float>(6, 2.f)) return false;
    const Projector reduced(a, restored, grid, grouped.detector);
    const JointScan original[] = {{first, obs}, {second, other}};
    const JointScan compressed[] = {{reduced, grouped.values, grouped.weights}};
    const JointOptions opt{.iterations = 1, .ridge = 1.5};
    if (joint_reconstruct(original, opt).volume != joint_reconstruct(compressed, opt).volume) return false;

    const JointScan scans[] = {{first, obs, weights}, {second, other, {}, .5}};
    const auto joint = joint_reconstruct(scans, {.iterations = 1, .ridge = 1.5});
    if (joint.volume.size() != grid.voxels() || joint.scan_rms.size() != 2) return false;
    // With a centre at every voxel the sampled lattice spans this entire
    // grid. In orthonormal coordinates the weighted ridge step is unchanged.
    const auto lattice = gaussian_lattice_reconstruct(scans, 1, .6, opt);
    if (lattice.volume.size() != joint.volume.size() || lattice.scan_rms.size() != 2) return false;
    for (std::size_t i = 0; i < joint.volume.size(); ++i)
        if (std::abs(lattice.volume[i] - joint.volume[i]) > 1.e-6) return false;
    std::vector<float> prediction(test.pixels());
    second.forward(joint.volume.data(), prediction.data());
    for (std::size_t i = 0; i < prediction.size(); ++i)
        if (std::abs(prediction[i] - (.5 * obs[i] + .125 * other[i])) > 3e-7) return false;
    // An identity response cancels the detector weight if the view is
    // downweighted by its reciprocal. Check the native direct interface.
    const Grid wide{{2, 8, 8}, {-2, -4, 0}, {1, 1, 1}, .5};
    const auto centres = gaussian_lattice_grid(wide, 2);
    if (centres.shape != std::array<int, 3>{1, 4, 4} || centres.origin[0] != -1.5) return false;
    GaussianLattice peaks(wide, {2, 2, 2}, {1.2, 1.2, .8});
    std::vector<float> amplitudes(centres.voxels()), rendered(wide.voxels()), gradient(centres.voxels());
    amplitudes[0] = 1;
    peaks.render_into(amplitudes.data(), rendered.data());
    if (std::abs(rendered[0] - std::exp(-.125 * (2/1.44 + 1/.64))) > 1.e-6) return false;
    peaks.adjoint_into(rendered.data(), gradient.data());
    double power = 0;
    for (auto v : rendered) power += double(v)*v;
    if (std::abs(gradient[0] - power) > 1.e-6*power) return false;
    const Projector shared(a, restored, centres, train, vc_tomography::Device::CPU,
                           1, {0}, 6, false, {.6, 0, .6, 0, 0, .6});
    const JointScan continuous[] = {{shared, obs, weights}};
    const auto density = gaussian_lattice_reconstruct(continuous, 2, .6, opt, &wide);
    if (density.volume.size() != wide.voxels() || !(density.training_rms < std::sqrt(91./6))) return false;
    auto accelerated = opt;
    accelerated.gram.steps = 4;
    const auto stepped = gaussian_lattice_reconstruct(continuous, 2, .6, accelerated, &wide);
    if (stepped.volume.size() != wide.voxels() || !(stepped.training_rms < std::sqrt(91./6))) return false;
    if (!check_gram(a, restored, train, obs, weights)) return false;
    const Projector spectral(a, restored, wide, train, vc_tomography::Device::CPU, 1, {0});
    const JointScan data[] = {{spectral, obs, weights}};
    const std::vector<float> identity[] = {{1.f, 1.f}}, half[] = {{.5f}};
    const auto rhs = joint_backproject(data, identity, half);
    std::vector<float> reference(wide.voxels());
    spectral.adjoint(obs, reference.data());
    if (rhs != reference) return false;
    // Check the fused pass against the explicit A^T (y - A x) update.
    const ResidualPass update{0, identity[0]};
    const auto corrected = joint_backproject(data, identity, half, nullptr, &update);
    spectral.forward(rhs.data(), prediction.data());
    for (std::size_t i = 0; i < prediction.size(); ++i) prediction[i] = obs[i] - prediction[i];
    std::vector<float> delta(wide.voxels());
    spectral.adjoint(prediction.data(), delta.data());
    for (std::size_t i = 0; i < delta.size(); ++i)
        if (corrected[i] != rhs[i] + delta[i]) return false;
    // A DC-only filter on a symmetric extension gives the mean of each
    // independent detector row, including for an odd number of columns.
    const float pass_dc[] = {1, 0, 0, 0};
    const std::vector<float> detector_gains[] = {{1, 0, 0, 0}};
    const auto filtered = joint_backproject(data, identity, half, nullptr, nullptr, detector_gains);
    const float row_means[] = {2, 2, 2, 5, 5, 5};
    spectral.adjoint(row_means, delta.data());
    for (std::size_t i = 0; i < delta.size(); ++i)
        if (std::abs(filtered[i] - delta[i]) > 2e-6f) return false;
    const ResidualPass row_update{0, identity[0], pass_dc};
    const auto smoothed = joint_backproject(data, identity, half, nullptr, &row_update);
    for (std::size_t i = 0; i < prediction.size(); i += 3) {
        const auto mean = (prediction[i] + prediction[i + 1] + prediction[i + 2]) / 3;
        std::fill_n(prediction.data() + i, 3, mean);
    }
    spectral.adjoint(prediction.data(), delta.data());
    for (std::size_t i = 0; i < delta.size(); ++i)
        if (std::abs(smoothed[i] - (rhs[i] + delta[i])) > 2e-6f) return false;
    const ResidualPass repeat{0, identity[0], {}, 2};
    const auto twice = joint_backproject(data, identity, half, nullptr, &repeat);
    spectral.forward(corrected.data(), prediction.data());
    for (std::size_t i = 0; i < prediction.size(); ++i) prediction[i] = obs[i] - prediction[i];
    spectral.adjoint(prediction.data(), delta.data());
    for (std::size_t i = 0; i < delta.size(); ++i)
        if (twice[i] != corrected[i] + delta[i]) return false;
    const std::array<int, 3> patches[] = {{0, 0, 0}, {1, 0, 0}};
    const auto fitted = fit_backprojection(data, reference, patches, 8, 1);
    const auto estimate = joint_backproject(data, fitted.gains, fitted.view_weights);
    if (estimate.size() != reference.size() || !std::all_of(estimate.begin(), estimate.end(),
        [](float v) { return std::isfinite(v); }) || *std::max_element(estimate.begin(), estimate.end()) <= 0) return false;
    return true;
}

int main() {
    using namespace vc_tomography::projection;
    if (!check_profile_in_place()) return 1;
    // Squared errors (g - 3)^2 and (g - 1)^2 meet at g = 2.
    const std::array<double, 4> sparse{9, -3, -3, 1}, dense{1, -1, -1, 1};
    const auto mix = fit_projection_gains(sparse, dense, {}, .1);
    if (mix.gains.size() != 1 || std::abs(mix.gains.front() - 2.) > 1.e-12 ||
        std::abs(mix.sparse_weight - .55) > 1.e-12 || std::abs(mix.squared_errors[0] - 1.) > 1.e-12 ||
        std::abs(mix.squared_errors[1] - 1.) > 1.e-12) {
        std::cerr << "two-scan prediction fit did not balance the calibration errors\n";
        return 1;
    }
    const auto limited = fit_projection_gains(sparse, dense, {}, .1, .275);
    if (limited.gains.size() != 1 || std::abs(limited.gains.front() - 1.5) > 1.e-12 ||
        std::abs(limited.sparse_weight - .275) > 1.e-12 ||
        std::abs(limited.squared_errors[1] - .25) > 1.e-12) {
        std::cerr << "constraint did not select the feasible sparse optimum\n";
        return 1;
    }
    if (!repeated_exposure()) {
        std::cerr << "weighted CGLS or filtered backprojection failed the repeated-exposure check\n";
        return 1;
    }
    const Grid grid{{13, 14, 15}, {0, 0, 0}, {1.2, -0.75, 1.65}, 0.17};
    std::vector<float> x(grid.voxels());
    std::mt19937 rng(7);
    for (auto& v : x) v = std::generate_canonical<float, 24>(rng);
    vc_tomography::detail::Array<double> offsets(vc_tomography::Device::CPU);
    const auto g = kernel::lattice(grid, offsets);
    for (int axis = 0; axis < 3; ++axis) {
        for (double sign : {-1., 1.}) {
            kernel::Ray r{{6.38, 4.27, 7.53}, {0.229, -0.437, 0.15}};
            r.d[axis] = sign * 1.031;
            if (!check_gaussian_derivatives(r)) return 1;
            kernel::Differential d;
            kernel::Differentiate{g, &r, x.data(), &d}(0);
            const auto project = [&](kernel::Ray ray) {
                return kernel::trace<false>(g, ray, x.data(), nullptr, 0);
            };
            if (d.value != project(r) || d.value <= 0) return 1;
            for (int j = 0; j < 6; ++j) {
                const auto component = [j](kernel::Ray& ray) -> double& {
                    return j < 3 ? ray.p[j] : ray.d[j - 3];
                };
                auto a = r, b = r;
                constexpr double h = 1e-6;
                component(a) -= h;
                component(b) += h;
                const double difference = (project(b) - project(a)) / (2 * h);
                if (std::abs(component(d.gradient) - difference) > 1e-8) {
                    std::cerr << "direction " << axis << " component " << j << " analytic " << component(d.gradient)
                              << " numeric " << difference << '\n';
                    return 1;
                }
            }
        }
    }
    return 0;
}
