#include "vc_tomography/gaussian_calibration.hpp"
#include "common/gaussian_profile.hpp"
#include "core/gaussian_mixture.hpp"
#include "core/matching_controls.hpp"
#include "core/projector_cgls.hpp"
#include "cpu/each.hpp"
#include <Eigen/Eigenvalues>
#include <tuple>

namespace vc_tomography::projection {
namespace kernel::gauss {
namespace cpu {
void run(Profile f, std::size_t n) { vc_tomography::cpu::each(n, f); }
}
namespace {
using Eigen::MatrixXd;
using Eigen::VectorXd;
using vc_tomography::cpu::each;

struct Model {
    std::vector<Gaussian> components;
    std::vector<double> coordinates;
};
struct State {
    Geometry geometry;
    std::vector<Model> models;
    double cost = 0;
};

struct Scores {
    double lines = 0, differences = 0;
    double objective(int lag) const { return lag ? differences : lines; }
};

struct Region {
    const GaussianRegion& data;
    const float* background;  // device address, resident across all trials
    const Acquisition& acq;
    Device device;
    const GaussianOptions& opt;
    int lag;

    void add_background(const Projector& plan, std::span<float> y, int sign) const {
        if (!background) return;
        std::vector<float> line(y.size());
        staged(device, [&](float* out) { plan.forward(background, out); }, from_device(line.data(), line.size()));
        for (std::size_t i = 0; i < y.size(); ++i) y[i] += sign * line[i];
    }
    int refit(const Geometry& g, Model& model) const {
        const auto& t = data.train;
        Projector plan(acq, g, data.grid, t.detector, device);
        const auto n = plan.pixels();
        std::span<const float> target(t.values, n);
        std::vector<float> residual;
        if (background) {
            residual.assign(target.begin(), target.end());
            add_background(plan, residual, -1);
            target = residual;
        }
        const JointScan scan{plan, target, {t.weights, t.weights ? n : 0}};
        auto result = fit({&scan, 1}, data.initial, opt, model.coordinates, lag);
        model.components = std::move(result.components);
        return result.iterations;
    }
    std::vector<float> predict(const Geometry& g, const Model& model, const Detector& d) const {
        Projector plan(acq, g, data.grid, d, device);
        auto y = project_gaussians(plan, model.components, opt.cutoff);
        add_background(plan, y, 1);
        return y;
    }
    Scores loss(const Geometry& g, const Model& model, const Measurements& m) const {
        const auto y = predict(g, model, m.detector);
        Scores cost;
        for (std::size_t i = 0; i < y.size(); ++i) {
            const double w = m.weights ? m.weights[i] : 1.;
            if (!w) continue;
            const double diff = double(y[i]) - m.values[i];
            cost.lines += w * diff * diff;
            if (lag && i % m.detector.cols < std::size_t(m.detector.cols-lag)) {
                const double pair = measurement_weight(m.weights, i, lag);
                if (pair) {
                    const double delta = diff - (double(y[i+lag]) - m.values[i+lag]);
                    cost.differences += pair * delta * delta;
                }
            }
        }
        if (!std::isfinite(cost.lines) || !std::isfinite(cost.differences))
            throw Error("Gaussian calibration: non-finite prediction error");
        return cost;
    }
};

// Differentiate only the map from a bounded control to the intercept and
// direction. Each long line through the object is differentiated just once.
struct Variations {
    static constexpr double h = 1.e-4;
    std::vector<std::pair<Geometry, Geometry>> sides;
    explicit Variations(const Controls& c) {
        for (int j = 0; j < c.offset.size(); ++j) {
            VectorXd x = c.offset;
            x[j] -= h;
            auto left = c.at(x);
            x[j] = c.offset[j] + h;
            sides.emplace_back(std::move(left), c.at(x));
        }
    }
};

// Stream pixels, retaining only the small parameter system. Complete
// subray averages are formed before weighting or taking inner products.
template<class Consume>
void jacobian(const Region& b, const Geometry& g, const Model& model, const Measurements& m,
              const Variations& changes, Consume consume) {
    const auto& d = m.detector;
    const auto& grid = b.data.grid;
    const auto n = d.pixels(), p = changes.sides.size(), q = 10 * model.components.size();
    const int samples = d.col_samples * d.row_samples * d.time_samples;
    const auto budget = std::clamp<std::size_t>((1 << 22) / (q+p+1+7ULL*samples), 1, 32768);
    // For a difference objective keep both endpoints in the same tile.
    const auto tile = b.lag ? std::max<std::size_t>(1, budget/d.cols)*d.cols : budget;
    Projector plan(b.acq, g, grid, d, b.device);
    Mixture mix(b.device);
    mix.set(model.components);
    Array<double> offsets(b.device), objects(b.device);
    Array<Differential> lines(b.device);
    const auto packed = lattice(grid, offsets);
    const auto rays = GaussianAccess::rays(plan);
    std::vector<Differential> derivatives;
    std::vector<Row> minus, plus;
    Detector window;
    window.rows = 1;
    window.cols = d.cols;
    window.row_step = d.row_step;
    window.col_step = d.col_step;
    window.col_samples = d.col_samples;
    window.row_samples = d.row_samples;
    window.time_samples = d.time_samples;
    window.exposure = d.exposure;
    for (std::size_t first = 0; first < n; first += tile) {
        const auto count = std::min(tile, n-first);
        MatrixXd x(count, q), y(count, p+1);
        lines.ensure(count * samples);
        objects.ensure(count * q);
        const Profile f{rays, packed, b.background, mix.data.data(), b.opt.cutoff, first,
                        count, mix.host.size(), lines.data(), objects.data()};
        VC_TOMOGRAPHY_ON(b.device, run, f, count);
        derivatives.resize(count * samples);
        lines.get(derivatives.data(), derivatives.size());
        objects.get(x.data(), count * q);
        // Prepare only detector rows touched by this tile. Preserve the
        // original within-pixel timing even at a partial first or last row.
        window.views.clear();
        for (auto row = first/d.cols; row <= (first+count-1)/d.cols; ++row) {
            View view = d.views[row/d.rows];
            view.row += (row % d.rows) * d.row_step;
            window.views.push_back(view);
        }
        for (std::size_t j = 0; j < p; ++j) {
            const auto a = prepare(b.acq, changes.sides[j].first, grid, window, minus);
            const auto z = prepare(b.acq, changes.sides[j].second, grid, window, plus);
            each(count, [&](std::size_t i) {
                const auto pixel = first % d.cols + i;
                double v = 0;
                for (int k = 0; k < samples; ++k)
                    v += line_change(subray(a, pixel, k), subray(z, pixel, k), derivatives[i*samples+k].gradient);
                y(i, j) = v / (2 * Variations::h * samples);
            });
        }
        VectorXd weights(count);
        for (std::size_t i = 0; i < count; ++i) {
            double v = 0;
            for (int k = 0; k < samples; ++k) v += derivatives[i*samples+k].value;
            const auto at = first+i;
            weights[i] = at % d.cols < std::size_t(d.cols-b.lag) ?
                std::sqrt(measurement_weight(m.weights, at, b.lag)) : 0.;
            y(i, p) = !m.weights || m.weights[at] ? m.values[at] - v / samples : 0.;
        }
        if (b.lag) {
            const auto difference = [&](MatrixXd& z) {
                for (Eigen::Index j = 0; j < z.cols(); ++j)
                    for (std::size_t i = 0; i+b.lag < count; ++i)
                        if (weights[i]) z(i, j) -= z(i+b.lag, j);
            };
            difference(x);
            difference(y);
        }
        x.array().colwise() *= weights.array();
        y.array().colwise() *= weights.array();
        if (!x.allFinite() || !y.allFinite()) throw Error("Gaussian calibration: non-finite Jacobian");
        consume(x, y);
    }
}

// Convert the local moments to the same coordinates as the nonlinear
// object fit. Scale by the sensitivity at the centre of the parameter box
// so normalizing does not undo the vanishing slope at an active bound.
MatrixXd tangent(const Region& b, const Model& m, const MatrixXd& gram) {
    MatrixXd result = MatrixXd::Zero(gram.rows(), gram.cols());
    for (std::size_t j = 0; j < m.components.size(); ++j) {
        const auto* seed = b.data.initial[j].v;
        const Matrix current = lower(m.components[j].v+4);
        const Matrix frame = current.triangularView<Eigen::Lower>().solve(lower(seed+4)).transpose();
        auto block = result.block<10,10>(10*j, 10*j);
        const auto local = gram.block<10,10>(10*j, 10*j).selfadjointView<Eigen::Lower>();
        Eigen::Matrix<double,10,10> reference;
        for (int k = 0; k < 10; ++k) {
            Gaussian unit{}, zero{};
            unit.v[k] = 1.;
            double row[10];
            fit_gradient(b.opt, seed, m.coordinates.data()+10*j, frame, unit.v, row);
            block.row(k) = Eigen::Map<const Eigen::RowVector<double,10>>(row);
            fit_gradient(b.opt, seed, zero.v, frame, unit.v, row);
            reference.row(k) = Eigen::Map<const Eigen::RowVector<double,10>>(row);
        }
        for (int k = 0; k < 10; ++k) {
            const double scale = reference.col(k).dot(local * reference.col(k));
            if (scale > 0.) block.col(k) /= std::sqrt(scale);
            else block.col(k).setZero();
        }
    }
    return result;
}

// On reconstruction exposures solve X_A R ~= [D_A, r_A], with X the
// object Jacobian, D the geometry Jacobian and r = measured - predicted.
// On different matching exposures use [D_B, r_B] - X_B R. Each region has
// its own R. The reduced geometry system is common to all the heights.
VectorXd direction(const Controls& c, std::span<const Region> regions, const State& state,
                   double penalty, GaussianCalibrationStep& report) {
    const auto p = c.offset.size();
    const Variations changes(c);
    MatrixXd normal = MatrixXd::Zero(p+1, p+1);
    VectorXd fixed = VectorXd::Zero(p);
    for (std::size_t i = 0; i < regions.size(); ++i) {
        const auto& b = regions[i];
        const auto& m = state.models[i];
        const auto q = 10 * m.components.size();
        MatrixXd gram = MatrixXd::Zero(q, q), rhs = MatrixXd::Zero(q, p+1);
        jacobian(b, state.geometry, m, b.data.train, changes, [&](const MatrixXd& x, const MatrixXd& y) {
            gram.selfadjointView<Eigen::Lower>().rankUpdate(x.transpose());
            rhs.noalias() += x.transpose() * y;
        });
        // Use a scaled pseudoinverse. An unseen or frozen component, or
        // two coincident components, must not make the whole fit singular.
        const MatrixXd transform = tangent(b, m, gram);
        gram = transform.transpose() * (gram.selfadjointView<Eigen::Lower>() * transform);
        Eigen::SelfAdjointEigenSolver<MatrixXd> eig(gram);
        if (eig.info() != Eigen::Success) throw Error("Gaussian calibration: object eigensolve failed");
        const auto& values = eig.eigenvalues();
        const int rank = int((values.array() > 1.e-10 * values.maxCoeff()).count());
        report.object_rank.push_back(rank);
        MatrixXd response = MatrixXd::Zero(q, p+1);
        if (rank) {
            const MatrixXd basis = transform * eig.eigenvectors().rightCols(rank);
            response.noalias() = basis * (values.tail(rank).cwiseInverse().asDiagonal() * (basis.transpose()*rhs));
        }
        jacobian(b, state.geometry, m, b.data.matching, changes, [&](const MatrixXd& x, MatrixXd& y) {
            fixed += y.leftCols(p).colwise().squaredNorm().transpose();
            y.noalias() -= x * response;
            normal.noalias() += y.transpose() * y;
        });
    }
    if (!normal.allFinite()) throw Error("Gaussian calibration: non-finite profile system");
    MatrixXd lhs = normal.topLeftCorner(p, p);
    int j = 0;
    for (const auto& [key, _] : c.bounds) {
        report.surviving[key] = fixed[j] ? std::sqrt(lhs(j,j)/fixed[j]) : 0.;
        ++j;
    }
    // Inspect rank relative to the unprofiled derivatives before adding
    // damping. Do not fill a geometry ambiguity from the prior alone.
    const VectorXd scale = fixed.cwiseMax(1.e-100).cwiseSqrt().cwiseInverse();
    Eigen::SelfAdjointEigenSolver<MatrixXd> eig(scale.asDiagonal()*lhs*scale.asDiagonal(), Eigen::EigenvaluesOnly);
    if (eig.info() != Eigen::Success) throw Error("Gaussian calibration: geometry eigensolve failed");
    report.geometry_rank = int((eig.eigenvalues().array() > 1.e-10).count());
    if (report.geometry_rank < p) return VectorXd::Zero(p);
    const VectorXd rhs = normal.topRightCorner(p, 1) - penalty * c.offset;
    lhs.diagonal().array() += penalty + 1.e-3 * lhs.diagonal().array();
    return bounded_step(lhs, rhs, c.offset);
}

struct Split {
    enum Role { train, matching, validation, held, clock };
    std::map<std::pair<int,int>, Role> frames;
    void claim(int stretch, int frame, Role role) {
        auto [it, fresh] = frames.emplace(std::pair{stretch, frame}, role);
        if (!fresh && it->second != role)
            throw Error("Gaussian calibration: exposure reused across roles");
    }
    void add(const Acquisition& acq, const Detector& d, Role role) {
        check_detector(acq, d);
        for (const auto& v : d.views) claim(v.stretch, v.frame, role);
    }
    Scores check(const Acquisition& acq, const Measurements& m, Role role, int lag) {
        add(acq, m.detector, role);
        if (lag < 0 || lag >= m.detector.cols) throw Error("Gaussian calibration: invalid column_lag");
        if (!m.values) throw Error("Gaussian calibration: missing measurements");
        Scores sum;
        for (std::size_t i = 0, n = m.detector.pixels(); i < n; ++i) {
            const auto weight = m.weights ? m.weights[i] : 1.f;
            check_measurement(m.values[i], weight);
            sum.lines += weight;
            if (lag && i % m.detector.cols < std::size_t(m.detector.cols-lag))
                sum.differences += measurement_weight(m.weights, i, lag);
        }
        if (!sum.objective(lag)) throw Error("Gaussian calibration: no positive-weight measurements or pairs");
        return sum;
    }
    calibration::BeamPhase time(const Acquisition& acq, const BeamTrace& t) {
        const auto& stretches = acq.scans.front().stretches;
        if (t.stretch < 0 || std::size_t(t.stretch) >= stretches.size() || t.centres.empty())
            throw Error("Gaussian calibration: invalid beam trace");
        const auto& s = stretches[t.stretch];
        const auto n = t.levels.size() / t.centres.size();
        if (t.first < s.first || t.first >= s.end || n > std::size_t(s.end - t.first))
            throw Error("Gaussian calibration: beam trace outside recorded stretch");
        for (std::size_t i = 0; i < n; ++i) claim(t.stretch, t.first + int(i), clock);
        auto result = calibration::fit_beam_phase(t.levels, t.centres, acq.rows, acq.period_s, t.raster_s,
                                                  acq.rows_from_middle);
        if (!result.usable) throw Error("Gaussian calibration: beam phase failed repeatability or support checks");
        return result;
    }
};

void check_controls(const Geometry& g, const GaussianCalibrationOptions& o) {
    if (o.cycles < 0 || (o.cycles > 0) != !o.bounds.empty() || (!o.cycles && !o.beam) ||
        !(o.prior >= 0 && std::isfinite(o.prior)) || !(o.minimum_gain >= 0 && o.minimum_gain < 1))
        throw Error("Gaussian calibration: invalid cycles, bounds, prior or minimum gain");
    if (o.object.cached_float || o.object.sampled || o.object.footprint || o.object.checkpoints.visit ||
        !o.object.checkpoints.steps.empty())
        throw Error("Gaussian calibration requires the direct double precision line model without checkpoints");
    for (const auto& [key, bound] : o.bounds) {
        if (!(bound > 0 && std::isfinite(bound))) throw Error("Gaussian calibration: invalid bound for " + key);
        if (key == "row_time" || key == "scan0.axial_scale" || key == "map.ev.i0j1")
            throw Error("Gaussian calibration: row timing and encoder rates are fixed");
    }
    // A middle reference alone still permits a linear velocity correction.
    // Anchor both ends of each stretch's motion curve to the supplied pose.
    for (std::size_t j = 0; j < g.motion.size(); ++j) {
        const auto st = g.motion[j].stretch;
        if (j && j+1 < g.motion.size() && st == g.motion[j-1].stretch && st == g.motion[j+1].stretch) continue;
        const auto name = "motion." + std::to_string(j);
        if (o.bounds.contains(name+".angle") || o.bounds.contains(name+".row"))
            throw Error("Gaussian calibration: endpoint angle and lift are fixed to anchor encoder rates");
    }
}
}  // namespace
}  // namespace kernel::gauss

GaussianCalibrationResult refine_gaussians(const Acquisition& acq, const Geometry& start,
                                            std::span<const GaussianRegion> input,
                                            const GaussianCalibrationOptions& opt, Device dev) {
    using namespace kernel::gauss;
    if (input.empty() || acq.scans.size() != 1) throw Error("Gaussian calibration requires regions from one scan");
    if (dev == Device::CUDA && !cuda_available()) throw Error("projector: CUDA unavailable");
    kernel::check_geometry(acq, start);
    check_controls(start, opt);
    GaussianCalibrationResult out;
    out.regions.resize(input.size());
    Split split;
    double weight = 0;
    std::vector<Scores> validation_weight;
    std::vector<Region> regions;
    std::map<std::pair<const float*, std::size_t>, detail::Array<float>> volumes;
    for (const auto& r : input) {
        check(r.initial, opt.object.cutoff);
        if (r.grid.slab_origins.size() > 1) throw Error("Gaussian calibration requires one contiguous grid per region");
        kernel::check_initial(r.background, r.grid.voxels());
        split.check(acq, r.train, Split::train, opt.column_lag);
        weight += split.check(acq, r.matching, Split::matching, opt.column_lag).objective(opt.column_lag);
        validation_weight.push_back(split.check(acq, r.validation, Split::validation, opt.column_lag));
        if (r.held_out) split.add(acq, *r.held_out, Split::held);
        const float* volume = r.background.empty() ? nullptr : r.background.data();
        if (volume && dev != Device::CPU) {
            auto [it, fresh] = volumes.try_emplace(std::pair{volume, r.background.size()}, dev);
            if (fresh) it->second.put(volume, r.background.size());
            volume = it->second.data();
        }
        regions.push_back({r, volume, acq, dev, opt.object, opt.column_lag});
    }
    Geometry anchored = start;
    if (opt.beam) {
        out.clock = split.time(acq, *opt.beam);
        anchored.parameters.row_time = out.clock->delay_s / acq.period_s;
    }
    kernel::Controls controls{acq, anchored, opt.bounds, VectorXd::Zero(opt.bounds.size())};
    auto& x = controls.offset;
    if (opt.cycles) kernel::check_geometry(acq, controls.at(x));  // validate names before reconstruction

    const auto solve = [&](const Geometry& g, const State* warm) {
        State s{g, std::vector<Model>(input.size())};
        for (std::size_t i = 0; i < input.size(); ++i) {
            auto& model = s.models[i];
            if (warm) model.coordinates = warm->models[i].coordinates;
            const int iterations = regions[i].refit(g, model);
            out.regions[i].total_iterations += iterations;
            s.cost += regions[i].loss(g, model, input[i].matching).objective(opt.column_lag);
        }
        return s;
    };
    const State baseline = solve(start, nullptr);
    for (auto& r : out.regions) r.initial_iterations = r.total_iterations;
    // Some callers already constructed their training volume at exactly
    // this independent clock estimate. Do not fit that same model twice.
    const double input_delay = calibration::geometry_calibration::row_time_of(acq, start.parameters);
    State current = opt.beam && anchored.parameters.row_time != input_delay ? solve(anchored, nullptr) : baseline;
    const double penalty = opt.prior * opt.prior * current.cost;
    for (int cycle = 0; cycle < opt.cycles && current.cost > 0; ++cycle) {
        auto& info = out.steps.emplace_back();
        info.matching_before = std::sqrt(current.cost / weight);
        const auto delta = direction(controls, regions, current, penalty, info);
        bool moved = false;
        for (double f = 1; f >= 1./64; f *= .5) {
            const VectorXd next = (x + f*delta).cwiseMax(-1.).cwiseMin(1.);
            if ((next-x).lpNorm<Eigen::Infinity>() < 1.e-6) break;
            const Geometry g = controls.at(next);
            try {
                kernel::check_geometry(acq, g);
            } catch (const Error&) {
                continue;  // e.g. a detector map that folds at this step length
            }
            ++info.trials;
            State candidate = solve(g, &current);
            if (candidate.cost + penalty*next.squaredNorm() < current.cost + penalty*x.squaredNorm()) {
                x = next;
                current = std::move(candidate);
                moved = true;
                break;
            }
        }
        info.matching_after = std::sqrt(current.cost / weight);
        if (opt.log) opt.log(calibration::fmt("Gaussian calibration cycle %d, rank %d, %d trials, matching RMS %.8g -> %.8g",
                                              cycle+1, info.geometry_rank, info.trials, info.matching_before, info.matching_after));
        if (!moved) break;
    }

    // Only one candidate ever sees the validation values. On rejection
    // restore BOTH the original geometry and its training-only object fit.
    out.accepted = true;
    for (std::size_t i = 0; i < input.size(); ++i) {
        auto& r = out.regions[i];
        const auto error = [&](const State& s) {
            const auto cost = regions[i].loss(s.geometry, s.models[i], input[i].validation);
            const auto sum = validation_weight[i];
            return Scores{std::sqrt(cost.lines / sum.lines),
                          opt.column_lag ? std::sqrt(cost.differences / sum.differences) : 0.};
        };
        const auto before = error(baseline), proposed = error(current);
        r.validation_before = before.lines;
        r.validation_candidate = proposed.lines;
        r.difference_before = before.differences;
        r.difference_candidate = proposed.differences;
        if (!(r.validation_candidate < (1.-opt.minimum_gain)*r.validation_before)) out.accepted = false;
        if (opt.column_lag && !(r.difference_candidate < (1.-opt.minimum_gain)*r.difference_before)) out.accepted = false;
    }
    const State& selected = out.accepted ? current : baseline;
    out.geometry = selected.geometry;
    out.candidate_changes = controls.changes(x);
    if (opt.beam) out.candidate_changes["row_time"] = anchored.parameters.row_time - input_delay;
    out.changes = out.candidate_changes;
    if (!out.accepted) for (auto& [key, value] : out.changes) value = 0;
    for (std::size_t i = 0; i < input.size(); ++i) {
        auto& r = out.regions[i];
        r.initial_components = baseline.models[i].components;
        r.components = selected.models[i].components;
        if (auto* d = input[i].held_out) {
            r.initial_prediction = regions[i].predict(start, baseline.models[i], *d);
            r.prediction = out.accepted ? regions[i].predict(selected.geometry, selected.models[i], *d) : r.initial_prediction;
        }
    }
    return out;
}
}  // namespace vc_tomography::projection
