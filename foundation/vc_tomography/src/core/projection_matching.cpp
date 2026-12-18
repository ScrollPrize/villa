#include "vc_tomography/projection_matching.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <random>
#include <set>
#include <tuple>
#include <Eigen/Dense>
#include "calibration/geometry_controls.hpp"
#include "common/projector_plan.hpp"
#include "core/projector_cgls.hpp"
#include "cpu/each.hpp"

namespace vc_tomography::projection {
namespace gc = calibration::geometry_calibration;

std::vector<std::array<double, 2>> pair_offsets(const Acquisition& acq, const Geometry& g, const std::vector<RayPair>& pairs) {
    if (pairs.empty()) return {};
    std::vector<View> views;
    views.reserve(2 * pairs.size());
    for (const auto& p : pairs) {
        views.push_back(p.a);
        views.push_back(p.b);
    }
    const auto lines = rays(acq, g, views);
    std::vector<std::array<double, 2>> out(pairs.size());
    for (std::size_t i = 0; i < pairs.size(); ++i) {
        const Line& a = lines[2 * i];
        const Line& b = lines[2 * i + 1];
        // Compare at one physical depth. The shorter angular bisector
        // treats the two views symmetrically, even for opposite beams.
        const auto horizontal = [](const Line& r) {
            return Eigen::Vector2d(r.direction[0], r.direction[1]).normalized();
        };
        const Eigen::Vector2d u = horizontal(a), v = horizontal(b);
        const Eigen::Vector2d along = (u + (u.dot(v) < 0 ? -v : v)).normalized();
        const Eigen::Vector2d across(along[1], -along[0]);
        const Eigen::Map<const Eigen::Vector2d> xy(pairs[i].xy.data());
        const auto cross = [&](const Line& r) {
            const Eigen::Map<const Eigen::Vector3d> p(r.point.data()), d(r.direction.data());
            const double t = along.dot(xy - p.head<2>()) / along.dot(d.head<2>());
            return Eigen::Vector3d(p + t * d);
        };
        const Eigen::Vector3d diff = cross(b) - cross(a);
        if (!diff.allFinite()) throw Error("projector: invalid comparison plane for matched rays");
        out[i] = {diff[2], across.dot(diff.head<2>())};
    }
    return out;
}

namespace kernel {
namespace {
using Eigen::MatrixXd;
using Eigen::VectorXd;
using vc_tomography::cpu::each;

struct Controls {
    const Acquisition& acq;
    const Geometry& start;
    const MatchOptions& opt;
    VectorXd offset;  // in units of each parameter's bound

    std::map<std::string, double> changes(const VectorXd& x) const {
        auto out = opt.bounds;
        int i = 0;
        for (auto& [name, bound] : out) bound *= x[i++];
        return out;
    }
    Geometry at(const VectorXd& x) const {
        auto updates = changes(x);
        Geometry g = start;
        g.divergence = divergence_of(acq, start);
        const auto apply = [&](const std::string& name, double& v) {
            auto it = updates.find(name);
            if (it != updates.end()) {
                v += it->second;
                updates.erase(it);
            }
        };
        apply("divergence", g.divergence);
        if (g.magnification.empty()) g.magnification.assign(acq.scans.size(), 1.);
        for (std::size_t i = 0; i < g.magnification.size(); ++i)
            if (i != std::size_t(acq.anchor)) apply("scan" + std::to_string(i) + ".magnification", g.magnification[i]);
        for (std::size_t i = 0; i < g.motion.size(); ++i) {
            const auto prefix = "motion." + std::to_string(i);
            apply(prefix + ".column", g.motion[i].column);
            apply(prefix + ".row", g.motion[i].row);
            apply(prefix + ".angle", g.motion[i].angle);
            apply(prefix + ".roll", g.motion[i].roll);
            apply(prefix + ".log_magnification", g.motion[i].log_magnification);
            apply(prefix + ".radial", g.motion[i].radial);
            apply(prefix + ".decenter_x", g.motion[i].decenter_x);
            apply(prefix + ".decenter_y", g.motion[i].decenter_y);
        }
        g.parameters = gc::offset_parameters(acq, start.parameters, updates);
        return g;
    }
};

// One stratified draw over all positive-weight pixels. The subset is fixed
// for the whole fit. Build rows only for those detector rows it touches.
struct Sample {
    Detector detector;
    std::vector<std::size_t> pixels;
    VectorXd observed, weight;

    static bool usable(const Detector& d, const float* w, std::size_t i, int lag) {
        return (!w || w[i] > 0) && (!lag || (i % d.cols + lag < std::size_t(d.cols) && (!w || w[i + lag] > 0)));
    }

    Sample(const Detector& d, const float* b, const float* w, std::size_t valid, std::size_t count, int lag)
        : detector(d), observed(count), weight(count) {
        detector.views.clear();
        detector.rows = 1;
        std::mt19937_64 engine(0x61786973);
        const auto pick = [&](std::size_t i) {
            const auto size = valid / count;
            return i * size + std::min(i, valid % count) + engine() % (size + (i < valid % count));
        };
        std::size_t next = pick(0), seen = 0, taken = 0, previous = SIZE_MAX;
        for (std::size_t i = 0, total = d.pixels(); i < total; ++i) {
            if (!usable(d, w, i, lag)) continue;
            if (seen++ != next) continue;
            const auto row = i / d.cols;
            if (row != previous) {
                View view = d.views[row / d.rows];
                view.row += d.row_step * (row % d.rows);
                detector.views.push_back(view);
                previous = row;
            }
            const auto pixel = (detector.views.size() - 1) * d.cols + i % d.cols;
            pixels.push_back(pixel);
            observed[taken] = b[i];
            weight[taken] = w ? w[i] : 1.;
            if (lag) {
                pixels.push_back(pixel + lag);
                observed[taken] -= b[i + lag];
                // Independent observations, so their variances add.
                weight[taken] = w ? 1. / (1. / w[i] + 1. / w[i + lag]) : .5;
            }
            if (++taken == count) break;
            next = pick(taken);
        }
    }
};

// Minimize the damped quadratic inside the total displacement bounds.
// Clipping the unconstrained answer can give the wrong step in every
// correlated free parameter (e.g. a tile translation and its axis column).
VectorXd bounded_step(const MatrixXd& normal, const VectorXd& rhs, const VectorXd& x) {
    VectorXd candidate = normal.ldlt().solve(rhs);
    if (!candidate.allFinite()) throw Error("projector: failed to solve for parameter changes");
    if ((x + candidate).lpNorm<Eigen::Infinity>() <= 1) return candidate;

    const int n = int(x.size());
    VectorXd step = VectorXd::Zero(n);
    std::vector<int> face(n);  // -1 at lower bound, +1 at upper, 0 free
    for (Eigen::Index iter = 0; iter < 4 * x.size() + 8; ++iter) {
        // Stop at the first boundary reached by a free parameter.
        double fraction = 1;
        int hit = -1, side = 0;
        for (int i = 0; i < n; ++i) {
            if (face[i] || std::abs(x[i] + candidate[i]) <= 1) continue;
            const int sign = x[i] + candidate[i] > 0 ? 1 : -1;
            const double remaining = sign - x[i] - step[i];
            const double f = remaining == 0 ? 0 : remaining / (candidate[i] - step[i]);
            if (f <= fraction) {
                fraction = f;
                hit = i;
                side = sign;
            }
        }
        if (hit >= 0) {
            step += std::max(0., fraction) * (candidate - step);
            face[hit] = side;
            step[hit] = side - x[hit];
        } else {
            step = candidate;
            // At a constrained optimum no active variable can improve
            // the objective by moving back into the box.
            const VectorXd gradient = normal * step - rhs;
            double violation = 1e-12 * rhs.lpNorm<Eigen::Infinity>();
            for (int i = 0; i < n; ++i) {
                const double v = face[i] * gradient[i];
                if (v > violation) {
                    violation = v;
                    hit = i;
                }
            }
            if (hit < 0) return step;
            face[hit] = 0;
        }
        MatrixXd lhs = normal;
        VectorXd b = rhs;
        for (int i = 0; i < n; ++i) {
            if (!face[i]) continue;
            b -= lhs.col(i) * step[i];
            lhs.col(i).setZero();
            lhs.row(i).setZero();
            lhs(i, i) = 1.;
            b[i] = step[i];
        }
        candidate = lhs.ldlt().solve(b);
        if (!candidate.allFinite()) throw Error("projector: non-finite bounded step");
    }
    // Retain the last feasible step if the active set cycles. Backtracking
    // still requires an actual decrease of the nonlinear objective.
    return step;
}

class Matcher {
  public:
    Matcher(Controls& controls, const Grid& grid, const Sample& sample, Device dev)
        : c(controls), grid(grid), sample(sample), device(dev), offsets(dev), packed(lattice(grid, offsets)), rays(dev), derivatives(dev),
          n(sample.observed.size()), sub(sample.detector.row_samples * sample.detector.col_samples * sample.detector.time_samples) {
        if (sample.pixels.size() > PTRDIFF_MAX / sizeof(Differential) / sub ||
            n + 2 * c.opt.pairs.size() > PTRDIFF_MAX / sizeof(double) / c.opt.bounds.size())
            throw Error("projector: oversized matching problem");
        if (!c.opt.pairs.empty()) pair_weight = sample.weight.sum() * c.opt.pair_scale * c.opt.pair_scale / c.opt.pairs.size();
        host.resize(sample.pixels.size() * sub);
        result.resize(host.size());
        derivatives.ensure(host.size());
    }

    MatchStep step(const float* volume, int cycle) {
        MatchStep out;
        out.cycle = cycle;
        auto& x = c.offset;
        const auto current = c.at(x);
        VectorXd residual = evaluate(current, volume);
        const double cost = loss(residual);
        if (penalty < 0) penalty = c.opt.prior * c.opt.prior * cost;
        out.before = out.after = std::sqrt(cost / sample.weight.sum());
        out.pair_before = out.pair_after = pair_rms(residual);
        if (cost == 0) return out;
        MatrixXd jacobian(residual.size(), x.size());
        difference_groups(current, jacobian, [&](const std::vector<int>& columns, const std::vector<int>& owner) {
            // Only the ray geometry is differenced. The derivative of the
            // integral along each ray is evaluated once, on the device.
            constexpr double h = 1e-4;
            VectorXd left = x, right = x;
            for (int j : columns) {
                left[j] -= h;
                right[j] += h;
            }
            const auto gl = c.at(left), gr = c.at(right);
            const auto minus = prepare(c.acq, gl, grid, sample.detector, rows);
            const auto plus = prepare(c.acq, gr, grid, sample.detector, other);
            each(n, [&](std::size_t i) {
                const int j = owner[i];
                if (j < 0) return;
                jacobian(i, j) = combine(i, [&](std::size_t index, int k) {
                    const auto a = subray(minus, sample.pixels[index], k);
                    const auto b = subray(plus, sample.pixels[index], k);
                    const auto& grad = result[index * sub + k].gradient;
                    double v = 0;
                    for (int m = 0; m < 3; ++m)
                        v += (b.p[m] - a.p[m]) * grad.p[m] + (b.d[m] - a.d[m]) * grad.d[m];
                    return v;
                }) / (2 * h);
            });
            const auto l = pair_offsets(c.acq, gl, c.opt.pairs), r = pair_offsets(c.acq, gr, c.opt.pairs);
            for (std::size_t i = 0; i < l.size(); ++i) {
                const int j = owner[n + i];
                if (j < 0) continue;
                for (int k = 0; k < 2; ++k) jacobian(n + 2 * i + k, j) = (r[i][k] - l[i][k]) / (2 * h);
            }
        });
        VectorXd weights(residual.size());
        loss(residual, &weights);
        weights = weights.cwiseSqrt();
        jacobian.array().colwise() *= weights.array();
        residual.array() *= weights.array();
        if (!jacobian.allFinite()) throw Error("projector: non-finite projection Jacobian");
        MatrixXd normal = jacobian.transpose() * jacobian;
        const VectorXd rhs = -(jacobian.transpose() * residual + penalty * x);
        // Report the rank before adding priors. A small residual cannot
        // distinguish two physically indistinguishable controls.
        const VectorXd scale = normal.diagonal().cwiseMax(1e-100).cwiseSqrt().cwiseInverse();
        const MatrixXd corr = scale.asDiagonal() * normal * scale.asDiagonal();
        const Eigen::SelfAdjointEigenSolver<MatrixXd> spectrum(corr, Eigen::EigenvaluesOnly);
        out.rank = (spectrum.eigenvalues().array() > 1e-8).count();
        normal.diagonal().array() += penalty + 1e-3 * normal.diagonal().array() + 1e-15 * cost;
        const VectorXd delta = bounded_step(normal, rhs, x);
        // A trial must actually improve predictions at this volume, including
        // finite pixel and gate integration and any change of traversal axis.
        for (double f = 1; f >= 1. / 128; f *= 0.5) {
            const VectorXd trial = (x + f * delta).cwiseMax(-1).cwiseMin(1);
            if ((trial - x).lpNorm<Eigen::Infinity>() < 1e-9) break;
            auto geometry = c.at(trial);
            try {
                check_geometry(c.acq, geometry);
            } catch (const Error&) {
                continue;  // e.g. a detector map which would fold over
            }
            const auto updated = evaluate(geometry, volume);
            const double candidate = loss(updated);
            if (candidate + penalty * trial.squaredNorm() < cost + penalty * x.squaredNorm()) {
                x = trial;
                out.after = std::sqrt(candidate / sample.weight.sum());
                out.pair_after = pair_rms(updated);
                out.fraction = f;
                break;
            }
        }
        return out;
    }

  private:
    Controls& c;
    const Grid& grid;
    const Sample& sample;
    Device device;
    detail::Array<double> offsets;
    Lattice packed;
    detail::Array<Ray> rays;
    detail::Array<Differential> derivatives;
    std::size_t n;
    int sub;
    double penalty = -1;
    double pair_weight = 0;
    std::vector<Row> rows, other;
    std::vector<Ray> host;
    std::vector<Differential> result;

    // Color finite differences by disjoint residual support. A column
    // depending on one motion knot only affects nearby exposures in one
    // stretch. Within a group every residual sees at most one change, so
    // the usual two evaluations give the same central differences.
    template <class F>
    void difference_groups(const Geometry& g, MatrixXd& jacobian, F evaluate_group) const {
        std::vector<int> owner(n + c.opt.pairs.size());
        std::vector<std::pair<int, std::size_t>> pending;
        int col = 0;
        for (const auto& [name, bound] : c.opt.bounds) {
            if (name.starts_with("motion.")) {
                // Controls::at has already checked the full name and index.
                pending.emplace_back(col, std::stoul(name.substr(7)));
                jacobian.col(col).setZero();
            } else {
                std::fill(owner.begin(), owner.end(), col);
                evaluate_group({col}, owner);
            }
            ++col;
        }
        if (pending.empty()) return;

        // One stored interval spans at least one frame period. Enclose
        // every row, aperture sample and gate time, including a gap in
        // the encoder record. Both pixels of a column difference share
        // this exposure. A matched pair depends on BOTH exposures.
        const double radius = std::ceil(0.5 * (1. + c.acq.rows * std::abs(gc::row_time_of(c.acq, g.parameters))));
        std::vector<std::vector<std::size_t>> affected(g.motion.size());
        const auto include = [&](const View& v, std::size_t i) {
            const auto first = motion_knots(g.motion, v, v.frame - radius).first;
            const auto end = motion_knots(g.motion, v, v.frame + radius).end;
            for (auto k = first; k < end; ++k) affected[k].push_back(i);
        };
        for (std::size_t i = 0; i < n; ++i) {
            const auto pixel = sample.pixels[c.opt.column_lag ? 2 * i : i];
            include(sample.detector.views[pixel / sample.detector.cols], i);
        }
        for (std::size_t i = 0; i < c.opt.pairs.size(); ++i) {
            include(c.opt.pairs[i].a, n + i);
            include(c.opt.pairs[i].b, n + i);
        }
        while (!pending.empty()) {
            std::fill(owner.begin(), owner.end(), -1);
            std::vector<int> group;
            std::erase_if(pending, [&](const auto& item) {
                const auto& indices = affected[item.second];
                if (indices.empty()) return true;
                for (auto i : indices) if (owner[i] >= 0) return false;
                for (auto i : indices) owner[i] = item.first;
                group.push_back(item.first);
                return true;
            });
            if (!group.empty()) evaluate_group(group, owner);
        }
    }

    // The same linear combination of integrated values and sensitivities.
    template <class F>
    double combine(std::size_t i, F value) const {
        const auto average = [&](std::size_t index) {
            double sum = 0;
            for (int k = 0; k < sub; ++k) sum += value(index, k);
            return sum / sub;
        };
        return c.opt.column_lag ? average(2 * i) - average(2 * i + 1) : average(i);
    }

    VectorXd evaluate(const Geometry& g, const float* volume) {
        const auto plan = prepare(c.acq, g, grid, sample.detector, rows);
        each(sample.pixels.size(), [&](std::size_t i) {
            for (int k = 0; k < sub; ++k) host[i * sub + k] = subray(plan, sample.pixels[i], k);
        });
        rays.put(host.data(), host.size());
        VC_TOMOGRAPHY_ON(device, differentiate, Differentiate{packed, rays.data(), volume, derivatives.data()}, host.size());
        derivatives.get(result.data(), host.size());
        const auto offsets = pair_offsets(c.acq, g, c.opt.pairs);
        VectorXd residual(n + 2 * offsets.size());
        each(n, [&](std::size_t i) {
            residual[i] = combine(i, [&](std::size_t index, int k) {
                return result[index * sub + k].value;
            }) - sample.observed[i];
        });
        for (std::size_t i = 0; i < offsets.size(); ++i)
            for (int k = 0; k < 2; ++k) residual[n + 2 * i + k] = offsets[i][k];
        if (!residual.allFinite()) throw Error("projector: non-finite matching residual");
        return residual;
    }

    double pair_rms(const VectorXd& residual) const {
        const auto count = c.opt.pairs.size();
        return count ? std::sqrt(residual.tail(2 * count).squaredNorm() / count) : 0;
    }

    double loss(const VectorXd& residual, VectorXd* weights = nullptr) const {
        double total = 0;
        const auto add = [&](std::size_t i, double r, double h, double weight, int components) {
            const bool outlier = h && r > h;
            total += weight * (outlier ? h * (2 * r - h) : r * r);
            if (weights) weights->segment(i, components).setConstant(outlier ? weight * h / r : weight);
        };
        for (std::size_t i = 0; i < n; ++i) add(i, std::abs(residual[i]), c.opt.huber, sample.weight[i], 1);
        // A single robust weight for both components preserves the direction
        // of a pair residual. Its influence is independent of the sample count.
        for (std::size_t i = n; i < std::size_t(residual.size()); i += 2) {
            add(i, residual.segment<2>(i).norm(), c.opt.pair_huber, pair_weight, 2);
        }
        return total;
    }
};
}  // namespace
}  // namespace kernel

MatchResult refine(const Acquisition& acq, const Geometry& start, const Grid& grid, const Measurements& train,
                   const MatchOptions& opt, const Detector& test, Device dev, const Measurements* matching) {
    const auto voxels = grid.voxels();
    kernel::check_initial(opt.initial_volume, voxels);
    kernel::check_geometry(acq, start);
    const auto& match = matching ? *matching : train;
    if (dev == Device::CUDA && !cuda_available()) throw Error("projector: CUDA unavailable");
    if (opt.cycles < 0 || opt.iterations < 0 || opt.matching_steps <= 0 || !opt.samples ||
        (opt.cycles && opt.bounds.empty())) throw Error("projector: supply measurements, positive iteration counts and fit bounds");
    if (!opt.iterations && (opt.initial_volume.empty() || opt.cycles != 1 || matching || opt.ridge || opt.ramp_limit != 1))
        throw Error("projector: zero iterations require a fixed initial volume, one cycle, training data for matching and no CGLS options");
    for (double v : {opt.ridge, opt.huber, opt.prior, opt.pair_scale, opt.pair_huber})
        if (!(v >= 0 && std::isfinite(v))) throw Error("projector: invalid matching option");
    if (opt.pairs.empty() != (opt.pair_scale == 0))
        throw Error("projector: supply both matched pairs and a positive pair_scale");
    if (!(opt.ramp_limit >= 1 && std::isfinite(opt.ramp_limit)))
        throw Error("projector: ramp_limit must be finite and at least 1");
    for (const auto& [key, bound] : opt.bounds)
        if (!(bound > 0 && std::isfinite(bound))) throw Error("projector: expected positive finite bound for " + key);
    if (opt.column_lag < 0 || opt.column_lag >= match.detector.cols)
        throw Error("projector: column_lag must be nonnegative and smaller than the matching window width");
    std::set<std::tuple<int, int, int>> held;
    if (!test.views.empty()) {
        kernel::check_detector(acq, test);
        for (const auto& v : test.views) held.emplace(v.scan, v.stretch, v.frame);
    }
    for (const auto& p : opt.pairs) {
        for (const auto& v : {p.a, p.b})
            if (held.count({v.scan, v.stretch, v.frame})) throw Error("projector: held-out frame also appears in matched pairs");
    }
    if (!opt.pairs.empty()) pair_offsets(acq, start, opt.pairs);
    const auto validate = [&](const Measurements& data) {
        const auto& d = data.detector;
        kernel::check_detector(acq, d);
        if (!data.values) throw Error("projector: missing training measurements");
        for (const auto& v : d.views) if (held.count({v.scan, v.stretch, v.frame}))
            throw Error("projector: held-out frame also appears in training or matching");
        std::size_t valid = 0;
        double sum = 0;
        for (std::size_t i = 0, n = d.pixels(); i < n; ++i) {
            const float w = data.weights ? data.weights[i] : 1;
            kernel::check_measurement(data.values[i], w);
            if (!w) continue;
            if (kernel::Sample::usable(d, data.weights, i, opt.column_lag)) ++valid;
            sum += w;
        }
        if (!sum) throw Error("projector: no positive-weight measurements");
        return std::pair{sum, valid};
    };
    const auto [sum_weight, count] = validate(train);
    const auto eligible = matching ? validate(match).second : count;
    if (opt.cycles && !eligible) throw Error("projector: no positive-weight pairs at this column_lag");
    MatchResult out;
    kernel::Controls controls{acq, start, opt, Eigen::VectorXd::Zero(opt.bounds.size())};
    out.geometry = controls.at(controls.offset);
    const auto predict = [&](const float* volume, std::vector<float>& intensity) {
        std::vector<float> y;
        if (!test.views.empty()) {
            Projector plan(acq, out.geometry, grid, test, dev);
            detail::Array<float> tmp(dev);
            y.resize(test.pixels());
            tmp.ensure(y.size());
            if (opt.predict_transmission) {
                detail::Array<float> values(dev);
                intensity.resize(y.size());
                values.ensure(y.size());
                plan.predict(volume, tmp.data(), values.data());
                values.get(intensity.data(), intensity.size());
            } else plan.forward(volume, tmp.data());
            tmp.get(y.data(), y.size());
        }
        return y;
    };
    std::optional<kernel::Sample> sample;
    std::optional<kernel::Matcher> matcher;
    if (opt.cycles) {
        out.samples = std::min(opt.samples, eligible);
        sample.emplace(match.detector, match.values, match.weights, eligible, out.samples, opt.column_lag);
        matcher.emplace(controls, grid, *sample, dev);
    }
    const auto update = [&](const float* volume, int cycle) {
        bool changed = false;
        for (int j = 0; j < opt.matching_steps; ++j) {
            const auto step = matcher->step(volume, cycle);
            out.steps.push_back(step);
            if (opt.log) opt.log(calibration::fmt("Matching step %d, rank %d/%zu, robust RMS %.8g to %.8g",
                                                 j + 1, step.rank, opt.bounds.size(), step.before, step.after));
            if (!step.fraction) break;
            changed = true;
        }
        if (changed) out.geometry = controls.at(controls.offset);
        return changed;
    };
    if (!opt.iterations) {
        // An external reconstruction (e.g. a native-resolution FBP) only
        // needs one copy. Never allocate the CGLS work vectors or traverse
        // unsampled training rays in this mode.
        staged(dev, [&](const float* volume) {
            out.initial_prediction = predict(volume, out.initial_transmission);
            if (update(volume, 0)) out.prediction = predict(volume, out.transmission);
        }, to_device(opt.initial_volume.data(), voxels));
    } else {
        kernel::Reconstruction reconstruction(dev, grid, train.detector.pixels(), train.values, train.weights, opt.ramp_limit);
        for (int cycle = 0;; ++cycle) {
            {
                Projector plan(acq, out.geometry, grid, train.detector, dev);
                out.training_rms.push_back(reconstruction.solve(plan, opt, sum_weight, cycle, opt.cycles));
                if (opt.log) opt.log(calibration::fmt("Training RMS %.8g", out.training_rms.back()));
            }
            if (!cycle) out.initial_prediction = predict(reconstruction.solution(), out.initial_transmission);
            if (cycle == opt.cycles || !update(reconstruction.solution(), cycle)) break;
        }
        if (out.training_rms.size() > 1) out.prediction = predict(reconstruction.solution(), out.transmission);
        reconstruction.get(out.volume);
    }
    out.changes = controls.changes(controls.offset);
    if (out.prediction.empty()) {
        out.prediction = out.initial_prediction;
        out.transmission = out.initial_transmission;
    }
    return out;
}
}  // namespace vc_tomography::projection
