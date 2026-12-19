#include "vc_tomography/projection_matching.hpp"
#include "common/opposed.hpp"
#include "common/projector_fourier_plan.hpp"
#include "common/projector_plan.hpp"
#include "common/staged.hpp"
#include "core/exposure_pose.hpp"
#include "core/matching_controls.hpp"
#include "cpu/each.hpp"
#include <Eigen/LU>
#include <cmath>
#include <numbers>
#include <set>

namespace vc_tomography::projection {
namespace kernel::opposed {
namespace cpu {
template<class F> void run(F f, std::size_t n) { vc_tomography::cpu::each(n, f); }
}
namespace {
using Eigen::Vector3d;
using Eigen::Matrix3d;
using Eigen::Vector2d;

struct Tile {
    std::size_t view;
    int y, x, h, w;
    double cy() const { return .5*(h-1); }
    double cx() const { return .5*(w-1); }
};

struct Sample {
    View target, source;
    Vector3d point;  // relative to the source block, in frame, row, column order
};

struct LocalMap {
    const Acquisition& acq;
    const Geometry& geometry;
    const Detector& target;
    const Detector& source;
    const OpposedOptions& opt;
    int frames, ny, nx;

    Tile tile(std::size_t i) const {
        const int y = int((i/nx)%ny)*opt.tile_rows, x = int(i%nx)*opt.tile_cols;
        return {i/nx/ny, y, x, std::min(opt.tile_rows, target.rows-y), std::min(opt.tile_cols, target.cols-x)};
    }

    Sample sample(const Tile& t, double dy, double dx) const {
        auto v = target.views[t.view];
        const double r = t.y+t.cy()+dy, c = t.x+t.cx()+dx;
        v.row += r;
        v.col += c;
        return {v, source.views[t.view],
                {double(frames/2), r+.5*(source.rows-target.rows), .5*(source.cols+double(target.cols)-2)-c}};
    }

    // Interpolate adjacent recorded rays. Frame is a coordinate on the
    // measured stack, which may run in either direction. Evaluate both
    // endpoints with the actual row clock, encoder motion and detector map.
    std::vector<Line> lines(const std::vector<Sample>& probes) const {
        std::vector<View> poses;
        poses.reserve(2*probes.size());
        for (const auto& q : probes) {
            const auto& u = q.point;
            if (!u.allFinite() || u[0] < 0 || u[0] >= frames-1)
                throw Error("predict_opposed: direction outside source frame range");
            View b = q.source;
            b.frame += int(u[0])-frames/2;
            b.row += u[1];
            b.col += u[2];
            poses.push_back(b);
            ++b.frame;
            poses.push_back(b);
        }
        auto result = rays(acq, geometry, poses);
        for (std::size_t i = 0; i < probes.size(); ++i) {
            const double f = probes[i].point[0], w = f - std::floor(f);
            auto& first = result[2*i];
            const auto& second = result[2*i+1];
            for (int k = 0; k < 3; ++k) {
                first.point[k] += w*(second.point[k]-first.point[k]);
                first.direction[k] += w*(second.direction[k]-first.direction[k]);
            }
            result[i] = first;
        }
        result.resize(probes.size());
        return result;
    }

    // A three-coordinate match cannot remove the fourth line coordinate,
    // the slope out of the transverse plane. Report that discrepancy too.
    Vector3d error(const Line& a, const Line& b, OpposedPrediction* report = nullptr) const {
        using Map = Eigen::Map<const Vector3d>;
        const Map d(a.direction.data()), v(b.direction.data());
        const Vector3d delta = Map(b.point.data())-Map(a.point.data());
        const Vector2d n = d.head<2>().normalized();
        const double along = n.dot(v.head<2>());
        if (!(along < 0)) throw Error("predict_opposed: expected opposing transverse beams");
        const Vector2d across(n.y(), -n.x());
        const Vector3d diff = delta - v*(n.dot(delta.head<2>())/along);
        const double angle = std::atan2(across.dot(v.head<2>()), -along);
        Vector3d e{angle * (acq.per_turn/(2*std::numbers::pi)), diff.z(), across.dot(diff.head<2>())};
        if (!e.allFinite()) throw Error("predict_opposed: undefined ray correspondence");
        if (report) {
            report->position_error = std::max(report->position_error, e.tail<2>().norm());
            report->angle_error = std::max(report->angle_error, std::abs(e[0]));
            report->slope_error = std::max(report->slope_error, (d/d.head<2>().norm() - v/along).norm());
        }
        return e;
    }

    std::vector<Line> targets(const std::vector<Sample>& probes) const {
        std::vector<View> views;
        views.reserve(probes.size());
        for (const auto& q : probes) views.push_back(q.target);
        return rays(acq, geometry, views);
    }

    // Local Newton iteration. Reuse the initial derivative while the
    // residual falls. Never use an unconverged inverse for interpolation.
    void solve(std::vector<Sample>& probes) const {
        const auto fixed = targets(probes);
        const auto n = fixed.size();
        std::vector<Matrix3d> inverse(n);
        std::vector<Vector3d> residual(n);
        for (int it = 0; it <= 6; ++it) {
            const auto partner = lines(probes);
            double worst = 0;
            for (std::size_t i = 0; i < n; ++i) {
                residual[i] = error(fixed[i], partner[i]);
                worst = std::max(worst, residual[i].lpNorm<Eigen::Infinity>());
            }
            if (worst < 1.e-7) return;
            if (it == 0 || it == 3) {
                const Vector3d step{.1, .25, .25};
                auto shifted = probes;
                for (int k = 0; k < 3; ++k) {
                    for (std::size_t i = 0; i < n; ++i) {
                        shifted[i].point = probes[i].point;
                        shifted[i].point[k] += step[k];
                    }
                    const auto next = lines(shifted);
                    for (std::size_t i = 0; i < n; ++i)
                        inverse[i].col(k) = (error(fixed[i], next[i])-residual[i])/step[k];
                }
                for (auto& m : inverse) {
                    const Eigen::FullPivLU<Matrix3d> lu(m);
                    if (!lu.isInvertible()) throw Error("predict_opposed: singular local ray map");
                    m = lu.inverse();
                }
            }
            for (std::size_t i = 0; i < n; ++i) probes[i].point -= inverse[i]*residual[i];
        }
        throw Error("predict_opposed: ray map did not converge");
    }

    void prepare(std::size_t base, std::span<Patch> patches, OpposedPrediction& out) const {
        std::vector<Sample> probes;
        probes.reserve(9*patches.size());
        for (std::size_t i = 0; i < patches.size(); ++i) {
            const Tile t = tile(base+i);
            probes.push_back(sample(t, 0, 0));
            for (double s : {-1., 1.}) probes.push_back(sample(t, s*t.cy(), 0));
            for (double s : {-1., 1.}) probes.push_back(sample(t, 0, s*t.cx()));
        }
        solve(probes);
        const int shape[]{frames,source.rows,source.cols};
        for (std::size_t i = 0; i < patches.size(); ++i) {
            auto& m = patches[i];
            const Tile t = tile(base+i);
            const auto* p = probes.data() + 5*i;
            for (int k = 0; k < 3; ++k) {
                m.dy[k] = (p[2].point[k]-p[1].point[k])/std::max(t.h-1, 1);
                m.dx[k] = (p[4].point[k]-p[3].point[k])/std::max(t.w-1, 1);
                m.start[k] = p[0].point[k] - m.dy[k]*t.cy() - m.dx[k]*t.cx();
            }
        }
        probes.clear();
        for (std::size_t i = 0; i < patches.size(); ++i) {
            const Tile t = tile(base+i);
            for (double dy : {-t.cy(), 0., t.cy()}) for (double dx : {-t.cx(), 0., t.cx()}) {
                auto q = sample(t, dy, dx);
                for (int k = 0; k < 3; ++k) {
                    const auto& m = patches[i];
                    const double u = m.at(k, t.cy()+dy, t.cx()+dx);
                    // The extremum of each affine coordinate is at a corner.
                    if (!(u >= 2 && u < shape[k]-3))
                        throw Error("predict_opposed: provide more source samples for Lanczos3 support");
                    q.point[k] = u;
                }
                probes.push_back(q);
            }
        }
        const auto fixed = targets(probes), partner = lines(probes);
        for (std::size_t i = 0; i < probes.size(); ++i) error(fixed[i], partner[i], &out);
        if (out.position_error > opt.position_tolerance || out.angle_error > opt.angle_tolerance)
            throw Error("predict_opposed: local ray map exceeds tolerance, use smaller tiles");
    }

    void gather(Device device, std::span<const float> values, OpposedPrediction& out) const {
        std::vector<Patch> patches(target.views.size()*ny*nx);
        // Bound the storage for endpoint rays independently of window count.
        for (std::size_t i = 0; i < patches.size(); i += 512)
            prepare(i, std::span(patches).subspan(i, std::min<std::size_t>(512, patches.size()-i)), out);
        out.values.resize(target.pixels());
        staged(device, [&](const Patch* table, const float* data, float* output) {
            const Gather f{table,data,output,frames,source.rows,source.cols,target.rows,target.cols,
                           opt.tile_rows,opt.tile_cols,ny,nx};
            VC_TOMOGRAPHY_ON(device, run, f, out.values.size());
        }, to_device(patches.data(), patches.size()), to_device(values.data(), values.size()),
           from_device(out.values.data(), out.values.size()));
        for (float v : out.values)
            if (!std::isfinite(v)) throw Error("predict_opposed: non-finite source interpolation");
    }
};

void check_windows(const Acquisition& acq, const Geometry& g, const Detector& target, const Detector& source) {
    check_geometry(acq, g);
    check_detector(acq, target);
    check_detector(acq, source);
    if (acq.scans.size() != 1 || target.views.size() != source.views.size())
        throw Error("opposed views: expected one source block per target in a single scan");
    for (auto* d : {&source, &target})
        if (d->col_step != 1 || d->row_step != 1 || d->row_samples != 1 || d->col_samples != 1 || d->time_samples != 1)
            throw Error("opposed views: use unbinned native detector positions");
}
}  // namespace
}  // namespace kernel::opposed

OpposedPrediction predict_opposed(const Acquisition& acq, const Geometry& g, const Detector& target,
                                  const Detector& source, int frames, std::span<const float> values,
                                  const OpposedOptions& opt, Device dev) {
    if (dev == Device::CUDA && !cuda_available()) throw Error("projector: CUDA unavailable");
    kernel::opposed::check_windows(acq, g, target, source);
    if (frames < 7 || frames % 2 == 0 || source.pixels() > PTRDIFF_MAX / sizeof(float) / frames ||
        values.size() != source.pixels()*frames)
        throw Error("predict_opposed: expected an odd stack of at least seven source frames per view");
    if (opt.tile_rows < 1 || opt.tile_cols < 1 || !(opt.position_tolerance >= 0 && std::isfinite(opt.position_tolerance)) ||
        !(opt.angle_tolerance >= 0 && std::isfinite(opt.angle_tolerance)))
        throw Error("predict_opposed: invalid tile size or tolerance");
    std::set<std::pair<int,int>> held;
    for (const auto& q : target.views) held.emplace(q.stretch,q.frame);
    for (const auto& v : source.views) {
        const auto& s = acq.scans.front().stretches[v.stretch];
        if (v.frame - s.first < frames/2 || s.end - v.frame <= frames/2)
            throw Error("predict_opposed: source stack extends outside stretch");
        const auto it = held.lower_bound({v.stretch, v.frame-frames/2});
        if (it != held.end() && it->first == v.stretch && it->second <= v.frame+frames/2)
            throw Error("predict_opposed: target exposure reused by a source block");
    }
    OpposedPrediction result;
    kernel::opposed::LocalMap map{acq, g, target, source, opt, frames, (target.rows-1)/opt.tile_rows+1,
                                  (target.cols-1)/opt.tile_cols+1};
    map.gather(dev, values, result);
    return result;
}

OpposedStageFit fit_opposed_stage(const Acquisition& acq, const Geometry& g, const Detector& target,
                                  const Detector& source, std::span<const PositionError> positions,
                                  double limit, double huber, int iterations) {
    kernel::opposed::check_windows(acq, g, target, source);
    if (positions.size() != target.views.size()) throw Error("opposed stage: expected one shift per target");
    if (!(limit > 0 && std::isfinite(limit) && huber > 0 && std::isfinite(huber)) || iterations < 1)
        throw Error("opposed stage: invalid limit, Huber threshold or iteration count");

    const auto angle = [&](const Detector& d, std::size_t i) {
        const auto& v = d.views[i];
        return kernel::exposure_pose(acq, g, v, v.row+.5*(d.rows-1), 0.).angle;
    };
    // Columns follow the sorted order of Controls. Reversing the source
    // flips its column displacement and preserves its row displacement.
    const std::map<std::string, double> bounds{
        {"stage.axis_twice_cos", limit}, {"stage.axis_twice_sin", limit},
        {"stage.height_once_cos", limit}, {"stage.height_once_sin", limit}};
    struct Observation {
        Eigen::Matrix<double, 2, 4> design;
        Eigen::Vector2d shift;
    };
    std::vector<Observation> rows;
    rows.reserve(positions.size());
    for (std::size_t i = 0; i < positions.size(); ++i) {
        if (!positions[i].accepted) continue;
        const double a = angle(target, i), b = angle(source, i);
        if (!(std::cos(a-b) < 0)) throw Error("opposed stage: expected opposing views");
        auto& r = rows.emplace_back();
        r.shift << positions[i].row, positions[i].col;
        if (!r.shift.allFinite()) throw Error("opposed stage: non-finite accepted shift");
        r.design << 0., 0., std::cos(a)-std::cos(b), std::sin(a)-std::sin(b),
                    std::cos(2*a)+std::cos(2*b), std::sin(2*a)+std::sin(2*b), 0., 0.;
    }
    if (rows.empty()) throw Error("opposed stage: no accepted registrations");
    const Eigen::Vector4d zero = Eigen::Vector4d::Zero();
    Eigen::Vector4d x = zero;
    for (int it = 0; it < iterations; ++it) {
        Eigen::Matrix4d normal = Eigen::Matrix4d::Zero();
        Eigen::Vector4d rhs = zero;
        for (const auto& r : rows) {
            const double length = (r.shift - r.design*x).norm();
            const double weight = length > huber ? huber/length : 1.;
            normal.noalias() += weight*r.design.transpose()*r.design;
            rhs.noalias() += weight*r.design.transpose()*r.shift;
        }
        Eigen::FullPivLU<Eigen::Matrix4d> lu(normal);
        if (!lu.isInvertible() || !(lu.rcond() > 1.e-10))
            throw Error("opposed stage: insufficient angular coverage");
        // Solve for the entire correction on each robust reweighting.
        x = limit*kernel::bounded_step(normal, rhs/limit, zero);
    }
    const kernel::Controls controls{acq, g, bounds, x/limit};
    OpposedStageFit result;
    result.geometry = controls.at(controls.offset);
    kernel::check_geometry(acq, result.geometry);
    result.changes = controls.changes(controls.offset);
    result.at_limit = controls.offset.lpNorm<Eigen::Infinity>() >= 1.-1.e-12;
    result.used = rows.size();
    for (const auto& r : rows) {
        result.rms_before += r.shift.squaredNorm();
        result.rms_after += (r.shift - r.design*x).squaredNorm();
    }
    result.rms_before = std::sqrt(result.rms_before/result.used);
    result.rms_after = std::sqrt(result.rms_after/result.used);
    return result;
}

std::vector<calibration::OpposedBin> opposed_bins(int rows, int cols, std::span<const float> observed,
                                                 std::span<const float> aligned, double low, double high,
                                                 double min_coherence, Device dev) {
    namespace op = kernel::opposed;
    namespace spectral = kernel::spectral;
    using detail::Array;
    if (dev == Device::CUDA && !cuda_available()) throw Error("projector: CUDA unavailable");
    if (rows < 3 || cols < 3 || rows > INT_MAX/cols || observed.empty() || observed.size() != aligned.size() ||
        observed.size() % (rows*cols))
        throw Error("opposed_bins: expected equal stacks of at least 3 by 3 samples");
    if (!(0 <= low && low < high && std::isfinite(high) && min_coherence >= 0 && min_coherence <= 1))
        throw Error("opposed_bins: invalid frequency band or coherence");
    const std::size_t pixels = rows*cols, count = observed.size()/pixels, bins = rows*(cols/2+1);
    // The two halves of each Fourier batch contain corresponding pairs.
    const auto batch = std::min({std::size_t(128), count, std::max<std::size_t>(1, (1<<20)/pixels)});
    std::vector<double> window(pixels);
    const auto hann = [](int i, int n) { return .5-.5*std::cos(2*std::numbers::pi*i/(n-1)); };
    std::vector<double> horizontal(cols);
    for (int j = 0; j < cols; ++j) horizontal[j] = hann(j,cols);
    double total = 0;
    for (int i = 0; i < rows; ++i) {
        const auto w = hann(i,rows);
        for (int j = 0; j < cols; ++j) {
            const double value = w*horizontal[j];
            window[i*cols+j] = value;
            total += value;
        }
    }
    Array<double> taper(dev), partial(dev), means(dev), sums(dev);
    Array<float> x(dev);
    Array<spectral::Complex> spectrum(dev);
    taper.put(window.data(), pixels);
    partial.ensure(2*batch*op::WeightedSum::lanes);
    means.ensure(2*batch);
    sums.zero(4*bins);
    x.ensure(2*batch*pixels);
    spectrum.ensure(2*batch*bins);
    std::unique_ptr<spectral::Transforms> transform;
    const auto run = [dev](auto f, std::size_t size) {
#ifdef VC_TOMOGRAPHY_WITH_CUDA
        if (dev == Device::CUDA) return op::cuda::run(f, size);
#endif
        op::cpu::run(f, size);
    };
    for (std::size_t first = 0; first < count; first += batch) {
        const auto n = std::min(batch, count-first);
        if (!transform || n < batch) {
#ifdef VC_TOMOGRAPHY_WITH_CUDA
            if (dev == Device::CUDA)
                transform = spectral::cuda_fft(cols, rows, int(2*n), x.data(), spectrum.data());
            else
#endif
                transform = spectral::cpu_fft(cols, rows, int(2*n), x.data(), spectrum.data());
        }
        x.put_at(0, observed.data()+first*pixels, n*pixels);
        x.put_at(n*pixels, aligned.data()+first*pixels, n*pixels);
        run(op::WeightedSum{x.data(),taper.data(),partial.data(),pixels}, 2*n*op::WeightedSum::lanes);
        run(op::Mean{partial.data(),means.data(),total}, 2*n);
        run(op::Taper{x.data(),taper.data(),means.data(),pixels}, 2*n*pixels);
        transform->forward(x.data(), spectrum.data());
        run(op::CrossSpectrum{spectrum.data(),sums.data(),n,bins}, bins);
    }
    std::vector<double> buffer(4*bins);
    sums.get(buffer.data(), buffer.size());
    std::vector<calibration::OpposedBin> out;
    for (int i = 0; i < rows; ++i) {
        const double v = double(i <= (rows-1)/2 ? i : i-rows)/rows;
        for (int j = 1; j <= (cols-1)/2; ++j) {
            const double u = double(j)/cols;
            const double* s = buffer.data() + 4*(std::size_t(i)*(cols/2+1)+j);
            const double power = std::sqrt(s[2])*std::sqrt(s[3]), cross = std::hypot(s[0], s[1]);
            if (!std::isfinite(power) || !std::isfinite(cross)) throw Error("opposed_bins: non-finite spectrum");
            const double r = std::hypot(u,v);
            if (low <= r && r <= high && power > 0 && cross > 0 && cross >= min_coherence*power)
                out.push_back({u,v,s[0],s[1],s[2],s[3]});
        }
    }
    return out;
}
}  // namespace vc_tomography::projection
