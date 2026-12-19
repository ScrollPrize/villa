#include "common/projector_plan.hpp"
#include "core/exposure_pose.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <numbers>
#include <tuple>
#include <Eigen/Geometry>
#include "calibration/geometry_model.hpp"
#include "calibration/lens_terms.hpp"
#include "cpu/each.hpp"

namespace vc_tomography::projection {
namespace gc = calibration::geometry_calibration;
namespace {
constexpr double rad = std::numbers::pi / 180;

std::size_t product(std::initializer_list<std::size_t> sizes, std::size_t bytes) {
    std::size_t n = 1;
    for (auto size : sizes) {
        if (!size || size > PTRDIFF_MAX / bytes / n) throw Error("projector: empty or oversized array");
        n *= size;
    }
    return n;
}

void check_frame(const Acquisition& acq, int scan, int stretch, int frame) {
    if (scan < 0 || std::size_t(scan) >= acq.scans.size() ||
        stretch < 0 || std::size_t(stretch) >= acq.scans[scan].stretches.size())
        throw Error("projector: scan or stretch out of range");
    const auto& st = acq.scans[scan].stretches[stretch];
    if (frame < st.first || frame >= st.end) throw Error("projector: frame outside recorded stretch");
}

auto key(const MotionKnot& k) { return std::tuple(k.scan, k.stretch, k.frame); }
}  // namespace

kernel::KnotRange kernel::motion_knots(const std::vector<MotionKnot>& knots, const View& view, double t) {
    const auto it = std::lower_bound(knots.begin(), knots.end(), std::tuple(view.scan, view.stretch, t),
                                     [](const auto& k, auto value) { return key(k) < value; });
    const auto same = [&](const auto& k) { return k.scan == view.scan && k.stretch == view.stretch; };
    const bool before = it != knots.begin() && same(it[-1]), after = it != knots.end() && same(*it);
    const std::size_t index = it - knots.begin();
    return {index - before, index + after};
}

namespace {
MotionKnot motion(const std::vector<MotionKnot>& knots, const View& view, double t) {
    if (knots.empty()) return {};
    const auto [first, end] = kernel::motion_knots(knots, view, t);
    if (end == first) return {};
    const auto& a = knots[first];
    if (end == first + 1) return a;
    const auto& b = knots[first + 1];
    const double f = (t - a.frame) / (b.frame - a.frame);
    return {view.scan, view.stretch, 0, std::lerp(a.column, b.column, f), std::lerp(a.row, b.row, f),
            std::lerp(a.angle, b.angle, f), std::lerp(a.roll, b.roll, f), std::lerp(a.log_magnification, b.log_magnification, f),
            std::lerp(a.radial, b.radial, f), std::lerp(a.decenter_x, b.decenter_x, f), std::lerp(a.decenter_y, b.decenter_y, f)};
}

bool has_distortion(const MotionKnot& k) { return k.radial != 0. || k.decenter_x != 0. || k.decenter_y != 0.; }

struct LensFrame {
    double x, y, scale;
};

LensFrame lens_frame(const Acquisition& acq, const Geometry& g) {
    const auto& m = g.parameters.map;
    if (m.i.empty()) return {(acq.cols - 1) * .5, (acq.rows - 1) * .5, acq.cols * .5};
    return {m.c0, m.v0, m.cs};
}

double magnification(const Geometry& g, int scan, double log_change) {
    const double base = g.magnification.empty() ? 1. : g.magnification[scan];
    return log_change == 0. ? base : base * std::exp(log_change);
}
}  // namespace

kernel::ExposurePose kernel::exposure_pose(const Acquisition& acq, const Geometry& g, const View& v,
                                            double shutter_row, double time) {
    const auto& course = acq.scans[v.scan].stretches[v.stretch].course;
    const gc::Sighting sight{v.scan, v.stretch, double(v.frame), shutter_row, v.col};
    const double t = gc::exposure_frame(acq, gc::row_time_of(acq, g.parameters), sight, time);
    const auto m = motion(g.motion, v, t);
    return {m, gc::model::at_frame(course.angle_deg, t) * rad + m.angle, gc::model::at_frame(course.rows, t)};
}

namespace {
// A ray crosses the stage plane at depth zero. The joint model supplies its
// intercept at the detector centre. Keep both components of the offset from
// that ray so all the rays of one instant meet at the same 3D source.
// The scan's height_once is a nuisance parameter of opposite-view matching.
// The stage's height_once, and the pitch along this ray, are physical.
void make_row(const Acquisition& acq, const Geometry& g, const Grid& grid, const View& v,
              double row, double shutter_row, double time, kernel::Row& out) {
    using Eigen::Vector3d;
    const auto& p = g.parameters;
    const auto& q = p.scans[v.scan];
    const auto& sc = acq.scans[v.scan];
    const auto [m, th, h] = kernel::exposure_pose(acq, g, v, shutter_row, time);
    const double c = std::cos(th), sn = std::sin(th);
    const gc::model::At at{th, h, sc.mid_height, (acq.rows - 1) * 0.5, (acq.cols - 1) * 0.5};
    const double own[] = {q.axis + m.column, q.axis_slope, q.axial_scale, q.column_scale};
    const double place[] = {0., 0., q.height + m.row};
    const double stage[] = {p.stage.height_once[0], p.stage.height_once[1], p.stage.axis_twice[0], p.stage.axis_twice[1]};
    double s, z;
    gc::model::ray_of(&p.roll, stage, own, place, &q.stretch_height[v.stretch], at, {th, h}, at.mid_col, at.mid_row, s, z);

    const Vector3d w = Eigen::Map<const Vector3d>(q.rotation);
    const double angle = w.norm();
    const Eigen::Matrix3d inverse = angle == 0 ? Eigen::Matrix3d::Identity().eval()
        : Eigen::AngleAxisd(-angle, w / angle).toRotationMatrix();
    const Vector3d centre(0, 0, p.about_height);
    const Vector3d point = centre + inverse * (Vector3d(s * c - q.d[0], s * sn - q.d[1], z) - centre);
    const Vector3d direction = inverse * Vector3d(-sn, c, -p.pitch);
    Vector3d dx = inverse * Vector3d((1 + q.column_scale) * c, (1 + q.column_scale) * sn, p.roll);
    Vector3d dy = inverse.col(2) - p.roll * dx;
    // Rotate the detector basis at the exposure time. This preserves
    // the source, principal ray and timing of the stored sensor row.
    if (m.roll != 0.) {
        const double co = std::cos(m.roll), si = std::sin(m.roll);
        const Vector3d prior = dx;
        dx = co * prior + si * dy;
        dy = co * dy - si * prior;
    }
    // A larger image spans less of the sample per photosite. Keep this
    // separate from the joint calibration's horizontal scale correction.
    const double mag = magnification(g, v.scan, m.log_magnification);
    for (int k = 0; k < 3; ++k) {
        out.p[k] = (point[k] - grid.origin[k]) / grid.spacing[k];
        out.d[k] = direction[k] / grid.spacing[k];
        out.dx[k] = dx[k] / mag / grid.spacing[k];
        out.dy[k] = dy[k] / mag / grid.spacing[k];
    }
    out.col = v.col;
    out.v = row - at.mid_row;
    // Collapse the two-variable detector polynomial to one in the column.
    const auto& map = p.map;
    std::fill_n(out.eu, detector_map_max_power + 1, 0.);
    std::fill_n(out.ev, detector_map_max_power + 1, 0.);
    if (!map.i.empty()) {
        double phi[detector_map_max_terms];
        map.basis(map.c0 + map.cs, row, phi);
        for (std::size_t k = 0; k < map.i.size(); ++k) {
            out.eu[map.i[k]] += phi[k] * map.eu[k];
            out.ev[map.i[k]] += phi[k] * map.ev[k];
        }
    }
    if (has_distortion(m)) {
        // Use the same physical length for both normalized axes. Collapse
        // the lens corrections into the very same row polynomial, so the
        // forward, transpose and derivative kernels share the correction.
        const auto lens = lens_frame(acq, g);
        const double y = (row - lens.y) / lens.scale;
        const double powers[] = {1., y, y * y, y * y * y};
        const auto add = [&](double value, const auto& terms) {
            for (const auto& t : terms)
                (t.vertical ? out.ev : out.eu)[t.i] += value * t.coefficient * powers[t.j];
        };
        add(m.radial, calibration::lens::radial(1.));
        add(m.decenter_x, calibration::lens::decenter_x(1.));
        add(m.decenter_y, calibration::lens::decenter_y(1.));
    }
}
}  // namespace

std::size_t Grid::voxels() const {
    for (int k = 0; k < 3; ++k) {
        if (shape[k] <= 0 || !std::isfinite(origin[k]) || !std::isfinite(spacing[k]) || spacing[k] == 0)
            throw Error("projector: invalid grid shape, origin or spacing");
    }
    if (!(length_unit > 0 && std::isfinite(length_unit))) throw Error("projector: length_unit must be positive and finite");
    if (!slab_origins.empty()) {
        if (shape[0] % slab_origins.size() || slab_origins.front() != origin[2])
            throw Error("projector: expected equal-depth slabs beginning at the grid origin");
        const double depth = shape[0] / slab_origins.size();
        double previous = -depth;
        for (double z : slab_origins) {
            const double first = (z - origin[2]) / spacing[2];
            if (!std::isfinite(first) || first - previous < depth)
                throw Error("projector: slab origins must be finite, ordered along Z spacing and non-overlapping");
            previous = first;
        }
    }
    return product({std::size_t(shape[0]), std::size_t(shape[1]), std::size_t(shape[2])}, sizeof(unsigned long long));
}

std::size_t Detector::pixels() const {
    if (views.empty() || rows <= 0 || cols <= 0) throw Error("projector: detector windows must be nonempty");
    if (!(row_step > 0 && col_step > 0 && std::isfinite(row_step) && std::isfinite(col_step)))
        throw Error("projector: detector steps must be positive and finite");
    return product({views.size(), std::size_t(rows), std::size_t(cols)}, sizeof(float));
}

namespace kernel {

double divergence_of(const Acquisition& acq, const Geometry& g) {
    if (!std::isnan(g.divergence)) return g.divergence;
    return acq.fan != 0 ? acq.fan * (2 * std::numbers::pi / acq.per_turn) : acq.per_depth;
}

void check_geometry(const Acquisition& acq, const Geometry& g) {
    const auto& p = g.parameters;
    if (acq.rows <= 0 || acq.cols <= 0 || acq.per_turn <= 0 || acq.scans.size() != p.scans.size() ||
        acq.anchor < 0 || std::size_t(acq.anchor) >= acq.scans.size()) throw Error("projector: invalid acquisition or scan count");
    const auto finite = [](std::initializer_list<double> values) {
        for (double x : values) if (!std::isfinite(x)) throw Error("projector: non-finite geometry parameter");
    };
    finite({p.roll, p.pitch, p.about_height, p.stage.height_once[0], p.stage.height_once[1], p.stage.axis_twice[0],
            p.stage.axis_twice[1], gc::row_time_of(acq, p), divergence_of(acq, g)});
    if (std::isinf(p.row_time) || std::abs(gc::row_time_of(acq, p)) * (acq.rows - 1) > 16 ||
        std::abs(p.roll) >= 0.5 || std::abs(p.pitch) >= 0.5)
        throw Error("projector: invalid readout duration or beam orientation");
    if (!g.magnification.empty()) {
        if (g.magnification.size() != acq.scans.size() || g.magnification[acq.anchor] != 1.)
            throw Error("projector: expected one magnification per scan with 1 at the anchor");
        for (double m : g.magnification) if (!(m > 0 && std::isfinite(m) && std::isfinite(1. / m)))
            throw Error("projector: expected positive finite magnification");
    }
    for (std::size_t k = 0; k < acq.scans.size(); ++k) {
        const auto& sc = acq.scans[k];
        const auto& q = p.scans[k];
        finite({sc.mid_height, q.axis, q.axis_slope, q.axial_scale, q.column_scale, q.d[0], q.d[1], q.height,
                q.rotation[0], q.rotation[1], q.rotation[2]});
        if (std::abs(q.column_scale) >= 0.5 || std::abs(q.axial_scale) >= 0.5)
            throw Error("projector: invalid scan scale");
        if (sc.stretches.empty() || sc.stretches.size() != q.stretch_height.size()) throw Error("projector: inconsistent stretches");
        for (std::size_t j = 0; j < sc.stretches.size(); ++j) {
            const auto& st = sc.stretches[j];
            const auto& course = st.course;
            finite({q.stretch_height[j]});
            if (st.first < 0 || st.end <= st.first || std::size_t(st.end) > course.rows.size() ||
                course.angle_deg.size() != course.rows.size()) throw Error("projector: inconsistent recorded trajectory");
            for (std::size_t i = 0; i < course.rows.size(); ++i) finite({course.angle_deg[i], course.rows[i]});
        }
    }
    for (std::size_t i = 0; i < g.motion.size(); ++i) {
        const auto& k = g.motion[i];
        check_frame(acq, k.scan, k.stretch, k.frame);
        finite({k.column, k.row, k.angle, k.roll, k.log_magnification, k.radial, k.decenter_x, k.decenter_y});
        const double mag = magnification(g, k.scan, k.log_magnification);
        if (!(mag > 0 && std::isfinite(mag) && std::isfinite(1. / mag)))
            throw Error("projector: invalid motion magnification");
        if (i && key(g.motion[i - 1]) >= key(k)) throw Error("projector: motion knots must be unique and ordered by scan, stretch and frame");
    }
    const auto& map = p.map;
    if (map.i.size() > detector_map_max_terms || map.i.size() != map.j.size() || map.i.size() != map.eu.size() ||
        map.i.size() != map.ev.size()) throw Error("projector: inconsistent map coefficients");
    double gradient = 0.;
    if (!map.i.empty()) {
        auto view = map.view();
        view.det_rows = acq.rows;
        view.det_cols = acq.cols;
        gradient = detector_map_plan(view).gradient;
    }
    // For |x|, |y| <= r, bound the sum of the absolute partials in
    // each component of the additional lens displacement. The bound is
    // convex in the coefficients, so it suffices to test the endpoints.
    const auto lens = lens_frame(acq, g);
    const double scale = std::abs(lens.scale);
    const double r = std::max({std::abs(lens.x + .5), std::abs(lens.y + .5),
                               std::abs(acq.cols - .5 - lens.x), std::abs(acq.rows - .5 - lens.y)}) / scale;
    for (const auto& k : g.motion) {
        if (!has_distortion(k)) continue;
        const double extra = r * (6 * r * std::abs(k.radial) + 8 * (std::abs(k.decenter_x) + std::abs(k.decenter_y))) / scale;
        if (!(gradient + extra < 1.)) throw Error("projector: motion distortion may fold the detector map");
    }
}

void check_detector(const Acquisition& acq, const Detector& d) {
    d.pixels();
    if (!d.exposure.empty() && d.exposure.size() != acq.scans.size()) throw Error("projector: expected one exposure per scan");
    for (double gate : d.exposure) if (!(gate >= 0 && gate <= 1)) throw Error("projector: invalid exposure fraction");
    if (d.row_samples <= 0 || d.col_samples <= 0 || d.time_samples <= 0 ||
        d.row_samples > INT_MAX / d.col_samples / d.time_samples)
        throw Error("projector: invalid detector sampling");
    if (d.time_samples > 1 && d.exposure.empty()) throw Error("projector: exposure quadrature requires gate widths");
    const auto inside = [](double start, double step, int n, int extent) {
        return start >= (step - 1) * 0.5 && start + (n - 0.5) * step <= extent - 0.5;
    };
    for (const auto& v : d.views) {
        check_frame(acq, v.scan, v.stretch, v.frame);
        if (!inside(v.row, d.row_step, d.rows, acq.rows) || !inside(v.col, d.col_step, d.cols, acq.cols))
            throw Error("projector: window extends outside detector");
    }
}

Lattice lattice(const Grid& grid, detail::Array<double>& offsets) {
    grid.voxels();
    Lattice g{};
    g.unit = grid.length_unit;
    if (grid.slab_origins.size() > 1) {
        std::vector<double> starts;
        for (double z : grid.slab_origins) starts.push_back((z - grid.origin[2]) / grid.spacing[2]);
        offsets.put(starts.data(), starts.size());
        g.slab_offsets = offsets.data();
        g.slab_depth = grid.shape[0] / starts.size();
    }
    for (int k = 0; k < 3; ++k) {
        g.shape[k] = grid.shape[2 - k];
        g.stride[k] = k == 0 ? 1 : g.stride[k - 1] * g.shape[k - 1];
        g.spacing[k] = grid.spacing[k];
    }
    return g;
}

Rays prepare(const Acquisition& acq, const Geometry& g, const Grid& grid, const Detector& d, std::vector<Row>& rows) {
    const auto& map = g.parameters.map;
    Rays rays;
    const auto lens = lens_frame(acq, g);
    rays.c0 = lens.x;
    rays.cs = lens.scale;
    for (int i : map.i) rays.power = std::max(rays.power, i);
    if (std::any_of(g.motion.begin(), g.motion.end(), has_distortion)) rays.power = std::max(rays.power, 3);
    rays.middle = (acq.cols - 1) * 0.5;
    rays.divergence = divergence_of(acq, g);
    rays.step = d.col_step;
    rays.cols = d.cols;
    rays.across = d.col_samples;
    rays.along = d.row_samples * d.time_samples;
    rows.resize(product({d.views.size(), std::size_t(d.rows), std::size_t(rays.along)}, sizeof(Row)));
    cpu::each(rows.size(), [&](std::size_t i) {
        const std::size_t index = i / rays.along;
        const auto& view = d.views[index / d.rows];
        const double gate = d.exposure.empty() ? 0 : d.exposure[view.scan];
        const double time = gate * ((i % d.time_samples + 0.5) / d.time_samples - 0.5);
        const double r = view.row + (index % d.rows) * d.row_step;
        const double row = r + d.row_step * (((i / d.time_samples) % d.row_samples + 0.5) / d.row_samples - 0.5);
        // Quadrature within one photosite uses its gate. When one sample
        // represents several rows, use their centre time (possibly fractional).
        const double shutter = d.row_step <= 1 ? r :
            (d.row_samples <= d.row_step ? row : std::floor(row + 0.5));
        make_row(acq, g, grid, view, row, shutter, time, rows[i]);
    });
    rays.rows = rows.data();
    return rays;
}
}  // namespace kernel

std::vector<Line> rays(const Acquisition& acq, const Geometry& g, const std::vector<View>& views) {
    kernel::check_geometry(acq, g);
    const Detector d{views, 1, 1, 1, 1, 1, 1, 1, {}};
    kernel::check_detector(acq, d);
    std::vector<kernel::Row> rows;
    const auto plan = kernel::prepare(acq, g, Grid{}, d, rows);
    std::vector<Line> out(views.size());
    cpu::each(out.size(), [&](std::size_t i) {
        const auto r = kernel::subray(plan, i, 0);
        out[i] = {{r.p[0], r.p[1], r.p[2]}, {r.d[0], r.d[1], r.d[2]}};
    });
    return out;
}
Line ray(const Acquisition& acq, const Geometry& g, const View& v) { return rays(acq, g, {v}).front(); }
}  // namespace vc_tomography::projection
