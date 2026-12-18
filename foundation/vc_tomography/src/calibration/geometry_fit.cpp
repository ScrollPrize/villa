// The joint geometry model's solver (vc_tomography/calibration/geometry_calibration.hpp): comparisons as pairs of
// sightings, one Ceres problem with a block per owner, the refusal of dependent unknowns, and what is left.
#include <ceres/dynamic_autodiff_cost_function.h>

#include <Eigen/Dense>
#include <map>
#include <set>

#include "calibration/ceres_support.hpp"
#include "calibration/geometry_model.hpp"
#include "calibration/geometry_controls.hpp"
#include "calibration/lens_terms.hpp"
#include "calibration/observable_map.hpp"
#include "calibration/frame_timing.hpp"
#include "calibration/util.hpp"
#include "vc_tomography/calibration/geometry_calibration.hpp"
#include "io/json.hpp"

namespace vc_tomography::calibration::geometry_calibration {

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

using model::at_frame;

const StretchLayout& stretch_of(const Acquisition& acq, const Sighting& g) {
    if (g.scan < 0 || g.scan >= static_cast<int>(acq.scans.size())) throw Error("geometry: a sighting names scan " + std::to_string(g.scan) + ", which the acquisition does not hold");
    const ScanLayout& sc = acq.scans[static_cast<std::size_t>(g.scan)];
    if (g.stretch < 0 || g.stretch >= static_cast<int>(sc.stretches.size())) throw Error("geometry: a sighting names stretch " + std::to_string(g.stretch) + " of scan " + sc.name + ", which it does not hold");
    return sc.stretches[static_cast<std::size_t>(g.stretch)];
}

int exposure_steps(const Acquisition& acq, const Sighting& g) {
    const int steps = acq.scans.at(static_cast<std::size_t>(g.scan)).frames_per_turn;
    return steps > 0 ? steps : acq.per_turn;
}

double mid_row(const Acquisition& acq) { return (acq.rows - 1) / 2.0; }

// the record at a sighting under a rows' timing, and what a change of that timing moves it by (model::now)
model::At at_of(const Acquisition& acq, double row_time, const Sighting& g) {
    const StretchLayout& st = stretch_of(acq, g);
    const double lever = timing_rows(acq, g.row);
    const auto index = [&](double dt) { return offset_frame(st.course.angle_deg, exposure_steps(acq, g), g.frame, row_time * lever + dt); };
    const double t = index(0), after = index(0.5), before = index(-0.5);
    model::At at{at_frame(st.course.angle_deg, t) * (kPi / 180.0), at_frame(st.course.rows, t), acq.scans[static_cast<std::size_t>(g.scan)].mid_height, mid_row(acq), (acq.cols - 1) / 2.0, acq.per_depth};
    at.th_per_timing = lever * (at_frame(st.course.angle_deg, after) - at_frame(st.course.angle_deg, before)) * (kPi / 180.0);
    at.H_per_timing = lever * (at_frame(st.course.rows, after) - at_frame(st.course.rows, before));
    return at;
}

// the angle [deg] by which the ray recorded at the sighting's column is further on than the stage: the beam
// diverges, and the ray of a column further on is that of a parallel beam further on in angle
double fan_angle(const Acquisition& acq, const Sighting& g) {
    if (acq.fan == 0.0) return 0.0;
    if (acq.per_turn <= 0) throw Error("geometry: the fan angle requires a positive number of frames per turn");
    return acq.fan * (360.0 / acq.per_turn) * (g.col - (acq.cols - 1) / 2.0);
}

// the terms of a map, or an error if its lists differ in length
int terms_of(const geometry::Map& m) {
    if (m.j.size() != m.i.size() || m.eu.size() != m.i.size() || m.ev.size() != m.i.size()) throw Error("geometry: the map's lists differ in length");
    return static_cast<int>(m.i.size());
}

// The unknowns as the problem holds them: a block per owner.
struct Blocks {
    double detector[1] = {0};
    double stage[4] = {0, 0, 0, 0};
    double pitch[1] = {0};
    double timing[1] = {0};   // the rows' timing [frames per row]
    geometry::Map shape;      // the map's terms and normalisation
    std::vector<double> map;  // Eu's coefficients, then Ev's (empty: no map)
    // The map's four terms of a radial displacement as one unknown (GeometryOptions::radial_map): the unknown, and
    // what a unit of it is in each of the coefficients above (tie; nothing but for those four, which stand at
    // nothing in `map` and are not unknowns of their own).
    bool radial = false;
    double radial_map[1] = {0};
    std::vector<double> tie;
    std::vector<std::array<double, 4>> own;              // per scan: axis, axis_slope, axial_scale, column_scale
    std::vector<std::array<double, 3>> place;            // per scan
    std::vector<std::array<double, 3>> turn;             // per scan: the sample's rotation against the anchor's (x, y, z)
    double about_height = 0;                             // (not an unknown)
    std::vector<std::array<double, 2>> once;             // per scan: the height once per turn of its own views
    std::vector<std::vector<std::array<double, 1>>> stretch;  // per scan, per stretch
    int terms() const { return static_cast<int>(shape.i.size()); }
};
// The map's terms of a radial displacement tied into one unknown (GeometryOptions::radial_map states it): what a
// unit of it is in the map's coefficients, and its value in a map (its Eu's term in the column cubed; the four
// coefficients are then the unknown's, and stand at nothing in the block of coefficients). It is an error if the
// map lacks one of the four terms (a map of the third order has them: geometry::empty_map(rows, cols, 3)).
void tie_radially(Blocks& b) {
    const int nt = b.terms();
    const auto term = [&](int i, int j) {
        for (int k = 0; k < nt; ++k)
            if (b.shape.i[static_cast<std::size_t>(k)] == i && b.shape.j[static_cast<std::size_t>(k)] == j) return static_cast<std::size_t>(k);
        throw Error(fmt("geometry: the radial form of the map needs its term of the column's power %d and the row's %d (a map of the third order)", i, j));
    };
    // rows over columns of the map's two scales: the form is of pixels, the same along both
    const double rho = b.shape.vs / b.shape.cs;
    const std::size_t n = static_cast<std::size_t>(nt);
    b.tie.assign(2 * n, 0.0);
    for (const auto& t : lens::radial(rho)) b.tie[(t.vertical ? n : 0) + term(t.i, t.j)] = t.coefficient;
    b.radial = true;
    b.radial_map[0] = b.map[term(3, 0)];
    for (std::size_t k = 0; k < 2 * n; ++k)
        if (b.tie[k] != 0.0) b.map[k] = 0.0;
}

Blocks blocks_of(const Acquisition& acq, const Parameters& p, bool radial_map = false) {
    if (p.scans.size() != acq.scans.size()) throw Error("geometry: the parameters hold " + std::to_string(p.scans.size()) + " scans, the acquisition " + std::to_string(acq.scans.size()));
    Blocks b;
    terms_of(p.map);
    b.shape = p.map;
    b.map = p.map.eu;
    b.map.insert(b.map.end(), p.map.ev.begin(), p.map.ev.end());
    if (radial_map) tie_radially(b);
    b.detector[0] = p.roll;
    b.pitch[0] = p.pitch;
    b.timing[0] = row_time_of(acq, p);
    b.about_height = p.about_height;
    b.stage[0] = p.stage.height_once[0], b.stage[1] = p.stage.height_once[1], b.stage[2] = p.stage.axis_twice[0], b.stage[3] = p.stage.axis_twice[1];
    for (std::size_t k = 0; k < p.scans.size(); ++k) {
        const ScanParameters& s = p.scans[k];
        if (s.stretch_height.size() != acq.scans[k].stretches.size()) throw Error("geometry: the parameters of scan " + acq.scans[k].name + " do not hold one height per stretch");
        b.own.push_back({s.axis, s.axis_slope, s.axial_scale, s.column_scale});
        b.place.push_back({s.d[0], s.d[1], s.height});
        b.turn.push_back({s.rotation[0], s.rotation[1], s.rotation[2]});
        b.once.push_back({s.height_once[0], s.height_once[1]});
        b.stretch.emplace_back();
        for (double h : s.stretch_height) b.stretch.back().push_back({h});
    }
    return b;
}
Parameters parameters_of(const Blocks& b) {
    Parameters p;
    p.map = b.shape;
    std::vector<double> map = b.map;
    if (b.radial)  // the four tied coefficients are the radial unknown's
        for (std::size_t k = 0; k < map.size(); ++k) map[k] += b.tie[k] * b.radial_map[0];
    p.map.eu.assign(map.begin(), map.begin() + b.terms());
    p.map.ev.assign(map.begin() + b.terms(), map.end());
    p.roll = b.detector[0];
    p.pitch = b.pitch[0];
    p.row_time = b.timing[0];
    p.about_height = b.about_height;
    p.stage.height_once[0] = b.stage[0], p.stage.height_once[1] = b.stage[1], p.stage.axis_twice[0] = b.stage[2], p.stage.axis_twice[1] = b.stage[3];
    for (std::size_t k = 0; k < b.own.size(); ++k) {
        ScanParameters s;
        s.axis = b.own[k][0], s.axis_slope = b.own[k][1], s.axial_scale = b.own[k][2], s.column_scale = b.own[k][3];
        s.d[0] = b.place[k][0], s.d[1] = b.place[k][1], s.height = b.place[k][2];
        for (int i = 0; i < 3; ++i) s.rotation[i] = b.turn[k][static_cast<std::size_t>(i)];
        s.height_once[0] = b.once[k][0], s.height_once[1] = b.once[k][1];
        for (const auto& h : b.stretch[k]) s.stretch_height.push_back(h[0]);
        p.scans.push_back(s);
    }
    return p;
}

// one unknown: its name, its block and its place in it, and whether it is free unless held
struct Slot {
    std::string name;
    double* block = nullptr;
    int size = 0, index = 0;
    bool free = false;
    int place_of = -1;   // the scan whose place (d, height) it is part of; -1: none
    bool of_volume = false;  // a place or a rotation: what lens patches give (the rest is the projections')
    bool gauge = false;  // never free: nothing can tell it from another unknown
    bool tied = false;   // never free: one of the map's four radial terms, which are the one unknown "map.radial"
};
// lensed: per scan, whether a lens patch names it. apart: whether two scans at different places on the rotation
// stage are compared at equal angle (what gives the pitch)
std::vector<Slot> slots_of(const Acquisition& acq, Blocks& b, const std::vector<std::uint8_t>& lensed, bool apart) {
    if (acq.anchor < 0 || acq.anchor >= static_cast<int>(acq.scans.size())) throw Error("geometry: the acquisition's anchor is not one of its scans");
    std::vector<Slot> out;
    out.push_back({"roll", b.detector, 1, 0, true});
    out.push_back({"pitch", b.pitch, 1, 0, apart});
    out.push_back({"row_time", b.timing, 1, 0, false});  // typed or from a refill unless freed by name
    const char* stage[4] = {"height_once_cos", "height_once_sin", "axis_twice_cos", "axis_twice_sin"};
    for (int i = 0; i < 4; ++i) out.push_back({std::string("stage.") + stage[i], b.stage, 4, i, true});
    const int nt = b.terms();
    // the map's four terms of a radial displacement as one unknown (held unless freed, as the coefficients)
    if (b.radial) out.push_back({"map.radial", b.radial_map, 1, 0, false});
    for (int half = 0; half < 2; ++half)
        for (int k = 0; k < nt; ++k) {
            const std::size_t t = static_cast<std::size_t>(k);
            Slot s{fmt("map.%s.i%dj%d", half ? "ev" : "eu", b.shape.i[t], b.shape.j[t]), b.map.data(), 2 * nt, half * nt + k, false};
            s.gauge = !half && b.shape.i[t] == 1 && b.shape.j[t] == 0;  // Eu's line in the column: a scale of the columns
            s.tied = b.radial && b.tie[static_cast<std::size_t>(half * nt + k)] != 0.0;
            out.push_back(s);
        }
    for (std::size_t k = 0; k < acq.scans.size(); ++k) {
        const std::string scan = "scan" + std::to_string(k) + ".";
        const bool anchor = static_cast<int>(k) == acq.anchor;
        // A scan without a helix does not travel along the axis (a circular scan, or rest turns alone): nothing
        // gives the axis column's slope or the axial scale, and its first stretch stands for the scan's height.
        bool travels = false;
        for (const StretchLayout& st : acq.scans[k].stretches) travels = travels || st.helix;
        const char* own[3] = {"axis", "axis_slope", "axial_scale"};
        for (int i = 0; i < 3; ++i) out.push_back({scan + own[i], b.own[k].data(), 4, i, i == 0 || travels});
        // the scale of the scan's image across the beam: a scan's own views do not see it (their sightings lie at u
        // and -u from the axis), comparisons with another scan do; held unless freed by name
        out.push_back({scan + "column_scale", b.own[k].data(), 4, 3, false});
        const char* place[3] = {"d0", "d1", "height"};
        for (int i = 0; i < 3; ++i) {
            Slot s{scan + place[i], b.place[k].data(), 3, i, !anchor};
            s.place_of = static_cast<int>(k);
            s.of_volume = true;
            out.push_back(s);
        }
        // the sample's rotation against the anchor's: what lens patches give, and nothing else
        const char* turn[3] = {"tilt_x", "tilt_y", "spin"};
        for (int i = 0; i < 3; ++i) {
            Slot s{scan + turn[i], b.turn[k].data(), 3, i, !anchor && lensed[k] != 0};
            s.of_volume = true;
            out.push_back(s);
        }
        // a tile's own views beside the anchor's: the anchor's are the stage's
        const char* once[2] = {"height_once_cos", "height_once_sin"};
        for (int i = 0; i < 2; ++i) out.push_back({scan + once[i], b.once[k].data(), 2, i, !anchor && acq.scans[k].moved_on_stage});
        for (std::size_t a = 0; a < acq.scans[k].stretches.size(); ++a) {
            const StretchLayout& st = acq.scans[k].stretches[a];
            out.push_back({scan + st.name + ".height", b.stretch[k][a].data(), 1, 0, travels ? !st.helix : a > 0});
        }
    }
    return out;
}
// whether a name of GeometryOptions names the unknown: the unknown's own name, or its beginning up to a dot
bool names(const std::string& given, const std::string& unknown) {
    return unknown == given || (unknown.size() > given.size() && unknown.compare(0, given.size(), given) == 0 && unknown[given.size()] == '.');
}

// One comparison's residual: the two rays' difference in the sample (columns, rows). About an axis pitched towards
// the beam the rows are those of the same rays only for two views at one angle: of two scans there, the pitch's
// term is exact; of one scan half a turn apart, the scan's height_once stands for what the depth does; of two scans
// half a turn apart nothing does, and the rows are left out of the solve (zero here; residuals() reports them).
struct SameLines {
    model::At a, b;
    double ca = 0, va = 0, cb = 0, vb = 0;  // the stored pixels
    std::vector<double> phi_a, phi_b;       // the map's terms there
    double radial_a[2] = {0, 0}, radial_b[2] = {0, 0};  // what a unit of the map's radial unknown moves the columns and the rows by there
    int at_radial = -1;                            // where the residual's parameters hold that unknown; -1: none
    bool opposite = false;
    int at_map = -1;                               // where the residual's parameters hold the map; -1: none
    int at_once = -1;                              // and the scan's height once per turn in its own views; -1: two scans
    int at_a[4] = {0, 0, 0, 0}, at_b[4] = {0, 0, 0, 0};  // and own, place, stretch, turn of each side (0 is the detector, 1 the stage, 2 the pitch, 3 the rows' timing)
    double about = 0;                              // the height the scans' rotations are about
    double timing = 0;                             // the rows' timing a and b were read at [frames per row]
    bool report = false;                           // (residuals()) the rows of opposite views of two scans as they are

    template <class T>
    bool operator()(T const* const* p, T* r) const {
        const int terms = static_cast<int>(phi_a.size());
        const T* map = at_map < 0 ? nullptr : p[at_map];
        const T* radial = at_radial < 0 ? nullptr : p[at_radial];
        T xa, ya, xb, yb, sa, za, sb, zb;
        model::ideal_position(map, phi_a.data(), terms, radial, radial_a[0], radial_a[1], ca, va, xa, ya);
        model::ideal_position(map, phi_b.data(), terms, radial, radial_b[0], radial_b[1], cb, vb, xb, yb);
        const T beyond = p[3][0] - timing;  // the rows' timing as it stands, beyond the one the record was read at
        const model::Now<T> when_a = model::now(a, beyond), when_b = model::now(b, beyond);
        model::ray_of(p[0], p[1], p[at_a[0]], p[at_a[1]], p[at_a[2]], a, when_a, xa, ya, sa, za);
        model::ray_of(p[0], p[1], p[at_b[0]], p[at_b[1]], p[at_b[2]], b, when_b, xb, yb, sb, zb);
        if (at_once < 0) {  // two scans: each one's rays as the sample's (a scan's own views do not see its rotation)
            model::turned_back(p[at_a[3]], when_a, about, sa, za);
            model::turned_back(p[at_b[3]], when_b, about, sb, zb);
        }
        r[0] = opposite ? sb + sa : sb - sa;
        r[1] = zb - za;
        if (at_once >= 0) r[1] -= model::own_lift(p[at_once], when_a, when_b);
        else if (!opposite) r[1] -= model::pitch_lift(p[2], p[at_b[1]], when_b) - model::pitch_lift(p[2], p[at_a[1]], when_a);
        else if (!report) r[1] = T(0.0);
        return true;
    }
};

// One lens patch's residual: where scan b alone reconstructs the place against where scan a does, less what was
// measured, each component over its sigma. Blocks: place a, turn a, place b, turn b.
struct LensLines {
    double q[3] = {0, 0, 0};      // the place, z from the height the rotations are about
    double moved[3] = {0, 0, 0}, sigma[3] = {1, 1, 1};

    template <class T>
    bool operator()(const T* place_a, const T* turn_a, const T* place_b, const T* turn_b, T* r) const {
        T d[3];
        model::lens_displacement(place_a, turn_a, place_b, turn_b, q, d);
        for (int i = 0; i < 3; ++i) r[i] = (d[i] - moved[i]) / sigma[i];
        return true;
    }
};
LensLines lens_lines(const Acquisition& acq, double about_height, const LensPatch& l) {
    const int S = static_cast<int>(acq.scans.size());
    if (l.scan_a < 0 || l.scan_a >= S || l.scan_b < 0 || l.scan_b >= S) throw Error("geometry: a lens patch names a scan the acquisition does not hold");
    if (l.scan_a == l.scan_b) throw Error("geometry: a lens patch of scan " + acq.scans[static_cast<std::size_t>(l.scan_a)].name + " with itself says nothing of a place");
    LensLines f;
    f.q[0] = l.p[0], f.q[1] = l.p[1], f.q[2] = l.p[2] - about_height;
    for (int i = 0; i < 3; ++i) {
        if (!(l.sigma[i] > 0) || !std::isfinite(l.moved[i]) || !std::isfinite(l.p[i])) throw Error("geometry: a lens patch is not finite, or its sigma is not above zero");
        f.moved[i] = l.moved[i], f.sigma[i] = l.sigma[i];
    }
    return f;
}

// the problem's blocks of one comparison, each once, and where the residual finds them
struct Wiring {
    SameLines f;
    std::vector<double*> blocks;
    std::vector<int> sizes;
};
Wiring wire(const Acquisition& acq, Blocks& b, const Comparison& c) {
    Wiring w;
    w.f.timing = b.timing[0];
    w.f.a = at_of(acq, w.f.timing, c.a), w.f.b = at_of(acq, w.f.timing, c.b);
    w.f.ca = c.a.col, w.f.va = c.a.row, w.f.cb = c.b.col, w.f.vb = c.b.row;
    w.f.opposite = c.opposite;
    w.blocks.push_back(b.detector), w.sizes.push_back(1);
    w.blocks.push_back(b.stage), w.sizes.push_back(4);
    w.blocks.push_back(b.pitch), w.sizes.push_back(1);
    w.blocks.push_back(b.timing), w.sizes.push_back(1);
    if (const int nt = b.terms()) {
        w.f.phi_a.resize(static_cast<std::size_t>(nt)), w.f.phi_b.resize(static_cast<std::size_t>(nt));
        b.shape.basis(c.a.col, c.a.row, w.f.phi_a.data());
        b.shape.basis(c.b.col, c.b.row, w.f.phi_b.data());
        w.f.at_map = static_cast<int>(w.blocks.size());
        w.blocks.push_back(b.map.data()), w.sizes.push_back(2 * nt);
        if (b.radial) {  // a unit of the radial unknown: the four coefficients it stands for, at the sighting
            for (int k = 0; k < nt; ++k) {
                const std::size_t t = static_cast<std::size_t>(k), n = static_cast<std::size_t>(nt);
                w.f.radial_a[0] += b.tie[t] * w.f.phi_a[t], w.f.radial_a[1] += b.tie[n + t] * w.f.phi_a[t];
                w.f.radial_b[0] += b.tie[t] * w.f.phi_b[t], w.f.radial_b[1] += b.tie[n + t] * w.f.phi_b[t];
            }
            w.f.at_radial = static_cast<int>(w.blocks.size());
            w.blocks.push_back(b.radial_map), w.sizes.push_back(1);
        }
    }
    const auto place = [&](double* block, int size) {
        for (std::size_t i = 0; i < w.blocks.size(); ++i)
            if (w.blocks[i] == block) return static_cast<int>(i);
        w.blocks.push_back(block), w.sizes.push_back(size);
        return static_cast<int>(w.blocks.size()) - 1;
    };
    const auto side = [&](const Sighting& g, int* at) {
        const std::size_t k = static_cast<std::size_t>(g.scan), a = static_cast<std::size_t>(g.stretch);
        at[0] = place(b.own[k].data(), 4), at[1] = place(b.place[k].data(), 3), at[2] = place(b.stretch[k][a].data(), 1);
    };
    side(c.a, w.f.at_a), side(c.b, w.f.at_b);
    if (c.a.scan == c.b.scan) w.f.at_once = place(b.once[static_cast<std::size_t>(c.a.scan)].data(), 2);
    else {
        w.f.at_a[3] = place(b.turn[static_cast<std::size_t>(c.a.scan)].data(), 3), w.f.at_b[3] = place(b.turn[static_cast<std::size_t>(c.b.scan)].data(), 3);
        w.f.about = b.about_height;
    }
    return w;
}

// the residual the solve minimises (SameLines, at the parameters b holds: columns, rows) and the angle the solve
// does not fit, in frames of B
std::array<double, 3> residual_of(const Acquisition& acq, const Parameters& p, Blocks& blocks, const Comparison& c) {
    Wiring w = wire(acq, blocks, c);
    w.f.report = true;
    double r[2];
    w.f(w.blocks.data(), r);
    const Ray a = ray_of(acq, p, c.a), b = ray_of(acq, p, c.b);
    const double row_time = row_time_of(acq, p);
    const StretchLayout& sb = stretch_of(acq, c.b);
    // B's angle per frame around the sighting
    const auto& angles = sb.course.angle_deg;
    const double dt = row_time * timing_rows(acq, c.b.row);
    const double step = at_frame(angles, offset_frame(angles, exposure_steps(acq, c.b), c.b.frame, dt + 0.5))
                      - at_frame(angles, offset_frame(angles, exposure_steps(acq, c.b), c.b.frame, dt - 0.5));
    const double dth = wrap180(b.angle_deg - a.angle_deg - (c.opposite ? 180.0 : 0.0));
    return {step != 0 ? dth / step : 0.0, r[1], r[0]};
}


}  // namespace

Parameters offset_parameters(const Acquisition& acq, const Parameters& start, const std::map<std::string, double>& changes) {
    auto b = blocks_of(acq, start);
    const auto slots = slots_of(acq, b, std::vector<std::uint8_t>(acq.scans.size(), 1), true);
    const auto anchor = "scan" + std::to_string(acq.anchor);
    std::map<std::string, double*> controls;
    for (const auto& slot : slots) {
        if (slot.gauge || slot.tied || (slot.of_volume && names(anchor, slot.name)) || slot.name == anchor + ".column_scale") continue;
        if (slot.name.starts_with("scan") && (slot.name.find(".height_once_") != std::string::npos ||
            (slot.name.ends_with(".height") && !slot.of_volume && !slot.free))) continue;
        if (!controls.emplace(slot.name, slot.block + slot.index).second)
            throw Error("projector: ambiguous parameter " + slot.name);
    }
    for (const auto& [name, change] : changes) {
        auto it = controls.find(name);
        if (it == controls.end()) throw Error("projector: unknown or fixed parameter " + name);
        *it->second += change;
    }
    return parameters_of(b);
}

double exposure_frame(const Acquisition& acq, double row_time, const Sighting& g) {
    return exposure_frame(acq, row_time, g, 0.);
}

double exposure_frame(const Acquisition& acq, double row_time, const Sighting& g, double offset_periods) {
    return offset_frame(stretch_of(acq, g).course.angle_deg, exposure_steps(acq, g), g.frame, row_time * timing_rows(acq, g.row) + offset_periods);
}

Parameters empty_parameters(const Acquisition& acq) {
    Parameters p;
    for (const ScanLayout& s : acq.scans) {
        ScanParameters q;
        q.stretch_height.assign(s.stretches.size(), 0.0);
        p.scans.push_back(q);
    }
    return p;
}

Ray ray_of(const Acquisition& acq, const Parameters& p, const Sighting& g) {
    stretch_of(acq, g);
    if (p.scans.size() != acq.scans.size()) throw Error("geometry: the parameters and the acquisition differ in their scans");
    const ScanParameters& sp = p.scans[static_cast<std::size_t>(g.scan)];
    const double row_time = row_time_of(acq, p);
    const model::At at = at_of(acq, row_time, g);
    const double detector[1] = {p.roll}, own[4] = {sp.axis, sp.axis_slope, sp.axial_scale, sp.column_scale}, place[3] = {sp.d[0], sp.d[1], sp.height};
    const double stage[4] = {p.stage.height_once[0], p.stage.height_once[1], p.stage.axis_twice[0], p.stage.axis_twice[1]};
    const double stretch[1] = {sp.stretch_height.at(static_cast<std::size_t>(g.stretch))};
    const int nt = terms_of(p.map);
    std::vector<double> map = p.map.eu, phi(static_cast<std::size_t>(nt));
    map.insert(map.end(), p.map.ev.begin(), p.map.ev.end());
    p.map.basis(g.col, g.row, phi.data());
    double X, Y;
    model::ideal_position<double>(map.data(), phi.data(), nt, nullptr, 0.0, 0.0, g.col, g.row, X, Y);
    Ray r;
    r.angle_deg = at.th * (180.0 / kPi) + fan_angle(acq, g);
    model::ray_of(detector, stage, own, place, stretch, at, model::now(at, 0.0), X, Y, r.s, r.z);
    return r;
}

std::vector<std::array<double, 3>> lens_residuals(const Acquisition& acq, const Parameters& p, const std::vector<LensPatch>& lens) {
    if (p.scans.size() != acq.scans.size()) throw Error("geometry: the parameters and the acquisition differ in their scans");
    std::vector<std::array<double, 3>> out;
    out.reserve(lens.size());
    for (const LensPatch& l : lens) {
        const LensLines f = lens_lines(acq, p.about_height, l);
        const ScanParameters& a = p.scans[static_cast<std::size_t>(l.scan_a)];
        const ScanParameters& b = p.scans[static_cast<std::size_t>(l.scan_b)];
        const double pa[3] = {a.d[0], a.d[1], a.height}, pb[3] = {b.d[0], b.d[1], b.height};
        double d[3];
        model::lens_displacement(pa, a.rotation, pb, b.rotation, f.q, d);
        out.push_back({d[0] - l.moved[0], d[1] - l.moved[1], d[2] - l.moved[2]});
    }
    return out;
}

std::vector<std::array<double, 3>> residuals(const Acquisition& acq, const Parameters& p, const std::vector<Comparison>& comparisons) {
    std::vector<std::array<double, 3>> out;
    out.reserve(comparisons.size());
    Blocks blocks = blocks_of(acq, p);
    for (const Comparison& c : comparisons) out.push_back(residual_of(acq, p, blocks, c));
    return out;
}

Comparison comparison_of(const Acquisition& acq, const std::string& kind, int scan_a, int stretch_a, int scan_b, int stretch_b, const ViewRequest& q, const ViewMeasurement& m) {
    Comparison c;
    c.kind = kind;
    c.opposite = q.mirror;
    c.correlation = m.correlation;
    c.a.scan = scan_a, c.a.stretch = stretch_a, c.b.scan = scan_b, c.b.stretch = stretch_b;
    const Trajectory& ta = stretch_of(acq, c.a).course;
    const Trajectory& tb = stretch_of(acq, c.b).course;
    // A's block: frames frame_a .., rows row_a .., columns col_a ..; its middle
    const double half = (m.frames - 1) / 2.0, across = (m.cols - 1) / 2.0;
    c.a.frame = static_cast<double>(m.frame_a) + half;
    c.a.row = m.row_a + (m.rows - 1) / 2.0;
    c.a.col = m.col_a + across;
    // B's block was cut where the record puts the same lines, frame by frame, and the registration found A's
    // content m.dq frames, m.dv rows and m.du columns further on in it (registration.hpp; view_plan.hpp states the
    // cut: frame q of B's block lies rows_b - rows_a of that frame above A's rows)
    c.b.frame = static_cast<double>(m.frame_b) + half + m.dq;
    c.b.row = c.a.row + m.dv + at_frame(tb.rows, c.b.frame) - at_frame(ta.rows, c.a.frame + m.dq);
    c.b.col = q.mirror ? m.col_b + across - m.du : m.col_b + across + m.du;
    if (q.sway_px != 0.0) {  // B was read that much further on (session.hpp)
        const double from_middle = c.b.row - mid_row(acq);
        const double angle = at_frame(tb.angle_deg, c.b.frame) + q.sway_row_deg * (q.sway_rows_from_middle ? std::fabs(from_middle) : from_middle) - q.sway_phase_deg;
        c.b.col += q.sway_px * std::cos(angle * (kPi / 180.0));
    }
    return c;
}

namespace {
GeometrySolution solve_once(const Acquisition& acq, const std::vector<Comparison>& comparisons, const std::vector<LensPatch>& lens, const Parameters& start,
                            const GeometryOptions& options, observable::Modes* modes = nullptr);
}

namespace {
// one solve, the map's undetermined terms held (GeometryOptions::undetermined_map)
GeometrySolution solve_determined(const Acquisition& acq, const std::vector<Comparison>& comparisons, const std::vector<LensPatch>& lens, const Parameters& start,
                                  const GeometryOptions& options) {
    GeometrySolution solution = solve_once(acq, comparisons, lens, start, options);
    if (!(options.undetermined_map > 0)) return solution;
    // the map's terms that cannot be told from another unknown: held, and the rest solved again
    GeometryOptions how = options;
    std::vector<std::string> held;
    for (int pass = 0; pass < 4; ++pass) {
        std::vector<std::string> more;
        for (const GeometrySolution::Correlated& c : solution.correlated) {
            if (std::fabs(c.correlation) <= options.undetermined_map) continue;
            // (not the radial unknown: it is what stands for the terms that the comparisons do not give one by one)
            for (const std::string* name : {&c.a, &c.b})
                if (name->rfind("map.", 0) == 0 && *name != "map.radial" && std::find(more.begin(), more.end(), *name) == more.end()) more.push_back(*name);
        }
        if (more.empty()) break;
        for (const std::string& n : more) how.held.push_back(n), held.push_back(n);
        solution = solve_once(acq, comparisons, lens, start, how);
    }
    solution.undetermined = held;
    return solution;
}
}  // namespace

GeometrySolution solve_geometry(const Acquisition& acq, const std::vector<Comparison>& comparisons, const std::vector<LensPatch>& lens, const Parameters& start,
                                const GeometryOptions& options) {
    observable::Modes modes;
    const auto run = [&](const Parameters& p, const GeometryOptions& how) {
        if (how.observable_map) return solve_once(acq, comparisons, lens, p, how, &modes);
        return solve_determined(acq, comparisons, lens, p, how);
    };
    if (options.observable_map) {
        if (options.radial_map || options.undetermined_map || !lens.empty() || comparisons.empty())
            throw Error("observable map requires projection comparisons and no other map constraint");
        for (const auto& sc : acq.scans)
            if (!std::isfinite(sc.axis) || sc.moved_on_stage) throw Error("observable map requires fixed-stage scans with nominal axes");
        for (const auto& key : options.held)
            if (key == "map" || key.starts_with("map.")) throw Error("observable map cannot hold individual terms");
        for (const auto& key : options.freed)
            if (key.starts_with("map.")) throw Error("observable map cannot free individual terms");
        if (!start.map.i.empty()) throw Error("observable map constructs its own zero initial map");
    }
    GeometrySolution solution = run(start, options);
    if (!options.tilts_after) return solution;
    // the tilts of the scans compared with another at one angle, from that solution (GeometryOptions::tilts_after)
    std::vector<std::uint8_t> paired(acq.scans.size(), 0);
    for (const Comparison& c : comparisons)
        if (!c.opposite && c.a.scan != c.b.scan) paired[static_cast<std::size_t>(c.a.scan)] = paired[static_cast<std::size_t>(c.b.scan)] = 1;
    GeometryOptions tilted = options;
    bool any = false;
    for (std::size_t k = 0; k < acq.scans.size(); ++k) {
        tilted.held.push_back(fmt("scan%zu.axial_scale", k));
        if (static_cast<int>(k) == acq.anchor || !paired[k]) continue;
        tilted.freed.push_back(fmt("scan%zu.tilt_x", k)), tilted.freed.push_back(fmt("scan%zu.tilt_y", k));
        any = true;
    }
    if (!any) return solution;
    const std::vector<std::string> undetermined = solution.undetermined;
    for (const std::string& n : undetermined) tilted.held.push_back(n);
    solution = run(solution.parameters, tilted);
    for (const std::string& n : undetermined)
        if (!std::count(solution.undetermined.begin(), solution.undetermined.end(), n)) solution.undetermined.push_back(n);
    return solution;
}

namespace {

GeometrySolution solve_once(const Acquisition& acq, const std::vector<Comparison>& comparisons, const std::vector<LensPatch>& lens, const Parameters& start,
                            const GeometryOptions& options, observable::Modes* modes) {
    SolveOptions so;
    so.huber = options.huber, so.max_iterations = options.max_iterations;
    fitting::validate(so);
    if (!std::isfinite(options.lens_huber) || options.lens_huber < 0) throw Error("geometry: the lens patches' Huber scale is not a number from zero up");
    const bool select = modes && modes->spectrum.empty();
    Blocks blocks = blocks_of(acq, start, options.radial_map);
    if (select) {
        blocks.shape = geometry::empty_map(acq.rows, acq.cols, 3);
        blocks.shape.i.push_back(3);
        blocks.shape.j.push_back(1);
        blocks.shape.eu.push_back(0);
        blocks.shape.ev.push_back(0);
        blocks.map.assign(2 * blocks.shape.i.size(), 0);
    }
    std::vector<LensLines> lines;
    std::vector<std::uint8_t> lensed(acq.scans.size(), 0);
    lines.reserve(lens.size());
    for (const LensPatch& l : lens) {
        lines.push_back(lens_lines(acq, blocks.about_height, l));
        lensed[static_cast<std::size_t>(l.scan_a)] = lensed[static_cast<std::size_t>(l.scan_b)] = 1;
    }
    bool apart = false;
    for (const Comparison& c : comparisons) {
        stretch_of(acq, c.a), stretch_of(acq, c.b);
        apart = apart || (!c.opposite && c.a.scan != c.b.scan && (acq.scans[static_cast<std::size_t>(c.a.scan)].moved_on_stage || acq.scans[static_cast<std::size_t>(c.b.scan)].moved_on_stage));
    }
    std::vector<Slot> slots = slots_of(acq, blocks, lensed, apart);
    // lens patches alone (the small solves: an edge by itself, an edge left out) ask for places and rotations only
    if (comparisons.empty())
        for (Slot& s : slots)
            if (!s.of_volume) s.free = false;
    {
        for (const auto* list : {&options.held, &options.freed})
            for (const std::string& name : *list)
                if (std::none_of(slots.begin(), slots.end(), [&](const Slot& s) { return names(name, s.name); })) throw Error("geometry: no unknown is named " + name);
        const auto among = [](const std::vector<std::string>& list, const Slot& s) { return std::any_of(list.begin(), list.end(), [&](const std::string& n) { return names(n, s.name); }); };
        for (Slot& s : slots) {
            if (among(options.freed, s) || (modes && s.block == blocks.map.data())) s.free = true;
            if (among(options.held, s)) s.free = false;
            if (s.gauge && s.free) {
                if (std::count(options.freed.begin(), options.freed.end(), s.name)) throw Error("geometry: " + s.name + " cannot be told from the pixel size and is not solved for");
                s.free = false;
            }
            if (s.tied && s.free) {
                if (std::count(options.freed.begin(), options.freed.end(), s.name)) throw Error("geometry: " + s.name + " is one of the map's four radial terms, which are solved as one (map.radial)");
                s.free = false;
            }
        }
    }
    std::vector<Wiring> wiring;
    wiring.reserve(comparisons.size());
    for (const Comparison& c : comparisons) wiring.push_back(wire(acq, blocks, c));

    // The problem with the free unknowns as they stand in `slots`, and its Jacobian's columns: one per free unknown
    // that some comparison's block holds, in the order of the slots.
    struct Built {
        std::unique_ptr<ceres::Problem> problem;
        std::vector<double*> free_blocks;
        std::vector<std::size_t> column_slot;  // per column of the Jacobian over free_blocks: the slot
    };
    const auto build = [&](const observable::Modes* reduced = nullptr) {
        Built out;
        out.problem = std::make_unique<ceres::Problem>();
        ceres::Problem& problem = *out.problem;
        ceres::LossFunction* loss = options.huber > 0 ? new ceres::HuberLoss(options.huber) : nullptr;
        for (const Wiring& w : wiring) {
            auto* cost = new ceres::DynamicAutoDiffCostFunction<SameLines, 4>(new SameLines(w.f));
            for (int size : w.sizes) cost->AddParameterBlock(size);
            cost->SetNumResiduals(2);
            problem.AddResidualBlock(cost, loss, w.blocks);
        }
        if (wiring.empty() && loss) delete loss;
        ceres::LossFunction* lens_loss = options.lens_huber > 0 && !lens.empty() ? new ceres::HuberLoss(options.lens_huber) : nullptr;
        for (std::size_t i = 0; i < lens.size(); ++i) {
            const std::size_t a = static_cast<std::size_t>(lens[i].scan_a), b = static_cast<std::size_t>(lens[i].scan_b);
            problem.AddResidualBlock(new ceres::AutoDiffCostFunction<LensLines, 3, 3, 3, 3, 3>(new LensLines(lines[i])), lens_loss, blocks.place[a].data(), blocks.turn[a].data(),
                                     blocks.place[b].data(), blocks.turn[b].data());
        }
        // each block that the problem holds: constant, or with a part of it held
        std::map<double*, std::vector<std::size_t>> by_block;
        std::vector<double*> order;
        for (std::size_t i = 0; i < slots.size(); ++i) {
            if (!problem.HasParameterBlock(slots[i].block)) continue;
            if (!by_block.count(slots[i].block)) order.push_back(slots[i].block);
            by_block[slots[i].block].push_back(i);
        }
        for (double* block : order) {
            const std::vector<std::size_t>& in = by_block[block];
            std::vector<int> held;
            for (std::size_t i : in)
                if (!slots[i].free) held.push_back(slots[i].index);
            if (held.size() == in.size()) {
                problem.SetParameterBlockConstant(block);
                continue;
            }
            if (reduced && block == blocks.map.data())
                problem.SetManifold(block, new observable::Subspace(reduced->basis));
            else if (!held.empty()) problem.SetManifold(block, new ceres::SubsetManifold(slots[in[0]].size, held));
            out.free_blocks.push_back(block);
            for (std::size_t i : in)
                if (slots[i].free) out.column_slot.push_back(i);
        }
        return out;
    };
    // the Jacobian over the free unknowns with its columns normalised, and the columns' norms
    const auto design = [&](Built& b, std::vector<double>& norm) {
        ceres::Problem::EvaluateOptions eo;
        eo.parameter_blocks = b.free_blocks;
        eo.apply_loss_function = false;
        ceres::CRSMatrix J;
        if (!b.problem->Evaluate(eo, nullptr, nullptr, nullptr, &J)) throw Error("geometry: the residuals could not be evaluated");
        norm = fitting::column_norms(b.column_slot.size(), J.values.size(), [&](std::size_t e) { return static_cast<std::size_t>(J.cols[e]); },
                                     [&](std::size_t e) { return J.values[e]; });
        std::vector<Eigen::Triplet<double>> entries;
        entries.reserve(J.values.size());
        for (int r = 0; r < J.num_rows; ++r)
            for (int e = J.rows[static_cast<std::size_t>(r)]; e < J.rows[static_cast<std::size_t>(r) + 1]; ++e) {
                const double n = norm[static_cast<std::size_t>(J.cols[static_cast<std::size_t>(e)])];
                if (n > 0) entries.emplace_back(r, J.cols[static_cast<std::size_t>(e)], J.values[static_cast<std::size_t>(e)] / n);
            }
        Eigen::SparseMatrix<double> d(J.num_rows, static_cast<int>(b.column_slot.size()));
        d.setFromTriplets(entries.begin(), entries.end());
        return d;
    };

    GeometrySolution out;
    out.solver.solver_version = CERES_VERSION_STRING;
    // unknowns asked free that no comparison depends on are held where they started, and said: first a scan's place,
    // which only comparisons with another scan and lens patches give
    {
        std::vector<std::uint8_t> joined = lensed;
        for (const Comparison& c : comparisons)
            if (c.a.scan != c.b.scan) joined[static_cast<std::size_t>(c.a.scan)] = joined[static_cast<std::size_t>(c.b.scan)] = 1;
        for (Slot& s : slots)
            if (s.free && s.place_of >= 0 && !joined[static_cast<std::size_t>(s.place_of)]) s.free = false, out.unused.push_back(s.name);
    }
    {
        Built first = build();
        std::set<std::size_t> used(first.column_slot.begin(), first.column_slot.end());
        std::vector<double> norm;
        if (!first.column_slot.empty()) design(first, norm);
        for (std::size_t c = 0; c < first.column_slot.size(); ++c)
            if (norm[c] == 0.0 && !(modes && slots[first.column_slot[c]].block == blocks.map.data())) used.erase(first.column_slot[c]);
        for (std::size_t i = 0; i < slots.size(); ++i)
            if (slots[i].free && !used.count(i)) slots[i].free = false, out.unused.push_back(slots[i].name);
    }
    if (select) {
        // Use the same Jacobian as the solver, before column normalization of
        // the map terms. Changing only phi_b keeps the motion columns identical.
        const auto jacobians = [&](Eigen::MatrixXd* motion) {
            Built b = build();
            std::vector<double> norm;
            const Eigen::MatrixXd j = Eigen::MatrixXd(design(b, norm));
            Eigen::MatrixXd map = Eigen::MatrixXd::Zero(j.rows(), blocks.map.size());
            if (motion) motion->resize(j.rows(), j.cols());
            int k = 0;
            for (std::size_t c = 0; c < b.column_slot.size(); ++c) {
                const Slot& slot = slots[b.column_slot[c]];
                if (slot.block == blocks.map.data()) map.col(slot.index) = j.col(c) * norm[c];
                else if (motion) motion->col(k++) = j.col(c);
            }
            if (motion) motion->conservativeResize(Eigen::NoChange, k);
            return map;
        };
        Eigen::MatrixXd motion;
        const Eigen::MatrixXd measured = jacobians(&motion);
        for (std::size_t i = 0; i < comparisons.size(); ++i) {
            const auto& c = comparisons[i];
            const double u = c.a.col - acq.scans[c.a.scan].axis;
            const double col = acq.scans[c.b.scan].axis + (c.opposite ? -u : u);
            blocks.shape.basis(col, c.b.row, wiring[i].f.phi_b.data());
        }
        const Eigen::MatrixXd nominal = jacobians(nullptr);
        for (Wiring& w : wiring) blocks.shape.basis(w.f.cb, w.f.vb, w.f.phi_b.data());
        modes->compute(blocks.shape, motion, nominal, measured, so.rcond);
    }
    if (modes) {
        out.map_rank = static_cast<int>(modes->basis.cols());
        out.map_spectrum = modes->spectrum;
        out.map_perturbation = modes->perturbation;
        // The manifold replaces the map block's tangent coordinates. Keep
        // slot order in sync with Ceres, including the rank-zero case.
        for (Slot& s : slots) {
            if (s.block != blocks.map.data()) continue;
            s.free = s.index < modes->basis.cols();
            if (s.free) s.name = "map.mode" + std::to_string(s.index);
        }
    }
    Built built = build(modes);
    for (std::size_t i : built.column_slot) out.free.push_back(slots[i].name);
    if ((comparisons.empty() && lens.empty()) || out.free.empty())
        throw Error("INSUFFICIENT_SUPPORT: the geometry's solve has " + std::to_string(comparisons.size()) + " comparisons and " + std::to_string(lens.size()) + " lens patches for " +
                    std::to_string(out.free.size()) + " unknowns");
    ceres::Solver::Summary summary;
    ceres::Solve(fitting::options(static_cast<int>(out.free.size()), so), built.problem.get(), &summary);
    out.solver = fitting::summary(summary);
    {
        std::vector<double> norm;
        const Eigen::SparseMatrix<double> d = design(built, norm);
        std::vector<int> dependent;
        out.rank = fitting::design_rank(d, so.rcond, &dependent);
        if (out.rank != static_cast<int>(out.free.size())) {
            std::string names;
            for (int c : dependent) names += (names.empty() ? "" : ", ") + out.free[static_cast<std::size_t>(c)];
            throw Error("RANK_DEFICIENT: the geometry's free unknowns depend on each other (rank " + std::to_string(out.rank) + " of " + std::to_string(out.free.size()) +
                        "); hold one of each dependent set, among them: " + names);
        }
        // unknowns the measurements hardly tell apart: the correlations of their estimates, (J^T J)^-1 scaled
        const Eigen::MatrixXd dense = Eigen::MatrixXd(d);
        const Eigen::MatrixXd cov = (dense.transpose() * dense).ldlt().solve(Eigen::MatrixXd::Identity(d.cols(), d.cols()));
        for (int i = 0; i < cov.rows(); ++i)
            for (int j = i + 1; j < cov.cols(); ++j) {
                const double r = cov(i, j) / std::sqrt(cov(i, i) * cov(j, j));
                if (std::isfinite(r) && std::fabs(r) > 0.9) out.correlated.push_back({out.free[static_cast<std::size_t>(i)], out.free[static_cast<std::size_t>(j)], r});
            }
    }
    if (!out.solver.usable) throw Error(out.solver.termination + ": " + out.solver.message);
    out.parameters = parameters_of(blocks);
    if (modes) {
        auto view = out.parameters.map.view();
        view.det_rows = acq.rows;
        view.det_cols = acq.cols;
        detector_map_plan(view);
    }
    if (blocks.radial) {
        const double R = blocks.shape.cs;
        out.radial_map.solved = true;
        out.radial_map.cubic = blocks.radial_map[0], out.radial_map.k = blocks.radial_map[0] / (R * R * R);
    }

    out.residual = residuals(acq, out.parameters, comparisons);
    std::map<std::tuple<std::string, int, int>, std::vector<std::size_t>> groups;
    for (std::size_t i = 0; i < comparisons.size(); ++i) {
        const Comparison& c = comparisons[i];
        groups[{c.kind, -1, -1}].push_back(i);
        groups[{c.kind, c.a.scan, c.b.scan}].push_back(i);
    }
    for (const auto& [key, members] : groups) {
        GeometrySolution::Left l;
        l.kind = std::get<0>(key), l.scan_a = std::get<1>(key), l.scan_b = std::get<2>(key);
        l.n = members.size();
        for (int j = 0; j < 3; ++j) {
            std::vector<double> v;
            for (std::size_t i : members) v.push_back(out.residual[i][static_cast<std::size_t>(j)]);
            l.rms[j] = rms_of(v), l.median[j] = median_of(v);
        }
        out.left.push_back(l);
    }
    out.lens_residual = lens_residuals(acq, out.parameters, lens);
    std::map<std::pair<int, int>, std::vector<std::size_t>> edges;
    for (std::size_t i = 0; i < lens.size(); ++i) edges[{-1, -1}].push_back(i), edges[{lens[i].scan_a, lens[i].scan_b}].push_back(i);
    for (const auto& [key, members] : edges) {
        GeometrySolution::Left l;
        l.kind = "lens", l.scan_a = key.first, l.scan_b = key.second, l.n = members.size();
        for (int j = 0; j < 3; ++j) {
            std::vector<double> v;
            for (std::size_t i : members) v.push_back(out.lens_residual[i][static_cast<std::size_t>(j)]);
            l.rms[j] = rms_of(v), l.median[j] = median_of(v);
        }
        out.left.push_back(l);
    }
    return out;
}

}  // namespace

namespace {
Json num(double v) { return Json::of(v); }
Json numbers(const std::vector<double>& v) {
    Json j = Json::list();
    for (double x : v) j.add(num(x));
    return j;
}
// the parameters by name, the map apart (a calibration file holds it at its top, where the reconstruction reads it)
void parameters_json(const Acquisition& acq, const Parameters& p, Json& out, Json& map) {
    if (p.scans.size() != acq.scans.size()) throw Error("geometry: the parameters and the acquisition differ in their scans");
    Json scans = Json::list();
    for (std::size_t k = 0; k < p.scans.size(); ++k) {
        const ScanParameters& q = p.scans[k];
        Json heights = Json::dict();
        for (std::size_t a = 0; a < q.stretch_height.size(); ++a) heights.set(acq.scans[k].stretches[a].name, num(q.stretch_height[a]));
        Json d = Json::dict();
        d.set("name", Json::of(acq.scans[k].name)).set("axis", num(q.axis)).set("axis_slope", num(q.axis_slope)).set("axial_scale", num(q.axial_scale));
        d.set("d", Json::list().add(num(q.d[0])).add(num(q.d[1]))).set("height", num(q.height)).set("stretch_height", heights).set("mid_height", num(acq.scans[k].mid_height));
        d.set("height_once", Json::list().add(num(q.height_once[0])).add(num(q.height_once[1]))).set("column_scale", num(q.column_scale));
        d.set("rotation", Json::list().add(num(q.rotation[0])).add(num(q.rotation[1])).add(num(q.rotation[2])));
        scans.add(d);
    }
    Json stage = Json::dict();
    stage.set("height_once", Json::list().add(num(p.stage.height_once[0])).add(num(p.stage.height_once[1]))).set("axis_twice", Json::list().add(num(p.stage.axis_twice[0])).add(num(p.stage.axis_twice[1])));
    out.set("roll", num(p.roll)).set("pitch", num(p.pitch)).set("row_time", num(row_time_of(acq, p))).set("stage", stage).set("about_height", num(p.about_height)).set("scans", scans);
    Json mi = Json::list(), mj = Json::list();
    for (const int v : p.map.i) mi.add(Json::whole_number(v));
    for (const int v : p.map.j) mj.add(Json::whole_number(v));
    map = Json::dict();
    map.set("c0", num(p.map.c0)).set("cs", num(p.map.cs)).set("v0", num(p.map.v0)).set("vs", num(p.map.vs)).set("i", mi).set("j", mj).set("eu", numbers(p.map.eu)).set("ev", numbers(p.map.ev));
}
}  // namespace

std::string parameters_json(const Acquisition& acq, const Parameters& p) {
    Json out = Json::dict(), map;
    parameters_json(acq, p, out, map);
    out.set("map", map);
    return out.text();
}

// as solution_json writes them: {roll, stage: {height_once: [cos, sin], axis_twice: [cos, sin]}, scans: [{axis,
//  axis_slope, axial_scale, d: [d0, d1], height, height_once: [cos, sin], rotation: [x, y, z], stretch_height: {name: rows}}],
//  about_height, map: {i, j, eu, ev, c0, cs, v0, vs}}
Parameters parse_parameters(const Acquisition& acq, const std::string& text, bool strict) {
    Parameters p = empty_parameters(acq);
    if (!strict && text.empty()) return p;
    const Json j = Json::parse(text);
    const auto number = [strict](const Json& object, const char* key, double fallback) {
        const Json* v = object.find(key);
        if (strict && v && !v->is(Json::Number)) throw Error(std::string("geometry: expected numeric ") + key);
        return v && v->is(Json::Number) ? v->number : fallback;
    };
    const auto vector = [strict](const Json& object, const char* key, auto& dst) {
        if (const auto* v = object.find(key)) {
            if (strict && (!v->is(Json::Array) || v->array.size() != std::size(dst)))
                throw Error(std::string("geometry: invalid dimensions for ") + key);
            for (std::size_t i = 0; i < std::min(std::size(dst), v->array.size()); ++i) {
                if (strict && !v->array[i].is(Json::Number)) throw Error(std::string("geometry: expected numeric ") + key);
                dst[i] = v->array[i].number;
            }
        }
    };
    p.roll = number(j, "roll", 0.0);
    p.pitch = number(j, "pitch", 0.0);
    p.row_time = number(j, "row_time", std::nan(""));
    p.about_height = number(j, "about_height", 0.0);
    if (const Json* map = j.find("map"); map && (strict || map->is(Json::Object))) p.map = geometry::parse_map(map->text());
    if (const Json* st = j.find("stage")) {
        if (strict && !st->is(Json::Object)) throw Error("geometry: expected stage parameters");
        vector(*st, "height_once", p.stage.height_once);
        vector(*st, "axis_twice", p.stage.axis_twice);
    }
    if (!j.find("scans")) throw Error("geometry calibration: no scans given");
    const Json& scans = *j.find("scans");
    if (scans.array.size() != acq.scans.size()) throw Error("geometry: the parameters and the acquisition differ in their scans");
    for (std::size_t k = 0; k < scans.array.size(); ++k) {
        const Json& sj = scans.array[k];
        ScanParameters& q = p.scans[k];
        if (strict && !sj.find("axis")) throw Error("geometry: missing scan axis");
        if (const auto* name = sj.find("name"); strict && name &&
            (!name->is(Json::String) || name->string != acq.scans[k].name))
            throw Error("geometry: scan name does not match the acquisition at index " + std::to_string(k));
        q.axis = number(sj, "axis", 0.0), q.axis_slope = number(sj, "axis_slope", 0.0), q.axial_scale = number(sj, "axial_scale", 0.0);
        q.height = number(sj, "height", 0.0), q.column_scale = number(sj, "column_scale", 0.0);
        vector(sj, "d", q.d);
        vector(sj, "height_once", q.height_once);
        vector(sj, "rotation", q.rotation);
        if (const Json* h = sj.find("stretch_height")) {
            if (strict && !h->is(Json::Object)) throw Error("geometry: expected stretch heights by name");
            const auto& stretches = acq.scans[k].stretches;
            if (strict) {
                for (const auto& entry : h->object) {
                    if (std::none_of(stretches.begin(), stretches.end(), [&](const auto& st) { return st.name == entry.first; }))
                        throw Error("geometry: unknown stretch " + entry.first);
                }
            }
            for (std::size_t a = 0; a < stretches.size(); ++a) q.stretch_height[a] = number(*h, stretches[a].name.c_str(), 0.0);
        }
    }
    return p;
}

std::string solution_json(const Acquisition& acq, const GeometrySolution& s) {
    const auto names = [](const std::vector<std::string>& v) {
        Json j = Json::list();
        for (const std::string& x : v) j.add(Json::of(x));
        return j;
    };
    Json left = Json::list();
    for (const GeometrySolution::Left& l : s.left) {
        Json d = Json::dict();
        d.set("kind", Json::of(l.kind)).set("scan_a", Json::whole_number(l.scan_a)).set("scan_b", Json::whole_number(l.scan_b)).set("n", Json::whole_number(static_cast<long long>(l.n)));
        d.set("rms", Json::list().add(num(l.rms[0])).add(num(l.rms[1])).add(num(l.rms[2]))).set("median", Json::list().add(num(l.median[0])).add(num(l.median[1])).add(num(l.median[2])));
        left.add(d);
    }
    Json solver = Json::dict();
    solver.set("cost", num(s.solver.cost)).set("iterations", Json::whole_number(s.solver.iterations)).set("evaluations", Json::whole_number(s.solver.evaluations));
    solver.set("usable", Json::of_bool(s.solver.usable)).set("termination", Json::of(s.solver.termination)).set("message", Json::of(s.solver.message));
    solver.set("solver_version", Json::of(s.solver.solver_version)).set("rank", Json::whole_number(s.rank));
    Json out = Json::dict(), map;
    parameters_json(acq, s.parameters, out, map);
    Json correlated = Json::list();
    for (const GeometrySolution::Correlated& c : s.correlated) correlated.add(Json::list().add(Json::of(c.a)).add(Json::of(c.b)).add(num(c.correlation)));
    out.set("map", map).set("free", names(s.free)).set("unused", names(s.unused));
    if (const GeometrySolution::RadialMap& r = s.radial_map; r.solved)  // (the map above is this, written out in its terms)
        out.set("radial_map", Json::dict().set("cubic", num(r.cubic)).set("k_per_px2", num(r.k)));
    if (!s.undetermined.empty()) out.set("undetermined", names(s.undetermined));  // (the map's terms held: GeometryOptions::undetermined_map)
    if (!s.map_spectrum.empty()) {
        Json sigma = Json::list();
        for (double v : s.map_spectrum) sigma.add(num(v));
        out.set("map_spectrum", sigma).set("map_perturbation", num(s.map_perturbation)).set("map_rank", Json::whole_number(s.map_rank));
    }
    out.set("correlated", correlated).set("solver", solver).set("left", left);
    return out.text();
}

}  // namespace vc_tomography::calibration::geometry_calibration
