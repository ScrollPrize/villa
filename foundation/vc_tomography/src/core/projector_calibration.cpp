#include "common/projector_plan.hpp"

#include <climits>
#include "calibration/geometry_json.hpp"
#include "calibration/stats.hpp"
#include "io/scan_identity.hpp"

namespace vc_tomography::projection {
namespace gc = calibration::geometry_calibration;
namespace {
using namespace geometry::joint;

int index(const Json& j, const char* key) {
    const double n = number(j, key, "projector");
    if (!(n >= 0 && n <= INT_MAX && n == std::floor(n))) throw Error(std::string("projector: invalid index ") + key);
    return static_cast<int>(n);
}

void check_distinct(const gc::ScanLayout& scan, const gc::StretchLayout& stretch) {
    for (const auto& other : scan.stretches) {
        if (stretch.index == other.index && stretch.first < other.end && stretch.end > other.first)
            throw Error("projector: calibration repeats a recorded exposure in two stretches");
    }
}

gc::ScanLayout restore(const Json& doc, std::size_t k, const calibration::Record& rec, const Acquisition& acq, double& exposure) {
    const auto& saved = joint_stretches(doc, k);
    const auto& scan = member(member(doc, "layout", "geometry"), "scans", "layout").array[k];
    const auto& stretches = member(scan, "stretches", "scan").array;
    gc::ScanLayout out;
    out.name = member(scan, "name", "scan").string;
    out.mid_height = number(scan, "mid_height", "scan");
    if (const auto* moved = scan.find("moved_on_stage")) out.moved_on_stage = moved->boolean;
    if (scan.find("frames_per_turn")) out.frames_per_turn = index(scan, "frames_per_turn");
    std::vector<double> gates;
    std::vector<std::size_t> offsets;
    std::size_t offset = 0;
    for (const auto& s : rec.stretches) {
        offsets.push_back(offset);
        if (s.role == calibration::Role::Projection) offset += s.n_frames;
    }
    for (std::size_t j = 0; j < saved.size(); ++j) {
        const auto& st = saved[j];
        gc::StretchLayout layout;
        layout.index = index(stretches[j], "index");
        if (std::size_t(layout.index) >= rec.stretches.size()) throw Error("projector: missing recorded stretch");
        const auto& s = rec.stretches[layout.index];
        if (s.role != calibration::Role::Projection || s.rows != acq.rows || s.cols != acq.cols ||
            s.rot_trig.size() != st.frames || s.rot_delta.size() != st.frames || offsets[layout.index] != st.offset ||
            (!s.z_center.empty() && s.z_center.size() != st.frames)) throw Error("projector: calibration and recorded stretch disagree");
        // trajectory() uses the fixed motor position for a turn at rest.
        // Never substitute that fallback for a calibrated helical stretch.
        if (st.helix && s.z_center.empty())
            throw Error("projector: helical stretch requires per-frame axial encoder positions");
        layout.name = st.name;
        layout.helix = st.helix;
        layout.offset = st.offset;
        const auto range = stretch_on_disk(stretches[j]);
        if (range[1] - st.offset > INT_MAX) throw Error("projector: stretch frame index exceeds int range");
        layout.first = range[0] - st.offset;
        layout.end = range[1] - st.offset;
        check_distinct(out, layout);
        layout.course = calibration::trajectory(rec, s, acq.row_sign);
        out.stretches.push_back(std::move(layout));
        for (double t : s.timer_delta) if (t > 0 && t <= acq.period_s) gates.push_back(t / acq.period_s);
    }
    exposure = gates.empty() ? 0 : calibration::median(std::move(gates));
    return out;
}
}  // namespace

AcquisitionData from_calibration(const std::string& text, const std::vector<std::string>& masters) {
    const auto cal = geometry::Calibration::parse(text);
    const auto names = cal.scans();
    if (names.empty() || (!masters.empty() && names.size() != masters.size()))
        throw Error("projector: expected one master per calibrated scan");
    const auto doc = Json::parse(text);
    const auto& layout = member(doc, "layout", "geometry");
    if (member(layout, "scans", "layout").array.size() != names.size()) throw Error("projector: inconsistent scan count");
    AcquisitionData data;
    Acquisition& acq = data.acquisition;
    acq.rows = index(layout, "rows");
    acq.cols = index(layout, "cols");
    acq.anchor = index(layout, "anchor");
    acq.per_turn = index(layout, "frames_per_turn");
    acq.pixel_um = number(layout, "pixel_um", "layout");
    acq.row_sign = cal.row_sign();
    acq.period_s = period_of(doc);
    if (!(acq.period_s > 0 && std::isfinite(acq.period_s))) throw Error("projector: invalid frame period");
    acq.row_time = cal.rolling_shutter() / std::max(1, acq.rows - 1);
    acq.rows_from_middle = cal.rows_from_middle();
    if (layout.find("fan")) acq.fan = number(layout, "fan", "layout");
    if (layout.find("per_depth")) acq.per_depth = number(layout, "per_depth", "layout");
    data.exposure.resize(names.size());
    std::vector<std::string> sources;
    for (std::size_t k = 0; k < names.size(); ++k) {
        const std::string& path = masters.empty() ? names[k] : masters[k];
        // Use exactly the latched exposure centres and height convention of the
        // calibration. Do not inspect frame content when restoring a model.
        const auto rec = calibration::read_record(path, false);
        if (!io::same_acquisition(doc, k, names[k], path, &rec) ||
            !(std::abs(calibration::pixel_um(rec) - acq.pixel_um) <= 1e-8 * acq.pixel_um))
            throw Error("projector: master does not match calibrated scan " + std::to_string(k));
        auto scan = restore(doc, k, rec, acq, data.exposure[k]);
        // Exposure exclusion uses (scan, stretch, frame). Reject aliases of
        // the same recorded frame even when it has two different scan IDs.
        const auto source = io::source::absolute(path);
        for (std::size_t i = 0; i < k; ++i)
            if (source == sources[i])
                for (const auto& stretch : scan.stretches) check_distinct(acq.scans[i], stretch);
        sources.push_back(source);
        acq.scans.push_back(std::move(scan));
    }
    auto parameters = member(doc, "parameters", "geometry");
    parameters.put("map", member(doc, "map", "geometry"));
    data.geometry = parse_geometry(acq, parameters.text());
    return data;
}

std::string geometry_json(const Acquisition& acq, const Geometry& g) {
    kernel::check_geometry(acq, g);
    Json out = Json::parse(gc::parameters_json(acq, g.parameters));
    auto& scans = out.find("scans")->array;
    for (std::size_t i = 0; i < scans.size(); ++i)
        scans[i].set("magnification", Json::of(g.magnification.empty() ? 1. : g.magnification[i]));
    auto knots = Json::list();
    for (const auto& m : g.motion) {
        auto k = Json::dict();
        k.set("scan", Json::whole_number(m.scan)).set("stretch", Json::whole_number(m.stretch)).set("frame", Json::whole_number(m.frame));
        k.set("column", Json::of(m.column)).set("row", Json::of(m.row)).set("angle", Json::of(m.angle));
        k.set("roll", Json::of(m.roll)).set("log_magnification", Json::of(m.log_magnification));
        if (m.radial != 0.) k.set("radial", Json::of(m.radial));
        if (m.decenter_x != 0.) k.set("decenter_x", Json::of(m.decenter_x));
        if (m.decenter_y != 0.) k.set("decenter_y", Json::of(m.decenter_y));
        knots.add(std::move(k));
    }
    return out.set("divergence", Json::of(kernel::divergence_of(acq, g))).set("motion", std::move(knots)).text();
}

Geometry parse_geometry(const Acquisition& acq, const std::string& text) {
    const auto j = Json::parse(text);
    Geometry g;
    if (j.find("layout")) throw Error("projector: load a joint calibration with from_calibration");
    g.parameters = gc::parse_parameters(acq, text, true);
    for (const auto& scan : member(j, "scans", "parameters").array)
        g.magnification.push_back(scan.find("magnification") ? number(scan, "magnification", "scan") : 1.);
    if (j.find("divergence")) g.divergence = number(j, "divergence", "parameters");
    if (const auto* motion = j.find("motion")) {
        if (!motion->is(Json::Array)) throw Error("projector: expected a list of motion knots");
        for (const auto& m : motion->array) {
            MotionKnot k{index(m, "scan"), index(m, "stretch"), index(m, "frame")};
            if (m.find("column")) k.column = number(m, "column", "motion");
            if (m.find("row")) k.row = number(m, "row", "motion");
            if (m.find("angle")) k.angle = number(m, "angle", "motion");
            if (m.find("roll")) k.roll = number(m, "roll", "motion");
            if (m.find("log_magnification")) k.log_magnification = number(m, "log_magnification", "motion");
            if (m.find("radial")) k.radial = number(m, "radial", "motion");
            if (m.find("decenter_x")) k.decenter_x = number(m, "decenter_x", "motion");
            if (m.find("decenter_y")) k.decenter_y = number(m, "decenter_y", "motion");
            g.motion.push_back(k);
        }
    }
    kernel::check_geometry(acq, g);
    return g;
}
}  // namespace vc_tomography::projection
