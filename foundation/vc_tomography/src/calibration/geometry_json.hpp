#pragma once
// Shared parts of the joint calibration file used by both reconstruction paths.
#include <array>
#include <cmath>
#include <cstdint>
#include <string_view>
#include <vector>
#include "io/json.hpp"

namespace vc_tomography::geometry::joint {

// (the names by value: taken by reference, GCC's -Wdangling-reference supposes the result may refer to them)
inline const Json& member(const Json& j, std::string_view key, std::string_view where) {
    const Json* v = j.find(std::string(key));
    if (!v) throw Error("geometry: " + std::string(where) + " holds no \"" + std::string(key) + "\"");
    return *v;
}
inline double number_of(const Json& v, const std::string& what) {
    if (!v.is(Json::Number)) throw Error("geometry: " + what + " is not a number");
    return v.number;
}
inline double number(const Json& j, const std::string& key, const std::string& where) {
    return number_of(member(j, key, where), "\"" + key + "\" of " + where);
}
inline std::vector<double> numbers(const Json& v, const std::string& what) {
    if (!v.is(Json::Array)) throw Error("geometry: " + what + " is not a list");
    std::vector<double> out(v.array.size());
    for (std::size_t k = 0; k < out.size(); ++k) out[k] = number_of(v.array[k], "an entry of " + what);
    return out;
}
inline std::vector<double> numbers(const Json& j, const std::string& key, const std::string& where) {
    return numbers(member(j, key, where), "\"" + key + "\" of " + where);
}
inline double period_of(const Json& cal) {
    const Json& rt = member(cal, "row_time", "the geometry");
    const Json* p = rt.find("frame_period_s");
    if (p && p->is(Json::Number) && p->number != 0) return p->number;
    const Json* m = rt.find("measured");
    if (m && m->is(Json::Object)) {
        p = m->find("period_s");
        if (p && p->is(Json::Number) && p->number != 0) return p->number;
    }
    throw Error("the geometry does not say the frame period");
}

// Reject bad frame addresses before an unchecked cast can change the
// identity of an exposure. Leave room to add an offset and a length.
inline std::size_t frame_count(const Json& s, const char* key) {
    const double n = number(s, key, "a stretch");
    if (!(n >= 0 && n < double(PTRDIFF_MAX) && n == std::floor(n)))
        throw Error(std::string("geometry: invalid stretch ") + key);
    return static_cast<std::size_t>(n);
}

// a projection stretch of one scan of a joint calibration, as its layout lists it
struct JointStretch {
    std::string name;
    bool helix = false;
    std::size_t frames = 0, offset = 0;  // its length, and its first frame among the scan's projection frames
};
inline std::vector<JointStretch> joint_stretches(const Json& cal, std::size_t scan) {
    const Json& scans = member(member(cal, "layout", "the geometry"), "scans", "the layout");
    if (!scans.is(Json::Array) || scan >= scans.array.size()) throw Error("geometry: the layout does not hold scan " + std::to_string(scan));
    const Json& list = member(scans.array[scan], "stretches", "a scan of the layout");
    if (!list.is(Json::Array)) throw Error("geometry: a scan's stretches are not a list");
    std::vector<JointStretch> out;
    for (const Json& s : list.array) {
        JointStretch st;
        const Json& name = member(s, "name", "a stretch");
        st.name = name.is(Json::String) ? name.string : std::string();
        const Json* helix = s.find("helix");
        st.helix = helix && helix->is(Json::Bool) && helix->boolean;
        st.frames = frame_count(s, "frames");
        st.offset = frame_count(s, "offset");
        out.push_back(st);
    }
    return out;
}
// the frames of a stretch (as a joint calibration's layout lists it) that were on disk, among the scan's projection
// frames: [first, end); a stretch that does not say is whole
inline std::array<std::size_t, 2> stretch_on_disk(const Json& s) {
    const auto offset = frame_count(s, "offset"), length = frame_count(s, "frames");
    const auto first = s.find("first") ? frame_count(s, "first") : 0;
    const auto end = s.find("end") ? frame_count(s, "end") : length;
    if (first > end || end > length) throw Error("geometry: invalid stretch frame range");
    return {offset + first, offset + end};
}
}  // namespace vc_tomography::geometry::joint
