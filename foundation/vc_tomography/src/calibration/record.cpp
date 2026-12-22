#include "vc_tomography/calibration/record.hpp"

#include <sys/stat.h>

#include <algorithm>
#include <cstdlib>
#include <optional>

#include "io/h5.hpp"
#include "calibration/nxtomo.hpp"
#include "calibration/recording.hpp"
#include "io/source.hpp"
#include "io/text_file.hpp"

namespace vc_tomography::calibration {

const char* role_name(Role r) {
    switch (r) {
        case Role::Dark: return "dark";
        case Role::Flat: return "flat";
        case Role::Projection: return "projection";
        default: return "unknown";
    }
}

bool Values::has_number(const std::string& key) const {
    const auto it = items.find(key);
    return it != items.end() && !it->second.num.empty();
}
double Values::number(const std::string& key) const {
    const auto it = items.find(key);
    if (it == items.end() || it->second.num.empty()) throw Error("the record holds no number '" + key + "'");
    return it->second.num[0];
}
double Values::number(const std::string& key, double fallback) const {
    const auto it = items.find(key);
    return it == items.end() || it->second.num.empty() ? fallback : it->second.num[0];
}
std::string Values::text(const std::string& key) const {
    const auto it = items.find(key);
    return it == items.end() || it->second.str.empty() ? std::string() : it->second.str[0];
}
const std::vector<double>& Values::numbers(const std::string& key) const {
    static const std::vector<double> none;
    const auto it = items.find(key);
    return it == items.end() ? none : it->second.num;
}
const std::vector<std::string>& Values::texts(const std::string& key) const {
    static const std::vector<std::string> none;
    const auto it = items.find(key);
    return it == items.end() ? none : it->second.str;
}

std::vector<int> Record::stretches_with(Role role) const {
    std::vector<int> out;
    for (std::size_t i = 0; i < stretches.size(); ++i)
        if (stretches[i].role == role) out.push_back(static_cast<int>(i));
    return out;
}
std::vector<std::pair<std::int64_t, std::int64_t>> Stretch::frames_on_disk() const {
    std::vector<std::pair<std::int64_t, std::int64_t>> out;
    for (const FramePiece& p : pieces) {
        if (!p.present || p.count <= 0) continue;
        if (!out.empty() && out.back().second == p.first) out.back().second = p.first + p.count;
        else out.push_back({p.first, p.first + p.count});
    }
    return out;
}
std::int64_t Stretch::n_on_disk() const {
    std::int64_t n = 0;
    for (const FramePiece& p : pieces)
        if (p.present) n += p.count;
    return n;
}
bool Stretch::on_disk(std::int64_t frame) const {
    auto it = std::upper_bound(pieces.begin(), pieces.end(), frame, [](std::int64_t f, const FramePiece& p) { return f < p.first; });
    if (it == pieces.begin()) return false;
    --it;
    return it->present && frame < it->first + it->count;
}

const Stretch& Record::stretch(const std::string& entry) const {
    for (const Stretch& s : stretches)
        if (s.entry == entry) return s;
    throw Error("the record has no stretch " + entry);
}

namespace {

constexpr hsize_t kSmall = 16;  // largest array kept as a "value"

// every scalar / small array below `path`, recursively; `skip` names child groups that are not entered
void collect(hid_t loc, const std::string& path, const std::string& prefix, Values& out,
             const std::vector<std::string>& skip = {}) {
    for (const std::string& name : h5::children(loc, path)) {
        if (std::find(skip.begin(), skip.end(), name) != skip.end()) continue;
        const std::string child = path + "/" + name;
        const std::string key = prefix.empty() ? name : prefix + "/" + name;
        if (!h5::exists(loc, child)) continue;  // dangling link
        if (h5::is_dataset(loc, child)) {
            const h5::Shape sh = h5::shape(loc, child);
            if (sh.count() == 0 || sh.count() > kSmall) continue;
            Value v;
            if (sh.type_class == H5T_STRING) v.str = h5::read_strings(loc, child);
            else if (sh.type_class == H5T_INTEGER || sh.type_class == H5T_FLOAT || sh.type_class == H5T_ENUM)
                v.num = h5::read_doubles(loc, child);
            else continue;
            out.items[key] = std::move(v);
        } else {
            collect(loc, child, key, out, skip);
        }
    }
}

std::vector<double> doubles_if(hid_t loc, const std::string& path) {
    return h5::is_dataset(loc, path) ? h5::read_doubles(loc, path) : std::vector<double>();
}
std::vector<std::int32_t> int32_if(hid_t loc, const std::string& path) {
    return h5::is_dataset(loc, path) ? h5::read_int32(loc, path) : std::vector<std::int32_t>();
}
std::string string_if(hid_t loc, const std::string& path) {
    return h5::is_dataset(loc, path) ? h5::read_string(loc, path) : std::string();
}

std::map<std::string, double> positioners(hid_t loc, const std::string& path) {
    std::map<std::string, double> out;
    for (const std::string& name : h5::children(loc, path)) {
        const std::string child = path + "/" + name;
        if (!h5::is_dataset(loc, child)) continue;
        const h5::Shape sh = h5::shape(loc, child);
        if (sh.count() != 1 || (sh.type_class != H5T_INTEGER && sh.type_class != H5T_FLOAT)) continue;
        out[name] = h5::read_double(loc, child);
    }
    return out;
}

std::string directory_of(const std::string& path) {
    const std::size_t i = path.find_last_of('/');
    return i == std::string::npos ? std::string(".") : path.substr(0, i);
}

// where the frames of `dataset` are stored: the pieces of a virtual dataset, or the dataset itself
void frame_pieces(hid_t file, const std::string& file_path, const std::string& dataset, Stretch& s) {
    const h5::FrameDataset fd = h5::frame_dataset(file, dataset);
    s.n_frames = fd.frames;
    s.rows = fd.rows;
    s.cols = fd.cols;
    if (!fd.is_virtual) {
        s.pieces.push_back({file_path, dataset, 0, s.n_frames, 0, true});
        return;
    }
    const std::string dir = directory_of(file_path);
    for (const h5::VirtualPiece& v : fd.pieces) {
        FramePiece p;
        const std::string& name = v.file_name;
        p.file = name == "." ? file_path : (!name.empty() && name[0] == '/' ? name : dir + "/" + name);
        p.dataset = v.dataset;
        if (!v.spans_frames) throw Error(dataset + ": a virtual piece does not hold whole frames");
        p.first = v.first;
        p.count = v.count;
        p.source_first = v.source_first;
        p.present = io::source::is_file(p.file);  // (a remote file: its folder lists it)
        s.pieces.push_back(std::move(p));
    }
    std::sort(s.pieces.begin(), s.pieces.end(), [](const FramePiece& x, const FramePiece& y) { return x.first < y.first; });
}

void read_monitor(hid_t file, const std::string& entry, Monitor& m) {
    const std::string i = entry + "/instrument/";
    if (!h5::is_dataset(file, i + "current/signal")) return;
    m.entry = entry;
    m.current = doubles_if(file, i + "current/signal");
    m.lifetime = doubles_if(file, i + "lifetime/signal");
    m.refill = doubles_if(file, i + "refill/signal");
    m.sbcurr = doubles_if(file, i + "sbcurr/signal");
    m.epoch = doubles_if(file, i + "epoch/value");
    m.elapsed = doubles_if(file, i + "elapsed_time/value");
}

void read_frame_files(const std::string& detector, Stretch& s) {
    std::string last;
    for (const FramePiece& p : s.pieces) {
        if (p.file == last || !p.present) continue;
        last = p.file;
        h5::Id f = h5::open_file(p.file);
        // the detector's group is the parent of the frame dataset
        const std::size_t cut = p.dataset.find_last_of('/');
        const std::string group = cut == std::string::npos ? std::string("/") : p.dataset.substr(0, cut);
        if (s.files.frames_in_file.empty()) collect(f.id, group, "", s.files.header);
        const h5::Shape sh = h5::shape(f.id, p.dataset);
        s.files.frames_in_file.push_back(sh.dims.empty() ? 0 : static_cast<std::int64_t>(sh.dims[0]));
        const auto t = doubles_if(f.id, group + "/time_of_frame");
        s.files.time_of_frame.insert(s.files.time_of_frame.end(), t.begin(), t.end());
    }
    (void)detector;
}

// the stretch as its first `kept` frames: every per-frame list and the pieces
void cut_to(Stretch& s, std::int64_t kept) {
    s.n_frames = kept;
    const auto cut = [](auto& v, std::int64_t most) {
        if (static_cast<std::int64_t>(v.size()) > most) v.resize(static_cast<std::size_t>(most));
    };
    for (std::vector<double>* v : {&s.epoch_trig, &s.timer_trig, &s.timer_delta, &s.timer_period, &s.rot_trig, &s.rot_center, &s.rot_delta, &s.rot_period,
                                   &s.z_trig, &s.z_center, &s.z_delta, &s.z_period, &s.stat_avg, &s.stat_min, &s.stat_max, &s.stat_std, &s.stat_sum})
        cut(*v, kept);
    for (std::vector<std::int32_t>* v : {&s.timer_raw, &s.rot_raw, &s.z_raw}) cut(*v, 2 * kept + 1);
    std::vector<FramePiece> pieces;
    for (FramePiece& p : s.pieces) {
        if (p.first >= kept) continue;
        p.count = std::min(p.count, kept - p.first);
        pieces.push_back(std::move(p));
    }
    s.pieces = std::move(pieces);
}

// A fly scan's record can end one exposure short of its frames: every frame has its trigger (rot_trig), and the arc
// swept and the height latched during the exposure (rot_delta, z_center) end one value early. That last frame is
// then no frame of the stretch (Stretch::frames_without_record). Conversely, a detector can end a few frames before
// the trigger train finishes (e.g. 220 000 triggers for 219 997 saved frames): the trailing unmatched entries are
// trimmed to the saved frames. Any other count is an error.
void leave_out_frames_without_record(Stretch& s) {
    constexpr std::int64_t kMaxTrailingTriggers = 16;
    const std::int64_t n = s.n_frames;
    const std::int64_t nt = static_cast<std::int64_t>(s.rot_trig.size());
    if (n < 2) return;
    if (nt > n && nt - n <= kMaxTrailingTriggers) {
        const auto check_trailing = [&](const std::vector<double>& v, const char* what) {
            const std::int64_t m = static_cast<std::int64_t>(v.size());
            if (m == 0 || (m >= n && m <= nt)) return;
            throw Error("stretch " + s.entry + ": " + std::to_string(m) + " values of " + what + " are recorded for " + std::to_string(n) + " frames");
        };
        check_trailing(s.rot_delta, "the rotation's arc per exposure");
        check_trailing(s.z_center, "the height per exposure");
        cut_to(s, n);
        return;
    }
    if (nt != n) return;  // not latched per frame
    bool short_by_one = false;
    const auto count = [&](const std::vector<double>& v, const char* what) {
        const std::int64_t m = static_cast<std::int64_t>(v.size());
        if (m == 0 || m == n) return;
        if (m != n - 1) throw Error("stretch " + s.entry + ": " + std::to_string(m) + " values of " + what + " are recorded for " + std::to_string(n) + " frames");
        short_by_one = true;
    };
    count(s.rot_delta, "the rotation's arc per exposure");
    count(s.z_center, "the height per exposure");
    if (!short_by_one) return;
    cut_to(s, n - 1);
    s.frames_without_record = 1;
}

std::pair<int, int> entry_number(const std::string& name) {
    char* end = nullptr;
    const long a = std::strtol(name.c_str(), &end, 10);
    const long b = (end && *end == '.') ? std::strtol(end + 1, nullptr, 10) : 0;
    return {static_cast<int>(a), static_cast<int>(b)};
}

}  // namespace

Record read_record(const std::string& h5_path, bool frame_files) {
    if (nxtomo::is_master(h5_path)) return nxtomo::read_record(h5_path, frame_files);  // a NeXus NXtomo master (GDA)
    h5::Id f = h5::open_file(h5_path);
    Record rec;
    rec.path = h5_path;
    rec.directory = directory_of(h5_path);

    std::vector<std::string> entries = h5::children(f.id, "/");
    std::sort(entries.begin(), entries.end(),
              [](const std::string& a, const std::string& b) { return entry_number(a) < entry_number(b); });
    if (entries.empty()) throw Error(h5_path + ": no entries");
    const std::string head = entries.front();
    if (!h5::exists(f.id, head + "/technique")) throw Error(h5_path + ": entry " + head + " describes no tomo sequence");

    collect(f.id, head + "/technique", "", rec.technique);
    collect(f.id, head + "/instrument", "", rec.instrument, {"positioners", "positioners_start", "positioners_end"});
    rec.start_time = string_if(f.id, head + "/start_time");
    rec.end_time = string_if(f.id, head + "/end_time");
    rec.end_reason = string_if(f.id, head + "/end_reason");
    rec.sample_name = string_if(f.id, head + "/sample/name");
    {
        const std::size_t i = rec.sample_name.find_last_of('_');
        rec.label = i == std::string::npos ? rec.sample_name : rec.sample_name.substr(i + 1);
    }
    const auto first_of = [&](const std::string& key) {
        const auto& v = rec.technique.texts(key);
        if (v.empty()) throw Error(h5_path + ": the record does not name '" + key + "'");
        return v;
    };
    rec.detector = first_of("tomoconfig/detector")[0];
    const auto pair = [&](const std::string& key, std::string out[2]) {
        const auto& v = first_of(key);
        out[0] = v[0];
        out[1] = v.size() > 1 ? v[1] : v[0];
    };
    pair("tomoconfig/rotation", rec.rotation);
    pair("tomoconfig/translation_z", rec.translation_z);
    pair("tomoconfig/translation_y", rec.translation_y);

    for (const std::string& entry : entries) {
        const std::string image = entry + "/instrument/" + rec.detector + "/image";
        // projections still being recorded: their frames so far, from the detector's whole files (recording.hpp)
        std::optional<Recording> live;
        if (!h5::is_dataset(f.id, image)) {
            const std::string type = rec.technique.text("subscans/scan" + std::to_string(rec.stretches.size()) + "/type");
            if (type.rfind("tomo:", 0) == 0 && type != "tomo:dark" && type != "tomo:flat") live = frames_being_recorded(f.id, directory_of(h5_path), entry, rec.detector);
            if (!live) continue;
        }
        Stretch s;
        s.entry = entry;
        s.title = string_if(f.id, entry + "/title");
        s.start_time = string_if(f.id, entry + "/start_time");
        s.end_time = string_if(f.id, entry + "/end_time");
        s.end_reason = string_if(f.id, entry + "/end_reason");
        collect(f.id, entry + "/technique", "", s.technique);
        if (s.technique.has_number("image_key")) {
            s.has_image_key = true;
            s.image_key = static_cast<int>(s.technique.number("image_key"));
        }
        // the role the sequence itself gives the stretch: technique/subscans/scan<k>/type of entry 1.1, in order
        {
            const std::string type = rec.technique.text("subscans/scan" + std::to_string(rec.stretches.size()) + "/type");
            if (type == "tomo:dark") s.role = Role::Dark;
            else if (type == "tomo:flat") s.role = Role::Flat;
            else if (type.rfind("tomo:", 0) == 0) s.role = Role::Projection;
        }
        if (live) {
            s.n_frames = live->frames;
            s.rows = live->rows, s.cols = live->cols;
            for (std::size_t k = 0; k < live->files.size(); ++k) {
                FramePiece p;
                p.file = live->files[k];
                p.dataset = live->dataset;
                p.first = static_cast<std::int64_t>(k) * live->per_file;
                p.count = std::min(live->per_file, s.n_frames - p.first);
                p.present = io::source::is_file(p.file);
                s.pieces.push_back(std::move(p));
            }
        } else {
            frame_pieces(f.id, h5_path, image, s);
        }

        const std::string i = entry + "/instrument/";
        s.timer_raw = int32_if(f.id, i + "timer_raw/data");
        s.epoch_trig = doubles_if(f.id, i + "epoch_trig/data");
        s.timer_trig = doubles_if(f.id, i + "timer_trig/data");
        s.timer_delta = doubles_if(f.id, i + "timer_delta/data");
        s.timer_period = doubles_if(f.id, i + "timer_period/data");
        const std::string& rot = rec.rotation[0];
        s.rot_raw = int32_if(f.id, i + rot + "_raw/data");
        s.rot_trig = doubles_if(f.id, i + rot + "_trig/data");
        s.rot_delta = doubles_if(f.id, i + rot + "_delta/data");
        s.rot_period = doubles_if(f.id, i + rot + "_period/data");
        for (const char* suffix : {"_center", "_cen360"}) {
            if (!h5::is_dataset(f.id, i + rot + suffix + "/data")) continue;
            s.rot_center_name = rot + suffix;
            s.rot_center = h5::read_doubles(f.id, i + rot + suffix + "/data");
            break;
        }
        const std::string& z = rec.translation_z[0];
        s.z_raw = int32_if(f.id, i + z + "_raw/data");
        s.z_trig = doubles_if(f.id, i + z + "_trig/data");
        s.z_center = doubles_if(f.id, i + z + "_center/data");
        s.z_delta = doubles_if(f.id, i + z + "_delta/data");
        s.z_period = doubles_if(f.id, i + z + "_period/data");
        s.epoch = doubles_if(f.id, i + "epoch/value");
        s.elapsed = doubles_if(f.id, i + "elapsed_time/value");

        const std::string stat = i + rec.detector + "_full/";
        s.stat_avg = doubles_if(f.id, stat + "avg");
        s.stat_min = doubles_if(f.id, stat + "min");
        s.stat_max = doubles_if(f.id, stat + "max");
        s.stat_std = doubles_if(f.id, stat + "std");
        s.stat_sum = doubles_if(f.id, stat + "sum");
        if (h5::is_dataset(f.id, stat + "selection/x")) {
            s.stat_x = static_cast<int>(h5::read_double(f.id, stat + "selection/x"));
            s.stat_y = static_cast<int>(h5::read_double(f.id, stat + "selection/y"));
            s.stat_w = static_cast<int>(h5::read_double(f.id, stat + "selection/width"));
            s.stat_h = static_cast<int>(h5::read_double(f.id, stat + "selection/height"));
        }
        s.positioners_start = positioners(f.id, i + "positioners_start");
        s.positioners_end = positioners(f.id, i + "positioners_end");
        collect(f.id, i + "fscan_parameters", "", s.scan_parameters);
        collect(f.id, i + "machine", "", s.machine);

        // the monitors of a projection stretch N.1 are in N.2; darks and flats carry their own
        const auto [major, minor] = entry_number(entry);
        const std::string companion = std::to_string(major) + "." + std::to_string(minor + 1);
        if (h5::exists(f.id, companion)) read_monitor(f.id, companion, s.monitor);
        if (s.monitor.entry.empty()) read_monitor(f.id, entry, s.monitor);

        // (live: the lists have grown past the frames taken. Ended: an entry stopped before its end records the
        // positions of every exposure planned and fewer frames, the first ones, at the first positions (PHerc1482
        // D_TA, ESRF 2026-12-01: 102 000 angles and heights, 101 998 frames, its timers empty); as bliss's scans.)
        cut_to(s, s.n_frames);
        if (!live) leave_out_frames_without_record(s);
        if (frame_files) read_frame_files(rec.detector, s);
        rec.stretches.push_back(std::move(s));
    }
    if (rec.stretches.empty()) throw Error(h5_path + ": no stretch holds frames of detector " + rec.detector);
    return rec;
}

}  // namespace vc_tomography::calibration
