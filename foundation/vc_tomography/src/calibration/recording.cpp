#include "calibration/recording.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <set>

#include "io/h5.hpp"
#include "io/paths.hpp"
#include "io/source.hpp"

namespace vc_tomography::calibration {

namespace {

using io::basename;
using io::dirname;
using io::join;

// "5.1" -> 5; -1 when the name does not start with a number
long entry_major(const std::string& entry) {
    char* end = nullptr;
    const long a = std::strtol(entry.c_str(), &end, 10);
    return end == entry.c_str() ? -1 : a;
}

std::string scan_folder(long number) {
    char name[32];
    std::snprintf(name, sizeof name, "scan%04ld", number);
    return name;
}

}  // namespace

bool being_recorded(hid_t master, const std::string& entry) {
    return h5::exists(master, entry + "/start_time") && !h5::exists(master, entry + "/end_time");
}

std::optional<Recording> frames_being_recorded(hid_t master, const std::string& master_dir, const std::string& entry, const std::string& detector) {
    if (!being_recorded(master, entry) || entry_major(entry) < 0) return std::nullopt;
    // (the entry of the monitors beside it, N.2, has started too and holds no detector)
    if (!h5::is_group(master, entry + "/instrument/" + detector)) return std::nullopt;

    // the shortest of the entry's latched lists; a list of gate edges (*_raw) holds 2 n + 1 values for n frames
    std::int64_t described = std::numeric_limits<std::int64_t>::max();
    const std::string measured = entry + "/measurement";
    if (!h5::is_group(master, measured)) return std::nullopt;
    for (const std::string& name : h5::children(master, measured)) {
        const std::string path = measured + "/" + name;
        if (!h5::is_dataset(master, path)) continue;  // (the link to the frames leads nowhere yet)
        const h5::Shape sh = h5::shape(master, path);
        if (sh.dims.size() != 1) continue;
        const std::int64_t m = static_cast<std::int64_t>(sh.dims[0]);
        const bool edges = name.size() > 4 && name.compare(name.size() - 4, 4, "_raw") == 0;
        described = std::min(described, edges ? (m - 1) / 2 : m);
    }
    if (described == std::numeric_limits<std::int64_t>::max() || described <= 0) return std::nullopt;

    // how the detector's files are named and filled, from an entry whose frames are mapped
    Recording r;
    std::string prefix;
    for (const std::string& other : h5::children(master, "/")) {
        const std::string image = other + "/instrument/" + detector + "/image";
        if (!h5::is_dataset(master, image)) continue;
        const h5::FrameDataset fd = h5::frame_dataset(master, image);
        if (!fd.is_virtual || fd.pieces.empty()) continue;
        const h5::VirtualPiece& first = fd.pieces.front();
        const std::string file = basename(first.file_name);
        // <prefix>NNNN.h5 in scanNNNN of the entry's own number
        if (file.size() < 8 || file.compare(file.size() - 3, 3, ".h5") != 0 || basename(dirname(first.file_name)) != scan_folder(entry_major(other))) continue;
        for (const h5::VirtualPiece& p : fd.pieces) r.per_file = std::max(r.per_file, p.count);
        if (!prefix.empty()) continue;
        prefix = file.substr(0, file.size() - 7);
        r.dataset = first.dataset.empty() || first.dataset[0] == '/' ? first.dataset : "/" + first.dataset;
        r.rows = fd.rows, r.cols = fd.cols;
        r.dtype = h5::dtype_name(master, image);
    }
    if (prefix.empty() || r.per_file <= 0) return std::nullopt;

    const std::string folder = join(master_dir, scan_folder(entry_major(entry)));
    const std::vector<std::string> listed = io::source::list(folder);
    const std::set<std::string> names(listed.begin(), listed.end());
    for (std::int64_t i = 0;; ++i) {
        char number[32];
        std::snprintf(number, sizeof number, "%04lld", static_cast<long long>(i));
        const std::string name = prefix + number + ".h5";
        if (!names.count(name)) break;
        r.files.push_back(join(folder, name));
    }
    if (!r.files.empty()) r.files.pop_back();  // the last may be the one being written
    r.frames = std::min(described, static_cast<std::int64_t>(r.files.size()) * r.per_file);
    r.files.resize(static_cast<std::size_t>((r.frames + r.per_file - 1) / r.per_file));
    if (r.frames <= 0) return std::nullopt;
    return r;
}

}  // namespace vc_tomography::calibration
