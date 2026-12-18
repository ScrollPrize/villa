#pragma once
#include "io/json.hpp"
#include "io/paths.hpp"
#include "io/source.hpp"
#include "vc_tomography/calibration/record.hpp"
#include "vc_tomography/calibration/scan.hpp"

namespace vc_tomography::io {

template <class Identity = calibration::Scan>
inline bool same_acquisition(const Json& doc, std::size_t k, const std::string& saved, const std::string& master,
                             const Identity* scan = nullptr) {
    const bool same_path = io::source::absolute(saved) == io::source::absolute(master);
    const Json* identities = doc.find("scan_identities");
    if (!same_path && io::basename(saved) != io::basename(master)) return false;
    std::string start, sample;
    if (identities) {
        if (!identities->is(Json::Array) || k >= identities->array.size()) return false;
        const auto& id = identities->array[k];
        const auto* time = id.find("start_time");
        const auto* name = id.find("sample_name");
        if (!time || !name || !time->is(Json::String) || !name->is(Json::String)) return false;
        start = time->string;
        sample = name->string;
    } else {
        if (same_path) return true;
        if (!io::source::is_file(saved)) return false;
        const auto original = calibration::read_record(saved, false);
        start = original.start_time;
        sample = original.sample_name;
    }
    if (!same_path && start.empty()) return false;
    if (scan) return start == scan->start_time && sample == scan->sample_name;
    const auto record = calibration::read_record(master, false);
    return start == record.start_time && sample == record.sample_name;
}

}  // namespace vc_tomography::io
