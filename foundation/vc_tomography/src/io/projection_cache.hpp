#pragma once
#include <functional>
#include <map>

#include "io/source.hpp"
#include "vc_tomography/projection_cache.hpp"

namespace vc_tomography::io::source {

struct Entry {
    bool dir = false;
    std::int64_t size = 0;
    std::string change;
    bool strong_etag = false;
    std::int64_t mirror = 0; // references a verified, read-only local file
    std::string path{}, stamp{};
};
using Folder = std::map<std::string, Entry>;

struct CacheAccess {
    static std::shared_ptr<Folder> listing(ProjectionCache&, const std::string& location);
    static void remember(ProjectionCache&, const std::string& location, const Folder&);
    static std::string mirror_url(ProjectionCache&, const std::string& path);
    // One sorted, non-overlapping batch for the same object. Fetch receives just the gaps.
    static void read(ProjectionCache&, const std::string& location, const Entry&, const std::vector<Range>& ranges,
                     const std::function<void(const std::vector<Range>&)>& fetch);
};

}  // namespace vc_tomography::io::source
