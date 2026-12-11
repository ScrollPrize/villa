// The few types the reader's interfaces share, without the reader itself.
#pragma once

#include "vc_reader/exception_type.hpp"
#include "element_type.hpp"

#include <cstdint>
#include <stdexcept>
#include <algorithm>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vcr {

using Index = std::vector<std::int64_t>;

inline std::string chunkKey(const Index& index, const std::string& separator)
{
    std::string key;
    for (std::size_t axis = 0; axis < index.size(); ++axis) {
        if (axis) key += separator;
        key += std::to_string(index[axis]);
    }
    return key;
}

// How requests authenticate.
// A key below a remote location: slashes between them collapse, and a query (a signed
// URL's token) stays at the end, its bytes untouched. Anything without a scheme is a
// path, where ? and # are plain characters.
inline std::string joinLocation(const std::string& location, const std::string& key)
{
    const auto query = location.find("://") == std::string::npos ? std::string::npos : location.find_first_of("?#");
    auto end = query == std::string::npos ? location.size() : query;
    while (end > 0 && location[end - 1] == '/')
        --end;
    const auto start = std::min(key.find_first_not_of('/'), key.size());
    return location.substr(0, end) + "/" + key.substr(start) + (query == std::string::npos ? "" : location.substr(query));
}

#ifdef _WIN32
inline constexpr bool onWindows = true;
#else
inline constexpr bool onWindows = false;
#endif

// Whether `location` is a local path on Windows, where a backslash separates like a slash
// and a drive's root keeps its slash ("C:" is that drive's current folder). In a URL, and in
// a path on other systems, a backslash is part of a name.
inline bool isWindowsPath(std::string_view location, bool windows = onWindows)
{
    return windows && location.find("://") == std::string_view::npos;
}

// `text` without its trailing slashes; with keepRoot (for a location) its root stays: a lone
// "/", or a Windows drive's "C:/".
inline std::string withoutTrailingSlashes(std::string text, bool keepRoot = false, bool windows = onWindows)
{
    if (keepRoot && isWindowsPath(text, windows)) {
        while (text.size() > 1 && (text.back() == '/' || text.back() == '\\') && text[text.size() - 2] != ':')
            text.pop_back();
        return text;
    }
    while (text.size() > (keepRoot ? 1u : 0u) && text.back() == '/')
        text.pop_back();
    return text;
}

// `location` (without trailing slashes) cut at its last slash: what is above it, and its name.
inline std::optional<std::pair<std::string, std::string>> splitLocation(const std::string& location, bool windows = onWindows)
{
    const bool windowsPath = isWindowsPath(location, windows);
    const auto slash = location.find_last_of(windowsPath ? "/\\" : "/");
    if (slash == std::string::npos)
        return std::nullopt;
    const bool driveRoot = windowsPath && slash > 0 && location[slash - 1] == ':';
    return std::pair{location.substr(0, driveRoot ? slash + 1 : slash), location.substr(slash + 1)};
}

// Whether `name` is how a pyramid level is named: digits only.
inline bool isLevelName(std::string_view name)
{
    return !name.empty() && name.find_first_not_of("0123456789") == std::string_view::npos;
}

// When `location` (without trailing slashes) is a pyramid level, a digits-only
// path under its group: the group and the level's key.
inline std::optional<std::pair<std::string, std::string>> levelOf(const std::string& location, bool windows = onWindows)
{
    auto split = splitLocation(location, windows);
    if (!split || split->first.empty() || !isLevelName(split->second))
        return std::nullopt;
    return split;
}

// The location above `location`: its last path segment removed, trailing slashes ignored, a
// query or fragment kept as joinLocation keeps it. A location with nothing above it (a bare
// host, a path without a slash) comes back unchanged.
inline std::string parentLocation(const std::string& location, bool windows = onWindows)
{
    const bool url = location.find("://") != std::string::npos;
    const auto query = url ? location.find_first_of("?#") : std::string::npos;
    std::string path = location.substr(0, query);
    const std::string suffix = query == std::string::npos ? std::string() : location.substr(query);
    path = withoutTrailingSlashes(std::move(path), true, windows);
    const auto authority = url ? path.find("://") + 3 : 0;
    const auto split = splitLocation(path, windows);
    if (!split || split->first.size() < authority)
        return path + suffix;
    return split->first + suffix;
}

// The key of `location` in `group`, a location above it (parentLocation): the names between
// them, joined by "/". nullopt: `location` is not below `group`.
inline std::optional<std::string> keyBelow(const std::string& location, const std::string& group, bool windows = onWindows)
{
    const bool windowsPath = isWindowsPath(location, windows);
    const std::string_view slashes = windowsPath ? "/\\" : "/";
    if (!location.starts_with(group))
        return std::nullopt;
    auto key = location.substr(group.size());
    const auto name = key.find_first_not_of(slashes);
    const bool root = !group.empty() && slashes.find(group.back()) != slashes.npos;  // "C:/" ends in its slash
    if (name == std::string::npos || (name == 0 && !root))
        return std::nullopt;
    key.erase(0, name);
    if (windowsPath)
        std::replace(key.begin(), key.end(), '\\', '/');
    return key;
}

struct Auth {
    std::string kind;  // "" (anonymous), "basic" or "s3"
    std::string user;  // basic: user name; s3: access key id
    std::string secret;  // basic: password; s3: secret access key
    std::string token;   // s3: session token (may be empty)
    std::string region;  // s3: the bucket's region
};

// 401/403: the request was not allowed (missing, wrong or expired credentials).
struct VCR_EXCEPTION_TYPE HttpDenied : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// A chunk an offline read needs is in none of the disk layers.
struct VCR_EXCEPTION_TYPE CacheMiss : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// A read stopped because its cancel flag was set: chunks not started by then were not read.
struct VCR_EXCEPTION_TYPE Cancelled : std::runtime_error {
    using std::runtime_error::runtime_error;
};

}  // namespace vcr
