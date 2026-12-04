// Finding the on-disk chunk cache of a remote array and choosing the one
// fetched chunks are appended to.
//
// A cache lies at the array's own place under its cache directory:
// <root>/<scheme>/<host or bucket>/<path>/ is a zarr v2 array of the decoded
// chunks, uncompressed or losslessly Delta3D-encoded (also what vesuvius'
// RemoteChunkedArray writes). A missing chunk is marked <key>.missing.
#include "vc_reader/catalog.hpp"
#include "vc_reader/zarr.hpp"
#include "vc_reader/array.hpp"
#include "vc_reader/native/utf8_path.hpp"
#include "files.hpp"
#include "../chunk_io.hpp"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <sstream>
#include <thread>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace vcr::zarr {
namespace {
constexpr const char* kDelta3d = "vc-delta3d";
constexpr const char* kVc3d = "vc3d";

std::optional<Json> readJson(const fs::path& path)
{
    std::ifstream in(path);
    if (!in)
        return std::nullopt;
    try {
        return Json::parse(in);
    } catch (const Json::exception&) {
        return std::nullopt;
    }
}

std::optional<std::string> readText(const fs::path& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in)
        return std::nullopt;
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

// JSON equality that treats NaN fill values as equal.
bool metadataEqual(const Json& a, const Json& b)
{
    if (a.is_object() && b.is_object()) {
        if (a.size() != b.size())
            return false;
        for (const auto& [key, value] : a.items())
            if (!b.contains(key) || !metadataEqual(value, b.at(key)))
                return false;
        return true;
    }
    if (a.is_array() && b.is_array()) {
        if (a.size() != b.size())
            return false;
        for (std::size_t i = 0; i < a.size(); ++i)
            if (!metadataEqual(a[i], b[i]))
                return false;
        return true;
    }
    if (a.is_number_float() && b.is_number_float() && std::isnan(a.get<double>()) && std::isnan(b.get<double>()))
        return true;
    return a == b;
}

bool losslessCodec(const Json& config)
{
    if (!config.is_object() || config.value("id", std::string()) != kDelta3d)
        return true;
    const auto quant = config.value("quant", Json(1));
    return !quant.is_number() || quant.get<double>() <= 1;
}

bool readableCache(const Json& stored)
{
    try {
        parseArrayMeta(stored).codec();
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

// Whether a cache's .zarray describes the same array as the source (and, unless
// ignoreCodec, stores it with the same compressor, filters and order).
bool sameArray(const Json& stored, const ArrayMeta& source, bool ignoreCodec)
{
    ArrayMeta s;
    try {
        s = parseArrayMeta(stored);
    } catch (const std::exception&) {
        return false;
    }
    const auto nativeFill = [](const ArrayMeta& m) {
        auto f = m.fill;
        if (m.type.swap)
            std::reverse(f.begin(), f.end());
        return f;
    };
    bool sameFill;
    if (source.type.kind == 'f') {
        const double a = s.type.load(s.fill.data()), b = source.type.load(source.fill.data());
        sameFill = a == b || (std::isnan(a) && std::isnan(b));
    } else {
        sameFill = nativeFill(s) == nativeFill(source);
    }
    const bool same = s.type.kind == source.type.kind && s.type.itemsize == source.type.itemsize &&
                      s.shape == source.shape && s.chunks == source.chunks && s.separator == source.separator && sameFill;
    if (!same || ignoreCodec)
        return same;
    const auto noFilters = [](const Json& f) { return f.is_null() || f.empty(); };
    return stored.value("compressor", Json()) == source.compressor &&
           (noFilters(stored.value("filters", Json())) ? noFilters(source.filters)
                                                       : stored.value("filters", Json()) == source.filters) &&
           s.order == source.order;
}

std::uint64_t fnv1a64(const std::string& text)
{
    std::uint64_t h = 14695981039346656037ull;
    for (const unsigned char b : text)
        h = (h ^ b) * 1099511628211ull;
    return h;
}

std::vector<std::string> urlSpellings(const std::string& url)
{
    std::vector<std::string> out;
    auto add = [&](std::string u) {
        while (!u.empty() && u.back() == '/')
            u.pop_back();
        if (!u.empty() && std::find(out.begin(), out.end(), u) == out.end())
            out.push_back(u);
    };
    add(url);
    if (url.starts_with("http") || url.starts_with("s3"))
        add(catalog::resolveOpenDataUrl(url));
    if (auto s3 = catalog::openDataS3Url(url))
        add(*s3);
    add(httpUrl(url));
    return out;
}

// The disk policy a cache's metadata writes obey (writeCacheMetadata).
struct CachePolicy {
    std::vector<std::string> cacheDirs;
    std::optional<std::int64_t> maxBytes, minFreeBytes;
    bool write(const fs::path& path, const std::string& data) const
    {
        return detail::writeCacheMetadata(path, data, cacheDirs, maxBytes, minFreeBytes);
    }
};

std::optional<CacheLayer> decodedLayer(const fs::path& root, const ArrayMeta& source, const std::string& url,
                                       bool create, const CachePolicy& policy, bool compress = false, bool allowLossy = false)
{
    auto stored = readJson(root / ".zarray");
    if (!stored) {
        if (!create)
            return std::nullopt;
        if (compress && (source.shape.size() != 3 || source.type.kind != 'u' ||
                         (source.type.itemsize != 1 && source.type.itemsize != 2)))
            throw std::invalid_argument("compress_cache needs 3-D uint8 or uint16 chunks");
        stored = compress ? source.delta3dZarray() : source.decodedZarray();
        const Json record{{"vc_reader", {{"source_url", url}, {"source_zarray", source.raw}}}};
        // No layer without its documents: under the free-space floor nothing is cached here.
        if (!policy.write(root / ".zattrs", record.dump(1)) || !policy.write(root / ".zarray", stored->dump(1)))
            return std::nullopt;
        CacheLayer layer;
        layer.kind = "decoded";
        layer.root = utf8String(root);
        layer.stored = parseArrayMeta(*stored);
        return layer;
    }
    // Any cache of this array that vc_reader can decode serves, whichever tool wrote it;
    // our own record also says which source the chunks came from.
    bool ok = sameArray(*stored, source, true) && readableCache(*stored);
    if (const auto attrs = readJson(root / ".zattrs"); ok && attrs && attrs->contains("vc_reader"))
        ok = metadataEqual(attrs->at("vc_reader").value("source_zarray", Json()), source.raw);
    if (ok && !allowLossy && !losslessCodec(stored->value("compressor", Json())))
        return std::nullopt;
    if (!ok)
        throw std::invalid_argument("disk cache " + utf8String(root) + " holds a different array than " + url +
                                 " (the remote .zarray changed?); delete that cache directory to refill it");
    CacheLayer layer;
    layer.kind = "decoded";
    layer.root = utf8String(root);
    layer.stored = parseArrayMeta(*stored);
    layer.allowLossy = allowLossy;
    return layer;
}

}  // namespace

std::string vc3dVolumeId(std::string url)
{
    while (!url.empty() && url.back() == '/')
        url.pop_back();
    auto name = url.substr(url.rfind('/') + 1);
    if (name.empty())
        name = "remote";
    char hex[17];
    std::snprintf(hex, sizeof hex, "%016llx", static_cast<unsigned long long>(fnv1a64(url)));
    return name + "-" + hex;
}

namespace {

std::optional<fs::path> homeDirectory()
{
#ifdef _WIN32
    if (const wchar_t* profile = _wgetenv(L"USERPROFILE"); profile && *profile)
        return fs::path(profile);
    const wchar_t* drive = _wgetenv(L"HOMEDRIVE");
    const wchar_t* homePath = _wgetenv(L"HOMEPATH");
    if (drive && *drive && homePath && *homePath)
        return fs::path(std::wstring(drive) + homePath);
#endif
    if (const char* home = std::getenv("HOME"); home && *home)
        return utf8Path(home);
    return std::nullopt;
}

std::optional<fs::path> configDirectory()
{
#ifdef _WIN32
    if (const wchar_t* configured = _wgetenv(L"VC3D_CONFIG_DIR"); configured && *configured)
        return fs::path(configured);
#else
    if (const char* configured = std::getenv("VC3D_CONFIG_DIR"); configured && *configured)
        return utf8Path(configured);
#endif
    const auto home = homeDirectory();
    return home ? std::optional<fs::path>(*home / ".VC3D") : std::nullopt;
}

std::string trimmed(const std::string& value)
{
    const auto first = value.find_first_not_of(" \t\r\n");
    return first == std::string::npos ? std::string() : value.substr(first, value.find_last_not_of(" \t\r\n") - first + 1);
}

// A value as QSettings writes it: optionally quoted, with backslash escapes.
std::string decodedIniValue(std::string value)
{
    value = trimmed(value);
    if (value.size() >= 2 && value.front() == '"' && value.back() == '"')
        value = value.substr(1, value.size() - 2);
    std::string decoded;
    for (std::size_t i = 0; i < value.size(); ++i) {
        if (value[i] != '\\' || i + 1 == value.size()) {
            decoded.push_back(value[i]);
            continue;
        }
        const char escaped = value[++i];
        if (escaped == '\\' || escaped == '"')
            decoded.push_back(escaped);
        else if (escaped == 'n')
            decoded.push_back('\n');
        else if (escaped == 'r')
            decoded.push_back('\r');
        else if (escaped == 't')
            decoded.push_back('\t');
        else {
            decoded.push_back('\\');
            decoded.push_back(escaped);
        }
    }
    return decoded;
}

std::optional<fs::path> iniCacheRoot(const fs::path& configDir, const std::optional<fs::path>& home)
{
    std::ifstream ini(configDir / "VC3D.ini");
    std::string line;
    bool viewer = false;
    while (std::getline(ini, line)) {
        line = trimmed(line);
        if (line.empty() || line.front() == ';' || line.front() == '#')
            continue;
        if (line.front() == '[' && line.back() == ']') {
            viewer = line == "[viewer]";
            continue;
        }
        const auto eq = line.find('=');
        if (!viewer || eq == std::string::npos || trimmed(line.substr(0, eq)) != "remote_cache_dir")
            continue;
        const auto value = decodedIniValue(line.substr(eq + 1));
        if (value.empty())
            return std::nullopt;
        return value.starts_with("~/") && home ? *home / utf8Path(value.substr(2)) : utf8Path(value);
    }
    return std::nullopt;
}

// cache.json's root, which counts whether or not it exists yet; throws when malformed.
std::optional<fs::path> configuredCacheRoot(const fs::path& configDir)
{
    const auto config = readJson(configDir / "cache.json");
    if (!config)
        return std::nullopt;
    if (!config->is_object() || config->value("version", 0) != 1)
        throw std::invalid_argument("unsupported VC3D cache configuration version in " + utf8String(configDir / "cache.json"));
    const auto root = utf8Path(config->at("root").get<std::string>());
    if (root.empty() || !root.is_absolute())
        throw std::invalid_argument("VC3D global cache root must be absolute: " + utf8String(configDir / "cache.json"));
    return root.lexically_normal();
}

// The roots after cache.json, in order.
std::vector<fs::path> cacheRootCandidates(const std::optional<fs::path>& configDir)
{
    const auto home = homeDirectory();
    std::vector<fs::path> candidates;
    if (configDir)
        if (auto root = iniCacheRoot(*configDir, home))
            candidates.push_back(std::move(*root));
    for (const char* base : {"/volpkgs", "/ephemeral"}) {
        std::error_code ec;
        if (fs::is_directory(base, ec)) {
            candidates.push_back(fs::path(base) / "remote_cache");
            break;
        }
    }
    if (home)
        candidates.push_back(*home / ".VC3D" / "remote_cache");
    return candidates;
}

}  // namespace

fs::path vc3dConfigDirectory()
{
    auto directory = configDirectory();
    if (!directory)
        throw std::runtime_error("cannot resolve the VC3D configuration directory: no home directory");
    return std::move(*directory);
}

std::optional<fs::path> vc3dCacheRoot()
{
    const auto configDir = configDirectory();
    if (configDir)
        if (auto root = configuredCacheRoot(*configDir))
            return root;
    for (const auto& candidate : cacheRootCandidates(configDir)) {
        std::error_code ec;
        if (fs::is_directory(candidate, ec))
            return candidate;
    }
    return std::nullopt;
}

fs::path selectedVc3dCacheRoot()
{
    const auto configDir = configDirectory();
    if (configDir)
        if (auto root = configuredCacheRoot(*configDir))
            return std::move(*root);
    const auto candidates = cacheRootCandidates(configDir);
    if (candidates.empty())
        throw std::runtime_error("cannot resolve the VC3D cache root: no home directory");
    return candidates.front();
}

fs::path decodedCachePath(const fs::path& cacheDir, const std::string& input)
{
    auto url = input;
    // Caches made through other https:// spellings keep their folders.
    if (auto s3 = catalog::openDataS3Url(input); s3 && catalog::resolveOpenDataUrl(*s3) == catalog::resolveOpenDataUrl(input))
        url = std::move(*s3);
    while (!url.empty() && url.back() == '/')
        url.pop_back();
    const auto scheme = url.find("://");
    if (scheme == std::string::npos)
        throw std::invalid_argument("not a URL: '" + url + "'");
    auto rest = url.substr(scheme + 3);
    const auto query = rest.find_first_of("?#");
    if (query != std::string::npos)
        rest.erase(query);
    const auto slash = rest.find('/');
    auto out = cacheDir / url.substr(0, scheme) / utf8Path(rest.substr(0, slash));
    if (slash != std::string::npos)
        out /= utf8Path(rest.substr(slash + 1));
    return out;
}


bool detail::writeCacheMetadata(const fs::path& path, const std::string& data, const std::vector<std::string>& cacheDirs,
                                std::optional<std::int64_t> maxBytes, std::optional<std::int64_t> minFreeBytes)
{
    const auto under = [](const fs::path& file, const fs::path& dir) {
        std::error_code ec;
        const auto rel = fs::weakly_canonical(file, ec).lexically_relative(fs::weakly_canonical(dir, ec));
        return !rel.empty() && rel != "." && *rel.begin() != "..";
    };
    std::optional<fs::path> root;
    for (const auto& candidate : cacheRoots(cacheDirs))
        if (under(path, candidate)) {
            root = candidate;
            break;
        }
    if (!root) {
        atomicWrite(path, data);
        return true;
    }
    auto budget = diskBudget(utf8String(*root), maxBytes);
    if (minFreeBytes)
        budget->set_min_free_bytes(*minFreeBytes);
    return budget->write_metadata(utf8String(fs::weakly_canonical(path)), reinterpret_cast<const std::uint8_t*>(data.data()), data.size());
}

void atomicWrite(const fs::path& path, const std::string& data, Durability durability)
{
    atomicWrite(path, data.data(), data.size(), durability);
}

void atomicWrite(const fs::path& path, const void* data, std::size_t size, Durability durability)
{
    AtomicFile file(utf8String(path));  // its destructor removes the temporary of a failed write
    file.write(static_cast<const std::uint8_t*>(data), size);
    file.publish(durability == Durability::Fsync);
}

void detail::atomicWriteFile(const fs::path& path, const std::function<void(std::ostream&)>& write)
{
    std::ostringstream out;
    write(out);
    if (!out)
        throw std::runtime_error("cannot write " + utf8String(path));
    const auto data = out.str();
    atomicWrite(path, data.data(), data.size());
}

LayerSpec CacheLayer::spec() const
{
    return LayerSpec{kind, root, stored.codec(), allowLossy};
}

std::vector<fs::path> cacheRoots(const std::vector<std::string>& cacheDirs)
{
    std::vector<fs::path> roots;
    for (const auto& d : cacheDirs) {
        if (d == kVc3d) {
            if (auto r = vc3dCacheRoot())
                roots.push_back(*r);
        } else {
            const char* home = std::getenv("HOME");
            roots.push_back(d.starts_with("~/") && home ? fs::path(home) / utf8Path(d.substr(2)) : utf8Path(d));
        }
    }
    return roots;
}

std::optional<Json> cachedSourceZarray(const std::vector<std::string>& cacheDirs, const std::string& url)
{
    std::optional<Json> fallback;
    for (const auto& root : cacheRoots(cacheDirs)) {
        const auto droot = decodedCachePath(root, url);
        const auto attrs = readJson(droot / ".zattrs");
        if (attrs && attrs->contains("vc_reader")) {
            const auto source = attrs->at("vc_reader").value("source_zarray", Json());
            if (!source.is_null() && !source.empty())
                return std::optional<Json>{source};
        }
        if (auto stored = readJson(droot / ".zarray"); stored && !fallback)
            fallback = stored;
    }
    return fallback;
}

std::vector<fs::path> cachedNodeDirs(const std::vector<std::string>& cacheDirs, const std::string& url)
{
    std::vector<fs::path> out;
    for (const auto& root : cacheRoots(cacheDirs)) {
        std::error_code ec;
        if (const auto d = decodedCachePath(root, url); fs::is_directory(d, ec))
            out.push_back(d);
    }
    return out;
}

Layers openLayers(const std::vector<std::string>& cacheDirs, const std::string& url, const ArrayMeta& source,
                  const LayerOptions& options)
{
    std::vector<fs::path> roots;
    for (const auto& r : cacheRoots(cacheDirs)) {
        std::error_code ec;
        const auto canonical = fs::weakly_canonical(r, ec);
        roots.push_back(ec ? r : canonical);
    }
    Layers out;
    const CachePolicy policy{cacheDirs, options.maxBytes, options.minFreeBytes};
    for (const auto& root : roots) {
        if (auto layer = decodedLayer(decodedCachePath(root, url), source, url, false, policy, false, options.allowLossy))
            out.layers.push_back(std::move(*layer));
    }
    if (!options.writable)
        return out;
    std::optional<fs::path> configured;
    for (const auto& root : roots) {
        std::error_code ec;
        if (fs::is_regular_file(root / ".vc_reader_cache.sqlite3", ec)) {
            configured = root;
            break;
        }
    }
    if (options.maxBytes || configured) {
        std::optional<fs::path> root = configured;
        if (options.maxBytes) {
            root.reset();
            for (const auto& d : cacheDirs)
                if (d != kVc3d) {
                    std::error_code ec;
                    const auto r = cacheRoots({d}).front();
                    const auto canonical = fs::weakly_canonical(r, ec);
                    root = ec ? r : canonical;
                    break;
                }
            if (!root)
                throw std::invalid_argument("cache_max_bytes needs an explicit decoded cache directory (not only 'vc3d')");
        }
        const auto target = utf8String(decodedCachePath(*root, url));
        auto writer = std::find_if(out.layers.begin(), out.layers.end(),
                                   [&](const CacheLayer& l) { return l.kind == "decoded" && l.root == target; });
        if (writer == out.layers.end()) {
            auto layer = decodedLayer(utf8Path(target), source, url, true, policy, options.compress, options.allowLossy);
            if (!layer) {
                std::error_code ec;
                if (fs::is_regular_file(utf8Path(target) / ".zarray", ec))
                    throw std::invalid_argument("bounded cache " + target + " is lossy; use a different cache directory");
                return out;  // the disk policy refused the layer's documents: nothing is cached here
            }
            out.layers.push_back(std::move(*layer));
            writer = std::prev(out.layers.end());
        }
        writer->budgetRoot = utf8String(*root);
        out.writer = int(writer - out.layers.begin());
        return out;
    }
    if (!out.layers.empty()) {
        out.writer = 0;
        return out;
    }
    if (roots.empty())
        return out;
    if (auto layer = decodedLayer(decodedCachePath(roots.front(), url), source, url, true, policy, options.compress)) {
        out.layers.push_back(std::move(*layer));
        out.writer = 0;
    }
    return out;
}

}  // namespace vcr::zarr
