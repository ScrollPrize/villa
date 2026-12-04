// The metadata documents of remote Zarr nodes (.zarray, zarr.json, .zgroup,
// .zattrs, .zmetadata), read like chunks are: this process's memory, then the
// disk caches, then the store. See files.hpp.
#include "vc_reader/zarr.hpp"
#include "vc_reader/native/utf8_path.hpp"
#include "files.hpp"

#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <vector>

namespace fs = std::filesystem;

namespace vcr::zarr::detail {
namespace {

std::string stripSlashes(std::string text);

// Beside a document's file name, as beside a chunk's key: the store has none.
constexpr const char* kMissing = ".missing";

// What this process has read, by the node's place in the cache (so an S3
// location and its HTTPS alias share an entry) and the document's name. A
// forget bumps the epoch, so a read that started before it keeps nothing.
struct Remembered {
    std::optional<std::string> text;  // nullopt: the store has no such document
    std::set<std::string> roots;      // the cache directories that hold it too
};
std::mutex knownMutex;
std::map<std::string, Remembered> known;
std::uint64_t knownEpoch = 0;

std::string stripSlashes(std::string text)
{
    while (!text.empty() && text.back() == '/')
        text.pop_back();
    return text;
}

std::optional<std::string> readFile(const fs::path& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in)
        return std::nullopt;
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

// One HTTP client for every anonymous metadata request of the process: its
// connections and its certificate store are set up once. Credentials belong
// to their Access, so a signed request takes a client of its own.
const MetadataReader& anonymousReader()
{
    static const MetadataReader reader = metadataReader(Access{});
    return reader;
}

// The store's answer: the document, or nullopt when the store says it has
// none (404). Anything else - no connection, a server error, no permission -
// throws and is never taken for an answer.
std::optional<std::string> fromStore(const std::string& location, const std::string& name,
                                     const OpenOptions& options)
{
    if (options.metadata)
        return options.metadata(location, name);
    const auto& access = options.access;
    if (access.kind == Access::Kind::Anonymous && access.endpoint.empty())
        return anonymousReader()(location, name);
    return metadataReader(access)(location, name);
}

// What is known of one document: its text, that the store has none, or nothing.
struct Known {
    enum class State { Unknown, Missing, Present } state = State::Unknown;
    std::string text;
};

std::optional<std::string> localDocument(const std::string& location, const std::string& name)
{
    const auto path = utf8Path(location) / utf8Path(name);
    std::error_code ec;
    if (fs::status(path, ec).type() == fs::file_type::not_found)
        return std::nullopt;
    auto text = readFile(path);
    if (!text)
        throw fs::filesystem_error("cannot read", path, std::error_code(errno, std::generic_category()));
    return text;
}

// A group's .zgroup or .zattrs as a cache written before source documents were
// kept holds it: in the node's own folder. An array's folder is a cache array
// of its own, whose documents are not the source's.
std::optional<std::string> mirroredGroupDocument(const fs::path& folder, const std::string& name)
{
    std::error_code ec;
    if ((name != ".zgroup" && name != ".zattrs") || fs::exists(folder / ".zarray", ec))
        return std::nullopt;
    return readFile(folder / utf8Path(name));
}

// One document of a remote node from this process, then the disk caches, then
// (with `store`) the store, whose answer - the text, or that it has none - is
// kept in both.
Known remoteDocument(const std::string& location, const std::string& name, const OpenOptions& options, bool store,
                     bool refresh = false)
{
    const auto ask = [&]() {
        Known out;
        if (auto text = fromStore(location, name, options)) {
            out.state = Known::State::Present;
            out.text = std::move(*text);
        } else {
            out.state = Known::State::Missing;
        }
        return out;
    };
    const auto node = sourceDocumentNode(location, options.access);
    if (!node)
        return store ? ask() : Known{};
    const auto key = *node + "\n" + name;
    const auto roots = cacheRoots(options.cacheDirs);
    // Whether one of the cache directories given holds it.
    const auto held = [&](const std::set<std::string>& holding) {
        for (const auto& root : roots)
            if (holding.contains(utf8String(root)))
                return true;
        return false;
    };
    const auto onDiskIn = [&]() -> std::optional<std::pair<fs::path, Known>> {
        for (const auto& root : roots) {
            const auto file = sourceDocumentFile(root, *node, name);
            std::error_code ec;
            if (auto text = readFile(file))
                return std::pair{root, Known{Known::State::Present, std::move(*text)}};
            if (fs::exists(fs::path(file).concat(kMissing), ec))
                return std::pair{root, Known{Known::State::Missing, {}}};
            if (auto mirrored = mirroredGroupDocument(root / utf8Path(*node), name))
                return std::pair{root, Known{Known::State::Present, std::move(*mirrored)}};
        }
        return std::nullopt;
    };
    // Kept on disk in the first cache directory that takes it; which one did.
    const auto keep = [&](const Known& what) -> std::optional<fs::path> {
        if (!options.cacheWrites)
            return std::nullopt;
        for (const auto& root : roots)
            try {
                const auto file = sourceDocumentFile(root, *node, name);
                if (writeCacheMetadata(what.state == Known::State::Present ? file : fs::path(file).concat(kMissing),
                                       what.text, options.cacheDirs, options.cacheMaxBytes,
                                       options.cacheMinFreeBytes))
                    return root;
            } catch (const std::exception&) {
                // Read-only: try the next; this process still remembers it.
            }
        return std::nullopt;
    };
    if (refresh) {
        // The store as published now replaces what was kept. A failed request
        // changes nothing: what is kept answers, when there is any.
        std::optional<Known> fresh;
        try {
            fresh = ask();
        } catch (const std::exception&) {
            auto kept = remoteDocument(location, name, options, false);
            if (kept.state == Known::State::Unknown)
                throw;
            return kept;
        }
        const bool present = fresh->state == Known::State::Present;
        std::optional<fs::path> wrote;
        if (options.cacheWrites)
            for (const auto& root : roots)
                try {
                    const auto file = sourceDocumentFile(root, *node, name);
                    const auto marker = fs::path(file).concat(kMissing);
                    std::error_code ec;
                    fs::remove(present ? marker : file, ec);
                    if (writeCacheMetadata(present ? file : marker, fresh->text, options.cacheDirs,
                                           options.cacheMaxBytes, options.cacheMinFreeBytes)) {
                        wrote = root;
                        break;
                    }
                } catch (const std::exception&) {
                }
        std::lock_guard lock(knownMutex);
        auto& entry = known[key];
        entry.text = present ? std::optional<std::string>(fresh->text) : std::nullopt;
        entry.roots.clear();
        if (wrote)
            entry.roots.insert(utf8String(*wrote));
        return *fresh;
    }
    std::uint64_t epoch = 0;
    {
        std::unique_lock lock(knownMutex);
        if (const auto it = known.find(key); it != known.end()) {
            Known out = it->second.text ? Known{Known::State::Present, *it->second.text}
                                        : Known{Known::State::Missing, {}};
            // Read while none of these cache directories held it (another one
            // was given, or none, or its disk was full): it is offered here.
            if (!roots.empty() && !held(it->second.roots)) {
                const auto readEpoch = knownEpoch;
                lock.unlock();
                std::optional<fs::path> root;
                if (const auto found = onDiskIn())
                    root = found->first;
                else
                    root = keep(out);
                lock.lock();
                if (root && readEpoch == knownEpoch)
                    if (const auto again = known.find(key); again != known.end())
                        again->second.roots.insert(utf8String(*root));
            }
            return out;
        }
        epoch = knownEpoch;
    }
    Known out;
    std::optional<fs::path> root;
    if (auto found = onDiskIn()) {
        root = found->first;
        out = std::move(found->second);
    }
    if (out.state == Known::State::Unknown) {
        if (!store)
            return out;
        out = ask();
    }
    {
        std::lock_guard lock(knownMutex);
        if (epoch != knownEpoch)
            return out;  // forgotten meanwhile: neither memory nor disk keeps it
    }
    if (!root)
        root = keep(out);
    std::lock_guard lock(knownMutex);
    if (epoch == knownEpoch) {
        auto& entry = known[key];
        entry.text = out.state == Known::State::Present ? std::optional<std::string>(out.text) : std::nullopt;
        if (root)
            entry.roots.insert(utf8String(*root));
    }
    return out;
}

}  // namespace

std::optional<std::string> sourceDocumentNode(const std::string& location, const Access& access)
{
    try {
        auto spelled = stripSlashes(location);
        // s3+<region>:// is the same bucket as s3://.
        if (spelled.starts_with("s3+"))
            if (const auto scheme = spelled.find("://"); scheme != std::string::npos)
                spelled = "s3" + spelled.substr(scheme);
        // The place its chunks are cached at: one folder per node.
        auto path = stripSlashes(utf8GenericString(decodedCachePath({}, access.cacheUrl(spelled))));
        // A custom endpoint is another server, whatever bucket name it serves:
        // its documents are kept apart from what AWS answered.
        if (!access.endpoint.empty()) {
            const auto scheme = access.endpoint.find("://");
            auto host = access.endpoint.substr(scheme == std::string::npos ? 0 : scheme + 3);
            for (auto& c : host)
                if (c == '/' || c == ':' || c == '\\')
                    c = '_';
            path = "endpoint/" + host + "/" + path;
        }
        return path;
    } catch (const std::invalid_argument&) {
        return std::nullopt;
    }
}

fs::path sourceDocumentFile(const fs::path& cacheRoot, const std::string& node, const std::string& name)
{
    return cacheRoot / utf8Path(node) / kSourceDocuments / utf8Path(name);
}

void dropRememberedSourceDocuments()
{
    std::lock_guard lock(knownMutex);
    ++knownEpoch;
    known.clear();
}

std::optional<std::string> sourceDocument(const std::string& location, const std::string& name,
                                          const OpenOptions& options, bool* known, bool refresh)
{
    if (known)
        *known = true;
    if (!isRemote(location))
        return localDocument(location, name);
    if (refresh && options.offline)
        throw std::invalid_argument("refresh needs the network; it cannot be combined with offline");
    auto found = remoteDocument(location, name, options, !options.offline, refresh);
    if (known)
        *known = found.state != Known::State::Unknown;
    return found.state == Known::State::Present ? std::optional<std::string>(std::move(found.text)) : std::nullopt;
}

std::optional<std::pair<std::string, std::string>> firstSourceDocument(
    const std::string& location, std::initializer_list<const char*> names, const OpenOptions& options)
{
    if (!isRemote(location)) {
        for (const char* name : names)
            if (auto text = localDocument(location, name))
                return std::pair{std::string(name), std::move(*text)};
        return std::nullopt;
    }
    // What this process or the disk caches hold answers before the store is
    // asked for any of them.
    std::vector<const char*> unknown;
    for (const char* name : names) {
        auto found = remoteDocument(location, name, options, false);
        if (found.state == Known::State::Present)
            return std::pair{std::string(name), std::move(found.text)};
        if (found.state == Known::State::Unknown)
            unknown.push_back(name);
    }
    if (options.offline)
        return std::nullopt;
    for (const char* name : unknown) {
        auto found = remoteDocument(location, name, options, true);
        if (found.state == Known::State::Present)
            return std::pair{std::string(name), std::move(found.text)};
    }
    return std::nullopt;
}

void forgetSourceDocuments(const std::string& location, const Access& access,
                           const std::vector<std::string>& cacheDirs)
{
    if (!isRemote(location))
        return;
    const auto node = sourceDocumentNode(location, access);
    if (!node)
        return;
    {
        const auto below = *node + "/";
        std::lock_guard lock(knownMutex);
        ++knownEpoch;
        for (auto it = known.lower_bound(*node); it != known.end();) {
            const auto owner = it->first.substr(0, it->first.find('\n'));
            if (owner == *node || owner.starts_with(below))
                it = known.erase(it);
            else if (!it->first.starts_with(*node))
                break;
            else
                ++it;
        }
    }
    for (const auto& root : cacheRoots(cacheDirs)) {
        std::error_code ec;
        const auto top = root / utf8Path(*node);
        fs::remove_all(top / kSourceDocuments, ec);
        if (!fs::is_directory(top, ec))
            continue;
        for (fs::recursive_directory_iterator it(top, fs::directory_options::skip_permission_denied, ec), end;
             !ec && it != end; it.increment(ec))
            if (it->is_directory(ec) && it->path().filename() == kSourceDocuments) {
                const auto folder = it->path();
                it.disable_recursion_pending();
                fs::remove_all(folder, ec);
            }
    }
}

}  // namespace vcr::zarr::detail
