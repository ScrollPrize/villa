// The metadata documents of remote Zarr nodes (.zarray, zarr.json, .zgroup,
// .zattrs, .zmetadata), read like chunks are: this process's memory, then the
// disk caches, then the store. See files.hpp.
#include "vc_reader/zarr.hpp"
#include "vc_reader/native/utf8_path.hpp"
#include "files.hpp"

#include <map>
#include <mutex>
#include <vector>

namespace fs = std::filesystem;

namespace vcr::zarr::detail {
namespace {

// Beside a document's file name, as beside a chunk's key: the store has none.
constexpr const char* kMissing = ".missing";

// What this process has read, by the node's place in the cache (so an S3
// location and its HTTPS alias share an entry), the document's name and the
// cache directories asked: an answer is remembered for the directories that
// hold it. nullopt: the store has no such document. A forget bumps the epoch,
// so a read that started before it keeps nothing.
std::mutex knownMutex;
std::map<std::string, std::optional<std::string>> known;
std::uint64_t knownEpoch = 0;

std::string stripSlashes(std::string text)
{
    while (!text.empty() && text.back() == '/')
        text.pop_back();
    return text;
}

// One HTTP client for every anonymous metadata request of the process: its
// connections and its certificate store are set up once. Credentials belong
// to their Access, so a signed request takes a client of its own.
const StoreReader& anonymousReader()
{
    static const StoreReader reader = storeReader(Access{});
    return reader;
}

// The store's answer: the document, or nullopt when the store says it has
// none (404). Anything else - no connection, a server error, no permission -
// throws and is never taken for an answer.
std::optional<std::string> fromStore(const std::string& location, const std::string& name,
                                     const OpenOptions& options)
{
    const auto& access = options.access;
    if (access.kind == Access::Kind::Anonymous && access.endpoint.empty())
        return anonymousReader()(location, name);
    return storeReader(access)(location, name);
}

// What is known of one document: its text, that the store has none, or nothing.
struct Known {
    enum class State { Unknown, Missing, Present } state = State::Unknown;
    std::string text;
};

// One document of a remote node from this process, then the disk caches, then
// (with `store`) the store, whose answer - the text, or that it has none - is
// kept in both. A refresh asks the store first and replaces what was kept; when
// that request fails nothing changes and what was kept answers, if anything.
Known remoteDocument(const std::string& location, const std::string& name, const OpenOptions& options, bool store,
                     bool refresh = false)
{
    const auto ask = [&]() {
        auto text = fromStore(location, name, options);
        return text ? Known{Known::State::Present, std::move(*text)} : Known{Known::State::Missing, {}};
    };
    const auto node = sourceDocumentNode(location, options.access);
    if (!node)
        return store ? ask() : Known{};
    const auto roots = cacheRoots(options.cacheDirs);
    const auto document = *node + "\n" + name + "\n";
    auto key = document;
    for (const auto& root : roots)
        key += utf8String(root) + "\n";
    std::uint64_t epoch = 0;
    Known out;
    {
        std::lock_guard lock(knownMutex);
        if (refresh) {
            for (auto it = known.lower_bound(document); it != known.end() && it->first.starts_with(document);)
                it = known.erase(it);
        } else if (const auto it = known.find(key); it != known.end()) {
            return it->second ? Known{Known::State::Present, *it->second} : Known{Known::State::Missing, {}};
        }
        epoch = knownEpoch;
    }
    for (const auto& root : roots) {
        if (refresh)
            break;
        const auto file = sourceDocumentFile(root, *node, name);
        std::error_code ec;
        if (auto text = readTextFile(file))
            out = {Known::State::Present, std::move(*text)};
        else if (fs::exists(fs::path(file).concat(kMissing), ec))
            out.state = Known::State::Missing;
        if (out.state != Known::State::Unknown)
            break;
    }
    bool kept = out.state != Known::State::Unknown;
    if (!kept) {
        if (!store)
            return out;
        try {
            out = ask();
        } catch (const std::exception&) {
            if (refresh)
                if (auto before = remoteDocument(location, name, options, false); before.state != Known::State::Unknown)
                    return before;
            throw;
        }
        {
            std::lock_guard lock(knownMutex);
            if (epoch != knownEpoch)
                return out;  // forgotten meanwhile: neither memory nor disk keeps it
        }
        // On disk in the first cache directory that takes it.
        const bool present = out.state == Known::State::Present;
        for (std::size_t i = 0; options.cacheWrites && !kept && i < roots.size(); ++i)
            try {
                const auto file = sourceDocumentFile(roots[i], *node, name);
                const auto marker = fs::path(file).concat(kMissing);
                std::error_code ec;
                fs::remove(present ? marker : file, ec);
                kept = writeCacheMetadata(present ? file : marker, out.text, options.cacheDirs, options.cacheMaxBytes,
                                          options.cacheMinFreeBytes);
            } catch (const std::exception&) {
                // Read-only: the next one.
            }
    }
    // Remembered, unless a cache directory should hold it and none took it
    // (its disk is full): then the next read asks again and offers it again.
    if (kept || roots.empty() || !options.cacheWrites) {
        std::lock_guard lock(knownMutex);
        if (epoch == knownEpoch)
            known[key] = out.state == Known::State::Present ? std::optional<std::string>(out.text) : std::nullopt;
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
        // The place its chunks are cached at: one folder per node, whatever
        // credentials or endpoint it is reached with.
        return stripSlashes(utf8GenericString(decodedCachePath({}, access.cacheUrl(spelled))));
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
