// The files of remote stores that are not chunks (Zarr documents, sidecars) and
// the listing of a node's children, read like chunks are: this process's
// memory, then the disk caches, then the store. See files.hpp.
#include "vc_reader/zarr.hpp"
#include "vc_reader/native/utf8_path.hpp"
#include "files.hpp"

#include <functional>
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

// What is known of one file of a node: nothing, that the store has none, or
// its text.
using Answer = std::optional<std::optional<std::string>>;

// The store's answer, the text or nullopt when it has none. Anything else - no
// connection, a server error, no permission - throws and is never taken for
// an answer.
using Ask = std::function<std::optional<std::string>()>;

// One file of a remote node from this process, then the disk caches, then
// (with `store`) the store, whose answer is kept in both. A refresh asks the
// store first and replaces what was kept; when that request fails nothing
// changes and what was kept answers, if anything.
Answer remoteAnswer(const std::string& location, const std::string& name, const OpenOptions& options, bool store,
                    bool refresh, const Ask& ask)
{
    const auto node = sourceDocumentNode(location, options.access);
    if (!node)
        return store ? Answer(ask()) : Answer();
    const auto roots = cacheRoots(options.cacheDirs);
    const auto document = *node + "\n" + name + "\n";
    auto key = document;
    for (const auto& root : roots)
        key += utf8String(root) + "\n";
    std::uint64_t epoch = 0;
    {
        std::lock_guard lock(knownMutex);
        if (refresh) {
            for (auto it = known.lower_bound(document); it != known.end() && it->first.starts_with(document);)
                it = known.erase(it);
        } else if (const auto it = known.find(key); it != known.end()) {
            return it->second;
        }
        epoch = knownEpoch;
    }
    Answer out;
    for (std::size_t i = 0; !refresh && !out && i < roots.size(); ++i) {
        const auto file = sourceDocumentFile(roots[i], *node, name);
        std::error_code ec;
        if (auto text = readTextFile(file))
            out = std::move(text);
        else if (fs::exists(fs::path(file).concat(kMissing), ec))
            out = std::optional<std::string>();
    }
    bool kept = out.has_value();
    if (!kept) {
        if (!store)
            return out;
        try {
            out = ask();
        } catch (const std::exception&) {
            if (refresh)
                if (auto before = remoteAnswer(location, name, options, false, false, ask))
                    return before;
            throw;
        }
        {
            std::lock_guard lock(knownMutex);
            if (epoch != knownEpoch)
                return out;  // forgotten meanwhile: neither memory nor disk keeps it
        }
        // On disk in the first cache directory that takes it.
        const bool present = out->has_value();
        for (std::size_t i = 0; options.cacheWrites && !kept && i < roots.size(); ++i)
            try {
                const auto file = sourceDocumentFile(roots[i], *node, name);
                const auto marker = fs::path(file).concat(kMissing);
                std::error_code ec;
                fs::remove(present ? marker : file, ec);
                kept = writeCacheMetadata(present ? file : marker, present ? **out : std::string(), options.cacheDirs,
                                          options.cacheMaxBytes, options.cacheMinFreeBytes);
            } catch (const std::exception&) {
                // Read-only: the next one.
            }
    }
    // Remembered, unless a cache directory should hold it and none took it
    // (its disk is full): then the next read asks again and offers it again.
    if (kept || roots.empty() || !options.cacheWrites) {
        std::lock_guard lock(knownMutex);
        if (epoch == knownEpoch)
            known[key] = *out;
    }
    return out;
}

Answer remoteDocument(const std::string& location, const std::string& name, const OpenOptions& options, bool store,
                      bool refresh = false)
{
    return remoteAnswer(location, name, options, store, refresh,
                        [&] { return storeReader(options.access)(location, name); });
}

// The listing of a node's children, kept beside its files: it is not one of them.
constexpr const char* kChildren = ".vc_reader_children";

}  // namespace

std::optional<std::string> sourceDocumentNode(const std::string& location, const Access& access)
{
    try {
        // The place its chunks are cached at: one folder per node, whatever
        // credentials or endpoint it is reached with.
        return withoutTrailingSlashes(utf8GenericString(decodedCachePath({}, sourceCacheUrl(location, access))));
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
    auto found = remoteDocument(location, name, options, !options.offline, refresh);
    if (known)
        *known = found.has_value();
    return found ? std::move(*found) : std::nullopt;
}

std::vector<std::string> sourceChildren(const std::string& location, const OpenOptions& options)
{
    const auto listed = remoteAnswer(location, kChildren, options, !options.offline, false, [&] {
        return std::optional<std::string>(Json(listChildren(options.access, location)).dump());
    });
    if (!listed)
        throw CacheMiss("the children of " + location + " are not in the disk caches (offline)");
    return Json::parse(**listed).get<std::vector<std::string>>();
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
        if (found && *found)
            return std::pair{std::string(name), std::move(**found)};
        if (!found)
            unknown.push_back(name);
    }
    if (options.offline)
        return std::nullopt;
    for (const char* name : unknown) {
        auto found = remoteDocument(location, name, options, true);
        if (found && *found)
            return std::pair{std::string(name), std::move(**found)};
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
    for (const auto& top : cachedNodeDirs(cacheDirs, sourceCacheUrl(location, access))) {
        std::error_code ec;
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
