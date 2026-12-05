#pragma once
#include "vc_reader/zarr.hpp"

#include <filesystem>
#include <functional>
#include <ostream>

#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string>
#include <utility>
#include <vector>



namespace vcr::zarr::detail {
// Writes beside the destination and publishes only after the complete file closes.
void atomicWriteFile(const std::filesystem::path& path, const std::function<void(std::ostream&)>& write);

// Where a cache metadata file goes under the disk policy of its root: the cache directory
// (of `cacheDirs`) that `path` lies under. Written when the root
// keeps its free-space floor (`maxBytes` replaces the root's stored limit, as an array open
// does); a path under no known root is written as it is. Whether written.
bool writeCacheMetadata(const std::filesystem::path& path, const std::string& data, const std::vector<std::string>& cacheDirs,
                        std::optional<std::int64_t> maxBytes, std::optional<std::int64_t> minFreeBytes);

// The metadata documents of Zarr nodes (.zarray, zarr.json, .zgroup, .zattrs,
// .zmetadata) as their store publishes them.
//
// A remote store is immutable to its readers. What it answers for a document
// is therefore kept, exactly as for a chunk: the document, or - when the store
// says it has none (404) - that it is missing. It is kept in this process and
// on disk, in the first cache directory that takes it, in the node's own
// folder beside the chunks cached there:
//   <cache root>/<scheme>/<host>/<path>/.vc_reader_source/<name>
//   <cache root>/<scheme>/<host>/<path>/.vc_reader_source/<name>.missing
// A read asks this process, then the disk caches, then the store. Offline is
// the same without the store. Without cache directories only this process
// keeps what it read. A local node is read from its file at every call.
//
// A remote store is immutable: what was read of it stays. Nothing re-reads a
// store, and a store that changes after it was read (including one published
// later at a location that was read while it had nothing) is not supported.
// That includes a remote store this process writes: writers read and write the
// store itself, never the cache. Local stores are not cached.
//
// A failed request (no connection, a server error, no permission) throws and
// is never kept as an answer.
//
// nullopt: the store has no such document; offline also when no cache says.
constexpr const char* kSourceDocuments = ".vc_reader_source";
// The files of a store are read through here whatever they mean: its Zarr
// documents, and the sidecar files beside them (meta.json, metadata.json).
// `known` (optional): false when, offline, no cache says whether there is one.
std::optional<std::string> sourceDocument(const std::string& location, const std::string& name,
                                          const OpenOptions& options, bool* known = nullptr);
// Keeps `text` as the remote node's document `name` (nullopt: it has none),
// as another document of its store states it (a group's consolidated
// metadata): the node then opens by its own location, also offline. A
// document already known stays as it is. Local nodes keep nothing.
void keepSourceDocument(const std::string& location, const std::string& name, const std::optional<std::string>& text,
                        const OpenOptions& options);
// Drops what this process remembers, not what the disk caches hold: the state
// a later process starts from. For tests of the disk copies.
void dropRememberedSourceDocuments();
// The first of `names` the node has, with its name: every name is looked up in
// this process and on disk before the store is asked for any.
std::optional<std::pair<std::string, std::string>> firstSourceDocument(
    const std::string& location, std::initializer_list<const char*> names, const OpenOptions& options);
// The names of a remote node's children, listed once and kept like its files
// (as .vc_reader_children beside them). Offline, CacheMiss when no cache holds
// the listing. Throws std::invalid_argument for a store that cannot be listed
// (plain HTTP).
std::vector<std::string> sourceChildren(const std::string& location, const OpenOptions& options);
// A file's text; nothing when it cannot be opened.
std::optional<std::string> readTextFile(const std::filesystem::path& path);
// A JSON file: nothing when it cannot be opened; a file that is not JSON is an
// error naming it, never taken for absent.
std::optional<Json> readJsonFile(const std::filesystem::path& path);
// One file of a local node: nothing when there is none, an error when it
// cannot be read.
std::optional<std::string> localDocument(const std::string& location, const std::string& name);
// The URL a remote node is cached under: one for every spelling of the
// location (a trailing slash, a region in the scheme, an S3 location and its
// HTTPS alias), whatever credentials or endpoint it is reached with.
std::string sourceCacheUrl(const std::string& location, const Access& access);
// s3+<region>://bucket/key as s3://bucket/key; any other location unchanged.
std::string withoutS3Region(const std::string& location);

// Reads one file (e.g. ".zarray") of a node from its store, with no cache in
// between. nullopt only when the store has none; any other failure throws
// (std::filesystem::filesystem_error for a local one).
using StoreReader = std::function<std::optional<std::string>(const std::string& location, const std::string& name)>;
StoreReader storeReader(const Access& access, int connections = 4);

// Opens an array as the document `document` describes it instead of the one its
// store publishes (a Writer changing its metadata, a group whose consolidated
// metadata states its arrays), with `attributes` as its attributes when given.
OpenedArray openArrayAs(const std::string& location, const OpenOptions& options, std::optional<Json> document,
                        std::optional<Json> attributes = std::nullopt);

// A remote node's place under a cache root, as a relative path: the folder its
// chunks are cached in. One for every spelling of the location (an S3 location
// and its HTTPS alias, a region in the scheme, a trailing slash or query) and,
// like the chunks, whatever credentials or endpoint it is reached with.
// Nothing for a location that is not a URL.
std::optional<std::string> sourceDocumentNode(const std::string& location, const Access& access);
// Where a cache directory keeps a document of the node at `node` (its place
// under the root).
std::filesystem::path sourceDocumentFile(const std::filesystem::path& cacheRoot, const std::string& node,
                                         const std::string& name);
}
