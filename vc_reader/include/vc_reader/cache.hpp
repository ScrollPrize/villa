#pragma once

#include <vc_reader/zarr.hpp>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace vcr { class MemoryCache; }

namespace vcr::cache {

// ---- the process caches --------------------------------------------------------------
// The memory budget until configureProcessCaches sets another.
inline constexpr std::size_t kDefaultProcessMemoryCacheBytes = std::size_t(2) << 30;

// What a tool or application sets for the caches of its process (a cache size
// option, a cache directory). A field left unset keeps what is in effect.
struct ProcessCacheSettings {
    // The decoded-chunk memory budget in bytes.
    std::optional<std::size_t> memoryBytes;
    // Instead of a byte budget: this share (0, 1) of the memory the system has
    // available, followed as it changes (MemoryCache::automatic).
    std::optional<double> memoryAvailableFraction;
    // The disk cache directory of remote sources.
    std::filesystem::path diskRoot;
};

// Sets the process caches. Memory: before the cache exists, the last budget set is the
// one it is created with. Once it exists, another byte budget resizes it in place
// (MemoryCache::set_max_bytes); changing to, from or between shares of available
// memory throws std::logic_error. Throws std::invalid_argument for a fraction outside
// [0, 1). Disk: arrays opened from here on are cached under the directory set last.
void configureProcessCaches(const ProcessCacheSettings& settings);

// The one decoded-chunk memory cache of this process, created by the first call with
// the configured budget. Every reader of volume data passes it as
// zarr::OpenOptions::memoryCache, so all of them hold their chunks under one budget and
// a chunk one of them decoded is not decoded again by another. Thread-safe.
// Create it after forking; a child must not use the cache its parent created.
[[nodiscard]] std::shared_ptr<MemoryCache> processMemoryCache();
// Whether processMemoryCache() has created the cache.
[[nodiscard]] bool processMemoryCacheCreated();
// The disk cache directory configureProcessCaches set; empty when none was set.
[[nodiscard]] std::filesystem::path processCacheRoot();

// ---- filling disk caches -------------------------------------------------------------

struct PrefillResult {
    enum class Status { Completed, Cancelled, Failed };
    Status status = Status::Completed;
    std::size_t totalChunks = 0, resolvedChunks = 0;
    std::size_t dataChunks = 0, emptyChunks = 0, errorChunks = 0, fetchedChunks = 0;
    std::string message;
};
using PrefillProgress = std::function<void(std::size_t resolved, std::size_t total)>;

// Read every chunk through the array's existing caches, then flush queued writes.
// Open with persistent caching and without a memory cache to prefill disk only.
// Counts remote fetches during this call; don't share the array with other reads
// if exact fetch counts are needed. Progress is serialized, every 32 chunks and
// at completion. Cancellation leaves completed chunks cached for a later run.
[[nodiscard]] PrefillResult prefill(Array& array,
                                    const std::atomic<bool>* cancel = nullptr,
                                    const PrefillProgress& progress = {});
// The same for the listed chunk-grid indices only (e.g. an offline_fill array's
// offline_misses), in order; totalChunks is their count.
[[nodiscard]] PrefillResult prefill(Array& array, const std::vector<Index>& chunks,
                                    const std::atomic<bool>* cancel = nullptr,
                                    const PrefillProgress& progress = {});

struct DownloadProgress {
    int totalFiles = 0, completedFiles = 0, failedFiles = 0;
    std::uint64_t totalBytes = 0, completedBytes = 0;
    std::string fileName;
    std::string status;  // "listing" or "downloading"
};
using DownloadCallback = std::function<void(const DownloadProgress&)>;
struct DownloadResult {
    DownloadProgress progress;
    bool cancelled = false;
    std::string error;
};

// List a remote prefix and open its files through EncodedFiles, using the supplied
// access and disk-cache options. Existing files are reused. No format-specific
// validation or completion marker is imposed. Progress callbacks are serialized;
// a throwing callback stops scheduling work and is rethrown after workers join.
// Persistent downloads require writable cacheDirs. workers must be positive.
[[nodiscard]] DownloadResult downloadPrefix(const std::string& location,
                                             const zarr::OpenOptions& options,
                                             int workers = 16,
                                             const DownloadCallback& progress = {},
                                             const std::atomic<bool>* cancel = nullptr);

} // namespace vcr::cache
