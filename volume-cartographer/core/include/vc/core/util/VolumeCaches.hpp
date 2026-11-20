#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>

#include <vc_reader/zarr.hpp>

namespace vc {

// The settings of the process caches: the tool's cache options or the
// application's settings, given before the first volume is read. Unset fields
// leave what is set.
struct ProcessCacheSettings {
    // The decoded-chunk memory budget in bytes; unset keeps
    // vcr::cache::kDefaultProcessMemoryCacheBytes.
    std::optional<std::size_t> memoryBytes;
    // Instead of a byte budget: this share (0, 1) of the memory the system has
    // available, followed as it changes.
    std::optional<double> memoryAvailableFraction;
    // The disk cache root of remote sources; empty keeps
    // vc::settings::remoteCachePath().
    std::filesystem::path remoteCacheRoot;
};

// The cache infrastructure of volume data: one decoded-chunk memory cache and
// the disk cache root that remote sources are read through.
//
// Every volume handle (Volume, vc::lasagna::LasagnaDataset) holds one from its
// construction, the process caches unless it was explicitly detached, and
// everything that reads through the handle uses it. Readers therefore have no
// cache parameters: two readers of one handle, or of two handles, share one
// memory budget and never decode a chunk twice, and a remote source always has
// its disk cache.
//
// Nothing is allocated until a reader opens an array: the memory cache is
// created by the first memory() call and the disk root resolved by the first
// remoteCacheRoot() call.
class VolumeCaches {
public:
    // The caches of this process: vcr::cache::processMemoryCache() and the
    // configured remote cache root.
    [[nodiscard]] static const std::shared_ptr<VolumeCaches>& process();

    // Sets the process caches. The memory budget follows
    // vcr::cache::configureProcessMemoryCache: before the cache exists the
    // last budget set counts; afterwards another byte budget resizes the one
    // cache, and a change to or from a share of available memory throws
    // std::logic_error. A remote cache root that differs from one already
    // configured or in use throws std::logic_error: a process has one.
    static void configureProcess(const ProcessCacheSettings& settings);

    // =====================================================================
    // WARNING: DETACHED CACHES DO NOT SHARE.
    //
    // Caches of their own, apart from the process caches: a handle opened
    // with them re-reads and re-decodes every chunk the process already
    // holds, and its memory budget comes on top of the process budget.
    // They exist for tests that count reads and for benchmarks that measure
    // cold reads. Application and tool code must never call this; it uses
    // the handle it was given, which carries the shared caches.
    //
    // `memoryBytes` is the detached memory budget. An empty `remoteCacheRoot`
    // keeps the process disk cache root, so remote sources are still cached
    // on disk.
    // =====================================================================
    [[nodiscard]] static std::shared_ptr<VolumeCaches> detached(
        std::size_t memoryBytes, std::filesystem::path remoteCacheRoot = {});

    // The memory cache, created on the first call. Thread-safe.
    [[nodiscard]] std::shared_ptr<vcr::MemoryCache> memory() const;
    [[nodiscard]] bool memoryCreated() const;
    // The disk cache root of remote sources, resolved on the first call.
    [[nodiscard]] std::filesystem::path remoteCacheRoot() const;
    [[nodiscard]] bool isProcess() const noexcept { return process_; }

    // vc_reader options that read through these caches: the memory cache, and
    // for a remote source the disk cache root with VC's remote settings
    // (vc::settings::remoteOpenOptions). Access is the caller's.
    [[nodiscard]] vcr::zarr::OpenOptions openOptions(bool remote) const;
    // The same without the memory cache, for reads whose chunks must not be
    // kept: metadata, one pass over every chunk, the source of a computed
    // array whose results are cached instead. A remote source keeps its disk
    // cache. This never creates a cache of its own.
    [[nodiscard]] vcr::zarr::OpenOptions uncachedOpenOptions(bool remote) const;

private:
    VolumeCaches() = default;

    bool process_ = false;
    mutable std::mutex mutex_;
    std::size_t memoryBytes_ = 0;                       // detached
    mutable std::shared_ptr<vcr::MemoryCache> memory_;  // detached
    std::filesystem::path configuredRoot_;
    mutable std::optional<std::filesystem::path> root_;  // resolved
};

} // namespace vc
