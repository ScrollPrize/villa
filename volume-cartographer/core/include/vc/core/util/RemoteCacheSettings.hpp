#pragma once

#include <vc_reader/cache.hpp>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>

#include <vc_reader/zarr.hpp>

namespace vc::settings {

inline constexpr auto kRemoteCacheDirectory = "viewer/remote_cache_dir";
inline constexpr auto kRemoteCacheDelta3d = "perf/remote_cache_delta3d";
inline constexpr bool kRemoteCacheDelta3dDefault = false;
inline constexpr auto kRemoteCacheMaxGib = "perf/remote_cache_max_gib";
inline constexpr unsigned long long kRemoteCacheMaxGibDefault = 0;  // unlimited
inline constexpr auto kRemoteCacheMinFreeGib = "perf/remote_cache_min_free_gib";
inline constexpr unsigned long long kRemoteCacheMinFreeGibDefault = 20;
inline constexpr auto kRemoteDownloadAutomatic = "perf/remote_download_automatic";
inline constexpr bool kRemoteDownloadAutomaticDefault = true;
inline constexpr auto kRemoteDownloadParallelism = "perf/remote_download_parallelism";
// Measured on turbosheep against the open bucket, cold cache each time, the
// PHerc0332 scaffold's crossing extraction (10,195 crossings, 201 MiB
// fetched, one run per setting): the extraction stage takes 104.1 s at 4,
// 32.8 s at 16, 24.1 s at 32 and 15.8 s at 64, and gets worse above that
// (40.3 s at 128, 49.1 s at 256), so 64 is both the default and the ceiling.
inline constexpr int kRemoteDownloadParallelismDefault = 64;
// Remote volumes read only from the cache root, never the network: "off" (default),
// "on" (a chunk not in the cache is an error), "fill" (it reads as fill and is
// recorded, vcr::Array::offline_misses). Metadata must be cached in both offline modes.
inline constexpr auto kRemoteOffline = "perf/remote_offline";
enum class RemoteOffline { Off, On, Fill };

[[nodiscard]] std::filesystem::path settingsFilePath();
// The disk cache directory of remote sources: the one the process was given
// (vcr::cache::configureProcessCaches), else VC3D's configured one, resolved
// once on first use; changes written to VC3D.ini take effect after the
// process restarts.
[[nodiscard]] std::filesystem::path remoteCachePath();
// Remote data is cached under the one global VC3D cache root (VC3D cache.json, see remoteCachePath()), shared by
// VC3D and every tool, so it is never duplicated or hidden in a per-run directory. A tool given its own cache
// directory (`setting`, as the config or command line names it) fails with this.
[[noreturn]] void rejectCacheRootSetting(const std::string& setting);
[[nodiscard]] bool remoteCacheDelta3dEnabled();
// The byte limit of the remote cache root; nullopt means unlimited.
[[nodiscard]] std::optional<std::int64_t> remoteCacheMaxBytes();
[[nodiscard]] std::int64_t remoteCacheMinFreeBytes();
// Simultaneous downloads; nullopt leaves the choice to vc_reader.
[[nodiscard]] std::optional<int> remoteDownloadParallelism();
// kRemoteOffline; an unknown value is "off".
[[nodiscard]] RemoteOffline remoteOffline();
// These settings as vc_reader options for the cache root `root`: the root as the cache
// directory with its byte limit (unlimited lifts a limit stored there) and free-space
// floor, the download parallelism, and remoteOffline(). An empty root sets the
// parallelism and offline mode only. Access is the caller's.
[[nodiscard]] vcr::zarr::OpenOptions remoteOpenOptions(const std::filesystem::path& root);

// The vc_reader options volume data is read with: the memory cache every
// reader of the process shares (vcr::cache::processMemoryCache), and for a
// remote source remoteOpenOptions(remoteCachePath()). Readers add nothing
// cache-related. Access is the caller's.
[[nodiscard]] vcr::zarr::OpenOptions volumeOpenOptions(bool remote);
// The same without the memory cache, for reads whose chunks must not be kept:
// metadata, one pass over every chunk, the source of a computed array whose
// results are cached instead. A remote source keeps its disk cache.
[[nodiscard]] vcr::zarr::OpenOptions uncachedVolumeOpenOptions(bool remote);

} // namespace vc::settings
