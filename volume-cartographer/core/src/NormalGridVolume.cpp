#include "vc/core/util/NormalGridVolume.hpp"
#include "vc/core/util/HashFunctions.hpp"

#include <nlohmann/json.hpp>
#include "vc/core/util/RemoteCacheSettings.hpp"

#include <vc_reader/source_reader.hpp>
#include <vc_reader/zarr.hpp>

 #include <filesystem>
 #include <fstream>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <unordered_map>
#include <vector>
#include <random>
#include <chrono>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <shared_mutex>
#include <thread>
#include <unordered_set>

 namespace fs = std::filesystem;
 
 namespace vc::core::util {
 
    struct CacheEntry {
        std::shared_ptr<GridStore> grid_store;
        uint64_t generation;
        // Index of this entry's key in pimpl::cache_keys. Keeping it here is
        // what lets eviction sample and erase in O(1) instead of rebuilding
        // the key list from the map every time.
        size_t key_slot = 0;
        // Bytes charged to the budget when this entry was last (re)counted,
        // held here so eviction subtracts exactly what was added.
        size_t bytes = 0;
        // Null because fetching the slice failed, not because the store lacks it.
        bool fetch_failed = false;
    };

    // A positive integer from the environment, else `fallback`.
    static size_t env_size(const char* name, size_t fallback)
    {
        if (const char* e = std::getenv(name)) {
            const long long v = std::atoll(e);
            if (v > 0) {
                return static_cast<size_t>(v);
            }
        }
        return fallback;
    }

    // A byte count from the environment, or nullopt when the variable is unset
    // or not a number. Unlike env_size, 0 is a value here: it is how the byte
    // budget is switched off.
    static std::optional<size_t> env_bytes(const char* name)
    {
        const char* e = std::getenv(name);
        if (!e || !*e) {
            return std::nullopt;
        }
        char* end = nullptr;
        const long long v = std::strtoll(e, &end, 10);
        if (end == e || v < 0) {
            return std::nullopt;
        }
        return static_cast<size_t>(v);
    }

     struct NormalGridVolume::pimpl {
         std::string base_path;
         int sparse_volume;
         nlohmann::json metadata;
         double coordinate_scale = 1.0;
         double output_spiral_step = 20.0;
         int selected_level = 0;
         bool multiscale = false;
         mutable std::shared_mutex mutex;
         mutable std::unordered_map<cv::Vec2i, CacheEntry> grid_cache;
         // Dense, unordered view of the resident keys, kept in step with
         // grid_cache so eviction can draw its random sample by index. Erase
         // is the usual swap-with-last, which is why each entry remembers its
         // own slot.
         mutable std::vector<cv::Vec2i> cache_keys;
         mutable uint64_t generation_counter = 0;
         // Budget in BYTES instead of the entry cap, on by default.
         //
         // With VC_GRID_CACHE_BYTES unset the cache is bounded by
         // kDefaultCacheBytes of accounted bytes (but see budget_floor_entries),
         // and the entry cap relaxes to a 65,536 backstop unless
         // VC_GRID_CACHE_ENTRIES says otherwise. VC_GRID_CACHE_BYTES=<bytes>
         // sets another budget. VC_GRID_CACHE_BYTES=0 switches the budget off:
         // the cache then holds at most 512 entries, as it did before, and none
         // of the byte accounting below runs.
         //
         // An entry count is the wrong unit here. A cached GridStore costs the
         // .grid file it maps -- whose size varies by an order of magnitude
         // between slices -- plus up to 2 MiB of decoded seglists and the
         // bucket indices it has decoded, so any entry cap is simultaneously
         // too loose (a worst case of entries x 2 MiB and more) and too tight
         // (it evicts small stores that cost almost nothing to keep). A byte
         // budget bounds the cache directly and does not need retuning when
         // the grids change.
         //
         // The old cap of 512 entries was far below a real tracing working
         // set. Measured on one resume round of a large patch, whose grid
         // working set was 7424 distinct slices totalling 4.0 GB: the tracer
         // opened .grid files 110631 times, i.e. it reopened, remapped and
         // re-parsed each file about 15 times over, and threw away each
         // store's decoded polylines with it. A budget that holds the working
         // set turns that into one construction per distinct slice.
         //
         // A budget of 4 GiB is the value that measured best. Sweeping the budget
         // on that same round gave:
         //
         //     budget    GridStore constructions   resident entries
         //     256 MiB   112447                      659
         //       1 GiB    50426                     2162
         //       2 GiB    32423                     3730
         //       4 GiB     7427                     7427
         //       8 GiB     7427                     7427
         //
         // 4 GiB is the knee (VC_GRID_CACHE_BYTES=4294967296): it holds the whole working set with no
         // evictions, and 8 GiB buys nothing. All budgets produced
         // byte-identical output -- the cache is transparent, so a store that
         // is evicted is simply reloaded from the same immutable file.
         //
         // The accounting charges each store its whole mapped file plus what
         // it has put on the heap: the polylines and the bucket indices it has
         // decoded, each counted as it is allocated (GridStore::residentBytes).
         // The file is charged in full although only touched pages are
         // resident, and on the stores measured it is nearly all of the charge
         // (PHerc1447 at eight threads: 95.6 % at the end of a 1 cm^2 trace,
         // against 3.5 % for the polylines and 0.9 % for the bucket indices,
         // and 96-100 % through a 47 cm^2 trace held at the default budget), so
         // the RSS cost stays well under the budget there (1.8 GB at a 4 GiB
         // budget in the sweep above). That is a property of those stores,
         // not of the accounting: a store keeps about 110 bytes of heap for
         // every bucket it was asked for, a pass over all buckets of a sparse
         // slice can hold many times its file, and the charge then follows
         // the heap. Mappings are file-backed, so concurrent tracers working
         // the same grids share those pages through the page cache.
         //
         // The default of 2 GiB keeps the resident cost near the ~1 GiB the
         // 512-entry cap was sized for (on that store the charge is about 2x
         // what is resident, see above) and holds the working set of a seeded
         // trace of up to about 1 cm^2 on an 8.64 um store; larger traces
         // evict, as before (a 200-generation patch, VC3D's default, stops
         // gaining at about 8 GiB at eight threads).
         // It is kept small and fixed because batch runs start one tracer per
         // core. On a store of large slices the charge is much further above
         // what is resident (about 9x on PHercParis4 at 2.4 um, where a trace
         // reads a small window of slices of up to 5 MiB), so such a store
         // wants a larger VC_GRID_CACHE_BYTES.
         static constexpr size_t kDefaultCacheBytes = size_t{2} << 30;
         // The entry cap the cache had before the byte budget.
         static constexpr size_t kLegacyCacheEntries = 512;
         std::optional<size_t> env_cache_bytes = env_bytes("VC_GRID_CACHE_BYTES");
         // 0 = byte budget off.
         size_t max_cache_bytes = env_cache_bytes.value_or(kDefaultCacheBytes);
         bool byte_budget = max_cache_bytes > 0;
         // The built-in budget never evicts below the old cap. Slices of a
         // large volume can be big enough (PHercParis4's 2.4 um grids run to
         // about 5 MiB each) that fewer than 512 of them fit in the default,
         // and the default must not hold less than the cache used to. An
         // explicit VC_GRID_CACHE_BYTES is taken at its word.
         size_t budget_floor_entries = env_cache_bytes ? 0 : kLegacyCacheEntries;
         // Entry cap. 512 without a byte budget. With one it becomes a backstop so
         // a volume of unusually tiny slices cannot grow the map without bound.
         size_t max_cache_entries =
             env_size("VC_GRID_CACHE_ENTRIES", byte_budget ? 65536 : kLegacyCacheEntries);
         mutable size_t cache_bytes = 0;
         // A store's caches (decoded polylines, bucket indices) keep growing
         // AFTER it is inserted (on hits), so the running total drifts low. It
         // is therefore re-summed from the stores themselves, both every
         // kResyncEveryInserts insertions and every kResyncEveryHits hits, so a
         // working set that is fully resident (no more insertions) is still
         // held to the budget.
         static constexpr uint64_t kResyncEveryInserts = 1024;
         static constexpr uint64_t kResyncEveryHits = 1ull << 16;
         mutable uint64_t inserts_since_resync = 0;
         mutable std::atomic<uint64_t> hits_since_resync{0};
         size_t eviction_sample_size = 10;
         // Seeded once. This used to be constructed -- 2.5 KiB of state,
         // seeded from std::random_device -- on every single eviction, while
         // holding the exclusive cache lock.
         mutable std::mt19937 eviction_rng{std::random_device{}()};
        
         mutable std::atomic<uint64_t> cache_hits{0};
         mutable std::atomic<uint64_t> cache_misses{0};
         mutable std::chrono::steady_clock::time_point last_stat_time = std::chrono::steady_clock::now();

         std::vector<std::string> plane_dirs = {"xy", "xz", "yz"};

         // Remote streaming (kNormalGridsRemoteMarker in base_path): base_path is
         // remote_url's place under a cache root, <root>/<scheme>/<host>/<path>, and
         // files missing there are downloaded by vc_reader's file cache under the
         // root's disk budget and free-space floor (VC3D's cache settings). A grid
         // the store does not have is remembered in grid_cache as a null entry.
         bool remote = false;
         std::string remote_url;
         mutable std::unique_ptr<vcr::sources::EncodedFiles> files;
         mutable std::atomic<uint64_t> fetch_failures{0};
         mutable std::mutex fetch_error_mutex;
         mutable std::string last_fetch_error;
         // Read-ahead: when a slice has to be fetched, its neighbours on the same plane (the
         // tracer's frontier reaches them next) are opened too, each as one plain blocking
         // open on its own background thread. No queue: a neighbour already cached, already
         // in flight, or over the in-flight limit is simply not started; the file cache's
         // per-file lock makes a tracer thread that needs one of them wait for that download.
         static constexpr int readahead_radius = 4;
         static constexpr int readahead_limit = 16;
         mutable std::mutex readahead_mutex;
         mutable std::condition_variable readahead_cv;
         mutable std::unordered_set<uint64_t> readahead_inflight;
         mutable int readahead_running = 0;

         pimpl(const std::string& path, int requested_level) : base_path(path) {
            load_remote_marker();
            if (!ensure_local_file("metadata.json")) {
                throw std::runtime_error(missing_file_error("metadata.json"));
            }
            metadata = nlohmann::json::parse(std::ifstream(fs::path(base_path) / "metadata.json"));
            multiscale = metadata.value("format", std::string()) == "normal-grid-multiscale";
            if (multiscale) {
                const int min_level = metadata.value("min-level", 0);
                const int max_level = metadata.value("max-level", 0);
                selected_level = std::clamp(requested_level, min_level, max_level);
                if (selected_level != requested_level) {
                    std::cerr << "warning: normal_grid_level=" << requested_level
                              << " is outside the levels " << min_level << ".." << max_level
                              << " available in " << base_path
                              << "; using level " << selected_level << std::endl;
                }

                nlohmann::json level_metadata;
                const std::string level_metadata_name =
                    "metadata.level" + std::to_string(selected_level) + ".json";
                const fs::path level_metadata_path = fs::path(base_path) / level_metadata_name;
                const bool level_present = ensure_local_file(level_metadata_name);
                if (level_present && fs::exists(level_metadata_path)) {
                    level_metadata = nlohmann::json::parse(std::ifstream(level_metadata_path));
                } else if (metadata.contains("source-metadata")) {
                    level_metadata = metadata["source-metadata"];
                } else if (remote && !level_present) {
                    throw std::runtime_error(missing_file_error(level_metadata_name));
                } else {
                    throw std::runtime_error("multiscale normal grids missing level metadata: " +
                                             level_metadata_path.string());
                }

                metadata = std::move(level_metadata);
                const int derived_scale = std::max(1, metadata.value("derived-scale", 1 << selected_level));
                coordinate_scale = 1.0 / static_cast<double>(derived_scale);
                sparse_volume = std::max(1, metadata.value("sparse-volume", 1));
                const double level_step = metadata.value("spiral-step", 20.0);
                output_spiral_step = level_step / coordinate_scale;
            } else {
                selected_level = 0;
                if (requested_level != 0) {
                    std::cerr << "warning: normal_grid_level=" << requested_level
                              << " ignored; store at " << base_path
                              << " is single-scale (no \"format\":\"normal-grid-multiscale\" in metadata.json)"
                              << "; using level 0. A multiscale store can be derived from a local copy with"
                              << " vc_gen_normalgrids pyramid -i <store> -o <multiscale store>" << std::endl;
                }
                sparse_volume = metadata.value("sparse-volume", 1);
                output_spiral_step = metadata.value("spiral-step", 20.0);
            }

        }

        ~pimpl() {
            std::unique_lock<std::mutex> lock(readahead_mutex);
            readahead_cv.wait(lock, [&] { return readahead_running == 0; });
        }

        static uint64_t slice_key(int plane_idx, int slice_idx) {
            return (static_cast<uint64_t>(static_cast<uint32_t>(plane_idx)) << 32) | static_cast<uint32_t>(slice_idx);
        }

        // Start background opens of the slices around (plane_idx, slice_idx) that are not cached yet.
        void read_ahead(int plane_idx, int slice_idx) const {
            std::error_code ec;
            std::lock_guard<std::mutex> lock(readahead_mutex);
            for (int distance = 1; distance <= readahead_radius; ++distance) {
                for (const int sign : {1, -1}) {
                    const int slice = slice_idx + sign * distance * sparse_volume;
                    if (slice < 0 || readahead_running >= readahead_limit) continue;
                    const uint64_t key = slice_key(plane_idx, slice);
                    if (readahead_inflight.count(key)) continue;
                    const std::string rel = relative_grid_path(plane_idx, slice);
                    if (fs::exists(fs::path(base_path) / rel, ec)) continue;
                    {
                        std::shared_lock<std::shared_mutex> cache(mutex);
                        if (grid_cache.count(cv::Vec2i(plane_idx, slice))) continue;  // known, present or absent
                    }
                    readahead_inflight.insert(key);
                    ++readahead_running;
                    std::thread([this, key, rel, plane_idx, slice] {
                        try {
                            (void)files->open(remote_url + "/" + rel);
                        } catch (const vcr::zarr::NotFound&) {
                            // The store does not have it: remember that, so nobody asks again.
                            std::unique_lock<std::shared_mutex> cache(mutex);
                            if (!grid_cache.count(cv::Vec2i(plane_idx, slice))) insert_locked(cv::Vec2i(plane_idx, slice), nullptr);
                        } catch (const std::exception&) {
                            // The tracer's own open reports failures.
                        }
                        std::lock_guard<std::mutex> done(readahead_mutex);
                        readahead_inflight.erase(key);
                        --readahead_running;
                        readahead_cv.notify_all();
                    }).detach();
                }
            }
        }

        // The cache root under which `dir` is `url`'s place, <root>/<scheme>/<host>/<path>
        // (vcr::zarr::decodedCachePath), so that files vc_reader caches for url/<rel> land at dir/<rel>.
        static fs::path streamingCacheRoot(const fs::path& dir, const std::string& url) {
            const fs::path place = vcr::zarr::decodedCachePath(fs::path(), url);
            auto root = fs::absolute(dir).lexically_normal();
            if (root.filename().empty()) root = root.parent_path();
            const std::vector<fs::path> parts(place.begin(), place.end());
            for (auto it = parts.rbegin(); it != parts.rend(); ++it) {
                if (root.filename() != *it) {
                    throw std::runtime_error("streaming normal grids for " + url + " must be cached at <root>/" +
                                             place.generic_string() + ", not at " + dir.string());
                }
                root = root.parent_path();
            }
            return root;
        }

        void load_remote_marker() {
            remote_url = normalGridsRemoteUrl(base_path).value_or(std::string());
            remote = !remote_url.empty();
            if (!remote) {
                return;
            }
            const fs::path root = streamingCacheRoot(base_path, remote_url);
            files = std::make_unique<vcr::sources::EncodedFiles>([root](const std::string& location) {
                auto options = vc::settings::remoteOpenOptions(root);
                options.access = vcr::zarr::resolveAccess(location);
                return options;
            });
        }

        // Build an intentional, actionable error message for a normal-grid file
        // that could not be made available locally. Distinguishes the remote-
        // streaming failure (fetch from remote_url failed) from a plain missing
        // local file so the caller can surface it instead of the generic
        // "Cannot open" thrown by Json::parse_file on a still-absent file.
        std::string missing_file_error(const std::string& rel) const {
            if (remote) {
                std::lock_guard<std::mutex> lock(fetch_error_mutex);
                return "Failed to fetch remote normal-grid file '" + rel +
                       "' from " + remote_url +
                       " (cached under " + base_path + ")" +
                       (last_fetch_error.empty() ? std::string(": the store does not have it")
                                                 : ": " + last_fetch_error);
            }
            return "normal-grid file not found: " +
                   (fs::path(base_path) / rel).string();
        }

        std::string relative_grid_path(int plane_idx, int slice_idx) const {
            char filename[64];
            snprintf(filename, sizeof(filename), "%06d.grid", slice_idx);
            std::string rel = plane_dirs[plane_idx];
            if (multiscale) {
                rel += "/" + std::to_string(selected_level);
            }
            rel += "/";
            rel += filename;
            return rel;
        }

        // Make base_path/rel available: present for a plain store; for a streaming store,
        // cached already or downloaded now by vc_reader (one download per file, concurrent
        // misses wait for it; budget and free-space floor apply). `pinned` keeps the
        // streamed file's descriptor, so eviction cannot take it before it is mapped.
        // False when the store does not have the file, or when fetching it failed: that
        // is counted, kept in last_fetch_error and reported on stderr once per message.
        bool ensure_local_file(const std::string& rel,
                               std::optional<vcr::sources::EncodedFiles::Opened>* pinned = nullptr,
                               bool* fetch_failed = nullptr) const {
            if (!remote) {
                std::error_code ec;
                return fs::exists(fs::path(base_path) / rel, ec);
            }
            try {
                auto opened = files->open(remote_url + "/" + rel);
                if (pinned) pinned->emplace(std::move(opened));
                return true;
            } catch (const vcr::zarr::NotFound&) {
                return false;
            } catch (const std::exception& e) {
                fetch_failures.fetch_add(1, std::memory_order_relaxed);
                if (fetch_failed) *fetch_failed = true;
                std::lock_guard<std::mutex> lock(fetch_error_mutex);
                if (last_fetch_error != e.what()) {
                    last_fetch_error = e.what();
                    std::cerr << "normal-grid fetch failed for " << rel << ": " << e.what() << std::endl;
                }
                return false;
            }
        }

        std::optional<GridQueryResult> query(const cv::Point3f& point, int plane_idx) const {

            float coord;
            switch (plane_idx) {
                case 0: coord = point.z * coordinate_scale; break; // XY plane
                case 1: coord = point.y * coordinate_scale; break; // XZ plane
                case 2: coord = point.x * coordinate_scale; break; // YZ plane
                default: return std::nullopt;
            }

            int slice_idx1 = static_cast<int>(coord / sparse_volume) * sparse_volume;
            int slice_idx2 = slice_idx1 + sparse_volume;

            double weight = (coord - slice_idx1) / sparse_volume;

            auto grid1 = get_grid(plane_idx, slice_idx1);
            auto grid2 = get_grid(plane_idx, slice_idx2);

            if (!grid1 || !grid2) {
                return std::nullopt;
            }

            return GridQueryResult{grid1, grid2, weight};
        }

        int nearest_slice_index(const cv::Point3f& point, int plane_idx) const {
            float coord;
            switch (plane_idx) {
                case 0: coord = point.z * coordinate_scale; break; // XY plane
                case 1: coord = point.y * coordinate_scale; break; // XZ plane
                case 2: coord = point.x * coordinate_scale; break; // YZ plane
                default: return -1;
            }
            return static_cast<int>(std::round(coord / sparse_volume)) * sparse_volume;
        }

        std::shared_ptr<const GridStore> query_nearest(const cv::Point3f& point, int plane_idx) const {
            const int slice_idx = nearest_slice_index(point, plane_idx);
            if (plane_idx < 0 || plane_idx > 2) return nullptr;
            return get_grid(plane_idx, slice_idx);
        }

        std::shared_ptr<const GridStore> get_grid(int plane_idx, int slice_idx,
                                                  bool* fetch_failed = nullptr) const {
            cv::Vec2i key(plane_idx, slice_idx);
            if (fetch_failed) *fetch_failed = false;

            // Use shared_lock for read-only cache lookup (hot path)
            {
                std::shared_ptr<GridStore> hit;
                bool found = false;
                {
                    std::shared_lock<std::shared_mutex> lock(mutex);
                    auto it = grid_cache.find(key);
                    if (it != grid_cache.end()) {
                        cache_hits++;
                        // Note: Removed generation update from hot path to avoid write contention
                        // LRU eviction will still work reasonably well without per-access updates
                        hit = it->second.grid_store;
                        if (fetch_failed) *fetch_failed = it->second.fetch_failed;
                        found = true;
                    }
                }
                if (found) {
                    if (byte_budget &&
                        hits_since_resync.fetch_add(1, std::memory_order_relaxed)
                            % kResyncEveryHits == kResyncEveryHits - 1) {
                        std::unique_lock<std::shared_mutex> lock(mutex);
                        resync_bytes_locked();
                        evict_to_budget_locked();
                    }
                    return hit;
                }
            }
 
            cache_misses++;
            const std::string rel = relative_grid_path(plane_idx, slice_idx);
            std::string grid_path = (fs::path(base_path) / rel).string();

            std::optional<vcr::sources::EncodedFiles::Opened> pinned;
            if (remote) {
                std::error_code ec;
                if (!fs::exists(fs::path(base_path) / rel, ec)) read_ahead(plane_idx, slice_idx);
            }
            bool failed = false;
            if (!ensure_local_file(rel, &pinned, &failed)) {
                std::unique_lock<std::shared_mutex> lock(mutex);
                insert_locked(key, nullptr);
                grid_cache.at(key).fetch_failed = failed;
                if (fetch_failed) *fetch_failed = failed;
                return nullptr;
            }
 
            auto grid_store = std::make_shared<GridStore>(grid_path);

            // if (plane_idx == 0) { // XY plane
            //     if (!grid_store->meta.contains("umbilicus_x") || !grid_store->meta.contains("umbilicus_y")) {
            //         throw std::runtime_error("Missing umbilicus metadata in " + grid_path);
            //     }
            //     if (std::isnan(grid_store->meta["umbilicus_x"].get<float>()) || std::isnan(grid_store->meta["umbilicus_y"].get<float>())) {
            //         throw std::runtime_error("NaN umbilicus metadata in " + grid_path);
            //     }
            // }

            {
                std::unique_lock<std::shared_mutex> lock(mutex);

                auto it = grid_cache.find(key);
                if (it != grid_cache.end()) {
                    // Another thread might have loaded it in the meantime
                    cache_hits++;
                    it->second.generation = ++generation_counter;
                    if (fetch_failed) *fetch_failed = it->second.fetch_failed;
                    return it->second.grid_store;
                }
 
                insert_locked(key, grid_store);

                if (byte_budget && ++inserts_since_resync >= kResyncEveryInserts) {
                    resync_bytes_locked();
                }
                evict_to_budget_locked();

                check_print_stats();
            }
            return grid_store;
        }

        // Caller must hold the exclusive lock.
        void insert_locked(const cv::Vec2i& key, std::shared_ptr<GridStore> store) const
        {
            // Only measured when a byte budget is on: residentBytes() walks the
            // store's cells, and the entry-cap mode does not need it.
            const size_t entry_bytes = (byte_budget && store) ? store->residentBytes() : 0;
            auto it = grid_cache.find(key);
            if (it != grid_cache.end()) {
                cache_bytes -= std::min(cache_bytes, it->second.bytes);
                it->second.grid_store = std::move(store);
                it->second.fetch_failed = false;
                it->second.generation = ++generation_counter;
                it->second.bytes = entry_bytes;
                cache_bytes += entry_bytes;
                return;
            }
            cache_keys.push_back(key);
            grid_cache.emplace(key,
                CacheEntry{std::move(store), ++generation_counter, cache_keys.size() - 1,
                           entry_bytes});
            cache_bytes += entry_bytes;
        }

        // Caller must hold the exclusive lock. Recompute every entry's charge
        // from the store itself (its decoded-polyline and bucket-index caches
        // grow after insertion; each store keeps running counts, so this is
        // one sum over the entries). O(entries), so it is called rarely.
        void resync_bytes_locked() const
        {
            inserts_since_resync = 0;
            size_t total = 0;
            for (auto& [k, e] : grid_cache) {
                (void)k;
                e.bytes = e.grid_store ? e.grid_store->residentBytes() : 0;
                total += e.bytes;
            }
            cache_bytes = total;
        }

        // Caller must hold the exclusive lock. Erases in O(1) by swapping the
        // victim's slot with the last key rather than searching cache_keys.
        void erase_locked(std::unordered_map<cv::Vec2i, CacheEntry>::iterator it) const
        {
            cache_bytes -= std::min(cache_bytes, it->second.bytes);
            const size_t slot = it->second.key_slot;
            const cv::Vec2i moved = cache_keys.back();
            cache_keys[slot] = moved;
            cache_keys.pop_back();
            if (moved != it->first) {
                grid_cache.at(moved).key_slot = slot;
            }
            grid_cache.erase(it);
        }

        // Caller must hold the exclusive lock. Same policy as before -- draw
        // eviction_sample_size keys uniformly at random and drop the one with
        // the oldest generation stamp -- but the sample is now drawn straight
        // from cache_keys, so it costs O(sample) instead of O(cache size).
        //
        // Evicting is always safe: the cache is transparent, so a dropped
        // store is reloaded from the same immutable .grid file on the next
        // miss. Eviction policy affects timing, never results -- provided
        // callers key anything they cache by slice (nearest_slice_index), not
        // by the GridStore object, which a reload replaces.
        bool evict_one_locked() const
        {
            if (cache_keys.empty()) {
                return false;
            }
            std::uniform_int_distribution<size_t> dist(0, cache_keys.size() - 1);
            auto victim = grid_cache.end();
            uint64_t min_generation = std::numeric_limits<uint64_t>::max();
            for (size_t i = 0; i < eviction_sample_size; ++i) {
                auto it = grid_cache.find(cache_keys[dist(eviction_rng)]);
                if (it != grid_cache.end() && it->second.generation < min_generation) {
                    min_generation = it->second.generation;
                    victim = it;
                }
            }
            if (victim == grid_cache.end()) {
                return false;
            }
            erase_locked(victim);
            return true;
        }

        // Caller must hold the exclusive lock. Evict until both the byte
        // budget and the entry backstop hold. Always keeps at least one entry,
        // and the byte budget alone never goes below budget_floor_entries.
        void evict_to_budget_locked() const
        {
            while (((byte_budget && cache_bytes > max_cache_bytes
                     && grid_cache.size() > budget_floor_entries)
                    || grid_cache.size() > max_cache_entries)
                   && grid_cache.size() > 1) {
                if (!evict_one_locked()) {
                    break;
                }
            }
        }

        NormalGridVolume::CacheStats cacheStats() const {
            NormalGridVolume::CacheStats stats;
            stats.gridHits = cache_hits.load(std::memory_order_relaxed);
            stats.gridMisses = cache_misses.load(std::memory_order_relaxed);
            stats.fetchFailures = fetch_failures.load(std::memory_order_relaxed);
            {
                std::lock_guard<std::mutex> lock(fetch_error_mutex);
                stats.lastFetchError = last_fetch_error;
            }

            std::shared_lock<std::shared_mutex> lock(mutex);
            stats.liveGridEntries = grid_cache.size();
            for (const auto& [key, entry] : grid_cache) {
                (void)key;
                if (!entry.grid_store) {
                    continue;
                }
                const auto grid_stats = entry.grid_store->cacheStats();
                stats.decodedPathHits += grid_stats.decodedPathHits;
                stats.decodedPathMisses += grid_stats.decodedPathMisses;
                stats.decodedPathEvictions += grid_stats.decodedPathEvictions;
                stats.decodedPathEntries += grid_stats.decodedPathEntries;
                stats.decodedPathBytes += grid_stats.decodedPathBytes;
                stats.bucketIndexEntries += grid_stats.bucketIndexEntries;
                stats.bucketIndexBytes += grid_stats.bucketIndexBytes;
            }
            return stats;
        }

        void resetCacheStats() const {
            cache_hits.store(0, std::memory_order_relaxed);
            cache_misses.store(0, std::memory_order_relaxed);
            last_stat_time = std::chrono::steady_clock::now();

            std::shared_lock<std::shared_mutex> lock(mutex);
            for (const auto& [key, entry] : grid_cache) {
                (void)key;
                if (entry.grid_store) {
                    entry.grid_store->resetCacheStats();
                }
            }
        }

        void check_print_stats() const {
            if (generation_counter % 1000 == 0) {
                auto now = std::chrono::steady_clock::now();
                auto diff = std::chrono::duration_cast<std::chrono::seconds>(now - last_stat_time);
                if (diff.count() >= 1) {
                    uint64_t hits = cache_hits.load();
                    uint64_t misses = cache_misses.load();
                    uint64_t total = hits + misses;
                    double hit_rate = (total == 0) ? 0.0 : (static_cast<double>(hits) / total) * 100.0;
                    if (hit_rate < 99.0)
                        std::cout << "[GridStore Cache] Hitrate Warning Triggered: Hits: " << hits << ", Misses: " << misses << ", Total: " << total << ", Hit Rate: " << std::fixed << std::setprecision(2) << hit_rate << "%" << std::endl;
                    last_stat_time = now;
                }
            }
        }
    };

    NormalGridVolume::NormalGridVolume(const std::string& path)
        : NormalGridVolume(path, 0) {}

    NormalGridVolume::NormalGridVolume(const std::string& path, int level)
        : pimpl_(std::make_unique<pimpl>(path, level)) {}
 
    std::optional<NormalGridVolume::GridQueryResult> NormalGridVolume::query(const cv::Point3f& point, int plane_idx) const {
        return pimpl_->query(point, plane_idx);
    }

    std::shared_ptr<const GridStore> NormalGridVolume::query_nearest(const cv::Point3f& point, int plane_idx) const {
        return pimpl_->query_nearest(point, plane_idx);
    }

    int NormalGridVolume::sliceSpacing() const {
        return pimpl_->sparse_volume;
    }

    int NormalGridVolume::nearest_slice_index(const cv::Point3f& point, int plane_idx) const {
        return pimpl_->nearest_slice_index(point, plane_idx);
    }

    std::shared_ptr<const GridStore> NormalGridVolume::get_grid(int plane_idx, int slice_idx,
                                                                bool* fetch_failed) const {
        return pimpl_->get_grid(plane_idx, slice_idx, fetch_failed);
    }

    NormalGridVolume::CacheStats NormalGridVolume::cacheStats() const {
        return pimpl_->cacheStats();
    }

    void NormalGridVolume::resetCacheStats() const {
        pimpl_->resetCacheStats();
    }

    double NormalGridVolume::coordinateScale() const {
        return pimpl_->coordinate_scale;
    }

    double NormalGridVolume::outputSpiralStep() const {
        return pimpl_->output_spiral_step;
    }

    int NormalGridVolume::level() const {
        return pimpl_->selected_level;
    }

    NormalGridVolume::~NormalGridVolume() = default;
    NormalGridVolume::NormalGridVolume(NormalGridVolume&&) noexcept = default;
    NormalGridVolume& NormalGridVolume::operator=(NormalGridVolume&&) noexcept = default;
    const nlohmann::json& NormalGridVolume::metadata() const {
        return pimpl_->metadata;
    }
std::optional<std::string> normalGridsRemoteUrl(const std::filesystem::path& dir)
{
    const fs::path marker = dir / kNormalGridsRemoteMarker;
    std::error_code ec;
    if (!fs::is_regular_file(marker, ec)) {
        return std::nullopt;
    }
    std::string url;
    try {
        url = nlohmann::json::parse(std::ifstream(marker)).value("url", std::string());
    } catch (const std::exception& e) {
        std::cerr << "Ignoring unreadable " << marker << ": " << e.what() << std::endl;
        return std::nullopt;
    }
    while (!url.empty() && url.back() == '/') {
        url.pop_back();
    }
    return url;
}

bool writeNormalGridsRemoteMarker(const std::filesystem::path& dir, const std::string& url)
{
    if (normalGridsRemoteUrl(dir) == url) {
        return true;
    }
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) {
        return false;
    }
    auto marker = nlohmann::json::object();
    marker["url"] = url;
    std::ofstream out(dir / kNormalGridsRemoteMarker, std::ios::trunc);
    out << marker.dump(2);
    out.close();
    return static_cast<bool>(out);
}

bool hasNormalGridFiles(const std::filesystem::path& dir)
{
    std::error_code ec;
    return fs::is_directory(dir / "xy", ec) && fs::is_directory(dir / "xz", ec) &&
           fs::is_directory(dir / "yz", ec) && fs::is_regular_file(dir / "metadata.json", ec);
}

namespace {

float pointSegmentDist(const cv::Point2f& p, const cv::Point2f& a, const cv::Point2f& b)
{
    const cv::Point2f ab = b - a;
    const float len2 = ab.dot(ab);
    float t = len2 > 0.f ? (p - a).dot(ab) / len2 : 0.f;
    t = std::clamp(t, 0.f, 1.f);
    const cv::Point2f d = p - (a + t * ab);
    return std::sqrt(d.dot(d));
}

} // namespace

cv::Mat_<float> sheetSupportDistance(const cv::Mat_<cv::Vec3f>& points,
                                     const NormalGridVolume& normal_grids,
                                     float max_dist,
                                     const cv::Mat_<uchar>& mask,
                                     std::string* error)
{
    cv::Mat_<float> out(points.rows, points.cols, max_dist);
    const double scale = normal_grids.coordinateScale();
    const bool use_mask = !mask.empty();
    const int spacing = normal_grids.sliceSpacing();
    const double spacing_vx = spacing / scale;
    std::atomic<bool> failed{false};
    std::string first_error;
    std::mutex error_mutex;
#pragma omp parallel for schedule(dynamic, 4)
    for (int r = 0; r < points.rows; ++r) {
        if (failed.load(std::memory_order_relaxed)) continue;
        // Nothing may leave an OpenMP region: a read error is recorded instead.
        try {
            for (int c = 0; c < points.cols; ++c) {
                if (use_mask && !mask(r, c)) continue;
                const cv::Vec3f& p = points(r, c);
                if (p[0] == -1.f) continue;
                const cv::Point3f point(p[0], p[1], p[2]);
                float best = max_dist;
                // The nearest slice that could not be read; it may hold a sheet nearer than `best`.
                float unread = max_dist;
                std::string unread_error;
                for (int plane = 0; plane < 3; ++plane) {
                    // The cell's coordinate across this plane, and its position in it.
                    const double across = (plane == 0 ? p[2] : plane == 1 ? p[1] : p[0]) * scale;
                    cv::Point2f q;
                    if (plane == 0) q = {p[0], p[1]};
                    else if (plane == 1) q = {p[0], p[2]};
                    else q = {p[1], p[2]};
                    q *= static_cast<float>(scale);
                    auto read_slice = [&](int slice) {
                        if (slice < 0) return;
                        const float offset = static_cast<float>(std::abs(across - slice) / scale);
                        if (offset >= best) return;
                        std::shared_ptr<const GridStore> grid;
                        bool fetch_failed = false;
                        std::string what = "fetch failed";
                        try {
                            grid = normal_grids.get_grid(plane, slice, &fetch_failed);
                        } catch (const std::exception& e) {
                            fetch_failed = true;
                            what = e.what();
                        }
                        if (!grid) {
                            if (fetch_failed && offset < unread) {
                                unread = offset;
                                unread_error = "plane " + std::to_string(plane) + " slice " +
                                               std::to_string(slice) + ": " + what;
                            }
                            return;
                        }
                        // In-plane distance that could still beat `best`, in grid units;
                        // the query rectangle covers it entirely, whole pixels outward.
                        const float reach = std::sqrt(best * best - offset * offset) * static_cast<float>(scale);
                        const int x0 = static_cast<int>(std::floor(q.x - reach));
                        const int y0 = static_cast<int>(std::floor(q.y - reach));
                        const int x1 = static_cast<int>(std::ceil(q.x + reach));
                        const int y1 = static_cast<int>(std::ceil(q.y + reach));
                        auto consider = [&](float in_plane_grid) {
                            const float in_plane = static_cast<float>(in_plane_grid / scale);
                            best = std::min(best, std::sqrt(in_plane * in_plane + offset * offset));
                        };
                        for (const auto& path : grid->get(cv::Rect(x0, y0, x1 - x0 + 1, y1 - y0 + 1))) {
                            if (!path || path->empty()) continue;
                            if (path->size() == 1) {
                                const cv::Point2f d = q - cv::Point2f((*path)[0]);
                                consider(std::sqrt(d.dot(d)));
                                continue;
                            }
                            for (size_t i = 0; i + 1 < path->size(); ++i) {
                                consider(pointSegmentDist(q, (*path)[i], (*path)[i + 1]));
                            }
                        }
                    };
                    const int nearest = normal_grids.nearest_slice_index(point, plane);
                    read_slice(nearest);
                    // The slices `step` away lie at least step - 0.5 spacings from the cell.
                    for (int step = 1; (step - 0.5) * spacing_vx < best; ++step) {
                        read_slice(nearest - step * spacing);
                        read_slice(nearest + step * spacing);
                    }
                }
                if (unread < best) throw std::runtime_error(unread_error);
                out(r, c) = best;
            }
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lock(error_mutex);
            if (!failed.exchange(true)) first_error = e.what();
        } catch (...) {
            std::lock_guard<std::mutex> lock(error_mutex);
            if (!failed.exchange(true)) first_error = "unknown error reading a normal-grid slice";
        }
    }
    if (error) {
        *error = failed ? first_error : std::string();
    } else if (failed) {
        throw std::runtime_error(first_error);
    }
    return out;
}

} // namespace vc::core::util
