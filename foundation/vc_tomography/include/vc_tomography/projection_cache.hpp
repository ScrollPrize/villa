#pragma once
// Persistent shared cache for detector ranges and processed, full-width projection rows.
// This is storage, independent of the CPU/CUDA backend used to process the rows.
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace vc_tomography {
namespace io::source { struct CacheAccess; }

struct ProjectionCacheStats {
    // Disk totals, shared by all processes. Registered data stays in its original files.
    std::uint64_t stored_bytes = 0, indexed_bytes = 0, indexed_files = 0;
    // Activity through this handle. Bypassed bytes were served without growing the cache.
    std::uint64_t hit_bytes = 0, fetched_bytes = 0, written_bytes = 0, bypassed_bytes = 0;
};

class ProjectionCache : public std::enable_shared_from_this<ProjectionCache> {
  public:
    // The limit counts new payloads. Neither a full cache nor a low disk evicts existing data.
    explicit ProjectionCache(const std::string& directory, bool offline = false,
                             std::uint64_t max_bytes = std::uint64_t{32} << 30,
                             std::uint64_t min_free_bytes = std::uint64_t{16} << 30);
    ~ProjectionCache();
    ProjectionCache(const ProjectionCache&) = delete;
    ProjectionCache& operator=(const ProjectionCache&) = delete;
    const std::string& directory() const;
    bool offline() const;
    bool read_only() const;  // an offline reader without write access to this directory
    ProjectionCacheStats stats() const;

    // Register an immutable sparse mirror whose _ranges.log contains full object keys
    // and half-open byte intervals. The registered prefix is a fixed snapshot, even online.
    std::size_t index_mirror(const std::string& url_prefix, const std::string& directory);

    // A key names ONE detector and processing recipe, including all calibration, filter
    // and boundary conditions. Every view uses its original frame number and physical
    // starting row. The same key may span many subsets, orders, heights and experiments.
    // Stored data is native contiguous float32 [frames, height, columns].
    std::vector<std::pair<std::string, int>> row_keys() const;  // (key, columns) in this cache
    void index_rows(const std::string& key, std::span<const std::int64_t> frames, std::span<const std::int32_t> row0,
                    int height, int columns, const std::string& file, std::int64_t data_offset = 0);
    // Returns false if new bytes could not be admitted within the configured budget.
    // Overlaps must match bit for bit. A conflicting batch is rejected atomically.
    bool store_rows(const std::string& key, std::span<const std::int64_t> frames, std::span<const std::int32_t> row0,
                    int height, int columns, std::span<const float> values);
    // One flag per frame. read_rows throws on a miss and never pads absent data.
    std::vector<std::uint8_t> contains_rows(const std::string& key, std::span<const std::int64_t> frames,
                                            std::span<const std::int32_t> row0, int height, int columns) const;
    void read_rows(const std::string& key, std::span<const std::int64_t> frames, std::span<const std::int32_t> row0,
                   int height, int columns, std::span<float> out) const;

    // Compute just the missing frame windows. Keep each window whole so filtering
    // and boundary conditions are identical to an uncached request. The callback
    // runs without a cache lock and may itself read the underlying projections.
    using ComputeRows = std::function<void(std::span<const std::int64_t>, std::span<const std::int32_t>, std::span<float>)>;
    void get_or_compute_rows(const std::string& key, std::span<const std::int64_t> frames, std::span<const std::int32_t> row0,
                             int height, int columns, std::span<float> out, const ComputeRows& compute);

  private:
    friend struct io::source::CacheAccess;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Configure before opening readers. nullptr restores ordinary uncached remote reads.
// By default VC_TOMOGRAPHY_PROJECTION_CACHE selects a directory for all native tools.
void set_projection_cache(std::shared_ptr<ProjectionCache> cache);
std::shared_ptr<ProjectionCache> projection_cache();

}  // namespace vc_tomography
