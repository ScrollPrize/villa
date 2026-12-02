#pragma once

#include <cstdint>
#include <functional>
#include <opencv2/core/types.hpp>
#include <vector>
#include <memory>
#include <nlohmann/json.hpp>

namespace vc::core::util {

class GridStore {
public:
    struct SaveOptions {
        bool verify_reload = true;
    };

    struct CacheStats {
        uint64_t decodedPathHits = 0;
        uint64_t decodedPathMisses = 0;
        uint64_t decodedPathEvictions = 0;
        size_t decodedPathEntries = 0;
        size_t decodedPathBytes = 0;
        // Bucket indices a mapped store has decoded so far. They are kept for
        // the store's lifetime, so both numbers only grow.
        size_t bucketIndexEntries = 0;
        size_t bucketIndexBytes = 0;
    };

    struct QueryScratch {
        std::vector<size_t> ids;
        std::vector<std::shared_ptr<std::vector<cv::Point>>> results;
    };

    GridStore(const cv::Rect& bounds, int cell_size);
    explicit GridStore(const std::string& path);
    ~GridStore();

    void add(const std::vector<cv::Point>& points);
    std::vector<std::shared_ptr<std::vector<cv::Point>>> get(const cv::Rect& query_rect) const;
    std::vector<std::shared_ptr<std::vector<cv::Point>>> get(const cv::Point2f& center, float radius) const;
    // A query result that callers can share: the paths of get(center, radius), in
    // the same order, and the bounding boxes of their points in runs of kSpan
    // segments, so that a caller can pass over the parts of a long path that lie
    // far from its place. The spans are in path order, and a span covers the
    // segments [begin, end) of its path, that is its points [begin, end].
    struct QueryPaths {
        static constexpr uint32_t kSpan = 16;
        struct Span {
            float min_x, min_y, max_x, max_y;
            uint32_t path;
            uint32_t begin;
            uint32_t end;
        };
        std::vector<std::shared_ptr<std::vector<cv::Point>>> paths;
        std::vector<Span> spans;
    };
    // For a mapped (read-only) store a query result depends only on the range of
    // buckets that the query rectangle covers, so the store keeps its last few
    // results by bucket range and returns them again without a new bucket walk,
    // sort and per-path lookup. Thread-safe.
    std::shared_ptr<const QueryPaths> getShared(const cv::Point2f& center, float radius) const;
    void forEach(const cv::Rect& query_rect,
                 QueryScratch& scratch,
                 const std::function<void(const std::shared_ptr<std::vector<cv::Point>>&)>& visitor) const;
    std::vector<std::shared_ptr<std::vector<cv::Point>>> get_all() const;
    cv::Size size() const;
    size_t get_memory_usage() const;
    // Bytes this store is charged by the byte-budgeted cache in
    // NormalGridVolume: the size of the .grid file it maps, plus what it has
    // put on the heap -- the polylines it has decoded, the bucket indices it
    // has decoded and, for v1/v2 files, its bucket descriptors. Both caches
    // grow as the store is used; each keeps a running byte count, so for a
    // mapped store this is O(1).
    size_t residentBytes() const;
    size_t numSegments() const;
    size_t numNonEmptyBuckets() const;
    CacheStats cacheStats() const;
    void resetCacheStats() const;

    nlohmann::json meta;

    void save(const std::string& path, const SaveOptions& options) const;
    void save(const std::string& path) const;
    void load_mmap(const std::string& path);

private:
    friend class LineSegList;
    class GridStoreImpl;
    std::unique_ptr<GridStoreImpl> pimpl_;
};

}
