#pragma once

#include <cstdint>
#include <functional>
#include <opencv2/core/types.hpp>
#include <vector>
#include <memory>
#include <nlohmann/json.hpp>

namespace vc::core::util {

class RemoteGridFile;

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
        // Bucket indices a legacy v1/v2 mapped store has decoded so far. They
        // are kept for the store's lifetime, so both numbers only grow. v3
        // stores read bucket indices directly from mmap and keep both at 0.
        size_t bucketIndexEntries = 0;
        size_t bucketIndexBytes = 0;
    };

    struct QueryScratch {
        std::vector<size_t> ids;
        std::vector<std::shared_ptr<std::vector<cv::Point>>> results;
    };

    GridStore(const cv::Rect& bounds, int cell_size);
    explicit GridStore(const std::string& path);
    // A read-only store over a remote file read a part at a time: each query
    // first fetches what its region needs (see RemoteGridFile). Its `meta` is
    // not read. The store reads one version of the file only (the one the
    // RemoteGridFile is pinned to). When a region cannot be fetched (after a
    // retry), or the file is no longer that version, the failure is reported
    // (`events.failed` is called) and the region reads as empty; a later
    // query tries again. generation() changes on each failed read.
    struct RemoteEvents {
        std::function<void()> failed;
    };
    explicit GridStore(std::shared_ptr<RemoteGridFile> remote, RemoteEvents events = {});
    ~GridStore();

    void add(const std::vector<cv::Point>& points);
    std::vector<std::shared_ptr<std::vector<cv::Point>>> get(const cv::Rect& query_rect) const;
    // As get(query_rect); `read_failed` tells whether this query's own read
    // failed (a remote store's region that could not be fetched: its paths
    // are then missing from the answer), whatever other queries meet.
    std::vector<std::shared_ptr<std::vector<cv::Point>>> get(const cv::Rect& query_rect, bool* read_failed) const;
    std::vector<std::shared_ptr<std::vector<cv::Point>>> get(const cv::Point2f& center, float radius) const;
    void forEach(const cv::Rect& query_rect,
                 QueryScratch& scratch,
                 const std::function<void(const std::shared_ptr<std::vector<cv::Point>>&)>& visitor) const;
    std::vector<std::shared_ptr<std::vector<cv::Point>>> get_all() const;
    cv::Size size() const;
    size_t get_memory_usage() const;
    // Bytes this store is charged by the byte-budgeted cache in
    // NormalGridVolume: the size of the .grid file it maps, plus what it has
    // put on the heap -- the polylines it has decoded and, for legacy v1/v2
    // files, the bucket indices it has decoded and its bucket descriptors.
    // v3 stores read bucket indices directly from mmap. Both caches keep a
    // running byte count, so for a mapped store this is O(1).
    size_t residentBytes() const;
    // Bytes held in memory for a store read a part at a time (0 for others).
    size_t remoteResidentBytes() const;
    size_t numSegments() const;
    size_t numNonEmptyBuckets() const;
    // Changes when what this store answers may have changed (see the remote
    // constructor); constant for other stores. A caller that keeps results
    // reads it before its query and keeps them only while it is unchanged.
    uint64_t generation() const;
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
