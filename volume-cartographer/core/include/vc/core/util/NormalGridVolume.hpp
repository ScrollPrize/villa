#pragma once

#include <cstdint>
#include <string>
#include <memory>
#include <optional>
#include <filesystem>

#include <opencv2/core/types.hpp>
#include <nlohmann/json.hpp>

#include "vc/core/util/GridStore.hpp"

namespace vc::core::util {

    // Marker file inside a normal-grid directory that turns it into a streaming
    // cache: {"url": "<https prefix>"}. The directory must be the URL's place under
    // a cache root, <root>/<scheme>/<host>/<path> (vcr::zarr::decodedCachePath, as
    // VC3D lays it out); grid files missing locally are downloaded there by
    // vc_reader's file cache under that root's disk budget and free-space floor.
    inline constexpr const char* kNormalGridsRemoteMarker = "normal-grids-remote.json";

    // The URL a normal-grid directory's marker records (trailing slashes
    // trimmed); nullopt without a readable marker.
    [[nodiscard]] std::optional<std::string> normalGridsRemoteUrl(const std::filesystem::path& dir);
    // Make dir (created if needed) a streaming cache of `url`; a marker already
    // naming it is kept. False when the marker cannot be written.
    bool writeNormalGridsRemoteMarker(const std::filesystem::path& dir, const std::string& url);
    // dir holds a whole normal-grid store: metadata.json and the xy, xz and yz grids.
    [[nodiscard]] bool hasNormalGridFiles(const std::filesystem::path& dir);

    class NormalGridVolume {
    public:
        struct CacheStats {
            uint64_t gridHits = 0;
            uint64_t gridMisses = 0;
            size_t liveGridEntries = 0;
            uint64_t decodedPathHits = 0;
            uint64_t decodedPathMisses = 0;
            uint64_t decodedPathEvictions = 0;
            size_t decodedPathEntries = 0;
            size_t decodedPathBytes = 0;
            size_t bucketIndexEntries = 0;
            size_t bucketIndexBytes = 0;
            // Streaming stores: fetches that failed for a reason other than the
            // file not existing (network, low disk space), and the last such message.
            uint64_t fetchFailures = 0;
            std::string lastFetchError;
        };

        // How a streamed store's slices are read: as configured (range reads
        // when VC_NORMAL_GRID_RANGE_READS=1), or always whole, for a reader
        // that reads every path of the slices it visits, which range reads
        // cannot save anything for.
        enum class Reads { AsConfigured, Whole };

        explicit NormalGridVolume(const std::string& path);
        NormalGridVolume(const std::string& path, int level);
        NormalGridVolume(const std::string& path, Reads reads);
        NormalGridVolume(const std::string& path, int level, Reads reads);
        ~NormalGridVolume();
        NormalGridVolume(NormalGridVolume&&) noexcept;
        NormalGridVolume& operator=(NormalGridVolume&&) noexcept;

        struct GridQueryResult {
            std::shared_ptr<const GridStore> grid1;
            std::shared_ptr<const GridStore> grid2;
            double weight;
        };

        std::optional<GridQueryResult> query(const cv::Point3f& point, int plane_idx) const;
        std::shared_ptr<const GridStore> query_nearest(const cv::Point3f& point, int plane_idx) const;
        std::shared_ptr<const GridStore> get_grid(int plane_idx, int slice_idx) const;
        CacheStats cacheStats() const;
        void resetCacheStats() const;
        // With range reads, reads of slices that failed for good: a region that
        // could not be fetched, a slice that changed since it was first read,
        // or one read whole (it has no exact version) whose download failed.
        // The query answered with no paths then, and a caller must not take
        // that for an empty region: GrowPatch checks this before it saves a
        // patch, and the tools that publish results from normal grids check it
        // before they publish.
        uint64_t readFailures() const;
        // Whether slices are read a part at a time (range reads), so that
        // readFailures() can count failed reads.
        bool readsRanges() const;
        double coordinateScale() const;
        double outputSpiralStep() const;
        int level() const;

    public:
        const nlohmann::json& metadata() const;

    private:
        struct pimpl;
        std::unique_ptr<pimpl> pimpl_;
    };

} // namespace vc::core::util
