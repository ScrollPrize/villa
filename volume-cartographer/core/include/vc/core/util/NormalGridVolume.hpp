#pragma once

#include <cstdint>
#include <string>
#include <memory>
#include <optional>
#include <filesystem>

#include <opencv2/core/mat.hpp>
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
        // The slice query_nearest reads for this point (-1 for a bad plane).
        // A slice's grid is immutable, so (volume, plane, slice) identifies its
        // contents even when the cache evicts and reloads the GridStore.
        int nearest_slice_index(const cv::Point3f& point, int plane_idx) const;
        // Whether query_nearest asked for this slice and the store does not have
        // it (a failed read is not that: see readFailures()). vc_gen_normalgrids
        // writes a file for every slice, also for one without any sheet, so a
        // slice inside the volume is absent only from an incomplete store.
        bool isAbsentSlice(int plane_idx, int slice_idx) const;
        // Null when the store lacks the slice or fetching it failed; `fetch_failed`
        // tells the two apart, also for a failure cached earlier.
        std::shared_ptr<const GridStore> get_grid(int plane_idx, int slice_idx,
                                                  bool* fetch_failed = nullptr) const;
        CacheStats cacheStats() const;
        void resetCacheStats() const;
        // Reads of slices that failed for good, in either read mode: with
        // range reads, a region that could not be fetched, a slice that
        // changed since it was first read, or one read whole (it has no
        // exact version) whose download failed; and in the default
        // whole-file mode, a foreground download that exhausted its
        // retries. An absent slice (an initial HTTP 404) is not a failure
        // and leaves this count unchanged.
        // The query answered with no paths then, and a caller must not take
        // that for an empty region: GrowPatch checks this before it saves a
        // patch, and the tools that publish results from normal grids check it
        // before they publish.
        uint64_t readFailures() const;
        double coordinateScale() const;
        // Distance between the stored slices of a plane, in grid coordinates
        // (divide by coordinateScale() for voxels).
        int sliceSpacing() const;
        double outputSpiralStep() const;
        int level() const;

    public:
        const nlohmann::json& metadata() const;

    private:
        struct pimpl;
        std::unique_ptr<pimpl> pimpl_;
    };

// Distance, in voxels, from each valid cell to the nearest sheet line the
// normal grids hold in the stored slices within max_dist of it (the smallest
// over the XY, XZ and YZ planes; the distance includes the cell's offset from
// the slice). Small where the scan's surface prediction runs through the cell,
// large where it predicts nothing nearby (damage, cracks, gaps between wraps).
// Cells farther than max_dist, and invalid cells, get max_dist. Only cells
// with mask != 0 are measured when a mask is given.
// A slice that could not be read (a failed fetch, a damaged file) is not the
// same as a slice without sheets: when one lies nearer a cell than the
// distance found for it, `error` (if given) receives that failure, and the
// distances are then not meaningful. Without `error`, it is thrown after the loop.
cv::Mat_<float> sheetSupportDistance(const cv::Mat_<cv::Vec3f>& points,
                                     const NormalGridVolume& normal_grids,
                                     float max_dist = 16.f,
                                     const cv::Mat_<uchar>& mask = cv::Mat_<uchar>(),
                                     std::string* error = nullptr);

} // namespace vc::core::util
