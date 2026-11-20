#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <nlohmann/json.hpp>

#include <vc_reader/zarr.hpp>

#include "vc/core/util/VolumeCaches.hpp"

#include <atomic>


class Volume
{
public:
    // Static flag to skip zarr shape validation against meta.json
    static inline std::atomic<bool> skipShapeCheck{false};

    Volume() = delete;

    explicit Volume(std::filesystem::path path);
    struct RemoteConstructTag {};
    Volume(std::filesystem::path path, RemoteConstructTag);

    ~Volume() noexcept;


    static std::shared_ptr<Volume> New(std::filesystem::path path);

    // Open an existing local volume and apply metadata (uuid, voxelsize, name)
    // over its meta.json, as NewFromUrl does for a remote volume.
    static std::shared_ptr<Volume> New(std::filesystem::path path,
                                       const nlohmann::json& metadata);

    // Create a Volume backed by a remote zarr store. Access is
    // vcr::zarr::resolveAccess: public Open Data is read anonymously; another
    // s3:// bucket (or S3 virtual-host URL) is signed with the AWS credentials of
    // the environment and ~/.aws when there are any and discoverAwsCredentials is
    // true; false forces anonymous requests. Remote chunks are always persisted
    // beneath the remote cache root of the process caches.
    static std::shared_ptr<Volume> NewFromUrl(
        const std::string& url,
        const nlohmann::json& metadata = {},
        bool discoverAwsCredentials = true);

    [[nodiscard]] bool isRemote() const noexcept { return isRemote_; }
    [[nodiscard]] std::string id() const;
    [[nodiscard]] std::string name() const;
    // Named scalar views share the source/coordinate frame, but have distinct
    // display IDs. Channel zero retains the original ID for saved projects.
    [[nodiscard]] std::shared_ptr<Volume> channelView(std::int64_t channel, const std::string& name) const;
    [[nodiscard]] std::optional<std::int64_t> channel() const noexcept { return channel_; }
    [[nodiscard]] std::optional<std::int64_t> channelCount() const noexcept { return channelCount_; }
    [[nodiscard]] std::string sourceVolumeId() const { return sourceVolumeId_.empty() ? id() : sourceVolumeId_; }
    [[nodiscard]] const nlohmann::json& metadata() const noexcept { return metadata_; }
    [[nodiscard]] const std::string& remoteUrl() const noexcept { return remoteUrl_; }
    [[nodiscard]] const std::string& remoteLocator() const noexcept { return remoteLocator_; }
    // The disk cache root of a remote volume (its caches' root); empty for a local one.
    [[nodiscard]] std::filesystem::path remoteCacheRoot() const;
    // Source identity before project/catalog metadata overrides: annotation IDs
    // and working levels do not rename disk caches.
    [[nodiscard]] std::filesystem::path remotePersistentCachePath() const;
    [[nodiscard]] std::filesystem::path path() const noexcept { return path_; }

    // Where vc_reader opens this volume's source: the local path or remote URL
    // (s3:// for signed S3). Working level L is physical pyramid level
    // L + baseScaleLevel().
    [[nodiscard]] std::string sourceLocation() const;
    // The options every read of this volume's chunks opens it with: the
    // volume's caches (the shared memory cache; for a remote volume the disk
    // cache directory, VC's remote settings and the VC3D cache folder) and its
    // credentials. Readers add nothing cache-related: the memory cache is the
    // one every other reader of volume data uses.
    [[nodiscard]] vcr::zarr::OpenOptions sourceOpenOptions() const;
    // The same without the memory cache, for metadata and for reads that must
    // not keep their chunks (see vc::VolumeCaches::uncachedOpenOptions).
    [[nodiscard]] vcr::zarr::OpenOptions uncachedSourceOpenOptions() const;

    // The cache infrastructure this volume reads through: the process caches
    // from construction.
    [[nodiscard]] const std::shared_ptr<vc::VolumeCaches>& caches() const noexcept { return caches_; }
    // =====================================================================
    // WARNING: DETACHES THIS VOLUME FROM THE SHARED CACHES.
    // Afterwards its chunks are read through `detached`
    // (vc::VolumeCaches::detached) and nothing the process already decoded is
    // reused. Only for tests that count reads and benchmarks of cold reads;
    // application and tool code never calls this.
    // =====================================================================
    void detachCaches(std::shared_ptr<vc::VolumeCaches> detached);

    [[nodiscard]] int sliceWidth() const noexcept;
    [[nodiscard]] int sliceHeight() const noexcept;
    [[nodiscard]] int numSlices() const noexcept;
    // Zarr/storage order: [z, y, x] = [slices, height, width].
    [[nodiscard]] std::array<int, 3> shape() const noexcept;
    // Coordinate/UI order: [x, y, z] = [width, height, slices].
    [[nodiscard]] std::array<int, 3> shapeXyz() const noexcept;
    [[nodiscard]] double voxelSize() const;

    // The working level: the source pyramid level this volume opened as its
    // level 0 (a remote locator's #vc-base-scale=N), so one voxel is 2^N
    // source voxels. The volume keeps its ID at every working level.
    [[nodiscard]] int baseScaleLevel() const noexcept { return baseScaleLevel_; }
    [[nodiscard]] bool hasExplicitVoxelSizeOverride() const noexcept
    {
        return hasExplicitVoxelSizeOverride_;
    }

protected:
    std::filesystem::path path_;
    nlohmann::json metadata_;
    bool metadataAutoGenerated_{false};

    int _width{0};
    int _height{0};
    int _slices{0};

    // Lists the local levels, fills in missing dimensions and checks the shapes.
    void resolveLevelShapes();

    void loadMetadata();

    // Remote volume state
    bool isRemote_ = false;
    std::string remoteUrl_;
    std::string remoteLocator_;
    std::string remoteSourceCacheId_;  // the cache of the physical (not rebased) pyramid
    int baseScaleLevel_ = 0;
    bool hasExplicitVoxelSizeOverride_ = false;
    std::optional<std::int64_t> channel_, channelCount_;
    std::string sourceVolumeId_;
    vcr::zarr::Access remoteAccess_;
    std::shared_ptr<vc::VolumeCaches> caches_ = vc::VolumeCaches::process();
};
