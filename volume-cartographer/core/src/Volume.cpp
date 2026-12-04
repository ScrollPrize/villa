#include "vc/core/types/Volume.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <iomanip>
#include <optional>
#include <sstream>
#include <stdexcept>

#include "vc/core/util/LoadJson.hpp"
#include "vc/core/util/Logging.hpp"
#include "vc/core/util/RemoteUrl.hpp"
#include "vc/core/util/RemoteCacheSettings.hpp"
#include "vc/core/util/StableHash.hpp"
#include "vc_reader/zarr.hpp"
#include "vc_reader/zarr_metadata.hpp"

static const std::filesystem::path METADATA_FILE = "meta.json";
static const std::filesystem::path METADATA_FILE_ALT = "metadata.json";

namespace
{

// Record the voxel size resolved from the store's document. When there is
// none, say so: a volume without one reports 0, and every physical measurement
// derived from it -- surface areas, the min_area_cm gate, the scale bar --
// silently becomes 0 too (#1603).
void applyResolvedVoxelSize(nlohmann::json& metadata,
                            std::optional<double> resolved,
                            const std::string& description)
{
    if (resolved) {
        metadata["voxelsize"] = *resolved;
        return;
    }
    if (vc::json::number_or(metadata, "voxelsize", 0.0) > 0.0) {
        return;
    }
    Logger()->warn(
        "volume '{}': no voxel size in its store metadata, so physical measurements "
        "are unavailable for it",
        description);
}

// The first sidecar document a store has (meta.json, then metadata.json, as vc_reader read
// them), with `scan` flattened into its root and `format` defaulting to zarr.
std::optional<nlohmann::json> sidecarDocument(const vcr::zarr::StoreMetadata& store)
{
    for (const auto& name : {METADATA_FILE.string(), METADATA_FILE_ALT.string()}) {
        const auto document = store.documents.find(name);
        if (document == store.documents.end() || !document->is_object())
            continue;
        auto json = *document;
        if (json.contains("scan") && json["scan"].is_object())
            json.update(json["scan"]);
        if (!json.contains("format"))
            json["format"] = "zarr";
        return json;
    }
    return std::nullopt;
}

std::string normalizeLocalVolumePathForId(const std::filesystem::path& path)
{
    return std::filesystem::absolute(path).lexically_normal().string();
}

std::string deriveLocalVolumeName(const std::filesystem::path& path)
{
    const auto filename = path.filename().string();
    if (!filename.empty() &&
        std::all_of(filename.begin(), filename.end(), [](unsigned char c) {
            return std::isdigit(c) != 0;
        })) {
        const auto parentName = path.parent_path().filename().string();
        if (!parentName.empty())
            return parentName;
    }
    return filename.empty() ? std::string("volume") : filename;
}

std::string deriveLocalVolumeId(const std::filesystem::path& path)
{
    const std::string name = deriveLocalVolumeName(path);
    const std::string normalized = normalizeLocalVolumePathForId(path);
    const auto hash = vc::fnv1a(std::string_view(normalized));
    std::ostringstream out;
    out << name << "-" << std::hex << std::nouppercase << std::setw(16)
        << std::setfill('0') << hash;
    return out.str();
}

// The level-0 extent a level's shape stands for along one axis, and the shape a level
// has for a level-0 extent, from where the pyramid places the level (any scale, not only
// powers of two).
int baseExtent(int shape, double scale)
{
    return static_cast<int>(std::llround(static_cast<double>(shape) * scale));
}

int levelExtent(int base, double scale)
{
    return static_cast<int>(std::ceil(static_cast<double>(base) / scale));
}

bool paddedShapeOK(long long actual, long long expected, int padMultiple)
{
    const long long maxPad = std::max(1, padMultiple);
    return actual >= expected && actual - expected < maxPad;
}

// The signed form of an S3 URL.
std::string signedS3Location(const std::string& url)
{
    auto location = vcr::zarr::s3Location(url);
    if (!location)
        throw std::runtime_error("signed requests need an S3 virtual-host URL: " + url);
    return std::move(*location);
}

std::array<int, 3> shape3(const vcr::Index& shape, const std::string& description)
{
    if (shape.size() != 3 && shape.size() != 4)
        throw std::runtime_error("zarr array must be ZYX or CZYX: " + description);
    const auto first = shape.size() - 3;
    return {static_cast<int>(shape[first]), static_cast<int>(shape[first + 1]), static_cast<int>(shape[first + 2])};
}

// One physical level per level number (absent numbers are not present): its shape and
// chunks (ZYX) and where the pyramid places it relative to level 0.
struct PhysicalLevel {
    bool present = false;
    std::array<int, 3> shape{}, chunks{};
    vcr::zarr::LevelPlacement placement;
};

std::vector<PhysicalLevel> physicalLevels(const std::vector<vcr::zarr::PyramidLevelInfo>& levels,
                                          const std::string& description)
{
    std::vector<PhysicalLevel> out;
    for (const auto& level : levels) {
        if (level.meta.dtype != levels.front().meta.dtype)
            throw std::runtime_error("levels of " + description + " have different dtypes");
        if (level.meta.shape.size() != levels.front().meta.shape.size() ||
            (level.meta.shape.size() == 4 && level.meta.shape[0] != levels.front().meta.shape[0]))
            throw std::runtime_error("levels of " + description + " have different channel layouts");
        if (out.size() <= static_cast<std::size_t>(level.level))
            out.resize(static_cast<std::size_t>(level.level) + 1);
        auto& entry = out[static_cast<std::size_t>(level.level)];
        entry.present = true;
        entry.shape = shape3(level.meta.shape, description);
        entry.chunks = shape3(level.meta.chunks, description);
        entry.placement = level.placement;
    }
    return out;
}

// A working level is the coarse end of a gapless pyramid with one fill value, each level
// shaped as its placement says, within storage-chunk padding.
void validateWorkingLevel(const std::vector<vcr::zarr::PyramidLevelInfo>& levels, int base, const std::string& description)
{
    for (std::size_t index = 0; index < levels.size(); ++index) {
        if (levels[index].level != static_cast<int>(index))
            throw std::runtime_error("VC pyramid numeric groups contain a gap at /" + std::to_string(index) +
                                     " of " + description);
        for (std::size_t axis = 0; axis < 3; ++axis) {
            const auto first = shape3(levels.front().meta.shape, description)[axis];
            if (!paddedShapeOK(shape3(levels[index].meta.shape, description)[axis],
                               levelExtent(first, levels[index].placement.scale[axis]),
                               shape3(levels[index].meta.chunks, description)[axis]))
                throw std::runtime_error("VC pyramid group /" + std::to_string(index) +
                                         " shape is not the downscale of /0 its placement declares, within storage-chunk padding tolerance");
        }
    }
    if (base >= static_cast<int>(levels.size()))
        throw std::runtime_error("requested VC pyramid base group /" + std::to_string(base) + " is unavailable");
    for (std::size_t index = static_cast<std::size_t>(base); index < levels.size(); ++index)
        if (levels[index].meta.fill != levels[static_cast<std::size_t>(base)].meta.fill)
            throw std::runtime_error("VC pyramid retained groups must have one consistent fill value");
}

} // namespace

Volume::Volume(std::filesystem::path path) : path_(std::move(path))
{
    loadMetadata();

    _width = metadata_["width"].get<int>();
    _height = metadata_["height"].get<int>();
    _slices = metadata_["slices"].get<int>();

    resolveLevelShapes();
}

Volume::Volume(std::filesystem::path path, RemoteConstructTag) : path_(std::move(path)) {}

Volume::~Volume() noexcept = default;

void Volume::loadMetadata()
{
    metadataAutoGenerated_ = false;

    // What a store that does not say otherwise is: named after its folder, with
    // its dimensions read from its levels (resolveLevelShapes).
    nlohmann::json derived;
    derived["uuid"] = deriveLocalVolumeId(path_);
    derived["name"] = deriveLocalVolumeName(path_);
    derived["type"] = "vol";
    derived["format"] = "zarr";
    derived["width"] = 0;
    derived["height"] = 0;
    derived["slices"] = 0;
    derived["voxelsize"] = double{};
    derived["min"] = double{};
    derived["max"] = double{};

    auto metaPath = path_ / METADATA_FILE;
    if (!std::filesystem::exists(metaPath))
        metaPath = path_ / METADATA_FILE_ALT;
    if (!std::filesystem::exists(metaPath)) {
        metadata_ = std::move(derived);
        metadataAutoGenerated_ = true;
        return;
    }
    // The store's documents, merged by vc_reader (voxel size from whichever states it).
    const auto store = vcr::zarr::volumeMetadata(path_.string(), {});
    const auto document = sidecarDocument(store);
    if (!document)  // present, so vc_reader could not parse it
        throw std::runtime_error("malformed volume metadata: " + metaPath.string());
    if (!document->contains("type")) {
        // A sidecar of the store itself, not a VC volume document (a remote
        // volume's is read the same way): what it states, the rest derived.
        metadata_ = std::move(derived);
        metadata_.update(*document);
        if (!metadata_["voxelsize"].is_number())
            metadata_["voxelsize"] = double{};
        applyResolvedVoxelSize(metadata_, store.voxelSizeUm, metaPath.string());
        metadataAutoGenerated_ = true;
        return;
    }
    metadata_ = *document;
    applyResolvedVoxelSize(metadata_, store.voxelSizeUm, metaPath.string());
    vc::json::require_type(metadata_, "type", "vol", metaPath.string());
    vc::json::require_fields(metadata_, {"uuid", "width", "height", "slices"}, metaPath.string());
}

std::string Volume::id() const
{
    return metadata_["uuid"].get<std::string>();
}

std::string Volume::name() const
{
    return metadata_["name"].get<std::string>();
}

std::shared_ptr<Volume> Volume::channelView(std::int64_t channel, const std::string& label) const
{
    if (!channelCount_ || channel < 0 || channel >= *channelCount_ || label.empty())
        throw std::invalid_argument("invalid named volume channel");
    if (channel_)
        throw std::invalid_argument("create channel views from the source volume, not another view");
    auto view = std::make_shared<Volume>(*this);
    view->channel_ = channel;
    view->sourceVolumeId_ = id();
    view->metadata_["uuid"] = id() + (channel ? "-channel-" + std::to_string(channel) : "");
    view->metadata_["name"] = name() + " / " + label;
    return view;
}

void Volume::resolveLevelShapes()
{
    if (!metadata_.contains("format") || metadata_["format"].get<std::string>() != "zarr")
        return;

    const auto levels = vcr::zarr::pyramidLevels(path_.string(), {});
    if (levels.empty()) {
        throw std::runtime_error("no physical zarr dataset directories found in " + path_.string());
    }
    const auto physical = physicalLevels(levels, path_.string());
    if (levels.front().meta.shape.size() == 4)
        channelCount_ = levels.front().meta.shape[0];

    if (metadataAutoGenerated_) {
        bool hasReference = false;
        int baseSlices = 0;
        int baseHeight = 0;
        int baseWidth = 0;

        for (size_t level = 0; level < physical.size(); ++level) {
            if (!physical[level].present)
                continue;
            const auto& shape = physical[level].shape;
            const auto& scale = physical[level].placement.scale;
            const int levelInt = static_cast<int>(level);

            if (!hasReference) {
                baseSlices = baseExtent(shape[0], scale[0]);
                baseHeight = baseExtent(shape[1], scale[1]);
                baseWidth = baseExtent(shape[2], scale[2]);
                hasReference = true;
            }

            const int expectedSlices = levelExtent(baseSlices, scale[0]);
            const int expectedHeight = levelExtent(baseHeight, scale[1]);
            const int expectedWidth = levelExtent(baseWidth, scale[2]);

            // The padding a level's shape may have over its downscaled dimensions.
            const auto& storageChunkShape = physical[level].chunks;
            if (!paddedShapeOK(shape[0], expectedSlices, storageChunkShape[0]) ||
                !paddedShapeOK(shape[1], expectedHeight, storageChunkShape[1]) ||
                !paddedShapeOK(shape[2], expectedWidth, storageChunkShape[2])) {
                throw std::runtime_error(
                    "zarr level " + std::to_string(levelInt) + " shape [z,y,x]=("
                    + std::to_string(shape[0]) + ", " + std::to_string(shape[1]) + ", " + std::to_string(shape[2])
                    + ") does not match synthesized dimensions from first found scale (slices=" + std::to_string(baseSlices)
                    + ", height=" + std::to_string(baseHeight) + ", width=" + std::to_string(baseWidth)
                    + ") in " + path_.string());
            }
        }

        _slices = baseSlices;
        _height = baseHeight;
        _width = baseWidth;
        metadata_["slices"] = _slices;
        metadata_["height"] = _height;
        metadata_["width"] = _width;
    }

    // Verify each existing level shape against meta.json dimensions and level downscale.
    // zarr shape is [z, y, x] = [slices, height, width]
    if (!skipShapeCheck) {
        bool hasAnyPhysicalScale = false;
        for (size_t level = 0; level < physical.size(); ++level) {
            if (!physical[level].present)
                continue;
            hasAnyPhysicalScale = true;
            const auto& shape = physical[level].shape;
            const auto& scale = physical[level].placement.scale;

            const int expectedSlices = levelExtent(_slices, scale[0]);
            const int expectedHeight = levelExtent(_height, scale[1]);
            const int expectedWidth = levelExtent(_width, scale[2]);

            const auto& storageChunkShape = physical[level].chunks;
            if (!paddedShapeOK(shape[0], expectedSlices, storageChunkShape[0]) ||
                !paddedShapeOK(shape[1], expectedHeight, storageChunkShape[1]) ||
                !paddedShapeOK(shape[2], expectedWidth, storageChunkShape[2])) {
                throw std::runtime_error(
                    "zarr level " + std::to_string(level) + " shape [z,y,x]=("
                    + std::to_string(shape[0]) + ", " + std::to_string(shape[1]) + ", " + std::to_string(shape[2])
                    + ") does not match expected downscaled meta.json dimensions (slices=" + std::to_string(expectedSlices)
                    + ", height=" + std::to_string(expectedHeight) + ", width=" + std::to_string(expectedWidth)
                    + ") in " + path_.string());
            }
        }
        if (!hasAnyPhysicalScale)
            throw std::runtime_error("no physical zarr dataset directories found in " + path_.string());
    }
}

std::shared_ptr<Volume> Volume::Open(const std::string& location)
{
    return vcr::zarr::isRemote(location) ? NewFromUrl(location) : New(std::filesystem::path(location));
}

vcr::zarr::OpenedArray Volume::OpenLevel(const std::string& levelLocation)
{
    auto location = levelLocation;
    while (location.size() > 1 && location.back() == '/')
        location.pop_back();
    const auto slash = location.rfind('/');
    const auto name = slash == std::string::npos ? location : location.substr(slash + 1);
    if (slash == std::string::npos || name.empty() ||
        !std::all_of(name.begin(), name.end(), [](unsigned char c) { return std::isdigit(c) != 0; }))
        throw std::invalid_argument("not the location of a volume level (volume/<level>): " + levelLocation);
    return Open(location.substr(0, slash))->openPhysicalLevel(std::stoi(name));
}

std::shared_ptr<Volume> Volume::New(std::filesystem::path path)
{
    return std::make_shared<Volume>(std::move(path));
}

std::shared_ptr<Volume> Volume::New(std::filesystem::path path,
                                    const nlohmann::json& metadata)
{
    auto volume = std::make_shared<Volume>(std::move(path));
    if (metadata.is_object()) {
        if (metadata.contains("voxelsize") && metadata["voxelsize"].is_number()) {
            const double value = metadata["voxelsize"].get<double>();
            volume->hasExplicitVoxelSizeOverride_ = std::isfinite(value) && value > 0.0;
        }
        volume->metadata_.update(metadata);
        volume->metadata_["width"] = volume->_width;
        volume->metadata_["height"] = volume->_height;
        volume->metadata_["slices"] = volume->_slices;
    }
    return volume;
}

std::shared_ptr<Volume> Volume::NewFromUrl(
    const std::string& url,
    const nlohmann::json& metadata,
    bool discoverAwsCredentials)
{
    const auto spec = vc::parseRemoteVolumeSpec(url);
    const std::string& remoteUrl = spec.sourceUrl;

    // Public Open Data is anonymous; another S3 bucket is signed with the environment's
    // credentials when there are any (vcr::zarr::resolveAccess). Requests to a signed
    // source go to its s3:// form.
    const auto access = vcr::zarr::resolveAccess(
        spec.useAwsSigv4 ? signedS3Location(remoteUrl) : remoteUrl,
        discoverAwsCredentials ? vcr::zarr::AuthMode::Auto : vcr::zarr::AuthMode::Anonymous);
    // VC's cache root, byte limit, floor and parallelism apply from the first metadata read.
    auto openOptions = vc::settings::uncachedVolumeOpenOptions(true);
    openOptions.access = access;
    const auto allLevels = vcr::zarr::pyramidLevels(
        access.kind == vcr::zarr::Access::Kind::Anonymous ? remoteUrl : signedS3Location(remoteUrl), openOptions);
    if (allLevels.empty())
        throw std::runtime_error("No zarr levels found at " + remoteUrl);
    if (spec.baseScaleLevel > 0)
        validateWorkingLevel(allLevels, spec.baseScaleLevel, remoteUrl);
    auto physical = physicalLevels(allLevels, remoteUrl);
    // A working level's voxels are its level 0: drop the finer physical levels, and place
    // the rest relative to it.
    const auto working = physical[static_cast<std::size_t>(spec.baseScaleLevel)].placement;
    physical.erase(physical.begin(), physical.begin() + spec.baseScaleLevel);

    int firstPresentLevel = -1;
    for (std::size_t level = 0; level < physical.size(); ++level) {
        if (physical[level].present) {
            firstPresentLevel = static_cast<int>(level);
            break;
        }
    }
    if (firstPresentLevel < 0)
        throw std::runtime_error("No zarr levels found at " + remoteUrl);

    auto vol = std::make_shared<Volume>(std::filesystem::path{}, RemoteConstructTag{});

    vol->isRemote_ = true;
    if (allLevels.front().meta.shape.size() == 4)
        vol->channelCount_ = allLevels.front().meta.shape[0];
    vol->remoteUrl_ = remoteUrl;
    vol->remoteLocator_ = spec.portableLocator;
    vol->baseScaleLevel_ = spec.baseScaleLevel;
    vol->remoteAccess_ = access;
    const auto& first = physical[static_cast<std::size_t>(firstPresentLevel)];
    vol->_slices = baseExtent(first.shape[0], first.placement.scale[0] / working.scale[0]);
    vol->_height = baseExtent(first.shape[1], first.placement.scale[1] / working.scale[1]);
    vol->_width = baseExtent(first.shape[2], first.placement.scale[2] / working.scale[2]);

    const auto id = vcr::zarr::vc3dVolumeId(remoteUrl);
    vol->metadata_["uuid"] = id;
    vol->metadata_["name"] = id.substr(0, id.rfind('-'));
    vol->metadata_["type"] = "vol";
    vol->metadata_["format"] = "zarr";
    vol->metadata_["width"] = vol->_width;
    vol->metadata_["height"] = vol->_height;
    vol->metadata_["slices"] = vol->_slices;
    vol->metadata_["voxelsize"] = double{};
    vol->metadata_["min"] = double{};
    vol->metadata_["max"] = double{};

    // The store's documents and, in a public channel, the catalog, merged by vc_reader with
    // the store winning: the voxel size comes from there whether or not a sidecar exists.
    std::optional<double> nativeRemoteVoxelSize;
    try {
        const auto store = vcr::zarr::volumeMetadata(vol->sourceLocation(), openOptions);
        if (const auto document = sidecarDocument(store)) {
            vol->metadata_.update(*document);
            vol->metadata_["width"] = vol->_width;
            vol->metadata_["height"] = vol->_height;
            vol->metadata_["slices"] = vol->_slices;
        }
        applyResolvedVoxelSize(vol->metadata_, store.voxelSizeUm, vol->sourceLocation());
        if (store.voxelSizeUm && std::isfinite(*store.voxelSizeUm) && *store.voxelSizeUm > 0.0)
            nativeRemoteVoxelSize = store.voxelSizeUm;
    } catch (const std::exception& e) {
        Logger()->warn("Failed to load remote volume metadata for '{}': {}", remoteUrl, e.what());
    }

    // Preserve the historical source cache name before project metadata can
    // replace the annotation UUID (for example, with an open-data catalog ID).
    // Upstream metadata UUIDs still name their existing caches; otherwise the
    // name remains URL-derived. Every working level shares the physical pyramid's
    // cache.

    if (metadata.is_object()) {
        if (metadata.contains("voxelsize") && metadata["voxelsize"].is_number()) {
            const double value = metadata["voxelsize"].get<double>();
            vol->hasExplicitVoxelSizeOverride_ = std::isfinite(value) && value > 0.0;
        }
        vol->metadata_.update(metadata);
        vol->metadata_["width"] = vol->_width;
        vol->metadata_["height"] = vol->_height;
        vol->metadata_["slices"] = vol->_slices;
    }

    if (spec.baseScaleLevel > 0) {
        std::optional<double> logicalOverride;
        if (metadata.is_object() && metadata.contains("voxelsize") &&
            metadata["voxelsize"].is_number()) {
            const double value = metadata["voxelsize"].get<double>();
            if (std::isfinite(value) && value > 0.0)
                logicalOverride = value;
        }
        if (logicalOverride) {
            vol->metadata_["voxelsize"] = *logicalOverride;
        } else if (nativeRemoteVoxelSize) {
            // The working level's voxel in physical level-0 voxels (X; VC's voxel size is one number).
            vol->metadata_["voxelsize"] = *nativeRemoteVoxelSize * working.scale[2];
        } else {
            throw std::runtime_error(
                "rebased remote volume requires a positive logical voxel-size override "
                "or trustworthy native voxel size metadata");
        }
    }

    return vol;
}

std::string Volume::sourceLocation() const
{
    if (!isRemote_)
        return path_.string();
    return remoteAccess_.kind == vcr::zarr::Access::Kind::Anonymous ? remoteUrl_ : signedS3Location(remoteUrl_);
}

vcr::zarr::OpenOptions Volume::uncachedSourceOpenOptions() const
{
    if (!isRemote_)
        return {};
    // Chunks live at <root>/<scheme>/<bucket>/<path>, shared with every vc_reader
    // user of the root.
    auto options = vc::settings::uncachedVolumeOpenOptions(true);
    options.access = remoteAccess_;
    options.compressCache = vc::settings::remoteCacheDelta3dEnabled();
    return options;
}

vcr::zarr::OpenOptions Volume::sourceOpenOptions() const
{
    auto options = uncachedSourceOpenOptions();
    options.memoryCache = vcr::cache::processMemoryCache();
    return options;
}

vcr::zarr::OpenedArray Volume::openPhysicalLevel(int physical) const
{
    return vcr::zarr::openPyramidLevel(sourceLocation(), physical, sourceOpenOptions());
}

vcr::zarr::OpenedArray Volume::openLevel(int level) const
{
    return openPhysicalLevel(baseScaleLevel_ + level);
}

std::filesystem::path Volume::remoteCacheRoot() const
{
    return isRemote_ ? vc::settings::remoteCachePath() : std::filesystem::path{};
}

std::filesystem::path Volume::remotePersistentCachePath() const
{
    if (!isRemote_)
        return {};
    return vcr::zarr::decodedCachePath(vc::settings::remoteCachePath(), sourceLocation());
}

int Volume::sliceWidth() const noexcept { return _width; }
int Volume::sliceHeight() const noexcept { return _height; }
int Volume::numSlices() const noexcept { return _slices; }
std::array<int, 3> Volume::shape() const noexcept { return {_slices, _height, _width}; }
std::array<int, 3> Volume::shapeXyz() const noexcept { return {_width, _height, _slices}; }
double Volume::voxelSize() const
{
    // 0 means unknown. A document may state the key as null, as text, or not
    // at all, and a physical measurement must degrade to "unavailable" rather
    // than throw from deep inside whatever asked for it.
    const double value = vc::json::number_or(metadata_, "voxelsize", 0.0);
    return std::isfinite(value) && value > 0.0 ? value : 0.0;
}
