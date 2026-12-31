#pragma once

#include <cstddef>
#include <array>
#include <atomic>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>
#include "vc_reader/affine.hpp"
#include "vc_reader/registrations.hpp"

namespace vcr::catalog {

// Artifact `type` strings documented by metadata.schema.json. New types appear over time;
// unknown types are kept as plain artifacts.
namespace artifact_type {
inline constexpr const char* photo = "photo";
inline constexpr const char* photoMask = "photo-mask";
inline constexpr const char* omeZarr = "ome-zarr";
// The volume's voxels re-encoded with vc-delta3d (a source volume, not a derived representation).
inline constexpr const char* omeZarrVcd3d = "ome-zarr-vcd3d";
inline constexpr const char* surfacePredictionZarr = "surface-prediction-zarr";
inline constexpr const char* normalGrids = "normal-grids";
inline constexpr const char* lasagna = "lasagna";
inline constexpr const char* fiberlets = "fiberlets";
inline constexpr const char* inkDetection3dZarr = "ink-detection-3d-zarr";
inline constexpr const char* umbilicus = "umbilicus";
inline constexpr const char* tifxyz = "tifxyz";
inline constexpr const char* tifxyzFlattened = "tifxyz-flattened";
inline constexpr const char* tifxyzNormalized = "tifxyz-normalized";
inline constexpr const char* tifxyzTransformed = "tifxyz-transformed";
inline constexpr const char* obj = "obj";
inline constexpr const char* objLegacyUnits = "obj-legacy-units";
inline constexpr const char* objFlattened = "obj-flattened";
inline constexpr const char* objNormalized = "obj-normalized";
inline constexpr const char* layersZarr = "layers-zarr";
inline constexpr const char* layersTif = "layers-tif";
inline constexpr const char* alphaRender = "alpha-render";
inline constexpr const char* alphaRenderDownsampled = "alpha-render-downsampled";
inline constexpr const char* inkDetection = "ink-detection";
inline constexpr const char* inkDetectionDownsampled = "ink-detection-downsampled";
inline constexpr const char* ink3dPrediction = "3d-ink-prediction";
inline constexpr const char* inkLabels = "ink-labels";
}

inline constexpr std::string_view kDefaultManifestUrl =
    "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/metadata.json";

// creation.derived_from: what a record was made from ({"type": "volume", "id": ...}).
struct OpenDataReference {
    std::string type;
    std::string id;
};

// A record's creation block (creation, or an artifact's creation_info).
struct OpenDataCreation {
    std::string date;     // as published (ISO 8601)
    std::string process;
    std::optional<OpenDataReference> derivedFrom;
};

// An axis-aligned box in a volume's voxels (x, y, z).
struct OpenDataBounds {
    std::array<double, 3> low{0, 0, 0};
    std::array<double, 3> high{0, 0, 0};
    bool operator==(const OpenDataBounds&) const = default;
};

struct OpenDataAccessRoot {
    std::string type;
    std::string url;
    std::string usage;
    nlohmann::json properties = nlohmann::json::object();
    nlohmann::json raw = nlohmann::json::object();
};

struct OpenDataOrigin {
    std::string path;
    // copy_info.source_path: where the published copy was copied from.
    std::string copySourcePath;
    std::vector<OpenDataAccessRoot> accessRoots;
    nlohmann::json properties = nlohmann::json::object();
    nlohmann::json raw = nlohmann::json::object();

    // This location under each of its access roots.
    [[nodiscard]] std::vector<std::string> urls() const;
};

struct OpenDataArtifact {
    std::optional<std::string> id;
    std::string type;
    std::vector<OpenDataOrigin> origins;
    nlohmann::json parameters = nlohmann::json::object();
    nlohmann::json properties = nlohmann::json::object();
    nlohmann::json creationInfo = nlohmann::json::object();
    nlohmann::json raw = nlohmann::json::object();

    // Exact typed parameters used by coordinate-bearing catalog artifacts.
    // levelParameterPresent distinguishes a missing value from malformed or
    // out-of-range manifest data (both leave sourceCoordinateLevel empty).
    bool levelParameterPresent = false;
    std::optional<int> sourceCoordinateLevel;
    std::optional<std::string> targetVolumeId;
    std::optional<std::string> modelId;
    bool lasagnaVersionPresent = false;
    std::optional<int> lasagnaVersion;
    bool sourceToBasePresent = false;
    std::optional<double> sourceToBase;

    // Typed parameters and properties of rendered and labelled artifacts.
    std::optional<int> renderLevel;
    std::optional<double> downscale;
    // Delta3D-compressed source volumes (ome-zarr-vcd3d): parameters.vc_delta3d_version,
    // .predictor, .quant and .chunk_size as published.
    std::string delta3dVersion;
    std::string predictor;
    std::optional<int> quant;
    std::optional<int> chunkSize;
    std::string format;
    std::string compositeMode;
    std::string labelSet;
    std::optional<int> width;   // properties.width/height (OBJ and layer artifacts)
    std::optional<int> height;
    // ink-labels properties: label arrays, superseded label sets, how the
    // labels reached this artifact's volume and how much of it they cover.
    std::vector<std::string> arrays;
    std::vector<std::string> supersedes;
    std::string registration;
    std::string annotatedOn;
    std::optional<double> mappingCoverage;
    OpenDataCreation creation;  // from creation_info

    // The <type> of a published path under predictions/<type>/ (surfaces,
    // lasagna, fibers, ink-3d); empty elsewhere.
    std::string predictionType;

    // Preferred public origin selected from origins/access_roots.
    std::string sourcePath;
    std::string resolvedUrl;
    std::string accessUsage;

    [[nodiscard]] bool hasResolvedUrl() const noexcept;
    // The pyramid level of the source volume this artifact's own level 0 lies on, for
    // OME-Zarr pyramids on the volume's grid; empty otherwise, and for a surface
    // prediction whose level is unknown.
    [[nodiscard]] std::optional<int> gridLevel() const;
    // The artifact's URL: the resolved public URL, else its source path,
    // without trailing slashes. Empty when it has no public origin.
    [[nodiscard]] std::string url() const;
    // Every location as listed, in metadata order.
    [[nodiscard]] std::vector<std::string> urls() const;
    // The preferred location in a scheme: "https" (anonymous HTTP), "s3", or empty to keep
    // the location's own. The open-data bucket is preferred over other channels, then
    // metadata order. Empty optional when it has none; std::invalid_argument on another scheme.
    [[nodiscard]] std::optional<std::string> location(std::string_view scheme = "https") const;
    // Distinct access classes of the artifact's roots, sorted.
    [[nodiscard]] std::vector<std::string> usage() const;
};

std::vector<OpenDataArtifact> parseCatalogArtifacts(const nlohmann::json& entries);

struct OpenDataVolumeTransform {
    std::string toVolumeId;
    Affine matrix = Affine::identity();
    std::string derivationPath;
    nlohmann::json raw = nlohmann::json::object();
};

struct OpenDataVolumeTransformGroup {
    std::string fromVolumeId;
    std::vector<OpenDataVolumeTransform> transforms;
    nlohmann::json raw = nlohmann::json::object();
};

struct OpenDataScan {
    std::string id;
    std::string longId;
    std::string suffix;
    std::string createdAt;
    OpenDataCreation creation;
    std::optional<double> pixelSizeUm;
    std::optional<double> energyKeV;
    std::optional<double> detectorDistanceMm;
    // Acquisition, from creation.metadata: facility location and the
    // facility's scan name (ESRF scanRadix, DLS scan_name).
    std::string location;
    std::string name;
    nlohmann::json properties = nlohmann::json::object();
    std::vector<OpenDataArtifact> artifacts;
    nlohmann::json raw = nlohmann::json::object();
};

// properties.superseded_by: the volume that replaces this one.
struct OpenDataSupersession {
    std::string volumeId;
    std::string date;
    std::string reason;
};

struct OpenDataLicense {
    std::string name;
    std::string url;
};

// properties.z_direction_is_top_to_bottom / left_handed_coordinates: how the
// volume's axes lie against the scroll (slice z = 0 is the top; the xy plane
// is mirrored). Unset where the catalog does not say.
struct OpenDataOrientation {
    std::optional<bool> zTopToBottom;
    std::optional<bool> leftHandedCoordinates;
};
// The scroll's winding direction in the volume's own coordinates: +1 when the
// winding index grows with atan2(dy, dx) about the umbilicus, -1 against it,
// nullopt while either property is unset. The catalog records no direction
// of its own; its convention is one spiral for every scroll seen from its
// top, so the direction follows from the orientation and is -1 exactly when
// one of the two properties holds.
[[nodiscard]] inline std::optional<int> windingHandedness(const OpenDataOrientation& orientation)
{
    if (!orientation.zTopToBottom || !orientation.leftHandedCoordinates) return std::nullopt;
    return *orientation.zTopToBottom != *orientation.leftHandedCoordinates ? -1 : 1;
}

struct OpenDataVolume {
    std::string id;
    std::string longId;
    std::string scanId;
    std::string suffix;
    OpenDataCreation creation;
    OpenDataOrientation orientation;
    std::string textSide;
    std::optional<OpenDataSupersession> supersededBy;
    std::optional<OpenDataLicense> license;
    int renderLevel = 0;
    std::optional<bool> renderSegments;
    // Intensity windowing of the export (creation.metadata).
    std::optional<double> windowU16Min, windowU16Max;
    std::optional<std::array<std::size_t, 3>> shapeZYX;
    std::optional<double> pixelSizeUm;
    std::optional<double> energyKeV;
    std::optional<double> detectorDistanceMm;
    std::string dataFormat;
    std::string createdAt;
    nlohmann::json properties = nlohmann::json::object();
    std::vector<OpenDataArtifact> artifacts;
    nlohmann::json raw = nlohmann::json::object();
};

// properties.volume_coverage[volume]: where a segment lies in a volume.
struct OpenDataVolumeCoverage {
    std::string volumeId;
    OpenDataBounds bbox;       // bbox_transformed, in that volume's voxels
    double overlapRatio = 0;   // 0: the segment does not reach the volume
    std::string computedAt;
    bool operator==(const OpenDataVolumeCoverage&) const = default;
};

// The original tifxyz recorded at segment creation (creation.metadata).
struct OpenDataTifxyzInfo {
    std::array<double, 2> scale{0, 0};
    std::optional<OpenDataBounds> bbox;
    std::optional<std::array<int64_t, 2>> tiffDimensions;  // as published
};

struct OpenDataSegment {
    std::string id;
    std::string longId;
    std::string suffix;
    std::string originalVolumeId;
    std::optional<int> width;
    std::optional<int> height;
    std::string createdAt;
    OpenDataCreation creation;
    // Voxels of the original volume per authored coordinate unit.
    double originalVolumeDownscale = 1;
    std::vector<OpenDataVolumeCoverage> volumeCoverage;
    nlohmann::json render;  // properties.render, as published (null when absent)
    std::optional<OpenDataTifxyzInfo> originalTifxyz;
    nlohmann::json properties = nlohmann::json::object();
    std::vector<OpenDataArtifact> artifacts;
    nlohmann::json raw = nlohmann::json::object();

    [[nodiscard]] bool hasInkDetection() const;
    [[nodiscard]] bool hasLayersZarr() const;
    // The volume the segment was authored in: creation.derived_from when it
    // names a volume, else original_volume_id.
    [[nodiscard]] std::string sourceVolumeId() const;
    // The segment's identity across catalog revisions: long_id, else id.
    [[nodiscard]] std::string stableId() const;
    [[nodiscard]] const OpenDataVolumeCoverage* coverage(std::string_view volumeId) const noexcept;
    // Artifacts of any of these types; with a target volume, only those keyed to it.
    [[nodiscard]] std::vector<const OpenDataArtifact*> artifactsOf(const std::vector<std::string>& types, const std::optional<std::string>& targetVolume = std::nullopt) const;
};

// A tifxyz representation of a segment that can be opened as a surface.
struct OpenDataSurface {
    const OpenDataArtifact* artifact = nullptr;
    // Authored: the segment's own tifxyz, in its source volume's downscaled
    // voxels. Published: a tifxyz-transformed onto volumeId.
    bool authored = false;
    // The segment's own surface (in its source volume), not a published copy
    // in another volume.
    bool canonical = false;
    std::string volumeId;       // the catalog volume its coordinates are in
    double unitsPerVoxel = 1;   // coordinate units per voxel of volumeId
    // Stable across catalog revisions: the segment's stable id and which
    // representation ("<lineage>-authored", "<lineage>-published-<volume>").
    std::string id;
};

// A published per-segment image (ink detection), fetched beside the surface.
struct OpenDataSegmentImage {
    const OpenDataArtifact* artifact = nullptr;
    std::string url;
    std::string fileName;  // e.g. "ink-detection.jpg"
    std::string label;
};
// The segment's ink detection images: one file per ink artifact with an image
// URL, preferring JPEG renders when the segment publishes any.
[[nodiscard]] std::vector<OpenDataSegmentImage> inkDetectionImages(const OpenDataSegment&);


struct OpenDataSample {
    std::string id;
    std::string type;
    std::string description;
    nlohmann::json publicAccessMappings;  // properties.public_access_mappings (null when absent)
    nlohmann::json properties = nlohmann::json::object();
    std::vector<OpenDataArtifact> artifacts;
    std::vector<OpenDataScan> scans;
    std::vector<OpenDataVolume> volumes;
    std::vector<OpenDataSegment> segments;
    std::vector<OpenDataVolumeTransformGroup> volumeTransforms;
    nlohmann::json raw = nlohmann::json::object();

    [[nodiscard]] std::size_t scanCount() const noexcept;
    [[nodiscard]] std::size_t volumeCount() const noexcept;
    [[nodiscard]] std::size_t segmentCount() const noexcept;
    // Segments with at least one surface (surfaces() is not empty).
    [[nodiscard]] std::size_t surfaceSegmentCount() const;
    [[nodiscard]] std::size_t inkDetectionSegmentCount() const;
    [[nodiscard]] const OpenDataVolume* findVolume(std::string_view id) const noexcept;
    // The segment's surfaces, the canonical one first: a tifxyz-transformed
    // published onto its source volume, else its authored tifxyz (preferring
    // tifxyz-flattened, then tifxyz, then tifxyz-normalized) when its downscale
    // is a power of two; then its tifxyz-transformed onto the sample's other
    // volumes. Empty when its source volume is not in the sample.
    [[nodiscard]] std::vector<OpenDataSurface> surfaces(const OpenDataSegment&) const;
};

enum class OpenDataRepresentationKind {
    NormalGrids,
    Lasagna,
    Prediction,
};

struct OpenDataRepresentationRef {
    std::size_t volumeIndex = 0;
    std::size_t artifactIndex = 0;
    OpenDataRepresentationKind kind = OpenDataRepresentationKind::Prediction;
};

// Manifest-only view of volume-derived representations. Raw source volume
// artifacts are intentionally excluded.
[[nodiscard]] std::vector<OpenDataRepresentationRef> derivedRepresentations(
    const OpenDataSample& sample);
[[nodiscard]] std::string_view representationKindName(
    OpenDataRepresentationKind kind) noexcept;

// Per-artifact classification shared by derivedRepresentations() (its single
// authority) and by the resource-selection filters below. Returns nullopt for a
// raw source-volume artifact (i.e. not a derived representation).
[[nodiscard]] std::optional<OpenDataRepresentationKind>
classifyDerivedRepresentation(const OpenDataArtifact& artifact);

struct OpenDataModel {
    std::string id;
    std::string longId;
    std::string suffix;
    OpenDataCreation creation;
    std::string task;
    std::string architecture;
    nlohmann::json properties = nlohmann::json::object();
    nlohmann::json raw = nlohmann::json::object();
};

// What an opened volume shows: a catalog volume of a sample at a pyramid level.
struct OpenDataVolumeView {
    std::string sampleId;
    std::string volumeId;
    int level = 0;
    // The volume's own zarr (at a base level), not a dataset derived from it
    // (prediction, normal grids, Lasagna) on its grid.
    bool source = true;
    const OpenDataArtifact* artifact = nullptr;
    // Same catalog volume at the same level: one voxel grid.
    [[nodiscard]] bool sameGrid(const OpenDataVolumeView& other) const
    {
        return sampleId == other.sampleId && volumeId == other.volumeId && level == other.level;
    }
};

// What the catalog says about the volume a zarr shows; voxelSizeUm is that of the
// dataset's own level 0 (a dataset derived on a coarser level has that level's voxels).
struct OpenDataVolumeMetadata {
    std::string sampleId, volumeId, scanId, name, createdAt, dataFormat;
    std::optional<double> voxelSizeUm, energyKeV, detectorDistanceMm;
    nlohmann::json raw;
};

struct OpenDataManifest {
    std::string manifestUrl;
    std::vector<OpenDataSample> samples;
    std::vector<OpenDataModel> models;
    nlohmann::json raw = nlohmann::json::object();

    [[nodiscard]] const OpenDataSample* findSample(std::string_view id) const noexcept;
    // The catalog volume a remote zarr shows when opened at pyramid
    // `baseLevel`: a volume's preferred zarr, or a derived dataset (its
    // parameters.level added to the base level). URLs compare without trailing
    // slashes, as resolved or as published.
    [[nodiscard]] std::optional<OpenDataVolumeView> volumeAt(std::string_view url, int baseLevel = 0) const;
    // The volume at any spelling of a public location (s3:// or https://).
    [[nodiscard]] std::optional<OpenDataVolumeMetadata> volumeMetadataAt(const std::string& url) const;
    // The ids of the samples a person's name for one means: their id, description or
    // community alias, compared by sampleNameKey, with or without the "PHerc" prefix.
    [[nodiscard]] std::vector<std::string> samplesNamed(std::string_view name) const;
};

// Case-, punctuation- and zero-padding-insensitive key for a sample name: PHerc. Paris 4,
// pherc paris 4 and PHercParis4 share one, as do PHerc 0332 and PHerc332.
[[nodiscard]] std::string sampleNameKey(std::string_view name);
// The community names of a sample (Scroll 1 is PHercParis4), as metadata.schema.json lists them.
[[nodiscard]] std::vector<std::string> communityAliases(std::string_view sampleId);

// The manifest in a cache file (loadCatalog's cacheFile), parsed once per file
// version and shared; nullptr when the file is missing or invalid.
[[nodiscard]] std::shared_ptr<const OpenDataManifest> cachedManifest(const std::filesystem::path& cacheFile);

[[nodiscard]] OpenDataManifest parseOpenDataManifest(
    std::string_view jsonText,
    std::string manifestUrl = std::string(kDefaultManifestUrl));

[[nodiscard]] OpenDataManifest loadOpenDataManifestFile(
    const std::filesystem::path& manifestPath,
    std::string manifestUrl = {});



// The https:// location of an s3:// URL (public channels by their published
// rewrite, other buckets by region: s3+REGION://); other URLs are unchanged.
[[nodiscard]] std::string resolveOpenDataUrl(std::string url);
// resolveOpenDataUrl for http(s) and s3 URLs; nullopt for anything else.
[[nodiscard]] std::optional<std::string> openDataHttpsUrl(std::string url);
// The s3:// form of a URL in a public channel (or already s3://), else nullopt.
[[nodiscard]] std::optional<std::string> openDataS3Url(std::string url);
[[nodiscard]] std::string joinOpenDataUrl(std::string root, std::string path);
// A catalog id as one cache path component: characters other than
// [A-Za-z0-9._-] become '_' and leading '.'/'_' are dropped ("unnamed" if empty).
[[nodiscard]] std::string safePathComponent(std::string value);

[[nodiscard]] const OpenDataArtifact* findArtifact(
    const std::vector<OpenDataArtifact>& artifacts,
    std::string_view type) noexcept;

// A Zarr array or pyramid: its type names Zarr (ome-zarr,
// surface-prediction-zarr, ...) or its URL path ends in .zarr.
[[nodiscard]] bool isZarrArtifact(const OpenDataArtifact& artifact);

[[nodiscard]] const OpenDataArtifact* preferredVolumeArtifact(
    const OpenDataVolume& volume) noexcept;

// A source volume: the volume's own voxels (raw ome-zarr or an ome-zarr-vcd3d
// re-encoding), i.e. a zarr with a resolved URL that is not a derived representation.
[[nodiscard]] bool isSourceVolumeArtifact(const OpenDataArtifact& artifact);
// The indices of a volume's source volumes, the preferred one first.
[[nodiscard]] std::vector<std::size_t> sourceVolumeArtifacts(const OpenDataVolume& volume);
// The chunk codec a source volume is published with: "vc-delta3d" for ome-zarr-vcd3d,
// empty for a raw zarr.
[[nodiscard]] std::string_view sourceVolumeCodec(const OpenDataArtifact& artifact) noexcept;

[[nodiscard]] const OpenDataArtifact* preferredPhotoArtifact(
    const OpenDataSample& sample) noexcept;


// Where manifests are cached: $VC_READER_CACHE_DIR, else $XDG_CACHE_HOME/vc_reader,
// else ~/.cache/vc_reader.
[[nodiscard]] std::filesystem::path defaultCatalogCacheDir();
// The cache file of one manifest source in `cacheDir` (empty: the default directory).
[[nodiscard]] std::filesystem::path catalogCacheFile(const std::string& source, const std::filesystem::path& cacheDir = {});

struct CatalogLoadOptions {
    std::filesystem::path cacheFile;
    bool refresh = false;
    double maxAgeSeconds = 3600;
    // Give up when connecting, or waiting for more data, takes this long. A slow
    // download that keeps arriving is not cut off.
    double timeoutSeconds = 10;
    // Give up when the whole download takes this long.
    double totalTimeoutSeconds = 600;
    // Once set, no download starts, one under way stops when more data arrives,
    // and loadCatalog throws vcr::Cancelled even when a cached catalog exists.
    const std::atomic<bool>* cancel = nullptr;
};
struct CatalogLoadResult {
    OpenDataManifest manifest;
    bool fromCache = false;
    // The manifest is the one in options.cacheFile, so cachedManifest(cacheFile)
    // reads the same catalog. False when the download could not be written there.
    bool onDisk = false;
    std::string warning;
};
CatalogLoadResult loadCatalog(const std::string& source = std::string(kDefaultManifestUrl),
                              const CatalogLoadOptions& options = {});
// The winding direction the catalog's orientation of volume `volume` states,
// with who states it ("catalog <sample>/<volume>"). Throws std::runtime_error
// when the catalog lists the volume under no or several samples, or does not
// orient it.
std::pair<int, std::string> catalogVolumeWindingHandedness(const std::string& volume);
} // namespace vcr::catalog
