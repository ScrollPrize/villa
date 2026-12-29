#include "vc/core/types/VolumePkg.hpp"


#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstring>
#include <future>
#include <iterator>
#include <set>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "vc/core/types/Volume.hpp"
#include "vc/core/util/Logging.hpp"
#include "vc/core/util/RemoteUrl.hpp"
#include "vc/core/util/NormalGridVolume.hpp"
#include <vc_reader/zarr.hpp>

namespace fs = std::filesystem;


namespace vc::project {

bool hasEntryTag(const Entry& entry, std::string_view tag)
{
    return std::find(entry.tags.begin(), entry.tags.end(), tag) != entry.tags.end();
}

bool usesAnonymousRemoteAuth(const Entry& entry)
{
    return hasEntryTag(entry, kAnonymousRemoteAuthTag);
}

bool isFiberLasagnaEntry(const Entry& entry)
{
    return hasEntryTag(entry, kFiberLasagnaTag);
}

fs::path resolveLocalPath(const std::string& location, const fs::path& base)
{
    constexpr const char* kFile = "file://";
    fs::path p = (location.rfind(kFile, 0) == 0)
        ? fs::path(location.substr(std::strlen(kFile)))
        : fs::path(location);
    if (p.is_absolute() || base.empty()) return p;
    return base / p;
}

}

namespace {

std::string asciiLower(std::string value)
{
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value;
}

bool isSingleZarrVolumeDir(const fs::path& dir)
{
    if (!fs::is_directory(dir)) return false;
    if (vcr::zarr::isLocalZarrArray(dir))
        return true;
    bool meta = fs::exists(dir / "meta.json")
             || fs::exists(dir / "metadata.json")
             || vcr::zarr::isLocalZarrNode(dir);
    if (!meta) return false;
    for (const auto& e : fs::directory_iterator(dir)) {
        if (e.is_directory() && vcr::zarr::isLocalZarrNode(e.path())) return true;
    }
    return false;
}

bool isNormalGridDir(const fs::path& dir)
{
    if (!fs::is_directory(dir)) return false;
    // A streaming cache dir is a valid store even before any grid files have
    // been fetched — NormalGridVolume pulls them on demand via the marker URL.
    if (fs::is_regular_file(dir / vc::core::util::kNormalGridsRemoteMarker)) return true;
    return vc::core::util::hasNormalGridFiles(dir);
}

bool isDirectRemoteZarrLocation(std::string location)
{
    location = vc::parseRemoteVolumeSpec(location).sourceUrl;
    location = asciiLower(std::move(location));
    const auto query = location.find('?');
    if (query != std::string::npos) location.erase(query);
    location = vcr::withoutTrailingSlashes(std::move(location));
    constexpr std::string_view suffix = ".zarr";
    return location.size() >= suffix.size()
        && location.compare(location.size() - suffix.size(), suffix.size(), suffix) == 0;
}

constexpr const char* kDirectRemoteZarrRequired =
    "remote Zarr volume locations must point directly to a .zarr root; "
    "collection listing is not supported";

std::shared_ptr<Volume> openRemoteVolumeEntry(
    const vc::project::Entry& entry,
    const vcr::catalog::OpenDataManifest* catalog)
{
    vc::project::requireCatalogEntry(catalog, entry.location);
    return Volume::NewFromUrl(
        entry.location,
        vc::project::catalogVolumeMetadata(catalog, entry.location),
        !vc::project::usesAnonymousRemoteAuth(entry));
}

std::vector<std::shared_ptr<Volume>> volumeViews(
    const std::shared_ptr<Volume>& volume, const std::vector<std::string>& channels)
{
    if (channels.empty()) return {volume};
    if (!volume->channelCount() || *volume->channelCount() != static_cast<std::int64_t>(channels.size()))
        throw std::invalid_argument("display channels do not match CZYX volume " + volume->sourceLocation());
    std::vector<std::shared_ptr<Volume>> views;
    for (std::size_t i = 0; i < channels.size(); ++i)
        views.push_back(volume->channelView(static_cast<std::int64_t>(i), channels[i]));
    return views;
}

std::string validateRemoteVolumeLocation(
    const std::string& location,
    bool requireDirectZarr)
{
    const auto schemeEnd = location.find("://");
    if (schemeEnd == std::string::npos) {
        return "Remote URL is missing scheme separator (expected '://').";
    }
    if (location.size() <= schemeEnd + 3) {
        return "Remote URL is missing host/bucket after scheme.";
    }
    try {
        (void)vc::parseRemoteVolumeSpec(location);
    } catch (const std::invalid_argument& error) {
        return error.what();
    }
    if (requireDirectZarr && !isDirectRemoteZarrLocation(location))
        return kDirectRemoteZarrRequired;
    return {};
}

// One entry per volume: a working level (#vc-base-scale) does not make a
// second one. Note that this deliberately disagrees with
// sameAttachmentLocation() for remote locators: two selector-free locators
// are deduped there when they resolve to the same source URL, and kept
// distinct here unless the strings match. Pre-existing, and left alone, but it
// means attach/match and persisted-entry dedupe can reach different answers
// for the same pair.
bool samePersistedVolumeIdentity(const std::string& a, const std::string& b)
{
    if (a == b)
        return true;
    if (!vcr::zarr::isRemote(a) || !vcr::zarr::isRemote(b))
        return false;
    try {
        const auto aSpec = vc::parseRemoteVolumeSpec(a);
        const auto bSpec = vc::parseRemoteVolumeSpec(b);
        if (!aSpec.hasBaseScaleSelector && !bSpec.hasBaseScaleSelector)
            return false; // Preserve legacy exact-string native deduplication.
        return aSpec.sourceUrl == bSpec.sourceUrl;
    } catch (...) {
        return false;
    }
}

fs::path absoluteLocalPath(
    const std::string& location,
    const fs::path& projectDirectory)
{
    auto path = vc::project::resolveLocalPath(location, projectDirectory);
    if (path.is_relative())
        path = fs::absolute(path);
    return path.lexically_normal();
}

// Do two already-absolute, lexically normalized paths name the same thing?
// A lexical comparison cannot see through a symlink, and the two sides do not
// always arrive in the same spelling: load() keeps path_ verbatim and the open
// dialog does not resolve links. fs::equivalent needs both paths to exist and
// reports through the error_code, so the lexical answer stays authoritative for
// locations that have not been created yet.
bool samePathOnDisk(const fs::path& a, const fs::path& b)
{
    if (a == b)
        return true;
    std::error_code ec;
    return fs::equivalent(a, b, ec);
}

bool sameAttachmentLocation(
    const std::string& a,
    const std::string& b,
    const fs::path& projectDirectory)
{
    const bool aRemote = vcr::zarr::isRemote(a);
    const bool bRemote = vcr::zarr::isRemote(b);
    if (aRemote != bRemote)
        return false;
    if (!aRemote) {
        return samePathOnDisk(
            absoluteLocalPath(a, projectDirectory),
            absoluteLocalPath(b, projectDirectory));
    }
    try {
        const auto aSpec = vc::parseRemoteVolumeSpec(a);
        const auto bSpec = vc::parseRemoteVolumeSpec(b);
        return aSpec.sourceUrl == bSpec.sourceUrl &&
               aSpec.baseScaleLevel == bSpec.baseScaleLevel;
    } catch (...) {
        return false;
    }
}

bool entryBacksAttachmentLocation(
    const std::string& entryLocation,
    const std::string& attachmentLocation,
    const fs::path& projectDirectory)
{
    if (sameAttachmentLocation(
            entryLocation, attachmentLocation, projectDirectory)) {
        return true;
    }
    if (vcr::zarr::isRemote(entryLocation) ||
        vcr::zarr::isRemote(attachmentLocation)) {
        return false;
    }
    const auto entryPath = absoluteLocalPath(entryLocation, projectDirectory);
    const auto attachmentPath =
        absoluteLocalPath(attachmentLocation, projectDirectory);
    try {
        return fs::is_directory(entryPath) &&
               !isSingleZarrVolumeDir(entryPath) &&
               samePathOnDisk(attachmentPath.parent_path(), entryPath) &&
               isSingleZarrVolumeDir(attachmentPath);
    } catch (const fs::filesystem_error&) {
        return false;
    }
}

bool loadedVolumeMatchesLocation(
    const std::shared_ptr<Volume>& volume,
    const std::string& location,
    const fs::path& projectDirectory)
{
    if (!volume)
        return false;
    if (volume->isRemote())
        return sameAttachmentLocation(
            volume->remoteLocator(), location, projectDirectory);
    if (vcr::zarr::isRemote(location))
        return false;
    auto loadedPath = volume->path();
    if (loadedPath.is_relative())
        loadedPath = fs::absolute(loadedPath);
    return samePathOnDisk(
        loadedPath.lexically_normal(),
        absoluteLocalPath(location, projectDirectory));
}

std::vector<fs::path> immediateSubdirs(const fs::path& dir)
{
    std::vector<fs::path> out;
    if (!fs::is_directory(dir)) return out;
    for (const auto& e : fs::directory_iterator(dir)) {
        if (!e.is_directory()) continue;
        const auto name = e.path().filename().string();
        if (name.empty() || name[0] == '.' || name == ".tmp") continue;
        if (name.find(".tmp-") != std::string::npos || name.ends_with(".previous")) continue;
        out.push_back(e.path());
    }
    std::sort(out.begin(), out.end());
    return out;
}

bool anyImmediateSubdir(const fs::path& dir, bool (*test)(const fs::path&))
{
    for (const auto& child : immediateSubdirs(dir)) {
        if (test(child)) return true;
    }
    return false;
}

// Where a loaded volume was opened from, as an entry location names it.
std::string loadedVolumeLocation(const Volume& volume)
{
    return volume.isRemote() ? volume.remoteLocator() : volume.path().string();
}

nlohmann::json boundsJson(const Rect3D& bounds, bool enabled)
{
    return {{"enabled", enabled},
            {"low_xyz", {bounds.low[0], bounds.low[1], bounds.low[2]}},
            {"high_xyz", {bounds.high[0], bounds.high[1], bounds.high[2]}}};
}

std::optional<Rect3D> boundsFromJson(const nlohmann::json& saved)
{
    const auto low = saved.value("low_xyz", std::vector<double>{});
    const auto high = saved.value("high_xyz", std::vector<double>{});
    if (low.size() != 3 || high.size() != 3) return std::nullopt;
    Rect3D bounds;
    for (int axis = 0; axis < 3; ++axis) {
        bounds.low[axis] = std::min(low[axis], high[axis]);
        bounds.high[axis] = std::max(low[axis], high[axis]);
        if (!std::isfinite(bounds.low[axis]) || !std::isfinite(bounds.high[axis])) return std::nullopt;
    }
    return bounds;
}

}

namespace vc::project {

std::optional<vcr::catalog::OpenDataVolumeView> catalogVolumeView(const vcr::catalog::OpenDataManifest* catalog,
                                                                  const std::string& location)
{
    if (!catalog || !vcr::zarr::isRemote(location)) return std::nullopt;
    try {
        const auto spec = vc::parseRemoteVolumeSpec(location);
        return catalog->volumeAt(spec.sourceUrl, spec.baseScaleLevel);
    } catch (const std::invalid_argument&) {
        return std::nullopt;
    }
}

nlohmann::json catalogVolumeMetadata(const vcr::catalog::OpenDataManifest* catalog, const std::string& location)
{
    auto metadata = nlohmann::json::object();
    const auto view = catalogVolumeView(catalog, location);
    if (!view) return metadata;
    // Identity only: the voxel size comes through vcr::zarr::volumeMetadata, where the
    // store's documents win and the catalog fills what they lack.
    const auto* volume = catalog->findSample(view->sampleId)->findVolume(view->volumeId);
    std::string name = volume->suffix.empty() ? volume->id : volume->suffix;
    if (!view->source) name = view->artifact->type + " of " + name;
    if (view->level) name += " [L" + std::to_string(view->level) + "]";
    metadata["name"] = name;
    // The catalog volume's own zarr is that volume at every level; a derived
    // dataset is a volume of its own on its grid.
    if (view->source) metadata["uuid"] = view->volumeId;
    return metadata;
}

namespace {

constexpr std::string_view kOpenDataBucketRoot = "s3://vesuvius-challenge-open-data";

// A remote location's store, as the catalog spells it (https:// at the bucket's
// published endpoint, without a working-level selector or trailing slashes).
std::string catalogSpelling(const std::string& location)
{
    std::string url = location;
    try {
        url = vc::parseRemoteVolumeSpec(location).sourceUrl;
    } catch (const std::invalid_argument&) {
    }
    url = vcr::catalog::resolveOpenDataUrl(vcr::catalog::openDataS3Url(url).value_or(url));
    return vcr::withoutTrailingSlashes(std::move(url));
}

// Whether the catalog lists `location`: a catalog volume's zarr or a dataset
// derived from it (OpenDataManifest::volumeAt), or a store inside a listed
// dataset's directory (the groups of a Lasagna dataset).
bool catalogListsLocation(const vcr::catalog::OpenDataManifest& catalog, const std::string& location)
{
    if (catalogVolumeView(&catalog, location)) return true;
    const auto url = catalogSpelling(location);
    for (const auto& sample : catalog.samples)
        for (const auto& volume : sample.volumes)
            for (const auto& artifact : volume.artifacts) {
                // Both spelled alike: a public store in any of its spellings is one store.
                const auto root = artifact.url().empty() ? std::string{} : catalogSpelling(artifact.url());
                if (!root.empty() && url.starts_with(root) && (url.size() == root.size() || url[root.size()] == '/'))
                    return true;
            }
    return false;
}

std::string catalogLookupMessage(CatalogLookupFailure failure, const std::string& location)
{
    if (failure == CatalogLookupFailure::CatalogUnavailable)
        return "The Open Data catalog is not loaded, so " + location +
               " was not opened: volumes in the Open Data bucket open only once the catalog names them.";
    return "The Open Data catalog has no entry for " + location + ", so it was not opened.";
}

}  // namespace

bool isOpenDataBucketLocation(const std::string& location)
{
    if (!vcr::zarr::isRemote(location)) return false;
    const auto s3 = vcr::catalog::openDataS3Url(catalogSpelling(location));
    return s3 && s3->starts_with(kOpenDataBucketRoot) &&
           (s3->size() == kOpenDataBucketRoot.size() || (*s3)[kOpenDataBucketRoot.size()] == '/');
}

CatalogLookupError::CatalogLookupError(CatalogLookupFailure failure, std::string location)
    : std::runtime_error(catalogLookupMessage(failure, location)), failure_(failure), location_(std::move(location))
{
}

void requireCatalogEntry(const vcr::catalog::OpenDataManifest* catalog, const std::string& location)
{
    if (!isOpenDataBucketLocation(location)) return;
    if (!catalog) throw CatalogLookupError(CatalogLookupFailure::CatalogUnavailable, location);
    if (!catalogListsLocation(*catalog, location)) throw CatalogLookupError(CatalogLookupFailure::NotInCatalog, location);
}

bool catalogNames(const vcr::catalog::OpenDataManifest* catalog, const std::string& location)
{
    return !isOpenDataBucketLocation(location) || (catalog && catalogListsLocation(*catalog, location));
}

std::string validateLocation(Category category, const std::string& location)
{
    if (location.empty()) return "Location is empty.";

    if (vcr::zarr::isRemote(location)) {
        if (category != Category::Volumes) {
            return "Remote locations are only supported for volumes.";
        }
        return validateRemoteVolumeLocation(location, false);
    }

    const auto path = resolveLocalPath(location);
    std::error_code ec;
    if (!fs::exists(path, ec)) return "Path does not exist: " + path.string();
    if (!fs::is_directory(path, ec)) return "Path is not a directory: " + path.string();

    switch (category) {
        case Category::Volumes:
            if (isSingleZarrVolumeDir(path)) return {};
            if (anyImmediateSubdir(path, &isSingleZarrVolumeDir)) return {};
            return "Not a zarr volume and contains no zarr volumes (expected volume metadata plus chunk-level .zarray or zarr.json).";
        case Category::NormalGrids:
            if (isNormalGridDir(path)) return {};
            if (anyImmediateSubdir(path, &isNormalGridDir)) return {};
            return "Not a normal-grid directory (expected xy/, xz/, yz/ subdirs and metadata.json).";
    }
    return "Unknown category.";
}

std::string validateSingleVolumeLocation(const std::string& location)
{
    if (location.empty()) return "Location is empty.";
    if (vcr::zarr::isRemote(location))
        return validateRemoteVolumeLocation(location, true);

    const auto path = resolveLocalPath(location);
    std::error_code ec;
    const bool exists = fs::exists(path, ec);
    if (ec) return "Could not inspect path: " + ec.message();
    if (!exists) return "Path does not exist: " + path.string();
    const bool directory = fs::is_directory(path, ec);
    if (ec) return "Could not inspect path: " + ec.message();
    if (!directory) return "Path is not a directory: " + path.string();
    try {
        if (!isSingleZarrVolumeDir(path)) {
            return "Not a zarr volume (expected volume metadata plus chunk-level "
                   ".zarray or zarr.json).";
        }
    } catch (const fs::filesystem_error& error) {
        return "Could not inspect path: " + std::string(error.what());
    }
    return {};
}

}

VolumePkg::VolumePkg() = default;
VolumePkg::~VolumePkg() = default;

std::shared_ptr<VolumePkg> VolumePkg::open(const fs::path& path, const vc::project::LoadOptions& opts)
{
    auto p = std::shared_ptr<VolumePkg>(new VolumePkg());
    p->document_ = vc::project::ProjectDocument::load(path);
    p->path_ = p->document_.path();
    p->opts_ = opts;
    p->readDocument();
    if (!opts.deferResolution) p->resolveAll();
    return p;
}

bool VolumePkg::writable() const { return document_.writable(); }
std::string VolumePkg::name() const { return name_; }
void VolumePkg::setName(const std::string& v)
{
    auto data = document_.data();
    data["name"] = v;
    document_.replace(std::move(data));
    name_ = v;
}

void VolumePkg::readDocument()
{
    const auto& data = document_.data();
    name_ = data.at("name").get<std::string>();
    const auto entries = [&](const char* key) {
        std::vector<vc::project::Entry> out;
        for (const auto& entry : data.at(key))
            out.push_back({entry.at("location"), entry.at("tags").get<std::vector<std::string>>(),
                           entry.value("channels", std::vector<std::string>{})});
        return out;
    };
    volumes_ = entries("volumes");
    normalGrids_ = entries("normal_grids");
    lasagnaDatasets_ = entries("lasagna_datasets");
    const auto& view = data.at("view");
    const auto selection = [&](const char* key) -> std::optional<std::string> {
        const auto value = view.value(key, std::string{});
        return value.empty() ? std::nullopt : std::optional(value);
    };
    selectedLasagnaDataset_ = selection("selected_lasagna_dataset");
    selectedFiberInferenceDataset_ = selection("selected_fiber_inference_dataset");
    lasagnaNormalChoices_ = view.value("lasagna_normal_choices", std::set<std::string>{});
    currentVolumeId_ = view.value("current_volume", std::string{});
    focusBounds_.reset();
    focusBoundsEnabled_ = false;
    if (const auto saved = view.find("focus_bounds"); saved != view.end() && saved->is_object()) {
        focusBounds_ = boundsFromJson(*saved);
        focusBoundsEnabled_ = focusBounds_ && saved->value("enabled", false);
    }
}

std::string VolumePkg::entryOwner(const std::string&) const { return {}; }

namespace {
// Keep resources inside the project tree portable; external paths stay absolute.
std::string portableResource(const std::string& location, const fs::path& directory) {
    if (location.empty() || vcr::zarr::isRemote(location)) return location;
    const auto path = vc::project::resolveLocalPath(location);
    if (!path.is_absolute()) return location;
    const auto relative = path.lexically_normal().lexically_relative(directory);
    if (relative.empty() || *relative.begin() == "..") return location;
    return relative.generic_string();
}
std::vector<std::string> portableTags(std::vector<std::string> tags, const fs::path& directory) {
    for (auto& tag : tags)
        for (const std::string prefix : {"vc-lasagna-derived:", "vc-lasagna-manifest:"})
            if (tag.starts_with(prefix)) tag = prefix + portableResource(tag.substr(prefix.size()), directory);
    return tags;
}
const char* resourceKey(const std::string& kind) {
    if (kind == "volume") return "volumes";
    if (kind == "normal_grid") return "normal_grids";
    return "lasagna_datasets";
}
nlohmann::json entryJson(const vc::project::Entry& entry) {
    nlohmann::json json{{"location", entry.location}, {"tags", entry.tags}};
    if (!entry.channels.empty()) json["channels"] = entry.channels;
    return json;
}
}
bool VolumePkg::writeEntry(const char* kind, const vc::project::Entry& entry)
{
    auto data = document_.data();
    auto& entries = data[resourceKey(kind)];
    auto found = std::find_if(entries.begin(), entries.end(), [&](const auto& e) { return e.at("location") == entry.location; });
    if (found != entries.end()) {
        if (*found == entryJson(entry)) return false;
        *found = entryJson(entry);
    } else entries.push_back(entryJson(entry));
    document_.replace(std::move(data));
    return true;
}
nlohmann::json VolumePkg::viewJson() const
{
    auto view = nlohmann::json::object();
    if (selectedLasagnaDataset_) view["selected_lasagna_dataset"] = *selectedLasagnaDataset_;
    if (selectedFiberInferenceDataset_) view["selected_fiber_inference_dataset"] = *selectedFiberInferenceDataset_;
    if (!lasagnaNormalChoices_.empty()) view["lasagna_normal_choices"] = lasagnaNormalChoices_;
    if (!currentVolumeId_.empty()) view["current_volume"] = currentVolumeId_;
    if (focusBounds_) view["focus_bounds"] = boundsJson(*focusBounds_, focusBoundsEnabled_);
    return view;
}
std::string VolumePkg::annotationNormalSource() const
{
    const auto fiber = selectedFiberInferenceDataset();
    if (fiber.empty() || lasagnaNormalChoices_.contains(fiber)) return "lasagna";
    // A dataset not attached to the project is checked by its manifest when used.
    const auto location = portableResource(fiber, directory());
    const bool attached = std::any_of(lasagnaDatasets_.begin(), lasagnaDatasets_.end(),
                                      [&](const auto& entry) { return entry.location == location; });
    return !attached || hasPredictedFiberNormals(fiber) ? "fiber" : "lasagna";
}

void VolumePkg::setAnnotationNormalSource(std::string source)
{
    if (source != "fiber" && source != "lasagna")
        throw std::invalid_argument("Annotation normal source must be fiber or lasagna");
    const auto fiber = selectedFiberInferenceDataset();
    if (source == "lasagna" && !fiber.empty())
        lasagnaNormalChoices_.insert(fiber);
    else
        lasagnaNormalChoices_.erase(fiber);
    if (source == "fiber" && annotationNormalSource() != "fiber")
        throw std::invalid_argument("The selected fiber dataset has no predicted normals");
    writeView();
}

void VolumePkg::writeView()
{
    if (!writable()) return; // Read-only projects may still be explored.
    auto data = document_.data();
    data["view"] = viewJson();
    try { document_.replace(std::move(data)); }
    catch (...) { readDocument(); throw; }
}

bool VolumePkg::reload()
{
    const auto volumes = volumes_, grids = normalGrids_, lasagna = lasagnaDatasets_;
    document_ = vc::project::ProjectDocument::load(path_);
    readDocument();
    if (volumes_ == volumes && normalGrids_ == grids && lasagnaDatasets_ == lasagna)
        return false;
    if (!opts_.deferResolution)
        followEntries(volumes);
    return true;
}

void VolumePkg::followEntries(const std::vector<vc::project::Entry>& previous)
{
    const auto backingEntry = [&](const Volume& volume) -> const vc::project::Entry* {
        const auto location = loadedVolumeLocation(volume);
        for (const auto& entry : volumes_)
            if (entryBacksAttachmentLocation(entry.location, location, directory())) return &entry;
        return nullptr;
    };
    for (auto it = loadedVolumes_.begin(); it != loadedVolumes_.end();) {
        const auto* entry = it->second ? backingEntry(*it->second) : nullptr;
        const bool channelsChanged = entry && std::any_of(previous.begin(), previous.end(),
            [&](const auto& old) { return old.location == entry->location && old.channels != entry->channels; });
        if (!entry || channelsChanged) {
            volumeTagsByID_.erase(it->first);
            it = loadedVolumes_.erase(it);
            continue;
        }
        if (entry->tags.empty()) volumeTagsByID_.erase(it->first);
        else volumeTagsByID_[it->first] = entry->tags;
        ++it;
    }
    for (const auto& entry : volumes_)
        if (std::none_of(previous.begin(), previous.end(),
                         [&](const auto& old) { return old.location == entry.location && old.channels == entry.channels; }))
            resolveVolumeEntry(entry);
    resolvedNormalGridPaths_.clear();
    for (const auto& entry : normalGrids_) resolveNormalGridEntry(entry);
}

const std::vector<vc::project::Entry>& VolumePkg::volumeEntries() const { return volumes_; }
const std::vector<vc::project::Entry>& VolumePkg::normalGridEntries() const { return normalGrids_; }
std::vector<vc::project::Entry> VolumePkg::lasagnaDatasetEntries() const
{
    std::vector<vc::project::Entry> entries;
    std::copy_if(lasagnaDatasets_.begin(), lasagnaDatasets_.end(),
                 std::back_inserter(entries),
                 [](const auto& entry) {
                     return !vc::project::isFiberLasagnaEntry(entry);
                 });
    return entries;
}

std::vector<vc::project::Entry> VolumePkg::fiberInferenceDatasetEntries() const
{
    std::vector<vc::project::Entry> entries;
    std::copy_if(lasagnaDatasets_.begin(), lasagnaDatasets_.end(),
                 std::back_inserter(entries),
                 vc::project::isFiberLasagnaEntry);
    return entries;
}

const std::vector<vc::project::Entry>& VolumePkg::allLasagnaDatasetEntries() const
{
    return lasagnaDatasets_;
}

std::optional<vc::project::Entry>
VolumePkg::matchingVolumeEntry(const std::string& location) const
{
    auto entry = std::find_if(
        volumes_.begin(), volumes_.end(), [&](const auto& candidate) {
            return entryBacksAttachmentLocation(
                candidate.location, location, directory());
        });
    return entry == volumes_.end()
        ? std::nullopt
        : std::optional<vc::project::Entry>(*entry);
}

bool VolumePkg::addVolumeEntry(const std::string& location, std::vector<std::string> tags)
{
    if (location.empty()) return false;
    // Checked before the entry is written: an Open Data volume the catalog
    // does not name is not added. A deferred package checks on resolution.
    if (!opts_.deferResolution) vc::project::requireCatalogEntry(opts_.catalog.get(), location);
    std::string persistedLocation = portableResource(location, directory());
    if (vcr::zarr::isRemote(location)) {
        const auto spec = vc::parseRemoteVolumeSpec(location);
        if (spec.hasBaseScaleSelector)
            persistedLocation = spec.portableLocator;
    }
    for (const auto& e : volumes_) {
        // The location as given too: an explicit level 0 is canonicalized
        // to a selector-free locator, which dedupes only by exact string.
        if (samePersistedVolumeIdentity(e.location, persistedLocation) ||
            samePersistedVolumeIdentity(e.location, location) ||
            (!vcr::zarr::isRemote(e.location) && !vcr::zarr::isRemote(persistedLocation) &&
             vc::project::resolveLocalPath(e.location, directory()).lexically_normal() == vc::project::resolveLocalPath(persistedLocation, directory()).lexically_normal())) return false;
    }
    vc::project::Entry entry{persistedLocation, portableTags(std::move(tags), directory())};
    writeEntry("volume", entry);
    volumes_.push_back(std::move(entry));
    if (!opts_.deferResolution)
        resolveVolumeEntry(volumes_.back());
    return true;
}

VolumePkg::AttachVolumeResult VolumePkg::attachPreparedVolume(
    const std::string& location,
    std::vector<std::string> tags,
    const std::shared_ptr<Volume>& volume)
{
    if (location.empty() || !volume)
        throw std::invalid_argument("volume location and prepared volume are required");
    requireCatalogNaming(location, *volume);

    std::string persistedLocation = portableResource(location, directory());
    if (vcr::zarr::isRemote(location)) {
        const auto spec = vc::parseRemoteVolumeSpec(location);
        if (spec.hasBaseScaleSelector)
            persistedLocation = spec.portableLocator;
    }
    if (!loadedVolumeMatchesLocation(
            volume, persistedLocation, directory())) {
        throw std::invalid_argument(
            "prepared volume does not match its attachment location");
    }

    auto entry = std::find_if(
        volumes_.begin(), volumes_.end(), [&](const auto& candidate) {
            return entryBacksAttachmentLocation(
                candidate.location,
                persistedLocation,
                directory());
        });
    const bool backingEntryExists = entry != volumes_.end();
    const std::string volumeId = volume->id();
    auto loaded = loadedVolumes_.find(volumeId);
    if (loaded != loadedVolumes_.end() &&
        !loadedVolumeMatchesLocation(
            loaded->second, persistedLocation, directory())) {
        return AttachVolumeResult::VolumeIdConflict;
    }

    const bool insertVolume = loaded == loadedVolumes_.end();
    const bool insertEntry = !backingEntryExists;
    if (!insertVolume && !insertEntry)
        return AttachVolumeResult::AlreadyAttached;

    if (insertEntry) {
        // Written first: a failed write leaves the project as it was.
        vc::project::Entry added{persistedLocation, portableTags(std::move(tags), directory())};
        writeEntry("volume", added);
        volumes_.push_back(std::move(added));
    }
    if (insertVolume)
        loadedVolumes_.emplace(volumeId, volume);

    if (backingEntryExists && !entry->tags.empty())
        volumeTagsByID_[volumeId] = entry->tags;
    else if (insertEntry && !volumes_.back().tags.empty())
        volumeTagsByID_[volumeId] = volumes_.back().tags;

    return backingEntryExists ? AttachVolumeResult::AlreadyAttached
                              : AttachVolumeResult::Attached;
}

bool VolumePkg::addNormalGridEntry(const std::string& requestedLocation, std::vector<std::string> tags)
{
    const auto location = portableResource(requestedLocation, directory());
    if (location.empty()) return false;
    for (const auto& e : normalGrids_) if (e.location == location) return false;
    vc::project::Entry entry{location, portableTags(std::move(tags), directory())};
    writeEntry("normal_grid", entry);
    normalGrids_.push_back(std::move(entry));
    if (!opts_.deferResolution)
        resolveNormalGridEntry(normalGrids_.back());
    return true;
}

bool VolumePkg::addLasagnaDatasetEntry(const std::string& requestedLocation,
                                       std::vector<std::string> tags)
{
    const auto location = portableResource(requestedLocation, directory());
    if (location.empty()) return false;
    for (const auto& entry : lasagnaDatasets_)
        if (entry.location == location) return false;
    vc::project::Entry entry{location, portableTags(std::move(tags), directory())};
    writeEntry("lasagna_dataset", entry);
    lasagnaDatasets_.push_back(std::move(entry));
    return true;
}

VolumePkg::AttachLasagnaResult VolumePkg::attachPreparedLasagnaDataset(
    const std::string& requestedManifestLocation,
    std::vector<std::string> manifestTags,
    bool fiberInference,
    const std::vector<PreparedVolumeAttachment>& preparedVolumes)
{
    const auto manifestLocation = portableResource(requestedManifestLocation, directory());
    if (manifestLocation.empty())
        throw std::invalid_argument("Lasagna manifest location is required");
    auto hasTag = [](const std::vector<std::string>& tags, std::string_view tag) {
        return std::find(tags.begin(), tags.end(), tag) != tags.end();
    };
    auto addUniqueTags = [](std::vector<std::string>& target, const std::vector<std::string>& source) {
        for (const auto& tag : source) {
            if (!tag.empty() && std::find(target.begin(), target.end(), tag) == target.end())
                target.push_back(tag);
        }
    };
    // Role tags are recomputed by every attachment.
    auto removeFiberTag = [](std::vector<std::string>& tags) {
        std::erase(tags, std::string(vc::project::kFiberLasagnaTag));
        std::erase(tags, std::string(vc::project::kPredictedFiberNormalsTag));
    };
    removeFiberTag(manifestTags);
    if (fiberInference) {
        // The role tag stays last, where reattaching puts it.
        if (std::any_of(preparedVolumes.begin(), preparedVolumes.end(), [&](const auto& volume) {
                return hasTag(volume.tags, vc::project::kPredictedFiberNormalsTag);
            }))
            addUniqueTags(manifestTags, {std::string(vc::project::kPredictedFiberNormalsTag)});
        manifestTags.emplace_back(vc::project::kFiberLasagnaTag);
    }

    std::set<std::string> incomingLocations;
    std::vector<std::pair<std::string, std::string>> incomingIdLocations;
    for (const auto& prepared : preparedVolumes) {
        if (prepared.location.empty() || !prepared.volume) {
            throw std::invalid_argument(
                "prepared Lasagna volumes require a location and volume");
        }
        if (!incomingLocations.insert(prepared.location).second) {
            throw std::invalid_argument(
                "prepared Lasagna volumes contain duplicate source location: " +
                prepared.location);
        }
        const std::string id = prepared.volume->id();
        auto duplicateId = std::find_if(
            incomingIdLocations.begin(), incomingIdLocations.end(),
            [&](const auto& candidate) { return candidate.first == id; });
        if (duplicateId != incomingIdLocations.end()) {
            throw std::invalid_argument(
                "prepared Lasagna volumes contain duplicate volume id '" + id +
                "' for locations '" + duplicateId->second + "' and '" +
                prepared.location + "'");
        }
        incomingIdLocations.push_back({id, prepared.location});
        if (!loadedVolumeMatchesLocation(
                prepared.volume, prepared.location, directory())) {
            throw std::invalid_argument(
                "prepared Lasagna volume does not match its attachment location");
        }
        requireCatalogNaming(prepared.location, *prepared.volume);
        for (const auto& view : volumeViews(prepared.volume, prepared.channels)) {
            auto loaded = loadedVolumes_.find(view->id());
            if (loaded != loadedVolumes_.end() &&
                !loadedVolumeMatchesLocation(loaded->second, prepared.location, directory()))
                return AttachLasagnaResult::VolumeIdConflict;
        }
    }

    const auto oldLasagna = lasagnaDatasets_;
    const auto oldVolumes = volumes_;
    const auto oldLoaded = loadedVolumes_;
    const auto oldVolumeTags = volumeTagsByID_;
    const auto oldSelected = selectedLasagnaDataset_;
    const auto oldSelectedFiber = selectedFiberInferenceDataset_;
    bool changed = false;
    try {
        auto manifest = std::find_if(lasagnaDatasets_.begin(), lasagnaDatasets_.end(), [&](const auto& entry) {
            return entry.location == manifestLocation;
        });
        if (manifest == lasagnaDatasets_.end()) {
            lasagnaDatasets_.push_back({manifestLocation, manifestTags});
            manifest = std::prev(lasagnaDatasets_.end());
            changed = true;
        } else {
            auto tags = manifest->tags;
            removeFiberTag(tags);
            addUniqueTags(tags, manifestTags);
            if (tags != manifest->tags) {
                manifest->tags = std::move(tags);
                changed = true;
            }
        }

        // A fiber dataset needs no selection: an unset one defaults to the
        // attached datasets. Normals are never chosen here.
        if (fiberInference) {
            if (selectedLasagnaDataset_ == manifestLocation) {
                selectedLasagnaDataset_.reset();
                changed = true;
            }
        } else {
            if (!selectedLasagnaDataset_) {
                selectedLasagnaDataset_ = manifestLocation;
                changed = true;
            }
            if (selectedFiberInferenceDataset_ == manifestLocation) {
                selectedFiberInferenceDataset_.reset();
                changed = true;
            }
        }

        for (const auto& prepared : preparedVolumes) {
            std::string persistedLocation = portableResource(prepared.location, directory());
            const auto tags = portableTags(prepared.tags, directory());
            if (vcr::zarr::isRemote(prepared.location)) {
                const auto spec = vc::parseRemoteVolumeSpec(prepared.location);
                if (spec.hasBaseScaleSelector)
                    persistedLocation = spec.portableLocator;
            }
            auto entry = std::find_if(
                volumes_.begin(), volumes_.end(), [&](const auto& candidate) {
                    if (!prepared.channels.empty())
                        return sameAttachmentLocation(candidate.location, persistedLocation, directory());
                    return entryBacksAttachmentLocation(
                        candidate.location, persistedLocation,
                        directory());
                });
            if (entry == volumes_.end()) {
                volumes_.push_back({persistedLocation, tags, prepared.channels});
                entry = std::prev(volumes_.end());
                changed = true;
            } else {
                const auto oldTags = entry->tags;
                for (const auto& tag : tags) {
                    addUniqueTags(entry->tags, {tag});
                }
                if (entry->tags != oldTags) {
                        changed = true;
                }
            }
            if (entry->channels != prepared.channels) {
                entry->channels = prepared.channels;
                changed = true;
            }
            changed |= registerVolumeViews(prepared.volume, *entry);
        }
        if (!changed)
            return AttachLasagnaResult::AlreadyAttached;
        auto data = document_.data();
        data["volumes"] = nlohmann::json::array();
        data["lasagna_datasets"] = nlohmann::json::array();
        for (const auto& entry : volumes_) data["volumes"].push_back(entryJson(entry));
        for (const auto& entry : lasagnaDatasets_) data["lasagna_datasets"].push_back(entryJson(entry));
        data["view"] = viewJson();
        document_.replace(std::move(data));
    } catch (...) {
        lasagnaDatasets_ = oldLasagna;
        volumes_ = oldVolumes;
        loadedVolumes_ = oldLoaded;
        volumeTagsByID_ = oldVolumeTags;
        selectedLasagnaDataset_ = oldSelected;
        selectedFiberInferenceDataset_ = oldSelectedFiber;
        // Some of the writes may have landed: follow what the store holds.
        try { reload(); } catch (...) {}
        throw;
    }
    return AttachLasagnaResult::Attached;
}

bool VolumePkg::removeEntry(const std::string& requestedLocation)
{
    const auto location = portableResource(requestedLocation, directory());
    auto data = document_.data();
    bool removed = false;
    for (const auto* key : {"volumes", "normal_grids", "lasagna_datasets"}) {
        auto& entries = data[key];
        const auto count = entries.size();
        entries.erase(std::remove_if(entries.begin(), entries.end(), [&](const auto& e) { return e.at("location") == location; }), entries.end());
        removed |= count != entries.size();
    }
    if (!removed) return false;
    for (const auto* key : {"selected_lasagna_dataset", "selected_fiber_inference_dataset"})
        if (data["view"].value(key, std::string{}) == location) data["view"].erase(key);
    if (auto choices = data["view"].find("lasagna_normal_choices"); choices != data["view"].end())
        choices->erase(std::remove(choices->begin(), choices->end(), location), choices->end());
    document_.replace(std::move(data));
    const auto previous = volumes_;
    readDocument();
    if (selectedLasagnaDataset_ == location || selectedFiberInferenceDataset_ == location) {
        if (selectedLasagnaDataset_ == location) selectedLasagnaDataset_.reset();
        if (selectedFiberInferenceDataset_ == location) selectedFiberInferenceDataset_.reset();
        writeView();
    }
    if (!opts_.deferResolution)
        followEntries(previous);
    return true;
}

bool VolumePkg::setVolumeLevel(const std::string& volumeId, int level)
{
    const auto loaded = loadedVolumes_.find(volumeId);
    if (loaded == loadedVolumes_.end() || !loaded->second->isRemote())
        throw std::invalid_argument("only a loaded remote volume has a working level");
    const auto current = loaded->second->remoteLocator();
    const auto entry = std::find_if(volumes_.begin(), volumes_.end(), [&](const auto& candidate) {
        return entryBacksAttachmentLocation(candidate.location, current, directory());
    });
    if (entry == volumes_.end())
        throw std::invalid_argument("volume " + volumeId + " has no project entry");
    const auto source = vc::parseRemoteVolumeSpec(current).sourceUrl;
    auto updated = *entry;
    updated.location = vc::parseRemoteVolumeSpec(source + "#vc-base-scale=" + std::to_string(level)).portableLocator;
    if (updated.location == entry->location) return false;

    // Opened before the entry changes: a level that fails to open leaves the
    // project and the loaded volume as they were.
    auto reopened = openRemoteVolumeEntry(updated, opts_.catalog.get());
    if (reopened->id() != loaded->second->sourceVolumeId())
        throw std::runtime_error("volume " + volumeId + " opens as " + reopened->id() + " at level " +
                                 std::to_string(level));
    auto data = document_.data();
    for (auto& e : data["volumes"])
        if (e.at("location") == entry->location) e["location"] = updated.location;
    document_.replace(std::move(data));
    readDocument();
    registerVolumeViews(reopened, updated, true);
    return true;
}

std::string VolumePkg::selectedLasagnaDataset() const
{
    return selectedLasagnaDataset_.value_or(std::string{});
}

void VolumePkg::setSelectedLasagnaDataset(std::string location)
{
    if (location.empty()) {
        clearSelectedLasagnaDataset();
        return;
    }
    selectedLasagnaDataset_ = portableResource(location, directory());
    writeView();
}

void VolumePkg::clearSelectedLasagnaDataset()
{
    if (!selectedLasagnaDataset_) return;
    selectedLasagnaDataset_.reset();
    writeView();
}

std::string VolumePkg::selectedFiberInferenceDataset() const
{
    if (selectedFiberInferenceDataset_) return *selectedFiberInferenceDataset_;
    const auto entries = fiberInferenceDatasetEntries();
    const auto withNormals = std::find_if(entries.begin(), entries.end(), [&](const auto& entry) {
        return hasPredictedFiberNormals(entry.location);
    });
    if (withNormals != entries.end()) return withNormals->location;
    return entries.empty() ? std::string{} : entries.front().location;
}

bool VolumePkg::hasPredictedFiberNormals(const std::string& fiberDataset) const
{
    const auto location = portableResource(fiberDataset, directory());
    for (const auto& entry : lasagnaDatasets_)
        if (entry.location == location && vc::project::hasEntryTag(entry, vc::project::kPredictedFiberNormalsTag)) return true;
    // Attached before the dataset entry carried the tag: its volumes do.
    const auto manifestTag = "vc-lasagna-manifest:" + location;
    return std::any_of(volumes_.begin(), volumes_.end(), [&](const auto& entry) {
        return vc::project::hasEntryTag(entry, manifestTag) && vc::project::hasEntryTag(entry, vc::project::kPredictedFiberNormalsTag);
    });
}

void VolumePkg::setSelectedFiberInferenceDataset(std::string location)
{
    if (location.empty()) {
        clearSelectedFiberInferenceDataset();
        return;
    }
    selectedFiberInferenceDataset_ = portableResource(location, directory());
    writeView();
}

void VolumePkg::clearSelectedFiberInferenceDataset()
{
    if (!selectedFiberInferenceDataset_) return;
    selectedFiberInferenceDataset_.reset();
    writeView();
}

bool VolumePkg::hasVolumes() const { return !loadedVolumes_.empty(); }
bool VolumePkg::hasVolume(const std::string& id) const { return loadedVolumes_.count(id) > 0; }
std::size_t VolumePkg::numberOfVolumes() const { return loadedVolumes_.size(); }

std::vector<std::string> VolumePkg::volumeIDs() const
{
    std::vector<std::string> out;
    out.reserve(loadedVolumes_.size());
    for (const auto& [id, _] : loadedVolumes_) out.push_back(id);
    return out;
}

bool VolumePkg::hasLoadedVolumeEntry(const std::string& location) const
{
    for (const auto& [id, volume] : loadedVolumes_) {
        (void)id;
        if (volume && volume->isRemote() &&
            samePersistedVolumeIdentity(volume->remoteLocator(), location))
            return true;
    }
    return false;
}

std::shared_ptr<Volume> VolumePkg::volume(const std::string& id) const
{
    auto it = loadedVolumes_.find(id);
    if (it == loadedVolumes_.end()) return nullptr;
    return it->second;
}

std::shared_ptr<Volume> VolumePkg::volume() const
{
    if (loadedVolumes_.empty()) return nullptr;
    return loadedVolumes_.begin()->second;
}

std::vector<fs::path> VolumePkg::normalGridPaths() const
{
    return resolvedNormalGridPaths_;
}

std::vector<std::string> VolumePkg::volumeTags(const std::string& volumeId) const
{
    auto it = volumeTagsByID_.find(volumeId);
    if (it == volumeTagsByID_.end()) return {};
    return it->second;
}

std::optional<vcr::catalog::OpenDataVolumeView> VolumePkg::catalogView(const std::string& volumeId) const
{
    const auto loaded = loadedVolumes_.find(volumeId);
    if (!opts_.catalog || loaded == loadedVolumes_.end() || !loaded->second->isRemote()) return std::nullopt;
    return opts_.catalog->volumeAt(loaded->second->remoteUrl(), loaded->second->baseScaleLevel());
}

const std::shared_ptr<const vcr::catalog::OpenDataManifest>& VolumePkg::adoptCatalog(
    std::shared_ptr<const vcr::catalog::OpenDataManifest> catalog)
{
    if (!catalog || catalog == opts_.catalog) return opts_.catalog;
    // An open volume keeps the frame it was opened in (annotationVolume): the
    // catalog that names it must not change.
    const auto sameView = [](const std::optional<vcr::catalog::OpenDataVolumeView>& a,
                             const std::optional<vcr::catalog::OpenDataVolumeView>& b) {
        if (!a || !b) return !a && !b;
        return a->sampleId == b->sampleId && a->volumeId == b->volumeId && a->level == b->level &&
               a->source == b->source;
    };
    for (const auto& [id, volume] : loadedVolumes_) {
        if (!volume->isRemote()) continue;
        const auto now = catalogView(id);
        if (sameView(now, catalog->volumeAt(volume->remoteUrl(), volume->baseScaleLevel()))) continue;
        throw std::runtime_error(
            now ? "The refreshed Open Data catalog names volume " + id +
                      " differently from the catalog this project opened with. Reopen the project to attach "
                      "the volumes it newly lists."
                : "The Open Data catalog lists volume " + id +
                      ", which this project opened without it. Reopen the project to attach Open Data volumes.");
    }
    // An open volume listed only through its dataset (a Lasagna group) has no
    // view, and a reopen skips it unless the catalog still lists it.
    for (const auto& [id, volume] : loadedVolumes_) {
        if (volume->isRemote() && vc::project::catalogNames(opts_.catalog.get(), volume->remoteUrl()) &&
            !vc::project::catalogNames(catalog.get(), volume->remoteUrl()))
            throw std::runtime_error("The refreshed Open Data catalog no longer lists volume " + id +
                                     ". Reopen the project to attach the volumes it newly lists.");
    }
    opts_.catalog = std::move(catalog);
    return opts_.catalog;
}

std::vector<std::string> VolumePkg::openDataVolumeLocations() const
{
    std::vector<std::string> locations;
    for (const auto& entry : volumes_)
        if (vc::project::isOpenDataBucketLocation(entry.location)) locations.push_back(entry.location);
    return locations;
}

void VolumePkg::recordUnopened(const vc::project::CatalogLookupError& error)
{
    Logger()->warn("{}", error.what());
    if (std::none_of(unopenedOpenDataVolumes_.begin(), unopenedOpenDataVolumes_.end(),
                     [&](const auto& unopened) { return unopened.location == error.location(); }))
        unopenedOpenDataVolumes_.push_back({error.location(), error.failure(), error.what()});
}

void VolumePkg::requireCatalogNaming(const std::string& location, const Volume& volume) const
{
    vc::project::requireCatalogEntry(opts_.catalog.get(), location);
    const auto uuid = vc::project::catalogVolumeMetadata(opts_.catalog.get(), location).value("uuid", std::string{});
    if (!uuid.empty() && volume.sourceVolumeId() != uuid)
        throw std::invalid_argument("volume " + volume.id() + " at " + location +
                                    " was not named by the project's Open Data catalog, which names it " + uuid);
}

bool VolumePkg::isRemote() const
{
    auto anyRemote = [](const std::vector<vc::project::Entry>& v) {
        return std::any_of(v.begin(), v.end(),
                           [](const auto& e) { return vcr::zarr::isRemote(e.location); });
    };
    return anyRemote(volumes_) || anyRemote(normalGrids_);
}

void VolumePkg::resolveAll()
{
    loadedVolumes_.clear();
    volumeTagsByID_.clear();
    resolvedNormalGridPaths_.clear();
    unopenedOpenDataVolumes_.clear();
    struct RemoteVolumeResult {
        std::shared_ptr<Volume> volume;
        std::string error;
        std::optional<vc::project::CatalogLookupError> catalogError;
    };

    std::vector<std::size_t> remoteIndices;
    remoteIndices.reserve(volumes_.size());
    for (std::size_t i = 0; i < volumes_.size(); ++i) {
        if (vcr::zarr::isRemote(volumes_[i].location)) {
            remoteIndices.push_back(i);
        }
    }

    std::vector<RemoteVolumeResult> remoteResults(volumes_.size());
    if (!remoteIndices.empty()) {
        auto loadRemote = [this, &remoteResults](std::size_t i) {
            const auto& entry = volumes_[i];
            try {
                // Explicit channel views can reference a compound pyramid's
                // subgroup (e.g. compound.zarr/sd2), not just a .zarr root.
                if (entry.channels.empty() && !isDirectRemoteZarrLocation(entry.location)) {
                    remoteResults[i] = {nullptr, kDirectRemoteZarrRequired};
                    return;
                }
                remoteResults[i] = {
                    openRemoteVolumeEntry(entry, opts_.catalog.get()), {}, {}};
            } catch (const vc::project::CatalogLookupError& ex) {
                remoteResults[i] = {nullptr, ex.what(), ex};
            } catch (const std::exception& ex) {
                remoteResults[i] = {nullptr, ex.what()};
            } catch (...) {
                remoteResults[i] = {nullptr, "unknown remote volume error"};
            }
        };

        std::atomic<std::size_t> next{0};
        auto worker = [&]() {
            for (;;) {
                const auto index = next.fetch_add(1, std::memory_order_relaxed);
                if (index >= remoteIndices.size()) return;
                loadRemote(remoteIndices[index]);
            }
        };

        const auto hardware = std::thread::hardware_concurrency();
        const std::size_t workerCount = std::min<std::size_t>(
            remoteIndices.size(),
            std::max<std::size_t>(
                1, std::min<std::size_t>(hardware == 0 ? 4 : hardware, 8)));
        std::vector<std::future<void>> workers;
        workers.reserve(workerCount - 1);
        for (std::size_t i = 1; i < workerCount; ++i) {
            try {
                workers.emplace_back(std::async(std::launch::async, worker));
            } catch (const std::system_error& ex) {
                Logger()->warn(
                    "Could not start all remote volume workers; continuing "
                    "with {} worker(s): {}",
                    workers.size() + 1, ex.what());
                break;
            }
        }
        worker();
        for (auto& future : workers) future.get();
    }

    for (std::size_t i = 0; i < volumes_.size(); ++i) {
        const auto& entry = volumes_[i];
        if (!vcr::zarr::isRemote(entry.location)) {
            resolveVolumeEntry(entry);
            continue;
        }
        auto resolved = std::move(remoteResults[i]);
        if (resolved.catalogError) {
            // Left unopened, its entry as it is.
            if (opts_.failOnRemoteError) throw *resolved.catalogError;
            recordUnopened(*resolved.catalogError);
            continue;
        }
        if (!resolved.volume) {
            if (opts_.failOnRemoteError) {
                throw std::runtime_error(
                    "Failed to load remote zarr volume '" + entry.location +
                    "': " + resolved.error);
            }
            Logger()->warn("Failed to load remote zarr volume '{}': {}",
                           entry.location, resolved.error);
            continue;
        }
        try { registerVolumeViews(resolved.volume, entry); }
        catch (const std::exception& ex) {
            if (opts_.failOnRemoteError) throw;
            Logger()->warn("Failed to load remote volume '{}': {}", entry.location, ex.what());
        }
    }

    for (const auto& e : normalGrids_) resolveNormalGridEntry(e);
}

void VolumePkg::resolveDeferredEntries()
{
    opts_.deferResolution = false;
    resolveAll();
}

bool VolumePkg::registerVolumeViews(const std::shared_ptr<Volume>& volume,
                                   const vc::project::Entry& entry, bool replace)
{
    const auto views = volumeViews(volume, entry.channels);
    std::set<std::string> ids;
    for (const auto& view : views) {
        ids.insert(view->id());
        const auto existing = loadedVolumes_.find(view->id());
        if (existing != loadedVolumes_.end() &&
            !loadedVolumeMatchesLocation(existing->second, loadedVolumeLocation(*volume), directory()) &&
            !(replace && existing->second->sourceLocation() == volume->sourceLocation()))
            throw std::runtime_error("duplicate volume id from different sources: " + view->id());
    }
    bool changed = false;
    // Reattaching a changed channel declaration also retires obsolete views.
    for (auto it = loadedVolumes_.begin(); it != loadedVolumes_.end();) {
        if (it->second->sourceVolumeId() == volume->sourceVolumeId() && !ids.contains(it->first)) {
            volumeTagsByID_.erase(it->first);
            it = loadedVolumes_.erase(it);
            changed = true;
        } else ++it;
    }
    for (const auto& view : views) {
        auto& current = loadedVolumes_[view->id()];
        if (!current || replace || current->channel() != view->channel() || current->name() != view->name()) {
            current = view;
            changed = true;
        }
        volumeTagsByID_[view->id()] = entry.tags;
    }
    return changed;
}

void VolumePkg::resolveVolumeEntry(const vc::project::Entry& e)
{
    if (vcr::zarr::isRemote(e.location)) {
        try {
            if (e.channels.empty() && !isDirectRemoteZarrLocation(e.location)) {
                Logger()->warn("Skipping remote volume location '{}': {}",
                               e.location, kDirectRemoteZarrRequired);
                return;
            }
            auto v = openRemoteVolumeEntry(e, opts_.catalog.get());
            registerVolumeViews(v, e);
            return;
        } catch (const vc::project::CatalogLookupError& ex) {
            if (opts_.failOnRemoteError) throw;
            recordUnopened(ex);
        } catch (const std::exception& ex) {
            if (opts_.failOnRemoteError) {
                throw;
            }
            Logger()->warn("Failed to load remote zarr volume '{}': {}", e.location, ex.what());
        }

        return;
    }

    const auto path = vc::project::resolveLocalPath(e.location, directory());
    if (!fs::exists(path)) {
        Logger()->warn("Skipping volume '{}': path does not exist", e.location);
        return;
    }
    auto loadOne = [&](const fs::path& vp) {
        try {
            auto v = Volume::New(vp, vc::project::catalogVolumeMetadata(opts_.catalog.get(), e.location));
            registerVolumeViews(v, e);
        } catch (const std::exception& ex) {
            Logger()->warn("Failed to load volume '{}': {}", vp.string(), ex.what());
        }
    };
    if (isSingleZarrVolumeDir(path)) {
        loadOne(path);
    } else {
        for (const auto& child : immediateSubdirs(path)) {
            if (isSingleZarrVolumeDir(child)) loadOne(child);
        }
    }
}

void VolumePkg::resolveNormalGridEntry(const vc::project::Entry& e)
{
    if (vcr::zarr::isRemote(e.location)) {
        Logger()->warn("Remote normal_grid entry '{}' not yet supported.", e.location);
        return;
    }
    const auto path = vc::project::resolveLocalPath(e.location, directory());
    if (!fs::exists(path)) {
        Logger()->warn("Skipping normal_grid '{}': path does not exist", e.location);
        return;
    }
    if (isNormalGridDir(path)) {
        resolvedNormalGridPaths_.push_back(path);
    } else {
        for (const auto& child : immediateSubdirs(path)) {
            if (isNormalGridDir(child)) resolvedNormalGridPaths_.push_back(child);
        }
    }
}

void VolumePkg::setFocusBounds(std::optional<Rect3D> bounds, bool enabled)
{
    if (bounds) {
        for (int axis = 0; axis < 3; ++axis) {
            if (!std::isfinite(bounds->low[axis]) || !std::isfinite(bounds->high[axis]))
                throw std::invalid_argument("Project focus bounds must be finite");
            if (bounds->low[axis] > bounds->high[axis])
                std::swap(bounds->low[axis], bounds->high[axis]);
        }
    }
    focusBounds_ = bounds;
    focusBoundsEnabled_ = enabled && bounds.has_value();
    writeView();
}

void VolumePkg::setCurrentVolumeId(const std::string& id)
{
    if (currentVolumeId_ == id) return;
    currentVolumeId_ = id;
    writeView();
}

std::vector<std::shared_ptr<Volume>> vc::project::projectVolumes(const VolumePkg& pkg)
{
    std::vector<std::shared_ptr<Volume>> volumes;
    for (const auto& id : pkg.volumeIDs()) {
        try {
            if (auto volume = pkg.volume(id)) volumes.push_back(std::move(volume));
        } catch (const std::exception&) {
            // An unreadable volume is not part of the frame.
        }
    }
    return volumes;
}

std::optional<vc::project::AnnotationVolume> vc::project::referenceVolume(
    const VolumePkg* pkg, const std::vector<std::shared_ptr<Volume>>& volumes)
{
    std::optional<AnnotationVolume> reference;
    for (const auto& volume : volumes) {
        if (!volume) continue;
        auto own = annotationVolume(pkg, *volume);
        if (own.volume.empty()) continue;
        own.scale = 1;
        const bool finer = own.voxelSizeUm && (!reference || !reference->voxelSizeUm ||
                                               *own.voxelSizeUm < *reference->voxelSizeUm);
        if (!reference || finer) reference = std::move(own);
    }
    return reference;
}

vc::project::AnnotationVolume vc::project::annotationVolume(const VolumePkg* pkg, const Volume& volume)
{
    const auto positive = [](std::optional<double> value) {
        return value && std::isfinite(*value) && *value > 0 ? value : std::nullopt;
    };
    if (const auto view = pkg ? pkg->catalogView(volume.id()) : std::nullopt) {
        const auto* sample = pkg->catalog()->findSample(view->sampleId);
        return {{view->volumeId, std::ldexp(1.0, -view->level)},
                positive(sample->findVolume(view->volumeId)->pixelSizeUm)};
    }
    const double scale = std::ldexp(1.0, -volume.baseScaleLevel());
    return {{volume.sourceVolumeId(), scale}, positive(volume.voxelSize() * scale)};
}
