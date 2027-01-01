#include "SurfaceCatalog.hpp"
#include <vc_object_store/objects/GeometryCoordinates.hpp>
#include <vc_object_store/store/GeometryViews.hpp>
#include "ObjectStoreRegions.hpp"
#include "vc/core/types/Volume.hpp"
#include "vc/core/util/QuadSurface.hpp"
#include <vc_object_store/objects/CatalogStore.hpp>
#include <vc_object_store/objects/GeometryCoordinates.hpp>
#include <vc_object_store/store/GeometryViews.hpp>
#include <vc_object_store/Uuid.hpp>
#include <vc_object_store/objects/StoreReader.hpp>
#include <nlohmann/json.hpp>

namespace {
using namespace vc::objects;

struct Listing {
    std::vector<SurfaceCatalog::Row> rows;
    // The surfaces read: those missing from rows left the listing.
    std::optional<std::vector<std::string>> requested;
};

// Open Data catalogs hold each surface once per scan of a sample, every copy
// mapped into the others through the catalog's scan-to-scan registrations.
// A copy reached only through one of those is another scan's; superseded
// volumes and users' registrations are not.
bool otherScanCopy(const VolumeTransforms& transforms, const nlohmann::json& meta, const std::string& volume)
{
    const auto coordinates = meta.value("coordinates", nlohmann::json::object());
    const auto source = coordinates.value("volume_uuid", nlohmann::json(nullptr));
    if (!source.is_string()) return false;
    const auto resolution = transforms.resolve(source.get<std::string>(), volume);
    if (resolution.status != vcr::catalog::TransformStatus::Resolved) return false;
    const auto& path = resolution.resolved().path;
    // Steps are registration keys, inverse ones prefixed.
    return std::any_of(path.begin(), path.end(), [](const std::string& step) {
        return step.starts_with("catalog:") || step.starts_with("inverse:catalog:");
    });
}

// The published segment a catalog surface is a copy of; empty for others.
std::string catalogSegment(const nlohmann::json& meta)
{
    const auto catalog = meta.value("catalog", nlohmann::json::object());
    if (!catalog.is_object() || !catalog.contains("segment") || !catalog["segment"].is_string()) return {};
    return catalog.value("sample", std::string{}) + '/' + catalog["segment"].get<std::string>();
}

// The rows of `requested` (all when nullopt) in the volume. Of a segment's
// copies the volume's own is listed, or one of another scan's when it has none.
// The copy is chosen with deleted ones included, so that deleting the listed one
// hides the segment instead of bringing up another copy.
Listing list(ObjectStoreSession& session, const std::vector<AttachmentIdentity>& listed, const VolumeVoxels& volume,
             const std::optional<std::vector<std::string>>& requested, const std::atomic_bool& cancel)
{
    Listing listing;
    listing.requested = requested;
    if (requested && requested->empty()) return listing;
    ObjectSelection selection;
    selection.kind = "surface";
    selection.volume = volume.volume;
    selection.targetScale = volume.scale;
    selection.includeUnbound = true;
    selection.includeRetired = true;
    if (requested) selection.uuids = *requested;
    std::map<AttachmentIdentity, std::shared_ptr<const VolumeTransforms>, decltype([](const auto& a, const auto& b) {
        return std::tie(a.storeUuid, a.generation) < std::tie(b.storeUuid, b.generation);
    })> transforms;
    std::set<std::string> own;
    std::map<std::string, SurfaceCatalog::Row> otherScans;
    for (auto& [attachment, record] : session.selectObjects(listed, selection)) {
        if (cancel.load()) break;
        auto& mapping = transforms[attachment];
        if (!mapping) mapping = std::make_shared<const VolumeTransforms>(session.volumeTransforms(attachment));
        const auto meta = nlohmann::json::parse(record.meta);
        const auto segment = catalogSegment(meta);
        // Which copy is listed depends on the others: read them all.
        if (requested && !segment.empty()) return list(session, listed, volume, std::nullopt, cancel);
        SurfaceCatalog::Row row;
        row.mapping = mapping->toVolume(meta, volume.volume, volume.scale);
        row.record = std::move(record);
        row.source = attachment;
        if (!segment.empty() && otherScanCopy(*mapping, meta, volume.volume)) {
            const auto [kept, added] = otherScans.try_emplace(segment, row);
            if (!added && row.record.uuid < kept->second.record.uuid) kept->second = std::move(row);
            continue;
        }
        if (!segment.empty()) own.insert(segment);
        if (!row.record.retired) listing.rows.push_back(std::move(row));
    }
    for (auto& [segment, row] : otherScans)
        if (!own.contains(segment) && !row.record.retired) listing.rows.push_back(std::move(row));
    return listing;
}
}

bool SurfaceCatalog::Row::fromCatalog() const
{
    return catalogReference(record).has_value();
}

SurfaceCatalog::SurfaceCatalog(std::shared_ptr<ObjectStoreSession> session, QObject* parent)
    : QObject(parent), session_(std::move(session))
{
}

SurfaceCatalog::~SurfaceCatalog()
{
    if (cancelled_) cancelled_->store(true);
}

void SurfaceCatalog::setSource(const std::optional<AttachmentIdentity>& attachment, std::shared_ptr<Volume> volume,
                               const VolumeVoxels& voxels)
{
    if (attachment_ == attachment && volume_ == volume && voxels_ == voxels) return;
    // Changing working levels does not remove any surfaces. Keep the rows and
    // selection until their mappings in the new frame arrive.
    const bool keepRows = attachment_ == attachment && volume_ && volume &&
                          voxels_.volume == voxels.volume;
    attachment_ = attachment;
    volume_ = std::move(volume);
    voxels_ = voxels;
    restart(keepRows);
}

void SurfaceCatalog::readNow(const std::vector<std::string>& uuids)
{
    if (!volume_) return;
    const std::atomic_bool notCancelled{false};
    auto listing = list(*session_, sources(), voxels_, uuids, notCancelled);
    for (const auto& uuid : uuids) rows_.erase(uuid);
    for (auto& row : listing.rows) rows_[row.record.uuid] = std::move(row);
    emit rowsChanged();
}

std::vector<AttachmentIdentity> SurfaceCatalog::sources() const
{
    std::vector<AttachmentIdentity> sources;
    if (!volume_) return sources;
    if (attachment_) sources.push_back(*attachment_);
    return sources;
}

void SurfaceCatalog::restart(bool keepRows)
{
    ++generation_;
    if (cancelled_) cancelled_->store(true);
    cancelled_.reset();
    busy_ = false;
    pendingFull_ = false;
    pending_.clear();
    if (!keepRows) rows_.clear();
    loading_ = false;
    if (!error_.isEmpty()) { error_.clear(); emit errorChanged(error_); }
    emit rowsChanged();
    read(std::nullopt);
}

void SurfaceCatalog::handle(const StoreSessionEvent& event)
{
    const auto listed = sources();
    if (event.kind != StoreSessionEvent::Kind::Committed ||
        std::find(listed.begin(), listed.end(), event.attachment) == listed.end())
        return;
    // A registration can bring any surface into (or out of) the volume.
    if (event.touches({"volume_transform", "volume_transform_choice"})) {
        read(std::nullopt);
        return;
    }
    std::vector<std::string> changed;
    for (const auto& change : event.changes)
        if (change.kind == "surface") changed.push_back(change.recordUuid);
    if (changed.empty()) return;
    std::sort(changed.begin(), changed.end());
    changed.erase(std::unique(changed.begin(), changed.end()), changed.end());
    read(changed);
    emit surfacesCommitted(changed);
}

const SurfaceCatalog::Row* SurfaceCatalog::row(const std::string& uuid) const
{
    const auto found = rows_.find(uuid);
    return found == rows_.end() ? nullptr : &found->second;
}

void SurfaceCatalog::read(std::optional<std::vector<std::string>> uuids)
{
    if (!uuids) {
        pendingFull_ = true;
        pending_.clear();
    } else if (!pendingFull_) {
        pending_.insert(uuids->begin(), uuids->end());
    }
    schedule();
}

// One read at a time, so results merge in commit order.
void SurfaceCatalog::schedule()
{
    const auto listed = sources();
    if (busy_ || listed.empty() || (!pendingFull_ && pending_.empty())) return;
    std::optional<std::vector<std::string>> requested;
    if (!std::exchange(pendingFull_, false)) requested = std::vector<std::string>(pending_.begin(), pending_.end());
    else loading_ = true;
    pending_.clear();
    busy_ = true;
    cancelled_ = std::make_shared<std::atomic_bool>(false);
    vc3d::store::background<Listing>(this,
        [session = session_, listed, volume = voxels_, requested, cancel = cancelled_]() {
            return list(*session, listed, volume, requested, *cancel);
        },
        [this, generation = generation_, requested](vc3d::store::Outcome<Listing> result) {
            if (generation != generation_) return;
            busy_ = false;
            if (!requested) loading_ = false;
            if (result.error != error_) { error_ = result.error; emit errorChanged(error_); }
            if (result.error.isEmpty()) {
                if (!result.value.requested) rows_.clear();
                else for (const auto& uuid : *result.value.requested) rows_.erase(uuid);
                for (auto& row : result.value.rows) rows_[row.record.uuid] = std::move(row);
                emit rowsChanged();
            }
            schedule();
        });
}

SurfaceCatalog::Opened SurfaceCatalog::open(const std::string& uuid, const std::optional<ObjectVersion>& at) const
{
    if (!volume_) throw std::runtime_error("Open a volume first");
    if (const auto* listed = row(uuid)) return open(session_, listed->source, voxels_, uuid, at);
    if (!attachment_) throw std::runtime_error("Attach an object store and open a volume first");
    return open(session_, *attachment_, voxels_, uuid, at);
}

SurfaceCatalog::Opened SurfaceCatalog::open(const std::shared_ptr<ObjectStoreSession>& session,
                                            const AttachmentIdentity& attachment, const VolumeVoxels& volume,
                                            const std::string& uuid, const std::optional<ObjectVersion>& at)
{
    Opened opened;
    auto& current = opened.current;
    session->readStore(attachment, [&](const StoreReader& reader, const auto&) {
        const auto activeGeneration = reader.status().generation;
        auto revision = at?reader.objectsAtVersions({*at}).front():reader.currentObject(uuid);
        if (!revision || revision->deleted || revision->objectUuid!=util::canonicalUuid(uuid) ||
            (!at&&revision->record.retired) || revision->record.kind != "surface")
            throw std::runtime_error("The surface is no longer in the object store");
        if(at){
            const auto head=reader.currentObject(uuid);
            current=head&&!head->record.retired&&head->reference()==revision->reference();
        }
        if (!revision->geometryRevision) throw NoGeometry("The surface has no geometry");
        const GeometrySnapshot snapshot(reader);
        const auto view = snapshot.surface(*revision).viewTransformedAt(volume.volume,volume.scale);
        opened.surface = load_quad_from_store(reader,*revision,true,&view);
        opened.view = view.frame();
        opened.pin = pinOf(attachment, *revision, activeGeneration);
    });
    opened.surface->setChannelLoader(store_channel_loader(session, attachment, *opened.pin.geometryRevision));
    // Past revisions are viewed; edits continue from the current one.
    opened.editable = current && session->writable(attachment);
    return opened;
}

std::vector<std::vector<SurfaceProximityHit>> SurfaceCatalog::nearest(
    ObjectStoreSession& session, const std::vector<AttachmentIdentity>& sources, const VolumeVoxels& volume,
    const std::vector<std::string>& uuids, const std::vector<std::array<double, 3>>& points, double tolerance)
{
    std::vector<std::vector<SurfaceProximityHit>> result(points.size());
    if (uuids.empty() || points.empty()) return result;
    SurfaceProximityQuery query;
    query.volume = volume.volume;
    query.targetScale = volume.scale;
    query.uuids = uuids;
    query.tolerance = tolerance;
    auto found = session.nearestSurfaces(sources, query, points);
    for (size_t i = 0; i < points.size(); ++i)
        for (auto& hit : found[i]) result[i].push_back(std::move(hit.hit));
    return result;
}

SurfaceCatalog::ToolStore SurfaceCatalog::toolStore() const
{
    if (!attachment_ || !volume_) throw std::runtime_error("Attach an object store and open a volume first.");
    if (!session_->writable(*attachment_)) throw std::runtime_error("The object store is read-only.");
    if (session_->hosted(*attachment_))
        throw std::runtime_error("Command-line tools open a store file; they cannot use a hosted store yet.");
    return {session_->path(*attachment_), voxels_};
}

std::string SurfaceCatalog::create(QuadSurface& surface, const std::string& name, const SurfaceProvenance& provenance,
                                   const std::vector<std::string>& tags)
{
    if (!attachment_ || !volume_) throw std::runtime_error("Attach an object store and open a volume first");
    const auto uuid = util::newUuid();
    auto request = session_->newRequest(*attachment_);
    request.expectedObjects = {{uuid, std::nullopt}};
    request.operations = create_quad_operations(uuid, surface, name, tags, volumeCoordinates(voxels_), provenance);
    session_->submit(*attachment_, request);
    surface.id = uuid;
    return uuid;
}

void SurfaceCatalog::Crossings::requireComplete() const
{
    if (!complete || !remote.empty())
        throw std::runtime_error("Incomplete surface intersections; fetch the missing surfaces or narrow the selection before deriving annotations");
}

SurfaceCatalog::Crossings SurfaceCatalog::RegionInput::region(const RegionSlice& slice,
                                                             const std::function<bool()>& cancelled) const
{
    auto remaining = options;
    auto& selected = remaining.uuids.value();
    std::erase_if(selected, [&](const auto& uuid) { return displayed.contains(uuid); });
    Crossings result;
    // A resident-only selection needs no store query.
    if (!selected.empty()) result = SurfaceCatalog::region(*session, sources, volume, slice, remaining, cancelled);
    for (const auto& [uuid, surface] : displayed) {
        if (cancelled && cancelled()) { result.complete = false; break; }
        auto crossings = surface->region(uuid, slice, [&](const auto&) { return cancelled && cancelled(); }, options.outputByteBudget);
        result.complete = result.complete && crossings.complete();
        for (auto& run : crossings.runs) result.runs.push_back(std::move(run));
    }
    return result;
}

SurfaceCatalog::Crossings SurfaceCatalog::region(ObjectStoreSession& session, const std::vector<AttachmentIdentity>& sources,
                                                 const VolumeVoxels& volume, const RegionSlice& slice, RegionOptions options,
                                                 const std::function<bool()>& cancelled)
{
    options.kind = "surface";
    options.volume = volume.volume;
    options.targetScale = volume.scale;
    const auto isCancelled = [&] { return cancelled && cancelled(); };
    if (isCancelled()) return {{}, false, {}};
    Crossings crossings;
    for (auto& [attachment, result] : session.geometryRegion(sources, slice, options,
                                                             [&](const auto&) { return isCancelled(); })) {
        crossings.complete = crossings.complete && result.complete();
        for (auto& run : result.runs) crossings.runs.push_back(std::move(run));
        for (auto& uuid : result.remote) crossings.remote.emplace_back(attachment, std::move(uuid));
    }
    return crossings;
}

