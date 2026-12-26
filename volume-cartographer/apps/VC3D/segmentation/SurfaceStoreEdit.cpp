#include "segmentation/SurfaceStoreEdit.hpp"

#include "ObjectStoreRegions.hpp"
#include <vc_object_store/store/GeometryViews.hpp>
#include <vc_object_store/objects/StoreReader.hpp>
#include "vc/core/util/QuadSurface.hpp"
#include "vc/tracer/Tracer.hpp"
#include <utility>

#include <set>

using namespace vc::objects;

SurfaceStoreEdit::SurfaceStoreEdit(std::shared_ptr<ObjectStoreSession> session, PinnedObject pin,
                                 std::optional<vc::objects::ViewFrame> view)
    : _session(std::move(session)), _uuid(pin.reference().objectUuid), _pin(pin), _origin(std::move(pin)),
      _view(std::move(view))
{
    if (!_pin.geometryRevision) throw std::runtime_error("The surface has no geometry");
}

PinnedObject SurfaceStoreEdit::pin() const
{
    std::lock_guard lock(_mutex);
    return _pin;
}

void SurfaceStoreEdit::repin(const TransactionReceipt& receipt, bool followCommit)
{
    if (_collections) {
        if (followCommit)
            _collections->snapshot.commitSequence = receipt.commitSequence.value_or(_collections->snapshot.commitSequence);
        if (const auto owner = receipt.objectReference(_uuid)) _collections->owner = *owner;
        for (auto& collection : _collections->collections)
            if (const auto reference = receipt.objectReference(collection.uuid)) collection.reference = *reference;
    }
    const auto reference = receipt.objectReference(_uuid);
    if (!reference || *reference == _pin.reference()) return;
    const auto committed = _session->objectsAtVersions(
        _pin.attachment, {*reference});
    if (!committed.front()) throw std::runtime_error("the saved surface version cannot be read back");
    _pin = pinOf(_pin.attachment, *committed.front(), receipt.generation);
}

void SurfaceStoreEdit::watchAttachedCollections(const AttachedCollectionsSnapshot& snapshot)
{
    std::lock_guard lock(_mutex);
    if (snapshot.owner != _pin.reference()) throw std::runtime_error("Surface changed while loading corrections; reopen it");
    _collections = snapshot;
}

void SurfaceStoreEdit::guardAttached(TransactionRequest& request) const
{
    expectObject(request, _pin.reference());
    if (!_collections) return;
    request.storeUuid = _collections->snapshot.storeUuid;
    request.generation = _collections->snapshot.generation;
    request.expectedCommitSequence = _collections->snapshot.commitSequence;
    for (const auto& collection : _collections->collections)
        if (collection.reference) expectObject(request, *collection.reference);
}

void SurfaceStoreEdit::saveAttachedCollections(AttachedCollectionsSnapshot& snapshot,
    const std::vector<AttachedCollection>& collections, const nlohmann::json& coordinates)
{
    std::lock_guard lock(_mutex);
    settlePending();
    if (!_collections || _collections->role != snapshot.role || _collections->owner.objectUuid != snapshot.owner.objectUuid)
        throw std::runtime_error("Attached collections were not loaded by this editor");
    auto next = *_collections;
    const auto receipt = replaceAttachedCollections(*_session, _pin.attachment, next, collections, coordinates);
    _collections = std::move(next);
    repin(receipt);
    snapshot = *_collections;
}

TransactionReceipt SurfaceStoreEdit::submitAttached(TransactionRequest request)
{
    std::lock_guard lock(_mutex);
    settlePending();
    guardAttached(request);
    const auto receipt = _session->submit(_pin.attachment, request);
    repin(receipt);
    return receipt;
}

void SurfaceStoreEdit::settlePending()
{
    if (!_pending) return;
    TransactionReceipt receipt;
    try {
        receipt = _session->resolvePending(_pin.attachment, *_pending);
    } catch (const TransactionConflict&) {
        _pending.reset();
        throw;
    } catch (const std::invalid_argument&) {
        // Resolved meanwhile (on reattachment), or concluded: its receipt, if any.
        const auto request = *std::exchange(_pending, std::nullopt);
        if (const auto saved = _session->receipt(_pin.attachment, request)) repin(*saved, _pendingFollowsCommit);
        return;
    }
    // Other failures (still unreachable) propagate and keep it pending.
    _pending.reset();
    repin(receipt, _pendingFollowsCommit);
}

std::shared_ptr<QuadSurface> SurfaceStoreEdit::snapshotForSave(QuadSurface& surface)
{
    auto snapshot = std::make_shared<QuadSurface>(surface.rawPoints().clone(), surface.scale());
    for (const auto& name : surface.channelNames())
        if (surface.channelLoaded(name))
            snapshot->setChannel(name, surface.channel(name, SURF_CHANNEL_NORESIZE).clone());
    snapshot->maskedVertices = surface.maskedVertices;
    snapshot->hasTransformedCoordinates = surface.hasTransformedCoordinates;
    snapshot->id = surface.id;
    snapshot->meta = surface.meta;
    return snapshot;
}

void SurfaceStoreEdit::save(QuadSurface& surface, const cv::Rect& rect, const std::vector<std::string>& channels,
                            std::optional<uint64_t> draftRevision, const std::optional<std::string>& geometryRevision)
{
    // One save at a time: each starts from the version the previous one committed.
    std::lock_guard lock(_mutex);
    settlePending();
    if (geometryRevision && _pin.geometryRevision != geometryRevision)
        throw std::runtime_error("The surface was saved again since this copy was made; reopen it before saving");
    const auto& points = *std::as_const(surface).rawPointsPtr();
    auto request = _session->newRequest(_pin.attachment);
    request.generation = _pin.writeGeneration;
    vc::objects::expectObject(request, _pin.reference());
    guardAttached(request);
    const auto loaded = request.expectedCommitSequence;
    _session->readStore(_pin.attachment, [&](const StoreReader& reader, const auto&) {
        // This save retains the corrections attached when it reads them below,
        // so while they are still the loaded ones it is guarded as of this
        // read: commits to other objects since they were loaded (a point
        // collection's autosave, another surface) do not refuse it. A change
        // to the loaded collections or to which are attached still does.
        // The commit sequence is taken before the attachments are read: on a
        // hosted store each is a separate request, and any commit after the
        // sequence refuses this save.
        std::vector<EdgeRecord> attached;
        if (_collections) {
            const auto sequence = reader.status().commitSequence;
            attached = attachments(reader, _uuid, _collections->role);
            std::set<std::string> attachedUuids, loadedUuids;
            for (const auto& edge : attached) attachedUuids.insert(edge.otherEndpoint(_uuid));
            for (const auto& collection : _collections->collections) loadedUuids.insert(collection.uuid);
            if (attachedUuids == loadedUuids) request.expectedCommitSequence = sequence;
        }
        const GeometrySnapshot snapshot(reader);
        std::optional<TransformedGeometryView> transformed;
        if (_view) {
            transformed = snapshot.surface(_uuid, *_pin.geometryRevision).viewTransformedAt(_view->volume, _view->scale);
            if (transformed->mapping() != _view->mapping)
                throw std::runtime_error("Volume registration changed; reopen the surface before saving");
        }
        const auto revision = reader.geometryRevision(*_pin.geometryRevision);
        if (!revision) throw std::runtime_error("surface geometry revision not found: " + *_pin.geometryRevision);
        const auto stored = std::find_if(revision->arrays.begin(), revision->arrays.end(),
                                         [](const auto& array) { return array.name == "points"; });
        if (stored == revision->arrays.end() || stored->shape[0] != points.rows || stored->shape[1] != points.cols) {
            // A resize can shift the corrections' grid anchors, so it keeps the
            // loaded guard: refused, like their write, after other commits.
            request.expectedCommitSequence = loaded;
            auto data = quad_surface_geometry(surface);
            if(transformed) {
                vc::geometry::Surface desired;
                desired.rows=points.rows;desired.columns=points.cols;
                for(const auto& p:surface.pointsForStorage())desired.points.push_back({p[0],p[1],p[2]});
                for(const auto& array:data.arrays)if(array.name=="valid")desired.validity=array.bytes;
                const auto retained = surface.retainedDisplaySentinels({0, 0, points.cols, points.rows});
                const auto canonical=vc::geometry::encode(transformed->canonicalSurface(desired, retained));
                data.arrays.front()=canonical.arrays.front();
                data.attributes=canonical.attributes;
                for(const auto& array:canonical.arrays)if(array.name=="valid") {
                    auto it=std::find_if(data.arrays.begin(),data.arrays.end(),[](const auto& a){return a.name=="valid";});
                    if(it==data.arrays.end())data.arrays.push_back(array);else *it=array;
                }
            }
            request.operations.push_back(PutGeometryOp{_uuid, std::move(data), {}, true});
        } else {
            // Channels first; the vertex edit then applies to the validity they set.
            std::vector<uint8_t> validity;
            std::vector<uint8_t> clearMaskedCoordinates;
            bool completeCoordinateState = false;
            const std::vector<uint8_t>* replaced = nullptr;
            if (!channels.empty()) {
                auto op = quad_channels_operation(_uuid, surface, channels, {}, points.rows, points.cols);
                for (const auto& array : op.channels) {
                    if (array.name == "valid") { validity = array.bytes; replaced = &validity; }
                    if (array.name == "growth_exclusions") completeCoordinateState = true;
                }
                // The store rejects relationship decisions on a no-op geometry write, so do not resubmit
                // channels that are byte-identical to the pinned revision. Channels are written untransformed here.
                std::erase_if(op.channels, [&](const auto& channel) {
                    const auto current = std::find_if(revision->arrays.begin(), revision->arrays.end(),
                        [&](const auto& array) { return array.name == channel.name; });
                    return current != revision->arrays.end()
                        && current->dtype == channel.dtype
                        && current->shape == channel.shape
                        && reader.readGeometryArray(revision->uuid, channel.name) == channel.bytes;
                });
                if (!op.channels.empty()) request.operations.push_back(std::move(op));
            }
            // A complete exclusion snapshot also records that an empty cell
            // has no hidden XYZ. Undo of a repair can restore ordinary padding
            // (zero marker), not just an explicit exclusion (nonzero marker).
            // pointsForStorage still supplies real retained XYZ where present.
            if (replaced && completeCoordinateState)
                clearMaskedCoordinates.assign(validity.size(), uint8_t{255});
            const auto view = transformed ? *transformed : snapshot.viewStored(_uuid, *_pin.geometryRevision);
            if (auto edit = quad_rect_edit(view, surface, rect, replaced,
                    clearMaskedCoordinates.empty() ? nullptr : &clearMaskedCoordinates))
                request.operations.push_back(std::move(*edit));
        }
        // Surface meta VC3D computes and keeps with the channels it describes:
        // tracer inpaint's summary of its support flags. Written when it differs
        // from the stored value, and cleared when the surface dropped it.
        for (const char* key : {INPAINT_SUPPORT_CHANNEL}) {
            const auto current = reader.currentObject(_uuid);
            const auto stored = current && !current->record.meta.empty()
                                    ? nlohmann::json::parse(current->record.meta, nullptr, false)
                                    : nlohmann::json::object();
            const bool hasStored = stored.is_object() && stored.contains(key) && !stored.at(key).is_null();
            const bool has = surface.meta.is_object() && surface.meta.contains(key) && !surface.meta.at(key).is_null();
            if (has && (!hasStored || stored.at(key) != surface.meta.at(key)))
                request.operations.push_back(SetMetaOp{_uuid, key, surface.meta.at(key).dump()});
            else if (!has && hasStored)
                request.operations.push_back(SetMetaOp{_uuid, key, "null"});
        }
        // Revalidate under the writer lock, including newly added registrations
        // and route choices that a list of existing record versions cannot guard.
        if (transformed && (!request.operations.empty() || !channels.empty()))
            request.operations.insert(request.operations.begin(), transformed->checkMappingOperation());
        expectRelationshipEndpoints(reader, request);
        // The loaded correction collections move with this editor's surface.
        // Revalidate only that role after its geometry edit; unrelated derived
        // results keep their original evidence rather than being made current.
        if (_collections && !request.operations.empty()) {
            std::vector<GeometryRelationshipEdit> corrections;
            for (const auto& edge : attached) corrections.push_back({edge.uuid, "retain"});
            for (auto& operation : request.operations) std::visit([&](auto& edit) {
                using T = std::decay_t<decltype(edit)>;
                if constexpr (std::is_same_v<T, PutGeometryOp> || std::is_same_v<T, EditGeometryOp> || std::is_same_v<T, SetSurfaceChannelsOp>)
                    edit.relationships.insert(edit.relationships.end(), corrections.begin(), corrections.end());
            }, operation);
            for (const auto& collection : _collections->collections)
                if (collection.mapping) request.operations.push_back(*collection.mapping);
        }
    });
    // A save of unchanged channels still submits its checks and records the draft as saved.
    if (request.operations.empty() && channels.empty()) return;
    DurableSave durable;
    durable.keepDrafts = true;
    if (draftRevision && *draftRevision && *draftRevision <= _session->draftRevision(_uuid))
        durable.drafts.push_back({_uuid, *draftRevision});
    // Guarded later than the loaded corrections, the commit does not move their
    // guard on: other writers' commits stay unseen by it, so a correction write
    // still asks for a reload.
    const bool followCommit = request.expectedCommitSequence == loaded;
    TransactionReceipt receipt;
    try {
        receipt = _session->submitDurably(_pin.attachment, request, durable);
    } catch (const TransactionConflict&) {
        throw;
    } catch (...) {
        const auto pending = _session->pendingSubmissions();
        if (std::any_of(pending.begin(), pending.end(), [&](const auto& p) { return p.requestUuid == request.requestUuid; })) {
            _pending = request.requestUuid;
            _pendingFollowsCommit = followCommit;
        }
        throw;
    }
    repin(receipt, followCommit);
}
