#include "SegmentationModule.hpp"
#include "SurfaceGridEdit.hpp"
#include "SurfaceCorrections.hpp"
#include "SurfaceStoreEdit.hpp"

#include "../CState.hpp"
#include "../SessionDrafts.hpp"
#include "SegmentationWidget.hpp"
#include "tools/SegmentationEditManager.hpp"
#include "tools/SurfaceMaskBrushTool.hpp"
#include "ViewerManager.hpp"
#include "overlays/SegmentationOverlayController.hpp"

#include <QLoggingCategory>
#include <QMessageBox>
#include <QPushButton>
#include <QTimer>

#include "vc/core/util/QuadSurface.hpp"
#include "vc/tracer/Tracer.hpp"
#include "vc/ui/VCCollection.hpp"
#include <vc_object_store/objects/StoreReader.hpp>
#include <utility>

bool SegmentationModule::prepareEditingDestination(const std::shared_ptr<QuadSurface>& surface)
{
    if (!_editingDestinationResolver) return true;
    // Save workers capture their destination; drain before creating its copy.
    try {
        if (_saveFuture.isRunning()) _saveFuture.waitForFinished();
    } catch (const std::exception& error) {
        emit statusMessageRequested(tr("Finish the failed surface save before changing destinations: %1")
            .arg(QString::fromUtf8(error.what())), 15000);
        return false;
    }
    return _editingDestinationResolver(surface);
}

bool SegmentationModule::beginEditingSession(std::shared_ptr<QuadSurface> surface)
{
    if (!_editManager || !surface) {
        return false;
    }

    // A previous stop may have failed to save. Do not replace its loaded
    // correction state until that write succeeds, even for the same surface.
    if (!saveCorrections()) return false;
    if (!prepareEditingDestination(surface)) return false;
    // Editing starts from the revision on screen and holds the object until it ends.
    const auto storeEdit = storeEditFor(surface.get());
    if (!storeEdit) {
        emit statusMessageRequested(tr("Only surfaces opened from the object store can be edited."), kStatusLong);
        return false;
    }
    // Unsaved edits recovered from an earlier session come first.
    if (const auto* drafts = _state->sessionDrafts(); drafts && drafts->recovered(surface->id)) {
        offerRecoveredDraft(QString::fromStdString(surface->id));
        if (_state->sessionDrafts()->recovered(surface->id)) return false;
    }
    try {
        if (!_state->objectStoreSession()->writable(storeEdit->pin().attachment))
            throw std::runtime_error("The object store is attached read-only");
        _state->objectStoreSession()->requireCurrent(storeEdit->pin());
    } catch (const std::exception& error) {
        emit statusMessageRequested(tr("This surface cannot be edited now: %1").arg(QString::fromUtf8(error.what())),
                                    kStatusLong);
        return false;
    }
    stopAllPushPull();
    clearUndoStack();
    _hoverPointer.valid = false;
    _hoverPointer.viewer = nullptr;
    // The edit's draft is declared in the frame the surface was read through.
    SegmentationEditManager::DraftTarget draft{_state->objectStoreSession(), editCoordinates(*storeEdit),
                                               storeEdit->pin().attachment};
    draft.base = storeEdit->pin().reference();
    draft.saved = !_autosaveState.pending() && !_autosaveState.saveInProgress();
    if (!_editManager->beginSession(surface, std::move(draft))) {
        qCWarning(lcSegModule) << "Failed to begin segmentation editing session";
        return false;
    }
    _undoHistory.setGridSize(_editManager->previewPoints().size());
    _autosaveState.beginSession();

    if (_state) {
        _state->setActiveSurfaceEditing(true);
        // The preview is the base surface itself, unchanged. Re-announcing the
        // surface already on screen as an edit would drop every flattened-view
        // tile and flash the pane black until they refill.
        if (_state->surface("segmentation") != _editManager->previewSurface()) {
            _state->setSurface("segmentation", _editManager->previewSurface(), false, true);
        }
    }

    if (_overlay) {
        _overlay->setEditingEnabled(_editingEnabled);
    }

    useFalloff(_activeFalloff);

    if (_surfaceMaskTool) {
        _surfaceMaskTool->setSurface(_editManager->baseSurface().get());
        _surfaceMaskTool->setActive(_editingEnabled && _drawMaskEnabled);
    }

    if (_overlay) {
        refreshOverlay();
    }

    // The surface's stored corrections, auto-saved while it stays active.
    loadCorrections(surface.get());

    emitPendingChanges();
    _pendingAutosaveVertexUpdates.clear();
    _pendingAutosaveVertexUpdateIndex.clear();
    _saveSnapshot.reset();
    updateAutosaveState();
    return true;
}

void SegmentationModule::endEditingSession()
{
    _manualAddContinuation.reset();
    stopAllPushPull();
    clearUndoStack();
    cancelDrag();
    if (_surfaceMaskTool) {
        _surfaceMaskTool->setActive(false);
    }
    _hoverPointer.valid = false;
    _hoverPointer.viewer = nullptr;
    refreshOverlay();
    // Edits land in the base surface in place (the preview is the base), so the
    // surface on screen stays as it is: nothing to restore or re-announce.

    // Save any pending corrections immediately and clear auto-save state
    if (_correctionsSaveTimer && _correctionsSaveTimer->isActive()) {
        _correctionsSaveTimer->stop();
    }
    saveCorrections();

    if (_autosaveState.pending()) {
        performAutosave();
    }

    if (_editManager) {
        _editManager->endSession();
    }
    if (_state) {
        _state->setActiveSurfaceEditing(false);
    }
    _autosaveState.endSession();
    _saveSnapshot.reset();
    _pendingAutosaveVertexUpdates.clear();
    _pendingAutosaveVertexUpdateIndex.clear();
    updateAutosaveState();
}

void SegmentationModule::onSurfaceCollectionChanged(std::string name, std::shared_ptr<Surface> surface)
{
    if (name != "segmentation" || !_editingEnabled || _ignoreSegSurfaceChange) {
        return;
    }

    if (!_editManager) {
        setEditingEnabled(false);
        return;
    }

    auto previewSurface = _editManager->previewSurface();
    auto baseSurface = _editManager->baseSurface();

    if (surface.get() == previewSurface.get() || surface.get() == baseSurface.get()) {
        return;
    }

    qCInfo(lcSegModule) << "Segmentation surface changed externally; disabling editing.";
    emit statusMessageRequested(tr("Segmentation editing disabled because the surface changed."),
                                kStatusMedium);
    endEditingSession();
    setEditingEnabled(false);
}

bool SegmentationModule::captureSurfaceUndoSnapshot()
{
    if (_suppressUndoCapture) return false;
    const bool captured = _undoHistory.captureRepair(undoRepairSnapshot());
    notifyUndoAvailability();
    return captured;
}

std::shared_ptr<QuadSurface> SegmentationModule::undoRepairSnapshot() const
{
    if (!_editManager || !_editManager->hasSession()) return nullptr;
    auto surface = _editManager->baseSurface();
    if (!surface) return nullptr;
    for (const auto* name : {"mask", "growth_exclusions", "generations", INPAINT_SUPPORT_CHANNEL})
        (void)surface->channel(name, SURF_CHANNEL_NORESIZE);
    return SurfaceStoreEdit::snapshotForSave(*surface);
}

bool SegmentationModule::captureUndoDelta(bool activateRepairedCells)
{
    if (!_editManager || !_editManager->hasSession()) {
        return false;
    }

    const auto editedVerts = _editManager->editedVertices();
    if (editedVerts.empty()) {
        return false;
    }

    // Convert to delta format (storing original positions for undo)
    std::vector<segmentation::VertexDelta> deltas;
    deltas.reserve(editedVerts.size());
    for (const auto& edit : editedVerts) {
        deltas.push_back({edit.row, edit.col, edit.originalWorld});
    }

    bool channelsChanged = false;
    // An edited vertex is no longer the fill tracer inpaint scored: drop its
    // flag, even when no undo entry is recorded for the edit.
    if (segmentation::clearInpaintSupport(*_editManager->baseSurface(), deltas)) {
        channelsChanged = true;
    }
    if (activateRepairedCells &&
        segmentation::activateRepairedVertices(*_editManager->baseSurface(), deltas)) {
        channelsChanged = true;
    }
    if (channelsChanged) {
        // A vertex-only save would leave the stored channels as they were.
        _autosaveFullSurfaceNeeded = true;
        publishEditDraft();
    }
    const bool captured = !_suppressUndoCapture && _undoHistory.captureDelta(deltas);
    notifyUndoAvailability();
    return captured;
}

void SegmentationModule::discardLastUndoSnapshot()
{
    _undoHistory.discardLast();
    notifyUndoAvailability();
}

// Applies the next undo (or redo) entry. UndoHistory::step keeps the state it
// replaces on the opposite stack, so every step can be reversed.
bool SegmentationModule::applyHistoryEntry(bool redo)
{
    if (_sheetWalkRunning) return false;
    if (_suppressUndoCapture) {
        return false;
    }
    if (!_editManager || !_editManager->hasSession()) {
        return false;
    }

    _suppressUndoCapture = true;
    std::vector<SegmentationEditManager::VertexEdit> autosaveEdits;
    const bool editingWasEnabled = _editingEnabled;

    const auto apply = [&](const segmentation::UndoHistory::Entry& entry,
                           const segmentation::UndoHistory::Entry& replaced) {
        bool applied = false;
        if (entry.isDelta()) {
            // Restore the recorded positions
            auto& previewPoints = _editManager->previewPointsMutable();
            segmentation::UndoHistory::applyDeltas(previewPoints, entry);
            autosaveEdits.reserve(replaced.deltas.size());
            for (const auto& delta : replaced.deltas) {
                autosaveEdits.push_back({delta.row, delta.col, {}, previewPoints(delta.row, delta.col), false});
            }
            if (!replaced.isDelta()) {
                // Reversed by a repair snapshot: the vertices to save are not
                // listed, so the whole surface is.
                _autosaveFullSurfaceNeeded = true;
            }

            _editManager->applyPreview();
            if (auto surface = _editManager->previewSurface()) {
                if (segmentation::restoreRepairedVertices(*surface, entry.deltas))
                    _autosaveFullSurfaceNeeded = true;
                if (segmentation::restoreInpaintSupport(*surface, entry.deltas))
                    _autosaveFullSurfaceNeeded = true;
                surface->invalidateCache();
            }
            applied = true;
        } else if (!entry.points.empty()) {
            // Full snapshot restore; a snapshot of another grid size
            // does not apply. Repair snapshots carry validity and hidden
            // coordinates as well as XYZ.
            applied = _editManager->setPreviewPoints(entry.points, false);
            if (applied) {
                if (entry.repair) {
                    segmentation::applyGrowthChannels(*_editManager->baseSurface(), *entry.repair);
                    _autosaveFullSurfaceNeeded = true;
                }
                _editManager->applyPreview();
            }
        }
        if (!applied) {
            return false;
        }

        auto restoredSurface = _editManager->previewSurface();
        if (restoredSurface) {
            restoredSurface->invalidateCache();
        }

        _editManager->refreshFromBaseSurface();

        if (_surfaceMaskTool) {
            _surfaceMaskTool->setSurface(restoredSurface.get());
            _surfaceMaskTool->refreshFromSurface();
            _surfaceMaskTool->setActive(editingWasEnabled && _drawMaskEnabled && hasActiveSession());
        }

        if (_state) {
            _state->setSurface("segmentation", _editManager->previewSurface(), false, true);
        }

        if (editingWasEnabled && !_editingEnabled) {
            setEditingEnabled(true);
            if (_widget) {
                _widget->setEditingEnabled(true);
            }
        }
        return true;
    };

    // A step that also changes channels is reversed from a repair snapshot
    // of the surface as it was before the step.
    const bool applied = _undoHistory.step(redo, _editManager->previewPoints(), apply,
                                           [this] { return undoRepairSnapshot(); });
    if (applied) {
        refreshOverlay();
        emitPendingChanges();
        queueAutosaveVertexUpdates(autosaveEdits);
        markAutosaveNeeded();
    }

    _suppressUndoCapture = false;
    notifyUndoAvailability();
    return applied;
}

void SegmentationModule::clearUndoStack()
{
    _undoHistory.clear();
    notifyUndoAvailability();
}

bool SegmentationModule::undo()
{
    return stepHistory(false);
}

bool SegmentationModule::redo()
{
    return stepHistory(true);
}

bool SegmentationModule::stepHistory(bool redo)
{
    // While Manual Add runs, Ctrl+Z undoes its plane constraints instead.
    // Growth and an unfinished drag or stroke would write over the step.
    QString blocked;
    if (_manualAddMode) {
        blocked = redo ? tr("Finish Manual Add before redoing segmentation edits.")
                       : tr("Finish Manual Add before undoing segmentation edits.");
    } else if (_growthInProgress) {
        blocked = tr("Wait for growth to finish before undoing or redoing edits.");
    } else if (editInProgress()) {
        blocked = tr("Finish the current edit before undoing or redoing.");
    }
    if (!blocked.isEmpty()) {
        emit statusMessageRequested(blocked, kStatusShort);
        return false;
    }
    if (!applyHistoryEntry(redo)) {
        return false;
    }
    emit statusMessageRequested(redo ? tr("Redid segmentation change.")
                                     : tr("Undid last segmentation change."),
                                kStatusShort);
    return true;
}

bool SegmentationModule::canUndo() const
{
    return hasActiveSession() && !_manualAddMode && !_growthInProgress && _undoHistory.canUndo();
}

bool SegmentationModule::canRedo() const
{
    return hasActiveSession() && !_manualAddMode && !_growthInProgress && _undoHistory.canRedo();
}

void SegmentationModule::notifyUndoAvailability()
{
    const std::pair<bool, bool> availability{canUndo(), canRedo()};
    if (availability == _undoAvailability) {
        return;
    }
    _undoAvailability = availability;
    emit undoAvailabilityChanged(availability.first, availability.second);
}

bool SegmentationModule::hasActiveSession() const
{
    return _editManager && _editManager->hasSession();
}

QuadSurface* SegmentationModule::activeBaseSurface() const
{
    return _editManager ? _editManager->baseSurface().get() : nullptr;
}

std::shared_ptr<QuadSurface> SegmentationModule::activeBaseSurfaceShared() const
{
    return _editManager ? _editManager->baseSurface() : nullptr;
}

void SegmentationModule::refreshSessionFromSurface(QuadSurface* surface)
{
    if (!_editManager || !surface) {
        return;
    }
    if (_editManager->baseSurface().get() != surface) {
        return;
    }
    cancelDrag();
    _editManager->clearInvalidatedEdits();
    _editManager->refreshFromBaseSurface();
    // Growth replaced the surface outside the history, so a redo would write
    // over it; if the grid changed size, no entry fits it any more.
    _undoHistory.clearRedo();
    _undoHistory.setGridSize(_editManager->previewPoints().size());
    notifyUndoAvailability();
    if (_state) {
        _state->setSurface("segmentation", _editManager->previewSurface(), false, true);
    }

    refreshOverlay();
    emitPendingChanges();
}

bool SegmentationModule::applySurfaceUpdateFromGrowth(const cv::Rect& vertexRect)
{
    if (!_editManager || !_editManager->hasSession()) {
        return false;
    }
    if (!_editManager->applyExternalSurfaceUpdate(vertexRect)) {
        return false;
    }
    // A redo would write pre-growth positions over the grown region.
    _undoHistory.clearRedo();
    notifyUndoAvailability();

    refreshOverlay();
    emitPendingChanges();
    return true;
}

void SegmentationModule::requestAutosaveFromGrowth()
{
    _saveSnapshot.reset();
    _pendingAutosaveVertexUpdates.clear();
    _autosaveFullSurfaceNeeded = true;
    markAutosaveNeeded();
}

void SegmentationModule::applyCorrectionAnchorOffset(float offsetX, float offsetY)
{
    if (_pointCollection) {
        _pointCollection->applyAnchorOffset(offsetX, offsetY);
    }
}

void SegmentationModule::loadCorrections(QuadSurface* surface)
{
    _correctionsSurfaceId.clear();
    _correctionsSnapshot.reset();
    if (!_pointCollection) {
        return;
    }
    std::map<uint64_t, nlohmann::json> stored;
    if (const auto storeEdit = storeEditFor(surface)) {
        try {
            _correctionsSnapshot = vc3d::corrections::read(*_state->objectStoreSession(), storeEdit->pin().attachment, storeEdit->uuid(),
                                             storeEdit->view());
            stored = _correctionsSnapshot->collections;
            storeEdit->watchAttachedCollections(_correctionsSnapshot->baseline);
            _correctionsSurfaceId = storeEdit->uuid();
        } catch (const std::exception& error) {
            emit statusMessageRequested(tr("Cannot read correction points: %1").arg(QString::fromUtf8(error.what())), kStatusLong);
        }
    }
    _pointCollection->replaceAnchoredCollections(stored);
    if (_correctionsSnapshot)
        for (const auto& collection : _correctionsSnapshot->baseline.collections)
            _pointCollection->reservePointIds(uint64_t(collection.nextPointId));
}

bool SegmentationModule::saveCorrections()
{
    if (_correctionsSaveTimer && _correctionsSaveTimer->isActive()) {
        _correctionsSaveTimer->stop();
    }
    if (!_pointCollection || !_correctionsSnapshot || _correctionsSurfaceId.empty() || !_storeEdit || _storeEdit->uuid() != _correctionsSurfaceId ||
        !_state || !_state->annotationVolume()) {
        return true;
    }
    try {
        vc3d::corrections::write(*_state->objectStoreSession(), _storeEdit->pin().attachment, *_correctionsSnapshot,
                                 _pointCollection->anchoredCollections(), *_state->annotationVolume(), _storeEdit.get());
        return true;
    } catch (const std::exception& error) {
        qCWarning(lcSegModule) << "Saving correction points failed:" << error.what();
        emit statusMessageRequested(tr("Failed to save correction points: %1").arg(QString::fromUtf8(error.what())), kStatusLong);
        return false;
    }
}

void SegmentationModule::saveGrowthAnnotation(const vc3d::corrections::GrowthAnnotation& annotation)
{
    if (!_storeEdit || _storeEdit->uuid() != annotation.surfaceUuid || !_state || !_state->annotationVolume())
        throw std::runtime_error("Growth annotation has no active surface editor");
    vc3d::corrections::writeGrowthAnnotation(*_state->objectStoreSession(), _storeEdit->pin().attachment,
        annotation, *_state->annotationVolume(), _storeEdit.get());
}

vc::objects::CoordinateJson SegmentationModule::editCoordinates(const SurfaceStoreEdit& storeEdit) const
{
    if (const auto& view = storeEdit.view()) return vc::objects::volumeCoordinates(view->volume, view->scale);
    vc::objects::CoordinateJson coordinates = nlohmann::json::object();
    _state->objectStoreSession()->readStore(storeEdit.pin().attachment, [&](const vc::objects::StoreReader& reader, const auto&) {
        if (const auto object = reader.selectedObject(storeEdit.uuid(), {}, {}, storeEdit.pin().reference()))
            coordinates = nlohmann::json::parse(object->record.meta).value("coordinates", nlohmann::json::object());
    });
    return coordinates;
}

void SegmentationModule::offerRecoveredDraft(const QString& objectUuid)
{
    auto* drafts = _state ? _state->sessionDrafts() : nullptr;
    const auto uuid = objectUuid.toStdString();
    const auto surface = std::dynamic_pointer_cast<QuadSurface>(_state ? _state->surface("segmentation") : nullptr);
    if (!drafts || !drafts->recovered(uuid) || !surface || surface->id != uuid || _offeringRecoveredDraft) return;
    _offeringRecoveredDraft = true;
    struct Reset { bool& flag; ~Reset() { flag = false; } } reset{_offeringRecoveredDraft};
    const auto session = _state->objectStoreSession();
    const auto contents = session->draftContents(uuid);
    const auto state = session->draftState(uuid);
    const auto storeEdit = storeEditFor(surface.get());
    if (!contents || !state || !storeEdit) return;
    const auto* points = std::as_const(*surface).rawPointsPtr();
    const auto pin = storeEdit->pin();
    // The recovered grid must address this surface's grid in the frame it is open in.
    QString mismatch;
    if (!points || !SessionDrafts::canRestoreSurface(*surface, contents->surface))
        mismatch = tr("its grid size differs from the surface as opened");
    else if (vc::objects::geometryCoordinates(contents->coordinates) != vc::objects::geometryCoordinates(editCoordinates(*storeEdit)))
        mismatch = tr("it was made in another volume or scale; open the surface in that volume to restore it");

    QMessageBox box;
    box.setIcon(QMessageBox::Question);
    box.setWindowTitle(tr("Recovered edits"));
    QString text = tr("Unsaved edits of surface %1 were recovered from an earlier session.").arg(objectUuid);
    QPushButton* restore = nullptr;
    QPushButton* keep = nullptr;
    if (!mismatch.isEmpty()) {
        text += QStringLiteral("\n\n") + tr("They cannot be restored here: %1.").arg(mismatch);
        keep = box.addButton(tr("Keep for Later"), QMessageBox::RejectRole);
    } else {
        if (!state->base)
            text += QStringLiteral("\n\n") + tr("The version they were made on is not known; restoring them replaces "
                                                 "the surface's current geometry (version %1).").arg(pin.reference().version);
        else if (*state->base != pin.reference())
            text += QStringLiteral("\n\n") + tr("The surface was saved since they were made (version %1, now %2); "
                                                 "restoring them replaces those changes.")
                                                  .arg(state->base->version).arg(pin.reference().version);
        if (!state->conflict.empty())
            text += QStringLiteral("\n\n") + tr("Their last save conflicted: %1").arg(QString::fromStdString(state->conflict));
        restore = box.addButton(tr("Restore"), QMessageBox::AcceptRole);
        keep = box.addButton(tr("Keep for Later"), QMessageBox::RejectRole);
    }
    auto* discard = box.addButton(tr("Discard"), QMessageBox::DestructiveRole);
    box.setText(text);
    box.setDefaultButton(restore ? restore : keep);
    box.exec();
    if (box.clickedButton() == discard) {
        session->clearDraft(uuid);
        _state->recoveredDraftResolved(uuid, false);
        emit statusMessageRequested(tr("Recovered edits discarded."), kStatusMedium);
        return;
    }
    if (!restore || box.clickedButton() != restore) return;

    // The recovered grid becomes the surface's, reapplied on the version on
    // screen, and the next autosave publishes all of it.
    try {
        SessionDrafts::restoreSurface(*surface, contents->surface);
    } catch (const std::exception& error) {
        QMessageBox::warning(_widget, tr("Recovered edits"),
            tr("These recovered edits could not be restored. They remain available for another attempt.\n\n%1")
                .arg(QString::fromUtf8(error.what())));
        return;
    }
    session->setDraft(uuid, contents->surface, contents->coordinates, pin.attachment, pin.reference());
    _state->recoveredDraftResolved(uuid, true);
    _saveSnapshot.reset();
    _autosaveFullSurfaceNeeded = true;
    _state->setSurface("segmentation", surface, false, true);
    markAutosaveNeeded();
    emit statusMessageRequested(tr("Recovered edits restored; saving."), kStatusMedium);
}
