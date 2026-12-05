#pragma once

#include <vc_object_store/objects/GeometryCoordinates.hpp>
#include <vc_object_store/store/GeometryViews.hpp>
#include <vc_object_store/objects/ObjectStoreSession.hpp>

#include <QColor>
#include <QFuture>
#include <QObject>
#include <QElapsedTimer>
#include <QPointer>
#include <QSet>
#include <QLoggingCategory>

#include <array>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <opencv2/core/mat.hpp>

#include "../volume_viewers/VolumeViewerBase.hpp"
#include "tools/SegmentationEditManager.hpp"
#include "tools/ManualAddTool.hpp"
#include "tools/SheetNormalField.hpp"
#include "growth/SegmentationGrowth.hpp"
#include "SegmentationPushPullConfig.hpp"
#include "SegmentationUndoHistory.hpp"
#include "SegmentationAutosaveState.hpp"
#include "SurfaceCorrections.hpp"

namespace segmentation { class CorrectionsState; }

Q_DECLARE_LOGGING_CATEGORY(lcSegModule);

inline constexpr int kStatusShort = 1500;
inline constexpr int kStatusMedium = 2000;
inline constexpr int kStatusLong = 5000;


class CState;
class PlaneSurface;
class Surface;
class QuadSurface;
class SurfaceStoreEdit;
class SegmentationEditManager;
class SegmentationOverlayController;
class SegmentationWidget;
class VCCollection;
class ViewerManager;
class QKeyEvent;
class QTimer;
class SegmentationPushPullTool;
class SurfaceMaskBrushTool;

class SegmentationModule : public QObject
{
    Q_OBJECT

public:
    SegmentationModule(SegmentationWidget* widget,
                       SegmentationEditManager* editManager,
                       SegmentationOverlayController* overlay,
                       ViewerManager* viewerManager,
                       CState* state,
                       VCCollection* pointCollection,
                       bool editingEnabled,
                       QObject* parent = nullptr);
    ~SegmentationModule();

    [[nodiscard]] bool editingEnabled() const { return _editingEnabled; }
    void setEditingEnabled(bool enabled);
    void setAnnotateMode(bool enabled);
    void setIgnoreSegSurfaceChange(bool ignore);
    // The edited surface changed outside the edit manager (growth, mask): its
    // draft follows `vertices` of it, or its whole grid.
    void publishEditDraft(const std::optional<cv::Rect>& vertices = std::nullopt);
    [[nodiscard]] bool ignoreSegSurfaceChange() const { return _ignoreSegSurfaceChange; }
    void setDragRadius(float radiusSteps);
    void setDragSigma(float sigmaSteps);
    void setPushPullRadius(float radiusSteps);
    void setPushPullSigma(float sigmaSteps);
    void setPushPullStepMultiplier(float multiplier);
    void setEditScale(float scale);
    void setSmoothingStrength(float strength);
    void setSmoothingIterations(int iterations);
    void setAlphaPushPullConfig(const AlphaPushPullConfig& config);
    void setHoverPreviewEnabled(bool enabled);

    void setDrawMaskEnabled(bool enabled);
    // Radius of the "Draw mask" brush, in voxels.
    void setMaskBrushRadius(float radius);
    void onActiveSegmentChanged(QuadSurface* newSurface);
    [[nodiscard]] bool drawMaskEnabled() const { return _drawMaskEnabled; }
    [[nodiscard]] float maskBrushRadius() const { return _maskBrushRadius; }
    [[nodiscard]] ViewerManager* viewerManager() const { return _viewerManager; }

    void applyEdits();
    void resetEdits();
    void stopTools();

    bool beginEditingSession(std::shared_ptr<QuadSurface> surface);
    bool prepareEditingDestination(const std::shared_ptr<QuadSurface>& surface);
    void setEditingDestinationResolver(std::function<bool(const std::shared_ptr<QuadSurface>&)> resolver)
    { _editingDestinationResolver = std::move(resolver); }
    // The store pin a surface was opened at (nothing for surfaces not opened
    // from the object store); edits of the active surface commit to it.
    // The store object an opened surface's edits commit to, and the view it was read through.
    struct StoreOrigin {
        vc::objects::PinnedObject pin;
        vc::objects::ViewFrame view;
    };
    using StorePinResolver = std::function<std::optional<StoreOrigin>(const QuadSurface*)>;
    void setStorePinResolver(StorePinResolver resolver) { _storePinResolver = std::move(resolver); }
    // Synchronously publish `surface` to its store object: its changed vertices
    // (with `vertices`) and its loaded `channels` (every channel when empty).
    // With `geometryRevision`, only over that stored geometry (SurfaceStoreEdit::save).
    bool saveSurface(QuadSurface* surface, bool vertices = true, const std::vector<std::string>& channels = {},
                     const std::optional<std::string>& geometryRevision = std::nullopt);
    // The store revisions the surface's edits continue from.
    std::optional<vc::objects::PinnedObject> storePin(QuadSurface* surface);
    void endEditingSession();
    [[nodiscard]] bool hasActiveSession() const;
    [[nodiscard]] QuadSurface* activeBaseSurface() const;
    [[nodiscard]] std::shared_ptr<QuadSurface> activeBaseSurfaceShared() const;
    void refreshSessionFromSurface(QuadSurface* surface);
    bool applySurfaceUpdateFromGrowth(const cv::Rect& vertexRect);
    void requestAutosaveFromGrowth();
    [[nodiscard]] bool captureSurfaceUndoSnapshot();
    void applyCorrectionAnchorOffset(float offsetX, float offsetY);
    // The active surface's correction point collections in the store.
    void loadCorrections(QuadSurface* surface);
    bool saveCorrections();
    void saveGrowthAnnotation(const vc3d::corrections::GrowthAnnotation&);

    void attachViewer(VolumeViewerBase* viewer);
    void detachViewer(VolumeViewerBase* viewer);

    bool handleKeyPress(QKeyEvent* event);
    bool handleKeyRelease(QKeyEvent* event);

    // Undo or redo the last segmentation edit, as the keys do. Both refuse,
    // with a status message, during Manual Add, growth, or an unfinished drag
    // or stroke.
    bool undo();
    bool redo();
    [[nodiscard]] bool canUndo() const;
    [[nodiscard]] bool canRedo() const;

    [[nodiscard]] std::optional<std::vector<SegmentationGrowthDirection>> takeShortcutDirectionOverride();

    void markNextEditsFromGrowth();
    void markNextHandlesFromGrowth() { markNextEditsFromGrowth(); }
    void setGrowthInProgress(bool running);
    [[nodiscard]] bool growthInProgress() const { return _growthInProgress; }
    [[nodiscard]] SegmentationCorrectionsPayload buildCorrectionsPayload(bool onlyActiveCollection = false) const;
    void clearPendingCorrections();
    [[nodiscard]] std::optional<std::pair<int, int>> correctionsZRange() const;
    bool ensureHoverTarget();

    struct HoverInfo
    {
        bool valid{false};
        int row{0};
        int col{0};
        cv::Vec3f world{0.0f, 0.0f, 0.0f};
        VolumeViewerBase* viewer{nullptr};
    };

    [[nodiscard]] HoverInfo hoverInfo() const;
    [[nodiscard]] bool isSegmentationViewer(const VolumeViewerBase* viewer) const;

    void setRotationHandleHitTester(std::function<bool(VolumeViewerBase*, const cv::Vec3f&)> tester);

    struct NearestPointResult {
        std::optional<vc::PointRef> point;
        float distance{std::numeric_limits<float>::max()};
    };

    NearestPointResult findNearestPoint(const cv::Vec3f& worldPos, float maxDist = 20.0f);

    [[nodiscard]] bool manualAddMode() const { return _manualAddMode; }
    [[nodiscard]] cv::Mat takePendingManualAddTracerMask();
    bool applyManualAddTracerPreview(QuadSurface* surface);

    // Programmatic editing operations shared with the keyboard-driven tools.
    // Enter or leave manual-add mode without a keypress.
    bool setManualAddModeActive(bool active, bool apply = true);
    // Returns false when there is no manual-add constraint to remove.
    bool undoManualAddConstraint();
    // Start a manual-add edge extension: `cells` new vertices past the last
    // valid vertex of every line on `side` (optionally only lines span.first
    // to span.last), growing the grid when it has no room. Enters manual-add
    // mode first if needed. Apply or cancel it like any manual-add preview.
    bool extendManualAdd(ManualAddTool::ExtendSide side,
                         int cells,
                         std::optional<ManualAddTool::EdgeSpan> span = std::nullopt,
                         QString* errorMessage = nullptr);
    // The same, except that when an extension of `side` is already pending it
    // is applied first and the next one starts from the new edge, as soon as
    // the save that Apply starts has finished (the direction keys and panel
    // buttons use this, so pressing the same direction again walks on).
    bool extendOrContinueManualAdd(ManualAddTool::ExtendSide side, int cells, QString* errorMessage = nullptr);
    // Re-walk the pending extension along the CT sheet (see
    // ManualAddTool::sheetWalk) in the background; the preview updates when
    // it finishes. Extensions start one on their own when the panel's
    // "Follow the sheet" is on. Returns false when there is nothing to walk
    // or no volume.
    std::shared_ptr<Volume> manualGrowthVolume() const;
    bool followSheetForManualAdd();
    [[nodiscard]] bool manualAddSheetWalkRunning() const { return _sheetWalkRunning; }
    // True while a repeated extension waits for the save of the one before it.
    [[nodiscard]] bool manualAddContinuationQueued() const { return _manualAddContinuation.has_value(); }
    // Pin the pending manual-add geometry to a world point, as a Shift+click in
    // a plane view does, choosing the pending vertex nearest to it within
    // `radius` (the configured constraint radius when radius <= 0).
    bool addManualAddConstraintAtWorld(const cv::Vec3f& world, float radius, QString* errorMessage = nullptr);
    // Toggle correction-point authoring mode without a keypress.
    // Activating enforces the same preconditions as the key handler; on failure sets
    // errorMessage to "editing_disabled" | "no_session" | "growth_in_progress". Unlike the
    // key, this mode is not auto-cleared on mouse release.
    bool setCorrectionPointMode(bool active, QString* errorMessage = nullptr);
    [[nodiscard]] bool correctionPointMode() const { return _correctionDragKeyActive; }
    // Gaussian push/pull entry points. Distinct names avoid connect()
    // ambiguity with the private methods.
    bool startPushPullMode(int direction, std::optional<bool> alphaOverride = std::nullopt);
    void stopPushPullAll();

    // Snapshot of the autosave bookkeeping.
    struct AutosaveStatus
    {
        bool pending{false};        // a deferred save is queued (edits not yet on disk)
        bool saveInProgress{false}; // a QtConcurrent save is currently running
        bool dirtyAfterSave{false}; // more edits arrived while a save was in flight
    };
    // Force the pending autosave to run immediately; no-op when nothing is pending, marks
    // dirty (follow-up save) when one is already in flight.
    void flushAutosave();
    // Current autosave bookkeeping snapshot.
    [[nodiscard]] AutosaveStatus autosaveStatus() const;

public slots:
    void setSelectedAnnotationCollection(uint64_t collectionId);
    void clearSelectedAnnotationCollection();

signals:
    void editingEnabledChanged(bool enabled);
    void annotateModeChanged(bool enabled);
    void statusMessageRequested(const QString& text, int timeoutMs);
    void stopToolsRequested();
    void growSurfaceRequested(SegmentationGrowthMethod method,
                              SegmentationGrowthDirection direction,
                              int steps,
                              bool inpaintOnly);
    void growthInProgressChanged(bool running);
    // Emitted when an in-flight autosave reaches non-stale completion.
    void autosaveCompleted(bool success);
    void annotationPointSelected(vc::PointRef point);
    void annotationSelectionCleared();
    void annotationCollectionSelected(uint64_t collectionId);
    void annotationPointFocused(vc::PointRef point);
    // Emitted when canUndo() or canRedo() changes.
    void undoAvailabilityChanged(bool canUndo, bool canRedo);

private:
    friend class SegmentationPushPullTool;
    friend class SurfaceMaskBrushTool;
    friend class segmentation::CorrectionsState;

    enum class FalloffTool
    {
        Drag,
        PushPull
    };

    struct DragState
    {
        bool active{false};
        int row{0};
        int col{0};
        cv::Vec3f startWorld{0.0f, 0.0f, 0.0f};
        cv::Vec3f lastWorld{0.0f, 0.0f, 0.0f};
        VolumeViewerBase* viewer{nullptr};
        bool moved{false};

        void reset();
    };

    struct HoverState
    {
        bool valid{false};
        int row{0};
        int col{0};
        cv::Vec3f world{0.0f, 0.0f, 0.0f};
        VolumeViewerBase* viewer{nullptr};

        void set(int r, int c, const cv::Vec3f& w, VolumeViewerBase* v);
        void clear();
    };

    struct CorrectionDragState
    {
        bool active{false};
        int anchorRow{0};
        int anchorCol{0};
        cv::Vec3f startWorld{0.0f, 0.0f, 0.0f};  // Where drag started (on surface)
        cv::Vec3f currentWorld{0.0f, 0.0f, 0.0f};  // Current drag position
        VolumeViewerBase* viewer{nullptr};
        bool moved{false};

        void reset() {
            active = false;
            anchorRow = 0;
            anchorCol = 0;
            startWorld = {0.0f, 0.0f, 0.0f};
            currentWorld = {0.0f, 0.0f, 0.0f};
            viewer = nullptr;
            moved = false;
        }
    };

    struct PointMoveDragState
    {
        bool active{false};
        uint64_t pointId{0};
        uint64_t collectionId{0};
        cv::Vec3f startWorld{0.0f, 0.0f, 0.0f};
        cv::Vec3f currentWorld{0.0f, 0.0f, 0.0f};
        VolumeViewerBase* viewer{nullptr};
        bool moved{false};

        void reset() {
            active = false;
            pointId = 0;
            collectionId = 0;
            startWorld = {0.0f, 0.0f, 0.0f};
            currentWorld = {0.0f, 0.0f, 0.0f};
            viewer = nullptr;
            moved = false;
        }
    };

    void bindWidgetSignals();
    void bindViewerSignals(VolumeViewerBase* viewer);

    void emitPendingChanges();
    void refreshOverlay();
    // Redraws an in-progress edit: the viewer it is made in, plus every viewer
    // showing the segmentation, which only the edited region invalidates.
    void refreshEditedRegion(VolumeViewerBase* editViewer);
    void updateCorrectionsWidget();
    void setActiveCorrectionCollection(uint64_t collectionId, bool userInitiated);
    void clearActiveCorrectionCollection();
    uint64_t createCorrectionCollection(bool announce);
    void handleCorrectionPointAdded(
        const cv::Vec3f& worldPos,
        std::optional<uint64_t> collectionId = std::nullopt);
    void handleCorrectionPointRemove(const cv::Vec3f& worldPos);
    void beginCorrectionDrag(int row, int col, VolumeViewerBase* viewer, const cv::Vec3f& worldPos);
    void updateCorrectionDrag(const cv::Vec3f& worldPos);
    void finishCorrectionDrag();
    void cancelCorrectionDrag();

    void beginPointMoveDrag(uint64_t pointId, uint64_t collectionId, VolumeViewerBase* viewer, const cv::Vec3f& worldPos);
    void updatePointMoveDrag(const cv::Vec3f& worldPos);
    void finishPointMoveDrag();

    void onCorrectionsCreateRequested();
    void onCorrectionsCollectionSelected(uint64_t id);
    void onCorrectionsZRangeChanged(bool enabled, int zMin, int zMax);

    void handleGrowSurfaceRequested(SegmentationGrowthMethod method,
                                    SegmentationGrowthDirection direction,
                                    int steps,
                                    bool inpaintOnly);
    bool beginManualAdd();
    bool finishManualAdd(bool apply);
    void resetManualAddState(bool restorePreview);
    bool recomputeManualAdd();
    bool clearManualAddPending();
    bool undoManualAddPlaneConstraint();
    bool handleManualAddMousePress(VolumeViewerBase* viewer,
                                   const cv::Vec3f& worldPos,
                                   Qt::MouseButton button,
                                   Qt::KeyboardModifiers modifiers,
                                   const QPointF& scenePos);
    bool handleManualAddMouseRelease(VolumeViewerBase* viewer, Qt::MouseButton button);
    bool handleManualAddMouseMove(VolumeViewerBase* viewer,
                                  Qt::MouseButtons buttons,
                                  const QPointF& scenePos);
    // Grows (sign > 0) or shrinks (sign < 0) the session's grid by `padding`,
    // keeping channels, correction anchors and the editing session in step.
    bool resizeSessionGrid(const ManualAddTool::GridPadding& padding, int sign);
    void undoManualAddGridPadding();

    void handleMousePress(VolumeViewerBase* viewer,
                          const cv::Vec3f& worldPos,
                          const cv::Vec3f& surfaceNormal,
                          Qt::MouseButton button,
                          Qt::KeyboardModifiers modifiers,
                          const QPointF& scenePos);
    void handleMouseDoubleClick(VolumeViewerBase* viewer,
                                const cv::Vec3f& worldPos,
                                Qt::MouseButton button,
                                Qt::KeyboardModifiers modifiers);
    void handleMouseMove(VolumeViewerBase* viewer,
                         const cv::Vec3f& worldPos,
                         Qt::MouseButtons buttons,
                         Qt::KeyboardModifiers modifiers,
                         const QPointF& scenePos);
    void handleMouseRelease(VolumeViewerBase* viewer,
                            const cv::Vec3f& worldPos,
                            Qt::MouseButton button,
                            Qt::KeyboardModifiers modifiers,
                            const QPointF& scenePos);
    void handleWheel(VolumeViewerBase* viewer,
                     int deltaSteps,
                     const QPointF& scenePos,
                     const cv::Vec3f& worldPos);
    void onSurfaceCollectionChanged(std::string name, std::shared_ptr<Surface> surface);

    [[nodiscard]] bool captureUndoDelta(bool activateRepairedCells = false);
    // A copy of the edited surface for a repair undo entry: XYZ, channels and
    // hidden coordinates. Null without an editing session.
    [[nodiscard]] std::shared_ptr<QuadSurface> undoRepairSnapshot() const;
    void discardLastUndoSnapshot();
    bool applyHistoryEntry(bool redo);
    bool stepHistory(bool redo);
    // True while a drag, push-pull, line stroke or mask stroke is unfinished.
    [[nodiscard]] bool editInProgress() const;
    void clearUndoStack();
    void notifyUndoAvailability();

    [[nodiscard]] float gridStepWorld() const;

    void useFalloff(FalloffTool tool);
    void updateOverlayFalloff(FalloffTool tool);
    [[nodiscard]] float falloffRadius(FalloffTool tool) const;
    [[nodiscard]] float falloffSigma(FalloffTool tool) const;
    void beginDrag(int row, int col, VolumeViewerBase* viewer, const cv::Vec3f& worldPos);
    void updateDrag(const cv::Vec3f& worldPos);
    void finishDrag();
    void cancelDrag();

    void updateHover(VolumeViewerBase* viewer, const cv::Vec3f& worldPos, const QPointF& scenePos);
    [[nodiscard]] bool isNearRotationHandle(VolumeViewerBase* viewer, const cv::Vec3f& worldPos) const;
    bool recoverHoverPointerFromCursor();
    void recordPointerSample(VolumeViewerBase* viewer, const cv::Vec3f& worldPos);

    bool startPushPull(int direction, std::optional<bool> alphaOverride = std::nullopt);
    void stopPushPull(int direction);
    void stopAllPushPull();

    void markAutosaveNeeded(bool immediate = false);
    void performAutosave();
    void ensureAutosaveTimer();
    void updateAutosaveState();
    void queueAutosaveVertexUpdates(const std::vector<SegmentationEditManager::VertexEdit>& edits);

    SegmentationWidget* _widget{nullptr};
    SegmentationEditManager* _editManager{nullptr};
    SegmentationOverlayController* _overlay{nullptr};
    ViewerManager* _viewerManager{nullptr};
    CState* _state{nullptr};
    VCCollection* _pointCollection{nullptr};

    bool _annotateMode{false};
    bool _correctionDragKeyActive{false};
    bool _editingEnabled{false};
    float _dragRadiusSteps{5.0f};
    float _dragSigmaSteps{2.0f};
    float _pushPullRadiusSteps{2.0f};
    float _pushPullSigmaSteps{2.0f};
    FalloffTool _activeFalloff{FalloffTool::Drag};
    float _smoothStrength{0.4f};
    int _smoothIterations{2};
    bool _growthInProgress{false};
    SegmentationGrowthMethod _growthMethod{SegmentationGrowthMethod::Tracer};
    int _growthSteps{10};
    bool _ignoreSegSurfaceChange{false};
    bool _hoverPreviewEnabled{true};

    std::unique_ptr<segmentation::CorrectionsState> _corrections;

    DragState _drag;
    HoverState _hover;
    CorrectionDragState _correctionDrag;
    PointMoveDragState _pointMoveDrag;
    std::optional<uint64_t> _selectedAnnotationCollectionId;
    QSet<VolumeViewerBase*> _attachedViewers;

    std::function<bool(VolumeViewerBase*, const cv::Vec3f&)> _rotationHandleHitTester;

    std::optional<std::vector<SegmentationGrowthDirection>> _pendingShortcutDirections;

    std::unique_ptr<SegmentationPushPullTool> _pushPullTool;
    std::unique_ptr<SurfaceMaskBrushTool> _surfaceMaskTool;
    std::unique_ptr<ManualAddTool> _manualAddTool;
    bool _manualAddMode{false};
    QElapsedTimer _manualAddHoverThrottle;
    cv::Mat _pendingManualAddTracerMask;
    // Grid rows and columns added for a pending edge extension; removed again
    // if the extension is canceled.
    ManualAddTool::GridPadding _manualAddGridPadding;
    struct ManualAddContinuation
    {
        ManualAddTool::ExtendSide side{ManualAddTool::ExtendSide::Right};
        int cells{0};
        std::optional<ManualAddTool::EdgeSpan> span;
    };
    std::optional<ManualAddContinuation> _manualAddContinuation;
    std::shared_ptr<SheetNormalField> _sheetNormals;
    std::shared_ptr<Volume> _sheetNormalsVolume;
    bool _sheetWalkRunning{false};
    void setSheetWalkRunning(bool running);
    void failSheetWalk(const QString& message);
    // Shift+drag in the segmentation view that picks an edge stretch.
    struct ManualAddSpanDrag
    {
        bool active{false};
        VolumeViewerBase* viewer{nullptr};
        cv::Point from;
        cv::Point to;
    };
    ManualAddSpanDrag _manualAddSpanDrag;
    void runManualAddContinuation();

    bool _drawMaskEnabled{false};
    bool _shiftDrawMaskActive{false};
    float _maskBrushRadius{50.0f};

    segmentation::UndoHistory _undoHistory;
    bool _suppressUndoCapture{false};
    std::pair<bool, bool> _undoAvailability{false, false};

    static constexpr int kAutosaveIntervalMs = 10000;
    QTimer* _autosaveTimer{nullptr};
    segmentation::AutosaveState _autosaveState;

    // Async save state
    struct AutosaveVertexUpdate
    {
        int row{0};
        int col{0};
        cv::Vec3f world{0.0f, 0.0f, 0.0f};
    };

    QFuture<std::shared_ptr<QuadSurface>> _saveFuture;
    std::shared_ptr<QuadSurface> _saveSnapshot;
    // Set when the grid size or a channel changed, which the vertex-only
    // autosave path cannot carry; the next save writes the whole surface.
    bool _autosaveFullSurfaceNeeded{false};
    std::function<bool(const std::shared_ptr<QuadSurface>&)> _editingDestinationResolver;
    StorePinResolver _storePinResolver;
    // The store edit of the active surface, kept across editing sessions so
    // saves continue from their own revisions.
    std::shared_ptr<SurfaceStoreEdit> _storeEdit;
    std::shared_ptr<SurfaceStoreEdit> storeEditFor(QuadSurface* surface);
    // The frame an edit's points are in (its view, else the stored coordinates).
    vc::objects::CoordinateJson editCoordinates(const SurfaceStoreEdit& storeEdit) const;
    // The open surface has unsaved edits recovered from an earlier session:
    // ask to restore (reapplied on the version on screen and autosaved),
    // keep for later, or discard them.
    void offerRecoveredDraft(const QString& objectUuid);
    bool _offeringRecoveredDraft = false;
    std::vector<AutosaveVertexUpdate> _pendingAutosaveVertexUpdates;
    std::unordered_map<std::uint64_t, std::size_t> _pendingAutosaveVertexUpdateIndex;

    // Correction points auto-save
    static constexpr int kCorrectionsSaveDelayMs = 2000;
    QTimer* _correctionsSaveTimer{nullptr};
    std::string _correctionsSurfaceId;
    std::optional<vc3d::corrections::Snapshot> _correctionsSnapshot;
    void scheduleCorrectionsAutoSave();
    void performCorrectionsAutoSave();

    struct HoverPointerSample
    {
        bool valid{false};
        cv::Vec3f world{0.0f, 0.0f, 0.0f};
        VolumeViewerBase* viewer{nullptr};
    };
    HoverPointerSample _hoverPointer;
};
