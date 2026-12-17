#pragma once

#include "LineAnnotationFiberSegments.hpp"
#include "LineAnnotationStoredFiber.hpp"
#include <QMainWindow>
#include <QColor>
#include <QElapsedTimer>
#include <QList>
#include <QMetaObject>
#include <QPointer>

#include <array>
#include <cstdint>
#include <memory>
#include <functional>
#include <map>
#include <limits>
#include <optional>
#include <string>
#include <vector>
#include <utility>

#include "LineAnnotationGeneratedViews.hpp"
#include "LineAnnotationFiberSegments.hpp"
#include "LineAnnotationPaneActivity.hpp"
#include "volume_viewers/CChunkedVolumeViewer.hpp"

#include <opencv2/core/mat.hpp>

class CState;
class PaneBorder;
class LineAnnotationController;
class FiberCollectionController;
class QDockWidget;
class QToolButton;
namespace vc3d::fibers3d { class Fiber3DPanel; }
class QAction;
class QComboBox;
class QGraphicsPathItem;
class QGraphicsRectItem;
class QGraphicsSimpleTextItem;
class QLabel;
class QPushButton;
class QCheckBox;
class QPlainTextEdit;
class QMdiArea;
class QMdiSubWindow;
class QPoint;
class QProgressBar;
class QCloseEvent;
class QHBoxLayout;
class QMenu;
class QResizeEvent;
class QTimer;
class QVBoxLayout;
class QSplitter;
class QSpinBox;
class QDoubleSpinBox;
class ViewerManager;
class PlaneSurface;
namespace vc::fiber_tracer { struct FiberWidthDragResult; }
class QuadSurface;

class LineAnnotationDialog : public QMainWindow
{
    Q_OBJECT

public:
    void enableFibers3D(CState*, LineAnnotationController*, FiberCollectionController*);
    void setFiberWidth(double baseVoxels, double gapFraction);
    enum class ReoptimizationMode {
        AutoReoptimize,
        NoOptimization,
    };
    using GeneratedControlPointContextResult =
        vc3d::line_annotation::GeneratedControlPointContextResult;

    struct Pane {
        std::string surfaceName;
        QPointer<CChunkedVolumeViewer> viewer;
        QPointer<QMdiSubWindow> subWindow;
    };

    struct FastStripOverlayItems {
        struct SpanLabelItems {
            QGraphicsRectItem* background = nullptr;
            QGraphicsSimpleTextItem* text = nullptr;
        };

        QPointer<CChunkedVolumeViewer> viewer;
        std::string surfaceName;
        QGraphicsPathItem* currentLine = nullptr;
        std::vector<SpanLabelItems> spanLabels;
    };

    struct FastCurrentCutOverlayItems {
        QPointer<CChunkedVolumeViewer> viewer;
        QGraphicsPathItem* centerPoint = nullptr;
        QGraphicsPathItem* controlPoints = nullptr;
        QGraphicsPathItem* seedPoints = nullptr;
        QGraphicsPathItem* linkCandidatePoints = nullptr;
        QGraphicsPathItem* branchControlPoints = nullptr;
        QGraphicsPathItem* pendingBranchControlPoints = nullptr;
        QGraphicsPathItem* sameHvBranchControlPoints = nullptr;
        QGraphicsPathItem* sameHvPendingBranchControlPoints = nullptr;
        // Unreviewed automatic pending links: the automatic palette (cyan,
        // pink same-H/V), solid like the other link states.
        QGraphicsPathItem* autoPendingBranchControlPoints = nullptr;
        QGraphicsPathItem* sameHvAutoPendingBranchControlPoints = nullptr;
        // Hollow yellow rings of kollesis-tagged points, drawn over whichever
        // fill (link state) the point keeps; an unlinked tagged point has no
        // fill at all.
        QGraphicsPathItem* kollesisRings = nullptr;
        // Dotted amber rings of break-tagged points, same layering rule.
        QGraphicsPathItem* breakRings = nullptr;
        QGraphicsPathItem* fiberIntersections = nullptr;
        QGraphicsPathItem* linkCandidateFiberIntersections = nullptr;
        // An approval window's crossings of the solve (constraintCrossingsNear):
        // circles, the marked ones in the approval colour.
        QGraphicsPathItem* constraintCrossings = nullptr;
        QGraphicsPathItem* markedConstraintCrossings = nullptr;
        // One item per link state (kLinkStateCount, indexed by
        // linkStateIndex): the projected X of a linked fiber and the
        // connector from the local control point, both in that state's colour.
        static constexpr size_t kLinkStateCount = 4;
        std::array<QGraphicsPathItem*, kLinkStateCount> branchLinkFiberIntersections{};
        std::array<QGraphicsPathItem*, kLinkStateCount> fiberIntersectionConnectors{};
        QGraphicsPathItem* ghostControlPointPrev = nullptr;
        QGraphicsPathItem* ghostControlPointNext = nullptr;
    };

    using GeneratedOverlay = vc3d::line_annotation::GeneratedOverlay;
    using GeneratedSpanAlignmentMetric = vc3d::line_annotation::GeneratedSpanAlignmentMetric;
    using GeneratedViews = vc3d::line_annotation::GeneratedViews;
    using VolumeSelectorFactory = std::function<QWidget*(QWidget*)>;

    explicit LineAnnotationDialog(ViewerManager* viewerManager,
                                  VolumeSelectorFactory volumeSelectorFactory = {},
                                  QWidget* parent = nullptr);

    void showWithSavedGeometry();
    CChunkedVolumeViewer* addPane(const std::string& surfaceName,
                                  const QString& title,
                                  const CChunkedVolumeViewer::CameraState& camera);
    // Takes the views by value: the caller hands its (large - all line
    // points, normals, branch polylines, strip map) struct over instead of
    // this dialog copying it a second time.
    bool setGeneratedLineViews(GeneratedViews views,
                               const CChunkedVolumeViewer::CameraState& camera);
    // Shift freshly rebuilt strip surfaces so the fiber spot under the live
    // strip cameras keeps its surface coordinate across the update. The
    // controller calls this BEFORE re-registering the surfaces: the strip
    // viewers keep their raw camera coordinates when they adopt replacements,
    // so anchoring the new parameterization instead of moving the cameras
    // keeps every frame — old, new, and the held overlays in between —
    // pixel-stable through the swap. No-op without live strip views.
    void anchorGeneratedStripSurfacesForUpdate(
        QuadSurface* newLineSurface,
        QuadSurface* newLineSideSlice,
        const vc::lasagna::LineStripPositionMap& newPositionMap,
        const std::vector<cv::Vec3f>& newLinePoints,
        const std::vector<GeneratedOverlay::ControlPointMarker>& newControls,
        uint64_t newLineRevision) const;
    GeneratedControlPointContextResult showGeneratedControlPointContextMenu(
        const std::string& surfaceName,
        CChunkedVolumeViewer* viewer,
        const QPointF& scenePoint,
        const QPoint& globalPos,
        const vc3d::line_annotation::GeneratedLinkCandidateMenuState& linkCandidateState = {},
        const vc3d::line_annotation::GeneratedLinkCandidateMenuState& mergeCandidateState = {},
        const vc3d::line_annotation::GeneratedLinkCandidateMenuState& newLinkedToCandidateState = {},
        std::function<QString(uint64_t)> fiberDisplayNameForId = {},
        uint64_t currentFiberId = 0);
    const std::vector<Pane>& panes() const { return _panes; }
    ReoptimizationMode reoptimizationMode() const;
    int initialCenterlineLengthVx() const;
    int extrapolationDistanceVx() const;
    // Applied value of the "Break extrapolation" menu row (base voxels): the
    // straight ray past a lone break point or a kollesis termination.
    int breakExtrapolationDistanceVx() const;
    int maxControlPointExtrapolationDistanceVx() const;
    vc3d::line_annotation::FiberOptimizationMode fiberOptimizationMode() const;
    void setFiberOptimizationMode(vc3d::line_annotation::FiberOptimizationMode mode);
    void setLasagnaDatasetOptions(
        std::vector<std::pair<std::string, std::string>> options,
        const std::string& selectedLocation);
    void setNormalSource(const std::string& source);
    void setFiberInferenceDatasetOptions(
        std::vector<std::pair<std::string, std::string>> options,
        const std::string& selectedLocation);
    void setGeneratedControlPoints(std::vector<GeneratedOverlay::ControlPointMarker> controlPoints);
    void setGeneratedBranchOverlayData(
        std::vector<GeneratedOverlay::ControlPointMarker> controlPoints,
        std::vector<std::vector<cv::Vec3f>> branchLinePoints,
        std::vector<GeneratedOverlay::BranchLinkMarker> branchLinks,
        bool requestSideStripIntersections = true,
        std::vector<GeneratedSpanAlignmentMetric> spanAlignmentMetrics = {});
    void setGeneratedFiberIntersectionMarkers(
        std::vector<GeneratedOverlay::FiberIntersectionMarker> markers);
    void setGeneratedSideStripIntersectionBusy(bool busy);
    void setGeneratedSideStripIntersectionProgress(const QString& stage,
                                                   size_t completed,
                                                   size_t total);
    void setGeneratedSideStripIntersectionResult(size_t markerCount, size_t unboundFibers = 0);
    void setGeneratedSideStripIntersectionError();
    void setGeneratedSpanAlignmentMetrics(
        std::vector<GeneratedSpanAlignmentMetric> spanAlignmentMetrics);
    // blockInput=true covers the panes with the input-swallowing overlay
    // (initial seed solves: there is no line to edit yet). blockInput=false
    // shows a passive top-center badge instead and leaves the panes
    // interactive, so control points can keep being placed while a
    // re-optimization runs (edits coalesce in the controller).
    void setOptimizationBusy(bool busy, bool blockInput = true);
    void setOptimizationStatus(bool optimized);
    void setFiberTraceStatus(const QString& summary, const QString& details,
                            bool running, bool warning = false);
    void appendFiberTraceDetail(const QString& detail);
    void setFiberTraceProgress(const QString& summary);
    // Whether a line solve is running and whether edits are queued for one:
    // the overview bar keeps its settled dot layout while either holds (in
    // auto mode; manual mode never dispatches the queue) and adopts the live
    // geometry once neither does. Reported by the controller at every solve
    // start, landing and queue change.
    void setLineSolveActivity(bool running, bool pending);
    // Pane frames ("optimizing" = green). The controller's solve report above is
    // the authority; noteLineSolveStopped only clears the frames early when a
    // dialog or other event processing comes before that report.
    void noteLineSolveStopped();
    // Fiber-follow model preparation for a requested solve (not a warm-up).
    void setFiberModelPreparing(bool preparing);
    // Around a line solve that blocks the GUI thread (linking, finalization).
    class SynchronousSolveScope
    {
    public:
        explicit SynchronousSolveScope(LineAnnotationDialog* dialog);
        ~SynchronousSolveScope();
        SynchronousSolveScope(const SynchronousSolveScope&) = delete;
        SynchronousSolveScope& operator=(const SynchronousSolveScope&) = delete;

    private:
        QPointer<LineAnnotationDialog> _dialog;
    };
    // Empty retracts the notice; see updateUmbilicusNotice().
    void setUmbilicusNotice(const QString& notice);
    void setFiberDisplayName(const QString& name);
    // "H"/"V" (or empty) shown next to the fiber name in the top-right label.
    void setFiberHvTag(const QString& tag);
    // Rebuilds the clickable tag buttons in the top bar. enabled=false while the
    // fiber hasn't been saved yet (tag edits need a stored fiber).
    void setFiberTags(const std::vector<std::string>& knownTags,
                      const std::vector<std::string>& activeTags,
                      bool enabled);
    // Line ranges (line positions) marked on the overview bar: drawn dimmed
    // (also in the strips and cuts), and underlined as approved or stale.
    struct LineRangeDisplay {
        std::vector<std::pair<double, double>> dimmed, approved, stale;
    };
    void setLineRangeDisplay(const LineRangeDisplay& ranges);
    void setCloseAfterFinalizationAllowed(bool allowed);
    // A stored fiber opens read-only with an Enable editing button (disabled
    // when canEdit is false); the fiber settings are locked meanwhile.
    void setReadOnly(bool readOnly, bool canEdit = true);
    // The approval window: the fiber stays read only, but normal points can
    // be set (the cross view's Shift-drag, a control point placement) and
    // stretches given a state. Call after setReadOnly(true).
    void setApprovalMode(bool approval);
    [[nodiscard]] bool approvalMode() const { return _approvalMode; }
    // Move the views to a position on the line (the cut there, the strips centred on it).
    void showLinePosition(double linePosition);
    // Show a range of the line: the strips zoomed onto it and centred, the cut at its middle.
    void showLineRange(double from, double to);
    // Line points of the line the views show; 0 without views.
    [[nodiscard]] size_t generatedLinePointCount() const { return _hasGeneratedViews ? _generatedViews.linePoints.size() : 0; }
    using ApprovalDisplay = vc3d::line_annotation::ApprovalDisplay;
    void setApprovalDisplay(const ApprovalDisplay& display);
    [[nodiscard]] const ApprovalDisplay& approvalDisplay() const { return _approvalDisplay; }
    // Called by the receiver of an edit commit (crossSectionDragFinished,
    // controlDirectionCreated, controlDirectionChanged) as it takes it over.
    void acknowledgeEditCommit() { _editCommitReceived = true; }
    // Menu texts and the Fiber model combo label from the fiber-follow settings.
    void updateFiberFollowMenu();
    void setModelOnlySession(bool enabled);
    void setWorkspaceEmbedded(bool embedded);
    // Programmatic twin of the "current cut follows strip mouse" toggle.
    void setCutFollowEnabled(bool enabled);
    bool cutFollowEnabled() const { return _currentCutFollowsStripMouse; }

signals:
    void volumeOverlayToggleRequested();
    void editingRequested();
    void fiberWidthChanged(double baseVoxels);
    void controlDisplayAngleChanged(size_t controlIndex, double degrees);
    void controlDirectionChanged(size_t controlIndex, cv::Vec3f direction);
    void clearFiberCorrectionsRequested();
    void clearControlCorrectionsRequested(size_t controlIndex);
    void controlDirectionCreated(cv::Vec3f point, double linePosition,
                                 cv::Vec3f lineAnchor, cv::Vec3f direction);
    void crossSectionDragFinished(const std::string& surfaceName, cv::Vec3f point,
                                  double linePosition, cv::Vec3f lineAnchor,
                                  cv::Vec3f normal, bool edge);
    // An edit gesture the user made that is not applied: which gesture, and
    // why. Connected for every window (read-only ones too), so no edit is
    // ever dropped without saying so.
    void editGestureRefused(const QString& gesture, const QString& reason);
    void paneClosed(const std::string& surfaceName);
    void lineSeedRequested(const std::string& surfaceName, cv::Vec3f volumePoint, QPointF scenePoint);
    // lineAnchor: the 3D point of linePosition on the DISPLAYED line, so the
    // controller can resolve the position on its own (possibly renumbered)
    // line without consulting the clicked point.
    void generatedControlPointRequested(const std::string& surfaceName,
                                        cv::Vec3f volumePoint,
                                        double linePosition,
                                        cv::Vec3f lineAnchor);
    void generatedControlPointDeleteRequested(const std::string& surfaceName,
                                              double linePosition,
                                              cv::Vec3f volumePoint);
    // New fiber seeded at volumePoint, seed control point linked to the
    // designated link candidate; linkDirection is the clicked view's normal.
    void generatedNewLineAnnotationLinkedToCandidateRequested(const std::string& surfaceName,
                                                              cv::Vec3f volumePoint,
                                                              cv::Vec3f linkDirection);
    void generatedControlPointBranchOpenRequested(uint64_t branchFiberId,
                                                   int branchControlPointIndex);
    void generatedControlPointLinkCandidateRequested(const std::string& surfaceName,
                                                     size_t controlPointIndex,
                                                     cv::Vec3f volumePoint);
    void generatedControlPointAdjacentLinkCandidateRequested(const std::string& surfaceName,
                                                             size_t controlPointIndex,
                                                             cv::Vec3f volumePoint);
    void generatedControlPointLinkWithCandidateRequested(const std::string& surfaceName,
                                                         size_t controlPointIndex,
                                                         cv::Vec3f volumePoint);
    void generatedControlPointMergeWithCandidateRequested(const std::string& surfaceName,
                                                          size_t controlPointIndex,
                                                          cv::Vec3f volumePoint);
    // Span menu (strips): the two controls of the span in line-position order.
    void generatedSpanSplitRequested(const std::string& surfaceName,
                                     size_t firstControlPointIndex,
                                     size_t secondControlPointIndex,
                                     bool linkHalves);
    void generatedSpanGapChangeRequested(const std::string& surfaceName,
                                         size_t firstControlPointIndex,
                                         size_t secondControlPointIndex,
                                         bool enabled);
    void generatedSpanDamagedChangeRequested(const std::string& surfaceName,
                                             size_t firstControlPointIndex,
                                             size_t secondControlPointIndex,
                                             bool enabled);
    void generatedNearbyAnnotationOpenRequested(uint64_t fiberId, cv::Vec3f volumePoint);
    // "Link <current> and <other>" on a fiber-intersection X: the marker's
    // fiber and point (viewer volume grid), the anchor on the open fiber's
    // drawn line and the line revision it was computed on.
    void generatedNearbyFiberLinkRequested(const std::string& surfaceName,
                                           uint64_t fiberId,
                                           cv::Vec3f intersectionPoint,
                                           double anchorLinePosition,
                                           uint64_t anchorLineRevision);
    void generatedControlPointUnlinkRequested(const std::string& surfaceName,
                                              size_t controlPointIndex,
                                              uint64_t branchFiberId,
                                              int branchControlPointIndex);
    void generatedControlPointLinkPendingChangeRequested(const std::string& surfaceName,
                                                         size_t controlPointIndex,
                                                         uint64_t branchFiberId,
                                                         int branchControlPointIndex,
                                                         bool pending);
    void generatedSegmentInterpolationGoalRequested(const std::string& surfaceName,
                                                    size_t firstControlPointIndex,
                                                    size_t secondControlPointIndex,
                                                    const std::string& goal);
    void generatedControlPointKollesisTerminationChangeRequested(const std::string& surfaceName,
                                                                 size_t controlPointIndex,
                                                                 bool enabled);
    void generatedControlPointBreakChangeRequested(const std::string& surfaceName,
                                                   size_t controlPointIndex,
                                                   bool enabled);
    void generatedSideStripIntersectionQueryRequested(const std::string& surfaceName);
    void showAsMeshRequested();
    void fullOptimizationRequested();
    // The fiber-follow model settings (menu → Fiber follow model) changed.
    void fiberFollowSettingsChanged();
    void fiberFollowConfidenceChanged();
    void fiberTagChangeRequested(const QString& tag, bool enabled);
    // Approval window. bound: 0 the stretch starts, 1 ends at the line
    // position; 2 selects the whole annotated line; 3 the stretch of the
    // fiber map's approval list nearest the line position.
    void approvalSelectionBoundRequested(int bound, double linePosition);
    // aspect: 0 geometry, 1 normals; state: 0 undefined, 1 approved, 2 broken.
    void approvalStateRequested(int aspect, int state);
    // A crossing's neighbour state (ApprovalDisplay::Crossing::state), by its
    // index in the display's crossings.
    void approvalCrossingStateRequested(int index, int state);
    // "Stop iterative" in an iterative annotation window; the window closes
    // after it.
    void iterativeStopRequested();
    void closeFinalizationRequested(QCloseEvent* event);
    void reoptimizationModeChanged(LineAnnotationDialog::ReoptimizationMode mode);
    void fiberOptimizationModeChanged(
        vc3d::line_annotation::FiberOptimizationMode mode);
    void lasagnaDatasetSelectionChanged(const std::string& location);
    void fiberInferenceDatasetSelectionChanged(const std::string& location);
    void normalSourceSelectionChanged(const std::string& source);
    void extrapolationDistanceChanged(int distanceVx);
    void breakExtrapolationDistanceChanged(int distanceVx);

protected:
    void closeEvent(QCloseEvent* event) override;
    void keyPressEvent(QKeyEvent* event) override;
    void keyReleaseEvent(QKeyEvent* event) override;
    void changeEvent(QEvent* event) override;
    bool event(QEvent* event) override;
    void hideEvent(QHideEvent* event) override;
    void resizeEvent(QResizeEvent* event) override;
    bool eventFilter(QObject* watched, QEvent* event) override;

private:
    void bindPaneInteractions(const std::string& surfaceName,
                              CChunkedVolumeViewer* viewer,
                              bool seedPlacementEnabled);
    // One shared cursor cross across the generated panes: the hovered pane
    // broadcasts its cursor volume point to the others. Dialog-local —
    // independent of the global "Sync cursor across views" toggle.
    void connectLinkedCursorMirroring(
        std::vector<QPointer<CChunkedVolumeViewer>> panes);
    // Coalesces mirror updates onto a ~render-tick cadence (same pattern as
    // requestCurrentLinePosition): a burst of mouse moves collapses into one
    // projection + crosshair update per non-hovered pane per tick.
    void requestLinkedCursorMirror(CChunkedVolumeViewer* source,
                                   const std::optional<cv::Vec3f>& point,
                                   std::optional<QPointF> scenePoint = std::nullopt);
    // Pushes the "Mirror cursor across panes" state onto the panes. The block
    // has to sit on the receiving side: the panes belong to the same
    // ViewerManager as the main window, so the global cursor sync would keep
    // feeding them even with this dialog's own broadcast silenced.
    void applyLinkedCursorMirroringToPanes();
    void connectGeneratedOverlayRefresh(CChunkedVolumeViewer* viewer);
    void clearGeneratedOverlayRefreshConnections();
    double linePositionFromStripScene(CChunkedVolumeViewer* viewer, const QPointF& scenePoint) const;
    // The position of the open fiber's DRAWN line nearest a scene point of
    // this pane, with the line revision it was computed on: a strip's centre
    // row (the point's column), the side cut's windowed projection (the
    // nearest drawn, non-tail segment), the current cut's one visible pass
    // (the cut position). nullopt while the pane shows a held frame or when
    // nothing of the line is drawn near the point.
    std::optional<std::pair<double, uint64_t>> nearestVisibleLinePosition(
        CChunkedVolumeViewer* viewer, const QPointF& scenePoint) const;
    // The side cut's overlay as updateGeneratedDynamicOverlaysFast draws it
    // (the cross-slice overlay, the line windowed to half a wrap, the tail
    // range from the plane-near controls), without the cursor marker; one
    // builder for the refresh and for nearestVisibleLinePosition.
    GeneratedOverlay sideCutOverlayFor(
        const GeneratedViews& views,
        const vc3d::line_annotation::GeneratedControlPointLinePositionIndex& controlIndex,
        double linePosition) const;
    // An approval window's crossings of the solve whose other fiber lies near
    // a cut plane (as near as the X markers drawn there).
    [[nodiscard]] std::vector<GeneratedOverlay::ConstraintCrossingMarker> constraintCrossingsNear(
        CChunkedVolumeViewer* viewer, PlaneSurface* plane) const;
    // Coalesced entry point for the mouse-follow path: stores the latest line position and
    // applies it at most once per ~render tick via _lineUpdateTimer, so a burst of mouse-move
    // events collapses into a single (potentially O(N)) plane/overlay rebuild instead of one
    // per event. Discrete callers (keyboard jumps, clicks, scroll) keep calling
    // setCurrentLinePosition directly for immediate response.
    void requestCurrentLinePosition(double position);
    // forceApply bypasses the sub-1e-3 no-op shortcut so a keyboard-pan landing
    // moves the cut planes onto the exact control-point position.
    void syncFibers3D();
    void noteFibers3DControlsChanged(
        const std::vector<GeneratedOverlay::ControlPointMarker>& previousControls);
    QPointer<vc3d::fibers3d::Fiber3DPanel> _fibers3D;
    QPointer<QDockWidget> _fibers3DDock;
    QToolButton* _fibers3DButton = nullptr;
    bool _fibers3DDirty = true;
    void setCurrentLinePosition(double position,
                                bool updateCurrentCutOverlay = true,
                                bool forceApply = false);
    // Left/Right arrow panning between control points. One velocity integrator
    // (generatedArrowPanStep) drives it: a tap brakes into the first control
    // point ahead, a hold cruises through the intermediate ones and lands on the
    // next one after the key comes up, and the opposite arrow reverses mid-pan.
    void startArrowPan(int direction);
    // Control-point line positions plus (when there is room) one boundary
    // target beyond each outer control point: the maximum base-voxel
    // arclength extrapolation distance or the line end, whichever is shorter.
    std::vector<double> arrowPanTargetPositions() const;
    void releaseArrowPanKey(int direction);
    void updateArrowPanStopTarget();
    // Re-validates the pan against an edited control-point set: re-promises
    // the minimum target if the edit removed it, then re-selects the stop
    // target. Cancels when nothing remains in the travel direction.
    void rebaseArrowPanTargets();
    // Cancels the pan and clears the physical key flags when focus leaves the
    // window/app (the key-up is delivered elsewhere; don't render unattended).
    void stopArrowPanForFocusLoss();
    void tickArrowPan();
    void finishArrowPan(double position);
    void cancelArrowPan();
    // Up/Down: scale the cruise speed (persisted) and flash the badge.
    void adjustArrowPanCruiseSpeed(double factor);
    void updateArrowPanSpeedIndicator();
    // Keeps the current-position line centered in the strips while the keyboard
    // pan scrolls them underneath it. Vertical only on the initial snap. Takes
    // the position explicitly so each tick can move the camera BEFORE the
    // overlay rebuild bakes it into the drawn line position.
    void centerStripsOnLinePosition(double linePosition, bool includeVertical);
    void jumpToPreviousControlPoint();
    void jumpToNextControlPoint();
    bool shiftCurrentLinePositionByScrollSteps(int steps);
    // Ctrl+Shift+wheel in the current cut: slide the cut plane straight along
    // its normal by the arclength the marker advances, WITHOUT re-posing it on
    // the model line, so a point can be placed where the true fiber is when the
    // model prediction has diverged. The side cut and strips stay where they
    // are; any along-line navigation snaps the plane back.
    bool shiftCurrentCutStraightAheadByScrollSteps(int steps);
    bool shiftSideCutPlaneNormalOffsetByScrollSteps(int steps);
    bool shiftCutPlaneNormalOffsetByScrollSteps(PlaneSurface* plane,
                                                CChunkedVolumeViewer* viewer,
                                                int steps,
                                                double& offsetVx,
                                                const char* renderReason);
    bool applyCutPlaneNormalOffset(PlaneSurface* plane, double offsetVx) const;
    void resetGeneratedCutNormalOffsets(bool forceRender);
    // "B": zero every accumulated normal offset — the side cut plane's and
    // both strips' surface offsets — and snap a straight-ahead displaced
    // current cut (Ctrl+Shift-scroll) back onto the model line.
    void resetGeneratedNormalOffsets();
    void setCurrentCutFollowsStripMouse(bool follows);
    void requestGeneratedSideStripIntersections();
    cv::Vec3f branchLinkDirectionForViewer(CChunkedVolumeViewer* viewer,
                                           double linePosition) const;
    bool controlPointPlacementAllowedAt(double linePosition) const;
    vc3d::line_annotation::GeneratedCurrentLineMarkerState currentLineMarkerState() const;
    double snappedControlPointPosition(double position) const;
    // Cumulative base-voxel arclengths of the displayed line (one per point),
    // or an empty vector when no usable map exists; along-line motion (wheel,
    // arrow pan, Space snap) is measured in these units.
    const std::vector<double>& currentLineArclengths() const;
    void rebuildGeneratedStaticStripOverlays();
    // Arrow-pan tick: shift the static strip overlays with the camera (exact
    // while the zoom is unchanged), rebuilding only when it is not.
    void updateStaticStripOverlaysForPan();
    void rebuildGeneratedDynamicOverlays(bool updateCurrentCutOverlay = true,
                                         bool updateSpanLabels = true);
    void updateGeneratedDynamicOverlaysFast(bool updateCurrentCutOverlay,
                                            bool updateSpanLabels);
    void clearFastGeneratedOverlayItemRefs();
    void rebuildGeneratedOverlays(bool requestSideStripIntersections = true);
    void installGeneratedViewShortcuts();
    void resetGeneratedViews();
    bool toggleCurrentCutFollowFromKeyboard();
    bool placeControlPointAtCurrentLinePosition();
    bool rotateCurrentCut(vc3d::line_annotation::GeneratedCutRotationAxis axis, float radians);
    cv::Vec3f currentCutViewerCenterVolumePoint() const;
    void captureInitialGeneratedViewState();
    void restoreInitialGeneratedViewerCameras();
    // Returns the viewer overlay-group key the items were registered under.
    std::string applyOverlayForViewer(const std::string& overlayKey,
                               CChunkedVolumeViewer* viewer,
                               const GeneratedOverlay& overlay);
    // Hover highlight of the strip target (control point or span) that a
    // Ctrl+right-click at the mouse would open the menu for.
    // `redraw` skips the unchanged-target shortcut: the static markers were
    // just re-projected (a rebuild, which a normal-offset change can trigger
    // with the camera unchanged), so the glow must be re-projected too.
    void updateStripContextHover(size_t stripIndex, const QPointF& scenePoint, bool redraw = false);
    // Re-resolves the highlight from the pointer's remembered viewport
    // position (after a pan, zoom or overlay rebuild) or clears it.
    void refreshStripContextHover(size_t stripIndex, bool redraw = false);
    // True when the strip's static overlays (the control markers) were placed
    // or translated for the camera the viewer has now; while false the
    // markers lag the camera until the coalesced rebuild or the pan tick.
    bool stripStaticPlacementCurrent(size_t stripIndex) const;
    void clearStripContextHover(size_t stripIndex);
    const vc3d::line_annotation::GeneratedStripContextIndex& stripContextIndex();
    // The generated views' controls or position map changed: the index is
    // stale and so is any glow drawn from it.
    void invalidateStripContextIndex();
    vc3d::line_annotation::GeneratedOverviewGateState overviewGateState() const;
    // Returns the request's token; retirePendingPlacement(token) after the
    // synchronous request returns drops the entry if no publish consumed it.
    uint64_t recordPendingPlacement(const cv::Vec3f& volumePoint, double linePosition);
    void retirePendingPlacement(uint64_t token);
    void rebaseProvisionalControlArcLengths();
    bool publishedControlsIndexDisplayedLine() const;
    void noteDisplayedLineControls();
    // Carry a position on the displayed line (its line-space controls, plus
    // the controls placed since it was published, from the resolved
    // placement entries recorded for its revision) to a newly published
    // line: see carriedGeneratedLinePosition. Controls whose revision does
    // not name their line are not used as anchors.
    double carriedLinePosition(
        const std::vector<cv::Vec3f>& oldLinePoints,
        const std::vector<GeneratedOverlay::ControlPointMarker>& oldControls,
        const std::vector<vc3d::line_annotation::GeneratedPendingPlacement>& oldResolvedPlacements,
        uint64_t oldLineRevision,
        const std::vector<cv::Vec3f>& newLinePoints,
        const std::vector<GeneratedOverlay::ControlPointMarker>& newControls,
        uint64_t newLineRevision,
        double oldPosition) const;
    GeneratedOverlay zSliceOverlay(const GeneratedViews& views,
                                   const vc3d::line_annotation::GeneratedControlPointLinePositionIndex& controlIndex,
                                   double linePosition,
                                   bool emphasized,
                                   CChunkedVolumeViewer* viewer,
                                   PlaneSurface* plane) const;
    cv::Vec3f interpolatedLinePoint(double linePosition) const;
    cv::Vec3f interpolatedLineTangent(double linePosition) const;
    // The strip's own normal at a line position (GeneratedViews::lineUpVectors),
    // perpendicular to the tangent: the one up direction of every cut view.
    cv::Vec3f interpolatedLineUp(double linePosition, const cv::Vec3f& tangent) const;
    bool updatePlaneSurface(PlaneSurface* plane, double linePosition) const;
    bool updateSidePlaneSurface(PlaneSurface* plane, double linePosition) const;
    bool handleKeyPress(QKeyEvent* event);
    bool handleKeyRelease(QKeyEvent* event);
    // Pushes line length, control dots, and the current-position marker to the
    // schematic overview bar.
    void updateOverviewBar();
    // The heavy part of updateOverviewBar: layouts, anchors, cumulative arc
    // lengths, dots and pieces. Runs only while _overviewLayoutDirty.
    void rebuildOverviewBarLayout();
    // Ctrl+right-click on an overview-bar control point: synthesize the matching
    // bottom-strip scene point and route through its context-menu signal so the
    // controller-supplied menu behaves exactly like an in-viewer click.
    void forwardOverviewControlContextMenu(double linePosition, QPoint globalPos);
    // "R": one-shot jump of the other panes to the cursor's line position on the
    // overview bar (works regardless of follow mode; leaves it unchanged).
    void snapPanesToOverviewCursor();
    // Mirrors the along-line position and zoom from one strip viewer to the
    // other; vertical offset stays per-strip.
    void syncLinkedStripCamera(CChunkedVolumeViewer* source);
    // Pause badge on the bottom strip while mouse-follow is toggled off (Space).
    void updatePauseIndicator();
    // "optimized"/"not optimized" badge in the bottom strip's top-right corner.
    void updateOptimizationStatusIndicator();
    // Red notice at the bottom strip's top-left when the package's umbilicus
    // could not be used, so that falling back to the volume centre is visible
    // rather than only logged.
    void updateUmbilicusNotice();
    void updateOptimizationOverlayGeometry();
    void updateFiberNameLabel();
    void rebuildDatasetMenus();
    void chooseFiberFollowCheckpoint();
    void restoreWindowGeometry();
    void saveWindowGeometry() const;
    void restoreGeneratedViewStateSettings();
    void saveGeneratedViewStateSettings();

    ViewerManager* _viewerManager = nullptr;
    QVBoxLayout* _layout = nullptr;
    QComboBox* _fiberOptimizationCombo = nullptr;
    QMenu* _lasagnaDatasetMenu = nullptr;
    QMenu* _fiberInferenceDatasetMenu = nullptr;
    QMenu* _normalSourceMenu = nullptr;
    std::string _normalSource = "lasagna";
    bool _modelOnlySession = false;
    QDoubleSpinBox* _fiberFollowConfidenceSpin = nullptr;
    QAction* _fiberFollowEnabledAction = nullptr;
    QAction* _fiberFollowCheckpointAction = nullptr;
    QAction* _fiberFollowPythonAction = nullptr;
    std::vector<std::pair<std::string, std::string>> _lasagnaDatasetOptions;
    std::vector<std::pair<std::string, std::string>> _fiberInferenceDatasetOptions;
    std::string _selectedLasagnaDatasetLocation;
    std::string _selectedFiberInferenceDatasetLocation;
    // Checked = auto-reoptimize after each edit; unchecked = no optimization.
    QAction* _autoReoptimizeAction = nullptr;
    QAction* _showAsMeshAction = nullptr;
    QAction* _fullOptimizationAction = nullptr;
    QSpinBox* _initialCenterlineLengthSpin = nullptr;
    QDoubleSpinBox* _fiberWidthSpin = nullptr;
    QDoubleSpinBox* _controlAngleSpin = nullptr;
    std::optional<size_t> _angleControlIndex;
    QAction* _showFiberWidthAction = nullptr;
    QAction* _showFiberNormalAction = nullptr;
    struct FiberGuideItems {
        QPointer<CChunkedVolumeViewer> viewer;
        QGraphicsPathItem* center = nullptr;
        QGraphicsPathItem* width = nullptr;
        QGraphicsPathItem* cursorWidth = nullptr;
        double cachedWidth = -1;
        double cachedGapFraction = -1;
        double cachedCursorHalfLength = -1;
    };
    std::array<FiberGuideItems, 2> _fiberGuides;
    struct CrossSectionDrag {
        QPointF pressScene, edgeScene;
        cv::Vec3d center, normal, axis, planeNormal, sceneX, sceneY, lineAnchor;
        double width = 0, linePosition = 0;
        int handle = 0;
        bool moved = false;
        bool mouseDown = false, changed = false, normalChanged = false;
    };
    std::optional<CrossSectionDrag> _crossSectionDrag;
    QPointer<QObject> _crossSectionDragPreview;
    bool handleCrossSectionDragEvent(QObject* watched, QEvent* event);
    struct DirectionDrag {
        QPointer<CChunkedVolumeViewer> viewer;
        size_t controlIndex = 0;
        QPointF origin;
        QPoint pressPixel;
        bool moved = false;
        bool createControl = false;
        double linePosition = 0;
        cv::Vec3f point, lineAnchor;
        cv::Vec3d axis, normal, along, across;
        cv::Vec2f surfaceOrigin;
        std::optional<cv::Vec3d> result;
    };
    std::optional<DirectionDrag> _directionDrag;
    QPointer<QObject> _directionPreview;
    bool handleDirectionDragEvent(QObject* watched, QEvent* event);
    void cancelDirectionDrag();
    // `discardedBecause`: why a drag is thrown away rather than committed. A
    // stroke the user made is then reported (crossSectionDragRefused), never
    // dropped in silence; empty for the commit path and for "nothing pending".
    // Receipt of an edit commit: the receiver acknowledges while the commit
    // signal is being delivered; a commit nobody acknowledged is reported.
    bool _editCommitReceived = false;
    // Shown while an edit's re-trace is running or queued (setLineSolveActivity).
    QPointer<QWidget> _lineSolveNotice;
    void reportUnreceivedEditCommit(const QString& gesture, const class QMetaMethod& commitSignal);
    void cancelCrossSectionDrag(const QString& discardedBecause = {});
    void finishCrossSectionDrag();
    // The Shift key-up that commits a pending cross-view drag can go to
    // another widget; while a stroke is pending this timer looks at the
    // keyboard itself and commits once Shift is up.
    QTimer* _crossSectionCommitPoll = nullptr;
    void drawCrossSectionDragPreview(const vc::fiber_tracer::FiberWidthDragResult& result);
    void updateFiberDisplayControlsAndGuides();
    void updateFiberWidthCursor(CChunkedVolumeViewer* viewer, std::optional<QPointF> scenePoint);
    void refreshFiberWidthCursors();
    QSpinBox* _extrapolationDistanceSpin = nullptr;
    QSpinBox* _breakExtrapolationDistanceSpin = nullptr;
    // Values committed via the menu rows' Apply buttons; the spinboxes hold
    // uncommitted edits until then (and revert when the menu reopens).
    int _appliedInitialCenterlineLengthVx = 0;
    int _appliedExtrapolationDistanceVx = 0;
    int _appliedBreakExtrapolationDistanceVx = 0;
    QSpinBox* _maxControlPointExtrapolationDistanceSpin = nullptr;
    QLabel* _fiberNameLabel = nullptr;
    QPushButton* _enableEditingButton = nullptr;
    LineRangeDisplay _lineRanges;
    bool _readOnly = false;
    bool _approvalMode = false;
    QWidget* _approvalPanel = nullptr;
    QLabel* _approvalLabel = nullptr;
    // The approval window's costs (ApprovalDisplay::costs), in a dock of its
    // own above the Fibers 3D dock; made with the first costs shown.
    QPointer<QDockWidget> _approvalCostDock;
    QLabel* _approvalCostLabel = nullptr;
    QComboBox* _approvalGeometryCombo = nullptr;
    QComboBox* _approvalNormalsCombo = nullptr;
    QPushButton* _approvalStopButton = nullptr;
    ApprovalDisplay _approvalDisplay;
    // The neighbour dropdowns: one per crossing along the top or bottom edge
    // of the side strip (the side the other fiber crosses on), moved with the
    // strips' camera; a small button where two dropdowns would overlap. The
    // bar draws a line from each to the other fiber's crossing point.
    QPointer<QWidget> _approvalCrossingBar;
    struct ApprovalCrossingBox {
        QPointer<QWidget> full;
        QPointer<QWidget> compact;
    };
    std::vector<ApprovalCrossingBox> _approvalCrossingBoxes;
    void rebuildApprovalCrossingBar();
    void layoutApprovalCrossingBar();
    QPointer<QLabel> _optimizationStatusLabel;
    bool _optimizationStatusOptimized = false;
    QWidget* _fiberTraceStatus = nullptr;
    QLabel* _fiberTraceStatusText = nullptr;
    QProgressBar* _fiberTraceProgress = nullptr;
    QPlainTextEdit* _fiberTraceDetails = nullptr;
    QTimer* _fiberTraceTimer = nullptr;
    QElapsedTimer _fiberTraceElapsed;
    QString _fiberTraceSummary;
    bool _fiberTraceRunning = false;
    bool _lineSolveRunning = false;
    vc3d::line_annotation::PaneActivity _paneActivity;
    std::vector<QPointer<PaneBorder>> _paneBorders;
    void addPaneBorder(QWidget* pane);
    QColor paneBorderColor() const;
    void updatePaneBorders(bool repaintNow = false);
    void fitToolbarSpinBoxes();
    double shiftScrollVoxelsPerNotch() const;
    bool _lineSolvePending = false;
    // Set by every geometry/controls publish, cleared by the controller's
    // next setLineSolveActivity report: the overview bar adopts a layout as
    // settled only from a confirmed, idle state.
    bool _overviewGeometryUnconfirmed = false;
    // The overview bar's layout (dots, pieces, marker mapping) must be
    // rebuilt: set by every geometry/controls write, gate change, placement
    // request and mode toggle; cleared by the rebuild. A cursor move alone
    // leaves it clear and only moves the marker.
    bool _overviewLayoutDirty = true;
    // The overview bar's dot layout of the last settled geometry, keyed by
    // control volume point (see GeneratedOverviewLayout); empty until the
    // first publish of a fiber.
    vc3d::line_annotation::GeneratedOverviewLayout _overviewSettledLayout;
    // The last published control set whose line positions index the line
    // this dialog shows (_generatedViews.linePoints): set with every line
    // publish, left alone by controls-only publishes, which during a solve
    // index the controller's provisional line instead. The overview bar maps
    // the current-position marker and clicks through these.
    std::vector<GeneratedOverlay::ControlPointMarker> _overviewLineSpaceControls;
    // Their layout on the displayed line (arc lengths, total): the space
    // provisional controls are re-expressed in.
    vc3d::line_annotation::GeneratedOverviewLayout _overviewDisplayedLayout;
    // Fractions given to controls placed since the geometry settled, kept by
    // identity until it settles again.
    std::vector<vc3d::line_annotation::GeneratedOverviewAnchor> _overviewProvisionalFractions;
    // The published controls were re-expressed on the displayed line (their
    // positions still index the controller's line): never adopt them.
    bool _controlsRebased = false;
    std::vector<GeneratedOverlay::ControlPointMarker> _heldOverviewLineSpaceControls;
    vc3d::line_annotation::GeneratedOverviewLayout _heldOverviewDisplayedLayout;
    // Placements requested from this dialog whose publish is still to come
    // (see generatedDisplaySpaceControlArcLengths); cleared when the geometry
    // settles.
    std::vector<vc3d::line_annotation::GeneratedPendingPlacement> _pendingPlacements;
    // Displayed-line arc lengths already given to provisional controls, by
    // the control's point and displayed revision, so repeated provisional
    // publishes keep drawing them in one spot; cleared when the geometry
    // settles.
    std::vector<vc3d::line_annotation::GeneratedPendingPlacement> _overviewResolvedArcs;
    std::vector<vc3d::line_annotation::GeneratedPendingPlacement> _heldPendingPlacements;
    uint64_t _lastPlacementToken = 0;
    // The overlay only blocks the mouse, so keyboard-driven edits have to test
    // this themselves before they queue any deferred state.
    // True only while the blocking overlay is up (busy && blockInput):
    // passive-badge solves keep editing live, and key handlers must match
    // what a mouse click can reach.
    bool _optimizationInputBlocked = false;
    QWidget* _tagRowWidget = nullptr;
    QHBoxLayout* _tagRowLayout = nullptr;
    QProgressBar* _sideStripIntersectionProgress = nullptr;
    QAction* _mirrorCursorAction = nullptr;
    QAction* _resetViewsAction = nullptr;
    QPointer<QWidget> _optimizationOverlay;
    QMdiArea* _mdiArea = nullptr;
    std::vector<Pane> _panes;
    bool _suppressPaneClosed = false;
    bool _closeAfterFinalizationAllowed = false;
    bool _closing = false;
    bool _workspaceEmbedded = false;
    QString _fiberDisplayName;
    QString _fiberHvTag;

    QWidget* _generatedTopWidget = nullptr;
    std::vector<QPointer<QWidget>> _generatedContainers;
    QPointer<QSplitter> _generatedOuterSplitter;
    QPointer<QSplitter> _generatedTopSplitter;
    QPointer<QSplitter> _generatedStripSplitter;
    // Persisted splitter sizes so resizing survives the teardown/rebuild that happens on
    // every point placement (mirrors the camera-state preservation in setGeneratedLineViews).
    QList<int> _savedOuterSplitterSizes;
    QList<int> _savedTopSplitterSizes;
    QList<int> _savedStripSplitterSizes;
    bool _haveSavedCurrentCutZoom = false;
    float _savedCurrentCutZoom = 1.0f;
    bool _haveSavedSideCutZoom = false;
    float _savedSideCutZoom = 1.0f;
    std::vector<float> _savedStripZooms;
    std::vector<QMetaObject::Connection> _generatedOverlayRefreshConnections;
    std::vector<FastStripOverlayItems> _fastStripOverlayItems;
    // Per strip viewer: the viewer group the current static overlay was
    // registered under (the key registration returned, used verbatim for the
    // pan-time translation) and the camera it was built for.
    struct StaticStripOverlayPlacement {
        std::string groupKey;
        vc3d::line_annotation::GeneratedOverlayCameraBaseline camera;
    };
    std::vector<StaticStripOverlayPlacement> _staticStripOverlayPlacements;
    // A missing group during a pan means a registration/lookup mismatch, not a
    // legitimate rebuild reason; warn once per pan so it cannot hide behind
    // the rebuild fallback.
    bool _staticStripOverlayPanFallbackWarned = false;
    FastCurrentCutOverlayItems _fastCurrentCutOverlayItems;
    QPointer<CChunkedVolumeViewer> _currentCutViewer;
    QPointer<CChunkedVolumeViewer> _sideCutViewer;
    // In-place updates: keep drawing each pane's overlays from the pre-update
    // views until THAT pane adopts its first rendered frame of the re-optimized
    // surfaces (renderFrameCompleted), so a newly placed control point appears
    // together with the revised image instead of a beat earlier on the stale one.
    GeneratedViews _heldGeneratedViews;
    vc3d::line_annotation::GeneratedControlPointLinePositionIndex _heldControlIndex;
    // Line position the held overlays were drawn at; panes with a pending swap
    // keep their position markers here until their new frame lands.
    double _heldLinePosition = 0.0;
    bool _currentCutOverlaySwapPending = false;
    bool _sideCutOverlaySwapPending = false;
    std::vector<bool> _stripOverlaySwapPending;
    // True while a strip or cut context menu is open: the hover highlight
    // stays off so the menu preview is the only highlight on screen.
    bool _stripContextMenuOpen = false;
    // Per strip, the pointer's last known viewport position, from the strip's
    // own move events, forgotten on leave. The hover refresh after a pan, zoom
    // or rebuild re-resolves from here and never asks the platform where the
    // cursor is (stale or unavailable on Wayland).
    std::vector<std::optional<QPoint>> _stripHoverLocalPos;
    // The strips' click-zone index (controls in line order with their centre
    // line grid columns), built on demand and dropped whenever the generated
    // views' controls or position map change; both strips share it. Every
    // write to _generatedViews, its controlPoints or its stripPositionMap
    // must call invalidateStripContextIndex() (see setGeneratedControlPoints,
    // setGeneratedBranchOverlayData, setGeneratedLineViews).
    std::optional<vc3d::line_annotation::GeneratedStripContextIndex> _stripContextIndex;
    // What the hover glow currently shows per strip and the camera it was
    // drawn for: an unchanged target under an unchanged camera is not
    // redrawn, a pure pan translates the glow like the static overlays.
    struct StripHoverDrawn {
        std::optional<vc3d::line_annotation::GeneratedStripContextTarget> target;
        vc3d::line_annotation::GeneratedOverlayCameraBaseline camera;
    };
    std::vector<StripHoverDrawn> _stripHoverDrawn;
    // The control point an overview-bar dot click names, for the duration of
    // the forwarded (synchronous) menu request; see forwardOverviewControlContextMenu.
    std::optional<double> _overviewContextControlLinePosition;
    std::vector<QPointer<CChunkedVolumeViewer>> _stripViewers;
    // Schematic fixed-height bar above the cut views: a straight line with the
    // control points (LineAnnotationOverviewBar, file-local in the .cpp).
    QPointer<QWidget> _overviewBar;
    QPointer<QLabel> _pauseIndicator;
    QPointer<QLabel> _umbilicusNoticeLabel;
    QString _umbilicusNotice;
    GeneratedViews _generatedViews;
    // Sign applied to the displayed line tangent so the current cut's screen
    // left/right and the side cut's vertical do not depend on the arbitrary
    // stored point order. Recomputed once per materialization.
    float _displayTangentSign = 1.0f;
    bool _hasGeneratedViews = false;
    // Coalescing of the mouse-follow line-position updates onto a ~render-tick cadence.
    // requestCurrentLinePosition() stashes the latest position here and (re)arms the timer;
    // its timeout applies the most recent value once, so N moves between ticks collapse to one.
    QTimer* _lineUpdateTimer = nullptr;
    double _pendingLinePosition = 0.0;
    bool _lineUpdatePending = false;
    double _currentLinePosition = 0.0;
    double _initialCurrentLinePosition = 0.0;
    bool _currentCutFollowsStripMouse = true;
    cv::Matx33f _currentCutManualRotation = cv::Matx33f::eye();
    bool _currentCutManualRotationActive = false;
    double _currentCutNormalOffsetVx = 0.0;
    // Set while Ctrl+Shift+wheel has slid the current cut plane off the model
    // line; cleared wherever the plane is re-posed from the line.
    bool _currentCutStraightAheadActive = false;
    // Translation sign along the plane normal, fixed at the gesture's first
    // notch (see straightAheadDirection).
    double _currentCutStraightAheadDirection = 1.0;
    double _sideCutNormalOffsetVx = 0.0;
    bool _generatedOverlayRefreshQueued = false;
    // Generation-based deduplication of the coalesced overlay refresh: every
    // overlaysUpdated bumps the generation; a landing's full rebuild records
    // the generation it covered, and the queued callback skips only when no
    // newer update arrived in between.
    uint64_t _generatedOverlayRefreshGeneration = 0;
    uint64_t _generatedOverlayRefreshCoveredGeneration = 0;
    bool _syncingStripCameras = false;
    std::vector<QPointer<CChunkedVolumeViewer>> _linkedCursorPanes;
    QPointer<CChunkedVolumeViewer> _linkedCursorSource;
    std::optional<cv::Vec3f> _pendingLinkedCursorPoint;
    std::optional<QPointF> _pendingLinkedCursorScenePoint;
    // Owned single-shot coalescing timer (like _lineUpdateTimer); stopped on
    // pane teardown so a pending mirror can't stamp a pre-rebuild point onto
    // freshly built panes.
    QTimer* _linkedCursorMirrorTimer = nullptr;
    vc3d::line_annotation::GeneratedControlPointLinePositionIndex _generatedControlIndex;
    // Arrow-key pan integrator. _arrowPanDirection is the travel direction and
    // stays set while a released tap coasts into its target; _arrowPanKeyHeld
    // only tracks the key. _arrowPanMinimumTarget is the first control point the
    // gesture promised at press time (NaN when idle), so a hold can never land
    // short of what the same tap would have reached.
    int _arrowPanDirection = 0;
    bool _arrowPanKeyHeld = false;
    // Physical key state of the two horizontal arrows, so releasing a reversal
    // key can hand the pan back to the key that is still held down.
    bool _arrowKeyLeftDown = false;
    bool _arrowKeyRightDown = false;
    // Distinguishes a pan that ended by landing from one that was cancelled
    // (space, edits): only a landed pan may hand back to a still-held key.
    bool _arrowPanEndedByLanding = false;
    double _arrowPanVelocity = 0.0;
    // Unit the running pan's velocity is in (true: base-voxel arclength,
    // false: line positions); a change mid-gesture cancels the pan.
    std::optional<bool> _arrowPanArclengthUnits;
    std::optional<double> _arrowPanStopTarget;
    double _arrowPanMinimumTarget = std::numeric_limits<double>::quiet_NaN();
    double _arrowPanCruiseSpeed =
        vc3d::line_annotation::kGeneratedArrowPanDefaultSpeed;
    QTimer* _arrowPanTimer = nullptr;
    QElapsedTimer _arrowPanClock;
    QPointer<QLabel> _arrowPanSpeedLabel;
    QTimer* _arrowPanSpeedLabelTimer = nullptr;
    bool _restoredWindowGeometry = false;
    bool _haveInitialCurrentCutCamera = false;
    CChunkedVolumeViewer::CameraState _initialCurrentCutCamera;
    bool _haveInitialSideCutCamera = false;
    CChunkedVolumeViewer::CameraState _initialSideCutCamera;
    std::vector<CChunkedVolumeViewer::CameraState> _initialStripCameras;
};
