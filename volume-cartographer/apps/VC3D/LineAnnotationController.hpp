#pragma once

#include <set>

#include "vc/fiber_tracer/FiberDisplay.hpp"

#include <QObject>
#include <QPointF>
#include <QPointer>
#include <QString>
#include <QFutureWatcher>
#include <QThreadPool>

#include <array>
#include <atomic>
#include <limits>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>
#include <opencv2/core/mat.hpp>

#include "OpenDataVolumeOrientation.hpp"
#include "vc/fiber_tracer/FiberHvClassification.hpp"
#include "LineAnnotationFiberDeletion.hpp"
#include "LineAnnotationFiberSegments.hpp"
#include "LineAnnotationFiberLinkValidation.hpp"
#include "LineAnnotationStoredFiber.hpp"
#include "FiberMapAutoLink.hpp"
#include "FiberMapStaleness.hpp"
#include "LineAnnotationStructuralEdits.hpp"
#include "LineAnnotationGeneratedViews.hpp"
#include "vc/fiber_tracer/FiberSideStripIntersections.hpp"
#include "vc/core/util/Umbilicus.hpp"
#include <vc_object_store/Uuid.hpp>
#include <vc_object_store/objects/Transactions.hpp>
#include <vc_object_store/objects/VolumeUmbilicus.hpp>
#include "vc/lasagna/LineOptimizer.hpp"
#include "volume_viewers/CChunkedVolumeViewer.hpp"

class CState;
class FiberSaveBatchTracker;
class LineAnnotationDialog;
class QEvent;
class QPoint;
class Surface;
class SurfacePanelController;
class ViewerManager;
class VolumePkg;
class QWidget;
class QTemporaryDir;
namespace vc::lasagna { class LasagnaDataset; class LasagnaNormalSampler; }
namespace vc::fiber_tracer { class FiberPredictionField; }

// LineAnnotationController::beginFiberMapSnapshot's state, opaque to other headers.
struct FiberMapSnapshotDecodeState;
namespace vc::fiber_graph { class ScaffoldRunMonitor; }

class LineAnnotationController : public QObject
{
    Q_OBJECT

public:
    enum class InitialDirectionMode {
        Sideways,
        ZInOut,
    };

    struct OptimizationTaskResult {
        bool ok = false;
        std::filesystem::path manifestPath;
        cv::Vec3d seedPoint{0.0, 0.0, 0.0};
        std::vector<vc3d::line_annotation::LineControlPoint> controlPoints;
        cv::Vec3d sourceSliceNormal{0.0, 0.0, 1.0};
        InitialDirectionMode initialDirectionMode = InitialDirectionMode::Sideways;
        vc::lasagna::LineOptimizationResult result;
        std::optional<Rect3D> focusBoundsBase;
        bool focusBoundsApplied = false;
        std::string error;
        std::string eventName;
        QString fiberTraceSummary;
        QString fiberTraceDetails;
        bool fiberTraceWarning = false;
    };

    // One fiber's polyline as the side-strip intersection query consumes
    // it: an immutable shared snapshot plus a memoized hash of its points
    // and control points. Snapshots are cached per fiber and rebuilt only
    // when the fiber's geometry actually changed (stored generation, or the
    // owning session's line revision/edit epoch), so a query no longer
    // deep-copies and re-hashes every candidate fiber per placement.
    struct SideStripFiberSnapshot {
        std::shared_ptr<const vc::fiber_tracer::FiberPolyline> polyline;
        uint64_t geometryHash = 0;
    };

    struct FiberSummary {
        struct AlignmentMetrics {
            bool available = false;
            bool pending = false;
            int sampleCount = 0;
            double meanErrorDegrees = 0.0;
            double maxErrorDegrees = 0.0;
            std::string error;
        };

        struct SpanSummary {
            int spanIndex = 0;
            int firstControlIndex = 0;
            int secondControlIndex = 0;
            int controlPointCount = 0;
            int linePointCount = 0;
            double lengthVx = 0.0;
            AlignmentMetrics alignment;
            // Actual producer of the stored span geometry: 'C' (cspline),
            // 'L' (lasagna), or 'T' (prediction trace).
            char interpMarker = 'L';
            // Predictions provenance: the fiber-inference manifest the
            // trace ran with (segment_to_next.fiber_manifest); empty for
            // non-trace spans.
            std::string fiberManifest;
        };

        uint64_t id = 0;
        std::string name;
        int controlPointCount = 0;
        int linePointCount = 0;
        // The whole stored line, open tails included: what the agent bridge
        // measures arclengths against.
        double lengthVx = 0.0;
        // The line between the outermost control points (the sum of the
        // spans; nothing when they all sit on one line point), what the
        // panels show as the fiber's length; the whole line with fewer than
        // two finite control points.
        double annotatedLengthVx = 0.0;
        AlignmentMetrics alignment;
        std::vector<SpanSummary> spans;
        double hvZDistance = 0.0;
        double hvFiberLength = 0.0;
        double horizontalScore = 0.0;
        double verticalScore = 0.0;
        double automaticCertainty = 0.0;
        std::string automaticHvTag;
        std::string manualHvTag;
        std::vector<std::string> tags;
        // Number of fibers in this fiber's branch-link connected component
        // (including itself); 0 when the fiber has no links.
        int linkedFiberCount = 0;
        // Number of branch links on this fiber still awaiting review approval.
        int pendingLinkCount = 0;
        // Interpolation provenance of the stored geometry (see deriveTraceState).
        vc3d::line_annotation::FiberTraceState traceState =
            vc3d::line_annotation::FiberTraceState::Legacy;
    };

    // Read-only network snapshot for the Fiber Map workspace: every store
    // fiber bound to the current volume, plus the scroll umbilicus, in one pass.
    struct FiberMapLink {
        int controlPointIndex = -1;
        uint64_t branchFiberId = 0;
        int branchControlPointIndex = -1;
        // Mirrors FiberBranchRef::pending: the link still awaits reviewer
        // approval, and the map colours it like the annotation views do.
        bool pending = false;
        // Mirrors FiberBranchRef::adjacent: the endpoints are one winding
        // apart (V inside H), which the map's winding solve honours.
        bool adjacent = false;
        // Mirrors FiberBranchRef::autoLink (an unreviewed automatic link).
        bool autoLink = false;
        // The store edge this link is: how a saved solve names it.
        std::string edgeUuid;
    };

    struct FiberMapFiber {
        // Runtime id, valid only for the generation this snapshot was taken in.
        uint64_t id = 0;
        // Stable identity across loads; anything acted on later is resolved
        // from this.
        std::string fileName;
        // The store object's UUID, which is how store-side results (solve
        // runs, approvals) name this fiber. Empty for a fiber that has never
        // been stored.
        std::string uuid;
        // The store version this geometry was read at; 0 when unknown.
        std::int64_t version = 0;
        // "<file prefix>-<sequence>", e.g. "kb-604".
        QString label;
        char hvTag = '?';
        std::vector<cv::Vec3d> controlPoints;
        std::vector<cv::Vec3d> linePoints;
        // Per control-point span; size max(0, controlPoints.size() - 1).
        std::vector<bool> tracedSegments;
        // Per control point: carries the kollesis_termination tag. Same size
        // as controlPoints.
        std::vector<bool> kollesisTerminations;
        // Per control point: carries the break tag (dotted rim in the map).
        // Same size as controlPoints.
        std::vector<bool> breaks;
        // Per control-point span: the span descriptor carries the gap span
        // tag (dotted amber run in the map). Size max(0, controlPoints - 1).
        std::vector<bool> gapSegments;
        // Per control-point span: the damaged span tag (alternating amber
        // and red dashes in the map). Same size.
        std::vector<bool> damagedSegments;
        // Branch links resolving to a fiber in the snapshot, pending included.
        std::vector<FiberMapLink> links;
    };

    struct FiberMapSnapshot {
        std::vector<FiberMapFiber> fibers;
        // The volume this snapshot's geometry is in (CState::annotationVolume).
        // Reported rather than left for a holder to re-derive: live volume
        // state could answer differently, which would tag a layout with a
        // volume it was not built in.
        std::string annotationVolume;
        // fiberDataGeneration() when this snapshot was taken; a holder compares
        // it to know whether what it built from this is still current.
        uint64_t generation = 0;
        // Umbilicus control points in that volume, sorted by z;
        // empty when no plausible umbilicus was found.
        std::vector<cv::Vec3f> umbilicusCenters;
        // Physical size of one voxel of that volume, in µm. Unset when nothing
        // can say. There is no default on
        // purpose — a guessed voxel size turns every derived physical figure
        // (cm, reference radii, scroll height) silently wrong, so consumers
        // must handle the unset case and show voxels instead.
        std::optional<double> voxelSizeUm;
        // Scroll z extent in that volume (the current volume's slice count
        // mapped into it); 0 when the volume is unknown.
        int annotationZSlices = 0;
        // The catalog volume the current volume shows and its orientation;
        // nullopt for a volume the catalog does not publish.
        std::optional<vc3d::opendata::CatalogVolumeSense> catalogVolume;
        QString umbilicusMessage;           // why there is no umbilicus; empty on success
        // Ready-to-display description of the frame the scale maps from, for
        // workspace status bars: the stamped volume and its level offset when
        // the ratio is a power of two, the stamped grid size otherwise, or the
        // bare guessed factor. Carries the stamp-mismatch and registered-volume
        // notes when either check fires. Empty when no umbilicus was applied.
        QString umbilicusLabel;
        // The winding direction the store's umbilicus states
        // (meta.winding_handedness); nullopt when it states none. The map's
        // first authority on the winding sense, as it is the solve's.
        std::optional<int> umbilicusHandedness;
        // The umbilicus' store identity: the object and the version read.
        std::string umbilicusUuid;
        std::int64_t umbilicusVersion = 0;
        // Which precondition a holder found missing when there are no fibers:
        // a current volume to lay them out in, and a fiber store to read.
        // Without these the snapshot is empty for a reason that has nothing to
        // do with the annotation, and saying "no fibers" would mislead.
        bool hasAnnotationVolume = false;
        bool hasFiberStore = false;
    };

    // One-line umbilicus availability summary for workspace status bars:
    // "<fileName>" on success (with " (unstamped)" suffix when the file
    // declares no voxelsize_um), empty when no package is loaded, and a
    // shortened form of the resolver's error otherwise.
    struct UmbilicusStatus {
        bool available = false;
        QString text;
    };

    using FiberBranchRef = vc3d::line_annotation::FiberBranchRef;

    using DatasetPicker =
        std::function<std::optional<std::string>(QWidget*, const std::filesystem::path&)>;
    using VolumeSelectorFactory = std::function<QWidget*(QWidget*)>;

    struct ResolvedFiberOptimizationInputs {
        std::shared_ptr<vc::lasagna::LasagnaDataset> normalDataset;
        std::shared_ptr<vc::lasagna::LasagnaNormalSampler> baseNormalSampler;
        std::shared_ptr<vc::lasagna::LasagnaDataset> traceNormalDataset;
        std::shared_ptr<vc::lasagna::LasagnaNormalSampler> traceNormalSampler;
        std::shared_ptr<vc::lasagna::LasagnaDataset> fiberDataset;
        std::shared_ptr<vc::fiber_tracer::FiberPredictionField> predictions;
        std::string normalManifestLocation;
        std::string fiberManifestLocation;
        double traceToBaseScale = 1.0;
    };

    struct HeadlessFiberOptimizationRequest {
        std::vector<cv::Vec3d> controlPointsL0;
        ResolvedFiberOptimizationInputs inputs;
        std::function<bool()> shouldSave;
    };
    using HeadlessFiberCompletion =
        std::function<void(bool, const QString&, uint64_t)>;

    LineAnnotationController(CState* state,
                             ViewerManager* viewerManager,
                             QWidget* parentWidget,
                             QObject* parent = nullptr);
    ~LineAnnotationController() override;

    // Whether a line annotation can start in this viewer, ignoring the object store.
    bool viewerSupportsLaunch(const CChunkedVolumeViewer* viewer) const;
    // viewerSupportsLaunch, with an object store attached.
    bool canLaunchFromViewer(const CChunkedVolumeViewer* viewer) const;
    void launchFromViewerAtPoint(CChunkedVolumeViewer* viewer,
                                 const QPointF& scenePoint,
                                 bool replaceOwningAnnotation = true,
                                 bool modelOnly = false);
    void openFiber(uint64_t fiberId);
    // Opens a fiber imported from an Automated Fiber Volume, fitting the whole
    // line in both strips. A Lasagna dataset is optional. Errors are returned
    // through error instead of dialogs.
    // Immutable, worker-safe reference used by the Line Annotation strips.
    std::function<cv::Vec3f(const cv::Vec3f&)> displayCenterReference();
    LineAnnotationDialog* openCollectionFiber(uint64_t fiberId, QString* error = nullptr);
    // Opens a fiber annotation (with line_points) read-only, without adding it
    // to the package: nothing is written, optimized or edited, and the fiber
    // is forgotten when its view closes. key identifies the source fiber
    // (reopening the same key while its view is open reuses that view).

    void openFiberAtControlPoint(uint64_t fiberId, int controlPointIndex);
    void openFiberAtLinePointIndex(uint64_t fiberId, int linePointIndex);

    // The Fiber Map's "Link <A> and <B>" (automatic link), in two calls the
    // workspace makes from one queued callback (see FiberMapWorkspace::
    // startAutoLink).
    struct FiberMapAutoLinkOutcome {
        bool ok = false;
        QString message;
    };
    // Phase B: finalizes, saves and closes every live session of the two
    // fibers (dialogs through the ordinary open preparation, dialog-less
    // panes explicitly, each saved before its pane is erased), then the structural-edit preflight. After it, no
    // session of either fiber exists; the caller re-verifies its map
    // dependencies (a save may have moved the fiber generation) before
    // locating the meeting on the map.
    FiberMapAutoLinkOutcome prepareFiberMapAutoLink(uint64_t fiberIdA, uint64_t fiberIdB);

    struct FiberMapAutoLinkEndpoint {
        uint64_t fiberId = 0;
        // The meeting's position on this fiber's stored line points (the
        // locator's exact inversion of the drawn point).
        double linePosition = 0.0;
    };
    struct FiberMapAutoLinkParams {
        // D3: +-window along each fiber around the meeting (physical).
        double searchWindowUm = 5000.0;
        // D4: an unlinked control within this arclength of the pass is reused.
        double reuseUm = 1000.0;
    };
    // Phase D: the closest 3D pass inside the windows, a control point per
    // fiber (reused or newly placed with a span re-optimization, committed),
    // and the pending automatic link between them in one checked commit. mapFiberDataGeneration is
    // the generation the map was built from; mapStillFresh is the
    // workspace's own dependency check (everything but the fiber
    // generation), consulted after every yield.
    FiberMapAutoLinkOutcome autoLinkFibers(const FiberMapAutoLinkEndpoint& a,
                                           const FiberMapAutoLinkEndpoint& b,
                                           uint64_t mapFiberDataGeneration,
                                           std::function<bool()> mapStillFresh,
                                           const FiberMapAutoLinkParams& params);
    // A store fiber's line points exactly as fiberMapSnapshot draws them
    // (nullopt when it is not on the map): what the locator inverts drawn
    // points against.
    [[nodiscard]] std::optional<std::vector<cv::Vec3d>> fiberMapLinePoints(uint64_t fiberId) const;
    void openFiberSpan(uint64_t fiberId, int firstControlIndex, int secondControlIndex);
    // Opens the fiber in the approval window (docs/fiber_approval_workflow.md)
    // on the scaffold solve `runUuid`, whose normals must have been handed
    // over with setSolverLineNormals. The fiber is never changed there: only
    // normal points and the states of stretches are, stored in the fiber's
    // approval layer. The stretch to start on is a range of stored line
    // points, or of control points when that is -1; all -1 selects the
    // annotated line. `marks`: what the window points at (ApprovalMarks).
    // Returns the window's surface name (approvalWindowClosed names it),
    // empty when nothing was opened.
    struct ApprovalMarks;
    std::string openFiberApproval(uint64_t fiberId, const std::string& runUuid, double lineFrom, double lineTo,
                                  int controlFrom, int controlTo, ApprovalMarks marks);
    struct ApprovalCycleStretch;
    // Opens a cycle of the solve `runUuid` for approval in one approval
    // window: its strips run along the stretches in the order given, one
    // fiber after the other with a blank gap between two, and the cycle's
    // relations are marked. Every fiber needs its solve normals handed over,
    // as for openFiberApproval; every change is stored in the layer of the
    // fiber it is made on.
    void openCycleApproval(const std::string& runUuid, const std::vector<ApprovalCycleStretch>& stretches);
    // Whether the fiber has a current approval layer (stretch states or
    // normal points) that editing it would invalidate.
    bool fiberHasApproval(const std::string& fiberUuid) const;
    // The approval window's edits by fiber (its most recent approval window),
    // as the window's own gestures make them; true when the layer was stored.
    // A normal point without a normal holds what is shown there; `remove`
    // deletes the normal point nearest the position.
    bool setFiberApprovalNormalPoint(uint64_t fiberId, double linePosition, std::optional<cv::Vec3d> normal,
                                     bool remove = false);
    // aspect: 0 geometry, 1 normals; state: 0 undefined, 1 approved, 2 broken.
    bool setFiberApprovalState(uint64_t fiberId, double from, double to, int aspect, int state);
    // The normals a scaffold solve used along a fiber, in the active volume:
    // one per point of the line the solve read, pointing away from the scroll
    // centre. While set, every session of that fiber takes them as its
    // baseline normals instead of the sampled sheet normals - the views, and
    // the interpolation of manual normals on top of them (displayFieldForSession).
    // Null clears them.
    struct SolverLineNormals {
        std::vector<cv::Vec3f> points, normals;
    };
    void setSolverLineNormals(uint64_t fiberId, std::shared_ptr<const SolverLineNormals> normals);
    // The stretches the fiber map's approval list holds for a fiber, as ranges
    // of its stored line points: what "Open this stretch" in the
    // approval window chooses from.
    using ApprovalStretchProvider = std::function<std::vector<std::pair<double, double>>(uint64_t fiberId)>;
    void setApprovalStretchProvider(ApprovalStretchProvider provider);
    // The crossings of a fiber with other fibers in the selected solve, for
    // the approval window's neighbour dropdowns, and the store write of one's
    // state (0 undefined, 1 direct neighbour, 2 distant); the write returns
    // an empty text when the store took it.
    struct ApprovalCrossing {
        // The crossing's identity (ScaffoldEvent::crossing); empty for a
        // marked relation that is a map link.
        std::string crossing;
        double linePosition = 0;  // on the fiber's stored line points
        double arc = 0, otherArc = 0;
        std::string otherUuid;
        QString otherLabel;
        int estimateHalves = 0;  // 1: 0.5 windings, 3: 1.5, ...; 0: not measured
        bool signKnown = false;
        int state = 0;
        // The crossing's winding cost in the solve, and its separation as
        // solved and as measured (ApprovalDisplay::Crossing).
        double windingCost = 0;
        double solvedDistance = std::numeric_limits<double>::quiet_NaN();
        double measuredDistance = std::numeric_limits<double>::quiet_NaN();
        // Where the other fiber crosses (volume); NaN when it cannot be read.
        cv::Vec3f otherPoint{std::numeric_limits<float>::quiet_NaN(), 0.f, 0.f};
        // A relation of the cycle the window was opened for.
        bool cycle = false;
        // A relation of that cycle that is no crossing of the solve (a map
        // link): it is shown, named by `kind`, and has no state to set.
        bool marker = false;
        QString kind;
    };
    // What an approval window is opened to point at.
    struct ApprovalMarks {
        // Relations on the fiber marked like a cycle's: the cycle's own, or
        // the violations iterative annotation points at.
        std::vector<ApprovalCrossing> relations;
        // A line of costs shown in the window (iterative annotation: the
        // solve's and the stretch's); empty for none.
        QString costs;
        // The state dropdowns to set, framed like the marked relations while
        // the selection is not approved in that aspect.
        bool geometry = false, normals = false;
        // A step of iterative annotation: the window offers to stop it.
        bool iterative = false;
    };
    // One stretch of a cycle opened for approval: a range of the fiber's
    // stored line points, its length, and the cycle's relations that end on
    // this fiber (arc, other fiber and other arc as the solve states them,
    // placed like the crossings are).
    struct ApprovalCycleStretch {
        uint64_t fiberId = 0;
        double lineFrom = 0, lineTo = 0;
        double lengthVx = 0;
        QString label;  // the fiber's name, for the stretch's heading
        std::vector<ApprovalCrossing> relations;
    };
    using ApprovalCrossingProvider = std::function<std::vector<ApprovalCrossing>(uint64_t fiberId)>;
    using ApprovalCrossingWriter = std::function<QString(uint64_t fiberId, const ApprovalCrossing&, int state)>;
    void setApprovalCrossingAccess(ApprovalCrossingProvider provider, ApprovalCrossingWriter writer);
    // The stored fiber's control points as (index, stable id); empty when
    // the fiber is not stored.
    struct StoredControlSummary { size_t index = 0; int64_t storeId = -1; };
    [[nodiscard]] std::vector<StoredControlSummary> storedControlSummaries(uint64_t fiberId) const;
    // The stored fiber's line index nearest an arc position on its annotated
    // line (first to last control point; a tail is never named), the measure
    // every scaffold anchor arc is stated in. `frameLength` is the fiber's
    // annotated length in the frame the arc is stated in, when that is not the
    // open volume's (a solve's frame): the arc is scaled by the ratio. Nullopt
    // when the fiber or its line is missing, or the arc lies past the last
    // control point - never clamped onto one.
    [[nodiscard]] std::optional<int> storedLineIndexAtArc(uint64_t fiberId, double arc, double frameLength = 0.0) const;
    // The same as an exact position: the line point index before the arc and
    // the fraction of the way to the next one.
    [[nodiscard]] std::optional<double> storedLinePositionAtArc(uint64_t fiberId, double arc,
                                                                double frameLength = 0.0) const;
    // A stored fiber's annotated line with its arc lengths, read once: what
    // the lookups above answer from, for a caller with many arcs of a fiber.
    struct StoredLineArcs {
        size_t begin = 0;                // line point index of points[0]
        std::vector<cv::Vec3d> points;   // the annotated line
        std::vector<double> walked;      // arc length at each of them
        [[nodiscard]] std::optional<double> position(double arc, double frameLength = 0.0) const;
        [[nodiscard]] std::optional<cv::Vec3f> point(double arc, double frameLength = 0.0) const;
    };
    [[nodiscard]] std::optional<StoredLineArcs> storedLineArcs(uint64_t fiberId) const;
    // The stored line point there (same arguments).
    [[nodiscard]] std::optional<cv::Vec3f> storedLinePointAtArc(uint64_t fiberId, double arc,
                                                               double frameLength = 0.0) const;
    // Stored fibers open read-only unless the user's Open fibers editable
    // setting is on. Enables editing in the most recent pane of this fiber
    // (as its Enable editing button does); false when it cannot.
    bool enableFiberEditing(uint64_t fiberId);
    // Retire the selected object UUIDs and remove their links in one checked action.
    vc3d::line_annotation::FiberDeleteOutcome deleteFibers(std::vector<uint64_t> fiberIds);
    void renameFiberFile(uint64_t fiberId);
    void importFibers();
    void exportFibers();
    void setFiberManualHvTag(uint64_t fiberId, const QString& tag);
    void setFiberTag(uint64_t fiberId, const QString& tag, bool enabled);
    void recalculateFiberHvClassification(uint64_t fiberId);
    void calculateFiberAlignmentMetrics(std::vector<uint64_t> orderedFiberIds);
    void requestFiberAlignmentMetrics(uint64_t fiberId);
    void addFiberToPointCollection(uint64_t fiberId);
    void addFibersToPointCollections(std::vector<uint64_t> fiberIds);
    // False when an edit could not be stored (a failed save, or a save the
    // store has not confirmed with edits waiting behind it): quitting now
    // would lose it.
    [[nodiscard]] bool saveOpenFibers();
    using FiberSaveCompletion = std::function<void(bool, const QString&)>;
    void saveOpenFibersHeadless(FiberSaveCompletion onFinished);
    bool showGeneratedControlPointContextMenu(CChunkedVolumeViewer* viewer,
                                              const QPointF& scenePoint,
                                              const QPoint& globalPos);
    // The fiber's current store revision, read in full: spans, links and the
    // metrics cached for it. nullopt when it is not an active store fiber.
    [[nodiscard]] std::optional<FiberSummary> fiberSummary(uint64_t fiberId) const;
    // Every given fiber (nullopt: every active store fiber) from one snapshot.
    [[nodiscard]] std::vector<FiberSummary> fiberSummaries(
        const std::optional<std::vector<std::string>>& uuids) const;
    // Runtime handle of a store object UUID, assigned on first use per attachment.
    uint64_t fiberIdForUuid(const std::string& uuid) const;
    [[nodiscard]] std::string fiberUuidForId(uint64_t id) const;
    // The current head of an active fiber, read from the store.
    std::optional<vc::objects::PinnedObject> fiberPin(uint64_t id) const;
    // Fibers bound to the open volume (by scale or a registration) are read
    // and edited in its voxels. Optionally prompts to bind an unbound fiber.
    bool ensureFiberInVolume(uint64_t id, bool prompt = false);
    [[nodiscard]] bool fiberBoundToVolume(uint64_t fiberId, const std::shared_ptr<Volume>& volume) const;
    [[nodiscard]] FiberMapSnapshot fiberMapSnapshot() const;
    // The same snapshot in three steps, so its store reads run off the GUI
    // thread: begin (GUI: volume, catalog, a seeded read context), decode
    // (any thread: the store decodes, with temporary ids for new fibers),
    // finish (GUI: runtime ids, cache merge, conversion, umbilicus). finish
    // throws when the project or fiber store changed since begin.
    using FiberMapSnapshotDecode = ::FiberMapSnapshotDecodeState;
    [[nodiscard]] std::shared_ptr<FiberMapSnapshotDecode> beginFiberMapSnapshot() const;
    // Watch the decode: the read reports the fibers it has decoded and stops
    // at the next one when the monitor was cancelled.
    static void watchFiberMapSnapshot(FiberMapSnapshotDecode&,
                                      std::shared_ptr<vc::fiber_graph::ScaffoldRunMonitor>);
    static void decodeFiberMapSnapshot(FiberMapSnapshotDecode& decode);
    [[nodiscard]] FiberMapSnapshot finishFiberMapSnapshot(FiberMapSnapshotDecode& decode) const;
    // The current volume's stored umbilicus for a status line only; nothing is
    // cached, so call it on user-visible state changes rather than per frame.
    [[nodiscard]] UmbilicusStatus umbilicusStatus() const;
    // The frame line points and control points are expressed in: the current
    // volume's grid carried to the resolution the fibers were annotated at.
    // Default-constructed (no voxel size, zero extent) when no volume is loaded.
    // Holders of derived geometry compare it to know whether what they built is
    // still in a frame that means anything.
    // Complete selected identity, with unavailable status kept separately.
    [[nodiscard]] vc3d::fiber_map::UmbilicusDependency umbilicusDependency() const;
    // The catalog volume the current volume shows and its orientation
    // (catalogVolumeSense); cheap enough for dependency checks.
    [[nodiscard]] std::optional<vc3d::opendata::CatalogVolumeSense> fiberMapCatalogVolume() const;
    // Bumped on every store commit (local or external) and attachment change.
    // Holders of derived data compare it to decide whether what they built is
    // still current; runtime fiber ids are only meaningful within one
    // attachment. Deliberately an over-approximation: commits that a given
    // holder's snapshot never reads still bump, because a needless rebuild
    // prompt is bounded while a missed one shows a wrong picture.
    [[nodiscard]] uint64_t fiberDataGeneration() const { return _fiberDataGeneration; }
    // Bumped when the project is replaced. A counter rather than a signal so that
    // a derived view which may never be opened costs nothing to keep informed:
    // bumping is an integer store, and the holder decides when to look. Kept apart
    // from umbilicusGeneration() because they mean different things to a holder —
    // a new project invalidates its data outright, while a new umbilicus only
    // moves where that data lands.
    [[nodiscard]] uint64_t packageGeneration() const { return _packageGeneration; }
    // Resolve an exact source file, including an independently editable copy.
    [[nodiscard]] uint64_t fiberIdForFilePath(const std::filesystem::path& path) const;

    // The fiber a line annotation dialog is editing, or 0 when the dialog is
    // not one of this controller's panes or its fiber has no store object yet
    // (a new, unsaved fiber).
    [[nodiscard]] uint64_t fiberIdForDialog(const LineAnnotationDialog* dialog) const;
    // Whether the fiber with this runtime id is an active store fiber under this
    // file name (a caller that captured both before a yield checks they still agree).
    [[nodiscard]] bool storedFiberHasFileName(uint64_t fiberId, const std::string& fileName) const;
    // Display name as shown in the fiber panel (file stem, "unnamed" fallback).
    [[nodiscard]] QString fiberDisplayName(uint64_t fiberId) const;
    // File stem of a fiber by id (live session first, then stored), or
    // "unsaved fiber"; resolved at menu time so renames show immediately.
    [[nodiscard]] QString fiberDisplayNameForId(uint64_t fiberId) const;
    // 'reviewed' first, then every tag on an active store fiber.
    [[nodiscard]] std::vector<std::string> knownFiberTags() const;

    // Dialog-free operation entry points. Distinct names avoid ambiguity where
    // their interactive counterparts are used in connect().

    // Writes a vc3d_fiber_collection bundle without opening a dialog.
    bool exportFibersToPath(const std::filesystem::path& path,
                            QString* errorMessage = nullptr, int* exportedCount = nullptr);
    // Publish every session's pending autosave now. stillValid (optional):
    // checked after each flushed save (a yield); false stops the flush.
    void flushAllPendingSessionAutoSaves(const std::function<bool()>& stillValid = {});
    // A fiber merge, split or link is running; imports and other structural edits wait.
    [[nodiscard]] bool structuralEditInProgress() const { return _structuralEditInProgress; }
    // Imports a fiber JSON, bundle, or directory without opening a dialog.
    bool importFibersFromPath(const std::filesystem::path& path,
                              QString* errorMessage = nullptr,
                              int* importedCount = nullptr, int* skippedCount = nullptr);
    // Most recently opened live line-annotation workspace, or nullptr.
    [[nodiscard]] LineAnnotationDialog* mostRecentLineAnnotationDialog() const;
    // Short-lived presentation guard for direct operations. Sessions created
    // while it is set retain the same error policy.
    void setErrorDialogsSuppressed(bool suppressed);
    [[nodiscard]] bool errorDialogsSuppressed() const;
    [[nodiscard]] QString takeLastSuppressedError();

    void setVolumeSelectorFactory(VolumeSelectorFactory factory);
    void setSurfacePanel(SurfacePanelController* panel);

    // Temporary native transport artifact from a pinned committed revision.
    [[nodiscard]] std::map<std::string, std::filesystem::path> fiberTransportPaths(const std::vector<uint64_t>& fiberIds) const;

    [[nodiscard]] std::optional<ResolvedFiberOptimizationInputs>
        resolveFiberOptimizationInputs(
            const std::string& fallbackNormalLocation,
            const std::string& fallbackFiberLocation,
            QString* errorMessage = nullptr) const;
    // The same in two steps, for callers that must not block the GUI: what
    // the project says to open is captured on the GUI thread (cheap), and the
    // datasets - possibly remote manifests - are opened on any thread.
    struct FiberOptimizationInputSources {
        bool loaded = false;
        std::filesystem::path projectDirectory;
        std::string fiberDataset, lasagnaDataset, normalSource;
        std::optional<std::array<std::size_t, 3>> annotationShapeZYX;
    };
    [[nodiscard]] FiberOptimizationInputSources fiberOptimizationInputSources() const;
    [[nodiscard]] static std::optional<ResolvedFiberOptimizationInputs>
        resolveFiberOptimizationInputs(
            const FiberOptimizationInputSources& sources,
            const std::string& fallbackNormalLocation,
            const std::string& fallbackFiberLocation,
            QString* errorMessage = nullptr);
    void optimizeAndSaveFiberHeadless(HeadlessFiberOptimizationRequest request,
                                      HeadlessFiberCompletion completion);

    // Bumped whenever the project's umbilicus attachment changes. Cheap to
    // read, so holders of geometry placed relative to the umbilicus can compare
    // it lazily instead of being signalled.
    [[nodiscard]] uint64_t umbilicusGeneration() const
    {
        return _umbilicusGeneration;
    }

    // Ends every session — saving through the normal close path — while the
    // current package is still the one the work belongs to. The project-open
    // flows call this before replacing the package, and must not replace it
    // when this returns false: an optimization is running, or a finalization
    // failed, and the workspace is left intact for the user to resolve.
    // After the project's datasets change outside the annotation menus (an
    // attachment): invalidates open sessions when the fiber dataset or the
    // normal source in effect changed, as a menu selection would. While a
    // solve runs this waits until none does, as the menus refuse changes then.
    void syncAnnotationInputsWithProject();
    [[nodiscard]] bool prepareForPackageSwitch();

signals:
    // The approval layer of a fiber changed while its approval window was
    // open; emitted once, when that window closes.
    void fiberApprovalChanged(QString fiberUuid);
    // An approval window closed; fiberApprovalChanged follows when it changed
    // an approval layer.
    void approvalWindowClosed(QString surfaceName);
    // The window's "Stop iterative" was pressed; it closes right after.
    void iterativeAnnotationStopRequested(QString surfaceName);
    void volumeOverlayToggleRequested();
    void lineAnnotationWorkspaceRequested(LineAnnotationDialog* dialog, const QString& title);
    // Store fibers changed: a commit, an external change or a new attachment.
    void fibersChanged();
    void fiberAlignmentMetricsUpdated(
        uint64_t fiberId,
        LineAnnotationController::FiberSummary::AlignmentMetrics alignment,
        std::vector<LineAnnotationController::FiberSummary::AlignmentMetrics> spanAlignments);
    void fiberRetired(const QString& objectUuid);

private slots:
    void onSurfaceChanged(std::string name, std::shared_ptr<Surface> surf, bool isEditUpdate = false);
    void onVolumePackageChanged(std::shared_ptr<VolumePkg> pkg);

private:
    enum class SourceKind {
        Plane,
        Segmentation,
    };

    enum class SessionOptimizationState {
        Unoptimized,
        Incremental,
        Optimized,
    };

    enum class SeedOrigin {
        NewPlacement,
        StoredFiber,
    };

    // Intentionally opaque outside LineAnnotationController.cpp. Keeping session
    // state private prevents external code from mutating controlPoints/branches
    // without the branch metadata synchronization hook.
    struct LineAnnotationSession;
    struct ApprovalOpen {
        std::string runUuid;
        // The stretch as positions on the stored line points (a point index
        // and a fraction: a stretch's ends are not rounded to line points).
        double lineFrom = -1, lineTo = -1;
        int controlFrom = -1, controlTo = -1;
        // A stretch of a cycle (openCycleApproval): the session is prepared
        // and handed back here instead of getting a window of its own.
        std::shared_ptr<LineAnnotationSession>* prepared = nullptr;
        ApprovalMarks marks;
        // Receives the window's surface name when it opened.
        std::string* launched = nullptr;
    };
    struct FiberMetricsTaskResult;
    struct ControlSpanRecord {
        int spanIndex = 0;
        int firstControlIndex = 0;
        int secondControlIndex = 0;
        size_t firstLineIndex = 0;
        size_t lastLineIndex = 0;
        double lengthVx = 0.0;
        int linePointCount = 0;
    };
    struct CachedFiberAlignmentMetrics {
        FiberSummary::AlignmentMetrics fiber;
        std::vector<FiberSummary::AlignmentMetrics> spans;
    };
    using StoredFiber = vc3d::line_annotation::StoredFiber;
    using StoredFiberPtr = std::shared_ptr<const StoredFiber>;
    // What a summary needs from a fiber's line, valid for one geometry
    // revision read in one frame: summaries keep it instead of the points.
    struct FiberLineDigest {
        std::optional<std::string> geometryRevision;
        std::optional<vc3d::line_annotation::FiberVolumeFrame> frame;
        int linePointCount = 0;
        double lineLengthVx = 0.0;
        std::vector<ControlSpanRecord> spans;
    };

    struct StoredFiberSessionSnapshot {
        StoredFiber fiber;
        std::vector<int> storedIndexForSessionIndex;
    };

    // What one commit of this controller did to the fiber links, and what the
    // open panes held when it was prepared: what brings each pane to the
    // commit (reconcileSessionLinks). Made by prepareFiberCommit, filled by
    // buildFiberCommitOperations, shared by the job and its snapshots.
    struct FiberCommitLinks {
        // A link between the control with store id aControl of fiber a and
        // the one with bControl of fiber b, and its kind and review state.
        struct State {
            int64_t aControl = -1, bControl = -1;
            bool pending = false, adjacent = false, autoLink = false;
        };
        // One link the commit wrote or removed.
        struct Change {
            std::string aUuid, bUuid;
            // As stored just before the commit, with where each end was (in
            // the frame its fiber's controls are in); none for a new link.
            std::optional<State> before;
            cv::Vec3d aBefore{0.0, 0.0, 0.0}, bBefore{0.0, 0.0, 0.0};
            // Written from a ref held without its edge id: the stored link
            // may be one the loader did not show (no longer applicable), so a
            // pane without it either was never shown it or has unlinked it;
            // such a pane is not brought to the commit.
            bool unseen = false;
            // As committed; none when the commit removed the link.
            std::optional<State> after;
            // The commit put that end on another control, or at another
            // position (the direction, derived from the line, is not compared).
            bool aMoved = false, bMoved = false;
            // An approved link an end of which moved is committed pending.
            bool demoted = false;
        };
        std::map<std::string, Change> changes; // by canonical edge uuid
        // A pane's link when the commit was prepared, its own control by
        // identity and store id (indices shift with the pane's later edits).
        struct PaneLink {
            std::string edgeUuid;
            uint64_t ownIdentity = 0;
            int64_t ownStoreId = -1;
            uint64_t linkedFiberId = 0;
            cv::Vec3d linkedPosition{0.0, 0.0, 0.0};
            bool adjacent = false;
        };
        std::vector<std::pair<std::weak_ptr<LineAnnotationSession>, std::vector<PaneLink>>> panes;
        // A saved or linked fiber has two controls at one position: a pane's
        // refs name linked controls by position, so no other pane is brought
        // to this commit.
        bool coincidentControls = false;
    };

    struct FiberSaveSnapshot {
        StoredFiber fiber;
        // The commit this snapshot was saved by (prepareFiberCommit).
        std::shared_ptr<const FiberCommitLinks> commit;
    };

    // A link of one fiber as a commit left it: the ref (linked end, kind,
    // review state and edge id as committed) and the fiber's own control by
    // store id (and by session identity when it was snapshot from a session).
    struct CommittedLink {
        FiberBranchRef ref;
        int64_t ownStoreId = -1;
        uint64_t ownIdentity = 0;
    };
    // Whose links a commit is applied to (applyCommitToLinks).
    enum class LinkHolder {
        Source,           // the pane the saved snapshot was taken from
        Other,            // any other pane, and its restorable copies
        SourceRestorable, // a restorable copy of the source pane
    };

    using BranchLinkValidationIssue = vc3d::line_annotation::BranchLinkValidationIssue;

    struct BranchMetadataSyncResult {
        std::vector<uint64_t> affectedFiberIds;
    };

    using SideStripMarker =
        vc3d::line_annotation::GeneratedOverlay::FiberIntersectionMarker;
    using SideStripProgressCallback =
        std::function<void(const std::string& stage, size_t completed, size_t total)>;
    using SideStripPartialResultCallback =
        std::function<void(std::vector<SideStripMarker> markers)>;
    using SideStripCancelCallback = std::function<bool()>;

    struct FiberReadContext;
    // Runtime fiber ids for decodes made on a worker: known uuids keep their
    // ids; new ones get temporary ids there and runtime ids only on the GUI
    // (assignWorkerFiberIds), in the decoder's allocation order.
    struct WorkerFiberIds {
        std::unordered_map<std::string, uint64_t> ids;
        std::vector<std::string> newUuids;
        std::unordered_map<uint64_t, uint64_t> runtimeIds;
        uint64_t nextTemporary = UINT64_MAX;
    };
    // GUI: complete decodes with their dependency records and the cache
    // position (when the context reads the cached volume), plus known ids.
    void seedWorkerFiberRead(FiberReadContext& read, WorkerFiberIds& ids) const;
    // Worker: decodes allocate temporary ids for uuids without one.
    static void useWorkerFiberIds(FiberReadContext& read, WorkerFiberIds& ids);
    // GUI: runtime ids for every uuid the worker saw.
    void assignWorkerFiberIds(WorkerFiberIds& ids) const;
    // A worker decode with its fiber id and branch endpoint ids made runtime.
    static StoredFiberPtr withRuntimeFiberIds(const StoredFiberPtr& decoded, const WorkerFiberIds& ids);
    // The worker context's cached decodes with runtime ids (once, after
    // assignWorkerFiberIds).
    static void remapWorkerFiberCache(FiberReadContext& read, const WorkerFiberIds& ids);
    // GUI: merge the (remapped) entries the worker decoded or confirmed back
    // into the decode cache (pairs, older position), as side-strip queries
    // always have.
    void mergeWorkerFiberRead(FiberReadContext& read) const;
    struct SideStripLoadContext;
    struct SideStripIntersectionRequest {
        std::shared_ptr<SideStripLoadContext> load;
        size_t unboundFibers = 0;
        bool suppressErrorDialogs = false;
        uint64_t token = 0;
        uint64_t cacheKey = 0;
        // Cheap pre-snapshot staleness proxy (see sideStripQueryFingerprint);
        // the hash-based cacheKey stays the precise layer underneath it.
        QString fingerprint;
        std::string surfaceName;
        uint64_t sourceFiberId = 0;
        std::vector<uint64_t> excludedFiberIds;
        cv::Mat_<cv::Vec3f> stripPoints;
        std::vector<SideStripFiberSnapshot> fibers;
        std::vector<vc::fiber_tracer::FiberSideStripLineQuery> branchLinks;
        std::set<uint64_t> sameHvBranchIds;
    };

    struct SideStripIntersectionTaskResult {
        std::shared_ptr<SideStripLoadContext> load;
        size_t unboundFibers = 0;
        bool ok = false;
        bool suppressErrorDialogs = false;
        uint64_t token = 0;
        uint64_t cacheKey = 0;
        QString fingerprint;
        std::string surfaceName;
        std::vector<vc3d::line_annotation::GeneratedOverlay::FiberIntersectionMarker> markers;
        std::string error;
        // The run painted partial (branch-link) markers before it finished;
        // a FAILED run with this set corrupted the display, so the finish
        // restores the surface's last known good set. Without it a failure
        // keeps whatever was displayed (by-definition-fresher than any cache
        // entry for a different fingerprint).
        bool publishedPartial = false;
    };

    struct PaneRecord {
        int id = 0;
        SourceKind sourceKind = SourceKind::Plane;
        std::string surfaceName;
        QPointer<LineAnnotationDialog> dialog;
        std::shared_ptr<LineAnnotationSession> session;
    };

    VolumeSelectorFactory _volumeSelectorFactory;

    std::string nextSurfaceName();
    // backgroundSave: the close save may run off the GUI thread (a window
    // the user closed); callers that continue with the result leave it off.
    void cleanupSurfaceName(const std::string& surfaceName, bool backgroundSave = false);
    // Panes whose window closed during a publication: cleaned up behind it.
    std::vector<std::string> _closingSurfaces;
    void finishDeferredClose(const std::string& surfaceName);
    // Before an open: closed windows' pending saves are made and awaited.
    // False when a closed pane could not be stored yet (the store does not
    // confirm the save it waits behind).
    bool settleClosedPanes();
    // A pane whose window was destroyed: cleaned up without blocking.
    void closeWindowlessPane(const std::string& surfaceName);
    // stillValid (optional): forwarded to each session's finalization and
    // checked after each save (both can yield); false makes it return false.
    // only (optional): finalizes, saves and closes just the dialogs whose
    // session satisfies it (the auto-link: the fibers being linked), leaving
    // every other dialog open and unsaved; unset walks every dialog, as
    // opening another fiber does.
    bool prepareForUserFacingLineAnnotationOpen(
        const std::function<bool()>& stillValid = {},
        const std::function<bool(const LineAnnotationSession&)>& only = {});
    // Wires a pane's editing, linking and optimization requests; read-only
    // panes get them when editing is enabled.
    void connectSessionEditing(LineAnnotationDialog* dialog, const std::string& surfaceName);
    bool enableSessionEditing(const std::string& surfaceName);
    bool launchSession(SourceKind sourceKind,
                       const std::string& surfaceName,
                       std::shared_ptr<Surface> sourceSurface,
                       const CChunkedVolumeViewer::CameraState& camera,
                       cv::Vec3d sourceSliceNormal,
                       std::shared_ptr<LineAnnotationSession> session,
                       bool deferShowUntilGenerated = false);
    void openFiberWithControlPoint(uint64_t fiberId,
                                   std::optional<int> controlPointIndex,
                                   std::optional<int> linePointIndex = std::nullopt,
                                   std::optional<std::pair<int, int>> spanControlIndices = std::nullopt,
                                   bool collectionInspection = false,
                                   const ApprovalOpen* approval = nullptr);
    // Approval window internals (LineAnnotationController.cpp, "Approval window").
    bool loadApprovalLayer(LineAnnotationSession& session, const ApprovalOpen& open, QString* error);
    void connectApprovalEditing(LineAnnotationDialog* dialog, const std::string& surfaceName);
    void approvalPlaceNormalPoint(const std::string& surfaceName, double linePosition,
                                  std::optional<cv::Vec3d> normal);
    void approvalDeleteNormalPoint(const std::string& surfaceName, double linePosition);
    void approvalSetSelectionBound(const std::string& surfaceName, int bound, double linePosition);
    void approvalSetState(const std::string& surfaceName, int aspect, int state);
    void approvalSetCrossingState(const std::string& surfaceName, int index, int state);
    bool saveApprovalLayer(LineAnnotationSession& session);
    bool refreshApprovalViews(LineAnnotationSession& session);
    void pushApprovalDisplay(LineAnnotationSession& session);
    // What an approval session shows of its own fiber's layer and crossings.
    [[nodiscard]] vc3d::line_annotation::ApprovalDisplay approvalDisplayOf(LineAnnotationSession& session);
    // The edits behind the window's requests, on the session of the fiber
    // they are about (in a cycle's window: the stretch under the position).
    void approvalPlaceNormalPointOn(const std::shared_ptr<LineAnnotationSession>& session, double linePosition,
                                    std::optional<cv::Vec3d> normal);
    // Sets the state of the session's selected stretch; false with `error`
    // when it was not stored.
    bool approvalApplyState(LineAnnotationSession& session, int aspect, int state, QString& error);
    // A cycle's window (LineAnnotationSession::cycleParts): the stretch
    // holding a position of the joined line, and the views of all of them.
    struct CycleTarget {
        std::shared_ptr<LineAnnotationSession> session;
        double linePosition = 0;
    };
    [[nodiscard]] std::optional<CycleTarget> cycleTargetAt(const LineAnnotationSession& window,
                                                           double joinedPosition) const;
    bool materializeCycleViews(LineAnnotationSession& window, const std::function<bool()>& stillValid,
                               const LineAnnotationSession* changed);
    // seedTags: per-control-point tags the seed keeps (a reopened
    // single-point fiber's stored tags); empty for a new placement.
    void handleLineSeed(const std::string& surfaceName,
                        cv::Vec3f volumePoint,
                        InitialDirectionMode directionMode,
                        SeedOrigin seedOrigin = SeedOrigin::NewPlacement,
                        std::vector<std::string> seedTags = {});
    // lineAnchor: linePosition's 3D point on the line the caller measured it
    // on (see LineAnnotationDialog::generatedControlPointRequested). Absent,
    // the position is used as given.
    void handleGeneratedControlPoint(const std::string& surfaceName,
                                     cv::Vec3f volumePoint,
                                     double linePosition,
                                     std::optional<cv::Vec3f> lineAnchor = std::nullopt,
                                     std::optional<cv::Vec3d> displayNormal = std::nullopt,
                                     std::optional<cv::Vec3d> direction = std::nullopt);
    // A normal set in the cross view is checked until it is seen in the
    // rebuilt views: stored on its control point as a manual normal, and
    // shown there. Anything else is reported, never dropped in silence.
    void armNormalCheck(const std::string& surfaceName, const cv::Vec3d& point, const cv::Vec3d& normal,
                        std::optional<size_t> placedIndex);
    void verifyNormalCheck(const std::string& surfaceName, bool viewsRebuilt);
    void handleGeneratedControlPointDelete(const std::string& surfaceName,
                                           double linePosition,
                                           cv::Vec3f volumePoint);
    // "New line annotation - linked to candidate": a new fiber seeded at
    // volumePoint whose seed control point is pending-linked to the designated
    // link candidate; the new fiber is then opened (deferred out of the menu
    // callback frame).
    void handleGeneratedNewLineAnnotationLinkedToCandidate(const std::string& surfaceName,
                                                           cv::Vec3f volumePoint,
                                                           cv::Vec3f requestedLinkDirection);
    // The candidate ("parent") side of a new linked seed fiber: either the
    // live session(s) of that fiber or its stored record. addRef/rollback
    // mutate the parent's branch list(s); storedFiber snapshots it for the
    // pair save after the ref was added.
    struct LinkedSeedParent {
        uint64_t fiberId = 0;
        int controlPointIndex = -1;
        // The seed's link to the parent is an adjacent-winding link.
        bool adjacent = false;
        cv::Vec3d point{0.0, 0.0, 0.0};
        std::vector<cv::Vec3d> linePoints;
        std::function<void(const FiberBranchRef&)> addRef;
        std::function<void(const FiberBranchRef&)> rollback;
        std::function<StoredFiber()> storedFiber;
    };
    // Creates and schedules the save of the one-control linked fiber; returns
    // its id, or nullopt after showing the error (parent ref rolled back).
    std::optional<uint64_t> createLinkedSeedFiber(const LinkedSeedParent& parent,
                                                  const cv::Vec3d& seedPoint,
                                                  const cv::Vec3d& requestedLinkDirection,
                                                  const LineAnnotationSession& templateSession);
    // Debouncing entry point (signal-connected): one placement triggers
    // several overlay rebuilds, each re-requesting intersections; they
    // coalesce into one dispatch per quiet window so the all-fiber snapshot
    // is paid once, not per trigger.
    void handleGeneratedSideStripIntersectionQuery(const std::string& surfaceName);
    void dispatchSideStripIntersectionQuery(const std::string& surfaceName);
    // Invalidate every side-strip query stamped so far (see the token-domain
    // comment at the member declarations).
    void invalidateSideStripQueries();
    // Recompute the latest scheduling intent after erasing pending work: a
    // stale latest token defeats the running-query dedupe and re-queues
    // identical work.
    void refreshLatestSideStripIntersectionToken();
    // Cheap staleness proxy over everything the side-strip query reads (strip
    // surface identity, fiber data generation, each pane session's line
    // identity/epoch and branch count), computable without the all-fiber deep
    // copy the precise hash needs. A false match only leaves cosmetic stale
    // markers until the next trigger; a mismatch falls through to the hash.
    [[nodiscard]] QString sideStripQueryFingerprint(
        const std::string& surfaceName,
        const cv::Mat_<cv::Vec3f>* stripPoints) const;
    void handleGeneratedSegmentInterpolationGoal(const std::string& surfaceName,
                                                 size_t firstControlPointIndex,
                                                 size_t secondControlPointIndex,
                                                 const std::string& goal);
    void handleGeneratedControlPointSetKollesisTermination(const std::string& surfaceName,
                                                           size_t controlPointIndex,
                                                           bool enabled);
    void handleGeneratedControlPointSetBreak(const std::string& surfaceName,
                                             size_t controlPointIndex,
                                             bool enabled);
    // Shared body of every per-control edit that is fiber content but not
    // geometry (point tags, span tags): guards, `edit` on the named control,
    // the gap span sync, the stored fiber mirror + save (the whole control
    // list is restored from a pre-edit snapshot if the save cannot be
    // scheduled, since the sync may have touched neighbouring spans), the
    // same edit on the matching control of every other pane showing this
    // fiber (and their rollback snapshots), and the overlay refreshes.
    // Returns false when nothing changed or the edit was refused.
    // changedGoalOwners (optional out): the owners whose span GOAL the gap
    // policy changed with the tag (saved in the same file write, mirrored
    // into the peers); the caller re-solves those spans (finishBreakEdit). A
    // gap that formed on a span already cspline changes no goal.
    using ControlPointEdit = std::function<bool(vc3d::line_annotation::LineControlPoint&)>;
    bool applyControlPointEditAndPersist(const std::string& surfaceName,
                                         size_t controlPointIndex,
                                         const QString& pendingSolveMessage,
                                         const ControlPointEdit& edit,
                                         std::vector<size_t>* changedGoalOwners = nullptr);
    // Edits of one action applied to the session and not stored yet: the
    // action's last edit stores them all in one save.
    struct HeldControlEdits {
        std::string surfaceName;
        std::vector<vc3d::line_annotation::LineControlPoint> controlsBefore;
        std::vector<std::pair<cv::Vec3d, ControlPointEdit>> edits;
    };
    std::optional<HeldControlEdits> _heldControlEdits;
    bool _holdControlEditSave = false;
    bool _heldControlEditsReverted = false;
    bool _gapEditActive = false;
    // Stores held edits no later edit stored; false if they were taken back.
    bool flushHeldControlEdits(const std::string& surfaceName);
    // A stored edit shown: mirrored to the fiber's other panes, overlays.
    void showPersistedControlPointEdit(PaneRecord& editedPane, const cv::Vec3d& editedPoint,
                                       const ControlPointEdit& edit);
    // Whether adding `tag` to the control (or the matching control of any
    // other pane showing this fiber, or of their rollback snapshots) would
    // combine the kollesis and break tags.
    [[nodiscard]] bool controlPointTagConflictsAcrossPanes(const LineAnnotationSession& session,
                                                           size_t controlPointIndex,
                                                           const char* tag) const;
    // The point-tag toggle over applyControlPointEditAndPersist, with the
    // kollesis/break exclusion preflight across panes.
    bool setControlPointTagAndPersist(const std::string& surfaceName,
                                      size_t controlPointIndex,
                                      const char* tag,
                                      bool enabled,
                                      const QString& pendingSolveMessage,
                                      std::vector<size_t>* changedGoalOwners = nullptr);
    // Re-solves the spans owned by `owners` whose goals a committed tag edit
    // changed (gap formed -> cspline, dissolved -> global): the goals are
    // already saved and mirrored, so nothing is rolled back but geometry.
    // Marks the session Unoptimized first (a refused dataset leaves the
    // goals in place for the save/close finalization). Returns whether a
    // solve started.
    bool startCommittedGoalSolve(LineAnnotationSession& session,
                                 const std::vector<size_t>& owners);
    // Shared launch of a goal re-solve: geometry snapshot, dirty ranks (or
    // the whole line when the interior is not certified), rollback when the
    // solve cannot start. The controls snapshot must already be armed.
    // interiorOptimized: computed by the caller BEFORE it marks the session
    // Unoptimized (an optimized interior with nothing pending may be solved
    // span by span; anything else solves the whole line).
    // owedOnFailure: the goals are committed (saved), so a solve that cannot
    // start leaves whole-line work queued (a later partial or
    // global-goals-only pass must not certify the untouched span).
    bool launchGoalSolve(LineAnnotationSession& session,
                         const std::vector<size_t>& dirtyRanks,
                         bool interiorOptimized,
                         bool owedOnFailure);
    // The session's open-tail policy (lone end breaks, kollesis ends) or the
    // tail distances changed and no solve covers it yet: mark Unoptimized and,
    // in auto mode, re-trace the tails (a tails-only solve, or a whole-line
    // one when work is already pending); a running solve is superseded and a
    // whole-line pass queued. Shared by the tag handlers' scope guards and
    // the menu rows' Apply (handleTailConfigChanged).
    void refreshTailsAfterTailPolicyChange(LineAnnotationSession& session, bool wholeLine);
    // Scope-guard body of the tag handlers: after the edit (on every exit
    // path, including a refused second end of the span menu), when the
    // policy differs from `before` and no solve was started, refresh.
    void refreshTailsIfPolicyChanged(const std::string& surfaceName,
                                     vc3d::line_annotation::OpenTailPolicy before);
    // Scope-guard body of the break handlers (point menu, span menu): on
    // EVERY exit, also after a refused second end, re-solve the gap spans
    // whose goals the committed tags changed (that solve re-traces the
    // tails), else refresh the tails if the policy changed.
    void finishBreakEdit(const std::string& surfaceName,
                         const std::vector<size_t>& changedGapOwners,
                         vc3d::line_annotation::OpenTailPolicy before);
    // Extrapolation / Break extrapolation Apply: a solver-input change that
    // also invalidates an armed rollback snapshot's geometry.
    void handleTailConfigChanged(const std::string& surfaceName);
    // Rollback snapshot bookkeeping: every site that drops the snapshots on
    // success clears the invalidation flag; every site that RESTORES one
    // consumes it after the restore (Unoptimized instead of the snapshot's
    // state when a mirrored tag edit or a tail-distance change made the
    // snapshot's tails or goals stale).
    void disarmRollbackSnapshots(LineAnnotationSession& session);
    void consumeRollbackInvalidation(LineAnnotationSession& session);
    // The ray length for a pane: the dialog's applied value, else the
    // persisted setting (inspection panes, headless paths).
    [[nodiscard]] int breakExtrapolationDistanceVxForPane(const PaneRecord* pane) const;
    // The span menu captured its two controls before a nested event loop; a
    // solve landing meanwhile can reorder the session. A span action runs
    // only if the two are still neighbours in line-position order.
    [[nodiscard]] bool spanControlsStillAdjacent(const LineAnnotationSession& session,
                                                 size_t firstControlPointIndex,
                                                 size_t secondControlPointIndex) const;
    // A break is refused at or immediately next to a kollesis termination
    // (line-order neighbours).
    [[nodiscard]] bool breakRefusedNearKollesis(const LineAnnotationSession& session,
                                                size_t controlPointIndex) const;
    // Sets the interpolation goal of the spans owned by `owners` and starts
    // the re-solve, with the mode-change rollback of the menu's goal change.
    // Returns false (nothing changed) when every span already has the goal.
    bool applySegmentInterpolationGoals(LineAnnotationSession& session,
                                        const std::vector<size_t>& owners,
                                        vc3d::line_annotation::SegmentInterpolationGoal goal);
    // adjacent: designate the point as an ADJACENT link candidate (see
    // LinkCandidate::adjacent) rather than an ordinary one.
    void handleGeneratedControlPointLinkCandidate(const std::string& surfaceName,
                                                  size_t controlPointIndex,
                                                  cv::Vec3f volumePoint,
                                                  bool adjacent = false);
    void handleGeneratedControlPointLinkWithCandidate(const std::string& surfaceName,
                                                      size_t controlPointIndex,
                                                      cv::Vec3f volumePoint);
    // The link of a session control point to a stored fiber's control point
    // (session index on this side, stored index on the far side), shared by
    // the candidate menu and the automatic link from a fiber-intersection
    // marker: both endpoints committed in one checked action, the session
    // ref removed again on a failure. Returns the error to show, nullopt on
    // success.
    std::optional<QString> linkSessionControlToStoredControl(
        const std::string& surfaceName,
        const std::shared_ptr<LineAnnotationSession>& owned,
        size_t controlPointIndex,
        uint64_t farFiberId,
        int farControlIndex,
        bool adjacent,
        bool autoLink);
    // Concatenates the link candidate's fiber onto the session's fiber
    // end-to-end (both control points must be endpoints) into one brand-new
    // fiber: tags unioned, third-party links remapped, the pair link between
    // the merge endpoints consumed, both originals deleted, the merged line
    // re-optimized and reopened at the join.
    void handleGeneratedControlPointMergeWithCandidate(const std::string& surfaceName,
                                                       size_t controlPointIndex,
                                                       cv::Vec3f volumePoint);
    // Span menu (strips). Removes the span between the two (line-order
    // adjacent) control points: both halves become brand-new fibers (fresh
    // identities, tags/mode/span metadata inherited, branch links remapped
    // onto the halves), the original is deleted and its workspace closed;
    // nothing is reopened. linkHalves additionally records a reciprocal
    // pending branch link between the two new ends ("same winding").
    void handleGeneratedSpanSplit(const std::string& surfaceName,
                                  size_t firstControlPointIndex,
                                  size_t secondControlPointIndex,
                                  bool linkHalves);
    // Span menu: make the span a gap by tagging both ends as breaks (refused
    // at or next to a kollesis termination), or undo that, removing the break
    // only from ends no other gap span depends on.
    void handleGeneratedSpanSetGap(const std::string& surfaceName,
                                   size_t firstControlPointIndex,
                                   size_t secondControlPointIndex,
                                   bool enabled);
    // Span menu: toggle the damaged span tag (never on a gap span).
    void handleGeneratedSpanSetDamaged(const std::string& surfaceName,
                                       size_t firstControlPointIndex,
                                       size_t secondControlPointIndex,
                                       bool enabled);
    void handleGeneratedOpenNearbyAnnotation(uint64_t fiberId, cv::Vec3f volumePoint);
    // "Link <current> and <other>" from a fiber-intersection X inside an open
    // Line Annotation: phase A (validation, capture, the structural guard
    // reserved) in the slot, phases B-D deferred on a clean stack
    // (runDialogAutoLink): the other fiber's sessions retired, the choices
    // over the live session and the stored fiber, the other fiber's control
    // placed on a detached session, this fiber's through the interactive
    // placement tail, the pending automatic link awaited and withdrawn on a
    // failed write. The intersection point is in the viewer's volume grid:
    // converted only after the menu-time identity was verified.
    void handleGeneratedLinkNearbyFiber(const std::string& surfaceName,
                                        uint64_t fiberIdB,
                                        cv::Vec3f viewerPoint,
                                        double anchorLinePosition,
                                        uint64_t anchorLineRevision);
    void handleGeneratedControlPointUnlink(const std::string& surfaceName,
                                           size_t controlPointIndex,
                                           uint64_t branchFiberId,
                                           int branchControlPointIndex);
    void handleGeneratedControlPointSetLinkPending(const std::string& surfaceName,
                                                   size_t controlPointIndex,
                                                   uint64_t branchFiberId,
                                                   int branchControlPointIndex,
                                                   bool pending);
    [[nodiscard]] std::vector<vc3d::line_annotation::GeneratedOverlay::ControlPointMarker>
        controlMarkersForSession(const LineAnnotationSession& session) const;
    [[nodiscard]] vc3d::line_annotation::GeneratedLinkCandidateMenuState
        linkCandidateMenuState(const LineAnnotationSession& session) const;
    [[nodiscard]] vc3d::line_annotation::GeneratedLinkCandidateMenuState
        mergeCandidateMenuState(const LineAnnotationSession& session) const;
    [[nodiscard]] vc3d::line_annotation::GeneratedLinkCandidateMenuState
        newLinkedToCandidateMenuState() const;
    // "<name> / CP <stored index>" of the link candidate for menu labels
    // (name only when the control point cannot be resolved).
    [[nodiscard]] QString linkCandidateMenuName() const;
    struct ResolvedLinkCandidate {
        int storedControlIndex = -1;
        size_t controlCount = 0;
    };
    // Live pane session first, then the stored fiber; nullopt when the
    // candidate control point no longer exists.
    [[nodiscard]] std::optional<ResolvedLinkCandidate> resolvedLinkCandidateControlIndex() const;
    // Decorates published side-strip markers for one pane: link-candidate
    // fiber, pending / same-H/V link state (the session may be null).
    [[nodiscard]] std::vector<vc3d::line_annotation::GeneratedOverlay::FiberIntersectionMarker>
        markLinkCandidateFiberIntersections(
            std::vector<vc3d::line_annotation::GeneratedOverlay::FiberIntersectionMarker> markers,
            const LineAnnotationSession* session) const;
    [[nodiscard]] bool fibersShareHvDirection(uint64_t localFiberId, uint64_t linkedFiberId) const;
    // stillValid (optional): checked right after the helper's own yield (a
    // dataset picker) before anything is attached to the session or the
    // package; false makes the helper return false at once.
    bool ensureDatasetForSession(LineAnnotationSession& session, bool required = true,
                                 const std::function<bool()>& stillValid = {});
    // buildNormalSampler=false resolves the dataset only (session.normalSampler
    // stays empty), for callers that sample on a worker with their own sampler.
    bool resolveDatasetForSession(LineAnnotationSession& session, bool required,
                                  const std::function<bool()>& stillValid,
                                  bool buildNormalSampler = true);
    bool ensureFiberInferenceDatasetForSession(LineAnnotationSession& session,
                                               const std::function<bool()>& stillValid = {});
    // Every backend a fiber-mode solve of the session needs (dataset, and
    // the fiber-follow service or the inference dataset when it traces),
    // resolved up front; stillValid as above, checked after each yielding
    // helper returns as well.
    // solveAsLasagna (optional out): set when a single control without
    // trace inputs is to be solved as Lasagna for this one synchronous solve
    // (the close/save path must not open a dataset picker for one control);
    // without the out-parameter that case is a refusal, as before.
    bool ensureSessionSolveBackends(LineAnnotationSession& session,
                                    const std::function<bool()>& stillValid = {},
                                    bool* solveAsLasagna = nullptr);
    // The synchronous fiber-mode solve as a result only (nothing applied):
    // dirtySegments nullopt = every span (the finalizer's whole-line solve).
    // solveAsLasagna: this one solve runs in Lasagna mode whatever the
    // session's persisted optimization mode (see ensureSessionSolveBackends).
    [[nodiscard]] OptimizationTaskResult runFiberModeSolveSynchronously(
        const LineAnnotationSession& session,
        std::optional<std::vector<size_t>> dirtySegments,
        const std::string& eventName,
        bool solveAsLasagna = false) const;
    // Replaces a pane-less session's synthetic line model by the real one
    // (sampled normals, or the fiber-follow model when model-only).
    bool prepareSessionLineModel(LineAnnotationSession& session,
                                 const std::vector<cv::Vec3d>& linePoints,
                                 const std::function<bool()>& stillValid = {});
    void refreshLineAnnotationDatasetMenus() const;
    void refreshLineAnnotationDatasetMenu(LineAnnotationDialog* dialog) const;
    void handleLasagnaDatasetSelectionChanged(const std::string& location);
    void handleFiberInferenceDatasetSelectionChanged(const std::string& location);
    void handleNormalSourceSelectionChanged(const std::string& source);
    bool canChangeAnnotationInputs();
    void invalidateAnnotationInputs(bool predictionsChanged, bool normalsChanged);
    // The project inputs open sessions were last resolved against.
    struct AnnotationInputs {
        const void* project = nullptr;
        std::string fiberDataset, normalSource, lasagnaDataset;
        bool operator==(const AnnotationInputs&) const = default;
    };
    std::optional<AnnotationInputs> _annotationInputs;
    // Inputs changed while a solve ran; applied once no solve is running.
    bool _annotationInputsSyncDeferred = false;
    [[nodiscard]] AnnotationInputs currentAnnotationInputs() const;
    // Whether the Lasagna dataset may supply the normals: everywhere except a
    // fiber dataset known to have predicted normals (an unattached one falls
    // back to Lasagna when its manifest has none).
    [[nodiscard]] bool lasagnaMaySupplyNormals() const;
    // After a solve lands (or is dropped): apply input changes it held back.
    void scheduleDeferredAnnotationInputsSync();
    bool needsFinalOptimization(const LineAnnotationSession& session) const;
    // stillValid (optional): forwarded to the backend helpers and checked
    // once more after the solve, before the result is applied.
    bool finalizeSessionOptimizationSynchronously(LineAnnotationSession& session,
                                                  bool fireSuccessCallback,
                                                  const std::function<bool()>& stillValid = {});
    void setSessionOptimizationState(LineAnnotationSession& session,
                                     SessionOptimizationState state);
    void refreshSessionOptimizationStatus(const LineAnnotationSession& session);
    // Tells the pane's dialog whether a solve is running and whether edits
    // are queued (the overview bar's settled-layout gate).
    void syncDialogLineSolveActivity(const LineAnnotationSession& session);
    void noteLineSolveStopped(const LineAnnotationSession& session);
    // Source of LineControlPoint::identity (see controlMarkersForSession).
    mutable uint64_t _nextControlIdentity = 1;
    bool placementAllowedByFocusBounds(const cv::Vec3d& point,
                                       bool suppressErrorDialogs) const;
    // The geometric part of placing / moving a control point, shared by the
    // interactive handler and the pane-less automatic placement: display-
    // normal inheritance, the geometric prepare and splice, the open-tail
    // focus clamp, assignment into the session, the gap span policy, the
    // branch index remap, the line revision bump and the Unoptimized state.
    // SESSION-ONLY (no peer sync, no dialog bookkeeping). Throws
    // std::runtime_error before touching the session when the prepare or the
    // splice fails.
    struct GeometricControlPointEdit {
        double linePosition = 0.0;
        cv::Vec3d point{0.0, 0.0, 0.0};
        std::vector<size_t> nearbyControlIndices;
        double segmentLength = 0.0;
        std::optional<cv::Vec3d> displayNormal;
        bool manualDisplayNormal = false;
        std::optional<cv::Vec3d> direction;
    };
    vc3d::line_annotation::PreparedControlPointEdit applyGeometricControlPointEdit(
        LineAnnotationSession& session,
        const std::vector<cv::Vec3d>& currentLinePoints,
        const std::vector<double>& cumulativeArclengths,
        const std::vector<double>& controlLinePositions,
        GeometricControlPointEdit edit);
    // The two halves of handleGeneratedControlPoint, shared with the
    // automatic link made from a fiber-intersection marker: the yields that
    // precede a placement's geometry capture (autosave flush, dataset), with
    // lifetime / validity / pane re-checked after each; and the placement
    // tail over an edit whose collapse set the caller decided (the handler
    // from its click, the automatic link explicitly empty). The tail
    // returns the placed control's session index; nullopt means either that
    // nothing was placed (the error was shown) OR that a validity check
    // failed after the geometric mutation committed - a caller that must
    // know reads the control back by its position. `mutated` runs right
    // after the session's mutation and its metadata saves, before anything
    // that can yield, so a caller can advance its own expectations (the
    // fiber generation) over the operation's own bumps.
    bool prepareSessionForControlPlacement(const std::string& surfaceName,
                                           const std::shared_ptr<LineAnnotationSession>& owned,
                                           const std::function<bool()>& stillValid);
    std::optional<size_t> placeControlInSession(const std::string& surfaceName,
                                                const std::shared_ptr<LineAnnotationSession>& owned,
                                                const std::vector<cv::Vec3d>& currentLinePoints,
                                                const std::vector<double>& cumulativeArclengths,
                                                const std::vector<double>& controlLinePositions,
                                                GeometricControlPointEdit edit,
                                                const std::function<bool()>& stillValid,
                                                const std::function<void()>& mutated = {});
    bool applyOptimizationTaskResult(LineAnnotationSession& session,
                                     OptimizationTaskResult task,
                                     bool updateGeneratedViews,
                                     SessionOptimizationState resultOptimizationState,
                                     const std::string& eventOverride = {},
                                     bool fireSuccessCallback = true,
                                     bool allowFiberSave = true);
    void requestFinalizedClose(const std::string& surfaceName);
    void startOptimization(LineAnnotationSession& session,
                           bool fullOptimization = false,
                           int activeStart = -1,
                           int activeEnd = -1);
    void startFiberModeOptimization(LineAnnotationSession& session,
                                    bool retraceAll,
                                    std::optional<std::vector<size_t>> dirtySegments = std::nullopt,
                                    bool globalGoalsOnly = false);
    // Debounced launch of the session's coalesced pending solve: control-point
    // edits record dirty spans in the session's queue and call this; one solve
    // over the union starts after a short quiet window (or, while a solve is
    // in flight, from finishOptimization's epilogue).
    void scheduleSolveDispatch(LineAnnotationSession& session);
    void dispatchPendingSolve(const std::string& surfaceName);
    [[nodiscard]] vc3d::line_annotation::FiberModeOptimizationRequest
        makeFiberModeOptimizationRequest(const LineAnnotationSession& session,
                                         bool retraceAll,
                                         std::optional<std::vector<size_t>> dirtySegments = std::nullopt,
                                         bool globalGoalsOnly = false) const;
    // Fiber model backend: the neural fiber-follow model when enabled
    // (Line Annotation menu); else the native tracer.
    [[nodiscard]] static bool fiberFollowEnabled();
    // GUI thread: starts the fiber-follow service if needed; false (error
    // shown unless headless) when it cannot run.
    // WarmUp loads the model ahead of use (settings change, reopening a
    // model-only fiber); RequestedSolve is preparation for a solve or trace the
    // user asked for, which the asking tab's pane frames show as optimizing.
    enum class FiberFollowPurpose { WarmUp, RequestedSolve };
    bool ensureFiberFollowService(bool headless, LineAnnotationDialog* dialog = nullptr,
                                  const std::function<bool()>& stillValid = {},
                                  FiberFollowPurpose purpose = FiberFollowPurpose::WarmUp);
    // The tab whose pane frames show solve work done on a session that has no
    // pane of its own (the other fiber of an interactive link).
    QPointer<LineAnnotationDialog> _solveActivityOwner;
    // Points the request's tail extrapolation and Trace spans at the running
    // fiber-follow service. familyHint: "H", "V" or empty (from the direction).
    void installFiberFollowTracer(vc3d::line_annotation::FiberModeOptimizationRequest& request,
                                  const QString& familyHint) const;
    // Drops the cached scroll umbilicus and everything describing it, so the next
    // use resolves again.
    void invalidateScrollUmbilicus();
    // Rebuilds the generated views of panes whose recorded orientation epoch is
    // behind the controller's — which is what actually re-applies sheet normals
    // after the umbilicus or the active volume changed.
    // Failures are logged per pane and do not stop the others.
    void refreshStaleGeneratedViews();
    // Coalesces refreshStaleGeneratedViews() onto the next event-loop turn:
    // CState emits volumeChanged from inside ViewerManager::switchVolume(),
    // before focus and navigation are restored, and materialization reads pane
    // camera state. Also collapses rapid switching into one rebuild.
    void scheduleStaleViewRefresh();
    // The umbilicus half of fiberMapSnapshot(): the stored umbilicus brought
    // into the fibers' frame, or the message saying why it could not be. Empty
    // centers with an empty message mean no state is loaded.
    struct SnapshotUmbilicus {
        std::vector<cv::Vec3f> centers;  // scaled into the fibers' frame, z-sorted
        QString label;                   // the umbilicus' name; empty when refused
        QString message;                 // why there is none; empty on success
        std::optional<int> handedness;   // meta.winding_handedness, when stated
        std::string uuid;                // the store object read
        std::int64_t version = 0;        // and its version
    };
    [[nodiscard]] SnapshotUmbilicus umbilicusForSnapshot(const std::string& annotationVolume) const;
    void onActiveVolumeChanged();
    // Pushes _umbilicusNotice to every open pane's dialog.
    void publishUmbilicusNotice();
    void finishOptimization(const std::string& surfaceName, bool join = true);
    // Loads the stored umbilicus into the session frame on first use and caches
    // the (possibly empty) result; reloaded when the volume, frame or stored
    // umbilicus changes.
    const std::optional<vc::core::util::Umbilicus>& ensureScrollUmbilicusLoaded();
    // Per-line-point sampled sheet normals, sign-oriented away from the
    // scroll center (umbilicus when available, volume XY center otherwise);
    // NaN entries mark invalid samples.
    std::map<uint64_t, std::shared_ptr<const SolverLineNormals>> _solverLineNormals;
    ApprovalStretchProvider _approvalStretchProvider;
    ApprovalCrossingProvider _approvalCrossingProvider;
    ApprovalCrossingWriter _approvalCrossingWriter;
    [[nodiscard]] std::vector<cv::Vec3f> orientedLineNormalsForSession(
        const LineAnnotationSession& session);
    [[nodiscard]] vc::fiber_tracer::FiberDisplayField displayFieldForSession(
        const LineAnnotationSession& session, const std::vector<cv::Vec3f>& orientedNormals) const;
    // stillValid (optional): the normal-reset warning inside is modal;
    // false right after it returns false without publishing anything.
    struct SessionLineViews;
    [[nodiscard]] std::optional<SessionLineViews> buildSessionLineViews(LineAnnotationSession& session,
                                                                        const std::function<bool()>& stillValid);
    bool installGeneratedViews(LineAnnotationSession& session, vc3d::line_annotation::GeneratedViews generatedViews);
    // Unwrapped winding angle of each line point about the scroll center.
    [[nodiscard]] std::vector<double> generatedWindingAngles(const std::vector<cv::Vec3f>& linePoints) const;
    bool materializeGeneratedViews(LineAnnotationSession& session,
                                   const std::function<bool()>& stillValid = {});
    void handleShowAsMesh(const std::string& surfaceName);
    [[nodiscard]] std::vector<std::string> saveGeneratedQuadMeshes(LineAnnotationSession& session);
    [[nodiscard]] PaneRecord* paneForSurface(const std::string& surfaceName);
    [[nodiscard]] const PaneRecord* paneForSurface(const std::string& surfaceName) const;

    // "H"/"V" from the manual tag, falling back to the automatic classification;
    // empty when unknown or the fiber is not in the store.
    [[nodiscard]] QString fiberHvDirectionTag(uint64_t fiberId) const;
    static QString storedFiberHvDirectionTag(const StoredFiber&);
    // Pushes the H/V tag and the clickable tag buttons to the pane's dialog.
    void pushFiberUiState(const PaneRecord& pane) const;
    [[nodiscard]] std::optional<std::string> pickDataset(QWidget* parent,
                                                          const std::filesystem::path& startDir) const;
    // Current heads of the given fiber UUIDs (nullopt: every active fiber),
    // decoded for editing. Branch refs resolve against their endpoints in the
    // same snapshot; missing and retired objects are skipped. Line points are
    // read on request, otherwise loaded on demand by ensureFiberLines().
    // The published head a decode used (or found).
    using StoredFiberHeadState = vc::objects::ObjectVersion;
    static StoredFiberHeadState storedFiberHeadState(const vc::objects::ObjectRecord& record);
    struct StoredFiberDependencies {
        // Each linked endpoint's head as the decode saw it; nullopt: absent.
        std::map<std::string, std::optional<vc::objects::ObjectVersion>> peers;
        std::set<std::string> relationships;
        // The store position (store, history generation, commit sequence) at
        // which this entry and these peers were last confirmed current, read
        // before the reads it certifies. Equal to the store's current position
        // => nothing was published since, so the entry is still exact.
        std::optional<vc::objects::FeedCursor> validatedAt;
    };
    using FiberDependencies = std::unordered_map<std::string, StoredFiberDependencies>;
    [[nodiscard]] std::vector<StoredFiber> readStoredFibers(
        const std::optional<std::vector<std::string>>& uuids, bool lines = false,
        FiberDependencies* dependencies = nullptr) const;
    [[nodiscard]] std::optional<StoredFiber> readStoredFiber(uint64_t id, bool lines = false) const;
    // readStoredFibers() for hot UI paths: reuses decoded fibers whose object
    // and peer generations are unchanged. Store events invalidate old and new
    // relationship endpoints; attachment and transform changes clear all.
    [[nodiscard]] std::vector<StoredFiber> readStoredFibersCached(
        const std::vector<std::string>& uuids, bool lines = false) const;
    // The same, sharing the cached decodes; nullopt: every live fiber.
    [[nodiscard]] std::vector<StoredFiberPtr> storedFibersShared(
        const std::optional<std::vector<std::string>>& uuids, bool lines = false) const;
    // The fibers' line points in their frames, read in one snapshot.
    [[nodiscard]] std::vector<std::vector<cv::Vec3d>> readFiberLines(
        const std::vector<const StoredFiber*>& fibers) const;
    void invalidateStoredFiberCaches(const vc::objects::StoreSessionEvent& event);
    [[nodiscard]] std::string storedFiberFileName(uint64_t fiberId) const;
    // A fiber read from the store in the open volume's voxels.
    [[nodiscard]] bool fiberInVolume(const StoredFiber& fiber) const;
    void registerFiberId(const std::string& uuid, uint64_t id) const;
    // Drops everything derived from the previous attachment.
    void resetStoreDerivedState();
    [[nodiscard]] FiberSummary summarizeStoredFiber(const StoredFiber& fiber, int linkedFiberCount,
                                                    const FiberLineDigest& line) const;
    void ensureFiberLines(const StoredFiber&) const;
    // Match reciprocal references by control identities, positions and directions.
    [[nodiscard]] static bool isReciprocalBranchRef(const StoredFiber& fiber,
                                                    const FiberBranchRef& branch,
                                                    const FiberBranchRef& candidate);

    // Modal guard before a fiber optimization-mode switch re-optimizes the
    // line; returns false when the user cancels. Suppressed (agent-driven)
    // sessions proceed without prompting.
    [[nodiscard]] bool confirmFiberOptimizationModeChange(
        const LineAnnotationSession& session,
        vc3d::line_annotation::FiberOptimizationMode requestedMode);
    // Modal picker when the two fibers of a merge carry different
    // optimization modes; nullopt cancels the merge. Suppressed
    // (agent-driven) sessions take the clicked fiber's mode.
    [[nodiscard]] std::optional<vc3d::line_annotation::FiberOptimizationMode>
        pickMergeOptimizationMode(
            const LineAnnotationSession& session,
            vc3d::line_annotation::FiberOptimizationMode clickedMode,
            vc3d::line_annotation::FiberOptimizationMode candidateMode);
    void reoptimizeMergedFibers(const std::vector<uint64_t>& fiberIds);
    [[nodiscard]] std::filesystem::path currentVolpkgRoot() const;
    [[nodiscard]] uint64_t nextFiberId() const;
    [[nodiscard]] uint64_t nextFiberSequenceForUsername(const std::string& username) const;
    [[nodiscard]] std::string currentFiberUsername() const;
    [[nodiscard]] static std::string currentFiberDateTimeString();
    void ensureSessionFiberIdentity(LineAnnotationSession& session);
    [[nodiscard]] std::vector<std::vector<cv::Vec3f>> generatedBranchLinePointsForSession(
        const LineAnnotationSession& session) const;
    void refreshBranchLineViews(uint64_t changedFiberId = 0);
    // Snapshots of the given stored candidates and of every open session.
    [[nodiscard]] std::vector<SideStripFiberSnapshot> fiberSnapshotsForSideStripQuery(
        const std::vector<StoredFiber>& stored) const;
    void startSideStripIntersectionQuery(SideStripIntersectionRequest request);
    void calculateSideStripIntersections(SideStripIntersectionRequest request);
    bool sideStripContextCurrent(const SideStripLoadContext&) const;
    static std::vector<StoredFiber> readStoredFibersInContext(
        FiberReadContext&, const std::optional<std::vector<std::string>>&, bool, FiberDependencies*);
    // One attempt: throws FiberGraphMoved when the store committed during it.
    // Tests: the number of store readers a fiber read decodes on, whatever
    // the fiber count; 0 lets the read decide.
    static inline std::size_t fiberReadTestWorkers = 0;
    struct FiberGraphMoved : std::runtime_error {
        using std::runtime_error::runtime_error;
    };
    static std::vector<StoredFiber> readStoredFibersInContextOnce(
        FiberReadContext&, const std::optional<std::vector<std::string>>&, bool, FiberDependencies*,
        std::optional<vc::objects::StoreStatus>* startedAt = nullptr);
    static std::vector<StoredFiberPtr> storedFibersInContext(
        FiberReadContext&, const std::optional<std::vector<std::string>>&, bool);
    static void prepareSideStripSnapshots(SideStripIntersectionRequest&);
    static SideStripFiberSnapshot makeSideStripSnapshot(uint64_t id, uint64_t generation,
        const std::vector<cv::Vec3d>& points, const std::vector<cv::Vec3d>& controls);
    void updateSideStripIntersectionProgress(uint64_t token,
                                             const std::string& surfaceName,
                                             const std::string& stage,
                                             size_t completed,
                                             size_t total);
    void applyPartialSideStripIntersectionMarkers(
        uint64_t token,
        const std::string& surfaceName,
        std::vector<SideStripMarker> markers);
    void finishSideStripIntersectionQuery(SideStripIntersectionTaskResult result);
    [[nodiscard]] static SideStripIntersectionTaskResult runSideStripIntersectionQuery(
        const SideStripIntersectionRequest& request,
        SideStripProgressCallback progressCallback = {},
        SideStripPartialResultCallback partialResultCallback = {},
        SideStripCancelCallback cancelCallback = {});
    // Central hook after any live LineAnnotationSession control-point or branch
    // mutation. Pass previous controls/branches when indices or links may have
    // changed, then schedule saves for returned linked fibers as needed.
    BranchMetadataSyncResult syncLinkedBranchMetadataAfterFiberModification(
        LineAnnotationSession& session,
        const std::vector<vc3d::line_annotation::LineControlPoint>* previousControlPoints = nullptr,
        const std::vector<FiberBranchRef>* previousBranches = nullptr);
    void scheduleBranchMetadataSaves(const std::vector<uint64_t>& fiberIds,
                                     uint64_t excludedFiberId = 0,
                                     bool background = false);
    // Hook internals; do not call directly from mutation sites.
    void syncReciprocalBranchControlPointReferences(const LineAnnotationSession& session);
    [[nodiscard]] bool confirmLinkedControlPointEdit(const LineAnnotationSession& session,
                                                     int controlPointIndex,
                                                     const QString& action) const;
    [[nodiscard]] bool confirmLinkedControlPointEdits(
        const LineAnnotationSession& session,
        const std::vector<size_t>& controlPointIndices,
        const QString& action) const;
    [[nodiscard]] bool controlPointHasBranch(const LineAnnotationSession& session,
                                             int controlPointIndex) const;
    std::vector<uint64_t> syncBranchEndpointPositions(LineAnnotationSession& session);
    // The same preparation over any set of participants, with one pane that
    // stays (the Line Annotation the automatic link is made FROM): its
    // session is neither finalized nor retired nor counted as still open.
    FiberMapAutoLinkOutcome prepareAutoLinkParticipants(
        const std::vector<uint64_t>& participantIds,
        const std::optional<std::string>& keepSurfaceName);
    // The automatic link's choice step over plain data (base voxels), fed by
    // a stored fiber (choiceSourceFromStoredFiber) or a live session.
    struct AutoLinkChoiceSource {
        const std::vector<cv::Vec3d>* linePoints = nullptr;
        vc3d::line_annotation::AutoLinkChoiceFacts facts;
    };
    struct AutoLinkChoiceSide {
        QString name;
        AutoLinkChoiceSource source;
        double anchorPosition = 0.0;
        double windowVx = 0.0;
        double reuseVx = 0.0;
        std::vector<double> cumulative;
        std::vector<size_t> orderedIndex;
        vc3d::fiber_map::autolink::ControlChoice choice;
    };
    [[nodiscard]] AutoLinkChoiceSource choiceSourceFromStoredFiber(const StoredFiber& fiber) const;
    std::optional<QString> planAutoLinkChoices(std::array<AutoLinkChoiceSide, 2>& sides,
                                               double* passDistance) const;
    // The placement of one new control on a prepared detached session (the
    // map's Step 4), driven through the caller's guard callbacks.
    struct AutoLinkPlacement {
        std::shared_ptr<LineAnnotationSession> session;
        vc3d::fiber_map::autolink::ControlChoice choice;
        QString name;
        bool placed = false;
        int storedIndex = -1;
    };
    struct AutoLinkPlacementContext {
        // The caller's guard, checked after every yield (with or without the
        // fiber generation).
        std::function<bool(bool)> check;
        // Advanced over this placement's own commit.
        uint64_t* expectedGeneration = nullptr;
        QString changedMessage;
    };
    std::optional<QString> placePreparedControl(AutoLinkPlacement& placement,
                                                const AutoLinkPlacementContext& context);
    // The identity tokens captured right before a generated context menu
    // opens, for the one deferred action that must still see them (the
    // automatic link): a volume switch during the menu changes the session
    // scale without touching the line revision.
    struct ContextMenuIdentity {
        bool valid = false;
        std::string surfaceName;
        uint64_t packageGeneration = 0;
        uint64_t attachmentSequence = 0;
        uint64_t fiberGeneration = 0;
        std::shared_ptr<Volume> volume;
    };
    ContextMenuIdentity _contextMenuIdentity;
    struct DialogAutoLinkCapture {
        uint64_t packageGeneration = 0;
        uint64_t attachmentSequence = 0;
        std::shared_ptr<Volume> volume;
        std::string surfaceName;
        std::shared_ptr<LineAnnotationSession> session;
        uint64_t fiberIdA = 0;
        uint64_t lineRevision = 0;
        double anchorLinePosition = 0.0;
        int extrapolationLimitVx = 0;
        uint64_t fiberIdB = 0;
        cv::Vec3d pointB{0.0, 0.0, 0.0};
    };
    void runDialogAutoLink(const DialogAutoLinkCapture& capture);
    [[nodiscard]] AutoLinkChoiceSource choiceSourceFromSession(
        const LineAnnotationSession& session, const std::vector<cv::Vec3d>* linePoints) const;
    [[nodiscard]] static vc::lasagna::LineModel lineModelFromPoints(
        const std::vector<cv::Vec3d>& points,
        const vc::lasagna::NormalSampler* normalSampler);
    [[nodiscard]] static vc::lasagna::LineModel syntheticLineModelFromPoints(
        const std::vector<cv::Vec3d>& points);
    [[nodiscard]] static cv::Vec3d seedTraceSourceNormalForStoredFiber(
        const StoredFiber& fiber,
        std::optional<int> controlPointIndex,
        const cv::Vec3d& seedPoint);
    [[nodiscard]] std::optional<int> storedBranchTargetControlPointIndex(
        const FiberBranchRef& branch) const;
    // The same, resolving a target without an open pane from `stored`
    // (canonical uuid -> decoded fiber, read once for all branches) instead of
    // reading it.
    [[nodiscard]] std::optional<int> storedBranchTargetControlPointIndex(
        const FiberBranchRef& branch,
        const std::unordered_map<std::string, StoredFiberPtr>& stored) const;
    [[nodiscard]] StoredFiberSessionSnapshot makeStoredFiberSessionSnapshot(
        LineAnnotationSession& session);
    [[nodiscard]] StoredFiber storedFiberFromSession(LineAnnotationSession& session);
    // background: a save made by a placement or its landing. While a
    // background publication is running it is queued behind it instead of
    // waiting for it (every other save waits).
    void saveSessionAsFiber(LineAnnotationSession& session, bool finalize = true, bool background = false);
    // Debounced autosave after a solve landing: consecutive landings coalesce
    // into one saveSessionAsFiber (with its no-op probe, fiber summary
    // rebuild, and linked-fiber sync) instead of paying it per landing. The
    // flush never runs the synchronous finalize solve: a session mutated
    // since the landing skips the save and relies on the next landing or the
    // close paths (which finalize+save directly and supersede the pending
    // flush). Cross-fiber operations and package switches flush explicitly
    // so nothing reads a fiber whose newest geometry is still session-only.
    void scheduleSessionAutoSave(LineAnnotationSession& session, bool background = false);
    void flushSessionAutoSave(const std::string& surfaceName, bool background = false);
    [[nodiscard]] static nlohmann::json fiberSourceMetadata(const StoredFiber& fiber);
    friend int runObjectStoreControllerTests();
    friend struct ::FiberMapSnapshotDecodeState;
    // Runtime handles <-> store identities; cleared with each attachment.
    mutable std::unordered_map<std::string, uint64_t> _fiberIdsByUuid;
    mutable std::unordered_map<uint64_t, std::string> _fiberUuidsById;
    mutable std::shared_ptr<QTemporaryDir> _fiberTransportDirectory;
    // One publication in three parts: prepare (GUI: canonical snapshots,
    // targets, expectations), execute (any thread: the store reads that build
    // the operations, the durable submission, the saved heads), install (GUI:
    // pins, ids, open sessions). commitFiberStoreAction runs all three.
    struct FiberCommitJob {
        vc::objects::AttachmentIdentity attachment;
        std::vector<FiberSaveSnapshot> edits;
        std::vector<StoredFiber> targets, retired;
        vc::objects::TransactionRequest request;
        // The fibers of the open sessions and the versions they hold: the
        // ones the commit revises are read back with the saved heads.
        std::vector<std::pair<std::string, vc::objects::ObjectVersion>> openSessions;
        // The fibers the built operations change, or change a link of (the
        // edited and retired ones and both endpoints of every link added,
        // updated or removed): set by buildFiberCommitOperations.
        std::set<std::string> involved;
        // Every edit leaves its fiber's tags as stored (prepareFiberCommit).
        bool fiberTagsUnchanged = false;
        // What the commit does to the fiber links (prepareFiberCommit,
        // buildFiberCommitOperations); the snapshots share it.
        std::shared_ptr<FiberCommitLinks> links;
        const StoredFiber& fiberFor(uint64_t id) const
        {
            for (const auto& edit : edits) if (edit.fiber.id == id) return edit.fiber;
            for (const auto& fiber : targets) if (fiber.id == id) return fiber;
            throw std::runtime_error("Branch endpoint no longer exists");
        }
    };
    struct FiberCommitResult {
        vc::objects::TransactionReceipt receipt;
        std::vector<std::optional<vc::objects::ObjectRevision>> saved;
        // The other objects the commit revised (linked endpoints), as committed.
        std::map<std::string, vc::objects::ObjectRevision> revised;
        // Objects another client revised again before a delayed read-back:
        // nothing of this commit is installed for them.
        std::set<std::string> superseded;
    };
    [[nodiscard]] FiberCommitJob prepareFiberCommit(const std::vector<FiberSaveSnapshot>& snapshots,
                                                    const std::vector<StoredFiber>& retired) const;
    static void buildFiberCommitOperations(FiberCommitJob& job, const vc::objects::StoreReader& reader);
    // Applies a commit to one list of a fiber's links (a pane's, or a
    // restorable copy's, with the controls they index): removed links go, a
    // link the commit made is added, and each link it changed takes the
    // change where the list still holds what was stored before; what the
    // list's holder changed itself (and has not saved) stays. False when the
    // two cannot both stand (the holder is then not brought to the commit).
    static bool applyCommitToLinks(std::vector<FiberBranchRef>& links,
                                   const std::vector<vc3d::line_annotation::LineControlPoint>& controls,
                                   const std::string& fiberUuid, const std::vector<CommittedLink>& committed,
                                   const FiberCommitLinks& commit, const std::vector<FiberCommitLinks::PaneLink>* atPrepare,
                                   LinkHolder holder);
    // Brings a session's links and both restorable copies of them (a mode
    // change's and a collapse's rollback) to a commit, all or none; false
    // when they cannot be. structural: the caller swapped the commit's
    // redirected links in itself, which must then be exactly the committed ones.
    bool reconcileSessionLinks(LineAnnotationSession& session, const std::vector<CommittedLink>& committed,
                               const FiberCommitLinks* commit, bool source, bool structural) const;
    // Installed links name a linked control in stored order; a link to a
    // fiber open in another pane names it in that pane's session order.
    void resolveLinkedIndicesInOpenPanes(std::vector<FiberBranchRef>& branches, const LineAnnotationSession& session) const;
    // Each open pane (but `except`) of a link's linked fiber where the linked
    // control is found, with its session index (syncBranchEndpointPositions,
    // resolveLinkedIndicesInOpenPanes).
    void forEachLinkedControlInOpenPanes(const FiberBranchRef& branch, const LineAnnotationSession& except,
                                         const std::function<void(LineAnnotationSession&, int)>& visit) const;
    // A background commit's read-back: once the commit is in the store the
    // read is retried until it answers or the controller lets go of the
    // publication (stop); its sessions go on being edited meanwhile.
    struct FiberCommitConfirm {
        std::atomic<bool> stop{false};
        // Set once the quick tries are used up: a join then waits no longer
        // than its patience.
        std::atomic<bool> retrying{false};
    };
    static FiberCommitResult executeFiberCommit(FiberCommitJob& job, vc::objects::ObjectStoreSession& connection,
                                                FiberCommitConfirm* confirm = nullptr);
    // Test hook: this many of the next read-backs fail.
    static inline std::atomic<int> s_failSavedHeadReadsForTest{0};
    // An edit the store's current state refuses as built (not a transport failure).
    struct FiberCommitRefused : std::runtime_error {
        using std::runtime_error::runtime_error;
    };
    // The saved heads of a committed job.
    static void readSavedFiberHeads(const FiberCommitJob& job, vc::objects::ObjectStoreSession& connection,
                                    FiberCommitResult& result, bool delayed = false);
    void installFiberCommit(FiberCommitJob& job, const FiberCommitResult& result);
    // A placement's (or its landing's) publication on a hosted fiber store
    // runs off the GUI thread: the commit and the decodes of what it changed
    // happen on a worker, and the GUI installs the result when it is done.
    // At most one runs at a time. While it runs, the session state it was
    // prepared from is not changed and nothing else is published:
    // - placements, solve landings, solve dispatches, background saves and
    //   the fiber store's commit events are queued and run, in order, after
    //   the install;
    // - every other save (and anything that snapshots a session for one)
    //   first waits for it and installs it (joinPublication), as if it had
    //   been made synchronously.
    struct FiberPublication;
    std::shared_ptr<FiberPublication> _publication;
    // That publication, when it is the close save of a pane already gone.
    std::shared_ptr<FiberPublication> _closedPanePublication;
    struct DeferredWork {
        std::string surfaceName;  // the pane it is for (its dialog shows it pending); may be empty
        std::function<void()> work;
        // A save: one per key is queued (it saves the session as it is when
        // it runs), and saves run before the rest of the queue so a solve
        // dispatched behind them starts from the published session.
        std::string saveKey;
    };
    std::vector<DeferredWork> _afterPublication;
    // Tag and span-tag edits (break, kollesis termination, gap, damaged)
    // requested while their session is still being published or solved: they
    // are applied, in order, once it is neither, to the controls they named
    // (found again by LineControlPoint::identity; an edit whose control is
    // gone is dropped with a message).
    struct DeferredControlEdit {
        std::string surfaceName;
        std::vector<uint64_t> identities;
        std::function<void(const std::vector<size_t>&)> replay;
    };
    std::vector<DeferredControlEdit> _deferredControlEdits;
    bool _deferredControlEditDrainQueued = false;
    [[nodiscard]] bool sessionAwaitsLanding(const LineAnnotationSession& session) const;
    bool deferControlEdit(const LineAnnotationSession& session, const std::vector<size_t>& controlIndices,
                          std::function<void(const std::vector<size_t>&)> replay);
    void scheduleDeferredControlEdits();
    void drainDeferredControlEdits();
    // Applies a pane's queued tag edits now, joining the saves they start; true if any was applied.
    bool applyDeferredControlEditsNow(const std::string& surfaceName, bool beforeDispatch = false);
    // A control edit waits for the session's landing (see applyDeferredControlEditsNow's beforeDispatch).
    [[nodiscard]] bool controlEditWaits(const LineAnnotationSession& session) const;
    bool _applyControlEditsBeforeDispatch = false;
    // For a pane about to be saved for good or removed: applies all its queued
    // tag edits, awaiting a solve one of them starts.
    void settleDeferredControlEdits(const std::string& surfaceName);
    // Joins the running publication and stores what is queued behind it, in turn.
    void settlePublicationWork();
    [[nodiscard]] bool hasDeferredWork(const std::string& surfaceName) const;
    std::vector<vc::objects::StoreSessionEvent> _eventsDuringPublication;
    bool _publicationDrainQueued = false;
    // Commit sequences of installed background publications: their events
    // bring nothing the install did not already do.
    std::set<int64_t> _installedPublicationSequences;
    // The fiber tag list as of a store view position (asked for by every
    // pane refresh; it can only change with the position).
    mutable std::optional<std::pair<vc::objects::FeedCursor, std::vector<std::string>>> _knownFiberTagsAtView;
    // Linked-network sizes as of a store view position (asked for by the
    // status bar and the Fibers panel after every save; they can only change
    // with the position, and not with a commit of this controller that adds
    // or removes no link).
    mutable std::optional<vc::objects::FeedCursor> _componentSizesAtView;
    mutable std::unordered_map<std::string, int> _componentSizesMemo;
    // Off (VC3D_BACKGROUND_PUBLICATION=0, or the tests' seam): every
    // publication is synchronous.
    static inline bool s_backgroundPublicationDefault =
        qEnvironmentVariable("VC3D_BACKGROUND_PUBLICATION") != QLatin1String("0");
    bool _backgroundPublication = s_backgroundPublicationDefault;
    // True (and the snapshots are taken) when the publication was started.
    bool publishInBackground(std::vector<FiberSaveSnapshot>& snapshots);
    // Queues `work` behind the running publication; false when none runs.
    bool deferDuringPublication(std::function<void()> work, const std::string& surfaceName = {},
                                const std::string& saveKey = {});
    void finishPublication(bool drainNow);
    // False when the publication is still running after the wait: its commit
    // is stored but the store does not answer the read-back.
    bool joinPublication();
    // The join for an operation that cannot run on top of an unconfirmed
    // save: reports it and returns false.
    bool joinPublicationOrReport(bool suppressDialog = false);
    [[nodiscard]] static QString unconfirmedSaveMessage();
    void drainAfterPublication();
    void abandonPublication();
    // What a finished publication's commit brings to the controller's state.
    void installPublication(FiberPublication& publication);
    // How long a join waits (once per publication) for the read-back of a
    // commit already stored, before it returns with the publication running.
    int _confirmJoinPatienceMs = 5000;
    void handleFiberStoreCommitEvent(const vc::objects::StoreSessionEvent& event);
    // The fiber and umbilicus attachments the controller last reset for;
    // true (and updated) when either route changed since.
    std::optional<vc::objects::AttachmentIdentity> _observedFiberStore, _observedUmbilicusStore;
    bool observedStoreRoutesChanged();
    void commitFiberStoreAction(std::vector<FiberSaveSnapshot>& snapshots,
                               const std::vector<StoredFiber>& retired = {});
    void commitFibers(std::initializer_list<StoredFiber*> fibers);
    // installLinks false: the caller installs the saved fibers' panes' links
    // itself (a structural edit's prebuilt redirects).
    void applyCommittedFibers(const std::vector<FiberSaveSnapshot>& snapshots, bool supersedeSolves = true,
                              bool installLinks = true);
    void waitForFiberSaves();
    [[nodiscard]] FiberSaveSnapshot makeFiberSaveSnapshot(const StoredFiber& fiber);

    [[nodiscard]] static std::vector<ControlSpanRecord> controlSpansForFiber(
        const StoredFiber& fiber);
    [[nodiscard]] static std::vector<ControlSpanRecord> controlSpansForFiber(
        const std::vector<vc3d::line_annotation::StoredControlPoint>& controlPoints,
        const std::vector<cv::Vec3d>& linePoints);
    // Generation-keyed cache in front of controlSpansForFiber for GUI-thread
    // callers: the scan is O(controls x linePoints) per fiber. Workers keep
    // calling the static function directly.
    [[nodiscard]] const std::vector<ControlSpanRecord>& cachedControlSpansForFiber(
        const StoredFiber& fiber) const;
    [[nodiscard]] FiberSummary::AlignmentMetrics cachedAlignmentForFiber(
        uint64_t fiberId) const;
    [[nodiscard]] FiberSummary::AlignmentMetrics cachedAlignmentForSpan(
        uint64_t fiberId,
        int spanIndex) const;
    [[nodiscard]] bool hasCachedAlignmentForFiber(uint64_t fiberId) const;
    [[nodiscard]] bool isAlignmentPendingForFiber(uint64_t fiberId) const;
    [[nodiscard]] bool isAlignmentPendingForFiber(uint64_t fiberId,
                                                  uint64_t requestToken) const;
    [[nodiscard]] std::shared_ptr<vc::lasagna::LasagnaDataset>
        resolveAlignmentMetricsDataset();
    void requestFiberAlignmentMetricsForFibers(std::vector<uint64_t> fiberIds);
    // The request once its fibers are read: pending state, then the worker.
    void beginFiberAlignmentMetrics(std::vector<StoredFiber> fibers, bool suppressErrorDialogs);
    // A landing's request on a hosted store: the request's read runs on a worker.
    void requestFiberAlignmentMetricsAfterWorkerRead(uint64_t fiberId, int attempt = 0);
    // Fibers with such a read in flight; true once they were requested again
    // or their metrics invalidated during it (the read is then made again).
    std::unordered_map<uint64_t, bool> _alignmentMetricWorkerReads;
    uint64_t _alignmentMetricWorkerReadCount = 0;  // reads started (tests)
    uint64_t _sessionNormalSamplerBuilds = 0;      // samplers resolveDatasetForSession built (tests)
    // stillValid (optional): a failed metadata save shows a modal; false
    // right after it returns without scheduling the autosave.
    void saveFiberDisplayAnnotations(LineAnnotationSession& session,
                                     const std::function<bool()>& stillValid = {});
    void setSessionFiberWidth(LineAnnotationSession& session, double width);
    void publishFiberAlignmentMetrics(uint64_t fiberId,
                                      CachedFiberAlignmentMetrics metrics);
    void publishPendingFiberAlignmentMetrics(const StoredFiber& fiber);
    void publishUnavailableFiberAlignmentMetrics(uint64_t fiberId);
    void invalidateFiberAlignmentMetrics(uint64_t fiberId, bool notify);
    [[nodiscard]] std::vector<vc3d::line_annotation::GeneratedSpanAlignmentMetric>
        generatedSpanAlignmentMetricsForSession(const LineAnnotationSession& session) const;
    void updateGeneratedViewMetricsForFiber(uint64_t fiberId);
    [[nodiscard]] static CachedFiberAlignmentMetrics calculateAlignmentMetricsForFiber(
        const StoredFiber& fiber,
        const std::vector<ControlSpanRecord>& spans,
        const vc::lasagna::NormalSampler& sampler);
    void finishFiberAlignmentMetrics(QFutureWatcher<FiberMetricsTaskResult>* watcher);
    void showError(const QString& message, bool suppressDialog = false) const;
    // Shared worker and write barrier for saveOpenFibers /
    // saveOpenFibersHeadless.
    void refreshChangedStoreFibers();
    void discardFiberPanes(const std::vector<uint64_t>& fiberIds);
    std::vector<vc3d::line_annotation::GeneratedOverlay::BranchLinkMarker> generatedBranchLinkMarkers(
        const std::vector<FiberBranchRef>& branches) const;
    bool saveOpenFibersCore();
    [[nodiscard]] std::shared_ptr<LineAnnotationSession> makeIntersectionLineSession(
        const StoredFiber& fiber,
        double focusLinePosition,
        const cv::Vec3d& sourceSliceNormal,
        const std::string& surfaceName,
        std::function<void()> onOptimizationSucceeded);

    CState* _state = nullptr;
    ViewerManager* _viewerManager = nullptr;
    SurfacePanelController* _surfacePanel = nullptr;
    QPointer<QWidget> _parentWidget;
    int _nextPaneId = 1;
    std::vector<PaneRecord> _panes;

    mutable uint64_t _nextFiberRuntimeId = 0;
    std::unordered_map<uint64_t, CachedFiberAlignmentMetrics> _fiberAlignmentMetrics;
    std::unordered_set<uint64_t> _pendingFiberAlignmentMetrics;
    std::unordered_map<uint64_t, uint64_t> _pendingFiberAlignmentMetricTokens;
    std::vector<QPointer<QFutureWatcher<FiberMetricsTaskResult>>> _fiberMetricsWatchers;
    uint64_t _nextFiberAlignmentMetricToken = 0;
    uint64_t _fiberMetricsGeneration = 0;
    bool _fiberMetricsPending = false;
    // The stored umbilicus of each volume asked about (by store and volume),
    // read once until the store announces an umbilicus or registration change.
    struct StoredUmbilicus {
        std::optional<vc::objects::VolumeUmbilicus> umbilicus;
        QString problem;  // why there is none
    };
    // In `voxels` (a volume of the store at a scale), cached per store and voxels.
    const StoredUmbilicus& storedUmbilicus(const vc::objects::VolumeVoxels& voxels) const;
    mutable std::map<std::string, StoredUmbilicus> _storedUmbilici;
    // Scroll-center reference for orienting generated-view normals: the stored
    // umbilicus of the current volume, in its voxels. nullopt after a failed
    // attempt (volume-center fallback is used instead).
    std::optional<vc::core::util::Umbilicus> _scrollUmbilicus;
    // The store and voxels the cached reference was built for (empty: none built).
    std::string _scrollUmbilicusVolumeId;
    // Bumped whenever the orientation inputs change out from under built views
    // (umbilicus attach/detach, active volume switch). Sessions record the
    // value their generated views were built at; refreshStaleGeneratedViews()
    // rebuilds the ones that are behind.
    int _orientationEpoch = 0;
    bool _staleViewRefreshQueued = false;
    // Bumped on attach/detach only. Holders such as the Fiber Map read it to
    // decide staleness of derived geometry; a volume switch is deliberately not
    // an attachment change.
    uint64_t _umbilicusGeneration = 0;
    // The volume of the last volumeChanged this controller acted on, so a
    // reselection of the current volume is not treated as a switch (a new
    // working level is a new Volume under the same ID). Cleared on package
    // change.
    std::weak_ptr<Volume> _lastVolumeChanged;
    // Why the package's umbilicus could not be used, for the strip notice.
    // Empty when one was applied, and when none exists to complain about.
    // Orienting off the volume centre instead is exactly the silent degradation
    // that hid a frame mismatch for a whole scroll, so it is said out loud.
    QString _umbilicusNotice;
    // See fiberDataGeneration(). Starts at 1 so a holder's default 0 always
    // reads as stale. (_umbilicusGeneration above starts at 0 instead; holders
    // gate every comparison behind having built something, so only these two
    // rely on the never-matches-a-default property.)
    uint64_t _fiberDataGeneration = 1;
    // See packageGeneration(); starts at 1 for the same reason.
    uint64_t _packageGeneration = 1;
    // The normal sources opened in this package, by location, volume and
    // scale: sessions that read the same one share its dataset and sampler
    // instead of each opening it again. Dropped with the package.
    struct NormalSource {
        std::shared_ptr<vc::lasagna::LasagnaDataset> dataset;
        std::shared_ptr<vc::lasagna::LasagnaNormalSampler> sampler;
        std::filesystem::path manifestPath;
    };
    std::map<std::string, NormalSource> _normalSources;
    // Invalidates structural-edit captures when the store attachment changes.
    uint64_t _attachmentSequence = 0;
    // Total failed save jobs; callers compare before/after a
    // waitForFiberSaves() flush to gate destructive follow-ups (fiber
    // retirement) on the flushed saves having actually succeeded.
    uint64_t _fiberSaveFailureCount = 0;
    mutable std::shared_ptr<FiberSaveBatchTracker> _activeFiberSaveBatch;
    // Side-strip query scheduling follows the render-job model: one active
    // query (never cancelled by newer requests), one latest pending request,
    // and results published even when superseded — they are fresher than
    // what is displayed. All tokens are drawn from one monotonic sequence so
    // they share a comparison domain:
    // - _latestSideStripIntersectionToken: the newest scheduling intent
    //   (dedupe of running/pending work).
    // - _sideStripInvalidationWatermark: requests stamped BEFORE it are
    //   invalid (pane closed, package switched, intentional clear) — the
    //   only thing that cancels a running query or drops its result. The
    //   shared atomic mirrors it for the worker's cancel callback.
    // - _lastPublishedSideStripToken: monotonic publish guard.
    uint64_t _nextSideStripIntersectionToken = 0;
    uint64_t _latestSideStripIntersectionToken = 0;
    uint64_t _sideStripInvalidationWatermark = 0;
    uint64_t _lastPublishedSideStripToken = 0;
    std::shared_ptr<std::atomic<uint64_t>> _sideStripInvalidationWatermarkAtomic =
        std::make_shared<std::atomic<uint64_t>>(0);
    uint64_t _runningSideStripIntersectionToken = 0;
    uint64_t _runningSideStripIntersectionKey = 0;
    std::string _runningSideStripIntersectionSurfaceName;
    // PER-SURFACE reuse cache of the last published result (a single global
    // slot made two panes' unconditional catch-ups evict each other's entry
    // and re-run their queries in a self-sustaining ping-pong).
    struct SideStripReuseEntry {
        size_t unboundFibers = 0;
        uint64_t cacheKey = 0;
        std::vector<SideStripMarker> markers;
        QString fingerprint;
    };
    std::map<std::string, SideStripReuseEntry> _sideStripReuseCache;
    QString _runningSideStripFingerprint;
    // Per-fiber snapshot caches behind fiberSnapshotsForSideStripQuery():
    // stored fibers keyed by generation, open sessions keyed by
    // (lineRevision, solve-queue epoch). Stored snapshots survive candidate
    // changes within a 256 MiB budget; sessions are swept on each rebuild.
    struct SideStripSnapshotCacheEntry {
        uint64_t validityA = 0;
        uint64_t validityB = 0;
        SideStripFiberSnapshot snapshot;
        uint64_t lastUse = 0;
    };
    static void trimSideStripSnapshots(std::unordered_map<uint64_t, SideStripSnapshotCacheEntry>&);
    mutable uint64_t _sideStripSnapshotClock = 0;
    mutable std::unordered_map<uint64_t, SideStripSnapshotCacheEntry>
        _sideStripStoredSnapshotCache;
    mutable std::unordered_map<uint64_t, SideStripSnapshotCacheEntry>
        _sideStripSessionSnapshotCache;
    // See readStoredFibersCached: decoded fibers keyed by uuid.
    mutable std::unordered_map<std::string, StoredFiberPtr> _storedFiberDecodeCache;
    // Line digests for summaries, by fiber uuid; see FiberLineDigest.
    mutable std::unordered_map<std::string, FiberLineDigest> _fiberLineDigests;
    mutable FiberDependencies _storedFiberDependencies;
    // The store's feed position when the decode cache was last checked.
    mutable std::optional<vc::objects::FeedCursor> _storedFiberCachePosition;
    // Bounded stale validation (hosted fiber store, GUI thread): inside one
    // HostedStatusScope the decode cache's fast path may answer from the
    // store status first read in that scope. Kept only while this session's
    // hosted write state is the one recorded (no transaction of ours started,
    // ended or was found committed since), only at scope depth 1, and only
    // until another status read of the scope sees a different position.
    struct HostedStatusMemo {
        vc::objects::AttachmentIdentity attachment;
        vc::objects::HostedWriteState writes;
        vc::objects::StoreStatus status;
    };
    mutable std::optional<HostedStatusMemo> _hostedStatusMemo;
    // A status read by this scope's validation that may become the memo once
    // the read returns; any different position observed meanwhile drops it.
    mutable std::optional<vc::objects::StoreStatus> _hostedStatusCandidate;
    mutable int _hostedStatusScopeDepth = 0;
    // The GUI thread's event-delivery count when the open scope began: any
    // event delivered since (a nested event loop: modal dialogs, processEvents,
    // queued callbacks run inside one) ends memo use for the rest of the scope.
    mutable uint64_t _hostedStatusScopeDispatch = 0;
    [[nodiscard]] bool hostedStatusMemoEligible() const;
    void noteObservedStoreStatus(const vc::objects::AttachmentIdentity&, const vc::objects::StoreStatus&) const;
    // Opened by top-level GUI handlers only. A scope entered while another is
    // open (re-entry through a nested event loop) gets no memo and drops the
    // outer one when it closes.
    class HostedStatusScope {
    public:
        explicit HostedStatusScope(const LineAnnotationController& controller);
        ~HostedStatusScope();
        HostedStatusScope(const HostedStatusScope&) = delete;
        HostedStatusScope& operator=(const HostedStatusScope&) = delete;
    private:
        const LineAnnotationController& _controller;
    };
    // The hosted fiber store as this controller knows it without asking
    // (GUI thread): the feed position through which every commit has been
    // applied to the decode cache, either by a delivered store event or as
    // this controller's own commit made directly after it. The cache's fast
    // path validates against it instead of reading the store's status, so a
    // read of cached fibers makes no request; another client's commit is seen
    // when its event arrives (the attachment's poll interval), and a save
    // built from a decode that turned stale meanwhile conflicts on the
    // decode's pinned version. Unset until the attachment's first completed
    // check, after a revalidation, and for local attachments.
    mutable std::optional<vc::objects::FeedCursor> _fiberStoreView;
    // Off (VC3D_FIBER_STORE_VIEW=0, or the tests' seam): every validation
    // reads the store's status (the path workers and local attachments use).
    static inline bool s_fiberStoreViewDefault = qEnvironmentVariable("VC3D_FIBER_STORE_VIEW") != QLatin1String("0");
    bool _fiberStoreViewEnabled = s_fiberStoreViewDefault;
    mutable std::optional<vc::objects::AttachmentIdentity> _fiberStoreViewAttachment;
    [[nodiscard]] std::optional<vc::objects::FeedCursor> fiberStoreView(
        const vc::objects::AttachmentIdentity& attachment) const;
    // A delivered event of the fiber attachment: entries changed by commits
    // after the view are dropped, the others move to the event's position.
    void applyFiberStoreEvent(const vc::objects::StoreSessionEvent& event);
    // This controller's own commit: entries it changed are dropped; when it
    // directly follows the view, the view (and what stayed) moves to it.
    void applyOwnFiberCommit(const vc::objects::AttachmentIdentity& attachment,
                             const vc::objects::TransactionReceipt& receipt);
    void advanceFiberStoreView(const vc::objects::FeedCursor& position);
    // Drops cached decodes of these records and of fibers depending on them.
    void dropStoredFiberDecodes(const vc::objects::AttachmentIdentity& attachment, const std::set<std::string>& changed,
                                const std::vector<std::string>& changedBranches);
    // Test seam: status reads made by cache validations.
    mutable uint64_t _storedFiberStatusReads = 0;
    // The voxels _storedFiberDecodeCache was decoded in.
    mutable vc::objects::VolumeVoxels _storedFiberDecodeVolume;
    // Whether the cached decodes were read with a current volume (decoding
    // branches on it), part of the cache's compatibility like the target.
    mutable bool _storedFiberDecodeHasVolume = false;
    // Test seam: storedFibersShared validations answered from the store
    // position alone (fast) vs by listing heads (slow).
    mutable uint64_t _storedFiberFastValidations = 0, _storedFiberSlowValidations = 0;
    std::function<void(const char*)> _fiberReadTestStage;
    // See cachedControlSpansForFiber: keyed by fiber id, valid while the
    // fiber's save generation and the package generation match.
    struct ControlSpanCacheEntry {
        uint64_t generation = 0;
        uint64_t packageGeneration = 0;
        std::vector<ControlSpanRecord> spans;
    };
    mutable std::unordered_map<uint64_t, ControlSpanCacheEntry> _controlSpanCache;
    bool _sideStripIntersectionRunning = false;
    // One latest pending request PER SURFACE (a single global slot let a
    // busy pane's refresh silently overwrite — and permanently starve — an
    // unrelated pane's queued query). One query still runs at a time; the
    // finish epilogue starts the queued request with the smallest token
    // (FIFO across surfaces) after re-stamping it.
    std::map<std::string, SideStripIntersectionRequest>
        _pendingSideStripIntersectionRequests;
    // Surfaces with a debounced side-strip dispatch scheduled.
    std::unordered_set<std::string> _pendingSideStripQuerySurfaces;
    DatasetPicker _datasetPicker;
    bool _errorDialogsSuppressed = false;
    // Off while changed store fibers reopen: each keeps the editing state it had.
    bool _applyOpenFibersEditable = true;
    // A merge or split from its menu callback to the end of its commit; the
    // second one refuses, and deletes/renames/imports refuse meanwhile.
    bool _structuralEditInProgress = false;
    // _fiberSaveFailureCount as of the last attachment: structural edits
    // refuse to run when a save has failed since (a session may be ahead of
    // the store).
    uint64_t _fiberSaveFailureCountAtAttachment = 0;


    // Everything a merge/split needs from the menu callback, captured by
    // identity and position (never by index or iterator) because phase B
    // runs after the callback returned and after a save drain.
    struct StructuralEditCapture {
        uint64_t packageGeneration = 0;
        uint64_t attachmentSequence = 0;
        std::weak_ptr<LineAnnotationSession> session;
        std::string surfaceName;
        uint64_t sessionFiberId = 0;
        std::string sessionFileName;
        cv::Vec3d firstPoint{0.0, 0.0, 0.0};
        int firstHint = -1;
        cv::Vec3d secondPoint{0.0, 0.0, 0.0};
        int secondHint = -1;
        uint64_t farId = 0;
        std::string farFileName;
        cv::Vec3d farPoint{0.0, 0.0, 0.0};
        int farHint = -1;
        vc3d::line_annotation::FiberOptimizationMode mode =
            vc3d::line_annotation::FiberOptimizationMode::Lasagna;
        bool linkHalves = false;
        bool suppressErrors = false;
    };
    struct StructuralEditRequest {
        const char* verb = "";
        std::vector<StoredFiber> newFibers;
        std::vector<StoredFiber> originals;
        std::vector<vc3d::line_annotation::BranchRedirectSource> sources;
        std::vector<std::weak_ptr<LineAnnotationSession>> consumedSessions;
    };
    struct StructuralEditOutcome {
        bool ok = false;
        // ok, but a notification after the commit threw: views may be stale.
        std::string warning;
        std::string error;
        std::vector<std::string> writtenFileNames;
    };
    void commitFiberMerge(StructuralEditCapture capture);
    void commitFiberSplit(StructuralEditCapture capture);
    // `committed` is set the moment the disk transaction succeeded, before
    // any step that allocates, so a caller catching an exception knows
    // whether "nothing was changed" is still true.
    StructuralEditOutcome commitStructuralEdit(StructuralEditRequest request, bool* committed);
    bool structuralEditPreflight(uint64_t packageGeneration, uint64_t attachmentSequence,
                                 std::string* error);
    [[nodiscard]] bool objectStoreEditingAvailable(std::string* error) const;
    // Links two STORED control points (stored indices) of two store fibers
    // with a pending link in one checked commit: already-linked checks, both
    // refs (makeBranchRef + reciprocalBranchRef), metrics and views. The
    // error names what refused.
    std::optional<QString> linkStoredControlPoints(StoredFiber& local,
                                                   int localControlIndex,
                                                   StoredFiber& farFiber,
                                                   int farControlIndex,
                                                   bool autoLink);
    // The pair-level part of linkStoredControlPoints' checks (same fiber,
    // read-only), so an operation can refuse BEFORE it mutates anything.
    [[nodiscard]] std::optional<QString> linkPairEligibilityError(const StoredFiber& local,
                                                                  const StoredFiber& farFiber) const;
    mutable QString _lastSuppressedError;

    // Transient (in-memory only) staging state for a designated control
    // point: linking two CPs across fibers (_linkCandidate). Position is the
    // primary key; the stored index is a hint re-resolved at use time because
    // indices are remapped on save.
    struct LinkCandidate {
        uint64_t fiberId = 0;
        std::string fiberFileName;
        cv::Vec3d position{0.0, 0.0, 0.0};
        int storedControlPointIndexHint = -1;
        // Designated as an ADJACENT link candidate: the link made from it
        // ties adjacent windings (FiberBranchRef::adjacent).
        bool adjacent = false;
    };
    std::optional<LinkCandidate> _linkCandidate;

    // Private pool for line-optimization solves. Its own pool rather than the
    // global one so teardown is bounded by waitForDone() in the destructor
    // (after requesting cooperative cancellation) and so long solves cannot
    // starve the global pool's other users. Two threads: one live editing
    // session plus one merged-fiber reopt session
    // can solve concurrently; solves within one session are serialized by the
    // per-session coalescing queue.
    QThreadPool _lineSolvePool;
    // Its own thread: a publication never waits behind a running solve.
    QThreadPool _publicationPool;
};
