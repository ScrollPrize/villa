#include <vc_object_store/objects/FiberApprovalExtension.hpp>
#include <vc_object_store/Uuid.hpp>
#include <vc_reader/zarr.hpp>
#include <vc_object_store/objects/FiberJson.hpp>
#include <vc_object_store/objects/StoreReader.hpp>
#include <vc_object_store/objects/TransactionJson.hpp>
#include <vc_object_store/store/GeometryViews.hpp>
#include <vc_object_store/objects/GeometryEdits.hpp>
#include <vc_object_store/objects/GeometryIngest.hpp>
#include <vc_object_store/objects/GeometryCoordinates.hpp>
#include <vc_object_store/store/GeometryViews.hpp>
#include "BindCoordinatesPrompt.hpp"
#include "ObjectStoreRegions.hpp"
#include "ObjectStoreArtifacts.hpp"
#include <vc_object_store/geometry/Geometry.hpp>
#include "LineAnnotationController.hpp"

#include "vc/fiber_graph/ScaffoldRunMonitor.hpp"
#include <QTemporaryDir>
#include <QDateTime>
#include <QSysInfo>
#include <span>
#include <vc_reader/zarr.hpp>
#include "vc/fiber_tracer/FiberDisplay.hpp"

#include "CState.hpp"
#include "SpiralProjectInputs.hpp"
#include "FiberNameDisplay.hpp"
#include "FiberSaveBatchTracker.hpp"
#include "OpenDataLasagna.hpp"
#include "FiberLineGeometry.hpp"
#include "FiberMapAutoLink.hpp"
#include "LineAnnotationFiberLinks.hpp"
#include "LineAnnotationStructuralEdits.hpp"
#include "LineAnnotationFiberNaming.hpp"
#include "LineAnnotationGeneratedViews.hpp"
#include "LineAnnotationShiftScroll.hpp"
#include "LineAnnotationDialog.hpp"
#include "LineAnnotationNormalSource.hpp"
#include "UnifiedBrowserDialog.hpp"
#include "SurfacePanelController.hpp"
#include "VCSettings.hpp"
#include "FiberFollowService.hpp"
#include "ViewerManager.hpp"
#include "vc/core/types/VolumePkg.hpp"
#include <vc_object_store/objects/VolumeUmbilicus.hpp>
#include "vc/core/types/Volume.hpp"
#include "vc/core/util/Logging.hpp"
#include "vc/core/util/CudaSampling.hpp"
#include "vc/core/util/PlaneSurface.hpp"
#include "vc/core/util/QuadSurface.hpp"
#include "vc/core/util/Surface.hpp"
#include "vc/ui/VCCollection.hpp"
#include "vc/lasagna/Dataset.hpp"
#include "vc/lasagna/LasagnaNormalSampler.hpp"
#include "vc/lasagna/LineModel.hpp"

#include "vc/lasagna/NormalAlignment.hpp"
#include "vc/lasagna/LineOptimizer.hpp"
#include "vc/lasagna/LineViewBuilder.hpp"
#include "vc/lasagna/ProjectVolumes.hpp"
#include "vc/fiber_tracer/FiberJson.hpp"
#include "vc/fiber_tracer/FiberTrace.hpp"
#include "volume_viewers/CChunkedVolumeViewer.hpp"
#include "volume_viewers/CVolumeViewerView.hpp"
#include "volume_viewers/VolumeViewerBase.hpp"

#include <QFileDialog>
#include <QFutureWatcher>
#include <QButtonGroup>
#include <QColor>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDoubleSpinBox>
#include <QEvent>
#include <QEventLoop>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QInputDialog>
#include <QFileInfo>
#include <QKeyEvent>
#include <QLabel>
#include <QLineEdit>
#include <QMetaObject>
#include <QMessageBox>
#include <QScopedValueRollback>
#include <QPoint>
#include <QTimer>
#include <QPointF>
#include <QPushButton>
#include <QRadioButton>
#include <QScopeGuard>
#include <QShortcut>
#include <QDateTime>
#include <QSettings>
#include <QStringList>
#include <QThread>
#include <QAbstractEventDispatcher>
#include <QThreadPool>
#include <QtConcurrent/QtConcurrent>
#include <QVariant>
#include <QVBoxLayout>
#include <QWidget>

#include <algorithm>
#include <cstring>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <locale>
#include <map>
#include <numeric>
#include <sstream>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <nlohmann/json.hpp>

#include "LineAnnotationCoordinateScale.hpp"
#include "LineAnnotationOptimizationQueue.hpp"

namespace fs = std::filesystem;

struct LineAnnotationController::LineAnnotationSession {
    enum class TaskState {
        Idle,
        Running,
        Succeeded,
        Failed,
    };

    std::string surfaceName;
    std::string selectedDatasetLocation;
    std::string selectedLasagnaManifestIdentity;
    fs::path selectedManifestPath;
    std::string selectedFiberInferenceDatasetLocation;
    std::string selectedFiberManifestIdentity;
    fs::path selectedFiberInferenceManifestPath;
    // The stored object's coordinate binding and, when it was read in the open
    // volume, the mapping its session geometry is in. Snapshots carry both so
    // saves map back to the stored frame and fibers derived from this one
    // (split halves, a merge) keep its frame.
    nlohmann::json coordinateIdentity = nlohmann::json::object();
    std::optional<vc3d::line_annotation::FiberVolumeFrame> frame;
    double workingToBaseScale = 1.0;
    std::shared_ptr<vc::lasagna::LasagnaDataset> dataset;
    std::shared_ptr<vc::lasagna::LasagnaNormalSampler> normalSampler;
    bool usingFiberNormals = false;
    bool normalSamplesStale = false;
    bool inspectionFrameOnly = false;
    bool modelOnly = false;
    // A stored fiber opens view only: the editing signals of its dialog are
    // not connected, and every save and optimization path skips it, until
    // enableSessionEditing(). Opening therefore never re-solves or rewrites it.
    bool readOnly = false;
    // The store is writable and the fiber decodes, so editing can be enabled.
    bool editingAvailable = false;
    // Approval window: the fiber is never changed. Normal points are session
    // control points tagged kNormalPointTag; stretch states and normal points
    // are stored in the fiber's approval layer on every change.
    bool approvalMode = false;
    bool approvalChanged = false;
    std::string approvalRun;
    int64_t approvalGeneration = 0;
    std::vector<vc::geometry::Point> approvalLine;  // the stored line points, as stored
    std::vector<vc::objects::FiberStretch> approvalStretches;
    std::vector<char> approvalStretchCurrent;
    std::optional<std::pair<double, double>> approvalSelection;
    // The crossings last shown, in the order the window numbers them.
    std::vector<LineAnnotationController::ApprovalCrossing> approvalCrossings;
    // The relations of the opened cycle on this fiber.
    std::vector<LineAnnotationController::ApprovalCrossing> approvalCycleRelations;
    // A cycle's approval window (openCycleApproval). Its session owns no
    // fiber: it shows the stretches of `cycleParts` end to end, each the
    // line points [firstPoint, lastPoint] of an approval session of its own
    // fiber, which has no window. Point `i` of a part is point
    // `offset + i - firstPoint` of the window's line; between two parts lies
    // a gap that belongs to neither.
    struct CyclePart {
        std::shared_ptr<LineAnnotationSession> session;
        size_t firstPoint = 0, lastPoint = 0, offset = 0;
        // The fiber's strips as last built: kept while only another
        // stretch's fiber changes.
        std::shared_ptr<LineAnnotationController::SessionLineViews> views;
    };
    std::vector<CyclePart> cycleParts;
    // The window's control markers and crossings as (part, index in the
    // part's session), in the order the window numbers them.
    std::vector<std::pair<size_t, size_t>> cycleControls, cycleCrossings;
    // On a part: the session of the window that shows it.
    std::weak_ptr<LineAnnotationSession> cycleWindow;
    std::shared_ptr<vc::lasagna::LasagnaDataset> fiberInferenceDataset;
    std::shared_ptr<vc::fiber_tracer::FiberPredictionField> fiberPredictionField;
    std::string traceNormalDatasetLocation;
    double fiberTraceToBaseScale = 1.0;
    std::shared_ptr<vc::lasagna::LasagnaDataset> traceNormalDataset;
    std::shared_ptr<vc::lasagna::LasagnaNormalSampler> traceNormalSampler;
    TaskState taskState = TaskState::Idle;
    // The controller's orientation epoch when the current generated views were
    // materialized. Behind the controller's value, the views were built before
    // the umbilicus or active volume last changed and are rebuilt by the next
    // refreshStaleGeneratedViews() pass.
    int orientationEpoch = -1;
    cv::Vec3d seedPoint{0.0, 0.0, 0.0};
    std::string sourceAnnotationSurfaceName;
    vc::lasagna::LineOptimizationReport optimizationReport;
    vc::lasagna::LineModel optimizedLine;
    // These vectors are intentionally private to this translation unit. Branch
    // refs store live control-point indices plus reciprocal metadata in linked
    // fibers; after mutating either vector, call
    // syncLinkedBranchMetadataAfterFiberModification() before refreshing overlays
    // or saving.
    std::vector<vc3d::line_annotation::LineControlPoint> controlPoints;
    std::vector<LineAnnotationController::FiberBranchRef> branches;
    bool showLinkedLineOverlays = false;
    double focusedLinePosition = 0.0;
    std::optional<cv::Vec3d> focusedControlPoint;
    cv::Vec3d sourceSliceNormal{0.0, 0.0, 1.0};
    LineAnnotationController::InitialDirectionMode initialDirectionMode =
        LineAnnotationController::InitialDirectionMode::Sideways;
    std::vector<std::string> generatedSurfaceNames;
    std::string generatedLineSurfaceName;
    std::string generatedLineSideSliceName;
    std::string error;
    QPointer<QFutureWatcher<OptimizationTaskResult>> watcher;
    // Cooperative cancellation flag of the solve currently in flight (shared
    // with the worker); replaced per launch. Cancellation means INVALIDATION
    // only — teardown, package switch, pane close, quit-save supersede.
    // Edits never set it: the solve runs to completion and its result is
    // span-merged at landing (render-job model).
    std::shared_ptr<std::atomic<bool>> runningSolveCancel;
    // Solve lifecycle: single-flight, epoch-refused publication after a
    // session mutation, coalesced pending dirty spans. Pure decision object;
    // the controller drives it at edit, launch, and finish.
    vc3d::line_annotation::OptimizationCoalescingQueue solveQueue;
    // The queue epoch the in-flight solve was started in.
    uint64_t runningSolveEpoch = 0;
    // The in-flight solve covers the whole line (retrace-all or no dirty
    // set). A superseded whole-line solve must be re-requested as whole-line,
    // or a mode switch's retrace would silently shrink to the edit's spans.
    bool runningSolveFullLine = false;
    // The dirty spans the in-flight solve was launched over, kept in the
    // CURRENT control numbering (edits that renumber controls remap this
    // alongside the queue's pending set). A superseded solve re-adds them to
    // the pending union - discarding a solve must never silently drop the
    // spans it was going to fix, or their provisional geometry survives
    // until a save forces a full pass.
    std::vector<size_t> runningSolveDirtySegments;
    // Merge bookkeeping for publishing a superseded solve (render-job model:
    // edits no longer cancel the in-flight solve; its result is span-merged
    // when it lands). Maintained ONLY by handleGeneratedControlPoint; every
    // other mutation path resets the map, which downgrades the landing to
    // the discard-and-redispatch fallback.
    // - runningSolveControlMap: solve-start control index -> current index,
    //   composed with each edit's oldToNewIndices.
    // - runningSolveEditedSpans: current-numbering spans touched by edits
    //   since the solve started (independent of the queue's fullLine
    //   escalation, so multi-collapses do not disable merging).
    // - runningSolveConfigChanged: a solver-input change (extrapolation
    //   distance) landed mid-solve; the merge then keeps the current tails.
    std::optional<std::vector<size_t>> runningSolveControlMap;
    std::vector<size_t> runningSolveEditedSpans;
    bool runningSolveConfigChanged = false;
    // An armed rollback snapshot (controlPointCollapseRollback /
    // controlPointsBeforeModeChange) no longer describes an optimized state:
    // a tag edit mirrored from another pane changed its tail policy or goals,
    // or a tail distance changed. A restore then lands Unoptimized.
    bool rollbackInvalidatesOptimization = false;
    // A debounced dispatch of the queue's pending solve is scheduled.
    bool solveDispatchScheduled = false;
    // Reentrancy guard for immediate interaction publication.
    bool autoSaveScheduled = false;
    // Bumped on every optimizedLine replacement; part of the side-strip
    // query fingerprint so a landed solve (or rollback) that happens to
    // reuse the previous vector's allocation is still seen as a change.
    uint64_t lineRevision = 0;
    // The normal the views show at each line point (the strip's own), and the
    // line revision it was built for: what a normals approval stores.
    std::vector<cv::Vec3f> shownLineNormals;
    uint64_t shownLineNormalsRevision = 0;
    // A normal set in the cross view that has not been seen in rebuilt views yet.
    struct PendingNormalCheck {
        cv::Vec3d point, normal;
        uint64_t serial = 0;
        bool seenInViews = false; // confirmed in rebuilt views at least once
        int finalLooks = 0;       // final looks postponed because a re-trace was still running
    };
    std::optional<PendingNormalCheck> pendingNormalCheck;
    // A landing's epilogue holds the queue's pending request in a local
    // while it publishes and then re-dispatches it: in that window the
    // queue reads empty although work is still owed. Reported as pending.
    bool detachedPendingWork = false;
    bool deferShowUntilGenerated = false;
    uint64_t fiberId = 0;
    std::string fiberUuid = vc::objects::util::newUuid();
    std::optional<vc::objects::PinnedObject> storePin;
    std::optional<int64_t> graphCommit;
    std::optional<vc::objects::PinnedObject> runningStorePin;
    std::string fiberUsername;
    std::string fiberStartedAt;
    uint64_t fiberSequence = 0;
    std::string fiberFileName;
    std::string fiberManualHvTag;
    std::vector<std::string> fiberTags;
    double fiberWidth = 0.0;
    double fiberWidthGapFraction = vc::fiber_tracer::kDefaultFiberWidthGapFraction;
    vc::fiber_tracer::FiberDisplayField displayField;
    vc3d::line_annotation::FiberOptimizationMode fiberOptimizationMode =
        vc3d::line_annotation::kDefaultNewFiberOptimizationMode;
    vc3d::line_annotation::FiberOptimizationMode fiberOptimizationModeBeforeTask =
        vc3d::line_annotation::kDefaultNewFiberOptimizationMode;
    bool restoreFiberOptimizationModeOnFailure = false;
    // Set when a toolbar interpolation-mode switch successfully re-optimized
    // the whole line; the next saveSessionAsFiber drops the 'reviewed' tag.
    bool stripReviewedTagOnSave = false;
    bool nativeSeedTracePending = false;
    std::optional<std::vector<vc3d::line_annotation::LineControlPoint>>
        controlPointsBeforeModeChange;
    // Paired with controlPointsBeforeModeChange: applyOptimizationTaskResult
    // installs the new line and re-anchors branches before its last failure
    // exit (generated-view materialization), so a failed whole-line task must
    // restore these too or a later save writes the rolled-back control points
    // against the new line — a pair no single optimizer run produced.
    // Peer-fiber sync is deferred until past that failure exit instead of
    // being rolled back (see the sync call in applyOptimizationTaskResult).
    std::optional<vc::lasagna::LineModel> optimizedLineBeforeModeChange;
    std::optional<std::vector<LineAnnotationController::FiberBranchRef>>
        branchesBeforeModeChange;
    struct ControlPointCollapseRollback {
        std::vector<vc3d::line_annotation::LineControlPoint> controlPoints;
        vc::lasagna::LineModel optimizedLine;
        vc::lasagna::LineOptimizationReport optimizationReport;
        std::vector<LineAnnotationController::FiberBranchRef> branches;
        fs::path selectedManifestPath;
        cv::Vec3d seedPoint{0.0, 0.0, 0.0};
        double focusedLinePosition = 0.0;
        std::optional<cv::Vec3d> focusedControlPoint;
        bool lineWasOptimized = false;
        bool fiberMetricsMatchStoredFiber = false;
        SessionOptimizationState optimizationState =
            SessionOptimizationState::Unoptimized;
    };
    std::optional<ControlPointCollapseRollback> controlPointCollapseRollback;
    bool suppressFiberSave = false;
    // The fiber this session edits was deleted through the app while the
    // session stayed open. Unlike suppressFiberSave - which is also set
    // transiently (a headless save, the merge/split retirement window) -
    // this never clears: the structural-edit handlers refuse the session,
    // and the session save and the linked-peer snapshot loop skip it.
    bool fiberDeleted = false;
    bool suppressGeneratedViews = false;
    bool suppressErrorDialogs = false;
    // True once the optimizer actually ran in this session (async or the
    // synchronous save-time finalize). Gates the needs_reoptimization tag
    // strip on save: a session whose line is still the loaded placeholder
    // must keep the tag.
    bool lineWasOptimized = false;
    LineAnnotationController::SessionOptimizationState optimizationState =
        LineAnnotationController::SessionOptimizationState::Unoptimized;
    LineAnnotationController::SessionOptimizationState pendingOptimizationState =
        LineAnnotationController::SessionOptimizationState::Optimized;
    LineAnnotationController::SessionOptimizationState optimizationStateBeforeTask =
        LineAnnotationController::SessionOptimizationState::Unoptimized;
    std::optional<std::pair<double, double>> initialStripLinePositionRange;
    bool initialFitWholeLine = false;
    bool disableInitialGeneratedHoverFollow = false;
    std::function<void(LineAnnotationSession&)> optimizationSucceededCallback;
    bool fiberMetricsMatchStoredFiber = false;
};

struct LineAnnotationController::FiberMetricsTaskResult {
    bool ok = false;
    bool suppressErrorDialogs = false;
    uint64_t generation = 0;
    fs::path manifestPath;
    std::string error;
    std::vector<uint64_t> requestedFiberIds;
    std::unordered_map<uint64_t, uint64_t> requestTokens;
    std::unordered_map<uint64_t, CachedFiberAlignmentMetrics> metrics;
};

namespace {
// Every fiber (retired included, to resolve link lifecycles) at its current
// numbered version: the selection a fiber network export is pinned at.
std::vector<vc::objects::ObjectVersion> currentFiberVersions(const vc::objects::StoreReader& reader)
{
    vc::objects::ObjectSelection objects;
    objects.kind = "fiber";
    objects.includeRetired = true;
    std::vector<vc::objects::ObjectVersion> versions;
    for (const auto& record : reader.selectObjects(objects, std::vector<std::string>{})) {
        if (!record.version) throw std::runtime_error("Fiber listing without versions");
        versions.push_back(record.reference());
    }
    return versions;
}
} // namespace

namespace {

// The extent (ZYX) of the frame annotations are in: the full-resolution shape
// of the project's reference volume. Nothing when the project knows the
// volume only at a coarser level.
std::optional<std::array<std::size_t, 3>> annotationShapeZYX(const CState* state)
{
    const auto frame = state ? state->annotationVolume() : std::nullopt;
    if (!frame || !state->vpkg()) return std::nullopt;
    const auto facts = vc3d::spiral::projectVolumeFacts(*state->vpkg());
    const auto found = facts.find(frame->volume);
    return found == facts.end() ? std::nullopt : found->second.baseShapeZYX;
}

// The size of a voxel of that frame; 0 when the reference volume states none.
double annotationVoxelSizeUm(const CState* state)
{
    return state ? state->referenceVoxelSizeUm().value_or(0.0) : 0.0;
}

// Fiber control-point directions and display normals between frames.
cv::Vec3d mapDirection(const vc::objects::VolumeAffine& m, const cv::Vec3d& d)
{
    const auto r = m.mapDirection({d[0], d[1], d[2]});
    return {r[0], r[1], r[2]};
}
cv::Vec3d mapNormal(const vc::objects::VolumeAffine& m, const cv::Vec3d& n)
{
    const auto r = m.mapNormal({n[0], n[1], n[2]});
    return {r[0], r[1], r[2]};
}

// A fiber's sampled line in the frame its controls were read in.
std::vector<vc::geometry::Point> storedFiberLinePoints(
    const vc::objects::FiberView& view, const std::optional<vc3d::line_annotation::FiberVolumeFrame>& frame,
    const vc::objects::ObjectRevision* head = nullptr)
{
    auto points = view.linePoints(0, view.linePointCount());
    if (frame) for (auto& point : points) point = frame->storedToVolume.apply(point);
    return points;
}

// Link predicates shared with the save/validation helpers and the
// structural-edit planners (LineAnnotationFiberLinks.hpp).
namespace {
// A point of the current volume in the volume its annotations are kept in.
cv::Vec3d inAnnotationVolume(const vc::project::AnnotationVolume& annotation, const cv::Vec3d& point)
{
    return point / annotation.scale;
}
}  // namespace

using vc3d::line_annotation::branchDirectionsCompatible;
using vc3d::line_annotation::branchReferencesFiber;
using vc3d::line_annotation::endpointTangentFromLinePoints;
using vc3d::line_annotation::fiberErrorName;
using vc3d::line_annotation::finiteDirection;
using vc3d::line_annotation::finitePoint;
using vc3d::line_annotation::matchingStoredControlPointIndex;
using vc3d::line_annotation::normalizedOrZero;
using vc3d::line_annotation::pointsApproximatelyEqual;
using vc3d::line_annotation::nearestControlAtPoint;
using vc3d::line_annotation::storedControlPointIndexByPosition;
using vc3d::line_annotation::tangentAtLinePosition;
using vc3d::line_annotation::kNeedsReoptimizationTag;

// Arclength radius within which a placement click replaces the existing
// control(s) instead of adding one. Tied to the strip's along-line sampling
// so no control span can be created shorter than one strip column (#1484:
// such a span would be drawn stretched to a full column).
constexpr double kMinimumControlPointSpacingBaseVoxels =
    vc::lasagna::kLineViewAlongSamplingDistanceBaseVoxels;

constexpr double kLineSegmentLength = 32.0;
// Quiet window between a control-point edit and the solve it dispatches;
// rapid placement coalesces into one solve over the union of dirty spans.
constexpr int kSolveDispatchDebounceMs = 150;
// Quiet window coalescing the several overlay-rebuild-triggered side-strip
// intersection requests of one placement into a single dispatch.
constexpr int kSideStripQueryDebounceMs = 150;

using Clock = std::chrono::steady_clock;

struct InitialLineDiscretization {
    int segmentsPerSide = 1;
    double segmentLength = kLineSegmentLength;
};

InitialLineDiscretization initialLineDiscretization(int totalLengthVx)
{
    const double halfLength = std::max(1, totalLengthVx) * 0.5;
    const int segmentsPerSide = std::max(
        1, static_cast<int>(std::ceil(halfLength / kLineSegmentLength)));
    return {segmentsPerSide, halfLength / static_cast<double>(segmentsPerSide)};
}

void closeLineAnnotationDialogAfterFinalization(LineAnnotationDialog* dialog)
{
    if (!dialog) {
        return;
    }
    dialog->setCloseAfterFinalizationAllowed(true);
    QMetaObject::invokeMethod(dialog,
                              [dialog]() {
                                  dialog->close();
                              },
                              Qt::QueuedConnection);
}

struct FiberJsonPathOptions {
    fs::path path;
};

QString fiberDisplayNameFromFileName(const std::string& fileName)
{
    const QString stem = vc3d::displayStemForFiberFile(QString::fromStdString(fileName));
    return stem.isEmpty() ? QObject::tr("unsaved fiber") : stem;
}

std::string datasetEntryMenuLabel(const vc::project::Entry& entry)
{
    QString label;
    if (!vcr::zarr::isRemote(entry.location)) {
        label = QFileInfo(QString::fromStdString(entry.location)).fileName();
    }
    if (label.isEmpty()) {
        label = QString::fromStdString(entry.location);
    }
    for (const auto& tag : entry.tags) {
        if (tag.rfind("model:", 0) == 0 ||
            tag.rfind("source:", 0) == 0 ||
            tag.rfind("name:", 0) == 0) {
            label += QStringLiteral(" (%1)").arg(QString::fromStdString(tag));
            break;
        }
    }
    return label.toStdString();
}

std::optional<FiberJsonPathOptions> showFiberJsonPathDialog(QWidget* parent,
                                                            bool importMode,
                                                            const fs::path& defaultDir)
{
    QDialog dialog(parent);
    dialog.setWindowTitle(importMode
                              ? QObject::tr("Import Fibers")
                              : QObject::tr("Export Fibers"));

    auto* layout = new QVBoxLayout(&dialog);
    auto* form = new QFormLayout();

    auto* pathRow = new QWidget(&dialog);
    auto* pathLayout = new QHBoxLayout(pathRow);
    pathLayout->setContentsMargins(0, 0, 0, 0);
    auto* pathEdit = new QLineEdit(pathRow);
    pathEdit->setPlaceholderText(importMode
                                     ? QObject::tr("Folder or .json path")
                                     : QObject::tr(".json path"));
    pathLayout->addWidget(pathEdit, 1);

    auto defaultDirectory = QString::fromStdString(defaultDir.string());
    if (importMode) {
        auto* browseFileButton = new QPushButton(QObject::tr("File"), pathRow);
        auto* browseFolderButton = new QPushButton(QObject::tr("Folder"), pathRow);
        pathLayout->addWidget(browseFileButton);
        pathLayout->addWidget(browseFolderButton);
        QObject::connect(browseFileButton, &QPushButton::clicked, &dialog, [&]() {
            const QString path = QFileDialog::getOpenFileName(
                &dialog,
                QObject::tr("Import fiber JSON"),
                defaultDirectory,
                QObject::tr("JSON files (*.json);;All files (*)"));
            if (!path.isEmpty()) {
                pathEdit->setText(path);
            }
        });
        QObject::connect(browseFolderButton, &QPushButton::clicked, &dialog, [&]() {
            const QString path = QFileDialog::getExistingDirectory(
                &dialog,
                QObject::tr("Import fiber JSON folder"),
                defaultDirectory);
            if (!path.isEmpty()) {
                pathEdit->setText(path);
            }
        });
    } else {
        auto* browseButton = new QPushButton(QObject::tr("Browse"), pathRow);
        pathLayout->addWidget(browseButton);
        QObject::connect(browseButton, &QPushButton::clicked, &dialog, [&]() {
            QString path = QFileDialog::getSaveFileName(
                &dialog,
                QObject::tr("Export fiber JSON"),
                defaultDirectory,
                QObject::tr("JSON files (*.json);;All files (*)"));
            if (!path.isEmpty()) {
                if (!path.endsWith(QStringLiteral(".json"), Qt::CaseInsensitive)) {
                    path += QStringLiteral(".json");
                }
                pathEdit->setText(path);
            }
        });
    }

    form->addRow(QObject::tr("Path:"), pathRow);
    layout->addLayout(form);

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel,
                                         &dialog);
    layout->addWidget(buttons);
    QObject::connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
    QObject::connect(buttons, &QDialogButtonBox::accepted, &dialog, [&]() {
        const QString text = pathEdit->text().trimmed();
        if (text.isEmpty()) {
            QMessageBox::warning(&dialog,
                                 dialog.windowTitle(),
                                 QObject::tr("Enter a path."));
            return;
        }

        const fs::path path(text.toStdString());
        std::error_code ec;
        const bool isDirectory = fs::is_directory(path, ec);
        if (importMode) {
            ec.clear();
            const bool isRegularFile = fs::is_regular_file(path, ec);
            if (!isDirectory && !isRegularFile) {
                QMessageBox::warning(&dialog,
                                     dialog.windowTitle(),
                                     QObject::tr("Import path must be an existing folder or JSON file."));
                return;
            }
            if (!isDirectory && path.extension() != ".json") {
                QMessageBox::warning(&dialog,
                                     dialog.windowTitle(),
                                     QObject::tr("Import file must end in .json."));
                return;
            }
        } else if (path.extension() != ".json") {
            QMessageBox::warning(&dialog,
                                 dialog.windowTitle(),
                                 QObject::tr("Export path must end in .json."));
            return;
        }

        dialog.accept();
    });

    if (dialog.exec() != QDialog::Accepted) {
        return std::nullopt;
    }

    return FiberJsonPathOptions{fs::path(pathEdit->text().trimmed().toStdString())};
}

void writeJsonAtomic(const fs::path& finalPath, const nlohmann::json& root)
{
    vcr::zarr::atomicWrite(finalPath, root.dump(2) + '\n', vcr::zarr::Durability::Fsync);
}

cv::Vec3f toVec3f(const cv::Vec3d& v);

const char* sideStripProgressPhaseName(vc::fiber_tracer::FiberSideStripProgressPhase phase)
{
    switch (phase) {
    case vc::fiber_tracer::FiberSideStripProgressPhase::BuildStripTriangles:
        return "build strip triangles";
    case vc::fiber_tracer::FiberSideStripProgressPhase::BuildTriangleIndex:
        return "build triangle index";
    case vc::fiber_tracer::FiberSideStripProgressPhase::BranchLinks:
        return "branch links";
    case vc::fiber_tracer::FiberSideStripProgressPhase::FiberSegments:
        return "fiber segments";
    case vc::fiber_tracer::FiberSideStripProgressPhase::Deduplicate:
        return "deduplicate";
    default:
        return "unknown";
    }
}

void combineSideStripHash(uint64_t& seed, uint64_t value)
{
    seed ^= value + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
}

uint64_t hashSideStripDouble(double value)
{
    if (!std::isfinite(value)) {
        return 0x7ff8000000000000ULL;
    }
    return std::hash<long long>{}(
        static_cast<long long>(std::llround(value * 1000.0)));
}

void combineSideStripPointHash(uint64_t& seed, const cv::Vec3d& point)
{
    combineSideStripHash(seed, hashSideStripDouble(point[0]));
    combineSideStripHash(seed, hashSideStripDouble(point[1]));
    combineSideStripHash(seed, hashSideStripDouble(point[2]));
}

void combineSideStripPointHash(uint64_t& seed, const cv::Vec3f& point)
{
    combineSideStripHash(seed, hashSideStripDouble(point[0]));
    combineSideStripHash(seed, hashSideStripDouble(point[1]));
    combineSideStripHash(seed, hashSideStripDouble(point[2]));
}

// Hash of one fiber's query-relevant geometry, memoized alongside its
// snapshot so an unchanged fiber is never re-hashed point by point.
uint64_t sideStripFiberGeometryHash(const vc::fiber_tracer::FiberPolyline& fiber)
{
    uint64_t seed = 0x4649424552484153ULL;
    combineSideStripHash(seed, fiber.id);
    combineSideStripHash(seed, fiber.generation);
    combineSideStripHash(seed, static_cast<uint64_t>(fiber.points.size()));
    for (const auto& point : fiber.points) {
        combineSideStripPointHash(seed, point);
    }
    return seed;
}

uint64_t sideStripRequestCacheKey(
    const cv::Mat_<cv::Vec3f>& stripPoints,
    const std::vector<LineAnnotationController::SideStripFiberSnapshot>& fibers,
    const std::vector<uint64_t>& excludedFiberIds,
    const std::vector<vc::fiber_tracer::FiberSideStripLineQuery>& branchLinks)
{
    uint64_t seed = 0x5349444553545249ULL;
    combineSideStripHash(seed, static_cast<uint64_t>(stripPoints.rows));
    combineSideStripHash(seed, static_cast<uint64_t>(stripPoints.cols));
    for (int row = 0; row < stripPoints.rows; ++row) {
        for (int col = 0; col < stripPoints.cols; ++col) {
            combineSideStripPointHash(seed, stripPoints(row, col));
        }
    }
    combineSideStripHash(seed, static_cast<uint64_t>(excludedFiberIds.size()));
    for (const uint64_t fiberId : excludedFiberIds) {
        combineSideStripHash(seed, fiberId);
    }
    combineSideStripHash(seed, static_cast<uint64_t>(branchLinks.size()));
    for (const auto& link : branchLinks) {
        combineSideStripHash(seed, link.fiberId);
        combineSideStripPointHash(seed, link.point);
        combineSideStripPointHash(seed, link.direction);
        combineSideStripPointHash(seed, link.connectorStart);
    }
    combineSideStripHash(seed, static_cast<uint64_t>(fibers.size()));
    for (const auto& fiber : fibers) {
        combineSideStripHash(seed, fiber.geometryHash);
    }
    return seed;
}

double elapsedMs(Clock::time_point start, Clock::time_point end)
{
    return std::chrono::duration<double, std::milli>(end - start).count();
}

bool finitePoint(const cv::Vec3f& v)
{
    return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
}

cv::Vec3f toVec3f(const cv::Vec3d& v)
{
    return {static_cast<float>(v[0]),
            static_cast<float>(v[1]),
            static_cast<float>(v[2])};
}

cv::Vec3d toVec3d(const cv::Vec3f& v)
{
    return {static_cast<double>(v[0]),
            static_cast<double>(v[1]),
            static_cast<double>(v[2])};
}

bool approximatelyEqual(double a, double b)
{
    return std::abs(a - b) <= 1.0e-9;
}

std::optional<int> sessionControlPointIndexByPosition(
    const std::vector<vc3d::line_annotation::LineControlPoint>& controlPoints,
    const cv::Vec3d& point)
{
    if (!finitePoint(point)) {
        return std::nullopt;
    }
    for (size_t i = 0; i < controlPoints.size(); ++i) {
        if (pointsApproximatelyEqual(controlPoints[i].volumePoint, point)) {
            return static_cast<int>(i);
        }
    }
    return std::nullopt;
}

std::vector<int> storedIndexMapForSessionControls(
    const std::vector<vc3d::line_annotation::LineControlPoint>& controlPoints)
{
    std::vector<size_t> order(controlPoints.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::stable_sort(order.begin(),
                     order.end(),
                     [&controlPoints](size_t lhs, size_t rhs) {
                         return controlPoints[lhs].linePosition <
                                controlPoints[rhs].linePosition;
                     });

    std::vector<int> storedIndexForSessionIndex(controlPoints.size(), -1);
    for (size_t storedIndex = 0; storedIndex < order.size(); ++storedIndex) {
        storedIndexForSessionIndex[order[storedIndex]] = static_cast<int>(storedIndex);
    }
    return storedIndexForSessionIndex;
}

std::optional<int> storedControlPointIndexForSessionPosition(
    const std::vector<vc3d::line_annotation::LineControlPoint>& controlPoints,
    const cv::Vec3d& point)
{
    const auto sessionIndex = sessionControlPointIndexByPosition(controlPoints, point);
    if (!sessionIndex) {
        return std::nullopt;
    }
    const auto storedIndexForSessionIndex =
        storedIndexMapForSessionControls(controlPoints);
    const int storedIndex = storedIndexForSessionIndex[static_cast<size_t>(*sessionIndex)];
    if (storedIndex < 0) {
        return std::nullopt;
    }
    return storedIndex;
}

std::optional<int> matchingSessionControlPointIndex(
    const std::vector<vc3d::line_annotation::LineControlPoint>& controlPoints,
    int fallbackIndex,
    const cv::Vec3d& point)
{
    if (auto index = sessionControlPointIndexByPosition(controlPoints, point)) {
        return index;
    }
    if (fallbackIndex < 0 ||
        static_cast<size_t>(fallbackIndex) >= controlPoints.size() ||
        !pointsApproximatelyEqual(
            controlPoints[static_cast<size_t>(fallbackIndex)].volumePoint,
            point)) {
        return std::nullopt;
    }
    return fallbackIndex;
}

void addUniqueFiberId(std::vector<uint64_t>& ids, uint64_t fiberId)
{
    if (fiberId == 0 ||
        std::find(ids.begin(), ids.end(), fiberId) != ids.end()) {
        return;
    }
    ids.push_back(fiberId);
}

bool controlPointHasBranchLink(
    const std::vector<LineAnnotationController::FiberBranchRef>& branches,
    size_t controlPointIndex)
{
    return std::any_of(
        branches.begin(),
        branches.end(),
        [controlPointIndex](const LineAnnotationController::FiberBranchRef& branch) {
            return branch.controlPointIndex == static_cast<int>(controlPointIndex);
        });
}

bool branchLinkedEndpointMatches(
    const LineAnnotationController::FiberBranchRef& lhs,
    const LineAnnotationController::FiberBranchRef& rhs)
{
    return vc3d::line_annotation::sameFiberIdentity(lhs.branchFiberId, rhs.branchFiberId) &&
           lhs.branchControlPointIndex == rhs.branchControlPointIndex;
}

bool deduplicateBranchLinks(
    std::vector<LineAnnotationController::FiberBranchRef>& branches,
    uint64_t targetFiberId = 0,
    const std::string& targetFileName = {})
{
    const bool targetScoped = targetFiberId != 0 || !targetFileName.empty();
    std::vector<LineAnnotationController::FiberBranchRef> deduplicated;
    deduplicated.reserve(branches.size());
    for (auto& branch : branches) {
        if (targetScoped &&
            !branchReferencesFiber(branch, targetFiberId)) {
            deduplicated.push_back(std::move(branch));
            continue;
        }
        const auto duplicate = std::find_if(
            deduplicated.begin(), deduplicated.end(), [&branch](const auto& candidate) {
                return candidate.controlPointIndex == branch.controlPointIndex &&
                       branchLinkedEndpointMatches(candidate, branch);
            });
        if (duplicate == deduplicated.end()) {
            deduplicated.push_back(std::move(branch));
        } else {
            // Same OR as the fiber map's dedup: an adjacent ref never quietly
            // becomes an ordinary one because an ordinary duplicate came first.
            const bool adjacent = duplicate->adjacent || branch.adjacent;
            const auto combined = vc3d::line_annotation::combineReviewStates(
                duplicate->pending, duplicate->autoLink, branch.pending, branch.autoLink, adjacent);
            duplicate->pending = combined.pending;
            duplicate->adjacent = adjacent;
            duplicate->autoLink = combined.autoLink;
            vc3d::line_annotation::normalizeBranchRefReviewState(*duplicate);
        }
    }
    const bool changed = deduplicated.size() != branches.size();
    branches = std::move(deduplicated);
    return changed;
}

int controlLineIndex(const vc::lasagna::LineControlPoint& control, int maxIndex)
{
    if (control.optimizedIndex >= 0) {
        return std::clamp(control.optimizedIndex, 0, maxIndex);
    }
    if (std::isfinite(control.linePosition)) {
        return std::clamp(static_cast<int>(std::llround(control.linePosition)), 0, maxIndex);
    }
    return 0;
}

std::vector<size_t> controlPointOrder(
    const std::vector<vc3d::line_annotation::LineControlPoint>& controls)
{
    std::vector<size_t> order(controls.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::stable_sort(order.begin(), order.end(), [&controls](size_t lhs, size_t rhs) {
        return controls[lhs].linePosition < controls[rhs].linePosition;
    });
    return order;
}

std::vector<std::pair<int, int>> protectedLinePointRanges(
    const std::vector<vc3d::line_annotation::LineControlPoint>& controls,
    int linePointCount,
    std::optional<size_t> excludedOwner = std::nullopt)
{
    std::vector<std::pair<int, int>> ranges;
    if (linePointCount < 2) {
        return ranges;
    }
    const auto order = controlPointOrder(controls);
    for (size_t sortedIndex = 0; sortedIndex + 1 < order.size(); ++sortedIndex) {
        const size_t owner = order[sortedIndex];
        if (!vc3d::line_annotation::isAcceptedNativeTrace(
                controls[owner].segmentToNext) ||
            owner == excludedOwner) {
            continue;
        }
        int first = controlLineIndex(controls[owner], linePointCount - 1);
        int second = controlLineIndex(controls[order[sortedIndex + 1]], linePointCount - 1);
        if (second < first) {
            std::swap(first, second);
        }
        ranges.emplace_back(first, second);
    }
    return ranges;
}

std::vector<std::pair<int, int>> protectedControlPointSpans(
    const std::vector<vc3d::line_annotation::LineControlPoint>& controls)
{
    std::vector<std::pair<int, int>> spans;
    const auto order = controlPointOrder(controls);
    for (size_t sortedIndex = 0; sortedIndex + 1 < order.size(); ++sortedIndex) {
        const size_t owner = order[sortedIndex];
        if (vc3d::line_annotation::isAcceptedNativeTrace(
                controls[owner].segmentToNext)) {
            spans.emplace_back(static_cast<int>(owner),
                               static_cast<int>(order[sortedIndex + 1]));
        }
    }
    return spans;
}

std::optional<std::string> normalizedFiberTagInput(const QString& input, QString* error)
{
    const QString tag = input.trimmed();
    if (tag.isEmpty()) {
        if (error) {
            *error = QObject::tr("Enter a tag name.");
        }
        return std::nullopt;
    }
    return tag.toStdString();
}

void addUniqueSorted(std::vector<std::string>& values, const std::string& value)
{
    if (value.empty()) {
        return;
    }
    if (std::find(values.begin(), values.end(), value) != values.end()) {
        return;
    }
    values.push_back(value);
    std::sort(values.begin(), values.end());
}

cv::Vec3d interpolatedPointAtLinePosition(const std::vector<cv::Vec3d>& points,
                                          double linePosition)
{
    if (points.empty() || !std::isfinite(linePosition)) {
        return {0.0, 0.0, 0.0};
    }
    linePosition = std::clamp(linePosition, 0.0, static_cast<double>(points.size() - 1));
    const int lower = static_cast<int>(std::floor(linePosition));
    const int upper = std::min<int>(lower + 1, static_cast<int>(points.size()) - 1);
    const double t = linePosition - static_cast<double>(lower);
    return points[static_cast<size_t>(lower)] * (1.0 - t) +
           points[static_cast<size_t>(upper)] * t;
}

std::vector<cv::Vec3d> linePointPositions(const vc::lasagna::LineModel& line)
{
    std::vector<cv::Vec3d> points;
    points.reserve(line.points.size());
    for (const auto& point : line.points) {
        points.push_back(point.position);
    }
    return points;
}

std::vector<vc3d::line_annotation::GeneratedOverlay::ControlPointMarker>
generatedControlMarkers(
    const std::vector<vc3d::line_annotation::LineControlPoint>& controls,
    const std::vector<LineAnnotationController::FiberBranchRef>& branches = {})
{
    struct BranchLinkTarget {
        uint64_t fiberId = 0;
        int controlPointIndex = -1;
        bool pending = false;
        bool adjacent = false;
        bool autoLink = false;
    };
    std::unordered_map<size_t, std::vector<BranchLinkTarget>> branchesByControl;
    branchesByControl.reserve(branches.size());
    for (const auto& branch : branches) {
        if (branch.controlPointIndex < 0 || branch.branchFiberId == 0) {
            continue;
        }
        const size_t controlIndex = static_cast<size_t>(branch.controlPointIndex);
        if (controlIndex >= controls.size()) {
            continue;
        }
        auto& targets = branchesByControl[controlIndex];
        const auto duplicate = std::find_if(
            targets.begin(),
            targets.end(),
            [&branch](const BranchLinkTarget& target) {
                return target.fiberId == branch.branchFiberId &&
                       target.controlPointIndex == branch.branchControlPointIndex;
            });
        if (duplicate == targets.end()) {
            targets.push_back({branch.branchFiberId,
                               branch.branchControlPointIndex,
                               branch.pending,
                               branch.adjacent,
                               branch.autoLink && branch.pending && !branch.adjacent});
        } else {
            const bool adjacent = duplicate->adjacent || branch.adjacent;
            const auto combined = vc3d::line_annotation::combineReviewStates(
                duplicate->pending, duplicate->autoLink, branch.pending,
                branch.autoLink && branch.pending && !branch.adjacent, adjacent);
            duplicate->pending = combined.pending;
            duplicate->adjacent = adjacent;
            duplicate->autoLink = combined.autoLink;
        }
    }

    std::vector<vc3d::line_annotation::GeneratedOverlay::ControlPointMarker> markers;
    markers.reserve(controls.size());
    for (size_t i = 0; i < controls.size(); ++i) {
        const auto& control = controls[i];
        vc3d::line_annotation::GeneratedOverlay::ControlPointMarker marker;
        marker.point = toVec3f(control.volumePoint);
        marker.linePosition = control.linePosition;
        marker.controlIndex = i;
        marker.identity = control.identity;
        marker.direction = control.direction;
        marker.isSeed = control.isSeed;
        marker.isKollesisTermination = vc3d::line_annotation::hasControlPointTag(
            control.tags, vc3d::line_annotation::kKollesisTerminationTag);
        marker.isBreak = vc3d::line_annotation::hasControlPointTag(
            control.tags, vc3d::line_annotation::kBreakTag);
        marker.hasGapToNext = vc3d::line_annotation::spanIsGap(control.segmentToNext);
        marker.hasDamagedToNext = vc3d::line_annotation::spanIsDamaged(control.segmentToNext);
        if (control.segmentToNext) {
            marker.interpolationGoal =
                vc3d::line_annotation::segmentInterpolationGoalToString(
                    control.segmentToNext->interpGoal);
            marker.interpolationModeMarker =
                vc3d::line_annotation::segmentInterpolationModeMarker(
                    control.segmentToNext->interpMode);
        }
        if (auto it = branchesByControl.find(i); it != branchesByControl.end()) {
            std::sort(it->second.begin(),
                      it->second.end(),
                      [](const BranchLinkTarget& lhs, const BranchLinkTarget& rhs) {
                          if (lhs.fiberId != rhs.fiberId) {
                              return lhs.fiberId < rhs.fiberId;
                          }
                          return lhs.controlPointIndex < rhs.controlPointIndex;
                      });
            for (const auto& target : it->second) {
                marker.branchIds.push_back(target.fiberId);
                marker.branchLinks.push_back({target.fiberId,
                                              target.controlPointIndex,
                                              target.pending,
                                              target.adjacent,
                                              target.autoLink});
                marker.hasPendingLinks = marker.hasPendingLinks || target.pending;
                marker.hasAdjacentLinks = marker.hasAdjacentLinks || target.adjacent;
            }
            marker.hasAutoPendingLinks =
                vc3d::line_annotation::autoPendingMarker(marker.branchLinks);
            marker.branchIds.erase(std::unique(marker.branchIds.begin(), marker.branchIds.end()),
                                   marker.branchIds.end());
            marker.hasBranches = !marker.branchLinks.empty();
        }
        markers.push_back(std::move(marker));
    }
    return markers;
}

void remapBranchControlPointIndices(
    const std::vector<vc3d::line_annotation::LineControlPoint>& oldControls,
    const std::vector<vc3d::line_annotation::LineControlPoint>& newControls,
    std::vector<LineAnnotationController::FiberBranchRef>& branches)
{
    if (branches.empty()) {
        return;
    }

    constexpr double kMaxMatchDistanceSq = 1.0e-6;
    for (auto& branch : branches) {
        if (branch.controlPointIndex < 0 ||
            static_cast<size_t>(branch.controlPointIndex) >= oldControls.size()) {
            branch.controlPointIndex = -1;
            continue;
        }

        const cv::Vec3d oldPoint = oldControls[static_cast<size_t>(branch.controlPointIndex)].volumePoint;
        int bestIndex = -1;
        double bestDistanceSq = std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < newControls.size(); ++i) {
            const cv::Vec3d delta = newControls[i].volumePoint - oldPoint;
            const double distanceSq = delta.dot(delta);
            if (distanceSq < bestDistanceSq) {
                bestDistanceSq = distanceSq;
                bestIndex = static_cast<int>(i);
            }
        }
        branch.controlPointIndex = bestDistanceSq <= kMaxMatchDistanceSq ? bestIndex : -1;
    }
    branches.erase(std::remove_if(branches.begin(),
                                  branches.end(),
                                  [](const LineAnnotationController::FiberBranchRef& branch) {
                                      return branch.controlPointIndex < 0;
                                  }),
                   branches.end());
}

void remapCollapsedBranchControlPointIndices(
    const std::vector<size_t>& oldToNewIndices,
    std::vector<LineAnnotationController::FiberBranchRef>& branches)
{
    for (auto& branch : branches) {
        if (branch.controlPointIndex < 0 ||
            static_cast<size_t>(branch.controlPointIndex) >= oldToNewIndices.size()) {
            branch.controlPointIndex = -1;
            continue;
        }
        branch.controlPointIndex = static_cast<int>(
            oldToNewIndices[static_cast<size_t>(branch.controlPointIndex)]);
    }
    branches.erase(
        std::remove_if(branches.begin(), branches.end(), [](const auto& branch) {
            return branch.controlPointIndex < 0;
        }),
        branches.end());

    deduplicateBranchLinks(branches);
}

std::vector<cv::Vec3f> generatedLinePoints(const std::vector<cv::Vec3d>& points)
{
    std::vector<cv::Vec3f> converted;
    converted.reserve(points.size());
    for (const auto& point : points) {
        converted.push_back(toVec3f(point));
    }
    return converted;
}

nlohmann::json pointToJson(const cv::Vec3d& point)
{
    return nlohmann::json::array({point[0], point[1], point[2]});
}

nlohmann::json controlsToJson(
    const std::vector<vc3d::line_annotation::LineControlPoint>& controls)
{
    nlohmann::json array = nlohmann::json::array();
    for (const auto& control : controls) {
        array.push_back({
            {"line_position", control.linePosition},
            {"optimized_index", control.optimizedIndex},
            {"is_seed", control.isSeed},
            {"xyz", pointToJson(control.volumePoint)},
        });
    }
    return array;
}

nlohmann::json linePointsToJson(const vc::lasagna::LineModel& line)
{
    nlohmann::json array = nlohmann::json::array();
    for (const auto& point : line.points) {
        array.push_back(pointToJson(point.position));
    }
    return array;
}

std::string sanitizedEventName(std::string event)
{
    for (char& ch : event) {
        if (!std::isalnum(static_cast<unsigned char>(ch)) && ch != '_') {
            ch = '_';
        }
    }
    return event.empty() ? "event" : event;
}

void writeLineDebugJson(const std::string& eventName,
                        const std::vector<vc3d::line_annotation::LineControlPoint>& controls,
                        const vc::lasagna::LineModel& line,
                        const vc::lasagna::LineOptimizationReport* report = nullptr)
{
    // Gate before any serialization: with the debug dir unset (the default),
    // this must cost nothing - the callers sit on the interactive edit path.
    const char* debugDir = std::getenv("VC3D_LINE_DEBUG_DIR");
    if (!debugDir || *debugDir == '\0') {
        return;
    }
    const nlohmann::json linePoints = linePointsToJson(line);

    static std::atomic<int> sequence{0};
    const int id = sequence.fetch_add(1, std::memory_order_relaxed) + 1;

    std::error_code ec;
    fs::create_directories(debugDir, ec);
    if (ec) {
        Logger()->warn("Could not create VC3D_LINE_DEBUG_DIR {}: {}", debugDir, ec.message());
        return;
    }

    nlohmann::json root;
    root["event"] = eventName;
    root["control_points"] = controlsToJson(controls);
    root["line_points"] = linePoints;
    if (report) {
        root["optimization_report"] = {
            {"initial_cost", report->initialCost},
            {"final_cost", report->finalCost},
            {"iterations", report->iterations},
            {"valid_normal_samples", report->validNormalSamples},
            {"invalid_normal_samples", report->invalidNormalSamples},
            {"converged", report->converged},
            {"normal_prefetch_calls", report->normalPrefetchCalls},
            {"ceres_solve_ms", report->ceresSolveMs},
            {"normal_materialize_ms", report->normalMaterializeMs},
            {"total_ms", report->totalMs},
            {"message", report->message},
        };
        root["optimization_report"]["losses"] = nlohmann::json::array();
        for (const auto& loss : report->finalLosses) {
            root["optimization_report"]["losses"].push_back({
                {"name", loss.name},
                {"weight", loss.weight},
                {"residuals", loss.residuals},
                {"raw_cost", loss.rawCost},
                {"weighted_cost", loss.weightedCost},
            });
        }
    }

    std::ostringstream fileName;
    fileName.imbue(std::locale::classic());
    fileName << "line_edit_" << std::setw(4) << std::setfill('0') << id
             << '_' << sanitizedEventName(eventName) << ".json";
    const fs::path path = fs::path(debugDir) / fileName.str();
    std::ofstream output(path);
    if (!output.good()) {
        Logger()->warn("Could not write line debug JSON {}", path.string());
        return;
    }
    output << root.dump(2) << '\n';
}

cv::Vec3d initialTangentForMode(
    LineAnnotationController::InitialDirectionMode mode,
    const cv::Vec3d& sourceSliceNormal,
    const vc::lasagna::NormalSample& seedNormal)
{
    const cv::Vec3d sliceNormal = normalizedOrZero(sourceSliceNormal);
    const cv::Vec3d gtNormal = seedNormal.valid
        ? normalizedOrZero(seedNormal.normal)
        : cv::Vec3d{0.0, 0.0, 0.0};

    if (!finiteDirection(sliceNormal) || !finiteDirection(gtNormal)) {
        return {0.0, 0.0, 0.0};
    }

    if (mode == LineAnnotationController::InitialDirectionMode::ZInOut) {
        return normalizedOrZero(sliceNormal - gtNormal * sliceNormal.dot(gtNormal));
    }
    return normalizedOrZero(sliceNormal.cross(gtNormal));
}

LineAnnotationController::OptimizationTaskResult optimizeLineWithSampler(
    fs::path manifestPath,
    std::vector<vc3d::line_annotation::LineControlPoint> controlPoints,
    std::vector<cv::Vec3d> initialLinePoints,
    cv::Vec3d sourceSliceNormal,
    LineAnnotationController::InitialDirectionMode directionMode,
    int initialCenterlineLengthVx,
    bool forceFullOptimization,
    int activeStart,
    int activeEnd,
    const vc::lasagna::NormalSampler& sampler,
    double rayTailDistanceBaseVoxels,
    const std::atomic<bool>* cancelFlag = nullptr);

// rayTailDistanceBaseVoxels: the straight-ray length for open tails past a
// lone break or a kollesis end (OpenTailPolicy), applied to the result.
LineAnnotationController::OptimizationTaskResult optimizeLineFromManifest(
    fs::path manifestPath,
    double workingToBaseScale,
    std::vector<vc3d::line_annotation::LineControlPoint> controlPoints,
    std::vector<cv::Vec3d> initialLinePoints,
    cv::Vec3d sourceSliceNormal,
    LineAnnotationController::InitialDirectionMode directionMode,
    int initialCenterlineLengthVx,
    bool forceFullOptimization,
    int activeStart,
    int activeEnd,
    double rayTailDistanceBaseVoxels,
    const std::atomic<bool>* cancelFlag = nullptr)
{
    vc::lasagna::LasagnaDataset dataset =
        vc::lasagna::LasagnaDataset::open(
            manifestPath, {workingToBaseScale});
    vc::lasagna::LasagnaNormalSampler sampler(dataset);
    return optimizeLineWithSampler(std::move(manifestPath),
                                   std::move(controlPoints),
                                   std::move(initialLinePoints),
                                   sourceSliceNormal,
                                   directionMode,
                                   initialCenterlineLengthVx,
                                   forceFullOptimization,
                                   activeStart,
                                   activeEnd,
                                   sampler,
                                   rayTailDistanceBaseVoxels,
                                   cancelFlag);
}

LineAnnotationController::OptimizationTaskResult optimizeLineWithSampler(
    fs::path manifestPath,
    std::vector<vc3d::line_annotation::LineControlPoint> controlPoints,
    std::vector<cv::Vec3d> initialLinePoints,
    cv::Vec3d sourceSliceNormal,
    LineAnnotationController::InitialDirectionMode directionMode,
    int initialCenterlineLengthVx,
    bool forceFullOptimization,
    int activeStart,
    int activeEnd,
    const vc::lasagna::NormalSampler& sampler,
    double rayTailDistanceBaseVoxels,
    const std::atomic<bool>* cancelFlag)
{
    LineAnnotationController::OptimizationTaskResult task;
    task.manifestPath = std::move(manifestPath);
    task.controlPoints = std::move(controlPoints);
    if (!task.controlPoints.empty()) {
        const auto seedIt = std::find_if(task.controlPoints.begin(),
                                         task.controlPoints.end(),
                                         [](const vc::lasagna::LineControlPoint& control) {
                                             return control.isSeed;
                                         });
        task.seedPoint = (seedIt == task.controlPoints.end()
            ? task.controlPoints.front()
            : *seedIt).volumePoint;
    }
    task.sourceSliceNormal = sourceSliceNormal;
    task.initialDirectionMode = directionMode;
    task.eventName = initialLinePoints.empty()
        ? "seed"
        : (forceFullOptimization ? "full_reinit_reopt" : "control_optimization");
    try {
        vc::lasagna::LineOptimizer optimizer(sampler);
        vc::lasagna::LineOptimizationConfig config;
        const auto discretization = initialLineDiscretization(initialCenterlineLengthVx);
        config.segmentsPerSide = discretization.segmentsPerSide;
        config.segmentLength = discretization.segmentLength;
        config.straightnessWeight = 0.1;
        config.tangentStraightnessWeight = 5.0;
        config.samplesPerSegment = 1;
        config.maxIterations = 1000;
        config.differentiableNormalSampling = true;
        config.printSolverProgress = false;
        config.cancelFlag = cancelFlag;
        const auto throwIfCancelled = [cancelFlag] {
            if (cancelFlag && cancelFlag->load(std::memory_order_relaxed)) {
                throw vc::lasagna::LineOptimizationCancelled();
            }
        };
        throwIfCancelled();
        config.initialTangent = initialTangentForMode(
            directionMode,
            sourceSliceNormal,
            sampler.sampleNormal(task.seedPoint));
        config.useInitialTangent = finiteDirection(config.initialTangent);
        config.tangentGuideVector = normalizedOrZero(sourceSliceNormal);
        config.tangentGuideWeight = 1.0;
        config.tangentGuideMode = directionMode == LineAnnotationController::InitialDirectionMode::ZInOut
            ? vc::lasagna::LineOptimizationConfig::TangentGuideMode::ProjectVectorOntoTangentPlane
            : vc::lasagna::LineOptimizationConfig::TangentGuideMode::CrossVectorWithNormal;
        // The optimizer's own control index map, where a branch reports one
        // (the reinit does); otherwise the outer vertices are resolved on
        // the result with a direction-aware nearest scan.
        std::optional<std::vector<int>> optimizerControlIndices;
        bool optimizerIndicesInLineOrder = false;
        if (forceFullOptimization && initialLinePoints.size() >= 2 && task.controlPoints.size() >= 2) {
            std::vector<int> fixedIndices;
            fixedIndices.reserve(task.controlPoints.size());
            int displayFrameAnchorIndex = static_cast<int>(initialLinePoints.size() / 2);
            for (const auto& control : task.controlPoints) {
                if (!std::isfinite(control.linePosition)) {
                    continue;
                }
                const int index = std::clamp(static_cast<int>(std::llround(control.linePosition)),
                                             0,
                                             static_cast<int>(initialLinePoints.size()) - 1);
                fixedIndices.push_back(index);
                if (control.isSeed) {
                    displayFrameAnchorIndex = index;
                }
            }
            auto reinitialized =
                optimizer.reinitializeAndOptimizeExistingLine(std::move(initialLinePoints),
                                                              vc3d::line_annotation::optimizerControlPoints(
                                                                  task.controlPoints),
                                                              std::move(fixedIndices),
                                                              displayFrameAnchorIndex,
                                                              config,
                                                              protectedControlPointSpans(
                                                                  task.controlPoints));
            if (reinitialized.failed) {
                task.ok = false;
                task.error = reinitialized.failureReason;
                return task;
            }
            if (reinitialized.fixedPointIndices.size() == task.controlPoints.size()) {
                // Reported in LINE order (the reinit sorts its controls);
                // mapped back to the task's control slots below.
                optimizerControlIndices = reinitialized.fixedPointIndices;
                optimizerIndicesInLineOrder = true;
            }
            task.result = std::move(reinitialized.optimization);
        } else if (!forceFullOptimization && initialLinePoints.size() >= 2) {
            std::vector<int> fixedIndices;
            fixedIndices.reserve(task.controlPoints.size());
            int displayFrameAnchorIndex = static_cast<int>(initialLinePoints.size() / 2);
            for (const auto& control : task.controlPoints) {
                if (!std::isfinite(control.linePosition)) {
                    continue;
                }
                const int index = std::clamp(static_cast<int>(std::llround(control.linePosition)),
                                             0,
                                             static_cast<int>(initialLinePoints.size()) - 1);
                initialLinePoints[static_cast<size_t>(index)] = control.volumePoint;
                fixedIndices.push_back(index);
                if (control.isSeed) {
                    displayFrameAnchorIndex = index;
                }
            }
            const bool hasLocalRange = activeStart >= 0 && activeEnd >= activeStart;
            const std::string candidateName = !hasLocalRange
                ? "existing-line+global"
                : "existing-line+local";
            const int initialPointCount = static_cast<int>(initialLinePoints.size());
            // The existing-line optimizer keeps these indices (the control
            // positions were written onto the line at them above).
            if (fixedIndices.size() == task.controlPoints.size()) {
                optimizerControlIndices = fixedIndices;
            }
            task.result = optimizer.optimizeExistingLine(std::move(initialLinePoints),
                                                         std::move(fixedIndices),
                                                         displayFrameAnchorIndex,
                                                         config,
                                                         activeStart,
                                                         activeEnd,
                                                         candidateName,
                                                         protectedLinePointRanges(
                                                             task.controlPoints,
                                                             initialPointCount));
        } else {
            task.result = optimizer.optimizeFromControlPoints(
                vc3d::line_annotation::optimizerControlPoints(task.controlPoints), config);
        }
        // Open tails past a lone break or a kollesis end are straight rays
        // whatever produced the line. The controls' vertices come from the
        // optimizer's index map when it reports one, else from a nearest
        // scan that resolves the head to the FIRST and the tail to the LAST
        // candidate (a line that revisits its own coordinates must not lose
        // controlled vertices to the wrong visit); the landing re-resolves
        // every control the same way.
        const auto tailPolicy =
            vc3d::line_annotation::openTailPolicyForControls(task.controlPoints);
        if (tailPolicy.any() && task.result.line.points.size() >= 2) {
            throwIfCancelled();
            std::vector<size_t> order(task.controlPoints.size());
            std::iota(order.begin(), order.end(), size_t{0});
            std::stable_sort(order.begin(), order.end(), [&task](size_t a, size_t b) {
                return task.controlPoints[a].linePosition < task.controlPoints[b].linePosition;
            });
            std::vector<cv::Vec3d> resultPoints;
            resultPoints.reserve(task.result.line.points.size());
            for (const auto& point : task.result.line.points) {
                resultPoints.push_back(point.position);
            }
            std::vector<int> resolved(task.controlPoints.size(), 0);
            if (optimizerControlIndices && optimizerIndicesInLineOrder) {
                for (size_t rank = 0; rank < order.size(); ++rank) {
                    resolved[order[rank]] = (*optimizerControlIndices)[rank];
                }
            } else if (optimizerControlIndices) {
                resolved = *optimizerControlIndices;
            } else {
                // Only the seed branch (one fresh control): the optimizer
                // anchors its line at the seed, authoritative when that
                // index names the seed vertex; else the first match.
                const int anchor = task.result.line.displayFrameAnchorIndex;
                for (size_t rank = 0; rank < order.size(); ++rank) {
                    const size_t i = order[rank];
                    const bool anchorIsControl = order.size() == 1 && anchor >= 0 &&
                        anchor < static_cast<int>(resultPoints.size()) &&
                        pointsApproximatelyEqual(resultPoints[static_cast<size_t>(anchor)],
                                                 task.controlPoints[i].volumePoint);
                    resolved[i] = anchorIsControl
                        ? anchor
                        : static_cast<int>(vc3d::line_annotation::nearestLineIndex(
                              resultPoints, task.controlPoints[i].volumePoint,
                              order.size() > 1 && rank + 1 == order.size()
                                  ? vc3d::line_annotation::NearestTie::Last
                                  : vc3d::line_annotation::NearestTie::First));
                }
            }
            const auto& head = task.controlPoints[order.front()];
            const auto& tail = task.controlPoints[order.back()];
            const int shift = vc3d::line_annotation::replaceRayTails(
                task.result.line,
                resolved[order.front()],
                resolved[order.back()],
                tailPolicy,
                head.direction,
                tail.direction,
                rayTailDistanceBaseVoxels,
                std::max(0.1, config.segmentLength),
                &sampler);
            for (size_t i = 0; i < task.controlPoints.size(); ++i) {
                task.controlPoints[i].optimizedIndex = resolved[i] + shift;
                task.controlPoints[i].linePosition = static_cast<double>(resolved[i] + shift);
            }
            task.result.report.message += "\nray_extrapolations=" +
                std::to_string(int(tailPolicy.headRay) + int(tailPolicy.tailRay));
        }
        // Unconditional: the optimizer's own post-processing (final normal
        // sampling, loss evaluation) has no checkpoint of its own.
        throwIfCancelled();
        task.ok = true;
    } catch (const std::exception& ex) {
        task.ok = false;
        task.error = ex.what();
    } catch (...) {
        task.ok = false;
        task.error = "Unknown Lasagna line optimization error.";
    }
    return task;
}

// The persisted ray length for paths without a dialog (headless solves, the
// legacy wrappers); the dialog's applied value wins when there is one.
int breakExtrapolationDistanceVxFromSettings()
{
    QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
    return vc3d::settings::line_annotation::breakExtrapolationDistanceVx(settings);
}

void applyFocusBoundsToOptimizationTask(
    LineAnnotationController::OptimizationTaskResult& task)
{
    if (!task.ok || !task.focusBoundsBase || task.focusBoundsApplied) {
        return;
    }
    try {
        vc3d::line_annotation::constrainLineOpenTailsToBounds(
            task.result.line, task.controlPoints, *task.focusBoundsBase);
        task.focusBoundsApplied = true;
    } catch (const std::exception& ex) {
        task.ok = false;
        task.error = std::string("Could not apply focus bounding box: ") + ex.what();
    }
}

} // namespace

std::vector<vc3d::line_annotation::GeneratedOverlay::BranchLinkMarker>
LineAnnotationController::generatedBranchLinkMarkers(const std::vector<LineAnnotationController::FiberBranchRef>& branches) const
{
    std::vector<vc3d::line_annotation::GeneratedOverlay::BranchLinkMarker> markers;
    markers.reserve(branches.size());
    for (const auto& branch : branches) {
        // A peer outside the volume has its position in another frame.
        if (!branch.branchInVolume) continue;
        if (!finitePoint(branch.controlPointPosition) ||
            !finitePoint(branch.branchControlPointPosition) ||
            !finiteDirection(branch.controlPointDirection) ||
            !finiteDirection(branch.branchControlPointDirection)) {
            continue;
        }
        vc3d::line_annotation::GeneratedOverlay::BranchLinkMarker marker;
        marker.linkedFiberId = branch.branchFiberId;
        marker.localControlPoint = toVec3f(branch.controlPointPosition);
        marker.linkedControlPoint = toVec3f(branch.branchControlPointPosition);
        marker.localDirection = toVec3f(normalizedOrZero(branch.controlPointDirection));
        marker.planePoint = marker.linkedControlPoint;
        marker.estimated = false;
        markers.push_back(marker);
    }
    return markers;
}

LineAnnotationController::LineAnnotationController(CState* state,
                                                   ViewerManager* viewerManager,
                                                   QWidget* parentWidget,
                                                   QObject* parent)
    : QObject(parent)
    , _state(state)
    , _viewerManager(viewerManager)
    , _parentWidget(parentWidget)
    , _datasetPicker([this](QWidget* parent, const fs::path& startDir) {
        return pickDataset(parent, startDir);
    })
{
    _publicationPool.setMaxThreadCount(1);
    _lineSolvePool.setMaxThreadCount(2);
    // Background work must not compete with interactive rendering at normal
    // OS priority (review guidance: run it low, publish late results).
    _lineSolvePool.setThreadPriority(QThread::LowPriority);
    if (_state) {
        connect(_state, &CState::objectStoreChanged, this, [this](const vc::objects::StoreSessionEvent& event) {
            if (event.kind == vc::objects::StoreSessionEvent::Kind::Attached || event.kind == vc::objects::StoreSessionEvent::Kind::Detached) {
                // Only an attachment this controller reads (the fiber or
                // umbilicus store, before or after) resets it; attaching or
                // detaching an unrelated or preview store does not.
                if (event.attachment == _observedFiberStore || event.attachment == _observedUmbilicusStore ||
                    observedStoreRoutesChanged())
                    onVolumePackageChanged({});
                return;
            }
            if (event.attachment != _state->storeFor("fiber")) return;
            if (_publication) {
                // Its own commit may arrive before its install: applied after.
                _eventsDuringPublication.push_back(event);
                return;
            }
            handleFiberStoreCommitEvent(event);
        });
        connect(_state,
                &CState::surfaceChanged,
                this,
                &LineAnnotationController::onSurfaceChanged);
        connect(_state,
                &CState::vpkgChanged,
                this,
                &LineAnnotationController::onVolumePackageChanged);
        connect(_state, &CState::storeRoutesChanged, this, [this]() {
            if (observedStoreRoutesChanged()) onVolumePackageChanged({});
        });
        // Both handlers only bump counters and queue one coalesced refresh; the
        // actual reload happens at the cache choke point when a stale view is
        // rebuilt, so neither handler touches the filesystem itself.
        connect(_state,
                &CState::volumeChanged,
                this,
                [this](const std::shared_ptr<Volume>& volume,
                       const std::string&) {
                    // CState re-emits for a reselection of the current volume
                    // (package UI refreshes do this); only an actual switch
                    // changes what views were built from. Guarded here rather
                    // than in CState, whose other consumers may rely on the
                    // re-emission. Cleared on package change, since two
                    // projects can name a volume identically.
                    if (!_lastVolumeChanged.expired() && _lastVolumeChanged.lock() == volume) {
                        return;
                    }
                    _lastVolumeChanged = volume;
                    onActiveVolumeChanged();
                });
        // Without this an attach or detach would not reach normal orientation
        // until the project was reopened, since the resolved umbilicus is cached.
        // Dropping the cache alone is not enough either: nothing re-applies
        // normals to surfaces already built, so the attach would report success
        // while every open strip kept its old orientation — told it worked, and
        // nothing visibly changes.
        connect(_state, &CState::umbilicusChanged, this, [this]() {
            ++_umbilicusGeneration;
            ++_orientationEpoch;
            invalidateScrollUmbilicus();
            publishUmbilicusNotice();
            scheduleStaleViewRefresh();
        });
    }
}

LineAnnotationController::~LineAnnotationController()
{
    invalidateSideStripQueries();
    // A running publication is installed (the saves below start from its
    // result); what was queued behind it is not run during teardown.
    _afterPublication.clear();
    _deferredControlEdits.clear();
    joinPublication();
    _afterPublication.clear();
    _eventsDuringPublication.clear();
    // Windows closed behind that publication: their close saves, now.
    for (const auto& surfaceName : std::exchange(_closingSurfaces, {})) cleanupSurfaceName(surfaceName);
    // A publication whose stored commit the store still does not confirm is
    // let go: its worker would otherwise retry past this object's lifetime.
    if (!joinPublication()) abandonPublication();
    _afterPublication.clear();
    flushAllPendingSessionAutoSaves();
    waitForFiberSaves();
    // Bounded teardown of in-flight line solves: request cooperative
    // cancellation on every session, then drain the private pool. The Ceres
    // iteration callback honors the flag within one iteration; the native
    // tracer has no cancellation point, so this can still block for one
    // trace segment at worst.
    for (auto& pane : _panes) {
        if (!pane.session) {
            continue;
        }
        pane.session->solveQueue.shutdown();
        if (pane.session->runningSolveCancel) {
            pane.session->runningSolveCancel->store(true);
        }
    }
    _lineSolvePool.waitForDone();
}

bool LineAnnotationController::confirmFiberOptimizationModeChange(
    const LineAnnotationSession& session,
    vc3d::line_annotation::FiberOptimizationMode requestedMode)
{
    if (session.suppressErrorDialogs || _errorDialogsSuppressed) {
        // Agent-driven flows are deliberate scripted actions; the 'reviewed'
        // tag is still stripped on the save that follows, so the new
        // geometry does not inherit the old human verdict.
        return true;
    }
    const bool toNative = requestedMode ==
        vc3d::line_annotation::FiberOptimizationMode::NativeFiberTrace3d;
    QMessageBox prompt(_parentWidget.data());
    prompt.setIcon(QMessageBox::Warning);
    prompt.setWindowTitle(tr("Change interpolation mode"));
    if (toNative) {
        prompt.setText(
            tr("Switching to the Fiber model re-traces every global-goal "
               "span with model predictions and overwrites the current "
               "line."));
    } else {
        prompt.setText(
            tr("Switching to Lasagna re-fits every global-goal span and "
               "overwrites the traced line."));
    }
    prompt.setInformativeText(
        tr("If the fiber is tagged 'reviewed', the tag is removed when the "
           "re-optimized line is saved; re-tag it after inspecting the new "
           "geometry."));
    auto* proceedButton =
        prompt.addButton(tr("Re-optimize"), QMessageBox::AcceptRole);
    prompt.addButton(QMessageBox::Cancel);
    prompt.setDefaultButton(QMessageBox::Cancel);
    prompt.exec();
    return prompt.clickedButton() == proceedButton;
}

std::optional<vc3d::line_annotation::FiberOptimizationMode>
LineAnnotationController::pickMergeOptimizationMode(
    const LineAnnotationSession& session,
    vc3d::line_annotation::FiberOptimizationMode clickedMode,
    vc3d::line_annotation::FiberOptimizationMode candidateMode)
{
    if (clickedMode == candidateMode) {
        return clickedMode;
    }
    if (session.suppressErrorDialogs || _errorDialogsSuppressed) {
        // Agent-driven flows cannot answer modals; the clicked fiber's mode
        // is the deterministic default.
        return clickedMode;
    }
    const auto modeLabel =
        [](vc3d::line_annotation::FiberOptimizationMode mode) {
            return mode ==
                    vc3d::line_annotation::FiberOptimizationMode::NativeFiberTrace3d
                ? tr("Fiber model")
                : tr("Lasagna");
        };
    QMessageBox prompt(_parentWidget.data());
    prompt.setIcon(QMessageBox::Question);
    prompt.setWindowTitle(tr("Merge with different modes"));
    prompt.setText(tr("The two fibers use different interpolation modes. "
                      "The merged fiber will be re-optimized under the "
                      "chosen mode."));
    auto* clickedButton =
        prompt.addButton(tr("Keep %1 (this fiber)").arg(modeLabel(clickedMode)),
                         QMessageBox::AcceptRole);
    auto* candidateButton =
        prompt.addButton(tr("Keep %1 (candidate)").arg(modeLabel(candidateMode)),
                         QMessageBox::AcceptRole);
    prompt.addButton(QMessageBox::Cancel);
    prompt.setDefaultButton(clickedButton);
    prompt.exec();
    if (prompt.clickedButton() == clickedButton) {
        return clickedMode;
    }
    if (prompt.clickedButton() == candidateButton) {
        return candidateMode;
    }
    return std::nullopt;
}

void LineAnnotationController::setVolumeSelectorFactory(VolumeSelectorFactory factory)
{
    _volumeSelectorFactory = std::move(factory);
}

void LineAnnotationController::setSurfacePanel(SurfacePanelController* panel)
{
    _surfacePanel = panel;
}

bool LineAnnotationController::canLaunchFromViewer(const CChunkedVolumeViewer* viewer) const
{
    return _state && _state->storeFor("fiber") && viewerSupportsLaunch(viewer);
}

bool LineAnnotationController::viewerSupportsLaunch(const CChunkedVolumeViewer* viewer) const
{
    if (!viewer || !_state || !_viewerManager) {
        return false;
    }
    auto* surface = viewer->currentSurface();
    if (dynamic_cast<PlaneSurface*>(surface)) {
        return true;
    }
    if (!dynamic_cast<QuadSurface*>(surface)) {
        return false;
    }
    const std::string surfaceName = viewer->surfName();
    if (surfaceName == "segmentation" || surfaceName.rfind("line-", 0) == 0) {
        return true;
    }
    return std::any_of(_panes.begin(),
                       _panes.end(),
                       [&surfaceName](const PaneRecord& pane) {
                           return pane.session &&
                                  std::find(pane.session->generatedSurfaceNames.begin(),
                                            pane.session->generatedSurfaceNames.end(),
                                            surfaceName) !=
                                      pane.session->generatedSurfaceNames.end();
                       });
}

void LineAnnotationController::launchFromViewerAtPoint(CChunkedVolumeViewer* viewer,
                                                       const QPointF& scenePoint,
                                                       bool replaceOwningAnnotation,
                                                       bool modelOnly)
{
    if (!viewerSupportsLaunch(viewer)) {
        return;
    }
    if (!_state->storeFor("fiber")) {
        showError(tr("No fiber store is available. Check the project store loading error, "
                     "or select a store under File > Stores > Show Fibers From."));
        return;
    }

    const auto sample = viewer->sampleSceneVolume(scenePoint);
    if (!sample) {
        return;
    }
    if (!placementAllowedByFocusBounds(toVec3d(sample->position), false)) {
        return;
    }
    cv::Vec3f normal = sample->normal;
    if (!std::isfinite(normal[0]) ||
        !std::isfinite(normal[1]) ||
        !std::isfinite(normal[2]) ||
        cv::norm(normal) <= 0.0f) {
        normal = {0.0f, 0.0f, 1.0f};
    }
    normal *= 1.0f / cv::norm(normal);

    (void)replaceOwningAnnotation;

    auto surfaceName = nextSurfaceName();
    CChunkedVolumeViewer::CameraState camera;
    auto sourceSurface = std::make_shared<PlaneSurface>(sample->position, normal);
    auto session = std::make_shared<LineAnnotationSession>();
    session->modelOnly = modelOnly;
    const auto volume = _state ? _state->currentVolume() : nullptr;
    if (!volume) {
        showError(tr("Creating a fiber requires an active volume."));
        return;
    }
    if (!launchSession(SourceKind::Plane,
                       surfaceName,
                       std::move(sourceSurface),
                       camera,
                       cv::Vec3d{normal[0], normal[1], normal[2]},
                       session,
                       !modelOnly)) {
        return;
    }
    handleLineSeed(surfaceName, sample->position, InitialDirectionMode::ZInOut);
}

bool LineAnnotationController::prepareForUserFacingLineAnnotationOpen(
    const std::function<bool()>& stillValid,
    const std::function<bool(const LineAnnotationSession&)>& only)
{
    const QPointer<LineAnnotationController> alive(this);
    // A window closed moments ago may still be storing its session (in the
    // background, or queued behind a save): what opens next must read that,
    // not the fiber as it was before.
    if (!settleClosedPanes()) {
        if (alive)
            showError(tr("A closed fiber is still being saved: the object store has not confirmed its previous save. "
                         "Try again in a moment."));
        return false;
    }
    if (!alive) return false;
    struct DialogRecord {
        std::string surfaceName;
        QPointer<LineAnnotationDialog> dialog;
        std::shared_ptr<LineAnnotationSession> session;
    };

    std::vector<DialogRecord> dialogs;
    dialogs.reserve(_panes.size());
    for (const auto& pane : _panes) {
        if (!pane.dialog) {
            continue;
        }
        // With a filter, a dialog without a session has nothing to decide
        // on and stays; without one every dialog goes, as before.
        if (only && (!pane.session || !only(*pane.session))) {
            continue;
        }
        dialogs.push_back({pane.surfaceName, pane.dialog, pane.session});
    }
    if (dialogs.empty()) {
        return true;
    }

    for (const auto& record : dialogs) {
        if (record.session &&
            record.session->taskState == LineAnnotationSession::TaskState::Running) {
            showError(tr("Line optimization is already running."));
            return false;
        }
    }

    for (const auto& record : dialogs) {
        if (!record.session) {
            continue;
        }
        auto& session = *record.session;
        const bool suppressBeforeFinalize = session.suppressFiberSave;
        if (!suppressBeforeFinalize && needsFinalOptimization(session)) {
            session.suppressFiberSave = true;
        }
        // The finalization and the save below yield: the pane must still
        // hold this session afterwards (the record owns it meanwhile).
        const auto paneIntact = [this, &record]() {
            auto* pane = paneForSurface(record.surfaceName);
            return pane && pane->session == record.session;
        };
        const auto sessionValid = [&alive, &stillValid, &paneIntact]() {
            return alive && (!stillValid || stillValid()) && paneIntact();
        };
        if (!finalizeSessionOptimizationSynchronously(session, false, sessionValid)) {
            if (alive && paneIntact()) {
                session.suppressFiberSave = suppressBeforeFinalize;
            }
            return false;
        }
        if (!alive || (stillValid && !stillValid()) || !paneIntact()) {
            return false;
        }
        session.suppressFiberSave = suppressBeforeFinalize;
        if (!session.suppressFiberSave &&
            session.taskState == LineAnnotationSession::TaskState::Succeeded &&
            !session.optimizedLine.points.empty() &&
            !session.controlPoints.empty()) {
            // A save that fails synchronously — a serialization or validation
            // exception — never queues a job, and it can fail before the fiber
            // list was updated, so this session may hold the only copy of the
            // work. Refuse before anything closes, and leave the session
            // saveable rather than suppressed, so retrying is possible.
            // Asynchronous write failures are different: their job holds a
            // full snapshot and the fiber list was already updated, so they
            // are handled by the flush-and-compare gate a caller runs before
            // acting destructively.
            const uint64_t saveFailuresBefore = _fiberSaveFailureCount;
            saveSessionAsFiber(session);
            if (!alive || (stillValid && !stillValid()) || !paneIntact()) {
                return false;
            }
            if (_fiberSaveFailureCount != saveFailuresBefore) {
                session.suppressFiberSave = suppressBeforeFinalize;
                return false;
            }
            session.suppressFiberSave = true;
        }
    }

    for (const auto& record : dialogs) {
        if (record.dialog) {
            record.dialog->setCloseAfterFinalizationAllowed(true);
            record.dialog->close();
            // The close runs the dialog's teardown slots synchronously.
            if (!alive) {
                return false;
            }
        }
        cleanupSurfaceName(record.surfaceName);
        if (!alive) {
            return false;
        }
    }
    return true;
}

bool LineAnnotationController::prepareForPackageSwitch()
{
    // Ends every line-annotation session while its package is still the active
    // one, so the existing finalize/save/close path writes into the paths the
    // work belongs to. The project-open flows call this *before* replacing the
    // package; the vpkgChanged handler is only the defensive net behind it,
    // and that net must never save.
    //
    // Captured before any save this function can trigger — synchronous
    // serialization failures bump the count during the finalize walk itself,
    // not only during the flush at the end.
    const uint64_t saveFailuresBefore = _fiberSaveFailureCount;
    // Debounced autosaves must land in this package's files, not the next's.
    flushAllPendingSessionAutoSaves();
    // Refused outright while any optimization runs, whichever pane owns it:
    // switching mid-run would either discard the result or apply it to the
    // wrong package, and a refusal the user can retry beats both. Checked
    // before anything is torn down, so a refusal leaves the workspace intact.
    for (const auto& pane : _panes) {
        if (pane.session &&
            pane.session->taskState == LineAnnotationSession::TaskState::Running) {
            showError(tr("Finish or cancel the running line optimization before "
                         "opening another project."));
            return false;
        }
    }
    // Finalizes and saves idle sessions, then closes their dialogs
    // (WA_DeleteOnClose deletes them) and cleans up their panes. Fails before
    // closing anything if a finalization cannot complete — which is why it
    // runs before any teardown below: every way this function can refuse must
    // come before anything it destroys, or a refused switch would still have
    // cost the user work.
    if (!prepareForUserFacingLineAnnotationOpen()) {
        return false;
    }
    // Whatever remains has no dialog; the normal close path still saves a
    // succeeded session — into this, still-current, package.
    std::vector<std::string> remaining;
    remaining.reserve(_panes.size());
    for (const auto& pane : _panes) {
        remaining.push_back(pane.surfaceName);
    }
    for (const auto& name : remaining) {
        cleanupSurfaceName(name);
    }
    // The close path above only *queues* fiber writes; the switch must not
    // proceed until they have actually reached this package's disk. The flush
    // and the failure-count comparison are the same gate the header documents
    // for destructive follow-ups (and saveOpenFibers() makes the same flush on
    // shutdown); the count also covers a save that failed before it could
    // queue a job. The fiber list keeps the failed fiber in memory, so
    // refusing here leaves the user able to save it again.
    waitForFiberSaves();
    if (_fiberSaveFailureCount != saveFailuresBefore) {
        showError(tr("A fiber save failed while closing sessions; the project "
                     "was not switched."));
        return false;
    }
    return _panes.empty();
}

bool LineAnnotationController::launchSession(LineAnnotationController::SourceKind sourceKind,
                                             const std::string& surfaceName,
                                             std::shared_ptr<Surface> sourceSurface,
                                             const CChunkedVolumeViewer::CameraState& camera,
                                             cv::Vec3d sourceSliceNormal,
                                             std::shared_ptr<LineAnnotationController::LineAnnotationSession> session,
                                             bool deferShowUntilGenerated)
{
    if (!_state || !session) {
        return false;
    }
    session->suppressErrorDialogs =
        session->suppressErrorDialogs || _errorDialogsSuppressed;
    if (!prepareForUserFacingLineAnnotationOpen()) {
        return false;
    }

    session->deferShowUntilGenerated = deferShowUntilGenerated;
    _state->setSurface(surfaceName, std::move(sourceSurface));
    auto* dialog = new LineAnnotationDialog(_viewerManager, _volumeSelectorFactory, nullptr);
    dialog->setFiberDisplayName(fiberDisplayNameFromFileName(session->fiberFileName));
    dialog->setFiberOptimizationMode(session->fiberOptimizationMode);
    dialog->setModelOnlySession(session->modelOnly);
    refreshLineAnnotationDatasetMenu(dialog);
    // Input selection is project state, not a fiber edit: it must work for
    // read-only inspection panes too, and must not be wired twice on edit-enable.
    connect(dialog, &LineAnnotationDialog::lasagnaDatasetSelectionChanged,
            this, &LineAnnotationController::handleLasagnaDatasetSelectionChanged);
    connect(dialog, &LineAnnotationDialog::fiberInferenceDatasetSelectionChanged,
            this, &LineAnnotationController::handleFiberInferenceDatasetSelectionChanged);
    connect(dialog, &LineAnnotationDialog::normalSourceSelectionChanged,
            this, &LineAnnotationController::handleNormalSourceSelectionChanged);
    if (!dialog->addPane(surfaceName, tr("Line Annotation Slice"), camera)) {
        dialog->deleteLater();
        _state->setSurface(surfaceName, nullptr);
        return false;
    }
    session->surfaceName = surfaceName;
    session->sourceAnnotationSurfaceName = surfaceName;
    session->sourceSliceNormal = finiteDirection(sourceSliceNormal)
        ? normalizedOrZero(sourceSliceNormal)
        : cv::Vec3d{0.0, 0.0, 1.0};

    _panes.push_back(PaneRecord{_nextPaneId - 1, sourceKind, surfaceName, dialog, session});
    pushFiberUiState(_panes.back());
    // A pane opened after the umbilicus was resolved has to be told too; the
    // notice describes the package, not this pane's fiber.
    publishUmbilicusNotice();
    connect(dialog, &LineAnnotationDialog::volumeOverlayToggleRequested,
            this, &LineAnnotationController::volumeOverlayToggleRequested);
    connect(dialog, &LineAnnotationDialog::paneClosed, this, [this](const std::string& name) {
        cleanupSurfaceName(name);
    });
    connect(dialog,
            &LineAnnotationDialog::closeFinalizationRequested,
            this,
            [this, surfaceName](QCloseEvent*) {
                requestFinalizedClose(surfaceName);
            });
    // Viewing and navigation work in every pane, read-only included.
    connect(dialog,
            &LineAnnotationDialog::generatedControlPointBranchOpenRequested,
            this,
            [this](uint64_t branchFiberId, int branchControlPointIndex) {
                openFiberAtControlPoint(branchFiberId, branchControlPointIndex);
            });
    connect(dialog,
            &LineAnnotationDialog::generatedNearbyAnnotationOpenRequested,
            this,
            [this, surfaceName](uint64_t fiberId, cv::Vec3f volumePoint) {
                handleGeneratedOpenNearbyAnnotation(
                    fiberId,
                    volumePoint);
            });
    connect(dialog,
            &LineAnnotationDialog::generatedSideStripIntersectionQueryRequested,
            this,
            [this](const std::string& name) {
                handleGeneratedSideStripIntersectionQuery(name);
            });
    if (session->readOnly) {
        // View only until the user enables editing: none of the editing,
        // linking or optimization requests are connected, and the window
        // closes without finalization.
        dialog->setCloseAfterFinalizationAllowed(true);
        dialog->setFiberDisplayName(fiberDisplayNameFromFileName(session->fiberFileName) +
                                    (session->approvalMode ? tr(" · approval") : tr(" · read only")));
        dialog->setReadOnly(true, session->editingAvailable);
        if (session->approvalMode) {
            dialog->setApprovalMode(true);
            connectApprovalEditing(dialog, surfaceName);
        }
        connect(dialog, &LineAnnotationDialog::editingRequested, this, [this, surfaceName]() {
            // Editing changes the base the approval layer lies on.
            auto* pane = paneForSurface(surfaceName);
            if (pane && pane->session && fiberHasApproval(pane->session->fiberUuid) &&
                QMessageBox::warning(pane->dialog, tr("Enable editing"),
                                     tr("This fiber carries approvals (stretch states or normal points). Editing it "
                                        "invalidates them where the fiber changes.\n\nEnable editing anyway?"),
                                     QMessageBox::Yes | QMessageBox::Cancel, QMessageBox::Cancel) != QMessageBox::Yes)
                return;
            enableSessionEditing(surfaceName);
        });
    } else {
        connectSessionEditing(dialog, surfaceName);
    }
    // Connected for every window, read-only ones included: an edit gesture
    // that is not applied always says why.
    connect(dialog, &LineAnnotationDialog::editGestureRefused, this,
            [this, surfaceName](const QString& gesture, const QString& reason) {
                auto* pane = paneForSurface(surfaceName);
                showError(tr("%1 was NOT applied: %2.").arg(gesture, reason),
                          pane && pane->session && pane->session->suppressErrorDialogs);
            }, Qt::QueuedConnection); // it can be emitted from inside a view rebuild; the modal runs after it
    connect(dialog, &QObject::destroyed, this, [this, surfaceName, dialog]() {
        // Emitted from the widget's destructor, after the dialog's own
        // members are gone: the cleanup installs a running save and applies
        // queued edits, none of which may reach the dialog any more.
        QString changedApproval;
        for (auto& pane : _panes)
            if (pane.dialog.data() == dialog) {
                pane.dialog = nullptr;
                if (pane.session && pane.session->approvalMode && pane.session->approvalChanged)
                    changedApproval = QString::fromStdString(pane.session->fiberUuid);
                // A cycle's window: a change on any of its fibers.
                if (pane.session)
                    for (const auto& part : pane.session->cycleParts)
                        if (part.session->approvalChanged)
                            changedApproval = QString::fromStdString(part.session->fiberUuid);
            }
        closeWindowlessPane(surfaceName);
        if (!changedApproval.isEmpty()) emit fiberApprovalChanged(changedApproval);
    });

    refreshSessionOptimizationStatus(*session);
    if (!session->optimizedLine.points.empty()) {
        session->taskState = LineAnnotationSession::TaskState::Succeeded;
        setSessionOptimizationState(*session, SessionOptimizationState::Optimized);
        materializeGeneratedViews(*session);
    }
    if (session->approvalMode) pushApprovalDisplay(*session);
    if (!session->deferShowUntilGenerated || !session->optimizedLine.points.empty()) {
        emit lineAnnotationWorkspaceRequested(dialog, !session->cycleParts.empty() ? tr("Cycle Approval")
                                                      : session->approvalMode ? tr("Fiber Approval")
                                                                              : tr("Line Annotation"));
        dialog->showWithSavedGeometry();
        dialog->raise();
        dialog->activateWindow();
    }
    return true;
}

bool LineAnnotationController::enableFiberEditing(uint64_t fiberId)
{
    for (auto it = _panes.rbegin(); it != _panes.rend(); ++it) {
        if (it->dialog && it->session && it->session->fiberId == fiberId) {
            const std::string surfaceName = it->surfaceName;
            return enableSessionEditing(surfaceName);
        }
    }
    return false;
}

bool LineAnnotationController::enableSessionEditing(const std::string& surfaceName)
{
    auto* pane = paneForSurface(surfaceName);
    if (!pane || !pane->session || !pane->dialog) {
        return false;
    }
    auto session = pane->session;
    if (!session->readOnly) {
        return true;
    }
    if (!session->editingAvailable) {
        showError(tr("This fiber cannot be edited: the object store is attached read-only or the fiber does not decode."),
                  session->suppressErrorDialogs);
        return false;
    }
    // Editing starts from the revision on screen; a newer one reopens the view.
    const auto stored = readStoredFiber(session->fiberId);
    if (!stored || stored->readOnly || stored->storePin != session->storePin) {
        showError(tr("The fiber changed in the object store since it was opened; reopen it to edit."),
                  session->suppressErrorDialogs);
        return false;
    }
    // Solves need the normals; the dataset picker can process events.
    if (!session->modelOnly && !ensureDatasetForSession(*session)) {
        return false;
    }
    pane = paneForSurface(surfaceName);
    if (!pane || pane->session != session || !pane->dialog) {
        return false;
    }
    if (session->inspectionFrameOnly && session->normalSampler && !session->optimizedLine.points.empty()) {
        // The view was opened without normals: rebuild the same line in the sheet frame.
        try {
            session->optimizedLine = lineModelFromPoints(linePointPositions(session->optimizedLine),
                                                         session->normalSampler.get());
            session->inspectionFrameOnly = false;
            ++session->lineRevision;
            materializeGeneratedViews(*session);
        } catch (const std::exception& error) {
            showError(tr("Could not prepare the fiber for editing: %1").arg(QString::fromUtf8(error.what())),
                      session->suppressErrorDialogs);
            return false;
        }
    }
    session->readOnly = false;
    session->suppressFiberSave = false;
    pane->dialog->setReadOnly(false);
    pane->dialog->setCloseAfterFinalizationAllowed(false);
    pane->dialog->setFiberDisplayName(fiberDisplayNameFromFileName(session->fiberFileName));
    connectSessionEditing(pane->dialog, surfaceName);
    pushFiberUiState(*pane);
    publishUmbilicusNotice();
    if (session->optimizedLine.points.empty() && session->controlPoints.empty()) {
        // A single-point fiber: tracing its line is the first edit.
        handleLineSeed(surfaceName,
                       toVec3f(session->seedPoint),
                       InitialDirectionMode::ZInOut,
                       SeedOrigin::StoredFiber,
                       stored->controlPoints.empty() ? std::vector<std::string>{}
                                                     : stored->controlPoints.front().tags);
    }
    return true;
}

void LineAnnotationController::connectSessionEditing(LineAnnotationDialog* dialog, const std::string& surfaceName)
{
    connect(dialog, &LineAnnotationDialog::fiberFollowConfidenceChanged, this, [this]() {
        for (const auto& pane : _panes)
            if (pane.dialog) pane.dialog->updateFiberFollowMenu();
    });
    connect(dialog, &LineAnnotationDialog::fiberFollowSettingsChanged, this, [this, surfaceName]() {
        for (const auto& pane : _panes) {
            if (pane.dialog) {
                pane.dialog->updateFiberFollowMenu();
            }
        }
        // Load the model now rather than at the first trace.
        auto* pane = paneForSurface(surfaceName);
        if (fiberFollowEnabled() || (pane && pane->session && pane->session->modelOnly)) {
            ensureFiberFollowService(pane && pane->session && pane->session->suppressErrorDialogs,
                                     pane ? pane->dialog.data() : nullptr);
        }
    });
    connect(dialog, &LineAnnotationDialog::fiberWidthChanged, this, [this, surfaceName](double width) {
        auto* pane = paneForSurface(surfaceName);
        if (!pane || !pane->session) return;
        auto& session = *pane->session;
        setSessionFiberWidth(session, width);
        saveFiberDisplayAnnotations(session);
    });
    connect(dialog, &LineAnnotationDialog::controlDisplayAngleChanged, this,
            [this, surfaceName](size_t index, double degrees) {
        auto* pane = paneForSurface(surfaceName);
        if (!pane || !pane->session) return;
        auto& session = *pane->session;
        if (index >= session.controlPoints.size()) return;
        // A normal that cannot be set is said, never dropped: without a
        // baseline normal and a tangent at the control point there is nothing
        // the angle is measured from.
        if (index >= session.displayField.controlBaselines.size()) {
            showError(tr("The normal of control point %1 was not changed: the views have no normals for this line "
                         "(%2 line points, %3 control points with a baseline).")
                          .arg(index + 1).arg(session.optimizedLine.points.size())
                          .arg(session.displayField.controlBaselines.size()),
                      session.suppressErrorDialogs);
            return;
        }
        const auto baseline = vc::fiber_tracer::displayUnit(session.displayField.controlBaselines[index]);
        const auto tangent = vc::fiber_tracer::displayUnit(session.displayField.controlTangents[index]);
        if (!baseline || !tangent) {
            showError(tr("The normal of control point %1 was not changed: there is no %2 at this control point to "
                         "measure the angle from.")
                          .arg(index + 1).arg(!baseline ? tr("baseline normal") : tr("line tangent")),
                      session.suppressErrorDialogs);
            return;
        }
        const std::optional<cv::Vec3d> normal = degrees == 0 ? std::nullopt :
            std::optional<cv::Vec3d>(vc::fiber_tracer::rotateDisplayNormal(*baseline, *tangent, degrees * std::acos(-1.0) / 180.0));
        const cv::Vec3d position = session.controlPoints[index].volumePoint;
        for (auto& other : _panes) {
            if (!other.session || (other.session != pane->session &&
                (!session.fiberId || other.session->fiberId != session.fiberId))) continue;
            for (auto& cp : other.session->controlPoints)
                if (pointsApproximatelyEqual(cp.volumePoint, position)) {
                    cp.displayNormal = normal;
                    cp.displayNormalSource = normal ? "manual" : "unknown";
                }
            materializeGeneratedViews(*other.session);
        }
        saveFiberDisplayAnnotations(session);
    });
    const auto clearCorrections = [this, surfaceName](std::optional<size_t> index) {
        auto* pane=paneForSurface(surfaceName);
        if (!pane || !pane->session) return;
        auto& session=*pane->session;
        if (index && *index >= session.controlPoints.size()) return;
        const std::optional<cv::Vec3d> point = index
            ? std::make_optional(session.controlPoints[*index].volumePoint) : std::nullopt;
        bool directionsChanged=false;
        std::vector<size_t> dirty;
        for (size_t i=0; i<session.controlPoints.size(); ++i) {
            if (index && i != *index) continue;
            if (!session.controlPoints[i].direction) continue;
            directionsChanged=true;
            if (i>0) dirty.push_back(i-1);
            if (i+1<session.controlPoints.size()) dirty.push_back(i);
        }
        std::sort(dirty.begin(), dirty.end());
        dirty.erase(std::unique(dirty.begin(), dirty.end()), dirty.end());
        for (auto& other : _panes) {
            if (!other.session || (other.session!=pane->session &&
                (!session.fiberId || other.session->fiberId!=session.fiberId))) continue;
            for (auto& cp : other.session->controlPoints) {
                if (point && !pointsApproximatelyEqual(cp.volumePoint,*point)) continue;
                vc3d::line_annotation::clearControlPointCorrections(cp);
            }
            ++other.session->lineRevision;
            materializeGeneratedViews(*other.session);
        }
        saveFiberDisplayAnnotations(session);
        if (directionsChanged) {
            session.fiberMetricsMatchStoredFiber=false;
            invalidateFiberAlignmentMetrics(session.fiberId,true);
            session.stripReviewedTagOnSave=true;
            setSessionOptimizationState(session,SessionOptimizationState::Unoptimized);
            session.solveQueue.addPending(dirty,false);
            scheduleSolveDispatch(session);
        }
    };
    connect(dialog, &LineAnnotationDialog::clearFiberCorrectionsRequested, this,
            [clearCorrections]() { clearCorrections(std::nullopt); });
    connect(dialog, &LineAnnotationDialog::clearControlCorrectionsRequested, this,
            [clearCorrections](size_t index) { clearCorrections(index); });
    connect(dialog, &LineAnnotationDialog::controlDirectionCreated, this,
            [this, surfaceName, window = QPointer<LineAnnotationDialog>(dialog)](cv::Vec3f point, double position,
                                cv::Vec3f anchor, cv::Vec3f direction) {
        if (window) window->acknowledgeEditCommit();
        handleGeneratedControlPoint(surfaceName,
            point, position,
            anchor, std::nullopt,
            vc::fiber_tracer::displayUnit(cv::Vec3d(direction)));
    });
    connect(dialog, &LineAnnotationDialog::controlDirectionChanged, this,
            [this, surfaceName, window = QPointer<LineAnnotationDialog>(dialog)](size_t index, cv::Vec3f value) {
        if (window) window->acknowledgeEditCommit();
        auto* pane = paneForSurface(surfaceName);
        if (!pane || !pane->session) return;
        auto& session=*pane->session;
        const auto axis=vc::fiber_tracer::displayUnit(cv::Vec3d(value));
        if (!axis || index>=session.controlPoints.size()) return;
        const auto point=session.controlPoints[index].volumePoint;
        for (auto& other : _panes) {
            if (!other.session || (other.session!=pane->session &&
                (!session.fiberId || other.session->fiberId!=session.fiberId))) continue;
            for (auto& cp : other.session->controlPoints)
                if (pointsApproximatelyEqual(cp.volumePoint,point)) cp.direction=*axis;
            materializeGeneratedViews(*other.session);
        }
        ++session.lineRevision;
        session.fiberMetricsMatchStoredFiber=false;
        invalidateFiberAlignmentMetrics(session.fiberId, true);
        session.stripReviewedTagOnSave=true;
        setSessionOptimizationState(session, SessionOptimizationState::Unoptimized);
        std::vector<size_t> dirty;
        if (index>0) dirty.push_back(index-1);
        if (index+1<session.controlPoints.size()) dirty.push_back(index);
        session.solveQueue.addPending(dirty,false);
        scheduleSessionAutoSave(session);
        scheduleSolveDispatch(session);
    });
    connect(dialog,
            &LineAnnotationDialog::lineSeedRequested,
            this,
            [this](const std::string& name, cv::Vec3f volumePoint, QPointF) {
                handleLineSeed(name,
                               volumePoint,
                               InitialDirectionMode::ZInOut);
            });
    connect(dialog,
            &LineAnnotationDialog::fiberTagChangeRequested,
            this,
            [this, surfaceName](const QString& tag, bool enabled) {
                auto* pane = paneForSurface(surfaceName);
                if (!pane || !pane->session || pane->session->fiberId == 0) {
                    return;
                }
                setFiberTag(pane->session->fiberId, tag, enabled);
            });
    connect(dialog,
            &LineAnnotationDialog::crossSectionDragFinished,
            this,
            [this, window = QPointer<LineAnnotationDialog>(dialog)](const std::string& name, cv::Vec3f point, double position,
                   cv::Vec3f anchor, cv::Vec3f normal, bool edge) {
                if (window) window->acknowledgeEditCommit();
                Logger()->info("Line annotation: cross-view drag committed by the window: surface '{}', line position {}, "
                               "normal changed {}", name, position, edge);
                handleGeneratedControlPoint(name, point,
                    position, anchor,
                    edge ? std::optional<cv::Vec3d>(toVec3d(normal)) : std::nullopt);
                Logger()->info("Line annotation: cross-view drag handled");
            });
    connect(dialog,
            &LineAnnotationDialog::generatedControlPointRequested,
            this,
            [this](const std::string& name,
                   cv::Vec3f volumePoint,
                   double linePosition,
                   cv::Vec3f lineAnchor) {
                handleGeneratedControlPoint(
                    name,
                    volumePoint,
                    linePosition,
                    lineAnchor);
            });
    connect(dialog,
            &LineAnnotationDialog::generatedControlPointDeleteRequested,
            this,
            [this](const std::string& name, double linePosition, cv::Vec3f volumePoint) {
                handleGeneratedControlPointDelete(
                    name, linePosition, volumePoint);
            });
    connect(dialog,
            &LineAnnotationDialog::generatedNewLineAnnotationLinkedToCandidateRequested,
            this,
            [this](const std::string& name, cv::Vec3f volumePoint, cv::Vec3f linkDirection) {
                handleGeneratedNewLineAnnotationLinkedToCandidate(name,
                                                                  volumePoint,
                                                                  linkDirection);
            });
    connect(dialog,
            &LineAnnotationDialog::generatedControlPointLinkCandidateRequested,
            this,
            [this](const std::string& name, size_t controlPointIndex, cv::Vec3f volumePoint) {
                handleGeneratedControlPointLinkCandidate(
                    name, controlPointIndex, volumePoint);
            });
    connect(dialog,
            &LineAnnotationDialog::generatedControlPointAdjacentLinkCandidateRequested,
            this,
            [this](const std::string& name, size_t controlPointIndex, cv::Vec3f volumePoint) {
                handleGeneratedControlPointLinkCandidate(
                    name, controlPointIndex, volumePoint,
                    /*adjacent=*/true);
            });
    connect(dialog,
            &LineAnnotationDialog::generatedControlPointLinkWithCandidateRequested,
            this,
            [this](const std::string& name, size_t controlPointIndex, cv::Vec3f volumePoint) {
                handleGeneratedControlPointLinkWithCandidate(
                    name, controlPointIndex, volumePoint);
            });
    connect(dialog,
            &LineAnnotationDialog::generatedControlPointMergeWithCandidateRequested,
            this,
            [this](const std::string& name, size_t controlPointIndex, cv::Vec3f volumePoint) {
                handleGeneratedControlPointMergeWithCandidate(
                    name, controlPointIndex, volumePoint);
            });
    connect(dialog,
            &LineAnnotationDialog::generatedSpanSplitRequested,
            this,
            [this](const std::string& name, size_t first, size_t second, bool linkHalves) {
                handleGeneratedSpanSplit(name, first, second, linkHalves);
            });
    connect(dialog,
            &LineAnnotationDialog::generatedSpanGapChangeRequested,
            this,
            [this](const std::string& name, size_t first, size_t second, bool enabled) {
                handleGeneratedSpanSetGap(name, first, second, enabled);
            });
    connect(dialog,
            &LineAnnotationDialog::generatedSpanDamagedChangeRequested,
            this,
            [this](const std::string& name, size_t first, size_t second, bool enabled) {
                handleGeneratedSpanSetDamaged(name, first, second, enabled);
            });
    connect(dialog,
            &LineAnnotationDialog::generatedNearbyFiberLinkRequested,
            this,
            [this](const std::string& name, uint64_t fiberId, cv::Vec3f intersectionPoint,
                   double anchorLinePosition, uint64_t anchorLineRevision) {
                handleGeneratedLinkNearbyFiber(name, fiberId, intersectionPoint,
                                               anchorLinePosition, anchorLineRevision);
            });
    connect(dialog,
            &LineAnnotationDialog::generatedControlPointUnlinkRequested,
            this,
            [this](const std::string& name,
                   size_t controlPointIndex,
                   uint64_t branchFiberId,
                   int branchControlPointIndex) {
                handleGeneratedControlPointUnlink(name,
                                                  controlPointIndex,
                                                  branchFiberId,
                                                  branchControlPointIndex);
            });
    connect(dialog,
            &LineAnnotationDialog::generatedControlPointLinkPendingChangeRequested,
            this,
            [this](const std::string& name,
                   size_t controlPointIndex,
                   uint64_t branchFiberId,
                   int branchControlPointIndex,
                   bool pending) {
                handleGeneratedControlPointSetLinkPending(name,
                                                          controlPointIndex,
                                                          branchFiberId,
                                                          branchControlPointIndex,
                                                          pending);
            });
    connect(dialog,
            &LineAnnotationDialog::generatedSegmentInterpolationGoalRequested,
            this,
            [this](const std::string& name,
                   size_t firstControlPointIndex,
                   size_t secondControlPointIndex,
                   const std::string& goal) {
                handleGeneratedSegmentInterpolationGoal(
                    name, firstControlPointIndex, secondControlPointIndex, goal);
            });
    connect(dialog,
            &LineAnnotationDialog::generatedControlPointKollesisTerminationChangeRequested,
            this,
            [this](const std::string& name, size_t controlPointIndex, bool enabled) {
                handleGeneratedControlPointSetKollesisTermination(
                    name, controlPointIndex, enabled);
            });
    connect(dialog,
            &LineAnnotationDialog::generatedControlPointBreakChangeRequested,
            this,
            [this](const std::string& name, size_t controlPointIndex, bool enabled) {
                handleGeneratedControlPointSetBreak(name, controlPointIndex, enabled);
            });
    connect(dialog, &LineAnnotationDialog::showAsMeshRequested, this, [this, surfaceName]() {
        handleShowAsMesh(surfaceName);
    });
    connect(dialog, &LineAnnotationDialog::fullOptimizationRequested, this, [this, surfaceName]() {
        auto* pane = paneForSurface(surfaceName);
        if (!pane || !pane->session) {
            return;
        }
        auto& session = *pane->session;
        if (session.taskState == LineAnnotationSession::TaskState::Running) {
            showError(tr("Line optimization is already running."),
                      session.suppressErrorDialogs);
            return;
        }
        if (session.optimizedLine.points.empty() || session.controlPoints.empty()) {
            return;
        }
        if (!ensureDatasetForSession(session)) {
            return;
        }
        startFiberModeOptimization(session, true);
    });
    connect(dialog,
            &LineAnnotationDialog::fiberOptimizationModeChanged,
            this,
            [this, surfaceName](vc3d::line_annotation::FiberOptimizationMode mode) {
                auto* pane = paneForSurface(surfaceName);
                if (!pane || !pane->session) {
                    return;
                }
                auto& session = *pane->session;
                if (session.modelOnly && mode == vc3d::line_annotation::FiberOptimizationMode::Lasagna) {
                    pane->dialog->setFiberOptimizationMode(session.fiberOptimizationMode);
                    showError(tr("This session uses the fiber-follow model. Start a normal line annotation to use Lasagna."),
                              session.suppressErrorDialogs);
                    return;
                }
                if (mode == session.fiberOptimizationMode) {
                    return;
                }
                if (session.taskState == LineAnnotationSession::TaskState::Running) {
                    showError(tr("Line optimization is already running."),
                              session.suppressErrorDialogs);
                    if (pane->dialog) {
                        pane->dialog->setFiberOptimizationMode(
                            session.fiberOptimizationMode);
                    }
                    return;
                }
                if (session.optimizedLine.points.size() < 2 ||
                    session.controlPoints.empty()) {
                    session.fiberOptimizationMode = mode;
                    return;
                }
                if (!confirmFiberOptimizationModeChange(session, mode)) {
                    if (pane->dialog) {
                        pane->dialog->setFiberOptimizationMode(
                            session.fiberOptimizationMode);
                    }
                    return;
                }

                session.fiberOptimizationModeBeforeTask =
                    session.fiberOptimizationMode;
                session.restoreFiberOptimizationModeOnFailure = true;
                session.controlPointsBeforeModeChange = session.controlPoints;
                session.optimizedLineBeforeModeChange = session.optimizedLine;
                session.branchesBeforeModeChange = session.branches;
                session.fiberOptimizationMode = mode;
                if (ensureDatasetForSession(session))
                    startFiberModeOptimization(session, true, std::nullopt, true);
                if (session.taskState != LineAnnotationSession::TaskState::Running) {
                    session.fiberOptimizationMode =
                        session.fiberOptimizationModeBeforeTask;
                    session.restoreFiberOptimizationModeOnFailure = false;
                    if (session.controlPointsBeforeModeChange) {
                        session.controlPoints =
                            std::move(*session.controlPointsBeforeModeChange);
                        session.controlPointsBeforeModeChange.reset();
                    }
                    consumeRollbackInvalidation(session);
                    if (session.optimizedLineBeforeModeChange) {
                        session.optimizedLine =
                            std::move(*session.optimizedLineBeforeModeChange);
                        session.optimizedLineBeforeModeChange.reset();
                    }
                    if (session.branchesBeforeModeChange) {
                        session.branches =
                            std::move(*session.branchesBeforeModeChange);
                        session.branchesBeforeModeChange.reset();
                    }
                    if (pane->dialog) {
                        pane->dialog->setFiberOptimizationMode(
                            session.fiberOptimizationMode);
                    }
                }
            });
    connect(dialog,
            &LineAnnotationDialog::extrapolationDistanceChanged,
            this,
            [this, surfaceName](int) { handleTailConfigChanged(surfaceName); });
    connect(dialog,
            &LineAnnotationDialog::breakExtrapolationDistanceChanged,
            this,
            [this, surfaceName](int) { handleTailConfigChanged(surfaceName); });
    connect(dialog,
            &LineAnnotationDialog::reoptimizationModeChanged,
            this,
            [this, surfaceName](LineAnnotationDialog::ReoptimizationMode mode) {
                if (mode != LineAnnotationDialog::ReoptimizationMode::AutoReoptimize) {
                    return;
                }
                auto* pane = paneForSurface(surfaceName);
                if (!pane || !pane->session) {
                    return;
                }
                auto& session = *pane->session;
                if (session.optimizationState == SessionOptimizationState::Optimized) {
                    return;
                }
                if (session.taskState == LineAnnotationSession::TaskState::Running) {
                    showError(tr("Line optimization is already running."),
                              session.suppressErrorDialogs);
                    return;
                }
                if (session.optimizedLine.points.empty() || session.controlPoints.empty()) {
                    return;
                }
                if (!ensureDatasetForSession(session)) {
                    return;
                }
                startFiberModeOptimization(session, false);
            });
}

void LineAnnotationController::openFiber(uint64_t fiberId)
{
    openFiberWithControlPoint(fiberId, std::nullopt, std::nullopt);
}

LineAnnotationDialog* LineAnnotationController::openCollectionFiber(uint64_t fiberId, QString* error)
{
    // The caller reports failures in its own status area.
    QScopedValueRollback<bool> quiet(_errorDialogsSuppressed, true);
    QScopedValueRollback<QString> previousError(_lastSuppressedError, QString{});
    const QPointer<LineAnnotationDialog> previous = mostRecentLineAnnotationDialog();
    openFiberWithControlPoint(fiberId, std::nullopt, std::nullopt, std::nullopt, true);
    auto* dialog = mostRecentLineAnnotationDialog();
    if (!_lastSuppressedError.isEmpty() || !dialog || dialog == previous ||
        _panes.empty() || !_panes.back().session ||
        _panes.back().session->fiberId != fiberId ||
        _panes.back().session->generatedLineSurfaceName.empty()) {
        if (error)
            *error = _lastSuppressedError.isEmpty()
                ? tr("Could not open the flattened fiber. The previous annotation may still be busy.")
                : _lastSuppressedError;
        return nullptr;
    }
    return dialog;
}



std::optional<std::vector<cv::Vec3d>> LineAnnotationController::fiberMapLinePoints(uint64_t fiberId) const
{
    // Exactly the points fiberMapSnapshot draws, so the map can invert a
    // drawn point to a position on the stored line (positions are indices,
    // shared by every frame of one line).
    const auto fiber = readStoredFiber(fiberId, true);
    if (!fiber || !fiber->editorError.empty() || !fiberInVolume(*fiber)) {
        return std::nullopt;
    }
    const auto& annotation = _state->annotationVolume();
    if (!annotation) return std::nullopt;
    auto points = fiber->linePoints;
    for (auto& point : points) point = inAnnotationVolume(*annotation, point);
    return points;
}

LineAnnotationController::FiberMapAutoLinkOutcome
LineAnnotationController::prepareFiberMapAutoLink(uint64_t fiberIdA, uint64_t fiberIdB)
{
    if (fiberIdA == fiberIdB) {
        FiberMapAutoLinkOutcome outcome;
        outcome.ok = false;
        outcome.message = tr("Select two different fibers.");
        return outcome;
    }
    return prepareAutoLinkParticipants({fiberIdA, fiberIdB}, std::nullopt);
}

LineAnnotationController::FiberMapAutoLinkOutcome
LineAnnotationController::prepareAutoLinkParticipants(
    const std::vector<uint64_t>& participantIds,
    const std::optional<std::string>& keepSurfaceName)
{
    FiberMapAutoLinkOutcome outcome;
    const auto refuse = [&outcome](const QString& message) {
        outcome.ok = false;
        outcome.message = message;
        return outcome;
    };
    const QPointer<LineAnnotationController> alive(this);
    const uint64_t packageGeneration = _packageGeneration;
    const uint64_t attachmentSequence = _attachmentSequence;
    for (const uint64_t id : participantIds) {
        const auto fiber = readStoredFiber(id);
        if (!fiber) {
            return refuse(tr("One of the fibers is no longer in the store; press Update."));
        }
        if (fiber->readOnly) {
            return refuse(tr("%1 is read-only.").arg(fiberDisplayName(id)));
        }
    }
    for (const auto& pane : _panes) {
        if (pane.session && pane.session->taskState == LineAnnotationSession::TaskState::Running) {
            return refuse(tr("Line optimization is already running."));
        }
    }
    const auto isParticipant = [&participantIds](const LineAnnotationSession& session) {
        return std::find(participantIds.begin(), participantIds.end(), session.fiberId) !=
               participantIds.end();
    };
    // The one pane that stays (the dialog the link is made from): never
    // finalized, retired or counted as still open.
    const auto kept = [&keepSurfaceName](const std::string& surfaceName) {
        return keepSurfaceName && *keepSurfaceName == surfaceName;
    };

    // The active volume is an input of every scale a finalization resolves
    // (model-only sessions resolve theirs before the service start yields):
    // a switch during preparation invalidates it.
    const auto volume = _state ? _state->currentVolume() : nullptr;
    const auto stillValid = [&alive, this, packageGeneration, attachmentSequence, volume]() {
        return alive && _packageGeneration == packageGeneration &&
               _attachmentSequence == attachmentSequence && _state &&
               _state->currentVolume() == volume;
    };
    // Dialogs of the participants are finalized, saved and closed exactly as
    // opening another fiber does it - but ONLY those: an unrelated dialog
    // stays open and unsaved, so it neither bumps the fiber generation
    // (which would make the map stale for nothing) nor loses its place.
    const auto finalizeFilter = [&isParticipant, &kept](const LineAnnotationSession& session) {
        return isParticipant(session) && !kept(session.surfaceName);
    };
    if (!prepareForUserFacingLineAnnotationOpen(stillValid, finalizeFilter)) {
        return refuse(tr("Could not finalize the open line annotation."));
    }
    if (!alive) {
        return refuse(tr("The annotation controller went away."));
    }
    if (!stillValid()) {
        return refuse(tr("The fibers changed meanwhile."));
    }

    // The dialog-less copies the finalize walk never sees: every remaining
    // pane of a participant. Each is finalized and saved BEFORE any pane is
    // erased; a failure retains everything.
    std::vector<std::string> retire;
    const auto addRetire = [&retire](const std::string& surfaceName) {
        if (!surfaceName.empty() &&
            std::find(retire.begin(), retire.end(), surfaceName) == retire.end()) {
            retire.push_back(surfaceName);
        }
    };
    for (const auto& pane : _panes) {
        if (pane.session && isParticipant(*pane.session) && !kept(pane.surfaceName)) {
            addRetire(pane.surfaceName);
        }
    }
    const auto finished = [](const LineAnnotationSession& session) {
        return session.taskState == LineAnnotationSession::TaskState::Succeeded &&
               !session.optimizedLine.points.empty() && !session.controlPoints.empty();
    };
    // Every retiring session is checked before any is touched: a refusal
    // on the second must not leave the first saved-and-suppressed.
    for (const std::string& surfaceName : retire) {
        const auto* pane = paneForSurface(surfaceName);
        if (pane && pane->session && !finished(*pane->session)) {
            return refuse(tr("A session of %1 did not finish its last optimization; close it first.")
                              .arg(fiberDisplayNameFromFileName(pane->session->fiberFileName)));
        }
    }
    // Saved sessions are marked suppressFiberSave so their close below does
    // not save again. A refusal anywhere before the closes are through
    // restores every flag: a session left open with its saves suppressed
    // would drop later edits.
    std::vector<std::pair<std::shared_ptr<LineAnnotationSession>, bool>> suppressed;
    bool retired = false;
    const auto restoreSuppression = qScopeGuard([&suppressed, &retired]() {
        if (retired) {
            return;
        }
        for (auto& [session, before] : suppressed) {
            session->suppressFiberSave = before;
        }
    });
    for (const std::string& surfaceName : retire) {
        auto* pane = paneForSurface(surfaceName);
        if (!pane || !pane->session) {
            continue;
        }
        // Owned for the duration: the pane can be erased by what the yields
        // run; after each one the pane must still exist with this session.
        const std::shared_ptr<LineAnnotationSession> session = pane->session;
        const auto sessionValid = [this, &stillValid, &surfaceName, &session]() {
            if (!stillValid()) {
                return false;
            }
            auto* current = paneForSurface(surfaceName);
            return current && current->session == session;
        };
        const QString name = fiberDisplayNameFromFileName(session->fiberFileName);
        if (!finished(*session)) {
            // Moved on by an earlier session's finalization or save.
            return refuse(tr("A session of %1 did not finish its last optimization; close it first.")
                              .arg(name));
        }
        if (!finalizeSessionOptimizationSynchronously(*session, false, sessionValid)) {
            return refuse(tr("Could not finalize a session of %1.").arg(name));
        }
        if (!sessionValid()) {
            return refuse(tr("The fibers changed meanwhile."));
        }
        const uint64_t failuresBefore = _fiberSaveFailureCount;
        saveSessionAsFiber(*session);
        if (!sessionValid()) {
            return refuse(tr("The fibers changed meanwhile."));
        }
        if (_fiberSaveFailureCount != failuresBefore) {
            return refuse(tr("Could not save a session of %1.").arg(name));
        }
        suppressed.emplace_back(session, session->suppressFiberSave);
        session->suppressFiberSave = true;
    }
    for (const std::string& surfaceName : retire) {
        cleanupSurfaceName(surfaceName);
        if (!stillValid()) {
            return refuse(tr("The fibers changed meanwhile."));
        }
    }
    // Every retiring pane is closed: the flags of the (now unowned)
    // sessions stay as the closes read them.
    retired = true;
    if (!alive) {
        return refuse(tr("The annotation controller went away."));
    }

    std::string error;
    if (!structuralEditPreflight(packageGeneration, attachmentSequence, &error)) {
        return refuse(error.empty() ? tr("The fibers changed meanwhile.")
                                    : QString::fromStdString(error));
    }
    for (const auto& pane : _panes) {
        if (pane.session && isParticipant(*pane.session) && !kept(pane.surfaceName)) {
            return refuse(tr("A session of %1 is still open.")
                              .arg(fiberDisplayNameFromFileName(pane.session->fiberFileName)));
        }
    }
    outcome.ok = true;
    return outcome;
}

std::optional<QString> LineAnnotationController::linkPairEligibilityError(
    const StoredFiber& local, const StoredFiber& farFiber) const
{
    if (local.id == farFiber.id) {
        return tr("Select two different fibers.");
    }
    if (local.readOnly || farFiber.readOnly) {
        return tr("%1 is read-only.").arg(fiberDisplayName(local.readOnly ? local.id : farFiber.id));
    }
    return std::nullopt;
}

std::optional<QString> LineAnnotationController::linkStoredControlPoints(StoredFiber& local,
                                                                         int localControlIndex,
                                                                         StoredFiber& farFiber,
                                                                         int farControlIndex,
                                                                         bool autoLink)
{
    namespace la = vc3d::line_annotation;
    if (localControlIndex < 0 ||
        static_cast<size_t>(localControlIndex) >= local.controlPoints.size() ||
        farControlIndex < 0 || static_cast<size_t>(farControlIndex) >= farFiber.controlPoints.size()) {
        return tr("A control point index is out of range.");
    }
    if (const auto error = linkPairEligibilityError(local, farFiber)) {
        return error;
    }
    const QString localName = fiberDisplayNameFromFileName(local.fileName);
    const QString farName = fiberDisplayNameFromFileName(farFiber.fileName);
    if (controlPointHasBranchLink(local.branches, static_cast<size_t>(localControlIndex))) {
        return tr("%1 / CP %2 is already linked.").arg(localName).arg(localControlIndex);
    }
    if (controlPointHasBranchLink(farFiber.branches, static_cast<size_t>(farControlIndex))) {
        return tr("%1 / CP %2 is already linked.").arg(farName).arg(farControlIndex);
    }
    const cv::Vec3d localPoint = local.controlPoints[static_cast<size_t>(localControlIndex)];
    const cv::Vec3d farPoint = farFiber.controlPoints[static_cast<size_t>(farControlIndex)];
    if (!finitePoint(localPoint) || !finitePoint(farPoint)) {
        return tr("Could not determine finite endpoints for the link.");
    }
    // The two fibers may be stored in different frames: the fallback
    // direction (used only where a line gives no tangent) is taken in the
    // volume's.
    if (!fiberInVolume(local) || !fiberInVolume(farFiber)) {
        return tr("Bind both fibers to the active volume before linking.");
    }
    const cv::Vec3d fallbackDirection = normalizedOrZero(farPoint - localPoint);
    const cv::Vec3d localDirection =
        endpointTangentFromLinePoints(local.linePoints, localPoint, fallbackDirection);
    const cv::Vec3d farDirection =
        endpointTangentFromLinePoints(farFiber.linePoints, farPoint, -fallbackDirection);
    if (!finiteDirection(localDirection) || !finiteDirection(farDirection)) {
        return tr("Could not determine finite link directions between the control points.");
    }
    const FiberBranchRef localRef = la::makeBranchRef(
        localControlIndex, localPoint, localDirection, farFiber.id, farFiber.fileName, farControlIndex,
        farPoint, farDirection, /*pending=*/true, /*adjacent=*/false, autoLink);
    local.branches.push_back(localRef);
    farFiber.branches.push_back(la::reciprocalBranchRef(localRef, local.id, local.fileName));
    try {
        commitFibers({&local, &farFiber});
    } catch (const std::exception& ex) {
        local.branches.pop_back();
        farFiber.branches.pop_back();
        return tr("Could not save linked fibers: %1").arg(QString::fromStdString(ex.what()));
    }
    invalidateFiberAlignmentMetrics(local.id, true);
    invalidateFiberAlignmentMetrics(farFiber.id, true);
    refreshBranchLineViews(local.id);
    refreshBranchLineViews(farFiber.id);
    return std::nullopt;
}

std::optional<QString> LineAnnotationController::placePreparedControl(
    AutoLinkPlacement& placement,
    const AutoLinkPlacementContext& context)
{
    // The automatic link's placement of ONE new control on a session that
    // the caller prepared (makeIntersectionLineSession, the solve backends,
    // the real line model): the geometric prepare + splice, the pre-solve
    // identity validation, the synchronous span re-optimization validated
    // before it is applied, the checked commit and the read-back of the
    // stored control. Every yield is followed by the caller's check.
    // placement.placed records a committed control (a refusal after it must
    // say the control was kept), placement.storedIndex the control's stored
    // index on success. Returns the refusal message.
    namespace la = vc3d::line_annotation;
    const QPointer<LineAnnotationController> alive(this);
    LineAnnotationSession& session = *placement.session;
    // An earlier step of this operation (the other fiber's placement) may
    // have revised this fiber's record through a shared link. Its geometry
    // must be the one the session was prepared from; the revision is then
    // adopted, as open panes adopt such receipts.
    {
        const auto current = readStoredFiber(session.fiberId);
        if (!current || !current->storePin || !session.storePin ||
            current->storePin->geometryRevision != session.storePin->geometryRevision ||
            current->frame != session.frame || current->coordinateIdentity != session.coordinateIdentity) {
            return context.changedMessage;
        }
        session.storePin = current->storePin;
        session.graphCommit = current->graphCommit;
    }
    const size_t countBefore = session.controlPoints.size();
    const std::vector<cv::Vec3d> currentLinePoints = linePointPositions(session.optimizedLine);
    const auto cumulativeArclengths =
        vc3d::fiber_line::cumulativePolylineArclengths(currentLinePoints);
    std::vector<double> controlLinePositions;
    controlLinePositions.reserve(session.controlPoints.size());
    for (const auto& control : session.controlPoints) {
        controlLinePositions.push_back(control.linePosition);
    }
    la::PreparedControlPointEdit prepared;
    try {
        GeometricControlPointEdit edit;
        edit.linePosition = placement.choice.linePosition;
        edit.point = placement.choice.point;
        edit.segmentLength = initialLineDiscretization(
            std::max(2, vc3d::settings::line_annotation::EXTRAPOLATION_DISTANCE_VX_DEFAULT * 2))
            .segmentLength;
        prepared = applyGeometricControlPointEdit(session, currentLinePoints,
                                                  cumulativeArclengths,
                                                  controlLinePositions, edit);
    } catch (const std::exception& ex) {
        return tr("Could not place a control point on %1: %2")
            .arg(placement.name, QString::fromStdString(ex.what()));
    }
    // Pre-solve identity validation on the spliced session: nothing has
    // been published yet, so a violation simply discards the session.
    const auto validateControls =
        [&](const std::vector<la::LineControlPoint>& controls,
            const std::vector<cv::Vec3d>& line) -> std::optional<QString> {
        if (controls.size() != countBefore + 1) {
            return tr("placing the control point changed the control count of %1")
                .arg(placement.name);
        }
        std::vector<cv::Vec3d> positions;
        positions.reserve(controls.size());
        for (const auto& control : controls) {
            positions.push_back(control.volumePoint);
        }
        const auto ordered = la::orderedControlPointLineIndices(positions, line);
        if (!ordered || ordered->size() != controls.size()) {
            return tr("the control points of %1 no longer resolve in line order")
                .arg(placement.name);
        }
        for (size_t i = 0; i + 1 < ordered->size(); ++i) {
            if ((*ordered)[i] >= (*ordered)[i + 1]) {
                return tr("the control points of %1 no longer resolve in line order")
                    .arg(placement.name);
            }
        }
        // The nearest-vertex rule every consumer of this geometry uses (the
        // splice, the span optimizer, the next session) must agree with the
        // ordered scan for every control, on the spliced line AND on the
        // solved line, and so must the solver's own indices.
        for (size_t i = 0; i < controls.size(); ++i) {
            if (vc3d::fiber_line::nearestLinePointIndex(line, positions[i]) != (*ordered)[i] ||
                controls[i].optimizedIndex < 0 ||
                static_cast<size_t>(controls[i].optimizedIndex) != (*ordered)[i]) {
                return tr("%1 passes through one of its control points twice")
                    .arg(placement.name);
            }
        }
        const auto placedCount = std::count_if(positions.begin(), positions.end(),
            [&placement](const cv::Vec3d& p) {
                return pointsApproximatelyEqual(p, placement.choice.point);
            });
        if (placedCount != 1) {
            return tr("the new control point of %1 is not unique").arg(placement.name);
        }
        return std::nullopt;
    };
    if (const auto error = validateControls(session.controlPoints,
                                            linePointPositions(session.optimizedLine))) {
        return tr("Could not place a control point: %1.").arg(*error);
    }
    if (prepared.replacementIndex >= session.controlPoints.size() ||
        !pointsApproximatelyEqual(session.controlPoints[prepared.replacementIndex].volumePoint,
                                  placement.choice.point)) {
        return tr("Could not place a control point on %1.").arg(placement.name);
    }
    // Backends again (a fiber-follow service can have stopped meanwhile),
    // then the solve, result only.
    if (!ensureSessionSolveBackends(session, [&]() { return context.check(true); })) {
        return tr("Could not prepare the solve for %1.").arg(placement.name);
    }
    if (!context.check(true)) {
        return context.changedMessage;
    }
    OptimizationTaskResult task = runFiberModeSolveSynchronously(
        session, prepared.dirtySegmentIndices, "fiber_auto_link_span_opt");
    if (!task.ok) {
        return tr("Re-optimization of %1 failed: %2")
            .arg(placement.name, QString::fromStdString(task.error));
    }
    {
        std::vector<cv::Vec3d> solvedLine;
        solvedLine.reserve(task.result.line.points.size());
        for (const auto& point : task.result.line.points) {
            solvedLine.push_back(point.position);
        }
        if (const auto error = validateControls(task.controlPoints, solvedLine)) {
            return tr("Re-optimization of %1 was rejected: %2").arg(placement.name, *error);
        }
    }
    if (!applyOptimizationTaskResult(session, std::move(task), false,
                                     SessionOptimizationState::Optimized,
                                     "fiber_auto_link_span_opt", false)) {
        return tr("Could not apply the re-optimization of %1.").arg(placement.name);
    }
    if (!alive) {
        return context.changedMessage;
    }
    const auto snapshot = makeStoredFiberSessionSnapshot(session);
    if (prepared.replacementIndex >= snapshot.storedIndexForSessionIndex.size()) {
        return tr("Could not place a control point on %1.").arg(placement.name);
    }
    const int storedIndex = snapshot.storedIndexForSessionIndex[prepared.replacementIndex];
    const uint64_t failuresBefore = _fiberSaveFailureCount;
    saveSessionAsFiber(session);
    if (!alive) {
        return context.changedMessage;
    }
    // The commit, read back before any verdict: a refusal from here on must
    // say whether this control is retained.
    if (const auto own = readStoredFiber(session.fiberId)) {
        placement.placed = storedIndex >= 0 &&
            static_cast<size_t>(storedIndex) < own->controlPoints.size() &&
            pointsApproximatelyEqual(own->controlPoints[static_cast<size_t>(storedIndex)],
                                     placement.choice.point);
    }
    if (_fiberSaveFailureCount != failuresBefore) {
        return tr("Could not save %1.").arg(placement.name);
    }
    // The commit's own generation bump is this operation's.
    *context.expectedGeneration = fiberDataGeneration();
    if (!context.check(true)) {
        return context.changedMessage;
    }
    if (!placement.placed) {
        return tr("The new control point of %1 was not found after saving.").arg(placement.name);
    }
    placement.storedIndex = storedIndex;
    return std::nullopt;
}

LineAnnotationController::AutoLinkChoiceSource
LineAnnotationController::choiceSourceFromStoredFiber(const StoredFiber& fiber) const
{
    AutoLinkChoiceSource source;
    source.linePoints = &fiber.linePoints;
    source.facts = vc3d::line_annotation::autoLinkChoiceFactsFromStoredFiber(fiber);
    return source;
}

std::optional<QString> LineAnnotationController::planAutoLinkChoices(
    std::array<AutoLinkChoiceSide, 2>& sides,
    double* passDistance) const
{
    // The automatic link's choices over plain data (line points, control
    // positions, linked flags, tags, gap spans - base voxels), so a stored
    // fiber and a live session feed the same rule: the ordered-scan /
    // nearest-vertex agreement, the closest 3D pass inside the windows, a
    // control per side (reused within reuseVx when unlinked, else placed).
    namespace la = vc3d::line_annotation;
    namespace al = vc3d::fiber_map::autolink;
    for (AutoLinkChoiceSide& side : sides) {
        const std::vector<cv::Vec3d>& linePoints = *side.source.linePoints;
        const std::vector<cv::Vec3d>& controls = side.source.facts.controls;
        if (linePoints.size() < 2) {
            return tr("%1 has no line to link on.").arg(side.name);
        }
        const auto ordered = la::orderedControlPointLineIndices(controls, linePoints);
        if (!ordered || ordered->size() != controls.size()) {
            return tr("The control points of %1 do not resolve in line order.").arg(side.name);
        }
        // The shared placement machinery (splice, span optimizer) resolves
        // controls by nearest vertex; it is only correct where that agrees
        // with the loader's ordered scan.
        for (size_t c = 0; c < controls.size(); ++c) {
            if (vc3d::fiber_line::nearestLinePointIndex(linePoints, controls[c]) !=
                (*ordered)[c]) {
                return tr("%1 passes through one of its control points twice.").arg(side.name);
            }
        }
        side.orderedIndex = *ordered;
        side.cumulative = vc3d::fiber_line::cumulativePolylineArclengths(linePoints);
    }
    // Only the annotated lines: a manual fiber's extrapolated tails are not
    // fiber, so neither the pass nor a new control may lie on one.
    const auto sideOf = [](const AutoLinkChoiceSide& side) {
        const auto range = vc3d::fiber_line::annotatedLineRange(*side.source.linePoints, side.source.facts.controls);
        al::FiberSide out{side.source.linePoints, &side.cumulative, side.anchorPosition, side.windowVx};
        out.domainLo = double(range.begin);
        out.domainHi = double(range.end - 1);
        return out;
    };
    const al::FiberSide sideA = sideOf(sides[0]);
    const al::FiberSide sideB = sideOf(sides[1]);
    const auto pass = al::findClosestPass(sideA, sideB);
    if (!pass) {
        return tr("Could not find where the fibers pass each other.");
    }
    const auto focusBounds = _state ? _state->activeFocusBounds() : std::nullopt;
    for (size_t s = 0; s < 2; ++s) {
        AutoLinkChoiceSide& side = sides[s];
        al::ControlChoiceInput input;
        input.linePoints = side.source.linePoints;
        input.cumulative = &side.cumulative;
        input.controlLineIndex = side.orderedIndex;
        input.linked = side.source.facts.linked;
        input.kollesisTerminations = side.source.facts.kollesisTerminations;
        input.gapSpans = side.source.facts.gapSpans;
        if (focusBounds) {
            input.inFocusBounds = [bounds = *focusBounds](const cv::Vec3d& p) {
                return contains_point(bounds, p);
            };
            input.focusBox = std::make_pair(
                cv::Vec3d(focusBounds->low[0], focusBounds->low[1], focusBounds->low[2]),
                cv::Vec3d(focusBounds->high[0], focusBounds->high[1], focusBounds->high[2]));
        }
        input.passPosition = s == 0 ? pass->positionA : pass->positionB;
        input.windowLo = s == 0 ? pass->windowLoA : pass->windowLoB;
        input.windowHi = s == 0 ? pass->windowHiA : pass->windowHiB;
        input.reuseVx = side.reuseVx;
        input.minSpacingVx = kMinimumControlPointSpacingBaseVoxels;
        side.choice = al::chooseControlPoint(input);
        if (side.choice.kind == al::ControlChoice::Kind::Refused) {
            return tr("No place for a control point on %1: %2")
                .arg(side.name, QString::fromStdString(side.choice.reason));
        }
    }
    if (passDistance) {
        *passDistance = pass->distance;
    }
    return std::nullopt;
}

LineAnnotationController::FiberMapAutoLinkOutcome
LineAnnotationController::autoLinkFibers(const FiberMapAutoLinkEndpoint& a,
                                         const FiberMapAutoLinkEndpoint& b,
                                         uint64_t mapFiberDataGeneration,
                                         std::function<bool()> mapStillFresh,
                                         const FiberMapAutoLinkParams& params)
{
    // A background save in flight may be storing this fiber: what is read
    // and changed here must start from that save's result.
    if (!joinPublication()) {
        FiberMapAutoLinkOutcome unconfirmed;
        unconfirmed.ok = false;
        unconfirmed.message = unconfirmedSaveMessage();
        return unconfirmed;
    }
    namespace al = vc3d::fiber_map::autolink;
    FiberMapAutoLinkOutcome outcome;
    const auto refuse = [&outcome](const QString& message) {
        outcome.ok = false;
        outcome.message = message;
        return outcome;
    };
    if (fiberDataGeneration() != mapFiberDataGeneration) {
        return refuse(tr("The Fiber Map is stale; press Update."));
    }
    if (a.fiberId == b.fiberId) {
        return refuse(tr("Select two different fibers."));
    }

    // The guard: everything this operation's correctness rests on, checked
    // after every yield. The expected fiber generation is re-captured after
    // this operation's own commits.
    const QPointer<LineAnnotationController> alive(this);
    const uint64_t packageGeneration = _packageGeneration;
    const uint64_t attachmentSequence = _attachmentSequence;
    uint64_t expectedGeneration = fiberDataGeneration();
    const uint64_t saveFailures = _fiberSaveFailureCount;
    const uint64_t focusRevision = _state ? _state->focusBoundsRevision() : 0;
    const auto volume = _state ? _state->currentVolume() : nullptr;
    if (!volume) {
        return refuse(tr("No active volume is loaded."));
    }
    // A structural edit for its whole duration: the same guard a merge or
    // split holds, so neither can start inside one of the yields below.
    if (_structuralEditInProgress) {
        return refuse(tr("A merge, split or link is in progress; try again once it has finished."));
    }
    _structuralEditInProgress = true;
    const auto releaseStructuralEdit = qScopeGuard([this, &alive]() {
        if (alive) {
            _structuralEditInProgress = false;
        }
    });
    const auto check = [&](bool includeGeneration) -> bool {
        if (!alive || _packageGeneration != packageGeneration ||
            _attachmentSequence != attachmentSequence) {
            return false;
        }
        // The active volume (its voxel size, the scale each fiber resolves
        // against) is an input of every physical threshold and of the solve.
        if (!_state || _state->currentVolume() != volume) {
            return false;
        }
        if (includeGeneration && fiberDataGeneration() != expectedGeneration) {
            return false;
        }
        if (_fiberSaveFailureCount != saveFailures ||
            _state->focusBoundsRevision() != focusRevision) {
            return false;
        }
        if (mapStillFresh && !mapStillFresh()) {
            return false;
        }
        for (const auto& pane : _panes) {
            if (pane.session && (pane.session->fiberId == a.fiberId ||
                                 pane.session->fiberId == b.fiberId ||
                                 pane.session->taskState == LineAnnotationSession::TaskState::Running)) {
                return false;
            }
        }
        return true;
    };
    const QString changedMessage = tr("The fibers changed meanwhile; nothing was linked.");
    if (!check(true)) {
        return refuse(changedMessage);
    }

    // Per-fiber working state.
    struct Side {
        const FiberMapAutoLinkEndpoint* endpoint = nullptr;
        std::optional<StoredFiber> fiber;
        QString name;
        double windowVx = 0.0;
        double reuseVx = 0.0;
        al::ControlChoice choice;
        std::shared_ptr<LineAnnotationSession> session;
        int linkedControlIndex = -1;
        bool placed = false;
    };
    std::array<Side, 2> sides;
    sides[0].endpoint = &a;
    sides[1].endpoint = &b;
    // After a committed placement, a refusal says that control stays (a
    // plain, unlinked control point).
    const auto refuseKeeping = [&](const QString& message) {
        QString kept;
        for (const Side& side : sides) {
            if (side.placed) {
                kept += tr(" The new control point placed on %1 was kept (unlinked).")
                            .arg(side.name);
            }
        }
        return refuse(message + kept);
    };
    for (Side& side : sides) {
        side.fiber = readStoredFiber(side.endpoint->fiberId, true);
        if (!side.fiber) {
            return refuse(tr("One of the fibers is no longer in the store; press Update."));
        }
    }
    // Pair eligibility BEFORE anything is mutated.
    if (const auto error = linkPairEligibilityError(*sides[0].fiber, *sides[1].fiber)) {
        return refuse(*error);
    }
    for (Side& side : sides) {
        side.name = fiberDisplayNameFromFileName(side.fiber->fileName);
        if (!fiberInVolume(*side.fiber)) {
            return refuse(tr("%1 is not bound to the active volume.").arg(side.name));
        }
        const double baseVoxelSizeUm = annotationVoxelSizeUm(_state);
        if (!(baseVoxelSizeUm > 0.0) || !std::isfinite(baseVoxelSizeUm)) {
            return refuse(tr("The active volume has no usable voxel size."));
        }
        side.windowVx = params.searchWindowUm / baseVoxelSizeUm;
        side.reuseVx = params.reuseUm / baseVoxelSizeUm;
    }

    // Step 1: choices first (a reuse-only link needs no backend).
    {
        std::array<AutoLinkChoiceSide, 2> choiceSides;
        for (size_t s = 0; s < 2; ++s) {
            choiceSides[s].name = sides[s].name;
            choiceSides[s].source = choiceSourceFromStoredFiber(*sides[s].fiber);
            choiceSides[s].anchorPosition = sides[s].endpoint->linePosition;
            choiceSides[s].windowVx = sides[s].windowVx;
            choiceSides[s].reuseVx = sides[s].reuseVx;
        }
        double passDistance = 0.0;
        if (const auto error = planAutoLinkChoices(choiceSides, &passDistance)) {
            return refuse(*error);
        }
        for (size_t s = 0; s < 2; ++s) {
            sides[s].choice = choiceSides[s].choice;
        }
        // Two reused controls already linked to each other: refuse now.
        if (sides[0].choice.kind == al::ControlChoice::Kind::Reuse &&
            sides[1].choice.kind == al::ControlChoice::Kind::Reuse) {
            for (const FiberBranchRef& branch : sides[0].fiber->branches) {
                if (branch.branchFiberId == sides[1].fiber->id &&
                    branch.controlPointIndex == sides[0].choice.controlIndex &&
                    branch.branchControlPointIndex == sides[1].choice.controlIndex) {
                    return refuse(tr("%1 / CP %2 and %3 / CP %4 are already linked.")
                                      .arg(sides[0].name).arg(sides[0].choice.controlIndex)
                                      .arg(sides[1].name).arg(sides[1].choice.controlIndex));
                }
            }
        }
        outcome.message = tr("3D gap %1 vx").arg(passDistance, 0, 'f', 1);
    }
    const QString gapText = outcome.message;

    // Steps 2-3: backends and the real line model (sampled normals), only
    // for fibers that get a new control, before any edit. The samplers
    // throw on unusable normals; a throw is a refusal, not a crash.
    for (Side& side : sides) {
        if (side.choice.kind != al::ControlChoice::Kind::Place) {
            continue;
        }
        side.session = makeIntersectionLineSession(
            *side.fiber, side.choice.linePosition, cv::Vec3d{0.0, 0.0, 1.0},
            "fiber_auto_link_" + side.fiber->uuid, nullptr);
        side.session->suppressErrorDialogs = false;
        if (!ensureSessionSolveBackends(*side.session, [&]() { return check(true); })) {
            return refuse(tr("Could not prepare the solve for %1.").arg(side.name));
        }
        if (!check(true)) {
            return refuse(changedMessage);
        }
        try {
            if (!prepareSessionLineModel(*side.session, side.fiber->linePoints,
                                         [&]() { return check(true); })) {
                return refuse(tr("Could not prepare the line model of %1.").arg(side.name));
            }
        } catch (const std::exception& ex) {
            return refuse(tr("Could not prepare the line model of %1: %2")
                              .arg(side.name, QString::fromStdString(ex.what())));
        }
        if (!check(true)) {
            return refuse(changedMessage);
        }
    }

    // Step 4: placement, A then B, each committed on its own.
    for (Side& side : sides) {
        if (side.choice.kind == al::ControlChoice::Kind::Reuse) {
            side.linkedControlIndex = side.choice.controlIndex;
            continue;
        }
        AutoLinkPlacement placement;
        placement.session = side.session;
        placement.choice = side.choice;
        placement.name = side.name;
        AutoLinkPlacementContext context;
        context.check = check;
        context.expectedGeneration = &expectedGeneration;
        context.changedMessage = changedMessage;
        const auto error = placePreparedControl(placement, context);
        side.placed = placement.placed;
        if (!alive) {
            return refuse(changedMessage);
        }
        if (error) {
            return refuseKeeping(*error);
        }
        side.linkedControlIndex = placement.storedIndex;
    }

    // Step 5: the link, on the current records, in one checked commit.
    if (!joinPublication()) return refuseKeeping(unconfirmedSaveMessage());
    for (Side& side : sides) {
        side.fiber = readStoredFiber(side.endpoint->fiberId, true);
        if (!side.fiber) {
            return refuseKeeping(changedMessage);
        }
    }
    if (const auto error = linkStoredControlPoints(*sides[0].fiber, sides[0].linkedControlIndex,
                                                   *sides[1].fiber, sides[1].linkedControlIndex,
                                                   /*autoLink=*/true)) {
        return refuseKeeping(*error);
    }
    outcome.ok = true;
    outcome.message = tr("Linked %1 / CP %2 and %3 / CP %4 (%5; %6 on %1, %7 on %3)")
                          .arg(sides[0].name)
                          .arg(sides[0].linkedControlIndex)
                          .arg(sides[1].name)
                          .arg(sides[1].linkedControlIndex)
                          .arg(gapText,
                               sides[0].placed ? tr("new control point") : tr("existing control point"),
                               sides[1].placed ? tr("new control point") : tr("existing control point"));
    return outcome;
}

LineAnnotationController::AutoLinkChoiceSource
LineAnnotationController::choiceSourceFromSession(const LineAnnotationSession& session,
                                                  const std::vector<cv::Vec3d>* linePoints) const
{
    namespace la = vc3d::line_annotation;
    // The generic shape the shared builder takes: positions (base voxels),
    // the session's refs, each control's tags and each span's gap flag.
    std::vector<cv::Vec3d> controls;
    std::vector<std::vector<std::string>> tags;
    std::vector<bool> gaps;
    controls.reserve(session.controlPoints.size());
    for (const auto& control : session.controlPoints) {
        controls.push_back(control.volumePoint);
        tags.push_back(control.tags);
        gaps.push_back(la::spanIsGap(control.segmentToNext));
    }
    AutoLinkChoiceSource source;
    source.linePoints = linePoints;
    source.facts = la::autoLinkChoiceFacts(controls, session.branches, tags, gaps);
    return source;
}

void LineAnnotationController::handleGeneratedLinkNearbyFiber(const std::string& surfaceName,
                                                              uint64_t fiberIdB,
                                                              cv::Vec3f viewerPoint,
                                                              double anchorLinePosition,
                                                              uint64_t anchorLineRevision)
{
    // Phase A, synchronous in the slot: nothing is mutated here.
    const ContextMenuIdentity menuIdentity = _contextMenuIdentity;
    _contextMenuIdentity = ContextMenuIdentity{};
    if (!menuIdentity.valid || menuIdentity.surfaceName != surfaceName) {
        showError(tr("The menu's context is gone; choose Link again."));
        return;
    }
    if (menuIdentity.packageGeneration != _packageGeneration ||
        menuIdentity.attachmentSequence != _attachmentSequence ||
        menuIdentity.fiberGeneration != fiberDataGeneration() ||
        !_state || _state->currentVolume() != menuIdentity.volume) {
        showError(tr("The fibers or the view changed meanwhile; choose Link again."));
        return;
    }
    auto* pane = paneForSurface(surfaceName);
    if (!pane || !pane->session) {
        return;
    }
    const std::shared_ptr<LineAnnotationSession> owned = pane->session;
    LineAnnotationSession& session = *owned;
    if (session.fiberDeleted) {
        showError(tr("This fiber was deleted; it can no longer be edited."),
                  session.suppressErrorDialogs);
        return;
    }
    for (const auto& other : _panes) {
        if (other.session && other.session->taskState == LineAnnotationSession::TaskState::Running) {
            showError(tr("Line optimization is already running."));
            return;
        }
    }
    if (_structuralEditInProgress) {
        showError(tr("A merge, split or link is in progress; try again once it has finished."));
        return;
    }
    if (session.lineRevision != anchorLineRevision) {
        showError(tr("The annotation changed; choose Link again."));
        return;
    }
    if (session.fiberId == 0 || session.fiberId == fiberIdB) {
        showError(tr("Select a marker of a different fiber."));
        return;
    }
    const auto a = readStoredFiber(session.fiberId);
    const auto b = readStoredFiber(fiberIdB);
    if (!a) {
        showError(tr("This annotation has not been saved yet; save it before linking."));
        return;
    }
    if (!b) {
        showError(tr("Could not find fiber %1 for the link.").arg(static_cast<qulonglong>(fiberIdB)));
        return;
    }
    if (const auto error = linkPairEligibilityError(*a, *b)) {
        showError(*error);
        return;
    }
    // The identity verified, the X's point is converted into the session's
    // canonical base voxels (the scale is part of that identity).
    const cv::Vec3f pointB = viewerPoint;
    if (!finitePoint(pointB)) {
        showError(tr("The marker has no finite position."));
        return;
    }
    DialogAutoLinkCapture capture;
    capture.packageGeneration = _packageGeneration;
    capture.attachmentSequence = _attachmentSequence;
    capture.volume = _state->currentVolume();
    capture.surfaceName = surfaceName;
    capture.session = owned;
    capture.fiberIdA = a->id;
    capture.lineRevision = session.lineRevision;
    capture.anchorLinePosition = anchorLinePosition;
    capture.extrapolationLimitVx =
        pane->dialog ? pane->dialog->maxControlPointExtrapolationDistanceVx() : 0;
    capture.fiberIdB = b->id;
    capture.pointB = toVec3d(pointB);
    // The structural guard is reserved here and handed to the callback (as
    // the merge does), so nothing structural can slip in between the enqueue
    // and the execution; the callback's scope guard releases it.
    _structuralEditInProgress = true;
    const QPointer<LineAnnotationController> self(this);
    QMetaObject::invokeMethod(
        this,
        [self, capture]() {
            if (!self) {
                return;
            }
            const auto release = qScopeGuard([self]() {
                if (self) {
                    self->_structuralEditInProgress = false;
                }
            });
            self->runDialogAutoLink(capture);
        },
        Qt::QueuedConnection);
}

void LineAnnotationController::runDialogAutoLink(const DialogAutoLinkCapture& c)
{
    namespace al = vc3d::fiber_map::autolink;
    const QPointer<LineAnnotationController> alive(this);
    const auto refuse = [&](const QString& message) {
        Logger()->warn("Line annotation auto-link refused: {}", message.toStdString());
        if (alive) {
            showError(message);
        }
    };
    const QString changedMessage = tr("The fibers changed meanwhile; nothing was linked.");
    const auto identityOnly = [&]() -> bool {
        return alive && _packageGeneration == c.packageGeneration &&
               _attachmentSequence == c.attachmentSequence && _state &&
               _state->currentVolume() == c.volume;
    };
    const auto paneIntact = [&]() {
        auto* pane = paneForSurface(c.surfaceName);
        return pane && pane->session == c.session;
    };
    if (!identityOnly()) {
        return refuse(changedMessage);
    }
    if (!paneIntact()) {
        return refuse(tr("The annotation was closed; nothing was linked."));
    }
    LineAnnotationSession& sessionA = *c.session;
    if (sessionA.lineRevision != c.lineRevision) {
        return refuse(tr("The annotation changed meanwhile; choose Link again."));
    }
    const QString nameA = fiberDisplayName(c.fiberIdA);
    const QString nameB = fiberDisplayName(c.fiberIdB);

    // The OTHER fiber's dialogs and dialog-less sessions are finalized,
    // saved and closed; this pane stays. Then the structural preflight.
    {
        const FiberMapAutoLinkOutcome prepared =
            prepareAutoLinkParticipants({c.fiberIdB}, c.surfaceName);
        if (!alive) {
            return;
        }
        if (!prepared.ok) {
            return refuse(prepared.message);
        }
    }

    // The guard, checked after every yield from here on. The expected
    // fiber generation is captured after the preparation and advanced only
    // over this operation's own commits.
    uint64_t expectedGeneration = fiberDataGeneration();
    const uint64_t saveFailures = _fiberSaveFailureCount;
    const uint64_t focusRevision = _state ? _state->focusBoundsRevision() : 0;
    // A's predicate by stage: the captured revision until A's geometric
    // mutation; while the placement tail runs either that or the control
    // already present and unlinked (the tail bumps the revision before its
    // manual-mode materialization can yield); afterwards the placed control
    // present and unlinked.
    enum class Stage { BeforePlacement, Placing, PlacedUnlinked };
    Stage stage = Stage::BeforePlacement;
    std::optional<cv::Vec3d> placedPointA;
    const auto placedControlUnlinked = [&]() {
        if (!placedPointA) {
            return false;
        }
        for (size_t i = 0; i < sessionA.controlPoints.size(); ++i) {
            if (pointsApproximatelyEqual(sessionA.controlPoints[i].volumePoint, *placedPointA)) {
                return !controlPointHasBranchLink(sessionA.branches, i);
            }
        }
        return false;
    };
    const auto check = [&](bool includeGeneration) -> bool {
        if (!identityOnly() || !paneIntact()) {
            return false;
        }
        if (includeGeneration && fiberDataGeneration() != expectedGeneration) {
            return false;
        }
        if (_fiberSaveFailureCount != saveFailures ||
            _state->focusBoundsRevision() != focusRevision) {
            return false;
        }
        auto* pane = paneForSurface(c.surfaceName);
        if (pane->dialog &&
            pane->dialog->maxControlPointExtrapolationDistanceVx() != c.extrapolationLimitVx) {
            return false;
        }
        switch (stage) {
        case Stage::BeforePlacement:
            if (sessionA.lineRevision != c.lineRevision ||
                sessionA.taskState == LineAnnotationSession::TaskState::Running) {
                return false;
            }
            break;
        case Stage::Placing:
            if (sessionA.lineRevision != c.lineRevision && !placedControlUnlinked()) {
                return false;
            }
            break;
        case Stage::PlacedUnlinked:
            if (!placedControlUnlinked()) {
                return false;
            }
            break;
        }
        for (const auto& other : _panes) {
            if (other.session && other.session != c.session &&
                (other.session->fiberId == c.fiberIdB ||
                 other.session->taskState == LineAnnotationSession::TaskState::Running)) {
                return false;
            }
        }
        return true;
    };
    if (!check(true)) {
        return refuse(changedMessage);
    }
    // B as it is now, base voxels; A over its live session.
    auto fiberB = readStoredFiber(c.fiberIdB, true);
    if (!fiberB || !readStoredFiber(c.fiberIdA)) {
        return refuse(changedMessage);
    }
    FiberMapAutoLinkParams params;
    if (!fiberInVolume(*fiberB)) {
        return refuse(tr("%1 is not bound to the active volume.").arg(nameB));
    }
    const double voxel = annotationVoxelSizeUm(_state);
    if (!(voxel > 0.0) || !std::isfinite(voxel)) {
        return refuse(tr("The active volume has no usable voxel size."));
    }
    const std::vector<cv::Vec3d> lineA = linePointPositions(sessionA.optimizedLine);
    const auto anchorB = al::nearestLinePosition(fiberB->linePoints, c.pointB);
    if (!anchorB) {
        return refuse(tr("%1 has no line to link on.").arg(nameB));
    }
    std::array<AutoLinkChoiceSide, 2> choiceSides;
    choiceSides[0].name = nameA;
    choiceSides[0].source = choiceSourceFromSession(sessionA, &lineA);
    choiceSides[0].anchorPosition =
        std::clamp(c.anchorLinePosition, 0.0, static_cast<double>(std::max<size_t>(lineA.size(), 1) - 1));
    choiceSides[0].windowVx = params.searchWindowUm / voxel;
    choiceSides[0].reuseVx = params.reuseUm / voxel;
    choiceSides[1].name = nameB;
    choiceSides[1].source = choiceSourceFromStoredFiber(*fiberB);
    choiceSides[1].anchorPosition = *anchorB;
    choiceSides[1].windowVx = params.searchWindowUm / voxel;
    choiceSides[1].reuseVx = params.reuseUm / voxel;
    double passDistance = 0.0;
    if (const auto error = planAutoLinkChoices(choiceSides, &passDistance)) {
        return refuse(*error);
    }
    AutoLinkChoiceSide& sideA = choiceSides[0];
    AutoLinkChoiceSide& sideB = choiceSides[1];
    if (sideA.choice.kind == al::ControlChoice::Kind::Reuse &&
        sideB.choice.kind == al::ControlChoice::Kind::Reuse) {
        for (const FiberBranchRef& branch : sessionA.branches) {
            if (branch.branchFiberId == c.fiberIdB &&
                branch.controlPointIndex == sideA.choice.controlIndex &&
                branch.branchControlPointIndex == sideB.choice.controlIndex) {
                return refuse(tr("%1 / CP %2 and %3 / CP %4 are already linked.")
                                  .arg(nameA).arg(sideA.choice.controlIndex)
                                  .arg(nameB).arg(sideB.choice.controlIndex));
            }
        }
    }
    // A's placement limit (the manual handler's rule): checked on the chosen
    // position now and again right before A's mutation.
    const auto withinLimitA = [&]() {
        if (sideA.choice.kind != al::ControlChoice::Kind::Place || c.extrapolationLimitVx <= 0) {
            return true;
        }
        std::vector<double> controlLinePositions;
        for (const auto& control : sessionA.controlPoints) {
            controlLinePositions.push_back(control.linePosition);
        }
        return vc3d::fiber_line::linePositionWithinControlExtrapolationDistance(
            sideA.cumulative, sideA.choice.linePosition, controlLinePositions,
            static_cast<double>(c.extrapolationLimitVx));
    };
    if (!withinLimitA()) {
        return refuse(tr("The pass lies beyond the placement limit of this annotation."));
    }

    // Refusals after a control was committed say so.
    AutoLinkPlacement placementB;
    placementB.name = nameB;
    bool placedA = false;
    const auto refuseKeeping = [&](const QString& message) {
        QString kept;
        if (placementB.placed) {
            kept += tr(" The new control point placed on %1 was kept (unlinked).").arg(nameB);
        }
        if (placedA) {
            kept += tr(" The new control point placed on %1 was kept (unlinked).").arg(nameA);
        }
        refuse(message + kept);
    };

    // B: preparation then placement, before anything touches A.
    int linkedIndexB = -1;
    if (sideB.choice.kind == al::ControlChoice::Kind::Reuse) {
        linkedIndexB = sideB.choice.controlIndex;
    } else {
        placementB.session = makeIntersectionLineSession(
            *fiberB, sideB.choice.linePosition, cv::Vec3d{0.0, 0.0, 1.0},
            "fiber_auto_link_" + fiberB->uuid, nullptr);
        placementB.session->suppressErrorDialogs = false;
        placementB.choice = sideB.choice;
        if (!ensureSessionSolveBackends(*placementB.session, [&]() { return check(true); })) {
            return refuse(tr("Could not prepare the solve for %1.").arg(nameB));
        }
        if (!check(true)) {
            return refuse(changedMessage);
        }
        try {
            if (!prepareSessionLineModel(*placementB.session, fiberB->linePoints,
                                         [&]() { return check(true); })) {
                return refuse(tr("Could not prepare the line model of %1.").arg(nameB));
            }
        } catch (const std::exception& ex) {
            return refuse(tr("Could not prepare the line model of %1: %2")
                              .arg(nameB, QString::fromStdString(ex.what())));
        }
        if (!check(true)) {
            return refuse(changedMessage);
        }
        AutoLinkPlacementContext context;
        context.check = check;
        context.expectedGeneration = &expectedGeneration;
        context.changedMessage = changedMessage;
        const auto error = placePreparedControl(placementB, context);
        if (!alive) {
            return;
        }
        if (error) {
            return refuseKeeping(*error);
        }
        linkedIndexB = placementB.storedIndex;
    }

    // A: the interactive placement tail with an explicitly empty collapse
    // set, after the preparation yields and the limit re-check.
    size_t linkedIndexA = 0;
    if (sideA.choice.kind == al::ControlChoice::Kind::Reuse) {
        linkedIndexA = static_cast<size_t>(sideA.choice.controlIndex);
    } else {
        if (!prepareSessionForControlPlacement(c.surfaceName, c.session,
                                               [&]() { return check(true); })) {
            return refuseKeeping(tr("Could not prepare %1 for the placement.").arg(nameA));
        }
        if (!check(true)) {
            return refuseKeeping(changedMessage);
        }
        if (!withinLimitA()) {
            return refuseKeeping(tr("The pass lies beyond the placement limit of this annotation."));
        }
        const std::vector<cv::Vec3d> currentLinePoints = linePointPositions(sessionA.optimizedLine);
        const auto cumulative = vc3d::fiber_line::cumulativePolylineArclengths(currentLinePoints);
        std::vector<double> controlLinePositions;
        for (const auto& control : sessionA.controlPoints) {
            controlLinePositions.push_back(control.linePosition);
        }
        GeometricControlPointEdit edit;
        edit.linePosition = sideA.choice.linePosition;
        edit.point = sideA.choice.point;
        placedPointA = sideA.choice.point;
        stage = Stage::Placing;
        const auto index = placeControlInSession(
            c.surfaceName, c.session, currentLinePoints, cumulative, controlLinePositions,
            std::move(edit), [&]() { return check(true); },
            [&]() {
                // The tail's own mutation and commits are done: the control
                // is placed, the expectation advances over them.
                stage = Stage::PlacedUnlinked;
                expectedGeneration = fiberDataGeneration();
            });
        if (!alive) {
            return;
        }
        if (paneIntact()) {
            for (size_t i = 0; i < sessionA.controlPoints.size(); ++i) {
                if (pointsApproximatelyEqual(sessionA.controlPoints[i].volumePoint,
                                             sideA.choice.point)) {
                    placedA = true;
                    linkedIndexA = i;
                    break;
                }
            }
        }
        if (!placedA || !index || *index != linkedIndexA) {
            return refuseKeeping(tr("Could not place a control point on %1.").arg(nameA));
        }
        stage = Stage::PlacedUnlinked;
        expectedGeneration = fiberDataGeneration();
        if (!check(true)) {
            return refuseKeeping(changedMessage);
        }
    }

    // The link: one checked commit of A's session and B's current record.
    if (linkedIndexB < 0 || linkedIndexA >= sessionA.controlPoints.size()) {
        return refuseKeeping(changedMessage);
    }
    if (const auto error = linkSessionControlToStoredControl(
            c.surfaceName, c.session, linkedIndexA, c.fiberIdB, linkedIndexB,
            /*adjacent=*/false, /*autoLink=*/true)) {
        return refuseKeeping(*error);
    }
    Logger()->info("Line annotation auto-link: linked {} / CP {} and {} / CP {} (3D gap {:.1f} vx; {} on {}, {} on {})",
                   nameA.toStdString(), linkedIndexA, nameB.toStdString(), linkedIndexB, passDistance,
                   placedA ? "new control point" : "existing control point", nameA.toStdString(),
                   placementB.placed ? "new control point" : "existing control point",
                   nameB.toStdString());
}

void LineAnnotationController::openFiberAtControlPoint(uint64_t fiberId, int controlPointIndex)
{
    openFiberWithControlPoint(fiberId, controlPointIndex, std::nullopt);
}

void LineAnnotationController::openFiberAtLinePointIndex(uint64_t fiberId, int linePointIndex)
{
    openFiberWithControlPoint(fiberId, std::nullopt, linePointIndex);
}

void LineAnnotationController::openFiberSpan(uint64_t fiberId,
                                             int firstControlIndex,
                                             int secondControlIndex)
{
    openFiberWithControlPoint(fiberId,
                              std::nullopt,
                              std::nullopt,
                              std::make_pair(firstControlIndex, secondControlIndex));
}

void LineAnnotationController::openFiberWithControlPoint(uint64_t fiberId,
                                                         std::optional<int> controlPointIndex,
                                                         std::optional<int> linePointIndex,
                                                         std::optional<std::pair<int, int>> spanControlIndices,
                                                         bool collectionInspection,
                                                         const ApprovalOpen* approval)
{
    // A debounced autosave of this fiber's still-open session must reach the
    // store first, or the replacement session would carry (and later re-save)
    // the pre-solve geometry over the newer state.
    flushAllPendingSessionAutoSaves();
    const auto readFiber = [&]() -> std::optional<StoredFiber> {
        try {
            auto fiber = readStoredFiber(fiberId, true);
            if (!fiber) showError(tr("Fiber %1 is not in the attached object store.").arg(fiberId));
            else if (!fiber->editorError.empty()) { showError(QString::fromStdString(fiber->editorError)); return std::nullopt; }
            return fiber;
        } catch (const std::exception& error) {
            showError(QString::fromUtf8(error.what()));
            return std::nullopt;
        }
    };
    if (!readFiber()) return;
    if (!ensureFiberInVolume(fiberId, true)) return;
    // Closing the open dialogs saves them, and saving a link revises this
    // fiber too: pin the revision that is current after the close. A stretch
    // of a cycle is prepared for a window openCycleApproval made room for.
    if (!(approval && approval->prepared) && !prepareForUserFacingLineAnnotationOpen()) return;
    // Binding the coordinates publishes a new revision; open the current one.
    auto stored = readFiber();
    if (!stored) return;
    const StoredFiber& fiber = *stored;
    const std::optional<cv::Vec3d> seedOnlyPoint =
        vc3d::line_annotation::storedSinglePointFiberSeed(
            vc3d::line_annotation::storedControlPointPositions(fiber.controlPoints),
            fiber.linePoints);
    if (!seedOnlyPoint && fiber.linePoints.empty()) {
        showError(tr("Fiber %1 has no line points.").arg(fiberId));
        return;
    }

    auto session = std::make_shared<LineAnnotationSession>();
    session->suppressErrorDialogs = _errorDialogsSuppressed;
    session->fiberId = fiber.id;
    session->fiberUuid = fiber.uuid;
    session->storePin = fiber.storePin;
    session->graphCommit = fiber.graphCommit;
    session->fiberUsername = fiber.username;
    session->fiberStartedAt = fiber.startedAt;
    session->fiberSequence = fiber.sequence;
    session->fiberFileName = fiber.fileName;
    session->fiberManualHvTag = fiber.manualHvTag;
    session->fiberTags = fiber.tags;
    session->fiberWidth = fiber.width;
    session->fiberWidthGapFraction = fiber.widthGapFraction;
    session->fiberOptimizationMode = fiber.optimizationMode;
    session->modelOnly = fiber.modelOnly;
    session->coordinateIdentity = fiber.coordinateIdentity;
    session->frame = fiber.frame;
    session->branches = fiber.branches;
    session->disableInitialGeneratedHoverFollow =
        controlPointIndex.has_value() || linePointIndex.has_value() ||
        spanControlIndices.has_value();
    session->initialFitWholeLine = collectionInspection;
    session->readOnly = true;
    session->suppressFiberSave = true;
    session->editingAvailable = !fiber.readOnly;
    // The user's opens may start editable; agent-driven (suppressed) opens
    // and collection inspections stay read-only until editing is requested.
    const bool openEditable = [&] {
        if (fiber.readOnly || collectionInspection || _errorDialogsSuppressed || !_applyOpenFibersEditable ||
            approval) {
            return false;
        }
        QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
        return settings.value(vc3d::settings::line_annotation::OPEN_FIBERS_EDITABLE,
                              vc3d::settings::line_annotation::OPEN_FIBERS_EDITABLE_DEFAULT).toBool();
    }();

    if (seedOnlyPoint) {
        // A single-point fiber has no line yet; enabling editing traces it.
        const cv::Vec3d seedPoint = *seedOnlyPoint;
        session->seedPoint = seedPoint;
        session->focusedLinePosition = 0.0;
        session->focusedControlPoint = seedPoint;
        session->initialDirectionMode = InitialDirectionMode::ZInOut;
        const cv::Vec3d sourceSliceNormal =
            seedTraceSourceNormalForStoredFiber(fiber, controlPointIndex, seedPoint);

        if (!ensureDatasetForSession(*session, false)) {
            return;
        }

        CChunkedVolumeViewer::CameraState camera;
        camera.scale = 1.0f;
        auto sourcePlane = std::make_shared<PlaneSurface>(
            toVec3f(seedPoint),
            toVec3f(sourceSliceNormal));
        const std::string surfaceName = nextSurfaceName();
        if (launchSession(SourceKind::Plane,
                          surfaceName,
                          std::move(sourcePlane),
                          camera,
                          sourceSliceNormal,
                          session) &&
            openEditable) {
            enableSessionEditing(surfaceName);
        }
        return;
    }

    const StoredFiber& reopeningFiber = fiber;
    session->focusedLinePosition = static_cast<double>(reopeningFiber.linePoints.size() / 2);
    session->focusedControlPoint = reopeningFiber.controlPoints.empty()
        ? std::optional<cv::Vec3d>{}
        : std::optional<cv::Vec3d>{reopeningFiber.controlPoints[reopeningFiber.controlPoints.size() / 2]};

    if (!ensureDatasetForSession(*session, false)) {
        return;
    }

    try {
        if (session->modelOnly && !ensureFiberFollowService(session->suppressErrorDialogs)) return;
        session->inspectionFrameOnly = !session->normalSampler && !session->modelOnly;
        session->optimizedLine = session->modelOnly
            ? FiberFollowService::instance().lineModel(reopeningFiber.linePoints,
                annotationVoxelSizeUm(_state))
            : session->inspectionFrameOnly
            ? vc::lasagna::lineModelForInspection(reopeningFiber.linePoints)
            : lineModelFromPoints(reopeningFiber.linePoints, session->normalSampler.get());
        ++session->lineRevision;
        session->fiberMetricsMatchStoredFiber = true;
    } catch (const std::exception& ex) {
        showError(tr("Could not reopen fiber %1: %2")
                      .arg(fiberId)
                      .arg(QString::fromStdString(ex.what())),
                  session->suppressErrorDialogs);
        return;
    }

    session->controlPoints.clear();
    session->controlPoints.reserve(reopeningFiber.controlPoints.size());
    double seedDistance = std::numeric_limits<double>::infinity();
    int seedControl = -1;
    for (size_t i = 0; i < reopeningFiber.controlPoints.size(); ++i) {
        const cv::Vec3d& controlPoint = reopeningFiber.controlPoints[i];
        int bestIndex = 0;
        double bestDistance = std::numeric_limits<double>::infinity();
        for (size_t lineIndex = 0; lineIndex < reopeningFiber.linePoints.size(); ++lineIndex) {
            const cv::Vec3d delta = reopeningFiber.linePoints[lineIndex] - controlPoint;
            const double distance = std::sqrt(delta.dot(delta));
            if (distance < bestDistance) {
                bestDistance = distance;
                bestIndex = static_cast<int>(lineIndex);
            }
        }
        vc3d::line_annotation::LineControlPoint control;
        control.linePosition = static_cast<double>(bestIndex);
        control.volumePoint = controlPoint;
        control.optimizedIndex = bestIndex;
        control.segmentToNext = reopeningFiber.controlPoints[i].segmentToNext;
        control.tags = reopeningFiber.controlPoints[i].tags;
        control.displayNormal = reopeningFiber.controlPoints[i].displayNormal;
        control.direction = reopeningFiber.controlPoints[i].direction;
        control.storeId = reopeningFiber.controlPoints[i].storeId;
        control.displayNormalSource = reopeningFiber.controlPoints[i].displayNormalSource;
        session->controlPoints.push_back(control);

        const double centerDistance = std::abs(control.linePosition -
            static_cast<double>(reopeningFiber.linePoints.size() - 1) * 0.5);
        if (centerDistance < seedDistance) {
            seedDistance = centerDistance;
            seedControl = static_cast<int>(i);
        }
    }
    if (!session->controlPoints.empty()) {
        std::optional<std::pair<double, double>> spanLineRange;
        if (linePointIndex &&
            *linePointIndex >= 0 &&
            *linePointIndex < static_cast<int>(reopeningFiber.linePoints.size())) {
            double bestLineDistance = std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < session->controlPoints.size(); ++i) {
                const auto& control = session->controlPoints[i];
                if (!std::isfinite(control.linePosition)) {
                    continue;
                }
                const double distance = std::abs(
                    control.linePosition - static_cast<double>(*linePointIndex));
                if (distance < bestLineDistance) {
                    bestLineDistance = distance;
                    seedControl = static_cast<int>(i);
                }
            }
        } else if (controlPointIndex &&
            *controlPointIndex >= 0 &&
            *controlPointIndex < static_cast<int>(session->controlPoints.size())) {
            seedControl = *controlPointIndex;
        } else if (spanControlIndices) {
            const int first = spanControlIndices->first;
            const int second = spanControlIndices->second;
            if (first >= 0 &&
                second >= 0 &&
                first < static_cast<int>(session->controlPoints.size()) &&
                second < static_cast<int>(session->controlPoints.size()) &&
                first != second) {
                const auto& firstControl = session->controlPoints[static_cast<size_t>(first)];
                const auto& secondControl = session->controlPoints[static_cast<size_t>(second)];
                if (std::isfinite(firstControl.linePosition) &&
                    std::isfinite(secondControl.linePosition)) {
                    const double start = std::min(firstControl.linePosition,
                                                  secondControl.linePosition);
                    const double end = std::max(firstControl.linePosition,
                                                secondControl.linePosition);
                    spanLineRange = std::make_pair(start, end);
                    const double center = (start + end) * 0.5;
                    seedControl = std::abs(firstControl.linePosition - center) <=
                                      std::abs(secondControl.linePosition - center)
                        ? first
                        : second;
                }
            }
        }
        if (seedControl < 0) {
            seedControl = 0;
        }
        session->controlPoints[static_cast<size_t>(seedControl)].isSeed = true;
        session->seedPoint = session->controlPoints[static_cast<size_t>(seedControl)].volumePoint;
        session->optimizedLine.displayFrameAnchorIndex =
            session->controlPoints[static_cast<size_t>(seedControl)].optimizedIndex;
        session->focusedLinePosition =
            session->controlPoints[static_cast<size_t>(seedControl)].linePosition;
        session->focusedControlPoint =
            session->controlPoints[static_cast<size_t>(seedControl)].volumePoint;
        if (spanLineRange) {
            const double center = (spanLineRange->first + spanLineRange->second) * 0.5;
            session->focusedLinePosition = std::clamp(
                center,
                0.0,
                static_cast<double>(reopeningFiber.linePoints.size() - 1));
            session->focusedControlPoint =
                interpolatedPointAtLinePosition(reopeningFiber.linePoints, session->focusedLinePosition);
            session->initialStripLinePositionRange = spanLineRange;
        }
    }
    setSessionOptimizationState(*session, SessionOptimizationState::Optimized);
    if (approval) {
        QString approvalError;
        if (!loadApprovalLayer(*session, *approval, &approvalError)) {
            showError(tr("The fiber was not opened for approval: %1").arg(approvalError));
            return;
        }
        if (approval->prepared) {
            *approval->prepared = std::move(session);
            return;
        }
    }

    CChunkedVolumeViewer::CameraState camera;
    camera.scale = 1.0f;
    const cv::Vec3d origin = session->focusedControlPoint.value_or(
        reopeningFiber.linePoints.empty()
            ? cv::Vec3d{0.0, 0.0, 0.0}
            : reopeningFiber.linePoints[static_cast<size_t>(std::clamp(
                  static_cast<int>(std::llround(session->focusedLinePosition)),
                  0,
                  static_cast<int>(reopeningFiber.linePoints.size() - 1)))]
    );
    const cv::Vec3d displayOrigin = origin;
    auto sourcePlane = std::make_shared<PlaneSurface>(
        cv::Vec3f{static_cast<float>(displayOrigin[0]),
                  static_cast<float>(displayOrigin[1]),
                  static_cast<float>(displayOrigin[2])},
        cv::Vec3f{0.0f, 0.0f, 1.0f});
    const std::string surfaceName = nextSurfaceName();
    if (launchSession(SourceKind::Plane,
                      surfaceName,
                      sourcePlane,
                      camera,
                      {0.0, 0.0, 1.0},
                      std::move(session)) &&
        openEditable) {
        enableSessionEditing(surfaceName);
    }
}

vc3d::line_annotation::FiberDeleteOutcome LineAnnotationController::deleteFibers(
    std::vector<uint64_t> fiberIds)
{
    // A background save in flight may be storing this fiber: what is read
    // and changed here must start from that save's result.
    if (!joinPublicationOrReport()) {
        vc3d::line_annotation::FiberDeleteOutcome unconfirmed;
        unconfirmed.error = unconfirmedSaveMessage().toStdString();
        unconfirmed.aborted = true;
        return unconfirmed;
    }
    vc3d::line_annotation::FiberDeleteOutcome outcome;
    std::vector<std::string> uuids;
    for (const auto id : fiberIds) if (auto uuid = fiberUuidForId(id); !uuid.empty()) uuids.push_back(std::move(uuid));
    std::vector<StoredFiber> retired;
    try { retired = readStoredFibers(uuids); }
    catch (const std::exception& error) {
        outcome.error = error.what(); outcome.aborted = true;
        showError(tr("Could not retire fibers: %1").arg(QString::fromUtf8(error.what())));
        return outcome;
    }
    for (const auto& fiber : retired) outcome.requested.push_back({fiber.id,fiber.uuid});
    if (retired.empty()) return outcome;
    try {
        // Retirement removes every incident link in the same checked action.
        std::vector<FiberSaveSnapshot> noEdits;
        commitFiberStoreAction(noEdits,retired);
        for (const auto& fiber : retired) {
            outcome.deleted.push_back({fiber.id,fiber.uuid});
            outcome.deletedIds.push_back(fiber.id);
        }
        // Retired UUIDs remain in history; old workers cannot recreate them.
        refreshChangedStoreFibers();
        for (const auto& fiber : retired) emit fiberRetired(QString::fromStdString(fiber.uuid));
    } catch (const std::exception& error) {
        outcome.error = error.what(); outcome.aborted = true;
        refreshChangedStoreFibers();
        showError(tr("Could not retire fibers: %1").arg(QString::fromUtf8(error.what())));
    }
    return outcome;
}

void LineAnnotationController::renameFiberFile(uint64_t fiberId)
{
    // A background save in flight may be storing this fiber: what is read
    // and changed here must start from that save's result.
    if (!joinPublicationOrReport()) return;
    const auto original = readStoredFiber(fiberId);
    if (!original) return;
    bool accepted = false;
    const auto name = QInputDialog::getText(_parentWidget.data(),tr("Rename Fiber"),tr("Name:"),
        QLineEdit::Normal,QString::fromStdString(fs::path(original->fileName).stem().string()),&accepted).trimmed();
    if (!accepted || name.isEmpty()) return;
    try {
        StoredFiber renamed = *original; renamed.fileName = name.toStdString()+".json";
        commitFibers({&renamed});
        // Names are labels; UUIDs and runtime handles survive a rename.
        for (const auto& pane : _panes) if (pane.session && pane.session->fiberId == fiberId) {
            pane.session->fiberFileName = renamed.fileName;
            if (pane.dialog) pane.dialog->setFiberDisplayName(fiberDisplayNameFromFileName(renamed.fileName));
        }
    } catch (const std::exception& error) {
        showError(tr("Could not rename fiber: %1").arg(QString::fromUtf8(error.what())));
    }
}

void LineAnnotationController::importFibers()
{
    if (!_state || !_state->storeFor("fiber")) {
        showError(tr("Attach an object store before importing fibers."));
        return;
    }
    const auto options = showFiberJsonPathDialog(_parentWidget.data(), true, currentVolpkgRoot());
    if (!options) {
        return;
    }

    QString errorMessage;
    int imported = 0;
    int skipped = 0;
    if (!importFibersFromPath(options->path, &errorMessage,
                              &imported, &skipped)) {
        showError(errorMessage);
        return;
    }
    QMessageBox::information(_parentWidget.data(),
                             tr("Import Fibers"),
                             skipped > 0
                                 ? tr("Imported %1 fiber(s). Skipped %2 invalid JSON item(s).")
                                       .arg(imported)
                                       .arg(skipped)
                                 : tr("Imported %1 fiber(s).").arg(imported));
}

bool LineAnnotationController::importFibersFromPath(const fs::path& importPath,
                                                    QString* errorMessage,
                                                    int* importedCount,
                                                    int* skippedCount)
{
    if (importedCount) {
        *importedCount = 0;
    }
    if (skippedCount) {
        *skippedCount = 0;
    }
    if (_structuralEditInProgress) {
        if (errorMessage) {
            *errorMessage = tr("A merge, split or link is in progress; import once it has finished.");
        }
        return false;
    }
    if (!_state || !_state->storeFor("fiber")) {
        if(errorMessage) *errorMessage=tr("Attach an object store before importing fibers.");
        return false;
    }
    try {
        const auto report = vc::objects::ingestGeometrySource(*_state->objectStoreSession(),
                                                              *_state->storeFor("fiber"), "fiber", importPath);
        if (!report.problems.empty()) {
            if (errorMessage) *errorMessage = tr("Could not import fibers: %1").arg(QString::fromStdString(report.problems.front()));
            return false;
        }
        if (importedCount) *importedCount = int(report.ingested);
        return true;
    } catch (const std::exception& ex) {
        if (errorMessage) *errorMessage = tr("Could not import fibers: %1").arg(QString::fromUtf8(ex.what()));
        return false;
    }
}

void LineAnnotationController::exportFibers()
{
    // Publish pending session edits before exporting the attached store.
    flushAllPendingSessionAutoSaves();

    const fs::path defaultDir = currentVolpkgRoot();
    const auto options = showFiberJsonPathDialog(_parentWidget.data(), false, defaultDir);
    if (!options) {
        return;
    }

    QString errorMessage;
    int exported = 0;
    if (!exportFibersToPath(options->path, &errorMessage, &exported)) {
        showError(errorMessage);
        return;
    }
    QMessageBox::information(_parentWidget.data(),
                             tr("Export Fibers"),
                             tr("Exported %1 fiber(s) to %2.")
                                 .arg(exported)
                                 .arg(QString::fromStdString(options->path.string())));
}

bool LineAnnotationController::exportFibersToPath(const fs::path& exportPath,
                                                  QString* errorMessage,
                                                  int* exportedCount)
{
    // Publish pending edits before reading a consistent store snapshot.
    flushAllPendingSessionAutoSaves();
    settlePublicationWork();
    if (exportedCount) {
        *exportedCount = 0;
    }
    if (_publication) {
        // Edits are still queued behind a save the store does not confirm:
        // the export would be written without them.
        if (errorMessage)
            *errorMessage = tr("The object store has not confirmed the previous save yet; try again in a moment.");
        return false;
    }

    try {
        const auto connection = _state->objectStoreSession();
        const auto attachment = _state->storeFor("fiber");
        if (!attachment) throw std::runtime_error("Attach an object store before exporting fibers");
        nlohmann::json root{{"type", "vc3d_fiber_collection"}, {"version", 1},
                            {"point_collections", nlohmann::json::array()}};
        connection->readStore(*attachment, [&](const vc::objects::StoreReader& reader, const auto&) {
            for (const auto& [uuid, document] : vc::objects::fiberNetworkJson(reader, currentFiberVersions(reader)))
                root["point_collections"].push_back(nlohmann::json::parse(document));
        });

        if (root["point_collections"].empty()) {
            if (errorMessage) *errorMessage = tr("There are no fibers to export.");
            return false;
        }
        writeJsonAtomic(exportPath, root);
        if (exportedCount) {
            *exportedCount = static_cast<int>(root["point_collections"].size());
        }
        return true;
    } catch (const std::exception& ex) {
        if (errorMessage) {
            *errorMessage =
                tr("Could not export fibers: %1").arg(QString::fromStdString(ex.what()));
        }
        return false;
    }
}

void LineAnnotationController::setFiberManualHvTag(uint64_t fiberId, const QString& tag)
{
    // A background save in flight may be storing this fiber: what is read
    // and changed here must start from that save's result.
    if (!joinPublicationOrReport()) return;
    const auto normalizedTag = vc::fiber_tracer::fiberHvTagToString(
        vc::fiber_tracer::fiberHvTagFromString(tag.toStdString()));
    const std::string manualTag = normalizedTag == "unknown" ? std::string{} : normalizedTag;

    auto fiber = readStoredFiber(fiberId);
    if (!fiber) {
        showError(tr("Fiber %1 is not in the attached object store.").arg(fiberId));
        return;
    }
    fiber->manualHvTag = manualTag;
    try {
        commitFibers({&*fiber});
    } catch (const std::exception& ex) {
        showError(tr("Could not save fiber %1: %2")
                      .arg(fiberId)
                      .arg(QString::fromStdString(ex.what())));
        return;
    }

    for (const auto& pane : _panes) {
        if (pane.session && pane.session->fiberId == fiberId) {
            pane.session->fiberManualHvTag = manualTag;
            pushFiberUiState(pane);
        }
    }
}

void LineAnnotationController::setFiberTag(uint64_t fiberId, const QString& tag, bool enabled)
{
    // A background save in flight may be storing this fiber: what is read
    // and changed here must start from that save's result.
    if (!joinPublicationOrReport()) return;
    QString validationError;
    const auto normalizedTag = normalizedFiberTagInput(tag, &validationError);
    if (!normalizedTag) {
        showError(validationError);
        return;
    }
    auto fiber = readStoredFiber(fiberId);
    if (!fiber) {
        showError(tr("Fiber %1 is not in the attached object store.").arg(fiberId));
        return;
    }

    const std::vector<std::string> previousTags = fiber->tags;
    if (enabled) {
        addUniqueSorted(fiber->tags, *normalizedTag);
    } else {
        fiber->tags.erase(std::remove(fiber->tags.begin(), fiber->tags.end(), *normalizedTag),
                          fiber->tags.end());
    }
    if (fiber->tags == previousTags) {
        return;
    }

    try {
        commitFibers({&*fiber});
    } catch (const std::exception& ex) {
        showError(tr("Could not save fiber %1: %2")
                      .arg(fiberId)
                      .arg(QString::fromStdString(ex.what())));
        return;
    }

    for (const auto& pane : _panes) {
        if (pane.session && pane.session->fiberId == fiberId) {
            pane.session->fiberTags = fiber->tags;
            pushFiberUiState(pane);
        }
    }
}

QString LineAnnotationController::fiberHvDirectionTag(uint64_t fiberId) const
{
    const auto uuid = fiberUuidForId(fiberId);
    if (uuid.empty()) {
        return {};
    }
    const auto fibers = readStoredFibersCached(std::vector<std::string>{uuid});
    const auto* fiber = fibers.empty() ? nullptr : &fibers.front();
    if (!fiber) {
        return {};
    }
    return storedFiberHvDirectionTag(*fiber);
}

QString LineAnnotationController::storedFiberHvDirectionTag(const StoredFiber& fiber)
{
    if (fiber.manualHvTag == "H" || fiber.manualHvTag == "V") {
        return QString::fromStdString(fiber.manualHvTag);
    }
    const std::string automaticTag =
        vc::fiber_tracer::fiberHvTagToString(fiber.hvClassification.automaticTag);
    if (automaticTag == "H" || automaticTag == "V") {
        return QString::fromStdString(automaticTag);
    }
    return {};
}

void LineAnnotationController::pushFiberUiState(const PaneRecord& pane) const
{
    if (!pane.dialog || !pane.session) {
        return;
    }
    const uint64_t fiberId = pane.session->fiberId;
    pane.dialog->setFiberWidth(pane.session->fiberWidth, pane.session->fiberWidthGapFraction);
    // One read serves both the HV tag and the tags (each read validates against
    // the store: a network round trip on a hosted store).
    const auto stored = fiberId != 0 ? readStoredFiber(fiberId) : std::nullopt;
    pane.dialog->setFiberHvTag(stored ? storedFiberHvDirectionTag(*stored) : QString());
    pane.dialog->setFiberTags(knownFiberTags(),
                              stored ? stored->tags : pane.session->fiberTags,
                              stored.has_value() && !pane.session->readOnly);
}

void LineAnnotationController::recalculateFiberHvClassification(uint64_t fiberId)
{
    // A background save in flight may be storing this fiber: what is read
    // and changed here must start from that save's result.
    if (!joinPublicationOrReport()) return;
    auto fiber = readStoredFiber(fiberId);
    if (!fiber) {
        showError(tr("Fiber %1 is not in the attached object store.").arg(fiberId));
        return;
    }
    fiber->hvClassification = vc::fiber_tracer::classifyFiberHv(
        vc3d::line_annotation::storedControlPointPositions(fiber->controlPoints));
    try {
        commitFibers({&*fiber});
    } catch (const std::exception& ex) {
        showError(tr("Could not save fiber %1: %2")
                      .arg(fiberId)
                      .arg(QString::fromStdString(ex.what())));
        return;
    }
    for (const auto& pane : _panes) {
        if (pane.session && pane.session->fiberId == fiberId) {
            pushFiberUiState(pane);
        }
    }
}

void LineAnnotationController::calculateFiberAlignmentMetrics(std::vector<uint64_t> orderedFiberIds)
{
    requestFiberAlignmentMetricsForFibers(std::move(orderedFiberIds));
}

void LineAnnotationController::requestFiberAlignmentMetrics(uint64_t fiberId)
{
    if (fiberId == 0) {
        return;
    }
    requestFiberAlignmentMetricsForFibers({fiberId});
}

void LineAnnotationController::addFiberToPointCollection(uint64_t fiberId)
{
    // A debounced autosave may not have reached the store yet.
    flushAllPendingSessionAutoSaves();
    const auto stored = readStoredFiber(fiberId, true);
    if (!stored) {
        showError(tr("Selected fiber is not available"));
        return;
    }
    if (stored->controlPoints.empty()) {
        showError(tr("Selected fiber has no control points"));
        return;
    }

    auto* col = _state ? _state->pointCollection() : nullptr;
    if (!col) {
        showError(tr("No point collection is available"));
        return;
    }

    if (!stored->editorError.empty() || !fiberInVolume(*stored)) {
        showError(stored->editorError.empty() ? tr("Bind the fiber to the active volume before using its geometry")
                                              : QString::fromStdString(stored->editorError));
        return;
    }
    const StoredFiber& display = *stored;
    const std::string name = col->generateNewCollectionName("fiber");
    const uint64_t collectionId = col->addCollection(name);

    CollectionMetadata meta;
    meta.absolute_winding_number = false;
    col->setCollectionMetadata(collectionId, meta);

    std::vector<cv::Vec3f> points;
    points.reserve(stored->controlPoints.size());
    for (const auto& cp : display.controlPoints) {
        points.emplace_back(static_cast<float>(cp[0]),
                            static_cast<float>(cp[1]),
                            static_cast<float>(cp[2]));
    }
    col->addPoints(name, points);
}

void LineAnnotationController::addFibersToPointCollections(std::vector<uint64_t> fiberIds)
{
    for (uint64_t fiberId : fiberIds) {
        addFiberToPointCollection(fiberId);
    }
}

bool LineAnnotationController::saveOpenFibersCore()
{
    const auto failures = _fiberSaveFailureCount;
    // A window closed moments ago may still be storing its session, with no
    // pane left to save below: made and awaited here (quit detaches the
    // store right after this).
    const bool closedPanesStored = settleClosedPanes();
    std::vector<std::string> surfaces;
    for (const auto& pane : _panes) if (pane.session) surfaces.push_back(pane.surfaceName);
    for (const auto& surface : surfaces) {
        auto* pane = paneForSurface(surface);
        // Tag edits queued behind a save or the solve belong to what is
        // saved here; applying one can start another solve.
        for (int pass = 0; pass < 2; ++pass) {
            while (pane && pane->session && pane->session->watcher) {
                pane->session->watcher->waitForFinished();
                finishOptimization(surface);
                pane = paneForSurface(surface);
            }
            if (pass == 0) settleDeferredControlEdits(surface);
            pane = paneForSurface(surface);
        }
        if (pane && pane->session && !pane->session->suppressFiberSave)
            saveSessionAsFiber(*pane->session, false);
    }
    // What is still queued behind a save (one whose pane is gone included).
    settlePublicationWork();
    if (_state) _state->objectStoreSession()->finalize();
    // Not everything is stored: a save failed, or one is stored but not
    // confirmed by the store and holds the later edits behind it.
    return closedPanesStored && !_publication && _afterPublication.empty() && _closingSurfaces.empty() &&
           _deferredControlEdits.empty() && _fiberSaveFailureCount == failures;
}

bool LineAnnotationController::saveOpenFibers()
{
    const bool stored = saveOpenFibersCore();
    waitForFiberSaves();
    return stored;
}

void LineAnnotationController::saveOpenFibersHeadless(FiberSaveCompletion onFinished)
{
    auto batch = std::make_shared<FiberSaveBatchTracker>(std::move(onFinished));
    _activeFiberSaveBatch = batch;
    try {
        (void)saveOpenFibersCore();
    } catch (const std::exception& ex) {
        batch->addError(QString::fromUtf8(ex.what()));
    }
    _activeFiberSaveBatch.reset();
    batch->finish();
}

LineAnnotationDialog* LineAnnotationController::mostRecentLineAnnotationDialog() const
{
    for (auto it = _panes.rbegin(); it != _panes.rend(); ++it) {
        if (it->dialog) {
            return it->dialog.data();
        }
    }
    return nullptr;
}

std::vector<vc3d::line_annotation::GeneratedOverlay::ControlPointMarker>
LineAnnotationController::controlMarkersForSession(const LineAnnotationSession& session) const
{
    // Every control gets its session-lifetime identity before it is first
    // published; the struct carries it through later edits.
    for (const auto& control : session.controlPoints) {
        if (control.identity == 0) {
            control.identity = _nextControlIdentity++;
        }
    }
    auto markers = generatedControlMarkers(session.controlPoints, session.branches);
    // Same-orientation links (H-H / V-V) get the orange warning palette; an
    // unclassified fiber on either side keeps the default H-V colors. The
    // fiber and its branch targets are read together: one store validation
    // instead of one per branch (each a round trip on a hosted store).
    std::vector<std::string> hvUuids;
    const auto addHvUuid = [&](uint64_t fiberId) {
        const auto uuid = fiberUuidForId(fiberId);
        if (!uuid.empty() && std::find(hvUuids.begin(), hvUuids.end(), uuid) == hvUuids.end()) hvUuids.push_back(uuid);
    };
    addHvUuid(session.fiberId);
    for (const auto& branch : session.branches)
        if (branch.controlPointIndex >= 0 && static_cast<size_t>(branch.controlPointIndex) < markers.size())
            addHvUuid(branch.branchFiberId);
    std::unordered_map<std::string, QString> hvTags;
    if (!hvUuids.empty())
        for (const auto& fiber : storedFibersShared(hvUuids))
            hvTags.emplace(vc::objects::util::canonicalUuid(fiber->uuid), storedFiberHvDirectionTag(*fiber));
    const auto hvTagOf = [&](uint64_t fiberId) {
        const auto uuid = fiberUuidForId(fiberId);
        const auto found = uuid.empty() ? hvTags.end() : hvTags.find(vc::objects::util::canonicalUuid(uuid));
        return found == hvTags.end() ? QString() : found->second;
    };
    const QString localHvTag = hvTagOf(session.fiberId);
    if (!localHvTag.isEmpty()) {
        for (const auto& branch : session.branches) {
            if (branch.controlPointIndex < 0 ||
                static_cast<size_t>(branch.controlPointIndex) >= markers.size()) {
                continue;
            }
            if (hvTagOf(branch.branchFiberId) != localHvTag) {
                continue;
            }
            auto& marker = markers[static_cast<size_t>(branch.controlPointIndex)];
            if (branch.pending) {
                marker.hasSameHvPendingLinks = true;
            } else {
                marker.hasSameHvBranches = true;
            }
        }
    }
    if (_linkCandidate && _linkCandidate->fiberId != 0 &&
        session.fiberId == _linkCandidate->fiberId) {
        for (size_t i = 0; i < session.controlPoints.size() && i < markers.size(); ++i) {
            if (pointsApproximatelyEqual(session.controlPoints[i].volumePoint,
                                         _linkCandidate->position)) {
                markers[i].isLinkCandidate = true;
                markers[i].isAdjacentLinkCandidate = _linkCandidate->adjacent;
                break;
            }
        }
    }
    // Arc lengths on the session's live line, the line the markers' positions
    // index, in DISPLAY units (the strip map and the dialog's line are built
    // from the display-scaled line, like marker.point above). The dialog may
    // still hold the previous line (a placement publishes its spliced
    // controls before any landing), so the overview bar takes distances from
    // here, never from the positions.
    {
        const auto& points = session.optimizedLine.points;
        std::vector<double> cumulative(points.size(), 0.0);
        for (size_t i = 1; i < points.size(); ++i) {
            const auto& a = points[i - 1].position;
            const auto& b = points[i].position;
            const bool finite = std::isfinite(a[0]) && std::isfinite(a[1]) && std::isfinite(a[2]) &&
                                std::isfinite(b[0]) && std::isfinite(b[1]) && std::isfinite(b[2]);
            cumulative[i] = cumulative[i - 1] + (finite ? cv::norm(b - a) : 0.0);
        }
        const double total = cumulative.empty() ? 0.0 : cumulative.back();
        for (size_t index = 0; index < markers.size(); ++index) {
            auto& marker = markers[index];
            if (cumulative.empty() || !std::isfinite(marker.linePosition)) {
                continue;
            }
            const double last = static_cast<double>(cumulative.size() - 1);
            const double p = std::clamp(marker.linePosition, 0.0, last);
            const size_t lower = static_cast<size_t>(std::floor(p));
            const size_t upper = std::min(lower + 1, cumulative.size() - 1);
            const double t = p - static_cast<double>(lower);
            marker.arcLength = cumulative[lower] * (1.0 - t) + cumulative[upper] * t;
            marker.lineArcLength = total;
            marker.lineRevision = session.lineRevision;
            // On the line: the control's own point (session space, before the
            // display scaling above) is where the line is at its position.
            if (index < session.controlPoints.size()) {
                const cv::Vec3d linePoint =
                    points[lower].position * (1.0 - t) + points[upper].position * t;
                const cv::Vec3d delta = session.controlPoints[index].volumePoint - linePoint;
                // The line passes through its controls as vertices; this
                // only has to absorb float rounding of the stored points.
                constexpr double kOnLineToleranceVx = 1.0e-2;
                marker.onLine = std::isfinite(delta[0]) && std::isfinite(delta[1]) &&
                                std::isfinite(delta[2]) &&
                                delta.dot(delta) <= kOnLineToleranceVx * kOnLineToleranceVx;
            }
        }
    }
    return markers;
}

bool LineAnnotationController::fibersShareHvDirection(uint64_t localFiberId,
                                                      uint64_t linkedFiberId) const
{
    // Same-orientation links (H-H / V-V) get the orange warning palette; an
    // unclassified fiber on either side keeps the default H-V colors.
    const QString localTag = fiberHvDirectionTag(localFiberId);
    return !localTag.isEmpty() && fiberHvDirectionTag(linkedFiberId) == localTag;
}

std::vector<vc3d::line_annotation::GeneratedOverlay::FiberIntersectionMarker>
LineAnnotationController::markLinkCandidateFiberIntersections(
    std::vector<vc3d::line_annotation::GeneratedOverlay::FiberIntersectionMarker> markers,
    const LineAnnotationSession* session) const
{
    static const std::vector<FiberBranchRef> kNoBranches;
    const std::vector<FiberBranchRef>& branches = session ? session->branches : kNoBranches;
    const uint64_t candidateFiberId =
        _linkCandidate ? _linkCandidate->fiberId : uint64_t{0};
    for (auto& marker : markers) {
        marker.isLinkCandidateFiber =
            candidateFiberId != 0 && marker.fiberId == candidateFiberId;
        marker.pendingBranchLink = false;
        marker.autoPendingBranchLink = false;
        // H/V classification was captured and validated by the loading worker.
        marker.sameHvBranchLink = marker.projectedBranchLink && marker.sameHvBranchLink;
        if (!marker.projectedBranchLink || !marker.connectorStart) {
            continue;
        }
        for (const auto& branch : branches) {
            // connectorStart carries the local endpoint position through a
            // double->float round trip; match with a coarse tolerance.
            if (branch.pending && branch.branchFiberId == marker.fiberId &&
                cv::norm(toVec3f(branch.controlPointPosition) -
                         *marker.connectorStart) <= 1.0e-3) {
                marker.pendingBranchLink = true;
                marker.autoPendingBranchLink = branch.autoLink;
                break;
            }
        }
    }
    return markers;
}

vc3d::line_annotation::GeneratedLinkCandidateMenuState
LineAnnotationController::linkCandidateMenuState(const LineAnnotationSession& session) const
{
    vc3d::line_annotation::GeneratedLinkCandidateMenuState state;
    if (!_linkCandidate || _linkCandidate->fiberId == 0) {
        return state;
    }
    if (_linkCandidate->adjacent) {
        // Any pair may be linked: a tag can change and a new fiber has none
        // yet. The fiber map flags an adjacent link whose fibers are not one
        // H and one V.
        if (session.fiberId != 0 && session.fiberId == _linkCandidate->fiberId) {
            state.enabled = false;
            state.label = tr("Link with adjacent candidate (same fiber)");
        } else {
            state.enabled = true;
            state.label = tr("Link with adjacent candidate (%1)").arg(linkCandidateMenuName());
        }
        return state;
    }
    if (session.fiberId != 0 && session.fiberId == _linkCandidate->fiberId) {
        state.enabled = false;
        state.label = tr("Link with candidate (same fiber)");
    } else {
        state.enabled = true;
        state.label = tr("Link with candidate (%1)").arg(linkCandidateMenuName());
    }
    return state;
}

vc3d::line_annotation::GeneratedLinkCandidateMenuState
LineAnnotationController::newLinkedToCandidateMenuState() const
{
    vc3d::line_annotation::GeneratedLinkCandidateMenuState state;
    if (!_linkCandidate || _linkCandidate->fiberId == 0) {
        return state;
    }
    state.enabled = true;
    state.label = (_linkCandidate->adjacent
                       ? tr("New line annotation - linked to adjacent candidate (%1)")
                       : tr("New line annotation - linked to candidate (%1)"))
                      .arg(linkCandidateMenuName());
    return state;
}

QString LineAnnotationController::fiberDisplayNameForId(uint64_t fiberId) const
{
    // Resolved when a menu opens, so renames are reflected without touching
    // any cached marker. Live sessions first: an unsaved fiber exists only there.
    std::string fileName;
    for (const auto& pane : _panes) {
        if (pane.session && pane.session->fiberId == fiberId) {
            fileName = pane.session->fiberFileName;
            break;
        }
    }
    if (fileName.empty()) {
        fileName = storedFiberFileName(fiberId);
    }
    return fiberDisplayNameFromFileName(fileName);
}

QString LineAnnotationController::linkCandidateMenuName() const
{
    if (!_linkCandidate || _linkCandidate->fiberId == 0) {
        return {};
    }
    const QString name = fiberDisplayNameForId(_linkCandidate->fiberId);
    const auto resolved = resolvedLinkCandidateControlIndex();
    if (!resolved) {
        return name;
    }
    // Both substitutions at once: a '%' inside the file stem must not be
    // re-interpreted by the second .arg().
    return tr("%1 / CP %2").arg(name, QString::number(resolved->storedControlIndex));
}

std::optional<LineAnnotationController::ResolvedLinkCandidate>
LineAnnotationController::resolvedLinkCandidateControlIndex() const
{
    if (!_linkCandidate || _linkCandidate->fiberId == 0) {
        return std::nullopt;
    }
    // Prefer a live editing session's geometry so enablement agrees with the
    // handlers, which bake such a session before acting on the candidate.
    for (const auto& pane : _panes) {
        if (!pane.session || pane.session->fiberId != _linkCandidate->fiberId) {
            continue;
        }
        const auto sessionIndex = sessionControlPointIndexByPosition(
            pane.session->controlPoints, _linkCandidate->position);
        if (!sessionIndex) {
            return std::nullopt;
        }
        const auto storedIndexMap =
            storedIndexMapForSessionControls(pane.session->controlPoints);
        if (static_cast<size_t>(*sessionIndex) >= storedIndexMap.size()) {
            return std::nullopt;
        }
        return ResolvedLinkCandidate{storedIndexMap[*sessionIndex],
                                     pane.session->controlPoints.size()};
    }
    const auto fiber = readStoredFiber(_linkCandidate->fiberId);
    if (!fiber) {
        return std::nullopt;
    }
    const auto candidateIndex = matchingStoredControlPointIndex(
        fiber->controlPoints,
        _linkCandidate->storedControlPointIndexHint,
        _linkCandidate->position);
    if (!candidateIndex) {
        return std::nullopt;
    }
    return ResolvedLinkCandidate{*candidateIndex, fiber->controlPoints.size()};
}

vc3d::line_annotation::GeneratedLinkCandidateMenuState
LineAnnotationController::mergeCandidateMenuState(const LineAnnotationSession& session) const
{
    vc3d::line_annotation::GeneratedLinkCandidateMenuState state;
    if (!_linkCandidate || _linkCandidate->fiberId == 0) {
        return state;
    }
    if (session.fiberId != 0 && session.fiberId == _linkCandidate->fiberId) {
        // Same-fiber refusal already surfaces on the link action.
        return state;
    }
    // Merging joins fiber endpoints; gate on the candidate side here, the
    // clicked side is validated in the handler.
    const auto resolved = resolvedLinkCandidateControlIndex();
    if (!resolved) {
        return state;
    }
    if (resolved->storedControlIndex != 0 &&
        static_cast<size_t>(resolved->storedControlIndex) + 1 != resolved->controlCount) {
        state.enabled = false;
        state.label = tr("Merge with candidate (not an endpoint)");
        return state;
    }
    if (_linkCandidate->adjacent) {
        // Merging joins two pieces of ONE fiber; an adjacent candidate is by
        // definition on another winding.
        state.enabled = false;
        state.label = tr("Merge with candidate (adjacent candidate)");
        return state;
    }
    state.enabled = true;
    state.label = tr("Merge with candidate (%1)").arg(linkCandidateMenuName());
    return state;
}

bool LineAnnotationController::showGeneratedControlPointContextMenu(CChunkedVolumeViewer* viewer,
                                                                    const QPointF& scenePoint,
                                                                    const QPoint& globalPos)
{
    if (!viewer) {
        return false;
    }
    auto* pane = paneForSurface(viewer->surfName());
    if (!pane || !pane->session) {
        return false;
    }
    if (std::find(pane->session->generatedSurfaceNames.begin(),
                  pane->session->generatedSurfaceNames.end(),
                  viewer->surfName()) == pane->session->generatedSurfaceNames.end()) {
        return false;
    }
    vc3d::line_annotation::GeneratedControlPointContextResult result =
        vc3d::line_annotation::GeneratedControlPointContextResult::None;
    if (pane->dialog) {
        // What the deferred automatic link must still see (the menu runs a
        // nested loop; a volume switch inside it would otherwise go unseen).
        _contextMenuIdentity = ContextMenuIdentity{};
        _contextMenuIdentity.valid = true;
        _contextMenuIdentity.surfaceName = viewer->surfName();
        _contextMenuIdentity.packageGeneration = _packageGeneration;
        _contextMenuIdentity.attachmentSequence = _attachmentSequence;
        _contextMenuIdentity.fiberGeneration = fiberDataGeneration();
        _contextMenuIdentity.volume = _state ? _state->currentVolume() : nullptr;
        result = pane->dialog->showGeneratedControlPointContextMenu(
            viewer->surfName(),
            viewer,
            scenePoint,
            globalPos,
            linkCandidateMenuState(*pane->session),
            mergeCandidateMenuState(*pane->session),
            newLinkedToCandidateMenuState(),
            [this](uint64_t fiberId) { return fiberDisplayNameForId(fiberId); },
            pane->session->fiberId);
    }
    if (result == LineAnnotationDialog::GeneratedControlPointContextResult::NewLineAnnotationRequested) {
        launchFromViewerAtPoint(viewer, scenePoint, false);
    } else if (result == LineAnnotationDialog::GeneratedControlPointContextResult::NewModelLineAnnotationRequested) {
        launchFromViewerAtPoint(viewer, scenePoint, false, true);
    }
    return result != LineAnnotationDialog::GeneratedControlPointContextResult::None;
}

std::vector<LineAnnotationController::ControlSpanRecord>
LineAnnotationController::controlSpansForFiber(const StoredFiber& fiber)
{
    return controlSpansForFiber(fiber.controlPoints, fiber.linePoints);
}

std::vector<LineAnnotationController::ControlSpanRecord>
LineAnnotationController::controlSpansForFiber(
    const std::vector<vc3d::line_annotation::StoredControlPoint>& controlPoints,
    const std::vector<cv::Vec3d>& linePoints)
{
    std::vector<ControlSpanRecord> spans;
    if (controlPoints.size() < 2 || linePoints.size() < 2) {
        return spans;
    }

    struct ControlIndex {
        int controlIndex = 0;
        size_t lineIndex = 0;
    };
    std::vector<ControlIndex> controls;
    controls.reserve(controlPoints.size());
    for (size_t i = 0; i < controlPoints.size(); ++i) {
        const cv::Vec3d& control = controlPoints[i];
        if (!finitePoint(control)) {
            continue;
        }
        controls.push_back({
            static_cast<int>(i),
            vc3d::fiber_line::nearestLinePointIndex(linePoints, control),
        });
    }
    std::sort(controls.begin(),
              controls.end(),
              [](const ControlIndex& a, const ControlIndex& b) {
                  if (a.lineIndex != b.lineIndex) {
                      return a.lineIndex < b.lineIndex;
                  }
                  return a.controlIndex < b.controlIndex;
              });

    int spanIndex = 0;
    for (size_t i = 1; i < controls.size(); ++i) {
        const auto& left = controls[i - 1];
        const auto& right = controls[i];
        if (right.lineIndex <= left.lineIndex) {
            continue;
        }
        ControlSpanRecord span;
        span.spanIndex = spanIndex++;
        span.firstControlIndex = left.controlIndex;
        span.secondControlIndex = right.controlIndex;
        span.firstLineIndex = left.lineIndex;
        span.lastLineIndex = right.lineIndex;
        span.linePointCount = static_cast<int>(right.lineIndex - left.lineIndex + 1);
        span.lengthVx = vc3d::fiber_line::polylineLengthRange(linePoints,
                                                               span.firstLineIndex,
                                                               span.lastLineIndex);
        spans.push_back(span);
    }
    return spans;
}

const std::vector<LineAnnotationController::ControlSpanRecord>&
LineAnnotationController::cachedControlSpansForFiber(const StoredFiber& fiber) const
{
    auto cached = _controlSpanCache.find(fiber.id);
    if (cached == _controlSpanCache.end() ||
        cached->second.generation != fiber.generation ||
        cached->second.packageGeneration != _packageGeneration) {
        ControlSpanCacheEntry entry;
        entry.generation = fiber.generation;
        entry.packageGeneration = _packageGeneration;
        entry.spans = controlSpansForFiber(fiber);
        cached = _controlSpanCache.insert_or_assign(fiber.id, std::move(entry)).first;
    }
    return cached->second.spans;
}

LineAnnotationController::FiberSummary::AlignmentMetrics
LineAnnotationController::cachedAlignmentForFiber(uint64_t fiberId) const
{
    auto metricIt = _fiberAlignmentMetrics.find(fiberId);
    if (metricIt != _fiberAlignmentMetrics.end()) {
        return metricIt->second.fiber;
    }
    FiberSummary::AlignmentMetrics metric;
    metric.pending = isAlignmentPendingForFiber(fiberId);
    return metric;
}

LineAnnotationController::FiberSummary::AlignmentMetrics
LineAnnotationController::cachedAlignmentForSpan(uint64_t fiberId, int spanIndex) const
{
    auto metricIt = _fiberAlignmentMetrics.find(fiberId);
    if (metricIt != _fiberAlignmentMetrics.end() &&
        spanIndex >= 0 &&
        static_cast<size_t>(spanIndex) < metricIt->second.spans.size()) {
        return metricIt->second.spans[static_cast<size_t>(spanIndex)];
    }
    FiberSummary::AlignmentMetrics metric;
    metric.pending = isAlignmentPendingForFiber(fiberId);
    return metric;
}

bool LineAnnotationController::hasCachedAlignmentForFiber(uint64_t fiberId) const
{
    return _fiberAlignmentMetrics.find(fiberId) != _fiberAlignmentMetrics.end();
}

bool LineAnnotationController::isAlignmentPendingForFiber(uint64_t fiberId) const
{
    return _pendingFiberAlignmentMetrics.find(fiberId) !=
           _pendingFiberAlignmentMetrics.end();
}

bool LineAnnotationController::isAlignmentPendingForFiber(uint64_t fiberId,
                                                          uint64_t requestToken) const
{
    const auto tokenIt = _pendingFiberAlignmentMetricTokens.find(fiberId);
    return tokenIt != _pendingFiberAlignmentMetricTokens.end() &&
           tokenIt->second == requestToken &&
           isAlignmentPendingForFiber(fiberId);
}

std::shared_ptr<vc::lasagna::LasagnaDataset>
LineAnnotationController::resolveAlignmentMetricsDataset()
{
    // Metrics must use the same normal-source policy as annotation/tracing,
    // including predicted-only compound volumes.
    LineAnnotationSession session;
    session.suppressErrorDialogs = _errorDialogsSuppressed;
    if (!ensureDatasetForSession(session)) return {};
    return session.dataset;
}

void LineAnnotationController::requestFiberAlignmentMetricsForFibers(std::vector<uint64_t> fiberIds)
{
    std::vector<uint64_t> orderedFiberIds;
    orderedFiberIds.reserve(fiberIds.size());
    std::unordered_set<uint64_t> seenFiberIds;
    seenFiberIds.reserve(fiberIds.size());
    for (const uint64_t fiberId : fiberIds) {
        if (fiberId == 0 || !seenFiberIds.insert(fiberId).second) {
            continue;
        }
        orderedFiberIds.push_back(fiberId);
    }
    fiberIds = std::move(orderedFiberIds);
    if (fiberIds.empty()) {
        return;
    }

    bool suppressErrorDialogs = _errorDialogsSuppressed;
    if (!suppressErrorDialogs) {
        suppressErrorDialogs = std::any_of(
            _panes.begin(), _panes.end(), [&fiberIds](const PaneRecord& pane) {
                return pane.session && pane.session->suppressErrorDialogs &&
                       std::find(fiberIds.begin(), fiberIds.end(), pane.session->fiberId) !=
                           fiberIds.end();
            });
    }

    std::vector<std::string> uuids;
    for (const uint64_t fiberId : fiberIds) {
        if (hasCachedAlignmentForFiber(fiberId) || isAlignmentPendingForFiber(fiberId)) {
            updateGeneratedViewMetricsForFiber(fiberId);
            continue;
        }
        // This request reads now: a worker read in flight for the fiber
        // (a landing's request) is older than it and is made again.
        if (const auto reading = _alignmentMetricWorkerReads.find(fiberId); reading != _alignmentMetricWorkerReads.end())
            reading->second = true;
        if (auto uuid = fiberUuidForId(fiberId); !uuid.empty()) uuids.push_back(std::move(uuid));
    }
    std::vector<StoredFiber> fibers;
    try {
        fibers = readStoredFibers(uuids, true);
    } catch (const std::exception& error) {
        showError(tr("Could not read fibers for metrics: %1").arg(QString::fromUtf8(error.what())),
                  suppressErrorDialogs);
        return;
    }
    beginFiberAlignmentMetrics(std::move(fibers), suppressErrorDialogs);
}

void LineAnnotationController::beginFiberAlignmentMetrics(std::vector<StoredFiber> fibers, bool suppressErrorDialogs)
{
    std::erase_if(fibers, [](const StoredFiber& fiber) { return !fiber.editorError.empty(); });
    std::vector<uint64_t> requestTokens;
    requestTokens.reserve(fibers.size());
    for (const auto& fiber : fibers) {
        _pendingFiberAlignmentMetrics.insert(fiber.id);
        const uint64_t requestToken = ++_nextFiberAlignmentMetricToken;
        _pendingFiberAlignmentMetricTokens[fiber.id] = requestToken;
        requestTokens.push_back(requestToken);
        publishPendingFiberAlignmentMetrics(fiber);
    }
    _fiberMetricsPending = !_pendingFiberAlignmentMetrics.empty();
    if (fibers.empty()) {
        return;
    }

    const auto dataset = resolveAlignmentMetricsDataset();
    if (!dataset) {
        for (const auto& fiber : fibers) {
            _pendingFiberAlignmentMetrics.erase(fiber.id);
            _pendingFiberAlignmentMetricTokens.erase(fiber.id);
            publishUnavailableFiberAlignmentMetrics(fiber.id);
        }
        _fiberMetricsPending = !_pendingFiberAlignmentMetrics.empty();
        return;
    }

    const uint64_t generation = _fiberMetricsGeneration;
    auto* watcher = new QFutureWatcher<FiberMetricsTaskResult>(this);
    _fiberMetricsWatchers.push_back(watcher);
    connect(watcher,
            &QFutureWatcher<FiberMetricsTaskResult>::finished,
            this,
            [this, watcher]() {
                finishFiberAlignmentMetrics(watcher);
                watcher->deleteLater();
            });
    QPointer<LineAnnotationController> self(this);
    watcher->setFuture(QtConcurrent::run([generation,
                                           suppressErrorDialogs,
                                           self,
                                           dataset,
                                           fibers = std::move(fibers),
                                           requestTokens = std::move(requestTokens)]() mutable {
        FiberMetricsTaskResult result;
        result.ok = true;
        result.suppressErrorDialogs = suppressErrorDialogs;
        result.generation = generation;
        result.manifestPath = dataset->manifest().manifestPath;
        result.requestedFiberIds.reserve(fibers.size());
        for (size_t i = 0; i < fibers.size(); ++i) {
            const uint64_t fiberId = fibers[i].id;
            result.requestedFiberIds.push_back(fiberId);
            if (i < requestTokens.size()) {
                result.requestTokens.emplace(fiberId, requestTokens[i]);
            }
        }

        auto errorMetricsForFiber = [](const StoredFiber& fiber, const std::string& error) {
            CachedFiberAlignmentMetrics metrics;
            metrics.fiber.error = error;
            metrics.spans.resize(LineAnnotationController::controlSpansForFiber(fiber).size());
            for (auto& spanMetric : metrics.spans) {
                spanMetric.error = error;
            }
            return metrics;
        };

        try {
            vc::lasagna::LasagnaNormalSampler sampler(*dataset);
            result.metrics.reserve(fibers.size());
            for (size_t i = 0; i < fibers.size(); ++i) {
                const auto& fiber = fibers[i];
                const std::vector<ControlSpanRecord> spans =
                    LineAnnotationController::controlSpansForFiber(fiber);
                CachedFiberAlignmentMetrics metrics;
                try {
                    metrics = LineAnnotationController::calculateAlignmentMetricsForFiber(
                        fiber,
                        spans,
                        sampler);
                } catch (const std::exception& ex) {
                    metrics = errorMetricsForFiber(fiber, ex.what());
                } catch (...) {
                    metrics = errorMetricsForFiber(
                        fiber,
                        "Unknown Lasagna normal metric calculation error.");
                }
                result.metrics.emplace(fiber.id, metrics);
                if (self) {
                    const uint64_t requestToken =
                        i < requestTokens.size() ? requestTokens[i] : uint64_t{0};
                    QMetaObject::invokeMethod(
                        self.data(),
                        [self, generation, fiberId = fiber.id, requestToken, metrics]() mutable {
                            if (!self ||
                                generation != self->_fiberMetricsGeneration ||
                                !self->isAlignmentPendingForFiber(fiberId, requestToken)) {
                                return;
                            }
                            self->publishFiberAlignmentMetrics(fiberId, std::move(metrics));
                        },
                        Qt::QueuedConnection);
                }
            }
        } catch (const std::exception& ex) {
            result.ok = false;
            result.error = ex.what();
            for (const auto& fiber : fibers) {
                result.metrics.emplace(fiber.id, errorMetricsForFiber(fiber, result.error));
            }
        } catch (...) {
            result.ok = false;
            result.error = "Unknown Lasagna normal metric calculation error.";
            for (const auto& fiber : fibers) {
                result.metrics.emplace(fiber.id, errorMetricsForFiber(fiber, result.error));
            }
        }
        return result;
    }));
}

void LineAnnotationController::publishFiberAlignmentMetrics(
    uint64_t fiberId,
    CachedFiberAlignmentMetrics metrics)
{
    metrics.fiber.pending = false;
    for (auto& spanMetric : metrics.spans) {
        spanMetric.pending = false;
    }
    _pendingFiberAlignmentMetrics.erase(fiberId);
    _pendingFiberAlignmentMetricTokens.erase(fiberId);
    _fiberMetricsPending = !_pendingFiberAlignmentMetrics.empty();
    _fiberAlignmentMetrics[fiberId] = std::move(metrics);
    const auto& cached = _fiberAlignmentMetrics.at(fiberId);
    const auto applyLegacyLasagnaMetrics = [&cached](auto& controls) {
        const size_t spanCount = std::min(
            cached.spans.size(), controls.empty() ? size_t{0} : controls.size() - 1);
        for (size_t index = 0; index < spanCount; ++index) {
            auto& segment = controls[index].segmentToNext;
            if (segment &&
                segment->interpMode ==
                    vc3d::line_annotation::SegmentInterpolationMode::Lasagna &&
                !segment->metric && cached.spans[index].available &&
                std::isfinite(cached.spans[index].maxErrorDegrees)) {
                segment->metric = cached.spans[index].maxErrorDegrees;
            }
        }
    };
    for (auto& pane : _panes) {
        if (pane.session && pane.session->fiberId == fiberId)
            applyLegacyLasagnaMetrics(pane.session->controlPoints);
    }
    emit fiberAlignmentMetricsUpdated(fiberId, cached.fiber, cached.spans);
    updateGeneratedViewMetricsForFiber(fiberId);
}

void LineAnnotationController::publishPendingFiberAlignmentMetrics(const StoredFiber& fiber)
{
    CachedFiberAlignmentMetrics metrics;
    metrics.fiber.pending = true;
    metrics.spans.resize(cachedControlSpansForFiber(fiber).size());
    for (auto& spanMetric : metrics.spans) {
        spanMetric.pending = true;
    }
    emit fiberAlignmentMetricsUpdated(fiber.id, metrics.fiber, metrics.spans);
    updateGeneratedViewMetricsForFiber(fiber.id);
}

void LineAnnotationController::publishUnavailableFiberAlignmentMetrics(uint64_t fiberId)
{
    std::vector<FiberSummary::AlignmentMetrics> spanMetrics;
    if (const auto fiber = readStoredFiber(fiberId, true)) {
        spanMetrics.resize(cachedControlSpansForFiber(*fiber).size());
    }
    emit fiberAlignmentMetricsUpdated(fiberId, FiberSummary::AlignmentMetrics{}, spanMetrics);
    updateGeneratedViewMetricsForFiber(fiberId);
}

void LineAnnotationController::invalidateFiberAlignmentMetrics(uint64_t fiberId, bool notify)
{
    if (fiberId == 0) {
        return;
    }
    _fiberAlignmentMetrics.erase(fiberId);
    _pendingFiberAlignmentMetrics.erase(fiberId);
    _pendingFiberAlignmentMetricTokens.erase(fiberId);
    // A read in flight for this fiber's metrics is as stale as a pending result.
    if (const auto reading = _alignmentMetricWorkerReads.find(fiberId); reading != _alignmentMetricWorkerReads.end())
        reading->second = true;
    _fiberMetricsPending = !_pendingFiberAlignmentMetrics.empty();
    if (notify) {
        publishUnavailableFiberAlignmentMetrics(fiberId);
    }
}

std::optional<LineAnnotationController::FiberSummary> LineAnnotationController::fiberSummary(uint64_t fiberId) const
{
    const auto uuid = fiberUuidForId(fiberId);
    if (uuid.empty()) return std::nullopt;
    auto summaries = fiberSummaries(std::vector<std::string>{uuid});
    if (summaries.empty()) return std::nullopt;
    return std::move(summaries.front());
}

std::vector<LineAnnotationController::FiberSummary> LineAnnotationController::fiberSummaries(
    const std::optional<std::vector<std::string>>& uuids) const
{
    // Decoded fibers without their lines: a summary needs only the line's
    // digest, kept per geometry revision and frame.
    const auto fibers = storedFibersShared(uuids, false);
    std::vector<FiberSummary> summaries;
    if (fibers.empty()) return summaries;
    const auto sameFrame = [](const auto& a, const auto& b) {
        return a.has_value() == b.has_value() &&
               (!a || (a->volume == b->volume && a->storedToVolume.values == b->storedToVolume.values));
    };
    std::vector<const StoredFiber*> stale;
    for (const auto& fiber : fibers) {
        if (!fiber->editorError.empty()) continue;
        const auto digest = _fiberLineDigests.find(fiber->uuid);
        if (digest == _fiberLineDigests.end() || !fiber->storePin ||
            digest->second.geometryRevision != fiber->storePin->geometryRevision ||
            !sameFrame(digest->second.frame, fiber->frame))
            stale.push_back(fiber.get());
    }
    std::vector<const StoredFiber*> unread;
    for (const auto* fiber : stale)
        if (!fiber->linePointsLoaded) unread.push_back(fiber);
    auto lines = readFiberLines(unread);
    for (size_t i = 0, next = 0; i < stale.size(); ++i) {
        const auto& fiber = *stale[i];
        const auto& points = fiber.linePointsLoaded ? fiber.linePoints : lines[next++];
        FiberLineDigest digest;
        digest.geometryRevision = fiber.storePin->geometryRevision;
        digest.frame = fiber.frame;
        digest.linePointCount = static_cast<int>(points.size());
        digest.lineLengthVx = vc::fiber_tracer::fiberLineLengthVx(points);
        digest.spans = controlSpansForFiber(fiber.controlPoints, points);
        _fiberLineDigests.insert_or_assign(fiber.uuid, std::move(digest));
    }
    // Fibers chained together through branch links, each one included: one
    // read per component, which every member shares.
    std::unordered_map<std::string, int> componentSizes;
    // Remembered while the store view stays where it is.
    const auto view = QThread::currentThread() == thread() ? fiberStoreView(fibers.front()->storePin->attachment) : std::nullopt;
    const auto sameCursor = [](const vc::objects::FeedCursor& a, const vc::objects::FeedCursor& b) {
        return a.storeUuid == b.storeUuid && a.generation == b.generation && a.sequence == b.sequence;
    };
    if (!view || !_componentSizesAtView || !sameCursor(*_componentSizesAtView, *view)) {
        _componentSizesMemo.clear();
        _componentSizesAtView = view;
    }
    bool unknown = false;
    for (const auto& fiber : fibers)
        if (!fiber->branches.empty()) {
            if (const auto known = _componentSizesMemo.find(fiber->uuid); view && known != _componentSizesMemo.end())
                componentSizes[fiber->uuid] = known->second;
            else unknown = true;
        }
    if (unknown) {
        _state->objectStoreSession()->readStore(fibers.front()->storePin->attachment, [&](const vc::objects::StoreReader& reader, const auto&) {
            for (const auto& fiber : fibers)
                if (!fiber->branches.empty() && !componentSizes.contains(fiber->uuid)) {
                    const auto component = reader.componentOf(fiber->uuid, {"fiber_branch"});
                    for (const auto& member : component) componentSizes[member] = static_cast<int>(component.size());
                    componentSizes[fiber->uuid] = static_cast<int>(component.size());
                }
        });
        // Only if the view did not move across the read.
        if (view && _fiberStoreView && sameCursor(*_fiberStoreView, *view))
            for (const auto& [uuid, size] : componentSizes) _componentSizesMemo.insert_or_assign(uuid, size);
    }
    std::unordered_map<uint64_t, int> linkedFiberCounts;
    for (const auto& fiber : fibers)
        if (!fiber->branches.empty()) linkedFiberCounts[fiber->id] = componentSizes[fiber->uuid];
    summaries.reserve(fibers.size());
    const FiberLineDigest none;
    for (const auto& fiber : fibers) {
        const auto digest = fiber->editorError.empty() ? _fiberLineDigests.find(fiber->uuid) : _fiberLineDigests.end();
        summaries.push_back(summarizeStoredFiber(*fiber, linkedFiberCounts[fiber->id],
                                                 digest == _fiberLineDigests.end() ? none : digest->second));
    }
    return summaries;
}

LineAnnotationController::FiberSummary LineAnnotationController::summarizeStoredFiber(
    const StoredFiber& fiber, int linkedFiberCount, const FiberLineDigest& line) const
{
    std::vector<FiberSummary::SpanSummary> spanSummaries;
    const std::vector<ControlSpanRecord>& spans = line.spans;
    spanSummaries.reserve(spans.size());
    for (const auto& span : spans) {
        FiberSummary::SpanSummary summary;
        summary.spanIndex = span.spanIndex;
        summary.firstControlIndex = span.firstControlIndex;
        summary.secondControlIndex = span.secondControlIndex;
        summary.controlPointCount = 2;
        summary.linePointCount = span.linePointCount;
        summary.lengthVx = span.lengthVx;
        summary.alignment = cachedAlignmentForSpan(fiber.id, span.spanIndex);
        if (span.firstControlIndex >= 0 &&
            static_cast<size_t>(span.firstControlIndex) < fiber.controlPoints.size() &&
            fiber.controlPoints[span.firstControlIndex].segmentToNext) {
            const auto& segment =
                *fiber.controlPoints[span.firstControlIndex].segmentToNext;
            summary.interpMarker =
                vc3d::line_annotation::segmentInterpolationModeMarker(
                    segment.interpMode);
            if (vc3d::line_annotation::isAcceptedNativeTrace(segment)) {
                summary.fiberManifest = segment.fiberManifestLocation;
            }
        }
        spanSummaries.push_back(std::move(summary));
    }
    // The spans are cached per fiber generation; summing them is the
    // annotated length without another control-to-line scan. The same
    // rule as fiber_line::annotatedLineLengthVx: without two finite
    // controls the whole line, otherwise the line between the outermost
    // ones - which is nothing when they all sit on one line point.
    const double lineLength = line.lineLengthVx;
    double annotatedLength = 0.0;
    if (!spans.empty()) {
        for (const auto& span : spans) {
            annotatedLength += span.lengthVx;
        }
    } else if (std::count_if(fiber.controlPoints.begin(),
                             fiber.controlPoints.end(),
                             [](const cv::Vec3d& control) { return finitePoint(control); }) < 2) {
        annotatedLength = lineLength;
    }
    const int pendingLinkCount = static_cast<int>(
        std::count_if(fiber.branches.begin(),
                      fiber.branches.end(),
                      [](const FiberBranchRef& branch) { return branch.pending; }));
    return FiberSummary{
        fiber.id,
        fiber.fileName,
        static_cast<int>(fiber.controlPoints.size()),
        line.linePointCount,
        lineLength,
        annotatedLength,
        cachedAlignmentForFiber(fiber.id),
        std::move(spanSummaries),
        fiber.hvClassification.zDistance,
        fiber.hvClassification.fiberLength,
        fiber.hvClassification.horizontalScore,
        fiber.hvClassification.verticalScore,
        fiber.hvClassification.automaticCertainty,
        vc::fiber_tracer::fiberHvTagToString(fiber.hvClassification.automaticTag),
        fiber.manualHvTag,
        fiber.tags,
        linkedFiberCount >= 2 ? linkedFiberCount : 0,
        pendingLinkCount,
        vc3d::line_annotation::deriveTraceState(fiber.optimizationMode,
                                                fiber.controlPoints),
    };
}

const LineAnnotationController::StoredUmbilicus&
LineAnnotationController::storedUmbilicus(const vc::objects::VolumeVoxels& voxels) const
{
    const auto attachment = _state ? _state->storeFor("umbilicus") : std::nullopt;
    const auto key = (attachment ? attachment->storeUuid : std::string{}) + "/" + voxels.volume + "/" +
                     QString::number(voxels.scale, 'g', 17).toStdString();
    const auto [found, inserted] = _storedUmbilici.try_emplace(key);
    if (!inserted) return found->second;
    auto& stored = found->second;
    if (!attachment || voxels.volume.empty()) {
        stored.problem = tr("no object store or volume");
        return stored;
    }
    try {
        stored.umbilicus = vc::objects::volumeUmbilicus(*_state->objectStoreSession(), *attachment, voxels);
        if (!stored.umbilicus)
            stored.problem = tr("no umbilicus maps to volume %1").arg(QString::fromStdString(voxels.volume));
    } catch (const std::exception& error) {
        stored.problem = QString::fromUtf8(error.what());
    }
    return stored;
}

vc3d::fiber_map::UmbilicusDependency LineAnnotationController::umbilicusDependency() const
{
    if (!_state || !_state->storeFor("umbilicus") || !_state->annotationVolume()) {
        return {};
    }
    const auto& stored = storedUmbilicus(*_state->annotationVolume());
    if (stored.umbilicus) return {stored.umbilicus->version, {}};
    return {std::nullopt, stored.problem};
}

LineAnnotationController::UmbilicusStatus
LineAnnotationController::umbilicusStatus() const
{
    const auto& stored = storedUmbilicus(_state ? _state->annotationVolume().value_or(vc::project::AnnotationVolume{}) : vc::project::AnnotationVolume{});
    if (!stored.umbilicus) return {false, stored.problem};
    return {true, QString::fromStdString(stored.umbilicus->name.empty() ? stored.umbilicus->uuid : stored.umbilicus->name)};
}

std::optional<vc3d::opendata::CatalogVolumeSense> LineAnnotationController::fiberMapCatalogVolume() const
{
    if (!_state || !_state->vpkg() || _state->currentVolumeId().empty()) {
        return std::nullopt;
    }
    return vc3d::opendata::catalogVolumeSense(*_state->vpkg(), _state->currentVolumeId());
}

LineAnnotationController::SnapshotUmbilicus
LineAnnotationController::umbilicusForSnapshot(const std::string& annotationVolume) const
{
    SnapshotUmbilicus result;
    // Read in the annotation volume's own voxels, the fibers' frame on the map.
    const auto& stored = storedUmbilicus({annotationVolume, 1});
    const auto& umbilicus = stored.umbilicus;
    if (!umbilicus) {
        result.message = stored.problem;
        Logger()->warn("Fiber map: no usable umbilicus: {}", result.message.toStdString());
        return result;
    }
    for (const auto& p : umbilicus->points) {
        result.centers.push_back(cv::Vec3f(float(p[0]), float(p[1]), float(p[2])));
    }
    std::sort(result.centers.begin(), result.centers.end(),
              [](const cv::Vec3f& a, const cv::Vec3f& b) { return a[2] < b[2]; });
    result.label = tr("umbilicus %1").arg(QString::fromStdString(umbilicus->name));
    result.handedness = umbilicus->windingHandedness;
    result.uuid = umbilicus->uuid;
    result.version = umbilicus->version.version;
    return result;
}

std::string LineAnnotationController::storedFiberFileName(uint64_t fiberId) const
{
    const auto uuid = fiberUuidForId(fiberId);
    const auto connection = _state ? _state->objectStoreSession() : nullptr;
    const auto attachment = _state ? _state->storeFor("fiber") : std::nullopt;
    std::string fileName;
    if (!uuid.empty() && attachment) {
        connection->readStore(*attachment, [&](const vc::objects::StoreReader& reader, const auto&) {
            if (const auto object = reader.currentObject(uuid)) fileName = object->record.name + ".json";
        });
    }
    return fileName;
}

QString LineAnnotationController::fiberDisplayName(uint64_t fiberId) const
{
    const QString stem = vc3d::displayStemForFiberFile(QString::fromStdString(storedFiberFileName(fiberId)));
    return stem.isEmpty() ? tr("unnamed") : stem;
}

std::vector<std::string> LineAnnotationController::knownFiberTags() const
{
    // 'reviewed' leads the list (dialog pills follow the given order); the
    // store's fiber tags follow in sorted order.
    const std::string reviewedTag{vc3d::line_annotation::kReviewedTag};
    std::vector<std::string> tags{reviewedTag};
    const auto connection = _state ? _state->objectStoreSession() : nullptr;
    const auto attachment = _state ? _state->storeFor("fiber") : std::nullopt;
    if (!attachment) return tags;
    const auto view = QThread::currentThread() == thread() ? fiberStoreView(*attachment) : std::nullopt;
    const auto sameCursor = [](const vc::objects::FeedCursor& a, const vc::objects::FeedCursor& b) {
        return a.storeUuid == b.storeUuid && a.generation == b.generation && a.sequence == b.sequence;
    };
    if (view && _knownFiberTagsAtView && sameCursor(_knownFiberTagsAtView->first, *view)) return _knownFiberTagsAtView->second;
    connection->readStore(*attachment, [&](const vc::objects::StoreReader& reader, const auto&) {
        for (auto& tag : reader.objectTags(std::string{"fiber"}))
            if (tag != reviewedTag) tags.push_back(std::move(tag));
    });
    // Remembered only if the view did not move across the read.
    if (view && _fiberStoreView && sameCursor(*_fiberStoreView, *view)) _knownFiberTagsAtView.emplace(*view, tags);
    return tags;
}

void LineAnnotationController::onSurfaceChanged(std::string name,
                                                std::shared_ptr<Surface> surf,
                                                bool /*isEditUpdate*/)
{
    if (name != "segmentation" || !_state) {
        return;
    }
    for (const auto& pane : _panes) {
        if (pane.sourceKind == SourceKind::Segmentation) {
            _state->setSurface(pane.surfaceName, surf);
        }
    }
}

void LineAnnotationController::refreshChangedStoreFibers()
{
    const auto connection = _state ? _state->objectStoreSession() : nullptr;
    const auto attachment = _state ? _state->storeFor("fiber") : std::nullopt;
    if (!attachment) return;
    // During a background publication the store's head is that publication's
    // commit, not yet its sessions' pin: reconciled after its install.
    if (deferDuringPublication([this] { refreshChangedStoreFibers(); }, {}, "reconcile")) return;
    std::vector<uint64_t> changed;
    struct Reopen {
        bool editing = false;
        bool retry = false;
    };
    std::map<std::string, Reopen> reopen;
    connection->readStore(*attachment, [&](const vc::objects::StoreReader& reader, const auto&) {
        auto stale = [&](const auto& pin) {
            if (pin->attachment != *attachment) return true;
            const auto head = reader.currentObject(pin->reference().objectUuid);
            return !head || head->reference() != pin->reference() || head->record.retired;
        };
        // A fiber not yet committed (no revision) has nothing to be stale against.
        // A pane whose window closed is on its way out (its close save is
        // queued): it is not reopened; that save is refused if it is stale.
        for (const auto& pane : _panes) if (pane.session && pane.session->storePin &&
                                           pane.session->storePin->stored() &&
                                           std::find(_closingSurfaces.begin(), _closingSurfaces.end(), pane.surfaceName) ==
                                               _closingSurfaces.end() &&
                                           stale(pane.session->storePin)) {
            changed.push_back(pane.session->fiberId);
            reopen[pane.session->fiberUuid] = {!pane.session->readOnly,
                                               pane.session->watcher || pane.session->solveQueue.hasPending()};
        }
    });
    if (!changed.empty()) discardFiberPanes(changed);
    QScopedValueRollback<bool> keepEditingState(_applyOpenFibersEditable, false);
    for (const auto& [uuid, state] : reopen) {
        const auto id = fiberIdForUuid(uuid);
        if (!id || !ensureFiberInVolume(id, false)) continue;
        openFiber(id);
        // A pane being edited stays editable on the new revision.
        if (!state.editing || !enableFiberEditing(id) || !state.retry) continue;
        for (const auto& pane : _panes) if (pane.session && pane.session->fiberUuid == uuid) {
            startFiberModeOptimization(*pane.session, false);
            break;
        }
    }
    refreshBranchLineViews();
}

void LineAnnotationController::discardFiberPanes(const std::vector<uint64_t>& fiberIds)
{
    std::vector<PaneRecord> removed, kept;
    // Remove records before closing dialogs: close and surface signals re-enter.
    for (auto& pane : _panes) {
        const auto id = pane.session ? pane.session->fiberId : uint64_t(0);
        (std::find(fiberIds.begin(), fiberIds.end(), id) != fiberIds.end() ? removed : kept)
            .push_back(std::move(pane));
    }
    _panes = std::move(kept);
    for (auto& pane : removed) {
        if (pane.session) {
            if (pane.session->runningSolveCancel) pane.session->runningSolveCancel->store(true);
            pane.session->solveQueue.shutdown();
            if (pane.session->watcher) {
                auto* watcher = pane.session->watcher.data();
                disconnect(watcher, nullptr, this, nullptr);
                connect(watcher, &QFutureWatcher<OptimizationTaskResult>::finished, watcher, &QObject::deleteLater);
                pane.session->watcher = nullptr;
            }
        }
        if (pane.dialog) {
            pane.dialog->setCloseAfterFinalizationAllowed(true);
            pane.dialog->close();
        }
        if (_state) {
            _state->setSurface(pane.surfaceName, nullptr);
            if (pane.session) for (const auto& name : pane.session->generatedSurfaceNames)
                _state->setSurface(name, nullptr);
        }
    }
    invalidateSideStripQueries();
    _pendingSideStripIntersectionRequests.clear();
    _sideStripReuseCache.clear();
    _sideStripSessionSnapshotCache.clear();
}

void LineAnnotationController::handleFiberStoreCommitEvent(const vc::objects::StoreSessionEvent& event)
{
    if (!_state || event.attachment != _state->storeFor("fiber")) return;
    // Only this controller's installed background publications, already in
    // the view: the install updated the sessions, the cache and the panes.
    if (!event.revalidate && !event.changes.empty() && _fiberStoreView && _fiberStoreViewAttachment == event.attachment &&
        event.feedPosition && event.feedPosition->storeUuid == _fiberStoreView->storeUuid &&
        event.feedPosition->generation == _fiberStoreView->generation &&
        event.feedPosition->sequence <= _fiberStoreView->sequence &&
        std::all_of(event.changes.begin(), event.changes.end(),
                    [&](const auto& change) { return _installedPublicationSequences.contains(change.seq); })) {
        for (const auto& change : event.changes) _installedPublicationSequences.erase(change.seq);
        return;
    }
    if (!event.touches({"fiber", "fiber_branch", vc::objects::kAttachmentEdgeKind, "volume_transform", "volume_transform_choice"})) {
        // Nothing the decode cache depends on: only the position moves.
        applyFiberStoreEvent(event);
        return;
    }
    const HostedStatusScope statusScope(*this);
    ++_fiberDataGeneration;
    applyFiberStoreEvent(event);
    refreshChangedStoreFibers();
    emit fibersChanged();
}

bool LineAnnotationController::observedStoreRoutesChanged()
{
    const auto fiber = _state ? _state->storeFor("fiber") : std::nullopt;
    const auto umbilicus = _state ? _state->storeFor("umbilicus") : std::nullopt;
    if (fiber == _observedFiberStore && umbilicus == _observedUmbilicusStore) return false;
    _observedFiberStore = fiber;
    _observedUmbilicusStore = umbilicus;
    return true;
}

void LineAnnotationController::onVolumePackageChanged(std::shared_ptr<VolumePkg> /*pkg*/)
{
    (void)observedStoreRoutesChanged();  // the routes this reset is for
    abandonPublication();
    std::vector<uint64_t> ids{0};
    for (const auto& pane : _panes) if (pane.session) ids.push_back(pane.session->fiberId);
    discardFiberPanes(ids);
    _lastVolumeChanged.reset();
    ++_packageGeneration;
    _normalSources.clear();
    invalidateScrollUmbilicus();
    resetStoreDerivedState();
}

bool LineAnnotationController::placementAllowedByFocusBounds(
    const cv::Vec3d& point,
    bool suppressErrorDialogs) const
{
    const auto bounds = _state ? _state->activeFocusBounds() : std::nullopt;
    if (!bounds || contains_point(*bounds, point)) {
        return true;
    }
    showError(tr("The point is outside the active focus bounding box."),
              suppressErrorDialogs);
    return false;
}

void LineAnnotationController::handleLineSeed(const std::string& surfaceName,
                                              cv::Vec3f volumePoint,
                                              InitialDirectionMode directionMode,
                                              SeedOrigin seedOrigin,
                                              std::vector<std::string> seedTags)
{
    auto* pane = paneForSurface(surfaceName);
    if (!pane || !pane->session) {
        return;
    }

    auto& session = *pane->session;
    if (session.taskState == LineAnnotationSession::TaskState::Running) {
        showError(tr("Line optimization is already running."),
                  session.suppressErrorDialogs);
        return;
    }

    if (seedOrigin == SeedOrigin::NewPlacement &&
        !placementAllowedByFocusBounds(
            toVec3d(volumePoint), session.suppressErrorDialogs)) {
        return;
    }

    if (!ensureDatasetForSession(session)) {
        return;
    }

    session.nativeSeedTracePending = false;
    if (session.fiberOptimizationMode ==
        vc3d::line_annotation::FiberOptimizationMode::NativeFiberTrace3d) {
        const auto vpkg = _state ? _state->vpkg() : nullptr;
        const size_t fiberInferenceEntryCount = vpkg
            ? vpkg->fiberInferenceDatasetEntries().size()
            : 0;
        if (session.fiberOptimizationMode ==
                vc3d::line_annotation::FiberOptimizationMode::NativeFiberTrace3d &&
            (session.modelOnly || fiberFollowEnabled())) {
            if (!ensureFiberFollowService(session.suppressErrorDialogs, pane->dialog)) {
                return;
            }
            session.nativeSeedTracePending = true;
            Logger()->info("Line annotation new fiber will be traced by the fiber-follow model "
                           "after seed initialization");
        } else if (vc3d::line_annotation::shouldRunNativeSeedTrace(
                session.fiberOptimizationMode,
                vpkg && !vpkg->selectedFiberInferenceDataset().empty(),
                fiberInferenceEntryCount)) {
            if (!ensureFiberInferenceDatasetForSession(session)) {
                return;
            }
            session.nativeSeedTracePending = true;
            Logger()->info(
                "Line annotation new fiber will run native tracing after seed "
                "initialization");
        } else {
            Logger()->info(
                "Line annotation new fiber uses Lasagna seed initialization: "
                "no selected or unique fiber inference dataset is configured");
        }
    }

    session.initialDirectionMode = directionMode;
    ensureSessionFiberIdentity(session);
    const cv::Vec3d seedPoint(volumePoint[0], volumePoint[1], volumePoint[2]);
    session.seedPoint = seedPoint;
    session.focusedLinePosition = 0.0;
    session.focusedControlPoint = seedPoint;
    session.controlPoints = {{0.0, seedPoint, true, -1}};
    // Before startOptimization copies the controls into its task: the task's
    // result replaces session.controlPoints wholesale.
    session.controlPoints.front().tags = std::move(seedTags);
    setSessionOptimizationState(session, SessionOptimizationState::Unoptimized);
    syncLinkedBranchMetadataAfterFiberModification(session);
    if (session.modelOnly) {
        session.nativeSeedTracePending = false;
        auto axis = normalizedOrZero(session.sourceSliceNormal);
        if (!finiteDirection(axis)) axis = {0.0, 0.0, 1.0};
        if (directionMode == InitialDirectionMode::Sideways) {
            axis = normalizedOrZero(axis.cross(cv::Vec3d{0.0, 0.0, 1.0}));
            if (!finiteDirection(axis)) axis = {1.0, 0.0, 0.0};
        }
        session.optimizedLine = {};
        for (const auto& p : {seedPoint - axis, seedPoint, seedPoint + axis}) {
            vc::lasagna::LinePoint point;
            point.position = p;
            session.optimizedLine.points.push_back(point);
        }
        session.controlPoints.front().linePosition = 1.0;
        session.controlPoints.front().optimizedIndex = 1;
        startFiberModeOptimization(session, true);
    } else {
        startOptimization(session);
    }
}

vc3d::line_annotation::PreparedControlPointEdit
LineAnnotationController::applyGeometricControlPointEdit(
    LineAnnotationSession& session,
    const std::vector<cv::Vec3d>& currentLinePoints,
    const std::vector<double>& cumulativeArclengths,
    const std::vector<double>& controlLinePositions,
    GeometricControlPointEdit edit)
{
    // Display-normal inheritance: a new control inside a region of corrected
    // normals takes the interpolated normal, with its provenance recorded.
    // Captured before inserting a zero-offset CP or splicing the line, on
    // the current session geometry (not a display cache from before recent
    // edits).
    if (!edit.displayNormal && edit.nearbyControlIndices.empty() &&
        std::any_of(session.controlPoints.begin(), session.controlPoints.end(),
                    [](const auto& cp) { return cp.displayNormal.has_value(); })) {
        const auto field = displayFieldForSession(session, orientedLineNormalsForSession(session));
        std::vector<double> controlArcs;
        controlArcs.reserve(controlLinePositions.size());
        for (const double position : controlLinePositions)
            controlArcs.push_back(vc3d::fiber_line::arclengthAtLinePosition(cumulativeArclengths, position));
        edit.displayNormal = vc::fiber_tracer::inheritedFiberDisplayNormal(field, controlArcs,
            vc3d::fiber_line::arclengthAtLinePosition(cumulativeArclengths, edit.linePosition),
            edit.linePosition);
        edit.manualDisplayNormal = false;
    }

    // Purely geometric prepare: provisional display geometry only, in
    // microseconds and with NO GUI-thread chunk sampling - the freeze this
    // used to cause was up to four synchronous Ceres solves, and a residual
    // one was the splice resampling normals through the volume reads.
    // Provisional normals are re-indexed/interpolated from the previous model
    // instead; the fiber-mode re-optimization the caller runs afterwards
    // rebuilds the dirty spans properly (per-span rollouts, native traces,
    // authoritative normals) and replaces this geometry when it lands.
    // Throws (std::runtime_error) before touching the session on a failed
    // prepare or splice.
    vc3d::line_annotation::PreparedControlPointEdit prepared =
        vc3d::line_annotation::prepareGeometricControlPointEdit(
            currentLinePoints,
            session.controlPoints,
            edit.nearbyControlIndices,
            edit.linePosition,
            edit.point,
            edit.segmentLength);
    vc::lasagna::LineModel preparedLine = prepared.lineReconstructed
        ? vc3d::line_annotation::spliceLineModelWithInterpolatedNormals(
              session.optimizedLine,
              prepared.linePoints,
              prepared.replacedStart,
              prepared.replacedCount)
        : session.optimizedLine;
    if (const auto focusBounds = _state ? _state->activeFocusBounds()
                                        : std::nullopt) {
        vc3d::line_annotation::constrainLineOpenTailsToBounds(
            preparedLine, prepared.controlPoints, *focusBounds);
    }

    // Apply display metadata before publishing or scheduling the geometric
    // edit, so solve snapshots and autosaves observe one complete operation.
    if (edit.displayNormal) {
        prepared.controlPoints[prepared.replacementIndex].displayNormal = edit.displayNormal;
        prepared.controlPoints[prepared.replacementIndex].displayNormalSource =
            edit.manualDisplayNormal ? "manual" : "interpolated";
    }
    if (edit.direction)
        prepared.controlPoints[prepared.replacementIndex].direction = edit.direction;
    // Placing beyond a lone end break: the new control is a break too, so
    // the span between them is a gap (closed to placement, bridged by a
    // cubic spline by the policy below) and the damaged papyrus past the
    // break is never traced. session.controlPoints is still the pre-edit
    // list here (the prepared snapshot already holds the inserted control).
    if (const auto tagIndex = vc3d::line_annotation::appendedControlToTagAsBreak(
            session.controlPoints, prepared)) {
        vc3d::line_annotation::setControlPointTag(
            prepared.controlPoints[*tagIndex].tags, vc3d::line_annotation::kBreakTag, true);
    }
    session.controlPoints = prepared.controlPoints;
    // A collapse can make two break points neighbours (or part them): the
    // span tags and the gap goal policy follow before any solve runs.
    vc3d::line_annotation::applyGapSpanPolicy(session.controlPoints);
    remapCollapsedBranchControlPointIndices(prepared.oldToNewIndices,
                                            session.branches);
    session.optimizedLine = std::move(preparedLine);
    ++session.lineRevision;
    setSessionOptimizationState(session, SessionOptimizationState::Unoptimized);
    return prepared;
}

void LineAnnotationController::handleGeneratedControlPoint(const std::string& surfaceName,
                                                          cv::Vec3f volumePoint,
                                                          double linePosition,
                                                          std::optional<cv::Vec3f> lineAnchor,
                                                          std::optional<cv::Vec3d> displayNormal,
                                                          std::optional<cv::Vec3d> direction)
{
    // A placement made while an earlier save is still being published is
    // applied at once: only its own saves wait for that publication (its
    // install changes a session's pin and store ids, nothing a placement
    // made meanwhile).
    const HostedStatusScope statusScope(*this);
    auto* pane = paneForSurface(surfaceName);
    if (displayNormal)
        Logger()->info("Line annotation: cross-view normal edit received for surface '{}' at line position {}, point ({}, {}, {}), "
                       "normal ({}, {}, {}); pane {} session {}",
                       surfaceName, linePosition, volumePoint[0], volumePoint[1], volumePoint[2], (*displayNormal)[0],
                       (*displayNormal)[1], (*displayNormal)[2], pane ? "found" : "NOT FOUND",
                       pane && pane->session ? "present" : "MISSING");
    if (!pane || !pane->session) {
        if (displayNormal) {
            QStringList known;
            for (const auto& other : _panes) {
                QStringList generated;
                if (other.session)
                    for (const auto& name : other.session->generatedSurfaceNames) generated << QString::fromStdString(name);
                known << QStringLiteral("'%1' [%2]").arg(QString::fromStdString(other.surfaceName), generated.join(QStringLiteral(", ")));
            }
            showError(tr("The normal set in the cross view was NOT applied: no annotation pane owns the surface '%1' "
                         "(%2). Panes and their surfaces: %3.")
                          .arg(QString::fromStdString(surfaceName), pane ? tr("the pane has no session") : tr("no pane"),
                               known.join(QStringLiteral("; "))), false);
        }
        return;
    }

    // Owned for the duration: the preparation below yields, and the pane
    // is re-resolved by name afterwards (it can be erased meanwhile).
    const std::shared_ptr<LineAnnotationSession> owned = pane->session;
    auto& session = *owned;
    // A normal set in the cross view is never dropped without saying why.
    const bool suppressNormalError = session.suppressErrorDialogs;
    const auto normalDropped = [&](const QString& reason) {
        if (displayNormal)
            showError(tr("The normal set in the cross view was NOT applied: %1").arg(reason), suppressNormalError);
    };
    // Control-point edits deliberately do NOT refuse while a solve is in
    // flight: the session is mutated immediately, the in-flight solve is
    // superseded (epoch bump + cooperative cancel), and one solve over the
    // coalesced dirty spans follows. Only a seed solve still excludes edits,
    // via the empty-line check below.
    if (session.optimizedLine.points.empty() || session.controlPoints.empty()) {
        normalDropped(tr("the fiber has no line or no control points yet (%1 line points, %2 control points)")
                          .arg(session.optimizedLine.points.size()).arg(session.controlPoints.size()));
        return;
    }
    if (!placementAllowedByFocusBounds(
            toVec3d(volumePoint), session.suppressErrorDialogs)) {
        normalDropped(tr("the point lies outside the active focus bounding box"));
        return;
    }
    if (!prepareSessionForControlPlacement(surfaceName, owned, {})) {
        normalDropped(tr("the session could not be prepared for the edit (pending save or normal dataset; see the message before this one)"));
        return;
    }
    pane = paneForSurface(surfaceName);
    if (!pane || pane->session != owned) {
        normalDropped(tr("the annotation pane was replaced while the edit was prepared"));
        return;
    }

    const double maxPosition = static_cast<double>(session.optimizedLine.points.size() - 1);
    linePosition = std::clamp(linePosition, 0.0, maxPosition);
    std::vector<cv::Vec3d> currentLinePoints;
    currentLinePoints.reserve(session.optimizedLine.points.size());
    for (const auto& point : session.optimizedLine.points) {
        currentLinePoints.push_back(point.position);
    }
    if (lineAnchor && std::isfinite((*lineAnchor)[0]) && std::isfinite((*lineAnchor)[1]) &&
        std::isfinite((*lineAnchor)[2])) {
        // A rapid second click arrives while the previous edit's geometric
        // splice is still waiting for its landing: its line position was
        // measured on the previously DISPLAYED line, and the splice may have
        // renumbered since. Resolve it on the session line through the
        // position's own 3D line point (index-continuous nearest match, the
        // same remap the landing applies to the pane position). Where the
        // frames agree the anchor sits exactly on the line and the position
        // is unchanged. The CLICKED point must not drive this: a click is
        // deliberately off the line, and where another pass of the same fiber
        // runs through the cut plane the click can be nearer to that pass,
        // which sent the control point thousands of vertices away -- or
        // collapsed it into that pass's control point -- with nothing
        // visible happening at the cut the user was looking at.
        linePosition = vc3d::line_annotation::remappedGeneratedLinePositionFromAnchor(
            currentLinePoints, toVec3d(*lineAnchor), linePosition);
    }
    const auto cumulativeArclengths =
        vc3d::fiber_line::cumulativePolylineArclengths(currentLinePoints);
    std::vector<double> controlLinePositions;
    std::vector<bool> kollesisTerminations;
    controlLinePositions.reserve(session.controlPoints.size());
    kollesisTerminations.reserve(session.controlPoints.size());
    for (const auto& control : session.controlPoints) {
        controlLinePositions.push_back(control.linePosition);
        kollesisTerminations.push_back(vc3d::line_annotation::hasControlPointTag(
            control.tags, vc3d::line_annotation::kKollesisTerminationTag));
    }
    // A kollesis termination declares the fiber's end. The dialog refuses
    // such clicks itself (red marker), but the intersection-inspection strip
    // and cross-section clicks reach this handler directly, so the rule is
    // enforced here for every caller.
    if (vc3d::line_annotation::generatedLinePositionBeyondTaggedEnd(
            controlLinePositions, kollesisTerminations, linePosition)) {
        normalDropped(tr("line position %1 lies beyond a kollesis termination, which declares the fiber's end").arg(linePosition));
        return;
    }
    // Nothing is placed inside a gap span (two consecutive break points)
    // either; the breaks have to be removed first. Same reason for checking
    // here: the intersection-inspection clicks bypass the dialog's gate.
    {
        std::vector<std::pair<double, double>> gapLineRanges;
        for (const auto& [lower, upper] :
             vc3d::line_annotation::gapSpansForControls(session.controlPoints)) {
            gapLineRanges.emplace_back(session.controlPoints[lower].linePosition,
                                       session.controlPoints[upper].linePosition);
        }
        if (vc3d::line_annotation::generatedLinePositionInsideGap(gapLineRanges, linePosition)) {
            normalDropped(tr("line position %1 lies inside a gap between two break points").arg(linePosition));
            return;
        }
    }
    if (pane->dialog &&
        pane->dialog->maxControlPointExtrapolationDistanceVx() > 0) {
        if (!vc3d::fiber_line::linePositionWithinControlExtrapolationDistance(
                cumulativeArclengths,
                linePosition,
                controlLinePositions,
                static_cast<double>(
                    pane->dialog->maxControlPointExtrapolationDistanceVx()))) {
            normalDropped(tr("line position %1 lies more than the extrapolation distance (%2 vx) from every control point")
                              .arg(linePosition).arg(pane->dialog->maxControlPointExtrapolationDistanceVx()));
            return;
        }
    }
    const cv::Vec3d clicked(volumePoint[0], volumePoint[1], volumePoint[2]);

    const std::vector<size_t> nearbyControlIndices =
        vc3d::fiber_line::linePositionIndicesWithinArclengthRadius(
            cumulativeArclengths,
            linePosition,
            controlLinePositions,
            kMinimumControlPointSpacingBaseVoxels);
    if (!confirmLinkedControlPointEdits(session,
                                        nearbyControlIndices,
                                        tr("Replacing the nearby control points"))) {
        normalDropped(tr("replacing the linked control points here was declined"));
        return;
    }
    // The replacement point takes the union of the collapsed points' tags; a
    // break and a kollesis termination may not meet on one point, so a click
    // that would collapse one of each is refused rather than dropping a tag.
    {
        std::vector<std::string> unionTags;
        for (const size_t index : nearbyControlIndices) {
            if (index < session.controlPoints.size()) {
                unionTags = vc3d::line_annotation::mergedControlPointTags(
                    unionTags, session.controlPoints[index].tags);
            }
        }
        if (vc3d::line_annotation::controlPointTagsConflict(unionTags)) {
            showError(tr("Cannot collapse a break point with a kollesis termination; "
                         "remove one of the tags first."),
                      session.suppressErrorDialogs);
            return;
        }
    }

    GeometricControlPointEdit edit;
    edit.linePosition = linePosition;
    edit.point = clicked;
    edit.nearbyControlIndices = nearbyControlIndices;
    edit.displayNormal = displayNormal;
    edit.manualDisplayNormal = displayNormal.has_value();
    edit.direction = direction;
    const auto placed = placeControlInSession(surfaceName, owned, currentLinePoints, cumulativeArclengths,
                                              controlLinePositions, std::move(edit), {});
    if (displayNormal) armNormalCheck(surfaceName, clicked, *displayNormal, placed);
}

namespace {
// Angle between two axes (a normal and its negative are the same), degrees; NaN where one is no direction.
double axisAngleDegrees(const cv::Vec3d& a, const cv::Vec3d& b)
{
    const double na = cv::norm(a), nb = cv::norm(b);
    if (!(na > 0) || !(nb > 0) || !std::isfinite(na) || !std::isfinite(nb)) return std::numeric_limits<double>::quiet_NaN();
    return std::acos(std::clamp(std::abs(a.dot(b)) / (na * nb), 0.0, 1.0)) * 180.0 / std::acos(-1.0);
}
QString vectorText(const cv::Vec3d& v)
{
    return QStringLiteral("(%1, %2, %3)").arg(v[0], 0, 'f', 3).arg(v[1], 0, 'f', 3).arg(v[2], 0, 'f', 3);
}
} // namespace

void LineAnnotationController::armNormalCheck(const std::string& surfaceName, const cv::Vec3d& point,
                                              const cv::Vec3d& normal, std::optional<size_t> placedIndex)
{
    auto* pane = paneForSurface(surfaceName);
    if (!pane || !pane->session) {
        showError(tr("The normal set in the cross view was NOT applied: the annotation pane is gone."), false);
        return;
    }
    auto& session = *pane->session;
    if (!placedIndex || *placedIndex >= session.controlPoints.size()) {
        showError(tr("The normal set in the cross view was NOT applied: no control point was placed for it "
                     "(see the message before this one)."), session.suppressErrorDialogs);
        return;
    }
    const auto& control = session.controlPoints[*placedIndex];
    if (!control.displayNormal || control.displayNormalSource != "manual" ||
        !(axisAngleDegrees(*control.displayNormal, normal) < 0.5)) {
        showError(tr("The normal set in the cross view was NOT applied: control point %1 carries %2 (source '%3') "
                     "instead of the requested %4.")
                      .arg(*placedIndex + 1)
                      .arg(control.displayNormal ? vectorText(*control.displayNormal) : tr("no normal"))
                      .arg(QString::fromStdString(control.displayNormalSource)).arg(vectorText(normal)),
                  session.suppressErrorDialogs);
        return;
    }
    static uint64_t serial = 0;
    session.pendingNormalCheck = LineAnnotationSession::PendingNormalCheck{control.volumePoint, normal, ++serial};
    Logger()->info("Line annotation: normal {} set on control point {} at {}; awaiting the rebuilt views",
                   vectorText(normal).toStdString(), *placedIndex + 1, vectorText(control.volumePoint).toStdString());
    // The views must show it: if they are not rebuilt at all, that is said too.
    const uint64_t armed = serial;
    QTimer::singleShot(30000, this, [this, surfaceName, armed]() {
        auto* later = paneForSurface(surfaceName);
        if (!later || !later->session || !later->session->pendingNormalCheck ||
            later->session->pendingNormalCheck->serial != armed) return;
        verifyNormalCheck(surfaceName, false);
    });
}

void LineAnnotationController::verifyNormalCheck(const std::string& surfaceName, bool viewsRebuilt)
{
    auto* pane = paneForSurface(surfaceName);
    if (!pane || !pane->session || !pane->session->pendingNormalCheck) return;
    auto& session = *pane->session;
    const auto check = *session.pendingNormalCheck;
    const bool solving = session.taskState == LineAnnotationSession::TaskState::Running || session.solveQueue.hasPending();
    const bool finalLook = !viewsRebuilt;
    // A re-trace still running is not a lost edit: look again when it has
    // had more time, for up to 10 minutes, and say that it is being waited for.
    if (finalLook && solving && check.finalLooks < 20) {
        ++session.pendingNormalCheck->finalLooks;
        Logger()->info("Line annotation: normal check postponed, the re-trace after the edit is still running ({} s so far)",
                       30 * session.pendingNormalCheck->finalLooks);
        const uint64_t armed = check.serial;
        QTimer::singleShot(30000, this, [this, surfaceName, armed]() {
            auto* later = paneForSurface(surfaceName);
            if (!later || !later->session || !later->session->pendingNormalCheck ||
                later->session->pendingNormalCheck->serial != armed) return;
            verifyNormalCheck(surfaceName, false);
        });
        return;
    }
    const bool underSolveReview = session.fiberId != 0 && _solverLineNormals.contains(session.fiberId);
    const QString context = tr("\nBaseline normals: %1. Volume shown: %2. Line: %3 points, revision %4; views built for revision %5. "
                               "Task state %6, optimization state %7, pending solve work: %8. Last view error: '%9'.")
        .arg(underSolveReview ? tr("the scaffold solve under review")
                              : (session.usingFiberNormals ? tr("fiber prediction '%1'").arg(QString::fromStdString(session.selectedDatasetLocation))
                                                           : tr("Lasagna '%1'").arg(QString::fromStdString(session.selectedDatasetLocation))))
        .arg(_state ? QString::fromStdString(_state->currentVolumeId()) : tr("none"))
        .arg(session.optimizedLine.points.size()).arg(session.lineRevision).arg(session.shownLineNormalsRevision)
        .arg(int(session.taskState)).arg(int(session.optimizationState)).arg(solving ? tr("yes") : tr("no"))
        .arg(QString::fromStdString(session.error));
    const auto report = [&](const QString& what) {
        session.pendingNormalCheck.reset();
        showError(tr("The normal set in the cross view is NOT in effect: %1%2").arg(what, context), session.suppressErrorDialogs);
    };
    // The final look, 30 s after the edit: it must have been seen in rebuilt
    // views, still be there, and be in the store.
    if (finalLook && !check.seenInViews) {
        report(tr("it was never seen in rebuilt views within %1 s of the edit.").arg(30 * (check.finalLooks + 1)));
        return;
    }
    // The control point that carries it: by position, the nearest within 2 voxels.
    std::optional<size_t> index;
    double best = 4.0;
    for (size_t i = 0; i < session.controlPoints.size(); ++i) {
        const cv::Vec3d delta = session.controlPoints[i].volumePoint - check.point;
        if (delta.dot(delta) <= best) { best = delta.dot(delta); index = i; }
    }
    if (!index) {
        // A solve still running may yet move things; once nothing is pending this is final.
        if (!solving || finalLook) report(tr("no control point is left within 2 voxels of %1, where it was set.").arg(vectorText(check.point)));
        return;
    }
    const auto& control = session.controlPoints[*index];
    if (!control.displayNormal) {
        report(tr("control point %1 lost its manual normal.").arg(*index + 1));
        return;
    }
    const double storedAngle = axisAngleDegrees(*control.displayNormal, check.normal);
    if (!(storedAngle < 15.0)) {
        report(tr("control point %1 now carries %2, %3 degrees from the requested %4.")
                   .arg(*index + 1).arg(vectorText(*control.displayNormal)).arg(storedAngle, 0, 'f', 1).arg(vectorText(check.normal)));
        return;
    }
    if (session.shownLineNormalsRevision != session.lineRevision || session.shownLineNormals.size() != session.optimizedLine.points.size()) {
        if (!solving || finalLook) report(tr("the views show the normals of another line revision (%1 normals for %2 line points).")
                                 .arg(session.shownLineNormals.size()).arg(session.optimizedLine.points.size()));
        return;
    }
    const cv::Vec3d shown = vc::fiber_tracer::displayVectorAt(session.shownLineNormals, control.linePosition);
    const cv::Vec3d baseline = *index < session.displayField.controlBaselines.size()
        ? session.displayField.controlBaselines[*index] : cv::Vec3d(0, 0, 0);
    const double shownAngle = axisAngleDegrees(shown, *control.displayNormal);
    Logger()->info("Line annotation: normal check at control point {}: stored {} shown {} ({:.1f} degrees apart), baseline {} "
                   "({:.1f} degrees from the stored normal), solve pending {}",
                   *index + 1, vectorText(*control.displayNormal).toStdString(), vectorText(shown).toStdString(), shownAngle,
                   vectorText(baseline).toStdString(), axisAngleDegrees(baseline, *control.displayNormal), solving);
    // What was set is what must be shown at its control point: 3 degrees of slack, no more.
    if (!(shownAngle < 3.0)) {
        // While a solve is pending the views may be the previous ones; the final look reports regardless.
        if (solving && !finalLook) return;
        report(tr("control point %1 carries %2, but the views show %3 there, %4 degrees off (baseline %5, %6 degrees "
                  "from the stored normal; offset applied %7 degrees).")
                   .arg(*index + 1).arg(vectorText(*control.displayNormal)).arg(vectorText(shown))
                   .arg(shownAngle, 0, 'f', 1).arg(vectorText(baseline))
                   .arg(axisAngleDegrees(baseline, *control.displayNormal), 0, 'f', 1)
                   .arg(*index < session.displayField.controlOffsets.size()
                            ? session.displayField.controlOffsets[*index] * 180.0 / std::acos(-1.0) : 0.0, 0, 'f', 1));
        return;
    }
    if (solving && !finalLook) return; // confirmed again when the pending solve has landed
    if (!finalLook) {
        if (!session.pendingNormalCheck->seenInViews)
            Logger()->info("Line annotation: normal on control point {} seen in the rebuilt views ({:.1f} degrees from the stored "
                           "normal, {:.1f} from the requested one); checked again 30 s after the edit",
                           *index + 1, shownAngle, storedAngle);
        session.pendingNormalCheck->seenInViews = true;
        return;
    }
    // In the store: the saved fiber's control point at that position carries it.
    if (!session.suppressFiberSave && session.storePin && session.storePin->stored()) {
        const auto stored = readStoredFiber(session.fiberId, true);
        std::optional<cv::Vec3d> storedNormal;
        bool found = false;
        if (stored)
            for (const auto& saved : stored->controlPoints)
                if (pointsApproximatelyEqual(cv::Vec3d(saved), control.volumePoint)) { found = true; storedNormal = saved.displayNormal; break; }
        if (!stored || !found || !storedNormal || !(axisAngleDegrees(*storedNormal, *control.displayNormal) < 0.5)) {
            report(tr("it is shown, but NOT saved: %1.")
                       .arg(!stored ? tr("the stored fiber could not be read")
                            : !found ? tr("the stored fiber has no control point at %1 (the session's control point %2 is unsaved)")
                                           .arg(vectorText(control.volumePoint)).arg(*index + 1)
                            : !storedNormal ? tr("the stored control point carries no normal")
                            : tr("the stored control point carries %1 instead of %2")
                                  .arg(vectorText(*storedNormal), vectorText(*control.displayNormal))));
            return;
        }
    }
    Logger()->info("Line annotation: normal on control point {} confirmed 30 s after the edit: shown ({:.1f} degrees from the "
                   "stored normal) and saved", *index + 1, shownAngle);
    session.pendingNormalCheck.reset();
}

bool LineAnnotationController::prepareSessionForControlPlacement(
    const std::string& surfaceName,
    const std::shared_ptr<LineAnnotationSession>& owned,
    const std::function<bool()>& stillValid)
{
    // The yields that precede a placement's geometry capture, in the order
    // the interactive handler always ran them: a debounced autosave still
    // holds the LAST landing's geometry and could never be saved once the
    // edit mutates the session (the flush refuses unoptimized sessions), so
    // it is persisted first; then the Lasagna dataset (a picker). After
    // each, lifetime, validity and the pane (by name) are re-checked: the
    // caller captures its geometry only after this returns true.
    const QPointer<LineAnnotationController> alive(this);
    LineAnnotationSession& session = *owned;
    const auto paneIntact = [this, &surfaceName, &owned]() {
        auto* pane = paneForSurface(surfaceName);
        return pane && pane->session == owned;
    };
    if (session.autoSaveScheduled) {
        flushSessionAutoSave(session.surfaceName);
        if (!alive || (stillValid && !stillValid()) || !paneIntact()) {
            return false;
        }
    }
    if (!ensureDatasetForSession(session, true, stillValid)) {
        return false;
    }
    if (!alive || (stillValid && !stillValid()) || !paneIntact()) {
        return false;
    }
    return true;
}

std::optional<size_t> LineAnnotationController::placeControlInSession(
    const std::string& surfaceName,
    const std::shared_ptr<LineAnnotationSession>& owned,
    const std::vector<cv::Vec3d>& currentLinePoints,
    const std::vector<double>& cumulativeArclengths,
    const std::vector<double>& controlLinePositions,
    GeometricControlPointEdit edit,
    const std::function<bool()>& stillValid,
    const std::function<void()>& mutated)
{
    // The placement tail shared by the interactive handler (which computed
    // edit.nearbyControlIndices from its click) and the automatic link
    // (which passes an explicitly empty collapse set): rollback capture,
    // the geometric prepare + splice, branch-metadata sync and saves, the
    // dialog overlays, the span-solve dispatch (auto mode) or the view
    // materialization (manual mode), debug json. Returns the index of the
    // placed (or replacing) control in the session; nullopt means either
    // that nothing was placed (the error was shown here) or that a validity
    // check failed AFTER the geometric mutation committed (a caller that
    // must know reads the control back by its position).
    const QPointer<LineAnnotationController> alive(this);
    auto* pane = paneForSurface(surfaceName);
    if (!pane || pane->session != owned) {
        return std::nullopt;
    }
    LineAnnotationSession& session = *owned;

    const std::vector<vc3d::line_annotation::LineControlPoint> previousControls =
        session.controlPoints;
    const std::vector<FiberBranchRef> previousBranches = session.branches;
    const cv::Vec3d previousSeedPoint = session.seedPoint;
    const double previousFocusedLinePosition = session.focusedLinePosition;
    const std::optional<cv::Vec3d> previousFocusedControlPoint =
        session.focusedControlPoint;
    const SessionOptimizationState previousOptimizationState =
        session.optimizationState;
    // The collapse rollback needs the pre-edit line; a multi-collapse can
    // only come from the nearby set, so the copy is taken only when one is
    // possible.
    std::optional<vc::lasagna::LineModel> previousLine;
    if (edit.nearbyControlIndices.size() > 1) {
        previousLine = session.optimizedLine;
    }
    const bool autoReoptimize =
        !pane->dialog ||
        pane->dialog->reoptimizationMode() ==
            LineAnnotationDialog::ReoptimizationMode::AutoReoptimize;
    // Both modes share the geometric prepare + splice (applyGeometricControlPointEdit):
    // the manual (no-reoptimize) branch used to update only the control
    // list, leaving the line without the moved control's vertex — an
    // in-memory state that violates the loader's exact-subset contract and
    // made superseded-solve merging impossible. Only the solve bookkeeping
    // at the end differs by mode.
    const auto updateStart = Clock::now();
    const bool normalEdit = edit.displayNormal.has_value() && edit.manualDisplayNormal;
    vc3d::line_annotation::PreparedControlPointEdit prepared;
    try {
        const int initialCenterlineLengthVx = pane->dialog
            ? std::max(2, pane->dialog->extrapolationDistanceVx() * 2)
            : vc3d::settings::line_annotation::EXTRAPOLATION_DISTANCE_VX_DEFAULT * 2;
        edit.segmentLength = initialLineDiscretization(initialCenterlineLengthVx).segmentLength;
        prepared = applyGeometricControlPointEdit(session, currentLinePoints,
                                                  cumulativeArclengths,
                                                  controlLinePositions, edit);
    } catch (const std::exception& ex) {
        showError(tr("Could not update line control point: %1")
                      .arg(QString::fromStdString(ex.what())),
                  session.suppressErrorDialogs);
        return std::nullopt;
    }
    const bool editedExistingControl = !prepared.collapsedOldIndices.empty();
    const size_t collapsedControlCount = prepared.collapsedOldIndices.size();
    const std::vector<vc3d::line_annotation::LineControlPoint> branchRemapControls =
        prepared.controlPointsBeforeLineUpdate;
    const std::vector<FiberBranchRef> branchRemapBranches = session.branches;
    // A rollback captured by an earlier edit or mode/goal change restores a
    // state this edit is about to build on top of; applying it to a later
    // solve failure would silently discard this edit too. Each edit owns at
    // most its own.
    disarmRollbackSnapshots(session);
    session.optimizedLineBeforeModeChange.reset();
    session.branchesBeforeModeChange.reset();
    session.restoreFiberOptimizationModeOnFailure = false;
    if (collapsedControlCount > 1) {
        session.controlPointCollapseRollback =
            LineAnnotationSession::ControlPointCollapseRollback{
                previousControls,
                previousLine ? *previousLine : session.optimizedLine,
                session.optimizationReport,
                previousBranches,
                session.selectedManifestPath,
                previousSeedPoint,
                previousFocusedLinePosition,
                previousFocusedControlPoint,
                session.lineWasOptimized,
                session.fiberMetricsMatchStoredFiber,
                previousOptimizationState};
    }

    const auto& changed = session.controlPoints[prepared.replacementIndex];
    session.focusedLinePosition = changed.linePosition;
    session.focusedControlPoint = changed.volumePoint;
    if (changed.isSeed) {
        session.seedPoint = changed.volumePoint;
    }
    if (collapsedControlCount <= 1 && session.fiberId != 0 &&
        session.fiberMetricsMatchStoredFiber) {
        session.fiberMetricsMatchStoredFiber = false;
        invalidateFiberAlignmentMetrics(session.fiberId, true);
    }

    if (collapsedControlCount <= 1) {
        const BranchMetadataSyncResult branchSync =
            syncLinkedBranchMetadataAfterFiberModification(
                session,
                &branchRemapControls,
                &branchRemapBranches);
        scheduleBranchMetadataSaves(branchSync.affectedFiberIds, session.fiberId, true);
    } else if (!autoReoptimize) {
        // Auto mode defers the multi-collapse's reciprocal cleanup to the
        // solve landing; in manual mode no landing follows, so run the sync
        // now (the pre-unification manual path always did). The sync mutates
        // and saves LINKED fibers, which no local rollback can restore, so
        // the collapse rollback is disarmed with it.
        const BranchMetadataSyncResult branchSync =
            syncLinkedBranchMetadataAfterFiberModification(
                session, nullptr, &previousBranches);
        scheduleBranchMetadataSaves(branchSync.affectedFiberIds, session.fiberId, true);
        disarmRollbackSnapshots(session);
    }

    // The operation's own mutations (the splice, the metadata saves and
    // their generation bumps) are done: a caller advances its expectations
    // here, before the materialization below can yield.
    if (mutated) {
        mutated();
    }
    // Immediate feedback: the new control point appears in the overlays now;
    // the strip geometry itself follows when the asynchronous solve lands.
    if (pane->dialog) {
        pane->dialog->setGeneratedBranchOverlayData(
            controlMarkersForSession(session),
            generatedBranchLinePointsForSession(session),
            generatedBranchLinkMarkers(session.branches),
            true,
            generatedSpanAlignmentMetricsForSession(session));
    }

    const std::string updateEventName = std::string(collapsedControlCount > 1
        ? "control_collapse_span_update"
        : (editedExistingControl ? "control_edit_span_update"
                                 : "control_add_span_update")) +
        (autoReoptimize ? "" : "_no_reopt");
    const double updateMs = elapsedMs(updateStart, Clock::now());
    Logger()->info("Line annotation Lasagna stage timing: event={} overall_ms={:.3f} points={}",
                   updateEventName,
                   updateMs,
                   session.optimizedLine.points.size());
    writeLineDebugJson(updateEventName,
                       session.controlPoints,
                       session.optimizedLine);
    saveSessionAsFiber(session, false, true);
    // Discard the superseded solve and requeue its work against this revision.
    if (session.runningSolveCancel) session.runningSolveCancel->store(true);
    session.solveQueue.noteSessionMutated();
    {
        const size_t spanCount = session.controlPoints.size() > 1
            ? session.controlPoints.size() - 1
            : 0;
        session.solveQueue.remapPendingDirty(prepared.oldToNewIndices,
                                             spanCount);
        if (!vc3d::line_annotation::OptimizationCoalescingQueue::remapDirtySpans(
                session.runningSolveDirtySegments,
                prepared.oldToNewIndices,
                spanCount)) {
            session.runningSolveFullLine = true;
            session.runningSolveDirtySegments.clear();
        }
        // Merge bookkeeping: compose the solve-start -> current control map
        // with this edit's renumbering, and record the edit's spans so the
        // landing keeps their provisional geometry.
        if (session.runningSolveControlMap) {
            auto& map = *session.runningSolveControlMap;
            bool valid = true;
            for (auto& entry : map) {
                if (entry >= prepared.oldToNewIndices.size()) {
                    valid = false;
                    break;
                }
                entry = prepared.oldToNewIndices[entry];
            }
            for (size_t k = 1; valid && k < map.size(); ++k) {
                valid = map[k - 1] <= map[k];
            }
            if (valid &&
                !vc3d::line_annotation::OptimizationCoalescingQueue::
                    remapDirtySpans(session.runningSolveEditedSpans,
                                    prepared.oldToNewIndices,
                                    spanCount)) {
                valid = false;
            }
            if (valid) {
                session.runningSolveEditedSpans.insert(
                    session.runningSolveEditedSpans.end(),
                    prepared.dirtySegmentIndices.begin(),
                    prepared.dirtySegmentIndices.end());
                std::sort(session.runningSolveEditedSpans.begin(),
                          session.runningSolveEditedSpans.end());
                session.runningSolveEditedSpans.erase(
                    std::unique(session.runningSolveEditedSpans.begin(),
                                session.runningSolveEditedSpans.end()),
                    session.runningSolveEditedSpans.end());
            } else {
                session.runningSolveControlMap.reset();
                session.runningSolveEditedSpans.clear();
            }
        }
    }
    session.solveQueue.addPending(prepared.dirtySegmentIndices, false);
    if (autoReoptimize) {
        scheduleSolveDispatch(session);
        // A normal set by hand is shown at once, on the provisional geometry:
        // the re-trace can take a long time, and until it lands the views
        // would show the old normal as if the edit were lost. The landing
        // rebuilds them again on the final geometry.
        if (normalEdit && !session.suppressGeneratedViews) {
            materializeGeneratedViews(session, stillValid);
            if (!alive || (stillValid && !stillValid())) {
                return std::nullopt;
            }
            pane = paneForSurface(surfaceName);
            if (!pane || pane->session != owned) {
                return std::nullopt;
            }
        }
    } else if (!session.suppressGeneratedViews &&
               session.taskState != LineAnnotationSession::TaskState::Running) {
        // Manual mode has no landing to publish the spliced line into the
        // strip surfaces; rebuild the views now or every later click and
        // intersection query works against a display whose geometry no
        // longer matches the session. (While a superseded solve is still
        // running, its landing refreshes the views instead.)
        materializeGeneratedViews(session, stillValid);
        // The materialization can show a modal (a normal reset): lifetime
        // and validity first, then the pane by name.
        if (!alive || (stillValid && !stillValid())) {
            return std::nullopt;
        }
        pane = paneForSurface(surfaceName);
        if (!pane || pane->session != owned) {
            return std::nullopt;
        }
    }
    syncDialogLineSolveActivity(session);
    return prepared.replacementIndex;
}
std::optional<uint64_t> LineAnnotationController::createLinkedSeedFiber(
    const LinkedSeedParent& parent,
    const cv::Vec3d& seedPoint,
    const cv::Vec3d& requestedLinkDirection,
    const LineAnnotationSession& templateSession)
{
    // A background save in flight may be storing this fiber: what is read
    // and changed here must start from that save's result.
    if (!joinPublicationOrReport()) return std::nullopt;
    const cv::Vec3d linkDirection = normalizedOrZero(requestedLinkDirection);
    const cv::Vec3d parentEndpointDirection =
        endpointTangentFromLinePoints(parent.linePoints, parent.point, linkDirection);

    // A one-control fiber at the clicked point; opening it runs the seed
    // initialization with the link direction as the slice normal.
    auto linkedSeedRecord = std::make_shared<LineAnnotationSession>();
    linkedSeedRecord->suppressErrorDialogs = templateSession.suppressErrorDialogs;
    linkedSeedRecord->fiberId = std::max(nextFiberId(), parent.fiberId + 1);
    linkedSeedRecord->sourceSliceNormal = linkDirection;
    linkedSeedRecord->initialDirectionMode = InitialDirectionMode::ZInOut;
    linkedSeedRecord->selectedDatasetLocation = templateSession.selectedDatasetLocation;
    linkedSeedRecord->selectedLasagnaManifestIdentity =
        templateSession.selectedLasagnaManifestIdentity;
    linkedSeedRecord->selectedManifestPath = templateSession.selectedManifestPath;
    linkedSeedRecord->workingToBaseScale = templateSession.workingToBaseScale;
    linkedSeedRecord->dataset = templateSession.dataset;
    linkedSeedRecord->normalSampler = templateSession.normalSampler;
    linkedSeedRecord->usingFiberNormals = templateSession.usingFiberNormals;
    linkedSeedRecord->modelOnly = templateSession.modelOnly;
    ensureSessionFiberIdentity(*linkedSeedRecord);

    // The seed keeps the view's requested link direction as its own
    // endpoint direction (a one-point child has no tangent).
    const FiberBranchRef parentToLinked = vc3d::line_annotation::makeBranchRef(
        parent.controlPointIndex, parent.point, parentEndpointDirection,
        linkedSeedRecord->fiberId, linkedSeedRecord->fiberFileName, 0, seedPoint, linkDirection,
        /*pending=*/true, parent.adjacent, /*autoLink=*/false);

    try {
        // Inside the try: with several live copies of the parent a partial
        // insertion must be rolled back like every later failure.
        parent.addRef(parentToLinked);
        StoredFiber parentFiber = parent.storedFiber();
        // The reciprocal ref must carry the parent's STORED control index; a
        // live session's index may differ, so read it back from the snapshot.
        const auto storedParentBranch = std::find_if(
            parentFiber.branches.begin(),
            parentFiber.branches.end(),
            [&parentToLinked](const FiberBranchRef& branch) {
                return branch.branchFiberId == parentToLinked.branchFiberId &&
                       branch.branchControlPointIndex == parentToLinked.branchControlPointIndex &&
                       pointsApproximatelyEqual(branch.controlPointPosition,
                                                parentToLinked.controlPointPosition);
            });
        if (storedParentBranch == parentFiber.branches.end()) {
            throw std::runtime_error("link entry missing after serialization");
        }

        const FiberBranchRef linkedToParent = vc3d::line_annotation::reciprocalBranchRef(
            *storedParentBranch, parentFiber.id, parentFiber.fileName);
        linkedSeedRecord->branches.push_back(linkedToParent);
        linkedSeedRecord->showLinkedLineOverlays = false;
        linkedSeedRecord->surfaceName = "linked_fiber_create_only";
        linkedSeedRecord->sourceAnnotationSurfaceName = linkedSeedRecord->surfaceName;
        linkedSeedRecord->seedPoint = seedPoint;
        linkedSeedRecord->focusedLinePosition = 0.0;
        linkedSeedRecord->focusedControlPoint = seedPoint;
        linkedSeedRecord->controlPoints = {{0.0, seedPoint, true, -1}};
        linkedSeedRecord->optimizedLine = syntheticLineModelFromPoints({seedPoint});
        linkedSeedRecord->taskState = LineAnnotationSession::TaskState::Succeeded;
        linkedSeedRecord->optimizationState = SessionOptimizationState::Optimized;

        StoredFiber linkedFiber = storedFiberFromSession(*linkedSeedRecord);
        // The seed session is never a pane, so makeFiberSaveSnapshot cannot
        // bind it; like the template session it is in the volume's voxels.
        const auto volume = _state ? _state->currentVolume() : nullptr;
        if (!volume)
            throw std::runtime_error("An active volume is required to bind a new fiber");
        linkedFiber.coordinateIdentity["coordinates"] = vc::objects::volumeCoordinates(*_state->annotationVolume());
        const uint64_t linkedFiberId = linkedFiber.id;
        commitFibers({&parentFiber, &linkedFiber});
        return linkedFiberId;
    } catch (const std::exception& ex) {
        parent.rollback(parentToLinked);
        showError(tr("Could not save linked fiber: %1").arg(QString::fromStdString(ex.what())),
                  templateSession.suppressErrorDialogs);
        return std::nullopt;
    }
}

void LineAnnotationController::handleGeneratedNewLineAnnotationLinkedToCandidate(
    const std::string& surfaceName,
    cv::Vec3f volumePoint,
    cv::Vec3f requestedLinkDirection)
{
    auto* pane = paneForSurface(surfaceName);
    if (!pane || !pane->session) {
        return;
    }
    auto& session = *pane->session;
    if (session.taskState == LineAnnotationSession::TaskState::Running) {
        showError(tr("Line optimization is already running."), session.suppressErrorDialogs);
        return;
    }
    const cv::Vec3d seedPoint = toVec3d(volumePoint);
    if (!finitePoint(seedPoint)) {
        showError(tr("Could not determine a finite point for the new line annotation from the "
                     "clicked location."),
                  session.suppressErrorDialogs);
        return;
    }
    if (!placementAllowedByFocusBounds(seedPoint, session.suppressErrorDialogs)) {
        return;
    }
    const cv::Vec3d linkDirection = toVec3d(requestedLinkDirection);
    if (!finiteDirection(linkDirection)) {
        showError(tr("Could not determine a finite linked-fiber direction from the current view."),
                  session.suppressErrorDialogs);
        return;
    }
    if (!_linkCandidate || _linkCandidate->fiberId == 0) {
        showError(tr("No link candidate is designated."), session.suppressErrorDialogs);
        return;
    }
    // Cross-fiber operation: make sure no participating fiber's newest
    // geometry is still session-only behind a debounced autosave.
    flushAllPendingSessionAutoSaves();
    // The new fiber inherits this session's dataset and is opened right away.
    if (!ensureDatasetForSession(session)) {
        return;
    }
    const LinkCandidate candidate = *_linkCandidate;

    // The candidate's fiber may be live in several panes at once (the clicked
    // dialog session and a dialog-less inspection session, say) and only one
    // of them is saved by the open below: every live copy gets the ref.
    struct LiveParent {
        LineAnnotationSession* session = nullptr;
        bool hasDialog = false;
        int controlIndex = -1;
    };
    std::vector<LiveParent> liveParents;
    for (const auto& record : _panes) {
        if (record.session && record.session->fiberId == candidate.fiberId) {
            liveParents.push_back({record.session.get(), record.dialog != nullptr, -1});
        }
    }

    LinkedSeedParent parent;
    parent.adjacent = candidate.adjacent;
    if (!liveParents.empty()) {
        for (auto& live : liveParents) {
            if (live.session->taskState == LineAnnotationSession::TaskState::Running) {
                showError(tr("Line optimization is already running."),
                          session.suppressErrorDialogs);
                return;
            }
            const auto index = sessionControlPointIndexByPosition(
                live.session->controlPoints, candidate.position);
            if (!index) {
                _linkCandidate.reset();
                showError(tr("The link candidate control point no longer exists."),
                          session.suppressErrorDialogs);
                return;
            }
            if (controlPointHasBranchLink(live.session->branches,
                                          static_cast<size_t>(*index))) {
                showError(tr("The link candidate is already linked; unlink it first."),
                          session.suppressErrorDialogs);
                return;
            }
            live.controlIndex = *index;
        }
        const auto authoritativeIt = std::find_if(
            liveParents.begin(), liveParents.end(),
            [](const LiveParent& live) { return live.hasDialog; });
        const LiveParent authoritative =
            authoritativeIt != liveParents.end() ? *authoritativeIt : liveParents.front();
        parent.fiberId = authoritative.session->fiberId;
        parent.controlPointIndex = authoritative.controlIndex;
        parent.point = authoritative.session
                           ->controlPoints[static_cast<size_t>(authoritative.controlIndex)]
                           .volumePoint;
        parent.linePoints = linePointPositions(authoritative.session->optimizedLine);
        // The candidate CP was verified unlinked in every copy and the new
        // fiber id is fresh, so the ref cannot already be present.
        parent.addRef = [liveParents](const FiberBranchRef& ref) {
            for (const auto& live : liveParents) {
                FiberBranchRef sessionRef = ref;
                sessionRef.controlPointIndex = live.controlIndex;
                live.session->branches.push_back(sessionRef);
            }
        };
        parent.rollback = [liveParents](const FiberBranchRef& ref) {
            for (const auto& live : liveParents) {
                auto& branches = live.session->branches;
                branches.erase(
                    std::remove_if(branches.begin(), branches.end(),
                                   [&ref](const FiberBranchRef& branch) {
                                       return branch.branchFiberId == ref.branchFiberId &&
                                              branch.branchControlPointIndex ==
                                                  ref.branchControlPointIndex;
                                   }),
                    branches.end());
            }
        };
        parent.storedFiber = [this, authoritativeSession = authoritative.session]() {
            return storedFiberFromSession(*authoritativeSession);
        };
    } else {
        auto stored = readStoredFiber(candidate.fiberId, true);
        if (!stored) {
            _linkCandidate.reset();
            showError(tr("The link candidate's fiber no longer exists."),
                      session.suppressErrorDialogs);
            return;
        }
        // The parent's working copy: it is published together with the new
        // fiber, so the ref only needs to exist on this copy.
        const auto parentFiber = std::make_shared<StoredFiber>(std::move(*stored));
        const auto parentIndex = matchingStoredControlPointIndex(
            parentFiber->controlPoints,
            candidate.storedControlPointIndexHint,
            candidate.position);
        if (!parentIndex) {
            _linkCandidate.reset();
            showError(tr("The link candidate control point no longer exists."),
                      session.suppressErrorDialogs);
            return;
        }
        if (controlPointHasBranchLink(parentFiber->branches, static_cast<size_t>(*parentIndex))) {
            showError(tr("The link candidate is already linked; unlink it first."),
                      session.suppressErrorDialogs);
            return;
        }
        parent.fiberId = parentFiber->id;
        parent.controlPointIndex = *parentIndex;
        parent.point = parentFiber->controlPoints[static_cast<size_t>(*parentIndex)];
        parent.linePoints = parentFiber->linePoints;
        parent.addRef = [parentFiber](const FiberBranchRef& ref) {
            parentFiber->branches.push_back(ref);
        };
        parent.rollback = [parentFiber](const FiberBranchRef& ref) {
            parentFiber->branches.erase(
                std::remove_if(parentFiber->branches.begin(), parentFiber->branches.end(),
                               [&ref](const FiberBranchRef& branch) {
                                   return branch.branchFiberId == ref.branchFiberId &&
                                          branch.branchControlPointIndex ==
                                              ref.branchControlPointIndex;
                               }),
                parentFiber->branches.end());
        };
        parent.storedFiber = [parentFiber]() { return *parentFiber; };
    }
    if (!finitePoint(parent.point)) {
        showError(tr("Could not determine a finite position for the link candidate."),
                  session.suppressErrorDialogs);
        return;
    }

    const auto newFiberId = createLinkedSeedFiber(parent, seedPoint, linkDirection, session);
    if (!newFiberId) {
        refreshBranchLineViews(parent.fiberId);
        return;
    }
    _linkCandidate.reset();
    for (const auto& live : liveParents) {
        live.session->fiberMetricsMatchStoredFiber = true;
    }
    invalidateFiberAlignmentMetrics(parent.fiberId, true);
    refreshBranchLineViews(parent.fiberId);
    // Deferred: this runs inside the context-menu callback of the current
    // dialog, and opening finalizes, saves and closes that dialog. Value
    // capture only; the controller is the context object. A package switch
    // that lands in between must not open a fiber of the new package.
    QTimer::singleShot(0, this,
                       [this, fiberId = *newFiberId, packageGeneration = _packageGeneration]() {
                           if (_packageGeneration != packageGeneration) {
                               return;
                           }
                           // Just created to be traced: open it for editing.
                           openFiberAtControlPoint(fiberId, 0);
                           enableFiberEditing(fiberId);
                       });
}

void LineAnnotationController::handleGeneratedControlPointLinkCandidate(
    const std::string& surfaceName,
    size_t controlPointIndex,
    cv::Vec3f volumePoint,
    bool adjacent)
{
    (void)volumePoint;
    auto* pane = paneForSurface(surfaceName);
    if (!pane || !pane->session) {
        return;
    }
    auto& session = *pane->session;
    if (session.fiberDeleted) {
        // The fiber was deleted underneath this session; a structural edit
        // would be persisted as a new file under the deleted name.
        showError(tr("This fiber was deleted; it can no longer be edited."),
                  session.suppressErrorDialogs);
        return;
    }
    if (controlPointIndex >= session.controlPoints.size()) {
        return;
    }
    if (controlPointHasBranchLink(session.branches, controlPointIndex)) {
        showError(tr("This control point is already linked; unlink it first."));
        return;
    }
    const cv::Vec3d candidatePosition = session.controlPoints[controlPointIndex].volumePoint;
    if (!finitePoint(candidatePosition)) {
        showError(tr("Could not determine a finite position for the link candidate."));
        return;
    }
    ensureSessionFiberIdentity(session);
    if (session.fiberId == 0) {
        session.fiberId = nextFiberId();
    }

    LinkCandidate candidate;
    candidate.fiberId = session.fiberId;
    candidate.fiberFileName = session.fiberFileName;
    candidate.position = candidatePosition;
    candidate.adjacent = adjacent;
    const auto storedIndexMap = storedIndexMapForSessionControls(session.controlPoints);
    if (controlPointIndex < storedIndexMap.size()) {
        candidate.storedControlPointIndexHint = storedIndexMap[controlPointIndex];
    }
    // The newest designation of a point wins: a split candidate on this
    // same point would otherwise keep drawing and the point would look stuck.
    _linkCandidate = candidate;

    if (pane->dialog) {
        pane->dialog->setGeneratedBranchOverlayData(
            controlMarkersForSession(session),
            generatedBranchLinePointsForSession(session),
            generatedBranchLinkMarkers(session.branches),
            false,
            generatedSpanAlignmentMetricsForSession(session));
    }
}

void LineAnnotationController::handleGeneratedOpenNearbyAnnotation(uint64_t fiberId,
                                                                   cv::Vec3f volumePoint)
{
    if (fiberId == 0) {
        return;
    }
    const auto fiber = readStoredFiber(fiberId, true);
    if (!fiber) {
        showError(tr("Could not find fiber %1 for the nearby annotation.")
                      .arg(static_cast<qulonglong>(fiberId)));
        return;
    }
    if (fiber->linePoints.empty() || !finitePoint(toVec3d(volumePoint))) {
        openFiber(fiberId);
        return;
    }
    const size_t linePointIndex =
        vc3d::fiber_line::nearestLinePointIndex(fiber->linePoints, toVec3d(volumePoint));
    openFiberAtLinePointIndex(fiberId, static_cast<int>(linePointIndex));
}

void LineAnnotationController::handleGeneratedControlPointLinkWithCandidate(
    const std::string& surfaceName,
    size_t controlPointIndex,
    cv::Vec3f volumePoint)
{
    (void)volumePoint;
    auto* pane = paneForSurface(surfaceName);
    if (!pane || !pane->session) {
        return;
    }
    // Owned for the duration: the autosave flush below yields, and the pane
    // is re-resolved by name afterwards.
    const std::shared_ptr<LineAnnotationSession> owned = pane->session;
    auto& session = *owned;
    if (session.fiberDeleted) {
        // The fiber was deleted underneath this session; a structural edit
        // would be persisted as a new file under the deleted name.
        showError(tr("This fiber was deleted; it can no longer be edited."),
                  session.suppressErrorDialogs);
        return;
    }
    if (session.taskState == LineAnnotationSession::TaskState::Running) {
        showError(tr("Line optimization is already running."));
        return;
    }
    // Cross-fiber operation: make sure no participating fiber's newest
    // geometry is still session-only behind a debounced autosave.
    flushAllPendingSessionAutoSaves();
    pane = paneForSurface(surfaceName);
    if (!pane || pane->session != owned) {
        return;
    }
    if (controlPointIndex >= session.controlPoints.size()) {
        return;
    }
    if (controlPointHasBranchLink(session.branches, controlPointIndex)) {
        showError(tr("This control point is already linked; unlink it first."));
        return;
    }
    if (!_linkCandidate || _linkCandidate->fiberId == 0) {
        showError(tr("No link candidate is designated."));
        return;
    }

    ensureSessionFiberIdentity(session);
    if (session.fiberId == 0) {
        session.fiberId = nextFiberId();
    }
    if (session.fiberId == _linkCandidate->fiberId) {
        showError(tr("The link candidate is on this fiber; designate a candidate on a "
                     "different fiber."));
        return;
    }

    const LinkCandidate candidate = *_linkCandidate;
    const auto farFiber = readStoredFiber(candidate.fiberId);
    if (!farFiber) {
        _linkCandidate.reset();
        showError(tr("The link candidate's fiber no longer exists."));
        return;
    }
    const auto farControlIndex = matchingStoredControlPointIndex(
        farFiber->controlPoints,
        candidate.storedControlPointIndexHint,
        candidate.position);
    if (!farControlIndex) {
        _linkCandidate.reset();
        showError(tr("The link candidate control point no longer exists."));
        return;
    }
    if (controlPointHasBranchLink(farFiber->branches,
                                  static_cast<size_t>(*farControlIndex))) {
        showError(tr("The link candidate is already linked; unlink it first."));
        return;
    }
    if (const auto error = linkSessionControlToStoredControl(
            surfaceName, owned, controlPointIndex, farFiber->id, *farControlIndex,
            candidate.adjacent, /*autoLink=*/false)) {
        showError(*error);
        return;
    }
    _linkCandidate.reset();
}

std::optional<QString> LineAnnotationController::linkSessionControlToStoredControl(
    const std::string& surfaceName,
    const std::shared_ptr<LineAnnotationSession>& owned,
    size_t controlPointIndex,
    uint64_t farFiberId,
    int farControlIndex,
    bool adjacent,
    bool autoLink)
{
    // A background save in flight may be storing this fiber: what is read
    // and changed here must start from that save's result.
    if (!joinPublication()) return unconfirmedSaveMessage();
    // The link of a SESSION control point to a stored fiber's control point,
    // shared by the link-candidate menu (adjacent or ordinary, human pending)
    // and the automatic link made from a fiber-intersection marker
    // (ordinary, automatic). The session-side ref carries the session index
    // (the stored index is read back from the serialized fiber); both
    // endpoints and their shared edge commit in one checked action, and on a
    // failure the session ref is removed again.
    LineAnnotationSession& session = *owned;
    auto farFiber = readStoredFiber(farFiberId, true);
    if (!farFiber) {
        return tr("The linked fiber no longer exists.");
    }
    if (controlPointIndex >= session.controlPoints.size() || farControlIndex < 0 ||
        static_cast<size_t>(farControlIndex) >= farFiber->controlPoints.size()) {
        return tr("A control point index is out of range.");
    }
    if (controlPointHasBranchLink(session.branches, controlPointIndex)) {
        return tr("This control point is already linked; unlink it first.");
    }
    if (controlPointHasBranchLink(farFiber->branches, static_cast<size_t>(farControlIndex))) {
        return tr("The other control point is already linked; unlink it first.");
    }
    const cv::Vec3d farPoint = farFiber->controlPoints[static_cast<size_t>(farControlIndex)];
    const cv::Vec3d localPoint = session.controlPoints[controlPointIndex].volumePoint;
    if (!finitePoint(localPoint) || !finitePoint(farPoint)) {
        return tr("Could not determine finite endpoints for the link.");
    }
    if (!fiberBoundToVolume(farFiber->id, _state ? _state->currentVolume() : nullptr)) {
        return tr("Bind the linked fiber to the active volume before linking.");
    }
    const cv::Vec3d fallbackDirection = normalizedOrZero(farPoint - localPoint);
    const cv::Vec3d localDirection = endpointTangentFromLinePoints(
        linePointPositions(session.optimizedLine),
        localPoint,
        fallbackDirection);
    const cv::Vec3d farDirection = endpointTangentFromLinePoints(
        farFiber->linePoints,
        farPoint,
        -fallbackDirection);
    if (!finiteDirection(localDirection) || !finiteDirection(farDirection)) {
        return tr("Could not determine finite link directions between the control points.");
    }

    // Session-indexed on this side; the stored index is read back from the
    // serialized fiber below.
    const FiberBranchRef localRef = vc3d::line_annotation::makeBranchRef(
        static_cast<int>(controlPointIndex), localPoint, localDirection,
        farFiber->id, farFiber->fileName, farControlIndex, farPoint, farDirection,
        /*pending=*/true, adjacent, autoLink);

    const auto sameLocalRef = [&localRef](const FiberBranchRef& branch) {
        return branch.branchFiberId == localRef.branchFiberId &&
               branch.controlPointIndex == localRef.controlPointIndex &&
               branch.branchControlPointIndex == localRef.branchControlPointIndex;
    };
    if (std::any_of(session.branches.begin(), session.branches.end(), sameLocalRef)) {
        return tr("These control points are already linked.");
    }
    session.branches.push_back(localRef);

    const auto refreshOverlays = [this, &surfaceName, &owned, &session]() {
        if (auto* pane = paneForSurface(surfaceName); pane && pane->session == owned && pane->dialog) {
            pane->dialog->setGeneratedBranchOverlayData(
                controlMarkersForSession(session),
                generatedBranchLinePointsForSession(session),
                generatedBranchLinkMarkers(session.branches),
                true,
                generatedSpanAlignmentMetricsForSession(session));
        }
    };
    const uint64_t localFiberId = session.fiberId;
    try {
        StoredFiber localFiber = storedFiberFromSession(session);
        const auto storedLocalBranch = std::find_if(
            localFiber.branches.begin(),
            localFiber.branches.end(),
            [farFiberId, &localPoint, &farPoint](const FiberBranchRef& branch) {
                return branch.branchFiberId == farFiberId &&
                       pointsApproximatelyEqual(branch.controlPointPosition, localPoint) &&
                       pointsApproximatelyEqual(branch.branchControlPointPosition, farPoint);
            });
        if (storedLocalBranch == localFiber.branches.end()) {
            throw std::runtime_error("link entry missing after serialization");
        }
        const FiberBranchRef reciprocal = vc3d::line_annotation::reciprocalBranchRef(
            *storedLocalBranch, localFiber.id, localFiber.fileName);
        const auto duplicateFar = std::find_if(
            farFiber->branches.begin(),
            farFiber->branches.end(),
            [&reciprocal](const FiberBranchRef& branch) {
                return branch.adjacent == reciprocal.adjacent &&
                       branch.branchFiberId == reciprocal.branchFiberId &&
                       branch.controlPointIndex == reciprocal.controlPointIndex &&
                       branch.branchControlPointIndex == reciprocal.branchControlPointIndex;
            });
        if (duplicateFar == farFiber->branches.end()) {
            farFiber->branches.push_back(reciprocal);
        }
        commitFibers({&localFiber, &*farFiber});
    } catch (const std::exception& ex) {
        std::erase_if(session.branches, sameLocalRef);
        refreshOverlays();
        return tr("Could not save linked fibers: %1").arg(QString::fromStdString(ex.what()));
    }

    session.fiberMetricsMatchStoredFiber = true;
    invalidateFiberAlignmentMetrics(localFiberId, true);
    invalidateFiberAlignmentMetrics(farFiberId, true);
    refreshOverlays();
    refreshBranchLineViews(localFiberId);
    return std::nullopt;
}

// ---------------------------------------------------------------------------
// Structural edits: merge two fibers into one, split one into two.
//
// Phase A (the menu callback) validates, captures the participants by
// identity and position, runs the one modal it needs, and schedules phase B
// on a clean stack. Phase B drains the save queue, re-resolves everything,
// plans on stored snapshots (LineAnnotationStructuralEdits.hpp), redirects
// the peers' links, canonicalizes and validates the whole batch, checks the
// graph the next load will see, and commits new objects, redirected peers and
// source retirements in one checked object-store action. Only after that commit
// is the prebuilt working state installed. A failed action leaves the database
// intact and refreshes the working views. The subsequent re-fit is a separate
// checked edit.
// ---------------------------------------------------------------------------

bool LineAnnotationController::objectStoreEditingAvailable(std::string* error) const
{
    if (_state && _state->storeFor("fiber")) return true;
    if (error) *error = "Open a project (or choose a fiber store) before editing fibers";
    return false;
}

bool LineAnnotationController::structuralEditPreflight(uint64_t packageGeneration,
                                                       uint64_t attachmentSequence,
                                                       std::string* error)
{
    // The edit is planned from what is stored: a running background save
    // and the saves queued behind it are stored (and installed) first.
    settlePublicationWork();
    if (_packageGeneration != packageGeneration) {
        Logger()->warn("Structural edit abandoned: the package changed");
        return false;
    }
    if (_publication) {
        if (error) *error = "the object store has not confirmed the previous save yet; try again in a moment";
        return false;
    }
    if (!_deferredControlEdits.empty()) {
        // The edit would be planned without it and its fiber replaced.
        if (error) *error = "a tag change is still waiting for a line to finish optimizing; try again when it has";
        return false;
    }
    if (_fiberSaveFailureCount != _fiberSaveFailureCountAtAttachment) {
        if (error) {
            *error = "a fiber save failed earlier in this session, so an open fiber may "
                     "differ from the store; reattach the object store first";
        }
        return false;
    }
    // Finalize accepted work before planning against the revision-backed views.
    flushAllPendingSessionAutoSaves();
    waitForFiberSaves();
    if (_packageGeneration != packageGeneration) {
        Logger()->warn("Structural edit abandoned: the package changed while saves drained");
        return false;
    }
    if (_attachmentSequence != attachmentSequence) {
        if (error) {
            *error = "the object store was reattached meanwhile";
        }
        return false;
    }
    if (_fiberSaveFailureCount != _fiberSaveFailureCountAtAttachment) {
        if (error) {
            *error = "a pending fiber save failed";
        }
        return false;
    }
    return true;
}

LineAnnotationController::StructuralEditOutcome
LineAnnotationController::commitStructuralEdit(StructuralEditRequest request, bool* committed)
{
    namespace la = vc3d::line_annotation;
    StructuralEditOutcome outcome;
    if (committed) {
        *committed = false;
    }
    const auto fail = [&outcome](std::string message) {
        outcome.error = std::move(message);
        return outcome;
    };
    const auto isOriginal = [&request](uint64_t id) {
        return std::any_of(request.originals.begin(), request.originals.end(),
                           [id](const StoredFiber& original) {
                               return la::sameFiberIdentity(id, original.id);
                           });
    };
    // The redirect sources point at the originals' snapshots held by this
    // request; bind them here so no caller keeps a pointer into a vector it
    // then moves.
    for (auto& source : request.sources) {
        const auto it = std::find_if(
            request.originals.begin(), request.originals.end(),
            [&source](const StoredFiber& original) {
                return la::sameFiberIdentity(source.id, original.id);
            });
        if (it == request.originals.end()) {
            return fail("internal: a redirect source is not one of the originals");
        }
        source.stored = &*it;
    }

    // 2. Peers: every stored fiber linking to an original gets a redirected
    //    copy; every open pane session of a non-participant likewise (its
    //    target index may be a session index, resolved by position).
    const auto readLinkedFibers = [this, &isOriginal](const auto& fibers, const auto& excluded) {
        std::vector<std::string> uuids;
        for (const auto& fiber : fibers)
            for (const auto& branch : fiber.branches)
                if (!isOriginal(branch.branchFiberId) && !excluded(branch.branchFiberId))
                    uuids.push_back(fiberUuidForId(branch.branchFiberId));
        return readStoredFibers(uuids, true);
    };
    std::vector<StoredFiber> peers;
    for (const auto& fiber : readLinkedFibers(request.originals, [](uint64_t) { return false; })) {
        const bool linksToOriginal = std::any_of(
            fiber.branches.begin(), fiber.branches.end(), [&](const FiberBranchRef& branch) {
                return std::any_of(request.originals.begin(), request.originals.end(),
                                   [&branch](const StoredFiber& original) {
                                       return branchReferencesFiber(branch, original.id);
                                   });
            });
        if (!linksToOriginal) {
            continue;
        }
        StoredFiber copy = fiber;
        std::string error;
        if (!la::redirectBranchRefs(copy.branches, request.sources, &error)) {
            return fail(fiberErrorName(fiber.fileName) + ": " + error);
        }
        copy.generation = std::max<uint64_t>(1, copy.generation + 1);
        peers.push_back(std::move(copy));
    }
    // Every session of a retired fiber is consumed, not only the ones the
    // caller planned from: an inspection session or a second pane of the
    // same fiber would otherwise stay saveable and recreate the file.
    std::vector<std::shared_ptr<LineAnnotationSession>> consumed;
    for (const auto& weak : request.consumedSessions) {
        if (auto session = weak.lock()) {
            consumed.push_back(std::move(session));
        }
    }
    for (const auto& pane : _panes) {
        if (pane.session && !pane.session->fiberDeleted &&
            isOriginal(pane.session->fiberId) &&
            std::find(consumed.begin(), consumed.end(), pane.session) == consumed.end()) {
            consumed.push_back(pane.session);
        }
    }
    for (const auto& session : consumed) {
        if (session->taskState == LineAnnotationSession::TaskState::Running) {
            return fail("a session of " + fiberErrorName(session->fiberFileName) +
                        " is still optimizing");
        }
    }
    // Two sessions of the same original (a dialog and an inspection pane,
    // say) may hold different unsaved versions; the plan used one of them,
    // so the other's edits would be silently discarded. Refuse unless they
    // agree on geometry, links and tags.
    for (std::size_t i = 0; i < consumed.size(); ++i) {
        for (std::size_t j = i + 1; j < consumed.size(); ++j) {
            auto& a = *consumed[i];
            auto& b = *consumed[j];
            if (!la::sameFiberIdentity(a.fiberId, b.fiberId)) {
                continue;
            }
            const StoredFiber sa = makeStoredFiberSessionSnapshot(a).fiber;
            const StoredFiber sb = makeStoredFiberSessionSnapshot(b).fiber;
            const auto sameLinks = [](std::vector<FiberBranchRef> x, std::vector<FiberBranchRef> y) {
                if (x.size() != y.size()) {
                    return false;
                }
                const auto order = [](const FiberBranchRef& l, const FiberBranchRef& r) {
                    return std::tie(l.controlPointIndex, l.branchFileName, l.branchControlPointIndex) <
                           std::tie(r.controlPointIndex, r.branchFileName, r.branchControlPointIndex);
                };
                std::sort(x.begin(), x.end(), order);
                std::sort(y.begin(), y.end(), order);
                for (std::size_t k = 0; k < x.size(); ++k) {
                    const auto& l = x[k];
                    const auto& r = y[k];
                    if (l.controlPointIndex != r.controlPointIndex ||
                        l.branchControlPointIndex != r.branchControlPointIndex ||
                        fs::path(l.branchFileName).filename() != fs::path(r.branchFileName).filename() ||
                        l.pending != r.pending || l.adjacent != r.adjacent ||
                        l.autoLink != r.autoLink ||
                        !pointsApproximatelyEqual(l.controlPointPosition, r.controlPointPosition) ||
                        !pointsApproximatelyEqual(l.branchControlPointPosition,
                                                  r.branchControlPointPosition)) {
                        return false;
                    }
                }
                return true;
            };
            const bool same = sa.linePoints == sb.linePoints && sa.tags == sb.tags &&
                la::storedControlPointPositions(sa.controlPoints) ==
                    la::storedControlPointPositions(sb.controlPoints) &&
                sameLinks(sa.branches, sb.branches);
            if (!same) {
                return fail("two windows hold different unsaved versions of " +
                            fiberErrorName(a.fiberFileName) + "; close one of them first");
            }
        }
    }
    // A running peer session could later publish or roll back branches that
    // still name an original; refuse it now. Stored peers are matched to
    // their sessions by identity, whether or not the session's live branches
    // currently hold the link.
    for (const auto& pane : _panes) {
        if (!pane.session || pane.session->fiberDeleted ||
            pane.session->taskState != LineAnnotationSession::TaskState::Running) {
            continue;
        }
        const bool isPeer = std::any_of(
            peers.begin(), peers.end(), [&pane](const StoredFiber& peer) {
                return la::sameFiberIdentity(pane.session->fiberId, peer.id);
            }) ||
            std::any_of(pane.session->branches.begin(), pane.session->branches.end(),
                        [&](const FiberBranchRef& branch) {
                            return std::any_of(request.originals.begin(), request.originals.end(),
                                               [&branch](const StoredFiber& original) {
                                                   return branchReferencesFiber(branch, original.id);
                                               });
                        });
        if (isPeer) {
            return fail("the linked fiber " + fiberErrorName(pane.session->fiberFileName) +
                        " is still optimizing; try again when it finishes");
        }
    }
    struct LiveRedirect {
        std::shared_ptr<LineAnnotationSession> session;
        std::vector<FiberBranchRef> branches;
        // Armed rollbacks hold branch vectors too; a later failing solve
        // would reinstate them, so they are redirected alongside.
        std::optional<std::vector<FiberBranchRef>> branchesBeforeModeChange;
        std::optional<std::vector<FiberBranchRef>> collapseRollbackBranches;
    };
    std::vector<LiveRedirect> live;
    const auto linksToAnyOriginal = [&](const std::vector<FiberBranchRef>& branches) {
        return std::any_of(branches.begin(), branches.end(), [&](const FiberBranchRef& branch) {
            return std::any_of(request.originals.begin(), request.originals.end(),
                               [&branch](const StoredFiber& original) {
                                   return branchReferencesFiber(branch, original.id);
                               });
        });
    };
    for (const auto& pane : _panes) {
        if (!pane.session ||
            std::find(consumed.begin(), consumed.end(), pane.session) != consumed.end()) {
            continue;
        }
        auto& session = *pane.session;
        const bool touched = linksToAnyOriginal(session.branches) ||
            (session.branchesBeforeModeChange &&
             linksToAnyOriginal(*session.branchesBeforeModeChange)) ||
            (session.controlPointCollapseRollback &&
             linksToAnyOriginal(session.controlPointCollapseRollback->branches));
        if (!touched) {
            continue;
        }
        LiveRedirect redirect;
        redirect.session = pane.session;
        redirect.branches = session.branches;
        std::string error;
        if (!la::redirectBranchRefs(redirect.branches, request.sources, &error)) {
            return fail("the open session of " + fiberErrorName(session.fiberFileName) + ": " +
                        error);
        }
        if (session.branchesBeforeModeChange) {
            redirect.branchesBeforeModeChange = *session.branchesBeforeModeChange;
            if (!la::redirectBranchRefs(*redirect.branchesBeforeModeChange, request.sources,
                                        &error)) {
                return fail("the open session of " + fiberErrorName(session.fiberFileName) +
                            ": " + error);
            }
        }
        if (session.controlPointCollapseRollback) {
            redirect.collapseRollbackBranches = session.controlPointCollapseRollback->branches;
            if (!la::redirectBranchRefs(*redirect.collapseRollbackBranches, request.sources,
                                        &error)) {
                return fail("the open session of " + fiberErrorName(session.fiberFileName) +
                            ": " + error);
            }
        }
        live.push_back(std::move(redirect));
    }

    // 3. One batch: the new fibers and every redirected peer. Canonicalizing
    //    them together recomputes every link direction from the FINAL lines
    //    on both sides (the incident: directions copied onto a reversed
    //    line), and the validator checks reciprocity with the loader's own
    //    predicate.
    std::vector<FiberSaveSnapshot> batch;
    batch.reserve(request.newFibers.size() + peers.size());
    for (const auto& fiber : request.newFibers) {
        batch.push_back(makeFiberSaveSnapshot(fiber));
    }
    for (const auto& peer : peers) {
        batch.push_back(makeFiberSaveSnapshot(peer));
    }
    try {
        vc3d::line_annotation::canonicalizeFiberSaveSnapshots(batch);
        vc3d::line_annotation::validateFiberSaveSnapshots(batch);
    } catch (const std::exception& ex) {
        return fail(std::string{"the result would not load back: "} + ex.what());
    }

    // 4. The store after the edit, around the batch: the batch and every
    //    untouched fiber it links to, the originals gone. Any issue touching
    //    the batch or a retired original aborts; defects between untouched
    //    fibers are left alone.
    std::unordered_set<uint64_t> batchKeys, retiredKeys;
    for (const auto& snapshot : batch) batchKeys.insert(snapshot.fiber.id);
    for (const auto& original : request.originals) retiredKeys.insert(original.id);
    std::vector<StoredFiber> graph;
    for (const auto& snapshot : batch) {
        graph.push_back(snapshot.fiber);
    }
    for (auto& fiber : readLinkedFibers(graph, [&batchKeys](uint64_t id) { return batchKeys.count(id) != 0; })) {
        graph.push_back(std::move(fiber));
    }
    const auto check = la::checkStructuralEditGraph(
        graph, batchKeys, retiredKeys,
        [&](const std::vector<StoredFiber>& current) {
            return la::collectFiberBranchIssues(current, isReciprocalBranchRef);
        });
    for (const auto& issue : check.unrelated) {
        Logger()->warn("Structural edit: pre-existing link issue left alone: {}: {}",
                       fiberErrorName(graph[issue.fiberIndex].fileName), issue.reason);
    }
    if (!check.blocking.empty()) {
        std::string reasons = "the result would not load back:";
        std::size_t shown = 0;
        for (const auto& issue : check.blocking) {
            if (shown++ == 4) {
                reasons += " ...";
                break;
            }
            reasons += "\n" + fiberErrorName(graph[issue.fiberIndex].fileName) + ": " +
                       issue.reason;
        }
        return fail(reasons);
    }

    // 5. Prebuild the notifications: nothing below the commit allocates.
    std::vector<std::string> retiredUuids;
    std::vector<uint64_t> retiredIds;
    for (const auto& original : request.originals) {
        retiredUuids.push_back(original.uuid);
        retiredIds.push_back(original.id);
    }
    const bool candidateOnOriginal =
        _linkCandidate && std::any_of(request.originals.begin(), request.originals.end(),
                                      [this](const StoredFiber& original) {
                                          return original.id == _linkCandidate->fiberId;
                                      });

    // Geometry, topology, summaries and retirement publish in one checked action.
    try {
        commitFiberStoreAction(batch, request.originals);
    } catch (const std::exception& error) {
        return fail(error.what());
    }

    // 7. Install: swaps and flag writes only.
    if (committed) {
        *committed = true;
    }
    for (auto& redirect : live) {
        redirect.session->branches.swap(redirect.branches);
        if (redirect.branchesBeforeModeChange && redirect.session->branchesBeforeModeChange) {
            redirect.session->branchesBeforeModeChange->swap(*redirect.branchesBeforeModeChange);
        }
        if (redirect.collapseRollbackBranches && redirect.session->controlPointCollapseRollback) {
            redirect.session->controlPointCollapseRollback->branches.swap(
                *redirect.collapseRollbackBranches);
        }
    }
    for (const auto& session : consumed) {
        session->fiberDeleted = true;
        session->suppressFiberSave = true;
        session->autoSaveScheduled = false;
        if (session->runningSolveCancel) {
            session->runningSolveCancel->store(true);
        }
        session->solveQueue.shutdown();
    }
    ++_fiberDataGeneration;
    if (candidateOnOriginal) {
        _linkCandidate.reset();
    }
    outcome.ok = true;

    // 8. Notify. Memory is consistent from here on; a throw below leaves the
    //    edit committed and only the views stale, which the caller reports
    //    as such (never as "nothing was changed").
    try {
        for (std::size_t i = 0; i < request.newFibers.size(); ++i) {
            outcome.writtenFileNames.push_back(batch[i].fiber.fileName);
        }
        applyCommittedFibers(batch);
        for (const auto& uuid : retiredUuids) emit fiberRetired(QString::fromStdString(uuid));
        for (const uint64_t id : retiredIds) {
            invalidateFiberAlignmentMetrics(id, false);
        }
        for (std::size_t i = 0; i < request.newFibers.size(); ++i) {
            invalidateFiberAlignmentMetrics(batch[i].fiber.id, true);
        }
        refreshBranchLineViews();

        // 9. The originals' panes close without a finalize or a close-save
        //    (a deleted session cannot save); when they actually go away is
        //    irrelevant to the committed state.
        for (const auto& pane : _panes) {
            if (pane.session && pane.dialog &&
                std::find(consumed.begin(), consumed.end(), pane.session) != consumed.end()) {
                closeLineAnnotationDialogAfterFinalization(pane.dialog);
            }
        }
    } catch (const std::exception& ex) {
        // Best effort: the diagnostics allocate; if that fails too the
        // caller still sees `committed` and reports a stale-view warning.
        try {
            Logger()->warn("Structural edit committed, but refreshing the views failed: {}",
                           ex.what());
            outcome.warning = ex.what();
        } catch (...) {
        }
    }
    return outcome;
}

void LineAnnotationController::handleGeneratedControlPointMergeWithCandidate(
    const std::string& surfaceName,
    size_t controlPointIndex,
    cv::Vec3f volumePoint)
{
    (void)volumePoint;
    auto* pane = paneForSurface(surfaceName);
    if (!pane || !pane->session) {
        return;
    }
    auto& session = *pane->session;
    if (session.fiberDeleted) {
        showError(tr("This fiber was deleted; it can no longer be edited."),
                  session.suppressErrorDialogs);
        return;
    }
    if (session.taskState == LineAnnotationSession::TaskState::Running) {
        showError(tr("Line optimization is already running."));
        return;
    }
    if (controlPointIndex >= session.controlPoints.size()) {
        return;
    }
    if (!_linkCandidate || _linkCandidate->fiberId == 0) {
        showError(tr("No link candidate is designated."));
        return;
    }
    ensureSessionFiberIdentity(session);
    if (session.fiberId == 0) {
        session.fiberId = nextFiberId();
    }
    if (session.fiberId == _linkCandidate->fiberId) {
        showError(tr("The merge candidate is on this fiber; designate a candidate on a "
                     "different fiber."));
        return;
    }
    const bool suppressErrors = session.suppressErrorDialogs;
    if (_structuralEditInProgress) {
        showError(tr("Another merge, split or link is still in progress."), suppressErrors);
        return;
    }
    _structuralEditInProgress = true;
    auto release = qScopeGuard([this]() { _structuralEditInProgress = false; });
    try {
        const LinkCandidate candidate = *_linkCandidate;
        for (const auto& otherPane : _panes) {
            if (otherPane.session && otherPane.session->fiberId == candidate.fiberId &&
                otherPane.session->taskState == LineAnnotationSession::TaskState::Running) {
                showError(tr("The merge candidate's fiber is still optimizing; "
                             "try again when it finishes."),
                          suppressErrors);
                return;
            }
        }
        const auto candidateFiber = readStoredFiber(candidate.fiberId);
        if (!candidateFiber) {
            _linkCandidate.reset();
            showError(tr("The merge candidate's fiber no longer exists."), suppressErrors);
            return;
        }
        std::string reason;
        if (!objectStoreEditingAvailable(&reason)) {
            showError(tr("Cannot merge: %1").arg(QString::fromStdString(reason)), suppressErrors);
            return;
        }

        StructuralEditCapture capture;
        capture.packageGeneration = _packageGeneration;
        capture.attachmentSequence = _attachmentSequence;
        capture.session = pane->session;
        capture.surfaceName = surfaceName;
        capture.sessionFiberId = session.fiberId;
        capture.sessionFileName = session.fiberFileName;
        capture.firstPoint = session.controlPoints[controlPointIndex].volumePoint;
        {
            const auto storedIndexMap = storedIndexMapForSessionControls(session.controlPoints);
            capture.firstHint =
                controlPointIndex < storedIndexMap.size() ? storedIndexMap[controlPointIndex] : -1;
        }
        capture.farId = candidateFiber->id;
        capture.farFileName = candidateFiber->fileName;
        capture.farPoint = candidate.position;
        capture.farHint = candidate.storedControlPointIndexHint;
        capture.suppressErrors = suppressErrors;
        const auto candidateMode = candidateFiber->optimizationMode;

        // The only modal of phase A. Nothing captured above is read from
        // live state again: a package switch or a pane close during the
        // prompt is caught by phase B's re-resolution.
        const auto pickedMode =
            pickMergeOptimizationMode(session, session.fiberOptimizationMode, candidateMode);
        if (!pickedMode || _packageGeneration != capture.packageGeneration) {
            return;
        }
        capture.mode = *pickedMode;
        QTimer::singleShot(0, this, [this, capture = std::move(capture)]() mutable {
            commitFiberMerge(std::move(capture));
        });
        release.dismiss();
    } catch (const std::exception& ex) {
        Logger()->warn("Merge aborted: {}", ex.what());
        showError(tr("The merge could not be started: %1").arg(QString::fromUtf8(ex.what())),
                  suppressErrors);
    }
}

void LineAnnotationController::commitFiberMerge(StructuralEditCapture capture)
{
    namespace la = vc3d::line_annotation;
    auto release = qScopeGuard([this]() { _structuralEditInProgress = false; });
    const auto abort = [this, &capture](const QString& reason) {
        Logger()->warn("Merge aborted: {}", reason.toStdString());
        showError(tr("The merge could not be completed: %1\nNothing was changed.").arg(reason),
                  capture.suppressErrors);
    };
    bool committed = false;
    try {
        std::string reason;
        if (!structuralEditPreflight(capture.packageGeneration, capture.attachmentSequence, &reason)) {
            if (!reason.empty()) {
                abort(QString::fromStdString(reason));
            }
            return;
        }
        const auto clickedSession = capture.session.lock();
        if (!clickedSession || clickedSession->fiberDeleted ||
            clickedSession->fiberId != capture.sessionFiberId ||
            clickedSession->fiberFileName != capture.sessionFileName) {
            abort(tr("the fiber's annotation session changed meanwhile"));
            return;
        }
        if (clickedSession->taskState == LineAnnotationSession::TaskState::Running) {
            abort(tr("line optimization is running on the fiber"));
            return;
        }
        std::shared_ptr<LineAnnotationSession> farSession;
        for (const auto& pane : _panes) {
            if (pane.session && !pane.session->fiberDeleted &&
                pane.session->fiberId == capture.farId &&
                pane.session->fiberFileName == capture.farFileName) {
                if (pane.session->taskState == LineAnnotationSession::TaskState::Running) {
                    abort(tr("the merge candidate's fiber is still optimizing"));
                    return;
                }
                farSession = pane.session;
                break;
            }
        }
        // Planning snapshots: a session's current state where one is open
        // (its unsaved edits included), the stored record otherwise.
        const StoredFiber clicked = makeStoredFiberSessionSnapshot(*clickedSession).fiber;
        StoredFiber farFiber;
        if (farSession) {
            farFiber = makeStoredFiberSessionSnapshot(*farSession).fiber;
        } else {
            auto stored = readStoredFiber(capture.farId, true);
            if (!stored || stored->fileName != capture.farFileName) {
                abort(tr("the merge candidate's fiber no longer exists"));
                return;
            }
            farFiber = std::move(*stored);
        }
        const auto clickedIndex = matchingStoredControlPointIndex(
            clicked.controlPoints, capture.firstHint, capture.firstPoint);
        if (!clickedIndex) {
            abort(tr("the clicked control point could not be resolved"));
            return;
        }
        const auto candidateIndex =
            matchingStoredControlPointIndex(farFiber.controlPoints, capture.farHint, capture.farPoint);
        if (!candidateIndex) {
            abort(tr("the merge candidate control point no longer exists"));
            return;
        }
        if (!objectStoreEditingAvailable(&reason)) {
            abort(QString::fromStdString(reason));
            return;
        }
        la::NewFiberIdentity identity;
        identity.username = currentFiberUsername();
        identity.startedAt = currentFiberDateTimeString();
        identity.sequence = nextFiberSequenceForUsername(identity.username);
        identity.fileName =
            la::fiberFileName(identity.username, identity.startedAt, identity.sequence);
        identity.id = std::max(nextFiberId(), std::max(clicked.id, farFiber.id) + 1);

        auto plan = std::make_shared<la::MergePlan>();
        {
            auto planned = la::planFiberMerge(clicked, *clickedIndex, farFiber, *candidateIndex,
                                              capture.mode, identity, &reason);
            if (!planned) {
                abort(QString::fromStdString(reason));
                return;
            }
            *plan = std::move(*planned);
        }
        const uint64_t mergedId = plan->merged.id;
        const std::string mergedFileName = plan->merged.fileName;
        const auto joinControlIndex = static_cast<int>(plan->joinControlIndex);

        StructuralEditRequest request;
        request.verb = "merge";
        request.newFibers.push_back(plan->merged);
        request.originals = {clicked, farFiber};
        request.sources.push_back({clicked.id, clicked.fileName, nullptr,
                                   [plan, mergedId, mergedFileName](int index) {
                                       return la::RedirectTarget{mergedId, mergedFileName,
                                                                 plan->clickedRemap(index)};
                                   }});
        request.sources.push_back({farFiber.id, farFiber.fileName, nullptr,
                                   [plan, mergedId, mergedFileName](int index) {
                                       return la::RedirectTarget{mergedId, mergedFileName,
                                                                 plan->farRemap(index)};
                                   }});
        request.consumedSessions.push_back(clickedSession);
        if (farSession) {
            request.consumedSessions.push_back(farSession);
        }
        const auto outcome = commitStructuralEdit(std::move(request), &committed);
        if (!outcome.ok) {
            abort(QString::fromStdString(outcome.error));
            return;
        }
        if (!outcome.warning.empty()) {
            showError(tr("The merge was saved, but refreshing the views failed: %1\n"
                         "Reload the project to see the result.")
                          .arg(QString::fromStdString(outcome.warning)),
                      capture.suppressErrors);
        }
        Logger()->info("Merged {} and {} into {}", clicked.fileName, farFiber.fileName, mergedFileName);

        // The re-fit yields (dataset picker, save drain): release the guard
        // first. Its outcome does not change the committed graph.
        _structuralEditInProgress = false;
        release.dismiss();
        reoptimizeMergedFibers({mergedId});
        if (_packageGeneration != capture.packageGeneration) {
            return;
        }
        // The user's own merge: continue editing at the join.
        openFiberAtControlPoint(mergedId, joinControlIndex);
        enableFiberEditing(mergedId);
    } catch (const std::exception& ex) {
        if (committed) {
            Logger()->warn("Merge committed, but a later step failed: {}", ex.what());
            showError(tr("The merge was saved, but refreshing the views failed: %1\n"
                         "Reload the project to see the result.")
                          .arg(QString::fromUtf8(ex.what())),
                      capture.suppressErrors);
        } else {
            abort(QString::fromUtf8(ex.what()));
        }
    }
}

void LineAnnotationController::handleGeneratedSpanSplit(
    const std::string& surfaceName,
    size_t firstControlPointIndex,
    size_t secondControlPointIndex,
    bool linkHalves)
{
    auto* pane = paneForSurface(surfaceName);
    if (!pane || !pane->session) {
        return;
    }
    auto& session = *pane->session;
    if (session.fiberDeleted) {
        showError(tr("This fiber was deleted; it can no longer be edited."),
                  session.suppressErrorDialogs);
        return;
    }
    if (session.taskState == LineAnnotationSession::TaskState::Running) {
        showError(tr("Line optimization is already running."));
        return;
    }
    if (firstControlPointIndex >= session.controlPoints.size() ||
        secondControlPointIndex >= session.controlPoints.size() ||
        firstControlPointIndex == secondControlPointIndex) {
        return;
    }
    if (!spanControlsStillAdjacent(session, firstControlPointIndex, secondControlPointIndex)) {
        showError(tr("The span changed while the menu was open; open it again."),
                  session.suppressErrorDialogs);
        return;
    }
    ensureSessionFiberIdentity(session);
    if (session.fiberId == 0) {
        session.fiberId = nextFiberId();
    }
    const bool suppressErrors = session.suppressErrorDialogs;
    if (_structuralEditInProgress) {
        showError(tr("Another merge, split or link is still in progress."), suppressErrors);
        return;
    }
    std::string reason;
    if (!objectStoreEditingAvailable(&reason)) {
        showError(tr("Cannot split: %1").arg(QString::fromStdString(reason)), suppressErrors);
        return;
    }
    _structuralEditInProgress = true;
    auto release = qScopeGuard([this]() { _structuralEditInProgress = false; });
    try {
    StructuralEditCapture capture;
    capture.packageGeneration = _packageGeneration;
    capture.attachmentSequence = _attachmentSequence;
    capture.session = pane->session;
    capture.surfaceName = surfaceName;
    capture.sessionFiberId = session.fiberId;
    capture.sessionFileName = session.fiberFileName;
    capture.firstPoint = session.controlPoints[firstControlPointIndex].volumePoint;
    capture.secondPoint = session.controlPoints[secondControlPointIndex].volumePoint;
    {
        const auto storedIndexMap = storedIndexMapForSessionControls(session.controlPoints);
        capture.firstHint = firstControlPointIndex < storedIndexMap.size()
            ? storedIndexMap[firstControlPointIndex]
            : -1;
        capture.secondHint = secondControlPointIndex < storedIndexMap.size()
            ? storedIndexMap[secondControlPointIndex]
            : -1;
    }
    capture.linkHalves = linkHalves;
    capture.suppressErrors = suppressErrors;
    QTimer::singleShot(0, this, [this, capture = std::move(capture)]() mutable {
        commitFiberSplit(std::move(capture));
    });
    release.dismiss();
    } catch (const std::exception& ex) {
        Logger()->warn("Split aborted: {}", ex.what());
        showError(tr("The split could not be started: %1").arg(QString::fromUtf8(ex.what())),
                  suppressErrors);
    }
}

void LineAnnotationController::commitFiberSplit(StructuralEditCapture capture)
{
    namespace la = vc3d::line_annotation;
    auto release = qScopeGuard([this]() { _structuralEditInProgress = false; });
    const auto abort = [this, &capture](const QString& reason) {
        Logger()->warn("Split aborted: {}", reason.toStdString());
        showError(tr("The split could not be completed: %1\nNothing was changed.").arg(reason),
                  capture.suppressErrors);
    };
    bool committed = false;
    try {
        std::string reason;
        if (!structuralEditPreflight(capture.packageGeneration, capture.attachmentSequence, &reason)) {
            if (!reason.empty()) {
                abort(QString::fromStdString(reason));
            }
            return;
        }
        const auto parentSession = capture.session.lock();
        if (!parentSession || parentSession->fiberDeleted ||
            parentSession->fiberId != capture.sessionFiberId ||
            parentSession->fiberFileName != capture.sessionFileName) {
            abort(tr("the fiber's annotation session changed meanwhile"));
            return;
        }
        if (parentSession->taskState == LineAnnotationSession::TaskState::Running) {
            abort(tr("line optimization is running on the fiber"));
            return;
        }
        const StoredFiber parent = makeStoredFiberSessionSnapshot(*parentSession).fiber;
        const auto firstIndex = matchingStoredControlPointIndex(
            parent.controlPoints, capture.firstHint, capture.firstPoint);
        const auto secondIndex = matchingStoredControlPointIndex(
            parent.controlPoints, capture.secondHint, capture.secondPoint);
        if (!firstIndex || !secondIndex) {
            abort(tr("the span's control points could not be resolved"));
            return;
        }
        if (std::abs(*firstIndex - *secondIndex) != 1) {
            abort(tr("the span's control points are not adjacent on the stored line"));
            return;
        }
        const auto splitAfter = static_cast<std::size_t>(std::min(*firstIndex, *secondIndex));
        if (!objectStoreEditingAvailable(&reason)) {
            abort(QString::fromStdString(reason));
            return;
        }

        const std::string username = currentFiberUsername();
        const std::string startedAt = currentFiberDateTimeString();
        const uint64_t prefixSequence = nextFiberSequenceForUsername(username);
        la::NewFiberIdentity prefixIdentity;
        prefixIdentity.username = username;
        prefixIdentity.startedAt = startedAt;
        prefixIdentity.sequence = prefixSequence;
        prefixIdentity.fileName = la::fiberFileName(username, startedAt, prefixSequence);
        prefixIdentity.id = std::max(nextFiberId(), parent.id + 1);
        la::NewFiberIdentity suffixIdentity = prefixIdentity;
        suffixIdentity.sequence = prefixSequence + 1;
        suffixIdentity.fileName = la::fiberFileName(username, startedAt, suffixIdentity.sequence);
        // Allocated, not derived: the registry never hands an allocated id
        // out again, a computed one it does not know about.
        suffixIdentity.id = std::max(nextFiberId(), prefixIdentity.id + 1);

        auto plan = std::make_shared<la::SplitPlanResult>();
        {
            auto planned = la::planFiberSplit(parent, splitAfter, prefixIdentity, suffixIdentity,
                                              capture.linkHalves, &reason);
            if (!planned) {
                abort(QString::fromStdString(reason));
                return;
            }
            *plan = std::move(*planned);
        }
        const std::string prefixFileName = plan->prefix.fileName;
        const std::string suffixFileName = plan->suffix.fileName;

        StructuralEditRequest request;
        request.verb = "split";
        request.newFibers = {plan->prefix, plan->suffix};
        request.originals = {parent};
        request.sources.push_back(
            {parent.id, parent.fileName, nullptr,
             [plan](int index) -> std::optional<la::RedirectTarget> {
                 const auto remapped = la::remappedSplitControlPointIndex(plan->plan, index);
                 if (!remapped) {
                     return std::nullopt;
                 }
                 const StoredFiber& half = remapped->first ? plan->suffix : plan->prefix;
                 return la::RedirectTarget{half.id, half.fileName, remapped->second};
             }});
        request.consumedSessions.push_back(parentSession);
        const auto outcome = commitStructuralEdit(std::move(request), &committed);
        if (!outcome.ok) {
            abort(QString::fromStdString(outcome.error));
            return;
        }
        if (!outcome.warning.empty()) {
            showError(tr("The split was saved, but refreshing the views failed: %1\n"
                         "Reload the project to see the result.")
                          .arg(QString::fromStdString(outcome.warning)),
                      capture.suppressErrors);
        }
        Logger()->info("Split {} into {} and {}", parent.fileName, prefixFileName, suffixFileName);

        // Neither half is reopened: the workspace closes with the original.
        // Re-fit both halves so their lines regrow extrapolation tails past
        // the split CPs; the guard is released first because the re-fit yields.
        _structuralEditInProgress = false;
        release.dismiss();
        reoptimizeMergedFibers({plan->prefix.id, plan->suffix.id});
    } catch (const std::exception& ex) {
        if (committed) {
            Logger()->warn("Split committed, but a later step failed: {}", ex.what());
            showError(tr("The split was saved, but refreshing the views failed: %1\n"
                         "Reload the project to see the result.")
                          .arg(QString::fromUtf8(ex.what())),
                      capture.suppressErrors);
        } else {
            abort(QString::fromUtf8(ex.what()));
        }
    }
}

void LineAnnotationController::handleGeneratedControlPointUnlink(
    const std::string& surfaceName,
    size_t controlPointIndex,
    uint64_t branchFiberId,
    int branchControlPointIndex)
{
    auto* pane = paneForSurface(surfaceName);
    if (!pane || !pane->session) {
        return;
    }
    auto& session = *pane->session;
    if (session.fiberDeleted) {
        // The fiber was deleted underneath this session; a structural edit
        // would be persisted as a new file under the deleted name.
        showError(tr("This fiber was deleted; it can no longer be edited."),
                  session.suppressErrorDialogs);
        return;
    }
    if (session.taskState == LineAnnotationSession::TaskState::Running) {
        showError(tr("Line optimization is already running."));
        return;
    }
    // Cross-fiber operation: make sure no participating fiber's newest
    // geometry is still session-only behind a debounced autosave.
    flushAllPendingSessionAutoSaves();
    if (controlPointIndex >= session.controlPoints.size() || branchFiberId == 0) {
        return;
    }

    const std::vector<FiberBranchRef> previousBranches = session.branches;
    session.branches.erase(
        std::remove_if(session.branches.begin(),
                       session.branches.end(),
                       [&](const FiberBranchRef& branch) {
                           return branch.controlPointIndex ==
                                      static_cast<int>(controlPointIndex) &&
                                  branch.branchFiberId == branchFiberId &&
                                  (branchControlPointIndex < 0 ||
                                   branch.branchControlPointIndex ==
                                       branchControlPointIndex);
                       }),
        session.branches.end());
    if (session.branches.size() == previousBranches.size()) {
        showError(tr("Could not find the link to remove."));
        return;
    }

    const BranchMetadataSyncResult branchSync =
        syncLinkedBranchMetadataAfterFiberModification(session, nullptr, &previousBranches);
    scheduleBranchMetadataSaves(branchSync.affectedFiberIds, session.fiberId);

    try {
        StoredFiber localFiber = storedFiberFromSession(session);
        commitFibers({&localFiber});
        session.fiberMetricsMatchStoredFiber = true;
    } catch (const std::exception& ex) {
        showError(tr("Could not save fiber after unlinking: %1")
                      .arg(QString::fromStdString(ex.what())));
    }

    if (pane->dialog) {
        pane->dialog->setGeneratedBranchOverlayData(
            controlMarkersForSession(session),
            generatedBranchLinePointsForSession(session),
            generatedBranchLinkMarkers(session.branches),
            true,
            generatedSpanAlignmentMetricsForSession(session));
    }
    refreshBranchLineViews(session.fiberId);
    refreshBranchLineViews(branchFiberId);
}

void LineAnnotationController::handleGeneratedControlPointSetLinkPending(
    const std::string& surfaceName,
    size_t controlPointIndex,
    uint64_t branchFiberId,
    int branchControlPointIndex,
    bool pending)
{
    auto* pane = paneForSurface(surfaceName);
    if (!pane || !pane->session) {
        return;
    }
    auto& session = *pane->session;
    if (session.fiberDeleted) {
        // The fiber was deleted underneath this session; a structural edit
        // would be persisted as a new file under the deleted name.
        showError(tr("This fiber was deleted; it can no longer be edited."),
                  session.suppressErrorDialogs);
        return;
    }
    if (session.taskState == LineAnnotationSession::TaskState::Running) {
        showError(tr("Line optimization is already running."));
        return;
    }
    // Cross-fiber operation: make sure no participating fiber's newest
    // geometry is still session-only behind a debounced autosave.
    flushAllPendingSessionAutoSaves();
    if (controlPointIndex >= session.controlPoints.size() || branchFiberId == 0) {
        return;
    }

    std::vector<FiberBranchRef> updatedBranches;
    for (auto& branch : session.branches) {
        if (branch.controlPointIndex == static_cast<int>(controlPointIndex) &&
            branch.branchFiberId == branchFiberId &&
            (branchControlPointIndex < 0 ||
             branch.branchControlPointIndex == branchControlPointIndex)) {
            branch.pending = pending;
            // Approving clears the automatic mark; re-flagging an approved
            // link makes a plain (human) pending link.
            branch.autoLink = false;
            updatedBranches.push_back(branch);
        }
    }
    if (updatedBranches.empty()) {
        showError(tr("Could not find the link to update."));
        return;
    }

    // A link is one shared store edge: saving the local side publishes the
    // approval for both. Open panes of the linked fiber mirror it.
    std::vector<uint64_t> affectedFiberIds;
    auto updateReciprocals = [&session, pending](std::vector<FiberBranchRef>& targetBranches,
                                                 const FiberBranchRef& updatedBranch) {
        bool changed = false;
        for (auto& candidate : targetBranches) {
            const bool pointsToSession = vc3d::line_annotation::sameFiberIdentity(candidate.branchFiberId, session.fiberId);
            const bool sameLocalEndpoint =
                candidate.branchControlPointIndex == updatedBranch.controlPointIndex ||
                pointsApproximatelyEqual(candidate.branchControlPointPosition,
                                         updatedBranch.controlPointPosition);
            if (pointsToSession &&
                candidate.controlPointIndex == updatedBranch.branchControlPointIndex &&
                sameLocalEndpoint) {
                candidate.pending = pending;
                candidate.autoLink = false;
                changed = true;
            }
        }
        return changed;
    };
    for (const auto& updatedBranch : updatedBranches) {
        for (const auto& otherPane : _panes) {
            if (!otherPane.session ||
                !branchReferencesFiber(updatedBranch, otherPane.session->fiberId)) {
                continue;
            }
            if (updateReciprocals(otherPane.session->branches, updatedBranch)) {
                addUniqueFiberId(affectedFiberIds, otherPane.session->fiberId);
            }
        }
    }
    scheduleBranchMetadataSaves(affectedFiberIds, session.fiberId);

    try {
        StoredFiber localFiber = storedFiberFromSession(session);
        commitFibers({&localFiber});
        session.fiberMetricsMatchStoredFiber = true;
    } catch (const std::exception& ex) {
        showError(tr("Could not save fiber after updating the link: %1")
                      .arg(QString::fromStdString(ex.what())));
    }

    if (pane->dialog) {
        pane->dialog->setGeneratedBranchOverlayData(
            controlMarkersForSession(session),
            generatedBranchLinePointsForSession(session),
            generatedBranchLinkMarkers(session.branches),
            true,
            generatedSpanAlignmentMetricsForSession(session));
    }
    refreshBranchLineViews(session.fiberId);
    refreshBranchLineViews(branchFiberId);
}

void LineAnnotationController::handleGeneratedControlPointDelete(const std::string& surfaceName,
                                                                double linePosition,
                                                                cv::Vec3f volumePoint)
{
    auto* pane = paneForSurface(surfaceName);
    if (!pane || !pane->session) {
        return;
    }

    auto& session = *pane->session;
    if (session.taskState == LineAnnotationSession::TaskState::Running) {
        showError(tr("Line optimization is already running."),
                  session.suppressErrorDialogs);
        return;
    }
    if (session.optimizedLine.points.empty() || session.controlPoints.size() <= 1) {
        return;
    }
    // See handleGeneratedControlPoint: persist the last landing before this
    // mutation makes its debounced autosave unsaveable.
    if (session.autoSaveScheduled) {
        flushSessionAutoSave(session.surfaceName);
    }
    if (!ensureDatasetForSession(session)) {
        return;
    }

    if (session.fiberId != 0 && session.fiberMetricsMatchStoredFiber) {
        session.fiberMetricsMatchStoredFiber = false;
        invalidateFiberAlignmentMetrics(session.fiberId, true);
    }

    const double maxPosition = static_cast<double>(session.optimizedLine.points.size() - 1);
    linePosition = std::clamp(linePosition, 0.0, maxPosition);
    const cv::Vec3d selectedPoint(volumePoint[0], volumePoint[1], volumePoint[2]);

    auto selected = session.controlPoints.end();
    double bestScore = std::numeric_limits<double>::infinity();
    for (auto it = session.controlPoints.begin(); it != session.controlPoints.end(); ++it) {
        if (!std::isfinite(it->linePosition)) {
            continue;
        }
        const cv::Vec3d delta = it->volumePoint - selectedPoint;
        const double pointDistanceSq = delta.dot(delta);
        const double lineDistance = std::abs(it->linePosition - linePosition);
        const double score = pointDistanceSq + lineDistance * 1.0e-6;
        if (score < bestScore) {
            bestScore = score;
            selected = it;
        }
    }
    if (selected == session.controlPoints.end()) {
        return;
    }

    const int deletedControlIndex =
        static_cast<int>(std::distance(session.controlPoints.begin(), selected));
    if (!confirmLinkedControlPointEdit(session,
                                       deletedControlIndex,
                                       tr("Deleting it"))) {
        return;
    }

    const bool deletedSeed = selected->isSeed;
    const auto [minControl, maxControl] = std::minmax_element(
        session.controlPoints.begin(),
        session.controlPoints.end(),
        [](const auto& lhs, const auto& rhs) {
            return lhs.linePosition < rhs.linePosition;
        });
    const bool deletedOuterControl =
        selected == minControl || selected == maxControl;
    const std::vector<vc3d::line_annotation::LineControlPoint> branchRemapControls = session.controlPoints;
    const std::vector<FiberBranchRef> branchRemapBranches = session.branches;
    vc3d::line_annotation::invalidateSegmentsAdjacentToControl(
        session.controlPoints, static_cast<size_t>(deletedControlIndex));
    vc3d::line_annotation::eraseControlPoint(
        session.controlPoints, static_cast<size_t>(deletedControlIndex));
    // Deleting a point can part two breaks or make two others neighbours.
    vc3d::line_annotation::applyGapSpanPolicy(session.controlPoints);
    // The session's geometry changed (no solve is in flight - this handler
    // refuses while one runs): bump the epoch so the side-strip fingerprint
    // and the session snapshot cache see the deletion immediately instead of
    // serving the pre-delete control points until the follow-up solve lands
    // (or indefinitely in no-reoptimize mode).
    session.solveQueue.noteSessionMutated();
    // Deletion carries no old-to-new map: a superseded solve cannot be
    // span-merged over it (delete refuses while one runs, but hygiene).
    session.runningSolveControlMap.reset();
    session.runningSolveEditedSpans.clear();
    if (session.solveQueue.hasPending()) {
        // A queued (still-debouncing) request is stamped in the pre-delete
        // control numbering, and deletion has no old-to-new index map to
        // remap it through: escalate to a whole-line pass rather than solve
        // the wrong spans under the new numbering.
        session.solveQueue.addPending({}, true);
    }
    const BranchMetadataSyncResult branchSync =
        syncLinkedBranchMetadataAfterFiberModification(
            session,
            &branchRemapControls,
            &branchRemapBranches);
    scheduleBranchMetadataSaves(branchSync.affectedFiberIds, session.fiberId);
    setSessionOptimizationState(session, SessionOptimizationState::Unoptimized);
    if (session.controlPoints.empty()) {
        return;
    }

    const bool hasSeed = std::any_of(session.controlPoints.begin(),
                                     session.controlPoints.end(),
                                     [](const vc::lasagna::LineControlPoint& control) {
                                         return control.isSeed;
                                     });
    if (deletedSeed || !hasSeed) {
        auto replacementSeed = session.controlPoints.begin();
        double replacementDistance = std::numeric_limits<double>::infinity();
        for (auto it = session.controlPoints.begin(); it != session.controlPoints.end(); ++it) {
            it->isSeed = false;
            const double distance = std::isfinite(it->linePosition)
                ? std::abs(it->linePosition - linePosition)
                : std::numeric_limits<double>::infinity();
            if (distance < replacementDistance) {
                replacementDistance = distance;
                replacementSeed = it;
            }
        }
        replacementSeed->isSeed = true;
        session.seedPoint = replacementSeed->volumePoint;
    }

    auto focus = session.controlPoints.begin();
    double focusDistance = std::numeric_limits<double>::infinity();
    for (auto it = session.controlPoints.begin(); it != session.controlPoints.end(); ++it) {
        const double distance = std::isfinite(it->linePosition)
            ? std::abs(it->linePosition - linePosition)
            : std::numeric_limits<double>::infinity();
        if (distance < focusDistance) {
            focusDistance = distance;
            focus = it;
        }
    }
    session.focusedLinePosition = std::isfinite(focus->linePosition)
        ? focus->linePosition
        : linePosition;
    session.focusedControlPoint = focus->volumePoint;

    writeLineDebugJson("control_delete",
                       session.controlPoints,
                       session.optimizedLine);
    saveSessionAsFiber(session, false);
    const bool autoReoptimize =
        !pane->dialog ||
        pane->dialog->reoptimizationMode() ==
            LineAnnotationDialog::ReoptimizationMode::AutoReoptimize;
    if (autoReoptimize) {
        std::vector<size_t> dirtySegments;
        if (!deletedOuterControl && deletedControlIndex > 0) {
            dirtySegments.push_back(
                static_cast<size_t>(deletedControlIndex - 1));
        }
        startFiberModeOptimization(session, false, std::move(dirtySegments));
        return;
    }

    if (pane->dialog) {
        pane->dialog->setGeneratedBranchOverlayData(
            controlMarkersForSession(session),
            generatedBranchLinePointsForSession(session),
            generatedBranchLinkMarkers(session.branches),
            true,
            generatedSpanAlignmentMetricsForSession(session));
    }
}

bool LineAnnotationController::ensureDatasetForSession(LineAnnotationSession& session,
                                                       bool required,
                                                       const std::function<bool()>& stillValid)
{
    if (!resolveDatasetForSession(session, required, stillValid)) return false;
    if (session.normalSamplesStale && !session.modelOnly) {
        try {
            // Preserve the geometry and historical solve metadata; only the
            // derived normal samples/display frame belong to the new source.
            if (!session.optimizedLine.points.empty()) {
                const auto points = linePointPositions(session.optimizedLine);
                session.optimizedLine = session.normalSampler
                    ? lineModelFromPoints(points, session.normalSampler.get())
                    : vc::lasagna::lineModelForInspection(points);
                ++session.lineRevision;
            }
            session.inspectionFrameOnly = !session.normalSampler;
            session.normalSamplesStale = false;
        } catch (const std::exception& ex) {
            showError(tr("Could not refresh line normals: %1").arg(QString::fromUtf8(ex.what())),
                      session.suppressErrorDialogs || _errorDialogsSuppressed);
            return false;
        }
    }
    return true;
}

bool LineAnnotationController::resolveDatasetForSession(LineAnnotationSession& session,
                                                        bool required,
                                                        const std::function<bool()>& stillValid)
{
    if (session.modelOnly) {
        try {
            if (!_state || !_state->currentVolume())
                throw std::runtime_error("No active volume is loaded.");
            if(session.storePin && session.storePin->stored() && !ensureFiberInVolume(session.fiberId,false))
                throw std::runtime_error("Fiber coordinate binding is missing");
            return true;
        } catch (const std::exception& ex) {
            showError(QString::fromUtf8(ex.what()), session.suppressErrorDialogs);
            return false;
        }
    }
    const bool headless = session.suppressErrorDialogs || _errorDialogsSuppressed;
    if (!_state || !_state->vpkg()) {
        showError(tr("No volume package loaded."), headless);
        return false;
    }

    auto vpkg = _state->vpkg();
    std::string selected;
    std::string selectedIdentity;
    fs::path manifestPath;
    double workingToBaseScale = 1.0;
    const auto normalPreference = vpkg->annotationNormalSource();
    if (normalPreference != "lasagna") {
        std::string fiberLocation = vpkg->selectedFiberInferenceDataset();
        const auto entries = vpkg->fiberInferenceDatasetEntries();
        if (fiberLocation.empty() && entries.size() == 1)
            fiberLocation = entries.front().location;
        if (!fiberLocation.empty()) {
            try {
                if (session.usingFiberNormals && session.normalSampler &&
                    session.selectedDatasetLocation == fiberLocation) {
                    const auto scale = vc3d::line_annotation::resolveFiberNormalCoordinateScales(
                        session.dataset->manifest().baseShapeZYX, annotationShapeZYX(_state), 1.0).fiberBaseToNormalBase;
                    if (approximatelyEqual(scale, session.workingToBaseScale)) return true;
                }
                vc::lasagna::LasagnaDatasetOpenOptions options;
                options.remoteCacheRoot = vc3d::remoteCachePathFs();
                const auto location = vcr::zarr::isRemote(fiberLocation)
                    ? fiberLocation : vc::project::resolveLocalPath(
                        fiberLocation, vpkg->path().parent_path()).string();
                // Opened once per package, volume and preference: the next
                // window on the same source shares it.
                const std::string key = "fiber|" + location + '|' + _state->currentVolumeId() + '|' + normalPreference;
                auto source = _normalSources.find(key);
                if (source == _normalSources.end()) {
                    const auto opened = vc::lasagna::LasagnaDataset::openLocation(location, options);
                    if (vc3d::line_annotation::usePredictedFiberNormals(opened.manifest(), normalPreference)) {
                        auto manifest = vc::lasagna::fiberNormalManifest(opened.manifest());
                        // Annotation points are in the displayed volume's grid. A
                        // compound pyramid can start below the model's base/L0.
                        manifest.workingToBaseScale = vc3d::line_annotation::resolveFiberNormalCoordinateScales(
                            manifest.baseShapeZYX, annotationShapeZYX(_state), 1.0).fiberBaseToNormalBase;
                        NormalSource created;
                        created.dataset = std::make_shared<vc::lasagna::LasagnaDataset>(std::move(manifest));
                        created.sampler = std::make_shared<vc::lasagna::LasagnaNormalSampler>(*created.dataset);
                        created.manifestPath = opened.manifest().manifestPath;
                        source = _normalSources.emplace(key, std::move(created)).first;
                    }
                }
                if (source != _normalSources.end()) {
                    session.dataset = source->second.dataset;
                    session.normalSampler = source->second.sampler;
                    session.usingFiberNormals = true;
                    session.selectedDatasetLocation = fiberLocation;
                    session.selectedManifestPath = source->second.manifestPath;
                    // normal_manifest records the actual source, including
                    // the compound AFV when it supplies the normals.
                    session.selectedLasagnaManifestIdentity = fiberLocation;
                    const auto entry = std::find_if(entries.begin(), entries.end(),
                        [&](const auto& e) { return e.location == fiberLocation; });
                    if (entry != entries.end())
                        session.selectedLasagnaManifestIdentity = vc3d::opendata::lasagnaSourceManifestLocation(*vpkg, *entry);
                    session.workingToBaseScale = session.dataset->manifest().workingToBaseScale;
                    session.traceNormalDataset.reset();
                    session.traceNormalSampler.reset();
                    if (vpkg->selectedFiberInferenceDataset() != fiberLocation)
                        vpkg->setSelectedFiberInferenceDataset(fiberLocation);
                    return true;
                }
            } catch (const std::exception& ex) {
                showError(tr("Cannot use the selected fiber normal source: %1")
                              .arg(QString::fromUtf8(ex.what())), headless);
                return false;
            }
        } else if (normalPreference == "fiber") {
            if (required)
                showError(tr("Select a fiber dataset with predicted normals in the Fiber dataset menu."), headless);
            return !required;
        }
    }
    if (session.usingFiberNormals) {
        session.dataset.reset();
        session.normalSampler.reset();
        session.traceNormalDataset.reset();
        session.traceNormalSampler.reset();
        session.usingFiberNormals = false;
    }
    if (!vpkg->selectedLasagnaDataset().empty()) {
        selected = vpkg->selectedLasagnaDataset();
        selectedIdentity = selected;
        const auto entries = vpkg->lasagnaDatasetEntries();
        const auto selectedEntry = std::find_if(
            entries.begin(), entries.end(), [&](const auto& entry) {
                return entry.location == selected;
            });
        if (selectedEntry != entries.end()) {
            selectedIdentity =
                vc3d::opendata::lasagnaSourceManifestLocation(*vpkg, *selectedEntry);
        }
        if (!vcr::zarr::isRemote(selected)) {
            manifestPath = vc::project::resolveLocalPath(selected, vpkg->path().parent_path());
        }
    } else {
        try {
            if (const auto resolved = vc3d::opendata::resolveLasagnaForVolume(
                    *vpkg, _state->currentVolumeId())) {
                manifestPath = resolved->manifestPath;
                selected = resolved->manifestBacked
                    ? manifestPath.string()
                    : vpkg->selectedLasagnaDataset();
                selectedIdentity = resolved->sourceManifestLocation;
                workingToBaseScale = resolved->workingToBaseScale;
            }
        } catch (const std::exception& ex) {
            showError(tr("Cannot resolve Lasagna for the active volume: %1")
                          .arg(QString::fromStdString(ex.what())),
                      headless);
            return false;
        }
    }
    auto openSelectedDataset = [&](const std::string& location) {
        vc::lasagna::LasagnaDatasetOpenOptions options;
        options.workingToBaseScale = workingToBaseScale;
        options.remoteCacheRoot = vc3d::remoteCachePathFs();
        const std::string resolved =
            vcr::zarr::isRemote(location) ? location : vc::project::resolveLocalPath(location, vpkg->path().parent_path()).string();
        auto opened = vc::lasagna::LasagnaDataset::openLocation(resolved, options);
        if (annotationShapeZYX(_state) && opened.manifest().baseShapeZYX) {
            auto manifest = opened.manifest();
            workingToBaseScale = vc3d::line_annotation::resolveFiberNormalCoordinateScales(
                manifest.baseShapeZYX, annotationShapeZYX(_state), 1.0).fiberBaseToNormalBase;
            manifest.workingToBaseScale = workingToBaseScale;
            return vc::lasagna::LasagnaDataset(std::move(manifest));
        }
        return opened;
    };

    // Opened once per package, volume and scale: the next window on the same
    // source shares the dataset and its sampler.
    auto sharedSelectedDataset = [&](const std::string& location) {
        const std::string key = "lasagna|" + location + '|' + _state->currentVolumeId() + '|' +
                                std::to_string(workingToBaseScale);
        auto source = _normalSources.find(key);
        if (source == _normalSources.end()) {
            NormalSource created;
            created.dataset = std::make_shared<vc::lasagna::LasagnaDataset>(openSelectedDataset(location));
            created.sampler = std::make_shared<vc::lasagna::LasagnaNormalSampler>(*created.dataset);
            created.manifestPath = created.dataset->manifest().manifestPath;
            source = _normalSources.emplace(key, std::move(created)).first;
        }
        workingToBaseScale = source->second.dataset->manifest().workingToBaseScale;
        return source->second;
    };

    // Without a dataset the session falls back to a display-only frame
    // (lineModelForInspection); tracing and optimization still require one.
    if (selected.empty() && !required)
        return true;
    if (selected.empty()) {
        const fs::path startDir = vpkg->path().empty()
            ? fs::path{}
            : vpkg->path().parent_path();
        // Suppressed callers cannot open the dataset picker.
        auto picked = (_datasetPicker && !headless)
            ? _datasetPicker(_parentWidget, startDir)
            : std::optional<std::string>{};
        // The picker ran the event loop: an operation that must not continue
        // past a package switch or a teardown says so here, before anything
        // is attached to the session or the package.
        if (stillValid && !stillValid()) {
            return false;
        }
        if (!picked || picked->empty()) {
            if (headless) {
                showError(tr("No Lasagna dataset is selected for the active volume."), true);
            }
            return false;
        }
        selected = *picked;
        selectedIdentity = selected;
        try {
            const auto source = sharedSelectedDataset(selected);
            manifestPath = source.manifestPath;
            session.dataset = source.dataset;
            session.normalSampler = source.sampler;
        } catch (const std::exception& ex) {
            showError(tr("Invalid Lasagna dataset: %1").arg(QString::fromStdString(ex.what())),
                      headless);
            return false;
        }
        vpkg->setSelectedLasagnaDataset(selected);
    } else {
        if (session.normalSampler && session.selectedDatasetLocation == selected &&
            annotationShapeZYX(_state) && session.dataset->manifest().baseShapeZYX) {
            try {
                workingToBaseScale = vc3d::line_annotation::resolveFiberNormalCoordinateScales(
                    session.dataset->manifest().baseShapeZYX, annotationShapeZYX(_state), 1.0).fiberBaseToNormalBase;
            } catch (const std::exception& ex) {
                showError(QString::fromUtf8(ex.what()), headless);
                return false;
            }
        }
        if (!session.normalSampler || session.selectedDatasetLocation != selected ||
            session.workingToBaseScale != workingToBaseScale) {
            try {
                const auto source = sharedSelectedDataset(selected);
                manifestPath = source.manifestPath;
                session.dataset = source.dataset;
                session.normalSampler = source.sampler;
            } catch (const std::exception& ex) {
                showError(tr("Invalid selected Lasagna dataset: %1")
                              .arg(QString::fromStdString(ex.what())),
                          headless);
                return false;
            }
        }
    }

    session.selectedDatasetLocation = selected;
    session.selectedLasagnaManifestIdentity = selectedIdentity.empty()
        ? selected
        : selectedIdentity;
    session.selectedManifestPath = manifestPath;
    session.workingToBaseScale = workingToBaseScale;
    return true;
}

void LineAnnotationController::refreshLineAnnotationDatasetMenus() const
{
    for (const auto& pane : _panes) {
        if (pane.dialog) {
            refreshLineAnnotationDatasetMenu(pane.dialog);
        }
    }
}

void LineAnnotationController::refreshLineAnnotationDatasetMenu(
    LineAnnotationDialog* dialog) const
{
    if (!dialog || !_state || !_state->vpkg()) {
        return;
    }
    auto vpkg = _state->vpkg();
    std::vector<std::pair<std::string, std::string>> lasagnaOptions;
    dialog->setNormalSource(vpkg->annotationNormalSource());
    for (const auto& entry : vpkg->lasagnaDatasetEntries()) {
        lasagnaOptions.emplace_back(entry.location, datasetEntryMenuLabel(entry));
    }
    std::vector<std::pair<std::string, std::string>> fiberOptions;
    for (const auto& entry : vpkg->fiberInferenceDatasetEntries()) {
        fiberOptions.emplace_back(entry.location, datasetEntryMenuLabel(entry));
    }
    dialog->setLasagnaDatasetOptions(
        std::move(lasagnaOptions),
        vpkg->selectedLasagnaDataset());
    dialog->setFiberInferenceDatasetOptions(
        std::move(fiberOptions),
        vpkg->selectedFiberInferenceDataset());
}

bool LineAnnotationController::canChangeAnnotationInputs()
{
    if (!_state || !_state->vpkg()) return false;
    for (const auto& pane : _panes) {
        if (pane.session &&
            pane.session->taskState == LineAnnotationSession::TaskState::Running) {
            showError(tr("Line optimization is already running."),
                      pane.session->suppressErrorDialogs);
            refreshLineAnnotationDatasetMenus();
            return false;
        }
    }
    return true;
}

void LineAnnotationController::invalidateAnnotationInputs(bool predictionsChanged, bool normalsChanged)
{
    if (normalsChanged) {
        // Includes fibers with no open pane and rejects both partial and final
        // publications by metric workers that still hold the previous source.
        ++_fiberMetricsGeneration;
        _fiberAlignmentMetrics.clear();
        _pendingFiberAlignmentMetrics.clear();
        _pendingFiberAlignmentMetricTokens.clear();
        _fiberMetricsPending = false;
        ++_orientationEpoch;
    }
    for (const auto& pane : _panes) {
        if (!pane.session || pane.session->modelOnly || (!predictionsChanged && !normalsChanged)) continue;
        auto& session = *pane.session;
        if (predictionsChanged) {
            session.fiberInferenceDataset.reset();
            session.fiberPredictionField.reset();
            session.selectedFiberInferenceDatasetLocation.clear();
            session.selectedFiberManifestIdentity.clear();
            session.selectedFiberInferenceManifestPath.clear();
            session.fiberTraceToBaseScale = 1.0;
        }
        // Trace-scale normals depend on BOTH the prediction grid and the
        // normal source, even when Lasagna supplies the base normal field.
        session.traceNormalDataset.reset();
        session.traceNormalSampler.reset();
        session.traceNormalDatasetLocation.clear();
        if (normalsChanged) {
            session.dataset.reset();
            session.normalSampler.reset();
            session.usingFiberNormals = false;
            session.selectedDatasetLocation.clear();
            session.selectedLasagnaManifestIdentity.clear();
            session.selectedManifestPath.clear();
            session.workingToBaseScale = 1.0;
            session.normalSamplesStale = true;
        }
        if (!session.controlPoints.empty())
            setSessionOptimizationState(session, SessionOptimizationState::Unoptimized);
        if (normalsChanged) updateGeneratedViewMetricsForFiber(session.fiberId);
    }
    if (normalsChanged) scheduleStaleViewRefresh();
    refreshLineAnnotationDatasetMenus();
    if (predictionsChanged || normalsChanged) emit fibersChanged();
}

void LineAnnotationController::handleNormalSourceSelectionChanged(const std::string& source)
{
    if (!canChangeAnnotationInputs()) return;
    auto vpkg = _state->vpkg();
    const bool changed = vpkg->annotationNormalSource() != source;
    try {
        // Persist an explicit Lasagna choice even when it equals the unset
        // project's fallback, so a later attachment cannot override it.
        vpkg->setAnnotationNormalSource(source);
    } catch (const std::exception& ex) {
        showError(tr("Could not save normal source: %1").arg(QString::fromUtf8(ex.what())),
                  _errorDialogsSuppressed);
        refreshLineAnnotationDatasetMenus();
        return;
    }
    invalidateAnnotationInputs(false, changed);
}

void LineAnnotationController::handleLasagnaDatasetSelectionChanged(
    const std::string& location)
{
    if (location.empty() || !canChangeAnnotationInputs()) return;
    auto vpkg = _state->vpkg();
    if (vpkg->selectedLasagnaDataset() == location) return;
    vpkg->setSelectedLasagnaDataset(location);
    invalidateAnnotationInputs(false, vpkg->annotationNormalSource() == "lasagna");
}

void LineAnnotationController::handleFiberInferenceDatasetSelectionChanged(
    const std::string& location)
{
    if (location.empty() || !canChangeAnnotationInputs()) return;
    auto vpkg = _state->vpkg();
    if (vpkg->selectedFiberInferenceDataset() == location) {
        return;
    }
    vpkg->setSelectedFiberInferenceDataset(location);
    invalidateAnnotationInputs(true, vpkg->annotationNormalSource() == "fiber");
}

bool LineAnnotationController::ensureFiberInferenceDatasetForSession(
    LineAnnotationSession& session,
    const std::function<bool()>& stillValid)
{
    const bool headless = session.suppressErrorDialogs || _errorDialogsSuppressed;
    if (!_state || !_state->vpkg()) {
        showError(tr("No volume package loaded."), headless);
        return false;
    }

    auto vpkg = _state->vpkg();
    std::string selected = vpkg->selectedFiberInferenceDataset();
    const auto fiberEntries = vpkg->fiberInferenceDatasetEntries();
    if (selected.empty() && fiberEntries.size() == 1) {
        selected = fiberEntries.front().location;
        vpkg->setSelectedFiberInferenceDataset(selected);
    }
    std::string selectedIdentity = selected;
    const auto selectedEntry = std::find_if(
        fiberEntries.begin(), fiberEntries.end(), [&](const auto& entry) {
            return entry.location == selected;
        });
    if (selectedEntry != fiberEntries.end()) {
        selectedIdentity =
            vc3d::opendata::lasagnaSourceManifestLocation(*vpkg, *selectedEntry);
    }

    fs::path manifestPath;
    if (!selected.empty() && !vcr::zarr::isRemote(selected)) {
        manifestPath = vc::project::resolveLocalPath(selected, vpkg->path().parent_path());
    }
    if (selected.empty()) {
        const fs::path startDir = vpkg->path().empty()
            ? fs::path{}
            : vpkg->path().parent_path();
        auto picked = (_datasetPicker && !headless)
            ? _datasetPicker(_parentWidget, startDir)
            : std::optional<std::string>{};
        // Same rule as ensureDatasetForSession: the picker yielded.
        if (stillValid && !stillValid()) {
            return false;
        }
        if (!picked || picked->empty()) {
            if (headless) {
                showError(tr("No fiber inference dataset is selected for the active project."),
                          true);
            }
            return false;
        }
        selected = *picked;
        selectedIdentity = selected;
        if (!vcr::zarr::isRemote(selected))
            manifestPath = vc::project::resolveLocalPath(selected, vpkg->path().parent_path());
        try {
            vc::lasagna::LasagnaDatasetOpenOptions options;
            options.remoteCacheRoot = vc3d::remoteCachePathFs();
            const std::string resolved = vcr::zarr::isRemote(selected)
                ? selected
                : vc::project::resolveLocalPath(
                      selected, vpkg->path().parent_path()).string();
            const auto openedDataset = vc::lasagna::LasagnaDataset::openLocation(
                resolved, options);
            (void)vc::fiber_tracer::resolveFiberPredictionTraceScales(
                openedDataset.manifest());
            std::vector<VolumePkg::PreparedVolumeAttachment> volumes;
            for (auto& prepared : vc::lasagna::prepareLasagnaProjectVolumes(
                     openedDataset, selected)) {
                volumes.push_back(std::move(prepared));
            }
            const auto result = vpkg->attachPreparedLasagnaDataset(
                selected, {}, true, volumes);
            if (result == VolumePkg::AttachLasagnaResult::VolumeIdConflict) {
                showError(
                    tr("A Lasagna volume conflicts with an existing volume id."),
                    headless);
                return false;
            }
            manifestPath = openedDataset.manifest().manifestPath;
            refreshLineAnnotationDatasetMenus();
        } catch (const std::exception& error) {
            showError(QString::fromUtf8(error.what()), headless);
            return false;
        }
    }

    if (!session.fiberPredictionField ||
        session.selectedFiberInferenceDatasetLocation != selected) {
        try {
            vc::lasagna::LasagnaDatasetOpenOptions options;
            options.remoteCacheRoot = vc3d::remoteCachePathFs();
            const std::string resolved = vcr::zarr::isRemote(selected)
                ? selected
                : vc::project::resolveLocalPath(
                      selected, vpkg->path().parent_path()).string();
            auto openedDataset = vc::lasagna::LasagnaDataset::openLocation(
                resolved, options);
            manifestPath = openedDataset.manifest().manifestPath;
            const auto traceScales =
                vc::fiber_tracer::resolveFiberPredictionTraceScales(
                    openedDataset.manifest());
            auto predictionManifest = openedDataset.manifest();
            predictionManifest.workingToBaseScale = traceScales.traceToBaseScale;
            auto dataset = std::make_shared<vc::lasagna::LasagnaDataset>(
                std::move(predictionManifest));
            auto field = std::make_shared<vc::fiber_tracer::FiberPredictionField>(*dataset);
            session.fiberInferenceDataset = std::move(dataset);
            session.fiberPredictionField = std::move(field);
            session.fiberTraceToBaseScale = traceScales.traceToBaseScale;
        } catch (const std::exception& ex) {
            showError(tr("Invalid selected fiber inference dataset: %1")
                          .arg(QString::fromStdString(ex.what())),
                      headless);
            return false;
        }
    }

    try {
        const auto annotationToFiberBase = vc3d::line_annotation::resolveFiberNormalCoordinateScales(
            session.fiberInferenceDataset->manifest().baseShapeZYX, annotationShapeZYX(_state), 1.0).fiberBaseToNormalBase;
        session.fiberTraceToBaseScale = session.fiberInferenceDataset->manifest().workingToBaseScale / annotationToFiberBase;
    } catch (const std::exception& ex) {
        showError(tr("Fiber dataset does not match the annotation volume: %1")
                      .arg(QString::fromUtf8(ex.what())), headless);
        return false;
    }

    // A newly picked fiber volume can supply the normal field as well. Resolve
    // it before opening any external Lasagna source (and after the picker).
    if (!ensureDatasetForSession(session, true, stillValid)) return false;
    if (stillValid && !stillValid()) return false;
    const double traceToNormalBase = session.fiberTraceToBaseScale * session.workingToBaseScale;
    {
        // Stated once per change: which data the trace reads and at which
        // scale the annotation's coordinates are mapped into it.
        const auto shapeText = [](const std::optional<std::array<std::size_t, 3>>& shape) {
            return shape ? "[" + std::to_string((*shape)[0]) + ", " + std::to_string((*shape)[1]) + ", " +
                               std::to_string((*shape)[2]) + "]" : std::string("unknown");
        };
        const std::string statement =
            "volume shown '" + (_state ? _state->currentVolumeId() : std::string()) + "' shape zyx " + shapeText(annotationShapeZYX(_state)) +
            "; fiber prediction '" + session.selectedFiberInferenceDatasetLocation + "' base shape zyx " +
            shapeText(session.fiberInferenceDataset->manifest().baseShapeZYX) + ", its working-to-base scale " +
            std::to_string(session.fiberInferenceDataset->manifest().workingToBaseScale) +
            ", annotation-to-trace scale 1/" + std::to_string(session.fiberTraceToBaseScale) +
            "; normals '" + session.selectedDatasetLocation + "' (" + (session.usingFiberNormals ? "fiber prediction" : "Lasagna") +
            ") base shape zyx " + shapeText(session.dataset ? session.dataset->manifest().baseShapeZYX : std::nullopt) +
            ", annotation-to-normal scale " + std::to_string(session.workingToBaseScale) +
            ", trace-to-normal scale " + std::to_string(traceToNormalBase);
        static std::string last;
        if (statement != last) {
            last = statement;
            Logger()->info("Line annotation trace inputs: {}", statement);
        }
    }
    if (!session.traceNormalDataset || !session.traceNormalSampler ||
        session.traceNormalDatasetLocation != session.selectedDatasetLocation ||
        !approximatelyEqual(
            session.traceNormalDataset->manifest().workingToBaseScale,
            traceToNormalBase)) {
        try {
            vc::lasagna::LasagnaDatasetOpenOptions options;
            options.workingToBaseScale = session.fiberTraceToBaseScale;
            options.remoteCacheRoot = vc3d::remoteCachePathFs();
            const std::string normalLocation =
                vcr::zarr::isRemote(session.selectedDatasetLocation)
                    ? session.selectedDatasetLocation
                    : vc::project::resolveLocalPath(
                          session.selectedDatasetLocation,
                          vpkg->path().parent_path()).string();
            auto manifest = session.usingFiberNormals
                ? session.dataset->manifest()
                : vc::lasagna::LasagnaDataset::openLocation(normalLocation, options).manifest();
            manifest.workingToBaseScale = traceToNormalBase;
            auto dataset = std::make_shared<vc::lasagna::LasagnaDataset>(std::move(manifest));
            auto sampler =
                std::make_shared<vc::lasagna::LasagnaNormalSampler>(*dataset);
            session.traceNormalDataset = std::move(dataset);
            session.traceNormalSampler = std::move(sampler);
            session.traceNormalDatasetLocation = session.selectedDatasetLocation;
        } catch (const std::exception& ex) {
            showError(tr("Invalid trace-scale normal dataset: %1")
                          .arg(QString::fromStdString(ex.what())),
                      headless);
            return false;
        }
    }

    session.selectedFiberInferenceDatasetLocation = selected;
    session.selectedFiberManifestIdentity = selectedIdentity.empty()
        ? selected
        : selectedIdentity;
    session.selectedFiberInferenceManifestPath = manifestPath;
    return true;
}

bool LineAnnotationController::applyControlPointEditAndPersist(
    const std::string& surfaceName,
    size_t controlPointIndex,
    const QString& pendingSolveMessage,
    const ControlPointEdit& edit,
    std::vector<size_t>* changedGoalOwners)
{
    auto* pane = paneForSurface(surfaceName);
    if (!pane || !pane->session) {
        return false;
    }
    auto& session = *pane->session;
    if (session.taskState == LineAnnotationSession::TaskState::Running) {
        // storedFiberFromSession would read geometry the running task is
        // about to replace.
        showError(tr("Line optimization is already running."),
                  session.suppressErrorDialogs);
        return false;
    }
    if (session.controlPointCollapseRollback || session.controlPointsBeforeModeChange) {
        // A collapse or mode change is still awaiting its solve. Its rollback
        // restores the pre-edit controls wholesale, and a collapse can have
        // moved the point, so a toggle made now could be undone by a failed
        // solve. Refuse rather than race the debounce.
        showError(pendingSolveMessage, session.suppressErrorDialogs);
        return false;
    }
    if (session.fiberDeleted) {
        // The fiber was deleted underneath this session; saving would
        // recreate the file under the deleted name.
        showError(tr("This fiber was deleted; it can no longer be edited."),
                  session.suppressErrorDialogs);
        return false;
    }
    if (controlPointIndex >= session.controlPoints.size()) {
        return false;
    }
    const cv::Vec3d editedPoint = session.controlPoints[controlPointIndex].volumePoint;
    // Whole-list snapshot: the gap sync below may change neighbouring spans
    // too (a gap forming clears a damaged tag), so a failed save restores
    // everything, not just the requested edit.
    const std::vector<vc3d::line_annotation::LineControlPoint> controlsBeforeEdit =
        session.controlPoints;
    if (!edit(session.controlPoints[controlPointIndex])) {
        return false;
    }
    // The span tags AND the gap goal policy follow the point tags at once,
    // so the file written below, the overlays rebuilt afterwards and the
    // peers mirrored below all read the gap, and its cubic-spline goal, from
    // the span; the goal is part of the committed edit, not of the solve
    // that follows (a refused or failed solve rolls back geometry only).
    const auto goalsOf = [](const std::vector<vc3d::line_annotation::LineControlPoint>& controls) {
        std::vector<vc3d::line_annotation::SegmentInterpolationGoal> goals;
        goals.reserve(controls.size());
        for (const auto& control : controls) {
            goals.push_back(control.segmentToNext
                                ? control.segmentToNext->interpGoal
                                : vc3d::line_annotation::SegmentInterpolationGoal::Global);
        }
        return goals;
    };
    const auto goalsBefore = goalsOf(session.controlPoints);
    (void)vc3d::line_annotation::applyGapSpanPolicy(session.controlPoints);
    // Handed to the caller only once the edit is persisted: a failed save
    // below restores controlsBeforeEdit, and the caller must then see no
    // changed goals (nothing to re-solve against a rolled-back state).
    std::vector<size_t> goalOwnersChanged;
    {
        const auto goalsAfter = goalsOf(session.controlPoints);
        for (size_t i = 0; i < goalsAfter.size(); ++i) {
            if (goalsAfter[i] != goalsBefore[i]) {
                goalOwnersChanged.push_back(i);
            }
        }
    }
    if (changedGoalOwners) {
        changedGoalOwners->clear();
    }

    if (_holdControlEditSave) {
        // One of several edits of one action (a gap tags both of its ends):
        // applied to the session only, stored by the action's last edit in
        // one save. Nothing else sees it before that save.
        if (!_heldControlEdits) _heldControlEdits = HeldControlEdits{surfaceName, controlsBeforeEdit, {}};
        _heldControlEdits->edits.emplace_back(editedPoint, edit);
        if (changedGoalOwners) *changedGoalOwners = std::move(goalOwnersChanged);
        return true;
    }
    // The action's earlier edits are stored by this save, and taken back
    // with this edit if it cannot be made.
    std::optional<HeldControlEdits> earlier;
    if (_heldControlEdits && _heldControlEdits->surfaceName == surfaceName) earlier = std::move(_heldControlEdits);
    _heldControlEdits.reset();

    // The tag is fiber content: publish it to the store.
    // Reading the session for the save first waits for a running save; if
    // that one failed, its warning (modal) can let a reconcile discard this
    // pane: the session is kept alive across it and the pane looked up again.
    const std::shared_ptr<LineAnnotationSession> held = pane->session;
    try {
        StoredFiber localFiber = storedFiberFromSession(session);
        pane = paneForSurface(surfaceName);
        if (!pane || pane->session != held) return false;
        // Off the GUI thread on a hosted store, like a placement's save,
        // and with the same outcome if that save fails: the failure is
        // reported when it ends and the edit stays in the session, to be
        // stored by its next save (it is not taken back: later edits and a
        // solve started meanwhile build on it).
        std::vector<FiberSaveSnapshot> snapshots{makeFiberSaveSnapshot(localFiber)};
        if (!publishInBackground(snapshots)) commitFibers({&localFiber});
        session.fiberMetricsMatchStoredFiber = true;
    } catch (const std::exception& ex) {
        // Nothing persisted: put the session back so what is shown and
        // enforced matches the stored fiber, and so the same toggle can be
        // retried (setControlPointTag would otherwise report no change).
        session.controlPoints = earlier ? earlier->controlsBefore : controlsBeforeEdit;
        if (earlier) _heldControlEditsReverted = true;
        showError(tr("Could not save fiber after tagging the control point: %1")
                      .arg(QString::fromStdString(ex.what())),
                  session.suppressErrorDialogs);
        return false;
    }

    if (changedGoalOwners) {
        *changedGoalOwners = std::move(goalOwnersChanged);
    }

    if (earlier)
        for (const auto& [point, earlierEdit] : earlier->edits) showPersistedControlPointEdit(*pane, point, earlierEdit);
    showPersistedControlPointEdit(*pane, editedPoint, edit);
    return true;
}

bool LineAnnotationController::flushHeldControlEdits(const std::string& surfaceName)
{
    if (!_heldControlEdits) return true;
    const auto earlier = std::move(*_heldControlEdits);
    _heldControlEdits.reset();
    auto* pane = paneForSurface(earlier.surfaceName);
    if (earlier.surfaceName != surfaceName || !pane || !pane->session) return false;
    const std::shared_ptr<LineAnnotationSession> held = pane->session;
    auto& session = *held;
    try {
        StoredFiber localFiber = storedFiberFromSession(session);
        pane = paneForSurface(surfaceName);
        if (!pane || pane->session != held) return false;
        std::vector<FiberSaveSnapshot> snapshots{makeFiberSaveSnapshot(localFiber)};
        if (!publishInBackground(snapshots)) commitFibers({&localFiber});
        session.fiberMetricsMatchStoredFiber = true;
    } catch (const std::exception& ex) {
        session.controlPoints = earlier.controlsBefore;
        showError(tr("Could not save fiber after tagging the control point: %1")
                      .arg(QString::fromStdString(ex.what())),
                  session.suppressErrorDialogs);
        return false;
    }
    for (const auto& [point, edit] : earlier.edits) showPersistedControlPointEdit(*pane, point, edit);
    return true;
}

void LineAnnotationController::showPersistedControlPointEdit(PaneRecord& editedPane,
                                                            const cv::Vec3d& editedPoint,
                                                            const ControlPointEdit& edit)
{
    auto* pane = &editedPane;
    auto& session = *pane->session;

    // The same fiber can be open in another pane (an intersection-inspection
    // side, or a second dialog). Those sessions hold their own control
    // copies and enforce the placement rule from them, so the tag is applied
    // there too: matched by position, since their indices may differ.
    // One control per vector: the toggle named a single point, so a
    // coincident duplicate (should the geometry ever carry one) is left alone;
    // the nearest match is the one the preflight above judged.
    for (auto& otherPane : _panes) {
        if (!otherPane.session || otherPane.session.get() == &session) {
            continue;
        }
        auto& other = *otherPane.session;
        if (!vc3d::line_annotation::sameFiberIdentity(other.fiberId, session.fiberId)) {
            continue;
        }
        // A running or rolled-back task in that pane restores these
        // snapshots wholesale; they must carry the tag too or the rollback
        // would undo it. The span tags and the gap goal policy follow in
        // every list the edit changed, exactly as in the initiating pane's
        // persist, so no later save from that pane can regress a goal.
        const auto outcome = vc3d::line_annotation::applyMirroredControlPointEdit(
            other.controlPoints,
            other.controlPointsBeforeModeChange ? &*other.controlPointsBeforeModeChange : nullptr,
            other.controlPointCollapseRollback ? &other.controlPointCollapseRollback->controlPoints
                                               : nullptr,
            editedPoint,
            edit);
        if (!outcome.changed) {
            continue;
        }
        if (outcome.livePolicyChanged || outcome.liveSync.changed()) {
            // The peer's tails or goals no longer match its geometry. No new
            // solve is started in a peer: it is marked Unoptimized (save/close
            // finalizes it) and owed a whole-line pass; a solve already
            // running there is superseded outright (its merge map dropped,
            // so nothing stale is adopted at landing) and its landing then
            // dispatches or retains that pass, mode-gated.
            setSessionOptimizationState(other, SessionOptimizationState::Unoptimized);
            if (other.taskState == LineAnnotationSession::TaskState::Running) {
                other.runningSolveControlMap.reset();
                other.solveQueue.noteSessionMutated();
                other.runningSolveConfigChanged = true;
            }
            other.solveQueue.addPending({}, true);
        }
        if (outcome.snapshotChanged) {
            other.rollbackInvalidatesOptimization = true;
        }
        if (otherPane.dialog) {
            otherPane.dialog->setGeneratedBranchOverlayData(
                controlMarkersForSession(other),
                generatedBranchLinePointsForSession(other),
                generatedBranchLinkMarkers(other.branches),
                true,
                generatedSpanAlignmentMetricsForSession(other));
        }
    }

    if (pane->dialog) {
        pane->dialog->setGeneratedBranchOverlayData(
            controlMarkersForSession(session),
            generatedBranchLinePointsForSession(session),
            generatedBranchLinkMarkers(session.branches),
            true,
            generatedSpanAlignmentMetricsForSession(session));
    }
}


bool LineAnnotationController::setControlPointTagAndPersist(
    const std::string& surfaceName,
    size_t controlPointIndex,
    const char* tag,
    bool enabled,
    const QString& pendingSolveMessage,
    std::vector<size_t>* changedGoalOwners)
{
    auto* pane = paneForSurface(surfaceName);
    if (!pane || !pane->session) {
        return false;
    }
    auto& session = *pane->session;
    if (controlPointIndex >= session.controlPoints.size()) {
        return false;
    }
    if (enabled && controlPointTagConflictsAcrossPanes(session, controlPointIndex, tag)) {
        showError(tr("Cannot tag this control point: it already carries the other tag "
                     "(kollesis termination or break), possibly in another view of this "
                     "fiber. Remove that tag first."),
                  session.suppressErrorDialogs);
        return false;
    }
    return applyControlPointEditAndPersist(
        surfaceName,
        controlPointIndex,
        pendingSolveMessage,
        [tag, enabled](vc3d::line_annotation::LineControlPoint& control) {
            return vc3d::line_annotation::setControlPointTag(control.tags, tag, enabled);
        },
        changedGoalOwners);
}

bool LineAnnotationController::controlPointTagConflictsAcrossPanes(
    const LineAnnotationSession& session,
    size_t controlPointIndex,
    const char* tag) const
{
    // One tag or the other, in every pane: a peer pane's control at this
    // position may already carry the other tag (a collapse there kept a
    // termination's tag while this pane still shows the untagged point), and
    // the mirroring would give it both. Checked before anything is written,
    // the peers' rollback snapshots included since those are mirrored too.
    if (controlPointIndex >= session.controlPoints.size()) {
        return false;
    }
    const cv::Vec3d point = session.controlPoints[controlPointIndex].volumePoint;
    const auto wouldConflict =
        [&point, tag](const std::vector<vc3d::line_annotation::LineControlPoint>& controls) {
            const auto* control = nearestControlAtPoint(controls, point);
            if (!control) {
                return false;
            }
            std::vector<std::string> tags = control->tags;
            vc3d::line_annotation::setControlPointTag(tags, tag, true);
            return vc3d::line_annotation::controlPointTagsConflict(tags);
        };
    if (wouldConflict(session.controlPoints)) {
        return true;
    }
    for (const auto& otherPane : _panes) {
        if (!otherPane.session || otherPane.session.get() == &session) {
            continue;
        }
        const auto& other = *otherPane.session;
        if (!vc3d::line_annotation::sameFiberIdentity(other.fiberId, session.fiberId)) {
            continue;
        }
        if (wouldConflict(other.controlPoints) ||
            (other.controlPointsBeforeModeChange &&
             wouldConflict(*other.controlPointsBeforeModeChange)) ||
            (other.controlPointCollapseRollback &&
             wouldConflict(other.controlPointCollapseRollback->controlPoints))) {
            return true;
        }
    }
    return false;
}

bool LineAnnotationController::spanControlsStillAdjacent(
    const LineAnnotationSession& session,
    size_t firstControlPointIndex,
    size_t secondControlPointIndex) const
{
    const size_t count = session.controlPoints.size();
    if (firstControlPointIndex >= count || secondControlPointIndex >= count ||
        firstControlPointIndex == secondControlPointIndex) {
        return false;
    }
    std::vector<size_t> order;
    for (size_t i = 0; i < count; ++i) {
        if (std::isfinite(session.controlPoints[i].linePosition)) {
            order.push_back(i);
        }
    }
    std::stable_sort(order.begin(), order.end(), [&session](size_t a, size_t b) {
        return session.controlPoints[a].linePosition < session.controlPoints[b].linePosition;
    });
    for (size_t rank = 1; rank < order.size(); ++rank) {
        const bool pair = (order[rank - 1] == firstControlPointIndex &&
                           order[rank] == secondControlPointIndex) ||
                          (order[rank - 1] == secondControlPointIndex &&
                           order[rank] == firstControlPointIndex);
        if (pair) {
            return true;
        }
    }
    return false;
}

bool LineAnnotationController::breakRefusedNearKollesis(const LineAnnotationSession& session,
                                                        size_t controlPointIndex) const
{
    if (controlPointIndex >= session.controlPoints.size()) {
        return true;
    }
    const auto isKollesis = [&session](size_t index) {
        return vc3d::line_annotation::hasControlPointTag(
            session.controlPoints[index].tags, vc3d::line_annotation::kKollesisTerminationTag);
    };
    if (isKollesis(controlPointIndex)) {
        return true;
    }
    // Neighbours in line-position order.
    std::vector<size_t> order;
    for (size_t i = 0; i < session.controlPoints.size(); ++i) {
        if (std::isfinite(session.controlPoints[i].linePosition)) {
            order.push_back(i);
        }
    }
    std::stable_sort(order.begin(), order.end(), [&session](size_t a, size_t b) {
        return session.controlPoints[a].linePosition < session.controlPoints[b].linePosition;
    });
    for (size_t rank = 0; rank < order.size(); ++rank) {
        if (order[rank] != controlPointIndex) {
            continue;
        }
        return (rank > 0 && isKollesis(order[rank - 1])) ||
               (rank + 1 < order.size() && isKollesis(order[rank + 1]));
    }
    return false;
}

bool LineAnnotationController::startCommittedGoalSolve(
    LineAnnotationSession& session,
    const std::vector<size_t>& owners)
{
    if (owners.empty() || session.taskState == LineAnnotationSession::TaskState::Running) {
        return false;
    }
    // Read before the state changes below: an optimized interior with
    // nothing pending may be solved span by span.
    const bool interiorOptimized =
        session.optimizationState == SessionOptimizationState::Optimized &&
        !session.solveQueue.hasPending();
    // The goals changed with the tag and are saved: whatever happens below,
    // the geometry no longer matches them until a solve lands, and the
    // save/close finalization covers an Unoptimized session.
    setSessionOptimizationState(session, SessionOptimizationState::Unoptimized);
    if (!ensureDatasetForSession(session)) {
        // The goal is saved but its span is unsolved: owe a whole-line pass
        // so no later partial or global-goals-only solve (a mode switch)
        // certifies the span with its old geometry.
        session.solveQueue.addPending({}, true);
        return false;
    }
    // Nothing to roll back but geometry: the controls snapshot is the
    // current list, goals included.
    session.controlPointsBeforeModeChange = session.controlPoints;
    return launchGoalSolve(session,
                           vc3d::line_annotation::lineOrderSpanRanks(session.controlPoints, owners),
                           interiorOptimized,
                           true);
}

void LineAnnotationController::refreshTailsAfterTailPolicyChange(
    LineAnnotationSession& session,
    bool wholeLine)
{
    if (session.optimizedLine.points.size() < 2 || session.controlPoints.empty()) {
        return;
    }
    // A tails-only solve certifies the interior as it stands: allowed only
    // when that interior was optimized and nothing is owed. Otherwise (a
    // successor failed after an incomplete landing, provisional spans on
    // screen, queued work) the whole line is solved.
    const bool interiorOptimized =
        session.optimizationState == SessionOptimizationState::Optimized &&
        !session.solveQueue.hasPending();
    setSessionOptimizationState(session, SessionOptimizationState::Unoptimized);
    if (session.taskState == LineAnnotationSession::TaskState::Running) {
        // The running solve computes tails with the OLD policy or distance:
        // refuse its wholesale publication (the epoch routes its landing
        // through the merge, where the config flag keeps the current tails)
        // and queue a whole-line pass instead of silently dropping the
        // change. Dispatch stays mode-gated.
        session.solveQueue.noteSessionMutated();
        session.runningSolveConfigChanged = true;
        session.solveQueue.addPending({}, true);
        return;
    }
    auto* pane = paneForSurface(session.surfaceName);
    if (!pane || !pane->dialog ||
        pane->dialog->reoptimizationMode() !=
            LineAnnotationDialog::ReoptimizationMode::AutoReoptimize) {
        return;
    }
    if (!ensureDatasetForSession(session)) {
        return;
    }
    // Tails only (every span fixed) when the caller allows it and the
    // interior was optimized with nothing pending; a whole-line solve
    // otherwise (it subsumes a pending request at dispatch instead of
    // landing a tails-only result with the successor still queued).
    if (wholeLine || !interiorOptimized) {
        startFiberModeOptimization(session, false);
    } else {
        startFiberModeOptimization(session, false, std::vector<size_t>{});
    }
}

void LineAnnotationController::refreshTailsIfPolicyChanged(
    const std::string& surfaceName,
    vc3d::line_annotation::OpenTailPolicy before)
{
    auto* pane = paneForSurface(surfaceName);
    if (!pane || !pane->session) {
        return;
    }
    auto& session = *pane->session;
    if (session.taskState == LineAnnotationSession::TaskState::Running) {
        // A solve this edit started re-traces the tails anyway.
        return;
    }
    if (vc3d::line_annotation::openTailPolicyForControls(session.controlPoints) != before) {
        refreshTailsAfterTailPolicyChange(session, false);
    }
}

void LineAnnotationController::finishBreakEdit(
    const std::string& surfaceName,
    const std::vector<size_t>& changedGapOwners,
    vc3d::line_annotation::OpenTailPolicy before)
{
    auto* pane = paneForSurface(surfaceName);
    if (!pane || !pane->session) {
        return;
    }
    auto& session = *pane->session;
    if (session.taskState == LineAnnotationSession::TaskState::Running) {
        // Nothing was committed (the persist refuses while a solve runs).
        return;
    }
    if (startCommittedGoalSolve(session, changedGapOwners)) {
        // The goal re-solve re-traces the tails as well.
        return;
    }
    if (vc3d::line_annotation::openTailPolicyForControls(session.controlPoints) != before) {
        refreshTailsAfterTailPolicyChange(session, false);
    }
}

void LineAnnotationController::handleTailConfigChanged(const std::string& surfaceName)
{
    auto* pane = paneForSurface(surfaceName);
    if (!pane || !pane->session) {
        return;
    }
    auto& session = *pane->session;
    // An armed rollback snapshot was solved with the old distance: a later
    // restore must not land as optimized.
    if (session.controlPointCollapseRollback || session.controlPointsBeforeModeChange) {
        session.rollbackInvalidatesOptimization = true;
    }
    refreshTailsAfterTailPolicyChange(session, true);
}

void LineAnnotationController::disarmRollbackSnapshots(LineAnnotationSession& session)
{
    session.controlPointCollapseRollback.reset();
    session.controlPointsBeforeModeChange.reset();
    session.rollbackInvalidatesOptimization = false;
}

void LineAnnotationController::consumeRollbackInvalidation(LineAnnotationSession& session)
{
    if (!session.rollbackInvalidatesOptimization) {
        return;
    }
    session.rollbackInvalidatesOptimization = false;
    setSessionOptimizationState(session, SessionOptimizationState::Unoptimized);
}

void LineAnnotationController::handleGeneratedSpanSetGap(
    const std::string& surfaceName,
    size_t firstControlPointIndex,
    size_t secondControlPointIndex,
    bool enabled)
{
    auto* pane = paneForSurface(surfaceName);
    if (!pane || !pane->session) {
        return;
    }
    auto& session = *pane->session;
    if (firstControlPointIndex != secondControlPointIndex &&
        deferControlEdit(session, {firstControlPointIndex, secondControlPointIndex},
                         [this, surfaceName, enabled](const std::vector<size_t>& at) {
                             handleGeneratedSpanSetGap(surfaceName, at[0], at[1], enabled);
                         }))
        return;
    if (firstControlPointIndex >= session.controlPoints.size() ||
        secondControlPointIndex >= session.controlPoints.size() ||
        firstControlPointIndex == secondControlPointIndex) {
        return;
    }
    if (!spanControlsStillAdjacent(session, firstControlPointIndex, secondControlPointIndex)) {
        showError(tr("The span changed while the menu was open; open it again."),
                  session.suppressErrorDialogs);
        return;
    }
    const std::array<size_t, 2> ends{firstControlPointIndex, secondControlPointIndex};
    const auto ownersOf = [](const std::vector<std::pair<size_t, size_t>>& spans) {
        std::vector<size_t> owners;
        for (const auto& span : spans) {
            owners.push_back(span.first);
        }
        return owners;
    };
    const auto spansBefore = vc3d::line_annotation::gapSpansForControls(session.controlPoints);
    const std::vector<size_t> gapsBefore = ownersOf(spansBefore);
    // Whatever this menu action commits is re-solved on EVERY exit path:
    // the first end's tag can form a gap with a neighbour (its goal is saved
    // with the tag) even when the second end's save is then refused, and
    // the tail policy can change without any goal change (the far end is an
    // end control).
    std::vector<size_t> changedGapOwners;
    const auto collect = [&changedGapOwners](const std::vector<size_t>& owners) {
        changedGapOwners.insert(changedGapOwners.end(), owners.begin(), owners.end());
    };
    const auto policyBefore = vc3d::line_annotation::openTailPolicyForControls(session.controlPoints);
    const auto finish = qScopeGuard([this, surfaceName, &changedGapOwners, policyBefore]() {
        finishBreakEdit(surfaceName, changedGapOwners, policyBefore);
    });
    const QString pendingMessage = tr("A line optimization is pending; wait for it to finish "
                                      "before changing the gap.");
    // Both ends are stored by one save: every end but the last is applied
    // to the session only (held), the last one's save carries them all. An
    // exit before that save stores what was held; if the save cannot be
    // made, the held ends are taken back with it and nothing is re-solved.
    // One such action at a time: a warning inside it is modal, and a queued
    // edit drained from that loop would share (and reset) what is held here.
    // The drain waits for this action and is scheduled again when it ends.
    if (_gapEditActive) return;
    _gapEditActive = true;
    _heldControlEdits.reset();
    _heldControlEditsReverted = false;
    const auto storeHeld = qScopeGuard([this, surfaceName, &changedGapOwners]() {
        _holdControlEditSave = false;
        if (!flushHeldControlEdits(surfaceName) || _heldControlEditsReverted) changedGapOwners.clear();
        _heldControlEditsReverted = false;
        _gapEditActive = false;
        scheduleDeferredControlEdits();
    });
    const auto tagEnds = [&](const std::vector<size_t>& todo, bool tagged) {
        for (size_t i = 0; i < todo.size(); ++i) {
            std::vector<size_t> owners;
            _holdControlEditSave = i + 1 < todo.size();
            const bool ok = setControlPointTagAndPersist(surfaceName, todo[i], vc3d::line_annotation::kBreakTag,
                                                         tagged, pendingMessage, &owners);
            _holdControlEditSave = false;
            if (!ok) return;
            collect(owners);
        }
    };
    if (enabled) {
        // Both ends become breaks. A break at or immediately next to a
        // kollesis termination is refused altogether.
        // Every refusal is decided for BOTH ends before either is tagged and
        // saved, so a refused gap never persists half of itself.
        for (const size_t end : ends) {
            if (breakRefusedNearKollesis(session, end)) {
                showError(tr("Cannot make this span a gap: a break at or next to a kollesis "
                             "termination is not allowed."),
                          session.suppressErrorDialogs);
                return;
            }
            if (controlPointTagConflictsAcrossPanes(session, end, vc3d::line_annotation::kBreakTag)) {
                showError(tr("Cannot make this span a gap: an end already carries the other tag "
                             "(kollesis termination), possibly in another view of this fiber."),
                          session.suppressErrorDialogs);
                return;
            }
        }
        std::vector<size_t> todo;
        for (const size_t end : ends) {
            if (!vc3d::line_annotation::hasControlPointTag(session.controlPoints[end].tags,
                                                           vc3d::line_annotation::kBreakTag)) {
                todo.push_back(end);
            }
        }
        tagEnds(todo, true);
    } else {
        // Remove the break only from ends no other gap span depends on.
        std::vector<size_t> todo;
        for (const size_t end : ends) {
            bool needed = false;
            for (const auto& span : spansBefore) {
                const bool thisSpan =
                    (span.first == firstControlPointIndex && span.second == secondControlPointIndex) ||
                    (span.first == secondControlPointIndex && span.second == firstControlPointIndex);
                if (!thisSpan && (span.first == end || span.second == end)) {
                    needed = true;
                }
            }
            if (needed ||
                !vc3d::line_annotation::hasControlPointTag(session.controlPoints[end].tags,
                                                           vc3d::line_annotation::kBreakTag)) {
                continue;
            }
            todo.push_back(end);
        }
        tagEnds(todo, false);
    }
}

void LineAnnotationController::handleGeneratedSpanSetDamaged(
    const std::string& surfaceName,
    size_t firstControlPointIndex,
    size_t secondControlPointIndex,
    bool enabled)
{
    auto* pane = paneForSurface(surfaceName);
    if (!pane || !pane->session) {
        return;
    }
    auto& session = *pane->session;
    if (firstControlPointIndex != secondControlPointIndex &&
        deferControlEdit(session, {firstControlPointIndex, secondControlPointIndex},
                         [this, surfaceName, enabled](const std::vector<size_t>& at) {
                             handleGeneratedSpanSetDamaged(surfaceName, at[0], at[1], enabled);
                         }))
        return;
    if (firstControlPointIndex >= session.controlPoints.size() ||
        secondControlPointIndex >= session.controlPoints.size() ||
        firstControlPointIndex == secondControlPointIndex) {
        return;
    }
    if (!spanControlsStillAdjacent(session, firstControlPointIndex, secondControlPointIndex)) {
        showError(tr("The span changed while the menu was open; open it again."),
                  session.suppressErrorDialogs);
        return;
    }
    // The span's descriptor lives on its lower-position control.
    const size_t owner =
        session.controlPoints[firstControlPointIndex].linePosition <=
                session.controlPoints[secondControlPointIndex].linePosition
            ? firstControlPointIndex
            : secondControlPointIndex;
    if (enabled && vc3d::line_annotation::spanIsGap(session.controlPoints[owner].segmentToNext)) {
        showError(tr("A gap span cannot be marked damaged."), session.suppressErrorDialogs);
        return;
    }
    // A manual-mode edit can leave a new span without a descriptor until the
    // next save back-fills it; this owner does own a span (it is the lower
    // end of one), so give it the default descriptor here. The peer mirror
    // stays a no-op on controls without one (a peer's final control).
    if (enabled && !session.controlPoints[owner].segmentToNext) {
        auto& metadata = session.controlPoints[owner].segmentToNext;
        metadata.emplace();
        metadata->interpMode = vc3d::line_annotation::SegmentInterpolationMode::Lasagna;
        metadata->message = "lasagna";
    }
    applyControlPointEditAndPersist(
        surfaceName,
        owner,
        tr("A line optimization is pending; wait for it to finish before changing the "
           "damaged tag."),
        [enabled](vc3d::line_annotation::LineControlPoint& control) {
            return vc3d::line_annotation::setSpanTag(
                control.segmentToNext, vc3d::line_annotation::kDamagedSpanTag, enabled);
        });
}

void LineAnnotationController::handleGeneratedControlPointSetKollesisTermination(
    const std::string& surfaceName,
    size_t controlPointIndex,
    bool enabled)
{
    auto* pane = paneForSurface(surfaceName);
    if (!pane || !pane->session) {
        return;
    }
    auto& session = *pane->session;
    if (deferControlEdit(session, {controlPointIndex}, [this, surfaceName, enabled](const std::vector<size_t>& at) {
            handleGeneratedControlPointSetKollesisTermination(surfaceName, at[0], enabled);
        }))
        return;
    // A kollesis end's tail is a short ray: refreshed on every exit path.
    const auto policyBefore = vc3d::line_annotation::openTailPolicyForControls(session.controlPoints);
    const auto tailRefresh = qScopeGuard([this, surfaceName, policyBefore]() {
        refreshTailsIfPolicyChanged(surfaceName, policyBefore);
    });
    // One or the other: a break point cannot also be a termination. Removing
    // the tag is always allowed, so a point that somehow carries both (an
    // edited file) can be repaired from either menu item.
    if (enabled && controlPointIndex < session.controlPoints.size() &&
        vc3d::line_annotation::hasControlPointTag(
            session.controlPoints[controlPointIndex].tags, vc3d::line_annotation::kBreakTag)) {
        showError(tr("Cannot tag a break point as a kollesis termination; remove the break first."),
                  session.suppressErrorDialogs);
        return;
    }
    setControlPointTagAndPersist(
        surfaceName,
        controlPointIndex,
        vc3d::line_annotation::kKollesisTerminationTag,
        enabled,
        tr("A line optimization is pending; wait for it to finish before "
           "changing the kollesis termination."));
}

std::vector<LineAnnotationController::StoredControlSummary> LineAnnotationController::storedControlSummaries(uint64_t fiberId) const
{
    std::vector<StoredControlSummary> result;
    const auto stored = readStoredFiber(fiberId, true);
    if (!stored) return result;
    for (size_t i = 0; i < stored->controlPoints.size(); ++i) {
        const auto& cp = stored->controlPoints[i];
        result.push_back({i, cp.storeId});
    }
    return result;
}

std::optional<LineAnnotationController::StoredLineArcs> LineAnnotationController::storedLineArcs(uint64_t fiberId) const
{
    const auto stored = readStoredFiber(fiberId, true);
    if (!stored || stored->linePoints.size() < 2) return std::nullopt;
    // Arcs are measured on the annotated line, from the first control point:
    // a tail is not fiber and no arc ever names a point of one.
    const auto range = vc3d::fiber_line::annotatedLineRange(
        stored->linePoints, vc3d::line_annotation::storedControlPointPositions(stored->controlPoints));
    if (range.end <= range.begin + 1) return std::nullopt;
    StoredLineArcs arcs;
    arcs.begin = range.begin;
    arcs.points.assign(stored->linePoints.begin() + std::ptrdiff_t(range.begin),
                       stored->linePoints.begin() + std::ptrdiff_t(range.end));
    arcs.walked.assign(arcs.points.size(), 0.0);
    for (size_t i = 1; i < arcs.points.size(); ++i)
        arcs.walked[i] = arcs.walked[i - 1] + cv::norm(arcs.points[i] - arcs.points[i - 1]);
    return arcs;
}

std::optional<double> LineAnnotationController::StoredLineArcs::position(double arc, double frameLength) const
{
    if (!std::isfinite(arc) || arc < 0.0 || walked.size() < 2) return std::nullopt;
    // An arc stated in another frame (a solve's) is brought into this one by
    // the ratio of the fiber's annotated length in the two.
    if (frameLength > 0.0) arc *= walked.back() / frameLength;
    // The first line point at or past the arc: the arc lies between it and
    // the one before, exactly.
    const auto at = std::lower_bound(walked.begin() + 1, walked.end(), arc);
    if (at != walked.end()) {
        const size_t i = size_t(at - walked.begin());
        const double step = walked[i] - walked[i - 1];
        return double(begin + i - 1) + (step > 0.0 ? (arc - walked[i - 1]) / step : 0.0);
    }
    // Past the last control point (beyond rounding): refused, never clamped.
    if (arc <= walked.back() + 1e-6 * std::max(1.0, walked.back())) return double(begin + walked.size() - 1);
    return std::nullopt;
}

std::optional<cv::Vec3f> LineAnnotationController::StoredLineArcs::point(double arc, double frameLength) const
{
    const auto at = position(arc, frameLength);
    if (!at) return std::nullopt;
    const auto index = std::lround(*at) - std::ptrdiff_t(begin);
    if (index < 0 || size_t(index) >= points.size()) return std::nullopt;
    return cv::Vec3f(points[size_t(index)]);
}

std::optional<cv::Vec3f> LineAnnotationController::storedLinePointAtArc(uint64_t fiberId, double arc,
                                                                        double frameLength) const
{
    const auto arcs = storedLineArcs(fiberId);
    return arcs ? arcs->point(arc, frameLength) : std::nullopt;
}

std::optional<int> LineAnnotationController::storedLineIndexAtArc(uint64_t fiberId, double arc,
                                                                 double frameLength) const
{
    const auto position = storedLinePositionAtArc(fiberId, arc, frameLength);
    if (!position) return std::nullopt;
    return int(std::lround(*position));
}

std::optional<double> LineAnnotationController::storedLinePositionAtArc(uint64_t fiberId, double arc,
                                                                        double frameLength) const
{
    const auto arcs = storedLineArcs(fiberId);
    return arcs ? arcs->position(arc, frameLength) : std::nullopt;
}

void LineAnnotationController::handleGeneratedControlPointSetBreak(
    const std::string& surfaceName,
    size_t controlPointIndex,
    bool enabled)
{
    auto* pane = paneForSurface(surfaceName);
    if (!pane || !pane->session) {
        return;
    }
    auto& session = *pane->session;
    if (deferControlEdit(session, {controlPointIndex}, [this, surfaceName, enabled](const std::vector<size_t>& at) {
            handleGeneratedControlPointSetBreak(surfaceName, at[0], enabled);
        }))
        return;
    // The gap spans this toggle forms or dissolves (both endpoints,
    // neighbours in line order, breaks) take their goal with the tag, in the
    // persist; they are re-solved, else a lone end break's ray tail is
    // refreshed, on every exit path.
    std::vector<size_t> changedGapOwners;
    const auto policyBefore = vc3d::line_annotation::openTailPolicyForControls(session.controlPoints);
    const auto finish = qScopeGuard([this, surfaceName, &changedGapOwners, policyBefore]() {
        finishBreakEdit(surfaceName, changedGapOwners, policyBefore);
    });
    if (enabled && breakRefusedNearKollesis(session, controlPointIndex)) {
        showError(tr("Cannot tag this point as a break: a break at or next to a kollesis "
                     "termination is not allowed."),
                  session.suppressErrorDialogs);
        return;
    }
    (void)setControlPointTagAndPersist(
        surfaceName,
        controlPointIndex,
        vc3d::line_annotation::kBreakTag,
        enabled,
        tr("A line optimization is pending; wait for it to finish before "
           "changing the break."),
        &changedGapOwners);
}

void LineAnnotationController::handleGeneratedSegmentInterpolationGoal(
    const std::string& surfaceName,
    size_t firstControlPointIndex,
    size_t secondControlPointIndex,
    const std::string& goalValue)
{
    auto* pane = paneForSurface(surfaceName);
    if (!pane || !pane->session)
        return;
    auto& session = *pane->session;
    if (firstControlPointIndex >= session.controlPoints.size() ||
        secondControlPointIndex >= session.controlPoints.size() ||
        firstControlPointIndex == secondControlPointIndex ||
        session.optimizedLine.points.size() < 2) {
        showError(tr("Interpolation goal received an invalid CP span."),
                  session.suppressErrorDialogs);
        return;
    }

    vc3d::line_annotation::SegmentInterpolationGoal goal;
    try {
        goal = vc3d::line_annotation::segmentInterpolationGoalFromString(goalValue);
    } catch (const std::exception& ex) {
        showError(tr("Invalid interpolation goal: %1")
                      .arg(QString::fromStdString(ex.what())),
                  session.suppressErrorDialogs);
        return;
    }
    const size_t owner =
        session.controlPoints[firstControlPointIndex].linePosition <=
                session.controlPoints[secondControlPointIndex].linePosition
            ? firstControlPointIndex
            : secondControlPointIndex;
    applySegmentInterpolationGoals(session, std::vector<size_t>{owner}, goal);
}

bool LineAnnotationController::applySegmentInterpolationGoals(
    LineAnnotationSession& session,
    const std::vector<size_t>& owners,
    vc3d::line_annotation::SegmentInterpolationGoal goal)
{
    if (session.taskState == LineAnnotationSession::TaskState::Running) {
        showError(tr("Line optimization is already running."),
                  session.suppressErrorDialogs);
        return false;
    }
    // Owners are indices into session.controlPoints, whose descriptors hold
    // the goals; the solver's dirty spans are their ranks in line order
    // (lineOrderSpanRanks), and an owner counts only with a successor.
    std::vector<size_t> changed;
    for (const size_t owner : owners) {
        if (owner >= session.controlPoints.size() ||
            vc3d::line_annotation::lineOrderSpanRanks(session.controlPoints, {owner}).empty()) {
            continue;
        }
        const auto& metadata = session.controlPoints[owner].segmentToNext;
        if (!metadata || metadata->interpGoal != goal) {
            changed.push_back(owner);
        }
    }
    if (changed.empty()) {
        return false;
    }
    if (!ensureDatasetForSession(session))
        return false;

    const bool interiorOptimized =
        session.optimizationState == SessionOptimizationState::Optimized &&
        !session.solveQueue.hasPending();
    // A menu choice: rolled back with the geometry when the solve fails.
    session.controlPointsBeforeModeChange = session.controlPoints;
    for (const size_t owner : changed) {
        auto& metadata = session.controlPoints[owner].segmentToNext;
        if (!metadata) {
            metadata.emplace();
            metadata->interpMode =
                vc3d::line_annotation::SegmentInterpolationMode::Lasagna;
            metadata->message = "lasagna";
        }
        metadata->interpGoal = goal;
    }
    return launchGoalSolve(session,
                           vc3d::line_annotation::lineOrderSpanRanks(session.controlPoints, changed),
                           interiorOptimized,
                           false);
}

bool LineAnnotationController::launchGoalSolve(
    LineAnnotationSession& session,
    const std::vector<size_t>& dirtyRanks,
    bool interiorOptimized,
    bool owedOnFailure)
{
    session.optimizedLineBeforeModeChange = session.optimizedLine;
    session.branchesBeforeModeChange = session.branches;
    // A dirty-span solve certifies the rest of the interior as it stands:
    // only from an optimized interior with nothing owed (interiorOptimized,
    // read by the caller before any state change). Otherwise (an incomplete
    // landing whose successor failed, provisional spans, queued work) the
    // goal change solves the whole line.
    setSessionOptimizationState(session, SessionOptimizationState::Unoptimized);
    startFiberModeOptimization(session, true,
                               interiorOptimized ? std::optional(dirtyRanks) : std::nullopt);
    if (session.taskState != LineAnnotationSession::TaskState::Running) {
        session.controlPoints = std::move(*session.controlPointsBeforeModeChange);
        session.controlPointsBeforeModeChange.reset();
        if (session.optimizedLineBeforeModeChange) {
            session.optimizedLine = std::move(*session.optimizedLineBeforeModeChange);
            ++session.lineRevision;
            session.optimizedLineBeforeModeChange.reset();
        }
        if (session.branchesBeforeModeChange) {
            session.branches = std::move(*session.branchesBeforeModeChange);
            session.branchesBeforeModeChange.reset();
        }
        consumeRollbackInvalidation(session);
        if (owedOnFailure) {
            // Committed goals with unsolved spans: see startCommittedGoalSolve.
            session.solveQueue.addPending({}, true);
        }
        return false;
    }
    return true;
}

bool LineAnnotationController::needsFinalOptimization(const LineAnnotationSession& session) const
{
    return session.optimizationState != SessionOptimizationState::Optimized &&
           !session.optimizedLine.points.empty() &&
           !session.controlPoints.empty();
}

void LineAnnotationController::refreshSessionOptimizationStatus(
    const LineAnnotationSession& session)
{
    auto* pane = paneForSurface(session.surfaceName);
    if (pane && pane->dialog) {
        pane->dialog->setOptimizationStatus(
            session.optimizationState == SessionOptimizationState::Optimized);
    }
}

void LineAnnotationController::setSessionOptimizationState(
    LineAnnotationSession& session,
    SessionOptimizationState state)
{
    session.optimizationState = state;
    refreshSessionOptimizationStatus(session);
}

void LineAnnotationController::syncDialogLineSolveActivity(const LineAnnotationSession& session)
{
    auto* pane = paneForSurface(session.surfaceName);
    if (pane && pane->dialog) {
        pane->dialog->setLineSolveActivity(
            session.taskState == LineAnnotationSession::TaskState::Running,
            session.solveQueue.hasPending() || session.detachedPendingWork ||
                hasDeferredWork(session.surfaceName));
    }
}

bool LineAnnotationController::applyOptimizationTaskResult(LineAnnotationSession& session,
                                                           OptimizationTaskResult task,
                                                           bool updateGeneratedViews,
                                                           SessionOptimizationState resultOptimizationState,
                                                           const std::string& eventOverride,
                                                           bool fireSuccessCallback,
                                                           bool allowFiberSave)
{
    applyFocusBoundsToOptimizationTask(task);
    if (!task.ok) {
        session.taskState = LineAnnotationSession::TaskState::Failed;
        session.error = task.error;
        showError(tr("Line optimization failed: %1")
                      .arg(QString::fromStdString(task.error)),
                  session.suppressErrorDialogs);
        return false;
    }
    auto* pane = paneForSurface(session.surfaceName);
    const cv::Vec3d previousSeedPoint = session.seedPoint;
    const fs::path previousManifestPath = session.selectedManifestPath;
    const bool previousLineWasOptimized = session.lineWasOptimized;
    const double previousFocusedLinePosition = session.focusedLinePosition;
    vc::lasagna::LineModel previousLine = session.optimizedLine;
    session.taskState = LineAnnotationSession::TaskState::Succeeded;
    session.lineWasOptimized = true;
    session.seedPoint = task.seedPoint;
    session.selectedManifestPath = task.manifestPath;
    session.optimizationReport = task.result.report;
    session.optimizedLine = std::move(task.result.line);
    ++session.lineRevision;
    const std::vector<vc3d::line_annotation::LineControlPoint> branchRemapControls = session.controlPoints;
    const std::vector<FiberBranchRef> branchRemapBranches = session.branches;
    // Per-point tags are session state the optimizer never touches, and a
    // toggle made on this fiber from another pane while the task ran was
    // propagated into session.controlPoints, not into the task's snapshot.
    // The live session is the authority: re-apply its tags by point.
    // One-to-one by position: each live control donates its tags to at most
    // one result control, so coincident points (should the geometry ever
    // carry any) cannot all inherit the first match. The donor is the NEAREST
    // undonated control within tolerance, not the first: two distinct
    // controls within tolerance of each other (a line revisiting its own
    // coordinates) must each keep their own tags, or a break could land on
    // its neighbour after the re-solve the toggle itself starts.
    {
        std::vector<bool> donated(branchRemapControls.size(), false);
        for (auto& control : task.controlPoints) {
            size_t best = std::numeric_limits<size_t>::max();
            double bestDistance = std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < branchRemapControls.size(); ++i) {
                if (donated[i] ||
                    !pointsApproximatelyEqual(branchRemapControls[i].volumePoint,
                                              control.volumePoint)) {
                    continue;
                }
                const double distance =
                    cv::norm(branchRemapControls[i].volumePoint - control.volumePoint);
                if (distance < bestDistance) {
                    bestDistance = distance;
                    best = i;
                }
            }
            if (best != std::numeric_limits<size_t>::max()) {
                control.tags = branchRemapControls[best].tags;
                // Span tags likewise: a damaged toggle mirrored in during the
                // solve exists only on the live control's descriptor.
                if (control.segmentToNext && branchRemapControls[best].segmentToNext) {
                    control.segmentToNext->tags = branchRemapControls[best].segmentToNext->tags;
                }
                control.displayNormal = branchRemapControls[best].displayNormal;
                control.direction = branchRemapControls[best].direction;
                control.displayNormalSource = branchRemapControls[best].displayNormalSource;
                // A save installed during the solve gave the live control its
                // stored identity; the task's copy predates it.
                if (control.storeId < 0) control.storeId = branchRemapControls[best].storeId;
                // Likewise its session identity, when it was assigned (an
                // overlay refresh, a queued tag edit) after the snapshot.
                if (control.identity == 0) control.identity = branchRemapControls[best].identity;
                donated[best] = true;
            }
        }
    }
    session.controlPoints = std::move(task.controlPoints);
    // Tags were re-attached from the live session; the span tags follow them
    // (a toggle mirrored in during the solve is not in the task's snapshot).
    vc3d::line_annotation::syncGapSpanTags(session.controlPoints);
    // Only the session-local remap before the generated views are rebuilt:
    // materializeGeneratedViews reads session.branches for the link markers,
    // but it can still fail and roll this session back, so the peer-fiber
    // phases of the sync must wait until it has succeeded — they mutate
    // other sessions, which the rollback cannot restore.
    remapBranchControlPointIndices(
        branchRemapControls, session.controlPoints, session.branches);
    // The solver reports each control's exact line index; trust it when the
    // named vertex really is the control's position (it always should be -
    // spans are pinned through the control points). Only a mismatch falls
    // back to the old O(controls x linePoints) nearest-point scan, which on
    // long fibers was a measurable slice of every landing.
    const auto solverIndexTrusted =
        [&session](const vc3d::line_annotation::LineControlPoint& control) {
            if (control.optimizedIndex < 0 ||
                control.optimizedIndex >=
                    static_cast<int>(session.optimizedLine.points.size())) {
                return false;
            }
            const cv::Vec3d delta =
                session.optimizedLine.points[static_cast<size_t>(
                                                 control.optimizedIndex)]
                    .position -
                control.volumePoint;
            // Same tolerance as the loader's exact-membership scan
            // (kControlPointMatchEpsilon = 1e-8, squared here): an index may
            // only be trusted if the fiber it produces would reload.
            return delta.dot(delta) <= 1.0e-16;
        };
    const bool solverIndicesTrusted =
        std::all_of(session.controlPoints.begin(),
                    session.controlPoints.end(),
                    solverIndexTrusted);
    bool membershipViolated = false;
    for (auto& control : session.controlPoints) {
        double bestDistance = std::numeric_limits<double>::infinity();
        int bestIndex = -1;
        if (solverIndicesTrusted) {
            bestIndex = control.optimizedIndex;
        } else {
            for (size_t i = 0; i < session.optimizedLine.points.size(); ++i) {
                const cv::Vec3d delta = session.optimizedLine.points[i].position - control.volumePoint;
                const double distance = std::sqrt(delta.dot(delta));
                if (distance < bestDistance) {
                    bestDistance = distance;
                    bestIndex = static_cast<int>(i);
                }
            }
            // The nearest vertex must actually BE the control (the loader's
            // exact-membership tolerance): a solved line whose vertices only
            // pass near a control would otherwise be marked optimized and
            // then rejected by the save guard, wedging the session in a
            // state that can never save. Reject the result instead.
            if (bestIndex >= 0 && bestDistance > 1.0e-8) {
                membershipViolated = true;
            }
        }
        if (bestIndex >= 0) {
            const cv::Vec3d controlVolumePoint = control.volumePoint;
            control.optimizedIndex = bestIndex;
            control.linePosition = static_cast<double>(bestIndex);
            const bool matchesFocusedControl = session.focusedControlPoint.has_value() &&
                std::sqrt((controlVolumePoint - *session.focusedControlPoint).dot(
                    controlVolumePoint - *session.focusedControlPoint)) <= 1.0e-6;
            if (std::abs(session.focusedLinePosition - control.linePosition) <= 0.5 ||
                matchesFocusedControl) {
                session.focusedLinePosition = control.linePosition;
            }
        }
        if (control.isSeed) {
            session.seedPoint = control.volumePoint;
        }
    }

    // The nearest-point remap above can in principle land two controls on the
    // same line index or out of order when the solved line moved far from the
    // controls. Every consumer of control indices (span metadata, split/merge,
    // the loader's ordered-subset contract) assumes strict ordering, so a
    // violation must fail the task instead of being applied silently.
    for (size_t index = 1; !membershipViolated && index < session.controlPoints.size(); ++index) {
        if (session.controlPoints[index].optimizedIndex <=
            session.controlPoints[index - 1].optimizedIndex) {
            membershipViolated = true;
        }
    }
    {
        if (membershipViolated) {
            session.controlPoints = branchRemapControls;
            session.branches = branchRemapBranches;
            session.optimizedLine = std::move(previousLine);
            ++session.lineRevision;
            session.seedPoint = previousSeedPoint;
            session.selectedManifestPath = previousManifestPath;
            session.lineWasOptimized = previousLineWasOptimized;
            // The remap loop above may have moved the focus onto the line
            // being rejected; restore it with the rest of the session.
            session.focusedLinePosition = previousFocusedLinePosition;
            session.taskState = LineAnnotationSession::TaskState::Failed;
            session.error =
                "optimized line no longer passes exactly through the control points in order";
            showError(tr("Line optimization failed: control points no longer "
                         "resolve exactly on the line in order."),
                      session.suppressErrorDialogs);
            return false;
        }
    }

    const std::string eventName = eventOverride.empty() ? task.eventName : eventOverride;
    setSessionOptimizationState(session, resultOptimizationState);

    const std::string resultEvent = eventName.empty()
        ? "optimization_result"
        : eventName + "_result";
    writeLineDebugJson(resultEvent,
                       session.controlPoints,
                       session.optimizedLine,
                       &session.optimizationReport);
    if (updateGeneratedViews && !session.suppressGeneratedViews) {
        const bool materialized = materializeGeneratedViews(session);
        if (!materialized) {
            session.taskState = LineAnnotationSession::TaskState::Failed;
            return false;
        }
    }
    if (session.controlPointCollapseRollback && session.fiberId != 0 &&
        session.fiberMetricsMatchStoredFiber) {
        session.fiberMetricsMatchStoredFiber = false;
        invalidateFiberAlignmentMetrics(session.fiberId, true);
    }
    // Past the last failure exit: complete the deferred reciprocal cleanup
    // and endpoint refresh on linked fibers (the session-local remap already
    // ran before the views were rebuilt).
    const BranchMetadataSyncResult branchSync =
        syncLinkedBranchMetadataAfterFiberModification(
            session, nullptr, &branchRemapBranches);
    scheduleBranchMetadataSaves(branchSync.affectedFiberIds, session.fiberId, true);
    refreshBranchLineViews(session.fiberId);

    if (session.restoreFiberOptimizationModeOnFailure) {
        // Only the toolbar interpolation-mode switch sets that flag, and it is
        // still true while this (successful) result is applied: the whole line
        // was re-optimized under the new mode, so the human 'reviewed' verdict
        // no longer covers the geometry. Placed after the last failure exit so
        // rollback paths never see the strip flag set.
        session.stripReviewedTagOnSave = true;
    }

    if (updateGeneratedViews && session.deferShowUntilGenerated && pane && pane->dialog &&
        !pane->dialog->isVisible()) {
        emit lineAnnotationWorkspaceRequested(pane->dialog, tr("Line Annotation"));
        pane->dialog->showWithSavedGeometry();
        pane->dialog->raise();
        pane->dialog->activateWindow();
    }

    const double prefetchPrepMs = session.optimizationReport.normalMaterializeMs;
    Logger()->info("Line annotation Lasagna stage timing: event={} prefetch_prep_ms={:.3f} ceres_solve_ms={:.3f} overall_ms={:.3f} points={} iterations={} residuals={} converged={} prefetch_calls={}",
                   resultEvent,
                   prefetchPrepMs,
                   session.optimizationReport.ceresSolveMs,
                   session.optimizationReport.totalMs,
                   session.optimizedLine.points.size(),
                   session.optimizationReport.iterations,
                   session.optimizationReport.residuals,
                   session.optimizationReport.converged,
                   session.optimizationReport.normalPrefetchCalls);
    if (allowFiberSave && pane && !session.suppressFiberSave &&
        session.taskState == LineAnnotationSession::TaskState::Succeeded &&
        !session.optimizedLine.points.empty() &&
        !session.controlPoints.empty()) {
        // Debounced: consecutive landings coalesce into one save (with its
        // no-op probe, all-fiber summary rebuild, and linked-fiber sync)
        // instead of paying that tail on the GUI thread per landing.
        scheduleSessionAutoSave(session, true);
    }
    auto callback = fireSuccessCallback ? session.optimizationSucceededCallback : nullptr;
    if (callback) {
        callback(session);
    }
    return true;
}

bool LineAnnotationController::ensureSessionSolveBackends(
    LineAnnotationSession& session,
    const std::function<bool()>& stillValid,
    bool* solveAsLasagna)
{
    if (solveAsLasagna) {
        *solveAsLasagna = false;
    }
    // Every backend a fiber-mode solve of this session can need, resolved
    // before the solve: the Lasagna dataset (normals), and for a fiber that
    // traces, the fiber-follow service or the inference dataset. Each of
    // these can yield (a picker, the service start); `stillValid` is checked
    // by the helpers right after their yield and here after each returns,
    // before the next one touches controller state.
    if (!ensureDatasetForSession(session, true, stillValid)) {
        return false;
    }
    if (stillValid && !stillValid()) {
        return false;
    }
    if (!session.normalSampler && !session.modelOnly) {
        showError(tr("Could not run final line optimization: no normal source is loaded."),
                  session.suppressErrorDialogs);
        return false;
    }
    // Every session solves through the fiber-mode solver, a single control
    // too (its branch regenerates the line from the control, so the open
    // tails follow the current tail policy).
    if (session.controlPoints.empty()) {
        return true;
    }
    const bool needsTrace = session.fiberOptimizationMode ==
            vc3d::line_annotation::FiberOptimizationMode::NativeFiberTrace3d ||
        std::any_of(session.controlPoints.begin(), session.controlPoints.end(),
                    [](const auto& control) {
                        return control.segmentToNext &&
                            control.segmentToNext->interpGoal ==
                                vc3d::line_annotation::SegmentInterpolationGoal::Trace;
                    });
    // A single control whose both tails are rays traces nothing, so the
    // trace inputs are not needed for it. The model service is always
    // ensured for a model session: its request installs the callbacks the
    // solver requires whatever the tails do.
    const bool rayOnly = vc3d::line_annotation::singleControlRayOnly(session.controlPoints);
    if (needsTrace && (session.modelOnly || (fiberFollowEnabled() && !rayOnly))) {
        auto* pane = paneForSurface(session.surfaceName);
        if (!ensureFiberFollowService(session.suppressErrorDialogs,
                                      pane ? pane->dialog.data() : nullptr, stillValid))
            return false;
        if (stillValid && !stillValid()) {
            return false;
        }
    } else if (needsTrace && !rayOnly && solveAsLasagna && session.controlPoints.size() == 1 &&
               (!session.fiberPredictionField || !session.traceNormalSampler)) {
        // A seed placed without an inference dataset (VC3D allows that; the
        // seed itself was a Lasagna line). The synchronous save/close path
        // never opened a dataset picker for one control and must not start
        // to: this one solve runs as Lasagna (tails grown or rays); the
        // session's persisted optimization mode is untouched. Only a caller
        // that can take that decision (the finalizer, with the
        // out-parameter) gets it; any other (the auto-link's pre-placement
        // check of a one-control fiber) ensures the trace inputs below, as
        // it always did.
        *solveAsLasagna = true;
        Logger()->info(
            "Line annotation finalize: single control without trace inputs, "
            "solving its tails as Lasagna");
    } else if (needsTrace && !rayOnly) {
        if (!ensureFiberInferenceDatasetForSession(session, stillValid)) {
            return false;
        }
        if (stillValid && !stillValid()) {
            return false;
        }
        if (!session.fiberPredictionField || !session.traceNormalSampler) {
            return false;
        }
    }
    return true;
}

LineAnnotationController::OptimizationTaskResult
LineAnnotationController::runFiberModeSolveSynchronously(
    const LineAnnotationSession& session,
    std::optional<std::vector<size_t>> dirtySegments,
    const std::string& eventName,
    bool solveAsLasagna) const
{
    // The synchronous fiber-mode solve, result only: nothing is applied to
    // the session here (applyOptimizationTaskResult publishes, including the
    // reciprocal sync of linked peers), so a caller can validate the result
    // first. Backends must be resolved (ensureSessionSolveBackends); the
    // solve itself does not process events.
    OptimizationTaskResult task;
    task.manifestPath = session.selectedManifestPath;
    task.eventName = eventName;
    task.seedPoint = session.seedPoint;
    task.focusBoundsBase = _state ? _state->activeFocusBounds() : std::nullopt;
    try {
        auto request = makeFiberModeOptimizationRequest(session, false, std::move(dirtySegments));
        if (solveAsLasagna) {
            request.globalMode = vc3d::line_annotation::FiberOptimizationMode::Lasagna;
        }
        auto optimized =
            vc3d::line_annotation::optimizeFiberWithNativeFallback(std::move(request));
        task.controlPoints = std::move(optimized.controlPoints);
        std::vector<cv::Vec3d> points;
        points.reserve(optimized.optimization.line.points.size());
        for (const auto& point : optimized.optimization.line.points) {
            points.push_back(point.position);
        }
        task.result = std::move(optimized.optimization);
        if (!session.modelOnly)
            task.result.line = lineModelFromPoints(points, session.normalSampler.get());
        task.ok = true;
    } catch (const std::exception& ex) {
        task.error = ex.what();
    } catch (...) {
        task.error = "Unknown fiber-mode finalization error.";
    }
    return task;
}

bool LineAnnotationController::finalizeSessionOptimizationSynchronously(
    LineAnnotationSession& session,
    bool fireSuccessCallback,
    const std::function<bool()>& stillValid)
{
    if (!needsFinalOptimization(session)) {
        return true;
    }
    bool solveAsLasagna = false;
    if (!ensureSessionSolveBackends(session, stillValid, &solveAsLasagna)) {
        return false;
    }

    // Every session finalizes through the fiber-mode solver, a single
    // control too (its branch regenerates the line from the control, so the
    // open tails follow the current tail policy: rays past a lone break or
    // a kollesis end, the ordinary tails once such a tag is removed); the
    // asynchronous solves have always used it for one control as well.
    if (!session.controlPoints.empty()) {
        OptimizationTaskResult task = runFiberModeSolveSynchronously(
            session, std::nullopt, "segment_interpolation_final_full_line_opt", solveAsLasagna);
        if (stillValid && !stillValid()) {
            return false;
        }
        const bool applied = applyOptimizationTaskResult(
            session,
            std::move(task),
            false,
            SessionOptimizationState::Optimized,
            "segment_interpolation_final_full_line_opt",
            fireSuccessCallback);
        if (applied) {
            // This synchronous whole-line solve subsumes any queued request
            // and any armed rollback: leaving one armed would let a LATER
            // failing solve restore state from before work this pass just
            // finalized (the async success path clears the same fields).
            (void)session.solveQueue.takePending();
            disarmRollbackSnapshots(session);
            session.optimizedLineBeforeModeChange.reset();
            session.branchesBeforeModeChange.reset();
            session.restoreFiberOptimizationModeOnFailure = false;
        }
        return applied;
    }
    // Unreachable: needsFinalOptimization requires a control.
    return true;
}

void LineAnnotationController::requestFinalizedClose(const std::string& surfaceName)
{
    auto* pane = paneForSurface(surfaceName);
    if (!pane || !pane->dialog) {
        cleanupSurfaceName(surfaceName);
        return;
    }
    if (!pane->session) {
        closeLineAnnotationDialogAfterFinalization(pane->dialog);
        return;
    }

    if (!pane->session->readOnly &&
        std::any_of(_deferredControlEdits.begin(), _deferredControlEdits.end(),
                    [&](const auto& edit) { return edit.surfaceName == surfaceName; })) {
        // Tag edits queued behind a running save belong to what the close
        // saves: applied now, while the dialog is alive.
        applyDeferredControlEditsNow(surfaceName);
        pane = paneForSurface(surfaceName);
        if (!pane || !pane->dialog || !pane->session) return;
        // Still queued: the line is being solved (or about to be). Closing
        // now would save without them.
        if (std::any_of(_deferredControlEdits.begin(), _deferredControlEdits.end(),
                        [&](const auto& edit) { return edit.surfaceName == surfaceName; })) {
            showError(tr("A tag change is waiting for the line to finish optimizing; close again when it has."),
                      pane->session->suppressErrorDialogs);
            return;
        }
    }
    // A failed save reports through a modal, inside which a reconcile can
    // discard this pane: the session is kept alive, and the pane looked up
    // again, across the calls below.
    const std::shared_ptr<LineAnnotationSession> held = pane->session;
    const auto paneStillHolds = [&] {
        pane = paneForSurface(surfaceName);
        return pane && pane->dialog && pane->session == held;
    };
    auto& session = *held;
    if (session.readOnly) {
        closeLineAnnotationDialogAfterFinalization(pane->dialog);
        return;
    }
    if (session.taskState == LineAnnotationSession::TaskState::Running) {
        showError(tr("Line optimization is already running."),
                  session.suppressErrorDialogs);
        return;
    }
    if (!needsFinalOptimization(session)) {
        closeLineAnnotationDialogAfterFinalization(pane->dialog);
        return;
    }
    if (!finalizeSessionOptimizationSynchronously(session, false) || !paneStillHolds()) {
        return;
    }
    saveSessionAsFiber(session);
    if (!paneStillHolds()) return;
    session.suppressFiberSave = true;
    closeLineAnnotationDialogAfterFinalization(pane->dialog);
}

void LineAnnotationController::startOptimization(LineAnnotationSession& session,
                                                 bool forceFullOptimization,
                                                 int activeStart,
                                                 int activeEnd)
{
    if (session.readOnly || session.controlPoints.empty()) {
        return;
    }
    // Saved off the GUI thread where that is possible: the solve does not
    // wait for it (a failure is reported when that publication ends, and the
    // landing checks the session's pin against the store as always).
    const auto failures = _fiberSaveFailureCount;
    saveSessionAsFiber(session, false, true);
    if (_fiberSaveFailureCount != failures) return;

    if (session.fiberId != 0 && session.fiberMetricsMatchStoredFiber) {
        session.fiberMetricsMatchStoredFiber = false;
        invalidateFiberAlignmentMetrics(session.fiberId, true);
    }
    uint64_t solveEpoch = 0;
    if (!session.solveQueue.beginSolve(solveEpoch)) {
        showError(tr("Line optimization is already running."),
                  session.suppressErrorDialogs);
        return;
    }
    session.runningSolveEpoch = solveEpoch;
    session.runningSolveFullLine = true;
    session.runningSolveDirtySegments.clear();
    // Seed solves are never span-merged (no edit can supersede one).
    session.runningSolveControlMap.reset();
    session.runningSolveEditedSpans.clear();
    session.runningSolveConfigChanged = false;
    // No edit can supersede a seed solve (handleGeneratedControlPoint
    // requires a non-empty line), but teardown and package switches still
    // need a handle to stop it: without one the destructor's waitForDone
    // blocks for the whole solve.
    session.runningSolveCancel = std::make_shared<std::atomic<bool>>(false);
    session.optimizationStateBeforeTask = session.optimizationState;
    session.taskState = LineAnnotationSession::TaskState::Running;
    session.error.clear();
    auto seedIt = std::find_if(session.controlPoints.begin(),
                               session.controlPoints.end(),
                               [](const vc::lasagna::LineControlPoint& control) {
                                   return control.isSeed;
                               });
    if (seedIt == session.controlPoints.end()) {
        session.controlPoints.front().isSeed = true;
        seedIt = session.controlPoints.begin();
    }
    session.seedPoint = seedIt->volumePoint;

    auto* watcher = new QFutureWatcher<OptimizationTaskResult>(this);
    session.watcher = watcher;
    const std::string surfaceName = session.surfaceName;
    std::weak_ptr<LineAnnotationSession> weakSession;
    if (auto* pane = paneForSurface(surfaceName)) {
        weakSession = pane->session;
        if (pane->dialog) {
            pane->dialog->setOptimizationBusy(true);
        }
        syncDialogLineSolveActivity(session);
    }
    const bool localOptimization = !forceFullOptimization &&
        activeStart >= 0 &&
        activeEnd >= activeStart;
    session.pendingOptimizationState = localOptimization
        ? SessionOptimizationState::Incremental
        : SessionOptimizationState::Optimized;
    connect(watcher,
            &QFutureWatcher<OptimizationTaskResult>::finished,
            this,
            [this, surfaceName, watcher, weakSession]() {
                // The watcher lives until its result has landed: a landing
                // during a publication applies after it, and still needs it.
                const auto land = [this, surfaceName, watcher = QPointer(watcher), weakSession] {
                    if (!watcher) return;
                    if (paneForSurface(surfaceName)) {
                        finishOptimization(surfaceName, false);
                    } else if (auto survivor = weakSession.lock()) {
                        // See startFiberModeOptimization: a session that
                        // outlives its pane must not strand its queue Running.
                        (void)watcher->result();
                        survivor->watcher = nullptr;
                        survivor->runningSolveCancel.reset();
                        survivor->taskState = LineAnnotationSession::TaskState::Idle;
                        (void)survivor->solveQueue.finishSolve();
                    }
                    watcher->deleteLater();
                };
                // Also during a background publication: the result is applied
                // to the session at once, its saves follow that publication.
                land();
            });

    const auto manifestPath = session.selectedManifestPath;
    const double workingToBaseScale = session.workingToBaseScale;
    auto controlPoints = session.controlPoints;
    std::vector<cv::Vec3d> initialLinePoints;
    initialLinePoints.reserve(session.optimizedLine.points.size());
    for (const auto& point : session.optimizedLine.points) {
        initialLinePoints.push_back(point.position);
    }
    const cv::Vec3d sourceSliceNormal = session.sourceSliceNormal;
    const InitialDirectionMode directionMode = session.initialDirectionMode;
    const auto* pane = paneForSurface(surfaceName);
    const int initialCenterlineLengthVx = forceFullOptimization && pane && pane->dialog
        ? std::max(2, pane->dialog->extrapolationDistanceVx() * 2)
        : (pane && pane->dialog
               ? pane->dialog->initialCenterlineLengthVx()
               : vc3d::settings::line_annotation::INITIAL_CENTERLINE_LENGTH_VX_DEFAULT);
    auto dataset = session.dataset;
    auto normalSampler = session.normalSampler;
    auto cancelFlag = session.runningSolveCancel;
    const auto focusBoundsBase = _state ? _state->activeFocusBounds()
                                        : std::nullopt;
    const double rayTailDistanceBaseVoxels = static_cast<double>(
        breakExtrapolationDistanceVxForPane(paneForSurface(session.surfaceName)));
    session.runningStorePin = session.storePin;
    watcher->setFuture(QtConcurrent::run(&_lineSolvePool,
                                          [manifestPath,
                                           controlPoints,
                                           initialLinePoints,
                                           sourceSliceNormal,
                                           directionMode,
                                           initialCenterlineLengthVx,
                                           forceFullOptimization,
                                           activeStart,
                                           activeEnd,
                                           workingToBaseScale,
                                           dataset,
                                           normalSampler,
                                           cancelFlag,
                                           focusBoundsBase,
                                           rayTailDistanceBaseVoxels]() mutable {
        OptimizationTaskResult task;
        if (normalSampler) {
            (void)dataset;
            task = optimizeLineWithSampler(manifestPath,
                                           std::move(controlPoints),
                                           std::move(initialLinePoints),
                                           sourceSliceNormal,
                                           directionMode,
                                           initialCenterlineLengthVx,
                                           forceFullOptimization,
                                           activeStart,
                                           activeEnd,
                                           *normalSampler,
                                           rayTailDistanceBaseVoxels,
                                           cancelFlag.get());
        } else {
            task = optimizeLineFromManifest(manifestPath,
                                            workingToBaseScale,
                                            std::move(controlPoints),
                                            std::move(initialLinePoints),
                                            sourceSliceNormal,
                                            directionMode,
                                            initialCenterlineLengthVx,
                                            forceFullOptimization,
                                            activeStart,
                                            activeEnd,
                                            rayTailDistanceBaseVoxels,
                                            cancelFlag.get());
        }
        task.focusBoundsBase = focusBoundsBase;
        return task;
    }));
}

vc3d::line_annotation::FiberModeOptimizationRequest
LineAnnotationController::makeFiberModeOptimizationRequest(
    const LineAnnotationSession& session,
    bool retraceAll,
    std::optional<std::vector<size_t>> dirtySegments,
    bool globalGoalsOnly) const
{
    vc3d::line_annotation::FiberModeOptimizationRequest request;
    request.controlPoints = session.controlPoints;
    request.linePointsBase.reserve(session.optimizedLine.points.size());
    for (const auto& point : session.optimizedLine.points) {
        request.linePointsBase.push_back(point.position);
    }
    request.predictions = session.fiberPredictionField.get();
    request.baseNormalSampler = session.normalSampler.get();
    request.traceNormalSampler = session.traceNormalSampler.get();
    request.traceToBaseScale = session.fiberTraceToBaseScale;
    request.normalManifestLocation = session.selectedLasagnaManifestIdentity;
    request.fiberManifestLocation = session.selectedFiberManifestIdentity;
    request.globalMode = session.fiberOptimizationMode;
    request.retraceAll = retraceAll;
    request.dirtySegments = std::move(dirtySegments);
    request.globalGoalsOnly = globalGoalsOnly;
    request.traceConfig.traceToBaseScale = session.fiberTraceToBaseScale;
    try {
        if (_state && _state->currentVolume()) {
            const double voxelSizeUm = annotationVoxelSizeUm(_state);
            if (voxelSizeUm > 0.0 && std::isfinite(voxelSizeUm)) {
                request.traceConfig.baseVoxelSizeUm = voxelSizeUm;
            }
        }
    } catch (...) {
        request.traceConfig.baseVoxelSizeUm.reset();
    }

    const auto* pane = paneForSurface(session.surfaceName);
    const int extrapolationDistanceVx = pane && pane->dialog
        ? pane->dialog->extrapolationDistanceVx()
        : vc3d::settings::line_annotation::EXTRAPOLATION_DISTANCE_VX_DEFAULT;
    request.extrapolationDistanceBaseVoxels =
        static_cast<double>(extrapolationDistanceVx);
    request.breakExtrapolationDistanceBaseVoxels =
        static_cast<double>(breakExtrapolationDistanceVxForPane(pane));
    request.extrapolationFallbackCallback =
        [modelOnly = session.modelOnly](const vc3d::line_annotation::FiberExtrapolationFallbackDiagnostic& diagnostic) {
            const char* side = diagnostic.side ==
                    vc3d::line_annotation::FiberExtrapolationFallbackDiagnostic::Side::Left
                ? "left"
                : "right";
            Logger()->warn(
                "Line annotation fiber extrapolation: side={} reason={} trace_points={} source={} fallback={}",
                side,
                diagnostic.reason,
                diagnostic.tracePointCount,
                diagnostic.fromException ? "exception" : "trace_result",
                modelOnly ? "none" : "Lasagna");
        };
    const auto discretization = initialLineDiscretization(
        std::max(2, extrapolationDistanceVx * 2));
    request.lasagnaConfig.segmentsPerSide = discretization.segmentsPerSide;
    request.lasagnaConfig.segmentLength = discretization.segmentLength;
    request.lasagnaConfig.straightnessWeight = 0.1;
    request.lasagnaConfig.tangentStraightnessWeight = 5.0;
    request.lasagnaConfig.samplesPerSegment = 1;
    request.lasagnaConfig.maxIterations = 1000;
    request.lasagnaConfig.differentiableNormalSampling = true;
    request.lasagnaConfig.printSolverProgress = false;
    if ((session.modelOnly || fiberFollowEnabled()) && FiberFollowService::instance().isRunning()) {
        installFiberFollowTracer(request, session.fiberId != 0 ? fiberHvDirectionTag(session.fiberId)
                                                               : QString::fromStdString(session.fiberManualHvTag));
    }
    if (session.modelOnly) {
        const double baseUm = request.traceConfig.baseVoxelSizeUm.value_or(0.0);
        request.modelLineBuilder = [baseUm](const auto& points) {
            return FiberFollowService::instance().lineModel(points, baseUm);
        };
    }
    return request;
}

bool LineAnnotationController::fiberFollowEnabled()
{
    QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
    return settings.value(vc3d::settings::line_annotation::FIBER_FOLLOW_ENABLED,
                          vc3d::settings::line_annotation::FIBER_FOLLOW_ENABLED_DEFAULT).toBool();
}

bool LineAnnotationController::ensureFiberFollowService(bool headless,
                                                        LineAnnotationDialog* dialog,
                                                        const std::function<bool()>& stillValid)
{
    QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
    QMetaObject::Connection progress;
    if (dialog) {
        dialog->setFiberTraceStatus(tr("Fiber follow: preparing model…"), QStringLiteral(""), true);
        progress = connect(&FiberFollowService::instance(), &FiberFollowService::statusMessage,
                           dialog, &LineAnnotationDialog::appendFiberTraceDetail);
    }
    const auto disconnectProgress = qScopeGuard([&]() { disconnect(progress); });
    // The service start processes events: the dialog is only reached again
    // through a QPointer.
    const QPointer<LineAnnotationDialog> dialogGuard(dialog);
    QString error;
    const bool running = FiberFollowService::instance().ensureRunning(
        settings.value(vc3d::settings::line_annotation::FIBER_FOLLOW_CHECKPOINT).toString(),
        settings.value(vc3d::settings::line_annotation::FIBER_FOLLOW_PYTHON).toString(),
        &error);
    // The service start processes events while the model boots: an
    // operation that must not continue past a package switch or a teardown
    // says so here, before the dialog or the error path is touched.
    if (stillValid && !stillValid()) {
        return false;
    }
    if (running) {
        if (dialogGuard)
            dialogGuard->setFiberTraceStatus(tr("Fiber follow: model ready"), {}, false);
        return true;
    }
    if (dialogGuard)
        dialogGuard->setFiberTraceStatus(tr("Fiber follow: model could not start — %1").arg(error), error, false, true);
    showError(tr("Fiber-follow model: %1").arg(error), headless);
    return false;
}

void LineAnnotationController::installFiberFollowTracer(
    vc3d::line_annotation::FiberModeOptimizationRequest& request,
    const QString& familyHint) const
{
    // The service works in VC3D base voxels with this volume's voxel size;
    // the solve hands over trace coordinates (base / traceToBaseScale).
    double baseUm = 0.0;
    try {
        if (_state && _state->currentVolume()) {
            baseUm = annotationVoxelSizeUm(_state);
        }
    } catch (...) {
    }
    baseUm = request.traceConfig.baseVoxelSizeUm.value_or(baseUm);
    const double toBase = request.traceToBaseScale > 0.0 ? request.traceToBaseScale : 1.0;
    const nlohmann::json family = familyHint == "H" || familyHint == "V"
        ? nlohmann::json(familyHint.toStdString()) : nlohmann::json(nullptr);
    const auto points = [toBase](const std::vector<cv::Vec3d>& trace) {
        auto out = nlohmann::json::array();
        for (const auto& p : trace) {
            out.push_back({p[0] * toBase, p[1] * toBase, p[2] * toBase});
        }
        return out;
    };
    const auto vector = [](const cv::Vec3d& v) { return nlohmann::json::array({v[0], v[1], v[2]}); };
    const auto fromBase = [toBase](const nlohmann::json& list) {
        std::vector<cv::Vec3d> out;
        out.reserve(list.size());
        for (const auto& p : list) {
            out.emplace_back(p.at(0).get<double>() / toBase, p.at(1).get<double>() / toBase,
                             p.at(2).get<double>() / toBase);
        }
        return out;
    };
    const auto checkVoxelSize = [baseUm]() {
        if (!(baseUm > 0.0) || !std::isfinite(baseUm))
            throw std::runtime_error("Fiber follow needs a valid volume voxel size to map coordinates.");
    };
    QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
    const double confidence = settings.value(vc3d::settings::line_annotation::FIBER_FOLLOW_CONFIDENCE,
        vc3d::settings::line_annotation::FIBER_FOLLOW_CONFIDENCE_DEFAULT).toDouble();
    request.externalExtrapolation = [=](const std::vector<cv::Vec3d>& history, const cv::Vec3d& direction,
                                        double distance) {
        checkVoxelSize();
        const auto reply = FiberFollowService::instance().request({
            {"op", "extrapolate"}, {"history", points(history)}, {"direction", vector(direction)},
            {"distance", distance * toBase}, {"base_um", baseUm}, {"family", family}, {"confidence", confidence}});
        vc::fiber_tracer::FiberTraceOneWayResult result;
        result.points = fromBase(reply.at("points"));
        result.reachedTraceLength = reply.value("reached_length", false);
        result.reason = "fiber_follow: " + reply.value("reason", std::string());
        result.steps = reply.value("decisions", 0);
        return result;
    };
    request.externalSegment = [=](const vc::fiber_tracer::FiberTraceSegmentRequest& span) {
        checkVoxelSize();
        std::vector<cv::Vec3d> history(span.referenceLine.begin(),
                                       span.referenceLine.begin() + static_cast<std::ptrdiff_t>(span.startIndex) + 1);
        nlohmann::json body{{"op", "segment"}, {"history", points(history)},
                            {"target", vector(span.referenceLine.at(span.targetIndex) * toBase)},
                            {"base_um", baseUm}, {"family", family}, {"confidence", confidence}};
        if (span.startDirection) {
            body["direction"] = vector(*span.startDirection);
        }
        const auto reply = FiberFollowService::instance().request(body);
        vc::fiber_tracer::FiberTraceSegmentResult result;
        result.fusedLine = fromBase(reply.at("points"));
        result.forward.points = result.fusedLine;
        result.forward.reason = "fiber_follow: " + reply.value("reason", std::string());
        result.forward.steps = reply.value("decisions", 0);
        result.accepted = reply.value("accepted", false) && result.fusedLine.size() >= 2;
        result.meetingErrorBaseVoxels = reply.value("meeting_error", std::numeric_limits<double>::infinity());
        result.meetingErrorTraceVoxels = result.meetingErrorBaseVoxels / toBase;
        result.maxEndpointErrorBaseVoxels = result.meetingErrorBaseVoxels;
        result.maxEndpointErrorTraceVoxels = result.meetingErrorTraceVoxels;
        result.meetingSource = "fiber_follow";
        result.reason = "fiber_follow: " + reply.value("reason", std::string());
        return result;
    };
}

void LineAnnotationController::scheduleSolveDispatch(LineAnnotationSession& session)
{
    if (session.readOnly) {
        return;
    }
    saveSessionAsFiber(session, false, true);
    using Queue = vc3d::line_annotation::OptimizationCoalescingQueue;
    syncDialogLineSolveActivity(session);
    if (session.solveQueue.state() != Queue::State::Idle) {
        // A solve is in flight (or shutdown): finishOptimization's epilogue
        // dispatches the pending request.
        return;
    }
    if (session.solveDispatchScheduled) {
        return;
    }
    session.solveDispatchScheduled = true;
    const std::string surfaceName = session.surfaceName;
    QTimer::singleShot(kSolveDispatchDebounceMs, this, [this, surfaceName]() {
        dispatchPendingSolve(surfaceName);
    });
}

void LineAnnotationController::dispatchPendingSolve(const std::string& surfaceName)
{
    using Queue = vc3d::line_annotation::OptimizationCoalescingQueue;
    // The solve does not wait for a running publication: its landing does
    // (and takes the pin and store ids that publication installs).
    // A dispatch that starts nothing ends the wait of queued tag edits too.
    const auto editsAfter = qScopeGuard([this] { scheduleDeferredControlEdits(); });
    auto* pane = paneForSurface(surfaceName);
    if (!pane || !pane->session) {
        return;
    }
    auto& session = *pane->session;
    session.solveDispatchScheduled = false;
    if (session.solveQueue.state() != Queue::State::Idle ||
        !session.solveQueue.hasPending()) {
        // Another path started a solve meanwhile (its epilogue will dispatch
        // what is pending), or the pending request was consumed by a
        // synchronous finalize.
        return;
    }
    if (pane->dialog &&
        pane->dialog->reoptimizationMode() !=
            LineAnnotationDialog::ReoptimizationMode::AutoReoptimize) {
        // The mode changed inside the debounce window: keep the request
        // queued for a later explicit or auto pass instead of launching a
        // solve the mode says must not run.
        return;
    }
    auto pending = session.solveQueue.takePending();
    const std::vector<size_t> pendingSpansForRetry = pending.dirtySegments;
    const bool pendingWasFullLine = pending.fullLine;
    startFiberModeOptimization(session,
                               false,
                               pending.fullLine
                                   ? std::nullopt
                                   : std::optional<std::vector<size_t>>(
                                         std::move(pending.dirtySegments)));
    if (session.taskState != LineAnnotationSession::TaskState::Running &&
        !session.controlPointCollapseRollback) {
        // The solve did not start (dataset or trace prerequisites vanished)
        // and there is no rollback to restore: keep the request pending so
        // the next dispatch (or the close/save finalize, which solves the
        // whole line regardless) picks it up instead of silently dropping
        // the provisional spans. Deliberately not rescheduled here - a
        // permanently missing prerequisite must not become a retry storm.
        session.solveQueue.addPending(pendingSpansForRetry, pendingWasFullLine);
    }
    if (session.taskState != LineAnnotationSession::TaskState::Running &&
        session.controlPointCollapseRollback) {
        // The solve did not start (dataset or trace prerequisites vanished):
        // restore the multi-control collapse the way the synchronous path
        // used to when its start failed.
        auto rollback = std::move(*session.controlPointCollapseRollback);
        session.controlPointCollapseRollback.reset();
        session.controlPoints = std::move(rollback.controlPoints);
        session.optimizedLine = std::move(rollback.optimizedLine);
        ++session.lineRevision;
        session.optimizationReport = std::move(rollback.optimizationReport);
        session.branches = std::move(rollback.branches);
        session.selectedManifestPath = std::move(rollback.selectedManifestPath);
        session.seedPoint = rollback.seedPoint;
        session.focusedLinePosition = rollback.focusedLinePosition;
        session.focusedControlPoint = std::move(rollback.focusedControlPoint);
        session.lineWasOptimized = rollback.lineWasOptimized;
        session.fiberMetricsMatchStoredFiber =
            rollback.fiberMetricsMatchStoredFiber;
        setSessionOptimizationState(session, rollback.optimizationState);
        consumeRollbackInvalidation(session);
        // Whole-line work is queued below: a session that owes queued work
        // is never Optimized, whatever the snapshot said.
        setSessionOptimizationState(session, SessionOptimizationState::Unoptimized);
        // The dispatched request may have carried EARLIER edits' coalesced
        // spans too; the rollback restored a numbering they no longer fit,
        // so escalate to a whole-line request instead of dropping them (the
        // close/save finalize consumes it if no dispatch ever succeeds).
        session.solveQueue.addPending({}, true);
    }
}

void LineAnnotationController::startFiberModeOptimization(
    LineAnnotationSession& session,
    bool retraceAll,
    std::optional<std::vector<size_t>> dirtySegments,
    bool globalGoalsOnly)
{
    if (session.readOnly || session.controlPoints.empty() || session.optimizedLine.points.size() < 2) {
        return;
    }
    // Saved off the GUI thread where that is possible: the solve does not
    // wait for it (a failure is reported when that publication ends, and the
    // landing checks the session's pin against the store as always).
    const auto failures = _fiberSaveFailureCount;
    saveSessionAsFiber(session, false, true);
    if (_fiberSaveFailureCount != failures) return;

    if (!ensureDatasetForSession(session) || (!session.normalSampler && !session.modelOnly)) {
        return;
    }
    const bool needsTrace = session.fiberOptimizationMode ==
            vc3d::line_annotation::FiberOptimizationMode::NativeFiberTrace3d ||
        std::any_of(session.controlPoints.begin(), session.controlPoints.end(),
                    [](const auto& control) {
                        return control.segmentToNext &&
                            control.segmentToNext->interpGoal ==
                                vc3d::line_annotation::SegmentInterpolationGoal::Trace;
                    });
    // A single control whose both tails are rays (lone break, kollesis end)
    // traces nothing: no inference inputs are needed for it. A model session
    // always ensures its service (the request installs the callbacks the
    // solver requires).
    const bool rayOnly = vc3d::line_annotation::singleControlRayOnly(session.controlPoints);
    if (needsTrace && (session.modelOnly || (fiberFollowEnabled() && !rayOnly))) {
        auto* tracePane = paneForSurface(session.surfaceName);
        if (!ensureFiberFollowService(session.suppressErrorDialogs,
                                      tracePane ? tracePane->dialog.data() : nullptr)) {
            return;
        }
    } else if (needsTrace && !rayOnly &&
        (!ensureFiberInferenceDatasetForSession(session) ||
         !session.traceNormalSampler || !session.fiberPredictionField)) {
        return;
    }
    if (!session.controlPointCollapseRollback && session.fiberId != 0 &&
        session.fiberMetricsMatchStoredFiber) {
        session.fiberMetricsMatchStoredFiber = false;
        invalidateFiberAlignmentMetrics(session.fiberId, true);
    }

    uint64_t solveEpoch = 0;
    if (!session.solveQueue.beginSolve(solveEpoch)) {
        // A solve is already in flight (a caller slipped past its own gate)
        // or the session is shutting down. Coalesce instead of double-
        // starting; the numbering behind an in-flight caller's dirty set
        // cannot be trusted, so escalate to a whole-line pass.
        session.solveQueue.addPending({}, true);
        return;
    }
    session.runningSolveEpoch = solveEpoch;
    session.runningSolveFullLine = retraceAll || !dirtySegments;
    session.runningSolveDirtySegments =
        dirtySegments ? *dirtySegments : std::vector<size_t>{};
    // Merge bookkeeping (see the session fields): identity map at launch;
    // each edit composes its renumbering in, any other mutation resets it.
    session.runningSolveControlMap.emplace(session.controlPoints.size());
    std::iota(session.runningSolveControlMap->begin(),
              session.runningSolveControlMap->end(),
              size_t{0});
    session.runningSolveEditedSpans.clear();
    session.runningSolveConfigChanged = false;
    session.runningSolveCancel = std::make_shared<std::atomic<bool>>(false);
    if (!dirtySegments && !globalGoalsOnly) {
        // A whole-line solve subsumes whatever partial request was pending.
        // (A global-goals-only pass does not: it leaves explicit-goal spans
        // alone, so the request it would swallow is re-queued below.)
        (void)session.solveQueue.takePending();
    } else if (session.solveQueue.hasPending()) {
        // A pending request recorded before this caller's own session
        // mutation may reference stale control numbering; re-solve the whole
        // line afterwards rather than trust it.
        (void)session.solveQueue.takePending();
        session.solveQueue.addPending({}, true);
    }

    session.optimizationStateBeforeTask = session.optimizationState;
    session.taskState = LineAnnotationSession::TaskState::Running;
    session.error.clear();
    session.pendingOptimizationState = SessionOptimizationState::Optimized;
    auto* watcher = new QFutureWatcher<OptimizationTaskResult>(this);
    session.watcher = watcher;
    const std::string surfaceName = session.surfaceName;
    auto* pane = paneForSurface(surfaceName);
    if (pane && pane->dialog) {
        // Passive badge, not the input-swallowing overlay: control points
        // can keep being placed while this solve runs; edits coalesce.
        pane->dialog->setOptimizationBusy(true, false);
    }
    syncDialogLineSolveActivity(session);
    std::weak_ptr<LineAnnotationSession> weakSession;
    if (pane) {
        weakSession = pane->session;
    }
    connect(watcher,
            &QFutureWatcher<OptimizationTaskResult>::finished,
            this,
            [this, surfaceName, watcher, weakSession]() {
                // The watcher lives until its result has landed: a landing
                // during a publication applies after it, and still needs it.
                const auto land = [this, surfaceName, watcher = QPointer(watcher), weakSession] {
                    if (!watcher) return;
                    if (paneForSurface(surfaceName)) {
                        finishOptimization(surfaceName, false);
                    } else if (auto survivor = weakSession.lock()) {
                        // The pane closed mid-solve but the session outlives it
                        // (the intersection inspection holds its sessions). The
                        // result has nowhere to land: discard it and return the
                        // queue to Idle so the surviving session can solve again.
                        (void)watcher->result();
                        survivor->watcher = nullptr;
                        survivor->runningSolveCancel.reset();
                        survivor->taskState = LineAnnotationSession::TaskState::Idle;
                        (void)survivor->solveQueue.finishSolve();
                    }
                    watcher->deleteLater();
                };
                // Also during a background publication: the result is applied
                // to the session at once, its saves follow that publication.
                land();
            });

    auto request = makeFiberModeOptimizationRequest(
        session, retraceAll, std::move(dirtySegments), globalGoalsOnly);
    request.cancelFlag = session.runningSolveCancel.get();
    const bool usingFiberFollow = bool(request.externalExtrapolation);
    if (usingFiberFollow && pane && pane->dialog)
        pane->dialog->setFiberTraceStatus(tr("Fiber follow: tracing…"), QStringLiteral(""), true);
    const auto traceProgress = [this, surfaceName, watcher](const QString& message) {
        QMetaObject::invokeMethod(this, [this, surfaceName, watcher, message]() {
            auto* current = paneForSurface(surfaceName);
            if (current && current->session && current->session->watcher == watcher && current->dialog) {
                current->dialog->setFiberTraceProgress(message);
                current->dialog->appendFiberTraceDetail(message);
            }
        }, Qt::QueuedConnection);
    };

    const fs::path manifestPath = session.selectedManifestPath;
    auto predictionField = session.fiberPredictionField;
    auto normalSampler = session.normalSampler;
    auto traceNormalSampler = session.traceNormalSampler;
    const auto focusBoundsBase = _state ? _state->activeFocusBounds()
                                        : std::nullopt;
    // cancelToken keeps the flag the request points at alive for the whole
    // solve, even after the session replaces runningSolveCancel for a
    // successor solve.
    session.runningStorePin = session.storePin;
    watcher->setFuture(QtConcurrent::run(
        &_lineSolvePool,
        [request = std::move(request),
         manifestPath,
         predictionField,
         normalSampler,
         traceNormalSampler,
         focusBoundsBase,
         usingFiberFollow,
         modelOnly = session.modelOnly,
         traceProgress,
         cancelToken = session.runningSolveCancel]() mutable {
            OptimizationTaskResult task;
            task.manifestPath = manifestPath;
            task.eventName = "native_fiber_trace3d_fiber_mode";
            for (const auto& control : request.controlPoints)
                if (control.isSeed) task.seedPoint = control.volumePoint;
            task.focusBoundsBase = focusBoundsBase;
            QStringList traceDetails;
            QStringList traceWarnings;
            int traceCalls = 0;
            int tailCalls = 0;
            QElapsedTimer traceElapsed;
            traceElapsed.start();
            if (usingFiberFollow) {
                if (request.modelLineBuilder) {
                    auto buildLine = request.modelLineBuilder;
                    request.modelLineBuilder = [buildLine, traceProgress](const auto& points) {
                        traceProgress(QObject::tr("Fiber follow: building sheet normals…"));
                        return buildLine(points);
                    };
                }
                auto extrapolate = request.externalExtrapolation;
                // A ray side (lone break / kollesis end) never calls the
                // model: with a ray head the only call is the last control's.
                const bool headIsRay =
                    vc3d::line_annotation::openTailPolicyForControls(request.controlPoints).headRay;
                request.externalExtrapolation = [&, extrapolate, headIsRay](const auto& history, const auto& direction,
                                                                           double distance) {
                    ++traceCalls;
                    const QString end = ++tailCalls == 1 && !headIsRay ? QObject::tr("first") : QObject::tr("last");
                    const QString operation = QObject::tr("Fiber follow: extending outward from %1 control…").arg(end);
                    traceProgress(operation);
                    try {
                        auto result = extrapolate(history, direction, distance);
                        const QString reason = QString::fromStdString(result.reason);
                        const QString detail = QObject::tr("%1 end: %2 points; %3")
                            .arg(end).arg(result.points.size()).arg(reason);
                        traceDetails << detail;
                        traceProgress(detail);
                        if (!result.reachedTraceLength) {
                            traceWarnings << (result.points.size() >= 2
                                ? QObject::tr("%1 end stopped early; kept the traced tail: %2").arg(end, reason)
                                : (modelOnly ? QObject::tr("%1 end made no progress: %2")
                                             : QObject::tr("%1 end made no progress; using Lasagna fallback: %2")).arg(end, reason));
                        }
                        return result;
                    } catch (const std::exception& error) {
                        const QString detail = (modelOnly ? QObject::tr("Model extension failed: %1")
                            : QObject::tr("Model extension failed; using Lasagna fallback: %1"))
                            .arg(QString::fromUtf8(error.what()));
                        traceWarnings << detail;
                        traceDetails << detail;
                        traceProgress(detail);
                        throw;
                    }
                };
                auto segment = request.externalSegment;
                request.externalSegment = [&, segment](const auto& span) {
                    ++traceCalls;
                    traceProgress(QObject::tr("Fiber follow: tracing between control points…"));
                    try {
                        auto result = segment(span);
                        const QString detail = QObject::tr("Span: %1; %2")
                            .arg(result.accepted ? QObject::tr("accepted")
                                : modelOnly ? QObject::tr("failed") : QObject::tr("fallback"))
                            .arg(QString::fromStdString(result.reason));
                        traceDetails << detail;
                        traceProgress(detail);
                        if (!result.accepted)
                            traceWarnings << detail;
                        return result;
                    } catch (const std::exception& error) {
                        const QString detail = (modelOnly ? QObject::tr("Model span failed: %1")
                            : QObject::tr("Model span failed; using fallback: %1"))
                            .arg(QString::fromUtf8(error.what()));
                        traceWarnings << detail;
                        traceDetails << detail;
                        traceProgress(detail);
                        throw;
                    }
                };
            }
            try {
                (void)predictionField;
                (void)normalSampler;
                (void)traceNormalSampler;
                (void)cancelToken;
                auto optimized =
                    vc3d::line_annotation::optimizeFiberWithNativeFallback(
                        std::move(request));
                task.controlPoints = std::move(optimized.controlPoints);
                std::vector<cv::Vec3d> points;
                points.reserve(optimized.optimization.line.points.size());
                for (const auto& point : optimized.optimization.line.points) {
                    points.push_back(point.position);
                }
                task.result = std::move(optimized.optimization);
                if (!modelOnly)
                    task.result.line = LineAnnotationController::lineModelFromPoints(
                        points, normalSampler.get());
                task.ok = true;
            } catch (const std::exception& ex) {
                task.error = ex.what();
            } catch (...) {
                task.error = "Unknown fiber-mode optimization error.";
            }
            if (usingFiberFollow) {
                task.fiberTraceWarning = !task.ok || !traceWarnings.empty();
                task.fiberTraceSummary = !task.ok
                    ? QObject::tr("Fiber follow failed: %1").arg(QString::fromStdString(task.error))
                    : traceWarnings.empty()
                        ? (traceCalls ? QObject::tr("Fiber follow: tracing complete (%1 s)")
                                           .arg(traceElapsed.elapsed() / 1000.0, 0, 'f', 1)
                                      : QObject::tr("Fiber follow: no model trace needed for these spans"))
                        : QObject::tr("Fiber follow: %1").arg(traceWarnings.first());
                for (const auto& warning : traceWarnings) {
                    if (!traceDetails.contains(warning))
                        traceDetails << warning;
                }
                if (!task.ok)
                    traceDetails << QString::fromStdString(task.error);
                task.fiberTraceDetails = traceDetails.join('\n');
            }
            return task;
        }));
}

void LineAnnotationController::finishOptimization(const std::string& surfaceName, bool join)
{
    // The synchronous callers continue with store work that needs the
    // running publication installed. A watcher-delivered landing does not
    // wait: it applies the result to the session, and its saves queue.
    if (join) joinPublication();
    // Tag edits queued behind this solve apply after its landing.
    const auto editsAfter = qScopeGuard([this] { scheduleDeferredControlEdits(); });
    const HostedStatusScope statusScope(*this);
    auto* pane = paneForSurface(surfaceName);
    if (!pane || !pane->session || !pane->session->watcher) {
        return;
    }

    auto& session = *pane->session;
    auto* watcher = session.watcher.data();
    if (!watcher) {
        return;
    }

    OptimizationTaskResult task = watcher->result();
    bool currentStoreRevision = true;
    // During a background publication the store's head is that publication's
    // commit, not yet the session's pin: a change by someone else is found
    // when the publication's held store events are applied, and by the
    // expectations of the session's next save.
    if (session.runningStorePin && !_publication) {
        const auto pin = *session.runningStorePin;
        const auto store = _state->objectStoreSession();
        currentStoreRevision = store->current(pin.attachment);
        if (currentStoreRevision) store->readStore(pin.attachment, [&](const vc::objects::StoreReader& reader, const auto&) {
            const auto head=reader.currentObject(pin.reference().objectUuid);
            // A local completed edit already advanced the session pin and epoch;
            // let the superseded-result path requeue its work without closing it.
            const auto& expected = session.storePin ? *session.storePin : pin;
            currentStoreRevision = head ? head->reference() == expected.reference()
                                        : !expected.stored();
        });
    }
    if (!currentStoreRevision) {
        session.watcher = nullptr; watcher->deleteLater();
        session.suppressFiberSave = true;
        session.solveQueue.addPending({},true);
        QTimer::singleShot(0,this,[this] { refreshChangedStoreFibers(); });
        showError(tr("The fiber changed while optimization was running. Its result was discarded; outstanding work will restart from the current revision."),session.suppressErrorDialogs);
        return;
    }
    session.watcher = nullptr;
    session.runningSolveCancel.reset();
    applyFocusBoundsToOptimizationTask(task);

    // Keep the outcome visible after the busy badge disappears, but never
    // overwrite a successor solve's progress with the previous result.
    const QString traceSummary = task.fiberTraceSummary;
    const QString traceDetails = task.fiberTraceDetails;
    const bool traceWarning = task.fiberTraceWarning;
    const bool traceSuperseded = !session.solveQueue.mayPublish(session.runningSolveEpoch);
    const auto showTraceOutcome = qScopeGuard([&]() {
        if (traceSummary.isEmpty() || !pane->dialog ||
            session.taskState == LineAnnotationSession::TaskState::Running)
            return;
        const bool failed = session.taskState == LineAnnotationSession::TaskState::Failed;
        pane->dialog->setFiberTraceStatus(failed
            ? tr("Fiber follow failed: %1").arg(QString::fromStdString(session.error))
            : traceSuperseded ? tr("Fiber follow: edits changed during tracing; reoptimization pending")
                              : traceSummary,
            traceDetails, false, failed || traceWarning);
    });

    if (!session.solveQueue.mayPublish(session.runningSolveEpoch)) {
        // The session was mutated (or began shutdown) while this solve ran:
        // its result describes a line that no longer exists. Discard it
        // wholesale - no apply, no rollback - and dispatch one solve over
        // the coalesced pending spans instead. A superseded whole-line solve
        // re-requests the whole line so a retrace is never silently shrunk
        // to the superseding edit's spans.
        Logger()->info(
            "Line annotation solve superseded: event={} ok={} solve_epoch={} "
            "current_epoch={}",
            task.eventName,
            task.ok,
            session.runningSolveEpoch,
            session.solveQueue.epoch());
        if (session.suppressFiberSave) {
            // saveOpenFibersCore superseded this solve, finalized the session
            // synchronously, and saved it; nothing is left for a successor to
            // do, and launching one would mutate a session whose saves are
            // now suppressed (the post-save geometry could never persist).
            session.runningSolveDirtySegments.clear();
            session.runningSolveControlMap.reset();
            session.runningSolveEditedSpans.clear();
            session.runningSolveConfigChanged = false;
            session.nativeSeedTracePending = false;
            (void)session.solveQueue.finishSolve();
            if (pane->dialog) {
                pane->dialog->setOptimizationBusy(false, false);
            }
            syncDialogLineSolveActivity(session);
            return;
        }
        // Never publish any portion of a result based on a superseded revision.
        session.runningSolveControlMap.reset();
        session.runningSolveEditedSpans.clear();
        session.runningSolveConfigChanged = false;
        if (session.runningSolveFullLine) session.solveQueue.addPending({}, true);
        else session.solveQueue.addPending(session.runningSolveDirtySegments, false);
        session.runningSolveDirtySegments.clear();
        session.nativeSeedTracePending = false;
        session.taskState = LineAnnotationSession::TaskState::Idle;
        auto pending = session.solveQueue.finishSolve();
        session.detachedPendingWork = pending.requested;
        if (pending.requested) {
            // Work is still owed: not an optimized state, whatever the
            // successor does (dispatched, retained in manual mode, failed).
            setSessionOptimizationState(session, SessionOptimizationState::Unoptimized);
        }
        const bool autoReoptimize = !pane->dialog ||
            pane->dialog->reoptimizationMode() ==
                LineAnnotationDialog::ReoptimizationMode::AutoReoptimize;
        if (pending.requested && !autoReoptimize) {
            // The user chose manual reoptimization: the superseding edit
            // deliberately recorded no solve request, so the coalesced spans
            // stay queued for a later explicit or auto pass instead of
            // launching a solve the mode says must not run.
            session.solveQueue.addPending(pending.dirtySegments,
                                          pending.fullLine);
        } else if (pending.requested) {
            const std::vector<size_t> pendingSpansForRetry =
                pending.dirtySegments;
            startFiberModeOptimization(
                session,
                false,
                pending.fullLine ? std::nullopt
                                 : std::optional<std::vector<size_t>>(
                                       std::move(pending.dirtySegments)));
            if (session.taskState !=
                LineAnnotationSession::TaskState::Running) {
                // See dispatchPendingSolve: never silently drop the spans.
                session.solveQueue.addPending(pendingSpansForRetry,
                                              pending.fullLine);
            }
        }
        session.detachedPendingWork = false;
        if (pane->dialog) {
            pane->dialog->setOptimizationBusy(
                session.taskState == LineAnnotationSession::TaskState::Running,
                false);
        }
        syncDialogLineSolveActivity(session);
        return;
    }
    // Publishable: return the queue to Idle before applying, so an apply
    // epilogue that starts a follow-up solve (native seed chaining, a
    // pending request from a caller that coalesced without mutating) can
    // begin a new solve cleanly.
    auto pendingAfterPublish = session.solveQueue.finishSolve();
    session.detachedPendingWork = pendingAfterPublish.requested;
    session.runningSolveDirtySegments.clear();
    session.runningSolveControlMap.reset();
    session.runningSolveEditedSpans.clear();
    session.runningSolveConfigChanged = false;

    const bool chainNativeSeedTrace = session.nativeSeedTracePending &&
        task.eventName == "seed" && task.ok;
    // Captured before the move below: a failed apply despite an ok task
    // means the generated-view rebuild failed after tearing down the
    // previous surfaces, so the rollback must rematerialize.
    const bool taskProducedResult = task.ok;
    session.nativeSeedTracePending = false;
    // A landing that still owes queued work (a successor it will dispatch or
    // retain below) is not an optimized state: it publishes as Unoptimized,
    // so a successor that fails restores Unoptimized, a retained request
    // keeps the autosave away, and save/close finalizes.
    const SessionOptimizationState resultState = pendingAfterPublish.requested
        ? SessionOptimizationState::Unoptimized
        : session.pendingOptimizationState;
    const bool ok = applyOptimizationTaskResult(session,
                                               std::move(task),
                                               !chainNativeSeedTrace,
                                               resultState,
                                               {},
                                               !chainNativeSeedTrace,
                                               !chainNativeSeedTrace);
    if (!ok) {
        setSessionOptimizationState(session, session.optimizationStateBeforeTask);
        bool rollbackRestoredModel = false;
        if (session.controlPointCollapseRollback) {
            auto rollback = std::move(*session.controlPointCollapseRollback);
            session.controlPointCollapseRollback.reset();
            session.controlPoints = std::move(rollback.controlPoints);
            session.optimizedLine = std::move(rollback.optimizedLine);
        ++session.lineRevision;
            session.optimizationReport = std::move(rollback.optimizationReport);
            session.branches = std::move(rollback.branches);
            session.selectedManifestPath = std::move(rollback.selectedManifestPath);
            session.seedPoint = rollback.seedPoint;
            session.focusedLinePosition = rollback.focusedLinePosition;
            session.focusedControlPoint = std::move(rollback.focusedControlPoint);
            session.lineWasOptimized = rollback.lineWasOptimized;
            session.fiberMetricsMatchStoredFiber =
                rollback.fiberMetricsMatchStoredFiber;
            setSessionOptimizationState(session, rollback.optimizationState);
            rollbackRestoredModel = true;
        }
        if (session.controlPointsBeforeModeChange) {
            session.controlPoints = std::move(*session.controlPointsBeforeModeChange);
            session.controlPointsBeforeModeChange.reset();
        }
        if (session.optimizedLineBeforeModeChange) {
            session.optimizedLine = std::move(*session.optimizedLineBeforeModeChange);
            ++session.lineRevision;
            session.optimizedLineBeforeModeChange.reset();
            rollbackRestoredModel = true;
        }
        if (session.branchesBeforeModeChange) {
            session.branches = std::move(*session.branchesBeforeModeChange);
            session.branchesBeforeModeChange.reset();
        }
        if (session.restoreFiberOptimizationModeOnFailure) {
            session.fiberOptimizationMode =
                session.fiberOptimizationModeBeforeTask;
            session.restoreFiberOptimizationModeOnFailure = false;
            if (pane->dialog) {
                pane->dialog->setFiberOptimizationMode(
                    session.fiberOptimizationMode);
            }
        }
        consumeRollbackInvalidation(session);
        if (session.optimizationState != SessionOptimizationState::Optimized) {
            // The failed solve owed this interior its certification (an
            // incomplete landing's successor, or a solve over provisional
            // spans): owe it again as a whole-line pass for the NEXT
            // dispatch. Not retried from this epilogue (pendingAfterPublish
            // was taken before the apply), so a persistent failure cannot
            // storm; the invariant "pending work => Unoptimized" holds.
            session.solveQueue.addPending({}, true);
        }
        if ((taskProducedResult || rollbackRestoredModel) &&
            !session.suppressGeneratedViews &&
            !session.optimizedLine.points.empty() &&
            !session.controlPoints.empty()) {
            // Two reasons to rebuild: the optimizer succeeded but
            // materializeGeneratedViews failed after tearing the panes down
            // (they are empty), or a rollback just replaced the session
            // model while the panes still display what an earlier landing —
            // possibly a merged superseded publish — materialized. Either
            // way the views must track the restored model, best-effort.
            materializeGeneratedViews(session);
        }
    } else {
        disarmRollbackSnapshots(session);
        session.optimizedLineBeforeModeChange.reset();
        session.branchesBeforeModeChange.reset();
        session.restoreFiberOptimizationModeOnFailure = false;
        if (chainNativeSeedTrace) {
            startFiberModeOptimization(session, true);
            if (session.taskState != LineAnnotationSession::TaskState::Running) {
                session.taskState = LineAnnotationSession::TaskState::Failed;
                session.error = "native seed tracing did not start";
                showError(tr("Could not start native tracing for the new fiber."),
                          session.suppressErrorDialogs);
            }
        }
    }
    if (pendingAfterPublish.requested) {
        // Re-asserted after a failed apply's rollback restore, which set
        // the snapshot's own state.
        setSessionOptimizationState(session, SessionOptimizationState::Unoptimized);
    }
    if (pendingAfterPublish.requested &&
        session.taskState != LineAnnotationSession::TaskState::Running &&
        pane->dialog &&
        pane->dialog->reoptimizationMode() !=
            LineAnnotationDialog::ReoptimizationMode::AutoReoptimize) {
        // The mode changed to manual while this solve ran: keep the request
        // queued (the superseded epilogue and the debounce dispatcher apply
        // the same gate) instead of launching a solve the mode forbids.
        session.solveQueue.addPending(pendingAfterPublish.dirtySegments,
                                      pendingAfterPublish.fullLine);
    } else if (pendingAfterPublish.requested &&
        session.taskState != LineAnnotationSession::TaskState::Running) {
        // A request coalesced without a session mutation (a gated caller
        // slipped past its own gate mid-flight); honor it now.
        const std::vector<size_t> pendingSpansForRetry =
            pendingAfterPublish.dirtySegments;
        startFiberModeOptimization(
            session,
            false,
            pendingAfterPublish.fullLine
                ? std::nullopt
                : std::optional<std::vector<size_t>>(
                      std::move(pendingAfterPublish.dirtySegments)));
        if (session.taskState != LineAnnotationSession::TaskState::Running) {
            // See dispatchPendingSolve: never silently drop the spans.
            session.solveQueue.addPending(pendingSpansForRetry,
                                          pendingAfterPublish.fullLine);
        }
    }
    session.detachedPendingWork = false;
    if (pane->dialog) {
        pane->dialog->setOptimizationBusy(
            session.taskState == LineAnnotationSession::TaskState::Running,
            false);
    }
    syncDialogLineSolveActivity(session);
}

void LineAnnotationController::finishFiberAlignmentMetrics(
    QFutureWatcher<FiberMetricsTaskResult>* watcher)
{
    if (!watcher) {
        return;
    }
    _fiberMetricsWatchers.erase(
        std::remove_if(_fiberMetricsWatchers.begin(),
                       _fiberMetricsWatchers.end(),
                       [watcher](const QPointer<QFutureWatcher<FiberMetricsTaskResult>>& item) {
                           return item.data() == watcher || item.isNull();
                       }),
        _fiberMetricsWatchers.end());

    FiberMetricsTaskResult result = watcher->future().result();
    if (result.generation != _fiberMetricsGeneration) {
        return;
    }

    if (!result.ok) {
        showError(tr("Could not calculate fiber alignment metrics: %1")
                      .arg(QString::fromStdString(result.error)),
                  result.suppressErrorDialogs);
    }

    for (uint64_t fiberId : result.requestedFiberIds) {
        const auto tokenIt = result.requestTokens.find(fiberId);
        if (tokenIt == result.requestTokens.end() ||
            !isAlignmentPendingForFiber(fiberId, tokenIt->second)) {
            continue;
        }
        auto metricIt = result.metrics.find(fiberId);
        if (metricIt != result.metrics.end()) {
            publishFiberAlignmentMetrics(fiberId, std::move(metricIt->second));
        } else {
            _pendingFiberAlignmentMetrics.erase(fiberId);
            _pendingFiberAlignmentMetricTokens.erase(fiberId);
            publishUnavailableFiberAlignmentMetrics(fiberId);
        }
    }
    _fiberMetricsPending = !_pendingFiberAlignmentMetrics.empty();
}

std::vector<vc3d::line_annotation::GeneratedSpanAlignmentMetric>
LineAnnotationController::generatedSpanAlignmentMetricsForSession(
    const LineAnnotationSession& session) const
{
    std::vector<vc3d::line_annotation::GeneratedSpanAlignmentMetric> metrics;
    if (session.inspectionFrameOnly || session.modelOnly || session.controlPoints.size() < 2) {
        return metrics;
    }

    const auto controls = generatedControlMarkers(session.controlPoints);
    struct ControlRef {
        size_t index = 0;
        double linePosition = std::numeric_limits<double>::quiet_NaN();
    };
    std::vector<ControlRef> sortedControls;
    sortedControls.reserve(controls.size());
    for (size_t i = 0; i < controls.size(); ++i) {
        if (std::isfinite(controls[i].linePosition)) {
            sortedControls.push_back({i, controls[i].linePosition});
        }
    }
    std::sort(sortedControls.begin(),
              sortedControls.end(),
              [](const ControlRef& lhs, const ControlRef& rhs) {
                  if (lhs.linePosition == rhs.linePosition) {
                      return lhs.index < rhs.index;
                  }
                  return lhs.linePosition < rhs.linePosition;
              });
    if (sortedControls.size() < 2) {
        return metrics;
    }

    metrics.reserve(sortedControls.size() - 1);
    int spanIndex = 0;
    for (size_t i = 1; i < sortedControls.size(); ++i) {
        const auto& first = sortedControls[i - 1];
        const auto& second = sortedControls[i];
        if (second.linePosition <= first.linePosition) {
            continue;
        }
        auto metric = vc3d::line_annotation::makeGeneratedSpanAlignmentMetric(
            spanIndex,
            static_cast<int>(first.index),
            static_cast<int>(second.index),
            controls);
        const auto& segment = session.controlPoints[first.index].segmentToNext;
        if (segment) {
            metric.modeMarker = vc3d::line_annotation::segmentInterpolationModeMarker(
                segment->interpMode);
            metric.message = segment->message;
            metric.gap = vc3d::line_annotation::spanIsGap(segment);
            metric.damaged = vc3d::line_annotation::spanIsDamaged(segment);
            if (segment->interpMode ==
                vc3d::line_annotation::SegmentInterpolationMode::Trace) {
                metric.kind = vc3d::line_annotation::GeneratedSpanAlignmentMetric::Kind::NativeMeetingError;
            } else if (segment->interpMode ==
                       vc3d::line_annotation::SegmentInterpolationMode::Cspline) {
                metric.kind = vc3d::line_annotation::GeneratedSpanAlignmentMetric::Kind::Cspline;
            } else {
                metric.kind = vc3d::line_annotation::GeneratedSpanAlignmentMetric::Kind::LasagnaNormalAlignment;
            }
            if (segment->metric) {
                metric.available = true;
                metric.maxErrorDegrees = *segment->metric;
            }
            if (segment->meetingErrorBaseVoxels) {
                metric.meetingErrorBaseVoxels =
                    *segment->meetingErrorBaseVoxels;
            }
            if (segment->meetingErrorRatio)
                metric.meetingErrorRatio = *segment->meetingErrorRatio;
            metric.meetingSource = segment->meetingSource;
            metric.failureCode = segment->failureCode;
            metric.failureDetail = segment->failureDetail;
        } else if (session.fiberId != 0 &&
                   session.fiberMetricsMatchStoredFiber) {
            const auto alignment = cachedAlignmentForSpan(
                session.fiberId, spanIndex);
            metric.available = alignment.available;
            metric.pending = alignment.pending;
            metric.maxErrorDegrees = alignment.maxErrorDegrees;
            metric.error = alignment.error;
        }
        metrics.push_back(std::move(metric));
        ++spanIndex;
    }
    return metrics;
}

void LineAnnotationController::updateGeneratedViewMetricsForFiber(uint64_t fiberId)
{
    for (const auto& pane : _panes) {
        if (!pane.session || !pane.dialog || pane.session->fiberId != fiberId) {
            continue;
        }
        pane.dialog->setGeneratedSpanAlignmentMetrics(
            generatedSpanAlignmentMetricsForSession(*pane.session));
    }
}

void LineAnnotationController::invalidateScrollUmbilicus()
{
    _storedUmbilici.clear();
    _scrollUmbilicusVolumeId.clear();
    _scrollUmbilicus.reset();
    _umbilicusNotice.clear();
}

void LineAnnotationController::onActiveVolumeChanged()
{
    // Deliberately conservative: any volume switch marks built views stale,
    // including a downsample-level switch of one scan, where the rebuild will
    // reproduce the same orientation. The alternative — proving the previous
    // views equivalent without re-resolving — needs a record of every input the
    // orientation came from (raw shape, umbilicus reading, scale source, the
    // registration transform's identity), and each review of that record found
    // another input it was missing. A wasted rebuild after a user-initiated
    // switch is bounded and visible; a stale strip is neither.
    //
    // Deliberately no ++_umbilicusGeneration: that counter means "the attachment
    // changed", which holders such as the Fiber Map read to decide staleness,
    // and a volume switch is not an attachment change — the Fiber Map covers it
    // through its own frame comparison.
    ++_orientationEpoch;
    scheduleStaleViewRefresh();
}

void LineAnnotationController::scheduleStaleViewRefresh()
{
    if (_staleViewRefreshQueued) {
        return;
    }
    _staleViewRefreshQueued = true;
    // Next event-loop turn: CState emits volumeChanged from inside
    // ViewerManager::switchVolume(), before it restores focus and navigation,
    // and materialization reads pane camera state. Deferring also collapses
    // rapid switching into one rebuild.
    QMetaObject::invokeMethod(
        this,
        [this]() {
            _staleViewRefreshQueued = false;
            refreshStaleGeneratedViews();
        },
        Qt::QueuedConnection);
}

void LineAnnotationController::refreshStaleGeneratedViews()
{
    // Surfaces already built carry the normals they were built with, so an
    // invalidated umbilicus only reaches the screen by rebuilding them.
    //
    // Snapshotted first, and by shared_ptr: materializeGeneratedViews() calls
    // _state->setSurface(), whose surfaceChanged signal reaches this controller's
    // own slot, and a pane closing there would invalidate an iterator over _panes
    // and destroy the session that the rollback below holds a reference into.
    struct Target {
        std::shared_ptr<LineAnnotationSession> session;
        std::string surfaceName;
    };
    std::vector<Target> targets;
    targets.reserve(_panes.size());
    for (const auto& pane : _panes) {
        // The selection rule lives in LineAnnotationGeneratedViews.hpp so it
        // is asserted rather than read; the skips it encodes are the ones this
        // path has been burned by (an empty model turning a successful attach
        // into a modal complaint, intersection sides double-rebuilt).
        const vc3d::line_annotation::GeneratedViewsPaneState state{
            pane.session != nullptr,
            pane.session && pane.session->suppressGeneratedViews,
            pane.session && !pane.session->generatedSurfaceNames.empty(),
            pane.session && !pane.session->optimizedLine.points.empty(),
            pane.session ? pane.session->orientationEpoch : -1};
        if (!vc3d::line_annotation::paneNeedsOrientationRefresh(state,
                                                           _orientationEpoch)) {
            continue;
        }
        targets.push_back({pane.session, pane.surfaceName});
    }

    // One pane failing must not strand the rest: each is an independent fiber, and
    // the alternative -- the first failure leaving later panes on geometry from the
    // old umbilicus -- is the inconsistency this exists to remove.
    for (const auto& target : targets) {
        // A reaction to someone else's action must not interrupt with a dialog about
        // a pane they were not looking at; the warning below is the report. Scoped
        // rather than saved and restored by hand: materializeGeneratedViews can
        // throw past its own catch, which would leave this session silent for good.
        QScopedValueRollback<bool> quiet(target.session->suppressErrorDialogs, true);
        try {
            if (!materializeGeneratedViews(*target.session)) {
                Logger()->warn(
                    "Line annotation: could not rebuild generated views for {} "
                    "after the normal/orientation inputs changed; its orientation is unchanged",
                    target.surfaceName);
            }
        } catch (const std::exception& e) {
            Logger()->warn(
                "Line annotation: rebuilding generated views for {} after the "
                "normal/orientation inputs changed threw: {}",
                target.surfaceName,
                e.what());
        }
    }
}

void LineAnnotationController::publishUmbilicusNotice()
{
    // Every open pane, because the umbilicus is a property of the package rather
    // than of any one fiber. Idempotent: the dialog ignores an unchanged notice.
    for (const auto& pane : _panes) {
        if (pane.dialog) {
            QString notice = _umbilicusNotice;
            if (pane.session && pane.session->inspectionFrameOnly) {
                if (!notice.isEmpty()) notice += "\n";
                notice += tr("No normal source: cut orientation follows the curve, not the sheet.");
            }
            pane.dialog->setUmbilicusNotice(notice);
        }
    }
}

const std::optional<vc::core::util::Umbilicus>&
LineAnnotationController::ensureScrollUmbilicusLoaded()
{
    // Built once per volume (points in its voxels, centres sized to it) from
    // the stored umbilicus; an umbilicus change drops it.
    const auto volume = _state ? _state->currentVolume() : nullptr;
    const auto attachment = _state ? _state->storeFor("umbilicus") : std::nullopt;
    if (!volume || !attachment) {
        _scrollUmbilicusVolumeId.clear();
        _scrollUmbilicus.reset();
        return _scrollUmbilicus;
    }
    const auto voxels = _state->annotationVolume().value_or(vc::project::AnnotationVolume{});
    const auto key = attachment->storeUuid + "/" + voxels.volume + "/" + QString::number(voxels.scale, 'g', 17).toStdString();
    if (_scrollUmbilicusVolumeId == key) return _scrollUmbilicus;
    _scrollUmbilicusVolumeId = key;
    _scrollUmbilicus.reset();
    _umbilicusNotice.clear();
    const auto& stored = storedUmbilicus(voxels);
    if (stored.umbilicus) {
        std::vector<cv::Vec3f> points;
        for (const auto& p : stored.umbilicus->points) points.emplace_back(float(p[0]), float(p[1]), float(p[2]));
        // Sized to the frame the points are in: the reference volume.
        const auto frameShape = annotationShapeZYX(_state);
        const auto bounds = _state->volumeBounds(*volume);
        const cv::Vec3i shape = frameShape
            ? cv::Vec3i{int((*frameShape)[0]), int((*frameShape)[1]), int((*frameShape)[2])}
            : cv::Vec3i{int(std::ceil(bounds.high[2])) + 1, int(std::ceil(bounds.high[1])) + 1,
                        int(std::ceil(bounds.high[0])) + 1};
        try {
            _scrollUmbilicus = vc::core::util::Umbilicus::FromPoints(std::move(points), shape);
        } catch (const std::exception& error) {
            _umbilicusNotice = tr("no usable umbilicus: %1").arg(QString::fromUtf8(error.what()));
        }
    } else {
        Logger()->warn("Line annotation: no usable umbilicus: {}", stored.problem.toStdString());
        _umbilicusNotice = tr("no usable umbilicus: %1").arg(stored.problem);
    }
    publishUmbilicusNotice();
    return _scrollUmbilicus;
}

std::function<cv::Vec3f(const cv::Vec3f&)> LineAnnotationController::displayCenterReference()
{
    const auto umbilicus = ensureScrollUmbilicusLoaded();
    const auto volume = _state ? _state->currentVolume() : nullptr;
    if (!volume)
        return {};
    const auto bounds = _state->volumeBounds(*volume);
    const cv::Vec3f center{(bounds.low[0] + bounds.high[0]) * .5f, (bounds.low[1] + bounds.high[1]) * .5f, 0.f};
    return [umbilicus, center](const cv::Vec3f& p) {
        if (umbilicus) {
            try {
                return umbilicus->vector_to_umbilicus(p);
            } catch (...) {
            }
        }
        return cv::Vec3f{center[0]-p[0], center[1]-p[1], 0.f};
    };
}

void LineAnnotationController::setSolverLineNormals(uint64_t fiberId,
                                                    std::shared_ptr<const SolverLineNormals> normals)
{
    if (normals && !normals->points.empty() && normals->points.size() == normals->normals.size())
        _solverLineNormals[fiberId] = std::move(normals);
    else
        _solverLineNormals.erase(fiberId);
}

std::vector<cv::Vec3f> LineAnnotationController::orientedLineNormalsForSession(
    const LineAnnotationSession& session)
{
    constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
    ensureScrollUmbilicusLoaded();

    // A fiber under review against a scaffold solve shows that solve's
    // normals: each line point takes the normal of the nearest point of the
    // line the solve read. The session's line may have been edited since, so
    // the match is by position; a solve's line that is nowhere near (another
    // frame) is not used.
    if (session.fiberId) {
        const auto found = _solverLineNormals.find(session.fiberId);
        if (found != _solverLineNormals.end() && !session.optimizedLine.points.empty()) {
            const auto& solver = *found->second;
            std::vector<cv::Vec3f> normals;
            std::vector<float> distances;
            normals.reserve(session.optimizedLine.points.size());
            distances.reserve(session.optimizedLine.points.size());
            // The nearest solve point of each line point: the one the line
            // point before took where that is as near as any, else the first
            // of the nearest. Solve points are looked up by cell; a line
            // point with none within a cell's width is compared with all.
            constexpr float kCell = 64.f;
            const auto cellOf = [&](const cv::Vec3f& p) {
                return std::array<int, 3>{int(std::floor(p[0] / kCell)), int(std::floor(p[1] / kCell)),
                                          int(std::floor(p[2] / kCell))};
            };
            std::map<std::array<int, 3>, std::vector<std::size_t>> cells;
            for (std::size_t index = 0; index < solver.points.size(); ++index)
                cells[cellOf(solver.points[index])].push_back(index);
            std::size_t nearest = 0;
            for (const auto& point : session.optimizedLine.points) {
                const cv::Vec3f position(point.position);
                const auto squared = [&](std::size_t index) {
                    const cv::Vec3f delta = solver.points[index] - position;
                    return delta.dot(delta);
                };
                const std::size_t previous = nearest;
                float best = squared(nearest);
                const auto consider = [&](std::size_t index) {
                    const float distance = squared(index);
                    if (distance < best || (distance == best && nearest != previous && index < nearest)) {
                        best = distance;
                        nearest = index;
                    }
                };
                const auto home = cellOf(position);
                for (int dz = -1; dz <= 1; ++dz)
                    for (int dy = -1; dy <= 1; ++dy)
                        for (int dx = -1; dx <= 1; ++dx) {
                            const auto found = cells.find({home[0] + dx, home[1] + dy, home[2] + dz});
                            if (found == cells.end()) continue;
                            for (const auto index : found->second) consider(index);
                        }
                // Anything outside the neighbouring cells is farther than a cell's width.
                if (!(best <= kCell * kCell))
                    for (std::size_t index = 0; index < solver.points.size(); ++index) consider(index);
                normals.push_back(solver.normals[nearest]);
                distances.push_back(best);
            }
            // The solve read the annotated line only (first to last control
            // point). The session's line also carries the extrapolated tails
            // past its end controls, which can be most of its points after a
            // re-trace and lie nowhere near the solve's line: they take the
            // nearest normal like every point, but only the annotated part
            // says whether this is the line the solve read.
            if (!session.controlPoints.empty()) {
                double firstControl = std::numeric_limits<double>::infinity(), lastControl = -firstControl;
                for (const auto& control : session.controlPoints) {
                    firstControl = std::min(firstControl, control.linePosition);
                    lastControl = std::max(lastControl, control.linePosition);
                }
                const auto count = distances.size();
                const std::size_t from = std::min(count - 1, std::size_t(std::max(0.0, std::floor(firstControl))));
                const std::size_t to = std::min(count - 1, std::size_t(std::max(0.0, std::ceil(lastControl))));
                if (to >= from) distances = std::vector<float>(distances.begin() + std::ptrdiff_t(from),
                                                               distances.begin() + std::ptrdiff_t(to) + 1);
            }
            std::nth_element(distances.begin(), distances.begin() + distances.size() / 2, distances.end());
            // Half of the line within 64 voxels of the solve's: the same frame.
            if (distances[distances.size() / 2] <= 64.f * 64.f) return normals;
            // The fiber is under review against a solve whose line is
            // somewhere else: no other normals stand in for the solve's.
            throw std::runtime_error(
                "the solve's normals for this fiber lie " +
                std::to_string(std::sqrt(double(distances[distances.size() / 2]))) +
                " voxels (median) from its line here: the solve ran in another volume or scale than the one "
                "open, or the fiber moved since; open the solve's volume or solve again");
        }
    }

    std::shared_ptr<Volume> volume;
    try {
        volume = _state ? _state->currentVolume() : nullptr;
    } catch (...) {
        volume.reset();
    }

    cv::Vec2f volumeCenterXY{kNan, kNan};
    if (volume) {
        volumeCenterXY = {
            static_cast<float>(volume->sliceWidth()) * 0.5f,
            static_cast<float>(volume->sliceHeight()) * 0.5f};
    }

    return vc::lasagna::orientedLineNormals(session.optimizedLine,
        [this, volumeCenterXY](const cv::Vec3f& position) {
            if (_scrollUmbilicus) {
                try { return _scrollUmbilicus->vector_to_umbilicus(position); } catch (...) {}
            }
            return cv::Vec3f{volumeCenterXY[0]-position[0], volumeCenterXY[1]-position[1], 0.0f};
        });
}

vc::fiber_tracer::FiberDisplayField LineAnnotationController::displayFieldForSession(
    const LineAnnotationSession& session, const std::vector<cv::Vec3f>& orientedNormals) const
{
    std::vector<cv::Vec3f> displayPoints;
    std::vector<double> displayControlPositions;
    std::vector<std::optional<cv::Vec3d>> manualNormals;
    std::vector<std::optional<cv::Vec3d>> controlDirections;
    displayPoints.reserve(session.optimizedLine.points.size());
    for (const auto& point : session.optimizedLine.points)
        displayPoints.push_back(cv::Vec3f(point.position));
    for (const auto& control : session.controlPoints) {
        displayControlPositions.push_back(control.linePosition);
        manualNormals.push_back(control.displayNormal);
        // A normal point states an axis: it is taken facing as the baseline
        // does there, so a solve that faces the other way turns nothing over.
        if (session.approvalMode && control.displayNormal && !orientedNormals.empty()) {
            const auto baseline = vc::fiber_tracer::displayVectorAt(orientedNormals, control.linePosition);
            if (baseline.dot(*control.displayNormal) < 0) manualNormals.back() = -*control.displayNormal;
        }
        controlDirections.push_back(control.direction);
    }
    // In the approval window the correction is interpolated between the
    // normal points alone: the fiber's own control points neither carry one
    // (their manual normals are in the solve's normals already) nor end one.
    std::vector<char> knots;
    if (session.approvalMode)
        for (const auto& control : session.controlPoints)
            knots.push_back(vc3d::line_annotation::isNormalPoint(control) ? 1 : 0);
    return vc::fiber_tracer::fiberDisplayField(
        displayPoints, orientedNormals, displayControlPositions, manualNormals, controlDirections, knots);
}

// The strips of a session's line and what they were built from: the line
// points, their oriented sheet normals, and whether a normal was set by hand.
// Shows nothing itself; the session's shown normals are these strips'.
struct LineAnnotationController::SessionLineViews {
    vc::lasagna::LineViewSurfaces views;
    std::vector<cv::Vec3f> linePoints, orientedNormals;
    bool hasManualNormals = false;
};

std::optional<LineAnnotationController::SessionLineViews> LineAnnotationController::buildSessionLineViews(
    LineAnnotationSession& session, const std::function<bool()>& stillValid)
{
    const QPointer<LineAnnotationController> alive(this);
    if (session.normalSamplesStale && !ensureDatasetForSession(session, false, stillValid))
        return std::nullopt;
    session.inspectionFrameOnly = std::any_of(
        session.optimizedLine.points.begin(), session.optimizedLine.points.end(),
        [](const auto& point) { return point.sampledNormal.reason == "display frame only"; });
    publishUmbilicusNotice();
    if (!_state) {
        session.error = "No active application state.";
        showError(tr("Could not create line annotation views: no active application state."),
                  session.suppressErrorDialogs);
        return std::nullopt;
    }

    try {
        const auto volume = _state->currentVolume();
        if (!volume) {
            throw std::runtime_error("no active volume is loaded");
        }
        if(session.storePin && session.storePin->stored() && !ensureFiberInVolume(session.fiberId,false))
            throw std::runtime_error("Fiber coordinate binding is missing");
    } catch (const std::exception& ex) {
        session.error = ex.what();
        showError(tr("Could not map the fiber into the active volume: %1")
                      .arg(QString::fromStdString(session.error)),
                  session.suppressErrorDialogs);
        return std::nullopt;
    }

    // The builder's frame signs are inherited from an unoriented manifest
    // normal at an anchor that moves as the line grows; hand it the sheet
    // normals oriented away from the scroll center so the bottom strip's
    // vertical, the display ups, and the cut views all agree per fiber and
    // across rebuilds.
    SessionLineViews built;
    auto& orientedNormals = built.orientedNormals;
    try {
        orientedNormals = orientedLineNormalsForSession(session);
    } catch (const std::exception& ex) {
        session.error = ex.what();
        showError(tr("Could not create line annotation views: %1").arg(QString::fromStdString(session.error)),
                  session.suppressErrorDialogs);
        return std::nullopt;
    }
    session.displayField = displayFieldForSession(session, orientedNormals);
    for (const size_t index : session.displayField.resetControls)
        session.controlPoints[index].displayNormal.reset();
    if (!session.displayField.resetControls.empty()) {
        for (auto& other : _panes) {
            if (!other.session || other.session.get() == &session || !session.fiberId ||
                other.session->fiberId != session.fiberId) continue;
            for (const size_t index : session.displayField.resetControls)
                for (auto& cp : other.session->controlPoints)
                    if (pointsApproximatelyEqual(cp.volumePoint, session.controlPoints[index].volumePoint))
                        cp.displayNormal.reset();
        }
        saveFiberDisplayAnnotations(session, stillValid);
        // The metadata save can show a save-error modal of its own.
        if (!alive || (stillValid && !stillValid())) {
            return std::nullopt;
        }
        showError(tr("Normal offset reset to 0 for %1 control points because their stored normals could not be projected into the cross-section plane.")
                      .arg(session.displayField.resetControls.size()), session.suppressErrorDialogs);
        // The warning is modal: nothing of the controller or the session is
        // touched, and nothing published, unless both are still valid.
        if (!alive || (stillValid && !stillValid())) {
            return std::nullopt;
        }
    }
    const bool hasManualNormals = built.hasManualNormals = std::any_of(session.controlPoints.begin(), session.controlPoints.end(),
        [](const auto& control) { return control.displayNormal.has_value(); });

    auto& views = built.views;
    vc::lasagna::LineModel displayLine;
    try {
        displayLine = session.optimizedLine;
        vc::lasagna::LineViewConfig viewConfig;
        viewConfig.controlPointLinePositions.reserve(session.controlPoints.size());
        for (const auto& control : session.controlPoints) {
            viewConfig.controlPointLinePositions.push_back(control.linePosition);
        }
        viewConfig.orientedPointNormals = orientedNormals;
        // The strip is built from the display normals where the fiber has
        // any: its manual normals, or - for a fiber under review against a
        // scaffold solve - that solve's normals, which are then the strip's
        // normals and, through it, the cut views'.
        const bool underSolveReview = session.fiberId != 0 && _solverLineNormals.contains(session.fiberId);
        if (hasManualNormals || underSolveReview)
            viewConfig.displayPointNormals = session.displayField.normals;
        // What was set by hand is what is shown at its control point, and
        // the correction ends at the control points next to it (the display
        // field blends to their own normal there): those three are held, so
        // the strip's smoothing neither flattens the set normal nor carries
        // it past its neighbours.
        for (size_t i = 0; i < session.controlPoints.size(); ++i) {
            if (!session.controlPoints[i].displayNormal) continue;
            if (session.approvalMode) {
                // Only the normal points shape the correction there.
                if (vc3d::line_annotation::isNormalPoint(session.controlPoints[i]))
                    viewConfig.pinnedNormalLinePositions.push_back(session.controlPoints[i].linePosition);
                continue;
            }
            if (i > 0) viewConfig.pinnedNormalLinePositions.push_back(session.controlPoints[i - 1].linePosition);
            viewConfig.pinnedNormalLinePositions.push_back(session.controlPoints[i].linePosition);
            if (i + 1 < session.controlPoints.size())
                viewConfig.pinnedNormalLinePositions.push_back(session.controlPoints[i + 1].linePosition);
        }
        // Only lineUpVectors is consumed below; skip the per-line-point
        // PlaneSurface allocations.
        viewConfig.buildLineZSlices = false;
        views = vc::lasagna::buildLineViewSurfaces(displayLine, viewConfig);
        session.shownLineNormals = views.lineUpVectors;
        session.shownLineNormalsRevision = session.lineRevision;
        // Deferred: the check can show a modal, which must not run inside this rebuild.
        if (session.pendingNormalCheck)
            QTimer::singleShot(0, this, [this, surfaceName = session.surfaceName]() { verifyNormalCheck(surfaceName, true); });
    } catch (const std::exception& ex) {
        session.error = ex.what();
        showError(tr("Could not create line annotation views: %1")
                      .arg(QString::fromStdString(session.error)),
                  session.suppressErrorDialogs);
        return std::nullopt;
    }

    auto& linePoints = built.linePoints;
    linePoints.reserve(displayLine.points.size());
    for (const auto& point : displayLine.points) {
        linePoints.push_back({static_cast<float>(point.position[0]),
                              static_cast<float>(point.position[1]),
                              static_cast<float>(point.position[2])});
    }
    return built;
}

std::vector<double> LineAnnotationController::generatedWindingAngles(const std::vector<cv::Vec3f>& linePoints) const
{
    // Winding angles for the side cut's half-wrap window (see the side
    // overlay in LineAnnotationDialog). Same center reference chain as
    // orientedLineNormalsForSession, which already loaded the umbilicus:
    // umbilicus, else the volume center; with neither the angles stay NaN
    // and the side cut shows the whole line as before.
    constexpr float kNanF = std::numeric_limits<float>::quiet_NaN();
    cv::Vec2f volumeCenterXY{kNanF, kNanF};
    try {
        if (const auto volume = _state->currentVolume()) {
            volumeCenterXY = {static_cast<float>(volume->sliceWidth()) * 0.5f,
                              static_cast<float>(volume->sliceHeight()) * 0.5f};
        }
    } catch (...) {
    }
    return vc3d::line_annotation::unwrappedGeneratedWindingAngles(
            linePoints,
            [this, volumeCenterXY](const cv::Vec3f& point) -> cv::Vec3f {
                if (_scrollUmbilicus) {
                    try {
                        return _scrollUmbilicus->vector_to_umbilicus(point);
                    } catch (...) {
                    }
                }
                if (std::isfinite(volumeCenterXY[0])) {
                    return {volumeCenterXY[0] - point[0],
                            volumeCenterXY[1] - point[1],
                            0.0f};
                }
                return {kNanF, kNanF, kNanF};
            });
}

bool LineAnnotationController::materializeGeneratedViews(LineAnnotationSession& session,
                                                         const std::function<bool()>& stillValid)
{
    if (!session.cycleParts.empty()) return materializeCycleViews(session, stillValid, nullptr);
    auto built = buildSessionLineViews(session, stillValid);
    if (!built) return false;
    auto& views = built->views;
    auto& linePoints = built->linePoints;
    auto& orientedNormals = built->orientedNormals;
    const bool hasManualNormals = built->hasManualNormals;
    // The markers the views adopt; the install anchors the strips on them.
    std::vector<LineAnnotationDialog::GeneratedOverlay::ControlPointMarker>
        controlMarkers = controlMarkersForSession(session);

    const cv::Vec3d displaySeed = session.seedPoint;
    const cv::Vec3f seedPoint{static_cast<float>(displaySeed[0]),
                              static_cast<float>(displaySeed[1]),
                              static_cast<float>(displaySeed[2])};
    const cv::Vec3f focusPoint = session.focusedControlPoint
        ? toVec3f(*session.focusedControlPoint)
        : seedPoint;
    LineAnnotationDialog::GeneratedViews generatedViews;
    generatedViews.fiberWidth = session.fiberWidth;
    generatedViews.fiberWidthGapFraction = session.fiberWidthGapFraction;
    generatedViews.hasManualDisplayNormals = hasManualNormals;
    for (size_t i = 0; i < session.displayField.controlOffsets.size(); ++i)
        generatedViews.controlAngleOffsetsDegrees.push_back(
            cv::norm(session.displayField.controlBaselines[i]) > 0
                ? session.displayField.controlOffsets[i] * 180.0 / std::acos(-1.0)
                : std::numeric_limits<double>::quiet_NaN());
    generatedViews.lineSurfaceTitle = tr("Line Surface");
    generatedViews.lineSurface = views.lineSurface;
    generatedViews.lineSideSliceTitle = tr("Line Side Slice");
    generatedViews.lineSideSlice = views.lineSideSlice;
    generatedViews.linePoints = std::move(linePoints);
    generatedViews.lineUpVectors = views.lineUpVectors;
    generatedViews.stripPositionMap = views.stripPositionMap;
    generatedViews.stripPositionMap.lineRevision = session.lineRevision;
    generatedViews.lineNormals = std::move(orientedNormals);
    if (hasManualNormals) generatedViews.displayLineNormals = session.displayField.normals;
    generatedViews.lineWindingAngles = generatedWindingAngles(generatedViews.linePoints);
    generatedViews.branchLinePoints = generatedBranchLinePointsForSession(session);
    generatedViews.branchLinks = generatedBranchLinkMarkers(session.branches);
    generatedViews.seedPoint = seedPoint;
    generatedViews.focusPoint = focusPoint;
    generatedViews.lineRevision = session.lineRevision;
    generatedViews.seedLineIndex = static_cast<int>(session.optimizedLine.points.size() / 2);
    generatedViews.initialCurrentCutFollowsStripMouse =
        !session.disableInitialGeneratedHoverFollow;
    generatedViews.controlPoints = std::move(controlMarkers);
    for (const auto& marker : generatedViews.controlPoints) {
        if (marker.isSeed && std::isfinite(marker.linePosition)) {
            generatedViews.seedLineIndex = static_cast<int>(std::llround(marker.linePosition));
        }
    }
    const auto controlLinePositionRange =
        vc3d::line_annotation::generatedControlLinePositionRange(
            generatedViews.controlPoints);
    const double maxLinePosition =
        static_cast<double>(std::max<size_t>(1, session.optimizedLine.points.size()) - 1);
    double initialCenterPosition = std::clamp(session.focusedLinePosition,
                                             0.0,
                                             maxLinePosition);
    if (controlLinePositionRange) {
        initialCenterPosition = std::clamp(initialCenterPosition,
                                           controlLinePositionRange->first,
                                           controlLinePositionRange->second);
    }
    generatedViews.initialCenterIndex =
        static_cast<int>(std::llround(initialCenterPosition));
    generatedViews.initialStripLinePositionRange =
        session.initialStripLinePositionRange
            ? session.initialStripLinePositionRange
            : controlLinePositionRange;
    generatedViews.initialFitWholeLine = session.initialFitWholeLine;
    generatedViews.spanAlignmentMetrics =
        generatedSpanAlignmentMetricsForSession(session);
    return installGeneratedViews(session, std::move(generatedViews));
}

// Shows built views in the session's window: registers the strips and the
// cut planes under the session's names and hands them to the dialog. On a
// refusal what was on screen is put back.
bool LineAnnotationController::installGeneratedViews(LineAnnotationSession& session,
                                                     LineAnnotationDialog::GeneratedViews generatedViews)
{
    const cv::Vec3f seedPoint = generatedViews.seedPoint;
    // Anchor the new strips' parameterization on what the live strip cameras
    // are viewing BEFORE any registration: the strip viewers keep their raw
    // camera coordinates when they adopt the replacements, so shifting the
    // new surfaces (instead of correcting the cameras afterwards) is the only
    // ordering where no frame — including the adoption-triggered render — is
    // ever rendered with the drifted arc-length mapping.
    // The anchoring carries the strip cameras' positions relative to the
    // controls: the markers are the ones the views adopt.
    if (auto* anchorPane = paneForSurface(session.surfaceName);
        anchorPane && anchorPane->dialog) {
        anchorPane->dialog->anchorGeneratedStripSurfacesForUpdate(
            generatedViews.lineSurface.get(),
            generatedViews.lineSideSlice.get(),
            generatedViews.stripPositionMap,
            generatedViews.linePoints,
            generatedViews.controlPoints,
            session.lineRevision);
    }

    // Everything the session currently shows, retained so a failed install can
    // put it back. The registered surfaces are replaced under the same names
    // before the dialog has accepted their replacements — live viewers render
    // the new planes immediately, and the pose carry-over below deliberately
    // reads what is registered at replacement time — so a failure must restore
    // rather than blank. That mattered less when only an edit reached this
    // path; it now also runs after umbilicus and volume changes, where the
    // user changed nothing and losing the on-screen views is a pure loss.
    const std::vector<std::string> previousSurfaceNames =
        session.generatedSurfaceNames;
    std::vector<std::pair<std::string, std::shared_ptr<Surface>>>
        previousSurfaces;
    previousSurfaces.reserve(previousSurfaceNames.size());
    for (const auto& name : previousSurfaceNames) {
        previousSurfaces.emplace_back(name, _state->surface(name));
    }
    const std::string previousLineSurfaceName = session.generatedLineSurfaceName;
    const std::string previousLineSideSliceName =
        session.generatedLineSideSliceName;

    for (const auto& name : session.generatedSurfaceNames) {
        _state->setSurface(name, nullptr);
    }
    session.generatedSurfaceNames.clear();
    const std::string generatedPrefix = session.surfaceName.empty()
        ? nextSurfaceName()
        : session.surfaceName;
    session.generatedLineSurfaceName = generatedPrefix + "_line_surface";
    session.generatedLineSideSliceName = generatedPrefix + "_line_side_slice";

    _state->setSurface(session.generatedLineSurfaceName, generatedViews.lineSurface);
    _state->setSurface(session.generatedLineSideSliceName, generatedViews.lineSideSlice);
    generatedViews.lineSurfaceName = session.generatedLineSurfaceName;
    generatedViews.lineSideSliceName = session.generatedLineSideSliceName;
    session.generatedSurfaceNames.push_back(session.generatedLineSurfaceName);
    session.generatedSurfaceNames.push_back(session.generatedLineSideSliceName);

    // Re-registration replaces planes that live viewers render immediately, and
    // the dialog only re-poses them to the current line position afterwards.
    // Seed each new plane with the previous plane's pose (when one exists) so
    // the surfaceChanged frame is visually continuous instead of flashing the
    // seed-point view on every control-point placement.
    const auto carryOverPreviousPose = [this](const std::string& name,
                                              const std::shared_ptr<PlaneSurface>& plane) {
        const auto previous =
            std::dynamic_pointer_cast<PlaneSurface>(_state->surface(name));
        if (!previous) {
            return;
        }
        plane->setFromNormalAndUp(previous->origin(),
                                  previous->normal({0.0f, 0.0f, 0.0f}),
                                  previous->basisY());
    };

    generatedViews.currentCutName = generatedPrefix + "_line_current_cut";
    generatedViews.currentCutSurface = std::make_shared<PlaneSurface>(
        seedPoint,
        cv::Vec3f{1.0f, 0.0f, 0.0f});
    carryOverPreviousPose(generatedViews.currentCutName, generatedViews.currentCutSurface);
    _state->setSurface(generatedViews.currentCutName, generatedViews.currentCutSurface);
    session.generatedSurfaceNames.push_back(generatedViews.currentCutName);

    generatedViews.sideCutName = generatedPrefix + "_line_side_cut";
    generatedViews.sideCutSurface = std::make_shared<PlaneSurface>(
        seedPoint,
        cv::Vec3f{1.0f, 0.0f, 0.0f});
    carryOverPreviousPose(generatedViews.sideCutName, generatedViews.sideCutSurface);
    _state->setSurface(generatedViews.sideCutName, generatedViews.sideCutSurface);
    session.generatedSurfaceNames.push_back(generatedViews.sideCutName);

    auto* pane = paneForSurface(session.surfaceName);
    if (!pane || !pane->dialog) {
        // Recorded only on success, and only once every surface is in place: an
        // epoch written earlier would claim the new orientation while a later
        // throw or failure had left the old, partial or cleared views on screen,
        // and the next refresh would then skip the rebuild that would fix it.
        session.orientationEpoch = _orientationEpoch;
        return true;
    }

    CChunkedVolumeViewer::CameraState camera;
    camera.scale = 1.0f;
    if (!pane->dialog->panes().empty() && pane->dialog->panes().front().viewer) {
        camera = pane->dialog->panes().front().viewer->cameraState();
        camera.zOffset = 0.0f;
    }
    if (!pane->dialog->setGeneratedLineViews(std::move(generatedViews), camera)) {
        // Restore what was on screen: drop the rejected replacements, then
        // re-register the retained surfaces under their old names and hand the
        // session its previous metadata back. The epoch is deliberately not
        // advanced (success-only, above), so the next umbilicus or volume
        // change retries this rebuild instead of skipping it.
        for (const auto& name : session.generatedSurfaceNames) {
            _state->setSurface(name, nullptr);
        }
        for (const auto& [name, surface] : previousSurfaces) {
            if (surface) {
                _state->setSurface(name, surface);
            }
        }
        session.generatedSurfaceNames = previousSurfaceNames;
        session.generatedLineSurfaceName = previousLineSurfaceName;
        session.generatedLineSideSliceName = previousLineSideSliceName;
        session.error = "Failed to create generated annotation viewers.";
        showError(tr("Could not create generated line annotation viewers."),
                  session.suppressErrorDialogs);
        return false;
    }
    if (!session.inspectionFrameOnly && !session.modelOnly && session.fiberId != 0 &&
        session.fiberMetricsMatchStoredFiber &&
        !hasCachedAlignmentForFiber(session.fiberId) &&
        !isAlignmentPendingForFiber(session.fiberId)) {
        requestFiberAlignmentMetricsAfterWorkerRead(session.fiberId);
    }
    // Every line publish is followed by a solve-activity report, so the
    // dialog's overview bar can confirm the geometry whatever path published
    // it (the synchronous finalizations included).
    syncDialogLineSolveActivity(session);
    // See the note at the other success return: only a completed build may claim an
    // orientation.
    session.orientationEpoch = _orientationEpoch;
    return true;
}

namespace {
// The blank strip between two stretches of a cycle (voxels).
constexpr double kApprovalCycleGapVx = 96.0;
} // namespace

bool LineAnnotationController::materializeCycleViews(LineAnnotationSession& window,
                                                     const std::function<bool()>& stillValid,
                                                     const LineAnnotationSession* changed)
{
    const auto fail = [&](const std::string& reason) {
        window.error = reason;
        showError(tr("Could not create the cycle's views: %1").arg(QString::fromStdString(reason)),
                  window.suppressErrorDialogs);
        return false;
    };
    // Every stretch's fiber is built as its own approval window builds it;
    // the window shows the stretches of those strips, joined.
    // `changed`: the one stretch whose fiber changed; the others keep the
    // strips they have. Without it every fiber is built again.
    for (auto& part : window.cycleParts) {
        if (part.views && changed && part.session.get() != changed) continue;
        part.views.reset();
        auto views = buildSessionLineViews(*part.session, stillValid);
        if (!views) {
            window.error = part.session->error;
            return false;  // the build said why
        }
        part.views = std::make_shared<SessionLineViews>(std::move(*views));
    }
    std::vector<vc::lasagna::LineViewPart> parts;
    for (const auto& part : window.cycleParts) parts.push_back({&part.views->views, part.firstPoint, part.lastPoint});
    const auto builtOf = [&](size_t at) -> const SessionLineViews& { return *window.cycleParts[at].views; };
    const size_t builtCount = window.cycleParts.size();
    vc::lasagna::JoinedLineViews joined;
    try {
        joined = vc::lasagna::joinLineViewParts(parts, kApprovalCycleGapVx);
    } catch (const std::exception& ex) {
        return fail(ex.what());
    }

    LineAnnotationDialog::GeneratedViews generatedViews;
    generatedViews.fiberWidth = window.fiberWidth;
    generatedViews.fiberWidthGapFraction = window.fiberWidthGapFraction;
    generatedViews.lineSurfaceTitle = tr("Line Surface");
    generatedViews.lineSurface = joined.views.lineSurface;
    generatedViews.lineSideSliceTitle = tr("Line Side Slice");
    generatedViews.lineSideSlice = joined.views.lineSideSlice;
    generatedViews.lineUpVectors = joined.views.lineUpVectors;
    generatedViews.stripPositionMap = joined.views.stripPositionMap;
    generatedViews.stripPositionMap.lineRevision = window.lineRevision;
    generatedViews.lineRevision = window.lineRevision;
    window.cycleControls.clear();
    bool manualNormals = false;
    for (size_t at = 0; at < builtCount; ++at) manualNormals = manualNormals || builtOf(at).hasManualNormals;
    for (size_t at = 0; at < builtCount; ++at) {
        const auto& built = builtOf(at);
        const auto& part = window.cycleParts[at];
        const auto& session = *part.session;
        if (joined.partOffsets[at] != part.offset) return fail("the joined strips do not match the cycle's line");
        const auto first = std::ptrdiff_t(part.firstPoint), end = std::ptrdiff_t(part.lastPoint) + 1;
        const auto append = [&](std::vector<cv::Vec3f>& to, const std::vector<cv::Vec3f>& from) {
            to.insert(to.end(), from.begin() + first, from.begin() + end);
        };
        append(generatedViews.linePoints, built.linePoints);
        if (at + 1 < builtCount) generatedViews.lineBreaks.push_back(generatedViews.linePoints.size() - 1);
        append(generatedViews.lineNormals, built.orientedNormals);
        // The directed display correction where a fiber has one; a fiber
        // without keeps its oriented normals there.
        if (manualNormals)
            append(generatedViews.displayLineNormals,
                   built.hasManualNormals && session.displayField.normals.size() == built.linePoints.size()
                       ? session.displayField.normals : built.orientedNormals);
        // The fiber's control points on the stretch, numbered along the window's line.
        const double shift = double(part.offset) - double(part.firstPoint);
        for (auto marker : controlMarkersForSession(session)) {
            if (!(marker.linePosition >= double(part.firstPoint) && marker.linePosition <= double(part.lastPoint)))
                continue;
            const size_t own = marker.controlIndex;
            marker.linePosition += shift;
            marker.controlIndex = window.cycleControls.size();
            marker.isSeed = false;
            window.cycleControls.emplace_back(at, own);
            generatedViews.controlPoints.push_back(std::move(marker));
            generatedViews.controlAngleOffsetsDegrees.push_back(
                own < session.displayField.controlOffsets.size() &&
                        cv::norm(session.displayField.controlBaselines[own]) > 0
                    ? session.displayField.controlOffsets[own] * 180.0 / std::acos(-1.0)
                    : std::numeric_limits<double>::quiet_NaN());
        }
    }
    generatedViews.hasManualDisplayNormals = manualNormals;
    generatedViews.lineWindingAngles = generatedWindingAngles(generatedViews.linePoints);
    // The window opens on the first stretch.
    const auto& opening = window.cycleParts.front();
    const double openingLast = double(opening.lastPoint - opening.firstPoint);
    generatedViews.seedPoint = generatedViews.linePoints.front();
    generatedViews.focusPoint = generatedViews.seedPoint;
    generatedViews.seedLineIndex = 0;
    generatedViews.initialCenterIndex = int(std::llround(std::clamp(window.focusedLinePosition, 0.0, openingLast)));
    generatedViews.initialStripLinePositionRange = std::pair{0.0, openingLast};
    generatedViews.initialCurrentCutFollowsStripMouse = !window.disableInitialGeneratedHoverFollow;
    window.shownLineNormals = generatedViews.lineUpVectors;
    window.shownLineNormalsRevision = window.lineRevision;
    return installGeneratedViews(window, std::move(generatedViews));
}

void LineAnnotationController::handleShowAsMesh(const std::string& surfaceName)
{
    auto* pane = paneForSurface(surfaceName);
    if (!pane || !pane->session) {
        return;
    }

    auto& session = *pane->session;
    if (session.taskState != LineAnnotationSession::TaskState::Succeeded) {
        showError(tr("Run line optimization before exporting generated meshes."),
                  session.suppressErrorDialogs);
        return;
    }
    if (!finalizeSessionOptimizationSynchronously(session, false)) {
        return;
    }
    if (!session.suppressGeneratedViews && !materializeGeneratedViews(session)) {
        return;
    }

    try {
        const auto savedNames = saveGeneratedQuadMeshes(session);
        if (savedNames.empty()) {
            showError(tr("No generated line quad meshes are available to export."),
                      session.suppressErrorDialogs);
            return;
        }

        QStringList labels;
        labels.reserve(static_cast<int>(savedNames.size()));
        for (const auto& name : savedNames) {
            labels.push_back(QString::fromStdString(name));
        }
        if (!session.suppressErrorDialogs && !_errorDialogsSuppressed) {
            QMessageBox::information(_parentWidget,
                                     tr("Line Annotation"),
                                     tr("Saved generated mesh surfaces:\n%1")
                                         .arg(labels.join(QStringLiteral("\n"))));
        }
    } catch (const std::exception& ex) {
        showError(tr("Could not save generated line meshes: %1")
                      .arg(QString::fromStdString(ex.what())),
                  session.suppressErrorDialogs);
    }
}

std::vector<std::string> LineAnnotationController::saveGeneratedQuadMeshes(LineAnnotationSession& session)
{
    auto* catalog = _surfacePanel ? _surfacePanel->catalog() : nullptr;
    if (!_state || !catalog) {
        throw std::runtime_error("No active application state.");
    }

    const std::vector<std::pair<std::string, std::string>> exports = {
        {session.generatedLineSurfaceName, "surface"},
        {session.generatedLineSideSliceName, "side_slice"},
    };
    const std::string timestamp =
        QDateTime::currentDateTimeUtc().toString(QStringLiteral("yyyyMMdd_HHmmss")).toStdString();

    std::vector<std::string> names;
    for (const auto& [surfaceName, stem] : exports) {
        if (surfaceName.empty()) {
            continue;
        }
        auto surface = std::dynamic_pointer_cast<QuadSurface>(_state->surface(surfaceName));
        if (!surface) {
            continue;
        }

        QuadSurface clone(surface->rawPoints().clone(), surface->scale());
        clone.meta = surface->meta;
        const std::string name = "line_annotation_" + timestamp + "_" + stem;
        const vc::objects::SurfaceProvenance provenance{
            "vc3d-line-annotation", {{"view", stem}},
            session.fiberUuid.empty() ? std::vector<std::string>{} : std::vector<std::string>{session.fiberUuid}};
        catalog->create(clone, name, provenance);
        names.push_back(name);
    }

    Logger()->info("Line annotation saved {} generated mesh surface(s) to the object store", names.size());
    return names;
}

std::string LineAnnotationController::nextSurfaceName()
{
    return "line_annotation_slice_" + std::to_string(_nextPaneId++);
}

void LineAnnotationController::closeWindowlessPane(const std::string& surfaceName)
{
    // The window is gone; nothing here should hold up the GUI thread.
    // Behind a running save the cleanup (and the close save in it) waits
    // its turn in the queue; the pane stays, without a dialog, until then,
    // so that save still hands its stored version to the session.
    if (_publication && paneForSurface(surfaceName)) {
        _closingSurfaces.push_back(surfaceName);
        deferDuringPublication([this, surfaceName] { finishDeferredClose(surfaceName); }, {}, {});
        return;
    }
    cleanupSurfaceName(surfaceName, true);
}

bool LineAnnotationController::settleClosedPanes()
{
    if (_closingSurfaces.empty() && !(_publication && _publication == _closedPanePublication)) return true;
    const QPointer<LineAnnotationController> alive(this);
    // A publication the store does not confirm: the closed panes stay queued
    // behind it (their close saves would be refused).
    if (!joinPublication()) return false;
    while (alive && !_closingSurfaces.empty()) {
        const auto surfaceName = _closingSurfaces.front();
        // Synchronous: the caller continues with what it stored.
        cleanupSurfaceName(surfaceName);
        // Queued again behind a save its cleanup started and the store does
        // not confirm.
        if (alive && std::find(_closingSurfaces.begin(), _closingSurfaces.end(), surfaceName) != _closingSurfaces.end())
            return false;
    }
    return !alive || joinPublication();
}

void LineAnnotationController::finishDeferredClose(const std::string& surfaceName)
{
    std::erase(_closingSurfaces, surfaceName);
    cleanupSurfaceName(surfaceName, true);
}

void LineAnnotationController::cleanupSurfaceName(const std::string& surfaceName, bool backgroundSave)
{
    std::erase(_closingSurfaces, surfaceName);
    if (surfaceName.empty()) {
        return;
    }

    // A background save in flight hands its stored version to the sessions of
    // the open panes: taken here, while this pane still holds its session, or
    // the close save below would expect the version before that save.
    if (paneForSurface(surfaceName)) {
        // The store does not confirm a save: this pane's close save would
        // be refused and what was entered since lost. The pane stays (as a
        // window closed behind a running save does) and is cleaned up after
        // the install.
        const auto closeLater = [&] {
            const auto* pane = paneForSurface(surfaceName);
            if (!pane || !pane->session || pane->session->readOnly) return false;
            _closingSurfaces.push_back(surfaceName);
            deferDuringPublication([this, surfaceName] { finishDeferredClose(surfaceName); }, {}, "close:" + surfaceName);
            return true;
        };
        if (!joinPublication() && closeLater()) return;
        // Tag edits queued behind that save are applied (and saved) before
        // the pane goes.
        settleDeferredControlEdits(surfaceName);
        // (One of them, or another pane's, can have started the next save.)
        if (!joinPublication() && closeLater()) return;
    }

    const auto before = _panes.size();
    std::vector<std::string> generatedSurfaceNames;
    std::shared_ptr<LineAnnotationSession> sessionToSave;
    for (const auto& pane : _panes) {
        if (pane.surfaceName == surfaceName && pane.session && pane.session->watcher) {
            auto* watcher = pane.session->watcher.data();
            disconnect(watcher, nullptr, this, nullptr);
            connect(watcher,
                    &QFutureWatcher<OptimizationTaskResult>::finished,
                    watcher,
                    &QObject::deleteLater);
            pane.session->watcher = nullptr;
            // The orphaned solve's result has no pane to land in: ask it to
            // stop so it frees its pool slot, and shut the queue so nothing
            // re-dispatches. Once the pane record is erased below, the
            // destructor's teardown loop can no longer reach this session.
            if (pane.session->runningSolveCancel) {
                pane.session->runningSolveCancel->store(true);
            }
            pane.session->solveQueue.shutdown();
        }
        if (pane.surfaceName == surfaceName && pane.session) {
            generatedSurfaceNames = pane.session->generatedSurfaceNames;
            // Session-cache entries are keyed by fiberId and validated by
            // (lineRevision, epoch), both of which restart when the fiber is
            // reopened in a fresh session -- a surviving entry could then
            // pass validation while holding the previous session's geometry.
            _sideStripSessionSnapshotCache.erase(pane.session->fiberId);
            if (!pane.session->readOnly &&
                !pane.session->suppressFiberSave &&
                pane.session->taskState == LineAnnotationSession::TaskState::Succeeded &&
                !pane.session->optimizedLine.points.empty() &&
                !pane.session->controlPoints.empty()) {
                sessionToSave = pane.session;
            }
        }
    }
    _panes.erase(std::remove_if(_panes.begin(),
                                _panes.end(),
                                [&surfaceName](const PaneRecord& pane) {
                                    return pane.surfaceName == surfaceName;
                                }),
                 _panes.end());
    if (before == _panes.size()) {
        return;
    }

    auto matchesClosingSurface = [&surfaceName, &generatedSurfaceNames](const std::string& name) {
        return name == surfaceName ||
               std::find(generatedSurfaceNames.begin(),
                         generatedSurfaceNames.end(),
                         name) != generatedSurfaceNames.end();
    };
    if (matchesClosingSurface(_runningSideStripIntersectionSurfaceName)) {
        invalidateSideStripQueries();
    }
    std::erase_if(_pendingSideStripIntersectionRequests,
                  [&matchesClosingSurface](const auto& item) {
                      return matchesClosingSurface(item.first);
                  });
    refreshLatestSideStripIntersectionToken();
    std::erase_if(_sideStripReuseCache,
                  [&matchesClosingSurface](const auto& item) {
                      return matchesClosingSurface(item.first);
                  });

    // The save and every surface notification below can run arbitrary
    // slots (a modal, a teardown): nothing of `this` is touched afterwards
    // unless it is alive. The names are held by value.
    const QPointer<LineAnnotationController> alive(this);
    if (sessionToSave) {
        // A closed window's save runs off the GUI thread where it can (the
        // snapshot is complete; nothing of the pane is needed afterwards).
        // Not behind a publication started meanwhile: a save queued there
        // looks its pane up again, and this one is gone.
        const bool inBackground = backgroundSave && !_publication;
        saveSessionAsFiber(*sessionToSave, false, inBackground);
        if (!alive) {
            return;
        }
        // No pane holds what this publication stores: an open of the fiber
        // waits for it (settleClosedPanes).
        if (inBackground && _publication) _closedPanePublication = _publication;
    }

    if (_state) {
        const QPointer<CState> state(_state);
        state->setSurface(surfaceName, nullptr);
        for (const auto& name : generatedSurfaceNames) {
            if (!alive || !state) {
                return;
            }
            state->setSurface(name, nullptr);
        }
    }
}

LineAnnotationController::PaneRecord*
LineAnnotationController::paneForSurface(const std::string& surfaceName)
{
    auto it = std::find_if(_panes.begin(), _panes.end(), [&surfaceName](const PaneRecord& pane) {
        if (pane.surfaceName == surfaceName) {
            return true;
        }
        return pane.session &&
               std::find(pane.session->generatedSurfaceNames.begin(),
                         pane.session->generatedSurfaceNames.end(),
                         surfaceName) != pane.session->generatedSurfaceNames.end();
    });
    return it == _panes.end() ? nullptr : &*it;
}

const LineAnnotationController::PaneRecord*
LineAnnotationController::paneForSurface(const std::string& surfaceName) const
{
    auto it = std::find_if(_panes.begin(), _panes.end(), [&surfaceName](const PaneRecord& pane) {
        if (pane.surfaceName == surfaceName) {
            return true;
        }
        return pane.session &&
               std::find(pane.session->generatedSurfaceNames.begin(),
                         pane.session->generatedSurfaceNames.end(),
                         surfaceName) != pane.session->generatedSurfaceNames.end();
    });
    return it == _panes.end() ? nullptr : &*it;
}

std::optional<std::string> LineAnnotationController::pickDataset(
    QWidget* parent,
    const fs::path& startDir) const
{
    UnifiedBrowserDialog dialog(parent);
    dialog.setWindowTitle(tr("Select annotation dataset"));
    dialog.setHint(tr("Select a .lasagna.json manifest or a compound .zarr directory."));
    dialog.setAcceptsFiles(true);
    dialog.setAcceptsDirs(true);
    dialog.setLocalNameFilters({QStringLiteral("*.json")});
    dialog.setStartUri(QString::fromStdString(startDir.string()));
    if (dialog.exec() != QDialog::Accepted) {
        return std::nullopt;
    }
    const auto picked = dialog.selectedUri();
    const QUrl url(picked);
    return (url.isLocalFile() ? url.toLocalFile() : picked).toStdString();
}

int LineAnnotationController::breakExtrapolationDistanceVxForPane(const PaneRecord* pane) const
{
    if (pane && pane->dialog) {
        return pane->dialog->breakExtrapolationDistanceVx();
    }
    return breakExtrapolationDistanceVxFromSettings();
}


void LineAnnotationController::reoptimizeMergedFibers(
    const std::vector<uint64_t>& fiberIds)
{
    auto stripReoptimizationTag = [](std::vector<std::string>& tags) {
        tags.erase(std::remove(tags.begin(), tags.end(),
                               std::string{kNeedsReoptimizationTag}),
                   tags.end());
    };

    // One dataset/sampler serves the whole batch; failing to resolve it
    // (or cancelling the picker) aborts the batch instead of prompting
    // once per fiber.
    std::shared_ptr<vc::lasagna::LasagnaDataset> dataset;
    std::shared_ptr<vc::lasagna::LasagnaNormalSampler> sampler;
    fs::path manifestPath;
    std::string datasetLocation;
    double workingToBaseScale = 1.0;

    const QPointer<LineAnnotationController> alive(this);
    // The dataset picker and each save can yield. Stop if the package changes.
    const uint64_t packageGeneration = _packageGeneration;
    int reoptimized = 0;
    bool scheduledTagOnlySave = false;
    for (const uint64_t fiberId : fiberIds) {
        if (_packageGeneration != packageGeneration) {
            Logger()->warn("Re-optimization abandoned: the package changed");
            return;
        }
        if (!joinPublicationOrReport()) return;
        auto stored = readStoredFiber(fiberId, true);
        if (!stored || !stored->editorError.empty()) {
            continue;
        }
        // Collected before a modal prompt; another writer may have changed
        // the fiber since - only still-tagged fibers are ours to touch.
        if (std::find(stored->tags.begin(), stored->tags.end(),
                      kNeedsReoptimizationTag) == stored->tags.end()) {
            continue;
        }
        const std::string fileName = stored->fileName;
        if (stored->controlPoints.size() < 2 || stored->linePoints.size() < 2) {
            // No line to fit; just clear the tag.
            stripReoptimizationTag(stored->tags);
            try {
                commitFibers({&*stored});
                scheduledTagOnlySave = true;
            } catch (const std::exception& ex) {
                Logger()->warn("Could not save {} after clearing the {} "
                               "tag: {}",
                               fileName, kNeedsReoptimizationTag, ex.what());
            }
            continue;
        }
        // Pane-less session: the surface name is never registered, so no
        // dialog, pane, or generated view is created. saveSessionAsFiber
        // finalizes the optimization synchronously, refreshes branch
        // endpoint metadata on this fiber and its linked peers, bumps the
        // generation, and schedules the writes.
        auto session = makeIntersectionLineSession(
            *stored,
            static_cast<double>(stored->linePoints.size() / 2),
            cv::Vec3d{0.0, 0.0, 0.0},
            "fiber_reoptimization_" + fileName,
            nullptr);
        stripReoptimizationTag(session->fiberTags);
        // Arms finalizeSessionOptimizationSynchronously inside the save.
        session->optimizationState = SessionOptimizationState::Unoptimized;
        if (!dataset) {
            if (!ensureDatasetForSession(*session) || !alive) {
                if (alive) {
                    Logger()->warn("Re-optimization aborted: no usable "
                                   "Lasagna dataset; the {} tag(s) are kept "
                                   "for the next load",
                                   kNeedsReoptimizationTag);
                }
                return;
            }
            if (_packageGeneration != packageGeneration) {
                Logger()->warn("Re-optimization abandoned: the package changed "
                               "while the dataset was being chosen");
                return;
            }
            dataset = session->dataset;
            sampler = session->normalSampler;
            manifestPath = session->selectedManifestPath;
            datasetLocation = session->selectedDatasetLocation;
            workingToBaseScale = session->workingToBaseScale;
        } else {
            // Pre-seeded so ensureDatasetForSession (inside the finalize)
            // reuses it instead of reopening per fiber.
            session->dataset = dataset;
            session->normalSampler = sampler;
            session->selectedManifestPath = manifestPath;
            session->selectedDatasetLocation = datasetLocation;
            session->workingToBaseScale = workingToBaseScale;
        }
        saveSessionAsFiber(*session);
        if (!alive) {
            return;
        }
        if (session->optimizationState == SessionOptimizationState::Optimized) {
            ++reoptimized;
        } else {
            // saveSessionAsFiber already surfaced the error dialog; a
            // failure here is almost certainly systematic (dataset,
            // volume), so abort the batch instead of stacking one modal
            // per remaining fiber. All untouched tags are kept for a
            // retry on the next load.
            Logger()->warn("Re-optimization failed for fiber {}; aborting "
                           "the batch — the {} tag(s) are kept for a retry "
                           "on next load",
                           fileName,
                           kNeedsReoptimizationTag);
            break;
        }
    }
    if (reoptimized > 0 || scheduledTagOnlySave) {
        if (reoptimized > 0) {
            Logger()->info("Re-optimized {} merged fiber(s)", reoptimized);
        }
        // Wait for ALL scheduled writes (including tag-strip-only saves)
        // before returning: the caller clears the prompt-dedup flag right
        // after, and a later read must see the tag-free fibers.
        waitForFiberSaves();
        if (!alive) {
            return;
        }
    }
}

uint64_t LineAnnotationController::fiberIdForFilePath(const fs::path& path) const
{
    std::string uuid;
    try {
        std::ifstream input(path);
        const auto document=nlohmann::json::parse(input);
        uuid = vc::objects::util::canonicalUuid(document.at("uuid").get<std::string>());
    } catch(...) { return 0; }
    // Only a fiber the attached store holds has a runtime id.
    const auto connection = _state ? _state->objectStoreSession() : nullptr;
    const auto attachment = _state ? _state->storeFor("fiber") : std::nullopt;
    if (!attachment) return 0;
    bool active = false;
    connection->readStore(*attachment, [&](const vc::objects::StoreReader& reader, const auto&) {
        const auto object = reader.currentObject(uuid);
        active = object && object->record.kind == "fiber" && !object->record.retired;
    });
    return active ? fiberIdForUuid(uuid) : 0;
}

// Check the runtime identity against the store's current display label.
bool LineAnnotationController::storedFiberHasFileName(uint64_t fiberId, const std::string& fileName) const
{
    const auto uuid = fiberUuidForId(fiberId);
    const auto connection = _state ? _state->objectStoreSession() : nullptr;
    const auto attachment = _state ? _state->storeFor("fiber") : std::nullopt;
    if (uuid.empty() || !attachment) return false;
    bool matches = false;
    connection->readStore(*attachment, [&](const vc::objects::StoreReader& reader, const auto&) {
        const auto object = reader.currentObject(uuid);
        matches = object && !object->record.retired && object->record.name + ".json" == fileName;
    });
    return matches;
}



uint64_t LineAnnotationController::fiberIdForDialog(const LineAnnotationDialog* dialog) const
{
    if (!dialog) {
        return 0;
    }
    for (const auto& pane : _panes) {
        if (pane.dialog.data() == dialog && pane.session) {
            // The session's own runtime id: a basename lookup could land on
            // another working copy's fiber of the same name.
            return pane.session->fiberId;
        }
    }
    return 0;
}

std::map<std::string, fs::path> LineAnnotationController::fiberTransportPaths(
    const std::vector<uint64_t>& fiberIds) const
{
    if (fiberIds.empty()) return {};
    const auto connection = _state->objectStoreSession();
    const auto attachment = _state->storeFor("fiber");
    if (!attachment) throw std::runtime_error("Attach an object store before exporting fibers");
    std::vector<std::string> roots;
    for (const auto id : fiberIds) {
        const auto pin = fiberPin(id);
        if (!pin || pin->attachment != *attachment)
            throw std::runtime_error("Fiber is not in the attached object store");
        roots.push_back(pin->reference().objectUuid);
    }
    std::map<std::string, std::string> documents;
    connection->readStore(*attachment, [&](const vc::objects::StoreReader& reader, const auto&) {
        documents = vc::objects::fiberNetworkJson(reader, currentFiberVersions(reader), roots);
    });
    return vc3d::materializeJsonDocuments(_fiberTransportDirectory, *attachment, documents);
}

std::optional<LineAnnotationController::ResolvedFiberOptimizationInputs>
LineAnnotationController::resolveFiberOptimizationInputs(
    const FiberOptimizationInputSources& sources,
    const std::string& fallbackNormalLocation,
    const std::string& fallbackFiberLocation,
    QString* errorMessage)
{
    if (!sources.loaded) {
        if (errorMessage) *errorMessage = tr("No volume package is loaded.");
        return std::nullopt;
    }
    vc::lasagna::LasagnaDatasetOpenOptions options;
    options.remoteCacheRoot = sources.remoteCacheRoot;
    const auto resolveLocation = [&sources](const std::string& location) {
        return vcr::zarr::isRemote(location)
            ? location
            : vc::project::resolveLocalPath(location, sources.projectDirectory).string();
    };

    ResolvedFiberOptimizationInputs result;
    QStringList failures;
    const auto& selectedFiber = sources.fiberDataset;
    const std::vector<std::string> fiberCandidates = {
        selectedFiber, fallbackFiberLocation};
    for (const auto& candidate : fiberCandidates) {
        if (candidate.empty() || result.fiberDataset) continue;
        try {
            auto opened = vc::lasagna::LasagnaDataset::openLocation(
                resolveLocation(candidate), options);
            const auto scales =
                vc::fiber_tracer::resolveFiberPredictionTraceScales(opened.manifest());
            auto manifest = opened.manifest();
            manifest.workingToBaseScale = scales.traceToBaseScale;
            auto dataset = std::make_shared<vc::lasagna::LasagnaDataset>(
                std::move(manifest));
            auto predictions =
                std::make_shared<vc::fiber_tracer::FiberPredictionField>(*dataset);
            result.fiberManifestLocation = candidate;
            const auto annotationToFiberBase = vc3d::line_annotation::resolveFiberNormalCoordinateScales(
                opened.manifest().baseShapeZYX, sources.annotationShapeZYX, 1.0).fiberBaseToNormalBase;
            result.traceToBaseScale = scales.traceToBaseScale / annotationToFiberBase;
            result.fiberDataset = std::move(dataset);
            result.predictions = std::move(predictions);
        } catch (const std::exception& ex) {
            failures.push_back(tr("Fiber-inference dataset %1: %2")
                                   .arg(QString::fromStdString(candidate),
                                        QString::fromUtf8(ex.what())));
        }
    }

    const auto& normalPreference = sources.normalSource;
    bool predictedNormals = false;
    try {
        predictedNormals = result.fiberDataset &&
            vc3d::line_annotation::usePredictedFiberNormals(
                result.fiberDataset->manifest(), normalPreference);
    } catch (const std::exception& ex) {
        if (errorMessage) *errorMessage = QString::fromUtf8(ex.what());
        return std::nullopt;
    }
    const std::vector<std::string> normalCandidates = predictedNormals
        ? std::vector<std::string>{result.fiberManifestLocation}
        : std::vector<std::string>{sources.lasagnaDataset, fallbackNormalLocation};
    for (const auto& candidate : normalCandidates) {
        if (candidate.empty() || result.normalDataset || !result.fiberDataset)
            continue;
        try {
            auto normalManifest = predictedNormals
                ? vc::lasagna::fiberNormalManifest(result.fiberDataset->manifest())
                : vc::lasagna::LasagnaDataset::openLocation(
                    resolveLocation(candidate), options).manifest();
            const auto coordinateScales =
                vc3d::line_annotation::resolveFiberNormalCoordinateScales(
                    normalManifest.baseShapeZYX,
                    sources.annotationShapeZYX.has_value() ? sources.annotationShapeZYX : result.fiberDataset->manifest().baseShapeZYX,
                    result.traceToBaseScale);

            auto baseManifest = normalManifest;
            baseManifest.workingToBaseScale =
                coordinateScales.fiberBaseToNormalBase;
            auto baseDataset = std::make_shared<vc::lasagna::LasagnaDataset>(
                std::move(baseManifest));
            // The app's own chunk cache, never a private one: these
            // samplers are rebuilt per request and would otherwise start
            // cold and re-read what the process already decoded.
            vc::lasagna::LasagnaNormalSamplerOptions samplerOptions;
            samplerOptions.memoryCache = sources.memoryCache;
            auto baseSampler =
                std::make_shared<vc::lasagna::LasagnaNormalSampler>(*baseDataset, samplerOptions);

            auto traceManifest = normalManifest;
            traceManifest.workingToBaseScale =
                coordinateScales.traceToNormalBase;
            auto traceDataset = std::make_shared<vc::lasagna::LasagnaDataset>(
                std::move(traceManifest));
            auto traceSampler =
                std::make_shared<vc::lasagna::LasagnaNormalSampler>(*traceDataset, samplerOptions);

            result.normalManifestLocation = candidate;
            result.normalDataset = std::move(baseDataset);
            result.baseNormalSampler = std::move(baseSampler);
            result.traceNormalDataset = std::move(traceDataset);
            result.traceNormalSampler = std::move(traceSampler);
        } catch (const std::exception& ex) {
            failures.push_back(tr("Normal dataset %1: %2")
                                   .arg(QString::fromStdString(candidate),
                                        QString::fromUtf8(ex.what())));
        }
    }
    if (!result.normalDataset || !result.fiberDataset) {
        if (errorMessage) {
            QString missing;
            if (!result.normalDataset) missing += tr("No usable normal source (predicted fiber normals or Lasagna). ");
            if (!result.fiberDataset) missing += tr("No usable fiber-inference dataset. ");
            *errorMessage = missing + failures.join(QStringLiteral("; "));
        }
        return std::nullopt;
    }
    return result;
}

LineAnnotationController::FiberOptimizationInputSources LineAnnotationController::fiberOptimizationInputSources() const
{
    FiberOptimizationInputSources sources;
    if (!_state || !_state->vpkg()) return sources;
    const auto vpkg = _state->vpkg();
    sources.loaded = true;
    sources.projectDirectory = vpkg->path().parent_path();
    sources.remoteCacheRoot = vc3d::remoteCachePathFs();
    sources.fiberDataset = vpkg->selectedFiberInferenceDataset();
    const auto fiberEntries = vpkg->fiberInferenceDatasetEntries();
    if (sources.fiberDataset.empty() && fiberEntries.size() == 1) sources.fiberDataset = fiberEntries.front().location;
    sources.lasagnaDataset = vpkg->selectedLasagnaDataset();
    sources.normalSource = vpkg->annotationNormalSource();
    sources.annotationShapeZYX = annotationShapeZYX(_state);
    sources.memoryCache = _state->volumeMemoryCache();
    return sources;
}

std::optional<LineAnnotationController::ResolvedFiberOptimizationInputs>
LineAnnotationController::resolveFiberOptimizationInputs(
    const std::string& fallbackNormalLocation,
    const std::string& fallbackFiberLocation,
    QString* errorMessage) const
{
    return resolveFiberOptimizationInputs(fiberOptimizationInputSources(), fallbackNormalLocation,
                                          fallbackFiberLocation, errorMessage);
}

void LineAnnotationController::optimizeAndSaveFiberHeadless(
    HeadlessFiberOptimizationRequest request,
    HeadlessFiberCompletion completion)
{
    auto fail = [completion](const QString& message) {
        if (completion) completion(false, message, 0);
    };
    if (request.controlPointsL0.size() < 2) {
        fail(tr("A 2D line annotation needs at least two control points."));
        return;
    }
    for (size_t i = 0; i < request.controlPointsL0.size(); ++i) {
        if (!finitePoint(request.controlPointsL0[i])) {
            fail(tr("A line control point contains non-finite coordinates."));
            return;
        }
        for (size_t j = 0; j < i; ++j) {
            if (pointsApproximatelyEqual(request.controlPointsL0[i],
                                         request.controlPointsL0[j])) {
                fail(tr("A 2D line annotation needs at least two distinct points and "
                        "cannot contain duplicate controls."));
                return;
            }
        }
    }
    // With the fiber-follow model the spans are traced by it and both ends are
    // extended by the Line Annotation extrapolation distance; otherwise the
    // native tracer keeps the drawn controls as the fiber's bounds.
    const bool fiberFollow = fiberFollowEnabled();
    if (fiberFollow && !ensureFiberFollowService(true)) {
        fail(tr("The fiber-follow model could not start; see the log."));
        return;
    }
    if (!request.inputs.baseNormalSampler ||
        (!fiberFollow && (!request.inputs.traceNormalSampler || !request.inputs.predictions))) {
        fail(tr("Fiber optimization inputs are incomplete."));
        return;
    }
    vc3d::line_annotation::FiberModeOptimizationRequest tracerTemplate;
    tracerTemplate.traceToBaseScale = request.inputs.traceToBaseScale;
    double fiberFollowExtrapolation = 0.0;
    if (fiberFollow) {
        installFiberFollowTracer(tracerTemplate, {});
        QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
        fiberFollowExtrapolation = settings.value(
            vc3d::settings::line_annotation::EXTRAPOLATION_DISTANCE_VX,
            vc3d::settings::line_annotation::EXTRAPOLATION_DISTANCE_VX_DEFAULT).toDouble();
    }
    const auto attachment = _state ? _state->storeFor("fiber") : std::nullopt;
    if (!attachment) { fail(tr("Attach an object store before creating fibers.")); return; }
    auto shouldSave = std::move(request.shouldSave);
    const auto baseShapeZYX = request.inputs.fiberDataset
        ? request.inputs.fiberDataset->manifest().baseShapeZYX
        : request.inputs.normalDataset->manifest().baseShapeZYX;
    if (!baseShapeZYX) {
        fail(tr("Inference manifest must declare base_shape_zyx before creating fibers."));
        return;
    }

    // The traced points are in the inference dataset's base grid, which must be
    // the annotation volume's (the current volume mapped into it, to within one
    // of its voxels): the new fiber is bound there.
    nlohmann::json creationBinding;
    {
        const auto& annotation = _state->annotationVolume();
        const auto frameShape = annotationShapeZYX(_state);
        if (!annotation || !frameShape) { fail(tr("A reference volume with a known full-resolution shape is required to bind a new fiber.")); return; }
        for (int axis = 0; axis < 3; ++axis)
            if (std::abs(double((*baseShapeZYX)[2 - axis]) - double((*frameShape)[2 - axis])) > 1.0) {
                fail(tr("The inference dataset's base grid (%1 x %2 x %3 ZYX) is not volume %4's.")
                         .arg((*baseShapeZYX)[0]).arg((*baseShapeZYX)[1]).arg((*baseShapeZYX)[2])
                         .arg(QString::fromStdString(annotation->volume)));
                return;
            }
        creationBinding = {{"coordinates", vc::objects::volumeCoordinates(annotation->volume, 1.0)}};
    }

    struct HeadlessResult {
        bool ok = false;
        std::vector<vc3d::line_annotation::LineControlPoint> controls;
        std::vector<cv::Vec3d> line;
        QString error;
    };
    auto* watcher = new QFutureWatcher<HeadlessResult>(this);
    connect(watcher, &QFutureWatcher<HeadlessResult>::finished, this,
            [this, watcher, completion, attachment, creationBinding,
             shouldSave = std::move(shouldSave)]() mutable {
                HeadlessResult result = watcher->result();
                watcher->deleteLater();
                if (!result.ok) {
                    if (completion) completion(false, result.error, 0);
                    return;
                }
                if (!_state->objectStoreSession()->current(*attachment) || (shouldSave && !shouldSave())) {
                    if (completion) {
                        completion(false,
                                   tr("The Spiral preview or session changed before "
                                      "the annotation could be saved."),
                                   0);
                    }
                    return;
                }
                try {
                    StoredFiber fiber;
                    fiber.id = nextFiberId();
                    fiber.storePin = vc::objects::PinnedObject{*attachment,{attachment->storeUuid,{},fiber.uuid,0},{}};
                    fiber.username = currentFiberUsername();
                    fiber.startedAt = currentFiberDateTimeString();
                    fiber.sequence = nextFiberSequenceForUsername(fiber.username);
                    fiber.fileName=vc3d::line_annotation::fiberFileName(fiber.username,fiber.startedAt,fiber.sequence);
                    fiber.generation = 1;
                    fiber.optimizationMode =
                        vc3d::line_annotation::FiberOptimizationMode::NativeFiberTrace3d;
                    fiber.linePoints = std::move(result.line);
                    fiber.controlPoints.reserve(result.controls.size());
                    for (auto& control : result.controls) {
                        vc3d::line_annotation::StoredControlPoint stored{
                            control.volumePoint};
                        stored.segmentToNext = std::move(control.segmentToNext);
                        stored.tags = std::move(control.tags);
                        stored.displayNormal = control.displayNormal;
                        stored.direction = control.direction;
                        stored.displayNormalSource = control.displayNormalSource;
                        fiber.controlPoints.push_back(std::move(stored));
                    }
                    fiber.hvClassification = vc::fiber_tracer::classifyFiberHv(
                        vc3d::line_annotation::storedControlPointPositions(
                            fiber.controlPoints));
                    const uint64_t id = fiber.id;
                    std::vector<FiberSaveSnapshot> snapshots{makeFiberSaveSnapshot(fiber)};
                    snapshots.front().fiber.coordinateIdentity.update(creationBinding);
                    commitFiberStoreAction(snapshots);
                    applyCommittedFibers(snapshots);
                    refreshBranchLineViews(id);
                    if (completion) completion(true, {}, id);
                } catch (const std::exception& ex) {
                    if (completion) {
                        completion(false,
                                   tr("Could not save Spiral line annotation: %1")
                                       .arg(QString::fromUtf8(ex.what())),
                                   0);
                    }
                }
            });
    watcher->setFuture(QtConcurrent::run(
        [request = std::move(request),
         externalExtrapolation = std::move(tracerTemplate.externalExtrapolation),
         externalSegment = std::move(tracerTemplate.externalSegment),
         fiberFollowExtrapolation,
         breakExtrapolation = static_cast<double>(breakExtrapolationDistanceVxFromSettings())]() mutable {
            HeadlessResult output;
            try {
                vc::lasagna::LineOptimizationConfig config;
                const auto discretization = initialLineDiscretization(400);
                config.segmentsPerSide = discretization.segmentsPerSide;
                config.segmentLength = discretization.segmentLength;
                config.straightnessWeight = 0.1;
                config.tangentStraightnessWeight = 5.0;
                config.samplesPerSegment = 1;
                config.maxIterations = 1000;
                config.differentiableNormalSampling = true;
                config.printSolverProgress = false;

                std::vector<vc3d::line_annotation::LineControlPoint> controls;
                controls.reserve(request.controlPointsL0.size());
                for (size_t i = 0; i < request.controlPointsL0.size(); ++i) {
                    controls.emplace_back(static_cast<double>(i),
                                          request.controlPointsL0[i], i == 0, -1);
                }
                vc::lasagna::LineOptimizer initializer(
                    *request.inputs.baseNormalSampler);
                auto initialized = initializer.optimizeFromControlPoints(
                    vc3d::line_annotation::optimizerControlPoints(controls), config);
                std::vector<cv::Vec3d> initialLine;
                initialLine.reserve(initialized.line.points.size());
                for (const auto& point : initialized.line.points)
                    initialLine.push_back(point.position);
                size_t previous = 0;
                for (size_t i = 0; i < controls.size(); ++i) {
                    const size_t index = vc3d::fiber_line::nearestLinePointIndex(
                        initialLine, controls[i].volumePoint);
                    if (i > 0 && index <= previous) {
                        throw std::runtime_error(
                            "Lasagna initialization did not preserve control-point order");
                    }
                    previous = index;
                    controls[i].linePosition = static_cast<double>(index);
                    controls[i].optimizedIndex = static_cast<int>(index);
                }

                vc3d::line_annotation::FiberModeOptimizationRequest fiberRequest;
                fiberRequest.controlPoints = std::move(controls);
                fiberRequest.linePointsBase = std::move(initialLine);
                fiberRequest.predictions = request.inputs.predictions.get();
                fiberRequest.baseNormalSampler = request.inputs.baseNormalSampler.get();
                fiberRequest.traceNormalSampler = request.inputs.traceNormalSampler.get();
                fiberRequest.lasagnaConfig = config;
                fiberRequest.normalManifestLocation =
                    request.inputs.normalManifestLocation;
                fiberRequest.fiberManifestLocation =
                    request.inputs.fiberManifestLocation;
                fiberRequest.traceToBaseScale = request.inputs.traceToBaseScale;
                fiberRequest.globalMode =
                    vc3d::line_annotation::FiberOptimizationMode::NativeFiberTrace3d;
                fiberRequest.retainOpenTails = false;
                fiberRequest.extrapolationDistanceBaseVoxels = 0.0;
                fiberRequest.breakExtrapolationDistanceBaseVoxels = breakExtrapolation;
                if (externalSegment) {
                    fiberRequest.externalExtrapolation = std::move(externalExtrapolation);
                    fiberRequest.externalSegment = std::move(externalSegment);
                    fiberRequest.retainOpenTails = true;
                    fiberRequest.extrapolationDistanceBaseVoxels = fiberFollowExtrapolation;
                }
                auto optimized = vc3d::line_annotation::
                    optimizeFiberWithNativeFallback(std::move(fiberRequest));
                output.controls = std::move(optimized.controlPoints);
                output.line.reserve(optimized.optimization.line.points.size());
                for (const auto& point : optimized.optimization.line.points)
                    output.line.push_back(point.position);
                output.ok = true;
            } catch (const std::exception& ex) {
                output.error = QString::fromUtf8(ex.what());
            }
            return output;
        }));
}

fs::path LineAnnotationController::currentVolpkgRoot() const
{
    if (!_state || !_state->vpkg()) {
        return {};
    }
    const auto vpkg = _state->vpkg();
    const fs::path projectPath = vpkg->path();
    if (!projectPath.empty()) {
        return projectPath.parent_path();
    }
    return fs::path(vpkg->directory().string());
}

uint64_t LineAnnotationController::nextFiberId() const
{
    return ++_nextFiberRuntimeId;
}

uint64_t LineAnnotationController::nextFiberSequenceForUsername(const std::string& username) const
{
    const std::string normalized = vc3d::line_annotation::normalizedFiberUsername(username);
    uint64_t sequence = 1;
    const auto connection = _state ? _state->objectStoreSession() : nullptr;
    const auto attachment = _state ? _state->storeFor("fiber") : std::nullopt;
    if (attachment) {
        // Retired fibers keep their sequence: a label is never reissued.
        connection->readStore(*attachment, [&](const vc::objects::StoreReader& reader, const auto&) {
            vc::objects::ObjectSelection selection;
            selection.kind = "fiber";
            selection.includeRetired = true;
            for (const auto& object : reader.selectObjects(selection, std::vector<std::string>{"meta"})) {
                const auto source = nlohmann::json::parse(object.meta).value("source", nlohmann::json::object());
                if (vc3d::line_annotation::normalizedFiberUsername(source.value("username", std::string{"anon"})) == normalized)
                    sequence = std::max(sequence, source.value("sequence", uint64_t{0}) + 1);
            }
        });
    }
    for (const auto& pane : _panes) {
        if (!pane.session || pane.session->fiberSequence == 0) {
            continue;
        }
        if (vc3d::line_annotation::normalizedFiberUsername(pane.session->fiberUsername) == normalized) {
            sequence = std::max(sequence, pane.session->fiberSequence + 1);
        }
    }
    return sequence;
}

std::string LineAnnotationController::currentFiberUsername() const
{
    QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
    return vc3d::line_annotation::normalizedFiberUsername(
        settings.value(vc3d::settings::viewer::USERNAME,
                       vc3d::settings::viewer::USERNAME_DEFAULT).toString().toStdString());
}

std::string LineAnnotationController::currentFiberDateTimeString()
{
    return QDateTime::currentDateTimeUtc()
        .toString(QStringLiteral("yyyyMMddTHHmmsszzz"))
        .toStdString();
}

void LineAnnotationController::ensureSessionFiberIdentity(LineAnnotationSession& session)
{
    if (!session.storePin && _state) {
        const auto attachment = _state->storeFor("fiber");
        if (!attachment) throw std::runtime_error("Open a project (or choose a fiber store) before editing fibers");
        session.storePin = vc::objects::PinnedObject{*attachment, {attachment->storeUuid, {}, session.fiberUuid, 0}, {}};
    }
    if (!session.fiberFileName.empty()) {
        if (session.fiberUsername.empty()) {
            session.fiberUsername = "anon";
        }
        return;
    }

    session.fiberUsername = currentFiberUsername();
    session.fiberStartedAt = currentFiberDateTimeString();
    session.fiberSequence = nextFiberSequenceForUsername(session.fiberUsername);
    session.fiberFileName = vc3d::line_annotation::fiberFileName(
        session.fiberUsername, session.fiberStartedAt, session.fiberSequence);
}

std::vector<std::vector<cv::Vec3f>>
LineAnnotationController::generatedBranchLinePointsForSession(
    const LineAnnotationSession& session) const
{
    std::vector<std::vector<cv::Vec3f>> branches;
    if (!session.showLinkedLineOverlays) {
        return branches;
    }
    std::unordered_set<uint64_t> seenFiberIds;

    // Linked fibers are drawn between their outer control points only; the
    // extrapolated tails stay hidden like their intersection markers.
    auto linePointsForFiber = [this](uint64_t fiberId) -> std::vector<cv::Vec3d> {
        for (const auto& pane : _panes) {
            if (!pane.session || pane.session->fiberId != fiberId ||
                pane.session->optimizedLine.points.empty()) {
                continue;
            }
            std::vector<cv::Vec3d> points;
            points.reserve(pane.session->optimizedLine.points.size());
            for (const auto& point : pane.session->optimizedLine.points) {
                points.push_back(point.position);
            }
            std::vector<cv::Vec3d> controls;
            controls.reserve(pane.session->controlPoints.size());
            for (const auto& control : pane.session->controlPoints) {
                controls.push_back(control.volumePoint);
            }
            return vc3d::line_annotation::linePointsBetweenOuterControlPoints(points, controls);
        }
        const auto fiber = readStoredFiber(fiberId, true);
        if (!fiber) {
            return {};
        }
        return vc3d::line_annotation::linePointsBetweenOuterControlPoints(
            fiber->linePoints,
            vc3d::line_annotation::storedControlPointPositions(fiber->controlPoints));
    };

    for (const auto& branch : session.branches) {
        if (branch.branchFiberId == 0 || !seenFiberIds.insert(branch.branchFiberId).second) {
            continue;
        }
        if (!branch.branchInVolume) continue;
        std::vector<cv::Vec3d> linePoints = linePointsForFiber(branch.branchFiberId);
        if (linePoints.size() >= 2) {
            branches.push_back(generatedLinePoints(linePoints));
        }
    }
    return branches;
}

void LineAnnotationController::refreshBranchLineViews(uint64_t changedFiberId)
{
    for (const auto& pane : _panes) {
        if (!pane.session || !pane.dialog) {
            continue;
        }
        bool relevant = changedFiberId == 0 || pane.session->fiberId == changedFiberId;
        if (!relevant) {
            relevant = std::any_of(pane.session->branches.begin(),
                                   pane.session->branches.end(),
                                   [changedFiberId](const FiberBranchRef& branch) {
                                       return branch.branchFiberId == changedFiberId;
                                   });
        }
        if (!relevant) {
            continue;
        }
        pane.dialog->setGeneratedBranchOverlayData(
            controlMarkersForSession(*pane.session),
            generatedBranchLinePointsForSession(*pane.session),
            generatedBranchLinkMarkers(pane.session->branches),
            true,
            generatedSpanAlignmentMetricsForSession(*pane.session));
    }
}

// Worker-owned copies of cache indexes. Geometry entries themselves are immutable
// and shared; neither this context nor its helpers consult CState or a dialog.
struct LineAnnotationController::FiberReadContext {
    std::shared_ptr<vc::objects::ObjectStoreSession> connection;
    std::optional<vc::objects::AttachmentIdentity> attachment;
    vc::objects::VolumeVoxels target;
    bool hasVolume = false;
    std::function<bool()> cancelled;
    // Called as the read decodes, with the fibers done and the fibers it was
    // asked for: how a long read reports its progress. From the reading
    // thread, so it must be cheap and must not throw.
    std::function<void(std::int64_t done, std::int64_t total)> progress;
    std::function<uint64_t(const std::string&)> idForUuid;
    std::unordered_map<std::string, StoredFiberPtr> cache;
    FiberDependencies dependencies;
    std::optional<vc::objects::FeedCursor> position;
    bool snapshotsInvalidated = false;
    // Test seam: validations answered from the store position alone vs listed.
    uint64_t fastValidations = 0, slowValidations = 0;
    // Entries this context decoded or confirmed (a worker merges only these).
    std::set<std::string> touched;
    // Hosted attachments cache the store's transforms until their poll sees a
    // transform change. Set before a decode: the store position up to which
    // that cache is known current (nullopt: not hosted / no volume; empty
    // store UUID: unknown, so the decode is returned but not cached).
    // GUI thread, hosted, inside a HostedStatusScope: answers the fast
    // path's status from the scope's memo (storedFibersShared). Unset: read it.
    std::function<vc::objects::StoreStatus(const vc::objects::StoreReader&)> fastStatus;
    // GUI thread: told of every other status this context reads (a newer
    // position ends the scope's memo).
    std::function<void(const vc::objects::StoreStatus&)> observedStatus;
    // The last validation's status came from the memo (not read just now).
    bool statusFromMemo = false;
    // GUI thread, hosted: the controller's view of the store (fiberStoreView);
    // validations answer from it and the attachment's transforms are current
    // through it.
    std::optional<vc::objects::FeedCursor> viewPosition;
    std::optional<vc::objects::FeedCursor> transformsCheckedAt;    // Test seam: called at named points of a read ("decode-heads",
    // "validate-status") so tests can interleave other writers.
    std::function<void(const char*)> testStage;
};

struct FiberMapSnapshotDecodeState {
    LineAnnotationController::FiberMapSnapshot snapshot;  // everything but the fibers, from begin
    std::optional<vc::project::AnnotationVolume> annotation;
    uint64_t packageGeneration = 0;
    LineAnnotationController::FiberReadContext read;
    LineAnnotationController::WorkerFiberIds ids;
    std::vector<LineAnnotationController::StoredFiberPtr> fibers;
    std::string error;
    // The caller's progress and cancellation, when it watches this read.
    std::shared_ptr<vc::fiber_graph::ScaffoldRunMonitor> monitor;
};

LineAnnotationController::FiberMapSnapshot LineAnnotationController::fiberMapSnapshot() const
{
    const auto decode = beginFiberMapSnapshot();
    decodeFiberMapSnapshot(*decode);
    return finishFiberMapSnapshot(*decode);
}

std::shared_ptr<LineAnnotationController::FiberMapSnapshotDecode> LineAnnotationController::beginFiberMapSnapshot() const
{
    auto decode = std::make_shared<FiberMapSnapshotDecode>();
    auto& snapshot = decode->snapshot;
    snapshot.generation = _fiberDataGeneration;
    decode->packageGeneration = _packageGeneration;

    // The map is laid out in the annotation volume (the catalog volume the
    // current volume shows, every pyramid level alike), at its voxel size.
    const auto annotation = _state ? _state->annotationVolume() : std::nullopt;
    decode->annotation = annotation;
    snapshot.hasAnnotationVolume = annotation.has_value();
    snapshot.hasFiberStore = _state && _state->storeFor("fiber").has_value();
    if (!annotation) return decode;
    snapshot.annotationVolume = annotation->volume;
    snapshot.voxelSizeUm = annotation->voxelSizeUm;
    if (snapshot.voxelSizeUm) {
        Logger()->info("Fiber map: laid out in volume {} at {:g} um per voxel", annotation->volume, *snapshot.voxelSizeUm);
    } else {
        Logger()->info("Fiber map: no voxel size available; the map will report "
                       "lengths in voxels");
    }

    // The scroll's z extent in that same volume, so it pairs with voxelSizeUm.
    if (const auto frameShape = annotationShapeZYX(_state))
        snapshot.annotationZSlices = static_cast<int>((*frameShape)[0]);

    // Which catalog volume this is, for the map's winding sense.
    snapshot.catalogVolume = fiberMapCatalogVolume();

    // The store read itself (every store fiber, decoded in the current volume)
    // is prepared here and run by decodeFiberMapSnapshot.
    decode->read.connection = _state->objectStoreSession();
    decode->read.attachment = _state->storeFor("fiber");
    decode->read.hasVolume = bool(_state->currentVolume());
    decode->read.target = _state->annotationVolume().value_or(vc::project::AnnotationVolume{});
    seedWorkerFiberRead(decode->read, decode->ids);
    return decode;
}

void LineAnnotationController::watchFiberMapSnapshot(FiberMapSnapshotDecode& decode,
                                                     std::shared_ptr<vc::fiber_graph::ScaffoldRunMonitor> monitor)
{
    decode.monitor = std::move(monitor);
}

void LineAnnotationController::decodeFiberMapSnapshot(FiberMapSnapshotDecode& decode)
{
    if (!decode.annotation || !decode.read.attachment) return;
    // The caller's monitor, when it gave one: the read is the first long
    // stage of an Update and reports and stops like every other.
    if (decode.monitor) {
        auto monitor = decode.monitor;
        decode.read.cancelled = [monitor]() { return monitor->cancelled(); };
        decode.read.progress = [monitor](std::int64_t done, std::int64_t total) {
            monitor->report(done, total);
        };
        monitor->enter("reading the fibers");
    }
    try {
        useWorkerFiberIds(decode.read, decode.ids);
        QElapsedTimer contextTimer;
        contextTimer.start();
        decode.fibers = storedFibersInContext(decode.read, std::nullopt, true);
        Logger()->info("fiber read: storedFibersInContext {} ms", contextTimer.elapsed());
    } catch (const std::exception& error) {
        decode.error = error.what();
    }
    decode.read.idForUuid = {};
}

LineAnnotationController::FiberMapSnapshot LineAnnotationController::finishFiberMapSnapshot(FiberMapSnapshotDecode& decode) const
{
    FiberMapSnapshot snapshot = std::move(decode.snapshot);
    if (!decode.annotation) return snapshot;
    const auto& annotation = decode.annotation;
    if (!decode.error.empty()) throw std::runtime_error(decode.error);
    const auto current = _state ? _state->annotationVolume() : std::nullopt;
    if (!_state || decode.packageGeneration != _packageGeneration || decode.read.attachment != _state->storeFor("fiber") ||
        !current || vc::objects::VolumeVoxels(*current) != vc::objects::VolumeVoxels(*decode.annotation) ||
        decode.read.hasVolume != bool(_state->currentVolume()))
        throw std::runtime_error("The project changed while the fiber map read its fibers");
    // Runtime ids (decoder order), then the decodes the worker confirmed or
    // made join the GUI cache like a side-strip query's.
    assignWorkerFiberIds(decode.ids);
    remapWorkerFiberCache(decode.read, decode.ids);
    auto fibers = std::move(decode.fibers);
    for (auto& fiber : fibers) {
        const auto cached = decode.read.cache.find(fiber->uuid);
        fiber = cached != decode.read.cache.end() ? cached->second : withRuntimeFiberIds(fiber, decode.ids);
    }
    mergeWorkerFiberRead(decode.read);
    if (decode.read.snapshotsInvalidated) _sideStripStoredSnapshotCache.clear();

    // The map covers every store fiber bound to the current volume.
    std::erase_if(fibers, [&](const StoredFiberPtr& fiber) { return !fiber->editorError.empty() || !fiberInVolume(*fiber); });
    std::unordered_set<uint64_t> boundIds;
    boundIds.reserve(fibers.size());
    for (const auto& fiber : fibers) boundIds.insert(fiber->id);

    snapshot.fibers.reserve(fibers.size());
    for (const auto& shared : fibers) {
        const StoredFiber& fiber = *shared;
        const StoredFiber& display = fiber;
        FiberMapFiber entry;
        entry.id = fiber.id;
        // The user part of the label comes from the file name, not the
        // username field: for some fibers the two disagree and the file name
        // is what the fiber panel shows.
        entry.fileName = fiber.fileName;
        entry.uuid = fiber.uuid;
        if (fiber.storePin) entry.version = fiber.storePin->reference().version;
        const QString stem =
            vc3d::displayStemForFiberFile(QString::fromStdString(fiber.fileName));
        const int separator = stem.indexOf(QLatin1Char('_'));
        entry.label = QStringLiteral("%1-%2")
                          .arg(separator >= 0 ? stem.left(separator) : stem)
                          .arg(fiber.sequence);
        switch (vc::fiber_tracer::effectiveFiberHvTag(fiber.hvClassification, fiber.manualHvTag)) {
        case vc::fiber_tracer::FiberHvTag::H:
            entry.hvTag = 'H';
            break;
        case vc::fiber_tracer::FiberHvTag::V:
            entry.hvTag = 'V';
            break;
        case vc::fiber_tracer::FiberHvTag::Unknown:
        default:
            entry.hvTag = '?';
            break;
        }
        entry.controlPoints.assign(display.controlPoints.begin(), display.controlPoints.end());
        entry.linePoints = display.linePoints;
        for (auto& point : entry.controlPoints) point = inAnnotationVolume(*annotation, point);
        for (auto& point : entry.linePoints) point = inAnnotationVolume(*annotation, point);
        const size_t spanCount =
            fiber.controlPoints.empty() ? 0 : fiber.controlPoints.size() - 1;
        entry.tracedSegments.reserve(spanCount);
        for (size_t i = 0; i < spanCount; ++i) {
            entry.tracedSegments.push_back(vc3d::line_annotation::isAcceptedNativeTrace(
                fiber.controlPoints[i].segmentToNext));
        }
        entry.kollesisTerminations.reserve(fiber.controlPoints.size());
        for (const auto& control : fiber.controlPoints) {
            entry.kollesisTerminations.push_back(vc3d::line_annotation::hasControlPointTag(
                control.tags, vc3d::line_annotation::kKollesisTerminationTag));
        }
        entry.breaks.reserve(fiber.controlPoints.size());
        for (const auto& control : fiber.controlPoints) {
            entry.breaks.push_back(vc3d::line_annotation::hasControlPointTag(
                control.tags, vc3d::line_annotation::kBreakTag));
        }
        entry.gapSegments.reserve(spanCount);
        entry.damagedSegments.reserve(spanCount);
        for (size_t i = 0; i < spanCount; ++i) {
            entry.gapSegments.push_back(
                vc3d::line_annotation::spanIsGap(fiber.controlPoints[i].segmentToNext));
            entry.damagedSegments.push_back(
                vc3d::line_annotation::spanIsDamaged(fiber.controlPoints[i].segmentToNext));
        }
        for (const FiberBranchRef& branch : fiber.branches) {
            if (boundIds.count(branch.branchFiberId) == 0) {
                continue;
            }
            entry.links.push_back(FiberMapLink{branch.controlPointIndex,
                                               branch.branchFiberId,
                                               branch.branchControlPointIndex,
                                               branch.pending,
                                               branch.adjacent,
                                               branch.autoLink,
                                               branch.edgeUuid});
        }
        snapshot.fibers.push_back(std::move(entry));
    }

    // Which umbilicus resolves, which frame it is in, and what to say about it
    // are one question with several exits, answered by umbilicusForSnapshot()
    // so this function stays the data export it reads as.
    SnapshotUmbilicus umbilicus = umbilicusForSnapshot(annotation->volume);
    snapshot.umbilicusMessage = std::move(umbilicus.message);
    snapshot.umbilicusLabel = std::move(umbilicus.label);
    snapshot.umbilicusCenters = std::move(umbilicus.centers);
    snapshot.umbilicusHandedness = umbilicus.handedness;
    snapshot.umbilicusUuid = std::move(umbilicus.uuid);
    snapshot.umbilicusVersion = umbilicus.version;
    return snapshot;
}


struct LineAnnotationController::FiberPublication {
    FiberCommitJob job;
    FiberCommitResult result;
    std::exception_ptr error;
    // The decodes of what the commit changed (the edited fibers and their
    // link targets, with lines), read after it on the worker.
    FiberReadContext read;
    WorkerFiberIds ids;
    std::vector<std::string> decode;
    bool decoded = false;
    uint64_t packageGeneration = 0;
    FiberCommitConfirm confirm;
    bool joinGaveUp = false;
    QFuture<void> future;
};

bool LineAnnotationController::deferDuringPublication(std::function<void()> work, const std::string& surfaceName,
                                                      const std::string& saveKey)
{
    if (!_publication) return false;
    if (!saveKey.empty() && std::any_of(_afterPublication.begin(), _afterPublication.end(),
                                        [&](const auto& deferred) { return deferred.saveKey == saveKey; }))
        return true;
    _afterPublication.push_back({surfaceName, std::move(work), saveKey});
    if (!surfaceName.empty())
        if (auto* pane = paneForSurface(surfaceName); pane && pane->session) syncDialogLineSolveActivity(*pane->session);
    return true;
}

bool LineAnnotationController::hasDeferredWork(const std::string& surfaceName) const
{
    return std::any_of(_afterPublication.begin(), _afterPublication.end(),
                       [&](const auto& deferred) { return deferred.surfaceName == surfaceName; }) ||
        std::any_of(_deferredControlEdits.begin(), _deferredControlEdits.end(),
                    [&](const auto& deferred) { return deferred.surfaceName == surfaceName; });
}

bool LineAnnotationController::sessionAwaitsLanding(const LineAnnotationSession& session) const
{
    // Something that ends by itself: the publication's install, a running
    // solve's landing, a scheduled solve dispatch.
    return _publication || session.taskState == LineAnnotationSession::TaskState::Running || session.watcher ||
        session.solveDispatchScheduled;
}

bool LineAnnotationController::controlEditWaits(const LineAnnotationSession& session) const
{
    if (!sessionAwaitsLanding(session)) return false;
    // When the pane is about to be saved for good or removed (quit's
    // save-all, a package switch), an edit that only waits for a solve not
    // yet dispatched is applied instead: nothing would land for it in time.
    return !(_applyControlEditsBeforeDispatch && !_publication &&
             session.taskState != LineAnnotationSession::TaskState::Running && !session.watcher);
}

bool LineAnnotationController::deferControlEdit(const LineAnnotationSession& session,
                                                const std::vector<size_t>& controlIndices,
                                                std::function<void(const std::vector<size_t>&)> replay)
{
    if (!controlEditWaits(session)) return false;
    DeferredControlEdit edit;
    edit.surfaceName = session.surfaceName;
    for (const auto index : controlIndices) {
        if (index >= session.controlPoints.size()) return false;
        const auto& control = session.controlPoints[index];
        if (control.identity == 0) control.identity = _nextControlIdentity++;
        edit.identities.push_back(control.identity);
    }
    edit.replay = std::move(replay);
    _deferredControlEdits.push_back(std::move(edit));
    syncDialogLineSolveActivity(session);
    return true;
}

bool LineAnnotationController::applyDeferredControlEditsNow(const std::string& surfaceName, bool beforeDispatch)
{
    QScopedValueRollback<bool> mode(_applyControlEditsBeforeDispatch, beforeDispatch);
    // Each replay may start a background save, behind which the pane's next
    // queued edit waits: joined and drained in turn until none is left or
    // none can be applied (one that waits for a solve stays queued).
    const auto queued = [&] {
        return std::count_if(_deferredControlEdits.begin(), _deferredControlEdits.end(),
                             [&](const auto& edit) { return edit.surfaceName == surfaceName; });
    };
    // The drain serves every pane in order: another pane's replay can start
    // the save this pane's edit then waits behind, so the loop goes on while
    // any pane's queue shrinks.
    bool applied = false;
    for (auto left = queued(); left > 0;) {
        const auto all = _deferredControlEdits.size();
        joinPublication();
        drainDeferredControlEdits();
        const auto now = queued();
        if (now < left) applied = true;
        else if (_deferredControlEdits.size() >= all) break;
        left = now;
    }
    // The last replay's save hands its stored version to the pane's session
    // while the pane still exists (the caller may be about to remove it).
    if (applied) joinPublication();
    return applied;
}

void LineAnnotationController::settleDeferredControlEdits(const std::string& surfaceName)
{
    // For a pane about to be saved for good or removed. A replay can start a
    // solve (a gap edit) that the pane's next queued edit waits for: that
    // solve is awaited and landed, then the rest is applied. The solve of
    // the last replay is awaited too, or the pane would go (or be saved)
    // with the edit's tags stored and its line not solved for them.
    const auto awaitSolve = [&](bool dispatchScheduled) {
        auto* pane = paneForSurface(surfaceName);
        for (int solves = 0; solves < 16 && pane && pane->session; ++solves) {
            if (dispatchScheduled && !pane->session->watcher && pane->session->solveDispatchScheduled) {
                dispatchPendingSolve(surfaceName);
                pane = paneForSurface(surfaceName);
            }
            if (!pane || !pane->session || !pane->session->watcher) break;
            pane->session->watcher->waitForFinished();
            finishOptimization(surfaceName);
            pane = paneForSurface(surfaceName);
        }
    };
    bool applied = false;
    for (int pass = 0; pass < 64; ++pass) {
        if (std::none_of(_deferredControlEdits.begin(), _deferredControlEdits.end(),
                         [&](const auto& edit) { return edit.surfaceName == surfaceName; }))
            break;
        awaitSolve(applied);
        if (!applyDeferredControlEditsNow(surfaceName, true)) break;
        applied = true;
    }
    if (!applied) return;
    awaitSolve(true);
    // That landing's save hands its version to the session while the pane exists.
    joinPublication();
}

void LineAnnotationController::scheduleDeferredControlEdits()
{
    if (_deferredControlEdits.empty() || _deferredControlEditDrainQueued) return;
    _deferredControlEditDrainQueued = true;
    QTimer::singleShot(0, this, [this] {
        _deferredControlEditDrainQueued = false;
        drainDeferredControlEdits();
    });
}

void LineAnnotationController::drainDeferredControlEdits()
{
    // A gap action in progress (inside its modal warning) ends first; it
    // schedules this drain again.
    if (_gapEditActive) return;
    // In order per pane; a pane that is still busy keeps its edits (and their
    // order) for its next landing.
    std::set<std::string> waiting;
    for (size_t i = 0; i < _deferredControlEdits.size();) {
        const auto surfaceName = _deferredControlEdits[i].surfaceName;
        if (waiting.contains(surfaceName)) { ++i; continue; }
        auto* pane = paneForSurface(surfaceName);
        if (!pane || !pane->session) {
            Logger()->warn("Line annotation: a queued tag change for closed pane {} was dropped", surfaceName);
            _deferredControlEdits.erase(_deferredControlEdits.begin() + std::ptrdiff_t(i));
            continue;
        }
        if (controlEditWaits(*pane->session)) {
            waiting.insert(surfaceName);
            ++i;
            continue;
        }
        auto edit = std::move(_deferredControlEdits[i]);
        _deferredControlEdits.erase(_deferredControlEdits.begin() + std::ptrdiff_t(i));
        const auto& controls = pane->session->controlPoints;
        std::vector<size_t> indices;
        for (const auto identity : edit.identities) {
            // The control itself, never another one at its position: a
            // control that is gone (deleted, or its session loaded again)
            // takes its queued edit with it.
            const auto found = std::find_if(controls.begin(), controls.end(),
                                            [&](const auto& control) { return control.identity == identity; });
            if (found != controls.end()) indices.push_back(size_t(found - controls.begin()));
        }
        if (indices.size() != edit.identities.size()) {
            // The warning is modal: the pane can be gone when it returns.
            showError(tr("A queued tag change was not applied: its control point changed in the meantime."),
                      pane->session->suppressErrorDialogs);
            if (auto* after = paneForSurface(surfaceName); after && after->session) syncDialogLineSolveActivity(*after->session);
            continue;
        }
        // The replay may start a solve or a save: the pane's later edits then
        // wait for that (checked on the next pass of this loop).
        // The session outlives the replay: a warning inside it (modal) can
        // let a reconcile discard the pane while the handler still uses it.
        const std::shared_ptr<LineAnnotationSession> keep = pane->session;
        edit.replay(indices);
        if (auto* after = paneForSurface(surfaceName); after && after->session) syncDialogLineSolveActivity(*after->session);
    }
}

void LineAnnotationController::requestFiberAlignmentMetricsAfterWorkerRead(uint64_t fiberId, int attempt)
{
    // A landing asks for the metrics of the fiber it shows. The request reads
    // the stored fiber from the store itself (several requests on a hosted
    // store): here that same read runs on a worker and the metrics start from
    // its answer. Every request is answered by a read made after it: one that
    // arrives during a read, like whatever would have dropped the request's
    // pending result meanwhile (the fiber's metrics invalidated, a store
    // change, another normal source or volume), makes the read again. After a
    // few such reads in a row the request reads on the GUI thread as before.
    const auto connection = _state ? _state->objectStoreSession() : nullptr;
    const auto attachment = _state ? _state->storeFor("fiber") : std::nullopt;
    const auto uuid = fiberUuidForId(fiberId);
    if (!connection || !attachment || !connection->hosted(*attachment) || uuid.empty() ||
        QThread::currentThread() != thread()) {
        requestFiberAlignmentMetrics(fiberId);
        return;
    }
    if (const auto [reading, started] = _alignmentMetricWorkerReads.emplace(fiberId, false); !started) {
        reading->second = true;
        return;
    }
    ++_alignmentMetricWorkerReadCount;
    struct Load {
        FiberReadContext read;
        WorkerFiberIds ids;
        std::vector<StoredFiber> fibers;
        bool ok = false;
    };
    auto load = std::make_shared<Load>();
    load->read.connection = connection;
    load->read.attachment = attachment;
    load->read.hasVolume = bool(_state->currentVolume());
    load->read.target = _state->annotationVolume().value_or(vc::project::AnnotationVolume{});
    // Known ids only: like the request's own read, this one uses no decode cache.
    seedWorkerFiberRead(load->read, load->ids);
    load->read.cache.clear(); load->read.dependencies.clear(); load->read.position.reset();
    const auto generation = _packageGeneration;
    const auto metricsGeneration = _fiberMetricsGeneration;
    // Any store change this controller learns of during the read (its own
    // saves, other clients' commits) may have replaced what the read saw.
    const auto dataGeneration = _fiberDataGeneration;
    auto* watcher = new QFutureWatcher<void>(this);
    connect(watcher, &QFutureWatcher<void>::finished, this,
            [this, watcher, load, fiberId, generation, metricsGeneration, dataGeneration, attempt] {
        watcher->deleteLater();
        const auto reading = _alignmentMetricWorkerReads.find(fiberId);
        const bool again = reading != _alignmentMetricWorkerReads.end() && reading->second;
        if (reading != _alignmentMetricWorkerReads.end()) _alignmentMetricWorkerReads.erase(reading);
        if (generation != _packageGeneration || !_state || _state->storeFor("fiber") != load->read.attachment) return;
        // Asked again as the landing asked: only for a pane that still shows
        // the stored fiber, and only if nothing answered in the meantime.
        const auto pane = std::find_if(_panes.begin(), _panes.end(), [&](const PaneRecord& candidate) {
            return candidate.session && candidate.session->fiberId == fiberId &&
                candidate.session->fiberMetricsMatchStoredFiber && !candidate.session->inspectionFrameOnly &&
                !candidate.session->modelOnly;
        });
        if (pane == _panes.end() || hasCachedAlignmentForFiber(fiberId) || isAlignmentPendingForFiber(fiberId)) return;
        const bool sameVolume = load->read.hasVolume == bool(_state->currentVolume()) &&
            load->read.target == vc::objects::VolumeVoxels(_state->annotationVolume().value_or(vc::project::AnnotationVolume{}));
        const bool overtaken = again || metricsGeneration != _fiberMetricsGeneration ||
            dataGeneration != _fiberDataGeneration || !sameVolume;
        if (overtaken && attempt < 3) {
            requestFiberAlignmentMetricsAfterWorkerRead(fiberId, attempt + 1);
            return;
        }
        if (overtaken || !load->ok) {
            // The request reads again itself and reports what fails.
            requestFiberAlignmentMetricsForFibers({fiberId});
            return;
        }
        assignWorkerFiberIds(load->ids);
        for (auto& fiber : load->fibers) {
            fiber.id = load->ids.runtimeIds.at(fiber.id);
            for (auto& branch : fiber.branches) branch.branchFiberId = load->ids.runtimeIds.at(branch.branchFiberId);
        }
        beginFiberAlignmentMetrics(std::move(load->fibers), pane->session->suppressErrorDialogs || _errorDialogsSuppressed);
    });
    watcher->setFuture(QtConcurrent::run([load, uuid] {
        try {
            useWorkerFiberIds(load->read, load->ids);
            load->fibers = readStoredFibersInContext(load->read, std::vector<std::string>{uuid}, true, nullptr);
            load->ok = true;
        } catch (const std::exception&) {
        }
        load->read.idForUuid = {};
    }));
}

bool LineAnnotationController::publishInBackground(std::vector<FiberSaveSnapshot>& snapshots)
{
    if (!_backgroundPublication || _publication || _activeFiberSaveBatch || QThread::currentThread() != thread()) return false;
    const auto connection = _state ? _state->objectStoreSession() : nullptr;
    const auto attachment = _state ? _state->storeFor("fiber") : std::nullopt;
    if (!connection || !attachment || !connection->hosted(*attachment)) return false;
    auto publication = std::make_shared<FiberPublication>();
    // Throws like the synchronous path when the edit cannot be prepared.
    publication->job = prepareFiberCommit(snapshots, {});
    publication->packageGeneration = _packageGeneration;
    for (const auto& edit : publication->job.edits) publication->decode.push_back(edit.fiber.uuid);
    for (const auto& target : publication->job.targets) publication->decode.push_back(target.uuid);
    publication->read.connection = connection;
    publication->read.attachment = attachment;
    publication->read.hasVolume = bool(_state->currentVolume());
    publication->read.target = _state->annotationVolume().value_or(vc::project::AnnotationVolume{});
    seedWorkerFiberRead(publication->read, publication->ids);
    _publication = publication;
    publication->future = QtConcurrent::run(&_publicationPool, [publication, connection] {
        try {
            publication->result = executeFiberCommit(publication->job, *connection, &publication->confirm);
        } catch (...) {
            publication->error = std::current_exception();
            return;
        }
        // Best effort: without them the GUI decodes what it needs itself.
        try {
            useWorkerFiberIds(publication->read, publication->ids);
            (void)storedFibersInContext(publication->read, publication->decode, true);
            publication->decoded = true;
        } catch (const std::exception&) {
        }
        publication->read.idForUuid = {};
    });
    auto* watcher = new QFutureWatcher<void>(this);
    connect(watcher, &QFutureWatcher<void>::finished, this, [this, watcher, publication] {
        watcher->deleteLater();
        if (_publication == publication) finishPublication(true);
    });
    watcher->setFuture(publication->future);
    return true;
}

namespace {
int64_t steadyNowMs()
{
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
}

bool LineAnnotationController::joinPublication()
{
    if (!_publication || QThread::currentThread() != thread()) return true;
    // A commit that is stored but not read back yet (the store stopped
    // answering) gets this long, once: the publication then stays in flight,
    // and the caller's operation fails instead of running on top of it.
    const auto started = steadyNowMs();
    while (!_publication->future.isFinished()) {
        if (_publication->confirm.retrying.load() &&
            (_publication->joinGaveUp || steadyNowMs() - started >= _confirmJoinPatienceMs)) {
            _publication->joinGaveUp = true;
            return false;
        }
        QThread::msleep(1);
    }
    // Installed inside the caller's operation: what was queued behind the
    // publication runs from the event loop, not inside that operation.
    finishPublication(false);
    return true;
}

QString LineAnnotationController::unconfirmedSaveMessage()
{
    return tr("The object store has not confirmed the previous save yet; try again in a moment.");
}

bool LineAnnotationController::joinPublicationOrReport(bool suppressDialog)
{
    if (joinPublication()) return true;
    showError(unconfirmedSaveMessage(), suppressDialog);
    return false;
}

void LineAnnotationController::settlePublicationWork()
{
    // Everything accepted so far reaches the store: the running save, then
    // the saves queued behind it, each in turn.
    if (QThread::currentThread() != thread()) return;
    // Tag edits queued behind those saves are applied (and saved) too; one
    // that waits for a solve stays queued.
    bool applied = true;
    for (int pass = 0; pass < 64 && (applied || _publication || !_afterPublication.empty() ||
                                     !_eventsDuringPublication.empty()); ++pass) {
        if (!joinPublication()) break;
        drainAfterPublication();
        std::set<std::string> surfaces;
        for (const auto& edit : _deferredControlEdits) surfaces.insert(edit.surfaceName);
        applied = false;
        for (const auto& surface : surfaces) applied |= applyDeferredControlEditsNow(surface);
    }
}

void LineAnnotationController::abandonPublication()
{
    if (!_publication) return;
    _publication->confirm.stop.store(true);
    _publication->future.waitForFinished();
    _publication.reset();
    _closedPanePublication.reset();
    _afterPublication.clear();
    _closingSurfaces.clear();
    _deferredControlEdits.clear();
    _eventsDuringPublication.clear();
}

void LineAnnotationController::installPublication(FiberPublication& publication)
{
    const auto viewBefore = _fiberStoreView;
    installFiberCommit(publication.job, publication.result);
    applyCommittedFibers(publication.job.edits, false);
    // The view moved to this commit: its event has nothing to add.
    const auto& receipt = publication.result.receipt;
    if (receipt.commitSequence && _fiberStoreView && viewBefore &&
        _fiberStoreView->sequence == *receipt.commitSequence && viewBefore->sequence + 1 == *receipt.commitSequence) {
        if (_installedPublicationSequences.size() > 256) _installedPublicationSequences.clear();
        _installedPublicationSequences.insert(*receipt.commitSequence);
    }
    if (publication.decoded) {
        assignWorkerFiberIds(publication.ids);
        remapWorkerFiberCache(publication.read, publication.ids);
        mergeWorkerFiberRead(publication.read);
        if (publication.read.snapshotsInvalidated) _sideStripStoredSnapshotCache.clear();
    }
    for (const auto& edit : publication.job.edits) {
        invalidateFiberAlignmentMetrics(edit.fiber.id, true);
        for (const auto& pane : _panes)
            if (pane.session && pane.session->fiberId == edit.fiber.id) pushFiberUiState(pane);
        refreshBranchLineViews(edit.fiber.id);
    }
    // What the commit's store event would have announced.
    emit fibersChanged();
    // Fibers another client revised before a delayed read-back: reconciled
    // as any external change.
    if (!publication.result.superseded.empty())
        QTimer::singleShot(0, this, [this, superseded = publication.result.superseded] {
            // A fiber this commit created has no stored pin for the
            // reconcile to compare: its pane is loaded again here.
            std::vector<uint64_t> created;
            for (const auto& pane : _panes)
                if (pane.session && superseded.contains(pane.session->fiberUuid) &&
                    !(pane.session->storePin && pane.session->storePin->stored()) &&
                    std::find(_closingSurfaces.begin(), _closingSurfaces.end(), pane.surfaceName) == _closingSurfaces.end())
                    created.push_back(pane.session->fiberId);
            if (!created.empty()) {
                discardFiberPanes(created);
                for (const auto id : created)
                    if (ensureFiberInVolume(id, false)) openFiber(id);
            }
            refreshChangedStoreFibers();
        });
}

void LineAnnotationController::finishPublication(bool drainNow)
{
    if (!_publication) return;
    const auto publication = std::move(_publication);
    _publication.reset();
    if (_closedPanePublication == publication) _closedPanePublication.reset();
    try {
        if (publication->error) std::rethrow_exception(publication->error);
        if (publication->packageGeneration == _packageGeneration && _state &&
            _state->storeFor("fiber") == publication->job.attachment)
            installPublication(*publication);
    } catch (const std::exception& ex) {
        // As a failed synchronous save: counted (destructive follow-ups
        // check it), nothing cached is trusted, open panes are reconciled.
        ++_fiberSaveFailureCount;
        _storedFiberDecodeCache.clear();
        _storedFiberDependencies.clear();
        _fiberStoreView.reset();
        _fiberStoreViewAttachment.reset();
        showError(tr("Could not save fiber: %1").arg(QString::fromStdString(ex.what())));
        // After the warning: run from inside its modal loop, the reconcile
        // could discard a session an operation further up is still using.
        QTimer::singleShot(0, this, [this] { refreshChangedStoreFibers(); });
    }
    if (drainNow) {
        drainAfterPublication();
    } else if (!_publicationDrainQueued &&
               (!_afterPublication.empty() || !_eventsDuringPublication.empty() || !_deferredControlEdits.empty())) {
        _publicationDrainQueued = true;
        QTimer::singleShot(0, this, [this] {
            _publicationDrainQueued = false;
            drainAfterPublication();
        });
    }
}

void LineAnnotationController::drainAfterPublication()
{
    // The held commit events first (in order), then the queued work until
    // one of them starts the next publication (the rest waits for that one).
    while (!_publication && !_eventsDuringPublication.empty()) {
        const auto event = std::move(_eventsDuringPublication.front());
        _eventsDuringPublication.erase(_eventsDuringPublication.begin());
        handleFiberStoreCommitEvent(event);
    }
    while (!_publication && !_afterPublication.empty()) {
        // Link metadata saves first, as in a placement itself: the session
        // save behind one then finds its fiber already stored.
        auto next = std::find_if(_afterPublication.begin(), _afterPublication.end(),
                                 [](const auto& deferred) { return deferred.saveKey.starts_with("meta:"); });
        if (next == _afterPublication.end())
            next = std::find_if(_afterPublication.begin(), _afterPublication.end(),
                                [](const auto& deferred) { return !deferred.saveKey.empty(); });
        if (next == _afterPublication.end()) next = _afterPublication.begin();
        const auto deferred = std::move(*next);
        _afterPublication.erase(next);
        deferred.work();
        if (!deferred.surfaceName.empty())
            if (auto* pane = paneForSurface(deferred.surfaceName); pane && pane->session)
                syncDialogLineSolveActivity(*pane->session);
    }
    scheduleDeferredControlEdits();
}

struct LineAnnotationController::SideStripLoadContext {
    FiberReadContext read;
    uint64_t packageGeneration = 0, dataGeneration = 0, snapshotClock = 0;
    struct OpenFiber {
        uint64_t id, revision, epoch;
        std::vector<cv::Vec3d> points, controls;
    };
    std::vector<OpenFiber> open;
    std::vector<StoredFiberPtr> stored;
    WorkerFiberIds workerIds;
    std::optional<SideStripReuseEntry> reuse;
    std::unordered_map<uint64_t, SideStripSnapshotCacheEntry> storedSnapshots, sessionSnapshots;
    std::string sourceUuid;
    std::vector<std::string> styleUuids;
    std::string error;
};

bool LineAnnotationController::sideStripContextCurrent(const SideStripLoadContext& load) const
{
    return _state && load.packageGeneration == _packageGeneration &&
        load.dataGeneration == _fiberDataGeneration &&
        load.read.attachment == _state->storeFor("fiber") &&
        load.read.target == vc::objects::VolumeVoxels(_state->annotationVolume().value_or(vc::project::AnnotationVolume{}));
}

LineAnnotationController::SideStripFiberSnapshot LineAnnotationController::makeSideStripSnapshot(uint64_t id,
                             uint64_t generation,
                             const std::vector<cv::Vec3d>& linePoints,
                             const std::vector<cv::Vec3d>& controlPoints)
{
    // Other fibers take part only between their outer control points:
    // extrapolated tails must not produce intersection markers.
    const std::vector<cv::Vec3d> controlledSpan =
        vc3d::line_annotation::linePointsBetweenOuterControlPoints(linePoints,
                                                                   controlPoints);
    auto polyline = std::make_shared<vc::fiber_tracer::FiberPolyline>();
    polyline->id = id;
    polyline->generation = std::max<uint64_t>(uint64_t{1}, generation);
    polyline->points = controlledSpan;
    SideStripFiberSnapshot snapshot;
    snapshot.geometryHash = sideStripFiberGeometryHash(*polyline);
    snapshot.polyline = std::move(polyline);
    return snapshot;
}

std::vector<LineAnnotationController::SideStripFiberSnapshot>
LineAnnotationController::fiberSnapshotsForSideStripQuery(const std::vector<StoredFiber>& stored) const
{
    // Per-fiber memoization: a snapshot (and its geometry hash) is rebuilt
    // only when the fiber's geometry actually changed - the stored copy by
    // its save generation (plus the package generation, since a package
    // switch brings another fiber list), an open session by its line revision and
    // edit epoch. Unchanged fibers cost two integer compares per query
    // instead of a full polyline deep copy plus per-point hashing. The
    // caches are GUI-thread-only (like all controller state); workers only
    // ever hold the immutable shared snapshots.
    std::map<uint64_t, SideStripFiberSnapshot> byId;


    std::unordered_map<uint64_t, uint64_t> storedGenerations;
    for (const auto& fiber : stored) {
        storedGenerations[fiber.id] = fiber.generation;
        if (fiber.id == 0 || fiber.linePoints.size() < 2) {
            continue;
        }
        auto cached = _sideStripStoredSnapshotCache.find(fiber.id);
        if (cached == _sideStripStoredSnapshotCache.end() ||
            cached->second.validityA != fiber.generation ||
            cached->second.validityB != _packageGeneration) {
            SideStripSnapshotCacheEntry entry;
            entry.validityA = fiber.generation;
            entry.validityB = _packageGeneration;
            entry.snapshot = makeSideStripSnapshot(
                fiber.id,
                fiber.generation,
                fiber.linePoints,
                vc3d::line_annotation::storedControlPointPositions(
                    fiber.controlPoints));
            cached = _sideStripStoredSnapshotCache
                         .insert_or_assign(fiber.id, std::move(entry))
                         .first;
        }
        cached->second.lastUse = ++_sideStripSnapshotClock;
        byId[fiber.id] = cached->second.snapshot;
    }

    std::unordered_set<uint64_t> liveSessionIds;
    for (const auto& pane : _panes) {
        const auto& session = pane.session;
        if (!session || session->fiberId == 0 || session->optimizedLine.points.size() < 2) {
            continue;
        }
        liveSessionIds.insert(session->fiberId);
        auto cached = _sideStripSessionSnapshotCache.find(session->fiberId);
        if (cached == _sideStripSessionSnapshotCache.end() ||
            cached->second.validityA != session->lineRevision ||
            cached->second.validityB != session->solveQueue.epoch()) {
            uint64_t generation = 1;
            if (const auto it = storedGenerations.find(session->fiberId); it != storedGenerations.end()) {
                generation = std::max<uint64_t>(uint64_t{1}, it->second + 1);
            }

            std::vector<cv::Vec3d> linePoints;
            linePoints.reserve(session->optimizedLine.points.size());
            for (const auto& point : session->optimizedLine.points) {
                linePoints.push_back(point.position);
            }
            std::vector<cv::Vec3d> controlPoints;
            controlPoints.reserve(session->controlPoints.size());
            for (const auto& control : session->controlPoints) {
                controlPoints.push_back(control.volumePoint);
            }
            SideStripSnapshotCacheEntry entry;
            entry.validityA = session->lineRevision;
            entry.validityB = session->solveQueue.epoch();
            entry.snapshot = makeSideStripSnapshot(session->fiberId,
                                          generation,
                                          linePoints,
                                          std::move(controlPoints));
            cached = _sideStripSessionSnapshotCache
                         .insert_or_assign(session->fiberId, std::move(entry))
                         .first;
        }
        byId[session->fiberId] = cached->second.snapshot;
    }

    // Retain stored snapshots across strips; only closed sessions disappear.
    trimSideStripSnapshots(_sideStripStoredSnapshotCache);
    std::erase_if(_sideStripSessionSnapshotCache, [&](const auto& item) {
        return liveSessionIds.find(item.first) == liveSessionIds.end();
    });

    std::vector<SideStripFiberSnapshot> snapshots;
    snapshots.reserve(byId.size());
    for (auto& [id, snapshot] : byId) {
        (void)id;
        snapshots.push_back(std::move(snapshot));
    }
    return snapshots;
}

void LineAnnotationController::handleGeneratedSideStripIntersectionQuery(
    const std::string& surfaceName)
{
    if (!_pendingSideStripQuerySurfaces.insert(surfaceName).second) {
        return;
    }
    QTimer::singleShot(kSideStripQueryDebounceMs, this, [this, surfaceName]() {
        _pendingSideStripQuerySurfaces.erase(surfaceName);
        dispatchSideStripIntersectionQuery(surfaceName);
    });
}

QString LineAnnotationController::sideStripQueryFingerprint(
    const std::string& surfaceName,
    const cv::Mat_<cv::Vec3f>* stripPoints) const
{
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << surfaceName << '|'
        << reinterpret_cast<std::uintptr_t>(stripPoints) << '|'
        << (stripPoints ? stripPoints->rows : 0) << 'x'
        << (stripPoints ? stripPoints->cols : 0) << '|'
        << _fiberDataGeneration;
    for (const auto& pane : _panes) {
        if (!pane.session) {
            continue;
        }
        const auto& session = *pane.session;
        uint64_t branchDigest = 0x4252414e43484653ULL;
        for (const auto& branch : session.branches) {
            combineSideStripHash(branchDigest,
                                 static_cast<uint64_t>(branch.controlPointIndex));
            combineSideStripHash(branchDigest, branch.branchFiberId);
            combineSideStripHash(branchDigest,
                                 static_cast<uint64_t>(branch.branchControlPointIndex));
            combineSideStripHash(branchDigest, branch.pending ? 1u : 0u);
            combineSideStripPointHash(branchDigest, cv::Vec3f(branch.controlPointPosition));
            combineSideStripPointHash(branchDigest, cv::Vec3f(branch.branchControlPointPosition));
            combineSideStripPointHash(branchDigest, cv::Vec3f(branch.branchControlPointDirection));
        }
        out << '|' << session.fiberId << ':'
            << session.solveQueue.epoch() << ':'
            << session.lineRevision << ':'
            << session.optimizedLine.points.size() << ':'
            << reinterpret_cast<std::uintptr_t>(session.optimizedLine.points.data())
            << ':' << branchDigest;
    }
    return QString::fromStdString(out.str());
}

void LineAnnotationController::invalidateSideStripQueries()
{
    // Requests stamped before this watermark are invalid: the running query
    // cancels cooperatively and its result is dropped. This is the ONLY
    // cancellation in the side-strip scheduler; a merely superseded query
    // runs to completion and publishes (render-job model). A surviving
    // pending request for an unrelated surface is protected by the fresh
    // re-stamp it receives when it starts.
    _sideStripInvalidationWatermark = ++_nextSideStripIntersectionToken;
    _latestSideStripIntersectionToken = _sideStripInvalidationWatermark;
    if (_sideStripInvalidationWatermarkAtomic) {
        _sideStripInvalidationWatermarkAtomic->store(
            _sideStripInvalidationWatermark, std::memory_order_relaxed);
    }
}

void LineAnnotationController::refreshLatestSideStripIntersectionToken()
{
    uint64_t latest = _sideStripIntersectionRunning
        ? _runningSideStripIntersectionToken
        : uint64_t{0};
    for (const auto& [surface, request] : _pendingSideStripIntersectionRequests) {
        (void)surface;
        latest = std::max(latest, request.token);
    }
    if (latest != 0) {
        _latestSideStripIntersectionToken = latest;
    }
}

void LineAnnotationController::dispatchSideStripIntersectionQuery(
    const std::string& surfaceName)
{
    auto* pane = paneForSurface(surfaceName);
    if (!pane || !pane->session || !pane->dialog) {
        return;
    }

    auto stripSurface = _state
        ? std::dynamic_pointer_cast<QuadSurface>(_state->surface(surfaceName))
        : nullptr;
    // An intentional clear must also invalidate: a query still running (or
    // queued) would otherwise pass the latest-token check when it finishes
    // and repaint the very markers the clear removed.
    const auto invalidateInFlightQueries = [this, &surfaceName]() {
        // Scoped to THIS surface: bump the watermark only when the running
        // query would deliver into the pane being cleared — an unrelated
        // pane's active query keeps running (its pending peers get
        // re-stamped above the watermark when they start).
        if (_sideStripIntersectionRunning &&
            _runningSideStripIntersectionSurfaceName == surfaceName) {
            invalidateSideStripQueries();
        }
        _pendingSideStripIntersectionRequests.erase(surfaceName);
        // The reuse entry must die with the clear: a later failed query
        // would otherwise restore markers this clear intentionally removed.
        _sideStripReuseCache.erase(surfaceName);
        refreshLatestSideStripIntersectionToken();
    };

    const auto* stripPointsPtr = stripSurface ? stripSurface->rawPointsPtr() : nullptr;
    if (!stripPointsPtr || stripPointsPtr->rows < 2 || stripPointsPtr->cols < 2) {
        invalidateInFlightQueries();
        pane->dialog->setGeneratedSideStripIntersectionResult(0);
        pane->dialog->setGeneratedFiberIntersectionMarkers({});
        return;
    }

    // Cheap pre-snapshot staleness gate: the precise cache checks below need
    // the request's hash, and the hash needs a deep copy of every loaded
    // fiber's polyline - the single most expensive step of this handler. Skip
    // both when nothing the query reads can have changed.
    const QString fingerprint =
        sideStripQueryFingerprint(surfaceName, stripPointsPtr);
    if (_sideStripIntersectionRunning &&
        // Not invalidated: an invalidated worker may still be draining, and
        // its fingerprint must not swallow a fresh dispatch. (The latest
        // intent is per surface now — another pane queueing does not make
        // this pane's identical running query stale.)
        _runningSideStripIntersectionToken > _sideStripInvalidationWatermark &&
        _runningSideStripIntersectionSurfaceName == surfaceName &&
        !_runningSideStripFingerprint.isEmpty() &&
        fingerprint == _runningSideStripFingerprint) {
        // The running query IS this surface's latest intent again; a queued
        // older intent (A -> B -> A) would otherwise still run and display
        // last.
        _pendingSideStripIntersectionRequests.erase(surfaceName);
        pane->dialog->setGeneratedSideStripIntersectionBusy(true);
        pane->dialog->setGeneratedSideStripIntersectionProgress(tr("already running"), 0, 0);
        return;
    }
    if (const auto pendingIt =
            _pendingSideStripIntersectionRequests.find(surfaceName);
        pendingIt != _pendingSideStripIntersectionRequests.end() &&
        !pendingIt->second.fingerprint.isEmpty() &&
        fingerprint == pendingIt->second.fingerprint) {
        pane->dialog->setGeneratedSideStripIntersectionBusy(true);
        pane->dialog->setGeneratedSideStripIntersectionProgress(tr("already queued"), 0, 0);
        return;
    }
    if (const auto reuseIt = _sideStripReuseCache.find(surfaceName);
        reuseIt != _sideStripReuseCache.end() &&
        reuseIt->second.cacheKey != 0 &&
        !reuseIt->second.fingerprint.isEmpty() &&
        fingerprint == reuseIt->second.fingerprint) {
        // The cache satisfies this surface's LATEST intent: a queued older
        // request would otherwise still run, publish obsolete work, and only
        // then be caught up (visible A -> B -> pending -> A oscillation).
        _pendingSideStripIntersectionRequests.erase(surfaceName);
        refreshLatestSideStripIntersectionToken();
        const bool runningHere = _sideStripIntersectionRunning &&
            _runningSideStripIntersectionSurfaceName == surfaceName;
        pane->dialog->setGeneratedSideStripIntersectionBusy(runningHere);
        pane->dialog->setGeneratedFiberIntersectionMarkers(
            markLinkCandidateFiberIntersections(reuseIt->second.markers,
                                                pane->session.get()));
        if (!runningHere) {
            // While this surface's own query is still in flight, the busy
            // indicator tells the truth; a completed-count would show 100%
            // mid-run and progress cannot go backwards.
            pane->dialog->setGeneratedSideStripIntersectionResult(
                reuseIt->second.markers.size(),reuseIt->second.unboundFibers);
        }
        return;
    }

    SideStripIntersectionRequest request;
    request.fingerprint = fingerprint;
    request.suppressErrorDialogs =
        pane->session->suppressErrorDialogs || _errorDialogsSuppressed;
    request.surfaceName = surfaceName;
    request.sourceFiberId = pane->session->fiberId;
    request.stripPoints = stripPointsPtr->clone();
    if (request.sourceFiberId != 0) {
        request.excludedFiberIds.push_back(request.sourceFiberId);
    }
    // A cycle's window: its strip runs along every one of the cycle's fibers.
    for (const auto& part : pane->session->cycleParts)
        if (part.session->fiberId != 0) request.excludedFiberIds.push_back(part.session->fiberId);
    std::sort(request.excludedFiberIds.begin(), request.excludedFiberIds.end());
    request.excludedFiberIds.erase(std::unique(request.excludedFiberIds.begin(),
                                               request.excludedFiberIds.end()),
                                   request.excludedFiberIds.end());
    const auto attachment = _state->storeFor("fiber");
    if (!attachment || !_state->currentVolume() || !_state->annotationVolume()) return;
    request.load = std::make_shared<SideStripLoadContext>();
    auto& load = *request.load;
    load.read.connection = _state->objectStoreSession();
    load.read.attachment = attachment;
    load.read.target = *_state->annotationVolume();
    load.read.hasVolume = true;
    load.packageGeneration = _packageGeneration;
    load.snapshotClock = ++_sideStripSnapshotClock;
    load.dataGeneration = _fiberDataGeneration;
    if (const auto entry = _sideStripReuseCache.find(surfaceName); entry != _sideStripReuseCache.end()) load.reuse = entry->second;
    seedWorkerFiberRead(load.read, load.workerIds);
    if (load.read.target == _storedFiberDecodeVolume && load.read.hasVolume == _storedFiberDecodeHasVolume) {
        load.storedSnapshots = _sideStripStoredSnapshotCache;
        load.sessionSnapshots = _sideStripSessionSnapshotCache;
    }
    for (const auto& open : _panes) {
        if (!open.session || !open.session->fiberId || open.session->optimizedLine.points.size() < 2) continue;
        SideStripLoadContext::OpenFiber fiber{open.session->fiberId, open.session->lineRevision, open.session->solveQueue.epoch(), {}, {}};
        for (const auto& point : open.session->optimizedLine.points) fiber.points.push_back(point.position);
        for (const auto& point : open.session->controlPoints) fiber.controls.push_back(point.volumePoint);
        load.open.push_back(std::move(fiber));
    }
    request.branchLinks.reserve(pane->session->branches.size());
    for (const auto& branch : pane->session->branches) {
        if (branch.branchFiberId == 0 ||
            !finitePoint(branch.controlPointPosition) ||
            !finitePoint(branch.branchControlPointPosition) ||
            !finiteDirection(branch.branchControlPointDirection)) {
            continue;
        }
        vc::fiber_tracer::FiberSideStripLineQuery query;
        query.fiberId = branch.branchFiberId;
        if (!branch.branchInVolume) continue;
        query.point = branch.branchControlPointPosition;
        query.direction = normalizedOrZero(branch.branchControlPointDirection);
        query.connectorStart = branch.controlPointPosition;
        request.branchLinks.push_back(query);
    }
    if (!request.branchLinks.empty()) {
        load.sourceUuid = fiberUuidForId(request.sourceFiberId);
        if (!load.sourceUuid.empty()) load.styleUuids.push_back(load.sourceUuid);
        for (const auto& branch : request.branchLinks) {
            const auto uuid = fiberUuidForId(branch.fiberId);
            if (!uuid.empty()) load.styleUuids.push_back(uuid);
        }
        std::sort(load.styleUuids.begin(), load.styleUuids.end());
        load.styleUuids.erase(std::unique(load.styleUuids.begin(), load.styleUuids.end()), load.styleUuids.end());
    }
    request.token = ++_nextSideStripIntersectionToken;
    _latestSideStripIntersectionToken = request.token;

    pane->dialog->setGeneratedSideStripIntersectionBusy(true);
    pane->dialog->setGeneratedSideStripIntersectionProgress(tr("queued"), 0, 0);
    pane->dialog->setGeneratedFiberIntersectionMarkers({});

    if (_sideStripIntersectionRunning) {
        const std::string pendingSurface = request.surfaceName;
        _pendingSideStripIntersectionRequests.insert_or_assign(
            pendingSurface, std::move(request));
        return;
    }
    startSideStripIntersectionQuery(std::move(request));
}

LineAnnotationController::SideStripIntersectionTaskResult
LineAnnotationController::runSideStripIntersectionQuery(
    const SideStripIntersectionRequest& request,
    SideStripProgressCallback progressCallback,
    SideStripPartialResultCallback partialResultCallback,
    SideStripCancelCallback cancelCallback)
{
    SideStripIntersectionTaskResult result;
    result.unboundFibers = request.unboundFibers;
    result.suppressErrorDialogs = request.suppressErrorDialogs;
    result.token = request.token;
    result.cacheKey = request.cacheKey;
    result.fingerprint = request.fingerprint;
    result.surfaceName = request.surfaceName;
    try {
        const size_t stripTriangleBudget =
            request.stripPoints.rows > 1 && request.stripPoints.cols > 1
                ? static_cast<size_t>(request.stripPoints.rows - 1) *
                      static_cast<size_t>(request.stripPoints.cols - 1) * 2
                : size_t{0};
        std::unordered_set<uint64_t> excludedFiberIds(request.excludedFiberIds.begin(),
                                                      request.excludedFiberIds.end());
        size_t segmentBudget = 0;
        for (const auto& fiber : request.fibers) {
            if (!fiber.polyline ||
                excludedFiberIds.find(fiber.polyline->id) != excludedFiberIds.end() ||
                fiber.polyline->points.size() < 2) {
                continue;
            }
            segmentBudget += fiber.polyline->points.size() - 1;
        }
        const size_t branchBudget = request.branchLinks.size() * stripTriangleBudget;
        const size_t triangleIndexBudget = segmentBudget > 0 ? stripTriangleBudget : 0;
        const size_t finishBudget = 1;
        const size_t totalProgressBudget = std::max<size_t>(
            1,
            branchBudget +
                triangleIndexBudget +
                segmentBudget +
                finishBudget);
        const size_t branchOffset = 0;
        const size_t triangleIndexOffset = branchOffset + branchBudget;
        const size_t segmentOffset = triangleIndexOffset + triangleIndexBudget;
        const size_t finishOffset = segmentOffset + segmentBudget;
        const unsigned stdHardwareThreads = std::thread::hardware_concurrency();
        const int qtHardwareThreads = QThread::idealThreadCount();
        const size_t hardwareThreads =
            std::max(static_cast<size_t>(stdHardwareThreads),
                     qtHardwareThreads > 0 ? static_cast<size_t>(qtHardwareThreads)
                                           : size_t{0});
        const size_t workerThreadBudget =
            std::max<size_t>(
                1,
                hardwareThreads > 1 ? (hardwareThreads + 1) / 2 : 1);
        size_t lastAggregateProgress = 0;

        auto publishProgress = [&progressCallback](const std::string& stage,
                                                   size_t completed,
                                                   size_t total) {
            if (progressCallback) {
                progressCallback(stage, completed, total);
            }
        };
        auto scaledProgress = [](size_t completed,
                                 size_t total,
                                 size_t budget) -> size_t {
            if (budget == 0) {
                return 0;
            }
            if (total == 0) {
                return completed > 0 ? budget : 0;
            }
            completed = std::min(completed, total);
            return static_cast<size_t>(
                (static_cast<unsigned long long>(completed) * budget) / total);
        };
        auto publishAggregateProgress =
            [&publishProgress,
             &lastAggregateProgress,
             totalProgressBudget](const std::string& stage,
                                  size_t aggregateCompleted) {
                aggregateCompleted =
                    std::min(aggregateCompleted, totalProgressBudget);
                aggregateCompleted =
                    std::max(aggregateCompleted, lastAggregateProgress);
                lastAggregateProgress = aggregateCompleted;
                publishProgress(stage, aggregateCompleted, totalProgressBudget);
            };
        auto convertIntersections =
            [&request](const std::vector<vc::fiber_tracer::FiberSideStripIntersection>& intersections) {
                std::vector<SideStripMarker> markers;
                markers.reserve(intersections.size());
                for (const auto& intersection : intersections) {
                    SideStripMarker marker;
                    marker.point = toVec3f(intersection.point);
                    marker.fiberId = intersection.fiberId;
                    marker.segmentIndex = intersection.segmentIndex;
                    marker.arclength = intersection.arclength;
                    marker.distance = intersection.distance;
                    marker.projectedBranchLink =
                        intersection.source == vc::fiber_tracer::FiberSideStripIntersectionSource::BranchLink;
                    marker.sameHvBranchLink = marker.projectedBranchLink && request.sameHvBranchIds.contains(marker.fiberId);
                    if (marker.projectedBranchLink && finitePoint(intersection.connectorStart)) {
                        marker.connectorStart = toVec3f(intersection.connectorStart);
                    }
                    markers.push_back(marker);
                }
                return markers;
            };
        auto branchCoreProgress =
            [&publishAggregateProgress,
             &scaledProgress,
             branchOffset,
             branchBudget](vc::fiber_tracer::FiberSideStripProgressPhase phase,
                           size_t completed,
                           size_t total) {
                if (phase != vc::fiber_tracer::FiberSideStripProgressPhase::BranchLinks) {
                    return;
                }
                publishAggregateProgress(
                    sideStripProgressPhaseName(phase),
                    branchOffset + scaledProgress(completed, total, branchBudget));
            };
        auto fiberCoreProgress =
            [&publishAggregateProgress,
             &scaledProgress,
             triangleIndexOffset,
             triangleIndexBudget,
             segmentOffset,
             segmentBudget](vc::fiber_tracer::FiberSideStripProgressPhase phase,
                            size_t completed,
                            size_t total) {
                switch (phase) {
                case vc::fiber_tracer::FiberSideStripProgressPhase::BuildTriangleIndex:
                    publishAggregateProgress(
                        sideStripProgressPhaseName(phase),
                        triangleIndexOffset +
                            scaledProgress(completed, total, triangleIndexBudget));
                    break;
                case vc::fiber_tracer::FiberSideStripProgressPhase::FiberSegments:
                    publishAggregateProgress(
                        sideStripProgressPhaseName(phase),
                        segmentOffset +
                            scaledProgress(completed, total, segmentBudget));
                    break;
                default:
                    break;
                }
            };

        if (!request.branchLinks.empty()) {
            if (cancelCallback && cancelCallback()) {
                result.error = "cancelled";
                return result;
            }
            publishAggregateProgress("branch links", branchOffset);
            vc::fiber_tracer::FiberSideStripQueryOptions branchOptions;
            branchOptions.stripPoints = request.stripPoints;
            branchOptions.deduplicateStripDistance = 1.0e-3;
            branchOptions.aabbPadding = 1.0e-6;
            branchOptions.maxResults = 0;
            branchOptions.workerThreads = workerThreadBudget;
            branchOptions.branchLinks = request.branchLinks;

            const auto branchIntersections =
                vc::fiber_tracer::fiberSideStripIntersections(branchOptions,
                                                   branchCoreProgress,
                                                   cancelCallback);
            if (cancelCallback && cancelCallback()) {
                result.error = "cancelled";
                return result;
            }
            auto branchMarkers = convertIntersections(branchIntersections);
            result.markers.insert(result.markers.end(),
                                  branchMarkers.begin(),
                                  branchMarkers.end());
            if (partialResultCallback && !branchMarkers.empty()) {
                result.publishedPartial = true;
                partialResultCallback(std::move(branchMarkers));
            }
            publishAggregateProgress("branch links", triangleIndexOffset);
        }

        if (segmentBudget > 0) {
            vc::fiber_tracer::FiberSideStripQueryOptions options;
            options.stripPoints = request.stripPoints;
            options.deduplicateStripDistance = 1.0e-3;
            options.aabbPadding = 1.0e-6;
            options.maxResults = 0;
            options.excludedFiberIds = request.excludedFiberIds;
            options.workerThreads = workerThreadBudget;
            options.queryFibers.reserve(request.fibers.size());
            for (const auto& fiber : request.fibers) {
                if (fiber.polyline) {
                    options.queryFibers.push_back(fiber.polyline.get());
                }
            }
            publishAggregateProgress("fiber geometry", triangleIndexOffset);

            const auto intersections =
                vc::fiber_tracer::fiberSideStripIntersections(options,
                                                                       fiberCoreProgress,
                                                                       cancelCallback);
            if (cancelCallback && cancelCallback()) {
                result.error = "cancelled";
                return result;
            }
            auto fiberMarkers = convertIntersections(intersections);
            result.markers.insert(result.markers.end(),
                                  fiberMarkers.begin(),
                                  fiberMarkers.end());
        }
        publishAggregateProgress("finished", finishOffset + finishBudget);
        result.ok = true;
    } catch (const std::exception& ex) {
        result.error = ex.what();
    } catch (...) {
        result.error = "unknown error";
    }
    return result;
}

void LineAnnotationController::startSideStripIntersectionQuery(SideStripIntersectionRequest request)
{
    // Tests and direct callers may supply an already prepared request.
    if (!request.load) { calculateSideStripIntersections(std::move(request)); return; }
    _sideStripIntersectionRunning = true;
    _runningSideStripIntersectionToken = request.token;
    _runningSideStripIntersectionKey = 0;
    _runningSideStripIntersectionSurfaceName = request.surfaceName;
    _runningSideStripFingerprint = request.fingerprint;
    if (auto* pane = paneForSurface(request.surfaceName); pane && pane->dialog)
        pane->dialog->setGeneratedSideStripIntersectionProgress(tr("loading nearby annotations"), 0, 0);
    auto job = std::make_shared<SideStripIntersectionRequest>(std::move(request));
    QPointer<LineAnnotationController> self(this);
    const auto watermark = _sideStripInvalidationWatermarkAtomic;
    QThreadPool::globalInstance()->start([self, job, watermark] {
        auto& load = *job->load;
        try {
            if (watermark->load() > job->token) throw std::runtime_error("Annotation query invalidated");
            load.read.cancelled = [watermark, token = job->token] { return watermark->load() > token; };
            std::array<double, 6> bounds{INFINITY, INFINITY, INFINITY, -INFINITY, -INFINITY, -INFINITY};
            for (int row = 0; row < job->stripPoints.rows; ++row) for (int col = 0; col < job->stripPoints.cols; ++col) {
                const auto point = job->stripPoints(row, col);
                if (!finitePoint(cv::Vec3d{point[0], point[1], point[2]})) continue;
                for (int axis = 0; axis < 3; ++axis) {
                    bounds[axis] = std::min(bounds[axis], double(point[axis]) - 1.0e-6);
                    bounds[axis + 3] = std::max(bounds[axis + 3], double(point[axis]) + 1.0e-6);
                }
            }
            std::vector<std::string> selected;
            load.read.connection->readStore(*load.read.attachment, [&](const vc::objects::StoreReader& reader, const auto&) {
                vc::objects::ObjectSelection selection;
                selection.kind = "fiber"; selection.volume = load.read.target.volume;
                selection.targetScale = load.read.target.scale; selection.bbox = bounds;
                for (const auto& record : reader.selectObjects(selection, std::vector<std::string>{})) selected.push_back(record.uuid);
                job->unboundFibers = static_cast<size_t>(reader.unboundObjectCount("fiber", load.read.target.volume));
            });
            std::sort(selected.begin(), selected.end());
            selected.erase(std::unique(selected.begin(), selected.end()), selected.end());
            // Temporary IDs are private to this result. Runtime IDs are assigned
            // only by the queued GUI handoff below, including branch endpoints.
            useWorkerFiberIds(load.read, load.workerIds);
            load.stored = storedFibersInContext(load.read, selected, true);
            if (!load.styleUuids.empty()) {
                const auto styles = storedFibersInContext(load.read, load.styleUuids, false);
                QString sourceTag;
                for (const auto& fiber : styles)
                    if (fiber->uuid == load.sourceUuid) sourceTag = storedFiberHvDirectionTag(*fiber);
                if (!sourceTag.isEmpty()) for (const auto& fiber : styles)
                    if (storedFiberHvDirectionTag(*fiber) == sourceTag) job->sameHvBranchIds.insert(fiber->id);
            }
            load.read.idForUuid = {};
        } catch (const std::exception& error) { load.error = error.what(); }
        QMetaObject::invokeMethod(QCoreApplication::instance(), [self, job, watermark] {
            if (!self) return;
            auto& load = *job->load;
            if (!load.error.empty() || watermark->load() > job->token || !self->sideStripContextCurrent(load)) {
                SideStripIntersectionTaskResult result;
                result.load = job->load; result.token = job->token; result.surfaceName = job->surfaceName;
                result.suppressErrorDialogs = job->suppressErrorDialogs; result.error = load.error;
                self->finishSideStripIntersectionQuery(std::move(result));
                return;
            }
            self->assignWorkerFiberIds(load.workerIds);
            self->calculateSideStripIntersections(std::move(*job));
        }, Qt::QueuedConnection);
    }, -1);
}

void LineAnnotationController::trimSideStripSnapshots(std::unordered_map<uint64_t, SideStripSnapshotCacheEntry>& cache)
{
    size_t bytes = 0;
    std::vector<std::pair<uint64_t, uint64_t>> oldest;
    const auto cost = [](const auto& entry) { return sizeof(entry) + 128 + entry.snapshot.polyline->points.capacity() * sizeof(cv::Vec3d); };
    for (const auto& [id, entry] : cache) { bytes += cost(entry); oldest.emplace_back(entry.lastUse, id); }
    if (bytes <= (size_t(256) << 20)) return;
    std::sort(oldest.begin(), oldest.end());
    for (const auto& [use, id] : oldest) {
        if (bytes <= (size_t(256) << 20)) break;
        bytes -= cost(cache.at(id)); cache.erase(id);
    }
}

void LineAnnotationController::prepareSideStripSnapshots(SideStripIntersectionRequest& request)
{
    auto& load = *request.load;
    const auto remapped = [&](const StoredFiberPtr& decoded) { return withRuntimeFiberIds(decoded, load.workerIds); };
    remapWorkerFiberCache(load.read, load.workerIds);
    // A decode returned without being cached (unknown hosted transform
    // freshness) is remapped on its own and never merged.
    for (auto& fiber : load.stored) {
        const auto cached = load.read.cache.find(fiber->uuid);
        fiber = cached != load.read.cache.end() ? cached->second : remapped(fiber);
    }
    std::set<uint64_t> sameHvIds;
    for (const auto id : request.sameHvBranchIds) sameHvIds.insert(load.workerIds.runtimeIds.at(id));
    request.sameHvBranchIds = std::move(sameHvIds);
    if (load.read.snapshotsInvalidated) load.storedSnapshots.clear();
    std::map<uint64_t, SideStripFiberSnapshot> byId;
    std::unordered_map<uint64_t, uint64_t> generations;
    for (const auto& ptr : load.stored) {
        const auto& fiber = *ptr;
        generations[fiber.id] = fiber.generation;
        if (!fiber.id || fiber.linePoints.size() < 2 || !fiber.frame || fiber.frame->volume != load.read.target) continue;
        auto& entry = load.storedSnapshots[fiber.id];
        if (!entry.snapshot.polyline || entry.validityA != fiber.generation || entry.validityB != load.packageGeneration) {
            entry.validityA = fiber.generation; entry.validityB = load.packageGeneration;
            entry.snapshot = makeSideStripSnapshot(fiber.id, fiber.generation, fiber.linePoints,
                vc3d::line_annotation::storedControlPointPositions(fiber.controlPoints));
        }
        entry.lastUse = load.snapshotClock;
        byId[fiber.id] = entry.snapshot;
    }
    std::set<uint64_t> openIds;
    for (const auto& fiber : load.open) {
        openIds.insert(fiber.id);
        auto& entry = load.sessionSnapshots[fiber.id];
        if (!entry.snapshot.polyline || entry.validityA != fiber.revision || entry.validityB != fiber.epoch) {
            entry.validityA = fiber.revision; entry.validityB = fiber.epoch;
            const auto found = generations.find(fiber.id);
            entry.snapshot = makeSideStripSnapshot(fiber.id, found == generations.end() ? 1 : found->second + 1, fiber.points, fiber.controls);
        }
        byId[fiber.id] = entry.snapshot;
    }
    std::erase_if(load.sessionSnapshots, [&](const auto& entry) { return !openIds.contains(entry.first); });
    trimSideStripSnapshots(load.storedSnapshots);
    for (auto& [id, snapshot] : byId) request.fibers.push_back(std::move(snapshot));
    request.cacheKey = sideStripRequestCacheKey(request.stripPoints, request.fibers, request.excludedFiberIds, request.branchLinks);
}

void LineAnnotationController::calculateSideStripIntersections(
    SideStripIntersectionRequest request)
{
    _sideStripIntersectionRunning = true;
    _runningSideStripIntersectionToken = request.token;
    _runningSideStripIntersectionKey = request.cacheKey;
    _runningSideStripIntersectionSurfaceName = request.surfaceName;
    _runningSideStripFingerprint = request.fingerprint;
    if (auto* pane = paneForSurface(request.surfaceName); pane && pane->dialog) {
        pane->dialog->setGeneratedSideStripIntersectionBusy(true);
        pane->dialog->setGeneratedSideStripIntersectionProgress(tr("starting"), 0, 0);
    }
    auto requestPtr = std::make_shared<SideStripIntersectionRequest>(std::move(request));
    const auto invalidationWatermark = _sideStripInvalidationWatermarkAtomic;
    QPointer<LineAnnotationController> self(this);
    QThreadPool::globalInstance()->start(
        [self, requestPtr, invalidationWatermark]() {
            std::string lastStage;
            size_t lastCompleted = 0;
            auto shouldPublish = [&lastStage, &lastCompleted](const std::string& stage,
                                                              size_t completed,
                                                              size_t total) {
                if (stage != lastStage || completed == 0 || completed == total) {
                    lastStage = stage;
                    lastCompleted = completed;
                    return true;
                }
                const size_t stride = total > 1000 ? 128 : 16;
                if (completed >= lastCompleted + stride) {
                    lastCompleted = completed;
                    return true;
                }
                return false;
            };
            auto progressCallback =
                [self, requestPtr, shouldPublish](const std::string& stage,
                                                  size_t completed,
                                                  size_t total) mutable {
                    if (!shouldPublish(stage, completed, total)) {
                        return;
                    }
                    if (!self) {
                        return;
                    }
                    const std::string surfaceName = requestPtr->surfaceName;
                    const uint64_t token = requestPtr->token;
                    // Queued on the application object: the GUI thread can
                    // destroy the controller between the QPointer check above
                    // and invokeMethod consuming a raw receiver. The lambda
                    // re-checks `self` on the GUI thread.
                    QMetaObject::invokeMethod(
                        QCoreApplication::instance(),
                        [self, token, surfaceName, stage, completed, total]() {
                            if (self) {
                                self->updateSideStripIntersectionProgress(token,
                                                                          surfaceName,
                                                                          stage,
                                                                          completed,
                                                                          total);
                            }
                        },
                        Qt::QueuedConnection);
                };
            auto partialCallback =
                [self, requestPtr](std::vector<SideStripMarker> markers) mutable {
                    if (!self) {
                        return;
                    }
                    const std::string surfaceName = requestPtr->surfaceName;
                    const uint64_t token = requestPtr->token;
                    // Same application-object queuing as the progress path.
                    QMetaObject::invokeMethod(
                        QCoreApplication::instance(),
                        [self, token, surfaceName, markers = std::move(markers)]() mutable {
                            if (self) {
                                self->applyPartialSideStripIntersectionMarkers(
                                    token,
                                    surfaceName,
                                    std::move(markers));
                            }
                        },
                        Qt::QueuedConnection);
                };
            // Cancellation means INVALIDATION only (pane closed, package
            // switched, intentional clear): a query merely superseded by a
            // newer request runs to completion and publishes -- its result
            // is still fresher than what is displayed (render-job model).
            auto cancelCallback = [invalidationWatermark, token = requestPtr->token]() {
                return invalidationWatermark &&
                       invalidationWatermark->load(std::memory_order_relaxed) > token;
            };
            auto resultPtr = std::make_shared<SideStripIntersectionTaskResult>();
            try {
                if (requestPtr->load) prepareSideStripSnapshots(*requestPtr);
                if (requestPtr->load && requestPtr->load->reuse &&
                    requestPtr->cacheKey == requestPtr->load->reuse->cacheKey && !cancelCallback()) {
                    resultPtr->ok = true;
                    resultPtr->token = requestPtr->token;
                    resultPtr->surfaceName = requestPtr->surfaceName;
                    resultPtr->fingerprint = requestPtr->fingerprint;
                    resultPtr->cacheKey = requestPtr->cacheKey;
                    resultPtr->unboundFibers = requestPtr->unboundFibers;
                    resultPtr->markers = requestPtr->load->reuse->markers;
                    for (auto& marker : resultPtr->markers)
                        marker.sameHvBranchLink = marker.projectedBranchLink && requestPtr->sameHvBranchIds.contains(marker.fiberId);
                } else {
                    *resultPtr = LineAnnotationController::runSideStripIntersectionQuery(
                        *requestPtr, progressCallback, partialCallback, cancelCallback);
                }
            } catch (const std::exception& error) {
                resultPtr->token = requestPtr->token;
                resultPtr->surfaceName = requestPtr->surfaceName;
                resultPtr->suppressErrorDialogs = requestPtr->suppressErrorDialogs;
                resultPtr->error = error.what();
            }
            resultPtr->load = requestPtr->load;
            if (!self) {
                return;
            }
            // Same application-object queuing as the progress path.
            QMetaObject::invokeMethod(
                QCoreApplication::instance(),
                [self, resultPtr]() mutable {
                    if (self) {
                        self->finishSideStripIntersectionQuery(std::move(*resultPtr));
                    }
                },
                Qt::QueuedConnection);
        },
        -1);
}

void LineAnnotationController::updateSideStripIntersectionProgress(
    uint64_t token,
    const std::string& surfaceName,
    const std::string& stage,
    size_t completed,
    size_t total)
{
    if (token < _sideStripInvalidationWatermark) {
        return;
    }
    if (auto* pane = paneForSurface(surfaceName); pane && pane->dialog) {
        pane->dialog->setGeneratedSideStripIntersectionProgress(
            QString::fromStdString(stage),
            completed,
            total);
    }
}

void LineAnnotationController::applyPartialSideStripIntersectionMarkers(
    uint64_t token,
    const std::string& surfaceName,
    std::vector<SideStripMarker> markers)
{
    if (token < _sideStripInvalidationWatermark) {
        return;
    }
    if (auto* pane = paneForSurface(surfaceName); pane && pane->dialog) {
        pane->dialog->setGeneratedFiberIntersectionMarkers(
            markLinkCandidateFiberIntersections(
                std::move(markers),
                pane->session.get()));
    }
}

void LineAnnotationController::seedWorkerFiberRead(FiberReadContext& read, WorkerFiberIds& ids) const
{
    if (read.target == _storedFiberDecodeVolume && read.hasVolume == _storedFiberDecodeHasVolume) {
        // Lazy line fields are mutable for synchronous callers. Share only
        // complete decodes with workers; incomplete entries are decoded there.
        // Each seeded decode travels with its own dependency record (never one
        // without the other: the merge replaces them as pairs).
        for (const auto& [uuid, fiber] : _storedFiberDecodeCache)
            if (fiber->linePointsLoaded) {
                const auto dependency = _storedFiberDependencies.find(uuid);
                if (dependency == _storedFiberDependencies.end()) continue;
                read.cache.emplace(uuid, fiber);
                read.dependencies.emplace(uuid, dependency->second);
            }
        read.position = _storedFiberCachePosition;
    }
    if (!read.attachment) return;
    const auto prefix = read.attachment->storeUuid + "/";
    for (const auto& [key, id] : _fiberIdsByUuid)
        if (key.starts_with(prefix)) ids.ids.emplace(key.substr(prefix.size()), id);
}

void LineAnnotationController::useWorkerFiberIds(FiberReadContext& read, WorkerFiberIds& ids)
{
    read.idForUuid = [&ids](const std::string& uuid) {
        auto [it, inserted] = ids.ids.try_emplace(uuid, 0);
        if (inserted) {
            it->second = ids.nextTemporary--;
            ids.newUuids.push_back(uuid);
        }
        return it->second;
    };
}

void LineAnnotationController::assignWorkerFiberIds(WorkerFiberIds& ids) const
{
    // Preserve the decoder's allocation order; unordered-map iteration would
    // change the IDs and hence the ordering of anything sorted by them.
    for (const auto& uuid : ids.newUuids) fiberIdForUuid(uuid);
    for (const auto& [uuid, id] : ids.ids) ids.runtimeIds.emplace(id, fiberIdForUuid(uuid));
}

LineAnnotationController::StoredFiberPtr LineAnnotationController::withRuntimeFiberIds(
    const StoredFiberPtr& decoded, const WorkerFiberIds& ids)
{
    bool changed = ids.runtimeIds.at(decoded->id) != decoded->id;
    for (const auto& branch : decoded->branches) changed |= ids.runtimeIds.at(branch.branchFiberId) != branch.branchFiberId;
    if (!changed) return decoded;
    auto fiber = std::make_shared<StoredFiber>(*decoded);
    fiber->id = ids.runtimeIds.at(fiber->id);
    for (auto& branch : fiber->branches) branch.branchFiberId = ids.runtimeIds.at(branch.branchFiberId);
    return fiber;
}

void LineAnnotationController::remapWorkerFiberCache(FiberReadContext& read, const WorkerFiberIds& ids)
{
    for (auto& [uuid, cached] : read.cache) cached = withRuntimeFiberIds(cached, ids);
}

void LineAnnotationController::mergeWorkerFiberRead(FiberReadContext& read) const
{
    if (read.snapshotsInvalidated || _storedFiberDecodeVolume != read.target ||
        _storedFiberDecodeHasVolume != read.hasVolume) {
        _storedFiberDecodeCache.clear(); _storedFiberDependencies.clear();
    }
    // Decodes and their dependency records are replaced as pairs (the worker
    // cache already carries runtime ids: remapWorkerFiberCache).
    // Only entries the worker decoded or confirmed, each with its own
    // dependency record (copies it merely carried could replace newer GUI
    // pairs with older ones).
    bool merged = false;
    for (const auto& uuid : read.touched) {
        const auto fiber = read.cache.find(uuid);
        const auto dependency = read.dependencies.find(uuid);
        if (fiber == read.cache.end() || dependency == read.dependencies.end()) continue;
        _storedFiberDecodeCache.insert_or_assign(uuid, std::move(fiber->second));
        _storedFiberDependencies.insert_or_assign(uuid, std::move(dependency->second));
        merged = true;
    }
    // The position up to which transform/attachment changes were checked
    // holds for the merged cache only as the older of the two: a worker
    // must not discharge checks owed by entries it never saw. A side
    // without a position owes nothing only if it contributed nothing.
    const auto& gui = _storedFiberCachePosition;
    const auto& worker = read.position;
    if (gui && worker) {
        if (gui->storeUuid != worker->storeUuid || gui->generation != worker->generation) {
            _storedFiberDecodeCache.clear(); _storedFiberDependencies.clear();
            _storedFiberCachePosition = worker;
        } else if (worker->sequence < gui->sequence) {
            _storedFiberCachePosition = worker;
        }
    } else if (!worker && merged) {
        _storedFiberDecodeCache.clear(); _storedFiberDependencies.clear();
        _storedFiberCachePosition.reset();
    } else if (!gui) {
        // GUI entries exist only with a position (storedFibersShared and
        // this merge set one whenever they add entries).
        _storedFiberCachePosition = worker;
    }
    _storedFiberDecodeVolume = read.target;
    _storedFiberDecodeHasVolume = read.hasVolume;
}

void LineAnnotationController::finishSideStripIntersectionQuery(
    SideStripIntersectionTaskResult result)
{
    _sideStripIntersectionRunning = false;
    _runningSideStripIntersectionToken = 0;
    _runningSideStripIntersectionKey = 0;
    _runningSideStripIntersectionSurfaceName.clear();
    _runningSideStripFingerprint.clear();
    // Render-job model: a completed query PUBLISHES even when a newer request
    // is already pending -- its markers are still fresher than what is on
    // screen -- and only an invalidated (pane closed / package switched /
    // intentionally cleared) result is dropped. The monotonic published-token
    // guard is belt-and-braces: one query runs at a time, so results finish
    // in start order.
    if (result.ok && result.load && sideStripContextCurrent(*result.load) && result.token > _sideStripInvalidationWatermark) {
        // (The worker cache was remapped to runtime ids by prepareSideStripSnapshots.)
        mergeWorkerFiberRead(result.load->read);
        _sideStripStoredSnapshotCache = std::move(result.load->storedSnapshots);
        _sideStripSessionSnapshotCache = std::move(result.load->sessionSnapshots);
    }
    const bool invalidated = (result.load && !sideStripContextCurrent(*result.load)) ||
                             result.token < _sideStripInvalidationWatermark ||
                             result.token <= _lastPublishedSideStripToken;
    QString deferredError;
    // Busy is per surface: the completed pane stays busy only when the
    // pending request targets the SAME surface; a pending query for another
    // pane sets its own busy state when it starts below.
    const bool samePanePending =
        _pendingSideStripIntersectionRequests.count(result.surfaceName) > 0;
    if (!invalidated) {
        _lastPublishedSideStripToken = result.token;
        if (auto* pane = paneForSurface(result.surfaceName); pane && pane->dialog) {
            pane->dialog->setGeneratedSideStripIntersectionBusy(samePanePending);
            if (result.ok) {
                const size_t markerCount = result.markers.size();
                _sideStripReuseCache.insert_or_assign(
                    result.surfaceName,
                    SideStripReuseEntry{result.unboundFibers,result.cacheKey, result.markers,
                                        result.fingerprint});
                pane->dialog->setGeneratedFiberIntersectionMarkers(
                    markLinkCandidateFiberIntersections(
                        std::move(result.markers),
                        pane->session.get()));
                if (!samePanePending) {
                    pane->dialog->setGeneratedSideStripIntersectionResult(markerCount,result.unboundFibers);
                }
            } else {
                // A failed refresh must not blank a valid display — and it
                // must not REPAINT either, unless the failed run itself
                // corrupted the display with its partial branch-link markers:
                // the reuse entry is by definition from an older fingerprint,
                // so restoring it unconditionally would render stale
                // intersections over newer strip geometry. The error state
                // still shows either way.
                if (const auto reuseIt =
                        _sideStripReuseCache.find(result.surfaceName);
                    result.publishedPartial &&
                    reuseIt != _sideStripReuseCache.end() &&
                    reuseIt->second.cacheKey != 0) {
                    pane->dialog->setGeneratedFiberIntersectionMarkers(
                        markLinkCandidateFiberIntersections(
                            reuseIt->second.markers,
                            pane->session.get()));
                }
                if (!samePanePending) {
                    pane->dialog->setGeneratedSideStripIntersectionError();
                }
                // Shown AFTER the pending start below: showError spins a
                // nested event loop, and a debounced dispatch firing inside
                // it would see running == false and start a second worker
                // beside the one the epilogue is about to launch.
                deferredError = tr("Could not query strip fiber intersections: %1")
                                    .arg(QString::fromStdString(result.error));
            }
        }
    } else if (!samePanePending) {
        if (auto* pane = paneForSurface(result.surfaceName); pane && pane->dialog) {
            pane->dialog->setGeneratedSideStripIntersectionBusy(false);
        }
    }

    if (!_pendingSideStripIntersectionRequests.empty()) {
        // FIFO across surfaces: start the oldest queued request so a busy
        // pane's steady refreshes cannot starve another pane's single query.
        auto oldest = _pendingSideStripIntersectionRequests.begin();
        for (auto it = _pendingSideStripIntersectionRequests.begin();
             it != _pendingSideStripIntersectionRequests.end(); ++it) {
            if (it->second.token < oldest->second.token) {
                oldest = it;
            }
        }
        SideStripIntersectionRequest pending = std::move(oldest->second);
        _pendingSideStripIntersectionRequests.erase(oldest);
        // Re-stamp: the pending request may predate an invalidation aimed at
        // a DIFFERENT pane (the watermark is global); a fresh token keeps a
        // legitimately surviving request valid. Same-surface pending was
        // dropped explicitly at the invalidation site.
        pending.token = ++_nextSideStripIntersectionToken;
        _latestSideStripIntersectionToken = pending.token;
        startSideStripIntersectionQuery(std::move(pending));
    }
    if (!invalidated && result.ok && !result.surfaceName.empty()) {
        // The render scheduler's post-adoption catch-up: the displayed state
        // may still lag the latest inputs (A -> B -> A orderings dedupe the
        // third request against the active first). Unconditional on every
        // successful publish — starting a queued OTHER surface above must
        // not suppress this surface's convergence. The debounced re-dispatch
        // is a fingerprint/reuse-gated no-op whenever the published result
        // already matches. Failed or invalidated results deliberately do NOT
        // catch up: a persistent failure would otherwise re-run (and re-show
        // its error) forever.
        handleGeneratedSideStripIntersectionQuery(result.surfaceName);
    }
    if (!deferredError.isEmpty()) {
        showError(deferredError, result.suppressErrorDialogs);
    }
}

LineAnnotationController::BranchMetadataSyncResult
LineAnnotationController::syncLinkedBranchMetadataAfterFiberModification(
    LineAnnotationSession& session,
    const std::vector<vc3d::line_annotation::LineControlPoint>* previousControlPoints,
    const std::vector<FiberBranchRef>* previousBranches)
{
    // This is the only synchronization entry point for live session branch
    // metadata. Keep remapping, reciprocal cleanup, and endpoint refreshes
    // together so future mutation paths cannot fix one side while missing
    // another linked fiber.
    BranchMetadataSyncResult result;
    if (session.branches.empty() && (!previousBranches || previousBranches->empty())) {
        return result;
    }
    if (session.fiberId == 0) {
        ensureSessionFiberIdentity(session);
    }

    if (previousControlPoints) {
        remapBranchControlPointIndices(
            *previousControlPoints,
            session.controlPoints,
            session.branches);
    }

    if (previousBranches && session.fiberId != 0) {
        auto removeReciprocal = [&session](std::vector<FiberBranchRef>& targetBranches,
                                           const FiberBranchRef& removedBranch) {
            const auto before = targetBranches.size();
            targetBranches.erase(
                std::remove_if(targetBranches.begin(),
                               targetBranches.end(),
                               [&session, &removedBranch](const FiberBranchRef& candidate) {
                                   const bool pointsToSession =
                                       vc3d::line_annotation::sameFiberIdentity(candidate.branchFiberId, session.fiberId);
                                   const bool sameLocalEndpoint =
                                       candidate.branchControlPointIndex ==
                                           removedBranch.controlPointIndex ||
                                       pointsApproximatelyEqual(
                                           candidate.branchControlPointPosition,
                                           removedBranch.controlPointPosition);
                                   return pointsToSession &&
                                          candidate.controlPointIndex ==
                                              removedBranch.branchControlPointIndex &&
                                          sameLocalEndpoint;
                               }),
                targetBranches.end());
            return targetBranches.size() != before;
        };

        for (const auto& oldBranch : *previousBranches) {
            if (oldBranch.controlPointIndex < 0 ||
                oldBranch.branchControlPointIndex < 0) {
                continue;
            }
            const bool stillPresent = std::any_of(
                session.branches.begin(),
                session.branches.end(),
                [&oldBranch](const FiberBranchRef& branch) {
                    return branchLinkedEndpointMatches(oldBranch, branch);
                });
            if (stillPresent) {
                continue;
            }
            for (const auto& pane : _panes) {
                if (!pane.session ||
                    !branchReferencesFiber(oldBranch, pane.session->fiberId)) {
                    continue;
                }
                if (removeReciprocal(pane.session->branches, oldBranch)) {
                    addUniqueFiberId(result.affectedFiberIds, pane.session->fiberId);
                }
            }
        }
    }

    syncReciprocalBranchControlPointReferences(session);
    for (const uint64_t fiberId : syncBranchEndpointPositions(session)) {
        addUniqueFiberId(result.affectedFiberIds, fiberId);
    }
    for (const auto& pane : _panes) {
        if (pane.session && pane.session.get() != &session &&
            deduplicateBranchLinks(pane.session->branches,
                                   session.fiberId,
                                   session.fiberFileName)) {
            addUniqueFiberId(result.affectedFiberIds, pane.session->fiberId);
        }
    }
    std::sort(result.affectedFiberIds.begin(), result.affectedFiberIds.end());
    return result;
}

void LineAnnotationController::scheduleBranchMetadataSaves(
    const std::vector<uint64_t>& fiberIds, uint64_t primaryFiberId, bool background)
{
    if (fiberIds.empty()) return;
    const auto queued = [&] {
        std::string key = "meta:" + std::to_string(primaryFiberId);
        for (const auto id : fiberIds) key += ":" + std::to_string(id);
        return deferDuringPublication([this, fiberIds, primaryFiberId] { scheduleBranchMetadataSaves(fiberIds, primaryFiberId, true); },
                                      {}, key);
    };
    if (background && queued()) return;
    // A save the store does not confirm: the link metadata is stored after
    // its install, like a background one (the sessions hold it meanwhile).
    if (!joinPublication() && queued()) return;
    std::set<uint64_t> participants(fiberIds.begin(),fiberIds.end());
    if (primaryFiberId) participants.insert(primaryFiberId);
    std::vector<FiberSaveSnapshot> snapshots;
    for (const auto id : participants) {
        const auto pane=std::find_if(_panes.begin(),_panes.end(),[&](const auto& p) {
            return p.session && p.session->fiberId==id && !p.session->suppressFiberSave &&
                   !p.session->controlPoints.empty();
        });
        if (pane!=_panes.end()) snapshots.push_back(makeFiberSaveSnapshot(makeStoredFiberSessionSnapshot(*pane->session).fiber));
    }
    // Open sessions of linked fibers publish with the edit. A stored fiber
    // needs no write: each link is one shared edge, saved with either side.
    if (!snapshots.empty()) {
        if (background && publishInBackground(snapshots)) return;
        commitFiberStoreAction(snapshots);
        applyCommittedFibers(snapshots);
    }
}

void LineAnnotationController::syncReciprocalBranchControlPointReferences(
    const LineAnnotationSession& session)
{
    if (session.fiberId == 0) {
        return;
    }

    // A target's branch is updated only when it points at this session AND
    // the session's branch it is mirrored from points back at the target's
    // owner: a stale reciprocal on some other fiber must not be rewritten
    // from a branch that links elsewhere.
    auto updateBranches = [&session](std::vector<FiberBranchRef>& targetBranches,
                                     uint64_t ownerFiberId,
                                     const std::string& ownerFileName) {
        for (auto& targetBranch : targetBranches) {
            if (!vc3d::line_annotation::sameFiberIdentity(targetBranch.branchFiberId, session.fiberId)) {
                continue;
            }
            for (const auto& sourceBranch : session.branches) {
                if (sourceBranch.branchFiberId != 0 &&
                    vc3d::line_annotation::sameFiberIdentity(sourceBranch.branchFiberId, ownerFiberId) &&
                    targetBranch.controlPointIndex == sourceBranch.branchControlPointIndex) {
                    targetBranch.branchFiberId = session.fiberId;
                    targetBranch.branchFileName = session.fiberFileName;
                    if (targetBranch.branchControlPointIndex !=
                        sourceBranch.controlPointIndex) {
                        targetBranch.branchControlPointIndex = sourceBranch.controlPointIndex;
                    }
                }
            }
        }
    };

    for (const auto& pane : _panes) {
        if (pane.session && pane.session.get() != &session) {
            updateBranches(pane.session->branches, pane.session->fiberId,
                           pane.session->fiberFileName);
        }
    }
}

bool LineAnnotationController::controlPointHasBranch(const LineAnnotationSession& session,
                                                     int controlPointIndex) const
{
    return std::any_of(session.branches.begin(),
                       session.branches.end(),
                       [controlPointIndex](const FiberBranchRef& branch) {
                           return branch.controlPointIndex == controlPointIndex;
                       });
}

bool LineAnnotationController::confirmLinkedControlPointEdit(
    const LineAnnotationSession& session,
    int controlPointIndex,
    const QString& action) const
{
    if (!controlPointHasBranch(session, controlPointIndex)) {
        return true;
    }
    if (session.suppressErrorDialogs || _errorDialogsSuppressed) {
        // Without confirmation UI, conservatively refuse the linked edit.
        showError(
            tr("%1 was rejected: the control point is linked to another "
               "fiber and confirmation prompts are disabled in headless mode.")
                .arg(action),
            true);
        return false;
    }
    const auto response = QMessageBox::question(
        _parentWidget.data(),
        tr("Linked control point"),
        tr("This control point is linked to another fiber. %1 will update linked "
           "branch metadata on both fibers. Continue?")
            .arg(action),
        QMessageBox::Yes | QMessageBox::No,
        QMessageBox::No);
    return response == QMessageBox::Yes;
}

bool LineAnnotationController::confirmLinkedControlPointEdits(
    const LineAnnotationSession& session,
    const std::vector<size_t>& controlPointIndices,
    const QString& action) const
{
    const size_t linkedCount = static_cast<size_t>(std::count_if(
        controlPointIndices.begin(),
        controlPointIndices.end(),
        [this, &session](size_t index) {
            return index <= static_cast<size_t>(std::numeric_limits<int>::max()) &&
                   controlPointHasBranch(session, static_cast<int>(index));
        }));
    if (linkedCount == 0) {
        return true;
    }
    if (session.suppressErrorDialogs || _errorDialogsSuppressed) {
        showError(
            tr("%1 was rejected: %2 affected control point(s) are linked to "
               "other fibers and confirmation prompts are disabled in headless mode.")
                .arg(action)
                .arg(linkedCount),
            true);
        return false;
    }
    const auto response = QMessageBox::question(
        _parentWidget.data(),
        tr("Linked control points"),
        tr("%1 will affect %2 control point(s) linked to other fibers and "
           "update branch metadata on both sides. Continue?")
            .arg(action)
            .arg(linkedCount),
        QMessageBox::Yes | QMessageBox::No,
        QMessageBox::No);
    return response == QMessageBox::Yes;
}

std::vector<uint64_t> LineAnnotationController::syncBranchEndpointPositions(
    LineAnnotationSession& session)
{
    std::vector<uint64_t> affectedFiberIds;
    if (session.fiberId != 0) {
        affectedFiberIds.push_back(session.fiberId);
    }

    auto addAffected = [&affectedFiberIds](uint64_t fiberId) {
        if (fiberId == 0 ||
            std::find(affectedFiberIds.begin(), affectedFiberIds.end(), fiberId) !=
                affectedFiberIds.end()) {
            return;
        }
        affectedFiberIds.push_back(fiberId);
    };

    auto updateReciprocal = [&session](
                                std::vector<FiberBranchRef>& targetBranches,
                                const FiberBranchRef& sourceBranch,
                                int targetControlPointIndex,
                                const cv::Vec3d& targetPoint,
                                const cv::Vec3d& sourcePoint) {
        for (auto& reciprocal : targetBranches) {
            const bool pointsToSession = vc3d::line_annotation::sameFiberIdentity(reciprocal.branchFiberId, session.fiberId);
            const bool sameLocalEndpoint =
                reciprocal.controlPointIndex == targetControlPointIndex ||
                pointsApproximatelyEqual(reciprocal.controlPointPosition, targetPoint);
            const bool sameLinkedEndpoint =
                reciprocal.branchControlPointIndex == sourceBranch.controlPointIndex ||
                pointsApproximatelyEqual(reciprocal.branchControlPointPosition, sourcePoint);
            if (reciprocal.adjacent != sourceBranch.adjacent ||
                !pointsToSession || !sameLocalEndpoint || !sameLinkedEndpoint) {
                continue;
            }
            reciprocal.controlPointIndex = targetControlPointIndex;
            reciprocal.branchFiberId = session.fiberId;
            reciprocal.branchFileName = session.fiberFileName;
            reciprocal.branchControlPointIndex = sourceBranch.controlPointIndex;
            reciprocal.controlPointPosition = targetPoint;
            reciprocal.branchControlPointPosition = sourcePoint;
            reciprocal.controlPointDirection = sourceBranch.branchControlPointDirection;
            reciprocal.branchControlPointDirection = sourceBranch.controlPointDirection;
        }
    };

    const std::vector<cv::Vec3d> sessionLinePoints =
        linePointPositions(session.optimizedLine);
    // Branches no open pane resolves fall back to their stored target. Those
    // targets are read together after this loop (one store validation instead
    // of one per branch); the loop itself never reads or writes the store, and
    // the stored step touches only its own branch.
    std::vector<FiberBranchRef*> storedFallback;
    for (auto& branch : session.branches) {
        if (branch.controlPointIndex < 0 ||
            static_cast<size_t>(branch.controlPointIndex) >= session.controlPoints.size()) {
            continue;
        }
        const cv::Vec3d sourcePoint =
            session.controlPoints[static_cast<size_t>(branch.controlPointIndex)].volumePoint;
        branch.controlPointPosition = sourcePoint;
        branch.controlPointDirection =
            endpointTangentFromLinePoints(sessionLinePoints,
                                          sourcePoint,
                                          branch.controlPointDirection);
        if (finiteDirection(branch.branchControlPointDirection)) {
            branch.branchControlPointDirection =
                normalizedOrZero(branch.branchControlPointDirection);
        }

        bool resolvedFromOpenPane = false;
        for (const auto& pane : _panes) {
            if (!pane.session || pane.session.get() == &session) {
                continue;
            }
            if (!vc3d::line_annotation::sameFiberIdentity(pane.session->fiberId, branch.branchFiberId)) {
                continue;
            }
            if (auto targetIndex = matchingSessionControlPointIndex(
                    pane.session->controlPoints,
                    branch.branchControlPointIndex,
                    branch.branchControlPointPosition)) {
                const cv::Vec3d targetPoint =
                    pane.session
                        ->controlPoints[static_cast<size_t>(*targetIndex)]
                        .volumePoint;
                const std::vector<cv::Vec3d> targetLinePoints =
                    linePointPositions(pane.session->optimizedLine);
                branch.branchControlPointIndex = *targetIndex;
                branch.branchControlPointPosition = targetPoint;
                branch.branchControlPointDirection =
                    endpointTangentFromLinePoints(targetLinePoints,
                                                  targetPoint,
                                                  branch.branchControlPointDirection);
                updateReciprocal(pane.session->branches,
                                  branch,
                                  *targetIndex,
                                  targetPoint,
                                  sourcePoint);
                addAffected(pane.session->fiberId);
                resolvedFromOpenPane = true;
            }
        }
        if (resolvedFromOpenPane) {
            continue;
        }
        storedFallback.push_back(&branch);
    }
    std::unordered_map<std::string, StoredFiberPtr> storedTargets;
    {
        std::vector<std::string> uuids;
        for (const auto* branch : storedFallback)
            if (const auto uuid = fiberUuidForId(branch->branchFiberId);
                !uuid.empty() && std::find(uuids.begin(), uuids.end(), uuid) == uuids.end())
                uuids.push_back(uuid);
        if (!uuids.empty())
            for (auto& target : storedFibersShared(uuids, true))
                storedTargets.emplace(vc::objects::util::canonicalUuid(target->uuid), std::move(target));
    }
    for (auto* branchPointer : storedFallback) {
        auto& branch = *branchPointer;
        // A stored target only refreshes this side's view of the shared edge.
        const auto uuid = fiberUuidForId(branch.branchFiberId);
        const auto found = uuid.empty() ? storedTargets.end() : storedTargets.find(vc::objects::util::canonicalUuid(uuid));
        if (found == storedTargets.end()) {
            continue;
        }
        const auto& fiber = found->second;
        if (auto targetIndex = matchingStoredControlPointIndex(
                fiber->controlPoints,
                branch.branchControlPointIndex,
                branch.branchControlPointPosition)) {
            const cv::Vec3d targetPoint =
                fiber->controlPoints[static_cast<size_t>(*targetIndex)];
            branch.branchControlPointIndex = *targetIndex;
            branch.branchControlPointPosition = targetPoint;
            branch.branchControlPointDirection =
                endpointTangentFromLinePoints(fiber->linePoints,
                                              targetPoint,
                                              branch.branchControlPointDirection);
        }
    }
    return affectedFiberIds;
}

LineAnnotationController::CachedFiberAlignmentMetrics
LineAnnotationController::calculateAlignmentMetricsForFiber(
    const StoredFiber& fiber,
    const std::vector<ControlSpanRecord>& spans,
    const vc::lasagna::NormalSampler& sampler)
{
    struct Accumulator {
        double sum = 0.0;
        double max = 0.0;
        int count = 0;

        void add(double value)
        {
            if (!std::isfinite(value)) {
                return;
            }
            sum += value;
            max = count == 0 ? value : std::max(max, value);
            ++count;
        }

        void add(const Accumulator& other)
        {
            if (other.count <= 0) {
                return;
            }
            sum += other.sum;
            max = count == 0 ? other.max : std::max(max, other.max);
            count += other.count;
        }

        FiberSummary::AlignmentMetrics toMetrics(const std::string& error = {}) const
        {
            FiberSummary::AlignmentMetrics metric;
            metric.sampleCount = count;
            if (count > 0) {
                metric.available = true;
                metric.meanErrorDegrees = sum / static_cast<double>(count);
                metric.maxErrorDegrees = max;
            } else {
                metric.error = error.empty()
                    ? "No valid Lasagna normal samples were available."
                    : error;
            }
            return metric;
        }
    };

    CachedFiberAlignmentMetrics result;
    result.spans.resize(spans.size());
    if (fiber.linePoints.size() < 2) {
        result.fiber.error = "Fiber has fewer than two line points.";
        for (auto& span : result.spans) {
            span.error = result.fiber.error;
        }
        return result;
    }

    std::vector<vc::lasagna::NormalSampleWithDerivative> samples;
    const vc::lasagna::NormalBatchReport batchReport =
        sampler.sampleNormalBatch(fiber.linePoints, false, samples);
    (void)batchReport;
    if (samples.size() != fiber.linePoints.size()) {
        result.fiber.error = "Lasagna normal sampler returned the wrong number of samples.";
        for (auto& span : result.spans) {
            span.error = result.fiber.error;
        }
        return result;
    }

    auto accumulateRange = [&](size_t firstLineIndex, size_t lastLineIndex) {
        Accumulator accumulator;
        if (firstLineIndex >= fiber.linePoints.size() ||
            lastLineIndex >= fiber.linePoints.size() ||
            lastLineIndex <= firstLineIndex) {
            return accumulator;
        }
        for (size_t segment = firstLineIndex; segment < lastLineIndex; ++segment) {
            const cv::Vec3d& a = fiber.linePoints[segment];
            const cv::Vec3d& b = fiber.linePoints[segment + 1];
            if (!finitePoint(a) || !finitePoint(b)) {
                continue;
            }
            const cv::Vec3d tangent = b - a;
            if (!finiteDirection(tangent)) {
                continue;
            }
            for (size_t sampleIndex : {segment, segment + 1}) {
                const auto& sample = samples[sampleIndex].sample;
                if (!sample.valid) {
                    continue;
                }
                accumulator.add(vc::lasagna::normalAlignmentErrorDegrees(
                    tangent, sample.normal));
            }
        }
        return accumulator;
    };

    Accumulator fiberAccumulator;
    for (size_t i = 0; i < spans.size(); ++i) {
        const auto& span = spans[i];
        const Accumulator spanAccumulator =
            accumulateRange(span.firstLineIndex, span.lastLineIndex);
        result.spans[i] = spanAccumulator.toMetrics();
        fiberAccumulator.add(spanAccumulator);
    }
    result.fiber = spans.empty()
        ? accumulateRange(0, fiber.linePoints.size() - 1).toMetrics()
        : fiberAccumulator.toMetrics();
    return result;
}

vc::lasagna::LineModel LineAnnotationController::lineModelFromPoints(
    const std::vector<cv::Vec3d>& points,
    const vc::lasagna::NormalSampler* normalSampler)
{
    return vc::lasagna::lineModelFromSampledPoints(points, normalSampler);
}


vc::lasagna::LineModel LineAnnotationController::syntheticLineModelFromPoints(
    const std::vector<cv::Vec3d>& points)
{
    if (points.empty()) {
        throw std::runtime_error("Fiber has no line points");
    }

    vc::lasagna::LineModel model;
    model.points.reserve(points.size());
    for (const cv::Vec3d& point : points) {
        vc::lasagna::LinePoint linePoint;
        linePoint.position = point;
        linePoint.sampledNormal = vc::lasagna::NormalSample{{0.0, 0.0, 1.0}, true, {}};
        model.points.push_back(linePoint);
    }
    model.displayFrameAnchorIndex = static_cast<int>(points.size() / 2);
    if (points.size() >= 2) {
        model.segmentSamples.reserve(points.size() - 1);
        for (size_t i = 1; i < points.size(); ++i) {
            vc::lasagna::LineSegmentSamples segment;
            segment.samples.push_back({0.0, points[i - 1], model.points[i - 1].sampledNormal});
            segment.samples.push_back({1.0, points[i], model.points[i].sampledNormal});
            model.segmentSamples.push_back(std::move(segment));
        }
    }
    return model;
}

cv::Vec3d LineAnnotationController::seedTraceSourceNormalForStoredFiber(
    const StoredFiber& fiber,
    std::optional<int> controlPointIndex,
    const cv::Vec3d& seedPoint)
{
    std::optional<int> preferredControlIndex = controlPointIndex;
    if (!preferredControlIndex) {
        int seedControlIndex = -1;
        for (size_t i = 0; i < fiber.controlPoints.size(); ++i) {
            if (pointsApproximatelyEqual(fiber.controlPoints[i], seedPoint)) {
                seedControlIndex = static_cast<int>(i);
                break;
            }
        }
        if (seedControlIndex >= 0) {
            preferredControlIndex = seedControlIndex;
        }
    }

    auto branchMatchesSeed = [&](const FiberBranchRef& branch) {
        if (preferredControlIndex && branch.controlPointIndex == *preferredControlIndex) {
            return true;
        }
        return pointsApproximatelyEqual(branch.controlPointPosition, seedPoint);
    };

    for (const auto& branch : fiber.branches) {
        if (branchMatchesSeed(branch) && finiteDirection(branch.controlPointDirection)) {
            return normalizedOrZero(branch.controlPointDirection);
        }
    }
    for (const auto& branch : fiber.branches) {
        if (finiteDirection(branch.controlPointDirection)) {
            return normalizedOrZero(branch.controlPointDirection);
        }
    }
    return {0.0, 0.0, 1.0};
}

bool LineAnnotationController::prepareSessionLineModel(LineAnnotationSession& session,
                                                       const std::vector<cv::Vec3d>& linePoints,
                                                       const std::function<bool()>& stillValid)
{
    // A pane-less session starts on a synthetic line model (normals all
    // +z); the real model - sampled normals, or the fiber-follow model when
    // the fiber is model-only - is what display-normal inheritance and the
    // solve read. The dataset (normalSampler) must already be resolved.
    if (session.modelOnly) {
        if (!ensureFiberFollowService(session.suppressErrorDialogs, nullptr, stillValid)) {
            return false;
        }
        if (stillValid && !stillValid()) {
            return false;
        }
        session.optimizedLine = FiberFollowService::instance().lineModel(
            linePoints, annotationVoxelSizeUm(_state));
    } else {
        session.optimizedLine = lineModelFromPoints(linePoints, session.normalSampler.get());
    }
    return true;
}

std::shared_ptr<LineAnnotationController::LineAnnotationSession>
LineAnnotationController::makeIntersectionLineSession(
    const StoredFiber& fiber,
    double focusLinePosition,
    const cv::Vec3d& sourceSliceNormal,
    const std::string& surfaceName,
    std::function<void()> onOptimizationSucceeded)
{
    ensureFiberLines(fiber);
    auto session = std::make_shared<LineAnnotationSession>();
    session->suppressErrorDialogs = _errorDialogsSuppressed;
    session->surfaceName = surfaceName;
    session->sourceAnnotationSurfaceName = surfaceName;
    session->fiberId = fiber.id;
    session->fiberUuid = fiber.uuid;
    session->storePin = fiber.storePin;
    session->graphCommit = fiber.graphCommit;
    session->readOnly = fiber.readOnly;
    session->suppressFiberSave = fiber.readOnly;
    session->fiberUsername = fiber.username;
    session->fiberStartedAt = fiber.startedAt;
    session->fiberSequence = fiber.sequence;
    session->fiberFileName = fiber.fileName;
    session->fiberManualHvTag = fiber.manualHvTag;
    session->fiberTags = fiber.tags;
    session->fiberWidth = fiber.width;
    session->fiberWidthGapFraction = fiber.widthGapFraction;
    session->fiberOptimizationMode = fiber.optimizationMode;
    session->modelOnly = fiber.modelOnly;
    if (_state->currentVolume() && !fiberInVolume(fiber)) throw std::runtime_error("Fiber coordinate binding is missing");
    session->coordinateIdentity = fiber.coordinateIdentity;
    session->frame = fiber.frame;
    session->branches = fiber.branches;
    session->focusedLinePosition = std::clamp(
        focusLinePosition,
        0.0,
        static_cast<double>(std::max<size_t>(1, fiber.linePoints.size()) - 1));
    session->focusedControlPoint = interpolatedPointAtLinePosition(
        fiber.linePoints,
        session->focusedLinePosition);
    session->sourceSliceNormal = finiteDirection(sourceSliceNormal)
        ? normalizedOrZero(sourceSliceNormal)
        : cv::Vec3d{0.0, 0.0, 1.0};
    session->optimizedLine = syntheticLineModelFromPoints(fiber.linePoints);
    ++session->lineRevision;
    session->taskState = LineAnnotationSession::TaskState::Succeeded;
    session->optimizationState = SessionOptimizationState::Optimized;
    session->suppressGeneratedViews = true;
    session->optimizationSucceededCallback =
        [callback = std::move(onOptimizationSucceeded)](LineAnnotationSession&) {
            if (callback) {
                callback();
            }
        };

    session->controlPoints.reserve(fiber.controlPoints.size());
    int seedControl = -1;
    double seedDistance = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < fiber.controlPoints.size(); ++i) {
        const cv::Vec3d& controlPoint = fiber.controlPoints[i];
        const int index = static_cast<int>(
            vc3d::fiber_line::nearestLinePointIndex(fiber.linePoints, controlPoint));
        vc3d::line_annotation::LineControlPoint control;
        control.linePosition = static_cast<double>(index);
        control.volumePoint = controlPoint;
        control.optimizedIndex = index;
        control.segmentToNext = fiber.controlPoints[i].segmentToNext;
        control.tags = fiber.controlPoints[i].tags;
        control.displayNormal = fiber.controlPoints[i].displayNormal;
        control.direction = fiber.controlPoints[i].direction;
        control.storeId = fiber.controlPoints[i].storeId;
        control.displayNormalSource = fiber.controlPoints[i].displayNormalSource;
        session->controlPoints.push_back(control);
        const double distance = std::abs(control.linePosition - session->focusedLinePosition);
        if (distance < seedDistance) {
            seedDistance = distance;
            seedControl = static_cast<int>(i);
        }
    }
    if (session->controlPoints.empty()) {
        vc3d::line_annotation::LineControlPoint control;
        control.linePosition = session->focusedLinePosition;
        control.volumePoint = *session->focusedControlPoint;
        control.optimizedIndex = static_cast<int>(std::llround(session->focusedLinePosition));
        control.isSeed = true;
        session->controlPoints.push_back(control);
        seedControl = 0;
    }
    if (seedControl < 0) {
        seedControl = 0;
    }
    session->controlPoints[static_cast<size_t>(seedControl)].isSeed = true;
    session->seedPoint = session->controlPoints[static_cast<size_t>(seedControl)].volumePoint;
    session->optimizedLine.displayFrameAnchorIndex =
        session->controlPoints[static_cast<size_t>(seedControl)].optimizedIndex;
    return session;
}

std::optional<int> LineAnnotationController::storedBranchTargetControlPointIndex(
    const FiberBranchRef& branch) const
{
    std::unordered_map<std::string, StoredFiberPtr> stored;
    if (branch.branchControlPointIndex >= 0 &&
        std::none_of(_panes.begin(), _panes.end(), [&](const auto& pane) {
            return pane.session && branchReferencesFiber(branch, pane.session->fiberId);
        })) {
        if (const auto uuid = fiberUuidForId(branch.branchFiberId); !uuid.empty())
            for (auto& fiber : storedFibersShared(std::vector<std::string>{uuid}))
                stored.emplace(vc::objects::util::canonicalUuid(fiber->uuid), std::move(fiber));
    }
    return storedBranchTargetControlPointIndex(branch, stored);
}

std::optional<int> LineAnnotationController::storedBranchTargetControlPointIndex(
    const FiberBranchRef& branch, const std::unordered_map<std::string, StoredFiberPtr>& stored) const
{
    if (branch.branchControlPointIndex < 0) {
        return std::nullopt;
    }

    for (const auto& pane : _panes) {
        if (!pane.session ||
            !branchReferencesFiber(branch, pane.session->fiberId)) {
            continue;
        }
        if (auto index = storedControlPointIndexForSessionPosition(
                pane.session->controlPoints,
                branch.branchControlPointPosition)) {
            return index;
        }
        const auto sessionIndex = matchingSessionControlPointIndex(
            pane.session->controlPoints,
            branch.branchControlPointIndex,
            branch.branchControlPointPosition);
        if (!sessionIndex) {
            return std::nullopt;
        }
        const auto storedIndexForSessionIndex =
            storedIndexMapForSessionControls(pane.session->controlPoints);
        const int storedIndex =
            storedIndexForSessionIndex[static_cast<size_t>(*sessionIndex)];
        return storedIndex < 0 ? std::nullopt : std::optional<int>{storedIndex};
    }

    const auto uuid = fiberUuidForId(branch.branchFiberId);
    if (const auto fiber = uuid.empty() ? stored.end() : stored.find(vc::objects::util::canonicalUuid(uuid));
        fiber != stored.end()) {
        return matchingStoredControlPointIndex(fiber->second->controlPoints,
                                               branch.branchControlPointIndex,
                                               branch.branchControlPointPosition);
    }
    return std::nullopt;
}

LineAnnotationController::StoredFiberSessionSnapshot
LineAnnotationController::makeStoredFiberSessionSnapshot(LineAnnotationSession& session)
{
    ensureSessionFiberIdentity(session);
    StoredFiberSessionSnapshot snapshot;
    StoredFiber& fiber = snapshot.fiber;
    fiber.username = session.fiberUsername;
    fiber.startedAt = session.fiberStartedAt;
    fiber.sequence = session.fiberSequence;
    fiber.fileName = session.fiberFileName;
    // The store assigns the generation and keeps the coordinate frame of an
    // existing object when this snapshot is committed.
    fiber.id = session.fiberId == 0 ? nextFiberId() : session.fiberId;
    fiber.uuid = session.fiberUuid;
    registerFiberId(fiber.uuid, fiber.id);
    fiber.storePin = session.storePin;
    fiber.graphCommit = session.graphCommit;
    fiber.coordinateIdentity = session.coordinateIdentity;
    fiber.frame = session.frame;
    if ((!session.storePin || !session.storePin->stored()) && !(_state && _state->currentVolume()))
        throw std::runtime_error("Cannot save a new fiber without an active volume");

    std::vector<size_t> order(session.controlPoints.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::stable_sort(order.begin(),
                     order.end(),
                     [&session](size_t lhs, size_t rhs) {
                         return session.controlPoints[lhs].linePosition <
                                session.controlPoints[rhs].linePosition;
                     });
    snapshot.storedIndexForSessionIndex.assign(session.controlPoints.size(), -1);
    fiber.controlPoints.reserve(order.size());
    for (size_t storedIndex = 0; storedIndex < order.size(); ++storedIndex) {
        const size_t sessionIndex = order[storedIndex];
        snapshot.storedIndexForSessionIndex[sessionIndex] = static_cast<int>(storedIndex);
        vc3d::line_annotation::StoredControlPoint stored{
            session.controlPoints[sessionIndex].volumePoint};
        stored.segmentToNext = session.controlPoints[sessionIndex].segmentToNext;
        stored.tags = session.controlPoints[sessionIndex].tags;
        stored.displayNormal = session.controlPoints[sessionIndex].displayNormal;
        stored.direction = session.controlPoints[sessionIndex].direction;
        stored.storeId = session.controlPoints[sessionIndex].storeId;
        stored.displayNormalSource = session.controlPoints[sessionIndex].displayNormalSource;
        fiber.controlPoints.push_back(std::move(stored));
    }

    fiber.linePoints.reserve(session.optimizedLine.points.size());
    for (const auto& point : session.optimizedLine.points) {
        fiber.linePoints.push_back(point.position);
    }

    fiber.branches.reserve(session.branches.size());
    // Branch targets without an open pane, read together (controls only, as
    // storedBranchTargetControlPointIndex reads them): one store validation
    // instead of one per branch.
    std::unordered_map<std::string, StoredFiberPtr> storedTargets;
    {
        std::vector<std::string> uuids;
        for (const auto& branch : session.branches) {
            if (branch.controlPointIndex < 0 ||
                static_cast<size_t>(branch.controlPointIndex) >= snapshot.storedIndexForSessionIndex.size() ||
                branch.branchControlPointIndex < 0 ||
                std::any_of(_panes.begin(), _panes.end(), [&](const auto& pane) {
                    return pane.session && branchReferencesFiber(branch, pane.session->fiberId);
                }))
                continue;
            if (const auto uuid = fiberUuidForId(branch.branchFiberId);
                !uuid.empty() && std::find(uuids.begin(), uuids.end(), uuid) == uuids.end())
                uuids.push_back(uuid);
        }
        if (!uuids.empty())
            for (auto& target : storedFibersShared(uuids))
                storedTargets.emplace(vc::objects::util::canonicalUuid(target->uuid), std::move(target));
    }
    for (const auto& branch : session.branches) {
        if (branch.controlPointIndex < 0 ||
            static_cast<size_t>(branch.controlPointIndex) >=
                snapshot.storedIndexForSessionIndex.size()) {
            continue;
        }
        FiberBranchRef storedBranch = branch;
        storedBranch.controlPointIndex =
            snapshot.storedIndexForSessionIndex[static_cast<size_t>(branch.controlPointIndex)];
        if (auto targetIndex = storedBranchTargetControlPointIndex(branch, storedTargets)) {
            storedBranch.branchControlPointIndex = *targetIndex;
        }
        if (storedBranch.controlPointIndex >= 0 &&
            static_cast<size_t>(storedBranch.controlPointIndex) < fiber.controlPoints.size()) {
            storedBranch.controlPointPosition =
                fiber.controlPoints[static_cast<size_t>(storedBranch.controlPointIndex)];
        }
        storedBranch.controlPointDirection =
            endpointTangentFromLinePoints(fiber.linePoints,
                                          storedBranch.controlPointPosition,
                                          storedBranch.controlPointDirection);
        if (finiteDirection(storedBranch.branchControlPointDirection)) {
            storedBranch.branchControlPointDirection =
                normalizedOrZero(storedBranch.branchControlPointDirection);
        }
        if (storedBranch.controlPointIndex >= 0 && storedBranch.branchFiberId != 0) {
            fiber.branches.push_back(std::move(storedBranch));
        }
    }

    vc3d::line_annotation::validateStoredControlPoints(fiber.controlPoints);
    fiber.hvClassification = vc::fiber_tracer::classifyFiberHv(
        vc3d::line_annotation::storedControlPointPositions(fiber.controlPoints));
    fiber.manualHvTag = session.fiberManualHvTag;
    fiber.tags = session.fiberTags;
    fiber.width = session.fiberWidth;
    fiber.widthGapFraction = session.fiberWidthGapFraction;
    fiber.optimizationMode = session.fiberOptimizationMode;
    fiber.modelOnly = session.modelOnly;
    return snapshot;
}

LineAnnotationController::StoredFiber
LineAnnotationController::storedFiberFromSession(LineAnnotationSession& session)
{
    // The snapshot carries the session's pin: taken after a running
    // publication's install.
    joinPublication();
    ensureSessionFiberIdentity(session);
    syncLinkedBranchMetadataAfterFiberModification(session);
    return makeStoredFiberSessionSnapshot(session).fiber;
}

void LineAnnotationController::setSessionFiberWidth(LineAnnotationSession& session, double width)
{
    session.fiberWidth = width;
    for (auto& other : _panes) {
        if (other.session && (other.session.get() == &session ||
            (session.fiberId && other.session->fiberId == session.fiberId))) {
            other.session->fiberWidth = width;
            other.session->fiberWidthGapFraction = session.fiberWidthGapFraction;
            if (other.dialog) other.dialog->setFiberWidth(width, session.fiberWidthGapFraction);
        }
    }
}

void LineAnnotationController::saveFiberDisplayAnnotations(LineAnnotationSession& session,
                                                           const std::function<bool()>& stillValid)
{
    // A background save in flight may be storing this fiber: what is read
    // and changed here must start from that save's result.
    if (!joinPublicationOrReport(session.suppressErrorDialogs)) return;
    const QPointer<LineAnnotationController> alive(this);
    // Save metadata without invoking a solve or replacing stored geometry.
    // Newly moved/inserted CPs are persisted with the next geometry save.
    auto stored = session.suppressFiberSave ? std::nullopt : readStoredFiber(session.fiberId, true);
    if (stored) {
        StoredFiber updated = std::move(*stored);
        updated.width = session.fiberWidth;
        updated.widthGapFraction = session.fiberWidthGapFraction;
        for (auto& stored : updated.controlPoints) {
            const auto cp = std::find_if(session.controlPoints.begin(), session.controlPoints.end(),
                [&](const auto& point) { return pointsApproximatelyEqual(point.volumePoint, stored); });
            if (cp != session.controlPoints.end()) {
                stored.displayNormal = cp->displayNormal;
                stored.direction = cp->direction;
                stored.displayNormalSource = cp->displayNormalSource;
            }
        }
        try {
            commitFibers({&updated});
        } catch (const std::exception& ex) {
            showError(tr("Could not save fiber display annotations: %1").arg(QString::fromUtf8(ex.what())), session.suppressErrorDialogs);
            // The modal: nothing scheduled on a controller or session that
            // is no longer valid.
            if (!alive || (stillValid && !stillValid())) {
                return;
            }
        }
    }
    scheduleSessionAutoSave(session);
}

void LineAnnotationController::scheduleSessionAutoSave(LineAnnotationSession& session, bool background)
{
    if (session.readOnly || session.autoSaveScheduled) return;
    session.autoSaveScheduled = true;
    flushSessionAutoSave(session.surfaceName, background);
}

void LineAnnotationController::flushSessionAutoSave(const std::string& surfaceName, bool background)
{
    auto* pane = paneForSurface(surfaceName);
    if (!pane || !pane->session) {
        return;
    }
    auto& session = *pane->session;
    if (!session.autoSaveScheduled) {
        return;
    }
    session.autoSaveScheduled = false;
    if (session.suppressFiberSave || session.controlPoints.empty()) return;
    saveSessionAsFiber(session, false, background);
}

void LineAnnotationController::flushAllPendingSessionAutoSaves(
    const std::function<bool()>& stillValid)
{
    std::vector<std::string> surfaces;
    surfaces.reserve(_panes.size());
    for (const auto& pane : _panes) {
        if (pane.session && pane.session->autoSaveScheduled) {
            surfaces.push_back(pane.session->surfaceName);
        }
    }
    // A flushed save can show a modal (serialization error) and the
    // controller can be destroyed inside it; the next flush must not run on
    // a destroyed object.
    const QPointer<LineAnnotationController> alive(this);
    for (const auto& surfaceName : surfaces) {
        flushSessionAutoSave(surfaceName);
        if (!alive || (stillValid && !stillValid())) {
            return;
        }
    }
}

void LineAnnotationController::saveSessionAsFiber(LineAnnotationSession& session, bool finalize, bool background)
{
    if (background && !finalize) {
        const std::string surfaceName = session.surfaceName;
        if (deferDuringPublication([this, surfaceName] {
                if (auto* pane = paneForSurface(surfaceName); pane && pane->session)
                    saveSessionAsFiber(*pane->session, false, true);
            }, {}, "save:" + surfaceName))
            return;
    }
    // The join can report a failed publication (a modal): the session stays
    // alive across it, and is not saved once its pane has let go of it.
    std::shared_ptr<LineAnnotationSession> held;
    for (const auto& pane : _panes) if (pane.session.get() == &session) held = pane.session;
    const bool joined = joinPublication();
    if (held && std::none_of(_panes.begin(), _panes.end(), [&](const auto& pane) { return pane.session == held; })) return;
    if (!joined) {
        // Not saved (and not found unchanged against what was stored before
        // the unconfirmed save): a failed save for the caller.
        if (session.readOnly || session.fiberDeleted) return;
        ++_fiberSaveFailureCount;
        showError(tr("Could not save fiber: %1").arg(unconfirmedSaveMessage()), session.suppressErrorDialogs);
        return;
    }
    // Clear the immediate-publication reentrancy guard.
    session.autoSaveScheduled = false;
    if (session.readOnly) {
        return;
    }
    // A session whose fiber was deleted underneath it is not saved through
    // here - the close with a final optimization included - or it would
    // recreate the deleted file (or overwrite an import under that name).
    // Checked again after the finalize below, which can yield (its dataset
    // picker) and so let a delete land meanwhile. The transient
    // suppressFiberSave (headless save, retirement window) is deliberately
    // not consulted here: such a session remains eligible for this save
    // path (its close-save in particular).
    if (session.fiberDeleted) {
        return;
    }
    try {
        if (finalize && !finalizeSessionOptimizationSynchronously(session, false)) {
            return;
        }
        if (session.fiberDeleted) {
            return;
        }
        if (session.lineWasOptimized && session.optimizationState == SessionOptimizationState::Optimized) {
            // The line being saved was produced by the optimizer in this
            // session, so any sync-applied needs_reoptimization tag is
            // satisfied. Without this, an ordinary pane save would write
            // the tag back and re-trigger the load-time prompt forever.
            session.fiberTags.erase(
                std::remove(session.fiberTags.begin(), session.fiberTags.end(),
                            std::string{kNeedsReoptimizationTag}),
                session.fiberTags.end());
        }
        if (session.stripReviewedTagOnSave) {
            // An interpolation-mode switch overwrote the geometry; any prior
            // human review verdict is stale. Ordinary edits/merges/splits keep it.
            session.fiberTags.erase(
                std::remove(session.fiberTags.begin(), session.fiberTags.end(),
                            std::string{vc3d::line_annotation::kReviewedTag}),
                session.fiberTags.end());
            session.stripReviewedTagOnSave = false;
        }
        ensureSessionFiberIdentity(session);
        // Resolve the closed peers together, including their lines. Otherwise
        // each cache miss decodes its overlapping branch neighbourhood again.
        std::vector<std::string> saveInputs{session.fiberUuid};
        for (const auto& branch : session.branches) {
            const auto uuid = fiberUuidForId(branch.branchFiberId);
            if (!uuid.empty()) saveInputs.push_back(uuid);
        }
        (void)readStoredFibersCached(saveInputs, true);
        const BranchMetadataSyncResult branchSync =
            syncLinkedBranchMetadataAfterFiberModification(session);
        const auto sessionSnapshot = makeStoredFiberSessionSnapshot(session);
        StoredFiber fiber = sessionSnapshot.fiber;
        session.fiberId = fiber.id;
        session.fiberUsername = fiber.username;
        session.fiberStartedAt = fiber.startedAt;
        session.fiberSequence = fiber.sequence;
        session.fiberFileName = fiber.fileName;
        session.fiberTags = fiber.tags;
        session.fiberMetricsMatchStoredFiber = true;
        for (const auto& pane : _panes) {
            if (pane.session.get() == &session && pane.dialog) {
                pane.dialog->setFiberDisplayName(
                    fiberDisplayNameFromFileName(session.fiberFileName));
            }
        }
        const uint64_t savedFiberId = fiber.id;

        // Open sessions of linked fibers publish with this one; a stored
        // linked fiber needs no write (each link is one shared edge).
        std::vector<FiberSaveSnapshot> snapshots;
        snapshots.push_back(makeFiberSaveSnapshot(fiber));
        for (const uint64_t linkedFiberId : branchSync.affectedFiberIds) {
            if (linkedFiberId == savedFiberId) {
                continue;
            }
            for (const auto& pane : _panes) {
                if (!pane.session || pane.session.get() == &session ||
                    pane.session->fiberId != linkedFiberId ||
                    pane.session->fiberDeleted ||
                    pane.session->taskState != LineAnnotationSession::TaskState::Succeeded ||
                    pane.session->optimizedLine.points.empty() ||
                    pane.session->controlPoints.empty()) {
                    continue;
                }
                StoredFiber linkedFiber = storedFiberFromSession(*pane.session);
                snapshots.push_back(makeFiberSaveSnapshot(linkedFiber));
                break;
            }
        }
        // Compare exactly what commitFiberStoreAction canonicalizes, after
        // resolving peer endpoints. Normalizing an already-read direction is
        // not idempotent in floating point; comparing an intermediate snapshot
        // against storage would manufacture changes on every save.
        auto canonical = snapshots;
        vc3d::line_annotation::canonicalizeFiberSaveSnapshots(canonical);
        const auto sameBranch = [](const auto& a, const auto& b) {
            return a.edgeUuid == b.edgeUuid &&
                a.branchFiberId == b.branchFiberId && a.controlPointIndex == b.controlPointIndex &&
                a.branchControlPointIndex == b.branchControlPointIndex && a.pending == b.pending &&
                a.adjacent == b.adjacent && a.autoLink == b.autoLink &&
                a.controlPointPosition == b.controlPointPosition && a.branchControlPointPosition == b.branchControlPointPosition &&
                a.controlPointDirection == b.controlPointDirection && a.branchControlPointDirection == b.branchControlPointDirection;
        };
        const bool unchanged = std::all_of(canonical.begin(), canonical.end(), [&](const auto& snapshot) {
            const auto& candidate = snapshot.fiber;
            const auto stored = readStoredFibersCached({candidate.uuid}, true);
            if (stored.empty()) return false;
            const auto& previous = stored.front();
            const bool sameFrame = previous.frame.has_value() == candidate.frame.has_value() &&
                (!previous.frame || (previous.frame->volume == candidate.frame->volume &&
                                     previous.frame->storedToVolume == candidate.frame->storedToVolume));
            const bool same = previous.storePin == candidate.storePin && !previous.readOnly &&
                sameFrame && previous.coordinateIdentity == candidate.coordinateIdentity &&
                previous.fileName == candidate.fileName && previous.tags == candidate.tags &&
                previous.width == candidate.width && previous.widthGapFraction == candidate.widthGapFraction &&
                previous.optimizationMode == candidate.optimizationMode && previous.manualHvTag == candidate.manualHvTag &&
                previous.controlPoints == candidate.controlPoints && previous.linePoints == candidate.linePoints &&
                std::is_permutation(previous.branches.begin(), previous.branches.end(),
                                    candidate.branches.begin(), candidate.branches.end(), sameBranch) &&
                fiberSourceMetadata(previous) == fiberSourceMetadata(candidate);
            if (!same)
                Logger()->debug("Line annotation save: {} differs from its stored fiber (pin {} frame {} identity {} name {} "
                               "tags {} width {} mode {} hv {} controls {} line {} branches {} source {})",
                               candidate.fileName, previous.storePin == candidate.storePin, sameFrame,
                               previous.coordinateIdentity == candidate.coordinateIdentity,
                               previous.fileName == candidate.fileName, previous.tags == candidate.tags,
                               previous.width == candidate.width && previous.widthGapFraction == candidate.widthGapFraction,
                               previous.optimizationMode == candidate.optimizationMode,
                               previous.manualHvTag == candidate.manualHvTag,
                               previous.controlPoints == candidate.controlPoints, previous.linePoints == candidate.linePoints,
                               std::is_permutation(previous.branches.begin(), previous.branches.end(),
                                                   candidate.branches.begin(), candidate.branches.end(), sameBranch),
                               fiberSourceMetadata(previous) == fiberSourceMetadata(candidate));
            return same;
        });
        if (unchanged) return;
        // A placement's save: published off the GUI thread like the
        // placement itself (the install refreshes the panes as below).
        if (background && !finalize && publishInBackground(snapshots)) return;
        commitFiberStoreAction(snapshots);
        applyCommittedFibers(snapshots);
        invalidateFiberAlignmentMetrics(savedFiberId, true);
        for (const auto& pane : _panes) {
            if (pane.session && pane.session->fiberId == savedFiberId) {
                pushFiberUiState(pane);
            }
        }
        refreshBranchLineViews(savedFiberId);
    } catch (const std::exception& ex) {
        // Destructive follow-ups check this count before proceeding.
        ++_fiberSaveFailureCount;
        showError(tr("Could not save fiber: %1").arg(QString::fromStdString(ex.what())),
                  session.suppressErrorDialogs);
    }
}

nlohmann::json LineAnnotationController::fiberSourceMetadata(const StoredFiber& fiber)
{
    nlohmann::json source = {{"username", fiber.username}, {"started_at", fiber.startedAt},
        {"sequence", fiber.sequence}, {"model_only", fiber.modelOnly},
        {"hv_classification", {
            {"z_distance", fiber.hvClassification.zDistance},
            {"control_point_length", fiber.hvClassification.fiberLength},
            {"horizontal_score", fiber.hvClassification.horizontalScore},
            {"vertical_score", fiber.hvClassification.verticalScore},
            {"automatic_tag", vc::fiber_tracer::fiberHvTagToString(fiber.hvClassification.automaticTag)},
            {"automatic_certainty", fiber.hvClassification.automaticCertainty}}}};
    auto controls = fiber.controlPoints;
    if (!controls.empty()) controls.back().segmentToNext.reset();
    vc3d::line_annotation::syncGapSpanTags(controls);
    auto& annotations = source["control_points_attributes"] = nlohmann::json::array();
    for (const auto& point : controls) {
        auto annotation = vc3d::line_annotation::storedControlPointToJson(point);
        annotation.erase("position");
        annotations.push_back(std::move(annotation));
    }
    return source;
}

LineAnnotationController::FiberSaveSnapshot
LineAnnotationController::makeFiberSaveSnapshot(const StoredFiber& fiber)
{
    ensureFiberLines(fiber);
    FiberSaveSnapshot snapshot;
    snapshot.fiber = fiber;
    if ((!fiber.storePin || !fiber.storePin->stored()) && _state && _state->currentVolume()) {
        // A fiber created in an annotation pane is in the volume's voxels.
        for (const auto& pane : _panes) if (pane.session && pane.session->fiberUuid == fiber.uuid) {
            snapshot.fiber.coordinateIdentity["coordinates"]=vc::objects::volumeCoordinates(*_state->annotationVolume());
            break;
        }
    }
    if (!_state || !_state->storeFor("fiber"))
        throw std::runtime_error("Open a project (or choose a fiber store) before editing fibers");
    return snapshot;
}

void LineAnnotationController::commitFibers(std::initializer_list<StoredFiber*> fibers)
{
    std::vector<FiberSaveSnapshot> snapshots;
    for (const auto* fiber : fibers)
        if (std::none_of(snapshots.begin(), snapshots.end(), [&](const auto& saved) { return saved.fiber.uuid == fiber->uuid; }))
            snapshots.push_back(makeFiberSaveSnapshot(*fiber));
    try {
        commitFiberStoreAction(snapshots);
        for (auto* fiber : fibers) for (const auto& saved : snapshots)
            if (fiber->uuid == saved.fiber.uuid) *fiber = saved.fiber;
        applyCommittedFibers(snapshots);
    } catch (...) {
        ++_fiberSaveFailureCount;
        throw;
    }
}

void LineAnnotationController::applyCommittedFibers(const std::vector<FiberSaveSnapshot>& snapshots, bool supersedeSolves)
{
    // Holders of derived views see the commit before its store event arrives.
    ++_fiberDataGeneration;
    for (auto& pane : _panes) if (pane.session) {
        auto& session = *pane.session;
        const auto snapshot = std::find_if(snapshots.begin(), snapshots.end(), [&](const auto& candidate) { return candidate.fiber.uuid == session.fiberUuid; });
        if (snapshot == snapshots.end()) continue;
        const StoredFiber* saved = &snapshot->fiber;
        // A background publication saved a snapshot taken on the GUI thread
        // before it started: its install brings the pin and store ids only,
        // which a running solve's landing picks up from the live session.
        if (supersedeSolves && session.watcher && session.storePin != saved->storePin) session.solveQueue.noteSessionMutated();
        session.storePin = saved->storePin;
        session.graphCommit = saved->graphCommit;
        session.coordinateIdentity = saved->coordinateIdentity;
        session.frame = saved->frame;
        const auto ordering = storedIndexMapForSessionControls(session.controlPoints);
        const auto matches = [&](size_t i) {
            return ordering[i] >= 0 && size_t(ordering[i]) < saved->controlPoints.size() &&
                session.controlPoints[i].volumePoint == saved->controlPoints[ordering[i]];
        };
        bool unshifted = ordering.size() == saved->controlPoints.size();
        for (size_t i = 0; unshifted && i < ordering.size(); ++i) unshifted = matches(i);
        if (unshifted) {
            // The session's controls are the saved ones: their ids as stored.
            for (size_t i = 0; i < ordering.size(); ++i)
                session.controlPoints[i].storeId = saved->controlPoints[ordering[i]].storeId;
            continue;
        }
        // Controls were placed or removed since the snapshot: a control keeps
        // the id it has; one without takes the saved id at its rank, else at
        // its position, that no other control holds (two can share a position).
        const auto unheld = [&](int64_t id) {
            return id >= 0 && std::none_of(session.controlPoints.begin(), session.controlPoints.end(),
                                           [&](const auto& other) { return other.storeId == id; });
        };
        for (size_t i = 0; i < ordering.size(); ++i) {
            auto& control = session.controlPoints[i];
            if (control.storeId >= 0) continue;
            if (matches(i) && unheld(saved->controlPoints[ordering[i]].storeId)) {
                control.storeId = saved->controlPoints[ordering[i]].storeId;
                continue;
            }
            const auto same = std::find_if(saved->controlPoints.begin(), saved->controlPoints.end(), [&](const auto& stored) {
                return control.volumePoint == stored && unheld(stored.storeId);
            });
            if (same != saved->controlPoints.end()) control.storeId = same->storeId;
        }
    }
}

void LineAnnotationController::waitForFiberSaves()
{
    if (_state) _state->objectStoreSession()->finalize();
}

bool LineAnnotationController::isReciprocalBranchRef(const StoredFiber& fiber,
                                                     const FiberBranchRef& branch,
                                                     const FiberBranchRef& candidate)
{
    return vc3d::line_annotation::reciprocalBranchRefMatches(
        fiber, branch, candidate,
        [](const cv::Vec3d& a, const cv::Vec3d& b) {
            return pointsApproximatelyEqual(a, b);
        },
        [](const cv::Vec3d& a, const cv::Vec3d& b) {
            return branchDirectionsCompatible(a, b);
        });
}

void LineAnnotationController::showError(const QString& message, bool suppressDialog) const
{
    if (_activeFiberSaveBatch) {
        _activeFiberSaveBatch->addError(message);
        Logger()->warn("Line Annotation (headless save): {}", message.toStdString());
        return;
    }
    if (_errorDialogsSuppressed || suppressDialog) {
        if (_errorDialogsSuppressed) {
            _lastSuppressedError = message;
        }
        Logger()->warn("Line Annotation (suppressed dialog): {}", message.toStdString());
        return;
    }
    if (_parentWidget) {
        Logger()->warn("Line Annotation: {}", message.toStdString());
        QMessageBox::warning(_parentWidget, tr("Line Annotation"), message);
    } else {
        Logger()->warn("Line Annotation: {}", message.toStdString());
    }
}

void LineAnnotationController::setErrorDialogsSuppressed(bool suppressed)
{
    _errorDialogsSuppressed = suppressed;
    if (!suppressed) {
        _lastSuppressedError.clear();
    }
}

bool LineAnnotationController::errorDialogsSuppressed() const
{
    return _errorDialogsSuppressed;
}

QString LineAnnotationController::takeLastSuppressedError()
{
    QString message = _lastSuppressedError;
    _lastSuppressedError.clear();
    return message;
}

void LineAnnotationController::ensureFiberLines(const StoredFiber& fiber) const
{
    if (!fiber.editorError.empty()) throw std::runtime_error(fiber.editorError);
    if (fiber.linePointsLoaded) return;
    fiber.linePoints = std::move(readFiberLines({&fiber}).front());
    fiber.linePointsLoaded = true;
}

std::vector<std::vector<cv::Vec3d>> LineAnnotationController::readFiberLines(
    const std::vector<const StoredFiber*>& fibers) const
{
    std::vector<std::vector<cv::Vec3d>> lines(fibers.size());
    if (fibers.empty()) return lines;
    for (const auto* fiber : fibers)
        if (!fiber->storePin || !fiber->storePin->geometryRevision) throw std::runtime_error("Fiber geometry pin is missing");
    const auto& attachment = fibers.front()->storePin->attachment;
    _state->objectStoreSession()->readStore(attachment, [&](const vc::objects::StoreReader& reader, const auto& cancel) {
        vc::objects::GeometrySnapshot snapshot(reader);
        for (const auto* fiber : fibers)
            if (fiber->storePin->attachment.storeUuid != attachment.storeUuid)
                throw std::runtime_error("Fiber lines read from more than one store");
        // The pinned revisions, in one batched (and cached: numbered revisions
        // are immutable) read, so each line is read from its own revision
        // without a current-head read per fiber (a round trip on a hosted store).
        std::vector<vc::objects::ObjectVersion> references;
        for (const auto* fiber : fibers)
            if (fiber->storePin->stored()) references.push_back(fiber->storePin->reference());
        const auto revisions = references.empty() ? std::vector<std::optional<vc::objects::ObjectRevision>>{}
                                                  : reader.objectsAtVersions(references);
        {
            std::vector<std::string> geometries;
            for (const auto* fiber : fibers) geometries.push_back(*fiber->storePin->geometryRevision);
            reader.prefetchGeometry(geometries, {"line_points", "control_points"}, {});
        }
        for (size_t i = 0, next = 0; i < fibers.size(); ++i) {
            if (cancel.load()) throw std::runtime_error("Object store read cancelled");
            const auto& fiber = *fibers[i];
            const vc::objects::ObjectRevision* head = nullptr;
            if (fiber.storePin->stored()) {
                const auto& revision = revisions.at(next++);
                if (revision && revision->objectUuid == fiber.uuid &&
                    revision->geometryRevision == fiber.storePin->geometryRevision)
                    head = &*revision;
            }
            const auto view = head ? snapshot.fiber(*head) : snapshot.fiber(fiber.uuid, *fiber.storePin->geometryRevision);
            const auto line = storedFiberLinePoints(view, fiber.frame, head);
            lines[i].reserve(line.size());
            for (const auto& point : line) lines[i].emplace_back(point[0], point[1], point[2]);
        }
    });
    return lines;
}

std::vector<LineAnnotationController::StoredFiber> LineAnnotationController::readStoredFibers(
    const std::optional<std::vector<std::string>>& uuids, bool lines,
    FiberDependencies* dependencies) const
{
    FiberReadContext context;
    context.connection = _state ? _state->objectStoreSession() : nullptr;
    context.attachment = _state ? _state->storeFor("fiber") : std::nullopt;
    context.hasVolume = _state && bool(_state->currentVolume());
    context.target = _state ? _state->annotationVolume().value_or(vc::project::AnnotationVolume{}) : vc::project::AnnotationVolume{};
    context.idForUuid = [this](const std::string& uuid) { return fiberIdForUuid(uuid); };
    return readStoredFibersInContext(context, uuids, lines, dependencies);
}

LineAnnotationController::StoredFiberHeadState LineAnnotationController::storedFiberHeadState(
    const vc::objects::ObjectRecord& record)
{
    // Listings attach the numbered head to every record they return.
    if (!record.version) throw std::runtime_error("Object listing without versions");
    return record.reference();
}

std::vector<LineAnnotationController::StoredFiber> LineAnnotationController::readStoredFibersInContext(
    FiberReadContext& context, const std::optional<std::vector<std::string>>& uuids,
    bool lines, FiberDependencies* dependencies)
{
    // A commit during the read (this controller's own background save, or
    // another client's) leaves a graph that straddles two store positions:
    // such a read is discarded and made again, at the new position.
    // The same for any other failure of a read that a commit overtook (a
    // store without history no longer has a version listed a moment ago).
    for (int attempt = 0;; ++attempt) {
        std::optional<vc::objects::StoreStatus> before;
        const auto position = [&]() -> std::optional<vc::objects::StoreStatus> {
            std::optional<vc::objects::StoreStatus> status;
            try {
                if (context.connection && context.attachment)
                    context.connection->readStore(*context.attachment, [&](const vc::objects::StoreReader& reader, const auto&) {
                        status = reader.status();
                    });
            } catch (const std::exception&) {
            }
            return status;
        };
        try {
            return readStoredFibersInContextOnce(context, uuids, lines, dependencies, &before);
        } catch (const FiberGraphMoved&) {
            if (attempt == 3) throw;
        } catch (const std::exception&) {
            if (attempt == 3 || !before) throw;
            const auto now = position();
            if (!now || (now->storeUuid == before->storeUuid && now->generation == before->generation &&
                         now->commitSequence == before->commitSequence))
                throw;
        }
        if (dependencies) dependencies->clear();
    }
}

std::vector<LineAnnotationController::StoredFiber> LineAnnotationController::readStoredFibersInContextOnce(
    FiberReadContext& context, const std::optional<std::vector<std::string>>& uuids,
    bool lines, FiberDependencies* dependencies, std::optional<vc::objects::StoreStatus>* startedAt)
{
    using namespace vc::objects;
    std::vector<StoredFiber> result;
    const auto& connection = context.connection;
    const auto& attachment = context.attachment;
    const auto& target = context.target;
    if (!attachment || (uuids && uuids->empty())) return result;
    const bool readOnly = !connection->writable(*attachment);
    connection->readStore(*attachment, [&](const StoreReader& reader, const auto& cancel) {
        // One status for the pins, the heads selected below and the validation
        // stamp, read before every read it certifies (transforms included).
        QElapsedTimer readTimer;
        readTimer.start();
        const auto state = reader.status();
        if (startedAt) *startedAt = state;
        if (context.observedStatus) context.observedStatus(state);
        const auto activeGeneration = state.generation;
        const auto& loadedStatus = state;
        // Fibers bound to the open volume (by scale or a registration) are read in its voxels.
        const auto transforms = context.hasVolume ? std::optional(reader.volumeTransforms()) : std::nullopt;
        const qint64 transformsMs = readTimer.elapsed();
        qint64 lapListMs = 0, lapHeadsMs = 0;
        QElapsedTimer lap;
        // `reader` is the caller's or a worker's own: every decode reads
        // through the reader of the thread it runs on. `id` is assigned by
        // the caller, in decode order.
        auto decode = [&](const StoreReader& reader, const ObjectRecord& object, const ObjectRevision& head,
                          bool withLines, uint64_t id) {
            StoredFiber fiber;
            fiber.uuid = object.uuid;
            fiber.readOnly = readOnly;
            fiber.linePointsLoaded = withLines;
            fiber.fileName = object.name + ".json";
            fiber.generation = object.version.value();
            fiber.tags = object.tags;
            fiber.storePin = pinOf(*attachment, head, activeGeneration);
            fiber.graphCommit = loadedStatus.commitSequence;
            fiber.id = id;
            try {
                if (!head.geometryRevision) throw std::runtime_error("Fiber has no geometry");
                // Controls always; the sampled line only when asked for.
                // Read from the head revision itself: no current-head reads.
                const auto view = GeometrySnapshot(reader).fiber(head);
                const auto metadata = nlohmann::json::parse(object.meta);
                if (transforms)
                    if (const auto mapping = transforms->toVolume(metadata, target.volume, target.scale))
                        fiber.frame = vc3d::line_annotation::FiberVolumeFrame{target, *mapping};
                vc::geometry::Fiber geometry;
                geometry.controlPointIds = view.controlPointIds(0, view.controlPointCount());
                geometry.controlPoints = fiber.frame
                    ? view.viewTransformedAt(target.volume, target.scale, &*transforms).points("control_points", 0, view.controlPointCount())
                    : view.controlPoints(0, view.controlPointCount());
                if (withLines) geometry.linePoints = storedFiberLinePoints(view, fiber.frame, &head);
                const auto source = metadata.value("source", nlohmann::json::object());
                fiber.username = source.value("username", std::string{"anon"});
                fiber.startedAt = source.value("started_at", std::string{});
                fiber.sequence = source.value("sequence", uint64_t{0});
                fiber.modelOnly = source.value("model_only", false);
                if (metadata.contains("coordinates")) fiber.coordinateIdentity["coordinates"] = metadata.at("coordinates");
                if (object.fiber) {
                    fiber.width = fiber.frame ? object.fiber->width * fiber.frame->storedToVolume.lengthScale()
                                              : object.fiber->width;
                    fiber.widthGapFraction = object.fiber->widthGapFraction;
                    if (!object.fiber->optimizationMode.empty())
                        fiber.optimizationMode = vc3d::line_annotation::fiberOptimizationModeFromString(object.fiber->optimizationMode);
                    if (object.fiber->manualFamily) fiber.manualHvTag = object.fiber->family;
                }
                auto attributes = reader.geometryPointAnnotations(*head.geometryRevision, "control_points");
                for (size_t i = 0; i < geometry.controlPoints.size(); ++i) {
                    auto entry = std::move(attributes.at(i));
                    if (entry.is_null()) entry = nlohmann::json::object();
                    entry["position"] = geometry.controlPoints[i];
                    vc3d::line_annotation::StoredControlPoint cp{cv::Vec3d{geometry.controlPoints[i][0],geometry.controlPoints[i][1],geometry.controlPoints[i][2]}};
                    try {
                        cp = vc3d::line_annotation::storedControlPointFromJson(entry, vc3d::line_annotation::kFiberFormatVersion);
                    } catch (const std::exception& error) {
                        fiber.readOnly = true;
                        fiber.editorError = error.what();
                    }
                    cp.storeId = geometry.controlPointIds.at(i);
                    if (fiber.frame) {
                        const auto& m = fiber.frame->storedToVolume;
                        if (cp.direction) cp.direction = mapDirection(m, *cp.direction);
                        if (cp.displayNormal) cp.displayNormal = mapNormal(m, *cp.displayNormal);
                    }
                    fiber.controlPoints.push_back(std::move(cp));
                }
                for (const auto& point : geometry.linePoints)
                    fiber.linePoints.emplace_back(point[0], point[1], point[2]);
                fiber.hvClassification = vc::fiber_tracer::classifyFiberHv(
                    vc3d::line_annotation::storedControlPointPositions(fiber.controlPoints));
            } catch (const std::exception& error) {
                fiber.readOnly = true; fiber.editorError = error.what();
                fiber.controlPoints.clear(); fiber.linePoints.clear();
            }
            if (!fiber.editorError.empty())
                Logger()->warn("Fiber {} cannot be edited: {}", fiber.uuid, fiber.editorError);
            return fiber;
        };
        // Branch endpoints outside the request are decoded (controls only) so
        // every reference resolves in this snapshot; only requested fibers return.
        // Each fiber is decoded from its current revision (its record at that
        // version), read in batches: one listing, then the versions it names.
        std::vector<ObjectRevision> objects;
        std::set<std::string> requested;
        // Active fiber_branch edges incident to the requested fibers, when
        // already selected for the peers (the dependency pass reuses them).
        std::vector<EdgeRecord> requestedLinks;
        bool requestedLinksRead = false;
        auto heads = [&](ObjectSelection selection) {
            selection.kind = "fiber";
            std::vector<ObjectVersion> references;
            lap.start();
            for (const auto& record : reader.selectObjects(selection, std::vector<std::string>{})) {
                if (!record.version) throw std::runtime_error("Fiber listing without versions");
                references.push_back(record.reference());
            }
            lapListMs += lap.elapsed();
            std::map<std::string, ObjectRevision> result;
            if (references.empty()) return result;
            QElapsedTimer headsLap;
            headsLap.start();
            const auto atVersions = reader.objectsAtVersions(references);
            lapHeadsMs += headsLap.elapsed();
            for (auto head : atVersions) {
                // Listed a moment ago: a store without history no longer has
                // the version once another commit replaced it. Read again.
                if (!head) throw FiberGraphMoved("Missing object revision");
                result.emplace(head->objectUuid, std::move(*head));
            }
            return result;
        };
        if (uuids) {
            ObjectSelection selection;
            selection.uuids = *uuids;
            auto found = heads(selection);
            for (const auto& uuid : *uuids)
                if (const auto head = found.find(vc::objects::util::canonicalUuid(uuid)); head != found.end() &&
                    requested.insert(head->first).second)
                    objects.push_back(head->second);
            // Every requested fiber's lifecycle-active links in one selection
            // (the same edges reader.neighbours() follows), instead of one
            // neighbours() query per fiber: on a hosted store each query is a
            // network round trip. Peers in requested-UUID order, then edge-UUID
            // order per fiber (neighbours() followed edge insertion order: only
            // the runtime IDs of peers first seen here can differ, and those
            // already depend on which fibers were read first); the heads()
            // listing below keeps only fibers.
            std::vector<std::string> peers;
            if (!requested.empty()) {
                EdgeSelection links;
                links.kind = "fiber_branch";
                links.endpointUuids = std::vector<std::string>(requested.begin(), requested.end());
                requestedLinks = reader.selectEdges(links);
                requestedLinksRead = true;
            }
            std::map<std::string, std::vector<const EdgeRecord*>> linksOf;
            for (const auto& edge : requestedLinks) {
                if (requested.contains(edge.aUuid)) linksOf[edge.aUuid].push_back(&edge);
                if (edge.bUuid != edge.aUuid && requested.contains(edge.bUuid)) linksOf[edge.bUuid].push_back(&edge);
            }
            for (const auto& [uuid, edges] : linksOf)
                for (const auto* edge : edges) {
                    const auto& peer = edge->aUuid == uuid ? edge->bUuid : edge->aUuid;
                    if (!requested.contains(peer) && std::find(peers.begin(), peers.end(), peer) == peers.end())
                        peers.push_back(peer);
                }
            if (!peers.empty()) {
                selection.uuids = peers;
                found = heads(selection);
                for (const auto& peer : peers)
                    if (const auto head = found.find(peer); head != found.end()) objects.push_back(head->second);
            }
        } else {
            for (auto& [uuid, head] : heads({})) {
                requested.insert(uuid);
                objects.push_back(std::move(head));
            }
        }
        // Dependencies are recorded from the state the decode below uses: the
        // links selected before decoding, a decoded endpoint's head from the very
        // revision decoded, and any other endpoint's head from a listing taken
        // before decoding (a later change only makes the record older => it is
        // revalidated). One edge selection and one listing for all fibers.
        if (context.testStage) context.testStage("decode-heads");
        std::vector<ObjectVersion> versions;
        for (const auto& head : objects) versions.push_back(head.reference());
        // The pinned relationships the decode below resolves branches from.
        const qint64 beforeRelationshipsMs = readTimer.elapsed();
        const auto selectedRelationships = versions.empty() ? std::vector<SelectedRelationship>{}
                                                            : reader.relationshipsAt(versions);
        const qint64 relationshipsMs = readTimer.elapsed() - beforeRelationshipsMs;
        std::map<std::string, ObjectRecord> undecodedHeads;
        if (dependencies && !requested.empty()) {
            // Include inapplicable links too: a peer edit can restore their
            // applicability. Retired/missing peers remain dependencies.
            if (!requestedLinksRead) {
                EdgeSelection links;
                links.kind = "fiber_branch";
                links.endpointUuids = std::vector<std::string>(requested.begin(), requested.end());
                requestedLinks = reader.selectEdges(links);
                requestedLinksRead = true;
            }
            std::set<std::string> decodedUuids, undecoded;
            for (const auto& head : objects) decodedUuids.insert(head.objectUuid);
            for (const auto& edge : requestedLinks)
                for (const auto& endpoint : {edge.aUuid, edge.bUuid})
                    if (!decodedUuids.contains(endpoint)) undecoded.insert(endpoint);
            for (const auto& relationship : selectedRelationships)
                if (const auto& edge = relationship.relationship.record; edge.kind == "fiber_branch")
                    for (const auto& endpoint : {edge.aUuid, edge.bUuid})
                        if (!decodedUuids.contains(endpoint)) undecoded.insert(endpoint);
            // An empty uuid list would select every object.
            if (!undecoded.empty()) {
                ObjectSelection selection;
                selection.uuids = std::vector<std::string>(undecoded.begin(), undecoded.end());
                selection.includeRetired = true;
                for (auto& record : reader.selectObjects(selection, std::vector<std::string>{"version", "retired"}))
                    undecodedHeads.emplace(record.uuid, std::move(record));
            }
        }
        // A hosted reader fetches every decode's geometry in a few batched
        // requests instead of four or five per fiber (same bytes).
        {
            std::vector<std::string> revisions, withLines;
            for (const auto& head : objects)
                if (head.geometryRevision)
                    (lines && requested.contains(head.objectUuid) ? withLines : revisions).push_back(*head.geometryRevision);
            // Best effort: one unreadable geometry fails the whole batch, and
            // the decodes below then read (and report) each fiber on its own.
            if (objects.size() > 16)
                Logger()->info("fiber read: before the decode {} ms = status+transforms {} · list {} · heads {} · "
                               "relationships {} · links and rest {}",
                               readTimer.elapsed(), transformsMs, lapListMs, lapHeadsMs, relationshipsMs,
                               readTimer.elapsed() - transformsMs - lapListMs - lapHeadsMs - relationshipsMs);
            QElapsedTimer prefetchTimer;
            prefetchTimer.start();
            try {
                if (!revisions.empty())
                    reader.prefetchGeometry(revisions, {"control_points", "control_point_ids"}, {"control_points"});
                if (!withLines.empty())
                    reader.prefetchGeometry(withLines, {"control_points", "control_point_ids", "line_points"}, {"control_points"});
            } catch (const std::exception&) {
            }
            if (objects.size() > 16)
                Logger()->info("fiber read: prefetch of {} geometries {} ms", objects.size(), prefetchTimer.elapsed());
        }
        std::vector<StoredFiber> decoded(objects.size());
        std::unordered_map<std::string, size_t> byUuid;
        std::unordered_map<std::string, StoredFiberHeadState> decodedHeads;
        QElapsedTimer decodeLoopTimer;
        decodeLoopTimer.start();
        // Ids in decode order, before any worker runs: the id source is the
        // caller's and is not shared between threads.
        std::vector<uint64_t> ids(objects.size());
        for (size_t i = 0; i < objects.size(); ++i) {
            byUuid[objects[i].objectUuid] = i;
            decodedHeads.insert_or_assign(objects[i].objectUuid, objects[i].reference());
            ids[i] = context.idForUuid(objects[i].objectUuid);
        }
        // A fiber's decode is JSON parsing inside the store and depends on
        // that fiber alone. A local store hands every worker a reader of its
        // own; each proves it reads the position this read started at, so
        // the result is the one a single reader would have produced. A
        // hosted reader batches its requests and stays on this thread.
        std::atomic<size_t> next{0}, done{0};
        std::mutex progressMutex;
        const auto cancelled = [&]() { return cancel.load() || (context.cancelled && context.cancelled()); };
        const auto decodeFrom = [&](const StoreReader& own) {
            for (size_t i = next.fetch_add(1); i < objects.size(); i = next.fetch_add(1)) {
                if (cancelled()) throw std::runtime_error("Object store read cancelled");
                const auto& head = objects[i];
                decoded[i] = decode(own, head.record, head, lines && requested.contains(head.objectUuid), ids[i]);
                const auto count = done.fetch_add(1) + 1;
                if (context.progress) {
                    std::lock_guard lock(progressMutex);
                    context.progress(std::int64_t(count), std::int64_t(objects.size()));
                }
            }
        };
        const bool local = dynamic_cast<const LocalStoreReader*>(&reader) != nullptr;
        const size_t workers = !local || objects.empty()
            ? 1
            : fiberReadTestWorkers > 0
                ? std::min(fiberReadTestWorkers, objects.size())
                : objects.size() < 32
                    ? 1
                    : std::min<size_t>({CState::kStoreReadWorkers, std::max(1u, std::thread::hardware_concurrency()),
                                        objects.size() / 8});
        if (workers <= 1) {
            decodeFrom(reader);
        } else {
            std::vector<std::exception_ptr> failures(workers);
            const auto work = [&](size_t worker) {
                try {
                    if (worker == 0) return decodeFrom(reader);
                    connection->readStore(*attachment, [&](const StoreReader& own, const auto&) {
                        const auto now = own.status();
                        if (now.storeUuid != state.storeUuid || now.generation != state.generation ||
                            now.commitSequence != state.commitSequence)
                            throw FiberGraphMoved("The store moved during the fiber read");
                        decodeFrom(own);
                    });
                } catch (...) {
                    failures[worker] = std::current_exception();
                    next.store(objects.size()); // the others stop at their next fiber
                }
            };
            std::vector<std::thread> pool;
            for (size_t worker = 1; worker < workers; ++worker) pool.emplace_back(work, worker);
            work(0);
            for (auto& thread : pool) thread.join();
            // A moved store outranks what it made the other workers fail with.
            for (const auto& failure : failures)
                if (failure) try { std::rethrow_exception(failure); } catch (const FiberGraphMoved&) { throw; } catch (...) {}
            for (const auto& failure : failures)
                if (failure) std::rethrow_exception(failure);
        }
        if (objects.size() > 16)
            Logger()->info("fiber read: decode of {} fibers {} ms on {} readers", objects.size(),
                           decodeLoopTimer.elapsed(), workers);
        if (dependencies && !requested.empty()) {
            // The decode is exact as of `state` for everything read from the
            // store; hosted transforms are known current only up to
            // transformsCheckedAt. Stamp the older of the two, and owe the
            // transform check from there (the cache's checked position never
            // passes a position its entries' transforms were not checked at).
            std::optional<vc::objects::FeedCursor> stamp =
                vc::objects::FeedCursor{state.storeUuid, state.generation, state.commitSequence, 0};
            if (const auto& checked = context.transformsCheckedAt) {
                if (checked->storeUuid != state.storeUuid || checked->generation != state.generation) stamp.reset();
                else if (checked->sequence < state.commitSequence) {
                    stamp = *checked;
                    if (context.position && context.position->storeUuid == checked->storeUuid &&
                        context.position->generation == checked->generation &&
                        context.position->sequence > checked->sequence)
                        context.position = *checked;
                }
            }
            for (const auto& uuid : requested) (*dependencies)[uuid].validatedAt = stamp;
            // Every link of a requested fiber: the current active ones and the
            // pinned ones the decode used (a retired peer's kept relationship can
            // still be pinned while no longer active), each with the peer's head
            // as decoded (or listed before decoding; nullopt if neither).
            const auto depend = [&](const std::string& edgeUuid, const std::string& a, const std::string& b) {
                for (const auto& [uuid, peer] : {std::pair{a, b}, std::pair{b, a}})
                    if (requested.contains(uuid)) {
                        auto& dependency = (*dependencies)[uuid];
                        dependency.relationships.insert(edgeUuid);
                        std::optional<StoredFiberHeadState> head;
                        if (const auto found = decodedHeads.find(peer); found != decodedHeads.end()) head = found->second;
                        else if (const auto listed = undecodedHeads.find(peer); listed != undecodedHeads.end())
                            head = storedFiberHeadState(listed->second);
                        dependency.peers[peer] = head;
                    }
            };
            for (const auto& edge : requestedLinks) depend(edge.uuid, edge.aUuid, edge.bUuid);
            for (const auto& relationship : selectedRelationships) {
                const auto& edge = relationship.relationship.record;
                if (edge.kind == "fiber_branch") depend(edge.uuid, edge.aUuid, edge.bUuid);
            }
        }
        for (const auto& relationship : selectedRelationships) {
            const auto& edge = relationship.relationship.record;
            if (!relationship.applicable || edge.kind != "fiber_branch") continue;
            if (!requested.contains(edge.aUuid) && !requested.contains(edge.bUuid)) continue;
            auto& a = decoded.at(byUuid.at(edge.aUuid));
            auto& b = decoded.at(byUuid.at(edge.bUuid));
            try {
                const auto index = [](const StoredFiber& fiber, const Anchor& anchor) {
                    std::vector<int64_t> ids;
                    for (const auto& cp : fiber.controlPoints) ids.push_back(cp.storeId);
                    return fiberBranchControlIndex(ids, anchor);
                };
                const auto ai = index(a, edge.aAnchor), bi = index(b, edge.bAnchor);
                const auto append = [&](StoredFiber& local, const StoredFiber& target, size_t i, size_t j,
                                        const Anchor& own, const Anchor& other) {
                    if (!own.direction || !other.direction) throw std::runtime_error("Missing fiber branch direction");
                    FiberBranchRef branch;
                    branch.edgeUuid = edge.uuid;
                    branch.controlPointIndex = i; branch.branchControlPointIndex = j;
                    branch.branchFiberId = target.id; branch.branchFileName = target.fileName;
                    branch.controlPointPosition = local.controlPoints.at(i);
                    branch.branchControlPointPosition = target.controlPoints.at(j);
                    // Anchor directions are in each fiber's stored frame.
                    const auto direction = [](const StoredFiber& fiber, const Anchor& anchor) {
                        const cv::Vec3d d{(*anchor.direction)[0], (*anchor.direction)[1], (*anchor.direction)[2]};
                        return fiber.frame ? mapDirection(fiber.frame->storedToVolume, d) : d;
                    };
                    branch.controlPointDirection = direction(local, own);
                    branch.branchControlPointDirection = direction(target, other);
                    branch.branchInVolume = target.frame.has_value();
                    const auto meta = nlohmann::json::parse(edge.meta);
                    branch.pending = edge.approvalState != "approved";
                    branch.adjacent = meta.value("adjacent", false);
                    branch.autoLink = meta.value("auto", false);
                    vc3d::line_annotation::normalizeBranchRefReviewState(branch);
                    local.branches.push_back(std::move(branch));
                };
                if (requested.contains(a.uuid)) append(a,b,ai,bi,edge.aAnchor,edge.bAnchor);
                if (requested.contains(b.uuid)) append(b,a,bi,ai,edge.bAnchor,edge.aAnchor);
            } catch (const std::exception& error) {
                a.readOnly = b.readOnly = true;
                a.editorError = b.editorError = error.what();
            }
        }
        for (auto& fiber : decoded) if (requested.contains(fiber.uuid)) result.push_back(std::move(fiber));
        const auto after = reader.status();
        if (after.storeUuid != loadedStatus.storeUuid || after.generation != loadedStatus.generation ||
            after.commitSequence != loadedStatus.commitSequence)
            throw FiberGraphMoved("Fiber graph changed while loading; reload it");
    });
    return result;
}

std::optional<vc::objects::FeedCursor> LineAnnotationController::fiberStoreView(
    const vc::objects::AttachmentIdentity& attachment) const
{
    if (!_fiberStoreViewEnabled) return std::nullopt;
    if (_fiberStoreView && _fiberStoreViewAttachment == attachment) return _fiberStoreView;
    const auto connection = _state ? _state->objectStoreSession() : nullptr;
    if (!connection) return std::nullopt;
    try {
        if (!connection->hosted(attachment)) return std::nullopt;
        // The attachment's last completed check: every commit up to it is in
        // an event already delivered or still queued (and a queued one finds
        // nothing to do for entries decoded at or after it).
        const auto checked = connection->freshness(attachment);
        if (!checked || !checked->error.empty() || !checked->status) return std::nullopt;
        _fiberStoreView = vc::objects::FeedCursor{checked->status->storeUuid, checked->status->generation,
                                                  checked->status->commitSequence, 0};
        _fiberStoreViewAttachment = attachment;
        return _fiberStoreView;
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

void LineAnnotationController::advanceFiberStoreView(const vc::objects::FeedCursor& position)
{
    // Entries confirmed at the view saw every commit up to it and were just
    // checked against those up to `position`: they are confirmed there too.
    // Entries stamped elsewhere (a worker's merge) keep their stamp and are
    // confirmed by their next validation's listing.
    const auto atView = [&](const vc::objects::FeedCursor& cursor) {
        return _fiberStoreView && cursor.storeUuid == _fiberStoreView->storeUuid &&
            cursor.generation == _fiberStoreView->generation && cursor.sequence == _fiberStoreView->sequence;
    };
    for (auto& [uuid, dependency] : _storedFiberDependencies)
        if (dependency.validatedAt && atView(*dependency.validatedAt)) dependency.validatedAt = position;
    if (_storedFiberCachePosition && atView(*_storedFiberCachePosition)) _storedFiberCachePosition = position;
    _fiberStoreView = position;
}

void LineAnnotationController::applyFiberStoreEvent(const vc::objects::StoreSessionEvent& event)
{
    const bool tracked = _fiberStoreView && _fiberStoreViewAttachment == event.attachment;
    if (!tracked) {
        invalidateStoredFiberCaches(event);
        return;
    }
    if (event.revalidate || event.changes.empty() ||
        (event.feedPosition && (event.feedPosition->storeUuid != _fiberStoreView->storeUuid ||
                                event.feedPosition->generation != _fiberStoreView->generation))) {
        // Another history: nothing cached is known current.
        _fiberStoreView.reset();
        _fiberStoreViewAttachment.reset();
        vc::objects::StoreSessionEvent all = event;
        all.changes.clear();
        invalidateStoredFiberCaches(all);
        return;
    }
    // Commits up to the view are already in the cache (earlier events, or
    // this controller's own commit).
    vc::objects::StoreSessionEvent later = event;
    std::erase_if(later.changes, [&](const auto& change) { return change.seq <= _fiberStoreView->sequence; });
    if (!later.changes.empty()) {
        invalidateStoredFiberCaches(later);
        // A decode carries the position its graph was loaded at, which a save
        // expects the store to still be at: none is current past a commit
        // this controller did not make (as a read at a moved position finds).
        _storedFiberDecodeCache.clear();
        _storedFiberDependencies.clear();
    }
    if (event.feedPosition && event.feedPosition->sequence > _fiberStoreView->sequence)
        advanceFiberStoreView(*event.feedPosition);
}

void LineAnnotationController::applyOwnFiberCommit(const vc::objects::AttachmentIdentity& attachment,
                                                   const vc::objects::TransactionReceipt& receipt)
{
    if (!_fiberStoreView || _fiberStoreViewAttachment != attachment) return;
    // Every cached decode carries the store position its graph was loaded at
    // (graphCommit), which a save expects the store to still be at: none
    // survives a commit. What this one changed is decoded again by its
    // publication (or on the next read).
    _storedFiberDecodeCache.clear();
    _storedFiberDependencies.clear();
    _sideStripStoredSnapshotCache.clear();
    if (receipt.commitSequence && receipt.storeUuid == _fiberStoreView->storeUuid &&
        receipt.generation == _fiberStoreView->generation && *receipt.commitSequence == _fiberStoreView->sequence + 1)
        advanceFiberStoreView({receipt.storeUuid, receipt.generation, *receipt.commitSequence, 0});
}

void LineAnnotationController::invalidateStoredFiberCaches(const vc::objects::StoreSessionEvent& event)
{
    if (event.changes.empty() || event.touches({vc::objects::kAttachmentEdgeKind,
                                               "volume_transform", "volume_transform_choice"})) {
        _storedFiberDecodeCache.clear();
        _storedFiberDependencies.clear();
        _sideStripStoredSnapshotCache.clear();
        return;
    }
    std::set<std::string> changed;
    std::vector<std::string> branches;
    for (const auto& change : event.changes) {
        changed.insert(change.recordUuid);
        if (change.kind == "fiber_branch") branches.push_back(change.recordUuid);
    }
    dropStoredFiberDecodes(event.attachment, changed, branches);
}

void LineAnnotationController::dropStoredFiberDecodes(const vc::objects::AttachmentIdentity& attachment,
                                                      const std::set<std::string>& changed,
                                                      const std::vector<std::string>& changedBranches)
{
    // A changed record that is a cached fiber is affected itself (a record of
    // another kind is not in the cache, so erasing it is a no-op).
    std::set<std::string> affected = changed;
    // Cached dependencies retain the OLD endpoints of deleted/retargeted
    // relationships. The current edge supplies NEW endpoints, even if neither
    // endpoint was in the decoded cache when it was created.
    for (const auto& [uuid, dependency] : _storedFiberDependencies) {
        if (std::any_of(dependency.peers.begin(), dependency.peers.end(),
                        [&](const auto& peer) { return changed.contains(peer.first); }) ||
            std::any_of(dependency.relationships.begin(), dependency.relationships.end(),
                        [&](const auto& edge) { return changed.contains(edge); }))
            affected.insert(uuid);
    }
    vc::objects::EdgeSelection branches;
    branches.uuids.emplace();
    branches.includeRetired = true;
    *branches.uuids = changedBranches;
    if (!branches.uuids->empty())
        _state->objectStoreSession()->readStore(attachment, [&](const vc::objects::StoreReader& reader, const auto&) {
            for (const auto& edge : reader.selectEdges(branches)) {
                affected.insert(edge.aUuid);
                affected.insert(edge.bUuid);
            }
        });
    for (const auto& uuid : affected) {
        _storedFiberDecodeCache.erase(uuid);
        _storedFiberDependencies.erase(uuid);
        if (const auto id = _fiberIdsByUuid.find(attachment.storeUuid + "/" + uuid); id != _fiberIdsByUuid.end())
            _sideStripStoredSnapshotCache.erase(id->second);
    }
}

std::vector<LineAnnotationController::StoredFiber> LineAnnotationController::readStoredFibersCached(
    const std::vector<std::string>& uuids, bool lines) const
{
    std::vector<StoredFiber> result;
    for (const auto& fiber : storedFibersShared(uuids, lines)) result.push_back(*fiber);
    return result;
}

namespace {
// Counts the GUI thread's event-processing passes: Qt's dispatcher emits
// awake() or aboutToBlock() on every processEvents call (a nested event loop:
// modal dialogs, QEventLoop::exec, processEvents). A handler running inside
// one event sees the count change only if events were processed meanwhile;
// synchronous sendEvent calls do not count.
class GuiDispatchCounter final : public QObject {
public:
    static uint64_t current()
    {
        static GuiDispatchCounter* counter = [] {
            auto* created = new GuiDispatchCounter;
            if (auto* app = QCoreApplication::instance())
                if (auto* dispatcher = QAbstractEventDispatcher::instance(app->thread())) {
                    QObject::connect(dispatcher, &QAbstractEventDispatcher::awake, created, [created] { created->bump(); },
                                     Qt::DirectConnection);
                    QObject::connect(dispatcher, &QAbstractEventDispatcher::aboutToBlock, created,
                                     [created] { created->bump(); }, Qt::DirectConnection);
                }
            return created;
        }();
        return counter->_serial.load(std::memory_order_relaxed);
    }
private:
    void bump() { _serial.fetch_add(1, std::memory_order_relaxed); }
    std::atomic<uint64_t> _serial{0};
};

bool sameStoreStatusPosition(const vc::objects::StoreStatus& a, const vc::objects::StoreStatus& b)
{
    return a.storeUuid == b.storeUuid && a.generation == b.generation && a.commitSequence == b.commitSequence;
}
}

LineAnnotationController::HostedStatusScope::HostedStatusScope(const LineAnnotationController& controller)
    : _controller(controller)
{
    if (++_controller._hostedStatusScopeDepth > 1) {
        _controller._hostedStatusMemo.reset();
        _controller._hostedStatusCandidate.reset();
    } else {
        _controller._hostedStatusScopeDispatch = GuiDispatchCounter::current();
    }
}

LineAnnotationController::HostedStatusScope::~HostedStatusScope()
{
    --_controller._hostedStatusScopeDepth;
    _controller._hostedStatusMemo.reset();
    _controller._hostedStatusCandidate.reset();
}

bool LineAnnotationController::hostedStatusMemoEligible() const
{
    if (QThread::currentThread() != thread() || _hostedStatusScopeDepth != 1) return false;
    if (GuiDispatchCounter::current() != _hostedStatusScopeDispatch) {
        // A nested event loop ran inside this scope: its callbacks and every
        // later read of the scope validate with a status of their own.
        _hostedStatusMemo.reset();
        _hostedStatusCandidate.reset();
        return false;
    }
    return true;
}

void LineAnnotationController::noteObservedStoreStatus(const vc::objects::AttachmentIdentity& attachment,
                                                      const vc::objects::StoreStatus& status) const
{
    if (QThread::currentThread() != thread()) return;
    if (_hostedStatusMemo && _hostedStatusMemo->attachment == attachment &&
        !sameStoreStatusPosition(_hostedStatusMemo->status, status))
        _hostedStatusMemo.reset();
    if (_hostedStatusCandidate && !sameStoreStatusPosition(*_hostedStatusCandidate, status))
        _hostedStatusCandidate.reset();
}

std::vector<LineAnnotationController::StoredFiberPtr> LineAnnotationController::storedFibersShared(
    const std::optional<std::vector<std::string>>& requested, bool lines) const
{
    FiberReadContext context;
    context.connection = _state ? _state->objectStoreSession() : nullptr;
    context.attachment = _state ? _state->storeFor("fiber") : std::nullopt;
    context.hasVolume = _state && bool(_state->currentVolume());
    context.target = _state ? _state->annotationVolume().value_or(vc::project::AnnotationVolume{}) : vc::project::AnnotationVolume{};
    context.idForUuid = [this](const std::string& uuid) { return fiberIdForUuid(uuid); };
    if (context.target == _storedFiberDecodeVolume && context.hasVolume == _storedFiberDecodeHasVolume) {
        context.cache = _storedFiberDecodeCache;
        context.dependencies = _storedFiberDependencies;
        context.position = _storedFiberCachePosition;
    }
    context.testStage = _fiberReadTestStage;
    std::optional<vc::objects::HostedWriteState> writesBefore;
    std::optional<HostedStatusMemo> established;
    if (context.attachment && context.connection && QThread::currentThread() == thread())
        context.viewPosition = fiberStoreView(*context.attachment);
    if (context.viewPosition) {
        context.fastStatus = [&context](const vc::objects::StoreReader&) {
            context.statusFromMemo = true;
            vc::objects::StoreStatus status;
            status.storeUuid = context.viewPosition->storeUuid;
            status.generation = context.viewPosition->generation;
            status.commitSequence = context.viewPosition->sequence;
            return status;
        };
    } else if (context.attachment && context.connection && QThread::currentThread() == thread()) {
        const auto attachment = *context.attachment;
        context.observedStatus = [this, attachment](const vc::objects::StoreStatus& status) {
            noteObservedStoreStatus(attachment, status);
        };
        if (hostedStatusMemoEligible()) writesBefore = context.connection->hostedWriteState(attachment);
        if (writesBefore) {
            // Read outside the store callback (which must not reenter the
            // session); the memo is kept only if no write of ours was in
            // flight and none started or ended across this call.
            const auto writes = *writesBefore;
            context.fastStatus = [this, attachment, writes, &established, &context](const vc::objects::StoreReader& reader) {
                context.statusFromMemo = false;
                if (_hostedStatusMemo && _hostedStatusMemo->attachment == attachment && _hostedStatusMemo->writes == writes) {
                    context.statusFromMemo = true;
                    return _hostedStatusMemo->status;
                }
                ++_storedFiberStatusReads;
                auto status = reader.status();
                established = HostedStatusMemo{attachment, writes, status};
                _hostedStatusCandidate = status;
                return status;
            };
        }
    }
    auto result = storedFibersInContext(context, requested, lines);
    // Installed only if nothing this call observed contradicted it (a decode
    // that saw a newer position drops the candidate) and no write of ours
    // started or ended across it.
    if (established && _hostedStatusCandidate && writesBefore && writesBefore->active == 0 &&
        hostedStatusMemoEligible() &&
        context.connection->hostedWriteState(*context.attachment) == *writesBefore)
        _hostedStatusMemo = std::move(established);
    _hostedStatusCandidate.reset();
    _storedFiberFastValidations += context.fastValidations;
    _storedFiberSlowValidations += context.slowValidations;
    _storedFiberDecodeCache = std::move(context.cache);
    _storedFiberDependencies = std::move(context.dependencies);
    _storedFiberCachePosition = context.position;
    _storedFiberDecodeVolume = context.target;
    _storedFiberDecodeHasVolume = context.hasVolume;
    if (context.snapshotsInvalidated) _sideStripStoredSnapshotCache.clear();
    return result;
}

std::vector<LineAnnotationController::StoredFiberPtr> LineAnnotationController::storedFibersInContext(
    FiberReadContext& context, const std::optional<std::vector<std::string>>& requested, bool lines)
{
    if (context.cancelled && context.cancelled()) throw std::runtime_error("Annotation query invalidated");
    const auto& connection = context.connection;
    const auto& attachment = context.attachment;
    if (!attachment || (requested && requested->empty())) return {};
    // Every live fiber, in UUID order like readStoredFibers(nullopt).
    std::vector<std::string> uuids;
    if (requested) uuids = *requested;
    else {
        connection->readStore(*attachment, [&](const vc::objects::StoreReader& reader, const auto&) {
            vc::objects::ObjectSelection all;
            all.kind = "fiber";
            for (auto& record : reader.selectObjects(all, std::vector<std::string>{})) uuids.push_back(std::move(record.uuid));
        });
        std::sort(uuids.begin(), uuids.end());
        if (uuids.empty()) return {};
    }
    // Same filter and order as readStoredFibers: requested order, first
    // occurrence, live fibers only.
    std::vector<std::pair<std::string, vc::objects::ObjectVersion>> live;
    std::vector<std::string> missing;
    // The fibers' generations, and those of the peers their cached decodes
    // depend on, from one listing.
    vc::objects::ObjectSelection selection;
    selection.includeRetired = true;
    for (const auto& uuid : uuids) {
        selection.uuids.push_back(vc::objects::util::canonicalUuid(uuid));
        if (const auto dependency = context.dependencies.find(selection.uuids.back());
            dependency != context.dependencies.end())
            for (const auto& [peer, head] : dependency->second.peers) selection.uuids.push_back(peer);
    }
    const auto sameCursor = [](const vc::objects::FeedCursor& a, const vc::objects::FeedCursor& b) {
        return a.storeUuid == b.storeUuid && a.generation == b.generation && a.sequence == b.sequence;
    };
    connection->readStore(*attachment, [&](const vc::objects::StoreReader& reader, const auto&) {
        // A save can read before queued events are delivered. Registrations
        // affect coordinates without changing the fiber's own generation.
        // On the GUI thread of a hosted store: the store as first seen by
        // this dispatch (the dispatch then reads as if it ran at that moment;
        // a confirmation stamped with that older position is conservative).
        const auto status = context.fastStatus ? context.fastStatus(reader) : reader.status();
        const vc::objects::FeedCursor position{status.storeUuid, status.generation, status.commitSequence};
        // Nothing was published since every requested entry (and the peers it
        // depends on) was last confirmed, and since transform/attachment
        // changes were last checked for this cache: the slow path below would
        // find the same heads, so answer from the cache without listing them.
        if (context.position && sameCursor(*context.position, position)) {
            std::vector<std::pair<std::string, vc::objects::ObjectVersion>> hits;
            std::set<std::string> seenHits;
            bool exact = true;
            for (const auto& uuid : uuids) {
                const auto canonical = vc::objects::util::canonicalUuid(uuid);
                if (seenHits.contains(canonical)) continue;
                const auto cached = context.cache.find(canonical);
                const auto dependency = context.dependencies.find(canonical);
                if (cached == context.cache.end() || !cached->second->storePin || (lines && !cached->second->linePointsLoaded) ||
                    dependency == context.dependencies.end() || !dependency->second.validatedAt ||
                    !sameCursor(*dependency->second.validatedAt, position)) {
                    exact = false;
                    break;
                }
                seenHits.insert(canonical);
                hits.emplace_back(canonical, cached->second->storePin->reference());
            }
            if (exact) {
                ++context.fastValidations;
                for (const auto& [uuid, generation] : hits) context.touched.insert(uuid);
                live = std::move(hits);
                return;
            }
        }
        ++context.slowValidations;
        if (context.testStage) context.testStage("validate-status");
        if (context.position && !context.cache.empty() &&
            (context.position->generation != position.generation ||
             context.position->sequence != position.sequence)) {
            context.cache.clear();
            context.dependencies.clear();
            context.snapshotsInvalidated = true;
        }
        context.position = position;
        std::map<std::string, vc::objects::ObjectRecord> records;
        for (auto& record : reader.selectObjects(selection, std::vector<std::string>{"version", "retired"}))
            records.emplace(record.uuid, std::move(record));
        // The published head the listing found; relationship-only changes
        // revise the numbered version without a new record generation.
        const auto headOf = [&](const std::string& uuid) -> std::optional<StoredFiberHeadState> {
            const auto found = records.find(uuid);
            return found == records.end() ? std::nullopt : std::optional(storedFiberHeadState(found->second));
        };
        std::set<std::string> seen;
        for (const auto& uuid : uuids)
            if (const auto object = records.find(vc::objects::util::canonicalUuid(uuid)); object != records.end()) {
                if (object->second.kind == "fiber" && !object->second.retired && seen.insert(object->first).second)
                    live.emplace_back(object->first, object->second.reference());
            }
        for (const auto& [uuid, generation] : live) {
            const auto cached = context.cache.find(uuid);
            const auto dependency = context.dependencies.find(uuid);
            const auto head = headOf(uuid);
            const auto& pin = cached == context.cache.end() ? std::nullopt : cached->second->storePin;
            if (cached == context.cache.end() || !head || !pin ||
                pin->reference() != *head ||
                (lines && !cached->second->linePointsLoaded) || dependency == context.dependencies.end() ||
                std::any_of(dependency->second.peers.begin(), dependency->second.peers.end(),
                    [&](const auto& peer) { return headOf(peer.first) != peer.second; }))
                missing.push_back(uuid);
            else {
                dependency->second.validatedAt = position;  // confirmed current at this position
                context.touched.insert(uuid);
            }
        }
    });
    std::set<std::string> stale(missing.begin(), missing.end());
    std::vector<StoredFiberPtr> uncached;
    if (!missing.empty()) {
        // Decoding maps coordinates through the attachment's transforms; on a
        // hosted attachment bring its transform cache up to the store first
        // (its poll may not have run since another client's registration).
        context.transformsCheckedAt.reset();
        if (context.hasVolume && connection->hosted(*attachment)) {
            context.transformsCheckedAt = vc::objects::FeedCursor{};
            // The last check already saw the store at the position this read
            // just validated at (a status read now, not a remembered one):
            // its transform cache is current for it.
            const auto checked = context.viewPosition ? std::nullopt : connection->freshness(*attachment);
            if (context.viewPosition) {
                // The attachment's checks (which keep its transform cache
                // current) are where the view comes from; commits of this
                // controller that moved it further change no registration.
                context.transformsCheckedAt = *context.viewPosition;
            } else if (!context.statusFromMemo && checked && checked->error.empty() && checked->status && context.position &&
                checked->status->storeUuid == context.position->storeUuid &&
                checked->status->generation == context.position->generation &&
                checked->status->commitSequence == context.position->sequence) {
                context.transformsCheckedAt = *context.position;
            } else try {
                if (context.testStage) context.testStage("transforms-refresh");
                connection->refresh(*attachment);
                if (const auto fresh = connection->freshness(*attachment); fresh && fresh->error.empty() && fresh->status)
                    context.transformsCheckedAt = vc::objects::FeedCursor{
                        fresh->status->storeUuid, fresh->status->generation, fresh->status->commitSequence, 0};
            } catch (const std::exception&) {
                // Unknown freshness: decoded below, but not cached.
            }
        }
        const bool cacheable = !context.transformsCheckedAt || !context.transformsCheckedAt->storeUuid.empty();
        FiberDependencies dependencies;
        for (auto& fiber : readStoredFibersInContext(context, missing, lines, &dependencies)) {
            auto uuid = fiber.uuid;
            stale.erase(uuid);
            if (!cacheable || !dependencies.at(uuid).validatedAt) {
                uncached.push_back(std::make_shared<const StoredFiber>(std::move(fiber)));
                continue;
            }
            context.touched.insert(uuid);
            context.dependencies.insert_or_assign(uuid, std::move(dependencies.at(uuid)));
            context.cache.insert_or_assign(std::move(uuid), std::make_shared<const StoredFiber>(std::move(fiber)));
        }
    }
    // A fiber that vanished between the validation and its refresh is not
    // returned from its outdated cache entry, and that entry is dropped.
    for (const auto& uuid : stale) {
        context.cache.erase(uuid);
        context.dependencies.erase(uuid);
    }
    for (const auto& fiber : uncached) {
        // Not cached: drop any older entry so a later read decodes again.
        context.cache.erase(fiber->uuid);
        context.dependencies.erase(fiber->uuid);
    }
    std::vector<StoredFiberPtr> result;
    result.reserve(live.size());
    for (const auto& [uuid, generation] : live) {
        const auto direct = std::find_if(uncached.begin(), uncached.end(), [&](const auto& fiber) { return fiber->uuid == uuid; });
        if (direct != uncached.end()) result.push_back(*direct);
        else if (const auto cached = context.cache.find(uuid); cached != context.cache.end())
            result.push_back(cached->second);
    }
    return result;
}

std::optional<LineAnnotationController::StoredFiber> LineAnnotationController::readStoredFiber(
    uint64_t id, bool lines) const
{
    const auto uuid = fiberUuidForId(id);
    if (uuid.empty()) return std::nullopt;
    auto fibers = readStoredFibersCached(std::vector<std::string>{uuid}, lines);
    if (fibers.empty()) return std::nullopt;
    return std::move(fibers.front());
}

void LineAnnotationController::resetStoreDerivedState()
{
    ++_attachmentSequence;
    _linkCandidate.reset();
    _controlSpanCache.clear();
    _sideStripStoredSnapshotCache.clear(); _sideStripSessionSnapshotCache.clear();
    _storedFiberDecodeCache.clear();
    _storedFiberDependencies.clear();
    _fiberLineDigests.clear();
    _storedFiberCachePosition.reset();
    _fiberStoreView.reset(); _fiberStoreViewAttachment.reset();
    _knownFiberTagsAtView.reset(); _componentSizesAtView.reset(); _componentSizesMemo.clear(); _installedPublicationSequences.clear();
    _fiberAlignmentMetrics.clear(); _pendingFiberAlignmentMetrics.clear();
    _pendingFiberAlignmentMetricTokens.clear(); ++_nextFiberAlignmentMetricToken;
    ++_fiberDataGeneration; ++_fiberMetricsGeneration; _fiberMetricsPending = false;
    _fiberIdsByUuid.clear(); _fiberUuidsById.clear();
    _fiberSaveFailureCountAtAttachment = _fiberSaveFailureCount;
    emit fibersChanged();
}

void LineAnnotationController::commitFiberStoreAction(std::vector<FiberSaveSnapshot>& snapshots,
                                                       const std::vector<StoredFiber>& retired)
{
    // A commit on top of one that is stored but not installed would be made
    // from the sessions' versions before it.
    if (!joinPublication()) throw std::runtime_error("The object store has not confirmed the previous save yet");
    const int exceptions = std::uncaught_exceptions();
    const auto refreshOnFailure = qScopeGuard([this, exceptions] {
        if (std::uncaught_exceptions() > exceptions) {
            // The request may have committed without its result being
            // installed: nothing cached is trusted until it is read again.
            _storedFiberDecodeCache.clear();
            _storedFiberDependencies.clear();
            _fiberStoreView.reset();
            _fiberStoreViewAttachment.reset();
            QTimer::singleShot(0, this, [this] { refreshChangedStoreFibers(); });
        }
    });
    // prepare (GUI) -> execute (store reads, submission; touches no controller
    // state) -> install (GUI): one synchronous publication.
    auto job = prepareFiberCommit(snapshots, retired);
    const auto result = executeFiberCommit(job, *_state->objectStoreSession());
    installFiberCommit(job, result);
    snapshots = std::move(job.edits);
}

LineAnnotationController::FiberCommitJob LineAnnotationController::prepareFiberCommit(
    const std::vector<FiberSaveSnapshot>& snapshots, const std::vector<StoredFiber>& retired) const
{
    using namespace vc::objects;
    const auto connection = _state ? _state->objectStoreSession() : nullptr;
    const auto attachment = _state ? _state->storeFor("fiber") : std::nullopt;
    if (!attachment) throw std::runtime_error("Open a project (or choose a fiber store) before editing fibers");
    FiberCommitJob job;
    job.attachment = *attachment;
    job.retired = retired;
    // Working copies receive allocated IDs only after the database commits.
    auto& edits = job.edits;
    edits = snapshots;
    vc3d::line_annotation::canonicalizeFiberSaveSnapshots(edits);
    vc3d::line_annotation::validateFiberSaveSnapshots(edits);
    auto& request = job.request;
    // The store's identity and history generation from the view when there
    // is one (no status read): a request for a history the store has left
    // is refused by it.
    if (const auto view = QThread::currentThread() == thread() ? fiberStoreView(*attachment) : std::nullopt)
        request = connection->newRequest(*attachment, view->storeUuid, view->generation);
    else
        request = connection->newRequest(*attachment);
    RecordSelection expected;
    auto expect = [&](const StoredFiber& fiber, bool loadedGraph = true) {
        if (fiber.storePin && fiber.storePin->attachment != *attachment)
            throw std::runtime_error("The fiber belongs to a previous object store attachment");
        // The request expects each fiber at its pinned version.
        RecordExpectation version;
        if (fiber.storePin && fiber.storePin->stored()) {
            if (fiber.storePin->writeGeneration != request.generation)
                throw std::runtime_error("The fiber's pinned version is not in its object store's current history; reopen it");
            version = fiber.storePin->reference();
            if (loadedGraph) {
                if (!fiber.graphCommit) throw std::runtime_error("The fiber has no loaded graph baseline; reopen it");
                if (request.expectedCommitSequence && request.expectedCommitSequence != fiber.graphCommit)
                    throw std::runtime_error("The edited fibers have different graph baselines; reopen them together");
                request.expectedCommitSequence = fiber.graphCommit;
            }
        }
        const auto [it, inserted] = expected.emplace(fiber.uuid, version);
        if (!inserted && it->second != version) throw std::runtime_error("Conflicting fiber version expectations");
    };
    // Branch endpoints outside the edit are read from the store's current heads.
    std::vector<std::string> targetUuids;
    for (const auto& edit : edits)
        for (const auto& branch : edit.fiber.branches)
            if (std::none_of(edits.begin(), edits.end(), [&](const auto& other) { return other.fiber.id == branch.branchFiberId; }))
                targetUuids.push_back(fiberUuidForId(branch.branchFiberId));
    job.targets = readStoredFibersCached(targetUuids);
    const auto findFiber = [&job](uint64_t id) -> const StoredFiber& { return job.fiberFor(id); };
    for (const auto& edit : edits) {
        if (edit.fiber.readOnly) throw std::runtime_error(edit.fiber.editorError.empty() ? "Object store is attached read-only" : edit.fiber.editorError);
        expect(edit.fiber);
        // Current branch targets contribute object expectations, not a new
        // baseline for the editor's loaded relationship membership.
        for (const auto& branch : edit.fiber.branches) expect(findFiber(branch.branchFiberId), false);
    }
    for (const auto& fiber : retired) expect(fiber);
    request.expectedObjects = expected;
    for (const auto& pane : _panes)
        if (pane.session && pane.session->storePin && pane.session->storePin->stored())
            job.openSessions.emplace_back(pane.session->fiberUuid, pane.session->storePin->reference());
    // Whether every edit leaves its fiber's tags as the cached decode of the
    // stored fiber has them (unknown counts as changed).
    job.fiberTagsUnchanged = std::all_of(edits.begin(), edits.end(), [&](const auto& edit) {
        const auto cached = _storedFiberDecodeCache.find(edit.fiber.uuid);
        if (cached == _storedFiberDecodeCache.end() || !edit.fiber.storePin || !cached->second->storePin ||
            cached->second->storePin->reference() != edit.fiber.storePin->reference())
            return false;
        auto before = cached->second->tags, after = edit.fiber.tags;
        std::sort(before.begin(), before.end()); std::sort(after.begin(), after.end());
        return before == after;
    });
    return job;
}

void LineAnnotationController::buildFiberCommitOperations(FiberCommitJob& job, const vc::objects::StoreReader& reader)
{
    using namespace vc::objects;
    using Json = nlohmann::json;
    auto& edits = job.edits;
    const auto& retired = job.retired;
    auto& request = job.request;
    auto& operations = request.operations;
    // The expectations as prepared (endpoints are added at the end).
    const RecordSelection expected = request.expectedObjects;
    const auto findFiber = [&job](uint64_t id) -> const StoredFiber& {
        try { return job.fiberFor(id); } catch (const std::runtime_error& missing) { throw FiberCommitRefused(missing.what()); }
    };
    // A fiber read in an open volume, back in its stored frame: positions
    // through the store's view (unchanged points keep their exact values),
    // vectors and width through the inverse; classification in that frame.
    // A new object derived from one (split halves, a merge) has no stored
    // view yet; its positions go through the inverse of the frame it carries.
    std::vector<TransactionOperation> mappingChecks;
    std::map<std::string, StoredFiber> storedFrames;
    // Each edited fiber's revision at the version the request expects, in
    // one batched read of immutable (cached) versions instead of a current
    // head read each: the request only commits if that version is still
    // current, so building from it is building from the current head.
    std::map<std::string, ObjectRevision> pinned;
    {
        std::vector<ObjectVersion> references;
        for (const auto& edit : edits)
            if (edit.fiber.storePin && edit.fiber.storePin->stored() && !pinned.contains(edit.fiber.uuid))
                references.push_back(edit.fiber.storePin->reference());
        const auto revisions = references.empty() ? std::vector<std::optional<ObjectRevision>>{}
                                                  : reader.objectsAtVersions(references);
        for (size_t i = 0; i < references.size(); ++i)
            if (revisions[i] && revisions[i]->objectUuid == references[i].objectUuid && !revisions[i]->deleted)
                pinned.emplace(references[i].objectUuid, *revisions[i]);
    }
    const auto headOf = [&](const std::string& uuid) -> std::optional<ObjectRevision> {
        if (const auto found = pinned.find(uuid); found != pinned.end()) return found->second;
        return reader.currentObject(uuid);
    };
    auto inStoredFrame = [&](const StoredFiber& fiber) -> const StoredFiber& {
        if (const auto found = storedFrames.find(fiber.uuid); found != storedFrames.end()) return found->second;
        auto stored = fiber;
        if (fiber.frame) {
            vc::geometry::Fiber edited;
            for (const auto& cp : fiber.controlPoints) {
                edited.controlPoints.push_back({cp[0], cp[1], cp[2]});
                edited.controlPointIds.push_back(cp.storeId);
            }
            for (const auto& point : fiber.linePoints) edited.linePoints.push_back({point[0], point[1], point[2]});
            const auto inverse = fiber.frame->storedToVolume.inverse();
            auto canonical = edited;
            if (const auto head = headOf(fiber.uuid)) {
                const auto shown = GeometrySnapshot(reader).viewTransformedAt(*head, fiber.frame->volume.volume,
                                                                              fiber.frame->volume.scale);
                if (shown.mapping() != fiber.frame->storedToVolume)
                    throw FiberCommitRefused("The fiber's volume registration changed; reopen it");
                canonical = shown.canonicalFiber(edited);
                mappingChecks.push_back(shown.checkMappingOperation());
            } else {
                for (auto& point : canonical.controlPoints) point = inverse.apply(point);
                for (auto& point : canonical.linePoints) point = inverse.apply(point);
            }
            for (size_t i = 0; i < stored.controlPoints.size(); ++i) {
                auto& cp = stored.controlPoints[i];
                cp[0] = canonical.controlPoints[i][0]; cp[1] = canonical.controlPoints[i][1]; cp[2] = canonical.controlPoints[i][2];
                if (cp.direction) cp.direction = mapDirection(inverse, *cp.direction);
                if (cp.displayNormal) cp.displayNormal = mapNormal(inverse, *cp.displayNormal);
            }
            for (size_t i = 0; i < stored.linePoints.size(); ++i)
                stored.linePoints[i] = {canonical.linePoints[i][0], canonical.linePoints[i][1], canonical.linePoints[i][2]};
            stored.width = fiber.width * inverse.lengthScale();
            stored.hvClassification = vc::fiber_tracer::classifyFiberHv(
                vc3d::line_annotation::storedControlPointPositions(stored.controlPoints));
            // The object keeps the frame it was created in.
            stored.frame.reset();
        }
        return storedFrames.emplace(fiber.uuid, std::move(stored)).first->second;
    };
    // Relationships of the fibers this request touches (retired ones
    // included), and every relationship a branch names: the state the
    // branch updates below start from.
    // Which of them exist (retired included, deleted not: currentObject's
    // membership), from one listing instead of one head read each.
    std::vector<std::string> present;
    if (!expected.empty()) {
        ObjectSelection existing;
        existing.includeRetired = true;
        for (const auto& [uuid, version] : expected) existing.uuids.push_back(uuid);
        std::set<std::string> found;
        for (const auto& record : reader.selectObjects(existing, std::vector<std::string>{"version"}))
            found.insert(record.uuid);
        for (const auto& [uuid, version] : expected)
            if (found.contains(uuid)) present.push_back(uuid);
    }
    std::map<std::string, EdgeRecord> incident, known;
    if (!present.empty()) {
        EdgeSelection selection;
        selection.endpointUuids = present;
        selection.includeRetired = true;
        for (auto& edge : reader.selectEdges(selection)) incident.emplace(edge.uuid, std::move(edge));
    }
    known = incident;
    {
        EdgeSelection selection;
        selection.uuids.emplace();
        for (const auto& edit : edits)
            for (const auto& branch : edit.fiber.branches)
                if (!branch.edgeUuid.empty()) selection.uuids->push_back(vc::objects::util::canonicalUuid(branch.edgeUuid));
        selection.includeRetired = true;
        if (!selection.uuids->empty())
            for (auto& edge : reader.selectEdges(selection)) known.emplace(edge.uuid, std::move(edge));
    }
    // The lifecycle-active ones: a branch may reuse only these.
    std::set<std::string> live;
    if (!present.empty()) {
        EdgeSelection selection;
        selection.endpointUuids = present;
        for (const auto& edge : reader.selectEdges(selection, std::vector<std::string>{})) live.insert(edge.uuid);
    }
    for (auto& snapshot : edits) {
        auto& fiber = snapshot.fiber;
        const auto head = headOf(fiber.uuid);
        auto record = head ? head->record : ObjectRecord{};
        record.uuid = fiber.uuid; record.kind = "fiber";
        record.name = fs::path(fiber.fileName).stem().string(); record.tags = fiber.tags;
        record.formatVersion = vc3d::line_annotation::kFiberFormatVersion;
        auto meta = Json::parse(record.meta.empty() ? std::string("{}") : record.meta);
        if (!head && snapshot.fiber.coordinateIdentity.contains("coordinates"))
            meta["coordinates"] = snapshot.fiber.coordinateIdentity.at("coordinates");
        fiber.coordinateIdentity = Json::object();
        if (meta.contains("coordinates")) fiber.coordinateIdentity["coordinates"] = meta.at("coordinates");
        auto source = meta.value("source", Json::object());
        const auto& stored = inStoredFrame(fiber);
        auto incoming = fiberSourceMetadata(stored);
        source.update(incoming, true);
        vc::geometry::Fiber geometry;
        // IDs are allocated on the working copy; positions are the stored frame's.
        for (const auto& cp : fiber.controlPoints) geometry.controlPointIds.push_back(cp.storeId);
        geometry.controlPointIds = reader.assignGeometryPointIds(fiber.uuid, "control_points", std::move(geometry.controlPointIds));
        for (size_t i = 0; i < fiber.controlPoints.size(); ++i) fiber.controlPoints[i].storeId = geometry.controlPointIds[i];
        for (const auto& cp : stored.controlPoints) geometry.controlPoints.push_back({cp[0], cp[1], cp[2]});
        for (const auto& point : stored.linePoints) geometry.linePoints.push_back({point[0], point[1], point[2]});
        source.erase("next_control_point_id"); // allocation belongs to the geometry store, not restorable metadata
        FiberDetail detail;
        detail.controlPointCount = geometry.controlPoints.size(); detail.linePointCount = geometry.linePoints.size();
        detail.length = geometry.length(); detail.width = stored.width; detail.widthGapFraction = fiber.widthGapFraction;
        detail.optimizationMode = vc3d::line_annotation::fiberOptimizationModeToString(fiber.optimizationMode);
        detail.manualFamily = !fiber.manualHvTag.empty();
        detail.family = detail.manualFamily ? fiber.manualHvTag : vc::fiber_tracer::fiberHvTagToString(stored.hvClassification.automaticTag);
        record.fiber = detail;
        auto dataToSave = vc::geometry::encode(geometry);
        if (!head || !head->geometryRevision) {
            meta["source"] = source; record.meta = meta.dump();
            if (head) operations.push_back(UpdateObjectOp{objectRecordJson(record)});
            else operations.push_back(CreateObjectOp{objectRecordJson(record)});
            operations.push_back(PutGeometryOp{fiber.uuid, std::move(dataToSave), {}, false});
        } else {
            operations.push_back(UpdateGeometryArraysOp{fiber.uuid, std::move(dataToSave),
                {{"control_points", source.at("control_points_attributes").dump()}}, "keep_recorded"});
            // Sequence annotations are immutable and live with geometry.
            source.erase("control_points_attributes");
            meta["source"] = source; record.meta = meta.dump();
            operations.push_back(UpdateObjectOp{objectRecordJson(record)});
        }
    }
    std::set<std::string> retiredUuids;
    for (const auto& fiber : retired) retiredUuids.insert(fiber.uuid);
    std::set<std::string> retainedBranches;
    for (auto& snapshot : edits) {
        auto& local = snapshot.fiber;
        for (auto& branch : local.branches) {
            const auto& target = findFiber(branch.branchFiberId);
            if (retiredUuids.contains(target.uuid)) throw FiberCommitRefused("Branch still references a retired fiber");
            // Anchors are in each fiber's stored frame; IDs come from the working copy.
            auto anchor = [&](const StoredFiber& fiber, int index, const cv::Vec3d& shown) {
                const auto& stored = inStoredFrame(fiber);
                const auto direction = fiber.frame
                    ? mapDirection(fiber.frame->storedToVolume.inverse(), shown) : shown;
                Anchor a;
                const auto& cp = stored.controlPoints.at(index);
                a.position = {cp[0],cp[1],cp[2]}; a.direction = {direction[0],direction[1],direction[2]};
                a.points = {{"control_point_ids", {fiber.controlPoints.at(index).storeId}}}; return a;
            };
            EdgeRecord edge; edge.uuid = branch.edgeUuid.empty() ? std::string() : vc::objects::util::canonicalUuid(branch.edgeUuid);
            edge.kind = "fiber_branch";
            edge.aUuid = local.uuid; edge.bUuid = target.uuid;
            job.involved.insert(edge.aUuid); job.involved.insert(edge.bUuid);
            edge.aAnchor = anchor(local,branch.controlPointIndex,branch.controlPointDirection);
            edge.bAnchor = anchor(target,branch.branchControlPointIndex,branch.branchControlPointDirection);
            // The automatic mark lives only while the link is pending and ordinary.
            const auto reviewMeta = [&branch](Json metadata) {
                metadata["adjacent"] = branch.adjacent;
                if (branch.autoLink && branch.pending && !branch.adjacent) metadata["auto"] = true;
                else metadata.erase("auto");
                return metadata.dump();
            };
            edge.meta = reviewMeta(Json::object());
            // Reciprocal UI references describe one shared edge.
            for (const auto& uuid : live) {
                const auto& existing = known.at(uuid);
                if (existing.aUuid != local.uuid && existing.bUuid != local.uuid) continue;
                const bool forward = existing.aUuid == edge.aUuid && existing.bUuid == edge.bUuid;
                const bool reverse = existing.bUuid == edge.aUuid && existing.aUuid == edge.bUuid;
                if (existing.kind != "fiber_branch" || (!forward && !reverse)) continue;
                if ((!edge.uuid.empty() && edge.uuid == existing.uuid) ||
                    ((forward ? existing.aAnchor.points == edge.aAnchor.points && existing.bAnchor.points == edge.bAnchor.points : existing.bAnchor.points == edge.aAnchor.points && existing.aAnchor.points == edge.bAnchor.points) &&
                     Json::parse(existing.meta).value("adjacent",false) == branch.adjacent)) {
                    edge.uuid = existing.uuid; edge.tags = existing.tags;
                    edge.meta = reviewMeta(Json::parse(existing.meta)); break;
                }
            }
            const auto old = edge.uuid.empty() ? known.end() : known.find(edge.uuid);
            if (old != known.end() && !((old->second.aUuid == edge.aUuid && old->second.bUuid == edge.bUuid) ||
                                        (old->second.bUuid == edge.aUuid && old->second.aUuid == edge.bUuid))) edge.uuid.clear();
            if (!edge.uuid.empty() && old != known.end()) {
                edge.approvalState = old->second.approvalState;
                operations.push_back(UpdateEdgeOp{edgeRecordJson(edge)});
            } else {
                if (edge.uuid.empty()) edge.uuid = vc::objects::util::newUuid();
                edge.approvalState = "pending";
                operations.push_back(AddEdgeOp{edgeRecordJson(edge)});
            }
            operations.push_back(RetainRelationshipOp{edge.uuid});
            const auto approval = branch.pending ? "pending" : "approved";
            if (edge.approvalState != approval) {
                operations.push_back(SetApprovalOp{edge.uuid, approval});
                edge.approvalState = approval;
            }
            live.insert(edge.uuid);
            known.insert_or_assign(edge.uuid, edge);
            retainedBranches.insert(edge.uuid); branch.edgeUuid = edge.uuid;
        }
    }
    std::set<std::string> edited;
    for (const auto& snapshot : edits) edited.insert(snapshot.fiber.uuid);
    for (const auto& [uuid,edge] : incident) {
        if (edge.kind != "fiber_branch") { operations.push_back(KeepRecordedRelationshipOp{uuid}); continue; }
        if ((edited.contains(edge.aUuid) || edited.contains(edge.bUuid) || retiredUuids.contains(edge.aUuid) || retiredUuids.contains(edge.bUuid)) && !retainedBranches.contains(uuid)) {
            operations.push_back(RemoveEdgeOp{uuid});
            job.involved.insert(edge.aUuid); job.involved.insert(edge.bUuid);
        }
    }
    for (const auto& fiber : retired) operations.push_back(RetireObjectOp{fiber.uuid});
    job.involved.insert(edited.begin(), edited.end());
    job.involved.insert(retiredUuids.begin(), retiredUuids.end());
    expectRelationshipEndpoints(reader, request);
    // Branch anchors can introduce further viewed fibers after the geometry
    // edits are prepared. Check every mapping before any mutation executes.
    operations.insert(operations.begin(), mappingChecks.begin(), mappingChecks.end());
}

LineAnnotationController::FiberCommitResult LineAnnotationController::executeFiberCommit(
    FiberCommitJob& job, vc::objects::ObjectStoreSession& connection, FiberCommitConfirm* confirm)
{
    using namespace vc::objects;
    connection.readStore(job.attachment, [&](const StoreReader& reader, const auto&) { buildFiberCommitOperations(job, reader); });
    FiberCommitResult result;
    // Durable: written to the session's draft directory before it is sent. A
    // hosted store that does not answer leaves it pending; it is resolved in
    // the background (SessionDrafts), and a save made meanwhile from the same
    // pins conflicts instead of overwriting it.
    result.receipt = connection.submitDurably(job.attachment, job.request);
    // The commit is in the store from here on. Failing now would leave its
    // own revision looking like someone else's, so the read is retried.
    // A background commit (confirm) keeps trying: its sessions go on being
    // edited meanwhile, and giving up would reconcile them away with what
    // was entered since. Only the controller letting go of it ends that.
    for (int attempt = 0;; ++attempt) {
        try { readSavedFiberHeads(job, connection, result, confirm && attempt > 0); break; }
        catch (const std::exception&) {
            if (!confirm) {
                if (attempt == 2) throw;
                std::this_thread::sleep_for(std::chrono::milliseconds(300 << attempt));
                continue;
            }
            if (attempt >= 2) confirm->retrying.store(true);
            for (int slept = 0, wait = std::min(300 << std::min(attempt, 3), 2000); slept < wait; slept += 25) {
                if (confirm->stop.load()) throw;
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
        }
    }
    return result;
}

void LineAnnotationController::readSavedFiberHeads(const FiberCommitJob& job, vc::objects::ObjectStoreSession& connection,
                                                   FiberCommitResult& result, bool delayed)
{
    using namespace vc::objects;
    for (int left = s_failSavedHeadReadsForTest.load(); left > 0;)
        if (s_failSavedHeadReadsForTest.compare_exchange_weak(left, left - 1))
            throw std::runtime_error("The saved fiber versions could not be read (test)");
    // The saved fibers' versions: their generations and geometry heads.
    std::vector<ObjectVersion> savedVersions;
    std::set<std::string> edited;
    for (const auto& snapshot : job.edits) {
        savedVersions.push_back(result.receipt.objectReference(snapshot.fiber.uuid).value());
        edited.insert(snapshot.fiber.uuid);
    }
    // And the other open sessions' fibers it revised (shared links revise
    // the other endpoint), in the same request.
    // (Several panes can hold one fiber at different versions.)
    std::set<std::string> revisedSessions;
    for (const auto& [uuid, held] : job.openSessions)
        if (!edited.contains(uuid) && !revisedSessions.contains(uuid))
            if (const auto reference = result.receipt.objectReference(uuid); reference && *reference != held) {
                savedVersions.push_back(*reference);
                revisedSessions.insert(uuid);
            }
    auto revisions = connection.objectsAtVersions(job.attachment, savedVersions);
    result.superseded.clear();
    // A read-back that was delayed: another client may have revised an
    // object again meanwhile (a store without history then no longer has
    // this commit's version). Such an object is left to the reconcile.
    if (delayed)
        for (size_t i = 0; i < revisions.size(); ++i) {
            const auto head = connection.currentObject(job.attachment, savedVersions[i].objectUuid);
            if (head && !head->record.retired && head->reference() == savedVersions[i]) {
                if (!revisions[i]) revisions[i] = head;
            } else {
                revisions[i].reset();
                result.superseded.insert(savedVersions[i].objectUuid);
            }
        }
    for (size_t i = 0; i < job.edits.size(); ++i)
        if (!revisions[i] && !result.superseded.contains(job.edits[i].fiber.uuid))
            throw std::runtime_error("A saved fiber version is not in its object store yet");
    result.revised.clear();
    for (size_t i = job.edits.size(); i < revisions.size(); ++i)
        if (revisions[i]) result.revised.insert_or_assign(revisions[i]->objectUuid, *revisions[i]);
    revisions.resize(job.edits.size());
    result.saved = std::move(revisions);
}

// ---------------------------------------------------------------------------
// Approval window (docs/fiber_approval_workflow.md)
//
// A read-only session of a stored fiber whose baseline normals are a scaffold
// solve's. Normal points are session control points tagged kNormalPointTag;
// they and the stretch states make up the fiber's approval layer
// (vc_object_store FiberApprovalExtension.hpp), written whole on every change
// together with the normals the views show. The fiber is never saved.
// ---------------------------------------------------------------------------
void LineAnnotationController::openFiberApproval(uint64_t fiberId, const std::string& runUuid, double lineFrom,
                                                 double lineTo, int controlFrom, int controlTo)
{
    if (!_solverLineNormals.contains(fiberId)) {
        showError(tr("The fiber was not opened for approval: no scaffold solve's normals were handed over for it. "
                     "Select a solve that covers this fiber."));
        return;
    }
    ApprovalOpen open;
    open.runUuid = runUuid;
    open.lineFrom = lineFrom;
    open.lineTo = lineTo;
    open.controlFrom = controlFrom;
    open.controlTo = controlTo;
    std::optional<int> lineIndex;
    if (lineFrom >= 0) lineIndex = int(std::lround(lineFrom));
    std::optional<int> controlIndex;
    if (!lineIndex && controlFrom >= 0) controlIndex = controlFrom;
    openFiberWithControlPoint(fiberId, controlIndex, lineIndex, std::nullopt, false, &open);
}

void LineAnnotationController::openCycleApproval(const std::string& runUuid,
                                                 const std::vector<ApprovalCycleStretch>& stretches)
{
    if (stretches.empty()) return;
    for (const auto& stretch : stretches)
        if (!_solverLineNormals.contains(stretch.fiberId)) {
            showError(tr("The cycle was not opened for approval: no scaffold solve's normals were handed over for "
                         "fiber %1. Select a solve that covers the cycle.").arg(stretch.fiberId));
            return;
        }
    flushAllPendingSessionAutoSaves();
    if (!prepareForUserFacingLineAnnotationOpen()) return;
    // The window's session: no fiber of its own, the stretches as its parts.
    auto window = std::make_shared<LineAnnotationSession>();
    window->readOnly = true;
    window->suppressFiberSave = true;
    window->approvalMode = true;
    window->approvalRun = runUuid;
    window->fiberFileName = tr("cycle of %1 stretches").arg(stretches.size()).toStdString();
    size_t offset = 0;
    for (size_t i = 0; i < stretches.size(); ++i) {
        const auto& stretch = stretches[i];
        ApprovalOpen open;
        open.runUuid = runUuid;
        open.lineFrom = stretch.lineFrom;
        open.lineTo = stretch.lineTo;
        open.cycleRelations = stretch.relations;
        std::shared_ptr<LineAnnotationSession> part;
        open.prepared = &part;
        openFiberWithControlPoint(stretch.fiberId, std::nullopt, int(std::lround(stretch.lineFrom)), std::nullopt,
                                  false, &open);
        const size_t points = part ? part->optimizedLine.points.size() : 0;
        if (points < 2 || !(stretch.lineTo > stretch.lineFrom)) {
            // The open said why. A cycle is reviewed whole or not at all.
            showError(tr("The cycle was NOT opened for approval: stretch %1 of %2 (fiber %3) could not be opened.")
                          .arg(i + 1).arg(stretches.size()).arg(stretch.fiberId));
            return;
        }
        LineAnnotationSession::CyclePart entry;
        entry.firstPoint = size_t(std::clamp(std::floor(stretch.lineFrom), 0.0, double(points - 2)));
        entry.lastPoint = size_t(std::clamp(std::ceil(stretch.lineTo), double(entry.firstPoint + 1), double(points - 1)));
        entry.offset = offset;
        offset += entry.lastPoint - entry.firstPoint + 1;
        for (size_t point = entry.firstPoint; point <= entry.lastPoint; ++point)
            window->optimizedLine.points.push_back({part->optimizedLine.points[point].position, {}, true});
        part->cycleWindow = window;
        part->suppressErrorDialogs = part->suppressErrorDialogs || _errorDialogsSuppressed;
        entry.session = std::move(part);
        window->cycleParts.push_back(std::move(entry));
    }
    // The window shows the first fiber's width and reads the normals the
    // stretches were opened with; its stretch is the whole cycle.
    const auto& opening = *window->cycleParts.front().session;
    window->fiberWidth = opening.fiberWidth;
    window->fiberWidthGapFraction = opening.fiberWidthGapFraction;
    window->dataset = opening.dataset;
    window->normalSampler = opening.normalSampler;
    window->usingFiberNormals = opening.usingFiberNormals;
    window->selectedDatasetLocation = opening.selectedDatasetLocation;
    window->selectedLasagnaManifestIdentity = opening.selectedLasagnaManifestIdentity;
    window->selectedManifestPath = opening.selectedManifestPath;
    window->workingToBaseScale = opening.workingToBaseScale;
    window->lineRevision = 1;
    window->approvalSelection = std::pair{0.0, double(offset - 1)};
    window->seedPoint = window->optimizedLine.points.front().position;
    window->focusedControlPoint = window->seedPoint;
    window->focusedLinePosition = 0.5 * double(window->cycleParts.front().lastPoint - window->cycleParts.front().firstPoint);
    setSessionOptimizationState(*window, SessionOptimizationState::Optimized);
    CChunkedVolumeViewer::CameraState camera;
    camera.scale = 1.0f;
    auto sourcePlane = std::make_shared<PlaneSurface>(toVec3f(window->seedPoint), cv::Vec3f{0.0f, 0.0f, 1.0f});
    launchSession(SourceKind::Plane, nextSurfaceName(), std::move(sourcePlane), camera, {0.0, 0.0, 1.0},
                  std::move(window));
}

bool LineAnnotationController::fiberHasApproval(const std::string& fiberUuid) const
{
    const auto connection = _state ? _state->objectStoreSession() : nullptr;
    if (!connection || fiberUuid.empty()) return false;
    bool found = false;
    try {
        for (const auto& attachment : connection->attachments()) {
            connection->readStore(attachment, [&](const vc::objects::StoreReader& reader, const auto&) {
                if (!reader.currentObject(fiberUuid)) return;
                const auto layer = vc::objects::readFiberApproval(reader, fiberUuid);
                found = found || (layer && !layer->empty());
            });
        }
    } catch (const std::exception& ex) {
        Logger()->error("Line annotation: the approval layer of fiber {} could not be read: {}", fiberUuid, ex.what());
    }
    return found;
}

bool LineAnnotationController::setFiberApprovalNormalPoint(uint64_t fiberId, double linePosition,
                                                           std::optional<cv::Vec3d> normal, bool remove)
{
    for (auto it = _panes.rbegin(); it != _panes.rend(); ++it) {
        if (!it->session || it->session->fiberId != fiberId || !it->session->approvalMode) continue;
        const auto session = it->session;
        const auto before = session->approvalGeneration;
        const std::string surface = it->surfaceName;
        if (remove) approvalDeleteNormalPoint(surface, linePosition);
        else approvalPlaceNormalPoint(surface, linePosition, normal);
        return session->approvalGeneration != before;
    }
    showError(tr("Fiber %1 is not open in an approval window.").arg(fiberId), _errorDialogsSuppressed);
    return false;
}

bool LineAnnotationController::setFiberApprovalState(uint64_t fiberId, double from, double to, int aspect, int state)
{
    for (auto it = _panes.rbegin(); it != _panes.rend(); ++it) {
        if (!it->session || it->session->fiberId != fiberId || !it->session->approvalMode) continue;
        const auto session = it->session;
        const auto before = session->approvalGeneration;
        const std::string surface = it->surfaceName;
        if (!(to > from)) {
            showError(tr("The state was NOT set: the stretch needs a start before its end."), session->suppressErrorDialogs);
            return false;
        }
        session->approvalSelection = std::pair{from, to};
        approvalSetState(surface, aspect, state);
        return session->approvalGeneration != before;
    }
    showError(tr("Fiber %1 is not open in an approval window.").arg(fiberId), _errorDialogsSuppressed);
    return false;
}

bool LineAnnotationController::loadApprovalLayer(LineAnnotationSession& session, const ApprovalOpen& open,
                                                 QString* error)
{
    namespace la = vc3d::line_annotation;
    const auto fail = [&](const QString& message) { if (error) *error = message; return false; };
    if (!session.storePin || !session.storePin->stored()) return fail(tr("the fiber is not stored"));
    const auto connection = _state->objectStoreSession();
    std::optional<vc::objects::FiberApprovalLayer> layer;
    QString problem;
    try {
        connection->readStore(session.storePin->attachment, [&](const vc::objects::StoreReader& reader, const auto&) {
            const auto revisions = reader.objectsAtVersions({session.storePin->reference()});
            if (revisions.empty() || !revisions.front() || revisions.front()->deleted) {
                problem = tr("the fiber's saved version cannot be read");
                return;
            }
            const vc::objects::GeometrySnapshot snapshot(reader);
            session.approvalLine = snapshot.fiber(*revisions.front()).load().linePoints;
            layer = vc::objects::readFiberApproval(reader, session.fiberUuid);
        });
    } catch (const std::exception& ex) {
        return fail(tr("the approval layer cannot be read: %1").arg(QString::fromUtf8(ex.what())));
    }
    if (!problem.isEmpty()) return fail(problem);
    const auto linePoints = session.optimizedLine.points.size();
    if (session.approvalLine.size() != linePoints)
        return fail(tr("the fiber has %1 stored line points, the window shows %2")
                        .arg(session.approvalLine.size()).arg(linePoints));
    session.approvalMode = true;
    session.approvalRun = open.runUuid;
    session.approvalCycleRelations = open.cycleRelations;
    session.approvalStretches.clear();
    session.approvalStretchCurrent.clear();
    session.approvalGeneration = 0;
    qsizetype staleItems = 0;
    if (layer) {
        session.approvalGeneration = layer->generation;
        const auto status = vc::objects::fiberApprovalStatus(*layer, session.approvalLine);
        session.approvalStretches = layer->stretches;
        session.approvalStretchCurrent = status.stretchCurrent;
        staleItems = status.staleStretches + status.staleNormalPoints;
        // The layer's normal points become control points of this session.
        const auto line = linePointPositions(session.optimizedLine);
        for (size_t i = 0; i < layer->normalPoints.size(); ++i) {
            if (!status.normalPointCurrent[i]) continue;
            const auto& point = layer->normalPoints[i];
            la::LineControlPoint control;
            control.linePosition = point.position;
            control.optimizedIndex = int(std::llround(point.position));
            control.volumePoint = interpolatedPointAtLinePosition(line, point.position);
            control.displayNormal = cv::Vec3d(point.normal[0], point.normal[1], point.normal[2]);
            control.displayNormalSource = "manual";
            control.tags = {la::kNormalPointTag};
            const auto at = std::upper_bound(session.controlPoints.begin(), session.controlPoints.end(), point.position,
                [](double position, const auto& other) { return position < other.linePosition; });
            const auto index = size_t(at - session.controlPoints.begin());
            std::vector<size_t> oldToNew(session.controlPoints.size());
            for (size_t k = 0; k < oldToNew.size(); ++k) oldToNew[k] = k < index ? k : k + 1;
            session.controlPoints.insert(at, control);
            remapCollapsedBranchControlPointIndices(oldToNew, session.branches);
        }
    }
    // The stretch to work on: the one asked for, else the annotated line.
    const double last = double(linePoints - 1);
    double from = 0, to = last;
    for (const auto& control : session.controlPoints) {
        if (la::isNormalPoint(control)) continue;
        from = control.linePosition;
        break;
    }
    for (auto it = session.controlPoints.rbegin(); it != session.controlPoints.rend(); ++it) {
        if (la::isNormalPoint(*it)) continue;
        to = it->linePosition;
        break;
    }
    if (open.lineFrom >= 0 && open.lineTo > open.lineFrom) {
        from = open.lineFrom;
        to = open.lineTo;
    } else if (open.controlFrom >= 0 && open.controlTo > open.controlFrom) {
        std::vector<double> stored;
        for (const auto& control : session.controlPoints)
            if (!la::isNormalPoint(control)) stored.push_back(control.linePosition);
        if (size_t(open.controlTo) >= stored.size())
            return fail(tr("control points %1 to %2 are not in the fiber (it has %3)")
                            .arg(open.controlFrom).arg(open.controlTo).arg(stored.size()));
        from = stored[size_t(open.controlFrom)];
        to = stored[size_t(open.controlTo)];
    }
    from = std::clamp(from, 0.0, last);
    to = std::clamp(to, 0.0, last);
    if (to > from) session.approvalSelection = std::pair{from, to};
    if (staleItems > 0)
        showError(tr("%1 stretch states or normal points of this fiber's approval layer are stale: the fiber was "
                     "edited where they lie. They are shown as undefined and are dropped with the next change.")
                      .arg(staleItems), session.suppressErrorDialogs);
    return true;
}

void LineAnnotationController::connectApprovalEditing(LineAnnotationDialog* dialog, const std::string& surfaceName)
{
    const QPointer<LineAnnotationDialog> window(dialog);
    connect(dialog, &LineAnnotationDialog::crossSectionDragFinished, this,
            [this, window](const std::string& name, cv::Vec3f, double position, cv::Vec3f, cv::Vec3f normal,
                           bool normalChanged) {
                if (window) window->acknowledgeEditCommit();
                approvalPlaceNormalPoint(name, position,
                                         normalChanged ? std::optional<cv::Vec3d>(toVec3d(normal)) : std::nullopt);
            });
    connect(dialog, &LineAnnotationDialog::generatedControlPointRequested, this,
            [this](const std::string& name, cv::Vec3f, double linePosition, cv::Vec3f) {
                approvalPlaceNormalPoint(name, linePosition, std::nullopt);
            });
    connect(dialog, &LineAnnotationDialog::generatedControlPointDeleteRequested, this,
            [this](const std::string& name, double linePosition, cv::Vec3f) {
                approvalDeleteNormalPoint(name, linePosition);
            });
    connect(dialog, &LineAnnotationDialog::controlDisplayAngleChanged, this,
            [this, surfaceName](size_t index, double degrees) {
                auto* pane = paneForSurface(surfaceName);
                if (!pane || !pane->session) return;
                // In a cycle's window the control is one of a stretch's fiber.
                std::shared_ptr<LineAnnotationSession> owned = pane->session;
                if (!owned->cycleParts.empty()) {
                    if (index >= owned->cycleControls.size()) return;
                    const auto [part, control] = owned->cycleControls[index];
                    owned = owned->cycleParts[part].session;
                    index = control;
                }
                auto& session = *owned;
                if (index >= session.controlPoints.size()) return;
                if (!vc3d::line_annotation::isNormalPoint(session.controlPoints[index])) {
                    showError(tr("The normal was NOT changed: control point %1 belongs to the fiber. The approval "
                                 "window changes normal points only; add one here.").arg(index + 1),
                              session.suppressErrorDialogs);
                    return;
                }
                if (index >= session.displayField.controlBaselines.size()) {
                    showError(tr("The normal was NOT changed: the views have no normals for this line."),
                              session.suppressErrorDialogs);
                    return;
                }
                const auto baseline = vc::fiber_tracer::displayUnit(session.displayField.controlBaselines[index]);
                const auto tangent = vc::fiber_tracer::displayUnit(session.displayField.controlTangents[index]);
                if (!baseline || !tangent) {
                    showError(tr("The normal was NOT changed: there is no baseline normal or tangent at this point."),
                              session.suppressErrorDialogs);
                    return;
                }
                approvalPlaceNormalPointOn(owned, session.controlPoints[index].linePosition,
                    vc::fiber_tracer::rotateDisplayNormal(*baseline, *tangent, degrees * std::acos(-1.0) / 180.0));
            });
    // Shown only: the width belongs to the fiber and is not saved from here.
    connect(dialog, &LineAnnotationDialog::fiberWidthChanged, this, [this, surfaceName](double width) {
        auto* pane = paneForSurface(surfaceName);
        if (!pane || !pane->session) return;
        pane->session->fiberWidth = width;
        if (pane->dialog) pane->dialog->setFiberWidth(width, pane->session->fiberWidthGapFraction);
    });
    connect(dialog, &LineAnnotationDialog::approvalSelectionBoundRequested, this,
            [this, surfaceName](int bound, double linePosition) {
                approvalSetSelectionBound(surfaceName, bound, linePosition);
            });
    connect(dialog, &LineAnnotationDialog::approvalStateRequested, this,
            [this, surfaceName](int aspect, int state) { approvalSetState(surfaceName, aspect, state); });
    connect(dialog, &LineAnnotationDialog::approvalCrossingStateRequested, this,
            [this, surfaceName](int index, int state) { approvalSetCrossingState(surfaceName, index, state); });
}

// The views of an approval session after a change of its normal points. A
// session without views (no window) shows its display field itself.
bool LineAnnotationController::refreshApprovalViews(LineAnnotationSession& session)
{
    // A stretch of a cycle is shown by the cycle's window.
    if (const auto window = session.cycleWindow.lock()) {
        if (materializeCycleViews(*window, {}, &session)) return true;
        session.error = window->error;
        return false;
    }
    if (!session.suppressGeneratedViews) return materializeGeneratedViews(session);
    try {
        session.displayField = displayFieldForSession(session, orientedLineNormalsForSession(session));
    } catch (const std::exception& ex) {
        session.error = ex.what();
        return false;
    }
    session.shownLineNormals = session.displayField.normals;
    session.shownLineNormalsRevision = session.lineRevision;
    return true;
}

std::optional<LineAnnotationController::CycleTarget> LineAnnotationController::cycleTargetAt(
    const LineAnnotationSession& window, double joinedPosition) const
{
    if (!std::isfinite(joinedPosition)) return std::nullopt;
    for (const auto& part : window.cycleParts) {
        const double first = double(part.offset), last = double(part.offset + part.lastPoint - part.firstPoint);
        if (joinedPosition >= first && joinedPosition <= last)
            return CycleTarget{part.session, double(part.firstPoint) + joinedPosition - first};
    }
    return std::nullopt;
}

void LineAnnotationController::approvalPlaceNormalPoint(const std::string& surfaceName, double linePosition,
                                                        std::optional<cv::Vec3d> normal)
{
    auto* pane = paneForSurface(surfaceName);
    if (!pane || !pane->session) {
        showError(tr("The normal point was NOT set: no approval window owns the surface '%1'.")
                      .arg(QString::fromStdString(surfaceName)), false);
        return;
    }
    if (pane->session->cycleParts.empty()) return approvalPlaceNormalPointOn(pane->session, linePosition, normal);
    const auto target = cycleTargetAt(*pane->session, linePosition);
    if (!target) {
        showError(tr("The normal point was NOT set: the position lies between two stretches of the cycle."),
                  pane->session->suppressErrorDialogs);
        return;
    }
    approvalPlaceNormalPointOn(target->session, target->linePosition, normal);
}

void LineAnnotationController::approvalPlaceNormalPointOn(const std::shared_ptr<LineAnnotationSession>& owned,
                                                          double linePosition, std::optional<cv::Vec3d> normal)
{
    namespace la = vc3d::line_annotation;
    auto& session = *owned;
    const auto refuse = [&](const QString& reason) {
        showError(tr("The normal point was NOT set: %1.").arg(reason), session.suppressErrorDialogs);
    };
    if (!session.approvalMode) return refuse(tr("this window is not an approval window"));
    const auto linePoints = session.optimizedLine.points.size();
    if (linePoints < 2 || !std::isfinite(linePosition)) return refuse(tr("the fiber has no line there"));
    linePosition = std::clamp(linePosition, 0.0, double(linePoints - 1));
    if (session.shownLineNormalsRevision != session.lineRevision || session.shownLineNormals.size() != linePoints)
        return refuse(tr("the views show no normals for this line (%1 normals, %2 line points)")
                          .arg(session.shownLineNormals.size()).arg(linePoints));
    // Normals are worked on inside the selected stretch only, its ends included.
    if (!session.approvalSelection) return refuse(tr("no stretch is selected; set its start and end first"));
    if (linePosition < session.approvalSelection->first - 0.5 || linePosition > session.approvalSelection->second + 0.5)
        return refuse(tr("line position %1 lies outside the selected stretch (%2 to %3). Move the stretch's start or "
                         "end, or select the whole fiber")
                          .arg(linePosition, 0, 'f', 0).arg(session.approvalSelection->first, 0, 'f', 0)
                          .arg(session.approvalSelection->second, 0, 'f', 0));
    // Without a normal of its own the point holds what is shown there now.
    const auto wanted = vc::fiber_tracer::displayUnit(
        normal ? *normal : vc::fiber_tracer::displayVectorAt(session.shownLineNormals, linePosition));
    if (!wanted) return refuse(tr("there is no normal at line position %1").arg(linePosition));
    // One normal point between two line points: the shown normals exist at
    // the line points, so two points in one segment would fight over the same
    // two of them. A normal point already in this segment is replaced by the
    // new one. A control point of the fiber there is left alone: the normal
    // point lies on top of it.
    const auto segmentOf = [&](double position) {
        return std::min(size_t(std::max(position, 0.0)), linePoints - 2);
    };
    const auto before = session.controlPoints;
    const auto branchesBefore = session.branches;
    for (size_t i = session.controlPoints.size(); i-- > 0;) {
        if (!la::isNormalPoint(session.controlPoints[i]) ||
            segmentOf(session.controlPoints[i].linePosition) != segmentOf(linePosition))
            continue;
        std::vector<size_t> oldToNew(session.controlPoints.size());
        for (size_t k = 0; k < oldToNew.size(); ++k) oldToNew[k] = k <= i ? (k < i || k == 0 ? k : k - 1) : k - 1;
        session.controlPoints.erase(session.controlPoints.begin() + std::ptrdiff_t(i));
        remapCollapsedBranchControlPointIndices(oldToNew, session.branches);
    }
    {
        la::LineControlPoint control;
        control.linePosition = linePosition;
        control.optimizedIndex = int(std::llround(linePosition));
        control.volumePoint = interpolatedPointAtLinePosition(linePointPositions(session.optimizedLine), linePosition);
        control.displayNormal = *wanted;
        control.displayNormalSource = "manual";
        control.tags = {la::kNormalPointTag};
        const auto at = std::upper_bound(session.controlPoints.begin(), session.controlPoints.end(), linePosition,
            [](double position, const auto& other) { return position < other.linePosition; });
        const auto index = size_t(at - session.controlPoints.begin());
        std::vector<size_t> oldToNew(session.controlPoints.size());
        for (size_t k = 0; k < oldToNew.size(); ++k) oldToNew[k] = k < index ? k : k + 1;
        session.controlPoints.insert(at, control);
        remapCollapsedBranchControlPointIndices(oldToNew, session.branches);
    }
    const auto restore = [&]() {
        session.controlPoints = before;
        session.branches = branchesBefore;
        refreshApprovalViews(session);
        pushApprovalDisplay(session);
    };
    if (!refreshApprovalViews(session)) {
        restore();
        return refuse(tr("the views could not be rebuilt with it: %1").arg(QString::fromStdString(session.error)));
    }
    Logger()->info("Fiber approval: normal point at line position {} set to {}", linePosition,
                   vectorText(*wanted).toStdString());
    if (!saveApprovalLayer(session)) restore();
    pushApprovalDisplay(session);
}

void LineAnnotationController::approvalDeleteNormalPoint(const std::string& surfaceName, double linePosition)
{
    namespace la = vc3d::line_annotation;
    auto* pane = paneForSurface(surfaceName);
    if (!pane || !pane->session || !pane->session->approvalMode) return;
    std::shared_ptr<LineAnnotationSession> owned = pane->session;
    if (!owned->cycleParts.empty()) {
        const auto target = cycleTargetAt(*owned, linePosition);
        if (!target) {
            showError(tr("Nothing was deleted: the position lies between two stretches of the cycle."),
                      owned->suppressErrorDialogs);
            return;
        }
        owned = target->session;
        linePosition = target->linePosition;
    }
    auto& session = *owned;
    std::optional<size_t> nearest;
    for (size_t i = 0; i < session.controlPoints.size(); ++i) {
        if (!la::isNormalPoint(session.controlPoints[i])) continue;
        if (!nearest || std::abs(session.controlPoints[i].linePosition - linePosition) <
                            std::abs(session.controlPoints[*nearest].linePosition - linePosition))
            nearest = i;
    }
    // The delete gesture picks the nearest control point; a fiber's own is refused.
    std::optional<double> fiberControl;
    for (const auto& control : session.controlPoints)
        if (!la::isNormalPoint(control) &&
            (!fiberControl || std::abs(control.linePosition - linePosition) < *fiberControl))
            fiberControl = std::abs(control.linePosition - linePosition);
    if (!nearest || (fiberControl && *fiberControl < std::abs(session.controlPoints[*nearest].linePosition - linePosition))) {
        showError(tr("Nothing was deleted: the nearest control point belongs to the fiber. The approval window "
                     "deletes normal points only."), session.suppressErrorDialogs);
        return;
    }
    if (const double at = session.controlPoints[*nearest].linePosition; !session.approvalSelection ||
        at < session.approvalSelection->first - 0.5 || at > session.approvalSelection->second + 0.5) {
        showError(tr("Nothing was deleted: the normal point at line position %1 lies outside the selected stretch. "
                     "Move the stretch's start or end, or select the whole fiber.").arg(at, 0, 'f', 0),
                  session.suppressErrorDialogs);
        return;
    }
    const auto before = session.controlPoints;
    const auto branchesBefore = session.branches;
    std::vector<size_t> oldToNew(session.controlPoints.size());
    for (size_t k = 0; k < oldToNew.size(); ++k) oldToNew[k] = k <= *nearest ? (k == 0 ? 0 : (k < *nearest ? k : k - 1)) : k - 1;
    session.controlPoints.erase(session.controlPoints.begin() + std::ptrdiff_t(*nearest));
    remapCollapsedBranchControlPointIndices(oldToNew, session.branches);
    if (!refreshApprovalViews(session) || !saveApprovalLayer(session)) {
        session.controlPoints = before;
        session.branches = branchesBefore;
        refreshApprovalViews(session);
        showError(tr("The normal point was NOT deleted: %1").arg(QString::fromStdString(session.error)),
                  session.suppressErrorDialogs);
    }
    pushApprovalDisplay(session);
}

void LineAnnotationController::setApprovalStretchProvider(ApprovalStretchProvider provider)
{
    _approvalStretchProvider = std::move(provider);
}

void LineAnnotationController::setApprovalCrossingAccess(ApprovalCrossingProvider provider,
                                                         ApprovalCrossingWriter writer)
{
    _approvalCrossingProvider = std::move(provider);
    _approvalCrossingWriter = std::move(writer);
}

void LineAnnotationController::approvalSetCrossingState(const std::string& surfaceName, int index, int state)
{
    auto* pane = paneForSurface(surfaceName);
    if (!pane || !pane->session || !pane->session->approvalMode) return;
    // In a cycle's window the crossing is one of a stretch's fiber.
    std::shared_ptr<LineAnnotationSession> owned = pane->session;
    if (!owned->cycleParts.empty() && index >= 0 && size_t(index) < owned->cycleCrossings.size()) {
        const auto [part, crossing] = owned->cycleCrossings[size_t(index)];
        owned = owned->cycleParts[part].session;
        index = int(crossing);
    } else if (!owned->cycleParts.empty()) {
        index = -1;
    }
    auto& session = *owned;
    QString error;
    if (index < 0 || size_t(index) >= session.approvalCrossings.size())
        error = tr("this crossing is no longer listed");
    else if (session.approvalCrossings[size_t(index)].marker)
        error = tr("this relation of the cycle is no crossing: it has no neighbour state");
    else if (!_approvalCrossingWriter)
        error = tr("no solve is attached to this window");
    else
        error = _approvalCrossingWriter(session.fiberId, session.approvalCrossings[size_t(index)], state);
    if (error.isEmpty()) session.approvalChanged = true;
    else showError(tr("The neighbour state was NOT changed: %1").arg(error), session.suppressErrorDialogs);
    // Also after a refusal: the dropdown goes back to what is stored.
    pushApprovalDisplay(session);
}

void LineAnnotationController::approvalSetSelectionBound(const std::string& surfaceName, int bound,
                                                         double linePosition)
{
    namespace la = vc3d::line_annotation;
    auto* pane = paneForSurface(surfaceName);
    if (!pane || !pane->session || !pane->session->approvalMode) return;
    auto& session = *pane->session;
    const double last = double(session.optimizedLine.points.size() - 1);
    double from = 0, to = last;
    if (bound == 2) {
        // The annotated line: first to last control point of the fiber.
        for (const auto& control : session.controlPoints)
            if (!la::isNormalPoint(control)) { from = control.linePosition; break; }
        for (auto it = session.controlPoints.rbegin(); it != session.controlPoints.rend(); ++it)
            if (!la::isNormalPoint(*it)) { to = it->linePosition; break; }
    } else if (bound == 3) {
        // The stretch of the fiber map's approval list at the position (the
        // nearest one where none holds it).
        const auto listed = _approvalStretchProvider && session.fiberId
            ? _approvalStretchProvider(session.fiberId) : std::vector<std::pair<double, double>>{};
        if (listed.empty()) {
            showError(tr("No stretch was selected: the fiber map's approval list has no stretch on this fiber."),
                      session.suppressErrorDialogs);
            return;
        }
        if (!std::isfinite(linePosition)) {
            showError(tr("No stretch was selected: the click is not on the line."), session.suppressErrorDialogs);
            return;
        }
        double best = std::numeric_limits<double>::infinity();
        for (const auto& [first, second] : listed) {
            const double distance = linePosition < first ? first - linePosition
                                    : linePosition > second ? linePosition - second : 0.0;
            // Among stretches holding the click, the shorter one.
            if (distance < best || (distance == best && second - first < to - from)) {
                best = distance;
                from = std::max(0.0, first);
                to = std::min(last, second);
            }
        }
        // Shown as the list's double-click shows it: the strips on the stretch.
        if (pane->dialog && to > from) pane->dialog->showLineRange(from, to);
    } else {
        if (session.approvalSelection) std::tie(from, to) = *session.approvalSelection;
        linePosition = std::clamp(linePosition, 0.0, last);
        (bound == 0 ? from : to) = linePosition;
        // A start past the end (or an end before the start) moves the other bound out of the way.
        if (bound == 0 && to <= from) to = last;
        if (bound == 1 && from >= to) from = 0;
    }
    if (!(to > from)) {
        showError(tr("The stretch was NOT changed: it would have no length."), session.suppressErrorDialogs);
        return;
    }
    session.approvalSelection = std::pair{from, to};
    pushApprovalDisplay(session);
}

void LineAnnotationController::approvalSetState(const std::string& surfaceName, int aspect, int state)
{
    auto* pane = paneForSurface(surfaceName);
    if (!pane || !pane->session || !pane->session->approvalMode) return;
    const std::shared_ptr<LineAnnotationSession> owned = pane->session;
    auto& session = *owned;
    QStringList errors;
    if (!session.approvalSelection) {
        errors << tr("no stretch is selected; set its start and end first");
    } else if (session.cycleParts.empty()) {
        QString error;
        if (!approvalApplyState(session, aspect, state, error)) errors << error;
    } else {
        // The selection of a cycle's window: on every stretch it reaches.
        pushApprovalDisplay(session);  // brings the stretches' selections up to date
        for (const auto& part : session.cycleParts) {
            if (!part.session->approvalSelection) continue;
            QString error;
            if (!approvalApplyState(*part.session, aspect, state, error))
                errors << tr("fiber %1: %2").arg(fiberDisplayNameFromFileName(part.session->fiberFileName), error);
        }
    }
    if (!errors.isEmpty())
        showError(tr("The state was NOT set: %1.").arg(errors.join(QStringLiteral("; "))),
                  session.suppressErrorDialogs);
    pushApprovalDisplay(session);
}

bool LineAnnotationController::approvalApplyState(LineAnnotationSession& session, int aspect, int state,
                                                  QString& error)
{
    if (!session.approvalSelection) { error = tr("no stretch is selected"); return false; }
    if (aspect < 0 || aspect > 1 || state < 0 || state > 2) { error = tr("unknown aspect or state"); return false; }
    const auto before = session.approvalStretches;
    const auto beforeCurrent = session.approvalStretchCurrent;
    // Stale stretches are dropped with the first change: they describe a line that is gone.
    std::vector<vc::objects::FiberStretch> stretches;
    for (size_t i = 0; i < session.approvalStretches.size(); ++i)
        if (i >= session.approvalStretchCurrent.size() || session.approvalStretchCurrent[i])
            stretches.push_back(session.approvalStretches[i]);
    try {
        vc::objects::setFiberStretchState(stretches, vc::objects::FiberApprovalAspect(aspect),
                                          session.approvalSelection->first, session.approvalSelection->second,
                                          vc::objects::FiberStretchState(state), session.approvalLine);
    } catch (const std::exception& ex) {
        error = QString::fromUtf8(ex.what());
        return false;
    }
    session.approvalStretches = stretches;
    session.approvalStretchCurrent.assign(stretches.size(), 1);
    if (!saveApprovalLayer(session)) {
        // The save said why in a message of its own.
        session.approvalStretches = before;
        session.approvalStretchCurrent = beforeCurrent;
        error = QString::fromStdString(session.error);
        return false;
    }
    return true;
}

bool LineAnnotationController::saveApprovalLayer(LineAnnotationSession& session)
{
    namespace la = vc3d::line_annotation;
    using namespace vc::objects;
    const auto fail = [&](const QString& reason) {
        session.error = reason.toStdString();
        showError(tr("The approval was NOT stored: %1.").arg(reason), session.suppressErrorDialogs);
        return false;
    };
    if (!session.storePin || !session.storePin->stored()) return fail(tr("the fiber is not stored"));
    const auto linePoints = session.optimizedLine.points.size();
    if (session.approvalLine.size() != linePoints) return fail(tr("the window's line is not the stored line"));
    // The normals the views show right now are what is approved.
    if (session.shownLineNormalsRevision != session.lineRevision || session.shownLineNormals.size() != linePoints)
        return fail(tr("the views do not show the normals of this line (%1 normals, %2 line points)")
                        .arg(session.shownLineNormals.size()).arg(linePoints));
    FiberApprovalLayer layer;
    layer.fiberUuid = session.fiberUuid;
    layer.baselineRun = session.approvalRun;
    layer.savedAt = QDateTime::currentDateTimeUtc().toString(Qt::ISODate).toStdString();
    layer.host = QSysInfo::machineHostName().toStdString();
    for (size_t i = 0; i < session.approvalStretches.size(); ++i)
        if (i >= session.approvalStretchCurrent.size() || session.approvalStretchCurrent[i])
            layer.stretches.push_back(session.approvalStretches[i]);
    try {
        for (const auto& control : session.controlPoints) {
            if (!la::isNormalPoint(control) || !control.displayNormal) continue;
            const auto& n = *control.displayNormal;
            setFiberNormalPoint(layer.normalPoints, control.linePosition, {n[0], n[1], n[2]}, session.approvalLine, 1e-6);
        }
    } catch (const std::exception& ex) {
        return fail(QString::fromUtf8(ex.what()));
    }
    layer.lineNormals.reserve(linePoints);
    for (const auto& normal : session.shownLineNormals) layer.lineNormals.push_back({normal[0], normal[1], normal[2]});
    const auto connection = _state->objectStoreSession();
    const auto attachment = session.storePin->attachment;
    auto request = connection->newRequest(attachment);
    layer.author = request.author;
    QString problem;
    try {
        connection->readStore(attachment, [&](const StoreReader& reader, const auto&) {
            const auto revisions = reader.objectsAtVersions({session.storePin->reference()});
            if (revisions.empty() || !revisions.front() || revisions.front()->deleted) {
                problem = tr("the fiber's saved version cannot be read");
                return;
            }
            const auto current = reader.currentObject(session.fiberUuid);
            if (!current || current->version != revisions.front()->version) {
                problem = tr("the fiber was edited since this window opened (version %1, now %2); close and reopen it")
                              .arg(revisions.front()->version).arg(current ? current->version : -1);
                return;
            }
            layer.fiberVersion = revisions.front()->version;
            const auto stored = readFiberApproval(reader, session.fiberUuid);
            layer.generation = (stored ? stored->generation : 0) + 1;
        });
    } catch (const std::exception& ex) {
        return fail(QString::fromUtf8(ex.what()));
    }
    if (!problem.isEmpty()) return fail(problem);
    auto rows = fiberApprovalRows(layer);
    for (const auto& table : fiberApprovalTables()) request.operations.push_back(CreateExtensionTableOp{table});
    request.operations.push_back(AppendExtensionRowsOp{kFiberApprovalTable, {std::move(rows.header)}});
    if (!rows.stretches.empty())
        request.operations.push_back(AppendExtensionRowsOp{kFiberApprovalStretchTable, std::move(rows.stretches)});
    if (!rows.normalPoints.empty())
        request.operations.push_back(
            AppendExtensionRowsOp{kFiberApprovalNormalPointTable, std::move(rows.normalPoints)});
    try {
        connection->submitDurably(attachment, request);
    } catch (const std::exception& ex) {
        return fail(QString::fromUtf8(ex.what()));
    }
    // Read back: what the store holds is what was written.
    try {
        connection->readStore(attachment, [&](const StoreReader& reader, const auto&) {
            const auto stored = readFiberApproval(reader, session.fiberUuid);
            if (!stored || stored->generation != layer.generation || stored->stretches != layer.stretches ||
                stored->normalPoints != layer.normalPoints || stored->lineNormals.size() != layer.lineNormals.size())
                problem = tr("the store returns generation %1 with %2 stretches and %3 normal points; written was "
                             "generation %4 with %5 and %6")
                              .arg(stored ? stored->generation : -1).arg(stored ? stored->stretches.size() : 0)
                              .arg(stored ? stored->normalPoints.size() : 0).arg(layer.generation)
                              .arg(layer.stretches.size()).arg(layer.normalPoints.size());
        });
    } catch (const std::exception& ex) {
        return fail(QString::fromUtf8(ex.what()));
    }
    if (!problem.isEmpty()) return fail(problem);
    session.approvalGeneration = layer.generation;
    session.approvalChanged = true;
    Logger()->info("Fiber approval: layer generation {} of fiber {} stored ({} stretches, {} normal points)",
                   layer.generation, session.fiberUuid, layer.stretches.size(), layer.normalPoints.size());
    return true;
}

namespace {
// How far a cycle's relation may lie from the crossing it is, on either
// fiber (voxels): the solve anchors a relation on the crossing's encounter.
constexpr double kApprovalCycleRelationToleranceVx = 150.0;
} // namespace

void LineAnnotationController::pushApprovalDisplay(LineAnnotationSession& shown)
{
    // A stretch of a cycle is shown by the cycle's window.
    const auto window = shown.cycleWindow.lock();
    auto& session = window ? *window : shown;
    LineAnnotationDialog::ApprovalDisplay display;
    if (session.cycleParts.empty()) {
        display = approvalDisplayOf(session);
    } else {
        // Every stretch's own display, moved onto the window's line. The
        // window's selection is one range of that line; each stretch works
        // on the part of it that lies on its fiber.
        display.selection = session.approvalSelection;
        session.cycleCrossings.clear();
        std::optional<int> geometry, normals;
        for (size_t at = 0; at < session.cycleParts.size(); ++at) {
            const auto& part = session.cycleParts[at];
            const double first = double(part.firstPoint), last = double(part.lastPoint);
            const double shift = double(part.offset) - first;
            part.session->approvalSelection.reset();
            if (session.approvalSelection) {
                const double from = std::max(session.approvalSelection->first - shift, first);
                const double to = std::min(session.approvalSelection->second - shift, last);
                if (to > from) part.session->approvalSelection = std::pair{from, to};
            }
            auto own = approvalDisplayOf(*part.session);
            const auto move = [&](const std::vector<std::pair<double, double>>& from,
                                  std::vector<std::pair<double, double>>& to) {
                for (const auto& [a, b] : from)
                    if (std::min(b, last) > std::max(a, first))
                        to.emplace_back(std::max(a, first) + shift, std::min(b, last) + shift);
            };
            move(own.approvedGeometry, display.approvedGeometry);
            move(own.approvedNormals, display.approvedNormals);
            move(own.broken, display.broken);
            move(own.stale, display.stale);
            for (const auto& control : part.session->controlPoints)
                if (vc3d::line_annotation::isNormalPoint(control) && control.linePosition >= first &&
                    control.linePosition <= last)
                    ++display.normalPoints;
            for (size_t i = 0; i < own.crossings.size(); ++i) {
                if (own.crossings[i].linePosition < first || own.crossings[i].linePosition > last) continue;
                own.crossings[i].linePosition += shift;
                display.crossings.push_back(std::move(own.crossings[i]));
                session.cycleCrossings.emplace_back(at, i);
            }
            if (!part.session->approvalSelection) continue;
            // One state over all the selected stretches, or mixed.
            geometry = !geometry || *geometry == own.geometryState ? own.geometryState : -1;
            normals = !normals || *normals == own.normalsState ? own.normalsState : -1;
        }
        display.geometryState = geometry.value_or(0);
        display.normalsState = normals.value_or(0);
    }
    for (auto& pane : _panes)
        if (pane.session.get() == &session && pane.dialog) pane.dialog->setApprovalDisplay(display);
}

LineAnnotationDialog::ApprovalDisplay LineAnnotationController::approvalDisplayOf(LineAnnotationSession& session)
{
    namespace la = vc3d::line_annotation;
    using namespace vc::objects;
    LineAnnotationDialog::ApprovalDisplay display;
    display.selection = session.approvalSelection;
    for (size_t i = 0; i < session.approvalStretches.size(); ++i) {
        const auto& stretch = session.approvalStretches[i];
        const bool current = i >= session.approvalStretchCurrent.size() || session.approvalStretchCurrent[i];
        auto& list = !current ? display.stale
                   : stretch.state == FiberStretchState::Broken ? display.broken
                   : stretch.aspect == FiberApprovalAspect::Geometry ? display.approvedGeometry
                   : display.approvedNormals;
        list.emplace_back(stretch.from, stretch.to);
    }
    // The state of the selection per aspect: one state over all of it, or mixed (-1).
    for (int aspect = 0; aspect < 2; ++aspect) {
        int state = 0;
        if (session.approvalSelection) {
            const auto [from, to] = *session.approvalSelection;
            double covered = 0;
            std::optional<int> only;
            bool mixed = false;
            for (size_t i = 0; i < session.approvalStretches.size(); ++i) {
                const auto& stretch = session.approvalStretches[i];
                if (int(stretch.aspect) != aspect) continue;
                if (i < session.approvalStretchCurrent.size() && !session.approvalStretchCurrent[i]) continue;
                const double overlap = std::min(to, stretch.to) - std::max(from, stretch.from);
                if (overlap <= 1e-9) continue;
                covered += overlap;
                if (only && *only != int(stretch.state)) mixed = true;
                only = int(stretch.state);
            }
            if (mixed || (only && covered < to - from - 1e-6)) state = -1;
            else if (only) state = *only;
        }
        (aspect == 0 ? display.geometryState : display.normalsState) = state;
    }
    for (const auto& control : session.controlPoints)
        if (la::isNormalPoint(control)) ++display.normalPoints;
    session.approvalCrossings = _approvalCrossingProvider && session.fiberId
        ? _approvalCrossingProvider(session.fiberId) : std::vector<ApprovalCrossing>{};
    // The opened cycle's relations: the crossing each one is, marked; one
    // that is no crossing of the solve is listed after them as a mark.
    for (const auto& relation : session.approvalCycleRelations) {
        ApprovalCrossing* match = nullptr;
        double nearest = kApprovalCycleRelationToleranceVx;
        if (!relation.marker)
            for (auto& crossing : session.approvalCrossings) {
                if (crossing.marker || crossing.otherUuid != relation.otherUuid) continue;
                const double apart = std::max(std::abs(crossing.arc - relation.arc),
                                              std::abs(crossing.otherArc - relation.otherArc));
                if (apart > nearest) continue;
                nearest = apart;
                match = &crossing;
            }
        if (match) {
            match->cycle = true;
            continue;
        }
        auto mark = relation;
        mark.cycle = true;
        // A relation that is not a link and has no crossing listed either.
        if (!mark.marker) mark.kind = tr("relation");
        mark.marker = true;
        session.approvalCrossings.push_back(std::move(mark));
    }
    for (const auto& crossing : session.approvalCrossings) {
        LineAnnotationDialog::ApprovalDisplay::Crossing shown{crossing.linePosition, crossing.otherLabel,
                                                              crossing.estimateHalves, crossing.signKnown,
                                                              crossing.state, crossing.otherPoint};
        shown.cycle = crossing.cycle;
        shown.marker = crossing.marker;
        shown.kind = crossing.kind;
        display.crossings.push_back(std::move(shown));
    }
    return display;
}

void LineAnnotationController::installFiberCommit(FiberCommitJob& job, const FiberCommitResult& result)
{
    using namespace vc::objects;
    auto& edits = job.edits;
    const auto& receipt = result.receipt;
    const auto& saved = result.saved;
    const auto* attachment = &job.attachment;
    for (size_t i = 0; i < edits.size(); ++i) {
        auto& fiber = edits[i].fiber;
        if (!saved[i]) {
            if (result.superseded.contains(fiber.uuid)) {
                registerFiberId(fiber.uuid, fiber.id);
                continue;
            }
            throw std::logic_error("A saved fiber version is not in its object store");
        }
        fiber.generation = saved[i]->version;
        fiber.storePin = pinOf(*attachment, *saved[i], receipt.generation);
        if (receipt.commitSequence) fiber.graphCommit = receipt.commitSequence;
        registerFiberId(fiber.uuid, fiber.id);
    }
    // Shared links also revise the other endpoint: keep its open sessions
    // current rather than treating the receipt as an external change.
    for (auto& pane : _panes) {
        if (!pane.session || !pane.session->storePin) continue;
        auto& session = *pane.session;
        if (std::any_of(edits.begin(), edits.end(), [&](const auto& edit) { return edit.fiber.uuid == session.fiberUuid; })) continue;
        const auto reference = receipt.objectReference(session.fiberUuid);
        if (!reference || session.storePin->reference() == *reference) {
            // The commit changed neither the session's fiber nor a link of
            // it (job.involved names every fiber it did that to), and the
            // session's graph was loaded at the position just before it: it
            // is its graph at this commit too (or its next save would be
            // refused for this controller's own commit).
            if (receipt.commitSequence && session.graphCommit && *session.graphCommit + 1 == *receipt.commitSequence &&
                !job.involved.contains(session.fiberUuid) &&
                std::none_of(session.branches.begin(), session.branches.end(), [&](const auto& branch) {
                    return !branch.edgeUuid.empty() &&
                        receipt.relationships.contains(vc::objects::util::canonicalUuid(branch.edgeUuid));
                }))
                session.graphCommit = receipt.commitSequence;
            continue;
        }
        // A receipt is not a replacement for the other pane's loaded graph.
        // Keep its membership baseline until that pane reloads its branches.
        const auto committed = result.revised.find(session.fiberUuid);
        if (committed == result.revised.end()) {
            if (result.superseded.contains(session.fiberUuid)) continue;
            throw std::runtime_error("The saved endpoint version cannot be read back");
        }
        if (session.watcher) session.solveQueue.noteSessionMutated();
        session.storePin = pinOf(*attachment, committed->second, receipt.generation);
    }
    const auto viewBefore = _fiberStoreView;
    applyOwnFiberCommit(*attachment, receipt);
    // What the store's tag list and linked-network sizes were just before
    // this commit, they still are after it when it brought no new tag and
    // added, removed or retired nothing: they move with the view instead of
    // being asked for again.
    const auto sameCursor = [](const vc::objects::FeedCursor& a, const vc::objects::FeedCursor& b) {
        return a.storeUuid == b.storeUuid && a.generation == b.generation && a.sequence == b.sequence;
    };
    if (viewBefore && _fiberStoreView && _fiberStoreView->storeUuid == viewBefore->storeUuid &&
        _fiberStoreView->generation == viewBefore->generation && _fiberStoreView->sequence == viewBefore->sequence + 1) {
        if (_knownFiberTagsAtView && sameCursor(_knownFiberTagsAtView->first, *viewBefore)) {
            if (job.fiberTagsUnchanged && job.retired.empty()) _knownFiberTagsAtView->first = *_fiberStoreView;
        }
        if (_componentSizesAtView && sameCursor(*_componentSizesAtView, *viewBefore)) {
            const bool sameLinks = job.retired.empty() &&
                std::none_of(job.request.operations.begin(), job.request.operations.end(), [](const auto& operation) {
                    return std::holds_alternative<AddEdgeOp>(operation) || std::holds_alternative<RemoveEdgeOp>(operation) ||
                           std::holds_alternative<RetireObjectOp>(operation) || std::holds_alternative<CreateObjectOp>(operation);
                });
            if (sameLinks) _componentSizesAtView = *_fiberStoreView;
        }
    }
}


#ifdef VC_TESTING
#include "LineAnnotationObjectStoreTest.inc"
#endif

bool LineAnnotationController::ensureFiberInVolume(uint64_t id, bool prompt)
{
    const auto volume=_state ? _state->currentVolume() : nullptr;
    if (fiberBoundToVolume(id, volume)) return true;
    if (!prompt || _errorDialogsSuppressed || !volume) return false;
    const auto stored=readStoredFiber(id, true);
    if (!stored || !stored->storePin) return false;
    const auto& fiber=*stored; const auto pin=*fiber.storePin;
    using Json=nlohmann::json;
    Json metadata;
    vc::objects::ObjectRecord selected;
    const auto target = *_state->annotationVolume();
    const auto connection=_state->objectStoreSession();
    connection->readStore(pin.attachment, [&](const vc::objects::StoreReader& reader, const auto&) {
        const auto record=reader.objectsAtVersions({pin.reference()}).front();
        if (!record) throw std::runtime_error("Fiber revision missing");
        selected = record->record;
        metadata=Json::parse(record->record.meta);
    });
    const Json known=metadata.value("coordinates",Json::object());
    cv::Vec3d lower{INFINITY,INFINITY,INFINITY},upper{-INFINITY,-INFINITY,-INFINITY};
    for (const auto& point : fiber.linePoints) for(int axis=0;axis<3;++axis) {
        lower[axis]=std::min(lower[axis],point[axis]);upper[axis]=std::max(upper[axis],point[axis]);
    }
    const auto scale=vc3d::promptStoredUnitsPerVoxel(_parentWidget.data(),tr("Bind Fiber Coordinates"),tr("fiber"),*volume,known,
        tr("Fiber bounds XYZ: (%1, %2, %3) – (%4, %5, %6)").arg(lower[0]).arg(lower[1]).arg(lower[2]).arg(upper[0]).arg(upper[1]).arg(upper[2]));
    if (!scale) return false;
    auto request = connection->newRequest(pin.attachment);
    connection->readStore(pin.attachment,[&](const vc::objects::StoreReader& reader,const auto&) {
        vc::objects::editCurrentRequest(reader, request, {fiber.uuid},
            {vc::objects::bindCoordinatesOperation(selected,target.volume,*scale*target.scale)});
    });
    vc::objects::expectObject(request, pin.reference());
    (void)connection->submit(pin.attachment,request);
    return true;
}

bool LineAnnotationController::fiberBoundToVolume(uint64_t id, const std::shared_ptr<Volume>& volume) const
{
    const auto uuid = fiberUuidForId(id);
    const auto connection = _state ? _state->objectStoreSession() : nullptr;
    const auto attachment = _state ? _state->storeFor("fiber") : std::nullopt;
    if (!volume || uuid.empty() || !attachment) return false;
    // A fiber decoded in the open volume is bound to it (asked at every
    // landing): answered from the decode cache when it says yes.
    if (QThread::currentThread() == thread() && volume == _state->currentVolume()) {
        try {
            const auto cached = storedFibersShared(std::vector<std::string>{uuid}, false);
            if (!cached.empty() && fiberInVolume(*cached.front())) return true;
        } catch (const std::exception&) {
        }
    }
    bool bound = false;
    connection->readStore(*attachment, [&](const vc::objects::StoreReader& reader, const auto&) {
        const auto object = reader.currentObject(uuid);
        bound = object && !object->record.retired &&
                reader.volumeTransforms().toVolume(nlohmann::json::parse(object->record.meta),
                                                  vc::project::annotationVolume(_state->vpkg().get(), *volume).volume)
                    .has_value();
    });
    return bound;
}

bool LineAnnotationController::fiberInVolume(const StoredFiber& fiber) const
{
    const auto volume = _state ? _state->currentVolume() : nullptr;
    return volume && fiber.storePin && fiber.frame && _state->annotationVolume() &&
           fiber.frame->volume == vc::objects::VolumeVoxels(*_state->annotationVolume());
}

uint64_t LineAnnotationController::fiberIdForUuid(const std::string& uuid) const
{
    if (uuid.empty()) return 0;
    const auto attachment = _state ? _state->storeFor("fiber") : std::nullopt;
    if (!attachment) return 0;
    auto [found, inserted] = _fiberIdsByUuid.try_emplace(attachment->storeUuid + "/" + uuid, 0);
    if (inserted) {
        found->second = nextFiberId();
        _fiberUuidsById[found->second] = uuid;
    }
    return found->second;
}

std::string LineAnnotationController::fiberUuidForId(uint64_t id) const
{
    const auto found = _fiberUuidsById.find(id);
    return found == _fiberUuidsById.end() ? std::string{} : found->second;
}

void LineAnnotationController::registerFiberId(const std::string& uuid, uint64_t id) const
{
    const auto attachment = _state ? _state->storeFor("fiber") : std::nullopt;
    if (!attachment || uuid.empty() || id == 0) return;
    _fiberIdsByUuid[attachment->storeUuid + "/" + uuid] = id;
    _fiberUuidsById[id] = uuid;
}

std::optional<vc::objects::PinnedObject> LineAnnotationController::fiberPin(uint64_t id) const
{
    const auto uuid = fiberUuidForId(id);
    const auto connection = _state ? _state->objectStoreSession() : nullptr;
    const auto attachment = _state ? _state->storeFor("fiber") : std::nullopt;
    if (uuid.empty() || !attachment) return std::nullopt;
    std::optional<vc::objects::PinnedObject> pin;
    connection->readStore(*attachment, [&](const vc::objects::StoreReader& reader, const auto&) {
        const auto observed = reader.status();
        noteObservedStoreStatus(*attachment, observed);
        const auto activeGeneration = observed.generation;
        const auto head = reader.currentObject(uuid);
        if (head && !head->record.retired)
            pin = vc::objects::pinOf(*attachment, *head, activeGeneration);
    });
    return pin;
}
