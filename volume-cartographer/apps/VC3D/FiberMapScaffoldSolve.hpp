#pragma once
// The Fiber Map's scaffold solve: the solver dock, the list of saved solves,
// and the approval ranking they feed.
//
// The solve itself is the native library (vc/fiber_graph), which reads the
// store directly: the fibers, their links with anchor positions, their
// approval layers and the umbilicus. Nothing here does arithmetic on windings; this
// file is the Qt skin and the store-write path.
//
// A run is saved in the store it solved (ext_fiber_graph_solve rows), so the
// list of solves is the set of run rows and a selected run is read back the
// same way whether it was just computed or found in the store. The approval
// ranking is therefore always the stored one.
#include <QObject>
#include <QString>
#include <QWidget>

#include "FiberMapScaffoldRanking.hpp"

#include <vc/fiber_graph/ScaffoldNormals.hpp>
#include <vc/fiber_graph/ScaffoldRunMonitor.hpp>
#include <vc/fiber_graph/ScaffoldSolveProfile.hpp>

#include <vc_object_store/objects/FiberConstraintApprovalExtension.hpp>
#include <vc_object_store/objects/ObjectStoreSession.hpp>
#include <vc_object_store/objects/Transactions.hpp>

#include <opencv2/core.hpp>

#include <array>
#include <filesystem>
#include <functional>
#include <map>
#include <chrono>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <vector>

class CState;
namespace vc::lasagna { class LasagnaNormalSampler; }
class QCheckBox;
class QComboBox;
class QDoubleSpinBox;
class QLabel;
class QProgressBar;
class QPushButton;
class QRadioButton;
class QTreeWidget;
class QTreeWidgetItem;
class QThreadPool;
class QTimer;
template <class T> class QFutureWatcher;

namespace vc3d::fiber_map
{

// What the solver dock asks for: the default scaffold solve
// (vc/fiber_graph/ScaffoldSolveProfile.hpp, the one `vc_scaffold_solve` starts
// from too) and what belongs to this run. The frame and the fallback
// handedness come from the map's own snapshot: the solve must run in the
// frame the fibers are drawn in, and the store is the first authority on the
// scroll's winding sense.
struct ScaffoldSolveRequest {
    vc::fiber_graph::ScaffoldSolveProfile profile = vc::fiber_graph::scaffoldSolveProfile();
    std::string volume;
    std::optional<int> fallbackHandedness;
    std::size_t workers = 1;
    // Scope: with `restricted` set, only `fiberSubset` is loaded and solved
    // (the dock's scope selector fills it from the map's selected network).
    // A restricted request with an empty subset is refused rather than run on
    // the whole scaffold.
    bool restricted = false;
    std::vector<std::string> fiberSubset;
    // Also lay the largest component out on the unrolled sheet at the solved
    // windings (vc/fiber_graph/ScaffoldUv.hpp) and save that with the run:
    // the map then draws the run from it.
    bool uvLayout = false;
};

// One stored run with everything the docks show, read back from the store.
struct ScaffoldRunView {
    vc::fiber_graph::ScaffoldStoredRun run;
    std::vector<vc::fiber_graph::ScaffoldStoredResidual> residuals;
    // Normal flip suspects: a map link whose inside/outside order the solved
    // normals contradict, one row per accused fiber (ScaffoldSolveRuns.hpp).
    std::vector<vc::fiber_graph::ScaffoldStoredResidual> flips;
    // The run's perpendicular crossings, for the approval window.
    std::vector<vc::fiber_graph::ScaffoldStoredCrossing> crossings;
    // The run's continuation links: where a fiber may break, and whether it did.
    std::vector<vc::fiber_graph::ScaffoldStoredContinuation> continuations;
    // Every constraint of the run with what it made of it; empty for a run
    // saved before solves kept them.
    std::vector<vc::fiber_graph::ScaffoldStoredConstraint> constraints;
    std::map<std::string, vc::fiber_graph::ScaffoldStoredWinding> windings;
    // The run's UV layout; empty for a run that solved none.
    vc::fiber_graph::ScaffoldStoredUv uv;
    // The accused stretches, highest score first (rankScaffoldPieces).
    std::vector<ScaffoldRankedPiece> pieces;
};

// One crossing of a fiber as the approval window offers it.
struct ScaffoldFiberCrossing {
    // The crossing's identity (ScaffoldEvent::crossing).
    std::string crossing;
    double arc = 0, otherArc = 0;
    std::string otherUuid;
    // The separation the measurement rounds to, in half windings (1: a direct
    // neighbour, 3: one sheet over); 0 without a measurement.
    std::int64_t estimateHalves = 0;
    // The normals state which of the two fibers lies outside.
    bool signKnown = false;
    // The crossing states a winding separation in the solve.
    bool separation = false;
    // What a reviewer stated: 0 undefined, 1 direct neighbour, 2 distant.
    int state = 0;
};

// Runs the solve, saves it, and holds the selected run for the docks. Owns no
// widgets; the panels below read it and the workspace connects its signals.
class ScaffoldSolveController : public QObject
{
    Q_OBJECT

public:
    explicit ScaffoldSolveController(CState* state, QObject* parent = nullptr);
    ~ScaffoldSolveController() override;

    // True while a solve is in flight; the dock disables its Run button.
    [[nodiscard]] bool busy() const { return _busy; }
    [[nodiscard]] const std::vector<vc::fiber_graph::ScaffoldStoredRun>& runs() const { return _runs; }
    [[nodiscard]] const ScaffoldRunView* selected() const { return _selected ? &*_selected : nullptr; }
    [[nodiscard]] const QString& lastError() const { return _lastError; }
    // Approved spans of every fiber of the store, loaded on demand (the
    // highlight checkboxes ask for them) and dropped when the store changes.
    [[nodiscard]] const std::map<std::string, ScaffoldApprovalSpans>& approvals() const { return _approvals; }
    [[nodiscard]] bool approvalsLoaded() const { return _approvalsLoaded; }
    // Reads them now (a first use waits for them).
    void loadApprovals();
    // Reads them again on a worker and swaps them in when read: what a
    // changed approval or a finished solve asks for. Until then the ones read
    // before stay. A read the store or the frame moved away from is dropped.
    void reloadApprovalsInBackground();
    void dropApprovals();
    // The volume the runs are solved in. A run states its anchors and
    // stretches as arc lengths in that frame, so the control arcs they are
    // placed against are measured in it too - not in each fiber's stored
    // frame, where the same fiber has another length.
    void setFrame(const std::string& volume);
    // The normals the selected run used along one fiber: its annotated line in
    // the runs' frame and, per point, the solved strip normal with the run's
    // whole-fiber sign, which points away from the scroll centre (the one
    // convention of every signed normal). They are read through the run's own
    // reference to its normals row. nullopt, with the reason, when the run
    // solved no normals for the fiber or the reference does not resolve.
    struct RunFiberNormals {
        std::vector<cv::Vec3f> points, normals;
    };
    [[nodiscard]] std::optional<RunFiberNormals> runFiberNormals(const std::string& fiberUuid, QString* why = nullptr) const;
    // The same off the GUI thread: what the read needs, captured from the
    // selected run, and the read itself. `normalSign` is the run's sign for
    // the fiber (ScaffoldStoredWinding::normalSign).
    struct RunNormalsSource {
        std::shared_ptr<vc::objects::ObjectStoreSession> session;
        vc::objects::AttachmentIdentity store;
        std::string frameVolume, runUuid;
    };
    [[nodiscard]] std::optional<RunNormalsSource> runNormalsSource(QString* why = nullptr) const;
    [[nodiscard]] static std::optional<RunFiberNormals> readRunFiberNormals(const RunNormalsSource&,
                                                                            const std::string& fiberUuid,
                                                                            std::int64_t normalSign, QString* why = nullptr);
    // The span of a fiber covering an anchor arc, and whether it is approved.
    // Answers from the loaded approvals, so it needs loadApprovals().
    [[nodiscard]] ScaffoldAnchorSpan anchorSpan(const std::string& fiberUuid, double arc) const;
    // Why anchorSpan() knows no span there; empty when it does.
    [[nodiscard]] QString anchorSpanProblem(const std::string& fiberUuid, double arc) const;

    // The winding density a run measures its separations on. The workspace
    // binds the package's Lasagna normal dataset; a run that would measure
    // one without a sampler is refused rather than run without distances.
    //
    // Two steps, so that Solve never blocks the GUI: the resolver runs on the
    // GUI thread and only captures what the project says to open; the opener
    // it returns runs on the solve's worker, where a remote manifest may take
    // its seconds. A dataset that cannot be opened fails the run there.
    using WindingSamplerOpener =
        std::function<std::shared_ptr<vc::lasagna::LasagnaNormalSampler>(QString* error)>;
    using WindingSamplerResolver = std::function<WindingSamplerOpener()>;
    void setWindingSampler(WindingSamplerResolver);

    // The prediction a fused run reads its sheet axis from. Resolved like the
    // winding sampler: on this thread, before the run starts.
    // `identity` receives what the prediction is called (its manifest
    // location): the key a fused run's normals are cached under.
    using AxisSamplerOpener =
        std::function<vc::fiber_graph::ScaffoldAxisSampler(QString* error, std::string* identity)>;
    using AxisSamplerResolver = std::function<AxisSamplerOpener()>;
    void setAxisSampler(AxisSamplerResolver);

    // The signed strip samples a neighbours run reads: a file of this name
    // next to the fiber store (`vc_fiber_constraints`,
    // `signed_strip_samples_output`). Fixed for now; the run is refused when
    // the file is missing.
    // The opened file, kept between runs and re-read when it changed.
    struct NeighbourNormals {
        std::mutex mutex;
        std::filesystem::path path;
        std::filesystem::file_time_type written{};
        vc::fiber_graph::ScaffoldNeighbourSource source;
    };

    // What earlier runs read from the fiber store, kept for the next one: the
    // fibers (a version is read once) and the derived rows (read once, then
    // added to by what each run computes and saves). For one store; another
    // store starts empty.
    struct KeptReads;

    // Approval of a *measured* constraint (a crossing), by the crossing's
    // identity. A link's approval is its edge record's review state and is
    // not touched here.
    void reloadConstraintApprovals();
    // The crossings a reviewer gave a neighbour state.
    [[nodiscard]] std::set<std::string> approvedConstraints() const;
    // Per crossing of the selected solve, what its winding steps cost (its
    // sign bound not counted); crossings that hold or are decided are absent.
    [[nodiscard]] std::map<std::string, double> crossingWindingCosts() const;
    // The crossings of one fiber in the selected solve, along the fiber,
    // with the state a reviewer gave each.
    [[nodiscard]] std::vector<ScaffoldFiberCrossing> crossingsOf(const std::string& fiberUuid) const;
    // Stores a crossing's neighbour state (0 takes it back); the returned
    // message is empty when the store took it.
    QString setCrossingApproval(const std::string& crossingUuid, int state);

    // Re-read the store's run rows (after a solve, or when the store changed).
    void reloadRuns();
    // Whether the last reloadRuns() read a store, as opposed to finding none
    // attached. False means the empty list says nothing about the store.
    [[nodiscard]] bool runsLoaded() const { return _runsLoaded; }
    // True when a fiber, a link or the umbilicus was changed after the run
    // read the store (scaffoldAnnotationCommit): its windings answer a
    // question about an annotation that has moved since. A run's own rows are
    // extension rows, so saving a run does not make it stale.
    [[nodiscard]] bool runStale(const vc::fiber_graph::ScaffoldStoredRun&) const;
    // Read one run's windings and ranking; an empty UUID clears the selection.
    void selectRun(const std::string& runUuid);
    // Start a solve. Refused while one is running or without a fiber store.
    void startSolve(const ScaffoldSolveRequest&);
    // Asks the running solve to stop at its next checkpoint (between fibers,
    // prediction chunks, components or cycle searches). Nothing is written.
    void cancelSolve();
    // Where the running solve is; an empty stage when none is in flight.
    [[nodiscard]] vc::fiber_graph::ScaffoldRunMonitor::Progress progress() const;

    // What two stored runs disagree about, read from the store on demand.
    // `error` is empty when the comparison was made.
    ScaffoldRunDiff diffRuns(const std::string& first, const std::string& second, QString& error);

signals:
    void runsChanged();
    void selectionChanged();
    void approvalsChanged();
    void constraintApprovalsChanged();
    void busyChanged(bool busy);
    // A line for the workspace status bar; errors arrive here too.
    void statusMessage(const QString& message);

private:
    struct SolveJob;
    void finishSolve();
    // Every fiber's approved spans in `frame`, read from the store; throws.
    [[nodiscard]] static std::map<std::string, ScaffoldApprovalSpans> readApprovalSpans(
        const std::shared_ptr<vc::objects::ObjectStoreSession>&, const vc::objects::AttachmentIdentity&,
        const std::string& frame);
    void applyApprovals(std::map<std::string, ScaffoldApprovalSpans> loaded);
    [[nodiscard]] std::optional<vc::objects::AttachmentIdentity> attachment() const;

    CState* _state = nullptr;
    bool _busy = false;
    QString _lastError;
    std::vector<vc::fiber_graph::ScaffoldStoredRun> _runs;
    // The store state the run list was read at, and the commit the annotation
    // itself last changed at, for the stale verdict.
    vc::objects::StoreStatus _storeState;
    std::int64_t _lastAnnotationCommit = 0;
    std::optional<ScaffoldRunView> _selected;
    std::map<std::string, ScaffoldApprovalSpans> _approvals;
    // Background re-reads: one at a time, and only the newest one counts.
    std::unique_ptr<QThreadPool> _approvalPool;
    std::uint64_t _approvalReads = 0;
    std::string _frameVolume;
    bool _approvalsLoaded = false;
    bool _runsLoaded = false;
    // The live approvals, by the crossing each names.
    std::map<std::string, vc::objects::FiberConstraintApproval> _constraintApprovals;
    std::shared_ptr<SolveJob> _job;
    QFutureWatcher<void>* _watcher = nullptr;
    WindingSamplerResolver _windingSampler;
    AxisSamplerResolver _axisSampler;
    std::shared_ptr<NeighbourNormals> _neighbours;
    std::shared_ptr<KeptReads> _kept;
};

// The solver dock: what a run uses, and the Run button.
class ScaffoldSolverPanel : public QWidget
{
    Q_OBJECT

public:
    ScaffoldSolverPanel(ScaffoldSolveController* controller, QWidget* parent = nullptr);

    // The map supplies the frame it drew in and the sense the catalog states;
    // the panel does not go looking for either.
    void setFrame(const std::string& volume, std::optional<int> fallbackHandedness);
    [[nodiscard]] ScaffoldSolveRequest request() const;
    // Shows whether iterative annotation runs, without asking for it.
    void setIterative(bool on);

signals:
    void solveRequested();
    // The iterative annotation button: start (true) or stop.
    void iterativeToggled(bool on);

private:
    void updateEnabled();
    // The running solve's stage on the dock's progress line.
    void showProgress();

    ScaffoldSolveController* _controller = nullptr;
    QComboBox* _profileCombo = nullptr;
    QCheckBox* _uvCheck = nullptr;
    QPushButton* _runButton = nullptr;
    QPushButton* _cancelButton = nullptr;
    QPushButton* _iterativeButton = nullptr;
    QLabel* _statusLabel = nullptr;
    QLabel* _progressLabel = nullptr;
    QProgressBar* _progressBar = nullptr;
    QTimer* _progressTimer = nullptr;
    // The stage the ETA is being measured over, and when it started. A stage
    // counts its own work, so the estimate is per stage and restarts with it.
    std::string _progressStage;
    std::chrono::steady_clock::time_point _progressStarted;
    std::int64_t _progressStageFirstDone = 0;
    std::string _volume;
    std::optional<int> _fallbackHandedness;
};

// The list of saved solves, newest on top. Selecting one lays the map out
// from it.
class ScaffoldRunsPanel : public QWidget
{
    Q_OBJECT

public:
    ScaffoldRunsPanel(ScaffoldSolveController* controller, QWidget* parent = nullptr);


private:
    enum Column {
        // When the run was made, from its own settings.
        kRunWhenColumn = 0,
        kRunMethodColumn,
        // "geometry" or "fused", and the sign backend it ran.
        kRunNormalsColumn,
        kRunSignBackendColumn,
        kRunFibersColumn,
        kRunComponentsColumn,
        kRunArcsColumn,
        kRunObjectiveColumn,
        kRunViolatedColumn,
        kRunMaxResidualColumn,
        // Anchored fibers whose sign the crossings would have flipped
        // (sign_fixed_disagreements); empty for a run that solved no signs.
        kRunSignColumn,
        // Whether the run is behind the store it was computed from.
        kRunStaleColumn,
        // Filled only while exactly two runs are selected: the fibers this
        // run places differently from the other one.
        kRunDiffColumn,
        kRunColumnCount,
    };
    void rebuild();
    void applySelection();
    // Compares the two selected runs, or clears the diff column.
    void showDiff();

    ScaffoldSolveController* _controller = nullptr;
    QTreeWidget* _tree = nullptr;
    QLabel* _diffLabel = nullptr;
    bool _rebuilding = false;
};

// The approval dock: the selected solve's ranking of suspect stretches and
// constraints, the highlight switches, and the way into a piece.
class ScaffoldApprovalPanel : public QWidget
{
    Q_OBJECT

public:
    ScaffoldApprovalPanel(ScaffoldSolveController* controller, QWidget* parent = nullptr);

    // What the map fades: nothing, the spans whose geometry is not approved,
    // or the spans whose normals are not (which implies their geometry is,
    // since a normals approval requires one).
    enum class FadeMode { None, Geometry, Normals };
    [[nodiscard]] FadeMode fadeMode() const;
    // Fiber labels for the table; the map knows them, the store rows do not.
    using LabelLookup = std::function<QString(const std::string& fiberUuid)>;
    void setLabelLookup(LabelLookup);

public:
    // What a row names on the map: the stretches drawn, or why one cannot be.
    // A stretch or a relation of a cycle is drawn with the whole cycle, and
    // named as the highlight's focus.
    [[nodiscard]] ScaffoldHighlight highlightOf(const QTreeWidgetItem*) const;
    // The listed stretches of one fiber, as arc ranges of the selected solve.
    [[nodiscard]] std::vector<std::pair<double, double>> stretchArcs(const std::string& fiberUuid) const;

signals:
    void highlightRequested(const ScaffoldHighlight& highlight);
    // The row under the mouse, or an empty highlight when it left the list:
    // shown on the map in a style of its own, without selecting or moving.
    void hoverRequested(const ScaffoldHighlight& highlight);
    // Double-click on a stretch: open it as a piece between its bracketing
    // control points.
    // `arcFrom`/`arcTo`: the stretch's own arc range, so the piece can open
    // on its ends rather than on the controls that bracket it. NaN when the
    // row names no arcs.
    void pieceActivated(const std::string& fiberUuid, std::int64_t controlFrom, std::int64_t controlTo,
                        double arcFrom, double arcTo);
    // Double-click on a cycle: open all of it, its stretches side by side.
    void cycleActivated(const ScaffoldCycleOpen& cycle);
    void highlightModeChanged();

private:
    enum Column {
        // Check marks: the stretch is approved for geometry, for normals.
        kGeometryColumn = 0,
        kNormalsColumn,
        // "X/Y": crossings of the stretch with a neighbour state, of all.
        kReviewedColumn,
        // "X/Y": violated winding constraints (separations and links) anchored
        // on the stretch, of all on it.
        kViolatedColumn,
        // "X/Y": violated sign constraints on the stretch, of its crossings
        // whose normals state a side.
        kSignColumn,
        // "X/Y": continuation links on the stretch the solve broke, of all on it.
        kContinuationColumn,
        kWhereColumn,
        kCostColumn,
        kDensityColumn,
        kLengthColumn,
        kFiberColumn,
        kColumnCount,
    };
    // One table row. A constraint row carries the two covering pieces as its
    // children, which are rows of their own: that is what has to be approved
    // before the constraint can be.
    struct Row {
        // Cycle: a contradictory cycle, whose children are its stretches
        // (Piece) and its relations (Relation: `fiberUuid` / `otherUuid` and
        // their anchors in `arcFrom` / `arcTo`).
        enum class Kind { Constraint, Piece, Cycle, Relation };
        Kind kind = Kind::Constraint;
        // Index into the selected run's residuals, -1 for a stretch or a
        // covering piece.
        std::int64_t residual = -1;
        std::string fiberUuid, otherUuid;
        // A relation that is a map link.
        bool link = false;
        // A relation's crossing (ScaffoldEvent::crossing); empty for a link.
        std::string crossing;
        std::int64_t controlFrom = -1, controlTo = -1;
        // A segment's exact ends as control positions (3.42: 42 % of the way
        // from control point 3 to 4); -1 for a row that names whole spans.
        double positionFrom = -1, positionTo = -1;
        // The stretch's own arc range (voxels); NaN when the row names none,
        // which is a covering piece of a constraint.
        double arcFrom = std::numeric_limits<double>::quiet_NaN();
        double arcTo = std::numeric_limits<double>::quiet_NaN();
        // Sort keys of the crossings and violated columns.
        double reviewedShare = 0, violated = 0, signViolated = 0, continuationsBroken = 0;
        // Share of the stretch approved for geometry and for normals.
        std::array<double, 2> approvedShare{0., 0.};
        ScaffoldApprovalRow keys;
    };
    void rebuild();
    void applySelection();
    void activateRow(QTreeWidgetItem* item);
    // The row an item names, or null when the item is stale.
    [[nodiscard]] const Row* rowOf(const QTreeWidgetItem*) const;
    // What the row alone names.
    [[nodiscard]] ScaffoldHighlight ownHighlightOf(const QTreeWidgetItem*) const;
    bool eventFilter(QObject* watched, QEvent* event) override;
    // The residual a row names, when the row is a constraint of the selected
    // run; null for a stretch or a row of another run.
    [[nodiscard]] const vc::fiber_graph::ScaffoldStoredResidual* residualOf(const QTreeWidgetItem*) const;

    ScaffoldSolveController* _controller = nullptr;
    // What the list groups and ranks: the stretches the violated constraints
    // accuse, or the contradictory cycles of the solve's relations.
    // (ScaffoldCycleGoal: all of them, or the flat ones as the relations
    // state them or as the solve laid them out).
    enum class Strategy { Stretches, Cycles, StatedFlatCycles, SolvedFlatCycles };
    QComboBox* _strategyCombo = nullptr;
    QComboBox* _fadeCombo = nullptr;
    QComboBox* _orderCombo = nullptr;
    QComboBox* _componentCombo = nullptr;
    QTreeWidget* _tree = nullptr;
    QLabel* _summaryLabel = nullptr;
    // Errors of an approval attempt, kept apart from the summary so a
    // refusal does not erase the counts.
    QLabel* _errorLabel = nullptr;
    std::vector<Row> _rows;
    // The cycles last searched, for one run and goal.
    struct CycleSearch {
        std::string runUuid;
        int goal = -1;
        std::vector<vc::fiber_graph::ScaffoldCycle> cycles;
        std::vector<std::string> fibers;
        vc::fiber_graph::ScaffoldCycleReport report;
    };
    CycleSearch _cycleSearch;
    LabelLookup _labels;
    bool _rebuilding = false;
};

} // namespace vc3d::fiber_map
