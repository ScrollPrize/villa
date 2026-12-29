#pragma once
#include <vc_reader/catalog.hpp>

#include <QObject>
#include <QFutureWatcher>
#include <QPointer>
#include <array>
#include <atomic>
#include <memory>
#include <string>
#include <vector>

#include <vc_reader/cache.hpp>
#include "OpenDataResourceSelection.hpp"
#include "OpenDataSampleProject.hpp"

#include <functional>

class QAction;
class QDialog;
class QMenu;
class QMenuBar;
class StoreCommands;
class CWindow;
class Volume;
class VolumePkg;
struct VolumeAttachmentRequest;

namespace vc3d::opendata {

struct OpenDataSampleProjectResult;
class OpenDataCatalogWindow;
}

class MenuActionController : public QObject
{
    Q_OBJECT

public:
    static constexpr int kMaxRecentVolpkg = 10;

    explicit MenuActionController(CWindow* window);
    ~MenuActionController() override;

    void populateMenus(QMenuBar* menuBar);
    void updateRecentVolpkgList(const QString& path);
    void refreshRecentMenu();
    bool openVolpkgAt(const QString& path,
                      bool interactive = true,
                      QString* errorMessage = nullptr);
    void showOpenDataCatalog();
    bool isOpenDataCatalogVisible() const;
    // Prompts for a .vcobj (and a username unless a non-"anon" one is saved)
    // and attaches it beside the project; with `kind`, objects of that kind are
    // then kept in it. True once attached.
    bool attachStore(bool readOnly = false, const std::string& kind = {});
    // Asks for a vc_object_server endpoint and attaches its store beside the project.
    bool attachHostedStore();
    // With no project open, explains that `purpose` needs one and offers to
    // create or open one. True once a project is open.
    bool requireProject(const QString& purpose);
    // Author recorded on edits: the saved username, asked for until it is not "anon".
    // Empty means cancelled.
    QString objectStoreAuthor();
    // Collects a kind, a source folder and an optional volume binding, then ingests
    // it into the kind's store in the background (StoreImportController).
    void importIntoObjectStore();
    // Terminal outcome of an asynchronous Open Data sample open.
    struct OpenDataSampleOpenOutcome {
        bool success{false};
        QString error;                                       // set iff !success
        vc3d::opendata::OpenDataSampleProjectResult result;  // attach counters/messages
    };

    // Starts a catalog sample open without spinning a nested event loop and
    // returns immediately.
    //
    // Returns false (with *errorMessage) on synchronous precondition failure (no
    // window/state, or an open already in flight). Returns true once the background task started; exactly one GUI-thread
    // call to `onFinished` follows. `onProgress`, if set, is invoked on the GUI thread
    // with the same stream the interactive QProgressDialog consumes. `selection`
    // restricts the attached resources. This entry point is always non-interactive.
    bool startOpenDataSampleOpen(
        const vcr::catalog::OpenDataSample& sample,
        const vc3d::opendata::OpenDataResourceSelection& selection,
        std::function<void(const OpenDataSampleOpenOutcome&)> onFinished,
        std::function<void(const vc3d::opendata::OpenDataSampleDownloadProgress&)> onProgress = {},
        QString* errorMessage = nullptr);

    // True while any sample open is in flight.
    bool openDataSampleOpenInFlight() const;

    struct LasagnaManifestOutcome {
        bool success{false};
        bool alreadyAttached{false};
        // The project was replaced or closed while the manifest loaded; nothing was attached.
        bool projectReplaced{false};
        QString error;
        QString location;
        bool fiberInference{false};
        QStringList volumeIds;
        // Set when an Open Data volume of the dataset found no catalog to name
        // it: that location. Nothing was attached.
        QString catalogUnavailableLocation;
        // Why loading the catalog failed, when that was tried.
        QString catalogLoadError;
    };
    // Loads and validates a local or remote .lasagna.json manifest in the
    // background, as regular Lasagna data or as fiber inference (never inferred
    // from the location), then attaches it to the project open at the start if
    // it still is. False when an attachment is already loading or no project is open.
    // Open Data volumes of the dataset are named by `catalog`, by default the
    // project's or the cached one, else a refreshed cache, else a download.
    bool startLasagnaManifestAttachment(const QString& location, bool fiberInference,
                                        std::function<void(const LasagnaManifestOutcome&)> onFinished,
                                        QString* errorMessage = nullptr,
                                        std::shared_ptr<const vcr::catalog::OpenDataManifest> catalog = {});
    bool lasagnaManifestAttachmentInFlight() const { return _lasagnaAttachmentInFlight; }

    // Remove a project entry (volume, normal grid or Lasagna dataset) by
    // location, after asking.
    void detachEntryAt(const QString& location);
    // The same without asking: removes the entry (for everyone using the
    // project, or only you; VolumePkg::entryOwner) and refreshes the project's
    // volumes and views. False when no entry has `location`; throws when the
    // project cannot be saved.
    bool removeEntry(const QString& location);
    // Open Data: the sample's project store, made or refreshed from the catalog.
    void resetOpenDataProject();

public slots:
    void newProject();
    void newStore();
    void saveProjectAs();
    void attachVolume();
    void attachNormalGrid();
    void attachLasagnaManifest();
    void attachRemoteLasagnaManifest();
    void openVolpkg();
    void attachRemoteZarr();
    void showSettingsDialog();

private slots:
    void importUmbilicus();
    void removeUmbilicus();
    void setWindingDirection();
    void detachEntry();
    void openRecentVolpkg();
    void showAboutDialog();
    void showCommandPalette();
    void showKeybindings();
    void resetSegmentationViews();
    void toggleConsoleOutput();
    void toggleDrawBBox(bool enabled);
    void toggleCursorMirroring(bool enabled);
    void applyMeasurementOverlays();
    void surfaceFromSelection();
    void clearSelection();
    void beginRotateSurfaceTransform();
    void exitApplication();

signals:
    void growTrackPatchesFromMenuRequested();
    void openDataCatalogVisibilityChanged(bool visible);

private:
    // The Stores menu: the stores beside the project and the store each kind uses.
    void refreshStoresMenu();
    // Enables the Stores commands for the open project, for the menu and the
    // command palette alike.
    void updateStoreCommands();
    QStringList loadRecentPaths() const;
    void saveRecentPaths(const QStringList& paths);
    void ensureRecentActions();
    // Gives every menu action a stable id in the window's command catalog.
    void registerCommands();

    QStringList loadRecentRemoteUrls() const;
    void saveRecentRemoteUrls(const QStringList& urls);
    void updateRecentRemoteList(const QString& url);
    void showAttachRemoteZarrDialog(const QString& initialUrl);
    void attachRemoteZarrUrl(const QString& url);
    void beginLasagnaManifestAttachment(bool remote);
    // Attaches the loaded-catalog request; the GUI never waits on the network.
    void startRemoteZarrAttachment(VolumeAttachmentRequest request);
    // Attaches interactively; when no catalog names its Open Data volumes, loads
    // one in the background (with Retry) and attaches again, only if `expected`
    // (the project the first attempt started in) is still open.
    void runLasagnaManifestAttachment(const QString& location, bool fiberInference,
                                      std::shared_ptr<const vcr::catalog::OpenDataManifest> catalog = {},
                                      std::shared_ptr<VolumePkg> expected = {});
    void attachCatalogRepresentation(const vcr::catalog::OpenDataSample& sample,
                                     const vcr::catalog::OpenDataRepresentationRef& ref);
    // The rest of attachCatalogRepresentation, once the project has the catalog.
    void attachCatalogRepresentationTo(const std::shared_ptr<VolumePkg>& targetPackage,
                                       const vcr::catalog::OpenDataSample& sample,
                                       const vcr::catalog::OpenDataRepresentationRef& ref);
    struct LasagnaAttachTaskResult;
    // Interactive: prompts before replacing the open project and shows progress.
    bool openOpenDataSample(const vcr::catalog::OpenDataSample& sample,
                            const vc3d::opendata::OpenDataResourceSelection* selection = nullptr,
                            const vc3d::opendata::OpenDataNewProject* newProject = nullptr);
    // .cpp-local payload keeps the QtConcurrent result type out of this header.
    struct OpenDataOpenTaskResult;
    // Launches the QtConcurrent task without a nested event loop. Its watcher is
    // parented to this; completion and onFinished run on the GUI thread.
    void beginOpenDataSampleOpenTask(
        const vcr::catalog::OpenDataSample& sample,
        bool interactive,
        const vc3d::opendata::OpenDataResourceSelection* selection,
        std::function<void(const OpenDataSampleOpenOutcome&)> onFinished,
        std::function<void(const vc3d::opendata::OpenDataSampleDownloadProgress&)> onProgress,
        const vc3d::opendata::OpenDataNewProject* newProject = nullptr,
        std::shared_ptr<const vcr::catalog::OpenDataManifest> catalog = nullptr);
    // Epilogue run on the GUI thread once the open task finishes: setVpkg, UI
    // refresh, prefill, status message, and (interactive-only) message boxes.
    void finishOpenDataSampleOpen(OpenDataOpenTaskResult task,
                                  bool interactive,
                                  OpenDataSampleOpenOutcome* outcomeOut);
    void startOpenDataVolumePrefill(const std::shared_ptr<Volume>& volume);
    void cancelOpenDataVolumePrefills();
    QString promptLocation(const QString& title,
                           const QString& hint,
                           const QString& defaultDir,
                           const QStringList& localFilters,
                           bool acceptFiles,
                           bool acceptDirs,
                           bool startAtFile = false);

    CWindow* _window{nullptr};

    QMenu* _fileMenu{nullptr};
    QMenu* _editMenu{nullptr};
    QMenu* _viewMenu{nullptr};
    QMenu* _actionsMenu{nullptr};
    QMenu* _transformsMenu{nullptr};
    QMenu* _selectionMenu{nullptr};
    QMenu* _helpMenu{nullptr};
    QMenu* _recentMenu{nullptr};
    QMenu* _measurementMenu{nullptr};
    QMenu* _storesMenu{nullptr};
    StoreCommands* _storeCommands{nullptr};

    QAction* _newProjectAct{nullptr};
    QAction* _saveProjectAsAct{nullptr};
    QAction* _attachVolumeAct{nullptr};
    QAction* _attachNormalGridAct{nullptr};
    QAction* _importUmbilicusAct{nullptr};
    QAction* _removeUmbilicusAct{nullptr};
    QAction* _setWindingDirectionAct{nullptr};
    QAction* _attachLasagnaManifestAct{nullptr};
    QAction* _attachRemoteLasagnaManifestAct{nullptr};
    QAction* _detachEntryAct{nullptr};
    QAction* _openAct{nullptr};
    QAction* _attachRemoteZarrAct{nullptr};
    QAction* _openDataCatalogAct{nullptr};
    std::array<QAction*, kMaxRecentVolpkg> _recentActs{};
    QAction* _settingsAct{nullptr};
    QAction* _exitAct{nullptr};
    QAction* _commandPaletteAct{nullptr};
    QAction* _keybindsAct{nullptr};
    QAction* _aboutAct{nullptr};
    QAction* _resetViewsAct{nullptr};
    QAction* _showConsoleAct{nullptr};
    QAction* _drawBBoxAct{nullptr};
    QAction* _mirrorCursorAct{nullptr};
    QAction* _hudHistogramAct{nullptr};
    QAction* _hudLineProfileAct{nullptr};
    QAction* _hudDrawProfileAct{nullptr};
    QAction* _hudGridAct{nullptr};
    QAction* _hudLoupeAct{nullptr};
    QAction* _surfaceFromSelectionAct{nullptr};
    QAction* _selectionClearAct{nullptr};
    QAction* _rotateSurfaceAct{nullptr};
    QAction* _growTrackPatchesAct{nullptr};

    QPointer<QDialog> _keybindsDialog;
    QPointer<vc3d::opendata::OpenDataCatalogWindow> _openDataCatalogDialog;
    struct VolumePrefillResult : vcr::cache::PrefillResult {
        std::string volumeId;
        int level = 0;
        int physicalLevel = 5;
    };
    std::vector<QFutureWatcher<VolumePrefillResult>*> _openDataPrefillWatchers;
    std::vector<std::shared_ptr<std::atomic<bool>>> _openDataPrefillCancelFlags;
    std::shared_ptr<std::atomic<bool>> _openDataPrefillCancelFlag;
    // True from launch until the finished slot runs; prevents overlapping opens.
    bool _openDataSampleOpenInFlight{false};
    bool _lasagnaAttachmentInFlight{false};
};
