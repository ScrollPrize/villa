#include "MenuActionController.hpp"
#include "DataActivity.hpp"
#include <vc_object_store/objects/StoreReader.hpp>
#include <vc_reader/zarr.hpp>
#include "OpenedVolumes.hpp"
#include <vc_object_store/Uuid.hpp>

#include "ProjectResources.hpp"
#include "StoreImportController.hpp"
#include "VolumeAttachmentController.hpp"
#include "VCSettings.hpp"
#include "UnifiedBrowserDialog.hpp"
#include "OpenDataCatalogGate.hpp"
#include "OpenDataCatalogWindow.hpp"
#include "OpenDataLasagna.hpp"
#include "OpenDataNormalGrids.hpp"
#include "OpenDataSampleProject.hpp"
#include "ProjectCreationDefaults.hpp"
#include "CWindow.hpp"
#include "SurfaceCatalog.hpp"
#include "SurfacePanelController.hpp"
#include "ViewerManager.hpp"
#include "WrapAnnotationWidget.hpp"
#include "segmentation/SegmentationModule.hpp"
#include "volume_viewers/CVolumeViewerView.hpp"
#include "CommandLineToolRunner.hpp"
#include "SettingsDialog.hpp"
#include "segmentation/SegmentationModule.hpp"
#include "ui_VCMain.h"
#include "Keybinds.hpp"
#include "CommandCatalog.hpp"
#include "CommandPalette.hpp"
#include "StoreCommands.hpp"
#include "KeybindsSheet.hpp"
#include "LineAnnotationController.hpp"
#include "LineAnnotationFiberNaming.hpp"

#include "vc/core/types/Volume.hpp"
#include "vc/core/types/ProjectCreation.hpp"
#include "vc/core/types/VolumePkg.hpp"
#include "vc/core/Version.hpp"
#include "vc/core/util/Logging.hpp"
#include "vc/core/util/LoadJson.hpp"
#include <vc_object_store/objects/UmbilicusFile.hpp>
#include "BindCoordinatesPrompt.hpp"
#include <vc_object_store/objects/GeometryCoordinates.hpp>
#include <vc_object_store/store/GeometryViews.hpp>
#include <vc_object_store/geometry/Geometry.hpp>
#include <vc_object_store/Uuid.hpp>
#include <vc_object_store/objects/CatalogStore.hpp>
#include <vc_object_store/objects/Project.hpp>
#include <vc_object_store/objects/GeometryIngest.hpp>
#include <vc_object_store/objects/VolumeUmbilicus.hpp>
#include "vc/fiber_tracer/FiberTrace.hpp"
#include "vc/lasagna/Dataset.hpp"
#include "vc/lasagna/ProjectVolumes.hpp"

#include <QAction>
#include <QActionGroup>
#include <QApplication>
#include <QClipboard>
#include <QFutureWatcher>
#include <QInputDialog>
#include <QtConcurrent>
#include <QDateTime>
#include <QDesktopServices>
#include <QDialog>
#include <QFormLayout>
#include <QComboBox>
#include <QCheckBox>
#include <QDialogButtonBox>
#include <QDir>
#include <QEventLoop>
#include <QFileDialog>
#include <QFileInfo>
#include <QLabel>
#include <QLineEdit>
#include <QMainWindow>
#include <QMetaObject>
#include <QMdiArea>
#include <QMdiSubWindow>
#include <QMenu>
#include <QMenuBar>
#include <QMessageBox>
#include <QPointer>
#include <QProgressDialog>
#include <QSignalBlocker>
#include <QStringList>
#include <QSettings>
#include <QStyle>
#include <QTreeWidget>
#include <QTimer>
#include <QTreeWidgetItem>
#include <QUrl>
#include <QVBoxLayout>
#include <QHBoxLayout>
#include <QPushButton>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>
#include <filesystem>
#include <memory>
#include <unordered_map>
#include <vector>

namespace
{
constexpr int kMaxStoredRemoteUrls = 10;
} // namespace

// Kept local so the QtConcurrent result type does not leak into the header.
struct MenuActionController::OpenDataOpenTaskResult {
    std::shared_ptr<VolumePkg> pkg;
    vc3d::opendata::OpenDataSampleProjectResult result;
    QString error;
    QString sampleId;
    bool freshProject{false};
    bool reopened{false};
    // The first Open Data volume that needs the catalog, and why that could not be loaded.
    QString catalogUnavailableLocation;
    QString catalogLoadError;
};

struct MenuActionController::LasagnaAttachTaskResult {
    std::vector<VolumePkg::PreparedVolumeAttachment> volumes;
    QString error;
    QString catalogUnavailableLocation;
    // Why the catalog could not be loaded, when that was tried.
    QString catalogLoadError;
    // The catalog that named the dataset's Open Data volumes.
    std::shared_ptr<const vcr::catalog::OpenDataManifest> catalog;
};

MenuActionController::MenuActionController(CWindow* window)
    : QObject(window)
    , _window(window)
{
    _recentActs.fill(nullptr);
}

MenuActionController::~MenuActionController()
{
    cancelOpenDataVolumePrefills();
}

void MenuActionController::populateMenus(QMenuBar* menuBar)
{
    if (!menuBar || !_window) {
        return;
    }

    auto* qWindow = _window;

    // Create actions
    _newProjectAct = new QAction(QObject::tr("&New Project"), this);
    connect(_newProjectAct, &QAction::triggered, this, &MenuActionController::newProject);

    _saveProjectAsAct = new QAction(QObject::tr("Save Project &As..."), this);
    connect(_saveProjectAsAct, &QAction::triggered, this, &MenuActionController::saveProjectAs);

    _attachVolumeAct = new QAction(QObject::tr("Attach &Volume..."), this);
    connect(_attachVolumeAct, &QAction::triggered, this, &MenuActionController::attachVolume);


    _attachNormalGridAct = new QAction(QObject::tr("Attach &Normal Grid..."), this);
    connect(_attachNormalGridAct, &QAction::triggered, this, &MenuActionController::attachNormalGrid);

    _importUmbilicusAct = new QAction(QObject::tr("Import &Umbilicus..."), this);
    connect(_importUmbilicusAct, &QAction::triggered, this, &MenuActionController::importUmbilicus);

    _removeUmbilicusAct = new QAction(QObject::tr("Remove Um&bilicus"), this);
    connect(_removeUmbilicusAct, &QAction::triggered, this, &MenuActionController::removeUmbilicus);

    _setWindingDirectionAct = new QAction(QObject::tr("Set &Winding Direction..."), this);
    _setWindingDirectionAct->setToolTip(QObject::tr(
        "The scroll's winding direction in the reference volume, stored on its umbilicus. The open-data "
        "catalog's direction is stored there by itself; this sets it where the catalog gives none."));
    connect(_setWindingDirectionAct, &QAction::triggered, this, &MenuActionController::setWindingDirection);

    _attachLasagnaManifestAct = new QAction(QObject::tr("Attach Lasagna / Compound Dataset..."), this);
    connect(_attachLasagnaManifestAct, &QAction::triggered, this, &MenuActionController::attachLasagnaManifest);

    _attachRemoteLasagnaManifestAct = new QAction(QObject::tr("Attach Remote Lasagna / Compound Dataset..."), this);
    connect(_attachRemoteLasagnaManifestAct, &QAction::triggered, this, &MenuActionController::attachRemoteLasagnaManifest);

    _detachEntryAct = new QAction(QObject::tr("&Detach..."), this);
    connect(_detachEntryAct, &QAction::triggered, this, &MenuActionController::detachEntry);

    _openAct = new QAction(qWindow->style()->standardIcon(QStyle::SP_DialogOpenButton), QObject::tr("&Open Project..."), this);
    _openAct->setShortcut(vc3d::keybinds::sequenceFor(vc3d::keybinds::shortcuts::OpenVolpkg));
    connect(_openAct, &QAction::triggered, this, &MenuActionController::openVolpkg);

    _attachRemoteZarrAct = new QAction(QObject::tr("Attach Remote &Zarr..."), this);
    connect(_attachRemoteZarrAct, &QAction::triggered, this, &MenuActionController::attachRemoteZarr);

    _openDataCatalogAct = new QAction(QObject::tr("Open Data Catalog..."), this);
    connect(_openDataCatalogAct, &QAction::triggered, this, &MenuActionController::showOpenDataCatalog);

    _settingsAct = new QAction(QObject::tr("Settings"), this);
    connect(_settingsAct, &QAction::triggered, this, &MenuActionController::showSettingsDialog);

    _exitAct = new QAction(qWindow->style()->standardIcon(QStyle::SP_DialogCloseButton), QObject::tr("E&xit..."), this);
    connect(_exitAct, &QAction::triggered, this, &MenuActionController::exitApplication);

    _commandPaletteAct = new QAction(QObject::tr("Command &Palette..."), this);
    _commandPaletteAct->setShortcut(vc3d::keybinds::sequenceFor(vc3d::keybinds::shortcuts::CommandPalette));
    // Application-wide like the window's other keyboard shortcuts, so the
    // palette also opens from the workspaces and floating docks.
    _commandPaletteAct->setShortcutContext(Qt::ApplicationShortcut);
    connect(_commandPaletteAct, &QAction::triggered, this, &MenuActionController::showCommandPalette);

    _keybindsAct = new QAction(QObject::tr("&Keybinds"), this);
    connect(_keybindsAct, &QAction::triggered, this, &MenuActionController::showKeybindings);

    _aboutAct = new QAction(QObject::tr("&About..."), this);
    connect(_aboutAct, &QAction::triggered, this, &MenuActionController::showAboutDialog);

    _resetViewsAct = new QAction(QObject::tr("Reset Segmentation Views"), this);
    connect(_resetViewsAct, &QAction::triggered, this, &MenuActionController::resetSegmentationViews);

    _showConsoleAct = new QAction(QObject::tr("Show Console Output"), this);
    connect(_showConsoleAct, &QAction::triggered, this, &MenuActionController::toggleConsoleOutput);

    _drawBBoxAct = new QAction(QObject::tr("Draw BBox"), this);
    _drawBBoxAct->setCheckable(true);
    connect(_drawBBoxAct, &QAction::toggled, this, &MenuActionController::toggleDrawBBox);

    _mirrorCursorAct = new QAction(QObject::tr("Sync cursor across views"), this);
    _mirrorCursorAct->setCheckable(true);
    if (qWindow) {
        _mirrorCursorAct->setChecked(qWindow->segmentationCursorMirroringEnabled());
    }
    connect(_mirrorCursorAct, &QAction::toggled, this, &MenuActionController::toggleCursorMirroring);

    // Measurement overlays for the slice views, off by default each session.
    const auto makeHudAction = [this](const QString& text, const QString& tip) {
        auto* action = new QAction(text, this);
        action->setCheckable(true);
        action->setToolTip(tip);
        connect(action, &QAction::toggled, this, &MenuActionController::applyMeasurementOverlays);
        return action;
    };
    _hudHistogramAct = makeHudAction(
        QObject::tr("Histogram"),
        QObject::tr("Histogram of the gray values in each slice view, with 1st and 99th percentiles and the share clipped to black or white"));
    _hudLineProfileAct = makeHudAction(
        QObject::tr("Line Profile"),
        QObject::tr("Plots the 8-bit samples along the profile line, before the display window; peaks mark bright crossings such as papyrus layers. Draw the line with Draw Profile Line."));
    _hudDrawProfileAct = new QAction(QObject::tr("Draw Profile Line"), this);
    _hudDrawProfileAct->setToolTip(
        QObject::tr("The next left drag in a slice view draws the profile line (a click clears it, Escape cancels); other clicks stay with the active tool"));
    connect(_hudDrawProfileAct, &QAction::triggered, this, [] { ViewerManager::armFleetProfileLine(); });
    _hudGridAct = makeHudAction(
        QObject::tr("Coordinate Grid"),
        QObject::tr("Labeled lines at round volume coordinates on plane views"));
    _hudLoupeAct = makeHudAction(
        QObject::tr("Loupe"),
        QObject::tr("Magnified pixels under the cursor, with the value and volume position"));

    _surfaceFromSelectionAct = new QAction(QObject::tr("Surface from Selection"), this);
    connect(_surfaceFromSelectionAct, &QAction::triggered, this, &MenuActionController::surfaceFromSelection);

    _selectionClearAct = new QAction(QObject::tr("Clear"), this);
    connect(_selectionClearAct, &QAction::triggered, this, &MenuActionController::clearSelection);

    _rotateSurfaceAct = new QAction(QObject::tr("Rotate"), this);
    connect(_rotateSurfaceAct, &QAction::triggered, this, &MenuActionController::beginRotateSurfaceTransform);



    _growTrackPatchesAct = new QAction(QObject::tr("Grow Track Patches..."), this);
    connect(_growTrackPatchesAct, &QAction::triggered,
            this, &MenuActionController::growTrackPatchesFromMenuRequested);


    // Build menus
    _fileMenu = new QMenu(QObject::tr("&File"), qWindow);
    _fileMenu->addAction(_newProjectAct);
    _fileMenu->addAction(_openAct);
    _fileMenu->addAction(_saveProjectAsAct);
    _fileMenu->addSeparator();
    _fileMenu->addAction(_attachVolumeAct);
    _storesMenu = new QMenu(QObject::tr("&Stores"), _fileMenu);
    _fileMenu->addMenu(_storesMenu);
    // Owned by this controller, so they outlive each rebuild of the menu and
    // stay registered in the command palette.
    _storeCommands = new StoreCommands(
        {[this]() { attachStore(false); },
         [this]() { attachStore(true); },
         [this]() { attachHostedStore(); },
         [this]() { newStore(); },
         [this]() { importIntoObjectStore(); },
         [this]() { resetOpenDataProject(); }},
        this);
    connect(_storesMenu, &QMenu::aboutToShow, this, &MenuActionController::refreshStoresMenu);
    connect(qWindow->_state, &CState::vpkgChanged, this, [this]() { updateStoreCommands(); });
    refreshStoresMenu();
    connect(qWindow->_state, &CState::objectStoreObservationFailed, this,
        [qWindow](const QString& error) {
            qWarning().noquote() << error;
            qWindow->showStatusBarMessage(error, 15000);
        });
    _fileMenu->addAction(_attachNormalGridAct);
    _fileMenu->addAction(_importUmbilicusAct);
    _fileMenu->addAction(_removeUmbilicusAct);
    _fileMenu->addAction(_setWindingDirectionAct);
    // A direction the catalog gives and the store does not state is kept in
    // the store when the volume or its umbilicus appears, so nothing has to
    // look it up again.
    const auto keepWinding = [qWindow]() {
        try {
            if (const auto kept = vc3d::keepCatalogWindingDirection(*qWindow->_state))
                qWindow->showStatusBarMessage(
                    QObject::tr("Stored the winding direction %1 of volume %2 on its umbilicus (%3)")
                        .arg(kept->handedness.value_or(0))
                        .arg(QString::fromStdString(kept->volume), QString::fromStdString(kept->source)),
                    8000);
        } catch (const std::exception& problem) {
            qWarning().noquote() << "The catalog's winding direction could not be stored:" << problem.what();
        }
    };
    connect(qWindow->_state, &CState::volumeChanged, this, [keepWinding](auto, const auto&) { keepWinding(); });
    connect(qWindow->_state, &CState::umbilicusChanged, this, keepWinding);
    _fileMenu->addAction(_attachLasagnaManifestAct);
    _fileMenu->addAction(_attachRemoteLasagnaManifestAct);
    _fileMenu->addAction(_detachEntryAct);
    _fileMenu->addSeparator();
    _fileMenu->addAction(_attachRemoteZarrAct);
    _fileMenu->addAction(_openDataCatalogAct);

    _recentMenu = new QMenu(QObject::tr("Open &recent project"), _fileMenu);
    _recentMenu->setEnabled(false);
    _fileMenu->addMenu(_recentMenu);

    ensureRecentActions();

    _fileMenu->addSeparator();
    _fileMenu->addAction(_settingsAct);
    _fileMenu->addSeparator();
    _fileMenu->addAction(_exitAct);

    _editMenu = new QMenu(QObject::tr("&Edit"), qWindow);

    _viewMenu = new QMenu(QObject::tr("&View"), qWindow);
    qWindow->populateDockToggleMenu(_viewMenu);
    _viewMenu->addAction(_mirrorCursorAct);
    _measurementMenu = _viewMenu->addMenu(QObject::tr("Measurement Overlays"));
    _measurementMenu->setToolTipsVisible(true);
    _measurementMenu->addAction(_hudHistogramAct);
    _measurementMenu->addAction(_hudLineProfileAct);
    _measurementMenu->addAction(_hudDrawProfileAct);
    _measurementMenu->addAction(_hudGridAct);
    _measurementMenu->addAction(_hudLoupeAct);
    _viewMenu->addSeparator();
    _viewMenu->addAction(_resetViewsAct);
    _viewMenu->addSeparator();
    _viewMenu->addAction(_showConsoleAct);

    _actionsMenu = new QMenu(QObject::tr("&Actions"), qWindow);
    _actionsMenu->addAction(_drawBBoxAct);
    _actionsMenu->addSeparator();
    _actionsMenu->addSeparator();
    _actionsMenu->addAction(_growTrackPatchesAct);
    _actionsMenu->addSeparator();
    _transformsMenu = new QMenu(QObject::tr("&Transforms"), _actionsMenu);
    _transformsMenu->addAction(_rotateSurfaceAct);
    _actionsMenu->addMenu(_transformsMenu);

    _selectionMenu = new QMenu(QObject::tr("&Selection"), qWindow);
    _selectionMenu->addAction(_surfaceFromSelectionAct);
    _selectionMenu->addAction(_selectionClearAct);

    _helpMenu = new QMenu(QObject::tr("&Help"), qWindow);
    _helpMenu->addAction(_commandPaletteAct);
    _helpMenu->addAction(_keybindsAct);
    _helpMenu->addAction(_aboutAct);

    menuBar->addMenu(_fileMenu);
    menuBar->addMenu(_editMenu);
    menuBar->addMenu(_viewMenu);
    menuBar->addMenu(_actionsMenu);
    menuBar->addMenu(_selectionMenu);
    menuBar->addMenu(_helpMenu);

    // Keep the menu in step when an agent or script changes the overlays.
    if (_window->_viewerManager) {
        connect(_window->_viewerManager.get(), &ViewerManager::hudOptionsChanged, this,
                [this](const vc3d::hud::Options& options) {
                    const std::pair<QAction*, bool> actions[] = {
                        {_hudHistogramAct, options.histogram},
                        {_hudLineProfileAct, options.lineProfile},
                        {_hudGridAct, options.grid},
                        {_hudLoupeAct, options.loupe},
                    };
                    for (const auto& [action, on] : actions) {
                        if (action && action->isChecked() != on) {
                            QSignalBlocker blocker(action);
                            action->setChecked(on);
                        }
                    }
                });
    }

    registerCommands();
    refreshRecentMenu();
}

void MenuActionController::ensureRecentActions()
{
    if (!_recentMenu) {
        return;
    }

    for (auto& act : _recentActs) {
        if (!act) {
            act = new QAction(this);
            act->setVisible(false);
            connect(act, &QAction::triggered, this, &MenuActionController::openRecentVolpkg);
            _recentMenu->addAction(act);
        }
    }
}

QStringList MenuActionController::loadRecentPaths() const
{
    QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
    auto paths = settings.value(vc3d::settings::project::RECENT).toStringList();
    paths.removeIf([](const QString& path) { return !path.endsWith(".vcproj", Qt::CaseInsensitive); });
    return paths;
}

void MenuActionController::saveRecentPaths(const QStringList& paths)
{
    QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
    settings.setValue(vc3d::settings::project::RECENT, paths);
}

void MenuActionController::refreshRecentMenu()
{
    ensureRecentActions();

    QStringList files = loadRecentPaths();
    if (!files.isEmpty() && files.last().isEmpty()) {
        files.removeLast();
    }

    const int numRecentFiles = std::min(static_cast<int>(files.size()), kMaxRecentVolpkg);

    for (int i = 0; i < numRecentFiles; ++i) {
        QString fileName = QFileInfo(files[i]).fileName();
        fileName.replace("&", "&&");

        QString path = QFileInfo(files[i]).canonicalPath();
        if (path == ".") {
            path = QObject::tr("Directory not available!");
        } else {
            path.replace("&", "&&");
        }

        QString text = QObject::tr("&%1 | %2 (%3)").arg(i + 1).arg(fileName).arg(path);
        _recentActs[i]->setText(text);
        _recentActs[i]->setData(files[i]);
        _recentActs[i]->setVisible(true);
    }

    for (int j = numRecentFiles; j < kMaxRecentVolpkg; ++j) {
        if (_recentActs[j]) {
            _recentActs[j]->setVisible(false);
            _recentActs[j]->setData(QVariant());
        }
    }

    if (_recentMenu) {
        _recentMenu->setEnabled(numRecentFiles > 0);
    }
}

void MenuActionController::updateRecentVolpkgList(const QString& path)
{
    QStringList files = loadRecentPaths();
    const QString canonical = QFileInfo(path).absoluteFilePath();
    files.removeAll(canonical);
    files.prepend(canonical);
    while (files.size() > MAX_RECENT_VOLPKG) {
        files.removeLast();
    }
    saveRecentPaths(files);
    refreshRecentMenu();
}

void MenuActionController::openVolpkg()
{
    if (!_window) {
        return;
    }
    QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
    const auto file = QFileDialog::getOpenFileName(_window, QObject::tr("Open Project"),
        settings.value(vc3d::settings::project::DEFAULT_PATH).toString(),
        QObject::tr("Project (*.vcproj);;All files (*)"));
    if (file.isEmpty()) return;
    _window->OpenVolume(file);
    _window->UpdateView();
}

void MenuActionController::openRecentVolpkg()
{
    if (!_window) {
        return;
    }

    if (auto* action = qobject_cast<QAction*>(sender())) {
        const QString path = action->data().toString();
        if (!path.isEmpty()) {
            _window->OpenVolume(path);
            _window->UpdateView();
        }
    }
}

bool MenuActionController::openVolpkgAt(const QString& path,
                                        bool interactive,
                                        QString* errorMessage)
{
    if (!_window) {
        if (errorMessage) {
            *errorMessage = QObject::tr("Main window is not available.");
        }
        return false;
    }

    return _window->openVolumePackage(path, interactive, errorMessage);
}

// --- Remote recents management ---

QStringList MenuActionController::loadRecentRemoteUrls() const
{
    QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
    return settings.value(vc3d::settings::viewer::REMOTE_RECENT_URLS).toStringList();
}

void MenuActionController::saveRecentRemoteUrls(const QStringList& urls)
{
    QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
    settings.setValue(vc3d::settings::viewer::REMOTE_RECENT_URLS, urls);
}

void MenuActionController::updateRecentRemoteList(const QString& url)
{
    QStringList urls = loadRecentRemoteUrls();
    urls.removeAll(url);
    urls.prepend(url);
    while (urls.size() > kMaxStoredRemoteUrls) {
        urls.removeLast();
    }
    saveRecentRemoteUrls(urls);
}

void MenuActionController::attachRemoteZarr()
{
    const QStringList recentUrls = loadRecentRemoteUrls();
    showAttachRemoteZarrDialog(recentUrls.isEmpty() ? QString() : recentUrls.first());
}

void MenuActionController::showAttachRemoteZarrDialog(const QString& initialUrl)
{
    if (!_window) return;

    if (!_window->_state || !_window->_state->vpkg()) {
        QMessageBox::warning(_window,
                             QObject::tr("No Volume Package Loaded"),
                             QObject::tr("Open a volpkg before attaching a remote zarr."));
        return;
    }

    const auto url = promptLocation(
        QObject::tr("Attach Remote Zarr"),
        QObject::tr("Select a remote OME-Zarr root (http://, https://, s3://, sftp://)."),
        initialUrl.isEmpty() ? QStringLiteral("s3://") : initialUrl,
        {}, false, true);

    if (url.trimmed().isEmpty()) {
        return;
    }
    if (!vcr::zarr::isRemote(url.toStdString())) {
        QMessageBox::warning(_window, QObject::tr("Attach failed"),
            QObject::tr("Select a remote volume, or use Attach Volume for a local one."));
        return;
    }

    attachRemoteZarrUrl(url.trimmed());
}

void MenuActionController::showOpenDataCatalog()
{
    if (!_window) {
        return;
    }

    if (_openDataCatalogDialog) {
        _openDataCatalogDialog->show();
        _openDataCatalogDialog->raise();
        _openDataCatalogDialog->activateWindow();
        emit openDataCatalogVisibilityChanged(true);
        return;
    }

    auto* dialog = new vc3d::opendata::OpenDataCatalogWindow(_window);
    _openDataCatalogDialog = dialog;
    connect(dialog, &vc3d::opendata::OpenDataCatalogWindow::attachVolumeRequested,
            this, &MenuActionController::showAttachRemoteZarrDialog);
    dialog->setAttachRepresentationHandler(
        [this](const vcr::catalog::OpenDataSample& sample, const vcr::catalog::OpenDataRepresentationRef& ref) {
            attachCatalogRepresentation(sample, ref);
        });
    dialog->setOpenSampleHandler([this](const vcr::catalog::OpenDataSample& sample) {
        return openOpenDataSample(sample);
    });
    dialog->setCreateProjectHandler([this](const auto& sample, const auto& selection,
                                           const auto& project) {
        return openOpenDataSample(sample, &selection, &project);
    });
    dialog->setRefreshSampleHandler([this](const vcr::catalog::OpenDataSample& sample) -> QString {
        if (!_window || !_window->_state) return tr("No viewer state.");
        QApplication::setOverrideCursor(Qt::WaitCursor);
        try {
            auto& state = *_window->_state;
            const auto project = state.sampleStore();
            if (!project || vc3d::opendata::openDataProjectSample(*state.vpkg()) != sample.id) {
                QApplication::restoreOverrideCursor();
                return tr("Open the project of %1 to refresh it; its volumes are refreshed when it is opened.")
                    .arg(QString::fromStdString(sample.id));
            }
            const auto report = vc::objects::refreshCatalog(*state.objectStoreSession(), *project, sample);
            QApplication::restoreOverrideCursor();
            return tr("%1: %2 surfaces, %3 new, %4 updated, %5 refetched, %6 locally edited surfaces preserved.")
                .arg(QString::fromStdString(sample.id)).arg(report.surfaces).arg(report.added)
                .arg(report.updated).arg(report.stale).arg(report.preserved);
        } catch (const std::exception& e) {
            QApplication::restoreOverrideCursor();
            return tr("Refreshing %1 failed: %2").arg(QString::fromStdString(sample.id), QString::fromUtf8(e.what()));
        }
    });
    dialog->setAttribute(Qt::WA_DeleteOnClose);
    connect(dialog, &QDialog::finished, this, [this]() {
        emit openDataCatalogVisibilityChanged(false);
    });
    connect(dialog, &QDialog::finished, dialog, &QObject::deleteLater);
    connect(dialog, &QObject::destroyed, this, [this]() {
        _openDataCatalogDialog = nullptr;
        emit openDataCatalogVisibilityChanged(false);
    });
    dialog->show();
    dialog->raise();
    dialog->activateWindow();
    emit openDataCatalogVisibilityChanged(true);
}

void MenuActionController::resetOpenDataProject()
{
    auto original = _window->_state->vpkg();
    if (!original || !original->writable() || _openDataSampleOpenInFlight) return;
    const auto sampleId = vc3d::opendata::openDataProjectSample(*original);
    const auto catalog = vcr::catalog::cachedManifest(vcr::catalog::catalogCacheFile(std::string(vcr::catalog::kDefaultManifestUrl)));
    const auto* sample = sampleId && catalog ? catalog->findSample(*sampleId) : nullptr;
    if (!sample) {
        QMessageBox::warning(_window, tr("Reset to Open Data"), tr("The catalog no longer lists this sample."));
        return;
    }
    if (QMessageBox::question(_window, tr("Reset to Open Data"),
        tr("Restore the sample's resources and select a fresh store? Existing stores and their objects will be kept.")) != QMessageBox::Yes) return;
    if (_window->_state->prepareStoreSwitch && !_window->_state->prepareStoreSwitch()) return;
    struct ResetResult { std::shared_ptr<VolumePkg> package; QString error; };
    const auto staging = original->directory() / (original->path().stem().string() + "-reset-" + vc::objects::util::newUuid() + ".vcproj");
    const auto name = original->name();
    const auto options = CState::storeOpenOptions(CState::storeAuthor(), false);
    const auto cache = vc3d::remoteCachePathFs();
    auto* progress = new QProgressDialog(tr("Preparing a fresh sample store..."), {}, 0, 0, _window);
    progress->setWindowModality(Qt::WindowModal);
    progress->setCancelButton(nullptr);
    progress->show();
    auto* watcher = new QFutureWatcher<ResetResult>(this);
    _openDataSampleOpenInFlight = true;
    connect(watcher, &QFutureWatcher<ResetResult>::finished, this, [this, watcher, progress, original, staging, catalog]() {
        auto result = watcher->result();
        watcher->deleteLater();
        progress->close();
        progress->deleteLater();
        _openDataSampleOpenInFlight = false;
        try {
            if (!result.error.isEmpty()) throw std::runtime_error(result.error.toStdString());
            if (_window->_state->vpkg() != original) throw std::runtime_error("The active project changed during reset");
            if (_window->_state->prepareStoreSwitch && !_window->_state->prepareStoreSwitch()) throw std::runtime_error("Pending edits prevented reset");
            _window->_state->savePointCollections();
            auto data = result.package->document().data();
            for (const auto& store : original->document().data().at("stores")) data["stores"].push_back(store);
            original->document().replace(std::move(data));
            // The catalog that lists the sample names its volumes.
            auto package = VolumePkg::open(original->path(), {.catalog = catalog});
            if (!_window->CloseVolume()) throw std::runtime_error("Pending edits prevented reset");
            const QString unopened = vc3d::opendata::unopenedOpenDataVolumesMessage(*package);
            _window->_state->setVpkg(std::move(package));
            _window->refreshCurrentVolumePackageUi();
            if (!unopened.isEmpty())
                QMessageBox::warning(_window, tr("Open Data volumes not opened"), unopened);
        } catch (const std::exception& error) {
            QMessageBox::warning(_window, tr("Reset failed"), QString::fromUtf8(error.what()));
        }
        std::error_code ignored;
        std::filesystem::remove(staging, ignored);
    });
    watcher->setFuture(QtConcurrent::run([staging, name, sample = *sample, options, cache]() {
        ResetResult result;
        try {
            vc3d::opendata::createSampleProjectFiles(staging, sample, name, options);
            const auto document = vc::project::ProjectDocument::load(staging);
            auto session = std::make_shared<vc::objects::ObjectStoreSession>();
            const auto store = session->attach(document.resolve(document.data().at("stores")[0].at("location")), options);
            result.package = vc3d::opendata::createOpenDataSampleProject(session, staging, store, sample, cache);
        } catch (const std::exception& error) { result.error = QString::fromUtf8(error.what()); }
        return result;
    }));
}

bool MenuActionController::isOpenDataCatalogVisible() const
{
    return _openDataCatalogDialog && _openDataCatalogDialog->isVisible();
}

bool MenuActionController::openOpenDataSample(const vcr::catalog::OpenDataSample& sample,
                                             const vc3d::opendata::OpenDataResourceSelection* selection,
                                             const vc3d::opendata::OpenDataNewProject* newProject)
{
    if (!_window || !_window->_state) {
        return false;
    }

    if (newProject && _window->_state->vpkg()) {
        const auto current = QString::fromStdString(_window->_state->vpkg()->path().string());
        const auto destination = QString::fromStdString(newProject->path.string());
        if (!current.isEmpty() && QFileInfo(current).canonicalFilePath() ==
                                  QFileInfo(destination).canonicalFilePath() &&
            QFileInfo::exists(destination)) {
            QMessageBox::warning(_window, QObject::tr("Create Project"),
                QObject::tr("Choose a different file from the currently open project."));
            return false;
        }
    }

    // Create and Open already explicitly confirms the project switch.
    if (!newProject && _window->_state->vpkg()) {
        QMessageBox prompt(_window);
        prompt.setWindowTitle(QObject::tr("Open Project"));
        prompt.setText(QObject::tr("Open sample %1?").arg(QString::fromStdString(sample.id)));
        prompt.setInformativeText(
            QObject::tr("This will close the current project and open the selected project. "
                        "The current project file will not be overwritten."));
        auto* openButton = prompt.addButton(QObject::tr("Open Project"), QMessageBox::AcceptRole);
        prompt.addButton(QMessageBox::Cancel);
        prompt.setDefaultButton(openButton);
        prompt.exec();

        if (prompt.clickedButton() != openButton) {
            return false;
        }
    }

    // Do not interleave CloseVolume/setVpkg from overlapping opens. Only this
    // interactive wrapper waits through a nested event loop.
    if (_openDataSampleOpenInFlight) {
        QMessageBox::warning(_window, QObject::tr("Open Data Sample"),
            QObject::tr("Another Open Data sample is still opening."));
        return false;
    }

    OpenDataSampleOpenOutcome outcome;
    QEventLoop loop;
    beginOpenDataSampleOpenTask(
        sample, /*interactive=*/true, selection,
        [&outcome, &loop](const OpenDataSampleOpenOutcome& o) {
            outcome = o;
            loop.quit();
        },
        {}, newProject);
    loop.exec(QEventLoop::ExcludeUserInputEvents);
    return outcome.success;
}

bool MenuActionController::startOpenDataSampleOpen(
    const vcr::catalog::OpenDataSample& sample,
    const vc3d::opendata::OpenDataResourceSelection& selection,
    std::function<void(const OpenDataSampleOpenOutcome&)> onFinished,
    std::function<void(const vc3d::opendata::OpenDataSampleDownloadProgress&)> onProgress,
    QString* errorMessage)
{
    if (!_window || !_window->_state) {
        if (errorMessage) *errorMessage = QObject::tr("No application window available.");
        return false;
    }
    if (_openDataSampleOpenInFlight) {
        if (errorMessage)
            *errorMessage = QObject::tr("An Open Data sample open is already in progress.");
        return false;
    }

    // This entry point is always non-interactive. Completion is delivered
    // through onFinished on the GUI thread.
    beginOpenDataSampleOpenTask(sample, /*interactive=*/false, &selection,
                                std::move(onFinished), std::move(onProgress));
    return true;
}

bool MenuActionController::openDataSampleOpenInFlight() const
{
    return _openDataSampleOpenInFlight;
}

void MenuActionController::beginOpenDataSampleOpenTask(
    const vcr::catalog::OpenDataSample& sample,
    bool interactive,
    const vc3d::opendata::OpenDataResourceSelection* selection,
    std::function<void(const OpenDataSampleOpenOutcome&)> onFinished,
    std::function<void(const vc3d::opendata::OpenDataSampleDownloadProgress&)> onProgress,
    const vc3d::opendata::OpenDataNewProject* newProject,
    vc3d::opendata::CatalogPtr catalog)
{
    const QString cacheDir = vc3d::remoteCachePath();
    const vcr::catalog::OpenDataSample sampleCopy = sample;
    const auto projectCopy = newProject
        ? std::make_optional(*newProject) : std::nullopt;
    // Copy the selection by value so the worker thread never dereferences a
    // caller-owned pointer; a null selection means attach everything.
    const bool hasSelection = selection != nullptr;
    const vc3d::opendata::OpenDataResourceSelection selectionCopy =
        selection ? *selection : vc3d::opendata::OpenDataResourceSelection{};
    // Prepare edits now and check again before switching. Keep the old project
    // open while the sample is prepared, including when preparation fails.
    if (_window && _window->_state->prepareStoreSwitch && !_window->_state->prepareStoreSwitch()) {
        if (interactive)
            QMessageBox::warning(_window, QObject::tr("Open Data Sample"),
                QObject::tr("Pending edits prevented the project switch."));
        if (onFinished) QMetaObject::invokeMethod(this, [onFinished = std::move(onFinished)]() {
            OpenDataSampleOpenOutcome outcome;
            outcome.success = false;
            outcome.error = QObject::tr("Pending edits prevented the project switch.");
            onFinished(outcome);
        }, Qt::QueuedConnection);
        return;
    }

    // Create the project and its sample store, then populate them in the worker.
    const auto author = interactive ? objectStoreAuthor() : CState::storeAuthor();
    const auto projectPath = newProject ? newProject->path
                                        : vc3d::opendata::sampleProjectPath(vc3d::projectsDirectory().toStdString(), sample);
    const auto projectName = newProject ? newProject->name : (sample.id.empty() ? std::string("Open Data Sample") : sample.id);
    const bool populateProject = !std::filesystem::exists(projectPath);
    QString setupError;
    if (author.isEmpty()) {
        setupError = QObject::tr("A username is required to open the sample.");
    } else {
        try {
            if (newProject && std::filesystem::exists(projectPath))
                throw std::runtime_error(projectPath.string() + " already exists.");
            if (!std::filesystem::exists(projectPath))
                vc3d::opendata::createSampleProjectFiles(projectPath, sample, projectName,
                                                         CState::storeOpenOptions(author, false));

        } catch (const std::exception& error) {
            setupError = QString::fromUtf8(error.what());
        }
    }
    if (!setupError.isEmpty()) {
        // The worker's failures are reported by finishOpenDataSampleOpen; these
        // happen before it starts, and the interactive caller only sees a bool.
        if (interactive)
            QMessageBox::warning(_window, QObject::tr("Open Data Sample"),
                QObject::tr("Could not create the project for %1:\n\n%2")
                    .arg(QString::fromStdString(sample.id), setupError));
        if (onFinished) {
            QMetaObject::invokeMethod(this, [onFinished = std::move(onFinished), setupError]() {
                OpenDataSampleOpenOutcome outcome;
                outcome.success = false;
                outcome.error = setupError;
                onFinished(outcome);
            }, Qt::QueuedConnection);
        }
        return;
    }

    QPointer<QProgressDialog> progressDialog;
    if (interactive) {
        auto* dialog = new QProgressDialog(
            QObject::tr("Preparing catalog resources..."),
            QString(),
            0,
            0,
            _window);
        dialog->setWindowTitle(QObject::tr("Open Data Sample"));
        dialog->setCancelButton(nullptr);
        dialog->setWindowModality(Qt::WindowModal);
        dialog->setMinimumDuration(0);
        dialog->setAutoClose(false);
        dialog->setAutoReset(false);
        dialog->show();
        progressDialog = dialog;
    }

    // Forward one progress stream to the optional dialog and callback. Both
    // updates are marshalled to the GUI thread and guarded for object lifetime.
    QPointer<MenuActionController> self(this);
    auto progressCallback =
        [progressDialog, self, onProgress](
            const vc3d::opendata::OpenDataSampleDownloadProgress& progress) {
            if (onProgress) {
                QMetaObject::invokeMethod(
                    qApp,
                    [self, onProgress, progress]() {
                        if (self && onProgress) {
                            onProgress(progress);
                        }
                    },
                    Qt::QueuedConnection);
            }
            if (!progressDialog) {
                return;
            }
            QMetaObject::invokeMethod(
                progressDialog.data(),
                [progressDialog, progress]() {
                    if (!progressDialog) {
                        return;
                    }
                    const QString status = QString::fromStdString(progress.status);
                    const bool resolvingVolumes =
                        status == QStringLiteral("resolving-volumes");
                    const bool projectReady =
                        status == QStringLiteral("project-ready");
                    const QString label = resolvingVolumes
                        ? QObject::tr("Opening remote volumes in parallel...")
                        : projectReady
                        ? QObject::tr("Open-data project is ready.")
                        : QObject::tr("Preparing catalog resources...");
                    if (projectReady) {
                        progressDialog->setRange(0, 1);
                        progressDialog->setValue(1);
                    } else {
                        progressDialog->setRange(0, 0);
                    }
                    progressDialog->setLabelText(label);
                },
                Qt::QueuedConnection);
        };

    // The parented watcher completes on the GUI thread without a nested event
    // loop. QtConcurrent cannot interrupt this task; destruction simply
    // disconnects and discards a late result.
    auto* watcher = new QFutureWatcher<OpenDataOpenTaskResult>(this);
    connect(watcher,
            &QFutureWatcher<OpenDataOpenTaskResult>::finished,
            this,
            [this, watcher, progressDialog, interactive, sampleCopy, onProgress,
             openProject = _window ? _window->_state->vpkg() : nullptr,
             onFinished = std::move(onFinished)]() mutable {
                OpenDataOpenTaskResult task = watcher->result();
                if (progressDialog) {
                    progressDialog->close();
                    progressDialog->deleteLater();
                }
                watcher->deleteLater();
                if (interactive && !task.catalogUnavailableLocation.isEmpty()) {
                    // Nothing was switched yet. Retry loads the catalog and opens the
                    // project again; Cancel keeps the open one. In flight until answered.
                    vc3d::opendata::requestOpenDataCatalog(
                        this, _window, QObject::tr("Open Data Sample"),
                        {task.catalogUnavailableLocation.toStdString()}, nullptr, task.catalogLoadError,
                        [this, sampleCopy, onProgress, openProject, error = task.error,
                         onFinished = std::move(onFinished)](std::optional<vc3d::opendata::CatalogPtr> loaded) mutable {
                            _openDataSampleOpenInFlight = false;
                            const bool replaced = !_window || _window->_state->vpkg() != openProject;
                            if (loaded && *loaded && !replaced) {
                                beginOpenDataSampleOpenTask(sampleCopy, true, nullptr, std::move(onFinished),
                                                            onProgress, nullptr, *loaded);
                                return;
                            }
                            OpenDataSampleOpenOutcome outcome;
                            outcome.success = false;
                            outcome.error = loaded && replaced
                                ? QObject::tr("The open project changed while the catalog was loading.") : error;
                            if (loaded && replaced)
                                QMessageBox::warning(_window, QObject::tr("Open Data Sample"), outcome.error);
                            if (onFinished) onFinished(outcome);
                        });
                    return;
                }
                _openDataSampleOpenInFlight = false;

                OpenDataSampleOpenOutcome outcome;
                finishOpenDataSampleOpen(std::move(task), interactive, &outcome);
                if (onFinished) {
                    onFinished(outcome);
                }
            });

    _openDataSampleOpenInFlight = true;
    watcher->setFuture(QtConcurrent::run(
        [sampleCopy, cacheDir, progressCallback, hasSelection, selectionCopy, projectCopy, projectPath, populateProject, catalog = std::move(catalog),
         options = CState::storeOpenOptions(author, false)]() mutable {
            OpenDataOpenTaskResult taskResult;
            taskResult.freshProject = projectCopy.has_value();
            taskResult.reopened = !populateProject;
            taskResult.sampleId = QString::fromStdString(sampleCopy.id);
            try {
                if (populateProject) {
                    // Preparation must not publish attachment events to the current workspace.
                    auto session = std::make_shared<vc::objects::ObjectStoreSession>();
                    const auto document = vc::project::ProjectDocument::load(projectPath);
                    const auto sampleStoreId = document.data().at("open_data").at("store");
                    const auto& stores = document.data().at("stores");
                    const auto reference = std::find_if(stores.begin(), stores.end(), [&](const auto& store) { return store.at("id") == sampleStoreId; });
                    if (reference == stores.end()) throw std::runtime_error("Sample store reference is missing");
                    const auto attachment = session->attach(document.resolve(reference->at("location")), options);
                    taskResult.pkg = vc3d::opendata::createOpenDataSampleProject(
                        session, projectPath, attachment, sampleCopy, cacheDir.toStdString(),
                        &taskResult.result, progressCallback, hasSelection ? &selectionCopy : nullptr);
                } else {
                    // Open Data volumes open once the catalog names them: the given one, else
                    // the cached one, else a download. The ones a loaded catalog cannot name
                    // stay unopened and are reported; without a catalog the project is not opened.
                    auto opened = vc3d::opendata::openProjectWithCatalog(projectPath, std::move(catalog));
                    taskResult.pkg = std::move(opened.pkg);
                    taskResult.catalogUnavailableLocation = opened.catalogUnavailableLocation;
                    taskResult.catalogLoadError = opened.catalogLoadError;
                    if (!taskResult.pkg)
                        taskResult.error = QObject::tr("The Open Data catalog could not be loaded: %1")
                                               .arg(opened.catalogLoadError);
                }
            } catch (const std::exception& e) {
                taskResult.error = QString::fromUtf8(e.what());
            } catch (...) {
                taskResult.error = QObject::tr("Unknown error while opening open-data sample.");
            }
            return taskResult;
        }));
}

void MenuActionController::finishOpenDataSampleOpen(OpenDataOpenTaskResult task,
                                                    bool interactive,
                                                    OpenDataSampleOpenOutcome* outcomeOut)
{
    const QString sampleId = task.sampleId;
    if (!task.error.isEmpty()) {
        if (interactive) {
            QMessageBox::warning(
                _window,
                QObject::tr("Open Data Sample"),
                QObject::tr("Failed to open sample %1:\n\n%2")
                    .arg(sampleId, task.error));
        }
        if (outcomeOut) {
            outcomeOut->success = false;
            outcomeOut->error = task.error;
        }
        return;
    }

    vc3d::opendata::OpenDataSampleProjectResult result = std::move(task.result);

    auto pkg = std::move(task.pkg);
    if (!pkg) {
        const QString msg =
            QObject::tr("Failed to create sample project for %1.").arg(sampleId);
        if (interactive) {
            QMessageBox::warning(
                _window, QObject::tr("Open Data Sample"), msg);
        }
        if (outcomeOut) {
            outcomeOut->success = false;
            outcomeOut->error = msg;
        }
        return;
    }

    // Same gate as CWindow::OpenVolume(): sessions end — finalized and saved —
    // while their own package is still the active one, or the switch does not
    // happen.
    if (_window && _window->_state->prepareStoreSwitch &&
        !_window->_state->prepareStoreSwitch()) {
        const QString msg = QObject::tr(
            "Open line annotation sessions could not be closed; the project "
            "was not switched.");
        if (outcomeOut) {
            outcomeOut->success = false;
            outcomeOut->error = msg;
        }
        return;
    }

    if (_window && _window->_state) {
        // The full close, not a bare setVpkg: another project may have been
        // opened while the sample fetch ran (nothing blocks OpenVolume()
        // during it), and replacing its package directly would skip the
        // segmentation-editing teardown CloseVolume() performs and leave its
        // active surface alive beside this sample's package. With nothing
        // open, CloseVolume() is a no-op.
        cancelOpenDataVolumePrefills();
        if (!_window->CloseVolume()) {
            if (outcomeOut) {
                outcomeOut->success = false;
                outcomeOut->error = tr("Pending edits prevented closing the current project");
            }
            return;
        }
        _window->_state->setVpkg(pkg);
    }
    if (!pkg->path().empty()) {
        updateRecentVolpkgList(QString::fromStdString(pkg->path().string()));
    }

    if (_window) {
        _window->refreshCurrentVolumePackageUi(
            QString::fromStdString(result.preferredVolumeId.empty() ? pkg->currentVolumeId() : result.preferredVolumeId));
        _window->UpdateView();
    }
    startOpenDataVolumePrefill(
        _window && _window->_state ? _window->_state->currentVolume() : nullptr);
    QString message = QObject::tr("Sample %1: attached %2 of %3 supported volume entries.")
                          .arg(sampleId)
                          .arg(result.attachedVolumeEntries)
                          .arg(result.supportedVolumes);
    if (task.reopened) message = tr("Opened sample %1.").arg(sampleId);
    // Open Data volumes the catalog could not name stay unopened: each is named.
    int unopened = 0;
    for (const auto& item : pkg->unopenedOpenDataVolumes()) {
        ++unopened;
        if (std::find(result.messages.begin(), result.messages.end(), item.message) == result.messages.end())
            result.messages.push_back(item.message);
    }
    if (unopened > 0)
        message += tr(" %1 Open Data volume(s) not opened.").arg(unopened);
    if (_window && _window->statusBar()) {
        _window->showStatusBarMessage(message, 7000);
    }

    if (interactive &&
        ((!task.freshProject && !task.reopened && result.supportedVolumes == 0) ||
         result.failedVolumes > 0 || unopened > 0)) {
        QString details;
        for (const auto& item : result.messages) {
            if (!details.isEmpty()) {
                details += QLatin1Char('\n');
            }
            details += QString::fromStdString(item);
        }
        QMessageBox::information(
            _window,
            QObject::tr("Open Data Sample"),
            details.isEmpty() ? message : message + QObject::tr("\n\n%1").arg(details));
    }

    if (outcomeOut) {
        outcomeOut->success = true;
        outcomeOut->result = std::move(result);
    }
}

void MenuActionController::startOpenDataVolumePrefill(const std::shared_ptr<Volume>& volume)
{
    constexpr int physicalPrefillLevel = 5;
    const int logicalPrefillLevel = volume
        ? physicalPrefillLevel - volume->baseScaleLevel()
        : -1;
    if (!volume || !volume->isRemote() || logicalPrefillLevel < 0) {
        return;
    }
    try {
        if (!_window->_state->openedVolumes()->pyramid(*volume).has(logicalPrefillLevel))
            return;
    } catch (const std::exception&) {
        return;  // the volume's viewers report what cannot be opened
    }
    if (volume->remoteCacheRoot().empty()) {
        return;
    }

    auto cancelFlag = std::make_shared<std::atomic<bool>>(false);
    _openDataPrefillCancelFlag = cancelFlag;
    auto* watcher = new QFutureWatcher<VolumePrefillResult>(this);
    _openDataPrefillWatchers.push_back(watcher);
    _openDataPrefillCancelFlags.push_back(cancelFlag);

    const QString volumeId = QString::fromStdString(volume->id());
    connect(watcher,
            &QFutureWatcher<VolumePrefillResult>::finished,
            this,
            [this, watcher, cancelFlag, volumeId]() {
                VolumePrefillResult result;
                // A canceled QFuture has no stored result. Check cancellation
                // before result() when a stale finished signal arrives.
                if (watcher->isCanceled()) {
                    result.status = VolumePrefillResult::Status::Cancelled;
                    result.volumeId = volumeId.toStdString();
                    result.message = "cancelled before completion";
                } else {
                    try {
                        result = watcher->result();
                    } catch (const std::exception& e) {
                        result.status = VolumePrefillResult::Status::Failed;
                        result.volumeId = volumeId.toStdString();
                        result.message = e.what();
                    } catch (...) {
                        result.status = VolumePrefillResult::Status::Failed;
                        result.volumeId = volumeId.toStdString();
                        result.message = "unknown error";
                    }
                }

                _openDataPrefillWatchers.erase(
                    std::remove(_openDataPrefillWatchers.begin(),
                                _openDataPrefillWatchers.end(),
                                watcher),
                    _openDataPrefillWatchers.end());
                _openDataPrefillCancelFlags.erase(
                    std::remove(_openDataPrefillCancelFlags.begin(),
                                _openDataPrefillCancelFlags.end(),
                                cancelFlag),
                    _openDataPrefillCancelFlags.end());
                if (_openDataPrefillCancelFlag == cancelFlag) {
                    _openDataPrefillCancelFlag.reset();
                }
                watcher->deleteLater();

                if (!_window) {
                    return;
                }

                using Status = VolumePrefillResult::Status;
                switch (result.status) {
                case Status::Completed:
                    if (result.fetchedChunks > 0) {
                        _window->showStatusBarMessage(
                            QObject::tr("Cached remote volume %1 physical /%2 (logical /%3): %4 chunks fetched.")
                                .arg(QString::fromStdString(result.volumeId))
                                .arg(result.physicalLevel)
                                .arg(result.level)
                                .arg(result.fetchedChunks),
                            7000);
                    }
                    Logger()->info(
                        "Open-data volume prefill completed for {} level {}: {} chunks (data={}, empty={}, fetched={})",
                        result.volumeId,
                        result.level,
                        result.totalChunks,
                        result.dataChunks,
                        result.emptyChunks,
                        result.fetchedChunks);
                    break;
                case Status::Failed:
                    _window->showStatusBarMessage(
                        QObject::tr("Remote volume %1 level /%2 cache failed: %3")
                            .arg(QString::fromStdString(result.volumeId))
                            .arg(result.level)
                            .arg(QString::fromStdString(result.message)),
                        9000);
                    Logger()->warn(
                        "Open-data volume prefill failed for {} level {}: {}",
                        result.volumeId,
                        result.level,
                        result.message);
                    break;
                case Status::Cancelled:
                    Logger()->info(
                        "Open-data volume prefill cancelled for {} level {} after {}/{} chunks",
                        result.volumeId,
                        result.level,
                        result.resolvedChunks,
                        result.totalChunks);
                    break;
                }
            });

    watcher->setFuture(QtConcurrent::run([volume, cancelFlag, logicalPrefillLevel]() {
        VolumePrefillResult result;
        result.volumeId = volume->id();
        result.level = logicalPrefillLevel;
        result.physicalLevel = volume->baseScaleLevel() + logicalPrefillLevel;
        try {
            // Populate disk only; opening without a memory cache keeps the level
            // from displacing chunks the viewers are using.
            auto options = volume->uncachedSourceOpenOptions();
            options.activity = vc3d::dataActivity().raw;  // its downloads show as raw data
            auto opened = vcr::zarr::openPyramidLevel(
                volume->sourceLocation(), result.physicalLevel, options);
            static_cast<vcr::cache::PrefillResult&>(result) =
                vcr::cache::prefill(*opened.array, cancelFlag.get());
        } catch (const std::exception& e) {
            result.status = VolumePrefillResult::Status::Failed;
            result.message = e.what();
        }
        return result;
    }));
}

void MenuActionController::cancelOpenDataVolumePrefills()
{
    if (_openDataPrefillCancelFlag) {
        _openDataPrefillCancelFlag->store(true, std::memory_order_release);
    }
    for (const auto& cancelFlag : _openDataPrefillCancelFlags) {
        if (cancelFlag) {
            cancelFlag->store(true, std::memory_order_release);
        }
    }
    for (auto* watcher : _openDataPrefillWatchers) {
        if (watcher) {
            watcher->cancel();
        }
    }
}

void MenuActionController::attachRemoteZarrUrl(const QString& url)
{
    auto* attachment = _window
        ? _window->_volumeAttachmentController.get()
        : nullptr;
    if (!attachment) {
        QMessageBox::warning(
            _window,
            QObject::tr("Attach Remote Zarr"),
            QObject::tr("Volume attachment is unavailable."));
        return;
    }

    VolumeAttachmentRequest request;
    QString error;
    if (!attachment->prepare(
            url,
            {},
            &request,
            &error)) {
        if (!error.isEmpty()) {
            QMessageBox::warning(
                _window, QObject::tr("Attach Remote Zarr"), error);
        }
        return;
    }
    request.selection = VolumeAttachmentSelection::SelectAttached;
    // An Open Data volume needs the catalog: loaded in the background when it is
    // not cached, with Retry when that fails. Cancel leaves it unopened.
    if (_attachRemoteZarrAct)
        _attachRemoteZarrAct->setEnabled(false);
    const auto targetPackage = _window->_state->vpkg();
    const std::vector<std::string> locations{request.location.toStdString()};
    auto projectCatalog = request.catalog;
    QPointer<MenuActionController> self(this);
    vc3d::opendata::requestOpenDataCatalog(
        this, _window, QObject::tr("Attach Remote Zarr"), locations, std::move(projectCatalog), {},
        [self, targetPackage, request = std::move(request)](std::optional<vc3d::opendata::CatalogPtr> catalog) mutable {
            if (!self)
                return;
            if (!catalog) {
                if (self->_attachRemoteZarrAct)
                    self->_attachRemoteZarrAct->setEnabled(true);
                return;
            }
            if (!self->_window || !self->_window->_state || self->_window->_state->vpkg() != targetPackage) {
                if (self->_attachRemoteZarrAct)
                    self->_attachRemoteZarrAct->setEnabled(true);
                QMessageBox::warning(
                    self->_window, QObject::tr("Attach Remote Zarr"),
                    QObject::tr("The open project changed while the Open Data catalog was loading; %1 was not attached.")
                        .arg(request.location));
                return;
            }
            request.catalog = std::move(*catalog);
            self->startRemoteZarrAttachment(std::move(request));
        });
}

void MenuActionController::startRemoteZarrAttachment(VolumeAttachmentRequest request)
{
    auto* attachment = _window
        ? _window->_volumeAttachmentController.get()
        : nullptr;
    if (!attachment) {
        if (_attachRemoteZarrAct)
            _attachRemoteZarrAct->setEnabled(true);
        return;
    }
    QString error;
    const QString persistedLocator = request.location;
    if (_attachRemoteZarrAct) {
        _attachRemoteZarrAct->setEnabled(false);
    }
    if (_window->statusBar()) {
        _window->showStatusBarMessage(QObject::tr("Attaching remote zarr..."));
    }

    QPointer<MenuActionController> self(this);
    const bool started = attachment->start(
        std::move(request),
        [self, persistedLocator](const VolumeAttachmentOutcome& outcome) {
            if (!self)
                return;
            if (self->_attachRemoteZarrAct)
                self->_attachRemoteZarrAct->setEnabled(true);

            if (outcome.success) {
                self->updateRecentRemoteList(persistedLocator);
                if (self->_window && self->_window->statusBar()) {
                    self->_window->showStatusBarMessage(
                        outcome.alreadyAttached
                            ? QObject::tr("Remote zarr is already attached: %1")
                                  .arg(outcome.volumeId)
                            : QObject::tr("Attached remote zarr: %1")
                                  .arg(outcome.volumeId),
                        5000);
                }
                return;
            }

            QMessageBox::critical(
                self->_window,
                QObject::tr("Attach Remote Zarr Error"),
                QObject::tr("Failed to attach remote zarr:\n%1")
                    .arg(outcome.error));
        },
        &error);
    if (!started) {
        if (_attachRemoteZarrAct) {
            _attachRemoteZarrAct->setEnabled(true);
        }
        QMessageBox::warning(
            _window, QObject::tr("Attach Remote Zarr"), error);
    }
}

namespace
{

} // namespace

void MenuActionController::showSettingsDialog()
{
    if (!_window) {
        return;
    }

    auto* dialog = new SettingsDialog(_window);
    dialog->exec();

    QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
    const bool resetViewOnSurfaceChange =
        settings.value(vc3d::settings::viewer::RESET_VIEW_ON_SURFACE_CHANGE,
                       vc3d::settings::viewer::RESET_VIEW_ON_SURFACE_CHANGE_DEFAULT).toBool();
    const bool showPlaneLines =
        settings.value(vc3d::settings::viewer::SHOW_PLANE_INTERSECTION_LINES,
                       vc3d::settings::viewer::SHOW_PLANE_INTERSECTION_LINES_DEFAULT).toBool();
    if (_window->_viewerManager) {
        _window->_viewerManager->forEachBaseViewer([showPlaneLines](VolumeViewerBase* viewer) {
            if (viewer) {
                viewer->setPlaneIntersectionLinesVisible(showPlaneLines);
                // Re-read viewer settings so changes made in the dialog take effect immediately.
                viewer->reloadPerfSettings();
                viewer->renderVisible();
            }
        });
    }
    _window->onMoveOnSurfaceChangedToggled(resetViewOnSurfaceChange);

    if (_window->_viewerManager) {
        const int intersectionOpacity =
            settings.value(vc3d::settings::viewer::INTERSECTION_OPACITY,
                           vc3d::settings::viewer::INTERSECTION_OPACITY_DEFAULT).toInt();
        _window->_viewerManager->setIntersectionOpacity(
            std::clamp(static_cast<float>(intersectionOpacity) / 100.0f, 0.0f, 1.0f));
    }
    _window->onAxisOverlayOpacityChanged(
        settings.value(vc3d::settings::viewer::AXIS_OVERLAY_OPACITY,
                       vc3d::settings::viewer::AXIS_OVERLAY_OPACITY_DEFAULT).toInt());

    CState::applySurfaceGeometryCacheSettings();

    dialog->deleteLater();
}

void MenuActionController::showAboutDialog()
{
    if (!_window) {
        return;
    }
    const QString repoShortHash = QString::fromStdString(ProjectInfo::RepositoryShortHash());
    QString commitText = repoShortHash;
    if (commitText.isEmpty() || commitText.compare("Untracked", Qt::CaseInsensitive) == 0) {
        commitText = QStringLiteral("unknown");
    }
    QMessageBox::information(
        _window,
        QObject::tr("About VC3D - Volume Cartographer 3D"),
        QObject::tr("Vesuvius Challenge Team\n\n"
                    "code: https://github.com/ScrollPrize/villa\n\n"
                    "discord: https://discord.com/channels/1079907749569237093/1243576621722767412\n\n"
                    "Commit: %1")
            .arg(commitText));
}

void MenuActionController::registerCommands()
{
    CommandCatalog* catalog = _window ? _window->commandCatalog() : nullptr;
    if (!catalog) {
        return;
    }

    const QString file = QObject::tr("File");
    catalog->add(QStringLiteral("new_project"), _newProjectAct, file);
    catalog->add(QString::fromUtf8(vc3d::keybinds::shortcuts::OpenVolpkg.id), _openAct, file);
    catalog->add(QStringLiteral("save_project_as"), _saveProjectAsAct, file);
    catalog->add(QStringLiteral("attach_volume"), _attachVolumeAct, file);
    if (_storeCommands) {
        _storeCommands->registerCommands(*catalog, QObject::tr("Stores"));
    }
    catalog->add(QStringLiteral("attach_normal_grid"), _attachNormalGridAct, file);
    catalog->add(QStringLiteral("import_umbilicus"), _importUmbilicusAct, file);
    catalog->add(QStringLiteral("remove_umbilicus"), _removeUmbilicusAct, file);
    catalog->add(QStringLiteral("attach_lasagna_manifest"), _attachLasagnaManifestAct, file);
    catalog->add(QStringLiteral("attach_remote_lasagna_manifest"), _attachRemoteLasagnaManifestAct, file);
    catalog->add(QStringLiteral("detach_entry"), _detachEntryAct, file);
    catalog->add(QStringLiteral("attach_remote_zarr"), _attachRemoteZarrAct, file);
    catalog->add(QStringLiteral("open_data_catalog"), _openDataCatalogAct, file);
    catalog->add(QStringLiteral("settings"), _settingsAct, file);
    catalog->add(QStringLiteral("exit"), _exitAct, file);

    const QString view = QObject::tr("View");
    catalog->add(QStringLiteral("sync_cursor"), _mirrorCursorAct, view);
    catalog->add(QStringLiteral("reset_segmentation_views"), _resetViewsAct, view);
    catalog->add(QStringLiteral("show_console_output"), _showConsoleAct, view);
    catalog->add(QStringLiteral("hud_histogram"), _hudHistogramAct, view);
    catalog->add(QStringLiteral("hud_line_profile"), _hudLineProfileAct, view);
    catalog->add(QStringLiteral("hud_draw_profile_line"), _hudDrawProfileAct, view);
    catalog->add(QStringLiteral("hud_coordinate_grid"), _hudGridAct, view);
    catalog->add(QStringLiteral("hud_loupe"), _hudLoupeAct, view);

    const QString actions = QObject::tr("Actions");
    catalog->add(QStringLiteral("draw_bbox"), _drawBBoxAct, actions);
    catalog->add(QStringLiteral("grow_track_patches"), _growTrackPatchesAct, actions);
    catalog->add(QStringLiteral("rotate_surface"), _rotateSurfaceAct, QObject::tr("Transforms"));

    const QString selection = QObject::tr("Selection");
    catalog->add(QStringLiteral("surface_from_selection"), _surfaceFromSelectionAct, selection);
    catalog->add(QStringLiteral("clear_selection"), _selectionClearAct, selection);

    const QString help = QObject::tr("Help");
    catalog->add(QString::fromUtf8(vc3d::keybinds::shortcuts::CommandPalette.id), _commandPaletteAct, help);
    catalog->add(QStringLiteral("keybinds"), _keybindsAct, help);
    catalog->add(QStringLiteral("about"), _aboutAct, help);
}

void MenuActionController::showCommandPalette()
{
    if (_window) {
        updateStoreCommands();
        CommandPalette::open(_window->commandCatalog(), vc3d::settingsFilePath(), _window);
    }
}

void MenuActionController::showKeybindings()
{
    if (!_window) {
        return;
    }

    if (_keybindsDialog) {
        _keybindsDialog->raise();
        _keybindsDialog->activateWindow();
        return;
    }

    _keybindsDialog = new KeybindsSheet(_window->commandCatalog(), _window);
    _keybindsDialog->setAttribute(Qt::WA_DeleteOnClose);
    _keybindsDialog->show();
    _keybindsDialog->raise();
    _keybindsDialog->activateWindow();
}

void MenuActionController::exitApplication()
{
    if (_window) {
        _window->close();
    }
}

void MenuActionController::resetSegmentationViews()
{
    if (!_window) {
        return;
    }

    _window->resetSegmentationViews();
}

void MenuActionController::toggleConsoleOutput()
{
    if (!_window) {
        return;
    }

    if (_window->_cmdRunner) {
        _window->_cmdRunner->showConsoleOutput();
    } else {
        QMessageBox::information(_window, QObject::tr("Console Output"),
                                 QObject::tr("No command line tool has been run yet. The console will be available after running a tool."));
    }
}

void MenuActionController::toggleDrawBBox(bool enabled)
{
    if (!_window || !_window->_viewerManager) {
        return;
    }

    _window->_viewerManager->forEachBaseViewer([this, enabled](VolumeViewerBase* viewer) {
        if (viewer && viewer->surfName() == "segmentation") {
            viewer->setBBoxMode(enabled);
            if (_window->statusBar()) {
                _window->showStatusBarMessage(enabled ? QObject::tr("BBox mode active: drag on Surface view")
                                                         : QObject::tr("BBox mode off"),
                                                  3000);
            }
        }
    });
}

void MenuActionController::applyMeasurementOverlays()
{
    // Same scope as viewer.set_hud: every manager's viewers, keeping the grid step.
    vc3d::hud::Options options = ViewerManager::fleetHudOptions();
    options.histogram = _hudHistogramAct && _hudHistogramAct->isChecked();
    options.lineProfile = _hudLineProfileAct && _hudLineProfileAct->isChecked();
    options.grid = _hudGridAct && _hudGridAct->isChecked();
    options.loupe = _hudLoupeAct && _hudLoupeAct->isChecked();
    ViewerManager::setFleetHudOptions(options);
}

void MenuActionController::toggleCursorMirroring(bool enabled)
{
    if (!_window) {
        return;
    }
    _window->setSegmentationCursorMirroring(enabled);
}

void MenuActionController::surfaceFromSelection()
{
    if (!_window || !_window->_viewerManager || !_window->_surfacePanel || !_window->_surfaceCatalog) {
        return;
    }

    VolumeViewerBase* segViewer = _window->segmentationBaseViewer();

    if (!segViewer) {
        _window->showStatusBarMessage(QObject::tr("No Surface viewer found"), 3000);
        return;
    }

    auto sels = segViewer->selections();
    if (sels.empty()) {
        _window->showStatusBarMessage(QObject::tr("No selections to convert"), 3000);
        return;
    }

    const auto& opened = _window->_surfacePanel->opened();
    if (!opened || opened->surface->id != _window->_state->activeSurfaceId()) {
        _window->showStatusBarMessage(QObject::tr("Select a segmentation first"), 3000);
        return;
    }
    const auto sourceUuid = opened->surface->id;
    const auto* row = _window->_surfaceCatalog->row(sourceUuid);
    const std::string sourceName = row && !row->record.name.empty() ? row->record.name : sourceUuid;

    int idx = 1;
    int created = 0;
    QString ts = QDateTime::currentDateTime().toString("yyyyMMdd_HHmmss");
    for (const auto& pr : sels) {
        const QRectF& rect = pr.first;
        std::unique_ptr<QuadSurface> filtered(segViewer->makeBBoxFilteredSurfaceFromSceneRect(rect));
        if (!filtered) {
            continue;
        }

        const std::string name = sourceName + "_sel_" + ts.toStdString() + "_" + std::to_string(idx++);
        const vc::objects::SurfaceProvenance provenance{
            "vc3d-surface-from-selection",
            {{"scene_rect", {rect.x(), rect.y(), rect.width(), rect.height()}}},
            {sourceUuid}};
        try {
            _window->_surfaceCatalog->create(*filtered, name, provenance);
            created++;
        } catch (const std::exception& e) {
            _window->showStatusBarMessage(QObject::tr("Failed to save selection: ") + e.what(), 5000);
        }
    }

    _window->showStatusBarMessage(created > 0
        ? QObject::tr("Created %1 surface(s) from selection").arg(created)
        : QObject::tr("No surfaces created from selection"), created > 0 ? 5000 : 3000);
}

void MenuActionController::clearSelection()
{
    if (!_window) {
        return;
    }

    VolumeViewerBase* segViewer = _window->segmentationBaseViewer();
    if (!segViewer) {
        _window->showStatusBarMessage(QObject::tr("No Surface viewer found"), 3000);
        return;
    }

    segViewer->clearSelections();
    _window->showStatusBarMessage(QObject::tr("Selections cleared"), 2000);
}

void MenuActionController::beginRotateSurfaceTransform()
{
    if (!_window || !_window->_surfaceRotationOverlay) {
        return;
    }

    auto activeSurface = _window->_state ? _window->_state->activeSurface().lock() : nullptr;
    if (!activeSurface) {
        activeSurface = _window->_state
            ? std::dynamic_pointer_cast<QuadSurface>(_window->_state->surface("segmentation"))
            : nullptr;
    }
    if (!activeSurface) {
        QMessageBox::information(_window,
                                 QObject::tr("Rotate Surface"),
                                 QObject::tr("Select a segmentation surface before rotating."));
        return;
    }
    // Rotate shows an unsaved preview: an edit session's autosave would publish it outside Apply.
    if (_window->_segmentationModule && _window->_segmentationModule->editingEnabled()) {
        QMessageBox::information(_window,
                                 QObject::tr("Rotate Surface"),
                                 QObject::tr("Turn off segmentation editing before rotating the segment."));
        return;
    }
    // Rotation saves back to the store the surface was opened from.
    QString error;
    if (_window->_surfacePanel && !_window->_surfacePanel->prepareSurfaceEditing(activeSurface->id, &error)) {
        QMessageBox::information(_window, QObject::tr("Rotate Surface"), error);
        return;
    }

    _window->_surfaceRotationOverlay->beginRotate();
    if (_window->statusBar()) {
        _window->showStatusBarMessage(QObject::tr("Surface rotation active"), 3000);
    }
}

void MenuActionController::newProject()
{
    QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
    auto file = QFileDialog::getSaveFileName(_window, tr("New Project"),
        QDir(vc3d::defaultNewProjectDirectory(settings)).filePath("untitled.vcproj"), tr("Project (*.vcproj)"), nullptr, QFileDialog::DontConfirmOverwrite);
    if (file.isEmpty()) return;
    if (QFileInfo(file).suffix().isEmpty()) file += ".vcproj";
    if (QFileInfo::exists(file)) { QMessageBox::warning(_window, tr("New Project"), tr("Project already exists.")); return; }
    QMessageBox choice(QMessageBox::Question, tr("Project Store"), tr("Choose the first store for this project."), QMessageBox::Cancel, _window);
    auto* existing = choice.addButton(tr("Use Existing Store..."), QMessageBox::AcceptRole);
    auto* create = choice.addButton(tr("Create New Store..."), QMessageBox::AcceptRole);
    choice.exec();
    const bool makeStore = choice.clickedButton() == create;
    if (!makeStore && choice.clickedButton() != existing) return;
    auto suggested = std::filesystem::path(file.toStdString());
    suggested.replace_extension(".vcobj");
    QString store = makeStore
        ? QFileDialog::getSaveFileName(_window, tr("New Store"), QString::fromStdString(suggested.string()), tr("Object store (*.vcobj)"), nullptr, QFileDialog::DontConfirmOverwrite)
        : QFileDialog::getOpenFileName(_window, tr("Existing Store"), QFileInfo(file).absolutePath(), tr("Object store (*.vcobj)"));
    if (store.isEmpty()) return;
    if (QFileInfo(store).suffix().isEmpty()) store += ".vcobj";
    const auto author = objectStoreAuthor();
    if (author.isEmpty()) return;
    try {
        vc::project::createProject(file.toStdString(), QFileInfo(file).completeBaseName().toStdString(),
            {makeStore ? vc::project::StoreChoice::Mode::New : vc::project::StoreChoice::Mode::Existing,
             store.toStdString(), !QFileInfo(store).isWritable()},
            CState::storeOpenOptions(author, false));
    } catch (const std::exception& error) {
        QMessageBox::warning(_window, tr("New Project failed"), QString::fromUtf8(error.what()));
        return;
    }
    settings.setValue(vc3d::settings::project::DEFAULT_PATH, QFileInfo(file).absolutePath());
    openVolpkgAt(file);
}

void MenuActionController::newStore()
{
    if (!requireProject(tr("Creating a store"))) return;
    auto file = QFileDialog::getSaveFileName(_window, tr("New Store"), _window->_state->projectDirectory(), tr("Object store (*.vcobj)"), nullptr, QFileDialog::DontConfirmOverwrite);
    if (file.isEmpty()) return;
    if (QFileInfo(file).suffix().isEmpty()) file += ".vcobj";
    bool created = false;
    try {
        { auto store = vc::objects::ObjectStore::create(file.toStdString(), CState::storeOpenOptions(CState::storeAuthor(), false)); created = true; }
        _window->_state->attachStore(file.toStdString(), CState::storeAuthor());
    } catch (const std::exception& error) {
        if (created) { std::error_code ignored; std::filesystem::remove(file.toStdString(), ignored); }
        QMessageBox::warning(_window, tr("New Store failed"), QString::fromUtf8(error.what()));
    }
}

void MenuActionController::saveProjectAs()
{
    auto& state = *_window->_state;
    if (!state.vpkg()) return;
    auto file = QFileDialog::getSaveFileName(_window, tr("Save Project As"), state.projectDirectory(), tr("Project (*.vcproj)"), nullptr, QFileDialog::DontConfirmOverwrite);
    if (file.isEmpty()) return;
    if (QFileInfo(file).suffix().isEmpty()) file += ".vcproj";
    try {
        if (state.prepareStoreSwitch && !state.prepareStoreSwitch()) return;
        state.savePointCollections();
        state.vpkg()->document().saveAs(file.toStdString());
        _window->openVolumePackage(file, true, nullptr, QString::fromStdString(state.currentVolumeId()));
    } catch (const std::exception& error) {
        QMessageBox::warning(_window, tr("Save failed"), QString::fromUtf8(error.what()));
    }
}

QString MenuActionController::promptLocation(const QString& title,
                                             const QString& hint,
                                             const QString& defaultDir,
                                             const QStringList& localFilters,
                                             bool acceptFiles,
                                             bool acceptDirs,
                                             bool startAtFile)
{
    UnifiedBrowserDialog dlg(_window);
    dlg.setWindowTitle(title);
    dlg.setHint(hint);
    dlg.setLocalNameFilters(localFilters);
    dlg.setAcceptsFiles(acceptFiles);
    dlg.setAcceptsDirs(acceptDirs);
    dlg.setStartUri(defaultDir, startAtFile);
    if (dlg.exec() != QDialog::Accepted) return {};
    QString uri = dlg.selectedUri();
    if (uri.startsWith(QLatin1String("file:"), Qt::CaseInsensitive)) {
        const QUrl localUrl(uri);
        if (localUrl.isLocalFile()) {
            QString localPath = QDir::fromNativeSeparators(localUrl.toLocalFile());
            while (localPath.size() > 1 && localPath.endsWith('/') &&
                   !QDir(localPath).isRoot()) {
                localPath.chop(1);
            }
            return localPath;
        }
    }
    const int schemeSep = uri.indexOf("://");
    const int minLen = (schemeSep < 0) ? 1 : schemeSep + 4;
    while (uri.size() > minLen && uri.endsWith('/')) uri.chop(1);
    return uri;
}


void MenuActionController::attachVolume()
{
    if (!_window || !_window->_state || !_window->_state->vpkg()) {
        QMessageBox::information(_window, QObject::tr("No project"), QObject::tr("Open or create a project first."));
        return;
    }
    QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
    auto loc = promptLocation(QObject::tr("Attach Volume"),
                              QObject::tr("Pick a zarr volume or a folder of zarrs (local or s3://, https://, sftp://)."),
                              settings.value(vc3d::settings::project::DEFAULT_PATH).toString(),
                              {}, false, true);
    if (loc.isEmpty()) return;
    const auto err = vc::project::validateLocation(vc::project::Category::Volumes, loc.toStdString());
    if (!err.empty()) {
        QMessageBox::warning(_window, QObject::tr("Attach failed"),
            QObject::tr("Not a valid volume location:\n\n%1").arg(QString::fromStdString(err)));
        return;
    }
    bool ok = false;
    QString tagsStr = QInputDialog::getText(_window, QObject::tr("Attach Volume"),
        QObject::tr("Tags (comma-separated, optional):"),
        QLineEdit::Normal, QString(), &ok);
    if (!ok) return;
    std::vector<std::string> tags;
    for (const auto& t : tagsStr.split(',', Qt::SkipEmptyParts)) {
        const auto trimmed = t.trimmed().toStdString();
        if (!trimmed.empty()) tags.push_back(trimmed);
    }
    // An Open Data volume is added only once the catalog names it: loaded in the
    // background when needed, with Retry on failure. Cancel adds nothing.
    const auto targetPackage = _window->_state->vpkg();
    const std::string location = loc.toStdString();
    QPointer<MenuActionController> self(this);
    vc3d::opendata::requestOpenDataCatalog(
        this, _window, QObject::tr("Attach Volume"), {location},
        targetPackage->catalog(), {},
        [self, targetPackage, location, loc, tags = std::move(tags)](std::optional<vc3d::opendata::CatalogPtr> catalog) mutable {
            if (!self || !catalog) return;
            auto* window = self->_window;
            if (!window || !window->_state || window->_state->vpkg() != targetPackage) {
                QMessageBox::warning(window, QObject::tr("Attach failed"),
                    QObject::tr("The open project changed while the Open Data catalog was loading; %1 was not attached.").arg(loc));
                return;
            }
            if (vc::project::isOpenDataBucketLocation(location)) {
                // A catalog without the entry names the URL; the project keeps its own.
                try {
                    vc::project::requireCatalogEntry(catalog->get(), location);
                    targetPackage->adoptCatalog(*catalog);
                } catch (const std::exception& error) {
                    QMessageBox::warning(window, QObject::tr("Attach failed"), QString::fromUtf8(error.what()));
                    return;
                }
            }
            bool changed = false;
            try { changed = targetPackage->addVolumeEntry(location, std::move(tags)); }
            catch (const vc::project::CatalogLookupError& error) {
                QMessageBox::warning(window, QObject::tr("Attach failed"), QString::fromUtf8(error.what()));
                return;
            }
            catch (const std::exception& error) {
                QMessageBox::warning(window, QObject::tr("Project save failed"), QString::fromUtf8(error.what()));
                return;
            }
            if (!changed) {
                QMessageBox::warning(window, QObject::tr("Attach failed"), QObject::tr("Could not add volume (already attached?)"));
                return;
            }
            window->refreshCurrentVolumePackageUi();
        });
}

void MenuActionController::attachNormalGrid()
{
    if (!_window || !_window->_state || !_window->_state->vpkg()) {
        QMessageBox::information(_window, QObject::tr("No project"), QObject::tr("Open or create a project first."));
        return;
    }
    QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
    auto loc = promptLocation(QObject::tr("Attach Normal Grid"),
                              QObject::tr("Pick a normal_grids root (xy/xz/yz subdirs)."),
                              settings.value(vc3d::settings::project::DEFAULT_PATH).toString(),
                              {}, false, true);
    if (loc.isEmpty()) return;
    const auto err = vc::project::validateLocation(vc::project::Category::NormalGrids, loc.toStdString());
    if (!err.empty()) {
        QMessageBox::warning(_window, QObject::tr("Attach failed"),
            QObject::tr("Not a valid normal-grid location:\n\n%1").arg(QString::fromStdString(err)));
        return;
    }
    bool changed = false;
    try { changed = _window->_state->vpkg()->addNormalGridEntry(loc.toStdString()); }
    catch (const std::exception& error) {
        QMessageBox::warning(_window, tr("Project save failed"), QString::fromUtf8(error.what()));
        return;
    }
    if (!changed) {
        QMessageBox::warning(_window, QObject::tr("Attach failed"), QObject::tr("Could not add normal grid (already attached?)"));
        return;
    }
    _window->refreshCurrentVolumePackageUi();
}

void MenuActionController::importUmbilicus()
{
    auto& state = *_window->_state;
    const auto volume = state.currentVolume();
    if (!state.storeFor("umbilicus") || !volume || !state.vpkg()) {
        QMessageBox::information(_window, QObject::tr("Import Umbilicus"),
            QObject::tr("Open a project and a volume first."));
        return;
    }
    const auto file = QFileDialog::getOpenFileName(
        _window, QObject::tr("Import Umbilicus"),
        QString::fromStdString(state.vpkg()->directory().string()),
        QObject::tr("Umbilicus (*.json *.txt *.csv)"));
    if (file.isEmpty()) return;

    vc3d::UmbilicusImportPlan plan;
    try {
        plan = vc3d::planUmbilicusImport(state, std::filesystem::path(file.toStdString()));
    } catch (const std::exception& e) {
        QMessageBox::warning(_window, QObject::tr("Import failed"),
            QObject::tr("%1 is not a valid umbilicus file:\n\n%2").arg(file, QString::fromUtf8(e.what())));
        return;
    }
    const auto& binding = plan.binding;
    if (binding.refusal) {
        QMessageBox::warning(_window, QObject::tr("Import failed"),
            QObject::tr("%1 does not fit volume %2: %3")
                .arg(QFileInfo(file).fileName(), QString::fromStdString(volume->id()), QString::fromStdString(*binding.refusal)));
        return;
    }
    // An inferred frame is offered for confirmation, and a file stating
    // nothing asks, like an unbound fiber.
    double storedUnitsPerVoxel = binding.storedUnitsPerVoxel.value_or(1.0);
    if (binding.confirm) {
        const QString reason = binding.storedUnitsPerVoxel
            ? QObject::tr("Inferred from the points: %1").arg(QString::fromStdString(binding.frame))
            : QObject::tr("The file states no frame.");
        const auto entered = vc3d::promptStoredUnitsPerVoxel(
            _window, QObject::tr("Bind Umbilicus Coordinates"), QStringLiteral("umbilicus"), *volume,
            {{"file", QFileInfo(file).fileName().toStdString()}}, reason, binding.storedUnitsPerVoxel);
        if (!entered) return;
        storedUnitsPerVoxel = *entered;
    }

    if (plan.replaces &&
        QMessageBox::question(_window, QObject::tr("Import Umbilicus"),
            QObject::tr("Volume %1 already has an umbilicus. Replace it?").arg(QString::fromStdString(plan.target.volume)))
            != QMessageBox::Yes)
        return;

    try {
        vc3d::importUmbilicus(state, plan, storedUnitsPerVoxel);
    } catch (const std::exception& e) {
        QMessageBox::warning(_window, QObject::tr("Import failed"), QString::fromUtf8(e.what()));
        return;
    }
    _window->showStatusBarMessage(
        QObject::tr("Imported umbilicus %1 for volume %2").arg(QFileInfo(file).fileName(), QString::fromStdString(volume->id())), 5000);
}

void MenuActionController::removeUmbilicus()
{
    auto& state = *_window->_state;
    const auto umbilici = vc3d::annotationUmbilici(state);
    if (!umbilici) {
        QMessageBox::information(_window, QObject::tr("Remove Umbilicus"),
            QObject::tr("Open a project and a volume first."));
        return;
    }
    if (umbilici->uuids.empty()) {
        QMessageBox::information(_window, QObject::tr("Remove Umbilicus"),
            QObject::tr("Volume %1 has no umbilicus.").arg(QString::fromStdString(umbilici->volume)));
        return;
    }
    vc3d::retireUmbilici(state, *umbilici);
    _window->showStatusBarMessage(
        QObject::tr("Removed the umbilicus of volume %1").arg(QString::fromStdString(umbilici->volume)), 5000);
}

void MenuActionController::setWindingDirection()
{
    auto& state = *_window->_state;
    const auto title = QObject::tr("Winding Direction");
    try {
        auto stated = vc3d::windingDirection(state);
        if (!stated) {
            QMessageBox::information(_window, title, QObject::tr("Open a project and a volume first."));
            return;
        }
        if (!stated->problem.empty()) {
            QMessageBox::information(_window, title,
                QObject::tr("Volume %1: %2.").arg(QString::fromStdString(stated->volume), QString::fromStdString(stated->problem)));
            return;
        }
        const auto volume = QString::fromStdString(stated->volume);
        const auto catalog = vc3d::catalogWindingDirection(state);
        const QString now = stated->handedness
            ? QObject::tr("The umbilicus of volume %1 states %2 (%3).")
                  .arg(volume, *stated->handedness > 0 ? QStringLiteral("+1") : QStringLiteral("-1"),
                       stated->source.empty() ? QObject::tr("no source recorded") : QString::fromStdString(stated->source))
            : QObject::tr("The umbilicus of volume %1 states no winding direction.").arg(volume);
        const QString catalogLine = catalog
            ? QObject::tr("The open-data catalog gives %1 (%2).")
                  .arg(catalog->first > 0 ? QStringLiteral("+1") : QStringLiteral("-1"), QString::fromStdString(catalog->second))
            : QObject::tr("The open-data catalog does not orient this volume.");
        QStringList choices{QObject::tr("+1: the winding grows with the angle about the umbilicus"),
                            QObject::tr("-1: the winding grows against the angle about the umbilicus")};
        if (catalog) choices.push_back(QObject::tr("The catalog's direction"));
        bool accepted = false;
        const auto choice = QInputDialog::getItem(_window, title, now + QLatin1Char('\n') + catalogLine, choices,
                                                  stated->handedness && *stated->handedness < 0 ? 1 : 0, false, &accepted);
        if (!accepted) return;
        const auto index = choices.indexOf(choice);
        if (index == 2) vc3d::stateWindingDirection(state, catalog->first, "catalog " + catalog->second);
        else vc3d::stateWindingDirection(state, index == 0 ? 1 : -1, "manual");
        stated = vc3d::windingDirection(state);
        _window->showStatusBarMessage(
            QObject::tr("Winding direction of volume %1: %2 (%3)")
                .arg(volume)
                .arg(stated && stated->handedness ? *stated->handedness : 0)
                .arg(QString::fromStdString(stated ? stated->source : std::string())),
            5000);
    } catch (const std::exception& problem) {
        QMessageBox::warning(_window, title, QString::fromUtf8(problem.what()));
    }
}

void MenuActionController::attachLasagnaManifest()
{
    beginLasagnaManifestAttachment(false);
}

void MenuActionController::attachRemoteLasagnaManifest()
{
    beginLasagnaManifestAttachment(true);
}

void MenuActionController::attachCatalogRepresentation(const vcr::catalog::OpenDataSample& sample,
                                                       const vcr::catalog::OpenDataRepresentationRef& ref)
{
    if (!_window || !_window->_state || !_window->_state->vpkg()) {
        QMessageBox::information(_window, QObject::tr("No project"), QObject::tr("Open or create a project first."));
        return;
    }
    const auto targetPackage = _window->_state->vpkg();
    // The representation is in the Open Data bucket: the project is given the
    // catalog that names it first (loaded in the background when needed, with
    // Retry on failure). Cancel attaches nothing.
    const std::string location = sample.volumes.at(ref.volumeIndex).artifacts.at(ref.artifactIndex).url();
    QPointer<MenuActionController> self(this);
    vc3d::opendata::requestOpenDataCatalog(
        this, _window, tr("Attach"), {location}, targetPackage->catalog(), {},
        [self, targetPackage, location, sample, ref](std::optional<vc3d::opendata::CatalogPtr> catalog) {
            if (!self || !catalog) return;
            auto* window = self->_window;
            if (!window || !window->_state || window->_state->vpkg() != targetPackage) {
                QMessageBox::warning(window, tr("Attach failed"),
                    tr("The open project changed while the Open Data catalog was loading; %1 was not attached.")
                        .arg(QString::fromStdString(location)));
                return;
            }
            if (vc::project::isOpenDataBucketLocation(location)) {
                try {
                    targetPackage->adoptCatalog(*catalog);
                } catch (const std::exception& e) {
                    QMessageBox::warning(window, tr("Attach failed"), QString::fromUtf8(e.what()));
                    return;
                }
            }
            self->attachCatalogRepresentationTo(targetPackage, sample, ref);
        });
}

void MenuActionController::attachCatalogRepresentationTo(const std::shared_ptr<VolumePkg>& targetPackage,
                                                         const vcr::catalog::OpenDataSample& sample,
                                                         const vcr::catalog::OpenDataRepresentationRef& ref)
{
    const auto reportMessages = [this](const QString& title, const std::vector<std::string>& messages) {
        QStringList lines;
        for (const auto& message : messages)
            lines.push_back(QString::fromStdString(message));
        QMessageBox::warning(_window, title, lines.join('\n'));
    };
    // Only this representation: no scan views beside it.
    vc3d::opendata::OpenDataResourceSelection selection;
    selection.rawVolumeIds.emplace();
    selection.representations = std::vector<vcr::catalog::OpenDataRepresentationRef>{ref};

    if (ref.kind == vcr::catalog::OpenDataRepresentationKind::Lasagna) {
        // Caching and validating the dataset reads the network; the project
        // only changes on the GUI thread, if it is still the open one.
        using Preparation = vc3d::opendata::OpenDataLasagnaPreparation;
        auto* watcher = new QFutureWatcher<Preparation>(this);
        connect(watcher, &QFutureWatcher<Preparation>::finished, this,
                [this, watcher, targetPackage, reportMessages]() {
                    auto preparation = watcher->result();
                    watcher->deleteLater();
                    if (!_window || !_window->_state || _window->_state->vpkg() != targetPackage) return;
                    auto messages = preparation.messages;
                    try {
                        if (vc3d::opendata::attachOpenDataLasagna(*targetPackage, preparation, &messages) > 0)
                            _window->refreshCurrentVolumePackageUi();
                    } catch (const std::exception& e) {
                        messages.emplace_back(e.what());
                    }
                    if (!messages.empty())
                        reportMessages(QObject::tr("Attach Lasagna"), messages);
                });
        watcher->setFuture(QtConcurrent::run([sample, selection, cacheRoot = vc3d::remoteCachePathFs(),
                                              catalog = targetPackage->catalog()]() {
            return vc3d::opendata::prepareOpenDataLasagna(sample, cacheRoot, &selection, catalog.get());
        }));
        return;
    }

    try {
        if (ref.kind == vcr::catalog::OpenDataRepresentationKind::NormalGrids) {
            if (vc3d::opendata::attachOpenDataNormalGrids(*targetPackage, sample, vc3d::remoteCachePathFs(),
                                                          &selection) == 0) {
                QMessageBox::warning(_window, tr("Attach failed"), tr("Could not attach normal grids."));
                return;
            }
            _window->refreshCurrentVolumePackageUi();
            return;
        }
        const auto result = vc3d::opendata::attachOpenDataSampleVolumes(*targetPackage, sample, &selection, vc3d::remoteCachePathFs());
        _window->refreshCurrentVolumePackageUi();
        if (result.failedVolumes)
            reportMessages(tr("Attach incomplete"), result.messages);
    } catch (const std::exception& e) {
        QMessageBox::warning(_window, tr("Attach failed"), QString::fromUtf8(e.what()));
    }
}

void MenuActionController::beginLasagnaManifestAttachment(bool remote)
{
    if (!_window || !_window->_state || !_window->_state->vpkg()) {
        QMessageBox::information(_window, QObject::tr("No project"), QObject::tr("Open or create a project first."));
        return;
    }
    if (_lasagnaAttachmentInFlight) {
        QMessageBox::information(_window, QObject::tr("Attachment in progress"), QObject::tr("A Lasagna manifest attachment is already in progress."));
        return;
    }

    QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
    QString location;
    if (remote) {
        location =
            promptLocation(QObject::tr("Attach Remote Lasagna / Compound Dataset"), QObject::tr("Pick a remote .lasagna.json manifest or compound .zarr directory."), QStringLiteral("s3://"), {QStringLiteral("*.lasagna.json")}, true, true, false);
        if (location.isEmpty())
            return;
        if (!vcr::zarr::isRemote(location.toStdString())) {
            QMessageBox::warning(_window, QObject::tr("Attach failed"), QObject::tr("The remote action requires an s3://, http://, https://, or sftp:// manifest."));
            return;
        }
    } else {
        location = promptLocation(QObject::tr("Attach Lasagna / Compound Dataset"),
            QObject::tr("Select a .lasagna.json manifest or compound .zarr directory; use Fiber inference for AFV predictions."),
            settings.value(vc3d::settings::project::DEFAULT_PATH).toString(),
            {QStringLiteral("*.json")}, true, true, false);
        if (location.isEmpty())
            return;
        if (!vcr::zarr::isRemote(location.toStdString())) {
            location = QFileInfo(location).absoluteFilePath();
            settings.setValue(vc3d::settings::project::DEFAULT_PATH, QFileInfo(location).absolutePath());
        }
    }

    bool roleAccepted = false;
    const QString role =
        QInputDialog::getItem(_window, QObject::tr("Lasagna Data Role"), QObject::tr("Attach this manifest as:"), {QObject::tr("Regular Lasagna"), QObject::tr("Fiber inference")}, 0, false, &roleAccepted);
    if (!roleAccepted)
        return;
    const bool fiberInference = role == QObject::tr("Fiber inference");

    runLasagnaManifestAttachment(location, fiberInference);
}

void MenuActionController::runLasagnaManifestAttachment(const QString& location, bool fiberInference,
                                                        std::shared_ptr<const vcr::catalog::OpenDataManifest> catalog,
                                                        std::shared_ptr<VolumePkg> expected)
{
    // A retry attaches only to the project the first attempt started in.
    if (expected && (!_window || !_window->_state || _window->_state->vpkg() != expected)) {
        QMessageBox::warning(_window, QObject::tr("Attach Lasagna failed"),
            QObject::tr("The open project changed while the Open Data catalog was loading; %1 was not attached.").arg(location));
        return;
    }
    const auto targetPackage = _window && _window->_state ? _window->_state->vpkg() : nullptr;
    QString error;
    const bool started = startLasagnaManifestAttachment(location, fiberInference, [this, location, fiberInference, targetPackage](const LasagnaManifestOutcome& outcome) {
        if (!outcome.catalogUnavailableLocation.isEmpty()) {
            // Load the catalog in the background (Retry when that fails) and attach
            // again; Cancel leaves the dataset unattached.
            vc3d::opendata::requestOpenDataCatalog(
                this, _window, QObject::tr("Attach Lasagna"), {outcome.catalogUnavailableLocation.toStdString()},
                nullptr, outcome.catalogLoadError.isEmpty() ? outcome.error : outcome.catalogLoadError,
                [this, location, fiberInference, targetPackage](std::optional<vc3d::opendata::CatalogPtr> loaded) {
                    if (loaded && *loaded)
                        runLasagnaManifestAttachment(location, fiberInference, *loaded, targetPackage);
                });
            return;
        }
        if (!outcome.success)
            QMessageBox::warning(_window, QObject::tr("Attach Lasagna failed"), outcome.error);
    }, &error, std::move(catalog));
    if (!started)
        QMessageBox::warning(_window, QObject::tr("Attach Lasagna failed"), error);
}

bool MenuActionController::startLasagnaManifestAttachment(const QString& location, bool fiberInference,
                                                          std::function<void(const LasagnaManifestOutcome&)> onFinished,
                                                          QString* errorMessage,
                                                          std::shared_ptr<const vcr::catalog::OpenDataManifest> catalog)
{
    if (!_window || !_window->_state || !_window->_state->vpkg()) {
        if (errorMessage) *errorMessage = QObject::tr("Open or create a project first.");
        return false;
    }
    if (_lasagnaAttachmentInFlight) {
        if (errorMessage) *errorMessage = QObject::tr("A Lasagna manifest attachment is already in progress.");
        return false;
    }
    // Requests are signed with the environment's AWS credentials where a bucket needs
    // them (vcr::zarr::resolveAccess).
    vc::lasagna::LasagnaDatasetOpenOptions openOptions;

    const auto targetPackage = _window->_state->vpkg();
    const std::string persistedLocation = location.toStdString();
    if (!catalog) catalog = vc3d::opendata::knownCatalogFor(targetPackage.get(), {persistedLocation});
    auto* watcher = new QFutureWatcher<LasagnaAttachTaskResult>(this);
    connect(watcher, &QFutureWatcher<LasagnaAttachTaskResult>::finished, this,
            [this, watcher, targetPackage, persistedLocation, fiberInference, onFinished = std::move(onFinished)]() {
        auto task = watcher->result();
        watcher->deleteLater();
        _lasagnaAttachmentInFlight = false;
        if (_attachLasagnaManifestAct)
            _attachLasagnaManifestAct->setEnabled(true);
        if (_attachRemoteLasagnaManifestAct)
            _attachRemoteLasagnaManifestAct->setEnabled(true);
        LasagnaManifestOutcome outcome;
        outcome.location = QString::fromStdString(persistedLocation);
        outcome.fiberInference = fiberInference;
        outcome.error = task.error;
        outcome.catalogUnavailableLocation = task.catalogUnavailableLocation;
        outcome.catalogLoadError = task.catalogLoadError;
        if (outcome.error.isEmpty() && (!_window || !_window->_state || _window->_state->vpkg() != targetPackage)) {
            outcome.projectReplaced = true;
            outcome.error = QObject::tr("The open project changed while the manifest was loading.");
        }
        if (outcome.error.isEmpty()) {
            try {
                // The project keeps the catalog that named the dataset's Open Data volumes.
                if (std::any_of(task.volumes.begin(), task.volumes.end(), [](const auto& volume) {
                        return vc::project::isOpenDataBucketLocation(volume.location);
                    }))
                    targetPackage->adoptCatalog(task.catalog);
                const auto result = targetPackage->attachPreparedLasagnaDataset(
                    persistedLocation, {}, fiberInference, task.volumes);
                if (result == VolumePkg::AttachLasagnaResult::VolumeIdConflict) {
                    outcome.error = QObject::tr("A Lasagna volume conflicts with an existing volume id.");
                } else {
                    outcome.success = true;
                    outcome.alreadyAttached = result == VolumePkg::AttachLasagnaResult::AlreadyAttached;
                    for (const auto& volume : task.volumes)
                        if (volume.volume) outcome.volumeIds.push_back(QString::fromStdString(volume.volume->id()));
                    _window->refreshCurrentVolumePackageUi();
                }
            } catch (const std::exception& error) {
                outcome.error = QString::fromUtf8(error.what());
            }
        }
        if (onFinished) onFinished(outcome);
    });

    _lasagnaAttachmentInFlight = true;
    if (_attachLasagnaManifestAct)
        _attachLasagnaManifestAct->setEnabled(false);
    if (_attachRemoteLasagnaManifestAct)
        _attachRemoteLasagnaManifestAct->setEnabled(false);
    watcher->setFuture(QtConcurrent::run([persistedLocation, openOptions, fiberInference, catalog]() {
        LasagnaAttachTaskResult result;
        QString loadError;
        try {
            const auto dataset = vc::lasagna::LasagnaDataset::openLocation(persistedLocation, openOptions);
            if (dataset.manifest().groups.empty())
                throw std::runtime_error("Lasagna manifest contains no channel groups");
            if (fiberInference)
                (void)vc::fiber_tracer::resolveFiberPredictionTraceScales(dataset.manifest());
            else if (!dataset.hasNormalSource())
                throw std::runtime_error("regular Lasagna data requires grad_mag, nx, and ny normal channels");
            // Open Data groups open only once the catalog names them: the given
            // one (the project's, else the cached one), else a refreshed cache,
            // else a download when there is no catalog.
            result.catalog = catalog;
            try {
                result.volumes = vc::lasagna::prepareLasagnaProjectVolumes(dataset, persistedLocation, result.catalog.get());
            } catch (const vc::project::CatalogLookupError&) {
                auto newer = vc3d::opendata::newerCatalog(result.catalog, &loadError);
                if (!newer) throw;
                result.catalog = std::move(newer);
                result.volumes = vc::lasagna::prepareLasagnaProjectVolumes(dataset, persistedLocation, result.catalog.get());
            }
        } catch (const vc::project::CatalogLookupError& error) {
            result.volumes.clear();
            result.error = QString::fromUtf8(error.what());
            if (error.failure() == vc::project::CatalogLookupFailure::CatalogUnavailable) {
                result.catalogUnavailableLocation = QString::fromStdString(error.location());
                result.catalogLoadError = loadError;
                if (!loadError.isEmpty())
                    result.error += QObject::tr(" The catalog could not be loaded: %1").arg(loadError);
            }
        } catch (const std::exception& error) {
            result.error = QString::fromUtf8(error.what());
        } catch (...) {
            result.error = QObject::tr("Unknown error while loading the Lasagna manifest.");
        }
        return result;
    }));
    if (errorMessage) errorMessage->clear();
    return true;
}

void MenuActionController::detachEntry()
{
    if (!_window || !_window->_state || !_window->_state->vpkg()) {
        QMessageBox::information(_window, QObject::tr("No project"), QObject::tr("Open or create a project first."));
        return;
    }
    auto pkg = _window->_state->vpkg();
    QStringList items;
    QStringList locations;
    for (const auto& e : pkg->volumeEntries()) {
        items << QObject::tr("[volume] %1").arg(QString::fromStdString(e.location));
        locations << QString::fromStdString(e.location);
    }
    for (const auto& e : pkg->normalGridEntries()) {
        items << QObject::tr("[normal_grid] %1").arg(QString::fromStdString(e.location));
        locations << QString::fromStdString(e.location);
    }
    for (const auto& e : pkg->allLasagnaDatasetEntries()) {
        const bool fiber = vc::project::isFiberLasagnaEntry(e);
        items << QObject::tr("[%1 Lasagna] %2").arg(fiber ? QObject::tr("fiber") : QObject::tr("regular"), QString::fromStdString(e.location));
        locations << QString::fromStdString(e.location);
    }
    if (items.isEmpty()) {
        QMessageBox::information(_window, QObject::tr("Detach"),
            QObject::tr("Nothing to detach — project has no entries."));
        return;
    }
    bool ok = false;
    const QString picked = QInputDialog::getItem(_window, QObject::tr("Detach"),
        QObject::tr("Select an entry to remove from the project:"),
        items, 0, false, &ok);
    if (!ok || picked.isEmpty()) return;
    const int idx = items.indexOf(picked);
    if (idx < 0) return;
    detachEntryAt(locations.at(idx));
}

void MenuActionController::detachEntryAt(const QString& loc)
{
    auto pkg = _window && _window->_state ? _window->_state->vpkg() : nullptr;
    if (!pkg) return;
    const QString scope = pkg->entryOwner(loc.toStdString()).empty()
        ? QObject::tr("It is removed for everyone using this project.")
        : QObject::tr("Only you see this entry.");
    if (QMessageBox::question(_window, QObject::tr("Detach"),
            QObject::tr("Remove this entry from the project?\n\n%1\n\n%2").arg(loc, scope),
            QMessageBox::Yes | QMessageBox::No, QMessageBox::No) != QMessageBox::Yes) {
        return;
    }
    bool changed = false;
    try { changed = removeEntry(loc); }
    catch (const std::exception& error) {
        QMessageBox::warning(_window, tr("Project save failed"), QString::fromUtf8(error.what()));
        return;
    }
    if (!changed) {
        QMessageBox::warning(_window, QObject::tr("Detach failed"),
            QObject::tr("Could not remove entry (not found)."));
    }
}

bool MenuActionController::removeEntry(const QString& location)
{
    auto pkg = _window && _window->_state ? _window->_state->vpkg() : nullptr;
    if (!pkg || !pkg->removeEntry(location.toStdString())) return false;
    _window->refreshCurrentVolumePackageUi();
    return true;
}

QString MenuActionController::objectStoreAuthor()
{
    QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
    QString name = settings.value(vc3d::settings::viewer::USERNAME,
                                  vc3d::settings::viewer::USERNAME_DEFAULT).toString().trimmed();
    if (!vc3d::line_annotation::isAnonymousFiberUsername(name.toStdString())) return name;
    name = qEnvironmentVariable("USER", qEnvironmentVariable("USERNAME"));
    QString prompt = QObject::tr("Username recorded on your object store edits and fiber names:");
    for (;;) {
        bool ok = false;
        name = QInputDialog::getText(_window, QObject::tr("Object Store Username"), prompt,
                                     QLineEdit::Normal, name, &ok).trimmed();
        if (!ok) return {};
        if (!vc3d::line_annotation::isAnonymousFiberUsername(name.toStdString())) break;
        prompt = QObject::tr("Enter a username other than \"anon\":");
    }
    settings.setValue(vc3d::settings::viewer::USERNAME, name);
    return name;
}

bool MenuActionController::attachStore(bool readOnly, const std::string& kind)
{
    auto& state = *_window->_state;
    if (!requireProject(QObject::tr("Attaching a store"))) return false;
    const auto path = QFileDialog::getOpenFileName(_window,
        readOnly ? QObject::tr("Attach Read-only Store") : QObject::tr("Attach Store"),
        {}, QObject::tr("Object store (*.vcobj);;All files (*)"));
    if (path.isEmpty()) return false;
    const auto author = readOnly ? CState::storeAuthor() : objectStoreAuthor();
    if (author.isEmpty()) return false;
    try {
        const auto attachment = state.attachStore(path.toStdString(), author, readOnly);
        if (!kind.empty()) state.setStoreFor(kind, attachment);
    } catch (const std::exception& error) {
        QMessageBox::critical(_window, QObject::tr("Cannot attach store"), QString::fromUtf8(error.what()));
        return false;
    }
    return true;
}

bool MenuActionController::attachHostedStore()
{
    auto& state = *_window->_state;
    if (!requireProject(QObject::tr("Attaching a store"))) return false;
    bool ok = false;
    const auto endpoint = QInputDialog::getText(_window, QObject::tr("Attach Hosted Store"),
        QObject::tr("Server address, for example ssh://host:8750.\n"
                    "ssh:// and sftp:// connect automatically using SSH; the port is the database service port.\n"
                    "http:// and https:// endpoints are also supported."),
        QLineEdit::Normal, QStringLiteral("http://127.0.0.1:8750"), &ok).trimmed();
    if (!ok || endpoint.isEmpty()) return false;
    const auto author = objectStoreAuthor();
    if (author.isEmpty()) return false;
    try {
        state.attachHostedStore(endpoint.toStdString(), author);
    } catch (const std::exception& error) {
        QMessageBox::critical(_window, QObject::tr("Cannot attach hosted store"), QString::fromUtf8(error.what()));
        return false;
    }
    return true;
}

bool MenuActionController::requireProject(const QString& purpose)
{
    if (_window->_state->hasVpkg()) return true;
    QMessageBox box(QMessageBox::Information, QObject::tr("Project Required"),
        QObject::tr("%1 requires an open project, and none is open.\n\n"
                    "Create a new project (.vcproj), or open an existing one.").arg(purpose),
        QMessageBox::Cancel, _window);
    auto* create = box.addButton(QObject::tr("New Project..."), QMessageBox::AcceptRole);
    auto* open = box.addButton(QObject::tr("Open Project..."), QMessageBox::AcceptRole);
    box.setDefaultButton(create);
    box.exec();
    if (box.clickedButton() == create) newProject();
    else if (box.clickedButton() == open) openVolpkg();
    return _window->_state->hasVpkg();
}

void MenuActionController::refreshStoresMenu()
{
    if (!_storesMenu || !_window || !_window->_state) return;
    auto& state = *_window->_state;
    const auto session = state.objectStoreSession();
    _storesMenu->clear();
    const bool project = state.hasVpkg();
    const auto attached = state.attachedStores();
    const auto storeName = [&](const vc::objects::AttachmentIdentity& attachment) {
        const bool hosted = session->hosted(attachment);
        auto name = hosted ? QString::fromStdString(session->location(attachment))
                           : QString::fromStdString(session->path(attachment).filename().string());
        if (!session->writable(attachment)) name += QObject::tr(" [read-only]");
        if (hosted) name += QObject::tr(" [hosted]");
        return name.replace("&", "&&");
    };
    updateStoreCommands();
    _storeCommands->addAttachActions(_storesMenu);
    _storesMenu->addSeparator();
    const std::vector<std::pair<std::string, QString>> kinds{
        {"surface", QObject::tr("Show Surfaces From")},
        {"fiber", QObject::tr("Show Fibers From")},
        {"point_collection", QObject::tr("Show Point Collections From")},
        {"umbilicus", QObject::tr("Show Umbilici From")},
        {"volume_transform", QObject::tr("Use Registrations From")}};
    for (const auto& [kind, title] : kinds) {
        auto* menu = _storesMenu->addMenu(title);
        menu->setEnabled(project);
        if (!project) continue;
        auto* group = new QActionGroup(menu);
        const auto current = state.storeFor(kind);
        auto* none = menu->addAction(tr("None"));
        none->setCheckable(true);
        none->setChecked(!current);
        group->addAction(none);
        connect(none, &QAction::triggered, this, [this, kind]() {
            try { _window->_state->setStoreFor(kind, std::nullopt); }
            catch (const std::exception& error) { QMessageBox::warning(_window, tr("Stores"), QString::fromUtf8(error.what())); }
        });
        menu->setEnabled(state.vpkg()->writable());
        const auto& choices = attached;
        for (const auto& choice : choices) {
            auto* action = menu->addAction(storeName(choice));
            action->setCheckable(true);
            action->setChecked(current == choice);
            group->addAction(action);
            connect(action, &QAction::triggered, this, [this, kind = kind, choice]() {
                try { _window->_state->setStoreFor(kind, choice); }
                catch (const std::exception& error) {
                    QMessageBox::warning(_window, QObject::tr("Stores"), QString::fromUtf8(error.what()));
                }
            });
        }
    }
    _storesMenu->addSeparator();
    _storeCommands->addImportAction(_storesMenu);
    auto* detach = _storesMenu->addMenu(QObject::tr("Detach Store"));
    detach->setEnabled(!attached.empty());
    for (const auto& attachment : attached)
        detach->addAction(storeName(attachment), this, [this, attachment]() {
            try { _window->_state->detachStore(attachment); }
            catch (const std::exception& error) {
                QMessageBox::critical(_window, QObject::tr("Cannot detach store"), QString::fromUtf8(error.what()));
            }
        });
    _storeCommands->addResetAction(_storesMenu);
}

void MenuActionController::updateStoreCommands()
{
    if (!_storeCommands || !_window || !_window->_state) return;
    auto& state = *_window->_state;
    StoreCommands::ProjectState project;
    project.projectOpen = state.hasVpkg();
    if (project.projectOpen) {
        project.projectWritable = state.vpkg()->writable();
        project.openDataProject = vc3d::opendata::openDataProjectSample(*state.vpkg()).has_value();
    }
    _storeCommands->setProjectState(project);
}

void MenuActionController::importIntoObjectStore()
{
    if (!requireProject(QObject::tr("Importing surfaces or fibers"))) return;
    auto& state = *_window->_state;
    const auto volume = state.currentVolume();

    QDialog dialog(_window);
    dialog.setWindowTitle(QObject::tr("Import from Folder"));
    auto* layout = new QVBoxLayout(&dialog);
    auto* form = new QFormLayout;
    auto* kind = new QComboBox(&dialog);
    kind->addItem(QObject::tr("tifxyz surfaces"), QStringLiteral("surface"));
    kind->addItem(QObject::tr("Fibers (vc3d_fiber JSON)"), QStringLiteral("fiber"));
    form->addRow(QObject::tr("Import:"), kind);
    auto* row = new QHBoxLayout;
    auto* folder = new QLineEdit(&dialog);
    folder->setMinimumWidth(420);
    folder->setPlaceholderText(QObject::tr("A folder of tifxyz directories, or one tifxyz directory"));
    auto* browse = new QPushButton(QObject::tr("Browse..."), &dialog);
    QObject::connect(browse, &QPushButton::clicked, &dialog, [&] {
        const auto start = folder->text().isEmpty() && state.vpkg()
            ? QString::fromStdString(state.vpkg()->directory().string()) : folder->text();
        const auto chosen = QFileDialog::getExistingDirectory(&dialog, QObject::tr("Folder to Import"), start);
        if (!chosen.isEmpty()) folder->setText(chosen);
    });
    QObject::connect(kind, &QComboBox::currentIndexChanged, &dialog, [kind, folder] {
        folder->setPlaceholderText(kind->currentData().toString() == QStringLiteral("surface")
            ? QObject::tr("A folder of tifxyz directories, or one tifxyz directory")
            : QObject::tr("A folder of fiber JSON files"));
    });
    row->addWidget(folder);
    row->addWidget(browse);
    form->addRow(QObject::tr("Folder:"), row);
    // The folder's name until the user types tags of their own.
    auto* tags = new QLineEdit(&dialog);
    tags->setPlaceholderText(QObject::tr("comma-separated; added to every imported object"));
    auto tagsEdited = std::make_shared<bool>(false);
    QObject::connect(tags, &QLineEdit::textEdited, &dialog, [tagsEdited] { *tagsEdited = true; });
    QObject::connect(folder, &QLineEdit::textChanged, &dialog, [tags, tagsEdited](const QString& text) {
        if (!*tagsEdited) tags->setText(QFileInfo(QDir::cleanPath(text.trimmed())).fileName());
    });
    form->addRow(QObject::tr("Tags:"), tags);
    // Sources without canonical UUIDs (VC3D tifxyz directories named like
    // auto_grown_..., PCL collections, older fibers) each get uuid5(namespace, name).
    // The namespace last used for the folder is offered until the user edits it.
    const auto namespaceKey = [](const QString& path) {
        const QFileInfo info(QDir::cleanPath(path.trimmed()));
        const auto stable = info.canonicalFilePath().isEmpty() ? info.absoluteFilePath() : info.canonicalFilePath();
        return QString::fromLatin1(vc3d::settings::object_store::IMPORT_UUID_NAMESPACE_PREFIX) +
            QString::fromLatin1(QUrl::toPercentEncoding(stable));
    };
    auto* namespaceRow = new QHBoxLayout;
    auto* uuidNamespace = new QLineEdit(&dialog);
    uuidNamespace->setPlaceholderText(QObject::tr("optional; needed for sources without canonical UUIDs"));
    uuidNamespace->setToolTip(QObject::tr("A UUID naming this dataset. Sources whose UUID is missing or not "
                                          "canonical get one derived from it and their name, so importing the "
                                          "same files with the same namespace always yields the same objects."));
    auto namespaceEdited = std::make_shared<bool>(false);
    QObject::connect(uuidNamespace, &QLineEdit::textEdited, &dialog, [namespaceEdited] { *namespaceEdited = true; });
    auto* newNamespace = new QPushButton(QObject::tr("New"), &dialog);
    QObject::connect(newNamespace, &QPushButton::clicked, &dialog, [uuidNamespace, namespaceEdited] {
        *namespaceEdited = true;
        uuidNamespace->setText(QString::fromStdString(vc::objects::util::newUuid()));
    });
    QObject::connect(folder, &QLineEdit::textChanged, &dialog, [uuidNamespace, namespaceEdited, namespaceKey](const QString& text) {
        if (*namespaceEdited) return;
        const QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
        uuidNamespace->setText(settings.value(namespaceKey(text)).toString());
    });
    namespaceRow->addWidget(uuidNamespace);
    namespaceRow->addWidget(newNamespace);
    form->addRow(QObject::tr("UUID namespace:"), namespaceRow);
    auto* bind = new QCheckBox(volume
        ? QObject::tr("Bind to the active volume (%1)").arg(QString::fromStdString(volume->id()))
        : QObject::tr("Bind to the active volume (none open: imports stay unbound)"), &dialog);
    bind->setEnabled(volume != nullptr);
    bind->setChecked(volume != nullptr);
    auto* scale = new QLineEdit(&dialog);
    scale->setPlaceholderText(QObject::tr("stored units per active-volume voxel; no scale is assumed"));
    scale->setEnabled(bind->isChecked());
    QObject::connect(bind, &QCheckBox::toggled, scale, &QLineEdit::setEnabled);
    form->addRow(bind);
    form->addRow(QObject::tr("Scale:"), scale);
    layout->addLayout(form);
    auto* note = new QLabel(QObject::tr("Sources declaring their own coordinates keep them; a conflict with "
                                        "this binding is reported. Objects already in the store are reported, "
                                        "not re-imported."), &dialog);
    note->setWordWrap(true);
    layout->addWidget(note);
    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, &dialog);
    QObject::connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
    QObject::connect(buttons, &QDialogButtonBox::accepted, &dialog, [&] {
        bool valid = false;
        const double value = scale->text().toDouble(&valid);
        if (!QFileInfo(folder->text().trimmed()).isDir())
            QMessageBox::warning(&dialog, dialog.windowTitle(), QObject::tr("Choose an existing folder."));
        else if (const auto text = uuidNamespace->text().trimmed();
                 !text.isEmpty() && !vc::objects::util::isUuid(text.toStdString()))
            QMessageBox::warning(&dialog, dialog.windowTitle(),
                QObject::tr("The UUID namespace must be a UUID (xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx); use New for a fresh one."));
        else if (bind->isChecked() && (!valid || !(value > 0) || !std::isfinite(value)))
            QMessageBox::warning(&dialog, dialog.windowTitle(), QObject::tr("Enter a positive finite coordinate scale."));
        else dialog.accept();
    });
    layout->addWidget(buttons);
    if (dialog.exec() != QDialog::Accepted) return;

    const auto kindName = kind->currentData().toString().toStdString();
    StoreImportParams params;
    params.kind = kindName;
    params.source = folder->text().trimmed().toStdString();
    std::vector<std::string> tagNames;
    for (const auto& tag : tags->text().split(QLatin1Char(','), Qt::SkipEmptyParts))
        if (const auto name = tag.trimmed(); !name.isEmpty()) tagNames.push_back(name.toStdString());
    params.tags = std::move(tagNames);
    if (bind->isChecked()) params.bindScale = scale->text().toDouble();
    if (const auto text = uuidNamespace->text().trimmed(); !text.isEmpty()) params.uuidNamespace = text.toStdString();
    // Into the store objects of the kind are kept in.
    auto* importer = _window->_storeImportController.get();
    StoreImportRequest request;
    StoreImportFailure failure = StoreImportFailure::None;
    QString error;
    if (!importer->prepare(params, &request, &error, &failure)) {
        if (failure == StoreImportFailure::NoStore || failure == StoreImportFailure::ReadOnlyStore)
            error = QObject::tr("The store %1 are kept in is read-only.")
                        .arg(kindName == "surface" ? QObject::tr("surfaces") : QObject::tr("fibers"));
        QMessageBox::warning(_window, QObject::tr("Import from Folder"), error);
        return;
    }
    if (request.options.uuidNamespace) {
        QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
        settings.setValue(namespaceKey(folder->text()), QString::fromStdString(*request.options.uuidNamespace));
    }

    auto* progressDialog = new QProgressDialog(QObject::tr("Importing %1...").arg(folder->text().trimmed()), {}, 0, 0, _window);
    progressDialog->setWindowTitle(QObject::tr("Import from Folder"));
    progressDialog->setWindowModality(Qt::WindowModal);
    progressDialog->setMinimumDuration(0);
    progressDialog->setValue(0);
    QPointer<QProgressDialog> guardedDialog(progressDialog);
    auto progress = [guardedDialog](const StoreImportProgress& event) {
        if (!event.total || !guardedDialog) return;
        guardedDialog->setMaximum(int(event.total));
        guardedDialog->setValue(int(event.completed));
        if (!event.detail.isEmpty())
            guardedDialog->setLabelText(QObject::tr("Importing %1 (%2 of %3)").arg(event.detail).arg(event.completed + 1).arg(event.total));
    };
    const bool derivingUuids = request.options.uuidNamespace.has_value();
    auto finished = [this, progressDialog, kindName, derivingUuids](const StoreImportOutcome& outcome) {
        const auto& report = outcome.report;
        progressDialog->close();
        progressDialog->deleteLater();
        const auto what = kindName == "surface" ? QObject::tr("surface(s)") : QObject::tr("fiber(s)");
        const auto summary = QObject::tr("Imported %1 %2.").arg(report.ingested).arg(what);
        if (report.problems.empty()) {
            _window->showStatusBarMessage(summary, 5000);
            return;
        }
        QStringList problems;
        for (const auto& problem : report.problems) problems << QString::fromStdString(problem);
        auto text = summary + QLatin1Char(' ') + QObject::tr("%n item(s) could not be imported.", nullptr, int(problems.size()));
        if (!derivingUuids && problems.join(QLatin1Char('\n')).contains(QStringLiteral("invalid UUID")))
            text += QLatin1Char(' ') + QObject::tr("Sources without canonical UUIDs import when a UUID namespace is given.");
        QMessageBox box(QMessageBox::Warning, QObject::tr("Import from Folder"), text, QMessageBox::Ok, _window);
        box.setDetailedText(problems.join(QLatin1Char('\n')));
        box.exec();
    };
    if (!importer->start(std::move(request), progress, finished, &error)) {
        progressDialog->close();
        progressDialog->deleteLater();
        QMessageBox::warning(_window, QObject::tr("Import from Folder"), error);
    }
}
