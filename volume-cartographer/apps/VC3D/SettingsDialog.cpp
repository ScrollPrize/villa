#include "SettingsDialog.hpp"

#include "SettingsFilter.hpp"
#include "VCSettings.hpp"
#include "vc/core/types/VolumePkg.hpp"
#include "vc/core/util/QuadSurface.hpp"

#include <algorithm>
#include <cstdint>
#include <utility>
#include <QCheckBox>
#include <QComboBox>
#include <QFileDialog>
#include <QGridLayout>
#include <QLabel>
#include <QMessageBox>
#include <QPushButton>
#include <QSettings>
#include <QSpinBox>
#include <QToolTip>



SettingsDialog::SettingsDialog(QWidget *parent)
    : QDialog(parent)
{
    setupUi(this);

    using namespace vc3d::settings;
    QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);

    edtDefaultPathVolpkg->setText(settings.value(project::DEFAULT_PATH).toString());
    chkAutoOpenVolpkg->setChecked(settings.value(project::AUTO_OPEN, project::AUTO_OPEN_DEFAULT).toInt() != 0);

    spinZoomSensitivity->setValue(settings.value(viewer::ZOOM_SENSITIVITY, viewer::ZOOM_SENSITIVITY_DEFAULT).toDouble());
    edtUsername->setText(settings.value(viewer::USERNAME, viewer::USERNAME_DEFAULT).toString());
    chkResetViewOnSurfaceChange->setChecked(settings.value(viewer::RESET_VIEW_ON_SURFACE_CHANGE, viewer::RESET_VIEW_ON_SURFACE_CHANGE_DEFAULT).toInt() != 0);
    if (auto* chk = findChild<QCheckBox*>("chkShowPlaneIntersectionLines")) {
        chk->setChecked(settings.value(viewer::SHOW_PLANE_INTERSECTION_LINES, viewer::SHOW_PLANE_INTERSECTION_LINES_DEFAULT).toInt() != 0);
    }
    if (auto* cmb = findChild<QComboBox*>("cmbInterpolation")) {
        cmb->setCurrentIndex(std::clamp(settings.value(perf::INTERPOLATION_METHOD, perf::INTERPOLATION_METHOD_DEFAULT).toInt(), 0, 1));
    }
    if (auto* spin = findChild<QSpinBox*>("spinIntersectionOpacity")) {
        spin->setValue(std::clamp(settings.value(viewer::INTERSECTION_OPACITY, viewer::INTERSECTION_OPACITY_DEFAULT).toInt(), 0, 100));
    }
    if (auto* spin = findChild<QSpinBox*>("spinAxisOverlayOpacity")) {
        spin->setValue(std::clamp(settings.value(viewer::AXIS_OVERLAY_OPACITY, viewer::AXIS_OVERLAY_OPACITY_DEFAULT).toInt(), 0, 100));
    }

    chkEnableFileWatching->setChecked(settings.value(perf::ENABLE_FILE_WATCHING, perf::ENABLE_FILE_WATCHING_DEFAULT).toBool());

    // Cache settings
    spinRamCacheSizeGB->setValue(settings.value(perf::RAM_CACHE_SIZE_GB, perf::RAM_CACHE_SIZE_GB_DEFAULT).toInt());
    spinSurfaceGeometryCacheGB->setValue(
        settings.value(viewer_cache::SURFACE_GEOMETRY_CACHE_GB,
                       viewer_cache::SURFACE_GEOMETRY_CACHE_GB_DEFAULT).toInt());
    {
        const QString configured =
            settings.value(viewer::REMOTE_CACHE_DIR).toString().trimmed();
        edtRemoteCachePath->setText(
            configured.isEmpty() ? vc3d::remoteCachePath() : configured);
    }
    spinRemoteCacheMaximumGiB->setValue(static_cast<int>(settings.value(
        perf::REMOTE_CACHE_MAX_GIB, perf::REMOTE_CACHE_MAX_GIB_DEFAULT).toULongLong()));
    spinRemoteCacheMinimumFreeGiB->setValue(static_cast<int>(settings.value(
        perf::REMOTE_CACHE_MIN_FREE_GIB, perf::REMOTE_CACHE_MIN_FREE_GIB_DEFAULT).toULongLong()));

    chkSessionRecovery->setChecked(
        settings.value(backup::SESSION_RECOVERY, backup::SESSION_RECOVERY_DEFAULT).toBool());

    const bool automaticDownloads = settings.value(
        perf::REMOTE_DOWNLOAD_AUTOMATIC,
        perf::REMOTE_DOWNLOAD_AUTOMATIC_DEFAULT).toBool();
    chkAutoDownloadParallelism->setChecked(automaticDownloads);
    spinIOThreads->setRange(1, perf::REMOTE_DOWNLOAD_WORKER_CAPACITY);
    spinIOThreads->setValue(std::clamp(
        settings.value(
            perf::REMOTE_DOWNLOAD_PARALLELISM,
            perf::REMOTE_DOWNLOAD_PARALLELISM_DEFAULT).toInt(),
        1, perf::REMOTE_DOWNLOAD_WORKER_CAPACITY));
    spinIOThreads->setEnabled(!automaticDownloads);
    connect(chkAutoDownloadParallelism, &QCheckBox::toggled,
            spinIOThreads, [this](bool automatic) {
                spinIOThreads->setEnabled(!automatic);
            });

    setupCacheActionControls();
    _remoteCacheDelta3dCheckBox->setChecked(settings.value(
        perf::REMOTE_CACHE_DELTA3D,
        perf::REMOTE_CACHE_DELTA3D_DEFAULT).toBool());

    connect(btnBrowseRemoteCachePath, &QPushButton::clicked, this, [this]{
        QString dir = QFileDialog::getExistingDirectory(this, tr("Select Remote Cache Directory"),
            edtRemoteCachePath->text());
        if (!dir.isEmpty()) {
            edtRemoteCachePath->setText(dir);
        }
    });

    connect(btnHelpRamCacheSize, &QPushButton::clicked, this, [this]{ QToolTip::showText(QCursor::pos(), btnHelpRamCacheSize->toolTip()); });

    // Type to show only the matching settings.
    auto* noMatch = new QLabel(tr("No settings match the filter."), this);
    noMatch->setAlignment(Qt::AlignCenter);
    auto* filter = vc3d::settings_filter::createFilterField(this, noMatch);
    mainVBox->insertWidget(0, filter);
    mainVBox->insertWidget(1, noMatch);
    filter->setFocus();
}

void SettingsDialog::setupCacheActionControls()
{
    _remoteCacheDelta3dCheckBox = new QCheckBox(
        tr("Compress remote volume disk cache with VC-Delta3D (lossless)."),
        groupBox_5);
    _remoteCacheDelta3dCheckBox->setObjectName(
        QStringLiteral("chkRemoteCacheDelta3d"));
    _remoteCacheDelta3dCheckBox->setToolTip(tr(
        "Requires restart. On the next use of each remote volume, VC3D replaces "
        "incompatible disposable cache contents with the selected lossless format."));

    if (gridLayout_5)
        gridLayout_5->addWidget(_remoteCacheDelta3dCheckBox, 2, 0, 1, 3);

#ifdef VC_READER_CUDA
    _renderCudaCheckBox = new QCheckBox(tr("Sample volumes on the GPU (CUDA) in all viewers."), groupBox_5);
    _renderCudaCheckBox->setObjectName(QStringLiteral("chkRenderCuda"));
    _renderCudaCheckBox->setToolTip(tr("Requires restart. Covers the 2D viewers, overlays, the 3D scene and fiber views, and the seeding and push/pull tools. "
                                     "uint8 volumes only; others keep sampling on the CPU, as does everything if the GPU fails."));
    const QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
    using namespace vc3d::settings;
    _renderCudaCheckBox->setChecked(settings.value(perf::RENDER_CUDA, perf::RENDER_CUDA_DEFAULT).toBool());
    if (gridLayout_5)
        gridLayout_5->addWidget(_renderCudaCheckBox, 3, 0, 1, 3);
#endif
}

void SettingsDialog::accept()
{
    // Store the settings
    using namespace vc3d::settings;
    QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);

    settings.setValue(project::DEFAULT_PATH, edtDefaultPathVolpkg->text());
    settings.setValue(project::AUTO_OPEN, chkAutoOpenVolpkg->isChecked() ? "1" : "0");

    settings.setValue(viewer::ZOOM_SENSITIVITY, spinZoomSensitivity->value());
    settings.setValue(viewer::USERNAME, edtUsername->text());
    settings.setValue(viewer::RESET_VIEW_ON_SURFACE_CHANGE, chkResetViewOnSurfaceChange->isChecked() ? "1" : "0");
    if (auto* chk = findChild<QCheckBox*>("chkShowPlaneIntersectionLines")) {
        settings.setValue(viewer::SHOW_PLANE_INTERSECTION_LINES, chk->isChecked() ? "1" : "0");
    }
    if (auto* cmb = findChild<QComboBox*>("cmbInterpolation")) {
        settings.setValue(perf::INTERPOLATION_METHOD, cmb->currentIndex());
    }
    if (auto* spin = findChild<QSpinBox*>("spinIntersectionOpacity")) {
        settings.setValue(viewer::INTERSECTION_OPACITY, spin->value());
    }
    if (auto* spin = findChild<QSpinBox*>("spinAxisOverlayOpacity")) {
        settings.setValue(viewer::AXIS_OVERLAY_OPACITY, spin->value());
    }

    settings.setValue(perf::ENABLE_FILE_WATCHING, chkEnableFileWatching->isChecked() ? "1" : "0");

    // Cache settings
    settings.setValue(perf::RAM_CACHE_SIZE_GB, spinRamCacheSizeGB->value());
    settings.setValue(viewer_cache::SURFACE_GEOMETRY_CACHE_GB, spinSurfaceGeometryCacheGB->value());
    settings.setValue(viewer::REMOTE_CACHE_DIR, edtRemoteCachePath->text().trimmed());
    settings.setValue(
        perf::REMOTE_CACHE_DELTA3D,
        _remoteCacheDelta3dCheckBox->isChecked());
    const bool automaticDownloads = chkAutoDownloadParallelism->isChecked();
    const int downloadParallelism = spinIOThreads->value();
    settings.setValue(
        perf::REMOTE_DOWNLOAD_AUTOMATIC, automaticDownloads);
    settings.setValue(
        perf::REMOTE_DOWNLOAD_PARALLELISM, downloadParallelism);
#ifdef VC_READER_CUDA
    settings.setValue(perf::RENDER_CUDA, _renderCudaCheckBox->isChecked());
#endif
    settings.setValue(perf::REMOTE_CACHE_MAX_GIB, spinRemoteCacheMaximumGiB->value());
    settings.setValue(perf::REMOTE_CACHE_MIN_FREE_GIB, spinRemoteCacheMinimumFreeGiB->value());
    settings.sync();
    settings.setValue(backup::SESSION_RECOVERY, chkSessionRecovery->isChecked());

    QMessageBox::information(this, tr("Restart required"), tr("Note: Some settings only take effect once you restarted the app."));

    QDialog::accept();
}
