#pragma once
#include <vc_reader/catalog.hpp>

#include "OpenDataResourceSelection.hpp"
#include "OpenDataSampleProject.hpp"

#include <QDialog>
#include <QFutureWatcher>
#include <QImage>
#include <QString>

#include <atomic>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

class QCheckBox;
class QLabel;
class QLineEdit;
class QPushButton;
class QTableWidget;
class QTabWidget;
class QTreeWidget;
class QTreeWidgetItem;

namespace vc3d::opendata {

class OpenDataCatalogWindow : public QDialog
{
    Q_OBJECT

public:
    explicit OpenDataCatalogWindow(QWidget* parent = nullptr);
    explicit OpenDataCatalogWindow(const vcr::catalog::OpenDataManifest& manifest, QWidget* parent = nullptr);
    ~OpenDataCatalogWindow() override;

    void setOpenSampleHandler(std::function<bool(const vcr::catalog::OpenDataSample&)> handler);
    using CreateProjectHandler = std::function<bool(const vcr::catalog::OpenDataSample&,
        const OpenDataResourceSelection&, const OpenDataNewProject&)>;
    void setCreateProjectHandler(CreateProjectHandler handler);
    // Attaches one derived representation of the sample (a prediction, normal
    // grids or Lasagna) to the open project.
    using AttachRepresentationHandler = std::function<void(const vcr::catalog::OpenDataSample&,
        const vcr::catalog::OpenDataRepresentationRef&)>;
    void setAttachRepresentationHandler(AttachRepresentationHandler handler);
    // Refreshes the sample's surface store from the published catalog; returns the status line.
    using RefreshSampleHandler = std::function<QString(const vcr::catalog::OpenDataSample&)>;
    void setRefreshSampleHandler(RefreshSampleHandler handler);

signals:
    void attachVolumeRequested(const QString& url);

private slots:
    void reloadManifest();
    void onFetchFinished();
    void updateSampleFilter();
    void updateSelectedSample();
    void copySelectedVolumeUrl();
    void openSelectedVolumeUrl();
    void copySelectedRepresentationUrl();
    void openSelectedRepresentationUrl();
    void downloadSelectedVolumeNormalGrids();
    void copySelectedSegmentUrl();
    void openSelectedSegmentUrl();
    void refreshSelectedSample();
    void openSelectedSample();
    void createSelectedProject();

private:
    friend class CatalogProjectDialogTest;
    explicit OpenDataCatalogWindow(std::string manifestUrl, QWidget* parent = nullptr);

    struct ManifestLoadResult {
        vcr::catalog::OpenDataManifest manifest;
        QString sourceLabel;
        QString error;
        // The manifest is not the one in the catalog cache file.
        bool browseOnly = false;
    };

    struct PhotoLoadResult {
        QString sampleId;
        QString url;
        QImage image;
        QString error;
    };

    void buildUi();
    void applyManifest(vcr::catalog::OpenDataManifest manifest, QString sourceLabel, bool fromCache,
                       bool browseOnly = false);
    // Opening and populating projects reads the catalog cache file, so it must be the catalog shown.
    [[nodiscard]] bool projectActionsReady() const;
    void setStatus(const QString& text);
    void setLoading(bool loading);
    void populateSamples();
    void populateDetails(const vcr::catalog::OpenDataSample* sample);
    void clearDetails();
    void updateActionButtons();
    void loadOverviewPhoto(const vcr::catalog::OpenDataSample& sample);
    void onOverviewPhotoFinished(QFutureWatcher<PhotoLoadResult>* watcher);
    void setOverviewPhotoText(const QString& text);
    void setOverviewPhotoImage(const QImage& image);

    [[nodiscard]] const vcr::catalog::OpenDataSample* selectedSample() const;
    [[nodiscard]] const vcr::catalog::OpenDataVolume* selectedVolume() const;
    // The selected source artifact: a child row's encoding, or the volume's
    // preferred artifact for a volume row.
    [[nodiscard]] const vcr::catalog::OpenDataArtifact* selectedVolumeArtifact() const;
    [[nodiscard]] std::optional<vcr::catalog::OpenDataRepresentationRef> selectedRepresentation() const;
    [[nodiscard]] const vcr::catalog::OpenDataArtifact* selectedRepresentationArtifact() const;
    [[nodiscard]] const vcr::catalog::OpenDataSegment* selectedSegment() const;
    [[nodiscard]] QString selectedVolumeUrl() const;
    [[nodiscard]] QString selectedRepresentationUrl() const;
    [[nodiscard]] QString selectedSegmentUrl() const;

    QLineEdit* _searchEdit{nullptr};
    QCheckBox* _segmentsOnlyCheck{nullptr};
    QCheckBox* _inkOnlyCheck{nullptr};
    QTableWidget* _sampleTable{nullptr};
    QTabWidget* _tabs{nullptr};
    QLabel* _overviewLabel{nullptr};
    QLabel* _overviewPhotoLabel{nullptr};
    QTableWidget* _scansTable{nullptr};
    QTreeWidget* _volumesTree{nullptr};
    QTableWidget* _representationsTable{nullptr};
    QTableWidget* _segmentsTable{nullptr};
    QLabel* _statusLabel{nullptr};
    QPushButton* _refreshButton{nullptr};
    QPushButton* _openSampleButton{nullptr};
    QPushButton* _createProjectButton{nullptr};
    QPushButton* _copyVolumeUrlButton{nullptr};
    QPushButton* _attachVolumeButton{nullptr};
    QPushButton* _openVolumeUrlButton{nullptr};
    QPushButton* _downloadNormalGridsButton{nullptr};
    QPushButton* _copyRepresentationUrlButton{nullptr};
    QPushButton* _attachRepresentationButton{nullptr};
    QPushButton* _openRepresentationUrlButton{nullptr};
    QPushButton* _copySegmentUrlButton{nullptr};
    QPushButton* _openSegmentUrlButton{nullptr};
    QPushButton* _refreshSampleButton{nullptr};
    QCheckBox* _doNotShowOnNextOpenCheck{nullptr};

    std::string _manifestUrl{vcr::catalog::kDefaultManifestUrl};
    std::filesystem::path _cacheFile{vcr::catalog::catalogCacheFile(_manifestUrl)};
    std::optional<vcr::catalog::OpenDataManifest> _manifest;
    std::vector<std::size_t> _visibleSampleIndexes;
    QFutureWatcher<ManifestLoadResult>* _fetchWatcher{nullptr};
    std::atomic<bool> _cancelFetch{false};
    bool _manifestRefreshPending{false};
    bool _browseOnly{false};
    std::vector<QFutureWatcher<PhotoLoadResult>*> _photoWatchers;
    QString _pendingPhotoSampleId;
    std::function<bool(const vcr::catalog::OpenDataSample&)> _openSampleHandler;
    CreateProjectHandler _createProjectHandler;
    AttachRepresentationHandler _attachRepresentationHandler;
    RefreshSampleHandler _refreshSampleHandler;
};

} // namespace vc3d::opendata
