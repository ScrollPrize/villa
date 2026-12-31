#pragma once

#include <vc_reader/catalog.hpp>

#include <QString>

#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

class QObject;
class QWidget;
class VolumePkg;

namespace vc3d::opendata {

using CatalogPtr = std::shared_ptr<const vcr::catalog::OpenDataManifest>;

// The catalog that names `locations` (vc::project::requireCatalogEntry), without
// loading anything. Locations outside the Open Data bucket need none: `project` is
// returned. Otherwise `project` when it lists them all, else `cached` (a refreshed
// catalog) when that does, else whichever of the two there is, so the lookup names
// the missing entry; nullptr when there is neither and the catalog must be loaded.
[[nodiscard]] CatalogPtr chooseCatalog(CatalogPtr project, CatalogPtr cached,
                                       const std::vector<std::string>& locations);

// chooseCatalog with the package's catalog and the cached one when that is already
// in memory. Reads and downloads nothing, so it may miss a cached file: workers
// follow it with newerCatalog.
[[nodiscard]] CatalogPtr knownCatalogFor(const VolumePkg* pkg, const std::vector<std::string>& locations);

// chooseCatalog with the cached catalog, else a download when there is none.
// nullptr when it cannot be loaded, with the reason in `error`. Blocks: for workers.
[[nodiscard]] CatalogPtr catalogFor(CatalogPtr project, const std::vector<std::string>& locations,
                                    QString* error = nullptr);

// For a worker whose lookup with `current` failed: the cached catalog when it is
// another (a refresh), else a download when there is neither; nullptr when there is
// nothing newer to try, with the reason a load failed in `error`. Blocks.
[[nodiscard]] CatalogPtr newerCatalog(CatalogPtr current, QString* error = nullptr);

// The catalog a project with volumes at `locations` opens with: the cached one, else a
// download when one of them is in the Open Data bucket; nullptr when there is none,
// with the reason a load failed in `error`. Blocks: for workers, and for opens before
// the window is shown.
[[nodiscard]] CatalogPtr catalogForOpening(const std::vector<std::string>& locations, QString* error = nullptr);

// catalogForOpening for the volumes the project file lists. Throws what
// VolumePkg::open throws.
[[nodiscard]] CatalogPtr catalogForProject(const std::filesystem::path& project, QString* error = nullptr);

// The cached catalog, read by a worker unless it is in memory; nullptr when there is
// none. Returns when it is read, with this thread's event loop running. No download.
[[nodiscard]] CatalogPtr cachedCatalogInWorker();

// The cached catalog, else a download into the cache; nullptr when it cannot be
// loaded, with the reason in `error`. Blocks: for workers.
[[nodiscard]] CatalogPtr loadOpenDataCatalog(QString* error = nullptr);

// A project opened with `catalog`, or with loadOpenDataCatalog when it is null.
// Without a catalog, `pkg` is null when the project has Open Data volumes: the first
// is named, with the reason the load failed. Throws what VolumePkg::open throws.
// Blocks: for workers.
struct ProjectOpenResult {
    std::shared_ptr<VolumePkg> pkg;
    QString catalogUnavailableLocation;
    QString catalogLoadError;
};
[[nodiscard]] ProjectOpenResult openProjectWithCatalog(const std::filesystem::path& project, CatalogPtr catalog);

// Calls `done` with the catalog that names `locations` (chooseCatalog), loading it
// in the background when needed (catalogFor). When it cannot be loaded, an error
// names the first Open Data location with Retry and Cancel; Retry loads again,
// Cancel calls `done` with nullopt. With `initialError` the error is shown first,
// for a worker that already failed to load it. `done` may run before this returns,
// and never once `context` is destroyed. The open project may change while the
// error is shown: `done` checks it before using the catalog.
void requestOpenDataCatalog(QObject* context, QWidget* parent, const QString& title,
                            std::vector<std::string> locations, CatalogPtr project, QString initialError,
                            std::function<void(std::optional<CatalogPtr>)> done);

// requestOpenDataCatalog for callers that need the answer before they go on (opening
// a project): `current` (the project's catalog) when it names `locations`, else the
// cached catalog, else a download, with Retry when that fails (interactive) or the
// reason in `error`. nullopt when nothing may be opened.
// Interactive: a worker reads and downloads while this thread's event loop runs
// without user input. Otherwise it blocks and runs no events, so that nothing else
// (another agent request, a startup timer) runs inside the caller.
[[nodiscard]] std::optional<CatalogPtr> catalogForOpenDataLocations(
    QWidget* parent, const QString& title, const std::vector<std::string>& locations, CatalogPtr current,
    bool interactive, QString* error = nullptr);

// The Open Data volumes a project open left unopened (VolumePkg::
// unopenedOpenDataVolumes), one per line; empty when there are none.
[[nodiscard]] QString unopenedOpenDataVolumesMessage(const VolumePkg& pkg);

}  // namespace vc3d::opendata
