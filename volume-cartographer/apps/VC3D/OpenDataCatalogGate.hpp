#pragma once

#include <vc_reader/catalog.hpp>

#include <QString>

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

// chooseCatalog with the package's catalog and the cached one. No download.
[[nodiscard]] CatalogPtr knownCatalogFor(const VolumePkg* pkg, const std::vector<std::string>& locations);

// chooseCatalog with the cached catalog, else a download when there is none.
// nullptr when it cannot be loaded, with the reason in `error`. Blocks: for workers.
[[nodiscard]] CatalogPtr catalogFor(CatalogPtr project, const std::vector<std::string>& locations,
                                    QString* error = nullptr);

// For a worker whose lookup with `current` failed: the cached catalog when it is
// another (a refresh), else a download when there is neither; nullptr when there is
// nothing newer to try, with the reason a load failed in `error`. Blocks.
[[nodiscard]] CatalogPtr newerCatalog(CatalogPtr current, QString* error = nullptr);

// The cached catalog, else a download into the cache; nullptr when it cannot be
// loaded, with the reason in `error`. Blocks: for workers.
[[nodiscard]] CatalogPtr loadOpenDataCatalog(QString* error = nullptr);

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

// requestOpenDataCatalog on the calling thread, for callers that already block
// (opening a project): `current` (the project's catalog) when it names `locations`,
// else the cached catalog, else a download, with Retry when that fails (interactive)
// or the reason in `error`. nullopt when nothing may be opened.
[[nodiscard]] std::optional<CatalogPtr> catalogForOpenDataLocations(
    QWidget* parent, const QString& title, const std::vector<std::string>& locations, CatalogPtr current,
    bool interactive, QString* error = nullptr);

// The Open Data volumes a project open left unopened (VolumePkg::
// unopenedOpenDataVolumes), one per line; empty when there are none.
[[nodiscard]] QString unopenedOpenDataVolumesMessage(const VolumePkg& pkg);

}  // namespace vc3d::opendata
