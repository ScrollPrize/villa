#pragma once

#include <vc_reader/catalog.hpp>

#include <QString>

#include <memory>
#include <optional>
#include <string>
#include <vector>

class QWidget;
class VolumePkg;

namespace vc3d::opendata {

using CatalogPtr = std::shared_ptr<const vcr::catalog::OpenDataManifest>;

// The Open Data catalog that names `locations` before they are opened or
// attached (vc::project::requireCatalogEntry). Locations outside the Open Data
// bucket need none, and `current` is returned as it is. Otherwise: `current`
// (the project's catalog), else the cached catalog, else a download. When the
// download fails, an interactive caller gets an error naming the location with
// Retry and Cancel. nullopt after Cancel, or after a failed non-interactive
// load, with the reason in `error`: nothing may be opened then.
[[nodiscard]] std::optional<CatalogPtr> catalogForOpenDataLocations(
    QWidget* parent, const QString& title, const std::vector<std::string>& locations, CatalogPtr current,
    bool interactive, QString* error = nullptr);

// The project's catalog, else the cached one (nullptr when neither is there).
[[nodiscard]] CatalogPtr projectOrCachedCatalog(const VolumePkg* pkg);

// The cached catalog, else a download into the cache; nullptr when it cannot be
// loaded, with the reason in `error`. No dialog: for worker threads and agents.
[[nodiscard]] CatalogPtr loadOpenDataCatalog(QString* error = nullptr);

// The Open Data volumes a project open left unopened (VolumePkg::
// unopenedOpenDataVolumes), one per line; empty when there are none.
[[nodiscard]] QString unopenedOpenDataVolumesMessage(const VolumePkg& pkg);

}  // namespace vc3d::opendata
