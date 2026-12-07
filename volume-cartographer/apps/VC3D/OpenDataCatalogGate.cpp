#include "OpenDataCatalogGate.hpp"

#include "vc/core/types/VolumePkg.hpp"
#include "vc/core/util/RemoteCacheSettings.hpp"

#include <QApplication>
#include <QMessageBox>
#include <QObject>
#include <QStringList>

#include <algorithm>
#include <exception>
#include <stdexcept>

namespace vc3d::opendata {

namespace {

CatalogPtr cachedCatalog()
{
    return vcr::catalog::cachedManifest(vcr::catalog::catalogCacheFile(std::string(vcr::catalog::kDefaultManifestUrl)));
}

// The catalog, downloaded into its cache; throws when it cannot be loaded.
CatalogPtr downloadCatalog()
{
    if (vc::settings::remoteOffline() != vc::settings::RemoteOffline::Off)
        throw std::runtime_error("VC3D is set to work offline.");
    const std::string source(vcr::catalog::kDefaultManifestUrl);
    const auto cacheFile = vcr::catalog::catalogCacheFile(source);
    auto result = vcr::catalog::loadCatalog(source, {cacheFile, false, 3600, 60});
    // The cached copy when it was written there, so every reader shares one.
    if (result.onDisk)
        if (auto cached = vcr::catalog::cachedManifest(cacheFile)) return cached;
    return std::make_shared<const vcr::catalog::OpenDataManifest>(std::move(result.manifest));
}

}  // namespace

std::optional<CatalogPtr> catalogForOpenDataLocations(
    QWidget* parent, const QString& title, const std::vector<std::string>& locations, CatalogPtr current,
    bool interactive, QString* error)
{
    const auto needing = std::find_if(locations.begin(), locations.end(), [](const std::string& location) {
        return vc::project::isOpenDataBucketLocation(location);
    });
    if (needing == locations.end() || current) return current;
    if (auto cached = cachedCatalog()) return cached;
    for (;;) {
        QString reason;
        if (interactive) QApplication::setOverrideCursor(Qt::WaitCursor);
        try {
            auto catalog = downloadCatalog();
            if (interactive) QApplication::restoreOverrideCursor();
            return catalog;
        } catch (const std::exception& e) {
            reason = QString::fromUtf8(e.what());
        }
        if (interactive) QApplication::restoreOverrideCursor();
        const QString message =
            QObject::tr("The Open Data catalog could not be loaded:\n%1\n\n"
                        "%2 is in the Open Data bucket, so it opens only once the catalog names it. "
                        "It was not opened.")
                .arg(reason, QString::fromStdString(*needing));
        if (error) *error = message;
        if (!interactive ||
            QMessageBox::critical(parent, title, message, QMessageBox::Retry | QMessageBox::Cancel,
                                  QMessageBox::Retry) != QMessageBox::Retry)
            return std::nullopt;
    }
}

CatalogPtr loadOpenDataCatalog(QString* error)
{
    if (auto cached = cachedCatalog()) return cached;
    try {
        return downloadCatalog();
    } catch (const std::exception& e) {
        if (error) *error = QString::fromUtf8(e.what());
        return nullptr;
    }
}

CatalogPtr projectOrCachedCatalog(const VolumePkg* pkg)
{
    if (pkg && pkg->catalog()) return pkg->catalog();
    return cachedCatalog();
}

QString unopenedOpenDataVolumesMessage(const VolumePkg& pkg)
{
    QStringList lines;
    for (const auto& unopened : pkg.unopenedOpenDataVolumes())
        lines << QString::fromStdString(unopened.message);
    return lines.join(QStringLiteral("\n\n"));
}

}  // namespace vc3d::opendata
