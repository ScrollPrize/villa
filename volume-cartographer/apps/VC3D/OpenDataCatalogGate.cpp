#include "OpenDataCatalogGate.hpp"

#include "vc/core/types/VolumePkg.hpp"
#include "vc/core/util/RemoteCacheSettings.hpp"

#include <QApplication>
#include <QEventLoop>
#include <QFutureWatcher>
#include <QMessageBox>
#include <QObject>
#include <QPointer>
#include <QStringList>
#include <QtConcurrent/QtConcurrent>

#include <algorithm>
#include <exception>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace vc3d::opendata {

namespace {

CatalogPtr cachedCatalog()
{
    return vcr::catalog::cachedManifest(vcr::catalog::catalogCacheFile(std::string(vcr::catalog::kDefaultManifestUrl)));
}

// The cached catalog when it is already parsed: for the GUI thread.
CatalogPtr loadedCatalog()
{
    return vcr::catalog::loadedManifest(vcr::catalog::catalogCacheFile(std::string(vcr::catalog::kDefaultManifestUrl)));
}

// `task`'s result, run in a worker while this thread's event loop keeps the
// window painted. User input waits, so nothing is started from the window meanwhile.
template <typename Task>
auto runInWorker(Task task)
{
    using Result = std::invoke_result_t<Task>;
    QFutureWatcher<Result> watcher;
    QEventLoop loop;
    QObject::connect(&watcher, &QFutureWatcher<Result>::finished, &loop, &QEventLoop::quit);
    watcher.setFuture(QtConcurrent::run(std::move(task)));
    loop.exec(QEventLoop::ExcludeUserInputEvents);
    return watcher.result();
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

CatalogPtr tryDownload(QString* error)
{
    try {
        return downloadCatalog();
    } catch (const std::exception& e) {
        if (error) *error = QString::fromUtf8(e.what());
        return nullptr;
    }
}

const std::string* firstOpenDataLocation(const std::vector<std::string>& locations)
{
    const auto found = std::find_if(locations.begin(), locations.end(), [](const std::string& location) {
        return vc::project::isOpenDataBucketLocation(location);
    });
    return found == locations.end() ? nullptr : &*found;
}

bool namesAll(const CatalogPtr& catalog, const std::vector<std::string>& locations)
{
    return catalog && std::all_of(locations.begin(), locations.end(), [&](const std::string& location) {
        return vc::project::catalogNames(catalog.get(), location);
    });
}

QString catalogLoadMessage(const QString& reason, const std::string& location)
{
    return QObject::tr("The Open Data catalog could not be loaded:\n%1\n\n"
                       "%2 is in the Open Data bucket, so it opens only once the catalog names it. "
                       "It was not opened.")
        .arg(reason, QString::fromStdString(location));
}

// The error a failed catalog load shows; true when the user asks to try again.
bool askRetry(QWidget* parent, const QString& title, const QString& reason, const std::string& location,
              QString* error)
{
    const QString message = catalogLoadMessage(reason, location);
    if (error) *error = message;
    return QMessageBox::critical(parent, title, message, QMessageBox::Retry | QMessageBox::Cancel,
                                 QMessageBox::Retry) == QMessageBox::Retry;
}

// One requestOpenDataCatalog: loads in the background until it has the catalog or
// the user cancels. Owns itself; `context` going away only silences `done`.
class CatalogRequest : public QObject
{
public:
    CatalogRequest(QObject* context, QWidget* parent, QString title, std::vector<std::string> locations,
                   CatalogPtr project, std::string location, std::function<void(std::optional<CatalogPtr>)> done)
        : context_(context), parent_(parent), title_(std::move(title)), locations_(std::move(locations)),
          project_(std::move(project)), location_(std::move(location)), done_(std::move(done))
    {
    }

    void load()
    {
        using Loaded = std::pair<CatalogPtr, QString>;
        auto* watcher = new QFutureWatcher<Loaded>(this);
        connect(watcher, &QFutureWatcher<Loaded>::finished, this, [this, watcher] {
            const auto [catalog, reason] = watcher->result();
            watcher->deleteLater();
            if (catalog)
                finish(catalog);
            else
                failed(reason);
        });
        watcher->setFuture(QtConcurrent::run([project = project_, locations = locations_]() {
            QString reason;
            auto catalog = catalogFor(project, locations, &reason);
            return Loaded{std::move(catalog), std::move(reason)};
        }));
    }

    void failed(const QString& reason)
    {
        if (!context_) return finish(std::nullopt);
        const bool retry = askRetry(parent_, title_, reason, location_, nullptr);
        // The error box runs an event loop: the requester may be gone.
        if (retry && context_)
            load();
        else
            finish(std::nullopt);
    }

private:
    void finish(std::optional<CatalogPtr> catalog)
    {
        if (context_ && done_) done_(std::move(catalog));
        deleteLater();
    }

    QPointer<QObject> context_;
    QPointer<QWidget> parent_;
    QString title_;
    std::vector<std::string> locations_;
    CatalogPtr project_;
    std::string location_;
    std::function<void(std::optional<CatalogPtr>)> done_;
};

}  // namespace

CatalogPtr chooseCatalog(CatalogPtr project, CatalogPtr cached, const std::vector<std::string>& locations)
{
    if (!firstOpenDataLocation(locations) || namesAll(project, locations)) return project;
    if (namesAll(cached, locations)) return cached;
    return project ? project : cached;
}

CatalogPtr knownCatalogFor(const VolumePkg* pkg, const std::vector<std::string>& locations)
{
    return chooseCatalog(pkg ? pkg->catalog() : nullptr, loadedCatalog(), locations);
}

CatalogPtr catalogFor(CatalogPtr project, const std::vector<std::string>& locations, QString* error)
{
    if (auto known = chooseCatalog(project, cachedCatalog(), locations)) return known;
    if (!firstOpenDataLocation(locations)) return nullptr;
    return tryDownload(error);
}

CatalogPtr newerCatalog(CatalogPtr current, QString* error)
{
    if (auto cached = cachedCatalog()) return cached == current ? nullptr : cached;
    return current ? nullptr : tryDownload(error);
}

CatalogPtr catalogForOpening(const std::vector<std::string>& locations, QString* error)
{
    return catalogFor(cachedCatalog(), locations, error);
}

CatalogPtr catalogForProject(const std::filesystem::path& project, QString* error)
{
    return catalogForOpening(VolumePkg::open(project, {.deferResolution = true})->openDataVolumeLocations(), error);
}

CatalogPtr cachedCatalogInWorker()
{
    if (auto loaded = loadedCatalog()) return loaded;
    return runInWorker(cachedCatalog);
}

CatalogPtr loadOpenDataCatalog(QString* error)
{
    if (auto cached = cachedCatalog()) return cached;
    return tryDownload(error);
}

ProjectOpenResult openProjectWithCatalog(const std::filesystem::path& project, CatalogPtr catalog)
{
    ProjectOpenResult result;
    if (!catalog) catalog = loadOpenDataCatalog(&result.catalogLoadError);
    auto pkg = VolumePkg::open(project, {.catalog = catalog});
    const auto needing = pkg->openDataVolumeLocations();
    if (catalog || needing.empty())
        result.pkg = std::move(pkg);
    else
        result.catalogUnavailableLocation = QString::fromStdString(needing.front());
    return result;
}

void requestOpenDataCatalog(QObject* context, QWidget* parent, const QString& title,
                            std::vector<std::string> locations, CatalogPtr project, QString initialError,
                            std::function<void(std::optional<CatalogPtr>)> done)
{
    const auto* needing = firstOpenDataLocation(locations);
    if (!needing) return done(project);
    // At once when a catalog in memory names them. Otherwise the worker reads the
    // cached file, which may be newer, before it falls back to the project's.
    if (initialError.isEmpty())
        if (auto known = chooseCatalog(project, loadedCatalog(), locations); namesAll(known, locations))
            return done(known);
    std::string location = *needing;
    auto* request = new CatalogRequest(context, parent, title, std::move(locations), std::move(project),
                                       std::move(location), std::move(done));
    if (initialError.isEmpty())
        request->load();
    else
        request->failed(initialError);
}

std::optional<CatalogPtr> catalogForOpenDataLocations(
    QWidget* parent, const QString& title, const std::vector<std::string>& locations, CatalogPtr current,
    bool interactive, QString* error)
{
    const auto* needing = firstOpenDataLocation(locations);
    if (!needing) return current;
    if (auto known = chooseCatalog(current, loadedCatalog(), locations); namesAll(known, locations)) return known;
    if (!interactive) {
        QString reason;
        if (auto catalog = catalogFor(current, locations, &reason)) return catalog;
        if (error) *error = catalogLoadMessage(reason, *needing);
        return std::nullopt;
    }
    for (;;) {
        QApplication::setOverrideCursor(Qt::WaitCursor);
        auto [catalog, reason] = runInWorker([&current, &locations] {
            QString why;
            auto loaded = catalogFor(current, locations, &why);
            return std::pair{std::move(loaded), std::move(why)};
        });
        QApplication::restoreOverrideCursor();
        if (catalog) return catalog;
        if (!askRetry(parent, title, reason, *needing, error)) return std::nullopt;
    }
}

QString unopenedOpenDataVolumesMessage(const VolumePkg& pkg)
{
    QStringList lines;
    for (const auto& unopened : pkg.unopenedOpenDataVolumes())
        lines << QString::fromStdString(unopened.message);
    return lines.join(QStringLiteral("\n\n"));
}

}  // namespace vc3d::opendata
