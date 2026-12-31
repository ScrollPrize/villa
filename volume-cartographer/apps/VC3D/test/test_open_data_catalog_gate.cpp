// The catalog gate VC3D runs before it opens or attaches an Open Data volume
// (Open Project, Attach Remote Zarr, Attach Volume, Attach Lasagna, the fiber
// picker): the catalog that names the volume is chosen, else loaded in the
// background; when it cannot be loaded the user sees an error naming the volume,
// can retry, and nothing opens after Cancel. Runs without the network: VC3D is
// set to work offline.
#include "OpenDataCatalogGate.hpp"

#include <QApplication>
#include <QDir>
#include <QMessageBox>
#include <QPushButton>
#include <QTemporaryDir>
#include <QTimer>
#include <QtTest>

#include <vc_reader/catalog.hpp>

#include "vc/core/types/VolumePkg.hpp"

#include "support/TestProject.hpp"

#include <nlohmann/json.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>

namespace vc3d::opendata {

namespace {

constexpr auto kPrediction =
    "s3://vesuvius-challenge-open-data/PHerc0332/representations/predictions/surfaces/"
    "20251211183505-surface-20260413222639-surface-m7-L2-th0.2.zarr";

// Answers each modal message box with the next of `answers`, keeping what it
// said; `whileShown` runs while a box is open, before it is answered.
class MessageBoxAnswerer : public QObject
{
public:
    explicit MessageBoxAnswerer(QList<QMessageBox::StandardButton> answers, std::function<void()> whileShown = {})
        : _answers(std::move(answers)), _whileShown(std::move(whileShown))
    {
        connect(&_poll, &QTimer::timeout, this, [this] {
            auto* box = qobject_cast<QMessageBox*>(QApplication::activeModalWidget());
            if (!box || box == _answered || _answers.isEmpty()) return;
            _answered = box;
            titles << box->windowTitle();
            texts << box->text();
            icons << box->icon();
            if (_whileShown) _whileShown();
            box->button(_answers.takeFirst())->click();
        });
        _poll.start(10);
    }

    QStringList titles;
    QStringList texts;
    QList<QMessageBox::Icon> icons;

private:
    QList<QMessageBox::StandardButton> _answers;
    std::function<void()> _whileShown;
    QPointer<QMessageBox> _answered;
    QTimer _poll;
};

// A catalog of PHerc 0332's 2.399 um scan, listing its level-2 surface
// prediction or not.
CatalogPtr pherc0332Catalog(bool prediction)
{
    const auto artifact = [](const std::string& type, const std::string& path) {
        nlohmann::json root = {{"type", "s3"}, {"url", "s3://vesuvius-challenge-open-data"}, {"usage", "public-read"}};
        nlohmann::json origin = {{"path", path}, {"access_roots", nlohmann::json::array({root})}};
        nlohmann::json entry = {{"type", type}, {"origins", nlohmann::json::array({origin})}};
        return entry;
    };
    auto data = nlohmann::json::array({artifact("ome-zarr", "PHerc0332/volumes/20251211183505-2.399um-0.2m-78keV-masked.zarr/")});
    if (prediction) {
        auto surface = artifact("surface-prediction-zarr",
                                "PHerc0332/representations/predictions/surfaces/"
                                "20251211183505-surface-20260413222639-surface-m7-L2-th0.2.zarr/");
        surface["parameters"] = {{"model_id", "20260413222639"}, {"level", 2}, {"threshold_value", 0.2}};
        data.push_back(std::move(surface));
    }
    nlohmann::json manifest;
    manifest["samples"]["PHerc0332"]["volumes"]["20251211183505"] = {
        {"id", "20251211183505"}, {"sample_id", "PHerc0332"}, {"suffix", "masked.zarr"},
        {"properties", {{"pixel_size_um", 2.399}}}, {"data", std::move(data)}};
    return std::make_shared<const vcr::catalog::OpenDataManifest>(vcr::catalog::parseOpenDataManifest(manifest.dump()));
}

}  // namespace

class OpenDataCatalogGateTest : public QObject
{
    Q_OBJECT

    QTemporaryDir _root{QDir::current().filePath("catalog-gate-XXXXXX")};

    std::filesystem::path catalogCache() const
    {
        return vcr::catalog::catalogCacheFile(std::string(vcr::catalog::kDefaultManifestUrl));
    }

    // Writes `manifest` as the cached catalog, fresh.
    void writeCache(const nlohmann::json& manifest) const
    {
        const auto cache = catalogCache();
        std::filesystem::create_directories(cache.parent_path());
        std::ofstream(cache) << manifest.dump();
        const auto now = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
        std::ofstream(cache.string() + ".info.json")
            << nlohmann::json{{"source", std::string(vcr::catalog::kDefaultManifestUrl)}, {"checked_at", now}}.dump();
    }

    void removeCache() const
    {
        const auto cache = catalogCache();
        std::filesystem::remove(cache);
        std::filesystem::remove(cache.string() + ".info.json");
    }

private slots:
    void initTestCase()
    {
        QVERIFY(_root.isValid());
        QVERIFY(QDir(_root.path()).mkpath("config"));
        qputenv("VC3D_CONFIG_DIR", _root.filePath("config").toUtf8());
        qputenv("VC_READER_CACHE_DIR", _root.filePath("cache").toUtf8());
        std::ofstream(_root.filePath("config/VC3D.ini").toStdString()) << "[perf]\nremote_offline=on\n";
        QVERIFY(!std::filesystem::exists(catalogCache()));
    }

    void locationsOutsideTheBucketNeedNoCatalog()
    {
        MessageBoxAnswerer answerer({QMessageBox::Cancel});
        const auto catalog = catalogForOpenDataLocations(
            nullptr, QStringLiteral("Attach Remote Zarr"),
            {"https://dl.ash2txt.org/full-scrolls/Scroll1/volumes/a.zarr", "/data/local.zarr"}, nullptr, true);
        QVERIFY(catalog.has_value());
        QVERIFY(!*catalog);
        QCoreApplication::processEvents();
        QVERIFY(answerer.texts.isEmpty());
    }

    void unloadableCatalogShowsARetryableErrorNamingTheVolume()
    {
        MessageBoxAnswerer answerer({QMessageBox::Retry, QMessageBox::Cancel});
        QString error;
        const auto catalog = catalogForOpenDataLocations(
            nullptr, QStringLiteral("Attach Remote Zarr"), {kPrediction}, nullptr, true, &error);
        QVERIFY(!catalog.has_value());
        // Retry tried again and showed the error again; Cancel left the volume unopened.
        QCOMPARE(answerer.texts.size(), 2);
        for (int i = 0; i < answerer.texts.size(); ++i) {
            QCOMPARE(answerer.titles[i], QStringLiteral("Attach Remote Zarr"));
            QCOMPARE(answerer.icons[i], QMessageBox::Critical);
            QVERIFY(answerer.texts[i].contains(QStringLiteral("The Open Data catalog could not be loaded")));
            QVERIFY(answerer.texts[i].contains(QStringLiteral("VC3D is set to work offline.")));
            QVERIFY(answerer.texts[i].contains(QString::fromUtf8(kPrediction)));
            QVERIFY(answerer.texts[i].contains(QStringLiteral("It was not opened.")));
        }
        QCOMPARE(error, answerer.texts.last());
    }

    void withoutADialogTheFailureIsReported()
    {
        MessageBoxAnswerer answerer({QMessageBox::Retry});
        QString error;
        QVERIFY(!catalogForOpenDataLocations(nullptr, QStringLiteral("Open Project"), {kPrediction}, nullptr, false,
                                             &error)
                     .has_value());
        QVERIFY(error.contains(QString::fromUtf8(kPrediction)));
        QVERIFY(!loadOpenDataCatalog(&error));
        QCOMPARE(error, QStringLiteral("VC3D is set to work offline."));
        QCoreApplication::processEvents();
        QVERIFY(answerer.texts.isEmpty());
    }

    void theCachedCatalogIsUsedWithoutPrompting()
    {
        const auto cache = catalogCache();
        std::filesystem::create_directories(cache.parent_path());
        nlohmann::json manifest;
        manifest["samples"]["PHerc0332"]["volumes"]["20251211183505"] = {
            {"id", "20251211183505"}, {"sample_id", "PHerc0332"}, {"suffix", "masked.zarr"},
            {"data", nlohmann::json::array()}};
        std::ofstream(cache) << manifest.dump();
        const auto now = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
        std::ofstream(cache.string() + ".info.json")
            << nlohmann::json{{"source", std::string(vcr::catalog::kDefaultManifestUrl)}, {"checked_at", now}}.dump();

        MessageBoxAnswerer answerer({QMessageBox::Cancel});
        const auto catalog = catalogForOpenDataLocations(
            nullptr, QStringLiteral("Open Project"), {kPrediction}, nullptr, true);
        QVERIFY(catalog.has_value());
        QVERIFY(*catalog);
        QVERIFY((*catalog)->findSample("PHerc0332"));
        QVERIFY(loadOpenDataCatalog());
        QCoreApplication::processEvents();
        QVERIFY(answerer.texts.isEmpty());
        std::filesystem::remove(cache);
        std::filesystem::remove(cache.string() + ".info.json");
    }

    void theCatalogThatNamesTheLocationsIsChosen()
    {
        const auto listing = pherc0332Catalog(true);
        const auto older = pherc0332Catalog(false);
        const auto otherOlder = pherc0332Catalog(false);
        const std::vector<std::string> prediction{kPrediction};
        // Outside the bucket the project's catalog stands, whatever it is.
        QVERIFY(!chooseCatalog(nullptr, listing, {"/data/a.zarr"}));
        QVERIFY(chooseCatalog(older, listing, {"/data/a.zarr"}) == older);
        // The project's when it names them, else a refreshed one that does.
        QVERIFY(chooseCatalog(listing, older, prediction) == listing);
        QVERIFY(chooseCatalog(older, listing, prediction) == listing);
        QVERIFY(chooseCatalog(nullptr, listing, prediction) == listing);
        // The region-less endpoint is the same store.
        const std::vector<std::string> alias{
            "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0332/representations/"
            "predictions/surfaces/20251211183505-surface-20260413222639-surface-m7-L2-th0.2.zarr"};
        QVERIFY(chooseCatalog(older, listing, alias) == listing);
        // Neither names them: the project's, so the lookup names the missing entry;
        // nothing when there is no catalog to look in.
        QVERIFY(chooseCatalog(older, otherOlder, prediction) == older);
        QVERIFY(chooseCatalog(nullptr, older, prediction) == older);
        QVERIFY(!chooseCatalog(nullptr, nullptr, prediction));
    }

    void aWorkerTriesTheRefreshedCacheOnlyWhenItIsAnother()
    {
        QString error;
        // No catalog anywhere: a download, which fails offline.
        QVERIFY(!newerCatalog(nullptr, &error));
        QCOMPARE(error, QStringLiteral("VC3D is set to work offline."));
        // A project catalog and no cache: nothing newer to try.
        error.clear();
        QVERIFY(!newerCatalog(pherc0332Catalog(false), &error));
        QVERIFY(error.isEmpty());

        nlohmann::json manifest;
        manifest["samples"]["PHerc0332"]["volumes"]["20251211183505"] = {
            {"id", "20251211183505"}, {"sample_id", "PHerc0332"}, {"suffix", "masked.zarr"},
            {"data", nlohmann::json::array()}};
        writeCache(manifest);
        const auto cached = loadOpenDataCatalog();
        QVERIFY(cached);
        QVERIFY(newerCatalog(pherc0332Catalog(false)) == cached);
        QVERIFY(newerCatalog(nullptr) == cached);
        QVERIFY(!newerCatalog(cached));
        removeCache();
    }

    void theCachedFileIsReadInAWorker()
    {
        MessageBoxAnswerer answerer({QMessageBox::Cancel});
        const auto listing = pherc0332Catalog(true);
        writeCache(listing->raw);
        // Not read yet: the GUI thread's lookup finds nothing and reads nothing.
        QVERIFY(!vcr::catalog::loadedManifest(catalogCache()));
        QVERIFY(!knownCatalogFor(nullptr, {kPrediction}));
        QVERIFY(!vcr::catalog::loadedManifest(catalogCache()));

        // Opening a project waits for the worker with the event loop running.
        bool eventsRan = false;
        QTimer::singleShot(0, this, [&] { eventsRan = true; });
        const auto opened = catalogForOpenDataLocations(
            nullptr, QStringLiteral("Open Project"), {kPrediction}, pherc0332Catalog(false), true);
        QVERIFY(eventsRan);
        QVERIFY(opened && *opened);
        // The cached file names the volume and the project's catalog did not.
        QVERIFY(vc::project::catalogNames(opened->get(), kPrediction));
        // In memory from now on, one copy for every reader.
        QVERIFY(vcr::catalog::loadedManifest(catalogCache()) == *opened);
        QVERIFY(knownCatalogFor(nullptr, {kPrediction}) == *opened);
        QVERIFY(cachedCatalogInWorker() == *opened);
        removeCache();
        QVERIFY(!vcr::catalog::loadedManifest(catalogCache()));
        QVERIFY(!cachedCatalogInWorker());
        QCoreApplication::processEvents();
        QVERIFY(answerer.texts.isEmpty());
    }

    void withoutADialogNoEventsRun()
    {
        // `VC3D --project` and agent-bridge opens: a startup timer or another agent
        // request must not run before the project is open.
        const auto project = vc::test::createTestProject().path;
        QVERIFY(VolumePkg::open(project, {.deferResolution = true})
                    ->addVolumeEntry(kPrediction, {std::string(vc::project::kAnonymousRemoteAuthTag)}));

        bool eventsRan = false;
        QTimer::singleShot(0, this, [&] { eventsRan = true; });
        QString error;
        // No cache: the download fails, offline.
        QVERIFY(!catalogForProject(project, &error));
        QCOMPARE(error, QStringLiteral("VC3D is set to work offline."));
        QVERIFY(!catalogForOpenDataLocations(nullptr, QStringLiteral("Open Project"), {kPrediction}, nullptr, false));

        // A cached file that is not in memory yet: another size than the tests below write,
        // which tell files apart by size and time.
        auto cached = pherc0332Catalog(true)->raw;
        cached["test"] = "read without events";
        writeCache(cached);
        QVERIFY(!vcr::catalog::loadedManifest(catalogCache()));
        const auto opened = catalogForOpenDataLocations(
            nullptr, QStringLiteral("Open Project"), {kPrediction}, nullptr, false);
        QVERIFY(opened && *opened);
        QVERIFY(vc::project::catalogNames(opened->get(), kPrediction));
        QVERIFY(catalogForProject(project) == *opened);
        QVERIFY(!eventsRan);
        removeCache();
        QCoreApplication::processEvents();
        QVERIFY(eventsRan);
    }

    void aRequestReadsARefreshedCacheBeforeTheProjectsCatalogIsUsed()
    {
        MessageBoxAnswerer answerer({QMessageBox::Cancel});
        // Other bytes than the test above wrote, so this version is not in memory.
        auto refreshed = pherc0332Catalog(true)->raw;
        refreshed["test"] = "refreshed";
        writeCache(refreshed);
        QObject context;
        const auto older = pherc0332Catalog(false);
        std::optional<CatalogPtr> result;
        requestOpenDataCatalog(&context, nullptr, QStringLiteral("Attach Volume"), {kPrediction}, older, {},
                               [&](std::optional<CatalogPtr> catalog) { result = std::move(catalog); });
        QVERIFY(!result.has_value());
        QTRY_VERIFY_WITH_TIMEOUT(result.has_value(), 10000);
        QVERIFY(vc::project::catalogNames(result->get(), kPrediction));
        removeCache();
        QVERIFY(answerer.texts.isEmpty());
    }

    void aProjectThatNeedsAnUnloadableCatalogIsNotOpened()
    {
        const auto project = vc::test::createTestProject();
        // Nothing in the bucket: opens without a catalog.
        QVERIFY(openProjectWithCatalog(project.path, nullptr).pkg);

        QVERIFY(project.open({.deferResolution = true})
                    ->addVolumeEntry(kPrediction, {std::string(vc::project::kAnonymousRemoteAuthTag)}));
        const auto refused = openProjectWithCatalog(project.path, nullptr);
        QVERIFY(!refused.pkg);
        QVERIFY(refused.catalogUnavailableLocation.contains(QStringLiteral("20251211183505-surface")));
        QCOMPARE(refused.catalogLoadError, QStringLiteral("VC3D is set to work offline."));

        // A loaded catalog that omits the volume opens the project and names the volume.
        const auto omitted = openProjectWithCatalog(project.path, pherc0332Catalog(false));
        QVERIFY(omitted.pkg);
        QVERIFY(omitted.catalogUnavailableLocation.isEmpty());
        QCOMPARE(omitted.pkg->unopenedOpenDataVolumes().size(), std::size_t(1));
        QVERIFY(omitted.pkg->unopenedOpenDataVolumes().front().failure
                == vc::project::CatalogLookupFailure::NotInCatalog);
    }

    void aRequestedCatalogLoadsInTheBackgroundAndRetriesUntilCancelled()
    {
        MessageBoxAnswerer answerer({QMessageBox::Retry, QMessageBox::Cancel});
        QObject context;
        int calls = 0;
        std::optional<CatalogPtr> result = pherc0332Catalog(true);
        requestOpenDataCatalog(&context, nullptr, QStringLiteral("Attach Remote Zarr"), {kPrediction}, nullptr, {},
                               [&](std::optional<CatalogPtr> catalog) {
                                   ++calls;
                                   result = std::move(catalog);
                               });
        // The load runs in a worker: nothing is answered before control returns.
        QCOMPARE(calls, 0);
        QVERIFY(answerer.texts.isEmpty());
        QTRY_COMPARE_WITH_TIMEOUT(calls, 1, 10000);
        QVERIFY(!result.has_value());
        QCOMPARE(answerer.texts.size(), 2);
        for (const auto& text : answerer.texts) {
            QVERIFY(text.contains(QStringLiteral("VC3D is set to work offline.")));
            QVERIFY(text.contains(QString::fromUtf8(kPrediction)));
        }
        QCOMPARE(answerer.titles, QStringList({QStringLiteral("Attach Remote Zarr"), QStringLiteral("Attach Remote Zarr")}));
    }

    void aKnownCatalogIsGivenAtOnce()
    {
        MessageBoxAnswerer answerer({QMessageBox::Cancel});
        QObject context;
        const auto listing = pherc0332Catalog(true);
        std::optional<CatalogPtr> result;
        requestOpenDataCatalog(&context, nullptr, QStringLiteral("Attach Volume"), {kPrediction}, listing, {},
                               [&](std::optional<CatalogPtr> catalog) { result = std::move(catalog); });
        QVERIFY(result.has_value());
        QVERIFY(*result == listing);
        // Outside the bucket, the project's catalog, even none.
        result.reset();
        requestOpenDataCatalog(&context, nullptr, QStringLiteral("Attach Volume"), {"/data/a.zarr"}, nullptr, {},
                               [&](std::optional<CatalogPtr> catalog) { result = std::move(catalog); });
        QVERIFY(result.has_value());
        QVERIFY(!*result);
        QCoreApplication::processEvents();
        QVERIFY(answerer.texts.isEmpty());
    }

    void aWorkersLoadErrorIsShownFirst()
    {
        MessageBoxAnswerer answerer({QMessageBox::Cancel});
        QObject context;
        int calls = 0;
        std::optional<CatalogPtr> result = pherc0332Catalog(true);
        requestOpenDataCatalog(&context, nullptr, QStringLiteral("Attach Lasagna"), {kPrediction}, nullptr,
                               QStringLiteral("connection reset"), [&](std::optional<CatalogPtr> catalog) {
                                   ++calls;
                                   result = std::move(catalog);
                               });
        QTRY_COMPARE_WITH_TIMEOUT(calls, 1, 10000);
        QVERIFY(!result.has_value());
        QCOMPARE(answerer.texts.size(), 1);
        QVERIFY(answerer.texts.front().contains(QStringLiteral("connection reset")));
        QVERIFY(answerer.texts.front().contains(QString::fromUtf8(kPrediction)));
    }

    void nothingIsDoneForARequesterGoneWhileTheErrorIsShown()
    {
        auto* context = new QObject;
        MessageBoxAnswerer answerer({QMessageBox::Retry}, [&] {
            delete context;
            context = nullptr;
        });
        int calls = 0;
        requestOpenDataCatalog(context, nullptr, QStringLiteral("Attach Remote Zarr"), {kPrediction}, nullptr, {},
                               [&](std::optional<CatalogPtr>) { ++calls; });
        QTRY_VERIFY_WITH_TIMEOUT(!context, 10000);
        // Retry was pressed after the requester went: nothing loads again, nothing is called.
        QTest::qWait(300);
        QCOMPARE(answerer.texts.size(), 1);
        QCOMPARE(calls, 0);
    }
};

}  // namespace vc3d::opendata

QTEST_MAIN(vc3d::opendata::OpenDataCatalogGateTest)
#include "test_open_data_catalog_gate.moc"
