// The catalog gate VC3D runs before it opens or attaches an Open Data volume
// (Open Project, Attach Remote Zarr, Attach Lasagna): when the catalog cannot be
// loaded the user sees an error naming the volume, can retry, and nothing opens
// after Cancel. Runs without the network: VC3D is set to work offline.
#include "OpenDataCatalogGate.hpp"

#include <QApplication>
#include <QDir>
#include <QMessageBox>
#include <QPushButton>
#include <QTemporaryDir>
#include <QTimer>
#include <QtTest>

#include <vc_reader/catalog.hpp>

#include <nlohmann/json.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>

namespace vc3d::opendata {

namespace {

constexpr auto kPrediction =
    "s3://vesuvius-challenge-open-data/PHerc0332/representations/predictions/surfaces/"
    "20251211183505-surface-20260413222639-surface-m7-L2-th0.2.zarr";

// Answers each modal message box with the next of `answers`, keeping what it said.
class MessageBoxAnswerer : public QObject
{
public:
    explicit MessageBoxAnswerer(QList<QMessageBox::StandardButton> answers) : _answers(std::move(answers))
    {
        connect(&_poll, &QTimer::timeout, this, [this] {
            auto* box = qobject_cast<QMessageBox*>(QApplication::activeModalWidget());
            if (!box || box == _answered || _answers.isEmpty()) return;
            _answered = box;
            titles << box->windowTitle();
            texts << box->text();
            icons << box->icon();
            box->button(_answers.takeFirst())->click();
        });
        _poll.start(10);
    }

    QStringList titles;
    QStringList texts;
    QList<QMessageBox::Icon> icons;

private:
    QList<QMessageBox::StandardButton> _answers;
    QPointer<QMessageBox> _answered;
    QTimer _poll;
};

}  // namespace

class OpenDataCatalogGateTest : public QObject
{
    Q_OBJECT

    QTemporaryDir _root{QDir::current().filePath("catalog-gate-XXXXXX")};

    std::filesystem::path catalogCache() const
    {
        return vcr::catalog::catalogCacheFile(std::string(vcr::catalog::kDefaultManifestUrl));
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
};

}  // namespace vc3d::opendata

QTEST_MAIN(vc3d::opendata::OpenDataCatalogGateTest)
#include "test_open_data_catalog_gate.moc"
