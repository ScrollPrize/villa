// The status bar's data activity icons: which stream a volume is
// (streamForTags), what a stream's meter means over time
// (DataActivityTracker), the icon widget, and that the icons stay the
// right-most status-bar items. Widgets only: no viewers, no volumes.
#include "DataActivity.hpp"
#include "DataActivityTracker.hpp"
#include "elements/DataActivityIndicator.hpp"

#include <QApplication>
#include <QLabel>
#include <QMainWindow>
#include <QStatusBar>
#include <QtTest/QtTest>

using vc3d::DataActivityState;
using vc3d::DataActivityTracker;
using vc3d::DataStream;

class DataActivityTest : public QObject
{
    Q_OBJECT
private slots:
    void streamComesFromAllOfAVolumesTags()
    {
        const std::vector<std::string> fiber{"fibers/model.lasagna.json", "s3://bucket/other.zarr"};
        const auto stream = [&](std::vector<std::string> tags) { return vc3d::streamForTags(tags, fiber); };
        QCOMPARE(stream({}), DataStream::Raw);
        QCOMPARE(stream({"vc-lasagna-group:pred", "anonymous"}), DataStream::Raw);
        QCOMPARE(stream({"vc-lasagna-manifest:normals/set.lasagna.json"}), DataStream::Lasagna);
        // A dataset no longer listed leaves its tag behind: still Lasagna data.
        QCOMPARE(stream({"vc-lasagna-manifest:gone.lasagna.json"}), DataStream::Lasagna);
        QCOMPARE(stream({"vc-lasagna-manifest:fibers/model.lasagna.json"}), DataStream::Fiber);
        // Several manifests on one volume: a fibre one decides, in any order.
        QCOMPARE(stream({"vc-lasagna-manifest:normals/set.lasagna.json", "vc-lasagna-manifest:s3://bucket/other.zarr"}),
                 DataStream::Fiber);
        QCOMPARE(stream({"vc-lasagna-manifest:s3://bucket/other.zarr", "vc-lasagna-manifest:normals/set.lasagna.json"}),
                 DataStream::Fiber);
        // The whole identity is compared, not a prefix of it.
        QCOMPARE(stream({"vc-lasagna-manifest:fibers/model.lasagna.json.old"}), DataStream::Lasagna);
        // With no fibre datasets in the project every dataset volume is Lasagna.
        QCOMPARE(vc3d::streamForTags({"vc-lasagna-manifest:fibers/model.lasagna.json"}, {}), DataStream::Lasagna);
    }

    void metersAreSharedAndPerStream()
    {
        const auto& meters = vc3d::dataActivity();
        QCOMPARE(&meters, &vc3d::dataActivity());
        QVERIFY(meters.raw && meters.lasagna && meters.fiber);
        QVERIFY(meters.raw != meters.lasagna && meters.lasagna != meters.fiber && meters.raw != meters.fiber);
        QCOMPARE(meters.meter(DataStream::Raw), meters.raw);
        QCOMPARE(meters.meter(DataStream::Lasagna), meters.lasagna);
        QCOMPARE(meters.meter(DataStream::Fiber), meters.fiber);
    }

    void trackerTellsDownloadingFromCacheFromIdle()
    {
        using namespace std::chrono_literals;
        const auto t0 = DataActivityTracker::Clock::time_point{} + 1h;
        const auto hold = DataActivityTracker::kHold;
        {
            DataActivityTracker tracker;
            QCOMPARE(tracker.sample({}, t0), DataActivityState::Idle);
            // A request in flight, with nothing new started: downloading.
            DataActivityTracker::Snapshot s;
            s.networkStarted = 1;
            QCOMPARE(tracker.sample(s, t0 + 250ms), DataActivityState::Network);
            s.networkActive = 1;
            QCOMPARE(tracker.sample(s, t0 + 10s), DataActivityState::Network);
            QCOMPARE(tracker.sample(s, t0 + 20s), DataActivityState::Network);  // a long download
            // It ended: held for a moment, then idle.
            s.networkActive = 0;
            QCOMPARE(tracker.sample(s, t0 + 20s + 250ms), DataActivityState::Network);
            QCOMPARE(tracker.sample(s, t0 + 20s + hold), DataActivityState::Idle);
        }
        {
            // Requests that start and finish between two samples still show.
            DataActivityTracker tracker;
            (void)tracker.sample({}, t0);
            DataActivityTracker::Snapshot s;
            s.networkStarted = 5;
            QCOMPARE(tracker.sample(s, t0 + 250ms), DataActivityState::Network);
            QCOMPARE(tracker.sample(s, t0 + 500ms), DataActivityState::Network);
            QCOMPARE(tracker.sample(s, t0 + 250ms + hold), DataActivityState::Idle);
        }
        {
            // Disk only: completed reads, or one in progress.
            DataActivityTracker tracker;
            (void)tracker.sample({}, t0);
            DataActivityTracker::Snapshot s;
            s.diskCompleted = 3;
            QCOMPARE(tracker.sample(s, t0 + 250ms), DataActivityState::Cache);
            QCOMPARE(tracker.sample(s, t0 + 250ms + hold), DataActivityState::Idle);
            s.diskActive = 1;
            QCOMPARE(tracker.sample(s, t0 + 5s), DataActivityState::Cache);
            QCOMPARE(tracker.sample(s, t0 + 9s), DataActivityState::Cache);  // a slow read
            s.diskActive = 0;
            s.diskCompleted = 4;
            QCOMPARE(tracker.sample(s, t0 + 9s + 250ms), DataActivityState::Cache);
            QCOMPARE(tracker.sample(s, t0 + 9s + 250ms + hold), DataActivityState::Idle);
        }
        {
            // Both at once: downloading outranks the cache, then the cache shows.
            DataActivityTracker tracker;
            (void)tracker.sample({}, t0);
            DataActivityTracker::Snapshot s;
            s.networkActive = 1;
            s.networkStarted = 1;
            s.diskActive = 1;
            QCOMPARE(tracker.sample(s, t0 + 250ms), DataActivityState::Network);
            s.networkActive = 0;
            QCOMPARE(tracker.sample(s, t0 + 250ms + hold), DataActivityState::Cache);
        }
        {
            // A live meter read through the tracker.
            vcr::ActivityMeter meter;
            DataActivityTracker tracker;
            QCOMPARE(tracker.sample(DataActivityTracker::read(meter), t0), DataActivityState::Idle);
            {
                const vcr::NetworkActivity request(&meter);
                QCOMPARE(tracker.sample(DataActivityTracker::read(meter), t0 + 250ms), DataActivityState::Network);
            }
            ++meter.disk_completed;
            QCOMPARE(tracker.sample(DataActivityTracker::read(meter), t0 + 250ms + hold), DataActivityState::Cache);
        }
    }

    void indicatorShowsItsState()
    {
        DataActivityIndicator raw(DataStream::Raw), fiber(DataStream::Fiber), lasagna(DataStream::Lasagna);
        QVERIFY(!raw.accessibleName().isEmpty());
        QVERIFY(raw.accessibleName() != fiber.accessibleName() && fiber.accessibleName() != lasagna.accessibleName());
        QCOMPARE(raw.state(), DataActivityState::Idle);
        const QColor idle = raw.color();
        raw.setState(DataActivityState::Network);
        QCOMPARE(raw.color(), QColor(0xf0, 0x8c, 0x00));
        QVERIFY(raw.toolTip().contains(QStringLiteral("downloading")));
        raw.setState(DataActivityState::Cache);
        QCOMPARE(raw.color(), QColor(0xa2, 0x5d, 0xdc));
        raw.setState(DataActivityState::Idle);
        QCOMPARE(raw.color(), idle);
        QVERIFY(idle != QColor(0xf0, 0x8c, 0x00) && idle != QColor(0xa2, 0x5d, 0xdc));
        // Each glyph paints, in every state.
        for (auto* indicator : {&raw, &fiber, &lasagna}) {
            for (auto state : {DataActivityState::Idle, DataActivityState::Cache, DataActivityState::Network}) {
                indicator->setState(state);
                QVERIFY(!indicator->grab().isNull());
            }
        }
    }

    void iconsStayRightMostInTheStatusBar()
    {
        // The order CWindow builds its bar in: permanent labels, the (hidden)
        // growth warning, then the icon group; ordinary widgets are inserted
        // on the left afterwards, and the warning is shown only later.
        QMainWindow window;
        auto* bar = window.statusBar();
        auto* length = new QLabel(QStringLiteral("Fiber length 1.2 cm"));
        auto* cache = new QLabel(QStringLiteral("RAM 1/8 GiB"));
        auto* hosted = new QLabel(QStringLiteral("hosted"));
        auto* warning = new QLabel(QStringLiteral("Surface growth in progress"));
        warning->hide();
        auto* icons = new QWidget;
        icons->setFixedWidth(60);
        for (auto* w : {length, cache, hosted})
            bar->addPermanentWidget(w);
        bar->addPermanentWidget(warning, 1);
        bar->addPermanentWidget(icons);
        bar->insertWidget(0, new QLabel(QStringLiteral("docks")), 0);
        bar->addWidget(new QLabel(QStringLiteral("message")), 1);
        window.resize(1200, 300);
        window.show();
        QVERIFY(QTest::qWaitForWindowExposed(&window));
        QVERIFY(!warning->isVisible());
        const auto rightMost = [&] {
            QCoreApplication::processEvents();
            for (auto* w : {length, cache, hosted, warning})
                if (w->isVisible() && w->geometry().right() >= icons->geometry().left())
                    return false;
            return icons->isVisible();
        };
        QVERIFY(rightMost());
        warning->show();
        QVERIFY(warning->isVisible());
        QVERIFY(rightMost());
    }
};

int main(int argc, char** argv)
{
    QApplication app(argc, argv);
    DataActivityTest test;
    return QTest::qExec(&test, argc, argv);
}
#include "test_data_activity.moc"
