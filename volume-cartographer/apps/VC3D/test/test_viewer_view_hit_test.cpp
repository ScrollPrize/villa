// CVolumeViewerView answers "is the pointer over an embedded widget" as
// QGraphicsView::itemAt() does, and dispatches pointer events, without testing
// the shape of the contours in the scene (a path item's shape is its whole path
// stroked anew). VC_VIEW_HIT_TEST_BENCH=<points> also prints timings.

#include <QtTest/QtTest>

#include <QApplication>
#include <QContextMenuEvent>
#include <QElapsedTimer>
#include <QGraphicsPathItem>
#include <QGraphicsProxyWidget>
#include <QGraphicsRectItem>
#include <QGraphicsScene>
#include <QGraphicsTextItem>
#include <QHelpEvent>
#include <QPushButton>
#include <QWheelEvent>

#include "volume_viewers/CVolumeViewerView.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {

constexpr int kWidth = 320;
constexpr int kHeight = 240;

struct CountingPath : QGraphicsPathItem {
    using QGraphicsPathItem::QGraphicsPathItem;
    mutable int shapes = 0;
    QPainterPath shape() const override
    {
        ++shapes;
        return QGraphicsPathItem::shape();
    }
};

// A slice view (scene units are viewport pixels) holding a spiral contour.
struct Stage {
    QGraphicsScene scene;
    CVolumeViewerView view;
    CountingPath* contour = nullptr;
    explicit Stage(int points = 3000)
    {
        scene.setSceneRect(0, 0, kWidth, kHeight);
        scene.setItemIndexMethod(QGraphicsScene::NoIndex);
        view.setScene(&scene);
        view.setFrameShape(QFrame::NoFrame);
        view.setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
        view.setVerticalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
        view.setAlignment(Qt::AlignLeft | Qt::AlignTop);
        view.resize(kWidth, kHeight);
        QPainterPath path;
        for (int i = 0; i < points; ++i) {
            const double angle = 2.0 * M_PI * 12.0 * double(i) / double(points - 1);
            const QPointF p(kWidth / 2.0 + (3.0 + 1.5 * angle) * std::cos(angle),
                            kHeight / 2.0 + (3.0 + 1.5 * angle) * std::sin(angle));
            if (i == 0) path.moveTo(p); else path.lineTo(p);
        }
        contour = new CountingPath(path);
        contour->setPen(QPen(QColor(255, 60, 200, 128), 2.5));
        scene.addItem(contour);
    }
    QGraphicsProxyWidget* addButton(QPointF at, qreal z)
    {
        auto* button = new QPushButton(QStringLiteral("Apply"));
        button->resize(90, 34);
        QGraphicsProxyWidget* proxy = scene.addWidget(button);
        proxy->setZValue(z);
        proxy->setPos(at);
        return proxy;
    }
};

struct SceneEvents : QObject {
    QEvent::Type type;
    int count = 0;
    explicit SceneEvents(QEvent::Type t) : type(t) {}
    bool eventFilter(QObject*, QEvent* event) override
    {
        if (event->type() == type) ++count;
        return false;
    }
};

} // namespace

class ViewerViewHitTest : public QObject
{
    Q_OBJECT

private slots:
    void matchesItemAt()
    {
        Stage stage;
        stage.addButton({40, 30}, 10000.0);
        stage.addButton({200, 150}, 50.0);  // partly under another item
        stage.scene.addRect(QRectF(190, 160, 60, 12), QPen(Qt::NoPen), QBrush(Qt::red))->setZValue(60.0);
        stage.addButton({120, 200}, 50.0)->hide();

        auto viaItemAt = [&](const QPointF& p) {
            for (QGraphicsItem* item = stage.view.itemAt(p.toPoint()); item; item = item->parentItem())
                if (qgraphicsitem_cast<QGraphicsProxyWidget*>(item)) return true;
            return false;
        };
        for (const bool scaled : {false, true}) {
            if (scaled) stage.view.scale(0.5, 0.5);
            int inside = 0, outside = 0;
            for (int y = 0; y < kHeight; y += 3)
                for (int x = 0; x < kWidth; x += 3) {
                    const QPointF p(x + 0.4, y + 0.6);
                    const bool expected = viaItemAt(p);
                    QCOMPARE(stage.view.pointInSceneWidget(p), expected);
                    ++(expected ? inside : outside);
                }
            QVERIFY(inside > 50);
            QVERIFY(outside > 300);
        }
    }

    void awayFromWidgetsNoShapeIsTested()
    {
        Stage stage;
        stage.addButton({4, 4}, 10000.0);
        stage.view.show();
        QVERIFY(QTest::qWaitForWindowExposed(&stage.view));
        QWidget* viewport = stage.view.viewport();

        const QPoint away(200, 150);
        const QPoint global = viewport->mapToGlobal(away);
        (void)stage.view.itemAt(away);
        QVERIFY(stage.contour->shapes > 0);  // what each of the events below used to cost
        stage.contour->shapes = 0;

        QVERIFY(!stage.view.pointInSceneWidget(QPointF(away)));
        QWheelEvent wheel(QPointF(away), QPointF(global), QPoint(), QPoint(0, 120), Qt::NoButton, Qt::NoModifier,
                          Qt::NoScrollPhase, false);
        QApplication::sendEvent(viewport, &wheel);
        QTest::mouseClick(viewport, Qt::LeftButton, Qt::NoModifier, away);
        QTest::mousePress(viewport, Qt::RightButton, Qt::NoModifier, away);
        QContextMenuEvent menu(QContextMenuEvent::Mouse, away, global);
        QApplication::sendEvent(viewport, &menu);
        QVERIFY(!menu.isAccepted());
        QTest::mouseRelease(viewport, Qt::RightButton, Qt::NoModifier, away);
        QHelpEvent help(QEvent::ToolTip, away, global);
        QApplication::sendEvent(viewport, &help);
        for (const Qt::MouseButton button : {Qt::RightButton, Qt::MiddleButton}) {
            QTest::mouseDClick(viewport, button, Qt::NoModifier, away);
            QTest::mouseRelease(viewport, button, Qt::NoModifier, away);  // QtTest leaves it pressed
        }
        QCOMPARE(stage.contour->shapes, 0);

        // An item with a tooltip, and the keyboard's menu key, still go to the scene.
        stage.scene.addRect(QRectF(190, 140, 30, 30))->setToolTip(QStringLiteral("a label"));
        QHelpEvent labelHelp(QEvent::ToolTip, away, global);
        QApplication::sendEvent(viewport, &labelHelp);
        QVERIFY(stage.contour->shapes > 0);
        stage.contour->shapes = 0;
        QContextMenuEvent keyMenu(QContextMenuEvent::Keyboard, away, global);
        QApplication::sendEvent(viewport, &keyMenu);
        QVERIFY(stage.contour->shapes > 0);
    }

    // The scene still gets the events something in it could take.
    void sceneGetsWhatItCouldTake()
    {
        Stage stage;
        QGraphicsProxyWidget* proxy = stage.addButton({200, 150}, 50.0);
        stage.scene.addRect(QRectF(190, 140, 110, 60), QPen(Qt::NoPen), QBrush(Qt::blue))->setZValue(60.0);
        QGraphicsTextItem* label = stage.scene.addText(QStringLiteral("4 | 5"));
        label->setPos(250, 20);
        stage.view.show();
        stage.view.activateWindow();
        QVERIFY(QTest::qWaitForWindowActive(&stage.view));
        QWidget* viewport = stage.view.viewport();
        const QPoint overWidget(230, 170), empty(60, 60);
        const QPoint onLabel = stage.view.mapFromScene(label->sceneBoundingRect().center());
        auto global = [&](QPoint p) { return viewport->mapToGlobal(p); };

        // A widget lying under another item: menu and tooltip events reach the scene,
        // also when the event's stored position is stale and only the global one is over it.
        SceneEvents menus(QEvent::GraphicsSceneContextMenu), helps(QEvent::GraphicsSceneHelp),
            doubles(QEvent::GraphicsSceneMouseDoubleClick);
        for (SceneEvents* filter : {&menus, &helps, &doubles}) stage.scene.installEventFilter(filter);
        QVERIFY(!stage.view.pointInSceneWidget(QPointF(overWidget)));
        for (const QPoint stored : {overWidget, empty}) {
            QContextMenuEvent menu(QContextMenuEvent::Mouse, stored, global(overWidget));
            QApplication::sendEvent(viewport, &menu);
            QHelpEvent help(QEvent::ToolTip, stored, global(overWidget));
            QApplication::sendEvent(viewport, &help);
        }
        QCOMPARE(menus.count, 2);
        QCOMPARE(helps.count, 2);
        QHelpEvent awayHelp(QEvent::ToolTip, empty, global(empty));
        QApplication::sendEvent(viewport, &awayHelp);
        QCOMPARE(helps.count, 2);

        // Another button's double click away from widgets: the scene gets it while an
        // item has the focus (and takes the focus away), not afterwards, and over a text item.
        proxy->setFocus();
        QVERIFY(proxy->hasFocus());
        auto middleDoubleClick = [&](QPoint at) {
            doubles.count = 0;
            QTest::mouseDClick(viewport, Qt::MiddleButton, Qt::NoModifier, at);
            QTest::mouseRelease(viewport, Qt::MiddleButton, Qt::NoModifier, at);
            return doubles.count;
        };
        QVERIFY(middleDoubleClick(empty) > 0);
        QVERIFY(!stage.scene.focusItem());
        QCOMPARE(middleDoubleClick(empty), 0);
        QVERIFY(middleDoubleClick(onLabel) > 0);
    }

    // Not a check: the hit test for a contour of VC_VIEW_HIT_TEST_BENCH points.
    void benchmark()
    {
        const int points = qEnvironmentVariableIntValue("VC_VIEW_HIT_TEST_BENCH");
        if (points <= 0) QSKIP("set VC_VIEW_HIT_TEST_BENCH=<points> to time a contour");
        Stage stage(points);
        const QPointF pointer(kWidth * 0.31, kHeight * 0.57);
        auto time = [](const auto& work) {
            std::vector<double> ms;
            for (int i = 0; i < 11; ++i) {
                QElapsedTimer timer;
                timer.start();
                work();
                ms.push_back(double(timer.nsecsElapsed()) / 1.0e6);
            }
            std::sort(ms.begin(), ms.end());
            return ms;
        };
        const auto before = time([&] { (void)stage.view.itemAt(pointer.toPoint()); });
        const auto after = time([&] { (void)stage.view.pointInSceneWidget(pointer); });
        std::printf("BENCH %d points, ms min/median/max, n=11\n"
                    "  itemAt():             %.4f / %.4f / %.4f\n"
                    "  pointInSceneWidget(): %.4f / %.4f / %.4f\n",
                    points, before[0], before[5], before[10], after[0], after[5], after[10]);
        std::fflush(stdout);
    }
};

QTEST_MAIN(ViewerViewHitTest)
#include "test_viewer_view_hit_test.moc"
