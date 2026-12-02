// The Line Annotation tab's pane frames (PaneBorder, PaneActivity) and its
// toolbar spin-box sizing (SpinBoxFit). Widgets only: no viewers, no GL.
#include "LineAnnotationPaneActivity.hpp"
#include "elements/PaneBorder.hpp"
#include "elements/SpinBoxFit.hpp"

#include <QApplication>
#include <QPushButton>
#include <QStyleFactory>
#include <QtTest/QtTest>

class LineAnnotationPaneWidgetsTest : public QObject
{
    Q_OBJECT
private slots:
    void borderIsARingThatFollowsItsPane()
    {
        QWidget pane;
        pane.resize(200, 100);
        PaneBorder border(&pane);
        const int w = PaneBorder::kWidthPx;
        QCOMPARE(border.geometry(), pane.rect());
        QVERIFY(border.mask().contains(QPoint(0, 0)));
        QVERIFY(border.mask().contains(QPoint(199, 99)));
        QVERIFY(border.mask().contains(QPoint(w - 1, 50)));
        QVERIFY(!border.mask().contains(QPoint(w, w)));
        QVERIFY(!border.mask().contains(QPoint(100, 50)));
        pane.show();
        pane.resize(320, 240);
        QCoreApplication::processEvents();
        QCOMPARE(border.geometry(), pane.rect());
        QVERIFY(border.mask().contains(QPoint(319, 239)));
        QVERIFY(!border.mask().contains(QPoint(199, 99)));
    }

    void borderStaysOnTopAndTakesNoInput()
    {
        QWidget pane;
        pane.resize(200, 100);
        PaneBorder border(&pane);
        QPushButton content(&pane);  // added after the border
        content.setGeometry(pane.rect());
        pane.show();
        QCoreApplication::processEvents();  // the deferred restack
        QCOMPARE(pane.children().last(), static_cast<QObject*>(&border));
        QVERIFY(border.testAttribute(Qt::WA_TransparentForMouseEvents));
        QCOMPARE(border.focusPolicy(), Qt::NoFocus);
        QSignalSpy clicked(&content, &QPushButton::clicked);
        // Through the window, so Qt picks the receiver as it does for a real click.
        QVERIFY(QTest::qWaitForWindowExposed(&pane));
        QCOMPARE(pane.childAt(QPoint(0, 0)), static_cast<QWidget*>(&content));  // under the ring
        QTest::mouseClick(pane.windowHandle(), Qt::LeftButton, {}, QPoint(0, 0));
        QTest::mouseClick(pane.windowHandle(), Qt::LeftButton, {}, QPoint(100, 50));
        QCOMPARE(clicked.count(), 2);
        // It observes its pane's events and never consumes them.
        QEvent resize(QEvent::Resize);
        QVERIFY(!border.eventFilter(&pane, &resize));
    }

    void borderColourIsItsOwnState()
    {
        QWidget pane;
        const QPalette before = pane.palette();
        PaneBorder border(&pane, QColor(110, 110, 110));
        QCOMPARE(border.color(), QColor(110, 110, 110));
        border.setColor(QColor(40, 220, 120));
        QCOMPARE(border.color(), QColor(40, 220, 120));
        border.setColor(QColor(110, 110, 110), true);  // synchronous paint path
        QCOMPARE(border.color(), QColor(110, 110, 110));
        QCOMPARE(pane.palette(), before);
        QVERIFY(border.styleSheet().isEmpty());
    }

    void activityFollowsItsThreeSources()
    {
        vc3d::line_annotation::PaneActivity activity;
        QVERIFY(!activity.active());
        // A solve: reported running, noted stopped early, then confirmed.
        activity.setSolveRunning(true);
        QVERIFY(activity.active());
        activity.noteSolveStopped();
        QVERIFY(!activity.active());
        activity.setSolveRunning(false);
        QVERIFY(!activity.active());
        // A superseded solve: noted stopped, its successor reported running.
        activity.setSolveRunning(true);
        activity.noteSolveStopped();
        activity.setSolveRunning(true);
        QVERIFY(activity.active());
        activity.setSolveRunning(false);
        // Model preparation, on each kind of exit, is one balanced flag.
        activity.setModelPreparing(true);
        QVERIFY(activity.active());
        activity.setModelPreparing(false);
        QVERIFY(!activity.active());
        // Nested synchronous solves, while a solve report says idle.
        activity.enterSynchronousSolve();
        activity.enterSynchronousSolve();
        activity.setSolveRunning(false);
        QVERIFY(activity.active());
        activity.leaveSynchronousSolve();
        QVERIFY(activity.active());
        activity.leaveSynchronousSolve();
        QVERIFY(!activity.active());
        activity.leaveSynchronousSolve();  // unbalanced leave cannot go negative
        activity.enterSynchronousSolve();
        QVERIFY(activity.active());
        activity.leaveSynchronousSolve();
        QVERIFY(!activity.active());
    }

    void spinBoxesAreSizedForRealisticValues()
    {
        QWidget row;
        // The Line Annotation toolbar's three boxes.
        QDoubleSpinBox width(&row);
        width.setRange(0, 1000000);
        width.setDecimals(2);
        width.setSuffix(QStringLiteral(" base vx"));
        width.setSpecialValueText(QStringLiteral("unset"));
        QDoubleSpinBox angle(&row);
        angle.setRange(-180, 180);
        angle.setDecimals(2);
        angle.setSuffix(QStringLiteral(" deg"));
        QSpinBox distance(&row);
        distance.setRange(0, 1000000);
        distance.setSuffix(QStringLiteral(" base vx"));
        distance.setSpecialValueText(QStringLiteral("unlimited"));

        using vc3d::spin_box_fit::fitWidth;
        using vc3d::spin_box_fit::widthForRange;
        const int fullWidth = widthForRange(width, 0.0, 1000000.0);
        const int fullDistance = widthForRange(distance, 0, 1000000);
        fitWidth(&width, 0.0, 999.99);
        fitWidth(&angle, -180.0, 180.0);
        fitWidth(&distance, 0, 99999);
        QCOMPARE(width.minimumWidth(), width.maximumWidth());
        QCOMPARE(width.width(), widthForRange(width, 0.0, 999.99));
        QVERIFY(width.width() < fullWidth);
        QVERIFY(distance.width() < fullDistance);
        // Its real range is already the realistic one.
        QCOMPARE(angle.width(), widthForRange(angle, -180.0, 180.0));
        // The widest realistic texts fit.
        const QFontMetrics metrics(width.font());
        QVERIFY(width.width() > metrics.horizontalAdvance(QStringLiteral("999.99 base vx")));
        QVERIFY(angle.width() > metrics.horizontalAdvance(QStringLiteral("-180.00 deg")));
        QVERIFY(distance.width() > metrics.horizontalAdvance(QStringLiteral("99999 base vx")));
        QVERIFY(distance.width() > metrics.horizontalAdvance(QStringLiteral("unlimited")));
        // Range, value and texts are untouched; a value beyond the fit still holds.
        QCOMPARE(width.maximum(), 1000000.0);
        QCOMPARE(distance.maximum(), 1000000);
        width.setValue(123456.5);
        QCOMPARE(width.value(), 123456.5);
        QCOMPARE(width.suffix(), QStringLiteral(" base vx"));
        // A null box is ignored.
        fitWidth<QSpinBox, int>(nullptr, 0, 1);
    }
};

int main(int argc, char** argv)
{
    QApplication app(argc, argv);
    QApplication::setStyle(QStyleFactory::create(QStringLiteral("Fusion")));
    LineAnnotationPaneWidgetsTest test;
    return QTest::qExec(&test, argc, argv);
}
#include "test_line_annotation_pane_widgets.moc"
