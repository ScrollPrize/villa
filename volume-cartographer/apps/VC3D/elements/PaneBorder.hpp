#pragma once

#include <QColor>
#include <QEvent>
#include <QPainter>
#include <QPointer>
#include <QRegion>
#include <QTimer>
#include <QWidget>

// A coloured ring on the edge of the pane it is a child of. The widget is
// masked to the ring, so it covers nothing else of the pane, takes no input
// and no focus, and follows the pane's size. Its colour is plain state set by
// the owner; no palette or style sheet is involved, so nothing is inherited by
// the pane's own children.
class PaneBorder : public QWidget
{
public:
    static constexpr int kWidthPx = 2;

    explicit PaneBorder(QWidget* pane, QColor color = QColor(110, 110, 110))
        : QWidget(pane), _color(color)
    {
        setAttribute(Qt::WA_TransparentForMouseEvents, true);
        setAttribute(Qt::WA_NoSystemBackground, true);
        setFocusPolicy(Qt::NoFocus);
        if (pane) {
            pane->installEventFilter(this);
        }
        fitToPane();
        show();
    }

    QColor color() const { return _color; }

    // repaintNow paints before returning: for a caller about to block the GUI thread.
    void setColor(const QColor& color, bool repaintNow = false)
    {
        if (color != _color) {
            _color = color;
            if (!repaintNow) {
                update();
            }
        }
        if (repaintNow) {
            repaint();
        }
    }

    bool eventFilter(QObject* watched, QEvent* event) override
    {
        if (watched == parentWidget()) {
            if (event->type() == QEvent::Resize || event->type() == QEvent::Show) {
                fitToPane();
            } else if (event->type() == QEvent::ChildAdded) {
                // The new child is not fully constructed yet; restack after it is.
                QTimer::singleShot(0, this, [this] { raise(); });
            }
        }
        return false;  // observe only
    }

protected:
    void paintEvent(QPaintEvent*) override
    {
        QPainter painter(this);
        painter.fillRect(rect(), _color);
    }

private:
    void fitToPane()
    {
        const auto* pane = parentWidget();
        if (!pane) {
            return;
        }
        const QRect outer = pane->rect();
        setGeometry(outer);
        setMask(QRegion(outer) - QRegion(outer.adjusted(kWidthPx, kWidthPx, -kWidthPx, -kWidthPx)));
        raise();
    }

    QColor _color;
};
