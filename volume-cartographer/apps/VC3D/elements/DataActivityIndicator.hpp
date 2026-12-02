#pragma once

#include "DataActivity.hpp"
#include "DataActivityTracker.hpp"

#include <QColor>
#include <QCoreApplication>
#include <QPainter>
#include <QPainterPath>
#include <QPalette>
#include <QWidget>

// One status-bar icon for a data stream (raw data, fibre predictions,
// Lasagna): orange while it is being downloaded, purple while it is read from
// disk only, grey when nothing is being read.
class DataActivityIndicator : public QWidget
{
    Q_DECLARE_TR_FUNCTIONS(DataActivityIndicator)
public:
    explicit DataActivityIndicator(vc3d::DataStream stream, QWidget* parent = nullptr)
        : QWidget(parent), _stream(stream)
    {
        setFixedSize(18, 16);
        setAccessibleName(streamName());
        // The icons sit in the main window, which is inactive while the Line
        // Annotation window is in use; show the tooltip there too.
        setAttribute(Qt::WA_AlwaysShowToolTips, true);
        updateToolTip();
    }

    vc3d::DataActivityState state() const { return _state; }

    void setState(vc3d::DataActivityState state)
    {
        if (state == _state) {
            return;
        }
        _state = state;
        updateToolTip();
        update();
    }

    QColor color() const
    {
        switch (_state) {
        case vc3d::DataActivityState::Network:
            return QColor(0xf0, 0x8c, 0x00);
        case vc3d::DataActivityState::Cache:
            return QColor(0xa2, 0x5d, 0xdc);
        case vc3d::DataActivityState::Idle:
            break;
        }
        return palette().color(QPalette::Disabled, QPalette::WindowText);
    }

protected:
    void paintEvent(QPaintEvent*) override
    {
        QPainter painter(this);
        painter.setRenderHint(QPainter::Antialiasing, true);
        QPen pen(color(), 1.6);
        pen.setCapStyle(Qt::RoundCap);
        pen.setJoinStyle(Qt::RoundJoin);
        painter.setPen(pen);
        painter.setBrush(Qt::NoBrush);
        const qreal cx = width() / 2.0, cy = height() / 2.0;
        switch (_stream) {
        case vc3d::DataStream::Raw: {
            // A cube: the scan volume.
            const QRectF front(cx - 5.5, cy - 2.5, 8, 8);
            const QPointF shift(3, -3);
            painter.drawRect(front);
            painter.drawLine(front.topLeft(), front.topLeft() + shift);
            painter.drawLine(front.topRight(), front.topRight() + shift);
            painter.drawLine(front.bottomRight(), front.bottomRight() + shift);
            painter.drawLine(front.topLeft() + shift, front.topRight() + shift);
            painter.drawLine(front.topRight() + shift, front.bottomRight() + shift);
            break;
        }
        case vc3d::DataStream::Fiber: {
            // One wavy strand.
            QPainterPath strand(QPointF(cx - 7, cy + 3));
            strand.cubicTo(QPointF(cx - 3, cy - 9), QPointF(cx + 3, cy + 9), QPointF(cx + 7, cy - 3));
            painter.drawPath(strand);
            break;
        }
        case vc3d::DataStream::Lasagna:
            // Stacked sheets.
            for (int layer = -1; layer <= 1; ++layer) {
                const qreal y = cy + layer * 4.0;
                QPainterPath sheet(QPointF(cx - 7, y));
                sheet.quadTo(QPointF(cx, y - 2.5), QPointF(cx + 7, y));
                painter.drawPath(sheet);
            }
            break;
        }
    }

private:
    QString streamName() const
    {
        switch (_stream) {
        case vc3d::DataStream::Fiber:
            return tr("Fiber predictions");
        case vc3d::DataStream::Lasagna:
            return tr("Lasagna");
        case vc3d::DataStream::Raw:
            break;
        }
        return tr("Raw data");
    }

    void updateToolTip()
    {
        const QString what = _state == vc3d::DataActivityState::Network ? tr("downloading")
            : _state == vc3d::DataActivityState::Cache                  ? tr("reading from disk (cache or local data)")
                                                                        : tr("idle");
        setToolTip(tr("%1: %2\nOrange: downloading. Purple: reading from disk only. Grey: nothing being read.\n"
                      "Data already in memory, metadata fetched when a dataset opens, and the fiber-follow "
                      "model's own reads are not shown.")
                       .arg(streamName(), what));
    }

    vc3d::DataStream _stream;
    vc3d::DataActivityState _state = vc3d::DataActivityState::Idle;
};
