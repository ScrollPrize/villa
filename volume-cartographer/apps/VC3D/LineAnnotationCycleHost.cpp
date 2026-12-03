#include "LineAnnotationCycleHost.hpp"

#include "LineAnnotationDialog.hpp"

#include <QHBoxLayout>
#include <QLabel>
#include <QScrollArea>
#include <QScrollBar>
#include <QVBoxLayout>

LineAnnotationCycleHost::LineAnnotationCycleHost(QWidget* parent) : QWidget(parent)
{
    setAttribute(Qt::WA_DeleteOnClose);
    setObjectName(QStringLiteral("lineAnnotationCycleHost"));
    auto* layout = new QVBoxLayout(this);
    layout->setContentsMargins(0, 0, 0, 0);
    _scroll = new QScrollArea(this);
    _scroll->setObjectName(QStringLiteral("lineAnnotationCycleScroll"));
    _scroll->setWidgetResizable(true);
    _scroll->setVerticalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    _scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOn);
    auto* content = new QWidget(_scroll);
    _row = new QHBoxLayout(content);
    _row->setContentsMargins(0, 0, 0, 0);
    _row->setSpacing(8);
    _row->addStretch(1);
    _scroll->setWidget(content);
    layout->addWidget(_scroll);
}

void LineAnnotationCycleHost::addStretch(LineAnnotationDialog* dialog, int width, const QString& heading)
{
    if (!dialog) return;
    auto* column = new QWidget(_scroll->widget());
    column->setObjectName(QStringLiteral("lineAnnotationCycleStretch"));
    column->setFixedWidth(width);
    auto* layout = new QVBoxLayout(column);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(0);
    auto* title = new QLabel(heading, column);
    title->setMargin(3);
    title->setStyleSheet(QStringLiteral("font-weight: bold;"));
    layout->addWidget(title);
    layout->addWidget(dialog, 1);
    _row->insertWidget(_row->count() - 1, column);
    ++_stretches;
    // A window that closes takes its column along; the last one, the tab.
    connect(dialog, &QObject::destroyed, this, [this, column]() {
        column->deleteLater();
        if (--_stretches <= 0) close();
    });
}

void LineAnnotationCycleHost::showStretch(int index)
{
    if (index < 0 || index >= _row->count() - 1) return;
    if (auto* column = _row->itemAt(index)->widget())
        _scroll->horizontalScrollBar()->setValue(column->x());
}
