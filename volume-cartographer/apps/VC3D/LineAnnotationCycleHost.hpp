#pragma once
// The cycle approval tab: the approval windows of a cycle's stretches side by
// side, in the order the cycle runs, in one view that scrolls left to right
// (docs/fiber_approval_workflow.md). It owns no approval logic: every stretch
// is a LineAnnotationDialog in approval mode, as a single stretch opens in.
#include <QString>
#include <QWidget>

class QHBoxLayout;
class QScrollArea;
class LineAnnotationDialog;

class LineAnnotationCycleHost : public QWidget
{
    Q_OBJECT

public:
    explicit LineAnnotationCycleHost(QWidget* parent = nullptr);
    // Appends a stretch's window at a fixed width, under `heading`. The host
    // closes when its last window is gone.
    void addStretch(LineAnnotationDialog* dialog, int width, const QString& heading);
    [[nodiscard]] int stretchCount() const { return _stretches; }
    // Brings the stretch at `index` into view.
    void showStretch(int index);

private:
    QScrollArea* _scroll = nullptr;
    QHBoxLayout* _row = nullptr;
    int _stretches = 0;
};
