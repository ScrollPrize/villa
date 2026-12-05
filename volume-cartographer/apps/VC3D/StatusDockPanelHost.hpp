#pragma once

#include <QPoint>
#include <QPointer>
#include <QSize>
#include <QWidget>

#include <vector>

class QAction;
class QDockWidget;
class QFrame;
class QHBoxLayout;
class QPushButton;
class QStackedWidget;
class QToolButton;
class QTimer;
class QVBoxLayout;

class StatusDockPanelHost final : public QWidget
{
    Q_OBJECT

public:
    explicit StatusDockPanelHost(QWidget* centralWidget, QWidget* parent = nullptr);
    ~StatusDockPanelHost() override;

    QWidget* takeBarWidget();
    void addDock(QDockWidget* dock);
    // Action that opens dock's panel as a click on its status bar button
    // does, putting a closed button back in the bar first. Null when dock is
    // not in the host.
    QAction* openAction(QDockWidget* dock) const;
    // Expands the dock's panel (or raises it when detached), restoring its bar
    // button first if the user closed it.
    void showDock(QDockWidget* dock);
    // The content can live in the attached page or in a detached dock. Callers
    // must not infer ownership or detachment from the empty QDockWidget shell.
    QWidget* contentForDock(QDockWidget* dock) const;
    QWidget* panelWidgetForDock(QDockWidget* dock) const;
    bool isDockDetached(QDockWidget* dock) const;
    // Reuses the same lifecycle as the host's Detach/Attach menu, then shows it.
    // Unknown docks are refused without changing any widget.
    bool setDockDetached(QDockWidget* dock, bool detached);

    // A dock added here is an empty, hidden QDockWidget; its content sits on
    // a page of the panel that opens above its bar button. panelPage() is
    // that page (nullptr when the dock is not here or is detached).
    // expandedDock() is the dock whose panel is open. expandDock() opens a
    // dock's panel as its bar button does (false when the dock is detached
    // or closed from the bar); collapsePanel() closes the open panel.
    QWidget* panelPage(const QDockWidget* dock) const;
    QDockWidget* expandedDock() const;
    bool expandDock(QDockWidget* dock);
    void collapsePanel();

protected:
    bool eventFilter(QObject* watched, QEvent* event) override;

private:
    struct Item {
        QPointer<QDockWidget> dock;
        QPointer<QWidget> content;
        QPointer<QWidget> page;
        QPointer<QPushButton> button;
        QPointer<QToolButton> pinButton;
        QPointer<QAction> openAction;
        QSize panelSize;
        bool visibleInBar = true;
        bool pinned = false;
        bool detached = false;
        bool userSized = false;
    };

    Item* itemForDock(QDockWidget* dock);
    const Item* itemForDock(QDockWidget* dock) const;
    int itemIndex(const Item& item) const;
    void toggleItem(Item& item);
    void openItem(Item& item);
    void expandItem(Item& item);
    void collapseCurrent();
    void detachItem(Item& item);
    void attachItem(Item& item, bool expand);
    void setItemVisibleInBar(Item& item, bool visible);
    void syncViewAction(Item& item);
    void showItemMenu(Item& item, const QPoint& globalPos);
    void updateButton(Item& item);
    void showPanelForItem(Item& item);
    void positionPanelForItem(Item& item);
    void hidePanel();
    int expandedPanelHeight() const;
    bool globalPointInsidePanelOrBar(const QPoint& globalPos) const;
    QString settingsKeyForItem(const Item& item) const;
    QString visibilitySettingsKeyForItem(const Item& item) const;
    void loadPanelSize(Item& item);
    void savePanelSize(const Item& item) const;
    bool loadItemVisibleInBar(const Item& item) const;
    void saveItemVisibleInBar(const Item& item) const;
    QString itemSettingsId(const Item& item) const;
    void loadItemOrder();
    void saveItemOrder() const;
    void rebuildBarLayout();
    int itemIndexForButton(const QPushButton* button) const;
    int reorderDropIndexAtGlobalPoint(const QPoint& globalPos) const;
    void moveItem(int from, int to);
    void setButtonDragArmed(QPushButton* button, bool armed);
    void resetButtonDragState(bool resetPressedVisual);
    enum class ResizeMode {
        None,
        Width,
        Height,
        Both
    };
    ResizeMode resizeModeAtGlobalPoint(const QPoint& globalPos) const;
    void updateResizeCursor(const QPoint& globalPos);
    void setResizeFeedback(ResizeMode mode);

    QVBoxLayout* _layout{nullptr};
    QFrame* _panelFrame{nullptr};
    QStackedWidget* _stack{nullptr};
    QFrame* _barFrame{nullptr};
    QHBoxLayout* _barLayout{nullptr};
    std::vector<Item> _items;
    int _currentIndex{-1};
    bool _positioningPanel{false};
    bool _resizingPanel{false};
    ResizeMode _resizeMode{ResizeMode::None};
    QPoint _resizeStartGlobal;
    QSize _resizeStartSize;
    QTimer* _dragArmTimer{nullptr};
    QPointer<QPushButton> _dragButton;
    QPoint _dragStartGlobal;
    bool _buttonDragArmed{false};
    bool _draggingButton{false};
    ResizeMode _resizeFeedbackMode{ResizeMode::None};
    bool _resizeCursorOverridden{false};
};
