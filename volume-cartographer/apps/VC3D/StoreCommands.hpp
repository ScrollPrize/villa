#pragma once

#include <QObject>
#include <QString>

#include <functional>

class CommandCatalog;
class QAction;
class QMenu;

// The File > Stores commands that act on the project rather than on one
// store: attach, create, import and reset. The actions belong to this object,
// not to the menu, so rebuilding the Stores menu (QMenu::clear()) leaves them
// alive and their command catalog entries valid.
class StoreCommands : public QObject
{
    Q_OBJECT

public:
    struct Handlers {
        std::function<void()> attachStore;
        std::function<void()> attachReadOnlyStore;
        std::function<void()> attachHostedStore;
        std::function<void()> newStore;
        std::function<void()> importFromFolder;
        std::function<void()> resetToOpenData;
    };

    // What the commands depend on.
    struct ProjectState {
        bool projectOpen{false};
        bool projectWritable{false};
        bool openDataProject{false};
    };

    explicit StoreCommands(Handlers handlers, QObject* parent = nullptr);

    // Registers every command in category. Registering again is a no-op.
    void registerCommands(CommandCatalog& catalog, const QString& category);

    // Enables each command as its menu entry is enabled. Reset Project to
    // Open Data only applies to a project made from an Open Data sample.
    void setProjectState(const ProjectState& state);

    // The menu entries, in their places in the Stores menu.
    void addAttachActions(QMenu* menu) const;
    void addImportAction(QMenu* menu) const;
    // Adds the reset entry, after a separator, only to an Open Data project.
    void addResetAction(QMenu* menu) const;

    QAction* attachStoreAction() const { return _attachStore; }
    QAction* attachReadOnlyStoreAction() const { return _attachReadOnlyStore; }
    QAction* attachHostedStoreAction() const { return _attachHostedStore; }
    QAction* newStoreAction() const { return _newStore; }
    QAction* importFromFolderAction() const { return _importFromFolder; }
    QAction* resetToOpenDataAction() const { return _resetToOpenData; }

private:
    QAction* makeAction(const QString& text, std::function<void()> handler);

    QAction* _attachStore{nullptr};
    QAction* _attachReadOnlyStore{nullptr};
    QAction* _attachHostedStore{nullptr};
    QAction* _newStore{nullptr};
    QAction* _importFromFolder{nullptr};
    QAction* _resetToOpenData{nullptr};
    bool _openDataProject{false};
};
