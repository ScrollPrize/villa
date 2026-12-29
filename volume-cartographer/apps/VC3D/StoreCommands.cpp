#include "StoreCommands.hpp"

#include "CommandCatalog.hpp"

#include <QAction>
#include <QMenu>

#include <utility>

StoreCommands::StoreCommands(Handlers handlers, QObject* parent)
    : QObject(parent)
{
    _attachStore = makeAction(tr("Attach Store..."), std::move(handlers.attachStore));
    _attachReadOnlyStore = makeAction(tr("Attach Read-only Store..."), std::move(handlers.attachReadOnlyStore));
    _attachHostedStore = makeAction(tr("Attach Hosted Store..."), std::move(handlers.attachHostedStore));
    _newStore = makeAction(tr("New Store..."), std::move(handlers.newStore));
    _importFromFolder = makeAction(tr("Import from Folder..."), std::move(handlers.importFromFolder));
    _resetToOpenData = makeAction(tr("Reset Project to Open Data..."), std::move(handlers.resetToOpenData));
    setProjectState({});
}

QAction* StoreCommands::makeAction(const QString& text, std::function<void()> handler)
{
    auto* action = new QAction(text, this);
    if (handler) {
        connect(action, &QAction::triggered, this, [handler = std::move(handler)]() { handler(); });
    }
    return action;
}

void StoreCommands::registerCommands(CommandCatalog& catalog, const QString& category)
{
    catalog.add(QStringLiteral("attach_store"), _attachStore, category);
    catalog.add(QStringLiteral("attach_read_only_store"), _attachReadOnlyStore, category);
    catalog.add(QStringLiteral("attach_hosted_store"), _attachHostedStore, category);
    catalog.add(QStringLiteral("new_store"), _newStore, category);
    catalog.add(QStringLiteral("import_into_store"), _importFromFolder, category);
    catalog.add(QStringLiteral("reset_project_to_open_data"), _resetToOpenData, category);
}

void StoreCommands::setProjectState(const ProjectState& state)
{
    _openDataProject = state.projectOpen && state.openDataProject;
    _attachStore->setEnabled(state.projectOpen);
    _attachReadOnlyStore->setEnabled(state.projectOpen);
    _attachHostedStore->setEnabled(state.projectOpen);
    _newStore->setEnabled(state.projectOpen);
    _importFromFolder->setEnabled(state.projectOpen);
    _resetToOpenData->setEnabled(_openDataProject && state.projectWritable);
}

void StoreCommands::addAttachActions(QMenu* menu) const
{
    menu->addAction(_attachStore);
    menu->addAction(_attachReadOnlyStore);
    menu->addAction(_attachHostedStore);
    menu->addAction(_newStore);
}

void StoreCommands::addImportAction(QMenu* menu) const
{
    menu->addAction(_importFromFolder);
}

void StoreCommands::addResetAction(QMenu* menu) const
{
    if (!_openDataProject) {
        return;
    }
    menu->addSeparator();
    menu->addAction(_resetToOpenData);
}
