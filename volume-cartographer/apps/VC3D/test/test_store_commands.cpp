#include "CommandCatalog.hpp"
#include "CommandPalette.hpp"
#include "StoreCommands.hpp"

#include <QAction>
#include <QMenu>
#include <QPointer>
#include <QtTest/QtTest>

#include <memory>

namespace {

const QStringList kStoreIds{
    QStringLiteral("attach_store"),
    QStringLiteral("attach_read_only_store"),
    QStringLiteral("attach_hosted_store"),
    QStringLiteral("new_store"),
    QStringLiteral("import_into_store"),
    QStringLiteral("reset_project_to_open_data"),
};

QStringList ids(const std::vector<CommandInfo>& commands)
{
    QStringList result;
    for (const auto& command : commands) {
        result.append(command.id);
    }
    return result;
}

QStringList titles(const std::vector<CommandInfo>& commands)
{
    QStringList result;
    for (const auto& command : commands) {
        result.append(command.title);
    }
    return result;
}

QStringList menuTexts(const QMenu& menu)
{
    QStringList result;
    for (const QAction* action : menu.actions()) {
        if (!action->isSeparator()) {
            result.append(action->text());
        }
    }
    return result;
}

// Rebuilds the menu as MenuActionController::refreshStoresMenu does: clear,
// then the attach entries, a menu-owned entry, the import entry and the reset
// entry.
void rebuild(QMenu& menu, const StoreCommands& commands)
{
    menu.clear();
    commands.addAttachActions(&menu);
    menu.addSeparator();
    menu.addAction(QStringLiteral("Show Surfaces From"));
    commands.addImportAction(&menu);
    commands.addResetAction(&menu);
}

} // namespace

class StoreCommandsTest : public QObject
{
    Q_OBJECT

private slots:
    void registersEveryStoreCommand()
    {
        CommandCatalog catalog;
        StoreCommands commands(StoreCommands::Handlers{});
        commands.registerCommands(catalog, QStringLiteral("Stores"));

        QCOMPARE(ids(catalog.commands()), kStoreIds);
        QCOMPARE(titles(catalog.commands()),
                 (QStringList{QStringLiteral("Attach Store..."), QStringLiteral("Attach Read-only Store..."),
                              QStringLiteral("Attach Hosted Store..."), QStringLiteral("New Store..."),
                              QStringLiteral("Import from Folder..."),
                              QStringLiteral("Reset Project to Open Data...")}));
        for (const auto& command : catalog.commands()) {
            QCOMPARE(command.category, QStringLiteral("Stores"));
        }

        // Registering again, as a second populateMenus would, changes nothing.
        commands.registerCommands(catalog, QStringLiteral("Stores"));
        QCOMPARE(ids(catalog.commands()), kStoreIds);
    }

    void paletteFindsAttachAndNewStore()
    {
        CommandCatalog catalog;
        StoreCommands commands(StoreCommands::Handlers{});
        commands.registerCommands(catalog, QStringLiteral("Stores"));
        commands.setProjectState({true, true, false});

        const auto attach = vc3d::commands::rankCommands(catalog.commands(), QStringLiteral("Attach Store"), {});
        QVERIFY(!attach.empty());
        QCOMPARE(attach.front().id, QStringLiteral("attach_store"));
        QVERIFY(attach.front().enabled);

        const auto created = vc3d::commands::rankCommands(catalog.commands(), QStringLiteral("New Store"), {});
        QVERIFY(!created.empty());
        QCOMPARE(created.front().id, QStringLiteral("new_store"));
        QVERIFY(created.front().enabled);
    }

    void enabledStateFollowsTheProject()
    {
        CommandCatalog catalog;
        StoreCommands commands(StoreCommands::Handlers{});
        commands.registerCommands(catalog, QStringLiteral("Stores"));
        const auto enabled = [&catalog](const QString& id) { return catalog.command(id)->enabled; };

        // No project: nothing can run, as in the menu.
        for (const auto& id : kStoreIds) {
            QVERIFY2(!enabled(id), qPrintable(id));
        }

        commands.setProjectState({true, true, false});
        QVERIFY(enabled(QStringLiteral("attach_store")));
        QVERIFY(enabled(QStringLiteral("attach_read_only_store")));
        QVERIFY(enabled(QStringLiteral("attach_hosted_store")));
        QVERIFY(enabled(QStringLiteral("new_store")));
        QVERIFY(enabled(QStringLiteral("import_into_store")));
        QVERIFY(!enabled(QStringLiteral("reset_project_to_open_data")));

        commands.setProjectState({true, true, true});
        QVERIFY(enabled(QStringLiteral("reset_project_to_open_data")));

        // A read-only Open Data project cannot be reset.
        commands.setProjectState({true, false, true});
        QVERIFY(!enabled(QStringLiteral("reset_project_to_open_data")));
        QVERIFY(enabled(QStringLiteral("attach_store")));

        commands.setProjectState({false, true, true});
        for (const auto& id : kStoreIds) {
            QVERIFY2(!enabled(id), qPrintable(id));
        }
    }

    void invokeRunsTheHandlerOnlyWhenEnabled()
    {
        QStringList calls;
        StoreCommands::Handlers handlers;
        handlers.attachStore = [&calls]() { calls << QStringLiteral("attach"); };
        handlers.attachReadOnlyStore = [&calls]() { calls << QStringLiteral("attach read-only"); };
        handlers.attachHostedStore = [&calls]() { calls << QStringLiteral("attach hosted"); };
        handlers.newStore = [&calls]() { calls << QStringLiteral("new"); };
        handlers.importFromFolder = [&calls]() { calls << QStringLiteral("import"); };
        handlers.resetToOpenData = [&calls]() { calls << QStringLiteral("reset"); };
        CommandCatalog catalog;
        StoreCommands commands(handlers);
        commands.registerCommands(catalog, QStringLiteral("Stores"));

        QVERIFY(!catalog.invoke(QStringLiteral("attach_store")));
        QVERIFY(calls.isEmpty());

        commands.setProjectState({true, true, true});
        for (const auto& id : kStoreIds) {
            QVERIFY2(catalog.invoke(id), qPrintable(id));
        }
        QCOMPARE(calls, (QStringList{QStringLiteral("attach"), QStringLiteral("attach read-only"),
                                     QStringLiteral("attach hosted"), QStringLiteral("new"),
                                     QStringLiteral("import"), QStringLiteral("reset")}));
    }

    void registrationsSurviveMenuRebuilds()
    {
        int attached = 0;
        StoreCommands::Handlers handlers;
        handlers.attachStore = [&attached]() { ++attached; };
        CommandCatalog catalog;
        StoreCommands commands(handlers);
        commands.registerCommands(catalog, QStringLiteral("Stores"));
        commands.setProjectState({true, true, true});
        QPointer<QAction> attach = commands.attachStoreAction();

        QMenu menu;
        for (int i = 0; i < 3; ++i) {
            rebuild(menu, commands);
        }

        // QMenu::clear() removed the entries but did not delete them.
        QVERIFY(!attach.isNull());
        QCOMPARE(ids(catalog.commands()), kStoreIds);
        QCOMPARE(menuTexts(menu),
                 (QStringList{QStringLiteral("Attach Store..."), QStringLiteral("Attach Read-only Store..."),
                              QStringLiteral("Attach Hosted Store..."), QStringLiteral("New Store..."),
                              QStringLiteral("Show Surfaces From"), QStringLiteral("Import from Folder..."),
                              QStringLiteral("Reset Project to Open Data...")}));

        // The menu entry and the palette command are the same action.
        QVERIFY(menu.actions().contains(commands.attachStoreAction()));
        QVERIFY(catalog.invoke(QStringLiteral("attach_store")));
        QCOMPARE(attached, 1);

        // A state change after a rebuild reaches the menu and the palette.
        commands.setProjectState({});
        rebuild(menu, commands);
        QVERIFY(!commands.attachStoreAction()->isEnabled());
        QVERIFY(!catalog.command(QStringLiteral("attach_store"))->enabled);
        QVERIFY(!catalog.invoke(QStringLiteral("attach_store")));
        QCOMPARE(attached, 1);
    }

    void resetEntryOnlyInOpenDataProjects()
    {
        StoreCommands commands(StoreCommands::Handlers{});
        QMenu menu;

        commands.setProjectState({true, true, false});
        rebuild(menu, commands);
        QVERIFY(!menuTexts(menu).contains(QStringLiteral("Reset Project to Open Data...")));

        commands.setProjectState({true, true, true});
        rebuild(menu, commands);
        QVERIFY(menuTexts(menu).contains(QStringLiteral("Reset Project to Open Data...")));
    }

    void destroyingTheCommandsLeavesTheCatalog()
    {
        CommandCatalog catalog;
        auto commands = std::make_unique<StoreCommands>(StoreCommands::Handlers{});
        commands->registerCommands(catalog, QStringLiteral("Stores"));
        QCOMPARE(catalog.commands().size(), std::size_t(kStoreIds.size()));

        commands.reset();
        QVERIFY(catalog.commands().empty());
        QVERIFY(!catalog.invoke(QStringLiteral("attach_store")));
    }
};

QTEST_MAIN(StoreCommandsTest)
#include "test_store_commands.moc"
