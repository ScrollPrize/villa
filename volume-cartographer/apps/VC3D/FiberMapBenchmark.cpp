// Headless timing of the fiber map's Update, so the stages can be measured
// and re-measured without anyone clicking a button.
//
// `vc3d --bench-fiber-map <project.vcproj> [--follow-solve] [--runs N]`
// opens the project exactly as the GUI does, shows the fiber map, optionally
// selects the newest saved solve and follows it, then presses Update and
// waits for the rebuild to publish. Every run prints one line; the map's own
// per-stage log line ("fiber map rebuild: ...") is on the same output.
#include "CWindow.hpp"
#include "CState.hpp"
#include "vc/core/types/Volume.hpp"
#include "FiberMapScaffoldSolve.hpp"

#include <set>
#include "FiberMapWorkspace.hpp"
#include "MenuActionController.hpp"
#include "VCSettings.hpp"

#include "vc/core/util/Logging.hpp"

#include "LineAnnotationDialog.hpp"

#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QDockWidget>
#include <QElapsedTimer>
#include <QLabel>
#include <QPointer>
#include <QPushButton>
#include <QSettings>
#include <QTabWidget>
#include <QTreeWidget>

#include <fstream>
#include <functional>
#include <nlohmann/json.hpp>
#include <iostream>

namespace
{
// Spin the event loop until `ready` answers true, or the budget runs out.
bool waitFor(const std::function<bool()>& ready, int milliseconds)
{
    QElapsedTimer timer;
    timer.start();
    while (!ready()) {
        if (timer.elapsed() > milliseconds) return false;
        QApplication::processEvents(QEventLoop::AllEvents, 20);
    }
    return true;
}

QPushButton* buttonNamed(QWidget* parent, const QString& text)
{
    for (auto* button : parent->findChildren<QPushButton*>())
        if (button->text() == text) return button;
    return nullptr;
}
} // namespace

int runFiberMapBenchmark(const QString& project, bool followSolve, int runs, const QString& solveNormals)
{
    QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
    const auto cacheGB = settings.value(vc3d::settings::perf::RAM_CACHE_SIZE_GB,
                                        vc3d::settings::perf::RAM_CACHE_SIZE_GB_DEFAULT).toULongLong();
    CWindow window(static_cast<std::size_t>(cacheGB));
    window.resize(1600, 1000);
    window.show();
    QApplication::processEvents();

    auto* menu = window.findChild<MenuActionController*>();
    if (menu == nullptr) {
        std::cerr << "bench: no menu controller" << std::endl;
        return 2;
    }
    QString error;
    if (!menu->openVolpkgAt(project, /*interactive=*/false, &error)) {
        std::cerr << "bench: the project could not be opened: " << error.toStdString() << std::endl;
        return 2;
    }
    auto* map = window.findChild<FiberMapWorkspace*>();
    if (map == nullptr) {
        std::cerr << "bench: no fiber map workspace" << std::endl;
        return 2;
    }
    // The fiber map tab, so the workspace is shown and its docks exist.
    for (auto* tabs : window.findChildren<QTabWidget*>()) {
        for (int index = 0; index < tabs->count(); ++index) {
            if (tabs->widget(index)->property("workspaceId").toString() == QLatin1String("fiber-map")) {
                tabs->setCurrentIndex(index);
            }
        }
    }
    // Let the project settle: the stores attach and the catalog lists.
    waitFor([] { return false; }, 3000);

    // BENCH_DUMP_FRAME=1: the project's reference frame and where every
    // volume lies in it, for checking the placements without a display.
    // BENCH_ADD_VOLUME="<location>" (BENCH_ADD_VOLUME_TAGS="<tag>;<tag>"): attach
    // a volume to the open project first, as File > Attach Volume does.
    if (const auto location = qEnvironmentVariable("BENCH_ADD_VOLUME"); !location.isEmpty()) {
        auto* state = window.findChild<CState*>();
        std::vector<std::string> tags;
        for (const auto& tag : qEnvironmentVariable("BENCH_ADD_VOLUME_TAGS").split(QLatin1Char(';'), Qt::SkipEmptyParts))
            tags.push_back(tag.toStdString());
        const bool added = state->vpkg()->addVolumeEntry(location.toStdString(), tags);
        state->refreshReferenceFrame();
        std::cout << "bench: volume " << (added ? "added" : "NOT added") << ": " << location.toStdString() << std::endl;
    }
    if (qEnvironmentVariableIsSet("BENCH_DUMP_FRAME")) {
        auto* state = window.findChild<CState*>();
        const auto frame = state ? state->annotationVolume() : std::nullopt;
        if (!frame) {
            std::cerr << "bench: no reference frame" << std::endl;
            return 2;
        }
        std::cout << "reference frame: volume " << frame->volume << ", voxel size "
                  << (frame->voxelSizeUm ? std::to_string(*frame->voxelSizeUm) + " um" : std::string("unknown"))
                  << "; main volume " << state->currentVolumeId() << std::endl;
        for (const auto& id : state->vpkg()->volumeIDs()) {
            const auto volume = state->vpkg()->volume(id);
            const auto own = vc::project::annotationVolume(state->vpkg().get(), *volume);
            const auto placement = state->volumePlacement(*volume);
            const auto bounds = state->volumeBounds(*volume);
            const auto shape = volume->shapeXyz();
            std::cout << "  volume " << id << ": own frame " << own.volume << " x " << own.scale << ", shape xyz "
                      << shape[0] << " " << shape[1] << " " << shape[2] << ", from reference [";
            for (int row = 0; row < 3; ++row)
                for (int column = 0; column < 4; ++column) std::cout << " " << placement.fromReference(row, column);
            // Whether the open store itself resolves the volume (what object reads use).
            std::string storeResolves = "no store";
            if (const auto attachment = state->storeFor("volume_transform"))
                storeResolves = state->objectStoreSession()->volumeTransforms(*attachment)
                                    .resolve(frame->volume, own.volume).status == vcr::catalog::TransformStatus::Resolved
                    ? "yes" : "NO";
            std::cout << " ], store resolves it: " << storeResolves << ", box in reference " << bounds.low[0] << " " << bounds.low[1] << " " << bounds.low[2]
                      << " .. " << bounds.high[0] << " " << bounds.high[1] << " " << bounds.high[2]
                      << (placement.issue.isEmpty() ? std::string() : "; UNPLACED: " + placement.issue.toStdString())
                      << std::endl;
        }
        return 0;
    }

    // BENCH_SHOT="<file prefix>" with BENCH_SHOT_VOLUMES="<id>;<id>": select
    // each volume as the main one in turn, without touching the view, and
    // save the window - the same place must show in every picture.
    if (const auto prefix = qEnvironmentVariable("BENCH_SHOT"); !prefix.isEmpty()) {
        auto* selectorWidget = window.findChild<QWidget*>(QStringLiteral("volSelect"));
        auto* selector = selectorWidget ? selectorWidget->findChild<QComboBox*>() : nullptr;
        if (selector == nullptr) {
            std::cerr << "bench: no volume selector" << std::endl;
            return 2;
        }
        for (auto* tabs : window.findChildren<QTabWidget*>())
            for (int index = 0; index < tabs->count(); ++index)
                if (tabs->widget(index)->property("workspaceId").toString() == QLatin1String("main"))
                    tabs->setCurrentIndex(index);
        int shot = 0;
        for (const auto& id : qEnvironmentVariable("BENCH_SHOT_VOLUMES").split(QLatin1Char(';'), Qt::SkipEmptyParts)) {
            const int row = selector->findData(id);
            if (row < 0) {
                std::cerr << "bench: no volume " << id.toStdString() << std::endl;
                return 2;
            }
            selector->setCurrentIndex(row);
            waitFor([] { return false; }, qEnvironmentVariableIntValue("BENCH_SHOT_WAIT_MS"));
            const auto file = QStringLiteral("%1-%2.jpg").arg(prefix).arg(shot++);
            window.grab().save(file, "JPG", 90);
            std::cout << "bench shot: " << file.toStdString() << " shows " << id.toStdString() << " ("
                      << selector->currentText().toStdString() << ")" << std::endl;
        }
        return 0;
    }

    auto* update = buttonNamed(map, QStringLiteral("Update"));
    if (update == nullptr) {
        std::cerr << "bench: no Update button" << std::endl;
        return 2;
    }
    if (followSolve) {
        auto* solves = map->findChild<QTreeWidget*>(QStringLiteral("fiberMapSolvesTree"));
        // The list of saved solves is read in the background.
        if (solves != nullptr) waitFor([solves] { return solves->topLevelItemCount() > 0; }, 120000);
        if (solves == nullptr || solves->topLevelItemCount() == 0) {
            std::cerr << "bench: no saved solve to follow" << std::endl;
            return 2;
        }
        // The map follows the selected solve: the Update below lays it out
        // from that run's windings.
        solves->setCurrentItem(solves->topLevelItem(0));
        std::cout << "bench: following solve " << solves->topLevelItem(0)->text(0).toStdString() << std::endl;
        waitFor([] { return false; }, 3000);
        waitFor([update] { return update->isEnabled(); }, 600000);
    }

    // BENCH_ITERATIVE=<windows>: iterative annotation on the newest solve, as
    // its button starts it; every window that opens is reported (the marks
    // are logged by the workspace), saved with BENCH_ITERATIVE_SHOT=<file
    // prefix> - as it opens and over the whole fiber - and closed unchanged,
    // which opens the next one. BENCH_ITERATIVE_EDIT=1: the first window states
    // its first marked crossing a direct neighbour before it closes, and the
    // solve that starts is waited for.
    if (const int windows = qEnvironmentVariableIntValue("BENCH_ITERATIVE"); windows > 0) {
        auto* solves = map->findChild<QTreeWidget*>(QStringLiteral("fiberMapSolvesTree"));
        auto* button = map->findChild<QPushButton*>(QStringLiteral("fiberMapIterativeAnnotation"));
        if (!solves || !button) {
            std::cerr << "bench: no solve list or iterative annotation button" << std::endl;
            return 2;
        }
        waitFor([solves] { return solves->topLevelItemCount() > 0; }, 30000);
        if (solves->topLevelItemCount() == 0) {
            // A store without a solve (a clean one): solve first, as Solve does.
            auto* solve = map->findChild<QPushButton*>(QStringLiteral("fiberMapSolveRun"));
            auto* cancel = map->findChild<QPushButton*>(QStringLiteral("fiberMapSolveCancel"));
            if (!solve || !cancel || !waitFor([solve] { return solve->isEnabled(); }, 120000)) {
                std::cerr << "bench: no saved solve, and Solve cannot be pressed" << std::endl;
                return 2;
            }
            QElapsedTimer solving;
            solving.start();
            solve->click();
            waitFor([cancel] { return cancel->isEnabled(); }, 15000);
            waitFor([cancel] { return !cancel->isEnabled(); }, 3600000);
            std::cout << "bench iterative: no saved solve; solved in " << solving.elapsed() << " ms" << std::endl;
            if (!waitFor([solves] { return solves->topLevelItemCount() > 0; }, 30000)) {
                std::cerr << "bench: the solve saved nothing" << std::endl;
                return 3;
            }
        }
        solves->setCurrentItem(solves->topLevelItem(0));
        std::cout << "bench iterative: solve " << solves->topLevelItem(0)->text(0).toStdString() << std::endl;
        waitFor([] { return false; }, 3000);
        // A stretch opens from the drawn map: it names the fibers.
        waitFor([update] { return update->isEnabled(); }, 600000);
        update->click();
        if (!waitFor([update] { return !update->isEnabled(); }, 5000) ||
            !waitFor([update] { return update->isEnabled(); }, 1800000)) {
            std::cerr << "bench: the map was not drawn" << std::endl;
            return 3;
        }
        // The approval window is a tab of this window: large enough for the
        // strips and the crossing dropdowns.
        window.resize(2400, 1500);
        const auto prefix = qEnvironmentVariable("BENCH_ITERATIVE_SHOT");
        const auto openWindow = [&window]() -> LineAnnotationDialog* {
            for (auto* candidate : window.findChildren<LineAnnotationDialog*>())
                if (candidate->approvalMode() && candidate->isVisible()) return candidate;
            for (auto* candidate : QApplication::topLevelWidgets())
                if (auto* dialog = qobject_cast<LineAnnotationDialog*>(candidate);
                    dialog && dialog->approvalMode() && dialog->isVisible())
                    return dialog;
            return nullptr;
        };
        QElapsedTimer timer;
        timer.start();
        button->click();
        for (int at = 0; at < windows; ++at) {
            QPointer<LineAnnotationDialog> dialog;
            waitFor([&] { return (dialog = openWindow()) != nullptr || !button->isChecked(); }, 600000);
            if (!dialog) {
                std::cout << "bench iterative: no window " << at + 1 << " ("
                          << (button->isChecked() ? "timed out" : "iterative annotation stopped") << ")" << std::endl;
                return at == 0 ? 3 : 0;
            }
            std::cout << "bench iterative: window " << at + 1 << " '" << dialog->windowTitle().toStdString()
                      << "' after " << timer.elapsed() << " ms" << std::endl;
            waitFor([] { return false; }, qEnvironmentVariableIntValue("BENCH_SHOT_WAIT_MS"));
            int marked = 0, unmatched = 0;
            for (auto* box : dialog->findChildren<QWidget*>()) {
                if (box->objectName() == QLatin1String("approvalCycleCrossing")) ++marked;
                if (box->objectName() == QLatin1String("approvalCycleMark")) ++unmatched;
            }
            std::cout << "bench iterative: " << marked << " marked crossings, " << unmatched
                      << " marks without a crossing" << std::endl;
            if (!prefix.isEmpty()) {
                const auto opened = QStringLiteral("%1-%2-0.jpg").arg(prefix).arg(at);
                dialog->grab().save(opened, "JPG", 90);
                const auto points = dialog->generatedLinePointCount();
                if (points > 1) {
                    dialog->showLineRange(0.0, double(points - 1));
                    waitFor([] { return false; }, qEnvironmentVariableIntValue("BENCH_SHOT_WAIT_MS"));
                }
                const auto whole = QStringLiteral("%1-%2-1.jpg").arg(prefix).arg(at);
                dialog->grab().save(whole, "JPG", 90);
                std::cout << "  bench shots: " << opened.toStdString() << ", " << whole.toStdString() << std::endl;
                // The cut at each marked crossing: its circle in the cut views.
                int mark = 0;
                for (const auto& crossing : dialog->approvalDisplay().crossings) {
                    if (!crossing.cycle) continue;
                    dialog->showLineRange(crossing.linePosition - 150.0, crossing.linePosition + 150.0);
                    waitFor([] { return false; }, qEnvironmentVariableIntValue("BENCH_SHOT_WAIT_MS"));
                    const auto file = QStringLiteral("%1-%2-mark%3.jpg").arg(prefix).arg(at).arg(mark++);
                    dialog->grab().save(file, "JPG", 90);
                    std::cout << "  bench shot: " << file.toStdString() << " at line position "
                              << crossing.linePosition << " (" << crossing.other.toStdString() << ")" << std::endl;
                }
            }
            const bool edit = at == 0 && qEnvironmentVariableIntValue("BENCH_ITERATIVE_EDIT") == 1;
            if (edit) {
                const auto& crossings = dialog->approvalDisplay().crossings;
                for (std::size_t index = 0; index < crossings.size(); ++index) {
                    if (!crossings[index].cycle || crossings[index].marker) continue;
                    emit dialog->approvalCrossingStateRequested(int(index), 1);
                    std::cout << "bench iterative: stated crossing with " << crossings[index].other.toStdString()
                              << " a direct neighbour" << std::endl;
                    break;
                }
            }
            timer.restart();
            dialog->close();
            // The window deletes itself later, and its destruction is what
            // tells iterative annotation it closed; no event loop runs here
            // to delete it.
            waitFor([&] {
                QCoreApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
                return !dialog;
            }, 10000);
            if (edit) {
                auto* cancel = map->findChild<QPushButton*>(QStringLiteral("fiberMapSolveCancel"));
                const bool started = cancel && waitFor([cancel] { return cancel->isEnabled(); }, 15000);
                std::cout << "bench iterative: " << (started ? "a solve started" : "NO solve started") << " after "
                          << timer.elapsed() << " ms" << std::endl;
                if (started) {
                    QElapsedTimer solve;
                    solve.start();
                    const bool finished = waitFor([cancel] { return !cancel->isEnabled(); }, 1800000);
                    std::cout << "bench iterative: the solve " << (finished ? "finished" : "is STILL RUNNING")
                              << " after " << solve.elapsed() << " ms; newest solve "
                              << solves->topLevelItem(0)->text(0).toStdString() << std::endl;
                }
            }
        }
        button->click();
        return 0;
    }

    // BENCH_OPEN_CYCLE=<row> with BENCH_APPROVAL_STRATEGY=<a cycle list>: open
    // that cycle of the newest solve for approval, as a double-click on its
    // row does, report the relations marked in its window, and with
    // BENCH_CYCLE_SHOT=<file prefix> save pictures along the cycle.
    if (const auto wanted = qEnvironmentVariable("BENCH_OPEN_CYCLE"); !wanted.isEmpty()) {
        auto* solves = map->findChild<QTreeWidget*>(QStringLiteral("fiberMapSolvesTree"));
        auto* panel = map->findChild<vc3d::fiber_map::ScaffoldApprovalPanel*>();
        auto* list = panel ? panel->findChild<QTreeWidget*>() : nullptr;
        auto* combo = panel ? panel->findChild<QComboBox*>(QStringLiteral("fiberMapApprovalStrategy")) : nullptr;
        const int strategy = qEnvironmentVariableIntValue("BENCH_APPROVAL_STRATEGY");
        if (!solves || !list || !combo || solves->topLevelItemCount() == 0 || strategy < 1 || strategy >= combo->count()) {
            std::cerr << "bench: no solve, approval list or cycle strategy" << std::endl;
            return 2;
        }
        combo->setCurrentIndex(strategy);
        solves->setCurrentItem(solves->topLevelItem(0));
        waitFor([] { return false; }, 3000);
        // A stretch opens from the drawn map: it names the fibers.
        waitFor([update] { return update->isEnabled(); }, 600000);
        update->click();
        if (!waitFor([update] { return !update->isEnabled(); }, 5000) ||
            !waitFor([update] { return update->isEnabled(); }, 1800000)) {
            std::cerr << "bench: the map was not drawn" << std::endl;
            return 3;
        }
        const auto prefix = qEnvironmentVariable("BENCH_CYCLE_SHOT");
        for (const auto& entry : wanted.split(QLatin1Char(';'), Qt::SkipEmptyParts)) {
            if (entry.toInt() < 0 || entry.toInt() >= list->topLevelItemCount()) {
                std::cerr << "bench: the list has " << list->topLevelItemCount() << " cycles" << std::endl;
                return 2;
            }
            auto* row = list->topLevelItem(entry.toInt());
            QStringList columns;
            for (int column = 0; column < list->columnCount(); ++column) columns << row->text(column);
            std::cout << "bench cycle " << entry.toStdString() << ": opening "
                      << columns.join(QStringLiteral(" | ")).toStdString() << std::endl;
            QElapsedTimer timer;
            timer.start();
            emit list->itemDoubleClicked(row, 0);
            QPointer<LineAnnotationDialog> dialog;
            for (auto* candidate : window.findChildren<LineAnnotationDialog*>())
                if (candidate->approvalMode() && candidate->isVisible()) dialog = candidate;
            std::cout << "bench cycle: open returned after " << timer.elapsed() << " ms, window "
                      << (dialog ? "present" : "MISSING") << std::endl;
            if (!dialog) return 3;
            waitFor([] { return false; }, qEnvironmentVariableIntValue("BENCH_SHOT_WAIT_MS"));
            int relations = 0, pieces = 0;
            for (int child = 0; child < row->childCount(); ++child)
                ++(row->child(child)->text(10).contains(QLatin1String(" x ")) ? relations : pieces);
            int marked = 0, links = 0, unmatched = 0, boxes = 0;
            for (auto* box : dialog->findChildren<QWidget*>()) {
                if (box->objectName() == QLatin1String("approvalCycleCrossing")) ++marked;
                if (box->objectName() == QLatin1String("approvalCycleMark"))
                    ++(box->property("relationKind").toString() == QLatin1String("link") ? links : unmatched);
                if (qobject_cast<QComboBox*>(box) && box->parentWidget() &&
                    box->parentWidget()->toolTip().contains(QLatin1String("Crossing with fiber")))
                    ++boxes;
            }
            const auto points = dialog->generatedLinePointCount();
            std::cout << "bench cycle: " << pieces << " stretches and " << relations << " relations listed; the window's "
                      << "line has " << points << " points, " << boxes << " crossing dropdowns, " << marked
                      << " marked as the cycle's, " << links << " link marks, " << unmatched
                      << " relations WITHOUT a crossing" << std::endl;
            if (!prefix.isEmpty() && points > 1) {
                // The whole cycle, then four quarters of it.
                for (int shot = 0; shot < 5; ++shot) {
                    const double last = double(points - 1);
                    if (shot == 0) dialog->showLineRange(0.0, last);
                    else dialog->showLineRange(last * (shot - 1) / 4.0, last * shot / 4.0);
                    waitFor([] { return false; }, 2500);
                    const auto file = QStringLiteral("%1-%2-%3.jpg").arg(prefix, entry).arg(shot);
                    dialog->grab().save(file, "JPG", 90);
                    std::cout << "  bench shot: " << file.toStdString() << std::endl;
                }
            }
            // BENCH_CYCLE_EDIT=1: approve the geometry of the whole cycle and
            // state the first crossing a direct neighbour, as the window's
            // controls do, and report what the window and the list then show.
            if (qEnvironmentVariableIntValue("BENCH_CYCLE_EDIT") == 1) {
                const QString fibers = row->text(10);
                QElapsedTimer edit;
                edit.start();
                emit dialog->approvalStateRequested(0, 1);
                const auto stateMs = edit.restart();
                emit dialog->approvalCrossingStateRequested(0, 1);
                const auto crossingMs = edit.restart();
                waitFor([] { return false; }, 1500);
                QStringList combos;
                for (auto* combo : dialog->findChildren<QComboBox*>())
                    if (combo->count() == 3 && combo->itemText(1) == QLatin1String("approved"))
                        combos << combo->currentText();
                int direct = 0;
                for (auto* combo : dialog->findChildren<QComboBox*>())
                    if (combo->count() == 3 && combo->itemText(1) == QLatin1String("direct") &&
                        combo->currentIndex() == 1)
                        ++direct;
                std::cout << "bench cycle edit: geometry state took " << stateMs << " ms, crossing state " << crossingMs
                          << " ms; window states [" << combos.join(QStringLiteral(", ")).toStdString() << "], "
                          << direct << " crossings direct" << std::endl;
            }
            dialog->close();
            waitFor([] { return false; }, 1000);
            std::cout << "bench cycle: closed, window " << (dialog && dialog->isVisible() ? "STILL SHOWN" : "gone")
                      << std::endl;
            if (qEnvironmentVariableIntValue("BENCH_CYCLE_EDIT") == 1) {
                // The list takes the approvals in when the window closes.
                const QString fibers = columns.at(10);
                waitFor([] { return false; }, 3000);
            QString listed = QStringLiteral("row not found");
            for (int at = 0; at < list->topLevelItemCount(); ++at)
                if (list->topLevelItem(at)->text(10) == fibers) {
                    auto* again = list->topLevelItem(at);
                    listed = QStringLiteral("geometry '%1' normals '%2'").arg(again->text(0), again->text(1));
                    int approved = 0, stretchRows = 0;
                    for (int child = 0; child < again->childCount(); ++child) {
                        if (again->child(child)->text(10).contains(QLatin1String(" x "))) continue;
                        ++stretchRows;
                        if (!again->child(child)->text(0).isEmpty()) ++approved;
                    }
                    listed += QStringLiteral(", %1 of %2 stretch rows approved for geometry").arg(approved).arg(stretchRows);
                }
                std::cout << "bench cycle edit: list after closing: " << listed.toStdString() << std::endl;
            }
        }
        return 0;
    }

    // BENCH_DUMP_APPROVAL="<text>;<text>": for every saved solve, print the
    // approval list's rows whose columns contain every given text - what the
    // dock shows, for checking it against the store.
    if (const auto wanted = qEnvironmentVariable("BENCH_DUMP_APPROVAL"); !wanted.isEmpty()) {
        auto* solves = map->findChild<QTreeWidget*>(QStringLiteral("fiberMapSolvesTree"));
        auto* panel = map->findChild<vc3d::fiber_map::ScaffoldApprovalPanel*>();
        auto* list = panel ? panel->findChild<QTreeWidget*>() : nullptr;
        if (solves == nullptr || list == nullptr) {
            std::cerr << "bench: no solves or approval list" << std::endl;
            return 2;
        }
        // BENCH_APPROVAL_STRATEGY=<index>: what the list groups by (the
        // dock's first dropdown).
        if (const auto strategy = qEnvironmentVariable("BENCH_APPROVAL_STRATEGY"); !strategy.isEmpty()) {
            auto* combo = panel->findChild<QComboBox*>(QStringLiteral("fiberMapApprovalStrategy"));
            if (combo == nullptr || strategy.toInt() < 0 || strategy.toInt() >= combo->count()) {
                std::cerr << "bench: no such approval strategy" << std::endl;
                return 2;
            }
            combo->setCurrentIndex(strategy.toInt());
        }
        const auto needles = wanted.split(QLatin1Char(';'), Qt::SkipEmptyParts);
        for (int run = 0; run < solves->topLevelItemCount(); ++run) {
            solves->setCurrentItem(solves->topLevelItem(run));
            waitFor([] { return false; }, 1500);
            std::cout << "approval list of solve " << run << " (" << solves->topLevelItem(run)->text(0).toStdString()
                      << "): " << list->topLevelItemCount() << " top-level rows" << std::endl;
            const std::function<void(QTreeWidgetItem*, int)> walk = [&](QTreeWidgetItem* item, int depth) {
                QStringList columns;
                for (int column = 0; column < list->columnCount(); ++column) columns << item->text(column);
                const auto line = columns.join(QStringLiteral(" | "));
                bool all = true;
                for (const auto& needle : needles) all = all && line.contains(needle);
                if (all) {
                    std::cout << "  " << (depth ? "    child: " : "row: ") << line.toStdString() << std::endl;
                    // What selecting the row asks the map to draw.
                    const auto highlight = panel->highlightOf(item);
                    for (const auto& span : highlight.spans)
                        std::cout << "        span " << span.fiberUuid.substr(0, 8) << " controls " << span.controlFrom
                                  << "-" << span.controlTo << " positions " << span.positionFrom << "-"
                                  << span.positionTo << std::endl;
                    for (const auto& error : highlight.errors) std::cout << "        ERROR " << error << std::endl;
                }
                for (int child = 0; child < item->childCount(); ++child) walk(item->child(child), depth + 1);
            };
            for (int row = 0; row < list->topLevelItemCount(); ++row) walk(list->topLevelItem(row), 0);
            // The normals a stretch of this solve would be opened with: read
            // through the run's own reference, for every fiber the list names.
            if (auto* controller = map->findChild<vc3d::fiber_map::ScaffoldSolveController*>()) {
                std::set<std::string> fibers;
                const std::function<void(QTreeWidgetItem*)> collect = [&](QTreeWidgetItem* item) {
                    for (const auto& span : panel->highlightOf(item).spans) fibers.insert(span.fiberUuid);
                    for (int child = 0; child < item->childCount(); ++child) collect(item->child(child));
                };
                for (int row = 0; row < list->topLevelItemCount(); ++row) collect(list->topLevelItem(row));
                std::size_t resolved = 0;
                QString firstError;
                for (const auto& uuid : fibers) {
                    QString why;
                    if (controller->runFiberNormals(uuid, &why)) ++resolved;
                    else if (firstError.isEmpty()) firstError = why;
                }
                std::cout << "  solve normals resolved for " << resolved << " of " << fibers.size() << " fibers"
                          << (firstError.isEmpty() ? std::string() : "; first error: " + firstError.toStdString())
                          << std::endl;
            }
        }
        return 0;
    }

    // `--solve geometry|fused`: time a measured scaffold solve instead, as
    // the Solve button starts it, reporting each stage as it is entered.
    if (!solveNormals.isEmpty()) {
        auto* controller = map->findChild<vc3d::fiber_map::ScaffoldSolveController*>();
        auto* panel = map->findChild<vc3d::fiber_map::ScaffoldSolverPanel*>();
        if (controller == nullptr || panel == nullptr) {
            std::cerr << "bench: no solve controller" << std::endl;
            return 2;
        }
        QObject::connect(controller, &vc3d::fiber_map::ScaffoldSolveController::statusMessage, controller,
                         [](const QString& message) {
                             std::cout << "bench solve status: " << message.toStdString() << std::endl;
                         });
        for (int run = 1; run <= runs; ++run) {
            auto request = panel->request();
            request.profile.measureCrossings = true;
            request.profile.normalSource = solveNormals.toStdString();
            QElapsedTimer timer, stageTimer;
            timer.start();
            controller->startSolve(request);
            std::cout << "bench solve: startSolve returned after " << timer.elapsed() << " ms" << std::endl;
            std::string stage;
            stageTimer.start();
            const bool finished = waitFor([&] {
                const auto progress = controller->progress();
                if (progress.stage != stage) {
                    if (!stage.empty())
                        std::cout << "bench solve stage: " << stage << " " << stageTimer.elapsed() << " ms" << std::endl;
                    stage = progress.stage;
                    stageTimer.restart();
                }
                return !controller->busy();
            }, 1800000);
            std::cout << "bench solve run " << run << " of " << runs << " (" << solveNormals.toStdString()
                      << " normals): " << (finished ? "" : "DID NOT FINISH, last stage " + stage + ", ")
                      << timer.elapsed() << " ms wall; " << controller->lastError().toStdString() << std::endl;
            if (!finished) return 3;
        }
        return 0;
    }

    for (int run = 1; run <= runs; ++run) {
        QElapsedTimer timer;
        timer.start();
        update->click();
        // The button is disabled while a rebuild is in flight.
        if (!waitFor([update] { return !update->isEnabled(); }, 5000)) {
            std::cerr << "bench: the rebuild never started" << std::endl;
            return 3;
        }
        if (!waitFor([update] { return update->isEnabled(); }, 1800000)) {
            std::cerr << "bench: the rebuild did not finish within 30 minutes" << std::endl;
            return 3;
        }
        std::cout << "bench run " << run << " of " << runs << ": "
                  << (followSolve ? "following a solve" : "the map's own evidence") << ", "
                  << timer.elapsed() << " ms wall" << std::endl;
    }
    // BENCH_DUMP_LAYOUT=<file>: the drawn map's fibers as JSON - label, H/V,
    // network, the winding range each is drawn over and the winding of
    // each control point - for comparing two
    // layouts of one store.
    if (const auto path = qEnvironmentVariable("BENCH_DUMP_LAYOUT"); !path.isEmpty()) {
        nlohmann::json fibers = nlohmann::json::array();
        const double turnVx = 2.0 * M_PI * map->publishedMap().rRefVx;
        for (const auto& placed : map->publishedMap().fibers) {
            // The winding each control point is drawn at: its x in turns.
            std::vector<double> controls;
            nlohmann::json controlPositions = nlohmann::json::array();
            for (const auto& point : placed.fiber.controlPoints) {
                controls.push_back(point.x() / turnVx);
                controlPositions.push_back({point.x(), point.y()});
            }
            fibers.push_back({{"file", placed.fiber.fileName}, {"label", placed.fiber.label.toStdString()},
                              {"hv", std::string(1, placed.fiber.hvTag)}, {"network", placed.meta.networkId},
                              {"winding_lo", placed.meta.windingLo}, {"winding_hi", placed.meta.windingHi},
                              {"control_windings", std::move(controls)},
                              {"control_positions_vx", std::move(controlPositions)},
                              {"on_uv_layout", !placed.fiber.uvLine.empty()}});
        }
        std::ofstream out(path.toStdString());
        // The rows of the unplaced-fibers dock, as shown.
        auto unplaced = nlohmann::json::array();
        if (const auto* tree = map->findChild<QTreeWidget*>(QStringLiteral("fiberMapUnplacedTree")))
            for (int row = 0; row < tree->topLevelItemCount(); ++row) {
                const auto* item = tree->topLevelItem(row);
                unplaced.push_back({{"label", item->text(0).toStdString()}, {"hv", item->text(1).toStdString()},
                                    {"why", item->text(3).toStdString()}});
            }
        out << nlohmann::json{{"fibers", std::move(fibers)}, {"unplaced", std::move(unplaced)}}.dump(1);
        if (!out) {
            std::cerr << "bench: cannot write " << path.toStdString() << std::endl;
            return 2;
        }
    }
    // BENCH_DUMP_FIBERS="<text>": the fiber list's rows after the rebuild -
    // how many there are and those containing the text, with whether the
    // list's filter hides them - for checking the list against the store.
    if (const auto wanted = qEnvironmentVariable("BENCH_DUMP_FIBERS"); !wanted.isEmpty()) {
        auto* dock = map->findChild<QDockWidget*>(QStringLiteral("fiberMapFiberDock"));
        auto* list = dock ? dock->findChild<QTreeWidget*>() : nullptr;
        if (list == nullptr) {
            std::cerr << "bench: no fiber list" << std::endl;
            return 2;
        }
        int rows = 0, fibers = 0;
        const std::function<void(QTreeWidgetItem*, const QString&)> walk = [&](QTreeWidgetItem* item, const QString& under) {
            ++rows;
            QStringList columns;
            for (int column = 0; column < list->columnCount(); ++column) columns << item->text(column);
            const auto line = columns.join(QStringLiteral(" | "));
            if (item->childCount() == 0) ++fibers;
            if (line.contains(wanted))
                std::cout << "  fiber list row" << (item->isHidden() ? " (HIDDEN)" : "") << " under '" << under.toStdString()
                          << "': " << line.toStdString() << std::endl;
            for (int child = 0; child < item->childCount(); ++child) walk(item->child(child), item->text(0));
        };
        for (int row = 0; row < list->topLevelItemCount(); ++row) walk(list->topLevelItem(row), QString());
        std::cout << "fiber list: " << rows << " rows, " << fibers << " without children" << std::endl;
    }
    return 0;
}
