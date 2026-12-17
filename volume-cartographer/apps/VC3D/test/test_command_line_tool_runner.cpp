#include <csignal>

#include <QApplication>
#include <QCryptographicHash>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QScopeGuard>
#include <QSettings>
#include <QTemporaryDir>
#include <QTemporaryFile>
#include <QThread>
#include <QtTest/QtTest>

#include "CommandLineToolRunner.hpp"
#include "ToolProcess.hpp"

Q_DECLARE_METATYPE(CommandLineToolRunner::Tool)

namespace {

constexpr auto kChildArgument = "--command-runner-child";

QString helperProgram()
{
    return QCoreApplication::applicationFilePath();
}

QStringList helperArguments(const QString& mode, const QString& outputPath = {})
{
    QStringList arguments{kChildArgument, mode};
    if (!outputPath.isEmpty()) {
        arguments.push_back(outputPath);
    }
    return arguments;
}

bool startHelper(CommandLineToolRunner& runner,
                 const QString& mode,
                 CommandLineToolRunner::ExecutionOptions options =
                     CommandLineToolRunner::ExecutionOptions::silent(),
                 const QString& outputPath = {})
{
    return runner.executeCustomCommand(
        helperProgram(), helperArguments(mode, outputPath), mode, options);
}

void expectSingleCompletion(QSignalSpy& finished)
{
    QTRY_COMPARE_WITH_TIMEOUT(finished.count(), 1, 3000);
    QTest::qWait(100);
    QCOMPARE(finished.count(), 1);
}

bool completionSucceeded(const QSignalSpy& finished, int index = 0)
{
    return finished.at(index).at(1).toBool();
}

QString completionMessage(const QSignalSpy& finished, int index = 0)
{
    return finished.at(index).at(2).toString();
}

int runChild(const QStringList& arguments)
{
    const int marker = arguments.indexOf(kChildArgument);
    if (marker < 0 || marker + 1 >= arguments.size()) {
        return -1;
    }

    const QString mode = arguments.at(marker + 1);
    if (mode == "success") {
        return 0;
    }
    if (mode == "delayed-success") {
        QThread::msleep(150);
        return 0;
    }
    if (mode == "wait") {
        QThread::sleep(30);
        return 0;
    }
    if (mode == "crash") {
        std::raise(SIGKILL);
        return 1;
    }
    if (mode == "report") {
        // A report line split across writes, and one without a final newline.
        QFile out;
        out.open(stdout, QIODevice::WriteOnly);
        out.write("progress\nsurface_uu");
        out.flush();
        QThread::msleep(50);
        out.write("id: 11111111-1111-1111-1111-111111111111\nsurface_uuid: 22222222-2222-2222-2222-222222222222");
        out.flush();
        return 0;
    }
    if (mode == "write-omp" && marker + 2 < arguments.size()) {
        QFile output(arguments.at(marker + 2));
        if (!output.open(QIODevice::WriteOnly | QIODevice::Truncate)) {
            return 2;
        }
        output.write(qgetenv("OMP_NUM_THREADS"));
        return 0;
    }
    return 3;
}

bool writeScript(const QString& path, const QByteArray& body)
{
    QFile script(path);
    if (!script.open(QIODevice::WriteOnly)) {
        return false;
    }
    script.write("#!/bin/sh\n" + body);
    script.close();
    return script.setPermissions(script.permissions() | QFileDevice::ExeOwner);
}

} // namespace

class TestCommandLineToolRunner : public QObject
{
    Q_OBJECT

private slots:
    void initTestCase()
    {
        qRegisterMetaType<CommandLineToolRunner::Tool>();
        qRegisterMetaType<QProcess::ProcessError>();
    }

    void normalExitFinishesOnce()
    {
        CommandLineToolRunner runner(nullptr, {});
        QSignalSpy finished(&runner, &CommandLineToolRunner::toolFinished);

        QVERIFY(startHelper(runner, "success"));
        expectSingleCompletion(finished);

        QVERIFY(completionSucceeded(finished));
        QVERIFY(!runner.isRunning());
    }

    void crashFinishesOnce()
    {
        CommandLineToolRunner runner(nullptr, {});
        QSignalSpy finished(&runner, &CommandLineToolRunner::toolFinished);

        QVERIFY(startHelper(runner, "crash"));
        expectSingleCompletion(finished);

        QVERIFY(!completionSucceeded(finished));
        QVERIFY(completionMessage(finished).contains("crash", Qt::CaseInsensitive));
        QVERIFY(!runner.isRunning());
    }

    void failedStartFinishesOnce()
    {
        QTemporaryFile invalidProgram;
        QVERIFY(invalidProgram.open());
        invalidProgram.write("#!/definitely/missing/command-runner-interpreter\n");
        invalidProgram.close();
        QVERIFY(QFile::setPermissions(
            invalidProgram.fileName(),
            QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner));

        CommandLineToolRunner runner(nullptr, {});
        QSignalSpy finished(&runner, &CommandLineToolRunner::toolFinished);

        QVERIFY(runner.executeCustomCommand(
            invalidProgram.fileName(), {}, "failed start",
            CommandLineToolRunner::ExecutionOptions::silent()));
        expectSingleCompletion(finished);

        QVERIFY(!completionSucceeded(finished));
        QVERIFY(completionMessage(finished).contains(
            "could not be started", Qt::CaseInsensitive));
        QVERIFY(!runner.isRunning());
    }

    void cancelFinishesOnceAndRunnerIsReusable()
    {
        CommandLineToolRunner runner(nullptr, {});
        QSignalSpy finished(&runner, &CommandLineToolRunner::toolFinished);

        QVERIFY(startHelper(runner, "wait"));
        QTRY_VERIFY_WITH_TIMEOUT(runner.isRunning(), 1000);
        runner.cancel();
        expectSingleCompletion(finished);

        QVERIFY(!completionSucceeded(finished));
        QVERIFY(!runner.isRunning());

        QVERIFY(startHelper(runner, "success"));
        QTRY_COMPARE_WITH_TIMEOUT(finished.count(), 2, 3000);
        QVERIFY(completionSucceeded(finished, 1));
    }

    void completionObserverCanStartNextRun()
    {
        CommandLineToolRunner runner(nullptr, {});
        QSignalSpy finished(&runner, &CommandLineToolRunner::toolFinished);
        QList<bool> silentDuringDelivery;
        bool secondStarted = false;

        connect(
            &runner, &CommandLineToolRunner::toolFinished, &runner,
            [&](CommandLineToolRunner::Tool, bool, const QString&, const QString&, bool) {
                silentDuringDelivery.push_back(runner.currentExecutionIsSilent());
                if (silentDuringDelivery.size() == 1) {
                    secondStarted = startHelper(
                        runner, "success",
                        {CommandLineToolRunner::Presentation::Interactive, false});
                }
            });

        QVERIFY(startHelper(runner, "delayed-success"));
        QTRY_COMPARE_WITH_TIMEOUT(finished.count(), 2, 3000);
        QTest::qWait(100);

        QCOMPARE(finished.count(), 2);
        QVERIFY(secondStarted);
        QVERIFY(completionSucceeded(finished, 0));
        QVERIFY(completionSucceeded(finished, 1));
        QCOMPARE(silentDuringDelivery, QList<bool>({true, false}));
        QVERIFY(!runner.isRunning());
    }

    void ompThreadsApplyToOneAttempt()
    {
        const bool hadOmpThreads = qEnvironmentVariableIsSet("OMP_NUM_THREADS");
        const QByteArray previousOmpThreads = qgetenv("OMP_NUM_THREADS");
        const auto restoreOmpThreads = qScopeGuard([=] {
            if (hadOmpThreads) {
                qputenv("OMP_NUM_THREADS", previousOmpThreads);
            } else {
                qunsetenv("OMP_NUM_THREADS");
            }
        });
        qputenv("OMP_NUM_THREADS", "17");

        QTemporaryFile firstOutput;
        QTemporaryFile secondOutput;
        QVERIFY(firstOutput.open());
        QVERIFY(secondOutput.open());
        const QString firstPath = firstOutput.fileName();
        const QString secondPath = secondOutput.fileName();
        firstOutput.close();
        secondOutput.close();

        CommandLineToolRunner runner(nullptr, {});
        QSignalSpy finished(&runner, &CommandLineToolRunner::toolFinished);

        runner.setNextOmpThreads(739);
        QVERIFY(startHelper(runner, "write-omp",
                            CommandLineToolRunner::ExecutionOptions::silent(), firstPath));
        QTRY_COMPARE_WITH_TIMEOUT(finished.count(), 1, 3000);
        QVERIFY(completionSucceeded(finished, 0));

        QVERIFY(startHelper(runner, "write-omp",
                            CommandLineToolRunner::ExecutionOptions::silent(), secondPath));
        QTRY_COMPARE_WITH_TIMEOUT(finished.count(), 2, 3000);
        QVERIFY(completionSucceeded(finished, 1));

        QFile first(firstPath);
        QFile second(secondPath);
        QVERIFY(first.open(QIODevice::ReadOnly));
        QVERIFY(second.open(QIODevice::ReadOnly));
        QCOMPARE(first.readAll(), QByteArray("739"));
        QCOMPARE(second.readAll(), QByteArray("17"));
    }

    // In the Linux AppImage (APPDIR set, glibc bundled) a bundled tool starts
    // through the bundled loader in usr/lib (vc3d::kAppImageLoaderName), as
    // AppRun starts it; any other executable starts directly. Shell stand-ins
    // record how they were started.
    void appImageToolsStartThroughTheBundledLoader()
    {
#if defined(Q_OS_UNIX)
        QTemporaryDir appDir;
        QVERIFY(appDir.isValid());
        const QString lib = appDir.filePath("usr/lib");
        const QString tool = appDir.filePath("usr/bin/vc_tool");
        const QString other = appDir.filePath("vc_tool");
        const QByteArray record = QFile::encodeName(appDir.filePath("record.txt"));
        QVERIFY(QDir().mkpath(lib) && QDir().mkpath(appDir.filePath("usr/bin")));
        QVERIFY(writeScript(lib + "/" + QString::fromLatin1(vc3d::kAppImageLoaderName),
                            "printf '%s\\n' loader \"$@\" > '" + record + "'\n"));
        for (const QString& path : {tool, other}) {
            QVERIFY(writeScript(path, "printf '%s\\n' direct \"$@\" > '" + record + "'\n"));
        }

        const bool hadAppDir = qEnvironmentVariableIsSet("APPDIR");
        const QByteArray previousAppDir = qgetenv("APPDIR");
        const auto restoreAppDir = qScopeGuard([&] {
            if (hadAppDir) {
                qputenv("APPDIR", previousAppDir);
            } else {
                qunsetenv("APPDIR");
            }
        });

        // The arguments the stand-in that ran was started with.
        const auto run = [&](const QString& executable, bool lowPriority) {
            QFile::remove(QFile::decodeName(record));
            vc3d::ToolProcess process;
            bool done = false;
            bool ok = false;
            connect(&process, &vc3d::ToolProcess::finished, this,
                    [&](const vc3d::ToolProcess::Result& result) {
                        done = true;
                        ok = result.ok;
                    });
            vc3d::ToolProcess::Launch launch;
            launch.tool = executable;
            launch.args = {"--flag", "a b"};
            launch.lowPriority = lowPriority;
            if (!process.start(launch) || !QTest::qWaitFor([&] { return done; }, 5000) || !ok) {
                return QStringList{"failed"};
            }
            QFile output(QFile::decodeName(record));
            if (!output.open(QIODevice::ReadOnly)) {
                return QStringList{"no record"};
            }
            return QString::fromUtf8(output.readAll()).split('\n', Qt::SkipEmptyParts);
        };

        const QStringList direct{"direct", "--flag", "a b"};
        const QStringList viaLoader{"loader", "--library-path", lib, tool, "--flag", "a b"};

        qunsetenv("APPDIR");
        QCOMPARE(run(tool, false), direct);

        qputenv("APPDIR", QFile::encodeName(appDir.path()));
        QCOMPARE(run(tool, false), viaLoader);
        // nice/ionice wrap the loader, not the bare tool.
        QCOMPARE(run(tool, true), viaLoader);
        QCOMPARE(run(other, false), direct);
#else
        QSKIP("The AppImage is Linux-only");
#endif
    }

#if defined(Q_OS_MACOS) || defined(Q_OS_LINUX)
    void zarrPublication_data()
    {
        QTest::addColumn<QByteArray>("mode");
        QTest::addColumn<bool>("success");
        QTest::addColumn<bool>("accepted");
        QTest::newRow("verified") << QByteArray("success") << true << true;
        QTest::newRow("missing-receipt") << QByteArray("missing") << false << false;
        QTest::newRow("stale-attempt") << QByteArray("stale") << false << false;
        QTest::newRow("wrong-output") << QByteArray("wrong-output") << false << false;
        QTest::newRow("wrong-surface") << QByteArray("wrong-surface") << false << false;
        QTest::newRow("invalid-revision") << QByteArray("invalid-revision") << false << false;
        QTest::newRow("nonzero-after-receipt") << QByteArray("failed") << false << false;
        QTest::newRow("cancel-after-receipt") << QByteArray("cancel") << false << false;
        QTest::newRow("disabled") << QByteArray("disabled") << true << false;
        QTest::newRow("with-tiffs") << QByteArray("tiffs") << true << false;
    }

    void zarrPublication()
    {
        QFETCH(QByteArray, mode);
        QFETCH(bool, success);
        QFETCH(bool, accepted);
        QTemporaryDir temp;
        QVERIFY(temp.isValid());
        // An installed renderer beside this test takes precedence over PATH.
        const auto config = qgetenv("VC3D_CONFIG_DIR");
        const auto restore = qScopeGuard([&] {
            if (config.isNull()) qunsetenv("VC3D_CONFIG_DIR");
            else qputenv("VC3D_CONFIG_DIR", config);
            qunsetenv("VC3D_TEST_PUBLICATION_MODE");
        });
        qputenv("VC3D_CONFIG_DIR", QFile::encodeName(temp.path()));
        QSettings settings(temp.filePath("VC3D.ini"), QSettings::IniFormat);
        settings.setValue("tools/vc_render_tifxyz_path", temp.filePath("vc_render_tifxyz"));
        settings.sync();
        qputenv("VC3D_TEST_PUBLICATION_MODE", mode);
        QVERIFY(writeScript(temp.filePath("vc_render_tifxyz"), R"SH(
while [ "$1" != --zarr-output ]; do shift; done
out="$2"
mkdir -p "$out"
case "$VC3D_TEST_PUBLICATION_MODE" in
  disabled|tiffs) test -z "$VC3D_PUBLICATION_ATTEMPT" && exit 0 || exit 3 ;;
  missing) exit 0 ;;
  stale) VC3D_PUBLICATION_ATTEMPT=stale ;;
  wrong-output) receipt_out=/other ;;
  wrong-surface) surface=unrelated ;;
  invalid-revision) revision=invalid ;;
esac
test "$VC3D_RENDER_VOLUME_REVISION" = ct-v1 || exit 5
mkdir -p "$out.render-stage-$VC3D_PUBLICATION_ATTEMPT/zarr"
printf '{"attempt":"%s","output":"%s","surface":"%s","geometry_revision":"%s","inherited":[],"tile_sha256":{"0/0/0/0":"tile"},"native_sha256":{"0/0/0/0":"mock"}}\n' \
  "$VC3D_PUBLICATION_ATTEMPT" "${receipt_out:-$out}" \
  "${surface:-surface-uuid}" "${revision:-47454378-c8c7-4e67-824c-0307ab61e199}" > "$out.publication.json"
case "$VC3D_TEST_PUBLICATION_MODE" in
  failed) exit 37 ;;
  cancel) exec /bin/sleep 15 ;;
esac
)SH"));
        const QString output = temp.filePath("original/render.zarr");
        CommandLineToolRunner runner(nullptr, {});
        runner.setVolumePath("volume.zarr");
        runner.setStore("objects.vcobj", 1.0);
        runner.setSurface("surface-uuid");
        runner.setOutputPattern(output);
        runner.setRenderVolumeRevision(mode == "disabled" ? " " : " ct-v1 ");
        runner.setIncludeTifs(mode == "tiffs");
        runner.setRenderOutputFormat(CommandLineToolRunner::RenderOutputFormat::Zarr);
        QSignalSpy finished(&runner, &CommandLineToolRunner::toolFinished);
        QVERIFY(runner.execute(CommandLineToolRunner::Tool::RenderTifXYZ,
                               CommandLineToolRunner::ExecutionOptions::silent()));
        runner.setOutputPattern(temp.filePath("changed/render.zarr"));
        runner.setSurface("changed-surface");
        if (mode == "cancel") {
            QTRY_VERIFY_WITH_TIMEOUT(QFile::exists(output + ".publication.json"), 2000);
            runner.cancel();
        }
        expectSingleCompletion(finished);
        QCOMPARE(completionSucceeded(finished), success);
        QFile marker(output + ".accepted.sha256");
        QCOMPARE(marker.exists(), accepted);
        if (accepted) {
            QVERIFY(QDir(temp.filePath("original")).entryList({"render.zarr.render-stage-*"}).isEmpty());
            QFile receipt(output + ".publication.json");
            QVERIFY(receipt.open(QIODevice::ReadOnly));
            QVERIFY(marker.open(QIODevice::ReadOnly));
            QCOMPARE(marker.readAll(), QCryptographicHash::hash(
                receipt.readAll(), QCryptographicHash::Sha256).toHex() + '\n');
        }
    }

#endif

    void zarrRenderCanRequestSiblingTiffSlices()
    {
        CommandLineToolRunner runner(nullptr, {});
        runner.setVolumePath("volume.zarr");
        runner.setStore("objects.vcobj", 1.0);
        runner.setSurface("surface-uuid");
        const QString zarrPath = QDir::temp().filePath("render.zarr");
        runner.setOutputPattern(zarrPath);
        runner.setRenderParams(1.0f, 0, 4);
        runner.setRenderOutputFormat(CommandLineToolRunner::RenderOutputFormat::Zarr);
        runner.setIncludeTifs(true);

        const QStringList arguments =
            runner.argumentsForTesting(CommandLineToolRunner::Tool::RenderTifXYZ);
        QCOMPARE(arguments.count("--zarr-output"), 1);
        QCOMPARE(arguments.count("--tif-output"), 1);

        const int tifOption = arguments.indexOf("--tif-output");
        QVERIFY(tifOption >= 0 && tifOption + 1 < arguments.size());
        const QFileInfo zarrInfo(zarrPath);
        QCOMPARE(arguments.at(tifOption + 1),
                 zarrInfo.dir().filePath(zarrInfo.completeBaseName() + "_layers"));
    }

    void tiffRenderDoesNotAddASecondTiffOutput()
    {
        CommandLineToolRunner runner(nullptr, {});
        runner.setVolumePath("volume.zarr");
        runner.setStore("objects.vcobj", 1.0);
        runner.setSurface("surface-uuid");
        runner.setOutputPattern(QDir::temp().filePath("render_layers"));
        runner.setRenderParams(1.0f, 0, 4);
        runner.setRenderOutputFormat(CommandLineToolRunner::RenderOutputFormat::TifStack);
        runner.setIncludeTifs(true);

        const QStringList arguments =
            runner.argumentsForTesting(CommandLineToolRunner::Tool::RenderTifXYZ);
        QCOMPARE(arguments.count("--tif-output"), 1);
        QCOMPARE(arguments.count("--zarr-output"), 0);
    }

    void renderReadsTheStoredSurface()
    {
        CommandLineToolRunner runner(nullptr, {});
        runner.setVolumePath("volume.zarr");
        runner.setStore("objects.vcobj", 1.0);
        runner.setSurface("surface-uuid");
        runner.setOutputPattern(QDir::temp().filePath("render_layers"));
        const QStringList arguments =
            runner.argumentsForTesting(CommandLineToolRunner::Tool::RenderTifXYZ);
        const int store = arguments.indexOf("--store");
        const int surface = arguments.indexOf("--surface");
        QVERIFY(store >= 0 && surface >= 0);
        QCOMPARE(arguments.at(store + 1), QString("objects.vcobj"));
        QCOMPARE(arguments.at(surface + 1), QString("surface-uuid"));
        QVERIFY(!arguments.contains("--segmentation"));
    }

    // Every store tool takes the one store contract: --store, --volume-uuid,
    // its inputs as --surface, a new surface's --name, --tag.
    void storeToolsTakeOneContract()
    {
        const auto value = [](const QStringList& args, const QString& option) {
            const int at = args.indexOf(option);
            return at >= 0 && at + 1 < args.size() ? args.at(at + 1) : QString();
        };
        CommandLineToolRunner runner(nullptr, {});
        runner.setStore("objects.vcobj", 1.0);

        runner.setTraceParams("volume.zarr", "vol", "source", "trace", "params.json", "src-uuid");
        auto args = runner.argumentsForTesting(CommandLineToolRunner::Tool::GrowSegFromSegment);
        QCOMPARE(value(args, "--store"), QString("objects.vcobj"));
        QCOMPARE(value(args, "--surface"), QString("src-uuid"));
        QCOMPARE(value(args, "--volume-uuid"), QString("vol"));
        QVERIFY2(!args.contains("--voxel-scale"), "the volume's own voxels need no scale");
        QCOMPARE(value(args, "--tag"), QString("trace"));

        runner.setNeighborCopyParams("volume.zarr", "params.json", "resume-uuid", "vol", "copy", "");
        args = runner.argumentsForTesting(CommandLineToolRunner::Tool::NeighborCopy);
        QCOMPARE(value(args, "--surface"), QString("resume-uuid"));
        QCOMPARE(value(args, "--tag"), QString("copy"));

        runner.setObjRefineParams("volume.zarr", "src-uuid", "refined", "params.json", "vol");
        args = runner.argumentsForTesting(CommandLineToolRunner::Tool::AlphaCompRefine);
        QCOMPARE(value(args, "--surface"), QString("src-uuid"));
        QCOMPARE(value(args, "--name"), QString("refined"));
        QCOMPARE(args.mid(args.indexOf("volume.zarr"), 2), QStringList({"volume.zarr", "params.json"}));
        runner.setObjRefineParams("volume.zarr", "src-uuid", "", "params.json", "vol");
        args = runner.argumentsForTesting(CommandLineToolRunner::Tool::AlphaCompRefine);
        QVERIFY2(!args.contains("--name"), "no name refines in place");

        // At a working level the tools work in that level's voxels of the volume.
        runner.setStore("objects.vcobj", 0.25);
        runner.setTraceParams("volume.zarr", "vol", "source", "trace", "params.json", "src-uuid");
        args = runner.argumentsForTesting(CommandLineToolRunner::Tool::GrowSegFromSegment);
        QCOMPARE(value(args, "--volume-uuid"), QString("vol"));
        QCOMPARE(value(args, "--voxel-scale"), QString("0.25"));
    }

    void createdSurfacesComeFromReportLines()
    {
        CommandLineToolRunner runner(nullptr, {});
        QSignalSpy finished(&runner, &CommandLineToolRunner::toolFinished);
        QVERIFY(startHelper(runner, "report"));
        expectSingleCompletion(finished);
        QVERIFY(completionSucceeded(finished));
        QCOMPARE(runner.createdSurfaces(),
                 QStringList({"11111111-1111-1111-1111-111111111111",
                              "22222222-2222-2222-2222-222222222222"}));
    }
};

int main(int argc, char** argv)
{
    const QStringList arguments = [&] {
        QStringList values;
        values.reserve(argc);
        for (int i = 0; i < argc; ++i) {
            values.push_back(QString::fromLocal8Bit(argv[i]));
        }
        return values;
    }();

    if (arguments.contains(kChildArgument)) {
        return runChild(arguments);
    }

    QApplication application(argc, argv);
    TestCommandLineToolRunner test;
    return QTest::qExec(&test, argc, argv);
}

#include "test_command_line_tool_runner.moc"
