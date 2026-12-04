// Override global new/delete with mimalloc if available. Must be included
// in exactly ONE translation unit; the linker picks up the override symbols.
#if defined(VC_HAVE_MIMALLOC)
#include <mimalloc-new-delete.h>
#include <mimalloc.h>
#endif

#include <qapplication.h>
#include <QAbstractSpinBox>
#include <QCommandLineParser>
#include <QComboBox>
#include <QEvent>
#include <QImageReader>
#include <QSurfaceFormat>

#include "CWindow.hpp"
#include "SshPrompts.hpp"
#include "agent_bridge/AgentBridgeServer.hpp"
#include "VCSettings.hpp"
#include "vc/core/Version.hpp"
#include <QSettings>
#include "vc/core/types/Volume.hpp"
#include "vc/core/types/VolumePkg.hpp"
#include "vc/core/util/CrashHandler.hpp"
#include "vc/core/util/Logging.hpp"
#include "vc/core/util/QuadSurface.hpp"

#include <opencv2/core.hpp>
#include <algorithm>
#include <filesystem>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <thread>
#include <omp.h>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#if defined(__GLIBC__)
#include <malloc.h>
#endif
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#include <sys/resource.h>
#include <cerrno>
#if defined(__APPLE__)
#include <climits>  // OPEN_MAX
#endif
#endif
#ifdef __linux__
#include <sys/syscall.h>
#include <unistd.h>
#endif

// POSIX setenv with an MSVCRT/UCRT fallback (Windows has no setenv).
static void vcSetEnv(const char* name, const char* value, int overwrite)
{
#if defined(_WIN32)
    if (!overwrite && std::getenv(name)) return;
    _putenv_s(name, value);
#else
    ::setenv(name, value, overwrite);
#endif
}

// Runs before main() AND before all shared-library constructors.
// .preinit_array is processed by the dynamic linker before any .init_array,
// so env vars are visible when OpenBLAS/OpenMP create their thread pools.
static void setThreadPoliciesEarly()
{
    // Force passive wait policy so OpenMP threads sleep instead of
    // spin-waiting with sched_yield.  overwrite=1 is intentional —
    // spin-waiting on 500+ OMP threads kills the machine.
    vcSetEnv("OMP_WAIT_POLICY", "passive", 1);
    vcSetEnv("OMP_NUM_THREADS", "1", 0);       // limit OpenMP parallelism
    vcSetEnv("KMP_BLOCKTIME", "0", 1);         // LLVM/Intel OpenMP: sleep immediately
    vcSetEnv("KMP_AFFINITY", "disabled", 0);   // skip sched_setaffinity per fork/join
    vcSetEnv("OPENBLAS_NUM_THREADS", "1", 0);
    vcSetEnv("GOTO_NUM_THREADS", "1", 0);      // legacy name for OpenBLAS
    vcSetEnv("MKL_NUM_THREADS", "1", 0);       // Intel MKL
}
#ifdef __linux__
__attribute__((section(".preinit_array"), used))
static auto preinitFn = &setThreadPoliciesEarly;
#endif

// Raise the soft limit on open files to 65536 (or the hard limit, if lower). Remote volumes,
// Lasagna datasets and the object store each keep files and HTTP connections
// open; the 1024 that Linux desktops start a process with ran out while placing
// control points on a fibre with remote normals, and every later open() failed
// (a Lasagna manifest that could not be read, an OpenGL context the NVIDIA
// driver could not keep). The soft limit stays a bounded number: children
// inherit it, and some close every descriptor up to it. VC3D's own code and
// vc_reader use poll()/libcurl, never select(), so descriptors above FD_SETSIZE
// are safe.
static void raiseOpenFileLimit()
{
#ifndef _WIN32
    constexpr rlim_t kWanted = 65536;
    rlimit limit{};
    if (::getrlimit(RLIMIT_NOFILE, &limit) != 0)
        return;
    rlim_t target = kWanted;
    if (limit.rlim_max != RLIM_INFINITY)
        target = std::min(target, limit.rlim_max);
#if defined(__APPLE__)
    // macOS refuses a soft limit above OPEN_MAX even when the hard one is unlimited.
    target = std::min<rlim_t>(target, OPEN_MAX);
#endif
    if (limit.rlim_cur == RLIM_INFINITY || limit.rlim_cur >= target)
        return;
    limit.rlim_cur = target;
    if (::setrlimit(RLIMIT_NOFILE, &limit) != 0)
        std::fprintf(stderr, "VC3D: could not raise the open-file limit to %llu: %s\n",
                     static_cast<unsigned long long>(target), std::strerror(errno));
#endif
}

static bool hasCliFlag(int argc, char* argv[], const char* flag)
{
    for (int i = 1; i < argc; ++i) {
        if (argv[i] && std::strcmp(argv[i], flag) == 0)
            return true;
    }
    return false;
}

class WheelFocusFilter final : public QObject
{
protected:
    bool eventFilter(QObject* watched, QEvent* event) override
    {
        // Polish fires once per widget as it is styled, so this catches every
        // combo/spinner app-wide, including ones created later. StrongFocus
        // (vs the default WheelFocus) stops the wheel from focusing the
        // widget as the cursor passes over it.
        if (event->type() == QEvent::Polish) {
            auto* widget = qobject_cast<QWidget*>(watched);
            if (widget && (qobject_cast<QAbstractSpinBox*>(widget) ||
                           qobject_cast<QComboBox*>(widget))) {
                widget->setFocusPolicy(Qt::StrongFocus);
            }
            return QObject::eventFilter(watched, event);
        }

        if (event->type() != QEvent::Wheel)
            return QObject::eventFilter(watched, event);

        auto* widget = qobject_cast<QWidget*>(watched);
        while (widget) {
            if (auto* spinBox = qobject_cast<QAbstractSpinBox*>(widget)) {
                if (!spinBox->hasFocus()) {
                    event->ignore();
                    return true;
                }
                break;
            }
            if (auto* comboBox = qobject_cast<QComboBox*>(widget)) {
                if (!comboBox->hasFocus()) {
                    event->ignore();
                    return true;
                }
                break;
            }
            widget = widget->parentWidget();
        }

        return QObject::eventFilter(watched, event);
    }
};

#if defined(__GNUC__) || defined(__clang__)
__attribute__((visibility("default")))
#endif
auto main(int argc, char* argv[]) -> int
{
#ifdef _WIN32
    // GUI-subsystem exe: stdout/stderr are detached by default. When launched
    // from a terminal, reattach them so logs and --version/--help output are
    // visible; double-click launches still get no console window.
    if (::AttachConsole(ATTACH_PARENT_PROCESS)) {
        std::freopen("CONOUT$", "w", stdout);
        std::freopen("CONOUT$", "w", stderr);
    }
#endif

    vc::crash::install();
    raiseOpenFileLimit();

    // A headless benchmark is not the user's session: it runs on a copy of
    // their settings in a config directory of its own, so the window layout
    // it restores and saves (on an offscreen display) never reaches theirs.
    // The copy still names the same remote cache, which stays shared.
    if (hasCliFlag(argc, argv, "--bench-fiber-map") && std::getenv("VC3D_CONFIG_DIR") == nullptr) {
        try {
            const auto settings = vc::settings::settingsFilePath();
            const auto cache = vc::settings::remoteCachePath();
            const auto benchDirectory = settings.parent_path() / "bench-config";
            std::filesystem::create_directories(benchDirectory);
            std::filesystem::copy_file(settings, benchDirectory / settings.filename(),
                                       std::filesystem::copy_options::overwrite_existing);
            {
                QSettings copy(QString::fromStdString((benchDirectory / settings.filename()).string()),
                               QSettings::IniFormat);
                copy.setValue(vc::settings::kRemoteCacheDirectory, QString::fromStdString(cache.string()));
            }
            qputenv("VC3D_CONFIG_DIR", QByteArray::fromStdString(benchDirectory.string()));
            std::cout << "bench: settings copied to " << benchDirectory.string() << std::endl;
        } catch (const std::exception& problem) {
            std::cerr << "bench: could not set up its own settings: " << problem.what() << std::endl;
            return 2;
        }
    }

#ifndef __linux__
    // On non-Linux, preinit_array is unavailable so set env vars at start of main.
    // This may be too late for some libraries that init in static constructors.
    setThreadPoliciesEarly();
#endif

#if defined(__GLIBC__) && !defined(VC_HAVE_MIMALLOC)
    // Tune glibc's malloc to give freed pages back to the OS more aggressively.
    // Bound per-thread arenas before VC3D creates its worker pools. Smaller
    // volume chunks increasingly use arena allocations rather than independent
    // mmaps; allowing glibc's default (up to 8 * CPU count) let OpenMP/thread
    // pool multiplication retain tens of GiB in 128-MiB arena mappings even
    // after the cache references were released.
    ::mallopt(M_ARENA_MAX, 4);
    // Lower M_MMAP_THRESHOLD pushes bigger allocations through mmap (returned
    // independently on free), reducing main-heap fragmentation. Lower
    // M_TRIM_THRESHOLD runs sbrk-trim more often. Only takes effect when
    // mimalloc isn't overriding malloc.
    ::mallopt(M_MMAP_THRESHOLD, 128 * 1024);
    ::mallopt(M_TRIM_THRESHOLD, 128 * 1024);
#endif

#if defined(VC_HAVE_MIMALLOC)
    // Return freed pages to the OS immediately rather than holding them in
    // mimalloc's page cache. Matters for VC3D's allocation pattern: big
    // transient buffers (decoded chunks, render scratch, shard reads) are
    // freed quickly but the default delay keeps their pages committed,
    // inflating RSS during bulk-download workloads on RAM-constrained
    // machines. purge_decommits=1 actually decommits (not just reset);
    // purge_delay=0 skips the decommit-queue timeout; arena_eager_commit=0
    // avoids pre-committing arenas that never see writes.
    mi_option_set(mi_option_purge_decommits, 1);
    mi_option_set(mi_option_purge_delay, 0);
    mi_option_set(mi_option_arena_eager_commit, 0);
#endif

#ifndef _WIN32
    // LLVM/Intel OpenMP: set blocktime=0 so threads sleep immediately after
    // parallel regions. dlsym avoids weak-symbol issues under LTO.
    if (auto fn = reinterpret_cast<void(*)(int)>(dlsym(RTLD_DEFAULT, "kmp_set_blocktime")))
        fn(0);

    // omp_set_num_threads(1) below only binds the main thread: a QThreadPool
    // worker that reaches a parallel region would still get a team of every
    // core. LLVM OpenMP can set the process-wide default instead, so worker
    // threads stay at one thread too and explicit num_threads clauses still
    // apply. Child processes do not inherit this default; the tools VC3D starts
    // get the OMP_NUM_THREADS that setThreadPoliciesEarly() exports, unless
    // their dialog sets a thread count.
    if (auto fn = reinterpret_cast<void(*)(const char*)>(dlsym(RTLD_DEFAULT, "kmp_set_defaults")))
        fn("OMP_NUM_THREADS=1");

    // Also call openblas_set_num_threads(1) at runtime in case the env var
    // was too late for this particular build's init order.
    if (auto fn = reinterpret_cast<void(*)(int)>(dlsym(RTLD_DEFAULT, "openblas_set_num_threads")))
        fn(1);

    // Kill OpenBLAS spin-waiting thread pool entirely. The pthreads build
    // creates N threads at init that busy-wait even when set to 1 thread.
    // blas_shutdown() terminates all pool threads. If OpenBLAS is needed
    // later, blas_thread_init() will be called automatically.
    if (auto fn = reinterpret_cast<void(*)()>(dlsym(RTLD_DEFAULT, "blas_shutdown")))
        fn();
#endif

    omp_set_num_threads(1);  // All parallelism is explicit (QThreadPool); OMP threads just spin-wait
    cv::setNumThreads(1);

    // Workaround for Qt dock widget issues on Wayland (QTBUG-87332)
    // Floating dock widgets become unmovable after initial drag on Wayland.
    // Force XCB (X11/XWayland) platform to restore full functionality.
    if (qEnvironmentVariableIsEmpty("QT_QPA_PLATFORM")) {
        if (!qEnvironmentVariableIsEmpty("WAYLAND_DISPLAY")) {
            qputenv("QT_QPA_PLATFORM", "xcb");
        }
    }

    // VC3D uses traditional QWidget painting for the shell UI. Avoid Qt's
    // RHI-backed widget flushing path unless the user explicitly opts in;
    // it can route ordinary exposes through GLX and crash in some NVIDIA
    // driver/Qt combinations before any project code is on the stack.
    if (qEnvironmentVariableIsEmpty("QT_WIDGETS_RHI")) {
        qputenv("QT_WIDGETS_RHI", "0");
    }

    // QOpenGLWidget's compositing/share contexts must use the same core profile
    // as Fibers 3D. On macOS this must be set before QApplication construction;
    // a legacy share context otherwise falls back to an unshared renderer.
    // CT views continue to use their existing QWidget/CPU rendering path.
    QSurfaceFormat glFormat;
    glFormat.setVersion(3, 3);
    glFormat.setProfile(QSurfaceFormat::CoreProfile);
    glFormat.setDepthBufferSize(24);
    glFormat.setSamples(4);
    QSurfaceFormat::setDefaultFormat(glFormat);

    QApplication app(argc, argv);
    // Headless timing of the fiber map's Update, for measuring the stages and
    // re-measuring them after a change (FiberMapBenchmark.cpp).
    if (hasCliFlag(argc, argv, "--bench-fiber-map")) {
        extern int runFiberMapBenchmark(const QString& project, bool followSolve, int runs,
                                        const QString& solveNormals);
        QString project, solveNormals;
        int runs = 1;
        for (int i = 1; i < argc; ++i) {
            const QString argument = QString::fromLocal8Bit(argv[i]);
            if (argument == QLatin1String("--bench-fiber-map") && i + 1 < argc)
                project = QString::fromLocal8Bit(argv[++i]);
            else if (argument == QLatin1String("--runs") && i + 1 < argc)
                runs = QString::fromLocal8Bit(argv[++i]).toInt();
            else if (argument == QLatin1String("--solve") && i + 1 < argc)
                solveNormals = QString::fromLocal8Bit(argv[++i]);
        }
        const bool follow = hasCliFlag(argc, argv, "--follow-solve");
        const int result = runFiberMapBenchmark(project, follow, std::max(1, runs), solveNormals);
        std::cout.flush();
        std::cerr.flush();
        std::_Exit(result);
    }
#ifdef VC_TESTING
    if (hasCliFlag(argc, argv, "--test-viewer-regressions")) {
        extern int runViewerRegressionTests();
        const int result = runViewerRegressionTests();
        std::cout.flush(); std::cerr.flush();
        std::_Exit(result);
    }
    if (hasCliFlag(argc, argv, "--test-scene-3d")) {
        extern int runScene3DPanelTests();
        const int result = runScene3DPanelTests();
        std::cout.flush(); std::cerr.flush();
        std::_Exit(result);
    }
    if (hasCliFlag(argc, argv, "--test-object-store")) {
        extern int runObjectStoreControllerTests();
        const int result=runObjectStoreControllerTests();
        std::cout.flush(); std::cerr.flush();
        // Match normal vc3d shutdown after controller/state cleanup.
        std::_Exit(result);
    }
    if (hasCliFlag(argc, argv, "--test-surface-panel")) {
        extern int runSurfacePanelStoreTests();
        const int result = runSurfacePanelStoreTests();
        std::cout.flush(); std::cerr.flush();
        std::_Exit(result);
    }
#endif
    // Wide surface-aligned Spiral overlays can legitimately exceed Qt's
    // 128-MiB default image-I/O allocation limit. Set the Qt runtime value
    // after QApplication construction because Qt may cache the environment
    // setting before VC3D's pre-main hook runs. Preserve an explicit user
    // override and retain a finite allocation guard.
    if (qEnvironmentVariableIsEmpty("QT_IMAGEIO_MAXALLOC")) {
        QImageReader::setAllocationLimit(512);
    }
    WheelFocusFilter wheelFocusFilter;
    app.installEventFilter(&wheelFocusFilter);
    QApplication::setOrganizationName("Vesuvius Challenge");
    QApplication::setApplicationName("VC3D");
    QApplication::setWindowIcon(QIcon(":/images/logo.png"));
    QApplication::setApplicationVersion(QString::fromStdString(ProjectInfo::VersionString()));
    vc3d::installSshPrompts();

    // Handle this before constructing the main window. QCommandLineParser's
    // built-in version option normally exits from process(), but keeping the
    // probe explicit makes the packaged GUI-subsystem executable a reliable
    // non-interactive smoke test on Windows.
    if (hasCliFlag(argc, argv, "--version")) {
        std::cout << QApplication::applicationName().toStdString() << ' '
                  << QApplication::applicationVersion().toStdString() << std::endl;
        std::cout.flush();
        std::cerr.flush();
        std::_Exit(0);
    }

    std::cout << "VC3D commit: " << ProjectInfo::RepositoryHash() << std::endl;
    std::cout << "creating remote volume cache at "
              << vc3d::remoteCachePath().toUtf8().constData() << std::endl;

    QCommandLineParser parser;
    parser.setApplicationDescription("VC3D - Volume Cartographer 3D Viewer");
    parser.addHelpOption();
    parser.addVersionOption();

    QCommandLineOption skipShapeCheckOption(
        "skip-shape-check",
        "Skip validation of zarr shape against meta.json dimensions");
    parser.addOption(skipShapeCheckOption);

    QCommandLineOption cacheSizeOption(
        "cache-size",
        QString("Set the memory cache size in gigabytes (default: the RAM cache setting, %1 GB if unset).")
            .arg(vc3d::settings::perf::RAM_CACHE_SIZE_GB_DEFAULT),
        "GB");
    parser.addOption(cacheSizeOption);

    QCommandLineOption volumePackageOption(
        "project",
        "Open a project (.vcproj) at startup.",
        "path");
    parser.addOption(volumePackageOption);
    QCommandLineOption attachStoreOption(
        "attach-store", "Attach an existing writable object store (.vcobj) beside the project.", "path");
    parser.addOption(attachStoreOption);

    QCommandLineOption debugOption(
        "debug",
        "Enable verbose diagnostic logging while loading surfaces.");
    parser.addOption(debugOption);

    QCommandLineOption profileOption(
        "profile",
        "Enable VC3D render profiling logs.");
    parser.addOption(profileOption);

    QCommandLineOption agentBridgeOption(
        "agent-bridge",
        "Enable the agent bridge (JSON-RPC over a local socket) on the default "
        "socket name vc3d-agent-<pid>.");
    parser.addOption(agentBridgeOption);

    QCommandLineOption agentBridgeNameOption(
        "agent-bridge-name",
        "Enable the agent bridge on an explicit QLocalServer name (implies "
        "--agent-bridge).",
        "name");
    parser.addOption(agentBridgeNameOption);

    parser.process(app);

    if (parser.isSet(debugOption)) {
        SetDebugLoggingEnabled(true);
        SetLogLevel("debug");
    }


    if (parser.isSet(profileOption)) {
        SetProfileLoggingEnabled(true);
        Logger()->info("[vc3d-profile] enabled");
    }

    if (parser.isSet(skipShapeCheckOption)) {
        Volume::skipShapeCheck = true;
    }

    // RAM cache size: CLI flag > settings > default
    size_t cacheSizeGB = 0;
    {
        using namespace vc3d::settings;
        QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
        cacheSizeGB = settings.value(perf::RAM_CACHE_SIZE_GB, perf::RAM_CACHE_SIZE_GB_DEFAULT).toULongLong();
    }
    if (parser.isSet(cacheSizeOption)) {
        bool ok = false;
        const qulonglong parsed = parser.value(cacheSizeOption).toULongLong(&ok);
        if (!ok || parsed == 0) {
            std::cerr << "Error: Invalid cache size. Must be a positive integer (GB)." << std::endl;
            return 1;
        }
        if (parsed > 256) {
            std::cerr << "Warning: Cache size " << parsed
                      << " GB is very large. Ensure sufficient system memory." << std::endl;
        }
        cacheSizeGB = static_cast<size_t>(parsed);
    }

    int rc = 0;
    {
        CWindow aWin(cacheSizeGB);

        if (parser.isSet(volumePackageOption)) {
            QString errorMessage;
            if (!aWin.openVolumePackage(parser.value(volumePackageOption).trimmed(),
                                        false,
                                        &errorMessage)) {
                std::cerr << "Error: " << errorMessage.toStdString() << std::endl;
                std::cout.flush();
                std::cerr.flush();
                std::_Exit(2);
            }
        }

        if (parser.isSet(attachStoreOption)) {
            aWin.attachStore(parser.value(attachStoreOption).trimmed());
        }

        // Agent bridge (opt-in, off by default). Constructed only when a bridge
        // flag is present, so normal runs pay zero cost and open no socket.
        std::unique_ptr<AgentBridgeServer> agentBridge;
        const bool bridgeRequested =
            parser.isSet(agentBridgeOption) || parser.isSet(agentBridgeNameOption);
        if (bridgeRequested) {
            QString bridgeName = parser.value(agentBridgeNameOption).trimmed();
            if (bridgeName.isEmpty()) {
                bridgeName = QStringLiteral("vc3d-agent-%1")
                                 .arg(QCoreApplication::applicationPid());
            }
            agentBridge = std::make_unique<AgentBridgeServer>(&aWin);
            if (!agentBridge->listen(bridgeName)) {
                std::cerr << "Error: agent bridge failed to listen on '"
                          << bridgeName.toStdString() << "'." << std::endl;
                std::cout.flush();
                std::cerr.flush();
                // Exit like the std::_Exit path below rather than returning: a plain
                // return runs DSO finalizers (gnutls/libtasn1 free through mimalloc
                // post-teardown) and segfaults in _dl_fini. Nothing has loaded yet.
                std::_Exit(2);
            }
            std::cout << "VC3D-AGENT-BRIDGE: listening name="
                      << agentBridge->serverName().toStdString()
                      << " path=" << agentBridge->fullServerName().toStdString()
                      << std::endl;
            std::cout.flush();
        }

        aWin.show();
        rc = QApplication::exec();
    }
    // Skip DSO finalizers: gnutls/libtasn1 destructors free through mimalloc after
    // its own teardown, segfaulting in _dl_fini on every otherwise-clean exit.
    // CWindow (above scope) has already run its real cleanup.
    std::cout.flush();
    std::cerr.flush();
    std::_Exit(rc);
}
