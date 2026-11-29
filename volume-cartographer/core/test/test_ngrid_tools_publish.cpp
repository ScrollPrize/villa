// The command-line tools that publish results derived from normal grids
// (vc_gen_umbilicus, vc_ngrids --vis-ply), run on a streamed store with range
// reads: when a slice's later regions cannot be read, they report it and
// publish nothing, leaving earlier results as they were; with every region
// read they publish as before.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "support/LoopbackHttpServer.hpp"
#include "vc/core/util/GridStore.hpp"
#include "vc/core/util/AnonymousPages.hpp"
#include "vc/core/util/NormalGridVolume.hpp"

#include <vc_reader/zarr.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <csignal>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

namespace fs = std::filesystem;
using vc::test::LoopbackHttpServer;

namespace {

constexpr int kSparse = 1000;  // slices 1000 and 2000 on each plane
constexpr double kPi = 3.14159265358979323846;

std::string gridName(int slice)
{
    char name[32];
    std::snprintf(name, sizeof name, "%06d.grid", slice);
    return name;
}

std::string readFile(const fs::path& path)
{
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// Concentric circles around (4000, 4000), as a scroll section is around its
// umbilicus: big enough that a range reader reads it in many regions.
void writeSection(const fs::path& path)
{
    vc::core::util::GridStore gs(cv::Rect(0, 0, 8000, 8000), 64);
    for (double r = 300.0; r <= 3500.0; r += 80.0) {
        const int n = std::max(8, int(2.0 * kPi * r / 12.0));
        std::vector<cv::Point> pts;
        for (int i = 0; i < n; ++i)
            pts.emplace_back(cvRound(4000 + r * std::cos(2.0 * kPi * i / n)), cvRound(4000 + r * std::sin(2.0 * kPi * i / n)));
        for (int i = 0; i + 1 < n; ++i) gs.add({pts[i], pts[i + 1]});
    }
    gs.save(path.string());
}

struct Store {
    fs::path scratch = fs::temp_directory_path() / ("vc_ngrid_tools_" + std::to_string(vc::pages::pid()));
    fs::path store = scratch / "store", config = scratch / "config", root = scratch / "cache", out = scratch / "out";
    LoopbackHttpServer server;
    std::string url = server.url() + "/ng";
    fs::path dir = vcr::zarr::decodedCachePath(root, url);
    std::atomic<int> rangeRequestsFor2000{0};
    std::atomic<bool> deny{false};

    Store()
    {
        fs::remove_all(scratch);
        fs::create_directories(store / "xy");
        fs::create_directories(config);
        fs::create_directories(out);
        std::ofstream(store / "metadata.json") << R"({"sparse-volume": )" << kSparse << R"(, "spiral-step": 20.0})";
        writeSection(store / "xy" / gridName(1000));
        writeSection(store / "xy" / gridName(2000));
        server.sendETags();
        server.serveDirectory(store, "/ng");
        // With `deny`, slice 2000's regions after its first read (the header)
        // are refused; whole GETs are still answered.
        server.setHandler([this](const LoopbackHttpServer::Request& request) -> std::optional<LoopbackHttpServer::Response> {
            if (request.path != "/ng/xy/" + gridName(2000) || request.header("range").empty()) return std::nullopt;
            if (deny && rangeRequestsFor2000.fetch_add(1) >= 1) return LoopbackHttpServer::Response{403, "", {}, false};
            return std::nullopt;
        });
        fs::create_directories(dir);
        REQUIRE(vc::core::util::writeNormalGridsRemoteMarker(dir, url));
        std::ofstream(config / "VC3D.ini") << "[perf]\nremote_cache_min_free_gib=0\n";
        setenv("VC3D_CONFIG_DIR", config.c_str(), 1);
        setenv("VC_NORMAL_GRID_RANGE_READS", "1", 1);
        // Once, as a viewer would: the store's metadata.json is then in the
        // marker directory, which is how the tools recognise a volume there.
        vc::core::util::NormalGridVolume opened(dir.string());
        REQUIRE(fs::exists(dir / "metadata.json"));
    }
    ~Store()
    {
        unsetenv("VC_NORMAL_GRID_RANGE_READS");
        std::error_code ec;
        fs::remove_all(scratch, ec);
    }
    // A fresh cache for each run, so every run reads from the server.
    void freshCache()
    {
        for (const auto& entry : fs::directory_iterator(dir))
            if (entry.path().filename() != vc::core::util::kNormalGridsRemoteMarker &&
                entry.path().filename() != "metadata.json")
                fs::remove_all(entry.path());
        rangeRequestsFor2000 = 0;
    }
    bool leftovers() const
    {
        for (const auto& entry : fs::directory_iterator(out))
            if (entry.path().filename().string().find(".tmp.") != std::string::npos) return true;
        return false;
    }
};

// Runs a built tool; its exit status (-1 when it did not exit). With
// `maxFileBytes`, no file it writes can grow past that (its writes fail, as
// on a full disk; the log is written before the limit applies).
int run(const char* variable, std::vector<std::string> args, const fs::path& log, rlim_t maxFileBytes = 0)
{
    const char* binary = std::getenv(variable);
    REQUIRE_MESSAGE(binary != nullptr, variable << " is not set");
    args.insert(args.begin(), binary);
    const pid_t child = ::fork();
    if (child == 0) {
        std::FILE* f = std::freopen(log.c_str(), "w", stdout);
        (void)f;
        ::dup2(::fileno(stdout), 2);
        if (maxFileBytes) {
            std::signal(SIGXFSZ, SIG_IGN);  // a failed write, not a killed process
            const rlimit limit{maxFileBytes, maxFileBytes};
            ::setrlimit(RLIMIT_FSIZE, &limit);
        }
        std::vector<char*> argv;
        for (auto& a : args) argv.push_back(a.data());
        argv.push_back(nullptr);
        ::execv(binary, argv.data());
        ::_exit(127);
    }
    int status = 0;
    ::waitpid(child, &status, 0);
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

}  // namespace

TEST_CASE("vc_gen_umbilicus with range reads: a slice whose regions stop arriving is reported, nothing written")
{
    Store s;
    const auto json = s.out / "umbilicus.json", csv = s.out / "umbilicus.csv";
    const std::vector<std::string> args{"-i", s.dir.string(), "-o", json.string(), "--csv", csv.string(),
                                        "--slices", "1000,2000", "--seed", "1"};
    REQUIRE(run("VC_GEN_UMBILICUS_BIN", args, s.out / "ok.log") == 0);
    const auto json0 = readFile(json), csv0 = readFile(csv);
    CHECK(json0.find("control_points") != std::string::npos);
    CHECK(std::count(csv0.begin(), csv0.end(), '\n') == 3);  // a header, one row per slice

    s.freshCache();
    s.deny = true;
    CHECK(run("VC_GEN_UMBILICUS_BIN", args, s.out / "denied.log") != 0);
    CHECK(s.rangeRequestsFor2000 > 1);  // its later regions were asked for, and refused
    CHECK(readFile(s.out / "denied.log").find("normal grid reads failed") != std::string::npos);
    CHECK(readFile(json) == json0);  // the earlier results, as they were
    CHECK(readFile(csv) == csv0);
}

TEST_CASE("vc_ngrids --vis-ply with range reads: a slice whose regions stop arriving is reported, the PLY kept")
{
    Store s;
    const auto ply = s.out / "grids.ply";
    const std::vector<std::string> args{"-i", s.dir.string(), "--vis-ply", ply.string(),
                                        "--crop", "0", "0", "1000", "8000", "8000", "2001"};
    REQUIRE(run("VC_NGRIDS_BIN", args, s.out / "ok.log") == 0);
    const auto ply0 = readFile(ply);
    CHECK(ply0.find("element edge") != std::string::npos);
    CHECK(!s.leftovers());

    s.freshCache();
    s.deny = true;
    CHECK(run("VC_NGRIDS_BIN", args, s.out / "denied.log") != 0);
    CHECK(s.rangeRequestsFor2000 > 1);
    CHECK(readFile(s.out / "denied.log").find("normal grid reads failed") != std::string::npos);
    CHECK(readFile(ply) == ply0);  // not replaced by one lacking slice 2000's paths
    CHECK(!s.leftovers());         // nor its staged copy left behind
}

TEST_CASE("vc_ngrids --vis-ply: a PLY that cannot be written whole leaves the one there as it was")
{
    Store s;
    const auto ply = s.out / "grids.ply";
    const std::vector<std::string> args{"-i", s.dir.string(), "--vis-ply", ply.string(),
                                        "--crop", "0", "0", "1000", "8000", "8000", "2001"};
    REQUIRE(run("VC_NGRIDS_BIN", args, s.out / "ok.log") == 0);
    const auto ply0 = readFile(ply);
    REQUIRE(ply0.size() > 4096);
    // The slices are read from what the first run kept; the PLY's writes fail.
    CHECK(run("VC_NGRIDS_BIN", args, s.out / "full.log", ply0.size() / 2) != 0);
    CHECK(readFile(s.out / "full.log").find("Failed to write") != std::string::npos);
    CHECK(readFile(ply) == ply0);
    CHECK(!s.leftovers());
}
