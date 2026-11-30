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
#include <functional>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <vector>

#include <csignal>
#include <grp.h>
#include <sys/resource.h>
#include <sys/stat.h>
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
    // While set and true, every request for slice 2000 is refused.
    std::function<bool()> refuse2000When;
    std::atomic<int> refused2000{0};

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
            if (request.path == "/ng/xy/" + gridName(2000) && refuse2000When && refuse2000When()) {
                ++refused2000;
                return LoopbackHttpServer::Response{403, "", {}, false};
            }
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

// Runs a built tool, its output kept in `log`; its exit status (-1 when it
// did not exit). With `maxFileBytes`, no file it writes can grow past that
// (its writes fail, as on a full disk); its output comes through a pipe, so
// the log is whole all the same.
int run(const char* variable, std::vector<std::string> args, const fs::path& log, rlim_t maxFileBytes = 0)
{
    const char* binary = std::getenv(variable);
    REQUIRE_MESSAGE(binary != nullptr, variable << " is not set");
    args.insert(args.begin(), binary);
    int pipefd[2];
    REQUIRE(::pipe(pipefd) == 0);
    const pid_t child = ::fork();
    if (child == 0) {
        ::close(pipefd[0]);
        ::dup2(pipefd[1], 1);
        ::dup2(pipefd[1], 2);
        ::close(pipefd[1]);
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
    ::close(pipefd[1]);
    std::string output;
    char buffer[4096];
    for (ssize_t n; (n = ::read(pipefd[0], buffer, sizeof buffer)) > 0;) output.append(buffer, std::size_t(n));
    ::close(pipefd[0]);
    int status = 0;
    ::waitpid(child, &status, 0);
    std::ofstream(log, std::ios::binary) << output;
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

TEST_CASE("vc_ngrids --vis-ply with range reads: no slice is read after the PLY is opened")
{
    // As a reviewer found: slices held in memory only (the cache is below its
    // free-space floor) and little of that, so what the export read first is
    // evicted before it writes. The PLY is written from what was read, so a
    // slice that cannot be read once the PLY has been truncated is not needed.
    Store s;
    std::ofstream(s.config / "VC3D.ini") << "[perf]\nremote_cache_min_free_gib=1000000\n";
    setenv("VC_NORMAL_GRID_RANGE_MEMORY_BYTES", "131072", 1);
    const auto ply = s.out / "grids.ply";
    const std::vector<std::string> args{"-i", s.dir.string(), "--vis-ply", ply.string(),
                                        "--crop", "0", "0", "1000", "8000", "8000", "2001"};
    REQUIRE(run("VC_NGRIDS_BIN", args, s.out / "ok.log") == 0);
    const auto ply0 = readFile(ply);
    REQUIRE(ply0.size() > 4096);

    s.freshCache();
    s.refuse2000When = [&] {
        std::error_code ec;
        return fs::file_size(ply, ec) != ply0.size();  // once it is truncated
    };
    const int status = run("VC_NGRIDS_BIN", args, s.out / "again.log");
    s.refuse2000When = nullptr;
    unsetenv("VC_NORMAL_GRID_RANGE_MEMORY_BYTES");
    if (status != 0) MESSAGE(readFile(s.out / "again.log"));
    CHECK(status == 0);
    CHECK(s.refused2000 == 0);  // nothing asked for once the PLY was opened
    CHECK(readFile(ply) == ply0);
    CHECK(!s.leftovers());
}

TEST_CASE("vc_ngrids --vis-ply: a PLY that cannot be written whole is reported")
{
    // Written as main always wrote it, straight into the file (taking no more
    // disk than main): a write that fails (a full disk) cannot leave the old
    // PLY, but it is reported, not taken for success.
    Store s;
    const auto ply = s.out / "grids.ply";
    const std::vector<std::string> args{"-i", s.dir.string(), "--vis-ply", ply.string(),
                                        "--crop", "0", "0", "1000", "8000", "8000", "2001"};
    REQUIRE(run("VC_NGRIDS_BIN", args, s.out / "ok.log") == 0);
    const auto size = readFile(ply).size();
    REQUIRE(size > 4096);
    // The slices are read from what the first run kept; the PLY's writes fail.
    CHECK(run("VC_NGRIDS_BIN", args, s.out / "full.log", size / 2) != 0);
    CHECK(readFile(s.out / "full.log").find("Failed to write") != std::string::npos);
    CHECK(!s.leftovers());
}

namespace {

struct stat statOf(const fs::path& path)
{
    struct stat st{};
    REQUIRE(::stat(path.c_str(), &st) == 0);
    return st;
}

// What a command prints (its standard output).
std::string output(const std::string& command)
{
    std::string out;
    if (std::FILE* p = ::popen(command.c_str(), "r")) {
        char buffer[512];
        while (std::fgets(buffer, sizeof buffer, p)) out += buffer;
        ::pclose(p);
    }
    return out;
}

// The file's ACL entries as text, or empty when the platform has no tool.
std::string aclOf(const fs::path& path)
{
#if defined(__APPLE__)
    // `ls -le`: the ACL entries follow the file's line.
    const auto listing = output("ls -led '" + path.string() + "'");
    const auto line = listing.find('\n');
    return line == std::string::npos ? std::string() : listing.substr(line + 1);
#else
    return output("getfacl -c '" + path.string() + "' 2>/dev/null");
#endif
}

// Denies `nobody` reading the file; false where that cannot be done here.
bool denyNobody(const fs::path& path)
{
#if defined(__APPLE__)
    return std::system(("chmod +a 'user:nobody deny read' '" + path.string() + "'").c_str()) == 0;
#else
    return std::system(("setfacl -m u:nobody:--- '" + path.string() + "' 2>/dev/null").c_str()) == 0;
#endif
}

// Gives the directory a default ACL that grants `nobody` reading new files
// but masks the grant (the mask lets nothing through); false where that
// cannot be done here.
bool restrictiveDefaultAcl(const fs::path& dir)
{
#if defined(__APPLE__)
    return std::system(("chmod +a 'user:nobody deny read,file_inherit' '" + dir.string() + "'").c_str()) == 0;
#else
    return std::system(("setfacl -d -m u::rw,g::r,o::r,u:nobody:r,m::--- '" + dir.string() + "' 2>/dev/null").c_str()) == 0;
#endif
}

// A group this user can give its files other than its own, if any.
std::optional<gid_t> anotherGroup()
{
    if (::geteuid() == 0) {
        if (const auto* g = ::getgrnam("nogroup")) return g->gr_gid;
        if (const auto* g = ::getgrnam("nobody")) return g->gr_gid;
        return gid_t(65534);
    }
    gid_t groups[256];
    const int n = ::getgroups(256, groups);
    for (int i = 0; i < n; ++i)
        if (groups[i] != ::getegid()) return groups[i];
    return std::nullopt;
}

}  // namespace

TEST_CASE("vc_ngrids --vis-ply: a replaced PLY keeps the access the old one had")
{
    Store s;
    const mode_t umaskBefore = ::umask(022);
    const auto args = [&](const fs::path& ply) {
        return std::vector<std::string>{"-i", s.dir.string(), "--vis-ply", ply.string(),
                                        "--crop", "0", "0", "1000", "8000", "8000", "2001"};
    };

    SUBCASE("its mode") {
        const auto ply = s.out / "private.ply";
        REQUIRE(run("VC_NGRIDS_BIN", args(ply), s.out / "first.log") == 0);
        CHECK((statOf(ply).st_mode & 07777) == 0644);  // a new file: as the umask has it
        REQUIRE(::chmod(ply.c_str(), 0600) == 0);
        REQUIRE(run("VC_NGRIDS_BIN", args(ply), s.out / "again.log") == 0);
        CHECK((statOf(ply).st_mode & 07777) == 0600);
    }
    SUBCASE("its group, in a directory that hands out another") {
        const auto other = anotherGroup();
        if (!other) {
            MESSAGE("no second group to test with");
        } else {
            const auto shared = s.out / "shared";
            fs::create_directories(shared);
            REQUIRE(::chown(shared.c_str(), static_cast<uid_t>(-1), *other) == 0);
            REQUIRE(::chmod(shared.c_str(), 02775) == 0);  // setgid: new files get its group
            const auto ply = shared / "grids.ply";
            REQUIRE(run("VC_NGRIDS_BIN", args(ply), s.out / "first.log") == 0);
            REQUIRE(::chown(ply.c_str(), static_cast<uid_t>(-1), ::getegid()) == 0);
            REQUIRE(::chmod(ply.c_str(), 0640) == 0);
            REQUIRE(run("VC_NGRIDS_BIN", args(ply), s.out / "again.log") == 0);
            CHECK(statOf(ply).st_gid == ::getegid());
            CHECK((statOf(ply).st_mode & 07777) == 0640);
        }
    }
    SUBCASE("a new one gets what its directory gives any new file") {
        const auto dir = s.out / "restricted";
        fs::create_directories(dir);
        if (!restrictiveDefaultAcl(dir)) {
            MESSAGE("no default ACL support here");
        } else {
            const auto ply = dir / "grids.ply", plain = dir / "plain";
            { std::ofstream(plain) << "x"; }  // created the usual way
            REQUIRE(run("VC_NGRIDS_BIN", args(ply), s.out / "first.log") == 0);
            CHECK((statOf(ply).st_mode & 07777) == (statOf(plain).st_mode & 07777));
            CHECK(statOf(ply).st_gid == statOf(plain).st_gid);
            // Whatever ACL the directory gives a new file (on Linux, the
            // default one; a filesystem may give none), the PLY has it too.
            const auto acl = aclOf(plain);
            if (acl.find("nobody") == std::string::npos) MESSAGE("this filesystem gave the new file no inherited ACL");
            CHECK(aclOf(ply) == acl);
        }
    }
    SUBCASE("its ACL") {
        const auto ply = s.out / "acl.ply";
        REQUIRE(run("VC_NGRIDS_BIN", args(ply), s.out / "first.log") == 0);
        if (!denyNobody(ply)) {
            MESSAGE("no ACL support here");
        } else {
            const auto acl = aclOf(ply);
            REQUIRE(acl.find("nobody") != std::string::npos);
            REQUIRE(run("VC_NGRIDS_BIN", args(ply), s.out / "again.log") == 0);
            CHECK(aclOf(ply) == acl);
        }
    }
    CHECK(!s.leftovers());
    ::umask(umaskBefore);
}

TEST_CASE("vc_ngrids --fit-normals: workers that fit no normal still give the PLY and the zarr")
{
    // A local store (as without range reads) whose xz and yz planes hold one
    // short path each, and a fit needs many samples in two planes: no sample
    // gets a normal, so every worker's part is empty.
    Store s;
    const auto local = s.scratch / "local";
    fs::copy(s.store, local, fs::copy_options::recursive);
    for (const char* plane : {"xz", "yz"}) {
        fs::create_directories(local / plane);
        vc::core::util::GridStore gs(cv::Rect(0, 0, 8000, 3000), 64);
        gs.add({cv::Point(10, 10), cv::Point(20, 12)});
        gs.save((local / plane / gridName(4000)).string());
    }
    const auto ply = s.out / "normals.ply", zarr = s.out / "normals.zarr";
    const std::vector<std::string> args{"-i", local.string(), "--fit-normals", "--vis-normals", ply.string(),
                                        "--output-zarr", zarr.string(), "--step", "16",
                                        "--crop", "3900", "3900", "1000", "3932", "3932", "1032"};
    const int status = run("VC_NGRIDS_BIN", args, s.out / "fit.log");
    if (status != 0) MESSAGE(readFile(s.out / "fit.log"));
    CHECK(status == 0);
    CHECK(readFile(ply).find("element vertex " + std::string(20, '0')) != std::string::npos);
    CHECK(fs::exists(zarr / "fit_rms" / "0"));
    CHECK(!s.leftovers());
    for (const auto& entry : fs::directory_iterator(s.out))  // no worker parts left behind
        CHECK(entry.path().filename().string().find(".part") == std::string::npos);
}

namespace {

// A local store whose three planes all have paths enough around (4000, 4000,
// 1000) for every sample there to be fit a normal.
fs::path fittableStore(const Store& s)
{
    const auto local = s.scratch / "fittable";
    fs::copy(s.store, local, fs::copy_options::recursive);
    for (const char* plane : {"xz", "yz"}) {
        fs::create_directories(local / plane);
        vc::core::util::GridStore gs(cv::Rect(0, 0, 8000, 3000), 64);
        for (int z = 500; z <= 1500; z += 8) {  // sheets crossing the plane, as long paths
            std::vector<cv::Point> path;
            for (int x = 3400; x <= 4600; x += 12) path.emplace_back(x, z + (x / 12) % 3);
            gs.add(path);
        }
        gs.save((local / plane / gridName(4000)).string());
    }
    return local;
}

}  // namespace

TEST_CASE("vc_ngrids --fit-normals: a worker's failed write is reported, the PLY and zarr left as they were")
{
    Store s;
    const auto local = fittableStore(s);
    const auto ply = s.out / "normals.ply", zarr = s.out / "normals.zarr";
    const std::vector<std::string> args{"-i", local.string(), "--fit-normals", "--vis-normals", ply.string(),
                                        "--output-zarr", zarr.string(), "--step", "16",
                                        "--crop", "3992", "3992", "992", "4024", "4024", "1024"};
    // One worker, so that its part file holds every normal and is the first
    // file the size limit stops (with more, each part may fit and the PLY
    // they are merged into fail instead).
    setenv("OMP_NUM_THREADS", "1", 1);
    const int healthy = run("VC_NGRIDS_BIN", args, s.out / "healthy.log");
    if (healthy != 0) MESSAGE(readFile(s.out / "healthy.log"));
    REQUIRE(healthy == 0);
    const auto ply0 = readFile(ply);
    REQUIRE(ply0.find("element vertex " + std::string(20, '0')) == std::string::npos);  // normals were fit
    const auto rms0 = readFile(zarr / "fit_rms" / "0" / "zarr.json") + readFile(zarr / "fit_rms" / "0" / ".zarray");

    // The workers' part files cannot grow past a few lines (as on a full disk).
    CHECK(run("VC_NGRIDS_BIN", args, s.out / "full.log", 256) != 0);
    unsetenv("OMP_NUM_THREADS");
    CHECK(readFile(s.out / "full.log").find("temporary files") != std::string::npos);
    CHECK(readFile(ply) == ply0);
    CHECK(readFile(zarr / "fit_rms" / "0" / "zarr.json") + readFile(zarr / "fit_rms" / "0" / ".zarray") == rms0);
    CHECK(!s.leftovers());
    for (const auto& entry : fs::directory_iterator(s.out))
        CHECK(entry.path().filename().string().find(".part") == std::string::npos);
}
