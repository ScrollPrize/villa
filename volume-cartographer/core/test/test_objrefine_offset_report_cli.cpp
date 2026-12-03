// End-to-end contract for vc_objrefine's opt-in offset report, on a
// synthetic volume with a known answer: a flat tifxyz sheet and a bright slab
// exactly 10 voxels away along the sheet normal, covering only part of the
// sheet. The summary math has its own fixtures in
// test_objrefine_offset_report.cpp; this file covers what only the binary
// does: a report-only run writes the maps on the segment grid and no
// surface, it refuses an output that is or holds a segment, the maps match
// the move refine actually makes, the refined surface is the same with and
// without the report, the default run writes no report, a later save of the
// folder drops an old report but keeps every file vc_objrefine did not
// write, a hand-written report.json is never replaced, a fresh output path
// gets its parent folders, and bad report parameters are refused.
//
// The binary path arrives from CMake as VC_OBJREFINE_BIN.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "vc_test.hpp"

#include <vc_reader/zarr_write.hpp>
#include <nlohmann/json.hpp>
#include "vc/core/util/QuadSurface.hpp"
#include "../../apps/src/vc_objrefine_report_publish.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#ifdef _WIN32
TEST_CASE("cli tests are POSIX-only") {}
#else

#include <sys/wait.h>
#include <unistd.h>

namespace fs = std::filesystem;

namespace {

constexpr int ROWS = 12;
constexpr int COLS = 12;
constexpr float SHEET_Z = 20.f;
constexpr int SLAB_DIST = 10;   // voxels from the sheet to the slab face
constexpr int SLAB_X0 = 40;     // the slab covers x >= SLAB_X0 only
constexpr float BORDER_OFF = 1.f;
constexpr int VOL_Z = 64;
constexpr int VOL_XY = 96;
// The probe is a (2r+1)^2 patch at 1/reader_scale voxel spacing: with the
// defaults (r = 3, reader_scale = 0.5) it spans 12 voxels along each in-plane
// axis, plus one voxel of trilinear support. The patch currently starts at
// the vertex rather than centering on it; this bound holds either way.
constexpr float REACH = 13.f;

// Grid cell (v, u) sits at x = 16 + 4u, y = 16 + 4v, z = SHEET_Z, so every
// probe stays inside the volume. Columns with x + REACH < SLAB_X0 see no
// papyrus; columns with x - REACH >= SLAB_X0 see only slab.
float gridX(int u) { return 16.f + 4.f * u; }

void write_tifxyz(const fs::path& dir)
{
    cv::Mat x(ROWS, COLS, CV_32F), y(ROWS, COLS, CV_32F), z(ROWS, COLS, CV_32F);
    for (int v = 0; v < ROWS; ++v)
        for (int u = 0; u < COLS; ++u) {
            x.at<float>(v, u) = gridX(u);
            y.at<float>(v, u) = 16.f + 4.f * v;
            z.at<float>(v, u) = SHEET_Z;
        }
    fs::create_directories(dir);
    REQUIRE(cv::imwrite((dir / "x.tif").string(), x));
    REQUIRE(cv::imwrite((dir / "y.tif").string(), y));
    REQUIRE(cv::imwrite((dir / "z.tif").string(), z));
    std::ofstream meta(dir / "meta.json");
    meta << "{\"scale\": [1.0, 1.0], \"uuid\": \"objrefine-fixture\"}\n";
    REQUIRE(meta.good());
}

// Slab of 255 on the side the sheet normal points to, starting exactly
// SLAB_DIST voxels away, so an exact probe sample lands on its face.
void write_volume(const fs::path& dir, float normalZ)
{
    const vcr::zarr::CreateOptions levelZero{.shape = {VOL_Z, VOL_XY, VOL_XY}, .chunks = {32, 32, 32}, .compressor = "", .overwrite = true};
    vcr::zarr::Writer::create(dir / "0", levelZero);
    std::vector<uint8_t> data(std::size_t(VOL_Z) * VOL_XY * VOL_XY, 0);
    for (int z = 0; z < VOL_Z; ++z) {
        if (normalZ * (static_cast<float>(z) - SHEET_Z) < SLAB_DIST - 0.5f)
            continue;
        for (int y = 0; y < VOL_XY; ++y)
            for (int x = SLAB_X0; x < VOL_XY; ++x)
                data[(std::size_t(z) * VOL_XY + y) * VOL_XY + x] = 255;
    }
    vcr::zarr::Writer::open(dir / "0").writeRegion({0, 0, 0}, {VOL_Z, VOL_XY, VOL_XY}, data.data());
}

void write_params(const fs::path& path, bool refine, bool report)
{
    std::ofstream p(path);
    p << "{\"refine\": " << (refine ? "true" : "false")
      << ", \"offset_report\": " << (report ? "true" : "false")
      << ", \"border_off\": " << BORDER_OFF
      << ", \"scale_group\": 0, \"cache_mb\": 64}\n";
    REQUIRE(p.good());
}

std::string sh(const std::string& s)
{
    std::string q = "'";
    for (char c : s)
        if (c == '\'') q += "'\\''"; else q += c;
    return q + "'";
}

int run_cli(const std::vector<std::string>& args, const fs::path& cwd = {})
{
    std::string cmd = cwd.empty() ? std::string() : "cd " + sh(cwd.string()) + " && ";
    cmd += sh(VC_OBJREFINE_BIN);
    for (const auto& a : args) cmd += " " + sh(a);
    cmd += " >/dev/null 2>&1";
    int rc = std::system(cmd.c_str());
    REQUIRE(rc != -1);
    return WIFEXITED(rc) ? WEXITSTATUS(rc) : -2;
}

// Sorted names of the entries directly in `dir`.
std::vector<std::string> listing(const fs::path& dir)
{
    std::vector<std::string> names;
    for (const auto& e : fs::directory_iterator(dir))
        names.push_back(e.path().filename().string());
    std::sort(names.begin(), names.end());
    return names;
}

const std::vector<std::string> REPORT_FILES{"offset.tif", "opacity.tif", "report.json"};

// Top-level <name>.tif files: what the tifxyz loader registers as channels.
std::vector<std::string> tif_stems(const fs::path& dir)
{
    std::vector<std::string> stems;
    for (const auto& e : fs::directory_iterator(dir))
        if (e.is_regular_file() && e.path().extension() == ".tif")
            stems.push_back(e.path().stem().string());
    std::sort(stems.begin(), stems.end());
    return stems;
}

std::string slurp(const fs::path& p)
{
    std::ifstream f(p, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(f)), {});
}

cv::Mat read_f32(const fs::path& p)
{
    cv::Mat m = cv::imread(p.string(), cv::IMREAD_UNCHANGED);
    REQUIRE(!m.empty());
    REQUIRE(m.type() == CV_32FC1);
    return m;
}

// Hidden entries beside `dir` that start with ".<name>.": the staging and
// moved-aside folders, which a finished run must not leave behind.
std::vector<std::string> hidden_beside(const fs::path& dir)
{
    const std::string prefix = "." + dir.filename().string() + ".";
    std::vector<std::string> names;
    for (const auto& e : fs::directory_iterator(dir.parent_path())) {
        const std::string name = e.path().filename().string();
        if (name.rfind(prefix, 0) == 0) names.push_back(name);
    }
    return names;
}

struct TempDir {
    fs::path path;
    TempDir()
    {
        path = fs::temp_directory_path()
             / ("vc_objrefine_cli_" + std::to_string(::getpid()));
        fs::create_directories(path);
    }
    ~TempDir() { std::error_code ec; fs::remove_all(path, ec); }
};

}  // namespace

TEST_CASE("offset report: known offset, grid-aligned maps, surface unchanged")
{
    TempDir tmp;
    const fs::path src = tmp.path / "sheet.tifxyz";
    write_tifxyz(src);

    float normalZ = 0.f;
    {
        auto surf = load_quad_from_tifxyz(src.string());
        cv::Vec3f n;
        const float grid[]{float(COLS / 2), float(ROWS / 2)};
        surf->pointSurface()->pointsAt(grid, 1, nullptr, n.val);
        REQUIRE(std::fabs(std::fabs(n[2]) - 1.f) < 1e-5f);
        normalZ = n[2];
    }
    const fs::path vol = tmp.path / "vol.zarr";
    write_volume(vol, normalZ);

    // Report only: measure without moving anything. The output is a plain
    // folder with the report and no surface.
    const fs::path pReport = tmp.path / "report.json";
    write_params(pReport, false, true);
    const fs::path reportDir = tmp.path / "measured";
    REQUIRE(run_cli({vol.string(), src.string(), reportDir.string(),
                     pReport.string()}) == 0);
    CHECK(listing(reportDir) == REPORT_FILES);
    CHECK(hidden_beside(reportDir).empty());

    const cv::Mat off = read_f32(reportDir / "offset.tif");
    const cv::Mat alpha = read_f32(reportDir / "opacity.tif");
    CHECK(off.rows == ROWS);
    CHECK(off.cols == COLS);
    CHECK(alpha.size() == off.size());

    int measured = 0, onSlab = 0, offSlab = 0;
    for (int v = 0; v < ROWS; ++v)
        for (int u = 0; u < COLS; ++u) {
            const float o = off.at<float>(v, u);
            const float a = alpha.at<float>(v, u);
            CHECK(std::isfinite(o) == std::isfinite(a));
            if (!std::isfinite(o)) continue;
            ++measured;
            if (gridX(u) - REACH >= SLAB_X0) {
                ++onSlab;
                CHECK(o == doctest::Approx(SLAB_DIST).epsilon(1e-4));
                CHECK(a == doctest::Approx(1.0).epsilon(1e-4));
            } else if (gridX(u) + REACH < SLAB_X0) {
                // No papyrus in range: the raw offset is 0, the same as a
                // vertex on the papyrus face; only the opacity tells them apart.
                ++offSlab;
                CHECK(a == 0.f);
                CHECK(o == 0.f);
            }
        }
    REQUIRE(onSlab > 0);
    REQUIRE(offSlab > 0);

    nlohmann::json j = nlohmann::json::parse(std::ifstream(reportDir / "report.json"));
    CHECK(j["tool"].get<std::string>() == "vc_objrefine");
    CHECK(j["schema_version"].get<int>() == 1);
    CHECK(j["offset_map"].get<std::string>() == "offset.tif");
    CHECK(j["opacity_map"].get<std::string>() == "opacity.tif");
    CHECK(j["inputs"]["volume"].get<std::string>() == fs::weakly_canonical(vol).string());
    CHECK(j["inputs"]["source_surface"].get<std::string>() == fs::weakly_canonical(src).string());
    CHECK(j["inputs"]["source_uuid"].get<std::string>() == "objrefine-fixture");
    CHECK(!j["parameters"]["refine"].get<bool>());
    nlohmann::json& s = j["summary"];
    CHECK(s["rows"].get<int>() == ROWS);
    CHECK(s["cols"].get<int>() == COLS);
    // Every point is valid, but refine skips the last row and column.
    CHECK(s["valid_vertices"].get<int>() == ROWS * COLS);
    CHECK(measured < ROWS * COLS);
    CHECK(s["measured_vertices"].get<int>() == measured);
    CHECK(s["no_sheet_vertices"].get<int>() >= offSlab);
    CHECK(s["no_sheet_vertices"].get<int>() + s["summarized_vertices"].get<int>()
          == measured);
    // Every vertex that saw the slab saw it at 10 voxels or more.
    CHECK(s["beyond_threshold_vertices"].get<int>()
          == s["summarized_vertices"].get<int>());
    CHECK(s["offset"]["p05"].get<double>()
          == doctest::Approx(SLAB_DIST).epsilon(1e-4));

    // The flag must not change the refined surface, and must agree with it.
    const fs::path pPlain = tmp.path / "plain.json";
    const fs::path pBoth = tmp.path / "both.json";
    write_params(pPlain, true, false);
    write_params(pBoth, true, true);
    const fs::path outPlain = tmp.path / "refined.tifxyz";
    const fs::path outBoth = tmp.path / "refined_report.tifxyz";
    REQUIRE(run_cli({vol.string(), src.string(), outPlain.string(),
                     pPlain.string()}) == 0);
    REQUIRE(run_cli({vol.string(), src.string(), outBoth.string(),
                     pBoth.string()}) == 0);

    CHECK_FALSE(fs::exists(outPlain / "alphacomp_offset"));
    CHECK(tif_stems(outPlain) == std::vector<std::string>{"x", "y", "z"});
    for (const char* c : {"x.tif", "y.tif", "z.tif"})
        CHECK(slurp(outPlain / c) == slurp(outBoth / c));
    // Measuring does not depend on whether the vertices are then moved.
    CHECK(slurp(reportDir / "offset.tif")
          == slurp(outBoth / "alphacomp_offset" / "offset.tif"));
    // With refine the report sits in its own folder, not as surface
    // channels: the loader would register any top-level <name>.tif.
    CHECK(tif_stems(outBoth) == std::vector<std::string>{"x", "y", "z"});
    CHECK(listing(outBoth / "alphacomp_offset") == REPORT_FILES);

    // The refined vertex moved by offset + border_off along the normal.
    const cv::Mat zIn = read_f32(src / "z.tif");
    const cv::Mat zOut = read_f32(outBoth / "z.tif");
    for (int v = 0; v < ROWS; ++v)
        for (int u = 0; u < COLS; ++u) {
            const float o = off.at<float>(v, u);
            const float dz = zOut.at<float>(v, u) - zIn.at<float>(v, u);
            if (std::isfinite(o))
                CHECK(dz == doctest::Approx(normalZ * (o + BORDER_OFF))
                                .epsilon(1e-4));
            else
                CHECK(dz == 0.f);
        }

    // Replacing an existing surface must bind its report to that individual save,
    // including when a second run writes identical measurements.
    std::string previousSave;
    for (int run = 0; run < 2; ++run) {
        REQUIRE(run_cli({vol.string(), src.string(), outBoth.string(), pBoth.string()}) == 0);
        const auto surfaceMeta = nlohmann::json::parse(std::ifstream(outBoth / "meta.json"));
        const auto reportMeta = nlohmann::json::parse(std::ifstream(outBoth / "alphacomp_offset" / "report.json"));
        const auto id = surfaceMeta.value(vc_objrefine::kSaveIdKey, std::string{});
        REQUIRE_FALSE(id.empty());
        CHECK(reportMeta.value(vc_objrefine::kSaveIdKey, std::string{}) == id);
        CHECK(id != previousSave);
        previousSave = id;
    }

    // A save that fails (here: overwrite false onto an existing segment)
    // keeps the old surface, and with it the old report.
    const std::string bothX = slurp(outBoth / "x.tif");
    const std::string bothReport = slurp(outBoth / "alphacomp_offset" / "report.json");
    const fs::path pNoOverwrite = tmp.path / "no_overwrite.json";
    {
        std::ofstream p(pNoOverwrite);
        p << "{\"refine\": true, \"overwrite\": false, \"border_off\": " << BORDER_OFF
          << ", \"scale_group\": 0, \"cache_mb\": 64}\n";
        REQUIRE(p.good());
    }
    CHECK(run_cli({vol.string(), src.string(), outBoth.string(),
                   pNoOverwrite.string()}) == 1);
    CHECK(slurp(outBoth / "x.tif") == bothX);
    CHECK(slurp(outBoth / "alphacomp_offset" / "report.json") == bothReport);
    CHECK(hidden_beside(outBoth / "alphacomp_offset").empty());

    // A later run into the same folder (here without the flag) drops the old
    // report, so it cannot outlive the geometry it measured.
    REQUIRE(run_cli({vol.string(), src.string(), outBoth.string(),
                     pPlain.string()}) == 0);
    CHECK(fs::exists(outBoth / "x.tif"));
    CHECK_FALSE(fs::exists(outBoth / "alphacomp_offset"));
    CHECK(hidden_beside(outBoth / "alphacomp_offset").empty());

    // A report folder whose files cannot be deleted one by one (read-only)
    // still never outlives its geometry: it is moved out of the way whole,
    // with or without a new report. Permissions do not bind root.
    if (::geteuid() != 0) {
        for (const auto& params : {pPlain, pBoth}) {
            REQUIRE(run_cli({vol.string(), src.string(), outBoth.string(),
                             pBoth.string()}) == 0);
            const fs::path rep = outBoth / "alphacomp_offset";
            const std::string oldReport = slurp(rep / "report.json");
            fs::permissions(rep, fs::perms::owner_write | fs::perms::group_write |
                                     fs::perms::others_write,
                            fs::perm_options::remove);
            CHECK(run_cli({vol.string(), src.string(), outBoth.string(),
                           params.string()}) == 0);
            if (params == pPlain) {
                CHECK_FALSE(fs::exists(rep));
            } else {
                CHECK(listing(rep) == REPORT_FILES);
            }
            // The old copy is left whole under a hidden name; tidy it.
            const auto left = hidden_beside(rep);
            CHECK(left.size() == 1);
            for (const auto& name : left) {
                CHECK(slurp(outBoth / name / "report.json") == oldReport);
                fs::permissions(outBoth / name, fs::perms::owner_all, fs::perm_options::add);
                fs::remove_all(outBoth / name);
            }
        }
    }

    // A report-only run never writes into a segment: not the source, not a
    // folder inside it, not another segment. Each is refused untouched.
    const std::vector<std::string> srcFiles = listing(src);
    const std::string srcX = slurp(src / "x.tif");
    CHECK(run_cli({vol.string(), src.string(), src.string(),
                   pReport.string()}) == 1);
    CHECK(run_cli({vol.string(), src.string(), (src / "report").string(),
                   pReport.string()}) == 1);
    CHECK(listing(src) == srcFiles);
    CHECK(slurp(src / "x.tif") == srcX);
    const std::vector<std::string> plainFiles = listing(outPlain);
    CHECK(run_cli({vol.string(), src.string(), outPlain.string(),
                   pReport.string()}) == 1);
    CHECK(listing(outPlain) == plainFiles);
    // Nor into a folder whose entries only look like a report.
    const fs::path fakeReport = tmp.path / "fake_report";
    fs::create_directories(fakeReport / "report.json");
    CHECK(run_cli({vol.string(), src.string(), fakeReport.string(),
                   pReport.string()}) == 1);
    CHECK(fs::is_directory(fakeReport / "report.json"));
    CHECK(hidden_beside(fakeReport).empty());

    // An earlier report is replaced. Relative paths are recorded absolute.
    const std::string firstReport = slurp(reportDir / "report.json");
    REQUIRE(run_cli({"vol.zarr", "sheet.tifxyz", "measured", "report.json"},
                    tmp.path) == 0);
    CHECK(listing(reportDir) == REPORT_FILES);
    CHECK(slurp(reportDir / "report.json") == firstReport);

    // Nor over a hand-written report.json: a folder's files count as an
    // earlier report only when its report.json says vc_objrefine wrote it,
    // so the default overwrite does not replace someone else's file.
    const fs::path handWritten = tmp.path / "hand_written";
    fs::create_directories(handWritten);
    {
        std::ofstream f(handWritten / "report.json");
        f << "{\"notes\": \"mine\"}\n";
        REQUIRE(f.good());
    }
    const std::string handText = slurp(handWritten / "report.json");
    CHECK(run_cli({vol.string(), src.string(), handWritten.string(),
                   pReport.string()}) == 1);
    CHECK(listing(handWritten) == std::vector<std::string>{"report.json"});
    CHECK(slurp(handWritten / "report.json") == handText);
    CHECK(hidden_beside(handWritten).empty());

    // The documented report-only command works on a fresh path whose parent
    // folder does not exist yet.
    const fs::path fresh = tmp.path / "reports" / "my_segment";
    REQUIRE_FALSE(fs::exists(fresh.parent_path()));
    CHECK(run_cli({vol.string(), src.string(), fresh.string(),
                   pReport.string()}) == 0);
    CHECK(listing(fresh) == REPORT_FILES);
    CHECK(hidden_beside(fresh).empty());

    // A refine over a segment keeps files it did not write under
    // alphacomp_offset/, with or without an earlier report there; only the
    // report is retired with the old geometry.
    const fs::path noted = tmp.path / "noted.tifxyz";
    REQUIRE(run_cli({vol.string(), src.string(), noted.string(),
                     pPlain.string()}) == 0);
    const fs::path notedRep = noted / "alphacomp_offset";
    const auto writeNote = [&] {
        fs::create_directories(notedRep);
        std::ofstream f(notedRep / "note.txt");
        f << "analyst's note\n";
        REQUIRE(f.good());
    };
    writeNote();
    CHECK(run_cli({vol.string(), src.string(), noted.string(),
                   pPlain.string()}) == 0);
    CHECK(listing(notedRep) == std::vector<std::string>{"note.txt"});
    REQUIRE(run_cli({vol.string(), src.string(), (tmp.path / "noted_report").string(),
                     pReport.string()}) == 0);
    for (const auto& name : REPORT_FILES)
        fs::copy_file(tmp.path / "noted_report" / name, notedRep / name);
    CHECK(run_cli({vol.string(), src.string(), noted.string(),
                   pPlain.string()}) == 0);
    CHECK(listing(notedRep) == std::vector<std::string>{"note.txt"});
    CHECK(hidden_beside(notedRep).empty());

    // A refine that asks for the report while that folder holds other files
    // is refused before the surface changes, so the new surface never lacks
    // its report.
    std::error_code rmEc;
    fs::remove_all(noted, rmEc);
    REQUIRE(run_cli({vol.string(), src.string(), noted.string(),
                     pPlain.string()}) == 0);
    writeNote();
    const std::string notedZ = slurp(noted / "z.tif");
    const fs::path pShifted = tmp.path / "shifted.json";
    {
        std::ofstream p(pShifted);
        p << "{\"refine\": true, \"offset_report\": true, \"border_off\": " << BORDER_OFF + 1.f
          << ", \"scale_group\": 0, \"cache_mb\": 64}\n";
        REQUIRE(p.good());
    }
    CHECK(run_cli({vol.string(), src.string(), noted.string(),
                   pShifted.string()}) == 1);
    CHECK(slurp(noted / "z.tif") == notedZ);
    CHECK(listing(notedRep) == std::vector<std::string>{"note.txt"});
    CHECK(hidden_beside(notedRep).empty());

    // A refine over an earlier report whose report.json cannot be read
    // stops before the surface changes: the report may be one vc_objrefine
    // wrote, and would no longer match the new geometry.
    if (::geteuid() != 0) {
        fs::remove_all(noted, rmEc);
        REQUIRE(run_cli({vol.string(), src.string(), noted.string(),
                         pPlain.string()}) == 0);
        const std::string plainZ = slurp(noted / "z.tif");
        // In place over an existing segment: the report is published
        // before the save, and both land.
        REQUIRE(run_cli({vol.string(), src.string(), noted.string(),
                         pShifted.string()}) == 0);
        const std::string shiftedZ = slurp(noted / "z.tif");
        CHECK(shiftedZ != plainZ);
        CHECK(listing(notedRep) == REPORT_FILES);
        CHECK(hidden_beside(notedRep).empty());
        const std::string shiftedJson = slurp(notedRep / "report.json");

        fs::permissions(notedRep / "report.json", fs::perms::all, fs::perm_options::remove);
        CHECK(run_cli({vol.string(), src.string(), noted.string(),
                       pPlain.string()}) == 1);
        CHECK(run_cli({vol.string(), src.string(), noted.string(),
                       pShifted.string()}) == 1);
        fs::permissions(notedRep / "report.json", fs::perms::owner_read | fs::perms::owner_write,
                        fs::perm_options::add);
        CHECK(slurp(noted / "z.tif") == shiftedZ);
        CHECK(listing(notedRep) == REPORT_FILES);
        CHECK(slurp(notedRep / "report.json") == shiftedJson);
        CHECK(hidden_beside(notedRep).empty());

        // Readable again, a plain refine retires the report with the old
        // geometry and removes its now empty folder.
        CHECK(run_cli({vol.string(), src.string(), noted.string(),
                       pPlain.string()}) == 0);
        CHECK(slurp(noted / "z.tif") == plainZ);
        CHECK_FALSE(fs::exists(notedRep));
        CHECK(hidden_beside(notedRep).empty());
    }

    // Report parameters out of range are refused before anything is written.
    const fs::path pBad = tmp.path / "bad.json";
    {
        std::ofstream p(pBad);
        p << "{\"refine\": false, \"offset_report\": true,"
             " \"offset_threshold\": -1, \"scale_group\": 0}\n";
        REQUIRE(p.good());
    }
    const fs::path outBad = tmp.path / "bad.tifxyz";
    CHECK(run_cli({vol.string(), src.string(), outBad.string(),
                   pBad.string()}) == 1);
    CHECK_FALSE(fs::exists(outBad));
}


TEST_CASE("offset report: overlapping runs are refused, and a killed run is finished by the next")
{
    TempDir tmp;
    const fs::path src = tmp.path / "sheet.tifxyz";
    write_tifxyz(src);
    float normalZ = 0.f;
    {
        auto surf = load_quad_from_tifxyz(src.string());
        cv::Vec3f n;
        const float grid[]{float(COLS / 2), float(ROWS / 2)};
        surf->pointSurface()->pointsAt(grid, 1, nullptr, n.val);
        normalZ = n[2];
    }
    const fs::path vol = tmp.path / "vol.zarr";
    write_volume(vol, normalZ);
    const fs::path pBoth = tmp.path / "both.json";
    write_params(pBoth, true, true);
    const fs::path seg = tmp.path / "seg.tifxyz";
    REQUIRE(run_cli({vol.string(), src.string(), seg.string(), pBoth.string()}) == 0);
    const fs::path rep = seg / "alphacomp_offset";
    const std::string zBefore = slurp(seg / "z.tif");
    const std::string reportBefore = slurp(rep / "report.json");

    // Another run holds the segment: an in-place refine and a report-only
    // run into its alphacomp_offset folder are both refused untouched.
    {
        std::string why;
        auto held = vc_objrefine::RunLock::acquire(vc_objrefine::lockPathFor(seg), why);
        REQUIRE(held);
        CHECK(run_cli({vol.string(), seg.string(), seg.string(), pBoth.string()}) == 1);
        const fs::path pReport = tmp.path / "report_only.json";
        write_params(pReport, false, true);
        CHECK(run_cli({vol.string(), src.string(), rep.string(), pReport.string()}) == 1);
        CHECK(slurp(seg / "z.tif") == zBefore);
        CHECK(slurp(rep / "report.json") == reportBefore);
    }

    // A run killed after it published its new report and before it saved
    // the surface: the journal beside the segment says so.
    vc_objrefine::RefineJournal journal;
    journal.surface = fs::weakly_canonical(seg);
    journal.reportDir = journal.surface / "alphacomp_offset";
    journal.aside = vc_objrefine::freeSibling(journal.reportDir, "stale");
    journal.saveId = vc_objrefine::newSaveId();
    journal.publishesReport = true;
    vc_objrefine::writeJournal(journal);
    REQUIRE(vc_objrefine::retireReport(journal.reportDir, vc_objrefine::plainRename, &journal.aside));
    journal.retired = true;
    vc_objrefine::writeJournal(journal);
    REQUIRE(vc_objrefine::publishReport(journal.reportDir, true, [&journal](const fs::path& d) {
        for (const auto& name : REPORT_FILES) {
            std::ofstream f(d / name);
            if (name == "report.json") {
                f << nlohmann::json{{"tool", "vc_objrefine"}, {vc_objrefine::kSaveIdKey, journal.saveId}};
            } else {
                f << "killed";
            }
        }
    }).empty());

    // The next run on the segment finishes it first (the interrupted run's
    // report goes, the earlier one comes back), then refines: a plain refine
    // retires that report, and nothing hidden is left beside either folder.
    const fs::path pPlain = tmp.path / "plain.json";
    write_params(pPlain, true, false);
    REQUIRE(run_cli({vol.string(), seg.string(), seg.string(), pPlain.string()}) == 0);
    CHECK_FALSE(fs::exists(vc_objrefine::journalPathFor(journal.surface)));
    CHECK_FALSE(fs::exists(journal.aside));
    CHECK(hidden_beside(seg).empty());
    CHECK(hidden_beside(rep).empty());
    CHECK_FALSE(fs::exists(rep / "report.json"));
}

TEST_CASE("offset report: outputs that do not exist yet, or are empty, are locked and written as new")
{
    TempDir tmp;
    const fs::path src = tmp.path / "sheet.tifxyz";
    write_tifxyz(src);
    const fs::path vol = tmp.path / "vol.zarr";
    write_volume(vol, 1.f);
    const fs::path pPlain = tmp.path / "plain.json";
    write_params(pPlain, true, false);
    const fs::path pBoth = tmp.path / "both.json";
    write_params(pBoth, true, true);

    // A plain refine into an empty folder made for it, as main allows.
    const fs::path empty = tmp.path / "empty.tifxyz";
    fs::create_directories(empty);
    CHECK(run_cli({vol.string(), src.string(), empty.string(), pPlain.string()}) == 0);
    CHECK(fs::exists(empty / "x.tif"));
    CHECK(fs::exists(empty / "meta.json"));
    CHECK(hidden_beside(empty).empty());
    {
        std::ifstream in(empty / "meta.json");
        const auto meta = nlohmann::json::parse(in);
        CHECK_FALSE(meta.contains(vc_objrefine::kSaveIdKey));
    }

    // With the report, into an empty folder too.
    const fs::path emptyReport = tmp.path / "empty_report.tifxyz";
    fs::create_directories(emptyReport);
    CHECK(run_cli({vol.string(), src.string(), emptyReport.string(), pBoth.string()}) == 0);
    CHECK(fs::exists(emptyReport / "alphacomp_offset" / "report.json"));

    // An output whose parent does not exist: the parent is made, and the
    // output is locked from the start, so a second run to it is refused.
    const fs::path deep = tmp.path / "missing" / "parent" / "out.tifxyz";
    CHECK(run_cli({vol.string(), src.string(), deep.string(), pBoth.string()}) == 0);
    CHECK(fs::exists(deep / "alphacomp_offset" / "report.json"));
    const fs::path fresh = tmp.path / "missing2" / "out.tifxyz";
    fs::create_directories(fresh.parent_path());
    {
        std::string why;
        auto held = vc_objrefine::RunLock::acquire(vc_objrefine::lockPathFor(fresh), why);
        REQUIRE(held);
        CHECK(run_cli({vol.string(), src.string(), fresh.string(), pBoth.string()}) == 1);
        CHECK_FALSE(fs::exists(fresh));
    }

    // Bare output names, new, in the current folder: a plain refine and a
    // report-only run both work and are locked there.
    const fs::path work = tmp.path / "work";
    fs::create_directories(work);
    const fs::path pReport = tmp.path / "report_only.json";
    write_params(pReport, false, true);
    CHECK(run_cli({vol.string(), src.string(), "out.tifxyz", pPlain.string()}, work) == 0);
    CHECK(fs::exists(work / "out.tifxyz" / "x.tif"));
    CHECK(run_cli({vol.string(), src.string(), "w035_offset_report", pReport.string()}, work) == 0);
    CHECK(fs::exists(work / "w035_offset_report" / "report.json"));
    {
        std::string why;
        auto held = vc_objrefine::RunLock::acquire(vc_objrefine::lockPathFor(work / "bare.tifxyz"), why);
        REQUIRE(held);
        CHECK(run_cli({vol.string(), src.string(), "bare.tifxyz", pPlain.string()}, work) == 1);
        CHECK_FALSE(fs::exists(work / "bare.tifxyz"));
    }
    CHECK(hidden_beside(work / "out.tifxyz").empty());

    // Report-only from inside the source, the source given as ".": a fresh
    // destination inside it is refused before any write, however it is
    // spelled.
    const fs::path inner = tmp.path / "inner.tifxyz";
    write_tifxyz(inner);
    const auto innerListing = listing(inner);
    for (const std::string name : {"inside_bare", "./inside_prefixed", "sub/../inside_dotdot", "inside_slash/"}) {
        CHECK(run_cli({vol.string(), ".", name, pReport.string()}, inner) == 1);
    }
    CHECK(listing(inner) == innerListing);
    // A standalone report only needs a writable workspace. Its name alone
    // does not make the workspace a segment that needs a lock beside it.
    const fs::path parent = tmp.path / "read_only";
    const fs::path workspace = parent / "volume.zarr";
    write_volume(workspace, 1.f);
    std::ofstream(workspace / "meta.json") << nlohmann::json{
        {"type", "vol"}, {"format", "zarr"}, {"uuid", "synthetic-volume"},
        {"width", VOL_XY}, {"height", VOL_XY}, {"slices", VOL_Z}, {"voxelsize", 1.0}};
    const auto originalPerms = fs::status(parent).permissions();
    fs::permissions(parent, fs::perms::owner_write | fs::perms::group_write | fs::perms::others_write,
                    fs::perm_options::remove);
    for (const auto& name : {"alphacomp_offset", "./alphacomp_offset"}) {
        CHECK(run_cli({vol.string(), src.string(), name, pReport.string()}, workspace) == 0);
        CHECK(fs::exists(workspace / "alphacomp_offset" / "report.json"));
    }
    fs::permissions(parent, originalPerms);

    // A workspace can become a segment while its first report is written.
    // The two runs serialize in either order, before any coordinates exist.
    const fs::path prospective = tmp.path / "new_segment";
    const fs::path nestedReport = prospective / "alphacomp_offset";
    fs::create_directory(prospective);
    {
        std::string why;
        auto held = vc_objrefine::RunLock::acquire(vc_objrefine::lockPathFor(nestedReport), why);
        REQUIRE(held);
        CHECK(run_cli({vol.string(), src.string(), prospective.string(), pPlain.string()}) == 1);
        CHECK_FALSE(fs::exists(prospective / "meta.json"));
    }
    {
        std::string why;
        auto held = vc_objrefine::RunLock::acquire(vc_objrefine::lockPathFor(prospective), why);
        REQUIRE(held);
        CHECK(run_cli({vol.string(), src.string(), nestedReport.string(), pReport.string()}) == 1);
        CHECK_FALSE(fs::exists(nestedReport));
    }
    const fs::path missingSegment = tmp.path / "missing_segment";
    {
        std::string why;
        auto held = vc_objrefine::RunLock::acquire(vc_objrefine::lockPathFor(missingSegment), why);
        REQUIRE(held);
        CHECK(run_cli({vol.string(), src.string(), (missingSegment / "alphacomp_offset").string(),
                       pReport.string()}) == 1);
        CHECK_FALSE(fs::exists(missingSegment));
    }
    // An interrupted segment write still needs recovery even when all its
    // coordinate files are absent. An unreadable journal must block the report.
    const fs::path pending = vc_objrefine::journalPathFor(prospective);
    std::ofstream(pending) << "incomplete journal";
    CHECK(run_cli({vol.string(), src.string(), nestedReport.string(), pReport.string()}) == 1);
    CHECK(fs::exists(pending));
    CHECK_FALSE(fs::exists(nestedReport));

    const fs::path external = workspace / "alphacomp_offset";
    const std::string externalMarker = R"({"tool":"vc_objrefine","tag":"separate report"})";
    std::ofstream(external / "report.json") << externalMarker;
    const fs::path linkedReport = work / "out.tifxyz" / "alphacomp_offset";
    fs::create_directory_symlink(external, linkedReport);
    CHECK(run_cli({vol.string(), src.string(), linkedReport.string() + "/", pReport.string()}) == 1);
    CHECK(fs::is_symlink(linkedReport));
    CHECK(slurp(external / "report.json") == externalMarker);

    const fs::path alternate = linkedReport.parent_path() / "AlphaComp_Offset";
    if (fs::exists(linkedReport.parent_path() / "META.JSON")) {
        REQUIRE(fs::equivalent(alternate, linkedReport));
        CHECK(run_cli({vol.string(), src.string(), alternate.string() + "/./", pReport.string()}) == 1);
        CHECK(fs::read_symlink(alternate) == external);
    } else {
        // This spelling names an independent standalone output link on this volume.
        const fs::path standaloneTarget = tmp.path / "standalone_target";
        fs::create_directory(standaloneTarget);
        fs::create_directory_symlink(standaloneTarget, alternate);
        CHECK(run_cli({vol.string(), src.string(), alternate.string() + "/./", pReport.string()}) == 0);
        CHECK(fs::read_symlink(alternate) == standaloneTarget);
        CHECK(fs::exists(standaloneTarget / "report.json"));
    }
    CHECK(fs::read_symlink(linkedReport) == external);
    CHECK(slurp(external / "report.json") == externalMarker);

    // A trailing slash names the same output.
    CHECK(run_cli({vol.string(), src.string(), "slash.tifxyz/", pPlain.string()}, work) == 0);
    CHECK(fs::exists(work / "slash.tifxyz" / "x.tif"));
    CHECK(run_cli({vol.string(), src.string(), "slash.tifxyz/", pPlain.string()}, work) == 0);
    CHECK(hidden_beside(work / "slash.tifxyz").empty());

    // A plain refine over an existing surface with no report writes what main
    // writes: no save id, no journal.
    CHECK(run_cli({vol.string(), src.string(), empty.string(), pPlain.string()}) == 0);
    {
        std::ifstream in(empty / "meta.json");
        const auto meta = nlohmann::json::parse(in);
        CHECK_FALSE(meta.contains(vc_objrefine::kSaveIdKey));
    }
    CHECK(hidden_beside(empty).empty());

    // Replacing an existing surface writes this run's save id to meta.json,
    // and the journal is gone once the run ends.
    CHECK(run_cli({vol.string(), src.string(), deep.string(), pBoth.string()}) == 0);
    {
        std::ifstream in(deep / "meta.json");
        const auto meta = nlohmann::json::parse(in);
        CHECK(meta.contains(vc_objrefine::kSaveIdKey));
    }
    CHECK_FALSE(fs::exists(vc_objrefine::journalPathFor(fs::weakly_canonical(deep))));
    CHECK(hidden_beside(deep).empty());
}

#endif
