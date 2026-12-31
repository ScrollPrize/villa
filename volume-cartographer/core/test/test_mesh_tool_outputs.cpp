// The mesh tools' outputs on small fixed inputs: the OBJ vc_tifxyz2obj writes
// (bytes), the grids vc_obj2tifxyz and vc_obj2tifxyz_legacy rasterize from
// an OBJ, and the cell size vc_obj2tifxyz_legacy keeps on a plane with a few
// stretched triangles. The expected values were recorded from the tools before their mesh
// code moved into vc::meshing; each tool's binary comes from VC_<TOOL>_BIN.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "vc/core/util/QuadSurface.hpp"
#include "vc/core/util/SurfaceMeshing.hpp"
#include <vc_object_store/Uuid.hpp>

#include <opencv2/core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {
std::string readFile(const fs::path& path)
{
    std::stringstream text;
    text << std::ifstream(path, std::ios::binary).rdbuf();
    return text.str();
}

void run(const std::string& command, const fs::path& log)
{
    const int status = std::system((command + " > \"" + log.string() + "\" 2>&1").c_str());
    if (status != 0) MESSAGE(command << "\n" << readFile(log));
    REQUIRE(status == 0);
}

std::string tool(const char* variable)
{
    const char* path = std::getenv(variable);
    REQUIRE(path);
    return std::string("\"") + path + "\"";
}

std::string quoted(const fs::path& path) { return "\"" + path.string() + "\""; }

struct Dir {
    fs::path path = fs::temp_directory_path() / ("vc-mesh-tool-outputs-" + vc::objects::util::newUuid());
    Dir() { fs::create_directories(path); }
    ~Dir() { std::error_code ignored; if (!std::getenv("VC_KEEP_FIXTURE")) fs::remove_all(path, ignored); }
};

// A grid's shape, valid points and position-weighted coordinate sums: a change
// of coverage changes the count, a change of any point changes the sums.
struct GridStats {
    int rows = 0, cols = 0, valid = 0;
    double sum[3] = {0, 0, 0};
    double weighted[3] = {0, 0, 0};
};

template <typename Vec>
GridStats stats(const cv::Mat_<Vec>& grid, bool (*valid)(const Vec&))
{
    GridStats s;
    s.rows = grid.rows;
    s.cols = grid.cols;
    for (int r = 0; r < grid.rows; ++r)
        for (int c = 0; c < grid.cols; ++c) {
            const Vec& p = grid(r, c);
            if (!valid(p)) continue;
            ++s.valid;
            const double w = 1.0 + 0.01 * r + 0.001 * c;
            for (int k = 0; k < Vec::channels; ++k) {
                s.sum[k] += p[k];
                s.weighted[k] += w * p[k];
            }
        }
    return s;
}

bool validPoint(const cv::Vec3f& p) { return p[0] != -1.f; }

void checkStats(const GridStats& s, const GridStats& expected, int channels)
{
    MESSAGE("rows " << s.rows << " cols " << s.cols << " valid " << s.valid);
    for (int k = 0; k < channels; ++k) {
        char line[128];
        std::snprintf(line, sizeof line, "sum[%d] %.17g weighted[%d] %.17g", k, s.sum[k], k, s.weighted[k]);
        MESSAGE(line);
    }
    CHECK(s.rows == expected.rows);
    CHECK(s.cols == expected.cols);
    CHECK(s.valid == expected.valid);
    for (int k = 0; k < channels; ++k) {
        CHECK(s.sum[k] == doctest::Approx(expected.sum[k]).epsilon(1e-6));
        CHECK(s.weighted[k] == doctest::Approx(expected.weighted[k]).epsilon(1e-6));
    }
}

// A curved 12 x 16 surface with one invalid corner, the fixture the store-mode
// tool tests use.
QuadSurface curvedSurface()
{
    cv::Mat_<cv::Vec3f> points(12, 16);
    for (int r = 0; r < points.rows; ++r)
        for (int c = 0; c < points.cols; ++c)
            points(r, c) = {100.f + 4.f * c, 120.f + 4.f * r, 80.f + 0.05f * float((c - 8) * (c - 8))};
    points(0, 0) = {-1.f, -1.f, -1.f};
    return QuadSurface(points, {0.25f, 0.25f});
}

// Both strips have complete full-resolution quads, but a stride-four cell
// spanning invalid column 3 has valid sampled corners on different strips.
QuadSurface separatedStrips()
{
    cv::Mat_<cv::Vec3f> points(9, 9);
    for (int r = 0; r < points.rows; ++r)
        for (int c = 0; c < points.cols; ++c)
            points(r, c) = c == 3 ? cv::Vec3f(-1.f, -1.f, -1.f)
                                   : cv::Vec3f(2.f + c, 2.f + r, 30.f);
    return QuadSurface(points, {0.25f, 0.25f});
}

// Four tiny full-resolution islands have one valid corner apiece in the
// stride-four grid; neither coarse triangle has source-component support.
QuadSurface separateCorners()
{
    cv::Mat_<cv::Vec3f> points(5, 5, cv::Vec3f(-1.f, -1.f, -1.f));
    for (int r0 : {0, 3})
        for (int c0 : {0, 3})
            for (int r = r0; r < r0 + 2; ++r)
                for (int c = c0; c < c0 + 2; ++c)
                    points(r, c) = {2.f + c, 2.f + r, 30.f};
    return QuadSurface(points, {0.25f, 0.25f});
}

struct ObjCounts { int vertices = 0, uvs = 0, normals = 0, faces = 0; };

ObjCounts checkObjRecords(const std::string& obj, bool rightStripOnly)
{
    ObjCounts counts;
    std::vector<int> used;
    std::istringstream lines(obj);
    for (std::string line; std::getline(lines, line);) {
        if (line.rfind("v ", 0) == 0) {
            ++counts.vertices;
            if (rightStripOnly) {
                float x = 0.f;
                REQUIRE(std::sscanf(line.c_str(), "v %f", &x) == 1);
                CHECK(x >= 6.f);
            }
        } else if (line.rfind("vt ", 0) == 0) {
            ++counts.uvs;
            if (rightStripOnly) {
                float u = 0.f;
                REQUIRE(std::sscanf(line.c_str(), "vt %f", &u) == 1);
                CHECK((u == 16.f || u == 32.f)); // stride / 0.25, from PR #2516
            }
        } else if (line.rfind("vn ", 0) == 0) {
            ++counts.normals;
        } else if (line.rfind("f ", 0) == 0) {
            ++counts.faces;
            int v[3], vt[3], vn[3];
            REQUIRE(std::sscanf(line.c_str(), "f %d/%d/%d %d/%d/%d %d/%d/%d",
                                &v[0], &vt[0], &vn[0], &v[1], &vt[1], &vn[1],
                                &v[2], &vt[2], &vn[2]) == 9);
            for (int i = 0; i < 3; ++i) {
                CHECK(v[i] == vt[i]);
                CHECK(v[i] == vn[i]);
                CHECK(v[i] > 0 && v[i] <= counts.vertices);
                used.push_back(v[i]);
            }
        }
    }
    CHECK(counts.vertices == counts.uvs);
    CHECK(counts.vertices == counts.normals);
    std::sort(used.begin(), used.end());
    used.erase(std::unique(used.begin(), used.end()), used.end());
    CHECK(used.size() == static_cast<std::size_t>(counts.vertices));
    return counts;
}

// A 6 x 7 vertex sheet with jittered UVs (no UV on a grid line) and two
// quads left out, as v/vt/vn faces.
void writeJitteredObj(const fs::path& path)
{
    std::ofstream obj(path);
    obj << "# jittered sheet\n";
    const int rows = 6, cols = 7;
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) {
            const double j = 0.37 * std::sin(1.3 * r + 2.1 * c);
            obj << "v " << 50 + 5 * c + j << " " << 60 + 5 * r - j << " " << 40 + 0.2 * (c - 3) * (c - 3) + 0.1 * r << "\n";
            obj << "vt " << 5.13 * c + 0.41 * j << " " << 4.87 * r + 0.29 * std::cos(0.7 * r * c) << "\n";
            obj << "vn 0 0 1\n";
        }
    auto id = [&](int r, int c) { return std::to_string(r * cols + c + 1); };
    auto corner = [&](int r, int c) { return id(r, c) + "/" + id(r, c) + "/" + id(r, c); };
    for (int r = 0; r + 1 < rows; ++r)
        for (int c = 0; c + 1 < cols; ++c) {
            if ((r == 2 && c == 3) || (r == 4 && c == 0)) continue;
            obj << "f " << corner(r + 1, c) << " " << corner(r, c) << " " << corner(r, c + 1) << "\n";
            obj << "f " << corner(r + 1, c) << " " << corner(r, c + 1) << " " << corner(r + 1, c + 1) << "\n";
        }
}
// A 45 x 45 curved cylinder patch at ~2-voxel spacing with two disjoint
// interior holes: an eligible 3x3 hole centered at (24, 32) (a stride-4 sample
// vertex) and a singleton hole at (22, 10) beside a collapsed quad that the
// Koiter safety guard leaves open strictly inside stride-4 coarse quad (5, 2).
cv::Vec3f cylinderPoint(int r, int c)
{
    constexpr float kRadius = 30.f;
    const float theta = 2.f * float(c - 22) / kRadius;
    return {100.f + kRadius * std::sin(theta),
            100.f + 2.f * r,
            100.f + kRadius * (1.f - std::cos(theta))};
}

QuadSurface curvedKoiterMixedHoles()
{
    cv::Mat_<cv::Vec3f> points(45, 45);
    for (int r = 0; r < points.rows; ++r)
        for (int c = 0; c < points.cols; ++c)
            points(r, c) = cylinderPoint(r, c);
    for (int r = 23; r <= 25; ++r)
        for (int c = 31; c <= 33; ++c)
            points(r, c) = {-1.f, -1.f, -1.f};
    points(22, 9) = points(21, 10);
    points(22, 10) = {-1.f, -1.f, -1.f};
    return QuadSurface(points, {0.5f, 0.5f});
}
}

TEST_CASE("vc_tifxyz2obj --inpaint-koiter fills eligible holes and leaves skipped holes open")
{
    Dir dir;
    curvedKoiterMixedHoles().save(dir.path / "mixed", true);
    const auto log = dir.path / "native.log";
    run(tool("VC_TIFXYZ2OBJ_BIN") + " " + quoted(dir.path / "mixed") + " " +
            quoted(dir.path / "native.obj") + " --inpaint-koiter",
        log);
    const std::string obj = readFile(dir.path / "native.obj");
    const auto counts = checkObjRecords(obj, false);
    CHECK(counts.faces == 2 * (44 * 44 - 4));

    bool found_center = false;
    cv::Vec3f last_v(0.f, 0.f, 0.f);
    std::istringstream lines(obj);
    for (std::string line; std::getline(lines, line);) {
        if (line.rfind("v ", 0) == 0) {
            REQUIRE(std::sscanf(line.c_str(), "v %f %f %f", &last_v[0], &last_v[1], &last_v[2]) == 3);
        } else if (line.rfind("vt ", 0) == 0) {
            float u = 0.f, v = 0.f;
            REQUIRE(std::sscanf(line.c_str(), "vt %f %f", &u, &v) == 2);
            if (std::abs(u - 64.f) < 1e-4f && std::abs(v - 48.f) < 1e-4f) {
                found_center = true;
                CHECK(cv::norm(last_v - cylinderPoint(24, 32)) < 0.05f);
            }
        }
    }
    CHECK(found_center);

    const std::string stderr_log = readFile(log);
    CHECK(stderr_log.find("inpainted 9 invalid surface cell(s) at native resolution via Koiter (K=0)") != std::string::npos);
    CHECK(stderr_log.find("Koiter inpainting left 1 interior hole(s) (1 cell(s)) open") != std::string::npos);
}

TEST_CASE("vc_tifxyz2obj --inpaint-koiter with --keep runs at native resolution and does not bridge skipped holes")
{
    Dir dir;
    curvedKoiterMixedHoles().save(dir.path / "mixed", true);
    const auto log = dir.path / "coarse.log";
    run(tool("VC_TIFXYZ2OBJ_BIN") + " " + quoted(dir.path / "mixed") + " " +
            quoted(dir.path / "coarse.obj") + " --inpaint-koiter --keep=6.25",
        log);
    const auto counts = checkObjRecords(readFile(dir.path / "coarse.obj"), false);
    CHECK(counts.faces == 2 * (11 * 11 - 1));

    const std::string stderr_log = readFile(log);
    CHECK(stderr_log.find("inpainted 9 invalid surface cell(s) at native resolution via Koiter (K=0)") != std::string::npos);
    CHECK(stderr_log.find("Koiter inpainting left 1 interior hole(s) (1 cell(s)) open") != std::string::npos);
    CHECK(stderr_log.find("skipped 2 coarse face(s) without full-resolution support") != std::string::npos);
}

TEST_CASE("vc_tifxyz2obj rejects combining --inpaint and --inpaint-koiter")
{
    Dir dir;
    curvedKoiterMixedHoles().save(dir.path / "mixed", true);
    const char* combos[] = {"--inpaint --inpaint-koiter", "--inpaint-koiter --inpaint"};
    for (size_t i = 0; i < std::size(combos); ++i) {
        const auto output = dir.path / ("conflict_" + std::to_string(i) + ".obj");
        const auto log = dir.path / ("conflict_" + std::to_string(i) + ".log");
        const auto command = tool("VC_TIFXYZ2OBJ_BIN") + " " + quoted(dir.path / "mixed") + " " +
                             quoted(output) + " " + combos[i] + " > " + quoted(log) + " 2>&1";
        CHECK(std::system(command.c_str()) != 0);
        CHECK(!fs::exists(output));
        CHECK(readFile(log).find("--inpaint and --inpaint-koiter cannot be combined") != std::string::npos);
    }

    const auto disabled = dir.path / "disabled.obj";
    run(tool("VC_TIFXYZ2OBJ_BIN") + " " + quoted(dir.path / "mixed") + " " +
            quoted(disabled) + " --inpaint-koiter --no-inpaint",
        dir.path / "disabled.log");
    const auto counts = checkObjRecords(readFile(disabled), false);
    CHECK(counts.faces == 2 * (44 * 44 - 4 - 16));
}

TEST_CASE("vc_tifxyz2obj --inpaint-koiter preserves growth_exclusions in native and --keep exports")
{
    Dir dir;
    cv::Mat_<cv::Vec3f> points(45, 45);
    cv::Mat1b mask(45, 45, uchar(255));
    cv::Mat1b exclusions(45, 45, uchar(0));
    for (int r = 0; r < points.rows; ++r)
        for (int c = 0; c < points.cols; ++c)
            points(r, c) = cylinderPoint(r, c);
    for (int r = 23; r <= 25; ++r)
        for (int c = 31; c <= 33; ++c)
            points(r, c) = {-1.f, -1.f, -1.f};
    // Absent-XYZ deliberate exclusion inside stride-4 coarse quad (2, 2).
    points(10, 10) = {-1.f, -1.f, -1.f};
    mask(10, 10) = 0;
    exclusions(10, 10) = 255;
    // Masked stored-XYZ deliberate exclusion inside stride-4 coarse quad (8, 2).
    mask(34, 10) = 0;
    exclusions(34, 10) = 255;

    QuadSurface surf(points, {0.5f, 0.5f});
    surf.setChannel("mask", mask);
    surf.setChannel("growth_exclusions", exclusions);
    surf.save(dir.path / "excluded", true);

    const auto native_log = dir.path / "native.log";
    run(tool("VC_TIFXYZ2OBJ_BIN") + " " + quoted(dir.path / "excluded") + " " +
            quoted(dir.path / "native.obj") + " --inpaint-koiter",
        native_log);
    const auto native_counts = checkObjRecords(readFile(dir.path / "native.obj"), false);
    CHECK(native_counts.faces == 2 * (44 * 44 - 8));
    const std::string native_err = readFile(native_log);
    CHECK(native_err.find("inpainted 9 invalid surface cell(s) at native resolution via Koiter (K=0)") != std::string::npos);
    CHECK(native_err.find("preserved 2 deliberately excluded surface cell(s) (growth_exclusions/mask)") != std::string::npos);
    CHECK(native_err.find("Koiter inpainting left") == std::string::npos);

    const auto coarse_log = dir.path / "coarse.log";
    run(tool("VC_TIFXYZ2OBJ_BIN") + " " + quoted(dir.path / "excluded") + " " +
            quoted(dir.path / "coarse.obj") + " --inpaint-koiter --keep=6.25",
        coarse_log);
    const auto coarse_counts = checkObjRecords(readFile(dir.path / "coarse.obj"), false);
    CHECK(coarse_counts.faces == 2 * (11 * 11 - 2));
    const std::string coarse_err = readFile(coarse_log);
    CHECK(coarse_err.find("inpainted 9 invalid surface cell(s) at native resolution via Koiter (K=0)") != std::string::npos);
    CHECK(coarse_err.find("preserved 2 deliberately excluded surface cell(s) (growth_exclusions/mask)") != std::string::npos);
    CHECK(coarse_err.find("skipped 4 coarse face(s) without full-resolution support") != std::string::npos);
    CHECK(coarse_err.find("Koiter inpainting left") == std::string::npos);
}

TEST_CASE("vc_tifxyz2obj writes a grid's vertices, UVs, normals and faces")
{
    Dir dir;
    // A 3 x 4 plane on a 2 voxel lattice, its last corner invalid: every value is exact.
    cv::Mat_<cv::Vec3f> points(3, 4);
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 4; ++c) points(r, c) = {10.f + 2.f * c, 20.f + 2.f * r, 30.f};
    points(2, 3) = {-1.f, -1.f, -1.f};
    QuadSurface(points, {0.5f, 0.5f}).save(dir.path / "plane", true);
    run(tool("VC_TIFXYZ2OBJ_BIN") + " " + quoted(dir.path / "plane") + " " + quoted(dir.path / "plane.obj"), dir.path / "obj.log");
    const std::string expected =
        "v 10.000000 20.000000 30.000000\nvt 0.000000 0.000000\nvn 0.000000 0.000000 1.000000\n"
        "v 12.000000 20.000000 30.000000\nvt 2.000000 0.000000\nvn 0.000000 0.000000 1.000000\n"
        "v 10.000000 22.000000 30.000000\nvt 0.000000 2.000000\nvn 0.000000 0.000000 1.000000\n"
        "v 12.000000 22.000000 30.000000\nvt 2.000000 2.000000\nvn 0.000000 0.000000 1.000000\n"
        "f 3/3/3 1/1/1 2/2/2\nf 3/3/3 2/2/2 4/4/4\n"
        "v 14.000000 20.000000 30.000000\nvt 4.000000 0.000000\nvn 0.000000 0.000000 1.000000\n"
        "v 14.000000 22.000000 30.000000\nvt 4.000000 2.000000\nvn 0.000000 0.000000 1.000000\n"
        "f 4/4/4 2/2/2 5/5/5\nf 4/4/4 5/5/5 6/6/6\n"
        "v 16.000000 20.000000 30.000000\nvt 6.000000 0.000000\nvn 0.000000 0.000000 1.000000\n"
        "v 16.000000 22.000000 30.000000\nvt 6.000000 2.000000\nvn 0.000000 0.000000 1.000000\n"
        "f 6/6/6 5/5/5 7/7/7\nf 6/6/6 7/7/7 8/8/8\n"
        "v 10.000000 24.000000 30.000000\nvt 0.000000 4.000000\nvn 0.000000 0.000000 1.000000\n"
        "v 12.000000 24.000000 30.000000\nvt 2.000000 4.000000\nvn 0.000000 0.000000 1.000000\n"
        "f 9/9/9 3/3/3 4/4/4\nf 9/9/9 4/4/4 10/10/10\n"
        "v 14.000000 24.000000 30.000000\nvt 4.000000 4.000000\nvn 0.000000 0.000000 1.000000\n"
        "f 10/10/10 4/4/4 6/6/6\nf 10/10/10 6/6/6 11/11/11\n";
    CHECK(readFile(dir.path / "plane.obj") == expected);
}

TEST_CASE("vc_tifxyz2obj --keep writes the decimated grid")
{
    Dir dir;
    curvedSurface().save(dir.path / "curved", true);
    run(tool("VC_TIFXYZ2OBJ_BIN") + " " + quoted(dir.path / "curved") + " " + quoted(dir.path / "keep.obj") + " --keep=25",
        dir.path / "obj.log");
    const std::string obj = readFile(dir.path / "keep.obj");
    // 6 x 8 decimated grid, its first quad touching the invalid corner. The UVs
    // are positions in the source grid, as in an export without --keep: one
    // UV unit per voxel on this 4 voxel lattice, whatever the stride.
    int v = 0, f = 0;
    std::istringstream lines(obj);
    for (std::string line; std::getline(lines, line);) {
        v += line.rfind("v ", 0) == 0;
        f += line.rfind("f ", 0) == 0;
    }
    CHECK(v == 47);
    CHECK(f == 2 * (5 * 7 - 1));
    CHECK(obj.substr(0, obj.find("\nf ")) ==
          "v 108.000000 120.000000 81.800003\nvt 8.000000 0.000000\nvn 0.124035 0.000000 0.992278\n"
          "v 116.000000 120.000000 80.800003\nvt 16.000000 0.000000\nvn 0.107703 0.000000 0.994183\n"
          "v 108.000000 128.000000 81.800003\nvt 8.000000 8.000000\nvn 0.143499 0.000000 0.989651\n"
          "v 116.000000 128.000000 80.800003\nvt 16.000000 8.000000\nvn 0.099504 0.000000 0.995037");
}

TEST_CASE("vc_tifxyz2obj omits coarse faces between separate source pieces")
{
    Dir dir;
    separatedStrips().save(dir.path / "strips", true);
    const auto command = tool("VC_TIFXYZ2OBJ_BIN") + " " + quoted(dir.path / "strips") + " ";
    run(command + quoted(dir.path / "coarse.obj") + " --keep=6.25", dir.path / "coarse.log");
    const auto coarse = checkObjRecords(readFile(dir.path / "coarse.obj"), true);
    CHECK(coarse.faces == 4);
    CHECK(coarse.vertices == 6);

    // A full-resolution export has two separate strips and needs no filtering.
    run(command + quoted(dir.path / "full.obj"), dir.path / "full.log");
    const auto full = checkObjRecords(readFile(dir.path / "full.obj"), false);
    CHECK(full.faces == 96);

    // The normalized UV option remains available on the filtered mesh.
    run(command + quoted(dir.path / "normalized.obj") + " --keep=6.25 --normalize-uv",
        dir.path / "normalized.log");
    std::istringstream lines(readFile(dir.path / "normalized.obj"));
    for (std::string line; std::getline(lines, line);)
        if (line.rfind("vt ", 0) == 0) {
            float u = 0.f;
            REQUIRE(std::sscanf(line.c_str(), "vt %f", &u) == 1);
            CHECK((u == 0.5f || u == 1.f));
        }
}

TEST_CASE("vc_tifxyz2obj does not publish an OBJ with no supported coarse face")
{
    Dir dir;
    separateCorners().save(dir.path / "corners", true);
    const auto output = dir.path / "no-faces.obj";
    const auto command = tool("VC_TIFXYZ2OBJ_BIN") + " " + quoted(dir.path / "corners") + " " +
                         quoted(output) + " --keep=6.25 > " + quoted(dir.path / "no-faces.log") + " 2>&1";
    CHECK(std::system(command.c_str()) != 0);
    CHECK(!fs::exists(output));
    CHECK(readFile(dir.path / "no-faces.log").find("every coarse face crossed a gap") != std::string::npos);
}

TEST_CASE("vc_tifxyz2obj writes a multi-megabyte OBJ as a stream formats it")
{
    // A 170 x 170 plane with a hole: about 5 MB of OBJ, so the exporter writes
    // several 1 MiB blocks and a partial last one.
    Dir dir;
    cv::Mat_<cv::Vec3f> points(170, 170);
    for (int r = 0; r < points.rows; ++r)
        for (int c = 0; c < points.cols; ++c)
            points(r, c) = {10.f + 2.f * c + 0.125f * r + float(r % 7) / 3e4f,
                            20.f + 2.f * r + 0.0625f * c + float(c % 5) / 7e3f, 30.123457f};
    for (int r = 50; r < 53; ++r)
        for (int c = 70; c < 74; ++c) points(r, c) = {-1.f, -1.f, -1.f};
    QuadSurface(points, {0.5f, 0.5f}).save(dir.path / "plane", true);
    run(tool("VC_TIFXYZ2OBJ_BIN") + " " + quoted(dir.path / "plane") + " " + quoted(dir.path / "plane.obj"), dir.path / "obj.log");

    // The reference: meshGrid's vertex and face order, formatted by an ostream
    // with std::fixed and setprecision(6). Normals are checked separately, as
    // unit +z, and stand in as "vn" here.
    const auto mesh = vc::meshing::meshGrid(points);
    std::ostringstream expected;
    expected << std::fixed << std::setprecision(6);
    std::size_t written = 0;
    for (std::size_t f = 0; f + 1 < mesh.faces.size(); f += 2) {
        const cv::Vec3i& a = mesh.faces[f];
        const cv::Vec3i& b = mesh.faces[f + 1];
        for (const std::size_t last = std::max({a[0], a[1], a[2], b[2]}); written <= last; ++written) {
            const cv::Vec2i loc = mesh.cells[written];
            const cv::Vec3f p = points(loc[0], loc[1]);
            expected << "v " << p[0] << " " << p[1] << " " << p[2] << "\n"
                     << "vt " << float(loc[1]) * 2.f << " " << float(loc[0]) * 2.f << "\n"
                     << "vn\n";
        }
        for (const cv::Vec3i& face : {a, b})
            expected << "f " << face[0] + 1 << "/" << face[0] + 1 << "/" << face[0] + 1 << " "
                     << face[1] + 1 << "/" << face[1] + 1 << "/" << face[1] + 1 << " "
                     << face[2] + 1 << "/" << face[2] + 1 << "/" << face[2] + 1 << "\n";
    }

    const std::string obj = readFile(dir.path / "plane.obj");
    CHECK(obj.size() > 3 * (std::size_t(1) << 20));
    std::ostringstream masked;
    std::istringstream lines(obj);
    int normals = 0, badNormals = 0;
    for (std::string line; std::getline(lines, line);) {
        // A text-mode stream writes CRLF on Windows; the reference uses LF.
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind("vn ", 0) == 0) {
            cv::Vec3f n;
            std::istringstream(line.substr(3)) >> n[0] >> n[1] >> n[2];
            badNormals += std::abs(n[0]) > 1e-6f || std::abs(n[1]) > 1e-6f || std::abs(n[2] - 1.f) > 1e-6f;
            ++normals;
            line = "vn";
        }
        masked << line << "\n";
    }
    CHECK(normals == int(mesh.cells.size()));
    CHECK(badNormals == 0);
    CHECK(masked.str() == expected.str());
}

TEST_CASE("vc_obj2tifxyz and vc_obj2tifxyz_legacy rasterize an OBJ")
{
    Dir dir;
    writeJitteredObj(dir.path / "sheet.obj");
    run(tool("VC_OBJ2TIFXYZ_BIN") + " " + quoted(dir.path / "sheet.obj") + " " + quoted(dir.path / "modern") + " 4",
        dir.path / "modern.log");
    const auto modern = load_quad_from_tifxyz(dir.path / "modern");
    checkStats(stats(*modern->rawPointsPtr(), validPoint), GridStats{99, 126, 11136, {727999.00440979004, 805493.74280548096, 455152.21654510498}, {1124922.4311063644, 1261103.0851978033, 700345.92459452897}}, 3);

    run(tool("VC_OBJ2TIFXYZ_LEGACY_BIN") + " " + quoted(dir.path / "sheet.obj") + " " + quoted(dir.path / "legacy") + " 1.5",
        dir.path / "legacy.log");
    const auto legacy = load_quad_from_tifxyz(dir.path / "legacy");
    checkStats(stats(*legacy->rawPointsPtr(), validPoint), GridStats{19, 22, 311, {20450.56852722168, 22397.15013885498, 12711.597316741943}, {22333.401655410762, 24536.34768153762, 13867.411323276525}}, 3);
}

namespace {
constexpr int kPlaneN = 200;
constexpr double kPlaneStep = 4.0; // voxels per lattice cell
constexpr double kPlaneUv = 20.0;  // vt units per lattice cell

// A kPlaneN^2 lattice plane; `stretched` lifts every 100th vertex off it.
void writePlaneObj(const fs::path& path, bool stretched)
{
    std::ofstream f(path);
    for (int i = 0; i < kPlaneN; ++i)
        for (int j = 0; j < kPlaneN; ++j) {
            double z = 500.0;
            if (stretched && i % 10 == 5 && j % 10 == 5) z += 9.8 * kPlaneStep;
            f << "v " << 1000.0 + j * kPlaneStep << " " << 1000.0 + i * kPlaneStep << " " << z << "\n";
        }
    for (int i = 0; i < kPlaneN; ++i)
        for (int j = 0; j < kPlaneN; ++j) f << "vt " << j * kPlaneUv << " " << i * kPlaneUv << "\n";
    auto id = [](int i, int j) { return i * kPlaneN + j + 1; };
    for (int i = 0; i + 1 < kPlaneN; ++i)
        for (int j = 0; j + 1 < kPlaneN; ++j) {
            const int a = id(i, j), b = id(i, j + 1), c = id(i + 1, j), d = id(i + 1, j + 1);
            f << "f " << a << "/" << a << " " << b << "/" << b << " " << d << "/" << d << "\n";
            f << "f " << a << "/" << a << " " << d << "/" << d << " " << c << "/" << c << "\n";
        }
}

double medianNeighbourStep(const QuadSurface& surface)
{
    const cv::Mat_<cv::Vec3f>& p = *surface.rawPointsPtr();
    std::vector<double> d;
    for (int r = 0; r < p.rows; ++r)
        for (int c = 0; c < p.cols; ++c) {
            if (!validPoint(p(r, c))) continue;
            if (c + 1 < p.cols && validPoint(p(r, c + 1))) d.push_back(cv::norm(p(r, c + 1) - p(r, c)));
            if (r + 1 < p.rows && validPoint(p(r + 1, c))) d.push_back(cv::norm(p(r + 1, c) - p(r, c)));
        }
    REQUIRE(!d.empty());
    std::nth_element(d.begin(), d.begin() + d.size() / 2, d.end());
    return d[d.size() / 2];
}
}

TEST_CASE("vc_obj2tifxyz_legacy keeps the cell size when a few triangles are stretched")
{
    Dir dir;
    writePlaneObj(dir.path / "clean.obj", false);
    writePlaneObj(dir.path / "stretched.obj", true);
    const auto step = [&](const std::string& mesh, const std::string& tag, const std::string& extra) {
        const auto out = dir.path / (mesh + "_" + tag);
        run(tool("VC_OBJ2TIFXYZ_LEGACY_BIN") + " " + quoted(dir.path / (mesh + ".obj")) + " " + quoted(out) + " 4 " + extra,
            dir.path / (mesh + "_" + tag + ".log"));
        return medianNeighbourStep(*load_quad_from_tifxyz(out));
    };
    // tag, extra argument, whether the stretched mesh keeps the lattice step
    const struct { const char* tag; const char* extra; bool robust; } methods[] = {
        {"median", "", true},                    // default
        {"mean", "--scale-method=mean", false},
        {"manual", "--uv-scale=0.2", true},      // vt = cell * 20 on a 4 voxel lattice
    };
    for (const auto& m : methods) {
        CHECK(std::abs(step("clean", m.tag, m.extra) - kPlaneStep) <= 0.01 * kPlaneStep);
        const double stretched = step("stretched", m.tag, m.extra);
        if (m.robust) CHECK(std::abs(stretched - kPlaneStep) <= 0.01 * kPlaneStep);
        else CHECK(stretched < 0.9 * kPlaneStep);
    }

    // Invalid scale options are refused and write nothing.
    const char* refused[] = {"--uv-scale=abc", "--uv-scale=0", "--uv-scale=-1",
                             "--uv-scale=0.2 --scale-method=mean", "--scale-method=foo"};
    for (size_t i = 0; i < std::size(refused); ++i) {
        const auto out = dir.path / ("refused_" + std::to_string(i));
        const auto command = tool("VC_OBJ2TIFXYZ_LEGACY_BIN") + " " + quoted(dir.path / "clean.obj") + " " + quoted(out) +
                             " 4 " + refused[i] + " > " + quoted(dir.path / ("refused_" + std::to_string(i) + ".log")) + " 2>&1";
        CHECK_MESSAGE(std::system(command.c_str()) != 0, refused[i] << " not refused");
        CHECK_MESSAGE(!fs::exists(out), refused[i] << " created " << out);
    }
}
