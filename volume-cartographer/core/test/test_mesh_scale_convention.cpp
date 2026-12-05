// Audit tests for the mesh <-> tifxyz tools (vc::meshing), the written tifxyz scale: metric mode and decimation. Cases B1 and B2 of
// the audit of 2026-11-07; both fail on main 7e6b82164 and pass with the fix.
// Same style as core/test/test_surface_meshing.cpp (doctest). Written by the audit reader "mesh", 2026-11-07.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "vc/core/util/SurfaceMeshing.hpp"
#include "vc/core/util/QuadSurface.hpp"
#include "vc/core/util/Geometry.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>

using namespace vc::meshing;

namespace {
// A lattice plane of rows x cols vertices, `step` voxels apart, UV = voxel offsets (as vc_tifxyz2obj
// writes them for a surface of scale 1/step), faces wound as meshGrid winds them.
UvMesh plane(int rows, int cols, float step = 4.f)
{
    UvMesh m;
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) {
            m.vertices.push_back({10000.f + step * c, 8000.f + step * r, 6000.f});  // flat: 3-D spacing == step
            m.uvs.push_back({step * c, step * r});
        }
    auto id = [cols](int r, int c) { return r * cols + c; };
    for (int r = 0; r + 1 < rows; ++r)
        for (int c = 0; c + 1 < cols; ++c) {
            m.faces.push_back({{id(r + 1, c), id(r, c), id(r, c + 1)}, {id(r + 1, c), id(r, c), id(r, c + 1)}});
            m.faces.push_back({{id(r + 1, c), id(r, c + 1), id(r + 1, c + 1)}, {id(r + 1, c), id(r, c + 1), id(r + 1, c + 1)}});
        }
    return m;
}

bool valid(const cv::Vec3f& p) { return p[0] != -1.f; }

// Median 3-D distance between horizontally adjacent valid grid points: voxels per cell.
double voxelsPerCell(const cv::Mat_<cv::Vec3f>& g)
{
    std::vector<double> d;
    for (int r = 0; r < g.rows; ++r)
        for (int c = 0; c + 1 < g.cols; ++c)
            if (valid(g(r, c)) && valid(g(r, c + 1))) d.push_back(cv::norm(g(r, c + 1) - g(r, c)));
    REQUIRE(!d.empty());
    std::nth_element(d.begin(), d.begin() + d.size() / 2, d.end());
    return d[d.size() / 2];
}
}

TEST_CASE("B1: metric mode writes grid cells per OBJ unit, as its readers expect")
{
    auto m = plane(31, 41);
    for (float stretch : {0.25f, 4.f}) {
        UvGridRasterizer r;
        r.setMesh(m.vertices, m.uvs, m.faces);
        r.determineGridDimensions(stretch);
        std::unique_ptr<QuadSurface> s(r.createQuadSurface(1.f));
        const double cells_per_voxel = 1.0 / voxelsPerCell(*s->rawPointsPtr());
        // as built: 4 at stretch 0.25 (16 x too large), 0.25 at stretch 4 (16 x too small)
        CHECK(std::abs(s->scale()[0] - cells_per_voxel) < 1e-3 * cells_per_voxel);
        CHECK(std::abs(s->scale()[1] - cells_per_voxel) < 1e-3 * cells_per_voxel);
        // QuadSurface::size() = cols / scale is the nominal extent in voxels: 164 for 41 cells of 4 voxels (160 + one cell)
        CHECK(std::abs(s->size().width - 160) <= 4);
    }
    // mesh_units does not change a cells-per-unit scale (positions stay in OBJ units)
    UvGridRasterizer r;
    r.setMesh(m.vertices, m.uvs, m.faces);
    r.determineGridDimensions(1.f);
    std::unique_ptr<QuadSurface> s(r.createQuadSurface(7.91f));
    CHECK(std::abs(s->scale()[0] - 1.f) < 1e-3f);
}

TEST_CASE("B2: --uv-downsample halves the scale with the grid")
{
    auto m = plane(61, 81, 1.f);
    for (bool source : {false, true}) {
        UvGridRasterizer r;
        if (source) r.setSrcScale({1.f, 1.f});
        r.setUVDownsample(2.f);
        r.setMesh(m.vertices, m.uvs, m.faces);
        r.determineGridDimensions(1.f);
        std::unique_ptr<QuadSurface> s(r.createQuadSurface(1.f));
        REQUIRE(s->rawPointsPtr()->cols == 41);
        CHECK(std::abs(voxelsPerCell(*s->rawPointsPtr()) - 2.0) < 1e-3);
        CHECK(std::abs(s->scale()[0] - 0.5f) < 1e-4f);  // as built: 1.0
    }
}

TEST_CASE("B3: a normalized UV extent still gives the scale of the stored geometry, per axis")
{
    // A 129 x 129 vertex plane whose UVs span [0, 1] on both axes (as the PHerc 172 fixtures), 88 voxels apart
    // along the columns and 12 along the rows.
    UvMesh m = plane(129, 129);
    for (size_t i = 0; i < m.vertices.size(); ++i) {
        const int r = int(i) / 129, c = int(i) % 129;
        m.vertices[i] = {10000.f + 88.f * c, 8000.f + 12.f * r, 6000.f};
        m.uvs[i] = {c / 128.f, r / 128.f};
    }
    UvGridRasterizer rz;
    rz.setMesh(m.vertices, m.uvs, m.faces);
    rz.determineGridDimensions(128.f);
    std::unique_ptr<QuadSurface> s(rz.createQuadSurface(1.f));
    REQUIRE(s->rawPointsPtr()->cols == 129);
    CHECK(std::abs(s->scale()[0] - 1.f / 88.f) < 1e-3f / 88.f);
    CHECK(std::abs(s->scale()[1] - 1.f / 12.f) < 1e-3f / 12.f);
    // QuadSurface::size() is the nominal extent in voxels: not 1 x 1
    CHECK(std::abs(s->size().width - 129 * 88) <= 2 * 88);
    CHECK(std::abs(s->size().height - 129 * 12) <= 2 * 12);
}

TEST_CASE("B4: a few stretched triangles do not move the saved scale")
{
    // one voxel per UV unit; about 3 percent of the vertices raised far off the plane stretch their triangles
    auto m = plane(201, 201, 1.f);
    for (size_t i = 0; i < m.vertices.size(); i += 37) m.vertices[i][2] += 120.f;
    UvGridRasterizer rz;
    rz.setMesh(m.vertices, m.uvs, m.faces);
    rz.determineGridDimensions(1.f);
    std::unique_ptr<QuadSurface> s(rz.createQuadSurface(1.f));
    CHECK(std::abs(s->scale()[0] - 1.f) < 0.02f);
    CHECK(std::abs(s->scale()[1] - 1.f) < 0.02f);
}

TEST_CASE("B5: points the tifxyz loader drops (negative X) do not count in the calibration")
{
    // UV 4 apart; two thirds of the columns have negative X (3 voxels per grid cell), the kept third is 1 voxel per cell
    auto m = plane(61, 61, 4.f);
    for (size_t i = 0; i < m.vertices.size(); ++i) {
        const int c = int(i) % 61;
        m.vertices[i][0] = (c < 40) ? -12.f * float(40 - c) : 4.f * float(c - 40);  // dropped ones 12 apart (the majority), kept ones 4
    }
    UvGridRasterizer rz;
    rz.setMesh(m.vertices, m.uvs, m.faces);
    rz.determineGridDimensions(1.f);
    std::unique_ptr<QuadSurface> s(rz.createQuadSurface(1.f));
    CHECK(std::abs(s->scale()[0] - 1.f) < 0.05f);  // counting the dropped points gives about 0.33
    // a store keeps them, so they count there
    rz.setKeepNegativeXY(true);
    rz.determineGridDimensions(1.f);
    s.reset(rz.createQuadSurface(1.f));
    CHECK(std::abs(s->scale()[0] - 1.f / 3.f) < 0.02f);
}

TEST_CASE("B6: the calibration keeps exactly the points the tifxyz directory loader keeps")
{
    // vertices with negative X, negative Y and a normal block, saved to a directory and loaded back
    auto m = plane(41, 41, 4.f);
    for (size_t i = 0; i < m.vertices.size(); ++i) {
        const int r = int(i) / 41, c = int(i) % 41;
        m.vertices[i][0] = 4.f * float(c) - (c < 10 ? 100.f : 0.f);   // columns 0 to 9 negative X
        m.vertices[i][1] = 4.f * float(r) - (r < 10 ? 100.f : 0.f);   // rows 0 to 9 negative Y
    }
    UvGridRasterizer rz;
    rz.setMesh(m.vertices, m.uvs, m.faces);
    rz.determineGridDimensions(1.f);
    std::unique_ptr<QuadSurface> s(rz.createQuadSurface(1.f));
    const auto dir = std::filesystem::temp_directory_path() / "b6_loader_validity";
    std::filesystem::remove_all(dir);
    s->save(dir, true);
    std::unique_ptr<QuadSurface> back(load_quad_from_tifxyz(dir.string()));
    int kept_by_loader = 0, kept_by_rule = 0, valid_only = 0;
    const auto& P = *back->rawPointsPtr();
    for (int r = 0; r < P.rows; ++r)
        for (int c = 0; c < P.cols; ++c) {
            const cv::Vec3f& p = (*s->rawPointsPtr())(r, c);
            kept_by_loader += P(r, c)[0] != -1.f;
            valid_only += vc::geometry::validSurfacePoint(p);
            kept_by_rule += vc::geometry::validSurfacePoint(p) && p[0] >= 0.f && p[1] >= 0.f;
        }
    CHECK(kept_by_loader == kept_by_rule);
    CHECK(kept_by_rule < valid_only);   // the case does contain points that only the loader rule drops
    std::filesystem::remove_all(dir);
}

