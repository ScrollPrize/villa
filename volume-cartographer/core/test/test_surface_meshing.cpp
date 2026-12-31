// Grid meshing and the grid-space UV lift used by SLIM flattening.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "vc/core/util/SurfaceMeshing.hpp"

#include <filesystem>
#include <fstream>
#include <sstream>

using namespace vc::meshing;

namespace {
cv::Mat_<cv::Vec3f> sheet(int rows, int cols)
{
    cv::Mat_<cv::Vec3f> points(rows, cols);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) points(r, c) = {2.f * c, 2.f * r, 1.f + 0.1f * c * r};
    return points;
}

void invalidate(cv::Mat_<cv::Vec3f>& points, int r, int c) { points(r, c) = {-1.f, -1.f, -1.f}; }

// UVs that are an affine function of the decimated grid position: an exact
// lift reproduces the function at every lifted vertex.
cv::Vec2d affine(double r, double c) { return {3.0 * c + 0.5 * r + 1.0, -2.0 * r + 0.25 * c - 5.0}; }
}

TEST_CASE("meshGrid triangulates valid quads and numbers vertices in first-use order")
{
    auto points = sheet(3, 3);
    invalidate(points, 2, 2);
    const auto mesh = meshGrid(points);
    // Quads (0,0) (0,1) (1,0) are valid; (1,1) touches the invalid corner.
    CHECK(mesh.faces.size() == 6);
    CHECK(mesh.positions.size() == 8);
    CHECK(mesh.cells[0] == cv::Vec2i(0, 0));
    CHECK(mesh.cells[1] == cv::Vec2i(0, 1));
    CHECK(mesh.cells[2] == cv::Vec2i(1, 0));
    CHECK(mesh.cells[3] == cv::Vec2i(1, 1));
    CHECK(mesh.faces[0] == cv::Vec3i(2, 0, 1));
    CHECK(mesh.faces[1] == cv::Vec3i(2, 1, 3));
}

TEST_CASE("decimateGrid keeps every stride-th row and column")
{
    const auto points = sheet(10, 9);
    CHECK(decimationStride(0.25f) == 2);
    CHECK(decimationStride(0.1f) == 3);
    CHECK(decimationStride(0.9f) == 2);
    CHECK(decimationStride(1.0f) == 1);
    CHECK(decimationStride(0.0f) == 1);
    const auto coarse = decimateGrid(points, 2);
    CHECK(coarse.rows == 5);
    CHECK(coarse.cols == 5);
    CHECK(coarse(4, 4) == points(8, 8));
    const auto thirds = decimateGrid(points, 3);
    CHECK(thirds.rows == 4);
    CHECK(thirds.cols == 3);
    CHECK(thirds(3, 2) == points(9, 6));
    CHECK(decimateGrid(points, 1).size() == points.size());
}

TEST_CASE("liftGridUVs is exact in grid space when border rows and columns are invalid")
{
    // vc_obj_uv_lift aligned the coarse and fine UV bounding boxes, which
    // misplaced every vertex when the first valid rows of the two grids
    // differ (here: fine row 3 vs decimated row 2 = fine row 4).
    auto points = sheet(21, 17);
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < points.cols; ++c) invalidate(points, r, c);
    for (int r = 0; r < points.rows; ++r) invalidate(points, r, 0);
    invalidate(points, 10, 9);  // an interior hole

    const int stride = decimationStride(0.25f);
    REQUIRE(stride == 2);
    const auto coarsePoints = decimateGrid(points, stride);
    const auto coarse = meshGrid(coarsePoints);
    std::vector<cv::Vec2d> coarseUVs;
    for (const auto& cell : coarse.cells) coarseUVs.push_back(affine(cell[0], cell[1]));

    const auto fine = meshGrid(points);
    const auto lifted = liftGridUVs(fine, coarsePoints, coarse, coarseUVs, stride);
    REQUIRE(lifted.uvs.size() == fine.cells.size());

    int onSamples = 0, inside = 0;
    for (std::size_t i = 0; i < fine.cells.size(); ++i) {
        const int r = fine.cells[i][0], c = fine.cells[i][1];
        const double gr = double(r) / stride, gc = double(c) / stride;
        const int qr = int(gr), qc = int(gc);
        const bool inQuad = qr + 1 < coarsePoints.rows && qc + 1 < coarsePoints.cols &&
                            coarsePoints(qr, qc)[0] != -1 && coarsePoints(qr + 1, qc)[0] != -1 &&
                            coarsePoints(qr, qc + 1)[0] != -1 && coarsePoints(qr + 1, qc + 1)[0] != -1;
        if (!inQuad) continue;
        ++inside;
        REQUIRE(lifted.valid[i]);
        const cv::Vec2d expected = affine(gr, gc);
        CHECK(std::abs(lifted.uvs[i][0] - expected[0]) < 1e-4);
        CHECK(std::abs(lifted.uvs[i][1] - expected[1]) < 1e-4);
        if (r % stride == 0 && c % stride == 0) {
            ++onSamples;
            // A vertex on a decimated sample takes that sample's own UV.
            CHECK(lifted.uvs[i][0] == float(expected[0]));
            CHECK(lifted.uvs[i][1] == float(expected[1]));
        }
    }
    CHECK(inside > 150);
    CHECK(onSamples > 40);
    // Vertices beyond the decimated quads (around the hole, and the last fine
    // row/column here) continue the nearest quad's map instead of collapsing
    // onto its nearest vertex: each keeps its own place in UV space.
    for (std::size_t i = 0; i < fine.cells.size(); ++i) {
        REQUIRE(lifted.valid[i]);
        const cv::Vec2d expected = affine(double(fine.cells[i][0]) / stride, double(fine.cells[i][1]) / stride);
        CHECK(std::abs(lifted.uvs[i][0] - expected[0]) < 1e-4);
        CHECK(std::abs(lifted.uvs[i][1] - expected[1]) < 1e-4);
    }
}

TEST_CASE("liftGridUVs leaves a vertex with no decimated quad within two cells invalid")
{
    // Columns 0..8 hold the only decimated quads (stride 4); column 16 is two
    // decimated cells past the last of them, column 23 more.
    auto points = sheet(9, 25);
    for (int r = 0; r < points.rows; ++r)
        for (int c = 9; c < 23; ++c)
            if (c < 15 || c > 16) invalidate(points, r, c);

    const int stride = 4;
    const auto coarsePoints = decimateGrid(points, stride);
    const auto coarse = meshGrid(coarsePoints);
    std::vector<cv::Vec2d> coarseUVs;
    for (const auto& cell : coarse.cells) coarseUVs.push_back(affine(cell[0], cell[1]));

    const auto fine = meshGrid(points);
    const auto lifted = liftGridUVs(fine, coarsePoints, coarse, coarseUVs, stride);
    int near = 0, far = 0;
    for (std::size_t i = 0; i < fine.cells.size(); ++i) {
        const bool isFar = fine.cells[i][1] >= 23;
        CHECK(bool(lifted.valid[i]) == !isFar);
        ++(isFar ? far : near);
    }
    CHECK(near > 60);
    CHECK(far > 10);
}

TEST_CASE("readUvObj reads CRLF, tabs, leading spaces and signed numbers like a stream")
{
    const auto path = std::filesystem::temp_directory_path() / "vc_test_read_uv_obj_forms.obj";
    std::ofstream(path, std::ios::binary)
        << "v\t1 2 3\r\n"
           "  v 4.5e1 -5 +6\n"
           "v 7 8\n"
           "v 1e999 1 2\n"
           "vt 0.5 0.25 0\r\n"
           "vt .125\t1.\n"
           "f 1/1 2/2 3/1\r\n"
           "f\t+1/1  2/x 3\n"
           "f 1/1/1 2/2/1 3/1/1 4/2/1\n";
    UvMesh mesh;
    REQUIRE(readUvObj(path.string(), mesh));
    std::filesystem::remove(path);

    // The same values std::istringstream >> float / int give.
    std::istringstream big("1e999");
    float overflow = 0;
    big >> overflow;
    REQUIRE(mesh.vertices.size() == 4);
    CHECK(mesh.vertices[0] == cv::Vec3f(1.f, 2.f, 3.f));
    CHECK(mesh.vertices[1] == cv::Vec3f(45.f, -5.f, 6.f));
    CHECK(mesh.vertices[2] == cv::Vec3f(7.f, 8.f, 0.f));
    CHECK(mesh.vertices[3] == cv::Vec3f(overflow, 0.f, 0.f));
    REQUIRE(mesh.uvs.size() == 2);
    CHECK(mesh.uvs[0] == cv::Vec2f(0.5f, 0.25f));
    CHECK(mesh.uvs[1] == cv::Vec2f(0.125f, 1.f));
    REQUIRE(mesh.faces.size() == 3);
    CHECK(mesh.faces[0].v[2] == 2);
    CHECK(mesh.faces[0].vt[2] == 0);
    CHECK(mesh.faces[1].v[0] == 0);
    CHECK(mesh.faces[1].vt[0] == 0);
    CHECK(mesh.faces[1].v[1] == 1);
    CHECK(mesh.faces[1].vt[1] == -1);
    CHECK(mesh.faces[1].vt[2] == -1);
    CHECK(mesh.faces[2].v[2] == 2);
    CHECK(mesh.faces[2].vt[1] == 1);
}

TEST_CASE("readUvObj reads vertices, UVs and the first three corners of each face")
{
    const auto path = std::filesystem::temp_directory_path() / "vc_test_read_uv_obj.obj";
    std::ofstream(path) << "# comment\n"
                           "v 1 2 3\nv 4.5 5 6\nv 7 8 9.25\nv 10 11 12\n"
                           "vt 0.5 0.25\nvt 1 0\nvn 0 0 1\n"
                           "f 1/1/1 2/2/1 3/1/1\n"
                           "f 4 3 2\n"
                           "f 1/2 2/1\n"
                           "f 1/1 2/2 3/1 4/2\n";
    UvMesh mesh;
    REQUIRE(readUvObj(path.string(), mesh));
    CHECK(mesh.vertices.size() == 4);
    CHECK(mesh.vertices[1] == cv::Vec3f(4.5f, 5.f, 6.f));
    CHECK(mesh.uvs.size() == 2);
    CHECK(mesh.uvs[0] == cv::Vec2f(0.5f, 0.25f));
    REQUIRE(mesh.faces.size() == 3);
    CHECK(mesh.faces[0].v[2] == 2);
    CHECK(mesh.faces[0].vt[1] == 1);
    CHECK(mesh.faces[1].v[0] == 3);
    CHECK(mesh.faces[1].vt[0] == -1);
    CHECK(mesh.faces[2].v[2] == 2);
    CHECK(mesh.faces[2].vt[2] == 0);

    std::ofstream(path) << "v 1 2 3\nv 4 5 6\nv 7 8 9\nf 1 2 3\n";
    UvMesh untextured;
    CHECK_FALSE(readUvObj(path.string(), untextured));
    std::filesystem::remove(path);
    UvMesh missing;
    CHECK_FALSE(readUvObj(path.string(), missing));
}
