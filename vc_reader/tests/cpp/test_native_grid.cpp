// Surfaces stored as vertex grids: positions and normals at raster pixels, and
// volumes sampled along surfaces and planes with layers, fine-to-coarse levels,
// cache-only reads, pixel masks and composites.
#include <vc_reader/array.hpp>
#include <vc_reader/grid.hpp>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

namespace {

void require(bool value, const std::string& message)
{
    if (!value)
        throw std::runtime_error(message);
}

bool near(float a, float b, float tolerance = 1e-4f) { return std::abs(a - b) <= tolerance; }

// rows x cols vertices on the plane z = 10: vertex (r, c) at (2c, 3r, 10).
std::vector<float> flatGrid(int rows, int cols)
{
    std::vector<float> xyz(std::size_t(rows) * std::size_t(cols) * 3);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) {
            float* p = &xyz[(std::size_t(r) * std::size_t(cols) + std::size_t(c)) * 3];
            p[0] = 2.0f * float(c);
            p[1] = 3.0f * float(r);
            p[2] = 10.0f;
        }
    return xyz;
}

void testDefaultInterpolation()
{
    // Interior Hermite patches reproduce z = x^2 and its normal exactly. A
    // bilinear patch at x = 1.25 instead has z = 1.75 and slope 3.
    std::vector<float> xyz(5 * 5 * 3);
    for (int r = 0; r < 5; ++r)
        for (int c = 0; c < 5; ++c) {
            float* p = &xyz[(r * 5 + c) * 3];
            p[0] = float(c);
            p[1] = float(r);
            p[2] = float(c * c);
        }
    const vcr::grid::Vertices vertices{xyz.data(), 5, 5, 15};
    vcr::grid::Surface surface(vertices);
    float p[3], n[3];
    surface.resample({1.25, 1.5, 1, 1, 1, 1}, p, n);
    const float length = std::sqrt(7.25f);
    require(near(p[0], 1.25f) && near(p[1], 1.5f) && near(p[2], 1.5625f), "default bicubic position");
    require(near(n[0], -2.5f / length) && near(n[1], 0) && near(n[2], 1 / length), "default bicubic normal");
    vcr::grid::Surface linear(vertices, {vcr::grid::Interpolation::Linear});
    linear.resample({1.25, 1.5, 1, 1, 1, 1}, p, n);
    require(near(p[2], 1.75f) && near(n[0], -3 / std::sqrt(10.0f)), "explicit bilinear remains available");
}

void testResample()
{
    const int rows = 6, cols = 8;
    auto xyz = flatGrid(rows, cols);
    const vcr::grid::Vertices v{xyz.data(), rows, cols, std::size_t(cols) * 3};
    const vcr::grid::Raster raster{1.25, 0.5, 0.5, 0.25, 9, 15};
    for (const auto mode : {vcr::grid::Interpolation::Linear, vcr::grid::Interpolation::Bicubic}) {
        vcr::grid::Surface surface(v, {mode});
        std::vector<float> p(std::size_t(raster.width) * std::size_t(raster.height) * 3), n(p.size());
        surface.resample(raster, p.data(), n.data());
        for (int j = 0; j < raster.height; ++j)
            for (int i = 0; i < raster.width; ++i) {
                const float* q = &p[(std::size_t(j) * std::size_t(raster.width) + std::size_t(i)) * 3];
                const float* m = &n[(std::size_t(j) * std::size_t(raster.width) + std::size_t(i)) * 3];
                const double gx = raster.x0 + i * raster.sx, gy = raster.y0 + j * raster.sy;
                require(near(q[0], float(2 * gx)) && near(q[1], float(3 * gy)) && near(q[2], 10.0f),
                        "flat surface position");
                // The patch normal: column direction x row direction = +z here.
                require(near(m[2], 1.0f) && near(m[0], 0.0f) && near(m[1], 0.0f), "flat surface normal");
            }
    }

    // Outside the grid, and on the cells of an invalid vertex, there is no point. A
    // vertex is invalid when its flag says so (its coordinates do not matter).
    std::vector<std::uint8_t> valid(std::size_t(rows) * std::size_t(cols), 1);
    valid[std::size_t(2) * std::size_t(cols) + std::size_t(3)] = 0;
    const vcr::grid::Vertices hv{xyz.data(), rows, cols, std::size_t(cols) * 3, nullptr, valid.data()};
    const vcr::grid::Raster probe{3.0, 2.0, 0.25, 0.25, 5, 1};  // grid x 3.0 .. 4.0 on row 2
    float out[15];
    vcr::grid::Surface nearest(hv);
    nearest.resample(probe, out, nullptr);
    for (int i = 0; i < 4; ++i)  // x 3.0 .. 3.75: the cell (3..4, 2..3) holds the missing vertex
        require(std::isnan(out[3 * i]), "a cell with an invalid vertex has no point");
    require(near(out[12], 8.0f) && near(out[13], 6.0f), "the next cell is a patch");
    for (const auto mode : {vcr::grid::Interpolation::Linear, vcr::grid::Interpolation::Bicubic}) {
        vcr::grid::Surface s(hv, {mode});
        const vcr::grid::Raster cell{1.0, 0.0, 0.1, 0.1, 41, 41};  // the cells around the hole
        std::vector<float> q(41 * 41 * 3);
        s.resample(cell, q.data(), nullptr);
        std::size_t points = 0;
        for (std::size_t i = 0; i < q.size(); i += 3) {
            points += !std::isnan(q[i]);
            require(std::isnan(q[i]) || (q[i] >= 1.999f && q[i] <= 10.001f && q[i + 1] >= -0.001f && near(q[i + 2], 10.0f)),
                    "positions are made of valid vertices only");
        }
        require(points > 0, "cells away from the hole are patches");
    }
    const vcr::grid::Raster outside{-3.0, 1.0, 1.0, 1.0, 2, 1};
    nearest.resample(outside, out, nullptr);
    require(std::isnan(out[0]) && std::isnan(out[3]), "outside the grid");
    {
        std::vector<float> nanHole = xyz;
        nanHole[(std::size_t(2) * std::size_t(cols) + std::size_t(3)) * 3 + 1] = NAN;
        vcr::grid::Surface unflagged({nanHole.data(), rows, cols, std::size_t(cols) * 3});
        unflagged.resample(probe, out, nullptr);
        require(std::isnan(out[0]) && near(out[12], 8.0f), "without flags, a NaN vertex is invalid");
    }
    // Flipped normals: the patch normal is negated, a vertex normal is not.
    {
        vcr::grid::SurfaceOptions flipped;
        flipped.flipNormals = true;
        float p[3], n[3];
        vcr::grid::Surface s(v, flipped);
        s.resample({1.5, 1.5, 1, 1, 1, 1}, p, n);
        require(near(n[2], -1.0f), "flipped patch normal");
    }

    // Anisotropic spacing: the sheet z = x (in vertex units) with voxels twice as long
    // in z is z = 2x physically, so its unit physical normal is (-2, 0, 1) / sqrt(5), and
    // one physical unit along it moves (-2, 0, 0.5) / sqrt(5) in vertex units.
    {
        std::vector<float> tilted(5 * 5 * 3);
        for (int r = 0; r < 5; ++r)
            for (int c = 0; c < 5; ++c) {
                float* q = &tilted[(std::size_t(r) * 5 + std::size_t(c)) * 3];
                q[0] = float(c);
                q[1] = float(r);
                q[2] = float(c);
            }
        vcr::grid::SurfaceOptions options;
        options.spacing = {1, 1, 2};
        vcr::grid::Surface sheet({tilted.data(), 5, 5, 15}, options);
        float p[3], n[3];
        sheet.resample({1.5, 2.5, 1, 1, 1, 1}, p, n);
        const float k = 1.0f / std::sqrt(5.0f);
        require(near(p[0], 1.5f) && near(p[1], 2.5f) && near(p[2], 1.5f), "anisotropic position");
        require(near(n[0], -2 * k) && near(n[1], 0) && near(n[2], 0.5f * k), "anisotropic normal step");
    }

    // A sheared raster: pixel (i, j) at grid column x0 + i sx + j kx, row y0 + i ky + j sy.
    {
        vcr::grid::Surface surface(v);
        const vcr::grid::Raster sheared{1.5, 0.5, 0.75, 0.5, 4, 5, 0.25, 0.125};
        std::vector<float> q(4 * 5 * 3);
        surface.resample(sheared, q.data(), nullptr);
        for (int j = 0; j < 5; ++j)
            for (int i = 0; i < 4; ++i) {
                const float* at = &q[std::size_t(j * 4 + i) * 3];
                const double gx = 1.5 + i * 0.75 + j * 0.25, gy = 0.5 + i * 0.125 + j * 0.5;
                require(near(at[0], float(2 * gx)) && near(at[1], float(3 * gy)), "sheared raster position");
            }
    }

    // Vertex normals replace the patch's, also from padded rows.
    {
        const std::size_t stride = std::size_t(cols) * 3 + 3;
        std::vector<float> padded(std::size_t(rows) * stride), normals(padded.size());
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c) {
                std::copy_n(&xyz[(std::size_t(r) * cols + c) * 3], 3, &padded[std::size_t(r) * stride + std::size_t(c) * 3]);
                float* n = &normals[std::size_t(r) * stride + std::size_t(c) * 3];
                n[0] = 0.6f;
                n[1] = 0.0f;
                n[2] = 0.8f;
            }
        vcr::grid::Surface given({padded.data(), rows, cols, stride, normals.data()});
        float p[3], n[3];
        given.resample({2.5, 1.5, 1, 1, 1, 1}, p, n);
        require(near(p[0], 5.0f) && near(p[1], 4.5f) && near(n[0], 0.6f) && near(n[1], 0.0f) && near(n[2], 0.8f),
                "vertex normals");
    }

    // Two pieces: no point between them, positions inside each from that piece.
    for (const auto mode : {vcr::grid::Interpolation::Linear, vcr::grid::Interpolation::Bicubic}) {
        vcr::grid::Surface pieces(v, {mode, {{0, 4}, {4, 8}}});
        const vcr::grid::Raster across{2.5, 1.0, 1.0, 1.0, 3, 1};  // grid x 2.5, 3.5 (the seam cell), 4.5
        pieces.resample(across, out, nullptr);
        require(near(out[0], 5.0f) && std::isnan(out[3]) && near(out[6], 9.0f), "pieces are not interpolated across");
    }

    // A cylinder of radius 40 about the y axis, a vertex every 0.05 rad: bicubic normals
    // follow the analytic normal (sin a, 0, cos a) far closer than the linear patches'
    // and change continuously across cell edges, where the linear ones step.
    {
        const int rows = 6, cols = 24;
        std::vector<float> cylinder(std::size_t(rows) * cols * 3);
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c) {
                float* q = &cylinder[(std::size_t(r) * cols + std::size_t(c)) * 3];
                q[0] = 40.0f * std::sin(0.05f * float(c));
                q[1] = 3.0f * float(r);
                q[2] = 40.0f * std::cos(0.05f * float(c));
            }
        const vcr::grid::Raster line{2.0, 2.5, 0.01, 1.0, 1801, 1};  // grid x 2 .. 20 on one row
        float error[2]{}, step[2]{};
        for (const int k : {0, 1}) {
            vcr::grid::Surface surface({cylinder.data(), rows, cols, std::size_t(cols) * 3},
                                       {k ? vcr::grid::Interpolation::Bicubic : vcr::grid::Interpolation::Linear});
            std::vector<float> p(1801 * 3), n(p.size());
            surface.resample(line, p.data(), n.data());
            for (int i = 0; i < 1801; ++i) {
                const float a = 0.05f * float(2.0 + 0.01 * i);
                const float* m = &n[std::size_t(i) * 3];
                const float dot = std::abs(m[0] * std::sin(a) + m[2] * std::cos(a));
                error[k] = std::max(error[k], std::acos(std::min(1.0f, dot)));
                if (i)
                    step[k] = std::max(step[k], std::abs(m[0] - n[std::size_t(i - 1) * 3]));
            }
        }
        require(error[1] < 0.1f * error[0] && error[1] < 1e-3f, "bicubic normals follow a cylinder");
        require(step[1] < 0.1f * step[0], "bicubic normals are continuous across cells");
    }
}

}  // namespace

// The sign of a bicubic normal does not depend on the vertices around the core: on a mesh that folds, the
// surface with context takes the sign of the core's own derivatives, and positions are the context surface's.
void testCoreSign()
{
    const int R = 9, C = 12;
    std::vector<float> xyz(R * C * 3);
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < C; ++c) {
            float* p = &xyz[std::size_t((r * C + c) * 3)];
            p[0] = float(c) + 0.9f * std::sin(2.1f * float(c));
            p[1] = float(r) + 0.4f * std::sin(1.3f * float(c) + float(r));
            p[2] = 0.3f * std::sin(1.1f * float(r) + float(c));
        }
    const int r0 = 2, r1 = 7, c0 = 2, c1 = 9;
    std::vector<float> core((r1 - r0) * (c1 - c0) * 3);
    for (int r = r0; r < r1; ++r)
        for (int c = c0; c < c1; ++c)
            for (int k = 0; k < 3; ++k) core[std::size_t(((r - r0) * (c1 - c0) + (c - c0)) * 3 + k)] = xyz[std::size_t((r * C + c) * 3 + k)];
    vcr::grid::SurfaceOptions plain;
    plain.interpolation = vcr::grid::Interpolation::Bicubic;
    auto anchored = plain;
    anchored.core = {r0, r1, c0, c1};
    const vcr::grid::Surface full({xyz.data(), R, C, std::size_t(C) * 3}, plain);
    const vcr::grid::Surface withCore({xyz.data(), R, C, std::size_t(C) * 3}, anchored);
    const vcr::grid::Surface alone({core.data(), r1 - r0, c1 - c0, std::size_t(c1 - c0) * 3}, plain);
    const int W = 120, H = 80;
    const double sx = double(c1 - 1 - c0) / W, sy = double(r1 - 1 - r0) / H;
    std::vector<float> pf(W * H * 3), pa(W * H * 3), po(W * H * 3), nf(W * H * 3), na(W * H * 3), no(W * H * 3);
    full.resample({double(c0), double(r0), sx, sy, W, H}, pf.data(), nf.data());
    withCore.resample({double(c0), double(r0), sx, sy, W, H}, pa.data(), na.data());
    alone.resample({0, 0, sx, sy, W, H}, po.data(), no.data());
    const auto dot = [](const float* a, const float* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
    long contextFlips = 0, anchoredFlips = 0;
    bool samePositions = true;
    for (std::size_t i = 0; i < std::size_t(W) * H; ++i) {
        if (!std::isfinite(nf[i * 3] + na[i * 3] + no[i * 3])) continue;
        if (dot(&nf[i * 3], &no[i * 3]) < 0) ++contextFlips;
        if (dot(&na[i * 3], &no[i * 3]) < 0) ++anchoredFlips;
        for (int k = 0; k < 3; ++k) samePositions = samePositions && pf[i * 3 + k] == pa[i * 3 + k];
    }
    require(contextFlips > 0, "the context changes the sign of a normal on a folded mesh");
    require(anchoredFlips == 0, "with the core given, no normal has the other sign than the core alone");
    require(samePositions, "the core does not move the positions");
    bool rejected = false;
    try {
        auto bad = plain;
        bad.core = {0, 5, 2, 20};
        const vcr::grid::Surface refused({xyz.data(), R, C, std::size_t(C) * 3}, bad);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "a core outside the vertices is refused");
    // A fold where the context's centred tangents at vertex (2, 2) are parallel: the core's own normal is kept.
    std::vector<float> fold(7 * 7 * 3, 0.f);
    for (int r = 0; r < 7; ++r)
        for (int c = 0; c < 7; ++c) {
            fold[std::size_t((r * 7 + c) * 3)] = float(c);
            fold[std::size_t((r * 7 + c) * 3 + 1)] = float(r);
        }
    fold[std::size_t((2 * 7 + 1) * 3 + 1)] = 1;  // (2, 1) to (1, 1, 0)
    fold[std::size_t((1 * 7 + 2) * 3)] = 0;      // (1, 2) to (0, 2, 0)
    fold[std::size_t((1 * 7 + 2) * 3 + 1)] = 2;
    auto folded = plain;
    folded.core = {2, 4, 2, 4};
    float p[3], n[3];
    vcr::grid::Surface({fold.data(), 7, 7, 21}, folded).resample({2, 2, 1, 1, 1, 1}, p, n);
    require(p[0] == 2 && p[1] == 2 && std::fabs(n[0]) < 1e-6f && std::fabs(n[1]) < 1e-6f && std::fabs(n[2] - 1) < 1e-6f,
            "a fold that leaves the context no normal keeps the core's");
}

// A linear surface derives its vertex normals from the bicubic derivatives' differences: one sided
// next to a hole and at a piece boundary, and a patch normal where the blend has no direction.
void testVertexNormals()
{
    const int rows = 6, cols = 8;
    std::vector<float> xyz(std::size_t(rows) * cols * 3);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) {
            float* p = &xyz[(std::size_t(r) * cols + c) * 3];
            p[0] = float(c), p[1] = float(r), p[2] = 0.1f * float(c * c);  // du = (1, 0, 0.2 c), dv = (0, 1, 0)
        }
    const auto normalAt = [&](const vcr::grid::Surface& s, double x, double y, float* n) {
        float p[3];
        s.resample({x, y, 1, 1, 1, 1}, p, n);
    };
    const auto expect = [&](const float* n, float slope, const char* what) {
        const float length = std::sqrt(1 + slope * slope);
        require(near(n[0], -slope / length, 1e-3f) && near(n[1], 0, 1e-3f) && near(n[2], 1 / length, 1e-3f), what);
    };
    vcr::grid::SurfaceOptions options;
    options.interpolation = vcr::grid::Interpolation::Linear;
    options.vertexNormals = true;
    float n[3];

    // Centred differences inside: slope 0.2 c at column 2 is 0.4.
    vcr::grid::Surface plain({xyz.data(), rows, cols, std::size_t(cols) * 3}, options);
    normalAt(plain, 2 - 1e-4, 2 - 1e-4, n);
    expect(n, 0.4f, "centred vertex normal");

    // Hole at vertex (2, 3): vertex (2, 2) uses the one sided difference, slope 0.3.
    std::vector<std::uint8_t> valid(std::size_t(rows) * cols, 1);
    valid[2 * cols + 3] = 0;
    vcr::grid::Surface holed({xyz.data(), rows, cols, std::size_t(cols) * 3, nullptr, valid.data()}, options);
    normalAt(holed, 2 - 1e-4, 2 - 1e-4, n);
    expect(n, 0.3f, "one sided vertex normal next to a hole");

    // Pieces [0, 4) and [4, 8): column 3 does not look across, slope 0.5 instead of 0.6.
    options.components = {{0, 4}, {4, 8}};
    vcr::grid::Surface pieces({xyz.data(), rows, cols, std::size_t(cols) * 3}, options);
    normalAt(pieces, 3 - 1e-4, 2 - 1e-4, n);
    expect(n, 0.5f, "one sided vertex normal at a piece boundary");
    options.components.clear();

    // Opposite vertex normals blend to nothing mid cell: no point, unless the patch normal is taken.
    std::vector<float> flat = flatGrid(3, 3), given(flat.size());
    for (std::size_t k = 0; k < flat.size(); k += 3)
        given[k + 2] = (k / 3) % 3 == 0 ? 1.0f : -1.0f;  // column 0 up, columns 1 and 2 down
    vcr::grid::SurfaceOptions linear;
    linear.interpolation = vcr::grid::Interpolation::Linear;
    float p[3];
    vcr::grid::Surface none({flat.data(), 3, 3, 9, given.data()}, linear);
    none.resample({0.5, 0.5, 1, 1, 1, 1}, p, n);
    require(std::isnan(n[0]) || (n[0] == 0 && n[1] == 0 && n[2] == 0), "no direction without the fallback");
    linear.patchNormalFallback = true;
    vcr::grid::Surface fallback({flat.data(), 3, 3, 9, given.data()}, linear);
    fallback.resample({0.5, 0.5, 1, 1, 1, 1}, p, n);
    require(near(n[0], 0) && near(n[1], 0) && near(n[2], 1), "the patch normal where the blend has no direction");

    // A fold: at vertex (2, 2) the centred tangents are parallel, so the derived normal has no direction.
    std::vector<float> fold(7 * 7 * 3, 0.f);
    for (int r = 0; r < 7; ++r)
        for (int c = 0; c < 7; ++c) {
            fold[std::size_t((r * 7 + c) * 3)] = float(c);
            fold[std::size_t((r * 7 + c) * 3 + 1)] = float(r);
        }
    fold[std::size_t((2 * 7 + 1) * 3 + 1)] = 1;  // (2, 1) to (1, 1, 0)
    fold[std::size_t((1 * 7 + 2) * 3)] = 0;      // (1, 2) to (0, 2, 0)
    fold[std::size_t((1 * 7 + 2) * 3 + 1)] = 2;
    vcr::grid::SurfaceOptions folded;
    folded.interpolation = vcr::grid::Interpolation::Linear;
    folded.vertexNormals = true;
    vcr::grid::Surface bare({fold.data(), 7, 7, 21}, folded);
    bare.resample({2.25, 2.25, 1, 1, 1, 1}, p, n);
    require(std::isnan(n[0]) || (n[0] == 0 && n[1] == 0 && n[2] == 0), "a derived normal without direction leaves no sample without the fallback");
    folded.patchNormalFallback = true;
    vcr::grid::Surface kept({fold.data(), 7, 7, 21}, folded);
    kept.resample({2.25, 2.25, 1, 1, 1, 1}, p, n);
    require(std::isfinite(p[0]) && near(p[0], 2.25f) && near(p[1], 2.25f) && near(n[0], 0) && near(n[1], 0) && near(n[2], 1),
            "a derived normal without direction takes the patch normal");
    kept.resample({4.5, 4.5, 1, 1, 1, 1}, p, n);
    require(near(n[0], 0) && near(n[1], 0) && near(n[2], 1), "neighbours of the fold keep their derived normals");

    // Anisotropic spacing and flipNormals: on a tilted plane the derived normals equal the patch normal,
    // in physical space and with its orientation.
    std::vector<float> plane(std::size_t(5) * 5 * 3);
    for (int r = 0; r < 5; ++r)
        for (int c = 0; c < 5; ++c) {
            float* q = &plane[(std::size_t(r) * 5 + c) * 3];
            q[0] = float(c), q[1] = float(r), q[2] = 0.5f * float(c) + 0.25f * float(r);
        }
    for (const bool flip : {false, true}) {
        vcr::grid::SurfaceOptions patch;
        patch.interpolation = vcr::grid::Interpolation::Linear;
        patch.spacing = {1, 1, 3};
        patch.flipNormals = flip;
        vcr::grid::SurfaceOptions derived = patch;
        derived.vertexNormals = true;
        float a[3], b[3];
        vcr::grid::Surface byPatch({plane.data(), 5, 5, 15}, patch);
        vcr::grid::Surface byVertex({plane.data(), 5, 5, 15}, derived);
        byPatch.resample({2.5, 2.5, 1, 1, 1, 1}, p, a);
        byVertex.resample({2.5, 2.5, 1, 1, 1, 1}, p, b);
        require(std::isfinite(a[0]) && near(a[0], b[0], 1e-5f) && near(a[1], b[1], 1e-5f) && near(a[2], b[2], 1e-5f),
                "derived vertex normals follow the spacing and the orientation of the patch normal");
    }
}

int main()
{
    namespace fs = std::filesystem;
    const auto path = fs::temp_directory_path() / ("vcr-native-grid-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup { fs::path path; ~Cleanup() { std::error_code ec; fs::remove_all(path, ec); } } cleanup{path};
    try {
        testCoreSign();
        testDefaultInterpolation();
        testResample();
        testVertexNormals();

        // A 16^3 volume with value = x + 2y + 3z (chunks 8^3) and its 8^3 half level
        // with value 200 everywhere, both local stores.
        const auto fine = path / "0", coarse = path / "1";
        fs::create_directories(fine);
        fs::create_directories(coarse);
        for (int cz = 0; cz < 2; ++cz)
            for (int cy = 0; cy < 2; ++cy)
                for (int cx = 0; cx < 2; ++cx) {
                    std::vector<std::uint8_t> chunk(512);
                    for (int z = 0; z < 8; ++z)
                        for (int y = 0; y < 8; ++y)
                            for (int x = 0; x < 8; ++x)
                                chunk[std::size_t((z * 8 + y) * 8 + x)] =
                                    std::uint8_t((cx * 8 + x) + 2 * (cy * 8 + y) + 3 * (cz * 8 + z));
                    std::ofstream o(fine / (std::to_string(cz) + "." + std::to_string(cy) + "." + std::to_string(cx)),
                                    std::ios::binary);
                    o.write(reinterpret_cast<const char*>(chunk.data()), 512);
                }
        {
            std::vector<std::uint8_t> chunk(512, 200);
            std::ofstream o(coarse / "0.0.0", std::ios::binary);
            o.write(reinterpret_cast<const char*>(chunk.data()), 512);
        }
        const auto open = [](const fs::path& root, std::int64_t n) {
            vcr::ArraySpec spec;
            spec.shape = {n, n, n};
            spec.chunks = {8, 8, 8};
            spec.fill = {0};
            spec.identity = root.string();
            spec.layers.push_back({"array", root.string(), "", "", false});
            return std::make_unique<vcr::Array>(spec, std::make_shared<vcr::MemoryCache>(1 << 20));
        };
        auto a0 = open(fine, 16), a1 = open(coarse, 8);
        const vcr::ElementType u8{'u', 1, false};
        // Scalar views into CZYX chunks, including a nonzero channel chunk.
        // Progressive loads must retain the channel axis in missing-chunk keys.
        {
            const auto packed = path / "packed";
            fs::create_directories(packed);
            for (int c = 0; c < 2; ++c) {
                std::vector<std::uint8_t> bytes(2 * 512);
                for (int channel = 0; channel < 2; ++channel)
                    for (int z = 0; z < 8; ++z)
                        for (int y = 0; y < 8; ++y)
                            for (int x = 0; x < 8; ++x)
                                bytes[channel * 512 + (z * 8 + y) * 8 + x] =
                                    std::uint8_t(50 * (c * 2 + channel) + x + 2 * y + 3 * z);
                std::ofstream out(packed / (std::to_string(c) + ".0.0.0"), std::ios::binary);
                out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
            }
            vcr::ArraySpec spec;
            spec.shape = {4, 8, 8, 8}; spec.chunks = {2, 8, 8, 8};
            spec.fill = {0}; spec.identity = packed.string();
            spec.layers.push_back({"array", packed.string(), "", "", false});
            vcr::Array array(spec, std::make_shared<vcr::MemoryCache>(1 << 20));
            vcr::grid::Level level{&array, u8}; level.channel = 3;
            vcr::grid::Frame frame;
            frame.plane = vcr::grid::Plane{{2.5f, 3, 4}, {1,0,0}, {0,1,0}, {0,0,1}, 1, 1};
            vcr::grid::Request request; request.levels = {level};
            vcr::grid::Pending pending;
            require(vcr::grid::sampleCached(frame, request, &pending).level[0] == vcr::grid::Result::kMissing,
                    "packed channel initially missing");
            vcr::grid::load(pending);
            require(near(vcr::grid::sampleCached(frame, request, nullptr).values[0], 170.5f),
                    "packed nonzero channel after progressive load");
            request.levels[0].channel = 0;
            require(near(vcr::grid::sample(frame, request).values[0], 20.5f), "packed first channel");
            require(vcr::grid::fallbackLevels({level}, 0, 10, 10, 1) == 0, "packed fallback extent");
            request.levels[0].channel = 4;
            bool rejected = false;
            try { vcr::grid::sample(frame, request); } catch (const std::invalid_argument&) { rejected = true; }
            require(rejected, "invalid channel rejected");
        }
        const vcr::grid::Level L0{a0.get(), u8, {1, 1, 1}, {0, 0, 0}};
        // Level-1 voxel i is centred on level-0 voxel 2i + 0.5.
        const vcr::grid::Level L1{a1.get(), u8, {0.5, 0.5, 0.5}, {-0.25, -0.25, -0.25}};
        const auto value = [](float x, float y, float z) { return x + 2 * y + 3 * z; };

        // A z plane at z = 4, x 2..9, y 3..6; layers at z = 4 and z = 5 (normal +z).
        vcr::grid::Plane plane{{2, 3, 4}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, 8, 4};
        vcr::grid::Request request;
        request.levels = {L0};
        request.offsets = {0.0f, 1.0f};
        auto r = vcr::grid::sample(plane, request);
        require(r.width == 8 && r.height == 4 && r.layers == 2 && r.values.size() == 64 && r.level.size() == 32,
                "plane result shape");
        for (int k = 0; k < 2; ++k)  // values layer-major, levels per pixel
            for (int j = 0; j < 4; ++j)
                for (int i = 0; i < 8; ++i) {
                    const std::size_t q = std::size_t(j * 8 + i);
                    require(r.level[q] == 0 && near(r.values[std::size_t(k) * 32 + q], value(2.0f + i, 3.0f + j, 4.0f + k)),
                            "plane layer value");
                }

        // Composite: max over the two layers is the upper one.
        request.composite = vcr::composite::Options{vcr::composite::Method::Max};
        r = vcr::grid::sample(plane, request);
        require(r.values.size() == 32 && near(r.values[9], value(3, 4, 5)), "plane max composite");
        request.composite.reset();

        // Cache-only on a fresh array: missing at level 0, the coarse level supplies
        // nothing either (also not in memory) -> kMissing; after a blocking read of the
        // coarse level, the coarse level supplies, flagged as level 1.
        auto fresh0 = open(fine, 16), fresh1 = open(coarse, 8);
        vcr::grid::Request cached;
        cached.levels = {{fresh0.get(), u8, L0.scale, L0.offset}, {fresh1.get(), u8, L1.scale, L1.offset}};
        cached.cachedOnly = true;
        r = vcr::grid::sample(plane, cached);
        for (std::size_t q = 0; q < 32; ++q)
            require(r.level[q] == vcr::grid::Result::kMissing && std::isnan(r.values[q]), "nothing cached: missing");
        vcr::grid::Request load = cached;
        load.cachedOnly = false;
        load.levels = {cached.levels[1]};
        vcr::grid::sample(plane, load);
        r = vcr::grid::sample(plane, cached);
        for (std::size_t q = 0; q < 32; ++q)
            require(r.level[q] == 1 && near(r.values[q], 200.0f), "coarse level fills while the fine one is missing");
        load.levels = {cached.levels[0]};
        std::vector<std::uint8_t> only(32, 0);
        only[5] = 1;
        load.pixels = only.data();
        vcr::grid::sample(plane, load);  // loads the chunk holding pixel 5 (all of this plane's level-0 chunk)
        r = vcr::grid::sample(plane, cached);
        require(r.level[5] == 0 && near(r.values[5], value(7, 3, 4)), "the loaded fine chunk supplies");

        // Three levels, only the last in memory: points fall through two levels to it,
        // and a masked read over two levels resolves from the second.
        auto first = open(fine, 16), second = open(fine, 16), third = open(coarse, 8);
        third->sample_nearest(std::vector<double>{0, 0, 0}.data(), 1, std::vector<std::uint8_t>(1).data());
        vcr::grid::Request three = cached;
        three.levels = {{first.get(), u8, L0.scale, L0.offset},
                        {second.get(), u8, L0.scale, L0.offset},
                        {third.get(), u8, L1.scale, L1.offset}};
        r = vcr::grid::sample(plane, three);
        for (std::size_t q = 0; q < 32; ++q)
            require(r.level[q] == 2 && near(r.values[q], 200.0f), "third level fills both missing levels");
        three.levels.erase(three.levels.begin());
        three.pixels = only.data();
        r = vcr::grid::sample(plane, three);
        require(r.level[5] == 1 && r.level[4] == vcr::grid::Result::kNone, "masked read across two levels");

        // Pixel mask: other pixels are not sampled.
        vcr::grid::Request masked = request;
        masked.pixels = only.data();
        r = vcr::grid::sample(plane, masked);
        require(r.level[5] == 0 && r.level[4] == vcr::grid::Result::kNone, "pixel mask");

        // A plane leaving the volume: points outside read as fill, as everywhere.
        vcr::grid::Plane edge{{14, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, 4, 1};
        request.offsets = {0.0f};
        r = vcr::grid::sample(edge, request);
        require(r.level[1] == 0 && near(r.values[1], value(15, 0, 0)) && r.level[3] == 0 && r.values[3] == 0.0f,
                "outside the volume reads as fill");
        // Linear sampling there matches Array::sample_linear, fill neighbours included.
        request.order = 1;
        vcr::grid::Plane between{{14.5f, 3.25f, 4.5f}, {0.5f, 0, 0}, {0, 0.5f, 0}, {0, 0, 1}, 6, 3};
        r = vcr::grid::sample(between, request);
        for (int j = 0; j < 3; ++j)
            for (int i = 0; i < 6; ++i) {
                const double at[3]{4.5, 3.25 + 0.5 * j, 14.5 + 0.5 * i};
                float expected = 0;
                a0->sample_linear(at, 1, u8, false, &expected);
                require(near(r.values[std::size_t(j * 6 + i)], expected, 1e-3f), "linear matches Array::sample_linear");
            }
        // reportInside: whether a pixel's value read only voxels inside its level's
        // volume, under the request's order, so the fill beyond the edges never passes
        // for data while values inside (zeros included) always do.
        {
            vcr::grid::Request inside;
            inside.levels = {L0};
            inside.reportInside = true;
            inside.order = 0;
            r = vcr::grid::sample(edge, inside);  // x 14..17 on the last voxels
            require(r.inside.size() == 4 && r.inside[0] == 1 && r.inside[1] == 1 && r.inside[2] == 0 && r.inside[3] == 0,
                    "nearest: inside up to the last voxel");
            inside.order = 1;
            r = vcr::grid::sample(between, inside);  // x 14.5, 15, 15.5, ...: linear reads x and x + 1
            require(r.inside[0] == 1 && r.inside[1] == 1 && r.inside[2] == 0 && r.inside[6] == 1,
                    "linear: inside while both neighbours are");
            // In-volume zeros count: value(0, 0, 0) is 0.
            vcr::grid::Plane origin{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, 1, 1};
            r = vcr::grid::sample(origin, inside);
            require(r.values[0] == 0.0f && r.inside[0] == 1, "an in-volume zero is inside");
            // A coarser level's footprint: level-0 z = 15 is level-1 index 7.25 of 8.
            // Linear reads index 8, beyond that level's edge, though z = 15 is inside the
            // level-0 volume; nearest reads index 7, inside.
            vcr::grid::Plane last{{4, 4, 15}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, 3, 3};
            inside.levels = {L1};
            r = vcr::grid::sample(last, inside);
            for (std::size_t q = 0; q < 9; ++q)
                require(r.inside[q] == 0, "linear at the coarse level's last slice reads padding");
            inside.order = 0;
            r = vcr::grid::sample(last, inside);
            for (std::size_t q = 0; q < 9; ++q)
                require(r.inside[q] == 1, "nearest there reads its last voxel");
            inside.order = 1;
            last.origin = {4, 4, 14};  // index 6.75: 6 and 7
            r = vcr::grid::sample(last, inside);
            require(r.inside[4] == 1, "linear one slice in stays inside");
            // A slab is inside only when every layer is: a Mean over z = -1, 0, 1 at the
            // first slice takes in fill, one over z = 0, 1, 2 does not.
            inside.levels = {L0};
            inside.order = 0;
            inside.composite = vcr::composite::Options{vcr::composite::Method::Mean};
            inside.offsets = {-1.0f, 0.0f, 1.0f};
            vcr::grid::Plane first{{4, 4, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, 1, 1};
            r = vcr::grid::sample(first, inside);
            require(r.inside[0] == 0, "a slab reaching outside is not inside");
            inside.offsets = {0.0f, 1.0f, 2.0f};
            r = vcr::grid::sample(first, inside);
            require(r.inside[0] == 1 && near(r.values[0], value(4, 4, 1)), "an inward slab is inside");
            // Missing pixels are not inside; without the flag nothing is reported.
            auto none = open(fine, 16);
            vcr::grid::Request missing;
            missing.levels = {{none.get(), u8, L0.scale, L0.offset}};
            missing.cachedOnly = true;
            missing.reportInside = true;
            r = vcr::grid::sample(origin, missing);
            require(r.level[0] == vcr::grid::Result::kMissing && r.inside[0] == 0, "a missing pixel is not inside");
            require(vcr::grid::sample(origin, request).inside.empty(), "inside only when asked");
        }
        // A general level map (as from a rotated registration):
        // index (z, y, x) = (p.x + 0.25, 0.5 p.y + 0.5 p.z + 1, p.z - 0.5).
        {
            vcr::grid::Request general;
            general.levels = {{a0.get(), u8, {}, {0.25, 1, -0.5}, std::array<double, 9>{1, 0, 0, 0, 0.5, 0.5, 0, 0, 1}}};
            general.offsets = {0.0f, 1.5f};
            r = vcr::grid::sample(between, general);
            for (int k = 0; k < 2; ++k)
                for (int j = 0; j < 3; ++j)
                    for (int i = 0; i < 6; ++i) {
                        const double x = 14.5 + 0.5 * i, y = 3.25 + 0.5 * j, z = 4.5 + 1.5 * k;
                        const double at[3]{x + 0.25, 0.5 * y + 0.5 * z + 1, z - 0.5};
                        float expected = 0;
                        a0->sample_linear(at, 1, u8, false, &expected);
                        require(near(r.values[std::size_t(k * 18 + j * 6 + i)], expected, 1e-3f),
                                "a general level map matches Array::sample_linear");
                    }
        }
        // A pixel whose layers come from two levels reports the second; a missing layer wins.
        auto partial0 = open(fine, 16), partial1 = open(coarse, 8);
        partial0->chunk({0, 0, 0});  // z 0..7 at level 0 in memory
        partial1->chunk({0, 0, 0});
        vcr::grid::Request mixed;
        mixed.levels = {{partial0.get(), u8, L0.scale, L0.offset}, {partial1.get(), u8, L1.scale, L1.offset}};
        mixed.cachedOnly = true;
        mixed.offsets = {0.0f, 6.0f};  // z 2 and z 8: level 0, then only level 1 holds it
        vcr::grid::Plane corner{{1, 1, 2}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, 2, 1};
        r = vcr::grid::sample(corner, mixed);
        require(r.level[0] == 1 && near(r.values[0], value(1, 1, 2)) && near(r.values[2], 200.0f), "levels mix per layer");
        mixed.levels.pop_back();
        r = vcr::grid::sample(corner, mixed);
        require(r.level[0] == vcr::grid::Result::kMissing && near(r.values[0], value(1, 1, 2)), "a missing layer wins");

        // Along a surface: the flat grid lies at z = 10 with x = 2c, y = 3r; sampled
        // linearly between voxels, and one layer down the normal.
        auto xyz = flatGrid(4, 6);
        vcr::grid::Surface surface({xyz.data(), 4, 6, 18}, {vcr::grid::Interpolation::Bicubic});
        const vcr::grid::Raster raster{0.5, 0.5, 0.25, 0.25, 8, 8};
        request.offsets = {0.0f, 1.0f};
        r = vcr::grid::sample(surface, raster, request);
        std::vector<float> pts(64 * 3), nrm(64 * 3);
        surface.resample(raster, pts.data(), nrm.data());
        for (std::size_t q = 0; q < 64; ++q) {
            const double at[3]{pts[q * 3 + 2], pts[q * 3 + 1], pts[q * 3]};
            float expected = 0;
            a0->sample_linear(at, 1, u8, false, &expected);
            require(r.level[q] == 0 && near(r.values[q], expected, 1e-3f), "surface value");
            const double below[3]{pts[q * 3 + 2] + nrm[q * 3 + 2], pts[q * 3 + 1] + nrm[q * 3 + 1],
                                  pts[q * 3] + nrm[q * 3]};
            a0->sample_linear(below, 1, u8, false, &expected);
            require(near(r.values[64 + q], expected, 1e-3f), "surface layer along the normal");
        }

        // Views: level choice by zoom, magnification over a surface raster.
        {
            const auto e1 = vcr::grid::voxelExtent(L1);
            require(e1 == std::array<double, 3>{2, 2, 2}, "level 1 voxels span two working voxels");
            const vcr::grid::Level sheared{a0.get(), u8, {}, {0, 0, 0}, std::array<double, 9>{0, 0, 0.5, 0, 0.5, 0, 0.5, 0, 0}};
            require(vcr::grid::voxelExtent(sheared) == std::array<double, 3>{2, 2, 2}, "extent of a general level map");
            const std::vector<vcr::grid::Level> both{L0, L1}, onlyCoarse{vcr::grid::Level{}, L1};
            require(vcr::grid::levelForView(both, 1.0f) == 0 && vcr::grid::levelForView(both, 0.25f) == 1 &&
                        vcr::grid::levelForView(both, 8.0f) == 0 && vcr::grid::levelForView(both, NAN) == 0,
                    "level for a view's zoom");
            require(vcr::grid::levelForView(onlyCoarse, 1.0f) == 1, "absent levels are skipped");
            // A 16-pixel view at 1 px/voxel spans 16 voxels: only a level-1 chunk (16) covers it.
            require(vcr::grid::fallbackLevels(both, 0, 16, 16, 1.0f) == 1 &&
                        vcr::grid::fallbackLevels(both, 0, 16, 16, 4.0f) == 0 &&
                        vcr::grid::fallbackLevels(both, 0, 16, 16, 1.0f, 0) == 0,
                    "fallback levels up to one spanning the view");
            // Vertices every 2 voxels in x and 3 in y; 4 pixels per vertex: x is the most
            // magnified direction, 2 pixels per voxel.
            auto grid = flatGrid(4, 6);
            const vcr::grid::Surface flat({grid.data(), 4, 6, 18});
            require(near(vcr::grid::pixelsPerVoxel(flat, {0.5, 0.5, 0.25, 0.25, 8, 8}), 2.0f), "pixels per voxel");
            require(vcr::grid::pixelsPerVoxel(flat, {50, 50, 0.25, 0.25, 8, 8}) == 0.0f, "no surface under the view");
        }

        // Progressive frames: drawn from the caches alone; the reads they ask for complete them.
        {
            auto p0 = open(fine, 16), p1 = open(coarse, 8);
            vcr::grid::Frame frame;
            frame.plane = plane;
            vcr::grid::Request view;
            view.levels = {{p0.get(), u8, L0.scale, L0.offset}, {p1.get(), u8, L1.scale, L1.offset}};
            vcr::grid::Pending pending;
            r = vcr::grid::sampleCached(frame, view, &pending);
            for (std::size_t q = 0; q < 32; ++q)
                require(r.level[q] == vcr::grid::Result::kMissing, "an uncached frame is missing everywhere");
            require(p0->stats().disk_hits == 0 && pending.coarse.size() == 1 && pending.target.size() == 1,
                    "the frame read nothing and asks for a preview and its level");
            require(r.missingChunks.size() == 2 && !r.missingChunks[0].empty() &&
                        pending.target[0].chunks == r.missingChunks[0] && pending.coarse[0].chunks == r.missingChunks[1],
                    "a CPU frame names the chunks its reads fetch");
            // Cancelled: no chunk read starts, in either part or in a blocking sample.
            const std::atomic<bool> cancelled{true};
            int parts = 0;
            vcr::grid::load(pending, [&] { ++parts; return true; }, &cancelled);
            require(parts == 1 && p0->stats().disk_hits == 0 && p1->stats().disk_hits == 0, "a cancelled load reads nothing");
            vcr::grid::Request blocking = view;
            blocking.cancel = &cancelled;
            bool threw = false;
            try { vcr::grid::sample(frame, blocking); } catch (const vcr::Cancelled&) { threw = true; }
            require(threw && p0->stats().disk_hits == 0, "a cancelled blocking sample throws Cancelled");
            parts = 0;
            require(vcr::grid::load(pending, [&] { ++parts; return false; }).empty() && parts == 1, "load stops when told");
            vcr::grid::Pending rest;
            r = vcr::grid::sampleCached(frame, view, &rest);
            for (std::size_t q = 0; q < 32; ++q)
                require(r.level[q] == 1 && near(r.values[q], 200.0f), "the preview fills the frame");
            require(rest.coarse.empty() && rest.target.size() == 1, "only the view's level is still asked for");
            const auto readsBefore = p0->stats().disk_hits.load();
            vcr::grid::load(rest);
            require(p0->stats().disk_hits.load() - readsBefore == rest.target[0].chunks.size(), "each lacking chunk is read once");
            vcr::grid::Pending none;
            r = vcr::grid::sampleCached(frame, view, &none);
            require(none.empty() && r.level[9] == 0 && near(r.values[9], value(3, 4, 4)), "the loaded frame is complete");
            // A surface frame keeps its surface alive.
            auto xyz = flatGrid(4, 6);
            vcr::grid::Frame along;
            along.surface = vcr::grid::Surface::snapshot({xyz.data(), 4, 6, 18});
            along.raster = {0.5, 0.5, 0.25, 0.25, 8, 8};
            xyz.assign(xyz.size(), NAN);
            vcr::grid::Pending more;
            vcr::grid::sampleCached(along, view, &more);
            vcr::grid::load(more);
            r = vcr::grid::sampleCached(along, view, nullptr);
            require(r.level[0] == 0 && near(r.values[0], value(1, 1.5f, 10), 1e-3f), "a surface frame completes too");
        }

        // Rows of eight or more pixels may be sampled eight pixels at a time; narrower
        // rasters are sampled one by one. Both give the same bits. A tilted plane through
        // and beside the volume with two holes, so groups of eight lie inside one chunk,
        // across chunks, outside the volume and over points that are not there; 21 columns,
        // so each row's last group overlaps the one before it.
        {
            const int W = 21, H = 24, strip = 7;
            const float origin[3]{3.3f, 1.2f, 2.1f}, dx[3]{0.8f, 0.6f, 0}, dy[3]{-0.36f, 0.48f, 0.8f}, normal[3]{0.48f, -0.64f, 0.6f};
            std::vector<float> at(std::size_t(W * H * 3)), normals(at.size());
            for (int j = 0; j < H; ++j)
                for (int i = 0; i < W; ++i)
                    for (int b = 0; b < 3; ++b) {
                        at[std::size_t((j * W + i) * 3 + b)] = origin[b] + dx[b] * float(i) + dy[b] * float(j);
                        normals[std::size_t((j * W + i) * 3 + b)] = normal[b];
                    }
            at[std::size_t((3 * W + 5) * 3)] = NAN;
            at[std::size_t((9 * W + 20) * 3 + 2)] = NAN;
            vcr::grid::Request request;
            request.levels = {L0};
            request.offsets = {-2.75f, -1.0f, 0.0f, 0.5f, 2.25f};
            const std::size_t layers = request.offsets.size();
            const auto wide = vcr::grid::sample(vcr::grid::Points{at.data(), normals.data(), W, H}, request);
            require(wide.layers == int(layers) && wide.values.size() == layers * W * H, "wide raster result shape");
            std::size_t inside = 0;
            for (const float v : wide.values)
                inside += v > 0;
            require(inside > 1000, "the wide raster samples inside the volume");
            for (int s = 0; s < W / strip; ++s) {
                std::vector<float> a(std::size_t(strip * H * 3)), n(a.size());
                for (int j = 0; j < H; ++j) {
                    std::memcpy(&a[std::size_t(j * strip * 3)], &at[std::size_t((j * W + s * strip) * 3)], strip * 3 * sizeof(float));
                    std::memcpy(&n[std::size_t(j * strip * 3)], &normals[std::size_t((j * W + s * strip) * 3)], strip * 3 * sizeof(float));
                }
                const auto narrow = vcr::grid::sample(vcr::grid::Points{a.data(), n.data(), strip, H}, request);
                for (int j = 0; j < H; ++j) {
                    for (std::size_t k = 0; k < layers; ++k)
                        require(std::memcmp(&narrow.values[k * strip * H + std::size_t(j * strip)],
                                            &wide.values[k * W * H + std::size_t(j * W + s * strip)], strip * sizeof(float)) == 0,
                                "pixels sampled eight at a time have the bits they have one by one");
                    require(std::memcmp(&narrow.level[std::size_t(j * strip)], &wide.level[std::size_t(j * W + s * strip)], strip) == 0,
                            "pixels sampled eight at a time report the level they report one by one");
                }
            }
            // reportInside keeps the eight-at-a-time path: values and levels are the bits
            // they are without it, and each pixel's inside flag is the one it gets one by one
            // (in-volume pixels, fill beyond the edges and the two holes all occur).
            {
                vcr::grid::Request reported = request;
                reported.reportInside = true;
                const auto wideIn = vcr::grid::sample(vcr::grid::Points{at.data(), normals.data(), W, H}, reported);
                require(wideIn.values.size() == wide.values.size() &&
                            std::memcmp(wideIn.values.data(), wide.values.data(), wide.values.size() * sizeof(float)) == 0 &&
                            wideIn.level == wide.level,
                        "reportInside leaves values and levels unchanged");
                std::size_t in = 0, out = 0;
                for (const auto f : wideIn.inside)
                    (f ? in : out) += 1;
                require(in > 100 && out > 10, "the wide raster has pixels inside and outside");
                for (int s = 0; s < W / strip; ++s) {
                    std::vector<float> a(std::size_t(strip * H * 3)), n(a.size());
                    for (int j = 0; j < H; ++j) {
                        std::memcpy(&a[std::size_t(j * strip * 3)], &at[std::size_t((j * W + s * strip) * 3)], strip * 3 * sizeof(float));
                        std::memcpy(&n[std::size_t(j * strip * 3)], &normals[std::size_t((j * W + s * strip) * 3)], strip * 3 * sizeof(float));
                    }
                    const auto narrow = vcr::grid::sample(vcr::grid::Points{a.data(), n.data(), strip, H}, reported);
                    for (int j = 0; j < H; ++j)
                        require(std::memcmp(&narrow.inside[std::size_t(j * strip)], &wideIn.inside[std::size_t(j * W + s * strip)], strip) == 0,
                                "pixels sampled eight at a time report the inside flag they report one by one");
                }
            }
            // A pixel mask: the pixels it keeps are unchanged, the others are not sampled.
            std::vector<std::uint8_t> mask(std::size_t(W * H));
            for (std::size_t q = 0; q < mask.size(); ++q)
                mask[q] = q % 3 != 0 && q / std::size_t(W) != 7;
            request.pixels = mask.data();
            const auto masked = vcr::grid::sample(vcr::grid::Points{at.data(), normals.data(), W, H}, request);
            for (std::size_t q = 0; q < mask.size(); ++q) {
                require(masked.level[q] == (mask[q] ? wide.level[q] : vcr::grid::Result::kNone), "a masked raster's levels");
                for (std::size_t k = 0; k < layers; ++k)
                    require(mask[q] ? std::memcmp(&masked.values[k * W * H + q], &wide.values[k * W * H + q], sizeof(float)) == 0
                                    : std::isnan(masked.values[k * W * H + q]),
                            "a masked raster's values");
            }
            // Pixels the mask leaves out read no chunk: one column kept in the wide raster
            // reads what that column reads as a raster one pixel wide.
            auto kept = open(fine, 16), column = open(fine, 16);
            std::vector<float> a(std::size_t(H * 3)), n(a.size());
            for (int j = 0; j < H; ++j) {
                std::memcpy(&a[std::size_t(j * 3)], &at[std::size_t((j * W + 3) * 3)], 3 * sizeof(float));
                std::memcpy(&n[std::size_t(j * 3)], &normals[std::size_t((j * W + 3) * 3)], 3 * sizeof(float));
            }
            for (std::size_t q = 0; q < mask.size(); ++q)
                mask[q] = q % std::size_t(W) == 3;
            request.levels = {{kept.get(), u8, L0.scale, L0.offset}};
            vcr::grid::sample(vcr::grid::Points{at.data(), normals.data(), W, H}, request);
            request.levels = {{column.get(), u8, L0.scale, L0.offset}};
            request.pixels = nullptr;
            vcr::grid::sample(vcr::grid::Points{a.data(), n.data(), 1, H}, request);
            require(column->stats().disk_hits.load() > 0 && kept->stats().disk_hits.load() == column->stats().disk_hits.load(),
                    "pixels a mask leaves out read no chunk");
        }

        // The same on random voxels and points, against each column sampled alone (one pixel
        // wide, so one by one). Rows of 8 to 71 pixels, so groups overlap and the last tile is
        // narrower than eight; 37^3 voxels in chunks of 8^3, so the last chunks are partly
        // outside the volume; points inside, outside, near chunk borders and the volume's far
        // edge, on grid planes, NaN, infinite or far away; unit and non-unit level maps, with
        // and without normals; with reportInside, the inside flags too.
        {
            constexpr int n = 37;
            const auto noisy = path / "noisy";
            fs::create_directories(noisy);
            std::uint32_t seed = 12345;
            const auto next = [&seed] { return (seed = seed * 1664525u + 1013904223u) >> 8; };
            const auto uniform = [&](float lo, float hi) { return lo + (hi - lo) * float(next() % 65536) / 65535.0f; };
            for (int cz = 0; cz < (n + 7) / 8; ++cz)
                for (int cy = 0; cy < (n + 7) / 8; ++cy)
                    for (int cx = 0; cx < (n + 7) / 8; ++cx) {
                        std::vector<std::uint8_t> chunk(512);
                        for (auto& v : chunk)
                            v = std::uint8_t(next());
                        std::ofstream o(noisy / (std::to_string(cz) + "." + std::to_string(cy) + "." + std::to_string(cx)),
                                        std::ios::binary);
                        o.write(reinterpret_cast<const char*>(chunk.data()), 512);
                    }
            vcr::ArraySpec spec;
            spec.shape = {n, n, n};
            spec.chunks = {8, 8, 8};
            spec.fill = {7};
            spec.identity = noisy.string();
            spec.layers.push_back({"array", noisy.string(), "", "", false});
            vcr::Array volume(spec, std::make_shared<vcr::MemoryCache>(1 << 20));
            const float special[]{NAN, INFINITY, -INFINITY, 1e9f, -1e9f, 2147483648.0f};
            const auto coordinate = [&](float extent) {
                switch (next() % 8) {
                case 0: return float(int(next() % (n + 4)) - 2);                        // on a grid plane
                case 1: return 8.0f * float(next() % 5) + uniform(-1.0f, 1.0f);           // near a chunk border
                case 2: return extent - uniform(0.0f, 2.0f);                              // near the far edge
                case 3: return next() % 4 ? uniform(-3.0f, 0.5f) : special[next() % 6];   // below the volume, or bad
                default: return uniform(-2.0f, extent + 2.0f);
                }
            };
            std::size_t inside = 0, flagged[2]{};
            for (const auto& [scale, offset] : {std::pair{std::array<double, 3>{1, 1, 1}, std::array<double, 3>{0, 0, 0}},
                                                std::pair{std::array<double, 3>{0.5, 0.75, 1.25}, std::array<double, 3>{-1.5, 0.25, 2}}})
                for (const int W : {8, 9, 15, 16, 17, 23, 71}) {
                    const int H = 5;
                    std::vector<float> at(std::size_t(W * H * 3)), normals(at.size());
                    for (std::size_t q = 0; q < at.size(); q += 3)
                        for (int b = 0; b < 3; ++b) {
                            // XYZ points: the level index along ZYX axis 2 - b is scale * p + offset.
                            const double s = scale[std::size_t(2 - b)], o = offset[std::size_t(2 - b)];
                            at[q + std::size_t(b)] = float((coordinate(float(n)) - o) / s);
                            normals[q + std::size_t(b)] = next() % 64 ? uniform(-1.0f, 1.0f) : NAN;
                        }
                    vcr::grid::Request request;
                    request.levels = {{&volume, u8, scale, offset}};
                    for (const int mode : {0, 1, 2, 3}) {
                        const bool layered = mode < 2, reported = mode % 2 == 1;
                        request.offsets = layered ? std::vector<float>{-2.5f, -1.0f, 0.0f, 0.75f, 3.0f} : std::vector<float>{0.0f};
                        request.reportInside = reported;
                        const float* nrm = layered ? normals.data() : nullptr;
                        const std::size_t layers = request.offsets.size();
                        const auto wide = vcr::grid::sample(vcr::grid::Points{at.data(), nrm, W, H}, request);
                        for (const float v : wide.values)
                            inside += std::isfinite(v) && v != 7.0f;
                        for (const auto f : wide.inside)
                            flagged[f != 0] += 1;
                        for (int i = 0; i < W; ++i) {
                            std::vector<float> a(std::size_t(H * 3)), d(a.size());
                            for (int j = 0; j < H; ++j) {
                                std::memcpy(&a[std::size_t(j * 3)], &at[std::size_t((j * W + i) * 3)], 3 * sizeof(float));
                                std::memcpy(&d[std::size_t(j * 3)], &normals[std::size_t((j * W + i) * 3)], 3 * sizeof(float));
                            }
                            const auto one = vcr::grid::sample(vcr::grid::Points{a.data(), layered ? d.data() : nullptr, 1, H}, request);
                            for (int j = 0; j < H; ++j) {
                                for (std::size_t k = 0; k < layers; ++k)
                                    require(std::memcmp(&one.values[k * H + std::size_t(j)],
                                                        &wide.values[k * W * H + std::size_t(j * W + i)], sizeof(float)) == 0,
                                            "random rows sampled eight at a time have the bits they have one by one");
                                require(one.level[std::size_t(j)] == wide.level[std::size_t(j * W + i)],
                                        "random rows sampled eight at a time report the level they report one by one");
                                require(one.inside.size() == (reported ? std::size_t(H) : 0) &&
                                            wide.inside.size() == (reported ? std::size_t(W * H) : 0) &&
                                            (!reported || one.inside[std::size_t(j)] == wide.inside[std::size_t(j * W + i)]),
                                        "random rows sampled eight at a time report the inside flag they report one by one");
                            }
                        }
                    }
                }
            require(inside > 5000, "the random rows sample inside the volume");
            require(flagged[0] > 500 && flagged[1] > 500, "the random rows have pixels inside and outside");

            // A raster against each of its columns sampled alone, pixels a mask leaves out
            // unsampled. xyz and normals are W x H points; `wide` sampled them (or their plane).
            const auto columns = [&](const vcr::grid::Result& wide, const std::vector<float>& xyz, const std::vector<float>& dirs,
                                     int W, int H, vcr::grid::Request request, const std::vector<std::uint8_t>& mask,
                                     const std::string& what) {
                const std::size_t layers = request.offsets.size();
                request.pixels = nullptr;
                for (int i = 0; i < W; ++i) {
                    std::vector<float> a(std::size_t(H * 3)), d(a.size());
                    for (int j = 0; j < H; ++j) {
                        std::memcpy(&a[std::size_t(j * 3)], &xyz[std::size_t((j * W + i) * 3)], 3 * sizeof(float));
                        std::memcpy(&d[std::size_t(j * 3)], &dirs[std::size_t((j * W + i) * 3)], 3 * sizeof(float));
                    }
                    const auto one = vcr::grid::sample(vcr::grid::Points{a.data(), d.data(), 1, H}, request);
                    for (int j = 0; j < H; ++j) {
                        const std::size_t q = std::size_t(j * W + i);
                        const bool kept = mask.empty() || mask[q];
                        for (std::size_t k = 0; k < layers; ++k)
                            require(kept ? std::memcmp(&one.values[k * H + std::size_t(j)], &wide.values[k * W * H + q], sizeof(float)) == 0
                                         : std::isnan(wide.values[k * W * H + q]),
                                    what + " has the bits its columns have alone");
                        require(wide.level[q] == (kept ? one.level[std::size_t(j)] : vcr::grid::Result::kNone),
                                what + " reports the levels its columns report alone");
                        require(!kept || one.inside[std::size_t(j)] == wide.inside[q], what + " reports the inside flags its columns report alone");
                    }
                }
            };

            // Axis-aligned slices on a whole voxel of the level (xy, xz and yz planes), where no
            // pixel has a full trilinear cell, with layers on and off whole voxels; as planes and
            // as prepared points, every pixel and one column per 64-column tile. Coordinates are
            // multiples of 1/4, so the indices are exact whichever way they are computed.
            for (const auto& [scale, offset] : {std::pair{std::array<double, 3>{1, 1, 1}, std::array<double, 3>{0, 0, 0}},
                                                std::pair{std::array<double, 3>{0.5, 0.75, 1.25}, std::array<double, 3>{-1.5, 0.25, 2}}})
                for (int axis = 0; axis < 3; ++axis) {
                    constexpr int W = 71, H = 9;
                    const int u = (axis + 1) % 3, v = (axis + 2) % 3, a = 2 - axis;
                    float whole = 10;  // XYZ coordinate `axis` of the slice: a whole index of the level
                    while (scale[std::size_t(a)] * whole + offset[std::size_t(a)] != std::floor(scale[std::size_t(a)] * whole + offset[std::size_t(a)]))
                        ++whole;
                    vcr::grid::Plane plane;
                    plane.origin[std::size_t(axis)] = whole;
                    plane.origin[std::size_t(u)] = 0.25f;
                    plane.origin[std::size_t(v)] = 1.75f;
                    plane.dx[std::size_t(u)] = 0.5f;
                    plane.dy[std::size_t(v)] = 0.25f;
                    plane.normal[std::size_t(axis)] = 1;
                    plane.width = W;
                    plane.height = H;
                    std::vector<float> xyz(std::size_t(W * H * 3)), dirs(xyz.size());
                    for (int j = 0; j < H; ++j)
                        for (int i = 0; i < W; ++i)
                            for (std::size_t b = 0; b < 3; ++b) {
                                xyz[std::size_t((j * W + i) * 3) + b] = plane.origin[b] + plane.dy[b] * float(j) + plane.dx[b] * float(i);
                                dirs[std::size_t((j * W + i) * 3) + b] = plane.normal[b];
                            }
                    std::vector<std::uint8_t> sparse(std::size_t(W * H));
                    for (std::size_t q = 0; q < sparse.size(); ++q)
                        sparse[q] = q % std::size_t(W) % 64 == 0;
                    vcr::grid::Request request;
                    request.levels = {{&volume, u8, scale, offset}};
                    request.reportInside = true;
                    for (const auto& offsets : {std::vector<float>{0.0f}, std::vector<float>{-1.0f, 0.0f, 0.5f, 2.0f}})
                        for (const bool masked : {false, true}) {
                            request.offsets = offsets;
                            request.pixels = masked ? sparse.data() : nullptr;
                            const auto kept = masked ? sparse : std::vector<std::uint8_t>{};
                            const std::string what = "a slice on a whole voxel (axis " + std::to_string(axis) + ")";
                            columns(vcr::grid::sample(plane, request), xyz, dirs, W, H, request, kept, what + " as a plane");
                            columns(vcr::grid::sample(vcr::grid::Points{xyz.data(), dirs.data(), W, H}, request), xyz, dirs, W, H,
                                    request, kept, what + " as points");
                        }
                }

            // A tile whose first row's cells straddle a chunk border in y (index 7.5 in chunks of
            // 8) and whose other rows lie inside one chunk, off the grid on every axis: the first
            // row comes back from the batched path and must not stop it for the rows after.
            {
                constexpr int W = 64, H = 64;
                std::vector<float> xyz(std::size_t(W * H * 3)), dirs(xyz.size(), 0.0f);
                for (int j = 0; j < H; ++j)
                    for (int i = 0; i < W; ++i) {
                        float* p = &xyz[std::size_t((j * W + i) * 3)];
                        p[0] = 0.1f * (float(i) + 0.5f);
                        p[1] = j ? 0.1f * (float(j) + 0.5f) : 7.5f;
                        p[2] = 3.3f;
                    }
                vcr::grid::Request request;
                request.levels = {{&volume, u8, {1, 1, 1}, {0, 0, 0}}};
                request.reportInside = true;
                columns(vcr::grid::sample(vcr::grid::Points{xyz.data(), nullptr, W, H}, request), xyz, dirs, W, H, request, {},
                        "a tile below a chunk-border row");
            }
        }

        // A cache-only frame during which the fine level's chunks reach the cache: each
        // pixel's value must come from the level the frame reports for it. Nine pixels in
        // a row, so the row's last group of eight overlaps the first by seven. The coarse
        // array's cache takes an injected clock, which it reads on every lookup; the
        // frame's first lookup there (pixel 0 falling back to the coarse level) loads all
        // fine chunks. Pixel 1 comes after that and still reads coarse, because the
        // sampler's recent-chunk slots hold its chunk as "not cached". Pixel 2's cell
        // crosses a chunk border on every axis, so it is sampled one voxel at a time on
        // either path and touches eight other chunks, which pushes that entry out of the
        // eight slots, so
        // pixels 3 to 8 read fine, and a second visit to pixel 1 would too: with AVX2 or on
        // arm64 the row's last group must not make that visit. Elsewhere only the scalar
        // path is checked.
        {
            const auto small = path / "small";  // 16^3 in chunks of 4^3, value = x + 2y + 3z
            fs::create_directories(small);
            for (int cz = 0; cz < 4; ++cz)
                for (int cy = 0; cy < 4; ++cy)
                    for (int cx = 0; cx < 4; ++cx) {
                        std::vector<std::uint8_t> chunk(64);
                        for (int z = 0; z < 4; ++z)
                            for (int y = 0; y < 4; ++y)
                                for (int x = 0; x < 4; ++x)
                                    chunk[std::size_t((z * 4 + y) * 4 + x)] =
                                        std::uint8_t((cx * 4 + x) + 2 * (cy * 4 + y) + 3 * (cz * 4 + z));
                        std::ofstream o(small / (std::to_string(cz) + "." + std::to_string(cy) + "." + std::to_string(cx)),
                                        std::ios::binary);
                        o.write(reinterpret_cast<const char*>(chunk.data()), 64);
                    }
            vcr::ArraySpec spec;
            spec.shape = {16, 16, 16};
            spec.chunks = {4, 4, 4};
            spec.fill = {0};
            spec.identity = small.string();
            spec.layers.push_back({"array", small.string(), "", "", false});
            vcr::Array fineLevel(spec, std::make_shared<vcr::MemoryCache>(1 << 20));
            std::atomic<bool> armed{false};
            vcr::MemoryCache::AutoOptions options;
            options.available = [] { return std::uint64_t{1} << 30; };
            options.now = [&] {
                if (armed.exchange(false))
                    for (std::int64_t cz = 0; cz < 4; ++cz)
                        for (std::int64_t cy = 0; cy < 4; ++cy)
                            for (std::int64_t cx = 0; cx < 4; ++cx)
                                fineLevel.chunk({cz, cy, cx});
                return std::chrono::steady_clock::now();
            };
            spec.shape = {8, 8, 8};
            spec.chunks = {8, 8, 8};
            spec.identity = coarse.string() + "#clock";
            spec.layers = {{"array", coarse.string(), "", "", false}};
            vcr::Array coarseLevel(spec, std::make_shared<vcr::MemoryCache>(options, 1, false));
            coarseLevel.chunk({0, 0, 0});  // the coarse level is in memory, the fine level is not
            const float at[9][3]{{1.5f, 1.5f, 1.5f},  {1.25f, 1.5f, 1.5f}, {7.5f, 7.5f, 7.5f},
                                 {2.25f, 1.5f, 1.5f}, {1.5f, 2.25f, 1.5f}, {1.5f, 1.5f, 2.25f},
                                 {2.5f, 2.5f, 1.5f},  {1.5f, 2.5f, 2.5f},  {2.75f, 1.25f, 2.5f}};
            vcr::grid::Request arriving;
            arriving.levels = {{&fineLevel, u8, L0.scale, L0.offset}, {&coarseLevel, u8, L1.scale, L1.offset}};
            arriving.cachedOnly = true;
            armed = true;
            auto sampled = vcr::grid::sample(vcr::grid::Points{&at[0][0], nullptr, 9, 1}, arriving);
            require(!armed, "the fine chunks were loaded during the frame");
            for (std::size_t q = 0; q < 9; ++q) {
                if (sampled.level[q] == 0)
                    require(near(sampled.values[q], value(at[q][0], at[q][1], at[q][2]), 1e-3f),
                            "a pixel reported at the fine level has the fine value");
                else
                    require(sampled.level[q] == 1 && near(sampled.values[q], 200.0f, 1e-3f),
                            "a pixel reported at the coarse level has the coarse value");
            }
            // This split is what makes the case a test of the second visit. It rests on the
            // sampler's eight recent-chunk slots: if it fails after a change there, pixel 1's
            // entry is no longer pushed out and the points above need redesigning.
            require(sampled.level[0] == 1 && sampled.level[1] == 1 && sampled.level[2] == 0 && sampled.level[8] == 0,
                    "pixels 0 and 1 read coarse; pixels 2 and 8 find the fine chunks cached");
            sampled = vcr::grid::sample(vcr::grid::Points{&at[0][0], nullptr, 9, 1}, arriving);
            for (std::size_t q = 0; q < 9; ++q)
                require(sampled.level[q] == 0 && near(sampled.values[q], value(at[q][0], at[q][1], at[q][2]), 1e-3f),
                        "the next frame is complete at the fine level");
        }

        // Placement maps: scale form when axis aligned, otherwise general.
        const auto scaled = vcr::grid::levelFromMap(*a0, u8, {0, 0, 2, 1, 0, 3, 0, 2, 4, 0, 0, 3});
        require(!scaled.linear && scaled.scale == std::array<double, 3>{2, 3, 4} &&
                    scaled.offset == std::array<double, 3>{1, 2, 3},
                "axis-aligned level map");
        const auto general = vcr::grid::levelFromMap(*a0, u8, {1, 0, 2, 1, 0, 3, 0, 2, 4, 0, 0, 3});
        require(general.linear && (*general.linear)[0] == 1 && (*general.linear)[8] == 0, "general level map");
        bool rejected = false;
        try {
            vcr::grid::levelFromMap(*a0, u8, {NAN, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0});
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        require(rejected, "nonfinite level map");
        std::cout << "Native grid surfaces and sampling passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
