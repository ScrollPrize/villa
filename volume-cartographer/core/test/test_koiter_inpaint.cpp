// SPDX-License-Identifier: MIT OR Apache-2.0
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "vc/core/util/InpaintSurface.hpp"

#include <opencv2/core.hpp>

#include <algorithm>
#include <cmath>
#include <limits>

namespace {

using vc::core::util::inpaintSurfaceHolesKoiter;
using Grid = cv::Mat_<cv::Vec3f>;
const cv::Vec3f gap(-1.f, -1.f, -1.f);

Grid plane(int h = 48, int w = 48)
{
    Grid p(h, w);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            p(y, x) = cv::Vec3f(100.f + 2.f * x, 100.f + 2.f * y, 40.f);
    return p;
}

Grid tiltedPlane(int h = 60, int w = 60, double step = 2.0)
{
    const cv::Vec3d n = cv::normalize(cv::Vec3d(1, 2, 3));
    const cv::Vec3d u = cv::normalize(n.cross(cv::Vec3d(0, 0, 1)));
    const cv::Vec3d v = n.cross(u);
    Grid p(h, w);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const cv::Vec3d q = cv::Vec3d(3000, 3000, 3000) + (y * u + x * v) * step;
            p(y, x) = cv::Vec3f(static_cast<float>(q[0]), static_cast<float>(q[1]), static_cast<float>(q[2]));
        }
    }
    return p;
}

Grid cylinder(int h = 56, int w = 56, double radius = 25.0, double step = 2.0)
{
    Grid p(h, w);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const double theta = (x - w * 0.5) * (step / radius);
            const double X = 500.0 + radius * std::sin(theta);
            const double Y = 500.0 + step * y;
            const double Z = 200.0 + radius * std::cos(theta);
            p(y, x) = cv::Vec3f(static_cast<float>(X), static_cast<float>(Y), static_cast<float>(Z));
        }
    }
    return p;
}

Grid cone(int h = 56, int w = 56, double step = 2.0)
{
    Grid p(h, w);
    const double sin_a = 0.5;
    const double cos_a = std::sqrt(1.0 - sin_a * sin_a);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const double s = 80.0 + step * y;
            const double r = s * sin_a;
            const double theta = (x - w * 0.5) * (step / 55.0);
            const double X = 600.0 + r * std::sin(theta);
            const double Y = 400.0 + s * cos_a;
            const double Z = 300.0 + r * std::cos(theta);
            p(y, x) = cv::Vec3f(static_cast<float>(X), static_cast<float>(Y), static_cast<float>(Z));
        }
    }
    return p;
}

} // namespace

TEST_CASE("Koiter fill recovers tilted plane on square and circular holes")
{
    auto expected = tiltedPlane(56, 56, 2.0);
    auto p = expected.clone();
    int count = 0;
    for (int y = 22; y < 30; ++y) {
        for (int x = 22; x < 30; ++x) {
            p(y, x) = gap;
            ++count;
        }
    }
    CHECK(inpaintSurfaceHolesKoiter(p) == count);
    double max_err = 0.0;
    for (int y = 0; y < p.rows; ++y)
        for (int x = 0; x < p.cols; ++x)
            max_err = std::max(max_err, cv::norm(cv::Vec3d(p(y, x)) - cv::Vec3d(expected(y, x))));
    CHECK(max_err < 1e-3);

    auto expected_c = tiltedPlane(56, 56, 2.0);
    auto pc = expected_c.clone();
    int count_c = 0;
    for (int y = 0; y < pc.rows; ++y) {
        for (int x = 0; x < pc.cols; ++x) {
            if ((y - 28) * (y - 28) + (x - 28) * (x - 28) <= 36) {
                pc(y, x) = gap;
                ++count_c;
            }
        }
    }
    CHECK(inpaintSurfaceHolesKoiter(pc) == count_c);
    double max_err_c = 0.0;
    for (int y = 0; y < pc.rows; ++y)
        for (int x = 0; x < pc.cols; ++x)
            max_err_c = std::max(max_err_c, cv::norm(cv::Vec3d(pc(y, x)) - cv::Vec3d(expected_c(y, x))));
    CHECK(max_err_c < 1e-3);
}

TEST_CASE("Koiter fill reconstructs developable circular cylinder (K=0)")
{
    const Grid expected = cylinder(56, 56, 25.0, 2.0);
    Grid p = expected.clone();
    int count = 0;
    for (int y = 24; y < 32; ++y) {
        for (int x = 24; x < 32; ++x) {
            p(y, x) = gap;
            ++count;
        }
    }
    CHECK(inpaintSurfaceHolesKoiter(p) == count);
    double max_err = 0.0;
    for (int y = 24; y < 32; ++y)
        for (int x = 24; x < 32; ++x)
            max_err = std::max(max_err, cv::norm(cv::Vec3d(p(y, x)) - cv::Vec3d(expected(y, x))));
    CHECK(max_err < 0.05);
}

TEST_CASE("Koiter fill reconstructs developable cone with varying curvature")
{
    const Grid expected = cone(56, 56, 2.0);
    Grid p = expected.clone();
    int count = 0;
    for (int y = 24; y < 32; ++y) {
        for (int x = 24; x < 32; ++x) {
            p(y, x) = gap;
            ++count;
        }
    }
    CHECK(inpaintSurfaceHolesKoiter(p) == count);
    double max_err = 0.0;
    for (int y = 24; y < 32; ++y)
        for (int x = 24; x < 32; ++x)
            max_err = std::max(max_err, cv::norm(cv::Vec3d(p(y, x)) - cv::Vec3d(expected(y, x))));
    CHECK(max_err < 0.1);
}

TEST_CASE("Exterior collar curvature and nonlinear Phase B improve curved shell")
{
    auto p = plane();
    p(22, 22) = gap;
    p(22, 24)[2] += 10.f;
    CHECK(inpaintSurfaceHolesKoiter(p) == 1);
    CHECK(std::fabs(p(22, 22)[2] - 40.f) > 0.1);
    CHECK(p(22, 24)[2] == 50.f);

    const Grid expected = cylinder(56, 56, 22.0, 2.0);
    Grid seed_only = expected.clone();
    Grid full_koiter = expected.clone();
    int count = 0;
    for (int y = 23; y < 33; ++y) {
        for (int x = 23; x < 33; ++x) {
            seed_only(y, x) = gap;
            full_koiter(y, x) = gap;
            ++count;
        }
    }
    CHECK(inpaintSurfaceHolesKoiter(seed_only, 0) == count);
    CHECK(inpaintSurfaceHolesKoiter(full_koiter, 50) == count);
    double sse_seed = 0.0, sse_full = 0.0;
    for (int y = 23; y < 33; ++y) {
        for (int x = 23; x < 33; ++x) {
            const double es = cv::norm(cv::Vec3d(seed_only(y, x)) - cv::Vec3d(expected(y, x)));
            const double ef = cv::norm(cv::Vec3d(full_koiter(y, x)) - cv::Vec3d(expected(y, x)));
            sse_seed += es * es;
            sse_full += ef * ef;
        }
    }
    CHECK(sse_full < sse_seed);
}

TEST_CASE("Concave shape, observed island and NaN on a strided view")
{
    auto storage = plane(72, 80);
    Grid p = storage(cv::Rect(3, 2, 54, 57));
    const Grid expected = storage.clone();
    int count = 0;
    for (int y = 9; y < 27; ++y) {
        for (int x = 11; x < 31; ++x) {
            if ((x < 22 || y < 15) && !(x == 18 && y == 20)) {
                p(y, x) = gap;
                ++count;
            }
        }
    }
    p(43, 43)[1] = std::numeric_limits<float>::quiet_NaN();
    CHECK(inpaintSurfaceHolesKoiter(p) == count + 1);
    CHECK(cv::norm(storage, expected, cv::NORM_INF) < 1e-3);
    CHECK(inpaintSurfaceHolesKoiter(p) == 0);
}

TEST_CASE("Padding, diagonal contact and incomplete margins are preserved")
{
    auto p = plane();
    for (int i = 0; i < 12; ++i) p(i, i) = gap;
    p(6, 25) = gap;
    p(40, 40) = gap; // exactly seven to the bottom and right
    Grid expected = p.clone();
    expected(40, 40) = cv::Vec3f(180.f, 180.f, 40.f);
    CHECK(inpaintSurfaceHolesKoiter(p) == 1);
    CHECK(cv::norm(p, expected, cv::NORM_INF) == 0);
}

TEST_CASE("Do not bridge two holes sharing a seven-node working window")
{
    auto p = plane();
    p(20, 21) = p(27, 28) = gap;
    const Grid expected = p.clone();
    CHECK(inpaintSurfaceHolesKoiter(p) == 0);
    CHECK(cv::norm(p, expected, cv::NORM_INF) == 0);
}

TEST_CASE("Reject a jump atomically while filling an independent component")
{
    auto p = plane();
    p(25, 25) = p(25, 26) = gap;
    p(25, 27)[2] += 45.f;
    const Grid expected = p.clone();
    p(10, 10) = cv::Vec3f(-1.f, 120.f, 40.f);
    CHECK(inpaintSurfaceHolesKoiter(p) == 1);
    CHECK(cv::norm(p, expected, cv::NORM_INF) == 0);
}

TEST_CASE("Collapsed cells, negative anchors, empty input and size limits")
{
    Grid empty;
    CHECK(inpaintSurfaceHolesKoiter(empty) == 0);
    Grid flat(30, 30, cv::Vec3f(6.f, 6.f, 6.f));
    flat(10, 10) = gap;
    CHECK(inpaintSurfaceHolesKoiter(flat) == 0);
    CHECK(flat(10, 10) == gap);
    auto p = plane();
    p(10, 10) = gap;
    p(10, 11)[1] = -1.f;
    CHECK(inpaintSurfaceHolesKoiter(p) == 0);
    CHECK(p(10, 10) == gap);
    for (int iters : {50, 0}) {
        auto q = plane();
        q(20, 19) = q(19, 20); // the filled quad would hold a zero-area face
        q(20, 20) = gap;
        CHECK(inpaintSurfaceHolesKoiter(q, iters) == 0);
        CHECK(q(20, 20) == gap);
    }

    auto big = plane(150, 150);
    big(cv::Rect(10, 10, 80, 76)).setTo(gap);
    big(cv::Rect(10, 101, 113, 1)).setTo(gap);
    const Grid big_expected = big.clone();
    CHECK(inpaintSurfaceHolesKoiter(big) == 0);
    CHECK(cv::norm(big, big_expected, cv::NORM_INF) == 0);
}

TEST_CASE("Excluded mask preserves deliberate exclusions while filling separate gaps")
{
    const Grid expected = plane(45, 45);
    Grid p = expected.clone();
    cv::Mat1b excluded(p.size(), uchar(0));
    for (int y = 23; y <= 25; ++y) {
        for (int x = 31; x <= 33; ++x) {
            p(y, x) = gap;
        }
    }
    p(10, 10) = gap;
    excluded(10, 10) = 255;
    p(34, 10) = gap;
    p(34, 11) = gap;
    excluded(34, 10) = 255;

    CHECK(inpaintSurfaceHolesKoiter(p, 50, excluded) == 9);
    CHECK(p(10, 10) == gap);
    CHECK(p(34, 10) == gap);
    CHECK(p(34, 11) == gap);
    double max_err = 0.0;
    for (int y = 23; y <= 25; ++y)
        for (int x = 31; x <= 33; ++x)
            max_err = std::max(max_err, cv::norm(cv::Vec3d(p(y, x)) - cv::Vec3d(expected(y, x))));
    CHECK(max_err < 1e-3);
}
