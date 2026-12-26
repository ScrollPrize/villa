// Coverage for vc::core::util::ReferenceRayOcclusionCost (#1914): crossing an
// intervening sheet must produce a positive residual and inward Jet derivative,
// while free space and an unoccluded adjacent sheet stay at zero.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "vc/core/util/ReferenceRayOcclusionCost.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

template <std::size_t N>
struct TestJet {
    double a = 0.0;
    std::array<double, N> v{};

    constexpr TestJet() = default;
    constexpr explicit TestJet(double scalar) : a(scalar), v{} {}

    static TestJet Variable(double val, std::size_t idx) {
        TestJet out(val);
        out.v[idx] = 1.0;
        return out;
    }
};

template <std::size_t N>
TestJet<N> operator+(const TestJet<N>& x, const TestJet<N>& y) {
    TestJet<N> r(x.a + y.a);
    for (std::size_t i = 0; i < N; ++i) r.v[i] = x.v[i] + y.v[i];
    return r;
}
template <std::size_t N>
TestJet<N> operator-(const TestJet<N>& x, const TestJet<N>& y) {
    TestJet<N> r(x.a - y.a);
    for (std::size_t i = 0; i < N; ++i) r.v[i] = x.v[i] - y.v[i];
    return r;
}
template <std::size_t N>
TestJet<N> operator-(const TestJet<N>& x) {
    TestJet<N> r(-x.a);
    for (std::size_t i = 0; i < N; ++i) r.v[i] = -x.v[i];
    return r;
}
template <std::size_t N>
TestJet<N> operator*(const TestJet<N>& x, const TestJet<N>& y) {
    TestJet<N> r(x.a * y.a);
    for (std::size_t i = 0; i < N; ++i) r.v[i] = x.a * y.v[i] + x.v[i] * y.a;
    return r;
}
template <std::size_t N>
TestJet<N> operator/(const TestJet<N>& x, const TestJet<N>& y) {
    const double inv = 1.0 / y.a;
    const double inv2 = inv * inv;
    TestJet<N> r(x.a * inv);
    for (std::size_t i = 0; i < N; ++i) r.v[i] = (x.v[i] * y.a - x.a * y.v[i]) * inv2;
    return r;
}
template <std::size_t N>
bool operator<(const TestJet<N>& x, const TestJet<N>& y) { return x.a < y.a; }
template <std::size_t N>
bool operator<=(const TestJet<N>& x, const TestJet<N>& y) { return x.a <= y.a; }
template <std::size_t N>
bool operator>(const TestJet<N>& x, const TestJet<N>& y) { return x.a > y.a; }
template <std::size_t N>
bool operator>=(const TestJet<N>& x, const TestJet<N>& y) { return x.a >= y.a; }

template <std::size_t N>
TestJet<N> sqrt(const TestJet<N>& x) {
    const double s = std::sqrt(x.a);
    const double scale = s > 0.0 ? 0.5 / s : 0.0;
    TestJet<N> r(s);
    for (std::size_t i = 0; i < N; ++i) r.v[i] = scale * x.v[i];
    return r;
}
template <std::size_t N>
TestJet<N> exp(const TestJet<N>& x) {
    const double e = std::exp(x.a);
    TestJet<N> r(e);
    for (std::size_t i = 0; i < N; ++i) r.v[i] = e * x.v[i];
    return r;
}
template <std::size_t N>
TestJet<N> log(const TestJet<N>& x) {
    const double inv = 1.0 / x.a;
    TestJet<N> r(std::log(x.a));
    for (std::size_t i = 0; i < N; ++i) r.v[i] = inv * x.v[i];
    return r;
}

struct SlabGrid {
    int dx = 48, dy = 12, dz = 12;
    std::vector<double> data;

    SlabGrid() : data(static_cast<std::size_t>(dx * dy * dz), 0.0) {}

    void addSheetX(double center_x, double half_width, double peak) {
        for (int z = 0; z < dz; ++z) {
            for (int y = 0; y < dy; ++y) {
                for (int x = 0; x < dx; ++x) {
                    const double u = std::abs(static_cast<double>(x) - center_x) / half_width;
                    if (u < 1.0) {
                        const double val = peak * 0.5 * (1.0 + std::cos(3.14159265358979323846 * u));
                        auto& cell = data[static_cast<std::size_t>((z * dy + y) * dx + x)];
                        cell = std::max(cell, val);
                    }
                }
            }
        }
    }

    bool valid() const noexcept { return !data.empty(); }

    bool sampleOctant(int ix, int iy, int iz, double out8[8]) const noexcept {
        int k = 0;
        for (int oz = 0; oz <= 1; ++oz) {
            for (int oy = 0; oy <= 1; ++oy) {
                for (int ox = 0; ox <= 1; ++ox) {
                    const int cx = std::clamp(ix + ox, 0, dx - 1);
                    const int cy = std::clamp(iy + oy, 0, dy - 1);
                    const int cz = std::clamp(iz + oz, 0, dz - 1);
                    out8[k++] = data[static_cast<std::size_t>((cz * dy + cy) * dx + cx)];
                }
            }
        }
        return true;
    }
};

using RayCost = vc::core::util::ReferenceRayOcclusionCost<SlabGrid>;

}  // namespace

TEST_CASE("ReferenceRayOcclusionCost: crossing slab costs strictly positive while free space costs zero")
{
    SlabGrid grid;
    grid.addSheetX(18.0, 2.5, 220.0);

    const std::array<double, 3> target{6.0, 6.0, 6.0};
    RayCost cost(grid, target, /*threshold=*/100.0, /*weight=*/1.0, /*step=*/0.8, /*max_distance=*/200.0);

    const std::array<double, 3> free_cand{12.0, 6.0, 6.0};
    double free_res = -1.0;
    REQUIRE(cost(free_cand.data(), &free_res));
    CHECK(free_res == doctest::Approx(0.0));

    const std::array<double, 3> crossing_cand{30.0, 6.0, 6.0};
    double crossing_res = 0.0;
    REQUIRE(cost(crossing_cand.data(), &crossing_res));
    REQUIRE(crossing_res > 0.0);
}

TEST_CASE("ReferenceRayOcclusionCost: adjacent sheet incurs zero false penalty while 2-sheet jump is penalized")
{
    SlabGrid grid;
    // Sheet 0 (reference) at x=6, Sheet 1 (true adjacent) at x=16, Sheet 2 (wrong jump) at x=26
    grid.addSheetX(6.0, 2.2, 220.0);
    grid.addSheetX(16.0, 2.2, 220.0);
    grid.addSheetX(26.0, 2.2, 220.0);

    const std::array<double, 3> ref_target{6.0, 6.0, 6.0};
    RayCost cost(grid, ref_target, /*threshold=*/100.0, /*weight=*/1.0, /*step=*/0.75, /*max_distance=*/200.0);

    const std::array<double, 3> adj_cand{16.0, 6.0, 6.0};
    double adj_res = -1.0;
    REQUIRE(cost(adj_cand.data(), &adj_res));
    CHECK(adj_res == doctest::Approx(0.0));

    const std::array<double, 3> jump2_cand{26.0, 6.0, 6.0};
    double jump2_res = 0.0;
    REQUIRE(cost(jump2_cand.data(), &jump2_res));
    REQUIRE(jump2_res > 0.0);
}

TEST_CASE("ReferenceRayOcclusionCost: Jet autodiff Jacobian matches central finite differences")
{
    SlabGrid grid;
    grid.addSheetX(6.0, 2.2, 220.0);
    grid.addSheetX(16.0, 2.2, 220.0);
    grid.addSheetX(26.0, 2.2, 220.0);

    const std::array<double, 3> ref_target{6.15, 5.75, 5.85};
    RayCost cost(grid, ref_target, /*threshold=*/100.0, /*weight=*/1.5, /*step=*/0.8, /*max_distance=*/200.0);

    const std::array<double, 3> cand{23.37, 6.23, 5.61};
    TestJet<3> cand_jet[3] = {
        TestJet<3>::Variable(cand[0], 0),
        TestJet<3>::Variable(cand[1], 1),
        TestJet<3>::Variable(cand[2], 2),
    };
    TestJet<3> res_jet;
    REQUIRE(cost(cand_jet, &res_jet));
    REQUIRE(res_jet.a > 0.0);
    // Outward derivative along +x must be strictly positive so gradient descent pulls back toward x=16.
    CHECK(res_jet.v[0] > 0.0);

    const double h = 1e-6;
    for (std::size_t k = 0; k < 3; ++k) {
        auto cp = cand, cm = cand;
        cp[k] += h;
        cm[k] -= h;
        double rp = 0.0, rm = 0.0;
        cost(cp.data(), &rp);
        cost(cm.data(), &rm);
        const double fd = (rp - rm) / (2.0 * h);
        CHECK(res_jet.v[k] == doctest::Approx(fd).epsilon(1e-5));
    }
}

TEST_CASE("ReferenceRayOcclusionCost: returns zero for disabled weight, invalid candidate, or beyond max_distance")
{
    SlabGrid grid;
    grid.addSheetX(18.0, 2.5, 220.0);
    const std::array<double, 3> target{6.0, 6.0, 6.0};
    const std::array<double, 3> crossing_cand{30.0, 6.0, 6.0};

    auto evalBoth = [](const RayCost& cost, const std::array<double, 3>& pt) {
        double res_d = -1.0;
        REQUIRE(cost(pt.data(), &res_d));
        CHECK(res_d == doctest::Approx(0.0));

        TestJet<3> cj[3] = {
            TestJet<3>::Variable(pt[0], 0),
            TestJet<3>::Variable(pt[1], 1),
            TestJet<3>::Variable(pt[2], 2),
        };
        TestJet<3> res_j(1.0);
        REQUIRE(cost(cj, &res_j));
        CHECK(res_j.a == doctest::Approx(0.0));
        CHECK(res_j.v[0] == doctest::Approx(0.0));
        CHECK(res_j.v[1] == doctest::Approx(0.0));
        CHECK(res_j.v[2] == doctest::Approx(0.0));
    };

    evalBoth(RayCost(grid, target, 100.0, /*weight=*/0.0, 0.8, 200.0), crossing_cand);
    evalBoth(RayCost(grid, target, 100.0, /*weight=*/-1.0, 0.8, 200.0), crossing_cand);
    evalBoth(RayCost(grid, target, 100.0, /*weight=*/1.0, 0.8, 200.0), {-1.0, -1.0, -1.0});
    evalBoth(RayCost(grid, target, 100.0, /*weight=*/1.0, 0.8, /*max_distance=*/15.0), crossing_cand);
}
