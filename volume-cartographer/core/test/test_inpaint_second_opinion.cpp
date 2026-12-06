#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "vc/core/util/InpaintSecondOpinion.hpp"

#include <cmath>
#include <vector>

// Expected values come from the Python tools (lab.py, inpaint_second_opinion.py,
// fillcheck_v2.py) run on the same inputs.

namespace so = vc::core::util::second_opinion;

namespace {

// A sheet z = 500 + 2 sin(x / 60) in the prediction volume, 255 exp(-d^2 / 2) across it.
class SyntheticSheet : public so::VolumeSampler {
public:
    void sample(const std::vector<cv::Vec3d>& xyz, std::vector<float>& out) override
    {
        out.resize(xyz.size());
        for (size_t i = 0; i < xyz.size(); ++i) {
            const double d = xyz[i][2] - (500.0 + 2.0 * std::sin(xyz[i][0] / 60.0));
            out[i] = float(255.0 * std::exp(-d * d / 2.0));
        }
    }
};

// Flat sheets 12 voxels apart (z = 500 + 12 k), 255 exp(-d^2 / 2) across each: the
// same picture in the CT and in the surface prediction.
class StackedSheets : public so::VolumeSampler {
public:
    void sample(const std::vector<cv::Vec3d>& xyz, std::vector<float>& out) override
    {
        out.resize(xyz.size());
        for (size_t i = 0; i < xyz.size(); ++i) {
            const double d = std::remainder(xyz[i][2] - 500.0, 12.0);
            out[i] = float(255.0 * std::exp(-d * d / 2.0));
        }
    }
};

struct DriftCase {
    static constexpr int N = 21;
    cv::Mat_<cv::Vec3f> surface = cv::Mat_<cv::Vec3f>(N, N);
    cv::Mat_<uint8_t> filled = cv::Mat_<uint8_t>(N, N, uint8_t(0));
    // A hole of radius 5 cells in a trace on the sheet z = 500. The fill either stays on
    // that sheet or rises smoothly onto the next one (z = 512) in the middle of the hole.
    explicit DriftCase(bool jump)
    {
        for (int y = 0; y < N; ++y)
            for (int x = 0; x < N; ++x) {
                const double r = std::hypot(y - 10.0, x - 10.0);
                float z = 500.0f;
                if (r <= 5.0) {
                    filled(y, x) = 1;
                    if (jump) z = float(500.0 + 12.0 * 0.5 * (1.0 + std::cos(3.141592653589793 * std::min(r / 4.0, 1.0))));
                }
                surface(y, x) = cv::Vec3f(100.0f + 6.0f * x, 100.0f + 6.0f * y, z);
            }
    }
};

} // namespace

TEST_CASE("drift check: a fill that stays on its sheet has no drift")
{
    const DriftCase flat(false);
    StackedSheets ct, prediction;
    const so::DriftResult d = so::fillDrift(flat.surface, flat.filled, ct, prediction);
    CHECK(d.holes == 1);
    CHECK(d.holesSkipped == 0);
    CHECK(d.checked == cv::countNonZero(flat.filled));
    CHECK(d.drifted == 0);
    for (int y = 0; y < DriftCase::N; ++y)
        for (int x = 0; x < DriftCase::N; ++x) {
            if (flat.filled(y, x)) CHECK(d.drift(y, x) < 0.05);
            else CHECK(std::isnan(d.drift(y, x)));
        }
}

TEST_CASE("drift check: a fill that climbs onto the next sheet is measured and vetoed")
{
    const DriftCase jump(true);
    StackedSheets ct, prediction;
    const so::DriftResult d = so::fillDrift(jump.surface, jump.filled, ct, prediction);
    REQUIRE(d.holes == 1);
    // the middle of the hole sits one sheet spacing (12 voxels) across from the rim
    CHECK(std::abs(d.drift(10, 10) - 12.0) < 0.5);
    CHECK(std::abs(d.drift(10, 12) - 12.0 * 0.5) < 1.0); // half way up the ramp
    CHECK(d.drift(10, 15) < 1.0);                        // next to the rim
    CHECK(d.checked == 81);
    // The Python reference (fillcheck_v2.py, the rule's frozen code) on the same input.
    CHECK(d.drifted == 21);
    CHECK(std::abs(d.drift(10, 10) - 11.99998747747565) < 1e-3);
    CHECK(std::abs(d.drift(10, 12) - 5.999991142177009) < 1e-3);
    CHECK(std::abs(d.drift(7, 9) - 1.2524972585773964) < 1e-3);
    CHECK(std::abs(d.drift(12, 13) - 0.2856405039148879) < 1e-3);

    // every cell is on a sheet or close to one for the tracer: all "trusted" before the veto
    cv::Mat_<uint8_t> classes = jump.filled.clone();
    const int moved = so::applyDriftVeto(classes, d.drift);
    CHECK(moved == d.drifted);
    CHECK(classes(10, 10) == 2);
    CHECK(classes(10, 15) == 1);
    CHECK(classes(0, 0) == 0);
    // one class per veto, and "do not read" is the floor
    so::applyDriftVeto(classes, d.drift);
    so::applyDriftVeto(classes, d.drift);
    CHECK(classes(10, 10) == 3);
    CHECK(classes(10, 15) == 1);
}

TEST_CASE("drift veto updates a second opinion's counts and report, not its fingerprint")
{
    so::Result r;
    r.trust = cv::Mat_<uint8_t>(2, 3, uint8_t(0));
    r.trust(0, 0) = 1; r.trust(0, 1) = 1; r.trust(0, 2) = 2; r.trust(1, 0) = 2; r.trust(1, 1) = 3;
    r.filled = 5; r.trusted = 2; r.check = 2; r.doNotRead = 1;
    cv::Mat_<cv::Vec3f> points(2, 3, cv::Vec3f(1.0f, 2.0f, 3.0f));
    const nlohmann::json before = so::trustReport(r, points, "prediction.zarr");
    CHECK(!before.contains("drift"));

    so::DriftResult d;
    d.drift = cv::Mat_<double>(2, 3, std::nan(""));
    d.drift(0, 0) = 0.4; d.drift(0, 1) = 2.6; d.drift(0, 2) = 2.5; d.drift(1, 0) = 9.0; d.drift(1, 1) = 30.0;
    d.checked = 5;
    so::applyDriftVeto(r, d);
    CHECK(r.trust(0, 0) == 1);
    CHECK(r.trust(0, 1) == 2); // trusted -> check
    CHECK(r.trust(0, 2) == 2); // exactly at the threshold: not drifted
    CHECK(r.trust(1, 0) == 3); // check -> do not read
    CHECK(r.trust(1, 1) == 3);
    CHECK(r.trust(1, 2) == 0); // not filled, not checked
    CHECK(r.trusted == 1);
    CHECK(r.check == 2);
    CHECK(r.doNotRead == 2);
    const nlohmann::json after = so::trustReport(r, points, "prediction.zarr");
    CHECK(after.at("fingerprint") == before.at("fingerprint"));
    CHECK(after.at("drift").at("checked_cells") == 5);
    CHECK(after.at("drift").at("drifted_cells") == 3);
    CHECK(after.at("drift").at("trusted_to_check") == 1);
    CHECK(after.at("drift").at("check_to_do_not_read") == 1);
    CHECK(after.at("trusted") == 1);
}

TEST_CASE("second opinion risk matches the Python logistic model")
{
    // features and p of three PHerc0814 cells, from the Python tool
    const std::array<double, 8> a{1.0, 0.07286443377393315, 1.0, 255.0, 255.0, 0.11626239859843579, 1.0, 2.617886111140251};
    const std::array<double, 8> b{2.0, 2.8575774021567586, 1.0, 123.5381088256836, 255.0, 1.732117023244173, 152.0, 2.5644062981009483};
    const std::array<double, 8> c{1.0, 0.36554187555182516, 2.23606797749979, 255.0, 255.0, 1.3686134353044053, 441.0, 1.8779463320970535};
    CHECK(std::abs(so::risk(a) - 0.007027414675292831) < 1e-12);
    CHECK(std::abs(so::risk(b) - 0.07567348558263882) < 1e-12);
    CHECK(std::abs(so::risk(c) - 0.10575038917812501) < 1e-12);
    CHECK(so::trustClass(so::risk(a)) == 1);
    CHECK(so::trustClass(so::risk(b)) == 2);
    CHECK(so::trustClass(0.31) == 3);
    // a missing feature counts as 30, as in the tool
    std::array<double, 8> m = a;
    m[so::Margin] = std::nan("");
    std::array<double, 8> t = a;
    t[so::Margin] = 30.0;
    CHECK(so::risk(m) == so::risk(t));
}

TEST_CASE("second opinion cubic upsample matches scipy map_coordinates order 3, mode nearest")
{
    cv::Mat_<double> A(3, 4);
    for (int i = 0; i < 12; ++i) A(i / 4, i % 4) = std::pow(double(i), 1.5);
    const cv::Mat_<double> U = so::detail::upsampleCubic(A, 3);
    REQUIRE(U.rows == 7);
    REQUIRE(U.cols == 10);
    CHECK(std::abs(U(1, 1) - 1.7685818207294706) < 1e-11);
    CHECK(std::abs(U(4, 7) - 22.781461724138317) < 1e-11);
    CHECK(std::abs(U(6, 9) - 36.482872693909414) < 1e-11);
    CHECK(std::abs(U(0, 0) - A(0, 0)) < 1e-11); // interpolating
}

TEST_CASE("second opinion distance to traced cells is exact Euclidean")
{
    cv::Mat_<uint8_t> traced(5, 7, uint8_t(1));
    traced(2, 3) = traced(2, 2) = traced(1, 3) = 0;
    const cv::Mat_<double> d = so::detail::distanceToTraced(traced);
    CHECK(d(2, 3) == 1.0);
    CHECK(d(0, 0) == 0.0);
    cv::Mat_<uint8_t> one(4, 4, uint8_t(0));
    one(0, 0) = 1;
    CHECK(std::abs(so::detail::distanceToTraced(one)(3, 2) - std::sqrt(13.0)) < 1e-15);
}

TEST_CASE("alignment check is the share of traced cells on a predicted sheet, the same on every run")
{
    constexpr int N = 60;
    StackedSheets sheets;
    cv::Mat_<cv::Vec3f> on(N, N), half(N, N);
    for (int y = 0; y < N; ++y)
        for (int x = 0; x < N; ++x) {
            on(y, x) = cv::Vec3f(100.0f + 20.0f * x, 100.0f + 20.0f * y, 500.0f);
            // right half 5 voxels off its sheet: no sheet within 2 voxels there
            half(y, x) = cv::Vec3f(100.0f + 20.0f * x, 100.0f + 20.0f * y, x < N / 2 ? 500.0f : 505.0f);
        }
    CHECK(so::alignment(on, sheets) == doctest::Approx(1.0));
    const double a = so::alignment(half, sheets);
    CHECK(a == doctest::Approx(0.5).epsilon(0.06));
    CHECK(so::alignment(half, sheets) == a);
    // fewer samples give nearly the same value, more samples than cells use every cell
    CHECK(so::alignment(half, sheets, 300) == doctest::Approx(a).epsilon(0.06));
    CHECK(so::alignment(half, sheets, 1 << 20) == doctest::Approx(0.5).epsilon(0.06));
}

TEST_CASE("second opinion refills a hole on a synthetic sheet like the Python tool")
{
    constexpr int N = 16;
    cv::Mat_<cv::Vec3f> inpainted(N, N);
    cv::Mat_<uint8_t> filled(N, N, uint8_t(0)), support(N, N, uint8_t(0));
    for (int y = 0; y < N; ++y)
        for (int x = 0; x < N; ++x) {
            inpainted(y, x) = cv::Vec3f(100.0f + 20.0f * x, 100.0f + 20.0f * y, 500.0f);
            if ((y - 8) * (y - 8) + (x - 7) * (x - 7) <= 9) filled(y, x) = 1, support(y, x) = 2;
        }
    SyntheticSheet sheet;
    so::Options options;
    options.alignmentOverride = 1.0;
    const so::Result r = so::secondOpinion(inpainted, filled, support, sheet, {}, options);
    CHECK(r.holes == 1);
    CHECK(r.filled == 29);
    CHECK(r.scored == 29);
    struct Cell { int y, x; double n1z, n2z, dtn, spol, margin, p; };
    const Cell cells[] = {
        {8, 7, 498.36481078905877, 498.36481080481894, 1.6351892109412347, 253.11878967285156, 2.402872160077095, 0.04503905655436001},
        {6, 7, 499.00581302865044, 499.00581304835566, 0.9941869713495635, 227.18458557128906, 2.4028727784752846, 0.03293180559259802},
        {8, 9, 498.6865949286965, 498.68659503117135, 1.3134050713035208, 242.6209259033203, 2.8597831651568413, 0.02380941317569567},
        {10, 5, 499.760470242502, 499.76047030362076, 0.23952975749801908, 252.45701599121094, 2.534555360674858, 0.019244832234555125},
    };
    for (const auto& c : cells) {
        CHECK(std::abs(r.fill1(c.y, c.x)[2] - c.n1z) < 1e-6);
        CHECK(std::abs(r.fill2(c.y, c.x)[2] - c.n2z) < 1e-6);
        CHECK(std::abs(r.features(c.y, c.x)[so::DTn] - c.dtn) < 1e-6);
        CHECK(std::abs(r.features(c.y, c.x)[so::SPol] - c.spol) < 1e-3);
        CHECK(std::abs(r.features(c.y, c.x)[so::Margin] - c.margin) < 1e-6);
        CHECK(std::abs(r.features(c.y, c.x)[so::Size] - 29.0) == 0.0);
        CHECK(std::abs(r.risk(c.y, c.x) - c.p) < 1e-6);
        CHECK(r.trust(c.y, c.x) == 1);
    }
    CHECK(r.trust(0, 0) == 0); // traced

    // No alignment with the prediction volume: every fill is "do not read".
    options.alignmentOverride = 0.1;
    const so::Result bad = so::secondOpinion(inpainted, filled, support, sheet, {}, options);
    CHECK(bad.doNotRead == 29);
    // The limit is 0.5: just under it everything is refused, at it the classes are kept.
    options.alignmentOverride = 0.49;
    CHECK(so::secondOpinion(inpainted, filled, support, sheet, {}, options).doNotRead == 29);
    options.alignmentOverride = 0.5;
    const so::Result edge = so::secondOpinion(inpainted, filled, support, sheet, {}, options);
    CHECK(edge.trusted == r.trusted);
    CHECK(edge.doNotRead == r.doNotRead);
}
