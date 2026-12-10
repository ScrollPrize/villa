#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "vc/core/util/InpaintSecondOpinion.hpp"

#include <cmath>
#include <stdexcept>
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

// A volume with nothing in it: every sample 0 (an empty array, or reads outside it).
class ZeroVolume : public so::VolumeSampler {
public:
    void sample(const std::vector<cv::Vec3d>& xyz, std::vector<float>& out) override { out.assign(xyz.size(), 0.0f); }
};

// The same value everywhere: inside the scan mask, but no structure.
class ConstantVolume : public so::VolumeSampler {
public:
    explicit ConstantVolume(float v) : _v(v) {}
    void sample(const std::vector<cv::Vec3d>& xyz, std::vector<float>& out) override { out.assign(xyz.size(), _v); }
private:
    float _v;
};

// StackedSheets inside a ball (xyz centre, radius in voxels), 0 outside it.
class SheetsInBall : public so::VolumeSampler {
public:
    SheetsInBall(cv::Vec3d c, double r) : _c(c), _r(r) {}
    void sample(const std::vector<cv::Vec3d>& xyz, std::vector<float>& out) override
    {
        _sheets.sample(xyz, out);
        for (size_t i = 0; i < xyz.size(); ++i)
            if (cv::norm(xyz[i] - _c) > _r) out[i] = 0.0f;
    }
private:
    StackedSheets _sheets;
    cv::Vec3d _c;
    double _r;
};

// A volume whose every read fails (lost connection, missing chunk).
class FailingVolume : public so::VolumeSampler {
public:
    void sample(const std::vector<cv::Vec3d>&, std::vector<float>&) override { throw std::runtime_error("chunk read failed"); }
};

// The reviewer's probe: a 7 x 7 hole (49 cells) in a trace on z = 500, filled one sheet
// spacing up (z = 512): a Z step at the hole's edge.
struct StepProbe {
    static constexpr int N = 21;
    cv::Mat_<cv::Vec3f> surface = cv::Mat_<cv::Vec3f>(N, N);
    cv::Mat_<uint8_t> filled = cv::Mat_<uint8_t>(N, N, uint8_t(0));
    explicit StepProbe(float step = 12.0f)
    {
        for (int y = 0; y < N; ++y)
            for (int x = 0; x < N; ++x) {
                const bool in = std::abs(y - 10) <= 3 && std::abs(x - 10) <= 3;
                filled(y, x) = in;
                surface(y, x) = cv::Vec3f(100.0f + 6.0f * x, 100.0f + 6.0f * y, 500.0f + (in ? step : 0.0f));
            }
    }
};

int countStatus(const so::DriftResult& d, uint8_t st) { return cv::countNonZero(d.status == st); }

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

// ---- Missing scan signal is reported as "not measured", never as a drift value ----

TEST_CASE("drift check: both volumes zero, planted Z-step: not measured, nothing flagged or moved")
{
    const StepProbe probe;
    ZeroVolume ct, prediction;
    const so::DriftResult d = so::fillDrift(probe.surface, probe.filled, ct, prediction);
    CHECK(cv::countNonZero(probe.filled) == 49);
    CHECK(d.holes == 1);
    CHECK(d.checked == 0);  // before the fix: 49 checked, centre 12 vx, all 49 drifted
    CHECK(d.drifted == 0);
    CHECK(d.notMeasured == 49);
    CHECK(countStatus(d, so::DriftNoRimSignal) == 49);
    for (int y = 0; y < StepProbe::N; ++y)
        for (int x = 0; x < StepProbe::N; ++x) CHECK(std::isnan(d.drift(y, x)));
    REQUIRE(d.holeReports.size() == 1);
    CHECK(d.holeReports[0].status == "not measured");
    CHECK(d.holeReports[0].rimMeasured == 0);
    CHECK(!d.holeReports[0].reason.empty());
    cv::Mat_<uint8_t> classes = probe.filled.clone();
    CHECK(so::applyDriftVeto(classes, d.drift) == 0);

    // through the second opinion's result: counts say "not measured", classes unchanged
    so::Result r;
    r.trust = probe.filled.clone();
    r.filled = r.trusted = 49;
    so::applyDriftVeto(r, d);
    CHECK(r.trusted == 49);
    CHECK(r.driftChecked == 0);
    CHECK(r.drifted == 0);
    CHECK(r.driftNotMeasured == 49);
    CHECK(r.driftUnmeasuredByClass[1] == 49);
    const nlohmann::json rep = so::trustReport(r, probe.surface, "prediction.zarr");
    CHECK(rep.at("drift").at("checked_cells") == 0);
    CHECK(rep.at("drift").at("not_measured_cells") == 49);
    CHECK(rep.at("drift").at("unmeasured_trusted") == 49);
}

TEST_CASE("drift check: the same Z-step with real sheets is measured and flagged")
{
    // control for the case above: the probe itself is a real 12 vx climb
    const StepProbe probe;
    StackedSheets ct, prediction;
    const so::DriftResult d = so::fillDrift(probe.surface, probe.filled, ct, prediction);
    CHECK(d.checked == 49);
    CHECK(d.notMeasured == 0);
    CHECK(d.drifted == 49);
    CHECK(countStatus(d, so::DriftMeasuredBoth) == 49);
    CHECK(std::abs(d.drift(10, 10) - 12.0) < 0.5);
}

TEST_CASE("drift check: empty volumes do not clear a fill (no zero drift on missing signal)")
{
    const DriftCase flat(false);
    ZeroVolume ct, prediction;
    const so::DriftResult d = so::fillDrift(flat.surface, flat.filled, ct, prediction);
    CHECK(d.holes == 1);
    CHECK(d.checked == 0); // before the fix: 81 "checked" with drift 0
    CHECK(d.notMeasured == 81);
    CHECK(d.drifted == 0);
    CHECK(countStatus(d, so::DriftNotFilled) == DriftCase::N * DriftCase::N - 81);
}

TEST_CASE("drift check: a zero prediction tensor carries no direction; CT alone measures")
{
    const DriftCase jump(true);
    StackedSheets ct;
    ZeroVolume prediction;
    const so::DriftResult d = so::fillDrift(jump.surface, jump.filled, ct, prediction);
    CHECK(d.checked == 81);
    CHECK(countStatus(d, so::DriftMeasuredCt) == 81);
    CHECK(std::abs(d.drift(10, 10) - 12.0) < 0.5);
    CHECK(d.drift(10, 15) < 1.0);
    REQUIRE(d.holeReports.size() == 1);
    CHECK(d.holeReports[0].rimCells > 0);
    CHECK(d.holeReports[0].rimBySource[1] == d.holeReports[0].rimCells); // rim measured from the CT alone
    CHECK(d.holeReports[0].bySource[1] == 81);

    // and with the CT empty and the prediction present, the prediction alone measures
    ZeroVolume noCt;
    StackedSheets pred;
    const so::DriftResult p = so::fillDrift(jump.surface, jump.filled, noCt, pred);
    CHECK(p.checked == 81);
    CHECK(countStatus(p, so::DriftMeasuredPrediction) == 81);
    CHECK(std::abs(p.drift(10, 10) - 12.0) < 0.5);

    // a constant CT (inside the scan mask, no structure) with no prediction: nothing to measure
    ConstantVolume flatCt(120.0f);
    const so::DriftResult c = so::fillDrift(jump.surface, jump.filled, flatCt, prediction);
    CHECK(c.checked == 0);
    CHECK(c.notMeasured == 81);
    CHECK(c.drifted == 0);
}

TEST_CASE("drift check: signal disconnected from the trace is not a measurement")
{
    // Sheets only far away from the trace (out of the filters' reach): no signal anywhere near.
    {
        const StepProbe probe;
        SheetsInBall far(cv::Vec3d(2000.0, 2000.0, 2000.0), 50.0);
        const so::DriftResult d = so::fillDrift(probe.surface, probe.filled, far, far);
        CHECK(d.checked == 0);
        CHECK(d.drifted == 0);
        CHECK(d.notMeasured == 49);
    }
    // Sheets only inside the hole, not on its traced rim: nothing ties the fill to the trace.
    {
        const StepProbe probe;
        SheetsInBall inner(cv::Vec3d(160.0, 160.0, 512.0), 6.0);
        const so::DriftResult d = so::fillDrift(probe.surface, probe.filled, inner, inner);
        CHECK(d.checked == 0);
        CHECK(d.drifted == 0);
        CHECK(d.notMeasured == 49);
        CHECK(countStatus(d, so::DriftNoRimSignal) == 49);
        REQUIRE(d.holeReports.size() == 1);
        CHECK(d.holeReports[0].status == "not measured");
    }
    // Signal on one side only: cells joined to a measured rim are measured, the rest are not.
    // (Values near the ball's edge are not checked: a volume that stops abruptly has an edge
    // the tensor sees; that is signal, not missing signal.)
    {
        const DriftCase flat(false);
        // ball around the hole's left edge (cell x = 5 -> 130 vx), radius 40 vx
        SheetsInBall left(cv::Vec3d(118.0, 160.0, 500.0), 40.0);
        const so::DriftResult d = so::fillDrift(flat.surface, flat.filled, left, left);
        CHECK(d.checked > 0);
        CHECK(d.notMeasured > 0);
        CHECK(d.checked + d.notMeasured == 81);
        CHECK(countStatus(d, so::DriftNoSignal) + countStatus(d, so::DriftDisconnected) == d.notMeasured);
        for (int y = 0; y < DriftCase::N; ++y)
            for (int x = 0; x < DriftCase::N; ++x)
                if (so::driftMeasured(d.status(y, x))) CHECK(std::isfinite(d.drift(y, x)));
                else CHECK(std::isnan(d.drift(y, x)));
        CHECK(std::isnan(d.drift(10, 15))); // right rim of the hole: far from any signal
        REQUIRE(d.holeReports.size() == 1);
        CHECK(d.holeReports[0].status == "partly measured");
        CHECK(d.holeReports[0].measured == d.checked);
    }
}

TEST_CASE("drift check: a hole whose reads fail keeps its diagnostics")
{
    const DriftCase jump(true);
    FailingVolume ct;
    StackedSheets prediction;
    const so::DriftResult d = so::fillDrift(jump.surface, jump.filled, ct, prediction);
    CHECK(d.holes == 1);
    CHECK(d.holesSkipped == 1);
    CHECK(d.checked == 0);
    CHECK(d.notMeasured == 81);
    CHECK(countStatus(d, so::DriftReadFailed) == 81);
    REQUIRE(d.holeReports.size() == 1);
    CHECK(d.holeReports[0].status == "failed");
    CHECK(d.holeReports[0].reason.find("chunk read failed") != std::string::npos);
    REQUIRE(d.log.size() == 1);
}

TEST_CASE("drift check: holes too large are reported as not checked")
{
    const DriftCase jump(true);
    StackedSheets ct, prediction;
    so::DriftOptions o;
    o.maxHoleCells = 50;
    const so::DriftResult d = so::fillDrift(jump.surface, jump.filled, ct, prediction, o);
    CHECK(d.holes == 0);
    CHECK(d.checked == 0);
    CHECK(d.notChecked == 81);
    CHECK(countStatus(d, so::DriftHoleTooLarge) == 81);
    REQUIRE(d.holeReports.size() == 1);
    CHECK(d.holeReports[0].status == "not checked");
}
