// Coverage for buildGlobalLayout in apps/VC3D/FiberNetworkLayout.cpp: the
// all-fibers map built on the winding solver. The solver's own arithmetic is
// covered by test_fiber_winding_solver; this asserts the layout contract on
// top of it - every fiber accounted for, links landing coincident, winding
// gridlines numbered by the winding coordinate, both chiralities.

#include <QtTest/QtTest>

#include <algorithm>
#include <cmath>
#include <set>
#include <tuple>
#include <stdexcept>
#include <string>
#include <vector>

#include "FiberNetworkLayout.hpp"

using vc3d::fiber_map::ChiralityBasis;
using vc3d::fiber_map::ContentDigest;
using vc3d::fiber_map::GlobalAnchor;
using vc3d::fiber_map::GlobalLayoutParams;
using vc3d::fiber_map::GlobalPlacedFiber;
using vc3d::fiber_map::GlobalResult;
using vc3d::fiber_map::InputFiber;
using vc3d::fiber_map::InputLink;
using vc3d::fiber_map::PlacedLink;

namespace
{

constexpr double kTwoPi = 2.0 * M_PI;
constexpr int kStepsPerTurn = 1256;
constexpr double kStep = kTwoPi / static_cast<double>(kStepsPerTurn);
constexpr double kVxPerCm = 10000.0 / 2.4;

constexpr double vx(double centimetres)
{
    return centimetres * kVxPerCm;
}

std::vector<cv::Vec3f> straightUmbilicus(int zMax)
{
    std::vector<cv::Vec3f> centers;
    centers.reserve(static_cast<std::size_t>(zMax) + 1);
    for (int z = 0; z <= zMax; ++z) {
        centers.push_back(cv::Vec3f(0.0f, 0.0f, static_cast<float>(z)));
    }
    return centers;
}

std::vector<cv::Vec3d> arcPoints(double z, double radius, double radiusPerTurn,
                                 double thetaBegin, double thetaEnd)
{
    std::vector<cv::Vec3d> points;
    const int count = static_cast<int>(std::floor((thetaEnd - thetaBegin) / kStep)) + 1;
    points.reserve(static_cast<std::size_t>(std::max(count, 0)));
    for (int i = 0; i < count; ++i) {
        const double theta = thetaBegin + static_cast<double>(i) * kStep;
        const double r = radius + radiusPerTurn * theta / kTwoPi;
        points.push_back(cv::Vec3d(r * std::cos(theta), r * std::sin(theta), z));
    }
    return points;
}

std::vector<cv::Vec3d> verticalPoints(double theta, double radius, double zBegin,
                                      double zEnd, double zStep)
{
    std::vector<cv::Vec3d> points;
    const int count = static_cast<int>(std::floor((zEnd - zBegin) / zStep)) + 1;
    points.reserve(static_cast<std::size_t>(std::max(count, 0)));
    for (int i = 0; i < count; ++i) {
        const double z = zBegin + static_cast<double>(i) * zStep;
        points.push_back(cv::Vec3d(radius * std::cos(theta), radius * std::sin(theta), z));
    }
    return points;
}

InputFiber makeFiber(uint64_t id, const QString& label, char hvTag,
                     std::vector<cv::Vec3d> linePoints,
                     const std::vector<int>& controlIndices)
{
    InputFiber fiber;
    fiber.id = id;
    fiber.fileName = label.toStdString() + ".json";
    fiber.label = label;
    fiber.hvTag = hvTag;
    fiber.linePoints = std::move(linePoints);
    for (int index : controlIndices) {
        // Loud in every build type: a bad fixture index must abort the test,
        // not read past the vector in release.
        if (index < 0 ||
            static_cast<std::size_t>(index) >= fiber.linePoints.size()) {
            throw std::out_of_range(
                "makeFiber: control index " + std::to_string(index) +
                " out of range for " + std::to_string(fiber.linePoints.size()) +
                " line points");
        }
        fiber.controlPoints.push_back(fiber.linePoints[static_cast<std::size_t>(index)]);
    }
    if (fiber.controlPoints.size() > 1) {
        fiber.tracedSegments.assign(fiber.controlPoints.size() - 1, true);
    }
    return fiber;
}

void addLink(InputFiber& a, int controlA, InputFiber& b, int controlB)
{
    a.links.push_back({controlA, b.id, controlB});
    b.links.push_back({controlB, a.id, controlA});
}

void addAdjacentLink(InputFiber& a, int controlA, InputFiber& b, int controlB)
{
    a.links.push_back({controlA, b.id, controlB, false, true});
    b.links.push_back({controlB, a.id, controlA, false, true});
}

// An H arc over half a turn at radius `radiusH`, and a V fiber at `angle`
// on it, `inset` inside it (the back of the next wrap in), both with a
// control at the meeting angle: control 1 of each. With `hvTagV` the V
// fiber's tag - 'V' for the real pair, 'H' for a same-kind pair.
std::vector<InputFiber> adjacentPair(double radiusH, double inset, double angle, char hvTagV)
{
    std::vector<cv::Vec3d> arc;
    const double begin = angle - 0.25 * kTwoPi;
    for (int i = 0; i <= 500; ++i) {
        const double theta = begin + 0.5 * kTwoPi * i / 500.0;
        arc.push_back(cv::Vec3d(radiusH * std::cos(theta), radiusH * std::sin(theta), 30000.0));
    }
    std::vector<InputFiber> fibers;
    fibers.push_back(makeFiber(900, QStringLiteral("g-h"), 'H', arc, {0, 250, 500}));
    fibers.push_back(makeFiber(901, QStringLiteral("g-v"), hvTagV,
                               verticalPoints(angle, radiusH - inset, 29000.0, 31000.0, 25.0),
                               {0, 40, 80}));
    return fibers;
}

double angleOf(const cv::Vec3d& point)
{
    return std::atan2(point[1], point[0]);
}

// One H fiber winding around the scroll with a V fiber linked at every
// requested crossing (same-winding contacts: the V is drawn through the H
// fiber's own point).
std::vector<InputFiber> makeWeave(uint64_t firstId, const QString& prefix, double z,
                                  double radius, double radiusPerTurn,
                                  double thetaBegin, double thetaEnd,
                                  const std::vector<int>& controlIndices)
{
    std::vector<InputFiber> fibers;
    std::vector<cv::Vec3d> line = arcPoints(z, radius, radiusPerTurn, thetaBegin, thetaEnd);
    fibers.push_back(makeFiber(firstId, prefix + QStringLiteral("h-1"), 'H', line,
                               controlIndices));
    for (std::size_t i = 0; i < controlIndices.size(); ++i) {
        const cv::Vec3d crossing = fibers.front().controlPoints[i];
        std::vector<cv::Vec3d> verticalLine =
            verticalPoints(angleOf(crossing), std::hypot(crossing[0], crossing[1]),
                           z - 400.0, z + 400.0, 4.0);
        const int last = static_cast<int>(verticalLine.size()) - 1;
        InputFiber vertical = makeFiber(firstId + 1 + i,
                                        prefix + QStringLiteral("v-%1").arg(i + 1), 'V',
                                        std::move(verticalLine), {0, last / 2, last});
        addLink(fibers.front(), static_cast<int>(i), vertical, 1);
        fibers.push_back(std::move(vertical));
    }
    return fibers;
}

// Two weaves (an H with linked Vs each) for the cache tests: multiple
// networks, multiple pairs, deterministic.
std::vector<InputFiber> cacheFixture()
{
    std::vector<InputFiber> fibers =
        makeWeave(100, QStringLiteral("a-"), 30000.0, 4000.0, 300.0,
                  0.0, 1.5 * kTwoPi, {200, 900, 1600});
    std::vector<InputFiber> small =
        makeWeave(200, QStringLiteral("b-"), 30000.0, 1500.0, 100.0,
                  0.0, 1.2 * kTwoPi, {150, 1100});
    fibers.insert(fibers.end(), small.begin(), small.end());
    return fibers;
}

GlobalLayoutParams defaultParams()
{
    GlobalLayoutParams params;
    params.smoothVx = 0.0;
    params.resampleStepVx = vx(0.025);
    params.minPadXVx = vx(2.2);
    params.minPadYVx = vx(1.6);
    return params;
}

GlobalLayoutParams sensedParams(int chirality)
{
    GlobalLayoutParams params = defaultParams();
    params.solver.chiralityOverride = chirality;
    return params;
}

// The one-turn weave (its links and crossings agree only in sense +1; six
// V fibers, so the mirror contradicts it by a decisive margin over the one
// net vote against) beside two
// lone H fibers, each an inward spiral over one and a half turns at its own
// height: a fiber that wraps votes on the sense by its radius one turn on,
// so each decoy votes -1 and the three-fiber vote is wrong, 2 to 1.
std::vector<InputFiber> decoyedWeave()
{
    std::vector<InputFiber> fibers =
        makeWeave(100, QStringLiteral("a-"), 30000.0, 4000.0, 300.0,
                  -0.4, kTwoPi + 0.4,
                  {100, 100 + kStepsPerTurn, 130, 130 + kStepsPerTurn, 159,
                   159 + kStepsPerTurn});
    fibers.push_back(makeFiber(
        300, QStringLiteral("d-h-1"), 'H',
        arcPoints(10000.0, 4000.0, -300.0, 0.0, 1.5 * kTwoPi), {0, 1800}));
    fibers.push_back(makeFiber(
        301, QStringLiteral("d-h-2"), 'H',
        arcPoints(50000.0, 4000.0, -300.0, 0.0, 1.5 * kTwoPi), {0, 1800}));
    return fibers;
}

// Independent contradictions of a map: dropped crossings, group conflicts,
// suspect links.
int contradictions(const GlobalResult& result)
{
    return result.droppedCrossingCount + result.declaredGroupCount + result.suspectLinkCount;
}

// The figure the winding-sense comparison uses: the crossing contradictions
// of a solve with the links left out.
int geometryContradictions(const GlobalResult& result)
{
    return result.droppedCrossingCount + result.declaredGroupCount;
}

std::vector<InputFiber> unlinked(std::vector<InputFiber> fibers)
{
    for (InputFiber& fiber : fibers) {
        fiber.links.clear();
    }
    return fibers;
}

// One growing H spiral and five V fibers on its second pass, every one
// linked to the H fiber's first pass: five contradictions in the true sense,
// none in the mirror, one vote.
std::vector<InputFiber> fiveWrongLinksOnOneFiber()
{
    std::vector<InputFiber> fibers =
        makeWeave(100, QStringLiteral("a-"), 30000.0, 4000.0, 300.0, -0.4, kTwoPi + 0.4,
                  {100, 1260, 1300, 1340, 1380, 1415});
    // The first control's V fiber (on the first pass) goes; the rest are
    // relinked from their own crossings to that first control.
    fibers.erase(fibers.begin() + 1);
    InputFiber& h = fibers[0];
    h.links.clear();
    for (std::size_t i = 1; i < fibers.size(); ++i) {
        fibers[i].links.clear();
        addLink(h, 0, fibers[i], 1);
    }
    return fibers;
}

// The one-turn weave's H fiber and its outer V fiber only (the inner one
// would contradict the mirror on its own), the V linked to the H fiber's
// FIRST pass instead of its second: in sense +1 the link contradicts the
// crossing one turn on (one contradiction); mirrored, the wrong link and
// both crossings agree (none). The H fiber's radius grows with theta, so it
// votes +1.
std::vector<InputFiber> wronglyLinkedPair(uint64_t firstId, const QString& prefix, double z)
{
    std::vector<InputFiber> fibers =
        makeWeave(firstId, prefix, z, 4000.0, 300.0, -0.4, kTwoPi + 0.4,
                  {100, 100 + kStepsPerTurn});
    fibers.erase(fibers.begin() + 1);
    InputFiber& h = fibers[0];
    InputFiber& v = fibers[1];
    h.links.clear();
    v.links.clear();
    addLink(h, 0, v, 1);
    return fibers;
}

std::vector<InputFiber> mirrored(std::vector<InputFiber> fibers)
{
    for (InputFiber& fiber : fibers) {
        for (cv::Vec3d& point : fiber.linePoints) {
            point[1] = -point[1];
        }
        for (cv::Vec3d& point : fiber.controlPoints) {
            point[1] = -point[1];
        }
    }
    return fibers;
}

// The dented sheet of the solver's traversal-group tests, in volume space:
// an H fiber at height z along radius R + b(u+2)^2 and angle
// theta0 + eps(u^3 - 3u), u in [-3, 3] (angle forward, back, forward), and a
// V fiber on the ray theta0 at a fixed radius. With the V fiber a thickness
// inside the dent's outer limb it is on the next sheet inward: the three
// crossings read inside, inside, outside, and only their count says so.
constexpr double kHairpinR = 20000.0;
constexpr double kHairpinB = 100.0;
constexpr double kHairpinEps = 0.03;
constexpr double kHairpinTheta0 = 0.3 * kTwoPi;
constexpr int kHairpinOuterIndex = 473;  // u = sqrt3 at 0.01 steps from -3

std::vector<InputFiber> hairpinPair(bool linked)
{
    std::vector<cv::Vec3d> arc;
    for (int i = 0; i <= 600; ++i) {
        const double u = -3.0 + 0.01 * i;
        const double r = kHairpinR + kHairpinB * (u + 2.0) * (u + 2.0) - 100.0;
        const double theta = kHairpinTheta0 + kHairpinEps * (u * u * u - 3.0 * u);
        arc.push_back(cv::Vec3d(r * std::cos(theta), r * std::sin(theta), 30000.0));
    }
    const double outerLimb = kHairpinR + kHairpinB * (1.7320508 + 2.0) * (1.7320508 + 2.0);
    std::vector<InputFiber> fibers;
    fibers.push_back(makeFiber(700, QStringLiteral("f-h"), 'H', arc,
                               {0, kHairpinOuterIndex, 600}));
    fibers.push_back(makeFiber(701, QStringLiteral("f-v"), 'V',
                               verticalPoints(kHairpinTheta0, outerLimb - 300.0,
                                              29000.0, 31000.0, 25.0),
                               {0, 40, 80}));
    if (linked) {
        addLink(fibers[0], 1, fibers[1], 1);
    }
    return fibers;
}

// A kollesis seam in volume space: the inner sheet's H fiber ends just past
// the seam angle with its last control point tagged, the outer sheet's H
// fiber starts just before it with its first control point tagged, one step
// further in, and the outer sheet's V fiber runs at the seam between the two
// - in front of the inner H fiber by 90 vx, so that crossing reads Outside.
// The H fibers overrun the V fiber a little, as annotated ends do. `sameSide` puts
// the second H fiber's tagged end on the same side of the V fiber (a
// negative control); `linkMask` selects which of the two links exist (bit 0
// inner, bit 1 outer); `tagMask` which ends are tagged; `shortControl` ends
// the inner H fiber's controls three line points before its line does and
// lifts the line beyond them above the V fiber, so the tagged control is not
// the trace's end and the trace's end sits at a height the V never reaches;
// `linkAtCrossing` gives each H fiber a control at the crossing and links
// there instead of at the tagged end, as links are drawn.
constexpr double kSeamAngle = 0.4 * kTwoPi;
constexpr double kSeamOverrun = 0.05;
constexpr double kSeamInnerRadius = 4000.0;
constexpr double kSeamOuterRadius = kSeamInnerRadius - 150.0;
constexpr double kSeamVRadius = kSeamOuterRadius + 60.0;

// `extraInner`: 0 none; 1 an untagged inner H fiber (803) alongside the tagged
// one, ending just past the V and linked to the tagged inner H fiber at a
// control at the same angle (same winding, no tag); 2 the same but unlinked;
// 3 linked and running a full turn on past the V, so its only end within a
// turn of the crossing is its start, on the inner sheet's body side.
std::vector<InputFiber> kollesisSeam(bool sameSide, int linkMask, int tagMask,
                                     bool shortControl = false, bool linkAtCrossing = false,
                                     int extraInner = 0)
{
    std::vector<InputFiber> fibers;
    std::vector<cv::Vec3d> inner =
        arcPoints(30000.0, kSeamInnerRadius, 0.0, kSeamAngle - 0.6, kSeamAngle + kSeamOverrun);
    const int innerLast = static_cast<int>(inner.size()) - 1 - (shortControl ? 3 : 0);
    for (std::size_t i = static_cast<std::size_t>(innerLast) + 1; i < inner.size(); ++i) {
        inner[i][2] += 1000.0;
    }
    // The inner H fiber's seam-end control, and the control its link sits on.
    const int innerSeam = 2;
    const int innerCrossing = static_cast<int>(std::lround(0.6 / kStep));
    const int innerLinked = linkAtCrossing ? 1 : innerSeam;
    fibers.push_back(makeFiber(800, QStringLiteral("k-inner"), 'H', std::move(inner),
                               {0, linkAtCrossing ? innerCrossing : innerLast / 2, innerLast}));
    std::vector<cv::Vec3d> outer = sameSide
        ? arcPoints(30000.0, kSeamOuterRadius, 0.0, kSeamAngle - 0.6, kSeamAngle + kSeamOverrun)
        : arcPoints(30000.0, kSeamOuterRadius, 0.0, kSeamAngle - kSeamOverrun, kSeamAngle + 0.6);
    const int outerLast = static_cast<int>(outer.size()) - 1;
    const int outerCrossing = static_cast<int>(
        std::lround((sameSide ? 0.6 : kSeamOverrun) / kStep));
    const int outerSeam = sameSide ? 2 : 0;
    const int outerLinked = linkAtCrossing ? 1 : outerSeam;
    fibers.push_back(makeFiber(801, QStringLiteral("k-outer"), 'H', std::move(outer),
                               {0, linkAtCrossing ? outerCrossing : outerLast / 2, outerLast}));
    fibers.push_back(makeFiber(802, QStringLiteral("k-v"), 'V',
                               verticalPoints(kSeamAngle, kSeamVRadius, 29600.0, 30400.0, 4.0),
                               {0, 100, 200}));
    fibers[0].kollesisTerminations.assign(3, false);
    fibers[1].kollesisTerminations.assign(3, false);
    if (tagMask & 1) {
        fibers[0].kollesisTerminations[static_cast<std::size_t>(innerSeam)] = true;
    }
    if (tagMask & 2) {
        fibers[1].kollesisTerminations[static_cast<std::size_t>(outerSeam)] = true;
    }
    if (linkMask & 1) {
        addLink(fibers[0], innerLinked, fibers[2], 1);
    }
    if (linkMask & 2) {
        addLink(fibers[1], outerLinked, fibers[2], 1);
    }
    if (extraInner != 0) {
        const double end = extraInner == 3 ? kSeamAngle + 0.2 + kTwoPi : kSeamAngle + kSeamOverrun;
        std::vector<cv::Vec3d> extra =
            arcPoints(30000.0, kSeamInnerRadius, 0.0, kSeamAngle - 0.6, end);
        const int extraLast = static_cast<int>(extra.size()) - 1;
        // Its middle control at the tagged inner H fiber's middle control's
        // angle (same start, same step), so the link joins equal angles.
        fibers.push_back(makeFiber(803, QStringLiteral("k-inner2"), 'H', std::move(extra),
                                   {0, linkAtCrossing ? innerCrossing : innerLast / 2, extraLast}));
        fibers.back().kollesisTerminations.assign(3, false);
        if (extraInner != 2) {
            addLink(fibers.back(), 1, fibers[0], 1);
        }
    }
    return fibers;
}

const GlobalPlacedFiber* findFiber(const GlobalResult& result, uint64_t id)
{
    for (const GlobalPlacedFiber& fiber : result.fibers) {
        if (fiber.fiber.id == id) {
            return &fiber;
        }
    }
    return nullptr;
}

} // namespace

// The positive kollesis seam check, for both control placements.
void checkKollesisSeam(bool shortControl, bool linkAtCrossing)
{
    const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(40000);
    const GlobalResult result = vc3d::fiber_map::buildGlobalLayout(
        kollesisSeam(false, 3, 3, shortControl, linkAtCrossing), umbilicus, defaultParams());
    const GlobalPlacedFiber* v = findFiber(result, 802);
    QVERIFY(v != nullptr);
    QVERIFY(v->meta.onKollesis);
    // Both tagged ends meet the V fiber: the inner H fiber's encounter is
    // the false Outside reading, the outer H fiber's already reads Inside;
    // both are seam encounters.
    int innerSeam = 0;
    int outerSeam = 0;
    for (const auto& event : result.crossingEvents) {
        if (event.vFiberId != 802) {
            continue;
        }
        QVERIFY(event.kollesis);
        QCOMPARE(event.kind, vc3d::fiber_map::winding::CrossingKind::Inside);
        if (event.hFiberId == 800) {
            QVERIFY(event.deltaR > 0.0);
            ++innerSeam;
        } else {
            QCOMPARE(event.hFiberId, uint64_t{801});
            QVERIFY(event.deltaR < 0.0);
            ++outerSeam;
        }
    }
    QVERIFY(innerSeam >= 1);
    QVERIFY(outerSeam >= 1);
    QCOMPARE(result.kollesisCrossingCount, innerSeam + outerSeam);
    QCOMPARE(result.droppedCrossingCount, 0);
    QCOMPARE(result.declaredGroupCount, 0);
    QCOMPARE(result.suspectLinkCount, 0);
    QVERIFY(result.suspectCrossings.empty());
    const GlobalPlacedFiber* inner = findFiber(result, 800);
    const GlobalPlacedFiber* outer = findFiber(result, 801);
    QVERIFY(inner != nullptr && outer != nullptr);
    QVERIFY(std::abs(inner->meta.windingHi - v->meta.windingLo) < 0.6);
    QVERIFY(std::abs(outer->meta.windingLo - v->meta.windingLo) < 0.6);
}

class TestFiberGlobalLayout : public QObject
{
    Q_OBJECT

private slots:
    // Every input fiber is either placed or reported unplaceable; no gate on
    // network size, no top-N cut.
    // An adjacent link asserts W_V = W_H - 1: the V fiber, 150 vx inside the
    // H fiber, lands one winding in, and the link is not suspect. The same
    // geometry with the V fiber's crossing read alone would only say "H is
    // outward of V" (W_H >= W_V + 1), which the link pins to equality.
    // Following a saved solve: a link that solve did not use carries no
    // constraint here and is not suspect for it; one it used and could not
    // satisfy carries none either and is suspect, which is what the solve
    // said about it.
    void aFollowedSolveDecidesWhichLinksTheMapWalks()
    {
        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(40000);
        std::vector<InputFiber> fibers = adjacentPair(4000.0, 150.0, 0.3 * kTwoPi, 'V');
        addAdjacentLink(fibers[0], 1, fibers[1], 1);
        for (auto& fiber : fibers)
            for (auto& link : fiber.links) link.edgeUuid = "11111111-1111-4111-8111-111111111111";

        GlobalLayoutParams unused = defaultParams();
        unused.followed.unusedLinkUuids.insert("11111111-1111-4111-8111-111111111111");
        const GlobalResult left =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, unused);
        QCOMPARE(left.links.size(), std::size_t(1));
        QVERIFY(left.links.front().notFollowed);
        QVERIFY(!left.links.front().suspect);
        QCOMPARE(left.suspectLinkCount, 0);
        // Both fibers are still placed: the crossing evidence alone decides
        // them, which only says the H fiber is outward of the V fiber.
        QVERIFY(findFiber(left, 900) && findFiber(left, 901));

        GlobalLayoutParams violated = defaultParams();
        violated.followed.violatedLinkUuids.insert("11111111-1111-4111-8111-111111111111");
        const GlobalResult broken =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, violated);
        QCOMPARE(broken.links.size(), std::size_t(1));
        QVERIFY(!broken.links.front().notFollowed);
        QVERIFY(broken.links.front().suspect);
        QCOMPARE(broken.suspectLinkCount, 1);

        // Selecting another solve is a different input: the digests differ, so
        // no memoized layout is reused across the two.
        QVERIFY(!(vc3d::fiber_map::digestGlobalInputs(fibers, umbilicus, unused) ==
                  vc3d::fiber_map::digestGlobalInputs(fibers, umbilicus, violated)));
        QVERIFY(!(vc3d::fiber_map::digestGlobalInputs(fibers, umbilicus, unused) ==
                  vc3d::fiber_map::digestGlobalInputs(fibers, umbilicus, defaultParams())));
    }

    void aFollowedSolvePlacesTheFibersItCoversAndOnlyThose()
    {
        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(40000);
        std::vector<InputFiber> fibers = adjacentPair(4000.0, 150.0, 0.3 * kTwoPi, 'V');

        // The run's answer: the H fiber two turns out, the V fiber three.
        GlobalLayoutParams followed = defaultParams();
        followed.followed.windings.emplace(fibers[0].id,
                                           vc3d::fiber_map::FollowedSolve::Winding{2, 0});
        followed.followed.windings.emplace(fibers[1].id,
                                           vc3d::fiber_map::FollowedSolve::Winding{3, 0});
        const GlobalResult placed =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, followed);
        const auto* h = findFiber(placed, fibers[0].id);
        const auto* v = findFiber(placed, fibers[1].id);
        QVERIFY(h && v);
        // Each fiber's winding range is its own angle plus the turn the run
        // assigned it, and the run's assignment is what anchored it.
        QCOMPARE(h->meta.anchor, GlobalAnchor::Primary);
        QCOMPARE(v->meta.anchor, GlobalAnchor::Primary);

        // Another winding for the same fiber moves it by exactly that many
        // turns and nothing else: the placement is the run's answer.
        GlobalLayoutParams shifted = followed;
        shifted.followed.windings[fibers[0].id].turns = 5;
        const GlobalResult moved = vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, shifted);
        const auto* movedH = findFiber(moved, fibers[0].id);
        QVERIFY(movedH);
        QVERIFY(std::abs((movedH->meta.windingLo - h->meta.windingLo) - 3.0) < 1e-6);
        // No crossing detection ran, so the map reports none of its own.
        QVERIFY(placed.crossingEvents.empty());

        // A fiber the run did not cover is not drawn: the map is of the
        // solve, and it is reported rather than silently missing.
        GlobalLayoutParams partial = defaultParams();
        partial.followed.windings.emplace(fibers[0].id,
                                          vc3d::fiber_map::FollowedSolve::Winding{2, 0});
        const GlobalResult half =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, partial);
        QVERIFY(findFiber(half, fibers[0].id));
        QVERIFY(!findFiber(half, fibers[1].id));
        QCOMPARE(half.unplaced.size(), std::size_t(1));
        QCOMPARE(half.unplaced.front().id, fibers[1].id);
        QCOMPARE(half.unplaced.front().reason, vc3d::fiber_map::UnplacedReason::NotInSolve);

        // The windings are an input: another run is another layout.
        QVERIFY(!(vc3d::fiber_map::digestGlobalInputs(fibers, umbilicus, followed) ==
                  vc3d::fiber_map::digestGlobalInputs(fibers, umbilicus, partial)));
    }

    // The run counts windings from its own seam, the map from its own
    // angle: fibers the run put a few degrees apart are drawn a few degrees
    // apart wherever they lie around the scroll, also across the map's own
    // branch cut (180 degrees) and across the run's seam.
    void aFollowedSolveIsDrawnInTheSeamItWasSolvedIn()
    {
        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(40000);
        const double degree = kTwoPi / 360.0;
        const double seam = -90.0 * degree;
        // {angle of the fiber, the run's winding for it}; each pair is 20
        // degrees apart in the run: within one turn of the seam for the
        // first pair, one turn on for the second, which straddles the seam.
        const std::vector<std::pair<double, std::int64_t>> placedAt{
            {170.0, 4}, {-170.0, 4}, {-100.0, 4}, {-80.0, 5}};
        std::vector<InputFiber> fibers;
        GlobalLayoutParams followed = defaultParams();
        followed.followed.chirality = 1;
        followed.followed.seamAngle = seam;
        for (std::size_t i = 0; i < placedAt.size(); ++i) {
            fibers.push_back(makeFiber(700 + i, QStringLiteral("s-%1").arg(i), 'V',
                                       verticalPoints(placedAt[i].first * degree, 4000.0, 29000.0, 31000.0, 25.0),
                                       {0, 40, 80}));
            followed.followed.windings.emplace(fibers.back().id,
                                               vc3d::fiber_map::FollowedSolve::Winding{placedAt[i].second, 0});
        }
        const GlobalResult placed = vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, followed);
        std::vector<double> winding;
        for (const auto& fiber : fibers) {
            const auto* found = findFiber(placed, fiber.id);
            QVERIFY(found);
            winding.push_back(found->meta.windingLo);
        }
        QVERIFY(std::abs((winding[1] - winding[0]) - 20.0 / 360.0) < 1e-6);
        QVERIFY(std::abs((winding[3] - winding[2]) - 20.0 / 360.0) < 1e-6);
        // 170 degrees to -100 degrees is 90 degrees on, in the same turn.
        QVERIFY(std::abs((winding[2] - winding[0]) - 90.0 / 360.0) < 1e-6);
    }

    // A run with a UV layout: the map draws the fibers the layout holds
    // where it put them, and the windings at the widths it gave them.
    void aFollowedSolveWithAUvLayoutIsDrawnOnIt()
    {
        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(40000);
        std::vector<InputFiber> fibers;
        GlobalLayoutParams followed = defaultParams();
        followed.followed.chirality = 1;
        for (std::size_t i = 0; i < 2; ++i) {
            fibers.push_back(makeFiber(720 + i, QStringLiteral("uv-%1").arg(i), 'V',
                                       verticalPoints(0.5 + 0.1 * double(i), 4000.0, 29000.0, 31000.0, 25.0),
                                       {0, 40, 80}));
            followed.followed.windings.emplace(fibers.back().id, vc3d::fiber_map::FollowedSolve::Winding{3, 0});
        }
        // The first fiber only: 2000 voxels long, laid out leaning a little.
        followed.followed.uvLines.emplace(fibers[0].id,
                                          vc3d::fiber_map::UvLine{{0.0, 2000.0}, {5000.0, 5100.0}, {100.0, 2100.0}});
        followed.followed.uvWidths = {{-1, 4000.0}, {0, 4500.0}, {1, 5000.0}};
        const GlobalResult placed = vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, followed);
        const auto* drawn = findFiber(placed, fibers[0].id);
        QVERIFY(drawn);
        QVERIFY(!findFiber(placed, fibers[1].id));
        QCOMPARE(placed.unplaced.size(), std::size_t(1));
        QCOMPARE(placed.unplaced.front().reason, vc3d::fiber_map::UnplacedReason::NotOnUvLayout);
        QCOMPARE(drawn->fiber.controlPoints.size(), std::size_t(3));
        const auto near = [](const QPointF& point, double x, double y) {
            return std::abs(point.x() - x) < 1.0 && std::abs(point.y() - y) < 1.0;
        };
        QVERIFY(near(drawn->fiber.controlPoints[0], 5000.0, 100.0));
        QVERIFY(near(drawn->fiber.controlPoints[1], 5050.0, 1100.0));
        QVERIFY(near(drawn->fiber.controlPoints[2], 5100.0, 2100.0));
        // A mark at every winding's lower border, numbered as the run does.
        QCOMPARE(placed.windings.size(), std::size_t(3));
        QCOMPARE(placed.windings[1].number, 0);
        QVERIFY(std::abs(placed.windings[1].xVx - 4000.0) < 1e-9);
        QVERIFY(std::abs(placed.windings[2].xVx - 8500.0) < 1e-9);
        // x is the distance along the sheet already: no radius re-scales it.
        QCOMPARE(placed.sheetPitchVx, 0.0);
        QCOMPARE(vc3d::fiber_map::sheetDistanceMonotoneVx(vc3d::fiber_map::sheetModelOf(placed), 5000.0), 5000.0);
        // A drawn point maps back to its source line point by the same layout.
        const std::vector<double> raw = vc3d::fiber_map::unrolledLineArclengths(
            fibers[0].linePoints, umbilicus, drawn->fiber, placed.rRefVx);
        QCOMPARE(raw.size(), fibers[0].linePoints.size());
        QVERIFY(std::abs(raw.back() - std::hypot(100.0, 2000.0)) < 1.0);
    }

    void adjacentLinkPlacesTheVerticalOneWindingInside()
    {
        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(40000);
        std::vector<InputFiber> fibers = adjacentPair(4000.0, 150.0, 0.3 * kTwoPi, 'V');
        addAdjacentLink(fibers[0], 1, fibers[1], 1);
        const GlobalResult result =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, defaultParams());
        const GlobalPlacedFiber* h = findFiber(result, 900);
        const GlobalPlacedFiber* v = findFiber(result, 901);
        QVERIFY(h && v);
        // The H arc spans half a turn and the link sits at its midpoint, so
        // the H fiber's winding AT the link is its start winding + 0.25.
        const double hAtLink = h->meta.windingLo + 0.25;
        QVERIFY2(std::abs((hAtLink - 1.0) - v->meta.windingLo) < 0.05,
                 qPrintable(QStringLiteral("H at link %1 V %2")
                                .arg(hAtLink)
                                .arg(v->meta.windingLo)));
        QCOMPARE(result.links.size(), std::size_t(1));
        QVERIFY(result.links.front().adjacent);
        QVERIFY(!result.links.front().suspect);
        QVERIFY(result.links.front().turnErr < 0.1);
        QCOMPARE(result.suspectLinkCount, 0);
    }

    // An adjacent link is not seam evidence: with the inner H fiber's link
    // to the V fiber made adjacent, the V fiber is linked to a tagged end on
    // one side only and is no longer certified on a kollesis, so the inner
    // encounter reads as the plain Outside crossing it geometrically is.
    void adjacentLinkDoesNotCertifyAKollesis()
    {
        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(40000);
        std::vector<InputFiber> fibers = kollesisSeam(false, 3, 3, false, true);
        int flipped = 0;
        for (InputFiber& fiber : fibers) {
            for (InputLink& link : fiber.links) {
                const bool innerPair = (fiber.id == 800 && link.branchFiberId == 802) ||
                                       (fiber.id == 802 && link.branchFiberId == 800);
                if (innerPair) {
                    link.adjacent = true;
                    ++flipped;
                }
            }
        }
        QCOMPARE(flipped, 2);
        const GlobalResult result =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, defaultParams());
        const GlobalPlacedFiber* v = findFiber(result, 802);
        QVERIFY(v != nullptr);
        QVERIFY(!v->meta.onKollesis);
        QCOMPARE(result.kollesisCrossingCount, 0);
        for (const auto& event : result.crossingEvents) {
            if (event.vFiberId == 802 && event.hFiberId == 800) {
                QVERIFY(!event.kollesis);
                QCOMPARE(event.kind, vc3d::fiber_map::winding::CrossingKind::Outside);
            }
        }
        // The adjacent link and the Outside crossing agree (W_H = W_V + 1),
        // so nothing is dropped and the link is not suspect.
        QCOMPARE(result.droppedCrossingCount, 0);
        QCOMPARE(result.suspectLinkCount, 0);
    }

    // The two files state different kinds for one pair (true on the H side,
    // an explicit false on the V side): an error, constraining nothing,
    // for the sync merge to arbitrate.
    void adjacentKindDisagreementIsAnError()
    {
        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(40000);
        std::vector<InputFiber> fibers = adjacentPair(4000.0, 150.0, 0.3 * kTwoPi, 'V');
        fibers[0].links.push_back({1, fibers[1].id, 1, false, true});
        fibers[1].links.push_back({1, fibers[0].id, 1, false, false});
        const GlobalResult result =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, defaultParams());
        QCOMPARE(result.links.size(), std::size_t(1));
        const vc3d::fiber_map::PlacedLink& link = result.links.front();
        QVERIFY(link.adjacentDisagrees);
        QVERIFY(link.suspect);
        QCOMPARE(result.suspectLinkCount, 1);
        const GlobalPlacedFiber* v = findFiber(result, 901);
        QVERIFY(v != nullptr);
        QVERIFY(!v->meta.linked);

    }

    // A pair that is not one H and one V has no inside: the link is an
    // error - suspect, counted, flagged - and constrains nothing, so the two
    // fibers are NOT tied to the same winding either (which an ordinary
    // link would have done). Both an H-H pair and an untagged one.
    void adjacentLinkBetweenSameKindIsAnErrorAndConstrainsNothing()
    {
        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(40000);
        for (const char otherTag : {'H', '?'}) {
            std::vector<InputFiber> fibers = adjacentPair(4000.0, 150.0, 0.3 * kTwoPi, otherTag);
            addAdjacentLink(fibers[0], 1, fibers[1], 1);
            const GlobalResult result =
                vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, defaultParams());
            QCOMPARE(result.links.size(), std::size_t(1));
            const vc3d::fiber_map::PlacedLink& link = result.links.front();
            QVERIFY(link.adjacent);
            QVERIFY(link.adjacentUnpaired);
            QVERIFY(link.suspect);
            QCOMPARE(result.suspectLinkCount, 1);
            // No constraint: the same inputs as an ORDINARY link tie the two
            // fibers to one winding; here nothing does, so the second fiber
            // is placed by radial order alone (an island) rather than pinned.
            const GlobalPlacedFiber* other = findFiber(result, 901);
            QVERIFY(other != nullptr);
            QVERIFY(!other->meta.linked);
        }
    }

    void everyFiberIsAccountedFor()
    {
        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(40000);
        std::vector<InputFiber> fibers =
            makeWeave(100, QStringLiteral("a-"), 30000.0, 4000.0, 300.0,
                      0.0, 1.5 * kTwoPi, {200, 900, 1600});
        // An unlinked fiber on the weave's own sheet, a little above it: no
        // crossings (the V fibers stop below its z), so it is an island whose
        // local radial ordering ties it back to the sheet.
        fibers.push_back(makeFiber(900, QStringLiteral("c-h-9"), 'H',
                                   arcPoints(30500.0, 4000.0, 300.0, 0.0, 0.8 * kTwoPi),
                                   {100, 800}));
        // And one with no geometry at all.
        InputFiber empty;
        empty.id = 901;
        empty.fileName = "broken.json";
        empty.label = QStringLiteral("broken");
        empty.hvTag = 'V';
        fibers.push_back(empty);

        const GlobalResult result =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, defaultParams());
        QCOMPARE(result.fibers.size(), std::size_t{5});
        QCOMPARE(result.unplaced.size(), std::size_t{1});
        QCOMPARE(result.unplaced.front().id, uint64_t{901});
        QCOMPARE(QString::fromStdString(result.unplaced.front().fileName),
                 QStringLiteral("broken.json"));

        const GlobalPlacedFiber* island = findFiber(result, 900);
        QVERIFY(island != nullptr);
        QCOMPARE(island->meta.anchor, GlobalAnchor::Radius);
        QVERIFY(!island->meta.linked);
        QCOMPARE(result.islandCount, 1);
        // Ties to the weave H fiber's own sheet: the island's winding range
        // starts 100 angular samples before the weave H fiber's domain.
        const GlobalPlacedFiber* weaveH = findFiber(result, 100);
        QVERIFY(weaveH != nullptr);
        QVERIFY2(std::abs(island->meta.windingLo -
                          (weaveH->meta.windingLo - 100.0 * kStep / kTwoPi)) < 0.01,
                 qPrintable(QStringLiteral("island %1 weave %2")
                                .arg(island->meta.windingLo)
                                .arg(weaveH->meta.windingLo)));

        for (const GlobalPlacedFiber& fiber : result.fibers) {
            QVERIFY(fiber.meta.windingHi >= fiber.meta.windingLo);
            QVERIFY(!fiber.fiber.runs.empty());
        }
    }

    // Linked crossings coincide on the global map exactly as they do on the
    // per-network panels, and the winding gridlines are numbered by the
    // winding coordinate with the innermost anchored winding at zero.
    void linksCoincideAndWindingsAreNumbered()
    {
        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(40000);
        const std::vector<InputFiber> fibers =
            makeWeave(100, QStringLiteral("a-"), 30000.0, 4000.0, 300.0,
                      -0.4, kTwoPi + 0.4, {100, 100 + kStepsPerTurn});
        const GlobalResult result =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, defaultParams());
        QCOMPARE(result.chirality, 1);
        QCOMPARE(result.fibers.size(), std::size_t{3});
        QCOMPARE(result.links.size(), std::size_t{2});
        QCOMPARE(result.suspectLinkCount, 0);
        for (const PlacedLink& link : result.links) {
            QVERIFY2(link.turnErr < 1e-9, qPrintable(QString::number(link.turnErr)));
            QVERIFY(std::abs(link.a.x() - link.b.x()) < vx(0.01));
            QVERIFY(std::abs(link.a.y() - link.b.y()) < vx(0.01));
        }
        // The two crossings sit one winding apart.
        QVERIFY(std::abs(std::abs(result.links[1].a.x() - result.links[0].a.x()) -
                         kTwoPi * result.rRefVx) < vx(0.05));

        QVERIFY(!result.windings.empty());
        for (std::size_t i = 0; i < result.windings.size(); ++i) {
            QVERIFY(result.windings[i].xVx >= result.x0Vx);
            QVERIFY(result.windings[i].xVx <= result.x1Vx);
            QVERIFY(std::abs(result.windings[i].xVx -
                             static_cast<double>(result.windings[i].number) *
                                 kTwoPi * result.rRefVx) < 1e-6);
            if (i > 0) {
                QCOMPARE(result.windings[i].number, result.windings[i - 1].number + 1);
            }
        }

        double minW = std::numeric_limits<double>::infinity();
        for (const GlobalPlacedFiber& fiber : result.fibers) {
            QCOMPARE(fiber.meta.anchor, GlobalAnchor::Primary);
            QVERIFY(fiber.meta.linked);
            minW = std::min(minW, fiber.meta.windingLo);
        }
        QVERIFY(minW >= 0.0);
        QVERIFY(minW < 1.0);

        // Determinism: same input, identical map.
        const GlobalResult repeat =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, defaultParams());
        QVERIFY(repeat.x0Vx == result.x0Vx);
        QVERIFY(repeat.x1Vx == result.x1Vx);
        QVERIFY(repeat.rRefVx == result.rRefVx);
        for (std::size_t f = 0; f < result.fibers.size(); ++f) {
            QCOMPARE(repeat.fibers[f].fiber.label, result.fibers[f].fiber.label);
            QCOMPARE(repeat.fibers[f].meta.windingLo, result.fibers[f].meta.windingLo);
        }
    }

    // A mirrored scroll fits the same sheet model: the winding coordinate
    // still grows outward, so the pitch keeps its sign and size.
    void sheetModelSurvivesMirroring()
    {
        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(40000);
        std::vector<InputFiber> fibers =
            makeWeave(100, QStringLiteral("a-"), 30000.0, 4000.0, 300.0,
                      -0.4, kTwoPi + 0.4, {100, 100 + kStepsPerTurn});
        const GlobalResult forward =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, defaultParams());
        for (InputFiber& fiber : fibers) {
            for (cv::Vec3d& point : fiber.linePoints) {
                point[1] = -point[1];
            }
            for (cv::Vec3d& point : fiber.controlPoints) {
                point[1] = -point[1];
            }
        }
        const GlobalResult mirrored =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, defaultParams());
        QCOMPARE(mirrored.chirality, -forward.chirality);
        QVERIFY(forward.sheetPitchVx > 0.0);
        QVERIFY2(std::abs(mirrored.sheetPitchVx - forward.sheetPitchVx) < 1e-6 * forward.sheetPitchVx,
                 qPrintable(QString::number(mirrored.sheetPitchVx)));
        QVERIFY(std::abs(mirrored.sheetRadius0Vx - forward.sheetRadius0Vx) < 1e-6 * forward.sheetRadius0Vx);
    }

    // A mirrored scroll (opposite chirality) produces the same map: the
    // winding coordinate still grows outward and crossings still coincide.
    void mirroredChiralityLaysOutTheSameMap()
    {
        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(40000);
        const std::vector<InputFiber> fibers = mirrored(
            makeWeave(100, QStringLiteral("a-"), 30000.0, 4000.0, 300.0,
                      -0.4, kTwoPi + 0.4, {100, 100 + kStepsPerTurn}));
        const GlobalResult result =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, defaultParams());
        QCOMPARE(result.chirality, -1);
        QCOMPARE(result.fibers.size(), std::size_t{3});
        QCOMPARE(result.suspectLinkCount, 0);
        for (const PlacedLink& link : result.links) {
            QVERIFY(link.turnErr < 1e-9);
            QVERIFY(std::abs(link.a.x() - link.b.x()) < vx(0.01));
        }
        double minW = std::numeric_limits<double>::infinity();
        for (const GlobalPlacedFiber& fiber : result.fibers) {
            minW = std::min(minW, fiber.meta.windingLo);
        }
        QVERIFY(minW >= 0.0);
        QVERIFY(minW < 1.0);
    }

    // The winding sense is settled by which sense the map contradicts less,
    // not by the data's vote: a weave whose links and crossings only agree
    // in one sense, beside two lone H fibers drawn as inward spirals (each
    // votes the other way, so the vote is wrong 2 to 1), lays out in the
    // weave's sense, reporting the vote it overrode and the other sense's
    // error count.
    void unstatedSenseIsSettledByErrorsNotByVote()
    {
        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(60000);
        const std::vector<InputFiber> fibers = decoyedWeave();
        // The deciding figures: the mirror's crossing contradictions with
        // the links left out, against the true sense's none.
        const GlobalResult mirror = vc3d::fiber_map::buildGlobalLayout(
            unlinked(fibers), umbilicus, sensedParams(-1));
        const int mirrorErrors = geometryContradictions(mirror);
        QVERIFY2(vc3d::fiber_map::chiralityComparisonDecisive(0, mirrorErrors),
                 qPrintable(QString::number(mirrorErrors)));
        const GlobalResult straight = vc3d::fiber_map::buildGlobalLayout(
            unlinked(fibers), umbilicus, sensedParams(1));
        QCOMPARE(geometryContradictions(straight), 0);
        // One net vote against +1 (two decoys to the weave's one).
        QCOMPARE(mirror.chiralityNetVotes, -1);
        const GlobalResult result =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, defaultParams());
        QCOMPARE(result.chiralityVote, -1);
        QCOMPARE(result.chiralityNetVotes, -1);
        QCOMPARE(result.chirality, 1);
        QCOMPARE(result.chiralityBasis, ChiralityBasis::Comparison);
        QCOMPARE(result.suspectCrossings.size(), std::size_t{0});
        QCOMPARE(result.suspectLinkCount, 0);
        QCOMPARE(result.comparedChiralityErrors, 0);
        QCOMPARE(result.rejectedChiralityErrors, mirrorErrors);
        // The kept map is the forced map of its sense, field for field.
        const GlobalResult same = vc3d::fiber_map::buildGlobalLayout(
            fibers, umbilicus, sensedParams(1));
        QCOMPARE(result.fibers.size(), same.fibers.size());
        for (std::size_t i = 0; i < result.fibers.size(); ++i) {
            QCOMPARE(result.fibers[i].fiber.label, same.fibers[i].fiber.label);
            QCOMPARE(result.fibers[i].meta.windingLo, same.fibers[i].meta.windingLo);
            QCOMPARE(result.fibers[i].meta.windingHi, same.fibers[i].meta.windingHi);
        }
        QCOMPARE(result.x0Vx, same.x0Vx);
        QCOMPARE(result.rRefVx, same.rRefVx);
    }

    // A stated sense is taken as given, right or wrong, and the vote is
    // still reported beside it.
    void statedSenseIsTakenAsGiven()
    {
        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(60000);
        const std::vector<InputFiber> fibers = decoyedWeave();
        const GlobalResult right = vc3d::fiber_map::buildGlobalLayout(
            fibers, umbilicus, sensedParams(1));
        QCOMPARE(right.chirality, 1);
        QCOMPARE(right.chiralityBasis, ChiralityBasis::Override);
        QCOMPARE(right.chiralityVote, -1);
        QCOMPARE(right.rejectedChiralityErrors, -1);
        QCOMPARE(right.suspectCrossings.size(), std::size_t{0});
        const GlobalResult wrong = vc3d::fiber_map::buildGlobalLayout(
            fibers, umbilicus, sensedParams(-1));
        QCOMPARE(wrong.chirality, -1);
        QCOMPARE(wrong.chiralityBasis, ChiralityBasis::Override);
        QCOMPARE(wrong.chiralityVote, -1);
        QVERIFY(!wrong.suspectCrossings.empty());
        // The two senses are different results.
        QVERIFY(!(vc3d::fiber_map::digestGlobalResult(right) ==
                  vc3d::fiber_map::digestGlobalResult(wrong)));
    }

    // Links do not decide the sense: a V fiber linked to the wrong turn of
    // its H fiber is a contradiction in the true sense and none in the
    // mirror, so on links the mirror would win - on one such link, on three
    // (each with its own H fiber), or on five on one H fiber. The geometry
    // of these fixtures orders nothing between turns, so the comparison
    // is a tie in every case and the vote decides; the map built in that
    // sense then reports the bad links as the errors they are. The margin
    // rule itself first.
    void aFewErrorsDoNotDecideTheSense()
    {
        using vc3d::fiber_map::chiralityComparisonDecisive;
        QVERIFY(!chiralityComparisonDecisive(0, 1));
        QVERIFY(!chiralityComparisonDecisive(0, 2));
        QVERIFY(chiralityComparisonDecisive(0, 3));
        QVERIFY(!chiralityComparisonDecisive(3, 6));
        QVERIFY(chiralityComparisonDecisive(3, 7));
        QVERIFY(!chiralityComparisonDecisive(5, 5));
        QVERIFY(!chiralityComparisonDecisive(5, 7));
        // PHerc0139 after the kb-214 edit: a 2-2 vote, 12 against 407.
        QVERIFY(chiralityComparisonDecisive(12, 407));

        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(60000);
        const auto check = [&](const std::vector<InputFiber>& fibers, int badLinks,
                               int expectedVotes) {
            // With the links in, the true sense pays for every bad link
            // and the mirror for none.
            const GlobalResult right =
                vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, sensedParams(1));
            const GlobalResult mirror =
                vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, sensedParams(-1));
            QCOMPARE(right.chiralityNetVotes, expectedVotes);
            QCOMPARE(contradictions(right), badLinks);
            QCOMPARE(contradictions(mirror), 0);
            // With the links out, neither sense contradicts anything.
            QCOMPARE(geometryContradictions(vc3d::fiber_map::buildGlobalLayout(
                         unlinked(fibers), umbilicus, sensedParams(1))),
                     0);
            QCOMPARE(geometryContradictions(vc3d::fiber_map::buildGlobalLayout(
                         unlinked(fibers), umbilicus, sensedParams(-1))),
                     0);
            const GlobalResult result =
                vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, defaultParams());
            QCOMPARE(result.chiralityVote, 1);
            QCOMPARE(result.chirality, 1);
            QCOMPARE(result.chiralityBasis, ChiralityBasis::Vote);
            QCOMPARE(result.comparedChiralityErrors, 0);
            QCOMPARE(result.rejectedChiralityErrors, 0);
            QCOMPARE(contradictions(result), badLinks);
        };
        check(wronglyLinkedPair(100, QStringLiteral("a-"), 30000.0), 1, 1);
        {
            std::vector<InputFiber> fibers = wronglyLinkedPair(100, QStringLiteral("a-"), 20000.0);
            for (const auto& [id, prefix, z] :
                 {std::make_tuple(200, QStringLiteral("b-"), 30000.0),
                  std::make_tuple(300, QStringLiteral("c-"), 40000.0)}) {
                const std::vector<InputFiber> more = wronglyLinkedPair(id, prefix, z);
                fibers.insert(fibers.end(), more.begin(), more.end());
            }
            check(fibers, 3, 3);
        }
        check(fiveWrongLinksOnOneFiber(), 5, 1);
    }

    // Both senses tied on errors: the vote decides, and says so.
    void tiedSensesFallToTheVote()
    {
        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(40000);
        // One H spiral and nothing to contradict it in either sense.
        std::vector<InputFiber> fibers;
        fibers.push_back(makeFiber(
            100, QStringLiteral("a-h-1"), 'H',
            arcPoints(30000.0, 4000.0, 300.0, 0.0, 1.5 * kTwoPi), {0, 1500}));
        const GlobalResult result =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, defaultParams());
        QCOMPARE(result.chiralityBasis, ChiralityBasis::Vote);
        QCOMPARE(result.chiralityVote, 1);
        QCOMPARE(result.chirality, 1);
        QCOMPARE(result.comparedChiralityErrors, 0);
        QCOMPARE(result.rejectedChiralityErrors, 0);
    }

    // Solving both senses leaves both senses' pair shards in the cache: a
    // later build of either stated sense finds every pair, and the
    // reported pair counts are the kept sense's own.
    void bothSensesAreMemoized()
    {
        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(60000);
        const std::vector<InputFiber> fibers = decoyedWeave();
        vc3d::fiber_map::GlobalLayoutCache cache;
        const GlobalResult cold =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, defaultParams(), &cache);
        QCOMPARE(cold.chirality, 1);
        QVERIFY(cache.lastStats().used);
        QCOMPARE(cache.lastStats().fibersReused, 0);
        QCOMPARE(cache.lastStats().fibersRecomputed, static_cast<int>(fibers.size()));
        const int pairs = cache.lastStats().pairsRecomputed;
        QVERIFY(pairs > 0);
        QCOMPARE(cache.lastStats().pairsReused, 0);
        for (const int sense : {1, -1}) {
            const GlobalResult warm = vc3d::fiber_map::buildGlobalLayout(
                fibers, umbilicus, sensedParams(sense), &cache);
            QCOMPARE(warm.chirality, sense);
            QCOMPARE(cache.lastStats().fibersRecomputed, 0);
            QCOMPARE(cache.lastStats().pairsRecomputed, 0);
            QCOMPARE(cache.lastStats().pairsReused, pairs);
        }
        const GlobalResult warm =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, defaultParams(), &cache);
        QCOMPARE(cache.lastStats().pairsRecomputed, 0);
        QCOMPARE(cache.lastStats().pairsReused, pairs);
        QVERIFY(vc3d::fiber_map::digestGlobalResult(warm) ==
                vc3d::fiber_map::digestGlobalResult(cold));
    }

    // Declarations are not gated on trust: an interpolated fiber's wrong
    // link and the crossings it contradicts are reported exactly as a traced
    // fiber's would be. Its evidence is attenuated uniformly, so the same
    // constraints fall.
    void interpolatedFibersDeclareLikeAnyOther()
    {
        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(40000);
        std::vector<InputFiber> fibers =
            makeWeave(100, QStringLiteral("a-"), 30000.0, 4000.0, 300.0,
                      -0.4, kTwoPi + 0.4, {100, 100 + kStepsPerTurn});
        // The deliberately wrong link: the H fiber's second crossing also
        // claims the first V fiber, one whole turn away.
        addLink(fibers[0], 1, fibers[1], 1);

        const GlobalResult trusted =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, defaultParams());
        QVERIFY(trusted.suspectLinkCount > 0);

        // Same geometry, same wrong link, the H fiber pure interpolation.
        std::vector<InputFiber> untrusted = fibers;
        untrusted[0].tracedSegments.assign(
            untrusted[0].controlPoints.size() - 1, false);
        const GlobalResult declared = vc3d::fiber_map::buildGlobalLayout(
            untrusted, umbilicus, defaultParams());
        QCOMPARE(declared.suspectLinkCount, trusted.suspectLinkCount);
        QCOMPARE(declared.droppedCrossingCount, trusted.droppedCrossingCount);
        QCOMPARE(declared.suspectCrossings.size(), trusted.suspectCrossings.size());
        QCOMPARE(declared.fibers.size(), trusted.fibers.size());
    }

    // Linked-network ids drive the dock grouping and the selection's network
    // co-highlight: components of the manual link graph, numbered by size
    // descending, -1 for unlinked fibers.
    void networkIdsNumberBySizeLargestFirst()
    {
        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(40000);
        // Two networks: 4 fibers (1 H + 3 V) and 3 fibers (1 H + 2 V), plus
        // one unlinked fiber.
        std::vector<InputFiber> fibers =
            makeWeave(100, QStringLiteral("a-"), 30000.0, 4000.0, 300.0,
                      0.0, 1.5 * kTwoPi, {200, 900, 1600});
        std::vector<InputFiber> small =
            makeWeave(200, QStringLiteral("b-"), 30000.0, 1500.0, 100.0,
                      0.0, 1.2 * kTwoPi, {150, 1100});
        fibers.insert(fibers.end(), small.begin(), small.end());
        fibers.push_back(makeFiber(900, QStringLiteral("c-h-9"), 'H',
                                   arcPoints(30500.0, 5000.0, 100.0, 0.0, 0.8 * kTwoPi),
                                   {100, 800}));
        const GlobalResult result =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, defaultParams());
        QCOMPARE(result.fibers.size(), std::size_t{8});
        for (const GlobalPlacedFiber& fiber : result.fibers) {
            const uint64_t id = fiber.fiber.id;
            if (id == 900) {
                QCOMPARE(fiber.meta.networkId, -1);
                QCOMPARE(fiber.meta.networkSize, 1);
            } else if (id >= 200) {
                QCOMPARE(fiber.meta.networkId, 1);
                QCOMPARE(fiber.meta.networkSize, 3);
            } else {
                QCOMPARE(fiber.meta.networkId, 0);
                QCOMPARE(fiber.meta.networkSize, 4);
            }
        }
    }

    // --- Memoization: a cached build is bit-identical to an uncached one,
    // only changed slots recompute, and every declared invalidation trigger
    // fires. The deep comparison is the exactness contract itself.
    void cacheMatchesUncachedBitIdentically()
    {
        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(40000);
        std::vector<InputFiber> fibers = cacheFixture();
        const GlobalLayoutParams params = defaultParams();

        const GlobalResult fresh =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, params);
        vc3d::fiber_map::GlobalLayoutCache cache;
        const GlobalResult cold =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, params, &cache);
        const GlobalResult warm =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, params, &cache);
        QVERIFY(vc3d::fiber_map::digestGlobalResult(cold) ==
                 vc3d::fiber_map::digestGlobalResult(fresh));
        QVERIFY(vc3d::fiber_map::digestGlobalResult(warm) ==
                 vc3d::fiber_map::digestGlobalResult(fresh));
        QCOMPARE(cache.lastStats().fibersRecomputed, 0);
        QCOMPARE(cache.lastStats().pairsRecomputed, 0);
        QVERIFY(cache.lastStats().pairsReused > 0);

        // Mutate one V fiber: only its slots recompute, and the result still
        // equals a from-scratch build of the mutated input.
        for (cv::Vec3d& point : fibers[2].linePoints) {
            point[2] += 40.0;
        }
        fibers[2].controlPoints[1] = fibers[2].linePoints[100];
        const GlobalResult freshMutated =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, params);
        const GlobalResult warmMutated =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, params, &cache);
        QVERIFY(vc3d::fiber_map::digestGlobalResult(warmMutated) ==
                 vc3d::fiber_map::digestGlobalResult(freshMutated));
        QCOMPARE(cache.lastStats().fibersRecomputed, 1);
        // The mutated fiber is a V: exactly its pairs (one per H fiber)
        // recompute.
        QCOMPARE(cache.lastStats().pairsRecomputed, 2);
        QVERIFY(cache.lastStats().pairsReused > 0);
    }

    void cacheInvalidationTriggers()
    {
        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(40000);
        const std::vector<InputFiber> fibers = cacheFixture();
        const GlobalLayoutParams params = defaultParams();
        vc3d::fiber_map::GlobalLayoutCache cache;
        (void)vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, params, &cache);

        // Umbilicus change invalidates prep and, through the chained keys,
        // every pair.
        std::vector<cv::Vec3f> movedUmbilicus = umbilicus;
        movedUmbilicus[20000][0] += 50.0f;
        const GlobalResult freshMoved =
            vc3d::fiber_map::buildGlobalLayout(fibers, movedUmbilicus, params);
        const GlobalResult warmMoved = vc3d::fiber_map::buildGlobalLayout(
            fibers, movedUmbilicus, params, &cache);
        QVERIFY(vc3d::fiber_map::digestGlobalResult(warmMoved) ==
                 vc3d::fiber_map::digestGlobalResult(freshMoved));
        QCOMPARE(cache.lastStats().fibersReused, 0);
        QCOMPARE(cache.lastStats().pairsReused, 0);

        // A detection parameter invalidates pairs but not prep.
        (void)vc3d::fiber_map::buildGlobalLayout(fibers, movedUmbilicus, params,
                                                 &cache);
        GlobalLayoutParams tightened = params;
        tightened.solver.zMergeVx *= 0.5;
        const GlobalResult freshTight = vc3d::fiber_map::buildGlobalLayout(
            fibers, movedUmbilicus, tightened);
        const GlobalResult warmTight = vc3d::fiber_map::buildGlobalLayout(
            fibers, movedUmbilicus, tightened, &cache);
        QVERIFY(vc3d::fiber_map::digestGlobalResult(warmTight) ==
                 vc3d::fiber_map::digestGlobalResult(freshTight));
        QCOMPARE(cache.lastStats().fibersRecomputed, 0);
        QCOMPARE(cache.lastStats().pairsReused, 0);

        // A geometry-only parameter touches no cached layer.
        GlobalLayoutParams smoother = tightened;
        smoother.smoothVx = vx(0.05);
        const GlobalResult freshSmooth = vc3d::fiber_map::buildGlobalLayout(
            fibers, movedUmbilicus, smoother);
        const GlobalResult warmSmooth = vc3d::fiber_map::buildGlobalLayout(
            fibers, movedUmbilicus, smoother, &cache);
        QVERIFY(vc3d::fiber_map::digestGlobalResult(warmSmooth) ==
                 vc3d::fiber_map::digestGlobalResult(freshSmooth));
        QCOMPARE(cache.lastStats().fibersRecomputed, 0);
        QCOMPARE(cache.lastStats().pairsRecomputed, 0);
    }

    void cacheHandlesAddRemoveRenameAndDuplicates()
    {
        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(40000);
        std::vector<InputFiber> fibers = cacheFixture();
        const GlobalLayoutParams params = defaultParams();
        vc3d::fiber_map::GlobalLayoutCache cache;
        (void)vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, params, &cache);

        // Rename: content unchanged, but the name is part of the identity, so
        // its slots recompute and the old ones are swept - and the result
        // still equals a fresh build.
        std::vector<InputFiber> renamed = fibers;
        renamed[1].fileName = "renamed.json";
        const GlobalResult freshRenamed =
            vc3d::fiber_map::buildGlobalLayout(renamed, umbilicus, params);
        const GlobalResult warmRenamed = vc3d::fiber_map::buildGlobalLayout(
            renamed, umbilicus, params, &cache);
        QVERIFY(vc3d::fiber_map::digestGlobalResult(warmRenamed) ==
                 vc3d::fiber_map::digestGlobalResult(freshRenamed));
        QCOMPARE(cache.lastStats().fibersRecomputed, 1);

        // Remove a fiber; then a build with the original set again must
        // recompute the removed fiber's slots (they were swept).
        std::vector<InputFiber> reduced = renamed;
        reduced.erase(reduced.begin());
        const GlobalResult freshReduced =
            vc3d::fiber_map::buildGlobalLayout(reduced, umbilicus, params);
        const GlobalResult warmReduced = vc3d::fiber_map::buildGlobalLayout(
            reduced, umbilicus, params, &cache);
        QVERIFY(vc3d::fiber_map::digestGlobalResult(warmReduced) ==
                 vc3d::fiber_map::digestGlobalResult(freshReduced));
        const GlobalResult warmRestored = vc3d::fiber_map::buildGlobalLayout(
            renamed, umbilicus, params, &cache);
        QCOMPARE(cache.lastStats().fibersRecomputed, 1);
        QVERIFY(vc3d::fiber_map::digestGlobalResult(warmRestored) ==
                 vc3d::fiber_map::digestGlobalResult(freshRenamed));

        // Duplicate fileNames disable the cache but not the build.
        std::vector<InputFiber> duplicated = fibers;
        duplicated[1].fileName = duplicated[0].fileName;
        const GlobalResult freshDup =
            vc3d::fiber_map::buildGlobalLayout(duplicated, umbilicus, params);
        const GlobalResult warmDup = vc3d::fiber_map::buildGlobalLayout(
            duplicated, umbilicus, params, &cache);
        QVERIFY(vc3d::fiber_map::digestGlobalResult(warmDup) ==
                 vc3d::fiber_map::digestGlobalResult(freshDup));
        QVERIFY(!cache.lastStats().used);
    }

    // A genuine multi-pair conflict, where WHICH edge each detected cycle
    // sacrifices depends on constraint order: the H fiber passes both V
    // fibers outside on its first turn, then regresses inward and passes
    // them inside on its second - an inward regression per pair, cycles
    // spanning both pairs. The cached replay must reproduce the same drops.
    void cacheReplayPreservesRepairTieBreaks()
    {
        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(40000);
        std::vector<InputFiber> fibers;
        std::vector<cv::Vec3d> regress;
        const double z = 30000.0;
        for (double theta = 0.05 * kTwoPi; theta <= 2.3 * kTwoPi; theta += kStep) {
            const double r = theta < 1.15 * kTwoPi ? 3400.0 : 2400.0;
            regress.push_back(cv::Vec3d(r * std::cos(theta), r * std::sin(theta), z));
        }
        const int lastIndex = static_cast<int>(regress.size()) - 1;
        fibers.push_back(makeFiber(1, QStringLiteral("h-regress"), 'H',
                                   std::move(regress), {10, lastIndex - 10}));
        // The sense is stated: solved in both, the mirrored map absorbs the
        // very conflict this fixture exists to create and would be kept for
        // its fewer errors. The two growing spirals still pin the data's
        // vote at +1 against the regressing fiber's radius drop.
        fibers.push_back(makeFiber(4, QStringLiteral("a-anchor"), 'H',
                                   arcPoints(z + 300.0, 5000.0, 400.0, 0.0,
                                             3.0 * kTwoPi),
                                   {100, 3000}));
        fibers.push_back(makeFiber(5, QStringLiteral("b-anchor"), 'H',
                                   arcPoints(z - 300.0, 5200.0, 400.0, 0.0,
                                             3.0 * kTwoPi),
                                   {100, 3000}));
        fibers.push_back(makeFiber(
            2, QStringLiteral("v-a"), 'V',
            verticalPoints(0.3 * kTwoPi, 3000.0, z - 500.0, z + 500.0, 4.0),
            {0, 125, 250}));
        fibers.push_back(makeFiber(
            3, QStringLiteral("v-b"), 'V',
            verticalPoints(0.4 * kTwoPi, 3000.0, z - 500.0, z + 500.0, 4.0),
            {0, 125, 250}));
        const GlobalLayoutParams params = sensedParams(1);
        const GlobalResult fresh =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, params);
        QCOMPARE(fresh.chirality, 1);
        QCOMPARE(fresh.chiralityVote, 1);
        // The fixture must actually conflict: the two inward-regression
        // drops are declared on the map.
        QCOMPARE(fresh.droppedCrossingCount, 2);
        vc3d::fiber_map::GlobalLayoutCache cache;
        (void)vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, params, &cache);
        const GlobalResult warm =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, params, &cache);
        QCOMPARE(cache.lastStats().pairsReused, 6);
        QCOMPARE(cache.lastStats().pairsRecomputed, 0);
        QVERIFY(vc3d::fiber_map::digestGlobalResult(warm) ==
                vc3d::fiber_map::digestGlobalResult(fresh));
    }

    // A chirality flip (every fiber mirrored) invalidates every pair shard,
    // and the cached result still equals a fresh build of the mirrored input.
    void cacheInvalidatesOnChiralityFlip()
    {
        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(40000);
        std::vector<InputFiber> fibers = cacheFixture();
        const GlobalLayoutParams params = defaultParams();
        vc3d::fiber_map::GlobalLayoutCache cache;
        (void)vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, params, &cache);
        for (InputFiber& fiber : fibers) {
            for (cv::Vec3d& point : fiber.linePoints) {
                point[1] = -point[1];
            }
            for (cv::Vec3d& point : fiber.controlPoints) {
                point[1] = -point[1];
            }
        }
        const GlobalResult fresh =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, params);
        QCOMPARE(fresh.chirality, -1);
        const GlobalResult warm =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, params, &cache);
        QCOMPARE(cache.lastStats().pairsReused, 0);
        QVERIFY(vc3d::fiber_map::digestGlobalResult(warm) ==
                vc3d::fiber_map::digestGlobalResult(fresh));
    }

    // Pairs with no crossings at all (disjoint z spans) cache and replay as
    // empty shards.
    void cacheReplaysEmptyShards()
    {
        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(40000);
        std::vector<InputFiber> fibers = cacheFixture();
        fibers.push_back(makeFiber(900, QStringLiteral("z-far"), 'H',
                                   arcPoints(38000.0, 4000.0, 300.0, 0.0, 0.8 * kTwoPi),
                                   {100, 800}));
        const GlobalLayoutParams params = defaultParams();
        const GlobalResult fresh =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, params);
        vc3d::fiber_map::GlobalLayoutCache cache;
        (void)vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, params, &cache);
        const GlobalResult warm =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, params, &cache);
        // The far fiber's pairs are all empty shards - reused like any other.
        QCOMPARE(cache.lastStats().pairsRecomputed, 0);
        QVERIFY(vc3d::fiber_map::digestGlobalResult(warm) ==
                vc3d::fiber_map::digestGlobalResult(fresh));
    }

    // The verification digest is sensitive to every semantic field class it
    // exists to guard - a mutation that dodges it would let a cache bug hide.
    void resultDigestIsSensitive()
    {
        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(40000);
        const std::vector<InputFiber> fibers = cacheFixture();
        const GlobalResult base =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, defaultParams());
        const ContentDigest baseline = vc3d::fiber_map::digestGlobalResult(base);
        {
            GlobalResult tweaked = base;
            tweaked.droppedCrossingCount += 1;
            QVERIFY(!(vc3d::fiber_map::digestGlobalResult(tweaked) == baseline));
        }
        {
            GlobalResult tweaked = base;
            tweaked.gatedSegmentCount += 1;
            QVERIFY(!(vc3d::fiber_map::digestGlobalResult(tweaked) == baseline));
        }
        {
            GlobalResult tweaked = base;
            QVERIFY(!tweaked.links.empty());
            tweaked.links[0].pending = !tweaked.links[0].pending;
            QVERIFY(!(vc3d::fiber_map::digestGlobalResult(tweaked) == baseline));
        }
        {
            GlobalResult tweaked = base;
            QVERIFY(!tweaked.links.empty());
            tweaked.links[0].adjacent = !tweaked.links[0].adjacent;
            QVERIFY(!(vc3d::fiber_map::digestGlobalResult(tweaked) == baseline));
        }
        {
            GlobalResult tweaked = base;
            QVERIFY(!tweaked.links.empty());
            tweaked.links[0].adjacentUnpaired = !tweaked.links[0].adjacentUnpaired;
            QVERIFY(!(vc3d::fiber_map::digestGlobalResult(tweaked) == baseline));
        }
        {
            GlobalResult tweaked = base;
            QVERIFY(!tweaked.links.empty());
            tweaked.links[0].adjacentDisagrees = !tweaked.links[0].adjacentDisagrees;
            QVERIFY(!(vc3d::fiber_map::digestGlobalResult(tweaked) == baseline));
        }
        {
            GlobalResult tweaked = base;
            tweaked.fibers[0].meta.networkSize += 1;
            QVERIFY(!(vc3d::fiber_map::digestGlobalResult(tweaked) == baseline));
        }
        {
            GlobalResult tweaked = base;
            tweaked.fibers[0].fiber.label += QStringLiteral("x");
            QVERIFY(!(vc3d::fiber_map::digestGlobalResult(tweaked) == baseline));
        }
        {
            GlobalResult tweaked = base;
            tweaked.fibers[0].fiber.id += 1;
            QVERIFY(!(vc3d::fiber_map::digestGlobalResult(tweaked) == baseline));
        }
        // Timings are the one deliberate exclusion: telemetry, not semantics.
        {
            GlobalResult tweaked = base;
            tweaked.solveMs += 100.0;
            QVERIFY(vc3d::fiber_map::digestGlobalResult(tweaked) == baseline);
        }
    }

    // The sheet model recovers an Archimedean weave's pitch and inner radius,
    // and the distance functions invert each other and integrate the modelled
    // radius over the angle.
    void sheetModelRecoversArchimedeanPitch()
    {
        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(40000);
        constexpr double kRadius = 4000.0;
        constexpr double kPitch = 300.0;
        const std::vector<InputFiber> fibers =
            makeWeave(100, QStringLiteral("a-"), 30000.0, kRadius, kPitch,
                      -0.4, kTwoPi + 0.4, {100, 100 + kStepsPerTurn});
        const GlobalResult result =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, defaultParams());
        QVERIFY(result.sheetPitchVx > 0.0);
        QVERIFY2(std::abs(result.sheetPitchVx - kPitch) < 0.02 * kPitch,
                 qPrintable(QString::number(result.sheetPitchVx)));
        // The fixture's radius at theta = 0 is kRadius; winding 0 sits at the
        // innermost anchored winding, within a turn of that angle, so the
        // fitted radius at winding 0 lands within one pitch of it.
        QVERIFY2(std::abs(result.sheetRadius0Vx - kRadius) < 1.5 * kPitch,
                 qPrintable(QString::number(result.sheetRadius0Vx)));

        const vc3d::fiber_map::SheetModel model = vc3d::fiber_map::sheetModelOf(result);
        QCOMPARE(model.rRefVx, result.rRefVx);
        QCOMPARE(vc3d::fiber_map::sheetDistanceVx(model, 0.0), 0.0);
        // One winding out along the map is the integral of r over one turn.
        const double circumference = kTwoPi * result.rRefVx;
        const double oneTurn = vc3d::fiber_map::sheetDistanceVx(model, circumference);
        QVERIFY(std::abs(oneTurn - kTwoPi * (result.sheetRadius0Vx +
                                            0.5 * result.sheetPitchVx)) < 1e-6);
        // Outer windings are longer than inner ones, and the map's own
        // arclength lies between them.
        const double secondTurn =
            vc3d::fiber_map::sheetDistanceVx(model, 2.0 * circumference) - oneTurn;
        QVERIFY(secondTurn > oneTurn);
        // Round trip through the inverse, on both sides of winding 0.
        for (double x : {-0.5 * circumference, 0.0, 0.3 * circumference,
                         2.7 * circumference}) {
            const double distance = vc3d::fiber_map::sheetDistanceVx(model, x);
            const double back = vc3d::fiber_map::sheetXForDistanceVx(model, distance);
            QVERIFY2(std::abs(back - x) < 1e-6,
                     qPrintable(QStringLiteral("%1 -> %2 -> %3").arg(x).arg(distance).arg(back)));
        }
        // A distance no positive radius can reach has no position.
        QVERIFY(std::isnan(vc3d::fiber_map::sheetXForDistanceVx(model, -1e12)));

        // The scaling the scene is drawn with agrees with the sheet distance
        // wherever the modelled radius is positive, continues at the map's
        // own scale below that floor, and inverts everywhere.
        const double xFloor = -(model.radius0Vx / model.pitchVx) * circumference;
        for (double x : {-0.5 * circumference, 0.0, 0.3 * circumference,
                         2.7 * circumference}) {
            QVERIFY(std::abs(vc3d::fiber_map::sheetDistanceMonotoneVx(model, x) -
                             vc3d::fiber_map::sheetDistanceVx(model, x)) < 1e-6);
        }
        const double distanceFloor = vc3d::fiber_map::sheetDistanceVx(model, xFloor);
        for (double below : {1.0, 3.0 * circumference}) {
            const double x = xFloor - below;
            const double distance = vc3d::fiber_map::sheetDistanceMonotoneVx(model, x);
            QVERIFY2(std::abs(distance - (distanceFloor - below)) < 1e-6,
                     qPrintable(QString::number(distance)));
            QVERIFY2(std::abs(vc3d::fiber_map::sheetXForDistanceMonotoneVx(model, distance) -
                              x) < 1e-6,
                     qPrintable(QString::number(distance)));
        }
        QCOMPARE(vc3d::fiber_map::sheetDomainFloorXVx(model), xFloor);
        // At the floor and one ulp either side the round trip lands on the
        // floor to rounding (the quadratic is flat there, so no better).
        for (double distance : {std::nextafter(distanceFloor, -1e300), distanceFloor,
                                std::nextafter(distanceFloor, 1e300)}) {
            const double back = vc3d::fiber_map::sheetXForDistanceMonotoneVx(model, distance);
            QVERIFY2(std::abs(back - xFloor) < 1e-6 * std::abs(xFloor),
                     qPrintable(QStringLiteral("%1 -> %2").arg(distance, 0, 'g', 17).arg(back)));
        }
        // Hand-built degenerate models map as the identity, floorless.
        for (const vc3d::fiber_map::SheetModel degenerate :
             {vc3d::fiber_map::SheetModel{0.0, 4000.0, 300.0},
              vc3d::fiber_map::SheetModel{4000.0, 0.0, 300.0},
              vc3d::fiber_map::SheetModel{4000.0, -1.0, 300.0}}) {
            QVERIFY(std::isinf(vc3d::fiber_map::sheetDomainFloorXVx(degenerate)));
            QCOMPARE(vc3d::fiber_map::sheetDistanceMonotoneVx(degenerate, 123.5), 123.5);
            QCOMPARE(vc3d::fiber_map::sheetXForDistanceMonotoneVx(degenerate, 123.5), 123.5);
        }
        double previous = -std::numeric_limits<double>::infinity();
        for (int step = -40; step <= 60; ++step) {
            const double x = xFloor + 0.1 * static_cast<double>(step) * circumference;
            const double distance = vc3d::fiber_map::sheetDistanceMonotoneVx(model, x);
            QVERIFY(distance > previous);
            QVERIFY(std::abs(vc3d::fiber_map::sheetXForDistanceMonotoneVx(model, distance) -
                             x) < 1e-6 * std::max(1.0, std::abs(x)));
            previous = distance;
        }

        // A vanishingly small positive pitch must not lose the answer to
        // cancellation: the inverse tends smoothly to the linear case.
        {
            const vc3d::fiber_map::SheetModel tiny{4000.0, 4000.0, 1e-14};
            const double x = kTwoPi * 4000.0;
            const double distance = vc3d::fiber_map::sheetDistanceVx(tiny, x);
            const double back = vc3d::fiber_map::sheetXForDistanceVx(tiny, distance);
            QVERIFY2(std::abs(back - x) < 1e-6 * x, qPrintable(QString::number(back)));
        }

        // The model is part of the result's identity.
        const ContentDigest baseline = vc3d::fiber_map::digestGlobalResult(result);
        GlobalResult tweaked = result;
        tweaked.sheetPitchVx += 1.0;
        QVERIFY(!(vc3d::fiber_map::digestGlobalResult(tweaked) == baseline));
        tweaked = result;
        tweaked.sheetRadius0Vx += 1.0;
        QVERIFY(!(vc3d::fiber_map::digestGlobalResult(tweaked) == baseline));
    }

    // Too little winding span to fix a slope: the model falls back to the
    // reference radius with no pitch, and sheet distance is then exactly the
    // map's arclength.
    void sheetModelFallsBackWithoutWindingSpan()
    {
        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(40000);
        const std::vector<InputFiber> fibers =
            makeWeave(100, QStringLiteral("a-"), 30000.0, 4000.0, 300.0,
                      -0.1, 0.8, {10, 120});
        const GlobalResult result =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, defaultParams());
        QVERIFY(!result.fibers.empty());
        // The fallback under test is the short winding span, not an absence
        // of anchored fibers: the fit saw samples and had too little span.
        double lo = std::numeric_limits<double>::infinity();
        double hi = -std::numeric_limits<double>::infinity();
        int anchored = 0;
        for (const GlobalPlacedFiber& fiber : result.fibers) {
            if (fiber.meta.anchor == GlobalAnchor::Unresolved) {
                continue;
            }
            ++anchored;
            lo = std::min(lo, fiber.meta.windingLo);
            hi = std::max(hi, fiber.meta.windingHi);
        }
        QVERIFY(anchored > 0);
        QVERIFY2(hi - lo < 0.5, qPrintable(QString::number(hi - lo)));
        QCOMPARE(result.sheetPitchVx, 0.0);
        QCOMPARE(result.sheetRadius0Vx, result.rRefVx);
        const vc3d::fiber_map::SheetModel model = vc3d::fiber_map::sheetModelOf(result);
        const double x = 0.37 * kTwoPi * result.rRefVx;
        QVERIFY(std::abs(vc3d::fiber_map::sheetDistanceVx(model, x) - x) < 1e-9);
        QVERIFY(std::abs(vc3d::fiber_map::sheetXForDistanceVx(model, x) - x) < 1e-9);
        // So the scene is drawn at the map's own scale, floorless.
        QVERIFY(std::isinf(vc3d::fiber_map::sheetDomainFloorXVx(model)));
        QVERIFY(std::abs(vc3d::fiber_map::sheetDistanceMonotoneVx(model, x) - x) < 1e-9);
        QVERIFY(std::abs(vc3d::fiber_map::sheetXForDistanceMonotoneVx(model, x) - x) < 1e-9);
    }

    // Equal labels tie-break by fileName, never by the runtime id: swapping
    // ids between builds must not move anything.
    void equalLabelOrderSurvivesIdSwap()
    {
        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(40000);
        std::vector<InputFiber> fibers = cacheFixture();
        fibers[0].label = fibers[1].label;
        std::vector<InputFiber> swapped = fibers;
        std::swap(swapped[0].id, swapped[1].id);
        // Links reference ids; the swap must follow them to keep the same
        // physical links.
        for (InputFiber& fiber : swapped) {
            for (InputLink& link : fiber.links) {
                if (link.branchFiberId == fibers[0].id) {
                    link.branchFiberId = fibers[1].id;
                } else if (link.branchFiberId == fibers[1].id) {
                    link.branchFiberId = fibers[0].id;
                }
            }
        }
        const GlobalResult a =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, defaultParams());
        const GlobalResult b =
            vc3d::fiber_map::buildGlobalLayout(swapped, umbilicus, defaultParams());
        QCOMPARE(a.fibers.size(), b.fibers.size());
        for (std::size_t i = 0; i < a.fibers.size(); ++i) {
            QCOMPARE(b.fibers[i].fiber.fileName, a.fibers[i].fiber.fileName);
            QCOMPARE(b.fibers[i].meta.windingLo, a.fibers[i].meta.windingLo);
            QCOMPARE(b.fibers[i].meta.windingHi, a.fibers[i].meta.windingHi);
        }
    }

    // The fixture helper itself fails loudly on a bad control index, in
    // every build type - a broken fixture must never silently read past its
    // line points (the bug this guards against shipped once).
    void fixtureHelperRejectsBadControlIndices()
    {
        bool threw = false;
        try {
            (void)makeFiber(999, QStringLiteral("bad"), 'H',
                            arcPoints(30000.0, 4000.0, 300.0, 0.0, 2.0),
                            {100, 400});
        } catch (const std::out_of_range&) {
            threw = true;
        }
        QVERIFY(threw);
    }

    // No umbilicus: nothing can be unrolled, and EVERY fiber - not just the
    // geometryless one - is reported unplaceable rather than silently absent.
    void noUmbilicusReportsEveryFiberUnplaceable()
    {
        InputFiber empty;
        empty.id = 901;
        empty.fileName = "broken.json";
        empty.label = QStringLiteral("broken");
        InputFiber whole = makeFiber(902, QStringLiteral("whole"), 'H',
                                     arcPoints(30000.0, 4000.0, 300.0, 0.0, 2.0),
                                     {100, 399});
        const GlobalResult result = vc3d::fiber_map::buildGlobalLayout(
            {empty, whole}, {}, defaultParams());
        QVERIFY(result.fibers.empty());
        QCOMPARE(result.unplaced.size(), std::size_t{2});
        QCOMPARE(result.unplaced.front().reason, vc3d::fiber_map::UnplacedReason::NoUmbilicus);
    }

    // Geometry too degenerate to draw is unplaceable too: a one-point trace
    // must not become a placed fiber the map never shows.
    void degenerateGeometryIsReportedUnplaceable()
    {
        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(40000);
        std::vector<InputFiber> fibers =
            makeWeave(100, QStringLiteral("a-"), 30000.0, 4000.0, 300.0,
                      0.0, 1.5 * kTwoPi, {200, 900, 1600});
        InputFiber dot;
        dot.id = 903;
        dot.fileName = "dot.json";
        dot.label = QStringLiteral("dot");
        dot.hvTag = 'V';
        dot.linePoints.push_back(cv::Vec3d(4000.0, 0.0, 30000.0));
        dot.controlPoints.push_back(dot.linePoints.front());
        fibers.push_back(dot);
        const GlobalResult result =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, defaultParams());
        QCOMPARE(result.fibers.size(), std::size_t{4});
        QCOMPARE(result.unplaced.size(), std::size_t{1});
        QCOMPARE(result.unplaced.front().id, uint64_t{903});
        QVERIFY(findFiber(result, 903) == nullptr);
    }

    // --- Kollesis terminations: a display-only per-control-point flag that
    // must reach the placed fiber aligned to its control points, must not
    // touch the geometry cache keys, and must move both session digests.
    void kollesisTerminationsReachThePlacedFiberWithoutRecomputingGeometry()
    {
        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(40000);
        const GlobalLayoutParams params = defaultParams();
        std::vector<InputFiber> fibers = cacheFixture();
        const uint64_t taggedId = fibers.front().id;
        const std::size_t controlCount = fibers.front().controlPoints.size();
        QVERIFY(controlCount >= 2);

        vc3d::fiber_map::GlobalLayoutCache cache;
        const GlobalResult untagged =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, params, &cache);
        const GlobalPlacedFiber* plain = findFiber(untagged, taggedId);
        QVERIFY(plain != nullptr);
        QCOMPARE(plain->fiber.kollesisTerminations.size(), plain->fiber.controlPoints.size());
        QVERIFY(std::none_of(plain->fiber.kollesisTerminations.begin(),
                             plain->fiber.kollesisTerminations.end(),
                             [](bool tagged) { return tagged; }));

        fibers.front().kollesisTerminations.assign(controlCount, false);
        fibers.front().kollesisTerminations.back() = true;
        const GlobalResult tagged =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, params, &cache);
        const GlobalPlacedFiber* placed = findFiber(tagged, taggedId);
        QVERIFY(placed != nullptr);
        QCOMPARE(placed->fiber.kollesisTerminations.size(), placed->fiber.controlPoints.size());
        QVERIFY(placed->fiber.kollesisTerminations.back());
        QVERIFY(!placed->fiber.kollesisTerminations.front());
        // Same geometry: every cached slot was reused.
        QCOMPARE(cache.lastStats().fibersRecomputed, 0);
        QCOMPARE(cache.lastStats().pairsRecomputed, 0);
        // Still an input change the memoization check must see, on both sides.
        QVERIFY(!(vc3d::fiber_map::digestGlobalInputs(fibers, umbilicus, params) ==
                  vc3d::fiber_map::digestGlobalInputs(cacheFixture(), umbilicus, params)));
        QVERIFY(!(vc3d::fiber_map::digestGlobalResult(tagged) ==
                  vc3d::fiber_map::digestGlobalResult(untagged)));

        // A flag vector that does not match the control points is ignored
        // rather than read misaligned: it still carries a true flag, so a
        // prefix copy would be caught.
        fibers.front().kollesisTerminations.front() = true;
        fibers.front().kollesisTerminations.pop_back();
        const GlobalResult mismatched =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, params, &cache);
        const GlobalPlacedFiber* ignored = findFiber(mismatched, taggedId);
        QVERIFY(ignored != nullptr);
        QCOMPARE(ignored->fiber.kollesisTerminations.size(), ignored->fiber.controlPoints.size());
        QVERIFY(std::none_of(ignored->fiber.kollesisTerminations.begin(),
                             ignored->fiber.kollesisTerminations.end(),
                             [](bool flagged) { return flagged; }));
    }

    // --- Break tags: display-only like the kollesis flag, but they also shape
    // the placed runs: the span between two consecutive tagged points is a
    // gap run, bounded exactly at the controls, and a lone tag is only a rim.
    void breakTagsMakeGapRunsWithoutRecomputingGeometry()
    {
        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(40000);
        const GlobalLayoutParams params = defaultParams();
        std::vector<InputFiber> fibers = cacheFixture();
        const uint64_t taggedId = fibers.front().id;
        const std::size_t controlCount = fibers.front().controlPoints.size();
        QVERIFY(controlCount >= 3);

        vc3d::fiber_map::GlobalLayoutCache cache;
        const GlobalResult untagged =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, params, &cache);
        const GlobalPlacedFiber* plain = findFiber(untagged, taggedId);
        QVERIFY(plain != nullptr);
        QCOMPARE(plain->fiber.breaks.size(), plain->fiber.controlPoints.size());
        QVERIFY(std::none_of(plain->fiber.runs.begin(), plain->fiber.runs.end(),
                             [](const vc3d::fiber_map::Run& run) { return run.gap; }));
        const std::size_t plainRunCount = plain->fiber.runs.size();

        // A lone break: the flag reaches the placed fiber, no run is a gap,
        // but both session digests move (the rim is drawn from the flag).
        fibers.front().breaks.assign(controlCount, false);
        fibers.front().breaks[1] = true;
        const GlobalResult lone =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, params, &cache);
        const GlobalPlacedFiber* lonePlaced = findFiber(lone, taggedId);
        QVERIFY(lonePlaced != nullptr);
        QVERIFY(lonePlaced->fiber.breaks[1]);
        QVERIFY(std::none_of(lonePlaced->fiber.runs.begin(), lonePlaced->fiber.runs.end(),
                             [](const vc3d::fiber_map::Run& run) { return run.gap; }));
        QCOMPARE(lonePlaced->fiber.runs.size(), plainRunCount);
        QCOMPARE(cache.lastStats().fibersRecomputed, 0);
        QCOMPARE(cache.lastStats().pairsRecomputed, 0);
        QVERIFY(!(vc3d::fiber_map::digestGlobalInputs(fibers, umbilicus, params) ==
                  vc3d::fiber_map::digestGlobalInputs(cacheFixture(), umbilicus, params)));
        QVERIFY(!(vc3d::fiber_map::digestGlobalResult(lone) ==
                  vc3d::fiber_map::digestGlobalResult(untagged)));

        // A gap span (the span descriptor carries the gap tag; the map reads
        // the span flag, not the pair of rings): exactly one gap run, bounded
        // by controls 1 and 2. The layout's own geometry is unchanged by the
        // tag: the runs are re-partitioned, but the set of drawn/seeded
        // segments is the same, so the gap heat map (which seeds from
        // run.points) sees no difference. Still no geometry recomputation.
        fibers.front().breaks[2] = true;
        fibers.front().gapSegments.assign(controlCount - 1, false);
        fibers.front().gapSegments[1] = true;
        const GlobalResult gapped =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, params, &cache);
        const GlobalPlacedFiber* placed = findFiber(gapped, taggedId);
        QVERIFY(placed != nullptr);
        QCOMPARE(cache.lastStats().fibersRecomputed, 0);
        std::vector<std::size_t> gapRuns;
        for (std::size_t i = 0; i < placed->fiber.runs.size(); ++i) {
            if (placed->fiber.runs[i].gap) {
                gapRuns.push_back(i);
            }
        }
        QCOMPARE(gapRuns.size(), std::size_t{1});
        const std::size_t gapIndex = gapRuns.front();
        const vc3d::fiber_map::Run& gapRun = placed->fiber.runs[gapIndex];
        QCOMPARE(gapRun.firstControl, 1);
        QCOMPARE(gapRun.lastControl, 2);
        QVERIFY(gapRun.points.size() >= 2);
        const auto segmentsOf = [](const vc3d::fiber_map::PlacedFiber& fiber) {
            std::set<std::tuple<long long, long long, long long, long long>> segments;
            const auto key = [](const QPointF& a, const QPointF& b) {
                return std::make_tuple(std::llround(a.x() * 1000.0), std::llround(a.y() * 1000.0),
                                       std::llround(b.x() * 1000.0), std::llround(b.y() * 1000.0));
            };
            for (const vc3d::fiber_map::Run& run : fiber.runs) {
                for (std::size_t i = 1; i < run.points.size(); ++i) {
                    segments.insert(key(run.points[i - 1], run.points[i]));
                }
            }
            return segments;
        };
        QVERIFY(segmentsOf(placed->fiber) == segmentsOf(plain->fiber));

        // Drawing trims the gap run and its neighbours to the shared controls
        // exactly, while the raw runs keep their one-sample overlap.
        const auto near = [](const QPointF& a, const QPointF& b) {
            return std::hypot(a.x() - b.x(), a.y() - b.y()) < 1e-6;
        };
        const std::vector<QPointF> gapDisplay =
            vc3d::fiber_map::displayRunPoints(placed->fiber, gapIndex);
        QVERIFY(gapDisplay.size() >= 2);
        QVERIFY(near(gapDisplay.front(), placed->fiber.controlPoints[1]));
        QVERIFY(near(gapDisplay.back(), placed->fiber.controlPoints[2]));
        QVERIFY(gapIndex > 0 || gapIndex + 1 < placed->fiber.runs.size());
        if (gapIndex > 0) {
            const std::vector<QPointF> before =
                vc3d::fiber_map::displayRunPoints(placed->fiber, gapIndex - 1);
            QVERIFY(near(before.back(), placed->fiber.controlPoints[1]));
            QVERIFY(!near(placed->fiber.runs[gapIndex - 1].points.back(),
                          placed->fiber.controlPoints[1]));
        }
        if (gapIndex + 1 < placed->fiber.runs.size()) {
            const std::vector<QPointF> after =
                vc3d::fiber_map::displayRunPoints(placed->fiber, gapIndex + 1);
            QVERIFY(near(after.front(), placed->fiber.controlPoints[2]));
            QVERIFY(!near(placed->fiber.runs[gapIndex + 1].points.front(),
                          placed->fiber.controlPoints[2]));
        }
        // A run away from every gap draws its own points unchanged.
        for (std::size_t i = 0; i < placed->fiber.runs.size(); ++i) {
            const bool touchesGap = placed->fiber.runs[i].gap ||
                                    (i > 0 && placed->fiber.runs[i - 1].gap) ||
                                    (i + 1 < placed->fiber.runs.size() &&
                                     placed->fiber.runs[i + 1].gap);
            if (!touchesGap) {
                QVERIFY(vc3d::fiber_map::displayRunPoints(placed->fiber, i) ==
                        placed->fiber.runs[i].points);
            }
        }
        QVERIFY(!(vc3d::fiber_map::digestGlobalResult(gapped) ==
                  vc3d::fiber_map::digestGlobalResult(lone)));

        // A mismatched flag vector is ignored, not read misaligned.
        fibers.front().breaks.pop_back();
        fibers.front().gapSegments.pop_back();
        const GlobalResult mismatched =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, params, &cache);
        const GlobalPlacedFiber* ignored = findFiber(mismatched, taggedId);
        QVERIFY(ignored != nullptr);
        QVERIFY(std::none_of(ignored->fiber.breaks.begin(), ignored->fiber.breaks.end(),
                             [](bool flagged) { return flagged; }));
        QVERIFY(std::none_of(ignored->fiber.runs.begin(), ignored->fiber.runs.end(),
                             [](const vc3d::fiber_map::Run& run) { return run.gap; }));
    }

    // --- Damaged spans: a third display-only span style, drawn as its own
    // run, never together with a gap, and hashed into the session digests.
    void damagedSpansMakeTheirOwnRuns()
    {
        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(40000);
        const GlobalLayoutParams params = defaultParams();
        std::vector<InputFiber> fibers = cacheFixture();
        const uint64_t id = fibers.front().id;
        const std::size_t controlCount = fibers.front().controlPoints.size();
        QVERIFY(controlCount >= 3);

        vc3d::fiber_map::GlobalLayoutCache cache;
        const GlobalResult plain =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, params, &cache);
        fibers.front().damagedSegments.assign(controlCount - 1, false);
        fibers.front().damagedSegments[0] = true;
        const GlobalResult damaged =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, params, &cache);
        const GlobalPlacedFiber* placed = findFiber(damaged, id);
        QVERIFY(placed != nullptr);
        QCOMPARE(cache.lastStats().fibersRecomputed, 0);
        std::size_t damagedRuns = 0;
        for (const vc3d::fiber_map::Run& run : placed->fiber.runs) {
            if (run.damaged) {
                ++damagedRuns;
                QVERIFY(!run.gap);
                QCOMPARE(run.firstControl, 0);
                QCOMPARE(run.lastControl, 1);
            }
        }
        QCOMPARE(damagedRuns, std::size_t{1});
        // Drawn exactly to its controls, like a gap run, and its neighbour
        // stops at the shared control instead of overlapping into it.
        {
            const auto near = [](const QPointF& a, const QPointF& b) {
                return std::hypot(a.x() - b.x(), a.y() - b.y()) < 1e-6;
            };
            const std::vector<QPointF> shown = vc3d::fiber_map::displayRunPoints(placed->fiber, 0);
            QVERIFY(shown.size() >= 2);
            QVERIFY(near(shown.front(), placed->fiber.controlPoints[0]));
            QVERIFY(near(shown.back(), placed->fiber.controlPoints[1]));
            QVERIFY(placed->fiber.runs.size() >= 2);
            const std::vector<QPointF> after = vc3d::fiber_map::displayRunPoints(placed->fiber, 1);
            QVERIFY(near(after.front(), placed->fiber.controlPoints[1]));
            QVERIFY(!near(placed->fiber.runs[1].points.front(), placed->fiber.controlPoints[1]));
        }
        QVERIFY(!(vc3d::fiber_map::digestGlobalInputs(fibers, umbilicus, params) ==
                  vc3d::fiber_map::digestGlobalInputs(cacheFixture(), umbilicus, params)));
        QVERIFY(!(vc3d::fiber_map::digestGlobalResult(damaged) ==
                  vc3d::fiber_map::digestGlobalResult(plain)));

        // The gap wins where both flags are set on the same span.
        fibers.front().gapSegments.assign(controlCount - 1, false);
        fibers.front().gapSegments[0] = true;
        const GlobalResult both =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, params, &cache);
        const GlobalPlacedFiber* bothPlaced = findFiber(both, id);
        QVERIFY(bothPlaced != nullptr);
        for (const vc3d::fiber_map::Run& run : bothPlaced->fiber.runs) {
            QVERIFY(!run.damaged);
        }
        QVERIFY(std::any_of(bothPlaced->fiber.runs.begin(), bothPlaced->fiber.runs.end(),
                            [](const vc3d::fiber_map::Run& run) { return run.gap; }));
    }

    // A folded pair's crossings are read together: one group with a verdict,
    // every event carried out for inspection, no rings while the map honours
    // the verdict - and the verdict recovers the winding gap of one.
    void foldedPairIsReadAsOneGroup()
    {
        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(40000);
        for (const bool mirror : {false, true}) {
            std::vector<InputFiber> fibers = hairpinPair(false);
            if (mirror) {
                fibers = mirrored(fibers);
            }
            const GlobalResult result =
                vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, defaultParams());
            QCOMPARE(result.crossingEvents.size(), std::size_t{3});
            QCOMPARE(result.crossingGroups.size(), std::size_t{1});
            const auto& group = result.crossingGroups.front();
            QCOMPARE(group.hFiberId, uint64_t{700});
            QCOMPARE(group.vFiberId, uint64_t{701});
            QCOMPARE(group.multiplicity, 3);
            QCOMPARE(group.insideCount, 2);
            QVERIFY(group.mixedSigns);
            QVERIFY(group.hasVerdict);
            QCOMPARE(group.verdict, vc3d::fiber_map::winding::CrossingKind::Outside);
            QCOMPARE(group.members.size(), std::size_t{3});
            for (const auto& event : result.crossingEvents) {
                QCOMPARE(event.status, vc3d::fiber_map::winding::CrossingStatus::InGroup);
                QCOMPARE(event.groupId, 0LL);
                QCOMPARE(event.hFiberId, uint64_t{700});
            }
            QCOMPARE(result.traversalGroupCount, 1);
            QCOMPARE(result.declaredGroupCount, 0);
            QCOMPARE(result.droppedCrossingCount, 0);
            QVERIFY(result.suspectCrossings.empty());
            const GlobalPlacedFiber* h = findFiber(result, 700);
            const GlobalPlacedFiber* v = findFiber(result, 701);
            QVERIFY(h != nullptr && v != nullptr);
            // H strictly outside V: a whole winding between them.
            QVERIFY(h->meta.windingLo > v->meta.windingHi + 0.5);
        }
    }

    // The same pair with a same-winding link the verdict contradicts: the
    // stronger link holds, the group is dropped as one unit and declared as
    // one conflict, marked at each of its three places with a shared group.
    void droppedGroupIsOneConflictMarkedAtEachMember()
    {
        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(40000);
        const std::vector<InputFiber> fibers = hairpinPair(true);
        const GlobalResult result =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, defaultParams());
        QCOMPARE(result.crossingGroups.size(), std::size_t{1});
        const auto& group = result.crossingGroups.front();
        QVERIFY(group.hasVerdict);
        QCOMPARE(group.status, vc3d::fiber_map::winding::CrossingStatus::Dropped);
        QCOMPARE(group.violationTurns, 1.0);
        QCOMPARE(result.declaredGroupCount, 1);
        QCOMPARE(result.droppedCrossingCount, 0);
        QCOMPARE(result.suspectLinkCount, 0);
        QCOMPARE(result.suspectCrossings.size(), std::size_t{3});
        for (const auto& mark : result.suspectCrossings) {
            QCOMPARE(mark.groupId, 0LL);
            QCOMPARE(mark.violationTurns, 1.0);
            QCOMPARE(mark.hFiberId, uint64_t{700});
            QCOMPARE(mark.vFiberId, uint64_t{701});
            QVERIFY(mark.eventIndex < result.crossingEvents.size());
            QCOMPARE(mark.posVx, result.crossingEvents[mark.eventIndex].posVx);
        }
        const GlobalPlacedFiber* h = findFiber(result, 700);
        const GlobalPlacedFiber* v = findFiber(result, 701);
        QVERIFY(h != nullptr && v != nullptr);
        QVERIFY(std::abs(h->meta.windingLo - v->meta.windingLo) < 0.6);
    }

    // The cache's contract, shard by shard: two independent cold builds of
    // the same input hold bit-identical detection shards - every raw and
    // shallow detection with its provenance, and the gate tallies - and a
    // moved fiber changes some shard.
    void cachedShardsAreTheFreshOnesBitForBit()
    {
        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(40000);
        std::vector<InputFiber> fibers = hairpinPair(false);
        std::vector<InputFiber> weave = cacheFixture();
        fibers.insert(fibers.end(), weave.begin(), weave.end());
        const GlobalLayoutParams params = defaultParams();
        vc3d::fiber_map::GlobalLayoutCache first;
        vc3d::fiber_map::GlobalLayoutCache second;
        vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, params, &first);
        vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, params, &second);
        const auto shardsA = first.cachedDetections();
        const auto shardsB = second.cachedDetections();
        QCOMPARE(shardsA.size(), shardsB.size());
        QVERIFY(!shardsA.empty());
        bool sawDetections = false;
        for (std::size_t i = 0; i < shardsA.size(); ++i) {
            QVERIFY(vc3d::fiber_map::winding::identicalPairDetections(*shardsA[i], *shardsB[i]));
            sawDetections = sawDetections || !shardsA[i]->raw.empty();
        }
        QVERIFY(sawDetections);
        // Nudge the folded V fiber and rebuild INTO the first cache: exactly
        // the shards it takes part in (one per H fiber) recompute, and every
        // shard the warmed cache then holds - recomputed or reused - is the
        // one an independent cold build produces.
        for (cv::Vec3d& point : fibers[1].linePoints) {
            point[2] += 30.0;
        }
        fibers[1].controlPoints[1] = fibers[1].linePoints[40];
        vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, params, &first);
        int hFibers = 0;
        for (const InputFiber& fiber : fibers) {
            hFibers += fiber.hvTag == 'H' ? 1 : 0;
        }
        QCOMPARE(first.lastStats().pairsRecomputed, hFibers);
        QVERIFY(first.lastStats().pairsReused > 0);
        vc3d::fiber_map::GlobalLayoutCache third;
        vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, params, &third);
        const auto shardsWarm = first.cachedDetections();
        const auto shardsC = third.cachedDetections();
        QCOMPARE(shardsWarm.size(), shardsC.size());
        for (std::size_t i = 0; i < shardsC.size(); ++i) {
            QVERIFY(vc3d::fiber_map::winding::identicalPairDetections(*shardsWarm[i], *shardsC[i]));
        }
        // And the move did change some shard against the original build
        // (recomputation need not change every affected shard's output).
        int differing = 0;
        for (std::size_t i = 0; i < shardsB.size(); ++i) {
            if (!vc3d::fiber_map::winding::identicalPairDetections(*shardsB[i], *shardsC[i])) {
                ++differing;
            }
        }
        QVERIFY(differing >= 1);
        // The nudged V fiber has a shard per H fiber in each winding sense.
        QVERIFY(differing <= 2 * hFibers);
    }

    // --- Kollesis.

    // A V fiber linked at the tagged ends of two H fibers departing to
    // opposite sides is on the kollesis: its seam encounter with the inner
    // H fiber, which reads Outside by a thickness, is read as Inside and
    // flagged; nothing is declared, and all three fibers share the winding.
    void kollesisVIsIdentifiedByLinksToTaggedEnds()
    {
        checkKollesisSeam(false, false);
        checkKollesisSeam(true, false);
        checkKollesisSeam(false, true);
    }

    // What does NOT identify a kollesis V: both H fibers ending on the same
    // side (linked at the tags or at the crossings); only one link; a link
    // to an untagged H fiber. In each the seam crossing keeps its Outside
    // reading and, opposed by the link, is declared as before.
    void kollesisIdentificationNeedsTwoSidesTagsAndLinks()
    {
        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(40000);
        struct Case {
            bool sameSide;
            int linkMask;
            int tagMask;
            bool linkAtCrossing;
        };
        for (const Case& c : {Case{true, 3, 3, false}, Case{true, 3, 3, true},
                              Case{false, 1, 3, false}, Case{false, 3, 2, false}}) {
            const GlobalResult result = vc3d::fiber_map::buildGlobalLayout(
                kollesisSeam(c.sameSide, c.linkMask, c.tagMask, false, c.linkAtCrossing),
                umbilicus, defaultParams());
            const GlobalPlacedFiber* v = findFiber(result, 802);
            QVERIFY(v != nullptr);
            QVERIFY(!v->meta.onKollesis);
            QCOMPARE(result.kollesisCrossingCount, 0);
            bool sawOutside = false;
            for (const auto& event : result.crossingEvents) {
                if (event.hFiberId == 800 && event.vFiberId == 802) {
                    QVERIFY(!event.kollesis);
                    sawOutside = sawOutside ||
                                 event.kind == vc3d::fiber_map::winding::CrossingKind::Outside;
                }
            }
            QVERIFY(sawOutside);
        }
    }

    // The solve finds the seam encounters no tag names: on the certified
    // kollesis V, a third inner H fiber, untagged, linked to the tagged
    // inner H fiber (so the rest of its evidence puts it on the V's winding)
    // and ending just past the V, has its Outside crossing read as an
    // inferred seam: no ring, flagged. Unlinked, nothing contradicts the
    // crossing and nothing is inferred; running a full turn on past the V,
    // the crossing is not terminal and its ring stays.
    void inferredSeamsClearTheUntaggedInnerFibers()
    {
        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(40000);
        for (const int extraInner : {1, 2, 3}) {
            const GlobalResult result = vc3d::fiber_map::buildGlobalLayout(
                kollesisSeam(false, 3, 3, false, false, extraInner), umbilicus, defaultParams());
            const GlobalPlacedFiber* v = findFiber(result, 802);
            QVERIFY(v != nullptr && v->meta.onKollesis);
            int extraEvents = 0;
            int extraInferred = 0;
            int extraDropped = 0;
            for (const auto& event : result.crossingEvents) {
                if (event.hFiberId != 803 || event.vFiberId != 802) {
                    continue;
                }
                ++extraEvents;
                extraInferred += event.kollesisInferred ? 1 : 0;
                extraDropped += event.status == vc3d::fiber_map::winding::CrossingStatus::Dropped ? 1 : 0;
                if (event.kollesisInferred) {
                    QVERIFY(event.kollesis);
                    QCOMPARE(event.kind, vc3d::fiber_map::winding::CrossingKind::Inside);
                    QVERIFY(event.deltaR > 0.0);
                }
            }
            QVERIFY(extraEvents >= 1);
            QCOMPARE(result.kollesisInferredCount, extraInferred);
            if (extraInner == 1) {
                QCOMPARE(extraInferred, extraEvents);
                QCOMPARE(extraDropped, 0);
                QCOMPARE(result.droppedCrossingCount, 0);
                const GlobalPlacedFiber* extra = findFiber(result, 803);
                QVERIFY(extra != nullptr);
                QVERIFY(std::abs(extra->meta.windingLo - v->meta.windingLo) < 0.6);
            } else if (extraInner == 2) {
                QCOMPARE(extraInferred, 0);
                QCOMPARE(extraDropped, 0);
            } else {
                QCOMPARE(extraInferred, 0);
                QVERIFY(extraDropped >= 1);
                QVERIFY(result.droppedCrossingCount >= 1);
            }
        }
    }

    // Tags and links are annotation: adding them recomputes no detection
    // shard, yet changes the classified result, and the memoized build
    // equals the fresh one throughout. Every new field is in the digest.
    void kollesisFlagsInvalidateNoShardsAndAreDigested()
    {
        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(40000);
        const GlobalLayoutParams params = defaultParams();
        vc3d::fiber_map::GlobalLayoutCache cache;
        const GlobalResult plain = vc3d::fiber_map::buildGlobalLayout(
            kollesisSeam(false, 0, 0), umbilicus, params, &cache);
        QCOMPARE(plain.kollesisCrossingCount, 0);
        const GlobalResult warm = vc3d::fiber_map::buildGlobalLayout(
            kollesisSeam(false, 3, 3), umbilicus, params, &cache);
        QCOMPARE(cache.lastStats().pairsRecomputed, 0);
        QVERIFY(warm.kollesisCrossingCount >= 1);
        const GlobalResult fresh = vc3d::fiber_map::buildGlobalLayout(
            kollesisSeam(false, 3, 3), umbilicus, params);
        QVERIFY(vc3d::fiber_map::digestGlobalResult(warm) ==
                vc3d::fiber_map::digestGlobalResult(fresh));
        QVERIFY(!(vc3d::fiber_map::digestGlobalResult(warm) ==
                  vc3d::fiber_map::digestGlobalResult(plain)));

        const ContentDigest baseline = vc3d::fiber_map::digestGlobalResult(fresh);
        {
            GlobalResult tweaked = fresh;
            tweaked.kollesisCrossingCount += 1;
            QVERIFY(!(vc3d::fiber_map::digestGlobalResult(tweaked) == baseline));
        }
        {
            GlobalResult tweaked = fresh;
            for (auto& fiber : tweaked.fibers) {
                if (fiber.fiber.id == 802) {
                    fiber.meta.onKollesis = false;
                }
            }
            QVERIFY(!(vc3d::fiber_map::digestGlobalResult(tweaked) == baseline));
        }
        {
            GlobalResult tweaked = fresh;
            bool flipped = false;
            for (auto& event : tweaked.crossingEvents) {
                if (event.kollesis && !flipped) {
                    event.kollesis = false;
                    flipped = true;
                }
            }
            QVERIFY(flipped);
            QVERIFY(!(vc3d::fiber_map::digestGlobalResult(tweaked) == baseline));
        }
        {
            GlobalResult tweaked = fresh;
            tweaked.crossingEvents.front().kollesisInferred =
                !tweaked.crossingEvents.front().kollesisInferred;
            QVERIFY(!(vc3d::fiber_map::digestGlobalResult(tweaked) == baseline));
        }
        {
            GlobalResult tweaked = fresh;
            tweaked.kollesisInferredCount += 1;
            QVERIFY(!(vc3d::fiber_map::digestGlobalResult(tweaked) == baseline));
        }
    }

    // Groups are classified from the memoized detections: cached and fresh
    // builds of a folded pair are identical, and every exported group and
    // event field is in the result digest.
    void groupsAreCachedAndDigested()
    {
        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(40000);
        std::vector<InputFiber> fibers = hairpinPair(false);
        std::vector<InputFiber> weave = cacheFixture();
        fibers.insert(fibers.end(), weave.begin(), weave.end());
        const GlobalLayoutParams params = defaultParams();
        const GlobalResult fresh =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, params);
        vc3d::fiber_map::GlobalLayoutCache cache;
        const GlobalResult cold =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, params, &cache);
        const GlobalResult warm =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, params, &cache);
        QVERIFY(vc3d::fiber_map::digestGlobalResult(cold) ==
                vc3d::fiber_map::digestGlobalResult(fresh));
        QVERIFY(vc3d::fiber_map::digestGlobalResult(warm) ==
                vc3d::fiber_map::digestGlobalResult(fresh));
        QCOMPARE(cache.lastStats().pairsRecomputed, 0);
        QCOMPARE(warm.traversalGroupCount, 1);
        QCOMPARE(warm.crossingGroups.size(), fresh.crossingGroups.size());
        // Adding a link changes no shard, only the solve.
        addLink(fibers[0], 1, fibers[1], 1);
        const GlobalResult freshLinked =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, params);
        const GlobalResult warmLinked =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, params, &cache);
        QVERIFY(vc3d::fiber_map::digestGlobalResult(warmLinked) ==
                vc3d::fiber_map::digestGlobalResult(freshLinked));
        QCOMPARE(cache.lastStats().pairsRecomputed, 0);
        QCOMPARE(warmLinked.declaredGroupCount, 1);
        // The endpoint clearance is a detection parameter: changing it
        // recomputes every pair.
        GlobalLayoutParams strict = params;
        strict.solver.endpointClearanceTurns = 0.02;
        const GlobalResult freshStrict =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, strict);
        const GlobalResult warmStrict =
            vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, strict, &cache);
        QVERIFY(vc3d::fiber_map::digestGlobalResult(warmStrict) ==
                vc3d::fiber_map::digestGlobalResult(freshStrict));
        QVERIFY(cache.lastStats().pairsRecomputed > 0);

        const ContentDigest baseline = vc3d::fiber_map::digestGlobalResult(freshLinked);
        {
            GlobalResult tweaked = freshLinked;
            tweaked.crossingGroups[0].hasVerdict = false;
            QVERIFY(!(vc3d::fiber_map::digestGlobalResult(tweaked) == baseline));
        }
        {
            GlobalResult tweaked = freshLinked;
            tweaked.crossingGroups[0].insideCount += 1;
            QVERIFY(!(vc3d::fiber_map::digestGlobalResult(tweaked) == baseline));
        }
        {
            GlobalResult tweaked = freshLinked;
            tweaked.crossingGroups[0].orientationSum += 2;
            QVERIFY(!(vc3d::fiber_map::digestGlobalResult(tweaked) == baseline));
        }
        {
            GlobalResult tweaked = freshLinked;
            tweaked.crossingEvents[0].orientation = -tweaked.crossingEvents[0].orientation;
            QVERIFY(!(vc3d::fiber_map::digestGlobalResult(tweaked) == baseline));
        }
        {
            GlobalResult tweaked = freshLinked;
            // The folded pair sorts after the weave: take one of its events.
            tweaked.crossingEvents[tweaked.crossingGroups[0].members[0]].groupId = -1;
            QVERIFY(!(vc3d::fiber_map::digestGlobalResult(tweaked) == baseline));
        }
        {
            GlobalResult tweaked = freshLinked;
            QVERIFY(!tweaked.suspectCrossings.empty());
            tweaked.suspectCrossings[0].groupId = -1;
            QVERIFY(!(vc3d::fiber_map::digestGlobalResult(tweaked) == baseline));
        }
        {
            GlobalResult tweaked = freshLinked;
            tweaked.declaredGroupCount += 1;
            QVERIFY(!(vc3d::fiber_map::digestGlobalResult(tweaked) == baseline));
        }
        {
            GlobalResult tweaked = freshLinked;
            tweaked.traversalGroupCount += 1;
            QVERIFY(!(vc3d::fiber_map::digestGlobalResult(tweaked) == baseline));
        }
        {
            GlobalResult tweaked = freshLinked;
            const std::size_t e = tweaked.crossingGroups[0].members[0];
            tweaked.crossingEvents[e].confidence += 0.25;
            QVERIFY(!(vc3d::fiber_map::digestGlobalResult(tweaked) == baseline));
        }
        {
            GlobalResult tweaked = freshLinked;
            const std::size_t e = tweaked.crossingGroups[0].members[0];
            tweaked.crossingEvents[e].touch = !tweaked.crossingEvents[e].touch;
            QVERIFY(!(vc3d::fiber_map::digestGlobalResult(tweaked) == baseline));
        }
        {
            GlobalResult tweaked = freshLinked;
            tweaked.unresolvedIntersectionCount += 1;
            QVERIFY(!(vc3d::fiber_map::digestGlobalResult(tweaked) == baseline));
        }
    }

    // The automatic-link mark reaches the placed link combined over the
    // pair's two refs under its invariant (pending, ordinary) and the
    // human-outranks rule: automatic only when every pending ref says so (a
    // plain pending reciprocal - a side an older VC3D re-saved - makes the
    // pair a plain pending link, as the loader's downgrade does); an auto
    // mark on an adjacent ref is dropped; the drawn arclengths and the mark
    // are in the output digest.
    void autoLinkMarkSurvivesDedupUnderItsInvariant()
    {
        const std::vector<cv::Vec3f> umbilicus = straightUmbilicus(40000);
        {
            std::vector<InputFiber> fibers = adjacentPair(4000.0, 0.0, 0.3 * kTwoPi, 'V');
            fibers[0].links.clear();
            fibers[1].links.clear();
            fibers[0].links.push_back({1, fibers[1].id, 1, true, false, true});
            fibers[1].links.push_back({1, fibers[0].id, 1, true, false, false});
            const GlobalResult mixed =
                vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, defaultParams());
            QCOMPARE(mixed.links.size(), std::size_t{1});
            QVERIFY(mixed.links.front().pending);
            QVERIFY(!mixed.links.front().autoLink);
            fibers[1].links.front().autoLink = true;
            const GlobalResult result =
                vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, defaultParams());
            QCOMPARE(result.links.size(), std::size_t{1});
            QVERIFY(result.links.front().pending);
            QVERIFY(result.links.front().autoLink);
            for (const GlobalPlacedFiber& placed : result.fibers) {
                for (const auto& run : placed.fiber.runs) {
                    QCOMPARE(run.arclengths.size(), run.points.size());
                }
                QCOMPARE(placed.fiber.controlArclength.size(), placed.fiber.controlPoints.size());
            }
            const ContentDigest baseline = vc3d::fiber_map::digestGlobalResult(result);
            GlobalResult tweaked = result;
            tweaked.links.front().autoLink = false;
            QVERIFY(!(vc3d::fiber_map::digestGlobalResult(tweaked) == baseline));
            tweaked = result;
            tweaked.fibers.front().fiber.runs.front().arclengths.front() += 1.0;
            QVERIFY(!(vc3d::fiber_map::digestGlobalResult(tweaked) == baseline));
            tweaked = result;
            tweaked.fibers.front().fiber.offsetRad += 0.5;
            QVERIFY(!(vc3d::fiber_map::digestGlobalResult(tweaked) == baseline));
        }
        {
            std::vector<InputFiber> fibers = adjacentPair(4000.0, 150.0, 0.3 * kTwoPi, 'V');
            fibers[0].links.clear();
            fibers[1].links.clear();
            fibers[0].links.push_back({1, fibers[1].id, 1, true, true, true});
            fibers[1].links.push_back({1, fibers[0].id, 1, true, true, true});
            const GlobalResult result =
                vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, defaultParams());
            QCOMPARE(result.links.size(), std::size_t{1});
            QVERIFY(result.links.front().adjacent);
            QVERIFY(!result.links.front().autoLink);
        }
        {
            std::vector<InputFiber> fibers = adjacentPair(4000.0, 0.0, 0.3 * kTwoPi, 'V');
            fibers[0].links.clear();
            fibers[1].links.clear();
            fibers[0].links.push_back({1, fibers[1].id, 1, false, false, true});
            fibers[1].links.push_back({1, fibers[0].id, 1, false, false, true});
            const GlobalResult result =
                vc3d::fiber_map::buildGlobalLayout(fibers, umbilicus, defaultParams());
            QCOMPARE(result.links.size(), std::size_t{1});
            QVERIFY(!result.links.front().pending);
            QVERIFY(!result.links.front().autoLink);
        }
    }
};

QTEST_APPLESS_MAIN(TestFiberGlobalLayout)
#include "test_fiber_global_layout.moc"
