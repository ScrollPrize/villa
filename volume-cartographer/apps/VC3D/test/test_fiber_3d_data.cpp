#include "fibers3d/Fiber3DData.hpp"
#include "LineAnnotationGeneratedViews.hpp"
#include <vc_object_store/objects/StoreReader.hpp>
#include <vc_object_store/objects/FiberJson.hpp>
#include <vc_object_store/Uuid.hpp>
#include "support/QtTestCompat.hpp"
#include <QTemporaryDir>
using namespace vc3d::fibers3d;
using Json = nlohmann::json;
namespace
{
struct Fixture {
    QTemporaryDir dir;
    std::shared_ptr<vc::objects::ObjectStoreSession> session = std::make_shared<vc::objects::ObjectStoreSession>();
    vc::objects::AttachmentIdentity attachment;
    Fixture()
    {
        vc::objects::OpenOptions options;
        options.author = "fiber-3d-test";
        const auto path = dir.path().toStdString() + "/test.vcobj";
        {
            auto db = vc::objects::ObjectStore::create(path, options);
        }
        attachment = session->attach(path, options);
    }
    StoreSource source() { return {session, attachment, {"ct", 1}, 0.008, {}}; }
    std::string add(
        const std::string& family,
        const std::vector<Point>& points,
        double scale = 1,
        std::string volume = "ct",
        Json controls = Json::array(),
        Json extras = Json::object())
    {
        const auto id = vc::objects::util::newUuid();
        Json root =
            {{"type", "vc3d_fiber"},
             {"version", 4},
             {"uuid", id},
             {"name", family},
             {"coordinates", {{"volume_uuid", volume}, {"scale_factor", scale}}},
             {"line_points", points},
             {"control_points", controls},
             {"hv_classification", {{"automatic_tag", family}}}};
        root.update(extras);
        const auto entry = vc::objects::decodeFiberJson(root.dump());
        auto request = session->newRequest(attachment);
        session->readStore(attachment, [&](const vc::objects::StoreReader& reader, const auto&) {
            vc::objects::addIngestOperation(request, reader, {entry});
        });
        session->submit(attachment, request);
        return id;
    }
};
}  // namespace
class Fiber3DDataTest : public QObject
{
    Q_OBJECT
private slots:
    void generatedSpansUseDisplayedLinePositionsAndGapPrecedence()
    {
        vc3d::line_annotation::GeneratedViews views;
        for (int i = 0; i < 9; ++i)
            views.linePoints.emplace_back(float(i), 0, 0);
        std::vector<vc3d::line_annotation::GeneratedOverlay::ControlPointMarker> controls(4);
        const int positions[] = {0, 2, 4, 8};
        for (int i = 0; i < 4; ++i) {
            controls[i].point = views.linePoints[positions[i]];
            controls[i].linePosition = (i + 1) * 100;
            controls[i].displayedLinePosition = positions[i];
        }
        controls[0].hasGapToNext = true;
        controls[0].hasDamagedToNext = true;
        controls[1].hasDamagedToNext = true;
        // Storage order and live line positions need not match the displayed line.
        views.controlPoints = {controls[2], controls[0], controls[3], controls[1]};
        const auto fiber = generatedAnnotationFiber(views);
        QCOMPARE(fiber.runs.size(), size_t(1));
        QCOMPARE(fiber.runs[0].styles, std::vector<SpanStyle>({SpanStyle::Gap, SpanStyle::Gap, SpanStyle::Damaged, SpanStyle::Damaged, SpanStyle::Solid, SpanStyle::Solid, SpanStyle::Solid, SpanStyle::Solid}));
        QCOMPARE(fiber.runs[0].points.size(), views.linePoints.size());
        for (size_t i = 0; i < views.linePoints.size(); ++i)
            QCOMPARE(fiber.runs[0].points[i], (Point{double(i), 0, 0}));
    }

    void generatedMarkersPreserveIndependentTags()
    {
        vc3d::line_annotation::GeneratedViews views;
        vc3d::line_annotation::GeneratedOverlay::ControlPointMarker control;
        control.point = {1, 2, 3};
        control.isBreak = true;
        control.isKollesisTermination = true;
        views.controlPoints.push_back(control);
        control.point = {4, 5, 6};
        control.isBreak = false;
        views.controlPoints.push_back(control);
        control.point = {7, 8, 9};
        control.isKollesisTermination = false;
        views.controlPoints.push_back(control);
        control.point[0] = std::numeric_limits<float>::quiet_NaN();
        views.controlPoints.push_back(control);
        const auto fiber = generatedAnnotationFiber(views);
        const std::vector<MarkerKind> kinds{MarkerKind::ControlPoint, MarkerKind::Break, MarkerKind::KollesisTermination, MarkerKind::ControlPoint, MarkerKind::KollesisTermination, MarkerKind::ControlPoint};
        QCOMPARE(fiber.markers.size(), kinds.size());
        for (size_t i = 0; i < kinds.size(); ++i)
            QCOMPARE(fiber.markers[i].kind, kinds[i]);
        QCOMPARE(fiber.markers[1].point, (Point{1, 2, 3}));
        QCOMPARE(fiber.markers[4].point, (Point{4, 5, 6}));
    }

    void generatedInvalidPointsSplitRunsWithoutLosingSpanIndices()
    {
        vc3d::line_annotation::GeneratedViews views;
        for (int i = 0; i < 9; ++i)
            views.linePoints.emplace_back(float(i), 0, 0);
        views.linePoints[0][0] = views.linePoints[3][0] = views.linePoints[4][0] = std::numeric_limits<float>::quiet_NaN();
        vc3d::line_annotation::GeneratedOverlay::ControlPointMarker a, b;
        a.point = views.linePoints[1];
        a.linePosition = 1;
        a.hasGapToNext = true;
        b.point = views.linePoints[7];
        b.linePosition = 7;
        views.controlPoints = {a, b};
        const auto fiber = generatedAnnotationFiber(views);
        QCOMPARE(fiber.runs.size(), size_t(2));
        QCOMPARE(fiber.runs[0].firstPoint, int64_t(1));
        QCOMPARE(fiber.runs[1].firstPoint, int64_t(5));
        QCOMPARE(fiber.runs[0].styles, std::vector<SpanStyle>({SpanStyle::Gap}));
        // The last segment lies beyond the outer control point at 7.
        QCOMPARE(fiber.runs[1].styles, std::vector<SpanStyle>({SpanStyle::Gap, SpanStyle::Gap, SpanStyle::Tail}));
    }

    void generatedTailsLieBeyondTheOutermostShownControls()
    {
        using Marker = vc3d::line_annotation::GeneratedOverlay::ControlPointMarker;
        const auto T = SpanStyle::Tail, S = SpanStyle::Solid;
        vc3d::line_annotation::GeneratedViews views;
        for (int i = 0; i < 10; ++i)
            views.linePoints.emplace_back(float(i), 0, 0);
        const auto control = [&](double live, double shown = std::numeric_limits<double>::quiet_NaN()) {
            Marker m;
            m.point = views.linePoints[size_t(std::isfinite(shown) ? shown : live)];
            m.linePosition = live;
            m.displayedLinePosition = shown;
            return m;
        };
        views.controlPoints = {control(7), control(3)};
        QCOMPARE(generatedAnnotationFiber(views).runs[0].styles, std::vector<SpanStyle>({T, T, T, S, S, S, S, T, T}));
        // A provisional update: the displayed positions index the shown line.
        views.controlPoints = {control(300, 3), control(700, 7)};
        QCOMPARE(generatedAnnotationFiber(views).runs[0].styles, std::vector<SpanStyle>({T, T, T, S, S, S, S, T, T}));
        // A gap between the controls keeps its style; tails stay tails.
        views.controlPoints = {control(3), control(7)};
        views.controlPoints[0].hasGapToNext = true;
        QCOMPARE(generatedAnnotationFiber(views).runs[0].styles,
                 std::vector<SpanStyle>({T, T, T, SpanStyle::Gap, SpanStyle::Gap, SpanStyle::Gap, SpanStyle::Gap, T, T}));
        // A segment is a tail when its midpoint is outside the control range.
        views.controlPoints = {control(2), control(7)};
        views.controlPoints[0].displayedLinePosition = 2.5;
        QCOMPARE(generatedAnnotationFiber(views).runs[0].styles, std::vector<SpanStyle>({T, T, S, S, S, S, S, T, T}));
        // No range, no tails: fewer than two distinct finite positions.
        for (const auto& controls : {std::vector<Marker>{}, std::vector<Marker>{control(4)}, std::vector<Marker>{control(4), control(4)},
                                     std::vector<Marker>{control(4), Marker{}}}) {
            views.controlPoints = controls;
            QVERIFY(generatedAnnotationFiber(views).runs[0].styles.empty());
        }
        // Runs split by invalid points classify by their original indices.
        views.controlPoints = {control(3), control(7)};
        views.linePoints[5][0] = std::numeric_limits<float>::quiet_NaN();
        const auto split = generatedAnnotationFiber(views);
        QCOMPARE(split.runs.size(), size_t(2));
        QCOMPARE(split.runs[0].styles, std::vector<SpanStyle>({T, T, T, S}));
        QCOMPARE(split.runs[1].styles, std::vector<SpanStyle>({S, T, T}));
    }

    void generatedControls3DEqualSeesWhatTheSnapshotUses()
    {
        using Marker = vc3d::line_annotation::GeneratedOverlay::ControlPointMarker;
        using vc3d::line_annotation::generatedControls3DEqual;
        Marker a, b, invalid;
        a.point = {1, 2, 3};
        a.linePosition = 1;
        b.point = {4, 5, 6};
        b.linePosition = 5;
        const std::vector<Marker> base{a, b, invalid};
        QVERIFY(generatedControls3DEqual(base, base));  // non-finite fields equal themselves
        auto changed = base;
        changed[0].hasBranches = true;  // links do not reach the 3D snapshot
        QVERIFY(generatedControls3DEqual(base, changed));
        const auto differs = [&](auto&& edit) {
            auto other = base;
            edit(other);
            return !generatedControls3DEqual(base, other);
        };
        QVERIFY(differs([](auto& c) { c[1].point[0] = 9; }));
        QVERIFY(differs([](auto& c) { c[1].displayedLinePosition = 4; }));
        QVERIFY(differs([](auto& c) { c[0].displayedLinePosition = 1; c[0].linePosition = 100; }));
        QVERIFY(differs([](auto& c) { c[0].hasGapToNext = true; }));
        QVERIFY(differs([](auto& c) { c[0].hasDamagedToNext = true; }));
        QVERIFY(differs([](auto& c) { c[0].isBreak = true; }));
        QVERIFY(differs([](auto& c) { c[1].isKollesisTermination = true; }));
        QVERIFY(differs([](auto& c) { std::swap(c[0], c[1]); }));
        QVERIFY(differs([](auto& c) { c.pop_back(); }));
    }

    void generatedBreakMarkersDoNotInventGapSpans()
    {
        vc3d::line_annotation::GeneratedViews views;
        views.linePoints = {{0, 0, 0}, {1, 0, 0}, {2, 0, 0}};
        for (int i : {0, 2}) {
            vc3d::line_annotation::GeneratedOverlay::ControlPointMarker control;
            control.point = views.linePoints[i];
            control.linePosition = i;
            control.isBreak = true;
            views.controlPoints.push_back(control);
        }
        const auto fiber = generatedAnnotationFiber(views);
        QCOMPARE(fiber.runs.size(), size_t(1));
        QVERIFY(fiber.runs[0].styles.empty());
        QCOMPARE(fiber.markers.size(), size_t(4));
    }

    void storeFramesAndIdentity()
    {
        Fixture f;
        const auto id = f.add("H", {{0, 0, 0}, {20, 0, 0}}, 2);
        f.add("V", {{0, 0, 0}, {100, 0, 0}}, 1, "unregistered");
        const auto scene = loadStore(f.source(), {});
        QCOMPARE(scene.fibers.size(), size_t(1));
        QCOMPARE(scene.fibers[0].objectUuid, id);
        QCOMPARE(scene.fibers[0].key, storeFiberKey(f.attachment, id));
        QCOMPARE(scene.fibers[0].runs[0].points.back(), (Point{10, 0, 0}));
        QCOMPARE(scene.fibers[0].lengthMm, 0.08);
    }
    void geometryOnlyEditUsesActualPointsAndLength()
    {
        using namespace vc::objects;
        Fixture f;
        const auto id = f.add("H", {{0,0,0}, {10,0,0}, {20,0,0}, {30,0,0}});
        f.session->editCurrent(f.attachment, {id}, [&](const StoreReader&, const auto&) {
            vc::geometry::Fiber geometry; geometry.linePoints = {{1,0,0}, {3,0,0}};
            return std::vector<TransactionOperation>{UpdateGeometryArraysOp{id, vc::geometry::encode(geometry), {}}};
        });
        const auto scene = loadStore(f.source(), {});
        QCOMPARE(scene.fibers.size(), size_t{1});
        QCOMPARE(scene.fibers[0].runs[0].points.size(), size_t{2});
        QCOMPARE(scene.fibers[0].runs[0].points.back(), (Point{3,0,0}));
        QCOMPARE(scene.fibers[0].lengthMm, .016);
    }
    void filtersSelectionAndLengthOrder()
    {
        Fixture f;
        const auto shortId = f.add("H", {{0, 0, 0}, {10, 0, 0}});
        f.add("V", {{0, 0, 0}, {80, 0, 0}});
        const auto longId = f.add("H", {{0, 0, 0}, {30, 0, 0}});
        QueryOptions o;
        o.maximumFibers = 1;
        o.vertical = false;
        auto scene = loadStore(f.source(), o);
        QCOMPARE(scene.fibers[0].objectUuid, longId);
        QVERIFY(!scene.complete);
        o.selectedKey = storeFiberKey(f.attachment, shortId);
        QCOMPARE(loadStore(f.source(), o).fibers[0].objectUuid, shortId);
        o.minLengthMm = 0.15;
        QCOMPARE(loadStore(f.source(), o).fibers[0].objectUuid, longId);
        o.horizontal = false;
        o.unclassified = false;
        QVERIFY(loadStore(f.source(), o).fibers.empty());
    }
    void exactRegionPreservesDisjointRunsAndLength()
    {
        Fixture f;
        const auto id = f.add("H", {{-10, 0, 0}, {10, 0, 0}, {10, 10, 0}, {-10, 10, 0}, {-10, 0, 0}, {10, 0, 0}});
        QueryOptions o;
        o.bounds = Bounds{{-1, -1, -1}, {1, 1, 1}};
        const auto scene = loadStore(f.source(), o);
        QCOMPARE(scene.fibers.size(), size_t(1));
        QCOMPARE(scene.fibers[0].runs.size(), size_t(2));
        QCOMPARE(scene.fibers[0].runs[1].firstPoint, int64_t(4));
        QCOMPARE(scene.fibers[0].lengthMm, 0.64);
        QCOMPARE(scene.fibers[0].runs[0].points.front(), (Point{-10, 0, 0}));
    }
    void annotationsAndKnownGapArePreserved()
    {
        Fixture f;
        Json controls = Json::array(
            {Json{{"position", {0, 0, 0}}, {"tags", {"break"}}, {"segment_to_next", {{"tags", {"gap"}}}}}, Json{{"position", {2, 0, 0}}}});
        f.add("H", {{0, 0, 0}, {1, 0, 0}, {2, 0, 0}}, 1, "ct", controls, Json{{"tags", {"reviewed"}}});
        const auto scene = loadStore(f.source(), {});
        const auto& fiber = scene.fibers[0];
        QCOMPARE(fiber.markers.size(), size_t(3));
        QCOMPARE(fiber.tags, QStringList{"reviewed"});
        QCOMPARE(fiber.runs[0].styles, std::vector<SpanStyle>({SpanStyle::Gap, SpanStyle::Gap}));
    }
    void budgetsCancellationAndDetach()
    {
        Fixture f;
        f.add("V", {{0, 0, 0}, {10, 0, 0}});
        QueryOptions o;
        o.byteBudget = 2 * sizeof(Point);
        QVERIFY(!loadStore(f.source(), o).complete);
        std::atomic_bool cancel{true};
        QVERIFY_THROWS_EXCEPTION(std::runtime_error, loadStore(f.source(), {}, &cancel));
        auto source = f.source();
        f.session->detach(f.attachment);
        QVERIFY_THROWS_EXCEPTION(std::exception, loadStore(source, {}));
    }
    void registeredCoordinatesAndNormalsFollowTheSameTransform()
    {
        Fixture f;
        Json cp =
            Json::array({Json{{"position", {0, 0, 0}}, {"display_normal", {1, 1, 0}}, {"direction", {1, 1, 0}}}, Json{{"position", {20, 0, 0}}}});
        const auto id = f.add("H", {{0, 0, 0}, {20, 0, 0}}, 2, "scan-b", cp);
        vc::objects::VolumeAffine matrix;
        matrix(0, 0) = 2;
        matrix(1, 1) = 3;
        matrix(0, 3) = 100;
        matrix(1, 3) = 200;
        vc::objects::registerVolumeTransform(*f.session, f.attachment, "scan-b", "ct", matrix, "test registration");
        QueryOptions o;
        o.bounds = Bounds{{99, 199, -1}, {121, 201, 1}};
        const auto scene = loadStore(f.source(), o);
        QCOMPARE(scene.fibers.size(), size_t(1));
        const auto& fiber = scene.fibers[0];
        QCOMPARE(fiber.runs[0].points.front(), (Point{100, 200, 0}));
        QCOMPARE(fiber.runs[0].points.back(), (Point{120, 200, 0}));
        QCOMPARE(fiber.lengthMm, .16);
        QVERIFY(fiber.displayNormals[0]);
        QVERIFY(fiber.controlDirections[0]);
        const auto n = *fiber.displayNormals[0], d = *fiber.controlDirections[0];
        QVERIFY(std::abs(n[0] / n[1] - 1.5) < 1e-12);
        QVERIFY(std::abs(d[0] / d[1] - 2.0 / 3.0) < 1e-12);
    }
    void pagingKeepsLongestFirstAcrossCatalogPages()
    {
        Fixture f;
        for (int i = 1; i <= 140; ++i)
            f.add(i % 2 ? "H" : "V", {{0, 0, 0}, {double(i), 0, 0}});
        QueryOptions o;
        o.maximumFibers = 0;
        const auto scene = loadStore(f.source(), o);
        QVERIFY(scene.complete);
        QCOMPARE(scene.fibers.size(), size_t(140));
        for (size_t i = 0; i < scene.fibers.size(); ++i)
            QVERIFY(std::abs(scene.fibers[i].lengthMm - double(140 - i) * .008) < 1e-12);
    }
    void singleObjectDoesNotFallBackToAnother()
    {
        Fixture f;
        f.add("V", {{0, 0, 0}, {10, 0, 0}});
        auto source = f.source();
        source.onlyUuid = vc::objects::util::newUuid();
        QVERIFY(loadStore(source, {}).fibers.empty());
    }
};
QTEST_GUILESS_MAIN(Fiber3DDataTest)
#include "test_fiber_3d_data.moc"
