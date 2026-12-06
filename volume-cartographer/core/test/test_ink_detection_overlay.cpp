#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <vc_object_store/objects/CatalogStore.hpp>
#include <doctest/doctest.h>

#include "CState.hpp"
#include "vc/ui/VCCollection.hpp"
#include "SurfaceCatalog.hpp"
#include "overlays/InkDetectionOverlayController.hpp"
#include "overlays/InpaintTrust.hpp"
#include "vc/core/types/Volume.hpp"
#include <nlohmann/json.hpp>
#include <vc_reader/zarr.hpp>
#include <vc_reader/zarr_write.hpp>
#include <filesystem>
#include <fstream>
#include "support/TestProject.hpp"
#include "vc/core/types/VolumePkg.hpp"
#include "vc/core/util/QuadSurface.hpp"
#include "vc/core/util/PlaneSurface.hpp"
#include "vc/tracer/Tracer.hpp"
#include "overlays/ViewerOverlayControllerBase.hpp"
#include "volume_viewers/CVolumeViewerView.hpp"
#include "volume_viewers/VolumeViewerBase.hpp"

#include <QApplication>
#include <QCoreApplication>
#include <QGraphicsScene>
#include <QPainterPath>
#include <QElapsedTimer>
#include <QImage>
#include <QThread>

#include <vc_object_store/Uuid.hpp>

#include <opencv2/imgcodecs.hpp>

#include <memory>
#include <random>
#include <string>

namespace fs = std::filesystem;

namespace {

fs::path tempRoot(const std::string& tag)
{
    std::mt19937_64 rng(std::random_device{}());
    auto path = fs::temp_directory_path() /
                ("vc_ink_detection_overlay_" + tag + "_" + std::to_string(rng()));
    fs::create_directories(path);
    return path;
}

void writeFile(const fs::path& path, const std::string& body)
{
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << body;
    REQUIRE(out.good());
}

void writeGrayImage(const fs::path& path)
{
    fs::create_directories(path.parent_path());
    cv::Mat_<uint8_t> image(2, 3);
    image(0, 0) = 10;
    image(0, 1) = 20;
    image(0, 2) = 30;
    image(1, 0) = 40;
    image(1, 1) = 50;
    image(1, 2) = 60;
    REQUIRE(cv::imwrite(path.string(), image));
}

std::shared_ptr<QuadSurface> makeSurface(std::string id)
{
    cv::Mat_<cv::Vec3f> points(3, 3);
    points.setTo(cv::Vec3f(0.0f, 0.0f, 0.0f));
    auto surface = std::make_shared<QuadSurface>(points, cv::Vec2f(1.0f, 1.0f));
    surface->id = std::move(id);
    return surface;
}

// An Open Data sample store with one catalog surface published with an ink
// detection, listed by a catalog for the catalog volume.
struct CatalogFixture {
    fs::path root;
    CState state;
    std::shared_ptr<Volume> volume;
    std::unique_ptr<SurfaceCatalog> catalog;
    std::string surfaceUuid;
    fs::path inkFile;

    explicit CatalogFixture(const std::string& tag, const std::string& inkName)
        : root(tempRoot(tag))
    {
        namespace vo = vc::objects;
        const std::filesystem::path volumeRoot1 = root / "ct.zarr";
        const vcr::zarr::CreateOptions levelZero1{.shape = {4, 4, 4}, .chunks = {4, 4, 4}, .compressor = "", .overwrite = true};
        vcr::zarr::Writer::create(volumeRoot1 / "0", levelZero1);
        std::ofstream(volumeRoot1 / "meta.json") << nlohmann::json{{"type", "vol"}, {"uuid", "catalog-volume"}, {"name", "catalog-volume"}, {"format", "zarr"}, {"width", 4}, {"height", 4}, {"slices", 4}, {"voxelsize", 1.0}}.dump();
        volume = Volume::New(volumeRoot1);
        const auto storePath = root / "sample.vcobj";
        vo::OpenOptions storeOptions;
        storeOptions.author = "ink-test";
        {
            auto db = vo::ObjectStore::create(storePath, storeOptions);
            surfaceUuid = vo::util::newUuid();
            auto txn = db.write({{surfaceUuid, std::nullopt}});
            vo::ObjectRecord record;
            record.uuid = surfaceUuid;
            record.kind = "surface";
            record.name = "segment";
            record.meta = nlohmann::json{
                {"coordinates", {{"volume_uuid", "catalog-volume"}, {"scale_factor", 1}}},
                {"catalog", {{"sample", "sample"}, {"segment", "segment"}, {"files", {{
                    {"name", inkName},
                    {"label", "model-a"},
                    {"url", "https://example.test/" + inkName},
                }}}}}}.dump();
            db.upsertObject(txn, record);
            txn.commit();
        }
        state.objectStoreSession()->setGeometryFetcher("catalog",
            [](vo::ObjectStore&, const std::string&, const vo::ObjectStoreSession::FetchWrite&) {
                throw std::runtime_error("offline");
            });
        const auto attachment = state.objectStoreSession()->attach(storePath, storeOptions);
        // Published files are cached under VC3D's remote cache root: this test's.
        const auto config = root / "config";
        fs::create_directories(config);
        std::ofstream(config / "cache.json") << nlohmann::json{{"version", 1}, {"root", (root / "cache").string()}}.dump();
        qputenv("VC3D_CONFIG_DIR", QByteArray::fromStdString(config.string()));
        inkFile = vcr::zarr::decodedCachePath(vcr::zarr::selectedVc3dCacheRoot(), "https://example.test/" + inkName);
        catalog = std::make_unique<SurfaceCatalog>(state.objectStoreSession());
        catalog->setSource(attachment, volume, {volume->id()});
        QElapsedTimer timer;
        timer.start();
        while ((catalog->loading() || catalog->rows().empty()) && timer.elapsed() < 10000) {
            QCoreApplication::processEvents();
            QThread::msleep(1);
        }
        REQUIRE(catalog->rows().size() == 1);
    }
    std::shared_ptr<QuadSurface> surface() const
    {
        auto shown = makeSurface(surfaceUuid);
        shown->meta = nlohmann::json::parse(catalog->rows().begin()->second.record.meta);
        return shown;
    }
    ~CatalogFixture()
    {
        catalog.reset();
        std::error_code ec;
        fs::remove_all(root, ec);
    }
};

class SupportFakeViewer final : public QObject, public VolumeViewerBase {

public:
    SupportFakeViewer()
    {
        view_.setScene(&scene_);
    }

    std::optional<SurfaceProjection> projectVolumePoint(
        const cv::Vec3f& point, float) const override
    {
        ++projectionCalls_;
        return SurfaceProjection{point[0], point[1], 0.0f, false};
    }
    QPointF surfaceProjectionToScene(const SurfaceProjection& projection) const override
    {
        return surfaceCoordsToScene(projection.u, projection.v);
    }
    SurfaceProjectionContext surfaceProjectionContext() const override
    {
        SurfaceProjectionContext context;
        context.surface = surface_.get();
        context.surfaceEditEpoch = projectionGeneration_;
        context.depthLo = depthLo_;
        context.depthHi = depthHi_;
        if (auto* plane = dynamic_cast<PlaneSurface*>(surface_.get())) {
            context.planeOrigin = plane->origin();
            context.planeBasisX = plane->basisX();
            context.planeBasisY = plane->basisY();
        }
        return context;
    }
    // Test hooks: how many times the expensive half of the mapping ran, and a
    // way to invalidate it the way a patch-index rebuild would.
    int projectionCalls() const { return projectionCalls_; }
    void resetProjectionCalls() { projectionCalls_ = 0; }
    void bumpProjectionGeneration() { ++projectionGeneration_; }
    // Displayed signed-depth band (normal offset / composite slab).
    void setDepthBand(float lo, float hi)
    {
        depthLo_ = lo;
        depthHi_ = hi;
    }
    QPointF volumeToScene(const cv::Vec3f& point) override
    {
        return {point[0] * surfaceScale_ + surfaceOffset_.x(),
                point[1] * surfaceScale_ + surfaceOffset_.y()};
    }
    cv::Vec3f sceneToVolume(const QPointF&) const override { return {}; }
    cv::Vec2f sceneToSurfaceCoords(const QPointF&) const override { return {}; }
    // Not affine, like a perspective view: the scale shrinks with y, and the
    // axes are swapped (a rotated view).
    QPointF surfaceCoordsToScene(float surfX, float surfY) const override
    {
        const qreal depth = 1.0 + 0.05 * (surfY + 5.0);
        return {surfY * surfaceScale_ / depth + surfaceOffset_.x(),
                surfX * surfaceScale_ / depth + surfaceOffset_.y()};
    }
    QPointF lastScenePosition() const override { return {}; }
    void setLinkedCursorVolumePoint(const std::optional<cv::Vec3f>&) override {}

    void setSurface(const std::string&) override {}
    void setIntersects(const std::set<std::string>&) override {}
    void renderVisible(const char*, std::source_location) override {}
    void requestRender(const char*, std::source_location) override {}
    void invalidateVis() override {}
    void centerOnVolumePoint(const cv::Vec3f&) override {}
    void centerOnSurfacePoint(const cv::Vec2f&) override {}
    void adjustZoomByFactor(float) override {}
    void adjustSurfaceOffset(float) override {}
    void resetSurfaceOffsets() override {}
    void fitSurfaceInView() override {}

    Surface* currentSurface() const override { return surface_.get(); }
    std::string surfName() const override { return surfName_; }
    void setSurfName(std::string name) { surfName_ = std::move(name); }
    void setCurrentSurface(std::shared_ptr<Surface> surface) { surface_ = std::move(surface); }
    void setSurfaceSceneTransform(qreal scale, QPointF offset)
    {
        surfaceScale_ = scale;
        surfaceOffset_ = offset;
    }
    std::shared_ptr<Volume> currentVolume() const override { return {}; }
    VCCollection* pointCollection() const override { return pointCollection_; }
    void setPointCollection(VCCollection* collection) { pointCollection_ = collection; }

    float getCurrentScale() const override { return 1.0f; }
    float normalOffset() const override { return 0.0f; }

    bool isShowSurfaceNormals() const override { return false; }
    float normalArrowLengthScale() const override { return 1.0f; }
    int normalMaxArrows() const override { return 0; }
    void setNormalArrowLengthScale(float) override {}
    void setNormalMaxArrows(int) override {}

    const CompositeRenderSettings& compositeRenderSettings() const override { return compositeSettings_; }
    bool isCompositeEnabled() const override { return false; }
    bool isPlaneCompositeEnabled() const override { return false; }
    void setCompositeRenderSettings(const CompositeRenderSettings& settings) override { compositeSettings_ = settings; }
    void setVolumeWindow(float, float) override {}
    void setResetViewOnSurfaceChange(bool) override {}
    void setPlaneIntersectionLinesVisible(bool) override {}
    void setShowSurfaceNormals(bool) override {}
    void setSegmentationCursorMirroring(bool) override {}
    void setOverlayVolume(std::shared_ptr<Volume>) override {}
    void setOverlayOpacity(float) override {}
    void setOverlayColormap(const std::string&) override {}
    void setOverlaySamplingMethod(int) override {}
    void setOverlayIntensityAsAlpha(bool) override {}
    void setOverlayWindow(float, float) override {}
    void setOverlayMaxDisplayedResolution(int) override {}
    void setOverlayComposite(const OverlayCompositeSettings&) override {}
    void reloadPerfSettings() override {}

    std::optional<vc::PointRef> highlightedPoint() const override { return highlightedPoint_; }
    std::optional<vc::PointRef> selectedPoint() const override { return selectedPoint_; }
    void setHighlightedPoint(std::optional<vc::PointRef> point) { highlightedPoint_ = point; }
    void setSelectedPoint(std::optional<vc::PointRef> point) { selectedPoint_ = point; }
    bool isSameWrapAnnotationModeEnabled() const override { return false; }
    double sameWrapAnnotationPolylineOpacity() const override { return 1.0; }
    const std::vector<ViewerOverlayControllerBase::PathPrimitive>& drawingPaths() const override { return paths_; }

    void setOverlayGroup(const std::string& key, const std::vector<QGraphicsItem*>& items) override
    {
        clearOverlayGroup(key);
        overlayGroups_[key] = items;
    }

    void clearOverlayGroup(const std::string& key) override
    {
        auto it = overlayGroups_.find(key);
        if (it == overlayGroups_.end()) {
            return;
        }
        for (auto* item : it->second) {
            delete item;
        }
        overlayGroups_.erase(it);
    }

    std::vector<std::pair<QRectF, QColor>> selections() const override { return {}; }
    std::optional<QRectF> activeBBoxSceneRect() const override { return std::nullopt; }
    void setBBoxMode(bool) override {}
    QuadSurface* makeBBoxFilteredSurfaceFromSceneRect(const QRectF&) override { return nullptr; }
    void clearSelections() override {}

    const std::set<std::string>& intersects() const override { return intersects_; }
    bool planeIntersectionLinesVisible() const override { return true; }
    float intersectionOpacity() const override { return 1.0f; }
    float intersectionThickness() const override { return 0.0f; }
    void setIntersectionOpacity(float) override {}
    void setIntersectionThickness(float) override {}

    bool surfaceOverlayEnabled() const override { return false; }
    const std::map<std::string, cv::Vec3b>& surfaceOverlays() const override { return surfaceOverlays_; }
    std::uint64_t surfaceOverlaysRevision() const override { return surfaceOverlaysRevision_; }
    float surfaceOverlapThreshold() const override { return 0.0f; }
    void setSurfaceOverlayEnabled(bool) override {}
    void setSurfaceOverlays(const std::map<std::string, cv::Vec3b>& overlays) override
    {
        if (surfaceOverlays_ == overlays) return;
        surfaceOverlays_ = overlays;
        ++surfaceOverlaysRevision_;
    }

    CVolumeViewerView* graphicsView() const override { return const_cast<CVolumeViewerView*>(&view_); }
    QObject* asQObject() override { return this; }
    QMetaObject::Connection connectOverlaysUpdated(QObject*, const std::function<void()>&) override { return {}; }

    const QGraphicsScene& scene() const { return scene_; }

private:
    CVolumeViewerView view_;
    QGraphicsScene scene_;
    std::shared_ptr<Surface> surface_;
    qreal surfaceScale_{10.0};
    QPointF surfaceOffset_{1.0, 2.0};
    CompositeRenderSettings compositeSettings_;
    std::vector<ViewerOverlayControllerBase::PathPrimitive> paths_;
    std::map<std::string, cv::Vec3b> surfaceOverlays_;
    std::uint64_t surfaceOverlaysRevision_{0};
    std::map<std::string, std::vector<QGraphicsItem*>> overlayGroups_;
    std::string surfName_{"fake"};
    VCCollection* pointCollection_{nullptr};
    std::optional<vc::PointRef> highlightedPoint_;
    std::optional<vc::PointRef> selectedPoint_;
    mutable int projectionCalls_{0};
    std::uint64_t projectionGeneration_{0};
    std::set<std::string> intersects_;
    float depthLo_{0.0f};
    float depthHi_{0.0f};
};



// Exposes the overlay's primitives for a viewer.
class SupportProbeOverlay final : public InkDetectionOverlayController {
public:
    using InkDetectionOverlayController::InkDetectionOverlayController;
    std::vector<OverlayPrimitive> primitivesFor(VolumeViewerBase* viewer)
    {
        OverlayBuilder builder(viewer);
        collectPrimitives(viewer, builder);
        return builder.takePrimitives();
    }
};

} // namespace

TEST_CASE("CState batches surface catalog mutations into one notification")
{
    int changedCount = 0;
    int willDeleteCount = 0;
    std::string changedName;
    CState state;
    auto first = makeSurface("first");
    auto second = makeSurface("second");

    const auto changedConnection = QObject::connect(
        &state, &CState::surfaceChanged,
        [&changedCount, &changedName](std::string name, std::shared_ptr<Surface>, bool) {
            ++changedCount;
            changedName = std::move(name);
        });
    const auto deleteConnection = QObject::connect(
        &state, &CState::surfaceWillBeDeleted,
        [&willDeleteCount](std::string, std::shared_ptr<Surface>) {
            ++willDeleteCount;
        });

    state.setSurfacesBatch({
        {"first", first},
        {"second", second},
    });

    CHECK(changedCount == 1);
    CHECK(changedName.empty());
    CHECK(willDeleteCount == 0);
    CHECK(state.surface("first") == first);
    CHECK(state.surface("second") == second);

    state.setSurfacesBatch({
        {"first", nullptr},
        {"second", first},
    });

    CHECK(changedCount == 2);
    CHECK(changedName.empty());
    CHECK(willDeleteCount == 0);
    CHECK(state.surface("first") == nullptr);
    CHECK(state.surface("second") == first);

    QObject::disconnect(changedConnection);
    QObject::disconnect(deleteConnection);
}

TEST_CASE("CState::closeAll clears the project's surfaces and keeps the view planes")
{
    for (const bool withProject : {false, true}) {
        CState state;
        if (withProject) {
            const auto store = vc::test::createTestProject();
            state.setVpkg(VolumePkg::open(store.path));
        }
        state.setSurface("segmentation", makeSurface("segmentation"));
        state.setSurface("other", makeSurface("other"));
        const auto xy = state.surface("xy plane");
        REQUIRE(xy);

        state.closeAll();

        CHECK(state.surface("segmentation") == nullptr);
        CHECK(state.surface("other") == nullptr);
        CHECK(state.surface("xy plane") == xy);
        CHECK(state.surface("xz plane"));
        CHECK(state.surface("yz plane"));
    }
}

TEST_CASE("ink detection options follow the active catalog surface")
{
    int argc = 0;
    QCoreApplication app(argc, nullptr);
    CatalogFixture fixture("options", "prediction.jpg");
    writeFile(fixture.inkFile, "not-empty");

    auto source = fixture.surface();
    fixture.state.setSurface("segmentation", source, false, false);

    InkDetectionOverlayController overlay(&fixture.state);
    overlay.setSurfaceCatalog(fixture.catalog.get());
    REQUIRE(overlay.options().size() == 1);
    CHECK(overlay.options().front().localPath == fixture.inkFile);
    CHECK(overlay.options().front().name == "prediction.jpg");

    // A preview of the same surface keeps them; another surface has none.
    fixture.state.setSurface("segmentation", fixture.surface(), false, false);
    CHECK(overlay.options().size() == 1);
    fixture.state.setSurface("segmentation", makeSurface({}), false, false);
    CHECK(overlay.options().empty());
}

TEST_CASE("ink detection overlay flips the displayed image")
{
    int argc = 0;
    QCoreApplication app(argc, nullptr);
    CatalogFixture fixture("flip", "prediction.png");
    writeGrayImage(fixture.inkFile);

    fixture.state.setSurface("segmentation", fixture.surface(), false, false);

    InkDetectionOverlayController overlay(&fixture.state);
    overlay.setSurfaceCatalog(fixture.catalog.get());
    REQUIRE(overlay.options().size() == 1);
    overlay.setSelectedPath(overlay.options().front().localPath);

    REQUIRE(!overlay.selectedImageForTesting().isNull());
    CHECK(qRed(overlay.selectedImageForTesting().pixel(0, 0)) == 10);
    CHECK(qAlpha(overlay.selectedImageForTesting().pixel(0, 0)) == 10);

    overlay.setHorizontalFlip(true);
    CHECK(overlay.horizontalFlip());
    CHECK(qRed(overlay.selectedImageForTesting().pixel(0, 0)) == 30);
    CHECK(qRed(overlay.selectedImageForTesting().pixel(2, 0)) == 10);

    overlay.setVerticalFlip(true);
    CHECK(overlay.verticalFlip());
    CHECK(qRed(overlay.selectedImageForTesting().pixel(0, 0)) == 60);
    CHECK(qRed(overlay.selectedImageForTesting().pixel(2, 1)) == 10);

    overlay.setHorizontalFlip(false);
    CHECK(!overlay.horizontalFlip());
    CHECK(qRed(overlay.selectedImageForTesting().pixel(0, 0)) == 40);
    CHECK(qRed(overlay.selectedImageForTesting().pixel(2, 1)) == 30);
}

namespace {

// A 3x3 surface whose middle row was filled, scored trusted / check / do not read.
struct TrustFixture {
    fs::path root = tempRoot("trust");
    std::shared_ptr<QuadSurface> surface;
    cv::Mat_<uint8_t> trust = cv::Mat_<uint8_t>(3, 3, uint8_t(0));

    TrustFixture()
    {
        cv::Mat_<cv::Vec3f> points(3, 3);
        for (int y = 0; y < 3; ++y)
            for (int x = 0; x < 3; ++x)
                points(y, x) = cv::Vec3f(100.0f + x, 200.0f + y, 300.0f);
        surface = std::make_shared<QuadSurface>(points, cv::Vec2f(1.0f, 1.0f));
        surface->id = "filled";
        surface->path = root;
        trust(1, 0) = vc3d::inpaint_trust::Trusted;
        trust(1, 1) = vc3d::inpaint_trust::Check;
        trust(1, 2) = vc3d::inpaint_trust::DoNotRead;
        surface->setChannel(vc3d::inpaint_trust::kChannel, trust);
    }

    // What the second-opinion tool writes for the surface as it is now.
    nlohmann::json report() const
    {
        double sum = 0.0;
        for (int x = 0; x < 3; ++x) {
            const cv::Vec3f p = (*surface->rawPointsPtr())(1, x);
            sum += double(p[0]) + double(p[1]) + double(p[2]);
        }
        return {{"fingerprint", {{"rows", 3}, {"cols", 3}, {"scored_cells", 3}, {"coord_sum", sum}}}};
    }
    void writeReport(const nlohmann::json& body) const
    {
        writeFile(root / vc3d::inpaint_trust::kReportFile, body.dump());
    }
};

} // namespace

TEST_CASE("inpaint trust classes are only current for the fill they were scored on")
{
    namespace trust = vc3d::inpaint_trust;
    TrustFixture f;
    const auto report = f.report();
    const cv::Mat_<cv::Vec3f> points = f.surface->rawPointsPtr()->clone();

    auto summary = trust::summarize(f.trust, points, report);
    CHECK(summary.current);
    CHECK(summary.trusted == 1);
    CHECK(summary.check == 1);
    CHECK(summary.doNotRead == 1);

    // A filled cell moved by a tenth of a voxel (e.g. another Inpaint run).
    cv::Mat_<cv::Vec3f> moved = points.clone();
    moved(1, 1)[2] += 0.1f;
    summary = trust::summarize(f.trust, moved, report);
    CHECK(!summary.current);
    CHECK(summary.reason == "filled cells moved since scoring");

    // A scored cell removed from the surface.
    cv::Mat_<cv::Vec3f> removed = points.clone();
    removed(1, 0) = cv::Vec3f(-1.0f, -1.0f, -1.0f);
    CHECK(!trust::summarize(f.trust, removed, report).current);

    // Regrown to another grid size, a report without fingerprint, or no report.
    CHECK(!trust::summarize(f.trust, cv::Mat_<cv::Vec3f>(4, 3, cv::Vec3f(1, 1, 1)), report).current);
    CHECK(!trust::summarize(f.trust, points, nlohmann::json{{"filled_cells", 3}}).current);
    CHECK(!trust::summarize(f.trust, points, nlohmann::json()).current);

    // Out-of-date classes never draw a fill as trusted or check.
    CHECK(trust::colour(trust::Trusted, false) == trust::colour(trust::DoNotRead, true));
    CHECK(trust::colour(trust::Check, false) == trust::colour(trust::DoNotRead, true));
    CHECK(trust::colour(trust::None, false)[3] == 0);
    CHECK(trust::colour(trust::Trusted, true) != trust::colour(trust::DoNotRead, true));
}

TEST_CASE("ink detection overlay offers and draws the inpaint trust classes")
{
    int argc = 0;
    QCoreApplication app(argc, nullptr);
    TrustFixture f;
    f.writeReport(f.report());

    CState state;
    state.setSurface("segmentation", f.surface, false, false);
    InkDetectionOverlayController overlay(&state);
    overlay.refreshAvailableDetections();

    const auto trustOption = [&]() -> const InkDetectionOverlayController::Option* {
        for (const auto& option : overlay.options())
            if (option.surfaceChannel == vc3d::inpaint_trust::kChannel) return &option;
        return nullptr;
    };
    REQUIRE(trustOption() != nullptr);
    CHECK(trustOption()->label.startsWith("Inpaint trust: 1 trusted (green), 1 check (yellow), 1 do not read (red)"));

    overlay.setSelectedPath(trustOption()->localPath);
    const QImage& image = overlay.selectedImageForTesting();
    REQUIRE(!image.isNull());
    CHECK(qAlpha(image.pixel(0, 0)) == 0); // traced cell: clear
    CHECK(qGreen(image.pixel(0, 1)) > qRed(image.pixel(0, 1))); // trusted: green
    CHECK(qRed(image.pixel(1, 1)) > 200);
    CHECK(qGreen(image.pixel(1, 1)) > 150); // check: yellow
    CHECK(qRed(image.pixel(2, 1)) > 200);
    CHECK(qGreen(image.pixel(2, 1)) < 60); // do not read: red

    // The fill changes in place (another Inpaint run): the classes go out of date
    // and every scored cell turns red.
    (*f.surface->rawPointsPtr())(1, 0)[0] += 2.0f;
    state.setSurface("segmentation", f.surface, false, true);
    REQUIRE(trustOption() != nullptr);
    CHECK(trustOption()->label.startsWith("Inpaint trust OUT OF DATE (filled cells moved since scoring)"));
    overlay.setSelectedPath(trustOption()->localPath);
    const QImage& stale = overlay.selectedImageForTesting();
    REQUIRE(!stale.isNull());
    CHECK(qGreen(stale.pixel(0, 1)) < 60);
    CHECK(qGreen(stale.pixel(1, 1)) < 60);
    CHECK(qRed(stale.pixel(0, 1)) > 200);
}

TEST_CASE("inpaint trust report is read from the surface meta, as a store import keeps it")
{
    int argc = 0;
    QCoreApplication app(argc, nullptr);
    const auto labelOf = [](InkDetectionOverlayController& overlay) {
        for (const auto& option : overlay.options())
            if (option.surfaceChannel == vc3d::inpaint_trust::kChannel) return option.label;
        return QString();
    };
    {
        // No report anywhere: shown, but out of date.
        TrustFixture f;
        CState state;
        state.setSurface("segmentation", f.surface, false, false);
        InkDetectionOverlayController overlay(&state);
        overlay.refreshAvailableDetections();
        CHECK(labelOf(overlay).startsWith("Inpaint trust OUT OF DATE (no fingerprint"));
    }
    {
        TrustFixture f;
        f.surface->path.clear();
        f.surface->meta = nlohmann::json::object();
        f.surface->meta[vc3d::inpaint_trust::kChannel] = f.report();
        CState state;
        state.setSurface("segmentation", f.surface, false, false);
        InkDetectionOverlayController overlay(&state);
        overlay.refreshAvailableDetections();
        CHECK(labelOf(overlay).startsWith("Inpaint trust: 1 trusted"));
    }
    {
        // A store import keeps the tifxyz meta.json under "source".
        TrustFixture f;
        f.surface->path.clear();
        f.surface->meta = nlohmann::json::object();
        f.surface->meta["source"][vc3d::inpaint_trust::kChannel] = f.report();
        CState state;
        state.setSurface("segmentation", f.surface, false, false);
        InkDetectionOverlayController overlay(&state);
        overlay.refreshAvailableDetections();
        CHECK(labelOf(overlay).startsWith("Inpaint trust: 1 trusted"));
    }
}

TEST_CASE("reading safety hides ink on cells the trust classes say not to read")
{
    namespace trust = vc3d::inpaint_trust;
    TrustFixture f;
    using RS = trust::ReadSafety;
    const auto hidden = [&](bool current, RS safety) { return trust::hiddenInkCells(f.trust, current, safety, 3, 3); };

    CHECK(cv::countNonZero(hidden(true, RS::Off)) == 0);
    CHECK(cv::countNonZero(hidden(false, RS::Off)) == 0); // the setting is off: the user sees everything

    auto h = hidden(true, RS::HideDoNotRead);
    CHECK(cv::countNonZero(h) == 1);
    CHECK(h(1, 2) == 255);

    h = hidden(true, RS::HideCheck);
    CHECK(cv::countNonZero(h) == 2);
    CHECK(h(1, 1) == 255);
    CHECK(h(1, 2) == 255);
    CHECK(h(1, 0) == 0); // trusted: ink stays

    // Out of date: every scored cell is hidden, trusted ones too; traced cells stay.
    for (const RS safety : {RS::HideDoNotRead, RS::HideCheck}) {
        h = hidden(false, safety);
        CHECK(cv::countNonZero(h) == 3);
        CHECK(h(1, 0) == 255);
        CHECK(h(0, 0) == 0);
    }

    // A trust map of another grid size cannot be placed: hide all of it.
    CHECK(cv::countNonZero(trust::hiddenInkCells(f.trust, true, RS::HideDoNotRead, 4, 3)) == 12);
}

TEST_CASE("ink detection overlay blanks the ink on fills it should not be read on")
{
    namespace trust = vc3d::inpaint_trust;
    using RS = trust::ReadSafety;
    int argc = 0;
    QCoreApplication app(argc, nullptr);
    CatalogFixture fixture("safety", "prediction.png");
    // A 6x6 ink detection on the 3x3 surface: 2x2 pixels per cell, all ink.
    fs::create_directories(fixture.inkFile.parent_path());
    REQUIRE(cv::imwrite(fixture.inkFile.string(), cv::Mat_<uint8_t>(6, 6, uint8_t(200))));

    // The surface's middle row was filled and scored trusted / check / do not read.
    auto surface = fixture.surface();
    cv::Mat_<uint8_t> classes(3, 3, uint8_t(0));
    classes(1, 0) = trust::Trusted;
    classes(1, 1) = trust::Check;
    classes(1, 2) = trust::DoNotRead;
    surface->setChannel(trust::kChannel, classes);
    surface->meta[trust::kChannel] = {{"fingerprint", {{"rows", 3}, {"cols", 3}, {"scored_cells", 3}, {"coord_sum", 0.0}}}};
    fixture.state.setSurface("segmentation", surface, false, false);

    InkDetectionOverlayController overlay(&fixture.state);
    overlay.setSurfaceCatalog(fixture.catalog.get());
    REQUIRE(overlay.options().size() == 2); // the ink detection and Inpaint trust
    REQUIRE(overlay.options().front().surfaceChannel.empty());
    overlay.setSelectedPath(overlay.options().front().localPath);
    CHECK(overlay.readSafetyApplies());

    // The alpha of each 2x2 block, one per surface cell, as a 3x3 string of '#' (ink) and '.' (blank).
    const auto shown = [&]() {
        const QImage& image = overlay.selectedImageForTesting();
        REQUIRE(image.width() == 6);
        std::string cells;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                const bool ink = qAlpha(image.pixel(2 * c, 2 * r)) == 200 && qAlpha(image.pixel(2 * c + 1, 2 * r + 1)) == 200;
                const bool blank = qAlpha(image.pixel(2 * c, 2 * r)) == 0 && qAlpha(image.pixel(2 * c + 1, 2 * r + 1)) == 0;
                cells += ink ? '#' : blank ? '.' : '?';
            }
            cells += '/';
        }
        return cells;
    };
    CHECK(shown() == "###/###/###/");
    CHECK(overlay.hiddenInkCells() == 0);

    overlay.setReadSafety(RS::HideDoNotRead);
    CHECK(shown() == "###/##./###/");
    CHECK(overlay.hiddenInkCells() == 1);

    overlay.setReadSafety(RS::HideCheck);
    CHECK(shown() == "###/#../###/");

    // Flipping the image keeps the blanks on the same surface cells.
    overlay.setHorizontalFlip(true);
    CHECK(shown() == "###/#../###/");
    overlay.setHorizontalFlip(false);

    // The fill changes in place (another Inpaint run): every scored cell is blanked.
    overlay.setReadSafety(RS::HideDoNotRead);
    (*surface->rawPointsPtr())(1, 0)[0] += 2.0f;
    fixture.state.setSurface("segmentation", surface, false, true);
    CHECK(shown() == "###/.../###/");
    CHECK(overlay.hiddenInkCells() == 3);

    // Showing the trust classes themselves is never blanked.
    for (const auto& option : overlay.options())
        if (option.surfaceChannel == trust::kChannel) overlay.setSelectedPath(option.localPath);
    CHECK(!overlay.readSafetyApplies());
    CHECK(qAlpha(overlay.selectedImageForTesting().pixel(0, 1)) == 255);
}

TEST_CASE("Project stores are peers with independent persistent per-kind selections")
{
    const auto project = vc::test::createTestProject();
    const auto other = vc::test::createTestProject();
    CState state;
    state.setVpkg(project.open());
    const auto first = state.storeFor("surface");
    REQUIRE(first);
    const auto second = state.attachStore(other.storePath, "vc-test");
    REQUIRE(state.attachedStores().size() == 2);
    CHECK(state.storeFor("fiber") == first);
    for (const auto& kind : CState::routableKinds()) {
        state.setStoreFor(kind, second);
        CHECK(state.storeFor(kind) == second);
        state.setStoreFor(kind, first);
    }
    state.setStoreFor("fiber", second);
    state.setStoreFor("umbilicus", second);
    CHECK(state.storeFor("surface") == first);
    CHECK(state.storeFor("volume_transform") == first);
    auto document = vc::project::ProjectDocument::load(project.path);
    CHECK(document.data()["selections"]["fiber"] != document.data()["selections"]["surface"]);
    state.prepareStoreSwitch = [] { return false; };
    CHECK_THROWS(state.setStoreFor("fiber", first));
    CHECK(state.storeFor("fiber") == second);
    state.prepareStoreSwitch = {};
    state.detachStore(second);
    CHECK_FALSE(state.storeFor("fiber"));
    CHECK_FALSE(state.storeFor("umbilicus"));
    CHECK(fs::exists(other.storePath));
    CHECK_THROWS(state.detachStore(*first));
    state.closeProject();
    state.setVpkg(project.open());
    CHECK_FALSE(state.storeFor("fiber"));
    CHECK(state.storeFor("surface"));
}

TEST_CASE("Unavailable store references survive opening and can be relocated")
{
    const auto project = vc::test::createTestProject();
    const auto other = vc::test::createTestProject();
    auto document = vc::project::ProjectDocument::load(project.path);
    auto data = document.data();
    data["stores"].push_back({{"id", "unavailable"}, {"location", "missing.vcobj"}, {"read_only", true}});
    data["selections"]["fiber"] = "unavailable";
    document.replace(data);
    CState state;
    state.setVpkg(project.open());
    CHECK(state.hasVpkg());
    CHECK_FALSE(state.storeFor("fiber"));
    CHECK(state.storeFor("surface"));
    CHECK(state.vpkg()->document().data() == data);
    state.replaceStoreReference("unavailable", other.storePath);
    REQUIRE(state.storeFor("fiber"));
    CHECK_FALSE(state.objectStoreSession()->writable(*state.storeFor("fiber")));
    CHECK(state.vpkg()->document().data()["selections"]["fiber"] == "unavailable");
}

TEST_CASE("A failed point-collection save prevents switching its store")
{
    const auto project = vc::test::createTestProject();
    const auto other = vc::test::createTestProject();
    CState state;
    state.setVpkg(project.open());
    const auto first = state.storeFor("point_collection");
    REQUIRE(first);
    const auto second = state.attachStore(other.storePath, "vc-test");
    const std::filesystem::path volumeRoot2 = vc::test::testProjectDirectory() / "point-save-failure";
    const vcr::zarr::CreateOptions levelZero2{.shape = {4, 4, 4}, .chunks = {4, 4, 4}, .compressor = "", .overwrite = true};
    vcr::zarr::Writer::create(volumeRoot2 / "0", levelZero2);
    std::ofstream(volumeRoot2 / "meta.json") << nlohmann::json{{"type", "vol"}, {"uuid", "point-save-failure"}, {"name", "point-save-failure"}, {"format", "zarr"}, {"width", 4}, {"height", 4}, {"slices", 4}, {"voxelsize", 1.0}}.dump();
    auto volume = Volume::New(volumeRoot2);
    state.setCurrentVolume(volume);
    state.pointCollection()->addPoint("unsaved", {1, 2, 3});
    const auto before = state.vpkg()->document().data();
    // Simulate a lost store connection while the debounce has pending work.
    state.objectStoreSession()->detach(*first);
    CHECK_THROWS(state.setStoreFor("point_collection", second));
    CHECK(state.storeFor("point_collection") == first);
    CHECK(state.vpkg()->document().data() == before);
    CHECK(state.pointCollection()->getCollectionId("unsaved").has_value());
    CHECK_THROWS(state.savePointCollections()); // Still pending, not silently dropped.
    CHECK_THROWS(state.closeAll());
    CHECK(state.pointCollection()->getCollectionId("unsaved").has_value());
}

TEST_CASE("inpaint support flags are drawn on their own vertices under a non-affine, axis-swapped view")
{
    if (qEnvironmentVariableIsEmpty("QT_QPA_PLATFORM")) {
        qputenv("QT_QPA_PLATFORM", "offscreen");
    }
    int argc = 0;
    QApplication app(argc, nullptr);
    CState state;

    cv::Mat_<cv::Vec3f> points(3, 3);
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            points(r, c) = cv::Vec3f(float(c), float(r), 5.0f);
    points(1, 1) = cv::Vec3f(-1.0f, -1.0f, -1.0f);
    auto surface = std::make_shared<QuadSurface>(points, cv::Vec2f(1.0f, 1.0f));
    surface->id = "support-surface";

    SupportProbeOverlay overlay(&state);

    // An all-zero raster (flags invalidated by an edit) offers nothing.
    surface->setChannel(INPAINT_SUPPORT_CHANNEL, cv::Mat_<uint8_t>(3, 3, uint8_t(0)));
    state.setSurface("segmentation", surface, false, false);
    CHECK(overlay.options().empty());

    cv::Mat_<uint8_t> flags(3, 3, uint8_t(INPAINT_SUPPORTED));
    flags(0, 0) = INPAINT_WEAK;
    flags(2, 1) = INPAINT_UNSUPPORTED;
    flags(1, 1) = INPAINT_UNSUPPORTED; // on the invalid vertex: not drawn
    surface->setChannel(INPAINT_SUPPORT_CHANNEL, flags);
    state.setSurface("segmentation", surface, false, false);
    state.setSurface("segmentation", nullptr, false, false);
    state.setSurface("segmentation", surface, false, false);
    REQUIRE(overlay.options().size() == 1);
    overlay.setSelectedPath(overlay.options().front().localPath);
    // Published-image flips do not move flags that belong to vertices.
    overlay.setHorizontalFlip(true);

    SupportFakeViewer viewer;
    viewer.setCurrentSurface(surface);
    const auto primitives = overlay.primitivesFor(&viewer);

    const cv::Vec3f center = surface->center();
    auto vertexToScene = [&](int row, int col) {
        return viewer.surfaceCoordsToScene(float(col) - center[0], float(row) - center[1]);
    };
    std::vector<QPainterPath> weak;
    std::vector<QPainterPath> unsupported;
    for (const auto& primitive : primitives) {
        const auto* path = std::get_if<ViewerOverlayControllerBase::PainterPathPrimitive>(&primitive);
        REQUIRE(path != nullptr);
        if (path->style.brushColor.red() == 255) weak.push_back(path->path);
        else unsupported.push_back(path->path);
    }
    REQUIRE(weak.size() == 1);
    REQUIRE(unsupported.size() == 1);
    CHECK(weak.front().contains(vertexToScene(0, 0)));
    CHECK(!weak.front().contains(vertexToScene(0, 2))); // where a flip would put it
    CHECK(!weak.front().contains(vertexToScene(0, 1)));
    CHECK(unsupported.front().contains(vertexToScene(2, 1)));
    CHECK(!unsupported.front().contains(vertexToScene(1, 1)));
    CHECK(!unsupported.front().contains(vertexToScene(1, 2)));
    CHECK(!unsupported.front().contains(vertexToScene(2, 0)));
}

TEST_CASE("inpaint trust classes are drawn on their own vertices, and all red when out of date")
{
    if (qEnvironmentVariableIsEmpty("QT_QPA_PLATFORM")) {
        qputenv("QT_QPA_PLATFORM", "offscreen");
    }
    int argc = 0;
    QApplication app(argc, nullptr);
    CState state;
    namespace trust = vc3d::inpaint_trust;

    TrustFixture f;
    f.surface->meta[trust::kChannel] = f.report();
    SupportProbeOverlay overlay(&state);
    state.setSurface("segmentation", f.surface, false, false);
    const auto select = [&]() {
        for (const auto& option : overlay.options())
            if (option.surfaceChannel == trust::kChannel) overlay.setSelectedPath(option.localPath);
    };
    select();
    // Published-image flips do not move classes that belong to vertices.
    overlay.setHorizontalFlip(true);

    SupportFakeViewer viewer;
    viewer.setCurrentSurface(f.surface);
    const cv::Vec3f center = f.surface->center();
    auto vertexToScene = [&](int row, int col) {
        return viewer.surfaceCoordsToScene(float(col) - center[0], float(row) - center[1]);
    };
    const auto colourAt = [&](int row, int col) {
        QColor found; // invalid: nothing drawn there
        for (const auto& primitive : overlay.primitivesFor(&viewer)) {
            const auto* path = std::get_if<ViewerOverlayControllerBase::PainterPathPrimitive>(&primitive);
            REQUIRE(path != nullptr);
            if (path->path.contains(vertexToScene(row, col))) found = path->style.brushColor;
        }
        return found;
    };
    const auto is = [](const QColor& colour, trust::Class cls) {
        const cv::Vec4b c = trust::colour(cls, true);
        return colour.isValid() && colour.red() == c[2] && colour.green() == c[1] && colour.blue() == c[0];
    };
    CHECK(is(colourAt(1, 0), trust::Trusted));
    CHECK(is(colourAt(1, 1), trust::Check));
    CHECK(is(colourAt(1, 2), trust::DoNotRead));
    CHECK(!colourAt(0, 0).isValid()); // traced cells stay clear
    CHECK(!colourAt(2, 2).isValid());

    // The fill moved after scoring: every scored cell is drawn "do not read".
    (*f.surface->rawPointsPtr())(1, 0)[2] += 5.0f;
    state.setSurface("segmentation", nullptr, false, false);
    state.setSurface("segmentation", f.surface, false, false);
    select();
    CHECK(is(colourAt(1, 0), trust::DoNotRead));
    CHECK(is(colourAt(1, 1), trust::DoNotRead));
    CHECK(is(colourAt(1, 2), trust::DoNotRead));
    CHECK(!colourAt(0, 0).isValid());
}
