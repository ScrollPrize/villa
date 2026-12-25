#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <vc_object_store/objects/CatalogStore.hpp>
#include <doctest/doctest.h>

#include "CState.hpp"
#include "vc/ui/VCCollection.hpp"
#include "SurfaceCatalog.hpp"
#include "overlays/InkDetectionOverlayController.hpp"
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

#include <vc_object_store/objects/StoreReader.hpp>
#include <vc_object_store/objects/TransactionJson.hpp>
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

TEST_CASE("ink detection options include the surface's ink channels")
{
    int argc = 0;
    QCoreApplication app(argc, nullptr);
    CState state;
    auto surface = makeSurface("segment");
    // Ink at two pixels per grid step, as `vc_object_ingest --surface-channel` stores it.
    cv::Mat_<uint8_t> ink(6, 6, uint8_t(0));
    ink(0, 0) = 200;
    ink(5, 5) = 50;
    surface->setChannel("ink_model_b", ink);
    surface->setChannel("ink", cv::Mat_<uint8_t>(3, 3, uint8_t(9)));
    surface->setChannel("generations", cv::Mat_<uint16_t>(3, 3, uint16_t(7)));
    surface->setChannel("inked", cv::Mat_<uint8_t>(3, 3, uint8_t(1)));
    state.setSurface("segmentation", surface, false, false);

    InkDetectionOverlayController overlay(&state);
    overlay.refreshAvailableDetections();
    REQUIRE(overlay.options().size() == 2);
    CHECK(overlay.options()[0].surfaceChannel == "ink");
    CHECK(overlay.options()[1].surfaceChannel == "ink_model_b");
    CHECK(overlay.options()[1].label == "ink_model_b");
    CHECK(!fs::exists(overlay.options()[1].localPath));

    overlay.setSelectedPath(overlay.options()[1].localPath);
    REQUIRE(overlay.hasLoadedSelection());
    CHECK(overlay.selectedIsSingleChannel());
    const QImage& image = overlay.selectedImageForTesting();
    CHECK(image.width() == 6);
    CHECK(image.height() == 6);
    CHECK(qRed(image.pixel(0, 0)) == 200);
    CHECK(qRed(image.pixel(5, 5)) == 50);
    CHECK(qAlpha(image.pixel(1, 1)) == 0);

    // Another surface has none of them.
    state.setSurface("segmentation", makeSurface("other"), false, false);
    CHECK(overlay.options().empty());
    CHECK(!overlay.hasLoadedSelection());
}

TEST_CASE("a selected ink channel follows the displayed revision even when unreadable")
{
    int argc = 0;
    QCoreApplication app(argc, nullptr);
    CState state;
    InkDetectionOverlayController overlay(&state);
    auto current = makeSurface("segment");
    current->setChannel("ink", cv::Mat_<uint8_t>(3, 3, uint8_t(190)));
    state.setSurface("segmentation", current);
    REQUIRE(overlay.options().size() == 1);
    overlay.setSelectedPath(overlay.options().front().localPath);
    REQUIRE(overlay.hasLoadedSelection());

    auto earlier = makeSurface("segment");
    earlier->setChannel("ink", cv::Mat_<uint8_t>(3, 3, uint8_t(35)));
    state.setSurface("segmentation", earlier);
    REQUIRE(overlay.hasLoadedSelection());
    CHECK(qRed(overlay.selectedImageForTesting().pixel(0, 0)) == 35);

    auto missing = makeSurface("segment");
    missing->setChannel("ink", cv::Mat());
    missing->setChannelLoader([](const std::string& name) -> cv::Mat {
        throw std::runtime_error("geometry revision not found: " + name);
    });
    CHECK_NOTHROW(state.setSurface("segmentation", missing));
    CHECK(!overlay.hasLoadedSelection());
    CHECK_NOTHROW(state.setSurface("segmentation", missing, false, true));
    CHECK(!overlay.hasLoadedSelection());
}

TEST_CASE("the same ink channel name on two surfaces gives two options")
{
    int argc = 0;
    QCoreApplication app(argc, nullptr);
    CState state;
    auto a = makeSurface("segment-a");
    auto b = makeSurface("segment-b");
    a->setChannel("ink", cv::Mat_<uint8_t>(3, 3, uint8_t(9)));
    b->setChannel("ink", cv::Mat_<uint8_t>(3, 3, uint8_t(9)));
    state.setSurface("segmentation", a, false, false);

    InkDetectionOverlayController overlay(&state);
    overlay.refreshAvailableDetections();
    REQUIRE(overlay.options().size() == 1);
    const auto keyA = overlay.options()[0].localPath;
    overlay.setSelectedPath(keyA);
    REQUIRE(overlay.hasLoadedSelection());

    state.setSurface("segmentation", b, false, false);
    REQUIRE(overlay.options().size() == 1);
    CHECK(overlay.options()[0].localPath != keyA);
    CHECK(overlay.selectedPath().empty());
    CHECK(!overlay.hasLoadedSelection());

    // Back on A, its own selection comes back.
    state.setSurface("segmentation", a, false, false);
    CHECK(overlay.selectedPath() == keyA);
    CHECK(overlay.hasLoadedSelection());
}

TEST_CASE("an in-place edit rereads the selected ink channel")
{
    int argc = 0;
    QCoreApplication app(argc, nullptr);
    CState state;
    auto surface = makeSurface("segment");
    cv::Mat_<uint8_t> ink(132, 132, uint8_t(0));
    ink(0, 1) = 200;
    surface->setChannel("ink_model_b", ink);
    state.setSurface("segmentation", surface, false, false);

    InkDetectionOverlayController overlay(&state);
    overlay.refreshAvailableDetections();
    REQUIRE(overlay.options().size() == 1);
    overlay.setSelectedPath(overlay.options()[0].localPath);
    REQUIRE(overlay.hasLoadedSelection());
    CHECK(qRed(overlay.selectedImageForTesting().pixel(1, 0)) == 200);

    surface->flipU();
    state.setSurface("segmentation", surface, false, true);
    REQUIRE(overlay.hasLoadedSelection());
    CHECK(qRed(overlay.selectedImageForTesting().pixel(1, 131)) == 200);
    CHECK(qAlpha(overlay.selectedImageForTesting().pixel(1, 0)) == 0);

    surface->setChannel("ink_model_c", cv::Mat_<uint8_t>(3, 3, uint8_t(5)));
    state.setSurface("segmentation", surface, false, true);
    CHECK(overlay.options().size() == 2);
}

TEST_CASE("ink detection overlay reads an ink channel from the object store")
{
    namespace vo = vc::objects;
    int argc = 0;
    QCoreApplication app(argc, nullptr);
    const auto root = tempRoot("store_channel");
    auto session = std::make_shared<vo::ObjectStoreSession>();
    vo::OpenOptions options;
    options.author = "ink-test";
    { auto created = vo::ObjectStore::create(root / "objects.vcobj", options); }
    const auto attachment = session->attach(root / "objects.vcobj", options);

    cv::Mat_<cv::Vec3f> points(3, 3);
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) points(r, c) = {float(c), float(r), 10.f};
    QuadSurface source(points, {1.0f, 1.0f});
    cv::Mat_<uint8_t> ink(6, 6);
    for (int r = 0; r < 6; ++r)
        for (int c = 0; c < 6; ++c) ink(r, c) = uint8_t(10 * r + c);
    source.setChannel("ink", ink);
    source.setChannel("ink_rgb", cv::Mat(3, 3, CV_8UC3, cv::Scalar(255, 0, 0)));
    source.setChannel("ink_rgba", cv::Mat(3, 3, CV_8UC4, cv::Scalar(10, 20, 30, 40)));
    const auto uuid = vo::util::newUuid();
    {
        vo::ObjectRecord record;
        record.uuid = uuid;
        record.kind = "surface";
        record.name = "segment";
        auto request = session->newRequest(attachment);
        request.expectedObjects = {{uuid, std::nullopt}};
        request.operations.push_back(vo::CreateObjectOp{vo::objectRecordJson(record)});
        request.operations.push_back(vo::PutGeometryOp{uuid, quad_surface_geometry(source), {}});
        session->submit(attachment, request);
    }

    std::shared_ptr<QuadSurface> loaded;
    std::string revision;
    session->readStore(attachment, [&](const vo::StoreReader& reader, const auto&) {
        loaded = load_quad_from_store(reader, uuid);
        revision = reader.currentGeometry(uuid)->uuid;
    });
    loaded->setChannelLoader(store_channel_loader(session, attachment, revision));
    REQUIRE(!loaded->channelLoaded("ink"));

    CState state;
    state.setSurface("segmentation", loaded, false, false);
    InkDetectionOverlayController overlay(&state);
    overlay.refreshAvailableDetections();
    REQUIRE(overlay.options().size() == 3);
    overlay.setSelectedPath(overlay.options().front().localPath);
    REQUIRE(overlay.hasLoadedSelection());
    const QImage& image = overlay.selectedImageForTesting();
    CHECK(image.width() == 6);
    CHECK(image.height() == 6);
    CHECK(qRed(image.pixel(3, 2)) == 23);
    CHECK(qRed(image.pixel(5, 5)) == 55);

    overlay.setSelectedPath(overlay.options()[1].localPath);
    CHECK(image.pixel(0, 0) == qRgb(255, 0, 0));
    overlay.setSelectedPath(overlay.options()[2].localPath);
    CHECK(image.pixel(0, 0) == qRgba(10, 20, 30, 40));

    state.setSurface("segmentation", nullptr, false, false);
    loaded.reset();
    session.reset();
    std::error_code ec;
    fs::remove_all(root, ec);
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
