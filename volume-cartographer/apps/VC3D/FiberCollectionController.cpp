#include "FiberCollectionController.hpp"
#include "FiberCollectionGeneratorDialog.hpp"
#include "PythonExecutable.hpp"
#include <QCoreApplication>
#include <QDialog>
#include <QLabel>
#include <QMainWindow>
#include <QProgressBar>
#include <QPushButton>
#include <QRegularExpression>
#include <QVBoxLayout>
#include <QFontMetricsF>
#include <iostream>
#include "vc_object_store/geometry/Geometry.hpp"
#include <vc_object_store/geometry/ArrayBytes.hpp>
#include <vc_object_store/objects/StoreReader.hpp>
#include <vc_object_store/store/GeometryViews.hpp>
#include "FiberOverlayColors.hpp"
#include "CState.hpp"
#include "ViewerManager.hpp"
#include "VCSettings.hpp"
#include "LineAnnotationController.hpp"
#include "LineAnnotationDialog.hpp"
#include "LineAnnotationGeneratedViews.hpp"
#include "volume_viewers/CChunkedVolumeViewer.hpp"
#include "volume_viewers/VolumeViewerBase.hpp"
#include "volume_viewers/CVolumeViewerView.hpp"
#include "vc/core/types/Volume.hpp"
#include "vc/core/util/PlaneSurface.hpp"
#include "vc/core/util/QuadSurface.hpp"
#include "ObjectStoreRegions.hpp"
#include <vc_object_store/objects/GeometryCoordinates.hpp>

#include <QColor>
#include <QFutureWatcher>
#include <QGraphicsView>
#include <QGuiApplication>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QPolygonF>
#include <QScopeGuard>
#include <QSettings>
#include <QStyleHints>
#include <QTimer>
#include <QtConcurrent/QtConcurrentRun>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <functional>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <unordered_set>
#include <utility>

using vc::fibers::Bounds;
using vc::fibers::Point;
using Json = nlohmann::json;
using vc3d::store::background;
using vc3d::store::Outcome;
namespace
{
// Colors of the generator's block states, in processing order.
QColor blockColor(const QString& state)
{
    if (state == "reading") return QColor("#6ec6ff");
    if (state == "predicting") return QColor("#2f7bff");
    if (state == "splines") return QColor("#a066ff");
    if (state == "stitching") return QColor("#ff9f1c");
    if (state == "stitched") return QColor("#ffd23f");
    if (state == "extending") return QColor("#ff4fb0");
    if (state == "done") return QColor("#3ecf6e");
    return QColor("#9e9e9e");
}
QString blockStateLabel(const QString& state)
{
    if (state == "reading") return QObject::tr("reading CT");
    if (state == "predicting") return QObject::tr("predicting");
    if (state == "splines") return QObject::tr("fitting splines");
    if (state == "stitching") return QObject::tr("stitching");
    if (state == "stitched") return QObject::tr("stitched");
    if (state == "extending") return QObject::tr("extending");
    if (state == "done") return QObject::tr("done");
    return QObject::tr("waiting");
}
// The section of a block by a plane, as a convex polygon in volume coordinates.
std::vector<cv::Vec3f> planeSection(const vc3d::fibergen::Block& block, const cv::Vec3f& origin, const cv::Vec3f& normal)
{
    std::array<cv::Vec3f, 8> corners;
    for (int c = 0; c < 8; ++c)
        for (int a = 0; a < 3; ++a)
            corners[c][a] = float(block.origin[a] + (((c >> a) & 1) ? block.size[a] : 0));
    std::vector<cv::Vec3f> points;
    auto add = [&points](const cv::Vec3f& p) {
        for (const auto& q : points)
            if (cv::norm(p - q) < 1e-3) return;
        points.push_back(p);
    };
    for (int c = 0; c < 8; ++c)
        for (int a = 0; a < 3; ++a) {
            const int d = c | (1 << a);
            if (d == c) continue;
            const float s0 = normal.dot(corners[c] - origin), s1 = normal.dot(corners[d] - origin);
            if (s0 * s1 > 0) continue;
            if (s0 == s1) {
                add(corners[c]);
                add(corners[d]);
            } else {
                add(corners[c] + (corners[d] - corners[c]) * (s0 / (s0 - s1)));
            }
        }
    if (points.size() < 3) return {};
    cv::Vec3f center(0, 0, 0);
    for (const auto& p : points) center += p;
    center *= 1.0f / float(points.size());
    int axis = 0;
    for (int a = 1; a < 3; ++a)
        if (std::abs(normal[a]) < std::abs(normal[axis])) axis = a;
    cv::Vec3f other(0, 0, 0);
    other[axis] = 1;
    const cv::Vec3f u = cv::normalize(normal.cross(other)), v = normal.cross(u);
    std::sort(points.begin(), points.end(), [&](const cv::Vec3f& p, const cv::Vec3f& q) {
        return std::atan2(v.dot(p - center), u.dot(p - center)) < std::atan2(v.dot(q - center), u.dot(q - center));
    });
    return points;
}

constexpr int64_t kCatalogPageSize = 200;
cv::Vec3f cvpoint(const Point& p)
{
    return {float(p[0]), float(p[1]), float(p[2])};
}
double dot(const Point& a, const Point& b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
bool inside(const Point& local, const Bounds& bounds)
{
    for (size_t i = 0; i < 3; ++i)
        if (local[i] < bounds.lower[i] || local[i] > bounds.upper[i])
            return false;
    return true;
}
// Consecutive groups are separated by the golden angle; saturation and value
// bands keep unusually large sets distinct.
QColor groupColor(uint64_t id)
{
    const int hue = static_cast<int>((id * 137ULL) % 360ULL);
    const int saturation = 190 + static_cast<int>((id / 360ULL) % 3ULL) * 25;
    const int value = 255 - static_cast<int>((id / 1080ULL) % 3ULL) * 20;
    return QColor::fromHsv(hue, saturation, value);
}
// The look of one linked control point, from every link on it, by the Line
// Annotation views' marker rule: pending wins, automatic only while every
// pending link on the point is automatic, the same-H/V warning of the winning
// state, a triangle for any adjacent link.
struct LinkMark {
    bool linked = false;
    bool pending = false;
    bool humanPending = false;
    bool sameHvPending = false;
    bool sameHvApproved = false;
    bool adjacent = false;
    void add(const vc::objects::EdgeRecord& edge, bool sameHv)
    {
        const auto meta = Json::parse(edge.meta);
        const bool linkPending = edge.approvalState != "approved";
        const bool linkAdjacent = meta.value("adjacent", false);
        const bool automatic = linkPending && !linkAdjacent && meta.value("auto", false);
        linked = true;
        pending = pending || linkPending;
        humanPending = humanPending || (linkPending && !automatic);
        adjacent = adjacent || linkAdjacent;
        if (sameHv) (linkPending ? sameHvPending : sameHvApproved) = true;
    }
    bool automatic() const { return pending && !humanPending; }
    bool sameHv() const { return pending ? sameHvPending : sameHvApproved; }
};
// Whether a link joins two fibers of the same known H/V family.
std::function<bool(const vc::objects::EdgeRecord&)> sameFamilyTest(
    const std::vector<vc::objects::ObjectRecord>& records)
{
    std::map<std::string, std::string> families;
    for (const auto& object : records)
        if (object.fiber && !object.fiber->family.empty()) families[object.uuid] = object.fiber->family;
    return [families = std::move(families)](const vc::objects::EdgeRecord& edge) {
        const auto a = families.find(edge.aUuid), b = families.find(edge.bUuid);
        return a != families.end() && b != families.end() && a->second == b->second;
    };
}
ViewerOverlayControllerBase::OverlayStyle linkMarkStyle(const LinkMark& mark, float opacity)
{
    const auto rgb = vc3d::line_annotation::linkStateRgb(mark.pending, mark.sameHv(), mark.automatic());
    ViewerOverlayControllerBase::OverlayStyle style;
    style.penColor = QColor(rgb.r, rgb.g, rgb.b, 245);
    style.brushColor = QColor(rgb.r, rgb.g, rgb.b, 175);
    style.penColor.setAlphaF(style.penColor.alphaF() * opacity);
    style.brushColor.setAlphaF(style.brushColor.alphaF() * opacity);
    style.penWidth = 2.0;
    style.z = 95;
    return style;
}
struct SelectedFiber {
    FiberCollectionController::CatalogRow row;
    vc::objects::PinnedObject pin;
    int64_t pointCount = 0;
    // In volume voxels, for a fiber bound to the volume.
    std::optional<double> volumeLength;
};
struct RegionResult {
    // The store's runs, in volume voxels.
    std::vector<vc::objects::VisibleRun> runs;
    bool complete = true;
    // The store stopped at the display limit (maximumObjects).
    bool limited{false};
    struct Control {
        std::string uuid;
        int index = 0;
        Point position;
    };
    std::vector<Control> controls;
    struct Ring {
        Point position;
        LinkMark mark;
    };
    std::vector<Ring> rings;
    // Visible fiber -> smallest UUID of its linked component.
    std::map<std::string, std::string> linkGroups;
};
struct ChainResult {
    struct Chain {
        std::string uuid;
        std::vector<cv::Vec3f> points;
        // Per control point (unlinked when !linked).
        std::vector<LinkMark> linkMarks;
    };
    std::vector<Chain> chains;
    std::map<std::string, std::string> linkGroups;
};
// Smallest UUID of each linked component among the given fibers.
template<class Component>
std::map<std::string, std::string> linkGroupsOf(const Component& componentOf,
                                                const std::set<std::string>& linked, const std::set<std::string>& drawn)
{
    std::map<std::string, std::string> groups;
    for (const auto& uuid : linked) {
        if (groups.contains(uuid)) continue;
        const auto component = componentOf(uuid);
        if (component.empty()) continue;
        const auto representative = *std::min_element(component.begin(), component.end());
        for (const auto& member : component)
            if (drawn.contains(member)) groups[member] = representative;
    }
    return groups;
}
// The control points of fiber geometry revisions in a volume's voxels
// (`mappings[i]` maps revision i's stored frame).
std::vector<std::vector<std::array<double, 3>>> controlsInVolume(const vc::objects::StoreReader& reader,
    const std::vector<std::string>& revisions, const std::vector<vc::objects::VolumeAffine>& mappings)
{
    const auto controls = reader.readGeometryArrays(revisions, "control_points");
    if (controls.dtype != "<f8") throw std::runtime_error("fiber control points must be float64");
    std::vector<std::vector<std::array<double, 3>>> result(revisions.size());
    for (size_t i = 0; i < revisions.size(); ++i)
        for (const auto& position : vc::objects::xyzFromBytes<double>(vc::objects::packedItem(controls, i)))
            result[i].push_back(mappings[i].apply(position));
    return result;
}
}  // namespace

struct FiberCollectionController::View {
    vc3d::store::RegionRequests region;
    std::optional<Slice> displayed;
    // Visible runs with the runtime ID of their fiber.
    struct Run {
        uint64_t fiber = 0;
        vc::objects::VisibleRun run;
    };
    std::vector<Run> runs;
    struct Control {
        uint64_t fiber = 0;
        int index = 0;
        Point position;
    };
    std::vector<Control> controls;
    std::vector<RegionResult::Ring> rings;
    std::unordered_map<uint64_t, uint64_t> linkGroups;
    struct Chain {
        uint64_t fiber = 0;
        std::vector<cv::Vec3f> points;
        std::vector<LinkMark> linkMarks;
    };
    std::vector<Chain> chains;
    std::optional<std::array<double, 6>> chainBox;
    // The installed region stopped at the display limit.
    bool limited{false};
    bool dirty{true};
    QRectF displayedRect;
    qreal displayedDpr{};
    FiberDisplayOptions displayedOptions;
    struct Hit {
        QPointF a, b;
        int64_t fiber;
    };
    std::vector<Hit> hits;
    struct ControlHit {
        QPointF position;
        uint64_t fiber = 0;
        int index = 0;
    };
    std::vector<ControlHit> controlHits;
};

FiberCollectionController::FiberCollectionController(CState* state, ViewerManager* manager, QObject* parent, LineAnnotationController* annotations)
    : ViewerOverlayControllerBase("fiber-collection", parent), state_(state), manager_(manager), annotations_(annotations)
{
    window_ = qobject_cast<QMainWindow*>(parent);
    generatorDialog_ = new QDialog(window_);
    generatorDialog_->setWindowTitle(tr("Generate automated fibers"));
    auto* layout = new QVBoxLayout(generatorDialog_);
    generatorStatus_ = new QLabel(generatorDialog_);
    generatorStatus_->setWordWrap(true);
    layout->addWidget(generatorStatus_);
    generatorProgress_ = new QProgressBar(generatorDialog_);
    generatorProgress_->setRange(0, 1000);
    generatorProgress_->hide();
    layout->addWidget(generatorProgress_);
    generatorCancel_ = new QPushButton(tr("Cancel"), generatorDialog_);
    layout->addWidget(generatorCancel_);
    generatorCancel_->hide();
    connect(generatorCancel_, &QPushButton::clicked, generatorDialog_, &QDialog::reject);
    connect(generatorDialog_, &QDialog::rejected, this, [this]() {
        if (!generator_) return;
        generatorError_ = tr("Cancelled.");
        generatorCancel_->setEnabled(false);
#ifdef Q_OS_WIN
        generator_->kill();
#else
        QProcess* process = generator_;
        process->terminate();
        QTimer::singleShot(10000, process, [process]() {
            if (process->state() != QProcess::NotRunning) process->kill();
        });
#endif
    });
    QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
    options_.minLengthMm = settings.value("fiberCollections/minLengthMm", 0.0).toDouble();
    options_.maxDisplayed = settings.value("fiberCollections/maxDisplayed", 5000).toInt();
    options_.lineWidth = settings.value("fiberCollections/lineWidth", 3.0).toDouble();
    options_.horizontal = settings.value("fiberCollections/showHorizontal", true).toBool();
    options_.vertical = settings.value("fiberCollections/showVertical", true).toBool();
    options_.rainbow = settings.value("fiberCollections/rainbowColors", false).toBool();
    options_.showFibers = settings.value("fiberCollections/showFibers", true).toBool();
    options_.showLinked = settings.value("fiberCollections/showLinked", false).toBool();
    options_.sliceDistance = settings.value("fiberCollections/sliceDistance", 3.0).toDouble();
    connect(state_, &CState::objectStoreChanged, this, [this](const vc::objects::StoreSessionEvent& event) {
        if (event.kind == vc::objects::StoreSessionEvent::Kind::Committed &&
            event.attachment != displayedStore()) return;
        if (!event.touches({"fiber", "fiber_branch", "volume_transform", "volume_transform_choice"})) return;
        projectChanged(event.kind == vc::objects::StoreSessionEvent::Kind::Committed);
    });
    connect(state_, &CState::volumeChanged, this, [this]() { closePreview(); projectChanged(); });
    connect(state_, &CState::storeRoutesChanged, this, [this]() { closePreview(); projectChanged(); });
    connect(state_, &CState::volumeClosing, this, [this]() { clear(); });
    bindToViewerManager(manager);
}
FiberCollectionController::~FiberCollectionController()
{
    disconnect(state_, nullptr, this, nullptr);
    if (generator_) {
        generator_->disconnect(this);
#ifndef Q_OS_WIN
        generator_->terminate();
        generator_->waitForFinished(3000);
#endif
        if (generator_->state() != QProcess::NotRunning)
            generator_->kill();
        generator_->waitForFinished(1000);
    }
    if (previewAttachment_) state_->releasePreparedStore(*previewAttachment_);
    delete generatorDialog_;
    for (auto& [v, s] : views_)
        if (s->region.cancelled)
            s->region.cancelled->store(true);
}
void FiberCollectionController::setOptions(const FiberDisplayOptions& options)
{
    if (options == options_) return;
    const auto previous = std::exchange(options_, options);
    emit optionsChanged();
    QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
    settings.setValue("fiberCollections/minLengthMm", options_.minLengthMm);
    settings.setValue("fiberCollections/maxDisplayed", options_.maxDisplayed);
    settings.setValue("fiberCollections/lineWidth", options_.lineWidth);
    settings.setValue("fiberCollections/showHorizontal", options_.horizontal);
    settings.setValue("fiberCollections/showVertical", options_.vertical);
    settings.setValue("fiberCollections/rainbowColors", options_.rainbow);
    settings.setValue("fiberCollections/showFibers", options_.showFibers);
    settings.setValue("fiberCollections/showLinked", options_.showLinked);
    settings.setValue("fiberCollections/sliceDistance", options_.sliceDistance);
    const bool filters = previous.minLengthMm != options_.minLengthMm ||
                         previous.horizontal != options_.horizontal || previous.vertical != options_.vertical;
    if (filters || previous.maxDisplayed != options_.maxDisplayed || previous.sliceDistance != options_.sliceDistance ||
        previous.showLinked != options_.showLinked || previous.showFibers != options_.showFibers)
        invalidate();
    else
        refreshAll();
    if (filters)
        listPage(true);
}
void FiberCollectionController::setLineAnnotationActive(bool active)
{
    lineAnnotationActive_ = active;
}
void FiberCollectionController::publishStatus(const QString& text)
{
    emit statusChanged(displayedStore().has_value(), text);
}
void FiberCollectionController::publishSelection(Selection selection)
{
    selection_ = std::move(selection);
    emit selectionChanged(selection_);
}
void FiberCollectionController::clearSelection()
{
    ++selectionRevision_;
    ++navigationRevision_;
    ++annotationRevision_;
    selected_ = 0;
    selectedPin_.reset();
    selectedBound_ = false;
    pendingAnnotation_ = 0;
    pendingIndex_.reset();
    for (const auto& connection : annotationRenderConnections_)
        disconnect(connection);
    annotationRenderConnections_.clear();
    publishSelection({});
    emit annotationStatusChanged({});
    refreshRegions();
    refreshAll();
}
void FiberCollectionController::clear()
{
    ++revision_;
    ++selectionRevision_;
    ++navigationRevision_;
    ++annotationRevision_;
    for (const auto& connection : annotationRenderConnections_)
        disconnect(connection);
    annotationRenderConnections_.clear();
    press_.reset();
    click_.reset();
    enabled_ = false;
    selected_ = 0;
    selectedPin_.reset();
    selectedBound_ = false;
    pendingAnnotation_ = 0;
    catalogCursor_.reset();
    for (auto& [v, s] : views_) {
        s->region.reset();
        s->runs.clear();
        s->controls.clear();
        s->rings.clear();
        s->linkGroups.clear();
        s->chains.clear();
        s->chainBox.reset();
        s->hits.clear();
        s->controlHits.clear();
        s->displayed.reset();
        s->dirty = true;
    }
    catalogPending_ = false;
    pendingIndex_.reset();
    emit catalogChanged({}, false);
    emit annotationStatusChanged({});
    publishSelection({});
    publishStatus(tr("No object store attached."));
    refreshAll();
}
void FiberCollectionController::projectChanged(bool preserveSelection)
{
    if (!preserveSelection) clear();
    else ++revision_;
    const auto connection = state_->objectStoreSession();
    const auto attachment = displayedStore();
    const auto volume = state_->currentVolume();
    if (!attachment || !annotations_) return;
    catalogCursor_.reset();
    if (preserveSelection) {
        // A commit revises the views in place: each keeps drawing what it has
        // until the replacement lands, so an edit never blanks the overlay.
        refreshRegions();
    } else {
        enabled_ = false;
        invalidate();
        publishStatus(tr("Reading fiber catalog metadata…"));
        nativeVoxelMm_ = state_->referenceVoxelSizeUm().value_or(1000.) / 1000.;
    }
    const auto rev = revision_;
    background<int64_t>(this,
        [connection, attachment=*attachment] {
            int64_t count = 0;
            connection->readStore(attachment, [&](const vc::objects::StoreReader& reader, const auto&) {
                count = reader.objectCount("fiber");
            });
            return count;
        },
        [this, rev, preserveSelection](Outcome<int64_t> result) {
            if (rev != revision_) return;
            if (!result.error.isEmpty()) { publishStatus(result.error); return; }
            totalFibers_ = result.value;
            const bool wasEnabled = std::exchange(enabled_, true);
            listPage(true);
            if (wasEnabled) publishCount();
            else invalidate();
            if (preserveSelection && selected_ > 0) selectFiber(selected_, false, false);
        });
}
void FiberCollectionController::publishCount()
{
    if (previewAttachment_) {
        publishStatus(tr("Preview · %1 generated fibers · read only").arg(totalFibers_));
        return;
    }
    publishStatus(options_.maxDisplayed
        ? tr("%1 fibers in store · up to %2 visible per view").arg(totalFibers_).arg(options_.maxDisplayed)
        : tr("%1 fibers in store · all visible fibers").arg(totalFibers_));
}
void FiberCollectionController::invalidate()
{
    if (enabled_)
        publishCount();
    for (auto& [v, s] : views_) {
        s->region.reset();
        s->displayed.reset();
        s->runs.clear();
        s->controls.clear();
        s->rings.clear();
        s->linkGroups.clear();
        s->chains.clear();
        s->chainBox.reset();
        s->hits.clear();
        s->controlHits.clear();
        s->dirty = true;
    }
    clearPointChainProjectionCache();
    refreshAll();
}
void FiberCollectionController::refreshRegions()
{
    for (auto& [v, s] : views_) {
        s->region.refresh();
        s->chainBox.reset();
        s->dirty = true;
    }
    refreshAll();
}
std::optional<std::string> FiberCollectionController::familyFilter() const
{
    if (options_.horizontal && !options_.vertical) return std::string{"H"};
    if (options_.vertical && !options_.horizontal) return std::string{"V"};
    return std::nullopt;
}
bool FiberCollectionController::noFamilies() const
{
    return !options_.horizontal && !options_.vertical;
}
void FiberCollectionController::firstPage()
{
    listPage(true);
}
void FiberCollectionController::nextPage()
{
    listPage(false);
}
void FiberCollectionController::listPage(bool reset)
{
    if (!enabled_ || previewAttachment_) return;
    if (reset) catalogCursor_.reset();
    if (catalogBusy_) { catalogPending_ = true; catalogPendingReset_ = catalogPendingReset_ || reset; return; }
    const auto rev = revision_;
    const auto volume = state_->currentVolume();
    // Longest first in the active volume's voxels, then fibers not bound to it.
    vc::objects::ObjectSelection selection;
    selection.kind = "fiber";
    selection.orderBy = "length_desc";
    selection.limit = kCatalogPageSize;
    selection.family = familyFilter();
    if (options_.minLengthMm > 0) selection.minLength = options_.minLengthMm / nativeVoxelMm_;
    if (volume) {
        // In the open volume's voxels: its store volume at its scale.
        const auto& target = *state_->annotationVolume();
        selection.volume = target.volume;
        selection.targetScale = target.scale;
        selection.includeUnbound = true;
    }
    if (catalogCursor_) {
        selection.afterUuid = catalogCursor_->uuid;
        selection.afterLength = catalogCursor_->length;
    }
    const auto filters = std::tuple{options_.minLengthMm, options_.horizontal, options_.vertical};
    catalogBusy_ = true;
    background<std::vector<CatalogRow>>(this,
        [connection=state_->objectStoreSession(), attachment=*displayedStore(),
         selection, none=noFamilies()]() {
            std::vector<CatalogRow> rows;
            if (none) return rows;
            connection->readStore(attachment, [&](const vc::objects::StoreReader& reader, const auto& cancelled) {
                std::vector<std::string> uuids;
                const auto transforms = reader.volumeTransforms();
                for (auto& record : reader.selectObjects(selection, std::vector<std::string>{"name", "tags", "fiber", "meta"})) {
                    CatalogRow row;
                    if (selection.volume)
                        row.mapping = transforms.toVolume(Json::parse(record.meta), *selection.volume, selection.targetScale);
                    uuids.push_back(record.uuid);
                    row.record = std::move(record);
                    rows.push_back(std::move(row));
                }
                if (rows.empty()) return;
                std::map<std::string, CatalogRow*> byUuid;
                for (auto& row : rows) byUuid[row.record.uuid] = &row;
                vc::objects::EdgeSelection edges;
                edges.kind = "fiber_branch";
                edges.endpointUuids = uuids;
                for (const auto& edge : reader.selectEdges(edges, std::vector<std::string>{"approval_state"})) {
                    for (const auto& endpoint : {edge.aUuid, edge.bUuid}) {
                        const auto found = byUuid.find(endpoint);
                        if (found == byUuid.end()) continue;
                        ++found->second->links;
                        if (edge.approvalState != "approved") ++found->second->pendingLinks;
                    }
                }
                // One graph query per linked network, not per row: every listed
                // member of a component takes its size from the first answer.
                for (auto& row : rows) {
                    if (row.links <= 0 || row.componentSize > 0) continue;
                    const auto component = reader.componentOf(row.record.uuid, {"fiber_branch"}, &cancelled);
                    row.componentSize = int(component.size());
                    for (const auto& member : component) {
                        const auto found = byUuid.find(member);
                        if (found != byUuid.end()) found->second->componentSize = row.componentSize;
                    }
                }
            });
            return rows;
        },
        [this, rev, filters, volume=bool(volume)](Outcome<std::vector<CatalogRow>> result) {
            catalogBusy_ = false;
            if (catalogPending_) {
                catalogPending_ = false;
                listPage(std::exchange(catalogPendingReset_, false));
                return;
            }
            if (rev != revision_ || filters != std::tuple{options_.minLengthMm, options_.horizontal, options_.vertical}) return;
            if (!result.error.isEmpty()) { publishStatus(result.error); return; }
            auto& rows = result.value;
            if (!rows.empty()) {
                // A bound row resumes by the volume length the store ordered it by;
                // an unbound one by UUID alone.
                const auto& last = rows.back();
                const double stored = last.record.fiber ? last.record.fiber->length : 0.0;
                catalogCursor_ = CatalogCursor{last.record.uuid, !volume ? std::optional(stored) : last.record.volumeLength};
            }
            const bool more = rows.size() == size_t(kCatalogPageSize);
            emit catalogChanged(std::move(rows), more);
        });
}
void FiberCollectionController::activateFiber(int64_t id)
{
    selectFiber(id, !lineAnnotationActive_, false);
}
void FiberCollectionController::selectFiber(int64_t id, bool focusView, bool openAnnotation)
{
    if (previewAttachment_) return;
    const auto uuid = annotations_ ? annotations_->fiberUuidForId(uint64_t(id)) : std::string{};
    if (!enabled_ || id <= 0 || uuid.empty())
        return;
    const std::optional<int> previousIndex = selected_ == id && !focusView ? std::optional(selection_.index) : std::nullopt;
    selected_ = id;
    ++navigationRevision_;
    pendingIndex_.reset();
    ++annotationRevision_;
    pendingAnnotation_ = 0;
    for (const auto& connection : annotationRenderConnections_)
        disconnect(connection);
    annotationRenderConnections_.clear();
    emit annotationStatusChanged(openAnnotation ? tr("Loading fiber #%1…").arg(id) : QString());
    const auto token = ++selectionRevision_;
    const auto rev = revision_;
    publishSelection({id, tr("Loading fiber #%1…").arg(id), {}, 0, 0, false});
    const vc::objects::VolumeVoxels volume = state_->annotationVolume().value_or(vc::project::AnnotationVolume{});
    background<SelectedFiber>(
        this,
        [connection=state_->objectStoreSession(),attachment=*displayedStore(),uuid,volume]() {
            SelectedFiber selected;
            connection->readStore(attachment, [&](const vc::objects::StoreReader& reader, const auto&) {
                const auto activeGeneration = reader.status().generation;
                const auto revision=reader.currentObject(uuid);
                if (!revision || revision->record.retired || !revision->record.fiber)
                    throw std::runtime_error("Fiber is no longer available");
                auto& row=selected.row;
                selected.pin=vc::objects::pinOf(attachment,*revision,activeGeneration);
                row.record=revision->record;
                if (!volume.volume.empty())
                    row.mapping = reader.volumeTransforms().toVolume(Json::parse(row.record.meta), volume.volume, volume.scale);
                if (!revision->geometryRevision) throw std::runtime_error("Fiber has no geometry");
                const auto fiber=vc::objects::GeometrySnapshot(reader).fiber(uuid,*revision->geometryRevision);
                selected.pointCount=fiber.linePointCount() ? fiber.linePointCount() : fiber.controlPointCount();
                if (row.mapping) {
                    // Annotated length: a manual fiber's extrapolated tails are not fiber.
                    const auto controls=fiber.controlPoints(0,fiber.controlPointCount());
                    std::vector<vc::geometry::Point> points;
                    if (fiber.linePointCount()) {
                        const auto line=fiber.linePoints(0,fiber.linePointCount());
                        const auto annotated=vc::geometry::annotatedLine(controls,line);
                        points.assign(annotated.begin(),annotated.end());
                    } else points=controls;
                    for(auto& point:points) point=row.mapping->apply(point);
                    selected.volumeLength=vc::geometry::polylineLength(points);
                }
            });
            return selected;
        },
        [this, id, token, rev, focusView, openAnnotation, previousIndex](const Outcome<SelectedFiber>& result) {
            if (rev != revision_ || token != selectionRevision_) return;
            if (!result.error.isEmpty()) {
                publishSelection({id, result.error, {}, 0, 0, false});
                if (openAnnotation) emit annotationStatusChanged(result.error);
                return;
            }
            const auto& row = result.value.row;
            // Region queries rank the selected fiber first; re-selecting the
            // same fiber (after a commit) leaves them as they are.
            const bool reselected = selectedPin_ && selectedPin_->identity() == result.value.pin.identity();
            selectedPin_ = result.value.pin;
            selectedBound_ = row.mapping.has_value();
            emit fiberRevealed(row);
            const auto pointCount = result.value.pointCount;
            const double length = result.value.volumeLength.value_or(-1.0);
            Selection selection;
            selection.id = id;
            selection.toolTip = QString::fromStdString(row.record.name);
            selection.text = length < 0 ? tr("#%1 · %2 points · coordinate binding required").arg(id).arg(pointCount)
                : tr("#%1 · %2 points · %3 mm\nFollow the complete stored fiber with the slider.").arg(id).arg(pointCount).arg(length * nativeVoxelMm_, 0, 'f', 2);
            selection.pointCount = pointCount;
            const int last = int(std::min<int64_t>(pointCount - 1, std::numeric_limits<int>::max()));
            selection.index = previousIndex ? std::clamp(*previousIndex, 0, std::max(last, 0)) : std::max(last, 0) / 2;
            selection.openable = annotations_ != nullptr;
            publishSelection(selection);
            if (!reselected) refreshRegions();
            if (focusView)
                navigate(selection.index);
            if (openAnnotation)
                showInLineAnnotation(id);
        });
}
void FiberCollectionController::navigate(int index)
{
    if (!selected_ || !enabled_ || !selectedPin_) return;
    selection_.index = index;
    if (!selectedBound_) selectedBound_ = annotations_->ensureFiberInVolume(uint64_t(selected_), true);
    if (!selectedBound_) return;
    ++navigationRevision_;
    pendingIndex_ = index;
    if (navigationBusy_)
        return;
    navigationBusy_ = true;
    pendingIndex_.reset();
    const auto rev = revision_;
    const auto token = navigationRevision_;
    background<Point>(
        this,
        [connection=state_->objectStoreSession(),pin=*selectedPin_,index,
         volume=vc::objects::VolumeVoxels(state_->annotationVolume().value_or(vc::project::AnnotationVolume{}))]() {
            Point point{};
            connection->readStore(pin.attachment, [&](const vc::objects::StoreReader& reader, const auto&) {
                // The fiber's point in the volume's voxels, through the store's mapping.
                const auto selected=reader.selectedObject(pin.reference().objectUuid, {}, {}, pin.reference());
                if (!selected || !selected->geometryRevision) throw std::runtime_error("Selected fiber is no longer retained");
                const auto fiber=vc::objects::GeometrySnapshot(reader).fiber(*selected);
                const auto shown=fiber.viewTransformedAt(volume.volume,volume.scale);
                const auto name=fiber.linePointCount()>0 ? "line_points" : "control_points";
                point=shown.points(name,index,1).front();
            });return point;
        },
        [this, rev, token](const Outcome<Point>& result) {
            navigationBusy_ = false;
            if (pendingIndex_) {
                const int next = *pendingIndex_;
                pendingIndex_.reset();
                navigate(next);
                return;
            }
            if (rev != revision_ || token != navigationRevision_)
                return;
            if (!result.error.isEmpty()) {
                auto selection = selection_;
                selection.text = result.error;
                publishSelection(selection);
                return;
            }
            manager_->centerFocusAt(cvpoint(result.value), {0, 0, 1}, "fiber-collection");
        });
}
std::optional<FiberCollectionController::Slice> FiberCollectionController::slice(VolumeViewerBase* viewer) const
{
    return planeViewRegion(viewer, options_.sliceDistance);
}
bool FiberCollectionController::isOverlayEnabledFor(VolumeViewerBase* viewer) const
{
    return viewer && ((enabled_ && options_.showFibers) || !generationBlocks_.empty());
}
bool FiberCollectionController::needsOverlayRebuild(VolumeViewerBase* viewer) const
{
    const auto drawn = drawnGeneration_.find(viewer);
    if (drawn == drawnGeneration_.end() || drawn->second != std::tuple(generationRevision_, visibleSceneRect(viewer), slice(viewer))) return true;
    const auto found = views_.find(viewer);
    if (found == views_.end()) return true;
    const auto& v = *found->second;
    const auto current = slice(viewer);
    if (!current) return true;
    return v.dirty || v.displayed != current || v.displayedRect != visibleSceneRect(viewer) ||
        v.displayedOptions != options_ ||
        v.displayedDpr != viewer->graphicsView()->viewport()->devicePixelRatioF();
}
void FiberCollectionController::request(VolumeViewerBase* viewer, const Slice& s)
{
    auto& ptr = views_[viewer];
    if (!ptr) {
        ptr = std::make_unique<View>();
        viewer->graphicsView()->viewport()->installEventFilter(this);
    }
    const double min = options_.minLengthMm / nativeVoxelMm_;
    const auto family = familyFilter();
    const auto maximum = options_.maxDisplayed;
    const bool linked = options_.showLinked;
    const bool started = vc3d::store::requestRegion<RegionResult>(this, ptr->region, s,
        [this, viewer]() -> View* {
            const auto found = views_.find(viewer);
            return found == views_.end() ? nullptr : found->second.get();
        },
        [connection=state_->objectStoreSession(),attachment=*displayedStore(),
         volume=vc::objects::VolumeVoxels(state_->annotationVolume().value_or(vc::project::AnnotationVolume{})),
         selectedUuid=selectedPin_ ? selectedPin_->reference().objectUuid : std::string{},min,maximum,family,linked,
         none=noFamilies()](const Slice& query, const std::atomic_bool& cancel) {
            RegionResult result;
            if (none || volume.volume.empty()) return result;
            // The region runs on the attachment's store (the host for a hosted
            // one); the reads after it annotate what it drew.
            const auto slice = vc3d::store::regionSlice(query);
            vc::objects::RegionOptions options;
            options.kind="fiber"; options.volume=volume.volume; options.targetScale=volume.scale; options.maximumObjects=maximum; options.minLength=min;
            if (!selectedUuid.empty()) options.selected=selectedUuid;
            options.family=family;
            auto attached=connection->geometryRegion({attachment},slice,options,[&](const auto&) { return cancel.load(); });
            if (attached.empty()) return result;
            auto& region=attached.front().result;
            connection->readStore(attachment, [&](const vc::objects::StoreReader& reader, const auto& cancelled) {
                result.complete = region.complete();
                result.limited = region.stop == vc::objects::RegionStop::ObjectLimit;
                // Runs arrive in volume voxels, merged in UUID order with the selected fiber first.
                std::map<std::string, std::optional<std::string>> drawn;
                std::map<std::string, vc::objects::VolumeAffine> mappings;
                std::map<std::string, vc::objects::ObjectVersion> references;
                for (auto& run : region.runs) {
                    references.emplace(run.objectUuid, run.objectReference);
                    mappings.emplace(run.objectUuid, run.objectToVolume.value_or(vc::objects::VolumeAffine{}));
                    auto& sampledRevision = drawn[run.objectUuid];
                    // Control points are annotation markers only on fibers drawn from a sampled line.
                    if (run.arrayName == "line_points") sampledRevision = run.revisionUuid;
                }
                result.runs = std::move(region.runs);
                if (drawn.empty()) return;
                std::vector<std::string> revisions, owners;
                std::vector<vc::objects::VolumeAffine> ownerMappings;
                for (const auto& [uuid, sampledRevision] : drawn)
                    if (sampledRevision && mappings.contains(uuid)) {
                        revisions.push_back(*sampledRevision);
                        owners.push_back(uuid);
                        ownerMappings.push_back(mappings.at(uuid));
                    }
                if (!revisions.empty()) {
                    const auto controls = controlsInVolume(reader, revisions, ownerMappings);
                    for (size_t i = 0; i < owners.size(); ++i)
                        for (size_t k = 0; k < controls[i].size(); ++k) result.controls.push_back({owners[i], int(k), controls[i][k]});
                }
                if (!linked) return;
                vc::objects::EdgeSelection edges;
                edges.kind = "fiber_branch";
                std::vector<vc::objects::ObjectVersion> selected;
                for (const auto& [uuid, reference] : references) selected.push_back(reference);
                const auto graph = reader.graphReadViewAround(selected, edges, &cancelled);
                std::vector<vc::objects::ObjectRecord> records;
                for (const auto& object : graph.selectedObjects.value()) records.push_back(object.record);
                std::set<std::string> linkedUuids;
                const auto sameFamily = sameFamilyTest(records);
                // One mark per linked control point, over every link on it.
                std::map<std::pair<std::string, Point>, LinkMark> marks;
                for (const auto& relationship : graph.selectedRelationships.value()) {
                    const auto& edge = relationship.record;
                    const bool sameHv = sameFamily(edge);
                    for (const auto& [endpoint, anchor] : {std::pair{edge.aUuid, edge.aAnchor}, std::pair{edge.bUuid, edge.bAnchor}}) {
                        // Anchors are in the fiber's stored frame.
                        const auto mapping = mappings.find(endpoint);
                        if (mapping == mappings.end()) continue;
                        linkedUuids.insert(endpoint);
                        if (!anchor.position) continue;
                        marks[{endpoint, mapping->second.apply(*anchor.position)}].add(edge, sameHv);
                    }
                }
                for (const auto& [key, mark] : marks) result.rings.push_back({key.second, mark});
                std::set<std::string> drawnUuids;
                for (const auto& [uuid, fiber] : drawn) drawnUuids.insert(uuid);
                result.linkGroups = linkGroupsOf([&](const auto& uuid) { return graph.componentOf(uuid, &cancelled); },
                                                linkedUuids, drawnUuids);
            });
            return result;
        },
        [this, viewer](View& v, RegionResult* result) {
            v.dirty = true;
            if (result) {
                auto& region = *result;
                v.controls.clear();
                for (const auto& control : region.controls)
                    v.controls.push_back({annotations_->fiberIdForUuid(control.uuid), control.index, control.position});
                v.linkGroups.clear();
                for (const auto& [uuid, group] : region.linkGroups)
                    v.linkGroups[annotations_->fiberIdForUuid(uuid)] = annotations_->fiberIdForUuid(group);
                v.rings = std::move(region.rings);
                v.runs.clear();
                for (auto& run : region.runs) v.runs.push_back({annotations_->fiberIdForUuid(run.objectUuid), std::move(run)});
                v.limited = region.limited;
            }
            refreshViewer(viewer);
        });
    if (started) ptr->dirty = true;
}
// A linked control point: a circle, or a triangle for an adjacent link.
void FiberCollectionController::addLinkMark(OverlayBuilder& builder, const QPointF& center,
                                            const OverlayStyle& style, bool adjacent)
{
    constexpr qreal radius = 6.25;
    if (!adjacent) {
        builder.addPoint(center, radius, style);
        return;
    }
    QPainterPath triangle;
    triangle.moveTo(center.x(), center.y() - radius);
    triangle.lineTo(center.x() + radius * 0.8660254, center.y() + radius * 0.5);
    triangle.lineTo(center.x() - radius * 0.8660254, center.y() + radius * 0.5);
    triangle.closeSubpath();
    builder.addPainterPath(triangle, style);
}
void FiberCollectionController::collectPrimitives(VolumeViewerBase* viewer, OverlayBuilder& builder)
{
    drawnGeneration_[viewer] = {generationRevision_, visibleSceneRect(viewer), slice(viewer)};
    drawGenerationBlocks(viewer, builder);
    if (!enabled_ || !options_.showFibers) return;
    const auto current = slice(viewer);
    if (!current) {
        // The base clears this layer when no planar projection is supported.
        // Returning to the same former plane must rebuild it, not reuse a stamp.
        if (auto found = views_.find(viewer); found != views_.end()) {
            found->second->displayed.reset();
            found->second->dirty = true;
            found->second->hits.clear();
            found->second->controlHits.clear();
        }
        collectChainPrimitives(viewer, builder);
        return;
    }
    request(viewer, *current);
    auto& v = *views_.at(viewer);
    v.dirty = false;
    v.displayed = *current;
    v.displayedRect = visibleSceneRect(viewer);
    v.displayedDpr = viewer->graphicsView()->viewport()->devicePixelRatioF();
    v.displayedOptions = options_;
    v.hits.clear();
    v.controlHits.clear();
    OverlayStyle info;
    info.penColor = QColor(255, 210, 100);
    info.z = 60;
    const auto rect = visibleSceneRect(viewer);
    if (!v.region.error.isEmpty())
        builder.addText(rect.topLeft() + QPointF(8, 20), v.region.error, QFont{}, info);
    if (!v.region.loaded)
        return;
    // Reclip cached geometry to the current slice while replacement data is
    // fetched. Do not replace the whole overlay with a blank/loading frame.
    v.displayed = *current;
    using Runs = std::vector<QPolygonF>;
    Runs horizontal, vertical, other, selected;
    std::array<Runs, 32> rainbowPaths;
    std::map<uint64_t, Runs> linkedPaths;
    const bool useRainbow = options_.rainbow;
    const auto linkGroup = [&](int64_t fiber) -> std::optional<uint64_t> {
        if (!options_.showLinked) return std::nullopt;
        const auto found = v.linkGroups.find(uint64_t(fiber));
        return found == v.linkGroups.end() ? std::nullopt : std::optional(found->second);
    };
    std::unordered_map<int64_t, QColor> colors;
    std::unordered_set<int64_t> visibleIds;
    for (const auto& entry : v.runs) {
        const auto& b = entry.run;
        const auto fiberId = int64_t(entry.fiber);
        // Hash the logical fiber ID, not its storage block or catalog row, so
        // every block of a fiber keeps its color across region/filter changes.
        const auto colorIndex = ((uint64_t(fiberId) * 0x9e3779b97f4a7c15ULL) >> 32) % rainbowPaths.size();
        const auto group = linkGroup(fiberId);
        auto& path = fiberId == selected_ ? selected
                     : group                ? linkedPaths[*group]
                     : useRainbow           ? rainbowPaths[colorIndex]
                     : b.family == "H"      ? horizontal
                     : b.family == "V"      ? vertical
                                            : other;
        colors.emplace(fiberId, fiberId == selected_ ? QColor("#ffff66")
                                  : group                ? groupColor(*group)
                                  : useRainbow           ? QColor::fromHsvF(double(colorIndex) / rainbowPaths.size(), 0.7, 1.0)
                                  : b.family == "H"      ? QColor("#40a5ff")
                                  : b.family == "V"      ? QColor("#ffad43")
                                                         : QColor("#bbbbbb"));
        if (b.points.empty()) continue;
        QPolygonF run;
        auto flush = [&]() {
            if (!run.isEmpty()) { path.push_back(std::move(run)); run = {}; }
        };
        auto previous = current->project(b.points.front());
        for (size_t i = 1; i < b.points.size(); ++i) {
            const auto a = previous, z = current->project(b.points[i]);
            previous = z;
            double lo, hi;
            if (!vc::fibers::clipSegment(a, z, current->local, lo, hi)) {
                flush();
                continue;
            }
            Point p, q;
            for (int j = 0; j < 3; ++j) {
                const double d = b.points[i][j] - b.points[i - 1][j];
                p[j] = b.points[i - 1][j] + lo * d;
                q[j] = b.points[i - 1][j] + hi * d;
            }
            const auto pa = viewer->volumeToScene(cvpoint(p)), pb = viewer->volumeToScene(cvpoint(q));
            // Stroke contiguous segments together. Independent round caps on
            // every tiny segment make Qt's compound-path rasterizer expensive
            // in dense views. Keep every vertex and every actual slice break.
            if (!run.isEmpty() && run.back() != pa) flush();
            if (run.isEmpty()) run.push_back(pa);
            run.push_back(pb);
            v.hits.push_back({pa, pb, fiberId});
            visibleIds.insert(fiberId);
        }
        flush();
    }
    // Rasterize this layer once per actual geometry/view change. CT tile
    // arrivals can then repaint it with one blit instead of stroking thousands
    // of segments again.
    const qreal dpr = viewer->graphicsView()->viewport()->devicePixelRatioF();
    const QSize pixels(qCeil(rect.width() * dpr), qCeil(rect.height() * dpr));
    QImage raster;
    if (pixels.width() > 0 && pixels.height() > 0 &&
        qint64(pixels.width()) * pixels.height() * 4 <= 32 * 1024 * 1024) {
        raster = QImage(pixels, QImage::Format_ARGB32_Premultiplied);
        raster.setDevicePixelRatio(dpr);
        raster.fill(Qt::transparent);
    }
    QPainter painter;
    if (!raster.isNull()) {
        painter.begin(&raster);
        painter.setRenderHints(viewer->graphicsView()->renderHints());
        painter.translate(-rect.topLeft());
        painter.setBrush(Qt::NoBrush);
    }
    auto draw = [&](const Runs& runs, QColor color, qreal width) {
        if (painter.isActive()) {
            painter.setPen(QPen(color, width, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
            for (const auto& run : runs) painter.drawPolyline(run);
            return;
        }
        OverlayStyle style;
        style.penColor = color;
        style.penWidth = width;
        style.z = 45;
        QPainterPath path;
        for (const auto& run : runs) {
            path.moveTo(run.front());
            for (qsizetype i = 1; i < run.size(); ++i) path.lineTo(run[i]);
        }
        builder.addPainterPath(path, style);
    };
    const qreal width = options_.lineWidth;
    if (useRainbow) {
        for (size_t i = 0; i < rainbowPaths.size(); ++i)
            draw(rainbowPaths[i], QColor::fromHsvF(double(i) / rainbowPaths.size(), 0.7, 1.0), width);
    } else {
        draw(horizontal, vc3d::horizontalFiberColor(), width);
        draw(vertical, vc3d::verticalFiberColor(), width);
        draw(other, QColor("#bbbbbb"), width);
    }
    for (const auto& [group, runs] : linkedPaths)
        draw(runs, groupColor(group), width);
    draw(selected, vc3d::selectedFiberColor(), width + 2);
    if (painter.isActive()) {
        painter.end();
        builder.addImage(raster, QPixmap::fromImage(raster), rect.topLeft(), 1, 1, 1, 45);
    }
    // Control points inside the slab, then the linked ones' rings on top.
    for (const auto& control : v.controls) {
        // Only fibers drawn in this view, not ones crossing just the margin.
        if (!visibleIds.contains(int64_t(control.fiber)) ||
            !inside(current->project(control.position), current->local)) continue;
        const auto scene = viewer->volumeToScene(cvpoint(control.position));
        const auto color = colors.find(int64_t(control.fiber));
        OverlayStyle style;
        style.penColor = color == colors.end() ? QColor("#bbbbbb") : color->second;
        style.brushColor = style.penColor;
        style.penWidth = 1.0;
        style.z = 94;
        builder.addPoint(scene, 3.0, style);
        v.controlHits.push_back({scene, control.fiber, control.index});
    }
    if (options_.showLinked) {
        for (const auto& ring : v.rings) {
            if (!inside(current->project(ring.position), current->local)) continue;
            addLinkMark(builder, viewer->volumeToScene(cvpoint(ring.position)), linkMarkStyle(ring.mark, 1.0f), ring.mark.adjacent);
        }
    }
    // Status only when fibers are missing from the view: the display limit
    // was reached, or a store budget cut the region short.
    if (v.limited)
        builder.addText(rect.topLeft() + QPointF(8, 20),
                        tr("Showing the maximum of %1 fibers · the view may contain more")
                            .arg(options_.maxDisplayed),
                        QFont{}, info);
    else if (!v.region.complete)
        builder.addText(rect.topLeft() + QPointF(8, 20), tr("Partial fiber view · zoom in or increase minimum length"), QFont{}, info);
}
void FiberCollectionController::requestChains(VolumeViewerBase* viewer, const std::array<double, 6>& box)
{
    auto& ptr = views_[viewer];
    if (!ptr) {
        ptr = std::make_unique<View>();
        viewer->graphicsView()->viewport()->installEventFilter(this);
    }
    auto& v = *ptr;
    if (v.chainBox == box)
        return;
    // Chains share the viewer's one query in flight with its regions.
    auto& region = v.region;
    if (region.busy) {
        if (region.cancelled) region.cancelled->store(true);
        return;
    }
    region.busy = true;
    v.chainBox = box;
    region.error.clear();
    auto cancel = std::make_shared<std::atomic_bool>(false);
    region.cancelled = cancel;
    const auto rev = revision_;
    background<ChainResult>(
        this,
        [connection=state_->objectStoreSession(),attachment=*displayedStore(),
         volume=vc::objects::VolumeVoxels(state_->annotationVolume().value_or(vc::project::AnnotationVolume{})), box, cancel,
         min=options_.minLengthMm / nativeVoxelMm_, family=familyFilter(), maximum=options_.maxDisplayed,
         linked=options_.showLinked, none=noFamilies()]() {
            ChainResult result;
            if (none || volume.volume.empty()) return result;
            connection->readStore(attachment, [&](const vc::objects::StoreReader& reader, const auto& cancelled) {
                // Fibers drawn from a sampled line carry annotation controls.
                vc::objects::ObjectSelection selection;
                selection.kind = "fiber";
                selection.volume = volume.volume;
                selection.targetScale = volume.scale;
                selection.bbox = box;
                if (min > 0) selection.minLength = min;
                selection.family = family;
                if (maximum > 0) selection.limit = maximum;
                std::vector<std::string> uuids, revisions;
                std::vector<vc::objects::ObjectVersion> selected;
                std::vector<vc::objects::VolumeAffine> mappings;
                const auto transforms = reader.volumeTransforms();
                for (const auto& object : reader.selectObjects(selection, std::vector<std::string>{"fiber", "meta"})) {
                    if (cancel->load() || cancelled.load()) return;
                    // Fibers bound by scale or through a registration, in volume voxels.
                    const auto mapping = transforms.toVolume(Json::parse(object.meta), volume.volume, volume.scale);
                    const auto head = reader.selectedObject(object.uuid, {}, {}, object.reference());
                    if (!mapping || !head || !head->geometryRevision) continue;
                    const auto view=vc::objects::GeometrySnapshot(reader).fiber(object.uuid,*head->geometryRevision);
                    if (!view.linePointCount()) continue;
                    uuids.push_back(object.uuid);
                    revisions.push_back(*head->geometryRevision);
                    selected.push_back(head->reference());
                    mappings.push_back(*mapping);
                }
                if (revisions.empty()) return;
                const auto controls = controlsInVolume(reader, revisions, mappings);
                const auto ids = reader.readGeometryArrays(revisions, "control_point_ids");
                if (ids.dtype != "<i8") throw std::runtime_error("fiber control point IDs must be int64");
                std::map<std::string, std::pair<size_t, std::unordered_map<int64_t, size_t>>> controlIndex;
                for (size_t i = 0; i < uuids.size(); ++i) {
                    ChainResult::Chain chain;
                    chain.uuid = uuids[i];
                    auto& index = controlIndex[uuids[i]];
                    index.first = result.chains.size();
                    for (const auto& position : controls[i]) chain.points.push_back(cvpoint(position));
                    const auto controlIds = vc::objects::scalarsFromBytes<int64_t>(vc::objects::packedItem(ids, i));
                    for (size_t k = 0; k < controlIds.size(); ++k) index.second[controlIds[k]] = k;
                    chain.linkMarks.assign(chain.points.size(), LinkMark{});
                    result.chains.push_back(std::move(chain));
                }
                if (!linked) return;
                vc::objects::EdgeSelection edges;
                edges.kind = "fiber_branch";
                std::set<std::string> linkedUuids;
                const auto graph=reader.graphReadViewAround(selected,edges,&cancelled);
                std::vector<vc::objects::ObjectRecord> records;
                for(const auto& object:graph.selectedObjects.value()) records.push_back(object.record);
                const auto sameFamily = sameFamilyTest(records);
                for (const auto& relationship : graph.selectedRelationships.value()) {
                    const auto& edge=relationship.record;
                    const bool sameHv = sameFamily(edge);
                    for (const auto& [endpoint, anchor] : {std::pair{edge.aUuid, edge.aAnchor}, std::pair{edge.bUuid, edge.bAnchor}}) {
                        const auto chain = controlIndex.find(endpoint);
                        if (chain == controlIndex.end()) continue;
                        linkedUuids.insert(endpoint);
                        auto& marks = result.chains[chain->second.first].linkMarks;
                        for (const auto& reference : anchor.points) {
                            if (reference.array != "control_point_ids" || reference.index.empty()) continue;
                            const auto control = chain->second.second.find(reference.index.front());
                            if (control == chain->second.second.end()) continue;
                            marks[control->second].add(edge, sameHv);
                        }
                    }
                }
                result.linkGroups = linkGroupsOf([&](const auto& uuid) { return graph.componentOf(uuid, &cancelled); },
                                                linkedUuids, std::set<std::string>(uuids.begin(), uuids.end()));
            });
            return result;
        },
        [this, viewer, rev, cancel](Outcome<ChainResult> result) {
            auto found = views_.find(viewer);
            if (found == views_.end() || found->second->region.cancelled != cancel)
                return;
            auto& v = *found->second;
            v.region.busy = false;
            if (rev != revision_ || cancel->load()) {
                v.chainBox.reset();
                refreshViewer(viewer);
                return;
            }
            v.region.error = result.error;
            if (result.error.isEmpty()) {
                v.chains.clear();
                for (auto& chain : result.value.chains)
                    v.chains.push_back({annotations_->fiberIdForUuid(chain.uuid), std::move(chain.points), std::move(chain.linkMarks)});
                v.linkGroups.clear();
                for (const auto& [uuid, group] : result.value.linkGroups)
                    v.linkGroups[annotations_->fiberIdForUuid(uuid)] = annotations_->fiberIdForUuid(group);
                clearPointChainProjectionCache();
            }
            refreshViewer(viewer);
        });
}
void FiberCollectionController::collectChainPrimitives(VolumeViewerBase* viewer, OverlayBuilder& builder)
{
    auto* surface = dynamic_cast<QuadSurface*>(viewer->currentSurface());
    if (!surface)
        return;
    const auto bounds = surface->bbox();
    const double d = options_.sliceDistance;
    requestChains(viewer, {bounds.low[0] - d, bounds.low[1] - d, bounds.low[2] - d,
                           bounds.high[0] + d, bounds.high[1] + d, bounds.high[2] + d});
    auto& v = *views_.at(viewer);
    v.controlHits.clear();
    v.displayedOptions = options_;
    v.dirty = false;
    struct Ring {
        QPointF position;
        LinkMark mark;
        float opacity;
    };
    std::vector<Ring> rings;
    for (const auto& chain : v.chains) {
        const auto group = options_.showLinked ? v.linkGroups.find(chain.fiber) : v.linkGroups.end();
        const QColor color = groupColor(group != v.linkGroups.end() ? group->second : chain.fiber);
        PointChainStyle style;
        style.color = color;
        style.pointBorderColor = color;
        style.lineOpacity = 0.75f;
        style.distanceTolerance = float(options_.sliceDistance);
        FilteredPoints filtered;
        std::vector<float> opacities;
        renderPointChain(viewer, builder, chain.points, style, std::nullopt, &filtered, &opacities);
        for (size_t i = 0; i < filtered.scenePoints.size() && i < filtered.sourceIndices.size(); ++i) {
            const float opacity = i < opacities.size() ? opacities[i] : 1.0f;
            // Boundary projections are line vertices only, without a dot.
            if (opacity <= 0.0f) continue;
            const size_t source = filtered.sourceIndices[i];
            v.controlHits.push_back({filtered.scenePoints[i], chain.fiber, int(source)});
            if (options_.showLinked && source < chain.linkMarks.size() && chain.linkMarks[source].linked)
                rings.push_back({filtered.scenePoints[i], chain.linkMarks[source], opacity});
        }
    }
    // Rings paint after every chain.
    for (const auto& ring : rings)
        addLinkMark(builder, ring.position, linkMarkStyle(ring.mark, ring.opacity), ring.mark.adjacent);
}
std::optional<FiberCollectionController::ControlPointHit> FiberCollectionController::hitTestControlPoint(
    VolumeViewerBase* viewer, const QPointF& scenePoint, qreal maxDistancePx) const
{
    const auto found = views_.find(viewer);
    if (previewAttachment_ || !isOverlayEnabledFor(viewer) || found == views_.end()) return std::nullopt;
    std::optional<ControlPointHit> best;
    qreal bestDistanceSq = maxDistancePx * maxDistancePx;
    for (const auto& hit : found->second->controlHits) {
        const QPointF delta = hit.position - scenePoint;
        const qreal distanceSq = delta.x() * delta.x() + delta.y() * delta.y();
        if (distanceSq < bestDistanceSq) {
            bestDistanceSq = distanceSq;
            best = ControlPointHit{hit.fiber, hit.index};
        }
    }
    return best;
}
bool FiberCollectionController::eventFilter(QObject* obj, QEvent* event)
{
    // Only observe the mouse here, so native tools receive every press, drag
    // and release. Picking waits for handleVolumeClick().
    if (event->type() != QEvent::MouseButtonPress && event->type() != QEvent::MouseButtonRelease)
        return false;
    const auto* mouse = static_cast<QMouseEvent*>(event);
    if (mouse->button() != Qt::LeftButton)
        return false;
    if (event->type() == QEvent::MouseButtonPress) {
        press_ = Click{obj, mouse->position()};
        click_.reset();
    } else {
        const bool clicked = press_ && press_->viewport == obj &&
                             (mouse->position() - press_->position).manhattanLength() <= QGuiApplication::styleHints()->startDragDistance();
        click_ = clicked ? std::optional<Click>(Click{obj, mouse->position()}) : std::nullopt;
        press_.reset();
    }
    return false;
}
bool FiberCollectionController::handleVolumeClick(Qt::MouseButton button, Qt::KeyboardModifiers modifiers)
{
    const auto clicked = std::exchange(click_, std::nullopt);
    if (button != Qt::LeftButton || modifiers != Qt::NoModifier || !clicked || !clicked->viewport || !enabled_ ||
        !options_.showFibers)
        return false;
    for (auto& [viewer, v] : views_) {
        if (viewer->graphicsView()->viewport() != clicked->viewport)
            continue;
        const auto* chunked = qobject_cast<CChunkedVolumeViewer*>(viewer->asQObject());
        if (chunked && chunked->lineAnnotationPlacementPreviewEnabled())
            return false;
        const auto current = slice(viewer);
        if (!current || !v->displayed || *current != *v->displayed)
            return false;
        const auto* view = viewer->graphicsView();
        const auto click = clicked->position;
        double best = 8 * 8;
        int64_t id = 0;
        for (const auto& hit : v->hits) {
            const QPointF a = view->mapFromScene(hit.a), b = view->mapFromScene(hit.b), d = b - a;
            const double len = dot({d.x(), d.y(), 0}, {d.x(), d.y(), 0});
            const double t = len ? std::clamp(((click.x() - a.x()) * d.x() + (click.y() - a.y()) * d.y()) / len, 0.0, 1.0) : 0;
            const auto delta = click - (a + t * d);
            const double dist = delta.x() * delta.x() + delta.y() * delta.y();
            if (dist < best) {
                best = dist;
                id = hit.fiber;
            }
        }
        if (!id)
            return false;
        selectFiber(id, false);
        emit panelRequested();
        return true;
    }
    return false;
}
void FiberCollectionController::showInLineAnnotation(int64_t id)
{
    if (previewAttachment_) return;
    if (!annotations_ || !enabled_)
        return;
    pendingAnnotation_ = id;
    ++annotationRevision_;
    for (const auto& connection : annotationRenderConnections_)
        disconnect(connection);
    annotationRenderConnections_.clear();
    emit annotationStatusChanged(tr("Loading fiber #%1…").arg(id));
    // Paint the requested ID before the native importer/view construction runs.
    QTimer::singleShot(0, this, &FiberCollectionController::startPendingAnnotation);
}
void FiberCollectionController::startPendingAnnotation()
{
    if(annotationBusy_ || !pendingAnnotation_ || !enabled_) return;
    const auto id=std::exchange(pendingAnnotation_,0);
    annotationBusy_=true;
    const auto finish=qScopeGuard([this] { finishAnnotationRequest(); });
    QString error;
    auto* dialog=annotations_->openCollectionFiber(uint64_t(id),&error);
    if(dialog) watchAnnotationRender(dialog,id,annotationRevision_);
    else emit annotationStatusChanged(error);
}
void FiberCollectionController::finishAnnotationRequest()
{
    annotationBusy_ = false;
    if (pendingAnnotation_)
        QTimer::singleShot(0, this, &FiberCollectionController::startPendingAnnotation);
}
void FiberCollectionController::watchAnnotationRender(LineAnnotationDialog* dialog, int64_t id, uint64_t token)
{
    emit annotationStatusChanged(tr("Loading CT for fiber #%1…").arg(id));
    auto waiting = std::make_shared<std::unordered_set<CChunkedVolumeViewer*>>();
    for (const auto& pane : dialog->panes()) {
        const QString name = QString::fromStdString(pane.surfaceName);
        if (pane.viewer && (name.endsWith("_line_surface") || name.endsWith("_line_side_slice")))
            waiting->insert(pane.viewer.data());
    }
    const auto ready = [this, token, id, waiting](CChunkedVolumeViewer* viewer) {
        if (token != annotationRevision_ || !enabled_)
            return;
        if (!viewer->hasDisplayedRenderFrame() ||
            viewer->displayedSurfaceGeometryEpoch() != viewer->surfaceGeometryEpoch())
            return;
        waiting->erase(viewer);
        if (waiting->empty()) {
            emit annotationStatusChanged(tr("Fiber #%1 displayed.").arg(id));
            for (const auto& connection : annotationRenderConnections_)
                disconnect(connection);
            annotationRenderConnections_.clear();
        }
    };
    const auto strips = *waiting;
    for (auto* viewer : strips) {
        annotationRenderConnections_.push_back(connect(viewer, &CChunkedVolumeViewer::renderFrameCompleted,
            this, [ready, viewer](std::uint64_t, double) { ready(viewer); }));
    }
    for (auto* viewer : strips)
        ready(viewer);
    annotationRenderConnections_.push_back(connect(dialog, &QObject::destroyed, this, [this, token]() {
        if (token == annotationRevision_)
            emit annotationStatusChanged({});
    }));
}
void FiberCollectionController::detachViewer(VolumeViewerBase* viewer)
{
    drawnGeneration_.erase(viewer);
    if (auto it = views_.find(viewer); it != views_.end()) {
        if (it->second->region.cancelled)
            it->second->region.cancelled->store(true);
        views_.erase(it);
    }
    ViewerOverlayControllerBase::detachViewer(viewer);
}

void FiberCollectionController::showGeneratorStatus(const QString& text)
{
    generatorDialog_->show();
    generatorStatus_->setText(text);
    generatorStatus_->setVisible(!text.isEmpty());
}
void FiberCollectionController::createCollection()
{
    if (generator_) { generatorDialog_->show(); return; }
    const auto volume = state_->currentVolume();
    if (!volume || !state_->vpkg()) {
        showGeneratorStatus(tr("Open the CT volume first."));
        return;
    }
    // The generator works in the volume's own voxels; its fibers are stored in
    // them and read into the reference frame through the registrations.
    const std::optional<vc::project::AnnotationVolume> target =
        vc::project::annotationVolume(state_->vpkg().get(), *volume);
    if (target->volume.empty()) {
        showGeneratorStatus(tr("The current volume has no coordinate binding."));
        return;
    }
    // Remote volumes may be rebased on a coarser array of their OME-Zarr group.
    const auto location = volume->isRemote() ? QString::fromStdString(volume->remoteUrl()) : vc3d::pathToQString(volume->path());
    if (location.isEmpty()) {
        showGeneratorStatus(tr("The current volume has no location the generator can read."));
        return;
    }
    generatorVolume_ = volume;
    const auto shape = volume->shapeXyz();
    std::array<int, 3> center{shape[0] / 2, shape[1] / 2, shape[2] / 2};
    if (const auto* focus = state_->poi("focus")) {
        // The focus is in reference voxels.
        const auto own = state_->volumePlacement(*volume).fromReference.apply(
            {double(focus->p[0]), double(focus->p[1]), double(focus->p[2])});
        for (int i = 0; i < 3; ++i)
            center[i] = int(std::lround(own[std::size_t(i)]));
    }
    FiberCollectionGeneratorDialog dialog(
        {shape[0], shape[1], shape[2]}, center, volume->voxelSize(), window_);
    connect(&dialog, &FiberCollectionGeneratorDialog::zoneChanged, this, [this, &dialog]() { showGenerationBlocks(dialog.blocks()); });
    showGenerationBlocks(dialog.blocks());
    if (dialog.exec() != QDialog::Accepted) {
        showGenerationBlocks({});
        return;
    }
    auto request = dialog.request();
    request.volume = location;
    request.level = volume->isRemote() ? volume->baseScaleLevel() : 0;
    request.volumeUuid = QString::fromStdString(target->volume);
    request.nativeScale = 1.0 / target->scale;
    request.voxelSizeUm = target->voxelSizeUm.value_or(volume->voxelSize() * target->scale);
    request.sourcePath = location;
    generatorPreview_ = std::make_unique<QTemporaryDir>();
    if (generatorPreview_->isValid())
        request.previewDirectory = generatorPreview_->path();
    const auto vesuviusSource = vc3d::fibergen::vesuviusSourceDirectory(QCoreApplication::applicationDirPath());
    auto python = dialog.pythonExecutable();
    if (python.isEmpty())
        python = vc3d::fibergen::checkoutPython(vesuviusSource);
    if (python.isEmpty())
        python = vc3d::pythonExecutableForServices();
    const auto arguments = vc3d::fibergen::arguments(request);

    generatorOutput_.clear();
    generatorError_.clear();
    generatorLog_.clear();
    generatorSpace_ = request.volumeUuid;
    generatorPython_ = python;
    auto* process = new QProcess(this);
    generator_ = process;
    process->setProcessEnvironment(vc3d::fibergen::environment(QProcessEnvironment::systemEnvironment(), vesuviusSource));
    connect(process, &QProcess::readyReadStandardOutput, this, &FiberCollectionController::readGeneratorOutput);
    connect(process, &QProcess::readyReadStandardError, this, [this, process]() {
        const auto text = QString::fromUtf8(process->readAllStandardError());
        std::cerr << "[afv-generator] " << text.toStdString();
        generatorLog_ += text.split('\n', Qt::SkipEmptyParts);
        while (generatorLog_.size() > 20)
            generatorLog_.removeFirst();
    });
    connect(process, &QProcess::finished, this, [this](int exitCode, QProcess::ExitStatus status) {
        finishGenerator(exitCode, status == QProcess::CrashExit);
    });
    connect(process, &QProcess::errorOccurred, this, [this, python](QProcess::ProcessError error) {
        if (error == QProcess::FailedToStart) {
            generatorError_ = tr("Could not start %1. Choose the Python of your vesuvius environment.").arg(python);
            finishGenerator(-1, true);
        }
    });
    std::cout << "Starting Automated Fiber Volume generator: " << python.toStdString();
    for (const auto& argument : arguments)
        std::cout << " " << argument.toStdString();
    std::cout << std::endl;

    generatorCancel_->setEnabled(true);
    generatorProgress_->setValue(0);
    generatorProgress_->show();
    generatorCancel_->show();
    showGeneratorStatus(tr("Starting Python…"));
    process->start(python, arguments);
}
void FiberCollectionController::readGeneratorOutput()
{
    while (generator_ && generator_->canReadLine()) {
        const auto line = generator_->readLine();
        const auto event = vc3d::fibergen::parseEvent(line);
        if (!event) {
            std::cout << "[afv-generator] " << line.toStdString();
            continue;
        }
        using Kind = vc3d::fibergen::Event::Kind;
        switch (event->kind) {
        case Kind::Progress:
            generatorProgress_->setValue(int(std::lround(event->fraction * 1000)));
            showGeneratorStatus(event->message);
            break;
        case Kind::Plan:
            showGenerationBlocks(event->blocks);
            break;
        case Kind::Block:
            if (size_t(event->index) < generationStates_.size()) {
                generationStates_[size_t(event->index)] = event->state;
                ++generationRevision_;
                refreshAll();
            }
            break;
        case Kind::Preview:
            openPreview(event->path);
            break;
        case Kind::Warning:
            generatorLog_ << event->message;
            break;
        case Kind::Done:
            generatorOutput_ = event->output;
            break;
        case Kind::Error:
            generatorError_ = event->message;
            break;
        }
    }
}
void FiberCollectionController::finishGenerator(int exitCode, bool crashed)
{
    if (!generator_)
        return;
    readGeneratorOutput();
    generator_->disconnect(this);
    generator_->deleteLater();
    generator_ = nullptr;

    generatorProgress_->hide();
    generatorCancel_->hide();
    showGenerationBlocks({});
    closePreview();
    const auto preview = std::move(generatorPreview_);
    projectChanged();
    if (crashed || exitCode != 0 || generatorOutput_.isEmpty()) {
        auto message = generatorError_;
        if (message.isEmpty())
            message = generatorLog_.isEmpty() ? tr("The generator stopped (exit code %1).").arg(exitCode) : generatorLog_.last();
        const auto missing = QRegularExpression("No module named '([^']+)'").match(message);
        if (missing.hasMatch())
            message = tr("%1 has no module %2. In Generate automated fibers…, choose the Python of an environment where vesuvius[models] is installed.")
                          .arg(generatorPython_, missing.captured(1));
        showGeneratorStatus(tr("No volume created: %1").arg(message));
        return;
    }
    const auto generatedOn = generatorVolume_.lock();
    const auto target = generatedOn && state_->vpkg()
        ? std::optional(vc::project::annotationVolume(state_->vpkg().get(), *generatedOn)) : std::nullopt;
    if (!target || QString::fromStdString(target->volume) != generatorSpace_) {
        showGeneratorStatus(tr("Created %1. Attach it with the %2 volume.").arg(generatorOutput_, generatorSpace_));
        return;
    }
    try {
        const auto attachment = state_->attachStore(generatorOutput_.toStdString(), CState::storeAuthor());
        state_->setStoreFor("fiber", attachment);
        showGeneratorStatus(tr("Created %1").arg(generatorOutput_));
        emit panelRequested();
    } catch (const std::exception& error) {
        showGeneratorStatus(tr("Created %1, but could not attach it: %2").arg(generatorOutput_, QString::fromUtf8(error.what())));
    }
}
std::optional<vc::objects::AttachmentIdentity> FiberCollectionController::displayedStore() const
{
    return previewAttachment_ ? previewAttachment_ : state_->storeFor("fiber");
}
void FiberCollectionController::closePreview()
{
    if (!previewAttachment_) return;
    const auto attachment = *previewAttachment_;
    previewAttachment_.reset();
    clear();
    state_->releasePreparedStore(attachment);
}
void FiberCollectionController::openPreview(const QString& path)
{
    const auto generatedOn = generatorVolume_.lock();
    const auto target = generatedOn && state_->vpkg()
        ? std::optional(vc::project::annotationVolume(state_->vpkg().get(), *generatedOn)) : std::nullopt;
    if (state_->currentVolume() != generatedOn || !generatorPreview_ || !path.startsWith(generatorPreview_->path() + '/') ||
        !target || QString::fromStdString(target->volume) != generatorSpace_) return;
    try {
        closePreview();
        previewAttachment_ = state_->prepareStore(path.toStdString(), CState::storeAuthor(), true);
        projectChanged();
    } catch (const std::exception& error) {
        generatorLog_ << QString::fromUtf8(error.what());
    }
}

void FiberCollectionController::showGenerationBlocks(std::vector<vc3d::fibergen::Block> blocks)
{
    generationBlocks_ = std::move(blocks);
    generationStates_.assign(generationBlocks_.size(), QStringLiteral("pending"));
    ++generationRevision_;
    refreshAll();
}
void FiberCollectionController::drawGenerationBlocks(VolumeViewerBase* viewer, OverlayBuilder& builder)
{
    auto* plane = dynamic_cast<PlaneSurface*>(viewer->currentSurface());
    if (!plane || generationBlocks_.empty() || state_->currentVolume() != generatorVolume_.lock())
        return;
    const cv::Vec3f origin = plane->origin();
    const cv::Vec3f normal = cv::normalize(plane->normal({0, 0, 0}));
    const QFont font;
    const QFontMetricsF metrics(font);
    for (size_t i = 0; i < generationBlocks_.size(); ++i) {
        const auto section = planeSection(generationBlocks_[i], origin, normal);
        if (section.empty())
            continue;
        QPolygonF polygon;
        for (const auto& point : section)
            polygon << viewer->volumeToScene(point);
        const auto& state = generationStates_[i];
        const bool active = state != "pending" && state != "stitched" && state != "done";
        const QColor color = blockColor(state);
        OverlayStyle style;
        style.penColor = color;
        style.penWidth = active ? 3.0 : 1.5;
        style.brushColor = QColor(color.red(), color.green(), color.blue(), active ? 70 : 35);
        style.z = 40;
        QPainterPath path;
        path.addPolygon(polygon);
        path.closeSubpath();
        builder.addPainterPath(path, style);
        const auto label = tr("Block %1 · %2").arg(i + 1).arg(blockStateLabel(state));
        const auto box = polygon.boundingRect();
        if (box.width() > metrics.horizontalAdvance(label) + 16 && box.height() > metrics.height() * 2) {
            OverlayStyle text;
            text.penColor = color;
            text.z = 41;
            builder.addText(box.center() - QPointF(metrics.horizontalAdvance(label) / 2, metrics.height() / 2), label, font, text, true);
        }
    }
}
