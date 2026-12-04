#include "CState.hpp"

#include "vc/lasagna/ProjectVolumes.hpp"
#include <vc_object_store/Uuid.hpp>
#include "PointCollectionSync.hpp"
#include "SessionDrafts.hpp"

#include "OpenDataResourceSelection.hpp"
#include "VCSettings.hpp"
#include "OpenedVolumes.hpp"
#include "vc/core/util/Logging.hpp"
#include "vc/core/util/VolumeCaches.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <exception>
#include <thread>
#include <optional>
#include <QSettings>
#include <QTimer>
#include <QCoreApplication>
#include <QProcess>
#include <QStandardPaths>
#include <QEventLoop>
#include <QThread>
#include <future>
#include <vc_reader/sftp.hpp>

#include "vc/core/types/VolumePkg.hpp"
#include <vc_object_store/geometry/Geometry.hpp>
#include <vc_object_store/objects/CatalogStore.hpp>
#include <vc_object_store/Uuid.hpp>
#include "vc/core/types/Volume.hpp"
#include "vc/core/util/QuadSurface.hpp"
#include "vc/core/util/Surface.hpp"
#include "vc/ui/VCCollection.hpp"
#include "vc/core/util/PlaneSurface.hpp"

namespace {

vc::objects::AttachmentIdentity connectHostedStore(
    const std::shared_ptr<vc::objects::ObjectStoreSession>& session,
    const std::string& endpoint, const vc::objects::HostedSessionOptions& options)
{
    const auto* app = QCoreApplication::instance();
    if (!vcr::sftp::isSftpUrl(endpoint) || !app || QThread::currentThread() != app->thread())
        return session->attachHosted(endpoint, options);
    // SSH asks the GUI for host trust/passwords. Keep its queued prompts alive
    // while preventing another user-initiated project switch during attachment.
    auto connection = std::async(std::launch::async, [session, endpoint, options] {
        return session->attachHosted(endpoint, options);
    });
    QEventLoop loop;
    QTimer timer;
    QObject::connect(&timer, &QTimer::timeout, &loop, [&] {
        if (connection.wait_for(std::chrono::seconds(0)) == std::future_status::ready) loop.quit();
    });
    timer.start(20);
    loop.exec(QEventLoop::ExcludeUserInputEvents);
    return connection.get();
}

// Every registration a store resolves through besides its own records: the
// cached catalog's, and the project's Lasagna base-shape relations. A Lasagna
// group is nobody's registered volume - its frame is its manifest's base
// shape scaled down - so without these a fiber cannot be read in one. The
// graph is built here and nowhere else: every store opened with these options
// resolves the same edges, whichever reader asks.
// What the Lasagna relations of catalogTransformSnapshot depend on: the
// project's volumes, the frame each is in and its tags.
std::string registrationVolumesKey(const VolumePkg* pkg)
{
    std::string key;
    if (!pkg) return key;
    for (const auto& volume : vc::project::projectVolumes(*pkg)) {
        const auto own = vc::project::annotationVolume(pkg, *volume);
        const auto shape = volume->shape();
        key += volume->id() + '|' + own.volume + '|' + std::to_string(own.scale) + '|' + std::to_string(shape[0]) +
               'x' + std::to_string(shape[1]) + 'x' + std::to_string(shape[2]);
        for (const auto& tag : pkg->volumeTags(volume->id())) key += '|' + tag;
        key += '\n';
    }
    return key;
}

std::shared_ptr<const vcr::catalog::RegistrationGraph> catalogTransformSnapshot(const VolumePkg* pkg)
{
    auto graph=std::make_shared<vcr::catalog::RegistrationGraph>();
    bool any=false;
    if(const auto catalog=vcr::catalog::cachedManifest(vcr::catalog::catalogCacheFile(std::string(vcr::catalog::kDefaultManifestUrl)))) {
        graph->addCatalog(*catalog);
        any=true;
    }
    if(pkg) {
        for(auto& registration:vc::lasagna::lasagnaProjectRegistrations(*pkg)) {
            try {
                graph->add(std::move(registration));
                any=true;
            } catch(const std::exception&) {
                // A duplicate or degenerate edge: what is already there says it.
            }
        }
    }
    if(!any)return {};
    return graph;
}

// Viewers re-query regions as the view moves: keep verified geometry per read
// connection well beyond the store's default (16 MB) so warm queries skip
// reloading and re-hashing chunks.
vc::objects::OpenOptions viewerOpenOptions()
{
    vc::objects::OpenOptions options;
    options.geometryCacheBytes = size_t(256) << 20;
    options.surfaceTiles = CState::surfaceGeometryCache();
    // The store's own readers, plus one for every worker of a fiber read:
    // those hold a reader each while the read that started them holds its
    // own, and must never wait on the readers the rest of the viewer uses.
    options.readerPoolSize += int(CState::kStoreReadWorkers);
    return options;
}

size_t surfaceGeometryCacheBytes()
{
    QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
    const auto gb = settings.value(vc3d::settings::viewer_cache::SURFACE_GEOMETRY_CACHE_GB,
                                   vc3d::settings::viewer_cache::SURFACE_GEOMETRY_CACHE_GB_DEFAULT).toLongLong();
    return size_t(std::max<qlonglong>(0, gb)) << 30;
}

// The box spanned by `box`'s corners scaled by `scale` (positive).
Rect3D scaledBox(const Rect3D& box, double scale)
{
    Rect3D result;
    for (int axis = 0; axis < 3; ++axis) {
        result.low[axis] = std::min(box.low[axis], box.high[axis]) * float(scale);
        result.high[axis] = std::max(box.low[axis], box.high[axis]) * float(scale);
    }
    return result;
}

struct SurfaceFocusPoint {
    cv::Vec3f world{0, 0, 0};
    cv::Vec3f ptr{0, 0, 0};
    int row = -1;
    int col = -1;
};

std::optional<SurfaceFocusPoint> focusPointAtGrid(QuadSurface& surface, int row, int col)
{
    const cv::Mat_<cv::Vec3f>* points = surface.rawPointsPtr();
    if (!points || row < 0 || col < 0 || row >= points->rows || col >= points->cols) {
        return std::nullopt;
    }
    if (row <= 0 || col <= 0 || row >= points->rows - 1 || col >= points->cols - 1) {
        return std::nullopt;
    }
    if (!surface.isQuadValid(row, col)) {
        return std::nullopt;
    }
    cv::Vec3f normal;
    surface.pointAt(float(col), float(row), nullptr, normal.val);
    if (!std::isfinite(normal[0]) || !std::isfinite(normal[1]) || !std::isfinite(normal[2])) {
        return std::nullopt;
    }

    const cv::Vec3f point = (*points)(row, col);
    if (!vc::geometry::validSurfacePoint(point)) {
        return std::nullopt;
    }

    const cv::Vec3f center = surface.center();
    const cv::Vec2f scale = surface.scale();
    return SurfaceFocusPoint{
        point,
        cv::Vec3f(static_cast<float>(col) - center[0] * scale[0],
                  static_cast<float>(row) - center[1] * scale[1],
                  0.0f),
        row,
        col,
    };
}

std::optional<SurfaceFocusPoint> findSegmentFocusPoint(QuadSurface& surface)
{
    const cv::Mat_<cv::Vec3f>* points = surface.rawPointsPtr();
    if (!points || points->empty()) {
        return std::nullopt;
    }

    const cv::Vec2f centerGrid = surface.ptrToGrid({0, 0, 0});
    const int centerRow = std::clamp(static_cast<int>(std::lround(centerGrid[1])), 0, points->rows - 1);
    const int centerCol = std::clamp(static_cast<int>(std::lround(centerGrid[0])), 0, points->cols - 1);

    if (auto focus = focusPointAtGrid(surface, centerRow, centerCol)) {
        return focus;
    }

    const int maxHorizontalRadius = std::max(centerCol, points->cols - 1 - centerCol);
    for (int radius = 1; radius <= maxHorizontalRadius; ++radius) {
        if (auto focus = focusPointAtGrid(surface, centerRow, centerCol - radius)) {
            return focus;
        }
        if (auto focus = focusPointAtGrid(surface, centerRow, centerCol + radius)) {
            return focus;
        }
    }

    const int maxRadius = std::max(std::max(centerRow, centerCol),
                                   std::max(points->rows - 1 - centerRow, points->cols - 1 - centerCol));
    for (int radius = 1; radius <= maxRadius; ++radius) {
        const int rowMin = std::max(0, centerRow - radius);
        const int rowMax = std::min(points->rows - 1, centerRow + radius);
        const int colMin = std::max(0, centerCol - radius);
        const int colMax = std::min(points->cols - 1, centerCol + radius);

        for (int col = colMin; col <= colMax; ++col) {
            if (auto focus = focusPointAtGrid(surface, rowMin, col)) {
                return focus;
            }
            if (rowMax != rowMin) {
                if (auto focus = focusPointAtGrid(surface, rowMax, col)) {
                    return focus;
                }
            }
        }

        for (int row = rowMin + 1; row < rowMax; ++row) {
            if (auto focus = focusPointAtGrid(surface, row, colMin)) {
                return focus;
            }
            if (colMax != colMin) {
                if (auto focus = focusPointAtGrid(surface, row, colMax)) {
                    return focus;
                }
            }
        }
    }

    return std::nullopt;
}

std::string segmentationSurfaceIdForFocus(CState* state, QuadSurface& surface)
{
    if (!state) {
        return surface.id;
    }
    if (auto active = state->activeSurface().lock(); active.get() == &surface) {
        return state->activeSurfaceId();
    }
    if (!surface.id.empty()) {
        return surface.id;
    }
    return "segmentation";
}

bool resetViewOnSurfaceChangeEnabled()
{
    QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
    return settings.value(vc3d::settings::viewer::RESET_VIEW_ON_SURFACE_CHANGE,
                          vc3d::settings::viewer::RESET_VIEW_ON_SURFACE_CHANGE_DEFAULT).toBool();
}

std::unique_ptr<POI> createSegmentationFocusPoi(CState* state, QuadSurface& surface)
{
    if (!state) {
        return nullptr;
    }

    const auto focusPoint = findSegmentFocusPoint(surface);
    if (!focusPoint) {
        return nullptr;
    }

    auto vol = state->currentVolume();
    if (!vol) {
        return nullptr;
    }

    const cv::Vec3f clamped = state->clampedToVolume(*vol, focusPoint->world);

    auto poi = std::make_unique<POI>();
    poi->p = clamped;
    poi->n = cv::Vec3f(0, 0, 0);
    poi->surfaceId = segmentationSurfaceIdForFocus(state, surface);
    poi->surfacePtr = focusPoint->ptr;
    poi->suppressViewerRecenter = false;

    return poi;
}

} // namespace

CState::CState(QObject* parent, CState* objectStoreOwner, std::size_t cacheBytes)
    : QObject(parent)
{
    _objectStoreOwner = objectStoreOwner;
    _objectStoreSession = objectStoreOwner ? objectStoreOwner->objectStoreSession()
                                          : std::make_shared<vc::objects::ObjectStoreSession>();
    if (objectStoreOwner) {
        _openedVolumes = objectStoreOwner->_openedVolumes;
    } else {
        using namespace vc3d::settings;
        const QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
        const auto gib = settings.value(perf::RAM_CACHE_SIZE_GB, perf::RAM_CACHE_SIZE_GB_DEFAULT).toULongLong();
        const auto gpuGib = settings.value(perf::RENDER_CUDA, perf::RENDER_CUDA_DEFAULT).toBool()
            ? settings.value(perf::RENDER_GPU_CACHE_GB, perf::RENDER_GPU_CACHE_GB_DEFAULT).toULongLong()
            : 0;
        // The RAM cache setting is the budget of the process memory cache that
        // every volume and Lasagna dataset opened from here on shares.
        try {
            vc::ProcessCacheSettings caches;
            caches.memoryBytes = cacheBytes ? cacheBytes : std::size_t(gib) << 30;
            vc::VolumeCaches::configureProcess(caches);
        } catch (const std::logic_error& error) {
            Logger()->warn("The memory cache keeps the budget it was created with: {}", error.what());
        }
        _openedVolumes = std::make_shared<OpenedVolumes>(std::size_t(gpuGib) << 30);
    }
    // Open Data surfaces are fetched from the catalog on the first read reaching them.
    if (!objectStoreOwner)
        _objectStoreSession->setGeometryFetcher(vc::objects::kCatalogMetaKey, vc::objects::fetchCatalogSurface);
    qRegisterMetaType<vc::objects::StoreSessionEvent>();
    if(objectStoreOwner) {
        connect(objectStoreOwner, &CState::objectStoreChanged, this, &CState::objectStoreChanged);
        connect(objectStoreOwner, &CState::objectStoreObservationFailed, this, &CState::objectStoreObservationFailed);
        connect(objectStoreOwner, &CState::storeRoutesChanged, this, &CState::storeRoutesChanged);
    } else {
        auto* journalTimer = new QTimer(this);
        journalTimer->setInterval(250);
        connect(journalTimer, &QTimer::timeout, this, &CState::pollObjectStoreChanges);
        journalTimer->start();
    }
    _pointCollection = new VCCollection(this);
    if (!objectStoreOwner) _pointCollectionSync = new vc3d::PointCollectionSync(this);
    if (!objectStoreOwner) {
        _sessionDrafts = new SessionDrafts(_objectStoreSession, this);
        // A store attached again may answer saves left pending.
        connect(this, &CState::objectStoreChanged, this, [this](const vc::objects::StoreSessionEvent& event) {
            if (event.kind == vc::objects::StoreSessionEvent::Kind::Attached) _sessionDrafts->resolvePending();
        });
    }

    setSurface("xy plane",
        std::make_shared<PlaneSurface>(cv::Vec3f{2000,2000,2000}, cv::Vec3f{0,0,1}));
    setSurface("xz plane",
        std::make_shared<PlaneSurface>(cv::Vec3f{2000,2000,2000}, cv::Vec3f{0,1,0}));
    setSurface("yz plane",
        std::make_shared<PlaneSurface>(cv::Vec3f{2000,2000,2000}, cv::Vec3f{1,0,0}));
    // The volumes are placed through the store's registrations.
    connect(this, &CState::objectStoreChanged, this, [this](const vc::objects::StoreSessionEvent& event) {
        if (event.touches({"volume_transform", "volume_transform_choice"})) updateReferenceFrame();
    });
    connect(this, &CState::storeRoutesChanged, this, &CState::updateReferenceFrame);
    connect(this, &CState::objectStoreChanged, this, [this](const vc::objects::StoreSessionEvent& event) {
        // The umbilicus is read through the store's volume mapping, so a
        // registration change moves it too.
        if (!event.touches({"umbilicus", "volume_transform", "volume_transform_choice"})) return;
        emit umbilicusChanged();
    });
}

CState::~CState()
{
    if (_objectStoreOwner) return;
    for (const auto& attachment : _attachedStores) {
        try { _objectStoreSession->detach(attachment); } catch (...) {}
    }
}

namespace {
QString configuredAuthor()
{
    const QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
    return settings.value(vc3d::settings::viewer::USERNAME).toString().trimmed();
}
bool namesAuthor(const QString& author) { return !author.isEmpty() && author != QStringLiteral("anon"); }
}

QString CState::storeAuthor()
{
    auto author = configuredAuthor();
    if (!namesAuthor(author))
        author = qEnvironmentVariable("USER", qEnvironmentVariable("USERNAME", "vc3d"));
    return author;
}

vc::objects::HostedSessionOptions CState::hostedOptions(const QString& author)
{
    vc::objects::HostedSessionOptions options;
    options.author = author.toStdString();
    options.cacheDirectory = vc::settings::remoteCachePath();
    options.diskCacheBytes = vc::settings::remoteCacheMaxBytes();
    options.minFreeBytes = vc::settings::remoteCacheMinFreeBytes();
    // Tests that interleave other clients' writes hold the background poll.
    if (const auto poll = qEnvironmentVariableIntValue("VC3D_HOSTED_POLL_MS"); poll > 0)
        options.pollInterval = std::chrono::milliseconds(poll);
    return options;
}

vc::objects::AttachmentIdentity CState::attachHostedStore(const std::string& endpoint, const QString& author)
{
    if (_objectStoreOwner) return _objectStoreOwner->attachHostedStore(endpoint, author);
    if (!_vpkg) throw std::runtime_error("Open a project first");
    const auto attachment = connectHostedStore(_objectStoreSession, endpoint, hostedOptions(author));
    const auto id = vc::objects::util::newUuid();
    auto data = _vpkg->document().data();
    data["stores"].push_back({{"id", id}, {"location", endpoint}, {"hosted", true}, {"read_only", false}});
    try { _vpkg->document().replace(std::move(data)); }
    catch (...) { _objectStoreSession->detach(attachment); throw; }
    _attachedStores.push_back(attachment);
    _storeReferences.emplace(id, attachment);
    pollObjectStoreChanges();
    emit storeRoutesChanged();
    return attachment;
}

bool CState::storeAuthorConfigured() { return namesAuthor(configuredAuthor()); }

vc::objects::OpenOptions CState::storeOpenOptions(
    const QString& author, bool readOnly, const std::shared_ptr<const vcr::catalog::RegistrationGraph>& registrations)
{
    auto options = viewerOpenOptions();
    options.catalogTransforms = registrations ? registrations : catalogTransformSnapshot(nullptr);
    options.author = author.toStdString();
    options.readOnly = readOnly;
    return options;
}

std::optional<vc::objects::AttachmentIdentity> CState::storeReference(const std::string& id) const
{
    if (_objectStoreOwner) return _objectStoreOwner->storeReference(id);
    const auto found = _storeReferences.find(id);
    return found == _storeReferences.end() ? std::nullopt : std::optional(found->second);
}
std::optional<vc::objects::AttachmentIdentity> CState::pointCollectionStore(uint64_t collectionId) const
{
    return _pointCollectionSync ? _pointCollectionSync->storeOf(collectionId) : std::nullopt;
}
std::optional<std::string> CState::storeReferenceId(const vc::objects::AttachmentIdentity& attachment) const
{
    if (_objectStoreOwner) return _objectStoreOwner->storeReferenceId(attachment);
    for (const auto& [id, store] : _storeReferences)
        if (store == attachment) return id;
    return std::nullopt;
}
std::optional<vc::objects::AttachmentIdentity> CState::sampleStore() const
{
    if (_objectStoreOwner) return _objectStoreOwner->sampleStore();
    if (!_vpkg || !_vpkg->document().data().contains("open_data")) return std::nullopt;
    return storeReference(_vpkg->document().data().at("open_data").at("store"));
}
std::optional<vc::objects::AttachmentIdentity> CState::attachedAt(const std::filesystem::path& path) const
{
    for (const auto& attachment : _objectStoreSession->attachments()) {
        if (_objectStoreSession->hosted(attachment)) continue;
        std::error_code error;
        if (std::filesystem::equivalent(_objectStoreSession->path(attachment), path, error)) return attachment;
    }
    return std::nullopt;
}
vc::objects::AttachmentIdentity CState::prepareStore(const std::filesystem::path& path, const QString& author, bool readOnly)
{
    if (_objectStoreOwner) return _objectStoreOwner->prepareStore(path, author, readOnly);
    if (const auto existing = attachedAt(path)) return *existing;
    return _objectStoreSession->attach(path, storeOpenOptions(author, readOnly, _registrationGraph));
}
void CState::releasePreparedStore(const vc::objects::AttachmentIdentity& attachment)
{
    if (_objectStoreOwner) { _objectStoreOwner->releasePreparedStore(attachment); return; }
    if (std::find(_attachedStores.begin(), _attachedStores.end(), attachment) == _attachedStores.end())
        _objectStoreSession->detach(attachment);
}
void CState::closeProject() { setVpkg(nullptr); }
std::vector<vc::objects::AttachmentIdentity> CState::attachedStores() const
{
    return _objectStoreOwner ? _objectStoreOwner->attachedStores() : _attachedStores;
}
vc::objects::AttachmentIdentity CState::attachStore(const std::filesystem::path& path, const QString& author, bool readOnly)
{
    if (_objectStoreOwner) return _objectStoreOwner->attachStore(path, author, readOnly);
    if (!_vpkg) throw std::runtime_error("Open a project first");
    if (const auto existing = attachedAt(path)) {
        if (std::find(_attachedStores.begin(), _attachedStores.end(), *existing) != _attachedStores.end()) return *existing;
    }
    const auto attachment = prepareStore(path, author, readOnly);
    const auto id = vc::objects::util::newUuid();
    auto data = _vpkg->document().data();
    data["stores"].push_back({{"id", id}, {"location", _vpkg->document().location(path)}, {"read_only", readOnly}});
    try { _vpkg->document().replace(std::move(data)); }
    catch (...) { releasePreparedStore(attachment); throw; }
    _attachedStores.push_back(attachment);
    _storeReferences.emplace(id, attachment);
    pollObjectStoreChanges();
    emit storeRoutesChanged();
    return attachment;
}
void CState::detachStore(const vc::objects::AttachmentIdentity& attachment)
{
    if (_objectStoreOwner) { _objectStoreOwner->detachStore(attachment); return; }
    if (const auto id = storeReferenceId(attachment)) detachStoreReference(*id);
}
void CState::detachStoreReference(const std::string& id)
{
    if (_objectStoreOwner) { _objectStoreOwner->detachStoreReference(id); return; }
    if (!_vpkg) return;
    auto data = _vpkg->document().data();
    auto& stores = data["stores"];
    if (stores.size() <= 1) throw std::runtime_error("A project must reference at least one store");
    if (!prepareStoreSwitchForKinds(kindsSelecting(id))) throw StoreSwitchRefused("Store switch cancelled: pending edits could not be saved");
    if (_pointCollectionSync && !_pointCollectionSync->flush())
        throw StoreSwitchRefused("Pending point-collection edits could not be saved");
    stores.erase(std::remove_if(stores.begin(), stores.end(), [&](const auto& entry) { return entry.at("id") == id; }), stores.end());
    for (auto& selection : data["selections"]) if (selection == id) selection = nullptr;
    if (data.contains("open_data") && data["open_data"]["store"] == id) data.erase("open_data");
    _vpkg->document().replace(std::move(data));
    if (const auto attachment = storeReference(id)) {
        _objectStoreSession->detach(*attachment);
        std::erase(_attachedStores, *attachment);
    }
    _storeReferences.erase(id);
    pollObjectStoreChanges();
    emit storeRoutesChanged();
    emit umbilicusChanged();
}
void CState::replaceStoreReference(const std::string& id, const std::filesystem::path& path)
{
    if (_objectStoreOwner) { _objectStoreOwner->replaceStoreReference(id, path); return; }
    if (!_vpkg) return;
    auto data = _vpkg->document().data();
    auto entry = std::find_if(data["stores"].begin(), data["stores"].end(), [&](const auto& e) { return e.at("id") == id; });
    if (entry == data["stores"].end()) throw std::invalid_argument("Unknown store reference");
    if (vc::project::ProjectDocument::hostedStore(*entry))
        throw std::invalid_argument("A hosted store has no file to locate; detach it and attach its endpoint again");
    if (!prepareStoreSwitchForKinds(kindsSelecting(id))) throw StoreSwitchRefused("Store switch cancelled");
    if (_pointCollectionSync && !_pointCollectionSync->flush())
        throw StoreSwitchRefused("Pending point-collection edits could not be saved");
    const auto existing = attachedAt(path);
    if (existing && existing != storeReference(id)) throw std::invalid_argument("Store is already attached");
    const auto replacement = prepareStore(path, storeAuthor(), entry->value("read_only", false));
    (*entry)["location"] = _vpkg->document().location(path);
    try { _vpkg->document().replace(std::move(data)); }
    catch (...) { releasePreparedStore(replacement); throw; }
    if (const auto old = storeReference(id); old && old != replacement) {
        _objectStoreSession->detach(*old);
        std::erase(_attachedStores, *old);
    }
    if (std::find(_attachedStores.begin(), _attachedStores.end(), replacement) == _attachedStores.end()) _attachedStores.push_back(replacement);
    _storeReferences.insert_or_assign(id, replacement);
    pollObjectStoreChanges();
    emit storeRoutesChanged();
    emit umbilicusChanged();
}
const std::vector<std::string>& CState::routableKinds() { return vc::project::ProjectDocument::kinds(); }
std::optional<vc::objects::AttachmentIdentity> CState::storeFor(std::string_view kind) const
{
    if (_objectStoreOwner) return _objectStoreOwner->storeFor(kind);
    if (!_vpkg) return std::nullopt;
    const auto& selections = _vpkg->document().data().at("selections");
    const auto found = selections.find(std::string(kind));
    return found == selections.end() || found->is_null() ? std::nullopt : storeReference(found->get<std::string>());
}
std::vector<vc::objects::AttachmentIdentity> CState::surfaceSources() const
{
    if (const auto store = storeFor("surface"); store && _currentVolume) return {*store};
    return {};
}
void CState::setStoreFor(const std::string& kind, const std::optional<vc::objects::AttachmentIdentity>& store)
{
    if (_objectStoreOwner) { _objectStoreOwner->setStoreFor(kind, store); return; }
    if (!store) { setStoreSelection(kind, {}); return; }
    if (const auto id = storeReferenceId(*store)) { setStoreSelection(kind, *id); return; }
    throw std::invalid_argument("Store is not attached to this project");
}
bool CState::prepareStoreSwitchForKinds(const std::set<std::string>& kinds)
{
    if (prepareStoreKindsSwitch) return prepareStoreKindsSwitch(kinds);
    return !prepareStoreSwitch || prepareStoreSwitch();
}
std::set<std::string> CState::kindsSelecting(const std::string& id) const
{
    std::set<std::string> kinds;
    if (!_vpkg) return kinds;
    const auto data = _vpkg->document().data();
    if (data.contains("selections"))
        for (const auto& [kind, selected] : data.at("selections").items())
            if (selected.is_string() && selected.get<std::string>() == id) kinds.insert(kind);
    return kinds;
}
void CState::setStoreSelection(const std::string& kind, const std::string& id)
{
    if (_objectStoreOwner) { _objectStoreOwner->setStoreSelection(kind, id); return; }
    if (!_vpkg) throw std::runtime_error("Open a project first");
    auto data = _vpkg->document().data();
    if (!data["selections"].contains(kind)) throw std::invalid_argument("Unknown object kind");
    const nlohmann::json selected = id.empty() ? nlohmann::json(nullptr) : nlohmann::json(id);
    if (data["selections"][kind] == selected) return;
    if (!prepareStoreSwitchForKinds({kind})) throw StoreSwitchRefused("Store switch cancelled: pending edits could not be saved");
    if (_pointCollectionSync && !_pointCollectionSync->flush())
        throw StoreSwitchRefused("Pending point-collection edits could not be saved");
    data["selections"][kind] = selected;
    _vpkg->document().replace(std::move(data));
    emit storeRoutesChanged();
    emit umbilicusChanged();
}
void CState::restoreStoreRoutes()
{
    if (!_vpkg) return;
    QStringList failures;
    const auto stores = _vpkg->document().data().at("stores");
    for (size_t index = 0; index < stores.size(); ++index) {
        const auto& entry = stores[index];
        try {
            vc::objects::AttachmentIdentity attachment;
            try {
                attachment = vc::project::ProjectDocument::hostedStore(entry)
                    ? connectHostedStore(_objectStoreSession, entry.at("location").get<std::string>(), hostedOptions(storeAuthor()))
                    : prepareStore(_vpkg->document().resolve(entry.at("location")), storeAuthor(), entry.value("read_only", false));
            } catch (const std::exception& error) {
                if (vc::project::ProjectDocument::hostedStore(entry) || entry.value("read_only", false) ||
                    !_vpkg->writable() || !QString::fromUtf8(error.what()).contains(": convert it with vc_object_convert)")) throw;
                // Reuse the offline converter; retain the original and its relative references.
                const auto source = _vpkg->document().resolve(entry.at("location"));
                const auto destination = source.parent_path() / (source.stem().string() + "-upgraded-" + vc::objects::util::newUuid() + ".vcobj");
                QProcess converter;
                converter.start(QStandardPaths::findExecutable("vc_object_convert", {QCoreApplication::applicationDirPath()}),
                                {QString::fromStdString(source.string()), QString::fromStdString(destination.string())});
                if (!converter.waitForFinished(-1) || converter.exitStatus() != QProcess::NormalExit || converter.exitCode() != 0)
                    throw std::runtime_error("Store upgrade failed: " + converter.errorString().toStdString() + "\n" + converter.readAllStandardError().toStdString());
                attachment = prepareStore(destination, storeAuthor());
                auto data = _vpkg->document().data();
                data["stores"][index]["location"] = _vpkg->document().location(destination);
                try { _vpkg->document().replace(std::move(data)); }
                catch (...) { releasePreparedStore(attachment); throw; }
            }
            if (std::find(_attachedStores.begin(), _attachedStores.end(), attachment) != _attachedStores.end())
                throw std::runtime_error("Store is referenced more than once");
            _attachedStores.push_back(attachment);
            _storeReferences.emplace(entry.at("id").get<std::string>(), attachment);
        } catch (const std::exception& error) {
            failures << QString::fromStdString(entry.at("location").get<std::string>()) + ": " + QString::fromUtf8(error.what());
        }
    }
    if (!failures.empty()) emit objectStoreObservationFailed(tr("Unavailable project stores:\n%1").arg(failures.join('\n')));
}

std::shared_ptr<vc::objects::SurfaceTileCache> CState::surfaceGeometryCache()
{
    static const auto cache = std::make_shared<vc::objects::SurfaceTileCache>(surfaceGeometryCacheBytes());
    return cache;
}

void CState::applySurfaceGeometryCacheSettings()
{
    surfaceGeometryCache()->setCapacity(surfaceGeometryCacheBytes());
}

void CState::pollObjectStoreChanges()
{
    if(_objectStoreOwner) { _objectStoreOwner->pollObjectStoreChanges(); return; }
    try {
        const auto events = _objectStoreSession->takeEvents();
        _objectStoreObservationError.clear();
        for (const auto& event : events) emit objectStoreChanged(event);
    } catch (const std::exception& error) {
        const auto message = QString::fromUtf8(error.what());
        if (_objectStoreObservationError != message) {
            _objectStoreObservationError = message;
            emit objectStoreObservationFailed(message);
        }
    }
}

std::shared_ptr<VolumePkg> CState::vpkg() const { return _vpkg; }

void CState::publishVolumeStreams()
{
    // The owning state's project decides; a workspace state borrows that
    // project and shares its opened volumes, and never overwrites the map.
    if (_objectStoreOwner || !_openedVolumes) {
        return;
    }
    auto streams = std::make_shared<vc3d::VolumeStreams>();
    if (_vpkg) {
        std::vector<std::string> fiberManifests;
        for (const auto& entry : _vpkg->fiberInferenceDatasetEntries()) {
            fiberManifests.push_back(entry.location);
        }
        for (const auto& id : _vpkg->volumeIDs()) {
            const auto stream = vc3d::streamForTags(_vpkg->volumeTags(id), fiberManifests);
            if (stream != vc3d::DataStream::Raw) {
                streams->emplace(id, stream);
            }
        }
    }
    _openedVolumes->setVolumeStreams(std::move(streams));
}

void CState::setVpkg(std::shared_ptr<VolumePkg> pkg)
{
    const bool changed = _vpkg != pkg;
    if (changed && !_objectStoreOwner) {
        if (_pointCollectionSync && !_pointCollectionSync->flush())
            throw std::runtime_error("Pending point-collection edits could not be saved");
        for (const auto& store : _attachedStores) _objectStoreSession->detach(store);
        _attachedStores.clear();
        _storeReferences.clear();
    }
    _vpkg = std::move(pkg);
    // Before anything is told of the project: readers opened from here on
    // report into the right stream.
    publishVolumeStreams();
    // Before the stores are attached below: they are opened with this graph.
    if (changed) {
        _registrationGraph = catalogTransformSnapshot(_vpkg.get());
        _registrationGraphVolumes = registrationVolumesKey(_vpkg.get());
    }
    if (changed && !_objectStoreOwner) {
        restoreStoreRoutes();
        pollObjectStoreChanges();
        emit storeRoutesChanged();
    }
    updateReferenceFrame();
    if (changed) {
        // Restore without invoking setters: switching projects must not persist
        // the previous project's bounds into either project.
        _focusBounds = _vpkg ? _vpkg->focusBounds() : std::nullopt;
        _focusBoundsEnabled = _vpkg && _vpkg->focusBoundsEnabled();
        ++_focusBoundsRevision;
        emit focusBoundsChanged();
    }
    emit vpkgChanged(_vpkg);
}

QString CState::projectDirectory() const
{
    return _vpkg ? QString::fromStdString(_vpkg->directory().string()) : QString();
}

bool CState::hasVpkg() const { return _vpkg != nullptr; }

std::shared_ptr<Volume> CState::currentVolume() const { return _currentVolume; }

std::string CState::currentVolumeId() const { return _currentVolume ? _currentVolume->id() : std::string{}; }

void CState::setCurrentVolume(std::shared_ptr<Volume> vol)
{
    if (_currentVolume == vol) {
        ++_focusBoundsRevision;
        emit volumeChanged(_currentVolume, currentVolumeId());
        emit focusBoundsChanged();
        return;
    }
    _currentVolume = std::move(vol);
    updateReferenceFrame();
    // Reopening the project returns to it.
    if (_vpkg && _currentVolume && !_objectStoreOwner) {
        try { _vpkg->setCurrentVolumeId(_currentVolume->id()); } catch (const std::exception&) {}
    }
    // The open surface's draft is declared in the volume's voxels.
    draftActiveSurface(std::dynamic_pointer_cast<QuadSurface>(surface("segmentation")));
    const auto volumeId = currentVolumeId();
    ++_focusBoundsRevision;
    emit volumeChanged(_currentVolume, volumeId);
    emit focusBoundsChanged();
}

vc::objects::VolumeTransforms CState::volumeTransforms() const
{
    vc::objects::VolumeTransforms transforms;
    if (const auto attachment = storeFor("volume_transform"))
        transforms = _objectStoreSession->volumeTransforms(*attachment);
    // A hosted store answers with its recorded registrations alone: the
    // project's own relations apply to it all the same.
    if (_registrationGraph) {
        for (const auto& registration : _registrationGraph->registrations()) {
            try {
                transforms.graph.add(registration);
            } catch (const std::exception&) {
                // Already there (a local store resolves through this graph).
            }
        }
    }
    return transforms;
}

void CState::updateReferenceFrame()
{
    const auto previousFrame = _annotationVolume;
    const auto previousPlacements = _volumePlacements;
    // The stores resolve through the project's Lasagna relations: rebuild
    // them when its volumes changed, and hand them to the open stores.
    bool registrationsRebuilt = false;
    if (const auto key = registrationVolumesKey(_vpkg.get()); _vpkg && key != _registrationGraphVolumes) {
        _registrationGraphVolumes = key;
        _registrationGraph = catalogTransformSnapshot(_vpkg.get());
        _objectStoreSession->setCatalogTransforms(_registrationGraph);
        registrationsRebuilt = true;
    }
    // The project's volumes, and the shown one when it is not among them.
    std::vector<std::shared_ptr<Volume>> volumes;
    if (_vpkg) volumes = vc::project::projectVolumes(*_vpkg);
    if (_currentVolume && std::none_of(volumes.begin(), volumes.end(), [this](const auto& volume) {
            return volume->id() == _currentVolume->id();
        }))
        volumes.push_back(_currentVolume);
    _annotationVolume = vc::project::referenceVolume(_vpkg.get(), volumes);
    _volumePlacements.clear();
    std::map<std::string, vcr::catalog::Affine> world;
    if (_annotationVolume) {
        vc::objects::VolumeTransforms transforms;
        QString transformsError;
        try {
            transforms = volumeTransforms();
        } catch (const std::exception& error) {
            transformsError = QString::fromUtf8(error.what());
        }
        const auto reference = QString::fromStdString(_annotationVolume->volume);
        for (const auto& volume : volumes) {
            const auto id = volume->id();
            const auto own = vc::project::annotationVolume(_vpkg.get(), *volume);
            VolumePlacement placement;
            if (own.volume == _annotationVolume->volume) {
                placement.fromReference = vcr::catalog::Affine::scale(own.scale);
            } else if (!transformsError.isEmpty()) {
                placement.issue = tr("The registrations could not be read (%1), so this volume is shown "
                                     "unplaced: its voxels are taken as those of the reference volume %2.")
                                      .arg(transformsError, reference);
            } else {
                const auto resolution = transforms.resolve(_annotationVolume->volume, own.volume);
                if (resolution.status == vcr::catalog::TransformStatus::Resolved) {
                    placement.fromReference = vcr::catalog::Affine::scale(own.scale) * resolution.resolved().forward;
                } else if (resolution.status == vcr::catalog::TransformStatus::Ambiguous) {
                    placement.issue = tr("Several different registrations lead from the reference volume %1 to this "
                                         "volume. Choose one in Volume Registrations. Until then it is shown "
                                         "unplaced: its voxels are taken as those of the reference volume.")
                                          .arg(reference);
                } else {
                    placement.issue = tr("No registration links this volume to the reference volume %1. Add one in "
                                         "Volume Registrations. Until then it is shown unplaced: its voxels are "
                                         "taken as those of the reference volume.")
                                          .arg(reference);
                }
            }
            world[id] = placement.fromReference;
            _volumePlacements[id] = std::move(placement);
        }
    }
    _openedVolumes->setWorldPlacements(std::move(world));
    const auto same = [](const VolumePlacement& a, const VolumePlacement& b) {
        return a.fromReference == b.fromReference && a.issue == b.issue;
    };
    const bool changed =
        previousFrame.has_value() != _annotationVolume.has_value() ||
        (previousFrame && (vc::objects::VolumeVoxels(*previousFrame) != vc::objects::VolumeVoxels(*_annotationVolume) ||
                           previousFrame->voxelSizeUm != _annotationVolume->voxelSizeUm)) ||
        !std::equal(previousPlacements.begin(), previousPlacements.end(), _volumePlacements.begin(),
                    _volumePlacements.end(),
                    [&](const auto& a, const auto& b) { return a.first == b.first && same(a.second, b.second); });
    if (changed) emit referenceFrameChanged();
    // Objects are read through the same registrations.
    if (registrationsRebuilt) emit storeRoutesChanged();
}

cv::Vec3f CState::clampedToVolume(const Volume& volume, cv::Vec3f point) const
{
    const auto bounds = volumeBounds(volume);
    for (int axis = 0; axis < 3; ++axis) point[axis] = std::clamp(point[axis], bounds.low[axis], bounds.high[axis]);
    return point;
}

CState::VolumePlacement CState::volumePlacement(const Volume& volume) const
{
    const auto found = _volumePlacements.find(volume.id());
    return found == _volumePlacements.end() ? VolumePlacement{} : found->second;
}

Rect3D CState::volumeBounds(const Volume& volume) const
{
    const auto shape = volume.shapeXyz();
    const auto box = vc::objects::transformBounds(
        {0, 0, 0, double(std::max(0, shape[0] - 1)), double(std::max(0, shape[1] - 1)),
         double(std::max(0, shape[2] - 1))},
        volumePlacement(volume).fromReference.inverse());
    Rect3D bounds;
    for (int axis = 0; axis < 3; ++axis) {
        bounds.low[axis] = float(box[std::size_t(axis)]);
        bounds.high[axis] = float(box[std::size_t(axis) + 3]);
    }
    return bounds;
}

std::optional<Rect3D> CState::focusBounds() const
{
    if (!_focusBounds || !_annotationVolume) return std::nullopt;
    return scaledBox(*_focusBounds, _annotationVolume->scale);
}

std::optional<Rect3D> CState::activeFocusBounds() const
{
    return _focusBoundsEnabled ? focusBounds() : std::nullopt;
}

std::optional<Rect3D> CState::activeAnnotationFocusBounds() const
{
    return _focusBoundsEnabled && _annotationVolume ? _focusBounds : std::nullopt;
}

bool CState::focusBoundsEnabled() const { return _focusBoundsEnabled; }

uint64_t CState::focusBoundsRevision() const { return _focusBoundsRevision; }

void CState::setFocusBounds(const Rect3D& bounds)
{
    if (!_annotationVolume)
        return;
    const auto normalized = scaledBox(bounds, 1.0 / _annotationVolume->scale);
    for (int axis = 0; axis < 3; ++axis)
        if (!std::isfinite(normalized.low[axis]) || !std::isfinite(normalized.high[axis]))
            return;
    if (_focusBounds && _focusBounds->low == normalized.low &&
        _focusBounds->high == normalized.high) {
        return;
    }
    if (_vpkg) _vpkg->setFocusBounds(normalized, _focusBoundsEnabled);
    _focusBounds = normalized;
    ++_focusBoundsRevision;
    emit focusBoundsChanged();
}

void CState::setFocusBoundsEnabled(bool enabled)
{
    if (_focusBoundsEnabled == enabled) {
        return;
    }
    if (_vpkg) _vpkg->setFocusBounds(_focusBounds, enabled);
    _focusBoundsEnabled = enabled;
    ++_focusBoundsRevision;
    emit focusBoundsChanged();
}

void CState::clearFocusBounds()
{
    if (!_focusBounds && !_focusBoundsEnabled) {
        return;
    }
    if (_vpkg) _vpkg->setFocusBounds(std::nullopt, false);
    _focusBounds.reset();
    _focusBoundsEnabled = false;
    ++_focusBoundsRevision;
    emit focusBoundsChanged();
}

std::string CState::segmentationGrowthVolumeId() const { return _segmentationGrowthVolumeId; }

void CState::setSegmentationGrowthVolumeId(const std::string& id)
{
    _segmentationGrowthVolumeId = id;
}

std::weak_ptr<QuadSurface> CState::activeSurface() const { return _activeSurface; }

std::string CState::activeSurfaceId() const { return _activeSurfaceId; }

void CState::setActiveSurface(const std::string& id, std::shared_ptr<QuadSurface> surf)
{
    // Drop derived caches on whichever surface was active before — we only
    // keep them populated for the segment the user is currently editing.
    auto prev = _activeSurface.lock();
    if (prev && prev != surf) {
        prev->unloadCaches();
    }
    _activeSurfaceId = id;
    _activeSurface = surf;
}

void CState::clearActiveSurface()
{
    if (auto prev = _activeSurface.lock()) {
        prev->unloadCaches();
    }
    _activeSurface.reset();
    _activeSurfaceId.clear();
}

VCCollection* CState::pointCollection() const { return _pointCollection; }

void CState::savePointCollections()
{
    if (_pointCollectionSync && !_pointCollectionSync->flush())
        throw std::runtime_error("Pending point-collection edits could not be saved");
    if (saveSurfaceCorrections && !saveSurfaceCorrections())
        throw std::runtime_error("Pending surface corrections could not be saved");
}

void CState::closeAll(const std::function<void()>& afterSave)
{
    savePointCollections();
    if (afterSave) afterSave();
    emit volumeClosing();

    clearActiveSurface();

    // Every surface except the view planes belongs to the closed project.
    std::vector<std::string> closed;
    for (const auto& [name, surf] : _surfs)
        if (!std::dynamic_pointer_cast<PlaneSurface>(surf)) closed.push_back(name);
    std::sort(closed.begin(), closed.end());
    for (const auto& name : closed)
        setSurface(name, nullptr, true);

    _currentVolume = nullptr;
    _segmentationGrowthVolumeId.clear();

    _pois.clear();
    if (_pointCollectionSync) _pointCollectionSync->unload();
    _pointCollection->clearAll();

    setVpkg(nullptr);
}

// --- Surface methods (from CSurfaceCollection) ---

void CState::setSurface(const std::string& name, std::shared_ptr<Surface> surf, bool noSignalSend, bool isEditUpdate,
                        SurfaceDraftMode draftMode)
{
    const bool fullDraft = draftMode == SurfaceDraftMode::Full;
    auto it = _surfs.find(name);
    const bool sameSurface = it != _surfs.end() && it->second == surf;
    if (sameSurface && !isEditUpdate && !fullDraft && surf != nullptr) {
        return;
    }
    if (_surfaceBatchDepth == 0 && it != _surfs.end() && it->second &&
        it->second != surf) {
        emit surfaceWillBeDeleted(name, it->second);
    }

    POI* delayedFocusPoi = nullptr;
    if (name == "segmentation" && surf != nullptr && !isEditUpdate &&
        resetViewOnSurfaceChangeEnabled()) {
        if (auto quad = std::dynamic_pointer_cast<QuadSurface>(surf)) {
            try {
                auto focusPoi = createSurfaceFocusPoi(*quad);
                if (focusPoi) {
                    delayedFocusPoi = focusPoi.get();
                    _pois["focus"] = std::move(focusPoi);
                }
            } catch (const std::exception&) {
                // Reset recentering is optional; activation/orientation paths
                // handle and report lazy-load failures after the surface is set.
            } catch (...) {
                // Keep surface activation alive even if focus initialization fails.
            }
        }
    }

    _surfs[name] = surf;
    if (name == "segmentation") {
        if (!sameSurface || draftMode != SurfaceDraftMode::Automatic)
            _segmentationPreviewOnly = draftMode == SurfaceDraftMode::KeepExisting;
        if (fullDraft || !sameSurface || (isEditUpdate && !_activeSurfaceEditing)) {
            // A new surface without an edit is the one opened from its store.
            draftActiveSurface(std::dynamic_pointer_cast<QuadSurface>(surf), !fullDraft && !sameSurface && !isEditUpdate, fullDraft);
        }
    }
    if (!sameSurface) {
        // Edit updates re-set the same pointer every frame; only a mapping
        // change should invalidate cached views of the surface map.
        ++_surfacesVersion;
        if (_surfaceBatchDepth > 0) {
            _surfaceBatchChanged = true;
        }
    }

    if (_surfaceBatchDepth == 0 && (!noSignalSend || surf == nullptr)) {
        emit surfaceChanged(name, surf, isEditUpdate);
    }

    if (delayedFocusPoi) {
        auto poiIt = _pois.find("focus");
        if (poiIt != _pois.end() && poiIt->second.get() == delayedFocusPoi) {
            emit poiChanged("focus", delayedFocusPoi);
            delayedFocusPoi->suppressViewerRecenter = false;
        }
    }
}

void CState::draftActiveSurface(const std::shared_ptr<QuadSurface>& surface, bool saved, bool fullChannels)
{
    // Display-only previews must also survive volume changes without replacing a draft.
    // Workspaces sharing the main session draft their own surfaces.
    if (_segmentationPreviewOnly || _objectStoreOwner || !_objectStoreSession) {
        return;
    }
    if (!_activeSurfaceDraft.empty() && (!surface || surface->id != _activeSurfaceDraft)) {
        _objectStoreSession->clearDraft(_activeSurfaceDraft);
        _activeSurfaceDraft.clear();
    }
    if (!surface || !_annotationVolume || !vc::objects::util::isUuid(surface->id)) {
        return;
    }
    // Never replace unsaved edits recovered from an earlier session: the user decides.
    if (_sessionDrafts && _sessionDrafts->recovered(surface->id)) {
        _activeSurfaceDraft.clear();
        const auto uuid = QString::fromStdString(surface->id);
        QMetaObject::invokeMethod(this, [this, uuid] { emit recoveredDraftFound(uuid); }, Qt::QueuedConnection);
        return;
    }
    _objectStoreSession->setDraft(surface->id, SessionDrafts::surfaceForDraft(*surface, fullChannels),
                                  vc::objects::volumeCoordinates(*_annotationVolume));
    if (saved) _objectStoreSession->markDraftSaved(surface->id, _objectStoreSession->draftRevision(surface->id));
    _activeSurfaceDraft = surface->id;
}

void CState::recoveredDraftResolved(const std::string& objectUuid, bool restored)
{
    if (_objectStoreOwner) { _objectStoreOwner->recoveredDraftResolved(objectUuid, restored); return; }
    if (_sessionDrafts) _sessionDrafts->forgetRecovered(objectUuid);
    const auto open = std::dynamic_pointer_cast<QuadSurface>(surface("segmentation"));
    if (!open || open->id != objectUuid) return;
    if (restored) _activeSurfaceDraft = objectUuid;
    else draftActiveSurface(open, true);
}

SessionDrafts* CState::sessionDrafts() const
{
    return _objectStoreOwner ? _objectStoreOwner->sessionDrafts() : _sessionDrafts;
}

void CState::setSurfacesBatch(
    const std::vector<std::pair<std::string, std::shared_ptr<Surface>>>& updates)
{
    const bool outermost = _surfaceBatchDepth == 0;
    if (outermost) {
        _surfaceBatchChanged = false;
    }
    ++_surfaceBatchDepth;

    auto finishBatch = [this, outermost]() {
        --_surfaceBatchDepth;
        if (outermost) {
            const bool changed = _surfaceBatchChanged;
            _surfaceBatchChanged = false;
            if (changed) {
                emit surfaceChanged("", nullptr, false);
            }
        }
    };

    try {
        for (const auto& [name, surface] : updates) {
            setSurface(name, surface, true, false);
        }
    } catch (...) {
        finishBatch();
        throw;
    }
    finishBatch();
}

std::shared_ptr<Surface> CState::surface(const std::string& name)
{
    auto it = _surfs.find(name);
    if (it == _surfs.end())
        return nullptr;
    return it->second;
}

Surface* CState::surfaceRaw(const std::string& name)
{
    auto it = _surfs.find(name);
    if (it == _surfs.end())
        return nullptr;
    return it->second.get();
}

std::string CState::findSurfaceId(Surface* surf)
{
    if (!surf) return {};
    for (const auto& [name, s] : _surfs) {
        if (s.get() == surf) {
            return name;
        }
    }
    return {};
}

std::vector<std::shared_ptr<Surface>> CState::surfaces()
{
    std::vector<std::shared_ptr<Surface>> result;
    result.reserve(_surfs.size());

    for (auto& surface : _surfs) {
        result.push_back(surface.second);
    }

    return result;
}

// --- POI methods (from CSurfaceCollection) ---

std::unique_ptr<POI> CState::createSurfaceFocusPoi(QuadSurface& surface)
{
    return createSegmentationFocusPoi(this, surface);
}

void CState::setPOI(const std::string& name, POI* poi)
{
    auto it = _pois.find(name);
    if (it != _pois.end() && it->second.get() == poi) {
        // Same pointer re-submitted (caller mutated in place) - just signal
        emit poiChanged(name, poi);
        poi->suppressViewerRecenter = false;
        return;
    }
    _pois[name] = std::unique_ptr<POI>(poi);
    emit poiChanged(name, poi);
    poi->suppressViewerRecenter = false;
}

POI* CState::poi(const std::string& name)
{
    auto it = _pois.find(name);
    if (it == _pois.end())
        return nullptr;
    return it->second.get();
}
