#pragma once

#include <QObject>
#include <QString>
#include <stdexcept>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <set>
#include <vector>

#include <opencv2/core/mat.hpp>
#include <vc_reader/catalog.hpp>

#include "vc/core/util/Rect3D.hpp"
#include "vc/core/types/VolumePkg.hpp"
#include "vc_object_store/objects/ObjectStoreSession.hpp"

Q_DECLARE_METATYPE(vc::objects::StoreSessionEvent)

class VolumePkg;
class Volume;
class OpenedVolumes;
class QuadSurface;
class Surface;
class VCCollection;
namespace vc3d { class PointCollectionSync; }

struct POI
{
    cv::Vec3f p = {0,0,0};
    std::string surfaceId;  // ID of the source surface (for lookup, not ownership)
    std::optional<cv::Vec3f> surfacePtr;  // Nominal source-surface pointer for exact viewer recentering.
    cv::Vec3f n = {0,0,0};
    bool suppressViewerRecenter = false;
};

class SessionDrafts;
// A store switch (detach, route, replace) was refused because pending edits
// could not be saved or an edit operation is running; nothing changed.
struct StoreSwitchRefused : std::runtime_error {
    using std::runtime_error::runtime_error;
};

class CState : public QObject
{
    Q_OBJECT

public:
    // Store readers one bulk read (a fiber read's decode) may work on at
    // once. Stores are opened with this many reader connections beyond the
    // store's own default, so those workers never wait on the viewer's.
    static constexpr std::size_t kStoreReadWorkers = 8;
    // cacheBytes is the budget of the process memory cache (0: the RAM cache
    // setting), set by the first state of the process; every volume and
    // Lasagna dataset the application opens shares that cache
    // (vcr::cache::processMemoryCache).
    explicit CState(QObject* parent = nullptr, CState* objectStoreOwner = nullptr, std::size_t cacheBytes = 0);
    ~CState();

    // One session for all object kinds; controllers share this handle.
    std::shared_ptr<vc::objects::ObjectStoreSession> objectStoreSession() const { return _objectStoreSession; }
    // The opened volume levels the tools sample, shared with the object-store owner's windows.
    std::shared_ptr<OpenedVolumes> openedVolumes() const { return _openedVolumes; }
    // Tell the opened volumes which data stream (raw, Lasagna, fibre) each
    // project volume is, from its tags and the project's datasets. Call after
    // any change to the project's volumes, their tags or its datasets, before
    // a reader can be acquired for the changed state. GUI thread.
    void publishVolumeStreams();
    // Decoded surface geometry kept for every store VC3D opens (all workspaces),
    // up to the surface geometry cache setting; re-read after Settings change.
    static std::shared_ptr<vc::objects::SurfaceTileCache> surfaceGeometryCache();
    static void applySurfaceGeometryCacheSettings();
    // The author VC3D writes as: the username setting, else the login name.
    static QString storeAuthor();
    // Whether the username setting names an author (set, and not "anon").
    static bool storeAuthorConfigured();
    // Every registration the stores of this project resolve through besides
    // their own records: the cached catalog's and the project's Lasagna
    // base-shape relations. Rebuilt when the project changes; null when there
    // is nothing to add. The one graph: nothing else assembles registrations.
    [[nodiscard]] std::shared_ptr<const vcr::catalog::RegistrationGraph> registrationGraph() const
    {
        return _registrationGraph;
    }
    // Open Options for attaching stores to the viewer's session.
    // `registrations`: the graph the store resolves through besides its own
    // records (CState::registrationGraph()). Null opens with the cached
    // catalog alone, which is right for a store opened outside a project.
    static vc::objects::OpenOptions storeOpenOptions(
        const QString& author, bool readOnly,
        const std::shared_ptr<const vcr::catalog::RegistrationGraph>& registrations = {});
    static vc::objects::HostedSessionOptions hostedOptions(const QString& author);

    // Project references are stable IDs; attachments exist only for available stores.
    std::optional<vc::objects::AttachmentIdentity> storeReference(const std::string& id) const;
    // The project's reference id of an attached store.
    std::optional<std::string> storeReferenceId(const vc::objects::AttachmentIdentity&) const;
    std::optional<vc::objects::AttachmentIdentity> sampleStore() const;
    vc::objects::AttachmentIdentity prepareStore(const std::filesystem::path&, const QString& author, bool readOnly = false);
    void releasePreparedStore(const vc::objects::AttachmentIdentity&);
    void closeProject();
    std::vector<vc::objects::AttachmentIdentity> attachedStores() const;
    vc::objects::AttachmentIdentity attachStore(const std::filesystem::path&, const QString& author, bool readOnly = false);
    // A store served by vc_object_server (e.g. http://127.0.0.1:8750 through
    // an SSH tunnel), added to the project as a hosted entry.
    vc::objects::AttachmentIdentity attachHostedStore(const std::string& endpoint, const QString& author);
    void detachStore(const vc::objects::AttachmentIdentity&);
    void detachStoreReference(const std::string& id);
    void replaceStoreReference(const std::string& id, const std::filesystem::path& path);
    static const std::vector<std::string>& routableKinds();
    std::optional<vc::objects::AttachmentIdentity> storeFor(std::string_view kind) const;
    std::vector<vc::objects::AttachmentIdentity> surfaceSources() const;
    void setStoreFor(const std::string& kind, const std::optional<vc::objects::AttachmentIdentity>& store);
    void setStoreSelection(const std::string& kind, const std::string& id);
    // Called before a source is changed or detached; failure leaves it unchanged.
    std::function<bool()> prepareStoreSwitch;
    // The same for a change that only affects the routes of these object kinds
    // (a selection change, or a store reference removed or replaced that these
    // kinds select); unset: prepareStoreSwitch.
    std::function<bool(const std::set<std::string>& kinds)> prepareStoreKindsSwitch;
    bool prepareStoreSwitchForKinds(const std::set<std::string>& kinds);
    // The object kinds whose selection names this store reference.
    std::set<std::string> kindsSelecting(const std::string& id) const;
    void pollObjectStoreChanges();
    // Crash recovery of the session's drafts (not started until the
    // application gives it a directory; the object-store owner's).
    SessionDrafts* sessionDrafts() const;

    // --- VolumePkg ---
    std::shared_ptr<VolumePkg> vpkg() const;
    // Replace the project and its store attachments; nullptr closes it.
    void setVpkg(std::shared_ptr<VolumePkg> pkg);
    // The project file directory (relative locations resolve against it).
    QString projectDirectory() const;
    bool hasVpkg() const;

    // --- Current Volume ---
    std::shared_ptr<Volume> currentVolume() const;
    std::string currentVolumeId() const;
    void setCurrentVolume(std::shared_ptr<Volume> vol);
    // --- Reference frame ---
    // The project's reference frame (vc::project::referenceVolume): the
    // full-resolution voxels of its highest-resolution volume. The world of
    // every view, the target of every store query and the coordinates of new
    // objects - whichever volume is shown; nothing without a project volume.
    const std::optional<vc::project::AnnotationVolume>& annotationVolume() const { return _annotationVolume; }
    // Where a project volume lies in the reference frame.
    struct VolumePlacement {
        // Reference voxels to the volume's working voxels.
        vcr::catalog::Affine fromReference;
        // Why no registration places the volume (it is then shown at the
        // identity); empty for a placed volume.
        QString issue;
    };
    VolumePlacement volumePlacement(const Volume& volume) const;
    // The box of the volume's voxels in the reference frame.
    Rect3D volumeBounds(const Volume& volume) const;
    // `point` (reference voxels) kept inside that box.
    cv::Vec3f clampedToVolume(const Volume& volume, cv::Vec3f point) const;
    // The size of a reference voxel, when the reference volume states one:
    // what every length shown in physical units is derived from.
    std::optional<double> referenceVoxelSizeUm() const
    {
        return _annotationVolume ? _annotationVolume->voxelSizeUm : std::nullopt;
    }
    // The transforms every placement and store read of this project resolves
    // through: the store's (its records, route choices and the registration
    // graph it was opened with), else the registration graph alone.
    vc::objects::VolumeTransforms volumeTransforms() const;
    // Follow the project's volumes after one was added, removed or reopened:
    // rebuild the registration graph the stores resolve through when the
    // volumes changed, and place every volume in the reference frame.
    void refreshReferenceFrame() { updateReferenceFrame(); }

    // Focus bounds, in reference voxels.
    std::optional<Rect3D> focusBounds() const;
    std::optional<Rect3D> activeFocusBounds() const;
    // The active bounds in the annotation volume's voxels.
    std::optional<Rect3D> activeAnnotationFocusBounds() const;
    bool focusBoundsEnabled() const;
    uint64_t focusBoundsRevision() const;
    void setFocusBounds(const Rect3D& bounds);
    void setFocusBoundsEnabled(bool enabled);
    void clearFocusBounds();

    // --- Growth Volume ---
    std::string segmentationGrowthVolumeId() const;
    void setSegmentationGrowthVolumeId(const std::string& id);

    // --- Active Surface ---
    std::weak_ptr<QuadSurface> activeSurface() const;
    std::string activeSurfaceId() const;
    void setActiveSurface(const std::string& id, std::shared_ptr<QuadSurface> surf);
    void clearActiveSurface();

    // --- Collections ---
    VCCollection* pointCollection() const;
    // Write pending point-collection edits to the store now: the volume's,
    // and the open surface's corrections. Failure vetoes close/switch.
    void savePointCollections();
    std::function<bool()> saveSurfaceCorrections;
    // The store one of the volume's point collections is kept in; nullopt for
    // a surface's corrections and in windows without their own collections.
    std::optional<vc::objects::AttachmentIdentity> pointCollectionStore(uint64_t collectionId) const;

    // --- Teardown ---
    void closeAll(const std::function<void()>& afterSave = {});

    // --- Surfaces (inlined from CSurfaceCollection) ---
    enum class SurfaceDraftMode { Automatic, Full, KeepExisting };
    void setSurface(const std::string& name, std::shared_ptr<Surface> surf, bool noSignalSend = false,
                    bool isEditUpdate = false, SurfaceDraftMode draftMode = SurfaceDraftMode::Automatic);
    // While an edit session publishes the open surface's changed rectangles to
    // its draft itself, edit updates do not re-draft the whole surface.
    void setActiveSurfaceEditing(bool editing) { _activeSurfaceEditing = editing; }
    // The open surface's draft after a recovered draft of it was resolved:
    // `restored` (the session's draft now holds the surface) or discarded
    // (draft the open surface again).
    void recoveredDraftResolved(const std::string& objectUuid, bool restored);
    // Apply catalog-style surface additions/replacements/removals atomically
    // from observers' perspective. Individual surface signals are suppressed
    // and one empty-name surfaceChanged signal is emitted after the map is final.
    void setSurfacesBatch(
        const std::vector<std::pair<std::string, std::shared_ptr<Surface>>>& updates);
    std::shared_ptr<Surface> surface(const std::string& name);
    Surface* surfaceRaw(const std::string& name);
    std::string findSurfaceId(Surface* surf);
    std::vector<std::shared_ptr<Surface>> surfaces();
    // Bumped on every setSurface() that changes the map (including
    // noSignalSend calls), so callers can cheaply detect that a cached view
    // of the surface map is stale.
    uint64_t surfacesVersion() const { return _surfacesVersion; }

    // --- POIs (inlined from CSurfaceCollection) ---
    std::unique_ptr<POI> createSurfaceFocusPoi(QuadSurface& surface);
    void setPOI(const std::string& name, POI* poi);
    POI* poi(const std::string& name);

signals:
    void objectStoreChanged(const vc::objects::StoreSessionEvent& event);
    void objectStoreObservationFailed(const QString& error);
    // The stores beside the project, or the store a kind is routed to, changed.
    void storeRoutesChanged();
    void vpkgChanged(std::shared_ptr<VolumePkg> vpkg);
    // The reference frame or a volume's placement in it changed.
    void referenceFrameChanged();
    // An umbilicus was committed, or a store was attached or detached.
    void umbilicusChanged();
    // The open surface has a draft recovered from an earlier session; it
    // stays undrafted until recoveredDraftResolved().
    void recoveredDraftFound(const QString& objectUuid);
    void volumeChanged(std::shared_ptr<Volume> volume, const std::string& volumeId);
    void focusBoundsChanged();
    void surfacesLoaded();
    void volumeClosing();

    // Surface/POI signals (formerly on CSurfaceCollection)
    void surfaceChanged(std::string name, std::shared_ptr<Surface> surf, bool isEditUpdate = false);
    void surfaceWillBeDeleted(std::string name, std::shared_ptr<Surface> surf);
    void poiChanged(std::string, POI*);

private:
    void updateReferenceFrame();
    // The open ("segmentation") surface is in memory: while open it is a
    // draft of the session (in the current volume's voxels), so store
    // queries read it there rather than from its store.
    // `saved`: the surface holds its committed geometry (just opened), so its
    // draft needs no checkpoint until it changes.
    void draftActiveSurface(const std::shared_ptr<QuadSurface>& surface, bool saved = false, bool fullChannels = false);
    std::string _activeSurfaceDraft;
    SessionDrafts* _sessionDrafts = nullptr;
    bool _activeSurfaceEditing = false;
    // A blocked transform is displayed without replacing its source draft.
    bool _segmentationPreviewOnly = false;

    void restoreStoreRoutes();
    std::optional<vc::objects::AttachmentIdentity> attachedAt(const std::filesystem::path& path) const;
    CState* _objectStoreOwner = nullptr;
    std::shared_ptr<vc::objects::ObjectStoreSession> _objectStoreSession;
    std::shared_ptr<OpenedVolumes> _openedVolumes;
    std::vector<vc::objects::AttachmentIdentity> _attachedStores;
    std::map<std::string, vc::objects::AttachmentIdentity> _storeReferences;
    QString _objectStoreObservationError;
    std::shared_ptr<VolumePkg> _vpkg;
    std::shared_ptr<const vcr::catalog::RegistrationGraph> _registrationGraph;
    // The project volumes _registrationGraph was built from.
    std::string _registrationGraphVolumes;
    std::shared_ptr<Volume> _currentVolume;

    std::optional<vc::project::AnnotationVolume> _annotationVolume;
    std::map<std::string, VolumePlacement> _volumePlacements;  // by volume id
    std::optional<Rect3D> _focusBounds; // In the annotation volume, independent of pyramid level.
    bool _focusBoundsEnabled = false;
    uint64_t _focusBoundsRevision = 0;
    std::string _segmentationGrowthVolumeId;
    std::weak_ptr<QuadSurface> _activeSurface;
    std::string _activeSurfaceId;

    VCCollection* _pointCollection;
    // Keeps the volume's point collections in the store (the main state only).
    vc3d::PointCollectionSync* _pointCollectionSync = nullptr;

    // Surface/POI data (formerly in CSurfaceCollection)
    std::unordered_map<std::string, std::shared_ptr<Surface>> _surfs;
    std::unordered_map<std::string, std::unique_ptr<POI>> _pois;
    uint64_t _surfacesVersion = 0;
    int _surfaceBatchDepth = 0;
    bool _surfaceBatchChanged = false;
};
