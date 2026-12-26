#pragma once

#include <vc_object_store/objects/ObjectStoreSession.hpp>

#include "SegmentationGrowth.hpp"

#include <QFutureWatcher>
#include <QObject>
#include <QPointer>
#include <QString>
#include <QTimer>

#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

// Bounding box info for corrections annotation saving
struct CorrectionsBounds {
    cv::Vec3f worldMin{0.0f, 0.0f, 0.0f};
    cv::Vec3f worldMax{0.0f, 0.0f, 0.0f};
    cv::Rect gridRegion;  // 2D crop region on surface grid
};

class SegmentationModule;
class SegmentationWidget;
class CState;
class ViewerManager;
class SurfacePanelController;
class VolumePkg;
class Volume;
class QuadSurface;

class SegmentationGrower : public QObject
{
    Q_OBJECT

public:
    struct Context
    {
        SegmentationModule* module{nullptr};
        SegmentationWidget* widget{nullptr};
        CState* state{nullptr};
        ViewerManager* viewerManager{nullptr};
    };

    struct UiCallbacks
    {
        std::function<void(const QString&, int)> showStatus;
        std::function<void(QuadSurface*)> applySliceOrientation;
    };

    struct VolumeContext
    {
        std::shared_ptr<VolumePkg> package;
        std::shared_ptr<Volume> activeVolume;
        std::string activeVolumeId;
        std::string requestedVolumeId;
        QString normalGridPath;
    };

    SegmentationGrower(Context context,
                       UiCallbacks callbacks,
                       QObject* parent = nullptr);

    void updateContext(Context context);
    void setSurfacePanel(SurfacePanelController* panel);

    bool start(const VolumeContext& volumeContext,
               SegmentationGrowthMethod method,
               SegmentationGrowthDirection direction,
               int steps,
               bool inpaintOnly);

    bool startCopyWithNt(const VolumeContext& volumeContext);

    bool running() const { return _running; }

    // Ends a running tracer growth and keeps what it has grown. False when nothing that can be stopped is running.
    bool requestStop();

    // How a growth ended. Set only while the module announces that end (growthInProgressChanged(false)).
    struct Outcome
    {
        bool ok{false};          // grown, and not refused by the store
        bool savePending{false}; // an edit session holds it: the next autosave writes it
        QString message;         // the last status shown
    };
    const std::optional<Outcome>& outcome() const { return _outcome; }

private:
    struct ActiveRequest
    {
        VolumeContext volumeContext;
        std::shared_ptr<Volume> growthVolume;
        std::string growthVolumeId;
        std::shared_ptr<QuadSurface> segmentationSurface;
        double growthVoxelSize{0.0};
        bool usingCorrections{false};
        bool inpaintOnly{false};
        bool copyDisplacement{false};
        bool manualAddPreview{false};
        std::optional<cv::Rect> correctionsAffectedBounds;
        // For corrections annotation saving
        std::optional<CorrectionsBounds> correctionsBounds;
        // The surface's store revisions when the growth started.
        std::optional<vc::objects::PinnedObject> beforePin;
        SegmentationCorrectionsPayload corrections;
    };

    void finalize(bool ok, const QString& message, bool savePending = false);
    void onFutureFinished();

    Context _context;
    UiCallbacks _callbacks;
    QPointer<SurfacePanelController> _surfacePanel;
    bool _running{false};
    std::unique_ptr<QFutureWatcher<TracerGrowthResult>> _watcher;
    std::optional<ActiveRequest> _activeRequest;
    // Set only while a growth that can be stopped is running.
    std::shared_ptr<TracerControl> _control;
    std::optional<Outcome> _outcome;
    QTimer _progressTimer;
};
