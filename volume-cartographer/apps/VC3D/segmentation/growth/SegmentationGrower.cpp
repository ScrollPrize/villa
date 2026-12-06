#include "SegmentationGrower.hpp"
#include <vc_object_store/store/GeometryViews.hpp>
#include <vc_object_store/objects/TransactionJson.hpp>


#include "../../NeuralTraceServiceManager.hpp"
#include "../SegmentationModule.hpp"
#include "../SurfaceCorrections.hpp"
#include "../SegmentationWidget.hpp"
#include "../SurfaceGridEdit.hpp"

#include "../../CState.hpp"
#include "../../ViewerManager.hpp"
#include "../../SurfacePanelController.hpp"

#include "vc/core/types/Volume.hpp"
#include "vc/core/types/VolumePkg.hpp"
#include "vc/core/util/Surface.hpp"
#include "vc/core/util/QuadSurface.hpp"
#include "vc/core/util/InpaintSecondOpinion.hpp"
#include "vc/tracer/Tracer.hpp"
#include "../../VCSettings.hpp"
#include <QSettings>

#include <QtConcurrent/QtConcurrent>

#include <QDir>
#include <QFileInfo>
#include <QLoggingCategory>
#include <QUuid>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <optional>
#include <utility>
#include <cstdint>
#include <cctype>
#include <cstring>
#include <set>
#include <unordered_set>

#include <opencv2/core.hpp>

#include <nlohmann/json.hpp>

#include "../../SocketRequest.hpp"

Q_DECLARE_LOGGING_CATEGORY(lcSegGrowth);

const QString kCopyLatestSentinel = QStringLiteral("copy_displacement_latest");

namespace
{
// The valid grid vertex nearest `worldPos` on `surface` (stored, or a draft):
// the vertex at its nearest point, else the nearest valid one around it.
std::optional<std::pair<int, int>> locateGridIndex(QuadSurface* surface, ViewerManager* viewerManager,
                                                   const cv::Vec3f& worldPos)
{
    if (!surface || !viewerManager) {
        return std::nullopt;
    }

    const cv::Mat_<cv::Vec3f>* points = surface->rawPointsPtr();
    if (!points || points->empty()) {
        return std::nullopt;
    }

    // Anywhere on the surface.
    constexpr float kAnywhere = 1e6f;
    const auto hit = viewerManager->locate(*surface, worldPos, kAnywhere);
    if (!hit) {
        return std::nullopt;
    }
    const cv::Vec2f grid = surface->ptrToGrid(hit->ptr);

    const int rows = points->rows;
    const int cols = points->cols;
    int approxCol = std::clamp(static_cast<int>(std::lround(grid[0])), 0, cols - 1);
    int approxRow = std::clamp(static_cast<int>(std::lround(grid[1])), 0, rows - 1);

    if (!vc::geometry::validSurfacePoint((*points)(approxRow, approxCol))) {
        constexpr int kMaxRadius = 12;
        float bestDistSq = std::numeric_limits<float>::max();
        int bestRow = -1;
        int bestCol = -1;

        auto accumulateCandidate = [&](int r, int c) {
            const cv::Vec3f& candidate = (*points)(r, c);
            if (!vc::geometry::validSurfacePoint(candidate)) {
                return;
            }
            const cv::Vec3f diff = candidate - worldPos;
            const float distSq = diff.dot(diff);
            if (distSq < bestDistSq) {
                bestDistSq = distSq;
                bestRow = r;
                bestCol = c;
            }
        };

        for (int radius = 1; radius <= kMaxRadius; ++radius) {
            const int rowStart = std::max(0, approxRow - radius);
            const int rowEnd = std::min(rows - 1, approxRow + radius);
            const int colStart = std::max(0, approxCol - radius);
            const int colEnd = std::min(cols - 1, approxCol + radius);
            for (int r = rowStart; r <= rowEnd; ++r) {
                for (int c = colStart; c <= colEnd; ++c) {
                    accumulateCandidate(r, c);
                }
            }
            if (bestRow != -1) {
                approxRow = bestRow;
                approxCol = bestCol;
                break;
            }
        }

        if (bestRow == -1) {
            return std::nullopt;
        }
    }

    return std::make_pair(approxRow, approxCol);
}

std::optional<cv::Rect> computeCorrectionsAffectedBounds(QuadSurface* surface,
                                                      const SegmentationCorrectionsPayload& corrections,
                                                      ViewerManager* viewerManager)
{
    if (!surface || corrections.empty()) {
        return std::nullopt;
    }

    const cv::Mat_<cv::Vec3f>* points = surface->rawPointsPtr();
    if (!points || points->empty()) {
        return std::nullopt;
    }

    const int rows = points->rows;
    const int cols = points->cols;

    constexpr int kPaddingCells = 12;

    bool anyMapped = false;
    int unionRowStart = rows;
    int unionRowEnd = 0;
    int unionColStart = cols;
    int unionColEnd = 0;

    for (const auto& collection : corrections.collections) {
        if (collection.points.empty()) {
            continue;
        }

        int collectionMinRow = rows;
        int collectionMaxRow = -1;
        int collectionMinCol = cols;
        int collectionMaxCol = -1;

        for (const auto& colPoint : collection.points) {
            auto gridIndex = locateGridIndex(surface, viewerManager, colPoint.p);
            if (!gridIndex) {
                continue;
            }
            const auto [row, col] = *gridIndex;
            collectionMinRow = std::min(collectionMinRow, row);
            collectionMaxRow = std::max(collectionMaxRow, row);
            collectionMinCol = std::min(collectionMinCol, col);
            collectionMaxCol = std::max(collectionMaxCol, col);
        }

        if (collectionMinRow > collectionMaxRow || collectionMinCol > collectionMaxCol) {
            continue;
        }

        anyMapped = true;
        const int rowStart = std::max(0, collectionMinRow - kPaddingCells);
        const int rowEndExclusive = std::min(rows, collectionMaxRow + kPaddingCells + 1);
        const int colStart = std::max(0, collectionMinCol - kPaddingCells);
        const int colEndExclusive = std::min(cols, collectionMaxCol + kPaddingCells + 1);

        unionRowStart = std::min(unionRowStart, rowStart);
        unionRowEnd = std::max(unionRowEnd, rowEndExclusive);
        unionColStart = std::min(unionColStart, colStart);
        unionColEnd = std::max(unionColEnd, colEndExclusive);
    }

    if (!anyMapped) {
        return cv::Rect(0, 0, cols, rows);
    }

    const int width = std::max(0, unionColEnd - unionColStart);
    const int height = std::max(0, unionRowEnd - unionRowStart);
    if (width == 0 || height == 0) {
        return cv::Rect(0, 0, cols, rows);
    }

    return cv::Rect(unionColStart, unionRowStart, width, height);
}

// Compute 3D world-space bounding box from correction points (min 512^3, centered)
// Returns the world-space box and the corresponding 2D grid region
std::optional<CorrectionsBounds> computeCorrectionsBounds(
    const SegmentationCorrectionsPayload& corrections,
    QuadSurface* surface,
    float minWorldSize = 512.0f)
{
    if (!surface || corrections.empty()) {
        return std::nullopt;
    }

    const cv::Mat_<cv::Vec3f>* points = surface->rawPointsPtr();
    if (!points || points->empty()) {
        return std::nullopt;
    }

    // Find min/max of all correction point positions (3D world coords)
    cv::Vec3f worldMin(std::numeric_limits<float>::max(),
                       std::numeric_limits<float>::max(),
                       std::numeric_limits<float>::max());
    cv::Vec3f worldMax(std::numeric_limits<float>::lowest(),
                       std::numeric_limits<float>::lowest(),
                       std::numeric_limits<float>::lowest());

    bool hasPoints = false;
    for (const auto& collection : corrections.collections) {
        for (const auto& colPoint : collection.points) {
            hasPoints = true;
            worldMin[0] = std::min(worldMin[0], colPoint.p[0]);
            worldMin[1] = std::min(worldMin[1], colPoint.p[1]);
            worldMin[2] = std::min(worldMin[2], colPoint.p[2]);
            worldMax[0] = std::max(worldMax[0], colPoint.p[0]);
            worldMax[1] = std::max(worldMax[1], colPoint.p[1]);
            worldMax[2] = std::max(worldMax[2], colPoint.p[2]);
        }
    }

    if (!hasPoints) {
        return std::nullopt;
    }

    // Compute center and expand to at least minWorldSize in each dimension
    cv::Vec3f center = (worldMin + worldMax) * 0.5f;
    cv::Vec3f halfSize;
    for (int i = 0; i < 3; ++i) {
        float extent = worldMax[i] - worldMin[i];
        halfSize[i] = std::max(extent * 0.5f, minWorldSize * 0.5f);
    }

    worldMin = center - halfSize;
    worldMax = center + halfSize;

    // Find all grid cells whose 3D positions fall within this world-space box
    const int rows = points->rows;
    const int cols = points->cols;

    int gridRowMin = rows;
    int gridRowMax = -1;
    int gridColMin = cols;
    int gridColMax = -1;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const cv::Vec3f& pt = (*points)(r, c);
            if (!vc::geometry::validSurfacePoint(pt)) {
                continue;
            }

            // Check if point is within the world-space bounding box
            if (pt[0] >= worldMin[0] && pt[0] <= worldMax[0] &&
                pt[1] >= worldMin[1] && pt[1] <= worldMax[1] &&
                pt[2] >= worldMin[2] && pt[2] <= worldMax[2]) {
                gridRowMin = std::min(gridRowMin, r);
                gridRowMax = std::max(gridRowMax, r);
                gridColMin = std::min(gridColMin, c);
                gridColMax = std::max(gridColMax, c);
            }
        }
    }

    if (gridRowMin > gridRowMax || gridColMin > gridColMax) {
        // No grid cells found within bounds, return full grid
        return CorrectionsBounds{worldMin, worldMax, cv::Rect(0, 0, cols, rows)};
    }

    // Clip to surface grid bounds (already implicitly done by loop bounds)
    int width = gridColMax - gridColMin + 1;
    int height = gridRowMax - gridRowMin + 1;

    CorrectionsBounds bounds;
    bounds.worldMin = worldMin;
    bounds.worldMax = worldMax;
    bounds.gridRegion = cv::Rect(gridColMin, gridRowMin, width, height);

    return bounds;
}

void refreshSegmentationViewers(ViewerManager* manager)
{
    if (!manager) {
        return;
    }

    manager->forEachBaseViewer([](VolumeViewerBase* viewer) {
        if (!viewer) {
            return;
        }

        if (viewer->surfName() == "segmentation") {
            viewer->invalidateVis();
            viewer->renderVisible();
        }
    });
}
struct CopyDisplacementJob
{
    QString socketPath;
    // The input surface, read at its numbered version (in generation) from
    // the store file the service shares with this session; the outputs are
    // new surfaces there.
    QString store;
    std::string surfaceUuid, volumeUuid;
    vc::objects::ObjectVersion surfaceReference;
    QString volumeZarrPath;
    int volumeScale{0};
    QString checkpointPath;
    TtaMode ttaMode{TtaMode::Mirror};
    QString ttaMergeMethod{QStringLiteral("vector_geomedian")};
    double ttaOutlierDropThresh{1.25};
    nlohmann::json customParams;
};

nlohmann::json sendSocketJsonRequest(const QString& socketPath, const nlohmann::json& request)
{
    return nlohmann::json::parse(vc3d::socketRequestLine(
        socketPath.toStdString(), request.dump(), 300, "displacement copy"));  // 5 minute timeout
}

TracerGrowthResult runCopyDisplacementGrowth(const CopyDisplacementJob& job)
{
    TracerGrowthResult result;

    nlohmann::json request = nlohmann::json::object();
    request["request_type"] = "displacement_copy_grow";
    request["store"] = job.store.toStdString();
    request["surface_uuid"] = job.surfaceUuid;
    request["surface_reference"] = nlohmann::json::parse(vc::objects::objectVersionToJson(job.surfaceReference));
    request["volume_uuid"] = job.volumeUuid;
    request["volume_path"] = job.volumeZarrPath.toStdString();
    request["volume_scale"] = std::max(0, job.volumeScale);
    request["checkpoint_path"] = job.checkpointPath.toStdString();
    request["tta_merge_method"] = job.ttaMergeMethod.toStdString();
    request["tta_outlier_drop_thresh"] = job.ttaOutlierDropThresh;

    switch (job.ttaMode) {
    case TtaMode::Rotate3:
        request["tta"] = true;
        request["tta_transform"] = "rotate3";
        break;
    case TtaMode::None:
        request["tta"] = false;
        break;
    case TtaMode::Mirror:
    default:
        request["tta"] = true;
        request["tta_transform"] = "mirror";
        break;
    }

    if (!job.customParams.is_null()) {
        if (job.customParams.contains("copy_args") && job.customParams["copy_args"].is_object()) {
            request["copy_args"] = job.customParams["copy_args"];
        }
        if (job.customParams.contains("copy_overrides") && job.customParams["copy_overrides"].is_object()) {
            request["overrides"] = job.customParams["copy_overrides"];
        }
    }

    nlohmann::json response;
    try {
        response = sendSocketJsonRequest(job.socketPath, request);
    } catch (const std::exception& ex) {
        result.error = QStringLiteral("Displacement copy request failed: %1").arg(ex.what());
        return result;
    }

    if (response.contains("error")) {
        QString serviceError;
        if (response["error"].is_string()) {
            serviceError = QString::fromStdString(response["error"].get<std::string>());
        } else {
            serviceError = QString::fromStdString(response["error"].dump());
        }
        result.error = QStringLiteral("Displacement copy service error: %1").arg(serviceError);
        return result;
    }

    if (!response.contains("output_surfaces") || !response["output_surfaces"].is_object()) {
        result.error = QStringLiteral("Displacement copy response missing output_surfaces.");
        return result;
    }

    const auto& outputs = response["output_surfaces"];
    if (!outputs.contains("front") || !outputs["front"].is_string()) {
        result.error = QStringLiteral("Displacement copy response missing front output.");
        return result;
    }
    if (!outputs.contains("back") || !outputs["back"].is_string()) {
        result.error = QStringLiteral("Displacement copy response missing back output.");
        return result;
    }

    result.createdSurfaces = {outputs["front"].get<std::string>(), outputs["back"].get<std::string>()};
    result.statusMessage = QStringLiteral("Displacement copy completed");
    return result;
}
} // namespace

SegmentationGrower::SegmentationGrower(Context context,
                                       UiCallbacks callbacks,
                                       QObject* parent)
    : QObject(parent)
    , _context(std::move(context))
    , _callbacks(std::move(callbacks))
{
}

void SegmentationGrower::updateContext(Context context)
{
    _context = std::move(context);
}

void SegmentationGrower::setSurfacePanel(SurfacePanelController* panel)
{
    _surfacePanel = panel;
}

bool SegmentationGrower::start(const VolumeContext& volumeContext,
                               SegmentationGrowthMethod method,
                               SegmentationGrowthDirection direction,
                               int steps,
                               bool inpaintOnly)
{
    auto showStatus = [&](const QString& text, int timeout) {
        if (_callbacks.showStatus) {
            _callbacks.showStatus(text, timeout);
        }
    };

    if (_running) {
        qCInfo(lcSegGrowth) << "Rejecting growth because another operation is running";
        showStatus(tr("A surface growth operation is already running."), kStatusMedium);
        return false;
    }

    if (!_context.module || !_context.widget || !_context.state) {
        showStatus(tr("Segmentation growth is unavailable."), kStatusLong);
        return false;
    }

    auto segmentationSurface = std::dynamic_pointer_cast<QuadSurface>(_context.state->surface("segmentation"));
    if (!segmentationSurface) {
        qCInfo(lcSegGrowth) << "Rejecting growth because segmentation surface is missing";
        showStatus(tr("Segmentation surface is not available."), kStatusMedium);
        return false;
    }

    ensureGenerationsChannel(segmentationSurface.get());

    std::shared_ptr<Volume> growthVolume;
    std::string growthVolumeId = volumeContext.requestedVolumeId;

    if (volumeContext.package && !volumeContext.requestedVolumeId.empty()) {
        try {
            growthVolume = volumeContext.package->volume(volumeContext.requestedVolumeId);
        } catch (const std::out_of_range&) {
            growthVolume.reset();
        }
    }

    if (!growthVolume) {
        growthVolume = volumeContext.activeVolume;
        growthVolumeId = volumeContext.activeVolumeId;
    }

    if (!growthVolume) {
        qCInfo(lcSegGrowth) << "Rejecting growth because no usable volume is available";
        showStatus(tr("No volume available for growth."), kStatusMedium);
        return false;
    }

    if (!volumeContext.requestedVolumeId.empty() &&
        volumeContext.requestedVolumeId != growthVolumeId) {
        showStatus(tr("Selected growth volume unavailable; using the active volume instead."), kStatusMedium);
    }

    SegmentationCorrectionsPayload corrections = _context.module->buildCorrectionsPayload();
    const bool hasCorrections = !corrections.empty();
    const bool usingCorrections = method == SegmentationGrowthMethod::Corrections && hasCorrections;

    if (method == SegmentationGrowthMethod::Corrections && !hasCorrections) {
        qCInfo(lcSegGrowth) << "Corrections growth requested without correction points; continuing with tracer behavior.";
    }

    if (usingCorrections) {
        qCInfo(lcSegGrowth) << "Including" << corrections.collections.size() << "correction set(s)";
    }

    if (_context.module->growthInProgress()) {
        showStatus(tr("Surface growth already in progress"), kStatusMedium);
        return false;
    }

    const bool allowZeroSteps = inpaintOnly || method == SegmentationGrowthMethod::Corrections;
    int sanitizedSteps = allowZeroSteps ? std::max(0, steps) : std::max(1, steps);
    if (usingCorrections) {
        // Correction-guided tracer should not advance additional steps.
        sanitizedSteps = 0;
    }

    const SegmentationGrowthDirection effectiveDirection = inpaintOnly
        ? SegmentationGrowthDirection::All
        : direction;

    SegmentationGrowthRequest request;
    request.method = method;
    request.direction = effectiveDirection;
    request.steps = sanitizedSteps;
    request.inpaintOnly = inpaintOnly;
    if (method == SegmentationGrowthMethod::Tracer && _context.module) {
        request.allowedGrowthMask = _context.module->takePendingManualAddTracerMask();
        if (!request.allowedGrowthMask.empty()) {
            qCInfo(lcSegGrowth) << "Manual Add tracer growth mask cells"
                                << cv::countNonZero(request.allowedGrowthMask);
            request.manualAddPreview = _context.module->manualAddMode();
        }
    }

    if (inpaintOnly) {
        // Consume any pending overrides; inpainting ignores directional constraints.
        const auto pendingOverride = _context.module->takeShortcutDirectionOverride();
        if (pendingOverride) {
            qCInfo(lcSegGrowth) << "Ignoring direction override for inpaint request.";
        }
        request.allowedDirections = {SegmentationGrowthDirection::All};
    } else {
        if (auto overrideDirs = _context.module->takeShortcutDirectionOverride()) {
            request.allowedDirections = std::move(*overrideDirs);
        }
        if (request.allowedDirections.empty()) {
            request.allowedDirections = _context.widget->allowedGrowthDirections();
            if (request.allowedDirections.empty()) {
                request.allowedDirections = {
                    SegmentationGrowthDirection::Up,
                    SegmentationGrowthDirection::Down,
                    SegmentationGrowthDirection::Left,
                    SegmentationGrowthDirection::Right
                };
            }
        }
    }


    if (!_context.widget->customParamsValid()) {
        const QString errorText = _context.widget->customParamsError();
        const QString message = errorText.isEmpty()
            ? tr("Custom params JSON is invalid. Fix the contents and try again.")
            : tr("Custom params JSON is invalid: %1").arg(errorText);
        showStatus(message, kStatusLong);
        return false;
    }
    {
        auto customParams = _context.widget->customParamsJson();
        if (!customParams.is_null()) {
            request.customParams = std::move(customParams);
        }
    }
    if (method == SegmentationGrowthMethod::Tracer || method == SegmentationGrowthMethod::Corrections) {
        if (request.customParams.is_null()) {
            request.customParams = nlohmann::json::object();
        }
        const int growthScale = std::clamp(_context.widget->growthScale(), 0, 5);
        if (!request.customParams.contains("growth_scale")) {
            request.customParams["growth_scale"] = growthScale;
        }
        if (!request.customParams.contains("normal_grid_level") &&
            !request.customParams.contains("normal_grid_scale")) {
            request.customParams["normal_grid_level"] = growthScale;
        }
    }
    const bool neuralTracerEnabled = _context.widget->neuralTracerEnabled();
    // Heatmap neural tracer integration - pass neural_socket when enabled, GrowPatch will use it as needed
    if (neuralTracerEnabled && !inpaintOnly) {
        const QString checkpointPath = _context.widget->neuralCheckpointPath();
        const QString pythonPath = _context.widget->neuralPythonPath();
        const QString volumeZarr = _context.widget->volumeZarrPath();
        const int volumeScale = _context.widget->neuralVolumeScale();
        const int batchSize = _context.widget->neuralBatchSize();

        if (checkpointPath.isEmpty()) {
            showStatus(tr("Neural tracer enabled but no checkpoint path specified."), kStatusLong);
            return false;
        }
        if (volumeZarr.isEmpty()) {
            showStatus(tr("Neural tracer enabled but no volume zarr path available."), kStatusLong);
            return false;
        }

        auto& serviceManager = NeuralTraceServiceManager::instance();
        showStatus(tr("Starting neural trace service..."), kStatusLong);

        if (!serviceManager.ensureServiceRunning(checkpointPath, volumeZarr, volumeScale, pythonPath)) {
            const QString error = serviceManager.lastError();
            showStatus(tr("Failed to start neural trace service: %1").arg(error), kStatusLong);
            return false;
        }

        const QString socketPath = serviceManager.socketPath();
        if (socketPath.isEmpty()) {
            showStatus(tr("Neural trace service is running but socket path is unavailable."), kStatusLong);
            return false;
        }

        // Add neural socket parameters to custom params
        if (request.customParams.is_null()) {
            request.customParams = nlohmann::json::object();
        }
        request.customParams["neural_socket"] = socketPath.toStdString();
        request.customParams["neural_batch_size"] = batchSize;

        qCInfo(lcSegGrowth) << "Neural tracer enabled:"
                            << "socket" << socketPath
                            << "batch_size" << batchSize;
    }

    request.corrections = corrections;
    if (method == SegmentationGrowthMethod::Corrections) {
        if (auto zRange = _context.module->correctionsZRange()) {
            request.correctionsZRange = zRange;
        }
    }

    std::optional<cv::Rect> correctionAffectedBounds;
    if (usingCorrections) {
        correctionAffectedBounds = computeCorrectionsAffectedBounds(segmentationSurface.get(),
                                                                    corrections,
                                                                    _context.viewerManager);
        if (correctionAffectedBounds) {
            const int rowEnd = correctionAffectedBounds->y + correctionAffectedBounds->height;
            const int colEnd = correctionAffectedBounds->x + correctionAffectedBounds->width;
            qCInfo(lcSegGrowth) << "Computed correction affected bounds:"
                                << "rows" << correctionAffectedBounds->y << "to" << rowEnd
                                << "cols" << correctionAffectedBounds->x << "to" << colEnd;
        } else {
            qCInfo(lcSegGrowth) << "Unable to compute correction affected bounds; falling back to full surface rebuild.";
        }
    }

    TracerGrowthContext ctx;
    ctx.resumeSurface = segmentationSurface.get();
    ctx.volume = growthVolume.get();
    ctx.voxelSize = growthVolume->voxelSize();
    ctx.normalGridPath = volumeContext.normalGridPath;
    ctx.allowedGrowthMask = request.allowedGrowthMask;

    ctx.growthVolumeId = growthVolumeId;

    if (method == SegmentationGrowthMethod::Corrections) {
        if (usingCorrections) {
            showStatus(tr("Applying correction-guided tracer growth..."), kStatusMedium);
        } else {
            showStatus(tr("No correction points provided; running tracer growth..."), kStatusMedium);
        }
    } else {
        const QString status = inpaintOnly
            ? tr("Running tracer inpainting...")
            : tr("Running tracer-based surface growth...");
        showStatus(status, kStatusMedium);
    }

    qCInfo(lcSegGrowth) << "Segmentation growth requested"
                        << segmentationGrowthMethodToString(method)
                        << segmentationGrowthDirectionToString(effectiveDirection)
                        << "steps" << sanitizedSteps
                        << "inpaintOnly" << inpaintOnly;
    qCInfo(lcSegGrowth) << "Growth volume ID" << QString::fromStdString(growthVolumeId);
    qCInfo(lcSegGrowth) << "Starting tracer growth";

    _running = true;
    _context.module->setGrowthInProgress(true);

    ActiveRequest pending;
    pending.volumeContext = volumeContext;
    pending.growthVolume = growthVolume;
    pending.growthVolumeId = growthVolumeId;
    pending.segmentationSurface = segmentationSurface;
    pending.growthVoxelSize = growthVolume->voxelSize();
    pending.usingCorrections = usingCorrections;
    pending.inpaintOnly = inpaintOnly;
    pending.correctionsAffectedBounds = correctionAffectedBounds;
    pending.manualAddPreview = request.manualAddPreview;

    // Compute corrections bounds and snapshot "before" surface for annotation saving
    if (usingCorrections) {
        pending.corrections = corrections;
        auto bounds = computeCorrectionsBounds(corrections, segmentationSurface.get());
        if (bounds) {
            pending.correctionsBounds = bounds;
            pending.beforePin = _context.module ? _context.module->storePin(segmentationSurface.get()) : std::nullopt;
        }
    }

    _activeRequest = std::move(pending);

    auto future = QtConcurrent::run([request, ctx]() {
        try {
            return runTracerGrowth(request, ctx);
        } catch (const std::exception& e) {
            qCWarning(lcSegGrowth) << "Tracer growth worker failed:" << e.what();
            TracerGrowthResult result;
            result.error = QStringLiteral("Tracer growth failed: %1").arg(e.what());
            return result;
        } catch (...) {
            qCWarning(lcSegGrowth) << "Tracer growth worker failed with an unknown exception";
            TracerGrowthResult result;
            result.error = QStringLiteral("Tracer growth failed with an unknown exception");
            return result;
        }
    });
    _watcher = std::make_unique<QFutureWatcher<TracerGrowthResult>>(this);
    connect(_watcher.get(), &QFutureWatcher<TracerGrowthResult>::finished,
            this, &SegmentationGrower::onFutureFinished);
    _watcher->setFuture(future);

    return true;
}

void SegmentationGrower::finalize(bool ok)
{
    if (_context.module) {
        _context.module->setGrowthInProgress(false);
    }
    _running = false;
    _activeRequest.reset();
}

bool SegmentationGrower::startCopyWithNt(const VolumeContext& volumeContext)
{
    auto showStatus = [&](const QString& text, int timeout) {
        if (_callbacks.showStatus) {
            _callbacks.showStatus(text, timeout);
        }
    };

    if (_running) {
        showStatus(tr("A surface growth operation is already running."), kStatusMedium);
        return false;
    }
    if (!_context.module || !_context.widget || !_context.state) {
        showStatus(tr("Segmentation growth is unavailable."), kStatusLong);
        return false;
    }
    if (!_context.widget->neuralTracerEnabled()) {
        showStatus(tr("Enable neural tracer before using Copy with NT."), kStatusLong);
        return false;
    }
    if (_context.widget->neuralModelType() != NeuralTracerModelType::DisplacementCopy) {
        showStatus(tr("Select 'Displacement Copy' model type to use Copy with NT."), kStatusLong);
        return false;
    }
    if (!_context.widget->customParamsValid()) {
        const QString errorText = _context.widget->customParamsError();
        const QString message = errorText.isEmpty()
            ? tr("Custom params JSON is invalid. Fix the contents and try again.")
            : tr("Custom params JSON is invalid: %1").arg(errorText);
        showStatus(message, kStatusLong);
        return false;
    }

    auto segmentationSurface = std::dynamic_pointer_cast<QuadSurface>(_context.state->surface("segmentation"));
    if (!segmentationSurface) {
        showStatus(tr("Segmentation surface is not available."), kStatusMedium);
        return false;
    }

    std::shared_ptr<Volume> growthVolume;
    std::string growthVolumeId = volumeContext.requestedVolumeId;
    if (volumeContext.package && !volumeContext.requestedVolumeId.empty()) {
        try {
            growthVolume = volumeContext.package->volume(volumeContext.requestedVolumeId);
        } catch (const std::out_of_range&) {
            growthVolume.reset();
        }
    }
    if (!growthVolume) {
        growthVolume = volumeContext.activeVolume;
        growthVolumeId = volumeContext.activeVolumeId;
    }
    if (!growthVolume) {
        showStatus(tr("No volume available for growth."), kStatusMedium);
        return false;
    }

    const QString copyCheckpointPath = _context.widget->copyCheckpointPath().trimmed();
    const QString pythonPath = _context.widget->neuralPythonPath();
    const QString volumeZarr = _context.widget->volumeZarrPath().trimmed();
    const int volumeScale = _context.widget->neuralVolumeScale();
    const TtaMode ttaMode = _context.widget->ttaMode();
    const QString ttaMergeMethod = _context.widget->ttaMergeMethod().trimmed();
    const double ttaOutlierDropThresh = _context.widget->ttaOutlierDropThresh();
    const bool usingCopyLatestPreset = copyCheckpointPath == kCopyLatestSentinel;

    if (copyCheckpointPath.isEmpty()) {
        showStatus(tr("Displacement copy requires a checkpoint path."), kStatusLong);
        return false;
    }
    if (!usingCopyLatestPreset &&
        (!QFileInfo::exists(copyCheckpointPath) || !QFileInfo(copyCheckpointPath).isFile())) {
        showStatus(tr("Copy checkpoint does not exist: %1").arg(copyCheckpointPath), kStatusLong);
        return false;
    }
    if (volumeZarr.isEmpty()) {
        showStatus(tr("Displacement copy requires a volume zarr path."), kStatusLong);
        return false;
    }

    auto& serviceManager = NeuralTraceServiceManager::instance();
    showStatus(tr("Starting neural trace service for displacement copy..."), kStatusLong);
    if (!serviceManager.ensureServiceRunning(copyCheckpointPath, volumeZarr, volumeScale, pythonPath)) {
        const QString error = serviceManager.lastError();
        showStatus(tr("Failed to start neural trace service: %1").arg(error), kStatusLong);
        return false;
    }

    const QString socketPath = serviceManager.socketPath();
    if (socketPath.isEmpty()) {
        showStatus(tr("Neural trace service is running but socket path is unavailable."), kStatusLong);
        return false;
    }

    // The service reads the stored surface: publish unsaved edits first, then
    // pin the revision on screen. Its outputs are new surfaces in the same store.
    auto* catalog = _surfacePanel ? _surfacePanel->catalog() : nullptr;
    if (!catalog || !catalog->attachment() || !catalog->volume()) {
        showStatus(tr("Displacement copy needs an attached object store and an open volume."), kStatusLong);
        return false;
    }
    const auto autosave = _context.module->autosaveStatus();
    if ((autosave.pending || autosave.saveInProgress) && !_context.module->saveSurface(segmentationSurface.get())) {
        showStatus(tr("Save the surface's edits before using Copy with NT."), kStatusLong);
        return false;
    }
    const auto pin = _context.module->storePin(segmentationSurface.get());
    const auto* row = catalog->row(segmentationSurface->id);
    if (!pin || !pin->stored() || !pin->geometryRevision || !row || !row->bound()) {
        showStatus(tr("Copy with NT needs a surface of the writable object store that opens in the current volume."),
                   kStatusLong);
        return false;
    }
    SurfaceCatalog::ToolStore toolStore;
    try {
        toolStore = catalog->toolStore();
    } catch (const std::exception& error) {
        showStatus(QString::fromUtf8(error.what()), kStatusLong);
        return false;
    }

    nlohmann::json customParams = _context.widget->customParamsJson();

    CopyDisplacementJob copyJob;
    copyJob.socketPath = socketPath;
    copyJob.store = QString::fromStdString(toolStore.store.string());
    copyJob.surfaceUuid = pin->reference().objectUuid;
    copyJob.surfaceReference = pin->reference();
    // The service works in level-0 voxels of the zarr it is given, not in the
    // open volume's working level: the store volume's own voxels.
    copyJob.volumeUuid = toolStore.volume.volume;
    copyJob.volumeZarrPath = volumeZarr;
    copyJob.volumeScale = volumeScale;
    copyJob.checkpointPath = copyCheckpointPath;
    copyJob.ttaMode = ttaMode;
    copyJob.ttaMergeMethod = ttaMergeMethod.isEmpty()
        ? QStringLiteral("vector_geomedian")
        : ttaMergeMethod;
    copyJob.ttaOutlierDropThresh = std::max(0.01, ttaOutlierDropThresh);
    copyJob.customParams = customParams;

    _running = true;
    _context.module->setGrowthInProgress(true);

    ActiveRequest pending;
    pending.volumeContext = volumeContext;
    pending.growthVolume = growthVolume;
    pending.growthVolumeId = growthVolumeId;
    pending.segmentationSurface = segmentationSurface;
    pending.growthVoxelSize = growthVolume->voxelSize();
    pending.usingCorrections = false;
    pending.inpaintOnly = false;
    pending.copyDisplacement = true;
    _activeRequest = std::move(pending);

    showStatus(tr("Running displacement copy (creating front/back segments)..."), kStatusMedium);

    auto future = QtConcurrent::run([copyJob]() {
        try {
            return runCopyDisplacementGrowth(copyJob);
        } catch (const std::exception& e) {
            qCWarning(lcSegGrowth) << "Copy displacement worker failed:" << e.what();
            TracerGrowthResult result;
            result.error = QStringLiteral("Copy displacement failed: %1").arg(e.what());
            return result;
        } catch (...) {
            qCWarning(lcSegGrowth) << "Copy displacement worker failed with an unknown exception";
            TracerGrowthResult result;
            result.error = QStringLiteral("Copy displacement failed with an unknown exception");
            return result;
        }
    });
    _watcher = std::make_unique<QFutureWatcher<TracerGrowthResult>>(this);
    connect(_watcher.get(), &QFutureWatcher<TracerGrowthResult>::finished,
            this, &SegmentationGrower::onFutureFinished);
    _watcher->setFuture(future);

    return true;
}

void SegmentationGrower::onFutureFinished()
{
    if (!_watcher) {
        finalize(false);
        return;
    }

    const TracerGrowthResult result = _watcher->result();
    _watcher.reset();

    if (!_activeRequest) {
        finalize(false);
        return;
    }

    auto showStatus = [&](const QString& text, int timeout) {
        if (_callbacks.showStatus) {
            _callbacks.showStatus(text, timeout);
        }
    };

    ActiveRequest request = std::move(*_activeRequest);
    _activeRequest.reset();

    if (!result.error.isEmpty()) {
        qCInfo(lcSegGrowth) << "Tracer growth error" << result.error;
        showStatus(result.error, kStatusLong);
        finalize(false);
        return;
    }

    if (request.copyDisplacement) {
        // The service created the surfaces; they reach the panel through commit events.
        if (result.createdSurfaces.size() != 2) {
            showStatus(tr("Displacement copy did not produce front/back outputs."), kStatusLong);
            finalize(false);
            return;
        }
        showStatus(tr("Displacement copy created surfaces %1 (front) and %2 (back).")
                       .arg(QString::fromStdString(result.createdSurfaces[0]),
                            QString::fromStdString(result.createdSurfaces[1])),
                   kStatusLong);
        finalize(true);
        return;
    }

    if (!result.surface) {
        qCInfo(lcSegGrowth) << "Tracer growth returned null surface";
        showStatus(tr("Tracer growth did not return a surface."), kStatusMedium);
        finalize(false);
        return;
    }

    if (request.manualAddPreview) {
        const bool ok = _context.module && _context.module->applyManualAddTracerPreview(result.surface);
        delete result.surface;
        showStatus(ok
                       ? tr("Manual Add tracer preview updated.")
                       : tr("Manual Add tracer preview update failed."),
                   ok ? kStatusShort : kStatusLong);
        finalize(ok);
        return;
    }

    // Tracer inpaint's count of filled cells and of fills the scan does not
    // back, for the status line.
    std::optional<std::pair<int, int>> inpaintSupportSummary;
    QString inpaintSupportWithheld;
    if (request.inpaintOnly && result.surface->meta.is_object() &&
        result.surface->meta.contains("inpaint_support") &&
        result.surface->meta["inpaint_support"].is_object() &&
        result.surface->meta["inpaint_support"].value("status", std::string()) == "not_scored") {
        inpaintSupportWithheld = QString::fromStdString(
            result.surface->meta["inpaint_support"].value("reason", std::string("unknown reason")));
    }
    if (request.inpaintOnly && result.surface->meta.is_object() &&
        result.surface->meta.contains("inpaint_support") &&
        result.surface->meta["inpaint_support"].is_object() &&
        result.surface->meta["inpaint_support"].contains("filled_cells")) {
        const auto& support = result.surface->meta["inpaint_support"];
        inpaintSupportSummary = std::make_pair(support.value("filled_cells", 0),
                                               support.value("unsupported_cells", 0));
    }

    std::vector<std::shared_ptr<QuadSurface>> surfacesToUpdate;
    surfacesToUpdate.reserve(3);
    auto appendUniqueSurface = [&](const std::shared_ptr<QuadSurface>& surface) {
        if (!surface) {
            return;
        }
        if (std::find(surfacesToUpdate.begin(), surfacesToUpdate.end(), surface) == surfacesToUpdate.end()) {
            surfacesToUpdate.push_back(surface);
        }
    };

    appendUniqueSurface(request.segmentationSurface);
    if (_context.module && _context.module->hasActiveSession()) {
        appendUniqueSurface(_context.module->activeBaseSurfaceShared());
    }

    QuadSurface* primarySurface = surfacesToUpdate.empty() ? nullptr : surfacesToUpdate.front().get();
    cv::Mat_<cv::Vec3f>* primaryPoints = primarySurface ? primarySurface->rawPointsPtr() : nullptr;
    cv::Mat_<cv::Vec3f>* resultPoints = result.surface->rawPointsPtr();

    if (primarySurface && primaryPoints && resultPoints) {
        if (primaryPoints->size() != resultPoints->size()) {
            qCInfo(lcSegGrowth) << "Surface size changed:" << primaryPoints->cols << "x" << primaryPoints->rows
                                << "->" << resultPoints->cols << "x" << resultPoints->rows;
        }
    }

    if (primarySurface && primaryPoints && resultPoints) {
        if (request.inpaintOnly && _context.module && _context.module->hasActiveSession()) {
            auto* base = _context.module->activeBaseSurface();
            if (base && base->rawPointsPtr()->size() == resultPoints->size())
                (void)_context.module->captureSurfaceUndoSnapshot();
        }
        std::swap(*primaryPoints, *resultPoints);
        primarySurface->invalidateCache();
    } else if (primarySurface && primaryPoints) {
        result.surface->rawPoints().copyTo(*primaryPoints);
        primarySurface->invalidateCache();
    }

    for (const auto& targetSurfacePtr : surfacesToUpdate) {
        QuadSurface* targetSurface = targetSurfacePtr.get();
        if (!targetSurface) {
            continue;
        }

        if (targetSurface != primarySurface) {
            if (auto* destPoints = targetSurface->rawPointsPtr()) {
                if (primaryPoints) {
                    primaryPoints->copyTo(*destPoints);
                } else if (resultPoints) {
                    resultPoints->copyTo(*destPoints);
                } else {
                    result.surface->rawPoints().copyTo(*destPoints);
                }
            }
            targetSurface->invalidateCache();
        }

        // Also installs or clears tracer inpaint's support flags and summary.
        segmentation::applyGrowthChannels(*targetSurface, *result.surface);
    }

    QuadSurface* surfaceToPersist = nullptr;
    const bool sessionActive = _context.module && _context.module->hasActiveSession();
    if (sessionActive) {
        surfaceToPersist = _context.module->activeBaseSurface();
    }
    if (!surfaceToPersist) {
        surfaceToPersist = request.segmentationSurface.get();
    }

    // The grid (and its validity) changed: an edit's draft follows it; without
    // an edit the grown surface is saved below.
    if (sessionActive) {
        _context.module->publishEditDraft();
    }

    if (!sessionActive) {
        if (surfaceToPersist && _context.module) {
            if (!_context.module->saveSurface(surfaceToPersist)) {
                showStatus(tr("Failed to save the grown segmentation to the object store."), kStatusLong);
            }
        }
    } else if (_context.module) {
        _context.module->requestAutosaveFromGrowth();
    }

    std::vector<std::pair<VolumeViewerBase*, bool>> resetDefaults;
    if (_context.viewerManager) {
        ViewerManager* manager = _context.viewerManager;
        manager->forEachBaseViewer([manager, &resetDefaults](VolumeViewerBase* viewer) {
            if (!viewer || viewer->surfName() != "segmentation") {
                return;
            }
            const bool defaultReset = manager->resetDefaultFor(viewer);
            resetDefaults.emplace_back(viewer, defaultReset);
            viewer->setResetViewOnSurfaceChange(false);
        });
    }

    if (_context.state) {
        _context.state->setSurface("segmentation", request.segmentationSurface, false, true);
    }

    if (!resetDefaults.empty()) {
        const bool editingActive = _context.module && _context.module->editingEnabled();
        for (auto& entry : resetDefaults) {
            auto* viewer = entry.first;
            if (!viewer) {
                continue;
            }
            if (editingActive) {
                viewer->setResetViewOnSurfaceChange(false);
            } else {
                viewer->setResetViewOnSurfaceChange(entry.second);
            }
        }
    }

    if (sessionActive && _context.module) {
        _context.module->markNextHandlesFromGrowth();
        bool appliedIncremental = false;
        if (request.correctionsAffectedBounds) {
            appliedIncremental = _context.module->applySurfaceUpdateFromGrowth(*request.correctionsAffectedBounds);
        }
        if (!appliedIncremental) {
            qCInfo(lcSegGrowth) << "Refreshing active segmentation session after tracer growth";
            _context.module->refreshSessionFromSurface(surfaceToPersist);
        }
    }

    QuadSurface* currentSegSurface = nullptr;
    std::shared_ptr<Surface> currentSegSurfaceHolder;  // Keep surface alive during this scope
    if (_context.state) {
        currentSegSurfaceHolder = _context.state->surface("segmentation");
        currentSegSurface = dynamic_cast<QuadSurface*>(currentSegSurfaceHolder.get());
    }
    if (!currentSegSurface) {
        currentSegSurface = request.segmentationSurface.get();
    }


    if (_callbacks.applySliceOrientation) {
        _callbacks.applySliceOrientation(currentSegSurface);
    }

    refreshSegmentationViewers(_context.viewerManager);

    bool correctionsSaved = true;
    // Keep the growth's corrections with the revisions before and after it.
    auto* annotated = primarySurface ? primarySurface : request.segmentationSurface.get();
    if (request.usingCorrections && request.beforePin && request.correctionsBounds && _context.module && annotated &&
        _context.state && _context.state->currentVolume() && _context.module->saveSurface(annotated)) {
        if (const auto afterPin = _context.module->storePin(annotated)) {
            vc3d::corrections::GrowthAnnotation annotation;
            annotation.surfaceUuid = afterPin->reference().objectUuid;
            annotation.beforeGeometry = request.beforePin->geometryRevision.value_or("");
            annotation.afterGeometry = afterPin->geometryRevision.value_or("");
            annotation.volumeUsed = request.growthVolumeId;
            const auto& bounds = *request.correctionsBounds;
            annotation.gridRegion = {bounds.gridRegion.x, bounds.gridRegion.y, bounds.gridRegion.width, bounds.gridRegion.height};
            annotation.boundsMin = {bounds.worldMin[0], bounds.worldMin[1], bounds.worldMin[2]};
            annotation.boundsMax = {bounds.worldMax[0], bounds.worldMax[1], bounds.worldMax[2]};
            for (const auto& collection : request.corrections.collections)
                for (const auto& point : collection.points)
                    annotation.points.push_back({collection.id, point.id, collection.name,
                                                 {point.p[0], point.p[1], point.p[2]}, int64_t(point.creation_time)});
            try {
                _context.module->saveGrowthAnnotation(annotation);
            } catch (const std::exception& ex) {
                correctionsSaved = false;
                qCWarning(lcSegGrowth) << "Failed to save the corrections annotation:" << ex.what();
            }
        }
    }

    // Apply grid offset to correction anchors (for surface growth remapping)
    // and save immediately to persist updated positions
    if (result.surface && !result.surface->meta.is_null() && _context.module) {
        if (result.surface->meta.contains("grid_offset") &&
            result.surface->meta["grid_offset"].is_array() &&
            result.surface->meta["grid_offset"].size() == 2) {
            float offsetX = result.surface->meta["grid_offset"][static_cast<size_t>(0)].get<float>();
            float offsetY = result.surface->meta["grid_offset"][static_cast<size_t>(1)].get<float>();
            if (offsetX != 0.0f || offsetY != 0.0f) {
                _context.module->applyCorrectionAnchorOffset(offsetX, offsetY);
                // The anchors moved with the grown grid.
                correctionsSaved = _context.module->saveCorrections() && correctionsSaved;
            }
        }
    }

    if (request.usingCorrections && _context.module && correctionsSaved) {
        _context.module->clearPendingCorrections();
    }

    qCInfo(lcSegGrowth) << "Tracer growth completed successfully";
    delete result.surface;

    QString message;
    if (!correctionsSaved) {
        message = tr("Growth completed, but corrections were not saved; pending corrections were kept.");
    } else if (inpaintSupportSummary) {
        // Ahead of the worker's generic message, which every tracer run sets.
        const auto [filled, unsupported] = *inpaintSupportSummary;
        message = tr("Tracer inpainting complete: %1 cells filled, %2 not backed by the scan (review those).")
                      .arg(filled).arg(unsupported);
    } else if (!inpaintSupportWithheld.isEmpty()) {
        message = tr("Tracer inpainting complete; support flags not computed: %1.").arg(inpaintSupportWithheld);
    } else if (!result.statusMessage.isEmpty()) {
        message = result.statusMessage;
    } else if (request.usingCorrections) {
        message = tr("Corrections applied; tracer growth complete.");
    } else if (request.inpaintOnly) {
        message = tr("Tracer inpainting complete.");
    } else {
        message = tr("Tracer growth complete.");
    }
    showStatus(message, kStatusLong);

    if (request.inpaintOnly && inpaintSupportSummary && request.segmentationSurface) {
        // The flags as they sit on the updated surface: they mark the filled cells.
        cv::Mat flags;
        try {
            flags = request.segmentationSurface->channel(INPAINT_SUPPORT_CHANNEL, SURF_CHANNEL_NORESIZE);
        } catch (const std::exception&) {
        }
        if (!flags.empty()) {
            startSecondOpinion(request.segmentationSurface, flags);
        }
    }

    finalize(true);
}

namespace {
// The surface-prediction volume the second opinion reads (a local path or s3:// / https://
// zarr): VC3D_SECOND_OPINION_PREDICTION, else the setting segmentation/second_opinion_prediction.
QString secondOpinionPrediction()
{
    const QString env = qEnvironmentVariable("VC3D_SECOND_OPINION_PREDICTION");
    if (!env.isEmpty()) {
        return env;
    }
    const QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
    return settings.value(QStringLiteral("segmentation/second_opinion_prediction")).toString();
}

// The CT volume of the same scan, for the drift check (has a fill climbed onto a
// neighbouring sheet?): VC3D_SECOND_OPINION_CT, else segmentation/second_opinion_ct.
// Empty: the drift check is not run.
QString secondOpinionCt()
{
    const QString env = qEnvironmentVariable("VC3D_SECOND_OPINION_CT");
    if (!env.isEmpty()) {
        return env;
    }
    const QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
    return settings.value(QStringLiteral("segmentation/second_opinion_ct")).toString();
}

bool samePoints(const cv::Mat_<cv::Vec3f>& a, const cv::Mat_<cv::Vec3f>& b)
{
    return a.size() == b.size() && a.isContinuous() && b.isContinuous() &&
           std::memcmp(a.data, b.data, a.total() * a.elemSize()) == 0;
}

struct SecondOpinionOutcome {
    vc::core::util::second_opinion::Result result;
    nlohmann::json report;
    QString error;
};
} // namespace

void SegmentationGrower::startSecondOpinion(const std::shared_ptr<QuadSurface>& surface, const cv::Mat& support)
{
    namespace so = vc::core::util::second_opinion;
    const QString prediction = secondOpinionPrediction();
    if (prediction.isEmpty() || support.type() != CV_8UC1 || !surface->rawPointsPtr() ||
        support.size() != surface->rawPointsPtr()->size()) {
        qCInfo(lcSegGrowth) << "Second opinion not run: no surface-prediction volume set"
                            << "(VC3D_SECOND_OPINION_PREDICTION or segmentation/second_opinion_prediction)";
        return;
    }
    const cv::Mat_<cv::Vec3f> points = surface->rawPointsPtr()->clone();
    const cv::Mat_<uint8_t> flags = support.clone();
    const QString ct = secondOpinionCt();
    const int run = ++_secondOpinionRuns;
    if (_callbacks.showStatus) {
        _callbacks.showStatus(tr("Second opinion on the fills running..."), kStatusMedium);
    }
    auto* watcher = new QFutureWatcher<SecondOpinionOutcome>(this);
    connect(watcher, &QFutureWatcher<SecondOpinionOutcome>::finished, this, [this, watcher, surface, points, run, prediction]() {
        watcher->deleteLater();
        SecondOpinionOutcome outcome = watcher->result();
        auto status = [this](const QString& text) {
            if (_callbacks.showStatus) {
                _callbacks.showStatus(text, kStatusLong);
            }
        };
        if (!outcome.error.isEmpty()) {
            qCWarning(lcSegGrowth) << "Second opinion failed:" << outcome.error << "(prediction volume" << prediction << ")";
            status(tr("Second opinion failed: %1").arg(outcome.error));
            return;
        }
        // Only attach the classes to the fill they were computed on: a newer run, an edit
        // or a regrow since then would make them describe another surface.
        if (run != _secondOpinionRuns || !surface->rawPointsPtr() || !samePoints(*surface->rawPointsPtr(), points)) {
            qCInfo(lcSegGrowth) << "Second opinion discarded: the surface changed while it ran";
            status(tr("Second opinion discarded: the surface changed while it ran."));
            return;
        }
        // The segmentation surface and an edit session's base surface share the fill.
        std::vector<std::shared_ptr<QuadSurface>> targets{surface};
        if (_context.module && _context.module->hasActiveSession()) {
            auto base = _context.module->activeBaseSurfaceShared();
            if (base && base != surface && base->rawPointsPtr() && samePoints(*base->rawPointsPtr(), points)) {
                targets.push_back(base);
            }
        }
        for (const auto& target : targets) {
            target->setChannel("inpaint_trust", outcome.result.trust);
            target->setChannel("inpaint_risk", outcome.result.riskU8);
            if (!target->meta.is_object()) {
                target->meta = nlohmann::json::object();
            }
            target->meta["inpaint_trust"] = outcome.report;
        }
        const bool sessionActive = _context.module && _context.module->hasActiveSession();
        if (_context.module) {
            if (sessionActive) {
                // A full save: a vertex-only autosave would drop the new channels and meta.
                _context.module->requestFullAutosaveFromGrowth();
            } else if (!_context.module->saveSurface(surface.get())) {
                qCWarning(lcSegGrowth) << "Could not save the second opinion's trust classes";
            }
        }
        if (_context.state && _context.state->surface("segmentation") == surface) {
            _context.state->setSurface("segmentation", surface, false, true);
        }
        const auto& r = outcome.result;
        QString text = tr("Second opinion: %1 trusted, %2 check, %3 do not read (Ink Detection > Inpaint trust).")
                           .arg(r.trusted).arg(r.check).arg(r.doNotRead);
        if (r.driftChecked >= 0) {
            text += tr(" Drift check moved %1 fills down a class.").arg(r.driftTrustedToCheck + r.driftCheckToDoNotRead);
        }
        if (r.alignment < so::Options{}.minAlignment) {
            text = tr("Second opinion: the prediction volume does not fit this trace (alignment %1); every fill is marked do not read.")
                       .arg(r.alignment, 0, 'f', 2);
        }
        status(text);
    });
    watcher->setFuture(QtConcurrent::run([points, flags, prediction, ct]() {
        SecondOpinionOutcome outcome;
        try {
            so::ZarrSampler sampler(prediction.toStdString());
            const cv::Mat_<uint8_t> filled = flags > 0;
            outcome.result = so::secondOpinion(points, filled, flags, sampler);
            if (!ct.isEmpty()) {
                so::ZarrSampler ctSampler(ct.toStdString(), std::size_t(1) << 30);
                so::applyDriftVeto(outcome.result, so::fillDrift(points, filled, ctSampler, sampler));
            }
            outcome.report = so::trustReport(outcome.result, points, prediction.toStdString());
            if (!ct.isEmpty()) {
                outcome.report["drift"]["ct"] = ct.toStdString();
            }
        } catch (const std::exception& e) {
            outcome.error = QString::fromStdString(e.what());
        }
        return outcome;
    }));
}
