#include <vc_reader/zarr.hpp>
#include "InkDetectionOverlayController.hpp"

#include "../CState.hpp"
#include "../volume_viewers/VolumeViewerBase.hpp"
#include "../ObjectStoreRegions.hpp"
#include <vc_object_store/objects/CatalogStore.hpp>
#include "../SurfaceCatalog.hpp"

#include "Colormaps.hpp"
#include "vc/core/util/QuadSurface.hpp"

#include "vc/core/util/ImageMat.hpp"
#include "vc/tracer/Tracer.hpp"
#include <QPolygonF>
#include <QPainterPath>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <iterator>
#include <set>
#include <string>
#include <system_error>
#include <utility>

namespace {
constexpr qreal kInkDetectionZ = 18.0;
constexpr const char* kInpaintSupportChannel = INPAINT_SUPPORT_CHANNEL;

bool isInpaintSupport(const InkDetectionOverlayController::Option& option)
{
    return option.surfaceChannel == kInpaintSupportChannel;
}

// The surface's own ink maps, e.g. stored by
// `vc_object_ingest --surface-channel UUID ink prediction.tif`.
std::vector<std::string> inkChannelNames(const QuadSurface& surface)
{
    std::vector<std::string> names;
    for (const auto& name : surface.channelNames())
        if (name == "ink" || name.rfind("ink_", 0) == 0)
            names.push_back(name);
    std::sort(names.begin(), names.end());
    return names;
}

// Tracer inpaint's flags: weak fills yellow, fills the scan does not back red;
// supported fills and untouched cells stay clear.
QImage inpaintSupportImage(const cv::Mat& support)
{
    if (support.empty() || support.type() != CV_8UC1) {
        return {};
    }
    QImage image(support.cols, support.rows, QImage::Format_ARGB32);
    for (int y = 0; y < support.rows; ++y) {
        auto* out = reinterpret_cast<QRgb*>(image.scanLine(y));
        const auto* in = support.ptr<uint8_t>(y);
        for (int x = 0; x < support.cols; ++x) {
            switch (in[x]) {
            case INPAINT_WEAK: out[x] = qRgba(255, 200, 0, 255); break;
            case INPAINT_UNSUPPORTED: out[x] = qRgba(230, 30, 30, 255); break;
            default: out[x] = qRgba(0, 0, 0, 0); break;
            }
        }
    }
    return image;
}

// Tracer inpaint's flags for the surface's current grid (loaded from the
// store if needed), or empty when it has none set.
cv::Mat inpaintSupportFlags(QuadSurface& surface)
{
    const auto names = surface.channelNames();
    if (std::find(names.begin(), names.end(), kInpaintSupportChannel) == names.end()) {
        return {};
    }
    const cv::Mat_<cv::Vec3f>* points = std::as_const(surface).rawPointsPtr();
    cv::Mat support;
    try {
        support = surface.channel(kInpaintSupportChannel, SURF_CHANNEL_NORESIZE);
    } catch (const std::exception&) {
        return {};
    }
    if (!points || support.empty() || support.type() != CV_8UC1 || support.size() != points->size() ||
        cv::countNonZero(support) == 0) {
        return {};
    }
    return support;
}

cv::Mat_<uint8_t> toU8Scalar(const cv::Mat& src)
{
    if (src.empty()) {
        return {};
    }

    cv::Mat scalar;
    if (src.channels() == 1) {
        scalar = src;
    } else if (src.channels() == 3) {
        cv::cvtColor(src, scalar, cv::COLOR_BGR2GRAY);
    } else if (src.channels() == 4) {
        cv::cvtColor(src, scalar, cv::COLOR_BGRA2GRAY);
    } else {
        return {};
    }

    if (scalar.depth() == CV_8U) {
        return scalar.clone();
    }

    double minValue = 0.0;
    double maxValue = 0.0;
    cv::minMaxLoc(scalar, &minValue, &maxValue);
    if (!std::isfinite(minValue) || !std::isfinite(maxValue) || maxValue <= minValue) {
        cv::Mat out(scalar.rows, scalar.cols, CV_8UC1, cv::Scalar(0));
        return out;
    }

    cv::Mat out;
    scalar.convertTo(out, CV_8UC1, 255.0 / (maxValue - minValue), -minValue * 255.0 / (maxValue - minValue));
    return out;
}

bool imageLooksSingleChannel(const cv::Mat& src)
{
    if (src.empty()) {
        return false;
    }
    if (src.channels() == 1) {
        return true;
    }
    if (src.channels() != 3 && src.channels() != 4) {
        return false;
    }
    if (src.depth() != CV_8U) {
        return false;
    }

    for (int y = 0; y < src.rows; ++y) {
        if (src.channels() == 3) {
            const auto* row = src.ptr<cv::Vec3b>(y);
            for (int x = 0; x < src.cols; ++x) {
                if (row[x][0] != row[x][1] || row[x][1] != row[x][2]) {
                    return false;
                }
            }
        } else {
            const auto* row = src.ptr<cv::Vec4b>(y);
            for (int x = 0; x < src.cols; ++x) {
                if (row[x][0] != row[x][1] || row[x][1] != row[x][2]) {
                    return false;
                }
            }
        }
    }
    return true;
}

QImage colorMatToImage(const cv::Mat& src)
{
    if (src.empty() || src.depth() != CV_8U || (src.channels() != 3 && src.channels() != 4)) {
        return {};
    }

    QImage image(src.cols, src.rows, QImage::Format_ARGB32);
    for (int y = 0; y < src.rows; ++y) {
        auto* out = reinterpret_cast<QRgb*>(image.scanLine(y));
        if (src.channels() == 3) {
            const auto* in = src.ptr<cv::Vec3b>(y);
            for (int x = 0; x < src.cols; ++x) {
                const int b = in[x][0];
                const int g = in[x][1];
                const int r = in[x][2];
                const int a = (r == 0 && g == 0 && b == 0) ? 0 : 255;
                out[x] = qRgba(r, g, b, a);
            }
        } else {
            const auto* in = src.ptr<cv::Vec4b>(y);
            for (int x = 0; x < src.cols; ++x) {
                const int b = in[x][0];
                const int g = in[x][1];
                const int r = in[x][2];
                const int a = (r == 0 && g == 0 && b == 0) ? 0 : in[x][3];
                out[x] = qRgba(r, g, b, a);
            }
        }
    }
    return image;
}

} // namespace

InkDetectionOverlayController::InkDetectionOverlayController(CState* state, QObject* parent)
    : ViewerOverlayControllerBase("ink_detection_overlay", parent)
    , _state(state)
{
    if (_state) {
        connect(_state, &CState::surfaceChanged, this, [this](const std::string& name, std::shared_ptr<Surface> surface, bool isEditUpdate) {
            if (isEditUpdate && name == "segmentation" && surface &&
                surface == _optionsSurface.lock() && surface->id == _selectedSegmentKey) {
                refreshSurfaceChannelOption();
                return;
            }
            if (name.empty() || name == "segmentation") {
                refreshOptionsForActiveSurface();
            }
        });
    }
}

void InkDetectionOverlayController::setSurfaceCatalog(SurfaceCatalog* catalog)
{
    _catalog = catalog;
    if (_catalog) {
        connect(_catalog, &SurfaceCatalog::rowsChanged, this, &InkDetectionOverlayController::refreshAvailableDetections);
    }
    refreshAvailableDetections();
}

void InkDetectionOverlayController::refreshAvailableDetections()
{
    refreshOptionsForActiveSurface();
}

void InkDetectionOverlayController::setSelectedPath(const std::filesystem::path& path)
{
    if (_selectedPath == path) {
        return;
    }
    _selectedPath = path;
    if (!_selectedSegmentKey.empty()) {
        _selectedPathBySegment[_selectedSegmentKey] = _selectedPath;
    }
    _selectedImage = {};
    loadSelectedImage();
    emit selectionChanged();
    refreshAll();
}

void InkDetectionOverlayController::clearSelection()
{
    setSelectedPath({});
}

void InkDetectionOverlayController::toggleVisibility()
{
    if (!hasLoadedSelection()) {
        return;
    }

    if (_opacity > 0) {
        _opacityBeforeToggle = _opacity;
        setOpacity(0);
    } else {
        setOpacity(_opacityBeforeToggle > 0 ? _opacityBeforeToggle : 70);
    }
}

void InkDetectionOverlayController::setOpacity(int opacity)
{
    const int clamped = std::clamp(opacity, 0, 100);
    if (_opacity == clamped) {
        return;
    }
    _opacity = clamped;
    if (_opacity > 0) {
        _opacityBeforeToggle = _opacity;
    }
    emit opacityChanged(_opacity);
    refreshAll();
}

bool InkDetectionOverlayController::hasLoadedSelection() const
{
    return !_selectedPath.empty() && !_selectedImage.image.isNull();
}

void InkDetectionOverlayController::setColormapId(const std::string& id)
{
    if (_colormapId == id) {
        return;
    }
    _colormapId = id;
    if (_selectedImage.singleChannel && !_selectedImage.scalar.empty()) {
        _selectedImage.baseImage = renderSingleChannelImage(_selectedImage.scalar, _colormapId);
        _selectedImage.image = applyImageFlips(_selectedImage.baseImage);
    }
    refreshAll();
}

void InkDetectionOverlayController::setHorizontalFlip(bool enabled)
{
    if (_horizontalFlip == enabled) {
        return;
    }
    _horizontalFlip = enabled;
    if (!_selectedImage.baseImage.isNull()) {
        _selectedImage.image = applyImageFlips(_selectedImage.baseImage);
    }
    emit flipChanged(_horizontalFlip, _verticalFlip);
    refreshAll();
}

void InkDetectionOverlayController::setVerticalFlip(bool enabled)
{
    if (_verticalFlip == enabled) {
        return;
    }
    _verticalFlip = enabled;
    if (!_selectedImage.baseImage.isNull()) {
        _selectedImage.image = applyImageFlips(_selectedImage.baseImage);
    }
    emit flipChanged(_horizontalFlip, _verticalFlip);
    refreshAll();
}

bool InkDetectionOverlayController::isOverlayEnabledFor(VolumeViewerBase* viewer) const
{
    return viewer && !_selectedPath.empty() && !_selectedImage.image.isNull() && _opacity > 0;
}

void InkDetectionOverlayController::collectPrimitives(
    VolumeViewerBase* viewer,
    ViewerOverlayControllerBase::OverlayBuilder& builder)
{
    if (!isOverlayEnabledFor(viewer)) {
        return;
    }

    auto* surface = dynamic_cast<QuadSurface*>(viewer->currentSurface());
    if (!surface || !imageMatchesSurface(*surface)) {
        return;
    }

    const cv::Vec2f surfScale = surface->scale();
    if (std::abs(surfScale[0]) < 1.0e-6f || std::abs(surfScale[1]) < 1.0e-6f) {
        return;
    }

    const cv::Vec3f center = surface->center();
    auto gridToScene = [&](int row, int col) -> QPointF {
        const float surfX = static_cast<float>(col) / surfScale[0] - center[0];
        const float surfY = static_cast<float>(row) / surfScale[1] - center[1];
        return viewer->surfaceCoordsToScene(surfX, surfY);
    };

    const cv::Mat_<cv::Vec3f>* points = std::as_const(*surface).rawPointsPtr();
    if (!points || points->empty() || _selectedImage.image.width() <= 0 ||
        _selectedImage.image.height() <= 0) {
        return;
    }

    const auto selectedOption = std::find_if(_options.begin(), _options.end(), [&](const Option& option) {
        return option.localPath == _selectedPath;
    });
    if (selectedOption != _options.end() && isInpaintSupport(*selectedOption)) {
        // Each flag is a cell centred on its own vertex, its corners mapped one
        // by one, so it stays on the scored vertex under any projection of the
        // grid (flipped or rotated axes, perspective).
        const cv::Mat support = inpaintSupportFlags(*surface);
        if (support.empty()) {
            return;
        }
        auto cellToScene = [&](float row, float col) -> QPointF {
            return viewer->surfaceCoordsToScene(col / surfScale[0] - center[0], row / surfScale[1] - center[1]);
        };
        QPainterPath weak;
        QPainterPath unsupported;
        for (int r = 0; r < support.rows; ++r) {
            const auto* flags = support.ptr<uint8_t>(r);
            for (int c = 0; c < support.cols; ++c) {
                if (flags[c] != INPAINT_WEAK && flags[c] != INPAINT_UNSUPPORTED) continue;
                if ((*points)(r, c)[0] == -1.f) continue;
                const QPolygonF cell{cellToScene(r - 0.5f, c - 0.5f), cellToScene(r - 0.5f, c + 0.5f),
                                     cellToScene(r + 0.5f, c + 0.5f), cellToScene(r + 0.5f, c - 0.5f)};
                if (std::any_of(cell.begin(), cell.end(), [](const QPointF& p) {
                        return !std::isfinite(p.x()) || !std::isfinite(p.y());
                    })) {
                    continue;
                }
                QPainterPath& path = flags[c] == INPAINT_WEAK ? weak : unsupported;
                path.addPolygon(cell);
                path.closeSubpath();
            }
        }
        const int alpha = std::clamp(static_cast<int>(std::lround(_opacity * 255.0 / 100.0)), 0, 255);
        OverlayStyle style;
        style.penStyle = Qt::NoPen;
        style.penColor = Qt::transparent;
        style.z = kInkDetectionZ;
        if (!weak.isEmpty()) {
            style.brushColor = QColor(255, 200, 0, alpha);
            builder.addPainterPath(weak, style);
        }
        if (!unsupported.isEmpty()) {
            style.brushColor = QColor(230, 30, 30, alpha);
            builder.addPainterPath(unsupported, style);
        }
        return;
    }

    const QPointF grid00 = gridToScene(0, 0);
    const QPointF grid01 = gridToScene(0, 1);
    const QPointF grid10 = gridToScene(1, 0);
    const QPointF colStep = grid01 - grid00;
    const QPointF rowStep = grid10 - grid00;
    const qreal gridScaleX = std::hypot(colStep.x(), colStep.y());
    const qreal gridScaleY = std::hypot(rowStep.x(), rowStep.y());
    if (gridScaleX < 1.0e-6 || gridScaleY < 1.0e-6) {
        return;
    }

    const qreal imageScaleX = gridScaleX *
        (static_cast<qreal>(points->cols) / static_cast<qreal>(_selectedImage.image.width()));
    const qreal imageScaleY = gridScaleY *
        (static_cast<qreal>(points->rows) / static_cast<qreal>(_selectedImage.image.height()));

    builder.addImage(_selectedImage.image,
                     grid00,
                     imageScaleX,
                     imageScaleY,
                     static_cast<qreal>(_opacity) / 100.0,
                     kInkDetectionZ);
}

namespace {
// Published images are copies of Open Data files, kept in VC3D's remote cache by URL.
std::filesystem::path publishedFileLocation(const vc::objects::CatalogFile& file)
{
    return vcr::zarr::decodedCachePath(vcr::zarr::selectedVc3dCacheRoot(), file.url);
}
}

void InkDetectionOverlayController::refreshOptionsForActiveSurface()
{
    if (!_selectedSegmentKey.empty()) {
        _selectedPathBySegment[_selectedSegmentKey] = _selectedPath;
    }

    const auto surface = _state ? _state->surface("segmentation") : nullptr;
    const auto quad = std::dynamic_pointer_cast<QuadSurface>(surface);
    const std::string nextSegmentKey = quad ? quad->id : std::string{};
    std::vector<Option> next;
    if (surface) {
        try {
            vc::objects::ObjectRecord selected;
            selected.meta = surface->meta.dump();
            if (const auto reference = vc::objects::catalogReference(selected)) {
                for (const auto& file : reference->files)
                    next.push_back({QString::fromStdString(file.label), file.name, file.url, publishedFileLocation(file)});
            }
        } catch (const std::exception&) {
            next.clear();
        }
    }
    if (quad) {
        if (!inpaintSupportFlags(*quad).empty()) {
            next.push_back(inpaintSupportOption());
        }
        for (const auto& name : inkChannelNames(*quad))
            next.push_back({QString::fromStdString(name), {}, {},
                            std::filesystem::path("surface-channel") / nextSegmentKey / name, name});
    }

    std::filesystem::path nextSelectedPath;
    if (const auto savedIt = _selectedPathBySegment.find(nextSegmentKey);
        savedIt != _selectedPathBySegment.end()) {
        const auto& savedPath = savedIt->second;
        if (!savedPath.empty() &&
            std::any_of(next.begin(), next.end(), [&](const Option& option) {
                return option.localPath == savedPath;
            })) {
            nextSelectedPath = savedPath;
        }
    }

    const bool sameOptions = next.size() == _options.size() &&
        std::equal(next.begin(), next.end(), _options.begin(), [](const Option& a, const Option& b) {
            return a.localPath == b.localPath;
        });
    if (quad == _optionsSurface.lock() && nextSegmentKey == _selectedSegmentKey &&
        sameOptions && nextSelectedPath == _selectedPath) {
        return;
    }

    _optionsSurface = quad;
    _selectedSegmentKey = nextSegmentKey;
    _options = std::move(next);
    _selectedPath = std::move(nextSelectedPath);

    _selectedImage = {};
    loadSelectedImage();
    emit availableDetectionsChanged();
    emit selectionChanged();
    refreshAll();
}

std::shared_ptr<QuadSurface> InkDetectionOverlayController::activeSurface() const
{
    return _state ? std::dynamic_pointer_cast<QuadSurface>(_state->surface("segmentation")) : nullptr;
}

InkDetectionOverlayController::Option InkDetectionOverlayController::inpaintSupportOption()
{
    Option option;
    option.label = tr("Inpaint support (yellow weak, red unsupported)");
    option.localPath = std::filesystem::path("surface-channel") / kInpaintSupportChannel;
    option.surfaceChannel = kInpaintSupportChannel;
    return option;
}

void InkDetectionOverlayController::refreshSurfaceChannelOption()
{
    const auto surface = activeSurface();
    const bool hasSupport = surface && !inpaintSupportFlags(*surface).empty();
    const bool listedSupport = std::any_of(_options.begin(), _options.end(), isInpaintSupport);
    std::vector<std::string> listed;
    for (const auto& option : _options)
        if (!option.surfaceChannel.empty() && !isInpaintSupport(option))
            listed.push_back(option.surfaceChannel);
    if (hasSupport != listedSupport || (surface && inkChannelNames(*surface) != listed)) {
        refreshOptionsForActiveSurface();
        return;
    }

    const auto selected = std::find_if(_options.begin(), _options.end(), [&](const Option& option) {
        return option.localPath == _selectedPath;
    });
    if (!surface || selected == _options.end() || selected->surfaceChannel.empty()) {
        return;
    }
    if (!_selectedImage.scalar.empty()) {
        try {
            const auto current = surface->channel(selected->surfaceChannel, SURF_CHANNEL_NORESIZE);
            if (current.type() == CV_8UC1 && current.size() == _selectedImage.scalar.size() &&
                cv::norm(current, _selectedImage.scalar, cv::NORM_INF) == 0) {
                return;
            }
        } catch (const std::exception&) {
            _selectedImage = {};
            emit selectionChanged();
            refreshAll();
            return;
        }
    }
    _selectedImage = {};
    loadSelectedImage();
    emit selectionChanged();
    refreshAll();
}

void InkDetectionOverlayController::loadSelectedImage()
{
    if (_selectedPath.empty()) {
        return;
    }

    const auto option = std::find_if(_options.begin(), _options.end(), [&](const Option& candidate) {
        return candidate.localPath == _selectedPath;
    });
    if (option != _options.end() && isInpaintSupport(*option)) {
        auto surface = activeSurface();
        if (!surface) {
            return;
        }
        // Kept for the option's state only: the flags are drawn on their
        // vertices from the surface itself (collectPrimitives), so published
        // ink flips and the image placement do not apply to them.
        LoadedImage loaded;
        loaded.baseImage = inpaintSupportImage(inpaintSupportFlags(*surface));
        loaded.image = loaded.baseImage;
        _selectedImage = std::move(loaded);
        return;
    }

    cv::Mat src;
    bool nativeRgb = false;
    std::error_code ec;
    if (option != _options.end() && !option->surfaceChannel.empty()) {
        const auto surface = activeSurface();
        if (!surface || surface->id != _selectedSegmentKey) {
            return;
        }
        try {
            src = surface->channel(option->surfaceChannel, SURF_CHANNEL_NORESIZE);
        } catch (const std::exception&) {
            return;
        }
        // Store channels retain TIFF component order. File-backed surfaces use imageMat.
        nativeRgb = surface->path.empty();
    } else if (!std::filesystem::is_regular_file(_selectedPath, ec)) {
        // Published images are downloaded into the published-file cache when first shown.
        if (option == _options.end() || _fetchingPath == _selectedPath) {
            return;
        }
        _fetchingPath = _selectedPath;
        vc3d::store::background<bool>(this,
            [file = vc::objects::CatalogFile{option->name, option->label.toStdString(), option->url}, path = _selectedPath]() {
                vc::objects::fetchPublishedFile(file, path);
                return true;
            },
            [this, path = _selectedPath](vc3d::store::Outcome<bool> result) {
                _fetchingPath.clear();
                if (result.error.isEmpty() && _selectedPath == path) {
                    loadSelectedImage();
                    refreshAll();
                }
            });
        return;
    } else {
        // TIFF, PNG or JPEG by suffix, in OpenCV's colour order; a palette PNG stays indices.
        try {
            src = vc::core::util::imageMat(vcr::sources::readImagePage(std::filesystem::path(_selectedPath).string(), 0));
        } catch (const std::exception&) {
        }
    }
    if (src.empty()) {
        return;
    }

    LoadedImage loaded;
    loaded.singleChannel = imageLooksSingleChannel(src);
    if (loaded.singleChannel) {
        loaded.scalar = toU8Scalar(src);
        loaded.baseImage = renderSingleChannelImage(loaded.scalar, _colormapId);
    } else {
        loaded.baseImage = colorMatToImage(src);
        if (nativeRgb) loaded.baseImage.rgbSwap();
    }
    loaded.image = applyImageFlips(loaded.baseImage);

    _selectedImage = std::move(loaded);
}

QImage InkDetectionOverlayController::applyImageFlips(const QImage& image) const
{
    if (image.isNull() || (!_horizontalFlip && !_verticalFlip)) {
        return image;
    }
    return image.mirrored(_horizontalFlip, _verticalFlip);
}

QImage InkDetectionOverlayController::renderSingleChannelImage(
    const cv::Mat_<uint8_t>& scalar,
    const std::string& colormapId) const
{
    if (scalar.empty()) {
        return {};
    }

    QImage image(scalar.cols, scalar.rows, QImage::Format_ARGB32);
    if (colormapId.empty()) {
        for (int y = 0; y < scalar.rows; ++y) {
            auto* out = reinterpret_cast<QRgb*>(image.scanLine(y));
            const auto* in = scalar.ptr<uint8_t>(y);
            for (int x = 0; x < scalar.cols; ++x) {
                const int v = in[x];
                out[x] = qRgba(v, v, v, v);
            }
        }
        return image;
    }

    vc::makeColors(
        scalar,
        vc::resolve(colormapId),
        reinterpret_cast<uint32_t*>(image.bits()),
        image.bytesPerLine() / 4);

    for (int y = 0; y < scalar.rows; ++y) {
        auto* out = reinterpret_cast<QRgb*>(image.scanLine(y));
        const auto* in = scalar.ptr<uint8_t>(y);
        for (int x = 0; x < scalar.cols; ++x) {
            const QRgb color = out[x];
            out[x] = qRgba(qRed(color), qGreen(color), qBlue(color), in[x]);
        }
    }
    return image;
}

bool InkDetectionOverlayController::imageMatchesSurface(const QuadSurface& surface) const
{
    const cv::Mat_<cv::Vec3f>* points = std::as_const(surface).rawPointsPtr();
    if (!points || points->empty() || _selectedImage.image.isNull()) {
        return false;
    }
    if (_selectedImage.image.width() <= 0 || _selectedImage.image.height() <= 0) {
        return false;
    }

    const auto optionIt = std::find_if(_options.begin(), _options.end(), [&](const Option& option) {
        return option.localPath == _selectedPath;
    });
    if (optionIt == _options.end()) {
        return false;
    }

    return surface.id == _selectedSegmentKey;
}
