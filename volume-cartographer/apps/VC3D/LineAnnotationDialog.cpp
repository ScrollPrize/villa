#include "LineAnnotationDialog.hpp"
#include <QGuiApplication>
#include <QMetaMethod>
#include "fibers3d/Fiber3DPanel.hpp"
#include "elements/PaneBorder.hpp"
#include "elements/SpinBoxFit.hpp"
#include <QDockWidget>
#include "vc/fiber_tracer/FiberDisplay.hpp"



#include "FiberNameDisplay.hpp"
#include "FiberLineGeometry.hpp"
#include "Keybinds.hpp"
#include "LineAnnotationGeneratedViews.hpp"
#include "LineAnnotationShiftScroll.hpp"
#include "VCSettings.hpp"
#include "PythonExecutable.hpp"
#include "ViewerManager.hpp"
#include "vc/core/util/Logging.hpp"
#include "vc/core/util/PlaneSurface.hpp"
#include "vc/core/util/QuadSurface.hpp"

#include <QAbstractItemView>
#include <QCheckBox>
#include <QAbstractSpinBox>
#include <QAction>
#include <QApplication>
#include <QBrush>
#include <QCloseEvent>
#include <QComboBox>
#include <QCursor>
#include <QEvent>
#include <QFont>
#include <QMenu>
#include <QMouseEvent>
#include <QPaintEvent>
#include <QPainter>
#include <QGraphicsPathItem>
#include <QGraphicsRectItem>
#include <QGraphicsSimpleTextItem>
#include <QInputDialog>
#include <QHideEvent>
#include <QKeyEvent>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QMdiArea>
#include <QMdiSubWindow>
#include <QPainterPath>
#include <QPen>
#include <QProgressBar>
#include <QPlainTextEdit>
#include <QRect>
#include <QResizeEvent>
#include <QScopeGuard>
#include <QSignalBlocker>
#include <QSettings>
#include <QFileDialog>
#include <QFileInfo>
#include <QShortcut>
#include <QSizePolicy>
#include <QSplitter>
#include <QPushButton>
#include <QSpinBox>
#include <QDoubleSpinBox>
#include <QWidgetAction>
#include <QVariant>
#include <QTimer>
#include <QToolButton>
#include <QVBoxLayout>
#include <QWidget>

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>

namespace {

// Scene-owned but QObject-observable: replacing a surface can delete overlays
// before the dialog receives the new generated geometry.
class CrossSectionDragPreview : public QObject, public QGraphicsPathItem {};

// Half-width (in line-point indices) of the window used to least-squares-fit the side-view
// plane orientation around the cursor. The fit is interpolated between adjacent window centers
// so the orientation tracks the cursor continuously (see updateSidePlaneSurface).
constexpr float kCurrentCutRotationStepRadians = 3.14159265358979323846f / 36.0f;
constexpr bool kGeneratedLineAnnotationOverlaysEnabled = true;
constexpr char kGeneratedDynamicCurrentCutOverlayKey[] = "line-z-slice-current";

// Index of a link state in the per-state fast overlay item arrays.
constexpr size_t linkStateIndex(bool pending, bool sameHv)
{
    return (pending ? 1u : 0u) | (sameHv ? 2u : 0u);
}
constexpr bool linkStatePending(size_t state) { return (state & 1u) != 0; }
constexpr bool linkStateSameHv(size_t state) { return (state & 2u) != 0; }
constexpr float kNominalGeneratedRowWidth = 900.0f;
constexpr float kNominalGeneratedRowHeight = 260.0f;
constexpr double kSpanMetricHighlightThresholdDegrees = 45.0;
constexpr double kNormalOffsetEpsilon = 1.0e-6;
// Slide range of the current-cut parallax ghost markers, in line-position units
// (one unit is one index step in the generated line points, not one voxel). A
// control point further away than this parks at the full offset.
constexpr double kGeneratedGhostSlideRangeLinePositions = 8.0;
// Full-offset distance of a ghost from its true landing spot, as a fraction of
// the visible scene width of the current cut viewer.
constexpr double kGeneratedGhostMaxOffsetViewportFraction = 0.35;
constexpr qreal kGeneratedGhostRadius = 8.0;
// Ghosts only show while the control point is within this multiple of the
// solid-marker window (lineRadius), so distant ones don't linger on screen.
constexpr double kGeneratedGhostVisibilityRadiusMultiplier = 10.0;
// Arrow-pan integrator tick (~60 Hz) and the dt cap that keeps a stalled event
// loop from teleporting the current position.
constexpr int kArrowPanTickMs = 16;
constexpr double kArrowPanMaximumStepSeconds = 0.1;
constexpr int kArrowPanSpeedIndicatorHideMs = 1200;

// Native Up/Down (and text editing) must keep working in the toolbar widgets,
// so the arrow handling stands down while one of them has the keyboard.
bool keyboardFocusIsTextEntry()
{
    QWidget* focus = QApplication::focusWidget();
    // QAbstractItemView covers a combo box's open popup, which takes focus and
    // navigates with Up/Down itself.
    return qobject_cast<QAbstractSpinBox*>(focus) != nullptr ||
           qobject_cast<QLineEdit*>(focus) != nullptr ||
           qobject_cast<QComboBox*>(focus) != nullptr ||
           qobject_cast<QAbstractItemView*>(focus) != nullptr;
}

bool normalOffsetActive(double offsetVx)
{
    return std::abs(offsetVx) > kNormalOffsetEpsilon;
}

std::string staticStripOverlayKey(const std::string& surfaceName)
{
    return surfaceName + "_static";
}

std::string dynamicStripOverlayKey(const std::string& surfaceName)
{
    return surfaceName + "_dynamic";
}

CChunkedVolumeViewer::CameraState generatedPaneCamera(CChunkedVolumeViewer* viewer,
                                                      const CChunkedVolumeViewer::CameraState& fallback)
{
    CChunkedVolumeViewer::CameraState camera = fallback;
    camera.surfacePtrX = 0.0f;
    camera.surfacePtrY = 0.0f;
    camera.zOffset = 0.0f;

    auto* quad = viewer ? dynamic_cast<QuadSurface*>(viewer->currentSurface()) : nullptr;
    if (!quad) {
        return camera;
    }

    const cv::Size size = quad->gridSize();
    if (size.width <= 0 || size.height <= 0) {
        return camera;
    }

    const cv::Vec2d first = quad->gridToSurface({0.0, 0.0});
    const cv::Vec2d last = quad->gridToSurface(
        {static_cast<double>(std::max(0, size.width - 1)),
         static_cast<double>(std::max(0, size.height - 1))});
    const double extentX = std::abs(last[0] - first[0]);
    const double extentY = std::abs(last[1] - first[1]);
    if (!(extentX > 0.0) || !(extentY > 0.0)) {
        return camera;
    }
    constexpr double kPadding = 0.85;
    const double scaleX = static_cast<double>(kNominalGeneratedRowWidth) / extentX;
    const double scaleY = static_cast<double>(kNominalGeneratedRowHeight) / extentY;
    camera.scale = static_cast<float>(
        std::clamp(std::min(scaleX, scaleY) * kPadding, 0.01, 100000.0));
    return camera;
}

std::optional<cv::Vec2f> generatedStripSurfaceCenter(CChunkedVolumeViewer* viewer,
                                                     double linePosition,
                                                     const vc::lasagna::LineStripPositionMap* positionMap)
{
    auto* quad = viewer ? dynamic_cast<QuadSurface*>(viewer->currentSurface()) : nullptr;
    if (!quad || !std::isfinite(linePosition)) {
        return std::nullopt;
    }
    const auto* points = std::as_const(*quad).rawPointsPtr();
    if (!points || points->empty()) {
        return std::nullopt;
    }
    const double gridColumn = positionMap && positionMap->valid()
        ? positionMap->originalPositionToStripGridColumn(linePosition)
        : linePosition;
    if (!std::isfinite(gridColumn)) {
        return std::nullopt;
    }
    const cv::Vec2d surfacePoint = quad->gridToSurface(
        {gridColumn, static_cast<double>(points->rows / 2)});
    return cv::Vec2f{static_cast<float>(surfacePoint[0]),
                     static_cast<float>(surfacePoint[1])};
}

// Surface Y of the strip's centre row (the fiber line runs along it), the
// value the strip cameras are pinned to. Independent of the along-line
// position, so it needs no position map.
std::optional<float> generatedStripCenterlineSurfaceY(const QuadSurface* quad)
{
    const auto* points = quad ? std::as_const(*quad).rawPointsPtr() : nullptr;
    if (!points || points->empty()) {
        return std::nullopt;
    }
    const cv::Vec2d surfacePoint =
        quad->gridToSurface({0.0, static_cast<double>(points->rows / 2)});
    if (!std::isfinite(surfacePoint[1])) {
        return std::nullopt;
    }
    return static_cast<float>(surfacePoint[1]);
}

// Inverse of generatedStripSurfaceCenter for a camera: maps a strip camera's
// surface coordinates back to the fractional line position under the view
// center, through the given strip quad and position map (which must describe
// the SAME line generation the camera coordinates were panned on). NaN when
// unavailable.
double stripCameraLinePosition(const CChunkedVolumeViewer::CameraState& camera,
                               QuadSurface* quad,
                               const vc::lasagna::LineStripPositionMap& positionMap)
{
    constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
    if (!quad || !std::isfinite(camera.surfacePtrX) || !std::isfinite(camera.surfacePtrY)) {
        return kNaN;
    }
    const auto* points = std::as_const(*quad).rawPointsPtr();
    if (!points || points->empty()) {
        return kNaN;
    }
    const cv::Vec2d gridPoint = quad->surfaceToGrid(
        {static_cast<double>(camera.surfacePtrX), static_cast<double>(camera.surfacePtrY)});
    if (!std::isfinite(gridPoint[0])) {
        return kNaN;
    }
    const double gridColumn = std::clamp(gridPoint[0], 0.0,
                                         static_cast<double>(points->cols - 1));
    return positionMap.valid()
        ? positionMap.stripGridColumnToOriginalPosition(gridColumn)
        : gridColumn;
}

std::optional<float> generatedStripScaleForLinePositionRange(
    CChunkedVolumeViewer* viewer,
    const std::optional<std::pair<double, double>>& range,
    const vc::lasagna::LineStripPositionMap* positionMap)
{
    if (!range) {
        return std::nullopt;
    }
    auto* quad = viewer ? dynamic_cast<QuadSurface*>(viewer->currentSurface()) : nullptr;
    if (!quad || !std::isfinite(range->first) || !std::isfinite(range->second)) {
        return std::nullopt;
    }
    const double firstGrid = positionMap && positionMap->valid()
        ? positionMap->originalPositionToStripGridColumn(range->first)
        : range->first;
    const double secondGrid = positionMap && positionMap->valid()
        ? positionMap->originalPositionToStripGridColumn(range->second)
        : range->second;
    if (!std::isfinite(firstGrid) || !std::isfinite(secondGrid)) {
        return std::nullopt;
    }
    const double surfaceSpan = std::abs(
        quad->gridToSurface({secondGrid, 0.0})[0] -
        quad->gridToSurface({firstGrid, 0.0})[0]);
    if (!std::isfinite(surfaceSpan) || surfaceSpan <= 1.0e-6) {
        return std::nullopt;
    }
    constexpr double kViewportFill = 0.82;
    const double focusedScale =
        (static_cast<double>(kNominalGeneratedRowWidth) * kViewportFill) / surfaceSpan;
    if (!std::isfinite(focusedScale)) {
        return std::nullopt;
    }
    return static_cast<float>(std::clamp(focusedScale, 0.5, 64.0));
}

bool finitePoint(const cv::Vec3f& point)
{
    return std::isfinite(point[0]) && std::isfinite(point[1]) && std::isfinite(point[2]);
}

bool shouldShowSpanAlignmentMetric(
    const vc3d::line_annotation::GeneratedSpanAlignmentMetric& metric)
{
    if (metric.modeMarker == 'C' || metric.modeMarker == 'L' || metric.modeMarker == 'T')
        return true;
    using Kind = vc3d::line_annotation::GeneratedSpanAlignmentMetric::Kind;
    if (metric.kind == Kind::NativeMeetingError) {
        return std::isfinite(metric.meetingErrorBaseVoxels);
    }
    if (metric.kind == Kind::NativeFailure) {
        return !metric.failureCode.empty();
    }
    return metric.pending ||
           !metric.error.empty() ||
           (metric.available && std::isfinite(metric.maxErrorDegrees));
}

bool shouldHighlightSpanAlignmentMetric(
    const vc3d::line_annotation::GeneratedSpanAlignmentMetric& metric)
{
    using Kind = vc3d::line_annotation::GeneratedSpanAlignmentMetric::Kind;
    if (metric.kind == Kind::NativeFailure)
        return true;
    if (metric.kind == Kind::NativeMeetingError)
        return false;
    return metric.available &&
           std::isfinite(metric.maxErrorDegrees) &&
           metric.maxErrorDegrees > kSpanMetricHighlightThresholdDegrees;
}

QString spanAlignmentMetricText(
    const vc3d::line_annotation::GeneratedSpanAlignmentMetric& metric)
{
    using Kind = vc3d::line_annotation::GeneratedSpanAlignmentMetric::Kind;
    QString value;
    if (metric.kind == Kind::NativeMeetingError) {
        if (std::isfinite(metric.meetingErrorBaseVoxels)) {
            value = QObject::tr("%1 vx").arg(
                QString::number(metric.meetingErrorBaseVoxels, 'f', 1));
        }
    } else if (metric.kind == Kind::Cspline) {
        value.clear();
    } else if (metric.available && std::isfinite(metric.maxErrorDegrees)) {
        value = QStringLiteral("%1%2")
            .arg(QString::number(std::llround(metric.maxErrorDegrees)))
            .arg(QChar(0x00b0));
    }
    QString firstLine(QChar(metric.modeMarker));
    if (!value.isEmpty())
        firstLine += QStringLiteral(" ") + value;
    if (metric.gap)
        firstLine += QObject::tr(" gap");
    else if (metric.damaged)
        firstLine += QObject::tr(" damaged");
    if (!metric.message.empty())
        return firstLine + QStringLiteral("\n") + QString::fromStdString(metric.message);
    return firstLine;
}

QString spanAlignmentMetricToolTip(
    const vc3d::line_annotation::GeneratedSpanAlignmentMetric& metric)
{
    using Kind = vc3d::line_annotation::GeneratedSpanAlignmentMetric::Kind;
    const QString status = metric.message.empty()
        ? QString{}
        : QObject::tr("Status: %1. ").arg(QString::fromStdString(metric.message));
    if (metric.kind == Kind::NativeMeetingError) {
        if (!std::isfinite(metric.meetingErrorBaseVoxels))
            return {};
        QString tooltip = QObject::tr("Trace meeting error: %1 base voxels")
            .arg(QString::number(metric.meetingErrorBaseVoxels, 'f', 2));
        if (std::isfinite(metric.meetingErrorRatio)) {
            tooltip += QObject::tr(" (%1% of selected trace length)")
                .arg(QString::number(metric.meetingErrorRatio * 100.0, 'f', 1));
        }
        if (!metric.meetingSource.empty()) {
            tooltip += QObject::tr(". Source: %1")
                .arg(QString::fromStdString(metric.meetingSource));
        }
        return status + tooltip;
    }
    if (metric.kind == Kind::NativeFailure) {
        QString tooltip = QObject::tr("Native fiber trace failed: %1")
            .arg(QString::fromStdString(metric.failureCode));
        if (!metric.failureDetail.empty()) {
            tooltip += QStringLiteral(". ") +
                QString::fromStdString(metric.failureDetail);
        }
        if (std::isfinite(metric.meetingErrorBaseVoxels)) {
            tooltip += QObject::tr(". Closest meeting: %1 base voxels")
                .arg(QString::number(metric.meetingErrorBaseVoxels, 'f', 2));
        }
        return status + tooltip;
    }
    if (metric.pending) {
        return status + QObject::tr("Sampling annotation normals.");
    }
    if (!metric.error.empty()) {
        return status + QString::fromStdString(metric.error);
    }
    if (metric.available && std::isfinite(metric.maxErrorDegrees)) {
        return status + QObject::tr("Max normal-alignment error: %1 degrees")
            .arg(QString::number(metric.maxErrorDegrees, 'f', 1));
    }
    return status;
}

void installComboEventFilter(QComboBox* combo, QObject* filter)
{
    if (!combo || !filter) {
        return;
    }
    combo->installEventFilter(filter);
    if (auto* popupView = combo->view()) {
        popupView->installEventFilter(filter);
    }
}

QVariantList splitterSizesToVariantList(const QList<int>& sizes)
{
    QVariantList values;
    values.reserve(sizes.size());
    for (const int size : sizes) {
        values.push_back(size);
    }
    return values;
}

QList<int> splitterSizesFromVariant(const QVariant& value)
{
    QList<int> sizes;
    const QVariantList values = value.toList();
    sizes.reserve(values.size());
    for (const QVariant& entry : values) {
        bool ok = false;
        const int size = entry.toInt(&ok);
        if (!ok || size < 0) {
            return {};
        }
        sizes.push_back(size);
    }
    return sizes;
}

bool finiteZoom(float zoom)
{
    return std::isfinite(zoom) && zoom > 0.0f;
}

std::optional<float> zoomFromVariant(const QVariant& value)
{
    bool ok = false;
    const float zoom = value.toFloat(&ok);
    if (!ok || !finiteZoom(zoom)) {
        return std::nullopt;
    }
    return zoom;
}

QVariantList zoomsToVariantList(const std::vector<float>& zooms)
{
    QVariantList values;
    values.reserve(static_cast<int>(zooms.size()));
    for (const float zoom : zooms) {
        if (finiteZoom(zoom)) {
            values.push_back(zoom);
        }
    }
    return values;
}

std::vector<float> zoomsFromVariant(const QVariant& value)
{
    std::vector<float> zooms;
    const QVariantList values = value.toList();
    zooms.reserve(static_cast<size_t>(values.size()));
    for (const QVariant& entry : values) {
        if (const auto zoom = zoomFromVariant(entry)) {
            zooms.push_back(*zoom);
        }
    }
    return zooms;
}

cv::Vec3f normalizedOrNan(const cv::Vec3f& vector)
{
    const float n = cv::norm(vector);
    if (!finitePoint(vector) || n <= 1.0e-6f) {
        return {std::numeric_limits<float>::quiet_NaN(),
                std::numeric_limits<float>::quiet_NaN(),
                std::numeric_limits<float>::quiet_NaN()};
    }
    return vector * (1.0f / n);
}

constexpr int kOverviewBarHeightPx = 48;

// Schematic overview of the annotation shown above the cut views: a straight
// line with the control points, replacing the previous volume-rendered top
// strip (no rendering at all). Fixed height; the annotation compresses
// horizontally as it grows. Display-only except Ctrl+right-click on a control
// point, which invokes controlContextRequested with the dot's line position.
class LineAnnotationOverviewBar final : public QWidget
{
public:
    struct ControlDot {
        // For the click callback: the control's line position (in the
        // session's line space, which the controller resolves).
        double linePosition = 0.0;
        // Where the dot is drawn, 0..1 across the bar.
        double fraction = 0.0;
        QColor color;
        // Edge colour; unset draws the fill's darker shade (the default look).
        std::optional<QColor> edge;
        // Dotted edge (the break ring).
        bool dottedEdge = false;
        qreal radius = 4.5;
        // Adjacent-winding link (or adjacent candidate): drawn as a triangle.
        bool triangle = false;
    };

    using QWidget::QWidget;

    std::function<void(double, QPoint)> controlContextRequested;

    // Dots and the gap/damaged pieces come in bar fractions. `positionAnchors`
    // map the dialog's line positions (the current-position marker, clicks
    // on the bar) to fractions (see GeneratedOverviewAnchor); empty means the
    // plain proportional layout.
    // Line ranges as fractions: drawn dimmed, and the approved / stale
    // stretches (a thin underline).
    struct RangeFractions {
        std::vector<std::pair<double, double>> dimmed, approved, stale;
    };

    void setLineData(size_t linePointCount,
                     std::vector<ControlDot> dots,
                     std::vector<std::pair<double, double>> gapFractionRanges,
                     std::vector<std::pair<double, double>> damagedFractionRanges,
                     std::vector<vc3d::line_annotation::GeneratedOverviewAnchor> positionAnchors,
                     std::vector<double> cumulativeArcLength,
                     double totalArcLength,
                     RangeFractions ranges = {})
    {
        _linePointCount = linePointCount;
        _dots = std::move(dots);
        _gapFractionRanges = std::move(gapFractionRanges);
        _damagedFractionRanges = std::move(damagedFractionRanges);
        _ranges = std::move(ranges);
        _anchors = std::move(positionAnchors);
        _cumulativeArcLength = std::move(cumulativeArcLength);
        _totalArcLength = totalArcLength;
        update();
    }

    void setCurrentPosition(double position, const QColor& color)
    {
        _currentPosition = position;
        _currentColor = color;
        update();
    }

    // The bar fraction a line position (dialog line space) is drawn at.
    double fractionForLinePosition(double position) const
    {
        const double arcLength =
            vc3d::line_annotation::generatedArcLengthAt(_cumulativeArcLength, position);
        return vc3d::line_annotation::generatedOverviewFraction(_anchors, arcLength, _totalArcLength);
    }

    std::optional<double> linePositionAtLocalX(qreal x) const
    {
        const qreal inner = innerWidth();
        if (_linePointCount < 2 || inner <= 0.0) {
            return std::nullopt;
        }
        const double t =
            std::clamp((x - kMarginPx) / static_cast<double>(inner), 0.0, 1.0);
        const double arcLength =
            vc3d::line_annotation::generatedOverviewArcLength(_anchors, t, _totalArcLength);
        return vc3d::line_annotation::generatedLinePositionAtArcLength(_cumulativeArcLength, arcLength);
    }

protected:
    void paintEvent(QPaintEvent*) override
    {
        QPainter painter(this);
        painter.fillRect(rect(), Qt::black);
        if (_linePointCount < 2) {
            return;
        }
        painter.setRenderHint(QPainter::Antialiasing, true);
        const qreal midY = height() * 0.5;
        // The baseline, with each gap span replaced (not overdrawn) by the
        // dotted amber of the cut views and each damaged span by their
        // alternating amber and red dashes: no solid pixels remain inside.
        struct Piece {
            qreal x0;
            qreal x1;
            bool damaged;
            bool operator<(const Piece& other) const { return x0 < other.x0; }
        };
        std::vector<Piece> pieces;
        for (const auto& [first, second] : _gapFractionRanges) {
            if (std::isfinite(first) && std::isfinite(second) && second > first) {
                pieces.push_back({xForFraction(first), xForFraction(second), false});
            }
        }
        for (const auto& [first, second] : _damagedFractionRanges) {
            if (std::isfinite(first) && std::isfinite(second) && second > first) {
                pieces.push_back({xForFraction(first), xForFraction(second), true});
            }
        }
        std::sort(pieces.begin(), pieces.end());
        const QPen basePen(QColor(190, 190, 190), 2.0);
        QPen gapPen(vc3d::line_annotation::generatedGapLineColor(255), 2.0);
        gapPen.setCapStyle(Qt::FlatCap);
        gapPen.setStyle(Qt::CustomDashLine);
        gapPen.setDashPattern({vc3d::line_annotation::kSpanDashOn,
                               vc3d::line_annotation::kSpanDashOff});
        QPen damagedPen = gapPen;
        damagedPen.setColor(vc3d::line_annotation::generatedDamagedColor(255));
        qreal cursorX = kMarginPx;
        const qreal lineEndX = width() - kMarginPx;
        for (const auto& piece : pieces) {
            if (piece.x0 > cursorX) {
                painter.setPen(basePen);
                painter.drawLine(QPointF(cursorX, midY), QPointF(piece.x0, midY));
            }
            const qreal from = std::max(cursorX, piece.x0);
            if (piece.x1 > from) {
                painter.setPen(piece.damaged ? damagedPen : gapPen);
                painter.drawLine(QPointF(from, midY), QPointF(piece.x1, midY));
            }
            cursorX = std::max(cursorX, piece.x1);
        }
        if (lineEndX > cursorX) {
            painter.setPen(basePen);
            painter.drawLine(QPointF(cursorX, midY), QPointF(lineEndX, midY));
        }
        // Dimmed ranges: the baseline at half intensity over whatever
        // style lies there.
        painter.setPen(QPen(QColor(0, 0, 0, 140), 3.0));
        for (const auto& [first, second] : _ranges.dimmed) {
            if (std::isfinite(first) && std::isfinite(second) && second > first)
                painter.drawLine(QPointF(xForFraction(first), midY), QPointF(xForFraction(second), midY));
        }
        // Approved (green) and stale (amber) stretches: an underline.
        const auto underline = [&](const std::vector<std::pair<double, double>>& ranges, const QColor& color) {
            painter.setPen(QPen(color, 2.0));
            for (const auto& [first, second] : ranges) {
                if (std::isfinite(first) && std::isfinite(second) && second > first)
                    painter.drawLine(QPointF(xForFraction(first), midY + 5.0), QPointF(xForFraction(second), midY + 5.0));
            }
        };
        underline(_ranges.approved, QColor(60, 220, 110));
        underline(_ranges.stale, QColor(255, 180, 40));

        if (std::isfinite(_currentPosition)) {
            painter.setPen(QPen(_currentColor, 2.0));
            const qreal x = xForLinePosition(_currentPosition);
            painter.drawLine(QPointF(x, 4.0), QPointF(x, height() - 4.0));
        }

        for (const ControlDot& dot : _dots) {
            if (!std::isfinite(dot.fraction)) {
                continue;
            }
            const qreal x = xForFraction(dot.fraction);
            QPen edgePen = dot.edge ? QPen(*dot.edge, 1.5) : QPen(dot.color.darker(150), 1.0);
            if (dot.dottedEdge) {
                edgePen.setStyle(Qt::DotLine);
            }
            painter.setPen(edgePen);
            painter.setBrush(dot.color);
            if (dot.triangle) {
                painter.drawPath(vc3d::line_annotation::generatedTriangleMarkerPath(
                    QPointF(x, midY), dot.radius));
            } else {
                painter.drawEllipse(QPointF(x, midY), dot.radius, dot.radius);
            }
        }
    }

    void mousePressEvent(QMouseEvent* event) override
    {
        if (event->button() == Qt::RightButton &&
            event->modifiers().testFlag(Qt::ControlModifier) &&
            controlContextRequested && _linePointCount >= 2) {
            constexpr qreal kHitRadiusPx = 8.0;
            const qreal x = event->position().x();
            const ControlDot* best = nullptr;
            qreal bestDistance = kHitRadiusPx;
            for (const ControlDot& dot : _dots) {
                if (!std::isfinite(dot.fraction)) {
                    continue;
                }
                const qreal distance = std::abs(xForFraction(dot.fraction) - x);
                if (distance <= bestDistance) {
                    bestDistance = distance;
                    best = &dot;
                }
            }
            if (best) {
                controlContextRequested(best->linePosition,
                                        event->globalPosition().toPoint());
            }
        }
        event->accept();  // display-only otherwise
    }

private:
    static constexpr qreal kMarginPx = 8.0;

    qreal innerWidth() const { return width() - 2.0 * kMarginPx; }

    qreal xForFraction(double fraction) const
    {
        return kMarginPx + static_cast<qreal>(std::clamp(fraction, 0.0, 1.0)) * innerWidth();
    }

    qreal xForLinePosition(double position) const
    {
        const double arcLength =
            vc3d::line_annotation::generatedArcLengthAt(_cumulativeArcLength, position);
        return xForFraction(vc3d::line_annotation::generatedOverviewFraction(
            _anchors, arcLength, _totalArcLength));
    }

    size_t _linePointCount = 0;
    std::vector<ControlDot> _dots;
    std::vector<vc3d::line_annotation::GeneratedOverviewAnchor> _anchors;
    std::vector<double> _cumulativeArcLength;
    double _totalArcLength = 0.0;
    std::vector<std::pair<double, double>> _gapFractionRanges;
    std::vector<std::pair<double, double>> _damagedFractionRanges;
    RangeFractions _ranges;
    double _currentPosition = std::numeric_limits<double>::quiet_NaN();
    QColor _currentColor{0, 245, 255};
};

} // namespace

LineAnnotationDialog::LineAnnotationDialog(ViewerManager* viewerManager,
                                           VolumeSelectorFactory volumeSelectorFactory,
                                           QWidget* parent)
    : QMainWindow(parent)
    , _viewerManager(viewerManager)
{
    setWindowTitle(tr("Line Annotation"));
    setAttribute(Qt::WA_DeleteOnClose);
    resize(900, 700);

    auto* content = new QWidget(this);
    setCentralWidget(content);

    _layout = new QVBoxLayout(content);
    _layout->setContentsMargins(0, 0, 0, 0);
    _layout->setSpacing(0);

    auto* buttonRow = new QWidget(content);
    buttonRow->installEventFilter(this);
    auto* buttonLayout = new QHBoxLayout(buttonRow);
    buttonLayout->setContentsMargins(6, 6, 6, 6);
    buttonLayout->setSpacing(6);

    // Popup menu on a toolbutton rather than a QMenuBar: the dialog can be
    // embedded as a workspace tab, where its own menu bar would stack under
    // the main window's.
    auto* annotationMenuButton = new QToolButton(buttonRow);
    annotationMenuButton->setObjectName(QStringLiteral("lineAnnotationMenuButton"));
    // Classic hamburger glyph; the arrow-style menu indicator would be
    // redundant next to it.
    annotationMenuButton->setText(QStringLiteral("☰"));
    annotationMenuButton->setToolTip(tr("Menu"));
    annotationMenuButton->setStyleSheet(
        QStringLiteral("QToolButton::menu-indicator { image: none; }"));
    annotationMenuButton->setPopupMode(QToolButton::InstantPopup);
    annotationMenuButton->installEventFilter(this);
    auto* annotationMenu = new QMenu(annotationMenuButton);
    annotationMenu->setToolTipsVisible(true);
    _autoReoptimizeAction = annotationMenu->addAction(tr("Auto-reoptimize"));
    _autoReoptimizeAction->setCheckable(true);
    _autoReoptimizeAction->setChecked(true);
    _autoReoptimizeAction->setToolTip(
        tr("Checked: re-optimize the line after every control-point edit.\n"
           "Unchecked: no optimization until \"Reinit reoptimization\" or close."));
    connect(_autoReoptimizeAction, &QAction::toggled, this, [this](bool checked) {
        _overviewLayoutDirty = true;  // the gate reads the mode
        updateOverviewBar();
        emit reoptimizationModeChanged(checked ? ReoptimizationMode::AutoReoptimize
                                               : ReoptimizationMode::NoOptimization);
    });
    annotationMenu->addSeparator();
    _fullOptimizationAction = annotationMenu->addAction(tr("Reinit reoptimization"));
    _fullOptimizationAction->setEnabled(false);
    connect(_fullOptimizationAction, &QAction::triggered, this, [this]() {
        emit fullOptimizationRequested();
    });
    _showAsMeshAction = annotationMenu->addAction(tr("Show as mesh"));
    _showAsMeshAction->setEnabled(false);
    connect(_showAsMeshAction, &QAction::triggered, this, [this]() {
        emit showAsMeshRequested();
    });
    annotationMenu->addSeparator();
    _lasagnaDatasetMenu = annotationMenu->addMenu(tr("Lasagna dataset"));
    _lasagnaDatasetMenu->setToolTipsVisible(true);
    _lasagnaDatasetMenu->menuAction()->setToolTip(
        tr("Select the external normal dataset, used when the normal source is Lasagna."));
    _fiberInferenceDatasetMenu = annotationMenu->addMenu(tr("Fiber dataset"));
    _fiberInferenceDatasetMenu->setToolTipsVisible(true);
    _fiberInferenceDatasetMenu->menuAction()->setToolTip(
        tr("Select the fiber inference dataset used for line annotation."));
    _normalSourceMenu = annotationMenu->addMenu(tr("Tracing / annotation normals"));
    _normalSourceMenu->setToolTipsVisible(true);
    _normalSourceMenu->menuAction()->setToolTip(
        tr("The normal source is saved with the project.\n"
           "Select Lasagna explicitly to use the attached Lasagna normal volume instead."));
    {
        // Fiber model backend: the neural fiber-follow model (a vesuvius
        // checkpoint, run by the Python environment VC3D was started from)
        // instead of the native tracer, for extrapolation and traced spans.
        auto* fiberFollowMenu = annotationMenu->addMenu(tr("Fiber follow model"));
        fiberFollowMenu->setToolTipsVisible(true);
        _fiberFollowEnabledAction = fiberFollowMenu->addAction(tr("Use for the Fiber model"));
        _fiberFollowEnabledAction->setCheckable(true);
        _fiberFollowEnabledAction->setToolTip(
            tr("Trace and extrapolate Fiber model lines with the fiber-follow model. "
               "Uses the default Hugging Face model unless a checkpoint override is selected."));
        connect(_fiberFollowEnabledAction, &QAction::toggled, this, [this](bool checked) {
            QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
            settings.setValue(vc3d::settings::line_annotation::FIBER_FOLLOW_ENABLED, checked);
            updateFiberFollowMenu();
            emit fiberFollowSettingsChanged();
        });
        auto* confidenceRow = new QWidget(fiberFollowMenu);
        auto* confidenceLayout = new QHBoxLayout(confidenceRow);
        confidenceLayout->setContentsMargins(12, 4, 12, 4);
        confidenceLayout->addWidget(new QLabel(tr("Confidence"), confidenceRow));
        _fiberFollowConfidenceSpin = new QDoubleSpinBox(confidenceRow);
        _fiberFollowConfidenceSpin->setObjectName(QStringLiteral("fiberFollowConfidenceSpin"));
        _fiberFollowConfidenceSpin->setRange(0.0, 1.0);
        _fiberFollowConfidenceSpin->setDecimals(2);
        _fiberFollowConfidenceSpin->setSingleStep(0.05);
        _fiberFollowConfidenceSpin->setKeyboardTracking(false);
        _fiberFollowConfidenceSpin->setToolTip(tr("Minimum confidence for subsequent model traces. Lower values allow longer, less certain traces."));
        confidenceLayout->addWidget(_fiberFollowConfidenceSpin);
        auto* confidenceAction = new QWidgetAction(fiberFollowMenu);
        confidenceAction->setDefaultWidget(confidenceRow);
        fiberFollowMenu->addAction(confidenceAction);
        connect(_fiberFollowConfidenceSpin, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [this](double value) {
            QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
            settings.setValue(vc3d::settings::line_annotation::FIBER_FOLLOW_CONFIDENCE, value);
            emit fiberFollowConfidenceChanged();
        });
        _fiberFollowCheckpointAction = fiberFollowMenu->addAction(tr("Checkpoint…"));
        connect(_fiberFollowCheckpointAction, &QAction::triggered, this, [this]() {
            chooseFiberFollowCheckpoint();
        });
        auto* defaultCheckpoint = fiberFollowMenu->addAction(tr("Use default Hugging Face model"));
        connect(defaultCheckpoint, &QAction::triggered, this, [this]() {
            QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
            settings.remove(vc3d::settings::line_annotation::FIBER_FOLLOW_CHECKPOINT);
            updateFiberFollowMenu();
            emit fiberFollowSettingsChanged();
        });
        _fiberFollowPythonAction = fiberFollowMenu->addAction(tr("Python…"));
        connect(_fiberFollowPythonAction, &QAction::triggered, this, [this]() {
            QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
            const QString current = vc3d::pythonExecutableForServices(
                settings.value(vc3d::settings::line_annotation::FIBER_FOLLOW_PYTHON).toString());
            const QString path = QFileDialog::getOpenFileName(
                this, tr("Python for the fiber-follow model"), current, tr("All files (*)"));
            if (path.isEmpty()) {
                return;
            }
            settings.setValue(vc3d::settings::line_annotation::FIBER_FOLLOW_PYTHON, path);
            updateFiberFollowMenu();
            emit fiberFollowSettingsChanged();
        });
        auto* autoPython = fiberFollowMenu->addAction(tr("Use VC3D's Python environment"));
        connect(autoPython, &QAction::triggered, this, [this]() {
            QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
            settings.remove(vc3d::settings::line_annotation::FIBER_FOLLOW_PYTHON);
            updateFiberFollowMenu();
            emit fiberFollowSettingsChanged();
        });
    }
    annotationMenu->addSeparator();
    // Length / Extrapolation live in the menu as embedded label+spinbox rows
    // (QWidgetAction); editing them does not close the menu. Spinbox edits are
    // uncommitted until the row's Apply button: the getters return the applied
    // values, and reopening the menu reverts any abandoned edit.
    const auto addSpinBoxMenuRow = [annotationMenu](const QString& label,
                                                    QSpinBox* spin) -> QPushButton* {
        auto* row = new QWidget(annotationMenu);
        auto* rowLayout = new QHBoxLayout(row);
        rowLayout->setContentsMargins(28, 3, 12, 3);
        rowLayout->setSpacing(8);
        rowLayout->addWidget(new QLabel(label, row));
        rowLayout->addStretch(1);
        spin->setParent(row);
        rowLayout->addWidget(spin);
        auto* apply = new QPushButton(QObject::tr("Apply"), row);
        apply->setEnabled(false);
        rowLayout->addWidget(apply);
        auto* action = new QWidgetAction(annotationMenu);
        action->setDefaultWidget(row);
        annotationMenu->addAction(action);
        return apply;
    };
    {
        QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
        _appliedInitialCenterlineLengthVx =
            settings.value(vc3d::settings::line_annotation::INITIAL_CENTERLINE_LENGTH_VX,
                           vc3d::settings::line_annotation::INITIAL_CENTERLINE_LENGTH_VX_DEFAULT)
                .toInt();
        _appliedExtrapolationDistanceVx =
            settings.value(
                vc3d::settings::line_annotation::EXTRAPOLATION_DISTANCE_VX,
                vc3d::settings::line_annotation::EXTRAPOLATION_DISTANCE_VX_DEFAULT)
                .toInt();
        _appliedBreakExtrapolationDistanceVx =
            vc3d::settings::line_annotation::breakExtrapolationDistanceVx(settings);
    }
    _initialCenterlineLengthSpin = new QSpinBox;
    _initialCenterlineLengthSpin->setObjectName(
        QStringLiteral("lineAnnotationInitialCenterlineLengthSpinBox"));
    _initialCenterlineLengthSpin->setRange(100, 1000000);
    _initialCenterlineLengthSpin->setSingleStep(100);
    _initialCenterlineLengthSpin->setSuffix(tr(" vx"));
    _initialCenterlineLengthSpin->setToolTip(
        tr("Total length of a newly generated centerline, split equally around the seed."));
    _initialCenterlineLengthSpin->setValue(_appliedInitialCenterlineLengthVx);
    // Read back rather than trusting the setting: a stale or hand-edited value
    // outside the spinbox range would otherwise reach the optimizer unclamped
    // while the row displayed the clamped one.
    _appliedInitialCenterlineLengthVx = _initialCenterlineLengthSpin->value();
    auto* lengthApply = addSpinBoxMenuRow(tr("Length"), _initialCenterlineLengthSpin);
    connect(_initialCenterlineLengthSpin,
            qOverload<int>(&QSpinBox::valueChanged),
            this,
            [this, lengthApply](int value) {
                lengthApply->setEnabled(value != _appliedInitialCenterlineLengthVx);
            });
    connect(lengthApply, &QPushButton::clicked, this, [this, lengthApply]() {
        _appliedInitialCenterlineLengthVx = _initialCenterlineLengthSpin->value();
        QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
        settings.setValue(vc3d::settings::line_annotation::INITIAL_CENTERLINE_LENGTH_VX,
                          _appliedInitialCenterlineLengthVx);
        lengthApply->setEnabled(false);
    });
    _extrapolationDistanceSpin = new QSpinBox;
    _extrapolationDistanceSpin->setObjectName(
        QStringLiteral("lineAnnotationExtrapolationDistanceSpinBox"));
    _extrapolationDistanceSpin->setRange(0, 1000000);
    _extrapolationDistanceSpin->setSingleStep(100);
    _extrapolationDistanceSpin->setSuffix(tr(" vx"));
    _extrapolationDistanceSpin->setToolTip(
        tr("Distance generated beyond each outer control point."));
    _extrapolationDistanceSpin->setValue(_appliedExtrapolationDistanceVx);
    _appliedExtrapolationDistanceVx = _extrapolationDistanceSpin->value();
    auto* extrapolationApply =
        addSpinBoxMenuRow(tr("Extrapolation"), _extrapolationDistanceSpin);
    connect(_extrapolationDistanceSpin,
            qOverload<int>(&QSpinBox::valueChanged),
            this,
            [this, extrapolationApply](int value) {
                extrapolationApply->setEnabled(value != _appliedExtrapolationDistanceVx);
            });
    connect(extrapolationApply, &QPushButton::clicked, this, [this, extrapolationApply]() {
        _appliedExtrapolationDistanceVx = _extrapolationDistanceSpin->value();
        QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
        settings.setValue(vc3d::settings::line_annotation::EXTRAPOLATION_DISTANCE_VX,
                          _appliedExtrapolationDistanceVx);
        extrapolationApply->setEnabled(false);
        emit extrapolationDistanceChanged(_appliedExtrapolationDistanceVx);
    });
    _breakExtrapolationDistanceSpin = new QSpinBox;
    _breakExtrapolationDistanceSpin->setObjectName(
        QStringLiteral("lineAnnotationBreakExtrapolationDistanceSpinBox"));
    _breakExtrapolationDistanceSpin->setRange(
        vc3d::settings::line_annotation::BREAK_EXTRAPOLATION_DISTANCE_VX_MIN,
        vc3d::settings::line_annotation::BREAK_EXTRAPOLATION_DISTANCE_VX_MAX);
    _breakExtrapolationDistanceSpin->setSingleStep(100);
    _breakExtrapolationDistanceSpin->setSuffix(tr(" vx"));
    _breakExtrapolationDistanceSpin->setToolTip(
        tr("Length of the straight ray generated beyond a lone break point or a "
           "kollesis termination, instead of the model's extrapolation."));
    _breakExtrapolationDistanceSpin->setValue(_appliedBreakExtrapolationDistanceVx);
    _appliedBreakExtrapolationDistanceVx = _breakExtrapolationDistanceSpin->value();
    auto* breakExtrapolationApply =
        addSpinBoxMenuRow(tr("Break extrapolation"), _breakExtrapolationDistanceSpin);
    connect(_breakExtrapolationDistanceSpin,
            qOverload<int>(&QSpinBox::valueChanged),
            this,
            [this, breakExtrapolationApply](int value) {
                breakExtrapolationApply->setEnabled(value != _appliedBreakExtrapolationDistanceVx);
            });
    connect(breakExtrapolationApply, &QPushButton::clicked, this, [this, breakExtrapolationApply]() {
        _appliedBreakExtrapolationDistanceVx = _breakExtrapolationDistanceSpin->value();
        QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
        settings.setValue(vc3d::settings::line_annotation::BREAK_EXTRAPOLATION_DISTANCE_VX,
                          _appliedBreakExtrapolationDistanceVx);
        breakExtrapolationApply->setEnabled(false);
        emit breakExtrapolationDistanceChanged(_appliedBreakExtrapolationDistanceVx);
    });
    // Reopening the menu discards uncommitted edits (setValue back to the
    // applied values also re-disables the Apply buttons via valueChanged).
    // Max extrap CP dist: a menu row like the two above, but applied as it is
    // edited (it only moves a placement limit, nothing is re-solved).
    auto* maxDistanceRow = new QWidget(annotationMenu);
    auto* maxDistanceLayout = new QHBoxLayout(maxDistanceRow);
    maxDistanceLayout->setContentsMargins(28, 3, 12, 3);
    maxDistanceLayout->setSpacing(8);
    auto* maxDistanceLabel = new QLabel(tr("Max extrap CP dist"), maxDistanceRow);
    const QString maxDistanceTooltip = tr(
        "Maximum optimized-line arclength in base voxels for placing a control "
        "point beyond either outermost control point; 0 means unlimited.");
    maxDistanceLabel->setToolTip(maxDistanceTooltip);
    maxDistanceLayout->addWidget(maxDistanceLabel);
    maxDistanceLayout->addStretch(1);
    _maxControlPointExtrapolationDistanceSpin = new QSpinBox(maxDistanceRow);
    _maxControlPointExtrapolationDistanceSpin->setObjectName(
        QStringLiteral("lineAnnotationMaxControlDistanceSpinBox"));
    _maxControlPointExtrapolationDistanceSpin->setRange(0, 1000000);
    _maxControlPointExtrapolationDistanceSpin->setValue(0);
    _maxControlPointExtrapolationDistanceSpin->setSuffix(tr(" base vx"));
    _maxControlPointExtrapolationDistanceSpin->setSpecialValueText(tr("unlimited"));
    _maxControlPointExtrapolationDistanceSpin->setToolTip(maxDistanceTooltip);
    {
        QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
        _maxControlPointExtrapolationDistanceSpin->setValue(
            settings.value(vc3d::settings::line_annotation::MAX_CONTROL_POINT_DISTANCE_VX,
                           vc3d::settings::line_annotation::MAX_CONTROL_POINT_DISTANCE_VX_DEFAULT)
                .toInt());
    }
    maxDistanceLayout->addWidget(_maxControlPointExtrapolationDistanceSpin);
    {
        auto* action = new QWidgetAction(annotationMenu);
        action->setDefaultWidget(maxDistanceRow);
        annotationMenu->addAction(action);
    }
    connect(_maxControlPointExtrapolationDistanceSpin,
            qOverload<int>(&QSpinBox::valueChanged),
            this,
            [this](int value) {
                QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
                settings.setValue(vc3d::settings::line_annotation::MAX_CONTROL_POINT_DISTANCE_VX,
                                  value);
                // The allowance also positions the keyboard pan's synthetic
                // boundary targets; rebase a running pan onto the new ones.
                rebaseArrowPanTargets();
                updateGeneratedDynamicOverlaysFast(false, false);
            });
    connect(annotationMenu, &QMenu::aboutToShow, this,
            [this, lengthApply, extrapolationApply, breakExtrapolationApply]() {
        _initialCenterlineLengthSpin->setValue(_appliedInitialCenterlineLengthVx);
        _extrapolationDistanceSpin->setValue(_appliedExtrapolationDistanceVx);
        _breakExtrapolationDistanceSpin->setValue(_appliedBreakExtrapolationDistanceVx);
        lengthApply->setEnabled(false);
        extrapolationApply->setEnabled(false);
        breakExtrapolationApply->setEnabled(false);
    });
    annotationMenu->addSeparator();
    _mirrorCursorAction = annotationMenu->addAction(tr("Mirror cursor across panes"));
    _mirrorCursorAction->setCheckable(true);
    {
        QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
        _mirrorCursorAction->setChecked(
            settings
                .value(vc3d::settings::line_annotation::MIRROR_CURSOR_ACROSS_PANES,
                       vc3d::settings::line_annotation::MIRROR_CURSOR_ACROSS_PANES_DEFAULT)
                .toBool());
    }
    _mirrorCursorAction->setToolTip(
        tr("Checked: hovering one generated pane draws the cursor cross in the other three.\n"
           "Unchecked: the cross stays in the hovered pane."));
    connect(_mirrorCursorAction, &QAction::toggled, this, [this](bool checked) {
        QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
        settings.setValue(vc3d::settings::line_annotation::MIRROR_CURSOR_ACROSS_PANES, checked);
        applyLinkedCursorMirroringToPanes();
    });
    auto* openEditableAction = annotationMenu->addAction(tr("Open fibers editable"));
    openEditableAction->setCheckable(true);
    {
        QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
        openEditableAction->setChecked(
            settings
                .value(vc3d::settings::line_annotation::OPEN_FIBERS_EDITABLE,
                       vc3d::settings::line_annotation::OPEN_FIBERS_EDITABLE_DEFAULT)
                .toBool());
    }
    openEditableAction->setToolTip(
        tr("Checked: stored fibers open with editing enabled.\n"
           "Unchecked: they open read-only until Enable editing is clicked."));
    connect(openEditableAction, &QAction::toggled, this, [](bool checked) {
        QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
        settings.setValue(vc3d::settings::line_annotation::OPEN_FIBERS_EDITABLE, checked);
    });
    _resetViewsAction = annotationMenu->addAction(tr("Reset views"));
    _resetViewsAction->setEnabled(false);
    connect(_resetViewsAction, &QAction::triggered, this, [this]() {
        resetGeneratedViews();
    });
    annotationMenu->addSeparator();
    auto* clearCorrectionsAction = annotationMenu->addAction(tr("Clear all normals and dirs"));
    connect(clearCorrectionsAction, &QAction::triggered,
            this, &LineAnnotationDialog::clearFiberCorrectionsRequested);
    annotationMenuButton->setMenu(annotationMenu);
    buttonLayout->addWidget(annotationMenuButton);

    if (volumeSelectorFactory) {
        if (auto* volumeSelector = volumeSelectorFactory(buttonRow)) {
            volumeSelector->installEventFilter(this);
            buttonLayout->addWidget(volumeSelector);
        }
    }

    _fiberOptimizationCombo = new QComboBox(buttonRow);
    _fiberOptimizationCombo->setObjectName(
        QStringLiteral("lineAnnotationFiberOptimizationModeCombo"));
    _fiberOptimizationCombo->addItem(
        tr("Lasagna"),
        static_cast<int>(vc3d::line_annotation::FiberOptimizationMode::Lasagna));
    _fiberOptimizationCombo->addItem(
        tr("Fiber model"),
        static_cast<int>(vc3d::line_annotation::FiberOptimizationMode::NativeFiberTrace3d));
    installComboEventFilter(_fiberOptimizationCombo, this);
    buttonLayout->addWidget(_fiberOptimizationCombo);
    connect(_fiberOptimizationCombo,
            qOverload<int>(&QComboBox::currentIndexChanged),
            this,
            [this](int) {
                emit fiberOptimizationModeChanged(fiberOptimizationMode());
            });

    rebuildDatasetMenus();
    updateFiberFollowMenu();

    auto* toggleVolumeOverlay = annotationMenu->addAction(tr("Toggle volume overlay"));
    toggleVolumeOverlay->setShortcut(QKeySequence(Qt::CTRL | Qt::Key_Space));
    toggleVolumeOverlay->setShortcutContext(Qt::WindowShortcut);
    toggleVolumeOverlay->setAutoRepeat(false);
    addAction(toggleVolumeOverlay);
    connect(toggleVolumeOverlay, &QAction::triggered, this,
            &LineAnnotationDialog::volumeOverlayToggleRequested);

    buttonLayout->addWidget(new QLabel(tr("Fiber width"), buttonRow));
    _fiberWidthSpin = new QDoubleSpinBox(buttonRow);
    _fiberWidthSpin->setObjectName("fiberWidthSpin");
    _fiberWidthSpin->setRange(0, 1000000);
    _fiberWidthSpin->setDecimals(2);
    _fiberWidthSpin->setSuffix(tr(" base vx"));
    _fiberWidthSpin->setSpecialValueText(tr("unset"));
    _fiberWidthSpin->setKeyboardTracking(false);
    buttonLayout->addWidget(_fiberWidthSpin);
    connect(_fiberWidthSpin, qOverload<double>(&QDoubleSpinBox::valueChanged), this,
            &LineAnnotationDialog::fiberWidthChanged);
    buttonLayout->addWidget(new QLabel(tr("CP angle offset"), buttonRow));
    _controlAngleSpin = new QDoubleSpinBox(buttonRow);
    _controlAngleSpin->setObjectName("controlDisplayAngleSpin");
    _controlAngleSpin->setRange(-180, 180);
    _controlAngleSpin->setDecimals(2);
    _controlAngleSpin->setSuffix(tr(" deg"));
    _controlAngleSpin->setKeyboardTracking(false);
    _controlAngleSpin->setEnabled(false);
    buttonLayout->addWidget(_controlAngleSpin);
    connect(_controlAngleSpin, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [this](double value) {
        if (_angleControlIndex) emit controlDisplayAngleChanged(*_angleControlIndex, value * _displayTangentSign);
    });
    _showFiberWidthAction = annotationMenu->addAction(tr("Show fiber width"));
    _showFiberNormalAction = annotationMenu->addAction(tr("Show cross-section normal guide"));
    for (auto* action : {_showFiberWidthAction, _showFiberNormalAction}) {
        action->setCheckable(true);
        QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
        const QString key = action == _showFiberWidthAction
            ? "lineAnnotation/showFiberWidth" : "lineAnnotation/showFiberNormalGuide";
        action->setChecked(settings.value(key, true).toBool());
        connect(action, &QAction::toggled, this, [this, key](bool checked) {
            QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
            settings.setValue(key, checked);
            updateFiberDisplayControlsAndGuides();
        });
    }

    fitToolbarSpinBoxes();
    {
        QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
        const double savedArrowPanSpeed =
            settings.value(vc3d::settings::line_annotation::ARROW_PAN_SPEED_VX,
                           vc3d::settings::line_annotation::ARROW_PAN_SPEED_VX_DEFAULT)
                .toDouble();
        _arrowPanCruiseSpeed =
            (std::isfinite(savedArrowPanSpeed) && savedArrowPanSpeed > 0.0)
                ? std::clamp(savedArrowPanSpeed,
                             vc3d::line_annotation::kGeneratedArrowPanMinimumSpeed,
                             vc3d::line_annotation::kGeneratedArrowPanMaximumSpeed)
                : vc3d::line_annotation::kGeneratedArrowPanDefaultSpeed;
    }
    // Belt and braces for focus loss: ActivationChange delivery varies by
    // window manager, so the application-state signal (which fires whenever the
    // whole app loses focus, e.g. Alt-Tab to another program) backs it up.
    connect(qGuiApp,
            &QGuiApplication::applicationStateChanged,
            this,
            [this](Qt::ApplicationState state) {
                if (state != Qt::ApplicationActive) {
                    stopArrowPanForFocusLoss();
                }
            });
    auto* tagsLabel = new QLabel(tr("Tags:"), buttonRow);
    tagsLabel->installEventFilter(this);
    buttonLayout->addWidget(tagsLabel);
    _tagRowWidget = new QWidget(buttonRow);
    _tagRowWidget->installEventFilter(this);
    _tagRowWidget->setStyleSheet(QStringLiteral(
        "QToolButton#lineAnnotationTagButton {"
        " border: 1px solid rgba(128, 128, 128, 140); border-radius: 9px;"
        " padding: 2px 10px; background: transparent; }"
        "QToolButton#lineAnnotationTagButton:checked {"
        " background-color: rgb(0, 190, 210); border-color: rgb(0, 190, 210);"
        " color: black; font-weight: 600; }"
        "QToolButton#lineAnnotationTagButton:disabled {"
        " border-color: rgba(128, 128, 128, 70); }"));
    _tagRowLayout = new QHBoxLayout(_tagRowWidget);
    _tagRowLayout->setContentsMargins(0, 0, 0, 0);
    _tagRowLayout->setSpacing(4);
    buttonLayout->addWidget(_tagRowWidget);
    setFiberTags({}, {}, false);
    // The side-strip intersection query still runs (it feeds the fiber-
    // intersection X markers); we just no longer show a progress indicator.
    // _sideStripIntersectionProgress stays null and its setters no-op.
    _enableEditingButton = new QPushButton(tr("Enable editing"), buttonRow);
    _enableEditingButton->setObjectName(QStringLiteral("lineAnnotationEnableEditingButton"));
    _enableEditingButton->setToolTip(
        tr("Stored fibers open read-only, so opening one never re-solves or rewrites it. "
           "Enable editing to change it, or check \"Open fibers editable\" in the menu."));
    _enableEditingButton->hide();
    buttonLayout->addWidget(_enableEditingButton);
    connect(_enableEditingButton, &QPushButton::clicked, this, &LineAnnotationDialog::editingRequested);
    // Approval window: a stretch between two arbitrary points of the line and
    // its state, once for the geometry and once for the normals.
    _approvalPanel = new QWidget(buttonRow);
    _approvalPanel->setObjectName(QStringLiteral("lineAnnotationApprovalPanel"));
    {
        auto* layout = new QHBoxLayout(_approvalPanel);
        layout->setContentsMargins(0, 0, 0, 0);
        layout->setSpacing(4);
        const auto bound = [&](const QString& text, const QString& tip, const char* name, int which) {
            auto* button = new QPushButton(text, _approvalPanel);
            button->setObjectName(QLatin1String(name));
            button->setToolTip(tip);
            layout->addWidget(button);
            connect(button, &QPushButton::clicked, this, [this, which]() {
                emit approvalSelectionBoundRequested(which, _currentLinePosition);
            });
        };
        bound(tr("Start here"), tr("The stretch starts at the current position of the line."),
              "lineAnnotationApprovalStart", 0);
        bound(tr("End here"), tr("The stretch ends at the current position of the line."),
              "lineAnnotationApprovalEnd", 1);
        bound(tr("Whole fiber"), tr("The stretch is the whole annotated line."), "lineAnnotationApprovalWhole", 2);
        const auto state = [&](const QString& label, const char* name, int aspect) {
            layout->addWidget(new QLabel(label, _approvalPanel));
            auto* combo = new QComboBox(_approvalPanel);
            combo->setObjectName(QLatin1String(name));
            combo->addItems({tr("undefined"), tr("approved"), tr("broken")});
            combo->setToolTip(tr("State of the selected stretch. Approved: the solver uses it as shown. Broken: the "
                                 "solver removes it. Stored at once."));
            layout->addWidget(combo);
            connect(combo, qOverload<int>(&QComboBox::activated), this, [this, aspect](int index) {
                emit approvalStateRequested(aspect, index);
            });
            return combo;
        };
        _approvalGeometryCombo = state(tr("Geometry:"), "lineAnnotationApprovalGeometry", 0);
        _approvalNormalsCombo = state(tr("Normals:"), "lineAnnotationApprovalNormals", 1);
        _approvalLabel = new QLabel(_approvalPanel);
        _approvalLabel->setObjectName(QStringLiteral("lineAnnotationApprovalLabel"));
        layout->addWidget(_approvalLabel);
        _approvalStopButton = new QPushButton(tr("Stop iterative"), _approvalPanel);
        _approvalStopButton->setObjectName(QStringLiteral("lineAnnotationApprovalStopIterative"));
        _approvalStopButton->setToolTip(tr("Stop iterative annotation and close this window; closing it otherwise "
                                           "(Esc) opens the next stretch."));
        _approvalStopButton->hide();
        layout->addWidget(_approvalStopButton);
        connect(_approvalStopButton, &QPushButton::clicked, this, [this]() {
            // Stopped first, so that the closing window opens nothing.
            emit iterativeStopRequested();
            close();
        });
    }
    // A row of its own under the tool row, which has no room left for it.
    static_cast<QHBoxLayout*>(_approvalPanel->layout())->addStretch(1);
    _approvalPanel->layout()->setContentsMargins(6, 2, 6, 2);
    _approvalPanel->hide();
    _layout->insertWidget(0, _approvalPanel, 0);
    _fiberNameLabel = new QLabel(buttonRow);
    _fiberNameLabel->setObjectName(QStringLiteral("lineAnnotationFiberNameLabel"));
    _fiberNameLabel->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
    _fiberNameLabel->setTextInteractionFlags(Qt::TextSelectableByMouse);
    _fiberNameLabel->setMinimumWidth(0);
    _fiberNameLabel->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Preferred);
    _fiberNameLabel->installEventFilter(this);
    buttonLayout->addWidget(_fiberNameLabel, 1);
    _fibers3DButton = new QToolButton(buttonRow);
    _fibers3DButton->setText(tr("Fibers 3D"));
    _fibers3DButton->setObjectName(QStringLiteral("lineAnnotationFibers3D"));
    _fibers3DButton->setCheckable(true);
    _fibers3DButton->setEnabled(false);
    _fibers3DButton->setToolTip(tr("Show the open fiber and current position in 3D"));
    buttonLayout->addWidget(_fibers3DButton);
    // Span the workspace header across its docks as well as the CT panes;
    // its controls must not impose a wide minimum on the CT column alone.
    setMenuWidget(buttonRow);
    _fiberTraceStatus = new QWidget(content);
    _fiberTraceStatus->setObjectName(QStringLiteral("fiberTraceStatus"));
    auto* traceLayout = new QVBoxLayout(_fiberTraceStatus);
    traceLayout->setContentsMargins(8, 4, 8, 4);
    auto* traceRow = new QHBoxLayout;
    _fiberTraceProgress = new QProgressBar(_fiberTraceStatus);
    _fiberTraceProgress->setRange(0, 0);
    _fiberTraceProgress->setFixedWidth(80);
    _fiberTraceProgress->setTextVisible(false);
    traceRow->addWidget(_fiberTraceProgress);
    _fiberTraceStatusText = new QLabel(_fiberTraceStatus);
    _fiberTraceStatusText->setTextFormat(Qt::PlainText);
    _fiberTraceStatusText->setWordWrap(true);
    _fiberTraceStatusText->setTextInteractionFlags(Qt::TextSelectableByMouse);
    traceRow->addWidget(_fiberTraceStatusText, 1);
    auto* traceDetailsButton = new QToolButton(_fiberTraceStatus);
    traceDetailsButton->setText(tr("Details"));
    traceDetailsButton->setCheckable(true);
    traceRow->addWidget(traceDetailsButton);
    traceLayout->addLayout(traceRow);
    _fiberTraceDetails = new QPlainTextEdit(_fiberTraceStatus);
    _fiberTraceDetails->setReadOnly(true);
    _fiberTraceDetails->setMaximumBlockCount(500);
    _fiberTraceDetails->setMaximumHeight(140);
    _fiberTraceDetails->hide();
    traceLayout->addWidget(_fiberTraceDetails);
    connect(traceDetailsButton, &QToolButton::toggled, _fiberTraceDetails, &QWidget::setVisible);
    _fiberTraceTimer = new QTimer(this);
    _fiberTraceTimer->setInterval(1000);
    connect(_fiberTraceTimer, &QTimer::timeout, this, [this]() {
        setFiberTraceProgress(_fiberTraceSummary);
    });
    _fiberTraceStatus->hide();
    _layout->addWidget(_fiberTraceStatus, 0);
    installGeneratedViewShortcuts();

    _mdiArea = new QMdiArea(content);
    _mdiArea->installEventFilter(this);
    _layout->addWidget(_mdiArea);
    addPaneBorder(_mdiArea);

    restoreWindowGeometry();
    restoreGeneratedViewStateSettings();
}

void LineAnnotationDialog::showWithSavedGeometry()
{
    if (_workspaceEmbedded) {
        show();
        return;
    }
    if (_restoredWindowGeometry) {
        show();
    } else {
        showMaximized();
    }
}

LineAnnotationDialog::ReoptimizationMode LineAnnotationDialog::reoptimizationMode() const
{
    if (_autoReoptimizeAction && !_autoReoptimizeAction->isChecked()) {
        return ReoptimizationMode::NoOptimization;
    }
    return ReoptimizationMode::AutoReoptimize;
}

int LineAnnotationDialog::initialCenterlineLengthVx() const
{
    return _appliedInitialCenterlineLengthVx;
}

int LineAnnotationDialog::extrapolationDistanceVx() const
{
    return _appliedExtrapolationDistanceVx;
}

int LineAnnotationDialog::breakExtrapolationDistanceVx() const
{
    return _appliedBreakExtrapolationDistanceVx;
}

vc3d::line_annotation::FiberOptimizationMode
LineAnnotationDialog::fiberOptimizationMode() const
{
    if (!_fiberOptimizationCombo) {
        return vc3d::line_annotation::FiberOptimizationMode::Lasagna;
    }
    return static_cast<vc3d::line_annotation::FiberOptimizationMode>(
        _fiberOptimizationCombo->currentData().toInt());
}

void LineAnnotationDialog::setFiberOptimizationMode(
    vc3d::line_annotation::FiberOptimizationMode mode)
{
    if (!_fiberOptimizationCombo) {
        return;
    }
    const QSignalBlocker blocker(_fiberOptimizationCombo);
    const int index = _fiberOptimizationCombo->findData(static_cast<int>(mode));
    if (index >= 0) {
        _fiberOptimizationCombo->setCurrentIndex(index);
    }
}

void LineAnnotationDialog::setLasagnaDatasetOptions(
    std::vector<std::pair<std::string, std::string>> options,
    const std::string& selectedLocation)
{
    _lasagnaDatasetOptions = std::move(options);
    _selectedLasagnaDatasetLocation = selectedLocation;
    rebuildDatasetMenus();
}

void LineAnnotationDialog::setFiberInferenceDatasetOptions(
    std::vector<std::pair<std::string, std::string>> options,
    const std::string& selectedLocation)
{
    _fiberInferenceDatasetOptions = std::move(options);
    _selectedFiberInferenceDatasetLocation = selectedLocation;
    rebuildDatasetMenus();
}

void LineAnnotationDialog::chooseFiberFollowCheckpoint()
{
    QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
    const QString current = settings.value(vc3d::settings::line_annotation::FIBER_FOLLOW_CHECKPOINT).toString();
    const QString path = QFileDialog::getOpenFileName(
        this, tr("Fiber-follow checkpoint"), current.isEmpty() ? QString() : QFileInfo(current).absolutePath(),
        tr("Checkpoints (*.pt *.pth);;All files (*)"));
    if (path.isEmpty()) {
        return;
    }
    settings.setValue(vc3d::settings::line_annotation::FIBER_FOLLOW_CHECKPOINT, path);
    updateFiberFollowMenu();
    emit fiberFollowSettingsChanged();
}

void LineAnnotationDialog::setModelOnlySession(bool enabled)
{
    _modelOnlySession = enabled;
    updateFiberFollowMenu();
}

void LineAnnotationDialog::updateFiberFollowMenu()
{
    if (!_fiberFollowEnabledAction) {
        return;
    }
    QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
    namespace keys = vc3d::settings::line_annotation;
    const QString checkpoint = settings.value(keys::FIBER_FOLLOW_CHECKPOINT).toString();
    const bool enabled = _modelOnlySession || settings.value(keys::FIBER_FOLLOW_ENABLED, keys::FIBER_FOLLOW_ENABLED_DEFAULT).toBool();
    _fiberFollowEnabledAction->setEnabled(!_modelOnlySession);
    _fiberFollowEnabledAction->setText(_modelOnlySession
        ? tr("Enabled for this model annotation session") : tr("Use for the Fiber model"));
    if (_fiberFollowConfidenceSpin) {
        QSignalBlocker block(_fiberFollowConfidenceSpin);
        _fiberFollowConfidenceSpin->setValue(settings.value(keys::FIBER_FOLLOW_CONFIDENCE,
            keys::FIBER_FOLLOW_CONFIDENCE_DEFAULT).toDouble());
    }
    {
        QSignalBlocker block(_fiberFollowEnabledAction);
        _fiberFollowEnabledAction->setChecked(enabled);
    }
    _fiberFollowCheckpointAction->setText(checkpoint.isEmpty()
        ? tr("Checkpoint: default (Hugging Face)…")
        : tr("Checkpoint: %1…").arg(QFileInfo(checkpoint).fileName()));
    _fiberFollowCheckpointAction->setToolTip(checkpoint.isEmpty()
        ? tr("Uses the service's default Hugging Face model. Click to choose a local checkpoint override.")
        : checkpoint);
    const QString configured = settings.value(keys::FIBER_FOLLOW_PYTHON).toString();
    const QString python = vc3d::pythonExecutableForServices(configured);
    _fiberFollowPythonAction->setText(configured.isEmpty()
        ? tr("Python: %1 (VC3D's environment)…").arg(python)
        : tr("Python: %1…").arg(python));
    if (_fiberOptimizationCombo) {
        const int index = _fiberOptimizationCombo->findData(
            static_cast<int>(vc3d::line_annotation::FiberOptimizationMode::NativeFiberTrace3d));
        if (index >= 0) {
            _fiberOptimizationCombo->setItemText(
                index, enabled ? tr("Fiber model (fiber follow)") : tr("Fiber model"));
        }
    }
}

void LineAnnotationDialog::setNormalSource(const std::string& source)
{
    _normalSource = source;
    rebuildDatasetMenus();
}

void LineAnnotationDialog::rebuildDatasetMenus()
{
    if (_normalSourceMenu) {
        _normalSourceMenu->clear();
        const auto selected = QString::fromStdString(_normalSource);
        for (const auto& [key, label] : std::vector<std::pair<QString, QString>>{
                 {QStringLiteral("fiber"), tr("Predicted fiber normals")},
                 {QStringLiteral("lasagna"), tr("Lasagna normals")}}) {
            auto* action = _normalSourceMenu->addAction(label);
            action->setCheckable(true);
            action->setChecked(selected == key);
            connect(action, &QAction::triggered, this, [this, key]() {
                emit normalSourceSelectionChanged(key.toStdString());
            });
        }
    }
    auto populateMenu =
        [this](QMenu* menu,
               const std::vector<std::pair<std::string, std::string>>& options,
               const std::string& selected,
               bool fiberMenu) {
            if (!menu) {
                return;
            }
            menu->clear();
            if (options.empty()) {
                auto* action = menu->addAction(fiberMenu
                    ? tr("No fiber datasets attached")
                    : tr("No Lasagna datasets attached"));
                action->setEnabled(false);
                return;
            }
            for (const auto& [location, label] : options) {
                auto* action = menu->addAction(QString::fromStdString(label));
                action->setCheckable(true);
                action->setChecked(location == selected);
                action->setToolTip(QString::fromStdString(location));
                connect(action, &QAction::triggered, this, [this, location, fiberMenu]() {
                    if (fiberMenu) {
                        emit fiberInferenceDatasetSelectionChanged(location);
                    } else {
                        emit lasagnaDatasetSelectionChanged(location);
                    }
                });
            }
        };
    populateMenu(_lasagnaDatasetMenu,
                 _lasagnaDatasetOptions,
                 _selectedLasagnaDatasetLocation,
                 false);
    populateMenu(_fiberInferenceDatasetMenu,
                 _fiberInferenceDatasetOptions,
                 _selectedFiberInferenceDatasetLocation,
                 true);
}

void LineAnnotationDialog::setFiberWidth(double baseVoxels, double gapFraction)
{
    const QSignalBlocker blocker(_fiberWidthSpin);
    if (_fiberWidthSpin->value() != baseVoxels) _fiberWidthSpin->setValue(baseVoxels);
    _generatedViews.fiberWidth = baseVoxels;
    _generatedViews.fiberWidthGapFraction = gapFraction;
    updateFiberDisplayControlsAndGuides();
}

void LineAnnotationDialog::updateFiberDisplayControlsAndGuides()
{
    if (!_hasGeneratedViews || _closing) return;
    _angleControlIndex.reset();
    const auto& arcs = currentLineArclengths();
    const double currentArc = vc3d::fiber_line::arclengthAtLinePosition(arcs, _currentLinePosition);
    double nearest = vc::lasagna::kLineViewAlongSamplingDistanceBaseVoxels;
    std::vector<double> positions;
    for (const auto& cp : _generatedViews.controlPoints) positions.push_back(cp.linePosition);
    const auto nearby = vc3d::fiber_line::linePositionIndicesWithinArclengthRadius(
        arcs, _currentLinePosition, positions, nearest);
    for (const auto index : nearby) {
        const auto& cp = _generatedViews.controlPoints[index];
        const double distance = std::abs(vc3d::fiber_line::arclengthAtLinePosition(arcs, cp.linePosition) - currentArc);
        if (distance <= nearest && cp.controlIndex < _generatedViews.controlAngleOffsetsDegrees.size() &&
            std::isfinite(_generatedViews.controlAngleOffsetsDegrees[cp.controlIndex])) {
            nearest = distance;
            _angleControlIndex = cp.controlIndex;
        }
    }
    if (_controlAngleSpin) {
        const QSignalBlocker blocker(_controlAngleSpin);
        const double angle = _angleControlIndex
            ? _generatedViews.controlAngleOffsetsDegrees[*_angleControlIndex] * _displayTangentSign : 0;
        // In the approval window the angle of a normal point is set here;
        // the controller refuses it on a control point of the fiber.
        const bool angleEditable = _angleControlIndex.has_value() && (!_readOnly || _approvalMode);
        if (_controlAngleSpin->isEnabled() != angleEditable)
            _controlAngleSpin->setEnabled(angleEditable);
        if (std::abs(_controlAngleSpin->value() - angle) >= 0.005) _controlAngleSpin->setValue(angle);
    }
    for (size_t i = 0; i < _fiberGuides.size(); ++i) {
        auto* viewer = i == 0 ? (_stripViewers.empty() ? nullptr : _stripViewers[0].data()) : _currentCutViewer.data();
        if (!viewer) continue;
        auto& guides = _fiberGuides[i];
        if (guides.viewer != viewer || !guides.center) {
            viewer->clearOverlayGroup("fiber-width-normal-guides");
            guides = {};
            guides.viewer = viewer;
            guides.center = new QGraphicsPathItem;
            guides.width = new QGraphicsPathItem;
            guides.cursorWidth = new QGraphicsPathItem;
            QPen pen(QColor(255, 220, 100, 210));
            pen.setWidthF(1.0);
            pen.setCosmetic(true);
            for (auto* item : {guides.center, guides.width, guides.cursorWidth}) {
                item->setPen(pen);
                item->setZValue(145);
            }
            QPainterPath center;
            center.moveTo(-1000000, 0); center.lineTo(1000000, 0);
            guides.center->setPath(center);
            QPen cursorPen(QColor(0, 245, 255, 245));
            cursorPen.setWidthF(1.0);
            cursorPen.setCosmetic(true);
            guides.cursorWidth->setPen(cursorPen);
            guides.cursorWidth->setZValue(154);
            guides.cursorWidth->setVisible(false);
            viewer->setOverlayGroup("fiber-width-normal-guides", {guides.center, guides.width, guides.cursorWidth});
        }
        const double width = _generatedViews.fiberWidth;
        const double gap = _generatedViews.fiberWidthGapFraction;
        const bool widthChanged = guides.cachedWidth != width || guides.cachedGapFraction != gap;
        const auto guidePath = [i, width, gap](double halfLength) {
            QPainterPath path;
            for (double offset : vc::fiber_tracer::fiberWidthEdgeOffsets(width, gap)) {
                if (i == 0) {
                    path.moveTo(-halfLength, offset); path.lineTo(halfLength, offset);
                } else {
                    path.moveTo(offset, -halfLength); path.lineTo(offset, halfLength);
                }
            }
            return path;
        };
        if (widthChanged) {
            guides.width->setPath(guidePath(i == 0 ? 1000000 : 3));
            guides.cachedWidth = width;
            guides.cachedGapFraction = gap;
        }
        QPointF origin;
        if (i == 0 && _generatedViews.lineSurface) {
            const auto* grid = std::as_const(*_generatedViews.lineSurface).rawPointsPtr();
            if (!grid || grid->empty()) continue;
            const auto center = _generatedViews.lineSurface->gridToSurface({0, double(grid->rows / 2)});
            origin = viewer->surfaceCoordsToScene(float(center[0]), float(center[1]));
        } else {
            origin = viewer->volumeToScene(interpolatedLinePoint(_currentLinePosition));
        }
        const QPointF zero = viewer->surfaceCoordsToScene(0, 0);
        const QPointF x = viewer->surfaceCoordsToScene(1, 0) - zero;
        const QPointF y = viewer->surfaceCoordsToScene(0, 1) - zero;
        if (const auto* view = viewer->graphicsView()) {
            const auto camera = view->viewportTransform();
            const QPointF pixelAxis = camera.map(i == 0 ? x : y) - camera.map(QPointF{});
            const double pixelsPerUnit = std::hypot(pixelAxis.x(), pixelAxis.y());
            if (pixelsPerUnit > 1e-9) {
                const double halfLength = 6.0 / pixelsPerUnit;
                if (widthChanged || guides.cachedCursorHalfLength != halfLength) {
                    guides.cursorWidth->setPath(guidePath(halfLength));
                    if (i == 1) guides.width->setPath(guidePath(halfLength));
                    guides.cachedCursorHalfLength = halfLength;
                }
            }
        }
        const QTransform transform(x.x(), x.y(), y.x(), y.y(), origin.x(), origin.y());
        for (auto* item : {guides.center, guides.width})
            if (item->transform() != transform) item->setTransform(transform);
        const bool centerVisible = !_crossSectionDrag && i == 1 &&
            _generatedViews.hasManualDisplayNormals && _showFiberNormalAction->isChecked();
        const bool widthVisible = !_crossSectionDrag && width > 0 && _showFiberWidthAction->isChecked();
        if (guides.center->isVisible() != centerVisible) guides.center->setVisible(centerVisible);
        if (guides.width->isVisible() != widthVisible) guides.width->setVisible(widthVisible);
    }
    refreshFiberWidthCursors();
}

void LineAnnotationDialog::refreshFiberWidthCursors()
{
    if (_closing || !_hasGeneratedViews) return;
    auto* source = _linkedCursorSource.data();
    auto* top = _stripViewers.empty() ? nullptr : _stripViewers[0].data();
    const bool valid = !_crossSectionDrag && source && (source == top || source == _currentCutViewer.data()) &&
                       _pendingLinkedCursorPoint.has_value();
    for (auto& guides : _fiberGuides) {
        auto* viewer = guides.viewer.data();
        if (!viewer || !guides.cursorWidth) continue;
        std::optional<QPointF> position;
        if (valid && _generatedViews.fiberWidth > 0 && _showFiberWidthAction->isChecked()) {
            // Project the same world-space hover used by linked cursors into
            // the other pane; retain exact mouse coordinates in the source.
            QPointF scene;
            if (viewer == source && _pendingLinkedCursorScenePoint) {
                scene = *_pendingLinkedCursorScenePoint;
            } else if (viewer == top) {
                // A cross-section hover may be well outside the strip's depth
                // band. Project onto its current cross-section row direction,
                // rather than run a global nearest-surface search or reject it.
                auto* quad = dynamic_cast<QuadSurface*>(viewer->currentSurface());
                const auto center = generatedStripSurfaceCenter(
                    viewer, _currentLinePosition, &_generatedViews.stripPositionMap);
                if (quad && center) {
                    const cv::Vec3f uv{(*center)[0], (*center)[1], 0};
                    const cv::Vec3f origin = quad->coord(quad->pointer(), uv);
                    const cv::Vec3f across = quad->coord(quad->pointer(), uv + cv::Vec3f(0, 1, 0)) - origin;
                    const float lengthSquared = across.dot(across);
                    if (finitePoint(origin) && finitePoint(across) && lengthSquared > 1e-12f) {
                        const float offset = (*_pendingLinkedCursorPoint - origin).dot(across) / lengthSquared;
                        scene = viewer->surfaceCoordsToScene((*center)[0], (*center)[1] + offset);
                    } else scene = {NAN, NAN};
                } else scene = {NAN, NAN};
            } else {
                scene = viewer->volumeToScene(*_pendingLinkedCursorPoint);
            }
            if (std::isfinite(scene.x()) && std::isfinite(scene.y())) position = scene;
        }
        updateFiberWidthCursor(viewer, position);
    }
}

void LineAnnotationDialog::updateFiberWidthCursor(
    CChunkedVolumeViewer* viewer, std::optional<QPointF> scenePoint)
{
    if (_closing || !_hasGeneratedViews) return;
    for (auto& guides : _fiberGuides) {
        if (guides.viewer != viewer || !guides.cursorWidth) continue;
        const bool visible = !_crossSectionDrag && scenePoint && _generatedViews.fiberWidth > 0 &&
            _showFiberWidthAction->isChecked();
        if (visible) {
            // Reuse the guide's surface-to-scene scale/orientation but place
            // the preview at the mouse instead of the existing fiber center.
            const auto basis = guides.width->transform();
            const QTransform transform(basis.m11(), basis.m12(), basis.m21(), basis.m22(),
                                       scenePoint->x(), scenePoint->y());
            if (guides.cursorWidth->transform() != transform)
                guides.cursorWidth->setTransform(transform);
        }
        if (guides.cursorWidth->isVisible() != visible) guides.cursorWidth->setVisible(visible);
    }
}

int LineAnnotationDialog::maxControlPointExtrapolationDistanceVx() const
{
    return _maxControlPointExtrapolationDistanceSpin
        ? _maxControlPointExtrapolationDistanceSpin->value()
        : 0;
}

void LineAnnotationDialog::setGeneratedControlPoints(
    std::vector<GeneratedOverlay::ControlPointMarker> controlPoints)
{
    if (_closing || !_hasGeneratedViews) {
        return;
    }
    const auto previousControls = std::move(_generatedViews.controlPoints);
    _generatedViews.controlPoints = std::move(controlPoints);
    invalidateStripContextIndex();
    rebaseProvisionalControlArcLengths();
    noteFibers3DControlsChanged(previousControls);
    _generatedViews.spanAlignmentMetrics.clear();
    _generatedControlIndex =
        vc3d::line_annotation::buildGeneratedControlPointLinePositionIndex(
            _generatedViews.controlPoints);
    // Rebase (not cancel) a running keyboard pan onto the new control-point
    // set: a deleted target is re-selected from what remains, while benign
    // refreshes leave the pan running.
    rebaseArrowPanTargets();
    rebuildGeneratedOverlays();
    syncFibers3D();
}

void LineAnnotationDialog::setGeneratedBranchOverlayData(
    std::vector<GeneratedOverlay::ControlPointMarker> controlPoints,
    std::vector<std::vector<cv::Vec3f>> branchLinePoints,
    std::vector<GeneratedOverlay::BranchLinkMarker> branchLinks,
    bool requestSideStripIntersections,
    std::vector<GeneratedSpanAlignmentMetric> spanAlignmentMetrics)
{
    if (_closing || !_hasGeneratedViews) {
        return;
    }
    const auto previousControls = _generatedViews.controlPoints;
    vc3d::line_annotation::replaceGeneratedBranchOverlayData(
        _generatedViews,
        std::move(controlPoints),
        std::move(branchLinePoints),
        std::move(branchLinks),
        std::move(spanAlignmentMetrics));
    invalidateStripContextIndex();
    rebaseProvisionalControlArcLengths();
    noteFibers3DControlsChanged(previousControls);
    _generatedControlIndex =
        vc3d::line_annotation::buildGeneratedControlPointLinePositionIndex(
            _generatedViews.controlPoints);
    // Same rebase as setGeneratedControlPoints: this setter also delivers
    // asynchronous refreshes (span metrics), so cancelling here would kill
    // healthy pans; re-selecting the targets handles deleted ones.
    rebaseArrowPanTargets();
    rebuildGeneratedOverlays(requestSideStripIntersections);
    syncFibers3D();
}


void LineAnnotationDialog::setGeneratedFiberIntersectionMarkers(
    std::vector<GeneratedOverlay::FiberIntersectionMarker> markers)
{
    if (_closing || !_hasGeneratedViews) {
        return;
    }
    _generatedViews.fiberIntersections = std::move(markers);
    rebuildGeneratedStaticStripOverlays();
    rebuildGeneratedDynamicOverlays();
}

void LineAnnotationDialog::setGeneratedSideStripIntersectionBusy(bool busy)
{
    if (_closing || !_sideStripIntersectionProgress) {
        return;
    }
    if (busy) {
        _sideStripIntersectionProgress->setVisible(true);
        _sideStripIntersectionProgress->setRange(0, 100);
        _sideStripIntersectionProgress->setValue(0);
        _sideStripIntersectionProgress->setFormat(tr("strip intersections: 0%"));
    } else {
        _sideStripIntersectionProgress->setRange(0, 100);
        _sideStripIntersectionProgress->setValue(100);
    }
}

void LineAnnotationDialog::setGeneratedSideStripIntersectionProgress(const QString& stage,
                                                                     size_t completed,
                                                                     size_t total)
{
    if (_closing || !_sideStripIntersectionProgress) {
        return;
    }
    (void)stage;
    _sideStripIntersectionProgress->setVisible(true);
    _sideStripIntersectionProgress->setRange(0, 100);
    int value = total > 0
        ? static_cast<int>(std::clamp((completed * 100) / total, size_t{0}, size_t{100}))
        : _sideStripIntersectionProgress->value();
    value = std::max(value, _sideStripIntersectionProgress->value());
    _sideStripIntersectionProgress->setValue(value);
    _sideStripIntersectionProgress->setFormat(
        tr("strip intersections: %1%").arg(value));
}

void LineAnnotationDialog::setGeneratedSideStripIntersectionResult(size_t markerCount, size_t unboundFibers)
{
    if (_closing || !_sideStripIntersectionProgress) {
        return;
    }
    _sideStripIntersectionProgress->setVisible(true);
    _sideStripIntersectionProgress->setRange(0, 100);
    _sideStripIntersectionProgress->setValue(100);
    _sideStripIntersectionProgress->setFormat(
        unboundFibers ? tr("strip intersections: %1 (incomplete: %2 unbound fibers)").arg(markerCount).arg(unboundFibers) : tr("strip intersections: %1").arg(markerCount));
}

void LineAnnotationDialog::setGeneratedSideStripIntersectionError()
{
    if (_closing || !_sideStripIntersectionProgress) {
        return;
    }
    _sideStripIntersectionProgress->setVisible(true);
    _sideStripIntersectionProgress->setRange(0, 100);
    _sideStripIntersectionProgress->setValue(100);
    _sideStripIntersectionProgress->setFormat(tr("strip intersections: error"));
}

void LineAnnotationDialog::setGeneratedSpanAlignmentMetrics(
    std::vector<GeneratedSpanAlignmentMetric> spanAlignmentMetrics)
{
    if (_closing || !_hasGeneratedViews) {
        return;
    }
    _generatedViews.spanAlignmentMetrics = std::move(spanAlignmentMetrics);
    updateGeneratedDynamicOverlaysFast(false, true);
}

void LineAnnotationDialog::setOptimizationBusy(bool busy, bool blockInput)
{
    _optimizationInputBlocked = busy && blockInput;
    if (_fiberOptimizationCombo) {
        _fiberOptimizationCombo->setEnabled(!busy);
    }
    if (_extrapolationDistanceSpin) {
        _extrapolationDistanceSpin->setEnabled(!busy);
    }
    if (_breakExtrapolationDistanceSpin) {
        _breakExtrapolationDistanceSpin->setEnabled(!busy);
    }
    auto* content = centralWidget();
    if (!content) {
        return;
    }
    if (!_optimizationOverlay) {
        auto* overlay = new QWidget(content);
        overlay->setObjectName(QStringLiteral("lineAnnotationOptimizationOverlay"));
        overlay->setAttribute(Qt::WA_StyledBackground, true);
        overlay->setStyleSheet(QStringLiteral(
            "#lineAnnotationOptimizationOverlay { background-color: rgba(32, 32, 32, 120); }"
            "#lineAnnotationOptimizationOverlay QLabel { color: white; font-weight: 600; }"));
        auto* layout = new QVBoxLayout(overlay);
        layout->setContentsMargins(0, 0, 0, 0);
        auto* label = new QLabel(tr("Optimizing..."), overlay);
        label->setAlignment(Qt::AlignCenter);
        layout->addStretch(1);
        layout->addWidget(label);
        layout->addStretch(1);
        overlay->hide();
        _optimizationOverlay = overlay;
    }
    updateOptimizationOverlayGeometry();
    // Only the input-blocking solve dims the panes; a solve the user may keep
    // editing through shows in the pane frames alone (updatePaneBorders).
    const bool showOverlay = busy && blockInput;
    _optimizationOverlay->setVisible(showOverlay);
    if (showOverlay) {
        _optimizationOverlay->raise();
    }
}

void LineAnnotationDialog::noteLineSolveStopped()
{
    _paneActivity.noteSolveStopped();
    updatePaneBorders();
}

void LineAnnotationDialog::setFiberModelPreparing(bool preparing)
{
    _paneActivity.setModelPreparing(preparing);
    updatePaneBorders();
}

LineAnnotationDialog::SynchronousSolveScope::SynchronousSolveScope(LineAnnotationDialog* dialog)
    : _dialog(dialog)
{
    if (_dialog) {
        _dialog->_paneActivity.enterSynchronousSolve();
        // The GUI thread is about to block in the solve: paint now.
        _dialog->updatePaneBorders(true);
    }
}

LineAnnotationDialog::SynchronousSolveScope::~SynchronousSolveScope()
{
    if (_dialog) {
        _dialog->_paneActivity.leaveSynchronousSolve();
        _dialog->updatePaneBorders();
    }
}

void LineAnnotationDialog::addPaneBorder(QWidget* pane)
{
    if (!pane) {
        return;
    }
    std::erase_if(_paneBorders, [](const QPointer<PaneBorder>& border) { return !border; });
    _paneBorders.emplace_back(new PaneBorder(pane, paneBorderColor()));
}

QColor LineAnnotationDialog::paneBorderColor() const
{
    // Green: the "optimized" status colour. Grey: idle.
    return _paneActivity.active() ? QColor(40, 220, 120) : QColor(110, 110, 110);
}

void LineAnnotationDialog::updatePaneBorders(bool repaintNow)
{
    const QColor color = paneBorderColor();
    for (const auto& border : _paneBorders) {
        if (border) {
            border->setColor(color, repaintNow);
        }
    }
}

void LineAnnotationDialog::setOptimizationStatus(bool optimized)
{
    _optimizationStatusOptimized = optimized;
    updateOptimizationStatusIndicator();
}

void LineAnnotationDialog::setFiberTraceStatus(const QString& summary, const QString& details,
                                               bool running, bool warning)
{
    if (running && !_fiberTraceRunning)
        _fiberTraceElapsed.start();
    _fiberTraceRunning = running;
    if (running)
        _fiberTraceTimer->start();
    else
        _fiberTraceTimer->stop();
    _fiberTraceProgress->setVisible(running);
    if (!details.isNull())
        _fiberTraceDetails->setPlainText(details);
    _fiberTraceStatus->setStyleSheet(warning
        ? QStringLiteral("#fiberTraceStatus { background: rgba(210, 125, 20, 65); }")
        : QStringLiteral("#fiberTraceStatus { background: rgba(50, 130, 180, 35); }"));
    setFiberTraceProgress(summary);
    _fiberTraceStatus->show();
}

void LineAnnotationDialog::setFiberTraceProgress(const QString& summary)
{
    _fiberTraceSummary = summary;
    const QString visibleSummary = summary.section('\n', 0, 0).left(300);
    _fiberTraceStatusText->setText(_fiberTraceRunning
        ? tr("%1 — %2 s elapsed%3").arg(visibleSummary).arg(_fiberTraceElapsed.elapsed() / 1000)
              .arg(_lineSolvePending ? tr("; edits queued") : QString())
        : visibleSummary);
}

void LineAnnotationDialog::appendFiberTraceDetail(const QString& detail)
{
    _fiberTraceDetails->appendPlainText(detail);
}

void LineAnnotationDialog::setLineSolveActivity(bool running, bool pending)
{
    const bool changed = _lineSolveRunning != running || _lineSolvePending != pending;
    _lineSolveRunning = running;
    _lineSolvePending = pending;
    // Say so while an edit's re-trace is running or queued: the strips keep
    // their old geometry until it lands, and without this an edit looks lost.
    if (auto* content = centralWidget()) {
        if (!_lineSolveNotice) {
            auto* notice = new QLabel(content);
            notice->setObjectName(QStringLiteral("lineAnnotationLineSolveNotice"));
            notice->setAttribute(Qt::WA_TransparentForMouseEvents, true);
            notice->setAttribute(Qt::WA_StyledBackground, true);
            notice->setAlignment(Qt::AlignCenter);
            notice->setStyleSheet(QStringLiteral(
                "#lineAnnotationLineSolveNotice { background-color: rgba(200, 120, 20, 220); color: white;"
                " font-weight: 600; border-radius: 4px; padding: 4px 14px; }"));
            notice->hide();
            _lineSolveNotice = notice;
        }
        auto* notice = static_cast<QLabel*>(_lineSolveNotice.data());
        if (running || pending) {
            notice->setText(running && pending ? tr("Re-tracing after your edit… more edits queued. Your edits are kept; the strips update when it lands.")
                            : running ? tr("Re-tracing after your edit… Your edit is kept; the strips update when it lands.")
                                      : tr("Edit queued for re-tracing… Your edit is kept; the strips update when it lands."));
            notice->adjustSize();
            notice->move(std::max(0, (content->width() - notice->width()) / 2), 40);
            notice->show();
            notice->raise();
        } else {
            notice->hide();
        }
    }
    _paneActivity.setSolveRunning(running);
    updatePaneBorders();
    // Every geometry publish arrives BEFORE the controller's report on it
    // (a placement publishes its spliced controls, then queues the solve;
    // a landing publishes, then reports the solve finished), so a publish
    // alone never counts as settled: only this report, arriving after it,
    // confirms the geometry's state, and the bar adopts or keeps its layout
    // accordingly.
    const bool confirms = _overviewGeometryUnconfirmed;
    _overviewGeometryUnconfirmed = false;
    if (changed || confirms) {
        _overviewLayoutDirty = true;
        updateOverviewBar();
    }
}

uint64_t LineAnnotationDialog::recordPendingPlacement(const cv::Vec3f& volumePoint, double linePosition)
{
    if (!_hasGeneratedViews || !std::isfinite(linePosition)) {
        return 0;
    }
    // The arc length, on the line shown now, of the spot the point is placed
    // at: where the controls-only publish that follows must draw it.
    const auto cumulative =
        vc3d::line_annotation::generatedCumulativeArcLength(_generatedViews.linePoints);
    vc3d::line_annotation::GeneratedPendingPlacement entry;
    entry.point = volumePoint;
    entry.anchor = vc3d::line_annotation::interpolatedGeneratedLinePoint(_generatedViews.linePoints, linePosition);
    entry.token = ++_lastPlacementToken;
    entry.arcLength = vc3d::line_annotation::generatedArcLengthAt(cumulative, linePosition);
    entry.linePosition = linePosition;
    entry.lineRevision = _generatedViews.lineRevision;
    // The bar fraction the marker stands at right now: the new control's
    // fraction until the geometry settles (a landing during the request's
    // confirmation dialog must not move it).
    if (auto* bar = static_cast<LineAnnotationOverviewBar*>(_overviewBar.data())) {
        entry.fraction = bar->fractionForLinePosition(linePosition);
    }
    _pendingPlacements.push_back(entry);
    // A geometry change is on its way: until the controller reports on it
    // the bar must not adopt anything (a confirmation dialog may spin the
    // event loop between this request and its publish).
    _overviewGeometryUnconfirmed = true;
    _overviewLayoutDirty = true;
    // A placement that never shows up (rejected, superseded) must not linger
    // and claim a later point by coincidence.
    constexpr size_t kMaxPendingPlacements = 16;
    if (_pendingPlacements.size() > kMaxPendingPlacements) {
        _pendingPlacements.erase(_pendingPlacements.begin());
    }
    return entry.token;
}

void LineAnnotationDialog::retirePendingPlacement(uint64_t token)
{
    // The request returned (the controller handles it synchronously, its
    // confirmation dialog included); an entry still here was not consumed by
    // a publish, so the request placed nothing: it must not linger for a
    // later control to take.
    if (token == 0) {
        return;
    }
    const auto removed =
        std::erase_if(_pendingPlacements, [token](const auto& entry) { return entry.token == token; });
    std::erase_if(_heldPendingPlacements, [token](const auto& entry) { return entry.token == token; });
    if (removed > 0) {
        // The outstanding request was what held the bar's adoption back; a
        // landing that reported idle meanwhile may now be adopted.
        _overviewLayoutDirty = true;
        updateOverviewBar();
    }
}

void LineAnnotationDialog::noteDisplayedLineControls()
{
    // Called with every publish that brings its own line: these controls
    // index the line on screen, and their arc lengths describe it.
    _overviewLineSpaceControls = _generatedViews.controlPoints;
    _overviewDisplayedLayout = vc3d::line_annotation::generatedOverviewSettledLayout(
        _generatedViews.controlPoints, _generatedViews.linePoints);
    _controlsRebased = false;
    _overviewLayoutDirty = true;
    // A placement recorded against an earlier displayed line (its request
    // may be waiting on a confirmation dialog while another solve landed) is
    // re-placed on this one through its 3D point, so its publish still finds
    // the spot it was placed at, in this line's arc length and units.
    const auto cumulative =
        vc3d::line_annotation::generatedCumulativeArcLength(_generatedViews.linePoints);
    for (auto& entry : _pendingPlacements) {
        if (entry.lineRevision == _generatedViews.lineRevision) {
            continue;
        }
        const double position = vc3d::line_annotation::remappedGeneratedLinePositionFromAnchor(
            _generatedViews.linePoints, entry.anchor, entry.linePosition);
        entry.linePosition = position;
        entry.arcLength = vc3d::line_annotation::generatedArcLengthAt(cumulative, position);
        entry.lineRevision = _generatedViews.lineRevision;
    }
}

bool LineAnnotationDialog::publishedControlsIndexDisplayedLine() const
{
    // Known revisions on both sides and equal: the controls' positions and
    // arc lengths belong to the line on screen. Unknown revisions are taken
    // as consistent (nothing to rebase against).
    if (_generatedViews.controlPoints.empty() || _generatedViews.lineRevision == 0) {
        return true;
    }
    const uint64_t revision = _generatedViews.controlPoints.front().lineRevision;
    return revision == 0 || revision == _generatedViews.lineRevision;
}

void LineAnnotationDialog::rebaseProvisionalControlArcLengths()
{
    // Controls published on their own may index the controller's line while
    // the screen still shows the previous one (a placement publishes its
    // spliced controls before any landing). Their arc lengths are then
    // re-expressed on the displayed line so every view draws them where they
    // belong on what is shown. Controls of the displayed line's revision
    // (every publish after a landing, link-state refreshes) are consistent
    // already and are left alone: rebasing them would carry the old line's
    // measure into the new one.
    if (_overviewDisplayedLayout.empty() || publishedControlsIndexDisplayedLine()) {
        return;
    }
    _generatedViews.controlPoints = vc3d::line_annotation::generatedDisplaySpaceControlArcLengths(
        _overviewDisplayedLayout,
        std::move(_generatedViews.controlPoints),
        _pendingPlacements,
        _overviewResolvedArcs,
        _generatedViews.lineRevision,
        _generatedViews.linePoints);
    _controlsRebased = true;
    // Entries for other displayed revisions can never match again.
    std::erase_if(_overviewResolvedArcs, [this](const auto& entry) {
        return entry.lineRevision != _generatedViews.lineRevision;
    });
    // A control placed from this dialog takes the bar fraction recorded with
    // its request, by identity, before the bar computes anything else.
    for (const auto& entry : _overviewResolvedArcs) {
        if (!entry.fromPlacement || entry.identity == 0 || !std::isfinite(entry.fraction)) {
            continue;
        }
        const bool known = std::any_of(
            _overviewProvisionalFractions.begin(), _overviewProvisionalFractions.end(),
            [&entry](const auto& anchor) { return anchor.identity == entry.identity; });
        if (!known) {
            _overviewProvisionalFractions.push_back(
                {entry.identity, entry.point, entry.linePosition, entry.arcLength, entry.fraction});
        }
    }
}

vc3d::line_annotation::GeneratedOverviewGateState LineAnnotationDialog::overviewGateState() const
{
    vc3d::line_annotation::GeneratedOverviewGateState gate;
    gate.layoutEmpty = _overviewSettledLayout.empty();
    gate.controlsRebased = _controlsRebased;
    gate.controlsIndexDisplayedLine = publishedControlsIndexDisplayedLine();
    gate.solveRunning = _lineSolveRunning;
    gate.solvePending = _lineSolvePending;
    gate.autoReoptimize = reoptimizationMode() == ReoptimizationMode::AutoReoptimize;
    gate.geometryUnconfirmed = _overviewGeometryUnconfirmed;
    gate.placementOutstanding = !_pendingPlacements.empty();
    return gate;
}

void LineAnnotationDialog::enableFibers3D(CState* state, LineAnnotationController* annotations,
                                         FiberCollectionController* automated)
{
    if (_fibers3D) return;
    auto* dock = new QDockWidget(tr("Fibers 3D"), this);
    dock->setObjectName(QStringLiteral("lineAnnotationFibers3DDock"));
    dock->setAllowedAreas(Qt::LeftDockWidgetArea | Qt::RightDockWidgetArea);
    _fibers3DDock = dock;
    auto* panel = new vc3d::fibers3d::Fiber3DPanel(state, _viewerManager, annotations, automated, dock, true);
    _fibers3D = panel;
    dock->setWidget(panel);
    addDockWidget(Qt::LeftDockWidgetArea, dock);
    _fibers3DButton->setEnabled(true);
    connect(_fibers3DButton, &QToolButton::toggled, this, [this, dock](bool visible) {
        dock->setVisible(visible);
        QSettings prefs(vc3d::settingsFilePath(), QSettings::IniFormat);
        prefs.setValue(QStringLiteral("lineAnnotation/fibers3DVisible"), visible);
        if (visible) syncFibers3D();
    });
    connect(dock->toggleViewAction(), &QAction::toggled, this, [this](bool checked) {
        // Parent-tab hide/show must not change the user's visibility preference.
        const QSignalBlocker block(_fibers3DButton);
        _fibers3DButton->setChecked(checked);
    });
    connect(panel, &vc3d::fibers3d::Fiber3DPanel::detachRequested, this, [dock] {
        dock->setFloating(!dock->isFloating()); dock->show(); dock->raise();
    });
    connect(panel, &vc3d::fibers3d::Fiber3DPanel::linePositionPicked, this, [this](double position) {
        if (!_hasGeneratedViews || _closing) return;
        cancelArrowPan();
        setCutFollowEnabled(false);
        setCurrentLinePosition(position);
        centerStripsOnLinePosition(position, true);
    });
    QSettings prefs(vc3d::settingsFilePath(), QSettings::IniFormat);
    const bool visible = prefs.value(QStringLiteral("lineAnnotation/fibers3DVisible"), true).toBool();
    dock->setVisible(visible);
    { const QSignalBlocker block(_fibers3DButton); _fibers3DButton->setChecked(visible); }
    QTimer::singleShot(0, this, [this, dock] {
        resizeDocks({dock}, {std::max(300, width()/3)}, Qt::Horizontal);
    });
    syncFibers3D();
}

void LineAnnotationDialog::noteFibers3DControlsChanged(
    const std::vector<GeneratedOverlay::ControlPointMarker>& previousControls)
{
    // The 3D snapshot takes its tails, spans and markers from the control
    // points; refreshes that leave those as they were (links, metrics) keep it.
    if (!vc3d::line_annotation::generatedControls3DEqual(previousControls,
                                                         _generatedViews.controlPoints)) {
        _fibers3DDirty = true;
    }
}

void LineAnnotationDialog::syncFibers3D()
{
    if (!_fibers3D || !_hasGeneratedViews) return;
    if (_fibers3DDirty) {
        _fibers3D->setLineAnnotationViews(_generatedViews, _fiberDisplayName, _fiberHvTag);
        _fibers3DDirty = false;
    }
    _fibers3D->setLineAnnotationPosition(_currentLinePosition);
}

void LineAnnotationDialog::setFiberDisplayName(const QString& name)
{
    _fiberDisplayName = name;
    _fibers3DDirty = true;
    syncFibers3D();
    updateFiberNameLabel();
}

void LineAnnotationDialog::setFiberHvTag(const QString& tag)
{
    _fiberHvTag = tag.trimmed();
    _fibers3DDirty = true;
    syncFibers3D();
    updateFiberNameLabel();
}

void LineAnnotationDialog::setFiberTags(const std::vector<std::string>& knownTags,
                                        const std::vector<std::string>& activeTags,
                                        bool enabled)
{
    if (!_tagRowWidget || !_tagRowLayout) {
        return;
    }
    while (auto* item = _tagRowLayout->takeAt(0)) {
        // deleteLater, not delete: a rebuild can be triggered from a slot chain
        // that started in one of these buttons' own signals.
        if (auto* widget = item->widget()) {
            widget->hide();
            widget->deleteLater();
        }
        delete item;
    }

    const QString disabledToolTip =
        tr("Tags become editable once the fiber has been saved.");
    for (const auto& tag : knownTags) {
        const QString tagText = QString::fromStdString(tag);
        const bool active = std::find(activeTags.begin(), activeTags.end(), tag) !=
                            activeTags.end();
        auto* button = new QToolButton(_tagRowWidget);
        button->setObjectName(QStringLiteral("lineAnnotationTagButton"));
        button->setText(active ? QStringLiteral("✓ ") + tagText : tagText);
        button->setCheckable(true);
        button->setChecked(active);
        button->setEnabled(enabled);
        button->setToolTip(enabled
            ? tr("Toggle tag \"%1\" on the current fiber").arg(tagText)
            : disabledToolTip);
        button->installEventFilter(this);
        connect(button, &QToolButton::toggled, this, [this, tagText](bool checked) {
            // Deferred: the handler rebuilds this row, which must not delete the
            // button while its own toggled signal is still on the stack.
            QTimer::singleShot(0, this, [this, tagText, checked]() {
                emit fiberTagChangeRequested(tagText, checked);
            });
        });
        _tagRowLayout->addWidget(button);
    }

    auto* addButton = new QToolButton(_tagRowWidget);
    addButton->setObjectName(QStringLiteral("lineAnnotationAddTagButton"));
    addButton->setText(QStringLiteral("+"));
    addButton->setEnabled(enabled);
    addButton->setToolTip(enabled ? tr("Add a new tag to the current fiber")
                                  : disabledToolTip);
    addButton->installEventFilter(this);
    connect(addButton, &QToolButton::clicked, this, [this]() {
        const QString tag =
            QInputDialog::getText(this, tr("New tag"), tr("Tag name:")).trimmed();
        if (!tag.isEmpty()) {
            QTimer::singleShot(0, this, [this, tag]() {
                emit fiberTagChangeRequested(tag, true);
            });
        }
    });
    _tagRowLayout->addWidget(addButton);
}

void LineAnnotationDialog::setLineRangeDisplay(const LineRangeDisplay& ranges)
{
    const bool changed = ranges.dimmed != _lineRanges.dimmed || ranges.approved != _lineRanges.approved ||
                         ranges.stale != _lineRanges.stale;
    _lineRanges = ranges;
    _generatedViews.dimmedLineRanges = ranges.dimmed;
    if (changed && _hasGeneratedViews) {
        rebuildGeneratedOverlays();
        _overviewLayoutDirty = true;
        updateOverviewBar();
    }
}

void LineAnnotationDialog::setCloseAfterFinalizationAllowed(bool allowed)
{
    _closeAfterFinalizationAllowed = allowed;
}

void LineAnnotationDialog::setReadOnly(bool readOnly, bool canEdit)
{
    _readOnly = readOnly;
    _enableEditingButton->setVisible(readOnly);
    _enableEditingButton->setEnabled(canEdit);
    if (!canEdit) {
        _enableEditingButton->setToolTip(
            tr("This fiber cannot be edited: the object store is attached read-only "
               "or the fiber does not decode."));
    }
    _fiberWidthSpin->setEnabled(!readOnly);
    if (_controlAngleSpin && readOnly) _controlAngleSpin->setEnabled(false);
}

void LineAnnotationDialog::setApprovalMode(bool approval)
{
    _approvalMode = approval;
    _approvalPanel->setVisible(approval);
    if (!approval) return;
    // No way from here into editing the fiber; the width is shown only (the
    // cross view's edge handles need one).
    _enableEditingButton->hide();
    // Tags belong to the fiber, which is not edited here.
    _tagRowWidget->hide();
    _fiberWidthSpin->setEnabled(true);
    _fiberWidthSpin->setToolTip(tr("Shown width in this window only; it is not saved to the fiber."));
    // The side strip pans up and down here (see where the strips are built).
    if (_stripViewers.size() > 1 && _stripViewers[1]) _stripViewers[1]->setPinnedSurfaceY(std::nullopt);
}

void LineAnnotationDialog::showLinePosition(double linePosition)
{
    if (!_hasGeneratedViews) return;
    setCurrentLinePosition(linePosition);
    centerStripsOnLinePosition(linePosition, true);
}

void LineAnnotationDialog::showLineRange(double from, double to)
{
    if (!_hasGeneratedViews || !(to > from)) return;
    const double middle = 0.5 * (from + to);
    setCurrentLinePosition(middle);
    // The strips share position and zoom: the range fills them, centred.
    for (const auto& stripViewer : _stripViewers) {
        if (!stripViewer) continue;
        auto camera = stripViewer->cameraState();
        if (const auto scale = generatedStripScaleForLinePositionRange(
                stripViewer, std::optional<std::pair<double, double>>(std::pair{from, to}),
                &_generatedViews.stripPositionMap))
            camera.scale = *scale;
        stripViewer->applyCameraState(camera);
    }
    centerStripsOnLinePosition(middle, true);
}

void LineAnnotationDialog::setApprovalDisplay(const ApprovalDisplay& display)
{
    _approvalDisplay = display;
    const auto show = [](QComboBox* combo, int state) {
        const QSignalBlocker blocker(combo);
        combo->setCurrentIndex(state);  // -1: mixed, shown empty
    };
    show(_approvalGeometryCombo, display.geometryState);
    show(_approvalNormalsCombo, display.normalsState);
    _approvalGeometryCombo->setEnabled(display.selection.has_value());
    _approvalNormalsCombo->setEnabled(display.selection.has_value());
    QString text = display.selection
        ? tr("stretch %1 to %2").arg(display.selection->first, 0, 'f', 0).arg(display.selection->second, 0, 'f', 0)
        : tr("no stretch selected");
    text += tr(" · %1 normal points").arg(display.normalPoints);
    if (!display.stale.empty()) text += tr(" · %1 stale").arg(display.stale.size());
    _approvalLabel->setText(text);
    _approvalStopButton->setVisible(display.iterative);
    if (!display.costs.isEmpty() && !_approvalCostDock) {
        auto* dock = new QDockWidget(tr("Costs"), this);
        dock->setObjectName(QStringLiteral("lineAnnotationApprovalCostDock"));
        dock->setAllowedAreas(Qt::LeftDockWidgetArea | Qt::RightDockWidgetArea);
        _approvalCostLabel = new QLabel(dock);
        _approvalCostLabel->setObjectName(QStringLiteral("lineAnnotationApprovalCosts"));
        _approvalCostLabel->setTextInteractionFlags(Qt::TextSelectableByMouse);
        _approvalCostLabel->setAlignment(Qt::AlignLeft | Qt::AlignTop);
        _approvalCostLabel->setMargin(6);
        dock->setWidget(_approvalCostLabel);
        addDockWidget(Qt::LeftDockWidgetArea, dock);
        // Above the Fibers 3D dock, in its column.
        if (_fibers3DDock && dockWidgetArea(_fibers3DDock) == Qt::LeftDockWidgetArea)
            splitDockWidget(dock, _fibers3DDock, Qt::Vertical);
        _approvalCostDock = dock;
    }
    if (_approvalCostDock) {
        _approvalCostLabel->setText(display.costs);
        _approvalCostDock->setVisible(!display.costs.isEmpty());
    }
    const QString frame = QStringLiteral("QComboBox { border: 2px solid %1; }")
                              .arg(vc3d::line_annotation::approvalMarkedColor().name());
    _approvalGeometryCombo->setStyleSheet(display.markGeometry ? frame : QString());
    _approvalNormalsCombo->setStyleSheet(display.markNormals ? frame : QString());
    // On the overview bar: approved geometry, broken (as stale is drawn) and
    // everything outside the selected stretch dimmed.
    LineRangeDisplay ranges;
    ranges.approved = display.approvedGeometry;
    ranges.stale = display.broken;
    if (display.selection && !_generatedViews.linePoints.empty()) {
        const double last = double(_generatedViews.linePoints.size() - 1);
        if (display.selection->first > 0) ranges.dimmed.emplace_back(0.0, display.selection->first);
        if (display.selection->second < last) ranges.dimmed.emplace_back(display.selection->second, last);
    }
    setLineRangeDisplay(ranges);
    rebuildApprovalCrossingBar();
    // The crossings are circled in the cut views too.
    if (_hasGeneratedViews && !_closing) rebuildGeneratedDynamicOverlays();
}

namespace {
// Draws the lines from the neighbour dropdowns to the crossing points; mouse
// events pass through to the strip.
class ApprovalCrossingLines : public QWidget
{
public:
    explicit ApprovalCrossingLines(QWidget* parent) : QWidget(parent)
    {
        setAttribute(Qt::WA_TransparentForMouseEvents);
        setAttribute(Qt::WA_NoSystemBackground);
    }
    struct Line {
        QPoint from, to;
        bool cycle = false;
    };
    std::vector<Line> lines;

protected:
    void paintEvent(QPaintEvent*) override
    {
        QPainter painter(this);
        painter.setRenderHint(QPainter::Antialiasing);
        painter.setBrush(Qt::NoBrush);
        // The cycle's relations last, so nothing is drawn over them.
        for (const bool cycle : {false, true}) {
            painter.setPen(cycle ? QPen(vc3d::line_annotation::approvalMarkedColor(), 4.0) : QPen(QColor(255, 214, 64, 220), 1.5));
            const int radius = cycle ? 8 : 4;
            for (const auto& line : lines) {
                if (line.cycle != cycle) continue;
                painter.drawLine(line.from, line.to);
                painter.drawEllipse(line.to, radius, radius);
            }
        }
    }
};
} // namespace

// One box per crossing (the unsigned separation estimate, a mark when the
// normals do not say which fiber lies outside, and the state) and a small
// button with the same choices for where boxes would overlap.
void LineAnnotationDialog::rebuildApprovalCrossingBar()
{
    for (auto& box : _approvalCrossingBoxes) {
        if (box.full) box.full->deleteLater();
        if (box.compact) box.compact->deleteLater();
    }
    _approvalCrossingBoxes.clear();
    auto* viewer = _stripViewers.size() > 1 ? _stripViewers[1].data() : nullptr;
    if (!_approvalMode || !viewer) return;
    if (!_approvalCrossingBar || _approvalCrossingBar->parentWidget() != viewer) {
        if (_approvalCrossingBar) _approvalCrossingBar->deleteLater();
        _approvalCrossingBar = new ApprovalCrossingLines(viewer);
        _approvalCrossingBar->setObjectName(QStringLiteral("lineAnnotationApprovalCrossingBar"));
        viewer->installEventFilter(this);
        _approvalCrossingBar->show();
    }
    const QStringList states{tr("undefined"), tr("direct"), tr("distant")};
    for (size_t i = 0; i < _approvalDisplay.crossings.size(); ++i) {
        const auto& crossing = _approvalDisplay.crossings[i];
        const int state = std::clamp(crossing.state, 0, 2);
        // The separation as solved / as measured, in windings (0.5 a direct
        // neighbour); "?" where there is none.
        const auto windings = [](double value) {
            return std::isfinite(value) ? QString::number(value, 'f', 2) : QStringLiteral("?");
        };
        const QString estimate = QStringLiteral("%1 / %2").arg(windings(crossing.solvedDistance),
                                                              windings(crossing.measuredDistance));
        const QString cycleFrame = QStringLiteral("border: 2px solid %1;").arg(vc3d::line_annotation::approvalMarkedColor().name());
        if (crossing.marker) {
            // A relation of the cycle that is no crossing: a named mark.
            auto* mark = new QLabel(tr("%1 %2").arg(crossing.kind, crossing.other), viewer);
            mark->setAutoFillBackground(true);
            mark->setMargin(2);
            mark->setStyleSheet(QStringLiteral("QLabel { %1 font-weight: bold; background: palette(window); }")
                                    .arg(cycleFrame));
            mark->setToolTip(tr("Relation of the opened cycle with fiber %1: %2. It has no neighbour state to set.")
                                 .arg(crossing.other, crossing.kind));
            mark->setObjectName(QStringLiteral("approvalCycleMark"));
            mark->setProperty("relationKind", crossing.kind);
            mark->adjustSize();
            mark->hide();
            auto* small = new QLabel(crossing.kind.left(1), viewer);
            small->setAutoFillBackground(true);
            small->setMargin(2);
            small->setStyleSheet(mark->styleSheet());
            small->setToolTip(mark->toolTip());
            small->adjustSize();
            small->hide();
            _approvalCrossingBoxes.push_back({mark, small});
            continue;
        }
        QString tip = crossing.cycle ? tr("Relation of the opened cycle.\n") : QString();
        tip += tr("Crossing with fiber %1.\n").arg(crossing.other);
        if (crossing.windingCost > 0)
            tip += tr("Its winding steps cost %1 in the solve (its sign bound not counted).\n")
                       .arg(crossing.windingCost, 0, 'f', 3);
        tip += tr("Separation in windings, as solved / as measured: %1 (0.5 is a direct neighbour, 1.5 one sheet "
                  "over; it does not say which fiber lies outside).\n").arg(estimate);
        if (!crossing.signKnown)
            tip += tr("The normals do not say which of the two fibers lies outside: a direct neighbour "
                      "states nothing in the solve until they do.\n");
        tip += tr("State: %1.\n").arg(states[state]);
        tip += tr("direct: the two fibers lie on neighbouring sheets.\n"
                  "distant: farther apart. The estimate is kept if it says so too; otherwise the "
                  "distance is dropped and only the side stays, moved one sheet out.");
        const auto request = [this, index = int(i)](int chosen) {
            emit approvalCrossingStateRequested(index, chosen);
        };

        auto* full = new QWidget(viewer);
        full->setAutoFillBackground(true);
        full->setCursor(Qt::ArrowCursor);
        auto* layout = new QHBoxLayout(full);
        layout->setContentsMargins(3, 1, 3, 1);
        layout->setSpacing(3);
        QString text = crossing.signKnown ? estimate : tr("%1 sign ?").arg(estimate);
        if (crossing.windingCost > 0) text += tr(" · cost %1").arg(crossing.windingCost, 0, 'f', 2);
        auto* label = new QLabel(text, full);
        if (!crossing.signKnown) label->setStyleSheet(QStringLiteral("color: #d99a2b;"));
        layout->addWidget(label);
        auto* combo = new QComboBox(full);
        combo->addItems(states);
        combo->setCurrentIndex(state);
        combo->setFocusPolicy(Qt::NoFocus);
        layout->addWidget(combo);
        full->setToolTip(tip);
        connect(combo, &QComboBox::activated, this, request);
        if (crossing.cycle) {
            full->setObjectName(QStringLiteral("approvalCycleCrossing"));
            full->setAttribute(Qt::WA_StyledBackground);
            full->setStyleSheet(QStringLiteral("#approvalCycleCrossing { %1 background: palette(window); } "
                                               "#approvalCycleCrossing > QLabel { font-weight: bold; }")
                                    .arg(cycleFrame));
            layout->setContentsMargins(5, 3, 5, 3);
        }
        full->adjustSize();
        full->hide();

        // The same choices behind a small button: "?" undefined, "d" direct, "D" distant.
        auto* compact = new QToolButton(viewer);
        compact->setText(state == 0 ? QStringLiteral("?") : state == 1 ? QStringLiteral("d") : QStringLiteral("D"));
        compact->setPopupMode(QToolButton::InstantPopup);
        compact->setCursor(Qt::ArrowCursor);
        compact->setFocusPolicy(Qt::NoFocus);
        compact->setToolTip(tip);
        if (crossing.cycle)
            compact->setStyleSheet(QStringLiteral("QToolButton { %1 font-weight: bold; padding: 2px 5px; }")
                                       .arg(cycleFrame));
        auto* menu = new QMenu(compact);
        // The separation as solved / as measured as a heading, then the state to choose.
        auto* heading = menu->addAction(crossing.signKnown ? tr("solved / measured %1").arg(estimate)
                                                           : tr("solved / measured %1, sign ?").arg(estimate));
        heading->setEnabled(false);
        menu->addSeparator();
        for (int choice = 0; choice < states.size(); ++choice) {
            auto* action = menu->addAction(states[choice]);
            action->setCheckable(true);
            action->setChecked(choice == state);
            connect(action, &QAction::triggered, this, [request, choice]() { request(choice); });
        }
        compact->setMenu(menu);
        compact->adjustSize();
        compact->hide();
        _approvalCrossingBoxes.push_back({full, compact});
    }
    layoutApprovalCrossingBar();
}

void LineAnnotationDialog::layoutApprovalCrossingBar()
{
    auto* bar = static_cast<ApprovalCrossingLines*>(_approvalCrossingBar.data());
    if (!bar) {
        // The strips were rebuilt and took the boxes with them.
        if (_approvalMode && !_approvalDisplay.crossings.empty() && _stripViewers.size() > 1 && _stripViewers[1])
            rebuildApprovalCrossingBar();
        return;
    }
    if (!bar->parentWidget()) return;
    auto* parent = bar->parentWidget();
    bar->setGeometry(parent->rect());
    bar->lines.clear();
    auto* viewer = _stripViewers.size() > 1 ? _stripViewers[1].data() : nullptr;
    auto* view = viewer ? viewer->graphicsView() : nullptr;
    auto* quad = viewer ? dynamic_cast<QuadSurface*>(viewer->currentSurface()) : nullptr;
    const bool ready = view && quad && _hasGeneratedViews && viewer == parent;
    const auto toParent = [&](const QPointF& scene) {
        return parent->mapFromGlobal(view->viewport()->mapToGlobal(view->mapFromScene(scene)));
    };
    const QRect area = ready ? QRect(parent->mapFromGlobal(view->viewport()->mapToGlobal(QPoint(0, 0))),
                                     view->viewport()->size())
                             : QRect();
    // Per edge (0 top, 1 bottom) and row: the right end of what is placed.
    std::array<std::vector<int>, 2> rowEnd;
    const size_t count = std::min(_approvalCrossingBoxes.size(), _approvalDisplay.crossings.size());
    for (size_t i = 0; i < count; ++i) {
        if (auto* full = _approvalCrossingBoxes[i].full.data()) full->hide();
        if (auto* compact = _approvalCrossingBoxes[i].compact.data()) compact->hide();
    }
    // The opened cycle's relations take their places first: where boxes
    // would overlap, it is another crossing that shrinks to the button.
    for (const bool cyclePass : {true, false})
    for (size_t i = 0; ready && i < count; ++i) {
        const auto& crossing = _approvalDisplay.crossings[i];
        if (crossing.cycle != cyclePass) continue;
        auto* full = _approvalCrossingBoxes[i].full.data();
        auto* compact = _approvalCrossingBoxes[i].compact.data();
        if (!full || !compact) continue;
        const QPoint onLine = toParent(vc3d::line_annotation::generatedStripLinePositionToScene(
            viewer, quad, crossing.linePosition, &_generatedViews.stripPositionMap));
        if (onLine.x() < area.left() || onLine.x() > area.right()) continue;
        // The other fiber's crossing point in this strip decides the edge. It
        // is placed in this crossing's cross-section: its offset across the
        // strip there. A search for the nearest strip point instead finds
        // anything for a point off the strip, the fiber itself included.
        QPoint target = onLine;
        if (std::isfinite(crossing.otherPoint[0]))
            if (const auto scene = vc3d::line_annotation::generatedStripCrossSectionPointToScene(
                    viewer, quad, crossing.linePosition, &_generatedViews.stripPositionMap, crossing.otherPoint))
                target = toParent(*scene);
        const int edge = target.y() > onLine.y() ? 1 : 0;
        // The dropdown where it fits beside what is placed on its edge, the
        // small button otherwise; the button moves to a further row if needed.
        const auto place = [&](QWidget* widget, bool anyRow) {
            const QSize size = widget->sizeHint();
            const int left = std::clamp(onLine.x() - size.width() / 2, area.left(),
                                        std::max(area.left(), area.right() - size.width()));
            auto& rows = rowEnd[size_t(edge)];
            for (size_t row = 0; row < (anyRow ? rows.size() + 1 : std::max<size_t>(rows.size(), 1)); ++row) {
                if (row < rows.size() && left < rows[row] + 2) {
                    if (!anyRow) return false;
                    continue;
                }
                if (row > 0 && !anyRow) return false;
                if (row >= rows.size()) rows.resize(row + 1, area.left() - 10);
                const int step = int(row) * (size.height() + 2);
                const int top = edge == 0 ? area.top() + 2 + step : area.bottom() - 2 - size.height() - step;
                widget->setGeometry(left, top, size.width(), size.height());
                widget->show();
                widget->raise();
                rows[row] = left + size.width();
                bar->lines.push_back({QPoint(left + size.width() / 2, edge == 0 ? top + size.height() : top),
                                      target, crossing.cycle});
                return true;
            }
            return false;
        };
        if (!place(full, false)) place(compact, true);
    }
    bar->update();
}

void LineAnnotationDialog::setWorkspaceEmbedded(bool embedded)
{
    _workspaceEmbedded = embedded;
}

void LineAnnotationDialog::closeEvent(QCloseEvent* event)
{
    if (_closeAfterFinalizationAllowed) {
        _closing = true;
        clearGeneratedOverlayRefreshConnections();
        cancelArrowPan();
        if (_lineUpdateTimer) {
            _lineUpdateTimer->stop();
        }
        saveGeneratedViewStateSettings();
        if (!_workspaceEmbedded) {
            saveWindowGeometry();
        }
        QMainWindow::closeEvent(event);
        return;
    }
    event->ignore();
    emit closeFinalizationRequested(event);
}

CChunkedVolumeViewer* LineAnnotationDialog::addPane(
    const std::string& surfaceName,
    const QString& title,
    const CChunkedVolumeViewer::CameraState& camera)
{
    if (!_viewerManager || !_mdiArea) {
        return nullptr;
    }

    auto* base = _viewerManager->createViewer(surfaceName,
                                             title,
                                             _mdiArea,
                                             ViewerManager::ViewerRole::Annotation);
    if (!base) {
        return nullptr;
    }

    auto* viewer = qobject_cast<CChunkedVolumeViewer*>(base->asQObject());
    if (!viewer) {
        return nullptr;
    }

    auto* subWindow = qobject_cast<QMdiSubWindow*>(viewer->parentWidget());
    if (subWindow) {
        subWindow->showMaximized();
        connect(subWindow, &QObject::destroyed, this, [this, surfaceName]() {
            if (!_suppressPaneClosed) {
                emit paneClosed(surfaceName);
            }
        });
    }

    viewer->applyCameraState(camera);
    bindPaneInteractions(surfaceName, viewer, true);
    _panes.push_back(Pane{surfaceName, viewer, subWindow});
    return viewer;
}

void LineAnnotationDialog::bindPaneInteractions(const std::string& surfaceName,
                                                CChunkedVolumeViewer* viewer,
                                                bool seedPlacementEnabled)
{
    if (!viewer) {
        return;
    }

    viewer->setLineAnnotationPlacementPreviewEnabled(seedPlacementEnabled);
    viewer->installEventFilter(this);
    if (auto* view = viewer->graphicsView()) {
        view->installEventFilter(this);
        if (auto* viewport = view->viewport()) {
            viewport->installEventFilter(this);
        }
    }
    if (!seedPlacementEnabled) {
        return;
    }
    connect(viewer,
            &CChunkedVolumeViewer::sendLineAnnotationSeedRequested,
            this,
            [this, surfaceName](cv::Vec3f volumePoint, QPointF scenePoint) {
                emit lineSeedRequested(surfaceName, volumePoint, scenePoint);
            });
}

void LineAnnotationDialog::connectGeneratedOverlayRefresh(CChunkedVolumeViewer* viewer)
{
    if (!kGeneratedLineAnnotationOverlaysEnabled) {
        return;
    }
    if (!viewer) {
        return;
    }
    _generatedOverlayRefreshConnections.push_back(
        viewer->connectOverlaysUpdated(this, [this]() {
            if (_closing) {
                return;
            }
            // Every update bumps the generation, including ones coalesced into
            // an already-queued callback, so a landing pass can record exactly
            // which updates its full rebuild covered.
            ++_generatedOverlayRefreshGeneration;
            if (_generatedOverlayRefreshQueued) {
                return;
            }
            _generatedOverlayRefreshQueued = true;
            QTimer::singleShot(16, this, [this]() {
                if (_closing) {
                    return;
                }
                _generatedOverlayRefreshQueued = false;
                if (_generatedOverlayRefreshGeneration ==
                    _generatedOverlayRefreshCoveredGeneration) {
                    // A landing's rebuildGeneratedOverlays(true) already
                    // covered every update this callback was queued for
                    // (including the intersection request whose preparation is
                    // the expensive part). Updates arriving after the landing
                    // rebuild bump the generation, so they are never skipped.
                    return;
                }
                if (_arrowPanDirection != 0) {
                    // During a keyboard pan every tick rebuilds the dynamic
                    // overlays and shifts the static strip overlays with the
                    // camera right after the camera move (tickArrowPan), so a
                    // rebuild here would only re-place the control-point dots
                    // at an arbitrary phase relative to the ticks. The
                    // side-strip intersection request (which clones geometry
                    // and snapshots+hashes every fiber per call) waits for the
                    // landing's full refresh.
                    return;
                }
                rebuildGeneratedOverlays();
            });
        }));
}

void LineAnnotationDialog::connectLinkedCursorMirroring(
    std::vector<QPointer<CChunkedVolumeViewer>> panes)
{
    _linkedCursorPanes = std::move(panes);
    for (const auto& panePtr : _linkedCursorPanes) {
        auto* pane = panePtr.data();
        if (!pane) {
            continue;
        }
        pane->setLinkedCursorAlwaysEnabled(true);
        _generatedOverlayRefreshConnections.push_back(connect(
            pane,
            &CChunkedVolumeViewer::sendMouseMoveVolume,
            this,
            [this, pane](cv::Vec3f volumePoint, Qt::MouseButtons, Qt::KeyboardModifiers, QPointF scenePoint) {
                // Off-surface hovers emit non-finite positions; mirror those
                // as "no point" instead of a NaN readout.
                const bool finite = std::isfinite(volumePoint[0]) &&
                                    std::isfinite(volumePoint[1]) &&
                                    std::isfinite(volumePoint[2]);
                requestLinkedCursorMirror(
                    pane, finite ? std::optional<cv::Vec3f>(volumePoint) : std::nullopt,
                    finite ? std::optional<QPointF>(scenePoint) : std::nullopt);
            }));
        _generatedOverlayRefreshConnections.push_back(connect(
            pane->graphicsView(),
            &CVolumeViewerView::sendMouseLeftView,
            this,
            [this, pane]() {
                requestLinkedCursorMirror(pane, std::nullopt);
            }));
    }
    applyLinkedCursorMirroringToPanes();
}

void LineAnnotationDialog::applyLinkedCursorMirroringToPanes()
{
    const bool enabled = !_mirrorCursorAction || _mirrorCursorAction->isChecked();
    for (const auto& panePtr : _linkedCursorPanes) {
        auto* pane = panePtr.data();
        if (!pane) {
            continue;
        }
        pane->setLinkedCursorMirroringSuppressed(!enabled);
        if (!enabled) {
            // Same clear-on-disable as the global toggle: drops a mirrored cross
            // that is on screen right now, and with it the shared position
            // readout, which would otherwise sit frozen at the last hover.
            pane->setLinkedCursorVolumePoint(std::nullopt);
        }
    }
}

void LineAnnotationDialog::requestLinkedCursorMirror(CChunkedVolumeViewer* source,
                                                     const std::optional<cv::Vec3f>& point,
                                                     std::optional<QPointF> scenePoint)
{
    _linkedCursorSource = source;
    _pendingLinkedCursorPoint = point;
    _pendingLinkedCursorScenePoint = scenePoint;
    if (!point) refreshFiberWidthCursors();
    if (!_linkedCursorMirrorTimer) {
        _linkedCursorMirrorTimer = new QTimer(this);
        _linkedCursorMirrorTimer->setSingleShot(true);
        _linkedCursorMirrorTimer->setInterval(16);  // ~one global render tick
        connect(_linkedCursorMirrorTimer, &QTimer::timeout, this, [this]() {
            if (_closing) {
                return;
            }
            refreshFiberWidthCursors();
            for (const auto& panePtr : _linkedCursorPanes) {
                auto* pane = panePtr.data();
                if (pane && pane != _linkedCursorSource.data()) {
                    pane->setLinkedCursorVolumePoint(_pendingLinkedCursorPoint);
                }
            }
        });
    }
    if (!_linkedCursorMirrorTimer->isActive()) {
        _linkedCursorMirrorTimer->start();
    }
}

void LineAnnotationDialog::clearGeneratedOverlayRefreshConnections()
{
    for (const auto& connection : _generatedOverlayRefreshConnections) {
        QObject::disconnect(connection);
    }
    _generatedOverlayRefreshConnections.clear();
    // Drop any pending cursor mirror along with the connections that feed it,
    // so it can't fire across a pane rebuild and stamp a pre-rebuild point
    // onto the new panes.
    if (_linkedCursorMirrorTimer) {
        _linkedCursorMirrorTimer->stop();
    }
    _linkedCursorPanes.clear();
    _linkedCursorSource.clear();
    _pendingLinkedCursorPoint.reset();
    _pendingLinkedCursorScenePoint.reset();
    _generatedOverlayRefreshQueued = false;
    _generatedOverlayRefreshGeneration = 0;
    _generatedOverlayRefreshCoveredGeneration = 0;
}

double LineAnnotationDialog::carriedLinePosition(
    const std::vector<cv::Vec3f>& oldLinePoints,
    const std::vector<GeneratedOverlay::ControlPointMarker>& oldControls,
    const std::vector<vc3d::line_annotation::GeneratedPendingPlacement>& oldResolvedPlacements,
    uint64_t oldLineRevision,
    const std::vector<cv::Vec3f>& newLinePoints,
    const std::vector<GeneratedOverlay::ControlPointMarker>& newControls,
    uint64_t newLineRevision,
    double oldPosition) const
{
    // A control set indexes its line when every marker's revision names it;
    // revision 0 on either side is "unknown" and trusted. A set that indexes
    // another line (a provisional publish) anchors nothing: without anchors
    // the carry degrades to the plain remap.
    const auto indexesLine = [](const std::vector<GeneratedOverlay::ControlPointMarker>& controls,
                                uint64_t lineRevision) {
        if (lineRevision == 0) {
            return true;
        }
        return std::all_of(controls.begin(), controls.end(), [lineRevision](const auto& control) {
            return control.lineRevision == 0 || control.lineRevision == lineRevision;
        });
    };
    std::vector<vc3d::line_annotation::GeneratedLineCarryControl> oldCarry =
        indexesLine(oldControls, oldLineRevision)
            ? vc3d::line_annotation::generatedLineCarryControls(oldControls)
            : std::vector<vc3d::line_annotation::GeneratedLineCarryControl>{};
    // A control placed since the displayed line was published (its publish
    // indexes the controller's line) is anchored where this dialog placed
    // it on the displayed line: a cursor working past that control is
    // carried relative to it, not to the control before it.
    vc3d::line_annotation::appendGeneratedLineCarryControls(
        oldCarry, oldResolvedPlacements, oldLineRevision);
    const std::vector<vc3d::line_annotation::GeneratedLineCarryControl> newCarry =
        indexesLine(newControls, newLineRevision)
            ? vc3d::line_annotation::generatedLineCarryControls(newControls)
            : std::vector<vc3d::line_annotation::GeneratedLineCarryControl>{};
    return vc3d::line_annotation::carriedGeneratedLinePosition(
        oldLinePoints, oldCarry, newLinePoints, newCarry, oldPosition);
}

void LineAnnotationDialog::anchorGeneratedStripSurfacesForUpdate(
    QuadSurface* newLineSurface,
    QuadSurface* newLineSideSlice,
    const vc::lasagna::LineStripPositionMap& newPositionMap,
    const std::vector<cv::Vec3f>& newLinePoints,
    const std::vector<GeneratedOverlay::ControlPointMarker>& newControls,
    uint64_t newLineRevision) const
{
    if (!_hasGeneratedViews || _stripViewers.size() != 2 || newLinePoints.empty()) {
        return;
    }
    const std::array<QuadSurface*, 2> oldQuads{
        _generatedViews.lineSurface.get(),
        _generatedViews.lineSideSlice.get()};
    const std::array<QuadSurface*, 2> newQuads{newLineSurface, newLineSideSlice};
    // The new strips' centre row is where each camera stays pinned (the row
    // layout is normally unchanged, so this is a no-op most of the time).
    for (size_t i = 0; i < newQuads.size(); ++i) {
        // (The approval window's side strip pans freely and is never pinned.)
        if (_stripViewers[i] && newQuads[i] && !(_approvalMode && i == 1)) {
            _stripViewers[i]->setPinnedSurfaceY(generatedStripCenterlineSurfaceY(newQuads[i]));
        }
    }
    for (size_t i = 0; i < oldQuads.size(); ++i) {
        auto* stripViewer = _stripViewers[i].data();
        QuadSurface* newQuad = newQuads[i];
        if (!stripViewer || !newQuad) {
            continue;
        }
        // Which fiber spot is under this strip camera's center right now, on
        // the still-registered old surface?
        const auto camera = stripViewer->cameraState();
        const double oldPosition = stripCameraLinePosition(
            camera, oldQuads[i], _generatedViews.stripPositionMap);
        if (!std::isfinite(oldPosition)) {
            continue;
        }
        // The same fiber spot's position on the new line (carried relative
        // to the controls around it, like the current position), and its
        // surface X under the new strip's (un-shifted) parameterization.
        const double newPosition = carriedLinePosition(
            _generatedViews.linePoints,
            _overviewLineSpaceControls,
            _overviewResolvedArcs,
            _generatedViews.lineRevision,
            newLinePoints,
            newControls,
            newLineRevision,
            oldPosition);
        const auto* points = std::as_const(*newQuad).rawPointsPtr();
        if (!points || points->empty()) {
            continue;
        }
        const double gridColumn = newPositionMap.valid()
            ? newPositionMap.originalPositionToStripGridColumn(newPosition)
            : newPosition;
        if (!std::isfinite(gridColumn)) {
            continue;
        }
        const double clampedColumn = std::clamp(
            gridColumn, 0.0, static_cast<double>(points->cols - 1));
        const double newSurfaceX = newQuad->gridToSurface(
            {clampedColumn, static_cast<double>(points->rows / 2)})[0];
        if (!std::isfinite(newSurfaceX)) {
            continue;
        }
        const double delta = newSurfaceX - static_cast<double>(camera.surfacePtrX);
        if (delta == 0.0) {
            return;
        }
        // One shared shift for both strips: their cameras are X-linked, so a
        // per-strip delta would tear the link apart. Both strips are built
        // from the same line at the same along-spacing, so the first usable
        // strip's delta is the right one for both. Y is left alone -- the
        // cameras are pinned to the centre row, which the cross-strip
        // parameterization keeps stable.
        for (QuadSurface* quad : newQuads) {
            if (quad) {
                quad->shiftSurfaceOrigin({delta, 0.0});
            }
        }
        return;
    }
}

bool LineAnnotationDialog::setGeneratedLineViews(
    GeneratedViews views,
    const CChunkedVolumeViewer::CameraState& camera)
{
    cancelCrossSectionDrag(tr("the views were rebuilt while it was pending"));
    if (!_viewerManager || !_layout || views.linePoints.empty() ||
        views.lineUpVectors.size() != views.linePoints.size() ||
        !views.lineSurface || !views.lineSideSlice ||
        !views.currentCutSurface || !views.sideCutSurface) {
        return false;
    }

    _fibers3DDirty = true;
    // In-place update: every control-point placement re-materializes the views,
    // and the controller re-registers the new surfaces in CState under the SAME
    // names before calling us, so the live viewers have already adopted them via
    // surfaceChanged (view centers preserved). Rebuilding the panes -- the
    // previous behavior -- destroyed and recreated all four rendered viewers,
    // producing a
    // visible blank/jump on every placement.
    if (_hasGeneratedViews && _currentCutViewer && _sideCutViewer &&
        _stripViewers.size() == 2 && _stripViewers[0] && _stripViewers[1] &&
        _generatedViews.currentCutName == views.currentCutName &&
        _generatedViews.sideCutName == views.sideCutName &&
        _generatedViews.lineSurfaceName == views.lineSurfaceName &&
        _generatedViews.lineSideSliceName == views.lineSideSliceName) {
        // Snapshot the on-screen view data: each pane keeps drawing its overlays
        // from this until it adopts a rendered frame of the re-optimized
        // surfaces (hooks below), so overlays and image update together. Taken
        // before the adoption below, these copies of the previous state also
        // serve as the rollback if the cut frames cannot be built: the caller
        // restores the previous surfaces on failure, and this dialog must not
        // keep the new geometry metadata beside them.
        _heldGeneratedViews = _generatedViews;
        _heldControlIndex = _generatedControlIndex;
        _heldLinePosition = _currentLinePosition;
        _heldOverviewLineSpaceControls = _overviewLineSpaceControls;
        _heldOverviewDisplayedLayout = _overviewDisplayedLayout;
        _heldPendingPlacements = _pendingPlacements;
        const bool heldControlsRebased = _controlsRebased;

        const double previousLinePosition = _currentLinePosition;
        const float previousDisplayTangentSign = _displayTangentSign;
        _generatedViews = std::move(views);
        _generatedViews.dimmedLineRanges = _lineRanges.dimmed;
        invalidateStripContextIndex();
        noteDisplayedLineControls();
        _displayTangentSign = vc3d::line_annotation::generatedDisplayTangentSign(
            _generatedViews.linePoints,
            _generatedViews.lineNormals);
        _generatedControlIndex =
            vc3d::line_annotation::buildGeneratedControlPointLinePositionIndex(
                _generatedViews.controlPoints);
        const double maxLinePosition =
            static_cast<double>(_generatedViews.linePoints.size() - 1);
        // Land the current position on the same fiber spot: positions renumber
        // when the line is re-optimized, so the old numeric position is
        // carried relative to the controls around it (the same spot within
        // its span; the same distance past the last control in a re-traced
        // tail) instead of reused. Deliberately never recentered on a
        // just-placed control point -- an update must not move the view (the
        // cameras belong to the user, who may be mid-pan).
        const double targetLinePosition = carriedLinePosition(
            _heldGeneratedViews.linePoints,
            _heldOverviewLineSpaceControls,
            _overviewResolvedArcs,
            _heldGeneratedViews.lineRevision,
            _generatedViews.linePoints,
            _generatedViews.controlPoints,
            _generatedViews.lineRevision,
            previousLinePosition);
        _currentLinePosition =
            std::clamp(targetLinePosition, 0.0, maxLinePosition);
        {
            // Diagnostic for the position jump this carry replaces: the plain
            // nearest-vertex remap would have landed far from the carried
            // position (another wrap of the fiber, typically).
            constexpr double kDivergenceSamples = 50.0;
            const double plainRemap = vc3d::line_annotation::remappedGeneratedLinePosition(
                _heldGeneratedViews.linePoints,
                _generatedViews.linePoints,
                previousLinePosition);
            if (std::isfinite(plainRemap) &&
                std::abs(plainRemap - _currentLinePosition) > kDivergenceSamples) {
                Logger()->info(
                    "line annotation: current position {:.1f} carried to {:.1f} "
                    "(plain remap {:.1f}; old line {} points, new line {} points)",
                    previousLinePosition,
                    _currentLinePosition,
                    plainRemap,
                    _heldGeneratedViews.linePoints.size(),
                    _generatedViews.linePoints.size());
            }
        }
        // The one step of the in-place update that can fail, validated before
        // the overlay-swap flags, offsets and viewer properties are touched:
        // set earlier, those would describe an update that never happened, for
        // swap callbacks that are never installed. The two update calls write
        // only into the *new* cut surfaces, which the caller discards on
        // failure, so restoring the fields above is the whole rollback.
        if (!updatePlaneSurface(_generatedViews.currentCutSurface.get(),
                                _currentLinePosition) ||
            !updateSidePlaneSurface(_generatedViews.sideCutSurface.get(),
                                    _currentLinePosition)) {
            _generatedViews = _heldGeneratedViews;
            _generatedViews.dimmedLineRanges = _lineRanges.dimmed;
            invalidateStripContextIndex();
            // The held controls may be a provisional publish; the line-space
            // bookkeeping is restored from its own snapshot.
            _overviewLineSpaceControls = _heldOverviewLineSpaceControls;
            _overviewDisplayedLayout = _heldOverviewDisplayedLayout;
            _pendingPlacements = _heldPendingPlacements;
            _controlsRebased = heldControlsRebased;
            _generatedControlIndex = _heldControlIndex;
            _currentLinePosition = previousLinePosition;
            _displayTangentSign = previousDisplayTangentSign;
            return false;
        }
        // The re-optimized views renumber line positions, so an in-flight
        // keyboard pan's velocity and targets refer to the old line: stop it.
        // After validation, deliberately — a rejected update leaves the old
        // line on screen, where that pan is still valid. No timer can fire
        // between here and the mutations above; this function is synchronous.
        cancelArrowPan();
        _currentCutOverlaySwapPending = true;
        _sideCutOverlaySwapPending = true;
        _stripOverlaySwapPending.assign(_stripViewers.size(), true);
        // The glow was drawn on the frame about to be replaced.
        for (size_t i = 0; i < _stripViewers.size(); ++i) {
            clearStripContextHover(i);
        }
        _currentCutNormalOffsetVx = 0.0;
        _currentCutStraightAheadActive = false;
        _sideCutNormalOffsetVx = 0.0;
        _currentCutViewer->setProperty("vc_custom_normal_offset_vx", 0.0);
        _sideCutViewer->setProperty("vc_custom_normal_offset_vx", 0.0);
        _currentCutViewer->markSurfaceGeometryChanged();
        _currentCutViewer->renderVisible("line annotation views updated");
        _sideCutViewer->markSurfaceGeometryChanged();
        _sideCutViewer->renderVisible("line annotation views updated");
        for (const auto& stripViewer : _stripViewers) {
            if (stripViewer) {
                // Bump the strip's geometry epoch too, so the swap hooks below
                // can tell post-update frames from stale in-flight ones.
                stripViewer->markSurfaceGeometryChanged();
                stripViewer->renderVisible("line annotation views updated");
            }
        }
        // Adopting the re-registered surfaces cleared each viewer's scene
        // (onSurfaceChanged does _scene->clear()), deleting the pooled overlay
        // items; drop our cached pointers so the rebuild recreates them.
        clearFastGeneratedOverlayItemRefs();
        // Per pane: swap to the new overlays only once the pane DISPLAYS a
        // frame of the post-update geometry. renderFrameCompleted fires at
        // every frame adoption, and a render submitted before the placement
        // can adopt first -- so gate on the displayed frame's geometry epoch
        // matching the viewer's current one instead of on the first adoption.
        const auto hookOverlaySwap = [this](CChunkedVolumeViewer* viewer,
                                            bool LineAnnotationDialog::*pendingFlag) {
            if (!viewer) {
                this->*pendingFlag = false;
                return;
            }
            auto connection = std::make_shared<QMetaObject::Connection>();
            *connection = connect(
                viewer,
                &CChunkedVolumeViewer::renderFrameCompleted,
                this,
                [this, viewer, connection, pendingFlag](std::uint64_t, double) {
                    if (_closing) {
                        QObject::disconnect(*connection);
                        return;
                    }
                    if (viewer->displayedSurfaceGeometryEpoch() !=
                        viewer->surfaceGeometryEpoch()) {
                        return;  // stale in-flight frame; keep waiting
                    }
                    QObject::disconnect(*connection);
                    this->*pendingFlag = false;
                    rebuildGeneratedStaticStripOverlays();
                    rebuildGeneratedDynamicOverlays();
                });
        };
        hookOverlaySwap(_currentCutViewer.data(),
                        &LineAnnotationDialog::_currentCutOverlaySwapPending);
        hookOverlaySwap(_sideCutViewer.data(),
                        &LineAnnotationDialog::_sideCutOverlaySwapPending);
        const auto hookStripOverlaySwap = [this](CChunkedVolumeViewer* viewer,
                                                 size_t stripIndex) {
            if (!viewer) {
                if (stripIndex < _stripOverlaySwapPending.size()) {
                    _stripOverlaySwapPending[stripIndex] = false;
                }
                return;
            }
            auto connection = std::make_shared<QMetaObject::Connection>();
            *connection = connect(
                viewer,
                &CChunkedVolumeViewer::renderFrameCompleted,
                this,
                [this, viewer, connection, stripIndex](std::uint64_t, double) {
                    if (_closing) {
                        QObject::disconnect(*connection);
                        return;
                    }
                    if (viewer->displayedSurfaceGeometryEpoch() !=
                        viewer->surfaceGeometryEpoch()) {
                        return;
                    }
                    QObject::disconnect(*connection);
                    if (stripIndex < _stripOverlaySwapPending.size()) {
                        _stripOverlaySwapPending[stripIndex] = false;
                    }
                    rebuildGeneratedStaticStripOverlays();
                    rebuildGeneratedDynamicOverlays();
                });
        };
        for (size_t i = 0; i < _stripViewers.size(); ++i) {
            hookStripOverlaySwap(_stripViewers[i].data(), i);
        }
        updatePauseIndicator();
        updateOptimizationStatusIndicator();
        updateUmbilicusNotice();
        rebuildGeneratedOverlays();
        if (_showAsMeshAction) {
            _showAsMeshAction->setEnabled(true);
        }
        if (_fullOptimizationAction) {
            _fullOptimizationAction->setEnabled(true);
        }
        if (_resetViewsAction) {
            _resetViewsAction->setEnabled(true);
        }
        return true;
    }

    if (_showAsMeshAction) {
        _showAsMeshAction->setEnabled(false);
    }
    if (_fullOptimizationAction) {
        _fullOptimizationAction->setEnabled(false);
    }
    if (_resetViewsAction) {
        _resetViewsAction->setEnabled(false);
    }

    const bool replacingGeneratedViews = _hasGeneratedViews;
    const double previousCurrentLinePosition = _currentLinePosition;

    bool haveCurrentCutCamera = false;
    CChunkedVolumeViewer::CameraState currentCutCamera;
    if (_currentCutViewer) {
        currentCutCamera = _currentCutViewer->cameraState();
        haveCurrentCutCamera = true;
    }

    bool haveSideCutCamera = false;
    CChunkedVolumeViewer::CameraState sideCutCamera;
    if (_sideCutViewer) {
        sideCutCamera = _sideCutViewer->cameraState();
        haveSideCutCamera = true;
    }

    std::vector<CChunkedVolumeViewer::CameraState> stripCameras;
    stripCameras.reserve(_stripViewers.size());
    for (const auto& viewer : _stripViewers) {
        if (viewer) {
            stripCameras.push_back(viewer->cameraState());
        }
    }

    if (_generatedOuterSplitter) {
        _savedOuterSplitterSizes = _generatedOuterSplitter->sizes();
    }
    if (_generatedTopSplitter) {
        _savedTopSplitterSizes = _generatedTopSplitter->sizes();
    }
    if (_generatedStripSplitter) {
        _savedStripSplitterSizes = _generatedStripSplitter->sizes();
    }

    clearGeneratedOverlayRefreshConnections();
    cancelArrowPan();
    // Drop all viewer references BEFORE deleting the widgets: destroying a
    // viewer synchronously delivers events (ChildRemoved/Hide/...) through our
    // eventFilter, which must not dereference a half-destroyed viewer via
    // _stripViewers/cut viewers (QPointers only clear once ~QObject runs).
    _panes.clear();
    _stripViewers.clear();
    _stripHoverLocalPos.clear();
    _stripHoverDrawn.clear();
    _overviewBar = nullptr;
    _currentCutOverlaySwapPending = false;
    _sideCutOverlaySwapPending = false;
    _stripOverlaySwapPending.clear();
    clearFastGeneratedOverlayItemRefs();
    _currentCutViewer = nullptr;
    _sideCutViewer = nullptr;
    _suppressPaneClosed = true;
    if (_mdiArea) {
        _layout->removeWidget(_mdiArea);
        delete _mdiArea;
        _mdiArea = nullptr;
    }
    _suppressPaneClosed = false;
    for (auto& container : _generatedContainers) {
        if (container) {
            _layout->removeWidget(container);
            delete container;
        }
    }
    _generatedContainers.clear();
    _generatedTopWidget = nullptr;

    _generatedViews = views;
    _generatedViews.dimmedLineRanges = _lineRanges.dimmed;
    invalidateStripContextIndex();
    // Freshly built views (a new fiber, or panes rebuilt from scratch): the
    // settled layout, if any, belonged to the previous geometry.
    _overviewSettledLayout = {};
    _overviewProvisionalFractions.clear();
    _pendingPlacements.clear();
    _overviewResolvedArcs.clear();
    noteDisplayedLineControls();
    _displayTangentSign = vc3d::line_annotation::generatedDisplayTangentSign(
        _generatedViews.linePoints,
        _generatedViews.lineNormals);
    _generatedControlIndex =
        vc3d::line_annotation::buildGeneratedControlPointLinePositionIndex(
            _generatedViews.controlPoints);
    _hasGeneratedViews = true;
    _currentCutFollowsStripMouse = views.initialCurrentCutFollowsStripMouse;
    _currentCutNormalOffsetVx = 0.0;
    _currentCutStraightAheadActive = false;
    _sideCutNormalOffsetVx = 0.0;
    if (!replacingGeneratedViews) {
        _currentCutManualRotation = cv::Matx33f::eye();
        _currentCutManualRotationActive = false;
    }
    const double maxLinePosition = static_cast<double>(views.linePoints.size() - 1);
    _currentLinePosition = replacingGeneratedViews
        ? std::clamp(previousCurrentLinePosition, 0.0, maxLinePosition)
        : std::clamp(static_cast<double>(views.initialCenterIndex), 0.0, maxLinePosition);
    if (!updatePlaneSurface(views.currentCutSurface.get(), _currentLinePosition)) {
        return false;
    }
    if (!updateSidePlaneSurface(views.sideCutSurface.get(), _currentLinePosition)) {
        return false;
    }

    // One frame around the four CT panes. A splitter adopts every child widget
    // as a pane, so the frame sits on a plain holder around the outer splitter;
    // the holder's margins keep the ring off the panes.
    auto* ctPanes = new QWidget(this);
    ctPanes->setObjectName(QStringLiteral("LineAnnotationCtPanes"));
    auto* ctPanesLayout = new QVBoxLayout(ctPanes);
    ctPanesLayout->setContentsMargins(PaneBorder::kWidthPx, PaneBorder::kWidthPx,
                                      PaneBorder::kWidthPx, PaneBorder::kWidthPx);
    ctPanesLayout->setSpacing(0);
    auto* outerSplitter = new QSplitter(Qt::Vertical, ctPanes);
    outerSplitter->setObjectName(QStringLiteral("LineAnnotationOuterSplitter"));
    outerSplitter->setChildrenCollapsible(false);
    outerSplitter->installEventFilter(this);
    ctPanesLayout->addWidget(outerSplitter);
    _generatedContainers.push_back(ctPanes);
    _generatedOuterSplitter = outerSplitter;
    _layout->addWidget(ctPanes, 1);
    addPaneBorder(ctPanes);

    auto* topSplitter = new QSplitter(Qt::Horizontal, outerSplitter);
    topSplitter->setObjectName(QStringLiteral("LineAnnotationTopSplitter"));
    topSplitter->setChildrenCollapsible(false);
    topSplitter->installEventFilter(this);
    _generatedTopWidget = topSplitter;
    _generatedTopSplitter = topSplitter;
    outerSplitter->addWidget(topSplitter);

    auto* currentBase = _viewerManager->createViewerInWidget(
        views.currentCutName,
        topSplitter,
        ViewerManager::ViewerRole::Annotation);
    auto* currentViewer = currentBase
        ? qobject_cast<CChunkedVolumeViewer*>(currentBase->asQObject())
        : nullptr;
    if (!currentViewer) {
        return false;
    }
    currentViewer->setObjectName(tr("Current Line Cut"));
    // This pane's top-left corner holds the one cursor-position readout shared
    // by all generated panes (fed by connectLinkedCursorMirroring).
    currentViewer->setProperty("vc_status_stats_top_right", true);
    auto currentApplyCamera = haveCurrentCutCamera
        ? currentCutCamera
        : generatedPaneCamera(currentViewer, camera);
    if (!haveCurrentCutCamera && _haveSavedCurrentCutZoom) {
        currentApplyCamera.scale = _savedCurrentCutZoom;
    }
    currentViewer->applyCameraState(currentApplyCamera);
    if (!haveCurrentCutCamera && finitePoint(_generatedViews.focusPoint)) {
        currentViewer->centerOnVolumePoint(_generatedViews.focusPoint);
    }
    currentViewer->setShiftScrollOverride(
        [this](int steps, QPointF, Qt::KeyboardModifiers modifiers) {
            // Ctrl+Shift slides the plane straight ahead (off the model line);
            // plain Shift steps along the line and the cut plane never leaves it.
            if (modifiers.testFlag(Qt::ControlModifier)) {
                return shiftCurrentCutStraightAheadByScrollSteps(steps);
            }
            return shiftCurrentLinePositionByScrollSteps(steps);
        });
    bindPaneInteractions(views.currentCutName, currentViewer, false);
    connect(currentViewer,
            &CChunkedVolumeViewer::sendMousePressVolume,
            this,
            [this](cv::Vec3f volumePoint,
                   cv::Vec3f,
                   Qt::MouseButton button,
                   Qt::KeyboardModifiers modifiers,
                   QPointF) {
                if (button == Qt::LeftButton && modifiers == Qt::NoModifier) {
                    if (!controlPointPlacementAllowedAt(_currentLinePosition)) {
                        return;
                    }
                    setCurrentCutFollowsStripMouse(true);
                    const uint64_t token = recordPendingPlacement(volumePoint, _currentLinePosition);
                    emit generatedControlPointRequested(_generatedViews.currentCutName,
                                                        volumePoint,
                                                        _currentLinePosition,
                                                        interpolatedLinePoint(_currentLinePosition));
                    retirePendingPlacement(token);
                }
            });
    topSplitter->addWidget(currentViewer);
    _currentCutViewer = currentViewer;
    _panes.push_back(Pane{views.currentCutName, currentViewer, {}});
    connectGeneratedOverlayRefresh(currentViewer);

    auto* sideBase = _viewerManager->createViewerInWidget(
        views.sideCutName,
        topSplitter,
        ViewerManager::ViewerRole::Annotation);
    auto* sideViewer = sideBase
        ? qobject_cast<CChunkedVolumeViewer*>(sideBase->asQObject())
        : nullptr;
    if (!sideViewer) {
        return false;
    }
    sideViewer->setObjectName(tr("Line Side Cut"));
    auto sideApplyCamera = haveSideCutCamera
        ? sideCutCamera
        : generatedPaneCamera(sideViewer, camera);
    if (!haveSideCutCamera && _haveSavedSideCutZoom) {
        sideApplyCamera.scale = _savedSideCutZoom;
    }
    sideViewer->applyCameraState(sideApplyCamera);
    if (!haveSideCutCamera && finitePoint(_generatedViews.focusPoint)) {
        sideViewer->centerOnVolumePoint(_generatedViews.focusPoint);
    }
    sideViewer->setProperty("vc_show_custom_normal_offset", true);
    sideViewer->setProperty("vc_custom_normal_offset_vx", _sideCutNormalOffsetVx);
    sideViewer->setProperty("vc_status_stats_top_right", true);
    sideViewer->setProperty("vc_hide_status_position", true);
    sideViewer->setShiftScrollOverride(
        [this](int steps, QPointF, Qt::KeyboardModifiers) {
            return shiftSideCutPlaneNormalOffsetByScrollSteps(steps);
        });
    bindPaneInteractions(views.sideCutName, sideViewer, false);
    connect(sideViewer,
            &CChunkedVolumeViewer::sendMousePressVolume,
            this,
            [this](cv::Vec3f volumePoint,
                   cv::Vec3f,
                   Qt::MouseButton button,
                   Qt::KeyboardModifiers modifiers,
                   QPointF) {
                if (button == Qt::LeftButton && modifiers == Qt::NoModifier) {
                    if (!controlPointPlacementAllowedAt(_currentLinePosition)) {
                        return;
                    }
                    setCurrentCutFollowsStripMouse(true);
                    const uint64_t token = recordPendingPlacement(volumePoint, _currentLinePosition);
                    emit generatedControlPointRequested(_generatedViews.sideCutName,
                                                        volumePoint,
                                                        _currentLinePosition,
                                                        interpolatedLinePoint(_currentLinePosition));
                    retirePendingPlacement(token);
                }
            });
    topSplitter->addWidget(sideViewer);
    _sideCutViewer = sideViewer;
    _panes.push_back(Pane{views.sideCutName, sideViewer, {}});
    connectGeneratedOverlayRefresh(sideViewer);
    topSplitter->setStretchFactor(0, 1);
    topSplitter->setStretchFactor(1, 1);

    auto* stripSplitter = new QSplitter(Qt::Vertical, outerSplitter);
    stripSplitter->setObjectName(QStringLiteral("LineAnnotationStripSplitter"));
    stripSplitter->setChildrenCollapsible(false);
    stripSplitter->installEventFilter(this);
    _generatedStripSplitter = stripSplitter;
    outerSplitter->addWidget(stripSplitter);

    // Schematic overview bar between the button row and the cut views: a
    // straight line with the control points, no volume rendering at all. Fixed
    // height; the annotation compresses horizontally as it grows. Registered in
    // _generatedContainers so the rebuild teardown deletes it like the splitter
    // containers.
    auto* overviewBar = new LineAnnotationOverviewBar(centralWidget());
    overviewBar->setObjectName(QStringLiteral("lineAnnotationOverviewBar"));
    overviewBar->setFixedHeight(kOverviewBarHeightPx);
    overviewBar->controlContextRequested = [this](double linePosition,
                                                  QPoint globalPos) {
        forwardOverviewControlContextMenu(linePosition, globalPos);
    };
    _layout->insertWidget(2, overviewBar, 0);
    _generatedContainers.push_back(overviewBar);
    _overviewBar = overviewBar;

    const std::pair<std::string, QString> stripSpecs[] = {
        {views.lineSurfaceName, views.lineSurfaceTitle},
        {views.lineSideSliceName, views.lineSideSliceTitle},
    };
    for (size_t stripIndex = 0; stripIndex < std::size(stripSpecs); ++stripIndex) {
        const auto& [surfaceName, title] = stripSpecs[stripIndex];
        auto* base = _viewerManager->createViewerInWidget(
            surfaceName,
            stripSplitter,
            ViewerManager::ViewerRole::Annotation);
        auto* viewer = base ? qobject_cast<CChunkedVolumeViewer*>(base->asQObject()) : nullptr;
        if (!viewer) {
            return false;
        }
        viewer->setObjectName(title);
        // The strips are camera-linked, so the zoom/scale stats are shown once
        // (top-right of the top strip); each keeps its own normal offset in
        // the top-left, and the shared cursor readout lives in the current cut.
        viewer->setProperty("vc_hide_status_position", true);
        viewer->setProperty("vc_hide_status_poi", true);
        if (stripIndex == 0) {
            viewer->setProperty("vc_status_stats_top_right", true);
        } else {
            viewer->setProperty("vc_hide_status_stats", true);
        }
        const bool haveStripCamera = stripIndex < stripCameras.size();
        auto stripCamera = haveStripCamera
            ? stripCameras[stripIndex]
            : generatedPaneCamera(viewer, camera);
        if (!haveStripCamera) {
            if (const auto center =
                    generatedStripSurfaceCenter(viewer, _currentLinePosition,
                                                &views.stripPositionMap)) {
                stripCamera.surfacePtrX = (*center)[0];
                stripCamera.surfacePtrY = (*center)[1];
            }
            if (const auto focusedScale = generatedStripScaleForLinePositionRange(
                    viewer,
                    views.initialStripLinePositionRange,
                    &views.stripPositionMap)) {
                stripCamera.scale = *focusedScale;
            }
            if (!views.initialFitWholeLine && stripIndex < _savedStripZooms.size()) {
                stripCamera.scale = _savedStripZooms[stripIndex];
            }
        }
        // The fiber line stays on the strip's vertical centre: pans move the
        // strip along the line only and zooms are anchored on the centre row.
        // Except the side strip of the approval window: the fibers crossing
        // above and below the line have to be reachable, so it pans freely.
        if (_approvalMode && stripIndex == 1)
            viewer->setPinnedSurfaceY(std::nullopt);
        else
            viewer->setPinnedSurfaceY(generatedStripCenterlineSurfaceY(
                dynamic_cast<QuadSurface*>(viewer->currentSurface())));
        viewer->applyCameraState(stripCamera);
        bindPaneInteractions(surfaceName, viewer, false);
        connect(viewer,
                &CChunkedVolumeViewer::sendMouseMoveVolume,
                this,
                [this, viewer, stripIndex](cv::Vec3f, Qt::MouseButtons, Qt::KeyboardModifiers, QPointF scenePoint) {
                    if (stripIndex < _stripHoverLocalPos.size()) {
                        _stripHoverLocalPos[stripIndex] = viewer->graphicsView()->mapFromScene(scenePoint);
                    }
                    // A mouse-drag pan moves the camera in this same event,
                    // before this signal; the markers follow only with the
                    // coalesced rebuild, which refreshes the glow itself.
                    // Drawing now would put the glow where the markers are
                    // not yet, so it waits while the placement is stale.
                    if (stripStaticPlacementCurrent(stripIndex)) {
                        updateStripContextHover(stripIndex, scenePoint);
                    }
                    if (!_currentCutFollowsStripMouse) {
                        return;
                    }
                    const double position = linePositionFromStripScene(viewer, scenePoint);
                    if (std::isfinite(position)) {
                        requestCurrentLinePosition(position);
                    }
                });
        connect(viewer->graphicsView(),
                &CVolumeViewerView::sendMouseLeftView,
                this,
                [this, stripIndex]() {
                    if (stripIndex < _stripHoverLocalPos.size()) {
                        _stripHoverLocalPos[stripIndex].reset();
                    }
                    clearStripContextHover(stripIndex);
                });
        // For the move positions a drag handler consumes (eventFilter).
        viewer->graphicsView()->viewport()->installEventFilter(this);
        connect(viewer,
                &CChunkedVolumeViewer::sendMousePressVolume,
                this,
                [this, viewer, surfaceName](cv::Vec3f volumePoint,
                                            cv::Vec3f,
                                            Qt::MouseButton button,
                                            Qt::KeyboardModifiers modifiers,
                                            QPointF scenePoint) {
                    if (button != Qt::LeftButton || modifiers != Qt::NoModifier) {
                        return;
                    }
                    const double position = linePositionFromStripScene(viewer, scenePoint);
                    if (std::isfinite(position)) {
                        setCurrentCutFollowsStripMouse(true);
                        setCurrentLinePosition(position);
                        if (!controlPointPlacementAllowedAt(position)) {
                            return;
                        }
                        const uint64_t token = recordPendingPlacement(volumePoint, position);
                        emit generatedControlPointRequested(surfaceName,
                                                            volumePoint,
                                                            position,
                                                            interpolatedLinePoint(position));
                        retirePendingPlacement(token);
                    }
                });
        stripSplitter->addWidget(viewer);
        _stripViewers.push_back(viewer);
        _stripHoverLocalPos.push_back(std::nullopt);
        _stripHoverDrawn.push_back({});
        _panes.push_back(Pane{surfaceName, viewer, {}});
        connectGeneratedOverlayRefresh(viewer);
        // Strips share their along-line position and zoom; overlaysUpdated is
        // the only notification pan/zoom emit, and syncLinkedStripCamera
        // no-ops when the cameras already agree.
        _generatedOverlayRefreshConnections.push_back(
            viewer->connectOverlaysUpdated(this, [this, viewer]() {
                syncLinkedStripCamera(viewer);
                layoutApprovalCrossingBar();
                // The hover glow is NOT re-resolved here: the markers it sits
                // on move only with the coalesced static rebuild (16 ms) or
                // the pan tick's translation, and both refresh it themselves,
                // so glow and marker move in the same paint.
            }));
    }
    if (!_stripViewers.empty()) {
        syncLinkedStripCamera(_stripViewers.front().data());
    }
    connectLinkedCursorMirroring(
        {_currentCutViewer, _sideCutViewer, _stripViewers[0], _stripViewers[1]});

    stripSplitter->setStretchFactor(0, 1);
    stripSplitter->setStretchFactor(1, 1);
    outerSplitter->setStretchFactor(0, 2);
    outerSplitter->setStretchFactor(1, 1);

    // Restore user-adjusted splitter sizes across rebuilds (point placement re-runs this
    // function); fall back to the default 2:1 top/strip ratio on first build.
    if (_savedTopSplitterSizes.size() == topSplitter->count()) {
        topSplitter->setSizes(_savedTopSplitterSizes);
    }
    if (_savedStripSplitterSizes.size() == stripSplitter->count()) {
        stripSplitter->setSizes(_savedStripSplitterSizes);
    }
    if (_savedOuterSplitterSizes.size() == outerSplitter->count()) {
        outerSplitter->setSizes(_savedOuterSplitterSizes);
    } else {
        outerSplitter->setSizes({2, 1});
    }

    updatePauseIndicator();
    updateOptimizationStatusIndicator();
    updateUmbilicusNotice();
    rebuildGeneratedOverlays();
    if (_showAsMeshAction) {
        _showAsMeshAction->setEnabled(true);
    }
    if (_fullOptimizationAction) {
        _fullOptimizationAction->setEnabled(true);
    }
    captureInitialGeneratedViewState();
    if (!replacingGeneratedViews && views.initialFitWholeLine && !_stripViewers.empty()) {
        // The dialog is embedded/shown by the controller after this method
        // returns. Fit with the real viewport sizes once that layout is ready,
        // not the old fiber's saved zoom or its endpoint control-point focus.
        const QPointer<CChunkedVolumeViewer> firstStrip = _stripViewers.front();
        QTimer::singleShot(0, this, [this, firstStrip]() {
            if (_closing || !firstStrip || _stripViewers.empty() ||
                _stripViewers.front() != firstStrip) {
                return; // The session or generated surfaces were replaced.
            }
            float scale = std::numeric_limits<float>::infinity();
            for (const auto& viewer : _stripViewers) {
                if (viewer) {
                    viewer->resetViewForCurrentContent();
                    scale = std::min(scale, viewer->cameraState().scale);
                }
            }
            // Linked strips share one zoom; use the smaller fit so both fit
            // even when the user gave their panes different heights.
            auto camera = firstStrip->cameraState();
            camera.scale = scale;
            firstStrip->applyCameraState(camera);
            syncLinkedStripCamera(firstStrip);
            rebuildGeneratedOverlays();
            captureInitialGeneratedViewState();
        });
    }
    if (_resetViewsAction) {
        _resetViewsAction->setEnabled(true);
    }
    return true;
}

LineAnnotationDialog::GeneratedControlPointContextResult
LineAnnotationDialog::showGeneratedControlPointContextMenu(
    const std::string& surfaceName,
    CChunkedVolumeViewer* viewer,
    const QPointF& scenePoint,
    const QPoint& globalPos,
    const vc3d::line_annotation::GeneratedLinkCandidateMenuState& linkCandidateState,
    const vc3d::line_annotation::GeneratedLinkCandidateMenuState& mergeCandidateState,
    const vc3d::line_annotation::GeneratedLinkCandidateMenuState& newLinkedToCandidateState,
    std::function<QString(uint64_t)> fiberDisplayNameForId,
    uint64_t currentFiberId)
{
    if (!viewer || !_hasGeneratedViews || _generatedViews.controlPoints.empty() ||
        _generatedViews.linePoints.empty()) {
        return GeneratedControlPointContextResult::None;
    }

    double linePosition = std::numeric_limits<double>::quiet_NaN();
    if (viewer == _currentCutViewer || viewer == _sideCutViewer) {
        linePosition = _currentLinePosition;
    } else {
        for (size_t i = 0; i < _stripViewers.size(); ++i) {
            if (viewer == _stripViewers[i]) {
                // While this strip still shows the held frame (its
                // re-optimized frame is not displayed yet), the click would be
                // resolved against geometry that is not on screen: no menu
                // until the swap lands.
                if (i < _stripOverlaySwapPending.size() && _stripOverlaySwapPending[i]) {
                    return GeneratedControlPointContextResult::None;
                }
                linePosition = linePositionFromStripScene(viewer, scenePoint);
                break;
            }
        }
    }

    if (!vc3d::line_annotation::validGeneratedLinePosition(linePosition,
                                                           _generatedViews.linePoints.size())) {
        return GeneratedControlPointContextResult::None;
    }

    size_t stripIndex = _stripViewers.size();
    for (size_t i = 0; i < _stripViewers.size(); ++i) {
        if (_stripViewers[i] == viewer) {
            stripIndex = i;
            break;
        }
    }
    const bool stripViewer = stripIndex < _stripViewers.size();
    // The menu preview takes the highlight over; an overlay rebuild landing
    // while the menu is open (async intersections) must not redraw the hover
    // under it or move it to another target.
    _stripContextMenuOpen = true;
    // Reset on every exit, a throwing handler included; the dialog may be
    // gone by then (nested event loop), hence the QPointer.
    const QPointer<LineAnnotationDialog> self(this);
    const auto resetMenuOpen = qScopeGuard([self]() {
        if (self) {
            self->_stripContextMenuOpen = false;
        }
    });
    if (stripViewer) {
        clearStripContextHover(stripIndex);
    }

    vc3d::line_annotation::GeneratedControlPointContextMenuOptions options;
    options.parent = this;
    options.clearControlCorrections = [this](size_t index) {
        emit clearControlCorrectionsRequested(index);
    };
    options.surfaceName = surfaceName;
    options.viewer = viewer;
    options.scenePoint = scenePoint;
    options.globalPos = globalPos;
    options.controlPoints = _generatedViews.controlPoints;
    // On the cut viewers only plane-filtered X markers are drawn; restrict the
    // hit-test candidates the same way so the menu never targets an invisible
    // off-plane marker that happens to project near the click.
    PlaneSurface* cutPlane = nullptr;
    if (viewer == _currentCutViewer) {
        cutPlane = _generatedViews.currentCutSurface.get();
    } else if (viewer == _sideCutViewer) {
        cutPlane = _generatedViews.sideCutSurface.get();
    }
    if (!cutPlane) {
        options.fiberIntersections = _generatedViews.fiberIntersections;
    } else if (const std::optional<float> intersectionThreshold =
                   vc3d::line_annotation::generatedCrossSliceControlPointDistanceThreshold(
                       viewer)) {
        for (const auto& intersection : _generatedViews.fiberIntersections) {
            if (!finitePoint(intersection.point)) {
                continue;
            }
            const float distance = cutPlane->pointDist(intersection.point);
            if (std::isfinite(distance) && std::abs(distance) <= *intersectionThreshold) {
                options.fiberIntersections.push_back(intersection);
            }
        }
    }
    options.linePointCount = _generatedViews.linePoints.size();
    options.linePosition = linePosition;
    options.stripViewer = stripViewer;
    options.pinnedControlLinePosition = _overviewContextControlLinePosition;
    options.stripPositionMap = _generatedViews.stripPositionMap;
    options.linkWithCandidateEnabled = linkCandidateState.enabled;
    options.linkWithCandidateLabel = linkCandidateState.label;
    options.mergeWithCandidateEnabled = mergeCandidateState.enabled;
    options.mergeWithCandidateLabel = mergeCandidateState.label;
    options.newLinkedToCandidateLabel = newLinkedToCandidateState.label;
    if (_approvalMode) {
        // The stretch of the fiber map's approval list nearest the click.
        options.windowActions.emplace_back(tr("Open this stretch"), [this, linePosition]() {
            emit approvalSelectionBoundRequested(3, linePosition);
        });
    }
    options.fiberDisplayNameForId = std::move(fiberDisplayNameForId);
    options.branchLinkDirection = branchLinkDirectionForViewer(viewer, linePosition);
    options.deleteControlPoint = [this, surfaceName](double selectedLinePosition,
                                                     cv::Vec3f selectedPoint) {
        emit generatedControlPointDeleteRequested(surfaceName,
                                                  selectedLinePosition,
                                                  selectedPoint);
    };
    options.newLineAnnotationLinkedToCandidate = [this, surfaceName](cv::Vec3f volumePoint,
                                                                     cv::Vec3f linkDirection) {
        emit generatedNewLineAnnotationLinkedToCandidateRequested(surfaceName,
                                                                  volumePoint,
                                                                  linkDirection);
    };
    options.openBranch = [this](uint64_t branchFiberId, int branchControlPointIndex) {
        emit generatedControlPointBranchOpenRequested(branchFiberId, branchControlPointIndex);
    };
    options.designateLinkCandidate = [this, surfaceName](size_t controlPointIndex,
                                                         cv::Vec3f volumePoint) {
        emit generatedControlPointLinkCandidateRequested(surfaceName,
                                                         controlPointIndex,
                                                         volumePoint);
    };
    options.designateAdjacentLinkCandidate = [this, surfaceName](size_t controlPointIndex,
                                                                 cv::Vec3f volumePoint) {
        emit generatedControlPointAdjacentLinkCandidateRequested(surfaceName,
                                                                 controlPointIndex,
                                                                 volumePoint);
    };
    options.linkWithCandidate = [this, surfaceName](size_t controlPointIndex,
                                                    cv::Vec3f volumePoint) {
        emit generatedControlPointLinkWithCandidateRequested(surfaceName,
                                                             controlPointIndex,
                                                             volumePoint);
    };
    options.mergeWithCandidate = [this, surfaceName](size_t controlPointIndex,
                                                     cv::Vec3f volumePoint) {
        emit generatedControlPointMergeWithCandidateRequested(surfaceName,
                                                              controlPointIndex,
                                                              volumePoint);
    };
    options.splitSpan = [this, surfaceName](size_t first, size_t second, bool linkHalves) {
        emit generatedSpanSplitRequested(surfaceName, first, second, linkHalves);
    };
    options.setSpanGap = [this, surfaceName](size_t first, size_t second, bool enabled) {
        emit generatedSpanGapChangeRequested(surfaceName, first, second, enabled);
    };
    options.setSpanDamaged = [this, surfaceName](size_t first, size_t second, bool enabled) {
        emit generatedSpanDamagedChangeRequested(surfaceName, first, second, enabled);
    };
    options.openNearbyAnnotation = [this](uint64_t fiberId, cv::Vec3f volumePoint) {
        emit generatedNearbyAnnotationOpenRequested(fiberId, volumePoint);
    };
    options.currentFiberId = currentFiberId;
    options.nearestVisibleLinePosition = [this, viewer](const QPointF& point) {
        return nearestVisibleLinePosition(viewer, point);
    };
    options.linkNearbyFiber = [this, surfaceName](uint64_t fiberId, cv::Vec3f intersectionPoint,
                                                  double anchorLinePosition,
                                                  uint64_t anchorLineRevision) {
        emit generatedNearbyFiberLinkRequested(surfaceName, fiberId, intersectionPoint,
                                               anchorLinePosition, anchorLineRevision);
    };
    options.unlinkBranch = [this, surfaceName](size_t controlPointIndex,
                                               uint64_t branchFiberId,
                                               int branchControlPointIndex) {
        emit generatedControlPointUnlinkRequested(surfaceName,
                                                  controlPointIndex,
                                                  branchFiberId,
                                                  branchControlPointIndex);
    };
    options.setBranchLinkPending = [this, surfaceName](size_t controlPointIndex,
                                                       uint64_t branchFiberId,
                                                       int branchControlPointIndex,
                                                       bool pending) {
        emit generatedControlPointLinkPendingChangeRequested(surfaceName,
                                                             controlPointIndex,
                                                             branchFiberId,
                                                             branchControlPointIndex,
                                                             pending);
    };
    options.setSegmentInterpolationGoal =
        [this, surfaceName](size_t firstControlPointIndex,
                            size_t secondControlPointIndex,
                            std::string goal) {
        emit generatedSegmentInterpolationGoalRequested(surfaceName,
                                                        firstControlPointIndex,
                                                        secondControlPointIndex,
                                                        goal);
    };
    options.setKollesisTermination = [this, surfaceName](size_t controlPointIndex,
                                                         bool enabled) {
        emit generatedControlPointKollesisTerminationChangeRequested(surfaceName,
                                                                     controlPointIndex,
                                                                     enabled);
    };
    options.setBreak = [this, surfaceName](size_t controlPointIndex, bool enabled) {
        emit generatedControlPointBreakChangeRequested(surfaceName, controlPointIndex, enabled);
    };
    const auto result = vc3d::line_annotation::showGeneratedControlPointContextMenu(options);
    if (!self) {
        return result;
    }
    _stripContextMenuOpen = false;
    if (stripViewer) {
        refreshStripContextHover(stripIndex);
    }
    return result;
}

void LineAnnotationDialog::updateStripContextHover(size_t stripIndex, const QPointF& scenePoint, bool redraw)
{
    if (_closing || stripIndex >= _stripViewers.size()) {
        return;
    }
    auto* viewer = _stripViewers[stripIndex].data();
    if (!viewer) {
        return;
    }
    // While the strip still shows a held frame the markers on screen are not
    // where the current geometry puts them: no highlight until the swap lands
    // (the menu refuses the click for the same reason).
    const bool swapPending =
        stripIndex < _stripOverlaySwapPending.size() && _stripOverlaySwapPending[stripIndex];
    if (!kGeneratedLineAnnotationOverlaysEnabled || !_hasGeneratedViews || swapPending ||
        _crossSectionDrag || _stripContextMenuOpen) {
        vc3d::line_annotation::clearGeneratedStripContextHover(viewer, viewer->surfName());
        return;
    }
    const auto target = vc3d::line_annotation::resolveGeneratedStripContextTarget(
        viewer, stripContextIndex(), scenePoint);
    const vc3d::line_annotation::GeneratedOverlayCameraBaseline camera{
        viewer->surfaceCoordsToScene(0.0f, 0.0f),
        static_cast<double>(viewer->cameraState().scale)};
    if (!redraw && stripIndex < _stripHoverDrawn.size()) {
        auto& drawn = _stripHoverDrawn[stripIndex];
        if (drawn.target == target) {
            if (!target) {
                return;
            }
            // Same target: under the same camera nothing to do; under a
            // panned camera shift the glow like the static markers, no
            // projection. A zoom (no delta) falls through to a redraw.
            const auto delta = vc3d::line_annotation::generatedOverlayPanTranslation(
                drawn.camera, camera.referenceScene, camera.scale);
            if (delta) {
                if (*delta == QPointF()) {
                    return;
                }
                if (viewer->translateOverlayGroup(
                        vc3d::line_annotation::generatedStripContextHoverKey(viewer->surfName()),
                        *delta)) {
                    drawn.camera = camera;
                    return;
                }
            }
        }
    }
    vc3d::line_annotation::drawGeneratedStripContextHover(viewer,
                                                          viewer->surfName(),
                                                          _generatedViews.controlPoints,
                                                          stripContextIndex(),
                                                          _generatedViews.stripPositionMap,
                                                          target);
    if (stripIndex < _stripHoverDrawn.size()) {
        _stripHoverDrawn[stripIndex] = StripHoverDrawn{target, camera};
    }
}

const vc3d::line_annotation::GeneratedStripContextIndex& LineAnnotationDialog::stripContextIndex()
{
    if (!_stripContextIndex) {
        _stripContextIndex = vc3d::line_annotation::buildGeneratedStripContextIndex(
            _generatedViews.controlPoints,
            _generatedViews.linePoints.size(),
            _generatedViews.stripPositionMap);
    }
    return *_stripContextIndex;
}

void LineAnnotationDialog::invalidateStripContextIndex()
{
    _stripContextIndex.reset();
    _overviewLayoutDirty = true;
    // New geometry or controls whose solve state the controller has not
    // reported yet (see setLineSolveActivity).
    _overviewGeometryUnconfirmed = true;
    // A glow drawn from the old index may sit on a control that moved or is
    // gone; the next refresh (the static rebuild that follows every such
    // change) redraws it from the new one.
    for (size_t i = 0; i < _stripViewers.size(); ++i) {
        clearStripContextHover(i);
    }
}

bool LineAnnotationDialog::stripStaticPlacementCurrent(size_t stripIndex) const
{
    if (stripIndex >= _stripViewers.size() ||
        stripIndex >= _staticStripOverlayPlacements.size()) {
        return false;
    }
    auto* viewer = _stripViewers[stripIndex].data();
    if (!viewer) {
        return false;
    }
    const auto& placement = _staticStripOverlayPlacements[stripIndex];
    if (placement.groupKey.empty()) {
        return false;
    }
    const auto delta = vc3d::line_annotation::generatedOverlayPanTranslation(
        placement.camera,
        viewer->surfaceCoordsToScene(0.0f, 0.0f),
        static_cast<double>(viewer->cameraState().scale));
    return delta && *delta == QPointF();
}

void LineAnnotationDialog::refreshStripContextHover(size_t stripIndex, bool redraw)
{
    if (_closing || stripIndex >= _stripViewers.size()) {
        return;
    }
    auto* viewer = _stripViewers[stripIndex].data();
    auto* view = viewer ? viewer->graphicsView() : nullptr;
    auto* viewport = view ? view->viewport() : nullptr;
    if (!viewport) {
        return;
    }
    // Only the strip's own move and leave events say where the pointer is; a
    // position remembered from them survives zooms and pans (the pointer did
    // not move) and is gone once the pointer left.
    const std::optional<QPoint> local =
        stripIndex < _stripHoverLocalPos.size() ? _stripHoverLocalPos[stripIndex] : std::nullopt;
    if (!local || !viewport->rect().contains(*local)) {
        clearStripContextHover(stripIndex);
        return;
    }
    updateStripContextHover(stripIndex, view->mapToScene(*local), redraw);
}

void LineAnnotationDialog::clearStripContextHover(size_t stripIndex)
{
    if (stripIndex >= _stripViewers.size()) {
        return;
    }
    if (stripIndex < _stripHoverDrawn.size()) {
        _stripHoverDrawn[stripIndex] = StripHoverDrawn{};
    }
    if (auto* viewer = _stripViewers[stripIndex].data()) {
        vc3d::line_annotation::clearGeneratedStripContextHover(viewer, viewer->surfName());
    }
}

std::string LineAnnotationDialog::applyOverlayForViewer(const std::string& surfaceName,
                                                        CChunkedVolumeViewer* viewer,
                                                        const GeneratedOverlay& overlay)
{
    if (!kGeneratedLineAnnotationOverlaysEnabled) {
        return {};
    }
    return vc3d::line_annotation::applyGeneratedOverlay(viewer, surfaceName, overlay);
}

vc3d::line_annotation::GeneratedOverlay LineAnnotationDialog::sideCutOverlayFor(
    const GeneratedViews& views,
    const vc3d::line_annotation::GeneratedControlPointLinePositionIndex& controlIndex,
    double linePosition) const
{
    GeneratedOverlay overlay = zSliceOverlay(views,
                                             controlIndex,
                                             linePosition,
                                             true,
                                             _sideCutViewer,
                                             views.sideCutSurface.get());
    overlay.linePoints = views.linePoints;
    // Only the stretch within half a wrap of the current position. The
    // side cut's plane contains the sheet normal, so for a fiber annotated
    // across several wraps EVERY wrap of this stretch lies (nearly) in the
    // plane, and projecting the whole line drew them all on top of each
    // other. Out-of-window points are blanked rather than erased so the
    // point indices the tail detection keys on stay meaningful, and the
    // tail range is taken from the plane-near controls BEFORE the window
    // trims them, so interior spans do not turn into tails.
    const auto window = vc3d::line_annotation::generatedLineIndexRangeWithinWinding(
        views.lineWindingAngles,
        views.linePoints.size(),
        linePosition,
        vc3d::line_annotation::kGeneratedSideCutHalfWrapAngle);
    const size_t pointCount = overlay.linePoints.size();
    if (pointCount > 0 && (window.first > 0 || window.second + 1 < pointCount)) {
        constexpr float kNanF = std::numeric_limits<float>::quiet_NaN();
        const cv::Vec3f blank{kNanF, kNanF, kNanF};
        for (size_t i = 0; i < window.first; ++i) {
            overlay.linePoints[i] = blank;
        }
        for (size_t i = window.second + 1; i < pointCount; ++i) {
            overlay.linePoints[i] = blank;
        }
        overlay.lineTailControlRange =
            vc3d::line_annotation::generatedControlLinePositionRange(overlay.controlPoints);
        const double lowPosition = static_cast<double>(window.first) - 0.5;
        const double highPosition = static_cast<double>(window.second) + 0.5;
        std::erase_if(overlay.controlPoints, [&](const auto& control) {
            return std::isfinite(control.linePosition) &&
                   (control.linePosition < lowPosition ||
                    control.linePosition > highPosition);
        });
    }
    overlay.constraintCrossings = constraintCrossingsNear(_sideCutViewer, views.sideCutSurface.get());
    return overlay;
}

std::vector<LineAnnotationDialog::GeneratedOverlay::ConstraintCrossingMarker> LineAnnotationDialog::constraintCrossingsNear(
    CChunkedVolumeViewer* viewer, PlaneSurface* plane) const
{
    std::vector<GeneratedOverlay::ConstraintCrossingMarker> out;
    if (!_approvalMode || !plane || !viewer || _approvalDisplay.crossings.empty()) return out;
    const auto threshold = vc3d::line_annotation::generatedCrossSliceControlPointDistanceThreshold(viewer);
    if (!threshold) return out;
    for (const auto& crossing : _approvalDisplay.crossings) {
        if (!finitePoint(crossing.otherPoint)) continue;
        const float distance = plane->pointDist(crossing.otherPoint);
        if (std::isfinite(distance) && std::abs(distance) <= *threshold)
            out.push_back({crossing.otherPoint, crossing.cycle});
    }
    return out;
}

std::optional<std::pair<double, uint64_t>> LineAnnotationDialog::nearestVisibleLinePosition(
    CChunkedVolumeViewer* viewer, const QPointF& scenePoint) const
{
    if (!viewer || !_hasGeneratedViews || _generatedViews.linePoints.empty() ||
        !std::isfinite(scenePoint.x()) || !std::isfinite(scenePoint.y())) {
        return std::nullopt;
    }
    const uint64_t revision = _generatedViews.lineRevision;
    const double maxPosition = static_cast<double>(_generatedViews.linePoints.size() - 1);
    if (viewer == _currentCutViewer) {
        // The current cut draws no polyline of the open fiber, only the
        // marker where the line pierces the cut plane: that is its one
        // visible pass. A held frame shows a position the session has moved
        // away from.
        if (_currentCutOverlaySwapPending) {
            return std::nullopt;
        }
        return std::make_pair(std::clamp(_currentLinePosition, 0.0, maxPosition), revision);
    }
    if (viewer == _sideCutViewer) {
        if (_sideCutOverlaySwapPending || !_generatedViews.sideCutSurface) {
            return std::nullopt;
        }
        const GeneratedOverlay overlay =
            sideCutOverlayFor(_generatedViews, _generatedControlIndex, _currentLinePosition);
        std::vector<QPointF> scenePoints(overlay.linePoints.size(),
                                         QPointF(std::numeric_limits<double>::quiet_NaN(),
                                                 std::numeric_limits<double>::quiet_NaN()));
        for (size_t i = 0; i < overlay.linePoints.size(); ++i) {
            if (finitePoint(overlay.linePoints[i])) {
                scenePoints[i] = viewer->volumeToScene(overlay.linePoints[i]);
            }
        }
        const auto position = vc3d::line_annotation::nearestDrawnLinePosition(
            overlay.linePoints, scenePoints,
            vc3d::line_annotation::effectiveLineTailControlRange(overlay), scenePoint);
        if (!position) {
            return std::nullopt;
        }
        return std::make_pair(*position, revision);
    }
    // A strip: the open fiber's line is its centre row, so the nearest point
    // is the scene point's column.
    const double position = linePositionFromStripScene(viewer, scenePoint);
    if (!std::isfinite(position) || position < 0.0 || position > maxPosition) {
        return std::nullopt;
    }
    return std::make_pair(position, revision);
}

double LineAnnotationDialog::linePositionFromStripScene(CChunkedVolumeViewer* viewer,
                                                        const QPointF& scenePoint) const
{
    if (!viewer || !_hasGeneratedViews) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return vc3d::line_annotation::generatedLinePositionFromStripScene(
        viewer, scenePoint, &_generatedViews.stripPositionMap);
}

void LineAnnotationDialog::requestCurrentLinePosition(double position)
{
    if (_crossSectionDrag) return;
    // Hot path: called once per mouse-move event while following a strip viewer. Defer the
    // actual (potentially O(N)) plane + overlay rebuild to a single render-tick-cadence flush so
    // a fast cursor doesn't back up the event loop with one full update per move.
    _pendingLinePosition = position;
    _lineUpdatePending = true;
    if (!_lineUpdateTimer) {
        _lineUpdateTimer = new QTimer(this);
        _lineUpdateTimer->setSingleShot(true);
        _lineUpdateTimer->setInterval(16);  // ~one global render tick
        connect(_lineUpdateTimer, &QTimer::timeout, this, [this]() {
            if (_lineUpdatePending) {
                setCurrentLinePosition(_pendingLinePosition, false);
            }
        });
    }
    if (!_lineUpdateTimer->isActive()) {
        _lineUpdateTimer->start();
    }
}

void LineAnnotationDialog::setCurrentLinePosition(double position,
                                                  bool updateCurrentCutOverlay,
                                                  bool forceApply)
{
    // An immediate apply supersedes any coalesced mouse-follow update still pending in the timer,
    // so a discrete jump/click/scroll isn't clobbered by a stale flush a few ms later.
    _lineUpdatePending = false;
    if (_lineUpdateTimer) {
        _lineUpdateTimer->stop();
    }
    if (!_hasGeneratedViews || _generatedViews.linePoints.empty()) {
        return;
    }
    position = std::clamp(position, 0.0, static_cast<double>(_generatedViews.linePoints.size() - 1));
    // A straight-ahead (Ctrl+Shift+wheel) displacement counts as a change even
    // at an unchanged position: every along-line navigation snaps the cut plane
    // back onto the model line.
    const bool currentChanged =
        forceApply || std::abs(position - _currentLinePosition) >= 1.0e-3 ||
        _currentCutStraightAheadActive;
    if (!currentChanged) {
        return;
    }
    cancelCrossSectionDrag(tr("the current line position changed from %1 to %2 while it was pending (the cut follows "
                              "the mouse over the strips, an arrow pan, or a navigation)").arg(_currentLinePosition).arg(position));
    if (currentChanged && _generatedViews.currentCutSurface) {
        _currentCutNormalOffsetVx = 0.0;
        _currentCutStraightAheadActive = false;
        if (_currentCutViewer) {
            _currentCutViewer->setProperty("vc_custom_normal_offset_vx", 0.0);
        }
        _currentLinePosition = position;
        (void)updatePlaneSurface(_generatedViews.currentCutSurface.get(), _currentLinePosition);
        if (_currentCutViewer) {
            _currentCutViewer->markSurfaceGeometryChanged();
        }
    } else {
        _currentLinePosition = position;
    }
    if (_currentCutViewer) {
        // Non-force: let the global render tick coalesce a burst of cursor moves into one
        // render per tick instead of force-submitting synchronously on every mouse event.
        _currentCutViewer->renderVisible("line annotation current cut");
    }
    if (_generatedViews.sideCutSurface) {
        (void)updateSidePlaneSurface(_generatedViews.sideCutSurface.get(), _currentLinePosition);
        (void)applyCutPlaneNormalOffset(_generatedViews.sideCutSurface.get(),
                                        _sideCutNormalOffsetVx);
    }
    if (_sideCutViewer) {
        // Moving the cursor along the strips moves along the line, so keep the current position
        // centered/visible in the side view. centerOnVolumePoint(false) pans and schedules the
        // (coalesced) render, so no separate renderVisible call is needed here.
        const cv::Vec3f sidePoint = interpolatedLinePoint(_currentLinePosition);
        if (finitePoint(sidePoint)) {
            _sideCutViewer->centerOnVolumePoint(sidePoint);
        } else {
            _sideCutViewer->renderVisible("line annotation side cut");
        }
    }
    rebuildGeneratedDynamicOverlays(updateCurrentCutOverlay, false);
}

double LineAnnotationDialog::shiftScrollVoxelsPerNotch() const
{
    // The Viewer Controls' Z-scroll sensitivity, unrounded: the same base
    // voxels per wheel notch in every pane of this tab.
    return vc3d::line_annotation::shiftScrollStepVoxels(
        _viewerManager ? _viewerManager->zScrollSensitivity() : 1.0);
}

bool LineAnnotationDialog::shiftCurrentLinePositionByScrollSteps(int steps)
{
    if (!_hasGeneratedViews || _generatedViews.linePoints.empty()) {
        return true;
    }
    // The scroll supersedes a running keyboard pan: stepping past its stop
    // target would otherwise make the next tick snap the position backward.
    cancelArrowPan();
    // Arclength units: one notch is the Z-scroll sensitivity in base voxels
    // wherever the dense line's vertex spacing happens to be (see
    // LineAnnotationShiftScroll.hpp).
    const double position = vc3d::line_annotation::shiftedLinePositionByArclength(
        _currentLinePosition,
        steps,
        shiftScrollVoxelsPerNotch(),
        currentLineArclengths());
    // setCurrentLinePosition re-poses the plane on the line (and sees a pending
    // straight-ahead displacement as a change), so no offset reset is needed here.
    // Forced: a fractional notch on widely spaced line points is less than the
    // setter's no-op threshold in index units, and must still accumulate.
    setCurrentLinePosition(position, false, /*forceApply=*/position != _currentLinePosition);
    return true;
}

bool LineAnnotationDialog::shiftCurrentCutStraightAheadByScrollSteps(int steps)
{
    PlaneSurface* plane = _generatedViews.currentCutSurface.get();
    if (!_hasGeneratedViews || _generatedViews.linePoints.empty() || !plane || steps == 0) {
        return true;
    }
    // Like the along-line scroll, the notch supersedes a running keyboard pan
    // and any coalesced hover-follow flush still in the timer, whether or not
    // it ends up moving anything: either would otherwise re-pose the plane a
    // few ms later.
    cancelArrowPan();
    _lineUpdatePending = false;
    if (_lineUpdateTimer) {
        _lineUpdateTimer->stop();
    }
    // The geometry is computed and validated before any of it is applied, so a
    // degenerate plane cannot leave the marker advanced with the plane in place.
    const auto& arclengths = currentLineArclengths();
    const double newPosition = vc3d::line_annotation::shiftedLinePositionByArclength(
        _currentLinePosition,
        steps,
        shiftScrollVoxelsPerNotch(),
        arclengths);
    const double distanceVx = vc3d::line_annotation::straightAheadDistanceForShiftScroll(
        _currentLinePosition, newPosition, arclengths);
    if (std::abs(newPosition - _currentLinePosition) < 1.0e-9 ||
        !std::isfinite(distanceVx) || std::abs(distanceVx) <= 1.0e-6) {
        // Marker clamped at a line end (or no usable arclength map): stop with
        // it, as plain Shift+wheel does.
        return true;
    }
    const cv::Vec3f normal = plane->normal({0.0f, 0.0f, 0.0f});
    // Undo the display sign to get the true "ahead" direction (see
    // interpolatedLineTangent) and slide the plane along its normal into that
    // half-space; the sign is fixed for the whole gesture (straightAheadDirection).
    const cv::Vec3f ahead = interpolatedLineTangent(_currentLinePosition) * _displayTangentSign;
    if (!finitePoint(normal) || cv::norm(normal) <= 1.0e-6f || !finitePoint(ahead)) {
        return true;
    }
    const double direction = vc3d::line_annotation::straightAheadDirection(
        normal, ahead, _currentCutStraightAheadActive, _currentCutStraightAheadDirection);
    const cv::Vec3f shiftedOrigin = vc3d::line_annotation::planeOriginShiftedAlongNormal(
        plane->origin(), normal, direction * distanceVx);
    if (!finitePoint(shiftedOrigin)) {
        return true;
    }

    // Commit.
    _currentLinePosition = newPosition;
    // Pure translation: normal and in-plane basis are kept (decision: fixed
    // orientation during the gesture). Deliberately no updatePlaneSurface /
    // updateSidePlaneSurface and no side or strip recentering: only the marker
    // follows the model line; the side cut catches up on the next snap-back.
    plane->setFromNormalAndUp(shiftedOrigin, normal, plane->basisY());
    _currentCutStraightAheadActive = true;
    _currentCutStraightAheadDirection = direction;
    if (_currentCutViewer) {
        _currentCutViewer->markSurfaceGeometryChanged();
        _currentCutViewer->renderVisible("line annotation current cut straight ahead");
    }
    rebuildGeneratedDynamicOverlays();
    return true;
}

void LineAnnotationDialog::startArrowPan(int direction)
{
    if (!_hasGeneratedViews || _generatedViews.linePoints.empty() || direction == 0) {
        return;
    }
    // Any new press invalidates the previous gesture's landing, even when this
    // press finds no target below: otherwise a stale landing flag paired with
    // a physical flag whose release a popup swallowed could hand the pan to a
    // key that is no longer held.
    _arrowPanEndedByLanding = false;
    if (_arrowPanDirection == direction) {
        // Same direction while already panning: nothing to recompute, just make
        // sure a coasting tap turns back into a hold.
        if (!_arrowPanKeyHeld) {
            _arrowPanKeyHeld = true;
            updateArrowPanStopTarget();
        }
        return;
    }

    const auto positions = arrowPanTargetPositions();
    // The gesture's floor: the first control point in the new direction from
    // here. A reversal recomputes it from the position at reversal.
    const auto firstAhead = (direction > 0)
        ? vc3d::line_annotation::nextGeneratedControlPointLinePosition(_currentLinePosition,
                                                                      positions)
        : vc3d::line_annotation::previousGeneratedControlPointLinePosition(_currentLinePosition,
                                                                          positions);
    if (!firstAhead) {
        // Nothing that way: a fresh press does nothing, a reversal just stops.
        if (_arrowPanDirection != 0) {
            cancelArrowPan();
        }
        if (_currentCutStraightAheadActive) {
            // Still an along-line navigation: snap a straight-ahead displaced
            // plane back onto the line even though there is nowhere to go.
            setCurrentLinePosition(_currentLinePosition, true, true);
        }
        return;
    }

    setCurrentCutFollowsStripMouse(false);
    const bool wasIdle = (_arrowPanDirection == 0);
    _arrowPanDirection = direction;
    _arrowPanKeyHeld = true;
    _arrowPanMinimumTarget = *firstAhead;
    if (wasIdle) {
        _arrowPanVelocity = 0.0;
        // Lock the strips onto the current-position line for the whole pan.
        centerStripsOnLinePosition(_currentLinePosition, true);
    }
    updateArrowPanStopTarget();
    if (!_arrowPanStopTarget) {
        return;
    }

    if (!_arrowPanTimer) {
        _arrowPanTimer = new QTimer(this);
        _arrowPanTimer->setInterval(kArrowPanTickMs);
        connect(_arrowPanTimer, &QTimer::timeout, this, &LineAnnotationDialog::tickArrowPan);
    }
    _arrowPanClock.start();
    if (!_arrowPanTimer->isActive()) {
        _arrowPanTimer->start();
    }
}

std::vector<double> LineAnnotationDialog::arrowPanTargetPositions() const
{
    auto positions = vc3d::line_annotation::finiteGeneratedControlPointLinePositions(
        _generatedViews.controlPoints);
    if (positions.empty() || _generatedViews.linePoints.empty()) {
        return positions;
    }
    // Add one target beyond each outer control at the configured base-voxel
    // arclength limit, clamped to the optimized line's extrapolated endpoint.
    const double maxDistanceBaseVoxels = static_cast<double>(
        maxControlPointExtrapolationDistanceVx());
    const double lastPosition =
        static_cast<double>(_generatedViews.linePoints.size() - 1);
    if (const auto left =
            vc3d::fiber_line::controlExtrapolationBoundaryLinePosition(
                _generatedViews.stripPositionMap.originalArclengths,
                positions,
                -1,
                0.0,
                maxDistanceBaseVoxels)) {
        positions.insert(positions.begin(), *left);
    }
    if (const auto right =
            vc3d::fiber_line::controlExtrapolationBoundaryLinePosition(
                _generatedViews.stripPositionMap.originalArclengths,
                positions,
                1,
                lastPosition,
                maxDistanceBaseVoxels)) {
        positions.push_back(*right);
    }
    return positions;
}

void LineAnnotationDialog::releaseArrowPanKey(int direction)
{
    // Ignore the release of the key that a reversal already superseded.
    if (_arrowPanDirection == 0 || _arrowPanDirection != direction || !_arrowPanKeyHeld) {
        return;
    }
    _arrowPanKeyHeld = false;
    updateArrowPanStopTarget();
}

void LineAnnotationDialog::updateArrowPanStopTarget()
{
    if (_arrowPanDirection == 0) {
        _arrowPanStopTarget.reset();
        return;
    }
    const auto positions = arrowPanTargetPositions();
    double minimumTarget = _arrowPanMinimumTarget;
    if (_arrowPanKeyHeld && !positions.empty()) {
        // Held: cruise straight through the intermediate control points by
        // aiming at the far end, so the only braking is into the last target.
        minimumTarget = (_arrowPanDirection > 0) ? positions.back() : positions.front();
    }
    _arrowPanStopTarget = vc3d::line_annotation::generatedArrowPanStopTarget(
        positions,
        _currentLinePosition,
        _arrowPanDirection,
        minimumTarget);
    if (!_arrowPanStopTarget) {
        cancelArrowPan();
        return;
    }
    if (static_cast<double>(_arrowPanDirection) *
            (*_arrowPanStopTarget - _currentLinePosition) < 0.0) {
        // Only a stale fallback (a mid-pan edit shrank the target set behind
        // us) can place the target against the travel; landing there would
        // teleport backward, so stop in place instead.
        cancelArrowPan();
    }
}

void LineAnnotationDialog::rebaseArrowPanTargets()
{
    if (_arrowPanDirection == 0) {
        return;
    }
    const auto positions = arrowPanTargetPositions();
    // The minimum target is the press-time promise; when an edit removed it
    // (or moved the boundary), re-promise from the current position so the
    // selector's fallback can never resurrect a deleted position.
    const bool minimumStillExists = std::any_of(
        positions.begin(), positions.end(), [this](double position) {
            return std::abs(position - _arrowPanMinimumTarget) <= 1.0e-9;
        });
    if (!minimumStillExists) {
        const auto firstAhead = (_arrowPanDirection > 0)
            ? vc3d::line_annotation::nextGeneratedControlPointLinePosition(
                  _currentLinePosition, positions)
            : vc3d::line_annotation::previousGeneratedControlPointLinePosition(
                  _currentLinePosition, positions);
        if (!firstAhead) {
            cancelArrowPan();
            return;
        }
        _arrowPanMinimumTarget = *firstAhead;
    }
    updateArrowPanStopTarget();
}

void LineAnnotationDialog::tickArrowPan()
{
    if (_closing || _arrowPanDirection == 0 || !_hasGeneratedViews ||
        _generatedViews.linePoints.empty()) {
        cancelArrowPan();
        return;
    }
    if (_arrowPanKeyHeld && QApplication::activePopupWidget()) {
        // A popup (hamburger or context menu, combo dropdown) grabs the
        // keyboard, so the key-up will never reach us; treat the grab as the
        // release so the hold cannot strand.
        _arrowKeyLeftDown = false;
        _arrowKeyRightDown = false;
        releaseArrowPanKey(_arrowPanDirection);
        if (_arrowPanDirection == 0) {
            return;
        }
    }
    const double dtSeconds = std::min(kArrowPanMaximumStepSeconds,
                                      static_cast<double>(_arrowPanClock.nsecsElapsed()) * 1.0e-9);
    _arrowPanClock.restart();
    if (dtSeconds <= 0.0) {
        return;
    }
    const double acceleration =
        _arrowPanCruiseSpeed / vc3d::line_annotation::kGeneratedArrowPanRampSeconds;
    // The integrator runs in base-voxel arclength (speed is vx/s); positions
    // and the stop target are converted through the current position map each
    // tick, so an edit that renumbered the line between ticks cannot desync
    // them. Without a usable map the line positions stand in for arclength.
    const auto& arclengths = currentLineArclengths();
    const bool arclengthUnits = !arclengths.empty();
    // The map only changes with the line geometry, whose in-place update
    // cancels the pan, so the unit cannot flip mid-gesture; if it ever did the
    // velocity would be in the wrong unit, so stop rather than lurch.
    if (_arrowPanArclengthUnits.has_value() && *_arrowPanArclengthUnits != arclengthUnits) {
        cancelArrowPan();
        return;
    }
    _arrowPanArclengthUnits = arclengthUnits;
    const double maxPosition = static_cast<double>(_generatedViews.linePoints.size() - 1);
    const double maxCoordinate = arclengthUnits ? arclengths.back() : maxPosition;
    const auto toCoordinate = [&](double linePosition) {
        return arclengthUnits
            ? vc3d::fiber_line::arclengthAtLinePosition(arclengths, linePosition)
            : linePosition;
    };
    const auto toLinePosition = [&](double coordinate) {
        return arclengthUnits
            ? vc3d::fiber_line::linePositionAtArclength(arclengths, coordinate)
            : coordinate;
    };
    std::optional<double> stopTargetCoordinate;
    if (_arrowPanStopTarget) {
        stopTargetCoordinate = toCoordinate(*_arrowPanStopTarget);
    }
    const auto step = vc3d::line_annotation::generatedArrowPanStep(
        toCoordinate(_currentLinePosition),
        _arrowPanVelocity,
        _arrowPanDirection,
        _arrowPanCruiseSpeed,
        acceleration,
        dtSeconds,
        stopTargetCoordinate);
    _arrowPanVelocity = step.velocity;
    const double coordinate = std::clamp(step.position, 0.0, maxCoordinate);
    const bool hitLineEnd = (coordinate != step.position);
    if (step.landed) {
        // Land on the target's own line position: the round trip through
        // arclength would otherwise leave a rounding residue on the control.
        finishArrowPan(_arrowPanStopTarget
                           ? std::clamp(*_arrowPanStopTarget, 0.0, maxPosition)
                           : std::clamp(toLinePosition(coordinate), 0.0, maxPosition));
        return;
    }
    const double position = std::clamp(toLinePosition(coordinate), 0.0, maxPosition);
    if (hitLineEnd) {
        // Only stop at the line end while the travel still points out of it. A
        // reversal pressed near the end is still shedding outward velocity, so
        // pin the position to the edge and keep integrating until the velocity
        // crosses zero and carries it back inside.
        const bool reversingBackInside =
            (step.position > maxCoordinate && _arrowPanDirection < 0) ||
            (step.position < 0.0 && _arrowPanDirection > 0);
        if (!reversingBackInside) {
            finishArrowPan(position);
            return;
        }
    }
    // Camera first, overlays second: the strip overlays bake the camera into
    // their scene coordinates (surfaceCoordsToScene subtracts surfacePtrX), so
    // recentering after the rebuild would draw the current-position line one
    // tick off-center and let the coalesced overlaysUpdated refresh redraw it
    // centered right after - a ~60 Hz flicker that reads as two green lines.
    centerStripsOnLinePosition(position, false);
    setCurrentLinePosition(position, false);
    // The static strip overlays (control-point dots) bake the camera in too.
    // Left to the coalesced post-render refresh they trail the camera by up to
    // one tick and then snap - a jiggle that grows with the pan speed. Their
    // scene placement is affine in the camera pointer at a fixed zoom, so the
    // tick shifts the existing items by the camera delta (no item churn) and
    // rebuilds only when the zoom changed; the landing does the full rebuild.
    updateStaticStripOverlaysForPan();
}

void LineAnnotationDialog::finishArrowPan(double position)
{
    cancelArrowPan();
    centerStripsOnLinePosition(position, false);
    // Force the apply: the final residual is often below the setter's 1e-3
    // no-op threshold, and the cut planes must land on the exact target too.
    setCurrentLinePosition(position, false, /*forceApply=*/true);
    // One full-quality pass at the landing: statics, dynamics (with the
    // current-cut overlay and span labels), and the side-strip intersection
    // refresh the pan ticks deferred.
    rebuildGeneratedOverlays(true);
    // The camera apply above queued the coalesced refresh callback; this pass
    // just did that work, so record the covered generation and let the
    // callback skip its (otherwise redundant) full rebuild. Any update after
    // this line bumps the generation and the callback runs normally.
    _generatedOverlayRefreshCoveredGeneration = _generatedOverlayRefreshGeneration;
    _arrowPanEndedByLanding = true;
}

void LineAnnotationDialog::cancelArrowPan()
{
    if (_arrowPanTimer) {
        _arrowPanTimer->stop();
    }
    _arrowPanDirection = 0;
    _arrowPanKeyHeld = false;
    _arrowPanVelocity = 0.0;
    _arrowPanStopTarget.reset();
    _arrowPanMinimumTarget = std::numeric_limits<double>::quiet_NaN();
    _arrowPanArclengthUnits.reset();
    _staticStripOverlayPanFallbackWarned = false;
    _arrowPanEndedByLanding = false;
}

void LineAnnotationDialog::adjustArrowPanCruiseSpeed(double factor)
{
    if (!std::isfinite(factor) || factor <= 0.0) {
        return;
    }
    const double updated = std::clamp(_arrowPanCruiseSpeed * factor,
                                      vc3d::line_annotation::kGeneratedArrowPanMinimumSpeed,
                                      vc3d::line_annotation::kGeneratedArrowPanMaximumSpeed);
    if (updated != _arrowPanCruiseSpeed) {
        _arrowPanCruiseSpeed = updated;
        QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
        settings.setValue(vc3d::settings::line_annotation::ARROW_PAN_SPEED_VX, updated);
    }
    // Flash the badge even when the value clamped, so the key press is answered.
    updateArrowPanSpeedIndicator();
    if (_arrowPanSpeedLabel) {
        _arrowPanSpeedLabel->show();
        _arrowPanSpeedLabel->raise();
    }
    if (!_arrowPanSpeedLabelTimer) {
        _arrowPanSpeedLabelTimer = new QTimer(this);
        _arrowPanSpeedLabelTimer->setSingleShot(true);
        connect(_arrowPanSpeedLabelTimer, &QTimer::timeout, this, [this]() {
            if (_arrowPanSpeedLabel) {
                _arrowPanSpeedLabel->hide();
            }
        });
    }
    _arrowPanSpeedLabelTimer->start(kArrowPanSpeedIndicatorHideMs);
}

void LineAnnotationDialog::updateArrowPanSpeedIndicator()
{
    CChunkedVolumeViewer* topStrip =
        _stripViewers.empty() ? nullptr : _stripViewers.front().data();
    if (!topStrip) {
        if (_arrowPanSpeedLabel) {
            _arrowPanSpeedLabel->hide();
        }
        return;
    }
    if (!_arrowPanSpeedLabel || _arrowPanSpeedLabel->parentWidget() != topStrip) {
        delete _arrowPanSpeedLabel;
        auto* label = new QLabel(topStrip);
        label->setObjectName(QStringLiteral("lineAnnotationArrowPanSpeedLabel"));
        label->setAttribute(Qt::WA_TransparentForMouseEvents);
        label->setStyleSheet(QStringLiteral(
            "QLabel { color: rgb(0, 245, 255); background-color: rgba(20, 20, 20, 160); "
            "border-radius: 4px; padding: 2px 8px; font-weight: bold; }"));
        label->hide();
        _arrowPanSpeedLabel = label;
    }
    _arrowPanSpeedLabel->setText(
        tr("pan speed %1 vx/s").arg(QString::number(_arrowPanCruiseSpeed, 'g', 3)));
    _arrowPanSpeedLabel->adjustSize();
    // Top-center of the top strip; the pause badge sits on the bottom strip.
    _arrowPanSpeedLabel->move(
        std::max(0, (topStrip->width() - _arrowPanSpeedLabel->width()) / 2),
        10);
}

void LineAnnotationDialog::centerStripsOnLinePosition(double linePosition, bool includeVertical)
{
    for (const auto& stripViewer : _stripViewers) {
        if (!stripViewer) {
            continue;
        }
        if (const auto center = generatedStripSurfaceCenter(
                stripViewer, linePosition, &_generatedViews.stripPositionMap)) {
            CChunkedVolumeViewer::CameraState camera = stripViewer->cameraState();
            camera.surfacePtrX = (*center)[0];
            if (includeVertical) {
                camera.surfacePtrY = (*center)[1];
            }
            stripViewer->applyCameraState(camera);
        }
        if (!includeVertical) {
            // Per-tick X recentering only touches the first strip: the linked
            // camera echo (syncLinkedStripCamera) already copies surfacePtrX to
            // the other strip synchronously, so applying it here too did the
            // same update twice per tick. The initial snap (includeVertical)
            // still visits every strip because Y is per-strip, not linked.
            break;
        }
    }
}

void LineAnnotationDialog::jumpToPreviousControlPoint()
{
    if (!_hasGeneratedViews || _generatedViews.controlPoints.empty()) {
        return;
    }
    cancelArrowPan();
    const auto positions = vc3d::line_annotation::finiteGeneratedControlPointLinePositions(
        _generatedViews.controlPoints);
    const auto previous = vc3d::line_annotation::previousGeneratedControlPointLinePosition(
        _currentLinePosition,
        positions);
    if (previous) {
        setCurrentLinePosition(*previous);
    }
}

void LineAnnotationDialog::jumpToNextControlPoint()
{
    if (!_hasGeneratedViews || _generatedViews.controlPoints.empty()) {
        return;
    }
    cancelArrowPan();
    const auto positions = vc3d::line_annotation::finiteGeneratedControlPointLinePositions(
        _generatedViews.controlPoints);
    const auto next = vc3d::line_annotation::nextGeneratedControlPointLinePosition(
        _currentLinePosition,
        positions);
    if (next) {
        setCurrentLinePosition(*next);
    }
}

bool LineAnnotationDialog::shiftSideCutPlaneNormalOffsetByScrollSteps(int steps)
{
    return shiftCutPlaneNormalOffsetByScrollSteps(_generatedViews.sideCutSurface.get(),
                                                  _sideCutViewer,
                                                  steps,
                                                  _sideCutNormalOffsetVx,
                                                  "line annotation side cut normal offset");
}

bool LineAnnotationDialog::shiftCutPlaneNormalOffsetByScrollSteps(PlaneSurface* plane,
                                                                  CChunkedVolumeViewer* viewer,
                                                                  int steps,
                                                                  double& offsetVx,
                                                                  const char* renderReason)
{
    if (!_hasGeneratedViews || !plane || steps == 0) {
        return true;
    }
    const double voxelsPerNotch = shiftScrollVoxelsPerNotch();
    const cv::Vec3f origin = plane->origin();
    const cv::Vec3f normal = plane->normal({0.0f, 0.0f, 0.0f});
    const float normalNorm = cv::norm(normal);
    if (!std::isfinite(normal[0]) || !std::isfinite(normal[1]) ||
        !std::isfinite(normal[2]) || normalNorm <= 1.0e-6f) {
        return true;
    }
    const cv::Vec3f shiftedOrigin =
        vc3d::line_annotation::shiftedPlaneOriginAlongNormal(origin,
                                                             normal,
                                                             steps,
                                                             voxelsPerNotch);
    if (!finitePoint(shiftedOrigin)) {
        return true;
    }
    plane->setFromNormalAndUp(shiftedOrigin, normal, plane->basisY());
    offsetVx += static_cast<double>(steps) * voxelsPerNotch;
    if (!normalOffsetActive(offsetVx)) {
        offsetVx = 0.0;
    }
    if (viewer) {
        viewer->setProperty("vc_custom_normal_offset_vx", offsetVx);
        viewer->markSurfaceGeometryChanged();
        viewer->renderVisible(renderReason);
    }
    rebuildGeneratedDynamicOverlays();
    return true;
}

bool LineAnnotationDialog::applyCutPlaneNormalOffset(PlaneSurface* plane, double offsetVx) const
{
    if (!plane || !normalOffsetActive(offsetVx)) {
        return true;
    }
    const cv::Vec3f normal = plane->normal({0.0f, 0.0f, 0.0f});
    const float normalNorm = cv::norm(normal);
    if (!std::isfinite(normal[0]) || !std::isfinite(normal[1]) ||
        !std::isfinite(normal[2]) || normalNorm <= 1.0e-6f) {
        return false;
    }
    plane->setFromNormalAndUp(plane->origin() +
                                  normal * (static_cast<float>(offsetVx) / normalNorm),
                              normal,
                              plane->basisY());
    return true;
}

void LineAnnotationDialog::resetGeneratedCutNormalOffsets(bool forceRender)
{
    if (!_hasGeneratedViews) {
        return;
    }

    bool changed = false;
    const bool currentHadOffset =
        normalOffsetActive(_currentCutNormalOffsetVx) || _currentCutStraightAheadActive;
    // A straight-ahead advance left the side cut frozen at the position where
    // the gesture began, so it has to catch up with the marker as well.
    const bool sideHadOffset =
        normalOffsetActive(_sideCutNormalOffsetVx) || _currentCutStraightAheadActive;
    const bool recenterSide = _currentCutStraightAheadActive;
    _currentCutNormalOffsetVx = 0.0;
    _currentCutStraightAheadActive = false;
    _sideCutNormalOffsetVx = 0.0;
    if (_currentCutViewer) {
        _currentCutViewer->setProperty("vc_custom_normal_offset_vx", 0.0);
    }
    if (_sideCutViewer) {
        _sideCutViewer->setProperty("vc_custom_normal_offset_vx", 0.0);
    }

    if (currentHadOffset && _generatedViews.currentCutSurface) {
        if (updatePlaneSurface(_generatedViews.currentCutSurface.get(), _currentLinePosition)) {
            changed = true;
            if (_currentCutViewer) {
                _currentCutViewer->markSurfaceGeometryChanged();
                if (forceRender) {
                    _currentCutViewer->renderVisible("line annotation current cut offset reset");
                }
            }
        }
    }
    if (sideHadOffset && _generatedViews.sideCutSurface) {
        if (updateSidePlaneSurface(_generatedViews.sideCutSurface.get(), _currentLinePosition)) {
            changed = true;
            if (_sideCutViewer) {
                _sideCutViewer->markSurfaceGeometryChanged();
                if (recenterSide) {
                    const cv::Vec3f sidePoint = interpolatedLinePoint(_currentLinePosition);
                    if (finitePoint(sidePoint)) {
                        _sideCutViewer->centerOnVolumePoint(sidePoint);
                    }
                }
                if (forceRender) {
                    _sideCutViewer->renderVisible("line annotation side cut offset reset");
                }
            }
        }
    }
    if (changed) {
        rebuildGeneratedDynamicOverlays();
    }
}

void LineAnnotationDialog::resetGeneratedNormalOffsets()
{
    if (!_hasGeneratedViews) {
        return;
    }
    resetGeneratedCutNormalOffsets(true);
    for (const auto& strip : _stripViewers) {
        if (!strip) {
            continue;
        }
        const float offset = strip->normalOffset();
        if (offset != 0.0f) {
            strip->adjustSurfaceOffset(-offset);
        }
    }
}

void LineAnnotationDialog::setCutFollowEnabled(bool enabled)
{
    // Programmatic twin of the private toggle.
    setCurrentCutFollowsStripMouse(enabled);
}

void LineAnnotationDialog::setCurrentCutFollowsStripMouse(bool follows)
{
    const bool wasFollowing = _currentCutFollowsStripMouse;
    _currentCutFollowsStripMouse = follows;
    if (!follows) {
        // A hover update queued in the last coalescing tick must not fire into
        // a keyboard pan that pausing is about to start.
        _lineUpdatePending = false;
        if (_lineUpdateTimer) {
            _lineUpdateTimer->stop();
        }
    }
    if (follows && !wasFollowing) {
        // Un-pausing hands the current position back to the mouse, so it also
        // ends a keyboard pan. Space and the strip/cut click handlers all reach
        // the cancel through this one transition.
        cancelArrowPan();
        resetGeneratedCutNormalOffsets(true);
    }
    updatePauseIndicator();
}

void LineAnnotationDialog::updatePauseIndicator()
{
    CChunkedVolumeViewer* bottomStrip =
        _stripViewers.empty() ? nullptr : _stripViewers.back().data();
    if (!bottomStrip) {
        if (_pauseIndicator) {
            _pauseIndicator->hide();
        }
        return;
    }
    if (!_pauseIndicator || _pauseIndicator->parentWidget() != bottomStrip) {
        delete _pauseIndicator;
        auto* indicator = new QLabel(bottomStrip);
        indicator->setObjectName(QStringLiteral("lineAnnotationPauseIndicator"));
        indicator->setText(QStringLiteral("❚❚"));
        indicator->setStyleSheet(QStringLiteral(
            "QLabel { color: rgb(0, 245, 255); background-color: rgba(20, 20, 20, 160); "
            "border-radius: 6px; padding: 6px 14px; font-size: 32px; font-weight: bold; }"));
        indicator->setAttribute(Qt::WA_TransparentForMouseEvents);
        indicator->adjustSize();
        _pauseIndicator = indicator;
    }
    _pauseIndicator->move(
        std::max(0, (bottomStrip->width() - _pauseIndicator->width()) / 2), 10);
    _pauseIndicator->setVisible(!_currentCutFollowsStripMouse);
    _pauseIndicator->raise();
}

void LineAnnotationDialog::setUmbilicusNotice(const QString& notice)
{
    if (_umbilicusNotice == notice) {
        return;
    }
    _umbilicusNotice = notice;
    updateUmbilicusNotice();
}

void LineAnnotationDialog::updateUmbilicusNotice()
{
    CChunkedVolumeViewer* bottomStrip =
        _stripViewers.empty() ? nullptr : _stripViewers.back().data();
    if (!bottomStrip || _umbilicusNotice.isEmpty()) {
        if (_umbilicusNoticeLabel) {
            _umbilicusNoticeLabel->hide();
        }
        return;
    }
    if (!_umbilicusNoticeLabel ||
        _umbilicusNoticeLabel->parentWidget() != bottomStrip) {
        delete _umbilicusNoticeLabel;
        auto* label = new QLabel(bottomStrip);
        label->setObjectName(QStringLiteral("lineAnnotationUmbilicusNotice"));
        label->setAttribute(Qt::WA_TransparentForMouseEvents);
        label->setStyleSheet(QStringLiteral(
            "QLabel { color: rgb(255, 90, 90); background-color: rgba(20, 20, 20, 160); "
            "border-radius: 4px; padding: 2px 6px; font-size: 10px; }"));
        _umbilicusNoticeLabel = label;
    }
    _umbilicusNoticeLabel->setText(_umbilicusNotice);
    _umbilicusNoticeLabel->adjustSize();
    // Top-left: the pause badge owns the top centre and the optimization badge
    // the bottom right.
    _umbilicusNoticeLabel->move(10, 10);
    _umbilicusNoticeLabel->show();
    _umbilicusNoticeLabel->raise();
}

void LineAnnotationDialog::updateOptimizationStatusIndicator()
{
    CChunkedVolumeViewer* bottomStrip =
        _stripViewers.empty() ? nullptr : _stripViewers.back().data();
    if (!bottomStrip) {
        if (_optimizationStatusLabel) {
            _optimizationStatusLabel->hide();
        }
        return;
    }
    if (!_optimizationStatusLabel ||
        _optimizationStatusLabel->parentWidget() != bottomStrip) {
        delete _optimizationStatusLabel;
        auto* label = new QLabel(bottomStrip);
        label->setObjectName(QStringLiteral("lineAnnotationOptimizationStatusLabel"));
        label->setAttribute(Qt::WA_TransparentForMouseEvents);
        _optimizationStatusLabel = label;
    }
    _optimizationStatusLabel->setText(
        _optimizationStatusOptimized ? tr("optimized") : tr("not optimized"));
    _optimizationStatusLabel->setStyleSheet(QStringLiteral(
        "QLabel { color: %1; background-color: rgba(20, 20, 20, 160); "
        "border-radius: 4px; padding: 2px 8px; font-weight: bold; }")
        .arg(_optimizationStatusOptimized ? QStringLiteral("rgb(40, 220, 120)")
                                          : QStringLiteral("rgb(255, 80, 80)")));
    _optimizationStatusLabel->adjustSize();
    _optimizationStatusLabel->move(
        std::max(0, bottomStrip->width() - _optimizationStatusLabel->width() - 10),
        std::max(0, bottomStrip->height() - _optimizationStatusLabel->height() - 10));
    _optimizationStatusLabel->show();
    _optimizationStatusLabel->raise();
}

void LineAnnotationDialog::requestGeneratedSideStripIntersections()
{
    if (_closing || !_hasGeneratedViews || !_generatedViews.lineSideSlice) {
        return;
    }
    emit generatedSideStripIntersectionQueryRequested(_generatedViews.lineSideSliceName);
}

cv::Vec3f LineAnnotationDialog::branchLinkDirectionForViewer(CChunkedVolumeViewer* viewer,
                                                             double linePosition) const
{
    if (!_hasGeneratedViews || !viewer) {
        return normalizedOrNan({0.0f, 0.0f, 0.0f});
    }
    if (viewer == _sideCutViewer && _generatedViews.sideCutSurface) {
        return normalizedOrNan(
            _generatedViews.sideCutSurface->normal({0.0f, 0.0f, 0.0f}));
    }
    if (viewer == _currentCutViewer && _generatedViews.currentCutSurface) {
        return normalizedOrNan(
            _generatedViews.currentCutSurface->normal({0.0f, 0.0f, 0.0f}));
    }
    if (std::any_of(_stripViewers.begin(),
                    _stripViewers.end(),
                    [viewer](const QPointer<CChunkedVolumeViewer>& candidate) {
                        return candidate == viewer;
                    }) &&
        _generatedViews.sideCutSurface) {
        return normalizedOrNan(
            _generatedViews.sideCutSurface->normal({0.0f, 0.0f, 0.0f}));
    }
    return normalizedOrNan(interpolatedLineTangent(linePosition));
}

bool LineAnnotationDialog::controlPointPlacementAllowedAt(double linePosition) const
{
    // A kollesis termination declares the fiber's end: nothing goes beyond it
    // until the tag is removed. Checked before the extrapolation-distance gate
    // so it applies whatever that limit is set to.
    if (vc3d::line_annotation::generatedLinePositionBeyondKollesisTermination(
            _generatedViews.controlPoints, linePosition)) {
        return false;
    }
    // Nothing goes inside a gap span (two consecutive break points) either:
    // unflag a break first.
    if (vc3d::line_annotation::generatedLinePositionInsideGap(
            vc3d::line_annotation::generatedGapLineRanges(_generatedViews.controlPoints),
            linePosition)) {
        return false;
    }
    std::vector<double> controlLinePositions;
    controlLinePositions.reserve(_generatedViews.controlPoints.size());
    for (const auto& control : _generatedViews.controlPoints) {
        controlLinePositions.push_back(control.linePosition);
    }
    return vc3d::fiber_line::linePositionWithinControlExtrapolationDistance(
        _generatedViews.stripPositionMap.originalArclengths,
        linePosition,
        controlLinePositions,
        static_cast<double>(maxControlPointExtrapolationDistanceVx()));
}

vc3d::line_annotation::GeneratedCurrentLineMarkerState
LineAnnotationDialog::currentLineMarkerState() const
{
    if (vc3d::line_annotation::generatedLinePositionBeyondKollesisTermination(
            _generatedViews.controlPoints, _currentLinePosition) ||
        vc3d::line_annotation::generatedLinePositionInsideGap(
            vc3d::line_annotation::generatedGapLineRanges(_generatedViews.controlPoints),
            _currentLinePosition)) {
        return vc3d::line_annotation::GeneratedCurrentLineMarkerState::Blocked;
    }
    if (maxControlPointExtrapolationDistanceVx() <= 0) {
        return vc3d::line_annotation::GeneratedCurrentLineMarkerState::Neutral;
    }
    std::vector<double> controlLinePositions;
    controlLinePositions.reserve(_generatedViews.controlPoints.size());
    for (const auto& control : _generatedViews.controlPoints) {
        controlLinePositions.push_back(control.linePosition);
    }
    return vc3d::fiber_line::linePositionWithinControlExtrapolationDistance(
               _generatedViews.stripPositionMap.originalArclengths,
               _currentLinePosition,
               controlLinePositions,
               static_cast<double>(maxControlPointExtrapolationDistanceVx()))
        ? vc3d::line_annotation::GeneratedCurrentLineMarkerState::Allowed
        : vc3d::line_annotation::GeneratedCurrentLineMarkerState::Blocked;
}

void LineAnnotationDialog::installGeneratedViewShortcuts()
{
    const auto bindNavigationShortcut = [this](Qt::Key key, void (LineAnnotationDialog::*slot)()) {
        auto* shortcut = new QShortcut(QKeySequence(key), this);
        shortcut->setContext(Qt::WindowShortcut);
        connect(shortcut, &QShortcut::activated, this, slot);
    };

    const auto bindRotationShortcut =
        [this](Qt::Key key, vc3d::line_annotation::GeneratedCutRotationAxis axis, float radians) {
            auto* shortcut = new QShortcut(QKeySequence(key), this);
            shortcut->setContext(Qt::WindowShortcut);
            connect(shortcut, &QShortcut::activated, this, [this, axis, radians]() {
                (void)rotateCurrentCut(axis, radians);
            });
        };

    using vc3d::line_annotation::GeneratedCutRotationAxis;
    bindRotationShortcut(Qt::Key_W, GeneratedCutRotationAxis::Horizontal, kCurrentCutRotationStepRadians);
    bindRotationShortcut(Qt::Key_S, GeneratedCutRotationAxis::Horizontal, -kCurrentCutRotationStepRadians);
    bindRotationShortcut(Qt::Key_A, GeneratedCutRotationAxis::Vertical, -kCurrentCutRotationStepRadians);
    bindRotationShortcut(Qt::Key_D, GeneratedCutRotationAxis::Vertical, kCurrentCutRotationStepRadians);
    bindNavigationShortcut(Qt::Key_E, &LineAnnotationDialog::jumpToPreviousControlPoint);
    bindNavigationShortcut(Qt::Key_R, &LineAnnotationDialog::snapPanesToOverviewCursor);
    bindNavigationShortcut(Qt::Key_T, &LineAnnotationDialog::jumpToNextControlPoint);
    bindNavigationShortcut(Qt::Key_B, &LineAnnotationDialog::resetGeneratedNormalOffsets);

    auto* spaceShortcut = new QShortcut(QKeySequence(Qt::Key_Space), this);
    spaceShortcut->setContext(Qt::WindowShortcut);
    connect(spaceShortcut, &QShortcut::activated, this, [this]() {
        (void)toggleCurrentCutFollowFromKeyboard();
    });
}

cv::Vec3f LineAnnotationDialog::currentCutViewerCenterVolumePoint() const
{
    auto* viewer = _currentCutViewer.data();
    auto* view = viewer ? viewer->graphicsView() : nullptr;
    auto* viewport = view ? view->viewport() : nullptr;
    if (viewer && view && viewport && viewport->width() > 0 && viewport->height() > 0) {
        const QPointF sceneCenter = view->mapToScene(viewport->rect().center());
        const cv::Vec3f center = viewer->sceneToVolume(sceneCenter);
        if (finitePoint(center)) {
            return center;
        }
    }
    return interpolatedLinePoint(_currentLinePosition);
}

bool LineAnnotationDialog::rotateCurrentCut(vc3d::line_annotation::GeneratedCutRotationAxis axis,
                                            float radians)
{
    if (!_hasGeneratedViews || !_generatedViews.currentCutSurface || !_currentCutViewer) {
        return false;
    }
    if (_currentCutStraightAheadActive) {
        // The rotation below re-poses the plane on the model line anyway; do it
        // through the setter so the frozen side cut catches up as well.
        setCurrentLinePosition(_currentLinePosition, true, true);
    }
    const cv::Vec3f centerVolumePoint = currentCutViewerCenterVolumePoint();
    _currentCutManualRotation =
        vc3d::line_annotation::accumulatedGeneratedCutRotation(_currentCutManualRotation,
                                                               axis,
                                                               radians);
    _currentCutManualRotationActive = true;
    if (!updatePlaneSurface(_generatedViews.currentCutSurface.get(), _currentLinePosition)) {
        return false;
    }
    _currentCutViewer->markSurfaceGeometryChanged();
    if (finitePoint(centerVolumePoint)) {
        _currentCutViewer->centerOnVolumePoint(centerVolumePoint);
    }
    _currentCutViewer->renderVisible("line annotation current cut rotation");
    rebuildGeneratedDynamicOverlays();
    return true;
}

void LineAnnotationDialog::captureInitialGeneratedViewState()
{
    _initialCurrentLinePosition = _currentLinePosition;

    _haveInitialCurrentCutCamera = false;
    if (_currentCutViewer) {
        _initialCurrentCutCamera = _currentCutViewer->cameraState();
        _haveInitialCurrentCutCamera = true;
    }
    _haveInitialSideCutCamera = false;
    if (_sideCutViewer) {
        _initialSideCutCamera = _sideCutViewer->cameraState();
        _haveInitialSideCutCamera = true;
    }
    _initialStripCameras.clear();
    _initialStripCameras.reserve(_stripViewers.size());
    for (const auto& viewer : _stripViewers) {
        if (viewer) {
            _initialStripCameras.push_back(viewer->cameraState());
        }
    }
}

void LineAnnotationDialog::restoreInitialGeneratedViewerCameras()
{
    if (_currentCutViewer && _haveInitialCurrentCutCamera) {
        _currentCutViewer->applyCameraState(_initialCurrentCutCamera);
    }
    if (_sideCutViewer && _haveInitialSideCutCamera) {
        _sideCutViewer->applyCameraState(_initialSideCutCamera);
    }
    for (size_t i = 0; i < _stripViewers.size() && i < _initialStripCameras.size(); ++i) {
        if (_stripViewers[i]) {
            _stripViewers[i]->applyCameraState(_initialStripCameras[i]);
        }
    }
}

void LineAnnotationDialog::resetGeneratedViews()
{
    if (!_hasGeneratedViews || _generatedViews.linePoints.empty()) {
        return;
    }

    // Reset assigns position and follow state directly below, bypassing the
    // setter that would otherwise stop a running keyboard pan.
    cancelArrowPan();
    _currentLinePosition = std::clamp(_initialCurrentLinePosition,
                                      0.0,
                                      static_cast<double>(_generatedViews.linePoints.size() - 1));
    _currentCutManualRotation = cv::Matx33f::eye();
    _currentCutManualRotationActive = false;
    _currentCutNormalOffsetVx = 0.0;
    _currentCutStraightAheadActive = false;
    _sideCutNormalOffsetVx = 0.0;
    _currentCutFollowsStripMouse = true;

    if (_generatedViews.currentCutSurface) {
        (void)updatePlaneSurface(_generatedViews.currentCutSurface.get(), _currentLinePosition);
        if (_currentCutViewer) {
            _currentCutViewer->setProperty("vc_custom_normal_offset_vx", 0.0);
            _currentCutViewer->markSurfaceGeometryChanged();
        }
    }
    if (_generatedViews.sideCutSurface) {
        (void)updateSidePlaneSurface(_generatedViews.sideCutSurface.get(), _currentLinePosition);
        if (_sideCutViewer) {
            _sideCutViewer->setProperty("vc_custom_normal_offset_vx", 0.0);
        }
    }
    restoreInitialGeneratedViewerCameras();
    // _currentCutFollowsStripMouse was reset by direct assignment above; keep the
    // pause badge in sync.
    updatePauseIndicator();
    if (_currentCutViewer) {
        _currentCutViewer->renderVisible("line annotation reset current cut");
    }
    if (_sideCutViewer) {
        _sideCutViewer->renderVisible("line annotation reset side cut");
    }
    for (const auto& viewer : _stripViewers) {
        if (viewer) {
            viewer->renderVisible("line annotation reset strip view");
        }
    }
    rebuildGeneratedOverlays();
}

double LineAnnotationDialog::snappedControlPointPosition(double position) const
{
    if (!_hasGeneratedViews || _generatedViews.controlPoints.empty()) {
        return position;
    }
    std::vector<double> controlLinePositions;
    controlLinePositions.reserve(_generatedViews.controlPoints.size());
    for (const auto& control : _generatedViews.controlPoints) {
        controlLinePositions.push_back(control.linePosition);
    }
    return vc3d::line_annotation::snappedControlPointLinePositionByArclength(
        position, controlLinePositions, currentLineArclengths());
}

const std::vector<double>& LineAnnotationDialog::currentLineArclengths() const
{
    // The position map's cumulative arclengths, one per displayed line point;
    // empty (callers fall back to index units) while no usable map exists.
    static const std::vector<double> kNone;
    const auto& arclengths = _generatedViews.stripPositionMap.originalArclengths;
    return vc3d::line_annotation::lineArclengthsUsable(arclengths, _generatedViews.linePoints.size())
        ? arclengths
        : kNone;
}

LineAnnotationDialog::GeneratedOverlay LineAnnotationDialog::zSliceOverlay(
    const GeneratedViews& views,
    const vc3d::line_annotation::GeneratedControlPointLinePositionIndex& controlIndex,
    double linePosition,
    bool emphasized,
    CChunkedVolumeViewer* viewer,
    PlaneSurface* plane) const
{
    (void)emphasized;
    return vc3d::line_annotation::makeGeneratedCrossSliceControlOverlayForPlane(
        views,
        linePosition,
        viewer,
        plane,
        &controlIndex);
}

void LineAnnotationDialog::rebuildGeneratedStaticStripOverlays()
{
    if (!kGeneratedLineAnnotationOverlaysEnabled) {
        return;
    }
    if (_closing || !_hasGeneratedViews) {
        return;
    }

    _staticStripOverlayPlacements.assign(_stripViewers.size(), StaticStripOverlayPlacement{});
    for (size_t i = 0; i < _stripViewers.size(); ++i) {
        auto* viewer = _stripViewers[i].data();
        if (!viewer) {
            continue;
        }
        const bool sideStrip = i == 1;
        const std::string& key = sideStrip
            ? _generatedViews.lineSideSliceName
            : _generatedViews.lineSurfaceName;
        const bool swapPending = i < _stripOverlaySwapPending.size() &&
                                 _stripOverlaySwapPending[i];
        // Each rendered strip keeps its previous overlay until its own
        // re-optimized frame is displayed.
        const GeneratedViews& stripViews =
            swapPending ? _heldGeneratedViews : _generatedViews;
        GeneratedOverlay strip =
            vc3d::line_annotation::makeGeneratedStaticStripOverlay(stripViews);
        if (sideStrip) {
            strip.fiberIntersections = stripViews.fiberIntersections;
        }
        if (swapPending) {
            // The viewer already holds the new surface; the frame on screen
            // is the held one, so the held overlay projects through its own.
            strip.projectionSurface =
                sideStrip ? _heldGeneratedViews.lineSideSlice : _heldGeneratedViews.lineSurface;
        }
        auto& placement = _staticStripOverlayPlacements[i];
        placement.groupKey = applyOverlayForViewer(staticStripOverlayKey(key), viewer, strip);
        // The camera these items were placed against; a pan tick shifts them
        // from here instead of rebuilding (updateStaticStripOverlaysForPan).
        placement.camera.referenceScene = viewer->surfaceCoordsToScene(0.0f, 0.0f);
        placement.camera.scale = static_cast<double>(viewer->cameraState().scale);
    }
    // The markers were just re-projected (a placed, deleted or re-optimized
    // point, or a normal-offset change with the camera unchanged): the glow
    // is re-projected with them, whatever it showed before.
    for (size_t i = 0; i < _stripViewers.size(); ++i) {
        refreshStripContextHover(i, true);
    }
}

void LineAnnotationDialog::updateStaticStripOverlaysForPan()
{
    if (!kGeneratedLineAnnotationOverlaysEnabled) {
        return;
    }
    if (_closing || !_hasGeneratedViews) {
        return;
    }
    if (_staticStripOverlayPlacements.size() != _stripViewers.size()) {
        rebuildGeneratedStaticStripOverlays();
        return;
    }
    for (size_t i = 0; i < _stripViewers.size(); ++i) {
        auto* viewer = _stripViewers[i].data();
        if (!viewer) {
            continue;
        }
        auto& placement = _staticStripOverlayPlacements[i];
        const QPointF reference = viewer->surfaceCoordsToScene(0.0f, 0.0f);
        const auto delta = vc3d::line_annotation::generatedOverlayPanTranslation(
            placement.camera, reference, static_cast<double>(viewer->cameraState().scale));
        if (!delta) {
            // The zoom changed under the pan: one ordinary rebuild re-records
            // every placement.
            rebuildGeneratedStaticStripOverlays();
            return;
        }
        if (placement.groupKey.empty() ||
            !viewer->translateOverlayGroup(placement.groupKey, *delta)) {
            // No group under the key registration returned. Legitimate only
            // when the viewer dropped its groups (surface swap); anything else
            // is a bookkeeping bug that would otherwise hide behind this
            // rebuild, so say so once per pan.
            if (!_staticStripOverlayPanFallbackWarned) {
                _staticStripOverlayPanFallbackWarned = true;
                Logger()->warn(
                    "Line annotation: static strip overlay group '{}' missing during arrow pan; "
                    "rebuilding instead of translating",
                    placement.groupKey);
            }
            rebuildGeneratedStaticStripOverlays();
            return;
        }
        placement.camera.referenceScene = reference;
    }
    // The glow follows the shifted markers in the same tick.
    for (size_t i = 0; i < _stripViewers.size(); ++i) {
        refreshStripContextHover(i);
    }
}

void LineAnnotationDialog::clearFastGeneratedOverlayItemRefs()
{
    cancelCrossSectionDrag(tr("the views' overlay items were replaced while it was pending"));
    _crossSectionDragPreview = nullptr;
    _fiberGuides = {};
    _fastStripOverlayItems.clear();
    _fastCurrentCutOverlayItems = {};
    _staticStripOverlayPlacements.clear();
}

void LineAnnotationDialog::updateGeneratedDynamicOverlaysFast(bool updateCurrentCutOverlay,
                                                              bool updateSpanLabels)
{
    if (!kGeneratedLineAnnotationOverlaysEnabled) {
        return;
    }
    if (_closing || !_hasGeneratedViews) {
        return;
    }

    // The schematic overview bar tracks the same inputs (control points +
    // current position) as the dynamic overlays; refresh it on the same cadence.
    updateOverviewBar();
    updateFiberDisplayControlsAndGuides();

    const auto markerColorForState =
        [](vc3d::line_annotation::GeneratedCurrentLineMarkerState state) {
            return vc3d::line_annotation::generatedCurrentLineMarkerColor(state, 245);
        };

    const auto ensureStripItems =
        [this](size_t index,
               CChunkedVolumeViewer* viewer,
               const std::string& surfaceName,
               size_t spanLabelCount) -> FastStripOverlayItems* {
        if (!viewer) {
            return nullptr;
        }
        if (index >= _fastStripOverlayItems.size()) {
            _fastStripOverlayItems.resize(index + 1);
        }
        auto& entry = _fastStripOverlayItems[index];
        const bool recreate = entry.viewer != viewer ||
                              entry.surfaceName != surfaceName ||
                              !entry.currentLine ||
                              entry.spanLabels.size() != spanLabelCount;
        if (!recreate) {
            return &entry;
        }

        const std::string overlayKey = dynamicStripOverlayKey(surfaceName);
        viewer->clearOverlayGroup(overlayKey);
        entry = {};
        entry.viewer = viewer;
        entry.surfaceName = surfaceName;

        QPen currentPen(QColor(0, 245, 255, 245));
        currentPen.setWidthF(2.0);
        currentPen.setCapStyle(Qt::RoundCap);

        std::vector<QGraphicsItem*> items;
        items.reserve(1 + spanLabelCount * 2);
        entry.currentLine = new QGraphicsPathItem();
        entry.currentLine->setPen(currentPen);
        entry.currentLine->setBrush(Qt::NoBrush);
        entry.currentLine->setZValue(153.0);
        entry.currentLine->setVisible(false);
        items.push_back(entry.currentLine);
        entry.spanLabels.reserve(spanLabelCount);
        QFont labelFont;
        labelFont.setPointSize(9);
        labelFont.setBold(true);
        for (size_t labelIndex = 0; labelIndex < spanLabelCount; ++labelIndex) {
            auto* background = new QGraphicsRectItem();
            background->setPen(Qt::NoPen);
            background->setBrush(QColor(20, 20, 20, 155));
            background->setZValue(164.0);
            background->setFlag(QGraphicsItem::ItemIgnoresTransformations, true);
            background->setVisible(false);

            auto* text = new QGraphicsSimpleTextItem();
            text->setFont(labelFont);
            text->setBrush(QBrush(QColor(255, 255, 255, 245)));
            text->setPen(Qt::NoPen);
            text->setZValue(165.0);
            text->setFlag(QGraphicsItem::ItemIgnoresTransformations, true);
            text->setVisible(false);

            entry.spanLabels.push_back({background, text});
            items.push_back(background);
            items.push_back(text);
        }
        viewer->setOverlayGroup(overlayKey, items);
        return &entry;
    };

    for (size_t i = 0; i < _stripViewers.size(); ++i) {
        auto* viewer = _stripViewers[i].data();
        if (!viewer) {
            continue;
        }
        const bool sideStrip = i == 1;
        const std::string& key = sideStrip
            ? _generatedViews.lineSideSliceName
            : _generatedViews.lineSurfaceName;
        const bool swapPending = i < _stripOverlaySwapPending.size() &&
                                 _stripOverlaySwapPending[i];
        const GeneratedViews& stripViews =
            swapPending ? _heldGeneratedViews : _generatedViews;
        auto* entry = ensureStripItems(
            i, viewer, key, stripViews.spanAlignmentMetrics.size());
        // While this pane's overlay swap is pending, map the current-position
        // marker (and span labels) through the held pre-update strip surface so
        // they stay consistent with the stale image instead of jumping a beat
        // ahead of it.
        QuadSurface* quad = nullptr;
        if (swapPending) {
            quad = sideStrip ? stripViews.lineSideSlice.get()
                             : stripViews.lineSurface.get();
        } else {
            quad = dynamic_cast<QuadSurface*>(viewer->currentSurface());
        }
        const double stripPosition = swapPending
            ? _heldLinePosition
            : _currentLinePosition;
        if (!entry || !quad) {
            continue;
        }

        QPen currentPen(markerColorForState(currentLineMarkerState()));
        currentPen.setWidthF(2.0);
        currentPen.setCapStyle(Qt::RoundCap);
        entry->currentLine->setPen(currentPen);

        const QPointF currentScenePoint =
            vc3d::line_annotation::generatedStripLinePositionToScene(viewer,
                                                                      quad,
                                                                      stripPosition,
                                                                      &stripViews.stripPositionMap);
        auto* view = viewer->graphicsView();
        auto* viewport = view ? view->viewport() : nullptr;
        if (std::isfinite(currentScenePoint.x()) &&
            std::isfinite(currentScenePoint.y()) &&
            view &&
            viewport &&
            viewport->width() > 0 &&
            viewport->height() > 0) {
            const QRect viewportRect = viewport->rect();
            const QPointF topScene =
                view->mapToScene(QPoint(viewportRect.center().x(), viewportRect.top()));
            const QPointF bottomScene =
                view->mapToScene(QPoint(viewportRect.center().x(), viewportRect.bottom()));
            QPainterPath path;
            path.moveTo(currentScenePoint.x(), topScene.y());
            path.lineTo(currentScenePoint.x(), bottomScene.y());
            entry->currentLine->setPath(path);
            entry->currentLine->setVisible(true);
        } else {
            entry->currentLine->setVisible(false);
        }

        if (updateSpanLabels) {
            const bool haveViewport = view &&
                                      viewport &&
                                      viewport->width() > 0 &&
                                      viewport->height() > 0;
            struct VisibleSpanLabel {
                std::remove_reference_t<decltype(entry->spanLabels[0])>* items = nullptr;
                const vc3d::line_annotation::GeneratedSpanAlignmentMetric* metric = nullptr;
                double preferredLeft = 0.0;
                double left = 0.0;
                double width = 0.0;
                double height = 0.0;
                int row = 0;
            };
            std::vector<VisibleSpanLabel> visibleLabels;
            const QRect viewportRect = haveViewport ? viewport->rect() : QRect{};
            for (size_t labelIndex = 0; labelIndex < entry->spanLabels.size(); ++labelIndex) {
                auto& labelItems = entry->spanLabels[labelIndex];
                auto* background = labelItems.background;
                auto* text = labelItems.text;
                if (!background || !text) {
                    continue;
                }
                background->setVisible(false);
                text->setVisible(false);
                if (labelIndex >= stripViews.spanAlignmentMetrics.size() || !haveViewport) {
                    continue;
                }

                const auto& metric = stripViews.spanAlignmentMetrics[labelIndex];
                if (!shouldShowSpanAlignmentMetric(metric)) {
                    continue;
                }
                if (!std::isfinite(metric.firstControlLinePosition) ||
                    !std::isfinite(metric.secondControlLinePosition)) {
                    continue;
                }
                const QPointF firstScenePoint =
                    vc3d::line_annotation::generatedStripLinePositionToScene(
                        viewer,
                        quad,
                        metric.firstControlLinePosition,
                        &stripViews.stripPositionMap);
                const QPointF secondScenePoint =
                    vc3d::line_annotation::generatedStripLinePositionToScene(
                        viewer,
                        quad,
                        metric.secondControlLinePosition,
                        &stripViews.stripPositionMap);
                if (!std::isfinite(firstScenePoint.x()) ||
                    !std::isfinite(secondScenePoint.x())) {
                    continue;
                }
                const double firstX = view->mapFromScene(firstScenePoint).x();
                const double secondX = view->mapFromScene(secondScenePoint).x();
                const double visibleFirst = std::max<double>(
                    viewportRect.left(), std::min(firstX, secondX));
                const double visibleLast = std::min<double>(
                    viewportRect.right(), std::max(firstX, secondX));
                if (visibleLast < visibleFirst)
                    continue;
                const QString label = spanAlignmentMetricText(metric);
                if (label.isEmpty()) {
                    continue;
                }
                const bool highlighted = shouldHighlightSpanAlignmentMetric(metric);
                const QColor textColor = highlighted
                    ? QColor(150, 0, 0, 245)
                    : QColor(255, 255, 255, 245);
                const QColor backgroundColor = highlighted
                    ? QColor(255, 232, 232, 235)
                    : QColor(20, 20, 20, 155);
                text->setText(label);
                text->setBrush(QBrush(textColor));
                text->setToolTip(spanAlignmentMetricToolTip(metric));
                const QRectF textRect = text->boundingRect();
                background->setBrush(QBrush(backgroundColor));
                background->setRect(textRect.adjusted(-4.0, -2.0, 4.0, 2.0));
                background->setToolTip(text->toolTip());
                const double width = textRect.width() + 8.0;
                const double preferredCenter = std::clamp(
                    (firstX + secondX) * 0.5, visibleFirst, visibleLast);
                visibleLabels.push_back({
                    &labelItems,
                    &metric,
                    std::clamp(preferredCenter - width * 0.5,
                               static_cast<double>(viewportRect.left()),
                               std::max(static_cast<double>(viewportRect.left()),
                                        static_cast<double>(viewportRect.right()) - width)),
                    0.0,
                    width,
                    textRect.height() + 4.0,
                    0});
            }

            constexpr double gap = 4.0;
            double totalWidth = 0.0;
            for (const auto& label : visibleLabels)
                totalWidth += label.width;
            if (!visibleLabels.empty())
                totalWidth += gap * static_cast<double>(visibleLabels.size() - 1);
            const bool twoRows = totalWidth > viewportRect.width();
            if (twoRows) {
                for (size_t i = 0; i < visibleLabels.size(); ++i)
                    visibleLabels[i].row = static_cast<int>(i % 2);
            }
            for (int row = 0; row < (twoRows ? 2 : 1); ++row) {
                std::vector<size_t> indices;
                for (size_t i = 0; i < visibleLabels.size(); ++i) {
                    if (visibleLabels[i].row == row)
                        indices.push_back(i);
                }
                double next = viewportRect.left();
                for (size_t index : indices) {
                    auto& label = visibleLabels[index];
                    label.left = std::max(label.preferredLeft, next);
                    next = label.left + label.width + gap;
                }
                double right = viewportRect.right();
                for (auto it = indices.rbegin(); it != indices.rend(); ++it) {
                    auto& label = visibleLabels[*it];
                    label.left = std::min(label.left, right - label.width);
                    label.left = std::max(label.left,
                                          static_cast<double>(viewportRect.left()));
                    right = label.left - gap;
                }
            }
            for (auto& label : visibleLabels) {
                const double viewportY = viewportRect.bottom() - 3.0 -
                    label.height - label.row * (label.height + gap);
                const QPointF scenePosition = view->mapToScene(QPoint(
                    static_cast<int>(std::llround(label.left + 4.0)),
                    static_cast<int>(std::llround(viewportY + 2.0))));
                label.items->text->setPos(scenePosition);
                const QPointF backgroundPosition = view->mapToScene(QPoint(
                    static_cast<int>(std::llround(label.left)),
                    static_cast<int>(std::llround(viewportY))));
                label.items->background->setPos(backgroundPosition);
                label.items->background->setVisible(true);
                label.items->text->setVisible(true);
            }
        }
    }

    if (_sideCutViewer && _generatedViews.sideCutSurface) {
        // Draw the full line on the side view by projecting each line point onto the plane and
        // connecting consecutive points (linear interpolation), in addition to the current-position
        // marker and nearby control points from the cross-slice overlay. During an in-place
        // update, draw from the held pre-update views until this pane's new frame lands.
        const GeneratedViews& sideViews =
            _sideCutOverlaySwapPending ? _heldGeneratedViews : _generatedViews;
        const auto& sideIndex =
            _sideCutOverlaySwapPending ? _heldControlIndex : _generatedControlIndex;
        const double sidePosition =
            _sideCutOverlaySwapPending ? _heldLinePosition : _currentLinePosition;
        GeneratedOverlay sideOverlay = sideCutOverlayFor(sideViews, sideIndex, sidePosition);
        // Highlight the live cursor position on the line. The cross-slice overlay's emphasized
        // marker otherwise sits at the static focus/seed point; override it to the current
        // position so the highlight tracks the cursor as it moves along the line. Use the
        // (possibly held) sideViews line points so the marker matches the displayed image.
        const cv::Vec3f currentPoint = vc3d::line_annotation::interpolatedGeneratedLinePoint(
            sideViews.linePoints, sidePosition);
        if (finitePoint(currentPoint)) {
            sideOverlay.pointMarker = currentPoint;
            sideOverlay.emphasizedPointMarker = true;
        }
        applyOverlayForViewer(dynamicStripOverlayKey(_generatedViews.sideCutName),
                              _sideCutViewer,
                              sideOverlay);
    }

    if (!updateCurrentCutOverlay || !_currentCutViewer) {
        return;
    }

    auto* viewer = _currentCutViewer.data();
    if (_fastCurrentCutOverlayItems.viewer != viewer ||
        !_fastCurrentCutOverlayItems.centerPoint ||
        !_fastCurrentCutOverlayItems.controlPoints ||
        !_fastCurrentCutOverlayItems.seedPoints ||
        !_fastCurrentCutOverlayItems.linkCandidatePoints ||
        !_fastCurrentCutOverlayItems.branchControlPoints ||
        !_fastCurrentCutOverlayItems.pendingBranchControlPoints ||
        !_fastCurrentCutOverlayItems.sameHvBranchControlPoints ||
        !_fastCurrentCutOverlayItems.sameHvPendingBranchControlPoints ||
        !_fastCurrentCutOverlayItems.autoPendingBranchControlPoints ||
        !_fastCurrentCutOverlayItems.sameHvAutoPendingBranchControlPoints ||
        !_fastCurrentCutOverlayItems.kollesisRings ||
        !_fastCurrentCutOverlayItems.breakRings ||
        !_fastCurrentCutOverlayItems.fiberIntersections ||
        !_fastCurrentCutOverlayItems.linkCandidateFiberIntersections ||
        !_fastCurrentCutOverlayItems.constraintCrossings ||
        !_fastCurrentCutOverlayItems.markedConstraintCrossings ||
        std::any_of(_fastCurrentCutOverlayItems.branchLinkFiberIntersections.begin(),
                    _fastCurrentCutOverlayItems.branchLinkFiberIntersections.end(),
                    [](const QGraphicsPathItem* item) { return !item; }) ||
        std::any_of(_fastCurrentCutOverlayItems.fiberIntersectionConnectors.begin(),
                    _fastCurrentCutOverlayItems.fiberIntersectionConnectors.end(),
                    [](const QGraphicsPathItem* item) { return !item; }) ||
        !_fastCurrentCutOverlayItems.ghostControlPointPrev ||
        !_fastCurrentCutOverlayItems.ghostControlPointNext) {
        viewer->clearOverlayGroup(kGeneratedDynamicCurrentCutOverlayKey);
        _fastCurrentCutOverlayItems = {};
        _fastCurrentCutOverlayItems.viewer = viewer;

        QPen centerPen(QColor(0, 245, 255, 245));
        centerPen.setWidthF(1.5);
        QBrush centerBrush(QColor(0, 245, 255, 210));
        QPen controlPen(QColor(255, 230, 0, 220));
        controlPen.setWidthF(1.5);
        QBrush controlBrush(QColor(255, 230, 0, 170));

        _fastCurrentCutOverlayItems.centerPoint = new QGraphicsPathItem();
        _fastCurrentCutOverlayItems.centerPoint->setPen(centerPen);
        _fastCurrentCutOverlayItems.centerPoint->setBrush(centerBrush);
        _fastCurrentCutOverlayItems.centerPoint->setZValue(153.0);

        _fastCurrentCutOverlayItems.controlPoints = new QGraphicsPathItem();
        _fastCurrentCutOverlayItems.controlPoints->setPen(controlPen);
        _fastCurrentCutOverlayItems.controlPoints->setBrush(controlBrush);
        _fastCurrentCutOverlayItems.controlPoints->setZValue(160.0);

        _fastCurrentCutOverlayItems.seedPoints = new QGraphicsPathItem();
        _fastCurrentCutOverlayItems.seedPoints->setPen(controlPen);
        _fastCurrentCutOverlayItems.seedPoints->setBrush(controlBrush);
        _fastCurrentCutOverlayItems.seedPoints->setZValue(161.0);

        QPen linkCandidatePen(QColor(60, 235, 120, 245));
        linkCandidatePen.setWidthF(2.0);
        QBrush linkCandidateBrush(QColor(60, 235, 120, 175));
        _fastCurrentCutOverlayItems.linkCandidatePoints = new QGraphicsPathItem();
        _fastCurrentCutOverlayItems.linkCandidatePoints->setPen(linkCandidatePen);
        _fastCurrentCutOverlayItems.linkCandidatePoints->setBrush(linkCandidateBrush);
        _fastCurrentCutOverlayItems.linkCandidatePoints->setZValue(163.0);


        QPen branchControlPen(QColor(210, 95, 255, 245));
        branchControlPen.setWidthF(2.0);
        QBrush branchControlBrush(QColor(210, 95, 255, 175));
        _fastCurrentCutOverlayItems.branchControlPoints = new QGraphicsPathItem();
        _fastCurrentCutOverlayItems.branchControlPoints->setPen(branchControlPen);
        _fastCurrentCutOverlayItems.branchControlPoints->setBrush(branchControlBrush);
        _fastCurrentCutOverlayItems.branchControlPoints->setZValue(162.0);

        QPen pendingBranchControlPen(QColor(80, 150, 255, 245));
        pendingBranchControlPen.setWidthF(2.0);
        QBrush pendingBranchControlBrush(QColor(80, 150, 255, 175));
        _fastCurrentCutOverlayItems.pendingBranchControlPoints = new QGraphicsPathItem();
        _fastCurrentCutOverlayItems.pendingBranchControlPoints->setPen(pendingBranchControlPen);
        _fastCurrentCutOverlayItems.pendingBranchControlPoints->setBrush(
            pendingBranchControlBrush);
        _fastCurrentCutOverlayItems.pendingBranchControlPoints->setZValue(162.5);

        QPen sameHvBranchControlPen(QColor(255, 140, 0, 245));
        sameHvBranchControlPen.setWidthF(2.0);
        QBrush sameHvBranchControlBrush(QColor(255, 140, 0, 175));
        _fastCurrentCutOverlayItems.sameHvBranchControlPoints = new QGraphicsPathItem();
        _fastCurrentCutOverlayItems.sameHvBranchControlPoints->setPen(sameHvBranchControlPen);
        _fastCurrentCutOverlayItems.sameHvBranchControlPoints->setBrush(
            sameHvBranchControlBrush);
        _fastCurrentCutOverlayItems.sameHvBranchControlPoints->setZValue(162.0);

        QPen sameHvPendingBranchControlPen(QColor(255, 190, 120, 245));
        sameHvPendingBranchControlPen.setWidthF(2.0);
        QBrush sameHvPendingBranchControlBrush(QColor(255, 190, 120, 175));
        _fastCurrentCutOverlayItems.sameHvPendingBranchControlPoints = new QGraphicsPathItem();
        _fastCurrentCutOverlayItems.sameHvPendingBranchControlPoints->setPen(
            sameHvPendingBranchControlPen);
        _fastCurrentCutOverlayItems.sameHvPendingBranchControlPoints->setBrush(
            sameHvPendingBranchControlBrush);
        _fastCurrentCutOverlayItems.sameHvPendingBranchControlPoints->setZValue(162.5);

        // Unreviewed automatic pending links: the automatic palette (cyan,
        // pink same-H/V; generatedLinkStateColor), solid like every other
        // link state. A tagged automatic point keeps this fill under its tag
        // ring exactly as a tagged pending point does.
        const auto makeAutoPending = [](QGraphicsPathItem* item, bool sameHv) {
            QPen pen(vc3d::line_annotation::generatedLinkStateColor(true, sameHv, 245, true));
            pen.setWidthF(2.0);
            item->setPen(pen);
            item->setBrush(
                QBrush(vc3d::line_annotation::generatedLinkStateColor(true, sameHv, 175, true)));
            item->setZValue(162.5);
        };
        _fastCurrentCutOverlayItems.autoPendingBranchControlPoints = new QGraphicsPathItem();
        makeAutoPending(_fastCurrentCutOverlayItems.autoPendingBranchControlPoints, false);
        _fastCurrentCutOverlayItems.sameHvAutoPendingBranchControlPoints =
            new QGraphicsPathItem();
        makeAutoPending(_fastCurrentCutOverlayItems.sameHvAutoPendingBranchControlPoints, true);

        // Same look as controlStyleForMarker's kollesis branch in the shared
        // renderer: ring only, above every link-state fill.
        QPen kollesisRingPen(vc3d::line_annotation::generatedKollesisTerminationColor(245));
        kollesisRingPen.setWidthF(2.5);
        _fastCurrentCutOverlayItems.kollesisRings = new QGraphicsPathItem();
        _fastCurrentCutOverlayItems.kollesisRings->setPen(kollesisRingPen);
        _fastCurrentCutOverlayItems.kollesisRings->setBrush(Qt::NoBrush);
        _fastCurrentCutOverlayItems.kollesisRings->setZValue(162.75);

        // The break ring: dotted amber, layered like the kollesis ring.
        QPen breakRingPen(vc3d::line_annotation::generatedBreakColor(245));
        breakRingPen.setWidthF(2.5);
        breakRingPen.setStyle(Qt::DotLine);
        _fastCurrentCutOverlayItems.breakRings = new QGraphicsPathItem();
        _fastCurrentCutOverlayItems.breakRings->setPen(breakRingPen);
        _fastCurrentCutOverlayItems.breakRings->setBrush(Qt::NoBrush);
        _fastCurrentCutOverlayItems.breakRings->setZValue(162.75);

        QPen fiberIntersectionPen(QColor(255, 245, 75, 245));
        fiberIntersectionPen.setWidthF(1.25);
        fiberIntersectionPen.setCapStyle(Qt::FlatCap);
        _fastCurrentCutOverlayItems.fiberIntersections = new QGraphicsPathItem();
        _fastCurrentCutOverlayItems.fiberIntersections->setPen(fiberIntersectionPen);
        _fastCurrentCutOverlayItems.fiberIntersections->setBrush(Qt::NoBrush);
        _fastCurrentCutOverlayItems.fiberIntersections->setZValue(168.0);

        QPen linkCandidateFiberIntersectionPen(QColor(60, 235, 120, 245));
        linkCandidateFiberIntersectionPen.setWidthF(1.75);
        linkCandidateFiberIntersectionPen.setCapStyle(Qt::FlatCap);
        _fastCurrentCutOverlayItems.linkCandidateFiberIntersections = new QGraphicsPathItem();
        _fastCurrentCutOverlayItems.linkCandidateFiberIntersections->setPen(
            linkCandidateFiberIntersectionPen);
        _fastCurrentCutOverlayItems.linkCandidateFiberIntersections->setBrush(Qt::NoBrush);
        _fastCurrentCutOverlayItems.linkCandidateFiberIntersections->setZValue(168.5);
        _fastCurrentCutOverlayItems.constraintCrossings = new QGraphicsPathItem();
        _fastCurrentCutOverlayItems.constraintCrossings->setPen(fiberIntersectionPen);
        _fastCurrentCutOverlayItems.constraintCrossings->setBrush(Qt::NoBrush);
        _fastCurrentCutOverlayItems.constraintCrossings->setZValue(168.6);
        QPen markedConstraintCrossingPen(vc3d::line_annotation::approvalMarkedColor());
        markedConstraintCrossingPen.setWidthF(2.5);
        _fastCurrentCutOverlayItems.markedConstraintCrossings = new QGraphicsPathItem();
        _fastCurrentCutOverlayItems.markedConstraintCrossings->setPen(markedConstraintCrossingPen);
        _fastCurrentCutOverlayItems.markedConstraintCrossings->setBrush(Qt::NoBrush);
        _fastCurrentCutOverlayItems.markedConstraintCrossings->setZValue(168.7);

        // Linked-fiber X markers and their connectors, one item per link
        // state so each wears its control point's colour.
        for (size_t state = 0; state < FastCurrentCutOverlayItems::kLinkStateCount; ++state) {
            const bool pending = linkStatePending(state);
            const bool sameHv = linkStateSameHv(state);
            QPen branchLinkFiberIntersectionPen(
                vc3d::line_annotation::generatedLinkStateColor(pending, sameHv, 245));
            branchLinkFiberIntersectionPen.setWidthF(1.75);
            branchLinkFiberIntersectionPen.setCapStyle(Qt::FlatCap);
            auto* xItem = new QGraphicsPathItem();
            xItem->setPen(branchLinkFiberIntersectionPen);
            xItem->setBrush(Qt::NoBrush);
            // Pending glyphs keep drawing over approved ones where they overlap.
            xItem->setZValue(pending ? 168.3 : 168.25);
            _fastCurrentCutOverlayItems.branchLinkFiberIntersections[state] = xItem;

            QPen fiberIntersectionConnectorPen(
                vc3d::line_annotation::generatedLinkStateColor(pending, sameHv, 225));
            fiberIntersectionConnectorPen.setWidthF(1.4);
            auto* connectorItem = new QGraphicsPathItem();
            connectorItem->setPen(fiberIntersectionConnectorPen);
            connectorItem->setBrush(Qt::NoBrush);
            connectorItem->setZValue(164.0);
            _fastCurrentCutOverlayItems.fiberIntersectionConnectors[state] = connectorItem;
        }

        // Hollow dashed rings, deliberately unlike the solid control markers:
        // they sit at a fictional, parallax-shifted spot until they land.
        QPen ghostControlPen(QColor(255, 230, 0));
        ghostControlPen.setWidthF(1.5);
        ghostControlPen.setStyle(Qt::DashLine);
        _fastCurrentCutOverlayItems.ghostControlPointPrev = new QGraphicsPathItem();
        _fastCurrentCutOverlayItems.ghostControlPointPrev->setPen(ghostControlPen);
        _fastCurrentCutOverlayItems.ghostControlPointPrev->setBrush(Qt::NoBrush);
        _fastCurrentCutOverlayItems.ghostControlPointPrev->setZValue(155.0);

        _fastCurrentCutOverlayItems.ghostControlPointNext = new QGraphicsPathItem();
        _fastCurrentCutOverlayItems.ghostControlPointNext->setPen(ghostControlPen);
        _fastCurrentCutOverlayItems.ghostControlPointNext->setBrush(Qt::NoBrush);
        _fastCurrentCutOverlayItems.ghostControlPointNext->setZValue(155.0);

        std::vector<QGraphicsItem*> groupItems{
            _fastCurrentCutOverlayItems.centerPoint,
            _fastCurrentCutOverlayItems.controlPoints,
            _fastCurrentCutOverlayItems.seedPoints,
            _fastCurrentCutOverlayItems.linkCandidatePoints,
            _fastCurrentCutOverlayItems.branchControlPoints,
            _fastCurrentCutOverlayItems.pendingBranchControlPoints,
            _fastCurrentCutOverlayItems.sameHvBranchControlPoints,
            _fastCurrentCutOverlayItems.sameHvPendingBranchControlPoints,
            _fastCurrentCutOverlayItems.autoPendingBranchControlPoints,
            _fastCurrentCutOverlayItems.sameHvAutoPendingBranchControlPoints,
            _fastCurrentCutOverlayItems.kollesisRings,
            _fastCurrentCutOverlayItems.breakRings,
            _fastCurrentCutOverlayItems.fiberIntersections,
            _fastCurrentCutOverlayItems.linkCandidateFiberIntersections,
            _fastCurrentCutOverlayItems.constraintCrossings,
            _fastCurrentCutOverlayItems.markedConstraintCrossings};
        for (auto* item : _fastCurrentCutOverlayItems.branchLinkFiberIntersections) {
            groupItems.push_back(item);
        }
        for (auto* item : _fastCurrentCutOverlayItems.fiberIntersectionConnectors) {
            groupItems.push_back(item);
        }
        groupItems.push_back(_fastCurrentCutOverlayItems.ghostControlPointPrev);
        groupItems.push_back(_fastCurrentCutOverlayItems.ghostControlPointNext);
        viewer->setOverlayGroup(kGeneratedDynamicCurrentCutOverlayKey, std::move(groupItems));
    }

    // During an in-place update, draw from the held pre-update views until this
    // pane's first re-optimized frame lands.
    const GeneratedViews& cutViews =
        _currentCutOverlaySwapPending ? _heldGeneratedViews : _generatedViews;
    const auto& cutIndex =
        _currentCutOverlaySwapPending ? _heldControlIndex : _generatedControlIndex;
    const double cutPosition =
        _currentCutOverlaySwapPending ? _heldLinePosition : _currentLinePosition;

    QPointF centerScenePoint;
    if (_currentCutStraightAheadActive) {
        centerScenePoint = viewer->volumeToScene(
            vc3d::line_annotation::interpolatedGeneratedLinePoint(
                cutViews.linePoints, cutPosition));
    } else {
        centerScenePoint = viewer->surfaceCoordsToScene(0.0f, 0.0f);
    }
    QPainterPath centerPath;
    if (std::isfinite(centerScenePoint.x()) && std::isfinite(centerScenePoint.y())) {
        centerPath.addEllipse(centerScenePoint, 2.5, 2.5);
    }
    _fastCurrentCutOverlayItems.centerPoint->setPath(centerPath);
    // The marker takes the blocked colour where nothing may be placed: inside
    // a gap span or beyond a kollesis termination, judged on the DISPLAYED
    // controls and position (a pending swap shows the held views), like the
    // strip marker and the overview bar do from the dialog's state.
    {
        const auto centerState = vc3d::line_annotation::generatedBlockedLineMarkerState(
            cutViews.controlPoints,
            vc3d::line_annotation::generatedGapLineRanges(cutViews.controlPoints),
            cutPosition);
        QPen centerPen(vc3d::line_annotation::generatedCurrentLineMarkerColor(centerState, 245));
        centerPen.setWidthF(1.5);
        _fastCurrentCutOverlayItems.centerPoint->setPen(centerPen);
        _fastCurrentCutOverlayItems.centerPoint->setBrush(
            QBrush(vc3d::line_annotation::generatedCurrentLineMarkerColor(centerState, 210)));
    }

    QPainterPath controlPath;
    QPainterPath seedPath;
    QPainterPath linkCandidatePath;
    QPainterPath branchControlPath;
    QPainterPath pendingBranchControlPath;
    QPainterPath sameHvBranchControlPath;
    QPainterPath sameHvPendingBranchControlPath;
    QPainterPath autoPendingBranchControlPath;
    QPainterPath sameHvAutoPendingBranchControlPath;
    QPainterPath kollesisRingPath;
    QPainterPath breakRingPath;
    const double lineRadius =
        std::max(0.5, (_viewerManager ? _viewerManager->zScrollSensitivity() : 1.0) * 0.5);
    const double lower = cutPosition - lineRadius;
    const double upper = cutPosition + lineRadius;
    const auto& indices = cutIndex.sortedControlIndices;
    const auto positionForIndex = [&cutViews](size_t controlIndex) {
        return cutViews.controlPoints[controlIndex].linePosition;
    };
    const auto lowerIt = std::lower_bound(
        indices.begin(),
        indices.end(),
        lower,
        [&positionForIndex](size_t controlIndex, double value) {
            return positionForIndex(controlIndex) < value;
        });
    for (auto it = lowerIt; it != indices.end(); ++it) {
        const size_t controlIndex = *it;
        if (controlIndex >= cutViews.controlPoints.size()) {
            continue;
        }
        const auto& control = cutViews.controlPoints[controlIndex];
        if (!std::isfinite(control.linePosition)) {
            continue;
        }
        if (control.linePosition > upper) {
            break;
        }
        if (!finitePoint(control.point)) {
            continue;
        }
        const QPointF scenePoint = viewer->volumeToScene(control.point);
        if (!std::isfinite(scenePoint.x()) || !std::isfinite(scenePoint.y())) {
            continue;
        }
        // Radii and precedence mirror the shared renderer
        // (controlStyleForMarker / addVolumePointMarker): candidates first,
        // then link state, and a kollesis tag as a ring two units wider that
        // replaces the plain fill when the point is unlinked.
        const bool linked = control.hasPendingLinks || control.hasBranches;
        const double baseRadius = linked ? 12.0 : (control.isSeed ? 11.0 : 10.0);
        if (control.isLinkCandidate) {
            const double candidateRadius = control.isSeed ? 11.0 : 10.0;
            if (control.isAdjacentLinkCandidate) {
                linkCandidatePath.addPath(vc3d::line_annotation::generatedTriangleMarkerPath(
                    scenePoint, candidateRadius));
            } else {
                linkCandidatePath.addEllipse(scenePoint, candidateRadius, candidateRadius);
            }
            continue;
        }
        if (control.isKollesisTermination) {
            kollesisRingPath.addEllipse(scenePoint, baseRadius + 2.0, baseRadius + 2.0);
            if (!linked) {
                continue;
            }
        } else if (control.isBreak) {
            // Same ring geometry in the dotted amber pen (a point with both
            // tags, from an edited file, draws as the kollesis termination).
            breakRingPath.addEllipse(scenePoint, baseRadius + 2.0, baseRadius + 2.0);
            if (!linked) {
                continue;
            }
        }
        // An adjacent-winding link is a triangle in the same state colour.
        const auto addLinkedMarker = [&control, &scenePoint](QPainterPath& path) {
            if (control.hasAdjacentLinks) {
                path.addPath(
                    vc3d::line_annotation::generatedTriangleMarkerPath(scenePoint, 12.0));
            } else {
                path.addEllipse(scenePoint, 12.0, 12.0);
            }
        };
        if (control.hasPendingLinks) {
            // The automatic palette for an automatic pending point (the
            // shared rule, automaticLinkMarker); tagged or not, the tag ring
            // goes over it like over any linked marker.
            const bool automatic = vc3d::line_annotation::automaticLinkMarker(
                true, control.hasAutoPendingLinks);
            if (automatic) {
                addLinkedMarker(control.hasSameHvPendingLinks ? sameHvAutoPendingBranchControlPath
                                                              : autoPendingBranchControlPath);
            } else {
                addLinkedMarker(control.hasSameHvPendingLinks ? sameHvPendingBranchControlPath
                                                              : pendingBranchControlPath);
            }
        } else if (control.hasBranches) {
            addLinkedMarker(control.hasSameHvBranches ? sameHvBranchControlPath
                                                      : branchControlPath);
        } else if (control.isSeed) {
            seedPath.addEllipse(scenePoint, 11.0, 11.0);
        } else {
            controlPath.addEllipse(scenePoint, 10.0, 10.0);
        }
    }
    _fastCurrentCutOverlayItems.autoPendingBranchControlPoints->setPath(
        autoPendingBranchControlPath);
    _fastCurrentCutOverlayItems.sameHvAutoPendingBranchControlPoints->setPath(
        sameHvAutoPendingBranchControlPath);
    _fastCurrentCutOverlayItems.controlPoints->setPath(controlPath);
    _fastCurrentCutOverlayItems.seedPoints->setPath(seedPath);
    _fastCurrentCutOverlayItems.linkCandidatePoints->setPath(linkCandidatePath);
    _fastCurrentCutOverlayItems.branchControlPoints->setPath(branchControlPath);
    _fastCurrentCutOverlayItems.pendingBranchControlPoints->setPath(pendingBranchControlPath);
    _fastCurrentCutOverlayItems.sameHvBranchControlPoints->setPath(sameHvBranchControlPath);
    _fastCurrentCutOverlayItems.sameHvPendingBranchControlPoints->setPath(
        sameHvPendingBranchControlPath);
    _fastCurrentCutOverlayItems.kollesisRings->setPath(kollesisRingPath);
    _fastCurrentCutOverlayItems.breakRings->setPath(breakRingPath);

    // Parallax ghosts: the nearest control point behind and ahead of the cursor
    // within the visibility distance slide in horizontally from the side they
    // will arrive from and land on the solid marker as their delta hits 0.
    double ghostMaxSceneOffset = 0.0;
    if (auto* ghostView = viewer->graphicsView()) {
        if (auto* ghostViewport = ghostView->viewport();
            ghostViewport && ghostViewport->width() > 0 && ghostViewport->height() > 0) {
            const QRect ghostViewportRect = ghostViewport->rect();
            const QPointF leftScene = ghostView->mapToScene(ghostViewportRect.topLeft());
            const QPointF rightScene = ghostView->mapToScene(ghostViewportRect.topRight());
            if (std::isfinite(leftScene.x()) && std::isfinite(rightScene.x())) {
                ghostMaxSceneOffset = std::abs(rightScene.x() - leftScene.x()) *
                                      kGeneratedGhostMaxOffsetViewportFraction;
            }
        }
    }

    const auto ghostPathForDirection = [&](int direction) {
        QPainterPath ghostPath;
        const auto ghost = vc3d::line_annotation::generatedParallaxGhost(
            cutViews.controlPoints,
            cutIndex,
            cutPosition,
            direction,
            kGeneratedGhostSlideRangeLinePositions,
            kGeneratedGhostVisibilityRadiusMultiplier * lineRadius);
        if (!ghost || ghost->controlIndex >= cutViews.controlPoints.size()) {
            return std::make_pair(ghostPath, 0.0);
        }
        const auto& control = cutViews.controlPoints[ghost->controlIndex];
        if (!finitePoint(control.point)) {
            return std::make_pair(ghostPath, 0.0);
        }
        const QPointF landingScenePoint = viewer->volumeToScene(control.point);
        if (!std::isfinite(landingScenePoint.x()) || !std::isfinite(landingScenePoint.y())) {
            return std::make_pair(ghostPath, 0.0);
        }
        // Higher line position is to the right in the strips; keep that sense here.
        const QPointF ghostScenePoint(
            landingScenePoint.x() + ghost->offsetFraction * ghostMaxSceneOffset,
            landingScenePoint.y());
        ghostPath.addEllipse(ghostScenePoint, kGeneratedGhostRadius, kGeneratedGhostRadius);
        return std::make_pair(ghostPath, ghost->opacity);
    };

    const auto [nextGhostPath, nextGhostOpacity] = ghostPathForDirection(1);
    _fastCurrentCutOverlayItems.ghostControlPointNext->setPath(nextGhostPath);
    _fastCurrentCutOverlayItems.ghostControlPointNext->setOpacity(nextGhostOpacity);

    const auto [prevGhostPath, prevGhostOpacity] = ghostPathForDirection(-1);
    _fastCurrentCutOverlayItems.ghostControlPointPrev->setPath(prevGhostPath);
    _fastCurrentCutOverlayItems.ghostControlPointPrev->setOpacity(prevGhostOpacity);

    QPainterPath fiberIntersectionPath;
    QPainterPath linkCandidateFiberIntersectionPath;
    std::array<QPainterPath, FastCurrentCutOverlayItems::kLinkStateCount> branchLinkFiberIntersectionPaths;
    std::array<QPainterPath, FastCurrentCutOverlayItems::kLinkStateCount> fiberIntersectionConnectorPaths;
    auto* currentCutPlane = cutViews.currentCutSurface.get();
    const std::optional<float> intersectionThreshold =
        (currentCutPlane && !cutViews.fiberIntersections.empty())
            ? vc3d::line_annotation::generatedCrossSliceControlPointDistanceThreshold(viewer)
            : std::nullopt;
    if (intersectionThreshold) {
        constexpr qreal kIntersectionArm = 7.5;
        for (const auto& intersection : cutViews.fiberIntersections) {
            if (!finitePoint(intersection.point)) {
                continue;
            }
            const float distance = currentCutPlane->pointDist(intersection.point);
            if (!std::isfinite(distance) || std::abs(distance) > *intersectionThreshold) {
                continue;
            }
            const QPointF scenePoint = viewer->volumeToScene(intersection.point);
            if (!std::isfinite(scenePoint.x()) || !std::isfinite(scenePoint.y())) {
                continue;
            }
            const size_t linkState = linkStateIndex(intersection.pendingBranchLink,
                                                    intersection.sameHvBranchLink);
            if (intersection.connectorStart && finitePoint(*intersection.connectorStart)) {
                const QPointF connectorScene =
                    viewer->volumeToScene(*intersection.connectorStart);
                if (std::isfinite(connectorScene.x()) && std::isfinite(connectorScene.y())) {
                    fiberIntersectionConnectorPaths[linkState].moveTo(connectorScene);
                    fiberIntersectionConnectorPaths[linkState].lineTo(scenePoint);
                }
            }
            // The link candidate's green keeps precedence on the X.
            QPainterPath& path = intersection.isLinkCandidateFiber
                ? linkCandidateFiberIntersectionPath
                : (intersection.projectedBranchLink
                       ? branchLinkFiberIntersectionPaths[linkState]
                       : fiberIntersectionPath);
            path.moveTo(scenePoint + QPointF(-kIntersectionArm, -kIntersectionArm));
            path.lineTo(scenePoint + QPointF(kIntersectionArm, kIntersectionArm));
            path.moveTo(scenePoint + QPointF(-kIntersectionArm, kIntersectionArm));
            path.lineTo(scenePoint + QPointF(kIntersectionArm, -kIntersectionArm));
        }
    }
    _fastCurrentCutOverlayItems.fiberIntersections->setPath(fiberIntersectionPath);
    _fastCurrentCutOverlayItems.linkCandidateFiberIntersections->setPath(
        linkCandidateFiberIntersectionPath);
    {
        QPainterPath plain, marked;
        for (const auto& crossing : constraintCrossingsNear(viewer, currentCutPlane)) {
            const QPointF scenePoint = viewer->volumeToScene(crossing.point);
            if (!std::isfinite(scenePoint.x()) || !std::isfinite(scenePoint.y())) continue;
            const qreal radius = crossing.marked ? 9.0 : 7.0;
            (crossing.marked ? marked : plain).addEllipse(scenePoint, radius, radius);
        }
        _fastCurrentCutOverlayItems.constraintCrossings->setPath(plain);
        _fastCurrentCutOverlayItems.markedConstraintCrossings->setPath(marked);
    }
    for (size_t state = 0; state < FastCurrentCutOverlayItems::kLinkStateCount; ++state) {
        _fastCurrentCutOverlayItems.branchLinkFiberIntersections[state]->setPath(
            branchLinkFiberIntersectionPaths[state]);
        _fastCurrentCutOverlayItems.fiberIntersectionConnectors[state]->setPath(
            fiberIntersectionConnectorPaths[state]);
    }
}

void LineAnnotationDialog::rebuildGeneratedDynamicOverlays(bool updateCurrentCutOverlay,
                                                           bool updateSpanLabels)
{
    updateGeneratedDynamicOverlaysFast(updateCurrentCutOverlay, updateSpanLabels);
}

void LineAnnotationDialog::rebuildGeneratedOverlays(bool requestSideStripIntersections)
{
    if (_closing) {
        return;
    }
    rebuildGeneratedStaticStripOverlays();
    rebuildGeneratedDynamicOverlays();
    if (requestSideStripIntersections) {
        requestGeneratedSideStripIntersections();
    }
}

cv::Vec3f LineAnnotationDialog::interpolatedLinePoint(double linePosition) const
{
    return vc3d::line_annotation::interpolatedGeneratedLinePoint(_generatedViews.linePoints,
                                                                 linePosition);
}

cv::Vec3f LineAnnotationDialog::interpolatedLineTangent(double linePosition) const
{
    if (_generatedViews.linePoints.size() < 2) {
        return {std::numeric_limits<float>::quiet_NaN(),
                std::numeric_limits<float>::quiet_NaN(),
                std::numeric_limits<float>::quiet_NaN()};
    }
    const double maxPosition = static_cast<double>(_generatedViews.linePoints.size() - 1);
    linePosition = std::clamp(linePosition, 0.0, maxPosition);
    // Share the regular line-view tangent with normal editing.
    cv::Vec3f tangent(vc::fiber_tracer::displayTangentAt(_generatedViews.linePoints, linePosition));
    for (const auto& cp : _generatedViews.controlPoints)
        if (cp.direction && std::abs(cp.linePosition-linePosition)<1e-5) {
            auto axis=cv::Vec3f(*cp.direction);
            tangent=axis;
            break;
        }
    if (cv::norm(tangent) <= 1.0e-6f) {
        return {std::numeric_limits<float>::quiet_NaN(),
                std::numeric_limits<float>::quiet_NaN(),
                std::numeric_limits<float>::quiet_NaN()};
    }
    // One sign for the whole fiber (see generatedDisplayTangentSign): the cut
    // planes are posed from this tangent, so the displayed left/right must not
    // follow the stored point order.
    return normalizedOrNan(tangent) * _displayTangentSign;
}

cv::Vec3f LineAnnotationDialog::interpolatedLineUp(double linePosition, const cv::Vec3f& tangent) const
{
    if (_generatedViews.lineUpVectors.empty()) {
        return {std::numeric_limits<float>::quiet_NaN(),
                std::numeric_limits<float>::quiet_NaN(),
                std::numeric_limits<float>::quiet_NaN()};
    }

    linePosition = std::clamp(linePosition,
                              0.0,
                              static_cast<double>(_generatedViews.lineUpVectors.size() - 1));
    const int lower = static_cast<int>(std::floor(linePosition));
    const int upper = std::min<int>(lower + 1, static_cast<int>(_generatedViews.lineUpVectors.size()) - 1);
    cv::Vec3f lowerUp = _generatedViews.lineUpVectors[static_cast<size_t>(lower)];
    cv::Vec3f upperUp = _generatedViews.lineUpVectors[static_cast<size_t>(upper)];
    if (!finitePoint(lowerUp) || !finitePoint(upperUp) ||
        cv::norm(lowerUp) <= 1.0e-6f ||
        cv::norm(upperUp) <= 1.0e-6f) {
        return {std::numeric_limits<float>::quiet_NaN(),
                std::numeric_limits<float>::quiet_NaN(),
                std::numeric_limits<float>::quiet_NaN()};
    }
    if (lowerUp.dot(upperUp) < 0.0f) {
        upperUp *= -1.0f;
    }

    const float t = static_cast<float>(linePosition - static_cast<double>(lower));
    cv::Vec3f up = lowerUp * (1.0f - t) + upperUp * t;
    up -= tangent * up.dot(tangent);
    if (cv::norm(up) <= 1.0e-6f) {
        return {std::numeric_limits<float>::quiet_NaN(),
                std::numeric_limits<float>::quiet_NaN(),
                std::numeric_limits<float>::quiet_NaN()};
    }
    return normalizedOrNan(up);
}

bool LineAnnotationDialog::updatePlaneSurface(PlaneSurface* plane, double linePosition) const
{
    if (!plane) {
        return false;
    }
    const cv::Vec3f origin = interpolatedLinePoint(linePosition);
    const cv::Vec3f tangent = interpolatedLineTangent(linePosition);
    // The cut's up is the strip's own normal at this line position (the
    // normal of the ribbon the strip views draw), and nothing else: the strip
    // and its cuts are one frame, so they cannot disagree.
    const cv::Vec3f upHint = interpolatedLineUp(linePosition, tangent);
    if (!finitePoint(origin) || !finitePoint(tangent) || !finitePoint(upHint) ||
        cv::norm(tangent) <= 1.0e-6f ||
        cv::norm(upHint) <= 1.0e-6f) {
        return false;
    }
    if (_currentCutManualRotationActive &&
        _generatedViews.currentCutSurface &&
        plane == _generatedViews.currentCutSurface.get()) {
        const auto frame =
            vc3d::line_annotation::generatedCutFrameWithManualRotation(tangent,
                                                                       upHint,
                                                                       _currentCutManualRotation);
        if (!vc3d::line_annotation::generatedCutFrameIsOrthonormal(frame)) {
            return false;
        }
        plane->setFromNormalAndUp(origin, frame.normal, frame.vertical);
    } else {
        plane->setFromNormalAndUp(origin, tangent, upHint);
    }
    return true;
}

bool LineAnnotationDialog::updateSidePlaneSurface(PlaneSurface* plane, double linePosition) const
{
    if (!plane) {
        return false;
    }
    const cv::Vec3f origin = interpolatedLinePoint(linePosition);
    const cv::Vec3f tangent = interpolatedLineTangent(linePosition);
    if (!finitePoint(origin) || !finitePoint(tangent) ||
        cv::norm(tangent) <= 1.0e-6f) {
        return false;
    }
    // The side cut is the current cut's frame rotated a quarter turn: the
    // plane spanned by the line tangent and the strip's normal, viewed with
    // the fiber vertical. A windowed PCA fit of
    // the line was used here before, but its plane tumbles where the fiber's
    // cross-fiber wander is nearly isotropic (no well-defined local fiber
    // plane); the sheet frame is always defined and keeps both cut views
    // consistent. normal = sheetNormal x tangent puts the stored sheet
    // normal on the view's x axis, so the direction shown at the top of the
    // current cut (toward the scroll center) points screen-left.
    const cv::Vec3f sheetNormal = interpolatedLineUp(linePosition, tangent);
    if (!finitePoint(sheetNormal) || cv::norm(sheetNormal) <= 1.0e-6f) {
        return false;
    }
    const cv::Vec3f normal = normalizedOrNan(sheetNormal.cross(tangent));
    if (!finitePoint(normal)) {
        return false;
    }
    plane->setFromNormalAndUp(origin, normal, tangent);
    return true;
}

void LineAnnotationDialog::keyPressEvent(QKeyEvent* event)
{
    if (handleKeyPress(event)) {
        return;
    }
    QMainWindow::keyPressEvent(event);
}

void LineAnnotationDialog::keyReleaseEvent(QKeyEvent* event)
{
    if (handleKeyRelease(event)) {
        return;
    }
    QMainWindow::keyReleaseEvent(event);
}

void LineAnnotationDialog::fitToolbarSpinBoxes()
{
    // Sized for the values these hold in practice, not their 1e6 limits.
    vc3d::spin_box_fit::fitWidth(_fiberWidthSpin, 0.0, 999.99);
    vc3d::spin_box_fit::fitWidth(_controlAngleSpin, -180.0, 180.0);
}

void LineAnnotationDialog::changeEvent(QEvent* event)
{
    QMainWindow::changeEvent(event);
    if (event && (event->type() == QEvent::FontChange || event->type() == QEvent::StyleChange ||
                  event->type() == QEvent::LocaleChange)) {
        fitToolbarSpinBoxes();
    }
    if (event && event->type() == QEvent::ActivationChange && !isActiveWindow()) {
        stopArrowPanForFocusLoss();
    }
}

bool LineAnnotationDialog::event(QEvent* event)
{
    if (event && event->type() == QEvent::WindowDeactivate) {
        stopArrowPanForFocusLoss();
    }
    return QMainWindow::event(event);
}

void LineAnnotationDialog::stopArrowPanForFocusLoss()
{
    cancelCrossSectionDrag(tr("the annotation window lost focus or was deactivated while it was pending"));
    // The key-up goes to whichever window took focus (Alt-Tab mid-hold), and
    // an inactive window must not keep rendering a pan at all: braking into
    // the next target can mean minutes of four-pane rendering at low speeds
    // with sparse control points. Cancel outright, like hideEvent.
    _arrowKeyLeftDown = false;
    _arrowKeyRightDown = false;
    cancelArrowPan();
}

void LineAnnotationDialog::hideEvent(QHideEvent* event)
{
    cancelCrossSectionDrag(tr("the annotation window was hidden while it was pending"));
    QMainWindow::hideEvent(event);
    // Hiding the workspace in place (an embedding tab switch) fires no
    // activation change, and the key-up then goes elsewhere; a pan running in
    // a hidden view is pure waste, so stop it outright.
    _arrowKeyLeftDown = false;
    _arrowKeyRightDown = false;
    cancelArrowPan();
}

void LineAnnotationDialog::resizeEvent(QResizeEvent* event)
{
    QMainWindow::resizeEvent(event);
    updateOptimizationOverlayGeometry();
    updateFiberNameLabel();
}

bool LineAnnotationDialog::toggleCurrentCutFollowFromKeyboard()
{
    if (_currentCutFollowsStripMouse) {
        setCurrentLinePosition(snappedControlPointPosition(_currentLinePosition));
        setCurrentCutFollowsStripMouse(false);
    } else {
        setCurrentCutFollowsStripMouse(true);
    }
    return true;
}

bool LineAnnotationDialog::placeControlPointAtCurrentLinePosition()
{
    // During a blocking (overlay) solve a click cannot reach the panes, but
    // the keys still arrive, so refuse them to match. A passive-badge solve
    // deliberately keeps editing live: the key must place exactly like a
    // click would, so plain busy does not refuse.
    if (!_hasGeneratedViews || !_currentCutViewer || _optimizationInputBlocked ||
        !controlPointPlacementAllowedAt(_currentLinePosition)) {
        return false;
    }
    // The current cut's plane origin, i.e. exactly the blue dot the key aims at.
    const cv::Vec3f volumePoint = interpolatedLinePoint(_currentLinePosition);
    if (!finitePoint(volumePoint)) {
        return false;
    }
    // Unlike a click in the cut pane this leaves hover-follow as the user set it
    // -- the key is meant to be tapped mid-pan, where follow is deliberately
    // paused -- so, like the cross-view drag, it has to stop the pan itself:
    // the placement renumbers the line positions the pan is steering by.
    cancelArrowPan();
    // The key places ON the line, so its point is also the position's anchor.
    const uint64_t token = recordPendingPlacement(volumePoint, _currentLinePosition);
    emit generatedControlPointRequested(_generatedViews.currentCutName,
                                        volumePoint,
                                        _currentLinePosition,
                                        volumePoint);
    retirePendingPlacement(token);
    return true;
}

bool LineAnnotationDialog::handleKeyPress(QKeyEvent* event)
{
    if (!event) {
        return false;
    }
    if (_crossSectionDrag) {
        if (event->key() == Qt::Key_Escape) cancelCrossSectionDrag(tr("Escape was pressed"));
        event->accept();
        return true;
    }
    if (event->key() == Qt::Key_Space && event->modifiers() == Qt::NoModifier) {
        (void)toggleCurrentCutFollowFromKeyboard();
        event->accept();
        return true;
    }
    if (event->key() == Qt::Key_B && event->modifiers() == Qt::NoModifier &&
        !event->isAutoRepeat()) {
        resetGeneratedNormalOffsets();
        event->accept();
        return true;
    }
    // Handled here rather than as a QShortcut so keyboardFocusIsTextEntry() can
    // keep "0" typeable in the menu's spinboxes and the toolbar combos. The
    // keypad variants carry KeypadModifier (numpad / always, numpad 0 with Num
    // Lock on), so mask it out rather than require NoModifier outright.
    if ((event->key() == Qt::Key_Slash || event->key() == Qt::Key_0) &&
        (event->modifiers() & ~Qt::KeypadModifier) == Qt::NoModifier &&
        !event->isAutoRepeat() && !keyboardFocusIsTextEntry()) {
        if (placeControlPointAtCurrentLinePosition()) {
            event->accept();
            return true;
        }
    }
    // Arrows drive the control-point pan here; accepting all four also keeps the
    // viewers' own 64 px arrow panning out of this dialog.
    const bool arrowKey = event->key() == Qt::Key_Left || event->key() == Qt::Key_Right ||
                          event->key() == Qt::Key_Up || event->key() == Qt::Key_Down;
    if (arrowKey && _hasGeneratedViews && !keyboardFocusIsTextEntry()) {
        if (event->modifiers() == Qt::NoModifier) {
            switch (event->key()) {
            case Qt::Key_Left:
            case Qt::Key_Right:
                // Auto-repeat is the keyboard's own hold; the integrator already has one.
                if (!event->isAutoRepeat()) {
                    (event->key() == Qt::Key_Left ? _arrowKeyLeftDown
                                                  : _arrowKeyRightDown) = true;
                    startArrowPan(event->key() == Qt::Key_Left ? -1 : 1);
                }
                event->accept();
                return true;
            case Qt::Key_Up:
            case Qt::Key_Down:
                adjustArrowPanCruiseSpeed(
                    event->key() == Qt::Key_Up
                        ? vc3d::line_annotation::kGeneratedArrowPanSpeedStep
                        : 1.0 / vc3d::line_annotation::kGeneratedArrowPanSpeedStep);
                event->accept();
                return true;
            default:
                break;
            }
        } else if (_arrowPanDirection != 0) {
            // A modifier picked up mid-gesture must not leak arrow repeats to
            // the viewers' own panning while the keyboard pan owns the keys.
            event->accept();
            return true;
        }
    }
    if (_viewerManager &&
        event->modifiers() == vc3d::keybinds::keypress::SliceStepDecrease.modifiers) {
        if (event->key() == vc3d::keybinds::keypress::SliceStepDecrease.key) {
            _viewerManager->setZScrollSensitivity(_viewerManager->zScrollSensitivity() - 0.1);
            event->accept();
            return true;
        }
        if (event->key() == vc3d::keybinds::keypress::SliceStepIncrease.key) {
            _viewerManager->setZScrollSensitivity(_viewerManager->zScrollSensitivity() + 0.1);
            event->accept();
            return true;
        }
    }
    if (event->key() == Qt::Key_Escape) {
        close();
        event->accept();
        return true;
    }
    return false;
}

bool LineAnnotationDialog::handleKeyRelease(QKeyEvent* event)
{
    if (!event || !_hasGeneratedViews) {
        return false;
    }
    if (_crossSectionDrag && event->key() == Qt::Key_Shift && !event->isAutoRepeat()) {
        Logger()->info("Line annotation cross drag: Shift key-up received; mouse still down {}", _crossSectionDrag->mouseDown);
        // If the mouse is still down, its release will finish the last stroke.
        if (!_crossSectionDrag->mouseDown) finishCrossSectionDrag();
        event->accept();
        return true;
    }
    if (event->key() != Qt::Key_Left && event->key() != Qt::Key_Right) {
        return false;
    }
    const int direction = (event->key() == Qt::Key_Left) ? -1 : 1;
    if (!event->isAutoRepeat()) {
        (direction < 0 ? _arrowKeyLeftDown : _arrowKeyRightDown) = false;
    }
    // The release that ends an active hold must be honored even when focus
    // moved into a text widget mid-gesture; otherwise the hold is stranded and
    // the pan cruises on to the boundary.
    const bool endsActiveHold = (_arrowPanDirection == direction) && _arrowPanKeyHeld;
    if (!endsActiveHold && keyboardFocusIsTextEntry()) {
        return false;
    }
    // Auto-repeat delivers a release before every repeated press; only the real
    // key-up ends the hold. Modifiers are not checked here: a modifier picked up
    // mid-gesture must not strand the pan in its held state.
    if (!event->isAutoRepeat()) {
        releaseArrowPanKey(direction);
        // Hand the pan back to the other horizontal key if it is still held
        // (hold Right, tap Left to peek back, keep holding Right). Only when
        // this release ended a live hold or the pan finished by landing - a
        // bare physical flag must not revive a pan that space or an edit
        // already cancelled - and never while a text widget owns the keyboard.
        const bool otherStillDown = (direction < 0) ? _arrowKeyRightDown : _arrowKeyLeftDown;
        const bool panEndedNaturally = (_arrowPanDirection == 0) && _arrowPanEndedByLanding;
        if ((endsActiveHold || panEndedNaturally) && otherStillDown &&
            !keyboardFocusIsTextEntry()) {
            startArrowPan(-direction);
        }
    }
    event->accept();
    return true;
}

void LineAnnotationDialog::cancelCrossSectionDrag(const QString& discardedBecause)
{
    cancelDirectionDrag();
    const bool wasDragging = _crossSectionDrag.has_value();
    // A stroke the user made (committed to the preview, or still held) that
    // is thrown away is said, with the reason.
    if (wasDragging && !discardedBecause.isEmpty() &&
        (_crossSectionDrag->changed || (_crossSectionDrag->mouseDown && _crossSectionDrag->moved))) {
        Logger()->warn("Line annotation cross drag: discarded ({}); changed {} normalChanged {} mouseDown {}",
                       discardedBecause.toStdString(), _crossSectionDrag->changed, _crossSectionDrag->normalChanged,
                       _crossSectionDrag->mouseDown);
        emit editGestureRefused(tr("The Shift-drag in the cross view"), tr("the pending drag was discarded because %1").arg(discardedBecause));
    }
    if (_crossSectionCommitPoll) _crossSectionCommitPoll->stop();
    _crossSectionDrag.reset();
    if (auto* item = dynamic_cast<QGraphicsPathItem*>(_crossSectionDragPreview.data()))
        item->hide();
    if (wasDragging && _currentCutViewer && _currentCutViewer->graphicsView()) {
        auto* viewport = _currentCutViewer->graphicsView()->viewport();
        if (QWidget::mouseGrabber() == viewport) viewport->releaseMouse();
    }
    if (wasDragging) {
        // Cancellation also runs during surface/scene replacement. Restore
        // guides after that finishes, when their cached item refs are current.
        QTimer::singleShot(0, this, [this] { updateFiberDisplayControlsAndGuides(); });
    }
}

void LineAnnotationDialog::reportUnreceivedEditCommit(const QString& gesture, const QMetaMethod& commitSignal)
{
    if (_editCommitReceived) return;
    const bool connected = isSignalConnected(commitSignal);
    Logger()->warn("Line annotation: {} was committed but not received ({})", gesture.toStdString(),
                   connected ? "the receiver did not acknowledge it" : "nothing is connected to the commit");
    emit editGestureRefused(gesture, connected
        ? tr("it was committed, but its receiver did not take it over")
        : tr("it was committed, but nothing is connected to receive it (the window is not set up for editing)"));
}

void LineAnnotationDialog::finishCrossSectionDrag()
{
    if (!_crossSectionDrag) return;
    const auto edit = *_crossSectionDrag;
    Logger()->info("Line annotation cross drag: commit; changed {} normalChanged {} handle {} width {} line position {}",
                   edit.changed, edit.normalChanged, edit.handle, edit.width, edit.linePosition);
    cancelCrossSectionDrag();
    if (!edit.changed)
        emit editGestureRefused(tr("The Shift-drag in the cross view"), tr("no stroke of it changed the cross-section (the mouse did not move, or every stroke was discarded)"));
    if (edit.changed) {
        const uint64_t token = recordPendingPlacement(cv::Vec3f(edit.center), edit.linePosition);
        _editCommitReceived = false;
        emit crossSectionDragFinished(_generatedViews.currentCutName, cv::Vec3f(edit.center),
            edit.linePosition, cv::Vec3f(edit.lineAnchor), cv::Vec3f(edit.normal), edit.normalChanged);
        retirePendingPlacement(token);
        reportUnreceivedEditCommit(tr("The Shift-drag in the cross view"),
                                   QMetaMethod::fromSignal(&LineAnnotationDialog::crossSectionDragFinished));
    }
}

void LineAnnotationDialog::cancelDirectionDrag()
{
    if (_directionDrag && _directionDrag->viewer && _directionDrag->viewer->graphicsView()) {
        auto* viewport=_directionDrag->viewer->graphicsView()->viewport();
        if (QWidget::mouseGrabber()==viewport) viewport->releaseMouse();
    }
    _directionDrag.reset();
    if (auto* item=dynamic_cast<QGraphicsPathItem*>(_directionPreview.data())) item->hide();
}

bool LineAnnotationDialog::handleDirectionDragEvent(QObject* watched, QEvent* event)
{
    if (_directionDrag && event->type()==QEvent::KeyPress &&
        static_cast<QKeyEvent*>(event)->key()==Qt::Key_Escape) {
        cancelDirectionDrag(); return true;
    }
    if (event->type()!=QEvent::MouseButtonPress && event->type()!=QEvent::MouseMove &&
        event->type()!=QEvent::MouseButtonRelease && event->type()!=QEvent::Wheel) return false;
    CChunkedVolumeViewer* viewer=nullptr;
    size_t strip=0;
    for (;strip<_stripViewers.size();++strip) {
        auto* candidate=_stripViewers[strip].data();
        if (candidate && candidate->graphicsView() &&
            watched==candidate->graphicsView()->viewport()) { viewer=candidate; break; }
    }
    if (!viewer || strip>1) return false;
    if (event->type()==QEvent::Wheel) return _directionDrag.has_value();
    auto* mouse=static_cast<QMouseEvent*>(event);
    auto* view=viewer->graphicsView();
    const QPointF scene=view->mapToScene(mouse->pos());
    if (event->type()==QEvent::MouseButtonPress) {
        if (mouse->button()!=Qt::LeftButton || mouse->modifiers()!=Qt::ShiftModifier) return false;
        // A read-only window has none of its edit signals connected.
        if (_readOnly) {
            emit editGestureRefused(tr("The direction drag in the strip"),
                                    _approvalMode
                                        ? tr("the approval window changes normals only, never the fiber's geometry")
                                        : tr("this fiber is open read only; click \"Enable editing\" first (or check "
                                             "\"Open fibers editable\" in the menu)"));
            return true;
        }
        if (_optimizationInputBlocked || !_hasGeneratedViews) return true;
        auto surface=strip==0 ? _generatedViews.lineSurface : _generatedViews.lineSideSlice;
        if (!surface) return true;
        const auto uv=viewer->sceneToSurfaceCoords(scene);
        const GeneratedOverlay::ControlPointMarker* chosen=nullptr;
        cv::Vec2d chosenUV;
        double best=vc::lasagna::kLineViewAlongSamplingDistanceBaseVoxels;
        for (const auto& cp : _generatedViews.controlPoints) {
            // The column the marker is drawn at (shared with the markers and
            // hover zones): a provisional control's own index may index the
            // controller's line, not this strip.
            const auto cpUV=surface->gridToSurface({
                vc3d::line_annotation::generatedStripControlGridColumn(cp, _generatedViews.stripPositionMap),
                double(std::as_const(*surface).rawPointsPtr()->rows/2)});
            const double distance=cv::norm(cpUV-cv::Vec2d(uv));
            if (distance<=best) { best=distance; chosen=&cp; chosenUV=cpUV; }
        }
        GeneratedOverlay::ControlPointMarker inserted;
        const bool createControl = !chosen;
        if (createControl) {
            chosenUV=cv::Vec2d(uv);
            const auto grid=surface->surfaceToGrid(chosenUV);
            if (grid[0]<0 || grid[0]>std::as_const(*surface).rawPointsPtr()->cols-1 ||
                grid[1]<0 || grid[1]>std::as_const(*surface).rawPointsPtr()->rows-1) return true;
            inserted.linePosition=_generatedViews.stripPositionMap.stripGridColumnToOriginalPosition(grid[0]);
            if (!controlPointPlacementAllowedAt(inserted.linePosition)) return true;
            const cv::Vec2f sampleGrid(grid);
            cv::Vec3f position;
            surface->pointSurface()->pointsAt(sampleGrid.val, 1, position.val, nullptr);
            inserted.point=position;
            if (!std::isfinite(cv::norm(inserted.point))) return true;
            chosen=&inserted;
        }
        cancelDirectionDrag(); cancelArrowPan();
        DirectionDrag drag;
        drag.viewer=viewer; drag.controlIndex=chosen->controlIndex;
        drag.createControl=createControl;
        drag.linePosition=chosen->linePosition;
        drag.point=chosen->point;
        // On the displayed line (the control's own index may not index it).
        const double shownPosition = vc3d::line_annotation::generatedShownLinePosition(*chosen);
        drag.lineAnchor=interpolatedLinePoint(shownPosition);
        drag.pressPixel=mouse->pos();
        drag.surfaceOrigin=cv::Vec2f(chosenUV);
        drag.origin=viewer->surfaceCoordsToScene(float(chosenUV[0]),float(chosenUV[1]));
        const auto frame=vc3d::line_annotation::generatedStripFrame(surface.get(),chosenUV);
        if (!frame) return true;
        drag.normal=frame->normal; drag.across=frame->across; drag.along=frame->along;
        drag.axis=chosen->direction.value_or(vc::fiber_tracer::displayTangentAt(
            _generatedViews.linePoints,shownPosition));
        _directionDrag=drag;
        viewer->clearOverlayGroup("fiber-direction-drag");
        auto* item=new CrossSectionDragPreview;
        QPen pen(QColor(0,245,255)); pen.setCosmetic(true); pen.setWidthF(1.5);
        item->setPen(pen); item->setZValue(170); item->setAcceptedMouseButtons(Qt::NoButton);
        viewer->setOverlayGroup("fiber-direction-drag",{item}); _directionPreview=item;
        view->setFocus(Qt::MouseFocusReason); view->viewport()->grabMouse();
    }
    if (!_directionDrag || _directionDrag->viewer!=viewer) return false;
    if (event->type()==QEvent::MouseButtonRelease && mouse->button()!=Qt::LeftButton) return true;
    auto& drag=*_directionDrag;
    drag.moved=drag.moved || (mouse->pos()-drag.pressPixel).manhattanLength()>3;
    const auto delta=viewer->sceneToSurfaceCoords(scene)-drag.surfaceOrigin;
    drag.result=vc::fiber_tracer::editControlDirection(drag.axis,drag.normal,
        drag.along*delta[0]+drag.across*delta[1],drag.along);
    if (auto* item=dynamic_cast<QGraphicsPathItem*>(_directionPreview.data())) {
        QPainterPath path; path.moveTo(drag.origin); path.lineTo(scene);
        item->setPath(path); item->setVisible(drag.result.has_value());
    }
    if (event->type()==QEvent::MouseButtonRelease) {
        const auto result=drag.moved ? drag.result : std::nullopt; const auto index=drag.controlIndex;
        const auto completed=drag;
        cancelDirectionDrag();
        if (result) {
            _editCommitReceived = false;
            if (completed.createControl) {
                const uint64_t token = recordPendingPlacement(completed.point, completed.linePosition);
                emit controlDirectionCreated(completed.point, completed.linePosition,
                                             completed.lineAnchor, cv::Vec3f(*result));
                retirePendingPlacement(token);
                reportUnreceivedEditCommit(tr("The direction drag in the strip"),
                                           QMetaMethod::fromSignal(&LineAnnotationDialog::controlDirectionCreated));
            } else {
                emit controlDirectionChanged(index,cv::Vec3f(*result));
                reportUnreceivedEditCommit(tr("The direction drag in the strip"),
                                           QMetaMethod::fromSignal(&LineAnnotationDialog::controlDirectionChanged));
            }
        }
    }
    return true;
}

bool LineAnnotationDialog::handleCrossSectionDragEvent(QObject* watched, QEvent* event)
{
    if (_crossSectionDrag && event->type() == QEvent::KeyPress) {
        return handleKeyPress(static_cast<QKeyEvent*>(event));
    }
    // Do not dereference viewers on destruction/layout events: Qt delivers
    // those while the derived viewer is already being torn down.
    if (event->type() != QEvent::MouseButtonPress && event->type() != QEvent::MouseMove &&
        event->type() != QEvent::MouseButtonRelease && event->type() != QEvent::Wheel) return false;
    auto* viewer = _currentCutViewer.data();
    if (!viewer || !viewer->graphicsView() || watched != viewer->graphicsView()->viewport()) return false;
    auto* view = viewer->graphicsView();
    if (_crossSectionDrag && event->type() == QEvent::Wheel) return true;
    if (event->type() != QEvent::MouseButtonPress && event->type() != QEvent::MouseMove &&
        event->type() != QEvent::MouseButtonRelease) return false;
    auto* mouse = static_cast<QMouseEvent*>(event);
    const QPointF scene = view->mapToScene(mouse->pos());
    if (event->type() == QEvent::MouseButtonPress) {
        if (_crossSectionDrag && _crossSectionDrag->mouseDown) return true;
        if (mouse->button() != Qt::LeftButton || mouse->modifiers() != Qt::ShiftModifier)
            return _crossSectionDrag.has_value();
        // A read-only window has none of its edit signals connected: the
        // gesture would preview and then go nowhere.
        if (_readOnly && !_approvalMode) {
            emit editGestureRefused(tr("The Shift-drag in the cross view"), tr("this fiber is open read only; click \"Enable editing\" first (or check "
                                            "\"Open fibers editable\" in the menu)"));
            return true;
        }
        if (!_hasGeneratedViews || _optimizationInputBlocked ||
            !controlPointPlacementAllowedAt(_currentLinePosition) || !_generatedViews.currentCutSurface) {
            emit editGestureRefused(tr("The Shift-drag in the cross view"), 
                !_hasGeneratedViews ? tr("the views are not built yet")
                : _optimizationInputBlocked ? tr("input is blocked while the line is being optimized")
                : !_generatedViews.currentCutSurface ? tr("there is no cross-section plane at this position")
                : tr("no control point may be placed at line position %1 (beyond a kollesis termination, inside a "
                     "gap, or further than the extrapolation distance from every control point)").arg(_currentLinePosition));
            return true;
        }
        cancelArrowPan();
        CrossSectionDrag drag = _crossSectionDrag.value_or(CrossSectionDrag{});
        _lineUpdatePending = false;
        if (_lineUpdateTimer) _lineUpdateTimer->stop();
        drag.pressScene = scene;
        drag.moved = false;
        drag.mouseDown = true;
        if (!_crossSectionDrag) {
            drag.center = interpolatedLinePoint(_currentLinePosition);
            drag.lineAnchor = drag.center;
            drag.axis = _generatedViews.currentCutSurface->basisX();
            drag.normal = _generatedViews.currentCutSurface->basisY();
            drag.planeNormal = _generatedViews.currentCutSurface->normal({0, 0, 0});
            drag.width = _generatedViews.fiberWidth;
            drag.linePosition = _currentLinePosition;
        }
        const QPointF zero = viewer->surfaceCoordsToScene(0, 0);
        const QPointF x = viewer->surfaceCoordsToScene(1, 0) - zero;
        const QPointF y = viewer->surfaceCoordsToScene(0, 1) - zero;
        bool invertible = false;
        const auto inverse = QTransform(x.x(), x.y(), y.x(), y.y(), 0, 0).inverted(&invertible);
        if (!invertible) { emit editGestureRefused(tr("The Shift-drag in the cross view"), tr("the cross view's scene transform cannot be inverted")); return true; }
        // The image plane stays fixed between strokes, even though the preview
        // axis/normal have rotated. Convert the mouse with that original plane.
        const cv::Vec3d planeX = _generatedViews.currentCutSurface->basisX();
        const cv::Vec3d planeY = _generatedViews.currentCutSurface->basisY();
        drag.sceneX = planeX * inverse.m11() + planeY * inverse.m12();
        drag.sceneY = planeX * inverse.m21() + planeY * inverse.m22();
        if (!std::isfinite(cv::norm(drag.center)) || !std::isfinite(cv::norm(drag.sceneX)) ||
            !std::isfinite(cv::norm(drag.sceneY))) {
            emit editGestureRefused(tr("The Shift-drag in the cross view"), tr("the line point or the cross-section plane at this position is not finite"));
            return true;
        }
        double best = std::numeric_limits<double>::infinity();
        // The approval window turns the normal only: the centre is no handle.
        // Without a shown width there are no edges either: the drag then
        // turns a line through the line point (handle 2).
        for (int handle : {0, -1, 1}) {
            if (handle && drag.width <= 0) continue;
            if (!handle && _approvalMode && drag.width > 0) continue;
            const cv::Vec3d point = drag.center + drag.axis * (handle * drag.width / 2);
            const QPointF screen = view->viewportTransform().map(viewer->volumeToScene(cv::Vec3f(point)));
            const QPointF distance = screen - mouse->position();
            const double squared = distance.x() * distance.x() + distance.y() * distance.y();
            if (squared < best) {
                best = squared;
                drag.handle = handle;
                drag.edgeScene = viewer->volumeToScene(cv::Vec3f(point));
            }
        }
        if (_approvalMode && drag.width <= 0) drag.handle = 2;
        Logger()->info("Line annotation cross drag: stroke started; handle {} (0 centre, -1/+1 edges, 2 free line) width {} line position {}",
                       drag.handle, drag.width, drag.linePosition);
        _crossSectionDrag = drag;
        updateFiberDisplayControlsAndGuides();
        view->setFocus(Qt::MouseFocusReason);
        view->viewport()->grabMouse();
    }
    if (!_crossSectionDrag) return false;
    if (!_crossSectionDrag->mouseDown) return true;
    if (event->type() == QEvent::MouseButtonRelease && mouse->button() != Qt::LeftButton) return true;
    auto& drag = *_crossSectionDrag;
    const QPointF movement = scene - drag.pressScene;
    if (std::hypot(movement.x(), movement.y()) > 1e-6) drag.moved = true;
    const QPointF offset = scene - (drag.handle ? drag.edgeScene : drag.pressScene);
    auto result = vc::fiber_tracer::dragFiberWidth(drag.center, drag.normal, drag.axis,
        drag.planeNormal, drag.width, drag.handle, drag.sceneX * offset.x() + drag.sceneY * offset.y());
    if (drag.handle == 2) {
        // The line through the line point and the mouse is the fiber's axis
        // across; the normal is perpendicular to it in the cut plane. Both
        // keep the side they had, so a drag never turns the normal over.
        result.reset();
        const QPointF fromCentre = scene - viewer->volumeToScene(cv::Vec3f(drag.center));
        const cv::Vec3d direction = drag.sceneX * fromCentre.x() + drag.sceneY * fromCentre.y();
        const double length = cv::norm(direction);
        if (length > 1e-9 && std::isfinite(length)) {
            cv::Vec3d axis = direction / length;
            if (axis.dot(drag.axis) < 0) axis = -axis;
            cv::Vec3d normal = drag.planeNormal.cross(axis);
            const double normalLength = cv::norm(normal);
            if (normalLength > 1e-9) {
                normal /= normalLength;
                if (normal.dot(drag.normal) < 0) normal = -normal;
                result = vc::fiber_tracer::FiberWidthDragResult{drag.center, normal, axis, 0.0};
            }
        }
    }
    // The approval window turns the normal about the line point: the centre
    // and the width stay as they are.
    if (result && _approvalMode) {
        result->center = drag.center;
        result->width = drag.width;
    }
    if (event->type() == QEvent::MouseButtonRelease) {
        Logger()->info("Line annotation cross drag: stroke released; handle {} width {} moved {} applied {} shift still held {}",
                       drag.handle, drag.width, drag.moved, bool(result), mouse->modifiers().testFlag(Qt::ShiftModifier));
        if (!result && drag.moved)
            emit editGestureRefused(tr("The Shift-drag in the cross view"), drag.handle != 0
                ? tr("this stroke gives no direction (the dragged edge was dropped on the opposite edge); it was discarded")
                : tr("this stroke could not be applied to the cross-section; it was discarded"));
        if (result && drag.moved) {
            drag.center = result->center;
            drag.normal = result->normal;
            drag.axis = result->edgeAxis;
            drag.changed = true;
            drag.normalChanged = drag.normalChanged || drag.handle != 0;  // also the free line (2)
        }
        drag.mouseDown = false;
        if (QWidget::mouseGrabber() == view->viewport()) view->viewport()->releaseMouse();
        if (!mouse->modifiers().testFlag(Qt::ShiftModifier)) finishCrossSectionDrag();
        else {
            drawCrossSectionDragPreview({drag.center, drag.normal, drag.axis, drag.width});
            // Shift is still held: the key-up commits. It can be delivered
            // to another widget, so the keyboard itself is watched as well.
            if (!_crossSectionCommitPoll) {
                _crossSectionCommitPoll = new QTimer(this);
                _crossSectionCommitPoll->setInterval(100);
                connect(_crossSectionCommitPoll, &QTimer::timeout, this, [this] {
                    if (!_crossSectionDrag || _crossSectionDrag->mouseDown) return;
                    if (QGuiApplication::queryKeyboardModifiers().testFlag(Qt::ShiftModifier)) return;
                    auto* focus = QApplication::focusWidget();
                    Logger()->warn("Line annotation cross drag: Shift is up but its key-up did not reach the annotation window "
                                   "(focus widget: {} '{}'); committing the pending drag",
                                   focus ? focus->metaObject()->className() : "none",
                                   focus ? focus->objectName().toStdString() : std::string());
                    finishCrossSectionDrag();
                });
            }
            _crossSectionCommitPoll->start();
        }
        return true;
    }
    if (!result) {
        if (auto* item = dynamic_cast<QGraphicsPathItem*>(_crossSectionDragPreview.data())) item->hide();
        return true;
    }
    drawCrossSectionDragPreview(*result);
    return true;
}

void LineAnnotationDialog::drawCrossSectionDragPreview(const vc::fiber_tracer::FiberWidthDragResult& geometry)
{
    auto* viewer = _currentCutViewer.data();
    if (!viewer || !viewer->graphicsView()) return;
    auto* view = viewer->graphicsView();
    const auto* result = &geometry;
    if (!_crossSectionDragPreview) {
        auto* item = new CrossSectionDragPreview;
        QPen pen(QColor(0, 245, 255));
        pen.setCosmetic(true);
        pen.setWidthF(1.5);
        item->setPen(pen);
        item->setZValue(160);
        item->setAcceptedMouseButtons(Qt::NoButton);
        viewer->setOverlayGroup("fiber-cross-drag", {item});
        _crossSectionDragPreview = item;
    }
    QPainterPath path;
    const double radius = 4.0 / std::max(1e-6, std::hypot(
        view->viewportTransform().m11(), view->viewportTransform().m12()));
    const QPointF left = viewer->volumeToScene(cv::Vec3f(result->center - result->edgeAxis * (result->width / 2)));
    const QPointF right = viewer->volumeToScene(cv::Vec3f(result->center + result->edgeAxis * (result->width / 2)));
    if (!(result->width > 0)) {
        // No width: one line across the whole view at the angle, no handles.
        const QPointF centre = viewer->volumeToScene(cv::Vec3f(result->center));
        const QPointF along = viewer->volumeToScene(cv::Vec3f(result->center + result->edgeAxis)) - centre;
        const double unit = std::hypot(along.x(), along.y());
        const QRectF visible = view->mapToScene(view->viewport()->rect()).boundingRect();
        if (unit > 1e-12) {
            const QPointF reach = along * (std::hypot(visible.width(), visible.height()) / unit);
            path.moveTo(centre - reach); path.lineTo(centre + reach);
        }
        path.addEllipse(centre, radius, radius);
    } else {
        path.moveTo(left); path.lineTo(right);
        for (const auto& point : {left, viewer->volumeToScene(cv::Vec3f(result->center)), right})
            path.addEllipse(point, radius, radius);
    }
    if (result->width > 0 && _showFiberWidthAction->isChecked()) {
        const QPointF center = viewer->volumeToScene(cv::Vec3f(result->center));
        const QPointF normal = viewer->volumeToScene(cv::Vec3f(result->center + result->normal)) - center;
        const auto camera = view->viewportTransform();
        const QPointF pixelNormal = camera.map(normal) - camera.map(QPointF{});
        const double pixelsPerUnit = std::hypot(pixelNormal.x(), pixelNormal.y());
        if (pixelsPerUnit > 1e-9) {
            const QPointF halfTick = normal * (6.0 / pixelsPerUnit);
            for (double edgeOffset : vc::fiber_tracer::fiberWidthEdgeOffsets(
                     result->width, _generatedViews.fiberWidthGapFraction)) {
                const QPointF edge = left + (right - left) * (0.5 + edgeOffset / result->width);
                path.moveTo(edge - halfTick);
                path.lineTo(edge + halfTick);
            }
        }
    }
    auto* item = dynamic_cast<QGraphicsPathItem*>(_crossSectionDragPreview.data());
    item->setPath(path);
    item->show();
}

bool LineAnnotationDialog::eventFilter(QObject* watched, QEvent* event)
{
    if (event->type() == QEvent::MouseMove) {
        // Recorded before the drag handlers below, which consume the moves
        // of a direction or cross-section drag; the hover's own update comes
        // from the viewer's move signal, this only keeps the position fresh
        // for the refresh after a rebuild. Enter events are deliberately not
        // used: a popup's close synthesizes one from a cached position on
        // Wayland, so only a real move brings the glow back after a menu.
        for (size_t i = 0; i < _stripViewers.size() && i < _stripHoverLocalPos.size(); ++i) {
            auto* viewer = _stripViewers[i].data();
            auto* view = viewer ? viewer->graphicsView() : nullptr;
            if (view && watched == view->viewport()) {
                _stripHoverLocalPos[i] = static_cast<QMouseEvent*>(event)->position().toPoint();
                break;
            }
        }
    }
    if (handleDirectionDragEvent(watched,event)) return true;
    if (handleCrossSectionDragEvent(watched, event)) return true;
    if (watched == _fiberNameLabel && event->type() == QEvent::Resize) {
        updateFiberNameLabel();
    }
    if (_approvalCrossingBar && watched == _approvalCrossingBar->parentWidget() &&
        event->type() == QEvent::Resize) {
        layoutApprovalCrossingBar();
    }
    if (_pauseIndicator && watched == _pauseIndicator->parentWidget() &&
        event->type() == QEvent::Resize) {
        updatePauseIndicator();
    }
    if (_optimizationStatusLabel &&
        watched == _optimizationStatusLabel->parentWidget() &&
        event->type() == QEvent::Resize) {
        updateOptimizationStatusIndicator();
    }
    if (_arrowPanSpeedLabel && watched == _arrowPanSpeedLabel->parentWidget() &&
        event->type() == QEvent::Resize) {
        updateArrowPanSpeedIndicator();
    }
    if (event->type() == QEvent::KeyPress) {
        auto* keyEvent = static_cast<QKeyEvent*>(event);
        if (handleKeyPress(keyEvent)) {
            return true;
        }
    }
    // The dialog is the event filter on every pane widget (viewer, graphics
    // view, viewport, splitters), so the key-up that ends an arrow hold arrives
    // here whichever of them holds focus.
    if (event->type() == QEvent::KeyRelease) {
        auto* keyEvent = static_cast<QKeyEvent*>(event);
        if (handleKeyRelease(keyEvent)) {
            return true;
        }
    }
    return QMainWindow::eventFilter(watched, event);
}

void LineAnnotationDialog::rebuildOverviewBarLayout()
{
    auto* bar = static_cast<LineAnnotationOverviewBar*>(_overviewBar.data());
    if (!bar || !_hasGeneratedViews) {
        return;
    }
    // Dot fractions. Settled geometry (confirmed by the controller: nothing
    // running or pending, controls of the displayed line, none rebased) is
    // adopted as the layout; otherwise the dots keep the known fractions
    // (settled, plus those already given to controls placed since) and only
    // a control seen for the first time is placed, by arc length.
    // (The gate's rules are generatedOverviewAdopts'; see its comment.)
    const bool adopt = vc3d::line_annotation::generatedOverviewAdopts(overviewGateState());
    if (adopt) {
        _overviewSettledLayout = vc3d::line_annotation::generatedOverviewSettledLayout(
            _generatedViews.controlPoints, _generatedViews.linePoints);
        _overviewProvisionalFractions.clear();
        _overviewResolvedArcs.clear();
        // Pending placements are NOT cleared here: a request may be waiting
        // on a confirmation dialog whose nested event loop runs this refresh
        // before the publish arrives. They are consumed by their publish or
        // dropped when the displayed line moves to another revision.
        noteDisplayedLineControls();
    }
    std::vector<vc3d::line_annotation::GeneratedOverviewAnchor> known = _overviewSettledLayout.anchors;
    known.insert(known.end(), _overviewProvisionalFractions.begin(), _overviewProvisionalFractions.end());
    // The current-position marker and clicks live in the dialog's own line
    // space (the line the cut views show), which the published controls may
    // not index during a solve; their mapping comes from the last control
    // set known to index this line, by arc length on that line. A control
    // seen for the first time takes its fraction from this same mapping, so
    // it lands where the marker stood (also when it replaces a control).
    const auto positionAnchors = adopt
        ? _overviewSettledLayout.anchors
        : vc3d::line_annotation::generatedOverviewFrozenAnchors(
              known, _overviewLineSpaceControls, _generatedViews.linePoints);
    const auto dotAnchors = adopt
        ? _overviewSettledLayout.anchors
        : vc3d::line_annotation::generatedOverviewFrozenAnchors(
              known, _generatedViews.controlPoints, _generatedViews.linePoints, &positionAnchors);
    if (!adopt) {
        // A control placed since the geometry settled keeps the fraction it
        // was first given (by identity), whatever later publishes do to its
        // arc length, until the geometry settles.
        for (const auto& anchor : dotAnchors) {
            if (!vc3d::line_annotation::overview_detail::findAnchor(known, anchor.identity, anchor.point)) {
                _overviewProvisionalFractions.push_back(anchor);
                known.push_back(anchor);
            }
        }
    }
    // Dots and span pieces come from the controls in line order and their
    // anchors (same order), so a piece runs exactly from one dot to the next.
    const auto orderedControls =
        vc3d::line_annotation::overview_detail::lineOrderedControls(_generatedViews.controlPoints);
    const auto fractionAt = [&dotAnchors](size_t rank) {
        return rank < dotAnchors.size() ? dotAnchors[rank].fraction
                                        : std::numeric_limits<double>::quiet_NaN();
    };
    std::vector<std::pair<double, double>> gapPieces;
    std::vector<std::pair<double, double>> damagedPieces;
    for (size_t rank = 0; rank + 1 < orderedControls.size(); ++rank) {
        if (orderedControls[rank]->hasGapToNext) {
            gapPieces.emplace_back(fractionAt(rank), fractionAt(rank + 1));
        } else if (orderedControls[rank]->hasDamagedToNext) {
            damagedPieces.emplace_back(fractionAt(rank), fractionAt(rank + 1));
        }
    }
    const auto cumulativeArcLength =
        vc3d::line_annotation::generatedCumulativeArcLength(_generatedViews.linePoints);
    const double totalArcLength = _overviewDisplayedLayout.empty()
        ? (cumulativeArcLength.empty() ? 0.0 : cumulativeArcLength.back())
        : _overviewDisplayedLayout.totalArcLength;
    std::vector<LineAnnotationOverviewBar::ControlDot> dots;
    dots.reserve(orderedControls.size());
    for (size_t rank = 0; rank < orderedControls.size(); ++rank) {
        const auto& control = *orderedControls[rank];
        LineAnnotationOverviewBar::ControlDot dot;
        dot.linePosition = control.linePosition;
        dot.fraction = fractionAt(rank);
        // Same state palette as the cut-view overlays.
        if (control.isLinkCandidate) {
            dot.color = QColor(60, 235, 120);
        } else if (control.hasPendingLinks) {
            dot.color = control.hasSameHvPendingLinks ? QColor(255, 190, 120)
                                                      : QColor(80, 150, 255);
        } else if (control.hasBranches) {
            dot.color = control.hasSameHvBranches ? QColor(255, 140, 0)
                                                  : QColor(210, 95, 255);
        } else {
            dot.color = QColor(255, 230, 0);
        }
        dot.radius = control.isSeed ? 6.0 : 4.5;
        dot.triangle = control.isAdjacentLinkCandidate ||
                       (control.hasAdjacentLinks && !control.isLinkCandidate);
        // Automatic pending point: the automatic palette (the shared rule).
        if (!control.isLinkCandidate && control.hasPendingLinks &&
            vc3d::line_annotation::automaticLinkMarker(true, control.hasAutoPendingLinks)) {
            dot.color = vc3d::line_annotation::generatedLinkStateColor(
                true, control.hasSameHvPendingLinks, 255, true);
        }
        if (control.isKollesisTermination && !control.isLinkCandidate) {
            // As in the cut views: a hollow yellow ring when unlinked, the
            // link fill inside a yellow ring when linked.
            if (!control.hasPendingLinks && !control.hasBranches) {
                dot.color = Qt::transparent;
            }
            dot.edge = vc3d::line_annotation::generatedKollesisTerminationColor(255);
            dot.radius += 1.0;
        } else if (control.isBreak && !control.isLinkCandidate) {
            // The break ring: dotted amber, hollow when unlinked.
            if (!control.hasPendingLinks && !control.hasBranches) {
                dot.color = Qt::transparent;
            }
            dot.edge = vc3d::line_annotation::generatedBreakColor(255);
            dot.dottedEdge = true;
            dot.radius += 1.0;
        }
        dots.push_back(dot);
    }
    // The displayed line ranges, in the same fractions as the current marker.
    LineAnnotationOverviewBar::RangeFractions rangeFractions;
    const auto toFractions = [&](const std::vector<std::pair<double, double>>& ranges) {
        std::vector<std::pair<double, double>> result;
        for (const auto& [first, second] : ranges) {
            const auto fractionOf = [&](double position) {
                return vc3d::line_annotation::generatedOverviewFraction(
                    positionAnchors, vc3d::line_annotation::generatedArcLengthAt(cumulativeArcLength, position),
                    totalArcLength);
            };
            result.emplace_back(fractionOf(first), fractionOf(second));
        }
        return result;
    };
    rangeFractions.dimmed = toFractions(_lineRanges.dimmed);
    rangeFractions.approved = toFractions(_lineRanges.approved);
    rangeFractions.stale = toFractions(_lineRanges.stale);
    bar->setLineData(_generatedViews.linePoints.size(),
                     std::move(dots),
                     std::move(gapPieces),
                     std::move(damagedPieces),
                     positionAnchors,
                     cumulativeArcLength,
                     totalArcLength,
                     std::move(rangeFractions));
}

void LineAnnotationDialog::updateOverviewBar()
{
    syncFibers3D();
    auto* bar = static_cast<LineAnnotationOverviewBar*>(_overviewBar.data());
    if (!bar || !_hasGeneratedViews) {
        return;
    }

    // The layout (dots, pieces, the marker's mapping) only changes with the
    // geometry, the controls or the gate state; a moving cursor only moves
    // the marker. Everything heavy sits behind the dirty flag.
    if (_overviewLayoutDirty) {
        rebuildOverviewBarLayout();
        _overviewLayoutDirty = false;
    }

    QColor markerColor(0, 245, 255);
    switch (currentLineMarkerState()) {
    case vc3d::line_annotation::GeneratedCurrentLineMarkerState::Allowed:
        markerColor = QColor(40, 220, 120);
        break;
    case vc3d::line_annotation::GeneratedCurrentLineMarkerState::Blocked:
        markerColor = QColor(255, 70, 70);
        break;
    default:
        break;
    }
    bar->setCurrentPosition(_currentLinePosition, markerColor);
}

void LineAnnotationDialog::forwardOverviewControlContextMenu(double linePosition,
                                                             QPoint globalPos)
{
    if (!_hasGeneratedViews || _stripViewers.empty()) {
        return;
    }
    CChunkedVolumeViewer* strip = _stripViewers.back().data();
    auto* quad = strip ? dynamic_cast<QuadSurface*>(strip->currentSurface()) : nullptr;
    auto* view = strip ? strip->graphicsView() : nullptr;
    if (!quad || !view) {
        return;
    }
    const QPointF scenePoint = vc3d::line_annotation::generatedStripLinePositionToScene(
        strip, quad, linePosition, &_generatedViews.stripPositionMap);
    if (!std::isfinite(scenePoint.x()) || !std::isfinite(scenePoint.y())) {
        return;
    }
    // Emit the strip view's own context-menu signal: CWindow routes it through
    // the controller, which supplies link-candidate state and shows the same
    // menu an in-viewer Ctrl+right-click would. The synthesized scene point
    // round-trips to the clicked control point's line position, and the menu
    // pops at the overview-bar cursor via globalPos. The dot names a control
    // point, so the request pins that point as the target: the strip's
    // click zones must not read the synthetic click as a span when the
    // markers on screen lag the published controls (asynchronous
    // optimization renumbering).
    _overviewContextControlLinePosition = linePosition;
    const QPointer<LineAnnotationDialog> self(this);
    const auto unpin = qScopeGuard([self]() {
        if (self) {
            self->_overviewContextControlLinePosition.reset();
        }
    });
    QMetaObject::invokeMethod(
        view,
        "sendAnnotationContextMenuRequested",
        Qt::DirectConnection,
        Q_ARG(QPointF, scenePoint),
        Q_ARG(QPoint, globalPos),
        Q_ARG(Qt::KeyboardModifiers, Qt::KeyboardModifiers(Qt::ControlModifier)));
}

void LineAnnotationDialog::snapPanesToOverviewCursor()
{
    auto* bar = static_cast<LineAnnotationOverviewBar*>(_overviewBar.data());
    if (!_hasGeneratedViews || !bar) {
        return;
    }
    const QPoint localPos = bar->mapFromGlobal(QCursor::pos());
    if (!bar->rect().contains(localPos)) {
        return;
    }
    const auto position = bar->linePositionAtLocalX(localPos.x());
    if (!position) {
        return;
    }
    // The snap supersedes a running keyboard pan; without the cancel the next
    // tick would drag the position straight back toward the pan's old target.
    cancelArrowPan();
    setCurrentLinePosition(*position);
    // Recenter the bottom strip on the snapped position (keeping its zoom), so the
    // current-position marker can't end up outside a zoomed-in viewport.
    for (const auto& stripViewer : _stripViewers) {
        if (!stripViewer) {
            continue;
        }
        if (const auto center = generatedStripSurfaceCenter(
                stripViewer, *position, &_generatedViews.stripPositionMap)) {
            CChunkedVolumeViewer::CameraState camera = stripViewer->cameraState();
            camera.surfacePtrX = (*center)[0];
            camera.surfacePtrY = (*center)[1];
            stripViewer->applyCameraState(camera);
        }
    }
}

void LineAnnotationDialog::syncLinkedStripCamera(CChunkedVolumeViewer* source)
{
    if (_syncingStripCameras || _closing || !source) {
        return;
    }
    const auto sourceCamera = source->cameraState();
    for (const auto& stripViewer : _stripViewers) {
        auto* other = stripViewer.data();
        if (!other || other == source) {
            continue;
        }
        auto camera = other->cameraState();
        // Exact comparison on purpose: the fields are copied verbatim, so the
        // converged state is bit-identical and this is the loop terminator for
        // the overlaysUpdated echo from applyCameraState.
        if (camera.surfacePtrX == sourceCamera.surfacePtrX &&
            camera.scale == sourceCamera.scale) {
            continue;
        }
        camera.surfacePtrX = sourceCamera.surfacePtrX;
        camera.scale = sourceCamera.scale;
        _syncingStripCameras = true;
        other->applyCameraState(camera);
        _syncingStripCameras = false;
    }
}

void LineAnnotationDialog::updateOptimizationOverlayGeometry()
{
    if (!centralWidget()) {
        return;
    }
    if (_optimizationOverlay) {
        _optimizationOverlay->setGeometry(centralWidget()->rect());
        if (_optimizationOverlay->isVisible()) {
            _optimizationOverlay->raise();
        }
    }
}

void LineAnnotationDialog::updateFiberNameLabel()
{
    if (!_fiberNameLabel) {
        return;
    }

    const QString fullName = _fiberDisplayName.trimmed();
    if (fullName.isEmpty()) {
        _fiberNameLabel->clear();
        _fiberNameLabel->setToolTip(QString());
        return;
    }

    const QString hvSuffix = _fiberHvTag.isEmpty()
        ? QString()
        : QStringLiteral("  [%1]").arg(_fiberHvTag);
    const QFontMetrics metrics = _fiberNameLabel->fontMetrics();
    const int nameWidth = _fiberNameLabel->contentsRect().width() -
        (hvSuffix.isEmpty() ? 0 : metrics.horizontalAdvance(hvSuffix));
    _fiberNameLabel->setText(
        vc3d::adaptFiberNameToWidth(fullName, metrics, nameWidth) + hvSuffix);
    _fiberNameLabel->setToolTip(fullName + hvSuffix);
}

void LineAnnotationDialog::restoreWindowGeometry()
{
    QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
    const QByteArray savedGeometry =
        settings.value(vc3d::settings::line_annotation::GEOMETRY).toByteArray();
    if (savedGeometry.isEmpty()) {
        return;
    }
    _restoredWindowGeometry = restoreGeometry(savedGeometry);
    if (!_restoredWindowGeometry) {
        settings.remove(vc3d::settings::line_annotation::GEOMETRY);
        settings.sync();
    }
}

void LineAnnotationDialog::saveWindowGeometry() const
{
    QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
    settings.setValue(vc3d::settings::line_annotation::GEOMETRY, saveGeometry());
    settings.sync();
}

void LineAnnotationDialog::restoreGeneratedViewStateSettings()
{
    QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
    _savedOuterSplitterSizes =
        splitterSizesFromVariant(settings.value(
            vc3d::settings::line_annotation::OUTER_SPLITTER_SIZES));
    _savedTopSplitterSizes =
        splitterSizesFromVariant(settings.value(
            vc3d::settings::line_annotation::TOP_SPLITTER_SIZES));
    _savedStripSplitterSizes =
        splitterSizesFromVariant(settings.value(
            vc3d::settings::line_annotation::STRIP_SPLITTER_SIZES));

    if (const auto zoom =
            zoomFromVariant(settings.value(
                vc3d::settings::line_annotation::CURRENT_CUT_ZOOM))) {
        _savedCurrentCutZoom = *zoom;
        _haveSavedCurrentCutZoom = true;
    }
    if (const auto zoom =
            zoomFromVariant(settings.value(
                vc3d::settings::line_annotation::SIDE_CUT_ZOOM))) {
        _savedSideCutZoom = *zoom;
        _haveSavedSideCutZoom = true;
    }
    _savedStripZooms =
        zoomsFromVariant(settings.value(
            vc3d::settings::line_annotation::STRIP_ZOOMS));
}

void LineAnnotationDialog::saveGeneratedViewStateSettings()
{
    if (!_hasGeneratedViews) {
        return;
    }

    if (_generatedOuterSplitter) {
        _savedOuterSplitterSizes = _generatedOuterSplitter->sizes();
    }
    if (_generatedTopSplitter) {
        _savedTopSplitterSizes = _generatedTopSplitter->sizes();
    }
    if (_generatedStripSplitter) {
        _savedStripSplitterSizes = _generatedStripSplitter->sizes();
    }

    _haveSavedCurrentCutZoom = false;
    if (_currentCutViewer) {
        _savedCurrentCutZoom = _currentCutViewer->cameraState().scale;
        _haveSavedCurrentCutZoom = finiteZoom(_savedCurrentCutZoom);
    }
    _haveSavedSideCutZoom = false;
    if (_sideCutViewer) {
        _savedSideCutZoom = _sideCutViewer->cameraState().scale;
        _haveSavedSideCutZoom = finiteZoom(_savedSideCutZoom);
    }
    _savedStripZooms.clear();
    _savedStripZooms.reserve(_stripViewers.size());
    for (const auto& viewer : _stripViewers) {
        if (!viewer) {
            continue;
        }
        const float zoom = viewer->cameraState().scale;
        if (finiteZoom(zoom)) {
            _savedStripZooms.push_back(zoom);
        }
    }

    QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
    settings.setValue(vc3d::settings::line_annotation::OUTER_SPLITTER_SIZES,
                      splitterSizesToVariantList(_savedOuterSplitterSizes));
    settings.setValue(vc3d::settings::line_annotation::TOP_SPLITTER_SIZES,
                      splitterSizesToVariantList(_savedTopSplitterSizes));
    settings.setValue(vc3d::settings::line_annotation::STRIP_SPLITTER_SIZES,
                      splitterSizesToVariantList(_savedStripSplitterSizes));
    if (_haveSavedCurrentCutZoom) {
        settings.setValue(vc3d::settings::line_annotation::CURRENT_CUT_ZOOM,
                          _savedCurrentCutZoom);
    } else {
        settings.remove(vc3d::settings::line_annotation::CURRENT_CUT_ZOOM);
    }
    if (_haveSavedSideCutZoom) {
        settings.setValue(vc3d::settings::line_annotation::SIDE_CUT_ZOOM,
                          _savedSideCutZoom);
    } else {
        settings.remove(vc3d::settings::line_annotation::SIDE_CUT_ZOOM);
    }
    settings.setValue(vc3d::settings::line_annotation::STRIP_ZOOMS,
                      zoomsToVariantList(_savedStripZooms));
    settings.sync();
}
