#include "FiberMapWorkspace.hpp"

#include <vc_object_store/ParallelFor.hpp>

#include "FiberMapScaffoldSolve.hpp"

#include <nlohmann/json.hpp>

#include "FiberLengthDisplay.hpp"
#include "FiberMapRuler.hpp"
#include "FiberMapRulerMath.hpp"
#include "FiberLineGeometry.hpp"
#include "LineAnnotationController.hpp"

#include "vc/lasagna/ChannelSampler.hpp"
#include "vc/lasagna/Dataset.hpp"
#include "vc/lasagna/LasagnaNormalSampler.hpp"
#include "FiberNameDisplay.hpp"
#include "CState.hpp"
#include "FiberMapAutoLink.hpp"
#include "LineAnnotationFiberLinks.hpp"
#include "LineAnnotationGeneratedViews.hpp"

#include "vc/core/util/Logging.hpp"

#include <QAbstractButton>
#include <QAction>
#include <QCheckBox>
#include <QColor>
#include <QDockWidget>
#include <QDoubleSpinBox>
#include <QElapsedTimer>
#include <QEvent>
#include <QFont>
#include <QFontMetricsF>
#include <QGraphicsItem>
#include <QGraphicsLineItem>
#include <QGraphicsPathItem>
#include "FiberMapFocusBounds.hpp"
#include <QGraphicsPixmapItem>
#include <QGraphicsPolygonItem>
#include <QPolygonF>
#include <QGraphicsRectItem>
#include <QGraphicsScene>
#include <QGraphicsSimpleTextItem>
#include <QGuiApplication>
#include <QHeaderView>
#include <thread>
#include <QLabel>
#include <QLineEdit>
#include <QMenu>
#include <QMessageBox>
#include <QMouseEvent>
#include <QPainter>
#include <QHelpEvent>
#include <QImage>
#include <QPainterPath>
#include <QPalette>
#include <QPen>
#include <QPixmap>
#include <QPushButton>
#include <QScopeGuard>
#include <QScrollBar>
#include <QSpinBox>
#include <QtConcurrent/QtConcurrent>

#include <opencv2/core.hpp>
#include <QStyleOptionGraphicsItem>
#include <QTimer>
#include <QToolBar>
#include <QToolTip>
#include <QTransform>
#include <QTreeWidget>
#include <QTreeWidgetItem>
#include <QVBoxLayout>
#include <QVariant>
#include <QWheelEvent>
#include <QWindow>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <unordered_map>
#include <utility>

namespace
{

// Everything about the map that depends on the application theme. The dark row
// is the review script's own dark theme (fiber_network_unroll.py THEME["dark"]);
// the light row takes the script's light surface/ink/winding and pairs them with
// H/V hues of the same families darkened enough to read on white.
// One stop of the gap heat map's colour ramp: position along the ramp
// (0 = on a fiber, 1 = the saturation distance), colour, and opacity over
// the map ground.
struct GapRampStop {
    float t;
    QColor colour;
    float alpha;
};

struct FiberMapPalette {
    QColor surface;
    QColor ink;
    QColor inkSoft;
    QColor horizontal;
    QColor vertical;
    QColor winding;
    QColor chipHorizontal;
    QColor chipVertical;
    QColor chipInk;
    // The gap heat map's ramp: steel that is barely there under the fibers,
    // through periwinkle, to violet where nothing is drawn. The far end is
    // chosen per theme - lifted on the dark ground so it stands off the
    // surface, deepened on the light one - so the layer never fights the
    // cyan/green fibers, the violet link dots (a neighbour of the far end,
    // which only meets it where links border empty sheet), the red suspect
    // rings or the yellow kollesis rims that all sit at the faint end.
    std::array<GapRampStop, 3> gapRamp;
};

const FiberMapPalette kDarkPalette{
    .surface = QColor(QStringLiteral("#1a1a19")),
    .ink = QColor(QStringLiteral("#ffffff")),
    .inkSoft = QColor(QStringLiteral("#c3c2b7")),
    .horizontal = QColor(QStringLiteral("#3bc3d7")),
    .vertical = QColor(QStringLiteral("#48c964")),
    .winding = QColor(QStringLiteral("#9a978c")),
    .chipHorizontal = QColor(QStringLiteral("#aee7f0")),
    .chipVertical = QColor(QStringLiteral("#b8ecc4")),
    .chipInk = QColor(QStringLiteral("#0b0b0b")),
    .gapRamp = {{{0.0f, QColor(QStringLiteral("#a9b6c9")), 0.10f},
                {0.5f, QColor(QStringLiteral("#6f7ff2")), 0.42f},
                {1.0f, QColor(QStringLiteral("#a06cff")), 0.75f}}},
};

const FiberMapPalette kLightPalette{
    .surface = QColor(QStringLiteral("#fcfcfb")),
    .ink = QColor(QStringLiteral("#0b0b0b")),
    .inkSoft = QColor(QStringLiteral("#52514e")),
    .horizontal = QColor(QStringLiteral("#0f96ab")),
    .vertical = QColor(QStringLiteral("#2d9e4d")),
    .winding = QColor(QStringLiteral("#8e8b80")),
    // Deeper pastels than the dark theme's, so the chips still separate from a
    // white ground while carrying the same near-black text.
    .chipHorizontal = QColor(QStringLiteral("#bfe9f1")),
    .chipVertical = QColor(QStringLiteral("#c8edd2")),
    .chipInk = QColor(QStringLiteral("#0b0b0b")),
    .gapRamp = {{{0.0f, QColor(QStringLiteral("#cfd6e4")), 0.14f},
                {0.5f, QColor(QStringLiteral("#6f7ff2")), 0.45f},
                {1.0f, QColor(QStringLiteral("#5b2bd6")), 0.75f}}},
};

// The theme in force right now. Every build reads this afresh rather than
// caching it, so a theme switch only has to rebuild the scene and the tree.
// Which way the application palette leans is the same test CWindow uses to
// decide whether to install its dark palette, and that installed palette is
// what the widgets here inherit.
const FiberMapPalette& activePalette()
{
    const QColor window = QGuiApplication::palette().color(QPalette::Window);
    return window.lightness() < 128 ? kDarkPalette : kLightPalette;
}

// Red for winding-suspect links, and the link palette below, are the same in
// either theme: they read against both grounds and, in the link case, mirror
// colours fixed by the line annotation.
const QColor kSuspect(QStringLiteral("#ff6b6b"));
// The approval row under the mouse.
const QColor kHover(QStringLiteral("#4dd0e1"));

// Link markers use the line annotation's branch-link palette verbatim, so a
// crossing reads the same here as it does in the slice and generated views:
// H/V links are violet, same-type (H-H, V-V) links orange, both go pale
// blue / pale orange while they await review, and an unreviewed automatic
// link is cyan / pink. Every row is built from the one shared table
// (line_annotation::linkStateRgb), as the store overlay and the generated
// views build theirs.
struct LinkPalette {
    QColor pen;
    QColor brush;
};
// Built from the one shared table (line_annotation::linkStateRgb): pen at
// 245, brush at 175, as the annotation views draw them.
LinkPalette linkPaletteFromTable(bool pending, bool sameType, bool automatic)
{
    const vc3d::line_annotation::LinkStateRgb rgb =
        vc3d::line_annotation::linkStateRgb(pending, sameType, automatic);
    return LinkPalette{QColor(rgb.r, rgb.g, rgb.b, 245), QColor(rgb.r, rgb.g, rgb.b, 175)};
}
const LinkPalette kLinkCross = linkPaletteFromTable(false, false, false);
const LinkPalette kLinkCrossPending = linkPaletteFromTable(true, false, false);
const LinkPalette kLinkSameType = linkPaletteFromTable(false, true, false);
const LinkPalette kLinkSameTypePending = linkPaletteFromTable(true, true, false);
// Unreviewed automatic pending links: bright cyan, light pink same-type (the
// cyan is well away from the theme's teal H fibers).
const LinkPalette kLinkCrossAuto = linkPaletteFromTable(true, false, true);
const LinkPalette kLinkSameTypeAuto = linkPaletteFromTable(true, true, true);

// The map draws a link as a dot on each of its two control points, which
// overlap when zoomed out; the fill is thinned so the two stacked compound
// to roughly the palette's 175 rather than to near-opaque.
constexpr int kLinkEndpointFillAlpha = 120;

// A control point tagged kollesis_termination is marked on every fiber,
// selected or not, as the line annotation's hollow yellow ring: an unlinked
// one as an unfilled ring, a linked one as its link endpoint dot with the
// yellow ring around the link fill.
QColor kollesisColor(int alpha)
{
    return vc3d::line_annotation::generatedKollesisTerminationColor(alpha);
}
constexpr qreal kKollesisRimWidthPx = 2.0;

// A kollesis seam the statistics predict rather than a tag places: an amber
// one warm step from the tagged seams' yellow, clear of the gap heat map's
// blue-to-violet ramp, the fibers' cyan and green and the link violet. The
// same value serves both themes.
QColor kollesisPredictionColor(int alpha)
{
    return QColor(255, 170, 0, alpha);
}

// A control point tagged break is marked the same way in the break amber,
// with a dotted rim; the span between two consecutive break points (a gap
// span) draws as a dotted amber line in place of the fiber's stroke.
QColor breakColor(int alpha)
{
    return vc3d::line_annotation::generatedBreakColor(alpha);
}

QColor gapLineColor(int alpha)
{
    return vc3d::line_annotation::generatedGapLineColor(alpha);
}

QColor damagedColor(int alpha)
{
    return vc3d::line_annotation::generatedDamagedColor(alpha);
}


// A link is same-type only when both fibers carry the same known H/V tag; an
// unknown tag on either end falls back to the cross-type colours.
const LinkPalette& linkPalette(char hvTagA, char hvTagB, bool pending)
{
    const bool sameType = hvTagA == hvTagB && hvTagA != '?';
    if (sameType) {
        return pending ? kLinkSameTypePending : kLinkSameType;
    }
    return pending ? kLinkCrossPending : kLinkCross;
}

constexpr qreal kTracedWidth = 2.2;
constexpr qreal kInterpolatedWidth = 1.4;
constexpr qreal kTracedHighlightWidth = 3.6;
constexpr qreal kInterpolatedHighlightWidth = 2.4;
// The selected fiber's linked network: a gentle semi-transparent glow behind
// each member's unchanged lines - visible next to the crowd, clearly
// subordinate to the selection itself.
constexpr qreal kNetworkGlowWidthPx = 20.0;
constexpr int kNetworkGlowAlpha = 70;
// The selected fibers and the spans the approval dock selected carry the same
// kind of halo as a network, a little tighter and stronger.
constexpr qreal kSelectedGlowWidthPx = 14.0;
constexpr int kSelectedGlowAlpha = 130;
// The stretch an approval row selected: solid, wider than the traced line.
constexpr qreal kSpanSelectionWidthPx = 5.5;
constexpr qreal kHoverWidthPx = 3.0;
// The fade: the background painted over the unapproved spans at half opacity,
// wide enough to cover the traced line it dims.
constexpr qreal kFadeWidthPx = 4.5;
constexpr int kFadeAlpha = 150;
// The approval overlays: a wide halo behind the fibers rather than a change
// of their own colour, so what the map says about a fiber's geometry stays
// what it always said. Green for an approved span, a brighter green for one
// whose normals are approved too, and the same green at double width for a
// fiber approved from end to end. The selected row's stretch is drawn in the
// suspect red above the fibers.
// #AARRGGBB.
constexpr qreal kPanelZ = -3.0;
// The gap heat map: over the ground, under the winding grid and every fiber.
constexpr qreal kGapZ = -2.5;
// The kollesis overlap bands and their bound/mid lines: over the heat map,
// under the winding grid (0) and everything drawn on it.
constexpr qreal kKollesisBandZ = -2.0;
constexpr qreal kKollesisLineZ = -1.5;
// Columns per heat-map pixmap tile: well under any platform pixmap limit.
constexpr int kGapTileCols = 4096;
// Gap heat map defaults and ranges, in centimetres (the spinboxes' unit).
constexpr double kGapCellCm = 0.05;
constexpr double kGapSaturationDefaultCm = 3.0;
constexpr double kGapSaturationMinCm = 0.1;
constexpr double kGapSaturationMaxCm = 10.0;
// Across-sheet term at the model's own sheet spacing (not exposed: the fade
// below is the one knob for how far other windings reach).
constexpr double kGapAcrossWeight = 1.0;
// Fade of neighbouring windings' influence, on by default. The spinbox
// counts the neighbouring windings that still count on each side (0: only
// the fiber's own winding); the field's own parameter is the winding at
// which the influence is gone, one more (see gapFieldParams()).
constexpr bool kGapFadeDefault = true;
constexpr int kGapFadeWindingsDefault = 4;
constexpr int kGapFadeWindingsMax = 7;
// Tree item roles beyond the fiber id in Qt::UserRole: an error entry's
// scene extent - the ring, or both rings of a suspect link, to bring into
// view (a QRectF, possibly of zero size; unset on every other item).
constexpr int kErrorExtentRole = Qt::UserRole + 1;
// Behind the fibers, over the network glow.
constexpr qreal kNetworkGlowZ = 1.5;
constexpr qreal kFiberZ = 2.0;
constexpr qreal kHighlightZ = 7.0;
// Error rings (dropped crossings, suspect-link endpoints) draw above
// everything, the selected fiber and its control dots included: a ring in a
// dense tangle is the one thing the map must not bury.
constexpr qreal kSuspectRingZ = kHighlightZ + 2.0;
// Dots (control points, link crossings, suspect-link rings) are drawn in scene
// units, so they grow with the zoom, but their on-screen radius is clamped
// from both sides: never smaller than kMin*Px, so they stay visible when a
// whole network is in view, and never larger than kMax*Px, so zooming in to
// inspect a fiber does not bury the 2 px line under a marker sized for print.
// The *BoundsCm value is the ceiling for the scene-space radius the pixel
// floor can demand when zoomed far out, and with it the painting bounds: the
// dots stop growing in scene units rather than outrun their bounding rect.
//
// The cm sizes are what the markers are meant to measure on a printed map;
// the scene is in voxels, so each is multiplied by sceneVxPerCm() at build
// time. Nothing below may reach the scene without that conversion.
constexpr qreal kControlDotRadiusCm = 0.06;
constexpr qreal kMinControlDotPx = 3.5;
constexpr qreal kMaxControlDotPx = 6.0;
constexpr qreal kControlDotBoundsCm = 0.5;
constexpr qreal kCrossingDotRadiusCm = 0.10;
constexpr qreal kMinCrossingDotPx = 5.2;
constexpr qreal kMaxCrossingDotPx = 8.0;
constexpr qreal kCrossingDotBoundsCm = 0.4;
constexpr qreal kSuspectRingRadiusCm = 0.08;
constexpr qreal kMinSuspectRingPx = 4.0;
constexpr qreal kMaxSuspectRingPx = 7.0;
constexpr qreal kSuspectRingBoundsCm = 0.6;
// Slack kept on either side of the content so a zoomed-in view can pan the outer
// panels away from the edge, in cm; it is the floor under the quarter-of-the-width
// margin, so it only decides maps narrower than 12 cm.
constexpr qreal kMinSceneMarginCm = 3.0;
// Label chips hide once a whole winding maps to fewer screen pixels than
// this: chips are ~40 px wide and ignore the view transform, so as windings
// compress the labels collide across them and bury the geometry instead of
// annotating it.
constexpr double kMinChipPixelsPerWinding = 180.0;
constexpr double kFiberHitTolerancePx = 14.0;
constexpr double kControlDotTolerancePx = 10.0;
constexpr int kClickSlopPx = 4;

// Stand-in voxel size for a package that cannot say how big its voxels are. It
// is the resolution of the open-data scrolls, so the common case is unaffected,
// and it decides two things only: the scale the map's cm-valued styling
// constants are converted at, and the physical intents handed to the layout as
// voxel lengths. No physical figure is ever displayed from it — see
// formatMapLength(), which reports voxels instead.
constexpr double kAssumedVoxelSizeUm = 2.4;
constexpr double kUmPerCm = 10000.0;

QColor tint(const QColor& color, const QColor& toward, double amount)
{
    const auto blend = [amount](int from, int to) {
        return static_cast<int>(std::lround(from + (to - from) * amount));
    };
    return QColor(blend(color.red(), toward.red()),
                  blend(color.green(), toward.green()),
                  blend(color.blue(), toward.blue()));
}

QColor fiberColor(char hvTag, const FiberMapPalette& theme)
{
    if (hvTag == 'H') {
        return theme.horizontal;
    }
    if (hvTag == 'V') {
        return theme.vertical;
    }
    return theme.inkSoft;
}

QPen cosmeticPen(const QColor& color, qreal width)
{
    QPen pen(color);
    pen.setWidthF(width);
    pen.setCosmetic(true);
    pen.setCapStyle(Qt::RoundCap);
    pen.setJoinStyle(Qt::RoundJoin);
    return pen;
}

// Dotted, for the gap spans and the break rims: distinct from the
// interpolated dash by form, from every fiber colour by hue.
QPen dottedPen(const QColor& color, qreal width)
{
    QPen pen = cosmeticPen(color, width);
    pen.setStyle(Qt::DotLine);
    return pen;
}

// The map keeps the fine dots for gap runs (the dialog's longer dashes are
// sized for its 1.5 px line; the map's cosmetic runs read better dotted).
QPen gapPen(const QColor& color, qreal width)
{
    return dottedPen(color, width);
}


QPen interpolatedPen(const QColor& color, qreal width)
{
    QPen pen(color);
    pen.setWidthF(width);
    pen.setCosmetic(true);
    pen.setCapStyle(Qt::FlatCap);
    pen.setJoinStyle(Qt::RoundJoin);
    pen.setStyle(Qt::CustomDashLine);
    pen.setDashPattern({5.0, 2.2});
    return pen;
}

bool isDarkPalette(const FiberMapPalette& theme)
{
    return &theme == &kDarkPalette;
}

const FiberMapPalette& paletteForDark(bool dark)
{
    return dark ? kDarkPalette : kLightPalette;
}

// The heat map's colour for a normalised distance t = D / saturation, from
// the theme's ramp: faint under the fibers, saturating where nothing is
// drawn, translucent throughout so the ground and grid stay legible. NaN (no
// sheet position) is fully transparent. Premultiplied, for
// Format_ARGB32_Premultiplied.
QRgb gapColour(float t, const FiberMapPalette& theme)
{
    if (std::isnan(t)) {
        return qPremultiply(qRgba(0, 0, 0, 0));
    }
    const float clamped = std::clamp(t, 0.0f, 1.0f);
    const auto& stops = theme.gapRamp;
    const GapRampStop& lo = clamped < stops[1].t ? stops[0] : stops[1];
    const GapRampStop& hi = clamped < stops[1].t ? stops[1] : stops[2];
    const float f = (clamped - lo.t) / (hi.t - lo.t);
    const auto mix = [f](float a, float b) { return a + f * (b - a); };
    const auto channel = [&mix](int a, int b) {
        return static_cast<int>(std::lround(mix(static_cast<float>(a), static_cast<float>(b))));
    };
    return qPremultiply(qRgba(channel(lo.colour.red(), hi.colour.red()),
                              channel(lo.colour.green(), hi.colour.green()),
                              channel(lo.colour.blue(), hi.colour.blue()),
                              static_cast<int>(std::lround(255.0f * mix(lo.alpha, hi.alpha)))));
}

// The ramp sampled at 256 steps: colouring a cell is then one table read
// instead of an interpolation, which is what makes a 24-million-cell field
// cheap enough to colour anywhere.
using GapColourTable = std::array<QRgb, 256>;

GapColourTable gapColourTable(const FiberMapPalette& theme)
{
    GapColourTable table{};
    for (std::size_t i = 0; i < table.size(); ++i) {
        table[i] = gapColour(static_cast<float>(i) / 255.0f, theme);
    }
    return table;
}

// Colours the field into one premultiplied ARGB image per tile (see
// gapFieldTiles), rows in parallel. Pure: no Qt widget or scene is touched,
// so it runs on the rebuild worker as well as on the GUI thread. Image row
// 0 is the top of the tile, i.e. the field's last row (largest z); a cell
// with no sheet position (NaN) is transparent.
std::vector<QImage> colourGapTiles(const vc3d::fiber_map::gaps::GapField& field,
                                   const GapColourTable& table)
{
    std::vector<QImage> images;
    if (field.empty()) {
        return images;
    }
    const float scale = 255.0f / static_cast<float>(field.saturationVx);
    for (const vc3d::fiber_map::gaps::GapFieldTile& tile :
         vc3d::fiber_map::gaps::gapFieldTiles(field, kGapTileCols)) {
        const int width = tile.colEnd - tile.colBegin;
        QImage image(width, field.rows, QImage::Format_ARGB32_Premultiplied);
        // One detach up front: scanLine() on a mutable image bumps QImage's
        // (non-atomic) detach counter on every call, so rows must address
        // the buffer directly to be written in parallel.
        uchar* const bits = image.bits();
        const qsizetype stride = image.bytesPerLine();
        cv::parallel_for_(cv::Range(0, field.rows), [&](const cv::Range& range) {
            for (int row = range.start; row < range.end; ++row) {
                const int fieldRow = field.rows - 1 - row;
                QRgb* line = reinterpret_cast<QRgb*>(bits + static_cast<qsizetype>(row) * stride);
                for (int col = 0; col < width; ++col) {
                    const float v = field.at(fieldRow, tile.colBegin + col) * scale;
                    if (std::isnan(v)) {
                        line[col] = 0;  // premultiplied fully transparent
                        continue;
                    }
                    // Clamped before the cast, so an out-of-range value
                    // cannot become an out-of-range index.
                    const int index = static_cast<int>(std::clamp(v, 0.0f, 255.0f) + 0.5f);
                    line[col] = table[static_cast<std::size_t>(std::min(index, 255))];
                }
            }
        });
        images.push_back(std::move(image));
    }
    return images;
}

// The three run styles are mutually exclusive: a gap run is neither traced
// nor interpolated for drawing purposes.
enum class RunKind { Traced, Interpolated, Gap, Damaged };

class FocusPathItem : public QGraphicsPathItem
{
public:
    using QGraphicsPathItem::QGraphicsPathItem;
    void setFocusPaths(std::optional<vc3d::fiber_map::FocusPaths> paths)
    {
        _paths = std::move(paths);
        update();
    }
    void paint(QPainter* painter, const QStyleOptionGraphicsItem* option, QWidget* widget) override
    {
        if (!_paths) {
            QGraphicsPathItem::paint(painter, option, widget);
            return;
        }
        auto dimPen = pen();
        const auto color = dimPen.color();
        dimPen.setColor(QColor(color.red() / 2, color.green() / 2, color.blue() / 2, color.alpha()));
        painter->strokePath(_paths->outside, dimPen);
        painter->strokePath(_paths->inside, pen());
    }
private:
    std::optional<vc3d::fiber_map::FocusPaths> _paths;
};

RunKind runKind(const vc3d::fiber_map::Run& run)
{
    if (run.gap) {
        return RunKind::Gap;
    }
    if (run.damaged) {
        return RunKind::Damaged;
    }
    return run.traced ? RunKind::Traced : RunKind::Interpolated;
}

// Drawn from displayRunPoints: a gap run and its neighbours meet exactly at
// their shared control, every other run keeps the layout's own overlap.
QPainterPath pathForRuns(const vc3d::fiber_map::PlacedFiber& fiber, RunKind kind)
{
    QPainterPath path;
    for (std::size_t runIndex = 0; runIndex < fiber.runs.size(); ++runIndex) {
        if (runKind(fiber.runs[runIndex]) != kind) {
            continue;
        }
        const std::vector<QPointF> points = vc3d::fiber_map::displayRunPoints(fiber, runIndex);
        if (points.size() < 2) {
            continue;
        }
        path.moveTo(points.front());
        for (std::size_t i = 1; i < points.size(); ++i) {
            path.lineTo(points[i]);
        }
    }
    return path;
}

// The drawn curve between two of the fiber's control points, used by the
// approval overlays. Runs carry their samples' arclength in the layout's own
// parameterisation, which is also what controlArclength is in, so the range
// is selected by arclength rather than by sample index.
// `from` and `to` are control positions: 3.0 is control point 3, 3.42 lies
// 42 % of the way from it to control point 4.
QPainterPath pathBetweenControlPositions(const vc3d::fiber_map::PlacedFiber& fiber, double from, double to)
{
    QPainterPath path;
    if (from < 0 || !(to > from) || fiber.controlArclength.size() < 2) return path;
    const auto arclengthAt = [&](double position) {
        const double last = double(fiber.controlArclength.size() - 1);
        const double clamped = std::clamp(position, 0., last);
        const auto index = std::min(std::size_t(clamped), fiber.controlArclength.size() - 2);
        const double fraction = clamped - double(index);
        return fiber.controlArclength[index] +
               fraction * (fiber.controlArclength[index + 1] - fiber.controlArclength[index]);
    };
    if (to > double(fiber.controlArclength.size() - 1) + 1e-9) return path;
    const double low = arclengthAt(from);
    const double high = arclengthAt(to);
    for (std::size_t runIndex = 0; runIndex < fiber.runs.size(); ++runIndex) {
        const auto& run = fiber.runs[runIndex];
        const std::vector<QPointF> points = vc3d::fiber_map::displayRunPoints(fiber, runIndex);
        if (points.size() < 2 || run.arclengths.size() != points.size()) continue;
        bool open = false;
        for (std::size_t i = 0; i < points.size(); ++i) {
            if (run.arclengths[i] < low || run.arclengths[i] > high) {
                open = false;
                continue;
            }
            if (!open) {
                path.moveTo(points[i]);
                open = true;
            } else {
                path.lineTo(points[i]);
            }
        }
    }
    return path;
}

QPainterPath pathBetweenControls(const vc3d::fiber_map::PlacedFiber& fiber, std::int64_t from, std::int64_t to)
{
    if (from < 0 || to <= from) return {};
    return pathBetweenControlPositions(fiber, double(from), double(to));
}

// A highlight span's path: its exact control positions when it states them.
template <class Span>
QPainterPath pathOfSpan(const vc3d::fiber_map::PlacedFiber& fiber, const Span& span)
{
    if (span.positionFrom >= 0 && span.positionTo > span.positionFrom)
        return pathBetweenControlPositions(fiber, span.positionFrom, span.positionTo);
    return pathBetweenControls(fiber, span.controlFrom, span.controlTo);
}

double distanceToSegment(const QPointF& point, const QPointF& a, const QPointF& b)
{
    const double dx = b.x() - a.x();
    const double dy = b.y() - a.y();
    const double lengthSquared = dx * dx + dy * dy;
    double t = 0.0;
    if (lengthSquared > 0.0) {
        t = ((point.x() - a.x()) * dx + (point.y() - a.y()) * dy) / lengthSquared;
        t = std::clamp(t, 0.0, 1.0);
    }
    const double ex = a.x() + t * dx - point.x();
    const double ey = a.y() + t * dy - point.y();
    return std::sqrt(ex * ex + ey * ey);
}

QRectF fiberBounds(const vc3d::fiber_map::PlacedFiber& fiber)
{
    // Accumulated by hand rather than through united(): a zero-size QRectF is null,
    // so seeding with one and testing isNull() never accumulated anything, and the
    // result was a degenerate rect at the last point -- which then failed its own
    // callers' isNull() check, so label chips were never placed and selecting a
    // fiber in the tree never centred the view.
    bool havePoint = false;
    double left = 0.0;
    double top = 0.0;
    double right = 0.0;
    double bottom = 0.0;
    for (const vc3d::fiber_map::Run& run : fiber.runs) {
        for (const QPointF& point : run.points) {
            if (!havePoint) {
                left = right = point.x();
                top = bottom = point.y();
                havePoint = true;
                continue;
            }
            left = std::min(left, point.x());
            right = std::max(right, point.x());
            top = std::min(top, point.y());
            bottom = std::max(bottom, point.y());
        }
    }
    if (!havePoint) {
        return {};
    }
    return QRectF(QPointF(left, top), QPointF(right, bottom));
}

// Text pinned to a scene position but drawn at a fixed pixel size, offset by
// whole device pixels.
void pinText(QGraphicsSimpleTextItem* item, const QPointF& scenePosition,
             qreal offsetX, qreal offsetY, bool centered)
{
    item->setFlag(QGraphicsItem::ItemIgnoresTransformations, true);
    item->setPos(scenePosition);
    const qreal dx = centered ? offsetX - 0.5 * item->boundingRect().width() : offsetX;
    item->setTransform(QTransform::fromTranslate(dx, offsetY));
}

// The chips are the only scene items a click resolves by hit test, so they are
// recognised among the items under the cursor by an item type of their own.
constexpr int kChipItemType = QGraphicsItem::UserType + 1;

// Rounded label chip drawn at a fixed pixel size; the fiber id travels on
// data(0) so a click on the chip resolves to its fiber.
class FiberLabelChip : public QGraphicsItem
{
public:
    FiberLabelChip(const QString& text, const QColor& fill, const QColor& ink,
                   const QFont& font)
        : _text(text)
        , _fill(fill)
        , _ink(ink)
        , _font(font)
    {
        const QFontMetricsF metrics(_font);
        const qreal width = metrics.horizontalAdvance(_text) + 8.0;
        const qreal height = metrics.height() + 4.0;
        _rect = QRectF(0.0, -0.5 * height, width, height);
        setFlag(QGraphicsItem::ItemIgnoresTransformations, true);
    }

    int type() const override { return kChipItemType; }

    QRectF boundingRect() const override { return _rect.adjusted(-1.0, -1.0, 1.0, 1.0); }

    void paint(QPainter* painter, const QStyleOptionGraphicsItem*, QWidget*) override
    {
        painter->setRenderHint(QPainter::Antialiasing, true);
        painter->setPen(Qt::NoPen);
        painter->setBrush(_fill);
        painter->drawRoundedRect(_rect, 3.0, 3.0);
        painter->setFont(_font);
        painter->setPen(_ink);
        painter->drawText(_rect, Qt::AlignCenter, _text);
    }

    qreal width() const { return _rect.width(); }

private:
    QString _text;
    QColor _fill;
    QColor _ink;
    QFont _font;
    QRectF _rect;
};

// The radius a ScaledDot is drawn with at a given view scale (scene units per
// screen pixel is 1/scale): the scene radius, held between the pixel floor
// and the pixel ceiling, and never past the scene bound the bounding rect was
// sized for. Shared with the workspace's control-dot hit test so the grab
// area and the visible dot agree at every zoom.
qreal scaledDotRadius(qreal radius, qreal minPixels, qreal maxPixels, qreal maxRadius,
                      qreal scale)
{
    if (!(scale > 0.0)) {
        return std::min(radius, maxRadius);
    }
    const qreal floorRadius = minPixels / scale;
    const qreal ceilingRadius = std::max(floorRadius, maxPixels / scale);
    return std::min(std::clamp(radius, floorRadius, ceilingRadius), maxRadius);
}

// Round marker of the map: the highlighted fiber's control points, the link
// crossings and the suspect-link rings. Unlike the pinned chips it lives in
// scene space, so zooming in makes it a bigger target, but only up to a pixel
// ceiling: past that it stays a small marker on the line rather than covering
// it, and when zoomed out a pixel floor keeps it visible.
class ScaledDot : public QGraphicsItem
{
public:
    // radius and maxRadius are scene units (voxels); minPixels and maxPixels
    // are on screen, and the level-of-detail factor converts between the two,
    // so this needs to know nothing about what a scene unit measures.
    // triangle: an upright triangle of the same circumradius instead of a
    // disc - the marker of an adjacent-winding link, as in the annotation
    // views.
    ScaledDot(const QBrush& fill, const QPen& outline, qreal radius,
              qreal minPixels, qreal maxPixels, qreal maxRadius, bool triangle = false)
        : _fill(fill)
        , _outline(outline)
        , _radius(radius)
        , _minPixels(minPixels)
        , _maxPixels(maxPixels)
        , _maxRadius(maxRadius)
        , _triangle(triangle)
    {
    }

    QRectF boundingRect() const override
    {
        return QRectF(-_maxRadius, -_maxRadius, 2.0 * _maxRadius, 2.0 * _maxRadius);
    }

    // Hit testing stays tight to the scene-space radius; the ctrl+right-click
    // search in the workspace covers the pixel-clamped part.
    QPainterPath shape() const override
    {
        QPainterPath path;
        path.addEllipse(QPointF(0.0, 0.0), _radius, _radius);
        return path;
    }

    void paint(QPainter* painter, const QStyleOptionGraphicsItem*, QWidget*) override
    {
        const qreal lod =
            QStyleOptionGraphicsItem::levelOfDetailFromTransform(painter->worldTransform());
        qreal radius = scaledDotRadius(_radius, _minPixels, _maxPixels, _maxRadius, lod);
        // The outline is cosmetic, so at the scene-radius ceiling half its
        // width would fall outside boundingRect(); the fill gives way to it.
        if (lod > 0.0) {
            const qreal strokeHalf = 0.5 * std::max<qreal>(_outline.widthF(), 1.0) / lod;
            radius = std::max<qreal>(0.0, std::min(radius, _maxRadius - strokeHalf));
        }
        painter->setRenderHint(QPainter::Antialiasing, true);
        painter->setPen(_outline);
        painter->setBrush(_fill);
        if (_triangle) {
            painter->drawPath(
                vc3d::line_annotation::generatedTriangleMarkerPath(QPointF(0.0, 0.0), radius));
        } else {
            painter->drawEllipse(QPointF(0.0, 0.0), radius, radius);
        }
    }

private:
    QBrush _fill;
    QPen _outline;
    qreal _radius = 0.0;
    qreal _minPixels = 0.0;
    qreal _maxPixels = 0.0;
    qreal _maxRadius = 0.0;
    bool _triangle = false;
};

// Appends the package's umbilicus state to a pre-rebuild status line. Unrolling
// is impossible without one, so the workspace says which file it would use (or
// that there is none, and how to attach one) before the user rebuilds to find
// out. Nothing is appended when no package is loaded.
QString withUmbilicusStatus(const QString& status, LineAnnotationController* controller)
{
    if (!controller) {
        return status;
    }
    const LineAnnotationController::UmbilicusStatus umbilicus =
        controller->umbilicusStatus();
    if (umbilicus.available) {
        return status + QObject::tr(" · umbilicus: %1").arg(umbilicus.text);
    }
    if (umbilicus.text.isEmpty()) {
        return status;
    }
    return status + QObject::tr(" · %1 — File > Import Umbilicus…").arg(umbilicus.text);
}

// FiberMapDependencies::catalogOrientation.
QString catalogOrientationKey(const std::optional<vc3d::opendata::CatalogVolumeSense>& catalog)
{
    return catalog ? QString::fromStdString(vc3d::opendata::orientationText(catalog->orientation)) : QString();
}

} // namespace

FiberMapView::FiberMapView(QWidget* parent)
    : QGraphicsView(parent)
{
    // Panning is done by hand (right-drag, as in the volume viewers), so no drag
    // mode and no hand cursors: the pointer stays an arrow throughout.
    setDragMode(QGraphicsView::NoDrag);
    setTransformationAnchor(QGraphicsView::AnchorUnderMouse);
    setResizeAnchor(QGraphicsView::AnchorViewCenter);
    setRenderHints(QPainter::Antialiasing | QPainter::TextAntialiasing);
    setFrameShape(QFrame::NoFrame);
    // The axes are painted in viewport coordinates over the scene. The
    // default minimal update mode scrolls the viewport pixels on a pan and
    // repaints only the exposed strips, which drags stale copies of the axes
    // along with the map; a full repaint per pan keeps them in place.
    setViewportUpdateMode(QGraphicsView::FullViewportUpdate);
    setCursor(Qt::ArrowCursor);
    // The right button drives the pan, so the platform must not turn it into a
    // context-menu event that would reach the surrounding QMainWindow.
    setContextMenuPolicy(Qt::PreventContextMenu);

    _rulers.push_back(std::make_unique<FiberMapRuler>(
        this, FiberMapRuler::Edge::Top, FiberMapRuler::Mode::Windings));
    _rulers.push_back(std::make_unique<FiberMapRuler>(
        this, FiberMapRuler::Edge::Left, FiberMapRuler::Mode::Height));
    _rulers.push_back(std::make_unique<FiberMapRuler>(
        this, FiberMapRuler::Edge::Bottom, FiberMapRuler::Mode::SheetDistance));
    // The kollesis band stacks outside the winding band on the ceiling; it
    // takes no room while the model has no seams.
    _rulers.push_back(std::make_unique<FiberMapRuler>(
        this, FiberMapRuler::Edge::Top, FiberMapRuler::Mode::Kollesis, /*stackLevel=*/1));
    for (const auto& ruler : _rulers) {
        ruler->setFont(font());
    }
}

FiberMapView::~FiberMapView() = default;

void FiberMapView::setRulerModel(const FiberMapRulerModel& model)
{
    for (const auto& ruler : _rulers) {
        ruler->setModel(model);
    }
    // Once the ceiling scrolls off, the top stack clamps to the viewport
    // edge: the winding band keeps room beyond it for the kollesis band
    // exactly while that has seams to show.
    int outerTopBands = 0;
    for (const auto& ruler : _rulers) {
        if (ruler->edge() == FiberMapRuler::Edge::Top &&
            ruler->mode() == FiberMapRuler::Mode::Kollesis && ruler->hasContent()) {
            ++outerTopBands;
        }
    }
    for (const auto& ruler : _rulers) {
        if (ruler->edge() == FiberMapRuler::Edge::Top &&
            ruler->mode() == FiberMapRuler::Mode::Windings) {
            ruler->setStackDepth(outerTopBands);
        }
    }
    viewport()->update();
}

void FiberMapView::setRulerStyle(const FiberMapRulerStyle& style)
{
    for (const auto& ruler : _rulers) {
        ruler->setStyle(style);
    }
    viewport()->update();
}

void FiberMapView::drawForeground(QPainter* painter, const QRectF& rect)
{
    QGraphicsView::drawForeground(painter, rect);
    if (!painter) {
        return;
    }
    // The axes are laid out in device pixels against the viewport, so the
    // scene transform comes off for the duration.
    painter->save();
    painter->setWorldMatrixEnabled(false);
    const QRect area = viewport()->rect();
    for (const auto& ruler : _rulers) {
        ruler->paint(*painter, area);
    }
    painter->restore();
}

bool FiberMapView::viewportEvent(QEvent* event)
{
    if (event && event->type() == QEvent::ToolTip) {
        auto* help = static_cast<QHelpEvent*>(event);
        const QRect area = viewport()->rect();
        // Where bands overlap at a viewport corner the last painted one is
        // on top, so the hit test runs in reverse paint order.
        for (auto it = _rulers.rbegin(); it != _rulers.rend(); ++it) {
            const auto& ruler = *it;
            const QRect band = ruler->bandRect(area);
            if (band.contains(help->pos())) {
                QToolTip::showText(help->globalPos(), ruler->toolTipText(), viewport(), band);
                event->accept();
                return true;
            }
        }
        QToolTip::hideText();
    }
    return QGraphicsView::viewportEvent(event);
}

void FiberMapView::wheelEvent(QWheelEvent* event)
{
    const double steps = event->angleDelta().y() / 120.0;
    if (steps == 0.0) {
        QGraphicsView::wheelEvent(event);
        return;
    }
    const double factor = std::pow(1.15, steps);
    scale(factor, factor);
    emit zoomed();
    event->accept();
}

void FiberMapView::mousePressEvent(QMouseEvent* event)
{
    if (event->button() == Qt::RightButton) {
        // The control-point menu can only be told apart from a pan once the
        // button comes back up, so it waits for the release.
        _pressPosition = event->pos();
        _panPosition = event->pos();
        _panning = true;
        _panDragged = false;
        _menuPending = (event->modifiers() & Qt::ControlModifier) != 0;
        event->accept();
        return;
    }
    if (event->button() == Qt::LeftButton) {
        _pressed = true;
    }
    QGraphicsView::mousePressEvent(event);
}

void FiberMapView::mouseMoveEvent(QMouseEvent* event)
{
    if (_panning && (event->buttons() & Qt::RightButton) != 0) {
        const QPoint position = event->pos();
        const QPoint scroll = _panPosition - position;
        horizontalScrollBar()->setValue(horizontalScrollBar()->value() + scroll.x());
        verticalScrollBar()->setValue(verticalScrollBar()->value() + scroll.y());
        _panPosition = position;
        if ((position - _pressPosition).manhattanLength() >= kClickSlopPx) {
            _panDragged = true;
        }
        event->accept();
        return;
    }
    QGraphicsView::mouseMoveEvent(event);
}

void FiberMapView::mouseReleaseEvent(QMouseEvent* event)
{
    if (event->button() == Qt::RightButton) {
        const bool wantsMenu = _menuPending && !_panDragged;
        _panning = false;
        _panDragged = false;
        _menuPending = false;
        if (wantsMenu) {
            emit controlPointMenuRequested(mapToScene(event->pos()),
                                           event->globalPosition().toPoint());
        }
        event->accept();
        return;
    }
    const bool wasPressed = _pressed && event->button() == Qt::LeftButton;
    _pressed = false;
    QGraphicsView::mouseReleaseEvent(event);
    if (wasPressed) {
        emit clicked(mapToScene(event->pos()), event->modifiers());
    }
}

// What opening stretches reads of the store's fibers: the stored lines
// relations are placed on, and the solve's normals handed to the approval
// window (by fiber uuid, of the solve `run`). Each is read once for as long
// as the store's fibers stay as they are.
struct FiberMapWorkspace::ScaffoldOpenCache {
    uint64_t generation = 0;
    std::map<uint64_t, std::optional<LineAnnotationController::StoredLineArcs>> lines;
    std::string run;
    std::map<std::string, std::shared_ptr<const LineAnnotationController::SolverLineNormals>> normals;
    const LineAnnotationController::StoredLineArcs* line(const LineAnnotationController& controller, uint64_t fiberId)
    {
        auto found = lines.find(fiberId);
        if (found == lines.end()) found = lines.emplace(fiberId, controller.storedLineArcs(fiberId)).first;
        return found->second ? &*found->second : nullptr;
    }
};

struct FiberMapWorkspace::IterativeAnnotation {
    // The open window, and its stretch: the one the next pick skips.
    std::string surface;
    std::optional<vc3d::fiber_map::ScaffoldStretchRange> skip;
    // Counts the changes of what the pick reads (the selected solve, the
    // approvals, the skipped stretch); a preparation is current when it was
    // made at the present count.
    std::uint64_t generation = 0;
    bool preparing = false;
    // The window closed: the next stretch opens once it is prepared.
    bool openWhenReady = true;
    struct Prepared {
        std::uint64_t generation = 0;
        // What it was picked from: the solve, and the stretch it skipped.
        std::string runUuid;
        std::optional<vc3d::fiber_map::ScaffoldStretchRange> skip;
        std::optional<vc3d::fiber_map::ScaffoldIterativePick> pick;
        // The solve's raw constraints, and the picked stretch's, violated of all.
        vc3d::fiber_map::ScaffoldViolationCounts solve, stretch;
        std::optional<vc3d::fiber_map::ScaffoldSolveController::RunFiberNormals> normals;
        QString error;
        // Seconds the worker spent: listing and picking, reading the normals.
        double pickSeconds = 0, normalsSeconds = 0;
    };
    std::optional<Prepared> prepared;
    // One worker: preparations never run side by side.
    QThreadPool pool;
    IterativeAnnotation() { pool.setMaxThreadCount(1); }
};

FiberMapWorkspace::ScaffoldOpenCache& FiberMapWorkspace::scaffoldOpenCache() const
{
    if (!_scaffoldOpenCache) _scaffoldOpenCache = std::make_shared<ScaffoldOpenCache>();
    auto& cache = *_scaffoldOpenCache;
    const std::string run = _solveController && _solveController->selected()
        ? _solveController->selected()->run.runUuid : std::string();
    if (cache.generation != _controller->fiberDataGeneration()) {
        cache.lines.clear();
        cache.normals.clear();
        cache.generation = _controller->fiberDataGeneration();
    }
    if (cache.run != run) {
        cache.normals.clear();
        cache.run = run;
    }
    return cache;
}

FiberMapWorkspace::FiberMapWorkspace(CState* state, LineAnnotationController* controller,
                                     QWidget* parent)
    : QMainWindow(parent)
    , _state(state)
    , _controller(controller)
{
    setObjectName(QStringLiteral("fiberMapWorkspace"));
    setWindowTitle(tr("Fiber Map"));

    // The background is set by rebuildScene, which is called at the end of this
    // constructor and again whenever the theme changes.
    _scene = new QGraphicsScene(this);
    _view = new FiberMapView(this);
    _view->setScene(_scene);
    setCentralWidget(_view);

    auto* toolBar = addToolBar(tr("Fiber Map"));
    toolBar->setObjectName(QStringLiteral("fiberMapToolBar"));
    toolBar->setMovable(false);
    _updateButton = new QPushButton(tr("Update"), toolBar);
    _updateButton->setToolTip(
        tr("Rebuild the map, reusing cached work for unchanged fibers.\n"
           "Shift+click: recompute everything from scratch and, when nothing\n"
           "changed since the last Update, verify the cached result against it.\n"
           "Use that if the map ever looks wrong."));
    toolBar->addWidget(_updateButton);
    _cancelUpdateButton = new QPushButton(tr("Cancel"), toolBar);
    _cancelUpdateButton->setObjectName(QStringLiteral("fiberMapCancelUpdate"));
    _cancelUpdateButton->setVisible(false);
    _cancelUpdateButton->setToolTip(tr("Take the running Update back. It stops within about a second -\n"
                                       "between fibers of the conversion or rows of the pair sweep - and\n"
                                       "leaves the map as it was."));
    connect(_cancelUpdateButton, &QPushButton::clicked, this, [this]() {
        if (_rebuildMonitor) {
            _rebuildMonitor->cancel();
            setOperationStatus(tr("cancelling the update…"));
        }
    });
    toolBar->addWidget(_cancelUpdateButton);
    toolBar->addSeparator();

    // The gap heat map controls. The scale's top is entered in centimetres
    // as an intent, converted with the package's voxel size like every other
    // physical tuning length, and with the documented assumption when the
    // package cannot say - the scale's tooltip then says so, and the status
    // line reports the field's lengths in voxels.
    _gapsCheck = new QCheckBox(tr("Gaps"), toolBar);
    _gapsCheck->setChecked(false);
    _gapsCheck->setToolTip(
        tr("Heat map of the estimated distance from each spot on the sheet to\n"
           "the nearest annotated fiber, counting fibers on neighbouring\n"
           "windings. Covers the annotated extent. Faint on fibers, strongest\n"
           "at the far end of the scale. Changing a setting rebuilds the map."));
    toolBar->addWidget(_gapsCheck);
    // The colour scale: 0, the ramp, and the distance the ramp tops out at.
    _gapLegendZero = new QLabel(QStringLiteral("0"), toolBar);
    toolBar->addWidget(_gapLegendZero);
    _gapLegend = new QLabel(toolBar);
    _gapLegend->setTextFormat(Qt::PlainText);
    toolBar->addWidget(_gapLegend);
    _gapSaturationSpin = new QDoubleSpinBox(toolBar);
    _gapSaturationSpin->setRange(kGapSaturationMinCm, kGapSaturationMaxCm);
    _gapSaturationSpin->setDecimals(1);
    _gapSaturationSpin->setSingleStep(0.1);
    _gapSaturationSpin->setValue(kGapSaturationDefaultCm);
    _gapSaturationSpin->setSuffix(tr(" cm"));
    toolBar->addWidget(_gapSaturationSpin);
    _gapFadeCheck = new QCheckBox(tr("Fade by"), toolBar);
    _gapFadeCheck->setChecked(kGapFadeDefault);
    _gapFadeCheck->setToolTip(
        tr("Fibers on other windings count less the farther away their\n"
           "winding is; beyond this many windings away they do not count.\n"
           "Off: every winding within reach counts at its sheet distance."));
    toolBar->addWidget(_gapFadeCheck);
    _gapFadeWindingsSpin = new QSpinBox(toolBar);
    _gapFadeWindingsSpin->setRange(0, kGapFadeWindingsMax);
    _gapFadeWindingsSpin->setValue(kGapFadeWindingsDefault);
    _gapFadeWindingsSpin->setSuffix(tr(" windings"));
    _gapFadeWindingsSpin->setToolTip(
        tr("How many windings away a fiber still counts, on either side\n"
           "(0: only fibers on the same winding count)."));
    toolBar->addWidget(_gapFadeWindingsSpin);
    toolBar->addSeparator();

    // The kollesis seams, read from the kollesis termination tags.
    _kollesisCheck = new QCheckBox(tr("Kollesis"), toolBar);
    _kollesisCheck->setObjectName(QStringLiteral("fiberMapKollesisCheck"));
    _kollesisCheck->setChecked(true);
    _kollesisCheck->setToolTip(
        tr("Mark the kollesis seams: H fibers tagged kollesis termination at\n"
           "their left end bound a sheet's start, at their right end its end.\n"
           "Terminations within the gap below group into one seam; each side's\n"
           "bound is the vertical through its mean position, the band between\n"
           "them is the overlap and the seam sits centred in it. The band above\n"
           "the winding ruler ticks every seam and lengths the sheet between\n"
           "them. Gaps that measure several sheets get predicted seams in amber,\n"
           "as do the sheets extrapolated past the last tagged seam."));
    toolBar->addWidget(_kollesisCheck);
    _kollesisGapSpin = new QDoubleSpinBox(toolBar);
    _kollesisGapSpin->setObjectName(QStringLiteral("fiberMapKollesisGapSpin"));
    _kollesisGapSpin->setRange(0.05, 5.0);
    _kollesisGapSpin->setDecimals(2);
    _kollesisGapSpin->setSingleStep(0.05);
    _kollesisGapSpin->setValue(0.75);
    _kollesisGapSpin->setSuffix(tr(" windings"));
    _kollesisGapSpin->setToolTip(
        tr("Terminations farther apart than this along the map start a new\n"
           "kollesis seam."));
    toolBar->addWidget(_kollesisGapSpin);
    _kollesisAheadSpin = new QSpinBox(toolBar);
    _kollesisAheadSpin->setObjectName(QStringLiteral("fiberMapKollesisAheadSpin"));
    _kollesisAheadSpin->setRange(0, 50);
    _kollesisAheadSpin->setValue(3);
    _kollesisAheadSpin->setSuffix(tr(" ahead"));
    _kollesisAheadSpin->setToolTip(
        tr("How many kollesis seams to predict past the last tagged one, one\n"
           "estimated sheet length apart (0: none). The estimate is the mean\n"
           "sheet length over the tagged seams' gaps; the amber band around each\n"
           "prediction is its spread, growing with the sheets stepped."));
    toolBar->addWidget(_kollesisAheadSpin);
    toolBar->addSeparator();
    _statusLabel =
        new QLabel(tr("press Update"), toolBar);
    toolBar->addWidget(_statusLabel);

    _tree = new QTreeWidget(this);
    _tree->setColumnCount(kTreeColumnCount);
    _tree->setHeaderLabels(treeHeaderLabels());
    _tree->setUniformRowHeights(true);
    _tree->setSelectionMode(QAbstractItemView::SingleSelection);
    // Everything but the annotation name takes only what it needs; the
    // annotation name gets the rest of the dock.
    for (int column = 0; column < kTreeAnnotationColumn; ++column) {
        _tree->header()->setSectionResizeMode(column, QHeaderView::ResizeToContents);
    }
    _tree->header()->setStretchLastSection(true);
    _totalLengthLabel = new QLabel(this);
    _totalLengthLabel->setObjectName(QStringLiteral("fiberMapTotalLengthLabel"));
    _totalLengthLabel->setTextInteractionFlags(Qt::TextSelectableByMouse);
    _totalLengthLabel->setToolTip(
        tr("Sum of the line lengths of every fiber the map was built from,\n"
           "placed or not. Centimetres when the annotation frame's voxel size\n"
           "is known, otherwise voxels."));
    _searchEdit = new QLineEdit(this);
    _searchEdit->setObjectName(QStringLiteral("fiberMapSearch"));
    _searchEdit->setPlaceholderText(tr("Search fibers by label or name"));
    _searchEdit->setClearButtonEnabled(true);
    _searchEdit->setToolTip(
        tr("Show only fibers whose label (dj-000412) or annotation name\n"
           "(dj_20260812T101010_000412) contains this text."));
    auto* dockBody = new QWidget(this);
    auto* dockLayout = new QVBoxLayout(dockBody);
    dockLayout->setContentsMargins(0, 0, 0, 0);
    dockLayout->setSpacing(2);
    dockLayout->addWidget(_totalLengthLabel);
    dockLayout->addWidget(_searchEdit);
    dockLayout->addWidget(_tree, 1);
    updateTotalLengthLabel();
    _fiberDock = new QDockWidget(tr("Fibers"), this);
    _fiberDock->setObjectName(QStringLiteral("fiberMapFiberDock"));
    _fiberDock->setFeatures(QDockWidget::DockWidgetMovable | QDockWidget::DockWidgetFloatable);
    _fiberDock->setWidget(dockBody);
    addDockWidget(Qt::LeftDockWidgetArea, _fiberDock);
    resizeDocks({_fiberDock}, {360}, Qt::Horizontal);

    _unplacedTree = new QTreeWidget(this);
    _unplacedTree->setObjectName(QStringLiteral("fiberMapUnplacedTree"));
    _unplacedTree->setHeaderLabels({tr("fiber"), tr("H/V"), tr("len"), tr("why"), tr("annotation")});
    _unplacedTree->setRootIsDecorated(false);
    _unplacedTree->setUniformRowHeights(true);
    _unplacedTree->setSelectionMode(QAbstractItemView::SingleSelection);
    _unplacedTree->setToolTip(tr("Fibers the map does not show. Double-click opens the fiber in the volume."));
    _unplacedDock = new QDockWidget(tr("Unplaced fibers"), this);
    _unplacedDock->setObjectName(QStringLiteral("fiberMapUnplacedDock"));
    _unplacedDock->setFeatures(QDockWidget::DockWidgetMovable | QDockWidget::DockWidgetFloatable |
                               QDockWidget::DockWidgetClosable);
    _unplacedDock->setWidget(_unplacedTree);
    addDockWidget(Qt::LeftDockWidgetArea, _unplacedDock);
    resizeDocks({_fiberDock, _unplacedDock}, {600, 200}, Qt::Vertical);
    _unplacedTree->setContextMenuPolicy(Qt::CustomContextMenu);
    connect(_unplacedTree, &QTreeWidget::customContextMenuRequested, this,
            [this](const QPoint& pos) { handleTreeContextMenu(_unplacedTree, pos); });
    connect(_unplacedTree, &QTreeWidget::itemDoubleClicked, this, [this](QTreeWidgetItem* item, int) {
        if (!item || !_controller) return;
        const uint64_t fiberId = item->data(0, Qt::UserRole).toULongLong();
        const std::string fileName = item->data(0, Qt::UserRole + 1).toString().toStdString();
        // Deferred: the gate can clear this very list.
        QMetaObject::invokeMethod(
            this,
            [this, fiberId, fileName]() {
                if (refreshStaleState() || !_controller) return;
                if (!_controller->storedFiberHasFileName(fiberId, fileName)) {
                    markStale(tr("Fibers changed — press Update"));
                    return;
                }
                emit openFiberAtControlPointRequested(fiberId, 0);
            },
            Qt::QueuedConnection);
    });

    // The scaffold solve. The dock only collects settings and shows the run
    // report; the solve runs in the native library on its own worker and is
    // saved in the store it solved.
    _solveController = new vc3d::fiber_map::ScaffoldSolveController(_state, this);
    // The saved solves live in the fiber store, which may be attached or
    // rerouted after this window was built: follow those changes rather than
    // waiting for the next layout to list the runs.
    if (_state) {
        connect(_state, &CState::storeRoutesChanged, this, [this]() { updateSolveFrame(); });
        // The frame a run would solve in follows the open volume until a
        // layout fixes it.
        connect(_state, &CState::volumeChanged, this,
                [this](const std::shared_ptr<Volume>&, const std::string&) { updateSolveFrame(); });
        connect(_state, &CState::objectStoreChanged, this,
                [this](const vc::objects::StoreSessionEvent&) { updateSolveFrame(); });
    }
    _solverPanel = new vc3d::fiber_map::ScaffoldSolverPanel(_solveController, this);
    _solverDock = new QDockWidget(tr("Graph solver"), this);
    _solverDock->setObjectName(QStringLiteral("fiberMapSolverDock"));
    _solverDock->setFeatures(QDockWidget::DockWidgetMovable | QDockWidget::DockWidgetFloatable |
                             QDockWidget::DockWidgetClosable);
    _solverDock->setWidget(_solverPanel);
    addDockWidget(Qt::RightDockWidgetArea, _solverDock);
    _runsPanel = new vc3d::fiber_map::ScaffoldRunsPanel(_solveController, this);
    _solvesDock = new QDockWidget(tr("Solves"), this);
    _solvesDock->setObjectName(QStringLiteral("fiberMapSolvesDock"));
    _solvesDock->setFeatures(QDockWidget::DockWidgetMovable | QDockWidget::DockWidgetFloatable |
                             QDockWidget::DockWidgetClosable);
    _solvesDock->setWidget(_runsPanel);
    addDockWidget(Qt::RightDockWidgetArea, _solvesDock);
    resizeDocks({_solverDock, _solvesDock}, {320, 320}, Qt::Horizontal);
    // The winding density a measured run reads: the package's own selected
    // Lasagna dataset, the one the annotation optimizes against. Resolved on
    // demand and on this thread, so a missing or unusable dataset is one
    // message in the dock rather than a half-measured run.
    // Captured here, opened on the solve's worker: the two openers of one
    // click share one open of the package's datasets.
    struct MeasurementDatasets {
        LineAnnotationController::FiberOptimizationInputSources sources;
        std::mutex mutex;
        bool opened = false;
        std::optional<LineAnnotationController::ResolvedFiberOptimizationInputs> inputs;
        QString error;
        const std::optional<LineAnnotationController::ResolvedFiberOptimizationInputs>& open(QString* why)
        {
            std::lock_guard lock(mutex);
            if (!opened) {
                inputs = LineAnnotationController::resolveFiberOptimizationInputs(sources, {}, {}, &error);
                opened = true;
            }
            if (!inputs && why) *why = error;
            return inputs;
        }
    };
    // One capture per click: both resolvers run back to back in startSolve,
    // within one turn of the event loop, and the next turn forgets it.
    const auto captured = [this]() {
        if (!_measurementDatasets) {
            auto fresh = std::make_shared<MeasurementDatasets>();
            if (_controller) fresh->sources = _controller->fiberOptimizationInputSources();
            // A run measures winding separations on the Lasagna dataset's
            // density (grad_mag), which predicted fiber normals do not have:
            // the annotation's choice of normals does not apply to it.
            fresh->sources.normalSource = "lasagna";
            _measurementDatasets = fresh;
            QTimer::singleShot(0, this, [this]() { _measurementDatasets.reset(); });
        }
        return std::static_pointer_cast<MeasurementDatasets>(_measurementDatasets);
    };
    _solveController->setWindingSampler([captured]() -> vc3d::fiber_map::ScaffoldSolveController::WindingSamplerOpener {
        return [datasets = captured()](QString* error) -> std::shared_ptr<vc::lasagna::LasagnaNormalSampler> {
            const auto& inputs = datasets->open(error);
            if (!inputs) return {};
            if (!inputs->baseNormalSampler && error) *error = tr("The package has no usable normal dataset.");
            return inputs->baseNormalSampler;
        };
    });
    // The sheet axis a fused run reads: the package's fiber-inference
    // prediction, sampled at the fibers' own vertices and weighted by its
    // presence there.
    _solveController->setAxisSampler([captured]() -> vc3d::fiber_map::ScaffoldSolveController::AxisSamplerOpener {
        return [datasets = captured()](QString* error,
                                       std::string* identity) -> vc::fiber_graph::ScaffoldAxisSampler {
        const auto& inputs = datasets->open(error);
        if (!inputs) return {};
        if (!inputs->fiberDataset) {
            if (error) *error = tr("The package has no usable fiber-inference dataset.");
            return {};
        }
        try {
            // The run hands over points in the annotation volume's voxels;
            // the package's fiber dataset is bound for tracing, whose working
            // points are trace voxels. Read through a binding of the same
            // prediction whose working points are the run's - otherwise every
            // sample lands in the wrong place and the prediction reads as
            // absent there.
            if (!(inputs->traceToBaseScale > 0))
                throw std::runtime_error("the fiber prediction states no usable trace scale");
            // Derived datasets read through the package dataset's caches, the
            // application's: a run reuses what the last run and the tracer
            // decoded, the difference between seconds and minutes on a remote
            // prediction.
            const auto prediction = std::make_shared<vc::lasagna::LasagnaDataset>(
                inputs->fiberDataset->atWorkingScale(
                    inputs->fiberDataset->manifest().workingToBaseScale / inputs->traceToBaseScale));
            auto sheet = std::make_shared<vc::lasagna::LasagnaDataset>(
                vc::lasagna::fiberSheetNormalDataset(*prediction));
            auto sampler = std::make_shared<vc::lasagna::LasagnaNormalSampler>(*sheet);
            auto arrays = std::make_shared<vc::lasagna::LasagnaGroupArrays>(*prediction, true);
            const auto presence = vc::lasagna::bindLasagnaChannel(*arrays, "presence");
            if (identity) {
                const auto& manifest = inputs->fiberDataset->manifest();
                *identity = manifest.manifestLocation.empty() ? manifest.manifestPath.string()
                                                              : manifest.manifestLocation;
            }
            return [prediction, sheet, sampler, arrays, presence](std::span<const vc::geometry::Point> points,
                                                      std::size_t workers) {
                std::vector<cv::Vec3d> xyz;
                std::vector<cv::Vec3f> xyzf;
                xyz.reserve(points.size());
                xyzf.reserve(points.size());
                for (const auto& point : points) {
                    xyz.emplace_back(point[0], point[1], point[2]);
                    xyzf.emplace_back(float(point[0]), float(point[1]), float(point[2]));
                }
                std::vector<vc::lasagna::NormalSampleWithDerivative> axes;
                (void)sampler->sampleNormalBatch(xyz, false, int(workers), axes);
                std::vector<std::vector<float>> presenceValues;
                vc::lasagna::sampleLasagnaVectorBatch({presence}, xyzf, presenceValues, false);
                std::vector<vc::fiber_graph::ScaffoldPredictedAxis> out(points.size());
                for (std::size_t i = 0; i < points.size(); ++i) {
                    if (i >= axes.size() || !axes[i].sample.valid) continue;
                    if (i >= presenceValues.size() || presenceValues[i].empty()) continue;
                    const auto& normal = axes[i].sample.normal;
                    out[i] = {{normal[0], normal[1], normal[2]}, double(presenceValues[i][0]), true};
                }
                return out;
            };
        } catch (const std::exception& problem) {
            if (error) *error = tr("The fiber-inference prediction could not be bound: %1")
                                    .arg(QString::fromUtf8(problem.what()));
            return {};
        }
        };
    });
    connect(_solverPanel, &vc3d::fiber_map::ScaffoldSolverPanel::solveRequested, this, [this]() {
        if (!_solveController || !_solverPanel) return;
        _solveController->startSolve(_solverPanel->request());
    });
    connect(_solveController, &vc3d::fiber_map::ScaffoldSolveController::statusMessage, this,
            [this](const QString& message) { setOperationStatus(message); });
    connect(_solverPanel, &vc3d::fiber_map::ScaffoldSolverPanel::iterativeToggled, this, [this](bool on) {
        if (on) startIterativeAnnotation();
        else stopIterativeAnnotation(tr("Iterative annotation stopped"));
    });
    // The next stretch is picked from the newest solve and the approvals as
    // they are now.
    connect(_solveController, &vc3d::fiber_map::ScaffoldSolveController::selectionChanged, this,
            [this]() { iterativeInputsChanged(); });
    connect(_solveController, &vc3d::fiber_map::ScaffoldSolveController::approvalsChanged, this,
            [this]() { iterativeInputsChanged(); });
    // A crossing given a neighbour state costs nothing any more.
    connect(_solveController, &vc3d::fiber_map::ScaffoldSolveController::constraintApprovalsChanged, this,
            [this]() { iterativeInputsChanged(); });
    _approvalPanel = new vc3d::fiber_map::ScaffoldApprovalPanel(_solveController, this);
    _approvalPanel->setLabelLookup([this](const std::string& uuid) -> QString {
        const auto found = _fiberIdByUuid.find(uuid);
        if (found == _fiberIdByUuid.end() || !_controller) return {};
        return _controller->fiberDisplayName(found->second);
    });
    _approvalDock = new QDockWidget(tr("Fiber and piece approval"), this);
    _approvalDock->setObjectName(QStringLiteral("fiberMapApprovalDock"));
    _approvalDock->setFeatures(QDockWidget::DockWidgetMovable | QDockWidget::DockWidgetFloatable |
                               QDockWidget::DockWidgetClosable);
    _approvalDock->setWidget(_approvalPanel);
    addDockWidget(Qt::RightDockWidgetArea, _approvalDock);
    connect(_approvalPanel, &vc3d::fiber_map::ScaffoldApprovalPanel::highlightRequested, this,
            [this](const vc3d::fiber_map::ScaffoldHighlight& highlight) { showScaffoldHighlight(highlight); });
    connect(_approvalPanel, &vc3d::fiber_map::ScaffoldApprovalPanel::hoverRequested, this,
            [this](const vc3d::fiber_map::ScaffoldHighlight& highlight) { showScaffoldHover(highlight); });
    connect(_approvalPanel, &vc3d::fiber_map::ScaffoldApprovalPanel::pieceActivated, this,
            [this](const std::string& fiber, std::int64_t from, std::int64_t to, double arcFrom, double arcTo) {
                openScaffoldPiece(fiber, from, to, arcFrom, arcTo);
            });
    connect(_approvalPanel, &vc3d::fiber_map::ScaffoldApprovalPanel::cycleActivated, this,
            [this](const vc3d::fiber_map::ScaffoldCycleOpen& cycle) { openScaffoldCycle(cycle); });
    connect(_approvalPanel, &vc3d::fiber_map::ScaffoldApprovalPanel::highlightModeChanged, this,
            [this]() { rebuildApprovalOverlay(); });
    // A changed approval layer (the approval window closed with changes)
    // solves again; while a solve runs, once more when it has finished.
    if (_controller) {
        // The approval window "Open this stretch" chooses from this list.
        _controller->setApprovalStretchProvider([this](uint64_t fiberId) {
            std::vector<std::pair<double, double>> out;
            if (!_approvalPanel || !_solveController) return out;
            std::string uuid;
            for (const auto& [candidate, id] : _fiberIdByUuid)
                if (id == fiberId) { uuid = candidate; break; }
            if (uuid.empty()) return out;
            const double runLength = scaffoldRunLength(uuid);
            const auto line = _controller->storedLineArcs(fiberId);
            for (auto [arcFrom, arcTo] : _approvalPanel->stretchArcs(uuid)) {
                // A stretch ends on the fiber's own ends at most.
                arcFrom = std::max(arcFrom, 0.0);
                if (runLength > 0.0) arcTo = std::min(arcTo, runLength);
                const auto first = line ? line->position(arcFrom, runLength) : std::nullopt;
                const auto last = line ? line->position(arcTo, runLength) : std::nullopt;
                if (first && last && *last > *first) out.emplace_back(*first, *last);
            }
            return out;
        });
        // The approval window's neighbour dropdowns: the fiber's crossings
        // in the selected solve, and the store write of one's state.
        const auto uuidOfFiber = [this](uint64_t fiberId) {
            for (const auto& [candidate, id] : _fiberIdByUuid)
                if (id == fiberId) return candidate;
            return std::string();
        };
        _controller->setApprovalCrossingAccess(
            [this, uuidOfFiber](uint64_t fiberId) {
                std::vector<LineAnnotationController::ApprovalCrossing> out;
                if (!_solveController) return out;
                const auto uuid = uuidOfFiber(fiberId);
                if (uuid.empty()) return out;
                std::map<std::string, double> costs;
                try {
                    costs = _solveController->crossingWindingCosts();
                } catch (const std::exception& problem) {
                    setOperationStatus(tr("The crossings' costs cannot be read: %1").arg(QString::fromUtf8(problem.what())));
                }
                for (const auto& crossing : _solveController->crossingsOf(uuid)) {
                    LineAnnotationController::ApprovalCrossing entry;
                    entry.crossing = crossing.crossing;
                    if (const auto cost = costs.find(crossing.crossing); cost != costs.end())
                        entry.windingCost = cost->second;
                    entry.arc = crossing.arc;
                    entry.otherArc = crossing.otherArc;
                    entry.otherUuid = crossing.otherUuid;
                    entry.estimateHalves = int(crossing.estimateHalves);
                    entry.solvedDistance = crossing.solvedDistance;
                    entry.measuredDistance = crossing.measuredDistance;
                    entry.signKnown = crossing.signKnown;
                    entry.state = crossing.state;
                    entry.otherLabel = QString::fromStdString(crossing.otherUuid).left(8);
                    const auto place =
                        placeScaffoldCrossing(fiberId, uuid, crossing.arc, crossing.otherUuid, crossing.otherArc);
                    if (!place) continue;
                    entry.linePosition = place->linePosition;
                    entry.otherPoint = place->otherPoint;
                    out.push_back(std::move(entry));
                }
                return out;
            },
            [this](uint64_t, const LineAnnotationController::ApprovalCrossing& crossing, int state) {
                if (!_solveController) return tr("no solve is selected");
                return _solveController->setCrossingApproval(crossing.crossing, state);
            });
        connect(_controller, &LineAnnotationController::iterativeAnnotationStopRequested, this,
                [this](const QString& surface) {
                    if (_iterative && _iterative->surface == surface.toStdString())
                        stopIterativeAnnotation(tr("Iterative annotation stopped"));
                });
        connect(_controller, &LineAnnotationController::approvalWindowClosed, this,
                [this](const QString& surface) {
                    if (!_iterative || _iterative->surface != surface.toStdString()) return;
                    Logger()->info("iterative annotation: window closed, {} prepared",
                                   _iterative->prepared ? "a stretch is" : "nothing is");
                    _iterative->surface.clear();
                    _iterative->openWhenReady = true;
                    // The stretch prepared meanwhile opens at once, one solve
                    // behind: what the closed window changed is read back and
                    // solved in the background, and feeds the stretch after it.
                    if (_iterative->prepared) openPreparedIterativeStretch();
                    else setOperationStatus(tr("Iterative annotation: the next stretch is still being prepared"));
                });
        connect(_controller, &LineAnnotationController::fiberApprovalChanged, this, [this](const QString&) {
            // The windows of a cycle close together: one solve for all of them.
            if (_approvalChangePending) return;
            _approvalChangePending = true;
            QTimer::singleShot(0, this, [this]() {
                _approvalChangePending = false;
                if (!_solveController || !_solverPanel) return;
                // The list takes the new approvals in as soon as they are read
                // (on a worker), before the solve.
                _solveController->reloadApprovalsInBackground();
                if (_solveController->busy()) {
                    _solveAgainWhenIdle = true;
                    setOperationStatus(tr("Approval changed - solving again when the running solve has finished"));
                    return;
                }
                setOperationStatus(tr("Approval changed - solving again"));
                _solveController->startSolve(_solverPanel->request());
            });
        });
        connect(_solveController, &vc3d::fiber_map::ScaffoldSolveController::busyChanged, this, [this](bool busy) {
            if (busy || !_solveAgainWhenIdle || !_solverPanel) return;
            _solveAgainWhenIdle = false;
            QTimer::singleShot(0, this, [this]() {
                if (_solveController && !_solveController->busy()) _solveController->startSolve(_solverPanel->request());
            });
        });
    }
    connect(_solveController, &vc3d::fiber_map::ScaffoldSolveController::selectionChanged, this,
            [this]() { updateFollowedSolve(); });

    // The dock layout is saved by CWindow, which needs to hear about a move:
    // these docks are this window's, not the main window's.
    for (auto* dock : findChildren<QDockWidget*>()) {
        connect(dock, &QDockWidget::topLevelChanged, this, [this]() { emit dockLayoutChanged(); });
        connect(dock, &QDockWidget::dockLocationChanged, this, [this]() { emit dockLayoutChanged(); });
        connect(dock, &QDockWidget::visibilityChanged, this, [this]() { emit dockLayoutChanged(); });
    }

    // Match the workaround used by Main's other movable docks. On Wayland,
    // Qt can retain a failed mouse grab after a dock drag and stop delivering
    // mouse events until that grab is explicitly released.
    if (QGuiApplication::platformName() == QLatin1String("wayland")) {
        auto releaseStaleMouseGrab = []() {
            QTimer::singleShot(100, []() {
                if (auto* grabber = QWidget::mouseGrabber())
                    grabber->releaseMouse();
                for (auto* window : QGuiApplication::topLevelWindows())
                    window->setMouseGrabEnabled(false);
            });
        };
        connect(_fiberDock, &QDockWidget::topLevelChanged, this, releaseStaleMouseGrab);
        connect(_fiberDock, &QDockWidget::dockLocationChanged, this, releaseStaleMouseGrab);
    }

    connect(_gapsCheck, &QCheckBox::toggled, this, &FiberMapWorkspace::handleGapsToggled);
    connect(_gapSaturationSpin, &QDoubleSpinBox::valueChanged, this,
            [this](double) { handleGapParamsChanged(); });
    connect(_gapFadeCheck, &QCheckBox::toggled, this,
            [this](bool) { handleGapParamsChanged(); });
    connect(_gapFadeWindingsSpin, &QSpinBox::valueChanged, this,
            [this](int) { handleGapParamsChanged(); });
    connect(_kollesisCheck, &QCheckBox::toggled, this,
            [this](bool) { rebuildKollesisOverlay(); });
    connect(_kollesisGapSpin, &QDoubleSpinBox::valueChanged, this,
            [this](double) { rebuildKollesisOverlay(); });
    connect(_kollesisAheadSpin, &QSpinBox::valueChanged, this,
            [this](int) { rebuildKollesisOverlay(); });
    updateGapLegend();
    // Shift held at the click asks for the from-scratch rebuild (the
    // memoization check's other half); the plain click is the memoized Update.
    connect(_updateButton, &QPushButton::clicked, this, [this]() {
        requestRebuild(QGuiApplication::keyboardModifiers().testFlag(Qt::ShiftModifier));
    });
    connect(_view, &FiberMapView::clicked, this, &FiberMapWorkspace::handleSceneClick);
    connect(_view, &FiberMapView::zoomed, this,
            &FiberMapWorkspace::updateLabelChipVisibility);
    connect(_view, &FiberMapView::controlPointMenuRequested,
            this, &FiberMapWorkspace::handleControlPointMenu);
    connect(_searchEdit, &QLineEdit::textChanged, this,
            [this](const QString&) { applyTreeFilter(); });
    _tree->setContextMenuPolicy(Qt::CustomContextMenu);
    connect(_tree, &QTreeWidget::customContextMenuRequested, this,
            [this](const QPoint& pos) { handleTreeContextMenu(_tree, pos); });
    connect(_tree, &QTreeWidget::currentItemChanged, this,
            [this](QTreeWidgetItem* current, QTreeWidgetItem*) {
                if (_syncingSelection || !current) {
                    return;
                }
                // Read off the item before anything can invalidate it: the
                // verdict below may call for clearLayout(), which clears the tree
                // and so deletes `current` while this emission is still being
                // delivered.
                const uint64_t fiberId = current->data(0, Qt::UserRole).toULongLong();
                const QVariant errorExtent = current->data(0, kErrorExtentRole);
                if (fiberId == 0 && !errorExtent.isValid()) {
                    return;
                }
                // Choosing a row is moving on from a waiting Link (before the
                // stale gate below, which returns on the map it waits for).
                cancelAutoLinkResume();
                // The same gate the scene click and the control-point menu use;
                // acting on a map whose dependencies moved is showing a wrong
                // picture, not a late one. Evaluated here and applied on the next
                // turn of the event loop, because the destructive half cannot run
                // from inside the tree's own signal.
                const auto verdict = evaluateDependencies();
                if (verdict.action != StaleVerdict::Action::Fresh) {
                    // Re-evaluated inside the callback rather than carried into it:
                    // anything could change between the two, and applying a stale
                    // verdict could announce a new package's layout current.
                    QMetaObject::invokeMethod(
                        this, [this]() { refreshStaleState(); },
                        Qt::QueuedConnection);
                    return;
                }
                if (errorExtent.isValid()) {
                    // An error entry: bring its mark into view - both rings
                    // of a suspect link, which can sit far apart - zooming
                    // out only when the current zoom cannot hold them. The
                    // fibers are its children, one click away.
                    const QRectF extent = errorExtent.toRectF();
                    const QRectF visible =
                        _view->mapToScene(_view->viewport()->rect()).boundingRect();
                    if (extent.width() > visible.width() * 0.8 ||
                        extent.height() > visible.height() * 0.8) {
                        const double margin =
                            0.15 * std::max(extent.width(), extent.height());
                        _view->fitInView(extent.adjusted(-margin, -margin, margin, margin),
                                         Qt::KeepAspectRatio);
                        updateLabelChipVisibility();
                    } else {
                        panIntoView({extent});
                    }
                    return;
                }
                setHighlightedFiber(fiberId);
                const auto entry = _entries.constFind(fiberId);
                if (entry != _entries.constEnd()) panIntoView({fiberBounds(entry->fiber)});
            });

    // Nothing is connected to the controller or to CState on purpose. A workspace
    // that may never be opened must cost annotation work nothing — in particular
    // no filesystem work from anyone else's change handlers — and a slot here
    // would have to either do the work or defer it anyway.
    //
    // Instead the controller keeps counters that are cheap to bump, and this
    // compares them at the moments it matters: on show, on rebuild, before
    // acting on a click or a fiber-list selection — and, while the tab is
    // visible, on a light poll, so the automatic update notices changes even
    // when the user is not touching the map. A hidden tab costs nothing: the
    // poll stops with hideEvent and showEvent's refresh covers the gap.
    _stalePollTimer = new QTimer(this);
    _stalePollTimer->setInterval(1000);
    connect(_stalePollTimer, &QTimer::timeout, this, [this]() {
        // Cheap: it only reloads when the fiber store the runs live in
        // changed, and it needs no layout.
        updateSolveFrame();
        if (_rebuildQueue.state() !=
                vc3d::fiber_map::FiberMapRebuildQueue::State::Idle ||
            !_layoutBuilt) {
            return;
        }
        refreshStaleState();
    });

    // The rebuild worker: a private one-thread pool (no starvation from the
    // global pool's other users, bounded teardown) and a watcher that hands
    // the finished job back on the GUI thread. The watcher is parented, so
    // its connection dies with the workspace.
    _rebuildPool.setMaxThreadCount(1);
    _rebuildWatcher =
        new QFutureWatcher<std::shared_ptr<RebuildJobResult>>(this);
    connect(_rebuildWatcher,
            &QFutureWatcher<std::shared_ptr<RebuildJobResult>>::finished, this,
            [this]() {
                // result() rethrows an exception the future stored if one
                // escaped the callable itself (runRebuildJob() catches
                // everything, so this is the transport layer only). Letting
                // it escape a slot is unsupported and would strand the queue
                // in Running with the buttons disabled.
                try {
                    applyRebuild(_rebuildWatcher->result());
                } catch (...) {
                    Logger()->error(
                        "Fiber map: rebuild result transport failed");
                    markStale(tr("rebuild failed — press Update"));
                    _rebuildQueue.beginApply();
                    finishRebuild();
                }
            });
    _snapshotWatcher = new QFutureWatcher<void>(this);
    connect(_snapshotWatcher, &QFutureWatcher<void>::finished, this, [this]() {
        if (_rebuildMonitor && _rebuildMonitor->cancelled()) {
            // Taken back while the fibers were being read: nothing was built,
            // so the map stands as it was and says it is behind.
            _pendingRebuild.reset();
            _snapshotDecode.reset();
            markStale(tr("update cancelled — press Update"));
            _rebuildQueue.beginApply();
            finishRebuild();
            return;
        }
        try {
            continueRebuild();
        } catch (...) {
            Logger()->error("Fiber map: rebuild continuation failed");
            markStale(tr("rebuild failed — press Update"));
            _rebuildQueue.beginApply();
            finishRebuild();
        }
    });
    _progressMarquee = new QTimer(this);
    _progressMarquee->setInterval(30);
    connect(_progressMarquee, &QTimer::timeout, this,
            [this]() { tickRebuildProgress(); });

    rebuildScene(tr("press Update"));
}

FiberMapWorkspace::~FiberMapWorkspace()
{
    // No new starts, pending dropped, and any in-flight publication refused
    // by the epoch; the wait is only for the private pool's clean teardown -
    // the worker owns its own data. The wait is bounded by one solve (a few
    // seconds at worst): buildGlobalLayout() has no cancellation point, and
    // the alternative - detaching the pool - would trade a bounded pause on
    // close for an unowned thread outliving the application's teardown.
    _rebuildQueue.shutdown();
    if (_stalePollTimer) {
        _stalePollTimer->stop();
    }
    if (_progressMarquee) {
        _progressMarquee->stop();
    }
    if (_rebuildWatcher) {
        _rebuildWatcher->disconnect(this);
    }
    if (_snapshotWatcher) {
        _snapshotWatcher->disconnect(this);
    }
    _rebuildPool.waitForDone();
}

double FiberMapWorkspace::sceneXOf(double layoutXVx) const
{
    return vc3d::fiber_map::sheetDistanceMonotoneVx(vc3d::fiber_map::sheetModelOf(_layout),
                                                    layoutXVx);
}

double FiberMapWorkspace::sceneVxPerCm() const
{
    return kUmPerCm / _voxelSizeUm.value_or(kAssumedVoxelSizeUm);
}

QString FiberMapWorkspace::formatMapLength(double valueVx) const
{
    // The layout works in voxels, so the voxel count is exactly what it computed;
    // only the trip to centimetres needs a voxel size. Whole voxels here: these
    // are map distances (gap saturation, ruler spans), not fiber lengths.
    return vc3d::fiber_length::formatLength(valueVx, _voxelSizeUm, /*vxDecimals=*/0);
}

void FiberMapWorkspace::updateTotalLengthLabel()
{
    if (!_totalLengthLabel) {
        return;
    }
    if (!_layoutBuilt) {
        // No layout: the store's own catalog lengths, which is what the list
        // beneath this label is showing.
        double storeVx = 0.0;
        for (const auto& row : _storeFibers)
            if (std::isfinite(row.lengthVx)) storeVx += row.lengthVx;
        _totalLengthLabel->setText(
            _storeFibers.empty()
                ? tr("Total fiber length: -")
                : tr("Total fiber length: %1  (%2 fibers in the store, not laid out)")
                      .arg(vc3d::fiber_length::formatLength(storeVx, _voxelSizeUm))
                      .arg(_storeFibers.size()));
        return;
    }
    double totalVx = 0.0;
    for (const auto& [id, lengthVx] : _fiberLengthVx) {
        if (std::isfinite(lengthVx)) {
            totalVx += lengthVx;
        }
    }
    _totalLengthLabel->setText(
        tr("Total fiber length: %1  (%2 fibers)")
            .arg(vc3d::fiber_length::formatLength(totalVx, _voxelSizeUm))
            .arg(_fiberLengthVx.size()));
}

vc3d::fiber_map::kollesis::Model FiberMapWorkspace::buildKollesisModel() const
{
    using vc3d::fiber_map::kollesis::Termination;
    std::vector<Termination> terminations;
    for (const vc3d::fiber_map::GlobalPlacedFiber& placed : _layout.fibers) {
        const vc3d::fiber_map::PlacedFiber& fiber = placed.fiber;
        // Only H fibers run along the sheet; a V fiber's two ends sit at
        // nearly one x and say nothing about which side of a seam they are.
        if (fiber.hvTag != 'H' || fiber.controlPoints.size() < 2) {
            continue;
        }
        const std::size_t last = fiber.controlPoints.size() - 1;
        const double xFirst = fiber.controlPoints.front().x();
        const double xLast = fiber.controlPoints.back().x();
        for (const std::size_t index : {std::size_t{0}, last}) {
            if (index >= fiber.kollesisTerminations.size() ||
                !fiber.kollesisTerminations[index]) {
                continue;
            }
            // Placed control points are (map x, +z).
            const QPointF& point = fiber.controlPoints[index];
            Termination termination;
            termination.fiberId = fiber.id;
            termination.controlIndex = static_cast<int>(index);
            termination.xMapVx = point.x();
            termination.xSceneVx = sceneXOf(point.x());
            termination.zVx = point.y();
            // The end at the smaller x is where the sheet starts.
            termination.left = index == 0 ? xFirst <= xLast : xLast < xFirst;
            terminations.push_back(termination);
        }
    }
    vc3d::fiber_map::kollesis::Params params;
    params.gapWindings = _kollesisGapSpin ? _kollesisGapSpin->value() : 0.75;
    params.windingWidthVx = 2.0 * M_PI * _layout.rRefVx;
    params.predictInterior = true;
    params.extrapolateCount = _kollesisAheadSpin ? _kollesisAheadSpin->value() : 0;
    return vc3d::fiber_map::kollesis::buildModel(std::move(terminations), params);
}

void FiberMapWorkspace::rebuildKollesisOverlay()
{
    for (QGraphicsItem* item : _kollesisItems) {
        _scene->removeItem(item);
        delete item;
    }
    _kollesisItems.clear();
    _rulerModel.kollesis.clear();
    _kollesisModel = {};
    const bool haveLayout = _layoutBuilt && !_layout.fibers.empty();
    if (haveLayout) {
        // The seams may reach past the layout (extrapolated predictions
        // above all); the rulers' run, the scene rect and the fit follow
        // them. Start from the layout's own extent each time.
        _kollesisReach = QRectF();
        _rulerModel.extentLeftSceneX = _contentRect.left();
        _rulerModel.extentRightSceneX = _contentRect.right();
    }
    const bool wanted = _kollesisCheck && _kollesisCheck->isChecked();
    if (!wanted || !haveLayout) {
        _view->setRulerModel(_rulerModel);
        if (haveLayout) {
            applySceneRect();
        }
        return;
    }
    _kollesisModel = buildKollesisModel();
    const vc3d::fiber_map::kollesis::Model& model = _kollesisModel;
    // Scene y is -z; the ruler model holds the scroll extent the seams span.
    const double topY = _rulerModel.extentTopSceneY;
    const double bottomY = _rulerModel.extentBottomSceneY;
    const auto formatVx = [this](double lengthVx) {
        return vc3d::fiber_length::formatLength(lengthVx, _voxelSizeUm, 0);
    };

    QPen boundPen(kollesisColor(180));
    boundPen.setWidthF(1.2);
    boundPen.setCosmetic(true);
    QPen seamPen(kollesisColor(235));
    seamPen.setWidthF(1.0);
    seamPen.setCosmetic(true);
    seamPen.setStyle(Qt::DashLine);
    const QBrush bandBrush(kollesisColor(48));
    QPen predictedPen(kollesisPredictionColor(225));
    predictedPen.setWidthF(1.2);
    predictedPen.setCosmetic(true);
    predictedPen.setStyle(Qt::DotLine);
    const QBrush predictedBrush(kollesisPredictionColor(32));

    const auto addVertical = [&](double x, const QPen& pen, const QString& tip) {
        auto* line = _scene->addLine(x, topY, x, bottomY, pen);
        line->setZValue(kKollesisLineZ);
        line->setToolTip(tip);
        _kollesisItems.push_back(line);
    };
    const auto addBand = [&](double x0, double x1, const QBrush& brush, const QString& tip) {
        auto* band = _scene->addRect(QRectF(QPointF(x0, topY), QPointF(x1, bottomY)).normalized(),
                                     QPen(Qt::NoPen), brush);
        band->setZValue(kKollesisBandZ);
        band->setToolTip(tip);
        _kollesisItems.push_back(band);
    };

    const vc3d::fiber_map::kollesis::SheetStatistics& stats = model.statistics;
    QString statsLine;
    if (stats.valid()) {
        statsLine = tr("Sheet length %1 ± %2 over %3 gaps")
                        .arg(formatVx(stats.unitLengthVx), formatVx(stats.spreadVx))
                        .arg(model.sheetLengthVx.size());
    }

    for (std::size_t i = 0; i < model.seams.size(); ++i) {
        const vc3d::fiber_map::kollesis::Seam& seam = model.seams[i];
        const bool hasNext = i + 1 < model.seams.size();
        QString tip = tr("Kollesis %1: %2 left, %3 right terminations")
                          .arg(i + 1)
                          .arg(seam.left ? seam.left->count : 0)
                          .arg(seam.right ? seam.right->count : 0);
        if (!seam.hasBand()) {
            tip += tr("\nOne side only: the seam is drawn as a line, not a band.");
        }
        if (hasNext) {
            tip += tr("\nGap to the next seam: %1").arg(formatVx(model.sheetLengthVx[i]));
            if (stats.valid() && stats.sheetCounts[i] >= 2) {
                tip += tr(", read as %1 sheets").arg(stats.sheetCounts[i]);
            }
        }
        if (!statsLine.isEmpty()) {
            tip += QLatin1Char('\n') + statsLine;
        }
        if (seam.hasBand()) {
            addBand(seam.left->xVx, seam.right->xVx, bandBrush, tip);
            addVertical(seam.left->xVx, boundPen, tip);
            addVertical(seam.right->xVx, boundPen, tip);
            addVertical(seam.xVx(), seamPen, tip);
        } else {
            addVertical(seam.xVx(), boundPen, tip);
        }
        FiberMapRulerModel::KollesisMark mark;
        mark.xVx = seam.xVx();
        mark.predicted = false;
        _rulerModel.kollesis.push_back(mark);
    }

    for (const vc3d::fiber_map::kollesis::PredictedSeam& prediction : model.predicted) {
        QString tip = prediction.extrapolated
            ? tr("Predicted kollesis: %1 sheets past the last tagged seam")
                  .arg(prediction.step)
            : tr("Predicted kollesis: sheet %1 of %2 between seams %3 and %4, "
                 "where no termination is tagged")
                  .arg(prediction.step)
                  .arg(stats.sheetCounts[static_cast<std::size_t>(prediction.gapIndex)])
                  .arg(prediction.gapIndex + 1)
                  .arg(prediction.gapIndex + 2);
        if (prediction.spreadVx > 0.0) {
            tip += tr("\n± %1").arg(formatVx(prediction.spreadVx));
        }
        if (!statsLine.isEmpty()) {
            tip += QLatin1Char('\n') + statsLine;
        }
        if (prediction.spreadVx > 0.0) {
            addBand(prediction.xVx - prediction.spreadVx, prediction.xVx + prediction.spreadVx,
                    predictedBrush, tip);
        }
        addVertical(prediction.xVx, predictedPen, tip);
        FiberMapRulerModel::KollesisMark mark;
        mark.xVx = prediction.xVx;
        mark.predicted = true;
        _rulerModel.kollesis.push_back(mark);
    }

    // The bar reads tagged and predicted seams as one ascending sequence,
    // with the length between each neighbouring pair.
    std::sort(_rulerModel.kollesis.begin(), _rulerModel.kollesis.end(),
              [](const FiberMapRulerModel::KollesisMark& a,
                 const FiberMapRulerModel::KollesisMark& b) { return a.xVx < b.xVx; });
    for (std::size_t i = 0; i < _rulerModel.kollesis.size(); ++i) {
        _rulerModel.kollesis[i].toNextVx =
            i + 1 < _rulerModel.kollesis.size()
                ? _rulerModel.kollesis[i + 1].xVx - _rulerModel.kollesis[i].xVx
                : std::numeric_limits<double>::quiet_NaN();
    }

    // Everything drawn above, bands and lines alike, lies within the x range
    // of the items; where that leaves the layout, the rulers run on, the
    // scene rect grows so the view can pan there and the fit frames it.
    double reachLeft = _contentRect.left();
    double reachRight = _contentRect.right();
    for (const QGraphicsItem* item : _kollesisItems) {
        const QRectF bounds = item->sceneBoundingRect();
        reachLeft = std::min(reachLeft, bounds.left());
        reachRight = std::max(reachRight, bounds.right());
    }
    if (reachLeft < _contentRect.left() || reachRight > _contentRect.right()) {
        _kollesisReach = QRectF(QPointF(reachLeft, _contentRect.top()),
                                QPointF(reachRight, _contentRect.bottom()));
        _rulerModel.extentLeftSceneX = reachLeft;
        _rulerModel.extentRightSceneX = reachRight;
    }
    _view->setRulerModel(_rulerModel);
    applySceneRect();
}

QRectF FiberMapWorkspace::framedRect() const
{
    return _kollesisReach.isNull() ? _contentRect : _contentRect.united(_kollesisReach);
}

void FiberMapWorkspace::applySceneRect()
{
    // Panning stops at the scene rect, so the rect runs wider than the content:
    // zoomed in, the map's edges can be dragged away from the viewport edge
    // instead of being pinned to it.
    const QRectF framed = framedRect();
    const double xMargin =
        std::max(0.25 * framed.width(), kMinSceneMarginCm * sceneVxPerCm());
    _scene->setSceneRect(framed.adjusted(-xMargin, 0.0, xMargin, 0.0));
}

QString FiberMapWorkspace::withCachedUmbilicusStatus(const QString& status)
{
    const auto dependency =
        _controller ? _controller->umbilicusDependency() : vc3d::fiber_map::UmbilicusDependency{};
    if (!_umbilicusStatusValid || dependency != _umbilicusStatusDependency) {
        _umbilicusStatusText = withUmbilicusStatus(QString(), _controller);
        _umbilicusStatusDependency = dependency;
        _umbilicusStatusValid = true;
    }
    return status + _umbilicusStatusText;
}

void FiberMapWorkspace::showStale(const QString& reason)
{
    _staleReason = reason;
    if (_statusLabel) {
        _statusLabel->setStyleSheet({});
        _statusLabel->setText(composeStatus(withCachedUmbilicusStatus(reason)));
    }
}

QString FiberMapWorkspace::composeStatus(const QString& floor) const
{
    if (_operationStatus.isEmpty()) {
        return floor;
    }
    if (floor.isEmpty()) {
        return _operationStatus;
    }
    return _operationStatus + QStringLiteral(" · ") + floor;
}

void FiberMapWorkspace::redrawStatus()
{
    // Re-shows whatever the line's floor is right now, composed with the
    // operation message. The floor's own writers (showStale, publication,
    // the selection) each compose too; this is for a message change alone.
    if (!_statusLabel) {
        return;
    }
    if (!_staleReason.isEmpty()) {
        showStale(_staleReason);
        return;
    }
    if (!_layoutBuilt) {
        _statusLabel->setStyleSheet({});
        _statusLabel->setText(composeStatus(withCachedUmbilicusStatus(
            _restingReason.isEmpty() ? tr("press Update") : _restingReason)));
        return;
    }
    updateSelectionStatus();
}

void FiberMapWorkspace::setOperationStatus(const QString& message)
{
    _operationStatus = message;
    redrawStatus();
}

void FiberMapWorkspace::clearOperationStatus()
{
    if (_operationStatus.isEmpty()) {
        return;
    }
    _operationStatus.clear();
    redrawStatus();
}

void FiberMapWorkspace::markStale(const QString& reason)
{
    // The latching form, for staleness asserted rather than derived — the
    // invariant-violation defenses. The latched wording is kept in its own
    // field: a higher-priority derived reason (a voxel-size change, say) may
    // be displayed over it and later revert, and the latch must resurface
    // with its original wording rather than whatever the label last said.
    // Nothing in the dependency sets can prove it wrong, so it survives until
    // the layout it describes is rebuilt or cleared. Derived staleness goes
    // through applyStaleVerdict() instead and clears itself when its cause
    // reverts.
    _latchedReason = reason;
    showStale(reason);
}

void FiberMapWorkspace::clearLayout(const QString& reason)
{
    // Emptying the layout first is what makes rebuildScene() draw the reason
    // instead of geometry; it also owns tearing down the items, the entries and
    // the highlight, so none of that is repeated here.
    _layout = {};
    _layoutUmbilicusCenters.clear();
    _endpointReviews.clear();
    _gapField.reset();
    _pendingGapTiles.clear();
    _gapPublishedWanted = false;
    _gapPublishedError.clear();
    _gapTiles.clear();
    _layoutGeneration = 0;
    _layoutAnnotationVolume.clear();
    _layoutUmbilicusDependency = {};
    _layoutPackageGeneration = 0;
    _layoutUmbilicusGeneration = 0;
    _layoutBuilt = false;
    _layoutCache.clear();
    _haveLastDigests = false;
    // An in-flight build started in a world this clear just removed; the
    // epoch bump refuses its publication.
    _rebuildQueue.invalidate();
    _voxelSizeUm.reset();
    _fiberLengthVx.clear();
    updateGapLegend();
    _scrollZMaxVx = 0.0;
    // A fresh fit belongs to the next layout, which is not this one's frame.
    _viewFitted = false;
    // Whatever was cached about the umbilicus described the old package.
    _umbilicusStatusValid = false;
    // Nothing is built any more, so nothing is stale: every check early-outs
    // until the next rebuild. The reason becomes the resting status instead,
    // so it also survives a later fresh verdict re-applying that status. The
    // latch goes with the layout it described.
    _staleReason.clear();
    _latchedReason.clear();
    // The fibers the message was about are gone with the layout.
    _operationStatus.clear();
    cancelAutoLinkResume();
    if (_tree) {
        _tree->clear();
        // The store's fibers are still there even when the map is not.
        rebuildStoreTree();
    }
    rebuildUnplacedTree();
    updateTotalLengthLabel();
    rebuildScene(reason);
    _restingReason = reason;
    _freshStatus = withCachedUmbilicusStatus(reason);
    _freshStatusStyle.clear();
    if (_statusLabel) {
        _statusLabel->setStyleSheet(_freshStatusStyle);
        _statusLabel->setText(_freshStatus);
    }
}

vc3d::fiber_map::FiberMapDependencies
FiberMapWorkspace::currentDependencies() const
{
    vc3d::fiber_map::FiberMapDependencies deps;
    if (!_controller) {
        return deps;
    }
    deps.fiberGeneration = _controller->fiberDataGeneration();
    deps.packageGeneration = _controller->packageGeneration();
    deps.umbilicusGeneration = _controller->umbilicusGeneration();
    deps.umbilicusDependency = _controller->umbilicusDependency();
    if (const auto& annotation = _state->annotationVolume()) {
        deps.annotationVolume = QString::fromStdString(annotation->volume);
        deps.voxelSizeUm = annotation->voxelSizeUm;
    }
    deps.catalogOrientation = catalogOrientationKey(_controller->fiberMapCatalogVolume());
    return deps;
}

vc3d::fiber_map::FiberMapDependencies
FiberMapWorkspace::layoutDependencies() const
{
    vc3d::fiber_map::FiberMapDependencies deps;
    deps.fiberGeneration = _layoutGeneration;
    deps.packageGeneration = _layoutPackageGeneration;
    deps.umbilicusGeneration = _layoutUmbilicusGeneration;
    deps.umbilicusDependency = _layoutUmbilicusDependency;
    deps.annotationVolume = _layoutAnnotationVolume;
    deps.voxelSizeUm = _voxelSizeUm;
    deps.catalogOrientation = _layoutCatalogOrientation;
    return deps;
}

vc3d::fiber_map::StaleVerdict FiberMapWorkspace::evaluateDependencies() const
{
    // Nothing built compares against nothing (the verdict says so too);
    // gathering the current dependencies first would still cost the frame
    // derivation and the umbilicus fingerprint's stats on every gate.
    if (!_controller || !_layoutBuilt) {
        return {};
    }
    return vc3d::fiber_map::staleVerdictFor(
        layoutDependencies(),
        currentDependencies(),
        _layoutBuilt,
        _latchedReason);
}

bool FiberMapWorkspace::applyStaleVerdict(const StaleVerdict& verdict)
{
    switch (verdict.action) {
    case StaleVerdict::Action::ClearLayout:
        clearLayout(verdict.reason);
        return true;
    case StaleVerdict::Action::MarkStale:
        // Unconditionally, not only when the reason text changed: the line also
        // carries the cached umbilicus suffix, and a fingerprint change under an
        // unchanged higher-priority reason must still refresh what that suffix
        // names. showStale() is idempotent when nothing moved.
        if ((verdict.cause == StaleVerdict::Cause::Fibers ||
             verdict.cause == StaleVerdict::Cause::Umbilicus) &&
            isVisible()) {
            scheduleAutoUpdate();
            // The banner reflects that no user action is needed: the update
            // is already on its way.
            QString reason = verdict.reason;
            reason.replace(tr("press Update"), tr("updating…"));
            showStale(reason);
        } else {
            showStale(verdict.reason);
        }
        return true;
    case StaleVerdict::Action::Fresh:
        // Derived staleness whose cause reverted — a setting moved back, one
        // scan's volume switched away and back. A latched reason cannot land
        // here: evaluateDependencies() feeds _latchedReason in and the verdict
        // stays MarkStale until a rebuild or clear.
        if (!_staleReason.isEmpty() && _layoutBuilt) {
            _staleReason.clear();
            // The fresh floor with the selection (and the operation message).
            updateSelectionStatus();
        }
        // A Link waiting for a fresh layout (resumeAutoLinkAfterPublish
        // kept it while the layout was stale) gets its chance here too:
        // freshness can return without a rebuild (a volume switched away
        // and back), and then no publication would ever retry it.
        resumeAutoLinkAfterPublish();
        break;
    }
    return false;
}

bool FiberMapWorkspace::refreshStaleState()
{
    return applyStaleVerdict(evaluateDependencies());
}

namespace
{
constexpr const char* kRebuildProgressOverlayName = "fiberMapRebuildProgress";
// The bar's track, under the fill: at 0 % the button still reads as a
// progress bar rather than an unchanged button.
constexpr const char* kRebuildProgressTrackName = "fiberMapRebuildTrack";
} // namespace

void FiberMapWorkspace::startRebuildProgress(QPushButton* button)
{
    _progressButton = button;
    _progressPhase = 0;
    if (_progressMarquee) {
        _progressMarquee->start();
    }
    tickRebuildProgress();
}

void FiberMapWorkspace::tickRebuildProgress()
{
    QPushButton* button = _progressButton;
    if (button == nullptr) {
        return;
    }
    auto* overlay =
        button->findChild<QWidget*>(QLatin1String(kRebuildProgressOverlayName),
                                    Qt::FindDirectChildrenOnly);
    if (overlay == nullptr) {
        overlay = new QWidget(button);
        overlay->setObjectName(QLatin1String(kRebuildProgressOverlayName));
        // Purely decorative: never intercept the click it reports on.
        overlay->setAttribute(Qt::WA_TransparentForMouseEvents, true);
        overlay->setStyleSheet(QStringLiteral(
            "background-color: rgba(80, 150, 255, 110); border-radius: 2px;"));
    }
    auto* track =
        button->findChild<QWidget*>(QLatin1String(kRebuildProgressTrackName), Qt::FindDirectChildrenOnly);
    if (track == nullptr) {
        track = new QWidget(button);
        track->setObjectName(QLatin1String(kRebuildProgressTrackName));
        track->setAttribute(Qt::WA_TransparentForMouseEvents, true);
        track->setStyleSheet(QStringLiteral(
            "background-color: rgba(80, 150, 255, 40); border-radius: 2px;"));
    }
    track->setGeometry(0, 0, button->width(), button->height());
    track->show();
    track->lower();
    // A stage that counts its work fills the button from the left; the
    // marquee below is for the stages that cannot say.
    if (_rebuildMonitor) {
        const auto progress = _rebuildMonitor->progress();
        if (progress.total > 0) {
            const double fraction =
                std::clamp(double(progress.done) / double(progress.total), 0.0, 1.0);
            overlay->setGeometry(0, 0, int(std::lround(fraction * button->width())), button->height());
            overlay->show();
            overlay->raise();
            button->setToolTip(progress.stageCount > 1
                                   ? tr("%1/%2 %3: %4 of %5")
                                         .arg(progress.stageIndex)
                                         .arg(progress.stageCount)
                                         .arg(QString::fromStdString(progress.stage))
                                         .arg(progress.done)
                                         .arg(progress.total)
                                   : tr("%1: %2 of %3")
                                         .arg(QString::fromStdString(progress.stage))
                                         .arg(progress.done)
                                         .arg(progress.total));
            return;
        }
    }
    // A marquee: a bar one third of the button wide, sweeping left to right
    // and wrapping. The event loop is live while the worker runs, so this is
    // a real animation - no forced synchronous paints needed any more.
    constexpr qint64 kSweepMs = 1100;
    const double phase =
        static_cast<double>(_progressPhase % kSweepMs) / kSweepMs;
    _progressPhase += _progressMarquee ? _progressMarquee->interval() : 30;
    const int barWidth = std::max(8, button->width() / 3);
    const int travel = button->width() + barWidth;
    const int x = static_cast<int>(std::lround(phase * travel)) - barWidth;
    overlay->setGeometry(x, 0, barWidth, button->height());
    overlay->show();
    overlay->raise();
}

void FiberMapWorkspace::clearRebuildProgress()
{
    if (_progressMarquee) {
        _progressMarquee->stop();
    }
    _progressButton = nullptr;
    for (QPushButton* button : {_updateButton}) {
        if (button != nullptr)
            if (auto* track = button->findChild<QWidget*>(QLatin1String(kRebuildProgressTrackName),
                                                          Qt::FindDirectChildrenOnly))
                track->hide();
        if (button == nullptr) {
            continue;
        }
        if (auto* overlay = button->findChild<QWidget*>(
                QLatin1String(kRebuildProgressOverlayName),
                Qt::FindDirectChildrenOnly)) {
            overlay->hide();
        }
        button->update();
    }
}

void FiberMapWorkspace::scheduleAutoUpdate()
{
    if (!isVisible()) {
        return;
    }
    // A build in flight: fold the request into the pending slot directly -
    // the running build's epilogue dispatches it, and a timer here could
    // only race that dispatch.
    if (_rebuildQueue.state() !=
        vc3d::fiber_map::FiberMapRebuildQueue::State::Idle) {
        (void)_rebuildQueue.request(false, /*automatic=*/true);
        return;
    }
    if (_autoUpdateScheduled) {
        return;
    }
    _autoUpdateScheduled = true;
    // Queued and debounced: the gates run inside click and selection
    // handlers whose scene items a publication would replace, and the
    // verdict is re-evaluated when the shot fires - anything can change in
    // between, including the staleness resolving itself.
    QTimer::singleShot(150, this, [this]() {
        _autoUpdateScheduled = false;
        if (!isVisible() || !_layoutBuilt) {
            return;
        }
        const StaleVerdict verdict = evaluateDependencies();
        if (verdict.action == StaleVerdict::Action::MarkStale &&
            (verdict.cause == StaleVerdict::Cause::Fibers ||
             verdict.cause == StaleVerdict::Cause::Umbilicus)) {
            // requestRebuild coalesces if a build started in the meantime.
            requestRebuild(false, /*automatic=*/true);
        }
    });
}

// Everything a rebuild consumes and produces, owned by the job so the two
// threads share no mutable state: the worker gets the snapshot, params, and
// the memoization cache (moved out of the workspace for the flight); the
// apply step takes the products back only after validating that the world
// the job started in still exists.
struct FiberMapWorkspace::RebuildJobResult {
    bool fullRebuild = false;
    // Armed by a staleness gate rather than asked for; a mid-flight retry
    // of this build keeps its origin.
    bool automatic = false;
    uint64_t epoch = 0;
    // The world as of the start, for apply-time validation.
    vc3d::fiber_map::UmbilicusDependency preReadUmbilicusDependency;
    uint64_t builtPackageGeneration = 0;
    uint64_t builtUmbilicusGeneration = 0;
    // Inputs (snapshot fibers are consumed by the worker's conversion).
    LineAnnotationController::FiberMapSnapshot snapshot;
    // Every endpoint's review state, from every link of the inputs
    // (aggregateEndpointReviews), computed before the layout drops any.
    std::map<vc3d::fiber_map::EndpointKey, vc3d::fiber_map::EndpointReview> endpointReviews;
    vc3d::fiber_map::GlobalLayoutParams params;
    bool hadFibers = false;
    bool hadUmbilicus = false;
    // The catalog's orientation of the snapshot's volume fixed the winding
    // sense (params.solver.chiralityOverride); the status line says so.
    bool senseFromCatalog = false;
    // The workspace's memoization cache, exclusive to the job in flight.
    vc3d::fiber_map::GlobalLayoutCache cache;
    // The gap heat map: wanted at job start (checkbox on), built with these
    // settings after the layout. Failure is reported, never fatal to the
    // layout.
    bool wantGapField = false;
    vc3d::fiber_map::gaps::GapFieldParams gapParams;
    // Which theme's ramp to colour with, read on the GUI thread at job
    // start; the tiles come back coloured so publication only wraps them.
    bool gapDarkTheme = false;
    std::shared_ptr<const vc3d::fiber_map::gaps::GapField> gapField;
    std::vector<QImage> gapTiles;
    QString gapError;
    qint64 gapMs = 0;
    // Products.
    vc3d::fiber_map::GlobalResult layout;
    // Every snapshot fiber's line length (annotation-frame voxels), read
    // before the conversion consumes the line points; display only, so not
    // part of either digest.
    std::unordered_map<uint64_t, double> fiberLengthVx;
    vc3d::fiber_map::ContentDigest inputsDigest;
    vc3d::fiber_map::ContentDigest outputDigest;
    vc3d::fiber_map::GlobalLayoutCache::Stats stats;
    QString error;
    // Set when the build was taken back: nothing is published and the
    // previous layout stands.
    bool cancelled = false;
    // Progress and cancellation, written by the worker and read by the GUI
    // on its timer - the same object the scaffold solve uses, shared so the
    // workspace can watch it without knowing this type.
    std::shared_ptr<vc::fiber_graph::ScaffoldRunMonitor> monitor =
        std::make_shared<vc::fiber_graph::ScaffoldRunMonitor>();
    qint64 snapshotMs = 0;
    qint64 convertMs = 0;
    qint64 layoutMs = 0;
};

namespace
{

// The worker: conversion, input digest, layout, output digest - everything
// that does not need the GUI thread. Exceptions become the job's error;
// nothing escapes into Qt.
void runRebuildJob(const std::shared_ptr<FiberMapWorkspace::RebuildJobResult>& job)
{
    try {
        // Three stages the build reports: the conversion, the layout's pair
        // sweep and the gap field. Cancellation is asked in the same places.
        job->monitor->enter("converting the fibers", std::int64_t(job->snapshot.fibers.size()));
        job->params.cancelled = [job]() { return job->monitor->cancelled(); };
        job->params.progress = [job](std::string_view stage, std::int64_t done, std::int64_t total) {
            const std::string name(stage);
            if (job->monitor->progress().stage != name) job->monitor->enter(name, total);
            job->monitor->report(done, total);
        };
        const auto convertBegin = std::chrono::steady_clock::now();
        // Every fiber's annotated length, in parallel: each is a nearest-
        // line-point search per control point over the fiber's own line,
        // independent of every other fiber (measured serial on PHerc0332:
        // 235 ms of a 267 ms conversion).
        const auto lengthBegin = std::chrono::steady_clock::now();
        std::vector<double> lengths(job->snapshot.fibers.size(), 0.0);
        vc::objects::parallelFor(lengths.size(), std::max(1u, std::thread::hardware_concurrency()),
                                 [&](std::size_t index) {
                                     const auto& fiber = job->snapshot.fibers[index];
                                     lengths[index] = vc3d::fiber_line::annotatedLineLengthVx(
                                         fiber.linePoints, fiber.controlPoints);
                                 });
        const double lengthMs =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - lengthBegin).count();
        std::vector<vc3d::fiber_map::InputFiber> inputs;
        inputs.reserve(job->snapshot.fibers.size());
        job->fiberLengthVx.reserve(job->snapshot.fibers.size());
        for (auto& fiber : job->snapshot.fibers) {
            job->fiberLengthVx[fiber.id] = lengths[inputs.size()];
            vc3d::fiber_map::InputFiber input;
            input.id = fiber.id;
            input.fileName = fiber.fileName;
            input.uuid = fiber.uuid;
            input.version = fiber.version;
            input.frame = job->snapshot.annotationVolume;
            input.label = fiber.label;
            input.hvTag = fiber.hvTag;
            input.controlPoints = std::move(fiber.controlPoints);
            input.linePoints = std::move(fiber.linePoints);
            input.tracedSegments = std::move(fiber.tracedSegments);
            input.kollesisTerminations = std::move(fiber.kollesisTerminations);
            input.breaks = std::move(fiber.breaks);
            input.gapSegments = std::move(fiber.gapSegments);
            input.damagedSegments = std::move(fiber.damagedSegments);
            input.links.reserve(fiber.links.size());
            for (const auto& link : fiber.links) {
                input.links.push_back(
                    vc3d::fiber_map::InputLink{link.controlPointIndex,
                                               link.branchFiberId,
                                               link.branchControlPointIndex,
                                               link.pending,
                                               link.adjacent,
                                               link.autoLink,
                                               link.edgeUuid});
            }
            inputs.push_back(std::move(input));
            job->monitor->report(std::int64_t(inputs.size()));
            job->monitor->checkpoint();
        }
        const auto reviewsBegin = std::chrono::steady_clock::now();
        job->endpointReviews = vc3d::fiber_map::aggregateEndpointReviews(inputs);
        const double reviewsMs =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - reviewsBegin).count();
        // The winding sense is the scroll's, and the catalog states it for
        // the volumes it orients; only without that does the layout fall
        // back to solving both senses. Settled before the input digest,
        // which covers the override, so a catalog answer that changes
        // reads as changed inputs.
        // The winding sense is the scroll's and it is never guessed: the
        // store's umbilicus states it first (winding_handedness), the catalog
        // for the volumes it orients second. With neither the build is
        // refused - solving both senses and picking one costs three builds
        // and can draw a mirrored map.
        job->params.umbilicusUuid = job->snapshot.umbilicusUuid;
        job->params.umbilicusVersion = job->snapshot.umbilicusVersion;
        job->params.umbilicusFrame = job->snapshot.annotationVolume;
        if (job->hadFibers && job->hadUmbilicus) {
            const auto sense = vc3d::opendata::statedWindingSense(job->snapshot.umbilicusHandedness,
                                                                  job->snapshot.catalogVolume);
            job->params.solver.chiralityOverride = sense.sense;
            job->senseFromCatalog = sense.fromCatalog;
            Logger()->info("Fiber map: winding sense {:+d} from {}", sense.sense,
                           sense.fromCatalog ? "the catalog" : "the store's umbilicus");
        }
        const auto digestBegin = std::chrono::steady_clock::now();
        job->inputsDigest = vc3d::fiber_map::digestGlobalInputs(
            inputs, job->snapshot.umbilicusCenters, job->params);
        Logger()->info("fiber map convert: lengths {:.0f} ms · endpoint reviews {:.0f} ms · input digest {:.0f} ms",
                       lengthMs, reviewsMs,
                       std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - digestBegin)
                           .count());
        const auto layoutBegin = std::chrono::steady_clock::now();
        job->convertMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                             layoutBegin - convertBegin)
                             .count();
        job->layout = vc3d::fiber_map::buildGlobalLayout(
            inputs, job->snapshot.umbilicusCenters, job->params, &job->cache);
        job->layoutMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - layoutBegin)
                            .count();
        job->outputDigest = vc3d::fiber_map::digestGlobalResult(job->layout);
        job->stats = job->cache.lastStats();
        if (job->wantGapField) {
            // Its own guard: the layout above is good whatever happens here.
            job->monitor->enter("gap field");
            job->monitor->checkpoint();
            const auto gapBegin = std::chrono::steady_clock::now();
            try {
                // Built on the layout's winding-linear grid, then re-gridded
                // in sheet distance, which is the scene's x (see sceneXOf).
                job->gapField = std::make_shared<const vc3d::fiber_map::gaps::GapField>(
                    vc3d::fiber_map::gaps::resampledToSheetDistance(
                        vc3d::fiber_map::gaps::buildGapField(job->layout, job->gapParams),
                        vc3d::fiber_map::sheetModelOf(job->layout)));
                job->gapTiles = colourGapTiles(
                    *job->gapField, gapColourTable(paletteForDark(job->gapDarkTheme)));
            } catch (const std::exception& ex) {
                job->gapError = QString::fromUtf8(ex.what());
            } catch (...) {
                job->gapError = QStringLiteral("unknown gap field error");
            }
            job->gapMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - gapBegin)
                             .count();
        }
    } catch (const vc3d::fiber_map::GlobalLayoutCancelled&) {
        job->cancelled = true;
    } catch (const vc::fiber_graph::ScaffoldCancelled&) {
        job->cancelled = true;
    } catch (const std::exception& ex) {
        job->error = QString::fromUtf8(ex.what());
    } catch (...) {
        job->error = QStringLiteral("unknown rebuild error");
    }
}

} // namespace

void FiberMapWorkspace::hideEvent(QHideEvent* event)
{
    QMainWindow::hideEvent(event);
    if (_stalePollTimer) {
        _stalePollTimer->stop();
    }
    // The marquee is a paint effect on a hidden button: 33 wakeups a second
    // for nobody. The build itself keeps running; showEvent() resumes the
    // animation if it is still in flight.
    if (_progressMarquee) {
        _progressMarquee->stop();
    }
}

void FiberMapWorkspace::showEvent(QShowEvent* event)
{
    QMainWindow::showEvent(event);
    if (_focusBoundsDirty) updateFocusBounds();
    // The store's saved solves are listed the first time the map is opened,
    // whether or not a layout has been built yet.
    updateSolveFrame();
    if (_stalePollTimer) {
        _stalePollTimer->start();
    }
    // A build still in flight: resume the marquee hideEvent() paused
    // (_progressButton is non-null exactly while progress UI is active).
    if (_progressMarquee && _progressButton &&
        _rebuildQueue.state() !=
            vc3d::fiber_map::FiberMapRebuildQueue::State::Idle) {
        _progressMarquee->start();
    }
    // Becoming visible is the first of the three moments a stale layout has to
    // be caught; the others are a rebuild and any attempt to act on the map.
    if (refreshStaleState()) {
        return;
    }
    // Nothing built yet: keyed on nothing-built, not on an empty network list,
    // because a built-but-empty map has a real summary as its resting status,
    // which a re-show must not replace with a generic prompt. A cleared map's
    // resting status is its clear reason, stored in _freshStatus; only before
    // the first build is there nothing better to say than the prompt — and
    // that is where the umbilicus state gets looked up, so a package that will
    // not unroll says so before the user presses Rebuild.
    if (!_layoutBuilt && _statusLabel) {
        // Recomposed rather than replayed: _freshStatus froze its umbilicus
        // suffix when the layout was cleared, and the package may have
        // changed since (nothing is built, so no dependency comparison will
        // ever say so). The cache re-resolves when the fingerprint moved.
        _statusLabel->setStyleSheet({});
        _statusLabel->setText(composeStatus(withCachedUmbilicusStatus(
            _restingReason.isEmpty() ? tr("press Update")
                                     : _restingReason)));
    }
}

void FiberMapWorkspace::requestRebuild(bool fullRebuild, bool automatic)
{
    if (!_controller) {
        return;
    }
    if (!automatic) {
        // A pressed Update is the user moving on; an automatic one (the
        // generation bump after a link) is part of the operation itself and
        // its publication keeps the message.
        clearOperationStatus();
    }
    switch (_rebuildQueue.request(fullRebuild, automatic)) {
    case vc3d::fiber_map::FiberMapRebuildQueue::Request::Refused:
        return;
    case vc3d::fiber_map::FiberMapRebuildQueue::Request::Coalesced:
        // Folded into the pending slot; the running build's epilogue
        // dispatches it.
        return;
    case vc3d::fiber_map::FiberMapRebuildQueue::Request::Start:
        startRebuild(fullRebuild, automatic);
        return;
    }
}

void FiberMapWorkspace::startRebuild(bool fullRebuild, bool automatic)
{
    // The press is answered before any work: the button shows an empty bar
    // and Cancel appears, painted synchronously, so a slow preparation (the
    // stale verdict, a cache clear, the snapshot's seeding) never looks like
    // a dead click. Everything below reports into this same monitor.
    _rebuildMonitor = std::make_shared<vc::fiber_graph::ScaffoldRunMonitor>();
    // preparing, reading, converting, crossing pairs, drawing, [gap field]
    _rebuildMonitor->expectStages(_gapsCheck && _gapsCheck->isChecked() ? 6 : 5);
    _rebuildMonitor->enter("preparing", 1);
    if (_updateButton) _updateButton->setEnabled(false);
    if (_cancelUpdateButton) _cancelUpdateButton->setVisible(true);
    startRebuildProgress(_updateButton);
    if (_updateButton) _updateButton->repaint();
    if (_cancelUpdateButton) _cancelUpdateButton->repaint();

    // The queue granted a Start: every exit either launches the worker or
    // runs the epilogue so the queue returns to Idle.
    // A package switch makes every cached artifact and the displayed scene
    // meaningless, and asynchrony exposes the interval - so it gets the FULL
    // clear (scene, tree, watermarks, cache, epoch), not the cache-only
    // reset that sufficed while rebuilds were synchronous. Grid changes stay
    // reversible MarkStale and never clear.
    if (_layoutBuilt) {
        const StaleVerdict verdict = vc3d::fiber_map::staleVerdictFor(
            layoutDependencies(), currentDependencies(),
            /*layoutBuilt=*/true, QString());
        if (verdict.action == StaleVerdict::Action::ClearLayout) {
            clearLayout(verdict.reason);
        }
    }
    if (fullRebuild || _memoizationDisabled) {
        _layoutCache.clear();
    }

    // The snapshot's store reads (every fiber's decode; at high latency most
    // of a rebuild) run on the rebuild worker first; continueRebuild finishes
    // the snapshot on the GUI (runtime ids, conversion, umbilicus) and
    // launches the layout job. Any failure before the worker starts runs the
    // epilogue here, so the queue returns to Idle.
    try {
        // Captured after the pre-check: a clear above advanced the epoch, and
        // this job publishes into the world as it stands now. The umbilicus
        // fingerprint is read before the snapshot parses the umbilicus, so a
        // rewrite during that parse that moves the file's size or mtime — the
        // token's contract; a same-size rewrite inside one timestamp tick is
        // beyond it — leaves the recorded token disagreeing with the disk, and
        // the publish-time refresh raises the banner.
        _pendingRebuild = PendingRebuild{fullRebuild, automatic, _rebuildQueue.epoch(),
                                         _controller->umbilicusDependency()};
        auto decode = _controller->beginFiberMapSnapshot();
        LineAnnotationController::watchFiberMapSnapshot(*decode, _rebuildMonitor);
        _snapshotDecode = decode;
        _snapshotWatcher->setFuture(QtConcurrent::run(&_rebuildPool, [decode]() {
            QElapsedTimer decodeTimer;
            decodeTimer.start();
            LineAnnotationController::decodeFiberMapSnapshot(*decode);
            Logger()->info("fiber map decode: {} ms on the worker", decodeTimer.elapsed());
        }));
    } catch (const std::exception& ex) {
        Logger()->error("Fiber map: rebuild start failed: {}", ex.what());
        _pendingRebuild.reset();
        _snapshotDecode.reset();
        markStale(tr("rebuild failed — press Update"));
        _rebuildQueue.beginApply();
        finishRebuild();
    }
}

void FiberMapWorkspace::continueRebuild()
{
    if (!_pendingRebuild) return;
    const PendingRebuild pending = *_pendingRebuild;
    _pendingRebuild.reset();
    const auto decode = std::move(_snapshotDecode);
    const bool fullRebuild = pending.fullRebuild;
    const bool automatic = pending.automatic;
    // One rollback for the whole launch: the queue is already Running, so
    // any throw between here and a successfully created future must run the
    // epilogue itself or every later request would merely coalesce forever.
    // The future creation stays inside the guarded region; once it exists,
    // the watcher's finished path owns cleanup.
    std::shared_ptr<RebuildJobResult> job;
    bool cacheMoved = false;
    QFuture<std::shared_ptr<RebuildJobResult>> future;
    try {
        if (!decode) throw std::runtime_error("no fiber map snapshot read");
        job = std::make_shared<RebuildJobResult>();
        job->fullRebuild = fullRebuild;
        job->automatic = automatic;
        job->epoch = pending.epoch;
        job->preReadUmbilicusDependency = pending.umbilicusDependency;
        QElapsedTimer snapshotTimer;
        snapshotTimer.start();
        // GUI part only: the store reads already ran on the worker.
        job->snapshot = _controller->finishFiberMapSnapshot(*decode);
        job->snapshotMs = snapshotTimer.elapsed();
        job->builtPackageGeneration = _controller->packageGeneration();
        job->builtUmbilicusGeneration = _controller->umbilicusGeneration();
        job->hadFibers = !job->snapshot.fibers.empty();
        job->hadUmbilicus = !job->snapshot.umbilicusCenters.empty();
        job->wantGapField = _gapsCheck && _gapsCheck->isChecked();
        job->gapParams = gapFieldParams(job->snapshot.voxelSizeUm);
        job->gapDarkTheme = isDarkPalette(activePalette());

        // No smoothing of the drawn fibers: with the markers pixel-capped,
        // a de-bumped curve read as a distortion of where the fibers really
        // run, and the winding-suspect rings (placed from the raw unrolled
        // geometry, then projected onto the drawn curve) sat off it by the
        // de-bumping. The resampling stays; it only interpolates the raw
        // polyline.
        job->params.smoothVx = 0.0;
        // Following a saved solve is an input of the build, hashed into the
        // input digest like every other.
        job->params.followed = _followedSolve;
        // The layout and solver are unit-free, so the physical intents behind
        // their tuning lengths are converted here — once the voxel size is
        // known, exactly as documented on GlobalLayoutParams and SolverParams.
        // Left alone when it is not, so the defaults (the same intents at
        // 2.4 µm) stand in and the map still lays out sensibly.
        if (job->snapshot.voxelSizeUm) {
            const double vxPerCm = kUmPerCm / *job->snapshot.voxelSizeUm;
            job->params.resampleStepVx = 0.025 * vxPerCm;  // 0.025 cm resample step
            job->params.minPadXVx = 2.2 * vxPerCm;         // 2.2 cm label pad across
            job->params.minPadYVx = 1.6 * vxPerCm;         // 1.6 cm label pad up
            job->params.solver.tieBandVx = 0.03 * vxPerCm;           // sheet-thickness scale
            job->params.solver.minUmbilicusRadiusVx = 0.1 * vxPerCm; // angular conditioning
            job->params.solver.zMergeVx = 0.2 * vxPerCm;             // crossing dedup span
            job->params.solver.neighborhoodZVx = 0.5 * vxPerCm;      // ordinal window
            job->params.solver.neighborhoodArcVx = 0.5 * vxPerCm;
            job->params.solver.apexProminenceVx = 0.001 * vxPerCm; // fold apex vs jitter
        }

        // The cache travels WITH the job: the worker is its only toucher
        // while the build is in flight, by construction rather than by
        // discipline. Any GUI path that "clears the cache" mid-flight clears
        // this empty stand-in, and the epoch such paths also bump refuses
        // the job's publication.
        job->cache = std::move(_layoutCache);
        _layoutCache = vc3d::fiber_map::GlobalLayoutCache{};
        cacheMoved = true;


        if (_rebuildMonitor) job->monitor = _rebuildMonitor; else _rebuildMonitor = job->monitor;
        if (_cancelUpdateButton) _cancelUpdateButton->setVisible(true);
        future = QtConcurrent::run(&_rebuildPool, [job]() {
            runRebuildJob(job);
            return job;
        });
    } catch (const std::exception& ex) {
        Logger()->error("Fiber map: rebuild start failed: {}", ex.what());
        if (job && cacheMoved) {
            // The worker never launched (the future is created last), so the
            // cache is safe to take back.
            _layoutCache = std::move(job->cache);
        }
        markStale(tr("rebuild failed — press Update"));
        _rebuildQueue.beginApply();
        finishRebuild();
        return;
    } catch (...) {
        Logger()->error("Fiber map: rebuild start failed (unknown)");
        if (job && cacheMoved) {
            _layoutCache = std::move(job->cache);
        }
        markStale(tr("rebuild failed — press Update"));
        _rebuildQueue.beginApply();
        finishRebuild();
        return;
    }
    // Effectively non-throwing: stores the future and wires signals. Kept
    // outside the rollback because once run() has returned the worker may
    // already be touching job->cache — taking it back would race.
    _rebuildWatcher->setFuture(future);
}

void FiberMapWorkspace::applyRebuild(const std::shared_ptr<RebuildJobResult>& job)
{
    // Publication is allowed only into the epoch the job started in, while
    // the queue still expects this build; checked before beginApply flips
    // the state.
    const bool expected = job != nullptr && _rebuildQueue.mayPublish(job->epoch);
    _rebuildQueue.beginApply();
    const auto epilogue = qScopeGuard([this]() { finishRebuild(); });
    // Declared after the epilogue so it runs first (guards unwind in reverse):
    // the watcher's future keeps the job's shared_ptr alive until the next
    // setFuture(), so "drop" on a discard or error means clearing the job's
    // heavy members here - otherwise a rejected 452-fiber layout, its
    // snapshot, and its cache would stay resident in an idle workspace.
    const auto release = qScopeGuard([&job]() {
        if (job) {
            job->snapshot = {};
            job->layout = {};
            job->cache = {};
            job->gapField.reset();
            job->gapTiles.clear();
            job->fiberLengthVx.clear();
        }
    });

    if (!expected || !_controller) {
        // A package switch, explicit clear, memoization-policy change, or
        // shutdown happened mid-flight: the job's world is gone. Its cache
        // is dropped with it - the events that bump the epoch are exactly
        // the ones that invalidate content - and the gates already show the
        // right state.
        return;
    }
    if (job->cancelled) {
        // Taken back: the previous layout stands, and the map says it is
        // behind again so the next Update is one click away. The job's cache
        // comes home - its shards are valid, the build simply stopped.
        _layoutCache = std::move(job->cache);
        markStale(tr("update cancelled — press Update"));
        return;
    }
    if (!job->error.isEmpty()) {
        Logger()->error("Fiber map: rebuild failed: {}",
                        job->error.toStdString());
        markStale(tr("rebuild failed — press Update"));
        // Why, where the user is looking: a refusal (an unknown winding
        // sense, say) is an instruction, not a log entry.
        setOperationStatus(tr("Update failed: %1").arg(job->error));
        return;
    }
    // A package switch no gate happened to observe mid-flight: the epoch
    // could not catch it, so it is validated directly. The result and its
    // cache, built from the old package's content, are discarded. With a
    // layout built, the verdict machinery produces the proper ClearLayout;
    // before a first build it has nothing to compare (verdict Fresh), yet
    // the status still names the old package's umbilicus - so the clear
    // that recomposes it runs directly.
    if (_controller->packageGeneration() != job->builtPackageGeneration) {
        if (!refreshStaleState()) {
            clearLayout(tr("project changed — press Update"));
        }
        return;
    }
    // Another annotation volume, or the same one at another voxel size:
    // parameters were converted through the snapshot's voxel size, so this
    // result would be stale on arrival - publishing it would destroy a layout
    // that is still valid for the volume the user switched back to. Another
    // pyramid level of the same volume is the same annotation volume. The
    // cache IS kept: its slots are content-keyed (params included), so
    // switching back re-warms.
    const auto current = currentDependencies();
    if (current.annotationVolume != QString::fromStdString(job->snapshot.annotationVolume) ||
        !vc3d::fiber_map::sameVoxelSize(current.voxelSizeUm, job->snapshot.voxelSizeUm)) {
        _layoutCache = std::move(job->cache);
        if (!refreshStaleState()) {
            showStale(tr("viewing another volume — switch back, or press Update"));
        }
        return;
    }
    // Fibers, the umbilicus or the catalog manifest the winding sense was
    // read from changed mid-flight: publishing a result already known
    // stale would put a wrong picture on screen, so the reviewer's rule is
    // followed literally - discard and re-run. The job's cache IS kept: its
    // slots are content-keyed digests, exact across edits, so the immediate
    // re-run stays warm and cheap.
    if (_controller->fiberDataGeneration() != job->snapshot.generation ||
        _controller->umbilicusGeneration() != job->builtUmbilicusGeneration ||
        _controller->umbilicusDependency() != job->preReadUmbilicusDependency ||
        current.catalogOrientation != catalogOrientationKey(job->snapshot.catalogVolume)) {
        _layoutCache = std::move(job->cache);
        if (isVisible()) {
            (void)_rebuildQueue.request(job->fullRebuild, job->automatic);
            showStale(tr("changed during update — updating…"));
        } else {
            // The visible-only contract: edits made while the workspace is
            // hidden must not chain background rebuilds. The gates re-arm
            // the automatic update on the next show.
            showStale(tr("changed during update — press Update"));
        }
        return;
    }

    try {
        publishRebuild(*job);
    } catch (const std::exception& ex) {
        // A throw from scene or tree construction can leave the scene and
        // watermarks disagreeing; the latch refuses interaction until a
        // rebuild succeeds.
        Logger()->error("Fiber map: rebuild publication failed: {}", ex.what());
        markStale(tr("rebuild failed — press Update"));
    } catch (...) {
        Logger()->error("Fiber map: rebuild publication failed (unknown)");
        markStale(tr("rebuild failed — press Update"));
    }
}

void FiberMapWorkspace::publishRebuild(RebuildJobResult& job)
{
    QElapsedTimer publishTimer;
    publishTimer.start();
    // The job's cache and layout become the workspace's, and every
    // dependency watermark commits together.
    _layoutCache = std::move(job.cache);
    _layout = std::move(job.layout);
    _layoutUmbilicusCenters = job.snapshot.umbilicusCenters;
    _endpointReviews = std::move(job.endpointReviews);
    // Null when the checkbox was off at job start or the build failed; the
    // scene rebuild below draws whatever this is.
    _gapField = job.gapField;
    _pendingGapTiles = std::move(job.gapTiles);
    _pendingGapTilesDark = job.gapDarkTheme;
    _gapPublishedWanted = job.wantGapField;
    _gapPublishedError = job.gapError;
    _gapFieldParams = job.gapParams;
    _layoutUmbilicusDependency = job.preReadUmbilicusDependency;
    _layoutCatalogOrientation = catalogOrientationKey(job.snapshot.catalogVolume);
    _layoutCatalogHandedness = job.snapshot.catalogVolume
        ? vc3d::opendata::windingChiralityOf(job.snapshot.catalogVolume->orientation)
        : std::nullopt;
    _layoutGeneration = job.snapshot.generation;
    _layoutAnnotationVolume = QString::fromStdString(job.snapshot.annotationVolume);
    _layoutPackageGeneration = job.builtPackageGeneration;
    _layoutUmbilicusGeneration = job.builtUmbilicusGeneration;
    _layoutBuilt = true;
    _staleReason.clear();
    _latchedReason.clear();
    _restingReason.clear();
    _voxelSizeUm = job.snapshot.voxelSizeUm;
    _fiberLengthVx = std::move(job.fiberLengthVx);
    // How a stored solve's rows reach this map's fibers. The worker moved the
    // snapshot's geometry out, but not its identities.
    _fiberIdByUuid.clear();
    for (const auto& fiber : job.snapshot.fibers)
        if (!fiber.uuid.empty()) _fiberIdByUuid.emplace(fiber.uuid, fiber.id);
    updateSolveFrame();
    // The scale's tooltip notes an assumed voxel size, which this may have
    // just replaced with the package's own.
    updateGapLegend();

    // Full rebuild doubles as the memoization check: when nothing the layout
    // consumes changed since the last memoized Update, the from-scratch
    // output must digest identically. Digest bookkeeping happens ONLY here,
    // inside a successful publication - discarded and failed builds leave it
    // untouched.
    QString verificationNote;
    if (job.fullRebuild) {
        if (_haveLastDigests && job.inputsDigest == _lastInputsDigest) {
            if (job.outputDigest == _lastOutputDigest) {
                verificationNote = tr(" · cache verified");
            } else {
                verificationNote = tr(" · CACHE MISMATCH — memoization disabled");
                _memoizationDisabled = true;
                _layoutCache.clear();
                _rebuildQueue.invalidate();
                Logger()->error(
                    "Fiber map: full rebuild output differs from the memoized "
                    "build on identical inputs; memoization disabled");
            }
        }
        _haveLastDigests = false;
    } else {
        const bool reusedSomething =
            job.stats.used &&
            (job.stats.fibersReused > 0 || job.stats.pairsReused > 0);
        if (reusedSomething && !_memoizationDisabled) {
            _lastInputsDigest = job.inputsDigest;
            _lastOutputDigest = job.outputDigest;
            _haveLastDigests = true;
        } else {
            _haveLastDigests = false;
        }
    }

    // Scene space is voxels and the slice count already is one, so the
    // scroll extent needs no voxel size at all.
    _scrollZMaxVx = job.snapshot.annotationZSlices > 0
        ? static_cast<double>(job.snapshot.annotationZSlices)
        : 0.0;

    QString emptyMessage;
    if (!job.snapshot.hasAnnotationVolume) {
        // Nothing about the annotation: the map has no frame to draw in.
        emptyMessage = tr("no annotation volume — open the volume the fibers were annotated in");
    } else if (!job.snapshot.hasFiberStore) {
        emptyMessage = tr("no fiber store — attach one with \"Fibers from another store…\"");
    } else if (!job.hadFibers) {
        emptyMessage = tr("no fibers in the attached store for volume %1").arg(
            QString::fromStdString(job.snapshot.annotationVolume));
    } else if (!job.hadUmbilicus) {
        // The store's reason when it has one: none bound to this volume, or several.
        emptyMessage = job.snapshot.umbilicusMessage.isEmpty()
            ? tr("no umbilicus found — cannot unroll")
            : job.snapshot.umbilicusMessage;
        // Whatever the reason, the way out is the same.
        emptyMessage += QLatin1Char('\n');
        emptyMessage += tr("Import one via File > Import Umbilicus…");
    } else if (_layout.fibers.empty()) {
        emptyMessage = tr("no placeable fibers");
    }
    // The scene rebuild clears the selection; the same fibers (by runtime
    // id, stable within the package) are re-selected when they still exist,
    // so an automatic Update after an edit keeps the user's pair.
    const std::vector<uint64_t> selectedBefore = _selectedFibers;
    // The publication's own stages, measured: it is GUI-thread work and the
    // last thing the user waits for, so its split has to be visible.
    QElapsedTimer stageTimer;
    stageTimer.start();
    const qint64 beforeSceneMs = publishTimer.elapsed();
    rebuildScene(emptyMessage);
    const qint64 sceneMs = stageTimer.restart();
    rebuildTree();
    const qint64 treeMs = stageTimer.restart();
    if (!selectedBefore.empty()) {
        setSelectedFibers(selectedBefore);
        if (_highlightedFiber != 0) {
            selectFiberRow(_highlightedFiber);
        }
    }
    const qint64 selectionMs = stageTimer.restart();
    // A Link that waited for this rebuild (see _autoLinkResume).
    resumeAutoLinkAfterPublish();
    const qint64 resumeMs = stageTimer.elapsed();
    const qint64 publishMs = publishTimer.elapsed();
    Logger()->info("fiber map publish: before scene {} ms · scene {} ms · tree {} ms · "
                   "selection {} ms · link resume {} ms",
                   beforeSceneMs, sceneMs, treeMs, selectionMs, resumeMs);
    Logger()->info(
        "fiber map rebuild: GUI stalls snapshot {} ms + publish {} ms · "
        "worker convert {} ms · layout {} ms (prep {:.0f}, detect {:.0f}, "
        "solve {:.0f}, geometry {:.0f}) · gaps {} ms",
        job.snapshotMs, publishMs, job.convertMs, job.layoutMs,
        _layout.prepMs, _layout.detectMs, _layout.solveMs, _layout.geometryMs,
        job.gapMs);
    Logger()->info("fiber map layout parts: prep {:.0f} ms (identity keys {:.0f}) · traces and links {:.0f} ms · "
                   "assemble {:.0f} ms",
                   _layout.prepMs, _layout.prepHashMs, _layout.tracesMs, _layout.assembleMs);
    Logger()->info("fiber map layout body: setup {:.0f} ms · body {:.0f} ms of {} ms measured by the caller",
                   _layout.setupMs, _layout.bodyMs, job.layoutMs);

    // Default the dock to a width that shows every column of the first real
    // tree; afterwards the width is the user's to manage.
    if (!_fiberDockSized && _fiberDock && _tree->topLevelItemCount() > 0) {
        int width = 2 * _tree->frameWidth() + _tree->indentation() +
                    _tree->verticalScrollBar()->sizeHint().width() + 12;
        for (int column = 0; column < _tree->columnCount(); ++column) {
            // The stretch on the last section re-expands it after this pass;
            // resizing first makes columnWidth() report the content width.
            _tree->resizeColumnToContents(column);
            width += _tree->columnWidth(column);
        }
        resizeDocks({_fiberDock}, {width}, Qt::Horizontal);
        _fiberDockSized = true;
    }

    // The errors lead: what the red marks add up to - every ring (dropped
    // crossings, each group conflict's rings) and every suspect link - so
    // one glance says whether the map is clean, before any tally of how it
    // was built.
    const int errorCount = static_cast<int>(_layout.suspectCrossings.size()) +
                           _layout.suspectLinkCount;
    QString status = errorCount > 0 ? tr("%1 errors").arg(errorCount) : tr("no errors");
    status += tr(" · %1 fibers · %2 windings · %3 islands · %4 suspect links")
                  .arg(_layout.fibers.size())
                  .arg(_layout.windings.size())
                  .arg(_layout.islandCount)
                  .arg(_layout.suspectLinkCount);
    if (!_layout.unplaced.empty()) {
        status += tr(" · %1 unplaceable").arg(_layout.unplaced.size());
    }
    if (_layout.unresolvedCount > 0) {
        status += tr(" · %1 unresolved").arg(_layout.unresolvedCount);
    }
    if (_layout.droppedCrossingCount > 0) {
        status += tr(" · %1 dropped crossings").arg(_layout.droppedCrossingCount);
    }
    if (_layout.declaredGroupCount > 0) {
        // A traversal group read together and still contradicted by the map:
        // one conflict, ringed at each place the pair met.
        status += tr(" · %1 group conflicts").arg(_layout.declaredGroupCount);
    }
    if (_layout.traversalGroupCount > 0) {
        status += tr(" · %1 grouped").arg(_layout.traversalGroupCount);
    }
    if (_layout.kollesisCrossingCount > 0) {
        status += tr(" · %1 kollesis").arg(_layout.kollesisCrossingCount);
        if (_layout.kollesisInferredCount > 0) {
            status += tr(" (%1 inferred)").arg(_layout.kollesisInferredCount);
        }
    }
    // How the winding sense was settled, since a wrong sense is the one
    // thing that turns a clean map into hundreds of errors at once.
    const auto signed_ = [](int sense) {
        return QString::fromUtf8(sense < 0 ? "−1" : "+1");
    };
    switch (_layout.chiralityBasis) {
    case vc3d::fiber_map::ChiralityBasis::Override:
        status += (job.senseFromCatalog ? tr(" · winding sense %1 from catalog")
                                        : tr(" · winding sense %1 given"))
                      .arg(signed_(_layout.chirality));
        break;
    case vc3d::fiber_map::ChiralityBasis::Comparison:
        // The compared figures are crossing contradictions with the links
        // left out (dropped crossings and group conflicts), this sense
        // against the other; not the error count above.
        status += tr(" · winding sense %1 by geometry (%2 vs %3 crossing contradictions)")
                      .arg(signed_(_layout.chirality))
                      .arg(_layout.comparedChiralityErrors)
                      .arg(_layout.rejectedChiralityErrors);
        break;
    case vc3d::fiber_map::ChiralityBasis::Vote:
        status += _layout.rejectedChiralityErrors >= 0
                      ? tr(" · winding sense %1 by vote (geometry %2 vs %3)")
                            .arg(signed_(_layout.chirality))
                            .arg(_layout.comparedChiralityErrors)
                            .arg(_layout.rejectedChiralityErrors)
                      : tr(" · winding sense %1 by vote").arg(signed_(_layout.chirality));
        break;
    }
    if (_layout.chiralityVote != _layout.chirality) {
        status += tr(", vote said %1").arg(signed_(_layout.chiralityVote));
    }
    const qint64 totalMs =
        job.snapshotMs + job.convertMs + job.layoutMs + job.gapMs + publishMs;
    if (job.stats.used && !job.fullRebuild) {
        status += tr(" · %1 ms, %2/%3 pairs reused")
                      .arg(totalMs)
                      .arg(job.stats.pairsReused)
                      .arg(job.stats.pairsReused + job.stats.pairsRecomputed);
    } else {
        status += tr(" · %1 ms").arg(totalMs);
    }
    status += verificationNote;
    if (_layout.gatedSegmentCount > 0 || _layout.tangentialCount > 0) {
        // Gate-hit tallies, not a geometry proportion (one segment can be
        // counted once per branch and translate it was tried against): a
        // nonzero value says the map may be underconstrained for reasons the
        // drawn fibers cannot show.
        status += tr(" · %1 solver gate hits")
                      .arg(_layout.gatedSegmentCount + _layout.tangentialCount);
    }
    if (!_voxelSizeUm) {
        // No physical figure on the map means anything, so say why once
        // rather than leave the voxel counts looking like an odd unit.
        status += tr(" · voxel size unknown — lengths in vx");
    }
    if (job.hadUmbilicus && !job.snapshot.umbilicusLabel.isEmpty()) {
        // The controller composes this: which grid the umbilicus indexes,
        // whether that came from the file's own metadata or from the z-span
        // guess, and any frame inconsistency it noticed on the way.
        status += QStringLiteral(" · ") + job.snapshot.umbilicusLabel;
    }
    _freshStatusBase = status;
    _freshStatus = _freshStatusBase + gapStatusSuffix();
    status = _freshStatus;
    // Red and bold while anything is ringed; plain once the map is clean.
    _freshStatusStyle = errorCount > 0
        ? QStringLiteral("QLabel { color: %1; font-weight: bold; }").arg(kSuspect.name())
        : QString();
    _statusLabel->setStyleSheet(_freshStatusStyle);
    _statusLabel->setText(composeStatus(status));

    if (!_viewFitted && !_layout.fibers.empty()) {
        _view->fitInView(framedRect(), Qt::KeepAspectRatio);
        _viewFitted = true;
    }
    // fitInView changes the scale without a wheel event.
    updateLabelChipVisibility();

    // The one moment every dependency is re-examined against what this build
    // just recorded. An umbilicus file rewritten while the snapshot was
    // being read differs from the pre-read token recorded above, so the
    // banner goes up here — after the summary assignment, which must never
    // be what a stale map is left saying. If it schedules an automatic
    // update, that coalesces into the pending slot the epilogue dispatches.
    refreshStaleState();
}

void FiberMapWorkspace::finishRebuild()
{
    _rebuildMonitor.reset();
    if (_cancelUpdateButton) _cancelUpdateButton->setVisible(false);
    clearRebuildProgress();
    if (_updateButton) {
        _updateButton->setEnabled(true);
    }
    // Read before finishApply(), which consumes the slot.
    const bool automatic = _rebuildQueue.pendingAutomatic();
    const auto pending = _rebuildQueue.finishApply();
    // Whatever this build did (published, discarded, failed), the tiles must
    // follow the checkbox against the layout that is published NOW: a toggle
    // during the build only hid or queued, and a discarded build leaves the
    // old layout standing with settings that may already match.
    reconcileGapTiles();
    if (pending == vc3d::fiber_map::FiberMapRebuildQueue::Pending::None) {
        return;
    }
    const bool full =
        pending == vc3d::fiber_map::FiberMapRebuildQueue::Pending::Full;
    // A pending Update was armed by a gate that compared against the OLD
    // build's watermarks mid-flight; when the build that just published
    // already covers the change, the verdict here is Fresh and the update
    // would recompute a digest-identical map. A latched failure or genuine
    // staleness still dispatches, and a pending Full always does - it is
    // the user's explicit escape hatch. The heat map's settings are not a
    // layout dependency, so they are asked separately: a build that
    // captured them at its start and published while they moved leaves a
    // field the toolbar no longer describes, and that pending Update is
    // the one that fixes it.
    if (!full && _layoutBuilt) {
        const StaleVerdict verdict = evaluateDependencies();
        if (verdict.action == StaleVerdict::Action::Fresh && gapSettingsMatchPublished()) {
            return;
        }
        // Nor into a volume the user has only switched to for now: the
        // manual causes (Volume, VoxelSize) keep the map for the
        // volume it was built in until they press Update, and a pending
        // AUTOMATIC Update armed before the switch must not do it for
        // them. One they asked for is honoured - in particular the retry
        // of a build they asked for on this volume, which was discarded
        // mid-flight and now reads as a manual cause only because the
        // published map is still the other volume's.
        if (automatic && verdict.action == StaleVerdict::Action::MarkStale &&
            (verdict.cause == StaleVerdict::Cause::Volume ||
             verdict.cause == StaleVerdict::Cause::VoxelSize)) {
            return;
        }
    }
    requestRebuild(full, automatic);
}

void FiberMapWorkspace::rebuildScene(const QString& emptyMessage)
{
    QElapsedTimer sceneTimer;
    sceneTimer.start();
    qint64 sceneSetupMs = 0, sceneOverlayMs = 0, sceneFibersMs = 0, sceneFocusMs = 0;
    _entries.clear();
    clearControlPointDots();
    _highlightedFiber = 0;
    _selectedFibers.clear();
    _networkEmphasized.clear();
    _labelChips.clear();
    _chipHideScale = 0.0;
    // Scene-owned: clear() deletes them.
    _gapTiles.clear();
    _kollesisItems.clear();
    _approvalItems.clear();
    _highlightSpanItems.clear();
    _hoverItems.clear();
    _highlightSpans.clear();
    _spanSelection = false;
    _scene->clear();

    // Kept so a theme change can rebuild the scene as it stands, without asking
    // the controller for a fresh snapshot.
    _emptyMessage = emptyMessage;

    const FiberMapPalette& theme = activePalette();
    _scene->setBackgroundBrush(theme.surface);

    // The axes read the layout through the view; an empty layout blanks them.
    // Their colours are the map's, so a theme switch re-styles them with the
    // same rebuild. The model is completed below once the extent is known.
    _view->setRulerStyle(FiberMapRulerStyle{theme.surface, theme.inkSoft, theme.winding,
                                            kollesisColor(255), kollesisPredictionColor(255)});

    if (_layout.fibers.empty()) {
        _rulerModel = FiberMapRulerModel{};
        _kollesisModel = {};
        _view->setRulerModel(_rulerModel);
        auto* message = _scene->addSimpleText(emptyMessage);
        message->setBrush(theme.ink);
        _contentRect = message->boundingRect().adjusted(-40.0, -40.0, 40.0, 40.0);
        _kollesisReach = QRectF();
        _scene->setSceneRect(_contentRect);
        return;
    }

    // Scene coordinates are (sheet distance, -y) in voxels: x goes through
    // sceneXOf(), and negating z once here keeps the scroll axis reading
    // upward without ever mirroring text.
    const double topY = -_layout.yMaxVx;
    const double bottomY = -_layout.yMinVx;
    const double leftX = sceneXOf(_layout.x0Vx);
    const double rightX = sceneXOf(_layout.x1Vx);
    const double sceneWidth = std::max(rightX - leftX, 1e-6);
    // The one conversion of this rebuild. Every scene-space size below that was
    // chosen as a physical length goes through it, and nothing else does.
    const double vxPerCm = sceneVxPerCm();
    const qreal crossingDotRadius = kCrossingDotRadiusCm * vxPerCm;
    const qreal crossingDotBounds = kCrossingDotBoundsCm * vxPerCm;
    const qreal suspectRingRadius = kSuspectRingRadiusCm * vxPerCm;
    const qreal suspectRingBounds = kSuspectRingBoundsCm * vxPerCm;
    QFont labelFont = font();
    labelFont.setPointSizeF(8.0);

    // The scroll floor and ceiling, so the map reads against the volume's own
    // z extent instead of floating on its own; the winding gridlines and the
    // ground span the same range. Without that extent the layout's own y
    // range has to do.
    const bool scrollExtentKnown = _scrollZMaxVx > 0.0;
    const double extentBottomY = scrollExtentKnown ? 0.0 : bottomY;
    const double extentTopY = scrollExtentKnown ? -_scrollZMaxVx : topY;
    const double sceneTopY = std::min(extentTopY, topY);
    const double sceneBottomY = std::max(extentBottomY, bottomY);

    // Each link's endpoints were registered as fibers before the links are
    // drawn, so the entries always cover both ends.
    const auto hvTagOf = [this](uint64_t fiberId) {
        const auto entry = _entries.constFind(fiberId);
        return entry == _entries.constEnd() ? '?' : entry->fiber.hvTag;
    };
    const auto pointFlag = [this](uint64_t fiberId, int controlIndex, auto flagsOf) {
        const auto entry = _entries.constFind(fiberId);
        if (entry == _entries.constEnd() || controlIndex < 0) {
            return false;
        }
        const std::vector<bool>& flags = flagsOf(entry->fiber);
        const auto index = static_cast<std::size_t>(controlIndex);
        return index < flags.size() && flags[index];
    };
    const auto isKollesisTermination = [&pointFlag](uint64_t fiberId, int controlIndex) {
        return pointFlag(fiberId, controlIndex,
                         [](const vc3d::fiber_map::PlacedFiber& fiber) -> const std::vector<bool>& {
                             return fiber.kollesisTerminations;
                         });
    };
    // A point with both tags (an edited file) reads as the kollesis termination.
    const auto isBreak = [&pointFlag, &isKollesisTermination](uint64_t fiberId, int controlIndex) {
        return !isKollesisTermination(fiberId, controlIndex) &&
               pointFlag(fiberId, controlIndex,
                         [](const vc3d::fiber_map::PlacedFiber& fiber) -> const std::vector<bool>& {
                             return fiber.breaks;
                         });
    };

    {
        FiberMapRulerModel rulerModel;
        rulerModel.hasLayout = true;
        rulerModel.windings = _layout.windings;
        for (vc3d::fiber_map::WindingMark& mark : rulerModel.windings) {
            mark.xVx = sceneXOf(mark.xVx);
        }
        rulerModel.sheet = vc3d::fiber_map::sheetModelOf(_layout);
        rulerModel.voxelSizeUm = _voxelSizeUm;
        rulerModel.extentTopSceneY = extentTopY;
        rulerModel.extentBottomSceneY = extentBottomY;
        rulerModel.extentLeftSceneX = leftX;
        rulerModel.extentRightSceneX = rightX;
        _rulerModel = std::move(rulerModel);
        _view->setRulerModel(_rulerModel);
    }

    // One ground for the whole map, spanning the scroll's own z extent.
    auto* ground = _scene->addRect(
        QRectF(QPointF(leftX, extentTopY), QPointF(rightX, extentBottomY)),
        QPen(Qt::NoPen), QBrush(tint(theme.surface, theme.ink, 0.045)));
    ground->setZValue(kPanelZ);

    // The gap heat map, when there is one and it is switched on.
    addGapTiles();

    // The scroll extent, when known, is part of what the first-build fit
    // shows. The axes float just outside the extent, so the fit keeps a
    // slice of room above the ceiling and below the floor for their bands.
    // Set before the kollesis overlay, which may reach past the layout.
    {
        const double height = std::max(sceneBottomY - sceneTopY, 1e-6);
        _contentRect = QRectF(leftX, sceneTopY - 0.06 * height, sceneWidth, 1.12 * height);
    }

    // The kollesis seams, over the ground and the heat map, under the grid
    // and the fibers.
    rebuildKollesisOverlay();
    rebuildApprovalOverlay();

    // The winding grid, one line per integer winding. The numbers are the
    // top ruler's, which labels whatever is in view; the scene carries only
    // the gridlines.
    for (const vc3d::fiber_map::WindingMark& mark : _layout.windings) {
        const double x = sceneXOf(mark.xVx);
        auto* line = _scene->addLine(x, extentTopY, x, extentBottomY);
        QPen pen(theme.winding);
        pen.setWidthF(0.8);
        pen.setCosmetic(true);
        pen.setStyle(Qt::DotLine);
        line->setPen(pen);
        line->setZValue(0.0);
    }

    for (const vc3d::fiber_map::GlobalPlacedFiber& placed : _layout.fibers) {
        FiberEntry entry;
        entry.fiber = placed.fiber;
        entry.networkId = placed.meta.networkId;
        for (vc3d::fiber_map::Run& run : entry.fiber.runs) {
            for (QPointF& point : run.points) {
                point = QPointF(sceneXOf(point.x()), -point.y());
            }
        }
        for (QPointF& point : entry.fiber.controlPoints) {
            point = QPointF(sceneXOf(point.x()), -point.y());
        }

        // The path items only carry geometry: clicks resolve through
        // fiberAt()'s proximity search, never through the items themselves.
        const QColor color = fiberColor(entry.fiber.hvTag, theme);
        const QPainterPath tracedPath = pathForRuns(entry.fiber, RunKind::Traced);
        if (!tracedPath.isEmpty()) {
            entry.tracedItem = new FocusPathItem(tracedPath);
            entry.tracedItem->setPen(cosmeticPen(color, kTracedWidth));
            _scene->addItem(entry.tracedItem);
            entry.tracedItem->setZValue(kFiberZ);
        }
        const QPainterPath interpolatedPath = pathForRuns(entry.fiber, RunKind::Interpolated);
        if (!interpolatedPath.isEmpty()) {
            entry.interpolatedItem = new FocusPathItem(interpolatedPath);
            entry.interpolatedItem->setPen(interpolatedPen(tint(color, theme.surface, 0.45), kInterpolatedWidth));
            _scene->addItem(entry.interpolatedItem);
            entry.interpolatedItem->setZValue(kFiberZ);
        }
        const QPainterPath gapPath = pathForRuns(entry.fiber, RunKind::Gap);
        if (!gapPath.isEmpty()) {
            entry.gapItem = new FocusPathItem(gapPath);
            entry.gapItem->setPen(gapPen(gapLineColor(255), kTracedWidth));
            _scene->addItem(entry.gapItem);
            entry.gapItem->setZValue(kFiberZ);
        }
        const QPainterPath damagedPath = pathForRuns(entry.fiber, RunKind::Damaged);
        if (!damagedPath.isEmpty()) {
            entry.damagedItem = new FocusPathItem(damagedPath);
            entry.damagedItem->setPen(gapPen(damagedColor(255), kTracedWidth));
            _scene->addItem(entry.damagedItem);
            entry.damagedItem->setZValue(kFiberZ);
        }

        // Label chip at whichever fiber end sits nearest a map edge
        // (H fibers: left vs right, V fibers: bottom vs top).
        const QRectF bounds = fiberBounds(entry.fiber);
        if (!bounds.isNull()) {
            QPointF anchor;
            qreal offsetX = 0.0;
            qreal offsetY = 0.0;
            bool anchorRight = false;
            const auto endpoint = [&entry](bool minimizeX, bool useX) {
                QPointF best;
                double bestValue = minimizeX ? std::numeric_limits<double>::infinity()
                                             : -std::numeric_limits<double>::infinity();
                for (const vc3d::fiber_map::Run& run : entry.fiber.runs) {
                    for (const QPointF& point : run.points) {
                        const double value = useX ? point.x() : point.y();
                        if (minimizeX ? value < bestValue : value > bestValue) {
                            bestValue = value;
                            best = point;
                        }
                    }
                }
                return best;
            };
            if (entry.fiber.hvTag == 'V') {
                // Scene y is inverted, so the smaller y is the top end.
                const QPointF top = endpoint(true, false);
                const QPointF low = endpoint(false, false);
                const bool atTop = (top.y() - topY) < (bottomY - low.y());
                anchor = atTop ? top : low;
                offsetX = 8.0;
                offsetY = atTop ? -10.0 : 10.0;
            } else {
                const QPointF left = endpoint(true, true);
                const QPointF right = endpoint(false, true);
                const bool atRight = (rightX - right.x()) < (left.x() - leftX);
                anchor = atRight ? right : left;
                offsetX = atRight ? 10.0 : -10.0;
                anchorRight = !atRight;
            }
            auto* chip = new FiberLabelChip(
                entry.fiber.label,
                entry.fiber.hvTag == 'V' ? theme.chipVertical : theme.chipHorizontal,
                theme.chipInk, labelFont);
            chip->setData(0, QVariant::fromValue<qulonglong>(entry.fiber.id));
            chip->setZValue(6.0);
            chip->setPos(anchor);
            chip->setTransform(QTransform::fromTranslate(
                anchorRight ? offsetX - chip->width() : offsetX, offsetY));
            _scene->addItem(chip);
            _labelChips.push_back(chip);
        }

        const uint64_t fiberId = entry.fiber.id;
        _entries.insert(fiberId, std::move(entry));
    }

    // The two endpoint dots of a link, from each endpoint's AGGREGATED look
    // (endpointLook: pending outranks approved, the automatic palette when
    // every pending link on the point is automatic; a tagged endpoint keeps
    // its tag rim over the fill). Drawn for every link, suspect ones
    // included (their red diagnostic rings go on top).
    const auto drawEndpointDots = [&](const vc3d::fiber_map::PlacedLink& link,
                                      const QPointF& a, const QPointF& b,
                                      const std::array<std::optional<EndpointLook>, 2>& looks,
                                      const LinkPalette& palette,
                                      const std::array<bool, 2>& drawEndpoint = {true, true}) {
        const std::array<bool, 2> tagged{
            isKollesisTermination(link.fiberA, link.cpA),
            isKollesisTermination(link.fiberB, link.cpB)};
        const std::array<bool, 2> broken{
            isBreak(link.fiberA, link.cpA),
            isBreak(link.fiberB, link.cpB)};
        std::size_t endpointIndex = 0;
        for (const QPointF& endpoint : {a, b}) {
            if (!drawEndpoint[endpointIndex]) {
                ++endpointIndex;
                continue;
            }
            const bool kollesis = tagged[endpointIndex];
            const bool breakTag = broken[endpointIndex];
            const EndpointLook look = looks[endpointIndex].value_or(
                EndpointLook{palette.brush, palette.pen, link.pending, false});
            ++endpointIndex;
            // Two stacked fills read darker than one; this alpha
            // compounds, where the dots overlap, to about the palette's own.
            QColor fill = look.fill;
            fill.setAlpha(kLinkEndpointFillAlpha);
            auto* dot = new ScaledDot(QBrush(fill),
                                      kollesis   ? cosmeticPen(kollesisColor(245), kKollesisRimWidthPx)
                                      : breakTag ? dottedPen(breakColor(245), kKollesisRimWidthPx)
                                                 : cosmeticPen(look.pen, 1.0),
                                      crossingDotRadius,
                                      kMinCrossingDotPx, kMaxCrossingDotPx,
                                      crossingDotBounds,
                                      /*triangle=*/looks[endpointIndex - 1]
                                          ? looks[endpointIndex - 1]->adjacent
                                          : link.adjacent);
            _scene->addItem(dot);
            dot->setPos(endpoint);
            // A tagged endpoint sits above its untagged twin where the two
            // overlap zoomed out, so the rim stays visible.
            dot->setZValue(kollesis || breakTag ? 4.1 : 4.0);
        }
    };
    updateFocusBounds();

    for (const vc3d::fiber_map::PlacedLink& link : _layout.links) {
        const QPointF a(sceneXOf(link.a.x()), -link.a.y());
        const QPointF b(sceneXOf(link.b.x()), -link.b.y());
        const QPointF middle = 0.5 * (a + b);
        if (!link.suspect) {
            // A winding-suspect link keeps its own red treatment below;
            // everything else takes the annotation's branch-link colours.
            // A link joins two control points on two fibers, so it is drawn
            // as a dot on each, joined by a dotted line: zoomed out the two
            // dots overlap into one and the line is sub-pixel, zoomed in
            // they part and each dot stays on its own fiber - a single dot
            // at the midpoint sat on neither.
            const LinkPalette& palette =
                linkPalette(hvTagOf(link.fiberA), hvTagOf(link.fiberB), link.pending);
            // Each endpoint dot takes the endpoint's AGGREGATED look
            // (endpointLook: pending outranks approved, the automatic palette
            // when every pending link on the point is automatic), so two links sharing
            // a control point never paint contradicting markers; the
            // connector keeps this link's own palette.
            const std::array<std::optional<EndpointLook>, 2> looks{
                endpointLook(link.fiberA, link.cpA), endpointLook(link.fiberB, link.cpB)};
            QPen connectorPen = cosmeticPen(palette.pen, 1.0);
            connectorPen.setStyle(Qt::DotLine);
            auto* connector = _scene->addLine(QLineF(a, b));
            connector->setPen(connectorPen);
            connector->setZValue(3.9);
            drawEndpointDots(link, a, b, looks, palette);
            continue;
        }
        QPen suspectPen(kSuspect);
        suspectPen.setWidthF(1.0);
        suspectPen.setCosmetic(true);
        suspectPen.setStyle(Qt::DashLine);
        auto* line = _scene->addLine(QLineF(a, b));
        line->setPen(suspectPen);
        line->setZValue(4.0);
        {
            // The endpoint markers a suspect link's control points carry
            // (link palettes, tag rims) are the same as every other link's;
            // the red ring is the diagnostic on top of them.
            const LinkPalette& palette =
                linkPalette(hvTagOf(link.fiberA), hvTagOf(link.fiberB), link.pending);
            const std::array<std::optional<EndpointLook>, 2> looks{
                endpointLook(link.fiberA, link.cpA), endpointLook(link.fiberB, link.cpB)};
            // The pre-existing suspect look (rings only) stays for an
            // endpoint without an automatic link; an endpoint WITH one gets
            // the automatic decorations (the automatic-palette dot, tag
            // ring) under the red ring - decided per endpoint.
            const std::array<bool, 2> decorate{looks[0] && looks[0]->anyAuto,
                                               looks[1] && looks[1]->anyAuto};
            if (decorate[0] || decorate[1]) {
                drawEndpointDots(link, a, b, looks, palette, decorate);
            }
            for (const QPointF& endpoint : {a, b}) {
                auto* ring = new ScaledDot(QBrush(Qt::NoBrush), cosmeticPen(kSuspect, 1.4),
                                           suspectRingRadius, kMinSuspectRingPx,
                                           kMaxSuspectRingPx, suspectRingBounds);
                _scene->addItem(ring);
                ring->setPos(endpoint);
                ring->setZValue(kSuspectRingZ);
            }
        }
        auto* label = _scene->addSimpleText(
            link.adjacentDisagrees ? tr("adjacent kind disagrees between the fibers")
            : link.adjacentUnpaired ? tr("adjacent: not an H\u2013V pair")
                                    : tr("+%1 turn").arg(link.turnErr, 0, 'f', 1),
            labelFont);
        label->setBrush(kSuspect);
        pinText(label, middle, 0.0, -14.0, true);
        label->setZValue(5.0);
    }

    // Kollesis terminations on unlinked control points: a linked one was
    // already drawn above as its link endpoint dot with the pale yellow rim.
    {
        // The endpoints whose dot (with the tag rim) was drawn above: every
        // non-suspect link's, and a suspect link's only where an automatic
        // link made it draw one; the others keep their standalone tag ring.
        std::set<std::pair<uint64_t, int>> linkedEndpoints;
        for (const vc3d::fiber_map::PlacedLink& link : _layout.links) {
            if (!link.suspect) {
                linkedEndpoints.emplace(link.fiberA, link.cpA);
                linkedEndpoints.emplace(link.fiberB, link.cpB);
                continue;
            }
            // A suspect link drew a dot only at an endpoint with an
            // automatic link.
            if (const auto look = endpointLook(link.fiberA, link.cpA); look && look->anyAuto) {
                linkedEndpoints.emplace(link.fiberA, link.cpA);
            }
            if (const auto look = endpointLook(link.fiberB, link.cpB); look && look->anyAuto) {
                linkedEndpoints.emplace(link.fiberB, link.cpB);
            }
        }
        const QPen rim = cosmeticPen(kollesisColor(245), kKollesisRimWidthPx);
        const QPen breakRim = dottedPen(breakColor(245), kKollesisRimWidthPx);
        const QBrush fill(Qt::NoBrush);
        for (auto entry = _entries.constBegin(); entry != _entries.constEnd(); ++entry) {
            const vc3d::fiber_map::PlacedFiber& fiber = entry->fiber;
            for (std::size_t i = 0; i < fiber.controlPoints.size(); ++i) {
                const bool kollesis =
                    i < fiber.kollesisTerminations.size() && fiber.kollesisTerminations[i];
                const bool breakTag = !kollesis && i < fiber.breaks.size() && fiber.breaks[i];
                if ((!kollesis && !breakTag) ||
                    linkedEndpoints.count({fiber.id, static_cast<int>(i)}) != 0) {
                    continue;
                }
                // A tagged point whose links the layout could not place (an
                // automatic link to a one-point fiber, say) still draws its
                // automatic decoration here: the link fill inside the tag
                // ring, as its endpoint dot would have - selection and
                // deselection then agree.
                const auto look = endpointLook(fiber.id, static_cast<int>(i));
                const bool automatic = look && look->anyAuto;
                auto* dot = new ScaledDot(automatic ? QBrush(look->fill) : fill,
                                          kollesis ? rim : breakRim, crossingDotRadius,
                                          kMinCrossingDotPx, kMaxCrossingDotPx,
                                          crossingDotBounds, /*triangle=*/look && look->adjacent);
                _scene->addItem(dot);
                dot->setPos(fiber.controlPoints[i]);
                dot->setZValue(4.1);
            }
        }
    }

    // Crossings the winding repair had to drop: contradicted evidence, marked
    // where the H fiber made the pass.
    for (const vc3d::fiber_map::CrossingMark& mark : _layout.suspectCrossings) {
        auto* ring = new ScaledDot(QBrush(Qt::NoBrush), cosmeticPen(kSuspect, 1.4),
                                   suspectRingRadius, kMinSuspectRingPx,
                                   kMaxSuspectRingPx, suspectRingBounds);
        _scene->addItem(ring);
        ring->setPos(QPointF(sceneXOf(mark.posVx.x()), -mark.posVx.y()));
        ring->setZValue(kSuspectRingZ);
    }

    applySceneRect();

    // Chips hide once a winding is narrower than kMinChipPixelsPerWinding on
    // screen. Windings are not equally wide in the scene, so the threshold is
    // set by the narrowest one on the map; one winding at the reference
    // radius stands in when the layout has fewer than two marks.
    if (_layout.rRefVx > 0.0) {
        const double narrowestWindingVx = vc3d::fiber_map::ruler::narrowestNeighbourGap(
            _layout.windings.begin(), _layout.windings.end(),
            [this](const vc3d::fiber_map::WindingMark& mark) { return sceneXOf(mark.xVx); },
            -std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(),
            2.0 * M_PI * _layout.rRefVx);
        _chipHideScale = kMinChipPixelsPerWinding / narrowestWindingVx;
    }
    updateLabelChipVisibility();
    Logger()->info("fiber map scene: setup {} ms · overlays {} ms · fibers {} ms · focus bounds {} ms · "
                   "the rest {} ms",
                   sceneSetupMs, sceneOverlayMs, sceneFibersMs, sceneFocusMs, sceneTimer.elapsed());
}

void FiberMapWorkspace::updateLabelChipVisibility()
{
    if (!_view || _labelChips.empty()) {
        return;
    }
    const bool visible =
        std::abs(_view->transform().m11()) >= _chipHideScale;
    for (QGraphicsItem* chip : _labelChips) {
        chip->setVisible(visible);
    }
}

void FiberMapWorkspace::setStoreFibers(std::vector<StoreFiberRow> fibers)
{
    _storeFibers = std::move(fibers);
    // Only while the map has nothing of its own to list.
    if (!_layoutBuilt || _layout.fibers.empty()) rebuildStoreTree();
}

void FiberMapWorkspace::rebuildStoreTree()
{
    if (!_tree) return;
    const bool guard = _syncingSelection;
    _syncingSelection = true;
    _tree->clear();
    _tree->setHeaderLabels(treeHeaderLabels());
    const FiberMapPalette& theme = activePalette();
    auto rows = _storeFibers;
    std::sort(rows.begin(), rows.end(), [](const StoreFiberRow& a, const StoreFiberRow& b) {
        const int order = QString::compare(a.label, b.label, Qt::CaseInsensitive);
        return order != 0 ? order < 0 : a.id < b.id;
    });
    for (const auto& row : rows) {
        auto* item = new QTreeWidgetItem(_tree);
        item->setText(kTreeFiberColumn, row.label);
        item->setData(kTreeFiberColumn, Qt::UserRole, QVariant::fromValue<qulonglong>(row.id));
        item->setText(kTreeHvColumn, QString(QChar(row.hvTag)));
        item->setForeground(kTreeFiberColumn,
                            row.hvTag == 'H' ? theme.horizontal : (row.hvTag == 'V' ? theme.vertical : theme.inkSoft));
        // The length the store ordered the catalog by; the map's own column
        // shows what the layout measured once it is built.
        if (row.lengthVx > 0) item->setText(kTreeLengthColumn, QString::number(row.lengthVx, 'f', 0));
        item->setToolTip(kTreeFiberColumn,
                         tr("From the store; press Update to lay the map out and see windings and networks."));
    }
    updateTotalLengthLabel();
    applyTreeFilter();
    _syncingSelection = guard;
}

void FiberMapWorkspace::rebuildTree()
{
    QElapsedTimer treeTimer;
    treeTimer.start();
    qint64 clearMs = 0, errorsMs = 0, networksMs = 0, flatMs = 0, totalLengthMs = 0;
    // Built with updates off and the columns fixed, then sized once: on a
    // live tree with content-sized columns every span or expand call
    // re-measures all rows (measured: about 20 ms per call on turbosheep, so
    // 160 error entries cost 6.5 s).
    _tree->setUpdatesEnabled(false);
    for (int column = 0; column < kTreeAnnotationColumn; ++column)
        _tree->header()->setSectionResizeMode(column, QHeaderView::Fixed);
    const auto finishTree = qScopeGuard([this]() {
        for (int column = 0; column < kTreeAnnotationColumn; ++column)
            _tree->header()->setSectionResizeMode(column, QHeaderView::ResizeToContents);
        _tree->setUpdatesEnabled(true);
    });
    qint64 networkHeaderNs = 0, networkSpanNs = 0, networkRowsNs = 0, networkExpandNs = 0, networkCount = 0;
    const bool guard = _syncingSelection;
    _syncingSelection = true;
    _tree->clear();
    clearMs = treeTimer.restart();
    // The rows carry the map's own colours, so they follow the theme with it;
    // everything else about the tree is the widget palette's business.
    const FiberMapPalette& theme = activePalette();

    // The errors first, one entry per red mark; then grouped by linked
    // network, largest first (the layout numbers network ids by size); then
    // every unlinked fiber flat; then the unplaceable. Alphabetical by label
    // within every group.
    std::map<int, std::vector<const vc3d::fiber_map::GlobalPlacedFiber*>> networks;
    std::vector<const vc3d::fiber_map::GlobalPlacedFiber*> individual;
    std::unordered_map<uint64_t, const vc3d::fiber_map::GlobalPlacedFiber*> byId;
    for (const vc3d::fiber_map::GlobalPlacedFiber& fiber : _layout.fibers) {
        byId.emplace(fiber.fiber.id, &fiber);
        if (fiber.meta.networkId >= 0) {
            networks[fiber.meta.networkId].push_back(&fiber);
        } else {
            individual.push_back(&fiber);
        }
    }
    const auto labelLess = [](const QString& a, const QString& b, uint64_t idA, uint64_t idB) {
        const int order = QString::compare(a, b, Qt::CaseInsensitive);
        if (order != 0) {
            return order < 0;
        }
        return idA < idB;
    };
    const auto alphabetical = [&labelLess](const vc3d::fiber_map::GlobalPlacedFiber* a,
                                           const vc3d::fiber_map::GlobalPlacedFiber* b) {
        return labelLess(a->fiber.label, b->fiber.label, a->fiber.id, b->fiber.id);
    };
    for (auto& [id, members] : networks) {
        std::sort(members.begin(), members.end(), alphabetical);
    }
    std::sort(individual.begin(), individual.end(), alphabetical);

    // A multi-turn H fiber has no single winding, so the column shows the
    // range it spans.
    const auto windingText = [](const vc3d::fiber_map::GlobalFiberMeta& meta) {
        const auto lo = static_cast<long long>(std::floor(meta.windingLo));
        const auto hi = static_cast<long long>(std::floor(meta.windingHi));
        if (lo == hi) {
            return QString::number(lo);
        }
        return QStringLiteral("%1–%2").arg(lo).arg(hi);
    };
    // How the fiber's component got its absolute winding — the UI must not
    // imply winding knowledge the solve does not have.
    const auto anchorText = [this](const vc3d::fiber_map::GlobalFiberMeta& meta) {
        QString text;
        switch (meta.anchor) {
        case vc3d::fiber_map::GlobalAnchor::Primary:
            text = tr("crossings");
            break;
        case vc3d::fiber_map::GlobalAnchor::Radius:
            text = tr("radius");
            break;
        case vc3d::fiber_map::GlobalAnchor::AmbiguousRadius:
            text = tr("radius?");
            break;
        case vc3d::fiber_map::GlobalAnchor::Unresolved:
            text = tr("unresolved");
            break;
        }
        if (meta.sheetDriftSuspect) {
            text += tr(" · drift?");
        }
        if (meta.onKollesis) {
            text += tr(" · kollesis");
        }
        return text;
    };
    // The fiber's line length as the len column shows it (its header names
    // the unit); a fiber the snapshot did not measure reads as a dash.
    const auto lengthText = [this](uint64_t fiberId) { return fiberLengthText(fiberId); };
    const auto lengthOf = [this](uint64_t fiberId) {
        const auto it = _fiberLengthVx.find(fiberId);
        return it != _fiberLengthVx.end() && std::isfinite(it->second) ? it->second : 0.0;
    };
    // The annotation name of the snapshot the map was built from (the layout
    // carries each fiber's file name), like every other column: no store read.
    const auto displayNameOf = [](const std::string& fileName) {
        const QString stem = vc3d::displayStemForFiberFile(QString::fromStdString(fileName));
        return stem.isEmpty() ? LineAnnotationController::tr("unnamed") : stem;
    };
    const auto addFiberRow = [&](QTreeWidgetItem* parent,
                                 const vc3d::fiber_map::GlobalPlacedFiber* row) {
        const QString annotationName = _controller ? displayNameOf(row->fiber.fileName) : QString();
        const QStringList columns{row->fiber.label, QString(QLatin1Char(row->fiber.hvTag)),
                                  windingText(row->meta), lengthText(row->fiber.id),
                                  anchorText(row->meta), annotationName};
        auto* item = parent != nullptr ? new QTreeWidgetItem(parent, columns)
                                       : new QTreeWidgetItem(_tree, columns);
        item->setData(0, Qt::UserRole, QVariant::fromValue<qulonglong>(row->fiber.id));
        item->setTextAlignment(kTreeLengthColumn, Qt::AlignRight | Qt::AlignVCenter);
        const QColor color = fiberColor(row->fiber.hvTag, theme);
        for (int column = 0; column < _tree->columnCount(); ++column) {
            item->setForeground(column, color);
        }
        item->setForeground(kTreeAnchorColumn, theme.inkSoft);
    };

    // Every red mark on the map, as the status line counts them: each suspect
    // crossing is one, and each suspect link (two rings and a dashed line) is
    // one. Numbered left to right, then bottom to top, by the mark's centre,
    // ties by the fibers involved, so the numbers stay put across rebuilds of
    // an unchanged map. The entry itself brings the mark into view; its
    // children are the two fibers involved.
    struct ErrorEntry {
        // Scene coordinates (y = -z), like the rings rebuildScene() draws.
        QRectF extent;
        uint64_t fiberA = 0;
        uint64_t fiberB = 0;
        QString kind;
    };
    std::vector<ErrorEntry> errors;
    for (const vc3d::fiber_map::CrossingMark& mark : _layout.suspectCrossings) {
        const QPointF ring(sceneXOf(mark.posVx.x()), -mark.posVx.y());
        errors.push_back(ErrorEntry{QRectF(ring, ring), mark.hFiberId, mark.vFiberId,
                                    tr("crossing")});
    }
    for (const vc3d::fiber_map::PlacedLink& link : _layout.links) {
        if (!link.suspect) {
            continue;
        }
        // The rings sit on the two linked control points.
        const QPointF ringA(sceneXOf(link.a.x()), -link.a.y());
        const QPointF ringB(sceneXOf(link.b.x()), -link.b.y());
        errors.push_back(ErrorEntry{
            QRectF(ringA, ringB).normalized(), link.fiberA, link.fiberB,
            link.adjacentDisagrees
                ? tr("adjacent kind disagrees between the two fibers")
                : link.adjacentUnpaired
                    ? tr("adjacent link, fibers are not one H and one V")
                    : std::isfinite(link.turnErr)
                        ? tr("link, +%1 turn").arg(link.turnErr, 0, 'f', 1)
                        : tr("link the followed solve could not satisfy")});
    }
    std::sort(errors.begin(), errors.end(), [](const ErrorEntry& a, const ErrorEntry& b) {
        const QPointF ca = a.extent.center();
        const QPointF cb = b.extent.center();
        if (ca.x() != cb.x()) {
            return ca.x() < cb.x();
        }
        if (ca.y() != cb.y()) {
            return ca.y() > cb.y();
        }
        if (a.fiberA != b.fiberA) {
            return a.fiberA < b.fiberA;
        }
        return a.fiberB < b.fiberB;
    });
    for (std::size_t i = 0; i < errors.size(); ++i) {
        const ErrorEntry& error = errors[i];
        auto* errorItem = new QTreeWidgetItem(
            _tree, {tr("Error %1 — %2").arg(i + 1).arg(error.kind)});
        errorItem->setForeground(0, kSuspect);
        errorItem->setFirstColumnSpanned(true);
        errorItem->setData(0, kErrorExtentRole, error.extent);
        for (const uint64_t fiberId : {error.fiberA, error.fiberB}) {
            if (const auto placed = byId.find(fiberId); placed != byId.end()) {
                addFiberRow(errorItem, placed->second);
            }
        }
        errorItem->setExpanded(true);
    }

    errorsMs = treeTimer.restart();  // the preamble and every error entry
    for (const auto& [id, members] : networks) {
        double networkLengthVx = 0.0;
        for (const vc3d::fiber_map::GlobalPlacedFiber* row : members) {
            networkLengthVx += lengthOf(row->fiber.id);
        }
        QElapsedTimer part;
        part.start();
        auto* networkItem = new QTreeWidgetItem(
            _tree, {tr("Network %1 — %2 fibers · %3")
                        .arg(id + 1)
                        .arg(members.size())
                        .arg(vc3d::fiber_length::formatLength(networkLengthVx, _voxelSizeUm))});
        networkItem->setForeground(0, theme.inkSoft);
        networkHeaderNs += part.nsecsElapsed();
        part.restart();
        // A header across the whole row, so the columns stay narrow.
        networkItem->setFirstColumnSpanned(true);
        networkSpanNs += part.nsecsElapsed();
        part.restart();
        for (const vc3d::fiber_map::GlobalPlacedFiber* row : members) {
            addFiberRow(networkItem, row);
        }
        networkRowsNs += part.nsecsElapsed();
        part.restart();
        networkItem->setExpanded(true);
        networkExpandNs += part.nsecsElapsed();
        ++networkCount;
    }
    Logger()->info("fiber map tree networks: {} networks · header {} ms · span {} ms · rows {} ms · expand {} ms",
                   networkCount, networkHeaderNs / 1000000, networkSpanNs / 1000000, networkRowsNs / 1000000,
                   networkExpandNs / 1000000);
    networksMs = treeTimer.restart();
    for (const vc3d::fiber_map::GlobalPlacedFiber* row : individual) {
        addFiberRow(nullptr, row);
    }
    rebuildUnplacedTree();
    _tree->setHeaderLabels(treeHeaderLabels());
    flatMs = treeTimer.restart();
    updateTotalLengthLabel();
    totalLengthMs = treeTimer.restart();
    applyTreeFilter();
    Logger()->info("fiber map tree: clear {} ms · {} errors {} ms · {} networks {} ms · flat rows {} ms · "
                   "total length {} ms · filter {} ms",
                   clearMs, errors.size(), errorsMs, networkCount, networksMs, flatMs, totalLengthMs,
                   treeTimer.elapsed());
    _syncingSelection = guard;
}

QString FiberMapWorkspace::fiberLengthText(uint64_t fiberId) const
{
    const auto it = _fiberLengthVx.find(fiberId);
    return vc3d::fiber_length::formatValue(
        it != _fiberLengthVx.end() ? it->second : std::numeric_limits<double>::quiet_NaN(), _voxelSizeUm);
}

void FiberMapWorkspace::rebuildUnplacedTree()
{
    if (!_unplacedTree) return;
    _unplacedTree->clear();
    const auto why = [](vc3d::fiber_map::UnplacedReason reason) {
        switch (reason) {
        case vc3d::fiber_map::UnplacedReason::NoGeometry: return tr("no line");
        case vc3d::fiber_map::UnplacedReason::NoUmbilicus: return tr("no umbilicus");
        case vc3d::fiber_map::UnplacedReason::NotInSolve: return tr("no winding in the solve");
        case vc3d::fiber_map::UnplacedReason::NotOnUvLayout: return tr("not on the UV layout");
        case vc3d::fiber_map::UnplacedReason::NotDrawable: return tr("nothing to draw");
        }
        return QString();
    };
    // The layout keeps them sorted by label.
    for (const vc3d::fiber_map::UnplacedFiber& unplaced : _layout.unplaced) {
        const QString stem = vc3d::displayStemForFiberFile(QString::fromStdString(unplaced.fileName));
        const QString annotationName = stem.isEmpty() ? LineAnnotationController::tr("unnamed") : stem;
        auto* item = new QTreeWidgetItem(_unplacedTree, {unplaced.label, QString(QLatin1Char(unplaced.hvTag)),
                                                         fiberLengthText(unplaced.id), why(unplaced.reason),
                                                         annotationName});
        item->setData(0, Qt::UserRole, QVariant::fromValue<qulonglong>(unplaced.id));
        item->setData(0, Qt::UserRole + 1, QString::fromStdString(unplaced.fileName));
        item->setTextAlignment(2, Qt::AlignRight | Qt::AlignVCenter);
    }
    for (int column = 0; column < _unplacedTree->columnCount(); ++column) _unplacedTree->resizeColumnToContents(column);
    if (_unplacedDock)
        _unplacedDock->setWindowTitle(_layout.unplaced.empty() ? tr("Unplaced fibers")
                                                               : tr("Unplaced fibers (%1)").arg(_layout.unplaced.size()));
}

QStringList FiberMapWorkspace::treeHeaderLabels() const
{
    QStringList labels;
    labels.reserve(kTreeColumnCount);
    for (int column = 0; column < kTreeColumnCount; ++column) {
        switch (column) {
        case kTreeFiberColumn:
            labels << tr("Fiber");
            break;
        case kTreeHvColumn:
            labels << tr("H/V");
            break;
        case kTreeWindingColumn:
            labels << tr("Winding");
            break;
        case kTreeLengthColumn:
            labels << vc3d::fiber_length::columnHeader(tr("Len"), _voxelSizeUm);
            break;
        case kTreeAnchorColumn:
            labels << tr("Anchor");
            break;
        case kTreeAnnotationColumn:
            labels << tr("Annotation");
            break;
        default:
            break;
        }
    }
    return labels;
}

void FiberMapWorkspace::applyTreeFilter()
{
    if (!_tree || !_searchEdit) {
        return;
    }
    const QString needle = _searchEdit->text().trimmed();
    const auto rowMatches = [&needle](const QTreeWidgetItem* item) {
        if (needle.isEmpty()) {
            return true;
        }
        // Column 0 is the label (dj-000412), the last column the annotation
        // name (dj_20260812T101010_000412).
        return item->text(0).contains(needle, Qt::CaseInsensitive) ||
               item->text(item->columnCount() - 1).contains(needle, Qt::CaseInsensitive);
    };
    for (int row = 0; row < _tree->topLevelItemCount(); ++row) {
        QTreeWidgetItem* item = _tree->topLevelItem(row);
        const bool isGroup = item->data(0, Qt::UserRole).toULongLong() == 0;
        if (!isGroup) {
            item->setHidden(!rowMatches(item));
            continue;
        }
        bool anyVisible = false;
        for (int child = 0; child < item->childCount(); ++child) {
            const bool visible = rowMatches(item->child(child));
            item->child(child)->setHidden(!visible);
            anyVisible = anyVisible || visible;
        }
        item->setHidden(!anyVisible);
    }
}

// A theme switch changes every colour of the map, and both the scene and the
// tree hold theirs as fixed brushes and pens. Rebuilding from the layout in hand
// recolours them without recomputing anything, so the switch needs no Rebuild.
void FiberMapWorkspace::changeEvent(QEvent* event)
{
    QMainWindow::changeEvent(event);
    if (!event || (event->type() != QEvent::PaletteChange &&
                   event->type() != QEvent::ApplicationPaletteChange)) {
        return;
    }
    // Both event types can arrive for one switch, and rebuilding sets widget
    // properties that may deliver more; the first pass does the work. A palette
    // change can also reach a half-built window, which has nothing to recolour
    // yet: the constructor's own rebuild covers it.
    if (_retheming || !_scene || !_tree) {
        return;
    }
    _retheming = true;
    // rebuildScene clears the highlight, so it is restored afterwards: a theme
    // switch should not cost the user their selection.
    const std::vector<uint64_t> selectedBefore = _selectedFibers;
    // A selected error entry survives too: the rebuilt tree lists the same
    // errors in the same order for the same layout, so its row index is its
    // identity.
    int selectedErrorRow = -1;
    if (QTreeWidgetItem* current = _tree->currentItem();
        current && current->data(0, kErrorExtentRole).isValid()) {
        selectedErrorRow = _tree->indexOfTopLevelItem(current);
    }
    const QString emptyMessage = _emptyMessage;
    rebuildScene(emptyMessage);
    rebuildTree();
    // The legend's ramp is the theme's too.
    updateGapLegend();
    if (selectedErrorRow >= 0 && selectedErrorRow < _tree->topLevelItemCount() &&
        _tree->topLevelItem(selectedErrorRow)->data(0, kErrorExtentRole).isValid()) {
        const bool guard = _syncingSelection;
        _syncingSelection = true;
        _tree->setCurrentItem(_tree->topLevelItem(selectedErrorRow));
        _syncingSelection = guard;
    } else if (!selectedBefore.empty()) {
        setSelectedFibers(selectedBefore);
        if (_highlightedFiber != 0) {
            selectFiberRow(_highlightedFiber);
        }
    }
    _retheming = false;
}

double FiberMapWorkspace::sceneTolerance(double viewPixels) const
{
    const double scale = std::abs(_view->transform().m11());
    if (scale <= 0.0) {
        return viewPixels;
    }
    return viewPixels / scale;
}

uint64_t FiberMapWorkspace::fiberAt(const QPointF& scenePos) const
{
    // Only the label chips answer by hit test. A fiber path's shape() is its
    // painter path stroked with the pen width read as scene units, and the fiber
    // pens are cosmetic (2.2 device pixels, hence a 2.2-voxel ribbon in the
    // scene), so consulting the items would hand every click to whichever of the
    // overlapping ribbons happens to stack highest instead of to the nearest
    // fiber.
    const QList<QGraphicsItem*> under = _scene->items(
        scenePos, Qt::IntersectsItemShape, Qt::DescendingOrder, _view->transform());
    for (const QGraphicsItem* item : under) {
        if (item->type() != kChipItemType || !item->isVisible()) {
            continue;
        }
        const uint64_t fiberId = item->data(0).toULongLong();
        if (fiberId != 0 && _entries.contains(fiberId)) {
            return fiberId;
        }
    }

    // Everything else is decided by proximity to the placed runs: nearest fiber
    // within the tolerance wins.
    const double tolerance = sceneTolerance(kFiberHitTolerancePx);
    uint64_t best = 0;
    double bestDistance = std::numeric_limits<double>::infinity();
    for (auto entry = _entries.constBegin(); entry != _entries.constEnd(); ++entry) {
        double distance = std::numeric_limits<double>::infinity();
        for (const vc3d::fiber_map::Run& run : entry->fiber.runs) {
            for (std::size_t i = 1; i < run.points.size(); ++i) {
                distance = std::min(
                    distance, distanceToSegment(scenePos, run.points[i - 1], run.points[i]));
            }
        }
        if (distance > tolerance) {
            continue;
        }
        // _entries iterates in hash order, so an exact tie is settled by the
        // fiber id rather than by whichever fiber came up first.
        if (distance < bestDistance || (distance == bestDistance && entry.key() < best)) {
            bestDistance = distance;
            best = entry.key();
        }
    }
    return best;
}

void FiberMapWorkspace::handleSceneClick(const QPointF& scenePos, Qt::KeyboardModifiers modifiers)
{
    // Any click on the map is the user moving on from the last operation -
    // before the stale gate, so a click on the stale map a Link is waiting
    // to be rebuilt still cancels that Link.
    cancelAutoLinkResume();
    // A stale map's runtime ids may name different fibers than they did when it
    // was built, so it stops responding until rebuilt.
    if (refreshStaleState()) {
        return;
    }
    const uint64_t fiberId = fiberAt(scenePos);
    clearOperationStatus();
    std::vector<uint64_t> selection;
    if (modifiers.testFlag(Qt::ShiftModifier)) {
        // The last two fibers clicked with Shift held: a re-clicked fiber
        // moves to the back, the oldest drops off. Shift on empty space
        // changes nothing.
        if (fiberId == 0) {
            return;
        }
        selection = _selectedFibers;
        selection.erase(std::remove(selection.begin(), selection.end(), fiberId),
                        selection.end());
        selection.push_back(fiberId);
        while (selection.size() > 2) {
            selection.erase(selection.begin());
        }
    } else if (fiberId != 0) {
        selection = {fiberId};
    }
    setSelectedFibers(std::move(selection));
    if (fiberId != 0) {
        selectFiberRow(fiberId, /*revealHidden=*/true);
    }
}

void FiberMapWorkspace::selectFiberRow(uint64_t fiberId, bool revealHidden)
{
    const bool guard = _syncingSelection;
    _syncingSelection = true;
    const auto matches = [fiberId](QTreeWidgetItem* item) {
        return item->data(0, Qt::UserRole).toULongLong() == fiberId;
    };
    // A fiber in an error also has its row in its network (or the flat
    // list); that row is the one to land on, the error entry's copy only
    // when nothing else lists it.
    const auto find = [this, &matches](bool includeErrors) -> QTreeWidgetItem* {
        for (int row = 0; row < _tree->topLevelItemCount(); ++row) {
            QTreeWidgetItem* item = _tree->topLevelItem(row);
            if (!includeErrors && item->data(0, kErrorExtentRole).isValid()) {
                continue;
            }
            if (matches(item)) {
                return item;
            }
            for (int child = 0; child < item->childCount(); ++child) {
                if (matches(item->child(child))) {
                    return item->child(child);
                }
            }
        }
        return nullptr;
    };
    QTreeWidgetItem* hit = find(false);
    if (hit == nullptr) {
        hit = find(true);
    }
    if (hit != nullptr) {
        // A search that hides the row would make the selection invisible;
        // the user's click on the map outranks the filter, so it clears.
        const bool hidden = hit->isHidden() || (hit->parent() && hit->parent()->isHidden());
        if (revealHidden && hidden && _searchEdit && !_searchEdit->text().isEmpty()) {
            _searchEdit->clear();  // textChanged re-applies the (empty) filter
        }
        _tree->setCurrentItem(hit);
        _tree->scrollToItem(hit);
    }
    _syncingSelection = guard;
}

void FiberMapWorkspace::clearControlPointDots()
{
    for (QGraphicsItem* dot : _controlPointDots) {
        _scene->removeItem(dot);
        delete dot;
    }
    _controlPointDots.clear();
}

void FiberMapWorkspace::setFocusBounds(std::optional<Rect3D> bounds)
{
    if ((!bounds && !_focusBounds) || (bounds && _focusBounds &&
        bounds->low == _focusBounds->low && bounds->high == _focusBounds->high)) return;
    _focusBounds = std::move(bounds);
    _focusBoundsDirty = true;
    if (isVisible()) updateFocusBounds();
}

void FiberMapWorkspace::updateFocusBounds()
{
    for (auto& entry : _entries) {
        const std::array<QGraphicsPathItem*, 5> items{
            entry.tracedItem, entry.interpolatedItem, entry.gapItem, entry.damagedItem, entry.glowItem};
        std::array<vc3d::fiber_map::FocusPaths, 5> paths;
        if (_focusBounds) {
            for (std::size_t i = 0; i < entry.fiber.runs.size(); ++i) {
                auto split = vc3d::fiber_map::focusRunPaths(entry.fiber, i, *_focusBounds);
                auto& path = paths[static_cast<std::size_t>(runKind(entry.fiber.runs[i]))];
                path.inside.addPath(split.inside);
                path.outside.addPath(split.outside);
                paths.back().inside.addPath(split.inside);
                paths.back().outside.addPath(split.outside);
            }
        }
        for (std::size_t i = 0; i < items.size(); ++i) {
            if (auto* item = dynamic_cast<FocusPathItem*>(items[i])) {
                item->setFocusPaths(_focusBounds
                    ? std::optional{std::move(paths[i])} : std::nullopt);
            }
        }
    }
    _focusBoundsDirty = false;
}

// The solve runs in the frame the map was built in: a solve in another frame
// would place fibers the map cannot draw. The catalog's winding sense is
// offered as a fallback only; the store's own statement wins.
void FiberMapWorkspace::updateSolveFrame()
{
    if (!_solverPanel || !_solveController) return;
    // The frame a run is solved in. The layout's once there is one - a run
    // has to answer in the frame the map draws - and the project's annotation
    // volume before that: the solve reads the store, not the map, so it does
    // not wait for an Update.
    auto volume = _layoutAnnotationVolume.toStdString();
    auto handedness = _layoutCatalogHandedness;
    if (volume.empty()) {
        if (const auto annotation = _state ? _state->annotationVolume() : std::nullopt) {
            volume = annotation->volume;
            if (_controller)
                if (const auto catalog = _controller->fiberMapCatalogVolume())
                    handedness = vc3d::opendata::windingChiralityOf(catalog->orientation);
        }
    }
    _solverPanel->setFrame(volume, handedness);
    _solveController->setFrame(volume);
    // The solve's normals are read in its frame.
    _scaffoldOpenCache.reset();
    // Without a layout there is no selection to restrict a run to.
    // The runs live in the fiber store, so the list follows it: attaching a
    // store after the map was first shown must not leave an empty list.
    const auto store = _state ? _state->storeFor("fiber") : std::nullopt;
    if (!_solveController->runsLoaded() || store != _solvesStore) {
        _solvesStore = store;
        _solveController->reloadRuns();
        // Which measured constraints are already approved; the approval dock
        // offers revoking those and approving the rest.
        _solveController->reloadConstraintApprovals();
    }
}

// The approved spans of every fiber, and the stretch the approval dock has
// selected. Cheap (no solve, no store read), so every switch and every row
// click calls it.
void FiberMapWorkspace::rebuildApprovalOverlay()
{
    for (QGraphicsItem* item : _approvalItems) {
        _scene->removeItem(item);
        delete item;
    }
    _approvalItems.clear();
    rebuildHighlightOverlay();
    if (!_layoutBuilt || _layout.fibers.empty() || !_approvalPanel || !_solveController) return;
    using FadeMode = vc3d::fiber_map::ScaffoldApprovalPanel::FadeMode;
    const auto mode = _approvalPanel->fadeMode();
    if (mode == FadeMode::None) return;
    // Approved spans stay exactly as the map draws everything else; the rest
    // is faded by painting the background over them at half opacity. One path
    // for the whole map, so panning strokes one item rather than one per
    // fiber - and the approved geometry is told apart by what was *not*
    // touched, not by a second colour.
    const auto aspect = mode == FadeMode::Normals ? 1 : 0;
    QPainterPath faded;
    for (const auto& [uuid, spans] : _solveController->approvals()) {
        const auto found = _fiberIdByUuid.find(uuid);
        if (found == _fiberIdByUuid.end()) continue;
        const auto entry = _entries.find(found->second);
        if (entry == _entries.end()) continue;
        const auto& flags = spans.approved[std::size_t(aspect)];
        const auto spanCount = entry->fiber.controlArclength.empty()
            ? std::size_t(0)
            : entry->fiber.controlArclength.size() - 1;
        for (std::size_t span = 0; span < spanCount; ++span) {
            if (span < flags.size() && flags[span] != 0) continue;
            faded.addPath(pathBetweenControls(entry->fiber, std::int64_t(span), std::int64_t(span) + 1));
        }
    }
    if (faded.isEmpty()) return;
    QColor fade = activePalette().surface;
    fade.setAlpha(kFadeAlpha);
    auto* item = _scene->addPath(faded, cosmeticPen(fade, kFadeWidthPx), Qt::NoBrush);
    item->setZValue(kFiberZ + 0.1);
    _approvalItems.push_back(item);
}

// The spans the approval dock selected, as a halo of the same kind the
// selected fibers carry. Kept apart from the fade: a row click redraws one
// item and leaves the fade, which covers the whole scaffold, alone.
void FiberMapWorkspace::rebuildHighlightOverlay()
{
    for (QGraphicsItem* item : _highlightSpanItems) {
        _scene->removeItem(item);
        delete item;
    }
    _highlightSpanItems.clear();
    if (!_layoutBuilt || _layout.fibers.empty()) return;
    QPainterPath selected;
    for (const auto& span : _highlightSpans) {
        if (span.fiber == 0 || span.controlFrom < 0) continue;
        const auto entry = _entries.find(span.fiber);
        if (entry == _entries.end()) continue;
        selected.addPath(pathOfSpan(entry->fiber, span));
    }
    if (selected.isEmpty()) return;
    // Solid and on top: the stretch has to read against the fiber it is part
    // of, which a translucent halo of the fiber's own width does not.
    auto* item = _scene->addPath(selected, cosmeticPen(kSuspect, kSpanSelectionWidthPx), Qt::NoBrush);
    item->setZValue(kHighlightZ + 0.1);
    _highlightSpanItems.push_back(item);
}

// Which of the map's links the selected solve used, and which of those it
// could not satisfy. The run states the review states and the automatic
// inclusion it ran with; each link's own state decides the rest. A link
// without a store edge was not in any solve, so a followed solve does not
// walk it either.
void FiberMapWorkspace::updateFollowedSolve()
{
    vc3d::fiber_map::FollowedSolve followed;
    const auto* view = _solveController ? _solveController->selected() : nullptr;
    if (view) {
        bool approved = true, pending = false, automatic = false;
        const auto settings = nlohmann::json::parse(view->run.settingsJson, nullptr, false);
        if (settings.is_object()) {
            approved = settings.value("link_state_approved", true);
            pending = settings.value("link_state_pending", false);
            automatic = settings.value("link_include_auto", false);
            // The sense the run was solved in, which is the sense its
            // windings are drawn in.
            const auto handedness = settings.value("handedness", 0);
            followed.chirality = handedness > 0 ? 1 : (handedness < 0 ? -1 : 0);
        }
        // The seam the run counted its windings from. A run that does not
        // state it cannot be drawn at its windings: its links are still
        // marked, and the map says why it is not laid out from the run.
        const bool statesSeam = settings.is_object() && settings.contains("seam_angle") &&
                                settings["seam_angle"].is_number();
        if (statesSeam) followed.seamAngle = settings["seam_angle"].get<double>();
        else
            setOperationStatus(tr("This solve was saved without its seam angle: the map cannot be laid out from "
                                  "it. Solve again."));
        for (const auto& link : _layout.links) {
            if (link.edgeUuid.empty()) continue;
            const bool used = (link.pending ? pending : approved) && (!link.autoLink || automatic);
            if (!used) followed.unusedLinkUuids.insert(link.edgeUuid);
        }
        for (const auto& residual : view->residuals)
            if (!residual.edgeUuid.empty()) followed.violatedLinkUuids.insert(residual.edgeUuid);
        // The run's own windings: with them the map is laid out from the
        // solve - each covered fiber at the winding it assigned - instead of
        // solving the windings again from its own crossings.
        for (const auto& [uuid, winding] : view->windings) {
            if (!statesSeam) break;
            // The controller's runtime id for the store object, not the map's
            // own table: that one is filled at publication, so using it would
            // leave the first Update after selecting a run solving the
            // windings itself and then rebuilding a second time.
            const auto id = _controller ? _controller->fiberIdForUuid(uuid) : 0;
            if (id == 0) continue;
            followed.windings.emplace(id,
                                      vc3d::fiber_map::FollowedSolve::Winding{winding.winding, winding.component});
        }
        // The run's UV layout, when it solved one: the map is then drawn on it.
        for (const auto& [uuid, line] : view->uv.lines) {
            if (!statesSeam) break;
            const auto id = _controller ? _controller->fiberIdForUuid(uuid) : 0;
            if (id == 0) continue;
            followed.uvLines.emplace(id, vc3d::fiber_map::UvLine{line.arc, line.u, line.v});
        }
        if (!followed.uvLines.empty()) followed.uvWidths = view->uv.widths;
    }
    if (followed.unusedLinkUuids == _followedSolve.unusedLinkUuids &&
        followed.violatedLinkUuids == _followedSolve.violatedLinkUuids &&
        followed.windings == _followedSolve.windings && followed.chirality == _followedSolve.chirality &&
        followed.seamAngle == _followedSolve.seamAngle && followed.uvLines == _followedSolve.uvLines &&
        followed.uvWidths == _followedSolve.uvWidths)
        return;
    _followedSolve = std::move(followed);
    // A selected solve is shown at once: the map is updated from it, also
    // when it has no layout yet.
    if (_layoutBuilt || !_followedSolve.empty()) {
        setOperationStatus(_followedSolve.empty()
                               ? tr("Following the map's own evidence again — rebuilding")
                               : (_followedSolve.placesByUv()
                                      ? tr("Laying the map out on the selected solve's UV layout: %1 fibers, "
                                           "%2 links left out, %3 violated — rebuilding")
                                      : tr("Laying the map out from the selected solve: %1 fibers placed at its "
                                           "windings, %2 links left out, %3 violated — rebuilding"))
                                     .arg(_followedSolve.placesByUv() ? _followedSolve.uvLines.size()
                                                                      : _followedSolve.windings.size())
                                     .arg(_followedSolve.unusedLinkUuids.size())
                                     .arg(_followedSolve.violatedLinkUuids.size()));
        requestRebuild(false, false);
    }
}

// The spans of a highlight that the map can draw, and why each of the others
// cannot be drawn. A row of the approval list names stretches only: nothing
// here ever stands a whole fiber in for one.
std::vector<FiberMapWorkspace::HighlightSpan> FiberMapWorkspace::resolveScaffoldHighlight(
    const vc3d::fiber_map::ScaffoldHighlight& highlight, QStringList& errors) const
{
    std::vector<HighlightSpan> spans;
    for (const auto& error : highlight.errors) errors << QString::fromStdString(error);
    if (!_layoutBuilt || _layout.fibers.empty()) {
        errors << tr("the map has no layout yet; press Update");
        return spans;
    }
    for (const auto& span : highlight.spans) {
        const auto name = QString::fromStdString(span.fiberUuid).left(8);
        const auto found = _fiberIdByUuid.find(span.fiberUuid);
        if (found == _fiberIdByUuid.end()) {
            errors << tr("fiber %1 is not known to the map; press Update").arg(name);
            continue;
        }
        const auto entry = _entries.find(found->second);
        if (entry == _entries.end()) {
            errors << tr("fiber %1 is not drawn on the map (the layout left it out)").arg(name);
            continue;
        }
        if (span.controlFrom < 0 || span.controlTo <= span.controlFrom) {
            errors << tr("fiber %1: invalid control range %2 to %3").arg(name).arg(span.controlFrom).arg(span.controlTo);
            continue;
        }
        const HighlightSpan resolved{found->second, span.controlFrom, span.controlTo, span.positionFrom, span.positionTo};
        if (pathOfSpan(entry->fiber, resolved).isEmpty()) {
            errors << tr("fiber %1: controls %2 to %3 (positions %4 to %5) draw nothing; the map places %6 control "
                         "points on this fiber")
                          .arg(name).arg(span.controlFrom).arg(span.controlTo).arg(span.positionFrom).arg(span.positionTo)
                          .arg(entry->fiber.controlArclength.size());
            continue;
        }
        spans.push_back(resolved);
    }
    if (spans.empty() && errors.isEmpty()) errors << tr("the row names no stretch");
    return spans;
}

void FiberMapWorkspace::reportScaffoldHighlightErrors(const QStringList& errors)
{
    if (errors.isEmpty()) return;
    const auto message = tr("ERROR: stretch not shown - %1").arg(errors.join(QStringLiteral("; ")));
    Logger()->error("fiber map approval highlight: {}", message.toStdString());
    setOperationStatus(message);
}

void FiberMapWorkspace::showScaffoldHighlight(const vc3d::fiber_map::ScaffoldHighlight& highlight)
{
    _highlightSpans.clear();
    if (highlight.empty()) {
        setSelectedFibers({}, true);
        rebuildHighlightOverlay();
        return;
    }
    QStringList errors;
    _highlightSpans = resolveScaffoldHighlight(highlight, errors);
    // The fibers of the spans that are drawn, for the status line and the
    // strip views. Always a span selection: no halo, no network glow.
    std::vector<uint64_t> fibers;
    for (const auto& span : _highlightSpans)
        if (std::find(fibers.begin(), fibers.end(), span.fiber) == fibers.end()) fibers.push_back(span.fiber);
    setSelectedFibers(fibers, true);
    rebuildHighlightOverlay();
    reportScaffoldHighlightErrors(errors);
    // Bring what the row itself is about into view: its part of the drawn
    // spans when it is shown within something larger, else all of them.
    auto focused = _highlightSpans;
    if (!highlight.focus.empty()) {
        vc3d::fiber_map::ScaffoldHighlight own;
        own.spans = highlight.focus;
        QStringList ignored;
        focused = resolveScaffoldHighlight(own, ignored);
    }
    std::vector<QRectF> parts;
    for (const auto& span : focused) {
        const auto entry = _entries.find(span.fiber);
        if (entry != _entries.end()) parts.push_back(pathOfSpan(entry->fiber, span).boundingRect());
    }
    panIntoView(parts);
}

void FiberMapWorkspace::panIntoView(const std::vector<QRectF>& parts)
{
    if (!_view) return;
    QRectF extent;
    for (const auto& part : parts)
        if (!part.isNull()) extent = extent.isNull() ? part : extent.united(part);
    if (extent.isNull()) return;
    const QRectF visible = _view->mapToScene(_view->viewport()->rect()).boundingRect();
    if (visible.contains(extent)) return;
    // Too large to show whole at this zoom: looking at one of its parts is
    // looking at it.
    if (extent.width() > visible.width() || extent.height() > visible.height())
        for (const auto& part : parts)
            if (!part.isNull() && visible.intersects(part)) return;
    _view->centerOn(extent.center());
}

void FiberMapWorkspace::showScaffoldHover(const vc3d::fiber_map::ScaffoldHighlight& highlight)
{
    for (QGraphicsItem* item : _hoverItems) {
        _scene->removeItem(item);
        delete item;
    }
    _hoverItems.clear();
    if (highlight.empty()) return;
    QStringList errors;
    const auto spans = resolveScaffoldHighlight(highlight, errors);
    reportScaffoldHighlightErrors(errors);
    QPainterPath hovered;
    for (const auto& span : spans) {
        const auto entry = _entries.find(span.fiber);
        if (entry != _entries.end()) hovered.addPath(pathOfSpan(entry->fiber, span));
    }
    if (hovered.isEmpty()) return;
    // Apart from the selection's solid red: a dashed cyan line over a dark
    // casing, so it reads on any fiber colour and next to a selected stretch.
    auto* casing = _scene->addPath(hovered, cosmeticPen(QColor(0, 0, 0, 170), kHoverWidthPx + 2.5), Qt::NoBrush);
    casing->setZValue(kHighlightZ + 0.2);
    QPen dashed = cosmeticPen(kHover, kHoverWidthPx);
    dashed.setStyle(Qt::DashLine);
    auto* line = _scene->addPath(hovered, dashed, Qt::NoBrush);
    line->setZValue(kHighlightZ + 0.3);
    for (auto* item : {casing, line}) {
        item->setAcceptedMouseButtons(Qt::NoButton);
        _hoverItems.push_back(item);
    }
}

double FiberMapWorkspace::scaffoldRunLength(const std::string& fiberUuid) const
{
    if (!_solveController) return 0.0;
    const auto spans = _solveController->approvals().find(fiberUuid);
    return spans != _solveController->approvals().end() && !spans->second.controlArcs.empty()
        ? spans->second.controlArcs.back() : 0.0;
}

std::optional<FiberMapWorkspace::ScaffoldCrossingPlace> FiberMapWorkspace::placeScaffoldCrossing(
    uint64_t fiberId, const std::string& fiberUuid, double arc, const std::string& otherUuid, double otherArc) const
{
    if (!_controller) return std::nullopt;
    auto& cache = scaffoldOpenCache();
    const auto* own = cache.line(*_controller, fiberId);
    const auto index = own ? own->position(arc, scaffoldRunLength(fiberUuid)) : std::nullopt;
    if (!index) return std::nullopt;
    ScaffoldCrossingPlace place;
    place.linePosition = *index;
    // Where the other fiber crosses, for the line to it.
    const auto other = _fiberIdByUuid.find(otherUuid);
    if (other != _fiberIdByUuid.end())
        if (const auto* line = cache.line(*_controller, other->second))
            if (const auto point = line->point(otherArc, scaffoldRunLength(otherUuid))) place.otherPoint = *point;
    return place;
}

QString FiberMapWorkspace::scaffoldFiberLabel(const std::string& fiberUuid) const
{
    const auto found = _fiberIdByUuid.find(fiberUuid);
    const QString name = found != _fiberIdByUuid.end() && _controller ? _controller->fiberDisplayName(found->second)
                                                                      : QString();
    return name.isEmpty() ? QString::fromStdString(fiberUuid).left(8) : name;
}

void FiberMapWorkspace::refuseScaffoldOpen(const QString& reason, const QString& remedy)
{
    // What is not opened says so in a dialog: the request is never just dropped.
    const auto message = tr("NOT opened for approval: %1.").arg(reason);
    Logger()->error("fiber map: {}", message.toStdString());
    setOperationStatus(message);
    auto* box = new QMessageBox(QMessageBox::Warning, tr("Fiber approval"), message, QMessageBox::Ok, this);
    box->setInformativeText(remedy);
    box->setAttribute(Qt::WA_DeleteOnClose);
    box->open();
}

std::optional<FiberMapWorkspace::ScaffoldPieceOpen> FiberMapWorkspace::resolveScaffoldPiece(
    const std::string& fiberUuid, double arcFrom, double arcTo)
{
    if (!_controller) return std::nullopt;
    const auto found = _fiberIdByUuid.find(fiberUuid);
    if (found == _fiberIdByUuid.end()) {
        refuseScaffoldOpen(tr("fiber %1 is not on the map").arg(QString::fromStdString(fiberUuid)),
                           tr("Press Update on the fiber map, then open it again."));
        return std::nullopt;
    }
    ScaffoldPieceOpen piece;
    piece.fiberId = found->second;
    // The stretch as a range of the fiber's stored line points; without the
    // stretch's own ends, the control points that bracket it.
    if (std::isfinite(arcFrom) && std::isfinite(arcTo) && arcTo > arcFrom) {
        // The solve's arcs are in its own frame: the fiber's annotated length
        // there (its last control's arc) brings them into the open volume's.
        if (_solveController && !_solveController->approvalsLoaded()) _solveController->loadApprovals();
        const double runLength = scaffoldRunLength(fiberUuid);
        // A stretch ends on the fiber's own ends at most.
        arcFrom = std::max(arcFrom, 0.0);
        if (runLength > 0.0) arcTo = std::min(arcTo, runLength);
        const auto line = _controller->storedLineArcs(piece.fiberId);
        const auto first = line ? line->position(arcFrom, runLength) : std::nullopt;
        const auto last = line ? line->position(arcTo, runLength) : std::nullopt;
        if (!first || !last) {
            refuseScaffoldOpen(tr("the stretch (arc %1 to %2 of the solve) of fiber %3 reaches past the fiber's "
                                  "control points; the fiber was edited since the solve")
                                   .arg(arcFrom).arg(arcTo).arg(QString::fromStdString(fiberUuid).left(8)),
                               tr("Press Solve in the scaffold solver dock, then open the stretch from the new solve."));
            return std::nullopt;
        }
        if (*last > *first) {
            piece.lineFrom = *first;
            piece.lineTo = *last;
            piece.lengthVx = arcTo - arcFrom;
        }
    }
    // A stretch a solve accuses is reviewed against that solve: the annotation
    // shows the normals the run used, and interpolates on top of those.
    if (_solveController) {
        // Read once per solve and state of the store's fibers: opening the
        // same fiber again hands the same normals over.
        auto& solveNormals = scaffoldOpenCache().normals;
        QString why;
        auto known = solveNormals.find(fiberUuid);
        if (known == solveNormals.end()) {
            if (auto normals = _solveController->runFiberNormals(fiberUuid, &why)) {
                auto shared = std::make_shared<LineAnnotationController::SolverLineNormals>();
                shared->points = std::move(normals->points);
                shared->normals = std::move(normals->normals);
                known = solveNormals.emplace(fiberUuid, std::move(shared)).first;
            }
        }
        if (known != solveNormals.end()) {
            _controller->setSolverLineNormals(piece.fiberId, known->second);
        } else {
            // A stretch is reviewed against the normals of its solve. Without
            // them it is not opened: no other normals stand in.
            _controller->setSolverLineNormals(piece.fiberId, nullptr);
            refuseScaffoldOpen(
                tr("the selected solve's normals for fiber %1 cannot be read: %2")
                    .arg(QString::fromStdString(fiberUuid).left(8), why),
                tr("The approval window shows a fiber on the normals of the selected solve, one per line point. "
                   "This fiber was edited after that solve ran, so its normals belong to a line that no longer "
                   "exists.\n\nPress Solve in the scaffold solver dock, then open the fiber from the new solve."));
            return std::nullopt;
        }
    }
    return piece;
}

void FiberMapWorkspace::openScaffoldPiece(const std::string& fiberUuid, std::int64_t controlFrom,
                                          std::int64_t controlTo, double arcFrom, double arcTo)
{
    const auto piece = resolveScaffoldPiece(fiberUuid, arcFrom, arcTo);
    if (!piece) return;
    const QString run = _solveController && _solveController->selected()
        ? QString::fromStdString(_solveController->selected()->run.runUuid) : QString();
    emit openFiberApprovalRequested(piece->fiberId, run, piece->lineFrom, piece->lineTo, int(controlFrom),
                                    int(controlTo));
}

std::vector<LineAnnotationController::ApprovalCrossing> FiberMapWorkspace::scaffoldMarkedRelations(
    uint64_t fiberId, const std::string& fiberUuid,
    const std::vector<vc3d::fiber_map::ScaffoldCycleOpen::Relation>& relations) const
{
    std::vector<LineAnnotationController::ApprovalCrossing> out;
    for (const auto& relation : relations) {
        for (const bool first : {true, false}) {
            if ((first ? relation.fiberA : relation.fiberB) != fiberUuid) continue;
            LineAnnotationController::ApprovalCrossing entry;
            entry.crossing = relation.crossing;
            entry.arc = first ? relation.arcA : relation.arcB;
            entry.otherArc = first ? relation.arcB : relation.arcA;
            entry.otherUuid = first ? relation.fiberB : relation.fiberA;
            entry.marker = relation.link;
            if (relation.link) entry.kind = tr("link");
            const auto place = placeScaffoldCrossing(fiberId, fiberUuid, entry.arc, entry.otherUuid, entry.otherArc);
            if (!place) continue;
            entry.linePosition = place->linePosition;
            entry.otherPoint = place->otherPoint;
            entry.otherLabel = scaffoldFiberLabel(entry.otherUuid);
            out.push_back(std::move(entry));
        }
    }
    return out;
}

void FiberMapWorkspace::openScaffoldCycle(const vc3d::fiber_map::ScaffoldCycleOpen& cycle)
{
    if (!_controller || !_solveController || !_solveController->selected()) return;
    // A stretch is shown a little past the relations at its ends, as the
    // listed stretches are.
    constexpr double kMarginVx = 100.0;
    std::vector<LineAnnotationController::ApprovalCycleStretch> stretches;
    for (const auto& stretch : cycle.stretches) {
        const auto piece = resolveScaffoldPiece(stretch.fiberUuid, stretch.arcFrom - kMarginVx,
                                                stretch.arcTo + kMarginVx);
        if (!piece) return;
        if (!(piece->lineTo > piece->lineFrom)) {
            refuseScaffoldOpen(tr("the cycle's stretch on fiber %1 has no length on the fiber's line")
                                   .arg(QString::fromStdString(stretch.fiberUuid).left(8)),
                               tr("Press Solve in the scaffold solver dock, then open the cycle from the new solve."));
            return;
        }
        LineAnnotationController::ApprovalCycleStretch open;
        open.fiberId = piece->fiberId;
        open.lineFrom = piece->lineFrom;
        open.lineTo = piece->lineTo;
        open.lengthVx = piece->lengthVx;
        open.label = scaffoldFiberLabel(stretch.fiberUuid);
        // The cycle's relations that end on this fiber, seen from it.
        open.relations = scaffoldMarkedRelations(piece->fiberId, stretch.fiberUuid, cycle.relations);
        stretches.push_back(std::move(open));
    }
    _controller->openCycleApproval(_solveController->selected()->run.runUuid, stretches);
}

void FiberMapWorkspace::startIterativeAnnotation()
{
    if (!_solveController || !_solveController->selected()) {
        stopIterativeAnnotation(tr("Iterative annotation needs a selected solve: select one in the solves dock or "
                                   "press Solve."));
        return;
    }
    _iterative = std::make_shared<IterativeAnnotation>();
    if (_solverPanel) _solverPanel->setIterative(true);
    iterativeInputsChanged();
}

void FiberMapWorkspace::stopIterativeAnnotation(const QString& why)
{
    _iterative.reset();
    if (_solverPanel) _solverPanel->setIterative(false);
    if (!why.isEmpty()) setOperationStatus(why);
}

bool FiberMapWorkspace::iterativePreparedUsable(const std::string& run,
                                                const std::optional<vc3d::fiber_map::ScaffoldStretchRange>& skip) const
{
    // Of the selected solve - its normals are that solve's - and picked
    // around the stretch open now. Approvals read since do not matter: the
    // stretch after it is picked against them.
    return _iterative && _solveController && _solveController->selected() &&
           run == _solveController->selected()->run.runUuid && skip == _iterative->skip;
}

void FiberMapWorkspace::iterativeInputsChanged()
{
    if (!_iterative) return;
    ++_iterative->generation;
    // A prepared stretch stays ready to open until a newer one replaces it.
    if (_iterative->prepared && !iterativePreparedUsable(_iterative->prepared->runUuid, _iterative->prepared->skip))
        _iterative->prepared.reset();
    prepareIterativeStretch();
}

void FiberMapWorkspace::prepareIterativeStretch()
{
    using namespace vc3d::fiber_map;
    auto iterative = _iterative;
    if (!iterative || iterative->preparing || !_solveController) return;
    const auto* view = _solveController->selected();
    if (!view) {
        setOperationStatus(tr("Iterative annotation: waiting for a solve to be selected"));
        return;
    }
    // A solve of an annotation that has changed since names stretches that
    // may no longer exist; the next solve is waited for.
    if (_solveController->runStale(view->run)) {
        setOperationStatus(tr("Iterative annotation: the selected solve is outdated - waiting for a new one"));
        return;
    }
    if (view->constraints.empty()) {
        stopIterativeAnnotation(tr("Iterative annotation stopped: the selected solve was saved without its "
                                   "constraints. Press Solve in the scaffold solver dock."));
        return;
    }
    if (!_solveController->approvalsLoaded()) {
        // Announced by approvalsChanged, which prepares again.
        _solveController->loadApprovals();
        if (!_solveController->approvalsLoaded())
            stopIterativeAnnotation(tr("Iterative annotation stopped: the fiber approvals could not be read (%1)")
                                        .arg(_solveController->lastError()));
        return;
    }
    QString why;
    auto source = _solveController->runNormalsSource(&why);
    if (!source) {
        stopIterativeAnnotation(tr("Iterative annotation stopped: %1").arg(why));
        return;
    }
    iterative->preparing = true;
    setOperationStatus(tr("Iterative annotation: preparing the next stretch"));
    auto* watcher = new QFutureWatcher<IterativeAnnotation::Prepared>(this);
    connect(watcher, &QFutureWatcher<IterativeAnnotation::Prepared>::finished, this, [this, watcher, iterative]() {
        watcher->deleteLater();
        iterative->preparing = false;
        // Stopped, or stopped and started again, meanwhile.
        if (_iterative != iterative) return;
        auto result = watcher->result();
        Logger()->info("iterative annotation: prepared in {:.2f} s pick + {:.2f} s normals (generation {}, now {})",
                       result.pickSeconds, result.normalsSeconds, result.generation, iterative->generation);
        const bool current = result.generation == iterative->generation;
        // An older preparation still serves until the current one is ready.
        if (iterativePreparedUsable(result.runUuid, result.skip) &&
            (!iterative->prepared || iterative->prepared->generation < result.generation))
            iterative->prepared = std::move(result);
        if (!current) prepareIterativeStretch();
        if (iterative->openWhenReady && iterative->prepared) openPreparedIterativeStretch();
        else if (iterative->prepared) setOperationStatus(tr("Iterative annotation: the next stretch is ready"));
    });
    watcher->setFuture(QtConcurrent::run(
        &iterative->pool,
        [generation = iterative->generation, skip = iterative->skip, source = std::move(*source),
         constraints = view->constraints, crossings = view->crossings, windings = view->windings,
         approvals = _solveController->approvals(), reviewed = _solveController->approvedConstraints()]() {
            IterativeAnnotation::Prepared out;
            const auto started = std::chrono::steady_clock::now();
            out.generation = generation;
            out.runUuid = source.runUuid;
            out.skip = skip;
            std::vector<ScaffoldSourceConstraint> all, violated;
            try {
                all = scaffoldSources(constraints);
            } catch (const std::exception& problem) {
                out.error = QString::fromUtf8(problem.what());
                return out;
            }
            // A crossing a reviewer decided costs nothing any more.
            for (const auto& source : all)
                if (source.cost > 0) violated.push_back(source);
            violated = scaffoldUnreviewedSources(std::move(violated), reviewed);
            out.solve = scaffoldViolationCounts(all, reviewed);
            // A stretch is reviewed on its solve's normals: one on a fiber the
            // solve solved no normal for cannot open, so it is not picked.
            auto stretches = scaffoldListedStretches(violated, crossings, windings, approvals);
            std::erase_if(stretches, [&](const ScaffoldListedStretch& stretch) {
                const auto found = windings.find(stretch.fiberUuid);
                return found == windings.end() || !found->second.normalSign;
            });
            out.pick = scaffoldIterativePick(stretches, violated, skip);
            out.pickSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
            if (!out.pick) return out;
            out.stretch = scaffoldViolationCounts(
                all, reviewed, ScaffoldStretchRange{out.pick->stretch.fiberUuid, out.pick->stretch.arcFrom,
                                                    out.pick->stretch.arcTo});
            const auto& fiber = out.pick->stretch.fiberUuid;
            const auto normalsStarted = std::chrono::steady_clock::now();
            out.normals = ScaffoldSolveController::readRunFiberNormals(
                source, fiber, *windings.at(fiber).normalSign, &out.error);
            out.normalsSeconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - normalsStarted).count();
            return out;
        }));
}

void FiberMapWorkspace::openPreparedIterativeStretch()
{
    using namespace vc3d::fiber_map;
    auto iterative = _iterative;
    if (!iterative || !iterative->openWhenReady || !iterative->prepared ||
        !iterativePreparedUsable(iterative->prepared->runUuid, iterative->prepared->skip) || !_solveController ||
        !_controller)
        return;
    const auto prepared = std::move(*iterative->prepared);
    iterative->prepared.reset();
    if (!prepared.pick && !prepared.error.isEmpty()) {
        stopIterativeAnnotation(tr("Iterative annotation stopped: %1").arg(prepared.error));
        return;
    }
    if (!prepared.pick) {
        stopIterativeAnnotation(tr("Iterative annotation finished: the selected solve leaves no stretch to approve"));
        return;
    }
    const auto& pick = *prepared.pick;
    if (!prepared.normals) {
        stopIterativeAnnotation(tr("Iterative annotation stopped: the solve's normals for fiber %1 cannot be read: %2")
                                    .arg(scaffoldFiberLabel(pick.stretch.fiberUuid), prepared.error));
        return;
    }
    // The normals read on the worker are the ones the open hands over.
    auto normals = std::make_shared<LineAnnotationController::SolverLineNormals>();
    normals->points = prepared.normals->points;
    normals->normals = prepared.normals->normals;
    scaffoldOpenCache().normals[pick.stretch.fiberUuid] = std::move(normals);
    // The stretch window, as a double-click on the listed stretch opens it,
    // with the stretch's expensive violations marked.
    const auto piece = resolveScaffoldPiece(pick.stretch.fiberUuid, pick.stretch.arcFrom, pick.stretch.arcTo);
    if (!piece) {
        stopIterativeAnnotation(tr("Iterative annotation stopped: the stretch of fiber %1 could not be placed")
                                    .arg(scaffoldFiberLabel(pick.stretch.fiberUuid)));
        return;
    }
    std::vector<ScaffoldCycleOpen::Relation> relations;
    for (const auto& source : pick.marked)
        relations.push_back({source.fiberA, source.fiberB, source.arcA, source.arcB,
                             source.kind == ScaffoldSourceKind::Link, source.crossing});
    LineAnnotationController::ApprovalMarks marks;
    marks.relations = scaffoldMarkedRelations(piece->fiberId, pick.stretch.fiberUuid, relations);
    // The geometry is to be approved on every stretch; the normals where a
    // sign bound on it is violated.
    marks.geometry = true;
    marks.normals = prepared.stretch.sign > 0;
    marks.iterative = true;
    const auto countsText = [](const ScaffoldViolationCounts& counts) {
        return tr("violated, of all:\n  sign %1/%2\n  winding %3/%4\n  continuation %5/%6")
            .arg(counts.sign).arg(counts.signTotal)
            .arg(counts.winding).arg(counts.windingTotal)
            .arg(counts.continuation).arg(counts.continuationTotal);
    };
    marks.costs = tr("Solve: cost %1\n%2\n\nStretch: cost %3\n%4 per 1000 vx\n%5")
                      .arg(prepared.solve.cost, 0, 'f', 1)
                      .arg(countsText(prepared.solve))
                      .arg(pick.stretch.cost, 0, 'f', 2)
                      .arg(1000. * pick.stretch.density, 0, 'f', 2)
                      .arg(countsText(prepared.stretch));
    const auto& marked = marks.relations;
    // Where each mark lies: on this fiber and on the other one, so a mark the
    // window draws in the wrong place can be told from a crossing that is.
    {
        const auto* own = scaffoldOpenCache().line(*_controller, piece->fiberId);
        const double length = scaffoldRunLength(pick.stretch.fiberUuid);
        for (std::size_t i = 0; i < marked.size(); ++i) {
            const auto& entry = marked[i];
            const auto here = own ? own->point(entry.arc, length) : std::nullopt;
            const auto& there = entry.otherPoint;
            const double apart = here && std::isfinite(there[0]) ? double(cv::norm(*here - there))
                                                                 : std::numeric_limits<double>::quiet_NaN();
            Logger()->info("iterative annotation: mark {} of {}: fiber {} arc {:.1f} (line position {:.2f}) at "
                           "({:.1f}, {:.1f}, {:.1f}); other fiber {} arc {:.1f} at ({:.1f}, {:.1f}, {:.1f}); "
                           "{:.1f} vx apart",
                           i + 1, marked.size(), scaffoldFiberLabel(pick.stretch.fiberUuid).toStdString(), entry.arc,
                           entry.linePosition, here ? (*here)[0] : NAN, here ? (*here)[1] : NAN,
                           here ? (*here)[2] : NAN, entry.otherLabel.toStdString(), entry.otherArc, there[0],
                           there[1], there[2], apart);
        }
    }
    const auto surface = _controller->openFiberApproval(
        piece->fiberId, _solveController->selected()->run.runUuid, piece->lineFrom, piece->lineTo, -1, -1,
        std::move(marks));
    if (surface.empty()) {
        stopIterativeAnnotation(tr("Iterative annotation stopped: the stretch of fiber %1 could not be opened")
                                    .arg(scaffoldFiberLabel(pick.stretch.fiberUuid)));
        return;
    }
    Logger()->info("iterative annotation: opened fiber {} arcs {:.0f}-{:.0f}, cost {:.3f}, {:.3f} per 1000 vx",
                   scaffoldFiberLabel(pick.stretch.fiberUuid).toStdString(), pick.stretch.arcFrom,
                   pick.stretch.arcTo, pick.stretch.cost, 1000. * pick.stretch.density);
    setOperationStatus(tr("Iterative annotation: fiber %1, %2-%3 vx, cost %4 per 1000 vx, %5 constraints marked")
                           .arg(scaffoldFiberLabel(pick.stretch.fiberUuid))
                           .arg(pick.stretch.arcFrom, 0, 'f', 0)
                           .arg(pick.stretch.arcTo, 0, 'f', 0)
                           .arg(1000. * pick.stretch.density, 0, 'f', 3)
                           .arg(pick.marked.size()));
    iterative->surface = surface;
    iterative->skip = ScaffoldStretchRange{pick.stretch.fiberUuid, pick.stretch.arcFrom, pick.stretch.arcTo};
    iterative->openWhenReady = false;
    iterativeInputsChanged();
}

void FiberMapWorkspace::paintFiberEmphasis(FiberEntry& entry,
                                           FiberEmphasis emphasis)
{
    const FiberMapPalette& theme = activePalette();
    const QColor color = fiberColor(entry.fiber.hvTag, theme);
    const bool selected = emphasis == FiberEmphasis::Selected;
    if (entry.tracedItem) {
        entry.tracedItem->setPen(cosmeticPen(
            color, selected ? kTracedHighlightWidth : kTracedWidth));
        entry.tracedItem->setZValue(selected ? kHighlightZ : kFiberZ);
    }
    if (entry.interpolatedItem) {
        entry.interpolatedItem->setPen(interpolatedPen(
            tint(color, theme.surface, 0.45),
            selected ? kInterpolatedHighlightWidth : kInterpolatedWidth));
        entry.interpolatedItem->setZValue(selected ? kHighlightZ : kFiberZ);
    }
    if (entry.gapItem) {
        entry.gapItem->setPen(gapPen(
            gapLineColor(255), selected ? kTracedHighlightWidth : kTracedWidth));
        entry.gapItem->setZValue(selected ? kHighlightZ : kFiberZ);
    }
    if (entry.damagedItem) {
        entry.damagedItem->setPen(gapPen(
            damagedColor(255), selected ? kTracedHighlightWidth : kTracedWidth));
        entry.damagedItem->setZValue(selected ? kHighlightZ : kFiberZ);
    }
    // The network role adds a halo behind the unchanged lines; every other
    // role removes it. The halo strokes the fiber's whole geometry (traced
    // and interpolated runs alike) in one soft ribbon.
    if (emphasis == FiberEmphasis::Network || selected) {
        if (entry.glowItem == nullptr) {
            QPainterPath path;
            for (const vc3d::fiber_map::Run& run : entry.fiber.runs) {
                if (run.points.size() < 2) {
                    continue;
                }
                path.moveTo(run.points.front());
                for (std::size_t i = 1; i < run.points.size(); ++i) {
                    path.lineTo(run.points[i]);
                }
            }
            QColor glow = color;
            glow.setAlpha(selected ? kSelectedGlowAlpha : kNetworkGlowAlpha);
            entry.glowItem = new FocusPathItem(path);
            entry.glowItem->setPen(
                cosmeticPen(glow, selected ? kSelectedGlowWidthPx : kNetworkGlowWidthPx));
            _scene->addItem(entry.glowItem);
            entry.glowItem->setZValue(kNetworkGlowZ);
            if (_focusBounds) updateFocusBounds();
        }
    } else if (entry.glowItem != nullptr) {
        _scene->removeItem(entry.glowItem);
        delete entry.glowItem;
        entry.glowItem = nullptr;
    }
}

vc3d::fiber_map::gaps::GapFieldParams FiberMapWorkspace::gapFieldParams(
    std::optional<double> voxelSizeUm) const
{
    // The same conversion as the layout's intents: the package's voxel size
    // when known, the documented assumption otherwise.
    const double vxPerCm = kUmPerCm / voxelSizeUm.value_or(kAssumedVoxelSizeUm);
    vc3d::fiber_map::gaps::GapFieldParams params;
    params.cellVx = kGapCellCm * vxPerCm;
    params.saturationVx =
        (_gapSaturationSpin ? _gapSaturationSpin->value() : kGapSaturationDefaultCm) * vxPerCm;
    params.acrossWeight = kGapAcrossWeight;
    params.fade = _gapFadeCheck ? _gapFadeCheck->isChecked() : kGapFadeDefault;
    // The spinbox counts neighbouring windings that still count; the field
    // wants the first winding that no longer does.
    params.fadeWindings =
        (_gapFadeWindingsSpin ? _gapFadeWindingsSpin->value() : kGapFadeWindingsDefault) + 1;
    params.seedInterpolated = true;
    return params;
}

void FiberMapWorkspace::addGapTiles()
{
    _gapTiles.clear();
    // Only a field the toolbar currently describes is ever drawn: a scene
    // rebuild for any reason (publish, theme change) must not resurrect a
    // field whose replacement failed or is still pending.
    if (!_scene || !_gapField || _gapField->empty() || !_gapsCheck || !_gapsCheck->isChecked() ||
        !gapSettingsMatchPublished()) {
        if (!gapSettingsMatchPublished()) {
            // Coloured for a field the toolbar has moved past: never shown.
            _pendingGapTiles.clear();
        }
        return;
    }
    const vc3d::fiber_map::gaps::GapField& field = *_gapField;
    const FiberMapPalette& theme = activePalette();
    const std::vector<vc3d::fiber_map::gaps::GapFieldTile> tiles =
        vc3d::fiber_map::gaps::gapFieldTiles(field, kGapTileCols);
    // The worker coloured the tiles for the theme in force at job start;
    // they are used once, here, and the GUI thread only wraps them. Any
    // other time (a theme change, a toggle after the scene was rebuilt
    // without them) they are coloured again from the field here - a table
    // read per cell, rows in parallel: milliseconds even at the cell cap.
    std::vector<QImage> images;
    if (!_pendingGapTiles.empty() && _pendingGapTilesDark == isDarkPalette(theme) &&
        _pendingGapTiles.size() == tiles.size()) {
        images = std::move(_pendingGapTiles);
    } else {
        images = colourGapTiles(field, gapColourTable(theme));
    }
    _pendingGapTiles.clear();
    for (std::size_t i = 0; i < tiles.size() && i < images.size(); ++i) {
        const vc3d::fiber_map::gaps::GapFieldTile& tile = tiles[i];
        QGraphicsPixmapItem* item = _scene->addPixmap(QPixmap::fromImage(std::move(images[i])));
        item->setTransformationMode(Qt::SmoothTransformation);
        item->setPos(tile.sceneRect.topLeft());
        item->setTransform(QTransform::fromScale(field.cellVx, field.cellVx));
        item->setZValue(kGapZ);
        _gapTiles.push_back(item);
    }
}

void FiberMapWorkspace::setGapTilesVisible(bool visible)
{
    for (QGraphicsItem* tile : _gapTiles) {
        tile->setVisible(visible);
    }
}

bool FiberMapWorkspace::gapSettingsMatchPublished() const
{
    if (!_layoutBuilt) {
        return false;
    }
    const bool want = _gapsCheck && _gapsCheck->isChecked();
    // The same conversion the job used: at publish _voxelSizeUm became the
    // snapshot's, so equal settings compare equal exactly.
    return vc3d::fiber_map::gaps::sameGapSettings(
        _gapPublishedWanted, _gapFieldParams, want, gapFieldParams(_voxelSizeUm));
}

bool FiberMapWorkspace::rebuildInFlight() const
{
    return _rebuildQueue.state() != vc3d::fiber_map::FiberMapRebuildQueue::State::Idle;
}

void FiberMapWorkspace::reconcileGapTiles()
{
    const bool show = _gapsCheck && _gapsCheck->isChecked() && gapSettingsMatchPublished();
    if (show && _gapTiles.empty()) {
        addGapTiles();
    }
    setGapTilesVisible(show);
}

void FiberMapWorkspace::requestGapRebuild()
{
    if (!rebuildInFlight() && !_layoutBuilt) {
        // Nothing to update yet: the first build reads the toolbar itself.
        return;
    }
    // With a build in flight this coalesces into the pending slot, and
    // finishRebuild() dispatches it if the settings do not match what that
    // build captured - or drops it if they do (moved and moved back).
    requestRebuild(false);
}

void FiberMapWorkspace::handleGapsToggled(bool checked)
{
    updateGapLegend();
    refreshGapStatus();
    if (!checked) {
        setGapTilesVisible(false);
        return;
    }
    // While a build is in flight the published settings say nothing about
    // what it captured; the reconciliation belongs to its epilogue.
    if (rebuildInFlight()) {
        requestGapRebuild();
        return;
    }
    // The published build already asked for exactly this: show its field
    // again (nothing to show when that build's field failed; the status
    // line said so). Anything else needs the worker.
    if (gapSettingsMatchPublished()) {
        reconcileGapTiles();
        return;
    }
    requestGapRebuild();
}

void FiberMapWorkspace::handleGapParamsChanged()
{
    updateGapLegend();
    refreshGapStatus();
    if (!_gapsCheck || !_gapsCheck->isChecked()) {
        return;
    }
    // Shown iff the published field is what the toolbar now asks for: a
    // moved setting hides the old field at once rather than leaving colours
    // on the map that the legend no longer describes; moved back (with
    // nothing in flight to disagree) it shows again.
    reconcileGapTiles();
    if (!rebuildInFlight() && gapSettingsMatchPublished()) {
        return;
    }
    requestGapRebuild();
}

QString FiberMapWorkspace::gapStatusSuffix() const
{
    if (!_layoutBuilt || !_gapsCheck || !_gapsCheck->isChecked() || !_gapPublishedWanted) {
        return QString();
    }
    QString suffix;
    if (_gapField && !_gapField->empty()) {
        suffix += tr(" · gaps to %1").arg(formatMapLength(_gapField->saturationVx));
        if (_gapField->seedFiberCount == 0) {
            suffix += tr(" (no fibers to seed)");
        } else if (!_gapField->folded) {
            suffix += tr(" (this winding only: no sheet pitch)");
        } else if (_gapField->faded) {
            suffix += tr(" (fades out beyond %1 windings)").arg(_gapFieldParams.fadeWindings - 1);
        }
        if (_gapField->foldTruncated) {
            suffix += tr(", fold cap reached");
        }
        if (_gapField->cellCoarsened) {
            suffix += tr(", coarse cells");
        }
        if (!gapSettingsMatchPublished()) {
            suffix += tr(" — settings changed, press Update");
        }
    } else if (!_gapPublishedError.isEmpty()) {
        suffix += tr(" · gaps failed: %1").arg(_gapPublishedError);
    }
    return suffix;
}

void FiberMapWorkspace::refreshGapStatus()
{
    if (!_layoutBuilt || !_statusLabel) {
        return;
    }
    _freshStatus = _freshStatusBase + gapStatusSuffix();
    // Only the resting text is recomposed; a stale banner keeps the floor.
    if (_staleReason.isEmpty() && _latchedReason.isEmpty()) {
        updateSelectionStatus();
    }
}

void FiberMapWorkspace::updateGapLegend()
{
    if (!_gapLegend || !_gapLegendZero || !_gapSaturationSpin || !_gapFadeCheck ||
        !_gapFadeWindingsSpin || !_gapsCheck) {
        return;
    }
    const bool on = _gapsCheck->isChecked();
    for (QWidget* widget : std::initializer_list<QWidget*>{_gapLegendZero, _gapLegend,
                                                            _gapSaturationSpin, _gapFadeCheck}) {
        widget->setEnabled(on);
    }
    _gapFadeWindingsSpin->setEnabled(on && _gapFadeCheck->isChecked());
    // The ramp between the scale's two ends.
    constexpr int kWidth = 72;
    constexpr int kHeight = 10;
    // Painted over the map's own ground colour, as the layer is in the scene.
    const FiberMapPalette& theme = activePalette();
    QPixmap ramp(kWidth, kHeight);
    ramp.fill(tint(theme.surface, theme.ink, 0.045));
    {
        QPainter painter(&ramp);
        for (int x = 0; x < kWidth; ++x) {
            const float t = static_cast<float>(x) / static_cast<float>(kWidth - 1);
            painter.fillRect(x, 0, 1, kHeight, QColor::fromRgba(qUnpremultiply(gapColour(t, theme))));
        }
    }
    _gapLegend->setPixmap(ramp);
    // One tooltip for the whole scale. The distance is a physical intent; when
    // the package cannot say how big a voxel is, the map converts it with the
    // documented assumption and the status line says lengths are in voxels.
    QString scale = tr("Gap colour scale: gaps this far or farther from every fiber\n"
                       "get the strongest colour; on a fiber the map is faintest.");
    if (!_voxelSizeUm) {
        scale += tr("\nVoxel size unknown: %1 cm is taken at %2 \u00b5m per voxel.")
                     .arg(_gapSaturationSpin->value(), 0, 'f', 1)
                     .arg(kAssumedVoxelSizeUm);
    }
    for (QWidget* widget : std::initializer_list<QWidget*>{_gapLegendZero, _gapLegend,
                                                            _gapSaturationSpin}) {
        widget->setToolTip(scale);
    }
}

bool FiberMapWorkspace::endpointAutoPending(uint64_t fiberId, int controlIndex) const
{
    const auto it = _endpointReviews.find(vc3d::fiber_map::EndpointKey{fiberId, controlIndex});
    return it != _endpointReviews.end() && it->second.autoPending;
}

std::optional<FiberMapWorkspace::EndpointLook> FiberMapWorkspace::endpointLook(
    uint64_t fiberId, int controlIndex) const
{
    // From the endpoint's review state over EVERY link (the layout keeps
    // only the links it placed): the palette of the winning state (pending
    // over approved; the orange same-H/V warning when the winning state has
    // one; the automatic palette when every pending link is automatic), the
    // triangle.
    const auto it = _endpointReviews.find(vc3d::fiber_map::EndpointKey{fiberId, controlIndex});
    if (it == _endpointReviews.end() || !it->second.linked) {
        return std::nullopt;
    }
    const vc3d::fiber_map::EndpointReview& review = it->second;
    const LinkPalette& palette = review.pending
        ? (review.autoPending ? (review.sameHv ? kLinkSameTypeAuto : kLinkCrossAuto)
                              : (review.sameHv ? kLinkSameTypePending : kLinkCrossPending))
        : (review.sameHv ? kLinkSameType : kLinkCross);
    EndpointLook look;
    look.fill = palette.brush;
    look.pen = palette.pen;
    look.pending = review.pending;
    look.automatic = review.autoPending;
    look.anyAuto = review.anyAuto;
    look.adjacent = review.adjacent;
    return look;
}

void FiberMapWorkspace::setHighlightedFiber(uint64_t fiberId)
{
    cancelAutoLinkResume();
    clearOperationStatus();
    setSelectedFibers(fiberId != 0 ? std::vector<uint64_t>{fiberId} : std::vector<uint64_t>{});
}

void FiberMapWorkspace::setSelectedFibers(std::vector<uint64_t> fibers, bool spanSelection)
{
    const bool wasSpanSelection = _spanSelection;
    _spanSelection = spanSelection;
    // Only fibers on the map can be selected; order kept, at most two.
    fibers.erase(std::remove_if(fibers.begin(), fibers.end(),
                                [this](uint64_t id) { return !_entries.contains(id); }),
                 fibers.end());
    while (fibers.size() > 2) {
        fibers.erase(fibers.begin());
    }
    if (fibers == _selectedFibers && !_spanSelection && !wasSpanSelection) {
        return;
    }
    // Restore the previous selection and its network's glow.
    for (const uint64_t previous : _selectedFibers) {
        if (const auto entry = _entries.find(previous); entry != _entries.end()) {
            paintFiberEmphasis(*entry, FiberEmphasis::Plain);
        }
    }
    for (const uint64_t member : _networkEmphasized) {
        if (const auto entry = _entries.find(member); entry != _entries.end()) {
            paintFiberEmphasis(*entry, FiberEmphasis::Plain);
        }
    }
    _networkEmphasized.clear();
    clearControlPointDots();
    _selectedFibers = std::move(fibers);
    _highlightedFiber = _selectedFibers.empty() ? 0 : _selectedFibers.back();
    updateSelectionStatus();
    if (_highlightedFiber == 0) {
        return;
    }
    // The most recent fiber's whole linked network glows; every selected
    // fiber itself gets the full treatment and its control dots. A span
    // selection leaves the network alone: what is being looked at is one
    // stretch, not a network.
    if (const auto entry = _entries.find(_highlightedFiber);
        !_spanSelection && entry != _entries.end() && entry->networkId >= 0) {
        for (auto other = _entries.begin(); other != _entries.end(); ++other) {
            if (other->networkId == entry->networkId &&
                std::find(_selectedFibers.begin(), _selectedFibers.end(), other.key()) ==
                    _selectedFibers.end()) {
                paintFiberEmphasis(*other, FiberEmphasis::Network);
                _networkEmphasized.push_back(other.key());
            }
        }
    }
    for (const uint64_t fiberId : _selectedFibers) {
        if (const auto entry = _entries.find(fiberId); entry != _entries.end()) {
            paintFiberEmphasis(*entry, _spanSelection ? FiberEmphasis::Plain : FiberEmphasis::Selected);
            std::optional<std::pair<std::int64_t, std::int64_t>> range;
            for (const auto& span : _highlightSpans)
                if (span.fiber == fiberId) {
                    range = {span.controlFrom, span.controlTo};
                    break;
                }
            drawControlPointDots(fiberId, range);
        }
    }
}

void FiberMapWorkspace::updateSelectionStatus()
{
    // Two selected fibers are named in the status line (the fresh status
    // only; a stale banner outranks the selection).
    if (!_statusLabel || !_layoutBuilt || !_staleReason.isEmpty()) {
        return;
    }
    _statusLabel->setStyleSheet(_freshStatusStyle);
    if (_selectedFibers.size() == 2 && _controller) {
        _statusLabel->setText(composeStatus(
            tr("%1 · Selected: %2, %3")
                .arg(_freshStatus, _controller->fiberDisplayName(_selectedFibers[0]),
                     _controller->fiberDisplayName(_selectedFibers[1]))));
    } else {
        _statusLabel->setText(composeStatus(_freshStatus));
    }
}

void FiberMapWorkspace::drawControlPointDots(uint64_t fiberId,
                                             std::optional<std::pair<std::int64_t, std::int64_t>> controlRange)
{
    const auto entry = _entries.constFind(fiberId);
    if (entry == _entries.constEnd()) {
        return;
    }
        const FiberMapPalette& theme = activePalette();
    const QColor color = fiberColor(entry->fiber.hvTag, theme);
    const double vxPerCm = sceneVxPerCm();
    // The selected fiber's dots cover the scene's kollesis markers, so a
    // tagged point keeps its look here: a hollow yellow ring when unlinked,
    // the link fill inside the yellow ring when linked.
    for (std::size_t i = 0; i < entry->fiber.controlPoints.size(); ++i) {
        // A span's selection marks that span's own controls, not the fiber's.
        if (controlRange &&
            (std::int64_t(i) < controlRange->first || std::int64_t(i) > controlRange->second))
            continue;
        QBrush fill(color);
        QPen rim = cosmeticPen(theme.chipInk, 1.0);
        const bool kollesis =
            i < entry->fiber.kollesisTerminations.size() && entry->fiber.kollesisTerminations[i];
        const bool breakTag = !kollesis && i < entry->fiber.breaks.size() && entry->fiber.breaks[i];
        // An unreviewed automatic link on this control: the automatic
        // palette (automaticLinkMarker, the rule every renderer draws).
        const auto look = endpointLook(fiberId, static_cast<int>(i));
        const bool anyAuto = look && look->anyAuto;
        const bool triangle = look && look->adjacent;
        // The pre-existing rule for the tag fill of a selected point: the
        // link's palette only through a placed, non-suspect link (a point
        // linked only by suspect links, or only to unplaceable fibers,
        // stays hollow); an automatic link fills it regardless.
        bool placedNonSuspectLink = false;
        for (const vc3d::fiber_map::PlacedLink& link : _layout.links) {
            if (link.suspect) {
                continue;
            }
            if ((link.fiberA == fiberId && link.cpA == static_cast<int>(i)) ||
                (link.fiberB == fiberId && link.cpB == static_cast<int>(i))) {
                placedNonSuspectLink = true;
                break;
            }
        }
        if (kollesis || breakTag) {
            if (look && (placedNonSuspectLink || anyAuto)) {
                fill = QBrush(look->fill);
            } else {
                fill = QBrush(Qt::NoBrush);
            }
            rim = kollesis ? cosmeticPen(kollesisColor(255), kKollesisRimWidthPx)
                           : dottedPen(breakColor(255), kKollesisRimWidthPx);
        } else if (anyAuto && look) {
            // An untagged endpoint with an automatic link: the look's palette
            // (the automatic one when every pending link is automatic, the
            // pending one for a mixed point), fill and outline.
            fill = QBrush(look->fill);
            rim = cosmeticPen(look->pen, 1.0);
        }
        auto* dot = new ScaledDot(fill, rim,
                                  kControlDotRadiusCm * vxPerCm, kMinControlDotPx,
                                  kMaxControlDotPx, kControlDotBoundsCm * vxPerCm,
                                  /*triangle=*/triangle);
        _scene->addItem(dot);
        dot->setPos(entry->fiber.controlPoints[i]);
        dot->setZValue(kHighlightZ + 1.0);
        dot->setData(0, QVariant::fromValue<qulonglong>(fiberId));
        dot->setData(1, static_cast<int>(i));
        _controlPointDots.push_back(dot);
    }
}

void FiberMapWorkspace::handleControlPointMenu(const QPointF& scenePos, const QPoint& globalPos)
{
    // The menu acts on a selected fiber only, and only when the click lands
    // on it - its line or one of its control dots. Selecting by left click
    // first is what says, unambiguously, which fiber "Delete" means; a
    // ctrl+right-click elsewhere does nothing rather than guess. With two
    // fibers selected the one under the click is the subject.
    if (_selectedFibers.empty() || !_controller) {
        return;
    }
    if (refreshStaleState()) {
        return;
    }
    const double subjectTolerance = sceneTolerance(kControlDotTolerancePx);
    const auto landsOn = [this, &scenePos, subjectTolerance](uint64_t candidate) {
        if (fiberAt(scenePos) == candidate) {
            return true;
        }
        for (QGraphicsItem* dot : _controlPointDots) {
            if (dot->data(0).toULongLong() != candidate) {
                continue;
            }
            const QPointF delta = scenePos - dot->pos();
            if (std::sqrt(QPointF::dotProduct(delta, delta)) <= subjectTolerance) {
                return true;
            }
        }
        return false;
    };
    uint64_t fiberId = 0;
    for (auto it = _selectedFibers.rbegin(); it != _selectedFibers.rend(); ++it) {
        if (landsOn(*it)) {
            fiberId = *it;
            break;
        }
    }
    if (fiberId == 0) {
        return;
    }
    const auto entry = _entries.constFind(fiberId);
    if (entry == _entries.constEnd()) {
        return;
    }

    // Grabbing a dot must work wherever it is drawn: kControlDotTolerancePx is
    // the floor, the dot's drawn radius at this zoom takes over once it is
    // the bigger of the two.
    const double vxPerCm = sceneVxPerCm();
    const double drawnRadius = scaledDotRadius(
        kControlDotRadiusCm * vxPerCm, kMinControlDotPx, kMaxControlDotPx,
        kControlDotBoundsCm * vxPerCm, std::abs(_view->transform().m11()));
    const double tolerance = std::max(sceneTolerance(kControlDotTolerancePx), drawnRadius);
    int bestIndex = -1;
    double bestDistance = tolerance;
    for (QGraphicsItem* dot : _controlPointDots) {
        if (dot->data(0).toULongLong() != fiberId) {
            continue;
        }
        const QPointF delta = scenePos - dot->pos();
        const double distance = std::sqrt(QPointF::dotProduct(delta, delta));
        if (distance <= bestDistance) {
            bestDistance = distance;
            bestIndex = dot->data(1).toInt();
        }
    }
    if (bestIndex < 0 && fiberAt(scenePos) != fiberId) {
        return;
    }

    const std::string fileName = entry->fiber.fileName;
    const QString displayName = _controller->fiberDisplayName(fiberId);
    // menu.exec() runs a nested event loop, so the fiber set can change while
    // the menu is open. Two protections: the dependency set is captured now and
    // re-compared when an action fires, because bestIndex indexes the control
    // points as they were when the menu was built — an edit in between could
    // have made it mean a different point, or none; and the fiber must still
    // be in the store under the captured id and file name at that same moment.
    const vc3d::fiber_map::FiberMapDependencies menuDependencies =
        currentDependencies();
    // Parentless: exec() runs a nested event loop, and a parented stack menu would
    // be deleted by its parent if the workspace went away inside it and then
    // destroyed again by stack unwinding.
    QMenu menu;
    if (bestIndex >= 0) {
        QAction* action = menu.addAction(tr("Go to control point %1 in %2")
                                            .arg(bestIndex)
                                            .arg(displayName));
    connect(action, &QAction::triggered, this,
            [this, fiberId, fileName, bestIndex, menuDependencies]() {
                if (!_controller) {
                    return;
                }
                // The shared decision, against the menu's own capture rather
                // than the layout's: the question here is whether anything
                // moved while the menu was open. Applied non-destructively —
                // this runs inside menu.exec()'s nested event loop, and
                // refreshStaleState() can reach clearLayout(), which tears
                // down scene items while the press that opened the menu is
                // still unwinding. The banner goes up now; a clear, if one is
                // due, happens at the next natural moment.
                const StaleVerdict verdict = vc3d::fiber_map::staleVerdictFor(
                    menuDependencies, currentDependencies(),
                    /*layoutBuilt=*/true, QString());
                if (verdict.action != StaleVerdict::Action::Fresh) {
                    showStale(verdict.reason);
                    // The destructive half (a clear, or scheduling the
                    // automatic update) runs on the next event-loop turn,
                    // after menu.exec()'s nested loop has unwound - exactly
                    // like the tree handler's deferral, and for the same
                    // reason: applying a verdict here can tear down scene
                    // items mid-delivery.
                    QMetaObject::invokeMethod(
                        this, [this]() { refreshStaleState(); },
                        Qt::QueuedConnection);
                    Logger()->warn(
                        "Fiber map: dependencies changed while the menu was open; "
                        "not navigating to control point {} in {}",
                        bestIndex,
                        fileName);
                    return;
                }
                // The defense the generation cannot give: a fiber no longer
                // in the store under its id and name under an unchanged generation
                // means a bump was missed somewhere, and this map cannot be
                // trusted until it is rebuilt — the one staleness that latches.
                if (!_controller->storedFiberHasFileName(fiberId, fileName)) {
                    markStale(tr("Fibers changed — press Update"));
                    Logger()->warn("Fiber map: {} is no longer in the store; not navigating",
                                   fileName);
                    return;
                }
                emit openFiberAtControlPointRequested(fiberId, bestIndex);
            });
        // Approval: the whole fiber in the approval window, on the selected solve.
        {
            QAction* approvalAction = menu.addAction(tr("Open in fiber approval"));
            std::string uuid;
            for (const auto& [known, id] : _fiberIdByUuid)
                if (id == fiberId) { uuid = known; break; }
            approvalAction->setEnabled(!uuid.empty() && _solveController && _solveController->selected());
            if (!approvalAction->isEnabled())
                approvalAction->setToolTip(tr("Select a scaffold solve first: a fiber is approved on a solve's normals."));
            connect(approvalAction, &QAction::triggered, this, [this, uuid]() {
                openScaffoldPiece(uuid, -1, -1, std::numeric_limits<double>::quiet_NaN(),
                                  std::numeric_limits<double>::quiet_NaN());
            });
        }
        menu.addSeparator();
    }
    if (_selectedFibers.size() == 2) {
        // "Link <subject> and <other>": the automatic link at the fibers'
        // closest pass near where they meet on the map, deferred out of the
        // menu's nested loop like the delete (it finalizes sessions, runs
        // solves and bumps the generation).
        const uint64_t otherId = _selectedFibers[0] == fiberId ? _selectedFibers[1]
                                                               : _selectedFibers[0];
        const QString otherName = _controller->fiberDisplayName(otherId);
        QAction* linkAction = menu.addAction(tr("Link %1 and %2").arg(displayName, otherName));
        linkAction->setEnabled(!_deleteInFlight && !_autoLinkInFlight);
        const QPointF clickScene = scenePos;
        connect(linkAction, &QAction::triggered, this,
                [this, fiberId, otherId, clickScene, menuDependencies]() {
                    QMetaObject::invokeMethod(
                        this,
                        [this, fiberId, otherId, clickScene, menuDependencies]() {
                            startAutoLink(fiberId, otherId, clickScene, menuDependencies);
                        },
                        Qt::QueuedConnection);
                });
        menu.addSeparator();
    }
    QAction* deleteAction = menu.addAction(tr("Delete %1…").arg(displayName));
    deleteAction->setEnabled(!_deleteInFlight && !_autoLinkInFlight);
    connect(deleteAction, &QAction::triggered, this,
            [this, fiberId, fileName, displayName, menuDependencies]() {
                // Deferred past menu.exec()'s nested loop: the confirmation
                // is modal, and the delete itself ends in a scene rebuild
                // that must not tear items down while the press that opened
                // the menu is still unwinding.
                QMetaObject::invokeMethod(
                    this,
                    [this, fiberId, fileName, displayName, menuDependencies]() {
                        confirmAndDeleteFiber(fiberId, fileName, displayName, menuDependencies);
                    },
                    Qt::QueuedConnection);
            });
    menu.exec(globalPos);
}

bool FiberMapWorkspace::sameDrawnFiber(const vc3d::fiber_map::PlacedFiber& a,
                                       const vc3d::fiber_map::PlacedFiber& b)
{
    if (a.id != b.id || a.fileName != b.fileName || a.runs.size() != b.runs.size() ||
        a.controlPoints != b.controlPoints) {
        return false;
    }
    for (std::size_t i = 0; i < a.runs.size(); ++i) {
        const vc3d::fiber_map::Run& ra = a.runs[i];
        const vc3d::fiber_map::Run& rb = b.runs[i];
        if (ra.traced != rb.traced || ra.gap != rb.gap || ra.damaged != rb.damaged ||
            ra.firstControl != rb.firstControl || ra.lastControl != rb.lastControl ||
            ra.points != rb.points || ra.arclengths != rb.arclengths) {
            return false;
        }
    }
    return true;
}

void FiberMapWorkspace::resumeAutoLinkAfterPublish()
{
    if (!_autoLinkResume || !_layoutBuilt || !_controller || _autoLinkInFlight ||
        _deleteInFlight) {
        return;
    }
    // Only a layout that is fresh against the dependencies of this moment
    // can be linked on: a publication that landed inside phase B followed by
    // another change (the umbilicus file, a setting) leaves _entries stale
    // while the next automatic Update is still to come. The request stays
    // and this runs again from that publication.
    const vc3d::fiber_map::FiberMapDependencies dependencies = layoutDependencies();
    if (vc3d::fiber_map::staleVerdictFor(dependencies, currentDependencies(),
                                         /*layoutBuilt=*/true, QString())
            .action != StaleVerdict::Action::Fresh) {
        return;
    }
    const AutoLinkResume resume = std::move(*_autoLinkResume);
    _autoLinkResume.reset();
    const auto subject = _entries.constFind(resume.subjectId);
    const auto other = _entries.constFind(resume.otherId);
    if (subject == _entries.constEnd() || other == _entries.constEnd() ||
        !sameDrawnFiber(subject->fiber, resume.subject) ||
        !sameDrawnFiber(other->fiber, resume.other)) {
        // The saved work moved one of the fibers on the map: the click no
        // longer names a meeting on it.
        setOperationStatus(tr("Saved the open line annotation; the rebuilt map draws the "
                              "fibers differently — choose Link again"));
        Logger()->warn("Fiber map auto-link: the rebuilt map draws the fibers differently; "
                       "not resumed");
        return;
    }
    // Deferred exactly like the menu's trigger, against the dependencies the
    // published layout was built from (phase A's capture): the resumed
    // start re-verifies them against the current ones first.
    const QPointer<FiberMapWorkspace> self(this);
    const uint64_t token = _autoLinkResumeToken;
    _autoLinkResumeQueued = true;
    QMetaObject::invokeMethod(
        this,
        [self, resume, dependencies, token]() {
            if (!self) {
                return;
            }
            self->_autoLinkResumeQueued = false;
            if (self->_autoLinkResumeToken != token) {
                // Cancelled between the publication and this callback (the
                // cancellation cleared the promise).
                return;
            }
            Logger()->info("Fiber map auto-link: resumed after the map update");
            self->startAutoLink(resume.subjectId, resume.otherId, resume.scenePos, dependencies);
        },
        Qt::QueuedConnection);
}

void FiberMapWorkspace::cancelAutoLinkResume()
{
    const bool promised = _autoLinkResume.has_value() || _autoLinkResumeQueued;
    _autoLinkResume.reset();
    _autoLinkResumeQueued = false;
    ++_autoLinkResumeToken;
    if (promised) {
        // The line promised the link would continue by itself; it will not.
        clearOperationStatus();
    }
}

void FiberMapWorkspace::startAutoLink(uint64_t subjectId, uint64_t otherId, QPointF scenePos,
                                      const vc3d::fiber_map::FiberMapDependencies& menuDependencies)
{
    // Three phases on one queued callback, every one guarded:
    //  B. the controller finalizes, saves and closes every live session of
    //     the two fibers (only those) and drains the saves; if that moved
    //     the fiber generation the map is stale and the automatic Update is
    //     armed - the request is kept (_autoLinkResume) and run again from
    //     publishRebuild when the rebuilt map draws both fibers as the click
    //     saw them, else the user chooses Link again (the pair stays
    //     selected);
    //  C. the meeting of the two DRAWN fibers nearest the click, inverted
    //     exactly to a position on each fiber's stored line points;
    //  D. the controller's auto-link (closest 3D pass, control points,
    //     span re-optimizations, the pending automatic link).
    // The workspace and the controller may both go away inside the yields:
    // nothing of either is touched afterwards without the QPointer checks.
    if (!_controller || _autoLinkInFlight || _deleteInFlight) {
        return;
    }
    // A new attempt supersedes the last one's message and any waiting resume.
    cancelAutoLinkResume();
    clearOperationStatus();
    // The request's token: a click or a row chosen inside phase B's drains
    // bumps it, and that is this request cancelled - nothing is stored or
    // continued after preparation then.
    const uint64_t requestToken = _autoLinkResumeToken;
    const QPointer<FiberMapWorkspace> self(this);
    const QPointer<LineAnnotationController> controller(_controller);
    const auto fresh = [self, menuDependencies]() {
        if (!self) {
            return false;
        }
        return vc3d::fiber_map::staleVerdictFor(menuDependencies, self->currentDependencies(),
                                                /*layoutBuilt=*/true, QString())
                   .action == StaleVerdict::Action::Fresh;
    };
    const auto bail = [self](const QString& reason) {
        if (!self) {
            return;
        }
        // Kept in front of whatever the line's floor becomes (the stale
        // banner, the rebuilt map's summary) until the next user action.
        self->setOperationStatus(reason);
        Logger()->warn("Fiber map auto-link: {}", reason.toStdString());
    };
    // Phase A's capture is re-verified now, exactly as the deferred delete does.
    if (!fresh()) {
        refreshStaleState();
        Logger()->warn("Fiber map: dependencies changed before the auto-link started");
        return;
    }
    std::string subjectFile;
    std::string otherFile;
    if (const auto entry = _entries.constFind(subjectId); entry != _entries.constEnd()) {
        subjectFile = entry->fiber.fileName;
    }
    if (const auto entry = _entries.constFind(otherId); entry != _entries.constEnd()) {
        otherFile = entry->fiber.fileName;
    }
    if (subjectFile.empty() || otherFile.empty() ||
        !_controller->storedFiberHasFileName(subjectId, subjectFile) ||
        !_controller->storedFiberHasFileName(otherId, otherFile)) {
        markStale(tr("Fibers changed — press Update"));
        return;
    }
    // The geometry the click was made on, by value, before phase B's yields
    // (a publication can land inside them): what a resume compares against.
    const vc3d::fiber_map::PlacedFiber subjectAtClick = _entries.constFind(subjectId)->fiber;
    const vc3d::fiber_map::PlacedFiber otherAtClick = _entries.constFind(otherId)->fiber;
    _autoLinkInFlight = true;
    QGuiApplication::setOverrideCursor(Qt::WaitCursor);
    // Whatever path leaves this function, the flag and the cursor are
    // restored (a controller exception included - it is reported, not
    // propagated into the event loop).
    const auto cleanup = qScopeGuard([self]() {
        if (self) {
            self->_autoLinkInFlight = false;
        }
        QGuiApplication::restoreOverrideCursor();
    });

    // Phase B.
    LineAnnotationController::FiberMapAutoLinkOutcome prepared;
    try {
        prepared = controller->prepareFiberMapAutoLink(subjectId, otherId);
    } catch (const std::exception& ex) {
        prepared.ok = false;
        prepared.message = tr("Could not prepare the link: %1").arg(QString::fromUtf8(ex.what()));
    }
    if (!self || !controller) {
        if (self) {
            bail(tr("The annotation controller went away."));
        }
        return;
    }
    if (!prepared.ok) {
        bail(prepared.message);
        return;
    }
    if (_autoLinkResumeToken != requestToken) {
        bail(tr("The link was cancelled by the click on the map"));
        refreshStaleState();
        return;
    }
    if (!fresh()) {
        // A session of one of the fibers was saved: the map must be rebuilt
        // before a meeting can be located on it. The automatic Update is
        // already armed by the generation bump and the selection restore
        // keeps the pair; the request itself waits for the publication
        // (resumeAutoLinkAfterPublish), which runs it again when both
        // fibers still draw as they did under the click. A publication
        // that already landed inside phase B's yields is taken up now.
        _autoLinkResume = AutoLinkResume{subjectId, otherId, scenePos, subjectAtClick, otherAtClick};
        bail(tr("Saved the open line annotation; the map is updating and the link continues by itself"));
        refreshStaleState();
        if (!self) {
            return;
        }
        if (_layoutBuilt &&
            vc3d::fiber_map::staleVerdictFor(layoutDependencies(), currentDependencies(),
                                             /*layoutBuilt=*/true, QString())
                    .action == StaleVerdict::Action::Fresh) {
            // Queued: this operation is still in flight here (the scope guard
            // releases _autoLinkInFlight on return), and the helper refuses
            // while it is.
            QMetaObject::invokeMethod(
                this, [self]() {
                    if (self) {
                        self->resumeAutoLinkAfterPublish();
                    }
                },
                Qt::QueuedConnection);
        }
        return;
    }

    // Phase C: the locator on the current map geometry.
    const auto subjectEntry = _entries.constFind(subjectId);
    const auto otherEntry = _entries.constFind(otherId);
    if (subjectEntry == _entries.constEnd() || otherEntry == _entries.constEnd()) {
        bail(tr("Fibers changed — press Update"));
        return;
    }
    const double maxApproachVx = 0.1 * sceneVxPerCm();  // 1 mm on the map
    const auto meeting = vc3d::fiber_map::autolink::findMapMeeting(
        subjectEntry->fiber, otherEntry->fiber, scenePos, maxApproachVx);
    if (!meeting) {
        bail(tr("%1 and %2 neither cross nor come within 1 mm of each other on the map")
                 .arg(_controller->fiberDisplayName(subjectId),
                      _controller->fiberDisplayName(otherId)));
        return;
    }
    const auto sourcePosition = [this, controller](uint64_t fiberId,
                                                   const vc3d::fiber_map::PlacedFiber& placed,
                                                   double arclength) -> std::optional<double> {
        const auto linePoints = controller->fiberMapLinePoints(fiberId);
        if (!linePoints || linePoints->empty()) {
            return std::nullopt;
        }
        const std::vector<double> raw = vc3d::fiber_map::unrolledLineArclengths(
            *linePoints, _layoutUmbilicusCenters, placed, _layout.rRefVx);
        return vc3d::fiber_map::autolink::sourcePositionAtArclength(raw, arclength);
    };
    const auto positionA = sourcePosition(subjectId, subjectEntry->fiber,
                                          meeting->a.arclength);
    const auto positionB = sourcePosition(otherId, otherEntry->fiber,
                                          meeting->b.arclength);
    if (!positionA || !positionB) {
        bail(tr("Fibers changed — press Update"));
        return;
    }

    // Phase D.
    LineAnnotationController::FiberMapAutoLinkEndpoint endpointA;
    endpointA.fiberId = subjectId;
    endpointA.linePosition = *positionA;
    LineAnnotationController::FiberMapAutoLinkEndpoint endpointB;
    endpointB.fiberId = otherId;
    endpointB.linePosition = *positionB;
    const uint64_t mapGeneration = _layoutGeneration;
    const auto mapStillFresh = [self, menuDependencies, mapGeneration]() {
        if (!self) {
            return false;
        }
        vc3d::fiber_map::FiberMapDependencies current = self->currentDependencies();
        // The fiber generation is the controller's own guard (only this
        // operation's saves may advance it); everything else must hold.
        current.fiberGeneration = menuDependencies.fiberGeneration;
        return vc3d::fiber_map::staleVerdictFor(menuDependencies, current, true, QString())
                   .action == StaleVerdict::Action::Fresh;
    };
    LineAnnotationController::FiberMapAutoLinkOutcome outcome;
    try {
        outcome = controller->autoLinkFibers(endpointA, endpointB, mapGeneration, mapStillFresh,
                                             LineAnnotationController::FiberMapAutoLinkParams{});
    } catch (const std::exception& ex) {
        outcome.ok = false;
        outcome.message = tr("Linking failed: %1").arg(QString::fromUtf8(ex.what()));
    }
    if (!self) {
        return;
    }
    // The outcome (a refusal, a retained-control explanation after a partial
    // failure, the success summary) outlives the stale gate below and the
    // automatic Update it arms: composeStatus() keeps it in front of both.
    setOperationStatus(outcome.message);
    if (outcome.ok) {
        Logger()->info("Fiber map auto-link: {}", outcome.message.toStdString());
    } else {
        Logger()->warn("Fiber map auto-link refused: {}", outcome.message.toStdString());
    }
    // The link (and any placement) bumped the fiber generation: the stale
    // gate arms the automatic Update, which redraws the map with the link.
    refreshStaleState();
}

void FiberMapWorkspace::handleTreeContextMenu(QTreeWidget* tree, const QPoint& pos)
{
    if (!tree || !_controller) {
        return;
    }
    QTreeWidgetItem* item = tree->itemAt(pos);
    if (!item) {
        return;
    }
    // Network headers carry no fiber.
    const uint64_t fiberId = item->data(0, Qt::UserRole).toULongLong();
    if (fiberId == 0) {
        return;
    }
    if (refreshStaleState()) {
        return;
    }
    // The row is selected first, so the fiber the menu names is the fiber
    // highlighted on the map - the same rule as the map's own menu.
    if (tree->currentItem() != item) {
        tree->setCurrentItem(item);
    }
    std::string fileName;
    if (const auto entry = _entries.constFind(fiberId); entry != _entries.constEnd()) {
        fileName = entry->fiber.fileName;
    } else {
        for (const vc3d::fiber_map::UnplacedFiber& unplaced : _layout.unplaced) {
            if (unplaced.id == fiberId) {
                fileName = unplaced.fileName;
                break;
            }
        }
    }
    if (fileName.empty()) {
        return;
    }
    const QString displayName = _controller->fiberDisplayName(fiberId);
    const vc3d::fiber_map::FiberMapDependencies menuDependencies =
        currentDependencies();
    QMenu menu;
    QAction* deleteAction = menu.addAction(tr("Delete %1…").arg(displayName));
    deleteAction->setEnabled(!_deleteInFlight);
    connect(deleteAction, &QAction::triggered, this,
            [this, fiberId, fileName, displayName, menuDependencies]() {
                QMetaObject::invokeMethod(
                    this,
                    [this, fiberId, fileName, displayName, menuDependencies]() {
                        confirmAndDeleteFiber(fiberId, fileName, displayName, menuDependencies);
                    },
                    Qt::QueuedConnection);
            });
    menu.exec(tree->viewport()->mapToGlobal(pos));
}

void FiberMapWorkspace::confirmAndDeleteFiber(
    uint64_t fiberId,
    const std::string& fileName,
    const QString& displayName,
    const vc3d::fiber_map::FiberMapDependencies& menuDependencies)
{
    if (!_controller) {
        return;
    }
    // Anything moved since the menu was built? Then this map is not the thing
    // to be deleting from; it refreshes instead (this runs outside any nested
    // loop, so the destructive half may run inline).
    const auto dependenciesMoved = [this, &menuDependencies, &fileName](const char* when) {
        const StaleVerdict verdict = vc3d::fiber_map::staleVerdictFor(
            menuDependencies, currentDependencies(), /*layoutBuilt=*/true, QString());
        if (verdict.action == StaleVerdict::Action::Fresh) {
            return false;
        }
        refreshStaleState();
        Logger()->warn("Fiber map: dependencies changed while the {} was open; "
                       "not deleting {}",
                       when, fileName);
        return true;
    };
    if (dependenciesMoved("menu")) {
        return;
    }
    // One delete at a time. The controller's deleteFibers drains queued
    // saves in a nested loop that processes input, so without this a second
    // confirmation of the same fiber could start a second delete that, once
    // the first had removed the file, fell back to an unrelated one.
    if (_deleteInFlight || _autoLinkInFlight) {
        Logger()->warn("Fiber map: a delete is already pending; ignoring {}", fileName);
        return;
    }
    _deleteInFlight = true;
    cancelAutoLinkResume();
    clearOperationStatus();
    // The confirmation is modeless (open(), not exec()): a nested loop with a
    // parented dialog would be undefined if the workspace were torn down
    // meanwhile, whereas this dialog simply dies with its parent and the
    // handler, being connected in the workspace's context, is dropped.
    auto* dialog = new QMessageBox(
        QMessageBox::Question,
        tr("Delete fiber"),
        tr("Delete fiber %1?\n\nThis removes its file from the package and cannot be undone.")
            .arg(displayName),
        QMessageBox::Yes | QMessageBox::Cancel,
        this);
    dialog->setDefaultButton(QMessageBox::Cancel);
    dialog->setAttribute(Qt::WA_DeleteOnClose);
    connect(dialog, &QMessageBox::buttonClicked, this,
            [this, dialog, fiberId, fileName, menuDependencies](QAbstractButton* button) {
                // Only the answer is read here. The delete itself is queued
                // out of the dialog's own signal delivery: it drains queued
                // saves in a nested loop, and a workspace torn down during
                // that would take the parented dialog with it while Qt is
                // still finishing this very emission on it.
                if (dialog->standardButton(button) != QMessageBox::Yes) {
                    return;
                }
                QMetaObject::invokeMethod(
                    this,
                    [this, fiberId, fileName, menuDependencies]() {
                        deleteConfirmedFiber(fiberId, fileName, menuDependencies);
                    },
                    Qt::QueuedConnection);
            });
    // Any way of closing the dialog other than Yes (Cancel, Escape, the
    // window close) releases the guard; Yes hands it to deleteConfirmedFiber.
    // finished() carries the standard button for a button click, and
    // QDialog::Rejected for a close, neither of which is Yes.
    connect(dialog, &QMessageBox::finished, this, [this](int result) {
        if (result != QMessageBox::Yes) {
            _deleteInFlight = false;
        }
    });
    dialog->open();
}

void FiberMapWorkspace::deleteConfirmedFiber(
    uint64_t fiberId,
    const std::string& fileName,
    const vc3d::fiber_map::FiberMapDependencies& menuDependencies)
{
    // The guard taken at confirmation is released on every way out of here,
    // including after a deleteFibers that outlived the workspace (then there
    // is nothing left to release).
    const QPointer<FiberMapWorkspace> self(this);
    const auto releaseGuard = qScopeGuard([self]() {
        if (self) {
            self->_deleteInFlight = false;
        }
    });
    if (!_controller) {
        return;
    }
    // Anything could have happened while the dialog stood open (a reload, a
    // package switch): the dependency set is checked again, and then the
    // fiber must still be in the store under the id AND the name the menu named
    // (runtime ids are stable and unique across sources; a bare name is
    // not, so the id is what is deleted). A fiber gone under unchanged
    // dependencies means the map is not to be trusted until rebuilt - the
    // one staleness that latches.
    const StaleVerdict verdict = vc3d::fiber_map::staleVerdictFor(
        menuDependencies, currentDependencies(), /*layoutBuilt=*/true, QString());
    if (verdict.action != StaleVerdict::Action::Fresh) {
        refreshStaleState();
        Logger()->warn("Fiber map: dependencies changed while the confirmation was open; "
                       "not deleting {}",
                       fileName);
        return;
    }
    if (!_controller->storedFiberHasFileName(fiberId, fileName)) {
        markStale(tr("Fibers changed — press Update"));
        Logger()->warn("Fiber map: {} is no longer in the store; not deleting", fileName);
        return;
    }
    Logger()->info("Fiber map: deleting fiber {}", fileName);
    // deleteFibers drains queued saves in a nested loop, during which this
    // workspace could be destroyed; `self` keeps the epilogue off a dead
    // object.
    _controller->deleteFibers({fiberId});
    if (!self) {
        return;
    }
    // The fiber generation moved; rather than wait for the visible-only
    // poll's next tick, notice it now so the automatic update starts at once.
    refreshStaleState();
}
