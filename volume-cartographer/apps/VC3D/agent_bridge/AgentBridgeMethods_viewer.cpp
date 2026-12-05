#include "agent_bridge/AgentBridgeServer.hpp"

#include "Colormaps.hpp"

namespace {

AgentBridgeParam optionalViewer()
{
    AgentBridgeParam param =
        AgentBridgeParams::optionalString(QStringLiteral("viewer"));
    param.nullable = true;
    return param;
}

AgentBridgeParam requiredVec3(const QString& name)
{
    AgentBridgeParam param = AgentBridgeParams::optionalObject(
        name,
        {
            AgentBridgeParams::requiredNumber(QStringLiteral("x")),
            AgentBridgeParams::requiredNumber(QStringLiteral("y")),
            AgentBridgeParams::requiredNumber(QStringLiteral("z")),
        });
    param.required = true;
    return param;
}

AgentBridgeParam optionalVec3(const QString& name)
{
    AgentBridgeParam param = requiredVec3(name);
    param.required = false;
    return param;
}

AgentBridgeParam optionalWindow(const QString& name)
{
    return AgentBridgeParams::optionalObject(
        name,
        {
            AgentBridgeParams::requiredNumber(QStringLiteral("low")),
            AgentBridgeParams::requiredNumber(QStringLiteral("high")),
        });
}

QStringList overlayColormapIds()
{
    QStringList ids{QString()};
    for (const vc::OverlayColormapSpec& spec : vc::specs())
        ids.append(QString::fromStdString(spec.id));
    return ids;
}

}  // namespace

namespace Params = AgentBridgeParams;


void AgentBridgeServer::registerViewerHandlers()
{
    registerMethod(
        {
            .name = QStringLiteral("viewer.center_on_point"),
            .params = {
                optionalViewer(),
                requiredVec3(QStringLiteral("point")),
                Params::optionalBoolean(QStringLiteral("forceRender"), true),
            },
            .errors = {-32602, -32003, -32002, -32001},
            .mcp = {
                .tool = QStringLiteral("vc3d_center_viewer"),
                .snakeCaseParams = true,
                .extraParams = {QStringLiteral("observe")},
            },
        },
        [this](const QJsonValue& p) { return handleViewerCenterOnPoint(p); });

    registerMethod(
        {
            .name = QStringLiteral("viewer.zoom"),
            .params = {
                optionalViewer(),
                Params::requiredPositiveNumber(QStringLiteral("factor")),
            },
            .errors = {-32602, -32002},
            .mcp = {
                .tool = QStringLiteral("vc3d_zoom_viewer"),
                .extraParams = {QStringLiteral("observe")},
            },
        },
        [this](const QJsonValue& p) { return handleViewerZoom(p); });

    registerMethod(
        {
            .name = QStringLiteral("viewer.rotate"),
            .params = {
                // The handler also accepts case/whitespace-normalized spellings,
                // so an exact enum here would reject valid raw RPC inputs.
                Params::requiredString(QStringLiteral("plane")),
                Params::requiredNumber(QStringLiteral("degrees")),
                Params::optionalBoolean(QStringLiteral("relative"), true),
            },
            .errors = {-32602, -32002, -32000},
            .mcp = {
                .tool = QStringLiteral("vc3d_rotate_viewer"),
                .extraParams = {QStringLiteral("observe")},
            },
        },
        [this](const QJsonValue& p) { return handleViewerRotate(p); });

    registerMethod(
        {
            .name = QStringLiteral("viewer.set_axis_aligned_slices"),
            .params = {Params::requiredBoolean(QStringLiteral("enabled"))},
            .errors = {-32602, -32000},
            .mcp = {.tool = QStringLiteral("vc3d_set_axis_aligned_slices")},
        },
        [this](const QJsonValue& p) { return handleViewerSetAxisAlignedSlices(p); });

    registerMethod(
        {
            .name = QStringLiteral("viewer.get_render_settings"),
            .errors = {-32010},
            .mcp = {.tool = QStringLiteral("vc3d_get_render_settings")},
        },
        [this](const QJsonValue& p) { return handleViewerGetRenderSettings(p); });

    registerMethod(
        {
            .name = QStringLiteral("viewer.set_render_settings"),
            .params = {
                Params::optionalNumber(QStringLiteral("intersectionOpacity")),
                Params::optionalNumber(QStringLiteral("intersectionThickness")),
                Params::optionalNumber(QStringLiteral("overlayOpacity")),
                Params::optionalBoolean(QStringLiteral("planeIntersectionLinesVisible")),
                Params::optionalBoolean(QStringLiteral("showSurfaceNormals")),
                Params::optionalBoolean(QStringLiteral("surfaceOverlayEnabled")),
                Params::optionalArray(
                    QStringLiteral("highlightedSurfaceIds"),
                    AgentBridgeParamType::String),
                optionalWindow(QStringLiteral("volumeWindow")),
                Params::optionalNumber(QStringLiteral("normalArrowLengthScale")),
                Params::optionalInteger(QStringLiteral("normalMaxArrows")),
                Params::optionalBoolean(QStringLiteral("segmentationCursorMirroring")),
                Params::optionalNumber(QStringLiteral("zScrollSensitivity")),
                Params::optionalBoolean(QStringLiteral("axisOverlays")),
                Params::optionalBoolean(QStringLiteral("coordinateFrames")),
                Params::optionalBoolean(QStringLiteral("rawPoints")),
                Params::optionalObject(
                    QStringLiteral("focusBounds"),
                    {
                        Params::optionalBoolean(QStringLiteral("enabled")),
                        optionalVec3(QStringLiteral("min")),
                        optionalVec3(QStringLiteral("max")),
                    }),
                Params::optionalObject(
                    QStringLiteral("composite"),
                    {
                        Params::optionalBoolean(QStringLiteral("enabled")),
                        Params::optionalStringEnum(
                            QStringLiteral("method"),
                            {
                                QStringLiteral("max"),
                                QStringLiteral("mean"),
                                QStringLiteral("min"),
                                QStringLiteral("alpha"),
                                QStringLiteral("volumetric"),
                            }),
                        Params::optionalInteger(QStringLiteral("layersFront")),
                        Params::optionalInteger(QStringLiteral("layersBehind")),
                        Params::optionalBoolean(QStringLiteral("reverseDirection")),
                        Params::optionalInteger(QStringLiteral("alphaMin")),
                        Params::optionalInteger(QStringLiteral("alphaMax")),
                        Params::optionalInteger(QStringLiteral("alphaThreshold")),
                        Params::optionalInteger(QStringLiteral("material")),
                        Params::optionalObject(
                            QStringLiteral("planes"),
                            {
                                Params::optionalBoolean(QStringLiteral("xy")),
                                Params::optionalBoolean(QStringLiteral("xz")),
                                Params::optionalBoolean(QStringLiteral("yz")),
                            }),
                        Params::optionalInteger(QStringLiteral("planeLayersFront")),
                        Params::optionalInteger(QStringLiteral("planeLayersBehind")),
                        Params::optionalBoolean(QStringLiteral("planeReverseDirection")),
                    }),
                Params::optionalObject(
                    QStringLiteral("volumetric"),
                    {
                        Params::optionalNumber(QStringLiteral("gamma")),
                        Params::optionalNumber(QStringLiteral("lighting")),
                        Params::optionalNumber(QStringLiteral("wScale")),
                    }),
            },
            .errors = {-32602, -32001, -32010},
            .mcp = {
                .tool = QStringLiteral("vc3d_set_render_settings"),
                .snakeCaseParams = true,
            },
        },
        [this](const QJsonValue& p) { return handleViewerSetRenderSettings(p); });

    registerMethod(
        {
            .name = QStringLiteral("viewer.get_overlay"),
            .errors = {-32010},
            .mcp = {.tool = QStringLiteral("vc3d_get_overlay")},
        },
        [this](const QJsonValue& p) { return handleViewerGetOverlay(p); });

    registerMethod(
        {
            .name = QStringLiteral("viewer.set_overlay"),
            .params = {
                Params::optionalString(QStringLiteral("volumeId")),
                Params::optionalBoolean(QStringLiteral("clear")),
                Params::optionalStringEnum(
                    QStringLiteral("colormap"),
                    overlayColormapIds()),
                Params::optionalNumber(QStringLiteral("opacity")),
                optionalWindow(QStringLiteral("window")),
                Params::optionalBoolean(QStringLiteral("intensityAsAlpha")),
                Params::optionalInteger(QStringLiteral("maxDisplayedResolution")),
                Params::optionalObject(
                    QStringLiteral("composite"),
                    {
                        Params::optionalBoolean(QStringLiteral("enabled")),
                        Params::optionalStringEnum(
                            QStringLiteral("method"),
                            {
                                QStringLiteral("max"),
                                QStringLiteral("mean"),
                                QStringLiteral("min"),
                            }),
                        Params::optionalInteger(QStringLiteral("layersFront")),
                        Params::optionalInteger(QStringLiteral("layersBehind")),
                    }),
                Params::optionalStringEnum(
                    QStringLiteral("interpolation"),
                    {QStringLiteral("nearest"), QStringLiteral("trilinear")}),
            },
            .errors = {-32602, -32010, -32007, -32000},
            .mcp = {
                .tool = QStringLiteral("vc3d_set_overlay"),
                .snakeCaseParams = true,
            },
        },
        [this](const QJsonValue& p) { return handleViewerSetOverlay(p); });

    registerMethod(
        {
            .name = QStringLiteral("viewer.set_hud"),
            .params = {
                optionalViewer(),
                Params::optionalBoolean(QStringLiteral("histogram")),
                Params::optionalBoolean(QStringLiteral("lineProfile")),
                Params::optionalBoolean(QStringLiteral("grid")),
                Params::optionalBoolean(QStringLiteral("loupe")),
                Params::optionalNumber(QStringLiteral("gridStep")),
                Params::optionalObject(
                    QStringLiteral("profileLine"),
                    {
                        Params::requiredNumber(QStringLiteral("x1")),
                        Params::requiredNumber(QStringLiteral("y1")),
                        Params::requiredNumber(QStringLiteral("x2")),
                        Params::requiredNumber(QStringLiteral("y2")),
                    }),
                Params::optionalBoolean(QStringLiteral("clearProfile")),
            },
            .errors = {-32602, -32010, -32002},
            .mcp = {
                .tool = QStringLiteral("vc3d_set_hud"),
                .snakeCaseParams = true,
            },
        },
        [this](const QJsonValue& p) { return handleViewerSetHud(p); });

    registerMethod(
        {
            .name = QStringLiteral("viewer.list_overlay_volumes"),
            .errors = {-32010, -32000},
            .mcp = {.tool = QStringLiteral("vc3d_list_overlay_volumes")},
        },
        [this](const QJsonValue& p) { return handleViewerListOverlayVolumes(p); });

    registerMethod(
        {
            .name = QStringLiteral("viewer.set_intersects"),
            .params = {
                Params::requiredArray(
                    QStringLiteral("surfaceIds"),
                    AgentBridgeParamType::String),
                optionalViewer(),
            },
            .errors = {-32602, -32010, -32009, -32002},
            .mcp = {
                .tool = QStringLiteral("vc3d_set_intersects"),
                .snakeCaseParams = true,
            },
        },
        [this](const QJsonValue& p) { return handleViewerSetIntersects(p); });
}
