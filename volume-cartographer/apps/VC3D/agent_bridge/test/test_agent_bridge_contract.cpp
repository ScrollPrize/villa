// Unit tests for the Agent Bridge wire contract and float conversion helpers.

#include <cstdio>
#include <limits>
#include <string>
#include <utility>

#include <QJsonArray>
#include <QJsonObject>
#include <QJsonValue>
#include <QString>

#include <opencv2/core.hpp>

#include "agent_bridge/AgentBridgeCommandError.hpp"
#include "agent_bridge/AgentBridgeEditSettings.hpp"
#include "agent_bridge/AgentBridgeInput.hpp"
#include "agent_bridge/AgentBridgeInternal.hpp"
#include "agent_bridge/AgentBridgeMethod.hpp"
#include "agent_bridge/AgentBridgeObservation.hpp"
#include "agent_bridge/AgentBridgeUi.hpp"

namespace {

int g_failures = 0;
int g_checks = 0;

void reportFail(const char* file, int line, const std::string& what)
{
    std::fprintf(stderr, "FAIL %s:%d: %s\n", file, line, what.c_str());
    ++g_failures;
}

#define CHECK(cond)                                                            \
    do {                                                                       \
        ++g_checks;                                                            \
        if (!(cond))                                                           \
            reportFail(__FILE__, __LINE__, std::string("expected: ") + #cond); \
    } while (0)

// Runs `fn`, asserts it threw AgentBridgeError{-32602} with data["param"] equal
// to `expectedParam`.
template <typename Fn>
void expectParamError(const char* label, const char* expectedParam, Fn&& fn)
{
    ++g_checks;
    try {
        fn();
        reportFail(__FILE__, __LINE__,
                   std::string(label) + ": expected AgentBridgeError, none thrown");
    } catch (const AgentBridgeError& e) {
        if (e.code != -32602)
            reportFail(__FILE__, __LINE__,
                       std::string(label) + ": code=" + std::to_string(e.code) +
                           " (expected -32602)");
        const QString param = e.data.value(QStringLiteral("param")).toString();
        if (param != QLatin1String(expectedParam))
            reportFail(__FILE__, __LINE__,
                       std::string(label) + ": data.param=\"" +
                           param.toStdString() + "\" (expected \"" +
                           expectedParam + "\")");
    } catch (...) {
        reportFail(__FILE__, __LINE__,
                   std::string(label) + ": threw a non-AgentBridgeError exception");
    }
}

template <typename Fn>
void expectNoThrow(const char* label, Fn&& fn)
{
    ++g_checks;
    try {
        fn();
    } catch (const AgentBridgeError& e) {
        reportFail(__FILE__, __LINE__,
                   std::string(label) + ": unexpected AgentBridgeError code=" +
                       std::to_string(e.code) + " msg=" + e.message.toStdString());
    } catch (...) {
        reportFail(__FILE__, __LINE__,
                   std::string(label) + ": unexpected non-AgentBridgeError exception");
    }
}

}  // namespace

int main()
{
    const double kInf = std::numeric_limits<double>::infinity();
    const double kNaN = std::numeric_limits<double>::quiet_NaN();

    // --- jsonRequireNumber: reject non-numbers, accept numbers ---
    expectParamError("number<-string", "amount",
        [&] { jsonRequireNumber(QJsonValue(QStringLiteral("abc")), "amount"); });
    expectParamError("number<-bool", "amount",
        [&] { jsonRequireNumber(QJsonValue(true), "amount"); });
    expectParamError("number<-null", "amount",
        [&] { jsonRequireNumber(QJsonValue(QJsonValue::Null), "amount"); });
    expectNoThrow("number<-double", [&] {
        CHECK(jsonRequireNumber(QJsonValue(2.5), "amount") == 2.5);
    });
    expectNoThrow("number<-integer", [&] {
        CHECK(jsonRequireNumber(QJsonValue(7), "amount") == 7.0);
    });

    // --- jsonRequireFinite: reject NaN/Inf ---
    expectParamError("finite<-inf", "gain",
        [&] { jsonRequireFinite(QJsonValue(kInf), "gain"); });
    expectParamError("finite<-nan", "gain",
        [&] { jsonRequireFinite(QJsonValue(kNaN), "gain"); });
    expectNoThrow("finite<-double", [&] {
        CHECK(jsonRequireFinite(QJsonValue(-3.25), "gain") == -3.25);
    });

    // --- jsonRequireFiniteFloat: reject a finite double beyond float range ---
    // (1e300 is finite as double but overflows to +inf when narrowed to float).
    expectParamError("finiteFloat<-overflow", "coord",
        [&] { jsonRequireFiniteFloat(QJsonValue(1.0e300), "coord"); });
    expectParamError("finiteFloat<-neg-overflow", "coord",
        [&] { jsonRequireFiniteFloat(QJsonValue(-1.0e300), "coord"); });
    expectParamError("finiteFloat<-inf", "coord",
        [&] { jsonRequireFiniteFloat(QJsonValue(kInf), "coord"); });
    expectNoThrow("finiteFloat<-inrange", [&] {
        CHECK(jsonRequireFiniteFloat(QJsonValue(123.5), "coord") == 123.5);
    });

    // Imported point and collection identifiers may legitimately be zero.
    AgentBridgeMethod zeroIdMethod{
        .name = QStringLiteral("test.zero_ids"),
        .params = {
            AgentBridgeParams::requiredSafeId(QStringLiteral("pointId")),
            AgentBridgeParams::optionalSafeId(QStringLiteral("collectionId")),
        },
    };
    expectNoThrow("safe-id-zero", [&] {
        zeroIdMethod.validate(QJsonObject{{"pointId", 0}, {"collectionId", 0}});
    });

    // --- jsonToVec3 {x, y, z} ---
    expectParamError("vec3<-not-object", "point",
        [&] { jsonToVec3(QJsonValue(42), "point"); });
    expectParamError("vec3<-missing-z", "point", [&] {
        QJsonObject o;
        o["x"] = 1.0;
        o["y"] = 2.0;
        jsonToVec3(QJsonValue(o), "point");
    });
    expectParamError("vec3<-bool-coord", "z", [&] {
        QJsonObject o;
        o["x"] = 1.0;
        o["y"] = 2.0;
        o["z"] = true;
        jsonToVec3(QJsonValue(o), "point");
    });
    expectParamError("vec3<-float-overflow-z", "z", [&] {
        QJsonObject o;
        o["x"] = 1.0;
        o["y"] = 2.0;
        o["z"] = 1.0e300;  // finite double, +inf as float
        jsonToVec3(QJsonValue(o), "point");
    });
    expectNoThrow("vec3<-valid", [&] {
        QJsonObject o;
        o["x"] = 1.0;
        o["y"] = 2.0;
        o["z"] = 3.0;
        const cv::Vec3f v = jsonToVec3(QJsonValue(o), "point");
        CHECK(v[0] == 1.0f);
        CHECK(v[1] == 2.0f);
        CHECK(v[2] == 3.0f);
    });

    AgentBridgeParam factor{
        .name = QStringLiteral("factor"),
        .type = AgentBridgeParamType::Number,
        .required = true,
        .finite = true,
        .minimum = 0.0,
        .exclusiveMinimum = true,
    };
    AgentBridgeParam mode{
        .name = QStringLiteral("mode"),
        .type = AgentBridgeParamType::String,
        .values = {QStringLiteral("max"), QStringLiteral("mean")},
    };
    AgentBridgeMethod method{
        .name = QStringLiteral("test.method"),
        .params = {factor, mode},
        .errors = {-32602, -32000},
        .mcp = {
            .tool = QStringLiteral("test_tool"),
            .paramRenames = {{
                QStringLiteral("factor"),
                QStringLiteral("scale"),
            }},
            .extraParams = {QStringLiteral("wait")},
        },
    };
    expectNoThrow("method<-valid", [&] {
        method.validate(QJsonObject{{"factor", 2.5}, {"mode", "max"}});
    });
    expectParamError("method<-missing", "factor", [&] {
        method.validate(QJsonObject{});
    });
    expectParamError("method<-wrong-type", "factor", [&] {
        method.validate(QJsonObject{{"factor", "2.5"}});
    });
    expectParamError("method<-exclusive-minimum", "factor", [&] {
        method.validate(QJsonObject{{"factor", 0.0}});
    });
    expectParamError("method<-enum", "mode", [&] {
        method.validate(QJsonObject{{"factor", 1.0}, {"mode", "minimum"}});
    });
    expectParamError("method<-array-params", "params", [&] {
        method.validate(QJsonArray{});
    });
    AgentBridgeParam nestedArray = AgentBridgeParams::optionalArray(
        QStringLiteral("points"),
        AgentBridgeParams::optionalArray(
            QString(),
            AgentBridgeParams::optionalNumber(QString())));
    // Built with append: a braced QJsonArray holding one QJsonArray can be
    // taken as a copy of it (clang does), which would not nest.
    const auto nested = [](const QJsonArray& inner) {
        QJsonArray outer;
        outer.append(inner);
        return outer;
    };
    expectNoThrow("nested-array<-valid", [&] {
        nestedArray.validate(nested(QJsonArray{1.0, 2.0}));
    });
    expectParamError("nested-array<-invalid-item", "points", [&] {
        nestedArray.validate(nested(QJsonArray{1.0, "two"}));
    });
    AgentBridgeParam stringOrInteger{
        .name = QStringLiteral("id"),
        .type = AgentBridgeParamType::String,
        .alternateTypes = {AgentBridgeParamType::Integer},
    };
    expectNoThrow("union<-string", [&] {
        stringOrInteger.validate(QStringLiteral("42"));
    });
    expectNoThrow("union<-integer", [&] {
        stringOrInteger.validate(42);
    });
    expectParamError("union<-bool", "id", [&] {
        stringOrInteger.validate(true);
    });
    CHECK(
        stringOrInteger.describe().value("type").toArray() ==
        QJsonArray({"string", "integer"}));
    CHECK(method.definitionError().isEmpty());
    CHECK(nestedArray.definitionError(QStringLiteral("points")).isEmpty());
    const AgentBridgeMethod duplicateParams{
        .name = QStringLiteral("duplicate.params"),
        .params = {factor, factor},
    };
    CHECK(duplicateParams.definitionError().contains("duplicate parameter"));
    const AgentBridgeParam missingItems{
        .name = QStringLiteral("values"),
        .type = AgentBridgeParamType::Array,
    };
    CHECK(missingItems.definitionError().contains("no item schema"));
    {
        const QJsonObject description = method.describe();
        const QJsonObject params = description.value("params").toObject();
        const QJsonObject properties = params.value("properties").toObject();
        CHECK(params.value("required").toArray() == QJsonArray{"factor"});
        CHECK(properties.value("factor").toObject().value("exclusiveMinimum") == 0.0);
        CHECK(properties.value("mode").toObject().value("enum").toArray() ==
              QJsonArray({"max", "mean"}));
        CHECK(description.value("errors").toArray() == QJsonArray({-32602, -32000}));
        const QJsonObject mcp = description.value("mcp").toObject();
        CHECK(mcp.value("tool") == "test_tool");
        CHECK(mcp.value("paramRenames").toObject().value("factor") == "scale");
        CHECK(mcp.value("extraParams").toArray() == QJsonArray{"wait"});
        CHECK(nestedArray.describe().value("items").toObject()
                  .value("items").toObject().value("type") == "number");
    }
    const AgentBridgeMethod unknownMcpRename{
        .name = QStringLiteral("bad.mcp.rename"),
        .params = {factor},
        .mcp = {
            .tool = QStringLiteral("bad_tool"),
            .paramRenames = {{
                QStringLiteral("missing"),
                QStringLiteral("renamed"),
            }},
        },
    };
    CHECK(unknownMcpRename.definitionError().contains("unknown parameter"));
    const AgentBridgeMethod collidingMcpExtra{
        .name = QStringLiteral("bad.mcp.extra"),
        .params = {factor},
        .mcp = {
            .tool = QStringLiteral("bad_tool"),
            .extraParams = {QStringLiteral("factor")},
        },
    };
    CHECK(collidingMcpExtra.definitionError().contains("duplicate MCP parameter"));

    CHECK(volumePointInBounds(cv::Vec3f{0.0f, 1.0f, 2.0f}, {3, 4, 5}));
    CHECK(volumePointInBounds(cv::Vec3f{2.9f, 3.9f, 4.9f}, {3, 4, 5}));
    CHECK(!volumePointInBounds(cv::Vec3f{-0.1f, 1.0f, 2.0f}, {3, 4, 5}));
    CHECK(!volumePointInBounds(cv::Vec3f{3.0f, 1.0f, 2.0f}, {3, 4, 5}));

    const auto mapLaunchError = [](CommandLaunchError::Kind kind) {
        return commandLaunchErrorToBridgeError(
            {kind, QStringLiteral("detail")},
            QStringLiteral("fallback"),
            QStringLiteral("segment-1"),
            QStringLiteral("tool"));
    };
    CHECK(mapLaunchError(CommandLaunchError::Other).code == -32005);
    CHECK(mapLaunchError(CommandLaunchError::InvalidState).code == -32005);
    const auto segmentError = mapLaunchError(CommandLaunchError::SegmentNotFound);
    CHECK(segmentError.code == -32007);
    CHECK(segmentError.data.value("kind").toString() == QLatin1String("segment"));
    CHECK(segmentError.data.value("id").toString() == QLatin1String("segment-1"));
    const auto volumeError = mapLaunchError(CommandLaunchError::VolumeNotFound);
    CHECK(volumeError.code == -32007);
    CHECK(volumeError.data.value("kind").toString() == QLatin1String("volume"));
    const auto inputError = mapLaunchError(CommandLaunchError::InputNotFound);
    CHECK(inputError.code == -32007);
    CHECK(inputError.data.value("kind").toString() == QLatin1String("file"));
    CHECK(mapLaunchError(CommandLaunchError::RemoteVolume).code == -32009);
    CHECK(mapLaunchError(CommandLaunchError::ToolUnavailable).code == -32006);
    const auto busyError = mapLaunchError(CommandLaunchError::Busy);
    CHECK(busyError.code == -32004);
    CHECK(busyError.data.value("source").toString() == QLatin1String("tool"));

    // --- Keyboard input: key spelling, event text, modifier key order ---
    {
        const AgentBridgeKeySpec e = parseAgentBridgeKey(QStringLiteral("e"), Qt::NoModifier);
        CHECK(e.key == Qt::Key_E);
        CHECK(e.modifiers == Qt::NoModifier);
        CHECK(e.text == QLatin1String("e"));
        CHECK(e.name == QLatin1String("E"));

        const AgentBridgeKeySpec shiftE =
            parseAgentBridgeKey(QStringLiteral("E"), Qt::ShiftModifier);
        CHECK(shiftE.text == QLatin1String("E"));

        const AgentBridgeKeySpec undo =
            parseAgentBridgeKey(QStringLiteral("ctrl+z"), Qt::NoModifier);
        CHECK(undo.key == Qt::Key_Z);
        CHECK(undo.modifiers == Qt::ControlModifier);
        CHECK(undo.text.isEmpty());
        CHECK(undo.name == QLatin1String("Z"));

        // Spelled and array modifiers merge.
        const AgentBridgeKeySpec merged =
            parseAgentBridgeKey(QStringLiteral("Ctrl+G"), Qt::ShiftModifier);
        CHECK(merged.modifiers == (Qt::ControlModifier | Qt::ShiftModifier));

        CHECK(parseAgentBridgeKey(QStringLiteral("Esc"), Qt::NoModifier).key == Qt::Key_Escape);
        CHECK(parseAgentBridgeKey(QStringLiteral("Space"), Qt::NoModifier).text ==
              QLatin1String(" "));
        CHECK(parseAgentBridgeKey(QStringLiteral("%"), Qt::NoModifier).text ==
              QLatin1String("%"));
        CHECK(parseAgentBridgeKey(QStringLiteral("F5"), Qt::NoModifier).text.isEmpty());
        CHECK(parseAgentBridgeKey(QStringLiteral("Shift"), Qt::NoModifier).key == Qt::Key_Shift);
        CHECK(parseAgentBridgeKey(QStringLiteral("Ctrl"), Qt::NoModifier).key == Qt::Key_Control);
        CHECK(parseAgentBridgeKey(QStringLiteral("ctrl"), Qt::NoModifier).key == Qt::Key_Control);
    }
    expectParamError("key<-empty", "key",
        [&] { parseAgentBridgeKey(QString(), Qt::NoModifier); });
    expectParamError("key<-sequence", "key",
        [&] { parseAgentBridgeKey(QStringLiteral("A,B"), Qt::NoModifier); });
    expectParamError("key<-unknown", "key",
        [&] { parseAgentBridgeKey(QStringLiteral("NotAKey"), Qt::NoModifier); });
    expectParamError("key<-dangling-modifier", "key",
        [&] { parseAgentBridgeKey(QStringLiteral("Shift+"), Qt::NoModifier); });
    {
        const auto keys = agentBridgeModifierKeys(
            Qt::MetaModifier | Qt::ShiftModifier | Qt::ControlModifier | Qt::KeypadModifier,
            Qt::Key_A);
        CHECK(keys.size() == 3);
        CHECK(keys.size() == 3 && keys[0].first == Qt::Key_Shift);
        CHECK(keys.size() == 3 && keys[1].first == Qt::Key_Control);
        CHECK(keys.size() == 3 && keys[2].first == Qt::Key_Meta);
        // A bare modifier key is not pressed twice.
        CHECK(agentBridgeModifierKeys(Qt::ShiftModifier, Qt::Key_Shift).empty());
        // A held key keeps its modifiers down, and a held modifier key its own.
        CHECK(agentBridgeHeldModifiers(Qt::Key_Z, Qt::ControlModifier) == Qt::ControlModifier);
        CHECK(agentBridgeHeldModifiers(Qt::Key_Shift, Qt::NoModifier) == Qt::ShiftModifier);
        CHECK(agentBridgeHeldModifiers(Qt::Key_Control, Qt::ShiftModifier) ==
              (Qt::ShiftModifier | Qt::ControlModifier));
        CHECK(agentBridgeHeldModifiers(Qt::Key_A, Qt::NoModifier) == Qt::NoModifier);
        const QJsonArray mods{QStringLiteral("shift"), QStringLiteral("keypad")};
        CHECK(jsonToModifiers(mods) == (Qt::ShiftModifier | Qt::KeypadModifier));
        CHECK(modifiersToJson(jsonToModifiers(mods)) == mods);
        CHECK(jsonToModifiers(QJsonValue(QJsonValue::Null)) == Qt::NoModifier);
    }

    // --- state.changed revisions ---
    {
        AgentBridgeStateTracker tracker;
        QHash<QString, QByteArray> fields{
            {QStringLiteral("workspace"), QByteArray("main")},
            {QStringLiteral("volume"), QByteArray("v1")},
        };
        CHECK(!tracker.update(fields));  // priming reports nothing
        CHECK(tracker.revision() == 0);
        CHECK(!tracker.update(fields));
        CHECK(tracker.revision() == 0);
        CHECK(tracker.takePending().isEmpty());

        fields[QStringLiteral("workspace")] = QByteArray("spiral");
        fields[QStringLiteral("volume")] = QByteArray("v2");
        CHECK(tracker.update(fields));
        CHECK(tracker.revision() == 1);  // one bump per refresh

        fields.remove(QStringLiteral("volume"));
        fields[QStringLiteral("jobs")] = QByteArray("job-1:running");
        CHECK(tracker.update(fields));
        CHECK(tracker.revision() == 2);
        // Pending fields accumulate until taken, sorted.
        CHECK(tracker.takePending() ==
              QStringList({QStringLiteral("jobs"), QStringLiteral("volume"),
                           QStringLiteral("workspace")}));
        CHECK(tracker.takePending().isEmpty());
        CHECK(agentBridgeObservedFields().size() == 8);
        CHECK(agentBridgeObservedFields().contains(QStringLiteral("overlay")));
    }

    // Workspace ids: tab order.
    CHECK(agentBridgeWorkspaceIds().size() == 5);
    CHECK(agentBridgeWorkspaceIds().front() == QLatin1String("main"));
    CHECK(agentBridgeWorkspaceIds().contains(QStringLiteral("fiber-map")));
    CHECK(agentBridgeWorkspaceIds().back() == QLatin1String("project"));
    CHECK(canonicalWorkspaceId(QStringLiteral("spiral")) == QLatin1String("spiral"));

    // ui.inspect redaction: credential labels, matched as whole words.
    for (const char* label : {"Password", "API key", "apiKeyEdit", "AWSSecretKey",
                              "aws_secret_access_key", "Access token", "Auth:",
                              "Private key file", "Bearer", "session cookie"}) {
        CHECK(agentBridgeCredentialLabel(QString::fromLatin1(label)));
    }
    for (const char* label : {"", "Steps", "Draws", "Checkpoint", "Python executable",
                              "Endpoint", "SSH host", "Author", "Keyboard", "Monkey"}) {
        CHECK(!agentBridgeCredentialLabel(QString::fromLatin1(label)));
    }
    // ...and credential-shaped content anywhere.
    for (const char* text : {"http://user:pw@gpu-host:8765",
                             "https://b.s3.amazonaws.com/a.zarr?X-Amz-Signature=ab12",
                             "https://host/api?token=abc", "key AKIAABCDEFGHIJKLMNOP",
                             "Authorization: Bearer abcdefgh12345678",
                             "-----BEGIN OPENSSH PRIVATE KEY-----"}) {
        CHECK(agentBridgeCredentialContent(QString::fromLatin1(text)));
    }
    for (const char* text : {"", "http://gpu-host:8765", "/models/checkpoint.pt",
                             "https://dl.ash2txt.org/full-scrolls/PHerc0332.volpkg",
                             "s3://bucket/path?versionId=3", "akiaabcdefghijklmnop"}) {
        CHECK(!agentBridgeCredentialContent(QString::fromLatin1(text)));
    }
    {
        QString kind;
        QString name;
        CHECK(splitAgentBridgeTarget(QStringLiteral("dock:dockWidgetVolumes"), &kind, &name));
        CHECK(kind == QLatin1String("dock") && name == QLatin1String("dockWidgetVolumes"));
        CHECK(splitAgentBridgeTarget(QStringLiteral("workspace:fiber-map"), &kind, &name));
        CHECK(kind == QLatin1String("workspace") && name == QLatin1String("fiber-map"));
        CHECK(!splitAgentBridgeTarget(QStringLiteral("dock:"), &kind, &name));
        CHECK(!splitAgentBridgeTarget(QStringLiteral("window"), &kind, &name));
        CHECK(!splitAgentBridgeTarget(QStringLiteral("v1"), &kind, &name));
    }

    // screenshot.capture regions clip to the target without overflow.
    {
        const QSize target(100, 50);
        CHECK(agentBridgeCaptureArea(10, 5, 20, 10, target) == QRect(10, 5, 20, 10));
        CHECK(agentBridgeCaptureArea(90, 40, 50, 50, target) == QRect(90, 40, 10, 10));
        CHECK(agentBridgeCaptureArea(0, 0, std::numeric_limits<int>::max(),
                                     std::numeric_limits<int>::max(), target) ==
              QRect(0, 0, 100, 50));
        CHECK(agentBridgeCaptureArea(100, 0, 5, 5, target).isEmpty());
        CHECK(agentBridgeCaptureArea(std::numeric_limits<int>::max(), 0, 5, 5, target).isEmpty());
        CHECK(agentBridgeCaptureArea(0, 0, 0, 5, target).isEmpty());
    }

    // segmentation.set_settings zRange: a bound left out keeps the panel's
    // value, a request may not invert the range, and the panel's own bounds
    // are taken back even when its spin boxes hold min above max.
    {
        using Bounds = std::pair<int, int>;
        expectNoThrow("zRange-one-bound-min", [&] {
            CHECK(agentBridgeZRangeUpdate(QJsonObject{{"enabled", false}, {"min", 3}}, 0, 10) ==
                  Bounds(3, 10));
        });
        expectNoThrow("zRange-one-bound-max", [&] {
            CHECK(agentBridgeZRangeUpdate(QJsonObject{{"enabled", false}, {"max", 3}}, 0, 0) ==
                  Bounds(0, 3));
        });
        expectNoThrow("zRange-equal-bounds", [&] {
            CHECK(agentBridgeZRangeUpdate(QJsonObject{{"min", 5}, {"max", 5}}, 0, 0) ==
                  Bounds(5, 5));
        });
        expectNoThrow("zRange-enabled-only", [&] {
            CHECK(agentBridgeZRangeUpdate(QJsonObject{{"enabled", true}}, 4, 9) == Bounds(4, 9));
        });
        // A fresh settings store starts at [0, 0], so min alone cannot rise.
        expectParamError("zRange-one-bound-min-above-kept-max", "zRange", [&] {
            agentBridgeZRangeUpdate(QJsonObject{{"enabled", false}, {"min", 3}}, 0, 0);
        });
        expectParamError("zRange-inverted", "zRange", [&] {
            agentBridgeZRangeUpdate(QJsonObject{{"enabled", true}, {"min", 10}, {"max", 2}}, 0, 0);
        });
        // The panel holds [500, 0] after a user raises min first; get_settings
        // reports that, and passing it back, or only toggling enabled, works.
        expectNoThrow("zRange-panel-inverted-echo", [&] {
            CHECK(agentBridgeZRangeUpdate(
                      QJsonObject{{"enabled", true}, {"min", 500}, {"max", 0}}, 500, 0) ==
                  Bounds(500, 0));
        });
        expectNoThrow("zRange-panel-inverted-enabled-only", [&] {
            CHECK(agentBridgeZRangeUpdate(QJsonObject{{"enabled", false}}, 500, 0) ==
                  Bounds(500, 0));
        });
        expectNoThrow("zRange-panel-inverted-repaired", [&] {
            CHECK(agentBridgeZRangeUpdate(QJsonObject{{"enabled", true}, {"max", 1500}}, 500, 0) ==
                  Bounds(500, 1500));
        });
        expectParamError("zRange-panel-inverted-changed", "zRange", [&] {
            agentBridgeZRangeUpdate(QJsonObject{{"enabled", true}, {"min", 600}}, 500, 0);
        });
    }

    if (g_failures == 0) {
        std::printf("PASS: all %d checks in test_agent_bridge_contract\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "FAILED: %d of %d checks failed\n", g_failures, g_checks);
    return 1;
}
