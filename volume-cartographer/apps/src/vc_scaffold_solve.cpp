// Scaffold winding solve from the command line.
//
// Reads a store's annotated fibers, their links, approval layers and
// umbilicus, assembles the integer winding arcs, solves them exactly with
// LEMON and writes the residual ranking the approval workflow orders by. The
// same library backs the fiber map's solver dock, so a run here and a run in
// VC3D are the same solve.
//
// With `constraints.enabled` the run also measures the scaffold's own
// crossings: strip normals anchored by the annotation, the whole-fiber normal
// signs those crossings decide, and the perpendicular, parallel and enclosure
// relations they assert. Measuring a winding separation needs a Lasagna
// normal dataset (`winding.manifest`), whose grad_mag winding density is the
// measure; without one the relations keep no separation and witness
// enclosures only.
#include "vc/core/util/RemoteCacheSettings.hpp"
#include "vc/fiber_tracer/FiberStripStore.hpp"
#include "vc/fiber_graph/ScaffoldCache.hpp"
#include <vc_object_store/objects/FieldCrossingStore.hpp>
#include "vc/fiber_graph/ScaffoldConstraints.hpp"
#include <future>
#include <mutex>
#include <vc_object_store/objects/ObjectCollection.hpp>
#include <vc_object_store/objects/FiberGraphSolveExtension.hpp>
#include <vc_object_store/objects/FiberConstraintGraph.hpp>
#include "vc/fiber_graph/ScaffoldFieldComparison.hpp"
#include "vc/fiber_graph/ScaffoldSolveProfile.hpp"
#include "vc/fiber_graph/ScaffoldSolveRuns.hpp"
#include "vc/fiber_graph/ScaffoldWindingSolve.hpp"
#include "vc/fiber_graph/CrossingPlanes.hpp"
#include "vc/fiber_graph/ScaffoldUv.hpp"
#include "vc/lasagna/ChannelSampler.hpp"
#include "vc/lasagna/Dataset.hpp"
#include "vc/lasagna/LasagnaNormalSampler.hpp"

#include <vc_object_store/Uuid.hpp>
#include <vc_object_store/objects/ObjectStore.hpp>
#include <vc_object_store/objects/StoreReader.hpp>

#include "vc/core/util/QuadSurface.hpp"

#include <nlohmann/json.hpp>

#include <chrono>
#include <filesystem>
#include <cmath>
#include <format>
#include <fstream>
#include <iostream>
#include <map>
#include <tuple>
#include <memory>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <string>
#include <vector>

namespace
{

using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using namespace vc::fiber_graph;

Json readJson(const std::string& path)
{
    std::ifstream stream(path);
    if (!stream) throw std::runtime_error("cannot read " + path);
    Json value;
    stream >> value;
    return value;
}

// A distance_override file, {"crossing": [...], "distance": [...], "farther": [...]}: separations in turns by
// crossing identity, and the crossings classed farther (they keep their measured separation, floored at their class).
struct DistanceOverride {
    std::unordered_map<std::string, double> distances;
    std::unordered_set<std::string> farther;
};
DistanceOverride readDistanceOverride(const std::string& path, const std::string& key)
{
    const auto file = readJson(path);
    const auto names = file.at("crossing").get<std::vector<std::string>>();
    const auto values = file.at("distance").get<std::vector<double>>();
    if (names.size() != values.size()) throw std::invalid_argument(key + ": crossing and distance differ in length");
    DistanceOverride stated;
    for (std::size_t i = 0; i < names.size(); ++i) stated.distances.emplace(names[i], values[i]);
    for (const auto& name : file.value("farther", std::vector<std::string>{})) stated.farther.insert(name);
    return stated;
}

// One crossing of a crossings_output: its event index, identity, fibers (UUID and family), arcs, anchor points,
// separation as measured (or overridden), signed order and transport, and whether the crossing filter took it out.
Json crossingRow(std::size_t index, const ScaffoldEvent& event, const ScaffoldEventReadout& readout,
                 const std::string& a, int familyA, const std::string& b, int familyB)
{
    return {{"event", index}, {"crossing", event.crossing}, {"a", a}, {"b", b}, {"family_a", familyA},
            {"family_b", familyB}, {"arc_a", event.arcA}, {"arc_b", event.arcB}, {"point_a", event.pointA},
            {"point_b", event.pointB}, {"distance", std::isfinite(event.distance) ? Json(event.distance) : Json()},
            {"closest_distance", event.closestDistance}, {"parallel", event.parallel}, {"sign", readout.sign},
            {"family_delta", readout.familyDelta}, {"transport", readout.hasTransport ? Json(readout.transport) : Json()},
            {"evidence", readout.evidence}, {"filtered", readout.filtered}};
}

// The scaffold's fibers as crossings_output states them: each resampled line with the arcs it runs along.
Json scaffoldFiberLines(const ScaffoldGraph& graph, const ScaffoldGeometry& geometry)
{
    Json fibers = Json::array();
    const auto& packed = geometry.packed();
    for (std::size_t fiber = 0; fiber < graph.fibers.size(); ++fiber) {
        const auto [first, last] = packed.pointRange(std::int64_t(fiber));
        Json points = Json::array(), arcs = Json::array();
        for (auto point = first; point < last; ++point) {
            points.push_back(packed.point(point));
            arcs.push_back(geometry.arcs()[std::size_t(point)]);
        }
        fibers.push_back({{"id", graph.fibers[fiber].uuid}, {"family", int(graph.fibers[fiber].family)},
                          {"points", std::move(points)}, {"arcs", std::move(arcs)}});
    }
    return fibers;
}

void writeJson(const std::string& path, const Json& value)
{
    std::ofstream stream(path);
    if (!stream) throw std::runtime_error("cannot write " + path);
    stream << value.dump(1) << '\n';
}

double seconds(const Clock::time_point since)
{
    return std::chrono::duration<double>(Clock::now() - since).count();
}

ScaffoldLoadOptions loadOptionsFrom(const Json& cfg)
{
    ScaffoldLoadOptions options;
    options.volume = cfg.value("volume", std::string{});
    options.scale = cfg.value("scale", 1.0);
    if (cfg.contains("handedness")) options.handedness = cfg.at("handedness").get<int>();
    const auto source = cfg.value("family_source", std::string{"any"});
    if (source == "any") options.familySource = ScaffoldFamilySource::Any;
    else if (source == "manual") options.familySource = ScaffoldFamilySource::Manual;
    else if (source == "automatic") options.familySource = ScaffoldFamilySource::Automatic;
    else throw std::invalid_argument("family_source must be any, manual or automatic");
    options.includeUntagged = cfg.value("include_untagged", false);
    // approvals: false solves as if nothing had been approved, marked broken or reviewed.
    options.readApprovals = cfg.value("approvals", true);
    // A restricted run: only these fibers are loaded (the GUI's scope
    // selector states the map's selected network here).
    for (const auto& uuid : cfg.value("fibers", Json::array()))
        options.fiberSubset.push_back(uuid.get<std::string>());
    return options;
}

// The default scaffold solve every option below starts from; the solver dock
// runs the same one (vc/fiber_graph/ScaffoldSolveProfile.hpp).
const vc::fiber_graph::ScaffoldSolveProfile kProfile = vc::fiber_graph::scaffoldSolveProfile();

bool measureFrom(const Json& cfg)
{
    return cfg.value("constraints", Json::object()).value("enabled", kProfile.measureCrossings);
}

std::string normalSourceFrom(const Json& cfg)
{
    return cfg.value("normals", Json::object()).value("source", kProfile.normalSource);
}

// The volume's sign store a `neighbours` run reads its signed strip normals
// from: `neighbours.sign_store` (`sign_run` selects one of several), or the
// store beside the scaffold store under the name the dock looks for.
// Only the fibers within `radius` of the scaffold's lines are read.
vc::fiber_tracer::SignedStripField signedStripsFrom(const Json& section, const std::string& fallbackStore,
                                                    const ScaffoldGraph& graph, double radius, std::size_t workers)
{
    const auto store = section.contains("sign_store") ? section.at("sign_store").get<std::string>() : fallbackStore;
    if (store.empty()) throw std::invalid_argument("signed strips: name sign_store");
    const auto region = vc::fiber_tracer::stripRegion(graph.linePoints, radius);
    return vc::fiber_tracer::readSignedStripField(store,
        section.contains("sign_run") ? std::optional<std::string>(section.at("sign_run").get<std::string>()) : std::nullopt,
        std::nullopt, &region, workers);
}

ScaffoldNormalOptions normalOptionsFrom(const Json& cfg)
{
    const auto section = cfg.value("normals", Json::object());
    ScaffoldNormalOptions options = kProfile.normals;
    options.strip.twistWeight = section.value("twist_weight", options.strip.twistWeight);
    options.strip.lateralWeight = section.value("lateral_weight", options.strip.lateralWeight);
    options.strip.smoothingSigma = section.value("smoothing_sigma", options.strip.smoothingSigma);
    options.strip.resampleSpacing = section.value("resample_spacing", options.strip.resampleSpacing);
    options.strip.maxIterations = section.value("max_iterations", options.strip.maxIterations);
    options.predictionChunkPoints = section.value("prediction_chunk", options.predictionChunkPoints);
    options.manualDisplayNormals = section.value("manual_display_normals", options.manualDisplayNormals);
    options.approvedNormalPieces = section.value("approved_pieces", options.approvedNormalPieces);
    options.anchorWeight = section.value("anchor_weight", options.anchorWeight);
    options.strip.axisWeight = section.value("axis_weight", options.strip.axisWeight);
    options.presenceFloor = section.value("presence_floor", options.presenceFloor);
    options.presenceFull = section.value("presence_full", options.presenceFull);
    options.workers = cfg.value("workers", std::size_t{1});
    return options;
}

ScaffoldEventOptions eventOptionsFrom(const Json& cfg)
{
    const auto section = cfg.value("constraints", Json::object());
    ScaffoldEventOptions options = kProfile.events;
    options.resampleSpacing = section.value("resample_spacing", options.resampleSpacing);
    options.maximumDistance = section.value("maximum_distance", options.maximumDistance);
    options.tangentWindow = section.value("tangent_window", options.tangentWindow);
    options.relaxEndpointCertification =
        section.value("relax_endpoint_certification", options.relaxEndpointCertification);
    options.measureWindingDistances = section.value("winding_distances", options.measureWindingDistances);
    options.windingIntegrationStep = section.value("winding_step", options.windingIntegrationStep);
    options.maximumWindingDistance = section.value("maximum_winding_distance", options.maximumWindingDistance);
    options.enforceMaximumWindingDistance =
        section.value("enforce_maximum_winding", options.enforceMaximumWindingDistance);
    // constraints.crossing_filter (default on): follow every perpendicular crossing through its
    // fibers' normal surfaces and apply the shared crossing rule in the sign solve and the constraints.
    options.crossingFindings = section.value("crossing_filter", options.crossingFindings);
    options.workers = cfg.value("workers", std::size_t{1});
    return options;
}

ScaffoldMeasuredOptions measuredOptionsFrom(const Json& cfg)
{
    const auto weights = cfg.value("weights", Json::object());
    const auto section = cfg.value("constraints", Json::object());
    ScaffoldMeasuredOptions options = kProfile.measured;
    options.perpendicularWeight = weights.value("perpendicular", options.perpendicularWeight);
    options.parallelWeight = weights.value("parallel", options.parallelWeight);
    options.enclosureWeight = weights.value("enclosure", options.enclosureWeight);
    options.signWeight = weights.value("sign", options.signWeight);
    options.approvedSignFactor = weights.value("sign_approved_factor", options.approvedSignFactor);
    options.reviewedWeight = weights.value("reviewed", options.reviewedWeight);
    options.crossingConfidence = weights.value("crossing_confidence", options.crossingConfidence);
    options.perpendicularOffset = section.value("perpendicular_offset", options.perpendicularOffset);
    options.windingScale = section.value("winding_scale", options.windingScale);
    options.enclosures = section.value("enclosures", options.enclosures);
    // calibration: {"v_outside": {"scale": s, "offset": o}, "h_outside": {...}, "farther_only": false}.
    const auto calibration = section.value("calibration", Json::object());
    const auto calibrationOf = [&](const char* name, vc::geometry::WindingDistanceCalibration& into) {
        const auto entry = calibration.value(name, Json::object());
        into.scale = entry.value("scale", into.scale);
        into.offset = entry.value("offset", into.offset);
    };
    calibrationOf("v_outside", options.calibrationVOutside);
    calibrationOf("h_outside", options.calibrationHOutside);
    options.calibrateFartherOnly = calibration.value("farther_only", options.calibrateFartherOnly);
    options.fartherApartFactor = section.value("farther_apart_factor", options.fartherApartFactor);
    // step_cost_table: a JSON file {bin_width, bins, step_min, steps, weights} (WindingStepCostTable).
    if (section.contains("step_cost_table")) {
        const auto file = Json::parse(std::ifstream(section.at("step_cost_table").get<std::string>()));
        auto table = std::make_shared<vc::geometry::WindingStepCostTable>();
        table->binWidth = file.at("bin_width").get<double>();
        table->bins = file.at("bins").get<std::int64_t>();
        table->stepMin = file.at("step_min").get<std::int64_t>();
        table->steps = file.at("steps").get<std::int64_t>();
        table->weights = file.at("weights").get<std::vector<double>>();
        if (!(table->binWidth > 0) || table->bins <= 0 || table->steps <= 0 ||
            table->weights.size() != std::size_t(2 * table->bins * table->steps))
            throw std::invalid_argument("step_cost_table: inconsistent table");
        options.stepCosts = std::move(table);
    }
    options.crossingFilter = section.value("crossing_filter", options.crossingFilter);
    // "split" (two weighted integers around a fractional separation) or
    // "rounded" (one constraint at the nearer integer).
    if (section.contains("separations")) {
        const auto separations = section.at("separations").get<std::string>();
        if (separations == "rounded") options.separations = ScaffoldSeparationMode::Rounded;
        else if (separations == "split") options.separations = ScaffoldSeparationMode::Split;
        else throw std::invalid_argument("constraints.separations must be \"split\" or \"rounded\"");
    }
    return options;
}

ScaffoldSignOptions signOptionsFrom(const Json& cfg)
{
    using namespace vc::fiber_tracer;
    const auto section = cfg.value("sign", Json::object());
    ScaffoldSignOptions options = kProfile.sign;
    options.solve = section.value("solve", options.solve);
    options.crossingFilter = cfg.value("constraints", Json::object()).value("crossing_filter", options.crossingFilter);
    if (section.contains("backend")) {
        const auto backend = section.at("backend").get<std::string>();
        if (backend == "irls") options.sign.backend = FiberSignBackend::Irls;
        else if (backend == "ceres") options.sign.backend = FiberSignBackend::Ceres;
        else throw std::invalid_argument("sign.backend must be irls or ceres");
    }
    if (section.contains("winding_distance_weight")) {
        const auto distance = section.at("winding_distance_weight").get<std::string>();
        if (distance == "inverse_square") options.sign.distanceWeight = FiberSignDistanceWeight::InverseSquare;
        else if (distance == "none") options.sign.distanceWeight = FiberSignDistanceWeight::None;
        else throw std::invalid_argument("sign.winding_distance_weight must be inverse_square or none");
    }
    options.sign.dotWeightPower = section.value("normal_dot_weight_power", options.sign.dotWeightPower);
    options.sign.priorWeight = section.value("prior_weight", options.sign.priorWeight);
    options.sign.fixedSignWeight = section.value("fixed_sign_weight", options.sign.fixedSignWeight);
    options.sign.brokenPenalty = section.value("broken_penalty", options.sign.brokenPenalty);
    options.sign.epsilon = section.value("epsilon", options.sign.epsilon);
    options.sign.iterations = section.value("iterations", options.sign.iterations);
    options.sign.cgIterations = section.value("cg_iterations", options.sign.cgIterations);
    options.sign.keepRounds = section.value("keep_rounds", options.sign.keepRounds);
    options.sign.fixedKeep = section.value("fixed_keep", options.sign.fixedKeep);
    options.sign.threads = int(cfg.value("workers", std::size_t{1}));
    return options;
}

// The run's time as a person reads it, for the rows it writes.
std::string isoTimestampNow()
{
    const auto now = std::chrono::system_clock::now();
    return std::format("{:%FT%TZ}", std::chrono::time_point_cast<std::chrono::seconds>(now));
}

// The run's time, Unix seconds UTC.
std::int64_t unixSecondsNow()
{
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch())
        .count();
}

ScaffoldSolveOptions solveOptionsFrom(const Json& cfg)
{
    ScaffoldSolveOptions options = kProfile.solve;
    const auto links = cfg.value("links", Json::object());
    if (links.contains("approval_states"))
        options.links.approvalStates = links.at("approval_states").get<std::vector<std::string>>();
    options.links.useLinks = links.value("use_links", options.links.useLinks);
    options.links.includeAuto = links.value("include_auto", options.links.includeAuto);
    options.links.includeManual = links.value("include_manual", options.links.includeManual);
    options.links.maxAnchorDistance = links.value("max_anchor_distance", options.links.maxAnchorDistance);
    options.links.refineMaximumDistance = links.value("refine_maximum_distance", options.links.refineMaximumDistance);
    options.links.deduplicateArc = links.value("deduplicate_arc", options.links.deduplicateArc);
    if (cfg.contains("encounters")) {
        const auto& section = cfg.at("encounters");
        options.encounters.merge = section.value("merge", options.encounters.merge);
        options.encounters.arc = section.value("arc_vx", options.encounters.arc);
        options.encounters.agreement = section.value("agreement_vx", options.encounters.agreement);
        options.encounters.planes.sigma = section.value("sigma_vx", options.encounters.planes.sigma);
        options.encounters.planes.directionScale =
            section.value("direction_scale_vx", options.encounters.planes.directionScale);
    }
    options.links.weight = cfg.value("weights", Json::object()).value("manual", options.links.weight);
    const auto lemon = cfg.value("lemon", Json::object());
    if (lemon.contains("backend"))
        options.flow.backend = vc::geometry::parseWindingFlowBackend(lemon.at("backend").get<std::string>());
    options.flow.capacityScale = lemon.value("capacity_scale", options.flow.capacityScale);
    const auto continuation = cfg.value("continuation", Json::object());
    options.continuation.enabled = continuation.value("enabled", options.continuation.enabled);
    options.continuation.weight = continuation.value("weight", options.continuation.weight);
    options.continuation.intervalVx = continuation.value("interval_vx", options.continuation.intervalVx);
    options.maxAlternativePaths = cfg.value("max_alternative_paths", options.maxAlternativePaths);
    options.workers = cfg.value("workers", std::size_t{1});
    return options;
}

Json linkReportJson(const ScaffoldLinkReport& report)
{
    return Json{{"links", report.links},
                {"used", report.used},
                {"ordinary", report.ordinary},
                {"adjacent", report.adjacent},
                {"skipped_approval_state", report.skippedApprovalState},
                {"skipped_automatic", report.skippedAutomatic}, {"skipped_manual", report.skippedManual},
                {"skipped_endpoint", report.skippedEndpoint},
                {"skipped_self_link", report.skippedSelfLink},
                {"skipped_adjacent_same_family", report.skippedAdjacentSameFamily},
                {"skipped_missing_anchor", report.skippedMissingAnchor},
                {"skipped_untagged", report.skippedUntagged},
                {"max_anchor_distance_vx", report.maxAnchorDistance},
                {"as_placed", report.asPlaced},
                {"rejected_angle", report.skippedAngle},
                {"rejected_end_support", report.skippedEndSupport},
                {"rejected_distance", report.skippedDistance},
                {"rejected_consistency", report.skippedConsistency},
                {"rejected_tail", report.skippedTail},
                {"rejected_gap", report.skippedGap},
                {"max_refinement_shift_vx", report.maxRefinementShift},
                {"links_with_crossing", report.linksWithCrossing},
                {"crossings_replaced", report.deduplicatedCrossings}};
}

Json pieceJson(const ScaffoldGraph& graph, const ScaffoldPiece& piece)
{
    return Json{{"fiber", graph.fibers[std::size_t(piece.fiber)].uuid},
                {"arc_from_vx", piece.arcFrom},
                {"arc_to_vx", piece.arcTo},
                {"length_vx", piece.length()},
                {"control_from", piece.controlFrom},
                {"control_to", piece.controlTo},
                {"constraint_from", piece.constraintFrom},
                {"constraint_to", piece.constraintTo}};
}

Json constraintJson(const ScaffoldGraph& graph, const ScaffoldConstraint& constraint)
{
    Json value{{"a", graph.fibers[std::size_t(constraint.a)].uuid},
               {"b", graph.fibers[std::size_t(constraint.b)].uuid},
               {"kind", vc::fiber_graph::scaffoldConstraintKindName(constraint.kind)},
               {"winding_distance", std::isfinite(constraint.windingDistance) ? Json(constraint.windingDistance) : Json(nullptr)},
               {"arc_a_vx", constraint.arcA},
               {"arc_b_vx", constraint.arcB},
               {"step", constraint.step},
               {"target", constraint.target},
               {"weight", constraint.weight}};
    if (constraint.link >= 0) value["link"] = graph.links[std::size_t(constraint.link)].uuid;
    return value;
}

int run(const std::string& configPath)
{
    const Json cfg = readJson(configPath);
    const auto readStarted = Clock::now();

    // The store is written by every run: the derived rows (normals, crossings) are
    // cached in it for the next run. Persisting the run's own record is the choice.
    const bool persist = cfg.value("persist_run", false);
    vc::objects::OpenOptions storeOptions;
    storeOptions.author = "vc_scaffold_solve";
    auto store = vc::objects::ObjectStore::open(cfg.at("store").get<std::string>(), storeOptions);
    ScaffoldGraph graph;
    // Derived results earlier runs left in the store, and what this run
    // computes for the next one (vc/fiber_graph/ScaffoldCache.hpp).
    ScaffoldCache derivedCache;
    ScaffoldCacheSink cacheSink;
    cacheSink.author = storeOptions.author;
    cacheSink.computedAt = isoTimestampNow();
    std::vector<vc::objects::FiberConstraintApproval> constraintApprovals;
    // When the annotation itself last changed, so a log says whether a later
    // run read the same fibers (the Solves dock's stale verdict).
    std::int64_t annotationCommit = 0;
    double datasetSeconds = 0, openSeconds = 0, graphSeconds = 0, approvalSeconds = 0, cacheSeconds = 0, neighbourSeconds = 0,
           windingSeconds = 0, persistSeconds = 0;
    // The two reads that need nothing of each other run side by side: the
    // fibers (below) and the derived rows through a reader of their own. The
    // volume's normals are read only for the fibers the cache does not answer.
    auto cacheReading = std::async(std::launch::async, [&] {
        const auto started = Clock::now();
        vc::objects::OpenOptions readOnly;
        readOnly.readOnly = true;
        auto second = vc::objects::ObjectStore::open(cfg.at("store").get<std::string>(), readOnly);
        const auto txn = second.read();
        ScaffoldCache cache{vc::objects::LocalStoreReader(second, txn)};
        cacheSeconds = seconds(started);
        return cache;
    });
    {
        openSeconds = seconds(readStarted);
        const auto txn = store.read();
        const vc::objects::LocalStoreReader reader(store, txn);
        auto started = Clock::now();
        graph = loadScaffoldGraph(reader, loadOptionsFrom(cfg));
        graphSeconds = seconds(started);
        started = Clock::now();
        if (cfg.value("approvals", true)) constraintApprovals = vc::objects::readFiberConstraintApprovals(reader);
        annotationCommit = scaffoldAnnotationCommit(reader);
        approvalSeconds = seconds(started);
    }
    derivedCache = cacheReading.get();
    const double readSeconds = seconds(readStarted);

    const auto geometryStarted = Clock::now();
    const ScaffoldGeometry geometry(graph, cfg.value("workers", std::size_t{1}));
    const double geometrySeconds = seconds(geometryStarted);

    const auto options = solveOptionsFrom(cfg);
    const bool measure = measureFrom(cfg);
    std::optional<ScaffoldNormalOptions> normalOptions;
    std::optional<ScaffoldEventOptions> eventOptions;
    std::optional<ScaffoldMeasuredOptions> measuredOptions;
    std::optional<ScaffoldSignOptions> signOptions;
    std::optional<ScaffoldNormals> normals;
    std::vector<ScaffoldEvent> events;
    std::int64_t distanceOverrides = 0, fartherOverrides = 0;
    ScaffoldEventReport eventReport;
    ScaffoldMeasuredReport measuredReport;
    ScaffoldSignResult signs;
    ScaffoldApprovalReport approvalReport;
    vc::fiber_graph::ScaffoldFacingReport facingReport;
    std::vector<ScaffoldCrossing> crossings;
    std::vector<ScaffoldConstraint> measured;
    double normalSeconds = 0, eventSeconds = 0, signSeconds = 0, measuredSeconds = 0;
    std::unique_ptr<vc::lasagna::LasagnaNormalSampler> sampler;
    vc::fiber_graph::ScaffoldNeighbourSource neighbourSource;
    std::once_flag neighbourOnce;
    std::int64_t neighbourPieces = 0;
    std::mutex samplerMutex;
    ScaffoldWindingDistances distances;
    if (measure) {
        normalOptions = normalOptionsFrom(cfg);
        eventOptions = eventOptionsFrom(cfg);
        normalOptions->cache = &derivedCache;
        eventOptions->cache = &derivedCache;
        normalOptions->sink = &cacheSink;
        eventOptions->sink = &cacheSink;
        measuredOptions = measuredOptionsFrom(cfg);
        signOptions = signOptionsFrom(cfg);
        measuredOptions->confidence = signOptions->sign;
        // One memory budget and one remote cache root for everything the run
        // reads: the datasets below are linked to the process caches.
        {
            const auto section = cfg.value("caches", Json::object());
            vcr::cache::ProcessCacheSettings settings;
            if (section.contains("memory_bytes")) settings.memoryBytes = section.at("memory_bytes").get<std::size_t>();
            if (section.contains("remote_cache")) vc::settings::rejectCacheRootSetting("caches.remote_cache");
            vcr::cache::configureProcessCaches(settings);
            for (const char* name : {"winding", "prediction"})
                for (const char* key : {"cache_bytes", "remote_cache"})
                    if (cfg.value(name, Json::object()).contains(key))
                        throw std::invalid_argument(std::string(name) + "." + key +
                                                    " is not a setting: the run has one cache, caches.memory_bytes "
                                                    "under the global VC3D cache root");
        }
        if (eventOptions->measureWindingDistances) {
            const auto section = cfg.value("winding", Json::object());
            if (!section.contains("manifest"))
                throw std::invalid_argument("constraints.winding_distances needs winding.manifest, or set it to false");
            // The density is sampled on the Lasagna dataset's base grid, so
            // the annotation frame has to be read at full resolution.
            if (graph.scale != 1)
                throw std::invalid_argument("measured winding separations are sampled in base voxels; run at scale 1");
            vc::lasagna::LasagnaDatasetOpenOptions open;
            open.workingToBaseScale = 1.;
            vc::lasagna::LasagnaNormalSamplerOptions samplerOptions;
            samplerOptions.readerThreads = section.value("reader_threads", std::size_t{0});
            samplerOptions.windingRegionBaseVoxels =
                section.value("region_base_voxels", samplerOptions.windingRegionBaseVoxels);
            samplerOptions.windingBatchPoints = section.value("batch_points", samplerOptions.windingBatchPoints);
            // Opened when the first separation has to be measured: a run whose
            // crossings are all cached reads nothing from the dataset.
            distances = [&sampler, &datasetSeconds, &samplerMutex, open, samplerOptions,
                         manifest = section.at("manifest")](
                            const std::vector<std::pair<cv::Vec3d, cv::Vec3d>>& connectors, double step, int workers) {
                {
                    const std::lock_guard<std::mutex> guard(samplerMutex);
                    if (!sampler) {
                        const auto opened = Clock::now();
                        auto dataset = vc::lasagna::LasagnaDataset::openLocation(manifest, open);
                        auto fresh = std::make_unique<vc::lasagna::LasagnaNormalSampler>(dataset, samplerOptions);
                        if (!fresh->hasWindingDensity())
                            throw std::invalid_argument("winding.manifest states no grad_mag winding density: it "
                                                        "cannot measure a winding separation");
                        sampler = std::move(fresh);
                        datasetSeconds = seconds(opened);
                    }
                }
                return sampler->normalAlignedWindingDistancesBatch(connectors, step, workers);
            };
        }
        // Variant B: the sheet axis the fiber-inference prediction states at
        // every vertex, weighted by its presence, pulls the strip normals.
        // The annotation's anchors still win at the nodes they fix.
        ScaffoldAxisSampler axisSampler;
        const auto normalSource = normalSourceFrom(cfg);
        std::shared_ptr<vc::lasagna::LasagnaDataset> predictionDataset, sheetDataset;
        std::shared_ptr<vc::lasagna::LasagnaNormalSampler> sheetSampler;
        std::shared_ptr<vc::lasagna::LasagnaGroupArrays> predictionArrays;
        if (normalSource == "fused") {
            const auto section = cfg.value("prediction", Json::object());
            if (!section.contains("manifest"))
                throw std::invalid_argument("normals.source fused needs prediction.manifest");
            vc::lasagna::LasagnaDatasetOpenOptions open;
            open.workingToBaseScale = 1.;
            predictionDataset = std::make_shared<vc::lasagna::LasagnaDataset>(
                vc::lasagna::LasagnaDataset::openLocation(section.at("manifest"), open));
            normalOptions->predictionIdentity = section.at("manifest").get<std::string>();
            sheetDataset = std::make_shared<vc::lasagna::LasagnaDataset>(
                vc::lasagna::fiberSheetNormalDataset(*predictionDataset));
            vc::lasagna::LasagnaNormalSamplerOptions samplerOptions;
            samplerOptions.readerThreads = section.value("reader_threads", std::size_t{0});
            sheetSampler = std::make_shared<vc::lasagna::LasagnaNormalSampler>(*sheetDataset, samplerOptions);
            predictionArrays = std::make_shared<vc::lasagna::LasagnaGroupArrays>(*predictionDataset, true);
            const auto presence = vc::lasagna::bindLasagnaChannel(*predictionArrays, "presence");
            axisSampler = [sheetSampler, presence](std::span<const vc::geometry::Point> points,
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
                (void)sheetSampler->sampleNormalBatch(xyz, false, int(workers), axes);
                std::vector<std::vector<float>> presenceValues;
                vc::lasagna::sampleLasagnaVectorBatch({presence}, xyzf, presenceValues, false);
                std::vector<ScaffoldPredictedAxis> out(points.size());
                for (std::size_t i = 0; i < points.size(); ++i) {
                    if (i >= axes.size() || !axes[i].sample.valid) continue;
                    if (i >= presenceValues.size() || presenceValues[i].empty()) continue;
                    const auto& normal = axes[i].sample.normal;
                    out[i] = {{normal[0], normal[1], normal[2]}, double(presenceValues[i][0]), true};
                }
                return out;
            };
        } else if (normalSource == "neighbours") {
            // The signed normals of a resolved fiber volume, around every fiber.
            const auto section = cfg.value("neighbours", Json::object());
            auto& neighbour = normalOptions->neighbours;
            neighbour.weight = section.value("weight", neighbour.weight);
            neighbour.sigma = section.value("sigma", neighbour.sigma);
            neighbour.minimumCoverage = section.value("minimum_coverage", neighbour.minimumCoverage);
            neighbour.fieldCrossings = section.value("field_crossings", neighbour.fieldCrossings);
            neighbour.scaffoldCrossings = section.value("scaffold_crossings", neighbour.scaffoldCrossings);
            neighbour.crossing.weight = section.value("crossing_weight", neighbour.crossing.weight);
            // The identity is the runs': known without reading a sample. The field is
            // opened on the first cache miss, over the scaffold's region only.
            const auto store = section.contains("sign_store") ? section.at("sign_store").get<std::string>()
                : vc::fiber_graph::scaffoldNeighbourSignStorePath(cfg.at("store").get<std::string>()).string();
            const auto runs = vc::fiber_tracer::signedStripRuns(store,
                section.contains("sign_run") ? std::optional<std::string>(section.at("sign_run").get<std::string>())
                                             : std::nullopt);
            neighbour.identity = vc::fiber_graph::scaffoldNeighbourIdentity(runs.signRun, runs.stripRun);
            neighbour.volume = runs.volume;
            neighbour.open = [&, section, store, radius = neighbour.variant.radius]() -> const vc::fiber_tracer::FiberNeighbourField* {
                std::call_once(neighbourOnce, [&] {
                    const auto started = Clock::now();
                    auto strips = signedStripsFrom(section, store, graph, radius, cfg.value("workers", std::size_t{1}));
                    neighbourSource = vc::fiber_graph::makeScaffoldNeighbourSource(std::move(strips.samples),
                        vc::fiber_graph::scaffoldNeighbourIdentity(strips.signRun, strips.stripRun), strips.volume,
                        strips.coordinateSpace, radius);
                    neighbourPieces = std::int64_t(strips.fibers.size());
                    neighbourSeconds = seconds(started);
                });
                return neighbourSource.field.get();
            };
        } else if (normalSource != "geometry") {
            throw std::invalid_argument("normals.source must be geometry, fused or neighbours");
        }
        auto started = Clock::now();
        normals.emplace(graph, geometry, *normalOptions, axisSampler);
        normalSeconds = seconds(started);
        started = Clock::now();
        events = scaffoldEvents(graph, geometry, *normals, *eventOptions, distances, eventReport);
        // constraints.distance_override: {"crossing": [...], "distance": [...]} - separations in turns that
        // replace those crossings' measured ones, as the traced volume's distance_override does for its rows.
        if (const auto section = cfg.value("constraints", Json::object()); section.contains("distance_override")) {
            const auto stated = readDistanceOverride(section.at("distance_override").get<std::string>(),
                                                     "constraints.distance_override");
            distanceOverrides = std::int64_t(overrideScaffoldEventDistances(events, stated.distances, stated.farther));
            fartherOverrides = std::int64_t(stated.farther.size());
        }
        eventSeconds = seconds(started);
        started = Clock::now();
        facingReport = vc::fiber_graph::scaffoldFaceApprovedNormals(graph, geometry, *normals, events, *normalOptions,
                                                                    *eventOptions, *signOptions, eventReport);
        signs = scaffoldNormalSigns(graph, *normals, events, *signOptions);
        signSeconds = seconds(started);
        started = Clock::now();
        const auto stated = scaffoldCrossingApprovals(events, constraintApprovals, approvalReport);
        measured = scaffoldMeasuredConstraints(graph, geometry, events, signs.sign, *measuredOptions, measuredReport,
                                               stated, &crossings);
        measuredSeconds = seconds(started);
    }
    const auto windingStarted = Clock::now();
    const auto result = solveScaffoldWinding(graph, geometry, options, measured);
    windingSeconds = seconds(windingStarted);
    // field_comparison: this scaffold solve against the winding solve of a resolved fiber volume,
    // through the crossings between the two (vc/fiber_graph/ScaffoldFieldComparison.hpp).
    //   samples       the volume's signed strip samples (its fibers and their signed normals)
    //   winding_store the volume's winding result store (families and solved windings)
    //   winding_run   optional run UUID when the store holds several
    //   weights       optional perpendicular / parallel / sign weights of the cross constraints
    //                 (default 1 / 0 / 3)
    //   output        the constraints as doubles, 11 per row: scaffold fiber, volume fiber, kind,
    //                 target, weight, winding distance, placed, step, residual, arc on the scaffold
    //                 fiber, arc on the volume fiber; `<output>.json` names the fibers
    //   distance_override  optional separations of the cross crossings by identity (as
    //                 constraints.distance_override; a crossing it does not name keeps none)
    //   crossings_store    optional: a new store of the cross crossings (FieldCrossingStore.hpp),
    //                 with an inputs statement of this scaffold snapshot, the volume's sign store and the
    //                 search; refused when it exists
    Json fieldComparison;
    std::int64_t storedCrossings = 0;
    double storeSeconds = 0;
    if (cfg.contains("field_comparison")) {
        if (!measure || !normals)
            throw std::invalid_argument("field_comparison needs constraints.enabled: it uses the run's normals and signs");
        const auto section = cfg.at("field_comparison");
        const auto started = Clock::now();
        // Only the volume's samples that can cross a scaffold fiber: a crossing lies within
        // the event distance of both lines.
        auto file = signedStripsFrom(section, {}, graph, eventOptions->maximumDistance, cfg.value("workers", std::size_t{1}));
        vc::objects::OpenOptions storeOptions;
        storeOptions.readOnly = true;
        auto store = vc::objects::ObjectCollection::open(section.at("winding_store").get<std::string>(), storeOptions);
        const auto txn = store.read();
        const std::string run = vc::objects::selectFiberGraphRun(store, txn, "winding",
            section.contains("winding_run") ? std::optional<std::string>(section.at("winding_run").get<std::string>())
                                            : std::nullopt);
        const auto solved = vc::objects::readFiberGraphResultColumns(store, txn, run, file.fibers);
        // Columns: family, enabled, normal_sign, selected_winding, component.
        std::map<vc::objects::FiberGraphUuid, std::size_t> rowOf;
        for (std::size_t r = 0; r < solved.fiberUuids.size(); ++r) rowOf[solved.fiberUuids[r]] = r;
        ScaffoldFieldVolume volume;
        const auto fibers = file.fibers.size();
        volume.uuids.resize(fibers);
        volume.family.assign(fibers, -1);
        volume.winding.assign(fibers, 0);
        volume.component.assign(fibers, -1);
        volume.solved.assign(fibers, 0);
        std::int64_t unknown = 0;
        for (std::size_t f = 0; f < fibers; ++f) {
            volume.uuids[f] = vc::objects::fiberGraphUuid(file.fibers[f]);
            const auto found = rowOf.find(file.fibers[f]);
            if (found == rowOf.end()) { ++unknown; continue; }
            const auto& values = solved.integers[found->second];
            const auto& valid = solved.valid[found->second];
            if (valid[0] && valid[1] && values[1] != 0) volume.family[f] = int(values[0]);
            if (valid[3] && valid[4]) {
                volume.winding[f] = values[3];
                volume.component[f] = values[4];
                volume.solved[f] = 1;
            }
        }
        volume.samples = std::move(file.samples);
        ScaffoldFieldComparisonOptions comparisonOptions;
        comparisonOptions.events = *eventOptions;
        // The cross constraints are weighed on their own, whatever the scaffold solve itself used
        // (a links-only solve has no measured weights): the measured defaults, perpendicular 1 and
        // sign 3, or field_comparison.weights; the crossing evidence and filter are the run's.
        comparisonOptions.measured = *measuredOptions;
        DistanceOverride fieldOverride;
        if (section.contains("distance_override")) {
            fieldOverride = readDistanceOverride(section.at("distance_override").get<std::string>(),
                                                 "field_comparison.distance_override");
            comparisonOptions.distanceOverride = &fieldOverride.distances;
            comparisonOptions.farther = &fieldOverride.farther;
        }
        {
            const ScaffoldMeasuredOptions defaults;
            const auto weights = section.value("weights", Json::object());
            comparisonOptions.measured.perpendicularWeight = weights.value("perpendicular", defaults.perpendicularWeight);
            comparisonOptions.measured.parallelWeight = weights.value("parallel", defaults.parallelWeight);
            comparisonOptions.measured.signWeight = weights.value("sign", defaults.signWeight);
            comparisonOptions.measured.enclosureWeight = 0;
        }
        const auto comparison = compareScaffoldWithField(graph, *normals, signs.sign, result.winding, result.component,
                                                         volume, comparisonOptions, distances);
        if (section.contains("crossings_store")) {
            const std::filesystem::path destination = section.at("crossings_store").get<std::string>();
            if (std::filesystem::exists(destination))
                throw std::invalid_argument("field_comparison.crossings_store exists: " + destination.string());
            const auto storeStarted = Clock::now();
            // What decides these crossings: this scaffold snapshot (its fibers, normals and signs), the
            // volume's signed strip samples and the search options.
            vc::objects::FieldCrossingStoreInfo info;
            info.inputs = Json{{"scaffold", {{"store", graph.source.storeUuid}, {"generation", graph.source.generation},
                                             {"commit_sequence", graph.source.commitSequence}}},
                               {"traced_sign_store", section.at("sign_store")},
                               {"traced_sign_run", section.value("sign_run", Json())},
                               {"maximum_distance", eventOptions->maximumDistance}}.dump();
            const auto scaffoldFibers = graph.fibers.size();
            std::vector<vc::objects::FieldCrossingRow> stored;
            for (std::size_t i = 0; i < comparison.crossings.size(); ++i) {
                const auto& event = comparison.crossings[i];
                const auto& readout = comparison.readouts[i];
                if (!readout.states) continue;
                // The scaffold fiber is side "scaffold": swap a crossing stated from the volume's side.
                const bool swap = std::size_t(event.a) >= scaffoldFibers;
                const auto s = std::size_t(swap ? event.b : event.a), t = std::size_t(swap ? event.a : event.b);
                if (s >= scaffoldFibers || t < scaffoldFibers)
                    throw std::logic_error("field comparison: a crossing does not join the scaffold and the volume");
                vc::objects::FieldCrossingRow row;
                row.crossing = event.crossing;
                row.scaffoldFiber = comparison.fibers[s];
                row.tracedFiber = comparison.fibers[t];
                row.scaffoldVersion = graph.fibers[s].version.value_or(0);
                row.scaffoldFamily = comparison.families[s];
                row.tracedFamily = comparison.families[t];
                row.arcScaffold = swap ? event.arcB : event.arcA;
                row.arcTraced = swap ? event.arcA : event.arcB;
                row.pointScaffold = swap ? event.pointB : event.pointA;
                row.pointTraced = swap ? event.pointA : event.pointB;
                row.sign = swap ? -readout.sign : readout.sign;
                row.hasTransport = readout.hasTransport;
                row.transport = swap ? -readout.transport : readout.transport;
                row.filtered = readout.filtered;
                row.parallel = event.parallel;
                row.distance = event.distance;
                row.closestDistance = event.closestDistance;
                stored.push_back(row);
            }
            vc::objects::writeFieldCrossingStore(destination, stored, info,
                                                 std::clamp<std::size_t>(cfg.value("workers", std::size_t{1}), 1, 32));
            storedCrossings = std::int64_t(stored.size());
            storeSeconds = seconds(storeStarted);
        }
        const std::string output = section.at("output").get<std::string>();
        std::vector<double> rows;
        rows.reserve(comparison.constraints.size() * 11);
        struct Tally { std::int64_t count = 0, placed = 0, met = 0, offOne = 0, offMore = 0; double weight = 0, metWeight = 0; };
        std::map<std::string, Tally> tallies;
        for (const auto& row : comparison.constraints) {
            rows.insert(rows.end(), {double(row.scaffold), double(row.field), double(int(row.kind)), double(row.target),
                                     row.weight, row.windingDistance, double(row.placed), double(row.step), row.residual,
                                     row.arcScaffold, row.arcField});
            const bool sign = row.kind == ScaffoldConstraintKind::SignAtLeast || row.kind == ScaffoldConstraintKind::SignAtMost;
            auto& tally = tallies[sign ? "sign" : row.kind == ScaffoldConstraintKind::Parallel ? "parallel" : "perpendicular"];
            ++tally.count;
            if (!row.placed) continue;
            ++tally.placed;
            tally.weight += row.weight;
            if (row.residual == 0) { ++tally.met; tally.metWeight += row.weight; }
            else if (row.residual <= 1) ++tally.offOne;
            else ++tally.offMore;
        }
        std::ofstream(output, std::ios::binary)
            .write(reinterpret_cast<const char*>(rows.data()), std::streamsize(rows.size() * sizeof(double)));
        Json kinds = Json::object();
        for (const auto& [name, tally] : tallies)
            kinds[name] = Json{{"constraints", tally.count}, {"placed", tally.placed}, {"met", tally.met},
                               {"off_by_one", tally.offOne}, {"off_by_more", tally.offMore},
                               {"weight", tally.weight}, {"met_weight", tally.metWeight}};
        Json offsets = Json::array();
        for (const auto& offset : comparison.offsets)
            offsets.push_back(Json{{"scaffold_component", offset.scaffoldComponent}, {"volume_component", offset.fieldComponent},
                                   {"offset", offset.offset}, {"equations", offset.equations}, {"weight", offset.weight},
                                   {"agreeing_weight", offset.agreeingWeight}});
        fieldComparison = Json{{"winding_run", run}, {"volume_fibers", std::int64_t(fibers)},
                               {"volume_fibers_searched", comparison.fieldFibers}, {"volume_fibers_without_result", unknown},
                               {"crossings", comparison.events.events}, {"perpendicular", comparison.events.perpendicular},
                               {"parallel", comparison.events.parallel}, {"crossing_filtered", comparison.measured.crossingFiltered},
                               {"constraints", std::int64_t(comparison.constraints.size())}, {"kinds", kinds},
                               {"distance_overrides", comparison.distanceOverrides},
                               {"stored_crossings", storedCrossings}, {"duplicate_crossings", comparison.duplicateCrossings}, {"crossings_store_seconds", storeSeconds},
                               {"offsets", offsets}, {"output", output}, {"columns", 11},
                               {"seconds", seconds(started)}};
        Json names{{"scaffold", Json::array()}, {"volume", volume.uuids}, {"summary", fieldComparison}};
        for (const auto& fiber : graph.fibers) names["scaffold"].push_back(fiber.uuid);
        std::ofstream(output + ".json") << names.dump() << "\n";
    }
    std::vector<ScaffoldNormalFlip> flips;
    ScaffoldNormalFlipReport flipReport;
    const auto flipsStarted = Clock::now();
    if (normals) flips = scaffoldLinkNormalFlips(graph, geometry, *normals, signs.sign, result.constraints, flipReport);
    const double flipSeconds = seconds(flipsStarted);
    // The stretches to approve, for the report: derived from this solve and the approvals read
    // with the graph. They are not stored with the run.
    ScaffoldStretchReport stretchReport;
    const auto stretchesStarted = Clock::now();
    const auto stretches = scaffoldStretches(graph, geometry, result, {}, stretchReport);
    const double stretchSeconds = seconds(stretchesStarted);
    const auto reportStarted = Clock::now();

    Json summary{
        {"store", cfg.at("store")},
        {"volume", graph.volume},
        {"handedness", graph.handedness},
        {"input", Json{{"fiber_records", graph.report.fiberRecords},
                       {"fibers", graph.report.fibers},
                       {"untagged", graph.report.untagged},
                       {"manual_family", graph.report.manualFamily},
                       {"automatic_family", graph.report.automaticFamily},
                       {"filtered_family", graph.report.filteredFamily},
                       {"filtered_subset", graph.report.filteredSubset},
                       {"short_fibers", graph.report.shortFibers},
                       {"links", graph.report.links},
                       {"approval_layers", graph.report.approvalLayers},
                       {"approved_stretches", graph.report.approvedStretches},
                       {"broken_stretches", graph.report.brokenStretches},
                       {"stale_approval_items", graph.report.staleApprovalItems},
                       {"line_points", std::int64_t(graph.linePoints.size() / 3)},
                       {"umbilicus_points", std::int64_t(graph.umbilicus.size())},
                       {"commit_sequence", graph.source.commitSequence},
                       {"annotation_commit", annotationCommit}}},
        {"map_links", linkReportJson(result.linkReport)},
        {"encounters", [&] {
             Json ambiguous = Json::array();
             for (const auto& encounter : result.encounterReport.ambiguousEncounters)
                 ambiguous.push_back(Json{{"a", graph.fibers[std::size_t(encounter.a)].uuid},
                                          {"b", graph.fibers[std::size_t(encounter.b)].uuid},
                                          {"arc_a_vx", encounter.arcA}, {"arc_b_vx", encounter.arcB},
                                          {"link", encounter.link}});
             return Json{{"found_repeatedly", result.encounterReport.repeated},
                         {"agreed", result.encounterReport.agreed},
                         {"ambiguous", result.encounterReport.ambiguous},
                         {"crossings_replaced_by_crossings", result.encounterReport.droppedCrossings},
                         {"max_shift_vx", result.encounterReport.maxShift},
                         {"ambiguous_encounters", std::move(ambiguous)}};
         }()},
        {"solve", Json{{"constraints", std::int64_t(result.constraints.size())},
                       {"arcs", std::int64_t(result.arcs.size())},
                       {"components", result.components},
                       {"isolated_fibers", result.isolatedFibers},
                       {"detached_sign_arcs", std::int64_t(result.detachedSignArcs)},
                       {"continuation_links", result.continuationLinks},
                       {"continuation_links_broken", result.brokenContinuations},
                       {"weighted_l1_turns", result.objective},
                       {"max_residual_turns", result.maxResidual},
                       {"split_fibers", result.splitFibers},
                       {"split_parts", std::int64_t(result.parts.size())},
                       {"violated_constraints", result.violatedConstraints},
                       {"violated_arcs", result.violatedArcs},
                       {"solve_seconds", result.seconds}}},
        // violations: the constraints per source (map link or measured), kind and asserted
        // whole-fiber step (the bound of a sign constraint), with what the solve left of them:
        // met, off by 1, 2, or 3 and more windings.
        {"violations", [&] {
             struct Group { std::int64_t constraints = 0, met = 0, off1 = 0, off2 = 0, off3 = 0; double weight = 0, metWeight = 0; };
             std::map<std::tuple<bool, int, std::int64_t>, Group> groups;
             for (std::size_t i = 0; i < result.constraints.size(); ++i) {
                 const auto& c = result.constraints[i];
                 auto& g = groups[{c.link >= 0, int(c.kind), c.target}];
                 const double r = result.constraintResidual[i];
                 ++g.constraints;
                 g.weight += c.weight;
                 if (r == 0) { ++g.met; g.metWeight += c.weight; }
                 else if (r <= 1) ++g.off1;
                 else if (r <= 2) ++g.off2;
                 else ++g.off3;
             }
             Json rows = Json::array();
             for (const auto& [key, g] : groups)
                 rows.push_back({{"source", std::get<0>(key) ? "map_link" : "measured"},
                                 {"kind", vc::fiber_graph::scaffoldConstraintKindName(ScaffoldConstraintKind(std::get<1>(key)))},
                                 {"target", std::get<2>(key)}, {"constraints", g.constraints}, {"met", g.met},
                                 {"off_by_1", g.off1}, {"off_by_2", g.off2}, {"off_by_3_or_more", g.off3},
                                 {"weight", g.weight}, {"met_weight", g.metWeight}});
             return rows;
         }()},
        {"quantization", Json{{"scale", result.quantization.scale},
                              {"original_arcs", std::int64_t(result.quantization.originalArcs)},
                              {"retained_arcs", std::int64_t(result.quantization.retainedArcs)},
                              {"dropped_arcs", std::int64_t(result.quantization.droppedArcs)},
                              {"original_weight", result.quantization.originalWeight},
                              {"dropped_weight", result.quantization.droppedWeight},
                              {"capacity_absolute_error", result.quantization.capacityAbsoluteError}}},
        {"constraint_kinds", Json{{"from_map_links", result.linkConstraints},
                                  {"perpendicular",
                                   result.constraintsByKind[std::size_t(ScaffoldConstraintKind::Perpendicular)]},
                                  {"parallel", result.constraintsByKind[std::size_t(ScaffoldConstraintKind::Parallel)]},
                                  {"enclosure",
                                   result.constraintsByKind[std::size_t(ScaffoldConstraintKind::Enclosure)]},
                                  {"sign_at_least",
                                   result.constraintsByKind[std::size_t(ScaffoldConstraintKind::SignAtLeast)]},
                                  {"sign_at_most",
                                   result.constraintsByKind[std::size_t(ScaffoldConstraintKind::SignAtMost)]}}},
        {"timings", Json{{"store_read_seconds", readSeconds},
                         {"store_open_seconds", openSeconds},
                         {"graph_read_seconds", graphSeconds},
                         {"approvals_read_seconds", approvalSeconds},
                         {"cache_read_seconds", cacheSeconds},
                         {"neighbour_open_seconds", neighbourSeconds},
                         {"neighbour_pieces_read", neighbourPieces},
                         {"winding_dataset_open_seconds", datasetSeconds},
                         {"winding_seconds", windingSeconds},
                         {"geometry_seconds", geometrySeconds},
                         {"normals_seconds", normalSeconds},
                         {"events_seconds", eventSeconds},
                         {"sign_seconds", signSeconds},
                         {"measured_seconds", measuredSeconds},
                         {"solve_seconds", result.seconds}}},
        {"settings", Json{{"approval_states", options.links.approvalStates},
                          {"include_auto", options.links.includeAuto}, {"include_manual", options.links.includeManual},
                          {"max_anchor_distance", options.links.maxAnchorDistance},
                          {"manual_weight", options.links.weight},
                          {"lemon_backend", vc::geometry::windingFlowBackendName(options.flow.backend)},
                          {"lemon_capacity_scale", options.flow.capacityScale},
                          {"continuation_links", options.continuation.enabled},
                          {"continuation_weight", options.continuation.weight},
                          {"continuation_interval_vx", options.continuation.intervalVx},
                          {"max_alternative_paths", options.maxAlternativePaths},
                          {"constraints_enabled", measure}}}};

    if (measure) {
        const auto& normalReport = normals->report();
        summary["normals"] = Json{{"reused", normalReport.reused},
                                  {"cached", normalReport.cached},
                                  {"fibers", normalReport.fibers},
                                  {"solved", normalReport.solved},
                                  {"degenerate", normalReport.degenerate},
                                  {"converged", normalReport.converged},
                                  {"anchored_fibers", normalReport.anchoredFibers},
                                  {"unanchored_fibers", normalReport.unanchoredFibers},
                                  {"manual_anchors", normalReport.manualAnchors},
                                  {"approved_piece_anchors", normalReport.approvedPieceAnchors},
                                  {"approved_normal_points", normalReport.approvedNormalPoints},
                                  {"stale_normal_approvals", normalReport.staleNormalApprovals},
                                  {"degenerate_anchors", normalReport.degenerateAnchors},
                                  {"source", normalSourceFrom(cfg)},
                                  {"predicted_vertices", normalReport.predictedVertices},
                                  {"vertices_with_axis", normalReport.verticesWithAxis},
                                  {"chain_nodes", normalReport.chainNodes},
                                  {"nodes_with_axis", normalReport.nodesWithAxis},
                                  {"mean_axis_weight", normalReport.meanAxisWeight},
                                  {"prediction_seconds", normalReport.predictionSeconds},
                                  {"neighbour_samples", normalReport.neighbourSamples},
                                  {"neighbour_samples_answered", normalReport.neighbourSamplesAnswered},
                                  {"neighbour_nodes", normalReport.neighbourNodes},
                                  {"neighbour_fibers_covered", normalReport.neighbourCoveredFibers},
                                  {"neighbour_fibers_faced", normalReport.neighbourFacedFibers},
                                  {"crossings_field", normalReport.fieldCrossings},
                                  {"crossings_scaffold", normalReport.scaffoldCrossings},
                                  {"crossed_nodes", normalReport.crossedNodes},
                                  {"neighbour_seconds", normalReport.neighbourSeconds},
                                  {"seconds", normalReport.seconds}};
        summary["events"] = Json{{"reused_pairs", eventReport.reusedPairs},
                                 {"reused_events", eventReport.reusedEvents},
                                 {"cached_pairs", eventReport.cachedPairs},
                                 {"lines", eventReport.lines},
                                 {"short_lines", eventReport.shortLines},
                                 {"resampled_points", eventReport.resampledPoints},
                                 {"events", eventReport.events},
                                 {"perpendicular", eventReport.perpendicular},
                                 {"parallel", eventReport.parallel},
                                 {"without_normals", eventReport.withoutNormals},
                                 {"with_winding_distance", eventReport.withDistance},
                                 {"rejected_tangents", eventReport.rejectedTangents},
                                 {"rejected_gap", eventReport.rejectedGap},
                                 {"rejected_winding", eventReport.rejectedWinding},
                                 {"rejected_winding_cutoff", eventReport.rejectedWindingCutoff},
                                 {"seconds", eventReport.seconds}};
        summary["sign"] = Json{{"events", signs.events},
                               {"fixed", signs.fixed},
                               {"decided", signs.decided},
                               {"flipped", signs.flipped},
                               {"undecided", signs.undecided},
                               {"fixed_disagreements", signs.fixedDisagreements},
                               {"solved", signs.solved}};
        if (signs.solved)
            summary["sign"]["solve"] =
                Json{{"objective", signs.solve.objective},
                     {"exact_wrapped_l1_objective", signs.solve.exactObjective},
                     {"iterations", signs.solve.iterations},
                     {"converged", signs.solve.converged},
                     {"linear_solver", signs.solve.linearSolver},
                     {"seconds", signs.solve.seconds},
                     {"weighted_disagreement_all_percent", signs.solve.metrics.weightedDisagreementPercent},
                     {"strict_events", signs.solve.metrics.strictEvents},
                     {"strict_disagreement_percent", signs.solve.metrics.strictDisagreementPercent},
                     {"outward_agreement", signs.solve.metrics.outwardAgreement}};
        summary["measured"] = Json{{"events", measuredReport.events},
                                   {"used", measuredReport.used},
                                   {"expanded_arcs", measuredReport.expanded},
                                   {"fractional_separations", measuredReport.fractional},
                                   {"perpendicular", measuredReport.perpendicular},
                                   {"parallel", measuredReport.parallel},
                                   {"without_distance", measuredReport.withoutDistance},
                                   {"skipped_invalid", measuredReport.skippedInvalid},
                                   {"skipped_untagged", measuredReport.skippedUntagged},
                                   {"skipped_self", measuredReport.skippedSelf},
                                   {"skipped_family_mismatch", measuredReport.skippedFamilyMismatch},
                                   {"sign_constraints", measuredReport.signConstraints},
                                   {"enclosure_pairs", measuredReport.enclosurePairs},
                                   {"enclosure_arcs", measuredReport.enclosureArcs},
                                   {"enclosure_one_sided", measuredReport.enclosureOneSided},
                                   {"enclosure_contradictory", measuredReport.enclosureContradictory},
                                   {"enclosure_nonunique", measuredReport.enclosureNonunique}};
        summary["measured"]["distance_overrides"] = distanceOverrides;
        summary["measured"]["farther_overrides"] = fartherOverrides;
        summary["constraint_approvals"] = Json{{"rows", approvalReport.rows},
                                               {"live", approvalReport.live},
                                               {"approved", approvalReport.approved},
                                               {"unmatched", approvalReport.unmatched},
                                               {"direct", measuredReport.statedDirect},
                                               {"distant_kept", measuredReport.statedDistantKept},
                                               {"distant_dropped", measuredReport.statedDistantDropped},
                                               {"without_sign", measuredReport.statedWithoutSign}};
        summary["approved_normals"] = Json{{"stretches", facingReport.stretches},
                                           {"objects", facingReport.objects},
                                           {"crossings", facingReport.crossings},
                                           {"objects_faced_by_neighbours", facingReport.facedByNeighbours},
                                           {"neighbour_samples", facingReport.samples},
                                           {"weakest_agreement_share", facingReport.weakestAgreement},
                                           {"faced_fibers", normals->report().facedFibers},
                                           {"gaps_unrolled", normals->report().unrolledGaps},
                                           {"sign_constraints_on_approved_normals",
                                            measuredReport.signOnApprovedNormals}};
    }

    // The derived rows this run computed, cached for the next one: every run writes them.
    double cacheWriteSeconds = 0;
    if (!cacheSink.normals.empty() || !cacheSink.crossings.empty()) {
        const auto cacheStarted = Clock::now();
        auto txn = store.write();
        if (!cacheSink.normals.empty()) {
            std::vector<vc::objects::ExtensionRow> values;
            for (const auto& row : cacheSink.normals) values.push_back(vc::objects::fiberScaffoldNormalsRow(row));
            store.createExtensionTable(txn, vc::objects::fiberScaffoldNormalsTable());
            store.appendExtensionRows(txn, vc::objects::kFiberScaffoldNormalsTable, values);
        }
        if (!cacheSink.crossings.empty()) {
            std::vector<vc::objects::ExtensionRow> values;
            for (const auto& row : cacheSink.crossings) values.push_back(vc::objects::fiberScaffoldCrossingsRow(row));
            store.createExtensionTable(txn, vc::objects::fiberScaffoldCrossingsTable());
            store.appendExtensionRows(txn, vc::objects::kFiberScaffoldCrossingsTable, values);
        }
        txn.commit();
        cacheWriteSeconds = seconds(cacheStarted);
    }
    summary["timings"]["cache_write_seconds"] = cacheWriteSeconds;

    if (persist) {
        const auto persistStarted = Clock::now();
        ScaffoldRunRecord record;
        record.runUuid = vc::objects::util::newUuid();
        record.createdAtUnix = unixSecondsNow();
        record.input = {graph.source.storeUuid, graph.source.generation, graph.source.commitSequence};
        ScaffoldRunStages stages;
        if (measure) {
            stages.normalOptions = &*normalOptions;
            stages.normals = &normals->report();
            stages.normalRows = normals->cacheRows();
            stages.eventOptions = &*eventOptions;
            stages.events = &eventReport;
            stages.measuredOptions = &*measuredOptions;
            stages.measured = &measuredReport;
            stages.signOptions = &*signOptions;
            stages.signs = &signs;
            stages.approvals = &approvalReport;
            stages.facing = &facingReport;
            stages.crossings = &crossings;
            stages.eventList = events;
            stages.flips = &flips;
            stages.flipReport = &flipReport;
        }
        // uv_layout: the run also states the layout on the unrolled sheet the Fiber Map draws it
        // on (ScaffoldUv.hpp, at the map's own options).
        std::optional<vc::fiber_graph::ScaffoldUvLayout> uvLayout;
        if (cfg.value("uv_layout", false)) {
            const auto input = vc::fiber_graph::prepareScaffoldUv(graph, geometry, result, 1000., options.workers);
            const auto solved = vc::fiber_tracer::solveFiberUv(input.problem, vc::fiber_graph::scaffoldUvLayoutOptions());
            uvLayout = vc::fiber_graph::scaffoldUvLayout(input, solved);
            stages.uv = &*uvLayout;
            summary["uv_layout"] = Json{{"fibers", uvLayout->lines.size()},
                                        {"same_winding_crossings", uvLayout->sameWinding},
                                        {"mean_mismatch_vx", uvLayout->meanMismatch},
                                        {"max_mismatch_vx", uvLayout->maxMismatch},
                                        {"seconds", uvLayout->seconds}, {"iterations", uvLayout->iterations},
                                        {"converged", uvLayout->converged}};
        }
        const auto rows = scaffoldSolveRunRows(graph, result, options, record, stages);
        auto txn = store.write();
        for (const auto& table : rows.tables) store.createExtensionTable(txn, table);
        for (const auto& [table, values] : rows.rows) store.appendExtensionRows(txn, table, values);
        txn.commit();
        summary["run_uuid"] = record.runUuid;
        persistSeconds = seconds(persistStarted);
    }

    Json residuals = Json::array();
    for (const auto& entry : result.residuals) {
        Json value{{"constraint", constraintJson(graph, result.constraints[std::size_t(entry.constraint)])},
                   {"residual_turns", entry.residual},
                   {"cost", entry.cost},
                   {"cycle_hops", entry.cycleHops},
                   {"cycle_piece_length_vx", entry.cyclePieceLength},
                   {"redundancy", entry.redundancy},
                   {"joint", entry.joint},
                   {"pieces", Json::array()}};
        for (const auto& piece : entry.pieces) value["pieces"].push_back(pieceJson(graph, piece));
        residuals.push_back(std::move(value));
    }
    summary["residuals"] = residuals;
    if (!fieldComparison.is_null()) summary["field_comparison"] = fieldComparison;
    Json pieces = Json::array();
    for (const auto& score : result.pieces) {
        Json value = pieceJson(graph, score.piece);
        value["score"] = score.score;
        value["cycle_hops"] = score.cycleHops;
        value["constraints"] = score.constraints;
        pieces.push_back(std::move(value));
    }
    summary["pieces"] = pieces;
    // The contradictory cycles of the solve's relations: an analysis run on
    // the solve, as the approval dock runs it.
    if (cfg.contains("cycles")) {
        const auto& section = cfg.at("cycles");
        vc::fiber_graph::ScaffoldCycleOptions cycleOptions;
        cycleOptions.maxHops = section.value("max_hops", cycleOptions.maxHops);
        cycleOptions.directMaximumDistance =
            section.value("direct_maximum_distance", cycleOptions.directMaximumDistance);
        cycleOptions.links = section.value("links", cycleOptions.links);
        const auto goal = section.value("goal", std::string("contradictory"));
        if (goal == "contradictory") cycleOptions.goal = vc::fiber_graph::ScaffoldCycleGoal::Contradictory;
        else if (goal == "stated_flat") cycleOptions.goal = vc::fiber_graph::ScaffoldCycleGoal::StatedFlat;
        else if (goal == "solved_flat") cycleOptions.goal = vc::fiber_graph::ScaffoldCycleGoal::SolvedFlat;
        else throw std::invalid_argument("cycles.goal is contradictory, stated_flat or solved_flat");
        cycleOptions.relationLength = section.value("relation_length_vx", cycleOptions.relationLength);
        cycleOptions.maxSteps = section.value("max_steps", cycleOptions.maxSteps);
        vc::fiber_graph::ScaffoldCycleReport cycleReport;
        const auto found = vc::fiber_graph::scaffoldContradictoryCycles(result, cycleOptions, options.workers, cycleReport);
        Json cycles = Json::array();
        for (const auto& cycle : found) {
            Json value{{"violation_turns", cycle.violation}, {"weight", cycle.weight},    {"cost", cycle.cost},
                       {"solved_cost", cycle.solvedCost},    {"length_vx", cycle.length}, {"constraints", Json::array()},
                       {"solved_cost_per_vx", cycle.density},
                       {"pieces", Json::array()}};
            for (const auto at : cycle.constraints) {
                auto constraint = constraintJson(graph, result.constraints[std::size_t(at)]);
                constraint["index"] = at;
                value["constraints"].push_back(std::move(constraint));
            }
            for (const auto& piece : cycle.pieces) value["pieces"].push_back(pieceJson(graph, piece));
            cycles.push_back(std::move(value));
        }
        summary["cycles"] = cycles;
        summary["cycle_search"] = Json{{"sign_relations", cycleReport.signs},
                                       {"direct_relations", cycleReport.direct},
                                       {"link_relations", cycleReport.links},
                                       {"searched_from", cycleReport.searched},
                                       {"cycles", cycleReport.cycles},
                                       {"gave_up", cycleReport.truncated},
                                       {"goal", goal},
                                       {"max_hops", cycleOptions.maxHops},
                                       {"seconds", cycleReport.seconds}};
    }

    if (normals) {
        Json rows = Json::array();
        for (const auto& flip : flips) {
            const auto& constraint = result.constraints[std::size_t(flip.constraint)];
            rows.push_back({{"fiber", graph.fibers[std::size_t(flip.fiber)].uuid},
                            {"other", graph.fibers[std::size_t(flip.other)].uuid},
                            {"link", graph.links[std::size_t(constraint.link)].uuid},
                            {"arc", flip.arc},
                            {"agreeing_links", flip.agreeing},
                            {"disagreeing_links", flip.disagreeing},
                            {"bracketed", flip.bracketed},
                            {"arc_from", flip.piece.arcFrom},
                            {"arc_to", flip.piece.arcTo},
                            {"control_from", flip.piece.controlFrom},
                            {"control_to", flip.piece.controlTo}});
        }
        Json suspectRows = Json::array();
        for (const auto& suspect : stretches)
            suspectRows.push_back({{"fiber", graph.fibers[std::size_t(suspect.fiber)].uuid},
                                   {"other", graph.fibers[std::size_t(suspect.other)].uuid},
                                   {"arc", suspect.arc},
                                   {"cost", suspect.cost},
                                   {"violations", suspect.violations},
                                   {"crossings", suspect.crossings},
                                   {"arc_from", suspect.piece.arcFrom},
                                   {"arc_to", suspect.piece.arcTo},
                                   {"control_from", suspect.piece.controlFrom},
                                   {"control_to", suspect.piece.controlTo}});
        summary["stretches"] = Json{{"violations", stretchReport.violations},
                                        {"without_crossing", stretchReport.withoutCrossing},
                                        {"suspects", std::move(suspectRows)}};
        summary["normal_flips"] = Json{{"links_checked", flipReport.checked},
                                       {"agreed", flipReport.agreed},
                                       {"disagreed", flipReport.disagreed},
                                       {"undetermined", flipReport.undetermined},
                                       {"opposed_normals", flipReport.opposed},
                                       {"suspects", std::move(rows)}};
    }
    // The approval layers the run read, as arc ranges of their fibers.
    {
        Json rows = Json::array();
        for (std::size_t i = 0; i < graph.fibers.size(); ++i) {
            const auto& approval = graph.fibers[i].approval;
            const auto add = [&](const ScaffoldApproval::Ranges& ranges, const char* aspect, const char* state) {
                for (const auto& [from, to] : ranges)
                    rows.push_back({{"fiber", graph.fibers[i].uuid}, {"aspect", aspect}, {"state", state},
                                    {"arc_from", geometry.arcAtLineIndex(i, from)},
                                    {"arc_to", geometry.arcAtLineIndex(i, to)}});
            };
            add(approval.approvedGeometry, "geometry", "approved");
            add(approval.approvedNormals, "normals", "approved");
            add(approval.brokenGeometry, "geometry", "broken");
            add(approval.brokenNormals, "normals", "broken");
        }
        summary["approval_stretches"] = std::move(rows);
    }
    const double reportSeconds = seconds(reportStarted) - persistSeconds;
    const auto filesStarted = Clock::now();
    // crossings_output: every measured crossing as measured (no calibration) with its identity, signed order
    // and transport, every constraint of the solve, and the fibers' resampled lines the arcs run along - what
    // a calibration of the separations is fitted on and a classifier of them reads.
    if (cfg.contains("crossings_output") && measure) {
        const auto readouts = scaffoldEventReadouts(graph, geometry, events, signs.sign, *measuredOptions);
        Json rows = Json::array();
        const auto family = [&](std::int64_t f) { return graph.fibers[std::size_t(f)].family == ScaffoldFamily::Horizontal ? 0 : 1; };
        for (std::size_t i = 0; i < events.size(); ++i) {
            const auto& event = events[i];
            if (!readouts[i].states) continue;
            rows.push_back(crossingRow(i, event, readouts[i], graph.fibers[std::size_t(event.a)].uuid, family(event.a),
                                       graph.fibers[std::size_t(event.b)].uuid, family(event.b)));
        }
        Json constraints = Json::array();
        for (const auto& constraint : result.constraints)
            constraints.push_back({{"kind", scaffoldConstraintKindName(constraint.kind)},
                                   {"a", graph.fibers[std::size_t(constraint.a)].uuid},
                                   {"b", graph.fibers[std::size_t(constraint.b)].uuid}, {"target", constraint.target},
                                   {"step", constraint.step}, {"weight", constraint.weight}, {"event", constraint.event},
                                   {"link", constraint.link}});
        writeJson(cfg.at("crossings_output").get<std::string>(),
                  Json{{"crossings", std::move(rows)}, {"constraints", std::move(constraints)},
                       {"fibers", scaffoldFiberLines(graph, geometry)}});
    }
    if (cfg.contains("windings_output")) {
        Json windings{{"ids", Json::array()}, {"family", Json::array()}, {"selected_winding", Json::array()},
                      {"component", Json::array()}};
        if (measure) windings["normal_sign"] = Json::array();
        for (std::size_t i = 0; i < graph.fibers.size(); ++i) {
            windings["ids"].push_back(graph.fibers[i].uuid);
            windings["family"].push_back(int(graph.fibers[i].family));
            windings["selected_winding"].push_back(result.winding[i]);
            windings["component"].push_back(result.component[i]);
            if (measure) windings["normal_sign"].push_back(signs.sign[i]);
        }
        writeJson(cfg.at("windings_output").get<std::string>(), windings);
    }
    // constraints_output: the relations the solve was asked to satisfy, as columns - the two
    // fibers (indices into `ids`, the order of windings_output), the arc of each at the relation,
    // its kind, the whole-fiber step it asserts, its weight and the measured separation in turns
    // (null where none was measured), and the point of each fiber there in voxels.
    if (cfg.contains("constraints_output")) {
        Json ids = Json::array(), a = Json::array(), b = Json::array(), arcA = Json::array(), arcB = Json::array(),
             kind = Json::array(), target = Json::array(), weight = Json::array(), distance = Json::array(),
             event = Json::array(), link = Json::array(), pointA = Json::array(), pointB = Json::array();
        const auto pointAt = [&](const std::int64_t fiber, const double arc) {
            const auto point = geometry.packed().sample(fiber, arc).point;
            return Json::array({point[0], point[1], point[2]});
        };
        for (const auto& fiber : graph.fibers) ids.push_back(fiber.uuid);
        for (const auto& constraint : result.constraints) {
            a.push_back(constraint.a);
            b.push_back(constraint.b);
            arcA.push_back(constraint.arcA);
            arcB.push_back(constraint.arcB);
            kind.push_back(vc::fiber_graph::scaffoldConstraintKindName(constraint.kind));
            target.push_back(constraint.target);
            weight.push_back(constraint.weight);
            distance.push_back(std::isfinite(constraint.windingDistance) ? Json(constraint.windingDistance) : Json());
            event.push_back(constraint.event);
            link.push_back(constraint.link);
            pointA.push_back(pointAt(constraint.a, constraint.arcA));
            pointB.push_back(pointAt(constraint.b, constraint.arcB));
        }
        writeJson(cfg.at("constraints_output").get<std::string>(),
                  Json{{"ids", std::move(ids)}, {"a", std::move(a)}, {"b", std::move(b)},
                       {"arc_a_vx", std::move(arcA)}, {"arc_b_vx", std::move(arcB)}, {"kind", std::move(kind)},
                       {"target", std::move(target)}, {"weight", std::move(weight)},
                       {"winding_distance", std::move(distance)}, {"event", std::move(event)},
                       {"point_a_vx", std::move(pointA)}, {"point_b_vx", std::move(pointB)},
                       {"link", std::move(link)}});
    }
    // strips_output: every fiber as its own OBJ, a thin strip lying in the sheet with the fiber's
    // signed normal as vertex normal (`vn`) and as the side its faces front. The normal is the
    // solved gauge normal times the whole-fiber sign - the inward normal; a fiber the sign solve
    // left undecided (sign 0) keeps its gauge and says so in the file's header. `directory` takes
    // the files (<family>_w<winding>_<uuid>.obj), `width_vx` the strip's width, `step_vx` the arc
    // between two cross-sections. Beside each goes <...>_normals.obj, the same normals as
    // geometry for viewers that do not draw vertex normals: a spike `normal_length_vx` long
    // standing on the fiber every `normal_spacing_vx` of arc, flat in the plane of the fiber's
    // direction and the normal, both windings so that it shows from either side.
    // The strip carries texture coordinates (u along the fiber, v across it) and names
    // <...>.jpg as its texture through <...>.mtl. `tifxyz` also writes the strip as a tifxyz
    // surface, <...>.tifxyz, one grid row per `step_vx` across and one column per cross-section:
    // rendered with vc_render_tifxyz it is that texture (row 0 is the image's top, v = 1).
    if (cfg.contains("strips_output")) {
        if (!normals) throw std::invalid_argument("strips_output needs constraints.enabled: it writes the run's normals");
        const auto& section = cfg.at("strips_output");
        const std::filesystem::path directory = section.at("directory").get<std::string>();
        const double width = section.value("width_vx", 24.0), step = section.value("step_vx", 16.0);
        const double spikeLength = section.value("normal_length_vx", 160.0);
        const double spikeSpacing = section.value("normal_spacing_vx", 64.0);
        if (!(width > 0) || !(step > 0) || !(spikeLength > 0) || !(spikeSpacing > 0))
            throw std::invalid_argument("strips_output: widths, lengths and spacings must be positive");
        const bool tifxyz = section.value("tifxyz", false);
        const auto rows = std::max<std::size_t>(2, std::size_t(std::llround(width / step)) + 1);
        const auto spikeEvery = std::max<std::size_t>(1, std::size_t(std::llround(spikeSpacing / step)));
        std::filesystem::create_directories(directory);
        using Point = vc::geometry::Point;
        const auto unit = [](Point v) {
            const double n = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            return n > 0 ? Point{v[0] / n, v[1] / n, v[2] / n} : Point{0, 0, 0};
        };
        for (std::size_t i = 0; i < graph.fibers.size(); ++i) {
            const double length = geometry.arcLength(i);
            if (!normals->solved(i) || !(length > 0)) continue;
            const double sign = signs.sign[i] < 0 ? -1.0 : 1.0;
            const auto sections = std::max<std::size_t>(2, std::size_t(std::ceil(length / step)) + 1);
            const auto stem = std::format("{}_w{:03d}_{}", graph.fibers[i].family == ScaffoldFamily::Horizontal ? "h" : "v",
                                          result.winding[i], graph.fibers[i].uuid);
            std::ofstream out(directory / (stem + ".obj")), spikes(directory / (stem + "_normals.obj"));
            std::size_t spikeCount = 0;
            std::ofstream(directory / (stem + ".mtl")) << "newmtl strip\nKa 1 1 1\nKd 1 1 1\nmap_Kd " << stem << ".jpg\n";
            out << "mtllib " << stem << ".mtl\nusemtl strip\n";
            cv::Mat_<cv::Vec3f> grid(tifxyz ? int(rows) : 0, tifxyz ? int(sections) : 0);
            out << "# fiber " << graph.fibers[i].uuid << " family " << int(graph.fibers[i].family) << " winding "
                << result.winding[i] << " component " << result.component[i] << " normal_sign " << signs.sign[i]
                << (signs.sign[i] == 0 ? " (undecided: gauge normal)" : " (inward normal)") << " radial_agreement "
                << normals->radialAgreement()[i] << "\n";
            {
                const auto start = geometry.packed().sample(std::int64_t(i), 0.).point;
                const auto relative = geometry.seam().relative(start);
                out << "# umbilicus at the first point's height: " << start[0] - relative[0] << ' ' << start[1] - relative[1] << "\n";
            }
            std::vector<Point> normalAt(sections);
            for (std::size_t k = 0; k < sections; ++k) {
                const double arc = length * double(k) / double(sections - 1);
                const auto at = geometry.packed().sample(std::int64_t(i), arc).point;
                const auto ahead = geometry.packed().sample(std::int64_t(i), std::min(length, arc + 0.5 * step)).point;
                const auto behind = geometry.packed().sample(std::int64_t(i), std::max(0.0, arc - 0.5 * step)).point;
                const Point tangent = unit({ahead[0] - behind[0], ahead[1] - behind[1], ahead[2] - behind[2]});
                const auto gauge = normals->at(i, arc);
                const Point normal = gauge ? unit({sign * (*gauge)[0], sign * (*gauge)[1], sign * (*gauge)[2]}) : Point{0, 0, 0};
                const Point across = unit({tangent[1] * normal[2] - tangent[2] * normal[1],
                                           tangent[2] * normal[0] - tangent[0] * normal[2],
                                           tangent[0] * normal[1] - tangent[1] * normal[0]});
                for (const double side : {-0.5, 0.5})
                    out << "v " << at[0] + side * width * across[0] << ' ' << at[1] + side * width * across[1] << ' '
                        << at[2] + side * width * across[2] << "\n";
                normalAt[k] = normal;
                for (int r = 0; r < grid.rows; ++r) {
                    const double side = double(r) / double(rows - 1) - 0.5;
                    grid(r, int(k)) = cv::Vec3f(float(at[0] + side * width * across[0]), float(at[1] + side * width * across[1]),
                                                float(at[2] + side * width * across[2]));
                }
                if (k % spikeEvery == 0) {
                    const double half = 0.2 * spikeSpacing;
                    for (const double along : {-half, half})
                        spikes << "v " << at[0] + along * tangent[0] << ' ' << at[1] + along * tangent[1] << ' '
                               << at[2] + along * tangent[2] << "\n";
                    spikes << "v " << at[0] + spikeLength * normal[0] << ' ' << at[1] + spikeLength * normal[1] << ' '
                           << at[2] + spikeLength * normal[2] << "\n";
                    ++spikeCount;
                }
            }
            for (std::size_t k = 0; k < spikeCount; ++k)
                spikes << "f " << 3 * k + 1 << ' ' << 3 * k + 2 << ' ' << 3 * k + 3 << "\nf " << 3 * k + 2 << ' ' << 3 * k + 1
                       << ' ' << 3 * k + 3 << "\n";
            for (std::size_t k = 0; k < sections; ++k)
                // The render has one grid cell per row and column, the last ones included.
                for (const double v : {1.0, 1.0 / double(rows)}) out << "vt " << double(k) / double(sections) << ' ' << v << "\n";
            if (tifxyz) {
                const float perVoxel = float(double(sections - 1) / length);
                QuadSurface(grid, cv::Vec2f(perVoxel, float(double(rows - 1) / width))).save(directory / (stem + ".tifxyz"), true);
            }
            for (const auto& normal : normalAt) out << "vn " << normal[0] << ' ' << normal[1] << ' ' << normal[2] << "\n";
            // Counter-clockwise seen from the normal's side: across = tangent x normal, so
            // (left, right, next right) turns about +normal.
            for (std::size_t k = 0; k + 1 < sections; ++k) {
                const std::size_t l0 = 2 * k + 1, r0 = l0 + 1, l1 = l0 + 2, r1 = l0 + 3, n0 = k + 1, n1 = k + 2;
                out << "f " << l0 << '/' << l0 << '/' << n0 << ' ' << l1 << '/' << l1 << '/' << n1 << ' ' << r1 << '/' << r1 << '/'
                    << n1 << "\n";
                out << "f " << l0 << '/' << l0 << '/' << n0 << ' ' << r1 << '/' << r1 << '/' << n1 << ' ' << r0 << '/' << r0 << '/'
                    << n0 << "\n";
            }
        }
    }
    // uv: the fixed-winding UV layout of the solve (ScaffoldUv.hpp, FiberUvSolve.hpp) - every fiber
    // of the largest component as a straight segment on the unrolled sheet, at the windings just
    // solved. `output` takes the anchors, the widths and every crossing's mismatch.
    if (cfg.contains("uv")) {
        const auto& section = cfg.at("uv");
        vc::fiber_tracer::FiberUvOptions options;
        options.backend = vc::fiber_tracer::parseFiberUvBackend(section.value("backend", std::string("ceres")));
        options.linearSolver = vc::fiber_tracer::parseCeresLinearSolver(
            section.value("ceres_linear_solver", std::string("sparse_normal_cholesky")));
        options.distanceWeight = section.value("distance_weight", options.distanceWeight);
        options.metricWeight = section.value("metric_weight", options.metricWeight);
        options.verticalScale = section.value("vertical_scale", options.verticalScale);
        options.meetingWeight = section.value("meeting_weight", options.meetingWeight);
        options.meetingScale = section.value("meeting_scale", options.meetingScale);
        options.priorWeight = section.value("prior_weight", options.priorWeight);
        options.verticalPriorWeight = section.value("vertical_prior_weight", options.verticalPriorWeight);
        options.widthSmooth = section.value("width_smooth", options.widthSmooth);
        options.rotation = section.value("rotation", options.rotation);
        options.rotationWeight = section.value("rotation_weight", options.rotationWeight);
        options.supportSpacing = section.value("support_spacing_vx", options.supportSpacing);
        options.stretch = section.value("stretch", options.stretch);
        options.stretchWeight = section.value("stretch_weight", options.stretchWeight);
        options.iterations = section.value("iterations", options.iterations);
        options.tolerance = section.value("tolerance", options.tolerance);
        options.cgIterations = section.value("cg_iterations", options.cgIterations);
        options.cgTolerance = section.value("cg_tolerance", options.cgTolerance);
        options.threads = section.value("threads", 1);
        const auto prepareStarted = Clock::now();
        const auto distanceRule = section.value("winding_distance_weight", std::string("none"));
        if (distanceRule != "inverse_square" && distanceRule != "none")
            throw std::invalid_argument("uv.winding_distance_weight must be inverse_square or none");
        const auto repeatedRule = section.value("repeated_crossings", std::string("each"));
        if (repeatedRule != "each" && repeatedRule != "exclude" && repeatedRule != "range")
            throw std::invalid_argument("uv.repeated_crossings must be each, exclude or range");
        const auto input = vc::fiber_graph::prepareScaffoldUv(graph, geometry, result, section.value("prior_spacing", 1000.0),
                                                              std::size_t(std::max(1, options.threads)),
                                                              distanceRule == "inverse_square",
                                                              repeatedRule == "exclude"  ? vc::fiber_graph::RepeatedCrossings::Excluded
                                                              : repeatedRule == "range" ? vc::fiber_graph::RepeatedCrossings::Range
                                                                                        : vc::fiber_graph::RepeatedCrossings::Each);
        const double prepareSeconds = seconds(prepareStarted);
        const auto solved = vc::fiber_tracer::solveFiberUv(input.problem, options);
        const auto terms = [](const vc::fiber_tracer::FiberUvTerms& value) {
            return Json{{"winding", value.winding}, {"vertical", value.vertical}, {"meeting", value.meeting},
                        {"phase_prior", value.phasePrior}, {"vertical_prior", value.verticalPrior},
                        {"width_smooth", value.widthSmooth}, {"rotation", value.rotation},
                        {"stretch", value.stretch},
                        {"total", value.total()}};
        };
        Json ids = Json::array(), constraints = Json::array();
        for (const auto fiber : input.fibers) ids.push_back(graph.fibers[std::size_t(fiber)].uuid);
        Json uv{{"backend", vc::fiber_tracer::fiberUvBackendName(options.backend)},
                {"prepare_seconds", prepareSeconds}, {"solve_seconds", solved.seconds},
                {"evaluation_seconds", solved.evaluationSeconds}, {"linear_seconds", solved.linearSeconds},
                {"iterations", solved.iterations}, {"linear_iterations", solved.linearIterations},
                {"converged", solved.converged}, {"stop", solved.stop},
                {"initial", terms(solved.initial)}, {"final", terms(solved.final)},
                {"winding_shift", input.windingShift}, {"solve_crossings", input.crossings},
                {"same_winding_crossings", input.sameWinding},
                {"fibers", Json{{"ids", std::move(ids)}, {"family", input.problem.family}, {"direction", input.direction},
                                {"winding", input.problem.winding}, {"u_vx", solved.u}, {"v_vx", solved.v},
                                {"rotation_rad", solved.rotation}, {"support_arc_vx", solved.supportArc},
                                {"support_across_vx", solved.supportAcross}, {"support_stretch", solved.supportStretch},
                                {"line_arc_vx", solved.lineArc}, {"line_u_vx", solved.lineU},
                                {"line_v_vx", solved.lineV}}},
                {"supported_fibers", solved.supportedFibers},
                {"widths_vx", solved.widths},
                {"crossings", Json{{"a", input.problem.a}, {"b", input.problem.b}, {"arc_a_vx", input.problem.arcA},
                                   {"arc_b_vx", input.problem.arcB}, {"parallel", input.problem.parallel},
                                   {"target", input.problem.target}, {"constraint", input.constraints},
                                   {"weight", input.problem.weight}, {"repeated", input.repeated}, {"group", input.problem.group},
                                   {"du_vx", solved.eventU}, {"dv_vx", solved.eventV},
                                   {"u_a_vx", solved.eventAtU}, {"v_a_vx", solved.eventAtV},
                                   {"winding_residual", solved.eventWinding}}}};
        summary["uv"] = Json{{"backend", uv["backend"]}, {"fibers", input.fibers.size()},
                             {"crossings", input.problem.a.size()}, {"same_winding_crossings", input.sameWinding},
                             {"prepare_seconds", prepareSeconds}, {"solve_seconds", solved.seconds},
                             {"iterations", solved.iterations}, {"converged", solved.converged},
                             {"initial", uv["initial"]}, {"final", uv["final"]}};
        if (section.contains("output")) writeJson(section.at("output").get<std::string>(), uv);
    }
    // crossing_planes: the crossing of every constraint of two perpendicular fibers found again by
    // a plane per fiber (CrossingPlanes.hpp), started at the constraint's two arcs. `output` takes
    // columns in the order of constraints_output (null for parallel pairs, continuations and
    // enclosures).
    if (cfg.contains("crossing_planes")) {
        const auto& section = cfg.at("crossing_planes");
        vc::fiber_graph::CrossingPlaneOptions options;
        options.sigma = section.value("sigma_vx", options.sigma);
        options.spacing = section.value("spacing_vx", options.spacing);
        options.directionScale = section.value("direction_scale_vx", options.directionScale);
        options.iterations = section.value("iterations", options.iterations);
        options.tolerance = section.value("tolerance_vx", options.tolerance);
        const auto triple = [](const vc::geometry::Point& p) { return Json::array({p[0], p[1], p[2]}); };
        Json arcA = Json::array(), arcB = Json::array(), pointA = Json::array(), pointB = Json::array(),
             normalA = Json::array(), normalB = Json::array(), centreA = Json::array(), centreB = Json::array(),
             sheet = Json::array(), gap = Json::array(), lateral = Json::array(), angle = Json::array(),
             residualA = Json::array(), residualB = Json::array(), rounds = Json::array(), converged = Json::array(),
             missA = Json::array(), missB = Json::array(),
             failure = Json::array();
        for (const auto& constraint : result.constraints) {
            using Kind = vc::fiber_graph::ScaffoldConstraintKind;
            if (constraint.kind == Kind::Parallel || constraint.kind == Kind::Continuation ||
                constraint.kind == Kind::Enclosure) {
                for (auto* column : {&arcA, &arcB, &pointA, &pointB, &normalA, &normalB, &centreA, &centreB, &sheet, &gap,
                                     &lateral, &angle, &residualA, &residualB, &rounds, &converged, &failure, &missA, &missB})
                    column->push_back(Json());
                continue;
            }
            const auto a = std::size_t(constraint.a), b = std::size_t(constraint.b);
            const auto found = vc::fiber_graph::crossingByFiberPlanes(
                vc::fiber_graph::scaffoldCrossingLine(graph, geometry, a),
                vc::fiber_graph::scaffoldCrossingLine(graph, geometry, b), constraint.arcA, constraint.arcB, options);
            arcA.push_back(found.arcA);
            arcB.push_back(found.arcB);
            pointA.push_back(triple(found.pointA));
            pointB.push_back(triple(found.pointB));
            normalA.push_back(triple(found.normalA));
            normalB.push_back(triple(found.normalB));
            centreA.push_back(triple(found.centreA));
            centreB.push_back(triple(found.centreB));
            sheet.push_back(triple(found.sheetNormal));
            gap.push_back(found.gap);
            lateral.push_back(found.lateral);
            angle.push_back(found.planeAngle);
            residualA.push_back(found.residualA);
            residualB.push_back(found.residualB);
            missA.push_back(found.missA);
            missB.push_back(found.missB);
            rounds.push_back(found.iterations);
            converged.push_back(found.converged);
            failure.push_back(found.failure);
        }
        writeJson(section.at("output").get<std::string>(),
                  Json{{"sigma_vx", options.sigma}, {"spacing_vx", options.spacing},
                       {"direction_scale_vx", options.directionScale},
                       {"arc_a_vx", std::move(arcA)}, {"arc_b_vx", std::move(arcB)},
                       {"point_a_vx", std::move(pointA)}, {"point_b_vx", std::move(pointB)},
                       {"normal_a", std::move(normalA)}, {"normal_b", std::move(normalB)},
                       {"centre_a_vx", std::move(centreA)}, {"centre_b_vx", std::move(centreB)},
                       {"sheet_normal", std::move(sheet)}, {"gap_vx", std::move(gap)}, {"lateral_vx", std::move(lateral)},
                       {"plane_angle_deg", std::move(angle)}, {"residual_a_vx", std::move(residualA)},
                       {"residual_b_vx", std::move(residualB)}, {"miss_a_vx", std::move(missA)},
                       {"miss_b_vx", std::move(missB)}, {"iterations", std::move(rounds)},
                       {"converged", std::move(converged)}, {"failure", std::move(failure)}});
    }
    // layout_output: the map of the solve as the fiber map lays it out - per fiber part its line
    // sampled every `layout_spacing_vx` (default 64) as u = winding + turns along the fiber + the
    // fraction of a turn around the umbilicus, v = height; `xyz` has the samples' points in voxels.
    if (cfg.contains("layout_output")) {
        const double spacing = cfg.value("layout_spacing_vx", 64.0);
        if (!(spacing > 0)) throw std::invalid_argument("layout_spacing_vx must be positive");
        Json rows = Json::array();
        for (std::size_t i = 0; i < graph.fibers.size(); ++i) {
            const double length = geometry.arcLength(i);
            // The fiber's parts, or the whole fiber with its one winding.
            std::vector<vc::fiber_graph::ScaffoldSolveResult::Part> parts;
            for (const auto& part : result.parts)
                if (part.fiber == std::int64_t(i)) parts.push_back(part);
            if (parts.empty())
                parts.push_back({std::int64_t(i), 0., length, result.winding[i], result.component[i], true, false});
            for (const auto& part : parts) {
                Json u = Json::array(), v = Json::array(), xyz = Json::array();
                for (double arc = part.arcFrom;; arc += spacing) {
                    const auto sample = geometry.packed().sample(std::int64_t(i), std::min(arc, part.arcTo));
                    u.push_back(double(part.winding + sample.turn) + geometry.seam().windingPhase(sample.point));
                    v.push_back(sample.point[2]);
                    xyz.push_back(Json::array({sample.point[0], sample.point[1], sample.point[2]}));
                    if (arc >= part.arcTo) break;
                }
                rows.push_back(Json{{"fiber", graph.fibers[i].uuid}, {"family", int(graph.fibers[i].family)},
                                    {"component", part.component}, {"winding", part.winding},
                                    {"arc_from", part.arcFrom}, {"arc_to", part.arcTo},
                                    {"u", std::move(u)}, {"v", std::move(v)}, {"xyz", std::move(xyz)}});
            }
        }
        writeJson(cfg.at("layout_output").get<std::string>(), Json{{"parts", std::move(rows)}});
    }
    summary["timings"]["normal_flips_seconds"] = flipSeconds;
    summary["timings"]["stretches_seconds"] = stretchSeconds;
    summary["timings"]["report_seconds"] = reportSeconds;
    summary["timings"]["extra_outputs_seconds"] = seconds(filesStarted);
    summary["timings"]["persist_seconds"] = persistSeconds;
    summary["timings"]["total_seconds"] = seconds(readStarted);
    if (cfg.contains("output")) writeJson(cfg.at("output").get<std::string>(), summary);

    Json line = summary;
    line.erase("residuals");
    line.erase("pieces");
    line.erase("cycles");
    std::cout << line.dump() << '\n';
    return 0;
}

}  // namespace

int main(const int argc, const char* const* argv)
{
    if (argc != 2) {
        std::cerr << "usage: vc_scaffold_solve <config.json>\n";
        return 2;
    }
    try {
        return run(argv[1]);
    } catch (const std::exception& error) {
        std::cerr << "vc_scaffold_solve: " << error.what() << '\n';
        return 1;
    }
}
