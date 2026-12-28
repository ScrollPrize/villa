#include "vc/fiber_graph/ScaffoldConstraints.hpp"

#include "vc/fiber_graph/ScaffoldCache.hpp"
#include "vc_object_store/Uuid.hpp"

#include "vc_object_store/geometry/FiberWindingGraph.hpp"

#include <atomic>
#include <thread>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <cstdio>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>

namespace vc::fiber_graph {
namespace {

geometry::Point pointOf(const cv::Vec3d& value) { return {value[0], value[1], value[2]}; }

double length(const geometry::Point& value)
{
    return std::sqrt(value[0] * value[0] + value[1] * value[1] + value[2] * value[2]);
}

std::int64_t familyIndex(ScaffoldFamily family) { return std::int64_t(family); }

} // namespace

namespace {
// Each perpendicular crossing followed through its two fibers' normal
// surfaces. Computed on every run: the findings depend on the run's normals,
// not only on the geometry the cache keys the crossings by.
void crossingFindings(const ScaffoldGraph& graph, const ScaffoldGeometry& geometry,
                      const std::function<std::optional<geometry::Point>(std::size_t, double)>& normalOf,
                      const ScaffoldEventOptions& options, std::vector<ScaffoldEvent>& events,
                      ScaffoldEventReport& report)
{
    if (!options.crossingFindings) return;
    if (!(options.crossingSampleSpacing > 0))
        throw std::invalid_argument("scaffold constraints: the crossing sample spacing must be positive");
    const auto asks = [](const ScaffoldEvent& event) {
        return !event.parallel && event.validA && event.validB && event.a != event.b;
    };
    // The crossings of one ordered pair of fibers share the intersection of
    // the two surfaces.
    std::vector<std::size_t> order;
    for (std::size_t i = 0; i < events.size(); ++i) {
        const auto& event = events[i];
        if (!asks(event)) continue;
        order.push_back(i);
    }
    std::sort(order.begin(), order.end(), [&](std::size_t x, std::size_t y) {
        return std::tuple(events[x].a, events[x].b, x) < std::tuple(events[y].a, events[y].b, y);
    });
    std::vector<std::pair<std::size_t, std::size_t>> pairs; // [first, end) in `order`
    for (std::size_t first = 0; first < order.size();) {
        std::size_t end = first + 1;
        while (end < order.size() && events[order[end]].a == events[order[first]].a &&
               events[order[end]].b == events[order[first]].b)
            ++end;
        pairs.emplace_back(first, end);
        first = end;
    }
    // The strip normals of every fiber in such a pair at a regular arc spacing.
    std::vector<std::vector<fiber_tracer::FiberStripSample>> samples(graph.fibers.size());
    std::vector<char> needed(graph.fibers.size(), 0);
    for (const auto index : order)
        needed[std::size_t(events[index].a)] = needed[std::size_t(events[index].b)] = 1;
    const auto threads = std::max<std::size_t>(1, options.workers ? options.workers : std::thread::hardware_concurrency());
    const auto parallel = [&](std::size_t count, const auto& body) {
        std::atomic<std::size_t> next{0};
        std::vector<std::thread> pool;
        const auto work = [&] { for (std::size_t i; (i = next.fetch_add(1)) < count;) body(i); };
        for (std::size_t t = 1; t < std::min(threads, count); ++t) pool.emplace_back(work);
        work();
        for (auto& thread : pool) thread.join();
    };
    parallel(graph.fibers.size(), [&](std::size_t fiber) {
        if (!needed[fiber]) return;
        const double length = geometry.arcLength(fiber);
        for (double arc = 0; arc <= length; arc += options.crossingSampleSpacing) {
            const auto normal = normalOf(fiber, arc);
            if (!normal) continue;
            const auto point = geometry.packed().sample(std::int64_t(fiber), arc).point;
            samples[fiber].push_back({arc, {point[0], point[1], point[2]}, {(*normal)[0], (*normal)[1], (*normal)[2]}, {0, 0, 0}});
        }
    });
    parallel(pairs.size(), [&](std::size_t pair) {
        const auto [first, end] = pairs[pair];
        std::vector<std::pair<double, double>> arcs;
        arcs.reserve(end - first);
        for (std::size_t k = first; k < end; ++k) arcs.emplace_back(events[order[k]].arcA, events[order[k]].arcB);
        const auto& head = events[order[first]];
        const auto findings = fiber_tracer::fiberCrossingFindings(
            samples[std::size_t(head.a)], samples[std::size_t(head.b)], arcs, options.crossingSurface,
            options.crossingFilter, options.crossingEncounterArcGap);
        for (std::size_t k = first; k < end; ++k) {
            events[order[k]].crossingFindings = findings[k - first].findings;
            events[order[k]].crossingAlternative = findings[k - first].alternative;
        }
    });
    report.crossingsAsked = report.crossingsWithFindings = 0;
    for (const auto& event : events) {
        if (!asks(event)) continue;
        ++report.crossingsAsked;
        report.crossingsWithFindings += (event.crossingFindings & ~geometry::crossing_finding::Matched) != 0;
    }
}
} // namespace

std::vector<ScaffoldEvent> scaffoldEvents(const ScaffoldGraph& graph, const ScaffoldGeometry& geometry,
                                          const ScaffoldNormals& normals, const ScaffoldEventOptions& options,
                                          const ScaffoldWindingDistances& distances, ScaffoldEventReport& report)
{
    if (!(options.resampleSpacing > 0) || !(options.maximumDistance > 0) || !(options.tangentWindow > 0) ||
        !(options.windingIntegrationStep > 0) || !std::isfinite(options.maximumWindingDistance))
        throw std::invalid_argument("scaffold constraints: invalid extraction geometry settings");
    if (options.measureWindingDistances && !distances)
        throw std::invalid_argument("scaffold constraints: measuring winding separations needs a winding sampler; "
                                    "bind a Lasagna normal dataset or turn the measurement off");
    report = ScaffoldEventReport{};
    const auto started = std::chrono::steady_clock::now();
    if (options.normalAt && (options.cache || options.sink))
        throw std::invalid_argument("scaffold constraints: events with their own normal source are not cached");
    if (options.crossQueryPrefix >= graph.fibers.size() && options.crossQueryPrefix)
        throw std::invalid_argument("scaffold constraints: the cross query prefix leaves no fibers to search against");
    const auto normalOf = [&](std::size_t fiber, double arc) {
        return options.normalAt ? options.normalAt(fiber, arc) : normals.at(fiber, arc);
    };

    std::vector<fiber_tracer::FiberletCropTraceLine> lines(graph.fibers.size());
    for (std::size_t i = 0; i < graph.fibers.size(); ++i) {
        const auto& fiber = graph.fibers[i];
        auto& line = lines[i];
        line.pointsBaseXYZ.reserve(std::size_t(fiber.pointCount));
        for (std::int64_t j = 0; j < fiber.pointCount; ++j) {
            const auto at = std::size_t(3 * (fiber.pointFirst + j));
            line.pointsBaseXYZ.emplace_back(graph.linePoints[at], graph.linePoints[at + 1], graph.linePoints[at + 2]);
        }
        if (line.pointsBaseXYZ.size() < 2) ++report.shortLines;
    }
    report.lines = std::int64_t(lines.size());

    fiber_tracer::FiberTraceConstraintConfig config;
    // The annotation's own polylines are the pieces, never split. The two
    // ways of saying so differ in endpoint certification and the extractor
    // refuses them together: `localKeepWholeFibers` certifies a crossing
    // against the trace's endpoint support (the automatic extraction's own
    // mode), `preserveInputLinesAsPieces` relaxes that, which a hand-drawn
    // fiber may need because it ends where the annotator stopped.
    config.localEvents = true;
    if (options.relaxEndpointCertification) config.preserveInputLinesAsPieces = true;
    else config.localKeepWholeFibers = true;
    // The automatic extraction's own choice: geometry decides a relation,
    // the measured separation never certifies it.
    config.certifyWinding = false;
    config.resampleSpacingBaseVoxels = options.resampleSpacing;
    config.maximumDistanceBaseVoxels = options.maximumDistance;
    config.tangentWindowBaseVoxels = options.tangentWindow;
    config.measureWindingDistances = options.measureWindingDistances;
    config.windingIntegrationStepBaseVoxels = options.windingIntegrationStep;
    config.maximumWindingDistance = options.maximumWindingDistance;
    config.enforceMaximumWindingDistance = options.enforceMaximumWindingDistance;
    config.parallelThreads = options.workers;
    config.crossQueryPrefix = options.crossQueryPrefix;

    // The extraction reports its own phases (prepare, spatial_index, search,
    // candidate_order, score, deduplicate); each becomes a stage of the run,
    // so the dock shows where the minutes go, and the same monitor is what
    // the extraction asks whether to stop - which it does within a block
    // rather than at the end of the phase.
    fiber_tracer::FiberTraceConstraintProgressCallback progress;
    if (options.monitor) {
        auto* monitor = options.monitor;
        config.cancelled = [monitor]() { return monitor->cancelled(); };
        progress = [monitor, phase = std::make_shared<std::string>()](
                       const fiber_tracer::FiberTraceConstraintProgress& reported) {
            // A stage per phase: entering resets the count, so a phase is
            // entered when its name changes. Calls arrive from workers; the
            // monitor guards its own state.
            std::string name = "crossings: ";
            name += reported.phase;
            if (*phase != name) {
                *phase = name;
                monitor->enter(name, std::int64_t(reported.total));
            }
            monitor->report(std::int64_t(reported.completed), std::int64_t(reported.total));
        };
        options.monitor->enter("crossings");
        options.monitor->checkpoint();
    }
    // Reuse: every pair whose two fibers are unchanged and whose parameters
    // match is read from the cache, and the search is told to skip it. The
    // filter answers from the pair alone, so the search keeps its workers.
    const auto& normalRows = normals.cacheRows();
    const auto pairInputs = scaffoldCrossingInputs(options);
    // A pair is cached under the normals rows it was extracted with; a fiber
    // without one (never cached) makes its pairs uncacheable.
    const auto normalsRowOf = [&](std::size_t fiber) -> const std::string& {
        static const std::string none;
        return fiber < normalRows.size() ? normalRows[fiber] : none;
    };
    const auto versionOf = [&](std::size_t fiber) -> std::int64_t {
        const auto& version = graph.fibers[fiber].version;
        return version ? *version : 0;
    };
    std::map<std::pair<std::size_t, std::size_t>, std::vector<objects::FiberScaffoldCrossingRow>> reused;
    if (options.cache) {
        for (std::size_t a = 0; a < graph.fibers.size(); ++a) {
            if (versionOf(a) == 0) continue;
            for (std::size_t b = a + 1; b < graph.fibers.size(); ++b) {
                if (versionOf(b) == 0) continue;
                if (normalsRowOf(a).empty() || normalsRowOf(b).empty()) continue;
                const auto rows = options.cache->crossings(graph.fibers[a].uuid, versionOf(a), normalsRowOf(a),
                                                           graph.fibers[b].uuid, versionOf(b), normalsRowOf(b),
                                                           pairInputs);
                if (!rows) continue;
                reused.emplace(std::pair{a, b}, std::vector<objects::FiberScaffoldCrossingRow>(rows->begin(), rows->end()));
            }
        }
    }
    if (!reused.empty()) {
        config.parallelPairFilter = true;
        report.reusedPairs = std::int64_t(reused.size());
    }
    const fiber_tracer::FiberTraceConstraintTracePairFilter filter =
        reused.empty() ? fiber_tracer::FiberTraceConstraintTracePairFilter{}
                       : [&reused](std::size_t a, std::size_t b) {
                             return reused.find(a < b ? std::pair{a, b} : std::pair{b, a}) == reused.end();
                         };
    const auto extracted = [&] {
        try {
            return extractFiberTraceConstraints(lines, config, {}, distances, filter, nullptr, progress);
        } catch (const fiber_tracer::FiberTraceCancelled&) {
            throw ScaffoldCancelled();
        }
    }();
    if (options.monitor) options.monitor->checkpoint();
    report.resampledPoints = std::int64_t(extracted.resampledPoints);
    report.rejectedTangents = std::int64_t(extracted.rejectedTangents);
    report.rejectedWinding = std::int64_t(extracted.rejectedWinding);
    report.rejectedWindingCutoff = std::int64_t(extracted.rejectedWindingCutoff);

    // The events' arcs are the extractor's own arc grid; the normals and the
    // control points are looked up in the packed one. They must be the same
    // measure, or every lookup lands somewhere else on the fiber.
    for (const auto& piece : extracted.pieces) {
        if (piece.traceIndex >= graph.fibers.size()) throw std::runtime_error("scaffold constraints: unknown trace");
        const double packed = geometry.arcLength(piece.traceIndex);
        if (std::abs(piece.endArcBaseVoxels - packed) > 1e-6 * std::max(1., packed))
            throw std::runtime_error("scaffold constraints: the extracted arc grid of fiber " +
                                     graph.fibers[piece.traceIndex].uuid + " differs from the packed one (" +
                                     std::to_string(piece.endArcBaseVoxels) + " against " + std::to_string(packed) +
                                     " voxels)");
    }

    std::vector<ScaffoldEvent> events;
    events.reserve(extracted.constraints.size());
    // Per pair, in the pair's UUID order: what this run writes back.
    std::map<std::pair<std::size_t, std::size_t>, std::vector<ScaffoldEvent>> fresh;
    for (const auto& constraint : extracted.constraints) {
        if (constraint.pieceA >= extracted.pieces.size() || constraint.pieceB >= extracted.pieces.size())
            throw std::runtime_error("scaffold constraints: extracted event names an unknown piece");
        ScaffoldEvent event;
        // A crossing found now is a new one: it gets an identity of its own.
        event.crossing = objects::util::newUuid();
        event.a = std::int64_t(extracted.pieces[constraint.pieceA].traceIndex);
        event.b = std::int64_t(extracted.pieces[constraint.pieceB].traceIndex);
        event.arcA = constraint.arcABaseVoxels;
        event.arcB = constraint.arcBBaseVoxels;
        event.pointA = pointOf(constraint.pointABaseXYZ);
        event.pointB = pointOf(constraint.pointBBaseXYZ);
        event.parallelScore = constraint.parallelScore;
        event.perpendicularScore = constraint.perpendicularScore;
        event.closestDistance = constraint.closestDistanceBaseVoxels;
        // The pipeline's own verdict and its matching separation.
        event.parallel = constraint.parallelScore > constraint.perpendicularScore;
        event.distance = event.parallel ? constraint.parallelWindingDistance : constraint.windingDistance;
        const auto normalA = normalOf(std::size_t(event.a), event.arcA);
        const auto normalB = normalOf(std::size_t(event.b), event.arcB);
        event.validA = normalA.has_value();
        event.validB = normalB.has_value();
        if (normalA) event.normalA = *normalA;
        if (normalB) event.normalB = *normalB;
        const geometry::Point connector{event.pointB[0] - event.pointA[0], event.pointB[1] - event.pointA[1],
                                        event.pointB[2] - event.pointA[2]};
        event.validConnector = length(connector) > 0;
        if (!event.validA || !event.validB) ++report.withoutNormals;
        if (!std::isnan(event.distance)) ++report.withDistance;
        if (event.parallel) ++report.parallel; else ++report.perpendicular;
        // Written back per pair below, so the next run skips this pair.
        if (options.sink) {
            // Keyed by fiber index, smaller first: the order the pairs are
            // walked in when they are written.
            fresh[std::minmax(std::size_t(event.a), std::size_t(event.b))].push_back(event);
        }
        events.push_back(event);
    }
    // The cached pairs' events, filled in with the fibers' current normals
    // exactly as the fresh ones are: the pair digest covers those normals, so
    // a cached event is about the same geometry it was extracted from.
    for (const auto& [pair, rows] : reused) {
        for (const auto& row : rows) {
            const bool forward = graph.fibers[pair.first].uuid == row.fiberA;
            // Oriented as the extraction orients its events - the fiber of
            // the smaller index first - whichever way the row (UUID order)
            // happens to state the pair.
            ScaffoldEvent event;
            event.crossing = row.crossingUuid;
            event.a = std::int64_t(pair.first);
            event.b = std::int64_t(pair.second);
            event.arcA = forward ? row.arcA : row.arcB;
            event.arcB = forward ? row.arcB : row.arcA;
            const auto& rowPointA = forward ? row.pointA : row.pointB;
            const auto& rowPointB = forward ? row.pointB : row.pointA;
            event.pointA = {rowPointA[0], rowPointA[1], rowPointA[2]};
            event.pointB = {rowPointB[0], rowPointB[1], rowPointB[2]};
            event.parallelScore = row.parallelScore;
            event.perpendicularScore = row.perpendicularScore;
            event.parallel = row.parallel;
            event.distance = row.parallel ? row.parallelWindingDistance : row.windingDistance;
            const geometry::Point connector{event.pointB[0] - event.pointA[0], event.pointB[1] - event.pointA[1],
                                            event.pointB[2] - event.pointA[2]};
            event.closestDistance = length(connector);
            const auto normalA = normalOf(std::size_t(event.a), event.arcA);
            const auto normalB = normalOf(std::size_t(event.b), event.arcB);
            event.validA = normalA.has_value();
            event.validB = normalB.has_value();
            if (normalA) event.normalA = *normalA;
            if (normalB) event.normalB = *normalB;
            event.validConnector = event.closestDistance > 0;
            if (!event.validA || !event.validB) ++report.withoutNormals;
            if (!std::isnan(event.distance)) ++report.withDistance;
            if (event.parallel) ++report.parallel; else ++report.perpendicular;
            ++report.reusedEvents;
            events.push_back(event);
        }
    }
    // What this run extracted, per pair. A pair the search covered and found
    // nothing in is cached too, as the "no crossings" marker: an empty answer
    // is an answer, and re-extracting it every run is the cost this avoids.
    if (options.sink) {
        const auto rowOf = [&](std::size_t a, std::size_t b, std::int64_t index,
                               const ScaffoldEvent* event) {
            objects::FiberScaffoldCrossingRow row;
            const bool ordered = graph.fibers[a].uuid < graph.fibers[b].uuid;
            const auto first = ordered ? a : b, second = ordered ? b : a;
            row.fiberA = graph.fibers[first].uuid;
            row.fiberB = graph.fibers[second].uuid;
            row.versionA = versionOf(first);
            row.versionB = versionOf(second);
            row.inputs = pairInputs;
            row.normalsA = normalsRowOf(first);
            row.normalsB = normalsRowOf(second);
            row.eventIndex = index;
            if (event != nullptr) row.crossingUuid = event->crossing;
            row.author = options.sink->author;
            row.computedAt = options.sink->computedAt;
            if (event != nullptr) {
                const bool forward = std::size_t(event->a) == first;
                row.arcA = forward ? event->arcA : event->arcB;
                row.arcB = forward ? event->arcB : event->arcA;
                const auto& pointFirst = forward ? event->pointA : event->pointB;
                const auto& pointSecond = forward ? event->pointB : event->pointA;
                row.pointA = {pointFirst[0], pointFirst[1], pointFirst[2]};
                row.pointB = {pointSecond[0], pointSecond[1], pointSecond[2]};
                row.parallelScore = event->parallelScore;
                row.perpendicularScore = event->perpendicularScore;
                row.parallel = event->parallel;
                if (event->parallel) {
                    row.parallelWindingDistance = event->distance;
                    row.windingDistance = std::numeric_limits<double>::quiet_NaN();
                } else {
                    row.windingDistance = event->distance;
                    row.parallelWindingDistance = std::numeric_limits<double>::quiet_NaN();
                }
            }
            return row;
        };
        for (std::size_t a = 0; a < graph.fibers.size(); ++a) {
            if (versionOf(a) == 0) continue;
            for (std::size_t b = a + 1; b < graph.fibers.size(); ++b) {
                if (versionOf(b) == 0 || normalsRowOf(a).empty() || normalsRowOf(b).empty()) continue;
                if (reused.find({a, b}) != reused.end()) continue;  // already cached
                const auto found = fresh.find({a, b});
                if (found == fresh.end()) {
                    // Only pairs the extraction could have found something in
                    // are worth a marker: an H/V pair of this run's tags.
                    if (graph.fibers[a].family == graph.fibers[b].family) continue;
                    options.sink->crossings.push_back(rowOf(a, b, objects::kFiberScaffoldNoCrossings, nullptr));
                    ++report.cachedPairs;
                    continue;
                }
                std::int64_t index = 0;
                for (const auto& event : found->second)
                    options.sink->crossings.push_back(rowOf(a, b, index++, &event));
                ++report.cachedPairs;
            }
        }
    }
    // A gap span is a bridge, not fiber: no crossing on it, or closer to it
    // than a crossing needs fiber on both sides, is evidence. Applied after
    // the cache, which keeps what the geometry alone yields.
    std::erase_if(events, [&](const ScaffoldEvent& event) {
        const double support = event.parallel ? kScaffoldParallelSupport : kScaffoldPerpendicularSupport;
        if (!geometry.nearGap(std::size_t(event.a), event.arcA, support) &&
            !geometry.nearGap(std::size_t(event.b), event.arcB, support))
            return false;
        ++report.rejectedGap;
        return true;
    });
    crossingFindings(graph, geometry, normalOf, options, events, report);
    report.events = std::int64_t(events.size());
    report.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    return events;
}

ScaffoldSignResult scaffoldNormalSigns(const ScaffoldGraph& graph, const ScaffoldNormals& normals,
                                       std::span<const ScaffoldEvent> events, const ScaffoldSignOptions& options)
{
    const auto fibers = graph.fibers.size();
    if (normals.radialAgreement().size() != fibers || normals.fixedSigns().size() != fibers)
        throw std::invalid_argument("scaffold constraints: the normals cover a different fiber set");
    ScaffoldSignResult result;
    result.sign.assign(fibers, 1);
    result.source = normals.signSources();
    for (std::size_t i = 0; i < fibers; ++i)
        if (normals.fixedSigns()[i] != 0) {
            result.sign[i] = normals.fixedSigns()[i];
            ++result.fixed;
        }

    std::vector<fiber_tracer::FiberSignEvent> signEvents;
    signEvents.reserve(events.size());
    for (const auto& event : events) {
        if (event.parallel || !event.validA || !event.validB || event.a == event.b) continue;
        fiber_tracer::FiberSignEvent entry;
        entry.a = event.a;
        entry.b = event.b;
        entry.dot = std::clamp(event.normalA[0] * event.normalB[0] + event.normalA[1] * event.normalB[1] +
                                   event.normalA[2] * event.normalB[2],
                               -1., 1.);
        // No signs yet: the shared rule can only drop what decides none.
        if (options.crossingFilter &&
            !geometry::fiberCrossingUse(event.crossingFindings, event.crossingAlternative, entry.dot, 0).used) {
            ++result.crossingFiltered;
            continue;
        }
        entry.windingDistance = event.distance;
        signEvents.push_back(entry);
    }
    result.events = std::int64_t(signEvents.size());
    if (!options.solve || signEvents.empty()) {
        for (std::size_t i = 0; i < fibers; ++i)
            if (result.source[i] == ScaffoldSignSource::None) ++result.undecided;
        return result;
    }

    // The sign solve counts its own reweighting steps, and stops at one when
    // the run was taken back.
    fiber_tracer::FiberSignStepCallback onStep;
    if (options.monitor) {
        auto* monitor = options.monitor;
        monitor->enter("normal signs", std::int64_t(options.sign.iterations));
        monitor->checkpoint();
        onStep = [monitor](int step, int steps) {
            monitor->report(std::int64_t(step), std::int64_t(steps));
            return !monitor->cancelled();
        };
    }
    result.solve = fiber_tracer::solveFiberNormalSigns(normals.radialAgreement(), signEvents, options.sign,
                                                       normals.fixedSigns(), onStep);
    if (options.monitor) options.monitor->checkpoint();
    result.solved = true;
    std::vector<char> witnessed(fibers, 0);
    for (const auto& entry : signEvents) {
        witnessed[std::size_t(entry.a)] = 1;
        witnessed[std::size_t(entry.b)] = 1;
    }
    for (std::size_t i = 0; i < fibers; ++i) {
        if (!normals.solved(i)) {
            result.sign[i] = 1;
            ++result.undecided;
            continue;
        }
        const auto solved = std::int64_t(result.solve.sign[i]);
        if (normals.fixedSigns()[i] != 0) {
            if (solved != normals.fixedSigns()[i]) ++result.fixedDisagreements;
            continue;
        }
        if (!witnessed[i]) { ++result.undecided; continue; }
        result.sign[i] = solved;
        result.source[i] = ScaffoldSignSource::Crossings;
        ++result.decided;
        if (solved < 0) ++result.flipped;
    }
    return result;
}

namespace {
ScaffoldConstraint constraintOfArc(const geometry::winding_graph_detail::Arc& arc, const ScaffoldEvent& event,
                                   std::int64_t index, std::int64_t transport, ScaffoldConstraintKind kind)
{
    ScaffoldConstraint constraint;
    constraint.kind = kind;
    constraint.a = arc.a;
    constraint.b = arc.b;
    const bool forward = arc.a == event.a;
    constraint.arcA = forward ? event.arcA : event.arcB;
    constraint.arcB = forward ? event.arcB : event.arcA;
    constraint.target = arc.target;
    constraint.step = arc.target - (forward ? transport : -transport);
    constraint.weight = arc.weight;
    constraint.event = index;
    constraint.windingDistance = event.distance;
    return constraint;
}

geometry::WindingConstraintOptions sharedConstraintOptions(const ScaffoldMeasuredOptions& options)
{
    geometry::WindingConstraintOptions shared;
    shared.windingScale = options.windingScale;
    shared.perpendicularOffset = options.perpendicularOffset;
    shared.perpendicularWeight = options.perpendicularWeight;
    shared.parallelWeight = options.parallelWeight;
    shared.signWeight = options.signWeight;
    shared.crossingFilter = options.crossingFilter;
    shared.stepCosts = options.stepCosts;
    shared.fartherApartFactor = options.separations == ScaffoldSeparationMode::Split ? options.fartherApartFactor : 1.0;
    shared.calibrationVOutside = options.calibrationVOutside;
    shared.calibrationHOutside = options.calibrationHOutside;
    shared.calibrateFartherOnly = options.calibrateFartherOnly;
    shared.enclosures = options.enclosures && options.enclosureWeight > 0;
    // The crossing's evidence, exactly as the sign stage weights it.
    shared.dotWeightPower = options.crossingConfidence ? options.confidence.dotWeightPower : 0.;
    shared.dampByWindingDistance =
        options.crossingConfidence && options.confidence.distanceWeight == fiber_tracer::FiberSignDistanceWeight::InverseSquare;
    return shared;
}

// Whether a crossing states a relation at all; `report` counts why not.
bool eventStatesRelation(const ScaffoldGraph& graph, const ScaffoldEvent& event, ScaffoldMeasuredReport* report)
{
    if (event.a == event.b) { if (report) ++report->skippedSelf; return false; }
    if (!event.validA || !event.validB || !event.validConnector) { if (report) ++report->skippedInvalid; return false; }
    const auto familyA = graph.fibers[std::size_t(event.a)].family;
    const auto familyB = graph.fibers[std::size_t(event.b)].family;
    if (familyA == ScaffoldFamily::Untagged || familyB == ScaffoldFamily::Untagged) {
        if (report) ++report->skippedUntagged;
        return false;
    }
    if (event.parallel != (familyA == familyB)) { if (report) ++report->skippedFamilyMismatch; return false; }
    return true;
}

// The same per-crossing constraints the traced volume's winding stage builds
// (vc_object_store geometry/FiberWindingGraph.hpp), under the two whole-fiber
// normal signs given.
geometry::WindingEventConstraints eventConstraints(const ScaffoldGraph& graph, const ScaffoldGeometry& geometry,
                                                   const ScaffoldEvent& event, std::int64_t signA, std::int64_t signB,
                                                   const geometry::WindingConstraintOptions& shared)
{
    geometry::WindingEvent input;
    input.a = event.a;
    input.b = event.b;
    input.familyA = familyIndex(graph.fibers[std::size_t(event.a)].family);
    input.familyB = familyIndex(graph.fibers[std::size_t(event.b)].family);
    // The relation orders two fibers by the direction their winding falls in,
    // which is the signed normal's own: it points inward and the winding rises
    // outward.
    input.signA = signA;
    input.signB = signB;
    input.arcA = event.arcA;
    input.arcB = event.arcB;
    input.distance = event.distance;
    input.parallel = event.parallel;
    input.connector = {event.pointB[0] - event.pointA[0], event.pointB[1] - event.pointA[1],
                       event.pointB[2] - event.pointA[2]};
    input.normalA = event.normalA;
    input.normalB = event.normalB;
    input.crossingFindings = event.crossingFindings;
    input.crossingAlternative = event.crossingAlternative;
    input.farther = event.farther;
    return geometry::windingEventConstraints(geometry.packed(), input, shared);
}

// The constraints one crossing states on its own (its sign bound and its
// separation); an enclosure is a statement about a pair and is not among them.
void appendEventConstraints(std::vector<ScaffoldConstraint>& constraints, const geometry::WindingEventConstraints& built,
                            const ScaffoldEvent& event, std::int64_t index, const ScaffoldMeasuredOptions& options,
                            ScaffoldMeasuredReport* report)
{
    const auto& relation = built.relation;
    if (report && relation.withoutDistance) ++report->withoutDistance;
    if (built.hasSign) {
        const geometry::winding_graph_detail::Arc arc{built.sign.a, built.sign.b, built.sign.target, built.sign.weight};
        constraints.push_back(constraintOfArc(
            arc, event, index, relation.transport,
            built.sign.side > 0 ? ScaffoldConstraintKind::SignAtLeast : ScaffoldConstraintKind::SignAtMost));
        if (report) ++report->signConstraints;
    }
    for (const auto& bound : built.bounds) {
        const geometry::winding_graph_detail::Arc arc{bound.a, bound.b, bound.target, bound.weight};
        constraints.push_back(constraintOfArc(
            arc, event, index, relation.transport,
            bound.side > 0 ? ScaffoldConstraintKind::SignAtLeast : ScaffoldConstraintKind::SignAtMost));
    }
    if (!relation.usable) return;
    const auto kind = event.parallel ? ScaffoldConstraintKind::Parallel : ScaffoldConstraintKind::Perpendicular;
    if (report && relation.hasUpper) ++report->fractional;
    if (relation.costTable) {
        constraints.push_back(constraintOfArc(relation.lower, event, index, relation.transport, kind));
        if (relation.hasUpper) constraints.push_back(constraintOfArc(relation.upper, event, index, relation.transport, kind));
        for (const auto& arc : relation.extra) constraints.push_back(constraintOfArc(arc, event, index, relation.transport, kind));
        if (report) report->expanded += 1 + std::int64_t(relation.hasUpper) + std::int64_t(relation.extra.size());
    } else if (options.separations == ScaffoldSeparationMode::Rounded) {
        // The nearer integer with the event's whole weight.
        auto nearer = relation.hasUpper && relation.upper.weight > relation.lower.weight ? relation.upper
                                                                                        : relation.lower;
        nearer.weight = built.weight;
        constraints.push_back(constraintOfArc(nearer, event, index, relation.transport, kind));
        if (report) ++report->expanded;
    } else {
        constraints.push_back(constraintOfArc(relation.lower, event, index, relation.transport, kind));
        if (report) ++report->expanded;
        if (relation.hasUpper) {
            constraints.push_back(constraintOfArc(relation.upper, event, index, relation.transport, kind));
            if (report) ++report->expanded;
        }
    }
    if (report) {
        ++report->used;
        if (event.parallel) ++report->parallel; else ++report->perpendicular;
    }
}
} // namespace

std::int64_t scaffoldCrossingEstimateHalves(double distance, const ScaffoldMeasuredOptions& options)
{
    if (!std::isfinite(distance)) return 0;
    // The half-winding minimum plus whole windings, as the rounded
    // perpendicular constraint states it.
    const double whole = std::round(distance * options.windingScale - options.perpendicularOffset);
    return 2 * std::int64_t(std::max(0., whole)) + 1;
}

std::vector<ScaffoldConstraint> scaffoldMeasuredConstraints(const ScaffoldGraph& graph,
                                                           const ScaffoldGeometry& geometry,
                                                           std::span<const ScaffoldEvent> events,
                                                           std::span<const std::int64_t> normalSign,
                                                           const ScaffoldMeasuredOptions& options,
                                                           ScaffoldMeasuredReport& report,
                                                           std::vector<ScaffoldCrossing>* crossings)
{
    if (crossings) crossings->clear();
    for (const auto weight :
         {options.perpendicularWeight, options.parallelWeight, options.enclosureWeight, options.signWeight})
        if (!std::isfinite(weight) || weight < 0)
            throw std::invalid_argument("scaffold constraints: a measured weight is negative or nonfinite");
    if (!std::isfinite(options.perpendicularOffset) || !std::isfinite(options.windingScale) || options.windingScale < 0)
        throw std::invalid_argument("scaffold constraints: invalid winding scale or perpendicular offset");
    if (normalSign.size() != graph.fibers.size())
        throw std::invalid_argument("scaffold constraints: the normal signs cover a different fiber set");
    for (const auto sign : normalSign)
        if (sign != 1 && sign != -1) throw std::invalid_argument("scaffold constraints: a normal sign is not +-1");

    report = ScaffoldMeasuredReport{};
    report.events = std::int64_t(events.size());
    std::vector<ScaffoldConstraint> constraints;
    // One signed bound on the H->V step of a pair, with the event that
    // witnessed it: an accepted enclosure keeps that event's anchors so the
    // residual analysis can name the stretches it runs along.
    struct Bound {
        geometry::winding_graph_detail::EnclosureBound bound;
        std::int64_t event = 0, transport = 0;
    };
    std::vector<Bound> bounds;

    const auto shared = sharedConstraintOptions(options);
    for (std::size_t index = 0; index < events.size(); ++index) {
        const auto& event = events[index];
        if (!eventStatesRelation(graph, event, &report)) continue;
        const auto built = eventConstraints(graph, geometry, event, normalSign[std::size_t(event.a)],
                                            normalSign[std::size_t(event.b)], shared);
        if (built.filtered) { ++report.crossingFiltered; continue; }
        if (built.relation.hasEnclosure && shared.enclosures)
            bounds.push_back({built.relation.enclosure, std::int64_t(index), built.relation.transport});
        appendEventConstraints(constraints, built, event, std::int64_t(index), options, &report);
        if (crossings && !event.parallel) {
            ScaffoldCrossing crossing;
            crossing.event = std::int64_t(index);
            crossing.a = event.a;
            crossing.b = event.b;
            crossing.arcA = event.arcA;
            crossing.arcB = event.arcB;
            crossing.distance = event.distance;
            crossing.estimateHalves = scaffoldCrossingEstimateHalves(event.distance, options);
            crossing.signKnown = built.relation.sign != 0;
            crossing.separation = built.relation.usable;
            crossings->push_back(crossing);
        }
    }

    const auto append = [&](const geometry::winding_graph_detail::Arc& arc, const ScaffoldEvent& event,
                            std::int64_t index, std::int64_t transport, ScaffoldConstraintKind kind) {
        constraints.push_back(constraintOfArc(arc, event, index, transport, kind));
    };

    // Exact enclosure relations, accepted by the shared rule. An accepted
    // pair keeps the anchors of the crossing that set its lower bound.
    const auto counts = geometry::acceptWindingEnclosures(
        bounds, [](const Bound& entry) { return entry.bound; }, [&](std::int64_t step, std::size_t witness) {
            const auto& chosen = bounds[witness];
            const auto h = chosen.bound.h, v = chosen.bound.v;
            // The accepted step is stated H -> V; the constraint in node order.
            const bool ordered = h < v;
            const geometry::winding_graph_detail::Arc arc{ordered ? h : v, ordered ? v : h, ordered ? step : -step,
                                                          options.enclosureWeight};
            append(arc, events[std::size_t(chosen.event)], chosen.event, chosen.transport, ScaffoldConstraintKind::Enclosure);
        });
    report.enclosurePairs += std::int64_t(counts.pairs);
    report.enclosureOneSided += std::int64_t(counts.oneSided);
    report.enclosureContradictory += std::int64_t(counts.contradictory);
    report.enclosureNonunique += std::int64_t(counts.nonunique);
    report.enclosureArcs += std::int64_t(counts.accepted);
    return constraints;
}

std::vector<ScaffoldEventReadout> scaffoldEventReadouts(const ScaffoldGraph& graph, const ScaffoldGeometry& geometry,
                                                        std::span<const ScaffoldEvent> events,
                                                        std::span<const std::int64_t> normalSign,
                                                        const ScaffoldMeasuredOptions& options)
{
    if (normalSign.size() != graph.fibers.size())
        throw std::invalid_argument("scaffold constraints: the normal signs cover a different fiber set");
    // Every class states its relation here, so the transport is always there.
    auto shared = sharedConstraintOptions(options);
    shared.enclosures = true;
    if (shared.perpendicularWeight <= 0) shared.perpendicularWeight = 1;
    if (shared.parallelWeight <= 0) shared.parallelWeight = 1;
    std::vector<ScaffoldEventReadout> readouts(events.size());
    for (std::size_t index = 0; index < events.size(); ++index) {
        const auto& event = events[index];
        auto& readout = readouts[index];
        if (!eventStatesRelation(graph, event, nullptr)) continue;
        readout.states = true;
        readout.familyDelta = familyIndex(graph.fibers[std::size_t(event.b)].family) -
                              familyIndex(graph.fibers[std::size_t(event.a)].family);
        const auto built = eventConstraints(graph, geometry, event, normalSign[std::size_t(event.a)],
                                            normalSign[std::size_t(event.b)], shared);
        readout.filtered = built.filtered;
        readout.sign = built.relation.sign;
        readout.hasTransport = built.relation.hasTransport;
        readout.transport = built.relation.transport;
        readout.evidence = built.evidence;
    }
    return readouts;
}

std::size_t overrideScaffoldEventDistances(std::span<ScaffoldEvent> events,
                                           const std::unordered_map<std::string, double>& distances,
                                           const std::unordered_set<std::string>& farther)
{
    for (const auto& [crossing, distance] : distances)
        if (!std::isfinite(distance) || distance < 0)
            throw std::invalid_argument("scaffold constraints: an overriding distance must be finite and >= 0");
    std::size_t replaced = 0;
    for (auto& event : events) {
        const auto found = distances.find(event.crossing);
        // "Farther" keeps its measured separation, floored at its class (geometry::WindingEvent::farther).
        event.farther = found == distances.end() && farther.contains(event.crossing);
        if (!event.farther)
            event.distance = found != distances.end() ? found->second : std::numeric_limits<double>::quiet_NaN();
        replaced += found != distances.end();
    }
    return replaced;
}

std::vector<ScaffoldNormalFlip> scaffoldLinkNormalFlips(const ScaffoldGraph& graph, const ScaffoldGeometry& geometry,
                                                        const ScaffoldNormals& normals,
                                                        std::span<const std::int64_t> normalSign,
                                                        std::span<const ScaffoldConstraint> constraints,
                                                        ScaffoldNormalFlipReport& report)
{
    if (normalSign.size() != graph.fibers.size())
        throw std::invalid_argument("scaffold constraints: the normal signs cover a different fiber set");
    report = ScaffoldNormalFlipReport{};
    struct Check { std::size_t constraint; double arc; bool agrees; };
    std::map<std::int64_t, std::vector<Check>> checks;
    std::vector<std::size_t> disagreeing;
    for (std::size_t index = 0; index < constraints.size(); ++index) {
        const auto& constraint = constraints[index];
        if (constraint.link < 0 || constraint.kind == ScaffoldConstraintKind::Enclosure) continue;
        ++report.checked;
        // The signed normal: inward, the way the winding falls, which is what orders two fibers.
        const auto falling = [&](std::int64_t fiber, double arc) -> std::optional<geometry::Point> {
            const auto normal = normals.at(std::size_t(fiber), arc);
            if (!normal) return std::nullopt;
            const double sign = double(normalSign[std::size_t(fiber)]);
            return geometry::Point{(*normal)[0] * sign, (*normal)[1] * sign, (*normal)[2] * sign};
        };
        const auto normalA = falling(constraint.a, constraint.arcA), normalB = falling(constraint.b, constraint.arcB);
        int observed = 0, expected = 1;
        if (normalA && normalB) {
            if (constraint.kind == ScaffoldConstraintKind::Parallel) {
                const double dot = ((*normalA)[0] * (*normalB)[0] + (*normalA)[1] * (*normalB)[1]) +
                                   (*normalA)[2] * (*normalB)[2];
                observed = std::abs(dot) < .1 ? 0 : (dot > 0 ? 1 : -1);
            } else {
                const auto start = geometry.packed().sample(constraint.a, constraint.arcA).point;
                const auto finish = geometry.packed().sample(constraint.b, constraint.arcB).point;
                const geometry::Point connector{finish[0] - start[0], finish[1] - start[1], finish[2] - start[2]};
                // Stated from the H fiber: +1 the V fiber outside it, -1 inside.
                const bool forward = graph.fibers[std::size_t(constraint.a)].family == ScaffoldFamily::Horizontal;
                const int order = int(geometry::fiberSignedOrder(connector, *normalA, *normalB));
                observed = forward ? order : -order;
                expected = (forward ? constraint.step : -constraint.step) >= 0 ? 1 : -1;
                // No order at all because the two normals face each other
                // across the connector: two fibers of one sheet cannot, so one
                // of them is flipped whatever the link states.
                if (order == 0) {
                    const double length = std::sqrt((connector[0] * connector[0] + connector[1] * connector[1]) +
                                                    connector[2] * connector[2]);
                    const auto along = [&](const geometry::Point& normal) {
                        return ((connector[0] * normal[0] + connector[1] * normal[1]) + connector[2] * normal[2]) /
                               std::max(length, 1e-12);
                    };
                    const double a = along(*normalA), b = along(*normalB);
                    if (length > 0 && a * b < 0 && std::min(std::abs(a), std::abs(b)) >= .1) {
                        observed = -expected;
                        ++report.opposed;
                    }
                }
            }
        }
        if (observed == 0) { ++report.undetermined; continue; }
        const bool agrees = observed == expected;
        if (agrees) ++report.agreed; else { ++report.disagreed; disagreeing.push_back(index); }
        checks[constraint.a].push_back({index, constraint.arcA, agrees});
        checks[constraint.b].push_back({index, constraint.arcB, agrees});
    }
    std::vector<ScaffoldNormalFlip> flips;
    for (const auto index : disagreeing) {
        const auto& constraint = constraints[index];
        for (const bool first : {true, false}) {
            ScaffoldNormalFlip flip;
            flip.constraint = std::int64_t(index);
            flip.fiber = first ? constraint.a : constraint.b;
            flip.other = first ? constraint.b : constraint.a;
            flip.arc = first ? constraint.arcA : constraint.arcB;
            flip.otherArc = first ? constraint.arcB : constraint.arcA;
            double nearest = std::numeric_limits<double>::quiet_NaN();
            for (const auto& check : checks[flip.fiber]) {
                if (!check.agrees) { ++flip.disagreeing; continue; }
                ++flip.agreeing;
                if (std::isnan(nearest) || std::abs(check.arc - flip.arc) < std::abs(nearest - flip.arc))
                    nearest = check.arc;
            }
            flip.bracketed = !std::isnan(nearest);
            flip.piece.fiber = flip.fiber;
            flip.piece.arcFrom = flip.bracketed ? std::min(nearest, flip.arc) : flip.arc;
            flip.piece.arcTo = flip.bracketed ? std::max(nearest, flip.arc) : flip.arc;
            scaffoldPieceControls(graph, geometry, flip.piece);
            flips.push_back(flip);
        }
    }
    std::stable_sort(flips.begin(), flips.end(), [](const ScaffoldNormalFlip& x, const ScaffoldNormalFlip& y) {
        if (x.bracketed != y.bracketed) return x.bracketed;
        return x.piece.length() < y.piece.length();
    });
    return flips;
}

} // namespace vc::fiber_graph
