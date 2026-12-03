#include "vc/fiber_graph/ScaffoldUv.hpp"

#include <vc_object_store/geometry/FiberCrossingWeight.hpp>
#include <vc_object_store/geometry/FiberUvEvents.hpp>
#include <vc_object_store/geometry/FiberWinding.hpp>

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace vc::fiber_graph
{

ScaffoldUvInput prepareScaffoldUv(const ScaffoldGraph& graph, const ScaffoldGeometry& scaffold,
                                  const ScaffoldSolveResult& result, const double spacing, const std::size_t workers,
                                  const bool weighByWindingDistance, const RepeatedCrossings repeated)
{
    const std::size_t fibers = graph.fibers.size();
    if (result.winding.size() != fibers || result.component.size() != fibers)
        throw std::invalid_argument("scaffold UV: the result does not cover the loaded fibers");
    for (const auto& part : result.parts)
        if (part.winding != result.winding.at(std::size_t(part.fiber)))
            throw std::invalid_argument("scaffold UV: fiber " + graph.fibers.at(std::size_t(part.fiber)).uuid +
                                        " has parts on different windings; the UV model takes whole fibers");

    // One crossing per measured event or link, whatever the solve expanded it
    // into; a fiber's own continuation and an enclosure are not crossings.
    std::map<std::pair<int, std::int64_t>, std::size_t> seen;
    std::vector<std::int64_t> a, b, source;
    std::vector<double> arcA, arcB;
    std::vector<char> parallelOf;
    for (std::size_t n = 0; n < result.constraints.size(); ++n) {
        const auto& constraint = result.constraints[n];
        if (constraint.kind == ScaffoldConstraintKind::Continuation || constraint.kind == ScaffoldConstraintKind::Enclosure)
            continue;
        const std::pair<int, std::int64_t> key =
            constraint.event >= 0 ? std::pair{0, constraint.event} : std::pair{1, constraint.link};
        if (key.second < 0) throw std::invalid_argument("scaffold UV: a constraint names neither an event nor a link");
        const bool parallel = constraint.kind == ScaffoldConstraintKind::Parallel;
        const auto [found, fresh] = seen.emplace(key, a.size());
        if (!fresh) {
            const auto at = found->second;
            if (a[at] != constraint.a || b[at] != constraint.b || arcA[at] != constraint.arcA || arcB[at] != constraint.arcB ||
                (parallelOf[at] != 0) != parallel)
                throw std::invalid_argument("scaffold UV: one crossing has constraints at different anchors");
            continue;
        }
        a.push_back(constraint.a);
        b.push_back(constraint.b);
        arcA.push_back(constraint.arcA);
        arcB.push_back(constraint.arcB);
        parallelOf.push_back(parallel ? 1 : 0);
        source.push_back(std::int64_t(n));
    }
    const std::size_t crossings = a.size();

    // The largest component (the first of equals), and of it the fibers a
    // perpendicular crossing supports.
    std::map<std::int64_t, std::size_t> sizes;
    for (const auto component : result.component) ++sizes[component];
    std::int64_t largest = -1;
    std::size_t most = 0;
    for (const auto& [component, size] : sizes)
        if (size > most) {
            most = size;
            largest = component;
        }
    std::vector<std::int64_t> family(fibers);
    const auto mask = std::make_unique<bool[]>(fibers);
    for (std::size_t i = 0; i < fibers; ++i) {
        family[i] = std::int64_t(graph.fibers[i].family);
        mask[i] = result.component[i] == largest && (family[i] == 0 || family[i] == 1);
        // The selection reads every family; an untagged fiber is masked out.
        if (family[i] != 0 && family[i] != 1) family[i] = 0;
    }
    const auto parallelFlags = std::make_unique<bool[]>(crossings);
    for (std::size_t e = 0; e < crossings; ++e) parallelFlags[e] = parallelOf[e] != 0;
    geometry::FiberUvEventInputs inputs;
    inputs.a = a;
    inputs.b = b;
    inputs.family = family;
    inputs.arcA = {arcA.data(), 1};
    inputs.arcB = {arcB.data(), 1};
    inputs.parallel = std::span<const bool>(parallelFlags.get(), crossings);
    inputs.nodeMask = std::span<const bool>(mask.get(), fibers);
    const auto selected = geometry::prepareFiberUvEvents(inputs, std::max<std::size_t>(1, workers));
    if (selected.nodes == 0) throw std::invalid_argument("scaffold UV: no fiber with a perpendicular crossing");

    ScaffoldUvInput out;
    out.crossings = std::int64_t(crossings);
    out.fibers.assign(selected.selected.get(), selected.selected.get() + selected.nodes);
    auto& problem = out.problem;
    problem.family.resize(selected.nodes);
    std::vector<std::int64_t> labels(selected.nodes), remap(fibers, -1);
    for (std::size_t i = 0; i < selected.nodes; ++i) {
        const auto fiber = std::size_t(out.fibers[i]);
        remap[fiber] = std::int64_t(i);
        problem.family[i] = family[fiber];
        labels[i] = result.winding[fiber];
    }
    problem.a.assign(selected.a.get(), selected.a.get() + selected.events);
    problem.b.assign(selected.b.get(), selected.b.get() + selected.events);
    problem.parallel.resize(selected.events);
    for (std::size_t e = 0; e < selected.events; ++e) problem.parallel[e] = selected.parallel[e] ? 1 : 0;
    // Which of the solve's crossings each kept one is: the selection keeps
    // their order.
    out.constraints.reserve(selected.events);
    for (std::size_t e = 0; e < crossings && out.constraints.size() < selected.events; ++e) {
        const auto at = out.constraints.size();
        if (remap[std::size_t(a[e])] == selected.a[at] && remap[std::size_t(b[e])] == selected.b[at] &&
            arcA[e] == selected.arcA[at] && arcB[e] == selected.arcB[at] && (parallelOf[e] != 0) == selected.parallel[at])
            out.constraints.push_back(source[e]);
    }
    if (out.constraints.size() != selected.events)
        throw std::logic_error("scaffold UV: the selected crossings do not follow the solve's order");
    if (weighByWindingDistance) {
        problem.weight.reserve(selected.events);
        for (const auto constraint : out.constraints)
            problem.weight.push_back(
                geometry::fiberCrossingDistanceFactor(result.constraints[std::size_t(constraint)].windingDistance));
    }

    const auto& packed = scaffold.packed();
    const auto prior = geometry::fiberGeometryPriors(packed, out.fibers, problem.family, spacing, std::max<std::size_t>(1, workers));
    std::int64_t lowest = labels.front() + prior.minimumTurn.front(), highest = labels.front() + prior.maximumTurn.front();
    for (std::size_t i = 0; i < selected.nodes; ++i) {
        lowest = std::min(lowest, labels[i] + prior.minimumTurn[i]);
        highest = std::max(highest, labels[i] + prior.maximumTurn[i]);
    }
    // Two windings of room below the innermost one, as the reference stage.
    out.windingShift = 2 - lowest;
    for (auto& label : labels) label += out.windingShift;
    highest += out.windingShift;
    const auto targets = geometry::fixedFiberTargetColumns<std::int64_t>(
        packed, out.fibers, labels, problem.a, problem.b, std::span<const double>(selected.arcA.get(), selected.events),
        std::span<const double>(selected.arcB.get(), selected.events), prior.directions, std::max<std::size_t>(1, workers));
    problem.target = targets.target;
    problem.arcA = targets.arcA;
    problem.arcB = targets.arcB;
    for (std::size_t e = 0; e < selected.events; ++e)
        if (!problem.parallel[e] && problem.target[e] == 0) ++out.sameWinding;
    if (out.sameWinding == 0) throw std::invalid_argument("scaffold UV: no perpendicular crossing within one winding");
    {
        std::map<std::pair<std::int64_t, std::int64_t>, std::int64_t> perPair;
        const auto meets = [&](const std::size_t e) { return !problem.parallel[e] && problem.target[e] == 0; };
        for (std::size_t e = 0; e < selected.events; ++e)
            if (meets(e)) ++perPair[{problem.a[e], problem.b[e]}];
        out.repeated.assign(selected.events, 0);
        for (std::size_t e = 0; e < selected.events; ++e)
            if (meets(e) && perPair[{problem.a[e], problem.b[e]}] > 1) out.repeated[e] = 1;
        if (repeated == RepeatedCrossings::Excluded) problem.excluded = out.repeated;
        if (repeated == RepeatedCrossings::Range) {
            std::map<std::pair<std::int64_t, std::int64_t>, std::int64_t> groupOf;
            problem.group.assign(selected.events, -1);
            for (std::size_t e = 0; e < selected.events; ++e)
                if (out.repeated[e])
                    problem.group[e] =
                        groupOf.emplace(std::pair{problem.a[e], problem.b[e]}, std::int64_t(groupOf.size())).first->second;
        }
    }

    problem.winding = labels;
    problem.phase = prior.phase;
    problem.z = prior.z;
    out.direction = prior.directions;
    problem.sampleOwner = prior.sampleOwner;
    problem.samplePhase = prior.samplePhase;
    problem.sampleZ = prior.sampleZ;
    problem.sampleArc.resize(prior.sampleArc.size());
    for (std::size_t s = 0; s < prior.sampleArc.size(); ++s)
        problem.sampleArc[s] = prior.sampleArc[s] * prior.directions[std::size_t(prior.sampleOwner[s])];

    // A starting width per winding: the circumference at the median radius
    // of the fibers anchored on it, interpolated over the windings between
    // and never shrinking outward.
    const auto medians = geometry::groupedMedians(labels, prior.radii, std::max<std::size_t>(1, workers));
    const std::size_t bins = std::size_t(highest + 1) + 3;
    problem.initialWidth.resize(bins);
    for (std::size_t k = 0; k < bins; ++k) {
        const auto upper = std::lower_bound(medians.groups.begin(), medians.groups.end(), std::int64_t(k));
        double radius = 0.0;
        if (upper == medians.groups.begin()) radius = medians.medians.front();
        else if (upper == medians.groups.end()) radius = medians.medians.back();
        else {
            const auto at = std::size_t(upper - medians.groups.begin());
            const double from = double(medians.groups[at - 1]), to = double(medians.groups[at]);
            const double t = (double(k) - from) / (to - from);
            radius = medians.medians[at - 1] + t * (medians.medians[at] - medians.medians[at - 1]);
        }
        const double width = radius * 2.0 * std::numbers::pi;
        problem.initialWidth[k] = k == 0 ? width : std::max(width, problem.initialWidth[k - 1]);
    }
    return out;
}

ScaffoldUvLayout scaffoldUvLayout(const ScaffoldUvInput& input, const fiber_tracer::FiberUvResult& solved)
{
    const std::size_t fibers = input.fibers.size();
    if (solved.lineArc.size() != fibers || solved.lineU.size() != fibers || solved.lineV.size() != fibers)
        throw std::invalid_argument("scaffold UV: the solved layout does not cover the problem's fibers");
    ScaffoldUvLayout layout;
    layout.lines.resize(fibers);
    for (std::size_t i = 0; i < fibers; ++i) {
        auto& line = layout.lines[i];
        line.fiber = input.fibers[i];
        // The problem's arcs carry the fiber's direction; along the fiber
        // itself they ascend one way or the other.
        const double direction = input.direction[i];
        const std::size_t count = solved.lineArc[i].size();
        for (std::size_t k = 0; k < count; ++k) {
            const std::size_t at = direction < 0 ? count - 1 - k : k;
            line.arc.push_back(solved.lineArc[i][at] * direction);
            line.u.push_back(solved.lineU[i][at]);
            line.v.push_back(solved.lineV[i][at]);
        }
    }
    layout.firstWinding = -input.windingShift;
    layout.widths = solved.widths;
    double sum = 0.0;
    for (std::size_t e = 0; e < input.problem.a.size(); ++e) {
        if (input.problem.parallel[e] || input.problem.target[e] != 0) continue;
        const double distance = std::hypot(solved.eventU[e], solved.eventV[e]);
        ++layout.sameWinding;
        sum += distance;
        layout.maxMismatch = std::max(layout.maxMismatch, distance);
    }
    if (layout.sameWinding > 0) layout.meanMismatch = sum / double(layout.sameWinding);
    layout.seconds = solved.seconds;
    layout.iterations = solved.iterations;
    layout.converged = solved.converged;
    return layout;
}

fiber_tracer::FiberUvOptions scaffoldUvLayoutOptions()
{
    fiber_tracer::FiberUvOptions options;
    options.backend = fiber_tracer::FiberUvBackend::Ceres;
    options.rotation = true;
    options.rotationWeight = 100.0;
    options.supportSpacing = 2500.0;
    options.stretch = true;
    options.stretchWeight = 1000.0;
    return options;
}

} // namespace vc::fiber_graph
