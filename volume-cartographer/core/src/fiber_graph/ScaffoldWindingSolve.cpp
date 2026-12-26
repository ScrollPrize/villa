#include "vc/fiber_graph/ScaffoldWindingSolve.hpp"

#include "vc/fiber_graph/ScaffoldConstraints.hpp"

#include "vc/fiber_tracer/FiberTraceConstraints.hpp"
#include "vc_object_store/ParallelFor.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <set>
#include <stdexcept>
#include <tuple>

namespace vc::fiber_graph {
namespace {

struct UnionFind {
    std::vector<std::int64_t> parent;
    explicit UnionFind(std::size_t n) : parent(n) { std::iota(parent.begin(), parent.end(), 0); }
    std::int64_t find(std::int64_t x)
    {
        while (parent[std::size_t(x)] != x) x = parent[std::size_t(x)] = parent[std::size_t(parent[std::size_t(x)])];
        return x;
    }
    void join(std::int64_t x, std::int64_t y)
    {
        x = find(x);
        y = find(y);
        if (x != y) parent[std::size_t(y)] = x;
    }
};

// Component labels in node order, as the reference stage's
// connected_components numbers them.
std::vector<std::int64_t> componentLabels(UnionFind& sets, std::size_t nodes, std::int64_t& count)
{
    std::vector<std::int64_t> label(nodes, -1);
    count = 0;
    for (std::size_t i = 0; i < nodes; ++i) {
        const auto root = sets.find(std::int64_t(i));
        if (label[std::size_t(root)] < 0) label[std::size_t(root)] = count++;
        label[i] = label[std::size_t(root)];
    }
    return label;
}

// Exact minimum-cost winding of one arc list, gauged to minimum 0 per
// component. Nodes without arcs stay at 0.
std::vector<std::int64_t> solveComponents(std::size_t nodes, const std::vector<WindingArc>& arcs,
                                          const geometry::WindingFlowOptions& options,
                                          geometry::WindingFlowQuantization* quantization = nullptr,
                                          ScaffoldRunMonitor* monitor = nullptr)
{
    std::vector<std::int64_t> winding(nodes, 0);
    if (arcs.empty()) return winding;
    UnionFind sets(nodes);
    for (const auto& arc : arcs) sets.join(arc.a, arc.b);
    std::int64_t components = 0;
    const auto label = componentLabels(sets, nodes, components);
    const std::size_t componentCount = std::size_t(components);
    std::vector<std::vector<const WindingArc*>> grouped(componentCount);
    for (const auto& arc : arcs) grouped[std::size_t(label[std::size_t(arc.a)])].push_back(&arc);
    std::vector<std::int64_t> local(nodes, -1);
    if (monitor) monitor->enter("winding", std::int64_t(grouped.size()));
    for (std::size_t component = 0; component < grouped.size(); ++component) {
        if (monitor) {
            monitor->checkpoint();
            monitor->advance();
        }
        if (grouped[component].empty()) continue;
        std::vector<std::int64_t> members;
        for (const auto* arc : grouped[component])
            for (const auto node : {arc->a, arc->b})
                if (local[std::size_t(node)] < 0) {
                    local[std::size_t(node)] = std::int64_t(members.size());
                    members.push_back(node);
                }
        std::vector<std::int64_t> a, b, target;
        std::vector<double> weight;
        std::vector<int> side;
        a.reserve(grouped[component].size());
        for (const auto* arc : grouped[component]) {
            a.push_back(local[std::size_t(arc->a)]);
            b.push_back(local[std::size_t(arc->b)]);
            target.push_back(arc->target);
            weight.push_back(arc->weight);
            side.push_back(arc->side);
        }
        const auto flow =
            geometry::solveWindingMinCostFlow(std::int64_t(members.size()), a, b, target, weight, side, options);
        std::int64_t minimum = flow.winding[0];
        for (std::size_t i = 1; i < members.size(); ++i) minimum = std::min(minimum, flow.winding[i]);
        for (std::size_t i = 0; i < members.size(); ++i) winding[std::size_t(members[i])] = flow.winding[i] - minimum;
        if (quantization) {
            quantization->scale = flow.quantization.scale;
            quantization->originalArcs += flow.quantization.originalArcs;
            quantization->retainedArcs += flow.quantization.retainedArcs;
            quantization->droppedArcs += flow.quantization.droppedArcs;
            quantization->originalWeight += flow.quantization.originalWeight;
            quantization->droppedWeight += flow.quantization.droppedWeight;
            quantization->capacityAbsoluteError =
                std::max(quantization->capacityAbsoluteError, flow.quantization.capacityAbsoluteError);
        }
    }
    return winding;
}

double arcOf(const ScaffoldConstraint& constraint, std::int64_t fiber)
{
    if (constraint.a == fiber) return constraint.arcA;
    if (constraint.b == fiber) return constraint.arcB;
    throw std::invalid_argument("scaffold winding: constraint is not incident to the fiber");
}

std::int64_t otherEnd(const ScaffoldConstraint& constraint, std::int64_t fiber)
{
    return constraint.a == fiber ? constraint.b : constraint.a;
}

// The controls bracketing an arc interval, outward: the stretch covers the
// spans [controlFrom, controlTo - 1], and a piece opened between those two
// controls contains it. A fiber without control points keeps -1.
void controlRange(const ScaffoldGraph& graph, const ScaffoldGeometry& geometry, ScaffoldPiece& piece)
{
    scaffoldPieceControls(graph, geometry, piece);
}
} // namespace

// The groups a solve can place relative to each other. Two-sided arcs
// (equations) join their nodes. A one-sided arc (a sign constraint) only
// bounds the step from one side: a group joined to the others by such arcs
// is placed with them when it is bounded from both sides, and otherwise
// nothing fixes it, so it stays a component of its own - as do groups joined
// only through it. Returns the arcs within the resulting components;
// `detached` counts the one-sided arcs between components, which are left out.
std::vector<WindingArc> placeableWindingArcs(std::size_t nodes, const std::vector<WindingArc>& arcs, std::size_t& detached)
{
    UnionFind sets(nodes);
    for (const auto& arc : arcs)
        if (arc.side == 0) sets.join(arc.a, arc.b);
    for (bool changed = true; changed;) {
        changed = false;
        // Per group: bounded from below / from above by a one-sided arc to another group. b - a >= target
        // bounds b from below and a from above; b - a <= target the other way round.
        std::vector<char> below(nodes, 0), above(nodes, 0);
        for (const auto& arc : arcs) {
            if (arc.side == 0) continue;
            const auto ra = sets.find(arc.a), rb = sets.find(arc.b);
            if (ra == rb) continue;
            (arc.side > 0 ? below : above)[std::size_t(rb)] = 1;
            (arc.side > 0 ? above : below)[std::size_t(ra)] = 1;
        }
        const auto bounded = [&](std::int64_t root) { return below[std::size_t(root)] && above[std::size_t(root)]; };
        for (const auto& arc : arcs) {
            if (arc.side == 0) continue;
            const auto ra = sets.find(arc.a), rb = sets.find(arc.b);
            if (ra != rb && bounded(ra) && bounded(rb)) {
                sets.join(ra, rb);
                changed = true;
            }
        }
    }
    std::vector<WindingArc> kept;
    kept.reserve(arcs.size());
    detached = 0;
    for (const auto& arc : arcs) {
        if (sets.find(arc.a) == sets.find(arc.b)) kept.push_back(arc);
        else ++detached;
    }
    return kept;
}


void scaffoldPieceControls(const ScaffoldGraph& graph, const ScaffoldGeometry& geometry, ScaffoldPiece& piece)
{
    const auto& fiber = graph.fibers.at(std::size_t(piece.fiber));
    const auto controls = fiber.content.controlIds.size();
    if (controls == 0) return;
    const double low = std::min(piece.arcFrom, piece.arcTo), high = std::max(piece.arcFrom, piece.arcTo);
    piece.controlFrom = 0;
    piece.controlTo = std::int64_t(controls) - 1;
    for (std::size_t control = 0; control < controls; ++control) {
        const double arc = geometry.controlArc(std::size_t(piece.fiber), control);
        if (arc <= low) piece.controlFrom = std::int64_t(control);
        if (arc >= high) {
            piece.controlTo = std::int64_t(control);
            break;
        }
    }
    // A degenerate range is widened by one span, downward at the fiber's last
    // control (where there is nothing above it): cp n-n is no piece at all.
    if (piece.controlTo <= piece.controlFrom) {
        if (piece.controlFrom + 1 <= std::int64_t(controls) - 1)
            piece.controlTo = piece.controlFrom + 1;
        else
            piece.controlFrom = std::max<std::int64_t>(0, piece.controlTo - 1);
    }
    if (piece.controlTo <= piece.controlFrom) { piece.controlFrom = -1; piece.controlTo = -1; }
}

namespace {

struct PathSearch {
    // Satisfied constraints incident to each fiber.
    std::vector<std::vector<std::int64_t>> incident;
    const std::vector<ScaffoldConstraint>* constraints;

    // Shortest alternative path from `from` to `to` over satisfied
    // constraints: fewest hops, ties by the total length of the fiber
    // stretches the cycle runs along. The search state is the constraint a
    // fiber was entered by, because the stretch depends on both incident
    // anchors. The search reads only its arguments, so violated constraints
    // can be analysed in parallel.
    std::vector<std::int64_t> shortest(std::int64_t from, std::int64_t to, const ScaffoldConstraint& closing,
                                       const std::set<std::int64_t>& blocked) const
    {
        struct State {
            std::int64_t hops;
            double length;
            std::int64_t node, constraint;
            bool operator>(const State& other) const
            {
                return std::tie(hops, length) > std::tie(other.hops, other.length);
            }
        };
        std::map<std::pair<std::int64_t, std::int64_t>, std::pair<std::int64_t, double>> best;
        std::map<std::pair<std::int64_t, std::int64_t>, std::pair<std::int64_t, std::int64_t>> parent;
        std::priority_queue<State, std::vector<State>, std::greater<State>> queue;
        const std::pair<std::int64_t, std::int64_t> start{from, -1};
        best[start] = {0, 0.};
        queue.push({0, 0., from, -1});
        while (!queue.empty()) {
            const auto state = queue.top();
            queue.pop();
            const std::pair<std::int64_t, std::int64_t> key{state.node, state.constraint};
            const auto known = best.find(key);
            if (known == best.end() || known->second.first != state.hops || known->second.second != state.length) continue;
            const double entry = state.constraint < 0 ? arcOf(closing, state.node)
                                                      : arcOf((*constraints)[std::size_t(state.constraint)], state.node);
            if (state.node == to && state.constraint >= 0) {
                std::vector<std::int64_t> path;
                auto cursor = key;
                while (cursor.second >= 0) {
                    path.push_back(cursor.second);
                    cursor = parent.at(cursor);
                }
                std::reverse(path.begin(), path.end());
                return path;
            }
            for (const auto next : incident[std::size_t(state.node)]) {
                if (next == state.constraint || blocked.contains(next)) continue;
                const auto& constraint = (*constraints)[std::size_t(next)];
                const double length = std::abs(arcOf(constraint, state.node) - entry);
                const std::pair<std::int64_t, std::int64_t> candidate{otherEnd(constraint, state.node), next};
                // Reaching the far fiber closes the cycle: its stretch between
                // this constraint and the violated one belongs to the length.
                const double closingLength =
                    candidate.first == to ? std::abs(arcOf(constraint, to) - arcOf(closing, to)) : 0.;
                const std::pair<std::int64_t, double> cost{state.hops + 1, state.length + length + closingLength};
                const auto found = best.find(candidate);
                if (found != best.end() && !(cost < found->second)) continue;
                best[candidate] = cost;
                parent[candidate] = key;
                queue.push({cost.first, cost.second, candidate.first, next});
            }
        }
        return {};
    }
};

} // namespace

std::vector<ScaffoldPiece> scaffoldCyclePieces(std::span<const ScaffoldConstraint> constraints, std::int64_t violated,
                                               std::span<const std::int64_t> path)
{
    std::vector<ScaffoldPiece> pieces;
    if (path.empty()) return pieces;
    const auto& closing = constraints[std::size_t(violated)];
    std::int64_t node = closing.a, incoming = violated;
    for (const auto next : path) {
        const auto& constraint = constraints[std::size_t(next)];
        ScaffoldPiece piece;
        piece.fiber = node;
        piece.arcFrom = arcOf(constraints[std::size_t(incoming)], node);
        piece.arcTo = arcOf(constraint, node);
        piece.constraintFrom = incoming;
        piece.constraintTo = next;
        pieces.push_back(piece);
        node = otherEnd(constraint, node);
        incoming = next;
    }
    ScaffoldPiece last;
    last.fiber = node;
    last.arcFrom = arcOf(constraints[std::size_t(incoming)], node);
    last.arcTo = arcOf(closing, node);
    last.constraintFrom = incoming;
    last.constraintTo = violated;
    pieces.push_back(last);
    return pieces;
}

const char* scaffoldConstraintKindName(ScaffoldConstraintKind kind)
{
    switch (kind) {
        case ScaffoldConstraintKind::Perpendicular: return "perpendicular";
        case ScaffoldConstraintKind::Parallel: return "parallel";
        case ScaffoldConstraintKind::Enclosure: return "enclosure";
        case ScaffoldConstraintKind::SignAtLeast: return "sign_at_least";
        case ScaffoldConstraintKind::SignAtMost: return "sign_at_most";
        case ScaffoldConstraintKind::Continuation: return "continuation";
    }
    throw std::invalid_argument("scaffold winding: unknown constraint kind");
}

int scaffoldConstraintSide(ScaffoldConstraintKind kind)
{
    return kind == ScaffoldConstraintKind::SignAtLeast ? 1 : kind == ScaffoldConstraintKind::SignAtMost ? -1 : 0;
}

std::optional<std::int64_t> adjacentStep(ScaffoldFamily a, ScaffoldFamily b)
{
    if (a == ScaffoldFamily::Horizontal && b == ScaffoldFamily::Vertical) return -1;
    if (a == ScaffoldFamily::Vertical && b == ScaffoldFamily::Horizontal) return 1;
    return std::nullopt;
}

std::vector<WindingArc> aggregateWindingArcs(std::vector<WindingArc> arcs)
{
    if (arcs.empty()) return arcs;
    std::stable_sort(arcs.begin(), arcs.end(), [](const WindingArc& x, const WindingArc& y) {
        return std::tie(x.a, x.b, x.target, x.side) < std::tie(y.a, y.b, y.target, y.side);
    });
    std::size_t out = 0;
    for (std::size_t i = 1; i < arcs.size(); ++i) {
        if (arcs[out].a == arcs[i].a && arcs[out].b == arcs[i].b && arcs[out].target == arcs[i].target &&
            arcs[out].side == arcs[i].side)
            arcs[out].weight += arcs[i].weight;
        else
            arcs[++out] = arcs[i];
    }
    arcs.resize(out + 1);
    return arcs;
}

namespace {

// What a relation's whole-fiber step adds to the step asserted at its
// anchors: the transport along both fibers and across the connector.
std::int64_t anchorTransport(const ScaffoldGeometry& geometry, const ScaffoldConstraint& constraint)
{
    const auto start = geometry.packed().sample(constraint.a, constraint.arcA);
    const auto finish = geometry.packed().sample(constraint.b, constraint.arcB);
    return geometry.seam().segment(start.point, finish.point) - finish.turn + start.turn;
}

// The same assertion at other anchors: the step at the anchors stays, the
// whole-fiber step follows the transport there.
void moveAnchors(const ScaffoldGeometry& geometry, ScaffoldConstraint& constraint, const double arcA, const double arcB)
{
    if (constraint.target - constraint.step != anchorTransport(geometry, constraint))
        throw std::logic_error("scaffold winding: a relation's whole-fiber step does not follow from its anchors");
    constraint.arcA = arcA;
    constraint.arcB = arcB;
    constraint.target = constraint.step + anchorTransport(geometry, constraint);
}

bool crossesPerpendicular(const ScaffoldConstraintKind kind)
{
    return kind == ScaffoldConstraintKind::Perpendicular || kind == ScaffoldConstraintKind::SignAtLeast ||
           kind == ScaffoldConstraintKind::SignAtMost;
}

// One encounter, one relation (ScaffoldEncounterOptions). `links` are the
// link constraints, moved in place where their encounter agrees on another
// spot; the measured constraints that stay are appended to them.
void mergeEncounters(const ScaffoldGraph& graph, const ScaffoldGeometry& geometry, const ScaffoldSolveOptions& options,
                     std::vector<ScaffoldConstraint>& links, std::span<const ScaffoldConstraint> measured,
                     ScaffoldLinkReport& linkReport, ScaffoldEncounterReport& report)
{
    if (!(options.links.deduplicateArc >= 0))
        throw std::invalid_argument("scaffold winding: the deduplication arc distance must be non-negative");
    if (!(options.encounters.arc >= 0) || !(options.encounters.agreement >= 0))
        throw std::invalid_argument("scaffold winding: the encounter distances must be non-negative");
    const std::size_t linkCount = links.size();
    std::vector<char> hasCrossing(linkCount, 0), dropped(measured.size(), 0);
    std::vector<ScaffoldConstraint> kept(measured.begin(), measured.end());
    std::set<std::int64_t> droppedEvents;

    // A crossing: one link, or the measured relations of one event.
    struct Crossing {
        std::int64_t a = 0, b = 0;
        double arcA = 0, arcB = 0;
        std::ptrdiff_t link = -1;            // index into `links`
        std::vector<std::size_t> relations;  // indices into `measured`
    };
    std::vector<Crossing> crossings;
    std::multimap<std::pair<std::int64_t, std::int64_t>, std::size_t> linked;
    for (std::size_t i = 0; i < linkCount; ++i) {
        linked.emplace(std::pair{links[i].a, links[i].b}, i);
        if (options.encounters.merge && links[i].kind == ScaffoldConstraintKind::Perpendicular)
            crossings.push_back({links[i].a, links[i].b, links[i].arcA, links[i].arcB, std::ptrdiff_t(i), {}});
    }
    std::map<std::int64_t, std::size_t> ofEvent;
    for (std::size_t n = 0; n < measured.size(); ++n) {
        const auto& constraint = measured[n];
        if (constraint.kind == ScaffoldConstraintKind::Enclosure) continue;
        if (options.encounters.merge && crossesPerpendicular(constraint.kind) && constraint.event >= 0) {
            const auto [at, fresh] = ofEvent.emplace(constraint.event, crossings.size());
            if (fresh) crossings.push_back({constraint.a, constraint.b, constraint.arcA, constraint.arcB, -1, {}});
            auto& crossing = crossings[at->second];
            if (crossing.a != constraint.a || crossing.b != constraint.b || crossing.arcA != constraint.arcA ||
                crossing.arcB != constraint.arcB)
                throw std::logic_error("scaffold winding: the relations of one crossing differ in their anchors");
            crossing.relations.push_back(n);
            continue;
        }
        // A measured relation at a refined link is that link's encounter.
        const auto [first, last] = linked.equal_range(std::pair{constraint.a, constraint.b});
        for (auto at = first; at != last; ++at) {
            const auto& link = links[at->second];
            if (std::abs(link.arcA - constraint.arcA) > options.links.deduplicateArc ||
                std::abs(link.arcB - constraint.arcB) > options.links.deduplicateArc)
                continue;
            dropped[n] = 1;
            hasCrossing[at->second] = 1;
        }
        if (dropped[n]) droppedEvents.insert(constraint.event);
    }

    // The crossings of a pair, chained by their distance along both fibers.
    std::map<std::pair<std::int64_t, std::int64_t>, std::vector<std::size_t>> ofPair;
    for (std::size_t c = 0; c < crossings.size(); ++c) ofPair[{crossings[c].a, crossings[c].b}].push_back(c);
    std::vector<std::size_t> group(crossings.size());
    std::iota(group.begin(), group.end(), std::size_t(0));
    const auto root = [&](std::size_t c) {
        while (group[c] != c) c = group[c] = group[group[c]];
        return c;
    };
    for (const auto& [pair, members] : ofPair)
        for (std::size_t i = 0; i < members.size(); ++i)
            for (std::size_t j = i + 1; j < members.size(); ++j) {
                const auto& one = crossings[members[i]];
                const auto& other = crossings[members[j]];
                if (std::abs(one.arcA - other.arcA) <= options.encounters.arc &&
                    std::abs(one.arcB - other.arcB) <= options.encounters.arc)
                    group[root(members[i])] = root(members[j]);
            }
    std::map<std::size_t, std::vector<std::size_t>> encounters;
    for (std::size_t c = 0; c < crossings.size(); ++c) encounters[root(c)].push_back(c);

    const auto shift = [&](const double fromA, const double fromB, const double toA, const double toB) {
        report.maxShift = std::max({report.maxShift, std::abs(toA - fromA), std::abs(toB - fromB)});
    };
    for (const auto& [first, members] : encounters) {
        if (members.size() < 2) continue;
        ++report.repeated;
        const auto& head = crossings[first];
        const auto lineA = scaffoldCrossingLine(graph, geometry, std::size_t(head.a));
        const auto lineB = scaffoldCrossingLine(graph, geometry, std::size_t(head.b));
        // Located again from every crossing found: one place when they agree.
        bool agreed = true;
        double lowA = 0, highA = 0, lowB = 0, highB = 0;
        for (std::size_t k = 0; k < members.size(); ++k) {
            const auto& crossing = crossings[members[k]];
            const auto found = crossingByFiberPlanes(lineA, lineB, crossing.arcA, crossing.arcB, options.encounters.planes);
            agreed = agreed && found.converged;
            lowA = k == 0 ? found.arcA : std::min(lowA, found.arcA);
            highA = k == 0 ? found.arcA : std::max(highA, found.arcA);
            lowB = k == 0 ? found.arcB : std::min(lowB, found.arcB);
            highB = k == 0 ? found.arcB : std::max(highB, found.arcB);
        }
        agreed = agreed && highA - lowA <= options.encounters.agreement && highB - lowB <= options.encounters.agreement;
        const double placeA = (lowA + highA) / 2., placeB = (lowB + highB) / 2.;
        bool hasLink = false, hasMeasured = false;
        for (const auto member : members) {
            hasLink = hasLink || crossings[member].link >= 0;
            hasMeasured = hasMeasured || crossings[member].link < 0;
        }
        if (agreed) ++report.agreed;
        else {
            ++report.ambiguous;
            ScaffoldEncounterReport::Ambiguous ambiguous;
            ambiguous.a = head.a;
            ambiguous.b = head.b;
            ambiguous.link = hasLink;
            for (const auto member : members) {
                ambiguous.arcA.push_back(crossings[member].arcA);
                ambiguous.arcB.push_back(crossings[member].arcB);
            }
            report.ambiguousEncounters.push_back(std::move(ambiguous));
        }
        if (hasLink) {
            // The link is the encounter's relation: the measured crossings
            // go, and it moves to the place they agree on.
            for (const auto member : members) {
                const auto& crossing = crossings[member];
                if (crossing.link >= 0) {
                    auto& link = links[std::size_t(crossing.link)];
                    if (hasMeasured) hasCrossing[std::size_t(crossing.link)] = 1;
                    if (agreed) {
                        shift(link.arcA, link.arcB, placeA, placeB);
                        moveAnchors(geometry, link, placeA, placeB);
                    }
                    continue;
                }
                for (const auto n : crossing.relations) {
                    dropped[n] = 1;
                    droppedEvents.insert(measured[n].event);
                }
            }
            continue;
        }
        if (!agreed) continue;
        // The measured crossing found nearest the place stands for the
        // encounter, there.
        std::size_t nearest = members.front();
        double least = std::numeric_limits<double>::infinity();
        for (const auto member : members) {
            const auto& crossing = crossings[member];
            const double distance = std::max(std::abs(crossing.arcA - placeA), std::abs(crossing.arcB - placeB));
            if (distance < least) {
                least = distance;
                nearest = member;
            }
        }
        for (const auto member : members) {
            const auto& crossing = crossings[member];
            if (member != nearest) ++report.droppedCrossings;
            for (const auto n : crossing.relations) {
                if (member != nearest) dropped[n] = 1;
                else moveAnchors(geometry, kept[n], placeA, placeB);
            }
            if (member == nearest) shift(crossing.arcA, crossing.arcB, placeA, placeB);
        }
    }
    for (std::size_t n = 0; n < measured.size(); ++n)
        if (!dropped[n]) links.push_back(kept[n]);
    linkReport.deduplicatedCrossings = std::int64_t(droppedEvents.size());
    linkReport.linksWithCrossing = std::count(hasCrossing.begin(), hasCrossing.end(), char(1));
}

} // namespace

CrossingPlaneLine scaffoldCrossingLine(const ScaffoldGraph& graph, const ScaffoldGeometry& geometry, const std::size_t fiber)
{
    const auto first = std::size_t(graph.offsets.at(fiber)), count = std::size_t(graph.offsets.at(fiber + 1)) - first;
    return {std::span<const double>(graph.linePoints).subspan(3 * first, 3 * count), geometry.arcs().subspan(first, count)};
}

std::vector<ScaffoldConstraint> scaffoldLinkConstraints(const ScaffoldGraph& graph, const ScaffoldGeometry& geometry,
                                                       const ScaffoldLinkArcOptions& options, ScaffoldLinkReport& report)
{
    if (!std::isfinite(options.maxAnchorDistance) || options.maxAnchorDistance < 0)
        throw std::invalid_argument("scaffold winding: max anchor distance must be finite and non-negative");
    if (!std::isfinite(options.weight) || options.weight < 0)
        throw std::invalid_argument("scaffold winding: manual link weight must be finite and non-negative");
    if (options.approvalStates.empty())
        throw std::invalid_argument("scaffold winding: at least one link approval state is required");

    if (!(options.refineMaximumDistance > 0) || !std::isfinite(options.refineMaximumDistance))
        throw std::invalid_argument("scaffold winding: the link refinement distance must be positive and finite");

    report = ScaffoldLinkReport{};
    std::vector<ScaffoldConstraint> constraints;
    // The extraction's own refinement, in the mode the scaffold's crossings
    // are extracted in (whole fibers, endpoint support certified).
    fiber_tracer::FiberTraceConstraintConfig refinement;
    refinement.localEvents = true;
    refinement.localKeepWholeFibers = true;
    refinement.maximumDistanceBaseVoxels = options.refineMaximumDistance;
    std::map<std::int64_t, fiber_tracer::PolylineArcGeometry> lines;
    const auto lineOf = [&](std::int64_t fiber) -> const fiber_tracer::PolylineArcGeometry& {
        auto found = lines.find(fiber);
        if (found == lines.end()) {
            const auto& entry = graph.fibers[std::size_t(fiber)];
            std::vector<cv::Vec3d> points;
            points.reserve(std::size_t(entry.pointCount));
            for (std::int64_t j = 0; j < entry.pointCount; ++j) {
                const auto at = std::size_t(3 * (entry.pointFirst + j));
                points.emplace_back(graph.linePoints[at], graph.linePoints[at + 1], graph.linePoints[at + 2]);
            }
            found = lines.emplace(fiber, fiber_tracer::makePolylineArcGeometry(points)).first;
        }
        return found->second;
    };
    for (std::size_t index = 0; index < graph.links.size(); ++index) {
        const auto& link = graph.links[index];
        ++report.links;
        if (std::find(options.approvalStates.begin(), options.approvalStates.end(), link.approvalState) ==
            options.approvalStates.end()) {
            ++report.skippedApprovalState;
            continue;
        }
        if (link.autoLink && !options.includeAuto) { ++report.skippedAutomatic; continue; }
        if (!link.autoLink && !options.includeManual) { ++report.skippedManual; continue; }
        if (link.a < 0 || link.b < 0) { ++report.skippedEndpoint; continue; }
        if (link.a == link.b) { ++report.skippedSelfLink; continue; }
        const auto& fiberA = graph.fibers[std::size_t(link.a)];
        const auto& fiberB = graph.fibers[std::size_t(link.b)];
        if (fiberA.family == ScaffoldFamily::Untagged || fiberB.family == ScaffoldFamily::Untagged) {
            ++report.skippedUntagged;
            continue;
        }
        std::int64_t step = 0;
        if (link.adjacent) {
            const auto adjacent = adjacentStep(fiberA.family, fiberB.family);
            if (!adjacent) { ++report.skippedAdjacentSameFamily; continue; }
            step = *adjacent;
            ++report.adjacent;
        } else {
            ++report.ordinary;
        }
        if (!link.anchorA || !link.anchorB) { ++report.skippedMissingAnchor; continue; }
        const auto projectedA = geometry.project(std::size_t(link.a), *link.anchorA);
        const auto projectedB = geometry.project(std::size_t(link.b), *link.anchorB);
        const auto drop = [&]() { if (link.adjacent) --report.adjacent; else --report.ordinary; };
        // An anchor past the first or last control point is on a tail: the
        // solve reads the annotated line only, so such an anchor projects onto
        // the line's end from outside it. A tail is not fiber.
        const auto onTail = [&](std::int64_t fiber, const ScaffoldGeometry::Projection& projected) {
            const double length = geometry.arcLength(std::size_t(fiber));
            return projected.distance > 0.5 && (projected.arc <= 1e-9 || projected.arc >= length - 1e-9);
        };
        if (onTail(link.a, projectedA) || onTail(link.b, projectedB)) { ++report.skippedTail; drop(); continue; }
        report.maxAnchorDistance = std::max({report.maxAnchorDistance, projectedA.distance, projectedB.distance});
        // A frame error is reported by the guard below, not as a rejection.
        if (std::max(projectedA.distance, projectedB.distance) > options.maxAnchorDistance) continue;
        if (fiberA.pointCount < 2 || fiberB.pointCount < 2) {
            ++report.skippedEndSupport;
            if (link.adjacent) --report.adjacent; else --report.ordinary;
            continue;
        }
        const auto refined =
            fiber_tracer::refineFiberCrossing(lineOf(link.a), lineOf(link.b), projectedA.arc, projectedB.arc, refinement);
        const bool sameFamily = fiberA.family == fiberB.family;
        // The refinement found the encounter the link states when it accepted
        // one and the geometry's verdict is the families'. Where it did not,
        // a manual link is the annotator's statement and is taken where it was
        // placed - a link at a fiber's end has no fiber on one side to certify
        // it, and that end is what it links. An automatic link was placed by
        // a tool at a pass of two fibers, so one without that pass asserts
        // nothing.
        const bool encounter = refined.accepted && refined.parallel == sameFamily;
        if (!encounter && link.autoLink) {
            const auto& why = refined.failure;
            if (refined.accepted || why.find("orientation") != std::string::npos) ++report.skippedAngle;
            else if (why.find("support") != std::string::npos) ++report.skippedEndSupport;
            else if (why.find("distance") != std::string::npos) ++report.skippedDistance;
            else ++report.skippedConsistency;
            drop();
            continue;
        }
        const double arcA = encounter ? refined.arcA : projectedA.arc;
        const double arcB = encounter ? refined.arcB : projectedB.arc;
        // Neither the stated anchors nor the refined encounter may lie on a
        // gap span, or closer to one than the encounter needs fiber.
        {
            const double support = sameFamily ? kScaffoldParallelSupport : kScaffoldPerpendicularSupport;
            const auto a = std::size_t(link.a), b = std::size_t(link.b);
            if (geometry.nearGap(a, projectedA.arc, 0.) || geometry.nearGap(b, projectedB.arc, 0.) ||
                geometry.nearGap(a, arcA, support) || geometry.nearGap(b, arcB, support)) {
                ++report.skippedGap;
                drop();
                continue;
            }
        }
        if (!encounter) ++report.asPlaced;
        report.maxRefinementShift = std::max({report.maxRefinementShift, std::abs(arcA - projectedA.arc),
                                              std::abs(arcB - projectedB.arc)});

        ScaffoldConstraint constraint;
        constraint.kind = sameFamily ? ScaffoldConstraintKind::Parallel : ScaffoldConstraintKind::Perpendicular;
        constraint.link = std::int64_t(index);
        constraint.a = link.a;
        constraint.b = link.b;
        constraint.arcA = arcA;
        constraint.arcB = arcB;
        constraint.step = step;
        constraint.weight = options.weight;
        constraints.push_back(constraint);
        ++report.used;
    }
    if (report.maxAnchorDistance > options.maxAnchorDistance)
        throw std::invalid_argument("scaffold winding: link anchors lie " + std::to_string(report.maxAnchorDistance) +
                                    " voxels from their fiber polyline; check the coordinate frame or raise the "
                                    "maximum anchor distance");
    // The whole-fiber step: the anchor assertion plus the transport along both
    // fibers and across the connector.
    for (auto& constraint : constraints) {
        constraint.target = constraint.step + anchorTransport(geometry, constraint);
        if (constraint.a > constraint.b) {
            std::swap(constraint.a, constraint.b);
            std::swap(constraint.arcA, constraint.arcB);
            constraint.step = -constraint.step;
            constraint.target = -constraint.target;
        }
    }
    return constraints;
}

std::vector<std::pair<double, double>> scaffoldMergeApprovedRanges(std::vector<std::pair<double, double>> approved)
{
    std::sort(approved.begin(), approved.end());
    std::vector<std::pair<double, double>> merged;
    for (const auto& range : approved) {
        if (!(range.second > range.first)) continue;
        if (!merged.empty() && range.first < merged.back().second - 1.)
            merged.back().second = std::max(merged.back().second, range.second);
        else
            merged.push_back(range);
    }
    return merged;
}

std::vector<std::pair<double, double>> scaffoldApprovedArcRanges(const ScaffoldGraph& graph,
                                                                 const ScaffoldGeometry& geometry, std::size_t fiber)
{
    std::vector<std::pair<double, double>> ranges;
    const auto& approval = graph.fibers.at(fiber).approval;
    for (const auto* list : {&approval.approvedGeometry, &approval.approvedNormals})
        for (const auto& [from, to] : *list)
            ranges.emplace_back(geometry.arcAtLineIndex(fiber, from), geometry.arcAtLineIndex(fiber, to));
    return scaffoldMergeApprovedRanges(std::move(ranges));
}

std::vector<double> scaffoldContinuationArcs(double length, std::span<const double> hardCuts,
                                             std::span<const std::pair<double, double>> approved,
                                             std::span<const double> anchors, double intervalVx)
{
    if (!(intervalVx > 0)) throw std::invalid_argument("scaffold winding: the continuation interval must be positive");
    std::vector<double> cuts;
    // A link lies strictly inside the fiber and is not a hard cut.
    const auto add = [&](double arc) {
        if (!(arc > 1.) || !(arc < length - 1.)) return;
        for (const double hard : hardCuts)
            if (std::abs(hard - arc) < 1.) return;
        cuts.push_back(arc);
    };
    // The fiber between the approved ranges and the hard cuts, piece by piece.
    std::vector<double> bounds{0., length};
    for (const double hard : hardCuts) bounds.push_back(hard);
    for (const auto& [from, to] : approved) {
        add(from);
        add(to);
        bounds.push_back(std::clamp(from, 0., length));
        bounds.push_back(std::clamp(to, 0., length));
    }
    std::sort(bounds.begin(), bounds.end());
    const auto inApproved = [&](double arc) {
        for (const auto& [from, to] : approved)
            if (arc > from && arc < to) return true;
        return false;
    };
    for (std::size_t at = 0; at + 1 < bounds.size(); ++at) {
        const double from = bounds[at], to = bounds[at + 1], span = to - from;
        if (!(span > intervalVx) || inApproved((from + to) / 2.)) continue;
        const auto pieces = std::int64_t(std::ceil(span / intervalVx));
        for (std::int64_t piece = 1; piece < pieces; ++piece) {
            double arc = from + span * double(piece) / double(pieces);
            // Between the two constraints around it, so none sits on the cut.
            const auto next = std::upper_bound(anchors.begin(), anchors.end(), arc);
            if (next != anchors.end() && next != anchors.begin() && *std::prev(next) > from && *next < to)
                arc = (*std::prev(next) + *next) / 2.;
            add(arc);
        }
    }
    std::sort(cuts.begin(), cuts.end());
    // Two links less than a voxel apart are one.
    std::vector<double> distinct;
    for (const double arc : cuts)
        if (distinct.empty() || arc - distinct.back() >= 1.) distinct.push_back(arc);
    return distinct;
}

ScaffoldSolveResult solveScaffoldWinding(const ScaffoldGraph& graph, const ScaffoldGeometry& geometry,
                                         const ScaffoldSolveOptions& options,
                                         std::span<const ScaffoldConstraint> measured)
{
    if (!geometry::windingMinCostFlowAvailable())
        throw std::runtime_error("scaffold winding: vc_object_store was built without LEMON (VC_OBJECT_STORE_WITH_LEMON)");
    if (options.maxAlternativePaths < 0)
        throw std::invalid_argument("scaffold winding: the alternative path cap must be non-negative");
    const auto started = std::chrono::steady_clock::now();
    if (options.continuation.enabled &&
        (!(options.continuation.weight > 0) || !std::isfinite(options.continuation.weight) ||
         !(options.continuation.intervalVx > 0)))
        throw std::invalid_argument("scaffold winding: the continuation weight and interval must be positive");
    if (options.monitor) {
        options.monitor->enter("constraints");
        options.monitor->checkpoint();
    }
    const auto fibers = graph.fibers.size();

    ScaffoldSolveResult result;
    // A run with the links switched off reads none of them: the report stays
    // empty and only the measured constraints below constrain the windings.
    if (options.links.useLinks)
        result.constraints = scaffoldLinkConstraints(graph, geometry, options.links, result.linkReport);
    else
        result.linkReport = ScaffoldLinkReport{};
    result.linkConstraints = std::int64_t(result.constraints.size());
    mergeEncounters(graph, geometry, options, result.constraints, measured, result.linkReport, result.encounterReport);
    for (const auto& constraint : result.constraints)
        if (constraint.kind == ScaffoldConstraintKind::Continuation)
            throw std::invalid_argument("scaffold winding: continuation links are the solve's own");

    // A fiber is solved as its parts. Broken geometry splits it: the parts
    // have nothing to do with each other. A continuation link splits it too,
    // and ties the two parts to the same winding at a weight, so the fiber
    // can break there when the evidence asks for it. The longest part is the
    // fiber's node; the others are extra nodes after the fibers.
    std::vector<std::vector<double>> cuts(fibers);
    // Per cut: whether a continuation link bridges it.
    std::vector<std::vector<char>> linked(fibers);
    std::vector<std::size_t> mainPart(fibers, 0), extraFirst(fibers, 0);
    std::size_t nodes = fibers;
    std::vector<std::vector<double>> anchors(fibers);
    if (options.continuation.enabled)
        for (const auto& constraint : result.constraints) {
            anchors.at(std::size_t(constraint.a)).push_back(constraint.arcA);
            anchors.at(std::size_t(constraint.b)).push_back(constraint.arcB);
        }
    for (std::size_t i = 0; i < fibers; ++i) {
        const auto hard = geometry.splitArcs(i);
        std::vector<double> soft;
        if (options.continuation.enabled) {
            std::sort(anchors[i].begin(), anchors[i].end());
            soft = scaffoldContinuationArcs(geometry.arcLength(i), hard, scaffoldApprovedArcRanges(graph, geometry, i),
                                            anchors[i], options.continuation.intervalVx);
        }
        if (!hard.empty()) ++result.splitFibers;
        std::vector<std::pair<double, char>> all;
        for (const double arc : hard) all.emplace_back(arc, char(0));
        for (const double arc : soft) all.emplace_back(arc, char(1));
        std::sort(all.begin(), all.end());
        for (const auto& [arc, bridged] : all) {
            cuts[i].push_back(arc);
            linked[i].push_back(bridged);
        }
        if (cuts[i].empty()) continue;
        double best = -1;
        for (std::size_t part = 0; part <= cuts[i].size(); ++part) {
            const double from = part == 0 ? 0. : cuts[i][part - 1];
            const double to = part == cuts[i].size() ? geometry.arcLength(i) : cuts[i][part];
            if (to - from > best) { best = to - from; mainPart[i] = part; }
        }
        extraFirst[i] = nodes;
        nodes += cuts[i].size();
    }
    const auto partOf = [&](std::int64_t fiber, double arc) {
        const auto& list = cuts[std::size_t(fiber)];
        return std::size_t(std::upper_bound(list.begin(), list.end(), arc) - list.begin());
    };
    const auto nodeOfPart = [&](std::size_t fiber, std::size_t part) {
        if (part == mainPart[fiber]) return std::int64_t(fiber);
        return std::int64_t(extraFirst[fiber] + (part < mainPart[fiber] ? part : part - 1));
    };
    const auto nodeOf = [&](std::int64_t fiber, double arc) {
        return nodeOfPart(std::size_t(fiber), partOf(fiber, arc));
    };
    // The continuation links, after everything else: one per bridged cut,
    // anchored just below it and at it, so each end lies on its own part.
    for (std::size_t i = 0; i < fibers; ++i)
        for (std::size_t cut = 0; cut < cuts[i].size(); ++cut) {
            if (!linked[i][cut]) continue;
            ScaffoldConstraint link;
            link.kind = ScaffoldConstraintKind::Continuation;
            link.a = link.b = std::int64_t(i);
            link.arcA = std::nextafter(cuts[i][cut], 0.);
            link.arcB = cuts[i][cut];
            link.weight = options.continuation.weight;
            result.constraints.push_back(link);
            ++result.continuationLinks;
        }
    for (const auto& constraint : result.constraints) {
        const auto kind = std::size_t(constraint.kind);
        if (kind >= result.constraintsByKind.size())
            throw std::invalid_argument("scaffold winding: unknown constraint kind");
        ++result.constraintsByKind[kind];
        if (constraint.a < 0 || constraint.b < 0 || std::size_t(constraint.a) >= fibers ||
            std::size_t(constraint.b) >= fibers ||
            (constraint.a == constraint.b) != (constraint.kind == ScaffoldConstraintKind::Continuation))
            throw std::invalid_argument("scaffold winding: a constraint names an unknown fiber pair");
        if (!std::isfinite(constraint.weight) || constraint.weight < 0)
            throw std::invalid_argument("scaffold winding: a constraint weight is negative or nonfinite");
    }
    // The same constraints between the nodes they relate: `a` and `b` are
    // node indices here, fiber indices in result.constraints.
    std::vector<ScaffoldConstraint> noded = result.constraints;
    for (auto& constraint : noded) {
        constraint.a = nodeOf(constraint.a, constraint.arcA);
        constraint.b = nodeOf(constraint.b, constraint.arcB);
    }
    std::vector<WindingArc> arcs;
    for (const auto& constraint : noded)
        if (constraint.weight > 0) {
            const auto side = scaffoldConstraintSide(constraint.kind);
            arcs.push_back(constraint.a < constraint.b
                ? WindingArc{constraint.a, constraint.b, constraint.target, constraint.weight, side}
                : WindingArc{constraint.b, constraint.a, -constraint.target, constraint.weight, -side});
        }
    const auto aggregated = aggregateWindingArcs(arcs);
    if (aggregated.empty()) throw std::invalid_argument("scaffold winding: no usable winding constraints");
    result.arcs = placeableWindingArcs(nodes, aggregated, result.detachedSignArcs);

    result.winding =
        solveComponents(nodes, result.arcs, options.flow, &result.quantization, options.monitor);

    // Components of the solved relation, and the gauge per component.
    UnionFind sets(nodes);
    for (const auto& arc : result.arcs) sets.join(arc.a, arc.b);
    result.component = componentLabels(sets, nodes, result.components);
    std::vector<std::int64_t> minimum(std::size_t(result.components), std::numeric_limits<std::int64_t>::max());
    std::vector<std::int64_t> members(std::size_t(result.components), 0);
    for (std::size_t i = 0; i < nodes; ++i) {
        minimum[std::size_t(result.component[i])] = std::min(minimum[std::size_t(result.component[i])], result.winding[i]);
        ++members[std::size_t(result.component[i])];
    }
    for (std::size_t i = 0; i < nodes; ++i) result.winding[i] -= minimum[std::size_t(result.component[i])];
    for (const auto count : members) if (count == 1) ++result.isolatedFibers;

    for (const auto& arc : result.arcs) {
        const double residual = double(geometry::windingArcResidual(
            result.winding[std::size_t(arc.b)] - result.winding[std::size_t(arc.a)], arc.target, arc.side));
        result.objective += arc.weight * residual;
        result.maxResidual = std::max(result.maxResidual, residual);
        if (residual > 0) ++result.violatedArcs;
    }

    // Residual analysis: the shortest cycle through every violated constraint
    // over the satisfied ones.
    PathSearch search;
    search.constraints = &noded;
    search.incident.resize(nodes);
    std::vector<double> residual(result.constraints.size(), 0.);
    for (std::size_t i = 0; i < noded.size(); ++i) {
        const auto& constraint = noded[i];
        const auto step = result.winding[std::size_t(constraint.b)] - result.winding[std::size_t(constraint.a)];
        residual[i] =
            double(geometry::windingArcResidual(step, constraint.target, scaffoldConstraintSide(constraint.kind)));
        // A cycle is a chain of relations that hold exactly: a bound the
        // solve keeps with room to spare ties nothing down.
        if (residual[i] == 0 && step == constraint.target) {
            search.incident[std::size_t(constraint.a)].push_back(std::int64_t(i));
            search.incident[std::size_t(constraint.b)].push_back(std::int64_t(i));
        }
    }
    // The cycle of one violated constraint is found from the satisfied ones
    // alone, so the searches are independent. They run in parallel and are
    // merged in constraint order afterwards: the ranking never depends on
    // how the work was split.
    std::vector<std::int64_t> violated;
    for (std::size_t i = 0; i < result.constraints.size(); ++i)
        if (residual[i] != 0) violated.push_back(std::int64_t(i));
    result.violatedConstraints = std::int64_t(violated.size());
    std::vector<ScaffoldResidual> entries(violated.size());
    if (options.monitor) options.monitor->enter("residual cycles", std::int64_t(violated.size()));
    objects::parallelFor(violated.size(), std::max<std::size_t>(1, options.workers), [&](std::size_t task) {
        // A cancelled run leaves the loop through its first checkpoint:
        // parallelFor stops its other workers and rethrows here.
        if (options.monitor) {
            options.monitor->checkpoint();
            options.monitor->advance();
        }
        const auto i = std::size_t(violated[task]);
        const auto& constraint = noded[i];
        auto& entry = entries[task];
        entry.constraint = std::int64_t(i);
        entry.residual = residual[i];
        entry.cost = constraint.weight * residual[i];
        std::set<std::int64_t> blocked;
        const auto path = search.shortest(constraint.a, constraint.b, constraint, blocked);
        if (path.empty()) return;
        entry.cycleHops = std::int64_t(path.size()) + 1;
        entry.pieces = scaffoldCyclePieces(result.constraints, std::int64_t(i), path);
        for (auto& piece : entry.pieces) controlRange(graph, geometry, piece);
        for (const auto& piece : entry.pieces) entry.cyclePieceLength += piece.length();
        entry.joint = entry.cost / double(entry.cycleHops);
        entry.redundancy = 1;
        auto blocking = path;
        for (std::int64_t round = 1; round < options.maxAlternativePaths; ++round) {
            for (const auto edge : blocking) blocked.insert(edge);
            blocking = search.shortest(constraint.a, constraint.b, constraint, blocked);
            if (blocking.empty()) break;
            ++entry.redundancy;
        }
    });
    std::map<std::tuple<std::int64_t, std::int64_t, std::int64_t>, std::size_t> pieceIndex;
    for (auto& entry : entries) {
        // A violated constraint accuses the stretches its cycle runs along, a
        // short stretch more specifically than a long one: its cost is split
        // in proportion to 1 / max(length, 1 voxel).
        double total = 0;
        for (const auto& piece : entry.pieces) total += 1. / std::max(piece.length(), 1.);
        for (const auto& piece : entry.pieces) {
            const double share = entry.cost * (1. / std::max(piece.length(), 1.)) / std::max(total, 1e-300);
            const std::tuple<std::int64_t, std::int64_t, std::int64_t> key{piece.fiber, piece.controlFrom,
                                                                          piece.controlTo};
            const auto found = pieceIndex.find(key);
            if (found == pieceIndex.end()) {
                pieceIndex.emplace(key, result.pieces.size());
                result.pieces.push_back({piece, share, entry.cycleHops, 1});
            } else {
                auto& score = result.pieces[found->second];
                score.score += share;
                ++score.constraints;
                score.cycleHops = std::min(score.cycleHops, entry.cycleHops);
            }
        }
        result.residuals.push_back(std::move(entry));
    }
    std::stable_sort(result.residuals.begin(), result.residuals.end(),
                     [](const ScaffoldResidual& x, const ScaffoldResidual& y) { return x.cost > y.cost; });
    std::stable_sort(result.pieces.begin(), result.pieces.end(),
                     [](const ScaffoldPieceScore& x, const ScaffoldPieceScore& y) { return x.score > y.score; });
    result.constraintResidual = residual;
    result.nodes = std::int64_t(nodes);
    result.constraintNodeA.reserve(noded.size());
    result.constraintNodeB.reserve(noded.size());
    for (const auto& constraint : noded) {
        result.constraintNodeA.push_back(constraint.a);
        result.constraintNodeB.push_back(constraint.b);
        result.constraintWindingA.push_back(result.winding[std::size_t(constraint.a)]);
        result.constraintWindingB.push_back(result.winding[std::size_t(constraint.b)]);
    }
    // The parts of the split fibers with their own windings; the per-fiber
    // columns hold each fiber's longest part.
    for (std::size_t i = 0; i < fibers; ++i) {
        if (cuts[i].empty()) continue;
        for (std::size_t part = 0; part <= cuts[i].size(); ++part) {
            const auto node = std::size_t(nodeOfPart(i, part));
            result.parts.push_back({std::int64_t(i), part == 0 ? 0. : cuts[i][part - 1],
                                    part == cuts[i].size() ? geometry.arcLength(i) : cuts[i][part],
                                    result.winding[node], result.component[node], part == mainPart[i],
                                    part > 0 && linked[i][part - 1] != 0});
        }
    }
    for (const auto& entry : result.residuals)
        if (result.constraints[std::size_t(entry.constraint)].kind == ScaffoldConstraintKind::Continuation)
            ++result.brokenContinuations;
    result.winding.resize(fibers);
    result.component.resize(fibers);
    result.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    return result;
}

} // namespace vc::fiber_graph
