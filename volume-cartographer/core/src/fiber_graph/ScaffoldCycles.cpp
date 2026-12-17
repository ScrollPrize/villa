#include "vc/fiber_graph/ScaffoldWindingSolve.hpp"

#include "vc_object_store/ParallelFor.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>

namespace vc::fiber_graph {

bool scaffoldCycleRelation(const ScaffoldConstraint& constraint, const ScaffoldCycleOptions& options)
{
    if (!(constraint.weight > 0)) return false;
    switch (constraint.kind) {
    case ScaffoldConstraintKind::SignAtLeast:
    case ScaffoldConstraintKind::SignAtMost:
        return true;
    case ScaffoldConstraintKind::Perpendicular:
    case ScaffoldConstraintKind::Parallel:
        if (constraint.link >= 0) return options.links;
        return constraint.kind == ScaffoldConstraintKind::Perpendicular && std::isfinite(constraint.windingDistance) &&
               constraint.windingDistance < options.directMaximumDistance;
    case ScaffoldConstraintKind::Enclosure:
    case ScaffoldConstraintKind::Continuation:
        return false;
    }
    return false;
}

namespace {

// One relation as a lower bound on a step, read at the solve's windings:
// k_to - k_from is at least what the solve made it plus `gain`. A relation
// the solve keeps exactly has gain 0, one it breaks a positive gain in the
// direction it is broken, a bound kept with room to spare a negative one.
// Around a cycle the gains add up to what the relations themselves add up
// to, so a cycle is contradictory when its gains sum to more than zero.
struct Bound {
    std::int64_t from = 0, to = 0, gain = 0, constraint = 0;
    double cost = 0;                // weight * residual of the relation
    double arcFrom = 0, arcTo = 0;  // its anchors on the two nodes' fibers
    std::int64_t fiberFrom = 0, fiberTo = 0;
    // The crossing or link the relation was stated at: the relations of one
    // crossing (its sign and its separation, or the two integers a split
    // separation states) say nothing about each other.
    std::int64_t crossing = 0;
};

// Leaving a node by one relation after arriving by another: the stretch of
// fiber between the two anchors, and what the solve pays on the continuation
// links inside it.
struct Step {
    std::int64_t next = 0;
    double length = 0, cost = 0;
};

// Where a fiber may break: ascending arcs with the running sum of what the
// solve pays there.
struct Breaks {
    std::vector<double> arc, paid;
    double between(double x, double y) const
    {
        if (arc.empty()) return 0.;
        const double from = std::min(x, y), to = std::max(x, y);
        const auto sum = [&](double limit) {
            const auto at = std::size_t(std::upper_bound(arc.begin(), arc.end(), limit) - arc.begin());
            return at == 0 ? 0. : paid[at - 1];
        };
        return sum(to) - sum(from);
    }
};

struct Walk {
    std::vector<std::int64_t> path; // the relations leading from the closing one's end back to its start
    double cost = 0, length = 0;
    std::int64_t violation = 0;
    bool found = false;
    // The search gave up before it had seen every cycle.
    bool truncated = false;
};

struct Search {
    const std::vector<Bound>& bounds;
    const std::vector<std::vector<Step>>& steps; // per bound, the ways on from its end
    const std::vector<std::vector<std::int64_t>>& leaving, entering;
    const std::map<std::int64_t, Breaks>& breaks;
    std::size_t nodes = 0;
    std::int64_t maxHops = 0, maxGain = 0, maxSteps = 0;
    double relationLength = 0;
    // Only cycles whose relations contradict each other are kept.
    bool contradictory = true;

    double paidBetween(std::int64_t fiber, double x, double y) const
    {
        const auto found = breaks.find(fiber);
        return found == breaks.end() ? 0. : found->second.between(x, y);
    }

    // The contradictory cycle through `closing` with the most cost per voxel:
    // every cycle of at most maxHops relations that passes no fiber and no
    // crossing twice is walked, depth first.
    Walk densest(const Bound& closing) const
    {
        // Relations from every node back to the closing relation's start.
        std::vector<std::int64_t> hopsToStart(nodes, -1);
        std::vector<std::int64_t> queue{closing.from};
        hopsToStart[std::size_t(closing.from)] = 0;
        for (std::size_t head = 0; head < queue.size(); ++head) {
            const auto node = queue[head];
            if (hopsToStart[std::size_t(node)] >= maxHops) continue;
            for (const auto at : entering[std::size_t(node)]) {
                const auto& bound = bounds[std::size_t(at)];
                if (bound.crossing == closing.crossing || hopsToStart[std::size_t(bound.from)] >= 0) continue;
                hopsToStart[std::size_t(bound.from)] = hopsToStart[std::size_t(node)] + 1;
                queue.push_back(bound.from);
            }
        }
        Walk kept;
        double keptDensity = -1;
        std::vector<std::int64_t> path, crossings{closing.crossing};
        std::vector<char> visited(nodes, 0);
        visited[std::size_t(closing.from)] = visited[std::size_t(closing.to)] = 1;
        std::int64_t taken = 0;
        // `sum`, `cost` and `length` are those of the walk so far, the
        // closing relation included.
        const auto take = [&](auto&& self, std::int64_t next, double stretch, double paid, std::int64_t sum, double cost,
                              double length) -> void {
            if (kept.truncated) return;
            if (++taken > maxSteps) {
                kept.truncated = true;
                return;
            }
            const auto& bound = bounds[std::size_t(next)];
            if (std::find(crossings.begin(), crossings.end(), bound.crossing) != crossings.end()) return;
            sum += bound.gain;
            cost += paid + bound.cost;
            length += stretch + relationLength;
            if (bound.to == closing.from) {
                if (contradictory && sum <= 0) return;
                cost += paidBetween(closing.fiberFrom, bound.arcTo, closing.arcFrom);
                length += std::abs(bound.arcTo - closing.arcFrom);
                if (cost / length > keptDensity) {
                    keptDensity = cost / length;
                    kept.found = true;
                    kept.path = path;
                    kept.path.push_back(bound.constraint);
                    kept.cost = cost;
                    kept.length = length;
                    kept.violation = sum;
                }
                return;
            }
            if (visited[std::size_t(bound.to)]) return;
            // Relations still to come after this one, at most: too far from
            // the start to return, or too far below zero to recover.
            const auto remaining = maxHops - 2 - std::int64_t(path.size());
            const auto away = hopsToStart[std::size_t(bound.to)];
            if (away < 0 || away > remaining) return;
            if (contradictory && sum + remaining * maxGain <= 0) return;
            visited[std::size_t(bound.to)] = 1;
            path.push_back(bound.constraint);
            crossings.push_back(bound.crossing);
            for (const auto& step : steps[std::size_t(next)]) self(self, step.next, step.length, step.cost, sum, cost, length);
            crossings.pop_back();
            path.pop_back();
            visited[std::size_t(bound.to)] = 0;
        };
        for (const auto next : leaving[std::size_t(closing.to)]) {
            const auto& bound = bounds[std::size_t(next)];
            take(take, next, std::abs(bound.arcFrom - closing.arcTo),
                 paidBetween(closing.fiberTo, closing.arcTo, bound.arcFrom), closing.gain, closing.cost, relationLength);
        }
        return kept;
    }
};

} // namespace

std::vector<ScaffoldCycle> scaffoldContradictoryCycles(std::span<const ScaffoldConstraint> constraints,
                                                       std::span<const std::int64_t> partA,
                                                       std::span<const std::int64_t> partB, const std::size_t nodes,
                                                       std::span<const std::int64_t> windingA,
                                                       std::span<const std::int64_t> windingB,
                                                       const ScaffoldCycleOptions& options, const std::size_t workers,
                                                       ScaffoldCycleReport& report)
{
    const auto count = constraints.size();
    if (partA.size() != count || partB.size() != count || windingA.size() != count || windingB.size() != count)
        throw std::invalid_argument("scaffold cycles: the node and winding columns do not cover the constraints");
    if (options.maxHops < 2) throw std::invalid_argument("scaffold cycles: a cycle has at least two relations");
    if (!(options.directMaximumDistance > 0))
        throw std::invalid_argument("scaffold cycles: the direct neighbour distance must be positive");
    if (options.maxSteps < 1) throw std::invalid_argument("scaffold cycles: the search needs at least one step");
    if (!(options.relationLength > 0))
        throw std::invalid_argument("scaffold cycles: the length a relation counts as must be positive");
    const auto started = std::chrono::steady_clock::now();
    report = ScaffoldCycleReport{};

    // A fiber's parts are one node as far as continuation links tie them.
    std::vector<std::int64_t> whole(nodes);
    for (std::size_t i = 0; i < nodes; ++i) whole[i] = std::int64_t(i);
    const auto find = [&](std::int64_t node) {
        if (node < 0 || std::size_t(node) >= nodes) throw std::invalid_argument("scaffold cycles: a node is out of range");
        while (whole[std::size_t(node)] != node)
            node = whole[std::size_t(node)] = whole[std::size_t(whole[std::size_t(node)])];
        return node;
    };
    // The continuation links of every fiber: where it may break, at what
    // weight, and what the solve pays there.
    std::map<std::int64_t, std::vector<std::tuple<double, double, double>>> links;
    for (std::size_t i = 0; i < count; ++i)
        if (constraints[i].kind == ScaffoldConstraintKind::Continuation) {
            const auto a = find(partA[i]), b = find(partB[i]);
            if (a != b) whole[std::size_t(b)] = a;
            links[constraints[i].a].emplace_back(constraints[i].arcB, constraints[i].weight,
                                                 constraints[i].weight * double(std::abs(windingB[i] - windingA[i])));
        }
    std::map<std::int64_t, Breaks> breaks;
    for (auto& [fiber, list] : links) {
        std::sort(list.begin(), list.end());
        auto& entry = breaks[fiber];
        double paid = 0;
        for (const auto& [arc, weight, cost] : list) {
            entry.arc.push_back(arc);
            entry.paid.push_back(paid += cost);
        }
    }

    std::vector<Bound> bounds;
    std::vector<std::vector<std::int64_t>> leaving(nodes), entering(nodes);
    std::int64_t maxGain = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const auto& constraint = constraints[i];
        const auto a = find(partA[i]), b = find(partB[i]);
        if (!scaffoldCycleRelation(constraint, options) || a == b) continue;
        const int side = scaffoldConstraintSide(constraint.kind);
        // The step the relation states at its anchors, and the one the solve
        // made there: the whole-fiber numbers less the transport between them.
        const auto transport = constraint.target - constraint.step;
        if (options.goal == ScaffoldCycleGoal::StatedFlat &&
            (side == 0 ? constraint.step != 0 : side * constraint.step > 0))
            continue;
        if (options.goal == ScaffoldCycleGoal::SolvedFlat && windingB[i] - windingA[i] != transport) continue;
        if (side != 0) ++report.signs;
        else if (constraint.link >= 0) ++report.links;
        else ++report.direct;
        // How far the solve's step falls short of the target.
        const auto shortBy = constraint.target - (windingB[i] - windingA[i]);
        const auto broken = side == 0 ? std::abs(shortBy) : std::max<std::int64_t>(0, side * shortBy);
        const double cost = constraint.weight * double(broken);
        const auto add = [&](bool forward) {
            Bound bound;
            bound.from = forward ? a : b;
            bound.to = forward ? b : a;
            bound.gain = forward ? shortBy : -shortBy;
            bound.constraint = std::int64_t(i);
            bound.cost = cost;
            bound.arcFrom = forward ? constraint.arcA : constraint.arcB;
            bound.arcTo = forward ? constraint.arcB : constraint.arcA;
            bound.fiberFrom = forward ? constraint.a : constraint.b;
            bound.fiberTo = forward ? constraint.b : constraint.a;
            bound.crossing = constraint.link >= 0    ? 2 * constraint.link
                             : constraint.event >= 0 ? 2 * constraint.event + 1
                                                     : -1 - std::int64_t(i);
            maxGain = std::max(maxGain, bound.gain);
            leaving[std::size_t(bound.from)].push_back(std::int64_t(bounds.size()));
            entering[std::size_t(bound.to)].push_back(std::int64_t(bounds.size()));
            bounds.push_back(bound);
        };
        if (side >= 0) add(true);
        if (side <= 0) add(false);
    }
    const auto paidBetween = [&](std::int64_t fiber, double x, double y) {
        const auto found = breaks.find(fiber);
        return found == breaks.end() ? 0. : found->second.between(x, y);
    };
    std::vector<std::vector<Step>> steps(bounds.size());
    for (std::size_t at = 0; at < bounds.size(); ++at)
        for (const auto next : leaving[std::size_t(bounds[at].to)]) {
            const auto& bound = bounds[std::size_t(next)];
            if (bound.crossing == bounds[at].crossing) continue;
            steps[at].push_back({next, std::abs(bound.arcFrom - bounds[at].arcTo),
                                 paidBetween(bounds[at].fiberTo, bounds[at].arcTo, bound.arcFrom)});
        }

    // Every contradictory cycle has a relation the solve broke, in the
    // direction it broke it: the searches start from those.
    std::vector<std::size_t> closings;
    for (std::size_t at = 0; at < bounds.size(); ++at)
        if (bounds[at].gain > 0) closings.push_back(at);
    report.searched = std::int64_t(closings.size());
    const Search search{bounds,          steps,   leaving,          entering,
                        breaks,          nodes,   options.maxHops,  maxGain,
                        options.maxSteps, options.relationLength,
                        options.goal != ScaffoldCycleGoal::StatedFlat};
    std::vector<Walk> found(closings.size());
    objects::parallelFor(closings.size(), std::max<std::size_t>(1, workers),
                         [&](std::size_t task) { found[task] = search.densest(bounds[closings[task]]); });

    std::map<std::vector<std::int64_t>, std::size_t> known;
    std::vector<ScaffoldCycle> cycles;
    for (std::size_t task = 0; task < closings.size(); ++task) {
        const auto& entry = found[task];
        if (entry.truncated) ++report.truncated;
        if (!entry.found) continue;
        const auto& closing = bounds[closings[task]];
        auto key = entry.path;
        key.push_back(closing.constraint);
        std::sort(key.begin(), key.end());
        if (!known.emplace(std::move(key), cycles.size()).second) continue;
        // The walk leads from the closing relation's end to its start; the
        // pieces are named from the constraint's fiber a to its fiber b.
        auto path = entry.path;
        if (closing.fiberFrom == constraints[std::size_t(closing.constraint)].a &&
            closing.arcFrom == constraints[std::size_t(closing.constraint)].arcA)
            std::reverse(path.begin(), path.end());
        ScaffoldCycle cycle;
        cycle.violation = entry.violation;
        cycle.constraints.push_back(closing.constraint);
        cycle.constraints.insert(cycle.constraints.end(), path.begin(), path.end());
        cycle.pieces = scaffoldCyclePieces(constraints, closing.constraint, path);
        cycle.weight = std::numeric_limits<double>::infinity();
        for (const auto at : cycle.constraints) cycle.weight = std::min(cycle.weight, constraints[std::size_t(at)].weight);
        for (const auto& piece : cycle.pieces) {
            cycle.length += piece.length();
            const auto list = links.find(piece.fiber);
            if (list == links.end()) continue;
            const double from = std::min(piece.arcFrom, piece.arcTo), to = std::max(piece.arcFrom, piece.arcTo);
            for (const auto& [arc, weight, paid] : list->second)
                if (arc > from && arc <= to) cycle.weight = std::min(cycle.weight, weight);
        }
        cycle.cost = double(cycle.violation) * cycle.weight;
        cycle.solvedCost = entry.cost;
        cycle.density = entry.cost / entry.length;
        cycles.push_back(std::move(cycle));
    }
    std::stable_sort(cycles.begin(), cycles.end(), [](const ScaffoldCycle& x, const ScaffoldCycle& y) {
        return std::make_tuple(-x.density, x.constraints.size(), x.length) <
               std::make_tuple(-y.density, y.constraints.size(), y.length);
    });
    // A crossing may state a sign and a separation: cycles through the same
    // crossings are one, the densest of them.
    std::set<std::vector<std::pair<int, std::int64_t>>> crossed;
    std::erase_if(cycles, [&](const ScaffoldCycle& cycle) {
        std::vector<std::pair<int, std::int64_t>> key;
        for (const auto at : cycle.constraints) {
            const auto& constraint = constraints[std::size_t(at)];
            key.push_back(constraint.link >= 0    ? std::pair{0, constraint.link}
                          : constraint.event >= 0 ? std::pair{1, constraint.event}
                                                  : std::pair{2, at});
        }
        std::sort(key.begin(), key.end());
        return !crossed.insert(std::move(key)).second;
    });
    report.cycles = std::int64_t(cycles.size());
    report.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    return cycles;
}

std::vector<ScaffoldCycle> scaffoldContradictoryCycles(const ScaffoldSolveResult& result,
                                                       const ScaffoldCycleOptions& options, const std::size_t workers,
                                                       ScaffoldCycleReport& report)
{
    return scaffoldContradictoryCycles(result.constraints, result.constraintNodeA, result.constraintNodeB,
                                       std::size_t(result.nodes), result.constraintWindingA, result.constraintWindingB,
                                       options, workers, report);
}

} // namespace vc::fiber_graph
