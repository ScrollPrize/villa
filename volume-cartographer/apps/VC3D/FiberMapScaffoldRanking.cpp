#include "FiberMapScaffoldRanking.hpp"

#include <cmath>
#include <set>
#include <algorithm>
#include <limits>
#include <map>
#include <stdexcept>
#include <tuple>

namespace vc3d::fiber_map
{

std::vector<std::int64_t> scaffoldCycleNumbers(
    const std::vector<vc::fiber_graph::ScaffoldStoredResidual>& residuals)
{
    // A cycle's identity is the set of stretches it runs along, which is what
    // the run stored about it; the same loop found from two of its own
    // constraints names the same stretches.
    using Signature = std::vector<std::tuple<std::string, double, double>>;
    std::map<Signature, std::int64_t> numbers;
    std::vector<std::int64_t> out(residuals.size(), 0);
    for (std::size_t index = 0; index < residuals.size(); ++index) {
        const auto& residual = residuals[index];
        if (!residual.cycleHops || *residual.cycleHops <= 0 || residual.pieces.empty()) continue;
        Signature signature;
        signature.reserve(residual.pieces.size());
        for (const auto& piece : residual.pieces)
            signature.emplace_back(piece.fiberUuid, piece.arcFrom, piece.arcTo);
        std::sort(signature.begin(), signature.end());
        signature.erase(std::unique(signature.begin(), signature.end()), signature.end());
        const auto found = numbers.find(signature);
        out[index] = found != numbers.end() ? found->second : std::int64_t(numbers.size()) + 1;
        if (found == numbers.end()) numbers.emplace(std::move(signature), out[index]);
    }
    return out;
}

std::vector<ScaffoldRankedPiece> rankScaffoldPieces(
    const std::vector<vc::fiber_graph::ScaffoldStoredResidual>& residuals)
{
    const auto cycles = scaffoldCycleNumbers(residuals);
    std::map<std::tuple<std::string, double, double>, ScaffoldRankedPiece> merged;
    for (std::size_t index = 0; index < residuals.size(); ++index) {
        const auto& residual = residuals[index];
        const auto cycle = cycles[index];
        for (const auto& piece : residual.pieces) {
            const std::tuple<std::string, double, double> key{piece.fiberUuid, piece.arcFrom, piece.arcTo};
            const auto found = merged.find(key);
            if (found == merged.end()) {
                ScaffoldRankedPiece entry;
                entry.fiberUuid = piece.fiberUuid;
                entry.arcFrom = piece.arcFrom;
                entry.arcTo = piece.arcTo;
                entry.controlFrom = piece.controlFrom;
                entry.controlTo = piece.controlTo;
                entry.score = piece.score;
                entry.cycleHops = residual.cycleHops.value_or(-1);
                entry.constraints = 1;
                if (cycle > 0) entry.cycles.push_back(cycle);
                merged.emplace(key, entry);
                continue;
            }
            found->second.score += piece.score;
            ++found->second.constraints;
            if (cycle > 0 && std::find(found->second.cycles.begin(), found->second.cycles.end(), cycle) ==
                                 found->second.cycles.end()) {
                auto& list = found->second.cycles;
                list.insert(std::upper_bound(list.begin(), list.end(), cycle), cycle);
            }
            if (residual.cycleHops && (found->second.cycleHops < 0 || *residual.cycleHops < found->second.cycleHops))
                found->second.cycleHops = *residual.cycleHops;
        }
    }
    std::vector<ScaffoldRankedPiece> pieces;
    pieces.reserve(merged.size());
    for (const auto& [key, piece] : merged) pieces.push_back(piece);
    std::stable_sort(pieces.begin(), pieces.end(), [](const auto& x, const auto& y) { return x.score > y.score; });
    return pieces;
}

ScaffoldRunDiff scaffoldRunDiff(const std::map<std::string, vc::fiber_graph::ScaffoldStoredWinding>& first,
                                const std::map<std::string, vc::fiber_graph::ScaffoldStoredWinding>& second)
{
    ScaffoldRunDiff out;
    // Per (component, component) group: how many shared fibers share each
    // offset. The most frequent offset is that group's gauge difference.
    std::map<std::pair<std::int64_t, std::int64_t>, std::map<std::int64_t, std::int64_t>> offsets;
    for (const auto& [uuid, here] : first) {
        const auto found = second.find(uuid);
        if (found == second.end()) {
            ++out.onlyFirst;
            continue;
        }
        ++out.shared;
        ++offsets[{here.component, found->second.component}][found->second.winding - here.winding];
        if (here.normalSign && found->second.normalSign) {
            ++out.signStated;
            if (*here.normalSign != *found->second.normalSign) ++out.sign;
        }
    }
    for (const auto& entry : second)
        if (first.find(entry.first) == first.end()) ++out.onlySecond;
    out.groups = std::int64_t(offsets.size());
    std::map<std::pair<std::int64_t, std::int64_t>, std::int64_t> gauge;
    for (const auto& [group, counts] : offsets) {
        std::int64_t best = 0, bestCount = -1;
        for (const auto& [offset, count] : counts)
            // Ties go to the smaller offset, so the answer does not depend on
            // the order the fibers came in.
            if (count > bestCount) { best = offset; bestCount = count; }
        gauge[group] = best;
    }
    for (const auto& [uuid, here] : first) {
        const auto found = second.find(uuid);
        if (found == second.end()) continue;
        const std::pair<std::int64_t, std::int64_t> group{here.component, found->second.component};
        if (found->second.winding - here.winding != gauge[group]) ++out.winding;
    }
    return out;
}

bool scaffoldApprovalRowBefore(const ScaffoldApprovalRow& x, const ScaffoldApprovalRow& y,
                               ScaffoldApprovalOrder order)
{
    // A row no cycle localizes sorts last: nothing says where its fault is.
    const auto cycleKey = [](const ScaffoldApprovalRow& row) {
        return row.cycle > 0 ? row.cycle : std::numeric_limits<std::int64_t>::max();
    };
    switch (order) {
    case ScaffoldApprovalOrder::Density:
        if (x.density != y.density) return x.density > y.density;
        if (x.cost != y.cost) return x.cost > y.cost;
        return x.length < y.length;
    case ScaffoldApprovalOrder::Cycle:
        if (cycleKey(x) != cycleKey(y)) return cycleKey(x) < cycleKey(y);
        return x.length < y.length;
    case ScaffoldApprovalOrder::Cost:
        if (x.cost != y.cost) return x.cost > y.cost;
        if (cycleKey(x) != cycleKey(y)) return cycleKey(x) < cycleKey(y);
        return x.length < y.length;
    case ScaffoldApprovalOrder::Joint:
    default: {
        const double a = x.cost / double(std::max<std::int64_t>(1, x.cycle > 0 ? x.cycle : 1));
        const double b = y.cost / double(std::max<std::int64_t>(1, y.cycle > 0 ? y.cycle : 1));
        if (a != b) return a > b;
        return cycleKey(x) < cycleKey(y);
    }
    }
}

double scaffoldControlPosition(const std::vector<double>& controlArcs, double arc)
{
    if (controlArcs.size() < 2) return -1;
    if (arc <= controlArcs.front()) return 0;
    if (arc >= controlArcs.back()) return double(controlArcs.size() - 1);
    const auto upper = std::upper_bound(controlArcs.begin(), controlArcs.end(), arc);
    const auto index = std::size_t(upper - controlArcs.begin()) - 1;
    const double span = controlArcs[index + 1] - controlArcs[index];
    return double(index) + (span > 0 ? (arc - controlArcs[index]) / span : 0.);
}

std::vector<ScaffoldSourceConstraint> scaffoldViolatedSources(
    const std::vector<vc::fiber_graph::ScaffoldStoredConstraint>& constraints)
{
    auto sources = scaffoldSources(constraints);
    std::erase_if(sources, [](const ScaffoldSourceConstraint& source) { return !(source.cost > 0); });
    return sources;
}

std::vector<ScaffoldSourceConstraint> scaffoldSources(
    const std::vector<vc::fiber_graph::ScaffoldStoredConstraint>& constraints)
{
    using Kind = vc::fiber_graph::ScaffoldConstraintKind;
    // A source is named by its edge (a link), its crossing (an enclosure
    // keeps the crossing that witnessed it but is a statement of its own), or
    // by the constraint alone (a continuation link).
    using Key = std::tuple<int, std::string, std::int64_t>;
    std::map<Key, std::size_t> index;
    std::vector<ScaffoldSourceConstraint> sources;
    for (const auto& constraint : constraints) {
        const auto kind = Kind(constraint.kind);
        ScaffoldSourceKind source = ScaffoldSourceKind::Crossing;
        Key key;
        if (!constraint.edgeUuid.empty()) {
            source = ScaffoldSourceKind::Link;
            key = {0, constraint.edgeUuid, 0};
        } else if (kind == Kind::Continuation) {
            source = ScaffoldSourceKind::Continuation;
            key = {1, std::string(), constraint.index};
        } else if (constraint.crossing.empty()) {
            throw std::invalid_argument("scaffold sources: constraint " + std::to_string(constraint.index) +
                                        " names neither its link nor its crossing");
        } else if (kind == Kind::Enclosure) {
            source = ScaffoldSourceKind::Enclosure;
            key = {2, constraint.crossing, 0};
        } else {
            key = {3, constraint.crossing, 0};
        }
        auto found = index.find(key);
        if (found == index.end()) {
            ScaffoldSourceConstraint entry;
            entry.kind = source;
            entry.crossing = constraint.crossing;
            entry.fiberA = constraint.fiberA;
            entry.fiberB = constraint.fiberB;
            entry.arcA = constraint.arcA;
            entry.arcB = constraint.arcB;
            found = index.emplace(key, sources.size()).first;
            sources.push_back(std::move(entry));
        }
        auto& entry = sources[found->second];
        const bool signBound = kind == Kind::SignAtLeast || kind == Kind::SignAtMost;
        (signBound ? entry.sign : entry.winding) = true;
        if (!(constraint.residual > 0)) continue;
        const double cost = constraint.weight * constraint.residual;
        entry.cost += cost;
        if (signBound) {
            entry.signViolated = true;
        } else {
            entry.windingViolated = true;
            entry.windingCost += cost;
        }
    }
    return sources;
}

std::vector<ScaffoldSourceConstraint> scaffoldUnreviewedSources(std::vector<ScaffoldSourceConstraint> violated,
                                                                const std::set<std::string>& approved)
{
    std::erase_if(violated, [&](const ScaffoldSourceConstraint& source) {
        return source.kind == ScaffoldSourceKind::Crossing && approved.contains(source.crossing);
    });
    return violated;
}

std::map<std::string, double> scaffoldSolvedSeparations(
    const std::vector<vc::fiber_graph::ScaffoldStoredConstraint>& constraints)
{
    using Kind = vc::fiber_graph::ScaffoldConstraintKind;
    struct Crossing {
        int side = 0;
        std::vector<const vc::fiber_graph::ScaffoldStoredConstraint*> separations;
    };
    std::map<std::string, Crossing> crossings;
    for (const auto& constraint : constraints) {
        if (constraint.crossing.empty() || !constraint.edgeUuid.empty()) continue;
        const auto kind = Kind(constraint.kind);
        auto& crossing = crossings[constraint.crossing];
        if (kind == Kind::SignAtLeast) crossing.side = 1;
        else if (kind == Kind::SignAtMost) crossing.side = -1;
        else if (kind == Kind::Perpendicular) crossing.separations.push_back(&constraint);
    }
    std::map<std::string, double> out;
    for (const auto& [uuid, crossing] : crossings) {
        if (crossing.side == 0 || crossing.separations.empty()) continue;
        const auto& first = *crossing.separations.front();
        if (!std::isfinite(first.distance)) continue;
        // The split states the two whole windings around the target; their
        // weights are 1 - fraction and fraction of the crossing's weight.
        const auto* lower = crossing.separations.front();
        const vc::fiber_graph::ScaffoldStoredConstraint* upper = nullptr;
        for (const auto* separation : crossing.separations) {
            if (separation->target < lower->target) {
                upper = lower;
                lower = separation;
            } else if (separation->target > lower->target) {
                upper = separation;
            }
        }
        const double total = lower->weight + (upper ? upper->weight : 0.);
        const double target = double(lower->target) + (upper && total > 0 ? upper->weight / total : 0.);
        const double realized = double(first.windingB - first.windingA);
        out.emplace(uuid, std::max(first.distance, 0.5) + double(crossing.side) * (realized - target));
    }
    return out;
}

std::array<bool, 2> scaffoldRangeApproved(const ScaffoldApprovalSpans& spans, double arcFrom, double arcTo)
{
    std::array<bool, 2> approved{false, false};
    for (std::size_t aspect = 0; aspect < 2; ++aspect) {
        // Walk the approved ranges in order: covered while they reach on.
        auto ranges = spans.approvedArcs[aspect];
        std::sort(ranges.begin(), ranges.end());
        double reached = arcFrom;
        for (const auto& [first, last] : ranges) {
            if (first > reached) break;
            reached = std::max(reached, last);
        }
        approved[aspect] = reached >= arcTo;
    }
    return approved;
}

bool scaffoldSourceOn(const ScaffoldSourceConstraint& source, const std::string& fiberUuid, double arcFrom,
                      double arcTo)
{
    const auto on = [&](const std::string& fiber, double arc) { return fiber == fiberUuid && arc >= arcFrom && arc <= arcTo; };
    return on(source.fiberA, source.arcA) || on(source.fiberB, source.arcB);
}

std::vector<ScaffoldListedStretch> scaffoldListedStretches(
    const std::vector<ScaffoldSourceConstraint>& violated,
    const std::vector<vc::fiber_graph::ScaffoldStoredCrossing>& crossings,
    const std::map<std::string, vc::fiber_graph::ScaffoldStoredWinding>& windings,
    const std::map<std::string, ScaffoldApprovalSpans>& approvals)
{
    std::vector<std::string> uuids;
    std::map<std::string, std::int64_t> index;
    std::vector<vc::fiber_graph::ScaffoldStretchFiber> fibers;
    for (const auto& [uuid, spans] : approvals) {
        // Only the fibers the run solved, placed among their controls.
        if (!windings.contains(uuid) || spans.controlArcs.size() < 2) continue;
        vc::fiber_graph::ScaffoldStretchFiber fiber;
        fiber.length = spans.controlArcs.back();
        fiber.cuts = spans.splitArcs;
        fiber.broken = spans.brokenArcs;
        for (const auto& ranges : spans.approvedArcs) fiber.approved.insert(fiber.approved.end(), ranges.begin(), ranges.end());
        index.emplace(uuid, std::int64_t(fibers.size()));
        uuids.push_back(uuid);
        fibers.push_back(std::move(fiber));
    }
    const auto indexOf = [&](const std::string& uuid) {
        const auto found = index.find(uuid);
        return found == index.end() ? std::int64_t(-1) : found->second;
    };
    std::vector<vc::fiber_graph::ScaffoldStretchPlace> places;
    for (const auto& crossing : crossings) {
        const std::int64_t constraints = (crossing.signKnown ? 1 : 0) + (crossing.separation ? 1 : 0);
        places.push_back({indexOf(crossing.fiberA), crossing.arcA, constraints});
        places.push_back({indexOf(crossing.fiberB), crossing.arcB, constraints});
    }
    std::vector<vc::fiber_graph::ScaffoldStretchViolation> violations;
    for (const auto& source : violated) {
        const auto a = indexOf(source.fiberA), b = indexOf(source.fiberB);
        violations.push_back({a, source.arcA, source.cost, b, source.arcB});
        violations.push_back({b, source.arcB, source.cost, a, source.arcA});
    }
    vc::fiber_graph::ScaffoldStretchReport report;
    std::vector<ScaffoldListedStretch> out;
    for (const auto& computed : vc::fiber_graph::scaffoldStretches(fibers, places, violations, {}, report)) {
        ScaffoldListedStretch stretch;
        stretch.fiberUuid = uuids[std::size_t(computed.fiber)];
        if (computed.other >= 0 && std::size_t(computed.other) < uuids.size())
            stretch.otherUuid = uuids[std::size_t(computed.other)];
        stretch.arcFrom = computed.piece.arcFrom;
        stretch.arcTo = computed.piece.arcTo;
        stretch.cost = computed.cost;
        stretch.density = computed.cost / std::max(stretch.arcTo - stretch.arcFrom, 1.);
        // Done: nothing on it is left to approve, so it asks for no look.
        const auto approved = scaffoldRangeApproved(approvals.at(stretch.fiberUuid), stretch.arcFrom, stretch.arcTo);
        const bool signViolated = std::any_of(violated.begin(), violated.end(), [&](const ScaffoldSourceConstraint& source) {
            return source.signViolated && scaffoldSourceOn(source, stretch.fiberUuid, stretch.arcFrom, stretch.arcTo);
        });
        if (approved[0] && (approved[1] || !signViolated)) stretch.cost = stretch.density = 0;
        out.push_back(std::move(stretch));
    }
    return out;
}

ScaffoldViolationCounts scaffoldViolationCounts(const std::vector<ScaffoldSourceConstraint>& all,
                                                const std::set<std::string>& reviewed,
                                                const std::optional<ScaffoldStretchRange>& on)
{
    ScaffoldViolationCounts counts;
    for (const auto& source : all) {
        if (on && !scaffoldSourceOn(source, on->fiberUuid, on->arcFrom, on->arcTo)) continue;
        const bool decided = source.kind == ScaffoldSourceKind::Crossing && reviewed.contains(source.crossing);
        const bool violated = source.cost > 0 && !decided;
        if (violated) counts.cost += source.cost;
        if (source.kind == ScaffoldSourceKind::Continuation) {
            ++counts.continuationTotal;
            if (violated) ++counts.continuation;
            continue;
        }
        if (source.sign) {
            ++counts.signTotal;
            if (violated && source.signViolated) ++counts.sign;
        }
        if (source.winding) {
            ++counts.windingTotal;
            if (violated && source.windingViolated) ++counts.winding;
        }
    }
    return counts;
}

std::optional<ScaffoldIterativePick> scaffoldIterativePick(const std::vector<ScaffoldListedStretch>& stretches,
                                                           const std::vector<ScaffoldSourceConstraint>& violated,
                                                           const std::optional<ScaffoldStretchRange>& skip)
{
    const auto rowOf = [](const ScaffoldListedStretch& stretch) {
        return ScaffoldApprovalRow{stretch.cost, -1, stretch.arcTo - stretch.arcFrom, stretch.density};
    };
    const ScaffoldListedStretch* best = nullptr;
    for (const auto& stretch : stretches) {
        if (!(stretch.cost > 0)) continue;  // done: nothing to look at
        if (skip && stretch.fiberUuid == skip->fiberUuid && stretch.arcFrom < skip->arcTo && skip->arcFrom < stretch.arcTo)
            continue;
        if (!best || scaffoldApprovalRowBefore(rowOf(stretch), rowOf(*best), ScaffoldApprovalOrder::Density))
            best = &stretch;
    }
    if (!best) return std::nullopt;
    ScaffoldIterativePick pick;
    pick.stretch = *best;
    for (const auto& source : violated)
        if (source.kind != ScaffoldSourceKind::Continuation && scaffoldSourceOn(source, best->fiberUuid, best->arcFrom, best->arcTo))
            pick.marked.push_back(source);
    std::stable_sort(pick.marked.begin(), pick.marked.end(), [](const auto& x, const auto& y) { return x.cost > y.cost; });
    if (!pick.marked.empty()) {
        const double half = 0.5 * pick.marked.front().cost;
        pick.marked.erase(std::find_if(pick.marked.begin(), pick.marked.end(),
                                       [&](const auto& source) { return source.cost < half; }),
                          pick.marked.end());
    }
    return pick;
}

std::vector<ScaffoldSegment> scaffoldApprovalSegments(
    const std::vector<vc::fiber_graph::ScaffoldStoredResidual>& residuals,
    const std::map<std::string, ScaffoldApprovalSpans>& fibers, const ScaffoldSegmentOptions& options)
{
    struct Accusation {
        double from = 0, to = 0, share = 0;
        std::size_t residual = 0;
        std::int64_t cycle = 0, hops = -1;
    };
    // A cycle stretch whose geometry is approved from end to end cannot be
    // the error: it takes no share, and the others take more.
    const auto approved = [&](const std::string& uuid, double from, double to) {
        const auto found = fibers.find(uuid);
        if (found == fibers.end()) return false;
        for (const auto& [first, last] : found->second.approvedArcs[0])
            if (from >= first - 1e-6 && to <= last + 1e-6) return true;
        return false;
    };
    const auto cycles = scaffoldCycleNumbers(residuals);
    std::map<std::string, std::vector<Accusation>> accused;
    for (std::size_t index = 0; index < residuals.size(); ++index) {
        const auto& residual = residuals[index];
        const double cost = residual.weight * residual.residual;
        std::vector<Accusation> open;
        std::vector<const std::string*> owners;
        double total = 0;
        for (const auto& piece : residual.pieces) {
            Accusation entry;
            entry.from = std::min(piece.arcFrom, piece.arcTo);
            entry.to = std::max(piece.arcFrom, piece.arcTo);
            if (approved(piece.fiberUuid, entry.from, entry.to)) continue;
            entry.share = 1. / std::max(entry.to - entry.from, 1.);
            entry.residual = index;
            entry.cycle = cycles[index];
            entry.hops = residual.cycleHops.value_or(-1);
            total += entry.share;
            open.push_back(entry);
            owners.push_back(&piece.fiberUuid);
        }
        for (std::size_t at = 0; at < open.size(); ++at) {
            open[at].share = cost * open[at].share / std::max(total, 1e-300);
            accused[*owners[at]].push_back(open[at]);
        }
    }
    std::vector<ScaffoldSegment> out;
    for (auto& [uuid, list] : accused) {
        std::stable_sort(list.begin(), list.end(), [](const Accusation& x, const Accusation& y) {
            return x.from != y.from ? x.from < y.from : x.to < y.to;
        });
        static const std::vector<double> noArcs;
        const auto known = fibers.find(uuid);
        const auto& arcs = known != fibers.end() ? known->second.controlArcs : noArcs;
        for (std::size_t first = 0; first < list.size();) {
            ScaffoldSegment entry;
            entry.fiberUuid = uuid;
            entry.arcFrom = list[first].from;
            entry.arcTo = list[first].to;
            std::set<std::size_t> constraints;
            std::set<std::int64_t> loops;
            std::size_t next = first;
            for (; next < list.size(); ++next) {
                const auto& item = list[next];
                // The next stretch joins when it overlaps this one or starts
                // close behind it, while the whole stays within the limit.
                if (next > first && (item.from > entry.arcTo + options.joinVx ||
                                     std::max(entry.arcTo, item.to) - entry.arcFrom > options.maxSegmentVx))
                    break;
                entry.arcTo = std::max(entry.arcTo, item.to);
                entry.cost += item.share;
                constraints.insert(item.residual);
                if (item.cycle > 0) loops.insert(item.cycle);
                if (item.hops > 0 && (entry.cycleHops < 0 || item.hops < entry.cycleHops)) entry.cycleHops = item.hops;
            }
            first = next;
            // A stretch outside the fiber's control points is fiber the
            // annotation no longer has: it stays a row without positions.
            const bool placed = arcs.size() >= 2 && entry.arcFrom >= arcs.front() - 1e-6 && entry.arcTo <= arcs.back() + 1e-6;
            entry.controlFrom = placed ? scaffoldControlPosition(arcs, entry.arcFrom) : -1;
            entry.controlTo = placed ? scaffoldControlPosition(arcs, entry.arcTo) : -1;
            entry.density = entry.cost / std::max(entry.length(), 1.);
            entry.constraints = std::int64_t(constraints.size());
            entry.cycles.assign(loops.begin(), loops.end());
            out.push_back(std::move(entry));
        }
    }
    std::stable_sort(out.begin(), out.end(), [](const ScaffoldSegment& x, const ScaffoldSegment& y) {
        if (x.density != y.density) return x.density > y.density;
        return x.cost > y.cost;
    });
    return out;
}

} // namespace vc3d::fiber_map
