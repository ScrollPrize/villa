#pragma once

// A scaffold solve as a fixed-winding UV problem (vc/fiber_tracer/FiberUvSolve.hpp):
// the windings the solve assigned are kept, and its crossings say where two
// fibers meet. The preparation is the one of the full-volume UV stage, from
// the same native functions: the fibers of the largest component that have a
// perpendicular crossing, their measured turn fraction and height, the fixed
// winding step of every crossing, and a starting width per winding from the
// fibers' radii.

#include "vc/fiber_graph/ScaffoldGraph.hpp"
#include "vc/fiber_graph/ScaffoldWindingSolve.hpp"
#include "vc/fiber_tracer/FiberUvSolve.hpp"

#include <cstdint>
#include <vector>

namespace vc::fiber_graph
{

struct ScaffoldUvInput {
    fiber_tracer::FiberUvProblem problem;
    // Per fiber of the problem: its index in the graph, and the sign its arcs
    // carry in the problem (+1 when its U, or its height for a V fiber, grows
    // along the fiber).
    std::vector<std::int64_t> fibers;
    std::vector<double> direction;
    // Per crossing of the problem: one of the solve's constraints it stands
    // for (a crossing the solve expanded into several constraints is one
    // crossing here).
    std::vector<std::int64_t> constraints;
    // Added to every winding of the solve, so that none is negative.
    std::int64_t windingShift = 0;
    // The crossings of the solve before the selection, and those in one
    // winding among the problem's.
    std::int64_t crossings = 0, sameWinding = 0;
    // Per crossing of the problem: one of several perpendicular crossings of
    // its fiber pair within one winding (the pair's one encounter found more
    // than once, at places the two fibers do not agree on).
    std::vector<char> repeated;
};

// `spacing`: the arc between two prior samples of a fiber, in voxels.
// Throws when a fiber's parts lie on different windings (the UV model takes
// whole fibers) and when no perpendicular crossing lies within one winding.
// `weighByWindingDistance`: the winding and vertical terms of a crossing count
// by its measured separation as in the other solves (FiberCrossingWeight.hpp:
// fully within a turn, 1/d^2 beyond; a crossing nobody measured counts fully).
// `repeated`: what the repeated crossings (ScaffoldUvInput::repeated) are to
// the solve - each a crossing of its own, left out (their differences are
// still reported), or per fiber pair one contact known to the range of its
// crossings (FiberUvProblem::group).
enum class RepeatedCrossings { Each, Excluded, Range };
ScaffoldUvInput prepareScaffoldUv(const ScaffoldGraph&, const ScaffoldGeometry&, const ScaffoldSolveResult&,
                                  double spacing = 1000.0, std::size_t workers = 1,
                                  bool weighByWindingDistance = false, RepeatedCrossings repeated = RepeatedCrossings::Each);

} // namespace vc::fiber_graph
