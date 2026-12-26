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

// A solved UV layout as a run states it: every fiber of the problem as a
// polyline on the unrolled sheet, and the width of every winding.
struct ScaffoldUvLayout {
    struct Line {
        std::int64_t fiber = 0;      // index in the graph
        // Ascending arcs along the fiber from the start of its line, and the
        // position (U, V) in voxels at each. The fiber is straight between
        // two of them.
        std::vector<double> arc, u, v;
    };
    std::vector<Line> lines;
    // The width in voxels of the windings from `firstWinding` on, in the
    // run's own winding numbers. U = 0 is the lower border of the first.
    std::int64_t firstWinding = 0;
    std::vector<double> widths;
    // Perpendicular crossings within one winding, and how far apart their
    // two fibers lie in the layout, in voxels.
    std::int64_t sameWinding = 0;
    double meanMismatch = 0, maxMismatch = 0;
    double seconds = 0;
    std::int64_t iterations = 0;
    bool converged = false;
};

ScaffoldUvLayout scaffoldUvLayout(const ScaffoldUvInput&, const fiber_tracer::FiberUvResult&);

// The options the Fiber Map's layout is solved with: Ceres, every fiber free
// to turn, support points every 2500 voxels and segments that may change
// their length a little.
fiber_tracer::FiberUvOptions scaffoldUvLayoutOptions();

} // namespace vc::fiber_graph
