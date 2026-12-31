#pragma once
// The winding classifier's crossing sets, built natively from the winding graph's events
// (prepareFiberWindingGraph with eventTargets): every perpendicular crossing (or parallel constraint) inner fiber
// first, labelled by a winding solve or ordered by the sign solve alone, and the packed geometry of the fibers they
// name. Fibers are positions in that fiber table, so a reader maps nothing.
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace vc::geometry {

struct FiberCrossingExportInput {
    // Per event, in the graph row's order (fiber a = the row's i, b = its j).
    std::span<const int64_t> row;          // graph row
    std::span<const int64_t> fiberA,fiberB; // catalog fibers
    std::span<const int64_t> transport;    // whole-fiber transport of the a->b step
    std::span<const double> arcs;          // arc on a, on b (2 per event)
    std::span<const double> anchors;       // xyz on a, then on b (6 per event)
    std::span<const double> distance;      // measured winding distance (turns)
    std::span<const int8_t> sign;          // signed order: +1 puts a inside, 0 unordered
    // Per catalog fiber.
    std::span<const int64_t> family;       // 0 H, 1 V
    // Order by a winding solve: its winding per catalog fiber and whether the fiber is in its largest component
    // (constraints with a fiber outside are left out). Both empty: order by the sign solve.
    std::span<const int64_t> winding;
    std::span<const bool> main;
    // Packed catalog geometry: point offsets (fibers + 1), XYZ (3 per point), arc length per point.
    std::span<const int64_t> offset;
    std::span<const double> xyz,arc;
};

// Columns in event order (the events kept), inner fiber first. Perpendicular: the inner fiber is the one the solve
// (or the signed normals) put inside; head 0 = hv (H inside), 1 = vh; label 0 direct, 1 one over, 2 farther from
// separation |s + 1/2| (s the H->V step). Parallel: the inner fiber has the lower winding (a when equal, or when
// the signs do not order the pair); head = family (0 h, 1 v); label min(|s|, 2), separation |s|.
struct FiberCrossingExport {
    std::vector<int64_t> row,inner,outer;  // inner/outer: positions in the fiber table
    std::vector<uint8_t> head;
    std::vector<int64_t> label;            // by winding only
    std::vector<double> separation;        // by winding only
    std::vector<double> arcInner,arcOuter,anchorInner,anchorOuter,measuredSeparation; // anchors: 3 per crossing
    std::vector<int64_t> fibers;           // catalog fiber of each table entry, ascending
    std::vector<int64_t> fiberOffset;      // fibers + 1
    std::vector<float> fiberXyz,fiberArc;
};

FiberCrossingExport fiberCrossingExport(const FiberCrossingExportInput& input,bool parallel,std::size_t workers);

}  // namespace vc::geometry
