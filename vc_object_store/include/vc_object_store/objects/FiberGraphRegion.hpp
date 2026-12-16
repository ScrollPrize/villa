#pragma once

// The graph of a region, per-crossing geometry, a fold map's weight and the sign consensus view.
//
//  - stripFibersInBox: the fibers with extraction strip samples near a box (the filter of a region's graph read,
//    readFiberGraphColumns).
//  - crossingStripPoints: a crossing's two points, each fiber's extraction strip samples interpolated at the
//    crossing's arc (the constraint graph stores arcs only), read from the samples in a box or of the whole run.
//  - crossingGridMax: the largest value of a uint8 grid (e.g. a fold probability on a token grid) along the
//    segment between a crossing's two points, the grid max-dilated first.
//  - writeSignConsensus: the local consensus of solved signed normals per cubic cell, with contradictions,
//    as a TSV of cells and an OBJ of arrows.
#include "vc_object_store/objects/FiberConstraintGraph.hpp"
#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace vc::objects {

class ObjectCollection;
class CollectionTxn;

struct FiberBox {
    std::array<double, 3> lo{}, hi{};  // xyz volume voxels, [lo, hi)
};

// The fibers (sorted UUIDs) with strip samples of the store's constraint_extraction run in the cells within reach of
// `box` (a cell-level superset).
std::vector<FiberGraphUuid> stripFibersInBox(const ObjectCollection&, const CollectionTxn&, const FiberBox& box);

// Per crossing (endpoints: dense fiber indices into `fibers`, UUID sorted; arcs on fiber a and b) its two
// points, xyz, NaN where a fiber has no strip samples there: the strip samples of the store's
// constraint_extraction run in the cells within reach of `box` (plus one sample spacing), or without a box every
// strip sample of the `fibers` (the whole run read once on `workers` connections).
std::vector<std::array<double, 6>> crossingStripPoints(const ObjectCollection&, const CollectionTxn&,
    std::span<const FiberGraphUuid> fibers, std::span<const std::array<int64_t, 2>> endpoints,
    std::span<const std::array<double, 2>> arcs, const FiberBox* box, size_t workers);

// A uint8 grid of cubic cells: value (z, y, x) at index ((z * ny) + y) * nx + x, cell (z, y, x) covering volume
// voxels [origin + cell * (x, y, z), origin + cell * (x + 1, y + 1, z + 1)).
struct FiberUint8Grid {
    std::span<const uint8_t> values;
    std::array<int64_t, 3> shape{};  // z, y, x
    std::array<double, 3> origin{};  // xyz voxels of cell (0, 0, 0)'s corner
    double cell = 1.;
};
// The grid max-dilated by `dilate` cells (built once), queried for the largest value along segments.
class FiberDilatedGrid {
public:
    FiberDilatedGrid(const FiberUint8Grid&, int dilate, size_t workers);
    // The value of the cell holding `xyz`; 0 outside the grid or for a non-finite point.
    [[nodiscard]] uint8_t at(const std::array<double, 3>& xyz) const;
    // The largest value along the segment a-b, sampled at both ends and every `step` voxels at most between
    // (step <= 0: a quarter cell).
    [[nodiscard]] uint8_t segmentMax(const std::array<double, 3>& a, const std::array<double, 3>& b, double step = 0.) const;
    [[nodiscard]] double cell() const { return cell_; }
    // The grid cell (x, y, z indices) holding `xyz`, and segmentMax between the centres of two cells.
    [[nodiscard]] std::array<int64_t, 3> cellOf(const std::array<double, 3>& xyz) const;
    [[nodiscard]] uint8_t cellPathMax(const std::array<int64_t, 3>& a, const std::array<int64_t, 3>& b, double step = 0.) const;

private:
    std::vector<uint8_t> values_;
    std::array<int64_t, 3> shape_{};
    std::array<double, 3> origin_{};
    double cell_ = 1.;
};

// Per crossing the largest value along the segment between its two points (FiberDilatedGrid::segmentMax).
std::vector<uint8_t> crossingGridMax(const FiberUint8Grid&, std::span<const std::array<double, 6>> points, int dilate,
                                     size_t workers);

// Every crossing gives its two signed normals (unit, solved sign times the measured axis) with half its weight each,
// in the cell of its midpoint. Per cell: the principal axis of sum w n n^T splits them into two sides; a side's
// share of the weight and weighted mean direction; contradiction = the smaller side holds more than `contradiction`
// of the weight. Writes <prefix>_cells.tsv (cells with at least `minCrossings` crossings) and <prefix>_arrows.obj
// (+ .mtl; per side an arrow from the cell centre, length share * cell / 2, grey or red).
struct FiberSignConsensus {
    size_t cells = 0, contradictions = 0;
    double minorityShareP50 = 0., minorityShareP90 = 0.;
};
FiberSignConsensus writeSignConsensus(const std::string& prefix, std::span<const std::array<double, 6>> points,
    std::span<const std::array<double, 6>> signedNormals, std::span<const double> weights,
    std::span<const double> scales, double cell, double contradiction, int64_t minCrossings);

}  // namespace vc::objects
