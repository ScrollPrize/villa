#pragma once
#include "vc_object_store/objects/FiberGraphSolveExtension.hpp"
#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

// Strip samples of a fiber graph run: a fiber's solved strip normal (or, for a
// neighbours run, its inferred signed normal) at a regular arc spacing, with the
// point and the prediction axis there. Stored compactly in three run-keyed tables
// of the fiber-graph-solve extension, with a spatial cell index so a consumer
// reads only the fibers near the region it works on:
//
//   _strips       (fiber_uuid, run_uuid): spacing, count, arcs float32, points
//                 3 x float32, normals and predictions 2 x int16 octahedral,
//                 optional weights float32 (base voxels)
//   _strip_fibers (run_uuid, ordinal): fiber_uuid, ordinals in UUID order
//   _strip_cells  (run_uuid, cell): cell_size, entries = runs of consecutive
//                 samples of one fiber inside the cell (ordinal, first, count; uint32)
namespace vc::objects {

using StripFiberUuid = std::array<unsigned char, 16>;

struct StripSample {
    double arc = 0.;
    std::array<double, 3> point{0., 0., 0.};
    std::array<double, 3> normal{0., 0., 0.};      // unit; never zero in a stored row
    std::array<double, 3> prediction{0., 0., 0.};  // unit, or zero: no prediction axis
};

struct StripFiberSamples {
    StripFiberUuid fiber{};
    double spacing = 0.;
    std::vector<StripSample> samples;  // ascending arc
    std::vector<float> weights;        // empty, or one per sample
};

// Unit vector <-> two int16 (octahedral map); the zero vector is the reserved
// pair (-32768, -32768). Round-trip error below 1e-4 rad.
std::array<int16_t, 2> encodeStripDirection(const std::array<double, 3>&);
std::array<double, 3> decodeStripDirection(std::array<int16_t, 2>);

// Rows of one run, in the declared column order of each table.
ExtensionRow stripSampleRow(const std::string& runUuid, const StripFiberSamples&);
StripFiberSamples decodeStripSampleRow(const ExtensionRow&);

// The fiber ordinals and the cell index of one run. `fibers` in any order; the
// builder orders them by UUID (the ordinal order).
struct StripIndexRows {
    std::vector<ExtensionRow> fibers, cells;
};
StripIndexRows stripIndexRows(const std::string& runUuid, double cellSize,
                              std::span<const StripFiberSamples> fibers);

// Cell key of a point (21 bits per axis, offset so that negative cells work),
// and the cell indices a key stands for.
int64_t stripCellKey(const std::array<double, 3>& point, double cellSize);
std::array<int64_t, 3> stripCellIndices(int64_t key);

// Reads one run's strip samples. The fiber ordinals and the cell index are loaded
// once (small: about 12 bytes per run of samples in a cell). Samples are read per
// fiber on demand, or, after preload(), decoded from the run's rows held in their
// compact stored form (24 bytes per sample) read in one scan.
class StripSampleReader {
public:
    StripSampleReader(const ObjectCollection&, const CollectionTxn&, const std::string& runUuid);
    [[nodiscard]] const std::string& run() const { return run_; }
    [[nodiscard]] double cellSize() const { return cellSize_; }
    [[nodiscard]] const std::vector<StripFiberUuid>& fibers() const { return fibers_; }  // ordinal order
    [[nodiscard]] std::optional<uint32_t> ordinal(const StripFiberUuid&) const;
    // The fiber's samples, or nullopt when the run has none for it.
    [[nodiscard]] std::optional<StripFiberSamples> samples(const StripFiberUuid&) const;
    [[nodiscard]] std::optional<StripFiberSamples> samples(uint32_t ordinal) const;
    void preload();
    // Ordinals (ascending) of every fiber with a sample in a cell that lies within
    // `radius` of one of `points` (a cell-level superset; callers apply the exact distance).
    [[nodiscard]] std::vector<uint32_t> fibersNear(std::span<const std::array<double, 3>> points, double radius) const;
    // Every occupied cell with the ordinals of the fibers that have samples in it.
    [[nodiscard]] const std::unordered_map<int64_t, std::vector<uint32_t>>& cells() const { return cells_; }

private:
    const ObjectCollection& store_;
    const CollectionTxn& txn_;
    std::string run_;
    double cellSize_ = 0.;
    std::vector<StripFiberUuid> fibers_;
    std::unordered_map<int64_t, std::vector<uint32_t>> cells_;  // cell -> ordinals present (unique)
    std::vector<ExtensionRow> rows_;                             // by ordinal after preload(); empty row: none
};

}  // namespace vc::objects
