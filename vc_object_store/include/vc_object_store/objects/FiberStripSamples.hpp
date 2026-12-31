#pragma once
#include "vc_object_store/objects/FiberGraphSolveExtension.hpp"
#include <filesystem>
#include <functional>
#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

// Strip samples of a fiber graph run: a fiber's solved strip normal (or, for a
// neighbours run, its inferred signed normal) at a regular arc spacing, with the
// point and the prediction axis there. Stored by space in two run-keyed tables of
// the fiber-graph-solve extension:
//
//   _strips       (run_uuid, cell, ordinal, first): one row per stretch of a fiber
//                 inside one cell (Morton code at the run's cell size): count, arcs
//                 float32, points 3 x float32, normals and predictions 2 x int16
//                 octahedral, optional weights float32 (base voxels)
//   _strip_fibers (run_uuid, ordinal): fiber_uuid (ordinals in UUID order), spacing,
//                 count, cell_size, stretches = (cell int64, first uint32) per
//                 stretch in arc order
//
// A region is a few key-range scans over its cells and returns only the samples
// in them; a whole fiber is read through its stretches; a whole run in one scan.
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

// Consecutive samples of one fiber inside a region: samples `first` .. of the fiber.
// A fiber leaving the region and coming back is two pieces.
struct StripPiece {
    uint32_t ordinal = 0;
    uint32_t first = 0;
    StripFiberSamples samples;
};

// Unit vector <-> two int16 (octahedral map); the zero vector is the reserved
// pair (-32768, -32768). Round-trip error below 1e-4 rad.
std::array<int16_t, 2> encodeStripDirection(const std::array<double, 3>&);
std::array<double, 3> decodeStripDirection(std::array<int16_t, 2>);

// The rows of one run: `fibers` in any order (ordinals are assigned in UUID
// order); `strips` sorted by key.
struct StripRows {
    std::vector<ExtensionRow> fibers, strips;
};
StripRows stripRows(const std::string& runUuid, double cellSize, std::span<const StripFiberSamples> fibers);
// The same for `shards` parallel writers, built on `workers` threads: every fiber row (one writer's), and the strip
// rows in `shards` consecutive ranges of cell keys of about equal size, each sorted by key.
struct StripShardRows {
    std::vector<ExtensionRow> fibers;
    std::vector<std::vector<ExtensionRow>> strips;
};
StripShardRows stripShardRows(const std::string& runUuid, double cellSize, std::span<const StripFiberSamples> fibers,
                              size_t shards, size_t workers);

// Cell key of a point (Morton code of the cell indices, 21 bits per axis, offset so
// that negative cells work), and the cell indices a key stands for.
int64_t stripCellKey(const std::array<double, 3>& point, double cellSize);
std::array<int64_t, 3> stripCellIndices(int64_t key);

// One fiber row of a run: its UUID, sample spacing and sample count.
struct StripFiberIndex {
    StripFiberUuid fiber{};
    double spacing = 0.;
    size_t count = 0;
};

class StripSampleReader {
public:
    StripSampleReader(const ObjectCollection&, const CollectionTxn&, const std::string& runUuid);
    [[nodiscard]] const std::string& run() const { return run_; }
    [[nodiscard]] double cellSize() const { return cellSize_; }
    // Every fiber of the run, in ordinal order (read once, on first use).
    [[nodiscard]] const std::vector<StripFiberUuid>& fibers() const;
    [[nodiscard]] std::optional<uint32_t> ordinal(const StripFiberUuid&) const;
    // The UUIDs of `ordinals`, in that order; looked up by key unless fibers() was read.
    [[nodiscard]] std::vector<StripFiberUuid> fiberUuids(std::span<const uint32_t> ordinals) const;
    // Whole fibers: the samples of one or many (batched), nullopt where the run has none.
    [[nodiscard]] std::optional<StripFiberSamples> samples(const StripFiberUuid&) const;
    [[nodiscard]] std::optional<StripFiberSamples> samples(uint32_t ordinal) const;
    [[nodiscard]] std::vector<std::optional<StripFiberSamples>> samples(std::span<const StripFiberUuid> fibers) const;
    // Every fiber row of the run in ordinal order, read by ordinal ranges on `workers` connections (also sets fibers()).
    [[nodiscard]] std::vector<StripFiberIndex> index(std::size_t workers = 1) const;
    // Every stretch of the run, read by ranges of cells on `workers` connections and decoded into a buffer reused per
    // worker: sink(ordinal, first sample, samples, weights or empty) runs concurrently, once per stretch; the spans are
    // valid during the call only.
    using StretchSink = std::function<void(uint32_t ordinal, uint32_t first, std::span<const StripSample>, std::span<const float>)>;
    void forEachStretch(std::size_t workers, const StretchSink& sink) const;
    // The whole run in one scan, held in its stored form; samples() then decodes from memory.
    void preload();
    // The samples in every cell within `radius` of one of `points` (a cell-level
    // superset of the region), as pieces in (ordinal, first) order. With several workers, the cell ranges are read on
    // that many connections of a second read-only open at this reader's position.
    [[nodiscard]] std::vector<StripPiece> region(std::span<const std::array<double, 3>> points, double radius,
                                                 std::size_t workers = 1) const;
    // The whole run as region() reads it: every fiber whole, one piece each. With several workers, read by
    // ranges of cells on that many connections of a second read-only open at this reader's position.
    [[nodiscard]] std::vector<StripPiece> all(std::size_t workers = 1) const;
    // all() splits the cells within this many voxels of the origin evenly; cells beyond are read too, unsplit.
    static constexpr double kWholeExtent = 131072.;
    // Ordinals (ascending) of every fiber with a sample in those cells.
    [[nodiscard]] std::vector<uint32_t> fibersNear(std::span<const std::array<double, 3>> points, double radius) const;
    // After preload(): every occupied cell with the ordinals of the fibers in it.
    [[nodiscard]] const std::unordered_map<int64_t, std::vector<uint32_t>>& cells() const;

private:
    std::vector<std::pair<int64_t, int64_t>> cellRanges(std::span<const std::array<double, 3>> points, double radius) const;
    // all()'s ranges of cell keys for `workers` readers.
    std::vector<std::pair<int64_t, int64_t>> wholeRanges(std::size_t workers) const;
    [[nodiscard]] size_t fiberCount() const;
    const ObjectCollection& store_;
    const CollectionTxn& txn_;
    std::string run_;
    double cellSize_ = 0.;
    mutable std::vector<StripFiberUuid> fibers_;  // empty until fibers()
    // preload(): per ordinal its stretch rows in `first` order, and the cells.
    std::vector<std::vector<ExtensionRow>> rows_;
    std::vector<double> spacing_;
    std::unordered_map<int64_t, std::vector<uint32_t>> cells_;
};

}  // namespace vc::objects
