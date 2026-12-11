#pragma once
// Builds the fiber cache (vc_object_store geometry/FiberCache.hpp) from a
// winding solve: the fibers it placed in its largest component, their strip
// samples with the normals signed inward and an integer winding per sample, the
// lift of V samples onto the H layer of their winding (from all samples), then
// the samples nearest every `spacing` voxels of arc (centred on each fiber's
// middle; a shorter fiber keeps its middle sample) kept, sorted into blocks with seam blocks split per side and umbilicus
// blocks dropped.
#include "vc/fiber_tracer/FiberNeighbourNormals.hpp"

#include <vc_object_store/geometry/FiberCache.hpp>
#include <vc_object_store/geometry/FiberWinding.hpp>

#include <nlohmann/json.hpp>

#include <array>
#include <filesystem>
#include <numbers>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace vc::fiber_graph {

struct FiberCacheBuildOptions {
    double spacing = 16.;       // arc between kept samples, voxels (centred on each fiber's middle; a shorter fiber keeps its middle sample)
    double maxGap = 48.;        // samples further apart than this are not bridged
    double liftReach = 75.;     // how far along a V normal an H crossing is looked for (ribbon half height)
    double liftUnit = 1. / 128.;  // voxels per stored lift unit
    // Only points with z in [first, second): a slab for development runs.
    std::optional<std::array<double, 2>> zRange;
    std::size_t workers = 32;
};

// One fiber of the solve: family 0 (H) or 1 (V), its solved winding at its
// first sample, and its samples in arc order with normals signed inward.
struct FiberCacheFiber {
    int family = 0;
    int64_t winding = 0;
    std::vector<fiber_tracer::FiberStripSample> samples;
};

// The arrays from fibers in memory. `report` (optional) receives counts and timings.
geometry::FiberCacheArrays buildFiberCacheArrays(std::span<const FiberCacheFiber> fibers, const geometry::WindingSeam& seam,
                                                 const FiberCacheBuildOptions& options, nlohmann::json* report = nullptr);

// Where a cache is built from: a winding store (its "winding" run, the strip
// samples of its "constraint_extraction" run signed by its "normal_sign" run,
// each chosen as selectFiberGraphRun does) and the umbilicus file the solve
// used. The winding handedness is read from the store's umbilicus records,
// else from the open-data catalog's orientation of the volume; unknown is an error.
struct FiberCacheSource {
    std::filesystem::path windingStore, umbilicus;
    std::optional<std::string> windingRun, stripRun, signRun;
};

// The cache at `cache` for `source` and `options`: reused when its key matches,
// built and written otherwise. Returns the report: "cached", "key", the build's
// counts and timings (from the file's provenance when reused) and "seconds".
nlohmann::json ensureFiberCache(const std::filesystem::path& cache, const FiberCacheSource& source,
                                const FiberCacheBuildOptions& options);

}  // namespace vc::fiber_graph
