#pragma once
// The volume's shape in the fiber winding pipeline stages. No stage takes a
// shape as a setting: a stage that needs it takes the CT volume's locator
// (`volume_locator`), reads the level-0 grid from the volume's metadata and
// compares the grids its other inputs state against it.
#include <vc_reader/zarr.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace fiber_pipeline {
inline std::string gridText(const std::array<int64_t, 3>& zyx)
{
    return std::to_string(zyx[0]) + "x" + std::to_string(zyx[1]) + "x" + std::to_string(zyx[2]) + " (z, y, x)";
}

// The level-0 grid (z, y, x) of the volume at `locator`, from its metadata alone.
inline std::array<int64_t, 3> volumeShapeZYX(const std::string& locator)
{
    for (const auto& level : vcr::zarr::pyramidLevels(locator, {})) {
        if (level.level != 0) continue;
        const auto& shape = level.meta.shape;
        if (shape.size() != 3) throw std::invalid_argument("volume " + locator + ": level 0 is not a 3D array");
        return {int64_t(shape[0]), int64_t(shape[1]), int64_t(shape[2])};
    }
    throw std::invalid_argument("volume " + locator + " has no level 0");
}

// Throws when the base grid `stated` by the input `what` is not the volume's.
template <typename Shape>
void requireVolumeShape(const std::array<int64_t, 3>& volume, const Shape& stated, const std::string& what)
{
    const std::array<int64_t, 3> zyx{int64_t(stated[0]), int64_t(stated[1]), int64_t(stated[2])};
    if (zyx != volume) throw std::invalid_argument(what + " states the grid " + gridText(zyx) + ", the volume is " + gridText(volume));
}

// Throws when the grid of `cell` volume voxels per cell at `path` (the input
// `what`) does not cover the volume: its shape must be ceil(volume / cell).
inline void requireVolumeCellGrid(const std::array<int64_t, 3>& volume, const std::string& path, double cell, const std::string& what)
{
    const auto shape = vcr::zarr::openArray(path, {}).meta.shape;
    if (shape.size() != 3) throw std::invalid_argument(what + " is not a 3D array");
    std::array<int64_t, 3> grid{}, expected{};
    for (int a = 0; a < 3; ++a) {
        grid[a] = int64_t(shape[a]);
        expected[a] = int64_t(std::ceil(double(volume[a]) / cell));
    }
    if (grid != expected)
        throw std::invalid_argument(what + " has the grid " + gridText(grid) + "; cells of " + std::to_string(cell) +
                                    " voxels over the volume " + gridText(volume) + " give " + gridText(expected));
}
}  // namespace fiber_pipeline
