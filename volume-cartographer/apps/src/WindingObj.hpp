#pragma once
// Winding surfaces and fibers as OBJ files for a mesh viewer, in level-0 voxels (shared by the winding apps).

#include <vc_object_store/geometry/WindingSlab.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <vector>

// The surface's placed points and the quads between them.
inline void writeSurfaceObj(const std::filesystem::path& path, const vc::geometry::WindingSurface& surface)
{
    std::ofstream quads(path);
    quads.precision(9);
    std::vector<std::int64_t> number(surface.valid.size(), 0);
    std::int64_t vertices = 0;
    for (std::size_t i = 0; i < surface.valid.size(); ++i) {
        if (!surface.valid[i]) continue;
        number[i] = ++vertices;
        quads << "v " << surface.xyz[3*i] << ' ' << surface.xyz[3*i+1] << ' ' << surface.xyz[3*i+2] << '\n';
    }
    for (std::int64_t r = 0; r + 1 < surface.rows; ++r) for (std::int64_t c = 0; c + 1 < surface.columns; ++c) {
        const std::int64_t a = number[r*surface.columns + c], b = number[r*surface.columns + c + 1],
                           d = number[(r+1)*surface.columns + c], e = number[(r+1)*surface.columns + c + 1];
        if (a && b && d && e) quads << "f " << a << ' ' << b << ' ' << e << ' ' << d << '\n';
    }
    if (!quads.flush()) throw std::runtime_error("cannot write " + path.string());
}

// Points (xyz, 3 per point) as vertices, point k joined to point k + 1 where `joined(k)`: fibers as polylines.
inline void writeLinesObj(const std::filesystem::path& path, const std::vector<double>& xyz, const std::function<bool(std::size_t)>& joined)
{
    std::ofstream lines(path);
    lines.precision(9);
    const std::size_t count = xyz.size() / 3;
    for (std::size_t k = 0; k < count; ++k) lines << "v " << xyz[3*k] << ' ' << xyz[3*k+1] << ' ' << xyz[3*k+2] << '\n';
    for (std::size_t k = 0; k + 1 < count; ++k) if (joined(k)) lines << "l " << k + 1 << ' ' << k + 2 << '\n';
    if (!lines.flush()) throw std::runtime_error("cannot write " + path.string());
}
