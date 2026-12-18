#pragma once
// Vertex normals of a grid surface (rows x cols vertices, 3 floats each), on the host and on CUDA devices.
#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define VC_GRID_NORMALS_HD __host__ __device__
#else
#define VC_GRID_NORMALS_HD
#endif

namespace vc::geometry {

// The unit normal at vertex (r, c): column difference x row difference, each centred where both neighbours are valid,
// one-sided where only one is; false (out untouched) at an invalid vertex, one without a neighbour in a direction, or a
// degenerate cross product.
VC_GRID_NORMALS_HD inline bool gridNormal(const float* xyz, const std::uint8_t* valid, std::int64_t rows, std::int64_t cols, std::int64_t r, std::int64_t c, float* out)
{
    const std::int64_t i = r * cols + c;
    if (!valid[i]) return false;
    float d[2][3];
    for (int a = 0; a < 2; ++a) {
        const std::int64_t step = a ? cols : 1, at = a ? r : c, extent = a ? rows : cols;
        const bool before = at > 0 && valid[i - step], after = at + 1 < extent && valid[i + step];
        if (!before && !after) return false;
        const std::int64_t hi = after ? i + step : i, lo = before ? i - step : i;
        const float scale = before && after ? 0.5f : 1.f;
        for (int k = 0; k < 3; ++k) d[a][k] = (xyz[3 * hi + k] - xyz[3 * lo + k]) * scale;
    }
    const float n[3] = {d[0][1] * d[1][2] - d[0][2] * d[1][1], d[0][2] * d[1][0] - d[0][0] * d[1][2], d[0][0] * d[1][1] - d[0][1] * d[1][0]};
    const float l = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    if (!(l > 0)) return false;
    for (int k = 0; k < 3; ++k) out[k] = n[k] / l;
    return true;
}

}

#undef VC_GRID_NORMALS_HD
