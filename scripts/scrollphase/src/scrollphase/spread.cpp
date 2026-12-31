// Associate a voxel with the nearest observed papyrus point in a local
// ellipsoid.
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdint.h>
#if defined(_WIN32)
#define SP_API __declspec(dllexport)
#else
#define SP_API __attribute__((visibility("default")))
#endif
extern "C" SP_API int nearest_level(int nz, int ny, int nx, int count,
                                    const float *xyz, const float *normal,
                                    const float *penalty, int radius, float k,
                                    float *nearest, int32_t *best) {
  if (std::min({nz, ny, nx, count, radius}) < 1 || !xyz || !normal ||
      !penalty || !nearest || !best || radius > 100 || !std::isfinite(k) ||
      k < 0 || k > 400 || std::max({nz, ny, nx}) > 100000 ||
      (int64_t)nx * ny * nz > 2147483640)
    return 1;
  std::fill(nearest, nearest + nx * ny * nz,
            std::numeric_limits<float>::infinity());
  std::fill(best, best + nx * ny * nz, -1);
  for (int i = 0; i < count; i++) {
    const float *p = xyz + 3LL * i;
    const float *n = normal + 3LL * i;
    for (int a = 0; a < 3; a++)
      if (!std::isfinite(p[a]) || std::abs(p[a]) > 100000 ||
          !std::isfinite(n[a]))
        return 2;
    if (!std::isfinite(penalty[i]) || penalty[i] < 0)
      return 3;
    int x0 = std::max(0, (int)std::ceil(p[2] - radius)),
        x1 = std::min(nx - 1, (int)std::floor(p[2] + radius));
    for (int z = std::max(0, (int)std::ceil(p[0] - radius));
         z <= std::min(nz - 1, (int)std::floor(p[0] + radius)); z++) {
      const float dz = z - p[0];
      for (int y = std::max(0, (int)std::ceil(p[1] - radius));
           y <= std::min(ny - 1, (int)std::floor(p[1] + radius)); y++) {
        float dy = y - p[1];
        float plane = dz * n[0] + dy * n[1];
        float base = dz * dz + dy * dy + penalty[i];
        int line = (z * ny + y) * nx;
        for (int x = x0; x <= x1; x++) {
          float dx = x - p[2], v = plane + dx * n[2];
          float d = base + dx * dx + k * v * v;
          if (d < nearest[line + x]) {
            nearest[line + x] = d;
            best[line + x] = i;
          }
        }
      }
    }
  }
  return 0;
}
