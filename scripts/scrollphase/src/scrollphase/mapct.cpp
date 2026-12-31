// Covered-only triangle charts and trilinear native CT rays on a regular chunk
// grid.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#if defined(_WIN32)
#define SP_API __declspec(dllexport)
#else
#define SP_API __attribute__((visibility("default")))
#endif
extern "C" SP_API int raster(int n, int m, const double *pos, const double *uv,
                             const int32_t *tri, int h, int w, double pitch,
                             float *a, uint8_t *ok) {
  if (n < 3 || m < 1 || !pos || !uv || !tri || !a || !ok || h < 1 || w < 1 ||
      !(pitch > 0) || !std::isfinite(pitch) || int64_t(h) * w > 100000000)
    return 1;
  std::fill(ok, ok + int64_t(h) * w, 0);
  std::fill(a, a + int64_t(h) * w * 3, -1.f);
  for (int k = 0; k < n; k++) {
    for (int b = 0; b < 3; b++)
      if (!std::isfinite(pos[3LL * k + b]) || std::abs(pos[3LL * k + b]) > 1.e7)
        return 2;
    for (int b = 0; b < 2; b++)
      if (!std::isfinite(uv[2LL * k + b]) ||
          std::abs(uv[2LL * k + b] / pitch) > 1.e8)
        return 2;
  }
  constexpr double tol = 1.e-8;
  for (int t = 0; t < m; t++) {
    auto T = tri + 3LL * t;
    if (T[0] >= n || T[1] >= n || T[2] >= n || T[0] < 0 || T[1] < 0 || T[2] < 0)
      return 3;
    const double *p = uv + 2LL * T[0], *q = uv + 2LL * T[1],
                 *r = uv + 2LL * T[2];
    const double ux = q[0] - p[0], uy = q[1] - p[1], vx = r[0] - p[0],
                 vy = r[1] - p[1];
    const double det = ux * vy - uy * vx;
    if (!(det > 1.e-10))
      return 4;
    const int left =
        std::max(0, (int)std::ceil(std::min({p[0], q[0], r[0]}) / pitch - tol));
    const int right = std::min(
        w - 1, (int)std::floor(std::max({p[0], q[0], r[0]}) / pitch + tol));
    const int top =
        std::max(0, (int)std::ceil(std::min({p[1], q[1], r[1]}) / pitch - tol));
    const int bottom = std::min(
        h - 1, (int)std::floor(std::max({p[1], q[1], r[1]}) / pitch + tol));
    for (int row = top; row <= bottom; row++)
      for (int col = left; col <= right; col++) {
        const double x = col * pitch - p[0], y = row * pitch - p[1];
        const double u = (x * vy - y * vx) / det, v = (ux * y - uy * x) / det,
                     g = 1. - u - v;
        if (u < -tol || v < -tol || g < -tol)
          continue;
        int k = row * w + col;
        if (ok[k] == 2)
          continue;
        bool overlap = false;
        float temp[3];
        for (int c = 0; c < 3; c++) {
          temp[c] = float(g * pos[3LL * T[0] + c] + u * pos[3LL * T[1] + c] +
                          v * pos[3LL * T[2] + c]);
          if (ok[k] && std::abs(temp[c] - a[3LL * k + c]) > .01f)
            overlap = true;
        }
        for (int c = 0; c < 3; c++)
          a[3LL * k + c] = overlap ? -1.f : temp[c];
        ok[k] = overlap ? 2 : 1;
      }
  }
  return 0;
}
extern "C" SP_API int read_sparse(int Z, int Y, int X, int b,
                                  const uint8_t *const *grid, const float *p,
                                  const float *n, int m, int radius,
                                  uint8_t *out, uint8_t *status) {
  if (!grid || !p || !n || !out || !status || std::min({Z, Y, X, b, m}) < 1 ||
      radius < 0 || radius > 256 || b > 512 || std::max({Z, Y, X}) > 1000000)
    return 1;
  int nx = (X + b - 1) / b, ny = (Y + b - 1) / b;
  const int stride = b * b;
  auto locate = [&](int z, int y, int x) -> const uint8_t * {
    auto ptr = grid[(int64_t(z / b) * ny + y / b) * nx + x / b];
    if (ptr == nullptr)
      return nullptr;
    return ptr + ((z % b) * b + y % b) * b + x % b;
  };
  for (int i = 0; i < m; i++) {
    const float *a = p + 3LL * i, *d = n + 3LL * i;
    uint8_t s = 1;
    if (!std::isfinite(a[0] + a[1] + a[2] + d[0] + d[1] + d[2]))
      s = 0;
    for (int t = -radius; t <= radius && s == 1; t++) {
      const float x = a[0] + t * d[0], y = a[1] + t * d[1], z = a[2] + t * d[2];
      if (!(x >= 0 && y >= 0 && z >= 0 && x < X - 1 && y < Y - 1 &&
            z < Z - 1)) {
        s = 2;
        break;
      }
      const int j = int(x), k = int(y), l = int(z);
      float u = x - j, v = y - k, w = z - l;
      auto src = locate(l, k, j);
      if (!src) {
        s = 3;
        break;
      }
      float value = 0;
      if (j % b + 1 < b && k % b + 1 < b && l % b + 1 < b) {
        auto row = [&](const uint8_t *h) { return (1 - u) * h[0] + u * h[1]; };
        auto plane = [&](const uint8_t *h) {
          return (1 - v) * row(h) + v * row(h + b);
        };
        value = (1 - w) * plane(src) + w * plane(src + stride);
      } else {
        float val[8];
        for (int h = 0; h < 8; h++) {
          auto data = locate(l + h / 4, k + (h / 2) % 2, j + h % 2);
          if (!data) {
            s = 3;
            break;
          }
          val[h] = *data;
        }
        if (s != 1)
          break;
        auto row = [&](int a) { return (1 - u) * val[a] + u * val[a + 1]; };
        auto plane = [&](int a) { return (1 - v) * row(a) + v * row(a + 2); };
        value = (1 - w) * plane(0) + w * plane(4);
      }
      out[int64_t(t + radius) * m + i] =
          static_cast<uint8_t>(std::min(255, int(value + .5f)));
    }
    status[i] = s;
    if (s != 1)
      for (int z = 0; z < 2 * radius + 1; z++)
        out[int64_t(z) * m + i] = 0;
  }
  return 0;
}
