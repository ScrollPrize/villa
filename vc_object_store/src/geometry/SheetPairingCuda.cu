// The sheet pairing's solve on a CUDA device (SheetPairing.hpp).
#include "geometry/SheetPairingCuda.hpp"
#include "geometry/CudaBackend.cuh"

#include <chrono>
#include <cmath>

namespace vc::geometry::sheet_pairing {

using winding_field::Buffer;
using winding_field::check;

namespace {

constexpr int maxLevels = 12;
constexpr int threads = 256;
unsigned blocksFor(int64_t n) { return unsigned((n + threads - 1) / threads); }

struct Level { float* u; float* m; float* v; float* g; int64_t rows, cols; int f; };
struct Levels { Level at[maxLevels]; int count; };

// The surface (full grid) and the unknowns (every s-th vertex of it in rows and columns).
struct Grid {
    int64_t rows, cols;  // surface grid
    const float* xyz;
    const float* nrm;
    const uint8_t* valid;
    int64_t urows, ucols;  // unknown grid
    int s;
    const uint8_t* uvalid;
    const uint8_t* noData;  // per unknown, bit k: no data terms on side k; null: none
};

struct Weights { float side, normal, smooth, fold, floor, inverse; };

__device__ inline float3 f3(const float* p) { return make_float3(p[0], p[1], p[2]); }
__device__ inline float3 operator+(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ inline float3 operator-(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ inline float3 operator*(float3 a, float s) { return make_float3(a.x * s, a.y * s, a.z * s); }
__device__ inline float dot3(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

// The cell of a real grid position (bilinear corner indices and weights), false unless inside and its four vertices valid.
__device__ bool cellAt(int64_t rows, int64_t cols, const uint8_t* valid, float c, float r, int64_t (&i)[4], float (&w)[4])
{
    if (!(c >= 0 && r >= 0 && c <= float(cols - 1) && r <= float(rows - 1))) return false;
    const int64_t c0 = min(int64_t(floorf(c)), cols - 2), r0 = min(int64_t(floorf(r)), rows - 2);
    const float fc = c - float(c0), fr = r - float(r0);
    i[0] = r0 * cols + c0; i[1] = i[0] + 1; i[2] = i[0] + cols; i[3] = i[2] + 1;
    if (!valid[i[0]] || !valid[i[1]] || !valid[i[2]] || !valid[i[3]]) return false;
    w[0] = (1 - fc) * (1 - fr); w[1] = fc * (1 - fr); w[2] = (1 - fc) * fr; w[3] = fc * fr;
    return true;
}
__device__ inline float3 blend(const float* v, const int64_t (&i)[4], const float (&w)[4])
{
    return f3(v + 3 * i[0]) * w[0] + f3(v + 3 * i[1]) * w[1] + f3(v + 3 * i[2]) * w[2] + f3(v + 3 * i[3]) * w[3];
}

// Position and unit normal at a real surface-grid position (bilinear), false unless its cell's four vertices are valid.
__device__ bool sample(const Grid& g, float c, float r, float3& q, float3& nq)
{
    int64_t i[4];
    float w[4];
    if (!cellAt(g.rows, g.cols, g.valid, c, r, i, w)) return false;
    q = blend(g.xyz, i, w);
    const float3 n = blend(g.nrm, i, w);
    const float l = sqrtf(dot3(n, n));
    if (!(l > 0)) return false;
    nq = n * (1 / l);
    return true;
}

// The pair's data energy for surface vertex (c, r) at P, n_P on side `sign` with offset (dc, dr); false without a partner.
__device__ bool dataEnergy(const Grid& g, const Weights& w, float3 p, float3 np, float sign, float c, float r, float dc, float dr, float& sideE, float& normalE)
{
    float3 q, nq;
    if (!sample(g, c + dc, r + dr, q, nq)) return false;
    const float3 d = q - p;
    if (dot3(d, np) * sign <= 0) return false;
    const float cosine = dot3(np, nq);
    float3 m = np + nq * (cosine < 0 ? -1.f : 1.f);
    const float lm = sqrtf(dot3(m, m));
    if (!(lm > 0)) return false;
    m = m * (1 / lm);
    const float3 perp = d - m * dot3(d, m);
    sideE = w.side * dot3(perp, perp);
    normalE = w.normal * (1 - fabsf(cosine));
    return true;
}

// d (4 floats per unknown: +n column, row, -n column, row; surface-grid cells) = sum over the levels of their bilinear fields.
__global__ void compose(Levels L, int64_t rows, int64_t cols, float* d)
{
    const int64_t n = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= rows * cols) return;
    const int64_t r = n / cols, c = n % cols;
    float out[4] = {0, 0, 0, 0};
    for (int l = 0; l < L.count; ++l) {
        const Level& lv = L.at[l];
        const float x = float(c) / float(lv.f), y = float(r) / float(lv.f);
        const int64_t x0 = min(int64_t(x), lv.cols - 2 < 0 ? 0 : lv.cols - 2), y0 = min(int64_t(y), lv.rows - 2 < 0 ? 0 : lv.rows - 2);
        const float fx = lv.cols > 1 ? x - float(x0) : 0, fy = lv.rows > 1 ? y - float(y0) : 0;
        const int64_t x1 = min(x0 + 1, lv.cols - 1), y1 = min(y0 + 1, lv.rows - 1);
        for (int k = 0; k < 4; ++k)
            out[k] += (1 - fx) * (1 - fy) * lv.u[4 * (y0 * lv.cols + x0) + k] + fx * (1 - fy) * lv.u[4 * (y0 * lv.cols + x1) + k] +
                      (1 - fx) * fy * lv.u[4 * (y1 * lv.cols + x0) + k] + fx * fy * lv.u[4 * (y1 * lv.cols + x1) + k];
    }
    for (int k = 0; k < 4; ++k) d[4 * n + k] = out[k];
}

__device__ inline bool uok(const Grid& g, int64_t r, int64_t c) { return r >= 0 && c >= 0 && r < g.urows && c < g.ucols && g.uvalid[r * g.ucols + c]; }

// Determinant of I + grad d over the unknown cell at (r, c) of side k (forward differences, per surface cell).
__device__ bool cellDet(const Grid& g, const float* d, int k, int64_t r, int64_t c, float& det, float& a, float& b, float& cc, float& e)
{
    if (!uok(g, r, c) || !uok(g, r, c + 1) || !uok(g, r + 1, c)) return false;
    const float inv = 1.f / float(g.s);
    const float* d0 = d + 4 * (r * g.ucols + c) + 2 * k;
    const float* dx = d + 4 * (r * g.ucols + c + 1) + 2 * k;
    const float* dy = d + 4 * ((r + 1) * g.ucols + c) + 2 * k;
    a = 1 + (dx[0] - d0[0]) * inv; b = (dy[0] - d0[0]) * inv; cc = (dx[1] - d0[1]) * inv; e = 1 + (dy[1] - d0[1]) * inv;
    det = a * e - b * cc;
    return true;
}

// Per unknown: the gradient of every term by d (4 floats), its energies (side, normal, smooth, fold, inverse) and
// whether it has a partner on either side.
__global__ void gradient(Grid g, Weights w, const float* d, float* grad, float* energy, uint8_t* paired)
{
    const int64_t n = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= g.urows * g.ucols) return;
    const int64_t r = n / g.ucols, c = n % g.ucols;
    const int64_t fr = r * g.s, fc = c * g.s, fi = fr * g.cols + fc;
    float gr[4] = {0, 0, 0, 0}, en[5] = {0, 0, 0, 0, 0};
    uint8_t pairedHere = 0;
    if (g.uvalid[n]) {
        const float3 p = f3(g.xyz + 3 * fi), np = f3(g.nrm + 3 * fi);
        const float inv = 1.f / float(g.s);
        for (int k = 0; k < 2; ++k) {
            const float sign = k ? -1.f : 1.f;
            const float dc = d[4 * n + 2 * k], dr = d[4 * n + 2 * k + 1];
            float se, ne;
            const bool partner = !(g.noData && (g.noData[n] >> k) & 1) && dataEnergy(g, w, p, np, sign, float(fc), float(fr), dc, dr, se, ne);
            if (partner) {
                pairedHere |= uint8_t(1 << k);
                en[0] += se; en[1] += ne;
                const float h = 0.25f;
                float s1, n1, s2, n2;
                if (dataEnergy(g, w, p, np, sign, float(fc), float(fr), dc + h, dr, s1, n1) && dataEnergy(g, w, p, np, sign, float(fc), float(fr), dc - h, dr, s2, n2))
                    gr[2 * k] += (s1 + n1 - s2 - n2) / (2 * h);
                if (dataEnergy(g, w, p, np, sign, float(fc), float(fr), dc, dr + h, s1, n1) && dataEnergy(g, w, p, np, sign, float(fc), float(fr), dc, dr - h, s2, n2))
                    gr[2 * k + 1] += (s1 + n1 - s2 - n2) / (2 * h);
                // Inverse consistency against the other side's map (on the unknown grid), held fixed.
                const float x = (float(fc) + dc) * inv, y = (float(fr) + dr) * inv;
                if (x >= 0 && y >= 0 && x <= float(g.ucols - 1) && y <= float(g.urows - 1)) {
                    const int64_t x0 = min(int64_t(x), g.ucols - 2), y0 = min(int64_t(y), g.urows - 2);
                    if (uok(g, y0, x0) && uok(g, y0, x0 + 1) && uok(g, y0 + 1, x0) && uok(g, y0 + 1, x0 + 1)) {
                        const float fx = x - float(x0), fy = y - float(y0);
                        const int o = 2 * (1 - k);
                        float back[2];
                        for (int q = 0; q < 2; ++q)
                            back[q] = (1 - fx) * (1 - fy) * d[4 * (y0 * g.ucols + x0) + o + q] + fx * (1 - fy) * d[4 * (y0 * g.ucols + x0 + 1) + o + q] +
                                      (1 - fx) * fy * d[4 * ((y0 + 1) * g.ucols + x0) + o + q] + fx * fy * d[4 * ((y0 + 1) * g.ucols + x0 + 1) + o + q];
                        const float rc = dc + back[0], rr = dr + back[1];
                        en[4] += w.inverse * (rc * rc + rr * rr);
                        gr[2 * k] += 2 * w.inverse * rc; gr[2 * k + 1] += 2 * w.inverse * rr;
                    }
                }
            }
            // Membrane smoothness over the edges to the valid neighbouring unknowns (each edge's energy counted once).
            const int64_t nb[4][2] = {{r, c + 1}, {r + 1, c}, {r, c - 1}, {r - 1, c}};
            for (int q = 0; q < 4; ++q) {
                if (!uok(g, nb[q][0], nb[q][1])) continue;
                const int64_t m = nb[q][0] * g.ucols + nb[q][1];
                const float ec = dc - d[4 * m + 2 * k], er = dr - d[4 * m + 2 * k + 1];
                gr[2 * k] += 2 * w.smooth * ec; gr[2 * k + 1] += 2 * w.smooth * er;
                if (q < 2) en[2] += w.smooth * (ec * ec + er * er);
            }
            // Fold barrier: the cells at (r, c), (r, c - 1), (r - 1, c) use this unknown.
            float det, a, b, cc, e;
            if (cellDet(g, d, k, r, c, det, a, b, cc, e) && det < w.floor) {
                const float q = -2 * w.fold * (w.floor - det) * inv;
                en[3] += w.fold * (w.floor - det) * (w.floor - det);
                gr[2 * k] += q * (-e + cc); gr[2 * k + 1] += q * (-a + b);
            }
            if (cellDet(g, d, k, r, c - 1, det, a, b, cc, e) && det < w.floor) {
                const float q = -2 * w.fold * (w.floor - det) * inv;
                gr[2 * k] += q * e; gr[2 * k + 1] += q * (-b);
            }
            if (cellDet(g, d, k, r - 1, c, det, a, b, cc, e) && det < w.floor) {
                const float q = -2 * w.fold * (w.floor - det) * inv;
                gr[2 * k] += q * (-cc); gr[2 * k + 1] += q * a;
            }
        }
    }
    for (int k = 0; k < 4; ++k) grad[4 * n + k] = gr[k];
    for (int k = 0; k < 5; ++k) energy[5 * n + k] = en[k];
    paired[n] = pairedHere;
}

// A level's gradient: the unknowns' gradient gathered with the bilinear (tent) weights of its upsampling.
__global__ void gather(Level lv, const float* grad, int64_t rows, int64_t cols)
{
    const int64_t n = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= lv.rows * lv.cols) return;
    const int64_t i = n / lv.cols, j = n % lv.cols;
    float out[4] = {0, 0, 0, 0};
    const int64_t f = lv.f;
    for (int64_t r = max(int64_t(0), (i - 1) * f + 1); r <= min(rows - 1, (i + 1) * f - 1 + (lv.rows == 1 ? rows : 0)); ++r) {
        const float y = float(r) / float(f);
        const int64_t y0 = min(int64_t(y), lv.rows - 2 < 0 ? 0 : lv.rows - 2);
        const float fy = lv.rows > 1 ? y - float(y0) : 0;
        const float wy = i == y0 ? 1 - fy : i == min(y0 + 1, lv.rows - 1) ? fy : 0;
        if (wy == 0) continue;
        for (int64_t c = max(int64_t(0), (j - 1) * f + 1); c <= min(cols - 1, (j + 1) * f - 1 + (lv.cols == 1 ? cols : 0)); ++c) {
            const float x = float(c) / float(f);
            const int64_t x0 = min(int64_t(x), lv.cols - 2 < 0 ? 0 : lv.cols - 2);
            const float fx = lv.cols > 1 ? x - float(x0) : 0;
            const float wx = j == x0 ? 1 - fx : j == min(x0 + 1, lv.cols - 1) ? fx : 0;
            if (wx == 0) continue;
            for (int k = 0; k < 4; ++k) out[k] += wx * wy * grad[4 * (r * cols + c) + k];
        }
    }
    for (int k = 0; k < 4; ++k) lv.g[4 * n + k] = out[k];
}

__global__ void adam(Level lv, float rate, float b1, float b2, float c1, float c2)
{
    const int64_t n = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= 4 * lv.rows * lv.cols) return;
    const float g = lv.g[n];
    lv.m[n] = b1 * lv.m[n] + (1 - b1) * g;
    lv.v[n] = b2 * lv.v[n] + (1 - b2) * g * g;
    const float mh = lv.m[n] / c1, vh = lv.v[n] / c2;
    lv.u[n] -= rate * mh / (sqrtf(vh) + 1e-12f);
}

struct EnergyAt {
    const float* e; int k;
    __host__ __device__ double operator()(int64_t n) const { return double(e[5 * n + k]); }
};
struct PairedAt {
    const uint8_t* p; int bit;
    __host__ __device__ double operator()(int64_t n) const { return (p[n] >> bit) & 1 ? 1. : 0.; }
};

// Measuring the solved pairs: per vertex and side its half thickness and why bits (SheetPairing.hpp).
struct MeasureGrid {
    int64_t rows, cols;
    const float* xyz;
    const float* nrm;
    const uint8_t* valid;
    const uint8_t* surfaceValid;
    const float* d[2];
    float* h[2];
    uint8_t* why[2];
};
struct MeasureParams { float minGap, inverseTol, foldFloor, share; float turn[2]; };

__global__ void measure(MeasureGrid g, MeasureParams p)
{
    const int64_t n = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= g.rows * g.cols) return;
    for (int k = 0; k < 2; ++k) { g.h[k][n] = 0; g.why[k][n] = 0; }
    if (!g.valid[n]) return;
    const int64_t r = n / g.cols, c = n % g.cols;
    const float3 P = f3(g.xyz + 3 * n), N = f3(g.nrm + 3 * n);
    for (int k = 0; k < 2; ++k) {
        const float sign = k ? -1.f : 1.f;
        const float* d = g.d[k];
        const float dc = d[2 * n], dr = d[2 * n + 1];
        const float x = float(c) + dc, y = float(r) + dr;
        int64_t i[4];
        float w[4];
        const float along = cellAt(g.rows, g.cols, g.surfaceValid, x, y, i, w) ? dot3(blend(g.xyz, i, w) - P, N) * sign : 0.f;
        if (!(along > 0)) { g.why[k][n] = NoPartner; continue; }
        g.h[k][n] = along / 2;
        uint8_t bad = 0;
        if (along < p.minGap) bad |= Gap;
        if (!(dc * p.turn[k] > 0) || fabsf(dc - p.turn[k]) > p.share * fabsf(p.turn[k])) bad |= Turn;
        // The other side's offset at the partner, bilinear (cell clamped into the grid).
        const int64_t x0 = min(max(int64_t(floorf(x)), int64_t(0)), g.cols - 2), y0 = min(max(int64_t(floorf(y)), int64_t(0)), g.rows - 2);
        const float fx = x - float(x0), fy = y - float(y0);
        const float* o = g.d[1 - k];
        float back[2];
        for (int q = 0; q < 2; ++q)
            back[q] = (1 - fy) * ((1 - fx) * o[2 * (y0 * g.cols + x0) + q] + fx * o[2 * (y0 * g.cols + x0 + 1) + q]) +
                      fy * ((1 - fx) * o[2 * ((y0 + 1) * g.cols + x0) + q] + fx * o[2 * ((y0 + 1) * g.cols + x0 + 1) + q]);
        if (hypotf(dc + back[0], dr + back[1]) > p.inverseTol) bad |= Inverse;
        if (c + 1 < g.cols && r + 1 < g.rows && g.valid[n + 1] && g.valid[n + g.cols]) {
            const float a = 1 + d[2 * (n + 1)] - dc, b = d[2 * (n + g.cols)] - dc;
            const float cc = d[2 * (n + 1) + 1] - dr, e = 1 + d[2 * (n + g.cols) + 1] - dr;
            if (a * e - b * cc < p.foldFloor) bad |= Fold;
        }
        g.why[k][n] = bad;
    }
}

// Dilation of the unreliable bits by a square window: along rows (from why), then along columns.
__global__ void dilateRows(const uint8_t* why, uint8_t* out, int64_t rows, int64_t cols, int64_t radius)
{
    const int64_t n = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= rows * cols) return;
    const int64_t r = n / cols, c = n % cols;
    uint8_t any = 0;
    for (int64_t q = max(int64_t(0), c - radius); q <= min(cols - 1, c + radius) && !any; ++q) any = (why[r * cols + q] & ~NoPartner) ? 1 : 0;
    out[n] = any;
}
__global__ void dilateCols(const uint8_t* in, uint8_t* out, int64_t rows, int64_t cols, int64_t radius)
{
    const int64_t n = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= rows * cols) return;
    const int64_t r = n / cols, c = n % cols;
    uint8_t any = 0;
    for (int64_t q = max(int64_t(0), r - radius); q <= min(rows - 1, r + radius) && !any; ++q) any = in[q * cols + c];
    out[n] = any;
}

// The T and rho data with their weights.
__global__ void thicknessData(const float* hIn, const float* hOut, const uint8_t* usedIn, const uint8_t* usedOut, int64_t n, float* T, float* Tw, float* rho, float* rw)
{
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const bool a = usedIn[i], b = usedOut[i];
    const float hi = hIn[i], ho = hOut[i];
    T[i] = 0; Tw[i] = 0; rho[i] = 0; rw[i] = 0;
    if (a && b) { T[i] = hi + ho; Tw[i] = 1; rho[i] = hi / (hi + ho); rw[i] = 1; }
    else if (a) { T[i] = 2 * hi; Tw[i] = 1; }
    else if (b) { T[i] = 2 * ho; Tw[i] = 1; }
}

// Separable normalised blur: numerator and denominator along rows (from v, w), then along columns.
__global__ void blurRows(const float* v, const float* w, const float* kern, int radius, int64_t rows, int64_t cols, float* num, float* den)
{
    const int64_t n = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= rows * cols) return;
    const int64_t r = n / cols, c = n % cols;
    float a = 0, b = 0;
    for (int k = -radius; k <= radius; ++k) {
        const int64_t q = c + k;
        if (q < 0 || q >= cols) continue;
        const int64_t j = r * cols + q;
        a += kern[k + radius] * (v[j] * w[j]); b += kern[k + radius] * w[j];
    }
    num[n] = a; den[n] = b;
}
// Along columns; where the blur holds more than `least` weight, v becomes its normalised value and fw 1, else fw 0.
__global__ void blurCols(const float* num, const float* den, const float* kern, int radius, int64_t rows, int64_t cols, float least, float* v, float* fw)
{
    const int64_t n = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= rows * cols) return;
    const int64_t r = n / cols, c = n % cols;
    float a = 0, b = 0;
    for (int k = -radius; k <= radius; ++k) {
        const int64_t q = r + k;
        if (q < 0 || q >= rows) continue;
        const int64_t j = q * cols + c;
        a += kern[k + radius] * num[j]; b += kern[k + radius] * den[j];
    }
    if (b > least) { v[n] = a / b; fw[n] = 1; }
    else fw[n] = 0;
}

// Push-pull: a level's 2 x 2 weighted mean (pull), and the bilinear push of the coarser level into the unweighted part.
__global__ void pull(const float* v, const float* w, int64_t rows, int64_t cols, float* cv, float* cw, int64_t hr, int64_t hc)
{
    const int64_t n = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= hr * hc) return;
    const int64_t y = n / hc, x = n % hc;
    float sv = 0, sw = 0;
    for (int64_t r = 2 * y; r < min(rows, 2 * y + 2); ++r)
        for (int64_t c = 2 * x; c < min(cols, 2 * x + 2); ++c) {
            const float wt = w[r * cols + c];
            if (!(wt > 0)) continue;
            sw += wt; sv += wt * v[r * cols + c];
        }
    cv[n] = sw > 0 ? sv / sw : 0.f;
    cw[n] = sw;
}
__global__ void push(float* v, const float* w, int64_t rows, int64_t cols, const float* cv, int64_t hr, int64_t hc)
{
    const int64_t n = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= rows * cols) return;
    const int64_t r = n / cols, c = n % cols;
    const float wt = fminf(1.f, w[n] > 0 ? w[n] : 0.f);
    if (wt >= 1) return;
    const float y = fminf(fmaxf((float(r) - .5f) / 2, 0.f), float(hr - 1)), x = fminf(fmaxf((float(c) - .5f) / 2, 0.f), float(hc - 1));
    const int64_t y0 = min(int64_t(y), max(hr - 2, int64_t(0))), x0 = min(int64_t(x), max(hc - 2, int64_t(0)));
    const int64_t y1 = min(y0 + 1, hr - 1), x1 = min(x0 + 1, hc - 1);
    const float fy = y - float(y0), fx = x - float(x0);
    const float up = (1 - fy) * ((1 - fx) * cv[y0 * hc + x0] + fx * cv[y0 * hc + x1]) + fy * ((1 - fx) * cv[y1 * hc + x0] + fx * cv[y1 * hc + x1]);
    v[n] = wt > 0 ? wt * v[n] + (1 - wt) * up : up;
}

__global__ void ratioDecay(float* rho, const uint8_t* distance, int64_t n, float decay)
{
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    rho[i] = 0.5f + (rho[i] - 0.5f) * expf(-float(distance[i]) / decay);
}

// Push-pull fill of v (weights w) in place on the device: values with weight > 0 kept, the others from the pyramid.
void pushPullDevice(Buffer<float>& v, const Buffer<float>& w, int64_t rows, int64_t cols)
{
    struct Lv { Buffer<float> v, w; int64_t rows, cols; };
    std::vector<Lv> pyramid;
    const float* fv = v.data();
    const float* fwt = w.data();
    int64_t r = rows, c = cols;
    while (r > 1 || c > 1) {
        const int64_t hr = (r + 1) / 2, hc = (c + 1) / 2;
        Lv next{Buffer<float>(size_t(hr * hc)), Buffer<float>(size_t(hr * hc)), hr, hc};
        pull<<<blocksFor(hr * hc), threads, 0, winding_field::stream>>>(fv, fwt, r, c, next.v.data(), next.w.data(), hr, hc);
        pyramid.push_back(std::move(next));
        fv = pyramid.back().v.data(); fwt = pyramid.back().w.data();
        r = hr; c = hc;
    }
    for (std::size_t l = pyramid.size(); l-- > 0;) {
        float* lvV = l ? pyramid[l - 1].v.data() : v.data();
        const float* lvW = l ? pyramid[l - 1].w.data() : w.data();
        const int64_t lr = l ? pyramid[l - 1].rows : rows, lc = l ? pyramid[l - 1].cols : cols;
        push<<<blocksFor(lr * lc), threads, 0, winding_field::stream>>>(lvV, lvW, lr, lc, pyramid[l].v.data(), pyramid[l].rows, pyramid[l].cols);
    }
}

}  // namespace

SheetMeasure measureCuda(std::int64_t rows, std::int64_t cols, const std::vector<float>& xyz, const std::vector<float>& normals,
                         const std::vector<std::uint8_t>& valid, const std::vector<std::uint8_t>& surfaceValid,
                         const std::array<std::vector<float>, 2>& offsets, const SheetMeasureOptions& o)
{
    check(cudaSetDevice(o.device), "cudaSetDevice");
    const int64_t n = rows * cols;
    winding_field::CudaBackend backend;
    auto dXyz = backend.upload(xyz);
    auto dNrm = backend.upload(normals);
    auto dValid = backend.upload(valid);
    auto dSurface = backend.upload(surfaceValid);
    auto d0 = backend.upload(offsets[0]);
    auto d1 = backend.upload(offsets[1]);
    Buffer<float> h0{static_cast<size_t>(n)}, h1{static_cast<size_t>(n)};
    Buffer<uint8_t> why0{static_cast<size_t>(n)}, why1{static_cast<size_t>(n)}, rowsDilated{static_cast<size_t>(n)}, dilated{static_cast<size_t>(n)};
    const MeasureGrid g{rows, cols, dXyz.data(), dNrm.data(), dValid.data(), dSurface.data(), {d0.data(), d1.data()}, {h0.data(), h1.data()}, {why0.data(), why1.data()}};
    const MeasureParams p{float(o.minGap), float(o.inverseTol), float(o.foldFloor), float(o.turnShare), {float(o.turn[0]), float(o.turn[1])}};
    measure<<<blocksFor(n), threads, 0, winding_field::stream>>>(g, p);
    SheetMeasure m;
    for (int k = 0; k < 2; ++k) {
        m.h[size_t(k)].resize(size_t(n)); m.why[size_t(k)].resize(size_t(n)); m.dilated[size_t(k)].resize(size_t(n));
        dilateRows<<<blocksFor(n), threads, 0, winding_field::stream>>>(k ? why1.data() : why0.data(), rowsDilated.data(), rows, cols, o.dilate);
        dilateCols<<<blocksFor(n), threads, 0, winding_field::stream>>>(rowsDilated.data(), dilated.data(), rows, cols, o.dilate);
        check(cudaGetLastError(), "sheet measure kernels");
        backend.fetch(k ? h1 : h0, size_t(n), m.h[size_t(k)].data());
        backend.fetch(k ? why1 : why0, size_t(n), m.why[size_t(k)].data());
        backend.fetch(dilated, size_t(n), m.dilated[size_t(k)].data());
    }
    return m;
}

void halfThicknessCuda(std::int64_t rows, std::int64_t cols, const std::array<std::vector<float>, 2>& h,
                       const std::array<std::vector<std::uint8_t>, 2>& used, const std::vector<std::uint8_t>& distance,
                       const HalfThicknessOptions& o, std::vector<float>& T, std::vector<float>& rho)
{
    check(cudaSetDevice(o.device), "cudaSetDevice");
    const int64_t n = rows * cols;
    const auto in = size_t(o.inSide), out = 1 - in;
    winding_field::CudaBackend backend;
    auto hIn = backend.upload(h[in]);
    auto hOut = backend.upload(h[out]);
    auto usedIn = backend.upload(used[in]);
    auto usedOut = backend.upload(used[out]);
    auto dDistance = backend.upload(distance);
    Buffer<float> dT{static_cast<size_t>(n)}, Tw{static_cast<size_t>(n)}, dRho{static_cast<size_t>(n)}, rw{static_cast<size_t>(n)}, num{static_cast<size_t>(n)}, den{static_cast<size_t>(n)}, fw{static_cast<size_t>(n)};
    thicknessData<<<blocksFor(n), threads, 0, winding_field::stream>>>(hIn.data(), hOut.data(), usedIn.data(), usedOut.data(), n, dT.data(), Tw.data(), dRho.data(), rw.data());
    const int radius = int(std::ceil(3 * o.sigma));
    std::vector<float> kern(size_t(2 * radius + 1));
    for (int k = -radius; k <= radius; ++k) kern[size_t(k + radius)] = o.sigma > 0 ? float(std::exp(-double(k * k) / (2 * o.sigma * o.sigma))) : (k == 0 ? 1.f : 0.f);
    float full = 0;
    for (const float k : kern) full += k;
    full *= full;
    auto dKern = backend.upload(kern);
    for (auto* field : {&dT, &dRho}) {
        const Buffer<float>& weight = field == &dT ? Tw : rw;
        blurRows<<<blocksFor(n), threads, 0, winding_field::stream>>>(field->data(), weight.data(), dKern.data(), radius, rows, cols, num.data(), den.data());
        blurCols<<<blocksFor(n), threads, 0, winding_field::stream>>>(num.data(), den.data(), dKern.data(), radius, rows, cols, .01f * full, field->data(), fw.data());
        pushPullDevice(*field, fw, rows, cols);
    }
    ratioDecay<<<blocksFor(n), threads, 0, winding_field::stream>>>(dRho.data(), dDistance.data(), n, float(o.decay));
    check(cudaGetLastError(), "half thickness kernels");
    T.resize(size_t(n)); rho.resize(size_t(n));
    backend.fetch(dT, size_t(n), T.data());
    backend.fetch(dRho, size_t(n), rho.data());
}

void solveCuda(std::int64_t rows, std::int64_t cols, const std::vector<float>& xyz, const std::vector<float>& normals,
               const std::vector<std::uint8_t>& valid, std::array<std::vector<float>, 2>& offsets, const SheetPairingOptions& o,
               SheetPairingReport* report, const std::vector<std::uint8_t>& noData)
{
    const auto started = std::chrono::steady_clock::now();
    check(cudaSetDevice(o.device), "cudaSetDevice");
    if (o.levels > maxLevels) throw std::invalid_argument("sheet pairing: at most 12 levels");
    if (o.stride < 1) throw std::invalid_argument("sheet pairing: stride must be at least 1");
    if (o.checkEvery < 1) throw std::invalid_argument("sheet pairing: check_every must be at least 1");
    const int s = o.stride;
    const int64_t urows = (rows - 1) / s + 1, ucols = (cols - 1) / s + 1, un = urows * ucols;
    // The unknowns: every s-th surface vertex; their validity, no-data bits and start offsets.
    std::vector<uint8_t> uvalid(static_cast<size_t>(un)), unoData(noData.empty() ? size_t{0} : static_cast<size_t>(un));
    std::vector<float> start(size_t(4 * un));
    for (int64_t r = 0; r < urows; ++r)
        for (int64_t c = 0; c < ucols; ++c) {
            const auto u = size_t(r * ucols + c), f = size_t(r * s * cols + c * s);
            uvalid[u] = valid[f];
            if (!noData.empty()) unoData[u] = noData[f];
            for (int k = 0; k < 2; ++k) for (int q = 0; q < 2; ++q) start[4 * u + size_t(2 * k + q)] = offsets[size_t(k)][2 * f + size_t(q)];
        }
    winding_field::CudaBackend backend;
    auto dXyz = backend.upload(xyz);
    auto dNrm = backend.upload(normals);
    auto dValid = backend.upload(valid);
    auto dUvalid = backend.upload(uvalid);
    auto dNoData = backend.upload(unoData);
    Buffer<float> d(size_t(4 * un)), grad(size_t(4 * un)), energy(size_t(5 * un));
    Buffer<uint8_t> paired{size_t(un)};
    // The levels over the unknown grid; the finest starts as the start values, the others at 0.
    std::vector<Buffer<float>> store;
    Levels L{};
    L.count = o.levels;
    for (int l = 0; l < o.levels; ++l) {
        const int f = 1 << l;
        const int64_t lr = (urows - 1 + f - 1) / f + 1, lc = (ucols - 1 + f - 1) / f + 1;
        for (int k = 0; k < 4; ++k) store.emplace_back(size_t(4 * lr * lc));
        L.at[l] = {store[4 * l].data(), store[4 * l + 1].data(), store[4 * l + 2].data(), store[4 * l + 3].data(), lr, lc, f};
    }
    check(cudaMemcpy(L.at[0].u, start.data(), start.size() * sizeof(float), cudaMemcpyHostToDevice), "upload");
    const Grid g{rows, cols, dXyz.data(), dNrm.data(), dValid.data(), urows, ucols, s, dUvalid.data(), unoData.empty() ? nullptr : dNoData.data()};
    const Weights w{float(o.side), float(o.normal), float(o.smooth), float(o.fold), float(o.foldFloor), float(o.inverse)};
    double validCount = 0;
    for (const auto v : uvalid) validCount += v ? 1 : 0;
    const float b1 = 0.9f, b2 = 0.999f;
    double previous = -1;
    int step = 0;
    for (;; ++step) {
        compose<<<blocksFor(un), threads, 0, winding_field::stream>>>(L, urows, ucols, d.data());
        gradient<<<blocksFor(un), threads, 0, winding_field::stream>>>(g, w, d.data(), grad.data(), energy.data(), paired.data());
        // Every check_every steps: the means, and a stop once their sum changed by less than `tolerance` of it.
        if (step % o.checkEvery == 0 || step == o.steps) {
            SheetPairingStep at;
            at.step = step;
            double* terms[5] = {&at.side, &at.normal, &at.smooth, &at.fold, &at.inverse};
            for (int k = 0; k < 5; ++k) *terms[k] = backend.sum(un, EnergyAt{energy.data(), k});
            for (int k = 0; k < 2; ++k) at.paired[size_t(k)] = backend.sum(un, PairedAt{paired.data(), k}) / std::max(1., validCount);
            // Means: side, normal and inverse per pair; smooth and fold per valid unknown.
            const double pairs = std::max(1., (at.paired[0] + at.paired[1]) * validCount), vertices = std::max(1., validCount);
            at.side /= pairs; at.normal /= pairs; at.inverse /= pairs; at.smooth /= vertices; at.fold /= vertices;
            if (report) report->steps.push_back(at);
            if (o.tell)
                o.tell("pairing step " + std::to_string(step) + ", weighted means: side " + std::to_string(at.side) + ", normal " + std::to_string(at.normal) + ", inverse " + std::to_string(at.inverse) +
                       " per pair; smooth " + std::to_string(at.smooth) + ", fold " + std::to_string(at.fold) + " per vertex; paired +n " + std::to_string(100 * at.paired[0]) + " %, -n " + std::to_string(100 * at.paired[1]) + " %");
            const double total = at.side + at.normal + at.inverse + at.smooth + at.fold;
            const bool settled = previous >= 0 && std::abs(previous - total) <= o.tolerance * std::max(std::abs(previous), 1e-30);
            previous = total;
            if (settled || step >= o.steps) break;
        }
        const float c1 = 1 - std::pow(b1, float(step + 1)), c2 = 1 - std::pow(b2, float(step + 1));
        for (int l = 0; l < o.levels; ++l) {
            gather<<<blocksFor(L.at[l].rows * L.at[l].cols), threads, 0, winding_field::stream>>>(L.at[l], grad.data(), urows, ucols);
            adam<<<blocksFor(4 * L.at[l].rows * L.at[l].cols), threads, 0, winding_field::stream>>>(L.at[l], float(o.rate), b1, b2, c1, c2);
        }
    }
    check(cudaGetLastError(), "sheet pairing kernels");
    std::vector<float> out(size_t(4 * un));
    check(cudaMemcpy(out.data(), d.data(), out.size() * sizeof(float), cudaMemcpyDeviceToHost), "download");
    // Back on the surface grid: bilinear over the valid unknowns of each vertex's cell; a vertex with none keeps its start value.
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t c = 0; c < cols; ++c) {
            const float y = float(r) / float(s), x = float(c) / float(s);
            const int64_t y0 = std::min<int64_t>(int64_t(y), std::max<int64_t>(urows - 2, 0)), x0 = std::min<int64_t>(int64_t(x), std::max<int64_t>(ucols - 2, 0));
            const int64_t y1 = std::min(y0 + 1, urows - 1), x1 = std::min(x0 + 1, ucols - 1);
            const float fy = std::min(1.f, y - float(y0)), fx = std::min(1.f, x - float(x0));
            const int64_t corner[4] = {y0 * ucols + x0, y0 * ucols + x1, y1 * ucols + x0, y1 * ucols + x1};
            const float weight[4] = {(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy};
            float sum[4] = {0, 0, 0, 0}, total = 0;
            for (int q = 0; q < 4; ++q) {
                if (!uvalid[size_t(corner[q])] || weight[q] <= 0) continue;
                total += weight[q];
                for (int k = 0; k < 4; ++k) sum[k] += weight[q] * out[size_t(4 * corner[q] + k)];
            }
            if (!(total > 0)) continue;
            const auto f = size_t(r * cols + c);
            for (int k = 0; k < 2; ++k) for (int q = 0; q < 2; ++q) offsets[size_t(k)][2 * f + size_t(q)] = sum[2 * k + q] / total;
        }
    if (report) { report->seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(); report->stoppedAt = step; }
}

}
