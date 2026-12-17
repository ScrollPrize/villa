#include <climits>
#include <cstring>
#include <cmath>
#include <vector>

#include "common/interp_core.hpp"
#include "common/motion_core.hpp"
#include "cuda_utils.cuh"
#include "vc_tomography/kernels.hpp"

namespace vc_tomography::cuda {

namespace {
constexpr int kSide = kBackprojectTile;   // a block computes one tile of kSide x kSide pixels
constexpr int kTX = 16, kTY = 16;         // its threads, each with the pixels kTX / kTY apart on the two axes
constexpr int kPX = kSide / kTX, kPY = kSide / kTY, kPix = kPX * kPY, kThreads = kTX * kTY;
static_assert(kPX * kTX == kSide && kPY * kTY == kSide, "the threads' pixels fill the tile");
static_assert(kTX % 8 == 0 && kTY % 4 == 0, "a warp's threads take a patch of 8 x 4 pixels");
constexpr int kMaxAngles = kThreads;      // angles staged in shared memory per pass, at most (a thread places one)
// of a block's shared memory for the staged bins. More holds more angles a pass, but fewer blocks then run at once on
// a multiprocessor: 14 KB measured fastest on an RTX 5090 (10 and 20 KB take 3 to 6 % longer)
constexpr int kSharedBytes = 14 << 10;
constexpr int kNoWindow = INT_MIN;          // an angle none of the tile's pixels reads

// The widest stretch of a row's bins the pixels of a tile read at one angle: the tile's own extent along the row,
// `guard` bins either side (what the beam's divergence and the rounding of a position move a pixel by), the
// kernel's taps.
template <int K>
int window_bins(float us, float guard) {
    return static_cast<int>(std::ceil(static_cast<double>(us) * (kSide - 1) * 1.41421357 + 2.0 * guard)) + interp_core::tap_count<K>() + 2;
}

// What a block keeps of an angle of a pass, in shared memory. The positions are counted from the tile's first pixel
// and from the first bin of the angle's window, so that they are small numbers: a pixel's position is then right to
// 1e-5 of a bin, where the same sum on the slice's own coordinates (thousands of bins) rounds it to 5e-4.
struct AngleHead {
    float a, b;   // a parallel beam: cos, sin x the bins per column; a fan: cos, sin
    float u0;     // the tile's first pixel, in bins from the bin `base` (floor of the window's lowest position)
    int first;    // the first bin staged (base, or for the kernels of taps base + the first tap), or kNoWindow
};
struct FanHead {
    float p0;     // the tile's first pixel along the beam (x sin - y cos)
    float f0;     // its column + 1/2 from col0: floor(f0 + a pixel's column from the first pixel's) is the pixel's place in the window
    int col0;     // the first column of the fan's window
    int pad;
};
constexpr int kFanBins = 48;   // columns of the fan staged per angle: a tile's extent along a row (44 at most) and its ends
// bytes of an angle in shared memory beside its window of the row: its heads, of this pass and of the next, and its
// window of the fan
template <bool FAN, bool MOTION = false>
constexpr int kHeadBytes = 2 * static_cast<int>(sizeof(AngleHead)) + (FAN ? 2 * static_cast<int>(sizeof(FanHead)) +
    (MOTION ? 3 : 1) * kFanBins * static_cast<int>(sizeof(float)) : 0);

// What the heads of an angle are made from, the same for every tile (angle_consts, on the host in double precision).
// Positions are 64-bit integers in units of kUnit of a bin (or of a column): the first pixel of the tile (bx, by) lies
// at bx ax + by ay + b exactly, where the same sum in single precision would round it to 5e-4 of a bin and in double
// precision would wait for the few double precision units a consumer GPU has.
constexpr double kFixed = 4294967296.0;                // units per bin
constexpr float kUnit = 2.3283064365386963e-10f;       // 1 / kFixed
struct AngleConst {
    long long ax, ay, b;     // bins: of a tile along x, along y; of the tile (0, 0)'s first pixel
    long long lo, hi;        // bins: from a tile's first pixel to the lowest and highest position of its pixels, the guard included
    long long cx, cy, c;     // a fan, columns: as ax, ay, b, the last with the lowest pixel's offset and 1/2 added
    long long dmin;          // a fan, columns: the lowest pixel's offset from the first
    float a, s;              // AngleHead::a, b
};

// the heads of an angle for the tile (bx, by), whose first pixel is (xa, ya) from the axis
template <int K, bool FAN>
__device__ __forceinline__ void angle_heads(const AngleConst& q, int bx, int by, float xa, float ya, long long reach_lo, long long reach_end,
                                            AngleHead& h, FanHead& f) {
    constexpr bool poly = K == interp_core::BSpline3;
    const long long u = bx * q.ax + by * q.ay + q.b;   // the first pixel's bin
    const long long lo = u + q.lo, hi = u + q.hi;
    h.a = q.a;
    h.b = q.s;
    if (hi < reach_lo || lo >= reach_end) {   // none of the tile's pixels reads the row
        h.u0 = 0.f;
        h.first = kNoWindow;
    } else {
        const long long base = lo >> 32;   // (floor)
        h.u0 = static_cast<float>(u - base * 4294967296LL) * kUnit;
        // (the first bin staged: the interval that holds the lowest position, or its first tap)
        h.first = static_cast<int>(base) + (poly ? 0 : interp_core::tap_lo<K>());
    }
    if (FAN) {
        // the table's column of a pixel: floor(its column + 1/2), counted from col0, one below the lowest
        const long long at = bx * q.cx + by * q.cy + q.c;
        const long long col0 = (at >> 32) - 1;
        f.p0 = __fmaf_rn(xa, q.s, -__fmul_rn(ya, q.a));
        f.f0 = static_cast<float>(at - q.dmin - col0 * 4294967296LL) * kUnit;
        f.col0 = static_cast<int>(col0);
        f.pad = 0;
    }
}

// A block computes one tile of 32 x 32 pixels, G angles at a pass. For each angle it first copies the bins of the
// angle's row that the tile's pixels read into shared memory (their positions lie between those of the tile's corner
// pixels, to `guard` bins: W bins hold them), then every pixel takes its value from there: the bins are fetched from
// the sinogram once for the tile rather than once for every pixel, and an angle at which the whole tile lies off
// the detector is skipped. The order of the sums is that of one pixel at a time.
// What is staged of a bin: the row's value there (a pixel combines the kernel's taps: combine_taps), or for the cubic
// B-spline the polynomial of the interval that starts at the bin (bspline3_polynomial: a pixel evaluates it at its
// fraction, three multiply-adds; equal to the taps' combination to rounding). Bins beyond the row's ends are staged
// as zeros (the row's taps there), so a pixel reads its window without asking whether it is on the detector.
// A pixel's position is that of the tile's first pixel (angle_heads, exact) plus the pixel's offset in the tile
// times the angle's cosine and sine. The heads of a pass are computed by a few threads while the others compute the
// pixels of the pass before it.
// FAN: a diverging beam (BackprojectParams::fan; `fan` its n_fan columns on the device): the columns of the table
// that the tile reads at the angle are staged as well (FanHead), times the bins per column.
// MOTION adds a shared column offset and TA fraction to the fan table.
// Z reuses the same ray and interpolation weights for the six neighbouring
// row differences. Tiles without axial displacement run with Z=false.
template <int K, bool FAN, bool MOTION, bool Z>
__global__ void backproject_kernel(const float* __restrict__ sino, const AngleConst* __restrict__ consts,
                                   float* __restrict__ slice, int n_angles, int n_det, int ny, int nx,
                                   float scale, float c, int x0, int y0, bool clip,
                                   float r2, float us, const int32_t* __restrict__ tiles, int ntx, int tx0, int ty0,
                                   const float* __restrict__ fan, int n_fan, int G, int W,
                                   motion::Rays rays, motion::Neighbours neighbours) {
    constexpr bool poly = K == interp_core::BSpline3;
    constexpr int E = poly ? 4 : 1;     // floats staged per bin
    // (2, G) AngleHead; a fan: (2, G) FanHead, (G, kFanBins) the fan's windows; (G, W) the rows' windows
    extern __shared__ float4 s_mem[];
    AngleHead* const s_head = reinterpret_cast<AngleHead*>(s_mem);
    FanHead* const s_fhead = reinterpret_cast<FanHead*>(s_head + 2 * G);
    float* const s_fwin = reinterpret_cast<float*>(s_fhead + (FAN ? 2 * G : 0));
    float* const s_win = reinterpret_cast<float*>(s_mem + (static_cast<size_t>(G) * kHeadBytes<FAN, MOTION> + sizeof(float4) - 1) / sizeof(float4));
    float* const s_adj = s_win + G * W * E;
    constexpr int nz = 2 * motion::radius;
    const int Wz = W + (poly ? 3 : 0);
    // the block's tile: (blockIdx.x, blockIdx.y) of the slice's tiles (BackprojectTiles), or entry blockIdx.x of the
    // tile list; its first pixel in the grid
    const int bx = tiles ? tiles[blockIdx.x] % ntx : blockIdx.x, by = tiles ? tiles[blockIdx.x] / ntx : blockIdx.y;
    const int gx = (tx0 + bx) * kSide, gy = (ty0 + by) * kSide;
    // The thread's first pixel in the tile, (px, py) of its first kTX x kTY pixels: the 32 threads of a warp take a
    // patch of 8 x 4 pixels, not a strip of them (the bins a warp reads at an angle then lie closer together).
    const int tid = threadIdx.y * kTX + threadIdx.x;
    const int px = tid / 32 % (kTX / 8) * 8 + tid % 8, py = tid / 32 / (kTX / 8) * 4 + tid % 32 / 8;
    float dx[kPix], dy[kPix], acc[kPix];   // the thread's pixels from the tile's first one; their sums
    ptrdiff_t at[kPix];                    // their places in the slice (-1: outside it)
    unsigned inside = 0;                   // bit j: pixel j is computed
    motion::Displacement disp[kPix]{};
    float sums[kPix][nz]{};
#pragma unroll
    for (int j = 0; j < kPix; ++j) {
        const int ox = px + (j % kPX) * kTX, oy = py + (j / kPX) * kTY;
        const int ix = gx + ox - x0, iy = gy + oy - y0;   // in the slice
        const float x = static_cast<float>(gx + ox) - c, y = static_cast<float>(gy + oy) - c;
        const bool in_slice = ix >= 0 && ix < nx && iy >= 0 && iy < ny;
        at[j] = in_slice ? static_cast<ptrdiff_t>(iy) * nx + ix : -1;
        if (in_slice && (!clip || x * x + y * y <= r2)) inside |= 1u << j;
        dx[j] = static_cast<float>(ox);
        dy[j] = static_cast<float>(oy);
        acc[j] = 0.f;
        if (MOTION && in_slice) disp[j] = motion::at(rays, gx + ox, gy + oy);
    }
    const bool any = inside != 0;
    // (the same for every thread of the block: no pixel of the tile is computed)
    {
        __shared__ int s_any;
        if (tid == 0) s_any = 0;
        __syncthreads();
        if (any) s_any = 1;
        __syncthreads();
        if (!s_any) {
#pragma unroll
            for (int j = 0; j < kPix; ++j)
                if (at[j] >= 0) slice[at[j]] = 0.f;
            return;
        }
    }
    // the tile's first pixel from the axis; the row's reach in units
    const float xa = static_cast<float>(gx) - c, ya = static_cast<float>(gy) - c;
    const long long reach_lo = static_cast<long long>(interp_core::reach_lo<K>()) * 4294967296LL;
    const long long reach_end = (n_det + static_cast<long long>(interp_core::reach_hi<K>())) * 4294967296LL;
    const auto heads = [&](int a, int slot) {   // of angle a, into `slot` of the heads
        AngleHead h;
        FanHead f;
        angle_heads<K, FAN>(consts[a], MOTION ? bx + tx0 : bx, MOTION ? by + ty0 : by, xa, ya, reach_lo, reach_end, h, f);
        s_head[slot] = h;
        if (FAN) s_fhead[slot] = f;
    };
    if (tid < min(G, n_angles)) heads(tid, tid);
    const float inv_w = 1.f / static_cast<float>(W);
    const float inv_z = 1.f / static_cast<float>(Wz);
    for (int a0 = 0, cur = 0; a0 < n_angles; a0 += G, cur ^= G) {   // (cur: where this pass's heads are, 0 or G)
        const int na = min(G, n_angles - a0);
        __syncthreads();   // (the heads of this pass are there, and the pixels of the pass before are done)
        for (int i = tid; i < na * W; i += kThreads) {   // bins outside the row are 0, as its taps there
            const int k = static_cast<int>((static_cast<float>(i) + 0.5f) * inv_w), first = s_head[cur + k].first;   // (i / W)
            if (first == kNoWindow) continue;
            const int b = first + (i - k * W);
            const float* row = sino + static_cast<size_t>(a0 + k) * n_det;
            if (poly) {
                if (b >= 1 && b + 2 < n_det) interp_core::bspline3_polynomial(row[b - 1], row[b], row[b + 1], row[b + 2], s_win + static_cast<size_t>(i) * E);
                else interp_core::bspline3_polynomial(interp_core::tap(row, n_det, b - 1), interp_core::tap(row, n_det, b), interp_core::tap(row, n_det, b + 1),
                                                      interp_core::tap(row, n_det, b + 2), s_win + static_cast<size_t>(i) * E);
            } else {
                s_win[i] = interp_core::tap(row, n_det, b);
            }
        }
        if (Z) {
            for (int i = tid; i < na * Wz; i += kThreads) {
                const int k = static_cast<int>((static_cast<float>(i) + 0.5f) * inv_z);
                const int start = s_head[cur + k].first;
                if (start == kNoWindow) continue;
                const int b = start + i - k * Wz - (poly ? 1 : 0);
                const size_t at = static_cast<size_t>(a0 + k) * n_det;
#pragma unroll
                for (int z = 0; z < nz; ++z) s_adj[z * G * Wz + i] = interp_core::tap(neighbours.delta[z] + at, n_det, b);
            }
        }
        if (FAN) {
            for (int i = tid; i < na * kFanBins; i += kThreads) {   // (the ends' values beyond the table: fan_column)
                const int k = i / kFanBins;
                if (s_head[cur + k].first == kNoWindow) continue;
                const int col = s_fhead[cur + k].col0 + (i - k * kFanBins);
                const int j = col < 0 ? 0 : (col >= n_fan ? n_fan - 1 : col);
                if (MOTION) {
                    const auto m = rays.columns[j];
                    const auto v = rays.views[a0 + k];
                    s_fwin[i] = (fan[j] - (v.angle + m.share * v.ta_angle)) * us;
                    s_fwin[i + G * kFanBins] = (m.shift + v.shift + m.share * v.ta_shift) * us;
                    s_fwin[i + 2 * G * kFanBins] = m.share * us;
                } else s_fwin[i] = fan[j] * us;
            }
        }
        __syncthreads();
        if (tid < min(G, n_angles - a0 - G)) heads(a0 + G + tid, (cur ^ G) + tid);   // the next pass's
        if (!any) continue;
        for (int k = 0; k < na; ++k) {
            const AngleHead h = s_head[cur + k];
            if (h.first == kNoWindow) continue;
            const float* win = s_win + static_cast<ptrdiff_t>(k) * W * E;   // (bin base + i of the row is at win + i E)
            const FanHead f = FAN ? s_fhead[cur + k] : FanHead{};
            const float* fw = s_fwin + (FAN ? k * kFanBins : 0);
#pragma unroll
            for (int j = 0; j < kPix; ++j) {
                float u;   // the pixel's position in bins from `base`
                if (FAN) {
                    const float d = __fmaf_rn(dx[j], h.a, __fmul_rn(dy[j], h.b));    // its column from the first pixel's
                    const float e = __fmaf_rn(dx[j], h.b, -__fmul_rn(dy[j], h.a));   // its place along the beam
                    const int col = static_cast<int>(f.f0 + d);
                    u = __fmaf_rn(fw[col], f.p0 + e, __fmaf_rn(d, us, h.u0));
                    if (MOTION) {
                        u += fw[col + G * kFanBins];
                        u += fw[col + 2 * G * kFanBins] * __fmaf_rn(disp[j].x, h.a, __fmul_rn(disp[j].y, h.b));
                    }
                } else {
                    u = __fmaf_rn(dx[j], h.a, __fmaf_rn(dy[j], h.b, h.u0));
                }
                const int i = static_cast<int>(u);
                const float w = u - static_cast<float>(i);
                if (poly) {
                    const float4 p = *reinterpret_cast<const float4*>(win + i * E);
                    acc[j] += __fmaf_rn(__fmaf_rn(__fmaf_rn(p.w, w, p.z), w, p.y), w, p.x);
                } else {
                    acc[j] += interp_core::combine_taps<K>(win + i, w);
                }
                if (Z) {
                    float weights[6];
                    interp_core::tap_weights<K>(w, weights);
#pragma unroll
                    for (int z = 0; z < nz; ++z) {
                        const float* adj = s_adj + (z * G + k) * Wz + i;
                        float a = 0;
#pragma unroll
                        for (int t = 0; t < interp_core::tap_count<K>(); ++t) a += adj[t] * weights[t];
                        sums[j][z] += a;
                    }
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < kPix; ++j) {
        if (Z && disp[j].z != 0) acc[j] = motion::vertical(acc[j], sums[j], disp[j].z);
        if (at[j] >= 0) slice[at[j]] = (inside >> j & 1u) ? acc[j] * scale : 0.f;
    }
}

// AngleConst of every angle: `b` for the grid's tile that holds the slice's first pixel, (p.x0, p.y0) of a grid centred at c
std::vector<AngleConst> angle_consts(const float* angles, int n_angles, const BackprojectParams& p, float c, float guard) {
    std::vector<AngleConst> out(n_angles);
    const BackprojectTiles tiles(1, 1, p.x0, p.y0);   // (the grid's tile of the slice's first pixel)
    const double us = p.u_scale, xf = static_cast<double>(tiles.tx0 * kSide) - c, yf = static_cast<double>(tiles.ty0 * kSide) - c;
    const auto units = [](double v) { return std::llround(v * kFixed); };
    for (int i = 0; i < n_angles; ++i) {
        const double cs = std::cos(static_cast<double>(angles[i])), sn = std::sin(static_cast<double>(angles[i]));
        AngleConst& q = out[i];
        q.a = static_cast<float>(p.fan ? cs : cs * us);
        q.s = static_cast<float>(p.fan ? sn : sn * us);
        const double at = xf * cs + yf * sn + static_cast<double>(p.rot_center);   // the first pixel's column
        if (!std::isfinite(at)) {   // (an angle that is not a number: no pixel reads its row)
            q.ax = q.ay = q.b = q.cx = q.cy = q.c = q.dmin = 0;
            q.lo = LLONG_MAX / 4;
            q.hi = LLONG_MIN / 4;
            continue;
        }
        // the offsets of a tile's pixels along the row: between those of its corners
        const double ex = (kSide - 1) * cs, ey = (kSide - 1) * sn;
        const double dmin = std::min(ex, 0.0) + std::min(ey, 0.0), dmax = std::max(ex, 0.0) + std::max(ey, 0.0);
        q.ax = units(kSide * cs * us);
        q.ay = units(kSide * sn * us);
        q.b = units(at * us);
        q.lo = units(dmin * us - guard);
        q.hi = units(dmax * us + guard);
        q.cx = units(kSide * cs);
        q.cy = units(kSide * sn);
        q.c = units(at + dmin + 0.5);
        q.dmin = units(dmin);
    }
    return out;
}

// How far a pixel's position may lie from where the parallel beam's exact arithmetic puts it, in bins: the fan's term
// (the largest fan x the farthest pixel of the slice's tiles from the axis), and the rounding of the position where it
// is not computed operation by operation as the tile's corners are. (backproject and backproject_adjoint: the windows
// and the bins the positions are counted from depend on it)
float position_guard(const BackprojectParams& p, const BackprojectTiles& all, float c, motion::Rays rays = {}, int count = 0) {
    double far = 0, fan_max = 0;
    for (int q = 0; q < 4; ++q)
        far = std::max(far, std::hypot(static_cast<double>((all.tx0 + (q & 1 ? all.ntx : 0)) * kSide) - c, static_cast<double>((all.ty0 + (q & 2 ? all.nty : 0)) * kSide) - c));
    for (int i = 0; i < (p.fan ? p.n_fan : 0); ++i) fan_max = std::max(fan_max, std::fabs(static_cast<double>(p.fan[i])));
    double extra = 0;
    if (rays.views) {
        double angular = 0, horizontal = 0, column = 0, displacement = 0;
        for (int i = 0; i < count; ++i) {
            const auto v = rays.views[i];
            angular = std::max(angular, double(std::abs(v.angle) + std::abs(v.ta_angle)));
            horizontal = std::max(horizontal, double(std::abs(v.shift) + std::abs(v.ta_shift)));
        }
        for (int i = 0; i < p.n_fan; ++i) column = std::max(column, std::abs(double(rays.columns[i].shift)));
        for (int i = 0; i < rays.pitch * rays.pitch; ++i)
            displacement = std::max(displacement, std::hypot(double(rays.field[i].x), double(rays.field[i].y)));
        extra = angular * far + horizontal + column + displacement;
    }
    const double reach = (far + std::fabs(static_cast<double>(p.rot_center)) + fan_max * far) * p.u_scale;
    return static_cast<float>((fan_max * far + extra) * p.u_scale + 16 * 1.2e-7 * reach + 0.01);
}

// Partition the requested tiles once on the host. A bilinear field that
// vanishes at all the nodes touching a tile vanishes throughout that tile.
// The single-row kernel needs less shared memory and fewer registers.
int axial_tiles(const BackprojectTiles& all, const int32_t* tiles, motion::Rays rays, std::vector<int32_t>& order) {
    static_assert(kSide % motion::spacing == 0);
    constexpr int cells = kSide / motion::spacing;
    int first = 0, last = int(order.size());
    for (int i = 0; i < int(order.size()); ++i) {
        const int tile = tiles ? tiles[i] : i;
        const int x = (tile % all.ntx + all.tx0) * cells;
        const int y = (tile / all.ntx + all.ty0) * cells;
        bool active = false;
        for (int a = y; a <= y + cells && a < rays.pitch; ++a)
            for (int b = x; b <= x + cells && b < rays.pitch; ++b)
                active |= rays.field[a * rays.pitch + b].z != 0;
        order[active ? first++ : --last] = tile;
    }
    return first;
}
}  // namespace

static void project(const float* sino, const float* angles_host, float* slice, int n_angles, int n_det, int ny, int nx,
                    const BackprojectParams& p, void* stream, motion::Rays rays, motion::Neighbours neighbours) {
    const float c = p.center >= 0.f ? p.center : 0.5f * static_cast<float>(std::max(nx, ny) - 1);
    const float r = p.clip_radius >= 0.f ? p.clip_radius : c;
    cudaStream_t s = as_stream(stream);
    // (kept between calls: one slice after another on the calling thread, each finished before it returns)
    thread_local DeviceBuffer<AngleConst> d_cs;
    thread_local DeviceBuffer<int32_t> d_tiles;
    thread_local DeviceBuffer<float> d_fan;
    thread_local ThreadScratch scratch(d_cs, d_tiles, d_fan);
    if (p.fan && p.n_fan < 1) throw Error("backproject: a fan without columns");
    if (p.fan) {
        d_fan.ensure(static_cast<size_t>(p.n_fan));
        VC_TOMOGRAPHY_CUDA_CHECK(cudaMemcpyAsync(d_fan.data(), p.fan, p.n_fan * sizeof(float), cudaMemcpyHostToDevice, s));
    }
    const BackprojectTiles all(ny, nx, p.x0, p.y0);
    const int ntx = all.ntx, nty = all.nty;
    dim3 block(kTX, kTY), grid(ntx, nty);
    const int32_t* tiles = nullptr;
    std::vector<int32_t> ordered;
    int axial = 0;
    if (p.tiles || neighbours.delta[0]) {
        if (p.tiles) VC_TOMOGRAPHY_CUDA_CHECK(cudaMemsetAsync(slice, 0, static_cast<size_t>(ny) * nx * sizeof(float), s));
        const int count = p.tiles ? p.n_tiles : ntx * nty;
        if (count <= 0) {
            VC_TOMOGRAPHY_CUDA_CHECK(cudaStreamSynchronize(s));
            return;
        }
        const int32_t* host = p.tiles;
        if (neighbours.delta[0]) {
            ordered.resize(count);
            axial = axial_tiles(all, p.tiles, rays, ordered);
            host = ordered.data();
        }
        d_tiles.ensure(count);
        VC_TOMOGRAPHY_CUDA_CHECK(cudaMemcpyAsync(d_tiles.data(), host, count * sizeof(int32_t), cudaMemcpyHostToDevice, s));
        tiles = d_tiles.data();
        grid = dim3(count, 1);
    }
    // Fit, validation patches and output crops must use the same window
    // origins. Changing the guard changes rounding of the fractional bin.
    auto origin = p;
    if (rays.views) origin.x0 = origin.y0 = 0;
    const int n = rays.views ? int(2 * c + 1) : 0;
    const float guard = position_guard(p, rays.views ? BackprojectTiles(n, n, 0, 0) : all, c, rays, n_angles);
    if (rays.views) {
        thread_local DeviceBuffer<motion::Column> columns;
        thread_local DeviceBuffer<motion::View> views;
        thread_local DeviceBuffer<motion::Displacement> field;
        thread_local DeviceBuffer<motion::Weights> weights;
        thread_local ThreadScratch storage(columns, views, field, weights);
        columns.upload(rays.columns, p.n_fan, s);
        views.upload(rays.views, n_angles, s);
        if (rays.field) {
            field.upload(rays.field, rays.pitch * rays.pitch, s);
            weights.upload(rays.weights, motion::spacing * motion::spacing, s);
        }
        rays = {columns.data(), views.data(), rays.field ? field.data() : nullptr, rays.pitch, weights.data()};
    }
    if (!(p.u_scale > 0.f) || !std::isfinite(guard)) throw Error("backproject: a row scale that is not positive, or a fan that is not finite");
    const std::vector<AngleConst> consts = angle_consts(angles_host, n_angles, origin, c, guard);
    d_cs.ensure(consts.size());
    VC_TOMOGRAPHY_CUDA_CHECK(cudaMemcpyAsync(d_cs.data(), consts.data(), consts.size() * sizeof(AngleConst), cudaMemcpyHostToDevice, s));
    const auto launch = [&](auto kernel, auto use_fan, auto motion_mode, auto vertical) {
        constexpr int K = decltype(kernel)::value;
        constexpr bool fan = decltype(use_fan)::value, moves = decltype(motion_mode)::value, z = decltype(vertical)::value;
        constexpr int header = kHeadBytes<fan, moves>, bytes = z ? 32 << 10 : kSharedBytes;
        const int W = window_bins<K>(p.u_scale, guard);
        const int bins = W * (K == interp_core::BSpline3 ? 4 : 1) + (z ? 2 * motion::radius * (W + (K == interp_core::BSpline3 ? 3 : 0)) : 0);
        const int per_angle = header + bins * int(sizeof(float));
        const int G = std::min(kMaxAngles, (bytes - int(sizeof(float4))) / per_angle);
        if (G < 1) throw Error("backproject: the beam's divergence moves a pixel by more bins of a row than a tile can stage");
        const size_t shared = (static_cast<size_t>(G) * header + sizeof(float4) - 1) / sizeof(float4) * sizeof(float4) +
                              static_cast<size_t>(G) * (per_angle - header);
        backproject_kernel<K, fan, moves, z><<<grid, block, shared, s>>>(sino, d_cs.data(), slice, n_angles, n_det, ny, nx,
            p.scale, c, p.x0, p.y0, p.clip_outer_circle, r * r, p.u_scale, tiles, ntx, all.tx0, all.ty0,
            p.fan ? d_fan.data() : nullptr, p.n_fan, G, W, rays, neighbours);
    };
    interp_core::dispatch_interp(p.interp, "backproject", [&](auto k) {
        constexpr std::true_type yes{};
        constexpr std::false_type no{};
        if (axial) {
            const int remaining = int(grid.x) - axial;
            grid.x = axial;
            launch(k, yes, yes, yes);
            if (!remaining) return;
            VC_TOMOGRAPHY_CUDA_CHECK(cudaGetLastError());
            grid.x = remaining;
            tiles += axial;
        }
        if (rays.views) launch(k, yes, yes, no);
        else if (p.fan) launch(k, yes, no, no);
        else launch(k, no, no, no);
    });
    VC_TOMOGRAPHY_CUDA_CHECK(cudaGetLastError());
    VC_TOMOGRAPHY_CUDA_CHECK(cudaStreamSynchronize(s));  // the slice is complete on return
}

void backproject(const float* sino, const float* angles, float* slice, int n_angles,
                 int n_det, int ny, int nx, const BackprojectParams& p, void* stream) {
    project(sino, angles, slice, n_angles, n_det, ny, nx, p, stream, {}, {});
}

void motion_backproject(const float* sino, const float* angles, float* slice, int na, int nd, int ny, int nx,
                        const BackprojectParams& bp, motion::Rays rays, motion::Neighbours neighbours) {
    project(sino, angles, slice, na, nd, ny, nx, bp, nullptr, rays, neighbours);
}

// ------------------------------------------------------------ the transpose
namespace {
constexpr int kAdjSharedBytes = 24 << 10;   // a block's shared memory for its angles' windows of sums
constexpr int kAdjSlack = 8;                // bins of a window beyond W (the taps of its last positions)

// max |v| over n values as the bits of a float (non-negative floats order as their bits), into *out
__global__ void max_abs_bits_kernel(const float* v, size_t n, unsigned* out) {
    unsigned m = 0;
    VC_TOMOGRAPHY_GRID_STRIDE(i, n) m = max(m, __float_as_uint(fabsf(v[i])));
    for (int o = 16; o > 0; o /= 2) m = max(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) atomicMax(out, m);
}

__global__ void fixed_to_float_kernel(const unsigned long long* in, float* out, size_t n, double unit) {
    VC_TOMOGRAPHY_GRID_STRIDE(i, n) out[i] = static_cast<float>(static_cast<double>(static_cast<long long>(in[i])) * unit);
}

// backproject_kernel transposed. A block takes the same tile; for each angle of a pass every computed pixel finds its
// position exactly as backproject_kernel does (the same heads, the same operations) and adds its value x scale x the
// weight of each tap, in units of `unit` (1 / inv_unit) rounded to integers, into the angle's window of sums in shared
// memory; the windows are then added into the rows' sums in global memory. Integer sums do not depend on the order of
// the additions. The window of an angle starts at the bin the forward stages first, less one for the cubic B-spline
// (whose interval at bin b reads b - 1 .. b + 2).
template <int K, bool FAN>
__global__ void backproject_adjoint_kernel(const float* __restrict__ slice, const AngleConst* __restrict__ consts,
                                           unsigned long long* __restrict__ sums, int n_angles, int n_det, int ny, int nx,
                                           float scale, float c, int x0, int y0, bool clip, float r2, float us,
                                           const int32_t* __restrict__ tiles, int ntx, int tx0, int ty0,
                                           const float* __restrict__ fan, int n_fan, int G, int Wa, float inv_unit) {
    constexpr bool poly = K == interp_core::BSpline3;
    const int T = interp_core::tap_count<K>();
    extern __shared__ float4 s_mem[];
    AngleHead* const s_head = reinterpret_cast<AngleHead*>(s_mem);
    FanHead* const s_fhead = reinterpret_cast<FanHead*>(s_head + G);
    unsigned long long* const s_win = reinterpret_cast<unsigned long long*>(
        s_mem + (static_cast<size_t>(G) * (sizeof(AngleHead) + sizeof(FanHead)) + sizeof(float4) - 1) / sizeof(float4));
    const int bx = tiles ? tiles[blockIdx.x] % ntx : blockIdx.x, by = tiles ? tiles[blockIdx.x] / ntx : blockIdx.y;
    const int gx = (tx0 + bx) * kSide, gy = (ty0 + by) * kSide;
    const int tid = threadIdx.y * kTX + threadIdx.x;
    const int px = tid / 32 % (kTX / 8) * 8 + tid % 8, py = tid / 32 / (kTX / 8) * 4 + tid % 32 / 8;
    float dx[kPix], dy[kPix], val[kPix];   // the thread's pixels from the tile's first one; their values x scale (0: none)
    bool any = false;
#pragma unroll
    for (int j = 0; j < kPix; ++j) {
        const int ox = px + (j % kPX) * kTX, oy = py + (j / kPX) * kTY;
        const int ix = gx + ox - x0, iy = gy + oy - y0;
        const float x = static_cast<float>(gx + ox) - c, y = static_cast<float>(gy + oy) - c;
        const bool in = ix >= 0 && ix < nx && iy >= 0 && iy < ny && (!clip || x * x + y * y <= r2);
        val[j] = in ? slice[static_cast<ptrdiff_t>(iy) * nx + ix] * scale : 0.f;
        any |= val[j] != 0.f;
        dx[j] = static_cast<float>(ox);
        dy[j] = static_cast<float>(oy);
    }
    {
        __shared__ int s_any;
        if (tid == 0) s_any = 0;
        __syncthreads();
        if (any) s_any = 1;
        __syncthreads();
        if (!s_any) return;
    }
    const float xa = static_cast<float>(gx) - c, ya = static_cast<float>(gy) - c;
    const long long reach_lo = static_cast<long long>(interp_core::reach_lo<K>()) * 4294967296LL;
    const long long reach_end = (n_det + static_cast<long long>(interp_core::reach_hi<K>())) * 4294967296LL;
    for (int a0 = 0; a0 < n_angles; a0 += G) {
        const int na = min(G, n_angles - a0);
        __syncthreads();   // (the windows of the pass before are added)
        if (tid < na) {
            AngleHead h;
            FanHead f;
            angle_heads<K, FAN>(consts[a0 + tid], bx, by, xa, ya, reach_lo, reach_end, h, f);
            s_head[tid] = h;
            if (FAN) s_fhead[tid] = f;
        }
        for (int i = tid; i < na * Wa; i += kThreads) s_win[i] = 0ull;
        __syncthreads();
        if (any) {
            for (int k = 0; k < na; ++k) {
                const AngleHead h = s_head[k];
                if (h.first == kNoWindow) continue;
                const FanHead f = FAN ? s_fhead[k] : FanHead{};
                unsigned long long* const win = s_win + static_cast<size_t>(k) * Wa;
                const int bin0 = poly ? h.first - 1 : h.first;   // the window's first bin
#pragma unroll
                for (int j = 0; j < kPix; ++j) {
                    if (val[j] == 0.f) continue;
                    float u;   // as backproject_kernel
                    if (FAN) {
                        const float d = __fmaf_rn(dx[j], h.a, __fmul_rn(dy[j], h.b));
                        const float e = __fmaf_rn(dx[j], h.b, -__fmul_rn(dy[j], h.a));
                        const int col = f.col0 + static_cast<int>(f.f0 + d);
                        const float g = fan[col < 0 ? 0 : (col >= n_fan ? n_fan - 1 : col)] * us;
                        u = __fmaf_rn(g, f.p0 + e, __fmaf_rn(d, us, h.u0));
                    } else {
                        u = __fmaf_rn(dx[j], h.a, __fmaf_rn(dy[j], h.b, h.u0));
                    }
                    const int i = static_cast<int>(u);
                    float wt[6];
                    interp_core::tap_weights<K>(u - static_cast<float>(i), wt);
#pragma unroll
                    for (int t = 0; t < T; ++t) {
                        const int e = i + t, b = bin0 + e;
                        if (b < 0 || b >= n_det || e < 0 || e >= Wa) continue;
                        const long long q = __float2ll_rn(val[j] * wt[t] * inv_unit);
                        if (q) atomicAdd(win + e, static_cast<unsigned long long>(q));
                    }
                }
            }
        }
        __syncthreads();
        for (int i = tid; i < na * Wa; i += kThreads) {
            const unsigned long long v = s_win[i];
            if (!v) continue;
            const int k = i / Wa, e = i - k * Wa;
            const int b = (poly ? s_head[k].first - 1 : s_head[k].first) + e;
            atomicAdd(sums + static_cast<size_t>(a0 + k) * n_det + b, v);
        }
    }
}
}  // namespace

void backproject_adjoint(const float* slice, const float* angles_host, float* sino, int n_angles,
                         int n_det, int ny, int nx, const BackprojectParams& p, void* stream) {
    const float c = p.center >= 0.f ? p.center : 0.5f * static_cast<float>(std::max(nx, ny) - 1);
    const float r = p.clip_radius >= 0.f ? p.clip_radius : c;
    cudaStream_t s = as_stream(stream);
    thread_local DeviceBuffer<AngleConst> d_cs;
    thread_local DeviceBuffer<int32_t> d_tiles;
    thread_local DeviceBuffer<float> d_fan;
    thread_local DeviceBuffer<unsigned long long> d_sums;
    thread_local DeviceBuffer<unsigned> d_max;
    thread_local ThreadScratch scratch(d_cs, d_tiles, d_fan, d_sums, d_max);
    if (p.fan && p.n_fan < 1) throw Error("backproject_adjoint: a fan without columns");
    const size_t n_out = static_cast<size_t>(n_angles) * n_det;
    if (n_out == 0) return;
    // the unit of the sums: no row's sum can exceed max|slice| |scale| 2 ny nx (a pixel puts at most one tap on a bin,
    // with a weight below 2), held in 2^62 units
    d_max.ensure(1);
    VC_TOMOGRAPHY_CUDA_CHECK(cudaMemsetAsync(d_max.data(), 0, sizeof(unsigned), s));
    const size_t n_pix = static_cast<size_t>(ny) * nx;
    if (n_pix) max_abs_bits_kernel<<<grid_for(n_pix), 256, 0, s>>>(slice, n_pix, d_max.data());
    unsigned bits = 0;
    VC_TOMOGRAPHY_CUDA_CHECK(cudaMemcpyAsync(&bits, d_max.data(), sizeof(unsigned), cudaMemcpyDeviceToHost, s));
    VC_TOMOGRAPHY_CUDA_CHECK(cudaStreamSynchronize(s));
    float vmax;
    std::memcpy(&vmax, &bits, sizeof vmax);
    if (!std::isfinite(vmax)) throw Error("backproject_adjoint: the slice holds a value that is not finite");
    const double bound = static_cast<double>(vmax) * std::fabs(static_cast<double>(p.scale)) * 2.0 * static_cast<double>(std::max<size_t>(n_pix, 1));
    if (!(bound > 0)) {
        VC_TOMOGRAPHY_CUDA_CHECK(cudaMemsetAsync(sino, 0, n_out * sizeof(float), s));
        VC_TOMOGRAPHY_CUDA_CHECK(cudaStreamSynchronize(s));
        return;
    }
    const double unit = bound / 4611686018427387904.0;   // 2^62
    const double inv = 1.0 / unit;
    if (!(inv < 1e38)) throw Error("backproject_adjoint: the slice's values are too small for the fixed-point sums");
    if (p.fan) {
        d_fan.ensure(static_cast<size_t>(p.n_fan));
        VC_TOMOGRAPHY_CUDA_CHECK(cudaMemcpyAsync(d_fan.data(), p.fan, p.n_fan * sizeof(float), cudaMemcpyHostToDevice, s));
    }
    d_sums.ensure(n_out);
    VC_TOMOGRAPHY_CUDA_CHECK(cudaMemsetAsync(d_sums.data(), 0, n_out * sizeof(unsigned long long), s));
    const BackprojectTiles all(ny, nx, p.x0, p.y0);
    const int ntx = all.ntx, nty = all.nty;
    dim3 block(kTX, kTY), grid(ntx, nty);
    const int32_t* tiles = nullptr;
    bool none = false;
    if (p.tiles) {
        if (p.n_tiles <= 0) none = true;
        else {
            d_tiles.ensure(static_cast<size_t>(p.n_tiles));
            VC_TOMOGRAPHY_CUDA_CHECK(cudaMemcpyAsync(d_tiles.data(), p.tiles, p.n_tiles * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            tiles = d_tiles.data();
            grid = dim3(p.n_tiles, 1);
        }
    }
    const float guard = position_guard(p, all, c);
    if (!(p.u_scale > 0.f) || !std::isfinite(guard)) throw Error("backproject_adjoint: a row scale that is not positive, or a fan that is not finite");
    const std::vector<AngleConst> consts = angle_consts(angles_host, n_angles, p, c, guard);
    d_cs.ensure(consts.size());
    VC_TOMOGRAPHY_CUDA_CHECK(cudaMemcpyAsync(d_cs.data(), consts.data(), consts.size() * sizeof(AngleConst), cudaMemcpyHostToDevice, s));
#define VC_TOMOGRAPHY_BPA_OF(K, FAN) \
    do { \
        const int Wa = window_bins<K>(p.u_scale, guard) + kAdjSlack; \
        const int heads = static_cast<int>(sizeof(AngleHead) + sizeof(FanHead)); \
        const int G = std::min(kMaxAngles, (kAdjSharedBytes - static_cast<int>(sizeof(float4))) / (heads + Wa * 8)); \
        if (G < 1) throw Error("backproject_adjoint: the beam's divergence moves a pixel by more bins of a row than a tile can stage"); \
        const size_t shared = (static_cast<size_t>(G) * heads + sizeof(float4) - 1) / sizeof(float4) * sizeof(float4) + static_cast<size_t>(G) * Wa * 8; \
        backproject_adjoint_kernel<K, FAN><<<grid, block, shared, s>>>(slice, d_cs.data(), d_sums.data(), n_angles, n_det, ny, nx, \
                                           p.scale, c, p.x0, p.y0, p.clip_outer_circle, r * r, p.u_scale, \
                                           tiles, ntx, all.tx0, all.ty0, p.fan ? d_fan.data() : nullptr, p.n_fan, G, Wa, \
                                           static_cast<float>(inv)); \
    } while (0)
#define VC_TOMOGRAPHY_BPA(K) \
    do { \
        if (p.fan) VC_TOMOGRAPHY_BPA_OF(K, true); \
        else VC_TOMOGRAPHY_BPA_OF(K, false); \
    } while (0)
    if (!none && ntx > 0 && nty > 0)
        interp_core::dispatch_interp(p.interp, "backproject_adjoint", [&](auto k) { VC_TOMOGRAPHY_BPA(decltype(k)::value); });
#undef VC_TOMOGRAPHY_BPA
#undef VC_TOMOGRAPHY_BPA_OF
    fixed_to_float_kernel<<<grid_for(n_out), 256, 0, s>>>(d_sums.data(), sino, n_out, unit);
    VC_TOMOGRAPHY_CUDA_CHECK(cudaGetLastError());
    VC_TOMOGRAPHY_CUDA_CHECK(cudaStreamSynchronize(s));  // the rows are complete on return
}

}  // namespace vc_tomography::cuda
