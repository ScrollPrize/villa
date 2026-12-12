#include <cmath>
#include <vector>

#include "common/rebalance_core.hpp"
#include "common/sino_core.hpp"
#include "cuda_utils.cuh"
#include "../common/elementwise_core.hpp"

namespace vc_tomography::cuda {

namespace {


__global__ void angular_fir_kernel(const float* __restrict__ in, float* __restrict__ out, int n_proj, int n_cols,
                                   const float* __restrict__ g, int radius, const float* __restrict__ support) {
    const size_t n = static_cast<size_t>(n_proj) * n_cols;
    VC_TOMOGRAPHY_GRID_STRIDE(i, n)
        out[i] = sino_core::angular_fir_at(in, support, n_proj, n_cols, static_cast<int>(i / n_cols), static_cast<int>(i % n_cols), g, radius);
}

__global__ void view_fir_kernel(const float* in, float* out, int n_proj, int n_cols, const float* weights, int radius, const float* support) {
    const size_t n = static_cast<size_t>(n_proj) * n_cols;
    VC_TOMOGRAPHY_GRID_STRIDE(i, n)
        out[i] = sino_core::view_fir_at(in, support, n_proj, n_cols, i, weights, radius);
}

// adj per row computed on the host-side formula but on device: one block per row
__global__ void ramp_adj_kernel(const float* sino, float* adj, RampGeometry g, const int32_t* opposite) {
    const int y = blockIdx.x;
    if (y >= g.n_proj || threadIdx.x != 0) return;
    if (g.R <= 0) { adj[y] = 0.f; return; }
    const int m = opposite ? opposite[y] : (y + g.n_proj / 2) % g.n_proj;
    const float* row = sino + static_cast<size_t>(y) * g.n_bins;
    const float* mrow = sino + static_cast<size_t>(m) * g.n_bins;
    adj[y] = sino_core::ramp_adj(row, mrow, g);
}

__global__ void ramp_pad_kernel(const float* sino, const float* adj, float* padded, RampGeometry g, const int32_t* opposite) {
    const size_t total = static_cast<size_t>(g.n_proj) * g.npad;
    VC_TOMOGRAPHY_GRID_STRIDE(k, total) {
        const int x = static_cast<int>(k % g.npad), y = static_cast<int>(k / g.npad);
        const int m = opposite ? opposite[y] : (y + g.n_proj / 2) % g.n_proj;
        padded[k] = sino_core::ramp_pad_value(sino + static_cast<size_t>(y) * g.n_bins, sino + static_cast<size_t>(m) * g.n_bins,
                                              adj[y], x, g);
    }
}

__global__ void ramp_crop_kernel(const float* padded, float* out, RampGeometry g) {
    const size_t total = static_cast<size_t>(g.n_proj) * g.n_bins;
    VC_TOMOGRAPHY_GRID_STRIDE(k, total)
        out[k] = padded[(k / g.n_bins) * g.npad + k % g.n_bins];
}

// ---- rebalance
constexpr int kMaxContrib = 32;   // (the legacy table has 6; a sinogram of 16 turns, one row per view, 31)
struct DevContrib { int k0, k1; float alpha; int flags; };  // flags: 1 has_two, 2 odd

__global__ void nonempty_kernel(const float* W, size_t plane, size_t row_off, int n_cols, int n_proj, char* out) {
    const int i = blockIdx.x;
    if (i >= n_proj) return;
    const float* w = W + i * plane + row_off;
    __shared__ int any;
    if (threadIdx.x == 0) any = 0;
    __syncthreads();
    for (int c = threadIdx.x; c < n_cols; c += blockDim.x)
        if (w[c] != 0.0f) any = 1;
    __syncthreads();
    if (threadIdx.x == 0) out[i] = static_cast<char>(any);
}

// One block reduces the detector columns of one (view, height).
__global__ void peak_kernel(const float* W, int n_rows, int n_cols, int n_proj, float* out) {
    const size_t strip = blockIdx.x;
    const float* w = W + strip * n_cols;
    __shared__ int peak;
    if (threadIdx.x == 0) peak = 0;
    __syncthreads();
    float v = 0.f;
    for (int c = threadIdx.x; c < n_cols; c += blockDim.x)
        if (w[c] > v) v = w[c];
    atomicMax(&peak, __float_as_int(v));
    __syncthreads();
    if (threadIdx.x == 0) out[(strip % n_rows) * n_proj + strip / n_rows] = __int_as_float(peak);
}

struct HoleRow { int dst, left, right, height; float fraction; };

__global__ void fill_rows_kernel(float* X, const HoleRow* holes, size_t count, size_t plane, int n_cols) {
    VC_TOMOGRAPHY_GRID_STRIDE(k, count) {
        const HoleRow h = holes[k / n_cols];
        const size_t offset = static_cast<size_t>(h.height) * n_cols + k % n_cols;
        X[h.dst * plane + offset] = hd::add(hd::mul(1.f - h.fraction, X[h.left * plane + offset]),
                                            hd::mul(h.fraction, X[h.right * plane + offset]));
    }
}

__global__ void average_planes_kernel(const float* a, const float* b, float* out, size_t n, float t = .5f) {
    VC_TOMOGRAPHY_GRID_STRIDE(k, n)
        out[k] = t == .5f ? .5f * (a[k] + b[k]) : hd::add(hd::mul(1.f - t, a[k]), hd::mul(t, b[k]));
}

// fill_from_turns: samples without weight take the value of the nearest row a whole number of turns away that has one
__global__ void fill_from_turns_kernel(float* R, const float* W, size_t plane, int n_proj, int turn) {
    const size_t n = static_cast<size_t>(n_proj) * plane;
    VC_TOMOGRAPHY_GRID_STRIDE(o, n) {
        if (W[o] != 0.0f) continue;
        const size_t k = o % plane;
        const int src = sino_core::turn_source(W, plane, k, n_proj, turn, static_cast<int>(o / plane));
        if (src >= 0) R[o] = R[static_cast<size_t>(src) * plane + k];
    }
}

__device__ inline float mapped_dev(const float* row, int c, const int2* osrc, const float2* ow) {
    const int2 s = osrc[c];
    const float2 w = ow[c];
    return rebalance_core::mapped(row, s.x, s.y, w.x, w.y);
}

// Wsrc: (n_proj, n_cols) row `row` of W; writes the balanced weights into W
__global__ void rebalance_row_kernel(const float* __restrict__ Wsrc, float* W, size_t plane, size_t row_off, int n_proj,
                                     int n_cols, const DevContrib* table, const int* count, const int2* osrc,
                                     const float2* ow) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = blockIdx.y;
    if (c >= n_cols || i >= n_proj) return;
    const float wi = Wsrc[static_cast<size_t>(i) * n_cols + c];
    float B = wi;
    for (int t = 0; t < count[i]; ++t) {
        const DevContrib m = table[i * kMaxContrib + t];
        const float* r0 = Wsrc + static_cast<size_t>(m.k0) * n_cols;
        const float* r1 = (m.flags & 1) ? Wsrc + static_cast<size_t>(m.k1) * n_cols : nullptr;
        using rebalance_core::between;
        if (!(m.flags & 2)) B = __fadd_rn(B, (m.flags & 1) ? between(m.alpha, r0[c], r1[c]) : r0[c]);
        else B = __fadd_rn(B, (m.flags & 1) ? between(m.alpha, mapped_dev(r0, c, osrc, ow), mapped_dev(r1, c, osrc, ow)) : mapped_dev(r0, c, osrc, ow));
    }
    W[i * plane + row_off + c] = wi == 0.0f ? 0.0f : wi / B;
}

}  // namespace

namespace {
// rows whose mid-row holds a weight (the emptiness test of rebalance)
std::vector<char> nonempty_rows(const float* W, int n_proj, int n_rows, int n_cols, cudaStream_t s) {
    const size_t plane = static_cast<size_t>(n_rows) * n_cols;
    DeviceBuffer<char> d_ne(n_proj);
    nonempty_kernel<<<n_proj, 256, 0, s>>>(W, plane, static_cast<size_t>(n_rows / 2) * n_cols, n_cols, n_proj, d_ne.data());
    VC_TOMOGRAPHY_CUDA_CHECK(cudaGetLastError());
    std::vector<char> nonempty(n_proj);
    d_ne.download(nonempty.data(), s);
    return nonempty;
}

using rebalance_core::check_turns;

void balance_with_table(float* W, int n_proj, int n_rows, int n_cols, const std::vector<std::vector<rebalance_core::Contribution>>& table,
                        const std::vector<rebalance_core::OddMap>& omap, cudaStream_t s);
}  // namespace

std::vector<std::pair<int, int>> rebalance_holes(const float* W, int n_proj, int n_rows, int n_cols, void* stream) {
    cudaStream_t s = as_stream(stream);
    const std::vector<char> nonempty = nonempty_rows(W, n_proj, n_rows, n_cols, s);
    bool any = false;
    for (char v : nonempty) any |= v;
    if (!any) return {{-1, -1}};  // all empty: nothing to do (marker)
    return rebalance_core::holes_from(nonempty);
}

void fill_holes(float* X, const std::vector<std::pair<int, int>>& holes, int n_proj, int n_rows, int n_cols, void* stream) {
    if (holes.empty() || holes.front().first < 0) return;
    cudaStream_t s = as_stream(stream);
    const size_t plane = static_cast<size_t>(n_rows) * n_cols;
    DeviceBuffer<float> f(plane);
    for (auto [a, e] : holes) {
        const int left = (a + n_proj - 1) % n_proj, right = e % n_proj;
        average_planes_kernel<<<grid_for(plane), 256, 0, s>>>(X + left * plane, X + right * plane, f.data(), plane);
        VC_TOMOGRAPHY_CUDA_CHECK(cudaGetLastError());
        for (int idx = a; idx < e; ++idx)
            VC_TOMOGRAPHY_CUDA_CHECK(cudaMemcpyAsync(X + (idx % n_proj) * plane, f.data(), plane * sizeof(float), cudaMemcpyDeviceToDevice, s));
    }
    VC_TOMOGRAPHY_CUDA_CHECK(cudaStreamSynchronize(s));
}

void balance_weights(float* W, int n_proj, int n_rows, int n_cols, float rot_center, bool legacy, void* stream) {
    balance_with_table(W, n_proj, n_rows, n_cols, rebalance_core::contribution_table(n_proj, legacy),
                       rebalance_core::odd_shift_map(n_cols, rot_center), as_stream(stream));
}

namespace {
// W <- W_i / (W_i + the contributions table[i] names), row by row
void balance_with_table(float* W, int n_proj, int n_rows, int n_cols, const std::vector<std::vector<rebalance_core::Contribution>>& table,
                        const std::vector<rebalance_core::OddMap>& omap, cudaStream_t s) {
    const size_t plane = static_cast<size_t>(n_rows) * n_cols;
    std::vector<DevContrib> tab(static_cast<size_t>(n_proj) * kMaxContrib);
    std::vector<int> cnt(n_proj);
    for (int i = 0; i < n_proj; ++i) {
        if (table[i].size() > static_cast<size_t>(kMaxContrib)) throw Error("rebalance: too many contributions for the CUDA table");
        cnt[i] = static_cast<int>(table[i].size());
        for (size_t t = 0; t < table[i].size(); ++t) {
            const auto& m = table[i][t];
            tab[i * kMaxContrib + t] = {m.k0, m.k1, m.alpha, (m.has_two ? 1 : 0) | (m.odd ? 2 : 0)};
        }
    }
    std::vector<int2> osrc(n_cols);
    std::vector<float2> ow(n_cols);
    for (int c = 0; c < n_cols; ++c) {
        osrc[c] = make_int2(omap[c].src0, omap[c].src1);
        ow[c] = make_float2(omap[c].w0, omap[c].w1);
    }
    DeviceBuffer<DevContrib> d_tab;
    DeviceBuffer<int> d_cnt;
    DeviceBuffer<int2> d_osrc;
    DeviceBuffer<float2> d_ow;
    d_tab.upload(tab.data(), tab.size(), s);
    d_cnt.upload(cnt.data(), cnt.size(), s);
    d_osrc.upload(osrc.data(), osrc.size(), s);
    d_ow.upload(ow.data(), ow.size(), s);
    DeviceBuffer<float> Wsrc(static_cast<size_t>(n_proj) * n_cols);
    for (int row = 0; row < n_rows; ++row) {
        const size_t row_off = static_cast<size_t>(row) * n_cols;
        VC_TOMOGRAPHY_CUDA_CHECK(cudaMemcpy2DAsync(Wsrc.data(), n_cols * sizeof(float), W + row_off, plane * sizeof(float),
                                             n_cols * sizeof(float), n_proj, cudaMemcpyDeviceToDevice, s));
        dim3 grid((n_cols + 255) / 256, n_proj);
        rebalance_row_kernel<<<grid, 256, 0, s>>>(Wsrc.data(), W, plane, row_off, n_proj, n_cols, d_tab.data(),
                                                  d_cnt.data(), d_osrc.data(), d_ow.data());
        VC_TOMOGRAPHY_CUDA_CHECK(cudaGetLastError());
    }
    VC_TOMOGRAPHY_CUDA_CHECK(cudaStreamSynchronize(s));
}
}  // namespace

// ---- rebalance, one row per view
TurnHoles turn_holes(const float* W, int n_proj, int n_rows, int n_cols, int turn, void* stream) {
    // A single gridded turn can also have an interpolated opposite at a half slot.
    if (turn != n_proj || turn < 1) check_turns(n_proj, turn);
    if (!n_rows || !n_cols) {
        TurnHoles empty;
        empty.all_empty = true;
        return empty;
    }
    cudaStream_t s = as_stream(stream);
    const size_t count = static_cast<size_t>(n_rows) * n_proj;
    DeviceBuffer<float> d_peak(count);
    peak_kernel<<<count, 256, 0, s>>>(W, n_rows, n_cols, n_proj, d_peak.data());
    VC_TOMOGRAPHY_CUDA_CHECK(cudaGetLastError());
    std::vector<float> peak(count);
    d_peak.download(peak.data(), s);
    return rebalance_core::turn_holes_from(peak, n_proj, n_rows, turn);
}

void fill_turn_holes(float* X, const TurnHoles& holes, int n_rows, int n_cols, void* stream) {
    cudaStream_t s = as_stream(stream);
    const size_t plane = static_cast<size_t>(n_rows) * n_cols;
    if (!holes.height.empty()) {
        std::vector<HoleRow> rows(holes.height.size());
        for (size_t h = 0; h < rows.size(); ++h)
            rows[h] = {holes.dst[h], holes.left[h], holes.right[h], holes.height[h], holes.right_fraction(h)};
        DeviceBuffer<HoleRow> d_rows;
        d_rows.upload(rows.data(), rows.size(), s);
        const size_t count = rows.size() * n_cols;
        fill_rows_kernel<<<grid_for(count), 256, 0, s>>>(X, d_rows.data(), count, plane, n_cols);
        VC_TOMOGRAPHY_CUDA_CHECK(cudaGetLastError());
        return;
    }
    for (size_t h = 0; h < holes.dst.size(); ++h) {
        average_planes_kernel<<<grid_for(plane), 256, 0, s>>>(X + holes.left[h] * plane, X + holes.right[h] * plane,
                                                              X + holes.dst[h] * plane, plane, holes.right_fraction(h));
        VC_TOMOGRAPHY_CUDA_CHECK(cudaGetLastError());
    }
}

void fill_from_turns(float* R, const float* W, int n_proj, int n_rows, int n_cols, int turn, void* stream) {
    check_turns(n_proj, turn);
    const size_t plane = static_cast<size_t>(n_rows) * n_cols;
    fill_from_turns_kernel<<<grid_for(static_cast<size_t>(n_proj) * plane), 256, 0, as_stream(stream)>>>(R, W, plane, n_proj, turn);
    VC_TOMOGRAPHY_CUDA_CHECK(cudaGetLastError());
}

void balance_weights_turns(float* W, int n_proj, int n_rows, int n_cols, int turn, float rot_center, void* stream) {
    check_turns(n_proj, turn);
    balance_with_table(W, n_proj, n_rows, n_cols, rebalance_core::contribution_table_turns(n_proj, turn),
                       rebalance_core::odd_shift_map(n_cols, rot_center), as_stream(stream));
}

int rebalance_turns(float* R, float* W, int n_proj, int n_rows, int n_cols, int turn, float rot_center, void* stream) {
    TurnHoles holes;
    return rebalance_turns(R, W, n_proj, n_rows, n_cols, turn, rot_center, holes, stream);
}

int rebalance_turns(float* R, float* W, int n_proj, int n_rows, int n_cols, int turn, float rot_center, TurnHoles& holes, void* stream) {
    check_turns(n_proj, turn);
    holes = turn_holes(W, n_proj, n_rows, n_cols, turn, stream);
    if (holes.all_empty) return 0;
    fill_turn_holes(R, holes, n_rows, n_cols, stream);
    fill_turn_holes(W, holes, n_rows, n_cols, stream);
    fill_from_turns(R, W, n_proj, n_rows, n_cols, turn, stream);
    balance_weights_turns(W, n_proj, n_rows, n_cols, turn, rot_center, stream);
    return holes.filled_angles;
}

int rebalance(float* R, float* W, int n_proj, int n_rows, int n_cols, float rot_center, bool legacy, void* stream) {
    if (!legacy) {
        const TurnHoles holes = turn_holes(W, n_proj, n_rows, n_cols, n_proj, stream);
        if (!holes.all_empty) {
            fill_turn_holes(R, holes, n_rows, n_cols, stream);
            fill_turn_holes(W, holes, n_rows, n_cols, stream);
            balance_weights(W, n_proj, n_rows, n_cols, rot_center, false, stream);
        }
        return holes.filled_runs;
    }
    const auto holes = rebalance_holes(W, n_proj, n_rows, n_cols, stream);
    if (!holes.empty() && holes.front().first < 0) return 0;  // all angles empty
    fill_holes(R, holes, n_proj, n_rows, n_cols, stream);
    fill_holes(W, holes, n_proj, n_rows, n_cols, stream);
    balance_weights(W, n_proj, n_rows, n_cols, rot_center, legacy, stream);
    return static_cast<int>(holes.size());
}

void minus_log(float* x, std::size_t n, float lo, float hi, void* stream) { each(n, elementwise::MinusLog{x, lo, hi}, as_stream(stream)); }
void multiply(float* x, const float* w, std::size_t n, void* stream) { each(n, elementwise::Multiply{x, w}, as_stream(stream)); }
void add_scaled(float* x, const float* y, float s, std::size_t n, void* stream) { each(n, elementwise::AddScaled{x, y, s}, as_stream(stream)); }
void weight_difference(const float* x, const float* w, const float* w2, float* t, std::size_t n, void* stream) {
    each(n, elementwise::WeightDifference{x, w, w2, t}, as_stream(stream));
}
void multiply_add(float* x, const float* w, const float* t, std::size_t n, void* stream) { each(n, elementwise::MultiplyAdd{x, w, t}, as_stream(stream)); }

void view_angular_fir(const float* in, float* out, int n_proj, int n_cols, const float* weights, int radius, const float* support, void* stream) {
    if (radius < 1 || radius > 16) throw Error("view FIR: invalid radius");
    cudaStream_t s = as_stream(stream);
    DeviceBuffer<float> d_weights;
    d_weights.upload(weights, static_cast<std::size_t>(n_proj) * 2 * radius, s);
    view_fir_kernel<<<grid_for(static_cast<size_t>(n_proj) * n_cols), 256, 0, s>>>(in, out, n_proj, n_cols, d_weights.data(), radius, support);
    VC_TOMOGRAPHY_CUDA_CHECK(cudaGetLastError());
    VC_TOMOGRAPHY_CUDA_CHECK(cudaStreamSynchronize(s));  // host weights can now be released
}

void angular_fir(const float* in, float* out, int n_proj, int n_cols, const float* g, int radius, const float* support,
                 void* stream) {
    if (radius < 0 || 2 * radius + 1 > n_proj) throw Error("angular_fir: bad radius");
    cudaStream_t s = as_stream(stream);
    DeviceBuffer<float> d_g;
    d_g.upload(g, static_cast<std::size_t>(radius) + 1, s);
    angular_fir_kernel<<<grid_for(static_cast<size_t>(n_proj) * n_cols), 256, 0, s>>>(in, out, n_proj, n_cols, d_g.data(), radius, support);
    VC_TOMOGRAPHY_CUDA_CHECK(cudaGetLastError());
    VC_TOMOGRAPHY_CUDA_CHECK(cudaStreamSynchronize(s));  // d_g is freed on return
}

void ramp_pad(const float* sino, float* padded, const RampGeometry& g, void* stream, const int32_t* opposite) {
    cudaStream_t s = as_stream(stream);
    thread_local DeviceBuffer<float> adj;  // reused: no allocation / synchronisation per call
    thread_local ThreadScratch scratch(adj);
    adj.ensure(g.n_proj);
    ramp_adj_kernel<<<g.n_proj, 32, 0, s>>>(sino, adj.data(), g, opposite);
    VC_TOMOGRAPHY_CUDA_CHECK(cudaGetLastError());
    ramp_pad_kernel<<<grid_for(static_cast<size_t>(g.n_proj) * g.npad), 256, 0, s>>>(sino, adj.data(), padded, g, opposite);
    VC_TOMOGRAPHY_CUDA_CHECK(cudaGetLastError());
}

void ramp_crop(const float* padded, float* out, const RampGeometry& g, void* stream) {
    ramp_crop_kernel<<<grid_for(static_cast<size_t>(g.n_proj) * g.n_bins), 256, 0, as_stream(stream)>>>(padded, out, g);
    VC_TOMOGRAPHY_CUDA_CHECK(cudaGetLastError());
}

}  // namespace vc_tomography::cuda
