#include "normal.hpp"
#include "../cuda_buffer.hpp"
namespace vcr::sheet_normal {
namespace {
constexpr int plane = width * width;

// Stream z=0..32 with a 13-plane register window, computing all four channels
// per voxel in one pass over the source volume (109 reads instead of 1716).
template<class T> __global__ void filter_z(const T* __restrict__ src, float* __restrict__ dst, Kernels k, int n) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n * plane) return;
    const int b = tid / plane;
    const int xy = tid - b * plane;
    const T* in = src + std::size_t(b) * width * plane + xy;
    float* out0 = dst + (std::size_t(b) * 4 + 0) * zcount + xy;
    float* out1 = dst + (std::size_t(b) * 4 + 1) * zcount + xy;
    float* out2 = dst + (std::size_t(b) * 4 + 2) * zcount + xy;
    float* out3 = dst + (std::size_t(b) * 4 + 3) * zcount + xy;
    constexpr float inv255 = 1.f / 255.f;

    float w[13];
    #pragma unroll
    for (int j = 0; j < 10; ++j) w[j] = float(in[j * plane]) * inv255;

    for (int z = 0; z < sites; ++z) {
        const int base = 3 * z;
        w[10] = float(in[(base + 10) * plane]) * inv255;
        w[11] = float(in[(base + 11) * plane]) * inv255;
        w[12] = float(in[(base + 12) * plane]) * inv255;

        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
        #pragma unroll
        for (int j = 0; j < 13; ++j) s0 += k.taps[0][j] * w[j];
        #pragma unroll
        for (int j = 0; j < 13; ++j) if (j != 6) s1 += k.taps[1][j] * w[j];
        #pragma unroll
        for (int j = 3; j <= 9; ++j) s2 += k.taps[2][j] * w[j];
        #pragma unroll
        for (int j = 3; j <= 9; ++j) if (j != 6) s3 += k.taps[3][j] * w[j];

        const int zp = z * plane;
        out0[zp] = s0;
        out1[zp] = s1;
        out2[zp] = s2;
        out3[zp] = s3;

        #pragma unroll
        for (int j = 0; j < 10; ++j) w[j] = w[j + 3];
    }
}

// Fused Y+X separable pass per (b, zc, z) slice. Streams Y in registers,
// stages each 109-element row in shared memory, and writes final gradients g
// directly, eliminating the intermediate Y volume buffer completely.
__global__ void filter_yx(const float* __restrict__ z_buf, float* __restrict__ g, Kernels k) {
    const int z = blockIdx.x;
    const int zc = blockIdx.y;
    const int b = blockIdx.z;
    const int tx = threadIdx.x;

    __shared__ float row0[width];
    __shared__ float row1[width];

    const float* in = z_buf + (std::size_t(b) * 4 + zc) * zcount + z * plane;

    if (zc < 2) {
        // Scale 0 (sigma=2, 13 taps). zc=0 -> c=0 (yc=0,xc=1) and c=1 (yc=1,xc=0).
        // zc=1 -> c=2 (yc=0,xc=0).
        float w[13];
        if (tx < width) {
            #pragma unroll
            for (int j = 0; j < 10; ++j) w[j] = in[j * width + tx];
        }
        float* g0 = g + (std::size_t(b) * 6 + (zc == 0 ? 0 : 2)) * count;
        float* g1 = g + (std::size_t(b) * 6 + 1) * count;

        for (int yy = 0; yy < sites; ++yy) {
            if (tx < width) {
                const int base = 3 * yy;
                w[10] = in[(base + 10) * width + tx];
                w[11] = in[(base + 11) * width + tx];
                w[12] = in[(base + 12) * width + tx];

                float s0 = 0.f;
                #pragma unroll
                for (int j = 0; j < 13; ++j) s0 += k.taps[0][j] * w[j];
                row0[tx] = s0;

                if (zc == 0) {
                    float s1 = 0.f;
                    #pragma unroll
                    for (int j = 0; j < 13; ++j) if (j != 6) s1 += k.taps[1][j] * w[j];
                    row1[tx] = s1;
                }
                #pragma unroll
                for (int j = 0; j < 10; ++j) w[j] = w[j + 3];
            }
            __syncthreads();
            if (tx < sites) {
                const int out_idx = (z * sites + yy) * sites + tx;
                const int x0 = 3 * tx;
                if (zc == 0) {
                    float gx = 0.f, gy = 0.f;
                    #pragma unroll
                    for (int j = 0; j < 13; ++j) {
                        if (j != 6) gx += k.taps[1][j] * row0[x0 + j];
                        gy += k.taps[0][j] * row1[x0 + j];
                    }
                    g0[out_idx] = gx;
                    g1[out_idx] = gy;
                } else {
                    float gz = 0.f;
                    #pragma unroll
                    for (int j = 0; j < 13; ++j) gz += k.taps[0][j] * row0[x0 + j];
                    g0[out_idx] = gz;
                }
            }
            __syncthreads();
        }
    } else {
        // Scale 1 (sigma=1, 7 nonzero taps j=3..9). zc=2 -> c=3 (yc=2,xc=3) and c=4 (yc=3,xc=2).
        // zc=3 -> c=5 (yc=2,xc=2).
        float w[7];
        if (tx < width) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) w[j] = in[(3 + j) * width + tx];
        }
        float* g0 = g + (std::size_t(b) * 6 + (zc == 2 ? 3 : 5)) * count;
        float* g1 = g + (std::size_t(b) * 6 + 4) * count;

        for (int yy = 0; yy < sites; ++yy) {
            if (tx < width) {
                const int base = 3 * yy + 3;
                w[4] = in[(base + 4) * width + tx];
                w[5] = in[(base + 5) * width + tx];
                w[6] = in[(base + 6) * width + tx];

                float s0 = 0.f;
                #pragma unroll
                for (int j = 0; j < 7; ++j) s0 += k.taps[2][j + 3] * w[j];
                row0[tx] = s0;

                if (zc == 2) {
                    float s1 = 0.f;
                    #pragma unroll
                    for (int j = 0; j < 7; ++j) if (j != 3) s1 += k.taps[3][j + 3] * w[j];
                    row1[tx] = s1;
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) w[j] = w[j + 3];
            }
            __syncthreads();
            if (tx < sites) {
                const int out_idx = (z * sites + yy) * sites + tx;
                const int x0 = 3 * tx + 3;
                if (zc == 2) {
                    float gx = 0.f, gy = 0.f;
                    #pragma unroll
                    for (int j = 0; j < 7; ++j) {
                        if (j != 3) gx += k.taps[3][j + 3] * row0[x0 + j];
                        gy += k.taps[2][j + 3] * row1[x0 + j];
                    }
                    g0[out_idx] = gx;
                    g1[out_idx] = gy;
                } else {
                    float gz = 0.f;
                    #pragma unroll
                    for (int j = 0; j < 7; ++j) gz += k.taps[2][j + 3] * row0[x0 + j];
                    g0[out_idx] = gz;
                }
            }
            __syncthreads();
        }
    }
}

template<int Chunk>
__device__ void select_bucket(const unsigned* hist, unsigned k, unsigned* warp_sums,
                              unsigned& chosen_bucket, unsigned& remaining_k) {
    const int tx = threadIdx.x;
    const int lane = tx & 31;
    const int warp = tx >> 5;
    unsigned my_sum = 0;
    #pragma unroll
    for (int s = 0; s < Chunk; ++s) my_sum += hist[tx * Chunk + s];

    unsigned val = my_sum;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        unsigned other = __shfl_up_sync(0xffffffffu, val, d);
        if (lane >= d) val += other;
    }
    if (lane == 31) warp_sums[warp] = val;
    __syncthreads();

    if (warp == 0) {
        unsigned w = lane < 8 ? warp_sums[lane] : 0u;
        unsigned inc = w;
        #pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            unsigned other = __shfl_up_sync(0xffffffffu, inc, d);
            if (lane >= d) inc += other;
        }
        if (lane < 8) warp_sums[lane] = inc - w;
    }
    __syncthreads();

    const unsigned my_end = warp_sums[warp] + val;
    const unsigned my_start = my_end - my_sum;
    if (my_start <= k && k < my_end) {
        unsigned acc = my_start;
        #pragma unroll
        for (int s = 0; s < Chunk; ++s) {
            const unsigned c = hist[tx * Chunk + s];
            if (k < acc + c) {
                chosen_bucket = unsigned(tx * Chunk + s);
                remaining_k = k - acc;
                break;
            }
            acc += c;
        }
    }
    __syncthreads();
}

// Compute scale-1 gradient magnitudes and exact bit-identical median per patch
// via 3-pass (11+11+10 bit) radix histogram selection in shared memory.
__global__ void magnitudes_and_median(const float* __restrict__ g, const float* __restrict__ centers,
                                      float* __restrict__ mags, float* __restrict__ floors) {
    const int b = blockIdx.x;
    const int tx = threadIdx.x;
    if (!centers[4 * b + 3]) {
        if (tx == 0) floors[b] = 1e-8f;
        return;
    }
    __shared__ unsigned hist[2048];
    __shared__ unsigned warp_sums[8];
    __shared__ unsigned chosen_bucket;
    __shared__ unsigned remaining_k;

    const float* gx = g + (std::size_t(b) * 6 + 3) * count;
    const float* gy = g + (std::size_t(b) * 6 + 4) * count;
    const float* gz = g + (std::size_t(b) * 6 + 5) * count;
    float* mags_b = mags + std::size_t(b) * count;

    // Pass 0: bits 21..31 (2048 bins) while computing and storing magnitudes.
    #pragma unroll
    for (int s = 0; s < 8; ++s) hist[tx * 8 + s] = 0u;
    __syncthreads();
    for (int i = tx; i < count; i += 256) {
        const float m = magnitude(gx[i], gy[i], gz[i]);
        mags_b[i] = m;
        const unsigned u = m == 0.f ? 0u : __float_as_uint(m);
        atomicAdd(&hist[u >> 21], 1u);
    }
    __syncthreads();
    select_bucket<8>(hist, unsigned(count / 2), warp_sums, chosen_bucket, remaining_k);
    unsigned prefix = chosen_bucket << 21;
    unsigned k = remaining_k;

    // Pass 1: bits 10..20 (2048 bins).
    #pragma unroll
    for (int s = 0; s < 8; ++s) hist[tx * 8 + s] = 0u;
    __syncthreads();
    for (int i = tx; i < count; i += 256) {
        const float m = mags_b[i];
        const unsigned u = m == 0.f ? 0u : __float_as_uint(m);
        if ((u & 0xFFE00000u) == prefix) atomicAdd(&hist[(u >> 10) & 0x7FFu], 1u);
    }
    __syncthreads();
    select_bucket<8>(hist, k, warp_sums, chosen_bucket, remaining_k);
    prefix |= chosen_bucket << 10;
    k = remaining_k;

    // Pass 2: bits 0..9 (1024 bins).
    #pragma unroll
    for (int s = 0; s < 4; ++s) hist[tx * 4 + s] = 0u;
    __syncthreads();
    for (int i = tx; i < count; i += 256) {
        const float m = mags_b[i];
        const unsigned u = m == 0.f ? 0u : __float_as_uint(m);
        if ((u & 0xFFFFFC00u) == prefix) atomicAdd(&hist[u & 0x3FFu], 1u);
    }
    __syncthreads();
    select_bucket<4>(hist, k, warp_sums, chosen_bucket, remaining_k);
    prefix |= chosen_bucket;

    if (tx == 0) {
        const float med = __uint_as_float(prefix);
        floors[b] = med < 1e-8f ? 1e-8f : med;
    }
}

constexpr int integrate_threads = 128;

__global__ void integrate(const float* __restrict__ g, const float* __restrict__ centers,
                          const float* __restrict__ mags, const float* __restrict__ floors,
                          const double* __restrict__ normals, double* __restrict__ partial,
                          int parts, int pass) {
    const int b = blockIdx.y;
    const int part = blockIdx.x;
    const int tx = threadIdx.x;
    __shared__ double warp_acc[7][4];
    __shared__ double w1d[3][sites];

    double sums[7]{};
    const bool active = centers[4 * b + 3] && (!pass || normals[4 * b + 3] > 0);
    if (active) {
        const float cx = centers[4 * b + 0];
        const float cy = centers[4 * b + 1];
        const float cz = centers[4 * b + 2];
        const float* gb = g + (std::size_t(b) * 6 + (pass ? 3 : 0)) * count;
        if (pass == 0) {
            if (tx < sites) {
                const double dx = 3 * tx - cx;
                const double dy = 3 * tx - cy;
                const double dz = 3 * tx - cz;
                w1d[0][tx] = exp(-0.5 * (dx * dx) / 576.);
                w1d[1][tx] = exp(-0.5 * (dy * dy) / 576.);
                w1d[2][tx] = exp(-0.5 * (dz * dz) / 576.);
            }
            __syncthreads();
            const int stride = parts * integrate_threads;
            for (int i = part * integrate_threads + tx; i < count; i += stride) {
                const int ix = i % sites;
                const int t = i / sites;
                const int iy = t % sites;
                const int iz = t / sites;
                const double weight = w1d[0][ix] * w1d[1][iy] * w1d[2][iz];
                const double gx = gb[i], gy = gb[count + i], gz = gb[2 * count + i];
                sums[0] += weight * gx * gx;
                sums[1] += weight * gx * gy;
                sums[2] += weight * gx * gz;
                sums[3] += weight * gy * gy;
                sums[4] += weight * gy * gz;
                sums[5] += weight * gz * gz;
                sums[6] += weight;
            }
        } else {
            const double nx = normals[4 * b + 0];
            const double ny = normals[4 * b + 1];
            const double nz = normals[4 * b + 2];
            const float floor_v = floors[b];
            const float* mags_b = mags + std::size_t(b) * count;
            constexpr double iso_scale = 1. / 576.;
            constexpr double aniso_delta = 1. / 16. - 1. / 576.;
            const int stride = parts * integrate_threads;
            for (int i = part * integrate_threads + tx; i < count; i += stride) {
                const int ix = i % sites;
                const int t = i / sites;
                const int iy = t % sites;
                const int iz = t / sites;
                const double x = 3 * ix - cx, y = 3 * iy - cy, z = 3 * iz - cz;
                const double along = x * nx + y * ny + z * nz;
                const double exponent = (x * x + y * y + z * z) * iso_scale + along * along * aniso_delta;
                const float m = mags_b[i];
                const double weight = exp(-0.5 * exponent) / double(m > floor_v ? m : floor_v);
                const double gx = gb[i], gy = gb[count + i], gz = gb[2 * count + i];
                sums[0] += weight * gx * gx;
                sums[1] += weight * gx * gy;
                sums[2] += weight * gx * gz;
                sums[3] += weight * gy * gy;
                sums[4] += weight * gy * gz;
                sums[5] += weight * gz * gz;
                sums[6] += weight;
            }
        }
    }

    const int lane = tx & 31;
    const int warp = tx >> 5;
    #pragma unroll
    for (int j = 0; j < 7; ++j) {
        double v = sums[j];
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            v += __shfl_down_sync(0xffffffffu, v, offset);
        if (lane == 0) warp_acc[j][warp] = v;
    }
    __syncthreads();
    if (tx < 7) {
        partial[(std::size_t(b) * parts + part) * 7 + tx] =
            warp_acc[tx][0] + warp_acc[tx][1] + warp_acc[tx][2] + warp_acc[tx][3];
    }
}

__global__ void solve(const double* __restrict__ partial, double* __restrict__ normals,
                      float* __restrict__ output, int n, int parts) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n) return;
    double sums[7]{}, normal[3]{}, gap = 0;
    for (int p = 0; p < parts; ++p)
        for (int j = 0; j < 7; ++j)
            sums[j] += partial[(std::size_t(b) * parts + p) * 7 + j];
    const bool valid = principal(sums, normal, gap);
    for (int j = 0; j < 4; ++j) {
        const double value = valid ? (j == 3 ? gap : normal[j]) : 0.;
        normals[4 * b + j] = value;
        output[4 * b + j] = float(value);
    }
}

inline std::size_t align256(std::size_t bytes) { return (bytes + 255u) & ~std::size_t(255u); }
} // namespace

device::Storage cuda(const void* image, bool floating, const float* centers, std::size_t batch, int id, device::Storage out) {
    if (batch > 128) throw std::invalid_argument("sheet normal CUDA batch must be <=128; process larger requests in groups");
    check_centers(centers, batch);
    if (!out) out = device::allocate(batch * 4 * sizeof(float), id);
    if (!batch) return out;

    const int n = int(batch);
    const int parts = n <= 8 ? 32 : 8;
    auto stream = device::stream();
    Kernels k;

    const std::size_t off_z = 0;
    const std::size_t off_g = off_z + align256(std::size_t(n) * 4 * zcount * sizeof(float));
    const std::size_t off_mags = off_g + align256(std::size_t(n) * 6 * count * sizeof(float));
    const std::size_t off_floors = off_mags + align256(std::size_t(n) * count * sizeof(float));
    const std::size_t off_c = off_floors + align256(std::size_t(n) * sizeof(float));
    const std::size_t off_normals = off_c + align256(std::size_t(n) * 4 * sizeof(float));
    const std::size_t off_partial = off_normals + align256(std::size_t(n) * 4 * sizeof(double));
    const std::size_t total_bytes = off_partial + align256(std::size_t(n) * parts * 7 * sizeof(double));

    auto workspace = device::allocate(total_bytes, id);
    auto* base = static_cast<std::uint8_t*>(workspace->ptr);
    auto* z_ptr = reinterpret_cast<float*>(base + off_z);
    auto* g_ptr = reinterpret_cast<float*>(base + off_g);
    auto* mags_ptr = reinterpret_cast<float*>(base + off_mags);
    auto* floors_ptr = reinterpret_cast<float*>(base + off_floors);
    auto* c_ptr = reinterpret_cast<float*>(base + off_c);
    auto* normals_ptr = reinterpret_cast<double*>(base + off_normals);
    auto* partial_ptr = reinterpret_cast<double*>(base + off_partial);

    device::check(cudaMemcpyAsync(c_ptr, centers, std::size_t(n) * 4 * sizeof(float), cudaMemcpyHostToDevice, stream));
    device::check(cudaMemsetAsync(normals_ptr, 0, std::size_t(n) * 4 * sizeof(double), stream));

    if (floating) filter_z<<<(n * plane + 255) / 256, 256, 0, stream>>>(static_cast<const float*>(image), z_ptr, k, n);
    else filter_z<<<(n * plane + 255) / 256, 256, 0, stream>>>(static_cast<const std::uint8_t*>(image), z_ptr, k, n);
    filter_yx<<<dim3(sites, 4, n), 128, 0, stream>>>(z_ptr, g_ptr, k);
    magnitudes_and_median<<<n, 256, 0, stream>>>(g_ptr, c_ptr, mags_ptr, floors_ptr);
    for (int pass = 0; pass < 4; ++pass) {
        integrate<<<dim3(parts, n), integrate_threads, 0, stream>>>(
            g_ptr, c_ptr, mags_ptr, floors_ptr, normals_ptr, partial_ptr, parts, pass);
        solve<<<(n + 31) / 32, 32, 0, stream>>>(
            partial_ptr, normals_ptr, static_cast<float*>(out->ptr), n, parts);
    }
    device::check(cudaGetLastError());
    device::complete();
    return out;
}
} // namespace vcr::sheet_normal
