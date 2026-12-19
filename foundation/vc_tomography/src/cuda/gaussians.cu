#include "cuda_utils.cuh"
#include "common/gaussian_core.hpp"
#include "common/gaussian_profile.hpp"
#include "common/gaussian_gram.hpp"

namespace vc_tomography::projection::kernel::gauss::gram::cuda {
using vc_tomography::cuda::each;
void run(elementwise::Fill f, std::size_t n) { each(n, f); }
void run(Survey f, std::size_t n) { each(n, f); }
void run(Embed f, std::size_t n) { each(n, f); }
void run(Expand f, std::size_t n) { each(n, f); }
void run(Mix f, std::size_t n) { each(n, f); }
}  // namespace vc_tomography::projection::kernel::gauss::gram::cuda

namespace vc_tomography::projection::kernel::gauss::cuda {
using vc_tomography::cuda::each;
void run(Cache f, std::size_t n) { each(n, f); }
void run(Profile f, std::size_t n) { each(n, f); }
// Use a warp per row to evaluate distortion and build the site cache.
static __global__ void prepare(Prepare p, std::size_t n) {
    const int lane = threadIdx.x % 32;
    for (auto i = (std::size_t(blockIdx.x)*blockDim.x + threadIdx.x)/32; i < n;
         i += std::size_t(blockDim.x)*gridDim.x/32) {
        auto f = p.partial(i, lane, 32);
        for (int step = 16; step; step /= 2) {
            f.shift_lo = fmin(f.shift_lo, __shfl_down_sync(0xffffffffu, f.shift_lo, step));
            f.shift_hi = fmax(f.shift_hi, __shfl_down_sync(0xffffffffu, f.shift_hi, step));
            f.v_lo = fmin(f.v_lo, __shfl_down_sync(0xffffffffu, f.v_lo, step));
            f.v_hi = fmax(f.v_hi, __shfl_down_sync(0xffffffffu, f.v_hi, step));
        }
        if (!lane) p.frames[i] = f;
    }
}
void run(Prepare f, std::size_t n) {
    if (!f.sites || f.rays.cols < 32) return each(n, f);
    prepare<<<vc_tomography::cuda::grid_for(n,4),128>>>(f, n);
    VC_TOMOGRAPHY_CUDA_CHECK(cudaGetLastError());
}

// Group components by detector row. Neighbouring threads share
// geometry and reuse the same small working set of calibrated rays.
template<bool Gradient>
static __global__ void rows(Projection p, std::size_t count, std::size_t parts, Gaussian* output) {
    const auto blocks = (count + blockDim.x - 1) / blockDim.x;
    for (std::size_t b = blockIdx.x; b < blocks*parts; b += gridDim.x) {
        const auto component = (b % blocks)*blockDim.x + threadIdx.x;
        if (component >= count) continue;
        const auto part = b / blocks;
        Gaussian m{};
        const auto& c = p.components[component];
        if constexpr (Gradient) {
            for (auto i = part; i < p.rows; i += parts) p.row<true>(c, i, m);
            output[component*parts+part] = m;
        } else p.row<false>(c, part, m);
    }
}
static __global__ void splat(Projection p, std::size_t count) {
    extern __shared__ Sum bins[];
    for (auto i = std::size_t(blockIdx.x); i < p.rows; i += gridDim.x) {
        for (int j = threadIdx.x; j < p.rays.cols; j += blockDim.x) bins[j] = 0;
        __syncthreads();
        for (auto j = std::size_t(threadIdx.x); j < count; j += blockDim.x) {
            Gaussian dummy;
            p.row<false>(p.components[j], i, dummy, bins);
        }
        __syncthreads();
        const auto offset = (i / p.rays.along) * p.rays.cols;
        for (int j = threadIdx.x; j < p.rays.cols; j += blockDim.x)
            if (bins[j]) atomicAdd(p.sums+offset+j, bins[j]);
        __syncthreads();
    }
}
void run(Forward f, std::size_t n) {
    const auto count = n / f.p.rows;
    if (!f.p.sites || count < 128) return each(n, f);
    if (f.p.rays.cols <= 4096 && f.p.rows >= 256)
        splat<<<vc_tomography::cuda::grid_for(f.p.rows,1),256,sizeof(Sum)*f.p.rays.cols>>>(f.p,count);
    else rows<false><<<vc_tomography::cuda::grid_for(n,128),128>>>(f.p,count,f.p.rows,nullptr);
    VC_TOMOGRAPHY_CUDA_CHECK(cudaGetLastError());
}
void run(Residual f, std::size_t n) { each(n, f); }
void run(DifferenceResidual f, std::size_t n) { each(n, f); }
void run(LatticePass f, std::size_t n) { each(n, f); }
void run(Render f, std::size_t n) { each(n, f); }

// Each block owns one component and a disjoint subset of its detector
// rows. Fixed reduction order avoids atomics in the gradient.
static constexpr int threads = 128;
static __global__ void accumulate(Projection p, int parts, Gaussian* output) {
    const auto& c = p.components[blockIdx.x / parts];
    Gaussian m{};
    for (std::size_t i = (blockIdx.x % parts) * threads + threadIdx.x; i < p.rows;
         i += parts * threads)
        p.row<true>(c, i, m);

    __shared__ double sums[10][threads / 32];
    for (int j = 0; j < 10; ++j) {
        double v = m.v[j];
        for (int s = 16; s; s >>= 1) v += __shfl_down_sync(0xffffffffu, v, s);
        if ((threadIdx.x & 31) == 0) sums[j][threadIdx.x / 32] = v;
    }
    __syncthreads();
    if (threadIdx.x < 10) {
        double total = 0;
        for (int k = 0; k < threads / 32; ++k) total += sums[threadIdx.x][k];
        output[blockIdx.x].v[threadIdx.x] = total;
    }
}
void moments(Projection p, std::size_t count, int parts, Gaussian* out) {
    if (p.sites && count >= 128) {
        rows<true><<<vc_tomography::cuda::grid_for(count*parts,128),128>>>(p,count,parts,out);
    } else accumulate<<<count * parts, threads>>>(p, parts, out);
    VC_TOMOGRAPHY_CUDA_CHECK(cudaGetLastError());
}
}  // namespace vc_tomography::projection::kernel::gauss::cuda
