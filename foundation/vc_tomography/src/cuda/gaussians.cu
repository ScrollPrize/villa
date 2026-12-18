#include "cuda_utils.cuh"
#include "common/gaussian_core.hpp"

namespace vc_tomography::projection::kernel::gauss::cuda {
using vc_tomography::cuda::each;
void run(Cache f, std::size_t n) { each(n, f); }
void run(Prepare f, std::size_t n) { each(n, f); }
void run(Forward f, std::size_t n) { each(n, f); }
void run(Residual f, std::size_t n) { each(n, f); }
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
    accumulate<<<count * parts, threads>>>(p, parts, out);
    VC_TOMOGRAPHY_CUDA_CHECK(cudaGetLastError());
}
}  // namespace vc_tomography::projection::kernel::gauss::cuda
