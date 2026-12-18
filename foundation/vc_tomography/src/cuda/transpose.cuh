#pragma once
#include "cuda_utils.cuh"

namespace vc_tomography::cuda {

// Transpose each XY plane independently. Inputs and outputs must be disjoint.
template <class T>
__global__ void transpose_xy_kernel(const T* __restrict__ in, T* out, int W, int H) {  // out[ix][iy] = in[iy][ix]
    __shared__ T t[32][33];
    const std::size_t base = static_cast<std::size_t>(blockIdx.z) * W * H;
    in += base;
    out += base;
    const int bx = blockIdx.x * 32, by = blockIdx.y * 32;
    for (int j = threadIdx.y; j < 32; j += blockDim.y) {
        const int ix = bx + threadIdx.x, iy = by + j;
        if (ix < W && iy < H) t[j][threadIdx.x] = in[static_cast<std::size_t>(iy) * W + ix];
    }
    __syncthreads();
    for (int j = threadIdx.y; j < 32; j += blockDim.y) {
        const int iy = by + threadIdx.x, ix = bx + j;
        if (ix < W && iy < H) out[static_cast<std::size_t>(ix) * H + iy] = t[threadIdx.x][j];
    }
}

template <class T>
void transpose_xy(const T* in, T* out, int W, int H, int planes = 1) {
    const dim3 grid((W + 31u) / 32, (H + 31u) / 32, planes);
    transpose_xy_kernel<<<grid, dim3(32, 8)>>>(in, out, W, H);
    VC_TOMOGRAPHY_CUDA_CHECK(cudaGetLastError());
}
}  // namespace vc_tomography::cuda
