#pragma once
#include <cstring>
#include "cuda_utils.cuh"

namespace vc_tomography::cuda {
namespace {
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

float max_abs(const float* values, size_t n_pix, DeviceBuffer<unsigned>& d_max, cudaStream_t s) {
    d_max.ensure(1);
    VC_TOMOGRAPHY_CUDA_CHECK(cudaMemsetAsync(d_max.data(), 0, sizeof(unsigned), s));
    if (n_pix) max_abs_bits_kernel<<<grid_for(n_pix), 256, 0, s>>>(values, n_pix, d_max.data());
    unsigned bits = 0;
    VC_TOMOGRAPHY_CUDA_CHECK(cudaMemcpyAsync(&bits, d_max.data(), sizeof(unsigned), cudaMemcpyDeviceToHost, s));
    VC_TOMOGRAPHY_CUDA_CHECK(cudaStreamSynchronize(s));
    float vmax;
    std::memcpy(&vmax, &bits, sizeof vmax);
    return vmax;
}
}  // namespace
}  // namespace vc_tomography::cuda
