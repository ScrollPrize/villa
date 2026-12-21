#include "common/fresnel_core.hpp"
#include "cuda_utils.cuh"

namespace vc_tomography::projection::kernel::fresnel {
int cuda_batch_size(int padded_pixels) {
    int device = 0, bytes = 0;
    VC_TOMOGRAPHY_CUDA_CHECK(cudaGetDevice(&device));
    VC_TOMOGRAPHY_CUDA_CHECK(cudaDeviceGetAttribute(&bytes, cudaDevAttrL2CacheSize, device));
    // The real and spectral workspaces take about 16 bytes per padded
    // pixel. Leave half of L2 for FFT scratch, the transfer and the inputs.
    const int pixels = std::clamp(bytes / 32, 1 << 17, 1 << 22);
    int frames = 1;
    while (frames < 256 && frames <= pixels / padded_pixels / 2) frames *= 2;
    return frames;
}

void run_cuda(const Extend& op, std::size_t n) { vc_tomography::cuda::each(n, op); }
void run_cuda(const Rotate& op, std::size_t n) { vc_tomography::cuda::each(n, op); }
void run_cuda(const Readout& op, std::size_t n) { vc_tomography::cuda::each(n, op); }
void run_cuda(const Backward& op, std::size_t n) { vc_tomography::cuda::each(n, op); }
void run_cuda(const Fold& op, std::size_t n) { vc_tomography::cuda::each(n, op); }
} // namespace vc_tomography::projection::kernel::fresnel
