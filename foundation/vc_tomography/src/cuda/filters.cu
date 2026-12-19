#include "cuda_utils.cuh"
#include "../common/response_columns.hpp"
#include "vc_tomography/filters.hpp"

namespace vc_tomography::cuda {

void filter_columns(response::Gather op, std::size_t rows) { each(rows * op.width, op); }
void filter_columns(response::Blend op, std::size_t rows) { each(rows * op.width, op); }

namespace {
template <int R>
__global__ void median_kernel(const float* __restrict__ src, float* __restrict__ dst, int n_frames, int H, int W) {
    constexpr int K = (2 * R + 1) * (2 * R + 1);
    const size_t total = static_cast<size_t>(n_frames) * H * W;
    VC_TOMOGRAPHY_GRID_STRIDE(i, total) {
        const int x = static_cast<int>(i % W), y = static_cast<int>((i / W) % H);
        const float* fr = src + (i / (static_cast<size_t>(H) * W)) * H * W;
        float v[K];
        int k = 0;
        for (int dy = -R; dy <= R; ++dy) {
            const int yy = min(max(y + dy, 0), H - 1);
            for (int dx = -R; dx <= R; ++dx) v[k++] = fr[static_cast<size_t>(yy) * W + min(max(x + dx, 0), W - 1)];
        }
        // partial selection sort up to the median
        for (int a = 0; a <= K / 2; ++a) {
            int m = a;
            for (int b = a + 1; b < K; ++b)
                if (v[b] < v[m]) m = b;
            const float t = v[a]; v[a] = v[m]; v[m] = t;
        }
        dst[i] = v[K / 2];
    }
}
DeviceBuffer<float>& median_buffer() {
    thread_local DeviceBuffer<float> tmp;
    thread_local ThreadScratch scratch(tmp);
    return tmp;
}
}  // namespace

std::size_t median_scratch_bytes() {
    return median_buffer().size() * sizeof(float);
}

void median_frames(float* frames, int n_frames, int H, int W, int radius, void* stream) {
    cudaStream_t s = as_stream(stream);
    const size_t n = static_cast<size_t>(n_frames) * H * W;
    if (!n) return;
    auto& tmp = median_buffer();
    tmp.ensure(n);
    VC_TOMOGRAPHY_CUDA_CHECK(cudaMemcpyAsync(tmp.data(), frames, n * sizeof(float), cudaMemcpyDeviceToDevice, s));
    const unsigned grid = grid_for(n);
    switch (radius) {
        case 1: median_kernel<1><<<grid, 256, 0, s>>>(tmp.data(), frames, n_frames, H, W); break;
        case 2: median_kernel<2><<<grid, 256, 0, s>>>(tmp.data(), frames, n_frames, H, W); break;
        case 3: median_kernel<3><<<grid, 256, 0, s>>>(tmp.data(), frames, n_frames, H, W); break;
        default: throw Error("median: radius must be 1..3");
    }
    VC_TOMOGRAPHY_CUDA_CHECK(cudaGetLastError());
}

}  // namespace vc_tomography::cuda
