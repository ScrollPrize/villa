#include <cub/block/block_reduce.cuh>
#include "common/motion_core.hpp"
#include "cufft_utils.cuh"

namespace vc_tomography::cuda {
using namespace motion;

void motion_capture(Strips strips, int scan, int first, int count, const float* sums, const float* weights,
                    int rows, int cols, int y0, int x0) {
    each(std::size_t(count) * strips.rows * width, Capture{strips, scan, first, sums, weights, rows, cols, y0, x0});
}
void motion_patches(const float* image, int n, const Site* sites, int count, float* out) {
    each(std::size_t(count) * side * side, Patches{image, n, sites, out});
}
void motion_difference(float* dst, const float* next, const float* centre, const Column* columns, int nr, int nx) {
    each(std::size_t(nr) * nx, Difference{dst, next, centre, columns, nx});
}

namespace {
constexpr int threads = 256;
__global__ void support(Strips strips, int y, int* valid) {
    const auto* row = strips.main + (std::size_t(blockIdx.x) * strips.rows + y) * width;
    bool ok = true;
    for (int j = threadIdx.x; j < width * (height + 1); j += threads) ok &= row[j] > 0;
    const int all = __syncthreads_and(ok);
    if (!threadIdx.x) valid[blockIdx.x] = all;
}

// One block per detector row. Demean across the same detector columns
// before tapering in all three coordinates.
__global__ void window(Strips strips, int y, const int* starts, float* data) {
    const int t = blockIdx.x / height, r = blockIdx.x % height, x = threadIdx.x;
    const int j = starts[blockIdx.y / 2] + t;
    const auto* src = blockIdx.y % 2 ? strips.other : strips.main;
    const float v = logf(src[(std::size_t(j) * strips.rows + y + r) * width + x]);
    using Sum = cub::BlockReduce<double, width>;
    __shared__ Sum::TempStorage scratch;
    __shared__ float mean;
    const auto sum = Sum(scratch).Sum(double(v));
    if (!x) mean = float(sum / width);
    __syncthreads();
    const float w = hann(t, length) * hann(r, height) * hann(x, width);
    data[blockIdx.y * block + blockIdx.x * width + x] = (v - mean) * w;
}

struct SumNormal {
    __device__ Normal operator()(Normal a, Normal b) const { a.add(b); return a; }
};
struct SumPair {
    __device__ double2 operator()(double2 a, double2 b) const { return {a.x + b.x, a.y + b.y}; }
};
// All the frequencies of a velocity cell stay on the block over the
// iterations. No frequency or displacement volume comes back to the host.
__global__ void observe(const cufftComplex* data, const Frequency* bins, const int* offsets, float advance, Observation* out) {
    const int g = blockIdx.x, id = threadIdx.x;
    const auto* a = data + 2 * blockIdx.y * complex_block;
    const auto* b = a + complex_block;
    const int first = offsets[g], count = offsets[g + 1] - first;
    extern __shared__ Cross cross[];
    Normal n{};
    for (int j = id; j < count; j += threads) {
        const auto f = bins[first + j];
        const auto v = a[f.index], w = b[f.index];
        cross[j] = n.sample(f, v.x, v.y, w.x, w.y, advance);
    }
    using Mat = cub::BlockReduce<Normal, threads>;
    using Vec = cub::BlockReduce<double2, threads>;
    __shared__ Mat::TempStorage matrix;
    __shared__ Vec::TempStorage vector;
    __shared__ float u, z;
    n = Mat(matrix).Reduce(n, SumNormal{});
    if (!id) u = z = 0;
    for (int l = 0; l <= iterations; ++l) {
        __syncthreads();
        double2 v{};
        for (int j = id; j < count; j += threads) {
            const Cross c = cross[j];
            if (l == iterations) v.x += c.real(u, z);
            else {
                const float im = c.imag(u, z);
                v.x += im * c.x;
                v.y += im * c.y;
            }
        }
        v = Vec(vector).Reduce(v, SumPair{});
        if (!id) {
            if (l == iterations) out[blockIdx.y * groups + g] = n.result(v.x, u, z);
            else n.update(v.x, v.y, u, z);
        }
    }
}
}  // namespace

void motion_support(Strips strips, int y, int count, int* supported) {
    DeviceBuffer<int> valid(count);
    support<<<count, threads>>>(strips, y, valid.data());
    VC_TOMOGRAPHY_CUDA_CHECK(cudaGetLastError());
    valid.download(supported);
}

void motion_observe(Strips strips, int y, const std::vector<int>& starts, double advance, Observation* out) {
    const auto& spec = spectrum();
    int max_count = 0;
    for (int j = 0; j < groups; ++j) max_count = std::max(max_count, spec.start[j + 1] - spec.start[j]);
    DeviceBuffer<Frequency> bins;
    DeviceBuffer<int> indices, offsets;
    bins.upload(spec.bins.data(), spec.bins.size());
    indices.upload(starts.data(), starts.size());
    offsets.upload(spec.start.data(), spec.start.size());
    DeviceBuffer<Observation> result(starts.size() * groups);
    constexpr int batch = 16;
    int dims[] = {length, height, width};
    CufftPlan plan, tail;
    for (int i = 0; i < int(starts.size()); i += batch) {
        const int n = std::min(batch, int(starts.size()) - i);
        auto& fft = n == batch ? plan : tail;
        if (!fft) fft.make(3, dims, CUFFT_R2C, 2 * n, "motion window");
        auto* real = grown(fft_scratch().real[0], 2 * n * block);
        auto* data = grown(fft_scratch().cplx[0], 2 * n * complex_block);
        window<<<dim3(length * height, 2 * n), width>>>(strips, y, indices.data() + i, real);
        VC_TOMOGRAPHY_CUDA_CHECK(cudaGetLastError());
        cufft_check(cufftExecR2C(fft.bind(nullptr), real, data), "motion spectrum");
        observe<<<dim3(groups, n), threads, max_count * sizeof(Cross)>>>(data, bins.data(), offsets.data(),
                                                                         float(advance), result.data() + i * groups);
        VC_TOMOGRAPHY_CUDA_CHECK(cudaGetLastError());
    }
    result.download(out);
}
}  // namespace vc_tomography::cuda
