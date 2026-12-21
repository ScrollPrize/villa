#include "fixed_sum.cuh"
#include "transpose.cuh"
#include "common/projector_backend.hpp"
#include "common/opposed.hpp"

namespace vc_tomography::projection::kernel::opposed::cuda {
using vc_tomography::cuda::each;
void run(Gather f, std::size_t n) { each(n, f); }
void run(WeightedSum f, std::size_t n) { each(n, f); }
void run(Mean f, std::size_t n) { each(n, f); }
void run(Taper f, std::size_t n) { each(n, f); }
void run(CrossSpectrum f, std::size_t n) { each(n, f); }
}

namespace vc_tomography::projection::kernel::cuda {
using namespace vc_tomography::cuda;

void run(Dot f) { each(f.lanes, f); }
void run(Correlate f, std::size_t count) { each(count, f); }
void run(SliceGather f, std::size_t count) { each(count, f); }
void run(ResidualMean f, std::size_t count) { each(count, f); }
void run(Direction f, std::size_t count) { each(count, f); }
void run(WindowProducts f, std::size_t count) { each(count, f); }
void run(background::FilterX f, std::size_t count) { each(count, f); }
void run(background::FilterY f, std::size_t count) { each(count, f); }
void run(background::FilterZ f, std::size_t count) { each(count, f); }
void run(TransverseMean<false> f, std::size_t count) { each(count, f); }
void run(TransverseMean<true> f, std::size_t count) { each(count, f); }
void run(elementwise::WeightedRow f, std::size_t count) { each(count, f); }
// For X walks, neighbouring detector columns visit neighbouring Y
// indices. Coalesce both orientations on large problems. Keep the
// ordinary path when the extra passes would cost more than they save.
static bool use_transpose(const Lattice& g, std::size_t count) {
    const int x = g.shape[0], y = g.shape[1], z = g.shape[2];
    return z <= 65535 && x <= 32 * 65535 && y <= 32 * 65535 &&
           count >= std::size_t(16) * std::max(x, y) * z;
}

// Neighbouring aperture and exposure samples traverse many of the same
// voxels. Trace them together while those voxels are in cache. Keep one
// thread per pixel for the original ordered, double-precision integration.
template<class Projection>
static __global__ void project_samples(Projection f, std::size_t count) {
    __shared__ double values[256];
    double* row = values + threadIdx.y * blockDim.x;
    const std::size_t stride = std::size_t(gridDim.x) * blockDim.y;
    for (std::size_t base = std::size_t(blockIdx.x) * blockDim.y; base < count; base += stride) {
        const auto i = base + threadIdx.y;
        if (i < count) row[threadIdx.x] = f.sample(i, threadIdx.x);
        __syncthreads();
        if (threadIdx.x == 0 && i < count) f.integrate(i, row);
        if (count - base > stride) __syncthreads();
    }
}

template<class Projection>
static void project_batch(Projection f, std::size_t count) {
    const unsigned samples = f.rays.across * f.rays.along;
    if (count && samples >= 4 && samples <= 32) {
        const dim3 block(samples, 256 / samples);
        project_samples<<<grid_for(count, block.y), block>>>(f, count);
        VC_TOMOGRAPHY_CUDA_CHECK(cudaGetLastError());
    } else each(count, f);
}
void project(NormalProjection f, std::size_t count) { project_batch(f, count); }
void project(Forward f, std::size_t count) {
    // A reconstruction has already allocated the integer sum workspace.
    // Reuse that storage, keeping prediction-only plans allocation-free.
    if (f.alternate && use_transpose(f.grid, count)) {
        const auto& n = f.grid.shape;
        transpose_xy(f.volume, f.alternate, n[0], n[1], n[2]);
    } else f.alternate = nullptr;
    project_batch(f, count);
}
void differentiate(Differentiate f, std::size_t count) { each(count, f); }

// Neighbouring angles update much the same patch of a slab. Visit that
// slab together to keep the atomic sums resident in cache. Each contribution
// is still rounded just once and goes to exactly the same integer sum.
static void scatter_slabs(Adjoint f, std::size_t count, int planes) {
    constexpr int width = 128;
    for (int k = 0; k < planes; k += width) {
        f.grid.first = k;
        f.grid.last = k + width - 1;
        each(count, f);
    }
}

void transpose(Adjoint f, std::size_t count, float* output, std::size_t voxels) {
    thread_local DeviceBuffer<unsigned> scratch;
    thread_local ThreadScratch release(scratch);
    const auto size = f.elements(count);
    f.unit = scatter_unit(f.grid, size, max_abs(f.input, size, scratch, nullptr));
    const auto& n = f.grid.shape;
    if (n[2] >= 2 && use_transpose(f.grid, count) && reinterpret_cast<std::uintptr_t>(output) % alignof(Sum) == 0) {
        Adjoint columns = f;
        columns.pass = Adjoint::Columns;
        columns.grid = transposed(f.grid);
        scatter_slabs(columns, count, n[0]);
        // The destination is unused until the last conversion. Use it to
        // transpose full planes in batches without another volume allocation.
        const auto plane = f.grid.stride[2];
        auto* temp = reinterpret_cast<Sum*>(output);
        for (int k = 0; k < n[2]; k += n[2] / 2) {
            const int batch = std::min(n[2] - k, n[2] / 2);
            transpose_xy(f.sums + k * plane, temp, n[1], n[0], batch);
            VC_TOMOGRAPHY_CUDA_CHECK(cudaMemcpyAsync(f.sums + k * plane, temp, batch * plane * sizeof(Sum), cudaMemcpyDeviceToDevice));
        }
        f.pass = Adjoint::Rows;
        scatter_slabs(f, count, std::max(n[1], n[2]));
    } else each(count, f);
    fixed_to_float(f.sums, output, voxels, f.unit);
}

void fixed_to_float(const Sum* sums, float* output, std::size_t n, double unit) {
    fixed_to_float_kernel<<<grid_for(n), 256>>>(sums, output, n, unit);
    VC_TOMOGRAPHY_CUDA_CHECK(cudaGetLastError());
}
}  // namespace vc_tomography::projection::kernel::cuda
