#include "cuda_utils.cuh"
#include "common/gaussian_adapt.hpp"
#include <cub/device/device_scan.cuh>
#include <cub/block/block_reduce.cuh>
#include <type_traits>

namespace vc_tomography::projection::kernel::gauss::field::cuda {

// One partial per block keeps large scans parallel with a bounded scratch
// allocation. Both stages use a fixed reduction tree without atomics.
namespace {
constexpr int reduction_width = 256;
using Reduction = cub::BlockReduce<double, reduction_width, cub::BLOCK_REDUCE_RAKING>;
template<bool Final, bool Vertical = false>
__global__ void detector_sum(DetectorTerms op) {
    __shared__ typename Reduction::TempStorage temp;
    double value = 0;
    if constexpr (Final) {
        for (std::size_t j = threadIdx.x; j < op.lanes; j += blockDim.x) value += op.partial[j];
    } else {
        value = op.sum<Vertical>(blockIdx.x * blockDim.x + threadIdx.x, gridDim.x * blockDim.x);
    }
    const double sum = Reduction(temp).Sum(value);
    if (!threadIdx.x) op.partial[blockIdx.x] = sum;
}
}  // namespace

double detector_loss(DetectorTerms op) {
    op.lanes = std::min(op.lanes, (op.pixels + reduction_width-1) / reduction_width);
    if (op.vertical) detector_sum<false, true><<<unsigned(op.lanes), reduction_width>>>(op);
    else detector_sum<false><<<unsigned(op.lanes), reduction_width>>>(op);
    VC_TOMOGRAPHY_CUDA_CHECK(cudaGetLastError());
    if (op.lanes > 1) {
        detector_sum<true><<<1, reduction_width>>>(op);
        VC_TOMOGRAPHY_CUDA_CHECK(cudaGetLastError());
    }
    double sum;
    VC_TOMOGRAPHY_CUDA_CHECK(cudaMemcpy(&sum, op.partial, sizeof(sum), cudaMemcpyDeviceToHost));
    return sum;
}

// The quantization unit is common to every voxel. Amortize division by
// refining the rounded reciprocal product twice. The first correction
// yields a faithful quotient (the pre-rounding error is O(epsilon^2)).
// The second gives round-to-nearest by the Markstein iteration, Theorem 5
// of "Newton-Raphson Algorithms for Floating-Point Division" (ASAP 2010).
struct ReciprocalScatter {
    double inv;
    HR_HD void operator()(Sum* out, double peak, double value, double unit) const {
        const double n = peak*value;
        const double q = n*inv;
        const double t = ::fma(::fma(-q, unit, n), inv, q);
        scatter(out, ::fma(::fma(-t, unit, n), inv, t));
    }
};

template<class F, unsigned Lanes = 1>
struct ScaledSupport {
    F op;
    __device__ void operator()(std::size_t j) const {
        const ReciprocalScatter store{__drcp_rn(op.render.unit)};
        if constexpr (Lanes == 1) {
            op(j, store);
        } else {
            const auto index = j / Lanes;
            const auto i = op.order ? std::size_t(op.order[index]) : index;
            if (op.selected(i))
                columns<false, false, Lanes>(op.render, component(op.g[i]), unsigned(j % Lanes), store);
        }
    }
};

template<class F>
void launch(F op, std::size_t n) {
    if constexpr (std::is_same_v<F, Support<false>> || std::is_same_v<F, Support<true>>) {
        // PeakBound limits the quotient to about 2^62 and the unit to
        // below 2^67. Leave ample exponent range for the product residual
        // of every quotient near an integer rounding boundary. Smaller
        // units retain the direct division, even for subnormal inputs.
        if (op.render.unit >= 0x1p-900) {
            if constexpr (std::is_same_v<F, Support<false>>) {
                if (op.parallel_columns)
                    return vc_tomography::cuda::each(n * 16, ScaledSupport<F, 16>{op});
            }
            return vc_tomography::cuda::each(n, ScaledSupport<F>{op});
        }
    }
    vc_tomography::cuda::each(n, op);
}
template void launch(FillMasks, std::size_t);
template void launch(CheckMasks, std::size_t);
template void launch(CopyTable, std::size_t);
template void launch(Seed, std::size_t);
template void launch(PeakBound, std::size_t);
template void launch(SumLanes, std::size_t);
template void launch(BuildFootprint, std::size_t);
template void launch(ClassifySupport, std::size_t);
template void launch(Partition, std::size_t);
template void launch(Support<true>, std::size_t);
template void launch(Support<false>, std::size_t);
template void launch(Gradient<true>, std::size_t);
template void launch(Gradient<false>, std::size_t);
template void launch(CompareGradients, std::size_t);
template void launch(SumComparisons, std::size_t);
template void launch(Update, std::size_t);
template void launch(KeepActive, std::size_t);
template void launch(Classify, std::size_t);
template void launch(Insert, std::size_t);
template void launch(Find, std::size_t);
template void launch(Pairs, std::size_t);
template void launch(Edit, std::size_t);
template void launch(Remap, std::size_t);

void offsets(const int* counts, int* index, int n) {
    std::size_t bytes = 0;
    VC_TOMOGRAPHY_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, bytes, counts, index, n));
    vc_tomography::cuda::DeviceBuffer<unsigned char> work(bytes);
    VC_TOMOGRAPHY_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(work.data(), bytes, counts, index, n));
}

}  // namespace vc_tomography::projection::kernel::gauss::field::cuda
