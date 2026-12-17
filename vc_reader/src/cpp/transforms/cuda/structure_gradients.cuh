#pragma once
#include "separable_filter.cuh"
#include "../cpu/structure_tensor.hpp"

namespace vcr::transforms::cuda::structure_detail {
using namespace structure_tensor_detail;
using filter_detail::convolve_axis;
using filter_detail::separable_cuda;
using filter_detail::separable_into;
using filter_detail::separable_into_from;
using filter_detail::separable_product_into;
template<class T, class S> __device__ void scale_copy(KernelIndex vcr_launch, const S* in, T* out, std::size_t n, double scale) {
    EACH_INDEX(n) out[i] = T(double(in[i])*scale);
}
struct scale_copy_launch {
    template<class... Args> __device__ void operator()(KernelIndex index, Args... args) const { scale_copy(index,args...); }
};

// Reused by structure-tensor output and iterative diffusion. Volume buffers and
// derivative taps are allocated once; all filtering stays on the caller's stream.
template<class T> struct Gradients {
    Buffer<T> base, scratch, local;
    std::vector<Buffer<T>> gradient;
    std::vector<T*> pointers;
    std::unique_ptr<Buffer<T*>> table;
    std::vector<std::vector<Taps>> taps;
    std::vector<Taps> smoothing;
    Gradients(const StructureTensor& t, const Grid& grid, bool need_table = true)
        : base(grid.size), scratch(grid.size), local(grid.size),
          taps(gradient_taps(t,grid.shape.size())) {
        if (t.derivative == Derivative::Pavel && t.sigma > 0)
            smoothing.assign(grid.shape.size(),torch_gaussian(t.sigma));
        for (std::size_t a = 0; a < grid.shape.size(); ++a) {
            gradient.emplace_back(grid.size); pointers.push_back(gradient.back().ptr);
        }
        if (need_table) table = std::make_unique<Buffer<T*>>(pointers);
    }
    template<class S> void compute(const S* input, const StructureTensor& t, const Grid& grid) {
        const auto n = grid.size;
        const T* data = nullptr;
        if constexpr (std::is_same_v<S, T>) {
            if (t.scale == 1.0) {
                if (smoothing.empty()) {
                    data = input;
                } else {
                    separable_into(input, base.ptr, scratch.ptr, grid, smoothing, t.boundary);
                    data = base.ptr;
                }
            } else {
                launch(blocks(n),256,0,vcr::device::stream(),scale_copy_launch{},input,base.ptr,n,t.scale);
                if (!smoothing.empty()) separable_into(base.ptr, base.ptr, scratch.ptr, grid, smoothing, t.boundary);
                data = base.ptr;
            }
        } else {
            launch(blocks(n),256,0,vcr::device::stream(),scale_copy_launch{},input,base.ptr,n,t.scale);
            if (!smoothing.empty()) separable_into(base.ptr, base.ptr, scratch.ptr, grid, smoothing, t.boundary);
            data = base.ptr;
        }
        // In 3D, gy and gx share the identical axis-0 smoothing pass S_z(data).
        if (gradient.size() == 3) {
            separable_into(data, gradient[0].ptr, local.ptr, grid, taps[0], t.boundary);
            const Taps& sz_taps = taps[1][0];
            const T* sz = data;
            if (!(sz_taps.radius == 0 && sz_taps.weights[0] == 1)) {
                convolve_axis(data, scratch.ptr, grid, 0,
                              std::vector<T>(sz_taps.weights.begin(), sz_taps.weights.end()), t.boundary);
                sz = scratch.ptr;
            }
            separable_into_from<T>(sz, gradient[1].ptr, local.ptr, grid, taps[1], 1, t.boundary);
            separable_into_from<T>(sz, gradient[2].ptr, local.ptr, grid, taps[2], 1, t.boundary);
        } else {
            for (std::size_t a = 0; a < gradient.size(); ++a)
                separable_into(data, gradient[a].ptr, local.ptr, grid, taps[a], t.boundary);
        }
    }
};
}
