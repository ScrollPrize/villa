#pragma once
#include "resident.cuh"
#include "../shared/separable_filter.hpp"

namespace vcr::transforms::cuda::filter_detail {
using namespace vcr::transforms::filter_detail;
template<class T> struct ProductSource {
    const T* a;
    const T* b;
    __device__ T operator[](std::size_t i) const { return a[i] * b[i]; }
};
template<class T, class Source> __device__ void eval_source(KernelIndex vcr_launch, Source src, T* dst, std::size_t n) {
    EACH_INDEX(n) dst[i] = src[i];
}
struct eval_source_launch {
    template<class... Args> __device__ void operator()(KernelIndex index, Args... args) const { eval_source(index, args...); }
};
template<class T, class Source> __device__ void convolution(KernelIndex vcr_launch, Source src, T* dst, Layout g, int axis, const T* weights, int radius, Boundary mirror) {
    EACH_INDEX(g.size) {
        const auto x = g.coord(i, axis), base = i - x * g.stride[axis];
        T sum = 0;
        for (int j = -radius; j <= radius; ++j) {
            const auto at = neighbour(static_cast<long long>(x)+j, g.shape[axis], mirror);
            if (at >= 0) sum += weights[j+radius] * src[base + std::size_t(at) * g.stride[axis]];
        }
        dst[i] = sum;
    }
}
struct convolution_launch {
    template<class... Args> __device__ void operator()(KernelIndex index, Args... args) const { convolution(index,args...); }
};
// Extend a tile once, then reuse its samples for every tap. The contiguous
// axis uses a row; other axes use 32 adjacent lines so global loads coalesce
// and compute multiple outputs per thread along the axis to cut halo traffic.
template<class T, class Index, bool Contiguous, unsigned Width, class Source, class Weights>
__device__ void convolution_tile(KernelIndex vcr_launch, Source src, T* dst, Index extent, Index stride,
                                Index lines, const Weights& weights, int radius, Boundary edge) {
    extern __shared__ __align__(16) unsigned char storage[];
    T* tile = reinterpret_cast<T*>(storage);
    constexpr unsigned lanes = Contiguous ? 1u : 32u;
    const Index chunks = (extent - 1) / Width + 1;
    const std::size_t groups = (std::size_t(lines) - 1) / lanes + 1;
    const std::size_t count = groups * chunks;
    const unsigned loaded = (Width + 2u * unsigned(radius)) * lanes;
    const unsigned lane = Contiguous ? 0u : (threadIdx.x & 31u);
    for (std::size_t block = vcr_launch.block; block < count; block += vcr_launch.blocks) {
        const Index tile_index = Index(block);
        const Index start = (tile_index % chunks) * Width;
        const Index first_line = (tile_index / chunks) * lanes;
        const Index line = first_line + lane;
        const bool valid_line = line < lines;
        const Index base = !valid_line ? Index(0) :
            (Contiguous ? line * extent : (line / stride) * extent * stride + line % stride);
        for (unsigned j = threadIdx.x; j < loaded; j += blockDim.x) {
            const long long x = static_cast<long long>(start) + (Contiguous ? j : (j >> 5)) - radius;
            if (valid_line) {
                const auto mapped = neighbour(x, extent, edge);
                tile[j] = mapped < 0 ? T(0) : src[base + (Contiguous ? Index(mapped) : Index(mapped) * stride)];
            } else tile[j] = T(0);
        }
        __syncthreads();
        if (valid_line) {
            if constexpr (Contiguous) {
                const Index x = start + threadIdx.x;
                if (x < extent) {
                    T sum = 0;
                    for (int j = 0; j <= 2 * radius; ++j)
                        sum += weights[j] * tile[threadIdx.x + unsigned(j)];
                    dst[base + x] = sum;
                }
            } else {
                for (unsigned r = threadIdx.x >> 5; r < Width; r += 8u) {
                    const Index x = start + r;
                    if (x < extent) {
                        T sum = 0;
                        const unsigned sm = r * 32u + lane;
                        for (int j = 0; j <= 2 * radius; ++j)
                            sum += weights[j] * tile[sm + unsigned(j) * 32u];
                        dst[base + x * stride] = sum;
                    }
                }
            }
        }
        __syncthreads();
    }
}
template<class T, class Index, bool Contiguous, unsigned Width> struct convolution_tile_launch3 {
    static constexpr bool inline_arguments = true;
    template<class... Args> __device__ void operator()(KernelIndex index, const Args&... args) const {
        convolution_tile<T,Index,Contiguous,Width>(index,args...);
    }
};
template<class T, class Index, class Source, class Weights>
void launch_convolution_tile(Source src, T* dst, const Grid& g,
                             int axis, Weights weights, int radius, Boundary edge) {
    const Index extent = Index(g.shape[axis]), stride = Index(g.stride[axis]);
    const Index lines = Index(g.size / extent);
    const bool contiguous = stride == 1;
    if (contiguous) {
        const auto count = std::size_t(lines) * ((extent - 1) / 128 + 1);
        const unsigned blocks = unsigned(std::min<std::size_t>(count,65535));
        launch(blocks,128,(128+2*radius)*sizeof(T),vcr::device::stream(),
               convolution_tile_launch3<T,Index,true,128>{}, src,dst,extent,stride,lines,weights,radius,edge);
    } else if (radius <= 16) {
        constexpr unsigned W = sizeof(T) == 4 ? 32u : 16u;
        const auto count = ((std::size_t(lines) - 1) / 32 + 1) * ((extent - 1) / W + 1);
        const unsigned blocks = unsigned(std::min<std::size_t>(count,65535));
        launch(blocks,256,(W+2*radius)*32*sizeof(T),vcr::device::stream(),
               convolution_tile_launch3<T,Index,false,W>{}, src,dst,extent,stride,lines,weights,radius,edge);
    } else {
        const auto count = ((std::size_t(lines) - 1) / 32 + 1) * ((extent - 1) / 8 + 1);
        const unsigned blocks = unsigned(std::min<std::size_t>(count,65535));
        launch(blocks,256,(8+2*radius)*32*sizeof(T),vcr::device::stream(),
               convolution_tile_launch3<T,Index,false,8>{}, src,dst,extent,stride,lines,weights,radius,edge);
    }
}
template<class T, int MaxTaps> struct InlineWeights {
    T values[MaxTaps]{};
    __device__ T operator[](int i) const { return values[i]; }
};
template<class T, class Source> void convolve_axis_source(Source source, T* dest, const Grid& grid, int axis,
                                                          const std::vector<T>& host, Boundary edge) {
    const Layout g(grid);
    const int radius = int(host.size()/2);
    // Bound shared memory independently of the tap count. Wide filters retain the
    // general implementation; large arrays retain full-width indexing.
    if (radius <= 32) {
        const auto tiled=[&](auto weights) {
            // Leave headroom for the final partial tile's inactive threads.
            if (g.size <= 0xffffff00ull)
                launch_convolution_tile<T,unsigned>(source,dest,grid,axis,weights,radius,edge);
            else launch_convolution_tile<T,std::size_t>(source,dest,grid,axis,weights,radius,edge);
        };
        constexpr int inline_radius = sizeof(T) == 4 ? 16 : 8;
        if (radius <= inline_radius) {
            // Short filters fit in the launch packet, avoiding a separate
            // device allocation and host upload for every sample and axis.
            InlineWeights<T, 2 * inline_radius + 1> weights;
            std::copy(host.begin(),host.end(),weights.values);
            tiled(weights);
        } else {
            Buffer<T> weights(host);
            tiled(weights.ptr);
        }
    } else {
        Buffer<T> weights(host);
        launch(blocks(g.size),256,0,vcr::device::stream(), convolution_launch{}, source,dest,g,axis,weights.ptr,radius,edge);
    }
    check(cudaGetLastError());
}
template<class T> void convolve_axis(const T* source, T* dest, const Grid& grid, int axis,
                                     const std::vector<T>& host, Boundary edge) {
    convolve_axis_source<T>(source, dest, grid, axis, host, edge);
}
// In-place separable filter through one scratch buffer of the same size.
template<class T> void separable_cuda(T*& data, T*& scratch, const Grid& grid, const std::vector<Taps>& taps, Boundary edge) {
    for (std::size_t a = 0; a < taps.size(); ++a) {
        if (taps[a].radius == 0 && taps[a].weights[0] == 1) continue;
        convolve_axis(data,scratch,grid,int(a),std::vector<T>(taps[a].weights.begin(), taps[a].weights.end()),edge);
        std::swap(data,scratch);
    }
}
// Separable filter from src (pointer or ProductSource) landing directly in dst.
// When src does not alias dst, parity planning avoids any pre- or post-copies.
template<class T, class Source>
void separable_into_from(Source src, T* dst, T* scratch, const Grid& grid,
                         const std::vector<Taps>& taps, std::size_t start_axis, Boundary edge) {
    std::size_t active = 0;
    for (std::size_t a = start_axis; a < taps.size(); ++a)
        if (!(taps[a].radius == 0 && taps[a].weights[0] == 1)) ++active;
    if (active == 0) {
        if constexpr (std::is_same_v<Source, const T*> || std::is_same_v<Source, T*>) {
            if (src != dst)
                check(copy_async(dst, src, grid.size * sizeof(T), cudaMemcpyDeviceToDevice, vcr::device::stream()));
        } else {
            launch(blocks(grid.size), 256, 0, vcr::device::stream(), eval_source_launch{}, src, dst, grid.size);
            check(cudaGetLastError());
        }
        return;
    }
    bool aliases_dst = false;
    if constexpr (std::is_same_v<Source, const T*> || std::is_same_v<Source, T*>)
        aliases_dst = (src == dst);
    T* target = aliases_dst ? scratch : ((active % 2 == 1) ? dst : scratch);
    T* other = (target == dst) ? scratch : dst;
    bool first = true;
    const T* cur = nullptr;
    for (std::size_t a = start_axis; a < taps.size(); ++a) {
        if (taps[a].radius == 0 && taps[a].weights[0] == 1) continue;
        std::vector<T> host(taps[a].weights.begin(), taps[a].weights.end());
        if (first) {
            convolve_axis_source<T>(src, target, grid, int(a), host, edge);
            first = false;
        } else {
            convolve_axis_source<T>(cur, target, grid, int(a), host, edge);
        }
        cur = target;
        std::swap(target, other);
    }
    if (cur != dst)
        check(copy_async(dst, cur, grid.size * sizeof(T), cudaMemcpyDeviceToDevice, vcr::device::stream()));
}
template<class T>
void separable_into(const T* src, T* dst, T* scratch, const Grid& grid, const std::vector<Taps>& taps, Boundary edge) {
    separable_into_from<T>(src, dst, scratch, grid, taps, 0, edge);
}
template<class T>
void separable_product_into(const T* a, const T* b, T* dst, T* scratch, const Grid& grid, const std::vector<Taps>& taps, Boundary edge) {
    separable_into_from<T>(ProductSource<T>{a, b}, dst, scratch, grid, taps, 0, edge);
}
} // namespace vcr::transforms::cuda::filter_detail
