#include "geometry/WindingFieldCuda.hpp"
#include <cuda_runtime.h>
#include <thrust/copy.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <algorithm>

namespace vc::geometry::winding_field {
namespace {

void check(cudaError_t status, const char* what)
{
    if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

template<class T> class Buffer {
public:
    Buffer() = default;
    explicit Buffer(size_t count) : count_(count) {
        check(cudaMalloc(&data_, std::max<size_t>(1, count) * sizeof(T)), "cudaMalloc");
        check(cudaMemset(data_, 0, std::max<size_t>(1, count) * sizeof(T)), "cudaMemset");
    }
    Buffer(Buffer&& other) noexcept : data_(std::exchange(other.data_, nullptr)), count_(std::exchange(other.count_, 0)) {}
    Buffer& operator=(Buffer&& other) noexcept { std::swap(data_, other.data_); std::swap(count_, other.count_); return *this; }
    ~Buffer() { cudaFree(data_); }
    T* data() const { return data_; }
    size_t size() const { return count_; }
private:
    T* data_ = nullptr;
    size_t count_ = 0;
};

constexpr int threads = 256;
// Elements reduced by one thread; the partial results are combined on the host in order.
constexpr int64_t grain = 256;
unsigned blocks(int64_t count) { return unsigned((count + threads - 1) / threads); }

template<class F> __global__ void eachKernel(F f, int64_t count)
{
    const int64_t n = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n < count) f(n);
}
template<class F> __global__ void reduceKernel(F f, int64_t count, double* partial, bool least)
{
    const int64_t t = int64_t(blockIdx.x) * blockDim.x + threadIdx.x, first = t * grain;
    if (first >= count) return;
    double v = f(first);
    for (int64_t n = first + 1; n < first + grain && n < count; ++n) {
        const double next = f(n);
        v = least ? fmin(v, next) : v + next;
    }
    partial[t] = v;
}

struct NonZero { __host__ __device__ bool operator()(Index v) const { return v != 0; } };

struct CudaBackend {
    template<class T> using Array = Buffer<T>;
    Buffer<double> partial;
    std::vector<double> hostPartial;

    template<class T> Array<T> array(int64_t count) const { return Array<T>(size_t(count)); }
    template<class T> Array<T> upload(const std::vector<T>& host) const {
        Array<T> out(host.size());
        if (!host.empty()) check(cudaMemcpy(out.data(), host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
        return out;
    }
    void download(const Array<double>& from, std::vector<double>& to) const {
        to.resize(from.size());
        if (!to.empty()) check(cudaMemcpy(to.data(), from.data(), to.size() * sizeof(double), cudaMemcpyDeviceToHost), "download");
    }
    // list = the `listed` indices in [0, count) whose mark is set, in order.
    void select(int64_t count, const Array<Index>& mark, int64_t listed, Array<Index>& list) const {
        list = Array<Index>(size_t(listed));
        const auto end = thrust::copy_if(thrust::device, thrust::counting_iterator<Index>(0), thrust::counting_iterator<Index>(Index(count)),
                                         thrust::device_pointer_cast(mark.data()), thrust::device_pointer_cast(list.data()), NonZero());
        if (end - thrust::device_pointer_cast(list.data()) != listed) throw std::runtime_error("winding field node selection");
    }
    template<class F> void each(int64_t count, const F& f) const {
        if (count > 0) eachKernel<<<blocks(count), threads>>>(f, count);
    }
    template<class F> std::vector<double>& reduce(int64_t count, const F& f, bool least) {
        const size_t partials = size_t((count + grain - 1) / grain);
        if (partial.size() < partials) partial = Buffer<double>(partials);
        reduceKernel<<<blocks(int64_t(partials)), threads>>>(f, count, partial.data(), least);
        hostPartial.resize(partials);
        check(cudaMemcpy(hostPartial.data(), partial.data(), partials * sizeof(double), cudaMemcpyDeviceToHost), "winding field kernels");
        return hostPartial;
    }
    template<class F> double sum(int64_t count, const F& f) {
        double total = 0;
        if (count > 0) for (const double v : reduce(count, f, false)) total += v;
        return total;
    }
    template<class F> double least(int64_t count, const F& f) {
        if (count <= 0) throw std::invalid_argument("the least of no winding field nodes");
        const auto& parts = reduce(count, f, true);
        return *std::min_element(parts.begin(), parts.end());
    }
};

}

std::vector<double> solveLevelsCuda(const std::vector<LevelInput>& inputs, const SolveOptions& options,
                                    std::vector<LevelOutcome>& outcomes, int device)
{
    // The levels with few nodes cost more to start on the device than to solve on one thread.
    constexpr int64_t hostNodes = 2000;
    size_t small = 0;
    while (small < inputs.size() && inputs[small].nodes <= hostNodes) ++small;
    HostBackend host{1};
    std::unique_ptr<LevelState<HostBackend>> coarse;
    auto values = solveLevels(host, inputs, 0, small, options, outcomes, coarse);
    if (small == inputs.size()) return values;
    check(cudaSetDevice(device), "cudaSetDevice");
    CudaBackend backend;
    std::unique_ptr<LevelState<CudaBackend>> state;
    if (coarse) {
        state = std::make_unique<LevelState<CudaBackend>>();
        state->lattice = coarse->lattice;
        state->map = backend.upload(coarse->map);
        state->x = backend.upload(coarse->x);
        state->density = backend.upload(coarse->density);
        for (size_t a = 0; a < 3; ++a) state->direction[a] = backend.upload(coarse->direction[a]);
    }
    values = solveLevels(backend, inputs, small, inputs.size(), options, outcomes, state);
    check(cudaGetLastError(), "winding field kernels");
    return values;
}

}
