#include "geometry/WindingFieldCuda.hpp"
#include "geometry/WindingFieldSelect.hpp"
#include <cuda_runtime.h>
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

// A CUDA graph, instantiated.
class Graph {
public:
    Graph() = default;
    Graph(Graph&& other) noexcept : exec_(std::exchange(other.exec_, nullptr)) {}
    Graph& operator=(Graph&& other) noexcept { std::swap(exec_, other.exec_); return *this; }
    ~Graph() { if (exec_) cudaGraphExecDestroy(exec_); }
    cudaGraphExec_t exec_ = nullptr;
};

// Every kernel goes to the per-thread stream (copies on the legacy stream wait for it), which, unlike the legacy
// one, can be recorded into a graph.
const cudaStream_t stream = cudaStreamPerThread;
constexpr int threads = 256;
// Elements reduced by one thread, and of those results again by one thread; what is left is combined on the host, in order.
constexpr int64_t fine = 32, grain = 256;
unsigned blocks(int64_t count) { return unsigned((count + threads - 1) / threads); }

template<class F> __global__ void eachKernel(F f, int64_t count)
{
    const int64_t n = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n < count) f(n);
}
template<class F> __global__ void reduceKernel(F f, int64_t count, int64_t grain, double* partial, bool least)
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

struct CudaBackend {
    template<class T> using Array = Buffer<T>;
    Buffer<double> partial, combined;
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
        if (selectMarked(mark.data(), count, list.data()) != listed) throw std::runtime_error("winding field node selection");
    }
    template<class F> void each(int64_t count, const F& f) const {
        if (count > 0) eachKernel<<<blocks(count), threads, 0, stream>>>(f, count);
    }
    // A recorded sequence of `each` passes (no copies, no reductions), replayed as one graph: one launch instead of
    // one per pass. Record again whenever a pass's arguments change.
    using Recorded = Graph;
    template<class F> void record(Recorded& to, F body) const {
        to = Graph{};
        cudaGraph_t graph;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "graph capture");
        body();
        check(cudaStreamEndCapture(stream, &graph), "graph capture");
        const auto made = cudaGraphInstantiate(&to.exec_, graph, 0);
        cudaGraphDestroy(graph);
        check(made, "graph instantiation");
    }
    void replay(const Recorded& what) const { check(cudaGraphLaunch(what.exec_, stream), "graph launch"); }
    template<class F> std::vector<double>& reduce(int64_t count, const F& f, bool least) {
        const size_t firsts = size_t((count + fine - 1) / fine), partials = (firsts + size_t(grain) - 1) / size_t(grain);
        if (partial.size() < firsts) partial = Buffer<double>(firsts);
        if (combined.size() < partials) combined = Buffer<double>(partials);
        reduceKernel<<<blocks(int64_t(firsts)), threads, 0, stream>>>(f, count, fine, partial.data(), least);
        reduceKernel<<<blocks(int64_t(partials)), threads, 0, stream>>>(Value{partial.data()}, int64_t(firsts), grain, combined.data(), least);
        hostPartial.resize(partials);
        check(cudaMemcpy(hostPartial.data(), combined.data(), partials * sizeof(double), cudaMemcpyDeviceToHost), "winding field kernels");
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

void startCuda(int device)
{
    check(cudaSetDevice(device), "cudaSetDevice");
    check(cudaFree(nullptr), "CUDA start");
}

std::vector<double> solveLevelsCuda(const std::vector<LevelInput>& inputs, const SolveOptions& options,
                                    std::vector<LevelOutcome>& outcomes, int device)
{
    // The levels with few nodes cost more to run on the device than to solve on one thread.
    constexpr int64_t hostNodes = 200;
    size_t small = 0;
    while (small < inputs.size() && inputs[small].nodes <= hostNodes) ++small;
    HostBackend host{1};
    std::vector<std::unique_ptr<Rung<HostBackend>>> coarse;
    auto values = solveLevels(host, inputs, 0, small, options, outcomes, coarse);
    if (small == inputs.size()) return values;
    check(cudaSetDevice(device), "cudaSetDevice");
    CudaBackend backend;
    if (options.progress) options.progress("winding field: device set");
    std::vector<std::unique_ptr<Rung<CudaBackend>>> ladder;
    for (const auto& rung : coarse) ladder.push_back(uploadRung(backend, *rung));
    if (options.progress) options.progress("winding field: host levels on the device");
    values = solveLevels(backend, inputs, small, inputs.size(), options, outcomes, ladder);
    check(cudaGetLastError(), "winding field kernels");
    if (options.progress) options.progress("winding field: device levels solved");
    return values;
}

struct MapLevelsCuda::State {
    int device;
    CudaBackend backend;
    std::vector<std::unique_ptr<MapRung<CudaBackend>>> ladder;
};
MapLevelsCuda::MapLevelsCuda(int device)
{
    check(cudaSetDevice(device), "cudaSetDevice");
    state_ = std::make_unique<State>();
    state_->device = device;
}
MapLevelsCuda::~MapLevelsCuda()
{
    cudaSetDevice(state_->device);
    state_.reset();
}
MapOutcome MapLevelsCuda::solve(const MapLevelInput& input, const MapSolveOptions& options, std::vector<double>& values)
{
    check(cudaSetDevice(state_->device), "cudaSetDevice");
    const auto outcome = solveMapLevel(state_->backend, input, options, state_->ladder, values);
    check(cudaGetLastError(), "winding map kernels");
    return outcome;
}

SurfaceFitOutcome fitSurfaceCuda(const FieldNodes& field, const SurfaceFit& fit, std::vector<double>& xyz, int device)
{
    check(cudaSetDevice(device), "cudaSetDevice");
    CudaBackend backend;
    // The layers' heights, where the lattice has them, on the device as the rest.
    FieldNodes there = field;
    const Lattice& lattice = field.lattice;
    Buffer<double> heights;
    if (lattice.heights) {
        heights = Buffer<double>(size_t(lattice.shape[2]));
        check(cudaMemcpy(heights.data(), lattice.heights, size_t(lattice.shape[2]) * sizeof(double), cudaMemcpyHostToDevice), "upload");
        there.lattice.heights = heights.data();
    }
    const auto outcome = fitSurface(backend, there, fit, xyz);
    check(cudaGetLastError(), "winding surface fit kernels");
    return outcome;
}

}
