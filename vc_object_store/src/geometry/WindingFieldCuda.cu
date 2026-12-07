#include "geometry/WindingFieldCuda.hpp"
#include "geometry/WindingFieldStencil.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace vc::geometry::winding_field {
namespace {

void check(cudaError_t status, const char* what)
{
    if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

template<class T> struct Buffer {
    T* data = nullptr;
    size_t count = 0;
    explicit Buffer(size_t n) : count(n) { check(cudaMalloc(&data, std::max<size_t>(1, n) * sizeof(T)), "cudaMalloc"); }
    Buffer(const T* host, size_t n) : Buffer(n) { check(cudaMemcpy(data, host, n * sizeof(T), cudaMemcpyHostToDevice), "upload"); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(data); }
    void download(T* host) const { check(cudaMemcpy(host, data, count * sizeof(T), cudaMemcpyDeviceToHost), "download"); }
};

struct Offsets { int64_t value[rowCorners]; };
constexpr int threads = 256;
// Elements summed by one thread of a dot product; the partial sums are added on the host in order.
constexpr int64_t dotGrain = 256;

__global__ void applySmooth(const double* x, const uint8_t* active, double* out, int64_t nodes,
                            int64_t sx, int64_t sy, int64_t sz, double smooth)
{
    const int64_t n = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= nodes) return;
    out[n] = active[n] ? smooth * hessianApply(x, active, n, sx, sy, sz) : 0.;
}
// value[row] = weight * (row . x)
__global__ void rowsForward(const double* x, const int64_t* base, const double* coefficient, const double* weight,
                            Offsets offsets, double* value, int64_t rows)
{
    const int64_t r = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    double v = 0;
    for (int c = 0; c < rowCorners; ++c) v += coefficient[r*rowCorners + c] * x[base[r] + offsets.value[c]];
    value[r] = weight[r] * v;
}
// out[node] += sum over the rows touching it of coefficient * value[row], one thread per touched node.
__global__ void rowsBack(const int64_t* node, const int64_t* start, const int32_t* entryRow, const double* entryCoefficient,
                         const double* value, double* out, int64_t touched)
{
    const int64_t t = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= touched) return;
    double v = 0;
    for (int64_t e = start[t]; e < start[t+1]; ++e) v += entryCoefficient[e] * value[entryRow[e]];
    out[node[t]] += v;
}
__global__ void dotBlocks(const double* a, const double* b, double* partial, int64_t nodes)
{
    const int64_t t = int64_t(blockIdx.x) * blockDim.x + threadIdx.x, first = t * dotGrain;
    if (first >= nodes) return;
    double v = 0;
    for (int64_t n = first; n < first + dotGrain && n < nodes; ++n) v += a[n] * b[n];
    partial[t] = v;
}
// out = a + scale * b
__global__ void combine(const double* a, double scale, const double* b, double* out, int64_t nodes)
{
    const int64_t n = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n < nodes) out[n] = a[n] + scale * b[n];
}
// out = a * b
__global__ void multiply(const double* a, const double* b, double* out, int64_t nodes)
{
    const int64_t n = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n < nodes) out[n] = a[n] * b[n];
}

unsigned blocks(int64_t count) { return unsigned((count + threads - 1) / threads); }

}

SolveResult solveCuda(const System& system, double* x, int iterations, double tolerance, int device)
{
    check(cudaSetDevice(device), "cudaSetDevice");
    const int64_t nodes = system.nodes, rows = system.rows;
    // The transposed rows, grouped by node so that every node is written by one thread.
    std::vector<int64_t> order(size_t(rows) * rowCorners);
    std::iota(order.begin(), order.end(), int64_t(0));
    const auto nodeOf = [&](int64_t e) { return system.rowBase[e / rowCorners] + system.cornerOffset[e % rowCorners]; };
    std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { const auto na = nodeOf(a), nb = nodeOf(b); return na != nb ? na < nb : a < b; });
    std::vector<int64_t> touchedNode, touchedStart;
    std::vector<int32_t> entryRow(order.size());
    std::vector<double> entryCoefficient(order.size());
    for (size_t k = 0; k < order.size(); ++k) {
        const int64_t e = order[k], node = nodeOf(e);
        if (touchedNode.empty() || touchedNode.back() != node) { touchedNode.push_back(node); touchedStart.push_back(int64_t(k)); }
        entryRow[k] = int32_t(e / rowCorners); entryCoefficient[k] = system.rowCoefficient[e];
    }
    touchedStart.push_back(int64_t(order.size()));
    const int64_t touched = int64_t(touchedNode.size());
    std::vector<double> inverse(size_t(nodes), 0.);
    for (int64_t n = 0; n < nodes; ++n) if (system.active[n]) inverse[n] = 1. / system.diagonal[n];

    Buffer<uint8_t> active(system.active, nodes);
    Buffer<double> solution(x, nodes), b(system.rightHandSide, nodes), inverseDiagonal(inverse.data(), nodes);
    Buffer<double> r(nodes), z(nodes), p(nodes), ap(nodes);
    Buffer<int64_t> rowBase(system.rowBase, rows), deviceTouchedNode(touchedNode.data(), touched),
        deviceTouchedStart(touchedStart.data(), touched + 1);
    Buffer<double> rowCoefficient(system.rowCoefficient, rows * rowCorners), rowWeight(system.rowWeight, rows),
        rowValue(rows), deviceEntryCoefficient(entryCoefficient.data(), entryCoefficient.size());
    Buffer<int32_t> deviceEntryRow(entryRow.data(), entryRow.size());
    const int64_t partials = (nodes + dotGrain - 1) / dotGrain;
    Buffer<double> partial(partials);
    std::vector<double> hostPartial(static_cast<size_t>(partials), 0.);
    Offsets offsets;
    std::copy(system.cornerOffset, system.cornerOffset + rowCorners, offsets.value);

    const auto apply = [&](const double* in, double* out) {
        applySmooth<<<blocks(nodes), threads>>>(in, active.data, out, nodes, system.stride[0], system.stride[1], system.stride[2], system.smooth);
        if (rows) {
            rowsForward<<<blocks(rows), threads>>>(in, rowBase.data, rowCoefficient.data, rowWeight.data, offsets, rowValue.data, rows);
            rowsBack<<<blocks(touched), threads>>>(deviceTouchedNode.data, deviceTouchedStart.data, deviceEntryRow.data,
                                                  deviceEntryCoefficient.data, rowValue.data, out, touched);
        }
    };
    const auto dot = [&](const double* a, const double* c) {
        dotBlocks<<<blocks(partials), threads>>>(a, c, partial.data, nodes);
        partial.download(hostPartial.data());
        double total = 0;
        for (const double v : hostPartial) total += v;
        return total;
    };
    multiply<<<blocks(nodes), threads>>>(b.data, inverseDiagonal.data, z.data, nodes);
    const double scale = dot(b.data, z.data);
    if (!(scale > 0)) throw std::runtime_error("the winding field has no nonzero sample");
    apply(solution.data, ap.data);
    combine<<<blocks(nodes), threads>>>(b.data, -1., ap.data, r.data, nodes);
    multiply<<<blocks(nodes), threads>>>(r.data, inverseDiagonal.data, z.data, nodes);
    check(cudaMemcpy(p.data, z.data, nodes * sizeof(double), cudaMemcpyDeviceToDevice), "copy");
    double rz = dot(r.data, z.data);
    SolveResult result;
    for (; result.iterations < iterations && rz > tolerance * tolerance * scale; ++result.iterations) {
        apply(p.data, ap.data);
        const double pap = dot(p.data, ap.data);
        if (!(pap > 0)) throw std::runtime_error("the winding field system is not positive definite");
        const double alpha = rz / pap;
        combine<<<blocks(nodes), threads>>>(solution.data, alpha, p.data, solution.data, nodes);
        combine<<<blocks(nodes), threads>>>(r.data, -alpha, ap.data, r.data, nodes);
        multiply<<<blocks(nodes), threads>>>(r.data, inverseDiagonal.data, z.data, nodes);
        const double next = dot(r.data, z.data);
        combine<<<blocks(nodes), threads>>>(z.data, next / rz, p.data, p.data, nodes);
        rz = next;
    }
    check(cudaGetLastError(), "winding field kernels");
    solution.download(x);
    result.residual = std::sqrt(rz / scale);
    return result;
}

}
