#include "FiberCrossingPoolsCuda.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace vc::geometry {
namespace {

using Field = FiberCrossingPoolsCuda::Field;
using Row = FiberCrossingPoolsCuda::Row;
constexpr int kRun = FiberCrossingPoolsCuda::kRun;
constexpr int kThreads = 512;  // threads of a pooling block: at least the channels, a multiple of 32

void check(cudaError_t status)
{
    if (status != cudaSuccess) throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(status));
}

// A device or page-locked host buffer that only grows.
template<class T, bool Device>
struct Buffer {
    T* data = nullptr;
    std::size_t capacity = 0;
    void reserve(std::size_t count)
    {
        if (count <= capacity) return;
        release();
        check(Device ? cudaMalloc(reinterpret_cast<void**>(&data), count * sizeof(T))
                     : cudaHostAlloc(reinterpret_cast<void**>(&data), count * sizeof(T), cudaHostAllocDefault));
        capacity = count;
    }
    void release()
    {
        if (data) Device ? cudaFree(data) : cudaFreeHost(data);
        data = nullptr;
        capacity = 0;
    }
};

// One thread per token of a field: its centre's squared distance to the nearest segment, exact where it is
// at most the limit. Segments are much shorter than a token: runs of them are skipped by their bounding spheres.
__global__ void distanceKernel(const Field* fields, int64_t fieldCount, const float* segment, const float* bound,
                               float patch, float* distance, int64_t count)
{
    const int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= count) return;
    int64_t lo = 0, hi = fieldCount;
    while (hi - lo > 1) {  // the field holding distance k
        const int64_t mid = (lo + hi) / 2;
        if (fields[mid].offset <= k) lo = mid; else hi = mid;
    }
    const Field& field = fields[lo];
    const int64_t j = k - field.offset;
    const float half = (patch - 1.f) * .5f;
    const float p[3] = {float(field.lo[0] + j / (int64_t(field.n[1]) * field.n[2])) * patch + half,
                        float(field.lo[1] + (j / field.n[2]) % field.n[1]) * patch + half,
                        float(field.lo[2] + j % field.n[2]) * patch + half};
    float best = INFINITY, reach = field.limit;
    for (int64_t first = field.begin, run = field.bound; first < field.end; first += kRun, ++run) {
        const float* sphere = bound + 4 * run;
        const float cz = p[0] - sphere[0], cy = p[1] - sphere[1], cx = p[2] - sphere[2];
        const float far = sphere[3] + reach * 1.0001f + 1e-3f;  // a margin for rounding
        if (cz * cz + cy * cy + cx * cx > far * far) continue;
        const int64_t last = first + kRun < field.end ? first + kRun : field.end;
        for (int64_t s = first; s < last; ++s) {
            const float* a = segment + 6 * s;
            float ab[3], ap[3], abab = 0, apab = 0;
            for (int c = 0; c < 3; ++c) {
                ab[c] = a[3 + c] - a[c];
                ap[c] = p[c] - a[c];
                abab += ab[c] * ab[c];
                apab += ap[c] * ab[c];
            }
            const float t = abab > 1e-12f ? fminf(fmaxf(apab / abab, 0.f), 1.f) : 0.f;
            float d = 0;
            for (int c = 0; c < 3; ++c) {
                const float e = ap[c] - t * ab[c];
                d += e * e;
            }
            best = fminf(best, d);
        }
        if (best < reach * reach) reach = sqrtf(best);
    }
    distance[k] = best;
}

// The Gaussian weight of token `j` of a mask's box: none beyond `reach` sigmas.
__device__ float maskWeight(const Row& row, const float* distance, float reach, int64_t j)
{
    const int64_t z = row.lo[0] - row.fieldLo[0] + j / (int64_t(row.n[1]) * row.n[2]);
    const int64_t y = row.lo[1] - row.fieldLo[1] + (j / row.n[2]) % row.n[1];
    const int64_t x = row.lo[2] - row.fieldLo[2] + j % row.n[2];
    const float d = distance[row.offset + (z * row.fieldN[1] + y) * row.fieldN[2] + x];
    const float limit = reach * row.sigma;
    return d <= limit * limit ? expf(-d / (2.f * row.sigma * row.sigma)) : 0.f;
}

// One block per mask, one thread per channel: the token vectors of the mask's box weighted by the Gaussian of
// their distance, the weights summing to 1. The weighted tokens of a chunk of the box are gathered to the
// front of shared memory, then every thread reads its channel of those tokens, so a token vector is read
// once, coalesced.
__global__ void poolKernel(const Row* rows, const int32_t* first, int masks, int64_t extentY, int64_t extentX,
                           const int8_t* tokens, const float* scale, const float* distance, float reach,
                           int channels, float* out)
{
    __shared__ float part[kThreads];
    __shared__ float share[kThreads];
    __shared__ int64_t cell[kThreads];
    __shared__ int before[kThreads / 32 + 1];
    const int64_t r = blockIdx.x;
    const int t = threadIdx.x, threads = blockDim.x;
    const Row& row = rows[r];
    const int64_t count = int64_t(row.n[0]) * row.n[1] * row.n[2];
    float total = 0;
    for (int64_t k = t; k < count; k += threads) total += maskWeight(row, distance, reach, k);
    part[t] = total;
    __syncthreads();
    if (t == 0) {
        total = 0;
        for (int k = 0; k < threads; ++k) total += part[k];
        part[0] = total;
    }
    __syncthreads();
    total = part[0];
    const int32_t* start = first + 3 * (r / masks);
    float sum = 0;
    for (int64_t base = 0; base < count; base += threads) {
        // Thread t holds token base + t: its weight, and its place among the chunk's weighted tokens.
        const int64_t j = base + t;
        const float w = j < count ? maskWeight(row, distance, reach, j) : 0.f;
        const unsigned weighted = __ballot_sync(0xffffffffu, w > 0.f);
        if (t % 32 == 0) before[t / 32 + 1] = __popc(weighted);
        __syncthreads();
        if (t == 0) {
            before[0] = 0;
            for (int k = 0; k < threads / 32; ++k) before[k + 1] += before[k];
        }
        __syncthreads();
        if (w > 0.f) {
            const int64_t z = start[0] + row.lo[0] + j / (int64_t(row.n[1]) * row.n[2]);
            const int64_t y = start[1] + row.lo[1] + (j / row.n[2]) % row.n[1];
            const int64_t x = start[2] + row.lo[2] + j % row.n[2];
            const int64_t c = (z * extentY + y) * extentX + x;
            const int at = before[t / 32] + __popc(weighted & ((1u << (t % 32)) - 1u));
            cell[at] = c;
            share[at] = w / total * scale[c];
        }
        const int size = before[threads / 32];
        __syncthreads();
        if (t < channels)
            for (int e = 0; e < size; ++e) sum += share[e] * float(tokens[cell[e] * channels + t]);
        __syncthreads();
    }
    // A mask without a weighted token states NaN: the caller refuses it.
    if (t < channels) out[r * channels + t] = total > 0.f ? sum : NAN;
}

}  // namespace

struct FiberCrossingPoolsCuda::Impl {
    int device = 0;
    Buffer<int8_t, false> hostTokens[2];
    Buffer<float, false> hostScale[2];
    Buffer<int8_t, true> tokens;
    Buffer<float, true> scale, segment, bound, distance, out;
    Buffer<Row, true> rows;
    Buffer<Field, true> fields;
    Buffer<int32_t, true> first;
    std::array<int64_t, 3> extent{};
    std::size_t channels = 0;
};

FiberCrossingPoolsCuda::FiberCrossingPoolsCuda(int device) : impl_(std::make_unique<Impl>())
{
    impl_->device = device;
    check(cudaSetDevice(device));
}

FiberCrossingPoolsCuda::~FiberCrossingPoolsCuda()
{
    auto& im = *impl_;
    if (cudaSetDevice(im.device) != cudaSuccess) return;
    for (int slot = 0; slot < 2; ++slot) {im.hostTokens[slot].release(); im.hostScale[slot].release();}
    im.tokens.release(); im.scale.release(); im.segment.release(); im.bound.release(); im.distance.release();
    im.out.release(); im.rows.release(); im.fields.release(); im.first.release();
}

std::span<int8_t> FiberCrossingPoolsCuda::tokens(int slot, std::size_t cells, std::size_t channels)
{
    check(cudaSetDevice(impl_->device));
    impl_->hostTokens[slot].reserve(cells * channels);
    return {impl_->hostTokens[slot].data, cells * channels};
}

std::span<float> FiberCrossingPoolsCuda::scale(int slot, std::size_t cells)
{
    check(cudaSetDevice(impl_->device));
    impl_->hostScale[slot].reserve(cells);
    return {impl_->hostScale[slot].data, cells};
}

void FiberCrossingPoolsCuda::upload(int slot, const std::array<int64_t, 3>& extent, std::size_t channels)
{
    auto& im = *impl_;
    if (channels > std::size_t(kThreads)) throw std::invalid_argument("more channels than a pooling block has threads");
    const auto cells = std::size_t(extent[0] * extent[1] * extent[2]);
    check(cudaSetDevice(im.device));
    im.tokens.reserve(cells * channels);
    im.scale.reserve(cells);
    check(cudaMemcpy(im.tokens.data, im.hostTokens[slot].data, cells * channels, cudaMemcpyHostToDevice));
    check(cudaMemcpy(im.scale.data, im.hostScale[slot].data, cells * sizeof(float), cudaMemcpyHostToDevice));
    im.extent = extent;
    im.channels = channels;
}

FiberCrossingPoolsCuda::Batch FiberCrossingPoolsCuda::prepare(FiberCrossingGeometry geometry,
                                                              std::span<const float> sigma, int64_t patch, float reach)
{
    Batch batch;
    batch.geometry = std::move(geometry);
    const auto& g = batch.geometry;
    const std::size_t n = g.crossing.size(), masks = sigma.size();
    batch.masks = masks;
    if (!n) return batch;
    // Masks with the same segments share the field of the widest of them (its box holds theirs).
    std::vector<std::size_t> source(masks);
    for (std::size_t m = 0; m < masks; ++m) {
        source[m] = m;
        for (std::size_t k = 0; k < masks; ++k)
            if (g.range[2 * k] == g.range[2 * m] && g.range[2 * k + 1] == g.range[2 * m + 1]
                && (sigma[k] > sigma[source[m]] || (sigma[k] == sigma[source[m]] && k < source[m])))
                source[m] = k;
    }
    batch.rows.resize(n * masks);
    std::vector<std::size_t> fieldOf(masks);
    for (std::size_t c = 0; c < n; ++c) {
        for (std::size_t m = 0; m < masks; ++m) {
            if (source[m] != m) continue;
            const std::size_t r = c * masks + m;
            Field field;
            field.offset = batch.distances;
            for (int k = 0; k < 3; ++k) {
                field.lo[k] = g.box[6 * r + k];
                field.n[k] = g.box[6 * r + 3 + k];
            }
            field.begin = g.range[2 * r];
            field.end = g.range[2 * r + 1];
            field.bound = int64_t(batch.bound.size() / 4);
            field.limit = reach * sigma[m] * float(patch);
            for (int64_t first = field.begin; first < field.end; first += kRun) {
                float lo[3], hi[3];
                for (int k = 0; k < 3; ++k) lo[k] = hi[k] = g.segment[6 * first + k];
                for (int64_t s = first; s < std::min(field.end, first + kRun); ++s)
                    for (int k = 0; k < 6; ++k) {
                        lo[k % 3] = std::min(lo[k % 3], g.segment[6 * s + k]);
                        hi[k % 3] = std::max(hi[k % 3], g.segment[6 * s + k]);
                    }
                float radius2 = 0;
                for (int k = 0; k < 3; ++k) {
                    batch.bound.push_back((lo[k] + hi[k]) / 2);
                    radius2 += (hi[k] - lo[k]) * (hi[k] - lo[k]) / 4;
                }
                batch.bound.push_back(std::sqrt(radius2));
            }
            batch.distances += int64_t(field.n[0]) * field.n[1] * field.n[2];
            fieldOf[m] = batch.fields.size();
            batch.fields.push_back(field);
        }
        for (std::size_t m = 0; m < masks; ++m) {
            const std::size_t r = c * masks + m;
            const auto& field = batch.fields[fieldOf[source[m]]];
            auto& row = batch.rows[r];
            row.offset = field.offset;
            for (int k = 0; k < 3; ++k) {
                row.lo[k] = g.box[6 * r + k];
                row.n[k] = g.box[6 * r + 3 + k];
                row.fieldLo[k] = field.lo[k];
                row.fieldN[k] = field.n[k];
            }
            row.sigma = sigma[m] * float(patch);
        }
    }
    return batch;
}

void FiberCrossingPoolsCuda::pool(const Batch& batch, int64_t patch, float reach, std::span<float> out)
{
    auto& im = *impl_;
    const auto& g = batch.geometry;
    const std::size_t n = g.crossing.size(), masks = batch.masks, rows = batch.rows.size(), fields = batch.fields.size();
    if (out.size() < rows * im.channels) throw std::invalid_argument("the pool buffer is too small");
    if (!rows) return;
    check(cudaSetDevice(im.device));
    im.rows.reserve(rows);
    im.fields.reserve(fields);
    im.first.reserve(n * 3);
    im.segment.reserve(g.segment.size());
    im.bound.reserve(batch.bound.size());
    im.distance.reserve(std::size_t(batch.distances));
    im.out.reserve(rows * im.channels);
    check(cudaMemcpy(im.rows.data, batch.rows.data(), rows * sizeof(Row), cudaMemcpyHostToDevice));
    check(cudaMemcpy(im.fields.data, batch.fields.data(), fields * sizeof(Field), cudaMemcpyHostToDevice));
    check(cudaMemcpy(im.first.data, g.first.data(), n * 3 * sizeof(int32_t), cudaMemcpyHostToDevice));
    check(cudaMemcpy(im.segment.data, g.segment.data(), g.segment.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(im.bound.data, batch.bound.data(), batch.bound.size() * sizeof(float), cudaMemcpyHostToDevice));
    distanceKernel<<<unsigned((batch.distances + 255) / 256), 256>>>(
        im.fields.data, int64_t(fields), im.segment.data, im.bound.data, float(patch), im.distance.data, batch.distances);
    poolKernel<<<unsigned(rows), kThreads>>>(im.rows.data, im.first.data, int(masks), im.extent[1], im.extent[2],
                                             im.tokens.data, im.scale.data, im.distance.data, reach,
                                             int(im.channels), im.out.data);
    check(cudaGetLastError());
    check(cudaMemcpy(out.data(), im.out.data, rows * im.channels * sizeof(float), cudaMemcpyDeviceToHost));
    for (std::size_t r = 0; r < rows; ++r)
        if (std::isnan(out[r * im.channels]))
            throw std::runtime_error("crossing " + std::to_string(g.crossing[r / masks]) + ": a mask has no token in its window");
}

}  // namespace vc::geometry
