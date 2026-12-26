#include "geometry/FiberCacheFile.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <string>
#include <utility>

namespace vc::geometry {
namespace {

void check(cudaError_t status, const char* what)
{
    if (status == cudaSuccess) return;
    cudaGetLastError();
    throw std::runtime_error(std::string("fiber cache: ") + what + ": " + cudaGetErrorString(status));
}

double since(std::chrono::steady_clock::time_point start)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

// Staging: the payload goes through a few pinned buffers; while one is copied to the device the next is read.
constexpr std::size_t kStages = 3, kStageBytes = std::size_t(64) << 20;

struct Staging {
    std::array<void*, kStages> host{};
    std::array<cudaEvent_t, kStages> done{};
    cudaStream_t stream = nullptr;
    ~Staging()
    {
        for (auto* h : host) if (h) cudaFreeHost(h);
        for (auto e : done) if (e) cudaEventDestroy(e);
        if (stream) cudaStreamDestroy(stream);
    }
};

}  // namespace

FiberCacheDevice::FiberCacheDevice(const std::filesystem::path& path, int device, std::size_t workers) : device_(device)
{
    const auto started = std::chrono::steady_clock::now();
    const fiber_cache::File file(path);
    auto info = fiber_cache::readInfo(file);
    if (!info) throw std::runtime_error("fiber cache: not a fiber cache of version " + std::to_string(kFiberCacheVersion) + ": " + path.string());
    info_ = std::move(*info);
    timings_.header = since(started);

    auto at = std::chrono::steady_clock::now();
    check(cudaSetDevice(device), "cudaSetDevice");
    const std::size_t bytes = info_.offsets[kFiberCacheArrayCount];
    check(cudaMalloc(&memory_, std::max<std::size_t>(bytes, 1)), "cudaMalloc");
    Staging staging;
    check(cudaStreamCreateWithFlags(&staging.stream, cudaStreamNonBlocking), "cudaStreamCreate");
    const std::size_t stages = std::min(kStages, std::max<std::size_t>(1, (bytes + kStageBytes - 1) / kStageBytes));
    for (std::size_t s = 0; s < stages; ++s) {
        check(cudaHostAlloc(&staging.host[s], kStageBytes, cudaHostAllocDefault), "cudaHostAlloc");
        check(cudaEventCreateWithFlags(&staging.done[s], cudaEventDisableTiming), "cudaEventCreate");
    }
    timings_.allocate = since(at);

    at = std::chrono::steady_clock::now();
    auto* target = static_cast<char*>(memory_);
    for (std::size_t offset = 0, chunk = 0; offset < bytes; offset += kStageBytes, ++chunk) {
        const std::size_t s = chunk % stages, n = std::min(kStageBytes, bytes - offset);
        check(cudaEventSynchronize(staging.done[s]), "cudaEventSynchronize");
        file.readParallel(staging.host[s], n, info_.payloadOffset + offset, workers);
        check(cudaMemcpyAsync(target + offset, staging.host[s], n, cudaMemcpyHostToDevice, staging.stream), "cudaMemcpyAsync");
        check(cudaEventRecord(staging.done[s], staging.stream), "cudaEventRecord");
    }
    check(cudaStreamSynchronize(staging.stream), "cudaStreamSynchronize");
    timings_.transfer = since(at);
    view_ = fiber_cache::view(info_, static_cast<const std::byte*>(memory_));
    timings_.total = since(started);
}

FiberCacheDevice::FiberCacheDevice(FiberCacheDevice&& other) noexcept
    : info_(std::move(other.info_)), view_(other.view_), memory_(std::exchange(other.memory_, nullptr)),
      device_(other.device_), timings_(other.timings_)
{
}

FiberCacheDevice& FiberCacheDevice::operator=(FiberCacheDevice&& other) noexcept
{
    std::swap(info_, other.info_); std::swap(view_, other.view_); std::swap(memory_, other.memory_);
    std::swap(device_, other.device_); std::swap(timings_, other.timings_);
    return *this;
}

FiberCacheDevice::~FiberCacheDevice()
{
    if (!memory_) return;
    int current = 0;
    cudaGetDevice(&current);
    cudaSetDevice(device_);
    cudaFree(memory_);
    cudaSetDevice(current);
}

namespace {

// 0..2 hPosition, 3..5 vPosition, 6..8 hNormal, 9..11 vNormal, 12 hWinding, 13 vWinding, 14 vLift, 15 hPoints, 16 vPoints
constexpr int kSums = 17;

__global__ void checksumKernel(FiberCacheView v, unsigned long long* sums)
{
    __shared__ long long local[kSums];
    for (int k = threadIdx.x; k < kSums; k += blockDim.x) local[k] = 0;
    __syncthreads();
    long long own[kSums] = {};
    for (int64_t b = blockIdx.x; b < v.blockCount; b += gridDim.x) {
        const auto& block = v.blocks[b];
        constexpr long long size = (long long)kFiberCacheBlockSize * kFiberCachePositionScale;
        const long long origin[3] = {block.ix * size, block.iy * size, block.iz * size};
        for (int64_t i = block.hFirst + threadIdx.x; i < block.hFirst + block.hCount; i += blockDim.x) {
            for (int a = 0; a < 3; ++a) { own[a] += origin[a] + v.hXyz[3 * i + a]; own[6 + a] += v.hNormal[3 * i + a]; }
            own[12] += v.hWinding[i];
            ++own[15];
        }
        for (int64_t i = block.vFirst + threadIdx.x; i < block.vFirst + block.vCount; i += blockDim.x) {
            for (int a = 0; a < 3; ++a) { own[3 + a] += origin[a] + v.vXyz[3 * i + a]; own[9 + a] += v.vNormal[3 * i + a]; }
            own[13] += v.vWinding[i];
            own[14] += v.vLift[i];
            ++own[16];
        }
    }
    for (int k = 0; k < kSums; ++k) atomicAdd(reinterpret_cast<unsigned long long*>(&local[k]), (unsigned long long)own[k]);
    __syncthreads();
    for (int k = threadIdx.x; k < kSums; k += blockDim.x) atomicAdd(&sums[k], (unsigned long long)local[k]);
}

}  // namespace

FiberCacheChecksum fiberCacheChecksum(const FiberCacheDevice& cache)
{
    check(cudaSetDevice(cache.device()), "cudaSetDevice");
    unsigned long long* sums = nullptr;
    check(cudaMalloc(&sums, kSums * sizeof *sums), "cudaMalloc");
    unsigned long long host[kSums] = {};
    try {
        check(cudaMemset(sums, 0, kSums * sizeof *sums), "cudaMemset");
        const auto& v = cache.view();
        const unsigned grid = unsigned(std::clamp<int64_t>(v.blockCount, 1, 4096));
        checksumKernel<<<grid, 256>>>(v, sums);
        check(cudaGetLastError(), "checksum kernel");
        check(cudaMemcpy(host, sums, sizeof host, cudaMemcpyDeviceToHost), "cudaMemcpy");
    } catch (...) {
        cudaFree(sums);
        throw;
    }
    cudaFree(sums);
    const auto value = [&](int k) { return static_cast<int64_t>(host[k]); };
    FiberCacheChecksum out;
    for (int a = 0; a < 3; ++a) {
        out.hPosition[a] = value(a); out.vPosition[a] = value(3 + a);
        out.hNormal[a] = value(6 + a); out.vNormal[a] = value(9 + a);
    }
    out.hWinding = value(12); out.vWinding = value(13); out.vLift = value(14);
    out.hPoints = value(15); out.vPoints = value(16);
    return out;
}

}  // namespace vc::geometry
