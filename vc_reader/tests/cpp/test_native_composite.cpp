// Composite reductions: known stacks reduce as documented (cutoff and NaN layers
// dropped, NaN without remaining layers, alpha and Beer-Lambert front to back),
// medians refuse more than 256 layers, and with CUDA the device reduction equals
// the CPU one (exactly, except for Beer-Lambert's expf in its last bits).
#include "vc_reader/composite.hpp"
#include "../../src/cpp/composite/reducer.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef VC_READER_CUDA
#include <cuda_runtime.h>
#endif

namespace composite = vcr::composite;
using M = composite::Method;

namespace {
void require(bool condition, const std::string& message)
{
    if (!condition)
        throw std::runtime_error(message);
}

float reduceOne(const std::vector<float>& stack, composite::Options options)
{
    float out = 0;
    composite::reduce(stack.data(), stack.size(), 1, options, &out);
    return out;
}

void knownStacks()
{
    composite::Options o;
    o.isoCutoff = 10;
    const std::vector<float> stack{5, 50, NAN, 20, 200, 90};
    const auto with = [&](M m) {
        o.method = m;
        return reduceOne(stack, o);
    };
    require(with(M::Mean) == 90 && with(M::Max) == 200 && with(M::Min) == 20 && with(M::Median) == 90 &&
                with(M::MinAbs) == 90,
            "known stack reductions (the layer below the cutoff and the NaN layer are dropped)");
    o.isoCutoff = 1000;
    require(std::isnan(with(M::Mean)) && std::isnan(with(M::Alpha)), "no remaining layer is NaN");

    // Alpha, front to back: each layer adds (1 - alpha) * opacity * normalized value.
    composite::Options a;
    a.method = M::Alpha;
    a.alphaMin = 0.2f;
    a.alphaMax = 0.8f;
    a.alphaOpacity = 0.5f;
    double acc = 0, alpha = 0;
    const std::vector<float> layers{40, 100, 255, 180};
    for (const float v : layers) {
        const double t = std::min(1.0, (v - 0.2 * 255) / (0.6 * 255));
        if (t <= 0)
            continue;
        const double w = (1 - alpha) * t * 0.5;
        acc += w * t;
        alpha += w;
    }
    require(std::abs(reduceOne(layers, a) - acc * 255) < 1e-3, "alpha compositing");
    a.alphaCutoff = 0.3f;  // stops once the accumulated alpha reaches the cutoff
    require(reduceOne(layers, a) < acc * 255 - 1, "alpha cutoff stops the integration");

    // Beer-Lambert: emission attenuated by the transmittance of the layers in front.
    composite::Options b;
    b.method = M::BeerLambert;
    double light = 0, transmittance = 1;
    for (const float v : layers) {
        const double layer = std::exp(-(1.5 / 255) * v);
        light += v * (1.5 / 255) * transmittance * (1 - layer);
        transmittance *= layer;
    }
    require(std::abs(reduceOne(layers, b) - std::min(255.0, (light + 0.1 * transmittance) * 255)) < 1e-2,
            "Beer-Lambert compositing");

    // Pixels are independent: values[k * n + p].
    const std::vector<float> two{1, 10, 3, 30, 5, 50};  // pixel 0: 1 3 5, pixel 1: 10 30 50
    composite::Options mean;
    float out[2];
    composite::reduce(two.data(), 3, 2, mean, out);
    require(out[0] == 3 && out[1] == 30, "pixel-major layout");

    composite::Options median;
    median.method = M::Median;
    const std::vector<float> many(257, 1.0f);
    bool threw = false;
    try {
        reduceOne(many, median);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "median of more than 256 layers is refused");
}

bool bitwiseEqual(float a, float b)
{
    if (std::isnan(a) && std::isnan(b))
        return true;
    return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
}

void referenceReduce(const float* values, std::size_t layers, std::size_t n, const composite::Options& options,
                     float* out)
{
    for (std::size_t p = 0; p < n; ++p) {
        composite::detail::Reducer r(options);
        for (std::size_t k = 0; k < layers && !r.done; ++k)
            r.add(values[k * n + p]);
        out[p] = r.result();
    }
}

std::vector<float> makeMixedStack(std::size_t layers, std::size_t n, std::uint32_t seed)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-10.0f, 260.0f);
    std::vector<float> values(layers * n);
    for (std::size_t k = 0; k < layers; ++k) {
        for (std::size_t p = 0; p < n; ++p) {
            const std::size_t idx = k * n + p;
            if (p % 29 == 0) {
                values[idx] = NAN;  // all-NaN pixel
            } else if (p % 31 == 0) {
                values[idx] = (k % 2 == 0) ? -0.0f : 0.0f;  // signed-zero tie pixel
            } else if (p % 37 == 0) {
                values[idx] = 0.1f;  // below Beer-Lambert 0.255f threshold
            } else if (idx % 13 == 0) {
                values[idx] = NAN;
            } else if (idx % 19 == 0) {
                values[idx] = 127.5f;
            } else {
                values[idx] = dist(rng);
            }
        }
    }
    return values;
}

void verifyAgainstReference(const std::vector<float>& values, std::size_t layers, std::size_t n,
                            const composite::Options& options, const std::string& label)
{
    std::vector<float> actual(n, -999.0f);
    std::vector<float> expected(n, -999.0f);
    composite::reduce(values.data(), layers, n, options, actual.data());
    referenceReduce(values.data(), layers, n, options, expected.data());
    for (std::size_t p = 0; p < n; ++p) {
        if (!bitwiseEqual(actual[p], expected[p])) {
            throw std::runtime_error(label + " mismatch at pixel " + std::to_string(p) + ": got " +
                                     std::to_string(actual[p]) + " (0x" +
                                     std::to_string(std::bit_cast<std::uint32_t>(actual[p])) + ") expected " +
                                     std::to_string(expected[p]) + " (0x" +
                                     std::to_string(std::bit_cast<std::uint32_t>(expected[p])) + ")");
        }
    }
}

void overlappingOutput()
{
    // Include a serial multi-tile reduction and one large enough to use the pool.
    for (const std::size_t n : {1025, 8193}) {
        constexpr std::size_t layers = 17;
        const auto values = makeMixedStack(layers, n, 1234);
        std::vector<float> expected(n), buffer(values.size() + 1024);
        float* input = buffer.data() + 1024;
        for (const M method : {M::Mean, M::Max, M::Min, M::MinAbs, M::Median, M::Alpha, M::BeerLambert}) {
            composite::Options options;
            options.method = method;
            referenceReduce(values.data(), layers, n, options, expected.data());
            for (float* out : {input, input - 1024, input + 513, input + n}) {
                std::copy(values.begin(), values.end(), input);
                composite::reduce(input, layers, n, options, out);
                require(std::equal(expected.begin(), expected.end(), out, bitwiseEqual),
                        "overlapping composite method " + std::to_string(int(method)) +
                            " offset " + std::to_string(out - input));
            }
        }
    }
}

void bitExactAllMethods()
{
    const M allMethods[] = {M::Mean, M::Max, M::Min, M::MinAbs, M::Median, M::Alpha, M::BeerLambert};

    // Edge sizes across single-threaded and tile boundaries (including n=0, 1, 511, 512, 513 and layers=0, 1, 65, 256).
    const std::pair<std::size_t, std::size_t> shapes[] = {
        {0, 0},     {0, 1},     {0, 513},  {1, 0},     {1, 1},      {1, 511},    {1, 512},
        {1, 513},   {17, 31},   {17, 32},  {17, 33},   {65, 1},     {65, 511},   {65, 512},
        {65, 513},  {256, 1},   {256, 33}, {256, 513},
    };
    for (const auto [layers, n] : shapes) {
        const auto values = makeMixedStack(layers, n, static_cast<std::uint32_t>(layers * 1009 + n));
        for (const M method : allMethods) {
            composite::Options o;
            o.method = method;
            o.isoCutoff = 10.0f;
            o.alphaMin = 0.1f;
            o.alphaMax = 0.9f;
            o.alphaOpacity = 0.4f;
            o.alphaCutoff = 0.85f;
            verifyAgainstReference(values, layers, n, o,
                                   "shape(" + std::to_string(layers) + "x" + std::to_string(n) + ") method " +
                                       std::to_string(int(method)));
        }
    }

    // Special option edge cases: signed zeros, range==0, normalized<=0, early cutoffs, NaN isoCutoff.
    const auto specialValues = makeMixedStack(33, 515, 77);
    {
        composite::Options o;
        o.isoCutoff = -1.0f;  // admits -0.0f and +0.0f and 0.1f
        for (const M method : allMethods) {
            o.method = method;
            verifyAgainstReference(specialValues, 33, 515, o, "negCutoff method " + std::to_string(int(method)));
        }
    }
    {
        composite::Options o;
        o.method = M::Alpha;
        o.isoCutoff = 0.0f;
        o.alphaMin = 0.5f;
        o.alphaMax = 0.5f;  // range == 0.0f
        verifyAgainstReference(specialValues, 33, 515, o, "alpha range==0");

        o.alphaMin = 0.95f;
        o.alphaMax = 1.0f;  // most values have normalized <= 0.0f
        o.alphaCutoff = 0.0f;  // immediate cutoff
        verifyAgainstReference(specialValues, 33, 515, o, "alpha cutoff==0");
    }
    {
        composite::Options o;
        o.method = M::BeerLambert;
        o.isoCutoff = 0.0f;
        o.extinction = 40.0f;  // triggers transmittance < 0.001f early exit
        verifyAgainstReference(specialValues, 33, 515, o, "beerLambert early exit");
    }
    {
        composite::Options o;
        o.isoCutoff = NAN;
        for (const M method : allMethods) {
            o.method = method;
            verifyAgainstReference(specialValues, 33, 515, o, "nanCutoff method " + std::to_string(int(method)));
        }
    }

    // Large shapes exercising the multithreaded path (layers * n >= 65536) with non-tile-multiple n.
    const std::pair<std::size_t, std::size_t> largeShapes[] = {
        {17, 10003},
        {65, 2051},
    };
    for (const auto [layers, n] : largeShapes) {
        const auto values = makeMixedStack(layers, n, static_cast<std::uint32_t>(layers * 31 + n));
        for (const M method : allMethods) {
            composite::Options o;
            o.method = method;
            o.isoCutoff = 5.0f;
            o.alphaMin = 0.1f;
            o.alphaMax = 0.9f;
            o.alphaOpacity = 0.35f;
            o.alphaCutoff = 0.9f;
            verifyAgainstReference(values, layers, n, o,
                                   "mt(" + std::to_string(layers) + "x" + std::to_string(n) + ") method " +
                                       std::to_string(int(method)));
        }
    }
}

#ifdef VC_READER_CUDA
void cudaMatches()
{
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cout << "no CUDA device: CUDA comparison skipped\n";
        return;
    }
    const std::size_t layers = 33, n = 5000;
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> d(0.0f, 255.0f);
    std::vector<float> values(layers * n);
    for (std::size_t i = 0; i < values.size(); ++i)
        values[i] = i % 17 == 0 ? NAN : d(rng);
    float* deviceValues = nullptr;
    float* deviceOut = nullptr;
    require(cudaMalloc(&deviceValues, values.size() * sizeof(float)) == cudaSuccess &&
                cudaMalloc(&deviceOut, n * sizeof(float)) == cudaSuccess,
            "CUDA allocation");
    cudaMemcpy(deviceValues, values.data(), values.size() * sizeof(float), cudaMemcpyHostToDevice);
    for (const auto method : {M::Mean, M::Max, M::Min, M::Median, M::MinAbs, M::Alpha, M::BeerLambert}) {
        composite::Options o;
        o.method = method;
        o.isoCutoff = 30;
        o.alphaMin = 0.1f;
        o.alphaMax = 0.9f;
        o.alphaOpacity = 0.4f;
        std::vector<float> cpu(n), gpu(n);
        composite::reduce(values.data(), layers, n, o, cpu.data());
        composite::cuda::reduce(deviceValues, layers, n, o, deviceOut);
        cudaMemcpy(gpu.data(), deviceOut, n * sizeof(float), cudaMemcpyDeviceToHost);
        // Beer-Lambert's expf may differ in its last bits between the host and CUDA.
        const float tolerance = method == M::BeerLambert ? 1e-5f : 0.0f;
        for (std::size_t p = 0; p < n; ++p)
            require(std::abs(cpu[p] - gpu[p]) <= tolerance * std::abs(cpu[p]) ||
                        (std::isnan(cpu[p]) && std::isnan(gpu[p])),
                    "CUDA composite " + std::to_string(int(method)) + " pixel " + std::to_string(p));
    }
    cudaFree(deviceValues);
    cudaFree(deviceOut);
    std::cout << "CUDA matches CPU\n";
}
#endif
}  // namespace

int main()
{
    try {
        knownStacks();
        overlappingOutput();
        bitExactAllMethods();
#ifdef VC_READER_CUDA
        cudaMatches();
#endif
        std::cout << "composite reductions passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
