// CPU reductions of sampled layer stacks.
#include "reducer.hpp"

#include "../thread_pool.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <vector>

namespace vcr::composite {

namespace {

constexpr std::size_t kTile = 512;
constexpr std::size_t kMedianTile = 32;
constexpr std::size_t kParallelMinWork = 65536;
constexpr std::size_t kPixelsPerTask = 4096;

void reduceMeanTile(const float* values, std::size_t layers, std::size_t n, std::size_t base, std::size_t len,
                    const Options& options, float* out)
{
    const float isoCutoff = options.isoCutoff;
    float acc[kTile] = {};
    int count[kTile] = {};
    for (std::size_t k = 0; k < layers; ++k) {
        const float* row = values + k * n + base;
        for (std::size_t i = 0; i < len; ++i) {
            const float v = row[i];
            const bool keep = v >= isoCutoff;
            acc[i] += keep ? v : 0.0f;
            count[i] += keep ? 1 : 0;
        }
    }
    for (std::size_t i = 0; i < len; ++i)
        out[base + i] = count[i] == 0 ? NAN : acc[i] / float(count[i]);
}

void reduceMaxTile(const float* values, std::size_t layers, std::size_t n, std::size_t base, std::size_t len,
                   const Options& options, float* out)
{
    const float isoCutoff = options.isoCutoff;
    float best[kTile] = {};
    std::uint32_t seen[kTile] = {};
    for (std::size_t k = 0; k < layers; ++k) {
        const float* row = values + k * n + base;
        for (std::size_t i = 0; i < len; ++i) {
            const float v = row[i];
            const bool keep = v >= isoCutoff;
            const bool take = keep && (!seen[i] || v > best[i]);
            best[i] = take ? v : best[i];
            seen[i] = keep ? 1u : seen[i];
        }
    }
    for (std::size_t i = 0; i < len; ++i)
        out[base + i] = seen[i] ? best[i] : NAN;
}

void reduceMinTile(const float* values, std::size_t layers, std::size_t n, std::size_t base, std::size_t len,
                   const Options& options, float* out)
{
    const float isoCutoff = options.isoCutoff;
    float best[kTile] = {};
    std::uint32_t seen[kTile] = {};
    for (std::size_t k = 0; k < layers; ++k) {
        const float* row = values + k * n + base;
        for (std::size_t i = 0; i < len; ++i) {
            const float v = row[i];
            const bool keep = v >= isoCutoff;
            const bool take = keep && (!seen[i] || v < best[i]);
            best[i] = take ? v : best[i];
            seen[i] = keep ? 1u : seen[i];
        }
    }
    for (std::size_t i = 0; i < len; ++i)
        out[base + i] = seen[i] ? best[i] : NAN;
}

void reduceMinAbsTile(const float* values, std::size_t layers, std::size_t n, std::size_t base, std::size_t len,
                      const Options& options, float* out)
{
    const float isoCutoff = options.isoCutoff;
    float best[kTile] = {};
    float bestDist[kTile] = {};
    std::uint32_t seen[kTile] = {};
    for (std::size_t k = 0; k < layers; ++k) {
        const float* row = values + k * n + base;
        for (std::size_t i = 0; i < len; ++i) {
            const float v = row[i];
            const bool keep = v >= isoCutoff;
            const float d = fabsf(v - 127.5f);
            const bool take = keep && (!seen[i] || d < bestDist[i]);
            best[i] = take ? v : best[i];
            bestDist[i] = take ? d : bestDist[i];
            seen[i] = keep ? 1u : seen[i];
        }
    }
    for (std::size_t i = 0; i < len; ++i)
        out[base + i] = seen[i] ? best[i] : NAN;
}

void reduceMedianTile(const float* values, std::size_t layers, std::size_t n, std::size_t base, std::size_t len,
                      const Options& options, float* out)
{
    const float isoCutoff = options.isoCutoff;
    const bool allowNegZero = !(isoCutoff > 0.0f);
    float stack[kMedianTile * kMaxMedianLayers];
    std::uint16_t count[kMedianTile] = {};
    std::uint8_t hasNegZero[kMedianTile] = {};
    for (std::size_t k = 0; k < layers; ++k) {
        const float* row = values + k * n + base;
        for (std::size_t i = 0; i < len; ++i) {
            const float v = row[i];
            if (v >= isoCutoff) {
                stack[i * layers + count[i]++] = v;
                if (allowNegZero && std::bit_cast<std::uint32_t>(v) == 0x80000000u)
                    hasNegZero[i] = 1;
            }
        }
    }
    for (std::size_t i = 0; i < len; ++i) {
        const int c = count[i];
        if (c == 0) {
            out[base + i] = NAN;
            continue;
        }
        float* s = stack + i * layers;
        if (c <= 16 || hasNegZero[i]) {
            for (int a = 1; a < c; ++a) {
                const float v = s[a];
                int j = a - 1;
                for (; j >= 0 && s[j] > v; --j)
                    s[j + 1] = s[j];
                s[j + 1] = v;
            }
        } else {
            // Non-NaN floats without -0.0f have unique bit patterns per value, so
            // nth_element is bitwise identical to stable insertion sort at s[c / 2].
            std::nth_element(s, s + c / 2, s + c);
        }
        out[base + i] = s[c / 2];
    }
}

void reduceAlphaTile(const float* values, std::size_t layers, std::size_t n, std::size_t base, std::size_t len,
                     const Options& options, float* out)
{
    const float isoCutoff = options.isoCutoff;
    const float range = (options.alphaMax - options.alphaMin) * 255.0f;
    std::uint8_t seen[kTile] = {};
    if (range == 0.0f) {
        for (std::size_t k = 0; k < layers; ++k) {
            const float* row = values + k * n + base;
            for (std::size_t i = 0; i < len; ++i) {
                if (row[i] >= isoCutoff)
                    seen[i] = 1;
            }
        }
        for (std::size_t i = 0; i < len; ++i)
            out[base + i] = seen[i] ? 0.0f : NAN;
        return;
    }

    const float minScaled = options.alphaMin * 255.0f;
    const float alphaOpacity = options.alphaOpacity;
    const float alphaCutoff = options.alphaCutoff;
    float acc[kTile] = {};
    float alpha[kTile] = {};
    std::uint8_t done[kTile] = {};
    std::size_t active = len;
    for (std::size_t k = 0; k < layers && active > 0; ++k) {
        const float* row = values + k * n + base;
        for (std::size_t i = 0; i < len; ++i) {
            const float v = row[i];
            if (done[i] || !(v >= isoCutoff))
                continue;
            seen[i] = 1;
            float normalized = (v - minScaled) / range;
            if (normalized <= 0.0f)
                continue;
            normalized = normalized > 1.0f ? 1.0f : normalized;
            if (alpha[i] >= alphaCutoff) {
                done[i] = 1;
                --active;
                continue;
            }
            float opacity = normalized * alphaOpacity;
            opacity = opacity > 1.0f ? 1.0f : opacity;
            const float weight = (1.0f - alpha[i]) * opacity;
            acc[i] += weight * normalized;
            alpha[i] += weight;
        }
    }
    for (std::size_t i = 0; i < len; ++i)
        out[base + i] = seen[i] ? acc[i] * 255.0f : NAN;
}

void reduceBeerLambertTile(const float* values, std::size_t layers, std::size_t n, std::size_t base, std::size_t len,
                           const Options& options, float* out)
{
    const float isoCutoff = options.isoCutoff;
    const float negExt = -(options.extinction / 255.0f);
    const float emitScale = options.emission / 255.0f;
    const float ambient = options.ambient;
    float acc[kTile] = {};
    float transmittance[kTile];
    std::fill_n(transmittance, len, 1.0f);
    std::uint8_t seen[kTile] = {};
    std::uint8_t done[kTile] = {};
    std::size_t active = len;
    for (std::size_t k = 0; k < layers && active > 0; ++k) {
        const float* row = values + k * n + base;
        for (std::size_t i = 0; i < len; ++i) {
            const float v = row[i];
            if (done[i] || !(v >= isoCutoff))
                continue;
            seen[i] = 1;
            if (v < 0.255f)
                continue;
            const float layer = expf(negExt * v);
            acc[i] += v * emitScale * transmittance[i] * (1.0f - layer);
            transmittance[i] *= layer;
            if (transmittance[i] < 0.001f) {
                done[i] = 1;
                --active;
            }
        }
    }
    for (std::size_t i = 0; i < len; ++i) {
        if (!seen[i]) {
            out[base + i] = NAN;
        } else {
            const float res = (acc[i] + ambient * transmittance[i]) * 255.0f;
            out[base + i] = res < 255.0f ? res : 255.0f;
        }
    }
}

template <std::size_t Tile, class TileFn>
void dispatchTiles(const float* values, std::size_t layers, std::size_t n, const Options& options, float* out,
                   TileFn&& tileFn)
{
    auto runRange = [&](std::size_t start, std::size_t end) {
        for (std::size_t base = start; base < end; base += Tile)
            tileFn(values, layers, n, base, std::min(Tile, end - base), options, out);
    };

    const bool parallel = layers > 0 && n > (kParallelMinWork - 1) / layers && n > Tile;
    if (!parallel) {
        runRange(0, n);
        return;
    }

    const std::size_t taskSpan = std::max(Tile, std::min(kPixelsPerTask, ((n + 31) / 32 + Tile - 1) / Tile * Tile));
    const std::size_t tasks = (n + taskSpan - 1) / taskSpan;
    samplingPool().parallel_for(tasks, [&](std::size_t t) {
        const std::size_t start = t * taskSpan;
        runRange(start, std::min(n, start + taskSpan));
    });
}

}  // namespace

void detail::checkLayers(std::size_t layers, const Options& options)
{
    if (options.method == Method::Median && layers > kMaxMedianLayers)
        throw std::invalid_argument("median composites take at most 256 layers");
}

void reduce(const float* values, std::size_t layers, std::size_t n, const Options& options, float* out)
{
    detail::checkLayers(layers, options);
    if (n == 0)
        return;
    if (layers == 0) {
        std::fill_n(out, n, NAN);
        return;
    }

    // An in-place tile only overwrites its own pixels. A shifted output can
    // overwrite another tile's unread input, even when tiles run serially.
    const std::less<const float*> before;
    float* destination = out;
    std::vector<float> scratch;
    if (out != values && before(out, values + layers * n) && before(values, out + n)) {
        scratch.resize(n);
        out = scratch.data();
    }

    switch (options.method) {
    case Method::Max: dispatchTiles<kTile>(values, layers, n, options, out, reduceMaxTile); break;
    case Method::Min: dispatchTiles<kTile>(values, layers, n, options, out, reduceMinTile); break;
    case Method::Median: dispatchTiles<kMedianTile>(values, layers, n, options, out, reduceMedianTile); break;
    case Method::MinAbs: dispatchTiles<kTile>(values, layers, n, options, out, reduceMinAbsTile); break;
    case Method::Alpha: dispatchTiles<kTile>(values, layers, n, options, out, reduceAlphaTile); break;
    case Method::BeerLambert: dispatchTiles<kTile>(values, layers, n, options, out, reduceBeerLambertTile); break;
    default: dispatchTiles<kTile>(values, layers, n, options, out, reduceMeanTile); break;
    }
    if (!scratch.empty())
        std::copy(scratch.begin(), scratch.end(), destination);
}

}  // namespace vcr::composite
