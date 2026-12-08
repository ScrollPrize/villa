#pragma once
// Every crossing of a set, once, with its token features from a dinovol-embeddings/1 zarr (`tokens`, int8 with
// a per-vector scale in `tokens_scale`, token i covering level voxels [i*patch, (i+1)*patch)): for inference
// over a whole volume and for whole-dataset features.
//
// Two kinds of features, those of FiberCrossingSampler's training samples:
//
// Pools: per crossing a window of `window` tokens per side, axis-aligned, with the token holding the inner
// anchor at its centre (clamped into the volume). In it, each mask - a Gaussian of the distance from every
// token centre to a polyline or point (FiberTokenMask), normalized to sum 1 - weights the dequantized token
// vectors. Tokens farther than `reach` sigmas get no weight. A fiber's polyline is its segments with an end
// inside the window's ball (radius size * sqrt(3) / 2 + 8 voxels around its centre).
//
// Crops: FiberCrossingSampler::tokenCrops' token crop (int8 vectors, scales and the 6 geometric channels).
//
// The tokens are read once, in z order: the crossings are sorted by the first z token of their window, and a
// slab of whole chunk rows of the full plane (the windows starting in its first `slabChunkRows` chunk rows,
// plus the window depth) is read with vc_reader's parallel region read while the previous slab's crossings
// are computed from memory on `workers` threads. `next` fills caller buffers with the next crossings of the
// current slab, in stream order, so a batch never spans two slabs.
#include "vc_object_store/geometry/FiberCrossingSampler.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <variant>
#include <vector>

namespace vc::geometry {

// What one pooled vector is centred on: the inner fiber, the outer fiber, the connector from the inner to the
// outer anchor, or the point at fraction `t` along that connector; with its Gaussian sigma in tokens.
struct FiberTokenMask {
    enum class Kind {Inner, Outer, Connector, ConnectorPoint};
    Kind kind = Kind::Inner;
    double sigmaTokens = 1;
    double t = 0;
};

struct FiberTokenPools {
    int64_t window = 32;  // tokens per side
    std::vector<FiberTokenMask> masks;
    double reach = 4;     // sigmas beyond which a token gets no weight
};

struct FiberTokenCrops {
    int64_t crop = 12;    // tokens per side
    double sigmaTokens = 1;
};

struct FiberCrossingStreamOptions {
    double levelScale = 1, levelOffset = 0;  // level0 = scale * index + offset (isotropic)
    std::size_t workers = 24;                // crossings computed in parallel
    std::size_t readerThreads = 8;           // decoding a slab
    std::size_t slabChunkRows = 8;           // chunk rows of window starts per slab
};

class FiberCrossingStream {
public:
    // `crossings`: the crossings of `set` to stream (indices; each at most once).
    FiberCrossingStream(const std::string& embedding, FiberCrossingSet set, std::vector<int64_t> crossings,
                        std::variant<FiberTokenPools, FiberTokenCrops> features, const FiberCrossingStreamOptions& options);
    ~FiberCrossingStream();
    // The next crossings (at most `crossing.size()`), 0 at the end: their indices into `set`, and with pools
    // their vectors (crossings x masks x channels), with crops their tokens (crossings x crop^3 x channels),
    // scales (crossings x crop^3) and geometry (crossings x crop^3 x 6), all C order.
    std::size_t nextPools(std::span<int64_t> crossing, std::span<float> pools);
    std::size_t nextCrops(std::span<int64_t> crossing, std::span<int8_t> tokens, std::span<float> scale,
                          std::span<float> geometry);
    int64_t channels() const;
    std::size_t size() const;       // crossings streamed in all
    std::size_t remaining() const;  // crossings not yet returned
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace vc::geometry
