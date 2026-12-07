#pragma once
// Pooled token features of fiber crossings, read from a precomputed volume
// embedding (a dinovol-embeddings/1 zarr: `tokens`, int8 with a per-vector
// scale in `tokens_scale`, token i covering level voxels [i*patch, (i+1)*patch)).
//
// Per crossing: a window of `window` tokens per side, axis-aligned, with the
// token holding the inner anchor at its centre (clamped into the volume). In
// it, each mask - a Gaussian of the distance from every token centre to a
// polyline or point (FiberTokenMask), normalized to sum 1 - weights the
// dequantized token vectors. Tokens farther than `reach` sigmas get no weight.
// A fiber's polyline is its segments with an end inside the window's ball
// (radius size * sqrt(3) / 2 + 8 voxels around its centre).
//
// The tokens are streamed once, in z order: a slab of whole chunk rows (the
// windows starting in its first `slabChunkRows` chunk rows, plus the window
// depth) is read with vc_reader's parallel region read, then every crossing
// whose window starts in it is pooled from memory on `workers` threads.
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace vc::geometry {

struct FiberTokenPoolingInput {
    // Packed fiber polylines: points of fiber f are xyz[3*offset[f] .. 3*offset[f+1]), level-0 XYZ.
    std::span<const int64_t> fiberOffset;
    std::span<const float> fiberXyz;
    // Per crossing: the inner and outer fiber (indices into the packed fibers) and their anchors (level-0 XYZ).
    std::span<const int64_t> inner, outer;
    std::span<const double> anchorInner, anchorOuter;
};

// What one pooled vector is centred on: the inner fiber, the outer fiber, the
// connector from the inner to the outer anchor, or the point at fraction `t`
// along that connector; with its Gaussian sigma in tokens.
struct FiberTokenMask {
    enum class Kind {Inner, Outer, Connector, ConnectorPoint};
    Kind kind = Kind::Inner;
    double sigmaTokens = 1;
    double t = 0;
};

struct FiberTokenPoolingOptions {
    // Where the embedded level sits: level0 = scale * index + offset (isotropic).
    double levelScale = 1, levelOffset = 0;
    int64_t window = 32;      // tokens per side
    std::vector<FiberTokenMask> masks{{FiberTokenMask::Kind::Inner}, {FiberTokenMask::Kind::Outer},
                                      {FiberTokenMask::Kind::Connector}};
    double reach = 4;         // sigmas beyond which a token gets no weight
    std::size_t workers = 32;       // crossings pooled in parallel
    std::size_t readerThreads = 32; // decoding a slab
    std::size_t slabChunkRows = 8;  // chunk rows of window starts per slab
};

struct FiberTokenPoolingResult {
    std::vector<float> features; // crossings x masks x channels
    int64_t channels = 0;
};

FiberTokenPoolingResult poolFiberTokens(const std::string& embedding, const FiberTokenPoolingInput& input,
                                        const FiberTokenPoolingOptions& options);

}  // namespace vc::geometry
