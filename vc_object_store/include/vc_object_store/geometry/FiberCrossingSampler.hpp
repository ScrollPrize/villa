#pragma once
// Training samples of fiber crossings, streamed from a dinovol-embeddings/1 zarr
// (the embedding of one pyramid level of a scan) through vc_reader's process
// memory cache. Two kinds:
//
// Token crop: `crop` tokens per side of the token grid (`tokens`, int8 with a
// per-vector scale in `tokens_scale`), axis-aligned, centred on the token
// holding the midpoint between the two anchors (clamped into the volume). Per
// token, besides its int8 vector and scale, 6 geometric channels: the Gaussian
// of its distance (sigma in tokens) to the inner fiber, the outer fiber and the
// connector, and its position in the crossing frame (in tokens, relative to the
// midpoint): along the inner fiber's direction, across it, along the connector.
//
// Dense ray: the `dense` array (int8 per voxel and channel, one fixed scale) at
// the voxel nearest to each of `samples` points evenly spaced on the line
// through the inner and outer anchor, from parameter `from` to `to` (0 the inner
// anchor, 1 the outer).
//
// Fiber polylines and anchors are level-0 XYZ; `levelScale` / `levelOffset`
// place the embedded level (level0 = scale * index + offset).
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace vc::geometry {

struct FiberCrossingSet {
    std::vector<int64_t> fiberOffset;   // packed fibers: points offset[f] .. offset[f+1]
    std::vector<float> fiberXyz;        // level-0 XYZ
    std::vector<int64_t> inner, outer;  // per crossing: fiber index
    std::vector<double> anchorInner, anchorOuter;  // per crossing: level-0 XYZ
};

struct TokenCropBatch {
    std::vector<int8_t> tokens;     // batch x crop^3 x channels
    std::vector<float> scale;       // batch x crop^3
    std::vector<float> geometry;    // batch x crop^3 x 6
    int64_t channels = 0;
};

struct DenseRayBatch {
    std::vector<int8_t> values;     // batch x samples x channels
    int64_t channels = 0;
};

class FiberCrossingSampler {
public:
    FiberCrossingSampler(const std::string& embedding, FiberCrossingSet crossings, double levelScale,
                         double levelOffset, std::size_t workers, std::size_t readerThreads, double memoryFraction);
    ~FiberCrossingSampler();
    TokenCropBatch tokenCrops(std::span<const int64_t> crossings, int64_t crop, double sigmaTokens) const;
    DenseRayBatch denseRays(std::span<const int64_t> crossings, int64_t samples, double from, double to) const;
    std::size_t size() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace vc::geometry
