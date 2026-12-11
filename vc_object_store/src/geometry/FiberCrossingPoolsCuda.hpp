#pragma once
// The pooling of FiberCrossingStream on a CUDA device (private to vc_object_store; built with
// VC_OBJECT_STORE_WITH_CUDA). A brick of tokens is uploaded once and stays for all of its crossings; per batch
// of crossings two kernels run: the distance of every token of a box to the nearest segment (once for the masks
// on the same fiber, connector or point), then per mask the token vectors weighted by the Gaussian of that
// distance (none beyond `reach` sigmas), the weights summing to 1. The definition is poolCrossing's (FiberTokenGeometry.hpp), in float32.
#include "vc_object_store/geometry/FiberCrossingStream.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace vc::geometry {

class FiberCrossingPoolsCuda {
public:
    static constexpr int kRun = 8;  // segments bounded together
    // The squared distances of a box of window tokens to the nearest of some segments: what the masks on one
    // fiber, connector or point share (the box of the widest of them).
    struct Field {
        int64_t offset;            // first distance
        int32_t lo[3], n[3];       // window tokens ZYX
        int64_t begin, end, bound; // segments, and the first of their runs' bounding spheres
        float limit;               // distances beyond it are not needed (voxels)
    };
    // One mask of one crossing: its box of window tokens, in its field.
    struct Row {
        int64_t offset;            // the field's first distance
        int32_t lo[3], n[3];       // window tokens ZYX
        int32_t fieldLo[3], fieldN[3];
        float sigma;               // voxels
    };
    // A batch of crossings ready for the device: its geometry, the fields and rows of its masks and the
    // bounding spheres of its segment runs. Made on the CPU, by any thread.
    struct Batch {
        FiberCrossingGeometry geometry;
        std::vector<Field> fields;
        std::vector<Row> rows;
        std::vector<float> bound;
        std::size_t masks = 0;
        int64_t distances = 0;
    };

    explicit FiberCrossingPoolsCuda(int device);
    ~FiberCrossingPoolsCuda();
    // Page-locked host buffers (two slots) of a brick of `cells` tokens (cells x channels values, cells
    // scales): fill a slot, then `upload` the brick it holds (extent ZYX tokens).
    std::span<int8_t> tokens(int slot, std::size_t cells, std::size_t channels);
    std::span<float> scale(int slot, std::size_t cells);
    void upload(int slot, const std::array<int64_t, 3>& extent, std::size_t channels);
    // `sigma` per mask in tokens.
    static Batch prepare(FiberCrossingGeometry geometry, std::span<const float> sigma, int64_t patch, float reach);
    // The pooled vectors (crossings x masks x channels) of the batch's crossings in the uploaded brick.
    void pool(const Batch& batch, int64_t patch, float reach, std::span<float> out);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace vc::geometry
