// vc_tomography/mosaic.hpp: the kernels that join a mosaic's tiles in one sinogram, on CUDA.
#include "cuda_utils.cuh"
#include "vc_tomography/mosaic.hpp"
#include "common/overlap.hpp"
#include "../common/mosaic_rebin.hpp"
#include "../common/elementwise_core.hpp"

namespace vc_tomography::cuda {

namespace {
struct ClearGaps {
    float* out;
    int cols;
    const CanvasGap* gaps;
    std::size_t stride;
    __device__ void operator()(std::size_t i) const {
        const auto row = i / 256;
        for (std::size_t j = 0; j < stride; ++j) {
            const auto gap = gaps[row * stride + j];
            if (gap.hi == 0) break;
            for (auto x = gap.lo + i % 256; x < std::size_t(gap.hi); x += 256)
                out[row * cols + x] = 0.f;
        }
    }
};
}  // namespace

void clear_canvas_gaps(float* out, int rows, int cols, const CanvasGap* gaps, std::size_t stride) {
    each(std::size_t(rows) * 256, ClearGaps{out, cols, gaps, stride});
}

void apply_tile_matches(int rows, overlap::ApplyTileMatches op) {
    each(static_cast<std::size_t>(rows) * op.n, op, nullptr);
}
void tile_rows(const float* s, const float* w, const float* gain, int n_rows, int n, int stride, float* out_s, float* out_w, void* stream) {
    each(static_cast<std::size_t>(n_rows) * n, elementwise::TileRows{s, w, gain, n, stride, out_s, out_w}, as_stream(stream));
}
void rebin_tile_rows(CanvasRebin grid, const float* s, const float* w, const float* gain, int n_rows, int n, int stride, float* out_s, float* out_w, void* stream) {
    each(static_cast<std::size_t>(n_rows) * n, elementwise::RebinTileRows{grid, s, w, gain, n_rows, n, stride, out_s, out_w}, as_stream(stream));
}
void complete_views(const CanvasOpposite* plan, const float* sums, const float* weights, int rows, int width, float* out, float* support, void* stream) {
    each(static_cast<std::size_t>(rows) * width, elementwise::CompleteViews{plan, sums, weights, width, out, support}, as_stream(stream));
}
void pad_measured(const CanvasOpposite* plan, const float* sino, int rows, int width, int padded, int split, float* out, void* stream) {
    each(static_cast<std::size_t>(rows) * padded, elementwise::PadMeasured{plan, sino, width, padded, split, out}, as_stream(stream));
}
void gather_rows(CanvasGather grid, const float* s, const float* w, int rows, int n, int stride, float* out_s, float* out_w, void* stream) {
    each(static_cast<std::size_t>(rows) * n, elementwise::GatherRows{grid, s, w, rows, n, stride, out_s, out_w}, as_stream(stream));
}
void rebin_placed_rows(const CanvasBracket* brackets, const float* s, const float* w, int n_rows, int n, int stride, float* out_s, float* out_w, void* stream) {
    each(static_cast<std::size_t>(n_rows) * n, elementwise::RebinPlacedRows{brackets, s, w, n, stride, out_s, out_w}, as_stream(stream));
}
void place_rows(const float* rows, const std::int32_t* first, float scale, bool nonneg, int n_rows, int n, int stride, float* canvas, int width,
                void* stream) {
    each(static_cast<std::size_t>(n_rows) * n, elementwise::PlaceRows{rows, first, scale, nonneg, n, stride, width, canvas}, as_stream(stream));
}
void place_exposure(const float* signal, const float* weight, const std::int32_t* first, const float* quality, float level,
                    int rows, int n, int stride, float* sums, float* support, int width, void* stream) {
    each(static_cast<std::size_t>(rows) * n, elementwise::PlaceExposure{signal, weight, first, quality, level, n, stride, sums, support, width}, as_stream(stream));
}
void blend_region(const CanvasDisc* discs, int count, int focus, SliceRoi region, SliceRoi output,
                  const float* image, float* result, void* stream) {
    each(static_cast<std::size_t>(region.y1 - region.y0) * (region.x1 - region.x0),
         elementwise::BlendRegion{discs, count, focus, region, output, image, result}, as_stream(stream));
}
void reference_rows(const ReferenceView* views, const float* s, const float* w, const float* fan, double fan_rows, int n_ref, int n, double rot_center, double per_pixel, int taper,
                    int n_rows, int width, float part, float* out_s, float* out_w, void* stream) {
    each(static_cast<std::size_t>(n_rows) * width, elementwise::ReferenceRows{views, s, w, fan, fan_rows, n_ref, n, rot_center, per_pixel, taper, width, part, out_s, out_w}, as_stream(stream));
}
void place_reference(const float* ref_s, const float* ref_w, float air, float gain, float curve, float share, std::size_t count, float* sums, float* weights, void* stream) {
    each(count, elementwise::PlaceReference{ref_s, ref_w, air, gain, curve, share, sums, weights}, as_stream(stream));
}
void fold_opposite(float* S, int n_rows, int width, void* stream) {
    each(static_cast<std::size_t>(n_rows / 2) * width, elementwise::FoldOpposite{S, n_rows / 2, width}, as_stream(stream));
}

}  // namespace vc_tomography::cuda
