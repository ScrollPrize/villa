#pragma once

#include "vc/core/util/QuadSurface.hpp"

#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>
#include <vc_reader/grid.hpp>
#include <vc_reader/zarr.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace vc::snap {

enum class SnapMode {
    Prediction,  // Surface prediction volume (uint8 /255, uint16 /65535, float32 clamped to [0, 1])
    CtPeak,      // Normalized bright papyrus intensity in raw CT
    CtRecto,     // Positive normal-directed CT ridge/gradient score for raw CT snapping
};

[[nodiscard]] SnapMode parseSnapMode(const std::string& name);
[[nodiscard]] const char* snapModeName(SnapMode mode);

struct GridSolveOptions {
    int max_step_delta = 1;       // Hard Lipschitz constraint |k*(u) - k*(v)| <= max_step_delta
    float smooth_weight = 0.08f;  // Soft L1 smoothness weight per 4-connected neighbor edge
    int tile_size = 192;          // Tile core size (0 = exact global solve)
    int tile_overlap = 32;        // Halo width when tiled solve is active
    bool greedy_baseline = false; // If true, bypass graph-cut and pick per-vertex argmin unary cost
};

struct SnapOptions {
    SnapMode mode = SnapMode::Prediction;
    float search_radius = 10.0f;       // Half-width along normal in level-0 voxels
    float step = 1.0f;                 // Sampling spacing along normal in level-0 voxels
    int max_step_delta = 1;            // Hard Lipschitz constraint in layer units
    float smooth_weight = 0.08f;       // Soft L1 smoothness penalty
    float anchor_weight = 0.15f;       // Quadratic anchor penalty: anchor_weight * (t_k / search_radius)^2
    float signal_sigma = 1.5f;         // Gaussian smoothing of s(v, k) along the normal, in layers (0 = off);
                                       // centres thick plateaus (thresholded predictions). Metrics use raw s.
    float on_sheet_threshold = 0.20f;  // Signal threshold for before/after on-sheet fraction
    bool subvoxel = true;              // Clamped 3-point parabolic sub-voxel peak refinement
    int tile_size = 192;               // Tile core size (0 = exact global solve)
    int tile_overlap = 32;             // Tile overlap halo
    bool greedy_baseline = false;      // Per-vertex argmin baseline for A/B comparisons
    int sample_order = 1;              // 0 = nearest, 1 = trilinear
};

struct SnapReport {
    std::size_t valid_vertices = 0;
    std::size_t snapped_vertices = 0;
    double before_mean_signal = 0.0;
    double after_mean_signal = 0.0;
    double before_on_sheet_frac = 0.0;
    double after_on_sheet_frac = 0.0;
    double mean_abs_shift_voxels = 0.0;
    double p95_abs_shift_voxels = 0.0;
    double max_abs_shift_voxels = 0.0;
    int max_neighbor_step_layers = 0;
    double elapsed_seconds = 0.0;

    [[nodiscard]] nlohmann::json toJson() const;
};

struct ConsistentNormalField {
    cv::Mat_<cv::Vec3f> normals;  // Unit normals (NAN for invalid vertices)
    cv::Mat_<uint8_t> valid;      // 1 for valid vertices with a unit normal, 0 otherwise
};

// Extract unit surface normals from a QuadSurface (using vcr::grid::Surface with
// patchNormalFallback = true) and run a deterministic BFS per 4-connected component
// so N(u) . N(v) >= 0 across every adjacent valid vertex pair.
[[nodiscard]] ConsistentNormalField computeConsistentNormals(const QuadSurface& surface);

// Solve the exact Li-Wu-Chen-Sonka (2006) / Ishikawa (2003) optimal-surface s-t min-cut
// over an H x W x K unary cost grid (row-major: (r * width + c) * num_layers + k).
//
// - valid_mask: H * W bytes (nonzero = valid vertex).
// - pinned_layer: optional H * W int32_t (>= 0 pins vertex to that exact layer, < 0 unpinned).
// - component_ranges: optional column ranges [first, last) of disconnected surface pieces
//   (no neighbor edges are added across piece boundaries).
//
// Returns H * W optimal layer indices (-1 for invalid vertices).
[[nodiscard]] std::vector<int32_t> solveOptimalSurfaceGrid(
    int height,
    int width,
    int num_layers,
    const float* unary_costs,
    const uint8_t* valid_mask,
    const GridSolveOptions& options = {},
    const int32_t* pinned_layer = nullptr,
    const std::vector<std::pair<int, int>>& component_ranges = {});

// Placement of a level-0 surface frame inside a volume whose level 0 is the 2^N
// block-reduced level N of that frame (e.g. an "-L2" surface prediction Zarr computed from
// CT level 2, sampled with level-0 .tifxyz coordinates). Pass as `working_placement`.
// N = 0 is the identity.
[[nodiscard]] vcr::zarr::LevelPlacement surfaceFramePlacement(int volume_base_level);

// Snap `surface` in place along its consistent normal field to the optimal sheet
// in `volume_level` (mapped from `working_placement` via vcr::zarr::gridLevel).
// Optional `pinned_mask` (H x W uint8_t, nonzero = pinned at t = 0) locks selected vertices.
// Optional `shifts_out` receives the per-vertex signed normal shift in level-0 voxels (0 for invalid).
[[nodiscard]] SnapReport snapSurface(
    QuadSurface& surface,
    const vcr::zarr::OpenedArray& volume_level,
    const vcr::zarr::LevelPlacement& working_placement = {},
    const SnapOptions& options = {},
    const cv::Mat_<uint8_t>* pinned_mask = nullptr,
    cv::Mat_<float>* shifts_out = nullptr);

// Overload that accepts a pre-built vcr::grid::Level directly (useful for unit tests
// and custom coordinate mappings).
[[nodiscard]] SnapReport snapSurface(
    QuadSurface& surface,
    const vcr::grid::Level& level,
    const SnapOptions& options = {},
    const cv::Mat_<uint8_t>* pinned_mask = nullptr,
    cv::Mat_<float>* shifts_out = nullptr);

}  // namespace vc::snap
