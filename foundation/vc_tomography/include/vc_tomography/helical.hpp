#pragma once
// Helical acquisition geometry: per-scan "span
// info" (which projections see which view height), the doable span, and the
// per-projection quantities needed to grid one chunk of slices.
//
// View height h: detector row, in the frame of projection 0 of the MAIN scan,
// onto which a slice projects. Slices are reconstructed for h in [lo, hi).
#include <cstdint>
#include <utility>
#include <limits>
#include <vector>

#include "vc_tomography/common.hpp"
#include "vc_tomography/detector_map.hpp"

namespace vc_tomography {

struct ScanTrajectory {
    std::vector<double> angles_deg;         // physical, unwrapped (n)
    std::vector<double> z_translation_m;    // (n)
    std::vector<double> lateral_correction_m;  // (n) or empty (= 0)
    double pixel_size_m = 0;                // x pixel size used to convert translations
    // Detector rows the sample really moves per row of recorded translation (z_translation_m / pixel_size_m): the
    // calibration of the helical pitch. A pitch off by a fraction e misplaces what the top and the bottom of the
    // detector see of a slice by e x (rows between them) along z: a blur along z that grows with the pitch.
    double z_translation_scale = 1.0;
    int det_rows = 0, det_cols = 0;
    // The detector's rows that hold data, [row_first, row_end): where slits light a part of the detector, the rows
    // the beam lights. A height counts as seen by a projection only through them (make_span_info). None
    // (row_end <= row_first): every row.
    int row_first = 0, row_end = 0;
    // placement in the merged (extended field of view) frame
    int shift_x = 0;           // integer column offset of this scan in the merged frame
    float x_readjustment = 0;  // shift_x - desired offset (e.g. -0.5)
    float z_readjustment = 0;  // vertical readjustment (pixels)
    // Registration of this scan's frames on the pair's geometry, per projection (empty: none). row_offset: rows added
    // to the vertical position, like z_readjustment. row_slope: the frame is sheared along the rows about detector
    // column slope_col (the rotation axis in this scan's columns): what the geometry puts at row v of column c is
    // read at row v + row_slope[i] (c - slope_col): a roll of the detector against the rotation axis.
    // col_offset, col_slope: the lateral counterpart: what the geometry puts at column c of row v is read at column
    // c + col_offset[i] + col_slope[i] (v - slope_row). Applied where the columns are shifted exactly
    // (x_interp = sinc; in the gridding of measured pixels only as well: AccumScanView::col_wt).
    std::vector<float> row_offset;
    std::vector<float> row_slope;
    float slope_col = 0;
    std::vector<float> col_offset;
    std::vector<float> col_slope;
    float slope_row = 0;
    // Detector map of this scan (geometry::Map, detector_map.hpp; no terms: none): detector pixel (c, v) looks along
    // the ray at the ideal position (c + Eu(c, v), v + Ev(c, v)). Every projection is then read on the ideal
    // grid: what the geometry (with the registration above) puts at the ideal position (X, Y) is read at the
    // detector position (c, v) with c + Eu(c, v) = X, v + Ev(c, v) = Y. The rows are solved wherever frames are
    // gridded; the columns where they are shifted exactly (x_interp = sinc), and a map with a lateral part is
    // refused elsewhere.
    geometry::Map map;
    // Scales of the projections' own, per projection (empty: none), in the map's convention and with or without a
    // map: pixel (c, v) of projection i looks at the ideal column c + Eu + col_scale[i] (c - scale_col) and at the
    // ideal row v + Ev + row_scale[i] (v - scale_row). col_scale is a lateral part (x_interp = sinc).
    std::vector<float> col_scale;
    float scale_col = 0;
    std::vector<float> row_scale;
    float scale_row = 0;
    std::size_t n() const { return angles_deg.size(); }
};

struct SpanInfo {
    std::vector<float> z_pix_per_proj;   // float32(z_pix[i] - z_pix[0])
    std::vector<float> x_pix_per_proj;   // float32(lateral_pix) + x_readjustment
    std::vector<int32_t> integer_shift_v;
    std::vector<float> fract_complement;
    int h_first = 0;                     // first height of the tables
    std::vector<int32_t> sunshine_start, sunshine_end;  // per height, -1 if not doable
    int doable_lo = 0, doable_hi = 0;    // first / last valid height (inclusive)
};

// float compare tolerance: angular_tolerance_steps (5 in the reference)
SpanInfo make_span_info(const ScanTrajectory& t, double angular_tolerance_steps);
// For a projection subset, keep the full trajectory's vertical origin.
SpanInfo make_span_info(const ScanTrajectory& t, double angular_tolerance_steps, double z_origin_m);

// intersection over scans (same z direction assumed): [lo, hi) with hi EXCLUSIVE,
// i.e. heights lo..hi-1 can be reconstructed (the reference never uses the last valid height)
std::pair<int, int> doable_span(const std::vector<SpanInfo>& spans);
// The same where several scans stand at one place across the beam, at different heights (a grid of circular
// scans: rows of scans above each other). place[s]: the place of scan s (any labels). A height can be
// reconstructed where every place has a scan that sees it; the span is the longest run of such heights, [lo, hi)
// with hi exclusive and the last valid height left out as above. With one scan per place it is the intersection.
std::pair<int, int> doable_span(const std::vector<SpanInfo>& spans, const std::vector<int>& place);

// projection index interval [first, last+1) whose union covers heights h0..h1 (inclusive)
std::pair<int, int> chunk_projection_span(const SpanInfo& s, int h0, int h1_inclusive);

// Everything the accumulator needs per projection of one scan for one chunk.
struct ChunkScan {
    int p0 = 0, p1 = 0;                  // projection range [p0, p1)
    std::vector<int32_t> row0;           // first raw row of the window (h_lo - margin - ishift)
    std::vector<float> fract_v;          // vertical interpolation fraction a
    std::vector<float> row_slope;        // ScanTrajectory::row_slope of the projections (empty: none)
    std::vector<float> col_offset, col_slope;   // ScanTrajectory::col_offset, col_slope (both, or both empty)
    std::vector<float> col_scale, row_scale;    // ScanTrajectory::col_scale, row_scale (each empty: none)
    std::vector<int32_t> j0;             // lower grid angle bin (unwrapped; j1 = (j0 + 1) % n_grid)
    std::vector<float> alpha;            // angular splat fraction (weight alpha to j0+1)
    std::vector<float> current_div;      // float32(I_p / 0.2): flat-field divisor
    std::vector<float> weight_factor;    // float32(I_p / 0.2): accumulation weight factor
    std::vector<float> flat_frac;        // f: flat_p = (1 - f) F0 + f F1
    std::vector<int32_t> flat_i0, flat_i1;  // flat series used
    int sx = 0, ixs = 0;                 // merged column of source column c: sx + ixs + c (+1 with fract_x)
    float fract_x = 0;
};

struct FlatSeriesInfo {
    std::vector<float> angles_deg;       // float32 unwrapped angle assigned to each flat series
};

struct FlatInterpolation { int i0=0, i1=0; float fraction=0; };
FlatInterpolation interpolate_flats(const FlatSeriesInfo&, float angle);

// h_lo..h_hi-1: slice heights of the chunk; margin: context rows either side (filters, luminosity window).
// Projections: those seeing the chunk's heights (the reference); full_context: every projection seeing a row of
// [h_lo - margin, h_hi + margin), so that the context rows do not depend on the chunking. padded_rows (with
// full_context): the gridding that pads rows beyond the detector from its last interpolable row needs that row
// inside the window.
// may_miss: the scan need not see every height of the chunk (another scan at its place across the beam does:
// doable_span with places). Its projections are then those that see the heights it does see, and none (p0 = p1)
// if it sees none; without it a height the scan does not see is an error.
ChunkScan prepare_chunk_scan(const ScanTrajectory& t, const SpanInfo& s, const std::vector<double>& control_A,
                             const FlatSeriesInfo& flats, int h_lo, int h_hi, int margin, int n_grid,
                             double nominal_current = 0.2, bool full_context = false, bool padded_rows = false, bool may_miss = false);
// the projections [p0, p1) of that chunk
std::pair<int, int> chunk_projections(const ScanTrajectory& t, const SpanInfo& s, int h_lo, int h_hi, int margin,
                                      bool full_context = false, bool padded_rows = false, bool may_miss = false);
// the most projections a chunk of `rows` slices (fewer at the end) starting anywhere in [lo, hi) has: what buffers
// that serve one chunk after another need to hold
int max_chunk_projections(const ScanTrajectory& t, const SpanInfo& s, int lo, int hi, int rows, int margin,
                          bool full_context = false, bool padded_rows = false, bool may_miss = false);

// the angle per recorded frame [deg]: total angular travel divided by the inferred number of frame intervals;
// throws for fewer than two frames
double recorded_angle_step(const std::vector<double>& angles_deg);
double signed_recorded_angle_step(const std::vector<double>& angles_deg);

// number of grid angles: round(360 / mean encoder step), counting gaps as multiple steps
int grid_angle_count(double step_deg);
int grid_angle_count(const std::vector<double>& angles_deg);

// Nearest-bin angular gridding. The reference splits every projection between the two grid angles around its own
// (weights 1 - alpha, alpha): an average of neighbouring views wherever the recorded angles sit off the grid. Here
// each projection goes whole into round(f - phase), where f = angle * n_grid / 360. The residual f - bin gives
// where the projection really is, in bins from its bin's nominal angle: the backprojection uses bin + residual.
// The rule does not depend on the chunk. `phase`: the main scan's angle_grid_phase, so that companions recorded at
// the same angles get the same bins.
struct AngleBins {
    std::vector<int32_t> bin;
    std::vector<float> residual;
};
double angle_grid_phase(const std::vector<double>& angles_deg, int n_grid);   // f_0 - round(f_0)
// view_step_deg > 0 (native per-view FBP; angle_subset): the bins are exposure slots, one per recorded exposure,
// so that a turn that is not a whole number of steps (an odd or fractional turn on the grid) keeps one exposure per
// row. The scan's last exposure is put in its slot on the shared grid, counted by view_step_deg from
// slot_origin_deg (slot = origin * n_grid / 360 + (angle - origin) / view_step_deg, rounded against the phase;
// NaN: the scan's own first angle), and the earlier ones are counted back from it by whole exposure periods: gaps
// (dropped exposures) stay gaps, frames left out at the start change no other frame's bin, and a companion turned
// by a fraction of a step (PHerc0358's TA, 3.45 frames) gets no two exposures in one row however close it sits to
// the half-slot point. Origin, step and phase are to be shared by every scan (and tile) whose bins must agree.
// Frames left out at the end: exposure_drift, subtracted from the phase. In either case bin + residual is the
// recorded angle in units of the grid.
AngleBins nearest_angle_bins(const std::vector<double>& angles_deg, int n_grid, double phase = 0, double view_step_deg = 0,
                             double slot_origin_deg = std::numeric_limits<double>::quiet_NaN());

// What the frames [end, size) left out at a scan's end travel beyond whole exposure periods [periods]: subtracted
// from the phase, the scan's last available exposure gets the slot it has with the whole record.
double exposure_drift(const std::vector<double>& angles_deg, std::size_t end, double step_deg);

// Angular binning (averaging groups of `angle_bin` temporally adjacent projections along the helix into one bin
// on an `n_grid`-bin turn): `binned_angle_grid_phase` centers bin 0 on the first `angle_bin` projections so pairs
// or groups do not straddle the +-0.5 rounding boundary, and `binned_angle_bins` assigns each projection directly
// to round(f_p - phase) with exact output-grid residual f_p - bin (no cross-turn drift when full_n_grid / angle_bin
// differs slightly from n_grid). For angle_bin == 1 these delegate identically to angle_grid_phase / nearest_angle_bins.
double binned_angle_grid_phase(const std::vector<double>& angles_deg, int n_grid, int angle_bin);
AngleBins binned_angle_bins(const std::vector<double>& angles_deg, int n_grid, int angle_bin, double phase = 0);

// One of `count` interleaved subsets of a scan's projections, for split reconstructions (independent parts of one
// scan, e.g. the two halves whose shell correlation measures the scan's own signal-to-noise ratio): the indices of
// the projections whose bin on the full angular grid (nearest_angle_bins, with the main scan's phase) is congruent to
// `index` modulo `count`. Chosen by angle, not by projection number, so that every scan of a set keeps the same
// angles in a subset. view_step_deg > 0 (the main scan's recorded_angle_step) and slot_origin_deg (the main
// scan's first angle): the bins are its exposure slots (nearest_angle_bins), the same for every scan, so that a subset keeps every count-th exposure also where a turn that is not a whole number
// of steps makes the recorded angles slip by a bin against the grid; by nearest angle alone, the encoder's jitter
// about the half-bin point there leaves gaps of 1 to 23 exposures instead of `count` (a band of streaks at one angle).
std::vector<int32_t> angle_subset(const std::vector<double>& angles_deg, int n_grid, double phase, int count, int index, double view_step_deg = 0,
                                  double slot_origin_deg = std::numeric_limits<double>::quiet_NaN());

}  // namespace vc_tomography
