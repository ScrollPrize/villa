#pragma once
// A mosaic reconstructed as one slice by full-field filtered backprojection (whole-canvas FBP).
//
// A mosaic is helical scans of one sample at several places on the rotation stage (tiles): the rotation axis falls
// on the same detector column in every tile, and each tile records the rays within a detector's width of its own
// axis. A tile reconstructed alone (tile_reconstructor, reconstruction.hpp) ramp-filters rows that are cut at the
// frame's edges with sample on either side. Here the tiles' rows are first joined:
//
//   the canvas       the slice of the whole mosaic, (2 half + 1) pixels a side, the anchor tile's rotation axis at
//                    its middle pixel `half`: pixel (row, col) = (half + Y, half + X)
//   a tile's place   its rotation axis passes through the canvas at (X, Y) = (ax, ay): with the joint geometry
//                    model's place d of the sample on the rotation stage (geometry_calibration.hpp), (ax, ay) =
//                    (-d[0], d[1]) in pixels of the frames read
//   one sinogram     at the angle a (the exact backprojector's: u = X cos a + Y sin a + rot_center) the tile's
//                    column c records the canvas column  c - rot_center_tile + half + ax cos a + ay sin a.
//                    Every tile's rows of the slice (the -log values and their measured weights, as its own pipeline
//                    grids them: detector map, rows' timing, projection filters) are delayed by the fraction of that
//                    offset exactly (shift_rows) and added, value times weight and weight, into one sinogram as wide as
//                    the canvas. A ray recorded from the other side (a + pi, mirrored about the axis) is the same
//                    ray: the two halves of the turn are folded onto each other. Dividing by the summed weights gives
//                    the weighted mean of every recording of every ray; a ray that no tile recorded takes the
//                    nearest recorded value of its row.
//   levels           the tiles' -log values differ by a level each (flat-field and beam drift between tiles
//                    recorded hours apart): one additive level per tile and slice, the anchor's 0, by least squares
//                    over the rays two tiles both recorded at one angle.
//   one FBP          the sinogram's rows are whole, so one ramp filter (with the ramp's window, sino.hpp) and one exact
//                    backprojection (kernels.hpp) of half the turn give the slice in attenuation per cm. No row is
//                    cut inside the sample.
//
// The folded blend described above takes each bin's weighted mean angle. With rebin_angles, each tile is rebinned for its
// column fan at fixed canvas column. Uniform grids use the first tile's phase and fold the two halves.
// Measured mode completes and backprojects each native direction. The default exposure mode mixes the ordinary
// and travel-weighted fine frequency bands on that grid for each coverage disc, then crossfades overlapping discs.
// All modes use horizontal rays and fixed tile poses.
//
//   a reference      a scan of the whole sample at a coarser pixel (CanvasReference), recorded in the same session,
//                    gives the rays no tile recorded. The slice is linear in the sinogram: with the reference's rays
//                    mapped to the tiles' values everywhere, and the tiles' rays where they are, the error of the slice
//                    inside the tiles is the reconstruction of the mapping's error on the rays no tile recorded, which
//                    the nearest recorded value (above) makes as large as the sample is there. The reference's rows are
//                    gathered on the canvas' rays (reference_rows: its two recordings of a ray, by its weights) and enter
//                    the weighted mean as one more source, at a small share of a tile's weight: a tile's rays stay the
//                    tile's, its weight's fall at the ends of its rows crosses over to the reference, and a ray no tile
//                    recorded is the reference's. What relates the two scans is solved with the levels, over the rays a
//                    tile and the reference both recorded, by least squares in one system with the tiles' comparisons:
//                      tile's value + tile's level = gain (h - air) + curve (h - air)^2,   h the reference's value
//                    one gain and one curve for the pair of scans (two beams, two detectors), one level per tile. `air`
//                    is what the reference reads on rays that miss the sample (the outer end of its rows): with it the
//                    levels are absolute, air reads 0 in every tile and beyond the reference's field. The sinogram is as
//                    wide as the reference's field reaches; the canvas (the slice) stays what the tiles reach.
//                    The reference's own fan is taken where its rows are read: a column's ray is a parallel beam's at
//                    its frame's angle less the column's fan, at the column's distance from the reference's axis.
//                    Where the reference stands against the tiles (its axis on the canvas, its pixel over theirs, its
//                    height) is measured from the same rays: it is where that relation leaves the least residual
//                    (compare_reference and ReferenceStep; MosaicReconstruction::measure_reference from frames).
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "vc_tomography/common.hpp"
#include "vc_tomography/pipeline.hpp"

namespace vc_tomography {

// ---------------------------------------------------------------- kernels
// tile_rows: out_w[r, c] = w[r, c] gain[c], out_s[r, c] = s[r, c] out_w[r, c] (0 where the weight is not above 0);
//            s, w: (n_rows, n); out_s, out_w: (n_rows, stride), stride >= n (shift_row_stride(n) for shift_rows)
// place_rows: canvas[r, first[r] + c] += scale x rows[r, c] for c < n, where that column lies in [0, width);
//            nonneg: values not above 0 add nothing (weights after a band-limited shift). rows: (n_rows, stride),
//            canvas: (n_rows, width)
// fold_opposite: S (n_rows, width), n_rows even, the rows over one full turn and the axis at (width - 1) / 2: S[r, j]
//            and S[r + n_rows / 2, width - 1 - j], the two recordings of one ray, both become their sum
// reference_rows: out_s[r, j], out_w[r, j] (n_rows, width): the reference's rows s, w (n_ref, n; values and weights, the
//            rows one turn) on the canvas' rays: the ray of canvas column j at row r lies u = (j - centre[r]) per_pixel
//            columns from the reference's axis, recorded at column rot_center + u of the fractional row `direct` and at
//            rot_center - u of `opposite`; each bilinear; to out_w is added `part` times the sum of the weights met (each
//            times the fall over `taper` columns at the ends of the reference's rows), to out_s that of weight times value.
//            With `fan` (per column of the reference, [rad], or null): the ray a column records is a parallel beam's
//            at its row's angle less the column's fan, so the rows read are fan[column] x fan_rows further on
//            (fan_rows: rows per radian, signed as the reference turns)
// place_reference: sums[i] += share w (gain h + curve h^2), weights[i] += share w, with w = ref_w[i] > 0 and
//            h = ref_s[i] / w - air
// One turn of measured row centre angles, sorted in output-bin units, with periodic
// neighbours at either end. lower[b] brackets integer bin b. fan[c] is the signed
// shift in input bins needed to reach the target ray direction, modulo one turn.
struct CanvasView { double bin; int row; };
struct CanvasRebin {
    const CanvasView* views;
    const int* lower;
    const double* fan;
    const double* measured;
};
// Geometry of a native view and of a detector column for the single angular gather.
struct CanvasPose { int first; double fraction, projection, tangent; };
struct CanvasFan { double bins, cos_minus_one, sin_angle; };
struct CanvasTarget { int first; double fraction, bin; };
// Opposite-side stencil at the mirrored canvas column, and the native view's
// full-turn quadrature relative to the existing half-turn ramp scale.
struct CanvasOpposite {
    int row[6];
    float coefficient[6], fraction, quadrature;
    bool lanczos;
};
struct CanvasGather {
    const CanvasView* views;
    const int* lower;
    const CanvasPose* poses;
    const CanvasFan* fan;
    const CanvasTarget* targets;
    bool lanczos;
};
// Source rows and column offsets for two-pass interpolation at fixed canvas column.
struct CanvasBracket {
    int lo, hi, dx_lo, dx_hi;
    float fraction;
};
// Footprint in absolute canvas coordinates. fade is the width of its inner cosine taper.
struct CanvasDisc { double x, y, radius, fade; };
// A canvas row in a reference's rows: the fractional row of its turn that holds the row's angle (direct) and the angle
// half a turn on (opposite), and the canvas column its rotation axis falls on at that angle.
struct ReferenceView { double direct, opposite, centre; };
namespace cpu {
void place_exposure(const float* signal, const float* weight, const std::int32_t* first, const float* quality, float level,
                    int rows, int n, int stride, float* sums, float* support, int width);
void blend_region(const CanvasDisc* discs, int count, int focus, SliceRoi region, SliceRoi output,
                  const float* image, float* result);
void complete_views(const CanvasOpposite* plan, const float* sums, const float* weights, int rows, int width, float* out, float* support);
void pad_measured(const CanvasOpposite* plan, const float* sino, int rows, int width, int padded, int split, float* out);
void gather_rows(CanvasGather grid, const float* s, const float* w, int rows, int n, int stride, float* out_s, float* out_w);
void rebin_placed_rows(const CanvasBracket* brackets, const float* s, const float* w, int n_rows, int n, int stride, float* out_s, float* out_w);
void rebin_tile_rows(CanvasRebin grid, const float* s, const float* w, const float* gain, int n_rows, int n, int stride, float* out_s, float* out_w);
void tile_rows(const float* s, const float* w, const float* gain, int n_rows, int n, int stride, float* out_s, float* out_w);
void place_rows(const float* rows, const std::int32_t* first, float scale, bool nonneg, int n_rows, int n, int stride, float* canvas, int width);
void fold_opposite(float* S, int n_rows, int width);
void reference_rows(const ReferenceView* views, const float* s, const float* w, const float* fan, double fan_rows, int n_ref, int n, double rot_center, double per_pixel, int taper,
                    int n_rows, int width, float part, float* out_s, float* out_w);
void place_reference(const float* ref_s, const float* ref_w, float air, float gain, float curve, float share, std::size_t count, float* sums, float* weights);
}  // namespace cpu
#ifdef VC_TOMOGRAPHY_WITH_CUDA
namespace cuda {
// Sorted, disjoint half-open gaps outside the coverage discs, by row.
struct CanvasGap { int lo, hi; };
void clear_canvas_gaps(float* out, int rows, int cols, const CanvasGap* gaps, std::size_t stride);
void place_exposure(const float* signal, const float* weight, const std::int32_t* first, const float* quality, float level,
                    int rows, int n, int stride, float* sums, float* support, int width, void* stream = nullptr);
void blend_region(const CanvasDisc* discs, int count, int focus, SliceRoi region, SliceRoi output,
                  const float* image, float* result, void* stream = nullptr);
void complete_views(const CanvasOpposite* plan, const float* sums, const float* weights, int rows, int width, float* out, float* support, void* stream = nullptr);
void pad_measured(const CanvasOpposite* plan, const float* sino, int rows, int width, int padded, int split, float* out, void* stream = nullptr);
void gather_rows(CanvasGather grid, const float* s, const float* w, int rows, int n, int stride, float* out_s, float* out_w, void* stream = nullptr);
void rebin_placed_rows(const CanvasBracket* brackets, const float* s, const float* w, int n_rows, int n, int stride, float* out_s, float* out_w, void* stream = nullptr);
void rebin_tile_rows(CanvasRebin grid, const float* s, const float* w, const float* gain, int n_rows, int n, int stride, float* out_s, float* out_w, void* stream = nullptr);
void tile_rows(const float* s, const float* w, const float* gain, int n_rows, int n, int stride, float* out_s, float* out_w, void* stream = nullptr);
void place_rows(const float* rows, const std::int32_t* first, float scale, bool nonneg, int n_rows, int n, int stride, float* canvas, int width,
                void* stream = nullptr);
void fold_opposite(float* S, int n_rows, int width, void* stream = nullptr);
void reference_rows(const ReferenceView* views, const float* s, const float* w, const float* fan, double fan_rows, int n_ref, int n, double rot_center, double per_pixel, int taper,
                    int n_rows, int width, float part, float* out_s, float* out_w, void* stream = nullptr);
void place_reference(const float* ref_s, const float* ref_w, float air, float gain, float curve, float share, std::size_t count, float* sums, float* weights, void* stream = nullptr);
}  // namespace cuda
#endif

// ---------------------------------------------------------------- the canvas
struct CanvasTile {
    double rot_center = 0;   // the column of the tile's rows its rotation axis falls on
    double ax = 0, ay = 0;   // where that axis passes through the canvas, from its middle [px]
    int cols = 0;            // the columns of the tile's rows
    std::vector<float> fan;  // calibrated fan angle [rad] for each column, or empty for parallel rays
    double exposure_gate_rad = 0;  // angle swept during one exposure; zero when unknown
};
// A scan of the whole sample at a coarser pixel, whose rays complete the tiles' (see the head of this file).
struct CanvasReference {
    int cols = 0;            // the columns of its rows (0: no reference)
    int n_angles = 0;        // its rows: the bins of one turn
    double rot_center = 0;   // the column of its rows its rotation axis falls on
    double ax = 0, ay = 0;   // where that axis passes through the canvas, from its middle [canvas px]
    double pixel_ratio = 1;  // its pixel over the canvas' (1 or more)
    int taper = 0;           // columns at either end of its rows over which its weight falls to nothing
    double share = 0.01;     // its weight in the canvas' weighted mean, of a tile's
    bool curve = true;       // the relation's second-order term (false: a gain alone)
    double air = std::numeric_limits<double>::quiet_NaN();   // what it reads on rays that miss the sample (NaN: measured, per slice)
    double slack = 0;        // how far its rows' reach may still grow (move_reference) [canvas px]: the sinogram is that much wider
    std::vector<float> fan;  // calibrated fan angle [rad] for each of its columns, as a tile's, or empty for parallel rays
};
struct CanvasConfig {
    Device device = Device::CPU;
    int n_angles = 0;        // the rows of every tile's sinogram: the bins of one turn (even)
    int half = 0;            // half field in detector pixels (0: what the tiles reach)
    double pixel_size_m = 0;
    // Pixel-driven backprojection and the ramp's window, as in ReconConfig.
    // MosaicCanvas also accepts "fourier4" and "fourier6". These grid
    // the filtered rows in frequency space and ignore bp_oversample.
    // Append "_roi" to recenter the Fourier grid on the requested rectangle.
    // The smaller grid changes the interpolation error near its boundaries.
    std::string bp_interp = "bspline3";
    int bp_oversample = 2;
    std::string ramp_filter_name = "ramlak";
    std::vector<float> ramp_filter_par;
    // columns at either end of a tile's rows over which its weight falls to nothing (raised cosine): the ends of a
    // frame hold what a filter of the projections (a phase filter) made of the cut
    int taper = 0;
    bool levels = true;      // one additive level per tile and slice from the rays two tiles share (false: none)
    bool quadratic_overlap = true;  // local residuals for exposure-weighted mosaics without a reference
    int level_step = 25;     // every level_step-th angle is compared
    float mend_threshold = 1e-4f;   // as ReconConfig::mend_threshold, of the canvas' summed weights
    int anchor = 0;          // the tile whose level is 0
    bool rebin_angles = true;  // interpolate onto a common physical angle grid
    std::string rebin_kernel = "exposure";  // two_pass, linear, lanczos3, measured or exposure
    double exposure_fade = 600;  // coverage-disc taper in canvas pixels
    CanvasReference reference;   // cols 0: none. Measured and exposure modes.
    // Disable only for an unmasked estimate, e.g. before reprojecting
    // material that extends outside the tiles' fully covered discs.
    bool clip_to_tiles = true;
    // Optional multiplier of the configured ramp response, sampled uniformly
    // from DC to the detector Nyquist frequency. Empty preserves the ramp.
    std::vector<float> ramp_gain;
    // Fourier output pitch in metres. Zero keeps the detector pitch. A finer
    // grid samples the same filtered rows directly, centered on the axis.
    // Tile geometry, half and exposure_fade stay in detector pixels.
    double output_pixel_size_m = 0;
};
// What relates a reference's values to the tiles' in a slice: tile + level = gain (h - air) + curve (h - air)^2.
// residual: the rms of what the solve leaves on the rays compared; rays: how many
struct CanvasRelation {
    double air = 0, gain = 0, curve = 0, residual = 0;
    std::size_t rays = 0;
};
// What the rays compared say of where the reference stands: the Gauss-Newton step of its place, and of its pixel
// ratio, that lessens the relation's residual with the tiles' levels and the relation held. Its rows lie along the
// canvas' columns at ax cos a + ay sin a from the middle; a ratio larger by the relative step e moves a column at x
// from its axis by e x.
struct ReferenceStep {
    bool with_ratio = true;   // in: whether the ratio is an unknown of the step
    double ax = 0, ay = 0;    // out [canvas px]
    double ratio = 0;         // out, relative
};
// On request: completed sinogram and support (n_angles, width), width = MosaicCanvas::sinogram_size(); filtered rows and
// their backprojection angles (n_angles in measured and exposure modes, n_angles/2 after folding). Exposure reports the ordinary full-field rows.
struct CanvasDebug {
    std::vector<float> sino, weights, filtered, angles;
    double opposite_only_fraction = 0;  // fraction of supported samples supplied only by the other side
};

class MosaicCanvas {
  public:
    MosaicCanvas(CanvasConfig config, std::vector<CanvasTile> tiles);
    ~MosaicCanvas();
    int size() const;        // pixels a side
    int tile_columns() const;     // input columns, common to all tiles
    int sinogram_size() const;   // columns at detector pitch, including any wider reference
    bool exposure_weighted() const;  // true when the requested mode has gates for all tiles
    int half() const;        // index of the rotation axis in output pixels
    const CanvasConfig& config() const;
    // a chunk of n_slices slices: empty sums
    void begin(int n_slices);
    // Optional geometry prepass for measured mode. Supply one vector per tile before add.
    // Without a prepass, the first added tile supplies the target directions.
    void add_view_angles(int y, const float* angles);
    // Tile `tile`'s rows of slice y of the chunk: (n_angles, cols) -log values and their measured weights (0: not
    // recorded), in the memory of the canvas' device, and the angle of every row (host; the exact backprojector's).
    void add(int tile, int y, const float* rows, const float* weights, const float* angles);
    // The reference's rows of slice y: (reference.n_angles, reference.cols) -log values and their measured weights, in
    // the memory of the canvas' device, and the angle of every row (host). After the slice's view angles are known
    // (add_view_angles, or its first tile). part: a slice between two heights of the reference takes the rows of
    // both, each by its part; a slice's parts add up to 1.
    void add_reference(int y, const float* rows, const float* weights, const float* angles, double part = 1.0);
    // slice y of the chunk -> out (y1 - y0, x1 - x0) (host), 0 outside the tiles' discs; roi null: the whole canvas.
    // Once a slice is asked for, nothing more is added to it.
    void slice(int y, float* out, const SliceRoi* roi = nullptr, CanvasDebug* debug = nullptr);
    // Same slice directly into a contiguous (height, width) array on the
    // canvas device. The output is borrowed only for this call.
    void slice_into(int y, float* out, std::size_t count, const SliceRoi* roi = nullptr);
    // of slice y, once made: every tile's level, and the largest difference of a tile's angle of a bin from the
    // angle the bin is backprojected at [bins]
    const std::vector<double>& levels(int y) const;
    double angle_spread(int y) const;
    const CanvasRelation& relation(int y) const;   // of slice y, once made, with a reference
    // Measuring where the reference stands, before a slice is made. clear_reference: its rows of slice y are
    // forgotten (the tiles' stay), to add them again from another height or place. move_reference: its place and
    // pixel ratio, while no slice holds rows of it; its rows may not reach beyond what the canvas was made for
    // (CanvasReference::slack). compare_reference: what relates it to the tiles in slice y as it stands (its rows
    // added whole), and with `step` the step of its place that lessens the residual.
    void clear_reference(int y);
    void move_reference(double ax, double ay, double pixel_ratio);
    CanvasRelation compare_reference(int y, ReferenceStep* step = nullptr);

    struct Impl;

  private:
    std::unique_ptr<Impl> impl_;
};

// ---------------------------------------------------------------- a mosaic from its frames
// A scan of the whole sample on another detector at a coarser pixel, recorded in the same session, that gives the rays
// no tile recorded (CanvasReference; the head of this file). It is read through its own geometry calibration and its
// own pipeline, under the mosaic's parameters (the same projection filters).
struct MosaicReference {
    std::string geometry;      // its geometry calibration (vc_tomography_calibration geometry's file, as text); empty: no reference
    std::string projections;   // the folder of its scan folder, as MosaicReconstruction's `projections`
    std::string scan;          // its name in that calibration's layout (empty: its anchor)
    // Where it stands against the mosaic. What is not given here (NaN) is taken from the mosaic's calibration where
    // that holds this reference's ("reference", as MosaicReconstruction::calibration_with_reference writes it), else
    // from the records, which do not measure it:
    // where its rotation axis passes through the canvas [px of the mosaic's frames] (records: the two scans' motors
    // under the mosaic's orientation, calibration::geometry_calibration::motor_displacement, good to tens of pixels);
    double ax = std::numeric_limits<double>::quiet_NaN(), ay = std::numeric_limits<double>::quiet_NaN();
    // its pixel over the mosaic's (records: the two calibrations' pixel sizes);
    double pixel_ratio = std::numeric_limits<double>::quiet_NaN();
    // its heights against the mosaic's [um of the stage's travel]: with z = (slice + row_origin) pixel / (1 +
    // axial_scale) in each (a slice is a row the sample travels, and the calibration's axial_scale says how many of
    // those a row of the record is; the mosaic's is its anchor's), z_reference = z_mosaic + height_um (records: the
    // two detectors' middle rows see one height, the difference of (rows - 1) / 2 pixel / (1 + axial_scale); how the
    // two detectors stand against each other is in no record).
    double height_um = std::numeric_limits<double>::quiet_NaN();
    double slack = 0;          // CanvasReference::slack: what measure_reference may move its place by [px of the mosaic's frames]
    int taper = 64;            // CanvasReference::taper, in its columns
    double share = 0.01;
    bool curve = true;
    double air = std::numeric_limits<double>::quiet_NaN();
};
// How MosaicReconstruction::measure_reference searches, and what it finds at one slice of the mosaic.
struct ReferenceSearch {
    int rows = 24;         // heights tried either side of where the reference starts [its rows]
    bool ratio = true;     // whether its pixel ratio is measured with its place
    int iterations = 30;   // steps of its place at one height, at most
};
struct ReferenceMeasurement {
    int slice = 0;                      // of the mosaic
    double ax = 0, ay = 0, pixel_ratio = 1, height_um = 0;   // as MosaicReference has them
    double reference_slice = 0;         // the reference's slice at the mosaic's (fractional)
    CanvasRelation at_start, relation;  // at the measured height: at the place it started from, and at the place measured
    std::vector<int> heights;           // the reference's slices compared whole in the first search, in order
    std::vector<double> residuals;      // and the relation's residual with each
    int iterations = 0;                 // steps of the place taken
    bool converged = false;             // the height and the place stopped moving
};
struct MosaicOptions {
    Device device = Device::CUDA;
    // reconstruction parameters over the defaults (as tile_reconstructor's): filters, backprojector=fbp(...) with
    // its interpolation, oversampling and ramp window, z_interp, x_interp. rebin_angles takes beam_divergence.
    std::string params = "{}";
    int reduce = 0;                 // 1, 2, 3: frames read at a half, a quarter, an eighth
    int bin = 1;                    // b > 1 (reduce 0): frames read in bins of b x b stored pixels (TileOptions::bin)
    std::string projection_store;   // STORE.zarr: every tile's frames (and darks and flats where its files are not on disk) from its group
    std::string cache_dir;          // the tiles' reduced darks and flats are kept there
    int taper = 0;                  // CanvasConfig::taper in stored pixels, zero disables detector taper
    bool levels = true;
    // every tile's reconstructor kept between chunks (faster: no tile is set up twice; each holds its share of the
    // device, which at full resolution is more than a device has for many tiles); false: one tile's at a time
    bool keep_tiles = false;
    std::function<void(const std::string&)> log;
    bool rebin_angles = true;
    std::string rebin_kernel = "exposure";
    MosaicReference reference;      // measured and exposure kernels, frames at full resolution (reduce 0, bin 1)
    std::string tile_family;        // with empty geometry_text, calibrate <family>_T<ring>-<position> together in cache_dir
};
struct MosaicTile {
    std::string name, master;
    double ax = 0, ay = 0, height = 0, rot_center = 0;   // canvas place and axis [px of the frames read]; height [stored rows]
    std::pair<int, int> doable{0, 0};
    double exposure_gate_rad = 0;
};

// --set KEY=VALUE items of a mosaic as its options (the tools'): the blend's are tile_taper=N, tile_levels=true|false,
// tile_rebin=true|false|linear|lanczos3|measured|exposure; a reference's are reference=FILE (its geometry
// calibration), reference_projections=DIR, reference_scan=NAME, reference_taper=N; geometry=... is passed over; the
// rest are every tile's pipeline's (parse_settings), in `params`.
MosaicOptions mosaic_settings(const std::vector<std::string>& items);

// The mosaic of a joint geometry calibration of its tiles (vc_tomography_calibration geometry's file, "model":
// "joint"): every scan of it with its place d and height against the anchor (parameters.scans[k].d, .height: what
// the step's solve of the tiles against each other gives, solve_tiles; a file that leaves every place at nothing is
// refused). The masters are the
// calibration's, or those of the same folders under `projections` (a calibration may name them elsewhere).
class MosaicReconstruction {
  public:
    MosaicReconstruction(const std::string& projections, const std::string& geometry_text, MosaicOptions options);
    ~MosaicReconstruction();
    std::pair<int, int> doable() const;    // slices [lo, hi) every tile can give; slice h is the same height of the sample in all
    int size() const;                      // canvas pixels a side
    int max_chunk() const;                 // maximum number of slices to group with the current working set
    double pixel_size_m() const;           // of a canvas pixel
    const std::vector<MosaicTile>& tiles() const;
    std::string info_json() const;         // doable, size, half, n_angles, pixel_size_m, reduce, row_origin, tiles, parameters
    // slices h_lo .. h_hi - 1 -> out (h_hi - h_lo, y1 - y0, x1 - x0); debug: one entry per slice
    void reconstruct(int h_lo, int h_hi, float* out, const SliceRoi* roi = nullptr, std::vector<CanvasDebug>* debug = nullptr);
    // of the last chunk, per slice: every tile's level; the angles' spread [bins]
    const std::vector<std::vector<double>>& levels() const;
    const std::vector<double>& angle_spread() const;
    const std::vector<CanvasRelation>& relations() const;   // with a reference: what relates it to the tiles, per slice
    // With a reference: where it stands against the mosaic, measured at the mosaic's slice h from the tiles' rows and
    // its own. The measure is the relation's residual (CanvasRelation::residual) over the rays a tile and the
    // reference both recorded, the tiles' levels and the relation solved anew at every height and place tried:
    //   its height   the reference's whole slices either side of where it starts are compared one by one; the least
    //                of a parabola through the squared residual at the lowest and its two neighbours;
    //   its place    (and pixel ratio) Gauss-Newton steps (ReferenceStep) at that height, a step kept when the
    //                residual falls and halved when not, until it moves less than 0.01 px;
    // and the two again until the height stays within 0.05 of its rows. This reconstruction is left as it was:
    // write what was found into the calibration (calibration_with_reference) and open the mosaic with that.
    ReferenceMeasurement measure_reference(int h, const ReferenceSearch& search = {});
    // The mosaic's calibration (text) with the reference's place as "reference": the scan it is of, the mean of the
    // measurements (ax, ay, pixel_ratio, height_um), and each of them under "slices".
    std::string calibration_with_reference(const std::vector<ReferenceMeasurement>& measured) const;

    struct Impl;

  private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace vc_tomography
