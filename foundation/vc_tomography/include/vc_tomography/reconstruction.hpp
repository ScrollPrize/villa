#pragma once
// The reconstruction of an extended-field-of-view helical acquisition from its raw folders: the scan with the
// rotation axis in its field and one or more scans moved sideways beside it, merged (vc_tomography_reconstruct;
// Python vc_tomography.recon.HelicalRecon binds it): the scans (calibration/scan.hpp), the geometry calibration (given,
// cached or made: calibration/geometry_calibration.hpp), the intensity calibration in the frame it merges the scans
// in (calibration/intensity.hpp), every projection's terms (geometry.hpp), and a SliceReconstructor of the
// parameters (pipeline.hpp), with the slices' addressing and the provenance of everything that defines the result.
//
// Parameters (--set KEY=VALUE; a JSON object, keys in a fixed order):
//   mode                 "corrected" (default): attenuation in cm^-1, periodic opposite-view rebalance, ramp padding
//                        reflected about the true axis, mending over the merged columns the scans cover, the fixed
//                        unit-DC Paganin kernel; no projection filters by default.
//                        "legacy_reference": the reference workflow's conventions (Night Rail BM18 / nabu-helical /
//                        nabuxx) with every other parameter pinned to its values (legacy_reference_parameters());
//                        changing a pinned one is an error. It takes the merged frame alone of the geometry
//                        calibration: one rotation axis and one vector, with the recorded angles and heights.
//   filters              projection filter chain ("paganin(delta_beta=1000)+unsharp(sigma=1.2,coeff=4)", JSON, or
//                        "none"); TYPE[.k].param=VALUE changes one value of it (TYPE[k]: the k-th filter of the type)
//   backprojector        fbp(interp=, oversample=, filter_name=, filter_par=) (default) | ghbp | sirt(...) | mlem(...)
//                        | gridrec(...) | python(fn=...) (Python only). sirt and mlem start from init=constant |
//                        gridrec | fbp (the pipeline's exact FBP of the slice; init_divergence=on: with the beam's
//                        divergence): tomo.hpp
//   geometry             "" (default): geometry.json in the cache directory, made there by the geometry calibration
//                        on first use or when it is other scans' | the path of one made before
//   row_time_us          override the measured time of a stored row, microseconds (signed, 0 disables correction)
//   sharpness_weighting  "auto" (default: the intensity calibration's blur field, none if nothing significant) |
//                        "off" | "a11:a12:a21:a22:c1:c2"
//   exposure_arc         0 (default) | "auto" (the scan's recorded fraction) | a fraction
//                        Measured views use nonperiodic differences at each slice's angular spacings.
//   beam_divergence      true (default) | false. The geometry calibration states the beam's divergence where the
//                        record gives the source's distance (its layout's fan). With it the exact backprojector
//                        (fbp) follows the diverging rays in the slice (ReconConfig::fan_per_column): scans at
//                        different places across the beam are turned against each other by the fan between them,
//                        and a point nearer the source is read further from the axis. false, a calibration
//                        without a fan, another backprojector, mode legacy_reference: a parallel beam
//                        (info["fan_per_column"] tells what is in use)
//   angle_subset         "" | "I/N": subset I of N interleaved subsets of the projections
//   angle_bin            1 (default) | integer B >= 2: average groups of B temporally adjacent projections into one angular bin
//   noise_split          "" | "scale=S,seed=N,gain=G,floor=F[,smooth=SHARE:SPACING[+SHARE:SPACING]]": the frames with S times their own noise's size added,
//                        the same numbers for one seed; runs with S = a and S = -1 / a have independent noise
//                        (ReconConfig::noise_split_scale)
//   only_scan            "" (default: every scan, merged) | "main" | "companion" (the second scan) | "companion2", ..
//                        | the kind a scan's name ends in ("HA", "TA", "TA2", ..): that scan's projections alone, at
//                        the poses the geometry calibration gives them, on a slice grid centred on the rotation
//                        axis as that scan's columns hold it (2 x axis + 1 across unless grid_size says otherwise).
//                        Two scans reconstructed apart show where a calibration puts them against each other.
//   sld                  "" | a scintillator light diffusion model (sld_params)
//   and the reconstructor's own (ReconConfig): margin, n_grid, angular_tolerance_steps, luminosity_repartition,
//   mend_threshold, log_clip_min, log_clip_max, block_angles, grid_size (0: 2 x axis rounded to even, + 1),
//   ghbp_legs, ghbp_reduction_steps, clip_outer_circle, axis_source_meters, x_interp, z_interp, angle_interp,
//   sharp_f, sharp_band.
#include <array>
#include <functional>
#include <optional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "vc_tomography/calibration/geometry_calibration.hpp"
#include "vc_tomography/calibration/intensity.hpp"
#include "vc_tomography/calibration/scan.hpp"
#include "vc_tomography/filters.hpp"
#include "vc_tomography/geometry.hpp"
#include "vc_tomography/pipeline.hpp"
#include "vc_tomography/sld.hpp"

namespace vc_tomography {

struct Json;

// ---------------------------------------------------------------- parameters

// The default parameters (mode "corrected"), as a JSON object's text
std::string default_parameters();
// The parameters mode legacy_reference pins (all but mode and the calibration's), as a JSON object's text
std::string legacy_reference_parameters();
// What names the calibration rather than the reconstruction: kept by every mode ("geometry", "row_time_us")
const std::vector<std::string>& calibration_keys();
// The conventions of a mode (provenance), as a JSON object's text
std::string mode_conventions(const std::string& mode);
// The uint8 window of the reference workflow, in the units of `mode` (cm^-1 for corrected: twice the reference's)
std::array<double, 2> display_window(const std::string& mode);

// A filter chain from its text ("paganin(delta_beta=1000)+unsharp(sigma=1.2,coeff=4)", a JSON list, "" or "none"),
// as a JSON list of {"type": ..., "name": value} (values: whole numbers, reals or text, as parse_value reads them)
std::string parse_filter_chain(const std::string& text);
// A chain (JSON list text) changed by {"TYPE[.k].param": value, "filters": a whole chain} (JSON object text): a
// new value of the first filter of the type (TYPE[k]: the k-th); an error when the chain has no such filter
std::string override_filter_chain(const std::string& chain, const std::string& changes);
// A chain (JSON list text) as its text form, numbers in %g
std::string filter_chain_text(const std::string& chain);
// A chain (JSON list text, or its text form) as the reconstructor takes it
FilterChain filter_chain(const std::string& chain);
// "TYPE.param" or "TYPE[k].param" (or "filters"): a key of the filter chain
bool is_filter_key(const std::string& key);
// --set's reading of a value: a whole number, a real, or the text itself (JSON text of it)
std::string parse_value(const std::string& text);
// --set KEY=VALUE items as a JSON object of changes: values typed as the defaults' (booleans, whole numbers, reals,
// text); "filters" read as a chain, TYPE.param as parse_value
std::string parse_settings(const std::vector<std::string>& items);

// The parameters `params` (JSON object text) changed by `changes` (JSON object text): the rules of mode
// legacy_reference (pinned parameters; leaving it starts again from the defaults), filter keys applied to the chain,
// unknown and removed keys refused. Returns the new parameters' JSON text.
std::string update_parameters(const std::string& params, const std::string& changes);

// A scintillator light diffusion model: "" (none), "fraction=0.1,length=100[,bin=8,stride=10,outside=dark|lit]",
// "profile=bm18,fraction=0.06:0.03,length=40:200[,border_x=,border_y=,stride=]", "json=PATH" or a path (a Night
// Rail calibration: fraction and scale_l), or that as a JSON object (text). resolved: receives the model as the
// reconstructor's keys (sld_fraction, ... ; provenance).
SldParams sld_params(const std::string& spec, std::string* resolved = nullptr);

// "" -> (0, 1); "I/N" -> (I, N)
std::pair<int, int> parse_angle_subset(const std::string& spec);
// "" (none: scale 0) | "scale=S,seed=N,gain=G,floor=F" (ReconConfig::noise_split_*; seed 0 and floor 0 when left out)
struct NoiseSplit {
    double scale = 0, gain = 0, floor = 0;
    double smooth_share[2] = {0, 0}, smooth_spacing[2] = {0, 0};   // smooth=SHARE:SPACING[+SHARE:SPACING]
    double flat_frames = 0;                                        // flats=N
    std::uint32_t seed = 0;
};
NoiseSplit parse_noise_split(const std::string& spec);

// A backprojector spec (text or a JSON object's text) as the reconstructor's settings it names (a JSON object's
// text: backprojector, and bp_interp, bp_oversample, ramp_filter_name, ramp_filter_par, tomo_params or external_bp
// as the type takes them); unknown types and parameters are errors.
std::string backprojector_config(const std::string& spec);
// The same applied to a configuration. external: makes the backprojector
// of type "python" (its parameters as text); null: that type is refused.
using ExternalBackprojectorFactory = std::function<std::shared_ptr<ExternalBackprojector>(const FilterParams&)>;
void apply_backprojector(const std::string& spec, ReconConfig& cfg, const ExternalBackprojectorFactory& external = nullptr);

// ---------------------------------------------------------------- the reconstruction

struct SliceInfo {
    double fraction = 0;
    int view_height = 0;
    int nabu_index = 0;
    double height_mm = 0;
};

class Reconstruction {
  public:
    struct Options {
        std::string cache_dir;  // the calibration cache ("": none; then the geometry must be given)
        Device device = Device::CUDA;
        std::function<void(const std::string&)> log;
        bool progress = false;  // progress bars for the intensity calibration's reduction
        ExternalBackprojectorFactory external_backprojector;
        // A projection store (STORE.zarr of vc_tomography_projections_zarr or the downloader's --zarr) to read the frames,
        // darks and flats from at the level `reduce` (0: as stored; 1, 2, 3: at a half, a quarter, an eighth), which
        // it must hold; "": the detector's files beside the masters, as stored. Each scan's group of the store is
        // the one named as its dataset. The frames of a scan need not all be there: the reconstruction takes the
        // frames the geometry calibration was made on, and the heights that can be reconstructed follow from them.
        // The geometry calibration stays in stored pixels and is divided here; the slices are of the frames read
        // (their pixel 2^reduce times the stored one). Not with mode legacy_reference.
        std::string projection_store;
        int reduce = 0;
        // b > 1 (with reduce 0): the frames read in bins of b x b stored pixels, each the bins' mean (RawReader's bin:
        // a detector's mean binning done on reading), the darks and flats binned the same way and the weight map formed
        // on the binned grid. The geometry calibration stays in stored pixels and is taken to the binned grid here
        // (FrameGrid: a binned pixel sits at the middle of its bin); the slices are of the binned frames. No blur field
        // is measured (sharpness_weighting=auto resolves to off), no noise splitting, not with mode legacy_reference.
        int bin = 1;
        // The folders below `projections` to take the scans from (each searched as `projections` is, for the scans
        // it holds), when `projections` holds more than this acquisition: a beamline's RAW_DATA of one session,
        // say, with each scan in a folder of its own. Empty: all scans below `projections`. Folders of one scan each
        // give the scans' roles by their order, whatever the scans are named: the first the main scan (HA), then the
        // companions (TA, TA2, ..; calibration::given_companions). A folder of several: the family is found among all
        // the folders' scans by name and geometry, as without.
        std::vector<std::string> scans;
    };
    // projections: the folder holding the scans' folders (one scan, two, or more: the scan with the rotation axis in
    // its field and the scans moved sideways beside it), or, with options.scans, the folder holding the folders
    // named there; params: changes over the defaults (JSON object text)
    Reconstruction(const std::string& projections, const std::string& params, Options options);
    ~Reconstruction();

    // Change parameters (JSON object text): the reconstructor is made again; the calibration is kept unless the
    // geometry calibration named changes
    void set_parameters(const std::string& changes);
    std::string parameters() const;  // JSON object text

    const calibration::Scan& main() const;       // the scan with the rotation axis in its field
    const calibration::Scan& companion() const;  // the second scan
    const std::vector<calibration::Scan>& scans() const;  // all of them, the main scan first
    std::pair<std::size_t, std::size_t> frames(std::size_t scan) const;  // [first, end) of a scan's projections it is given
    int reduce() const;
    int bin() const;
    const calibration::IntensityCalibration& intensity() const;
    std::shared_ptr<SliceReconstructor> reconstructor() const;
    std::pair<int, int> doable() const;  // [lo, hi) view heights
    std::string mode() const;
    Device device() const;
    double rot_center() const;
    double rolling_shutter() const;       // the geometry calibration's row timing (0 in mode legacy_reference)
    // the beam's divergence handed to the reconstructor [rad per column of the frames read] (0: beam_divergence
    // false, a calibration without a fan, mode legacy_reference)
    double beam_divergence() const;
    double exposure_arc() const;          // the parameter resolved
    std::string sharpness_weighting() const;  // the parameter resolved: "a11:...:c2" or "" (off)
    std::string resolved_sld() const;     // the scintillator model as the reconstructor's keys (JSON object text)
    std::string info() const;             // the reconstructor's (JSON object text)

    // A fraction f of the doable view heights [lo, hi): h = hi - 1 - round_half_even(f (hi - lo)) (0 the bottom)
    SliceInfo slice_info(double fraction) const;
    // Everything that defines the reconstruction (JSON object text): mode and its conventions, the parameters
    // resolved, the calibrations, physics and the build
    std::string provenance() const;

    struct Impl;

  private:
    std::unique_ptr<Impl> impl_;
};

// (path, text) of the geometry calibration a reconstruction uses: `given` (a path) as it is; else geometry.json of
// cache_dir, made there by the geometry calibration step (`make`, by default calibration::geometry_calibration::
// calibrate_geometry, with row_time_us if not "") when it is not there or names other scans than `masters`.
// projection_store, reduce, bin: where and how the step reads the frames when it makes the file (its Options::projections,
// reduce, bin).
using GeometryMaker = std::function<std::string(const std::vector<std::string>& masters, const calibration::geometry_calibration::Options&)>;
std::pair<std::string, std::string> geometry_calibration_file(const std::string& given, const std::string& cache_dir, const std::vector<std::string>& masters,
                                                              const std::string& row_time_us, Device device,
                                                              const std::function<void(const std::string&)>& log = nullptr, const GeometryMaker& make = nullptr,
                                                              const std::string& projection_store = "", int reduce = 0, int bin = 1);

// ---------------------------------------------------------------- one tile of a mosaic
// A reconstructor of one tile alone: the detector map, the pose and the angle of every frame, the rows' timing, in the
// tile's own frame (the slice's centre is the tile's rotation axis, rounded to half a pixel of the reconstruction);
// only the helix frames on disk the description names are used. `description` is a geometry calibration of the
// tiles (vc_tomography_calibration geometry's file, "model": "joint"), of which `tile` names a scan as its layout does:
// the scan is then reconstructed under its own parameters, its place, height and rotation against the anchor left
// out (geometry::Calibration::own_poses), and the slice h holds the model's height z = h + row_origin of the sample
// as this scan holds it. The intensity side is the pair's: the scan's own darks and
// flats taken to the nominal ring current, a weight map from the flats with a taper at the detector's far edge and
// across the axis.
struct TileOptions {
    Device device = Device::CUDA;
    std::string params = "{}";        // over the defaults here: fbp, no filters, no sld (sharpness weighting auto, as a pair's)
    // the slices' numbering (rows; the same for tiles that are compared); none: from the record's height of the tile's
    // middle frame on disk
    std::optional<double> row_origin;
    std::function<void(std::vector<float>& weight, int rows, int cols)> weight;  // changes the weight map (stored pixels)
    double cache_gb = 0;              // decoded chunks the reader keeps
    const calibration::DarksFlats* reduced = nullptr;  // the scan's darks and flats as reduced before (none: reduced here)
    std::string cache_dir;            // the darks and flats kept there (reduced_darks_flats)
    // 1, 2 or 3: at a half, a quarter, an eighth, from the codestream's own lower resolutions (RawReader(reduce=)),
    // the darks and flats through the same low-pass (at_resolution) and the whole geometry divided by 2^reduce
    int reduce = 0;
    // b > 1 (with reduce 0): the frames read in bins of b x b (RawReader's bin), the darks and flats binned the same way
    // (binned_images), the weight map formed on the binned grid (no `weight` function then), the geometry taken to
    // the binned grid (FrameGrid)
    int bin = 1;
    // The tile's group of a projection store (STORE.zarr/<tile>, vc_tomography/projection_store.hpp): the helix frames
    // are read from its level `reduce` instead of the detector's files, which then need not be on disk. The values
    // are the OpenJPH decoder's, which differ from this reader's default decoder by at most one count. Darks and
    // flats are read from the detector's files where those are on disk; otherwise they are the store's float images
    // at the level (each flat taken to the nominal ring current), and the weight map is formed on that level's grid.
    std::string projections;
    std::function<void(const std::string&)> log;
    ExternalBackprojectorFactory external_backprojector;
    // Optional fixed phases passed into ReconConfig so MosaicReconstruction keeps every tile's subsetted angles and bins aligned.
    std::optional<double> angle_subset_phase;
    std::optional<double> angle_grid_phase;
    std::optional<double> angle_slot_origin;
    std::optional<double> angle_slot_step;
    std::optional<double> anchor_helix_start_deg;
};
struct TileReconstruction {
    std::shared_ptr<SliceReconstructor> reconstructor;
    double rot_center = 0;            // detector column of the rotation axis, in pixels of the frames read
    std::int64_t first_frame = 0, end_frame = 0;
    double helix_start_deg = 0;
    geometry::Terms terms;            // as given to the reconstructor (reduced)
    double row_origin = 0;            // stored rows
    calibration::DarksFlats reduced;  // the darks and flats at full resolution (to pass on to another call)
    int reduce = 0, bin = 1;
    calibration::Scan scan;
    std::string parameters;           // the parameters used (JSON object text)
};
TileReconstruction tile_reconstructor(const std::string& master, const std::string& description, const std::string& tile, const TileOptions& options);

// vc_tomography's source revision (git describe of the source tree it was built from, if it is a git checkout)
std::string build_revision();

}  // namespace vc_tomography
