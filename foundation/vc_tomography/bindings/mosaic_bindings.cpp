// nanobind bindings of the whole-canvas reconstruction of a mosaic (vc_tomography/mosaic.hpp)
#include <nanobind/stl/array.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "../src/common/staged.hpp"
#include "conversions.hpp"
#include "device_arrays.hpp"
#include "vc_tomography/mosaic.hpp"

namespace nb = nanobind;
using namespace nb::literals;
using namespace vc_tomography;
using namespace vc_tomography::py;

namespace {

using InputRows = nb::ndarray<const float, nb::ndim<2>, nb::c_contig>;
using OutputSlice = nb::ndarray<float, nb::ndim<2>, nb::c_contig>;
using Rows = nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Angles = nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

std::optional<SliceRoi> roi_of(const std::optional<std::array<int, 4>>& roi) {
    if (!roi) return std::nullopt;
    return SliceRoi{(*roi)[0], (*roi)[1], (*roi)[2], (*roi)[3]};   // (x0, x1, y0, y1)
}

std::vector<std::size_t> slice_shape(const MosaicCanvas& c, const std::optional<SliceRoi>& roi) {
    const int size = c.size();
    const auto r = roi.value_or(SliceRoi{0, size, 0, size});
    require(0 <= r.x0 && r.x0 < r.x1 && r.x1 <= size && 0 <= r.y0 && r.y0 < r.y1 && r.y1 <= size,
            "mosaic canvas: the region is not inside the canvas");
    return {std::size_t(r.y1-r.y0), std::size_t(r.x1-r.x0)};
}

nb::dict debug_dict(const CanvasDebug& d, std::size_t n_angles, std::size_t width) {
    nb::dict out;
    out["sino"] = to_numpy(d.sino, {n_angles, width});
    out["weights"] = to_numpy(d.weights, {n_angles, width});
    out["filtered"] = to_numpy(d.filtered, {d.angles.size(), width});
    if (d.angles.size() == n_angles) out["opposite_only_fraction"] = d.opposite_only_fraction;
    out["angles"] = to_numpy(d.angles);
    return out;
}

}  // namespace

void bind_mosaic(nb::module_& m) {
    nb::class_<MosaicCanvas>(m, "MosaicCanvas",
                             "A mosaic's tiles in full-width filtered backprojection (vc_tomography::MosaicCanvas, vc_tomography/mosaic.hpp):\n"
                             "tiles: (rot_center, ax, ay, cols) of each, the axis' column in its rows and where the axis passes through the canvas.\n"
                             "bp_interp='fourier4' or 'fourier6' selects approximate parallel Fourier gridding of the filtered rows. "
                             "These options ignore bp_oversample and use a full canvas FFT even for a crop. "
                             "Use 'fourier4_roi' or 'fourier6_roi' for a smaller, recentered transform with different gridding error. "
                             "For Fourier modes, output_pixel_size_m selects a finer grid. The input half and all tile coordinates "
                             "remain in detector pixels. size, half on the returned object and slice ROIs use output pixels. "
                             "Optional ramp_gain multiplies the ramp by a table of gains from DC to detector Nyquist.")
        .def("__init__",
             [](MosaicCanvas* self, int n_angles, const std::vector<std::array<double, 4>>& tiles, double pixel_size_m, const std::string& device, int half, int taper, bool levels,
                int level_step, const std::string& bp_interp, int bp_oversample, const std::string& ramp_filter_name, const std::vector<float>& ramp_filter_par, int anchor, bool rebin_angles, const std::vector<std::vector<float>>& fans, const std::string& rebin_kernel, const std::vector<double>& exposure_gates, double exposure_fade, const nb::object& reference, bool quadratic_overlap, bool clip_to_tiles,
                const std::vector<float>& ramp_gain, double output_pixel_size_m) {
                 CanvasConfig c;
                 c.device = parse_device(device);
                 c.quadratic_overlap = quadratic_overlap;
                 c.clip_to_tiles = clip_to_tiles;
                 c.ramp_gain = ramp_gain;
                 c.output_pixel_size_m = output_pixel_size_m;
                 c.n_angles = n_angles, c.half = half, c.pixel_size_m = pixel_size_m, c.taper = taper, c.levels = levels, c.level_step = level_step;
                 c.bp_interp = bp_interp, c.bp_oversample = bp_oversample, c.ramp_filter_name = ramp_filter_name, c.ramp_filter_par = ramp_filter_par, c.anchor = anchor;
                 std::vector<CanvasTile> t;
                 c.rebin_angles = rebin_angles;
                 c.rebin_kernel = rebin_kernel;
                 c.exposure_fade = exposure_fade;
                 if (!reference.is_none()) {
                     const nb::dict r = nb::cast<nb::dict>(reference);
                     CanvasReference& f = c.reference;
                     for (auto [key, value] : r) {
                         const std::string k = nb::cast<std::string>(key);
                         if (k == "cols") f.cols = nb::cast<int>(value);
                         else if (k == "n_angles") f.n_angles = nb::cast<int>(value);
                         else if (k == "rot_center") f.rot_center = nb::cast<double>(value);
                         else if (k == "ax") f.ax = nb::cast<double>(value);
                         else if (k == "ay") f.ay = nb::cast<double>(value);
                         else if (k == "pixel_ratio") f.pixel_ratio = nb::cast<double>(value);
                         else if (k == "taper") f.taper = nb::cast<int>(value);
                         else if (k == "share") f.share = nb::cast<double>(value);
                         else if (k == "curve") f.curve = nb::cast<bool>(value);
                         else if (k == "air") f.air = nb::cast<double>(value);
                         else if (k == "slack") f.slack = nb::cast<double>(value);
                         else if (k == "fan") f.fan = nb::cast<std::vector<float>>(value);
                         else require(false, "reference: cols, n_angles, rot_center, ax, ay, pixel_ratio, taper, share, curve, air, slack, fan");
                     }
                     require(f.cols > 0, "reference: cols and n_angles of its rows");
                 }
                 require(exposure_gates.empty() || exposure_gates.size() == tiles.size(), "expected one exposure gate in radians per tile");
                 require(fans.empty() || fans.size() == tiles.size(), "expected one fan table per tile");
                 for (std::size_t i = 0; i < tiles.size(); ++i) {
                     const auto& v = tiles[i];
                     t.push_back(CanvasTile{v[0], v[1], v[2], static_cast<int>(v[3]), fans.empty() ? std::vector<float>{} : fans[i],
                                            exposure_gates.empty() ? 0.0 : exposure_gates[i]});
                 }
                 new (self) MosaicCanvas(c, std::move(t));
             },
             "n_angles"_a, "tiles"_a, "pixel_size_m"_a, "device"_a = "cpu", "half"_a = 0, "taper"_a = 0, "levels"_a = true, "level_step"_a = 25, "bp_interp"_a = "bspline3",
             "bp_oversample"_a = 2, "ramp_filter_name"_a = "ramlak", "ramp_filter_par"_a = std::vector<float>{}, "anchor"_a = 0, "rebin_angles"_a = true, "fans"_a = std::vector<std::vector<float>>{}, "rebin_kernel"_a = "exposure", "exposure_gates"_a = std::vector<double>{}, "exposure_fade"_a = 600., "reference"_a = nb::none(), "quadratic_overlap"_a = true, "clip_to_tiles"_a = true,
             "ramp_gain"_a = std::vector<float>{}, "output_pixel_size_m"_a = 0.)
        .def_prop_ro("size", &MosaicCanvas::size, "pixels a side")
        .def_prop_ro("exposure_weighted", &MosaicCanvas::exposure_weighted)
        .def_prop_ro("half", &MosaicCanvas::half, "the middle pixel: the anchor's rotation axis")
        .def("begin", &MosaicCanvas::begin, "n_slices"_a, "a chunk of n_slices slices: empty sums")
        .def("add_view_angles", [](MosaicCanvas& c, int y, Angles a) {
                 require(a.shape(0) == static_cast<std::size_t>(c.config().n_angles), "expected one angle per view");
                 c.add_view_angles(y, a.data());
             }, "y"_a, "angles"_a)
        .def("add",
             [](MosaicCanvas& c, int tile, int y, InputRows rows, InputRows weights, Angles angles) {
                 const std::size_t n = rows.size();
                 require(weights.shape(0) == rows.shape(0) && weights.shape(1) == rows.shape(1), "add: rows and weights of one shape");
                 require(static_cast<int>(rows.shape(0)) == c.config().n_angles && angles.shape(0) == rows.shape(0), "add: a row and an angle per angle of the turn");
                 require(rows.shape(1) == std::size_t(c.tile_columns()), "add: wrong number of tile columns");
                 require(same_device(rows, weights), "add: rows and weights must be on the same device");
                 nb::gil_scoped_release nogil;
                 const auto device = location(rows);
                 if (device == Device::CPU) {
                     staged(c.config().device, [&](const float* r, const float* w) { c.add(tile, y, r, w, angles.data()); },
                            to_device(rows.data(), n), to_device(weights.data(), n));
                 } else {
                     require(device == c.config().device, "add: CUDA rows require a CUDA canvas");
                     c.add(tile, y, rows.data(), weights.data(), angles.data());
                     finish_device(device);
                 }
             },
             "tile"_a, "y"_a, "rows"_a, "weights"_a, "angles"_a,
             "tile's rows of slice y: (n_angles, cols) -log values, their measured weights, and the angle of every row [rad] (u = x cos a + y sin a + rot_center)")
        .def("add_reference",
             [](MosaicCanvas& c, int y, Rows rows, Rows weights, Angles angles, double part) {
                 const std::size_t n = rows.size();
                 const CanvasReference& f = c.config().reference;
                 require(f.cols > 0, "add_reference: the canvas has no reference");
                 require(weights.shape(0) == rows.shape(0) && weights.shape(1) == rows.shape(1), "add_reference: rows and weights of one shape");
                 require(static_cast<int>(rows.shape(0)) == f.n_angles && static_cast<int>(rows.shape(1)) == f.cols && angles.shape(0) == rows.shape(0),
                         "add_reference: (reference n_angles, reference cols) rows and an angle per row");
                 nb::gil_scoped_release nogil;
                 staged(c.config().device, [&](const float* r, const float* w) { c.add_reference(y, r, w, angles.data(), part); }, to_device(rows.data(), n), to_device(weights.data(), n));
             },
             "y"_a, "rows"_a, "weights"_a, "angles"_a, "part"_a = 1.0,
             "the reference's rows of slice y (after the slice's view angles or its first tile): -log values, their measured weights, the angle of every row [rad]; "
             "part: of a slice between two of its heights, the part this height has (a slice's parts add up to 1)")
        .def("clear_reference", &MosaicCanvas::clear_reference, "y"_a, "forget the reference's rows of slice y (the tiles' stay)")
        .def("move_reference", &MosaicCanvas::move_reference, "ax"_a, "ay"_a, "pixel_ratio"_a,
             "the reference's place and pixel ratio, while no slice holds rows of it; within the reference's `slack` of what the canvas was made with")
        .def("compare_reference",
             [](MosaicCanvas& c, int y, bool step, bool ratio) {
                 ReferenceStep s;
                 s.with_ratio = ratio;
                 CanvasRelation r;
                 {
                     nb::gil_scoped_release nogil;
                     r = c.compare_reference(y, step ? &s : nullptr);
                 }
                 nb::dict out;
                 out["air"] = r.air, out["gain"] = r.gain, out["curve"] = r.curve, out["residual"] = r.residual, out["rays"] = r.rays;
                 if (step) out["step"] = nb::make_tuple(s.ax, s.ay, s.ratio);
                 return out;
             },
             "y"_a, "step"_a = false, "ratio"_a = true,
             "what relates the reference to the tiles in slice y as it stands, before the slice is made; step: also the Gauss-Newton step (ax, ay [px], ratio "
             "[relative]) of its place that lessens the residual (ratio False: of ax and ay alone)")
        .def("relation",
             [](const MosaicCanvas& c, int y) {
                 const CanvasRelation& r = c.relation(y);
                 nb::dict out;
                 out["air"] = r.air, out["gain"] = r.gain, out["curve"] = r.curve, out["residual"] = r.residual, out["rays"] = r.rays;
                 return out;
             },
             "y"_a, "what relates the reference's values to the tiles' in slice y (once made): tile + level = gain (h - air) + curve (h - air)^2")
        .def_prop_ro("sinogram_size", &MosaicCanvas::sinogram_size, "columns at detector pitch, including any wider reference")
        .def("slice",
             [](MosaicCanvas& c, int y, std::optional<std::array<int, 4>> roi, bool debug) -> nb::object {
                 const std::optional<SliceRoi> r = roi_of(roi);
                 auto out = new_array(slice_shape(c, r));
                 CanvasDebug d;
                 {
                     nb::gil_scoped_release nogil;
                     c.slice(y, data(out), r ? &*r : nullptr, debug ? &d : nullptr);
                 }
                 if (!debug) return nb::cast(out);
                 nb::dict got = debug_dict(d, static_cast<std::size_t>(c.config().n_angles), static_cast<std::size_t>(c.sinogram_size()));
                 got["slice"] = out;
                 return got;
             },
             "y"_a, "roi"_a = nb::none(), "debug"_a = false,
             "slice y of the chunk -> (y1 - y0, x1 - x0) float32 [1 / cm], roi = (x0, x1, y0, y1); debug: a dict with the slice, the sinogram as filtered, its weights, "
             "the ordinary filtered rows and their angles")
        .def("slice_into",
             [](MosaicCanvas& c, int y, OutputSlice out, std::optional<std::array<int, 4>> roi) {
                 const auto r = roi_of(roi);
                 const auto dims = slice_shape(c, r);
                 require(out.shape(0) == dims[0] && out.shape(1) == dims[1], "slice_into: wrong output shape");
                 nb::gil_scoped_release nogil;
                 require(location(out) == c.config().device, "slice_into: output must be on the canvas device");
                 c.slice_into(y, out.data(), out.size(), r ? &*r : nullptr);
                 finish_device(c.config().device);
             }, "y"_a, "out"_a.noconvert(), "roi"_a = nb::none(),
             "Write slice y directly to a contiguous (height, width) float32 array on the canvas device.")
        .def("levels", [](const MosaicCanvas& c, int y) { return c.levels(y); }, "y"_a, "every tile's level in slice y (once made)")
        .def("angle_spread", &MosaicCanvas::angle_spread, "y"_a, "the largest difference of a tile's angle from the angle its bin is backprojected at [bins]");

    nb::class_<MosaicReconstruction>(m, "MosaicReconstruction",
                                     "A mosaic reconstructed as one slice by full-width filtered backprojection, from its frames and a joint geometry calibration that holds\n"
                                     "its tiles' places (vc_tomography::MosaicReconstruction, vc_tomography/mosaic.hpp).")
        .def("__init__",
             [](MosaicReconstruction* self, const std::string& projections, const std::string& geometry, const std::string& device, const std::string& params, int reduce,
                const std::string& projection_store, const std::string& cache_dir, int taper, bool levels, bool keep_tiles, std::optional<std::function<void(const std::string&)>> log, bool rebin_angles, const std::string& rebin_kernel,
                int bin, const nb::object& reference, const std::string& tile_family) {
                 MosaicOptions o;
                 o.tile_family = tile_family;
                 o.bin = bin;
                 if (!reference.is_none()) {
                     MosaicReference& f = o.reference;
                     for (auto [key, value] : nb::cast<nb::dict>(reference)) {
                         const std::string k = nb::cast<std::string>(key);
                         if (k == "geometry") f.geometry = nb::cast<std::string>(value);
                         else if (k == "projections") f.projections = nb::cast<std::string>(value);
                         else if (k == "scan") f.scan = nb::cast<std::string>(value);
                         else if (k == "ax") f.ax = nb::cast<double>(value);
                         else if (k == "ay") f.ay = nb::cast<double>(value);
                         else if (k == "height_um") f.height_um = nb::cast<double>(value);
                         else if (k == "pixel_ratio") f.pixel_ratio = nb::cast<double>(value);
                         else if (k == "slack") f.slack = nb::cast<double>(value);
                         else if (k == "taper") f.taper = nb::cast<int>(value);
                         else if (k == "share") f.share = nb::cast<double>(value);
                         else if (k == "curve") f.curve = nb::cast<bool>(value);
                         else if (k == "air") f.air = nb::cast<double>(value);
                         else require(false, "reference: geometry, projections, scan, ax, ay, pixel_ratio, height_um, slack, taper, share, curve, air");
                     }
                     require(!f.geometry.empty(), "reference: its geometry calibration (text)");
                 }
                 o.device = parse_device(device);
                 o.params = params, o.reduce = reduce, o.projection_store = projection_store, o.cache_dir = cache_dir, o.taper = taper, o.levels = levels, o.keep_tiles = keep_tiles;
                 o.log = python_log(log);
                 o.rebin_angles = rebin_angles;
                 o.rebin_kernel = rebin_kernel;
                 nb::gil_scoped_release nogil;
                 new (self) MosaicReconstruction(projections, geometry, std::move(o));
             },
             "projections"_a, "geometry"_a, "device"_a = "cuda", "params"_a = "{}", "reduce"_a = 0, "projection_store"_a = "", "cache_dir"_a = "", "taper"_a = MosaicOptions{}.taper, "levels"_a = true,
             "keep_tiles"_a = false, "log"_a = nb::none(), "rebin_angles"_a = true, "rebin_kernel"_a = "exposure", "bin"_a = 1, "reference"_a = nb::none(), "tile_family"_a = "",
             "bin b > 1 (reduce 0): every tile's frames read in bins of b x b stored pixels, their mean")
        .def_prop_ro("doable", &MosaicReconstruction::doable, "slices [lo, hi) every tile can give")
        .def_prop_ro("max_chunk", &MosaicReconstruction::max_chunk)
        .def_prop_ro("size", &MosaicReconstruction::size, "canvas pixels a side")
        .def_prop_ro("pixel_size_m", &MosaicReconstruction::pixel_size_m)
        .def("info", &MosaicReconstruction::info_json, "doable, size, half, n_angles, pixel_size_m, reduce, bin, row_origin, tiles and what every tile's pipeline is given, as JSON text")
        .def_prop_ro("levels", [](const MosaicReconstruction& r) { return r.levels(); }, "of the last chunk, per slice: every tile's level")
        .def_prop_ro("angle_spread", [](const MosaicReconstruction& r) { return r.angle_spread(); }, "of the last chunk, per slice [bins]")
        .def("measure_reference",
             [](MosaicReconstruction& r, const std::vector<int>& slices, int rows, bool ratio, int iterations) {
                 ReferenceSearch search;
                 search.rows = rows, search.ratio = ratio, search.iterations = iterations;
                 std::vector<ReferenceMeasurement> measured;
                 std::string calibration;
                 {
                     nb::gil_scoped_release nogil;
                     for (int h : slices) measured.push_back(r.measure_reference(h, search));
                     calibration = r.calibration_with_reference(measured);
                 }
                 const auto relation = [](const CanvasRelation& q) {
                     nb::dict d;
                     d["air"] = q.air, d["gain"] = q.gain, d["curve"] = q.curve, d["residual"] = q.residual, d["rays"] = q.rays;
                     return d;
                 };
                 nb::list each;
                 for (const ReferenceMeasurement& m : measured) {
                     nb::dict d;
                     d["slice"] = m.slice, d["ax"] = m.ax, d["ay"] = m.ay, d["pixel_ratio"] = m.pixel_ratio, d["height_um"] = m.height_um, d["reference_slice"] = m.reference_slice;
                     d["at_start"] = relation(m.at_start), d["relation"] = relation(m.relation);
                     d["heights"] = m.heights, d["residuals"] = m.residuals, d["iterations"] = m.iterations, d["converged"] = m.converged;
                     each.append(d);
                 }
                 nb::dict out;
                 out["slices"] = each, out["calibration"] = calibration;
                 return out;
             },
             "slices"_a, "rows"_a = 24, "ratio"_a = true, "iterations"_a = 30,
             "with a reference: where it stands against the mosaic (its place ax, ay, its pixel_ratio, its height_um), measured at each of the mosaic's slices given "
             "from the relation's residual over the rays a tile and it both recorded (MosaicReconstruction::measure_reference). rows: heights of the reference tried "
             "either side of where it starts; ratio False: its pixel ratio is not measured. Returns `slices` (one measurement each) and `calibration`: the mosaic's "
             "calibration text with the mean written into it as \"reference\". The reconstruction itself is left as it was.")
        .def_prop_ro("relations",
                     [](const MosaicReconstruction& r) {
                         nb::list out;
                         for (const CanvasRelation& q : r.relations()) {
                             nb::dict d;
                             d["air"] = q.air, d["gain"] = q.gain, d["curve"] = q.curve, d["residual"] = q.residual, d["rays"] = q.rays;
                             out.append(d);
                         }
                         return out;
                     },
                     "with a reference, of the last chunk, per slice: tile + level = gain (h - air) + curve (h - air)^2, the residual's rms and the rays compared")
        .def("reconstruct",
             [](MosaicReconstruction& r, int h_lo, int h_hi, std::optional<std::array<int, 4>> roi, bool debug) -> nb::object {
                 require(h_hi > h_lo, "reconstruct: h_hi > h_lo");
                 const std::optional<SliceRoi> box = roi_of(roi);
                 const std::size_t n = static_cast<std::size_t>(h_hi - h_lo), ny = box ? box->y1 - box->y0 : r.size(), nx = box ? box->x1 - box->x0 : r.size();
                 auto out = new_array({n, ny, nx});
                 std::vector<CanvasDebug> d;
                 {
                     nb::gil_scoped_release nogil;
                     r.reconstruct(h_lo, h_hi, data(out), box ? &*box : nullptr, debug ? &d : nullptr);
                 }
                 if (!debug) return nb::cast(out);
                 const std::string info = r.info_json();
                 const std::size_t n_angles = nb::cast<std::size_t>(json_loads(info)["n_angles"]), width = nb::cast<std::size_t>(json_loads(info)["sinogram_size"]);
                 nb::list per_slice;
                 for (const CanvasDebug& s : d) per_slice.append(debug_dict(s, n_angles, width));
                 nb::dict got;
                 got["slices"] = out;
                 got["debug"] = per_slice;
                 return got;
             },
             "h_lo"_a, "h_hi"_a, "roi"_a = nb::none(), "debug"_a = false,
             "slices h_lo .. h_hi - 1 -> (n, y1 - y0, x1 - x0) float32 [1 / cm]; debug: dict(slices, debug: per slice the sinogram as filtered, its weights, the filtered rows, the angles)");
}
