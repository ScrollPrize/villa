// nanobind bindings of the intensity calibration's kernels (vc_tomography/calibration/intensity.hpp)
#include <nanobind/stl/function.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/array.h>

#include "fit_summary.hpp"
#include "vc_tomography/calibration/intensity.hpp"
#include "vc_tomography/calibration/transfer.hpp"
#include "vc_tomography/raw_reader.hpp"
#include "conversions.hpp"

namespace nb = nanobind;
using namespace nb::literals;
using namespace vc_tomography;
using namespace vc_tomography::py;

namespace {

template <class T>
using Arr = nb::ndarray<const T, nb::c_contig, nb::device::cpu>;

template <class T>
nb::ndarray<nb::numpy, T> gauss(Arr<T> a, int axis, double sigma, const std::string& mode, double truncate) {
    require(a.ndim() >= 1 && a.ndim() <= 3, "gaussian_filter1d: 1 to 3 dimensions");
    std::size_t d[3] = {1, 1, 1};
    const int nd = static_cast<int>(a.ndim());
    for (int i = 0; i < nd; ++i) d[3 - nd + i] = a.shape(i);
    if (axis < 0) axis += nd;
    require(axis >= 0 && axis < nd, "gaussian_filter1d: bad axis");
    std::vector<std::size_t> shape(nd);
    for (int i = 0; i < nd; ++i) shape[i] = a.shape(i);
    auto out = new_array_t<T>(shape);
    nb::gil_scoped_release nogil;
    calibration::gaussian_filter1d<T>(a.data(), static_cast<T*>(out.data()), d[0], d[1], d[2], axis + (3 - nd), sigma, mode,
                                truncate);
    return out;
}

using vc_tomography::py::json_loads;
using vc_tomography::py::python_log;
using vc_tomography::py::to_numpy_object;

using vc_tomography::py::darks_flats_tuple;


calibration::Scan scan_of(nb::handle h) { return nb::cast<calibration::Scan>(h); }

}  // namespace

void bind_intensity(nb::module_& m) {
    nb::class_<calibration::ScanPlacement>(m, "ScanPlacement",
                                           "Where a scan lies in the merged frame: its column 0 at merged column shift_x - x_readjustment, its rows "
                                           "z_readjustment rows from the first scan's (vc_tomography::calibration::ScanPlacement)")
        .def_ro("shift_x", &calibration::ScanPlacement::shift_x)
        .def_ro("x_readjustment", &calibration::ScanPlacement::x_readjustment)
        .def_ro("z_readjustment", &calibration::ScanPlacement::z_readjustment)
        .def("__repr__", [](const calibration::ScanPlacement& p) {
            return "ScanPlacement(shift_x=" + std::to_string(p.shift_x) + ", x_readjustment=" + std::to_string(p.x_readjustment) +
                   ", z_readjustment=" + std::to_string(p.z_readjustment) + ")";
        });
    using IC = calibration::IntensityCalibration;
    nb::class_<IC>(m, "IntensityCalibration",
                   "The intensity calibration of the scans of an acquisition (a pair, or more scans moved sideways) in their merged frame "
                   "(vc_tomography::calibration::calibrate_intensity)")
        .def_ro("main", &IC::main)
        .def_ro("companion", &IC::companion)
        .def_ro("scans", &IC::scans, "every scan's name, the main scan first")
        .def_prop_ro("vectors", [](const IC& c) {
            nb::list v;
            for (const auto& x : c.vectors) v.append(nb::make_tuple(x[0], x[1]));
            return v;
        })
        .def_ro("rows", &IC::rows)
        .def_ro("cols", &IC::cols)
        .def_ro("projection_store", &IC::projection_store)
        .def_ro("reduce", &IC::reduce)
        .def_ro("bin", &IC::bin)
        .def_ro("cor_main_detector", &IC::cor_main_detector)
        .def_prop_ro("vector", [](const IC& c) { return nb::make_tuple(c.vector[0], c.vector[1]); })
        .def_ro("rot_center", &IC::rot_center)
        .def_ro("merged_width", &IC::merged_width)
        .def_prop_ro("lit_rows", [](const IC& c) { return nb::make_tuple(c.lit[0], c.lit[1]); }, "The rows the beam lights in every scan, (first, end): the weights are cropped to them.")
        .def_prop_ro("placement", [](const IC& c) {
            nb::dict d;
            for (std::size_t k = 0; k < c.scans.size(); ++k) d[nb::str(c.scans[k].c_str())] = nb::cast(c.placement[k]);
            return d;
        })
        .def_prop_ro("apodisation", [](const IC& c) {
            nb::dict d;
            for (std::size_t k = 0; k < c.scans.size(); ++k) d[nb::str(c.scans[k].c_str())] = nb::make_tuple(c.apodisation[k][0], c.apodisation[k][1]);
            return d;
        })
        .def_prop_ro("estimated_cor_from_motor_pix", [](const IC& c) {
            nb::dict d;
            for (std::size_t k = 0; k < c.scans.size(); ++k) d[nb::str(c.scans[k].c_str())] = c.estimated_cor_from_motor_pix[k];
            return d;
        })
        .def_prop_ro("detector_blur_field", [](const IC& c) { return c.detector_blur.field; })
        .def_prop_ro("details", [](const IC& c) -> nb::object {
            nb::object d = json_loads(c.json());
            return d["details"];
        })
        .def_ro("fingerprint", &IC::fingerprint)
        .def_ro("version", &IC::version)
        .def("to_json", &IC::json, "calibration.json: everything but the arrays")
        .def(
            "arrays",
            [](const IC& c) {
                const std::size_t r = static_cast<std::size_t>(c.rows), k = static_cast<std::size_t>(c.cols);
                nb::dict d;
                d["weight_map"] = to_numpy_object(c.weight_map, {r, k});
                for (std::size_t s = 0; s < c.scans.size(); ++s) {  // main, companion, companion2, ..
                    const std::string tag = s == 0 ? "main" : s == 1 ? "companion" : "companion" + std::to_string(s);
                    d[nb::str((tag + "_dark").c_str())] = to_numpy_object(c.reduced[s].dark, {r, k});
                    d[nb::str((tag + "_flats").c_str())] = to_numpy_object(c.reduced[s].flats, {c.reduced[s].series(), r, k});
                    d[nb::str((tag + "_weight").c_str())] = to_numpy_object(c.weight[s], {r, k});
                }
                return d;
            },
            "the darks and flats reduced, the weight map and each scan's weights (the weight map times its apodisation): main_*, companion_*, "
            "companion2_*, ..");

    m.def(
        "calibrate_intensity",
        [](const nb::list& scans, double cor_main_detector, const std::vector<std::array<double, 2>>& vectors, const std::string& cache_dir,
           std::optional<std::function<void(const std::string&)>> log, bool progress, const std::string& projection_store, int reduce,
           double axis_first_scan, const std::vector<std::array<double, 2>>& measured, double quantum, int bin) {
            std::vector<calibration::Scan> held;
            for (nb::handle s : scans) held.push_back(scan_of(s));
            std::vector<const calibration::Scan*> all;
            for (const calibration::Scan& s : held) all.push_back(&s);
            geometry::MergedLayout layout;
            layout.cor_main_detector = cor_main_detector;
            layout.vectors = vectors;
            if (!vectors.empty()) layout.vector = vectors[0];
            // (what geometry's merged_layout measured, recorded in the calibration's file)
            layout.axis_first_scan = axis_first_scan, layout.measured = measured, layout.quantum = quantum;
            if (!measured.empty()) layout.axis_second_scan = measured[0][0], layout.second_scan_rows = measured[0][1];
            const auto say = python_log(log);
            nb::gil_scoped_release nogil;
            return calibration::calibrate_intensity(all, layout, cache_dir, say, progress, projection_store, reduce, bin);
        },
        "scans"_a, "cor_main_detector"_a, "vectors"_a, "cache_dir"_a = "", "log"_a = nb::none(), "progress"_a = false, "projection_store"_a = "", "reduce"_a = 0,
        "axis_first_scan"_a = 0.0, "measured"_a = std::vector<std::array<double, 2>>(), "quantum"_a = 0.0, "bin"_a = 1,
        "The intensity calibration of any number of scans (the main scan first) in the merged frame of one axis (in the main scan's columns) and a "
        "vector (rows, columns) to every scan after the first: scans beside the main scan on one side of it, and scans at the columns of one of "
        "those at another height (a grid). (vc_tomography::calibration::calibrate_intensity)");
    m.def(
        "lit_rows",
        [](nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> image, double share) {
            const std::array<int, 2> lit = calibration::lit_rows(image.data(), static_cast<int>(image.shape(0)), static_cast<int>(image.shape(1)), share);
            return nb::make_tuple(lit[0], lit[1]);
        },
        "flat_less_dark"_a, "share"_a = calibration::kLitShare,
        "The rows the beam lights, (first, end): around the brightest row of a flat less its dark, the rows whose mean reaches `share` of it. "
        "(vc_tomography::calibration::lit_rows)");
    m.def(
        "reduce_darks_flats",
        [](nb::handle scan, std::optional<std::function<void(std::size_t)>> progress, std::size_t last_flats) {
            const calibration::Scan s = scan_of(scan);
            std::function<void(std::size_t)> p = vc_tomography::py::py_callback(progress);
            calibration::DarksFlats d;
            {
                nb::gil_scoped_release nogil;
                d = calibration::reduce_darks_flats(s, p, last_flats);
            }
            return darks_flats_tuple(d);
        },
        "scan"_a, "progress"_a = nb::none(), "last_flats"_a = 0,
        "(dark (rows, cols), flats (series, rows, cols)) of a scan exactly as nx2etf stores them (vc_tomography::calibration::reduce_darks_flats)");
    m.def(
        "reduced_darks_flats",
        [](nb::handle scan, const std::string& cache_dir, std::optional<std::function<void(const std::string&)>> log) {
            const calibration::Scan s = scan_of(scan);
            const auto say = python_log(log);
            calibration::DarksFlats d;
            {
                nb::gil_scoped_release nogil;
                d = calibration::reduced_darks_flats(s, cache_dir, say);
            }
            return darks_flats_tuple(d);
        },
        "scan"_a, "cache_dir"_a = "", "log"_a = nb::none(),
        "reduce_darks_flats(scan), kept in cache_dir as darks_flats_<scan>.bin (vc_tomography::calibration::reduced_darks_flats)");
    m.def(
        "keep_darks_flats",
        [](nb::handle scan, const std::string& cache_dir, nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> dark,
           nb::ndarray<const float, nb::ndim<3>, nb::c_contig, nb::device::cpu> flats) {
            const calibration::Scan s = scan_of(scan);
            if (flats.shape(1) != dark.shape(0) || flats.shape(2) != dark.shape(1)) throw Error("keep_darks_flats: the flats are not of the dark's shape");
            calibration::DarksFlats d;
            d.rows = static_cast<int>(dark.shape(0)), d.cols = static_cast<int>(dark.shape(1));
            d.dark.assign(dark.data(), dark.data() + dark.size());
            d.flats.assign(flats.data(), flats.data() + flats.size());
            calibration::keep_darks_flats(s, cache_dir, d);
        },
        "scan"_a, "cache_dir"_a, "dark"_a, "flats"_a,
        "Darks and flats reduced elsewhere as reduce_darks_flats reduces them (ESRF's ETF dark.h5, flats.h5) kept in cache_dir as "
        "reduced_darks_flats keeps the scan's own (vc_tomography::calibration::keep_darks_flats)");
    m.def(
        "placement_from_vectors",
        [](const std::vector<std::array<double, 2>>& vectors, int cols) {
            const calibration::MergedPlacement p = calibration::placement_from_vectors(vectors, cols);
            nb::list scans;
            for (const auto& s : p.scans) scans.append(nb::cast(s));
            return nb::make_tuple(scans, p.width, p.anchor);
        },
        "vectors"_a, "cols"_a,
        "the same of any number of scans, each after the first at its (rows, columns) from it: (placements, merged width, anchor) "
        "(vc_tomography::calibration::placement_from_vectors)");
    m.def(
        "acquisition_fingerprint", [](nb::handle main, nb::handle companion) { return calibration::acquisition_fingerprint(scan_of(main), scan_of(companion)); },
        "main"_a, "companion"_a, "sha256 over what the calibration of a pair depends on (vc_tomography::calibration::acquisition_fingerprint)");
    m.def(
        "flat_noise_spectra",
        [](nb::handle scan, Arr<float> dark, int n_flats, int tile) {
            const calibration::Scan s = scan_of(scan);
            require(dark.ndim() == 2 && dark.shape(0) == static_cast<std::size_t>(s.rows) && dark.shape(1) == static_cast<std::size_t>(s.cols), "the dark is not a frame");
            calibration::FlatNoise f;
            {
                nb::gil_scoped_release nogil;
                f = calibration::flat_noise_spectra(s, dark.data(), n_flats, tile);
            }
            return nb::make_tuple(to_numpy_object(f.power, {f.ys.size(), f.xs.size(), static_cast<std::size_t>(tile), static_cast<std::size_t>(tile / 2 + 1)}), f.ys, f.xs,
                                  f.n_flats);
        },
        "scan"_a, "dark"_a, "n_flats"_a = 200, "tile"_a = calibration::kBlurTile,
        "Noise power spectra of the scan's first flat series on tiles -> (power, ys, xs, flats used) (vc_tomography::calibration::flat_noise_spectra)");
    m.def(
        "measure_detector_blur",
        [](nb::handle scan, Arr<float> dark, int n_flats, std::optional<std::function<void(const std::string&)>> log) -> nb::object {
            const calibration::Scan s = scan_of(scan);
            require(dark.ndim() == 2 && dark.shape(0) == static_cast<std::size_t>(s.rows) && dark.shape(1) == static_cast<std::size_t>(s.cols), "the dark is not a frame");
            const auto say = python_log(log);
            calibration::IntensityCalibration c;
            {
                nb::gil_scoped_release nogil;
                c.detector_blur = calibration::measure_detector_blur(s, dark.data(), n_flats, say);
            }
            nb::object d = json_loads(c.json());
            nb::object details = d["details"];
            return nb::object(details["detector_blur"]);
        },
        "scan"_a, "dark"_a, "n_flats"_a = 200, "log"_a = nb::none(),
        "The detector's blur field of a scan from the noise of its flats, as a dict (vc_tomography::calibration::measure_detector_blur)");
    m.attr("INTENSITY_CALIBRATION_VERSION") = calibration::kIntensityCalibrationVersion;
    m.attr("NOMINAL_CURRENT_A") = calibration::kNominalCurrentA;

    const auto curve = [](const calibration::TransferFit& fit) {
        auto d = fit_summary_dict(fit);
        d["x"] = nb::cast(fit.x); d["residual"] = nb::cast(fit.residual); d["rms"] = fit.rms;
        return d;
    };
    m.def("calibration_fit_transfer", [curve](const std::vector<double>& frequency, const std::vector<double>& gain) {
        calibration::TransferFit fit;
        { nb::gil_scoped_release release; fit = calibration::fit_transfer(frequency,gain); }
        return curve(fit);
    }, "frequency"_a, "gain"_a);
    m.def("calibration_fit_smear", [curve](const std::vector<double>& frequency, const std::vector<double>& ratio) {
        calibration::TransferFit fit;
        { nb::gil_scoped_release release; fit = calibration::fit_smear(frequency,ratio); }
        return curve(fit);
    }, "frequency"_a, "ratio"_a);
    m.def("calibration_transfer_model", &calibration::transfer_model, "parameters"_a, "frequency"_a);
    m.def(
        "mean_frames",
        [](RawReader& reader, IntIn file_index, IntIn frame_index, std::optional<Arr<float>> dark, std::optional<Arr<double>> control_A, double nominal_A,
           std::optional<std::function<void(std::size_t)>> progress) {
            const std::size_t n = file_index.shape(0);
            require(frame_index.shape(0) == n, "mean_frames: one file and one frame index per frame");
            const std::size_t rows = static_cast<std::size_t>(reader.rows()), cols = static_cast<std::size_t>(reader.cols());
            require(dark.has_value() == control_A.has_value(), "mean_frames: a dark and the ring current of every frame go together");
            if (dark) {
                require(dark->ndim() == 2 && dark->shape(0) == rows && dark->shape(1) == cols, "mean_frames: the dark is not a frame");
                require(control_A->ndim() == 1 && control_A->shape(0) == n, "mean_frames: one ring current per frame");
            }
            std::function<void(std::size_t)> report = vc_tomography::py::py_callback(progress);
            auto out = new_array_t<float>({rows, cols});
            std::vector<float> mean;
            {
                nb::gil_scoped_release nogil;
                mean = calibration::mean_frames(reader, file_index.data(), frame_index.data(), n, dark ? dark->data() : nullptr, control_A ? control_A->data() : nullptr, nominal_A,
                                          report);
            }
            std::copy(mean.begin(), mean.end(), static_cast<float*>(out.data()));
            return out;
        },
        "reader"_a, "file_index"_a, "frame_index"_a, "dark"_a = nb::none(), "control_A"_a = nb::none(), "nominal_A"_a = 0.0, "progress"_a = nb::none(),
        "The mean of frames as nx2etf reduces them (float32, added in order); with dark and control_A each frame F enters as\n"
        "dark + (F - dark) nominal_A / control_A. (vc_tomography::calibration::mean_frames)");
    m.def(
        "weight_map",
        [](const std::vector<Arr<float>>& stacks, double transition_width_vertical, double sigma, int crop_top, int crop_bottom) {
            require(!stacks.empty(), "weight_map: no flats");
            std::vector<const float*> flats;
            std::size_t rows = 0, cols = 0;
            for (const auto& st : stacks) {
                require(st.ndim() == 3, "weight_map: stacks of flats (n, rows, cols)");
                if (flats.empty()) rows = st.shape(1), cols = st.shape(2);
                require(st.shape(1) == rows && st.shape(2) == cols, "weight_map: the flats differ in shape");
                for (std::size_t k = 0; k < st.shape(0); ++k) flats.push_back(st.data() + k * rows * cols);
            }
            auto out = new_array_t<float>({rows, cols});
            const std::vector<float> w = calibration::weight_map(flats, static_cast<int>(rows), static_cast<int>(cols), transition_width_vertical, sigma, crop_top, crop_bottom);
            std::copy(w.begin(), w.end(), static_cast<float*>(out.data()));
            return out;
        },
        "flat_stacks"_a, "transition_width_vertical"_a = 15.0, "sigma"_a = 10.0, "crop_top"_a = 0, "crop_bottom"_a = 0,
        "prepare_weights_double: gaussian_filter(mean(all flats) / max, sigma) * vertical erf border. (vc_tomography::calibration::weight_map)");
    m.def(
        "check_occluded_flats",
        [](Arr<float> flats, std::optional<Arr<float>> dark, double min_ratio, double max_detail) {
            require(flats.ndim() == 3, "check_occluded_flats: flats (n, rows, cols), one mean image per series");
            const std::size_t n = flats.shape(0), rows = flats.shape(1), cols = flats.shape(2);
            if (dark) require(dark->ndim() == 2 && dark->shape(0) == rows && dark->shape(1) == cols, "check_occluded_flats: dark (rows, cols)");
            std::vector<const float*> ptrs(n);
            for (std::size_t k = 0; k < n; ++k) ptrs[k] = flats.data() + k * rows * cols;
            calibration::FlatCheck c;
            {
                nb::gil_scoped_release nogil;
                c = calibration::check_occluded_flats(ptrs, dark ? dark->data() : nullptr, static_cast<int>(rows), static_cast<int>(cols), min_ratio, max_detail);
            }
            nb::list occluded;
            for (const auto& o : c.occluded) {
                nb::dict d;
                d["index"] = o.index, d["p5"] = o.p5, d["p95"] = o.p95, d["detail"] = o.detail;
                occluded.append(d);
            }
            nb::dict out;
            out["reference"] = c.reference, out["occluded"] = occluded;
            return out;
        },
        "flats"_a, "dark"_a = nb::none(), "min_ratio"_a = 0.90, "max_detail"_a = calibration::kMaxFlatDetail,
        "The flat series occluded by the sample or its mount: {reference, occluded: [{index, p5, p95, detail}]} "
        "(vc_tomography::calibration::check_occluded_flats)");
    m.def(
        "flat_detail",
        [](Arr<float> flat, Arr<float> reference, std::optional<Arr<float>> dark) {
            require(flat.ndim() == 2 && reference.ndim() == 2 && flat.shape(0) == reference.shape(0) && flat.shape(1) == reference.shape(1),
                    "flat_detail: flat and reference (rows, cols)");
            if (dark) require(dark->ndim() == 2 && dark->shape(0) == flat.shape(0) && dark->shape(1) == flat.shape(1), "flat_detail: dark (rows, cols)");
            nb::gil_scoped_release nogil;
            return calibration::flat_detail(flat.data(), reference.data(), dark ? dark->data() : nullptr, static_cast<int>(flat.shape(0)), static_cast<int>(flat.shape(1)));
        },
        "flat"_a, "reference"_a, "dark"_a = nb::none(),
        "The fine detail of a flat series' mean against the reference's, as check_occluded_flats measures it (a fraction)");
    m.def(
        "apodisation_widths",
        [](int n_cols, double est_cor_main_offset, double companion_dx, double transition_width_horizontal, double transition_width_borders) {
            const calibration::ApodisationWidths w = calibration::apodisation_widths(n_cols, est_cor_main_offset, companion_dx, transition_width_horizontal, transition_width_borders);
            return nb::make_tuple(nb::make_tuple(w.main_left, w.main_right), nb::make_tuple(w.companion_left, w.companion_right));
        },
        "n_cols"_a, "est_cor_main_offset"_a, "companion_dx"_a, "transition_width_horizontal"_a = 1000.0, "transition_width_borders"_a = 50.0);
    m.def(
        "at_resolution",
        [](Arr<double> images, int reduce, int chunk_rows, bool reversible, int bit_depth) {
            require(images.ndim() == 3, "at_resolution: images (n, rows, cols)");
            int rows = 0, cols = 0;
            std::vector<float> r;
            {
                nb::gil_scoped_release nogil;
                r = calibration::at_resolution(images.data(), images.shape(0), static_cast<int>(images.shape(1)), static_cast<int>(images.shape(2)), reduce, chunk_rows, &rows, &cols, reversible, bit_depth);
            }
            auto out = new_array_t<float>({images.shape(0), static_cast<std::size_t>(rows), static_cast<std::size_t>(cols)});
            std::copy(r.begin(), r.end(), static_cast<float*>(out.data()));
            return out;
        },
        "images"_a, "reduce"_a, "chunk_rows"_a, "reversible"_a = false, "bit_depth"_a = 16,
        "Detector images on the grid of RawReader(reduce=) for frames stored as JPEG 2000. (vc_tomography::calibration::at_resolution)");
    m.def(
        "binned_images",
        [](nb::ndarray<const float, nb::ndim<3>, nb::c_contig, nb::device::cpu> images, int bin) {
            int rows = 0, cols = 0;
            std::vector<float> r;
            {
                nb::gil_scoped_release nogil;
                r = calibration::binned_images(images.data(), images.shape(0), static_cast<int>(images.shape(1)), static_cast<int>(images.shape(2)), bin, &rows, &cols);
            }
            auto out = new_array_t<float>({images.shape(0), static_cast<std::size_t>(rows), static_cast<std::size_t>(cols)});
            std::copy(r.begin(), r.end(), static_cast<float*>(out.data()));
            return out;
        },
        "images"_a, "bin"_a,
        "Detector images (n, rows, cols) float32 on the grid of RawReader(bin=): the mean of every bin of bin x bin, unrounded. "
        "(vc_tomography::calibration::binned_images)");
    m.def("gaussian_filter1d", &gauss<float>, "a"_a, "axis"_a, "sigma"_a, "mode"_a = "reflect", "truncate"_a = 4.0,
          "scipy.ndimage.gaussian_filter1d semantics (reflect | nearest), double accumulation");
    m.def("gaussian_filter1d", &gauss<double>, "a"_a, "axis"_a, "sigma"_a, "mode"_a = "reflect", "truncate"_a = 4.0);
    m.def(
        "tile_power_spectra",
        [](nb::ndarray<const float, nb::ndim<3>, nb::c_contig, nb::device::cpu> img, int tile, std::vector<int> ys,
           std::vector<int> xs) {
            auto out = new_array_t<double>({ys.size(), xs.size(), static_cast<std::size_t>(tile),
                                                         static_cast<std::size_t>(tile / 2 + 1)});
            double* d = static_cast<double*>(out.data());
            std::fill(d, d + ys.size() * xs.size() * tile * (tile / 2 + 1), 0.0);
            {
                nb::gil_scoped_release nogil;
                calibration::tile_power_spectra(img.data(), img.shape(0), img.shape(1), img.shape(2), tile, ys.data(),
                                          static_cast<int>(ys.size()), xs.data(), static_cast<int>(xs.size()), d);
            }
            return out;
        },
        "img"_a, "tile"_a, "ys"_a, "xs"_a,
        "Hann-windowed power spectra of the tiles at (ys, xs) of images (n, rows, cols), summed over the images -> "
        "(len(ys), len(xs), tile, tile / 2 + 1) float64, rfft2 layout");
    m.def(
        "detector_blur_field_fit",
        [](nb::ndarray<const double, nb::ndim<4>, nb::c_contig, nb::device::cpu> power, std::vector<int> ys,
           std::vector<int> xs, std::size_t rows, std::size_t cols, double f_max) {
            require(power.shape(0) == ys.size() && power.shape(1) == xs.size(), "power must be (len(ys), len(xs), tile, tile / 2 + 1)");
            require(power.shape(3) == power.shape(2) / 2 + 1, "power must be (len(ys), len(xs), tile, tile / 2 + 1)");
            calibration::DetectorBlurField r;
            {
                nb::gil_scoped_release nogil;
                r = calibration::detector_blur_field_fit(power.data(), static_cast<int>(ys.size()), static_cast<int>(xs.size()),
                                           static_cast<int>(power.shape(2)), ys.data(), xs.data(), rows, cols, f_max);
            }
            return nb::make_tuple(std::vector<double>(r.field, r.field + 6), r.rms_none, r.rms_fit, fit_summary_dict(r.solver));
        },
        "power"_a, "ys"_a, "xs"_a, "rows"_a, "cols"_a, "f_max"_a = 0.30,
        "The detector's blur field from the noise power spectra of flats on tiles (tile_power_spectra) -> "
        "([a11, a12, a21, a22, c1, c2], rms_none, rms_fit, solver): a uniform blur of A r + c pixels at r = (column, row) "
        "from the detector's centre in units of 1000 pixels");
    m.def("apodisation_mask",
          [](int Lx, float w_left, float w_right, float min_val, int sh_left, int sh_right) {
              auto v = calibration::apodisation_mask(Lx, w_left, w_right, min_val, sh_left, sh_right);
              HostOut a = new_array({v.size()});
              std::copy(v.begin(), v.end(), data(a));
              return a;
          },
          "Lx"_a, "w_left"_a, "w_right"_a, "min_val"_a = 1e-8f, "sh_left"_a = 0, "sh_right"_a = 0);
}
