#include <climits>
#include <nanobind/stl/array.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/tuple.h>
#include "projector_common.hpp"
#include "fit_summary.hpp"
#include "vc_tomography/gaussian_calibration.hpp"
#include "vc_tomography/projection_matching.hpp"

namespace nb = nanobind;
using namespace nb::literals;
using namespace vc_tomography;
using namespace vc_tomography::projection;
using namespace vc_tomography::projection::bindings;

const FourierFilterSpec& detector_filter_spec(nb::handle filter);

namespace {
using MatchingData = std::tuple<const Detector*, py::HostIn, std::optional<py::HostIn>>;
using PairData = std::tuple<Table, Table, Table>;
std::vector<View> views(Table table) {
    py::require(table.shape(1) == 5, "projector: views must be (scan, stretch, frame, row, col)");
    std::vector<View> out(table.shape(0));
    for (std::size_t i = 0; i < out.size(); ++i) {
        const auto* r = table.data() + 5 * i;
        for (int j = 0; j < 3; ++j)
            py::require(r[j] >= 0 && r[j] <= INT_MAX && std::floor(r[j]) == r[j], "projector: expected integer scan, stretch and frame");
        out[i] = {int(r[0]), int(r[1]), int(r[2]), r[3], r[4]};
    }
    return out;
}

std::vector<RayPair> pairs(const PairData& data) {
    const auto& [first, second, xy] = data;
    const auto a = views(first), b = views(second);
    py::require(!a.empty() && a.size() == b.size() && xy.shape(0) == a.size() && xy.shape(1) == 2,
                "projector: expected N matched views on both sides and N comparison points (x,y)");
    std::vector<RayPair> out(a.size());
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = {a[i], b[i], {xy(i, 0), xy(i, 1)}};
    return out;
}

Measurements measurements(const MatchingData& data) {
    const auto& [d, values, w] = data;
    py::require(d && py::shape_of(values) == shape(*d), "projector: wrong matching data shape");
    if (w) py::require(py::shape_of(*w) == shape(*d), "projector: wrong matching weight shape");
    return {*d, values.data(), w ? w->data() : nullptr};
}

nb::object array(std::vector<float>&& values, const std::vector<std::size_t>& dims) {
    if (values.empty()) return nb::none();
    auto* data = new std::vector<float>(std::move(values));
    nb::capsule owner(data, [](void* p) noexcept { delete static_cast<std::vector<float>*>(p); });
    return nb::cast(py::HostOut(data->data(), dims.size(), dims.data(), owner), nb::rv_policy::move);
}

template<class Snapshot, class Pack>
IterationCheckpoints<Snapshot> checkpoints(const std::vector<int>& steps, const nb::object& callback, Pack pack) {
    IterationCheckpoints<Snapshot> result{steps, {}};
    if (callback.is_none()) return result;
    py::require(nb::isinstance<nb::callable>(callback), "checkpoint must be a callable");
    // The binding owns the callable for the full synchronous solve. Keep
    // a borrowed handle so native option copies never touch Python refcounts.
    result.visit = [fn = nb::handle(callback), pack](int step, double score, Snapshot snapshot) {
        nb::gil_scoped_acquire acquire;
        nb::object action = fn(step, score, pack(std::move(snapshot)));
        if (action.is_none()) return true;
        return nb::cast<bool>(action);
    };
    return result;
}

}  // namespace

void bind_projector(nb::module_& m) {
    nb::class_<Grid>(m, "ProjectionGrid")
        .def("__init__", [](Grid* self, std::array<int, 3> size, std::array<double, 3> origin,
                           std::array<double, 3> spacing, double unit, const std::vector<double>& slabs) {
            Grid g{size, origin, spacing, unit, slabs};
            g.voxels();
            new (self) Grid(std::move(g));
        }, "shape"_a, "origin"_a, "spacing"_a = std::array<double, 3>{1, 1, 1}, "length_unit"_a = 1.,
           "slab_origins"_a = std::vector<double>{})
        .def_ro("shape", &Grid::shape)
        .def_ro("origin", &Grid::origin)
        .def_ro("spacing", &Grid::spacing)
        .def_ro("length_unit", &Grid::length_unit)
        .def_ro("slab_origins", &Grid::slab_origins);

    nb::class_<Detector>(m, "ProjectionDetector")
        .def("__init__", [](Detector* self, Table table, std::array<int, 2> size, std::array<double, 2> step,
                           std::array<int, 3> samples, const std::vector<double>& exposure) {
            Detector d{views(table), size[0], size[1], step[0], step[1], samples[0], samples[1], samples[2], exposure};
            d.pixels();
            new (self) Detector(std::move(d));
        }, "views"_a, "shape"_a, "step"_a, "samples"_a, "exposure"_a)
        .def_prop_ro("shape", [](const Detector& d) { return shape(d); })
        .def_prop_ro("views", [](const Detector& d) {
            auto out = py::new_array_t<double>({d.views.size(), 5});
            for (std::size_t i = 0; i < d.views.size(); ++i) {
                const auto& v = d.views[i];
                auto* p = out.data() + i * 5;
                p[0] = v.scan;
                p[1] = v.stretch;
                p[2] = v.frame;
                p[3] = v.row;
                p[4] = v.col;
            }
            return out;
        }, nb::rv_policy::move);

    nb::class_<Operator>(m, "VolumeProjector")
        .def(nb::init<const Acquisition&, const std::string&, const Grid&, const Detector&, const std::string&, int,
                      const std::vector<int>&, int, bool, const std::vector<double>&>(),
             "acquisition"_a, "parameters"_a, "grid"_a, "detector"_a, "device"_a, "xy_bin"_a = 1,
             "fourier_groups"_a = std::vector<int>{}, "fourier_taps"_a = 6, "fourier_bidirectional"_a = false,
             "fourier_gaussian"_a = std::vector<double>{},
             nb::call_guard<nb::gil_scoped_release>())
        .def_prop_ro("device", [](const Operator& op) { return device_name(op.plan.device()); })
        .def_prop_ro("uses_fourier", [](const Operator& op) { return op.plan.uses_fourier(); })
        .def_prop_ro("xy_bin", [](const Operator& op) { return op.plan.xy_bin(); })
        .def_prop_ro("samples", [](const Operator& op) { return op.plan.samples(); })
        .def("forward_samples", [](const Operator& op, py::HostIn x) { return op.samples(x, false); },
             "volume"_a, "Unaveraged lines in (sample, view, row, column) order. Sample order is row, time, column.")
        .def("adjoint_samples", [](const Operator& op, py::HostIn y) { return op.samples(y, true); },
             "integrals"_a, "Transpose of forward_samples. Sum without dividing by the number of samples.")
        .def("forward_samples_into", [](const Operator& op, Operator::Input x, Operator::Output y) {
            op.samples_into(x, y, false);
        }, "volume"_a.noconvert(), "out"_a.noconvert())
        .def("adjoint_samples_into", [](const Operator& op, Operator::Input y, Operator::Output x) {
            op.samples_into(y, x, true);
        }, "integrals"_a.noconvert(), "out"_a.noconvert())
        .def("forward", [](const Operator& op, py::HostIn x) { return op.apply(x, false, false); }, "volume"_a)
        .def("normal_projection", [](const Operator& op, py::HostIn weights,
                 nb::ndarray<const std::int8_t, nb::c_contig, nb::device::cpu> normals) {
            auto dims = op.volume;
            require_shape(weights, dims, "projector: weight volume shape does not match plan");
            dims.push_back(3);
            require_shape(normals, dims, "projector: expected normals with shape (depth, height, width, 3)");
            auto out = py::new_array(op.sinogram);
            {
                nb::gil_scoped_release release;
                staged(op.plan.device(), [&](const float* w, const std::int8_t* n, float* y) {
                    op.plan.normal_projection(w, n, y);
                }, to_device(weights.data(), weights.size()), to_device(normals.data(), normals.size()),
                   from_device(out.data(), out.size()));
            }
            return out;
        }, "weights"_a, "normals"_a.noconvert(),
           "Integrate weights times squared ray-normal cosine using int8 XYZ normals from DirectionalTV.")
        .def("forward_into", [](const Operator& op, Operator::Input x, Operator::Output y) {
            op.apply_into(x, y, false);
        }, "volume"_a.noconvert(), "out"_a.noconvert())
        .def("forward_gaussians", [](const Operator& op, Table table, double cutoff, bool cached_float, bool footprint) {
            std::vector<float> out;
            {
                nb::gil_scoped_release release;
                out = project_gaussians(op.plan, components(table), cutoff, cached_float, footprint);
            }
            return array(std::move(out), op.sinogram);
        }, "components"_a, "cutoff"_a = 6., "cached_float"_a = false, "footprint"_a = false)
        .def("transmission", [](const Operator& op, py::HostIn x) { return op.apply(x, false, true); }, "volume"_a)
        .def("predict", [](const Operator& op, py::HostIn x) {
            py::require(py::shape_of(x) == op.volume, "projector: input shape does not match plan");
            auto lines = py::new_array(op.sinogram), intensity = py::new_array(op.sinogram);
            {
                nb::gil_scoped_release release;
                staged(op.plan.device(), [&](const float* src, float* a, float* b) {
                    op.plan.predict(src, a, b);
                }, to_device(x.data(), x.size()), from_device(lines.data(), lines.size()), from_device(intensity.data(), intensity.size()));
            }
            return nb::make_tuple(lines, intensity);
        }, "volume"_a)
        .def("adjoint", [](const Operator& op, py::HostIn y) { return op.apply(y, true, false); }, "integrals"_a)
        .def("adjoint_into", [](const Operator& op, Operator::Input y, Operator::Output x) {
            op.apply_into(y, x, true);
        }, "integrals"_a.noconvert(), "out"_a.noconvert())
        .def("filtered_backproject_into", [](const Operator& op, Operator::Input y, Operator::Output x,
                                               const std::vector<float>& gain) {
            op.apply_into(y, x, true, gain);
        }, "integrals"_a.noconvert(), "out"_a.noconvert(), "gain"_a)
        .def("filtered_backproject", [](const Operator& op, py::HostIn y, const std::vector<float>& g) {
            return op.apply(y, true, false, g);
        }, "integrals"_a, "gain"_a);

    m.def("projection_gaussian_volume", [](const Grid& grid, Table table, const std::string& dev, double cutoff) {
        std::vector<float> out;
        {
            nb::gil_scoped_release release;
            out = gaussian_volume(grid, components(table), parse_device(dev, true), cutoff);
        }
        return array(std::move(out), shape(grid));
    });
    m.def("projection_gaussian_loss", [](const std::vector<Scan>& inputs, Table table, double cutoff,
                                               bool cached_float, bool sampled, bool footprint) {
        const auto scans = blocks(inputs);
        GaussianLoss result;
        {
            nb::gil_scoped_release release;
            result = gaussian_loss(scans, components(table), cutoff, cached_float, sampled, footprint);
        }
        return nb::make_tuple(result.cost, component_table(result.gradient));
    });
    m.def("projection_fit_gaussians", [](const std::vector<Scan>& inputs, Table table, int iterations,
        double cutoff, double position, double shape, double peak, bool positive, bool cached_float, bool sampled, bool footprint,
        const std::vector<int>& steps, const nb::object& callback) {
        const auto scans = blocks(inputs);
        GaussianOptions options{iterations, cutoff, position, shape, peak, positive, cached_float, sampled, footprint};
        options.checkpoints = checkpoints<std::span<const Gaussian>>(steps, callback, component_table);
        GaussianResult result;
        {
            nb::gil_scoped_release release;
            result = fit_gaussians(scans, components(table), options);
        }
        nb::dict out;
        out["components"] = component_table(result.components);
        out["cost"] = result.cost;
        out["initial_cost"] = result.initial_cost;
        out["iterations"] = result.iterations;
        out["evaluations"] = result.evaluations;
        out["termination"] = result.termination;
        return out;
    }, "scans"_a, "initial"_a, "iterations"_a, "cutoff"_a, "position_limit"_a, "shape_limit"_a,
       "peak_scale"_a, "positive"_a, "cached_float"_a, "sampled"_a, "footprint"_a,
       "checkpoint_steps"_a = std::vector<int>{}, "checkpoint"_a = nb::none());
    using Tables = std::vector<std::vector<float>>;
    using Output = nb::ndarray<nb::numpy, float, nb::c_contig, nb::device::cpu>;
    using Background = std::tuple<std::optional<std::size_t>, Grid, py::HostIn, double, std::array<int, 2>, bool, int>;
    using Update = std::tuple<std::size_t, std::vector<float>, std::vector<float>, int>;
    m.def("projection_joint_backproject", [](const std::vector<Scan>& inputs, const Tables& gains,
                                                    const Tables& weights, std::optional<Output> out,
                                                    const std::optional<Background>& background,
                                                    const std::optional<Update>& residual, const Tables& detector_gains) {
        const auto scans = blocks(inputs);
        const auto dims = shape(scans.front().plan.grid());
        if (out) py::require(py::shape_of(py::HostIn(*out)) == dims, "projector: wrong output volume shape");
        py::HostOut result = out ? py::HostOut(*out) : py::new_array(dims);
        std::optional<CoarseBackground> source;
        if (background) {
            const auto& [index, grid, data, transition, padded, correction, radius] = *background;
            py::require(py::shape_of(data) == shape(grid), "projector: wrong coarse background shape");
            source = CoarseBackground{index, grid, {data.data(), data.size()}, transition, padded, correction, radius};
        }
        std::optional<ResidualPass> pass;
        if (residual) {
            const auto& [index, gain, detector_gain, iterations] = *residual;
            pass = ResidualPass{index, gain, detector_gain, iterations};
        }
        {
            nb::gil_scoped_release release;
            joint_backproject_into(scans, {result.data(), result.size()}, gains, weights, source ? &*source : nullptr,
                                   pass ? &*pass : nullptr, detector_gains);
        }
        return result;
    }, "scans"_a, "gains"_a, "view_weights"_a, "out"_a.noconvert() = nb::none(), "background"_a = nb::none(),
       "residual"_a = nb::none(), "detector_gains"_a = Tables{});
    m.def("projection_fit_backprojection", [](const std::vector<Scan>& inputs, py::HostIn ref,
            const std::vector<std::array<int, 3>>& patches, int side, int updates, double regularization) {
        const auto scans = blocks(inputs);
        py::require(py::shape_of(ref) == shape(scans.front().plan.grid()), "projector: wrong reference shape");
        BackprojectionModel model;
        {
            nb::gil_scoped_release release;
            model = fit_backprojection(scans, {ref.data(), ref.size()}, patches, side, updates, regularization);
        }
        nb::dict out;
        out["gains"] = std::move(model.gains);
        out["view_weights"] = std::move(model.view_weights);
        return out;
    }, "scans"_a, "reference"_a, "patches"_a, "side"_a, "updates"_a, "regularization"_a);
    m.def("projection_split_filter", [](const std::vector<float>& gain, int width, double detector_pitch,
            double voxel_pitch, double knee, const std::vector<double>& factors) {
        auto result = split_backprojection_filter(gain, width, detector_pitch, voxel_pitch, knee, factors);
        return nb::make_tuple(std::move(result.line_gain), std::move(result.detector_gain));
    }, "gain"_a, "width"_a, "detector_pitch"_a, "voxel_pitch"_a, "knee"_a, "factors"_a);
    m.def("projection_fit_gains", [](Table sparse, Table dense, std::optional<double> weight, double ridge,
                                     std::optional<double> dense_limit) {
        py::require(sparse.shape(0) == sparse.shape(1) && dense.shape(0) == dense.shape(1),
                    "projector: expected square Gram matrices");
        ProjectionGainFit fit;
        {
            nb::gil_scoped_release release;
            fit = fit_projection_gains({sparse.data(), sparse.size()}, {dense.data(), dense.size()}, weight, ridge,
                                       dense_limit);
        }
        nb::dict out;
        out["gains"] = std::move(fit.gains);
        out["sparse_weight"] = fit.sparse_weight;
        out["squared_errors"] = fit.squared_errors;
        return out;
    }, "sparse_gram"_a, "dense_gram"_a, "sparse_weight"_a.none(), "regularization"_a,
       "dense_limit"_a = nb::none());
    m.def("projection_gaussian_lattice_grid", nb::overload_cast<const Grid&, int>(&gaussian_lattice_grid), "grid"_a, "pitch"_a);
    m.def("projection_gaussian_lattice_grid", nb::overload_cast<const Grid&, std::array<int, 3>>(&gaussian_lattice_grid),
          "grid"_a, "pitch"_a);
    m.def("projection_joint_reconstruct", [](const std::vector<Scan>& inputs, int iterations, double ridge, double limit,
            const std::optional<py::HostIn>& initial, const std::optional<py::LogFn>& log,
            const std::optional<int>& pitch, double width, const Grid* output_grid, int gram_steps, int gram_rank,
            const std::array<int, 2>& gram_tiles, const std::vector<int>& steps, const nb::object& callback,
            DirectionalTV* tv, const DirectionalTVWeights* weights, std::optional<int> prox_iterations,
            std::optional<bool> positive, const nb::object& response) {
        const auto scans = blocks(inputs);
        py::require(!output_grid || pitch, "output_grid requires a Gaussian lattice");
        py::require(response.is_none() || !pitch, "detector response requires voxel plans");
        const auto* filter = response.is_none() ? nullptr : &detector_filter_spec(response);
        py::require(bool(tv) == bool(weights), "supply tv and tv_weights together");
        py::require(tv || (!prox_iterations && !positive), "prox_iterations and positive require tv");
        py::require(!tv || !pitch, "TV requires voxel plans");
        std::optional<JointProximal> prox;
        if (tv) {
            prox.emplace(*tv, *weights);
            if (prox_iterations) prox->iterations = *prox_iterations;
            if (positive) prox->positive = *positive;
        }
        const auto dims = shape(output_grid ? *output_grid : scans.front().plan.grid());
        JointOptions options{iterations, ridge, limit, {}, py::python_log(log), {gram_steps, gram_rank, gram_tiles}};
        options.checkpoints = checkpoints<std::vector<float>>(steps, callback, [dims](std::vector<float>&& v) {
            return array(std::move(v), dims);
        });
        if (initial) {
            py::require(py::shape_of(*initial) == dims, "projector: wrong initial volume shape");
            options.initial_volume = {initial->data(), initial->size()};
        }
        JointResult result;
        {
            nb::gil_scoped_release release;
            result = pitch ? gaussian_lattice_reconstruct(scans, *pitch, width, options, output_grid)
                           : joint_reconstruct(scans, options, prox ? &*prox : nullptr, filter);
        }
        nb::dict out;
        out["volume"] = array(std::move(result.volume), dims);
        out["training_rms"] = result.training_rms;
        out["scan_rms"] = result.scan_rms;
        return out;
    }, "scans"_a, "iterations"_a, "ridge"_a, "ramp_limit"_a, "initial_volume"_a, "log"_a,
       "pitch"_a = nb::none(), "width"_a = .6, "output_grid"_a = nb::none(),
       "gram_steps"_a = 0, "gram_rank"_a = 3, "gram_tiles"_a = std::array<int, 2>{1, 1},
       "checkpoint_steps"_a = std::vector<int>{}, "checkpoint"_a = nb::none(),
       "tv"_a = nb::none(), "tv_weights"_a = nb::none(), "prox_iterations"_a = nb::none(), "positive"_a = nb::none(),
       "response"_a = nb::none());

    m.def("projection_rays", [](const Acquisition& a, const std::string& text, Table table) {
        const auto v = views(table);
        auto out = py::new_array_t<double>({v.size(), 2, 3});
        nb::gil_scoped_release release;
        const auto lines = rays(a, parse_geometry(a, text), v);
        for (std::size_t i = 0; i < lines.size(); ++i) {
            std::copy_n(lines[i].point.begin(), 3, out.data() + i * 6);
            std::copy_n(lines[i].direction.begin(), 3, out.data() + i * 6 + 3);
        }
        return out;
    }, "acquisition"_a, "parameters"_a, "views"_a);

    m.def("projection_group_residuals", [](const Acquisition& a, const std::string& text, const Detector& d,
                                          py::HostIn obs, int size, double angle, double height, const std::string& device) {
        py::require(py::shape_of(obs) == shape(d), "projector: wrong residual shape");
        GroupedResiduals q;
        {
            nb::gil_scoped_release release;
            q = group_residuals(a, parse_geometry(a, text), d, {obs.data(), obs.size()}, size, angle, height,
                                parse_device(device, true));
        }
        const auto dims = shape(q.detector);
        return nb::make_tuple(std::move(q.detector), array(std::move(q.values), dims), array(std::move(q.weights), dims));
    }, "acquisition"_a, "parameters"_a, "detector"_a, "residuals"_a, "group_size"_a,
       "max_angle"_a, "max_height"_a, "device"_a);

    m.def("projection_slice_rows", [](const Acquisition& a, const std::string& text, const Detector& d, py::HostIn obs,
                                     const std::vector<double>& heights, std::array<double, 2> xy, const std::string& device) {
        py::require(py::shape_of(obs) == shape(d), "projector: wrong detector measurement shape");
        SliceRows rows;
        {
            nb::gil_scoped_release release;
            rows = slice_rows(a, parse_geometry(a, text), d, obs.data(), heights, xy, parse_device(device, true));
        }
        const std::vector<std::size_t> dims{heights.size(), d.views.size(), std::size_t(d.cols)};
        return nb::make_tuple(array(std::move(rows.values), dims), array(std::move(rows.weights), dims),
                              array(std::move(rows.angles), {heights.size(), d.views.size()}));
    }, "acquisition"_a, "parameters"_a, "detector"_a, "measurements"_a, "heights"_a, "reference_xy"_a, "device"_a);

    m.def("projection_slice_rows_into", [](const Acquisition& a, const std::string& text, const Detector& d,
            Operator::Input obs, const std::vector<double>& heights, std::array<double, 2> xy,
            Operator::Output values, Operator::Output weights) {
        require_shape(obs, shape(d), "projector: wrong detector measurement shape");
        const std::vector<std::size_t> dims{heights.size(), d.views.size(), std::size_t(d.cols)};
        require_shape(values, dims, "projector: wrong slice values shape");
        require_shape(weights, dims, "projector: wrong slice weights shape");
        py::require(py::same_device(obs, values) && py::same_device(obs, weights),
                    "projector: slice arrays must be on the same device");
        std::vector<float> angles;
        {
            nb::gil_scoped_release release;
            const auto device = location(obs);
            angles = slice_rows_into(a, parse_geometry(a, text), d, {obs.data(), obs.size()}, heights, xy,
                                     {values.data(), values.size()}, {weights.data(), weights.size()}, device);
            py::finish_device(device);
        }
        return array(std::move(angles), {heights.size(), d.views.size()});
    }, "acquisition"_a, "parameters"_a, "detector"_a, "measurements"_a.noconvert(), "heights"_a,
       "reference_xy"_a, "values"_a.noconvert(), "weights"_a.noconvert());

    m.def("projection_predict_opposed", [](const Acquisition& a, const std::string& text, const Detector& target,
            const Detector& source, py::HostIn data, std::array<int,2> tile, double position, double angle,
            const std::string& device) {
        py::require(data.ndim() == 4 && data.shape(0) == source.views.size() && data.shape(1) <= INT_MAX &&
                    data.shape(2) == std::size_t(source.rows) && data.shape(3) == std::size_t(source.cols),
                    "predict_opposed: expected source data shaped (views, frames, rows, cols)");
        OpposedPrediction result;
        {
            nb::gil_scoped_release release;
            result = predict_opposed(a, parse_geometry(a, text), target, source, int(data.shape(1)),
                                     {data.data(), data.size()}, {tile[0], tile[1], position, angle},
                                     parse_device(device, true));
        }
        nb::dict out;
        out["prediction"] = array(std::move(result.values), shape(target));
        out["position_error"] = result.position_error;
        out["angle_error"] = result.angle_error;
        out["slope_error"] = result.slope_error;
        return out;
    }, "acquisition"_a, "parameters"_a, "target"_a, "source"_a, "data"_a, "tile"_a,
       "position_tolerance"_a, "angle_tolerance"_a, "device"_a);

    using Mask = nb::ndarray<const bool, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    m.def("projection_fit_opposed_stage", [](const Acquisition& a, const std::string& text,
            const Detector& target, const Detector& source, Table shifts, Mask accepted,
            double limit, double huber, int iterations) {
        const auto n = target.views.size();
        py::require(shifts.shape(0) == n && shifts.shape(1) == 2 && accepted.shape(0) == n,
                    "opposed stage: expected (views, 2) shifts and (views,) accepted mask");
        OpposedStageFit fit;
        std::string parameters;
        {
            nb::gil_scoped_release release;
            std::vector<PositionError> positions(n);
            for (std::size_t i = 0; i < n; ++i)
                positions[i] = {shifts(i,0), shifts(i,1), 0., accepted(i)};
            fit = fit_opposed_stage(a, parse_geometry(a, text), target, source, positions, limit, huber, iterations);
            parameters = geometry_json(a, fit.geometry);
        }
        nb::dict result;
        result["geometry"] = py::json_loads(parameters);
        result["changes"] = fit.changes;
        result["used"] = fit.used;
        result["rms_before"] = fit.rms_before;
        result["rms_after"] = fit.rms_after;
        result["at_limit"] = fit.at_limit;
        return result;
    }, "acquisition"_a, "parameters"_a, "target"_a, "source"_a, "shifts"_a, "accepted"_a,
       "limit"_a, "huber"_a, "iterations"_a);

    m.def("projection_opposed_bins", [](py::HostIn observed, py::HostIn aligned, std::array<double,2> frequency,
                                        double min_coherence, const std::string& device) {
        py::require(observed.ndim() == 3 && py::shape_of(observed) == py::shape_of(aligned) &&
                    observed.shape(1) <= INT_MAX && observed.shape(2) <= INT_MAX,
                    "opposed_bins: expected matching (views, rows, cols) arrays");
        std::vector<calibration::OpposedBin> bins;
        {
            nb::gil_scoped_release release;
            bins = opposed_bins(int(observed.shape(1)), int(observed.shape(2)), {observed.data(), observed.size()},
                                {aligned.data(), aligned.size()}, frequency[0], frequency[1], min_coherence,
                                parse_device(device, true));
        }
        auto out = py::new_array_t<double>({bins.size(), 6});
        for (std::size_t i = 0; i < bins.size(); ++i)
            std::copy_n(bins[i].data(), 6, out.data()+6*i);
        return out;
    }, "observed"_a, "aligned"_a, "frequency"_a, "min_coherence"_a, "device"_a);

    m.def("projection_pair_offsets", [](const Acquisition& a, const std::string& text, const PairData& data) {
        const auto obs = pairs(data);
        auto out = py::new_array_t<double>({obs.size(), 2});
        nb::gil_scoped_release release;
        const auto diff = pair_offsets(a, parse_geometry(a, text), obs);
        for (std::size_t i = 0; i < obs.size(); ++i) std::copy_n(diff[i].data(), 2, out.data() + 2 * i);
        return out;
    }, "acquisition"_a, "parameters"_a, "pairs"_a);

    m.def("projection_calibration", [](const std::string& text, const std::vector<std::string>& masters) {
        AcquisitionData data;
        std::string parameters;
        {
            nb::gil_scoped_release release;
            data = from_calibration(text, masters);
            parameters = geometry_json(data.acquisition, data.geometry);
        }
        return nb::make_tuple(std::move(data.acquisition), py::json_loads(parameters), data.exposure);
    }, "calibration"_a, "masters"_a);

    using RegionInput = std::tuple<const Grid*, Table, MatchingData, MatchingData, MatchingData,
                                   const Detector*, std::optional<py::HostIn>>;
    using BeamInput = std::tuple<int, int, Table, std::vector<double>, double>;
    m.def("projection_refine_gaussians", [](const Acquisition& a, const std::string& text,
            const std::vector<RegionInput>& inputs, const std::map<std::string, double>& bounds,
            int cycles, int iterations, double cutoff, double position, double shape_limit, double peak,
            bool positive, double prior, double minimum_gain, int column_lag, const std::optional<BeamInput>& beam,
            const std::string& device, const std::optional<py::LogFn>& log) {
        GaussianCalibrationOptions options{bounds, {iterations, cutoff, position, shape_limit, peak, positive},
                                            cycles, prior, minimum_gain, {}, py::python_log(log), column_lag};
        if (beam) {
            const auto& [stretch, first, x, centres, raster] = *beam;
            py::require(x.shape(1) == centres.size(), "beam phase: need one centre per band");
            options.beam = BeamTrace{stretch, first, {x.data(), x.size()}, centres, raster};
        }
        std::vector<std::vector<Gaussian>> seeds;
        std::vector<GaussianRegion> regions;
        for (const auto& [grid, table, train, matching, validation, held, background] : inputs) {
            py::require(grid, "projector: missing Gaussian region grid");
            auto& seed = seeds.emplace_back(components(table));
            std::span<const float> volume;
            if (background) {
                py::require(py::shape_of(*background) == shape(*grid), "projector: wrong background shape");
                volume = {background->data(), background->size()};
            }
            regions.push_back({*grid, seed, measurements(train), measurements(matching),
                               measurements(validation), held, volume});
        }
        GaussianCalibrationResult result;
        std::string parameters;
        {
            nb::gil_scoped_release release;
            result = refine_gaussians(a, parse_geometry(a, text), regions, options, parse_device(device, true));
            parameters = geometry_json(a, result.geometry);
        }
        nb::dict out;
        out["geometry"] = py::json_loads(parameters);
        out["accepted"] = result.accepted;
        out["changes"] = result.changes;
        out["candidate_changes"] = result.candidate_changes;
        out["clock"] = nb::none();
        if (result.clock) out["clock"] = beam_phase_dict(*result.clock);
        nb::list steps, models;
        for (const auto& s : result.steps) {
            nb::dict step;
            step["before"] = s.matching_before;
            step["after"] = s.matching_after;
            step["trials"] = s.trials;
            step["geometry_rank"] = s.geometry_rank;
            step["surviving"] = s.surviving;
            step["object_rank"] = s.object_rank;
            steps.append(step);
        }
        for (std::size_t i = 0; i < regions.size(); ++i) {
            auto& r = result.regions[i];
            const auto* d = regions[i].held_out;
            const auto dims = d ? shape(*d) : std::vector<std::size_t>{};
            nb::dict region;
            region["initial_components"] = component_table(r.initial_components);
            region["components"] = component_table(r.components);
            region["initial_prediction"] = array(std::move(r.initial_prediction), dims);
            region["prediction"] = array(std::move(r.prediction), dims);
            region["validation_before"] = r.validation_before;
            region["validation_candidate"] = r.validation_candidate;
            if (column_lag) {
                region["difference_before"] = r.difference_before;
                region["difference_candidate"] = r.difference_candidate;
            }
            region["initial_iterations"] = r.initial_iterations;
            region["total_iterations"] = r.total_iterations;
            models.append(region);
        }
        out["steps"] = steps;
        out["regions"] = models;
        return out;
    }, "acquisition"_a, "parameters"_a, "regions"_a, "bounds"_a, "cycles"_a, "iterations"_a, "cutoff"_a,
       "position_limit"_a, "shape_limit"_a, "peak_scale"_a, "positive"_a, "prior"_a, "minimum_gain"_a,
       "column_lag"_a, "beam"_a.none(), "device"_a, "log"_a.none());

    m.def("projection_refine", [](const Acquisition& a, const std::string& text, const Grid& grid,
            const Detector& train, py::HostIn obs, const std::optional<py::HostIn>& weights, const Detector* held,
            const std::map<std::string, double>& bounds, int cycles, int iterations, int matching_steps,
            std::size_t samples, double ridge, double huber, double prior, int column_lag, double ramp_limit,
            const std::optional<MatchingData>& matching, const std::optional<PairData>& matched,
            double pair_scale, double pair_huber, bool predict_transmission, const std::string& device,
            const std::optional<py::LogFn>& log, const std::optional<py::HostIn>& initial) {
        py::require(py::shape_of(obs) == shape(train), "projector: wrong measurement shape");
        if (weights) py::require(py::shape_of(*weights) == shape(train), "projector: wrong weight shape");
        MatchOptions options{bounds, cycles, iterations, matching_steps, samples, ridge, huber, prior,
                             column_lag, ramp_limit, predict_transmission, py::python_log(log),
                             matched ? pairs(*matched) : std::vector<RayPair>{}, pair_scale, pair_huber};
        if (initial) {
            py::require(py::shape_of(*initial) == shape(grid), "projector: wrong initial volume shape");
            options.initial_volume = {initial->data(), initial->size()};
        }
        const Detector empty;
        const Detector& test = held ? *held : empty;
        std::optional<Measurements> match;
        if (matching) match.emplace(measurements(*matching));
        MatchResult result;
        std::string parameters;
        {
            nb::gil_scoped_release release;
            result = refine(a, parse_geometry(a, text), grid, {train, obs.data(), weights ? weights->data() : nullptr},
                            options, test, parse_device(device, true), match ? &*match : nullptr);
            parameters = geometry_json(a, result.geometry);
        }
        nb::dict out;
        out["geometry"] = py::json_loads(parameters);
        out["volume"] = array(std::move(result.volume), shape(grid));
        out["initial_prediction"] = array(std::move(result.initial_prediction), shape(test));
        out["prediction"] = array(std::move(result.prediction), shape(test));
        if (predict_transmission) {
            out["initial_transmission"] = array(std::move(result.initial_transmission), shape(test));
            out["transmission"] = array(std::move(result.transmission), shape(test));
        }
        out["training_rms"] = result.training_rms;
        out["changes"] = result.changes;
        out["samples"] = result.samples;
        nb::list history;
        for (const auto& step : result.steps) {
            nb::dict entry;
            entry["cycle"] = step.cycle;
            entry["rank"] = step.rank;
            entry["before"] = step.before;
            entry["after"] = step.after;
            if (matched) {
                entry["pair_before"] = step.pair_before;
                entry["pair_after"] = step.pair_after;
            }
            entry["fraction"] = step.fraction;
            history.append(entry);
        }
        out["steps"] = history;
        return out;
    }, "acquisition"_a, "parameters"_a, "grid"_a, "train"_a, "measurements"_a, "weights"_a.none(), "held_out"_a.none(),
       "bounds"_a, "cycles"_a, "iterations"_a, "matching_steps"_a, "samples"_a, "ridge"_a, "huber"_a, "prior"_a,
       "column_lag"_a, "ramp_limit"_a, "matching"_a.none(), "pairs"_a.none(), "pair_scale"_a, "pair_huber"_a,
       "predict_transmission"_a, "device"_a, "log"_a.none(), "initial_volume"_a = nb::none());

    m.def("projection_score", [](const Detector& d, py::HostIn pred, py::HostIn obs, int margin,
                                double min_correlation, const std::string& device, bool pooled) {
        py::require(py::shape_of(pred) == shape(d) && py::shape_of(obs) == shape(d), "projector: wrong prediction or observation shape");
        PredictionScore metrics;
        {
            nb::gil_scoped_release release;
            metrics = score(d, pred.data(), obs.data(), margin, min_correlation, parse_device(device, true), pooled);
        }
        nb::dict out;
        out["rms"] = metrics.rms;
        out["relative_rms"] = metrics.relative_rms;
        out["bias"] = metrics.bias;
        out["view_rms"] = py::to_numpy(metrics.view_rms);
        if (pooled) {
            auto terms = py::new_array_t<double>({d.views.size(), 5});
            for (std::size_t k = 0; k < d.views.size(); ++k)
                std::copy_n(metrics.correlation_terms[k].data(), 5, terms.data() + k * 5);
            out["correlation_terms"] = terms;
        }
        if (margin) {
            const auto n = metrics.positions.size();
            auto shifts = py::new_array_t<double>({n, 2});
            auto quality = py::new_array_t<double>({n});
            auto accepted = py::new_array_t<bool>({n});
            for (std::size_t k = 0; k < n; ++k) {
                const auto& e = metrics.positions[k];
                shifts.data()[2*k] = e.row;
                shifts.data()[2*k + 1] = e.col;
                quality.data()[k] = e.correlation;
                accepted.data()[k] = e.accepted;
            }
            out["shifts"] = shifts;
            out["correlation"] = quality;
            out["accepted"] = accepted;
            out["mean_shift"] = nb::make_tuple(metrics.mean_row, metrics.mean_col);
            out["median_distance"] = metrics.median_distance;
        }
        return out;
    }, "detector"_a, "predicted"_a, "measured"_a, "margin"_a, "min_correlation"_a, "device"_a, "pooled"_a = false);
    m.def("projection_pooled_shift", [](Table totals) {
        py::require(totals.shape(1) == 5, "projector: expected five correlation terms per group");
        auto shifts = py::new_array_t<double>({totals.shape(0), 2});
        for (std::size_t i = 0; i < totals.shape(0); ++i) {
            CorrelationTerms t;
            std::copy_n(totals.data() + i * 5, 5, t.data());
            const auto s = pooled_shift(t);
            std::copy_n(s.data(), 2, shifts.data() + i * 2);
        }
        return shifts;
    }, "totals"_a);
}
