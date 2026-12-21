#include <nanobind/stl/array.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/vector.h>

#include "projector_common.hpp"
#include "vc_tomography/gaussian_field.hpp"

namespace nb = nanobind;
using namespace nb::literals;
using namespace vc_tomography;
using namespace vc_tomography::projection;
using namespace vc_tomography::projection::bindings;

namespace {
using Cotangent = nb::ndarray<const float, nb::c_contig>;
using Mask = nb::ndarray<const std::uint8_t, nb::ndim<1>, nb::c_contig>;
using Output = nb::ndarray<float, nb::c_contig>;
using TableOutput = nb::ndarray<double, nb::ndim<2>, nb::c_contig>;

template<class Owner, class A, class F>
void write_output(Owner& field, A& a, const std::vector<std::size_t>& dims, F run) {
    require_shape(a, dims);
    nb::gil_scoped_release release;
    if (location(a) != field.device()) throw Error("Gaussian output must be on the field device");
    run(a.data());
#ifdef VC_TOMOGRAPHY_WITH_CUDA
    if (field.device() == Device::CUDA) synchronize();
#endif
}

template<class F>
void backward(GaussianField& field, const Cotangent& a, const std::vector<std::size_t>& dims, F evaluate) {
    require_shape(a, dims);
    nb::gil_scoped_release release;
    if (location(a) == Device::CPU) return staged(field.device(), evaluate, to_device(a.data(), a.size()));
#ifdef VC_TOMOGRAPHY_WITH_CUDA
    if (field.device() == Device::CUDA) {
        evaluate(a.data());
        synchronize();  // The caller may release its external array immediately.
        return;
    }
#endif
    throw Error("Gaussian derivative must be a host array or on the field's CUDA device");
}

// Preserve each calibrated plan, independently of the lifetime or mutation
// of the caller's sequence. No Python reference to a large host scan is needed.
struct Batch {
    std::vector<nb::object> owners;
    std::unique_ptr<GaussianBatch> batch;
    explicit Batch(const std::vector<Scan>& inputs) {
        const auto scans = blocks(inputs);
        for (const auto& entry : inputs)
            owners.push_back(nb::cast(std::get<0>(entry), nb::rv_policy::reference));
        nb::gil_scoped_release release;
        batch = std::make_unique<GaussianBatch>(scans);
    }
};

GaussianObjective objective(nb::handle self, nb::handle loss) {
    if (loss.is_none()) return {};
    if (nb::isinstance<GaussianDetectorLoss>(loss)) return nb::cast<GaussianDetectorLoss>(loss);
    if (nb::isinstance<GaussianDetectorResponse>(loss)) return nb::cast<GaussianDetectorResponse>(loss);
    py::require(nb::isinstance<nb::callable>(loss), "expected a callable Gaussian loss");
    return [self, loss](const GaussianPrediction& p) {
        nb::gil_scoped_acquire acquire;
        const auto n = p.plan.pixels();
        const auto views = p.plan.views(), cols = std::size_t(p.plan.columns());
        const std::vector<std::size_t> dims{views, n/views/cols, cols};
        const bool cpu = p.plan.device() == Device::CPU;
#ifdef VC_TOMOGRAPHY_WITH_CUDA
        const int dev = cpu ? 0 : synchronize();
#endif
        auto view = [&](const float* x) -> nb::object {
            if (!x) return nb::none();
            if (cpu) return nb::cast(nb::ndarray<nb::numpy, const float, nb::device::cpu>(
                x, dims.size(), dims.data(), self), nb::rv_policy::reference);
#ifdef VC_TOMOGRAPHY_WITH_CUDA
            return nb::cast(nb::ndarray<const float, nb::device::cuda>(x, dims.size(), dims.data(), self, nullptr,
                             nb::dtype<float>(), nb::device::cuda::value, dev), nb::rv_policy::reference);
#else
            throw Error("CUDA unavailable");
#endif
        };
        auto result = loss(view(p.prediction), view(p.target), view(p.weights));
        if (!p.derivative) {
            // A scalar result does not imply that external streams have
            // finished reading the borrowed predictions.
#ifdef VC_TOMOGRAPHY_WITH_CUDA
            if (!cpu) py::require(synchronize() == dev, "Gaussian loss changed CUDA device");
#endif
            if (!nb::isinstance<nb::tuple>(result)) return nb::cast<double>(result);
        }
        py::require(nb::isinstance<nb::tuple>(result) && nb::len(result) == 2,
                    "Gaussian loss must return (value, derivative)");
        const double value = nb::cast<double>(result[0]);
        if (!p.derivative) return value;
        Cotangent a;
        py::require(nb::try_cast(result[1], a, false), "expected a contiguous float32 Gaussian loss derivative");
        require_shape(a, dims);
        if (cpu) {
            py::require(a.device_type() == nb::device::cpu::value, "expected a CPU loss derivative");
            std::copy_n(a.data(), n, p.derivative);
        }
#ifdef VC_TOMOGRAPHY_WITH_CUDA
        else {
            py::require(a.device_type() == nb::device::cuda::value && a.device_id() == dev && synchronize() == dev,
                        "expected a loss derivative on the plan's CUDA device");
            VC_TOMOGRAPHY_CUDA_CHECK(cudaMemcpy(p.derivative, a.data(), n*sizeof(float), cudaMemcpyDeviceToDevice));
        }
#endif
        return value;
    };
}
}  // namespace

void bind_gaussian_field(nb::module_& m) {
    m.attr("GAUSSIAN_AMPLITUDE") = int(GaussianAmplitude);
    m.attr("GAUSSIAN_POSITION") = int(GaussianPosition);
    m.attr("GAUSSIAN_COVARIANCE") = int(GaussianCovariance);
    m.attr("GAUSSIAN_GEOMETRY") = int(GaussianGeometry);
    m.attr("GAUSSIAN_ALL") = int(GaussianAll);

    nb::class_<GaussianCheckpoint>(m, "GaussianCheckpoint")
        .def("__len__", &GaussianCheckpoint::size)
        .def_prop_ro("nbytes", &GaussianCheckpoint::bytes);

    nb::class_<GaussianDetectorLoss>(m, "GaussianDetectorLoss")
        .def("__init__", [](GaussianDetectorLoss* self, double line, double offset, double huber,
                            const std::vector<std::pair<int, double>>& differences,
                            const std::vector<std::tuple<int, int, double>>& differences_2d) {
            new (self) GaussianDetectorLoss{line, offset, huber, differences, differences_2d};
        }, nb::kw_only(), "line"_a = 1., "offset"_a = 0., "huber"_a = 0.,
           "differences"_a = std::vector<std::pair<int, double>>{},
           "differences_2d"_a = std::vector<std::tuple<int, int, double>>{})
        .def_ro("line", &GaussianDetectorLoss::line)
        .def_ro("offset", &GaussianDetectorLoss::offset)
        .def_ro("huber", &GaussianDetectorLoss::huber)
        .def_ro("differences", &GaussianDetectorLoss::differences)
        .def_ro("differences_2d", &GaussianDetectorLoss::differences_2d);

    nb::class_<GaussianOptimizer>(m, "GaussianOptimizer")
        .def("__init__", [](GaussianOptimizer* self, const std::string& method, double amp, double pos, double cov,
                            const std::optional<std::array<double, 10>>& rates, bool positive, double min_diagonal,
                            double beta1, double beta2, double epsilon) {
            using Method = GaussianOptimizer::Method;
            py::require(method == "sgd" || method == "adam", "Gaussian optimizer must be 'sgd' or 'adam'");
            py::require(!rates || (amp == 0 && pos == 0 && cov == 0), "supply rates or group learning rates");
            GaussianOptimizer opt;
            opt.method = method == "adam" ? Method::Adam : Method::SGD;
            opt.rates = rates.value_or(std::array<double, 10>{amp, pos, pos, pos, cov, cov, cov, cov, cov, cov});
            opt.positive = positive;
            opt.min_diagonal = min_diagonal;
            opt.beta1 = beta1;
            opt.beta2 = beta2;
            opt.epsilon = epsilon;
            new (self) GaussianOptimizer(opt);
        }, "method"_a = "adam", nb::kw_only(), "amplitude"_a = 0., "position"_a = 0., "covariance"_a = 0.,
           "rates"_a = nb::none(), "positive"_a = false, "min_diagonal"_a = 1.e-6, "beta1"_a = .9, "beta2"_a = .999,
           "epsilon"_a = 1.e-8)
        .def_ro("rates", &GaussianOptimizer::rates)
        .def_prop_ro("method", [](const GaussianOptimizer& opt) {
            return opt.method == GaussianOptimizer::Method::Adam ? "adam" : "sgd";
        });

    nb::class_<GaussianLattice>(m, "GaussianLattice")
        .def("__init__", [](GaussianLattice* self, const Grid& grid, std::array<int, 3> pitch,
                            std::array<double, 3> sigma, const std::string& device) {
            nb::gil_scoped_release release;
            new (self) GaussianLattice(grid, pitch, sigma, parse_device(device, true));
        }, "grid"_a, "pitch"_a, "sigma"_a, nb::kw_only(), "device"_a = "auto")
        .def_prop_ro("device", [](const GaussianLattice& p) { return device_name(p.device()); })
        .def_prop_ro("grid", &GaussianLattice::grid, nb::rv_policy::reference_internal)
        .def_prop_ro("centres", &GaussianLattice::centres, nb::rv_policy::reference_internal)
        .def("render_into", [](GaussianLattice& p, Cotangent peaks, Output density) {
            require_shape(peaks, shape(p.centres()));
            require_shape(density, shape(p.grid()));
            apply_device(p.device(), peaks, density, [&](const float* x, float* y) { p.render_into(x, y); });
        }, "peaks"_a.noconvert(), "density"_a.noconvert())
        .def("adjoint_into", [](GaussianLattice& p, Cotangent density, Output peaks) {
            require_shape(density, shape(p.grid()));
            require_shape(peaks, shape(p.centres()));
            apply_device(p.device(), density, peaks, [&](const float* x, float* y) { p.adjoint_into(x, y); });
        }, "density"_a.noconvert(), "peaks"_a.noconvert());

    nb::class_<GaussianField>(m, "GaussianField")
        .def("__init__", [](GaussianField* self, const Grid& grid, Table table, const std::string& device, double cutoff) {
            nb::gil_scoped_release release;
            new (self) GaussianField(grid, components(table), parse_device(device, true), cutoff);
        }, "grid"_a, "components"_a, nb::kw_only(), "device"_a = "auto", "cutoff"_a = 6.)
        .def_static("from_volume", [](const Grid& grid, Cotangent x, std::array<int, 3> pitch, std::array<double, 3> sigma,
                                      double threshold, bool positive, bool average_z, const std::string& device, double cutoff) {
            require_shape(x, shape(grid));
            const GaussianSeed seed{pitch, sigma, threshold, positive, average_z};
            nb::gil_scoped_release release;
            return new GaussianField(grid, {x.data(), x.size()}, seed, parse_device(device, true), cutoff, location(x));
        }, "grid"_a, "volume"_a, nb::kw_only(), "pitch"_a = GaussianSeed{}.pitch, "sigma"_a = GaussianSeed{}.sigma,
           "threshold"_a = 0., "positive"_a = false, "average_z"_a = true, "device"_a = "auto", "cutoff"_a = 6.,
           nb::rv_policy::take_ownership)
        .def_prop_ro("device", [](const GaussianField& f) { return device_name(f.device()); })
        .def_prop_ro("grid", &GaussianField::grid, nb::rv_policy::reference_internal)
        .def("__len__", &GaussianField::size)
        .def("components", [](const GaussianField& f) { return component_table(f.components()); })
        .def("gradients", [](const GaussianField& f) { return component_table(f.gradients()); })
        .def("trainable", [](const GaussianField& f) { return py::to_numpy(f.trainable()); })
        .def("set_trainable", [](GaussianField& f, Mask a) {
            f.set_trainable({a.data(), a.size()}, location(a));
        }, "mask"_a.noconvert(), nb::call_guard<nb::gil_scoped_release>())
        .def("components_into", [](GaussianField& f, TableOutput a) {
            write_output(f, a, {f.size(), 10}, [&](double* x) { f.copy_components(x); });
        }, "out"_a.noconvert())
        .def("gradients_into", [](GaussianField& f, TableOutput a) {
            write_output(f, a, {f.size(), 10}, [&](double* x) { f.copy_gradients(x); });
        }, "out"_a.noconvert())
        .def("render_into", [](GaussianField& f, Output a) {
            write_output(f, a, shape(f.grid()), [&](float* x) { f.render_into(x); });
        }, "out"_a.noconvert())
        .def("extract_frozen_into", [](GaussianField& f, Output a) {
            std::size_t removed = 0;
            write_output(f, a, shape(f.grid()), [&](float* x) { removed = f.extract_frozen_into(x); });
            return removed;
        }, "out"_a.noconvert())
        .def("forward_into", [](GaussianField& f, const Operator& op, Output a) {
            write_output(f, a, op.sinogram, [&](float* y) { f.forward(op.plan, y); });
        }, "plan"_a, "out"_a.noconvert())
        .def("render", [](GaussianField& f) {
            auto out = py::new_array(shape(f.grid()));
            nb::gil_scoped_release release;
            const float* x = f.render();
            if (f.device() == Device::CPU) std::copy_n(x, out.size(), out.data());
#ifdef VC_TOMOGRAPHY_WITH_CUDA
            else VC_TOMOGRAPHY_CUDA_CHECK(cudaMemcpy(out.data(), x, out.size()*sizeof(float), cudaMemcpyDeviceToHost));
#endif
            return out;
        })
        .def("forward", [](GaussianField& f, const Operator& op) {
            auto out = py::new_array(op.sinogram);
            nb::gil_scoped_release release;
            staged(f.device(), [&](float* y) { f.forward(op.plan, y); }, from_device(out.data(), out.size()));
            return out;
        }, "plan"_a)
        .def("backward", [](GaussianField& f, const Operator& op, Cotangent a, std::uint8_t groups) {
            backward(f, a, op.sinogram, [&](const float* x) { f.backward(op.plan, x, groups); });
        }, "plan"_a, "derivative"_a, "groups"_a = int(GaussianAll))
        .def("backward_volume", [](GaussianField& f, Cotangent a, std::uint8_t groups) {
            backward(f, a, shape(f.grid()), [&](const float* x) { f.backward_volume(x, groups); });
        }, "derivative"_a, "groups"_a = int(GaussianAll))
        .def("step", &GaussianField::step, "optimizer"_a, nb::call_guard<nb::gil_scoped_release>())
        .def("reset_optimizer", &GaussianField::reset_optimizer)
        .def("snapshot", &GaussianField::snapshot, nb::kw_only(), "include_gradient"_a = false,
             nb::call_guard<nb::gil_scoped_release>())
        .def("restore", &GaussianField::restore, "checkpoint"_a, nb::call_guard<nb::gil_scoped_release>())
        .def("compare_gradient", [](const GaussianField& f, const GaussianCheckpoint& reference,
                                    bool positive, double min_diagonal) {
            std::array<GaussianGradientComparison, 3> results;
            {
                nb::gil_scoped_release release;
                results = f.compare_gradient(reference, positive, min_diagonal);
            }
            const char* names[] = {"amplitude", "position", "covariance"};
            nb::dict groups;
            for (std::size_t j = 0; j < results.size(); ++j) {
                const auto& r = results[j];
                const double a = std::sqrt(r.squared), b = std::sqrt(r.reference_squared);
                nb::dict stats;
                stats["norm"] = a;
                stats["reference_norm"] = b;
                stats["dot"] = r.dot;
                stats["max_abs"] = r.max_abs;
                stats["cosine"] = a && b ? nb::cast(r.dot / a / b) : nb::none();
                groups[names[j]] = stats;
            }
            return groups;
        }, "reference"_a, nb::kw_only(), "positive"_a = false, "min_diagonal"_a = 0.)
        .def("adapt", [](GaussianField& f, double prune, double split, double merge, double shift, std::size_t cap) {
            GaussianEdits edits;
            {
                nb::gil_scoped_release release;
                edits = f.adapt({prune, split, merge, shift, cap});
            }
            nb::dict result;
            result["pruned"] = edits.pruned;
            result["split"] = edits.split;
            result["merged"] = edits.merged;
            return result;
        }, nb::kw_only(), "prune_below"_a = -1., "split_above"_a = -1., "merge_within"_a = -1.,
           "displacement"_a = .5, "max_components"_a = 0);

    nb::class_<GaussianProjection>(m, "GaussianProjection")
        .def_prop_ro("device", [](const GaussianProjection& p) { return device_name(p.device()); })
        .def_prop_ro("grid", &GaussianProjection::grid, nb::rv_policy::reference_internal)
        .def_prop_ro("nbytes", &GaussianProjection::bytes)
        .def("score", [](GaussianProjection& p, nb::object loss) {
            auto fn = objective(nb::cast(&p, nb::rv_policy::reference), loss);
            nb::gil_scoped_release release;
            return p.score(fn);
        }, "loss"_a = nb::none())
        .def("adjoint_into", [](GaussianProjection& p, Output out, nb::object loss) {
            auto fn = objective(nb::cast(&p, nb::rv_policy::reference), loss);
            double value = 0;
            write_output(p, out, shape(p.grid()), [&](float* dx) { value = p.adjoint_into(dx, fn); });
            return value;
        }, "out"_a.noconvert(), nb::kw_only(), "loss"_a = nb::none());

    nb::class_<Batch>(m, "GaussianBatch")
        .def(nb::init<const std::vector<Scan>&>(), "scans"_a)
        .def_prop_ro("device", [](const Batch& b) { return device_name(b.batch->device()); })
        .def_prop_ro("grid", [](const Batch& b) -> const Grid& { return b.batch->grid(); },
                     nb::rv_policy::reference_internal)
        .def("project", [](Batch& b, GaussianField& f) {
            nb::gil_scoped_release release;
            return b.batch->project(f);
        }, "field"_a, nb::keep_alive<0, 1>())
        .def("project_volume", [](Batch& b, Cotangent x) {
            require_shape(x, shape(b.batch->grid()));
            nb::gil_scoped_release release;
            if (location(x) != b.batch->device()) throw Error("expected volume on the batch device");
            auto p = b.batch->project_volume(x.data());
            py::finish_device(b.batch->device());
            return p;
        }, "volume"_a.noconvert(), nb::keep_alive<0, 1>())
        .def("differentiate_volume_into", [](Batch& b, Cotangent x, Output out, nb::object loss) {
            auto fn = objective(nb::cast(&b, nb::rv_policy::reference), loss);
            require_shape(x, shape(b.batch->grid()));
            double value = 0;
            write_output(*b.batch, out, shape(b.batch->grid()), [&](float* dx) {
                if (!py::same_device(x, out)) throw Error("expected volume on the batch device");
                value = b.batch->differentiate_volume_into(x.data(), dx, fn);
            });
            return value;
        }, "volume"_a.noconvert(), "out"_a.noconvert(), nb::kw_only(), "loss"_a = nb::none())
        .def("differentiate", [](Batch& b, GaussianField& f, nb::object loss, std::uint8_t groups) {
            auto fn = objective(nb::cast(&b, nb::rv_policy::reference), loss);
            nb::gil_scoped_release release;
            return b.batch->differentiate(f, fn, groups);
        }, "field"_a, nb::kw_only(), "loss"_a = nb::none(), "groups"_a = int(GaussianAll))
        .def("optimize", [](Batch& b, GaussianField& f, const GaussianOptimizer& opt,
                            const std::vector<std::uint8_t>& schedule, nb::object loss) {
            auto fn = objective(nb::cast(&b, nb::rv_policy::reference), loss);
            nb::gil_scoped_release release;
            return b.batch->optimize(f, opt, schedule, fn);
        }, "field"_a, "optimizer"_a, "schedule"_a, nb::kw_only(), "loss"_a = nb::none());
}
