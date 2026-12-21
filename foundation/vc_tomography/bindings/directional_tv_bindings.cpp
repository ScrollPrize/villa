#include <nanobind/stl/array.h>
#include <nanobind/stl/tuple.h>

#include "device_arrays.hpp"
#include "vc_tomography/directional_tv.hpp"
#include "../src/common/staged.hpp"

namespace nb = nanobind;
using namespace nb::literals;
using namespace vc_tomography;

namespace {
using Input = nb::ndarray<const float, nb::c_contig>;
using Output = nb::ndarray<float, nb::c_contig>;

template <class A>
void require_volume(const DirectionalTV& tv, const A& a) {
    const auto s = tv.shape();
    py::require(a.ndim() == 3 && a.shape(0) == std::size_t(s[0]) && a.shape(1) == std::size_t(s[1]) &&
                a.shape(2) == std::size_t(s[2]), "directional TV: array shape does not match the volume");
}

// Arrays in host memory are staged through the device. Arrays already on the object's device are used in place.
template <class Run>
void with_input(DirectionalTV& tv, const Input& a, Run run) {
    require_volume(tv, a);
    nb::gil_scoped_release release;
    if (py::location(a) == tv.device()) run(a.data());
    else {
        py::require(py::location(a) == Device::CPU, "directional TV: array must be on the host or the object's device");
        staged(tv.device(), run, to_device(a.data(), a.size()));
    }
    py::finish_device(tv.device());
}

template <class Run>
void with_pair(DirectionalTV& tv, const Input& a, Output& out, Run run) {
    require_volume(tv, a);
    require_volume(tv, out);
    py::require(py::same_device(a, out), "directional TV: input and output must be on the same device");
    nb::gil_scoped_release release;
    if (py::location(a) == tv.device()) run(a.data(), out.data());
    else {
        py::require(py::location(a) == Device::CPU, "directional TV: arrays must be on the host or the object's device");
        staged(tv.device(), run, to_device(a.data(), a.size()), from_device(out.data(), out.size()));
    }
    py::finish_device(tv.device());
}
}  // namespace

void bind_directional_tv(nb::module_& m) {
    nb::class_<DirectionalTVWeights>(m, "DirectionalTVWeights")
        .def("__init__", [](DirectionalTVWeights* self, double tangent, double normal, double isotropic, double huber) {
            new (self) DirectionalTVWeights{tangent, normal, isotropic, huber};
        }, nb::kw_only(), "tangent"_a = 0., "normal"_a = 0., "isotropic"_a = 0., "huber"_a = 1e-3)
        .def_rw("tangent", &DirectionalTVWeights::tangent)
        .def_rw("normal", &DirectionalTVWeights::normal)
        .def_rw("isotropic", &DirectionalTVWeights::isotropic)
        .def_rw("huber", &DirectionalTVWeights::huber);

    nb::class_<DirectionalTV>(m, "DirectionalTV")
        .def("__init__", [](DirectionalTV* self, std::array<int, 3> shape, const std::string& device,
                            std::array<double, 3> difference_scale) {
            new (self) DirectionalTV(shape, parse_device(device, true), difference_scale);
        }, "shape"_a, nb::kw_only(), "device"_a = "auto", "difference_scale"_a = std::array<double, 3>{1., 1., 1.},
           "volume shape (z, y, x); difference_scale multiplies the x, y and z differences")
        .def_prop_ro("device", [](const DirectionalTV& tv) { return device_name(tv.device()); })
        .def_prop_ro("shape", &DirectionalTV::shape)
        .def_prop_ro("oriented", &DirectionalTV::oriented)
        .def("orient", [](DirectionalTV& tv, Input volume, double gradient_sigma, double integration_sigma, double floor,
                          int block_rows) {
            const StructureTensorOptions options{gradient_sigma, integration_sigma, floor, block_rows};
            with_input(tv, volume, [&](const float* x) { tv.orient(x, options); });
        }, "volume"_a.noconvert(), nb::kw_only(), "gradient_sigma"_a = .8, "integration_sigma"_a = 1.6, "floor"_a = 0.,
           "block_rows"_a = 0, "normals and confidences from the structure tensor of a volume")
        .def("clear_orientation", &DirectionalTV::clear_orientation)
        .def("orientation", [](const DirectionalTV& tv) {
            const auto s = tv.shape();
            const std::vector<std::size_t> dims{std::size_t(s[0]), std::size_t(s[1]), std::size_t(s[2])};
            auto normals = py::new_array_t<std::int8_t>({dims[0], dims[1], dims[2], 3});
            auto confidence = py::new_array_t<std::uint8_t>(dims);
            {
                nb::gil_scoped_release release;
                tv.orientation(normals.data(), confidence.data());
            }
            return nb::make_tuple(normals, confidence);
        }, "host copies (normals [z, y, x, 3] as x, y, z with 127 for one, confidence [z, y, x] with 255 for one)")
        .def("value", [](DirectionalTV& tv, Input volume, const DirectionalTVWeights& weights) {
            double value = 0;
            with_input(tv, volume, [&](const float* x) { value = tv.value(x, weights); });
            return value;
        }, "volume"_a.noconvert(), "weights"_a)
        .def("gradient_into", [](DirectionalTV& tv, Input volume, Output out, const DirectionalTVWeights& weights,
                                 bool with_value) {
            double value = 0;
            with_pair(tv, volume, out, [&](const float* x, float* g) { value = tv.gradient(x, g, weights, with_value); });
            return value;
        }, "volume"_a.noconvert(), "out"_a.noconvert(), "weights"_a, nb::kw_only(), "with_value"_a = true,
           "write dR/dvolume into out and return R (0 without with_value)")
        .def("prox_into", [](DirectionalTV& tv, Input volume, Output out, double step, const DirectionalTVWeights& weights,
                             int iterations, bool positive) {
            with_pair(tv, volume, out, [&](const float* x, float* u) { tv.prox(x, u, step, weights, iterations, positive); });
        }, "volume"_a.noconvert(), "out"_a.noconvert(), "step"_a, "weights"_a, nb::kw_only(), "iterations"_a = 8,
           "positive"_a = false, "argmin_u .5 |u - volume|^2 + step R(u), optionally with u >= 0")
        .def("release_scratch", &DirectionalTV::release_scratch);
}
