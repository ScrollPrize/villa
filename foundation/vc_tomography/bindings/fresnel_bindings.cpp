#include "device_arrays.hpp"
#include "../src/common/block_spectra_core.hpp"
#include "vc_tomography/fresnel.hpp"
#include <climits>
#include <nanobind/stl/pair.h>

namespace nb = nanobind;
using namespace nb::literals;
using namespace vc_tomography;
using projection::FresnelResponse;

namespace {
using Input = nb::ndarray<const float, nb::c_contig>;
using Output = nb::ndarray<float, nb::c_contig>;

template<class A, class... B>
int validate(const FresnelResponse& op, const A& a, const B&... rest) {
    const auto n = a.ndim();
    py::require(n >= 2 && a.shape(n-2) == std::size_t(op.rows()) && a.shape(n-1) == std::size_t(op.cols()),
                "fresnel: input must end in the detector shape");
    const auto matches = [&](const auto& b) {
        return b.ndim() == n && std::equal(a.shape_ptr(), a.shape_ptr()+n, b.shape_ptr()) && py::same_device(a,b);
    };
    py::require((matches(rest) && ...), "fresnel: expected matching shapes and devices");
    const auto frames = a.size() / (std::size_t(op.rows()) * op.cols());
    py::require(frames > 0 && frames <= INT_MAX, "fresnel: invalid frame count");
    return int(frames);
}

template<class... Buffers>
void separate(const Output& out, const Buffers&... buffers) {
    const auto bytes = out.size() * sizeof(float);
    py::require((!block_spectra_core::overlaps(out.data(), bytes, buffers.data(), bytes) && ...),
                "fresnel: outputs must not overlap any other buffer");
}

template<class F>
void on_device(FresnelResponse& op, const Input& a, F run) {
    nb::gil_scoped_release release;
    py::require(py::location(a) == op.device(), "fresnel: arrays must be on the plan device");
    run();
    py::finish_device(op.device());
}
} // namespace

void bind_fresnel(nb::module_& m) {
    nb::class_<FresnelResponse>(m, "FresnelResponse")
        .def("__init__", [](FresnelResponse* self, int rows, int cols, double energy, double distance,
                             double pixel, int padding, const std::string& device) {
            new (self) FresnelResponse(rows, cols, energy, distance, pixel, padding, parse_device(device, true));
        }, "rows"_a, "cols"_a, "energy_kev"_a, "distance_m"_a, "pixel_size_m"_a, "padding"_a, "device"_a)
        .def("apply", [](FresnelResponse& op, py::HostIn a, py::HostIn b) {
            const int n = validate(op,a,b);
            auto y = py::new_array(py::shape_of(a));
            nb::gil_scoped_release release;
            op.apply(a.data(), b.data(), y.data(), n);
            return y;
        }, "absorption"_a.noconvert(), "refraction"_a.noconvert())
        .def("jvp", [](FresnelResponse& op, py::HostIn a, py::HostIn b, py::HostIn da, py::HostIn db) {
            const int n = validate(op,a,b,da,db);
            auto y = py::new_array(py::shape_of(a));
            nb::gil_scoped_release release;
            op.jvp(a.data(), b.data(), da.data(), db.data(), y.data(), n);
            return y;
        }, "absorption"_a.noconvert(), "refraction"_a.noconvert(), "da"_a.noconvert(), "db"_a.noconvert())
        .def("adjoint", [](FresnelResponse& op, py::HostIn a, py::HostIn b, py::HostIn v) {
            const int n = validate(op,a,b,v);
            auto da = py::new_array(py::shape_of(a)), db = py::new_array(py::shape_of(a));
            {
                nb::gil_scoped_release release;
                op.adjoint(a.data(), b.data(), v.data(), da.data(), db.data(), n);
            }
            return std::make_pair(da,db);
        }, "absorption"_a.noconvert(), "refraction"_a.noconvert(), "residual"_a.noconvert())
        .def("apply_into", [](FresnelResponse& op, Input a, Input b, Output y) {
            const int n = validate(op,a,b,y);
            separate(y,a,b);
            on_device(op,a,[&] { op.apply(a.data(), b.data(), y.data(), n, op.device()); });
        }, "absorption"_a.noconvert(), "refraction"_a.noconvert(), "out"_a.noconvert())
        .def("jvp_into", [](FresnelResponse& op, Input a, Input b, Input da, Input db, Output y) {
            const int n = validate(op,a,b,da,db,y);
            separate(y,a,b,da,db);
            on_device(op,a,[&] { op.jvp(a.data(), b.data(), da.data(), db.data(), y.data(), n, op.device()); });
        }, "absorption"_a.noconvert(), "refraction"_a.noconvert(), "da"_a.noconvert(), "db"_a.noconvert(),
           "out"_a.noconvert())
        .def("adjoint_into", [](FresnelResponse& op, Input a, Input b, Input v, Output da, Output db) {
            const int n = validate(op,a,b,v,da,db);
            separate(da,a,b,v,db);
            separate(db,a,b,v);
            on_device(op,a,[&] { op.adjoint(a.data(), b.data(), v.data(), da.data(), db.data(), n, op.device()); });
        }, "absorption"_a.noconvert(), "refraction"_a.noconvert(), "residual"_a.noconvert(),
           "da"_a.noconvert(), "db"_a.noconvert());
}
