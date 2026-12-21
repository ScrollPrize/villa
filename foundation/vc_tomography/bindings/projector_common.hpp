#pragma once

#include "device_arrays.hpp"
#include "vc_tomography/gaussians.hpp"
#include "../src/common/staged.hpp"
#include "../src/common/block_spectra_core.hpp"

namespace vc_tomography::projection::bindings {
namespace nb = nanobind;
using Table = nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
inline std::vector<Gaussian> components(Table table) {
    py::require(table.shape(1) == 10, "Gaussians require an (n, 10) table of peak, XYZ and lower triangle");
    std::vector<Gaussian> out(table.shape(0));
    for (std::size_t i = 0; i < out.size(); ++i) std::copy_n(table.data() + 10*i, 10, out[i].v);
    return out;
}
inline auto component_table(std::span<const Gaussian> g) {
    auto out = py::new_array_t<double>({g.size(), 10});
    for (std::size_t i = 0; i < g.size(); ++i) std::copy_n(g[i].v, 10, out.data() + 10*i);
    return out;
}

inline std::vector<std::size_t> shape(const Detector& d) { return {d.views.size(), std::size_t(d.rows), std::size_t(d.cols)}; }
inline std::vector<std::size_t> shape(const Grid& g) { return {g.shape.begin(), g.shape.end()}; }

template<class A>
void require_shape(const A& a, const std::vector<std::size_t>& dims,
                   const char* message = "Gaussian array or derivative shape mismatch") {
    py::require(a.ndim() == dims.size() && std::equal(dims.begin(), dims.end(), a.shape_ptr()), message);
}

using py::location;
#ifdef VC_TOMOGRAPHY_WITH_CUDA
using py::synchronize;
#endif

template<class Run>
void apply_device(Device device, nb::ndarray<const float, nb::c_contig> in, nb::ndarray<float, nb::c_contig> out,
                  Run run) {
    nb::gil_scoped_release release;
    py::require(py::same_device(in, out) && location(in) == device, "both arrays must be on the plan device");
    // Disallow partially overlapping views as well as identical pointers.
    py::require(!block_spectra_core::overlaps(in.data(), in.size()*sizeof(float), out.data(), out.size()*sizeof(float)),
                "input and output must not overlap");
    run(in.data(), out.data());
    py::finish_device(device);
}

struct Operator {
    using Input = nb::ndarray<const float, nb::c_contig>;
    using Output = nb::ndarray<float, nb::c_contig>;
    Projector plan;
    std::vector<std::size_t> volume, sinogram;

    Operator(const Acquisition& a, const std::string& text, const Grid& g, const Detector& d, const std::string& dev,
             int bin, const std::vector<int>& groups, int taps, bool bidirectional, const std::vector<double>& gaussian)
        : plan(a, parse_geometry(a, text), g, d, parse_device(dev, true), bin, groups, taps, bidirectional, gaussian),
          volume(shape(g)), sinogram(shape(d)) {}

    void run(const float* src, float* dst, bool adjoint, bool transmission, std::span<const float> gain) const {
        if (adjoint) plan.filtered_backproject(src, dst, gain);
        else if (transmission) plan.transmission(src, dst);
        else plan.forward(src, dst);
    }

    py::HostOut apply(py::HostIn in, bool adjoint, bool transmission, std::span<const float> gain = {}) const {
        py::require(py::shape_of(in) == (adjoint ? sinogram : volume), "projector: input shape does not match plan");
        auto out = py::new_array(adjoint ? volume : sinogram);
        nb::gil_scoped_release release;
        staged(plan.device(), [&](const float* src, float* dst) {
            run(src, dst, adjoint, transmission, gain);
        }, to_device(in.data(), in.size()), from_device(out.data(), out.size()));
        return out;
    }

    void apply_into(Input in, Output out, bool adjoint, std::span<const float> gain = {}) const {
        require_shape(in, adjoint ? sinogram : volume, "projector: input shape does not match plan");
        require_shape(out, adjoint ? volume : sinogram, "projector: output shape does not match plan");
        apply_device(plan.device(), in, out, [&](const float* x, float* y) { run(x, y, adjoint, false, gain); });
    }

    std::vector<std::size_t> sample_shape() const {
        auto dims = sinogram;
        dims.insert(dims.begin(), plan.samples());
        return dims;
    }

    void sample(const float* src, float* dst, bool adjoint) const {
        if (adjoint) plan.adjoint_samples(src, dst);
        else plan.forward_samples(src, dst);
    }

    py::HostOut samples(py::HostIn in, bool adjoint) const {
        const auto dims = sample_shape();
        require_shape(in, adjoint ? dims : volume, "projector: sampled input shape does not match plan");
        auto out = py::new_array(adjoint ? volume : dims);
        nb::gil_scoped_release release;
        staged(plan.device(), [&](const float* src, float* dst) { sample(src, dst, adjoint); },
               to_device(in.data(), in.size()), from_device(out.data(), out.size()));
        return out;
    }

    void samples_into(Input in, Output out, bool adjoint) const {
        const auto dims = sample_shape();
        require_shape(in, adjoint ? dims : volume, "projector: sampled input shape does not match plan");
        require_shape(out, adjoint ? volume : dims, "projector: sampled output shape does not match plan");
        apply_device(plan.device(), in, out, [&](const float* x, float* y) { sample(x, y, adjoint); });
    }
};

using Scan = std::tuple<const Operator*, py::HostIn, std::optional<py::HostIn>, double>;
inline std::vector<JointScan> blocks(const std::vector<Scan>& inputs) {
    std::vector<JointScan> scans;
    for (const auto& [op, values, weights, weight] : inputs) {
        py::require(op && py::shape_of(values) == op->sinogram, "projector: wrong joint measurement shape");
        if (weights) py::require(py::shape_of(*weights) == op->sinogram, "projector: wrong joint weight shape");
        scans.push_back({op->plan, {values.data(), values.size()},
                         weights ? std::span<const float>(weights->data(), weights->size()) : std::span<const float>{}, weight});
    }
    py::require(!scans.empty(), "projector: expected at least one scan");
    return scans;
}

}  // namespace vc_tomography::projection::bindings
