#include "vc_tomography/notebook.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;
using namespace vc_tomography::notebook;
using namespace nb::literals;

void bind_notebook(nb::module_& m) {
    nb::class_<Experiment>(m, "NotebookExperiment")
        .def_ro("directory", &Experiment::directory)
        .def_ro("page", &Experiment::page)
        .def_ro("modified_ns", &Experiment::modified_ns)
        .def_ro("images", &Experiment::images)
        .def_ro("previews", &Experiment::previews)
        .def_ro("notes", &Experiment::notes)
        .def_ro("results", &Experiment::results);
    nb::class_<Catalog>(m, "NotebookCatalog")
        .def_ro("page", &Catalog::page)
        .def_ro("notes", &Catalog::notes)
        .def_ro("experiments", &Catalog::experiments);
    m.def("check_notebook_image", &check_image, "path"_a, nb::call_guard<nb::gil_scoped_release>());
    using Image = nb::ndarray<nb::numpy, nb::ro, nb::c_contig, nb::device::cpu>;
    m.def("write_notebook_image", [](const std::string& path, Image image, std::optional<double> pixel_um) {
        if (image.ndim() != 2 && image.ndim() != 3)
            throw nb::value_error("expected (height, width) or (height, width, channels)");
        const auto channels = image.ndim() == 3 ? image.shape(2) : 1;
        if (!channels || channels > 4) throw nb::value_error("expected 1 to 4 channels");
        const auto dtype = nb::cast<std::string>(image.cast().attr("dtype").attr("str"));
        nb::gil_scoped_release release;
        write_image(path, image.data(), dtype, image.shape(0), image.shape(1), int(channels), pixel_um);
    }, "path"_a, "image"_a.noconvert(), "pixel_um"_a = nb::none());
    m.def("discover_notebook", &discover, "root"_a, nb::call_guard<nb::gil_scoped_release>());
}
