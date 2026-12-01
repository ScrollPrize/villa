#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <stdexcept>
#include <vector>

#include "vc/lasagna/LasagnaNormalSampler.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace {
// Own the dataset for the sampler lifetime. Loading, decoding and interpolation
// use the same native implementation as the C++ consumers.
class NormalSampler {
    vc::lasagna::LasagnaDataset dataset_;
    vc::lasagna::LasagnaNormalSampler sampler_;
public:
    NormalSampler(const std::string& manifest, const std::string& cacheRoot, const std::string& source)
        : dataset_(load(manifest,cacheRoot,source)),
          sampler_(dataset_) {}

    static vc::lasagna::LasagnaDataset load(const std::string& manifest,
            const std::string& cacheRoot,const std::string& source) {
        auto dataset=vc::lasagna::LasagnaDataset::openLocation(manifest,options(cacheRoot));
        if(source=="fiber") return vc::lasagna::fiberSheetNormalDataset(dataset);
        if(source!="lasagna") throw std::invalid_argument("normal_source must be lasagna or fiber");
        return dataset;
    }

    static vc::lasagna::LasagnaDatasetOpenOptions options(const std::string& root) {
        vc::lasagna::LasagnaDatasetOpenOptions result;
        result.remoteCacheRoot = root;
        result.workingToBaseScale = 1.0;
        return result;
    }

    nb::tuple sample(nb::ndarray<const float, nb::numpy, nb::ndim<2>, nb::c_contig> points,
                     int threads) {
        if (points.shape(1) != 3 || threads < 1)
            throw std::invalid_argument("expected [N,3] base XYZ points and threads >= 1");
        const size_t count = points.shape(0);
        auto np = nb::module_::import_("numpy");
        auto normals = np.attr("empty")(nb::make_tuple(count, 3), "dtype"_a="float32");
        auto valid = np.attr("empty")(count, "dtype"_a="bool");
        auto output = nb::cast<nb::ndarray<float, nb::numpy, nb::c_contig>>(normals);
        auto flags = nb::cast<nb::ndarray<bool, nb::numpy, nb::c_contig>>(valid);
        {
            nb::gil_scoped_release release;
            std::vector<cv::Vec3f> xyz(count);
            for (size_t i = 0; i < count; ++i)
                xyz[i] = {points.data()[3*i], points.data()[3*i+1], points.data()[3*i+2]};
            std::vector<vc::lasagna::LasagnaNormalSampler::FloatNormalSample> samples;
            (void)sampler_.sampleNormalBatch(xyz, threads, samples);
            for (size_t i = 0; i < count; ++i) {
                flags.data()[i] = samples[i].valid;
                for (int axis = 0; axis < 3; ++axis)
                    output.data()[3*i+axis] = samples[i].normal[axis];
            }
        }
        return nb::make_tuple(normals, valid);
    }
};
}

void bindNormalSampler(nb::module_& m) {
    nb::class_<NormalSampler>(m, "NormalSampler",
        "Native Lasagna normals in base XYZ coordinates, read through vc_reader.")
        .def(nb::init<const std::string&, const std::string&, const std::string&>(),
             "manifest"_a, "cache_root"_a="", "normal_source"_a="lasagna",
             nb::call_guard<nb::gil_scoped_release>())
        .def("sample", &NormalSampler::sample, "points_xyz"_a, "threads"_a=1,
             "Return (unit normals XYZ, validity) through native interpolation.");
}

#ifdef VC_NORMAL_SAMPLER_MODULE
NB_MODULE(_normal_sampler, m)
{
    bindNormalSampler(m);
    m.attr("NormalSampler").attr("__module__") = "vc.volume";
}
#endif
