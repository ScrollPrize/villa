#include "ndarray_utils.hpp"
#include "vc_tomography/projection_cache.hpp"

#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/vector.h>

#include <limits>

namespace nb = nanobind;
using namespace nb::literals;
using namespace vc_tomography;
using namespace vc_tomography::py;

namespace {
template<class T, int N = 1>
using Array = nb::ndarray<const T, nb::ndim<N>, nb::c_contig, nb::device::cpu>;
using Frames = Array<std::int64_t>;
using Rows = Array<std::int32_t>;
using Strip = Array<float, 3>;

template<class A>
auto view(const A& a) { return std::span(a.data(), a.size()); }

int dimension(std::size_t n) {
    if (!n || n > std::numeric_limits<int>::max()) throw Error("projection cache: invalid strip dimensions");
    return static_cast<int>(n);
}

HostOut output(Frames f, Rows r, int height, int columns) {
    if (f.size() != r.size() || height <= 0 || columns <= 0 ||
        f.size() > std::numeric_limits<std::int64_t>::max() / sizeof(float) / height / columns)
        throw Error("projection cache: invalid row dimensions or frame count");
    return new_array({f.size(), static_cast<std::size_t>(height), static_cast<std::size_t>(columns)});
}
}  // namespace

void bind_projection_cache(nb::module_& m) {
    nb::class_<ProjectionCache>(m, "ProjectionCache",
            "Shared projection files and processed rows. Use int64 frame numbers, int32 starting rows and C-contiguous float32 strips.")
        .def(nb::new_([](const std::string& directory, bool offline, std::uint64_t max_bytes, std::uint64_t min_free_bytes) {
            nb::gil_scoped_release release;
            return std::make_shared<ProjectionCache>(directory, offline, max_bytes, min_free_bytes);
        }), "directory"_a, "offline"_a = false, "max_bytes"_a = std::uint64_t{32} << 30,
            "min_free_bytes"_a = std::uint64_t{16} << 30)
        .def_prop_ro("directory", &ProjectionCache::directory)
        .def_prop_ro("offline", &ProjectionCache::offline)
        .def_prop_ro("read_only", &ProjectionCache::read_only)
        .def("row_keys", &ProjectionCache::row_keys, nb::call_guard<nb::gil_scoped_release>(),
             "List the processed (key, columns) pairs in this cache.")
        .def("stats", [](const ProjectionCache& cache) {
            ProjectionCacheStats s;
            { nb::gil_scoped_release release; s = cache.stats(); }
            nb::dict d;
            d["stored_bytes"] = s.stored_bytes;
            d["indexed_bytes"] = s.indexed_bytes;
            d["indexed_files"] = s.indexed_files;
            d["hit_bytes"] = s.hit_bytes;
            d["fetched_bytes"] = s.fetched_bytes;
            d["written_bytes"] = s.written_bytes;
            d["bypassed_bytes"] = s.bypassed_bytes;
            return d;
        })
        .def("index_mirror", &ProjectionCache::index_mirror, "url_prefix"_a, "directory"_a,
             nb::call_guard<nb::gil_scoped_release>(), "Mount an immutable _ranges.log snapshot. Its gaps always raise.")
        .def("index_rows", [](ProjectionCache& cache, const std::string& key, Frames f, Rows r, int height, int columns,
                              const std::string& file, std::int64_t offset) {
            nb::gil_scoped_release release;
            cache.index_rows(key, view(f), view(r), height, columns, file, offset);
        }, "key"_a, "frames"_a.noconvert(), "row0"_a.noconvert(), "height"_a, "columns"_a, "file"_a, "data_offset"_a = 0,
           "Register an existing immutable file with a contiguous [frame, row, column] array at data_offset.")
        .def("index_npy", [](ProjectionCache& cache, const std::string& key, Frames f, Rows r, const std::string& file) {
            const auto a = nb::module_::import_("numpy").attr("load")(file, "mmap_mode"_a = "r", "allow_pickle"_a = false);
            Strip values;
            if (!nb::try_cast(a, values, false) || values.shape(0) != f.size())
                throw Error("projection cache: expected a C-contiguous float32 .npy strip per frame");
            const auto offset = nb::cast<std::int64_t>(a.attr("offset"));
            nb::gil_scoped_release release;
            cache.index_rows(key, view(f), view(r), dimension(values.shape(1)), dimension(values.shape(2)), file, offset);
        }, "key"_a, "frames"_a.noconvert(), "row0"_a.noconvert(), "file"_a,
           "Register an existing immutable float32 .npy file without copying its pixels.")
        .def("store_rows", [](ProjectionCache& cache, const std::string& key, Frames f, Rows r, Strip values) {
            if (values.shape(0) != f.size()) throw Error("projection cache: expected one strip per frame");
            nb::gil_scoped_release release;
            return cache.store_rows(key, view(f), view(r), dimension(values.shape(1)), dimension(values.shape(2)), view(values));
        }, "key"_a, "frames"_a.noconvert(), "row0"_a.noconvert(), "values"_a.noconvert(),
           "Store only missing rows. Conflicts raise. Returns False if over budget.")
        .def("contains_rows", [](const ProjectionCache& cache, const std::string& key, Frames f, Rows r, int height, int columns) {
            std::vector<std::uint8_t> mask;
            { nb::gil_scoped_release release; mask = cache.contains_rows(key, view(f), view(r), height, columns); }
            auto a = new_array_t<bool>({mask.size()});
            std::copy(mask.begin(), mask.end(), a.data());
            return a;
        }, "key"_a, "frames"_a.noconvert(), "row0"_a.noconvert(), "height"_a, "columns"_a,
           "One boolean per requested frame, true when its whole row window is available.")
        .def("read_rows", [](const ProjectionCache& cache, const std::string& key, Frames f, Rows r, int height, int columns) {
            auto out = output(f, r, height, columns);
            nb::gil_scoped_release release;
            cache.read_rows(key, view(f), view(r), height, columns, view(out));
            return out;
        }, "key"_a, "frames"_a.noconvert(), "row0"_a.noconvert(), "height"_a, "columns"_a,
           "Read exact float32 rows in request order. Missing data raises an exception.")
        .def("get_or_compute_rows", [](ProjectionCache& cache, const std::string& key, Frames f, Rows r,
                                       int height, int columns, nb::callable compute) {
            auto out = output(f, r, height, columns);
            nb::gil_scoped_release release;
            cache.get_or_compute_rows(key, view(f), view(r), height, columns, view(out),
                [&](auto frames, auto rows, std::span<float> dst) {
                    nb::gil_scoped_acquire gil;
                    const auto a = compute(to_numpy(frames), to_numpy(rows));
                    Strip values;
                    if (!nb::try_cast(a, values, false) || values.shape(0) != frames.size() ||
                        values.shape(1) != static_cast<std::size_t>(height) || values.shape(2) != static_cast<std::size_t>(columns))
                        throw Error("projection cache: compute must return contiguous float32 [missing, height, columns]");
                    std::memcpy(dst.data(), values.data(), dst.size_bytes());
                });
            return out;
        }, "key"_a, "frames"_a.noconvert(), "row0"_a.noconvert(), "height"_a, "columns"_a, "compute"_a,
           "Return all requested strips. Call compute(frames, row0) only for incomplete windows and save any new rows.");

    m.def("set_projection_cache", &set_projection_cache, "cache"_a.none(),
          "Choose the process-wide cache before opening readers. Pass None to disable.");
    m.def("projection_cache", &projection_cache, "The shared projection cache, or None if disabled.");
}
