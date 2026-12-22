// Python bindings of vc_tomography/fast_scan.hpp
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "ndarray_utils.hpp"
#include "vc_tomography/fast_scan.hpp"

namespace nb = nanobind;
using namespace nb::literals;
using namespace vc_tomography;
using vc_tomography::py::require;

namespace {
using Image = nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Stack = nb::ndarray<const float, nb::ndim<3>, nb::c_contig, nb::device::cpu>;

DetectorNoise noise_of(const std::vector<float>& gain, float floor, const std::vector<std::pair<float, float>>& smooth) {
    require(smooth.size() <= 2, "smooth: at most two (share, spacing)");
    DetectorNoise n;
    n.gain = gain, n.floor = floor;
    for (std::size_t i = 0; i < smooth.size(); ++i) n.smooth_share[i] = smooth[i].first, n.smooth_spacing[i] = smooth[i].second;
    return n;
}
std::vector<float> dark_of(const calibration::Scan& scan, const Image& dark) {
    require(dark.shape(0) == static_cast<std::size_t>(scan.rows) && dark.shape(1) == static_cast<std::size_t>(scan.cols), "dark does not match the detector");
    return {dark.data(), dark.data() + dark.size()};
}
nb::dict dict_of(const FastScanRecord& r) {
    nb::dict d;
    d["views"] = r.views, d["clipped"] = r.clipped, d["weights"] = nb::cast(r.weights), d["recorded_variance"] = r.recorded_variance;
    d["added_photon"] = r.added_photon, d["added_floor"] = r.added_floor, d["shared"] = r.shared;
    return d;
}
FrameRows rows_of(const calibration::Scan& scan, const std::string& band) { return band.empty() ? whole_frames(scan) : fetched_rows(scan, band); }
}  // namespace

void bind_fast_scan(nb::module_& m) {
    m.def("exposure_arc_weights", &exposure_arc_weights, "gates"_a, "duty"_a,
          "(frame offset, weight) of a view `gates` recorded gates long, each `duty` of a frame period. (vc_tomography::exposure_arc_weights)");
    m.def("fast_scan_views", &fast_scan_views, "scan"_a, "first"_a, "count"_a, "speed"_a, "index"_a = 0, "phase"_a = nb::none(),
          "The projections that angle_subset='index/speed' reads of [first, first + count). phase: fast_scan_phase of the scan that sets the "
          "grid (a mosaic's anchor), else this scan's. (vc_tomography::fast_scan_views)");
    m.def("fast_scan_phase", &fast_scan_phase, "scan"_a, "first"_a, "count"_a,
          "The phase of these projections' angle grid, for fast_scan_views of a mosaic's other scans. (vc_tomography::fast_scan_phase)");
    m.def("simulate_fast_scan",
          [](const calibration::Scan& scan, const std::string& root, const std::string& output, const Image& dark, const std::vector<std::int64_t>& views, int speed,
             double exposure, double duty, const std::vector<float>& gain, float floor, const std::vector<std::pair<float, float>>& smooth, std::uint32_t seed,
             std::optional<double> shared, const std::optional<Stack>& correction, const std::vector<int>& correction_rows, bool band, int threads) {
              FastScanOptions o;
              o.speed = speed, o.exposure = exposure, o.duty = duty, o.noise = noise_of(gain, floor, smooth), o.seed = seed, o.shared = shared, o.threads = threads;
              AttenuationCorrection c;
              if (correction) {
                  require(correction->shape(0) == views.size() && correction->shape(2) == static_cast<std::size_t>(scan.cols), "correction must be (views, rows, cols)");
                  c.values = correction->data(), c.rows = static_cast<int>(correction->shape(1)), c.first_row = correction_rows;
              }
              const auto d = dark_of(scan, dark);
              FastScanRecord r;
              { nb::gil_scoped_release nogil; r = simulate_fast_scan(scan, rows_of(scan, band ? root : ""), root, output, d, views, o, c); }
              return dict_of(r);
          },
          "scan"_a, "root"_a, "output"_a, "dark"_a, "views"_a, "speed"_a, "exposure"_a, "duty"_a, "gain"_a, "floor"_a = 0.f, "smooth"_a = std::vector<std::pair<float, float>>{},
          "seed"_a = 0, "shared"_a = nb::none(), "correction"_a = nb::none(), "correction_rows"_a = std::vector<int>{}, "band"_a = false, "threads"_a = 0,
          "Write a scan `speed` times faster at `exposure` times the exposure time, made from this one, below `output` with the paths it has below "
          "`root`. band: root is a fetch_band folder. Reconstruct it with angle_subset. (vc_tomography::simulate_fast_scan)");
    m.def("add_frame_noise",
          [](const calibration::Scan& scan, const std::string& root, const std::string& output, const Image& dark, const std::vector<std::int64_t>& views,
             const std::vector<float>& gain, float floor, const std::vector<std::pair<float, float>>& smooth, std::uint32_t seed, bool band, int threads) {
              const auto n = noise_of(gain, floor, smooth);
              const auto d = dark_of(scan, dark);
              FastScanRecord r;
              { nb::gil_scoped_release nogil; r = add_frame_noise(scan, rows_of(scan, band ? root : ""), root, output, d, views, n, seed, threads); }
              return dict_of(r);
          },
          "scan"_a, "root"_a, "output"_a, "dark"_a, "views"_a, "gain"_a, "floor"_a = 0.f, "smooth"_a = std::vector<std::pair<float, float>>{}, "seed"_a = 0,
          "band"_a = false, "threads"_a = 0,
          "Write these projections with one more frame's noise, by the numbers simulate_fast_scan shares at the same seed: what a reference made "
          "from frames a longer arc was summed from needs. (vc_tomography::add_frame_noise)");
}
