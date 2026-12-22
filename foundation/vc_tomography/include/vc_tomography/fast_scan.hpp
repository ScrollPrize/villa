#pragma once
// A faster scan made from a recorded one, in raw detector counts: fewer views, a longer arc a view, another exposure
// time. It is written as frame files next to a copy of the master, laid out as the source's, so that every step of the
// package (flat fields, filters, geometry, reconstruction) runs on it as on a recording. Frames that are not views of
// the faster scan are holes in the files (they read as zeros): reconstruct with angle_subset="I/speed".
//
// The sample turns `speed` times faster and each view is exposed `exposure` times as long, at the same frame rate:
//   * a view sweeps gates = speed x exposure times the recorded arc. With one gate the recorded motion is right as it
//     is. A longer arc is a weighted sum of the neighbouring frames, in counts at fixed detector rows. Each frame
//     brings the blur of its own gate, so the weights sum the positions of `gates` gates end to end
//     (exposure_arc_weights). The sum's response is within 0.02 of the long gate's up to 0.3 cycles a frame and
//     within 0.08 above. Detail that turns further between two frames (fine detail far from the axis) cannot be made
//     from the frames; AttenuationCorrection takes what a projector says is missing there.
//   * a view has the noise of its counts, at the source's level (the source's flats stay valid):
//     variance = gain x signal / exposure + floor / exposure^2. The frames bring sum(weights^2) of one exposure's;
//     the rest is added.
//
// Judging a longer arc against a reconstruction of frames it was summed from: the two share those frames' noise.
// `shared` of the added noise is made per source frame and goes through the same weights as the recorded noise, and
// add_frame_noise writes the source's own frames with those same numbers added. The covariance of the simulated
// scan's reconstruction with (reconstruction of the frames with the numbers - reconstruction without) over `shared`
// is then an estimate of what the recorded noise alone contributes.
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "vc_tomography/calibration/scan.hpp"

namespace vc_tomography {

// Noise of one recorded frame [counts]: variance gain x (counts above the dark) + floor. gain: one value, or one per
// equal group of columns (interpolated between the groups' middles). smooth_share, smooth_spacing: the part of it
// that neighbouring pixels have in common, as in ReconConfig::noise_split_smooth_share.
struct DetectorNoise {
    std::vector<float> gain;
    float floor = 0;
    float smooth_share[2] = {0, 0}, smooth_spacing[2] = {0, 0};
};

struct FastScanOptions {
    int speed = 1;            // the faster scan's turns in one of the source's
    double exposure = 1;      // its exposure time over the source's
    double duty = 1;          // the source's exposure time over its frame period
    DetectorNoise noise;
    std::uint32_t seed = 0;
    std::optional<double> shared;  // unset: 1, or what the added variance allows (0 with one gate)
    int threads = 0;               // 0: all
};

// The rows of each projection that are on disk, [first, second); empty: that frame is not
using FrameRows = std::vector<std::pair<int, int>>;
FrameRows whole_frames(const calibration::Scan& scan);
FrameRows fetched_rows(const calibration::Scan& scan, const std::string& band_folder);  // of a fetch_band folder (band_plan.json)

// Attenuation added to the views' signal: values (views, rows, cols), view i from detector row first_row[i]
struct AttenuationCorrection {
    std::vector<int> first_row;
    const float* values = nullptr;
    int rows = 0;
};

struct FastScanRecord {
    std::int64_t views = 0, clipped = 0;           // clipped: values outside uint16
    std::vector<std::pair<int, double>> weights;   // frame offset, weight
    double recorded_variance = 1;                  // sum(weights^2)
    double added_photon = 0, added_floor = 0, shared = 0;
};

// (frame offset, weight) of a view `gates` recorded gates long, each `duty` of a frame period; the weights sum to 1
std::vector<std::pair<int, double>> exposure_arc_weights(int gates, double duty);

// The projections of [first, first + count) that angle_subset="index/speed" reads (counted in the scan). phase: the
// angle grid's of the scan that sets it (fast_scan_phase of a mosaic's anchor); unset: this scan's.
std::vector<std::int64_t> fast_scan_views(const calibration::Scan& scan, std::int64_t first, std::int64_t count, int speed,
                                          int index = 0, std::optional<double> phase = std::nullopt);
double fast_scan_phase(const calibration::Scan& scan, std::int64_t first, std::int64_t count);   // angle_grid_phase of these projections

using FastScanProgress = std::function<void(std::size_t, std::size_t)>;
// `output`: a folder that must not hold the scan yet; the master and the frame files keep their paths below `root`.
FastScanRecord simulate_fast_scan(const calibration::Scan& scan, const FrameRows& rows, const std::string& root, const std::string& output,
                                  const std::vector<float>& dark, const std::vector<std::int64_t>& views, const FastScanOptions& options,
                                  const AttenuationCorrection& correction = {}, const FastScanProgress& progress = {});
// The frames `views` with one more frame's noise, by the numbers simulate_fast_scan shares for this seed
FastScanRecord add_frame_noise(const calibration::Scan& scan, const FrameRows& rows, const std::string& root, const std::string& output,
                               const std::vector<float>& dark, const std::vector<std::int64_t>& views, const DetectorNoise& noise,
                               std::uint32_t seed, int threads = 0, const FastScanProgress& progress = {});

}  // namespace vc_tomography
