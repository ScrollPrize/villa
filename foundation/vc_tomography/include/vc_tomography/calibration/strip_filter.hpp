#pragma once
#include <cstdint>
#include <memory>
#include <span>
#include "vc_tomography/fourier.hpp"

namespace vc_tomography::calibration {

// Filter full-width raw strips following a helical trajectory. Keeps the
// detector calibration, FFT plans and work buffers on the selected device.
// Arrays are contiguous. Inputs and the result of apply are in host memory.
// Use apply_into to keep the output on the filter device. Reuse sequentially.
class StripFilter {
  public:
    // Dark and gain (flat minus dark) are full detector maps in row-major
    // order. The filter height includes the margin at each end.
    StripFilter(const FourierFilterSpec& intensity, std::span<const float> dark,
                std::span<const float> gain, int margin, Device device);
    ~StripFilter();
    Device device() const;
    int width() const;
    int height() const;
    int output_height() const;

    // raw: (n, height, width) from Frames::read_rows. Each strip starts
    // at row0[i] and must fit entirely on the detector. Apply the optional
    // positive per-frame scale after flat correction, before filtering.
    // out: (n, output_height, width), -log of the filtered transmission
    // minus level and an optional (n, width) column offset, in that order.
    // Keep column_offset disjoint from out.
    void apply(std::span<const std::uint16_t> raw, std::span<const std::int32_t> row0,
               std::span<float> out, std::span<const float> scale = {},
               float level = 0.f, std::span<const float> column_offset = {});

    // Same inputs as apply. The output is allocated by the caller on device().
    void apply_into(std::span<const std::uint16_t> raw, std::span<const std::int32_t> row0,
                    std::span<float> out, std::span<const float> scale = {},
                    float level = 0.f, std::span<const float> column_offset = {});

  private:
    void run(std::span<const std::uint16_t> raw, std::span<const std::int32_t> row0,
             std::span<float> out, std::span<const float> scale, float level,
             std::span<const float> column_offset, Device destination);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace vc_tomography::calibration
