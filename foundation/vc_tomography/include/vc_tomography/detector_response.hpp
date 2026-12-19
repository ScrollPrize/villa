#pragma once
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>
#include "vc_tomography/filters.hpp"

namespace vc_tomography {

// Detector column in the original, stored coordinates and a column_phase
// string as in detector_response_spec. A profile belongs to one acquisition.
using PhaseKnot = std::pair<double, std::string>;

// The intensity response at each pixel is linearly interpolated between
// the two surrounding filtered images. Coefficients outside the knots are
// held at the nearest endpoint. Keep real neighboring columns as a halo
// around each kernel's output support. The FFT padding is additional.
class DetectorResponseField {
  public:
    // Context dimensions describe the input window. Params are the common
    // detector_response_spec options, excluding column_phase. With
    // reverse_phase the individual phases are conjugated. This leaves the
    // real gain unchanged and is only an approximate phase correction.
    DetectorResponseField(const FilterContext&, const FilterParams&, const std::vector<PhaseKnot>&,
                          Device device, double first_column = 0, int halo = 48, int padding = 16,
                          bool reverse_phase = false);
    ~DetectorResponseField();
    int rows() const;
    int cols() const;

    // Host buffers of complete, contiguous frames. In-place application
    // is supported. The plan owns reusable workspace for one call at a time.
    void apply(std::span<const float> input, std::span<float> output);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace vc_tomography
