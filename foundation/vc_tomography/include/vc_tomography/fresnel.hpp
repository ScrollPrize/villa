#pragma once

#include "vc_tomography/common.hpp"
#include <memory>

namespace vc_tomography::projection {

// Scalar coherent propagation of the two projected channels of 1 - delta + i beta.
// absorption = 2 k integral(beta ds), refraction = 2 k integral(delta ds),
// k = 2 pi / wavelength. The exit wave is exp(-(absorption + i refraction) / 2).
// Symmetric extension by padding pixels precedes angular-spectrum propagation.
// Input and output are disjoint, contiguous float32 stacks of (frames, rows, cols).
// Pass Device::CPU for host memory, or Device::CUDA for caller-owned device memory
// on a CUDA plan. The plan reuses its batch workspace and is not reentrant.
class FresnelResponse {
public:
    FresnelResponse(int rows, int cols, double energy_kev, double distance_m, double pixel_size_m,
                    int padding, Device device);
    ~FresnelResponse();
    FresnelResponse(const FresnelResponse&) = delete;
    FresnelResponse& operator=(const FresnelResponse&) = delete;

    int rows() const;
    int cols() const;
    Device device() const;

    void apply(const float* absorption, const float* refraction, float* intensity,
               int frames, Device memory = Device::CPU);
    // Jacobian-vector product at (absorption, refraction).
    void jvp(const float* absorption, const float* refraction,
             const float* d_absorption, const float* d_refraction, float* d_intensity,
             int frames, Device memory = Device::CPU);
    // Jacobian transpose, including the transpose of the symmetric extension.
    void adjoint(const float* absorption, const float* refraction, const float* residual,
                 float* d_absorption, float* d_refraction, int frames, Device memory = Device::CPU);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace vc_tomography::projection
