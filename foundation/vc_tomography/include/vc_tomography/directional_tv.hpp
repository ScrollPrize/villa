#pragma once
// Edge-preserving smoothing of a voxel volume that follows its local structure: Huber total variation with a
// strong weight along sheets and a weak one across them. The direction across a sheet comes from the structure
// tensor of the volume itself. For use as the regulariser of an iterative reconstruction, or alone as a denoiser.
//
// Volumes are (z, y, x) float arrays in index order, in the memory of the object's device.
//
//   DirectionalTV tv({nz, ny, nx}, Device::CUDA);
//   tv.orient(volume);                              // once, or again whenever the estimate has changed much
//   double r = tv.gradient(volume, slope, weights); // R and dR/dvolume
//   tv.prox(volume, smoothed, step, weights);       // argmin_u .5 |u - volume|^2 + step R(u)
//
// With c the confidence of a voxel (0 to 1) and n its unit normal,
//
//   R = sum over voxels of ((1 - c) isotropic + c normal) H(|g|)
//     + sum over cells of c max(tangent - normal, 0) H(|G - (G . n) n|),
//   H(t) = t^2 / (2 huber) for t <= huber, t - huber / 2 beyond.
//
// g are the forward differences at a voxel: the first term is the ordinary rotation-invariant Huber total
// variation, with the isotropic weight where no direction dominates (c = 0: air, noise, crossings) and the
// normal weight on a sheet. G is the gradient at the centre of a 2 x 2 x 2 cell of voxels, and the second term
// penalises only its part along the sheet: variation along a sheet costs about `tangent`, variation across it
// `normal`. Before the first orient(), and after clear_orientation(), c = 0 everywhere, and with
// tangent = normal = isotropic the field has no effect: the same code is then the non-directional control.
#include <array>
#include <cstdint>
#include <memory>

#include "vc_tomography/common.hpp"

namespace vc_tomography {
namespace projection::kernel { class Reconstruction; }

struct StructureTensorOptions {
    double gradient_sigma = .8;     // Gaussian applied before the differences, in voxels
    double integration_sigma = 1.6; // Gaussian applied to the products of the differences, in voxels
    // Added to mu1 + mu2 in the confidence (mu1 - mu2) / (mu1 + mu2 + floor): the squared gradient below which
    // a direction is not trusted. In squared volume units per voxel.
    double floor = 0;
    // Rows of y processed at once (0: as many as keep the scratch near 2 GiB). The result does not depend on it.
    int block_rows = 0;
};

struct DirectionalTVWeights {
    // Per unit of a difference beyond the Huber threshold. tangent below normal acts as tangent = normal.
    double tangent = 0, normal = 0, isotropic = 0;
    double huber = 1e-3;                            // threshold on a difference, in volume units
};

class DirectionalTV {
  public:
    // Shape in (z, y, x) order. The optional multipliers of the x, y and z differences account for voxels
    // that are not cubes (1 / pitch relative to the finest axis).
    DirectionalTV(std::array<int, 3> shape, Device = Device::CPU, std::array<double, 3> difference_scale = {1, 1, 1});
    ~DirectionalTV();
    DirectionalTV(const DirectionalTV&) = delete;
    DirectionalTV& operator=(const DirectionalTV&) = delete;

    Device device() const;
    std::array<int, 3> shape() const;
    std::size_t voxels() const;

    // Normals and confidences from a volume on the device. Scratch is released on return.
    void orient(const float* volume, const StructureTensorOptions& = {});
    void clear_orientation();
    bool oriented() const;
    // Host copies: normals [voxels, 3] as x, y, z with 127 for one, confidences [voxels] with 255 for one.
    void orientation(std::int8_t* normals, std::uint8_t* confidence) const;

    double value(const float* volume, const DirectionalTVWeights&);
    // Writes dR/dvolume. The output must not overlap the volume. Returns R when with_value is set, else 0.
    double gradient(const float* volume, float* gradient, const DirectionalTVWeights&, bool with_value = true);
    // argmin_u .5 |u - volume|^2 + step R(u), with u >= 0 when positive is set, by `iterations` accelerated
    // projected gradient steps from the volume. The output must not overlap the volume. Keeps two volumes of
    // scratch until release_scratch().
    void prox(const float* volume, float* output, double step, const DirectionalTVWeights&, int iterations = 8,
              bool positive = false);
    void release_scratch();

  private:
    friend class projection::kernel::Reconstruction;
    // Each non-null workspace is a disjoint, volume-sized buffer on this device.
    void prox_with_scratch(const float* volume, float* output, double step, const DirectionalTVWeights&,
                           int iterations, bool positive, float* next, float* extrapolated);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace vc_tomography
