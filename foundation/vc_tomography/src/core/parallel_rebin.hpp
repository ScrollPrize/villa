#pragma once

#include <memory>

#include "vc_tomography/kernels.hpp"

namespace vc_tomography {

// Gather each detector column onto a uniform grid of parallel directions using
// the measured row angles. Buffers belong to the selected backend.
class ParallelRebin {
  public:
    explicit ParallelRebin(Device device);
    ~ParallelRebin();
    void apply(float* signal, float* weight, float* second_weight, float* scratch, int turn, int rows, int cols,
               const float* angles, double phase, const BackprojectParams& camera);
  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace vc_tomography
