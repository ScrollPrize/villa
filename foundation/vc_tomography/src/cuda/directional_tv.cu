#include "cuda_utils.cuh"
#include "common/directional_tv_core.hpp"

namespace vc_tomography::directional_tv::cuda {
using vc_tomography::cuda::each;
void run(SmoothAxis f, std::size_t n) { each(n, f); }
void run(Products f, std::size_t n) { each(n, f); }
void run(Orient f, std::size_t n) { each(n, f); }
void run(Gradient f, std::size_t n) { each(n, f); }
void run(Value f, std::size_t n) { each(n, f); }
void run(ProximalStep f, std::size_t n) { each(n, f); }
void run(Extrapolate f, std::size_t n) { each(n, f); }
void run(ClampCopy f, std::size_t n) { each(n, f); }
}  // namespace vc_tomography::directional_tv::cuda
