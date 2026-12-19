#pragma once

#include "ndarray_utils.hpp"
#ifdef VC_TOMOGRAPHY_WITH_CUDA
#include "../src/cuda/cuda_utils.cuh"
#endif

namespace vc_tomography::py {
// External arrays may be produced or consumed on a non-default stream.
#ifdef VC_TOMOGRAPHY_WITH_CUDA
inline int synchronize() {
    int dev;
    VC_TOMOGRAPHY_CUDA_CHECK(cudaGetDevice(&dev));
    VC_TOMOGRAPHY_CUDA_CHECK(cudaDeviceSynchronize());
    return dev;
}
#endif

template<class A>
Device location(const A& a) {
    if (a.device_type() == nb::device::cpu::value) return Device::CPU;
#ifdef VC_TOMOGRAPHY_WITH_CUDA
    if (a.device_type() == nb::device::cuda::value && a.device_id() == synchronize()) return Device::CUDA;
#endif
    throw Error("array must be on the host or the current CUDA device");
}

template<class A, class B>
bool same_device(const A& a, const B& b) {
    return a.device_type() == b.device_type() && a.device_id() == b.device_id();
}

inline void finish_device(Device device) {
#ifdef VC_TOMOGRAPHY_WITH_CUDA
    if (device == Device::CUDA) synchronize();
#else
    (void)device;
#endif
}
}  // namespace vc_tomography::py
