#pragma once
#include <algorithm>
#include <cstring>
#include <vector>

#include "vc_tomography/common.hpp"
#ifdef VC_TOMOGRAPHY_WITH_CUDA
#include "../cuda/cuda_utils.cuh"
#endif

namespace vc_tomography::detail {

// an array in the memory of a device: the host's for the CPU kernels, the GPU's for the CUDA ones
template <class T>
class Array {
  public:
    explicit Array(Device device) : dev_(device) {}
    void reset() {
#ifdef VC_TOMOGRAPHY_WITH_CUDA
        d_.reset();
#endif
        std::vector<T>().swap(h_);
    }
    void ensure(std::size_t n) {
#ifdef VC_TOMOGRAPHY_WITH_CUDA
        if (dev_ == Device::CUDA) {
            d_.ensure(n);
            return;
        }
#endif
        if (h_.size() < n) h_.resize(n);
    }
    T* data() {
#ifdef VC_TOMOGRAPHY_WITH_CUDA
        if (dev_ == Device::CUDA) return d_.data();
#endif
        return h_.data();
    }
    void zero(std::size_t n) {
        ensure(n);
#ifdef VC_TOMOGRAPHY_WITH_CUDA
        if (dev_ == Device::CUDA) {
            if (n) VC_TOMOGRAPHY_CUDA_CHECK(cudaMemset(d_.data(), 0, n * sizeof(T)));
            return;
        }
#endif
        std::fill(h_.begin(), h_.begin() + static_cast<std::ptrdiff_t>(n), T(0));
    }
    // n elements from `from` on set to 0 (within what the array holds)
    void zero_at(std::size_t from, std::size_t n) {
        if (!n) return;
#ifdef VC_TOMOGRAPHY_WITH_CUDA
        if (dev_ == Device::CUDA) {
            VC_TOMOGRAPHY_CUDA_CHECK(cudaMemset(d_.data() + from, 0, n * sizeof(T)));
            return;
        }
#endif
        std::fill(h_.begin() + static_cast<std::ptrdiff_t>(from), h_.begin() + static_cast<std::ptrdiff_t>(from + n), T(0));
    }
    // n elements taken from memory of the array's own device
    void copy(const T* same_device, std::size_t n) {
        ensure(n);
        if (!n) return;
#ifdef VC_TOMOGRAPHY_WITH_CUDA
        if (dev_ == Device::CUDA) {
            VC_TOMOGRAPHY_CUDA_CHECK(cudaMemcpy(d_.data(), same_device, n * sizeof(T), cudaMemcpyDeviceToDevice));
            return;
        }
#endif
        std::memcpy(h_.data(), same_device, n * sizeof(T));
    }
    void put(const T* host, std::size_t n) {
        ensure(n);
        put_at(0, host, n);
    }
    // Copy into an already allocated range, without reallocating earlier blocks.
    void put_at(std::size_t first, const T* host, std::size_t n) {
        if (!n) return;
#ifdef VC_TOMOGRAPHY_WITH_CUDA
        if (dev_ == Device::CUDA) {
            VC_TOMOGRAPHY_CUDA_CHECK(cudaMemcpy(d_.data() + first, host, n * sizeof(T), cudaMemcpyHostToDevice));
            return;
        }
#endif
        std::memcpy(h_.data() + first, host, n * sizeof(T));
    }
    void get(T* host, std::size_t n, std::size_t from = 0) {
        if (!n) return;
#ifdef VC_TOMOGRAPHY_WITH_CUDA
        if (dev_ == Device::CUDA) {
            VC_TOMOGRAPHY_CUDA_CHECK(cudaMemcpy(host, d_.data() + from, n * sizeof(T), cudaMemcpyDeviceToHost));
            return;
        }
#endif
        std::memcpy(host, h_.data() + from, n * sizeof(T));
    }

  private:
    Device dev_;
    std::vector<T> h_;
#ifdef VC_TOMOGRAPHY_WITH_CUDA
    cuda::DeviceBuffer<T> d_;
#endif
};

}  // namespace vc_tomography::detail
