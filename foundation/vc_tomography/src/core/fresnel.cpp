#include "vc_tomography/fresnel.hpp"
#include "common/fresnel_core.hpp"
#include "common/projector_fourier_plan.hpp"
#include "cpu/each.hpp"
#include <algorithm>
#include <climits>
#include <cmath>
#include <mutex>
#include <numbers>

namespace vc_tomography::projection {
namespace fr = kernel::fresnel;
namespace fft = kernel::spectral;
using detail::Array;

struct FresnelResponse::Impl {
    Device device;
    fr::Shape s{};
    Array<fr::Complex> transfer, freq, difference;
    Array<float> wave;
    std::unique_ptr<fft::Transforms> transform;
    std::mutex workspace;
    int batch = 0, capacity = 0;

    Impl(int ny, int nx, double energy, double distance, double pitch, int pad, Device dev)
        : device(dev), transfer(dev), freq(dev), difference(dev), wave(dev) {
        if (dev == Device::CUDA && !cuda_available()) throw Error("fresnel: CUDA unavailable");
        if (ny < 1 || nx < 1 || pad < 0 || pad > INT_MAX / 8 ||
            std::max(nx, ny) > INT_MAX / 4 || ny + 2 * pad > (INT_MAX / 4) / (nx + 2 * pad))
            throw Error("fresnel: invalid detector shape or padding");
        const int py = ny + 2 * pad, px = nx + 2 * pad;
        s = {ny, nx, py, px, pad, ny * nx, py * px, py * (px / 2 + 1)};
        capacity = std::clamp((1 << 22) / s.size, 1, 32);
#ifdef VC_TOMOGRAPHY_WITH_CUDA
        if (device == Device::CUDA) capacity = fr::cuda_batch_size(s.size);
#endif
        if (!(energy > 0 && distance >= 0 && pitch > 0 && std::isfinite(energy)
              && std::isfinite(distance) && std::isfinite(pitch)))
            throw Error("fresnel: expected positive energy and pixel size and nonnegative distance");
        const double lambda = 1.23984199e-9 / energy;
        const double ratio = lambda / pitch;
        const double scale = -2 * std::numbers::pi * (distance / pitch) * ratio;
        if (!(ratio <= std::sqrt(2.) && std::isfinite(scale)))
            throw Error("fresnel: invalid propagation scale or evanescent spatial frequencies");
        std::vector<fr::Complex> values(s.bins);
        cpu::each(s.bins, [&](std::size_t k) {
            const int row = int(k / (px / 2 + 1));
            const double v = double(std::min(row, py - row)) / py;
            const double u = double(k % (px / 2 + 1)) / px;
            const double f2 = u * u + v * v;
            // Angular spectrum without the common carrier. Rationalizing
            // sqrt(1-x)-1 avoids subtractive loss at X-ray wavelengths.
            const double phi = scale * f2 / (1 + std::sqrt(std::max(0., 1 - ratio * ratio * f2)));
            const double half = std::sin(.5 * phi);
            values[k] = {float(-2 * half * half / s.size), float(std::sin(phi) / s.size)};
        });
        transfer.put(values.data(), values.size());
    }

    template<class F> void run(const F& op, std::size_t n) {
#ifdef VC_TOMOGRAPHY_WITH_CUDA
        if (device == Device::CUDA) return fr::run_cuda(op, n);
#endif
        cpu::each(n, op);
    }

    void prepare(int frames) {
        const int n = std::min(frames, capacity);
        if (n == batch) return;
        transform.reset();
        batch = 0;
        wave.ensure(std::size_t(2 * n) * s.size);
        freq.ensure(std::size_t(2 * n) * s.bins);
        auto make = fft::cpu_fft;
#ifdef VC_TOMOGRAPHY_WITH_CUDA
        if (device == Device::CUDA) make = fft::cuda_fft;
#endif
        transform = make(s.px, s.py, 2 * n, wave.data(), freq.data());
        batch = n;
    }

    void propagate(std::size_t n, bool transpose) {
        transform->forward(wave.data(), freq.data());
        run(fr::Rotate{s, freq.data(), transfer.data(), transpose}, n * s.bins);
        transform->inverse(freq.data(), wave.data());
    }

    // v and w are the two directions for a tangent, v alone is the
    // detector cotangent for an adjoint. Null directions request intensity.
    void execute(const float* a, const float* b, const float* v, const float* w,
                 float* y, float* z, int frames, Device memory) {
        if (!a || !b || !y || frames < 1 || (memory != device && memory != Device::CPU))
            throw Error("fresnel: invalid arrays, frame count or memory location");
        std::lock_guard lock(workspace);
        prepare(frames);
        const bool stage = memory != device;
        Array<float> ah(device), bh(device), vh(device), wh(device), yh(device), zh(device);
        for (int start = 0; start < frames; ) {
            const int count = std::min(batch, frames - start);
            const std::size_t offset = std::size_t(start) * s.area;
            const std::size_t pixels = std::size_t(count) * s.area;
            const std::size_t padded = std::size_t(count) * s.size;
            auto input = [&](const float* p, Array<float>& buffer) -> const float* {
                if (!p) return nullptr;
                if (!stage) return p + offset;
                buffer.put(p + offset, pixels);
                return buffer.data();
            };
            auto output = [&](float* p, Array<float>& buffer) -> float* {
                if (!p) return nullptr;
                if (!stage) return p + offset;
                buffer.ensure(pixels);
                return buffer.data();
            };
            const auto *tau = input(a, ah), *rho = input(b, bh);
            const auto *dt = input(v, vh), *dr = input(w, wh);
            auto *first = output(y, yh), *second = output(z, zh);
            if (count < batch) wave.zero_at(2 * padded, std::size_t(2 * (batch - count)) * s.size);
            run(fr::Extend{s, tau, rho, nullptr, nullptr, wave.data()}, padded);
            propagate(count, false);
            if (z) {
                run(fr::Backward{s, tau, rho, dt, wave.data(), first, second}, padded);
                propagate(count, true);
                run(fr::Fold{s, tau, rho, wave.data(), first, second}, pixels);
            } else {
                if (dr) {
                    difference.ensure(pixels);
                    run(fr::Readout{s, tau, rho, wave.data(), nullptr, nullptr, difference.data(), nullptr}, pixels);
                    run(fr::Extend{s, tau, rho, dt, dr, wave.data()}, padded);
                    propagate(count, false);
                }
                run(fr::Readout{s, tau, rho, wave.data(), dt, dr, difference.data(), first}, pixels);
            }
            if (stage) {
                yh.get(y + offset, pixels);
                if (z) zh.get(z + offset, pixels);
            }
            start += count;
        }
    }
};

FresnelResponse::FresnelResponse(int rows, int cols, double energy, double distance, double pixel, int pad, Device dev)
    : impl_(std::make_unique<Impl>(rows, cols, energy, distance, pixel, pad, dev)) {}
FresnelResponse::~FresnelResponse() = default;
int FresnelResponse::rows() const { return impl_->s.ny; }
int FresnelResponse::cols() const { return impl_->s.nx; }
Device FresnelResponse::device() const { return impl_->device; }

void FresnelResponse::apply(const float* a, const float* b, float* y, int n, Device memory) {
    impl_->execute(a, b, nullptr, nullptr, y, nullptr, n, memory);
}
void FresnelResponse::jvp(const float* a, const float* b, const float* da, const float* db,
                          float* y, int n, Device memory) {
    if (!da || !db) throw Error("fresnel: missing tangent");
    impl_->execute(a, b, da, db, y, nullptr, n, memory);
}
void FresnelResponse::adjoint(const float* a, const float* b, const float* v,
                             float* da, float* db, int n, Device memory) {
    if (!v || !db) throw Error("fresnel: missing cotangent or output");
    impl_->execute(a, b, v, nullptr, da, db, n, memory);
}
} // namespace vc_tomography::projection
