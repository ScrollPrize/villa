#include "vc_tomography/directional_tv.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <vector>

#include "common/device_array.hpp"
#include "common/directional_tv_core.hpp"
#include "cpu/each.hpp"

namespace vc_tomography {
namespace dtv = directional_tv;
namespace {

template <class F>
void run(Device device, F f, std::size_t n) {
    if (device == Device::CPU) cpu::each(n, f);
#ifdef VC_TOMOGRAPHY_WITH_CUDA
    else dtv::cuda::run(f, n);
#endif
}

// Normalised samples of a Gaussian out to three standard deviations.
int gaussian_taps(double sigma, float* taps) {
    if (!(std::isfinite(sigma) && sigma >= 0)) throw Error("directional TV: expected a non-negative smoothing width");
    const int radius = sigma > 0 ? int(std::ceil(3 * sigma)) : 0;
    if (radius > dtv::max_radius) throw Error("directional TV: smoothing width above 5.3 voxels");
    double sum = 0;
    std::vector<double> w(2 * radius + 1);
    for (int k = -radius; k <= radius; ++k) sum += w[k + radius] = sigma > 0 ? std::exp(-.5 * k * k / (sigma * sigma)) : 1.;
    for (int k = 0; k <= 2 * radius; ++k) taps[k] = float(w[k] / sum);
    return radius;
}

bool overlap(const float* a, const float* b, std::size_t n) {
    const auto x = reinterpret_cast<std::uintptr_t>(a), y = reinterpret_cast<std::uintptr_t>(b);
    return x < y + n * sizeof(float) && y < x + n * sizeof(float);
}

}  // namespace

struct DirectionalTV::Impl {
    Device device;
    int nz, ny, nx;
    std::array<float, 3> scale;
    std::size_t n;
    bool oriented = false;
    detail::Array<dtv::Orientation> field;
    detail::Array<float> first, second;
    detail::Array<double> partial;

    Impl(std::array<int, 3> shape, Device dev, std::array<double, 3> s)
        : device(dev), nz(shape[0]), ny(shape[1]), nx(shape[2]), scale{float(s[0]), float(s[1]), float(s[2])},
          field(dev), first(dev), second(dev), partial(dev) {
        if (nz < 1 || ny < 1 || nx < 1) throw Error("directional TV: expected a positive volume shape");
        for (double v : s)
            if (!(std::isfinite(v) && v > 0)) throw Error("directional TV: expected positive difference multipliers");
        n = std::size_t(nz) * ny * nx;
    }

    dtv::Penalty penalty(const DirectionalTVWeights& w) {
        for (double v : {w.tangent, w.normal, w.isotropic})
            if (!(std::isfinite(v) && v >= 0)) throw Error("directional TV: expected non-negative finite weights");
        if (!(std::isfinite(w.huber) && w.huber > 0)) throw Error("directional TV: expected a positive Huber threshold");
        return {oriented ? field.data() : nullptr, nz, ny, nx, scale[0], scale[1], scale[2],
                float(w.tangent), float(w.normal), float(w.isotropic), float(w.huber)};
    }

    double value(const float* volume, const dtv::Penalty& p) {
        const std::size_t lanes = std::min<std::size_t>(n, std::size_t(1) << 18);
        partial.ensure(lanes);
        run(device, dtv::Value{p, volume, partial.data(), n, lanes}, lanes);
        std::vector<double> host(lanes);
        partial.get(host.data(), lanes);
        const double sum = std::accumulate(host.begin(), host.end(), 0.);
        if (!std::isfinite(sum)) throw Error("directional TV: non-finite penalty");
        return sum;
    }

    void orient(const float* volume, const StructureTensorOptions& opt) {
        dtv::SmoothAxis inner{}, outer{};
        inner.radius = gaussian_taps(opt.gradient_sigma, inner.taps);
        outer.radius = gaussian_taps(opt.integration_sigma, outer.taps);
        if (!(std::isfinite(opt.floor) && opt.floor >= 0) || opt.block_rows < 0)
            throw Error("directional TV: expected a non-negative confidence floor and block size");
        // What a row of the field reads: the products' Gaussian, one row for the cell's differences and the
        // first Gaussian. Rows nearer a block's end than this are recomputed by the neighbouring block.
        const int halo = inner.radius + 1 + outer.radius;
        const std::size_t row = std::size_t(nz) * nx;
        int rows = opt.block_rows;
        if (!rows) rows = int(std::max<std::size_t>(1, (std::size_t(1) << 26) / row)) - 2 * halo;
        rows = std::clamp(rows, 1, ny);
        field.ensure(n);
        detail::Array<float> smooth(device), scratch(device), products(device);
        for (int y0 = 0; y0 < ny; y0 += rows) {
            const int y1 = std::min(ny, y0 + rows);
            const int lo = std::max(0, y0 - halo), hi = std::min(ny, y1 + halo), height = hi - lo;
            const std::size_t count = row * height;
            smooth.ensure(count);
            scratch.ensure(count);
            products.ensure(6 * count);
            auto pass = [&](dtv::SmoothAxis f, const float* src, float* dst, int axis, int source_ny, int first_row) {
                f.src = src, f.dst = dst, f.nz = nz, f.ny = height, f.nx = nx, f.axis = axis;
                f.source_ny = source_ny, f.row = first_row;
                run(device, f, count);
            };
            pass(inner, volume, smooth.data(), 0, ny, lo);
            pass(inner, smooth.data(), scratch.data(), 1, height, 0);
            pass(inner, scratch.data(), smooth.data(), 2, height, 0);
            run(device, dtv::Products{smooth.data(), products.data(), nz, height, nx, scale[0], scale[1], scale[2]}, count);
            for (int c = 0; c < 6; ++c) {
                float* channel = products.data() + c * count;
                pass(outer, channel, scratch.data(), 0, height, 0);
                pass(outer, scratch.data(), smooth.data(), 1, height, 0);
                pass(outer, smooth.data(), channel, 2, height, 0);
            }
            run(device, dtv::Orient{products.data(), field.data(), nz, height, nx, y0 - lo, y1 - y0, ny, y0, opt.floor},
                row * (y1 - y0));
        }
        oriented = true;
    }

    void prox(const float* volume, float* output, double step, const DirectionalTVWeights& w, int iterations,
              bool positive, float* next, float* y) {
        if (!(std::isfinite(step) && step >= 0) || iterations < 0)
            throw Error("directional TV: expected a non-negative proximal step and iteration count");
        const auto p = penalty(w);
        run(device, dtv::ClampCopy{volume, output, positive}, n);
        if (!iterations || step == 0) return;
        // The Hessian of R is at most the sum of the two terms' largest weights over the Huber threshold, times
        // |D^T D| <= 4 sum scale^2 (averaging over a cell does not raise the norm of the differences).
        const double largest = std::max(w.isotropic, w.normal) + std::max(0., w.tangent - w.normal);
        if (largest == 0) return;
        const double bound = 4. * (double(scale[0]) * scale[0] + double(scale[1]) * scale[1] + double(scale[2]) * scale[2]);
        const double lipschitz = 1. + step * largest * bound / w.huber;
        const double root = std::sqrt(lipschitz);
        const float beta = float((root - 1.) / (root + 1.));  // the objective is 1-strongly convex
        if (!next) {
            first.ensure(n);
            next = first.data();
        }
        if (!y && iterations > 1) {
            second.ensure(n);
            y = second.data();
        }
        float* u = output;
        const float* point = u;  // the first step starts at the clamped volume
        for (int k = 0; k < iterations; ++k) {
            run(device, dtv::ProximalStep{p, point, volume, next, float(1. / lipschitz), float(step), positive}, n);
            if (k + 1 < iterations) {
                run(device, dtv::Extrapolate{next, u, y, beta}, n);
                point = y;
            }
            std::swap(u, next);
        }
        if (u != output) run(device, dtv::ClampCopy{u, output, false}, n);
    }
};

DirectionalTV::DirectionalTV(std::array<int, 3> shape, Device device, std::array<double, 3> difference_scale)
    : impl_(std::make_unique<Impl>(shape, device, difference_scale)) {
#ifndef VC_TOMOGRAPHY_WITH_CUDA
    if (device != Device::CPU) throw Error("built without CUDA");
#endif
}
DirectionalTV::~DirectionalTV() = default;
Device DirectionalTV::device() const { return impl_->device; }
std::array<int, 3> DirectionalTV::shape() const { return {impl_->nz, impl_->ny, impl_->nx}; }
std::size_t DirectionalTV::voxels() const { return impl_->n; }
bool DirectionalTV::oriented() const { return impl_->oriented; }

void DirectionalTV::orient(const float* volume, const StructureTensorOptions& options) {
    if (!volume) throw Error("directional TV: missing volume");
    impl_->orient(volume, options);
}

void DirectionalTV::clear_orientation() {
    impl_->oriented = false;
    impl_->field.reset();
}

void DirectionalTV::orientation(std::int8_t* normals, std::uint8_t* confidence) const {
    if (!impl_->oriented) throw Error("directional TV: no orientation field");
    std::vector<directional_tv::Orientation> host(impl_->n);
    impl_->field.get(host.data(), impl_->n);
    for (std::size_t i = 0; i < impl_->n; ++i) {
        if (normals) std::memcpy(normals + 3 * i, host[i].normal, 3);
        if (confidence) confidence[i] = host[i].confidence;
    }
}

double DirectionalTV::value(const float* volume, const DirectionalTVWeights& weights) {
    if (!volume) throw Error("directional TV: missing volume");
    return impl_->value(volume, impl_->penalty(weights));
}

double DirectionalTV::gradient(const float* volume, float* gradient, const DirectionalTVWeights& weights, bool with_value) {
    if (!volume || !gradient) throw Error("directional TV: missing volume or gradient output");
    if (overlap(volume, gradient, impl_->n)) throw Error("directional TV: the gradient output overlaps the volume");
    const auto p = impl_->penalty(weights);
    run(impl_->device, directional_tv::Gradient{p, volume, gradient}, impl_->n);
    return with_value ? impl_->value(volume, p) : 0.;
}

void DirectionalTV::prox(const float* volume, float* output, double step, const DirectionalTVWeights& weights,
                         int iterations, bool positive) {
    prox_with_scratch(volume, output, step, weights, iterations, positive, nullptr, nullptr);
}

void DirectionalTV::prox_with_scratch(const float* volume, float* output, double step,
                                      const DirectionalTVWeights& weights, int iterations, bool positive,
                                      float* next, float* extrapolated) {
    if (!volume || !output) throw Error("directional TV: missing volume or output");
    if (overlap(volume, output, impl_->n)) throw Error("directional TV: the output overlaps the volume");
    impl_->prox(volume, output, step, weights, iterations, positive, next, extrapolated);
}

void DirectionalTV::release_scratch() {
    impl_->first.reset();
    impl_->second.reset();
    impl_->partial.reset();
}

}  // namespace vc_tomography
