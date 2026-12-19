#include "vc_tomography/detector_response.hpp"
#include "common/device_array.hpp"
#include "common/response_columns.hpp"
#include "common/staged.hpp"

#include <algorithm>
#include <climits>
#include <cmath>

namespace vc_tomography {

struct DetectorResponseField::Impl {
    struct Window {
        int start, width;
        detail::Array<float> weights;
        std::unique_ptr<FourierFilter> filter;
    };
    Device device;
    int height, width;
    std::vector<Window> windows;
    detail::Array<float> src{device}, dst{device}, scratch{device};

    Impl(Device d, const FilterContext& c) : device(d), height(c.det_rows), width(c.det_cols) {}

    void batch(const float* input, float* output, int frames) {
        const auto lines = std::size_t(frames) * height;
        const auto count = lines * width;
        if (device == Device::CUDA || input == output) {
            src.put(input, count);
            input = src.data();
        }
        float* result = output;
        if (device == Device::CUDA) {
            dst.zero(count);
            result = dst.data();
        } else {
            std::fill_n(output, count, 0.f);
        }
        for (auto& w : windows) {
            scratch.ensure(lines * w.width);
            const response::Gather gather{input, scratch.data(), width, w.start, w.width};
            VC_TOMOGRAPHY_ON(device, filter_columns, gather, lines);
            w.filter->apply(scratch.data(), scratch.data(), frames);
            const response::Blend blend{scratch.data(), w.weights.data(), result, width, w.start, w.width};
            VC_TOMOGRAPHY_ON(device, filter_columns, blend, lines);
        }
        if (device == Device::CUDA) dst.get(output, count);
    }
};

DetectorResponseField::DetectorResponseField(const FilterContext& c, const FilterParams& params,
                                             const std::vector<PhaseKnot>& knots, Device device,
                                             double first_column, int halo, int padding, bool reverse_phase)
    : impl_(std::make_unique<Impl>(device, c)) {
    const int cols = c.det_cols;
    if (c.det_rows <= 0 || cols <= 0 || c.det_rows > INT_MAX / cols || halo < 0 || !std::isfinite(first_column))
        throw Error("detector response: invalid frame, column origin or halo");
    if (knots.empty() || params.has("column_phase"))
        throw Error("detector response: supply a nonempty profile instead of column_phase");
    bool constant = true;
    std::vector<double> x;
    for (const auto& [column, phase] : knots) {
        const double pos = column - first_column;
        if (!std::isfinite(pos) || (!x.empty() && (!(pos > x.back()) || !std::isfinite(pos - x.back()))))
            throw Error("detector response: expected finite, strictly increasing profile columns");
        x.push_back(pos);
        constant &= phase == knots.front().second;
    }
    // Equal phases should reproduce one full-width FFT, even with a small halo.
    if (constant) x.resize(1);
    for (std::size_t k = 0; k < x.size(); ++k) {
        auto p = params;
        p.values["column_phase"] = knots[k].second;
        const auto clip = [cols](double v) { return int(std::clamp(v, 0., double(cols))); };
        const int first = k ? clip(std::floor(x[k-1]) + 1) : 0;
        const int end = k + 1 < x.size() ? clip(std::ceil(x[k+1])) : cols;
        auto local = c;
        if (first >= end) {
            // Validate syntax for off-window knots without allocating a detector-sized plan.
            local.det_rows = local.det_cols = 1;
            detector_response_spec(local, p, 1);
            continue;
        }
        const int start = std::max(0, first - halo);
        local.det_cols = end - start + std::min(cols - end, halo);
        auto spec = detector_response_spec(local, p, padding);
        if (reverse_phase)
            for (float& v : spec.filter_imag) v = -v;
        Impl::Window w{start, local.det_cols, detail::Array<float>(device), make_fourier_filter(device, spec)};
        std::vector<float> weight(w.width, 0.f);
        for (int j = first; j < end; ++j) {
            double v = 1;
            if (k && j < x[k]) v = (j - x[k-1]) / (x[k] - x[k-1]);
            if (k + 1 < x.size() && j > x[k]) v = (x[k+1] - j) / (x[k+1] - x[k]);
            weight[j - start] = float(v);
        }
        w.weights.put(weight.data(), weight.size());
        impl_->windows.push_back(std::move(w));
    }
}

DetectorResponseField::~DetectorResponseField() = default;
int DetectorResponseField::rows() const { return impl_->height; }
int DetectorResponseField::cols() const { return impl_->width; }

void DetectorResponseField::apply(std::span<const float> input, std::span<float> output) {
    const std::size_t frame = std::size_t(rows()) * cols();
    if (input.size() != output.size() || input.size() % frame)
        throw Error("detector response: expected complete frames and matching output");
    // Bound staging and the working patch separately from the acquisition length.
    const std::size_t batch = std::max<std::size_t>(1, (4u << 20) / frame);
    while (!input.empty()) {
        const auto take = std::min(batch, input.size() / frame);
        impl_->batch(input.data(), output.data(), int(take));
        input = input.subspan(take * frame);
        output = output.subspan(take * frame);
    }
}

}  // namespace vc_tomography
