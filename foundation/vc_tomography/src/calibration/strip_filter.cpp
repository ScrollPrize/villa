#include "vc_tomography/calibration/strip_filter.hpp"
#include "common/block_spectra_core.hpp"
#include "common/device_array.hpp"
#include "common/staged.hpp"
#include "common/strip_filter.hpp"

#include <algorithm>
#include <climits>
#include <cmath>

namespace vc_tomography::calibration {

struct StripFilter::Impl {
    Device device;
    std::unique_ptr<FourierFilter> fft;
    int rows, margin;
    detail::Array<float> dark{device}, gain{device}, work{device}, result{device}, scale{device}, offset{device};
    detail::Array<std::uint16_t> input{device};
    detail::Array<std::int32_t> starts{device};

    Impl(Device d, const FourierFilterSpec& s, int m, int height)
        : device(d), fft(make_fourier_filter(d, s)), rows(height), margin(m) {}

    template <class T>
    const T* stage(std::span<const T> a, detail::Array<T>& buffer) {
        if (a.empty()) return nullptr;
        if (device == Device::CPU) return a.data();
        buffer.put(a.data(), a.size());
        return buffer.data();
    }
};

StripFilter::StripFilter(const FourierFilterSpec& s, std::span<const float> dark, std::span<const float> gain,
                         int margin, Device device) {
    validate(s);
    if (margin < 0 || margin > (s.h - 1) / 2 || s.h > INT_MAX / s.w)
        throw Error("strip filter: invalid margin or strip size");
    if (gain.size() != dark.size() || dark.size() % s.w || dark.size() / s.w < std::size_t(s.h) ||
        dark.size() / s.w > INT_MAX)
        throw Error("strip filter: expected dark and gain matching the detector");
    if (!std::all_of(dark.begin(), dark.end(), [](float v) { return std::isfinite(v); }) ||
        !std::all_of(gain.begin(), gain.end(), [](float v) { return v > 0.f && std::isfinite(v); }))
        throw Error("strip filter: expected finite dark and positive finite gain");
    impl_ = std::make_unique<Impl>(device, s, margin, int(dark.size() / s.w));
    impl_->dark.put(dark.data(), dark.size());
    impl_->gain.put(gain.data(), gain.size());
}
StripFilter::~StripFilter() = default;
Device StripFilter::device() const { return impl_->device; }
int StripFilter::width() const { return impl_->fft->spec().w; }
int StripFilter::height() const { return impl_->fft->spec().h; }
int StripFilter::output_height() const { return height() - 2 * impl_->margin; }

void StripFilter::apply(std::span<const std::uint16_t> raw, std::span<const std::int32_t> row0,
                        std::span<float> out, std::span<const float> scale, float level,
                        std::span<const float> column_offset) {
    run(raw, row0, out, scale, level, column_offset, Device::CPU);
}

void StripFilter::apply_into(std::span<const std::uint16_t> raw, std::span<const std::int32_t> row0,
                             std::span<float> out, std::span<const float> scale, float level,
                             std::span<const float> column_offset) {
    run(raw, row0, out, scale, level, column_offset, device());
}

void StripFilter::run(std::span<const std::uint16_t> raw, std::span<const std::int32_t> row0,
                      std::span<float> out, std::span<const float> scale, float level,
                      std::span<const float> column_offset, Device destination) {
    auto& p = *impl_;
    const auto n = row0.size();
    const int h = height(), w = width(), keep = output_height();
    if (n > std::size_t(INT_MAX / h) || raw.size() != n * w * h || out.size() != n * w * keep ||
        (!scale.empty() && scale.size() != n) || (!column_offset.empty() && column_offset.size() != n * w))
        throw Error("strip filter: inconsistent batch dimensions");
    for (auto r : row0)
        if (r < 0 || r > p.rows - h) throw Error("strip filter: row range outside detector");
    for (auto v : scale)
        if (!(v > 0.f && std::isfinite(v))) throw Error("strip filter: expected positive finite frame scales");
    if (!std::isfinite(level) ||
        !std::all_of(column_offset.begin(), column_offset.end(), [](float v) { return std::isfinite(v); }))
        throw Error("strip filter: expected finite offsets");
    if (!n) return;
    if (destination == Device::CPU && !column_offset.empty() &&
        block_spectra_core::overlaps(column_offset.data(), column_offset.size_bytes(),
                                     out.data(), out.size_bytes()))
        throw Error("strip filter: column offsets overlap the output");
    p.work.ensure(raw.size());
    auto* dst = out.data();
    const bool download = p.device != destination;
    if (download) {
        p.result.ensure(out.size());
        dst = p.result.data();
    }
    const flatfield_core::NormalizeStrip normalize{p.stage(raw, p.input), p.stage(row0, p.starts),
        p.dark.data(), p.gain.data(), p.stage(scale, p.scale), p.work.data(), w, w * h};
    VC_TOMOGRAPHY_ON(p.device, filter_strip, normalize, raw.size());
    p.fft->apply(p.work.data(), p.work.data(), int(n));
    const flatfield_core::LogStrip log{p.work.data(), p.stage(column_offset, p.offset), dst,
                                       w, w * keep, w * p.margin, level};
    VC_TOMOGRAPHY_ON(p.device, filter_strip, log, out.size());
    if (download) p.result.get(out.data(), out.size());
}

}  // namespace vc_tomography::calibration
