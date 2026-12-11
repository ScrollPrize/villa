#include "../cpu/ringing_overshoot.hpp"
#include "channel.cuh"
#include "separable_filter.cuh"
namespace vcr::transforms::cuda {
void apply_cuda(const RingingOvershoot& t, Sample& s, const Parameters& p, Session& session) {
    apply_channels(t, s, p, session, [](const auto&, auto data, const Grid& g, const ChannelPlan& c) {
        using T = typename decltype(data)::value_type;
        const double cutoff = c.values[0];
        const int radius = int(c.values[1]);
        if (cutoff == 1) return;
        const auto weights = ringing_weights<T>(cutoff, radius);
        Buffer<T> tmp(g.size);
        T* src = data.ptr;
        T* dst = tmp.ptr;
        for (std::size_t a = 0; a < g.shape.size(); ++a) {
            filter_detail::convolve_axis(src, dst, g, int(a), weights, Boundary::Nearest);
            std::swap(src, dst);
        }
        if (src != data.ptr) copy_device(data, View<T>{src, data.size});
    });
}
} // namespace vcr::transforms::cuda
