#include "channel.cuh"
#include "../cpu/ridges.hpp"
namespace vcr::transforms::cuda {
namespace {
template<class T> __device__ inline T d1_axis(const T* in, std::size_t base, std::size_t x, std::size_t n, std::size_t stride) {
    return ridge_detail::derivative(in, base, x, n, stride);
}

// Compute D_r(D_q(u)) at voxel i in exact float/double order matching sequential derivative passes.
template<class T> __device__ inline T d2_pair(const T* in, std::size_t i,
                                              std::size_t cr, std::size_t nr, std::size_t sr,
                                              std::size_t cq, std::size_t nq, std::size_t sq) {
    const bool same = sr == sq;
    if (cr == 0) {
        const T f0 = d1_axis(in, i, cq, nq, sq);
        const T f1 = d1_axis(in, i + sr, same ? cq + 1 : cq, nq, sq);
        const T f2 = d1_axis(in, i + 2 * sr, same ? cq + 2 : cq, nq, sq);
        return T(-1.5) * f0 + T(2) * f1 - T(0.5) * f2;
    }
    if (cr + 1 == nr) {
        const T f0 = d1_axis(in, i, cq, nq, sq);
        const T f1 = d1_axis(in, i - sr, same ? cq - 1 : cq, nq, sq);
        const T f2 = d1_axis(in, i - 2 * sr, same ? cq - 2 : cq, nq, sq);
        return T(1.5) * f0 - T(2) * f1 + T(0.5) * f2;
    }
    const T fp = d1_axis(in, i + sr, same ? cq + 1 : cq, nq, sq);
    const T fm = d1_axis(in, i - sr, same ? cq - 1 : cq, nq, sq);
    return (fp - fm) * T(0.5);
}

template<class T, class Index> __device__ void ridges_3d(KernelIndex vcr_launch, const T* __restrict__ in, T* __restrict__ out,
                                                         Index nz, Index ny, Index nx,
                                                         double sigma, double gamma, double b1, double b2) {
    const std::size_t sy = nx, sz = std::size_t(ny) * nx, total = std::size_t(nz) * sz;
    EACH_INDEX(total) {
        const Index u = Index(i);
        const Index x = u % nx;
        const Index t = u / nx;
        const Index y = t % ny;
        const Index z = t / ny;
        T hzz, hzy, hzx, hyy, hyx, hxx;
        if (z >= 2 && z + 2 < nz && y >= 2 && y + 2 < ny && x >= 2 && x + 2 < nx) {
            const T center = in[i];
            hzz = ((in[i + 2 * sz] - center) * T(0.5) - (center - in[i - 2 * sz]) * T(0.5)) * T(0.5);
            hyy = ((in[i + 2 * sy] - center) * T(0.5) - (center - in[i - 2 * sy]) * T(0.5)) * T(0.5);
            hxx = ((in[i + 2]      - center) * T(0.5) - (center - in[i - 2])      * T(0.5)) * T(0.5);
            hzy = ((in[i + sz + sy] - in[i + sz - sy]) * T(0.5) - (in[i - sz + sy] - in[i - sz - sy]) * T(0.5)) * T(0.5);
            hzx = ((in[i + sz + 1]  - in[i + sz - 1])  * T(0.5) - (in[i - sz + 1]  - in[i - sz - 1])  * T(0.5)) * T(0.5);
            hyx = ((in[i + sy + 1]  - in[i + sy - 1])  * T(0.5) - (in[i - sy + 1]  - in[i - sy - 1])  * T(0.5)) * T(0.5);
        } else {
            hzz = d2_pair(in, i, z, nz, sz, z, nz, sz);
            hzy = d2_pair(in, i, z, nz, sz, y, ny, sy);
            hzx = d2_pair(in, i, z, nz, sz, x, nx, 1);
            hyy = d2_pair(in, i, y, ny, sy, y, ny, sy);
            hyx = d2_pair(in, i, y, ny, sy, x, nx, 1);
            hxx = d2_pair(in, i, x, nx, 1,  x, nx, 1);
        }
        double m[9] = {
            hzz, hzy, hzx,
            hzy, hyy, hyx,
            hzx, hyx, hxx
        };
        out[i] = T(ridge_detail::response(m, 3, sigma, gamma, b1, b2));
    }
}

template<class T, class Index> __device__ void ridges_2d(KernelIndex vcr_launch, const T* __restrict__ in, T* __restrict__ out,
                                                         Index ny, Index nx,
                                                         double sigma, double gamma, double b1, double b2) {
    const std::size_t sy = nx, total = std::size_t(ny) * nx;
    EACH_INDEX(total) {
        const Index u = Index(i);
        const Index x = u % nx, y = u / nx;
        T hyy, hyx, hxx;
        if (y >= 2 && y + 2 < ny && x >= 2 && x + 2 < nx) {
            const T center = in[i];
            hyy = ((in[i + 2 * sy] - center) * T(0.5) - (center - in[i - 2 * sy]) * T(0.5)) * T(0.5);
            hxx = ((in[i + 2]      - center) * T(0.5) - (center - in[i - 2])      * T(0.5)) * T(0.5);
            hyx = ((in[i + sy + 1] - in[i + sy - 1]) * T(0.5) - (in[i - sy + 1] - in[i - sy - 1]) * T(0.5)) * T(0.5);
        } else {
            hyy = d2_pair(in, i, y, ny, sy, y, ny, sy);
            hyx = d2_pair(in, i, y, ny, sy, x, nx, 1);
            hxx = d2_pair(in, i, x, nx, 1,  x, nx, 1);
        }
        double m[4] = {hyy, hyx, hyx, hxx};
        out[i] = T(ridge_detail::response(m, 2, sigma, gamma, b1, b2));
    }
}

template<class T, class Index> struct ridges_3d_call {
    template<class... A> __device__ void operator()(KernelIndex i, A... a) const { ridges_3d<T, Index>(i, a...); }
};
template<class T, class Index> struct ridges_2d_call {
    template<class... A> __device__ void operator()(KernelIndex i, A... a) const { ridges_2d<T, Index>(i, a...); }
};
} // namespace

void apply_cuda(const Ridges& t, Sample& s, const Parameters& p, Session& session) {
    apply_channels(t, s, p, session, [](const auto& t, auto data, const Grid& g, const ChannelPlan&) {
        using T = typename decltype(data)::value_type;
        const int d = int(g.shape.size());
        for (auto n : g.shape) require(n >= 3, "Ridges needs at least three samples on each spatial axis");
        Buffer<T> out(g.size);
        auto run = [&](auto idx_tag) {
            using Index = decltype(idx_tag);
            if (d == 3)
                launch(blocks(g.size), 256, 0, vcr::device::stream(), ridges_3d_call<T, Index>{},
                       data.ptr, out.ptr, Index(g.shape[0]), Index(g.shape[1]), Index(g.shape[2]),
                       t.sigma, t.gamma, t.beta1, t.beta2);
            else
                launch(blocks(g.size), 256, 0, vcr::device::stream(), ridges_2d_call<T, Index>{},
                       data.ptr, out.ptr, Index(g.shape[0]), Index(g.shape[1]),
                       t.sigma, t.gamma, t.beta1, t.beta2);
        };
        if (g.size <= 0xffffffffull) run(unsigned{}); else run(std::size_t{});
        check(cudaGetLastError());
        copy_device(data, View<T>{out.ptr, data.size});
    });
}
} // namespace vcr::transforms::cuda
