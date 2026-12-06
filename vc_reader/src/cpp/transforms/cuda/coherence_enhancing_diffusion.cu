#include "channel.cuh"
#include "structure_gradients.cuh"
#include "../shared/coherence_enhancing_diffusion.hpp"

namespace vcr::transforms::cuda {
namespace {
template<int D, class Index> struct FastGrid {
    static constexpr int dim = D;
    Index n[D], stride[D];
    std::size_t size;
    explicit FastGrid(const Shape& s) : size(product(s)) {
        for (int a = D - 1; a >= 0; --a) {
            n[a] = Index(s[a]);
            stride[a] = a == D - 1 ? Index(1) : stride[a + 1] * n[a + 1];
        }
    }
    __device__ std::size_t coord(std::size_t i, int a) const {
        return std::size_t(Index(i) / stride[a] % n[a]);
    }
};
template<class T> struct Tensor {
    __device__ void operator()(KernelIndex vcr_launch, T* tensor, std::size_t n, int d, T lambda, T exponent, T alpha) const {
        EACH_INDEX(n) diffusion_detail::diffusion_tensor(tensor,n,i,d,lambda,exponent,alpha);
    }
};
template<class T, class GridLayout> struct Flux {
    __device__ void operator()(KernelIndex vcr_launch, const T* input, const T* tensor, T* flux, GridLayout g) const {
        EACH_INDEX(g.size) diffusion_detail::flux(input,tensor,flux,g,i,g.dim);
    }
};
template<class T, class GridLayout> struct Update {
    __device__ void operator()(KernelIndex vcr_launch, T* input, const T* flux, GridLayout g, T dt) const {
        EACH_INDEX(g.size) input[i] = diffusion_detail::update(input,flux,g,i,g.dim,dt);
    }
};
} // namespace

void apply_cuda(const CoherenceEnhancingDiffusion& t, Sample& s, const Parameters& p, Session& session) {
    if (t.num_steps == 0) return;
    apply_channels(t,s,p,session,[](const auto& t, auto data, const Grid& g, const ChannelPlan&) {
        using T = typename decltype(data)::value_type;
        using namespace structure_tensor_detail;
        auto run = [&](auto layout) {
            using GridLayout = std::decay_t<decltype(layout)>;
            const auto st = diffusion_detail::tensor_options(t);
            const int d = int(g.shape.size()), count = component_count(d);
            const auto n = g.size;
            structure_detail::Gradients<T> gradients(st,g,false);
            const auto integration = integration_taps(st,d);
            Buffer<T> tensor(count*n), flux(d*n);
            for (int step = 0; step < t.num_steps; ++step) {
                gradients.compute(data.ptr,st,g);
                for (int c = 0; c < count; ++c) {
                    int a,b; component_axes(c,d,a,b);
                    filter_detail::separable_product_into(
                        gradients.pointers[a],gradients.pointers[b],
                        tensor.ptr+c*n,gradients.local.ptr,g,integration,st.boundary);
                }
                launch(blocks(n),256,0,vcr::device::stream(),Tensor<T>{},tensor.ptr,n,d,T(t.lambda),T(t.exponent),T(t.alpha));
                launch(blocks(n),256,0,vcr::device::stream(),Flux<T,GridLayout>{},data.ptr,tensor.ptr,flux.ptr,layout);
                launch(blocks(n),256,0,vcr::device::stream(),Update<T,GridLayout>{},data.ptr,flux.ptr,layout,T(t.step_size));
            }
            check(cudaGetLastError());
        };
        if (g.size <= 0xffffffffull) {
            if (g.shape.size() == 3) run(FastGrid<3, unsigned>(g.shape));
            else run(FastGrid<2, unsigned>(g.shape));
        } else {
            volume_detail::with_grid(g.shape, run);
        }
    });
}
} // namespace vcr::transforms::cuda
