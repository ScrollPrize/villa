#include "common/projector_fourier_plan.hpp"
#include "cufft_utils.cuh"
#include "fixed_sum.cuh"

namespace vc_tomography::projection::kernel::spectral {
namespace {
using namespace vc_tomography::cuda;

class DeviceFFT final : public Transforms {
    CufftPlan fwd, inv;
  public:
    DeviceFFT(int w, int h, int n) {
        int shape[] = {h, w};
        const int rank = h == 1 ? 1 : 2;
        fwd.make(rank, shape + 2 - rank, CUFFT_R2C, n, "projection R2C");
        inv.make(rank, shape + 2 - rank, CUFFT_C2R, n, "projection C2R");
    }
    void forward(float* x, Complex* y) override {
        cufft_check(cufftExecR2C(fwd.bind(nullptr), x, reinterpret_cast<cufftComplex*>(y)), "projection R2C");
    }
    void inverse(Complex* y, float* x) override {
        cufft_check(cufftExecC2R(inv.bind(nullptr), reinterpret_cast<cufftComplex*>(y), x), "projection C2R");
    }
};

struct GPU {
    static constexpr Device device = Device::CUDA;
    DeviceBuffer<unsigned> scratch;
    static constexpr auto transform = cuda_fft;
    template <class F>
    static void run(std::size_t n, const F& f) { each(n,f); }
    float maximum(const float* v, std::size_t n) { return max_abs(v, n, scratch, nullptr); }
    static void convert(const Sum* sums, float* out, std::size_t n, double unit) {
        fixed_to_float_kernel<<<grid_for(n),256>>>(sums, out, n, unit);
        VC_TOMOGRAPHY_CUDA_CHECK(cudaGetLastError());
    }
};
}
std::unique_ptr<Transforms> cuda_fft(int w, int h, int n, float*, Complex*) {
    return std::make_unique<DeviceFFT>(w, h, n);
}
std::unique_ptr<Plan> make_cuda(Lattice g, const Geometry& v) { return std::make_unique<Engine<GPU>>(g, v); }
}  // namespace vc_tomography::projection::kernel::spectral
