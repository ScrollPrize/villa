#include "common/projector_fourier_plan.hpp"
#include "each.hpp"
#include "common/projector_backend.hpp"
#include "fftw_plan.hpp"

namespace vc_tomography::projection::kernel::spectral {
namespace {
class CpuFFT final : public Transforms {
    FftwfPlan fwd, inv;
  public:
    CpuFFT(int w, int h, int n, float* real, Complex* spectrum) {
        const int shape[] = {h, w};
        const int rank = h == 1 ? 1 : 2;
        const int flags = FFTW_ESTIMATE;
        auto* freq = reinterpret_cast<fftwf_complex*>(spectrum);
        const int nr = h * w, nc = h * (w / 2 + 1);
        fwd = make_fftw_plan([&] {
            return fftwf_plan_many_dft_r2c(rank, shape + 2 - rank, n, real, nullptr, 1, nr,
                                            freq, nullptr, 1, nc, flags);
        });
        inv = make_fftw_plan([&] {
            return fftwf_plan_many_dft_c2r(rank, shape + 2 - rank, n, freq, nullptr, 1, nc,
                                            real, nullptr, 1, nr, flags);
        });
    }
    void forward(float* x, Complex* y) override { fftwf_execute_dft_r2c(fwd, x, reinterpret_cast<fftwf_complex*>(y)); }
    void inverse(Complex* y, float* x) override { fftwf_execute_dft_c2r(inv, reinterpret_cast<fftwf_complex*>(y), x); }
};
struct Host {
    static constexpr Device device = Device::CPU;
    static constexpr auto transform = cpu_fft;
    template <class F>
    static void run(std::size_t n, const F& f) { vc_tomography::cpu::each(n,f); }
    static constexpr auto maximum = cpu::maximum_magnitude;
    static constexpr auto convert = cpu::fixed_to_float;
};
}
std::unique_ptr<Transforms> cpu_fft(int w, int h, int n, float* real, Complex* spectrum) {
    return std::make_unique<CpuFFT>(w, h, n, real, spectrum);
}
std::unique_ptr<Plan> make_cpu(Lattice g, const Geometry& v) { return std::make_unique<Engine<Host>>(g, v); }
}  // namespace vc_tomography::projection::kernel::spectral
