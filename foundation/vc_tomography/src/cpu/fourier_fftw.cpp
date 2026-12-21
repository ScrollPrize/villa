// CPU FourierFilter on FFTW (single precision). Frames (2D) or rows (1D) are
// distributed over OpenMP threads; each thread owns aligned work buffers and
// all threads share one plan (fftwf_execute_dft_* is thread safe).
#include <fftw3.h>
#include <omp.h>

#include <mutex>
#include <algorithm>
#include <vector>

#include "common/fourier_core.hpp"
#include "vc_tomography/fourier.hpp"
#include "cpu/fftw_plan.hpp"

namespace vc_tomography {
std::mutex& fftw_planner_mutex() {
    static std::mutex m;
    return m;
}
}  // namespace vc_tomography

namespace vc_tomography::cpu {

namespace {

struct FftwBuf {
    float* real = nullptr;
    fftwf_complex* cplx = nullptr;
    FftwBuf(std::size_t nr, std::size_t nc)
        : real(fftwf_alloc_real(nr)), cplx(fftwf_alloc_complex(nc)) {
        if (!real || !cplx) throw Error("fftw allocation failed");
    }
    ~FftwBuf() { fftwf_free(real); fftwf_free(cplx); }
    FftwBuf(const FftwBuf&) = delete;
    FftwBuf& operator=(const FftwBuf&) = delete;
};

class FftwFourierFilter final : public FourierFilter {
  public:
    explicit FftwFourierFilter(const FourierFilterSpec& s) : FourierFilter(s) {
        validate(spec_);
        const auto& p = spec_;
        rows_ = p.ndim == 2 ? p.ph : 1;
        nc_ = static_cast<std::size_t>(p.pw / 2 + 1);
        FftwBuf tmp(static_cast<std::size_t>(rows_) * p.pw, rows_ * nc_);
        fwd_ = make_fftw_plan([&] {
            return p.ndim == 2 ? fftwf_plan_dft_r2c_2d(p.ph, p.pw, tmp.real, tmp.cplx, FFTW_ESTIMATE) : fftwf_plan_dft_r2c_1d(p.pw, tmp.real, tmp.cplx, FFTW_ESTIMATE);
        });
        inv_ = make_fftw_plan([&] {
            return p.ndim == 2 ? fftwf_plan_dft_c2r_2d(p.ph, p.pw, tmp.cplx, tmp.real, FFTW_ESTIMATE) : fftwf_plan_dft_c2r_1d(p.pw, tmp.cplx, tmp.real, FFTW_ESTIMATE);
        });
        norm_ = 1.f / static_cast<float>(static_cast<std::size_t>(rows_) * p.pw);
    }

    void apply(const float* in, float* out, int n_frames, void*) override {
        run<false>(in, out, n_frames);
    }
    void adjoint(const float* in, float* out, int n_frames, void*) override {
        run<true>(in, out, n_frames);
    }

  private:
    template<bool Transpose>
    void run(const float* in, float* out, int n_frames) {
        const auto& p = spec_;
        // unit of work: a whole frame (2D) or one row (1D)
        const std::ptrdiff_t n_items = p.ndim == 2 ? n_frames : static_cast<std::ptrdiff_t>(n_frames) * p.h;
        if (n_items == 0) return;
        const int out_rows = p.ndim == 2 ? p.h : 1;
        const int top = p.ndim == 2 ? p.pad_top : 0;
        const auto mode = Transpose ? PadMode::Zero : p.mode;
        std::vector<int> rows, cols;
        if constexpr (Transpose) {
            rows = fourier_core::fold_map(out_rows, rows_, top, p.mode);
            cols = fourier_core::fold_map(p.w, p.pw, p.pad_left, p.mode);
        }
        // A full BM18 detector FFT can require hundreds of MB per worker.
        // Do not allocate idle worker buffers when filtering only one frame.
        const int workers = static_cast<int>(std::min<std::ptrdiff_t>(omp_get_max_threads(), n_items));
#pragma omp parallel num_threads(workers)
        {
            FftwBuf buf(static_cast<std::size_t>(rows_) * p.pw, rows_ * nc_);
#pragma omp for schedule(dynamic)
            for (std::ptrdiff_t item = 0; item < n_items; ++item) {
                const float* src = in + item * static_cast<std::ptrdiff_t>(p.ndim == 2 ? p.h * p.w : p.w);
                float* dst = out + item * static_cast<std::ptrdiff_t>(p.ndim == 2 ? p.h * p.w : p.w);
                // pad
                for (int r = 0; r < rows_; ++r) {
                    const int sr = p.ndim == 2 ? pad_source_index(r - p.pad_top, p.h, mode) : 0;
                    float* prow = buf.real + static_cast<std::size_t>(r) * p.pw;
                    if (sr < 0) {
                        std::fill(prow, prow + p.pw, 0.f);
                        continue;
                    }
                    const float* srow = src + static_cast<std::size_t>(sr) * p.w;
                    for (int c = 0; c < p.pw; ++c) {
                        const int sc = pad_source_index(c - p.pad_left, p.w, mode);
                        prow[c] = sc < 0 ? 0.f : srow[sc];
                    }
                }
                fftwf_execute_dft_r2c(fwd_, buf.real, buf.cplx);
                const std::size_t nf = rows_ * nc_;
                const bool complex = !p.filter_imag.empty();
                const float imag_norm = Transpose ? -norm_ : norm_;
                for (std::size_t k = 0; k < nf; ++k)
                    fourier_core::filter_bin(buf.cplx[k][0], buf.cplx[k][1], p.filter[k] * norm_, complex ? p.filter_imag[k] * imag_norm : 0.f, complex);
                fftwf_execute_dft_c2r(inv_, buf.cplx, buf.real);
                for (int r = 0; r < out_rows; ++r) {
                    float* line = dst + std::size_t(r) * p.w;
                    if constexpr (Transpose) {
                        for (int c = 0; c < p.w; ++c)
                            line[c] = fourier_core::fold(buf.real, p.pw, rows.data(), cols.data(), r, c);
                    } else {
                        const float* prow = buf.real + std::size_t(r + top) * p.pw + p.pad_left;
                        std::copy(prow, prow + p.w, line);
                    }
                }
            }
        }
    }

    FftwfPlan fwd_, inv_;
    int rows_ = 1;
    std::size_t nc_ = 0;
    float norm_ = 1.f;
};

}  // namespace

std::unique_ptr<FourierFilter> make_fourier_filter(const FourierFilterSpec& spec) {
    return std::make_unique<FftwFourierFilter>(spec);
}

}  // namespace vc_tomography::cpu
