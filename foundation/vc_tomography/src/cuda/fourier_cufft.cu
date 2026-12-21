// CUDA FourierFilter on cuFFT: pad kernel -> batched R2C -> multiply -> C2R -> crop kernel.
// Frames are processed in batches to bound the padded work buffer.
#include <cufft.h>

#include <algorithm>
#include <cmath>
#include <complex>

#include "common/fourier_core.hpp"
#include "cuda_utils.cuh"
#include "cufft_utils.cuh"
#include "vc_tomography/fourier.hpp"

namespace vc_tomography::cuda {

namespace {

// one thread per padded sample; `rows` = padded rows per item (ph, or 1 for 1D rows)
__global__ void pad_kernel(const float* __restrict__ in, float* __restrict__ out, int n_items, int rows,
                           int pw, int h, int w, int pad_top, int pad_left, PadMode mode, bool two_d) {
    const size_t total = static_cast<size_t>(n_items) * rows * pw;
    VC_TOMOGRAPHY_GRID_STRIDE(k, total) {
        const int c = static_cast<int>(k % pw);
        const int r = static_cast<int>((k / pw) % rows);
        const size_t item = k / (static_cast<size_t>(pw) * rows);
        const int sr = two_d ? pad_source_index(r - pad_top, h, mode) : 0;
        const int sc = pad_source_index(c - pad_left, w, mode);
        const float* src = in + item * static_cast<size_t>(two_d ? h * w : w);
        out[k] = (sr < 0 || sc < 0) ? 0.f : src[static_cast<size_t>(sr) * w + sc];
    }
}

__global__ void multiply_kernel(cufftComplex* __restrict__ data, const float* __restrict__ filter,
                                const float* __restrict__ filter_imag, size_t per_item, size_t total, float norm, float imag_norm) {
    VC_TOMOGRAPHY_GRID_STRIDE(k, total) {
        const float fr = filter[k % per_item] * norm, fi = filter_imag ? filter_imag[k % per_item] * imag_norm : 0.f;
        fourier_core::filter_bin(data[k].x, data[k].y, fr, fi, filter_imag != nullptr);
    }
}

__global__ void multiply_copy_kernel(const cufftComplex* __restrict__ src, cufftComplex* __restrict__ dst,
                                     const float* __restrict__ filter, const float* __restrict__ filter_imag,
                                     size_t per_item, size_t total, float norm) {
    VC_TOMOGRAPHY_GRID_STRIDE(k, total) {
        const float fr = filter[k % per_item] * norm, fi = filter_imag ? filter_imag[k % per_item] * norm : 0.f;
        float re = src[k].x, im = src[k].y;
        fourier_core::filter_bin(re, im, fr, fi, filter_imag != nullptr);
        dst[k] = make_cuFloatComplex(re, im);
    }
}

__global__ void crop_kernel(const float* __restrict__ in, float* __restrict__ out, int n_items, int rows,
                            int pw, int out_rows, int w, int pad_top, int pad_left) {
    const size_t total = static_cast<size_t>(n_items) * out_rows * w;
    VC_TOMOGRAPHY_GRID_STRIDE(k, total) {
        const int c = static_cast<int>(k % w);
        const int r = static_cast<int>((k / w) % out_rows);
        const size_t item = k / (static_cast<size_t>(w) * out_rows);
        out[k] = in[(item * rows + r + pad_top) * pw + c + pad_left];
    }
}

__global__ void fold_kernel(const float* __restrict__ in, float* __restrict__ out, size_t total,
                            int rows, int pw, int h, int w, const int* y, const int* x) {
    VC_TOMOGRAPHY_GRID_STRIDE(k, total) {
        const int col = int(k % w), row = int((k / w) % h);
        const size_t item = k / (size_t(h) * w);
        out[k] = fourier_core::fold(in + item * rows * pw, pw, y, x, row, col);
    }
}

// Short strips with a tall halo spend most of a 2D FFT transforming copies
// of the same rows. At each horizontal frequency the entire vertical operation
// is a small matrix C_y F_y^-1 diag(H) F_y P_y. Form it once by summing the
// vertical impulse response over all source aliases. No kernel truncation.
std::vector<cufftComplex> strip_matrix(const FourierFilterSpec& p) {
    using C = std::complex<double>;
    const int h = p.h, ph = p.ph, nc = p.pw / 2 + 1;
    const double step = 2 * std::acos(-1.) / ph;
    std::vector<C> impulse(ph * nc);
    for (int dy = 0; dy < ph; ++dy) {
        for (int ky = 0; ky < ph; ++ky) {
            const C z = std::polar(1. / (ph * p.pw), step * ky * dy);
            for (int k = 0; k < nc; ++k) {
                const int i = ky * nc + k;
                impulse[dy * nc + k] += z * C(p.filter[i], p.filter_imag.empty() ? 0 : p.filter_imag[i]);
            }
        }
    }
    std::vector<C> m(h * h * nc);
    for (int y = 0; y < ph; ++y) {
        const int col = pad_source_index(y - p.pad_top, h, p.mode);
        if (col < 0) continue;
        for (int row = 0; row < h; ++row) {
            const int dy = (row + p.pad_top + ph - y) % ph;
            for (int k = 0; k < nc; ++k) m[(row * h + col) * nc + k] += impulse[dy * nc + k];
        }
    }
    std::vector<cufftComplex> result(m.size());
    for (int i = 0; i < int(m.size()); ++i) {
        const int k = i % nc;
        result[i] = make_cuFloatComplex(float(m[i].real()), k == 0 || 2*k == p.pw ? 0.f : float(m[i].imag()));
    }
    return result;
}

// One warp per strip, reusing each input for a tile of output rows.
constexpr int tile_rows = 4;
template<bool Transpose>
__global__ void mix_rows(const cufftComplex* __restrict__ in, cufftComplex* __restrict__ out,
                         const cufftComplex* __restrict__ matrix, int n, int h, int nc) {
    const int item = blockIdx.x * blockDim.y + threadIdx.y;
    const int row = blockIdx.y * tile_rows;
    const int k = blockIdx.z * blockDim.x + threadIdx.x;
    if (item >= n || k >= nc) return;
    const int start = item * h * nc + k;
    cufftComplex acc[tile_rows]{};
    for (int j = 0; j < h; ++j) {
        const auto x = in[start + j * nc];
#pragma unroll
        for (int t = 0; t < tile_rows; ++t) {
            if (row + t >= h) break;
            const int ij = Transpose ? j * h + row + t : (row + t) * h + j;
            const auto a = matrix[ij * nc + k];
            const float im = Transpose ? -a.y : a.y;
            acc[t].x += a.x * x.x - im * x.y;
            acc[t].y += a.x * x.y + im * x.x;
        }
    }
#pragma unroll
    for (int t = 0; t < tile_rows; ++t)
        if (row + t < h) out[start + (row + t) * nc] = acc[t];
}

template<bool Transpose>
__global__ void unpack_rows(const float* __restrict__ src, float* __restrict__ dst,
                            int total, int pw, int w, int left, const int* map) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += blockDim.x * gridDim.x) {
        const int k = i % w;
        const float* line = src + (i / w) * pw;
        if constexpr (Transpose) {
            float sum = 0;
            for (int j = map[k]; j < map[k+1]; ++j) sum += line[map[j]];
            dst[i] = sum;
        } else dst[i] = line[left + k];
    }
}

class CufftFourierFilter final : public FourierFilter {
  public:
    explicit CufftFourierFilter(const FourierFilterSpec& s) : FourierFilter(s) {
        validate(spec_);
        rows_ = spec_.ndim == 2 ? spec_.ph : 1;
        nc_ = static_cast<size_t>(spec_.pw / 2 + 1);
        d_filter_.upload(spec_.filter.data(), spec_.filter.size());
        if (!spec_.filter_imag.empty()) d_filter_imag_.upload(spec_.filter_imag.data(), spec_.filter_imag.size());
        VC_TOMOGRAPHY_CUDA_CHECK(cudaDeviceSynchronize());
        // batch: ~256 MB of padded real data per pass
        const size_t item_bytes = static_cast<size_t>(rows_) * spec_.pw * sizeof(float);
        batch_ = static_cast<int>(std::max<size_t>(1, (256u << 20) / item_bytes));
        norm_ = 1.f / static_cast<float>(static_cast<size_t>(rows_) * spec_.pw);
    }

  protected:
    void on_filter_changed() override {
        matrix_.reset();
        d_filter_.upload(spec_.filter.data(), spec_.filter.size());
        if (!spec_.filter_imag.empty()) d_filter_imag_.upload(spec_.filter_imag.data(), spec_.filter_imag.size());
        VC_TOMOGRAPHY_CUDA_CHECK(cudaDeviceSynchronize());
    }

  public:
    void apply(const float* in, float* out, int n_frames, void* stream) override {
        run(in, out, n_frames, stream, false);
    }
    void adjoint(const float* in, float* out, int n_frames, void* stream) override {
        run(in, out, n_frames, stream, true);
    }

  private:
    template<bool Transpose>
    void strips(const float* in, float* out, int frames, cudaStream_t stream) {
        const auto& p = spec_;
        if (!matrix_.data()) {
            const auto m = strip_matrix(p);
            matrix_.upload(m.data(), m.size(), stream);
            VC_TOMOGRAPHY_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        const int h = p.h, nc = int(nc_);
        const int batch = std::min((256 << 20) / int(h * p.pw * sizeof(float)), 65535 * 8);
        for (int i = 0; i < frames;) {
            const int n = std::min(batch, frames - i), rows = n * h;
            const int nr = rows * p.pw, nf = rows * nc, total = rows * p.w;
            const auto offset = std::size_t(i) * h * p.w;
            Plans& plans = plans_for(rows, true);
            auto* real = grown(fft_scratch().real[0], nr);
            auto* freq = grown(fft_scratch().cplx[0], nf);
            auto* mixed = grown(fft_scratch().cplx[1], nf);
            pad_kernel<<<grid_for(nr), 256, 0, stream>>>(in + offset, real, rows, 1, p.pw, 1, p.w, 0, p.pad_left,
                                                        Transpose ? PadMode::Zero : p.mode, false);
            VC_TOMOGRAPHY_CUDA_CHECK(cudaGetLastError());
            cufft_check(cufftExecR2C(plans.fwd.bind(stream), real, freq), "strip R2C");
            const dim3 grid((n + 7) / 8, (h + tile_rows - 1) / tile_rows, (nc + 31) / 32);
            mix_rows<Transpose><<<grid, dim3(32, 8), 0, stream>>>(freq, mixed, matrix_.data(), n, h, nc);
            VC_TOMOGRAPHY_CUDA_CHECK(cudaGetLastError());
            cufft_check(cufftExecC2R(plans.inv.bind(stream), mixed, real), "strip C2R");
            unpack_rows<Transpose><<<grid_for(total), 256, 0, stream>>>(real, out + offset, total, p.pw, p.w,
                                                                       p.pad_left, fold_x_.data());
            VC_TOMOGRAPHY_CUDA_CHECK(cudaGetLastError());
            i += n;
        }
        VC_TOMOGRAPHY_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    void run(const float* in, float* out, int n_frames, void* stream, bool transpose) {
        const auto& p = spec_;
        cudaStream_t s = as_stream(stream);
        const int out_rows = p.ndim == 2 ? p.h : 1;
        if (transpose && !fold_x_.data()) {
            auto y = fourier_core::fold_map(out_rows, rows_, p.ndim == 2 ? p.pad_top : 0, p.mode);
            auto x = fourier_core::fold_map(p.w, p.pw, p.pad_left, p.mode);
            fold_y_.upload(y.data(), y.size(), s);
            fold_x_.upload(x.data(), x.size(), s);
            VC_TOMOGRAPHY_CUDA_CHECK(cudaStreamSynchronize(s));
        }
        // Amortize matrix construction over a large stack. Bound both the
        // dense vertical work and the size of the cached complex coefficients.
        if (p.ndim == 2 && n_frames >= 128 && p.h <= 24 && p.ph >= 2*p.h && p.ph <= 96 && p.pw <= 1024) {
            if (transpose) return strips<true>(in, out, n_frames, s);
            return strips<false>(in, out, n_frames, s);
        }
        const int items_total = p.ndim == 2 ? n_frames : n_frames * p.h;
        const size_t in_item = static_cast<size_t>(p.ndim == 2 ? p.h * p.w : p.w);
        for (int i0 = 0; i0 < items_total; i0 += batch_) {
            const int n = std::min(batch_, items_total - i0);
            Plans& plans = plans_for(n);
            const size_t n_real = static_cast<size_t>(n) * rows_ * p.pw;
            const size_t n_cplx = static_cast<size_t>(n) * rows_ * nc_;
            float* const real = grown(fft_scratch().real[0], n_real);
            cufftComplex* const cplx = grown(fft_scratch().cplx[0], n_cplx);
            pad_kernel<<<grid_for(n_real), 256, 0, s>>>(in + i0 * in_item, real, n, rows_, p.pw,
                                                        p.h, p.w, p.pad_top, p.pad_left, transpose ? PadMode::Zero : p.mode, p.ndim == 2);
            VC_TOMOGRAPHY_CUDA_CHECK(cudaGetLastError());
            cufft_check(cufftExecR2C(plans.fwd.bind(s), real, cplx), "R2C");
            multiply_kernel<<<grid_for(n_cplx), 256, 0, s>>>(cplx, d_filter_.data(),
                                                             spec_.filter_imag.empty() ? nullptr : d_filter_imag_.data(),
                                                             rows_ * nc_, n_cplx, norm_, transpose ? -norm_ : norm_);
            VC_TOMOGRAPHY_CUDA_CHECK(cudaGetLastError());
            cufft_check(cufftExecC2R(plans.inv.bind(s), cplx, real), "C2R");
            const size_t n_out = static_cast<size_t>(n) * out_rows * p.w;
            if (transpose)
                fold_kernel<<<grid_for(n_out), 256, 0, s>>>(real, out + i0 * in_item, n_out, rows_, p.pw,
                                                            out_rows, p.w, fold_y_.data(), fold_x_.data());
            else
                crop_kernel<<<grid_for(n_out), 256, 0, s>>>(real, out + i0 * in_item, n, rows_, p.pw,
                                                             out_rows, p.w, p.ndim == 2 ? p.pad_top : 0, p.pad_left);
            VC_TOMOGRAPHY_CUDA_CHECK(cudaGetLastError());
        }
        VC_TOMOGRAPHY_CUDA_CHECK(cudaStreamSynchronize(s));
    }

  public:
    std::size_t spectrum_floats() const override {
        if (spec_.ndim != 2) throw Error("two-stage filtering: 2D filters only");
        return static_cast<std::size_t>(rows_) * nc_ * 2;
    }
    void forward(const float* in, float* spectrum, int n_frames, void* stream) override {
        const auto& p = spec_;
        cudaStream_t s = as_stream(stream);
        const size_t in_item = static_cast<size_t>(p.h) * p.w, per = static_cast<size_t>(rows_) * nc_;
        auto* spec = reinterpret_cast<cufftComplex*>(spectrum);
        (void)spectrum_floats();
        for (int i0 = 0; i0 < n_frames; i0 += batch_) {
            const int n = std::min(batch_, n_frames - i0);
            Plans& plans = plans_for(n);
            const size_t n_real = static_cast<size_t>(n) * rows_ * p.pw;
            float* const real = grown(fft_scratch().real[0], n_real);
            pad_kernel<<<grid_for(n_real), 256, 0, s>>>(in + i0 * in_item, real, n, rows_, p.pw, p.h, p.w,
                                                        p.pad_top, p.pad_left, p.mode, true);
            VC_TOMOGRAPHY_CUDA_CHECK(cudaGetLastError());
            cufft_check(cufftExecR2C(plans.fwd.bind(s), real, spec + i0 * per), "R2C");
        }
    }
    void inverse(const float* spectrum, float* out, int n_frames, void* stream) override {
        const auto& p = spec_;
        cudaStream_t s = as_stream(stream);
        const size_t out_item = static_cast<size_t>(p.h) * p.w, per = static_cast<size_t>(rows_) * nc_;
        const auto* spec = reinterpret_cast<const cufftComplex*>(spectrum);
        (void)spectrum_floats();
        for (int i0 = 0; i0 < n_frames; i0 += batch_) {
            const int n = std::min(batch_, n_frames - i0);
            Plans& plans = plans_for(n);
            const size_t n_real = static_cast<size_t>(n) * rows_ * p.pw, n_cplx = static_cast<size_t>(n) * per;
            float* const real = grown(fft_scratch().real[0], n_real);
            cufftComplex* const cplx = grown(fft_scratch().cplx[0], n_cplx);
            multiply_copy_kernel<<<grid_for(n_cplx), 256, 0, s>>>(
                spec + i0 * per, cplx, d_filter_.data(),
                spec_.filter_imag.empty() ? nullptr : d_filter_imag_.data(), per, n_cplx, norm_);
            VC_TOMOGRAPHY_CUDA_CHECK(cudaGetLastError());
            cufft_check(cufftExecC2R(plans.inv.bind(s), cplx, real), "C2R");
            const size_t n_out = static_cast<size_t>(n) * out_item;
            crop_kernel<<<grid_for(n_out), 256, 0, s>>>(real, out + i0 * out_item, n, rows_, p.pw, p.h, p.w,
                                                         p.pad_top, p.pad_left);
            VC_TOMOGRAPHY_CUDA_CHECK(cudaGetLastError());
        }
    }

  private:
    // plans by batch size (full passes and the remainder pass of a frame count keep their plans); they work in the
    // thread's shared work area, and the padded frames and their spectra are the thread's shared buffers (cufft_utils.cuh)
    struct Plans { int n = 0, rank = 0; CufftPlan fwd, inv; };
    Plans& plans_for(int n, bool rows_only = false) {
        const int rank = rows_only ? 1 : spec_.ndim;
        for (auto& p : plans_)
            if (p.n == n && p.rank == rank) return p;
        if (plans_.size() >= 4) plans_.erase(plans_.begin());
        Plans p;
        p.n = n;
        p.rank = rank;
        int dims[2] = {spec_.ph, spec_.pw};
        p.fwd.make(rank, dims + (2 - rank), CUFFT_R2C, n, "plan R2C");
        p.inv.make(rank, dims + (2 - rank), CUFFT_C2R, n, "plan C2R");
        plans_.push_back(std::move(p));
        return plans_.back();
    }
    std::vector<Plans> plans_;

    DeviceBuffer<float> d_filter_, d_filter_imag_;
    DeviceBuffer<cufftComplex> matrix_;
    DeviceBuffer<int> fold_y_, fold_x_;
    int batch_ = 1, rows_ = 1;
    size_t nc_ = 0;
    float norm_ = 1.f;
};

}  // namespace

std::unique_ptr<FourierFilter> make_fourier_filter(const FourierFilterSpec& spec) {
    return std::make_unique<CufftFourierFilter>(spec);
}

}  // namespace vc_tomography::cuda
