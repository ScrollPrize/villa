#pragma once
#include "common/block_spectra_core.hpp"
#include "common/projector_fourier.hpp"

namespace vc_tomography::projection::kernel::opposed {

struct Patch {
    // Frame, row and column at the top left, plus derivatives in y and x.
    double start[3], dy[3], dx[3];
    HR_HD double at(int k, double y, double x) const {
        return ::fma(y, dy[k], ::fma(x, dx[k], start[k]));
    }
};

struct Gather {
    const Patch* patches;
    const float* data;
    float* output;
    int frames, rows, cols, height, width, tile_h, tile_w, ny, nx;

    HR_HD void operator()(std::size_t i) const {
        const std::size_t view = i / width / height;
        const int x = int(i % width), y = int((i / width) % height);
        const Patch& p = patches[(view*ny + y/tile_h)*nx + x/tile_w];
        const int v = y % tile_h, u = x % tile_w;
        output[i] = block_spectra_core::sample_volume(data + view*frames*rows*cols,
                frames, rows, cols, p.at(0, v, u), p.at(1, v, u), p.at(2, v, u), interp_core::Lanczos3);
    }
};

// Fixed summation order across backends, including the final short batch.
struct WeightedSum {
    static constexpr int lanes = 128;
    const float* data;
    const double* window;
    double* partial;
    std::size_t pixels;
    HR_HD void operator()(std::size_t i) const {
        double sum = 0;
        for (std::size_t k = i%lanes; k < pixels; k += lanes)
            sum += data[(i/lanes)*pixels+k]*window[k];
        partial[i] = sum;
    }
};
struct Mean {
    const double* partial;
    double* means;
    double total;
    HR_HD void operator()(std::size_t i) const {
        double sum = 0;
        for (int k = 0; k < WeightedSum::lanes; ++k) sum += partial[i*WeightedSum::lanes+k];
        means[i] = sum/total;
    }
};
struct Taper {
    float* data;
    const double* window;
    const double* means;
    std::size_t pixels;
    HR_HD void operator()(std::size_t i) const {
        data[i] = float((data[i]-means[i/pixels])*window[i%pixels]);
    }
};
struct CrossSpectrum {
    const spectral::Complex* data;
    double* sums;
    std::size_t pairs, bins;
    HR_HD void operator()(std::size_t i) const {
        double* s = sums+4*i;
        double re = s[0], im = s[1], aa = s[2], bb = s[3];
        for (std::size_t k = 0; k < pairs; ++k) {
            const auto a = data[k*bins+i], b = data[(pairs+k)*bins+i];
            re += double(a.re)*b.re + double(a.im)*b.im;
            im += double(a.im)*b.re - double(a.re)*b.im;
            aa += double(a.re)*a.re + double(a.im)*a.im;
            bb += double(b.re)*b.re + double(b.im)*b.im;
        }
        s[0] = re;
        s[1] = im;
        s[2] = aa;
        s[3] = bb;
    }
};

#ifdef VC_TOMOGRAPHY_WITH_CUDA
namespace cuda {
void run(Gather, std::size_t);
void run(WeightedSum, std::size_t);
void run(Mean, std::size_t);
void run(Taper, std::size_t);
void run(CrossSpectrum, std::size_t);
}
#endif

}  // namespace vc_tomography::projection::kernel::opposed
