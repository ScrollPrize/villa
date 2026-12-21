#pragma once
// One bin of a spectrum times a Fourier filter's, shared by the CPU (FFTW) and CUDA (cuFFT) filters: real (fi
// absent) or complex, every product rounded alone.
#include "hd_math.hpp"
#include "vc_tomography/fourier.hpp"
#include <climits>
#include <numeric>

namespace vc_tomography::fourier_core {

// Transpose the padding map once per axis. Padded indices belonging to
// native sample i occupy [map[i], map[i+1]). Works even when a halo
// spans several periods, as on very short helical strips.
inline std::vector<int> fold_map(int n, int padded, int before, PadMode mode) {
    if (padded > INT_MAX - n - 1) throw Error("Fourier adjoint: axis too large");
    std::vector<int> map(n + 1 + padded);
    map[0] = n + 1;
    for (int j = 0; j < padded; ++j) {
        const int i = pad_source_index(j - before, n, mode);
        if (i >= 0) ++map[i + 1];
    }
    std::partial_sum(map.begin(), map.begin() + n + 1, map.begin());
    std::vector<int> next(map.begin(), map.begin() + n);
    for (int j = 0; j < padded; ++j) {
        const int i = pad_source_index(j - before, n, mode);
        if (i >= 0) map[next[i]++] = j;
    }
    return map;
}

HR_HD float fold(const float* src, int pitch, const int* rows, const int* cols, int r, int c) {
    float sum = 0;
    for (int i = rows[r]; i < rows[r + 1]; ++i) {
        const float* line = src + std::size_t(rows[i]) * pitch;
        for (int j = cols[c]; j < cols[c + 1]; ++j) sum += line[cols[j]];
    }
    return sum;
}

// (re, im) times fr, or times (fr + i fi) when `complex`
HR_HD void filter_bin(float& re, float& im, float fr, float fi, bool complex) {
    using namespace hd;
    if (!complex) {
        re = mul(re, fr);
        im = mul(im, fr);
        return;
    }
    const float r = re, i = im;
    re = sub(mul(r, fr), mul(i, fi));
    im = add(mul(r, fi), mul(i, fr));
}

}  // namespace vc_tomography::fourier_core
