#include "common/motion_core.hpp"
#include "each.hpp"
#include "fftw_plan.hpp"
#include <memory>

namespace vc_tomography::cpu {
using namespace motion;

void motion_capture(Strips strips, int scan, int first, int count, const float* sums, const float* weights,
                    int rows, int cols, int y0, int x0) {
    each(std::size_t(count) * strips.rows * width, Capture{strips, scan, first, sums, weights, rows, cols, y0, x0});
}
void motion_patches(const float* image, int n, const Site* sites, int count, float* out) {
    each(std::size_t(count) * side * side, Patches{image, n, sites, out});
}
void motion_difference(float* dst, const float* next, const float* centre, const Column* columns, int nr, int nx) {
    each(std::size_t(nr) * nx, Difference{dst, next, centre, columns, nx});
}
void motion_support(Strips strips, int y, int count, int* supported) {
    each(count, [&](std::size_t i) {
        const auto* row = strips.main + (i * strips.rows + y) * width;
        supported[i] = std::all_of(row, row + width * (height + 1), [](float v) { return v > 0; });
    });
}

void motion_observe(Strips strips, int y, const std::vector<int>& starts, double advance, Observation* out) {
    const auto& spec = spectrum();
    // FFTW's new-array execution requires the same alignment as the plan.
    // Pack a real block and both spectra in one FFTW-aligned allocation.
    static_assert(block % 16 == 0 && complex_block % 8 == 0);
    auto workspace = [] {
        auto* p = fftwf_alloc_real(block + 4 * complex_block);
        if (!p) throw Error("motion: FFTW allocation failed");
        return std::unique_ptr<float, decltype(&fftwf_free)>(p, fftwf_free);
    };
    const auto plan = make_fftw_plan([&] {
        auto p = workspace();
        return fftwf_plan_dft_r2c_3d(length, height, width, p.get(), reinterpret_cast<fftwf_complex*>(p.get() + block), FFTW_ESTIMATE);
    });
    float weights[width];
    for (int x = 0; x < width; ++x) weights[x] = hann(x, width);
#pragma omp parallel
    {
        auto buffer = workspace();
        auto* real = buffer.get();
        auto* a = reinterpret_cast<fftwf_complex*>(real + block);
        auto* b = a + complex_block;
        std::vector<Cross> cross;
        auto transform = [&](const float* input, int start, fftwf_complex* dest) {
            for (int t = 0; t < length; ++t) {
                for (int r = 0; r < height; ++r) {
                    const auto* src = input + (std::size_t(start + t) * strips.rows + y + r) * width;
                    auto* row = real + (t * height + r) * width;
                    double sum = 0;
                    for (int x = 0; x < width; ++x) sum += (row[x] = std::log(src[x]));
                    const float w = hann(t, length) * hann(r, height);
                    for (int x = 0; x < width; ++x) row[x] = (row[x] - float(sum / width)) * (w * weights[x]);
                }
            }
            fftwf_execute_dft_r2c(plan, real, dest);
        };
#pragma omp for schedule(dynamic)
        for (int i = 0; i < int(starts.size()); ++i) {
            transform(strips.main, starts[i], a);
            transform(strips.other, starts[i], b);
            for (int g = 0; g < groups; ++g) {
                cross.clear();
                Normal n{};
                for (int j = spec.start[g]; j < spec.start[g + 1]; ++j) {
                    const auto f = spec.bins[j];
                    const int k = f.index;
                    cross.push_back(n.sample(f, a[k][0], a[k][1], b[k][0], b[k][1], float(advance)));
                }
                float u = 0, z = 0;
                for (int l = 0; l < iterations; ++l) {
                    double x = 0, y = 0;
                    for (const auto& c : cross) {
                        const float im = c.imag(u, z);
                        x += im * c.x;
                        y += im * c.y;
                    }
                    n.update(x, y, u, z);
                }
                double corr = 0;
                for (const auto& c : cross) corr += c.real(u, z);
                out[i * groups + g] = n.result(corr, u, z);
            }
        }
    }
}
}  // namespace vc_tomography::cpu
