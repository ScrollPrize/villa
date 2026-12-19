#include <omp.h>

#include <algorithm>
#include <vector>

#include "vc_tomography/filters.hpp"
#include "common/response_columns.hpp"
#include "each.hpp"

namespace vc_tomography::cpu {

void filter_columns(response::Gather op, std::size_t rows) {
    each(rows, [&](std::size_t y) {
        std::copy_n(op.input + y * op.full_width + op.start, op.width, op.window + y * op.width);
    });
}

void filter_columns(response::Blend op, std::size_t rows) {
    each(rows, [&](std::size_t y) {
        auto* out = op.output + y * op.full_width + op.start;
        const auto* src = op.window + y * op.width;
        for (int x = 0; x < op.width; ++x) op.add(out[x], src[x], x);
    });
}

// (2r+1)^2 median per frame, coordinates clamped at the edges
void median_frames(float* frames, int n_frames, int H, int W, int r) {
    const std::size_t plane = static_cast<std::size_t>(H) * W;
    if (!plane || !n_frames) return;
    const int workers = std::min(n_frames, omp_get_max_threads());
#pragma omp parallel num_threads(workers)
    {
        std::vector<float> win((2 * r + 1) * (2 * r + 1)), src(plane);
#pragma omp for schedule(static)
        for (int f = 0; f < n_frames; ++f) {
            float* fr = frames + f * plane;
            std::copy(fr, fr + plane, src.begin());
            for (int y = 0; y < H; ++y)
                for (int x = 0; x < W; ++x) {
                    int k = 0;
                    for (int dy = -r; dy <= r; ++dy) {
                        const int yy = std::clamp(y + dy, 0, H - 1);
                        for (int dx = -r; dx <= r; ++dx) win[k++] = src[static_cast<std::size_t>(yy) * W + std::clamp(x + dx, 0, W - 1)];
                    }
                    std::nth_element(win.begin(), win.begin() + k / 2, win.begin() + k);
                    fr[static_cast<std::size_t>(y) * W + x] = win[k / 2];
                }
        }
    }
}

}  // namespace vc_tomography::cpu
