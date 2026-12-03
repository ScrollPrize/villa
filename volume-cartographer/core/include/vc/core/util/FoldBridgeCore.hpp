// SPDX-License-Identifier: MIT
// Copyright (c) 2026 HoloSnap & HoloField Contributors
//
// vc3d_foldbridge_core.hpp - Zero-dependency C++20 reference implementation of
// FoldBridge3D v3.1.0 (Curvature-Adaptive 3D Dipole-Locked Coupled Axial Viterbi
// Geodesic Fold-Crossing Unwrapper) designed for drop-in integration into
// ScrollPrize/villa (`volume-cartographer/core/include/vc/core/util/`).
//
// Mathematical parity target: `release_foldbridge3d/foldbridge3d/core.py` (v3.1.0).
// External dependencies: NONE (pure ISO C++20 STL).

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace vc::sheet::foldbridge {

inline constexpr float kPi = 3.14159265358979323846f;
inline constexpr float kDegToRad = kPi / 180.0f;
inline constexpr float kInvalidSentinel = -1.0f;

// ---------------------------------------------------------------------------
// 1. Configuration & Data Structures
// ---------------------------------------------------------------------------

struct FoldBridgeConfig {
    float step_ds_l1{3.0f};
    int max_steps_right{300};
    int max_steps_left{300};
    std::vector<float> turn_angles_deg{-14.0f, -9.0f, -4.5f, 0.0f, 4.5f, 9.0f, 14.0f};
    std::vector<float> normal_shifts_l1{-1.4f, -0.7f, 0.0f, 0.7f, 1.4f};
    int dipole_half_len_l1{5};
    float dipole_step_l1{1.0f};

    float tensor_sigma_grad{1.2f};
    float tensor_sigma_int{3.0f};
    float tensor_z_smooth_sigma{0.0f};
    bool align_step_displacement{false};

    float w_dipole{3.50f};
    float w_bridge{1.00f};
    float w_crest{0.30f};
    float w_tensor{1.40f};
    float w_turn{0.90f};
    float w_lat{0.40f};
    float w_z_pos{2.40f};
    float w_z_ang{2.00f};

    float min_dipole_corr_stop{-0.05f};
    float min_papyrus_ct_frac{0.15f};
    int max_void_streak{3};
    float snap_anchor_radius_l1{0.0f};
    float tangent_ema_alpha{0.50f};
    float z_smooth_sigma_slices{1.0f};

    static FoldBridgeConfig forRawCT(int maxStepsLeft = 300,
                                     int maxStepsRight = 300,
                                     float stepDsL1 = 3.0f) {
        FoldBridgeConfig cfg;
        cfg.step_ds_l1 = stepDsL1;
        cfg.max_steps_left = maxStepsLeft;
        cfg.max_steps_right = maxStepsRight;
        cfg.normal_shifts_l1 = {-0.6f, -0.3f, 0.0f, 0.3f, 0.6f};
        cfg.dipole_half_len_l1 = 5;
        cfg.dipole_step_l1 = 0.6f;
        cfg.tensor_sigma_grad = 1.5f;
        cfg.tensor_sigma_int = 4.0f;
        cfg.tensor_z_smooth_sigma = 1.5f;
        cfg.align_step_displacement = true;
        cfg.w_dipole = 1.20f;
        cfg.w_bridge = 2.80f;
        cfg.w_crest = 1.00f;
        cfg.w_tensor = 20.00f;
        cfg.w_turn = 0.55f;
        cfg.w_lat = 1.10f;
        cfg.w_z_pos = 4.00f;
        cfg.w_z_ang = 3.80f;
        cfg.max_void_streak = 4;
        cfg.tangent_ema_alpha = 0.0f;
        cfg.z_smooth_sigma_slices = 1.2f;
        return cfg;
    }

    static FoldBridgeConfig forSurfaceM7(int maxStepsLeft = 300,
                                         int maxStepsRight = 300,
                                         float stepDsL1 = 3.0f) {
        FoldBridgeConfig cfg;
        cfg.step_ds_l1 = stepDsL1;
        cfg.max_steps_left = maxStepsLeft;
        cfg.max_steps_right = maxStepsRight;
        cfg.w_dipole = 1.00f;
        cfg.w_bridge = 4.80f;
        cfg.w_crest = 2.20f;
        cfg.w_tensor = 0.80f;
        cfg.w_turn = 0.45f;
        cfg.w_z_pos = 2.20f;
        cfg.w_z_ang = 1.60f;
        cfg.min_papyrus_ct_frac = 0.08f;
        cfg.max_void_streak = 6;
        cfg.snap_anchor_radius_l1 = 2.5f;
        return cfg;
    }
};

struct Slice2D {
    int height{0};
    int width{0};
    std::vector<float> data;  // row-major [y * width + x]

    Slice2D() = default;
    Slice2D(int h, int w, float initVal = 0.0f)
        : height(h), width(w), data(static_cast<std::size_t>(h) * static_cast<std::size_t>(w), initVal) {}

    [[nodiscard]] inline float& at(int y, int x) {
        return data[static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + static_cast<std::size_t>(x)];
    }
    [[nodiscard]] inline float at(int y, int x) const {
        return data[static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + static_cast<std::size_t>(x)];
    }
};

struct Vec2f {
    float y{0.0f};
    float x{0.0f};
};

struct Vec3f {
    float z{0.0f};
    float y{0.0f};
    float x{0.0f};
};

struct TangentField2D {
    Slice2D ty;
    Slice2D tx;
    Slice2D coherence;
};

struct DipoleCalibration {
    std::vector<float> templ;  // length = 2 * dipole_half_len + 1, zero-mean unit-L2
    float ref_ct{0.0f};
};

struct MarchDirectionResult {
    int num_slices{0};
    int num_cols{0};            // n_steps + 1
    std::vector<Vec2f> path_yx; // [i * num_cols + s]
    std::vector<float> corr;    // [i * num_cols + s]
    std::vector<uint8_t> valid; // [i * num_cols + s]

    [[nodiscard]] inline std::size_t idx(int i, int s) const {
        return static_cast<std::size_t>(i) * static_cast<std::size_t>(num_cols) + static_cast<std::size_t>(s);
    }
};

struct FoldBridgeResult {
    int num_slices{0};
    int num_cols{0};
    int anchor_col_idx{0};
    float step_l0_vx{0.0f};
    float median_arc_width_l0_vx{0.0f};
    float mean_dipole_corr{0.0f};

    std::vector<Vec3f> zyxs_l0;     // [i * num_cols + c]
    std::vector<Vec2f> local_l1_yx; // [i * num_cols + c]
    std::vector<float> dipole_corr; // [i * num_cols + c]
    std::vector<uint8_t> valid;     // [i * num_cols + c]
    std::vector<float> dipole_template;

    [[nodiscard]] inline std::size_t idx(int i, int c) const {
        return static_cast<std::size_t>(i) * static_cast<std::size_t>(num_cols) + static_cast<std::size_t>(c);
    }
};

// ---------------------------------------------------------------------------
// 2. Numeric Primitives (Exact SciPy `ndimage` Mode="nearest" Parity)
// ---------------------------------------------------------------------------

namespace detail {

[[nodiscard]] inline int clampIndex(int i, int n) noexcept {
    if (i < 0) return 0;
    if (i >= n) return n - 1;
    return i;
}

[[nodiscard]] inline float sampleBilinearNearest(const Slice2D& img, float y, float x) noexcept {
    const int h = img.height;
    const int w = img.width;
    if (h <= 0 || w <= 0) return 0.0f;

    const float cy = std::clamp(y, 0.0f, static_cast<float>(h - 1));
    const float cx = std::clamp(x, 0.0f, static_cast<float>(w - 1));

    const int y0 = static_cast<int>(std::floor(cy));
    const int x0 = static_cast<int>(std::floor(cx));
    const int y1 = std::min(y0 + 1, h - 1);
    const int x1 = std::min(x0 + 1, w - 1);

    const float fy = cy - static_cast<float>(y0);
    const float fx = cx - static_cast<float>(x0);

    const float* row0 = img.data.data() + static_cast<std::size_t>(y0) * static_cast<std::size_t>(w);
    const float* row1 = img.data.data() + static_cast<std::size_t>(y1) * static_cast<std::size_t>(w);

    const float v0 = row0[x0] + fx * (row0[x1] - row0[x0]);
    const float v1 = row1[x0] + fx * (row1[x1] - row1[x0]);
    return v0 + fy * (v1 - v0);
}

[[nodiscard]] inline std::vector<float> makeGaussianKernel1D(float sigma, float truncate = 4.0f) {
    if (sigma <= 0.0f) {
        return {1.0f};
    }
    const int radius = static_cast<int>(truncate * sigma + 0.5f);
    std::vector<double> kd(static_cast<std::size_t>(2 * radius + 1));
    const double invTwoSigma2 = 0.5 / (static_cast<double>(sigma) * static_cast<double>(sigma));
    double sum = 0.0;
    for (int d = -radius; d <= radius; ++d) {
        const double v = std::exp(-static_cast<double>(d * d) * invTwoSigma2);
        kd[static_cast<std::size_t>(d + radius)] = v;
        sum += v;
    }
    std::vector<float> kf(kd.size());
    const double invSum = 1.0 / sum;
    for (std::size_t i = 0; i < kd.size(); ++i) {
        kf[i] = static_cast<float>(kd[i] * invSum);
    }
    return kf;
}

[[nodiscard]] inline std::vector<float> gaussianFilter1DNearest(const std::vector<float>& src,
                                                                float sigma,
                                                                float truncate = 4.0f) {
    const int n = static_cast<int>(src.size());
    if (n == 0 || sigma <= 0.0f) return src;
    const auto kernel = makeGaussianKernel1D(sigma, truncate);
    const int r = static_cast<int>(kernel.size()) / 2;
    std::vector<float> dst(static_cast<std::size_t>(n), 0.0f);
    for (int i = 0; i < n; ++i) {
        double acc = 0.0;
        for (int k = -r; k <= r; ++k) {
            const int j = clampIndex(i + k, n);
            acc += static_cast<double>(src[static_cast<std::size_t>(j)]) *
                   static_cast<double>(kernel[static_cast<std::size_t>(k + r)]);
        }
        dst[static_cast<std::size_t>(i)] = static_cast<float>(acc);
    }
    return dst;
}

[[nodiscard]] inline Slice2D gaussianFilter2DNearest(const Slice2D& src,
                                                     float sigma,
                                                     float truncate = 4.0f) {
    const int h = src.height;
    const int w = src.width;
    if (h <= 0 || w <= 0 || sigma <= 0.0f) return src;

    const auto kernel = makeGaussianKernel1D(sigma, truncate);
    const int r = static_cast<int>(kernel.size()) / 2;

    Slice2D tmp(h, w);
    // Horizontal pass (x)
    for (int y = 0; y < h; ++y) {
        const float* srow = src.data.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(w);
        float* trow = tmp.data.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(w);
        for (int x = 0; x < w; ++x) {
            float acc = 0.0f;
            if (x >= r && x + r < w) {
                for (int k = -r; k <= r; ++k) {
                    acc += srow[x + k] * kernel[static_cast<std::size_t>(k + r)];
                }
            } else {
                for (int k = -r; k <= r; ++k) {
                    acc += srow[clampIndex(x + k, w)] * kernel[static_cast<std::size_t>(k + r)];
                }
            }
            trow[x] = acc;
        }
    }

    Slice2D dst(h, w);
    // Vertical pass (y)
    for (int y = 0; y < h; ++y) {
        float* drow = dst.data.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(w);
        std::fill(drow, drow + w, 0.0f);
        for (int k = -r; k <= r; ++k) {
            const float kw = kernel[static_cast<std::size_t>(k + r)];
            const float* trow =
                tmp.data.data() + static_cast<std::size_t>(clampIndex(y + k, h)) * static_cast<std::size_t>(w);
            for (int x = 0; x < w; ++x) {
                drow[x] += trow[x] * kw;
            }
        }
    }
    return dst;
}

inline void sobel2DNearest(const Slice2D& src, Slice2D& gy, Slice2D& gx) {
    const int h = src.height;
    const int w = src.width;
    gy = Slice2D(h, w);
    gx = Slice2D(h, w);
    if (h <= 0 || w <= 0) return;

    // Matches scipy.ndimage.sobel(..., axis=0/1, mode="nearest"):
    // axis=0: correlate1d([-1,0,+1], axis=0) then correlate1d([1,2,1], axis=1)
    // axis=1: correlate1d([-1,0,+1], axis=1) then correlate1d([1,2,1], axis=0)
    for (int y = 0; y < h; ++y) {
        const float* rm = src.data.data() + static_cast<std::size_t>(clampIndex(y - 1, h)) * static_cast<std::size_t>(w);
        const float* r0 = src.data.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(w);
        const float* rp = src.data.data() + static_cast<std::size_t>(clampIndex(y + 1, h)) * static_cast<std::size_t>(w);
        float* dyRow = gy.data.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(w);
        float* dxRow = gx.data.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(w);

        for (int x = 0; x < w; ++x) {
            const int xm = clampIndex(x - 1, w);
            const int xp = clampIndex(x + 1, w);

            const float top = rm[xm] + 2.0f * rm[x] + rm[xp];
            const float bot = rp[xm] + 2.0f * rp[x] + rp[xp];
            dyRow[x] = bot - top;

            const float left = rm[xm] + 2.0f * r0[xm] + rp[xm];
            const float right = rm[xp] + 2.0f * r0[xp] + rp[xp];
            dxRow[x] = right - left;
        }
    }
}

[[nodiscard]] inline float computeMedian(std::vector<float> vals) {
    if (vals.empty()) return 0.0f;
    const std::size_t n = vals.size();
    const std::size_t mid = n / 2;
    std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(mid), vals.end());
    if ((n & 1U) != 0U) {
        return vals[mid];
    }
    const float hi = vals[mid];
    const float lo = *std::max_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(mid));
    return 0.5f * (lo + hi);
}

inline void sampleDipoleNccSingle(const Slice2D& img,
                                  float py,
                                  float px,
                                  float ny,
                                  float nx,
                                  const std::vector<float>& tpl,
                                  const std::vector<float>& offs,
                                  std::vector<float>& scratchProf,
                                  float& outNcc,
                                  float& outMean) noexcept {
    const std::size_t kLen = offs.size();
    float sum = 0.0f;
    for (std::size_t k = 0; k < kLen; ++k) {
        const float v = sampleBilinearNearest(img, py + ny * offs[k], px + nx * offs[k]);
        scratchProf[k] = v;
        sum += v;
    }
    const float meanV = sum / static_cast<float>(kLen);
    float norm2 = 0.0f;
    float dot = 0.0f;
    for (std::size_t k = 0; k < kLen; ++k) {
        const float c = scratchProf[k] - meanV;
        norm2 += c * c;
        dot += c * tpl[k];
    }
    const float denom = std::max(std::sqrt(norm2), 1e-5f);
    outNcc = dot / denom;
    outMean = meanV;
}

[[nodiscard]] inline float wrapAnglePi(float a) noexcept {
    constexpr float kTwoPi = 2.0f * kPi;
    float r = std::fmod(a + kPi, kTwoPi);
    if (r < 0.0f) r += kTwoPi;
    return r - kPi;
}

template <typename Fn>
inline void parallelForIndex(std::size_t count, unsigned workers, Fn&& fn) {
    if (count == 0) return;
    const std::size_t nThreads = std::min<std::size_t>(std::max(1U, workers), count);
    if (nThreads <= 1) {
        for (std::size_t i = 0; i < count; ++i) fn(i);
        return;
    }
    std::atomic<std::size_t> next{0};
    std::exception_ptr failure;
    std::mutex failureMutex;
    std::atomic<bool> failed{false};
    auto worker = [&]() {
        try {
            for (std::size_t i = next.fetch_add(1, std::memory_order_relaxed);
                 i < count && !failed.load(std::memory_order_relaxed);
                 i = next.fetch_add(1, std::memory_order_relaxed)) {
                fn(i);
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(failureMutex);
            if (!failure) failure = std::current_exception();
            failed.store(true, std::memory_order_relaxed);
        }
    };
    std::vector<std::jthread> threads;
    threads.reserve(nThreads - 1);
    for (std::size_t t = 1; t < nThreads; ++t) threads.emplace_back(worker);
    worker();
    for (auto& th : threads) th.join();
    if (failure) std::rethrow_exception(failure);
}

inline void gaussianFilter3Channels2DNearest(const Slice2D& s0,
                                             const Slice2D& s1,
                                             const Slice2D& s2,
                                             float sigma,
                                             Slice2D& d0,
                                             Slice2D& d1,
                                             Slice2D& d2,
                                             float truncate = 4.0f) {
    const int h = s0.height;
    const int w = s0.width;
    const auto kernel = makeGaussianKernel1D(sigma, truncate);
    const int r = static_cast<int>(kernel.size()) / 2;

    Slice2D t0(h, w);
    Slice2D t1(h, w);
    Slice2D t2(h, w);
    for (int y = 0; y < h; ++y) {
        const std::size_t off = static_cast<std::size_t>(y) * static_cast<std::size_t>(w);
        const float* p0 = s0.data.data() + off;
        const float* p1 = s1.data.data() + off;
        const float* p2 = s2.data.data() + off;
        float* q0 = t0.data.data() + off;
        float* q1 = t1.data.data() + off;
        float* q2 = t2.data.data() + off;
        for (int x = 0; x < w; ++x) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
            if (x >= r && x + r < w) {
                for (int k = -r; k <= r; ++k) {
                    const float kw = kernel[static_cast<std::size_t>(k + r)];
                    a0 += p0[x + k] * kw;
                    a1 += p1[x + k] * kw;
                    a2 += p2[x + k] * kw;
                }
            } else {
                for (int k = -r; k <= r; ++k) {
                    const float kw = kernel[static_cast<std::size_t>(k + r)];
                    const int xi = clampIndex(x + k, w);
                    a0 += p0[xi] * kw;
                    a1 += p1[xi] * kw;
                    a2 += p2[xi] * kw;
                }
            }
            q0[x] = a0;
            q1[x] = a1;
            q2[x] = a2;
        }
    }

    d0 = Slice2D(h, w, 0.0f);
    d1 = Slice2D(h, w, 0.0f);
    d2 = Slice2D(h, w, 0.0f);
    for (int y = 0; y < h; ++y) {
        const std::size_t doff = static_cast<std::size_t>(y) * static_cast<std::size_t>(w);
        float* out0 = d0.data.data() + doff;
        float* out1 = d1.data.data() + doff;
        float* out2 = d2.data.data() + doff;
        for (int k = -r; k <= r; ++k) {
            const float kw = kernel[static_cast<std::size_t>(k + r)];
            const std::size_t soff = static_cast<std::size_t>(clampIndex(y + k, h)) * static_cast<std::size_t>(w);
            const float* in0 = t0.data.data() + soff;
            const float* in1 = t1.data.data() + soff;
            const float* in2 = t2.data.data() + soff;
            for (int x = 0; x < w; ++x) {
                out0[x] += in0[x] * kw;
                out1[x] += in1[x] * kw;
                out2[x] += in2[x] * kw;
            }
        }
    }
}

} // namespace detail

// ---------------------------------------------------------------------------
// 3. Structure Tensor & Signed Dipole Calibration
// ---------------------------------------------------------------------------

[[nodiscard]] inline TangentField2D compute2DSheetTangentField(const Slice2D& img,
                                                               float sigmaGrad = 1.2f,
                                                               float sigmaInt = 3.0f,
                                                               float truncate = 4.0f) {
    const int h = img.height;
    const int w = img.width;
    const std::size_t n = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);

    const Slice2D im = detail::gaussianFilter2DNearest(img, sigmaGrad, truncate);
    Slice2D gy;
    Slice2D gx;
    detail::sobel2DNearest(im, gy, gx);

    Slice2D gy2(h, w);
    Slice2D gx2(h, w);
    Slice2D gyx(h, w);
    for (std::size_t i = 0; i < n; ++i) {
        const float yv = gy.data[i];
        const float xv = gx.data[i];
        gy2.data[i] = yv * yv;
        gx2.data[i] = xv * xv;
        gyx.data[i] = yv * xv;
    }

    Slice2D jyy;
    Slice2D jxx;
    Slice2D jyx;
    detail::gaussianFilter3Channels2DNearest(gy2, gx2, gyx, sigmaInt, jyy, jxx, jyx, truncate);

    TangentField2D out;
    out.ty = Slice2D(h, w);
    out.tx = Slice2D(h, w);
    out.coherence = Slice2D(h, w);

    for (std::size_t i = 0; i < n; ++i) {
        const float diff = jxx.data[i] - jyy.data[i];
        const float xy = jyx.data[i];
        const float rad = std::sqrt(diff * diff + 4.0f * xy * xy);
        const float tr = std::max(jxx.data[i] + jyy.data[i], 1e-6f);
        out.coherence.data[i] = std::clamp(rad / tr, 0.0f, 1.0f);

        const float angGrad = 0.5f * std::atan2(2.0f * xy, diff);
        const float angTan = angGrad + 0.5f * kPi;
        out.ty.data[i] = std::sin(angTan);
        out.tx.data[i] = std::cos(angTan);
    }
    return out;
}

[[nodiscard]] inline std::vector<TangentField2D> computeSheetTangentFields(
    const std::vector<Slice2D>& slicesL1,
    const FoldBridgeConfig& cfg,
    unsigned workers = 1U) {
    const std::size_t mSlices = slicesL1.size();
    std::vector<TangentField2D> tensors(mSlices);
    if (mSlices == 0) {
        return tensors;
    }

    if (cfg.tensor_z_smooth_sigma <= 0.1f || mSlices < 3) {
        detail::parallelForIndex(mSlices, workers, [&](std::size_t i) {
            tensors[i] = compute2DSheetTangentField(slicesL1[i], cfg.tensor_sigma_grad, cfg.tensor_sigma_int);
        });
        return tensors;
    }

    // 2.5D strip-coupled structure tensor: compute per-slice integrated J components,
    // smooth (Jyy, Jxx, Jyx) across adjacent strip slices, then extract eigenvectors.
    // Truncate = 3.5 preserves >99.95% Gaussian mass while keeping large-sigma Raw-CT fast.
    constexpr float kTrunc = 3.5f;
    struct TensorJ {
        Slice2D jyy;
        Slice2D jxx;
        Slice2D jyx;
    };
    std::vector<TensorJ> comps(mSlices);
    detail::parallelForIndex(mSlices, workers, [&](std::size_t i) {
        const int h = slicesL1[i].height;
        const int w = slicesL1[i].width;
        const std::size_t n = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
        const Slice2D im = detail::gaussianFilter2DNearest(slicesL1[i], cfg.tensor_sigma_grad, kTrunc);
        Slice2D gy;
        Slice2D gx;
        detail::sobel2DNearest(im, gy, gx);
        Slice2D gy2(h, w);
        Slice2D gx2(h, w);
        Slice2D gyx(h, w);
        for (std::size_t q = 0; q < n; ++q) {
            const float yv = gy.data[q];
            const float xv = gx.data[q];
            gy2.data[q] = yv * yv;
            gx2.data[q] = xv * xv;
            gyx.data[q] = yv * xv;
        }
        detail::gaussianFilter3Channels2DNearest(
            gy2, gx2, gyx, cfg.tensor_sigma_int, comps[i].jyy, comps[i].jxx, comps[i].jyx, kTrunc);
    });

    const auto kz = detail::makeGaussianKernel1D(cfg.tensor_z_smooth_sigma, 2.5f);
    const int rz = static_cast<int>(kz.size()) / 2;
    const int mInt = static_cast<int>(mSlices);

    detail::parallelForIndex(mSlices, workers, [&](std::size_t i) {
        const int h = slicesL1[i].height;
        const int w = slicesL1[i].width;
        const std::size_t n = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
        std::vector<float> syy(n, 0.0f);
        std::vector<float> sxx(n, 0.0f);
        std::vector<float> syx(n, 0.0f);
        for (int d = -rz; d <= rz; ++d) {
            const float kw = kz[static_cast<std::size_t>(d + rz)];
            const std::size_t j = static_cast<std::size_t>(detail::clampIndex(static_cast<int>(i) + d, mInt));
            const float* pyy = comps[j].jyy.data.data();
            const float* pxx = comps[j].jxx.data.data();
            const float* pyx = comps[j].jyx.data.data();
            for (std::size_t q = 0; q < n; ++q) {
                syy[q] += pyy[q] * kw;
                sxx[q] += pxx[q] * kw;
                syx[q] += pyx[q] * kw;
            }
        }
        TangentField2D out;
        out.ty = Slice2D(h, w);
        out.tx = Slice2D(h, w);
        out.coherence = Slice2D(h, w);
        for (std::size_t q = 0; q < n; ++q) {
            const float diff = sxx[q] - syy[q];
            const float xy = syx[q];
            const float rad = std::sqrt(diff * diff + 4.0f * xy * xy);
            const float tr = std::max(sxx[q] + syy[q], 1e-6f);
            out.coherence.data[q] = std::clamp(rad / tr, 0.0f, 1.0f);
            const float angTan = 0.5f * std::atan2(2.0f * xy, diff) + 0.5f * kPi;
            out.ty.data[q] = std::sin(angTan);
            out.tx.data[q] = std::cos(angTan);
        }
        tensors[i] = std::move(out);
    });

    return tensors;
}

[[nodiscard]] inline DipoleCalibration calibrateSignedDipoleTemplate(
    const std::vector<Slice2D>& slices,
    const std::vector<Vec2f>& anchorYx,
    const std::vector<Vec2f>& anchorNrmYx,
    int dipoleHalfLen = 5,
    float dipoleStepL1 = 1.0f) {
    const int m = dipoleHalfLen;
    const std::size_t kLen = static_cast<std::size_t>(2 * m + 1);
    std::vector<float> offs(kLen);
    for (int d = -m; d <= m; ++d) {
        offs[static_cast<std::size_t>(d + m)] = static_cast<float>(d) * dipoleStepL1;
    }
    const float dipRadius = static_cast<float>(m) * dipoleStepL1;

    std::vector<double> sumProf(kLen, 0.0);
    std::vector<float> rawMeans;
    std::vector<float> prof(kLen);
    int sampleCount = 0;

    const std::size_t nSlices = slices.size();
    for (std::size_t i = 0; i < nSlices; ++i) {
        const float py = anchorYx[i].y;
        const float px = anchorYx[i].x;
        const float ny = anchorNrmYx[i].y;
        const float nx = anchorNrmYx[i].x;
        if (!std::isfinite(py) || !std::isfinite(px) || !std::isfinite(ny) || !std::isfinite(nx)) {
            continue;
        }
        const int h = slices[i].height;
        const int w = slices[i].width;
        if (py < dipRadius + 2.0f || py > static_cast<float>(h) - dipRadius - 3.0f ||
            px < dipRadius + 2.0f || px > static_cast<float>(w) - dipRadius - 3.0f) {
            continue;
        }
        double meanAcc = 0.0;
        for (std::size_t k = 0; k < kLen; ++k) {
            const float v = detail::sampleBilinearNearest(slices[i], py + offs[k] * ny, px + offs[k] * nx);
            prof[k] = v;
            meanAcc += static_cast<double>(v);
        }
        const double meanV = meanAcc / static_cast<double>(kLen);
        double varAcc = 0.0;
        for (std::size_t k = 0; k < kLen; ++k) {
            const double d = static_cast<double>(prof[k]) - meanV;
            varAcc += d * d;
        }
        const double stdV = std::sqrt(varAcc / static_cast<double>(kLen));
        if (stdV > 1.0) {
            for (std::size_t k = 0; k < kLen; ++k) {
                sumProf[k] += static_cast<double>(prof[k]);
            }
            rawMeans.push_back(static_cast<float>(meanV));
            ++sampleCount;
        }
    }

    if (sampleCount == 0) {
        throw std::runtime_error("Unable to calibrate signed dipole template from anchor spine!");
    }

    std::vector<float> meanProf(kLen);
    double grandMean = 0.0;
    for (std::size_t k = 0; k < kLen; ++k) {
        meanProf[k] = static_cast<float>(sumProf[k] / static_cast<double>(sampleCount));
        grandMean += static_cast<double>(meanProf[k]);
    }
    grandMean /= static_cast<double>(kLen);

    std::vector<float> tpl(kLen);
    double norm2 = 0.0;
    for (std::size_t k = 0; k < kLen; ++k) {
        const double c = static_cast<double>(meanProf[k]) - grandMean;
        tpl[k] = static_cast<float>(c);
        norm2 += c * c;
    }
    const double nrm = std::sqrt(norm2);
    if (nrm < 1e-6) {
        throw std::runtime_error("Anchor dipole template has zero variance!");
    }
    for (std::size_t k = 0; k < kLen; ++k) {
        tpl[k] = static_cast<float>(static_cast<double>(tpl[k]) / nrm);
    }

    DipoleCalibration out;
    out.templ = std::move(tpl);
    out.ref_ct = detail::computeMedian(std::move(rawMeans));
    return out;
}

// ---------------------------------------------------------------------------
// 4. Coupled Axial Z-Viterbi Geodesic Marcher (Exact v3.1.0 Parity)
// ---------------------------------------------------------------------------

[[nodiscard]] inline MarchDirectionResult marchCoupledViterbiDirection(
    const std::vector<Slice2D>& slices,
    const std::vector<TangentField2D>& tensorFields,
    const std::vector<Vec2f>& anchorYx,
    const std::vector<float>& initTheta,
    const std::vector<float>& dipoleTpl,
    float refCt,
    float directionSign,
    int nSteps,
    const FoldBridgeConfig& cfg) {
    const int mSlices = static_cast<int>(slices.size());
    if (mSlices == 0) {
        throw std::invalid_argument("marchCoupledViterbiDirection requires at least one slice.");
    }
    const float ds = cfg.step_ds_l1;
    const int mDip = cfg.dipole_half_len_l1;
    const float dipStep = cfg.dipole_step_l1;
    const std::size_t kLen = static_cast<std::size_t>(2 * mDip + 1);
    std::vector<float> offs(kLen);
    for (int d = -mDip; d <= mDip; ++d) {
        offs[static_cast<std::size_t>(d + mDip)] = static_cast<float>(d) * dipStep;
    }

    // Enumerate S = len(turn) * len(normal) discrete states
    std::vector<float> stateDth;
    std::vector<float> stateDn;
    float maxTurnRad = 1e-3f;
    float maxLat = 1e-3f;
    for (float deg : cfg.turn_angles_deg) {
        const float rad = deg * kDegToRad;
        maxTurnRad = std::max(maxTurnRad, std::abs(rad));
    }
    for (float dn : cfg.normal_shifts_l1) {
        maxLat = std::max(maxLat, std::abs(dn));
    }
    stateDth.reserve(cfg.turn_angles_deg.size() * cfg.normal_shifts_l1.size());
    stateDn.reserve(cfg.turn_angles_deg.size() * cfg.normal_shifts_l1.size());
    for (float deg : cfg.turn_angles_deg) {
        const float rad = deg * kDegToRad;
        for (float dn : cfg.normal_shifts_l1) {
            stateDth.push_back(rad);
            stateDn.push_back(dn);
        }
    }
    const int nStates = static_cast<int>(stateDth.size());
    std::vector<float> stateReg(static_cast<std::size_t>(nStates));
    for (int s = 0; s < nStates; ++s) {
        const float tr = stateDth[static_cast<std::size_t>(s)] / maxTurnRad;
        const float lr = stateDn[static_cast<std::size_t>(s)] / maxLat;
        stateReg[static_cast<std::size_t>(s)] = -cfg.w_turn * (tr * tr) - cfg.w_lat * (lr * lr);
    }

    const int nCols = nSteps + 1;
    MarchDirectionResult res;
    res.num_slices = mSlices;
    res.num_cols = nCols;
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    res.path_yx.assign(static_cast<std::size_t>(mSlices) * static_cast<std::size_t>(nCols), Vec2f{kNan, kNan});
    res.corr.assign(static_cast<std::size_t>(mSlices) * static_cast<std::size_t>(nCols), 0.0f);
    res.valid.assign(static_cast<std::size_t>(mSlices) * static_cast<std::size_t>(nCols), 0U);

    std::vector<Vec2f> curYx = anchorYx;
    std::vector<float> curTh = initTheta;
    if (directionSign < 0.0f) {
        for (float& th : curTh) {
            th += kPi;
        }
    }
    std::vector<uint8_t> alive(static_cast<std::size_t>(mSlices), 0U);
    std::vector<int> voidStreak(static_cast<std::size_t>(mSlices), 0);
    for (int i = 0; i < mSlices; ++i) {
        const bool ok = std::isfinite(curYx[static_cast<std::size_t>(i)].y) &&
                        std::isfinite(curYx[static_cast<std::size_t>(i)].x);
        alive[static_cast<std::size_t>(i)] = ok ? 1U : 0U;
        res.path_yx[res.idx(i, 0)] = curYx[static_cast<std::size_t>(i)];
        res.valid[res.idx(i, 0)] = alive[static_cast<std::size_t>(i)];
        res.corr[res.idx(i, 0)] = 1.0f;
    }

    const int hImg = slices[0].height;
    const int wImg = slices[0].width;
    const float margin = static_cast<float>(mDip) * dipStep + 3.0f;

    // Calibrate reference center-sheet CT & air-gap floor from anchor spine
    std::vector<float> ancCenterCt;
    std::vector<float> ancAirCt;
    ancCenterCt.reserve(static_cast<std::size_t>(mSlices));
    ancAirCt.reserve(static_cast<std::size_t>(mSlices));
    for (int i = 0; i < mSlices; ++i) {
        if (!alive[static_cast<std::size_t>(i)]) continue;
        const float ay = curYx[static_cast<std::size_t>(i)].y;
        const float ax = curYx[static_cast<std::size_t>(i)].x;
        const float ny0 = -std::cos(initTheta[static_cast<std::size_t>(i)]);
        const float nx0 = std::sin(initTheta[static_cast<std::size_t>(i)]);
        if (ay >= margin && ay <= static_cast<float>(hImg) - margin - 1.0f &&
            ax >= margin && ax <= static_cast<float>(wImg) - margin - 1.0f) {
            float minVal = std::numeric_limits<float>::infinity();
            float centerVal = 0.0f;
            for (std::size_t k = 0; k < kLen; ++k) {
                const float v = detail::sampleBilinearNearest(
                    slices[static_cast<std::size_t>(i)], ay + offs[k] * ny0, ax + offs[k] * nx0);
                minVal = std::min(minVal, v);
                if (static_cast<int>(k) == mDip) centerVal = v;
            }
            ancCenterCt.push_back(centerVal);
            ancAirCt.push_back(minVal);
        }
    }
    const float sheetCtRef = ancCenterCt.empty() ? std::max(refCt, 1.0f) : detail::computeMedian(ancCenterCt);
    const float airCtRef = ancAirCt.empty() ? 0.0f : detail::computeMedian(ancAirCt);
    const float ctSpan = std::max(sheetCtRef - airCtRef, 12.0f);
    constexpr std::array<float, 4> segTs{0.25f, 0.50f, 0.75f, 1.00f};

    // Hoisted reusable buffers (zero heap churn inside the step loop!)
    const std::size_t msTotal = static_cast<std::size_t>(mSlices) * static_cast<std::size_t>(nStates);
    std::vector<float> candY(msTotal);
    std::vector<float> candX(msTotal);
    std::vector<float> candTh(msTotal);
    std::vector<float> unary(msTotal);
    std::vector<float> candNcc(msTotal);
    std::vector<float> candCt(msTotal);

    std::vector<float> dp(msTotal);
    std::vector<int> ptr(msTotal);
    std::vector<int> chosen(static_cast<std::size_t>(mSlices));
    std::vector<float> nextY(static_cast<std::size_t>(mSlices));
    std::vector<float> nextX(static_cast<std::size_t>(mSlices));
    std::vector<float> nextTh(static_cast<std::size_t>(mSlices));
    std::vector<float> stepNcc(static_cast<std::size_t>(mSlices));
    std::vector<float> stepCt(static_cast<std::size_t>(mSlices));
    std::vector<float> scratchProf(kLen);

    std::vector<float> wtBuf(static_cast<std::size_t>(mSlices));
    std::vector<float> stepDyBuf(static_cast<std::size_t>(mSlices));
    std::vector<float> stepDxBuf(static_cast<std::size_t>(mSlices));

    const float invDs2 = 1.0f / std::max(ds * ds, 1.0f);
    const float selfLoopRad2 = (ds * 1.4f) * (ds * 1.4f);

    const int minAlive = (mSlices >= 3) ? 3 : 1;
    for (int step = 1; step <= nSteps; ++step) {
        int aliveCount = 0;
        for (int i = 0; i < mSlices; ++i) {
            aliveCount += static_cast<int>(alive[static_cast<std::size_t>(i)]);
        }
        if (aliveCount < minAlive) break;

        // 1. Evaluate all candidate (slice, state) unary scores
        for (int i = 0; i < mSlices; ++i) {
            const std::size_t rowOff = static_cast<std::size_t>(i) * static_cast<std::size_t>(nStates);
            if (!alive[static_cast<std::size_t>(i)]) {
                for (int s = 0; s < nStates; ++s) {
                    candY[rowOff + static_cast<std::size_t>(s)] = curYx[static_cast<std::size_t>(i)].y;
                    candX[rowOff + static_cast<std::size_t>(s)] = curYx[static_cast<std::size_t>(i)].x;
                    candTh[rowOff + static_cast<std::size_t>(s)] = curTh[static_cast<std::size_t>(i)];
                    unary[rowOff + static_cast<std::size_t>(s)] = 0.0f;
                    candNcc[rowOff + static_cast<std::size_t>(s)] = 0.0f;
                    candCt[rowOff + static_cast<std::size_t>(s)] = 0.0f;
                }
                continue;
            }

            const float cy = curYx[static_cast<std::size_t>(i)].y;
            const float cx = curYx[static_cast<std::size_t>(i)].x;
            const float cth = curTh[static_cast<std::size_t>(i)];
            bool anyInBounds = false;

            for (int s = 0; s < nStates; ++s) {
                const float thC = cth + stateDth[static_cast<std::size_t>(s)];
                const float tyC = std::sin(thC);
                const float txC = std::cos(thC);
                const float nyC = (-txC) * directionSign;
                const float nxC = (tyC) * directionSign;
                const float pyC = cy + ds * tyC + stateDn[static_cast<std::size_t>(s)] * nyC;
                const float pxC = cx + ds * txC + stateDn[static_cast<std::size_t>(s)] * nxC;

                candY[rowOff + static_cast<std::size_t>(s)] = pyC;
                candX[rowOff + static_cast<std::size_t>(s)] = pxC;
                candTh[rowOff + static_cast<std::size_t>(s)] = thC;

                const bool inB = (pyC >= margin && pyC <= static_cast<float>(hImg) - margin - 1.0f &&
                                  pxC >= margin && pxC <= static_cast<float>(wImg) - margin - 1.0f);
                if (inB) anyInBounds = true;
            }

            if (!anyInBounds) {
                alive[static_cast<std::size_t>(i)] = 0U;
                for (int s = 0; s < nStates; ++s) {
                    unary[rowOff + static_cast<std::size_t>(s)] = 0.0f;
                    candNcc[rowOff + static_cast<std::size_t>(s)] = 0.0f;
                    candCt[rowOff + static_cast<std::size_t>(s)] = 0.0f;
                }
                continue;
            }

            const Slice2D& sl = slices[static_cast<std::size_t>(i)];
            const TangentField2D& tf = tensorFields[static_cast<std::size_t>(i)];
            for (int s = 0; s < nStates; ++s) {
                const std::size_t idxS = rowOff + static_cast<std::size_t>(s);
                const float pyC = candY[idxS];
                const float pxC = candX[idxS];
                const float thC = candTh[idxS];
                const bool inB = (pyC >= margin && pyC <= static_cast<float>(hImg) - margin - 1.0f &&
                                  pxC >= margin && pxC <= static_cast<float>(wImg) - margin - 1.0f);

                const float pyCl = std::clamp(pyC, margin, static_cast<float>(hImg) - margin - 1.0f);
                const float pxCl = std::clamp(pxC, margin, static_cast<float>(wImg) - margin - 1.0f);

                const float tyC = std::sin(thC);
                const float txC = std::cos(thC);
                const float nyC = (-txC) * directionSign;
                const float nxC = (tyC) * directionSign;

                float ncc = 0.0f;
                float meanCt = 0.0f;
                detail::sampleDipoleNccSingle(sl, pyCl, pxCl, nyC, nxC, dipoleTpl, offs, scratchProf, ncc, meanCt);
                candNcc[idxS] = ncc;
                candCt[idxS] = meanCt;

                // 4-point air-gap crossing barrier along cur -> cand
                float minSeg = std::numeric_limits<float>::infinity();
                float endVal = 0.0f;
                for (std::size_t k = 0; k < segTs.size(); ++k) {
                    const float sy = cy + segTs[k] * (pyCl - cy);
                    const float sx = cx + segTs[k] * (pxCl - cx);
                    const float sv = detail::sampleBilinearNearest(sl, sy, sx);
                    minSeg = std::min(minSeg, sv);
                    if (k == segTs.size() - 1) endVal = sv;
                }
                const float minSegNorm = std::clamp((minSeg - airCtRef) / ctSpan, -0.5f, 1.2f);
                const float endCtNorm = std::clamp((endVal - airCtRef) / ctSpan, -0.5f, 1.2f);

                // Structure-tensor sheet tangent alignment
                const float sTy = detail::sampleBilinearNearest(tf.ty, pyCl, pxCl);
                const float sTx = detail::sampleBilinearNearest(tf.tx, pyCl, pxCl);
                const float sCoh = detail::sampleBilinearNearest(tf.coherence, pyCl, pxCl);
                const float dotT = tyC * sTy + txC * sTx;
                float tensorTerm = sCoh * (dotT * dotT);
                if (cfg.align_step_displacement) {
                    const float my = 0.5f * (cy + pyCl);
                    const float mx = 0.5f * (cx + pxCl);
                    const float mTy = detail::sampleBilinearNearest(tf.ty, my, mx);
                    const float mTx = detail::sampleBilinearNearest(tf.tx, my, mx);
                    const float mCoh = detail::sampleBilinearNearest(tf.coherence, my, mx);
                    const float stepDy = pyCl - cy;
                    const float stepDx = pxCl - cx;
                    const float stepInvLen = 1.0f / std::max(std::hypot(stepDy, stepDx), 1e-5f);
                    const float dotD = (stepDy * stepInvLen) * mTy + (stepDx * stepInvLen) * mTx;
                    tensorTerm = 0.6f * mCoh * (dotD * dotD) + 0.4f * tensorTerm;
                }

                const float score = cfg.w_dipole * ncc +
                                    cfg.w_bridge * minSegNorm +
                                    cfg.w_crest * endCtNorm +
                                    cfg.w_tensor * tensorTerm +
                                    stateReg[static_cast<std::size_t>(s)];
                unary[idxS] = inB ? score : -1e3f;
            }
        }

        // 2. Exact 1D Viterbi Dynamic Program across axial Z slices (i = 0 .. M-1)
        for (int s = 0; s < nStates; ++s) {
            dp[static_cast<std::size_t>(s)] = unary[static_cast<std::size_t>(s)];
            ptr[static_cast<std::size_t>(s)] = 0;
        }
        for (int i = 1; i < mSlices; ++i) {
            const std::size_t curOff = static_cast<std::size_t>(i) * static_cast<std::size_t>(nStates);
            const std::size_t prevOff = static_cast<std::size_t>(i - 1) * static_cast<std::size_t>(nStates);
            if (alive[static_cast<std::size_t>(i)] && alive[static_cast<std::size_t>(i - 1)]) {
                const float prevDy = curYx[static_cast<std::size_t>(i)].y - curYx[static_cast<std::size_t>(i - 1)].y;
                const float prevDx = curYx[static_cast<std::size_t>(i)].x - curYx[static_cast<std::size_t>(i - 1)].x;
                for (int sCur = 0; sCur < nStates; ++sCur) {
                    const float yCur = candY[curOff + static_cast<std::size_t>(sCur)];
                    const float xCur = candX[curOff + static_cast<std::size_t>(sCur)];
                    const float thCur = candTh[curOff + static_cast<std::size_t>(sCur)];
                    float bestVal = -1e30f;
                    int bestPrev = 0;
                    for (int sPrev = 0; sPrev < nStates; ++sPrev) {
                        const float dyDiff = (yCur - candY[prevOff + static_cast<std::size_t>(sPrev)]) - prevDy;
                        const float dxDiff = (xCur - candX[prevOff + static_cast<std::size_t>(sPrev)]) - prevDx;
                        const float posPen = -cfg.w_z_pos * ((dyDiff * dyDiff + dxDiff * dxDiff) * invDs2);

                        const float dThRaw = thCur - candTh[prevOff + static_cast<std::size_t>(sPrev)];
                        const float dAng = detail::wrapAnglePi(dThRaw);
                        const float angPen = -cfg.w_z_ang * (dAng * dAng);

                        const float tot = dp[prevOff + static_cast<std::size_t>(sPrev)] + posPen + angPen;
                        if (tot > bestVal) {
                            bestVal = tot;
                            bestPrev = sPrev;
                        }
                    }
                    dp[curOff + static_cast<std::size_t>(sCur)] = unary[curOff + static_cast<std::size_t>(sCur)] + bestVal;
                    ptr[curOff + static_cast<std::size_t>(sCur)] = bestPrev;
                }
            } else {
                int bestP = 0;
                float bestVal = dp[prevOff];
                for (int sPrev = 1; sPrev < nStates; ++sPrev) {
                    const float v = dp[prevOff + static_cast<std::size_t>(sPrev)];
                    if (v > bestVal) {
                        bestVal = v;
                        bestP = sPrev;
                    }
                }
                for (int sCur = 0; sCur < nStates; ++sCur) {
                    dp[curOff + static_cast<std::size_t>(sCur)] = unary[curOff + static_cast<std::size_t>(sCur)] + bestVal;
                    ptr[curOff + static_cast<std::size_t>(sCur)] = bestP;
                }
            }
        }

        // Backtrack optimal states across Z
        {
            const std::size_t lastOff = static_cast<std::size_t>(mSlices - 1) * static_cast<std::size_t>(nStates);
            int bestLast = 0;
            float bestVal = dp[lastOff];
            for (int s = 1; s < nStates; ++s) {
                const float v = dp[lastOff + static_cast<std::size_t>(s)];
                if (v > bestVal) {
                    bestVal = v;
                    bestLast = s;
                }
            }
            chosen[static_cast<std::size_t>(mSlices - 1)] = bestLast;
            for (int i = mSlices - 2; i >= 0; --i) {
                const std::size_t nextOff = static_cast<std::size_t>(i + 1) * static_cast<std::size_t>(nStates);
                chosen[static_cast<std::size_t>(i)] = ptr[nextOff + static_cast<std::size_t>(chosen[static_cast<std::size_t>(i + 1)])];
            }
        }

        for (int i = 0; i < mSlices; ++i) {
            const std::size_t idxS =
                static_cast<std::size_t>(i) * static_cast<std::size_t>(nStates) +
                static_cast<std::size_t>(chosen[static_cast<std::size_t>(i)]);
            nextY[static_cast<std::size_t>(i)] = candY[idxS];
            nextX[static_cast<std::size_t>(i)] = candX[idxS];
            nextTh[static_cast<std::size_t>(i)] = candTh[idxS];
            stepNcc[static_cast<std::size_t>(i)] = candNcc[idxS];
            stepCt[static_cast<std::size_t>(i)] = candCt[idxS];
        }

        // 3. Tilt-invariant incremental displacement Z-smoothing (v3.1.0)
        int aliveNow = 0;
        for (int i = 0; i < mSlices; ++i) {
            aliveNow += static_cast<int>(alive[static_cast<std::size_t>(i)]);
        }
        if (cfg.z_smooth_sigma_slices > 0.1f && aliveNow >= 5) {
            for (int i = 0; i < mSlices; ++i) {
                const std::size_t ui = static_cast<std::size_t>(i);
                const bool ok = alive[ui] != 0U;
                wtBuf[ui] = ok ? 1.0f : 0.0f;
                stepDyBuf[ui] = ok ? (nextY[ui] - curYx[ui].y) : 0.0f;
                stepDxBuf[ui] = ok ? (nextX[ui] - curYx[ui].x) : 0.0f;
            }
            const auto wSm = detail::gaussianFilter1DNearest(wtBuf, cfg.z_smooth_sigma_slices);
            const auto dySm = detail::gaussianFilter1DNearest(stepDyBuf, cfg.z_smooth_sigma_slices);
            const auto dxSm = detail::gaussianFilter1DNearest(stepDxBuf, cfg.z_smooth_sigma_slices);
            for (int i = 0; i < mSlices; ++i) {
                const std::size_t ui = static_cast<std::size_t>(i);
                if (alive[ui]) {
                    const float invW = 1.0f / std::max(wSm[ui], 1e-5f);
                    nextY[ui] = curYx[ui].y + 0.70f * stepDyBuf[ui] + 0.30f * (dySm[ui] * invW);
                    nextX[ui] = curYx[ui].x + 0.70f * stepDxBuf[ui] + 0.30f * (dxSm[ui] * invW);
                }
            }
        }

        // 4. Bounds, void-streak, self-intersection guards & EMA tangent update
        for (int i = 0; i < mSlices; ++i) {
            const std::size_t ui = static_cast<std::size_t>(i);
            if (!alive[ui]) continue;
            if (nextY[ui] < margin || nextY[ui] > static_cast<float>(hImg) - margin - 1.0f ||
                nextX[ui] < margin || nextX[ui] > static_cast<float>(wImg) - margin - 1.0f) {
                alive[ui] = 0U;
                continue;
            }
            if (stepCt[ui] < cfg.min_papyrus_ct_frac * refCt) {
                voidStreak[ui] += 1;
                if (voidStreak[ui] >= std::max(1, cfg.max_void_streak)) {
                    alive[ui] = 0U;
                    continue;
                }
            } else {
                voidStreak[ui] = 0;
            }
            if (step > 12) {
                bool selfHit = false;
                for (int prevS = 0; prevS < step - 10; ++prevS) {
                    if (res.valid[res.idx(i, prevS)]) {
                        const Vec2f& p = res.path_yx[res.idx(i, prevS)];
                        const float dy = p.y - nextY[ui];
                        const float dx = p.x - nextX[ui];
                        if (dy * dy + dx * dx < selfLoopRad2) {
                            selfHit = true;
                            break;
                        }
                    }
                }
                if (selfHit) {
                    alive[ui] = 0U;
                    continue;
                }
            }
            const float dispY = nextY[ui] - curYx[ui].y;
            const float dispX = nextX[ui] - curYx[ui].x;
            const float geomTh = std::atan2(dispY, dispX);
            const float a = cfg.tangent_ema_alpha;
            const float sinM = a * std::sin(geomTh) + (1.0f - a) * std::sin(nextTh[ui]);
            const float cosM = a * std::cos(geomTh) + (1.0f - a) * std::cos(nextTh[ui]);
            curTh[ui] = std::atan2(sinM, cosM);
            curYx[ui] = Vec2f{nextY[ui], nextX[ui]};
            res.path_yx[res.idx(i, step)] = curYx[ui];
            res.corr[res.idx(i, step)] = stepNcc[ui];
            res.valid[res.idx(i, step)] = 1U;
        }
    }

    return res;
}

// ---------------------------------------------------------------------------
// 5. Bidirectional Full Sheet Solver & One-Sided VC3D Edge Extension Helper
// ---------------------------------------------------------------------------

inline void maybeSnapAnchorToCrest(const std::vector<Slice2D>& slices,
                                   std::vector<Vec2f>& ancLocalYx,
                                   const std::vector<Vec2f>& ancNrmYx,
                                   float snapAnchorRadiusL1) {
    if (snapAnchorRadiusL1 <= 0.25f) return;
    std::vector<float> offsS;
    for (float o = -snapAnchorRadiusL1; o <= snapAnchorRadiusL1 + 0.01f; o += 0.5f) {
        offsS.push_back(o);
    }
    const int mSlices = static_cast<int>(slices.size());
    const int hIm = slices[0].height;
    const int wIm = slices[0].width;
    std::vector<float> shifts(static_cast<std::size_t>(mSlices), 0.0f);
    for (int i = 0; i < mSlices; ++i) {
        const std::size_t ui = static_cast<std::size_t>(i);
        float bestSc = -1e30f;
        float bestOff = 0.0f;
        for (float o : offsS) {
            const float qy = std::clamp(ancLocalYx[ui].y + o * ancNrmYx[ui].y, 0.0f, static_cast<float>(hIm - 1));
            const float qx = std::clamp(ancLocalYx[ui].x + o * ancNrmYx[ui].x, 0.0f, static_cast<float>(wIm - 1));
            const float prof = detail::sampleBilinearNearest(slices[ui], qy, qx);
            const float sc = prof - 18.0f * (o * o);
            if (sc > bestSc) {
                bestSc = sc;
                bestOff = o;
            }
        }
        shifts[ui] = bestOff;
    }
    if (mSlices >= 5) {
        shifts = detail::gaussianFilter1DNearest(shifts, 1.2f);
    }
    for (int i = 0; i < mSlices; ++i) {
        const std::size_t ui = static_cast<std::size_t>(i);
        ancLocalYx[ui].y += shifts[ui] * ancNrmYx[ui].y;
        ancLocalYx[ui].x += shifts[ui] * ancNrmYx[ui].x;
    }
}

[[nodiscard]] inline FoldBridgeResult runFoldBridgeOnSlices(
    const std::vector<float>& zCoordsL0,
    const std::vector<Slice2D>& slicesL1,
    int originL1Y,
    int originL1X,
    const std::vector<Vec2f>& anchorL0Yx,
    const std::vector<Vec2f>& anchorTangentYx,
    const FoldBridgeConfig& cfg = FoldBridgeConfig{},
    unsigned workers = 1U) {
    const int mSlices = static_cast<int>(slicesL1.size());
    if (mSlices == 0 || static_cast<int>(zCoordsL0.size()) != mSlices ||
        static_cast<int>(anchorL0Yx.size()) != mSlices ||
        static_cast<int>(anchorTangentYx.size()) != mSlices) {
        throw std::invalid_argument("runFoldBridgeOnSlices: mismatched slice/anchor array lengths.");
    }

    std::vector<Vec2f> ancLocalYx(static_cast<std::size_t>(mSlices));
    std::vector<float> initTh(static_cast<std::size_t>(mSlices));
    std::vector<Vec2f> ancNrm(static_cast<std::size_t>(mSlices));

    for (int i = 0; i < mSlices; ++i) {
        const std::size_t ui = static_cast<std::size_t>(i);
        ancLocalYx[ui].y = (anchorL0Yx[ui].y - 0.5f) * 0.5f - static_cast<float>(originL1Y);
        ancLocalYx[ui].x = (anchorL0Yx[ui].x - 0.5f) * 0.5f - static_cast<float>(originL1X);
        const float tn = std::max(std::hypot(anchorTangentYx[ui].y, anchorTangentYx[ui].x), 1e-6f);
        const float tuy = anchorTangentYx[ui].y / tn;
        const float tux = anchorTangentYx[ui].x / tn;
        initTh[ui] = std::atan2(tuy, tux);
        ancNrm[ui] = Vec2f{-tux, tuy};
    }

    maybeSnapAnchorToCrest(slicesL1, ancLocalYx, ancNrm, cfg.snap_anchor_radius_l1);
    const DipoleCalibration cal = calibrateSignedDipoleTemplate(
        slicesL1, ancLocalYx, ancNrm, cfg.dipole_half_len_l1, cfg.dipole_step_l1);

    const std::vector<TangentField2D> tensors = computeSheetTangentFields(slicesL1, cfg, workers);

    const auto right = marchCoupledViterbiDirection(
        slicesL1, tensors, ancLocalYx, initTh, cal.templ, cal.ref_ct, +1.0f, cfg.max_steps_right, cfg);
    const auto left = marchCoupledViterbiDirection(
        slicesL1, tensors, ancLocalYx, initTh, cal.templ, cal.ref_ct, -1.0f, cfg.max_steps_left, cfg);

    const int wTot = cfg.max_steps_left + cfg.max_steps_right + 1;
    FoldBridgeResult out;
    out.num_slices = mSlices;
    out.num_cols = wTot;
    out.anchor_col_idx = cfg.max_steps_left;
    out.step_l0_vx = cfg.step_ds_l1 * 2.0f;
    out.dipole_template = cal.templ;

    const std::size_t totalElems = static_cast<std::size_t>(mSlices) * static_cast<std::size_t>(wTot);
    out.zyxs_l0.assign(totalElems, Vec3f{kInvalidSentinel, kInvalidSentinel, kInvalidSentinel});
    out.local_l1_yx.assign(totalElems, Vec2f{std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN()});
    out.dipole_corr.assign(totalElems, 0.0f);
    out.valid.assign(totalElems, 0U);

    std::vector<float> validColsPerRow(static_cast<std::size_t>(mSlices), 0.0f);
    double corrSum = 0.0;
    std::size_t validTotal = 0;

    for (int i = 0; i < mSlices; ++i) {
        int rowValid = 0;
        // Reversed left wing (steps max_steps_left down to 1)
        for (int s = cfg.max_steps_left; s >= 1; --s) {
            const int dstCol = cfg.max_steps_left - s;
            const std::size_t srcIdx = left.idx(i, s);
            const std::size_t dstIdx = out.idx(i, dstCol);
            out.local_l1_yx[dstIdx] = left.path_yx[srcIdx];
            out.dipole_corr[dstIdx] = left.corr[srcIdx];
            out.valid[dstIdx] = left.valid[srcIdx];
            if (left.valid[srcIdx]) {
                out.zyxs_l0[dstIdx] = Vec3f{
                    zCoordsL0[static_cast<std::size_t>(i)],
                    (left.path_yx[srcIdx].y + static_cast<float>(originL1Y)) * 2.0f + 0.5f,
                    (left.path_yx[srcIdx].x + static_cast<float>(originL1X)) * 2.0f + 0.5f,
                };
                corrSum += static_cast<double>(left.corr[srcIdx]);
                ++validTotal;
                ++rowValid;
            }
        }
        // Right wing (steps 0 .. max_steps_right)
        for (int s = 0; s <= cfg.max_steps_right; ++s) {
            const int dstCol = cfg.max_steps_left + s;
            const std::size_t srcIdx = right.idx(i, s);
            const std::size_t dstIdx = out.idx(i, dstCol);
            out.local_l1_yx[dstIdx] = right.path_yx[srcIdx];
            out.dipole_corr[dstIdx] = right.corr[srcIdx];
            out.valid[dstIdx] = right.valid[srcIdx];
            if (right.valid[srcIdx]) {
                out.zyxs_l0[dstIdx] = Vec3f{
                    zCoordsL0[static_cast<std::size_t>(i)],
                    (right.path_yx[srcIdx].y + static_cast<float>(originL1Y)) * 2.0f + 0.5f,
                    (right.path_yx[srcIdx].x + static_cast<float>(originL1X)) * 2.0f + 0.5f,
                };
                corrSum += static_cast<double>(right.corr[srcIdx]);
                ++validTotal;
                ++rowValid;
            }
        }
        validColsPerRow[static_cast<std::size_t>(i)] = static_cast<float>(rowValid);
    }

    out.median_arc_width_l0_vx = detail::computeMedian(validColsPerRow) * out.step_l0_vx;
    out.mean_dipole_corr = validTotal > 0 ? static_cast<float>(corrSum / static_cast<double>(validTotal)) : 0.0f;
    return out;
}

// One-sided VC3D ManualAdd / AutoExtend strip resampler:
// Marches fine `cfg.step_ds_l1` steps along outward `anchorTangentYx`, then
// resamples each line onto exact `outCells` output positions spaced by
// `cellStepL1[i]` (with smooth tangent extrapolation if a slice terminated early
// on a void, so VC3D's `ManualAddTool::setExtensionGuess` always receives finite
// `origins.size() * cells` points while also returning the exact valid-cell mask).
struct OneSidedExtensionResult {
    int num_lines{0};
    int out_cells{0};
    std::vector<Vec2f> points_l1_yx;   // [line * out_cells + k], k = 0 .. out_cells-1 (step 1..out_cells)
    std::vector<uint8_t> backed_mask;  // 1 if backed by live FoldBridge trajectory, 0 if void-fallback
    float mean_dipole_corr{0.0f};
};

[[nodiscard]] inline OneSidedExtensionResult runOneSidedEdgeExtensionL1(
    const std::vector<Slice2D>& slicesL1,
    const std::vector<Vec2f>& anchorLocalL1Yx,
    const std::vector<Vec2f>& outwardTangentYx,
    const std::vector<float>& cellStepL1,
    int outCells,
    const FoldBridgeConfig& cfg = FoldBridgeConfig{},
    unsigned workers = 1U) {
    const int mLines = static_cast<int>(slicesL1.size());
    if (mLines == 0 || outCells < 1 ||
        static_cast<int>(anchorLocalL1Yx.size()) != mLines ||
        static_cast<int>(outwardTangentYx.size()) != mLines ||
        static_cast<int>(cellStepL1.size()) != mLines) {
        throw std::invalid_argument("runOneSidedEdgeExtensionL1: invalid input dimensions.");
    }

    float maxTotalArcL1 = 0.0f;
    for (float s : cellStepL1) {
        maxTotalArcL1 = std::max(maxTotalArcL1, s * static_cast<float>(outCells));
    }
    const int nFineSteps = std::max(2, static_cast<int>(std::ceil(maxTotalArcL1 / std::max(cfg.step_ds_l1, 0.5f))) + 3);

    std::vector<Vec2f> ancLocal = anchorLocalL1Yx;
    std::vector<float> initTh(static_cast<std::size_t>(mLines));
    std::vector<Vec2f> ancNrm(static_cast<std::size_t>(mLines));
    for (int i = 0; i < mLines; ++i) {
        const std::size_t ui = static_cast<std::size_t>(i);
        const float tn = std::max(std::hypot(outwardTangentYx[ui].y, outwardTangentYx[ui].x), 1e-6f);
        const float tuy = outwardTangentYx[ui].y / tn;
        const float tux = outwardTangentYx[ui].x / tn;
        initTh[ui] = std::atan2(tuy, tux);
        ancNrm[ui] = Vec2f{-tux, tuy};
    }

    maybeSnapAnchorToCrest(slicesL1, ancLocal, ancNrm, cfg.snap_anchor_radius_l1);
    const DipoleCalibration cal = calibrateSignedDipoleTemplate(
        slicesL1, ancLocal, ancNrm, cfg.dipole_half_len_l1, cfg.dipole_step_l1);

    const std::vector<TangentField2D> tensors = computeSheetTangentFields(slicesL1, cfg, workers);

    const auto marched = marchCoupledViterbiDirection(
        slicesL1, tensors, ancLocal, initTh, cal.templ, cal.ref_ct, +1.0f, nFineSteps, cfg);

    OneSidedExtensionResult out;
    out.num_lines = mLines;
    out.out_cells = outCells;
    out.points_l1_yx.resize(static_cast<std::size_t>(mLines) * static_cast<std::size_t>(outCells));
    out.backed_mask.assign(static_cast<std::size_t>(mLines) * static_cast<std::size_t>(outCells), 0U);

    double corrSum = 0.0;
    std::size_t corrCount = 0;

    std::vector<float> cumArc;
    std::vector<Vec2f> pts;
    cumArc.reserve(static_cast<std::size_t>(nFineSteps + 1));
    pts.reserve(static_cast<std::size_t>(nFineSteps + 1));

    for (int i = 0; i < mLines; ++i) {
        const std::size_t ui = static_cast<std::size_t>(i);
        cumArc.clear();
        pts.clear();
        for (int s = 0; s <= nFineSteps; ++s) {
            const std::size_t midx = marched.idx(i, s);
            if (!marched.valid[midx]) break;
            const Vec2f p = marched.path_yx[midx];
            if (pts.empty()) {
                cumArc.push_back(0.0f);
            } else {
                const float seg = std::hypot(p.y - pts.back().y, p.x - pts.back().x);
                cumArc.push_back(cumArc.back() + seg);
                corrSum += static_cast<double>(marched.corr[midx]);
                ++corrCount;
            }
            pts.push_back(p);
        }

        // Terminal unit tangent for graceful straight continuation if a slice ended early
        Vec2f endTan{std::sin(initTh[ui]), std::cos(initTh[ui])};
        if (pts.size() >= 2) {
            const std::size_t backIdx = pts.size() >= 3 ? pts.size() - 3 : 0;
            const float dy = pts.back().y - pts[backIdx].y;
            const float dx = pts.back().x - pts[backIdx].x;
            const float d = std::hypot(dy, dx);
            if (d > 1e-5f) {
                endTan = Vec2f{dy / d, dx / d};
            }
        }

        const float stepLen = cellStepL1[ui];
        for (int k = 0; k < outCells; ++k) {
            const float targetS = stepLen * static_cast<float>(k + 1);
            const std::size_t dstIdx = ui * static_cast<std::size_t>(outCells) + static_cast<std::size_t>(k);
            if (pts.size() >= 2 && targetS <= cumArc.back() + 1e-4f) {
                auto it = std::upper_bound(cumArc.begin(), cumArc.end(), targetS);
                if (it == cumArc.end()) {
                    out.points_l1_yx[dstIdx] = pts.back();
                } else {
                    const std::size_t j = static_cast<std::size_t>(it - cumArc.begin());
                    const float denom = std::max(cumArc[j] - cumArc[j - 1], 1e-6f);
                    const float t = std::clamp((targetS - cumArc[j - 1]) / denom, 0.0f, 1.0f);
                    out.points_l1_yx[dstIdx] = Vec2f{
                        pts[j - 1].y + t * (pts[j].y - pts[j - 1].y),
                        pts[j - 1].x + t * (pts[j].x - pts[j - 1].x),
                    };
                }
                out.backed_mask[dstIdx] = 1U;
            } else {
                const Vec2f base = pts.empty() ? anchorLocalL1Yx[ui] : pts.back();
                const float rem = pts.empty() ? targetS : std::max(0.0f, targetS - cumArc.back());
                out.points_l1_yx[dstIdx] = Vec2f{base.y + rem * endTan.y, base.x + rem * endTan.x};
                out.backed_mask[dstIdx] = 0U;
            }
        }
    }

    out.mean_dipole_corr = corrCount > 0 ? static_cast<float>(corrSum / static_cast<double>(corrCount)) : 0.0f;
    return out;
}

} // namespace vc::sheet::foldbridge
